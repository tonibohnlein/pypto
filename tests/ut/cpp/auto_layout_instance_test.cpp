/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#include <algorithm>
#include <any>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "pypto/backend/ascend/910/backend_910.h"
#include "pypto/backend/ascend/950/backend_950.h"
#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/backend/common/lowering_options.h"
#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/layout_access.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/phase.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/vf_helpers.h"
#include "pypto/ir/type_inference.h"
#include "pypto/ir/verifier/property_verifier_registry.h"
#include "src/backend/ascend/ascend_layout_implementation.h"
#include "src/ir/transforms/auto_layout/auto_layout_pass.h"
#include "src/ir/transforms/auto_layout/bind.h"
#include "src/ir/transforms/auto_layout/capacity.h"
#include "src/ir/transforms/auto_layout/instance.h"
#include "src/ir/transforms/auto_layout/materialize.h"
#include "src/ir/transforms/auto_layout/problem.h"
#include "src/ir/transforms/auto_layout/solver.h"
#include "src/ir/transforms/resolve_backend_op_layouts.h"
#include "src/ir/transforms/utils/layout/copy_binding.h"
#include "src/ir/transforms/utils/layout/external_storage.h"
#include "src/ir/transforms/utils/layout/fixed_input.h"
#include "src/ir/transforms/utils/layout/operation_evidence.h"

namespace al = pypto::ir::auto_layout;
namespace la = pypto::ir::layout_analysis;

namespace {

enum Pitch : uint16_t { Flat, Plain, Padded, PitchCount };
enum class Route { Direct, Shared, Private };
enum class Effect { Ordinary, Ordered };
enum class Limit { None, NativeFirst, LateFirst, FlatIdentity, PlainIdentity, Single, Selective, Effects };
enum class Restriction { Source, Placement, Effects };

constexpr size_t kReaders = 2;
constexpr size_t kReturn = 6;
constexpr uint64_t kAllPitches = (uint64_t{1} << PitchCount) - 1;

constexpr size_t PackEvent(size_t reader) { return 2 + 2 * reader; }
constexpr size_t TransferEvent(size_t reader) { return PackEvent(reader) + 1; }
constexpr uint64_t Bit(Pitch pitch) { return uint64_t{1} << pitch; }

struct Geometry {
  int64_t rows = 32;
  int64_t columns = 32;
  size_t readers = kReaders;
  bool reverse = false;
  int64_t valid_rows = 0;  // Zero means use the physical extent in this fixture.
  int64_t valid_columns = 0;
};

struct Scenario {
  std::vector<Pitch> pitches{Plain, Padded};
  double plain_pack = 6;
  bool flat_side_read = false;
  Limit limit = Limit::None;
  Geometry geometry{};
  uint64_t executions = 1;
  bool pinned_producer = false;
};

size_t ReturnEvent(const Geometry& geometry) { return 2 + 2 * geometry.readers; }

size_t ReaderOrder(size_t reader, const Geometry& geometry) {
  return geometry.reverse ? geometry.readers - reader - 1 : reader;
}

constexpr std::array<double, PitchCount> kWriterCost{10, 14, 15};
constexpr double kTransferCost = 2;
constexpr double kPrivatePackCost = 8;
constexpr uint64_t kPrivateScratch = 16;

int64_t ValidRows(const Geometry& geometry) {
  return geometry.valid_rows ? geometry.valid_rows : geometry.rows;
}

int64_t ValidCols(const Geometry& geometry) {
  return geometry.valid_columns ? geometry.valid_columns : geometry.columns;
}

// The physical fixture reads only valid elements. A boxed panel with a
// partial column tail visits one separate run per valid row of that panel.
uint64_t PhysicalRuns(const Geometry& geometry, Pitch pitch) {
  const auto cols = ValidCols(geometry);
  const auto rows = ValidRows(geometry);
  if (pitch == Flat) return cols == geometry.columns ? 1 : rows;
  return cols / 16 + (cols % 16 ? rows : 0);
}

uint64_t PhysicalBytes(const Scenario& fixture, Pitch pitch) {
  const auto& geometry = fixture.geometry;
  const auto payload = geometry.rows * geometry.columns * 2;
  return pitch == Padded ? payload + 32 * (geometry.columns / 16) : payload;
}

double WriterPrice(const Scenario& fixture, Pitch pitch) {
  const auto issue = 4 * PhysicalRuns(fixture.geometry, pitch) + (pitch == Padded ? 1 : 0);
  return 6 + fixture.executions * issue;
}

double TransferPrice(const Scenario& fixture) {
  return fixture.executions * PhysicalRuns(fixture.geometry, Plain);
}

double PrivatePrice(const Scenario& fixture, Pitch pitch) {
  return kPrivatePackCost * (fixture.executions * PhysicalRuns(fixture.geometry, pitch)) / 2;
}

double SharedPrice(const Scenario& fixture, Pitch source, Pitch pitch) {
  const auto rate = source == Padded ? 7 : (pitch == Plain ? fixture.plain_pack : 5);
  return rate * (fixture.executions * PhysicalRuns(fixture.geometry, pitch)) / 2;
}

enum class StorageKind { Producer, Shared, Private, Mat };
using Storage = std::tuple<StorageKind, Pitch, size_t>;
constexpr Storage Producer(Pitch pitch) { return {StorageKind::Producer, pitch, 0}; }
constexpr Storage Shared(Pitch pitch) { return {StorageKind::Shared, pitch, 0}; }
constexpr Storage Private(Pitch pitch, size_t reader) { return {StorageKind::Private, pitch, reader}; }
constexpr Storage Mat(size_t reader) { return {StorageKind::Mat, Plain, reader}; }

enum class ActionKind { Write, Pack, Transfer, Return, SideRead };
struct Action {
  size_t event;
  ActionKind kind;
  std::optional<Storage> read;
  std::optional<Storage> write;
  Effect effect;
  double cycles;

  auto Key() const { return std::tie(event, kind, read, write, effect, cycles); }
  bool operator<(const Action& other) const { return Key() < other.Key(); }
  bool operator==(const Action& other) const { return Key() == other.Key(); }
};
using Actions = std::vector<Action>;
using Timeline = std::vector<uint64_t>;

struct Plan {
  Actions actions;
  Timeline vec;
  Timeline mat;

  bool operator==(const Plan& other) const {
    return std::tie(actions, vec, mat) == std::tie(other.actions, other.vec, other.mat);
  }
};

// Derive intervals from physical buffer IDs. In particular the two transfers reserve distinct Mat
// results until return, whereas both readers can consume one shared backing at the same pitch.
std::array<al::MemoryRegion, 2> Memory(const Actions& actions, const Scenario& fixture = {}) {
  std::array<al::MemoryRegion, 2> memory{};
  const auto end = ReturnEvent(fixture.geometry);
  for (auto& region : memory) region.baseline.resize(end + 1);
  std::map<Storage, std::pair<size_t, size_t>> lifetimes;
  for (const auto& [event, kind, read, write, effect, cycles] : actions) {
    if (read) {
      auto [space, slot] = lifetimes.at(*read);
      auto& allocation = memory[space].allocations[slot];
      allocation.last = std::max(allocation.last, event);
    }
    if (!write) continue;
    const auto [storage_kind, pitch, reader] = *write;
    const size_t space = storage_kind == StorageKind::Mat ? 1 : 0;
    auto& allocations = memory[space].allocations;
    const auto inserted = lifetimes.emplace(*write, std::pair{space, allocations.size()});
    assert(inserted.second);
    const auto last = fixture.pinned_producer && storage_kind == StorageKind::Producer ? end : event;
    allocations.push_back({event, last, PhysicalBytes(fixture, space == 0 ? pitch : Plain), 0, {}});
    if (storage_kind == StorageKind::Private) {
      allocations.push_back({event, event, kPrivateScratch, 0, {}});
    }
  }
  return memory;
}

Plan Describe(Actions actions, const Scenario& fixture = {}) {
  std::sort(actions.begin(), actions.end());
  const auto events = ReturnEvent(fixture.geometry) + 1;
  Plan plan{std::move(actions), Timeline(events), Timeline(events)};
  const auto memory = Memory(plan.actions, fixture);
  for (size_t event = 0; event < events; ++event) {
    for (const auto& allocation : memory[0].allocations) {
      if (allocation.first <= event && event <= allocation.last) plan.vec[event] += allocation.bytes;
    }
    for (const auto& allocation : memory[1].allocations) {
      if (allocation.first <= event && event <= allocation.last) plan.mat[event] += allocation.bytes;
    }
  }
  return plan;
}

void AddPack(Actions& actions, size_t event, Storage input, Storage output, double cycles) {
  Action pack{event, ActionKind::Pack, input, output, Effect::Ordinary, cycles};
  if (std::find(actions.begin(), actions.end(), pack) == actions.end()) actions.push_back(pack);
}

Actions WriteAndReturn(Pitch source, double price, bool flat_side_read, const Geometry& geometry = {}) {
  Actions actions{{0, ActionKind::Write, std::nullopt, Producer(source), Effect::Ordinary, price}};
  const auto end = ReturnEvent(geometry);
  for (size_t reader = 0; reader < geometry.readers; ++reader) {
    actions.push_back({end, ActionKind::Return, Mat(reader), std::nullopt, Effect::Ordinary, 0});
  }
  if (flat_side_read) {
    actions.push_back({end, ActionKind::SideRead, Producer(Flat), std::nullopt, Effect::Ordinary, 0});
  }
  return actions;
}

struct ReaderRow {
  Pitch source;
  Pitch pitch;
  Route route;
  Effect effect = Effect::Ordinary;
};

using Rows = std::vector<std::vector<ReaderRow>>;

// The expanded rows describe physical capabilities one source at a time. A late first reader
// cannot use an early shared copy in its execution domain, but it can pack its own current data.
Rows PhysicalRows(const Scenario& fixture) {
  Rows rows(fixture.geometry.readers);
  for (size_t reader = 0; reader < rows.size(); ++reader) {
    for (Pitch pitch : fixture.pitches) {
      rows[reader].push_back({pitch, pitch, Route::Direct});
      if (reader == 0 && fixture.limit == Limit::NativeFirst) continue;
      rows[reader].push_back({Flat, pitch, Route::Private});
      if (reader == 0 && fixture.limit == Limit::LateFirst) continue;
      const auto effect = reader == 0 && fixture.limit == Limit::Effects ? Effect::Ordered : Effect::Ordinary;
      rows[reader].push_back({Flat, pitch, Route::Shared, effect});
      if (reader == 1 && pitch == Plain && fixture.limit == Limit::Selective) {
        rows[reader].push_back({Padded, pitch, Route::Shared});
      }
    }
  }
  return rows;
}

std::vector<Plan> PhysicalPlans(const Scenario& fixture, const Rows& rows) {
  std::vector<Plan> plans;
  const auto enumerate = [&](auto&& collect, size_t reader, Pitch source, const Actions& current) -> void {
    if (reader == rows.size()) {
      plans.push_back(Describe(current, fixture));
      return;
    }
    for (const auto& row : rows[reader]) {
      if (row.source != source || (fixture.limit == Limit::Single && row.route == Route::Shared)) continue;
      auto actions = current;
      auto input = Producer(source);
      const auto order = ReaderOrder(reader, fixture.geometry);
      if (row.route == Route::Shared) {
        input = Shared(row.pitch);
        AddPack(actions, 1, Producer(source), input, SharedPrice(fixture, source, row.pitch));
      }
      if (row.route == Route::Private) {
        input = Private(row.pitch, reader);
        AddPack(actions, PackEvent(order), Producer(source), input, PrivatePrice(fixture, row.pitch));
      }
      actions.push_back({TransferEvent(order), ActionKind::Transfer, input, Mat(reader), row.effect,
                         TransferPrice(fixture)});
      collect(collect, reader + 1, source, actions);
    }
  };
  for (const auto source : {Flat, Plain, Padded}) {
    if ((fixture.flat_side_read || fixture.pinned_producer) && source != Flat) continue;
    if (fixture.limit == Limit::PlainIdentity && source == Plain) continue;
    if (fixture.limit == Limit::FlatIdentity && source == Flat) continue;
    enumerate(enumerate, 0, source,
              WriteAndReturn(source, WriterPrice(fixture, source), fixture.flat_side_read, fixture.geometry));
  }
  return plans;
}

using Diagnostic = std::tuple<size_t, Pitch, Restriction>;
struct Encoding {
  al::Problem problem;
  Rows bindings;
  std::vector<Diagnostic> diagnostics;
};

Encoding Encode(const Scenario& fixture, const Rows& rows, bool compact) {
  const al::Value mat{{1}, 0, 1, false, {0}, {0}};
  assert(rows.size() == kReaders);
  Encoding encoding;
  encoding.bindings.resize(kReaders);
  auto& problem = encoding.problem;
  problem.values = {{{0, 0, 0},
                     0,
                     0,
                     fixture.limit == Limit::Single,
                     std::vector<double>(PitchCount * PitchCount),
                     {kAllPitches, kAllPitches, kAllPitches}},
                    mat,
                    mat};
  auto& x = problem.values.front();
  for (Pitch pitch : {Flat, Plain, Padded}) x.forbidden_targets[pitch] &= ~Bit(pitch);
  if (fixture.flat_side_read) {
    x.boundary_counts[Flat] = 1;
    x.native_boundary = Bit(Flat);
  }
  if (fixture.limit == Limit::FlatIdentity) x.forbidden_targets[Flat] |= Bit(Flat);
  if (fixture.limit == Limit::PlainIdentity) x.forbidden_targets[Plain] |= Bit(Plain);
  const auto allow_copy = [&](Pitch source, Pitch pitch) {
    x.forbidden_targets[source] &= ~Bit(pitch);
    x.conversion_costs[source * PitchCount + pitch] = SharedPrice(fixture, source, pitch);
  };
  for (Pitch pitch : fixture.pitches) {
    // In the compact form no reader can use these flat copies: their native flat backing
    // requirement fails for a forbidden identity or conflicts with the requested second pitch.
    if (!compact || (fixture.limit != Limit::FlatIdentity && fixture.limit != Limit::Single)) {
      allow_copy(Flat, pitch);
    }
  }
  if (fixture.limit == Limit::Selective) allow_copy(Padded, Plain);

  al::Operation writer{0, {{Flat, kWriterCost[Flat], {}}}};
  for (Pitch pitch : fixture.pitches) writer.choices.push_back({pitch, kWriterCost[pitch], {}});
  problem.operations.push_back(std::move(writer));

  for (size_t reader = 0; reader < kReaders; ++reader) {
    al::Operation transfer{static_cast<al::ValueId>(reader + 1), {}};
    for (const auto& row : rows[reader]) {
      if (compact && row.route == Route::Shared) continue;
      al::Choice choice{0, kTransferCost, {}};
      if (row.route == Route::Private) choice.cost += kPrivatePackCost;
      choice.inputs.push_back({0, row.source, true});
      if (row.route == Route::Shared) choice.inputs.push_back({0, row.pitch, false});
      if (compact && row.route == Route::Direct) {
        bool ordinary = true;
        for (const auto& source : problem.operations[0].choices) {
          if (source.output_layout == row.pitch ||
              (x.forbidden_targets[source.output_layout] & Bit(row.pitch))) {
            continue;
          }
          const auto shared =
              std::find_if(rows[reader].begin(), rows[reader].end(), [&](const ReaderRow& other) {
                return other.route == Route::Shared && other.pitch == row.pitch &&
                       other.source == source.output_layout;
              });
          if (shared == rows[reader].end() || shared->effect != row.effect) {
            ordinary = false;
            if (fixture.limit != Limit::NativeFirst) {
              auto reason = Restriction::Source;
              if (shared != rows[reader].end()) reason = Restriction::Effects;
              if (fixture.limit == Limit::LateFirst) reason = Restriction::Placement;
              encoding.diagnostics.emplace_back(reader, row.pitch, reason);
            }
            break;
          }
        }
        choice.inputs.front().native = !ordinary;
      }
      transfer.choices.push_back(std::move(choice));
      encoding.bindings[reader].push_back(row);
    }
    problem.operations.push_back(std::move(transfer));
  }
  return encoding;
}

// Decode actual numerical demands. The recipe binding only supplies the execution pitch and
// reader work. The selected source and demand determine the backing used by ordinary transfers.
std::optional<Plan> Decode(const Encoding& encoding, const al::Assignment& selected) {
  const auto& problem = encoding.problem;
  const auto& x = problem.values[0];
  const auto& writer = problem.operations[0].choices[selected[0]];
  const auto source = static_cast<Pitch>(writer.output_layout);
  const bool side = x.boundary_counts[Flat] != 0;
  if (side && (source != Flat || (x.forbidden_targets[source] & Bit(Flat)))) return std::nullopt;
  auto actions = WriteAndReturn(source, writer.cost, side);
  uint64_t requested = side ? Bit(Flat) : 0;
  for (size_t reader = 0; reader < kReaders; ++reader) {
    const auto& choice = problem.operations[reader + 1].choices[selected[reader + 1]];
    const auto& binding = encoding.bindings[reader][selected[reader + 1]];
    for (const auto& demand : choice.inputs) {
      assert(demand.value == 0);
      const auto pitch = static_cast<Pitch>(demand.layout);
      if ((demand.native && pitch != source) || (x.forbidden_targets[source] & Bit(pitch))) {
        return std::nullopt;
      }
      requested |= Bit(pitch);
      if (pitch != source) {
        AddPack(actions, 1, Producer(source), Shared(pitch), x.conversion_costs[source * PitchCount + pitch]);
      }
    }
    auto input = source == binding.pitch ? Producer(source) : Shared(binding.pitch);
    auto transfer_price = choice.cost;
    if (binding.route == Route::Private) {
      input = Private(binding.pitch, reader);
      AddPack(actions, PackEvent(reader), Producer(source), input, choice.cost - kTransferCost);
      transfer_price = kTransferCost;
    }
    actions.push_back(
        {TransferEvent(reader), ActionKind::Transfer, input, Mat(reader), binding.effect, transfer_price});
  }
  if (x.single_representation && (requested & (requested - 1))) return std::nullopt;
  return Describe(std::move(actions));
}

double Cost(const Plan& plan) {
  double cycles = 0;
  for (const auto& action : plan.actions) cycles += action.cycles;
  return cycles;
}

std::vector<Plan> NumericalPlans(const Encoding& encoding) {
  const auto& operations = encoding.problem.operations;
  std::vector<Plan> plans;
  for (uint16_t writer = 0; writer < operations[0].choices.size(); ++writer) {
    for (uint16_t first = 0; first < operations[1].choices.size(); ++first) {
      for (uint16_t second = 0; second < operations[2].choices.size(); ++second) {
        const al::Assignment selected{writer, first, second};
        auto plan = Decode(encoding, selected);
        auto forced = encoding.problem;
        for (size_t op = 0; op < forced.operations.size(); ++op) {
          auto choice = operations[op].choices[selected[op]];
          forced.operations[op].choices = {std::move(choice)};
        }
        const auto solved = al::Solve(forced, al::Algorithm::Treewidth);
        assert(solved.error == al::SolveError::None && solved.Feasible() == plan.has_value());
        if (!plan) continue;
        assert(solved.score.cycles == Cost(*plan));
        if (std::find(plans.begin(), plans.end(), *plan) == plans.end()) plans.push_back(std::move(*plan));
      }
    }
  }
  const auto best = std::min_element(plans.begin(), plans.end(),
                                     [](const Plan& a, const Plan& b) { return Cost(a) < Cost(b); });
  const auto solved = al::Solve(encoding.problem, al::Algorithm::Treewidth);
  assert(best != plans.end() && solved.Feasible() && solved.score.cycles == Cost(*best));
  return plans;
}

bool Contains(const std::vector<Plan>& plans, const Plan& plan) {
  return std::find(plans.begin(), plans.end(), plan) != plans.end();
}

void CheckCapacity(const Plan& plan) {
  auto memory = Memory(plan.actions);
  const std::array peaks{*std::max_element(plan.vec.begin(), plan.vec.end()),
                         *std::max_element(plan.mat.begin(), plan.mat.end())};
  for (size_t space = 0; space < memory.size(); ++space) {
    auto& region = memory[space];
    region.capacity = peaks[space];
    const auto fits = al::CheckCapacity(region);
    assert(fits.error == al::SolveError::None && fits.peak == peaks[space]);
    --region.capacity;
    assert(al::CheckCapacity(region).error == al::SolveError::FixedCapacity);
  }
}

// Compare full plan sets in both directions. A deliberately deferred row may remove a
// physical plan only if the same encoded reader has lost an explicitly identified action.
std::vector<Plan> Check(const Scenario& fixture, size_t physical_count, size_t compact_count,
                        const std::vector<Diagnostic>& diagnostics = {}) {
  const auto rows = PhysicalRows(fixture);
  const auto physical = PhysicalPlans(fixture, rows);
  const auto expanded = NumericalPlans(Encode(fixture, rows, false));
  const auto compact_encoding = Encode(fixture, rows, true);
  const auto compact = NumericalPlans(compact_encoding);
  assert(compact_encoding.diagnostics == diagnostics);
  assert(physical.size() == physical_count && expanded.size() == physical_count &&
         compact.size() == compact_count);
  for (const auto& plan : expanded) assert(Contains(physical, plan));
  for (const auto& plan : compact) assert(Contains(physical, plan));
  for (const auto& plan : physical) {
    assert(Contains(expanded, plan));
    const bool deferred =
        std::any_of(diagnostics.begin(), diagnostics.end(), [&](const Diagnostic& diagnostic) {
          const auto [reader, pitch, reason] = diagnostic;
          return std::any_of(plan.actions.begin(), plan.actions.end(), [&](const Action& action) {
            const auto& [event, kind, input, output, effect, cycles] = action;
            return event == TransferEvent(reader) && input == Shared(pitch);
          });
        });
    assert(Contains(compact, plan) == !deferred);
    CheckCapacity(plan);
  }
  return compact;
}

void TestFanout() {
  Scenario fixture{{Plain}, 6};
  for (auto [pack_price, expected] : {std::pair{6.0, 20.0}, std::pair{3.0, 17.0}}) {
    fixture.plain_pack = pack_price;
    const auto plans = Check(fixture, 5, 5);
    const auto actions = [&](Pitch source) {
      auto result = WriteAndReturn(source, source == Flat ? 10 : 14, false);
      const auto input = source == Flat ? Shared(Plain) : Producer(Plain);
      if (source == Flat)
        result.push_back({1, ActionKind::Pack, Producer(Flat), input, Effect::Ordinary, pack_price});
      result.push_back({3, ActionKind::Transfer, input, Mat(0), Effect::Ordinary, 2});
      result.push_back({5, ActionKind::Transfer, input, Mat(1), Effect::Ordinary, 2});
      std::sort(result.begin(), result.end());
      return result;
    };
    const Plan shared{
        actions(Flat), {2048, 4096, 2048, 2048, 2048, 2048, 0}, {0, 0, 0, 2048, 2048, 4096, 4096}};
    const Plan direct{
        actions(Plain), {2048, 2048, 2048, 2048, 2048, 2048, 0}, {0, 0, 0, 2048, 2048, 4096, 4096}};
    assert(Contains(plans, shared) && Cost(shared) == expected);
    assert(Contains(plans, direct) && Cost(direct) == 18);
    for (const auto& plan : plans) assert(Cost(plan) >= std::min(expected, 18.0));
  }
  Check({}, 18, 18);
  const Scenario two_pitches;
  const auto rows = PhysicalRows(two_pitches);
  const auto expanded = Encode(two_pitches, rows, false);
  const auto compact = Encode(two_pitches, rows, true);
  for (size_t reader = 0; reader < kReaders; ++reader) {
    assert(expanded.problem.operations[reader + 1].choices.size() == 6);
    const auto& choices = compact.problem.operations[reader + 1].choices;
    assert(choices.size() == 4);
    for (const auto& choice : choices) assert(choice.inputs.size() == 1);
  }
  // A required flat result observes the original allocation after both transfers.
  const auto side = Check({{Plain}, 6, true}, 4, 4);
  for (const auto& plan : side) assert(plan.vec[kReturn] == 2048);
}

void TestCounterexamples() {
  Check({{Plain, Padded}, 6, false, Limit::NativeFirst}, 2, 2);
  Check({{Plain, Padded}, 6, false, Limit::FlatIdentity}, 2, 2);
  Check({{Plain, Padded}, 6, false, Limit::PlainIdentity}, 17, 17);
  Check({{Plain, Padded}, 6, false, Limit::Single}, 6, 6);

  // B can use padded -> plain, while A cannot. Keep B's conversion and A's native/private
  // rows. An ordinary request at A would admit the padded source without proof.
  Check({{Plain, Padded}, 6, false, Limit::Selective}, 19, 15, {{0, Plain, Restriction::Source}});
  // A transfer with an ordered side effect cannot be identified with the ordinary direct
  // transfer, even when the costs, pitches and input bytes happen to agree.
  Check({{Plain, Padded}, 6, false, Limit::Effects}, 18, 10,
        {{0, Plain, Restriction::Effects}, {0, Padded, Restriction::Effects}});
  // Only the second reader can use the early shared copy. Both private pitches stay legal
  // at the first reader and have their own pack events and workspaces.
  Check({{Plain, Padded}, 6, false, Limit::LateFirst}, 10, 10,
        {{0, Plain, Restriction::Placement}, {0, Padded, Restriction::Placement}});
}

namespace ir = pypto::ir;
namespace backend = pypto::backend;
namespace bl = backend::layout;
using pypto::DataType;

const ir::Span kSpan = ir::Span::unknown();

struct Fixture {
  ir::ProgramPtr program;
  ir::VarPtr x;
  std::vector<ir::VarPtr> outputs;
  ir::VarPtr side;
  Geometry geometry;
};

ir::TileTypePtr Tile(std::vector<int64_t> shape, const std::vector<int64_t>& valid) {
  ir::TileView view;
  if (shape != valid) view = ir::TileView(valid, {}, nullptr);
  return std::make_shared<ir::TileType>(shape, DataType::FP16, std::nullopt, view, ir::MemorySpace::Vec);
}

ir::VarPtr Var(std::string name, ir::TypePtr type) {
  return std::make_shared<ir::Var>(std::move(name), std::move(type), kSpan);
}

Fixture MakeFixture(bool side = false, bool repeated = false, bool external = false, bool pinned = false,
                    const std::string& operation = "tile.mul", bool fixed_move = false,
                    const std::string& function_name = "fanout", Geometry geometry = {}) {
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto a =
      Var("a", Tile({geometry.rows, geometry.columns}, {ValidRows(geometry), ValidCols(geometry)}));
  const auto s = Var("s", Tile({1, geometry.columns}, {1, ValidCols(geometry)}));
  std::vector<ir::VarPtr> parameters{a, s};
  std::vector<ir::StmtPtr> body;
  auto x = a;
  if (!external) {
    auto producer = registry.Create(operation, {a, repeated ? a : s}, kSpan);
    auto type = ir::As<ir::TileType>(producer->GetType());
    if (pinned) {
      const auto backing = std::make_shared<ir::MemRef>(
          Var("reserved", ir::GetPtrType()), 0, static_cast<uint64_t>(geometry.rows * geometry.columns * 2),
          kSpan, true);
      type = std::make_shared<ir::TileType>(type->shape_, type->dtype_, backing, type->tile_view_,
                                            type->memory_space_);
      producer = std::make_shared<ir::Call>(producer->op_, producer->args_, type, kSpan);
    }
    x = Var("x", type);
    body.push_back(std::make_shared<ir::AssignStmt>(x, producer, kSpan));
  }
  if (fixed_move) {
    const auto move = registry.Create("tile.move", {x}, {{"target_memory", ir::MemorySpace::Vec}}, kSpan);
    body.push_back(std::make_shared<ir::AssignStmt>(Var("authored_move", move->GetType()), move, kSpan));
  }
  std::vector<ir::VarPtr> outputs(geometry.readers);
  std::vector<ir::StmtPtr> transfers;
  std::vector<ir::ExprPtr> returns;
  std::vector<ir::TypePtr> types;
  for (size_t i = 0; i < outputs.size(); ++i) {
    const auto call = registry.Create("tile.move", {x}, {{"target_memory", ir::MemorySpace::Mat}}, kSpan);
    outputs[i] = Var("mat" + std::to_string(i), call->GetType());
    transfers.push_back(std::make_shared<ir::AssignStmt>(outputs[i], call, kSpan));
    returns.push_back(outputs[i]);
    types.push_back(call->GetType());
  }
  if (geometry.reverse) std::reverse(transfers.begin(), transfers.end());
  body.insert(body.end(), transfers.begin(), transfers.end());
  ir::VarPtr side_value;
  if (side) {
    side_value = Var("side", x->GetType());
    body.push_back(std::make_shared<ir::AssignStmt>(side_value, x, kSpan));
    returns.push_back(side_value);
    types.push_back(x->GetType());
  }
  body.push_back(std::make_shared<ir::ReturnStmt>(std::move(returns), kSpan));
  const auto function = std::make_shared<ir::Function>(
      function_name, parameters, std::vector<ir::ParamDirection>(parameters.size(), ir::ParamDirection::In),
      std::move(types), std::make_shared<ir::SeqStmts>(std::move(body), kSpan), kSpan,
      ir::FunctionType::InCore);
  return {std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{function}, "fanout", kSpan), x, outputs,
          side_value, geometry};
}

enum class LoadCase {
  Ordinary,
  Offset,
  Clamped,
  Widened,
  OutSource,
  Created,
  Aliased,
  Overwritten,
  Packed,
  TPop,
  Unknown
};

struct LoadedFixture {
  ir::ProgramPtr program;
  ir::VarPtr matrix;
  ir::VarPtr row;
  ir::VarPtr product;
  std::array<ir::VarPtr, 2> mat;
  ir::VarPtr send;
};

struct FixedOperations {
  std::vector<std::string> matrix_unary = {};
  bool neg_row = false;
  bool load_rhs = false;
  bool skip_product = false;
  const char* scalar_operation = nullptr;
  bool producer_on_row = false;
  bool direct_l0 = false;
  bool runtime_scalar = false;
};

LoadedFixture MakeLoadedFixture(LoadCase kind = LoadCase::Ordinary, int64_t size = 32,
                                ir::SplitMode split = ir::SplitMode::None,
                                const std::string& operation = "tile.mul", DataType dtype = DataType::BF16,
                                bool reversed = false, const FixedOperations& fixed = {}) {
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto tensor = [](int64_t rows, int64_t columns, DataType dtype) {
    return std::make_shared<ir::TensorType>(std::vector<int64_t>{rows, columns}, dtype, std::nullopt);
  };
  const auto pair = [](int64_t rows, int64_t columns) {
    return std::make_shared<ir::MakeTuple>(
        std::vector<ir::ExprPtr>{std::make_shared<ir::ConstInt>(rows, DataType::INDEX, kSpan),
                                 std::make_shared<ir::ConstInt>(columns, DataType::INDEX, kSpan)},
        kSpan);
  };
  const bool clamp = kind == LoadCase::Clamped || kind == LoadCase::Widened;
  const auto offset = kind == LoadCase::Offset || clamp ? pair(size / 2, size / 2) : pair(0, 0);
  const auto gm_extent = kind == LoadCase::Offset ? size * 2 : size;
  const auto a = Var("a", tensor(gm_extent, gm_extent, dtype));
  const auto s = Var("s", tensor(1, size, dtype));
  const auto rhs_gm = fixed.load_rhs ? Var("b", tensor(size, size / 4, dtype)) : nullptr;
  const auto scale = fixed.runtime_scalar ? Var("scale", std::make_shared<ir::ScalarType>(dtype)) : nullptr;
  const auto out = Var("out", tensor(size, fixed.load_rhs ? size / 4 : size, DataType::FP32));
  std::vector<ir::StmtPtr> body;
  const auto bind = [&](std::string name, const ir::ExprPtr& rhs, ir::TypePtr type = nullptr) {
    const auto result = Var(std::move(name), type ? std::move(type) : rhs->GetType());
    body.push_back(std::make_shared<ir::AssignStmt>(result, rhs, kSpan));
    return result;
  };
  const auto create = [&] {
    return registry.Create("tile.create", {pair(size, size)},
                           {{"target_memory", ir::MemorySpace::Vec}, {"dtype", dtype}}, kSpan);
  };
  if (kind == LoadCase::Overwritten) {
    const auto undefined = bind("undefined", create());
    bind("overwritten", registry.Create("tile.store", {undefined, pair(0, 0), a}, kSpan));
  }
  const auto load = [&](const ir::VarPtr& source, const ir::ExprPtr& start, int64_t rows, int64_t cols,
                        int64_t valid_cols, bool clamp = false) {
    return registry.Create("tile.load", {source, start, pair(rows, cols), pair(rows, valid_cols)},
                           {{"target_memory", ir::MemorySpace::Vec}, {"clamp", clamp}}, kSpan);
  };
  const auto source = kind == LoadCase::Aliased ? bind("alias", a) : a;
  const auto load_matrix =
      kind == LoadCase::Created ? create() : load(source, offset, size, size, size, clamp);
  const auto matrix =
      bind("matrix", load_matrix,
           kind == LoadCase::Widened ? load(a, pair(0, 0), size, size, size)->GetType() : nullptr);
  const auto with_producer = [&](ir::VarPtr operand) {
    for (const auto& op : fixed.matrix_unary) {
      operand = bind(op.substr(5), registry.Create(op, {operand}, kSpan));
    }
    if (fixed.scalar_operation) {
      const ir::ExprPtr value =
          scale ? ir::ExprPtr(scale) : std::make_shared<ir::ConstFloat>(2.0, dtype, kSpan);
      operand = bind("scaled", registry.Create(fixed.scalar_operation, {operand, value}, kSpan));
    }
    return operand;
  };
  const auto matrix_operand = fixed.producer_on_row ? matrix : with_producer(matrix);
  const auto row = bind("row", load(s, pair(0, 0), 1, size, kind == LoadCase::Clamped ? size / 2 : size));
  auto row_operand = fixed.neg_row ? bind("neg_row", registry.Create("tile.neg", {row}, kSpan)) : row;
  if (fixed.producer_on_row) row_operand = with_producer(row_operand);
  const auto operands = reversed ? std::vector<ir::ExprPtr>{row_operand, matrix_operand}
                                 : std::vector<ir::ExprPtr>{matrix_operand, row_operand};
  const auto product =
      fixed.skip_product ? matrix_operand : bind("product", registry.Create(operation, operands, kSpan));
  auto send = product;
  if (kind == LoadCase::Packed) {
    const auto packed = registry.Create("tile.move", {product},
                                        {{"target_memory", ir::MemorySpace::Vec},
                                         {"blayout", ir::TileLayout::col_major},
                                         {"slayout", ir::TileLayout::row_major}},
                                        kSpan);
    send = bind("packed", packed);
  } else if (kind == LoadCase::TPop) {
    const auto pop = registry.Create("tile.tpop_from_aic", {}, {{"split", ir::kSplitNone}}, kSpan);
    send = bind("received",
                std::make_shared<ir::Call>(pop->op_, pop->args_, pop->kwargs_, product->GetType(), kSpan));
  } else if (kind == LoadCase::Unknown) {
    // This operation is registered on Ascend, but lacks ordinary layout evidence.
    send = bind("other", registry.Create("tile.recip", {product}, kSpan));
  }
  const auto move = [&](std::string name, const ir::VarPtr& source, ir::MemorySpace space) {
    return bind(std::move(name), registry.Create("tile.move", {source}, {{"target_memory", space}}, kSpan));
  };
  const auto lhs_mat = move("lhs_mat", send, fixed.direct_l0 ? ir::MemorySpace::Left : ir::MemorySpace::Mat);
  const auto rhs_mat =
      rhs_gm
          ? bind("rhs_mat", registry.Create("tile.load",
                                            {rhs_gm, pair(0, 0), pair(size, size / 4), pair(size, size / 4)},
                                            {{"target_memory", ir::MemorySpace::Mat}}, kSpan))
          : move("rhs_mat", send, fixed.direct_l0 ? ir::MemorySpace::Right : ir::MemorySpace::Mat);
  const auto lhs = fixed.direct_l0 ? lhs_mat : move("lhs", lhs_mat, ir::MemorySpace::Left);
  const auto rhs = fixed.direct_l0 ? rhs_mat : move("rhs", rhs_mat, ir::MemorySpace::Right);
  const auto result = bind("result", registry.Create("tile.matmul", {lhs, rhs}, kSpan));
  const auto stored = bind("stored", registry.Create("tile.store", {result, pair(0, 0), out}, kSpan));
  body.push_back(std::make_shared<ir::ReturnStmt>(std::vector<ir::ExprPtr>{stored}, kSpan));
  const auto direction = kind == LoadCase::OutSource     ? ir::ParamDirection::Out
                         : kind == LoadCase::Overwritten ? ir::ParamDirection::InOut
                                                         : ir::ParamDirection::In;
  std::vector<std::pair<std::string, std::any>> attrs;
  if (split != ir::SplitMode::None) attrs.emplace_back("split", static_cast<int>(split));
  std::vector params{a, s, out};
  std::vector directions{direction, ir::ParamDirection::In, ir::ParamDirection::Out};
  if (rhs_gm) {
    params.push_back(rhs_gm);
    directions.push_back(ir::ParamDirection::In);
  }
  if (scale) {
    params.push_back(scale);
    directions.push_back(ir::ParamDirection::In);
  }
  const auto function = std::make_shared<ir::Function>(
      "loaded_fanout", std::move(params), std::move(directions), std::vector{out->GetType()},
      std::make_shared<ir::SeqStmts>(std::move(body), kSpan), kSpan, ir::FunctionType::InCore, std::nullopt,
      std::nullopt, std::move(attrs));
  return {std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{function}, "loaded_fanout", kSpan),
          matrix,
          row,
          product,
          {lhs_mat, rhs_mat},
          send};
}

struct TargetOptions {
  size_t pitches = 2;
  double pack = 6;
  ir::VarPtr selective_reader;
  bool private_baseline = false;
  bool unknown_price = false;
  bool copy_padding_as_bytes = false;
  bool forbid_identity = false;
  bool require_disjoint = false;
  bool no_private_storage = false;
  ir::VarPtr identity_rejected_reader;
  ir::VarPtr fallback_reader;
  ir::VarPtr decline_padded_at;
  uint64_t shared_scratch = 0;
  uint64_t direct_scratch = 0;
  uint64_t private_scratch = kPrivateScratch;
  double private_price = kPrivatePackCost;
  double padded_pack = 5;
  bool bad_adapter_marker = false;
  bool bad_copy_marker = false;
  bool support_add = false;
};

al::Representation Nz(const al::TensorFacts& facts, bool padded) {
  auto original = facts.declared;
  original.block = ir::TileLayout::col_major;
  original.scatter = ir::TileLayout::row_major;
  original.pitch_bytes = padded ? facts.shape[0] * 32 + 32 : 0;
  return original;
}

uint64_t ElementCount(const al::TensorFacts& facts) { return facts.valid[0] * facts.valid[1]; }

uint64_t TraversalRuns(const al::TensorFacts& facts, bool packed) {
  const auto rows = facts.valid[0];
  const auto cols = facts.valid[1];
  if (packed) {
    const auto panels = cols / 16;
    const auto tail = cols - panels * 16;
    return panels + (tail ? rows : 0);
  }
  return cols == facts.shape[1] ? 1 : rows;
}

uint64_t AllocationBytes(const al::TensorFacts& facts, const al::Representation& layout) {
  const uint64_t payload = facts.shape[0] * facts.shape[1] * 2;
  return layout.pitch_bytes == 0 ? payload : (facts.shape[1] / 16) * layout.pitch_bytes;
}

al::Recipe MakeRecipe(al::Work work, uint64_t output_bytes) {
  // The synthetic fixture represents instructions with fully known effects.
  return {{std::move(work)}, {output_bytes}, std::vector<al::Temporary>{}, true};
}

backend::LayoutImplementation SyntheticTarget(TargetOptions options) {
  const auto make_offers = [options](const ir::VarPtr& result, const bl::OperationFacts& facts) {
    std::vector<al::Offer> offers;
    if (!facts.access || !facts.output ||
        !std::all_of(facts.inputs.begin(), facts.inputs.end(),
                     [](const auto& input) { return input.tensor.has_value(); })) {
      return offers;
    }
    const auto declared = facts.output->declared;
    const auto output_bytes = AllocationBytes(*facts.output, declared);
    if (const auto* pointwise = std::get_if<ir::PointwiseSiteAccess>(&*facts.access)) {
      if (pointwise->scalar_op != ir::ObjectKind::Mul &&
          !(options.support_add && pointwise->scalar_op == ir::ObjectKind::Add)) {
        return offers;
      }
      std::vector<al::InputPort> inputs;
      for (const auto& arg : facts.inputs) inputs.push_back({arg.tensor->declared, true, std::nullopt});
      offers.push_back({inputs,
                        declared,
                        MakeRecipe({al::WorkKind::Pointwise,
                                    {},
                                    {},
                                    bl::Lowering::KeepOriginal,
                                    bl::Estimate{6, 4.0 * TraversalRuns(*facts.output, false)}},
                                   output_bytes),
                        true,
                        {}});
      for (size_t pitch = 0; pitch < options.pitches; ++pitch) {
        const auto out = Nz(*facts.output, pitch == 1);
        auto recipe = MakeRecipe({al::WorkKind::Pointwise,
                                  {},
                                  {},
                                  bl::Lowering::Explicit,
                                  bl::Estimate{6, 4.0 * TraversalRuns(*facts.output, true) + (pitch == 1)}},
                                 AllocationBytes(*facts.output, out));
        if (options.direct_scratch) {
          // These two temporaries are live together at the writer.
          const auto first = options.direct_scratch / 2;
          recipe.temporaries->push_back({out.space, first, 0, 0, {}});
          recipe.temporaries->push_back({out.space, options.direct_scratch - first, 0, 0, {}});
        }
        offers.push_back({inputs, out, std::move(recipe), false,
                          options.require_disjoint ? std::vector<size_t>{1} : std::vector<size_t>{}});
      }
      return offers;
    }

    const auto& input = *facts.inputs.at(0).tensor;
    if (input.declared == declared) return offers;
    for (size_t pitch = 0; pitch < options.pitches; ++pitch) {
      const bool fallback = result == options.fallback_reader;
      if (fallback && pitch == 0) continue;
      const auto required = Nz(input, pitch == 1);
      const bool byte_copy =
          (pitch == 0 && facts.output->shape == facts.output->valid) || options.copy_padding_as_bytes;
      const al::Work transfer{byte_copy ? al::WorkKind::ByteCopy : al::WorkKind::Transfer,
                              {},
                              {},
                              bl::Lowering::Explicit,
                              bl::Estimate{0, static_cast<double>(TraversalRuns(*facts.output, true))}};
      al::InputPort ordinary{required, false, std::nullopt};
      if (pitch == 0 && (result == options.selective_reader || options.forbid_identity)) {
        ordinary.sources = {input.declared};
        if (!options.forbid_identity) ordinary.sources->push_back(required);
      }
      offers.push_back({{ordinary},
                        declared,
                        MakeRecipe(transfer, output_bytes),
                        fallback || (pitch == 0 && !options.private_baseline),
                        {}});
      if (fallback || result == options.identity_rejected_reader) continue;

      al::Recipe local{{{al::WorkKind::Repack, 0, required, bl::Lowering::Explicit,
                         bl::Estimate{0, options.private_price * TraversalRuns(input, true) / 2}},
                        transfer},
                       {output_bytes},
                       std::vector<al::Temporary>{},
                       true};
      if (!options.no_private_storage) {
        local.temporaries->push_back({required.space, AllocationBytes(input, required), 0, 1, 0});
      }
      if (options.private_scratch) {
        local.temporaries->push_back({required.space, options.private_scratch, 0, 0,
                                      options.bad_adapter_marker ? std::optional<size_t>{42} : std::nullopt});
      }
      offers.push_back({{{input.declared, true, {}}},
                        declared,
                        std::move(local),
                        pitch == 0 && options.private_baseline,
                        {}});
    }
    if (result == options.identity_rejected_reader) {
      // The flat transfer variant only accepts bytes unpacked from NZ.
      const auto recipe =
          MakeRecipe({al::WorkKind::Transfer,
                      {},
                      {},
                      bl::Lowering::Explicit,
                      bl::Estimate{0, static_cast<double>(TraversalRuns(*facts.output, true))}},
                     output_bytes);
      offers.push_back(
          {{{input.declared, false, std::vector{Nz(input, false)}}}, declared, recipe, false, {}});
    }
    return offers;
  };
  return {
      [make_offers](const ir::CallPtr&, const ir::VarPtr& result, const bl::OperationFacts& facts) {
        auto offers = make_offers(result, facts);
        for (auto& offer : offers) {
          if (offer.declared) offer.recipe.actions.back().lowering = bl::Lowering::KeepOriginal;
        }
        return bl::OperationDescription{{{}, {}, facts.load_initialized || facts.access.has_value()},
                                        std::move(offers)};
      },
      [options](const al::TensorFacts& tensor, const al::Representation& from, const al::Representation& to,
                const bl::PlacementFacts& placement) -> std::optional<al::Recipe> {
        if (placement.source == options.decline_padded_at && to.pitch_bytes) return std::nullopt;
        const bool flat = from.scatter == ir::TileLayout::none_box;
        const bool padded_to_plain = options.selective_reader && from.pitch_bytes > 0 && to.pitch_bytes == 0;
        const bool unpack = options.identity_rejected_reader && !flat && from.pitch_bytes == 0 &&
                            to.scatter == ir::TileLayout::none_box;
        if (!unpack && (to.scatter == ir::TileLayout::none_box || (!flat && !padded_to_plain))) {
          return std::nullopt;
        }
        const auto runs = TraversalRuns(tensor, to.scatter != ir::TileLayout::none_box);
        std::optional<bl::Estimate> estimate;
        if (from.pitch_bytes) {
          estimate = bl::Estimate{0, 7.0 * runs / 2};
        } else if (to.pitch_bytes) {
          estimate = bl::Estimate{0, options.padded_pack * runs / 2};
        } else if (!options.unknown_price) {
          estimate = bl::Estimate{0, options.pack * runs / 2};
        }
        auto recipe = MakeRecipe({al::WorkKind::Repack, {}, {}, bl::Lowering::Explicit, estimate},
                                 AllocationBytes(tensor, to));
        if (options.shared_scratch || options.bad_copy_marker) {
          recipe.temporaries->push_back({to.space, options.shared_scratch, 0, 0,
                                         options.bad_copy_marker ? std::optional<size_t>{0} : std::nullopt});
        }
        return recipe;
      }};
}

al::ValueId FindValue(const al::LayoutAnalysis& graph, const ir::VarPtr& var) {
  for (size_t i = 0; i < graph.tensors.size(); ++i) {
    if (graph.tensors[i].definition == var && graph.tensors[i].field.empty())
      return static_cast<al::ValueId>(i);
  }
  assert(false && "fixture tile was not indexed");
  return 0;
}

void TestLoadedFanoutEvidence() {
  using Failure = al::PlacementFailure;
  for (const auto kind : {LoadCase::Ordinary, LoadCase::Offset, LoadCase::Clamped, LoadCase::Widened,
                          LoadCase::OutSource, LoadCase::Created, LoadCase::Aliased, LoadCase::Overwritten}) {
    const auto fixture = MakeLoadedFixture(kind);
    const auto graph = al::AnalyzeLayout(fixture.program);
    const auto& matrix = graph.tensors[FindValue(graph, fixture.matrix)];
    const auto& row = graph.tensors[FindValue(graph, fixture.row)];
    const auto product = FindValue(graph, fixture.product);
    const auto& producer = graph.tensors[product];
    const bool initialized =
        kind == LoadCase::Ordinary || kind == LoadCase::Offset || kind == LoadCase::Clamped;
    assert(matrix.storage.initialized.empty() == !initialized);
    assert(row.storage.initialized.empty() == (kind == LoadCase::Overwritten));
    assert(producer.storage.initialized.empty() == !initialized);
    if (initialized) {
      // Clamping proves the valid rectangle, even though the allocated tile
      // can overhang the read. Padding is outside that initialization proof.
      const auto expected = kind == LoadCase::Clamped ? 16 : 32;
      for (const auto& extent : matrix.storage.initialized) {
        const auto constant = ir::As<ir::ConstInt>(extent);
        assert(constant && constant->value_ == expected);
      }
      assert(matrix.storage.versions.data == matrix.defined_at);
    }
    assert(producer.users.size() == fixture.mat.size());
    for (size_t i = 0; i < fixture.mat.size(); ++i) {
      const auto use = producer.users[i];
      assert(use.site == graph.tensors[FindValue(graph, fixture.mat[i])].defined_at);
      assert(graph.CheckPlacement(product, producer.defined_at, use) ==
             (initialized ? Failure::None : Failure::Uninitialized));
    }
  }

  const auto loaded = MakeLoadedFixture();
  const auto independent = MakeFixture();
  const auto program = std::make_shared<ir::Program>(
      std::vector{loaded.program->GetFunction("loaded_fanout"), independent.program->GetFunction("fanout")},
      "loaded_scratch", kSpan);
  const auto instance = al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(program), SyntheticTarget({}));
  assert(instance.Baseline());
  const auto selected = instance.Resolve(*instance.Baseline());
  assert(selected.error == al::SolveError::None);
  const auto& graph = instance.Analysis();
  const auto matrix = FindValue(graph, loaded.matrix);
  const auto backing = selected.tensor_backings[matrix];
  assert(backing && selected.storage[*backing].bytes == 2048);
  const auto region = [&](const ir::VarPtr& value) {
    return graph.sites[graph.tensors[FindValue(graph, value)].defined_at].region;
  };
  // Fixed execution in the genuine graph still has unknown scratch. That
  // must fail its capacity proof without affecting an independent region.
  const auto unknown = region(loaded.matrix);
  const auto disjoint = region(independent.x);
  assert(selected.unknown_scratch == std::vector{unknown});
  const auto capacity = [&](al::RegionId id) {
    return al::CheckCapacity(selected.MemoryRegions({{id, ir::MemorySpace::Vec, 8192}}).front()).error;
  };
  assert(capacity(unknown) == al::SolveError::InvalidLifetime);
  assert(capacity(disjoint) == al::SolveError::None);
}

bool HasIssue(const al::LayoutInstance& instance, al::BuildIssue issue) {
  return std::any_of(instance.Diagnostics().begin(), instance.Diagnostics().end(),
                     [issue](const auto& diagnostic) { return diagnostic.issue == issue; });
}

double BaselineCost(const al::LayoutInstance& instance) {
  assert(instance.Baseline());
  auto numeric = instance.Numeric();
  for (size_t i = 0; i < numeric.operations.size(); ++i) {
    auto& choices = numeric.operations[i].choices;
    auto baseline = choices.at((*instance.Baseline())[i]);
    choices = {std::move(baseline)};
  }
  const auto solved = al::Solve(numeric);
  assert(solved.Feasible());
  return solved.score.cycles;
}

void TestBuildFanout() {
  const auto fixture = MakeFixture();
  for (const double pack : {6.0, 3.0}) {
    const auto instance =
        al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(fixture.program), SyntheticTarget({1, pack}));
    const auto& numeric = instance.Numeric();
    assert(instance.Analysis().program == fixture.program);
    assert(instance.Baseline() && numeric.operations.size() == 3);
    assert(BaselineCost(instance) == 14 + pack);
    const auto solved = al::Solve(numeric);
    assert(solved.Feasible() && solved.score.cycles == std::min(14 + pack, 18.0));
    assert(solved.choices[0] == (pack == 6 ? 1 : 0));
    assert(instance.Copies().size() == 1);
    const auto value = FindValue(instance.Analysis(), fixture.x);
    const auto& copy = instance.Copies().front();
    assert(copy.conversion.value == value &&
           copy.placement.after == instance.Analysis().tensors[value].defined_at);
    assert(copy.recipe.weighted_cycles == std::vector<double>{pack});
    assert(numeric.operations[1].choices[0].inputs[0].layout ==
           numeric.operations[2].choices[0].inputs[0].layout);
  }

  const auto instance =
      al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(fixture.program), SyntheticTarget({}));
  const auto& numeric = instance.Numeric();
  assert(instance.Baseline() && instance.Copies().size() == 2);
  for (size_t i = 1; i < numeric.operations.size(); ++i) {
    const auto& op = numeric.operations[i];
    assert(op.choices.size() == 4 && instance.Sites()[i].ports.size() == 1);
    assert(instance.Sites()[i].choices.size() == 4);
    assert(!op.choices[0].inputs[0].native && op.choices[1].inputs[0].native);
    assert(!op.choices[2].inputs[0].native && op.choices[3].inputs[0].native);
    for (const auto& choice : op.choices) assert(choice.inputs.size() == 1);
    const auto result = FindValue(instance.Analysis(), fixture.outputs[i - 1]);
    assert(op.output == result && numeric.values[result].native_boundary == 1);
    const auto& recipe = instance.Sites()[i].choices[0].recipe;
    assert(recipe.output.bytes == 2048);
    const auto& local = instance.Sites()[i].choices[3].recipe;
    assert(local.temporaries->at(0).bytes == 2112 && local.temporaries->at(0).last_action == 1);
  }
  assert(numeric.operations[1].output != numeric.operations[2].output);

  auto weighted_graph = al::AnalyzeLayout(fixture.program);
  weighted_graph.regions.front().executions = 2;
  const auto weighted =
      al::BuildLayoutCostModelForTesting(std::move(weighted_graph), SyntheticTarget({1, 6}));
  assert(BaselineCost(weighted) == 34);
  assert(weighted.Copies().size() == 1 && weighted.Copies().front().recipe.weighted_cycles[0] == 12);
}

void TestBuildLegality() {
  const auto fixture = MakeFixture();
  const auto x = FindValue(al::AnalyzeLayout(fixture.program), fixture.x);
  TargetOptions options;
  options.forbid_identity = true;
  const auto masked =
      al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(fixture.program), SyntheticTarget(options));
  const auto& value = masked.Numeric().values[x];
  assert(value.forbidden_targets[1] & (uint64_t{1} << 1));
  assert(!(value.forbidden_targets[0] & (uint64_t{1} << 1)));
  assert(BaselineCost(masked) == 20);

  options = {};
  options.private_baseline = true;
  options.unknown_price = true;
  options.pitches = 1;
  const auto unknown =
      al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(fixture.program), SyntheticTarget(options));
  assert(BaselineCost(unknown) == 30 && unknown.Copies().empty() && HasIssue(unknown, al::BuildIssue::Price));

  options = {};
  options.copy_padding_as_bytes = true;
  options.no_private_storage = true;
  const auto invalid =
      al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(fixture.program), SyntheticTarget(options));
  assert(BaselineCost(invalid) == 20 && invalid.Copies().size() == 1);
  assert(invalid.Numeric().operations[1].choices.size() == 1 && HasIssue(invalid, al::BuildIssue::Offer));

  const auto external = MakeFixture(false, false, true);
  options = {};
  options.private_baseline = true;
  options.pitches = 1;
  const auto missing =
      al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(external.program), SyntheticTarget(options));
  assert(BaselineCost(missing) == 20 && missing.Copies().empty() &&
         HasIssue(missing, al::BuildIssue::Placement));
  assert(missing.Numeric().operations[0].choices[0].inputs[0].native);
  const auto placement = std::find_if(
      missing.Diagnostics().begin(), missing.Diagnostics().end(),
      [](const al::BuildDiagnostic& diagnostic) { return diagnostic.issue == al::BuildIssue::Placement; });
  assert(placement != missing.Diagnostics().end() && placement->conversion && placement->use);
  assert(placement->placement_failure != al::PlacementFailure::None);

  const auto repeated = MakeFixture(false, true);
  const auto occurrences =
      al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(repeated.program), SyntheticTarget({}));
  const auto& operands = occurrences.Numeric().operations[0].choices[0].inputs;
  assert(operands.size() == 2 && operands[0].value == operands[1].value);
  const auto& binding = occurrences.Sites()[0];
  assert(occurrences.Analysis().sites[binding.site].uses[binding.ports[1].occurrence].slot == 1);

  const auto pinned = MakeFixture(false, false, false, true);
  const auto preserved =
      al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(pinned.program), SyntheticTarget({}));
  assert(preserved.Numeric().operations[0].choices.size() == 1 && BaselineCost(preserved) == 20);
  const auto fixed = MakeFixture(false, false, false, false, "tile.mul", true);
  for (size_t pitches : {1, 2}) {
    const auto original =
        al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(fixed.program), SyntheticTarget({pitches}));
    assert(HasIssue(original, al::BuildIssue::Fixed));
    assert(original.Numeric().values[FindValue(original.Analysis(), fixed.x)].native_boundary == 1);
    assert(BaselineCost(original) == 20);
    const auto selected = al::Solve(original.Numeric());
    assert(selected.Feasible() && selected.choices[0] == 0);
    assert(selected.score.cycles == (pitches == 1 ? 20 : 19));
  }

  options = {};
  options.require_disjoint = true;
  const auto implicit =
      al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(fixture.program), SyntheticTarget(options));
  assert(implicit.Numeric().operations[0].choices.size() == 1 && HasIssue(implicit, al::BuildIssue::Offer));
  const auto explicit_fixture = MakeFixture(false, false, false, false, "tile.col_expand_mul");
  const auto explicit_layout = al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(explicit_fixture.program),
                                                                  SyntheticTarget(options));
  assert(explicit_layout.Numeric().operations[0].choices.size() == 3);

  const auto unsupported = MakeFixture(false, false, false, false, "tile.add");
  const auto local =
      al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(unsupported.program), SyntheticTarget({}));
  assert(local.Numeric().operations.size() == 2 && HasIssue(local, al::BuildIssue::Fixed));
  assert(BaselineCost(local) == 10);
}

void TestRecipeEvidence() {
  const auto fixture = MakeFixture();
  const auto original = SyntheticTarget({});
  for (const auto estimate : std::vector<std::optional<bl::Estimate>>{
           std::nullopt, bl::Estimate{-1, 0}, bl::Estimate{0, std::numeric_limits<double>::infinity()}}) {
    auto target = original;
    target.DescribeOperation = [&](const auto& call, const auto& result, const auto& facts) {
      auto description = original.DescribeOperation(call, result, facts);
      if (result == fixture.x) {
        for (auto& offer : description.offers) {
          if (offer.declared) offer.recipe.actions.back().estimate = estimate;
        }
      }
      return description;
    };
    const auto instance =
        al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(fixture.program), target, true);
    assert(instance.Baseline() && instance.Numeric().operations.size() == 2);
    assert(HasIssue(instance, al::BuildIssue::Price));
    const auto value = FindValue(instance.Analysis(), fixture.x);
    const auto site = instance.Analysis().tensors[value].defined_at;
    const auto& evidence = instance.SiteEvidence()[site];
    assert(evidence.ordinary && evidence.offered > evidence.priced);
    assert(std::any_of(instance.Diagnostics().begin(), instance.Diagnostics().end(),
                       [&](const al::BuildDiagnostic& diagnostic) {
                         return diagnostic.site == site &&
                                diagnostic.fixed_reason == al::FixedReason::MissingOrdinaryOffer;
                       }));
  }

  auto target = original;
  target.DescribeOperation = [&](const auto& call, const auto& result, const auto& facts) {
    auto description = original.DescribeOperation(call, result, facts);
    if (result == fixture.x) {
      for (auto& offer : description.offers)
        offer.recipe.actions.back().lowering = bl::Lowering::KeepOriginal;
    }
    return description;
  };
  const auto instance = al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(fixture.program), target);
  assert(instance.Baseline() && instance.Numeric().operations.front().choices.size() == 1);
  assert(HasIssue(instance, al::BuildIssue::Offer));
  assert(instance.SiteEvidence().empty());
}

void TestPhysicalWriteEvidence() {
  const auto fixture = MakeFixture();
  const auto& native = fixture.program->functions_.begin()->second;
  const auto& native_body = ir::As<ir::SeqStmts>(native->body_)->stmts_;
  const auto& registry = ir::OpRegistry::GetInstance();
  for (bool through_abs : {false, true}) {
    const auto abs = registry.Create("tile.abs", {fixture.x}, kSpan);
    const auto intermediate = Var("absolute", abs->GetType());
    auto body = native_body;
    if (through_abs) {
      body.insert(body.begin() + 1, std::make_shared<ir::AssignStmt>(intermediate, abs, kSpan));
      for (size_t i = 0; i < fixture.outputs.size(); ++i) {
        const auto move =
            registry.Create("tile.move", {intermediate}, {{"target_memory", ir::MemorySpace::Mat}}, kSpan);
        body[i + 2] = std::make_shared<ir::AssignStmt>(fixture.outputs[i], move, kSpan);
      }
    }
    const auto fn = std::make_shared<ir::Function>(
        native->name_, native->params_, native->param_directions_, native->return_types_,
        std::make_shared<ir::SeqStmts>(std::move(body), kSpan), kSpan, native->func_type_);
    const auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{fn}, "evidence", kSpan);
    for (int control : {0, 1, 2, 3}) {
      const bool proof = control == 1 || control == 3;
      auto target = SyntheticTarget({});
      const auto describe = target.DescribeOperation;
      target.DescribeOperation = [&](const auto& call, const auto& result, const auto& facts) {
        auto description = describe(call, result, facts);
        if (result == intermediate) {
          // The mock abs has a checked write, but cannot manufacture
          // initialized data if its source had only logical coverage.
          description.ordinary = {
              {AllocationBytes(*facts.output, facts.output->declared)}, bl::kNoExtraWorkspace, true};
        }
        if (result != fixture.x) return description;
        description.ordinary = {{AllocationBytes(*facts.output, facts.output->declared)},
                                control != 3 ? bl::kNoExtraWorkspace : bl::FixedSiteMemory{},
                                control != 0};
        for (auto& offer : description.offers) {
          // A recipe's access flag cannot stand in for ordinary result evidence.
          if (offer.declared) offer.recipe.proves_valid_access = true;
          // The cheap alternative has known footprint and price but no write proof.
          if (!offer.declared) {
            offer.recipe.proves_valid_access = false;
            offer.recipe.actions.front().estimate = bl::Estimate{0, 0};
          }
        }
        if (control == 2) {
          // Two different rows claim the unchanged binding. Neither can
          // establish what that binding will write.
          description.offers.push_back(description.offers.front());
        }
        return description;
      };
      const auto instance = al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(program), target, true);
      const auto& graph = instance.Analysis();
      const auto source = FindValue(graph, through_abs ? intermediate : fixture.x);
      const auto writer = graph.tensors[FindValue(graph, fixture.x)].defined_at;
      const auto& evidence = instance.SiteEvidence()[graph.tensors[source].defined_at];
      assert(!graph.tensors[source].storage.initialized.empty() && evidence.readable_result == proof);
      assert(evidence.ordinary && evidence.ordinary->output.bytes);
      assert(instance.SiteEvidence()[writer].scratch_unknown == (control == 3));
      assert(instance.Copies().empty() == !proof);
      assert(std::any_of(instance.Diagnostics().begin(), instance.Diagnostics().end(),
                         [&](const al::BuildDiagnostic& diagnostic) {
                           return diagnostic.site == writer &&
                                  diagnostic.issue == al::BuildIssue::PhysicalAccess;
                         }));
      for (const auto& site : instance.Sites()) {
        if (site.site == writer) assert(site.choices.size() == 1);
      }
    }
  }
}

void TestPointwiseCostModelUsesOrderedAccessWithoutArithmetic() {
  const auto fixture = MakeFixture();
  auto graph = al::AnalyzeLayout(fixture.program);
  const auto writer = graph.tensors[FindValue(graph, fixture.x)].defined_at;
  std::get<ir::PointwiseSiteAccess>(*graph.sites[writer].access).scalar_op.reset();
  auto target = SyntheticTarget({});
  const auto describe = target.DescribeOperation;
  target.DescribeOperation = [&](const auto& call, const auto& result, const auto& facts) {
    if (result != fixture.x) return describe(call, result, facts);
    auto modeled = facts;
    std::get<ir::PointwiseSiteAccess>(*modeled.access).scalar_op = ir::ObjectKind::Mul;
    return describe(call, result, modeled);
  };
  const auto instance = al::BuildLayoutCostModelForTesting(std::move(graph), target);
  assert(instance.Baseline() && instance.Sites().front().site == writer &&
         instance.Sites().front().choices.size() == 3 && !HasIssue(instance, al::BuildIssue::Offer));
  assert(instance.Sites().front().choices.front().recipe.actions.back().lowering ==
         bl::Lowering::KeepOriginal);
}

void TestSourceSelectiveBuild() {
  for (bool side : {false, true}) {
    const auto fixture = MakeFixture(side);
    auto analysis = al::AnalyzeLayout(fixture.program);
    TargetOptions options;
    options.selective_reader = fixture.outputs[0];
    options.private_baseline = true;
    const auto instance = al::BuildLayoutCostModelForTesting(std::move(analysis), SyntheticTarget(options));
    assert(instance.Baseline());
    const auto& numeric = instance.Numeric();
    assert(numeric.operations[1].choices[0].inputs[0].native == !side);
    assert(!numeric.operations[2].choices[0].inputs[0].native);
    assert(HasIssue(instance, al::BuildIssue::SelectiveSharing) == !side);
    assert(instance.Copies().size() == (side ? 2 : 3));
    assert(al::Solve(numeric).Feasible());
  }
  const auto fixture = MakeFixture();
  auto analysis = al::AnalyzeLayout(fixture.program);
  const auto value = FindValue(analysis, fixture.x);
  TargetOptions options;
  options.selective_reader = fixture.outputs[0];
  const auto fixed = al::BuildLayoutCostModelForTesting(std::move(analysis), SyntheticTarget(options));
  assert(fixed.Baseline() && fixed.Numeric().operations.size() == 2);
  assert(fixed.Numeric().values[value].native_boundary == 1 && HasIssue(fixed, al::BuildIssue::Baseline));
  assert(fixed.Copies().size() == 2);
  for (const auto& binding : fixed.Copies()) assert(binding.conversion.source == 0);
}

void TestLateBoundaryIsLocal() {
  const auto affected = MakeFixture(false, false, false, false, "tile.mul", false, "affected");
  const auto independent = MakeFixture(false, false, false, false, "tile.mul", false, "independent");
  const auto program = std::make_shared<ir::Program>(
      std::vector{affected.program->GetFunction("affected"), independent.program->GetFunction("independent")},
      "two_fanouts", kSpan);
  for (size_t fallback = 0; fallback < 2; ++fallback) {
    auto analysis = al::AnalyzeLayout(program);
    const auto x = FindValue(analysis, affected.x);
    const auto kept_result = FindValue(analysis, affected.outputs[1 - fallback]);
    const auto fixed_result = FindValue(analysis, affected.outputs[fallback]);
    TargetOptions options;
    options.identity_rejected_reader = affected.outputs[1 - fallback];
    options.fallback_reader = affected.outputs[fallback];
    options.decline_padded_at = affected.x;
    const auto instance = al::BuildLayoutCostModelForTesting(std::move(analysis), SyntheticTarget(options));
    assert(instance.Baseline() && HasIssue(instance, al::BuildIssue::Baseline));
    assert(instance.Numeric().values[x].native_boundary == 1);
    assert(instance.Numeric().operations.size() == 5);
    for (const auto& op : instance.Numeric().operations) {
      assert(op.output != fixed_result);
      if (op.output == kept_result) {
        for (const auto& choice : op.choices) assert(choice.inputs[0].layout != 0);
      }
    }
    const auto solved = al::Solve(instance.Numeric());
    assert(solved.Feasible() && solved.score.cycles == 36);
  }
}

Pitch PitchOf(const al::Representation& representation) {
  if (representation.scatter == ir::TileLayout::none_box) return Flat;
  return representation.pitch_bytes ? Padded : Plain;
}

Plan PhysicalFanout(const al::LayoutInstance& instance, const al::SelectedPlan& selected,
                    const Fixture& fixture) {
  assert(selected.error == al::SolveError::None);
  const auto& graph = instance.Analysis();
  const auto x = FindValue(graph, fixture.x);
  const auto source_layout = instance.Numeric().operations[0].choices[selected.choices[0]].output_layout;
  std::map<al::BufferId, Storage> labels;
  labels[*selected.tensor_backings[x]] = Producer(PitchOf(*instance.Layouts(x)[source_layout]));
  for (size_t reader = 0; reader < fixture.outputs.size(); ++reader) {
    labels[*selected.tensor_backings[FindValue(graph, fixture.outputs[reader])]] = Mat(reader);
  }
  for (const auto& copy : selected.copies) {
    const auto binding = instance.Copies()[copy.binding].conversion;
    labels[copy.backing] = Shared(PitchOf(*instance.Layouts(binding.value)[binding.target]));
  }

  const auto end = ReturnEvent(fixture.geometry);
  Plan projected{{}, Timeline(end + 1), Timeline(end + 1)};
  std::map<size_t, size_t> timeline;
  for (const auto& event : selected.events) {
    if (!event.owner) {
      if (graph.sites[event.anchor].boundary == al::Boundary::Entry) timeline[event.time] = 0;
      if (graph.sites[event.anchor].boundary != al::Boundary::Return) continue;
      timeline[event.time] = end;
      for (size_t i = 0; i < event.reads.size(); ++i) {
        const auto read = event.reads[i];
        const auto kind = read == *selected.tensor_backings[x] ? ActionKind::SideRead : ActionKind::Return;
        if (kind == ActionKind::Return) assert(labels.at(read) == Mat(i));
        projected.actions.push_back({end, kind, labels.at(read), std::nullopt, Effect::Ordinary, 0});
      }
      continue;
    }
    size_t time = 1;
    ActionKind kind = ActionKind::Pack;
    if (const auto op = std::get_if<al::OpId>(&*event.owner)) {
      if (*op == 0) {
        time = 0;
        kind = ActionKind::Write;
      } else {
        const auto order = *op - 1;
        const auto reader = ReaderOrder(order, fixture.geometry);
        if (event.work == al::WorkKind::Repack) {
          const auto& recipe = instance.Sites()[*op].choices[selected.choices[*op]].recipe;
          labels[*event.write] = Private(PitchOf(*recipe.actions[event.step].execution_layout), reader);
          time = PackEvent(order);
        } else {
          time = TransferEvent(order);
          kind = ActionKind::Transfer;
        }
      }
    }
    timeline[event.time] = time;
    std::optional<Storage> read;
    if (kind != ActionKind::Write) {
      assert(event.reads.size() == 1);
      read = labels.at(event.reads.front());
    }
    projected.actions.push_back(
        {time, kind, read, labels.at(*event.write), Effect::Ordinary, event.cycles.value()});
  }
  std::sort(projected.actions.begin(), projected.actions.end());
  std::vector<al::BufferId> external;
  for (size_t i = 0; i < graph.tensors.size(); ++i) {
    if (graph.sites[graph.tensors[i].defined_at].boundary == al::Boundary::Entry) {
      external.push_back(*selected.tensor_backings[i]);
    }
  }
  for (al::BufferId id = 0; id < selected.storage.size(); ++id) {
    const auto& storage = selected.storage[id];
    if (std::find(external.begin(), external.end(), id) != external.end()) continue;
    const auto first = timeline.at(storage.first);
    const auto last = timeline.at(storage.last);
    auto& bytes = storage.space == ir::MemorySpace::Mat ? projected.mat : projected.vec;
    for (size_t event = first; event <= last; ++event) bytes[event] += *storage.bytes;
  }
  return projected;
}

void TestResolvedPhysicalFanout() {
  const auto fixture = MakeFixture();
  const auto instance =
      al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(fixture.program), SyntheticTarget({}));
  const auto oracle = PhysicalPlans({}, PhysicalRows({}));
  for (const al::Assignment& assignment :
       {al::Assignment{0, 0, 0}, al::Assignment{1, 0, 0}, al::Assignment{2, 2, 2}, al::Assignment{0, 1, 3},
        al::Assignment{0, 0, 2}}) {
    const auto selected = instance.Resolve(assignment);
    assert(Contains(oracle, PhysicalFanout(instance, selected, fixture)));
  }
  assert(instance.Resolve({0, 0}).error == al::SolveError::InvalidAssignment);
  assert(instance.Resolve({1, 2, 0}).error == al::SolveError::InvalidAssignment);

  const auto side = MakeFixture(true);
  const auto with_side =
      al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(side.program), SyntheticTarget({}));
  const auto selected = with_side.Resolve(*with_side.Baseline());
  const Scenario side_scenario{{Plain, Padded}, 6, true};
  assert(Contains(PhysicalPlans(side_scenario, PhysicalRows(side_scenario)),
                  PhysicalFanout(with_side, selected, side)));
  const auto source = *selected.tensor_backings[FindValue(with_side.Analysis(), side.x)];
  assert(selected.tensor_backings[FindValue(with_side.Analysis(), side.side)] == source);
  const auto copy = selected.copies.front().backing;
  assert(selected.storage[source].last > selected.storage[copy].last);
  assert(selected.copies.front().users.size() == 2);
}

al::CapacityReport Capacity(const al::SelectedPlan& plan, al::RegionId region, ir::MemorySpace space,
                            uint64_t capacity) {
  return al::CheckCapacity(plan.MemoryRegions({{region, space, capacity}}).front());
}

void TestAutomaticC2VReserve() {
  namespace pipe = ir::cross_core_pipe;
  const auto fixture = MakeFixture();
  auto function = ir::MutableCopy(fixture.program->GetFunction("fanout"));
  const auto& target = backend::Backend950::Instance();
  pipe::CrossCorePipeMetadata metadata;
  pipe::RecordObservedSlotSize(metadata.v2c, 4096);
  pipe::RecordObservedSlotSize(metadata.v2c, 1024);
  pipe::RecordObservedSlotSize(metadata.v2c, 4096);
  assert(metadata.v2c.observed_slot_sizes == std::vector<int64_t>({4096, 1024}));
  assert(metadata.v2c.has_inconsistent_slot_size);
  assert(pipe::TryGetAutomaticVecReserve(*function, metadata, target) == 0);

  metadata.c2v.has_ops = true;
  assert(!pipe::TryGetAutomaticVecReserve(*function, metadata, target));
  pipe::RecordObservedSlotSize(metadata.c2v, 2048);
  // The larger V2C payload sizes the common pipe, including the C2V ring.
  assert(pipe::TryGetAutomaticVecReserve(*function, metadata, target) == 8192);
  function->attrs_.emplace_back("slot_num", 3);
  assert(pipe::TryGetAutomaticVecReserve(*function, metadata, target) == 12288);

  const auto& registry = ir::OpRegistry::GetInstance();
  const auto crossing = [&](const char* name, const ir::VarPtr& source, ir::MemorySpace destination) {
    std::vector<std::pair<std::string, std::any>> kwargs{{"target_memory", destination}};
    if (destination == ir::MemorySpace::Vec) {
      kwargs.emplace_back("blayout", ir::TileLayout::row_major);
      kwargs.emplace_back("slayout", ir::TileLayout::none_box);
    }
    const auto move = registry.Create("tile.move", {source}, kwargs, kSpan);
    return std::make_shared<ir::AssignStmt>(Var(name, move->GetType()), move, kSpan);
  };
  const auto vec = ir::MemorySpace::Vec;
  const auto acc =
      Var("acc", std::make_shared<ir::TileType>(std::vector<int64_t>{16, 32}, DataType::FP32, std::nullopt,
                                                std::nullopt, ir::MemorySpace::Acc));
  const auto flat = Var("flat", Tile({32, 64}, {32, 64}));
  const auto small_flat = Var("small_flat", Tile({16, 32}, {16, 32}));
  const auto first = crossing("first", acc, vec);
  const auto second = crossing("second", acc, vec);
  const auto mat = crossing("mat", flat, ir::MemorySpace::Mat);
  const auto small_mat = crossing("small_mat", small_flat, ir::MemorySpace::Mat);
  const std::vector<pipe::PipeSite> sites{{first, first->value_, false},
                                          {second, second->value_, false},
                                          {mat, mat->value_, false},
                                          {small_mat, small_mat->value_, false}};
  function->attrs_.pop_back();
  const auto evidence = pipe::DescribeAutomaticPipeReservation(*function, sites, target, vec);
  // The earlier, larger V2C move sets the reservation and only C2V results have receipts.
  assert(evidence.bytes == 8192 && evidence.receipts == std::vector({first->var_.get(), second->var_.get()}));

  const auto cube = crossing("cube", mat->var_, ir::MemorySpace::Left);
  const std::vector<pipe::PipeSite> implicit{{cube, cube->value_, false}};
  const auto local = pipe::DescribeAutomaticPipeReservation(*function, implicit, target, vec);
  const auto global =
      pipe::DescribeAutomaticPipeReservation(*function, implicit, backend::Backend910::Instance(), vec);
  assert(!local.bytes && local.receipts.empty() && local.domain_local);
  assert(!global.bytes && !global.domain_local);
  auto opaque = implicit;
  opaque.push_back({first, first->value_, true});
  const auto unproved = pipe::DescribeAutomaticPipeReservation(*function, opaque, target, vec);
  assert(!unproved.bytes && !unproved.domain_local);

  function->attrs_.emplace_back("split", static_cast<int>(ir::SplitMode::UpDown));
  assert(!pipe::DescribeAutomaticPipeReservation(*function, sites, target, vec).bytes);

  al::SelectedPlan plan;
  plan.region_events = {2};
  plan.storage = {{0, vec, std::nullopt, 0, 0, {}, true, first->var_.get()},
                  {0, vec, std::nullopt, 1, 1, {}, true, second->var_.get()},
                  {0, vec, 256, 1, 1, {}}};
  std::vector<al::MemoryLimit> limits{
      {0, vec, 8448, evidence.bytes, {evidence.receipts.begin(), evidence.receipts.end()}}};
  const auto check = [&] { return al::CheckCapacity(plan.MemoryRegions(limits).front()); };
  assert(check().peak == 8448);
  assert(check().error == al::SolveError::None);
  auto& limit = limits.front();
  limit.bytes = 8447;
  assert(check().error == al::SolveError::FixedCapacity);
  limit.bytes = 8448;
  limit.fixed_reservation = std::nullopt;
  assert(check().error == al::SolveError::InvalidLifetime);
  limit.fixed_reservation = 0;
  assert(check().error == al::SolveError::InvalidLifetime);
  limit.fixed_reservation = evidence.bytes;
  // A distinct SSA definition with the same name and type has no receipt.
  const auto unrelated = Var(second->var_->name_hint_, second->var_->GetType());
  plan.storage[1].external_backing = unrelated.get();
  assert(check().error == al::SolveError::InvalidLifetime);
}

void TestResolvedCapacity() {
  const auto fixture = MakeFixture();
  constexpr al::RegionId region = 0;
  constexpr uint64_t vec_cap = 4160;
  constexpr uint64_t mat_cap = 4096;
  const std::vector<al::MemoryLimit> limits{{region, ir::MemorySpace::Vec, vec_cap},
                                            {region, ir::MemorySpace::Mat, mat_cap}};
  for (bool reject_copy : {false, true}) {
    TargetOptions options;
    options.pack = reject_copy ? 3 : 6;
    options.padded_pack = 9;
    options.shared_scratch = reject_copy ? 128 : 0;
    options.direct_scratch = reject_copy ? 0 : 256;
    const auto instance =
        al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(fixture.program), SyntheticTarget(options));
    const auto unconstrained = al::Solve(instance.Numeric());
    assert(unconstrained.Feasible() &&
           unconstrained.choices == al::Assignment({uint16_t(!reject_copy), 0, 0}));
    const auto original = instance.Resolve(unconstrained.choices);
    const auto conflict = Capacity(original, region, ir::MemorySpace::Vec, vec_cap);
    const auto x = FindValue(instance.Analysis(), fixture.x);
    assert(conflict.error == al::SolveError::Capacity && !conflict.conflicts.empty());
    if (reject_copy) {
      assert(conflict.conflicts.size() == 1);
      const auto copy = std::get<al::Conversion>(conflict.conflicts.front());
      assert(copy.value == x && copy.source == 0 && copy.target == 1);
      const auto& owners = original.storage[original.copies.front().backing].owners;
      assert(owners.size() == 1);
      const auto backing = std::get<al::Conversion>(owners.front());
      assert(backing.value == copy.value && backing.source == copy.source && backing.target == copy.target);
    } else {
      for (const auto& owner : conflict.conflicts) assert(std::get<al::OpId>(owner) == 0);
      const auto& owners = original.storage[*original.tensor_backings[x]].owners;
      assert(owners.size() == 1 && std::get<al::OpId>(owners.front()) == 0);
    }

    const auto memory = [&](const al::Assignment& assignment) {
      return instance.Resolve(assignment).MemoryRegions(limits);
    };
    const auto repaired = al::SolveWithCapacity(instance.Numeric(), memory, {}, al::Algorithm::Treewidth,
                                                std::nullopt, instance.Baseline());
    assert(repaired.Feasible() && repaired.choices == al::Assignment({uint16_t(reject_copy), 0, 0}));
    assert(repaired.stats.termination_reason == "capacity_repaired");
    assert(repaired.score.cycles == (reject_copy ? 18 : 20));
    const auto winner = instance.Resolve(repaired.choices);
    assert(Capacity(winner, region, ir::MemorySpace::Vec, vec_cap).error == al::SolveError::None);
    const auto mat = winner.MemoryRegions({{region, ir::MemorySpace::Mat, mat_cap}}).front();
    assert(mat.allocations.size() == 2 && al::CheckCapacity(mat).peak == mat_cap);
    for (const auto& allocation : mat.allocations) assert(allocation.owners.empty());
    assert(Capacity(winner, region, ir::MemorySpace::Mat, mat_cap - 1).error ==
           al::SolveError::FixedCapacity);
    if (reject_copy) {
      const auto impossible = al::SolveWithCapacity(
          instance.Numeric(),
          [&](const al::Assignment& choices) {
            return instance.Resolve(choices).MemoryRegions({{region, ir::MemorySpace::Mat, mat_cap - 1}});
          },
          {}, al::Algorithm::Treewidth, std::nullopt, instance.Baseline());
      assert(impossible.error == al::SolveError::FixedCapacity);
    }

    // Re-evaluating a loser cannot change the selected actions or storage.
    const auto later = memory(unconstrained.choices);
    assert(al::CheckCapacity(later.front()).error == al::SolveError::Capacity);
    const auto resolved_again = instance.Resolve(repaired.choices);
    assert(PhysicalFanout(instance, winner, fixture) == PhysicalFanout(instance, resolved_again, fixture));
  }

  TargetOptions private_pressure;
  private_pressure.private_price = 1;
  private_pressure.private_scratch = 128;
  const auto instance = al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(fixture.program),
                                                           SyntheticTarget(private_pressure));
  const auto unrestricted = al::Solve(instance.Numeric());
  assert(unrestricted.Feasible() && unrestricted.choices == al::Assignment({0, 1, 1}));
  const auto pending = instance.Resolve(unrestricted.choices);
  const auto conflicts = Capacity(pending, region, ir::MemorySpace::Vec, vec_cap);
  assert(conflicts.error == al::SolveError::Capacity && conflicts.conflicts.size() == 2);
  assert(std::get<al::OpId>(conflicts.conflicts[0]) == 1 && std::get<al::OpId>(conflicts.conflicts[1]) == 2);
  const auto source = *pending.tensor_backings[FindValue(instance.Analysis(), fixture.x)];
  const auto& last_pack = pending.events[pending.reads[3].event];
  assert(last_pack.work == al::WorkKind::Repack && pending.storage[source].last == last_pack.time);
  const auto repaired = al::SolveWithCapacity(
      instance.Numeric(),
      [&](const al::Assignment& choices) { return instance.Resolve(choices).MemoryRegions(limits); }, {},
      al::Algorithm::Treewidth, std::nullopt, instance.Baseline());
  assert(repaired.Feasible() && repaired.choices == al::Assignment({1, 0, 0}));
}

size_t FirstPeak(const al::MemoryRegion& memory) {
  auto live = memory.baseline;
  for (const auto& allocation : memory.allocations) {
    for (size_t i = allocation.first; i <= allocation.last; ++i) live[i] += allocation.bytes;
  }
  return static_cast<size_t>(std::max_element(live.begin(), live.end()) - live.begin());
}

void TestEqualPeaksAtDifferentEvents() {
  const auto fixture = MakeFixture();
  TargetOptions options;
  options.direct_scratch = 128;
  options.shared_scratch = 192;
  const auto instance =
      al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(fixture.program), SyntheticTarget(options));
  const auto shared = instance.Resolve({0, 0, 0});
  const auto direct = instance.Resolve({1, 0, 0});
  const auto shared_memory = shared.MemoryRegions({{0, ir::MemorySpace::Vec, 4288}}).front();
  const auto direct_memory = direct.MemoryRegions({{0, ir::MemorySpace::Vec, 4288}}).front();
  const auto shared_report = al::CheckCapacity(shared_memory);
  const auto direct_report = al::CheckCapacity(direct_memory);
  assert(shared_report.error == al::SolveError::None && shared_report.peak == 4288);
  assert(direct_report.error == al::SolveError::None && direct_report.peak == 4288);
  const auto shared_peak = FirstPeak(shared_memory);
  const auto direct_peak = FirstPeak(direct_memory);
  assert(shared_peak != direct_peak);
  assert(std::holds_alternative<al::Conversion>(*shared.events[shared_peak].owner));
  assert(std::get<al::OpId>(*direct.events[direct_peak].owner) == 0);
}

void TestUnknownCapacityAndMalformedRecipes() {
  const auto ordinary = MakeFixture(false, false, false, false, "tile.mul", false, "ordinary");
  const auto opaque = MakeFixture(false, false, false, false, "tile.mul", true, "opaque");
  const auto program = std::make_shared<ir::Program>(
      std::vector{ordinary.program->GetFunction("ordinary"), opaque.program->GetFunction("opaque")},
      "regions", kSpan);
  const auto instance = al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(program), SyntheticTarget({}));
  const auto selected = instance.Resolve(*instance.Baseline());
  const auto region = [&](const Fixture& fixture) {
    const auto& graph = instance.Analysis();
    return graph.sites[graph.tensors[FindValue(graph, fixture.x)].defined_at].region;
  };
  assert(region(ordinary) != region(opaque));
  assert(Capacity(selected, region(ordinary), ir::MemorySpace::Vec, 4160).error == al::SolveError::None);
  assert(Capacity(selected, region(opaque), ir::MemorySpace::Vec, 4160).error ==
         al::SolveError::InvalidLifetime);

  TargetOptions options;
  options.bad_adapter_marker = true;
  const auto bad_private =
      al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(ordinary.program), SyntheticTarget(options));
  assert(HasIssue(bad_private, al::BuildIssue::Offer) &&
         bad_private.Numeric().operations[1].choices.size() == 2);
  options = {};
  options.bad_copy_marker = true;
  options.private_baseline = true;
  const auto bad_copy =
      al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(ordinary.program), SyntheticTarget(options));
  assert(bad_copy.Copies().empty() && HasIssue(bad_copy, al::BuildIssue::Conversion));
  assert(bad_copy.Resolve(*bad_copy.Baseline()).error == al::SolveError::None);
}

void TestOrdinaryStorageEvidence() {
  const auto fixture = MakeLoadedFixture();
  TargetOptions options;
  options.private_baseline = true;
  const auto original = SyntheticTarget(options);
  for (bool modeled : {false, true}) {
    auto target = original;
    target.DescribeOperation = [&](const auto& call, const auto& result, const auto& facts) {
      auto description = original.DescribeOperation(call, result, facts);
      description.ordinary.memory.workspace = bl::FixedWorkspace{};
      if (result == fixture.matrix) description.ordinary.output.bytes = 2304;
      if (result == fixture.mat.front()) {
        description.ordinary.output = {std::nullopt, true};
        if (modeled) {
          for (auto& offer : description.offers) {
            if (offer.declared) offer.recipe.output = {std::nullopt, true};
          }
        } else {
          description.offers.clear();
        }
      }
      return description;
    };
    const auto instance = al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(fixture.program), target);
    assert(instance.Baseline());
    const auto selected = instance.Resolve(*instance.Baseline());
    const auto& graph = instance.Analysis();
    const auto matrix = FindValue(graph, fixture.matrix);
    const auto receipt = FindValue(graph, fixture.mat.front());
    assert(selected.error == al::SolveError::None && selected.unknown_scratch.empty());
    assert(selected.storage.at(*selected.tensor_backings[matrix]).bytes == 2304);
    const auto backing = *selected.tensor_backings[receipt];
    assert(selected.storage.at(backing).borrowed && !selected.storage.at(backing).bytes);
    assert(std::none_of(selected.events.begin(), selected.events.end(),
                        [&](const auto& event) { return event.write == backing; }));
    const auto site = graph.tensors[receipt].defined_at;
    const auto adapters = std::count_if(
        selected.events.begin(), selected.events.end(),
        [&](const auto& event) { return event.anchor == site && event.work == al::WorkKind::Repack; });
    assert(adapters == (modeled ? 1 : 0));
    const auto region = graph.sites[site].region;
    assert(Capacity(selected, region, ir::MemorySpace::Vec, 8192).error == al::SolveError::None);
    assert(Capacity(selected, region, ir::MemorySpace::Mat, 8192).error == al::SolveError::InvalidLifetime);
  }
}

void TestFixedCallsUseOnlyOrdinaryEvidence() {
  const auto& backend = backend::Backend950::Instance();
  const auto actual = backend::MakeAscendLayoutImplementation(backend);
  const auto fixture = MakeLoadedFixture(LoadCase::Ordinary, 128);
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO, false, ir::kDefaultRuntimeKind, false);
  context.EnterContext();
  for (const bool conflict : {false, true}) {
    size_t ordinary_queries = 0;
    size_t offer_queries = 0;
    size_t configured_matches = 0;
    size_t priced_offers = 0;
    auto provider = actual;
    provider.DescribeOperation = [&](const auto& call, const auto& result, const auto& facts) {
      auto description = actual.DescribeOperation(call, result, facts);
      if (result == fixture.matrix) {
        ++ordinary_queries;
        assert(facts.ordinary_only && description.offers.empty() &&
               description.ordinary.defines_valid_result);
        if (conflict) {
          // Even an extension returning contradictory retained contracts to
          // an ordinary-only query cannot certify the produced value.
          description.ordinary.output = {};
          const bl::InputPort port{facts.output->declared, true, {}};
          const bl::Work ordinary{bl::WorkKind::Transfer, {}, {}, bl::Lowering::KeepOriginal};
          for (const auto size :
               {std::optional<uint64_t>{}, std::optional<uint64_t>{32768}, std::optional<uint64_t>{33024}}) {
            auto recipe = MakeRecipe(ordinary, size.value_or(0));
            recipe.output.bytes = size;
            description.offers.push_back({{port}, facts.output->declared, recipe, true, {}});
          }
        }
      }
      if (result == fixture.product) {
        ++offer_queries;
        assert(!facts.ordinary_only);
        for (const auto& offer : description.offers) {
          if (!offer.declared && offer.recipe.actions.back().estimate) ++priced_offers;
        }
      }
      return description;
    };
    provider.CanLowerConfiguredOperation = [&](const auto& call, const auto& execution) {
      ++configured_matches;
      return actual.CanLowerConfiguredOperation(call, execution);
    };
    // A resolved GM window no longer implies a tuple boundary. Pin this
    // producer explicitly to exercise the ordinary-only provider contract.
    auto analysis = al::AnalyzeLayout(fixture.program);
    const auto load = analysis.tensors[FindValue(analysis, fixture.matrix)].defined_at;
    assert(!analysis.IsFixed(load) && analysis.sites[load].access);
    analysis.sites[load].boundary = al::Boundary::Tuple;
    const auto instance = al::BuildLayoutInstance(std::move(analysis), provider, true);
    assert(instance.Baseline() && ordinary_queries == 1 && offer_queries == 1);
    const auto& graph = instance.Analysis();
    const auto matrix = graph.tensors[FindValue(graph, fixture.matrix)].defined_at;
    const auto& evidence = instance.SiteEvidence()[matrix];
    assert(evidence.ordinary && evidence.offered == 0 && evidence.priced == 0);
    assert(evidence.readable_result == !conflict && (priced_offers > 0) == !conflict &&
           (configured_matches > 0) == !conflict);
    assert(std::any_of(
        instance.Diagnostics().begin(), instance.Diagnostics().end(), [&](const auto& diagnostic) {
          return diagnostic.site == matrix && diagnostic.fixed_reason == al::FixedReason::Boundary;
        }));
    const auto best = al::Solve(instance.Numeric());
    assert(best.Feasible());
    if (!conflict) {
      const auto result = al::MaterializeLayout(instance, instance.Resolve(best.choices), backend);
      assert(result && *result != fixture.program &&
             (*result)->functions_.size() == fixture.program->functions_.size());
    }
  }
  context.ExitContext();
}

void CheckAscendFanout(const backend::Backend& target, const LoadedFixture& fixture, int64_t size,
                       bool adapted) {
  const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(fixture.program), target, true);
  assert(instance.Analysis().program == fixture.program);
  assert(instance.Baseline() && instance.Numeric().operations.size() == (adapted ? 2 : 0) &&
         instance.Copies().empty());
  const auto selected = instance.Resolve(*instance.Baseline());
  assert(selected.error == al::SolveError::None && selected.copies.empty() &&
         selected.unknown_scratch.empty());
  const auto& graph = instance.Analysis();
  const auto backing = [&](const ir::VarPtr& var) {
    return *selected.tensor_backings[FindValue(graph, var)];
  };
  const auto bytes = static_cast<uint64_t>(size * size) * DataType::BF16.GetByte();
  const auto row_bytes = static_cast<uint64_t>(size) * DataType::BF16.GetByte();
  assert(selected.storage[backing(fixture.matrix)].bytes == bytes);
  assert(selected.storage[backing(fixture.row)].bytes == row_bytes);
  const auto source = backing(fixture.send);
  std::vector<al::BufferId> private_buffers;
  for (const auto& mat : fixture.mat) {
    const auto mat_backing = backing(mat);
    assert(selected.storage[mat_backing].borrowed && !selected.storage[mat_backing].bytes);
    assert(selected.storage[mat_backing].HasExternalBacking(mat.get()));
    const auto site = graph.tensors[FindValue(graph, mat)].defined_at;
    if (!adapted) {
      const auto& evidence = instance.SiteEvidence()[site];
      assert(evidence.ordinary && evidence.ordinary->output.borrowed && evidence.offered == 0 &&
             evidence.priced == 0 && !evidence.scratch_unknown);
      assert(evidence.ordinary->direct_configured_inputs ==
             (&target == &backend::Backend950::Instance() ? std::vector<bool>{true} : std::vector<bool>{}));
      const auto event = std::find_if(selected.events.begin(), selected.events.end(),
                                      [&](const auto& candidate) { return candidate.anchor == site; });
      assert(event != selected.events.end() && !event->work && !event->write &&
             event->reads == std::vector{source} && event->workspace.empty());
      continue;
    }
    const auto binding = std::find_if(instance.Sites().begin(), instance.Sites().end(),
                                      [&](const auto& candidate) { return candidate.site == site; });
    assert(binding != instance.Sites().end() && binding->choices.size() == 1);
    const auto& recipe = binding->choices.front().recipe;
    assert(recipe.actions.back().lowering == bl::Lowering::KeepOriginal && recipe.output.borrowed);
    assert(recipe.actions.size() == 2);
    std::vector<al::PlanEvent> actions;
    for (const auto& event : selected.events) {
      if (event.anchor == site && event.work) actions.push_back(event);
    }
    assert(actions.size() == recipe.actions.size());
    const auto& push = actions.back();
    assert(push.work == al::WorkKind::Transfer && !push.write && push.reads.size() == 1);
    const auto& repack = actions.front();
    assert(repack.work == al::WorkKind::Repack && repack.write && repack.reads == std::vector{source});
    const auto& layout = recipe.actions.front().execution_layout;
    assert(layout && layout->space == ir::MemorySpace::Vec && layout->block == ir::TileLayout::col_major &&
           layout->scatter == ir::TileLayout::row_major);
    assert(recipe.temporaries && recipe.temporaries->size() == 1);
    assert(push.reads.front() == *repack.write);
    const auto& scratch = selected.storage[*repack.write];
    assert(scratch.space == ir::MemorySpace::Vec && scratch.bytes == bytes && scratch.first == repack.time &&
           scratch.last == push.time);
    private_buffers.push_back(*repack.write);
  }
  assert(!adapted || (private_buffers.size() == 2 && selected.storage[private_buffers[0]].last <
                                                         selected.storage[private_buffers[1]].first));
  const auto region = selected.storage[source].region;
  const auto vec = Capacity(selected, region, ir::MemorySpace::Vec, target.GetMemSize(ir::MemorySpace::Vec));
  assert(vec.error == al::SolveError::None && vec.peak == 2 * bytes + row_bytes);
  assert(Capacity(selected, region, ir::MemorySpace::Mat, target.GetMemSize(ir::MemorySpace::Mat)).error ==
         al::SolveError::InvalidLifetime);
}

ir::ForStmtPtr WrapLayoutLoop(std::vector<ir::StmtPtr> statements, int64_t start, int64_t stop, int64_t step,
                              ir::ForKind kind = ir::ForKind::Sequential) {
  const auto body =
      std::make_shared<ir::ControlFlowBody>(std::move(statements), std::vector<ir::ExprPtr>{}, kSpan);
  return std::make_shared<ir::ForStmt>(Var("i", std::make_shared<ir::ScalarType>(DataType::INDEX)),
                                       ir::MakeIndexConst(start, kSpan), ir::MakeIndexConst(stop, kSpan),
                                       ir::MakeIndexConst(step, kSpan), std::vector<ir::IterArgPtr>{}, body,
                                       std::vector<ir::VarPtr>{}, kSpan, kind);
}

void TestA5FlatTransferGeometry() {
  const auto& a5 = backend::Backend950::Instance();
  const auto& a2a3 = backend::Backend910::Instance();
  const auto tile = [](int64_t cols, ir::MemorySpace space, bool full = true, bool canonical = true) {
    const std::vector<ir::ExprPtr> shape{ir::MakeIndexConst(16, kSpan), ir::MakeIndexConst(cols, kSpan)};
    auto view = ir::tile_view_semantics::GetImplicitTileView(shape, space);
    view.pad = ir::PadValue::zero;
    if (!full) view.valid_shape[1] = ir::MakeIndexConst(cols - 1, kSpan);
    if (!canonical) {
      view.blayout = ir::TileLayout::row_major;
      view.slayout = ir::TileLayout::none_box;
    }
    return std::make_shared<ir::TileType>(shape, DataType::BF16, std::nullopt, view, space);
  };
  const auto push = [](const ir::TileTypePtr& source, int split = 0) {
    return ir::OpRegistry::GetInstance().Create("tile.tpush_to_aic", {Var("source", source)},
                                                {{"split", split}}, kSpan);
  };
  const auto flat = tile(16, ir::MemorySpace::Vec);
  const auto mat = tile(16, ir::MemorySpace::Mat);
  // A BF16 row fills one 32-byte panel. Every row therefore occupies the
  // same bytes under flat ND addressing and the single NZ panel.
  assert(backend::CanA5TransferFlatPanel(a5, push(flat), mat));
  assert(!backend::CanA5TransferFlatPanel(a2a3, push(flat), mat));
  assert(!backend::CanA5TransferFlatPanel(a5, push(flat, 1), mat));
  assert(!backend::CanA5TransferFlatPanel(a5, push(tile(16, ir::MemorySpace::Vec, false)), mat));
  assert(!backend::CanA5TransferFlatPanel(a5, push(flat), tile(16, ir::MemorySpace::Mat, true, false)));
  assert(!backend::CanA5TransferFlatPanel(a5, push(tile(32, ir::MemorySpace::Vec)),
                                          tile(32, ir::MemorySpace::Mat)));
}

void TestAscendNestedStaticFanout() {
  const auto& target = backend::Backend950::Instance();
  const auto fixture =
      MakeLoadedFixture(LoadCase::Ordinary, 128, ir::SplitMode::None, "tile.col_expand_mul", DataType::FP32);
  const auto original = fixture.program->GetFunction("loaded_fanout");
  const auto& statements = ir::As<ir::SeqStmts>(original->body_)->stmts_;
  // Keep two real GM loads and the three coupled sites in the same loop body.
  const std::vector<ir::StmtPtr> fanout(statements.begin(), statements.begin() + 5);
  const auto program = [&](std::vector<ir::StmtPtr> body) {
    auto function = ir::MutableCopy(original);
    function->return_types_.clear();
    function->body_ = std::make_shared<ir::SeqStmts>(std::move(body), kSpan);
    return std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{function}, "nested_fanout", kSpan);
  };
  const auto build = [&](std::vector<ir::StmtPtr> body) {
    return al::BuildLayoutInstance(al::AnalyzeLayout(program(std::move(body))), target);
  };
  const auto nest = [&](std::vector<ir::StmtPtr> body) {
    return WrapLayoutLoop({WrapLayoutLoop(std::move(body), 0, 3, 1)}, 0, 2, 1);
  };
  constexpr al::RegionId kDomain = 0;
  constexpr auto kVec = ir::MemorySpace::Vec;
  const auto vec_capacity = target.GetMemSize(kVec);
  for (bool buffer : {false, true}) {
    ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                            ir::MemoryPlanner::PyPTO, false, ir::kDefaultRuntimeKind, buffer);
    context.EnterContext();
    const auto flat = build(fanout);
    const auto nested = build({nest(fanout)});
    const auto& graph = nested.Analysis();
    const auto product = graph.tensors[FindValue(graph, fixture.product)].defined_at;
    const auto region = graph.sites[product].region;
    assert(graph.regions[region].executions == 6 && !graph.IsFixed(product));
    for (const auto* instance : {&flat, &nested}) {
      const auto& ops = instance->Numeric().operations;
      assert(instance->Baseline() && ops.size() == 3);
      assert(ops[0].choices.size() == 3);
      assert(ops[1].choices.size() == 3 && ops[2].choices.size() == 3);
    }
    auto unpriced_gap = backend::A5LayoutPricing{};
    unpriced_gap.fifo.source_gap.reset();
    const auto unpriced = al::BuildLayoutInstance(
        al::AnalyzeLayout(graph.program), backend::MakeAscendLayoutImplementation(target, unpriced_gap));
    const auto& alternatives = unpriced.Numeric().operations;
    assert(alternatives.size() == 3 && alternatives[0].choices.size() == 3 &&
           alternatives[1].choices.size() == 2 && alternatives[2].choices.size() == 2);
    const auto& choices = flat.Numeric().operations;
    for (uint16_t producer = 0; producer < choices[0].choices.size(); ++producer) {
      for (uint16_t first = 0; first < choices[1].choices.size(); ++first) {
        for (uint16_t second = 0; second < choices[2].choices.size(); ++second) {
          const al::Assignment assignment{producer, first, second};
          const auto flat_plan = flat.Resolve(assignment);
          const auto nested_plan = nested.Resolve(assignment);
          assert(flat_plan.error == nested_plan.error);
          if (nested_plan.error != al::SolveError::None) continue;
          assert(nested_plan.unknown_scratch.empty());
          const auto peak = Capacity(nested_plan, kDomain, kVec, vec_capacity);
          assert(peak.error == al::SolveError::None);
          assert(peak.peak == Capacity(flat_plan, kDomain, kVec, vec_capacity).peak);
          assert(Capacity(nested_plan, kDomain, kVec, peak.peak).error == al::SolveError::None);
          const auto below = Capacity(nested_plan, kDomain, kVec, peak.peak - 1).error;
          assert(below == al::SolveError::Capacity || below == al::SolveError::FixedCapacity);
          assert(nested_plan.copies.size() == flat_plan.copies.size());
        }
      }
    }
    const auto shared = nested.Resolve({0, 1, 1});
    assert(shared.error == al::SolveError::None && shared.copies.size() == 1 &&
           shared.copies.front().users.size() == 2);
    const auto ordinary = al::MaterializeLayout(nested, nested.Resolve(*nested.Baseline()), target);
    assert(ordinary && *ordinary == graph.program);
    const auto ordinary_outer = ir::As<ir::ForStmt>(
        ir::As<ir::SeqStmts>(graph.program->GetFunction("loaded_fanout")->body_)->stmts_.front());
    const auto inner = [&](const ir::ProgramPtr& program) {
      const auto root = ir::As<ir::SeqStmts>(program->GetFunction("loaded_fanout")->body_);
      assert(root && root->stmts_.size() == 1);
      const auto outer = ir::As<ir::ForStmt>(root->stmts_.front());
      assert(outer && outer->loop_var_ == ordinary_outer->loop_var_ && outer->stop_ == ordinary_outer->stop_);
      assert(outer->body_->stmts_->stmts_.size() == 1);
      const auto loop = ir::As<ir::ForStmt>(outer->body_->stmts_->stmts_.front());
      const auto original = ir::As<ir::ForStmt>(ordinary_outer->body_->stmts_->stmts_.front());
      assert(loop && loop->loop_var_ == original->loop_var_ && loop->stop_ == original->stop_ &&
             loop->hardware_loop_policy_ == original->hardware_loop_policy_);
      return loop->body_->stmts_->stmts_;
    };
    const auto packed = al::MaterializeLayout(nested, shared, target);
    assert(packed && (*packed)->functions_.size() == 1);
    const auto packed_body = inner(*packed);
    assert(packed_body.size() == 6);
    const auto call_at = [](const auto& statements, size_t index) {
      const auto assignment = ir::As<ir::AssignStmt>(statements.at(index));
      assert(assignment);
      const auto call = ir::As<ir::Call>(assignment->value_);
      assert(call);
      return call;
    };
    const auto pack_var = ir::As<ir::AssignStmt>(packed_body[3])->var_;
    assert(ir::IsOp(call_at(packed_body, 3), "tile.move") &&
           call_at(packed_body, 3)->args_.front() == fixture.product);
    assert(call_at(packed_body, 4)->args_.front() == pack_var &&
           call_at(packed_body, 5)->args_.front() == pack_var);
    auto inconsistent = shared;
    ++*inconsistent.storage[shared.copies.front().backing].bytes;
    assert(!al::MaterializeLayout(nested, inconsistent, target));
    assert(inner(graph.program).size() == 5);

    if (!buffer) {
      // The same inner block can create its NZ destination directly. Both
      // readers must use that SSA result without an intervening conversion.
      const auto direct = nested.Resolve({1, 1, 1});
      assert(direct.error == al::SolveError::None && direct.copies.empty());
      const auto result = al::MaterializeLayout(nested, direct, target);
      assert(result && (*result)->functions_.size() == 1);
      const auto body = inner(*result);
      assert(body.size() == 5 && ir::IsOp(call_at(body, 2), "tile.col_expand_mul"));
      const auto invocation = call_at(body, 2);
      const auto produced = ir::As<ir::AssignStmt>(body[2])->var_;
      assert(invocation->args_[0] == fixture.matrix && invocation->args_[1] == fixture.row);
      assert(la::HasLayout(produced->GetType(), *nested.Layouts(FindValue(graph, fixture.product))[1]));
      assert(call_at(body, 3)->args_.front() == produced && call_at(body, 4)->args_.front() == produced);
    }
    const auto limits = al::LayoutMemoryLimits(nested, target);
    assert(limits.size() == 1 && limits.front().region == kDomain && limits.front().space == kVec &&
           limits.front().bytes == vec_capacity);
    const al::Assignment padded_choices{2, 2, 2};
    const auto solved_production = al::SolveLayout(nested, target);
    assert(solved_production.Feasible() && solved_production.choices == padded_choices);
    const auto plain = nested.Resolve({1, 1, 1});
    const auto padded = nested.Resolve(padded_choices);
    assert(plain.error == al::SolveError::None && padded.error == al::SolveError::None);
    const auto plain_peak = Capacity(plain, kDomain, kVec, vec_capacity).peak;
    const auto padded_peak = Capacity(padded, kDomain, kVec, vec_capacity).peak;
    assert(padded_peak == plain_peak + 512);
    assert(Capacity(plain, kDomain, kVec, plain_peak).error == al::SolveError::None);
    assert(Capacity(padded, kDomain, kVec, plain_peak).error == al::SolveError::Capacity);

    const auto& binding = nested.Copies()[shared.copies.front().binding];
    assert(binding.placement.executions == 6);
    for (size_t step = 0; step < binding.recipe.recipe.actions.size(); ++step) {
      const auto& estimate = *binding.recipe.recipe.actions[step].estimate;
      assert(binding.recipe.weighted_cycles[step] == estimate.setup_once + 6 * estimate.recurring_cycles);
    }
    for (const auto& site : nested.Sites()) {
      for (const auto& recipe : site.choices) {
        for (size_t step = 0; step < recipe.recipe.actions.size(); ++step) {
          const auto& estimate = *recipe.recipe.actions[step].estimate;
          assert(recipe.weighted_cycles[step] == estimate.setup_once + 6 * estimate.recurring_cycles);
        }
      }
    }
    const auto capacity = [&](const al::Assignment& assignment) {
      return nested.Resolve(assignment).MemoryRegions({{kDomain, kVec, vec_capacity}});
    };
    const auto solved = al::SolveWithCapacity(nested.Numeric(), capacity, {}, al::Algorithm::Treewidth,
                                              std::nullopt, nested.Baseline());
    assert(solved.Feasible());
    context.ExitContext();
  }

  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO, false, ir::kDefaultRuntimeKind, false);
  context.EnterContext();
  const auto count = [&](const al::LayoutInstance& instance) {
    const auto& graph = instance.Analysis();
    return graph.regions[graph.sites[graph.tensors[FindValue(graph, fixture.product)].defined_at].region]
        .executions;
  };
  const auto one = build({WrapLayoutLoop(fanout, 4, 2, -2)});
  assert(count(one) == 1 && one.Numeric().operations.front().choices.size() == 3);
  const auto zero = build({WrapLayoutLoop(fanout, 2, 4, -2)});
  assert(count(zero) == 0 && zero.Numeric().operations.empty() && zero.Baseline());
  const auto zero_plan = zero.Resolve(*zero.Baseline());
  const auto zero_backing = zero_plan.tensor_backings[FindValue(zero.Analysis(), fixture.product)];
  assert(zero_backing && zero_plan.storage[*zero_backing].bytes == 128 * 128 * 4);

  const auto overflow = build(
      {WrapLayoutLoop({WrapLayoutLoop(fanout, 0, 3, 1)}, 0, std::numeric_limits<int64_t>::max() - 1, 1)});
  assert(!count(overflow) && overflow.Numeric().operations.empty());
  const auto parallel =
      build({WrapLayoutLoop({WrapLayoutLoop(fanout, 0, 3, 1)}, 0, 2, 1, ir::ForKind::Parallel)});
  assert(count(parallel) == 6 && parallel.Numeric().operations.empty());
  auto escaped = fanout;
  escaped.insert(escaped.begin() + 3, std::make_shared<ir::ContinueStmt>(kSpan));
  assert(build({nest(escaped)}).Numeric().operations.empty());

  const auto& registry = ir::OpRegistry::GetInstance();
  const auto extent = [](int64_t row, int64_t col) {
    return std::make_shared<ir::MakeTuple>(
        std::vector<ir::ExprPtr>{ir::MakeIndexConst(row, kSpan), ir::MakeIndexConst(col, kSpan)}, kSpan);
  };
  // A write through the imported InOut handle makes its previous
  // iteration's value ineligible for the original-read-only proof.
  auto gm_modified = fanout;
  const auto store =
      registry.Create("tile.store", {fixture.product, extent(0, 0), original->params_[0]}, kSpan);
  gm_modified.push_back(std::make_shared<ir::EvalStmt>(store, kSpan));
  auto writes_input = ir::MutableCopy(program({nest(gm_modified)})->GetFunction("loaded_fanout"));
  writes_input->param_directions_[0] = ir::ParamDirection::InOut;
  const auto dirty =
      al::BuildLayoutInstance(al::AnalyzeLayout(std::make_shared<ir::Program>(
                                  std::vector<ir::FunctionPtr>{writes_input}, "interfering_write", kSpan)),
                              target);
  assert(dirty.Analysis().tensors[FindValue(dirty.Analysis(), fixture.matrix)].storage.initialized.empty());
  assert(dirty.Copies().empty());

  const auto load_row = ir::As<ir::AssignStmt>(fanout[1])->value_;
  const auto captured = Var("captured", load_row->GetType());
  const auto alias = Var("read_capture", load_row->GetType());
  auto live_body = fanout;
  live_body.insert(live_body.begin(), std::make_shared<ir::AssignStmt>(alias, captured, kSpan));
  const auto outer_live =
      build({std::make_shared<ir::AssignStmt>(captured, load_row, kSpan), nest(live_body)});
  const auto live_plan = outer_live.Resolve(*outer_live.Baseline());
  const auto& live_graph = outer_live.Analysis();
  const auto& backing = live_plan.storage[*live_plan.tensor_backings[FindValue(live_graph, captured)]];
  assert(live_plan.error == al::SolveError::None && backing.region == kDomain && backing.bytes == 512);
  assert(live_plan.events.back().anchor == live_graph.regions[1].exit_site &&
         backing.last == live_plan.events.back().time);
  const auto one_plan = one.Resolve(*one.Baseline());
  const auto live_peak = Capacity(live_plan, kDomain, kVec, vec_capacity);
  assert(live_peak.error == al::SolveError::None &&
         live_peak.peak == Capacity(one_plan, kDomain, kVec, vec_capacity).peak + 512);

  // A dead explicit allocation still occupies the pool at its reservation,
  // even under a statically zero-trip loop.
  const auto create = registry.Create("tile.create", {extent(1, 128)},
                                      {{"target_memory", kVec}, {"dtype", DataType::FP32}}, kSpan);
  const auto type = ir::As<ir::TileType>(create->GetType());
  const auto pin =
      std::make_shared<ir::MemRef>(Var("pin", ir::GetPtrType()), 0, vec_capacity + 1, kSpan, true);
  const auto pinned = Var(
      "dead_pin", std::make_shared<ir::TileType>(type->shape_, type->dtype_, pin, type->tile_view_, kVec));
  const auto over = build(
      {WrapLayoutLoop({std::make_shared<ir::AssignStmt>(pinned, create, kSpan)}, 0, 0, 1), nest(fanout)});
  assert(Capacity(over.Resolve(*over.Baseline()), kDomain, kVec, vec_capacity).error ==
         al::SolveError::FixedCapacity);

  auto stale_body = fanout;
  const auto refine = registry.Create(
      "tile.set_validshape",
      {fixture.product, ir::MakeIndexConst(128, kSpan), ir::MakeIndexConst(128, kSpan)}, kSpan);
  stale_body.insert(stale_body.begin() + 4, std::make_shared<ir::EvalStmt>(refine, kSpan));
  const auto stale = build({nest(stale_body)});
  const auto& stale_graph = stale.Analysis();
  const auto value = FindValue(stale_graph, fixture.product);
  const auto second = stale_graph.tensors[FindValue(stale_graph, fixture.mat[1])].defined_at;
  assert(stale_graph.CheckPlacement(value, stale_graph.tensors[value].defined_at, {second, 0}) ==
         al::PlacementFailure::Descriptor);
  assert(stale.Resolve({0, 1, 1}).error != al::SolveError::None);

  const auto matrix_type = ir::As<ir::TileType>(fixture.matrix->GetType());
  const auto conflict =
      Var("conflicting", std::make_shared<ir::TileType>(matrix_type->shape_, matrix_type->dtype_, pin,
                                                        matrix_type->tile_view_, kVec));
  const auto conflicting_move =
      registry.Create("tile.move", {conflict}, {{"target_memory", ir::MemorySpace::Mat}}, kSpan);
  auto conflicting_body = fanout;
  const auto conflicting_use = Var("conflicting_use", conflicting_move->GetType());
  conflicting_body.push_back(std::make_shared<ir::AssignStmt>(conflict, fixture.matrix, kSpan));
  conflicting_body.push_back(std::make_shared<ir::AssignStmt>(conflicting_use, conflicting_move, kSpan));
  const auto aliased = build({nest(conflicting_body)});
  const auto& alias_graph = aliased.Analysis();
  const auto bad = FindValue(alias_graph, conflict);
  const auto reader = alias_graph.tensors[FindValue(alias_graph, conflicting_use)].defined_at;
  assert(alias_graph.CheckPlacement(bad, alias_graph.tensors[bad].defined_at, {reader, 0}) ==
         al::PlacementFailure::UnknownStorage);
  context.ExitContext();
}

void TestAscendMixedRegions() {
  const auto& target = backend::Backend950::Instance();
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO, false, ir::kDefaultRuntimeKind, false);
  context.EnterContext();
  const auto type = std::make_shared<ir::ScalarType>(DataType::BOOL);
  const auto predicate = Var("predicate", type);
  const auto bound = Var("bound", std::make_shared<ir::ScalarType>(DataType::INDEX));
  const auto no = std::make_shared<ir::ConstBool>(false, kSpan);
  const auto yes = std::make_shared<ir::ConstBool>(true, kSpan);
  const auto fixture = [] {
    return MakeLoadedFixture(LoadCase::Ordinary, 128, ir::SplitMode::None, "tile.col_expand_mul",
                             DataType::FP32);
  };
  const auto first = fixture();
  const auto second = fixture();
  const auto suffix = fixture();
  const auto fanout = [](const LoadedFixture& fixture) {
    const auto fn = fixture.program->GetFunction("loaded_fanout");
    const auto& stmts = ir::As<ir::SeqStmts>(fn->body_)->stmts_;
    return std::vector<ir::StmtPtr>(stmts.begin(), stmts.begin() + 5);
  };
  const auto body = [](std::vector<ir::StmtPtr> statements = {}, std::vector<ir::ExprPtr> yields = {}) {
    return std::make_shared<ir::ControlFlowBody>(std::move(statements), std::move(yields), kSpan);
  };
  const auto branch = [&](const ir::ExprPtr& condition, std::vector<ir::StmtPtr> then_stmts,
                          std::vector<ir::StmtPtr> else_stmts = {}) {
    return std::make_shared<ir::IfStmt>(condition, body(std::move(then_stmts)), body(std::move(else_stmts)),
                                        std::vector<ir::VarPtr>{}, kSpan);
  };
  const auto program = [&](std::vector<ir::StmtPtr> stmts) {
    auto fn = ir::MutableCopy(first.program->GetFunction("loaded_fanout"));
    for (const auto* fixture : {&second, &suffix}) {
      const auto other = fixture->program->GetFunction("loaded_fanout");
      fn->params_.insert(fn->params_.end(), other->params_.begin(), other->params_.end());
      fn->param_directions_.insert(fn->param_directions_.end(), other->param_directions_.begin(),
                                   other->param_directions_.end());
    }
    fn->params_.insert(fn->params_.end(), {predicate, bound});
    fn->param_directions_.insert(fn->param_directions_.end(), 2, ir::ParamDirection::In);
    fn->return_types_.clear();
    fn->body_ = std::make_shared<ir::SeqStmts>(std::move(stmts), kSpan);
    return std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{fn}, "mixed_regions", kSpan);
  };
  const auto analyze = [&](std::vector<ir::StmtPtr> stmts) {
    return al::AnalyzeLayout(program(std::move(stmts)));
  };
  const auto build = [&](std::vector<ir::StmtPtr> stmts) {
    return al::BuildLayoutInstance(analyze(std::move(stmts)), target);
  };
  const auto producer = [](const al::LayoutInstance& instance, const LoadedFixture& fixture) {
    const auto& graph = instance.Analysis();
    return graph.tensors[FindValue(graph, fixture.product)].defined_at;
  };
  const auto& statements = fanout(first);
  auto pipeline = ir::MutableCopy(WrapLayoutLoop(statements, 0, 2048, 1, ir::ForKind::Pipeline));
  pipeline->attrs_ = {{ir::kPipelineStagesAttr, 1}};
  const auto while_body = [&](const ir::ExprPtr& initial, std::vector<ir::StmtPtr> stmts) {
    const ir::IterArgPtr iter = std::make_shared<ir::IterArg>("keep_going", type, initial, kSpan);
    return std::make_shared<ir::WhileStmt>(iter, std::vector{iter}, body(std::move(stmts), {no}),
                                           std::vector{Var("done", type)}, kSpan);
  };
  auto mixed_body = std::vector<ir::StmtPtr>{
      WrapLayoutLoop({branch(predicate, {while_body(predicate, {pipeline})}, fanout(second))}, 0, 2, 1)};
  const auto mixed = build(mixed_body);
  const auto suffix_body = fanout(suffix);
  mixed_body.insert(mixed_body.end(), suffix_body.begin(), suffix_body.end());
  const auto with_suffix = build(std::move(mixed_body));
  const auto& graph = mixed.Analysis();
  const auto nested = producer(mixed, first);
  const auto sibling = producer(mixed, second);
  const auto after_while = producer(with_suffix, suffix);
  const auto& region = graph.regions[graph.sites[nested].region];
  assert(!region.executions && region.local_executions == 2048 && region.relative_executions == 2048);
  assert(!graph.IsFixed(nested) && !graph.IsFixed(sibling));
  assert(with_suffix.Analysis().IsFixed(after_while) && with_suffix.Numeric().operations.size() == 6);
  const auto& numeric = mixed.Numeric().operations;
  assert(mixed.Baseline() && numeric.size() == 6);
  for (const auto& operation : numeric) assert(operation.choices.size() == 3);
  const auto selected = mixed.Resolve({0, 1, 1, 0, 1, 1});
  assert(selected.error == al::SolveError::None);
  assert(selected.unknown_scratch.empty() && selected.copies.size() == 2);
  for (const auto& copy : selected.copies) {
    const auto& priced = mixed.Copies()[copy.binding];
    const auto factor = priced.placement.after == nested ? 2048 : 1;
    assert(!priced.placement.executions && copy.users.size() == 2);
    assert(priced.recipe.weighted_cycles[0] ==
           factor * priced.recipe.recipe.actions[0].estimate->recurring_cycles);
    const auto branch_region = graph.sites[priced.placement.after].region;
    for (const auto& user : copy.users) assert(graph.sites[user.site].region == branch_region);
  }
  constexpr auto vec = ir::MemorySpace::Vec;
  const auto limit = target.GetMemSize(vec);
  const auto twin = build(statements);
  const auto peak = Capacity(selected, 0, vec, limit);
  assert(peak.error == al::SolveError::None &&
         peak.peak == Capacity(twin.Resolve({0, 1, 1}), 0, vec, limit).peak);
  assert(Capacity(selected, 0, vec, peak.peak - 1).error == al::SolveError::Capacity);

  const auto disabled = std::make_shared<ir::WhileStmt>(no, std::vector<ir::IterArgPtr>{}, body(statements),
                                                        std::vector<ir::VarPtr>{}, kSpan);
  const auto unreachable = build({disabled});
  const auto& unreachable_graph = unreachable.Analysis();
  assert(unreachable_graph.regions[unreachable_graph.sites[producer(unreachable, first)].region].executions ==
         0);
  assert(unreachable.Numeric().operations.empty());

  auto dynamic = ir::MutableCopy(WrapLayoutLoop({branch(yes, statements)}, 0, 1, 1));
  dynamic->stop_ = bound;
  const auto dynamic_body = branch(predicate, {dynamic});
  const auto dynamic_instance = build({dynamic_body});
  const auto& dynamic_graph = dynamic_instance.Analysis();
  const auto& dynamic_region =
      dynamic_graph.regions[dynamic_graph.sites[producer(dynamic_instance, first)].region];
  assert(!dynamic_region.executions && dynamic_region.relative_executions == 1);
  assert(dynamic_instance.Numeric().operations.size() == 3);

  for (int depth : {7, 96}) {
    auto deep = statements;
    for (int level = 0; level < depth; ++level) {
      deep = level % 2 == 0 ? std::vector<ir::StmtPtr>{branch(yes, std::move(deep))}
                            : std::vector<ir::StmtPtr>{WrapLayoutLoop(std::move(deep), 0, 1, 1)};
    }
    const auto instance = build({branch(predicate, std::move(deep))});
    const auto& graph = instance.Analysis();
    const auto& region = graph.regions[graph.sites[producer(instance, first)].region];
    assert(!region.executions && region.relative_executions == 1 &&
           instance.Numeric().operations.size() == 3);
  }

  auto overlapping = ir::MutableCopy(ir::ForStmtPtr(pipeline));
  overlapping->attrs_ = {{ir::kPipelineStagesAttr, 2}};
  assert(build({branch(predicate, {overlapping})}).Numeric().operations.empty());
  overlapping->kind_ = ir::ForKind::Sequential;
  overlapping->attrs_ = {{ir::kSoftwarePipelineSlotsAttr, 2}};
  assert(build({branch(predicate, {overlapping})}).Numeric().operations.empty());

  // A known setup cost is comparable in the straight-line twin. The
  // dynamic choice cannot exchange it against unknown recurring savings.
  auto setup = backend::MakeAscendLayoutImplementation(target);
  const auto describe = setup.DescribeOperation;
  setup.DescribeOperation = [&](const ir::CallPtr& call, const ir::VarPtr& var, const auto& facts) {
    auto description = describe(call, var, facts);
    for (auto& offer : description.offers) {
      if (ir::IsOp(call, "tile.col_expand_mul") && !offer.declared) {
        offer.recipe.actions.back().estimate->setup_once = 10;
      }
    }
    return description;
  };
  const auto with_setup = al::BuildLayoutInstance(analyze({dynamic_body}), setup);
  assert(with_setup.Numeric().operations.front().choices.size() == 1 &&
         HasIssue(with_setup, al::BuildIssue::Price));
  assert(al::BuildLayoutInstance(analyze(statements), setup).Numeric().operations.front().choices.size() ==
         3);
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto zero = ir::MakeIndexConst(0, kSpan);
  const auto origin = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{zero, zero}, kSpan);
  const auto out = first.program->GetFunction("loaded_fanout")->params_[2];
  const auto store = registry.Create("tile.store", {first.product, origin, out}, kSpan);
  auto dirty_arm = statements;
  dirty_arm.push_back(std::make_shared<ir::EvalStmt>(store, kSpan));
  const auto independent = build({branch(predicate, dirty_arm, fanout(second))});
  assert(independent.Numeric().operations.size() == 6);
  const auto repeated = build({WrapLayoutLoop({branch(predicate, dirty_arm, fanout(second))}, 0, 2, 1)});
  assert(repeated.Copies().size() == 4);

  const auto prefix = fanout(suffix)[1];
  const auto row = suffix.row;
  const auto joined_first = Var("joined_first", row->GetType());
  const auto joined_second = Var("joined_second", row->GetType());
  const auto joined =
      std::make_shared<ir::IfStmt>(predicate, body(statements, {row, row}), body(fanout(second), {row, row}),
                                   std::vector{joined_first, joined_second}, kSpan);
  const auto yields = build({prefix, joined});
  const auto& yield_graph = yields.Analysis();
  const auto yield_plan = yields.Resolve(*yields.Baseline());
  assert(yield_plan.error == al::SolveError::None);
  const auto row_id = FindValue(yield_graph, row);
  const auto row_backing = yield_plan.tensor_backings[row_id];
  assert(row_backing && yield_plan.tensor_backings[FindValue(yield_graph, joined_first)] == row_backing &&
         yield_plan.tensor_backings[FindValue(yield_graph, joined_second)] == row_backing);
  const auto& users = yield_graph.tensors[row_id].users;
  assert(users.size() == 4);
  for (size_t i = 0; i < users.size(); ++i) {
    const auto& use = yield_graph.sites[users[i].site].uses[users[i].occurrence];
    assert(use.kind == al::UseKind::Yield && use.slot == i % 2 && use.fixed);
  }
  const auto yield_peak = Capacity(yield_plan, 0, vec, limit);
  const auto single_peak = Capacity(twin.Resolve(*twin.Baseline()), 0, vec, limit);
  assert(yield_peak.error == al::SolveError::None && yield_peak.peak == single_peak.peak + 512);
  context.ExitContext();
}

void TestAscendRetainedLoadAndCast() {
  const auto& target = backend::Backend950::Instance();
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO);
  context.EnterContext();
  const auto fixture =
      MakeLoadedFixture(LoadCase::Offset, 128, ir::SplitMode::None, "tile.col_expand_mul", DataType::FP16);
  const auto original = fixture.program->GetFunction("loaded_fanout");
  const auto& statements = ir::As<ir::SeqStmts>(original->body_)->stmts_;
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto offset = Var("runtime_row", std::make_shared<ir::ScalarType>(DataType::INDEX));
  const auto scale = Var(
      "scale", std::make_shared<ir::TensorType>(std::vector<int64_t>{1, 128}, DataType::FP32, std::nullopt));
  const auto row = ir::As<ir::AssignStmt>(statements[1]);
  const auto old_row_load = ir::As<ir::Call>(row->value_);
  const ir::CallPtr row_load = registry.Create(
      "tile.load", {scale, old_row_load->args_[1], old_row_load->args_[2], old_row_load->args_[3]},
      old_row_load->kwargs_, kSpan);
  const auto fp32 = Var("fp32_scale", row_load->GetType());
  auto load = ir::MutableCopy(ir::As<ir::Call>(ir::As<ir::AssignStmt>(statements[0])->value_));
  const auto zero = ir::MakeIndexConst(0, kSpan);
  load->args_[1] = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{offset, zero}, kSpan);
  backend::A5LayoutPricing prices;
  prices.fifo.source_gap = 0;
  const auto provider = backend::MakeAscendLayoutImplementation(target, prices);
  for (const auto& [mode, saturation] : {std::pair{1, 0}, std::pair{5, 0}, std::pair{1, 1}}) {
    const auto cast = registry.Create(
        "tile.cast", {fp32},
        {{"target_type", DataType::FP16}, {"mode", mode}, {"saturation_mode", saturation}}, kSpan);
    std::vector<ir::StmtPtr> body{std::make_shared<ir::AssignStmt>(fixture.matrix, load, kSpan),
                                  std::make_shared<ir::AssignStmt>(fp32, row_load, kSpan),
                                  std::make_shared<ir::AssignStmt>(fixture.row, cast, kSpan)};
    body.insert(body.end(), statements.begin() + 2, statements.begin() + 5);
    auto fn = ir::MutableCopy(original);
    fn->params_.insert(fn->params_.end(), {offset, scale});
    fn->param_directions_.insert(fn->param_directions_.end(), 2, ir::ParamDirection::In);
    fn->return_types_.clear();
    fn->body_ =
        std::make_shared<ir::SeqStmts>(std::vector<ir::StmtPtr>{WrapLayoutLoop(body, 0, 2, 1)}, kSpan);
    const auto program =
        std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{fn}, "retained_load", kSpan);
    const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(program), provider, true);
    const auto& graph = instance.Analysis();
    const auto site_for = [&](const ir::VarPtr& var) {
      return graph.tensors[FindValue(graph, var)].defined_at;
    };
    const auto read = site_for(fixture.matrix);
    const auto converted = site_for(fixture.row);
    assert(graph.sites[read].retained_load && graph.sites[read].access);
    assert(!std::get<ir::LoadSiteAccess>(*graph.sites[read].access).independently_bounded);
    assert(instance.SiteEvidence()[read].readable_result);
    assert(instance.SiteEvidence()[converted].readable_result);
    const auto& ops = instance.Numeric().operations;
    assert(ops.size() == 3 && ops[0].choices.size() == 3 && ops[1].choices.size() == 3 &&
           ops[2].choices.size() == 3);
    const auto padded = instance.Resolve({2, 2, 2});
    assert(padded.error == al::SolveError::None && padded.unknown_scratch.empty() && padded.copies.empty());
    const auto rebuilt = al::MaterializeLayout(instance, padded, target);
    assert(rebuilt);
    const auto top = ir::As<ir::SeqStmts>((*rebuilt)->GetFunction("loaded_fanout")->body_);
    const auto loop = ir::As<ir::ForStmt>(top->stmts_.front());
    // The selected consumer still reads the original load and the authored
    // cast, including the cast's rounding and saturation attributes.
    assert(loop->body_->stmts_->stmts_[0] == body[0]);
    assert(loop->body_->stmts_->stmts_[2] == body[2]);
  }
  context.ExitContext();
}

void TestAscendShortPointwiseResults() {
  const auto& target = backend::Backend950::Instance();
  const auto& registry = ir::OpRegistry::GetInstance();
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO, false, ir::kDefaultRuntimeKind, false);
  context.EnterContext();
  const auto pair = [](int64_t rows, int64_t columns) {
    return std::make_shared<ir::MakeTuple>(
        std::vector<ir::ExprPtr>{ir::MakeIndexConst(rows, kSpan), ir::MakeIndexConst(columns, kSpan)}, kSpan);
  };
  enum class Case { Add, Cast, Masked, Stale };
  for (const auto& [test, columns] :
       std::array{std::pair{Case::Add, 64}, std::pair{Case::Add, 128}, std::pair{Case::Add, 192},
                  std::pair{Case::Add, 256}, std::pair{Case::Cast, 16}, std::pair{Case::Masked, 16},
                  std::pair{Case::Stale, 64}}) {
    const auto valid_columns = test == Case::Masked ? 8 : columns;
    const auto dtype = test == Case::Cast ? DataType::FP16 : DataType::BF16;
    const auto gm =
        Var("gm", std::make_shared<ir::TensorType>(std::vector<int64_t>{16, columns}, dtype, std::nullopt));
    std::vector<ir::StmtPtr> body;
    const auto bind = [&](const char* name, const ir::CallPtr& call) {
      const auto value = Var(name, call->GetType());
      body.push_back(std::make_shared<ir::AssignStmt>(value, call, kSpan));
      return value;
    };
    const auto input = bind(
        "input", registry.Create("tile.load", {gm, pair(0, 0), pair(16, columns), pair(16, valid_columns)},
                                 {{"target_memory", ir::MemorySpace::Vec}}, kSpan));
    const auto change_validity = [&](const ir::VarPtr& value, int64_t extent) {
      return registry.Create("tile.set_validshape",
                             {value, ir::MakeIndexConst(16, kSpan), ir::MakeIndexConst(extent, kSpan)},
                             kSpan);
    };
    if (test == Case::Stale) bind("narrowed_input", change_validity(input, columns / 2));
    const auto op =
        test == Case::Cast
            ? registry.Create("tile.cast", {input}, {{"target_type", DataType::FP32}, {"mode", 1}}, kSpan)
            : registry.Create("tile.add", {input, input}, kSpan);
    const auto result = bind("result", op);
    const auto send = test == Case::Masked ? bind("widened", change_validity(result, columns)) : result;
    for (const char* name : {"first", "second"}) {
      bind(name, registry.Create("tile.move", {send}, {{"target_memory", ir::MemorySpace::Mat}}, kSpan));
    }
    const auto function = std::make_shared<ir::Function>(
        "short_pointwise", std::vector{gm}, std::vector{ir::ParamDirection::In}, std::vector<ir::TypePtr>{},
        std::make_shared<ir::SeqStmts>(std::move(body), kSpan), kSpan, ir::FunctionType::InCore);
    const auto program =
        std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{function}, "short_pointwise", kSpan);
    const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(program), target, true);
    const auto& graph = instance.Analysis();
    const auto tensor = FindValue(graph, result);
    const auto& value = graph.tensors[tensor];
    const auto& evidence = instance.SiteEvidence()[value.defined_at];
    assert(evidence.ordinary && evidence.ordinary->defines_valid_result && !evidence.scratch_unknown);
    assert(evidence.readable_result == (test != Case::Stale));
    if (test == Case::Cast) {
      auto provider = backend::MakeAscendLayoutImplementation(target);
      provider.DescribeOperation = [describe = provider.DescribeOperation](const auto& call, const auto& var,
                                                                           const auto& facts) {
        if (!ir::IsOp(call, "tile.cast")) return describe(call, var, facts);
        auto fixed = facts;
        fixed.context.uses_pypto_planner = false;
        auto description = describe(call, var, fixed);
        description.ordinary.memory.workspace.reset();
        return description;
      };
      const auto unknown = al::BuildLayoutInstance(graph, provider, true);
      const auto& observed = unknown.SiteEvidence()[value.defined_at];
      assert(observed.readable_result && observed.scratch_unknown && unknown.Copies().size() == 2);
      assert(al::SolveLayout(unknown, target).error == al::SolveError::InvalidLifetime);
    }
    if (test == Case::Stale) {
      // Both occurrences of the same argument still need their own current version.
      const auto& source = graph.tensors[FindValue(graph, input)];
      const auto& uses = graph.sites[value.defined_at].uses;
      assert(std::count_if(uses.begin(), uses.end(), [&](const auto& use) {
               return use.operand == input && !use.HasCurrentInitialization(source.storage.versions);
             }) == 2);
    }
    if (test == Case::Masked) {
      assert(ir::ValidExtentsEqual(value.storage.initialized, ir::GetValidShape(value.descriptor)));
      const auto& widened = graph.tensors[FindValue(graph, send)];
      assert(!instance.SiteEvidence()[widened.defined_at].readable_result);
    }
    assert(instance.Baseline());
    const auto ordinary = al::MaterializeLayout(instance, instance.Resolve(*instance.Baseline()), target);
    assert(ordinary && *ordinary == program);
    const bool full = test == Case::Add || test == Case::Cast;
    const auto copies_of_result = std::count_if(instance.Copies().begin(), instance.Copies().end(),
                                                [&](const auto& copy) {
                                                  return copy.conversion.value == tensor;
                                                });
    assert(copies_of_result == (full ? 2 : 0));
    if (!full) {
      assert(instance.Copies().empty());
      continue;
    }
    const auto bytes_per_element = test == Case::Cast ? 4 : 2;
    const bool tail = columns * bytes_per_element % 256 != 0;
    for (size_t op_index = 0; op_index < instance.Sites().size(); ++op_index) {
      const auto& site = instance.Sites()[op_index];
      if (site.site == value.defined_at) {
        const auto& declared = site.choices[(*instance.Baseline())[op_index]].recipe;
        assert(declared.proves_valid_access == !tail);
      }
    }
    for (const auto& binding : instance.Copies()) {
      const auto& conversion = binding.conversion;
      if (conversion.value != tensor) {
        assert(conversion.value == FindValue(graph, input));
        continue;
      }
      assert(binding.placement.after == value.defined_at);
      const auto& action = binding.recipe.recipe.actions.front();
      assert(action.call_template && (action.lowering == bl::Lowering::Configured) == tail);
      auto forced = *instance.Baseline();
      for (size_t i = 0; i < forced.size(); ++i) {
        const auto& operation = instance.Numeric().operations[i];
        if (operation.output == tensor) continue;
        const auto choice =
            std::find_if(operation.choices.begin(), operation.choices.end(), [&](const auto& candidate) {
              return candidate.inputs.size() == 1 && candidate.inputs.front().value == tensor &&
                     candidate.inputs.front().layout == conversion.target;
            });
        assert(choice != operation.choices.end());
        forced[i] = static_cast<uint16_t>(choice - operation.choices.begin());
      }
      const auto plan = instance.Resolve(forced);
      assert(plan.error == al::SolveError::None && plan.copies.size() == 1);
      const auto& shared = plan.copies.front();
      assert(shared.users.size() == 2);
      const auto& allocation = plan.storage[shared.backing];
      const auto write = std::find_if(plan.events.begin(), plan.events.end(),
                                      [&](const auto& event) { return event.write == shared.backing; });
      assert(write != plan.events.end() && write->anchor == value.defined_at &&
             write->time == allocation.first);
      size_t last_read = 0;
      for (const auto& read : plan.reads) {
        if (read.backing == shared.backing) last_read = std::max(last_read, plan.events[read.event].time);
      }
      assert(allocation.first < last_read && last_read == allocation.last);
      const auto peak =
          Capacity(plan, allocation.region, ir::MemorySpace::Vec, target.GetMemSize(ir::MemorySpace::Vec));
      assert(peak.error == al::SolveError::None);
      assert(al::MaterializeLayout(instance, plan, target));
    }
  }
  context.ExitContext();
}

void TestDefaultUnaryOffersRequireBackendEvidence() {
  const auto& target = backend::Backend950::Instance();
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO);
  context.EnterContext();
  const backend::LayoutImplementation unmodeled{
      [](const auto&, const auto&, const auto&) { return bl::OperationDescription{}; },
      [](const auto&, const auto&, const auto&, const auto&) -> std::optional<bl::Recipe> {
        return std::nullopt;
      }};
  for (const std::string operation : {"tile.sqrt", "tile.relu"}) {
    FixedOperations fixed;
    fixed.matrix_unary = {operation};
    const auto fixture = MakeLoadedFixture(LoadCase::Ordinary, 128, ir::SplitMode::None,
                                           "tile.col_expand_mul", DataType::FP16, false, fixed);
    auto graph = al::AnalyzeLayout(fixture.program);
    const auto writer = std::find_if(graph.sites.begin(), graph.sites.end(), [&](const auto& site) {
      const auto call = ir::As<ir::Call>(site.invocation);
      return call && ir::IsOp(call, operation);
    });
    assert(writer != graph.sites.end() && std::holds_alternative<ir::PointwiseSiteAccess>(*writer->access));
    const auto site = static_cast<al::SiteId>(writer - graph.sites.begin());
    const auto none = al::BuildLayoutInstance(graph, unmodeled, true);
    assert(none.SiteEvidence()[site].offered == 0 && none.SiteEvidence()[site].scratch_unknown);
    const auto supported = al::BuildLayoutInstance(graph, target, true);
    assert(supported.SiteEvidence()[site].ordinary && supported.SiteEvidence()[site].readable_result &&
           supported.SiteEvidence()[site].offered == 7);
    if (operation == "tile.sqrt") {
      // The native and register default contracts are insufficient for a
      // precision-bearing invocation, even when logical access is identical.
      const auto call = ir::As<ir::Call>(writer->invocation);
      auto high_precision = ir::MutableCopy(call);
      high_precision->kwargs_.emplace_back("high_precision", true);
      writer->invocation = high_precision;
      const auto fixed_mode = al::BuildLayoutInstance(std::move(graph), target, true);
      assert(fixed_mode.SiteEvidence()[site].offered == 0 && fixed_mode.SiteEvidence()[site].scratch_unknown);
    }
  }
  context.ExitContext();
}

void TestAscendStagedCastStorage() {
  const auto& target = backend::Backend950::Instance();
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO);
  context.EnterContext();
  constexpr int64_t kSize = 128;
  const auto fixture = MakeLoadedFixture(LoadCase::Ordinary, kSize, ir::SplitMode::None,
                                         "tile.col_expand_mul", DataType::FP32);
  const auto original = fixture.program->GetFunction("loaded_fanout");
  const auto& statements = ir::As<ir::SeqStmts>(original->body_)->stmts_;
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto cast =
      registry.Create("tile.cast", {fixture.matrix},
                      {{"target_type", DataType::BF16}, {"mode", 1}, {"saturation_mode", 0}}, kSpan);
  const auto converted = Var("converted", cast->GetType());
  const auto assign = std::make_shared<ir::AssignStmt>(converted, cast, kSpan);
  const auto out = Var("converted_out", std::make_shared<ir::TensorType>(std::vector<int64_t>{kSize, kSize},
                                                                         DataType::BF16, std::nullopt));
  const auto zero = ir::MakeIndexConst(0, kSpan);
  const auto origin = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{zero, zero}, kSpan);
  const auto store =
      std::make_shared<ir::EvalStmt>(registry.Create("tile.store", {converted, origin, out}, kSpan), kSpan);

  enum class Neighbor { None, Independent, Group, SharedBacking, KnownOverflow };
  const auto build = [&](bool cast_in_stage, bool withhold_scratch, Neighbor neighbor = Neighbor::None) {
    auto function = ir::MutableCopy(original);
    function->return_types_.clear();
    function->params_.push_back(out);
    function->param_directions_.push_back(ir::ParamDirection::Out);
    std::vector<ir::StmtPtr> body(statements.begin(), statements.begin() + 5);
    std::vector<ir::StmtPtr> stage_body;
    (cast_in_stage ? stage_body : body).push_back(assign);
    stage_body.push_back(store);
    auto stage = ir::MutableCopy(WrapLayoutLoop(std::move(stage_body), 0, 2, 1, ir::ForKind::Pipeline));
    stage->attrs_ = {{ir::kPipelineStagesAttr, 2}};
    body.push_back(stage);
    function->body_ = std::make_shared<ir::SeqStmts>(std::move(body), kSpan);
    std::vector<ir::FunctionPtr> functions{function};
    ir::VarPtr sibling_matrix;
    if (neighbor != Neighbor::None) {
      const auto second = MakeLoadedFixture(LoadCase::Ordinary, kSize, ir::SplitMode::None,
                                            "tile.col_expand_mul", DataType::FP32);
      auto sibling = ir::MutableCopy(second.program->GetFunction("loaded_fanout"));
      sibling->name_ = "sibling";
      sibling_matrix = second.matrix;
      functions.push_back(sibling);
      const auto call = std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>(function->name_),
                                                   std::vector<ir::ExprPtr>{}, kSpan);
      functions.push_back(std::make_shared<ir::Function>(
          "dispatch", std::vector<ir::VarPtr>{}, std::vector<ir::ParamDirection>{},
          std::vector<ir::TypePtr>{}, std::make_shared<ir::EvalStmt>(call, kSpan), kSpan,
          neighbor == Neighbor::Group ? ir::FunctionType::Group : ir::FunctionType::Orchestration));
    }
    const auto program = std::make_shared<ir::Program>(std::move(functions), "staged_cast", kSpan);
    auto graph = al::AnalyzeLayout(program);
    if (neighbor == Neighbor::SharedBacking || neighbor == Neighbor::KnownOverflow) {
      const auto bytes = neighbor == Neighbor::SharedBacking ? kSize * kSize * 4
                                                             : target.GetMemSize(ir::MemorySpace::Vec) + 1;
      const auto backing =
          std::make_shared<ir::MemRef>(Var("workspace", ir::GetPtrType()), 0, bytes, kSpan, true);
      graph.tensors[FindValue(graph, converted)].storage.memref = backing;
      if (neighbor == Neighbor::SharedBacking) {
        graph.tensors[FindValue(graph, sibling_matrix)].storage.memref = backing;
      }
    }
    auto provider = backend::MakeAscendLayoutImplementation(target);
    const auto describe = provider.DescribeOperation;
    provider.DescribeOperation = [describe, withhold_scratch](const auto& call, const auto& result,
                                                              const auto& facts) {
      auto evidence = describe(call, result, facts);
      if (withhold_scratch && ir::IsOp(call, "tile.cast")) evidence.ordinary.memory.workspace.reset();
      return evidence;
    };
    return al::BuildLayoutInstance(std::move(graph), provider);
  };

  constexpr auto vec = ir::MemorySpace::Vec;
  constexpr auto bias = ir::MemorySpace::Bias;
  const auto check = [&](const al::LayoutInstance& instance) {
    return instance.Resolve(*instance.Baseline());
  };
  const auto unknown = build(false, true);
  assert(unknown.Baseline() && check(unknown).unknown_scratch == std::vector<al::RegionId>{0});
  const auto outside = build(false, false);
  assert(outside.Baseline() && check(outside).unknown_scratch.empty());
  assert(al::SolveLayout(outside, target).Feasible());
  const auto inside = build(true, false);
  assert(inside.Baseline());
  const auto plan = check(inside);
  assert(plan.error == al::SolveError::None && plan.unknown_scratch.empty());
  const auto backing = plan.tensor_backings[FindValue(inside.Analysis(), converted)];
  assert(backing && plan.storage[*backing].bytes == kSize * kSize * 2 &&
         plan.storage[*backing].unbounded_stage_storage);
  assert(Capacity(plan, 0, vec, target.GetMemSize(vec)).error == al::SolveError::InvalidLifetime);
  assert(Capacity(plan, 0, bias, target.GetMemSize(bias)).error == al::SolveError::None);
  assert(!al::SolveLayout(inside, target).Feasible());

  for (const auto neighbor :
       {Neighbor::Independent, Neighbor::Group, Neighbor::SharedBacking, Neighbor::KnownOverflow}) {
    const auto instance = build(true, false, neighbor);
    const auto& graph = instance.Analysis();
    const auto constraints = al::BuildLayoutMemoryConstraints(instance, target);
    const auto root =
        constraints.roots[graph.sites[graph.tensors[FindValue(graph, converted)].defined_at].region];
    const bool independent = neighbor == Neighbor::Independent || neighbor == Neighbor::KnownOverflow;
    assert(constraints.independent_roots[root] == independent);
    assert(constraints.pinned_sites.empty() == (neighbor != Neighbor::Independent));
    if (neighbor != Neighbor::Independent) continue;
    const auto selection = al::SolveLayout(instance, constraints.Numeric(instance), constraints);
    assert(selection.Feasible() && selection.choices != *instance.Baseline());
    for (al::OpId op = 0; op < instance.Sites().size(); ++op) {
      if (constraints.pinned_sites[instance.Sites()[op].site]) {
        assert(selection.choices[op] == (*instance.Baseline())[op]);
      }
    }
  }
  context.ExitContext();
}

void TestAscendDeferredDeclaredAllocation() {
  const auto& target = backend::Backend950::Instance();
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO);
  context.EnterContext();
  constexpr auto vec = ir::MemorySpace::Vec;
  enum class Control {
    NestedAlias,
    MergedMembers,
    MixedDeclaration,
    ConflictingSlots,
    InvalidSlot,
    SharedBase,
    ExcessiveMember,
    UncoveredReceipt,
    UnaffectedReceipt,
    AllPinned
  };
  for (const auto control :
       {Control::NestedAlias, Control::MergedMembers, Control::MixedDeclaration, Control::ConflictingSlots,
        Control::InvalidSlot, Control::SharedBase, Control::ExcessiveMember, Control::UncoveredReceipt,
        Control::UnaffectedReceipt, Control::AllPinned}) {
    const auto make_function = [](const char* name) {
      FixedOperations fixed;
      fixed.load_rhs = true;
      const auto fixture = MakeLoadedFixture(LoadCase::Ordinary, 128, ir::SplitMode::None,
                                             "tile.col_expand_mul", DataType::FP16, false, fixed);
      auto function = ir::MutableCopy(fixture.program->GetFunction("loaded_fanout"));
      function->name_ = name;
      return function;
    };
    const auto pressure = make_function("pressure");
    const auto independent = make_function("sibling");
    const auto base = Var("declared", ir::GetPtrType());
    const auto add_member = [vec](const ir::VarPtr& storage, int64_t rows, int64_t slot, uint64_t slots,
                                  bool declared = true) {
      const auto shape = std::make_shared<ir::MakeTuple>(
          std::vector<ir::ExprPtr>{ir::MakeIndexConst(rows, kSpan), ir::MakeIndexConst(128, kSpan)}, kSpan);
      const auto create = ir::OpRegistry::GetInstance().Create(
          "tile.create", {shape}, {{"target_memory", vec}, {"dtype", DataType::FP16}}, kSpan);
      const auto type = ir::As<ir::TileType>(create->GetType());
      const auto binding = std::make_shared<ir::MemRef>(storage, 0, declared ? 0 : rows * 256, kSpan,
                                                        declared, slots, ir::MakeIndexConst(slot, kSpan));
      const auto member = Var("member", std::make_shared<ir::TileType>(type->shape_, type->dtype_, binding,
                                                                       type->tile_view_, vec));
      return std::make_shared<ir::AssignStmt>(member, create, kSpan);
    };
    const auto prepend = [](const std::shared_ptr<ir::Function>& function,
                            std::vector<ir::StmtPtr> statements) {
      const auto& body = ir::As<ir::SeqStmts>(function->body_)->stmts_;
      statements.insert(statements.end(), body.begin(), body.end());
      function->body_ = std::make_shared<ir::SeqStmts>(std::move(statements), kSpan);
    };
    // Both large members fit separately. A lower bound that adds the slot
    // extents, or multiplies one extent by the count, rejects this proof.
    const auto member_rows = target.GetMemSize(vec) / 256 * 2 / 3;
    const auto rows = control == Control::ExcessiveMember ? target.GetMemSize(vec) / 256 + 1 : member_rows;
    const auto member = add_member(base, rows, control == Control::InvalidSlot ? 2 : 0, 2);
    std::vector<ir::StmtPtr> members{member};
    ir::VarPtr alias;
    if (control == Control::NestedAlias) {
      alias = Var("alias", member->value_->GetType());
      members.push_back(std::make_shared<ir::AssignStmt>(alias, member->var_, kSpan));
      members = {WrapLayoutLoop(std::move(members), 0, 2, 1)};
    }
    if (control == Control::MergedMembers || control == Control::MixedDeclaration ||
        control == Control::ConflictingSlots) {
      members.push_back(add_member(base, member_rows - 1, 1, control == Control::ConflictingSlots ? 3 : 2,
                                   control != Control::MixedDeclaration));
    }
    prepend(pressure, std::move(members));
    if (control == Control::SharedBase || control == Control::AllPinned) {
      const auto other = control == Control::SharedBase ? base : Var("other", ir::GetPtrType());
      prepend(independent, {add_member(other, 16, 0, 2)});
    }
    const auto program =
        std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{pressure, independent}, "deferred", kSpan);
    auto provider = backend::MakeAscendLayoutImplementation(target);
    const auto describe = provider.DescribeOperation;
    provider.DescribeOperation = [&](const auto& call, const auto& result, const auto& facts) {
      auto description = describe(call, result, facts);
      const bool receipt = control == Control::UncoveredReceipt || control == Control::UnaffectedReceipt;
      if (result == member->var_ && receipt) {
        description.ordinary.memory.borrowed_receipt =
            control == Control::UncoveredReceipt ? vec : ir::MemorySpace::Bias;
      }
      return description;
    };
    const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(program), provider);
    const auto& graph = instance.Analysis();
    assert(instance.Baseline());
    const auto baseline = instance.Resolve(*instance.Baseline());
    const auto id = FindValue(graph, member->var_);
    const auto backing = baseline.tensor_backings[id];
    assert(baseline.error == al::SolveError::None && backing && !baseline.storage[*backing].bytes);
    assert(baseline.tensor_extent_contributors[id]);
    if (alias) {
      const auto alias_id = FindValue(graph, alias);
      assert(baseline.tensor_backings[alias_id] == backing && !baseline.tensor_extent_contributors[alias_id]);
    }
    const auto constraints = al::BuildLayoutMemoryConstraints(instance, target);
    const auto selected = al::SolveLayout(instance, constraints.Numeric(instance), constraints);
    const bool proved = control == Control::NestedAlias || control == Control::MergedMembers ||
                        control == Control::UnaffectedReceipt;
    assert(constraints.pinned_sites.empty() == !proved);
    if (!proved) {
      assert(!selected.Feasible());
      continue;
    }
    assert(selected.Feasible() && selected.choices != *instance.Baseline());
    const auto plan = instance.Resolve(selected.choices);
    assert(constraints.RespectsPinnedDomains(instance, plan));
    assert(std::all_of(constraints.limits.begin(), constraints.limits.end(), [&](const auto& limit) {
      return graph.regions[limit.region].function->name_ == independent->name_;
    }));
  }
  context.ExitContext();
}

void TestAscendPhysicalFallbackLineage() {
  const auto& target = backend::Backend950::Instance();
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO);
  context.EnterContext();
  const std::vector<std::string> names{"first", "second", "third"};
  std::vector<ir::FunctionPtr> entries;
  FixedOperations fixed;
  fixed.load_rhs = true;
  for (const auto& name : names) {
    const auto fixture = MakeLoadedFixture(LoadCase::Ordinary, 128, ir::SplitMode::None,
                                           "tile.col_expand_mul", DataType::BF16, false, fixed);
    auto function = ir::MutableCopy(fixture.program->GetFunction("loaded_fanout"));
    function->name_ = name;
    entries.push_back(function);
  }
  const auto program = std::make_shared<ir::Program>(entries, "allocation_lineage", kSpan);

  const auto failure = [&](const ir::ProgramPtr& candidate, const std::string& original,
                           const std::vector<std::string>& callers) {
    auto failed = ir::MutableCopy(candidate->GetFunction(original));
    failed->name_ = "first_aiv";
    failed->func_type_ = ir::FunctionType::AIV;
    std::vector<ir::FunctionPtr> lowered{failed};
    for (const auto& name : callers) {
      auto group = ir::MutableCopy(candidate->GetFunction(name));
      group->func_type_ = ir::FunctionType::Group;
      const auto call = std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>(failed->name_),
                                                   std::vector<ir::ExprPtr>{}, kSpan);
      group->body_ = std::make_shared<ir::EvalStmt>(call, kSpan);
      lowered.push_back(group);
    }
    return ir::pass::LayoutPreflightFailure{
        {ir::MemorySpace::Vec, failed->name_},
        std::make_shared<ir::Program>(std::move(lowered), program->name_, kSpan)};
  };

  for (const bool reject_final : {false, true}) {
    size_t checks = 0;
    const auto pass = ir::pass::AutoLayoutWithPreflight(
        &target, [&](const ir::ProgramPtr& candidate) -> std::optional<ir::pass::LayoutPreflightFailure> {
          const auto index = checks++;
          assert(index < names.size());
          if (index == 0) {
            for (const auto& entry : entries) assert(candidate->GetFunction(entry->name_) != entry);
          }
          if (index == 2) {
            assert(candidate->GetFunction("first") == entries[0]);
            assert(candidate->GetFunction("second") == entries[1]);
            assert(candidate->GetFunction("third") != entries[2]);
            if (!reject_final) return std::nullopt;
          }
          return failure(candidate, names[index], {names[index]});
        });
    const auto result = pass(program);
    assert(checks == 3 && (result == program) == reject_final);
    assert((result->GetFunction("third") == entries[2]) == reject_final);
  }

  for (const std::vector<std::string>& callers : {std::vector<std::string>{}, {"first", "second"}}) {
    size_t checks = 0;
    const auto pass = ir::pass::AutoLayoutWithPreflight(&target, [&](const ir::ProgramPtr& candidate) {
      ++checks;
      return failure(candidate, "first", callers);
    });
    assert(pass(program) == program && checks == 1);
  }

  const auto fail_non_capacity = ir::pass::AutoLayoutWithPreflight(
      &target, [](const ir::ProgramPtr&) -> std::optional<ir::pass::LayoutPreflightFailure> {
        throw pypto::ValueError("non-capacity preflight failure");
      });
  bool propagated = false;
  try {
    (void)fail_non_capacity(program);
  } catch (const pypto::ValueError& error) {
    propagated = std::string(error.what()).find("non-capacity preflight failure") != std::string::npos;
  }
  assert(propagated);
  context.ExitContext();
}

void TestAscendExtractWorkspaceScope() {
  const auto& target = backend::Backend950::Instance();
  const auto& implementation = target.RequireExtension<backend::LayoutImplementation>();
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto tile = [](DataType dtype, ir::MemorySpace space) {
    return Var("src", std::make_shared<ir::TileType>(std::vector<int64_t>{16, 32}, dtype, std::nullopt,
                                                     std::nullopt, space));
  };
  const auto zero = ir::MakeIndexConst(0, kSpan);
  const auto shape = std::make_shared<ir::MakeTuple>(
      std::vector<ir::ExprPtr>{ir::MakeIndexConst(16, kSpan), ir::MakeIndexConst(32, kSpan)}, kSpan);
  const auto vector =
      registry.Create("tile.extract", {tile(DataType::FP16, ir::MemorySpace::Vec), zero, zero, shape},
                      {{"target_memory", ir::MemorySpace::Vec}}, kSpan);
  const auto fixpipe =
      registry.Create("tile.extract", {tile(DataType::FP32, ir::MemorySpace::Acc), zero, zero, shape},
                      {{"target_memory", ir::MemorySpace::Mat}, {"dtype", DataType::FP16}}, kSpan);
  bl::OperationFacts facts;
  facts.context.function_type = ir::FunctionType::InCore;
  for (const auto& call : {vector, fixpipe}) {
    const auto description = implementation.DescribeOperation(call, Var("dst", call->GetType()), facts);
    assert(!description.ordinary.memory.workspace && !description.ordinary.output.bytes &&
           !description.ordinary.defines_valid_result && description.offers.empty());
  }
}

void TestAscendCapturedReceiptCapacity() {
  const auto& target = backend::Backend950::Instance();
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO, false, ir::kDefaultRuntimeKind, false);
  context.EnterContext();
  const auto fixture = MakeLoadedFixture(LoadCase::Ordinary, 128, ir::SplitMode::None, "tile.col_expand_mul");
  auto function = ir::MutableCopy(fixture.program->GetFunction("loaded_fanout"));
  const auto& statements = ir::As<ir::SeqStmts>(function->body_)->stmts_;
  const auto receipt = ir::As<ir::AssignStmt>(statements[3])->var_;
  const auto zero = ir::MakeIndexConst(0, kSpan);
  const auto shape = std::make_shared<ir::MakeTuple>(
      std::vector<ir::ExprPtr>{ir::MakeIndexConst(128, kSpan), ir::MakeIndexConst(64, kSpan)}, kSpan);
  const auto extract = ir::OpRegistry::GetInstance().Create(
      "tile.extract", {receipt, zero, zero, shape}, {{"target_memory", ir::MemorySpace::Left}}, kSpan);
  const auto reader = std::make_shared<ir::AssignStmt>(Var("left", extract->GetType()), extract, kSpan);
  auto stage = ir::MutableCopy(WrapLayoutLoop({reader}, 0, 2, 1, ir::ForKind::Pipeline));
  stage->attrs_ = {{ir::kPipelineStagesAttr, 2}};
  std::vector<ir::StmtPtr> body(statements.begin(), statements.begin() + 4);
  body.push_back(stage);
  function->body_ = std::make_shared<ir::SeqStmts>(std::move(body), kSpan);
  function->return_types_.clear();
  const auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{function}, "captured_receipt", kSpan);

  // Input offers must be checked against the declared recipe even if they
  // precede it in the returned list.
  auto provider = backend::MakeAscendLayoutImplementation(target);
  const auto describe = provider.DescribeOperation;
  provider.DescribeOperation = [describe, receipt](const auto& call, const auto& result, const auto& facts) {
    auto description = describe(call, result, facts);
    if (result == receipt) std::reverse(description.offers.begin(), description.offers.end());
    return description;
  };
  const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(program), provider);
  assert(instance.Baseline());
  const auto value = FindValue(instance.Analysis(), receipt);
  const auto& tensor = instance.Analysis().tensors[value];
  const auto binding = std::find_if(instance.Sites().begin(), instance.Sites().end(),
                                    [&](const auto& site) { return site.site == tensor.defined_at; });
  assert(binding != instance.Sites().end() && binding->captured_external_backing == receipt.get() &&
         binding->choices.size() == 3);
  const auto solved = al::SolveLayout(instance, target);
  assert(solved.Feasible() && solved.choices != *instance.Baseline());
  auto selected = instance.Resolve(solved.choices);
  assert(selected.error == al::SolveError::None && al::MaterializeLayout(instance, selected, target));
  const auto other_receipt = Var("other_receipt", receipt->GetType());
  auto wrong_backing = selected;
  wrong_backing.storage[*selected.tensor_backings[value]].external_backing = other_receipt.get();
  assert(!al::MaterializeLayout(instance, wrong_backing, target));

  auto limits = al::LayoutMemoryLimits(instance, target);
  assert(limits.size() == 1 && limits.front().space == ir::MemorySpace::Vec);
  const auto peak = al::CheckCapacity(selected.MemoryRegions(limits).front());
  assert(peak.error == al::SolveError::None && peak.peak > 0);
  limits.front().bytes = peak.peak - 1;
  const auto memory = [&](const al::Assignment& choices) {
    return instance.Resolve(choices).MemoryRegions(limits);
  };
  const auto tight = al::SolveWithCapacity(instance.Numeric(), memory, {}, al::Algorithm::Auto,
                                           instance.Baseline(), instance.Baseline());
  assert(tight.Feasible() && tight.choices != solved.choices);
  assert(al::CheckCapacity(memory(tight.choices).front()).error == al::SolveError::None);

  assert(tensor.users.size() == 1);
  const auto& use = tensor.users.front();
  const auto read = std::find_if(selected.reads.begin(), selected.reads.end(), [&](const auto& candidate) {
    return candidate.use.site == use.site && candidate.use.occurrence == use.occurrence;
  });
  assert(read != selected.reads.end() && read->backing != 0);
  read->backing = 0;
  assert(!al::MaterializeLayout(instance, selected, target));
  context.ExitContext();
}

void TestAscendDirectFlatTransfer() {
  const auto& target = backend::Backend950::Instance();
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO);
  context.EnterContext();
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto input = Var("panel_source", std::make_shared<ir::TensorType>(std::vector<int64_t>{128, 128},
                                                                          DataType::BF16, std::nullopt));
  const auto index = std::make_shared<ir::ScalarType>(DataType::INDEX);
  const auto offset = Var("window_row", index);
  const auto valid_rows = Var("valid_rows", index);
  const auto bound = Var("outer_bound", index);
  const auto tuple = [](ir::ExprPtr row, ir::ExprPtr col) {
    return std::make_shared<ir::MakeTuple>(std::vector{std::move(row), std::move(col)}, kSpan);
  };
  const auto extent = [](int64_t value) { return ir::MakeIndexConst(value, kSpan); };
  enum class Case { FullPadding, MissingPadding, StalePadding, MultiPanel, FullLoad, StaleLoad };
  for (const auto& [test, valid_cols] :
       {std::pair{Case::FullPadding, 1}, std::pair{Case::FullPadding, 7}, std::pair{Case::MissingPadding, 7},
        std::pair{Case::StalePadding, 7}, std::pair{Case::MultiPanel, 7}, std::pair{Case::FullLoad, 16},
        std::pair{Case::StaleLoad, 16}}) {
    const int64_t width = test == Case::MultiPanel ? 32 : 16;
    const bool full_load = test == Case::FullLoad || test == Case::StaleLoad;
    std::vector<ir::StmtPtr> statements;
    const auto bind = [&](const char* name, const ir::CallPtr& call) {
      const auto var = Var(name, call->GetType());
      statements.push_back(std::make_shared<ir::AssignStmt>(var, call, kSpan));
      return var;
    };
    const auto load =
        bind("source", registry.Create("tile.load",
                                       {input, tuple(full_load ? extent(0) : offset, extent(0)),
                                        tuple(extent(16), extent(width)),
                                        tuple(full_load ? extent(16) : valid_rows, extent(valid_cols))},
                                       {{"target_memory", ir::MemorySpace::Vec}}, kSpan));
    const auto pad = full_load || test == Case::MissingPadding
                         ? load
                         : bind("filled", registry.Create("tile.fillpad", {load},
                                                          {{"pad_value", ir::PadValue::zero}}, kSpan));
    const auto whole =
        full_load
            ? load
            : bind("whole", registry.Create("tile.set_validshape", {pad, extent(16), extent(width)}, kSpan));
    if (test == Case::StalePadding || test == Case::StaleLoad) {
      bind("new_descriptor",
           registry.Create("tile.set_validshape", {whole, extent(8), extent(width)}, kSpan));
    }
    for (const auto space : {ir::MemorySpace::Mat, ir::MemorySpace::Left}) {
      auto move = ir::MutableCopy(registry.Create("tile.move", {whole}, {{"target_memory", space}}, kSpan));
      move->attrs_.emplace_back("test_move_metadata", true);
      bind("receipt", move);
    }
    auto stage = ir::MutableCopy(WrapLayoutLoop(std::move(statements), 0, 2048, 1, ir::ForKind::Pipeline));
    stage->attrs_ = {{ir::kPipelineStagesAttr, 1}};
    auto outer = ir::MutableCopy(WrapLayoutLoop({stage}, 0, 1, 1));
    outer->stop_ = bound;
    const auto function = std::make_shared<ir::Function>(
        "padded_panel", std::vector{input, offset, valid_rows, bound}, std::vector(4, ir::ParamDirection::In),
        std::vector<ir::TypePtr>{}, outer, kSpan, ir::FunctionType::InCore);
    const auto program =
        std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{function}, "padded_panel", kSpan);
    const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(program), target, true);
    const auto unobserved = al::BuildLayoutInstance(al::AnalyzeLayout(program), target);
    const auto direct_readers = [](const al::LayoutInstance& observed) {
      size_t direct = 0;
      for (const auto& binding : observed.Sites()) {
        for (const auto& choice : binding.choices) {
          direct += choice.recipe.actions.back().call_template != nullptr;
        }
      }
      return direct;
    };
    const bool eligible = test == Case::FullPadding || test == Case::FullLoad;
    assert(direct_readers(instance) == (eligible ? 2 : 0));
    assert(direct_readers(unobserved) == direct_readers(instance) &&
           unobserved.Baseline() == instance.Baseline());
    if (!eligible) continue;
    if (test == Case::FullLoad) {
      const auto& provider = target.RequireExtension<backend::LayoutImplementation>();
      auto malformed = provider;
      malformed.DescribeOperation = [&](const auto& call, const auto& result, const auto& facts) {
        auto description = provider.DescribeOperation(call, result, facts);
        std::vector<bl::Offer> alternatives;
        for (const auto& offer : description.offers) {
          const auto& template_call = offer.recipe.actions.back().call_template;
          if (!template_call) continue;
          for (int change : {0, 1, 2, 3, 4}) {
            auto wrong = ir::MutableCopy(template_call);
            if (change == 0) {
              wrong->args_.front() = Var("different_value", wrong->args_.front()->GetType());
            } else if (change == 1) {
              wrong->attrs_.front().second = false;
            } else if (change == 2) {
              wrong->attrs_.back().second = false;
            } else if (change == 3) {
              wrong->attrs_.back().first = ir::kAttrArgDirections;
            } else {
              wrong->kwargs_.emplace_back("target_memory", ir::MemorySpace::Mat);
            }
            auto alternative = offer;
            alternative.recipe.actions.back().call_template = wrong;
            alternatives.push_back(std::move(alternative));
          }
        }
        description.offers.insert(description.offers.end(), alternatives.begin(), alternatives.end());
        return description;
      };
      const auto strict = al::BuildLayoutInstance(al::AnalyzeLayout(program), malformed, true);
      assert(strict.Sites().size() == instance.Sites().size());
      for (const auto& site : strict.Sites()) {
        const auto& evidence = strict.SiteEvidence()[site.site];
        assert(evidence.offered == instance.SiteEvidence()[site.site].offered + 5 &&
               evidence.priced == instance.SiteEvidence()[site.site].priced);
      }
    }
    assert(instance.Baseline() && instance.Sites().size() == 2);
    const auto baseline = instance.Resolve(*instance.Baseline());
    const auto outcome = al::SolveLayout(instance, target);
    assert(outcome.Feasible());
    const auto silent = al::SolveLayout(unobserved, target);
    assert(silent.Feasible() && silent.choices == outcome.choices &&
           silent.score.cycles == outcome.score.cycles);

    const auto selected = instance.Resolve(outcome.choices);
    assert(selected.error == al::SolveError::None && selected.unknown_scratch.empty());
    assert(std::count_if(baseline.events.begin(), baseline.events.end(),
                         [](const auto& event) { return event.work == al::WorkKind::Repack; }) == 2);
    assert(std::none_of(selected.events.begin(), selected.events.end(),
                        [](const auto& event) { return event.work == al::WorkKind::Repack; }));
    for (const auto& binding : instance.Sites()) {
      const auto& graph = instance.Analysis();
      const auto& region = graph.regions[graph.sites[binding.site].region];
      assert(!region.executions && region.relative_executions == 2048);
      assert(ir::layout_analysis::HasCurrentFullPadding(graph, binding.ports.front()) == !full_load);
      assert((ir::layout_analysis::CurrentIndependentFullLoad(graph, binding.ports.front()) != nullptr) ==
             full_load);
    }
    assert(al::MaterializeLayout(instance, selected, target));
  }
  context.ExitContext();
}

backend::LayoutImplementation DisableAddressedSingleTile(const backend::Backend& target) {
  auto provider = backend::MakeAscendLayoutImplementation(target);
  const auto describe = provider.DescribeOperation;
  provider.DescribeOperation = [describe](const auto& call, const auto& var, auto facts) {
    const auto* pointwise = facts.access ? std::get_if<ir::PointwiseSiteAccess>(&*facts.access) : nullptr;
    if (pointwise && std::count_if(pointwise->inputs.begin(), pointwise->inputs.end(),
                                   [](const auto& projection) { return projection.has_value(); }) == 1) {
      facts.context.uses_pypto_planner = false;
    }
    return describe(call, var, facts);
  };
  return provider;
}

void TestAscendFixedUnaryAndMatLoad() {
  const auto& target = backend::Backend950::Instance();
  const auto fixed_unary = DisableAddressedSingleTile(target);
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO, false, ir::kDefaultRuntimeKind, false);
  context.EnterContext();
  for (const auto dtype : {DataType::FP16, DataType::FP32, DataType::BF16}) {
    const auto unary = dtype == DataType::BF16 ? "tile.neg" : "tile.abs";
    for (bool load_rhs : {false, true}) {
      for (bool has_unary : {false, true}) {
        const auto ops = has_unary ? std::vector<std::string>{unary} : std::vector<std::string>{};
        const auto fixture = MakeLoadedFixture(LoadCase::Ordinary, 128, ir::SplitMode::None, "tile.mul",
                                               dtype, false, {ops, false, load_rhs});
        const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(fixture.program), fixed_unary);
        assert(instance.Baseline());
        const auto& graph = instance.Analysis();
        const auto& choices = instance.Numeric().operations;
        assert(choices.size() == (load_rhs ? 2 : 3));
        assert(choices.front().choices.size() == 3);
        assert(instance.Copies().size() == 2);

        const auto selected = instance.Resolve(*instance.Baseline());
        assert(selected.error == al::SolveError::None && selected.unknown_scratch.empty());
        const auto storage = [&](al::TensorId tensor) -> const al::LiveStorage& {
          return selected.storage[*selected.tensor_backings[tensor]];
        };
        const auto product = FindValue(graph, fixture.product);
        const auto product_site = graph.tensors[product].defined_at;
        const auto region = graph.sites[product_site].region;
        const auto peak =
            Capacity(selected, region, ir::MemorySpace::Vec, target.GetMemSize(ir::MemorySpace::Vec));
        assert(peak.error == al::SolveError::None);
        assert(Capacity(selected, region, ir::MemorySpace::Vec, peak.peak - 1).error ==
               al::SolveError::Capacity);
        if (load_rhs) {
          const auto& mat = storage(FindValue(graph, fixture.mat[1]));
          assert(!mat.borrowed && mat.bytes == 128 * 32 * dtype.GetByte());
        }
        if (has_unary) {
          const auto& product_input = graph.sites[product_site].uses[0];
          assert(product_input.initialized && product_input.tensor);
          const auto tensor = *product_input.tensor;
          const auto unary_site = graph.tensors[tensor].defined_at;
          const auto input = FindValue(graph, fixture.matrix);
          const auto& site = graph.sites[unary_site];
          const auto* access = std::get_if<ir::PointwiseSiteAccess>(&*site.access);
          assert(access && access->inputs.size() == 1);
          assert(storage(tensor).bytes == 128 * 128 * dtype.GetByte() &&
                 storage(tensor).first == storage(input).last);
          assert(std::count_if(selected.events.begin(), selected.events.end(), [&](const auto& event) {
                   return event.time == storage(tensor).last && event.anchor == product_site;
                 }) == 1);
        }
      }
    }
  }

  for (bool skip_product : {false, true}) {
    const auto fixture =
        MakeLoadedFixture(LoadCase::Ordinary, 128, ir::SplitMode::None, "tile.mul", DataType::FP32, false,
                          {{"tile.abs", "tile.neg"}, !skip_product, false, skip_product});
    const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(fixture.program), fixed_unary);
    assert(instance.Baseline() && instance.Copies().size() == 2);
    const auto choices = instance.Numeric().operations.size();
    assert(choices == (skip_product ? 2 : 3));
    al::Assignment shared(choices, 1);
    if (!skip_product) shared.front() = 0;
    const auto resolved = instance.Resolve(shared);
    assert(resolved.error == al::SolveError::None && resolved.unknown_scratch.empty() &&
           resolved.copies.size() == 1 && resolved.copies[0].users.size() == 2);
  }
  context.ExitContext();
}

void TestAscendFixedUnaryReadBounds() {
  const auto& target = backend::Backend950::Instance();
  const auto fixed_unary = DisableAddressedSingleTile(target);
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto make_pair = [](int64_t rows, int64_t cols) {
    return std::make_shared<ir::MakeTuple>(
        std::vector<ir::ExprPtr>{ir::MakeIndexConst(rows, kSpan), ir::MakeIndexConst(cols, kSpan)}, kSpan);
  };
  struct Case {
    int64_t rows;
    int64_t cols;
    bool initialized;
    bool native;
  };
  const std::array cases{Case{1, 64, true, true}, Case{1, 72, true, true}, Case{64, 1, true, false},
                         Case{1, 64, false, true}};
  for (const auto* unary : {"tile.abs", "tile.neg"}) {
    for (const auto& [rows, cols, initialized, native] : cases) {
      const auto gm = Var("gm", std::make_shared<ir::TensorType>(std::vector<int64_t>{rows, cols},
                                                                 DataType::FP32, std::nullopt));
      const auto dimensions = make_pair(rows, cols);
      const auto input =
          initialized
              ? registry.Create("tile.load", {gm, make_pair(0, 0), dimensions, dimensions},
                                {{"target_memory", ir::MemorySpace::Vec}}, kSpan)
              : registry.Create("tile.create", {dimensions},
                                {{"target_memory", ir::MemorySpace::Vec}, {"dtype", DataType::FP32}}, kSpan);
      const auto source = Var("source", input->GetType());
      const auto call = registry.Create(unary, {source}, kSpan);
      const auto result = Var("result", call->GetType());
      const auto function = std::make_shared<ir::Function>(
          "unary_bounds", std::vector{gm}, std::vector{ir::ParamDirection::In},
          std::vector{result->GetType()},
          std::make_shared<ir::SeqStmts>(
              std::vector<ir::StmtPtr>{
                  std::make_shared<ir::AssignStmt>(source, input, kSpan),
                  std::make_shared<ir::AssignStmt>(result, call, kSpan),
                  std::make_shared<ir::ReturnStmt>(std::vector<ir::ExprPtr>{result}, kSpan)},
              kSpan),
          kSpan, ir::FunctionType::AIV);
      const auto program =
          std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{function}, "unary_bounds", kSpan);
      const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(program), fixed_unary, true);
      const auto& graph = instance.Analysis();
      const auto tensor = FindValue(graph, result);
      const auto& storage = graph.tensors[tensor].storage;
      assert(storage.initialized.empty() == !initialized);
      const auto& evidence = instance.SiteEvidence()[graph.tensors[tensor].defined_at];
      assert(evidence.readable_result == (initialized && native));
      assert(evidence.scratch_unknown == !native && instance.Numeric().operations.empty());
    }
  }
}

void TestAscendFixedScalarProducer() {
  const auto& target = backend::Backend950::Instance();
  const auto fixed = DisableAddressedSingleTile(target);
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO, false, ir::kDefaultRuntimeKind, false);
  context.EnterContext();
  for (bool rhs : {false, true}) {
    const auto fixture = MakeLoadedFixture(LoadCase::Ordinary, 128, ir::SplitMode::None, "tile.mul",
                                           DataType::FP32, false, {{}, false, rhs, false, "tile.muls"});
    const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(fixture.program), fixed);
    assert(instance.Baseline() && instance.Copies().size() == 2);
    const auto& ops = instance.Numeric().operations;
    assert(ops.size() == (rhs ? 2 : 3) && ops.front().choices.size() == 3);
    const auto resolved = instance.Resolve(*instance.Baseline());
    assert(resolved.error == al::SolveError::None && resolved.unknown_scratch.empty());
    const auto& graph = instance.Analysis();
    const auto consumer = graph.tensors[FindValue(graph, fixture.product)].defined_at;
    const auto& input = graph.sites[consumer].uses.front();
    assert(input.initialized && input.tensor);
    const auto& scaled = graph.sites[graph.tensors[*input.tensor].defined_at];
    const auto* access = std::get_if<ir::PointwiseSiteAccess>(&*scaled.access);
    assert(access && access->inputs.size() == 2 && access->inputs[0] && !access->inputs[1]);
    assert(resolved.storage[*resolved.tensor_backings[*input.tensor]].bytes == 65536);
    const auto region = graph.sites[consumer].region;
    const auto peak =
        Capacity(resolved, region, ir::MemorySpace::Vec, target.GetMemSize(ir::MemorySpace::Vec));
    assert(peak.error == al::SolveError::None);
    assert(Capacity(resolved, region, ir::MemorySpace::Vec, peak.peak - 1).error == al::SolveError::Capacity);
  }
  context.ExitContext();
}

void TestAscendAuditedProducerChains() {
  for (const auto* target : std::array<const backend::Backend*, 2>{&backend::Backend910::Instance(),
                                                                   &backend::Backend950::Instance()}) {
    const bool a5 = target == &backend::Backend950::Instance();
    const auto fixed = DisableAddressedSingleTile(*target);
    for (bool buffer : {false, true}) {
      ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                              ir::MemoryPlanner::PyPTO, false, ir::kDefaultRuntimeKind, buffer);
      context.EnterContext();
      for (const auto* operation : {"tile.adds", "tile.subs", "tile.exp"}) {
        const bool scalar = std::string_view(operation) != "tile.exp";
        for (bool on_row : {false, true}) {
          FixedOperations producer;
          producer.producer_on_row = on_row;
          if (scalar) {
            producer.scalar_operation = operation;
          } else {
            producer.matrix_unary.emplace_back(operation);
          }
          for (int64_t width : {128, 144}) {
            const auto fixture = MakeLoadedFixture(LoadCase::Ordinary, width, ir::SplitMode::None, "tile.mul",
                                                   DataType::FP32, false, producer);
            const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(fixture.program), fixed, true);
            const auto& graph = instance.Analysis();
            const auto product = graph.tensors[FindValue(graph, fixture.product)].defined_at;
            const auto operand = *graph.sites[product].uses[on_row ? 1 : 0].tensor;
            const auto site = graph.tensors[operand].defined_at;
            const auto& facts = instance.SiteEvidence()[site];
            const auto& access = std::get<ir::PointwiseSiteAccess>(*graph.sites[site].access);
            assert(access.inputs.size() == (scalar ? 2 : 1) && access.inputs[0] &&
                   (!scalar || !access.inputs[1]));
            assert(access.scalar_op.has_value() == scalar);
            const bool proved = a5 || !buffer;
            assert(facts.readable_result == proved && instance.Baseline());
            // A fixed original instruction provides backing and scratch
            // evidence, with no priced implementation row of its own.
            assert(facts.offered == 0 && facts.priced == 0);
            assert(instance.Copies().empty() == !a5);
            if (!proved) continue;
            assert(facts.ordinary && facts.ordinary->memory.workspace &&
                   facts.ordinary->memory.workspace->bytes == 0 && facts.ordinary->output.bytes);
            const auto selected = instance.Resolve(*instance.Baseline());
            const auto region = graph.sites[site].region;
            const auto peak =
                Capacity(selected, region, ir::MemorySpace::Vec, target->GetMemSize(ir::MemorySpace::Vec));
            assert(peak.error == al::SolveError::None && peak.peak > 0);
            assert(Capacity(selected, region, ir::MemorySpace::Vec, peak.peak).error == al::SolveError::None);
            const auto below = Capacity(selected, region, ir::MemorySpace::Vec, peak.peak - 1).error;
            assert(below == al::SolveError::Capacity || below == al::SolveError::FixedCapacity);
          }
        }
      }
      context.ExitContext();
    }
  }
}

void TestAscendFixedWorkspace() {
  const auto& registry = ir::OpRegistry::GetInstance();
  constexpr bl::ExecutionContext context{ir::FunctionType::AIV, std::nullopt};
  for (const auto* target : std::array<const backend::Backend*, 2>{&backend::Backend910::Instance(),
                                                                   &backend::Backend950::Instance()}) {
    const auto plan = target->PlanOpScratch("tile.sels", {DataType::FP32, 128});
    assert(plan && plan->status == backend::OpScratchStatus::Required && plan->spec);
    const auto& shape = *plan->spec;
    const auto extent = [](int64_t row, int64_t col) {
      return std::make_shared<ir::MakeTuple>(
          std::vector<ir::ExprPtr>{ir::MakeIndexConst(row, kSpan), ir::MakeIndexConst(col, kSpan)}, kSpan);
    };
    for (bool exact : {false, true}) {
      std::vector<ir::StmtPtr> body;
      const auto bind = [&](const char* name, const ir::CallPtr& call) {
        const auto var = Var(name, call->GetType());
        body.push_back(std::make_shared<ir::AssignStmt>(var, call, kSpan));
        return var;
      };
      const auto tensor = [](int64_t columns, DataType dtype) {
        return std::make_shared<ir::TensorType>(std::vector<int64_t>{32, columns}, dtype, std::nullopt);
      };
      const auto data = Var("data", tensor(128, DataType::FP32));
      const auto mask = Var("mask", tensor(32, DataType::UINT8));
      const auto load = [&](const ir::VarPtr& param, int64_t cols) {
        const auto dims = extent(32, cols);
        return registry.Create("tile.load", {param, extent(0, 0), dims, dims},
                               {{"target_memory", ir::MemorySpace::Vec}}, kSpan);
      };
      const auto input = bind("input", load(data, 128));
      const auto packed = bind("packed", load(mask, 32));
      const auto workspace =
          bind("workspace",
               registry.Create("tile.create", {extent(shape.rows, exact ? shape.cols : shape.cols * 2)},
                               {{"target_memory", ir::MemorySpace::Vec}, {"dtype", shape.dtype}}, kSpan));
      const auto scalar = std::make_shared<ir::ConstFloat>(0.5, DataType::FP32, kSpan);
      const auto select =
          bind("result", registry.Create("tile.sels", {packed, input, workspace, scalar}, kSpan));
      body.push_back(std::make_shared<ir::ReturnStmt>(std::vector<ir::ExprPtr>{select}, kSpan));
      const auto fn = std::make_shared<ir::Function>(
          "workspace", std::vector{data, mask}, std::vector{ir::ParamDirection::In, ir::ParamDirection::In},
          std::vector{select->GetType()}, std::make_shared<ir::SeqStmts>(std::move(body), kSpan), kSpan,
          context.function_type);
      const auto program =
          std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{fn}, "workspace", kSpan);
      const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(program), *target);
      const auto resolved = instance.Resolve({});
      assert(resolved.error == al::SolveError::None && resolved.unknown_scratch.empty() == exact);
      const auto& graph = instance.Analysis();
      const auto backing = *resolved.tensor_backings[FindValue(graph, workspace)];
      const auto output = FindValue(graph, select);
      const auto anchor = graph.tensors[output].defined_at;
      const auto event = std::find_if(resolved.events.begin(), resolved.events.end(),
                                      [&](const auto& candidate) { return candidate.anchor == anchor; });
      assert(event != resolved.events.end() && event->workspace == std::vector{backing});
      assert(event->reads.size() == 2 && resolved.storage[backing].last == event->time);
      assert(resolved.storage[backing].bytes ==
             shape.rows * shape.cols * shape.dtype.GetByte() * (exact ? 1 : 2));
      assert(graph.tensors[output].storage.initialized.empty());
      const auto capacity =
          Capacity(resolved, 0, ir::MemorySpace::Vec, target->GetMemSize(ir::MemorySpace::Vec));
      if (exact) {
        const auto expected = 2 * 32 * 128 * 4 + 32 * 32 + shape.rows * shape.cols * shape.dtype.GetByte();
        assert(capacity.error == al::SolveError::None && capacity.peak == expected);
        assert(Capacity(resolved, 0, ir::MemorySpace::Vec, expected - 1).error ==
               al::SolveError::FixedCapacity);
      } else {
        assert(capacity.error == al::SolveError::InvalidLifetime);
      }
    }
  }
}

void TestFixedCrossingMemory() {
  const auto& target = backend::Backend950::Instance();
  const auto& registry = ir::OpRegistry::GetInstance();
  constexpr auto vec = ir::MemorySpace::Vec;
  constexpr auto left = ir::MemorySpace::Left;
  constexpr auto mat = ir::MemorySpace::Mat;
  constexpr uint64_t bytes = 16 * 16 * 4;
  enum class Control { Flat, Serial, Staged, UnknownShape, Stale };
  for (auto control :
       {Control::Flat, Control::Serial, Control::Staged, Control::UnknownShape, Control::Stale}) {
    const auto dynamic = Var("rows", std::make_shared<ir::ScalarType>(DataType::INDEX));
    const auto gm = Var(
        "gm", std::make_shared<ir::TensorType>(std::vector<int64_t>{16, 16}, DataType::FP32, std::nullopt));
    const ir::ExprPtr extent = ir::MakeIndexConst(16, kSpan);
    const auto pair = [](const ir::ExprPtr& first, const ir::ExprPtr& second) {
      return std::make_shared<ir::MakeTuple>(std::vector{first, second}, kSpan);
    };
    const auto dims = pair(extent, extent);
    const auto zero = ir::MakeIndexConst(0, kSpan);
    const auto create =
        control == Control::UnknownShape
            ? registry.Create("tile.load", {gm, pair(zero, zero), dims, pair(dynamic, extent)},
                              {{"target_memory", vec}}, kSpan)
            : registry.Create("tile.create", {dims}, {{"target_memory", vec}, {"dtype", DataType::FP32}},
                              kSpan);
    const auto source = Var("source", create->GetType());
    const auto move = registry.Create("tile.move", {source}, {{"target_memory", left}}, kSpan);
    const auto destination = Var("destination", move->GetType());
    std::vector<ir::StmtPtr> body{std::make_shared<ir::AssignStmt>(source, create, kSpan)};
    if (control == Control::Stale) {
      const auto narrow =
          registry.Create("tile.set_validshape", {source, ir::MakeIndexConst(8, kSpan), extent}, kSpan);
      body.push_back(std::make_shared<ir::AssignStmt>(Var("narrowed", narrow->GetType()), narrow, kSpan));
    }
    body.push_back(std::make_shared<ir::AssignStmt>(destination, move, kSpan));
    if (control == Control::Serial) body = {WrapLayoutLoop(std::move(body), 0, 2, 1)};
    if (control == Control::Staged) {
      auto loop = ir::MutableCopy(WrapLayoutLoop(std::move(body), 0, 2, 1, ir::ForKind::Pipeline));
      loop->attrs_ = {{ir::kPipelineStagesAttr, 2}};
      body = {std::move(loop)};
    }
    const auto function = std::make_shared<ir::Function>(
        "fixed_crossing", std::vector{gm, dynamic},
        std::vector{ir::ParamDirection::In, ir::ParamDirection::In}, std::vector<ir::TypePtr>{},
        std::make_shared<ir::SeqStmts>(std::move(body), kSpan), kSpan, ir::FunctionType::InCore);
    const auto program =
        std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{function}, "fixed", kSpan);
    const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(program), target, true);
    const auto plan = instance.Resolve({});
    assert(instance.Baseline() && instance.Copies().empty() && plan.error == al::SolveError::None);
    const auto& graph = instance.Analysis();
    const auto result = FindValue(graph, destination);
    const auto site = graph.tensors[result].defined_at;
    const auto& evidence = instance.SiteEvidence()[site];
    assert(!evidence.readable_result && evidence.offered == 0);
    if (control == Control::Staged || control == Control::UnknownShape || control == Control::Stale) {
      assert(Capacity(plan, 0, vec, 2 * bytes).error == al::SolveError::InvalidLifetime);
      continue;
    }
    const auto& memory = evidence.ordinary->memory;
    assert(memory.workspace && memory.workspace->space == vec && memory.workspace->bytes == bytes &&
           memory.borrowed_receipt == mat && !evidence.scratch_unknown);
    const auto event = std::find_if(plan.events.begin(), plan.events.end(),
                                    [&](const auto& candidate) { return candidate.anchor == site; });
    assert(event != plan.events.end() && event->workspace.size() == 1);
    const auto& pack = plan.storage[event->workspace.front()];
    assert(pack.first == event->time && pack.last == event->time && pack.owners.empty());
    assert(plan.storage[*plan.tensor_backings[result]].bytes == bytes);
    const auto exact = Capacity(plan, 0, vec, 2 * bytes);
    assert(exact.error == al::SolveError::None && exact.peak == 2 * bytes);
    assert(Capacity(plan, 0, vec, 2 * bytes - 1).error == al::SolveError::FixedCapacity);
    const auto with_mat = plan.MemoryRegions({{0, vec, 2 * bytes}, {0, mat, bytes}});
    assert(al::CheckCapacity(with_mat.front()).error == al::SolveError::InvalidLifetime);
    assert(std::count_if(plan.storage.begin(), plan.storage.end(), [&](const auto& allocation) {
             return allocation.space == mat && allocation.borrowed && !allocation.bytes &&
                    !allocation.external_backing && allocation.first == event->time;
           }) == 1);
  }
}

void TestAscendRecipePricing() {
  const auto& target = backend::Backend950::Instance();
  const auto ordinary = MakeLoadedFixture(LoadCase::Ordinary, 128);
  const auto prepacked = MakeLoadedFixture(LoadCase::Packed, 128);
  const auto flat_function = ordinary.program->GetFunction("loaded_fanout");
  auto packed_function = ir::MutableCopy(prepacked.program->GetFunction("loaded_fanout"));
  packed_function->name_ = "packed_fanout";
  const auto program = std::make_shared<ir::Program>(
      std::vector<ir::FunctionPtr>{flat_function, packed_function}, "priced_fanout", kSpan);
  auto graph = al::AnalyzeLayout(program);
  const auto region = [&](const ir::VarPtr& value) {
    return graph.sites[graph.tensors[FindValue(graph, value)].defined_at].region;
  };
  const auto flat_region = region(ordinary.send);
  const auto packed_region = region(prepacked.send);
  graph.regions[flat_region].executions = 5;
  graph.regions[packed_region].executions = 3;
  constexpr double pack = 1 + 128 + 1 + 1 + 128 + 128 + 128 * (8 - 1);
  constexpr double transfer = 1 + 8 + 128 * 8;
  const auto instance = al::BuildLayoutInstance(graph, target);
  assert(instance.Baseline() && instance.Numeric().operations.size() == 2);
  assert(BaselineCost(instance) == 2 * 5 * (pack + transfer));
  const auto resolved = instance.Resolve(*instance.Baseline());
  assert(resolved.error == al::SolveError::None && resolved.unknown_scratch.empty());

  // Lack of a private pack price must not erase its scratch from capacity
  // checking or discard evidence in an independent function.
  for (const auto coefficient :
       std::array<std::optional<double>, 2>{std::nullopt, std::numeric_limits<double>::max() / 4}) {
    backend::A5LayoutPricing rates;
    rates.vector.invocation = coefficient;
    const auto fallback =
        al::BuildLayoutInstance(graph, backend::MakeAscendLayoutImplementation(target, rates));
    assert(fallback.Baseline() && fallback.Numeric().operations.empty() &&
           HasIssue(fallback, al::BuildIssue::Price));
    assert(BaselineCost(fallback) == 0);
    const auto selected = fallback.Resolve(*fallback.Baseline());
    assert(selected.error == al::SolveError::None && selected.unknown_scratch.empty());
    const auto bytes = target.GetMemSize(ir::MemorySpace::Vec);
    const auto flat = Capacity(selected, flat_region, ir::MemorySpace::Vec, bytes);
    assert(flat.error == al::SolveError::None && flat.peak == 2 * 128 * 128 * 2 + 128 * 2);
    assert(Capacity(selected, flat_region, ir::MemorySpace::Vec, flat.peak - 1).error ==
           al::SolveError::FixedCapacity);
    assert(Capacity(selected, packed_region, ir::MemorySpace::Vec, bytes).error == al::SolveError::None);
    for (const auto& mat : ordinary.mat) {
      const auto value = FindValue(graph, mat);
      const auto receipt = selected.tensor_backings[value];
      assert(receipt && selected.storage[*receipt].borrowed && !selected.storage[*receipt].bytes);
      const auto site = graph.tensors[value].defined_at;
      const auto event = std::find_if(selected.events.begin(), selected.events.end(),
                                      [&](const auto& candidate) { return candidate.anchor == site; });
      assert(event != selected.events.end() && event->workspace.size() == 1);
      const auto& pack = selected.storage[event->workspace.front()];
      assert(pack.space == ir::MemorySpace::Vec && pack.bytes == 128 * 128 * 2 && pack.first == event->time &&
             pack.last == event->time && pack.owners.empty());
    }
  }
}

void TestRegisteredPointwiseBaselinePrice() {
  const auto& backend = backend::Backend950::Instance();
  const auto actual = backend::MakeAscendLayoutImplementation(backend);
  const auto fixture =
      MakeLoadedFixture(LoadCase::Ordinary, 128, ir::SplitMode::None, "tile.mul", DataType::FP16);
  const auto graph = al::AnalyzeLayout(fixture.program);
  const auto writer = graph.tensors[FindValue(graph, fixture.product)].defined_at;
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO, false, ir::kDefaultRuntimeKind, false);
  context.EnterContext();
  for (const auto ambiguous : {false, true}) {
    auto provider = actual;
    provider.DescribeOperation = [&](const auto& call, const auto& result, const auto& facts) {
      auto description = actual.DescribeOperation(call, result, facts);
      if (result == fixture.product) {
        assert(description.offers.size() == 3 && description.offers.front().declared);
        if (ambiguous) {
          const auto duplicate = description.offers.front();
          description.offers.push_back(duplicate);
        } else {
          description.offers.front().recipe.actions.front().estimate = bl::Estimate{0, 0};
        }
      }
      return description;
    };
    const auto instance = al::BuildLayoutInstance(graph, provider, true);
    const auto site = std::find_if(instance.Sites().begin(), instance.Sites().end(),
                                   [&](const auto& binding) { return binding.site == writer; });
    assert(instance.Baseline());
    if (ambiguous) {
      assert(site == instance.Sites().end() && HasIssue(instance, al::BuildIssue::Baseline));
    } else {
      assert(site != instance.Sites().end() && site->choices.size() == 3);
      const auto id = static_cast<size_t>(site - instance.Sites().begin());
      assert(instance.Numeric().operations[id].choices[(*instance.Baseline())[id]].cost == 0);
    }
  }
  context.ExitContext();
}

void TestFixedLoadPointwiseComposition() {
  const auto& target = backend::Backend950::Instance();
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto vec = ir::MemorySpace::Vec;
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO, false, ir::kDefaultRuntimeKind, false);
  context.EnterContext();
  bool constrained_optimum = false;
  for (const int64_t rows : {16, 32}) {
    const auto pair = [](int64_t a, int64_t b) {
      return std::make_shared<ir::MakeTuple>(
          std::vector<ir::ExprPtr>{ir::MakeIndexConst(a, kSpan), ir::MakeIndexConst(b, kSpan)}, kSpan);
    };
    const auto gm = Var("gm", std::make_shared<ir::TensorType>(std::vector<int64_t>{rows, 128},
                                                               DataType::FP16, std::nullopt));
    const auto build = [&](size_t chain, bool repeat, bool fanout) {
      std::vector<ir::StmtPtr> body;
      const auto bind = [&](const ir::CallPtr& call) {
        const auto value = Var("tile" + std::to_string(body.size()), call->GetType());
        body.push_back(std::make_shared<ir::AssignStmt>(value, call, kSpan));
        return value;
      };
      const auto x = bind(registry.Create("tile.load", {gm, pair(0, 0), pair(rows, 128), pair(rows, 128)},
                                          {{"target_memory", vec}}, kSpan));
      auto value = x;
      for (size_t i = 0; i < chain; ++i) {
        const auto input = fanout ? x : value;
        value = bind(repeat ? registry.Create("tile.add", {input, input}, kSpan)
                            : registry.Create("tile.abs", {input}, kSpan));
      }
      if (chain == 1) {
        for (const auto& source : {x, value}) {
          const auto move = registry.Create("tile.move", {source}, {{"target_memory", ir::MemorySpace::Mat}},
                                             kSpan);
          bind(move);
        }
      }
      const auto fn = std::make_shared<ir::Function>(
          "fixed_load", std::vector{gm}, std::vector{ir::ParamDirection::In}, std::vector<ir::TypePtr>{},
          std::make_shared<ir::SeqStmts>(std::move(body), kSpan), kSpan, ir::FunctionType::InCore);
      return std::make_tuple(std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{fn}, "fixed_load", kSpan),
                             x, value);
    };

    const auto [program, input, result] = build(1, false, false);
    const auto graph = al::AnalyzeLayout(program);
    const auto x = FindValue(graph, input);
    const auto absolute = FindValue(graph, result);
    const auto region = graph.sites[graph.tensors[x].defined_at].region;
    for (const auto& [load, block] :
         {std::pair{4.0, std::optional<double>{1.0}}, std::pair{1.0, std::optional<double>{4.0}},
          std::pair{1.0, std::optional<double>{}}}) {
      backend::A5LayoutPricing rates;
      rates.vector.load = load;
      rates.vector.block_load = block;
      const auto instance = al::BuildLayoutInstance(graph, backend::MakeAscendLayoutImplementation(target, rates), true);
      assert(instance.Baseline() && instance.SiteEvidence()[graph.tensors[x].defined_at].readable_result);
      const auto& ops = instance.Numeric().operations;
      assert(ops.size() == 3 && ops[0].output == absolute && ops[0].choices.size() == (block ? 7 : 3));
      double best = std::numeric_limits<double>::infinity();
      struct Feasible {
        al::Assignment choices;
        uint64_t peak;
        double cycles;
      };
      std::vector<Feasible> candidates;
      const auto baseline = instance.Resolve(*instance.Baseline());
      const auto baseline_peak = Capacity(baseline, region, vec, 1 << 20).peak;
      uint64_t smallest_peak = baseline_peak;
      for (uint16_t a = 0; a < ops[0].choices.size(); ++a) {
        for (uint16_t b = 0; b < ops[1].choices.size(); ++b) {
          for (uint16_t c = 0; c < ops[2].choices.size(); ++c) {
            const auto plan = instance.Resolve({a, b, c});
            if (plan.error != al::SolveError::None) continue;
            double cycles = 0;
            for (const auto& event : plan.events) cycles += event.cycles.value();
            best = std::min(best, cycles);
            const auto capacity = Capacity(plan, region, vec, 1 << 20);
            assert(capacity.error == al::SolveError::None);
            smallest_peak = std::min(smallest_peak, capacity.peak);
            candidates.push_back({{a, b, c}, capacity.peak, cycles});
          }
        }
      }
      assert(candidates.size() == (block ? 27 : 15));
      const auto winner = al::SolveLayout(instance, target);
      assert(winner.Feasible() && winner.score.cycles == best);
      const auto plan = instance.Resolve(winner.choices);
      const auto& abs_choice = ops[0].choices[winner.choices.front()];
      assert((abs_choice.inputs.front().layout != 0) == (load == 4.0));
      if (load == 4.0) {
        assert(plan.copies.size() == 1 && plan.copies.front().users.size() == 2 && abs_choice.output_layout != 0);
        const auto& copy = plan.copies.front();
        const auto& binding = instance.Copies()[copy.binding];
        assert(binding.conversion.value == x && binding.placement.after == graph.tensors[x].defined_at);
        const auto& allocation = plan.storage[copy.backing];
        for (const auto& read : plan.reads) {
          if (read.backing == copy.backing) {
            assert(allocation.first < plan.events[read.event].time && allocation.last >= plan.events[read.event].time);
          }
        }
        assert(std::count_if(plan.events.begin(), plan.events.end(), [](const auto& event) {
                 return event.work == bl::WorkKind::Transfer;
               }) == 2);
      }
      const auto tight = smallest_peak;
      const auto winner_capacity = Capacity(plan, region, vec, tight);
      constrained_optimum |= winner_capacity.error == al::SolveError::Capacity;
      const auto memory = [&](const al::Assignment& assignment) {
        return instance.Resolve(assignment).MemoryRegions({{region, vec, tight}});
      };
      double bounded = std::numeric_limits<double>::infinity();
      const Feasible* seed = nullptr;
      for (const auto& candidate : candidates) {
        if (candidate.peak > tight) continue;
        if (!seed) seed = &candidate;
        bounded = std::min(bounded, candidate.cycles);
      }
      assert(seed);
      const auto limited = al::SolveWithCapacity(instance.Numeric(), memory, {}, al::Algorithm::Treewidth,
                                                  std::nullopt, seed->choices);
      assert(limited.Feasible());
      // Capacity retries pin allocations with the reported conflict and may
      // retain the feasible seed. The ample-capacity comparison is exact.
      assert(limited.score.cycles >= bounded && limited.score.cycles <= seed->cycles);
      assert(al::CheckCapacity(memory(limited.choices).front()).error == al::SolveError::None);
    }

    for (const bool fanout : {false, true}) {
      size_t prior_operations = 0;
      size_t prior_copies = 0;
      for (const size_t count : {16, 32}) {
        const auto [network, src, dst] = build(count, fanout, fanout);
        (void)src;
        (void)dst;
        const auto network_graph = al::AnalyzeLayout(network);
        auto provider = backend::MakeAscendLayoutImplementation(target);
        size_t operations = 0;
        size_t copies = 0;
        provider.DescribeOperation = [&, describe = provider.DescribeOperation](const auto&... args) {
          ++operations;
          return describe(args...);
        };
        provider.DescribeConversion = [&, describe = provider.DescribeConversion](const auto&... args) {
          ++copies;
          return describe(args...);
        };
        const auto instance = al::BuildLayoutInstance(network_graph, provider);
        assert(instance.Baseline() && instance.Sites().size() == count && operations == count + 1);
        assert(copies > 0 && copies <= 2 * count);
        if (prior_operations) {
          assert(operations - 1 == 2 * (prior_operations - 1));
          assert(copies == (fanout ? prior_copies : 2 * prior_copies));
        }
        prior_operations = operations;
        prior_copies = copies;
        if (fanout) {
          for (const auto& op : instance.Numeric().operations) {
            for (const auto& choice : op.choices) {
              assert(choice.inputs.size() == 2 && choice.inputs[0].value == choice.inputs[1].value &&
                     choice.inputs[0].layout == choice.inputs[1].layout);
            }
          }
        }
      }
    }
  }
  assert(constrained_optimum);
  context.ExitContext();
}

void TestAscendSharedPacks() {
  const auto& target = backend::Backend950::Instance();
  auto unpriced_gap = backend::A5LayoutPricing{};
  unpriced_gap.fifo.source_gap.reset();
  const auto plain_only = backend::MakeAscendLayoutImplementation(target, unpriced_gap);
  for (size_t readers : {1, 2, 3}) {
    // Retain real initialized loads, and give their product a flat side
    // return in addition to the requested number of FIFO consumers.
    const auto fixture = MakeLoadedFixture(LoadCase::Ordinary, 128);
    auto function = ir::MutableCopy(fixture.program->GetFunction("loaded_fanout"));
    const auto& original = ir::As<ir::SeqStmts>(function->body_)->stmts_;
    std::vector<ir::StmtPtr> body(original.begin(), original.begin() + 3);
    const auto& registry = ir::OpRegistry::GetInstance();
    for (size_t reader = 0; reader < readers; ++reader) {
      const auto move =
          registry.Create("tile.move", {fixture.send}, {{"target_memory", ir::MemorySpace::Mat}}, kSpan);
      auto result = Var("mat" + std::to_string(reader), move->GetType());
      body.push_back(std::make_shared<ir::AssignStmt>(result, move, kSpan));
    }
    const auto side = Var("side", fixture.send->GetType());
    body.push_back(std::make_shared<ir::AssignStmt>(side, fixture.send, kSpan));
    body.push_back(std::make_shared<ir::ReturnStmt>(std::vector<ir::ExprPtr>{side}, kSpan));
    function->return_types_ = {side->GetType()};
    function->body_ = std::make_shared<ir::SeqStmts>(std::move(body), kSpan);
    const auto program =
        std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{function}, "shared_side", kSpan);
    const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(program), plain_only);
    assert(instance.Baseline() && instance.Copies().size() == 1 &&
           instance.Numeric().operations.size() == readers);
    const auto& graph = instance.Analysis();
    const auto x = FindValue(graph, fixture.send);
    const auto& conversion = instance.Copies().front();
    assert(conversion.placement.after == graph.tensors[x].defined_at);
    assert(conversion.recipe.recipe.output.bytes == 32768);
    assert(conversion.recipe.recipe.actions.front().estimate &&
           conversion.recipe.weighted_cycles.size() == 1);
    const auto shared = instance.Resolve(std::vector<uint16_t>(readers, 1));
    assert(shared.error == al::SolveError::None && shared.copies.size() == 1 &&
           shared.copies.front().users.size() == readers);
    const auto pushes = std::count_if(shared.events.begin(), shared.events.end(),
                                      [](const auto& event) { return event.work == al::WorkKind::Transfer; });
    assert(pushes == readers);
    const auto packs = std::count_if(shared.events.begin(), shared.events.end(),
                                     [](const auto& event) { return event.work == al::WorkKind::Repack; });
    assert(packs == 1);
    assert(shared.tensor_backings[FindValue(graph, side)] == shared.tensor_backings[x]);
    const auto chosen = al::Solve(instance.Numeric());
    assert(chosen.Feasible());
    const auto private_price = BaselineCost(instance);
    assert(chosen.score.cycles == private_price - (readers - 1) * conversion.recipe.weighted_cycles[0]);
  }

  auto rates = backend::A5LayoutPricing{};
  rates.fifo.source_gap = 1;
  const auto provider = backend::MakeAscendLayoutImplementation(target, rates);
  const auto fixture = MakeLoadedFixture(LoadCase::Ordinary, 128);
  const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(fixture.program), provider);
  assert(instance.Baseline() && instance.Copies().size() == 2 && instance.Numeric().operations.size() == 2);
  const auto& graph = instance.Analysis();
  const auto x = FindValue(graph, fixture.send);
  const auto domain = graph.sites[graph.tensors[x].defined_at].region;
  const auto& layouts = instance.Layouts(x);
  assert(layouts.size() == 3 && layouts[0] && layouts[1]);
  const bl::TensorFacts flat{*layouts[0], DataType::BF16, {128, 128}, {128, 128}, true};
  const bl::PlacementFacts placement{fixture.send, {ir::FunctionType::InCore, std::nullopt, false}};
  auto noncanonical = *layouts[1];
  noncanonical.pitch_bytes = 4096;
  assert(!provider.DescribeConversion(flat, *layouts[0], noncanonical, placement));
  for (uint16_t first = 0; first < 3; ++first) {
    for (uint16_t second = 0; second < 3; ++second) {
      const auto resolved = instance.Resolve({first, second});
      const auto copies =
          static_cast<size_t>(first != 0) + static_cast<size_t>(second != 0 && second != first);
      assert(resolved.error == al::SolveError::None && resolved.copies.size() == copies);
      for (const auto& mat : fixture.mat) {
        const auto receipt = resolved.tensor_backings[FindValue(graph, mat)];
        assert(receipt && resolved.storage[*receipt].borrowed && !resolved.storage[*receipt].bytes);
      }
    }
  }

  // A private pack for the first reader overlaps the shared source of a
  // later reader. In that assignment, the padded copy raises peak Vec bytes
  // by one 32-byte block per panel.
  const auto plain = instance.Resolve({0, 1});
  const auto padded = instance.Resolve({0, 2});
  const auto plain_capacity = Capacity(plain, domain, ir::MemorySpace::Vec, 1 << 20);
  const auto padded_capacity = Capacity(padded, domain, ir::MemorySpace::Vec, 1 << 20);
  assert(plain_capacity.error == al::SolveError::None && padded_capacity.error == al::SolveError::None);
  assert(padded_capacity.peak == plain_capacity.peak + 256);
  assert(Capacity(padded, domain, ir::MemorySpace::Vec, plain_capacity.peak).error ==
         al::SolveError::Capacity);
  assert(Capacity(plain, domain, ir::MemorySpace::Vec, plain_capacity.peak).error == al::SolveError::None);

  // Change the descriptor between pushes. Only the earlier reader can use
  // the copy taken at the producer's original version.
  auto fn = ir::MutableCopy(fixture.program->GetFunction("loaded_fanout"));
  auto statements = ir::As<ir::SeqStmts>(fn->body_)->stmts_;
  const auto second = std::find_if(statements.begin(), statements.end(), [&](const auto& stmt) {
    const auto assign = ir::As<ir::AssignStmt>(stmt);
    return assign && assign->var_ == fixture.mat[1];
  });
  assert(second != statements.end());
  const auto extent = std::make_shared<ir::ConstInt>(128, DataType::INDEX, kSpan);
  const auto refine =
      ir::OpRegistry::GetInstance().Create("tile.set_validshape", {fixture.send, extent, extent}, kSpan);
  statements.insert(second, std::make_shared<ir::EvalStmt>(refine, kSpan));
  fn->body_ = std::make_shared<ir::SeqStmts>(std::move(statements), kSpan);
  const auto mutated =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{fn}, "mutated_fanout", kSpan);
  const auto versioned = al::BuildLayoutInstance(al::AnalyzeLayout(mutated), provider);
  assert(versioned.Baseline() && versioned.Copies().size() == 2 &&
         versioned.Numeric().operations.size() == 1);
  assert(versioned.Numeric().operations.front().choices.size() == 3);
  const auto mixed = versioned.Resolve({1});
  assert(mixed.error == al::SolveError::None && mixed.copies.size() == 1 &&
         mixed.copies.front().users.size() == 1);
  assert(Capacity(mixed, domain, ir::MemorySpace::Vec, 1 << 20).error == al::SolveError::InvalidLifetime);
}

void TestExecutableRecipeAdmission() {
  const auto& backend = backend::Backend950::Instance();
  const auto actual = backend::MakeAscendLayoutImplementation(backend);
  FixedOperations direct;
  direct.direct_l0 = true;
  const auto fixture = MakeLoadedFixture(LoadCase::Ordinary, 128, ir::SplitMode::None, "tile.col_expand_mul",
                                         DataType::BF16, false, direct);
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO, false, ir::kDefaultRuntimeKind, false);
  context.EnterContext();
  auto target = actual;
  target.DescribeOperation = [&](const auto& call, const auto& result, const auto& facts) {
    auto description = actual.DescribeOperation(call, result, facts);
    if (result == fixture.product) {
      for (auto& offer : description.offers) {
        if (!offer.declared && offer.output.compact == ir::CompactMode::null) {
          offer.recipe.actions.front().configured_result.reset();
        }
      }
    } else if (result == fixture.mat.front()) {
      // The ordinary lowering still implements both actions and their private
      // buffer. A changed recipe cannot ask the binder to emit that sequence.
      auto alternative = description.offers.front();
      assert(alternative.declared && alternative.recipe.actions.size() == 2);
      alternative.declared = false;
      alternative.recipe.proves_valid_access = true;
      alternative.recipe.actions.front().estimate = bl::Estimate{0, 0};
      description.offers.push_back(std::move(alternative));
      // A retained Vec-to-Left move must also preserve the Mat receipt
      // consumed by the Cube-side move.
      auto no_receipt = description.offers[1];
      auto& action = no_receipt.recipe.actions.front();
      assert(!no_receipt.declared && action.borrowed_receipt == ir::MemorySpace::Mat);
      action.borrowed_receipt.reset();
      action.estimate = bl::Estimate{0, 0};
      description.offers.push_back(std::move(no_receipt));
    }
    return description;
  };
  target.DescribeConversion = [&](const auto& tensor, const auto& from, const auto& to,
                                  const auto& placement) {
    auto recipe = actual.DescribeConversion(tensor, from, to, placement);
    if (recipe && to.compact == ir::CompactMode::null) {
      auto call = ir::MutableCopy(recipe->actions.front().call_template);
      // A different backing preserves the layout fields but disagrees with the
      // actual operand's type. This must fail before creating a numeric choice.
      auto wrong_source = ir::MutableCopy(ir::As<ir::TileType>(call->args_.front()->GetType()));
      wrong_source->memref_ =
          std::make_shared<ir::MemRef>(Var("other_backing", ir::GetPtrType()), 0, 128 * 128 * 2, kSpan, true);
      call->args_.front() = Var("wrong_source", wrong_source);
      recipe->actions.front().call_template = call;
    }
    return recipe;
  };
  const auto graph = al::AnalyzeLayout(fixture.program);
  const auto instance = al::BuildLayoutInstance(graph, target, true);
  assert(instance.Baseline() && HasIssue(instance, al::BuildIssue::Offer) &&
         HasIssue(instance, al::BuildIssue::Conversion));
  const auto product = FindValue(graph, fixture.product);
  const auto writer = graph.tensors[product].defined_at;
  assert(instance.SiteEvidence()[writer].offered == 3 && instance.SiteEvidence()[writer].priced == 2);
  const auto transfer = graph.tensors[FindValue(graph, fixture.mat.front())].defined_at;
  assert(instance.SiteEvidence()[transfer].offered == instance.SiteEvidence()[transfer].priced + 2);
  assert(instance.Copies().size() == 1);
  const auto& copy = instance.Copies().front().conversion;
  assert(instance.Layouts(copy.value)[copy.target]->compact == ir::CompactMode::row_plus_one);
  const auto selected = al::Solve(instance.Numeric());
  assert(selected.Feasible() && selected.choices != *instance.Baseline());
  assert(al::MaterializeLayout(instance, instance.Resolve(selected.choices), backend));

  // A second ordinary binding is ambiguous even when only one row has a price.
  target.DescribeOperation = [&](const auto& call, const auto& result, const auto& facts) {
    auto description = actual.DescribeOperation(call, result, facts);
    if (result == fixture.product) {
      auto unpriced = description.offers.front();
      assert(unpriced.declared);
      unpriced.recipe.actions.front().estimate.reset();
      description.offers.push_back(std::move(unpriced));
    }
    return description;
  };
  const auto ambiguous = al::BuildLayoutInstance(graph, target);
  assert(ambiguous.Baseline() && HasIssue(ambiguous, al::BuildIssue::Baseline));
  assert(std::none_of(ambiguous.Sites().begin(), ambiguous.Sites().end(),
                      [&](const auto& site) { return site.site == writer; }));
  context.ExitContext();
}

void TestAscendDirectWriter() {
  backend::BackendConfig::ResetForTesting();
  backend::BackendConfig::SetBackendType(backend::BackendType::Ascend950);
  const auto& backend = backend::Backend950::Instance();
  const auto provider = backend::MakeAscendLayoutImplementation(backend);
  backend::BackendLoweringOptions options;
  options.enable_buffer_ir = false;
  ir::PassPipeline pipeline, prefix, suffix;
  backend.PopulateLoweringPasses(pipeline, options);
  bool after_memory = false;
  for (const auto& stage : pipeline.GetPasses()) {
    (after_memory ? suffix : prefix).AddPass(stage);
    after_memory |= stage.GetName() == "InferTileMemorySpace";
  }
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO, false, ir::kDefaultRuntimeKind, false);
  context.EnterContext();

  for (const auto& [width, dtype, operation, reversed] :
       std::array{std::tuple{16, DataType::BF16, "tile.mul", false},
                  std::tuple{48, DataType::BF16, "tile.add", false},
                  std::tuple{64, DataType::BF16, "tile.mul", false},
                  std::tuple{128, DataType::BF16, "tile.mul", false},
                  std::tuple{144, DataType::BF16, "tile.add", false},
                  std::tuple{64, DataType::FP32, "tile.add", false},
                  std::tuple{128, DataType::BF16, "tile.sub", false},
                  std::tuple{128, DataType::BF16, "tile.col_expand_sub", false},
                  std::tuple{128, DataType::BF16, "tile.sub", true},
                  std::tuple{32, DataType::FP32, "tile.abs", false},
                  std::tuple{64, DataType::FP32, "tile.neg", false},
                  std::tuple{144, DataType::FP16, "tile.neg", false},
                  std::tuple{128, DataType::FP16, "tile.neg", false},
                  std::tuple{64, DataType::FP32, "tile.adds", false},
                  std::tuple{64, DataType::FP32, "tile.muls", true},
                  std::tuple{128, DataType::FP32, "tile.subs", true},
                  std::tuple{128, DataType::FP16, "tile.subs", false},
                  std::tuple{128, DataType::FP16, "tile.exp", false},
                  std::tuple{80, DataType::FP32, "tile.exp", false}}) {
    const bool abs = std::string_view(operation) == "tile.abs";
    const bool neg = std::string_view(operation) == "tile.neg";
    const bool exp = std::string_view(operation) == "tile.exp";
    const bool adds = std::string_view(operation) == "tile.adds";
    const bool muls = std::string_view(operation) == "tile.muls";
    const bool subs = std::string_view(operation) == "tile.subs";
    const bool scalar = adds || muls || subs;
    FixedOperations fixed;
    if (scalar) {
      fixed.scalar_operation = operation;
      fixed.skip_product = true;
      fixed.runtime_scalar = reversed;
    } else if (abs || neg || exp) {
      fixed.matrix_unary.emplace_back(operation);
      fixed.skip_product = true;
    }
    const auto fixture =
        MakeLoadedFixture(LoadCase::Ordinary, width, ir::SplitMode::None, operation, dtype, reversed, fixed);
    const auto snapshot = prefix.Run(fixture.program);
    ir::CallPtr original;
    ir::VarPtr result;
    bl::OperationFacts facts;
    std::vector<bl::Offer> direct;
    auto observed = provider;
    observed.DescribeOperation = [&](const auto& call, const auto& var, const auto& site) {
      auto description = provider.DescribeOperation(call, var, site);
      if (var && var->name_hint_ == fixture.product->name_hint_) {
        original = call;
        result = var;
        facts = site;
        for (const auto& offer : description.offers) {
          if (offer.recipe.actions.back().configured_result &&
              std::all_of(offer.inputs.begin(), offer.inputs.end(), [](const auto& port) {
                return port.layout.scatter == ir::TileLayout::none_box;
              })) {
            direct.push_back(offer);
          }
        }
      }
      return description;
    };
    const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(snapshot), observed);
    assert(original && result && facts.context.independent_device_entry && facts.context.uses_pypto_planner &&
           direct.size() == 2 && instance.Baseline());
    assert(instance.Numeric().operations.size() == 3);
    if (scalar) assert(instance.Numeric().operations.front().choices.front().inputs.size() == 1);
    const bool subtract = ir::IsOp(original, "tile.sub") || ir::IsOp(original, "tile.col_expand_sub");
    if (subtract) {
      assert(ir::IsOp(original, reversed ? "tile.sub" : "tile.col_expand_sub"));
      if (reversed) {
        const auto ordinary = suffix.Run(snapshot);
        ir::VarPtr expanded;
        bool ordered = false;
        for (const auto& [_, function] : ordinary->functions_) {
          if (function->func_type_ != ir::FunctionType::AIV) continue;
          for (const auto& statement : ir::As<ir::SeqStmts>(function->body_)->stmts_) {
            const auto assign = ir::As<ir::AssignStmt>(statement);
            const auto call = assign ? ir::As<ir::Call>(assign->value_) : nullptr;
            if (ir::IsOp(call, "tile.col_expand")) expanded = assign->var_;
            if (ir::IsOp(call, "tile.sub")) {
              assert(expanded && call->args_[0] == expanded);
              const auto matrix = ir::As<ir::Var>(call->args_[1]);
              assert(matrix && matrix->name_hint_ == "matrix");
              ordered = true;
            }
          }
        }
        assert(ordered);
      }
    }
    if (dtype == DataType::FP32 && !abs && !neg && !exp && !scalar) {
      auto prospective = facts;
      prospective.context.buffer_may_select = true;
      const auto retained = provider.DescribeOperation(original, result, prospective);
      assert(std::count_if(retained.offers.begin(), retained.offers.end(), [](const auto& offer) {
               return std::all_of(offer.inputs.begin(), offer.inputs.end(), [](const auto& port) {
                 return port.layout.scatter == ir::TileLayout::none_box;
               });
             }) == static_cast<ptrdiff_t>(direct.size() + 1));
    }
    if (width == 128) {
      const auto excludes_vf = [](const al::LayoutInstance& candidate) {
        for (const auto& site : candidate.Sites()) {
          for (const auto& choice : site.choices) {
            if (choice.recipe.actions.back().configured_result) return false;
          }
        }
        return true;
      };
      ir::PassContext ptoas({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                            ir::MemoryPlanner::PtoAS, false, ir::kDefaultRuntimeKind, false);
      ptoas.EnterContext();
      assert(excludes_vf(al::BuildLayoutInstance(al::AnalyzeLayout(snapshot), provider)));
      ptoas.ExitContext();

      auto selection = ir::MutableCopy(snapshot->GetFunction("loaded_fanout"));
      selection->attrs_.emplace_back(ir::kAttrBufferIrSelected, true);
      const auto buffer_program =
          std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{selection}, snapshot->name_, kSpan);
      assert(excludes_vf(al::BuildLayoutInstance(al::AnalyzeLayout(buffer_program), provider)));
    }
    for (const auto& offer : direct) {
      const auto& action = offer.recipe.actions.front();
      if (width == 128 && !abs && !neg && !exp && !scalar && offer.output.compact == ir::CompactMode::null) {
        auto disabled = facts;
        disabled.context.uses_pypto_planner = false;
        const auto unaddressed = provider.DescribeOperation(original, result, disabled);
        assert(std::none_of(unaddressed.offers.begin(), unaddressed.offers.end(), [](const auto& item) {
          return item.recipe.actions.back().configured_result != nullptr;
        }));
        // A narrower authored result makes the fused instruction invalid:
        // the ordinary lowering must retain an expansion obligation even
        // when no addressed VF may be introduced.
        const auto orig_type = ir::As<ir::TileType>(result->GetType());
        auto narrow = ir::MutableCopy(orig_type);
        auto view = ir::tile_view_semantics::GetEffectiveTileView(*orig_type);
        view.valid_shape[1] = ir::MakeIndexConst(112, kSpan);
        narrow->tile_view_ = std::move(view);
        const auto implicit = std::make_shared<ir::Call>(ir::OpRegistry::GetInstance().GetOp("tile.mul"),
                                                         original->args_, narrow, kSpan);
        const auto narrowed = Var("narrowed", narrow);
        disabled.output->valid[1] = 112;
        const auto& registry = ir::OpRegistry::GetInstance();
        const auto& registration = registry.GetEntry("tile.mul");
        const auto* access = std::get_if<ir::PointwiseAccess>(&*registration.GetLogicalAccess());
        const auto resolved = ir::ResolvePointwiseAccess(*access, *implicit, narrow);
        assert(resolved);
        disabled.access = *resolved;
        for (const auto* target :
             std::array<const backend::Backend*, 2>{&backend, &backend::Backend910::Instance()}) {
          const auto layout = backend::MakeAscendLayoutImplementation(*target);
          const auto ordinary = layout.DescribeOperation(implicit, narrowed, disabled);
          assert(!ordinary.ordinary.memory.workspace && ordinary.offers.empty());
        }
      }
      const auto typed = al::BindConfiguredCall(original, result, action, *facts.access, original->args_);
      assert(typed && typed->op_ == original->op_ && typed->args_ == original->args_);
      assert(provider.CanLowerConfiguredOperation(typed, facts.context));
      auto invalid = ir::MutableCopy(typed);
      if (scalar) {
        assert(offer.disjoint_output_args == std::vector<size_t>{0});
        invalid->args_[1] = std::make_shared<ir::ConstInt>(1, DataType::INT32, kSpan);
        assert(!provider.CanLowerConfiguredOperation(invalid, facts.context));
      }
      if (exp) {
        invalid->kwargs_.emplace_back("mode", 1);
        assert(!provider.CanLowerConfiguredOperation(invalid, facts.context));
        invalid = ir::MutableCopy(typed);
        invalid->attrs_.emplace_back("high_precision", true);
        assert(!provider.CanLowerConfiguredOperation(invalid, facts.context));
      }
      auto wrong_type = ir::MutableCopy(action.configured_result);
      wrong_type->dtype_ = DataType::INDEX;
      auto wrong_configuration = action;
      wrong_configuration.configured_result = wrong_type;
      assert(!al::BindConfiguredCall(original, result, wrong_configuration, *facts.access, original->args_));

      auto forced = *instance.Baseline();
      const auto product = FindValue(instance.Analysis(), result);
      size_t producer = 0;
      for (; producer < instance.Numeric().operations.size(); ++producer) {
        if (instance.Numeric().operations[producer].output == product) break;
      }
      assert(producer < instance.Numeric().operations.size());
      const auto& choices = instance.Sites()[producer].choices;
      const auto selected = std::find_if(choices.begin(), choices.end(), [&](const auto& choice) {
        const auto& configured = choice.recipe.actions.back().configured_result;
        const auto i = static_cast<size_t>(&choice - choices.data());
        const auto& inputs = instance.Numeric().operations[producer].choices[i].inputs;
        return configured && la::HasLayout(configured, offer.output) &&
               std::all_of(inputs.begin(), inputs.end(), [](const auto& port) { return port.layout == 0; });
      });
      assert(selected != choices.end());
      forced[producer] = static_cast<uint16_t>(selected - choices.begin());
      const auto layout = instance.Numeric().operations[producer].choices[forced[producer]].output_layout;
      for (size_t op = 0; op < forced.size(); ++op) {
        if (op == producer) continue;
        const auto& readers = instance.Numeric().operations[op].choices;
        const auto reader = std::find_if(readers.begin(), readers.end(), [&](const auto& choice) {
          return choice.inputs.size() == 1 && choice.inputs.front().value == product &&
                 choice.inputs.front().layout == layout;
        });
        assert(reader != readers.end());
        forced[op] = static_cast<uint16_t>(reader - readers.begin());
      }
      const auto configured = al::MaterializeLayout(instance, instance.Resolve(forced), backend);
      assert(configured && (*configured)->functions_.size() == snapshot->functions_.size());
      const auto lowered = suffix.Run(*configured);
      ir::FunctionPtr aiv;
      for (const auto& [_, function] : lowered->functions_) {
        if (function->func_type_ == ir::FunctionType::AIV) aiv = function;
      }
      assert(aiv);
      const auto body = ir::As<ir::SeqStmts>(aiv->body_);
      bool found = false;
      for (const auto& statement : body->stmts_) {
        const auto assign = ir::As<ir::AssignStmt>(statement);
        const auto call = assign ? ir::As<ir::Call>(assign->value_) : nullptr;
        const auto helper = ir::ResolveVFCall(call, lowered);
        if (!helper) continue;
        found = true;
        const auto destination = call->args_.back();
        assert(ir::VFReturnedArguments(helper, call).front() == destination);
        const auto dst = ir::As<ir::TileType>(destination->GetType())->memref_;
        assert(dst && (*dst)->size_ == offer.recipe.output.bytes);
        const auto dst_start = ir::As<ir::ConstInt>((*dst)->byte_offset_);
        assert(dst_start);
        for (size_t i = 0; i + 1 < call->args_.size(); ++i) {
          const auto tile = ir::As<ir::TileType>(call->args_[i]->GetType());
          if (!tile) continue;
          const auto src = tile->memref_;
          assert(src);
          const auto src_start = ir::As<ir::ConstInt>((*src)->byte_offset_);
          assert(src_start);
          const auto d = static_cast<uint64_t>(dst_start->value_);
          const auto s = static_cast<uint64_t>(src_start->value_);
          assert(d + (*dst)->size_ <= s || s + (*src)->size_ <= d);
        }
      }
      assert(found);
      std::vector<ir::FunctionPtr> device_functions;
      for (const auto& [_, function] : lowered->functions_) {
        if (function->func_type_ == ir::FunctionType::AIC || function->func_type_ == ir::FunctionType::AIV ||
            function->func_type_ == ir::FunctionType::VF) {
          device_functions.push_back(function);
        }
      }
      const auto device = std::make_shared<ir::Program>(std::move(device_functions), lowered->name_, kSpan);
      const auto bundle = pypto::codegen::PTOCodegen(&backend).GenerateBundle(device, true, false);
      assert(bundle.helpers.size() == 1);
      const auto& native = bundle.helpers.front().source;
      if (subtract) {
        assert(native.find("pto.vmi.vsub %lhs_value, %rhs_value") != std::string::npos);
      }
      if (abs || neg) {
        assert(offer.disjoint_output_args == std::vector<size_t>{0});
        assert(native.find(abs ? "pto.vmi.vabs %lhs_value," : "pto.vmi.vmuls %lhs_value,") !=
               std::string::npos);
        if (neg) assert(native.find("arith.constant -1.000000") != std::string::npos);
      }
      if (exp) assert(native.find("pto.vmi.vexp %lhs_value,") != std::string::npos);
      if (scalar) {
        assert(native.find(muls ? "pto.vmi.vmuls %lhs_value," : "pto.vmi.vadds %lhs_value,") !=
               std::string::npos);
        assert((native.find("arith.negf") != std::string::npos) == subs);
      }
      assert(native.find("pto.vmi.vstore") != std::string::npos);
      assert((native.find("pto.vmi.vgather") != std::string::npos) == (width * dtype.GetByte() % 256 != 0));
      const auto push = bundle.caller_source.find("pto.tpush_to_aic");
      assert(push != std::string::npos &&
             bundle.caller_source.find("pto.tpush_to_aic", push + 1) != std::string::npos);
    }
  }
  context.ExitContext();
  backend::BackendConfig::ResetForTesting();
}

void TestAscendCubeDelivery() {
  backend::BackendConfig::ResetForTesting();
  backend::BackendConfig::SetBackendType(backend::BackendType::Ascend950);
  const auto& target = backend::Backend950::Instance();
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO);
  context.EnterContext();
  FixedOperations direct;
  direct.direct_l0 = true;
  const auto fixture = MakeLoadedFixture(LoadCase::Ordinary, 128, ir::SplitMode::None, "tile.col_expand_mul",
                                         DataType::BF16, false, direct);
  backend::A5LayoutPricing pricing;
  pricing.fifo.source_gap = 1;
  const auto provider = backend::MakeAscendLayoutImplementation(target, pricing);
  const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(fixture.program), provider);
  const auto& graph = instance.Analysis();
  assert(instance.Baseline() && instance.Numeric().operations.size() == 3);
  const auto output = [&](size_t i) { return FindValue(graph, fixture.mat[i]); };
  for (bool packed : {false, true}) {
    al::Assignment choices = *instance.Baseline();
    if (packed) {
      // Both transfers consume the padded producer; there should be no
      // separate Vec repack, and both final Cube allocations still exist.
      for (size_t op = 0; op < choices.size(); ++op) {
        const auto& row = instance.Numeric().operations[op];
        const auto choice = std::find_if(row.choices.begin(), row.choices.end(), [&](const auto& item) {
          const auto tensor = op == 0 ? row.output : item.inputs.front().value;
          const auto layout = op == 0 ? item.output_layout : item.inputs.front().layout;
          return instance.Layouts(tensor)[layout]->compact == ir::CompactMode::row_plus_one;
        });
        assert(choice != row.choices.end());
        choices[op] = static_cast<uint16_t>(choice - row.choices.begin());
      }
    }
    const auto resolved = instance.Resolve(choices);
    assert(resolved.error == al::SolveError::None && resolved.unknown_scratch.empty() &&
           resolved.copies.empty());
    assert(std::count_if(resolved.storage.begin(), resolved.storage.end(), [](const auto& buffer) {
             return buffer.space == ir::MemorySpace::Mat && buffer.borrowed && !buffer.bytes;
           }) == 2);
    for (size_t i = 0; i < fixture.mat.size(); ++i) {
      const auto id = output(i);
      const auto expected = i == 0 ? ir::MemorySpace::Left : ir::MemorySpace::Right;
      const auto& storage = resolved.storage[*resolved.tensor_backings[id]];
      assert(storage.space == expected && storage.bytes == 128 * 128 * 2 && !storage.borrowed);
    }
    assert(Capacity(resolved, 0, ir::MemorySpace::Mat, 1 << 20).error == al::SolveError::InvalidLifetime);
    const auto limits = al::LayoutMemoryLimits(instance, target);
    assert(limits.size() == 1 && limits.front().space == ir::MemorySpace::Vec);
    assert(al::SolveLayout(instance, target).Feasible());
    const auto rewritten = al::MaterializeLayout(instance, resolved, target);
    assert(rewritten);
    const auto split = ir::pass::ExpandMixedKernel()(*rewritten);
    const auto aic = split->GetFunction("loaded_fanout_aic");
    const auto aiv = split->GetFunction("loaded_fanout_aiv");
    assert(aic && aiv);
    const auto& vec = ir::As<ir::SeqStmts>(aiv->body_)->stmts_;
    const auto& cube = ir::As<ir::SeqStmts>(aic->body_)->stmts_;
    size_t pushes = 0;
    size_t vec_moves = 0;
    for (const auto& stmt : vec) {
      if (const auto assign = ir::As<ir::AssignStmt>(stmt)) {
        vec_moves += ir::IsOp(ir::As<ir::Call>(assign->value_), "tile.move");
      }
      const auto eval = ir::As<ir::EvalStmt>(stmt);
      const auto call = eval ? ir::As<ir::Call>(eval->expr_) : nullptr;
      if (!ir::IsOp(call, "tile.tpush_to_aic")) continue;
      ++pushes;
      const auto source = ir::As<ir::TileType>(call->args_[0]->GetType());
      const auto view = ir::tile_view_semantics::GetEffectiveTileView(*source);
      assert(view.compact == (packed ? ir::CompactMode::row_plus_one : ir::CompactMode::null));
    }
    assert(pushes == 2 && vec_moves == (packed ? 0 : 2));
    size_t cube_moves = 0;
    for (const auto& stmt : cube) {
      const auto assign = ir::As<ir::AssignStmt>(stmt);
      const auto call = assign ? ir::As<ir::Call>(assign->value_) : nullptr;
      if (!ir::IsOp(call, "tile.move")) continue;
      const auto destination = ir::As<ir::TileType>(assign->var_->GetType());
      const bool right = destination->memory_space_ == ir::MemorySpace::Right;
      if (!right && destination->memory_space_ != ir::MemorySpace::Left) continue;
      ++cube_moves;
      const auto source = ir::As<ir::TileType>(call->args_[0]->GetType());
      assert(source->memory_space_ == ir::MemorySpace::Mat);
      const auto view = ir::tile_view_semantics::GetEffectiveTileView(*destination);
      assert(view.blayout == (right ? ir::TileLayout::row_major : ir::TileLayout::col_major));
      assert(view.slayout == (right ? ir::TileLayout::col_major : ir::TileLayout::row_major));
    }
    assert(cube_moves == 2);
  }

  const auto split = MakeLoadedFixture(LoadCase::Ordinary, 128, ir::SplitMode::UpDown, "tile.col_expand_mul",
                                       DataType::BF16, false, direct);
  const auto fixed = al::BuildLayoutInstance(al::AnalyzeLayout(split.program), provider);
  assert(
      std::none_of(fixed.Numeric().operations.begin(), fixed.Numeric().operations.end(), [&](const auto& op) {
        return op.output == FindValue(fixed.Analysis(), split.mat[0]) ||
               op.output == FindValue(fixed.Analysis(), split.mat[1]);
      }));
  auto changed = ir::MutableCopy(fixture.program->GetFunction("loaded_fanout"));
  const auto& original = ir::As<ir::SeqStmts>(changed->body_)->stmts_;
  std::vector<ir::StmtPtr> changed_body(original.begin(), original.begin() + 3);
  const auto move = ir::OpRegistry::GetInstance().Create("tile.move", {fixture.product},
                                                         {{"target_memory", ir::MemorySpace::Right},
                                                          {"blayout", ir::TileLayout::col_major},
                                                          {"slayout", ir::TileLayout::row_major}},
                                                         kSpan);
  const auto incompatible = Var("non_native_right", move->GetType());
  changed_body.push_back(std::make_shared<ir::AssignStmt>(incompatible, move, kSpan));
  changed->body_ = std::make_shared<ir::SeqStmts>(std::move(changed_body), kSpan);
  changed->return_types_.clear();
  const auto altered = al::BuildLayoutInstance(al::AnalyzeLayout(std::make_shared<ir::Program>(
                                                   std::vector<ir::FunctionPtr>{changed}, "altered", kSpan)),
                                               provider);
  assert(
      std::none_of(altered.Numeric().operations.begin(), altered.Numeric().operations.end(),
                   [&](const auto& op) { return op.output == FindValue(altered.Analysis(), incompatible); }));
  context.ExitContext();
  backend::BackendConfig::ResetForTesting();
}

// Unit-test prices replace only estimates on checked offers and conversions.
// No fixture changes the provider's available choices, action shape or storage.
struct AscendOracleRates {
  double flat = 10;
  std::array<double, 2> writer{14, 25};
  std::array<double, 2> pack{6, 6};
  std::array<double, 2> fifo{2, 4};
};

size_t CanonicalNzPitch(const bl::Representation& layout) {
  return layout.compact == ir::CompactMode::row_plus_one ? 1 : 0;
}

backend::LayoutImplementation PriceAscendOffers(const backend::LayoutImplementation& actual,
                                                const AscendOracleRates& rates) {
  return {
      [actual, rates](const auto& call, const auto& result, const auto& facts) {
        auto description = actual.DescribeOperation(call, result, facts);
        for (auto& offer : description.offers) {
          auto source = offer.inputs.front().layout;
          for (auto& action : offer.recipe.actions) {
            if (!action.estimate) continue;
            switch (action.kind) {
              case bl::WorkKind::Pointwise:
                action.estimate = bl::Estimate{
                    0, action.configured_result ? rates.writer[CanonicalNzPitch(offer.output)] : rates.flat};
                break;
              case bl::WorkKind::Repack:
                assert(action.execution_layout);
                source = *action.execution_layout;
                action.estimate = bl::Estimate{0, rates.pack[CanonicalNzPitch(source)]};
                break;
              case bl::WorkKind::Transfer:
                action.estimate = bl::Estimate{0, rates.fifo[CanonicalNzPitch(source)]};
                break;
              case bl::WorkKind::View:
              case bl::WorkKind::ByteCopy:
                assert(false);
                break;
            }
          }
        }
        return description;
      },
      [actual, rates](const auto& tensor, const auto& from, const auto& to, const auto& placement) {
        auto copy = actual.DescribeConversion(tensor, from, to, placement);
        if (copy && copy->actions.front().estimate) {
          copy->actions.front().estimate = bl::Estimate{0, rates.pack[CanonicalNzPitch(to)]};
        }
        return copy;
      },
      actual.CanLowerConfiguredOperation, actual.CheckConfiguredResults, actual.AnalyzeConfiguredOrdinary};
}

struct AscendOraclePlan {
  double cycles;
  uint64_t peak;
  size_t packs;
  size_t copies;
};

std::optional<AscendOraclePlan> ExpectedAscendPlan(const AscendOracleRates& rates, Pitch source,
                                                   const std::array<Pitch, 2>& pushes, uint64_t executions) {
  constexpr uint64_t kPayload = 128 * 128 * 2;
  constexpr uint64_t kRowBytes = 128 * 2;
  const auto bytes = [kPayload, kRowBytes](Pitch pitch) {
    return kPayload + (pitch == Padded ? kRowBytes : 0);
  };
  if (source != Flat) {
    if (pushes[0] != source || pushes[1] != source) return std::nullopt;
    return AscendOraclePlan{executions * (rates.writer[source - 1] + 2 * rates.fifo[source - 1]),
                            kPayload + kRowBytes + bytes(source), 0, 0};
  }

  std::array<size_t, PitchCount> uses{};
  for (Pitch push : pushes) ++uses[push];
  double cycles = rates.flat;
  uint64_t peak = 2 * kPayload + kRowBytes;
  uint64_t live = kPayload;
  size_t copies = 0;
  size_t packs = uses[Flat];
  for (Pitch shared : {Plain, Padded}) {
    if (!uses[shared]) continue;
    ++copies;
    ++packs;
    live += bytes(shared);
    cycles += rates.pack[shared - 1];
  }
  peak = std::max(peak, live);
  if (uses[Flat] == 0) live -= kPayload;
  for (Pitch push : pushes) {
    if (push == Flat) {
      peak = std::max(peak, live + kPayload);
      cycles += rates.pack[0] + rates.fifo[0];
    } else {
      cycles += rates.fifo[push - 1];
    }
    if (--uses[push] == 0) live -= bytes(push);
  }
  assert(live == 0);
  return AscendOraclePlan{cycles * executions, peak, packs, copies};
}

void TestAscendRealProviderOracle() {
  const auto& backend = backend::Backend950::Instance();
  backend::A5LayoutPricing coefficients;
  coefficients.fifo.source_gap = 1;
  const auto actual = backend::MakeAscendLayoutImplementation(backend, coefficients);
  const auto fixture = MakeLoadedFixture(LoadCase::Ordinary, 128, ir::SplitMode::None, "tile.col_expand_mul");
  auto graph = al::AnalyzeLayout(fixture.program);
  const auto value = FindValue(graph, fixture.send);
  const auto producer = graph.tensors[value].defined_at;
  const auto region = graph.sites[producer].region;
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO, false, ir::kDefaultRuntimeKind, false);
  context.EnterContext();

  const std::array cases{
      AscendOracleRates{10, {14, 25}, {6, 6}, {2, 4}},
      AscendOracleRates{10, {14, 25}, {3, 6}, {2, 4}},
      AscendOracleRates{10, {14, 25}, {4, 6}, {2, 4}},
      AscendOracleRates{10, {14, 9}, {6, 3}, {2, 1}},
  };
  for (const auto& rates : cases) {
    for (uint64_t executions : {1, 3}) {
      graph.regions[region].executions = executions;
      const auto instance = al::BuildLayoutInstance(graph, PriceAscendOffers(actual, rates));
      assert(instance.Baseline() && instance.Numeric().operations.size() == 3 &&
             instance.Copies().size() == 2);
      const auto& ops = instance.Numeric().operations;
      const auto pitch = [&](uint16_t id) {
        const auto& layout = *instance.Layouts(value)[id];
        if (layout.scatter == ir::TileLayout::none_box) return Flat;
        return CanonicalNzPitch(layout) == 0 ? Plain : Padded;
      };
      assert(ops[0].choices.size() == 3 && ops[1].choices.size() == 3 && ops[2].choices.size() == 3);
      double best = std::numeric_limits<double>::infinity();
      double tight_best = std::numeric_limits<double>::infinity();
      constexpr uint64_t kTight = 128 * 128 * 4 + 128 * 2;
      size_t legal = 0;
      for (uint16_t producer_choice = 0; producer_choice < 3; ++producer_choice) {
        const auto source = pitch(ops[0].choices[producer_choice].output_layout);
        for (uint16_t left = 0; left < 3; ++left) {
          for (uint16_t right = 0; right < 3; ++right) {
            const std::array pushes{pitch(ops[1].choices[left].inputs[0].layout),
                                    pitch(ops[2].choices[right].inputs[0].layout)};
            const auto expected = ExpectedAscendPlan(rates, source, pushes, executions);
            const auto selected = instance.Resolve({producer_choice, left, right});
            assert(expected.has_value() == (selected.error == al::SolveError::None));
            if (!expected) continue;
            ++legal;
            const auto capacity = Capacity(selected, region, ir::MemorySpace::Vec, 1 << 20);
            assert(capacity.error == al::SolveError::None && capacity.peak == expected->peak);
            assert(selected.copies.size() == expected->copies);
            double cycles = 0;
            size_t packs = 0;
            size_t transfers = 0;
            for (const auto& event : selected.events) {
              cycles += event.cycles.value();
              packs += event.work == bl::WorkKind::Repack;
              transfers += event.work == bl::WorkKind::Transfer;
            }
            assert(cycles == expected->cycles && packs == expected->packs && transfers == 2);
            for (const auto& mat : fixture.mat) {
              const auto backing = selected.tensor_backings[FindValue(graph, mat)];
              assert(backing && selected.storage[*backing].borrowed && !selected.storage[*backing].bytes);
            }
            best = std::min(best, expected->cycles);
            if (expected->peak <= kTight) tight_best = std::min(tight_best, expected->cycles);
          }
        }
      }
      assert(legal == 11);
      const auto solved = al::Solve(instance.Numeric());
      assert(solved.Feasible() && solved.score.cycles == best);
      assert(al::Solve(instance.Numeric()).choices == solved.choices);
      const auto memory = [&](const al::Assignment& assignment) {
        return instance.Resolve(assignment).MemoryRegions({{region, ir::MemorySpace::Vec, kTight}});
      };
      const auto repaired = al::SolveWithCapacity(instance.Numeric(), memory, {}, al::Algorithm::Treewidth,
                                                  std::nullopt, instance.Baseline());
      assert(repaired.Feasible() && repaired.score.cycles == tight_best);
      assert(al::CheckCapacity(memory(repaired.choices).front()).error == al::SolveError::None);
      if (rates.writer[1] == 9) {
        assert(solved.score.cycles == 11 * executions && repaired.choices != solved.choices);
      }
    }
  }
  assert(ExpectedAscendPlan(cases[0], Flat, {Flat, Flat}, 1)->cycles == 26);
  assert(ExpectedAscendPlan(cases[0], Flat, {Plain, Plain}, 1)->cycles == 20);
  assert(ExpectedAscendPlan(cases[0], Plain, {Plain, Plain}, 1)->cycles == 18);
  assert(ExpectedAscendPlan(cases[1], Flat, {Flat, Flat}, 1)->cycles == 20);
  assert(ExpectedAscendPlan(cases[1], Flat, {Plain, Plain}, 1)->cycles == 17);
  assert(ExpectedAscendPlan(cases[1], Plain, {Plain, Plain}, 1)->cycles == 18);
  // Analyze the two functions as independent entries, as required by the
  // addressed VF gate. Their invocation counts are deliberately unequal.
  auto side_function = ir::MutableCopy(fixture.program->GetFunction("loaded_fanout"));
  side_function->name_ = "loaded_with_flat_side";
  auto side_body = ir::MutableCopy(ir::As<ir::SeqStmts>(side_function->body_));
  auto returns = ir::As<ir::ReturnStmt>(side_body->stmts_.back())->value_;
  returns.push_back(fixture.send);
  side_body->stmts_.back() = std::make_shared<ir::ReturnStmt>(std::move(returns), kSpan);
  side_function->return_types_.push_back(fixture.send->GetType());
  side_function->body_ = side_body;
  const auto with_side =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{side_function}, "flat_consumer", kSpan);
  auto side_graph = al::AnalyzeLayout(with_side);
  const auto side_value = FindValue(side_graph, fixture.send);
  const auto side_region = side_graph.sites[side_graph.tensors[side_value].defined_at].region;
  graph.regions[region].executions = 2;
  side_graph.regions[side_region].executions = 5;
  const auto priced = PriceAscendOffers(actual, cases[0]);
  const auto direct = al::BuildLayoutInstance(graph, priced);
  const auto with_flat_use = al::BuildLayoutInstance(std::move(side_graph), priced);
  const auto direct_choice = al::Solve(direct.Numeric());
  const auto shared_choice = al::Solve(with_flat_use.Numeric());
  assert(direct_choice.Feasible() && shared_choice.Feasible());
  assert(direct_choice.score.cycles == 2 * (14 + 2 * 2));
  assert(shared_choice.score.cycles == 5 * (10 + 6 + 2 * 2) &&
         shared_choice.score.cycles < BaselineCost(with_flat_use));
  const auto& producer_choices = with_flat_use.Sites().front().choices;
  assert(std::any_of(producer_choices.begin(), producer_choices.end(), [](const auto& choice) {
    return choice.recipe.actions.back().configured_result != nullptr;
  }));
  assert(with_flat_use.Numeric().values[side_value].native_boundary == 1);
  assert(with_flat_use.Numeric().operations.front().choices[shared_choice.choices.front()].output_layout ==
         0);
  const auto shared_plan = with_flat_use.Resolve(shared_choice.choices);
  assert(shared_plan.error == al::SolveError::None && shared_plan.copies.size() == 1 &&
         shared_plan.copies.front().users.size() == 2);
  context.ExitContext();
}

void TestAscendProviderFanoutAndConfiguredOffers() {
  constexpr size_t kReaders = 256;
  const auto& backend = backend::Backend950::Instance();
  backend::A5LayoutPricing rates;
  rates.fifo.source_gap = 1;
  const auto provider = backend::MakeAscendLayoutImplementation(backend, rates);
  const auto fixture = MakeLoadedFixture(LoadCase::Ordinary, 128, ir::SplitMode::None, "tile.col_expand_mul");
  auto function = ir::MutableCopy(fixture.program->GetFunction("loaded_fanout"));
  const auto& original = ir::As<ir::SeqStmts>(function->body_)->stmts_;
  std::vector<ir::StmtPtr> statements(original.begin(), original.begin() + 3);
  const auto& registry = ir::OpRegistry::GetInstance();
  for (size_t reader = 0; reader < kReaders; ++reader) {
    const auto call =
        registry.Create("tile.move", {fixture.send}, {{"target_memory", ir::MemorySpace::Mat}}, kSpan);
    statements.push_back(
        std::make_shared<ir::AssignStmt>(Var("mat" + std::to_string(reader), call->GetType()), call, kSpan));
  }
  function->return_types_.clear();
  statements.push_back(std::make_shared<ir::ReturnStmt>(std::vector<ir::ExprPtr>{}, kSpan));
  function->body_ = std::make_shared<ir::SeqStmts>(std::move(statements), kSpan);
  const auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{function}, "large_ascend_fanout", kSpan);

  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO, false, ir::kDefaultRuntimeKind, false);
  context.EnterContext();
  size_t operations = 0;
  size_t conversions = 0;
  auto counted = provider;
  counted.DescribeOperation = [&](const auto& call, const auto& result, const auto& facts) {
    ++operations;
    return provider.DescribeOperation(call, result, facts);
  };
  counted.DescribeConversion = [&](const auto& tensor, const auto& from, const auto& to,
                                   const auto& placement) {
    ++conversions;
    return provider.DescribeConversion(tensor, from, to, placement);
  };
  const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(program), counted);
  context.ExitContext();
  const auto& graph = instance.Analysis();
  const auto producer = FindValue(graph, fixture.send);
  assert(graph.tensors[producer].users.size() == kReaders);
  assert(instance.Baseline() && instance.Numeric().operations.size() == kReaders + 1 &&
         instance.Copies().size() == 2 && operations == kReaders + 3 && conversions == 2);
  al::Assignment shared(kReaders + 1, 1);
  shared[0] = 0;
  const auto selected = instance.Resolve(shared);
  assert(selected.error == al::SolveError::None && selected.copies.size() == 1 &&
         selected.copies.front().users.size() == kReaders);
  assert(operations == kReaders + 3 && conversions == 2);
  std::cout << "Ascend fanout readers=" << kReaders << " sites=" << graph.sites.size()
            << " implementations=" << operations << " conversion queries=" << conversions << '\n';

  for (int64_t columns : {128, 256, 512, 1024}) {
    constexpr int64_t rows = 16;
    const auto lhs = Var("matrix", Tile({rows, columns}, {rows, columns}));
    const auto rhs = Var("row", Tile({1, columns}, {1, columns}));
    const auto call = registry.Create("tile.col_expand_mul", {lhs, rhs}, kSpan);
    const auto result = Var("product", call->GetType());
    const auto type = ir::As<ir::TileType>(result->GetType());
    const auto projection = ir::PointwiseSiteAccess{ir::ObjectKind::Mul,
                                                    {ir::Projection{ir::Index::Row, ir::Index::Column},
                                                     ir::Projection{ir::Index::Zero, ir::Index::Column}}};
    const bl::Representation flat{ir::MemorySpace::Vec, ir::TileLayout::row_major, ir::TileLayout::none_box,
                                  512};
    const auto width = static_cast<uint64_t>(columns);
    const bl::TensorFacts matrix{flat, DataType::FP16, {rows, width}, {rows, width}, true};
    const bl::TensorFacts row{flat, DataType::FP16, {1, width}, {1, width}, true};
    const bl::OperationFacts facts{projection,
                                   matrix,
                                   {{matrix, nullptr, bl::OperandInitialization::Defined},
                                    {row, nullptr, bl::OperandInitialization::Defined}},
                                   {ir::FunctionType::InCore, std::nullopt, false, true, true}};
    const auto description = provider.DescribeOperation(call, result, facts);
    assert(description.offers.size() == 3);
    assert(description.offers.back().output.compact == ir::CompactMode::row_plus_one);
    for (const auto& alternative : {description.offers[1], description.offers[2]}) {
      const auto& writer = alternative.recipe.actions.front();
      assert(writer.configured_result && writer.lowering == bl::Lowering::Configured && type);
      assert(la::HasLayout(writer.configured_result, alternative.output));
    }
    auto ordinary_only = facts;
    ordinary_only.ordinary_only = true;
    const auto ordinary = provider.DescribeOperation(call, result, ordinary_only);
    assert(ordinary.offers.empty() && ordinary.ordinary.output == description.ordinary.output);
  }
}

class BackendWithoutLayout final : public backend::Backend {
 public:
  std::string GetTypeName() const override { return "test-target"; }
  std::string GetArchFamily() const override { return "test-family"; }
};

backend::LayoutImplementation IndependentLayoutImplementation(bool ordinary_price) {
  return {
      [ordinary_price](const ir::CallPtr&, const ir::VarPtr&, const bl::OperationFacts& facts) {
        if (!facts.access || !facts.output) return bl::OperationDescription{};
        const auto& result = *facts.output;
        const auto elements = ElementCount(result);
        const auto bytes = result.shape[0] * result.shape[1] * result.dtype.GetByte();
        bl::OperationDescription description{{{bytes}, bl::kNoExtraWorkspace, true}, {}};
        std::vector<bl::InputPort> inputs;
        for (const auto& input : facts.inputs) {
          if (!input.tensor) return bl::OperationDescription{};
          inputs.push_back({input.tensor->declared, false, std::nullopt});
        }
        const auto add = [&](bool declared, const std::vector<bl::InputPort>& ports,
                             const bl::Representation& output, al::Work work, uint64_t scratch = 0) {
          auto recipe = MakeRecipe(std::move(work), bytes);
          if (scratch) recipe.temporaries->push_back({output.space, scratch, 0, 0, std::nullopt});
          description.offers.push_back({ports, output, std::move(recipe), declared, {}});
        };
        if (const auto* pointwise = std::get_if<ir::PointwiseSiteAccess>(&*facts.access)) {
          for (auto& input : inputs) input.native = true;
          for (bool column_major : {false, true}) {
            auto output = result.declared;
            if (column_major) output.block = ir::TileLayout::col_major;
            // The synthetic column writer uses an eight-column staging stripe
            // and processes four times as many elements per cycle.
            const auto scratch = column_major ? result.shape[0] * 8 * result.dtype.GetByte() : 0;
            const double lanes = column_major ? 512 : 128;
            al::Work work{bl::WorkKind::Pointwise,
                          {},
                          {},
                          column_major ? bl::Lowering::Explicit : bl::Lowering::KeepOriginal};
            if (column_major || ordinary_price) {
              work.estimate = bl::Estimate{column_major ? 3.0 : 2.0, elements / lanes};
            }
            add(!column_major, inputs, output, std::move(work), scratch);
          }
        } else {
          const al::Work work{
              bl::WorkKind::Transfer, {}, {}, bl::Lowering::KeepOriginal, bl::Estimate{1, elements / 512.0}};
          add(true, inputs, result.declared, work);
          inputs.front().layout.block = ir::TileLayout::col_major;
          add(false, inputs, result.declared, work);
        }
        return description;
      },
      [](const auto&, const auto&, const auto&, const auto&) -> std::optional<bl::Recipe> {
        // Layouts can be selected at a producer, but cannot be converted later.
        return std::nullopt;
      }};
}

class IndependentLayoutBackend final : public backend::Backend {
 public:
  explicit IndependentLayoutBackend(const backend::LayoutImplementation& implementation) {
    RegisterExtension(&implementation);
  }

  explicit IndependentLayoutBackend(bool ordinary_price = true) {
    static const auto complete = IndependentLayoutImplementation(true);
    static const auto unpriced = IndependentLayoutImplementation(false);
    RegisterExtension(ordinary_price ? &complete : &unpriced);
  }

  std::string GetTypeName() const override { return "independent-test-target"; }
  std::string GetArchFamily() const override { return "independent-test-family"; }
};

class ConfiguredGateBackend final : public backend::Backend {
 public:
  explicit ConfiguredGateBackend(const backend::LayoutImplementation& implementation)
      : Backend(backend::Backend950::Instance().GetSoC()) {
    RegisterExtension(&implementation);
    RegisterExtension(backend::Backend950::Instance().GetExtension<backend::AscendCrossCoreSpec>());
  }

  std::string GetTypeName() const override { return "configured-gate-target"; }
  std::string GetArchFamily() const override { return "ascend"; }
};

std::vector<la::UseId> StoreReaders(const la::LayoutAnalysis& graph, const ir::FunctionPtr& function) {
  std::vector<la::UseId> readers;
  for (la::SiteId id = 0; id < graph.sites.size(); ++id) {
    const auto& site = graph.sites[id];
    if (graph.regions[site.region].function != function ||
        !ir::IsOp(ir::As<ir::Call>(site.invocation), "tile.store")) {
      continue;
    }
    const auto reader = la::FindFixedStoreInput(graph, id);
    assert(reader);
    readers.push_back(*reader);
  }
  return readers;
}

void CheckRewrittenStoreReaders(const ir::ProgramPtr& original, const ir::ProgramPtr& rewritten,
                                const std::string& name, const backend::Backend& backend) {
  const auto& target = backend.RequireExtension<backend::LayoutImplementation>();
  const auto before = la::AnalyzeLayout(original);
  const auto after = la::AnalyzeLayout(rewritten);
  const auto before_function = original->GetFunction(name);
  const auto after_function = rewritten->GetFunction(name);
  const auto before_readers = StoreReaders(before, before_function);
  const auto after_readers = StoreReaders(after, after_function);
  assert(before_readers.size() == 2 && after_readers.size() == 2);

  ir::VarPtr expected;
  la::SiteId view_site = 0;
  for (la::SiteId id = 0; id < after.sites.size(); ++id) {
    const auto& site = after.sites[id];
    if (after.regions[site.region].function != after_function ||
        !ir::IsOp(ir::As<ir::Call>(site.invocation), "tile.transpose_view")) {
      continue;
    }
    assert(!expected);
    expected = ir::As<ir::AssignStmt>(site.statement)->var_;
    view_site = id;
  }
  assert(expected && view_site < after_readers[0].site && after_readers[0].site < after_readers[1].site);
  assert(ir::As<ir::AssignStmt>(after.sites[after_readers[0].site].statement));
  assert(ir::As<ir::EvalStmt>(after.sites[after_readers[1].site].statement));

  la::ExternalStorageIndex inventory(after);
  const la::LayoutOperationEvidence evidence(after);
  for (size_t i = 0; i < before_readers.size(); ++i) {
    const auto previous = before_readers[i];
    const auto current = after_readers[i];
    const auto& old_site = before.sites[previous.site];
    const auto& new_site = after.sites[current.site];
    const auto& read = new_site.uses[current.occurrence];
    const auto old_call = ir::As<ir::Call>(old_site.invocation);
    const auto new_call = ir::As<ir::Call>(new_site.invocation);
    assert(old_call->args_.size() == new_call->args_.size());
    assert(old_site.uses[previous.occurrence].operand != expected && read.operand == expected);
    assert(after.tensors[*read.tensor].definition == expected);
    for (size_t slot = 0; slot < old_call->args_.size(); ++slot) {
      assert(new_call->args_[slot] == (slot == read.slot ? expected : old_call->args_[slot]));
    }
    const la::ReboundFixedInput confirmed{previous, new_site.statement, expected};
    assert(
        la::CheckReboundFixedInput(before, confirmed, after, current.site, target, evidence, inventory, {}));

    // A similarly typed value or an occurrence from the other store cannot
    // replace this reader's exact SSA operand and resolved logical access.
    auto wrong = confirmed;
    wrong.operand = Var("same_layout_wrong_value", expected->GetType());
    assert(!la::CheckReboundFixedInput(before, wrong, after, current.site, target, evidence, inventory, {}));
    wrong = confirmed;
    wrong.original = before_readers[1 - i];
    assert(!la::CheckReboundFixedInput(before, wrong, after, current.site, target, evidence, inventory, {}));
    wrong = confirmed;
    wrong.original.occurrence = old_site.uses.size();
    assert(!la::CheckReboundFixedInput(before, wrong, after, current.site, target, evidence, inventory, {}));
  }
}

void TestCheckedStoreBoundary() {
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto& backend = backend::Backend950::Instance();
  const auto vec = ir::MemorySpace::Vec;
  const auto shape = [](int64_t rows, int64_t cols) {
    return std::make_shared<ir::MakeTuple>(
        std::vector<ir::ExprPtr>{ir::MakeIndexConst(rows, kSpan), ir::MakeIndexConst(cols, kSpan)}, kSpan);
  };
  const auto input = Var(
      "input", std::make_shared<ir::TensorType>(std::vector<int64_t>{16, 128}, DataType::FP16, std::nullopt));
  const auto dn = ir::TensorView(std::vector<int64_t>{1, 32}, ir::TensorLayout::DN);
  const auto output = Var("output", std::make_shared<ir::TensorType>(std::vector<int64_t>{32, 144},
                                                                     DataType::FP16, std::nullopt, dn));
  const auto load = registry.Create("tile.load", {input, shape(0, 0), shape(16, 128), shape(16, 128)},
                                    {{"target_memory", vec}}, kSpan);
  const auto source = Var("source", load->GetType());
  const auto store = registry.Create("tile.store", {source, shape(16, 8), output}, {}, kSpan);
  const auto assigned = Var("assigned", store->GetType());
  const auto second = registry.Create("tile.store", {source, shape(0, 0), assigned}, {}, kSpan);
  const auto make = [&](const ir::CallPtr& first, const ir::CallPtr& last,
                        const ir::CallPtr& intervening = nullptr) {
    std::vector<ir::StmtPtr> statements{std::make_shared<ir::AssignStmt>(source, load, kSpan),
                                        std::make_shared<ir::AssignStmt>(assigned, first, kSpan)};
    if (intervening) statements.push_back(std::make_shared<ir::EvalStmt>(intervening, kSpan));
    statements.push_back(std::make_shared<ir::EvalStmt>(last, kSpan));
    statements.push_back(std::make_shared<ir::ReturnStmt>(std::vector<ir::ExprPtr>{assigned}, kSpan));
    const auto body = std::make_shared<ir::SeqStmts>(std::move(statements), kSpan);
    const auto function = std::make_shared<ir::Function>(
        "store", std::vector{input, output}, std::vector{ir::ParamDirection::In, ir::ParamDirection::Out},
        std::vector{output->GetType()}, body, kSpan, ir::FunctionType::InCore);
    return std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{function}, "stores", kSpan);
  };
  const auto program = make(store, second);
  const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(program), backend);
  assert(instance.Baseline() && instance.OrdinaryPlan().copies.size() == 1);
  const auto& plan = instance.OrdinaryPlan();
  const auto& stored = plan.copies.front();
  assert(stored.users.size() == 2 && instance.IsOrdinaryCopy(stored));
  auto wrong_users = stored;
  wrong_users.users.pop_back();
  assert(!instance.IsOrdinaryCopy(wrong_users));
  const auto& graph = instance.Analysis();
  la::LayoutOperationEvidence evidence(graph);
  const auto& target = backend.RequireExtension<backend::LayoutImplementation>();
  const auto load_site = graph.tensors[FindValue(graph, source)].defined_at;
  std::optional<la::TensorId> loaded;
  auto load_facts = evidence.ForCall(load_site, load, loaded);
  assert(loaded);
  load_facts.ordinary_only = true;
  assert(evidence.Publish(load_site, *loaded, load_facts,
                          target.DescribeOperation(load, source, load_facts).ordinary,
                          evidence.InputsDefined(load_site, load_facts)));
  const auto fixed = la::CollectFixedInputs(graph, target, evidence);
  const auto& store_entry = registry.GetEntry("tile.store");
  const std::array<ir::VarPtr, 2> destinations{output, assigned};
  for (size_t i = 0; i < stored.users.size(); ++i) {
    const auto reader = stored.users[i];
    const auto& site = graph.sites[reader.site];
    const auto& use = site.uses[reader.occurrence];
    const auto invoke = ir::As<ir::Call>(site.invocation);
    assert(fixed[reader.site] && fixed[reader.site]->use == reader);
    assert(site.store_operands->destination_slot == store_entry.GetOutputReusesInputArg());
    assert(site.store_operands->destination == destinations[i] && site.store_operands->gm_write_chain);
    assert(ir::ReadsDataArgument(*site.access, use.slot) && use.operand == source);
    assert(store_entry.GetArgEffect(use.slot, invoke->kwargs_) == ir::ArgEffect::Read);
    assert(store_entry.GetArgEffect(site.store_operands->destination_slot, invoke->kwargs_) ==
           ir::ArgEffect::Write);
    assert(fixed[reader.site]->ordinary_repair == fixed[stored.users.front().site]->ordinary_repair);
    assert(!la::BindFixedStoreInput(graph, {reader.site, reader.occurrence + 1}, invoke, source, source));
    const auto reloaded = ir::MutableCopy(invoke);
    reloaded->op_ = std::make_shared<ir::Op>(invoke->op_->name_);
    assert(la::BindFixedStoreInput(graph, reader, reloaded, source, source));
  }

  backend::BackendConfig::ResetForTesting();
  backend::BackendConfig::SetBackendType(backend::BackendType::Ascend950);
  const auto rewritten = ir::pass::ResolveBackendOpLayouts()(program);
  backend::BackendConfig::ResetForTesting();
  CheckRewrittenStoreReaders(program, rewritten, "store", backend);
  const auto rewritten_graph = la::AnalyzeLayout(rewritten);
  assert(std::count_if(rewritten_graph.sites.begin(), rewritten_graph.sites.end(), [](const auto& site) {
           return ir::IsOp(ir::As<ir::Call>(site.invocation), "tile.transpose");
         }) == 1);
  const auto& binding = instance.Copies()[stored.binding];
  const auto& recipe = binding.recipe.recipe;
  constexpr uint64_t footprint = 16 * 128 * 2;
  assert(recipe.expanded_copy && recipe.output.bytes == footprint && recipe.temporaries->size() == 1 &&
         recipe.temporaries->front().bytes == footprint);
  const auto limits = al::LayoutMemoryLimits(instance, backend);
  assert(limits.size() == 1);
  assert(al::CheckCapacity(plan.MemoryRegions(limits).front()).peak == 3 * footprint);
  auto restricted = al::BuildLayoutMemoryConstraints(instance, backend);
  restricted.RestrictToOrdinaryRoots(instance, {true});
  assert(al::CheckLayoutAssignment(instance, plan, restricted));
  auto wrong_plan = plan;
  wrong_plan.copies.front() = wrong_users;
  assert(!restricted.RespectsPinnedDomains(instance, wrong_plan));
  assert(*al::MaterializeLayout(instance, plan, backend) == program);
  const auto& from = *instance.Layouts(binding.conversion.value)[binding.conversion.source];
  const auto& to = *instance.Layouts(binding.conversion.value)[binding.conversion.target];
  assert(la::CheckCopyBinding(recipe, source, from, to));
  for (int change : {0, 1, 2}) {
    auto malformed = recipe;
    auto& copy = *malformed.expanded_copy;
    if (change == 0) {
      copy.backing = copy.scratch.front();
    } else if (change == 1) {
      copy.statements.push_back(copy.statements.back());
    } else {
      // The footprint matches, but TTRANS scratch requires the source's axes.
      const auto& scratch = copy.statements.front();
      const auto call = ir::As<ir::Call>(scratch->value_);
      const auto wrong = registry.Create(call->op_->name_, {shape(32, 64)}, call->kwargs_, kSpan);
      const auto wrong_var = Var("same_size", wrong->GetType());
      copy.scratch.front() = wrong_var;
      copy.statements.front() = std::make_shared<ir::AssignStmt>(wrong_var, wrong, kSpan);
      auto transposed = ir::MutableCopy(copy.statements[1]);
      auto physical = ir::MutableCopy(ir::As<ir::Call>(transposed->value_));
      physical->args_[3] = wrong_var;
      transposed->value_ = physical;
      copy.statements[1] = transposed;
    }
    assert(!la::CheckCopyBinding(malformed, source, from, to));
  }

  // A self-consistent template can still refer to the wrong SSA value.
  // Allow a type-preserving remap at emission, but require the anchored
  // producer identity when collecting the recipe.
  const auto different_source = Var("same_type_different_source", source->GetType());
  auto misdirected = recipe;
  auto& expansion = *misdirected.expanded_copy;
  expansion.source = different_source;
  const auto write = ir::MutableCopy(expansion.statements[1]);
  const auto transpose = ir::MutableCopy(ir::As<ir::Call>(write->value_));
  transpose->args_[0] = different_source;
  write->value_ = transpose;
  expansion.statements[1] = write;
  assert(la::CheckCopyBinding(misdirected, source, from, to));

  auto wrong_backend = target;
  wrong_backend.DescribeConversion = [&](const auto&, const auto&, const auto&, const auto&) {
    return std::optional{misdirected};
  };
  const auto rejected = la::CollectFixedInputs(graph, wrong_backend, evidence);
  for (const auto reader : stored.users) assert(!rejected[reader.site]);
  const ConfiguredGateBackend wrong_target(wrong_backend);
  const auto function = program->GetFunction("store");
  assert(ir::ResolveFunctionBackendLayouts(function, wrong_target) == function);

  assert(la::CheckCopyBinding(recipe, different_source, from, to));
  std::vector<ir::StmtPtr> rebound;
  size_t names = 0;
  const auto copy = la::BindExpandedCopy(
      *recipe.expanded_copy, different_source, [&] { return "remapped" + std::to_string(names++); }, rebound);
  const auto remapped = ir::As<ir::AssignStmt>(copy.source_read);
  assert(remapped && ir::As<ir::Call>(remapped->value_)->args_[0] == different_source);

  const auto update =
      registry.Create("tile.set_validshape",
                      {source, ir::MakeIndexConst(8, kSpan), ir::MakeIndexConst(128, kSpan)}, {}, kSpan);
  const auto stale = al::BuildLayoutInstance(al::AnalyzeLayout(make(store, second, update)), backend);
  assert(stale.Baseline() && stale.OrdinaryPlan().copies.size() == 1);
  const auto& users = stale.OrdinaryPlan().copies.front().users;
  assert(users.size() == 1 && stale.Analysis().sites[users.front().site].invocation == store);

  // The registry rejects these offsets at construction. Check a stale typed
  // call as it could appear in a transformed or deserialized snapshot.
  auto invalid = ir::MutableCopy(store);
  invalid->args_[1] = shape(16, 17);
  const auto unsafe = al::BuildLayoutInstance(al::AnalyzeLayout(make(invalid, invalid)), backend);
  assert(unsafe.Baseline() && unsafe.OrdinaryPlan().copies.empty());
}

void TestRowReductionBackendEvidence() {
  using Init = bl::OperandInitialization;
  using ir::MemorySpace;
  const auto& ascend = backend::Backend950::Instance();
  class Override final : public backend::Backend {
   public:
    explicit Override(const backend::Backend& original) : Backend(original.GetSoC()) {
      RegisterExtension(original.GetExtension<backend::AscendCrossCoreSpec>());
      RegisterExtension(&backend::GetAscend950TargetSpec());
    }
    std::string GetTypeName() const override { return "fixed-row-test"; }
    std::string GetArchFamily() const override { return "ascend"; }
  };
  const auto& registry = ir::OpRegistry::GetInstance();
  for (const char* name : {"tile.row_sum", "tile.row_max", "tile.row_min"}) {
    const auto input = Var("src", Tile({16, 128}, {16, 128}));
    const auto scratch = Var("scratch", input->GetType());
    const auto call = registry.Create(name, {input, scratch}, kSpan);
    const bl::Representation flat{MemorySpace::Vec, ir::TileLayout::row_major, ir::TileLayout::none_box, 512};
    auto column = flat;
    column.block = ir::TileLayout::col_major;
    const bl::TensorFacts source{flat, DataType::FP16, {16, 128}, {16, 128}, true};
    const bl::TensorFacts result{column, DataType::FP16, {16, 1}, {16, 1}, true};
    const bl::OperationFacts facts{ir::ReductionSiteAccess{0, 1, 1}, result,
                                   {{source, nullptr, Init::Defined}, {source}},
                                   {ir::FunctionType::InCore, {}, false, true, true}};
    const auto describe = [&](const backend::Backend& target, const auto& candidate, const auto& evidence) {
      const auto extension = backend::MakeAscendLayoutImplementation(target);
      const auto assigned = Var("column", candidate->GetType());
      const auto description = extension.DescribeOperation(candidate, assigned, evidence);
      assert(description.offers.empty());
      return description.ordinary.defines_valid_result;
    };
    assert(describe(ascend, call, facts));

    for (const auto spec : {std::any{}, std::any{17}}) {
      Override target(ascend);
      {
        auto entry = target.RegisterOp(name);
        entry.f_codegen([](const auto&, auto&) { return std::string{}; });
        if (spec.has_value()) entry.set_lowering_spec(spec);
      }
      assert(target.CheckOpSupport(call).status == backend::OpSupportStatus::Supported);
      assert(!describe(target, call, facts));
    }
    auto wrong_slot = facts;
    wrong_slot.access = ir::ReductionSiteAccess{1, 1, 0};
    assert(!describe(ascend, call, wrong_slot));
    auto missing = facts;
    missing.inputs[1].tensor.reset();
    assert(!describe(ascend, call, missing));
    auto aliased = ir::MutableCopy(call);
    aliased->args_[1] = aliased->args_[0];
    assert(!describe(ascend, aliased, facts));
    auto stale = facts;
    stale.inputs[0].initialization = Init::Unproved;
    assert(!describe(ascend, call, stale));
    auto partial = facts;
    partial.inputs[0].tensor->valid[1] = 96;
    assert(!describe(ascend, call, partial));
    auto wrong_dtype = facts;
    wrong_dtype.inputs[0].tensor->dtype = DataType::INT16;
    wrong_dtype.inputs[1].tensor->dtype = DataType::INT16;
    wrong_dtype.output->dtype = DataType::INT16;
    const auto integer_type = std::make_shared<ir::TileType>(std::vector<int64_t>{16, 128},
                                                               DataType::INT16, std::nullopt, std::nullopt,
                                                               MemorySpace::Vec);
    const auto integer = registry.Create(
        name, {Var("integer_source", integer_type), Var("integer_scratch", integer_type)}, kSpan);
    assert(!describe(ascend, integer, wrong_dtype));

    bool rejected = false;
    try {
      const auto undersized = Var("small_scratch", Tile({16, 64}, {16, 64}));
      (void)registry.Create(name, {input, undersized}, kSpan);
    } catch (const pypto::ValueError&) {
      rejected = true;
    }
    assert(rejected);
  }
}

void TestReceiptReadersCompose() {
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto& ascend = backend::Backend950::Instance();
  const auto vec = ir::MemorySpace::Vec;
  const auto pair = [](int64_t a, int64_t b) {
    return std::make_shared<ir::MakeTuple>(
        std::vector<ir::ExprPtr>{ir::MakeIndexConst(a, kSpan), ir::MakeIndexConst(b, kSpan)}, kSpan);
  };
  enum class Reader { NdStore, Abs, Log, Cast, MaxLeft, MaxRight, StalePeer, ReplacedPeer, DnStore };
  const auto pointwise = [](Reader reader) { return reader != Reader::NdStore && reader != Reader::DnStore; };
  enum class Acc { Fresh, Phase, MismatchedK, Scale, Accumulate, Alias, StaleRightWithBias };
  const auto overwrite = ir::OpRegistry::GetInstance()
                             .Register("test.oc4_overwrite_right")
                             .set_op_category("TileOp")
                             .set_description("Change the Right backing without defining a new tile")
                             .functional_execution_memory_access()
                             .add_argument("right", "Right storage updated before the retained read")
                             .set_arg_effect(0, ir::ArgEffect::Write)
                             .f_deduce_type([](const auto&, const auto&) { return ir::GetUnknownType(); })
                             .GetOp();
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO, false, ir::kDefaultRuntimeKind, false);
  context.EnterContext();
  for (const auto rows : {32, 64}) {
    const auto cols = 2 * rows;
    const auto make = [&](Reader reader, Acc control = Acc::Fresh) {
      std::vector<ir::StmtPtr> body;
      const auto bind = [&](const char* name, const ir::ExprPtr& expr) {
        const auto value = Var(name, expr->GetType());
        body.push_back(std::make_shared<ir::AssignStmt>(value, expr, kSpan));
        return value;
      };
      const auto load = [&](const ir::VarPtr& gm, const ir::MakeTuplePtr& shape, ir::MemorySpace to,
                            const char* name) {
        const auto from = bind(name, registry.Create("tile.load", {gm, pair(0, 0), shape, shape},
                                                     {{"target_memory", ir::MemorySpace::Mat}}, kSpan));
        return bind(to == ir::MemorySpace::Left ? "left" : "right",
                    registry.Create("tile.move", {from}, {{"target_memory", to}}, kSpan));
      };
      const auto lhs = Var("lhs", std::make_shared<ir::TensorType>(std::vector<int64_t>{rows, 64},
                                                                   DataType::FP16, std::nullopt));
      const auto rhs = Var("rhs", std::make_shared<ir::TensorType>(std::vector<int64_t>{128, cols},
                                                                   DataType::FP16, std::nullopt));
      const auto left = load(lhs, pair(rows, 64), ir::MemorySpace::Left, "lhs_mat");
      const auto right = load(rhs, pair(64, cols), ir::MemorySpace::Right, "rhs_mat");
      const auto bias_input = Var(
          "bias_input", std::make_shared<ir::TensorType>(std::vector<int64_t>{1, cols},
                                                        DataType::FP32, std::nullopt));
      auto matmul = ir::MutableCopy(registry.Create("tile.matmul", {left, right}, {}, kSpan));
      if (control == Acc::StaleRightWithBias) {
        const auto bias_shape = pair(1, cols);
        const auto bias = bind("bias", registry.Create("tile.load", {bias_input, pair(0, 0), bias_shape, bias_shape},
                                                       {{"target_memory", ir::MemorySpace::Bias}}, kSpan));
        const auto update = std::make_shared<ir::Call>(overwrite, std::vector<ir::ExprPtr>{right},
                                                       ir::GetUnknownType(), kSpan);
        body.push_back(std::make_shared<ir::EvalStmt>(update, kSpan));
        matmul = ir::MutableCopy(registry.Create("tile.matmul_bias", {left, right, bias}, kSpan));
      }
      if (control == Acc::Phase)
        matmul->kwargs_.emplace_back("acc_phase", static_cast<int>(ir::AccPhase::kFinal));
      if (control == Acc::Scale) matmul->args_.push_back(ir::MakeIndexConst(0, kSpan));
      if (control == Acc::MismatchedK) {
        matmul->args_[1] = load(rhs, pair(128, cols), ir::MemorySpace::Right, "mismatched_mat");
      }
      auto acc = bind("acc", matmul);
      if (control == Acc::Accumulate) {
        acc = bind("updated", registry.Create("tile.matmul_acc", {acc, left, right}, {}, kSpan));
      }
      if (control == Acc::Alias) acc = bind("alias", acc);
      auto move = ir::MutableCopy(registry.Create("tile.move", {acc},
                                                  {{"target_memory", vec},
                                                   {"blayout", ir::TileLayout::row_major},
                                                   {"slayout", ir::TileLayout::none_box}},
                                                  kSpan));
      move->attrs_.emplace_back(ir::kCompilerNormalizedAccToVecLayoutAttr, true);
      const auto receipt = bind("receipt", move);
      auto data = receipt;
      const auto peer_input = Var(
          "peer_input", std::make_shared<ir::TensorType>(std::vector<int64_t>{rows, cols},
                                                        DataType::FP32, std::nullopt));
      if (reader == Reader::Abs || reader == Reader::Log) {
        data = bind("unary", registry.Create(reader == Reader::Abs ? "tile.abs" : "tile.log",
                                             {receipt}, {}, kSpan));
      } else if (reader == Reader::Cast) {
        const auto converted =
            registry.Create("tile.cast", {receipt}, {{"target_type", DataType::FP16}, {"mode", 1}}, kSpan);
        data = bind("converted", converted);
      } else if (pointwise(reader)) {
        const auto shape = pair(rows, cols);
        auto peer = bind("peer", registry.Create("tile.load", {peer_input, pair(0, 0), shape, shape},
                                                 {{"target_memory", vec}}, kSpan));
        if (reader == Reader::StalePeer) {
          const auto zero = std::make_shared<ir::ConstFloat>(0.0, DataType::FP32, kSpan);
          const auto write = registry.Create("tile.write", {peer, pair(0, 0), zero}, {}, kSpan);
          body.push_back(std::make_shared<ir::EvalStmt>(write, kSpan));
        }
        if (reader == Reader::ReplacedPeer) {
          peer = bind("replacement",
                      registry.Create("tile.create", {shape}, {{"dtype", DataType::FP32},
                                                               {"target_memory", vec}}, kSpan));
        }
        const std::vector<ir::ExprPtr> args =
            reader == Reader::MaxRight ? std::vector<ir::ExprPtr>{peer, receipt}
                                       : std::vector<ir::ExprPtr>{receipt, peer};
        data = bind("maximum", registry.Create("tile.maximum", args, {}, kSpan));
      }
      const auto window =
          reader == Reader::DnStore
              ? std::optional{ir::TensorView(std::vector<int64_t>{1, rows}, ir::TensorLayout::DN)}
              : std::nullopt;
      const auto out = Var(
          "out", std::make_shared<ir::TensorType>(std::vector<int64_t>{rows, cols},
                                                   reader == Reader::Cast ? DataType::FP16 : DataType::FP32,
                                                   std::nullopt, window));
      const auto store = registry.Create("tile.store", {data, pair(0, 0), out}, {}, kSpan);
      body.push_back(std::make_shared<ir::EvalStmt>(store, kSpan));
      const auto function = std::make_shared<ir::Function>(
          "reader", std::vector{lhs, rhs, bias_input, peer_input, out},
          std::vector{ir::ParamDirection::In, ir::ParamDirection::In, ir::ParamDirection::In,
                      ir::ParamDirection::In, ir::ParamDirection::Out},
          std::vector<ir::TypePtr>{}, std::make_shared<ir::SeqStmts>(std::move(body), kSpan), kSpan,
          ir::FunctionType::InCore);
      auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{function}, "readers", kSpan);
      return std::make_pair(program, ir::VarPtr(receipt));
    };

    std::vector<bl::Offer> reference;
    for (const auto reader : {Reader::NdStore, Reader::Abs, Reader::Log, Reader::MaxLeft, Reader::MaxRight,
                              Reader::DnStore}) {
      const auto [program, receipt] = make(reader);
      auto implementation = ascend.RequireExtension<backend::LayoutImplementation>();
      std::vector<bl::Offer> offers;
      implementation.DescribeOperation = [&, describe = implementation.DescribeOperation](
                                             const auto& call, const auto& assigned, const auto& facts) {
        auto result = describe(call, assigned, facts);
        if (assigned == receipt && !facts.ordinary_only) offers = result.offers;
        return result;
      };
      const ConfiguredGateBackend backend(implementation);
      const auto instance = al::BuildLayoutInstance(la::AnalyzeLayout(program), backend);
      assert(instance.Baseline() && offers.size() == 2);
      assert(offers[0].declared && offers[0].output.block == ir::TileLayout::row_major &&
             !offers[1].declared && offers[1].output.block == ir::TileLayout::col_major);
      if (reference.empty()) reference = offers;
      for (size_t i = 0; i < offers.size(); ++i) {
        assert(offers[i].output == reference[i].output &&
               offers[i].inputs.size() == reference[i].inputs.size());
        for (size_t port = 0; port < offers[i].inputs.size(); ++port) {
          const auto& expected = reference[i].inputs[port];
          const auto& actual = offers[i].inputs[port];
          assert(actual.native == expected.native && actual.layout == expected.layout &&
                 actual.sources == expected.sources && actual.owned_bytes == expected.owned_bytes);
        }
        const auto& actual = offers[i].recipe.actions.front().estimate;
        const auto& expected = reference[i].recipe.actions.front().estimate;
        assert(actual && expected && actual->setup_once == expected->setup_once &&
               actual->recurring_cycles == expected->recurring_cycles);
      }
      const auto& graph = instance.Analysis();
      const auto value = FindValue(graph, receipt);
      const auto& tensor = graph.tensors[value];
      assert(tensor.users.size() == 1);
      const auto release = tensor.users.front();
      const auto& move_site = graph.sites[tensor.defined_at];
      const la::UseId acc_use{tensor.defined_at, 0};
      assert(move_site.uses[acc_use.occurrence].tensor);
      la::ExternalStorageIndex external(graph);
      const auto* original = external.OrdinaryInput(implementation, value);
      assert(original && la::ProvesExternalRead(graph, value, release, original));
      assert(!la::ProvesExternalRead(graph, value, acc_use, original));
      assert(!backend::CheckA5ReceiptRead(ascend, graph, value, acc_use));
      const auto check = backend::CheckA5ReceiptRead(ascend, graph, value, release);
      assert(check == (pointwise(reader) ? backend::A5ReceiptReader::Pointwise
                                                   : backend::A5ReceiptReader::Store));
      auto early = *original;
      early.release_after = move_site.statement;
      const auto original_move = ir::As<ir::Call>(move_site.invocation);
      const auto& configure = offers[1].recipe.actions.front();
      const auto configured =
          al::BindConfiguredCall(original_move, receipt, configure, *move_site.access, original_move->args_);
      assert(configured && !external.CheckChangedResult(implementation, early, configured));

      if (reader == Reader::DnStore) {
        const auto ordinary = ir::ResolveFunctionBackendLayouts(program->GetFunction("reader"), ascend);
        const auto rebuilt = la::AnalyzeLayoutFunction(ordinary);
        la::ExternalStorageIndex rebound(rebuilt);
        const auto domain = rebound.Domain(ordinary.get());
        const auto rebound_value = FindValue(rebuilt, receipt);
        assert(domain && rebuilt.tensors[rebound_value].users.size() == 1);
        const auto new_read = rebuilt.tensors[rebound_value].users.front();
        const auto reader_statement = rebuilt.sites[new_read.site].statement;
        assert(backend::CheckA5ReceiptRead(ascend, rebuilt, rebound_value, new_read) ==
               backend::A5ReceiptReader::Transpose);
        assert(rebound.CheckReboundRead(implementation, *domain, *original, receipt, reader_statement));
        const auto stale_store = rebuilt.sites[StoreReaders(rebuilt, ordinary).front().site].statement;
        assert(!rebound.CheckReboundRead(implementation, *domain, *original, receipt, stale_store));
        assert(!rebound.CheckReboundRead(implementation, *domain, *original, receipt, move_site.statement));
      }

      if (pointwise(reader)) {
        const auto modeled = std::find_if(instance.Sites().begin(), instance.Sites().end(),
                                          [&](const auto& binding) { return binding.site == release.site; });
        assert(modeled != instance.Sites().end());
        const size_t slot = reader == Reader::MaxRight ? 1 : 0;
        assert(modeled->ports.at(slot) == release);
        const auto index = static_cast<size_t>(modeled - instance.Sites().begin());
        const auto& choices = instance.Numeric().operations[index].choices;
        assert(choices.size() == 1);
        const auto& demands = choices.front().inputs;
        assert(demands.size() == (reader == Reader::MaxLeft || reader == Reader::MaxRight ? 2 : 1));
        assert(demands[slot].value == value);
        for (const auto& demand : demands) assert(demand.layout == 0 && demand.native);
      }
      const auto winner = al::SolveLayout(instance, backend);
      assert(winner.Feasible());
      const auto selected = instance.Resolve(winner.choices);
      assert(selected.copies.empty());
      const auto producer = std::find_if(instance.Sites().begin(), instance.Sites().end(),
                                         [&](const auto& site) { return site.site == tensor.defined_at; });
      assert(producer != instance.Sites().end());
      const auto producer_index = static_cast<size_t>(producer - instance.Sites().begin());
      assert((winner.choices[producer_index] == (*instance.Baseline())[producer_index]) ==
             (reader != Reader::DnStore));
      auto alternative = *instance.Baseline();
      alternative[producer_index] = 1 - alternative[producer_index];
      const auto routed = instance.Resolve(alternative);
      assert((routed.error == al::SolveError::None) == (reader == Reader::DnStore));
      if (!pointwise(reader)) {
        const auto fixed = std::find_if(instance.Boundaries().begin(), instance.Boundaries().end(),
                                        [&](const auto& boundary) { return boundary.use == release; });
        assert(fixed != instance.Boundaries().end() && fixed->demand.value == value);
        assert(fixed->demand.native == (reader == Reader::NdStore));
      }
    }

    const auto [cast_program, cast_receipt] = make(Reader::Cast);
    const auto cast_graph = la::AnalyzeLayout(cast_program);
    const auto cast_value = FindValue(cast_graph, cast_receipt);
    const auto& cast_uses = cast_graph.tensors[cast_value].users;
    assert(cast_uses.size() == 1);
    // A multirow FP32 narrowing cast reads a pair of registers per issue.
    assert(backend::CheckA5ReceiptRead(ascend, cast_graph, cast_value, cast_uses.front()).has_value() ==
           (cols == 128));

    for (const auto reader : {Reader::StalePeer, Reader::ReplacedPeer}) {
      const auto [program, receipt] = make(reader);
      const auto graph = la::AnalyzeLayout(program);
      const auto value = FindValue(graph, receipt);
      const auto& users = graph.tensors[value].users;
      assert(users.size() == 1 && !backend::CheckA5ReceiptRead(ascend, graph, value, users.front()));
      la::ExternalStorageIndex external(graph);
      assert(!external.OrdinaryInput(ascend.RequireExtension<backend::LayoutImplementation>(), value));
    }

    for (const auto invalid : {Acc::Phase, Acc::MismatchedK, Acc::Scale, Acc::Accumulate, Acc::Alias,
                               Acc::StaleRightWithBias}) {
      const auto [program, receipt] = make(Reader::DnStore, invalid);
      const auto graph = la::AnalyzeLayout(program);
      if (invalid == Acc::StaleRightWithBias) {
        const auto site = std::find_if(graph.sites.begin(), graph.sites.end(), [](const auto& item) {
          return ir::IsOp(ir::As<ir::Call>(item.invocation), "tile.matmul_bias");
        });
        assert(site != graph.sites.end() && site->access);
        const auto& roles = std::get<ir::ContractionSiteAccess>(*site->access);
        assert(roles.right == 1 && roles.bias == 2);
        assert(!site->uses[1].initialized && site->uses[2].initialized);
      }
      const auto& implementation = ascend.RequireExtension<backend::LayoutImplementation>();
      la::ExternalStorageIndex external(graph);
      assert(!external.OrdinaryInput(implementation, FindValue(graph, receipt)));
    }
  }
  context.ExitContext();
}

void TestNativeDnStoreWithoutTranspose() {
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto& backend = backend::Backend950::Instance();
  const auto& target = backend.RequireExtension<backend::LayoutImplementation>();
  const auto vec = ir::MemorySpace::Vec;
  const auto dims = [](int64_t rows, int64_t cols) {
    return std::make_shared<ir::MakeTuple>(
        std::vector<ir::ExprPtr>{ir::MakeIndexConst(rows, kSpan), ir::MakeIndexConst(cols, kSpan)}, kSpan);
  };
  for (const int64_t cols : {48, 47}) {
    const auto input = Var("input", std::make_shared<ir::TensorType>(std::vector<int64_t>{cols, 32},
                                                                     DataType::FP32, std::nullopt));
    const auto dn = ir::TensorView(std::vector<int64_t>{1, 32}, ir::TensorLayout::DN);
    const auto out = Var("out", std::make_shared<ir::TensorType>(std::vector<int64_t>{32, cols},
                                                                 DataType::FP32, std::nullopt, dn));
    const auto load = registry.Create("tile.load", {input, dims(0, 0), dims(cols, 32), dims(cols, 32)},
                                      {{"target_memory", vec}}, kSpan);
    const auto row = Var("row", load->GetType());
    const auto view = registry.Create("tile.transpose_view", {row}, {}, kSpan);
    const auto column = Var("column", view->GetType());
    const auto store = registry.Create("tile.store", {column, dims(0, 0), out}, {}, kSpan);
    const auto body = std::make_shared<ir::SeqStmts>(
        std::vector<ir::StmtPtr>{std::make_shared<ir::AssignStmt>(row, load, kSpan),
                                 std::make_shared<ir::AssignStmt>(column, view, kSpan),
                                 std::make_shared<ir::EvalStmt>(store, kSpan)},
        kSpan);
    const auto function = std::make_shared<ir::Function>(
        "native_dn", std::vector{input, out}, std::vector{ir::ParamDirection::In, ir::ParamDirection::Out},
        std::vector<ir::TypePtr>{}, body, kSpan, ir::FunctionType::InCore);
    const auto graph = la::AnalyzeLayoutFunction(function);
    const auto readers = StoreReaders(graph, function);
    assert(readers.size() == 1);
    const auto reader = readers.front();
    const la::LayoutOperationEvidence evidence(graph);
    const auto fixed = la::CollectFixedInputs(graph, target, evidence);
    assert(fixed[reader.site] && fixed[reader.site]->use == reader && !fixed[reader.site]->ordinary_repair);
    assert(la::HasLayout(column->GetType(), fixed[reader.site]->port.layout));

    // This native DN shape passed device emission, independently of TTRANS.
    // The same logical shape in row-major layout would require unsupported
    // TTRANS scatter geometry before this store.
    const auto value = *graph.sites[reader.site].uses[reader.occurrence].tensor;
    auto facts = *evidence.Tensor(value);
    auto from = facts.declared;
    from.block = ir::TileLayout::row_major;
    const auto to = facts.declared;
    facts.declared = from;
    facts.fresh = true;
    const auto create = registry.Create("tile.create", {dims(32, cols)},
                                        {{"target_memory", vec}, {"dtype", DataType::FP32}}, kSpan);
    const auto source = Var("same_shape_nd", create->GetType());
    const bl::PlacementFacts placement{source, evidence.Context(graph.sites[reader.site].region),
                                       bl::ResultStorage{static_cast<uint64_t>(32 * cols * 4)}};
    assert(!target.DescribeConversion(facts, from, to, placement));
    assert(ir::ResolveFunctionBackendLayouts(function, backend) == function);
  }
}

void TestStoreRepairRecovery() {
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto& ascend = backend::Backend950::Instance();
  const auto vec = ir::MemorySpace::Vec;
  const auto dims = [](int64_t rows, int64_t cols) {
    return std::make_shared<ir::MakeTuple>(
        std::vector<ir::ExprPtr>{ir::MakeIndexConst(rows, kSpan), ir::MakeIndexConst(cols, kSpan)}, kSpan);
  };
  const auto make = [&](const std::string& name) {
    const auto input = Var("input", std::make_shared<ir::TensorType>(std::vector<int64_t>{128, 16},
                                                                     DataType::FP16, std::nullopt));
    const auto view = ir::TensorView(std::vector<int64_t>{1, 32}, ir::TensorLayout::DN);
    const auto output = Var("output", std::make_shared<ir::TensorType>(std::vector<int64_t>{32, 144},
                                                                       DataType::FP16, std::nullopt, view));
    const auto shape = dims(128, 16);
    std::vector<ir::StmtPtr> body;
    const auto bind = [&](const char* local, const ir::CallPtr& call) {
      const auto result = Var(local, call->GetType());
      body.push_back(std::make_shared<ir::AssignStmt>(result, call, kSpan));
      return result;
    };
    const auto input_tile = bind("loaded", registry.Create("tile.load", {input, dims(0, 0), shape, shape},
                                                           {{"target_memory", vec}}, kSpan));
    const auto scratch = bind(
        "scratch",
        registry.Create("tile.create", {shape}, {{"target_memory", vec}, {"dtype", DataType::FP16}}, kSpan));
    auto transpose = ir::MutableCopy(registry.Create(
        "tile.transpose", {input_tile, ir::MakeIndexConst(0, kSpan), ir::MakeIndexConst(1, kSpan), scratch},
        {}, kSpan));
    transpose->attrs_.emplace_back(ir::kCompilerTransposeTemporaryAttr, true);
    const auto result = bind("result", transpose);
    const auto stored =
        bind("saved", registry.Create("tile.store", {result, dims(16, 8), output}, {}, kSpan));
    const auto second = registry.Create("tile.store", {result, dims(0, 0), stored}, {}, kSpan);
    body.push_back(std::make_shared<ir::EvalStmt>(second, kSpan));
    body.push_back(std::make_shared<ir::ReturnStmt>(std::vector<ir::ExprPtr>{stored}, kSpan));
    return std::make_shared<ir::Function>(
        name, std::vector{input, output}, std::vector{ir::ParamDirection::In, ir::ParamDirection::Out},
        std::vector{output->GetType()}, std::make_shared<ir::SeqStmts>(std::move(body), kSpan), kSpan,
        ir::FunctionType::InCore);
  };
  const auto first = make("first");
  const auto independent = make("independent");
  const auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{first, independent},
                                                     "store_recovery", kSpan);
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO, false, ir::kDefaultRuntimeKind, false);
  backend::BackendConfig::ResetForTesting();
  context.EnterContext();
  const auto check_repair = [&](const ir::ProgramPtr& candidate) {
    assert(candidate->GetFunction(first->name_) == first);
    assert(candidate->GetFunction(independent->name_) != independent);
    CheckRewrittenStoreReaders(program, candidate, independent->name_, ascend);
    backend::BackendConfig::SetBackendType(backend::BackendType::Ascend950);
    const auto ordinary = ir::pass::ResolveBackendOpLayouts()(candidate);
    backend::BackendConfig::ResetForTesting();
    const auto graph = al::AnalyzeLayout(ordinary);
    const auto count = [&](const std::string& function, const char* op) {
      return std::count_if(graph.sites.begin(), graph.sites.end(), [&](const auto& site) {
        return graph.regions[site.region].function->name_ == function &&
               ir::IsOp(ir::As<ir::Call>(site.invocation), op);
      });
    };
    assert(count(first->name_, "tile.store") == 2 && count(independent->name_, "tile.store") == 2);
    assert(count(first->name_, "tile.transpose") == 2 && count(first->name_, "tile.transpose_view") == 1);
    assert(count(independent->name_, "tile.transpose") == 0 &&
           count(independent->name_, "tile.transpose_view") == 1);
  };

  // Work on the first function's mandatory repair loses its estimate.
  // The independent transpose must retain the same choice as in isolation.
  const auto before = la::AnalyzeLayout(program);
  const auto first_reader = StoreReaders(before, first).front();
  const auto source = before.sites[first_reader.site].uses[first_reader.occurrence].operand;
  auto rates = backend::A5LayoutPricing{};
  rates.vector.index_generation.reset();
  auto unpriced = ascend.RequireExtension<backend::LayoutImplementation>();
  const auto no_rate = backend::MakeAscendLayoutImplementation(ascend, rates);
  unpriced.DescribeConversion = [&, priced = unpriced.DescribeConversion](const auto& facts, const auto& from,
                                                                          const auto& to,
                                                                          const auto& placement) {
    const auto& describe = placement.source == source ? no_rate.DescribeConversion : priced;
    return describe(facts, from, to, placement);
  };
  const ConfiguredGateBackend no_estimate(unpriced);
  const auto retained = al::BuildLayoutInstance(la::AnalyzeLayout(program), no_estimate);
  assert(retained.Baseline() && retained.OrdinaryPlan().error == al::SolveError::None);
  assert(retained.RetainedCopies().size() == 1);
  const auto& mandatory = retained.RetainedCopies().front();
  assert(mandatory.readers == StoreReaders(retained.Analysis(), first));
  assert(std::any_of(retained.Diagnostics().begin(), retained.Diagnostics().end(), [&](const auto& failure) {
    return failure.issue == al::BuildIssue::Price && failure.site == mandatory.placement.after;
  }));
  const auto& physical_copies = retained.OrdinaryPlan().copies;
  const auto required = std::find_if(physical_copies.begin(), physical_copies.end(),
                                     [&](const auto& copy) { return retained.IsRetainedCopy(copy.binding); });
  assert(required != physical_copies.end() && required->users.size() == 2);
  const auto& plan = retained.OrdinaryPlan();
  const auto pack = std::find_if(plan.events.begin(), plan.events.end(),
                                 [&](const auto& event) { return event.write == required->backing; });
  assert(pack != plan.events.end() && !pack->cycles && pack->work == bl::WorkKind::Repack);
  const auto last_store = std::find_if(plan.reads.begin(), plan.reads.end(),
                                       [&](const auto& read) { return read.use == required->users.back(); });
  assert(last_store != plan.reads.end() && last_store->backing == required->backing);
  assert(plan.storage[required->backing].last == plan.events[last_store->event].time);
  const auto priced = al::BuildLayoutInstance(la::AnalyzeLayout(program), ascend);
  const auto peak = [&](const al::LayoutInstance& candidate, const backend::Backend& target) {
    const auto limits = al::LayoutMemoryLimits(candidate, target);
    const auto memory = candidate.OrdinaryPlan().MemoryRegions(limits);
    assert(!memory.empty() && limits.front().region == 0 && limits.front().space == vec);
    return al::CheckCapacity(memory.front()).peak;
  };
  assert(peak(retained, no_estimate) == peak(priced, ascend));

  const auto constraints = al::BuildLayoutMemoryConstraints(retained, no_estimate);
  const auto numeric =
      al::Solve(constraints.Numeric(retained), al::Algorithm::Auto, {}, *retained.Baseline());
  assert(numeric.Feasible() && numeric.choices != *retained.Baseline());
  const auto optimized = al::SolveLayout(retained, no_estimate);
  assert(optimized.Feasible() && optimized.choices == numeric.choices);
  const auto physical = retained.Resolve(optimized.choices);
  assert(al::CheckLayoutAssignment(retained, physical, constraints));
  assert(al::MaterializeLayout(retained, physical, no_estimate));

  const auto ordinary_unpriced = ir::ResolveFunctionBackendLayouts(first, no_estimate);
  const auto ordinary_priced = ir::ResolveFunctionBackendLayouts(first, ascend);
  assert(ordinary_unpriced != first &&
         ir::structural_equal(ordinary_unpriced, ordinary_priced, /*enable_auto_mapping=*/true));
  const auto winner = ir::pass::AutoLayout(&no_estimate)(program);
  check_repair(winner);
  const auto alone = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{independent}, "alone", kSpan);
  const auto isolated = ir::pass::AutoLayout(&ascend)(alone);
  assert(ir::structural_equal(winner->GetFunction(independent->name_),
                              isolated->GetFunction(independent->name_)));

  auto zero_rate = ascend.RequireExtension<backend::LayoutImplementation>();
  zero_rate.DescribeConversion = [&, describe = zero_rate.DescribeConversion](
                                     const auto& facts, const auto& from, const auto& to,
                                     const auto& placement) {
    auto recipe = describe(facts, from, to, placement);
    if (recipe && placement.source == source) recipe->actions.front().estimate = bl::Estimate{0, 0};
    return recipe;
  };
  const ConfiguredGateBackend zero(zero_rate);
  const auto measured_zero = al::BuildLayoutInstance(la::AnalyzeLayout(program), zero);
  assert(measured_zero.Baseline() && measured_zero.RetainedCopies().empty());
  assert(std::any_of(measured_zero.Copies().begin(), measured_zero.Copies().end(), [&](const auto& copy) {
    return copy.placement.after == mandatory.placement.after &&
           copy.recipe.weighted_cycles == std::vector{0.0};
  }));

  auto unavailable_conversion = ascend.RequireExtension<backend::LayoutImplementation>();
  unavailable_conversion.DescribeConversion = [&, describe = unavailable_conversion.DescribeConversion](
                                                  const auto& facts, const auto& from, const auto& to,
                                                  const auto& placement) {
    return placement.source == source ? std::nullopt : describe(facts, from, to, placement);
  };
  const ConfiguredGateBackend unavailable(unavailable_conversion);
  const auto unavailable_plan = al::BuildLayoutInstance(la::AnalyzeLayout(program), unavailable);
  assert(unavailable_plan.Baseline() && unavailable_plan.RetainedCopies().empty());
  assert(std::none_of(unavailable_plan.Copies().begin(), unavailable_plan.Copies().end(),
                      [&](const auto& copy) { return copy.placement.after == mandatory.placement.after; }));
  assert(ir::ResolveFunctionBackendLayouts(first, unavailable) == first);
  const auto unavailable_selection = ir::pass::AutoLayout(&unavailable)(program);
  assert(unavailable_selection->GetFunction(first->name_) == first &&
         unavailable_selection->GetFunction(independent->name_) != independent);

  auto rejecting = ascend.RequireExtension<backend::LayoutImplementation>();
  size_t late_rejections = 0;
  rejecting.DescribeFixedInput = [&, describe = rejecting.DescribeFixedInput](const auto& call,
                                                                              const auto& facts) {
    const auto port = describe(call, facts);
    if (port && call->args_[2] == first->params_[1] &&
        la::HasLayout(call->args_[0]->GetType(), port->layout)) {
      ++late_rejections;
      return std::optional<bl::InputPort>{};
    }
    return port;
  };
  const ConfiguredGateBackend target(rejecting);
  check_repair(ir::pass::AutoLayout(&target)(program));
  assert(late_rejections == 1);

  size_t preflights = 0;
  const auto retry = ir::pass::AutoLayoutWithPreflight(
      &ascend, [&](const ir::ProgramPtr& candidate) -> std::optional<ir::pass::LayoutPreflightFailure> {
        ++preflights;
        if (preflights == 1) {
          assert(candidate->GetFunction(first->name_) != first);
          assert(candidate->GetFunction(independent->name_) != independent);
          return ir::pass::LayoutPreflightFailure{{vec, first->name_}, candidate};
        }
        check_repair(candidate);
        return std::nullopt;
      });
  check_repair(retry(program));
  assert(preflights == 2);

  for (const bool confined : {false, true}) {
    auto reservation = ascend.RequireExtension<backend::LayoutImplementation>();
    reservation.DescribeExternalStorage = [&, describe = reservation.DescribeExternalStorage](
                                              const auto& domain, const auto& sites, auto space) {
      if (&domain == first.get() && space == vec) {
        return bl::ExternalStorageReservation{std::nullopt, {}, confined};
      }
      return describe(domain, sites, space);
    };
    const ConfiguredGateBackend unknown(reservation);
    const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(program), unknown);
    assert(instance.Baseline());
    const auto& backings = instance.OrdinaryPlan().storage;
    assert(
        std::none_of(backings.begin(), backings.end(), [](const auto& storage) { return storage.borrowed; }));
    const auto constraints = al::BuildLayoutMemoryConstraints(instance, unknown);
    const auto rewritten = ir::pass::AutoLayout(&unknown)(program);
    if (confined) {
      assert(!constraints.pinned_sites.empty());
      check_repair(rewritten);
    } else {
      assert(constraints.pinned_sites.empty());
      assert(std::any_of(constraints.limits.begin(), constraints.limits.end(),
                         [](const auto& limit) { return !limit.fixed_reservation; }));
      assert(rewritten == program);
    }
  }
  context.ExitContext();
  backend::BackendConfig::ResetForTesting();
}

void TestExternalDescriptorReservation() {
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto vec = ir::MemorySpace::Vec;
  const auto row = ir::TileLayout::row_major;
  const auto col = ir::TileLayout::col_major;
  const auto none = ir::TileLayout::none_box;
  constexpr uint64_t bytes = 16 * 128 * 2;
  constexpr uint64_t reserve = 4 * bytes;
  const bl::Representation flat{vec, row, none, 512};
  const bl::Representation dn{vec, col, none, 512};
  const auto dims = [](int64_t rows, int64_t cols) {
    return std::make_shared<ir::MakeTuple>(
        std::vector<ir::ExprPtr>{ir::MakeIndexConst(rows, kSpan), ir::MakeIndexConst(cols, kSpan)}, kSpan);
  };
  const auto move = [&](const ir::ExprPtr& source, std::optional<ir::TileLayout> block = std::nullopt) {
    if (!block) return registry.Create("tile.move", {source}, {{"target_memory", vec}}, kSpan);
    return registry.Create("tile.move", {source},
                           {{"target_memory", vec}, {"blayout", *block}, {"slayout", none}}, kSpan);
  };
  struct Fixture {
    ir::FunctionPtr function;
    ir::VarPtr changed;
    ir::VarPtr fixed;
    ir::StmtPtr release;
    ir::StmtPtr first_reader;
    ir::StmtPtr fixed_site;
  };
  const auto make = [&](const std::string& name) {
    const auto gm = Var(
        "gm", std::make_shared<ir::TensorType>(std::vector<int64_t>{32, 128}, DataType::FP16, std::nullopt));
    std::vector<ir::StmtPtr> body;
    const auto assign = [&](const char* var, const ir::CallPtr& call) {
      auto statement = std::make_shared<ir::AssignStmt>(Var(var, call->GetType()), call, kSpan);
      body.push_back(statement);
      return statement;
    };
    const auto load = [&](int64_t rows) {
      const auto shape = dims(rows, 128);
      return assign(rows == 16 ? "small_input" : "large_input",
                    registry.Create("tile.load", {gm, dims(0, 0), shape, shape}, {{"target_memory", vec}},
                                    kSpan))
          ->var_;
    };
    const auto changed = assign("external_small", move(load(16)))->var_;
    const auto first = assign("first_reader", move(changed, row));
    const auto release = assign("last_reader", move(changed, row));
    const auto fixed = assign("external_large", move(load(32)));
    body.push_back(std::make_shared<ir::ReturnStmt>(std::vector<ir::ExprPtr>{}, kSpan));
    const auto function = std::make_shared<ir::Function>(
        name, std::vector{gm}, std::vector{ir::ParamDirection::In}, std::vector<ir::TypePtr>{},
        std::make_shared<ir::SeqStmts>(std::move(body), kSpan), kSpan, ir::FunctionType::InCore);
    return Fixture{function, changed, fixed->var_, release, first, fixed};
  };
  const auto left = make("left");
  const auto right = make("right");
  const auto program =
      std::make_shared<ir::Program>(std::vector{left.function, right.function}, "external", kSpan);
  class Target final : public backend::Backend {
   public:
    Target(const backend::SoC& soc, const backend::LayoutImplementation& implementation) : Backend(soc) {
      RegisterExtension(&implementation);
    }
    std::string GetTypeName() const override { return "test-external-storage"; }
    std::string GetArchFamily() const override { return "test"; }
  };
  const backend::SoC soc(
      backend::Die(backend::Cluster(
                       backend::Core(ir::CoreType::VECTOR, {backend::Mem(vec, reserve + 2 * bytes, 1)}), 1),
                   1),
      1);
  enum class Control {
    Both,
    WrongBacking,
    WrongScope,
    LateRelease,
    SlotOverflow,
    Readable,
    UncoveredReader,
    UnknownReservation,
    UnknownScope,
    UnknownConfinement,
    ReboundProtocol,
    ReboundReservation,
    DroppedFixedPeer,
    RetainedDroppedPeer
  };
  for (const auto control :
       {Control::Both, Control::WrongBacking, Control::WrongScope, Control::LateRelease,
        Control::SlotOverflow, Control::Readable, Control::UncoveredReader, Control::UnknownReservation,
        Control::UnknownScope, Control::UnknownConfinement, Control::ReboundProtocol,
        Control::ReboundReservation, Control::DroppedFixedPeer, Control::RetainedDroppedPeer}) {
    backend::LayoutImplementation provider;
    provider.DescribeOperation = [&](const auto& call, const auto& result, const bl::OperationFacts& facts) {
      if (!facts.output) return bl::OperationDescription{};
      const auto footprint = AllocationBytes(*facts.output, facts.output->declared);
      bl::OperationDescription description{{{footprint}, bl::kNoExtraWorkspace, true}, {}};
      const Fixture* owner = result == left.changed || result == left.fixed     ? &left
                             : result == right.changed || result == right.fixed ? &right
                                                                                : nullptr;
      if (owner) description.ordinary.output = {std::nullopt, true};
      if (facts.ordinary_only || !facts.access || !ir::IsOp(call, "tile.move")) return description;
      assert(facts.inputs.size() == 1 && facts.inputs[0].tensor);
      const std::vector<bl::InputPort> ports{{flat, true, {}}};
      const bl::Work ordinary{
          bl::WorkKind::Transfer, {}, {}, bl::Lowering::KeepOriginal, bl::Estimate{0, 20}};
      auto baseline = MakeRecipe(ordinary, footprint);
      if (owner) {
        baseline.output = description.ordinary.output;
        baseline.preserved_external_result = result;
      }
      description.offers.push_back({ports, flat, baseline, true, {}});
      if (!owner) {
        // A shared owned copy can feed both readers of the lease.
        description.offers.push_back({{{flat, false, std::vector{flat, dn}}}, flat, baseline, false, {}});
      } else if (result == left.changed && control == Control::RetainedDroppedPeer) {
        auto retained = baseline;
        auto marked = ir::MutableCopy(call);
        marked->attrs_.emplace_back("test_retain_lease", true);
        retained.actions.back().call_template = marked;
        retained.actions.back().estimate = bl::Estimate{0, 1};
        description.offers.push_back({ports, flat, std::move(retained), false, {}});
      } else if (result == owner->changed) {
        bl::Work configured{bl::WorkKind::Transfer, {}, {}, bl::Lowering::Configured, bl::Estimate{0, 1}};
        configured.configured_result = ir::As<ir::TileType>(move(call->args_.front(), col)->GetType());
        configured.layout_kwargs = {{"blayout", col}, {"slayout", none}};
        auto recipe = MakeRecipe(configured, footprint);
        recipe.output = baseline.output;
        auto proof = bl::ExternalResultProof{result, owner->function, vec,          reserve,
                                             bytes,  bytes,           "test-lease", owner->release};
        if (owner == &left) {
          if (control == Control::WrongBacking) proof.backing = Var(result->name_hint_, result->GetType());
          if (control == Control::WrongScope) proof.domain = right.function;
          if (control == Control::LateRelease) proof.release_after = left.fixed_site;
          if (control == Control::SlotOverflow) proof.covered_bytes = reserve + 1;
          if (control == Control::Readable) --proof.readable_bytes;
          if (control == Control::UncoveredReader) proof.release_after = left.first_reader;
        }
        recipe.changed_external_result = std::move(proof);
        description.offers.push_back({ports, dn, std::move(recipe), false, {}});
      }
      return description;
    };
    provider.DescribeConversion = [&](const auto&, const auto& from, const auto& to,
                                      const bl::PlacementFacts& facts) -> std::optional<bl::Recipe> {
      if (!(from == dn && to == flat)) return std::nullopt;
      assert(facts.source_storage && facts.source_storage->borrowed);
      bl::Work copy{bl::WorkKind::Repack, {}, {}, bl::Lowering::Explicit, bl::Estimate{0, 2}};
      copy.call_template = move(facts.source, row);
      return MakeRecipe(std::move(copy), bytes);
    };
    provider.DescribeExternalStorage = [&](const auto& function, const auto& sites, auto space) {
      assert(space == vec);
      uint64_t extent = 0;
      bool rebound = false;
      std::vector<const ir::Var*> coverage;
      for (const auto& site : sites) {
        const auto assign = ir::As<ir::AssignStmt>(site.statement);
        if (!assign || assign->var_->name_hint_.rfind("external_", 0) != 0) continue;
        coverage.push_back(assign->var_.get());
        const auto type = ir::As<ir::TileType>(assign->var_->GetType());
        extent = std::max(extent, *ir::utils::StaticPhysicalAllocationBytes(type, space));
        const auto call = ir::As<ir::Call>(assign->value_);
        rebound |= la::HasLayout(type, dn) || (call && call->HasAttr("test_retain_lease"));
      }
      // A fixed, larger neighbour determines the size of both reserved slots.
      assert(coverage.size() == 2 && 2 * extent == reserve);
      const bool lhs = function.name_ == "left";
      if (lhs && control == Control::UnknownReservation) {
        return bl::ExternalStorageReservation{std::nullopt, {}, true};
      }
      if (lhs && control == Control::UnknownScope) {
        return bl::ExternalStorageReservation{reserve, {}, true};
      }
      if (lhs && rebound &&
          (control == Control::DroppedFixedPeer || control == Control::RetainedDroppedPeer)) {
        coverage.pop_back();
      }
      const auto total = lhs && rebound && control == Control::ReboundReservation ? reserve + 1 : reserve;
      return bl::ExternalStorageReservation{total, std::move(coverage),
                                            !(lhs && control == Control::UnknownConfinement)};
    };
    provider.ValidateRetainedConfiguration = [](const auto&, const auto& call, const auto&, const auto&) {
      return call->HasAttr("test_retain_lease");
    };
    provider.ValidateExternalResult = [&](const auto&, const auto& call,
                                          const bl::ExternalResultProof& proof) {
      const auto release = ir::As<ir::AssignStmt>(proof.release_after);
      return proof.protocol == "test-lease" && release && release->var_->name_hint_ == "last_reader" &&
             la::HasLayout(call->GetType(), dn) &&
             (control != Control::ReboundProtocol || proof.domain->name_ != "left" ||
              proof.backing == left.changed);
    };
    const Target backend(soc, provider);
    const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(program), backend);
    assert(instance.Baseline());
    const auto chosen = al::SolveLayout(instance, backend);
    if (control == Control::UnknownConfinement) {
      assert(!chosen.Feasible());
      assert(ir::pass::AutoLayout(&backend)(program) == program);
      continue;
    }
    assert(chosen.Feasible());
    const auto selected = instance.Resolve(chosen.choices);
    assert(selected.error == al::SolveError::None);
    if (control == Control::Both || control == Control::ReboundProtocol ||
        control == Control::ReboundReservation || control == Control::DroppedFixedPeer) {
      assert(selected.copies.size() == 2);
    }
    if (control == Control::RetainedDroppedPeer) {
      const auto changed = FindValue(instance.Analysis(), left.changed);
      const auto& operations = instance.Numeric().operations;
      const auto op = std::find_if(operations.begin(), operations.end(),
                                   [&](const auto& operation) { return operation.output == changed; });
      assert(op != operations.end());
      const auto index = std::distance(operations.begin(), op);
      assert(chosen.choices[index] != (*instance.Baseline())[index]);
      assert(selected.copies.size() == 1);
    }
    if (control == Control::Both) {
      const auto limits = al::LayoutMemoryLimits(instance, backend);
      assert(limits.size() == 2);
      for (auto limit : limits) {
        assert(limit.fixed_reservation == reserve && limit.covered_external_backings.size() == 2);
        const auto exact = al::CheckCapacity(selected.MemoryRegions({limit}).front());
        assert(exact.error == al::SolveError::None && exact.peak == limit.bytes);
        --limit.bytes;
        assert(al::CheckCapacity(selected.MemoryRegions({limit}).front()).error != al::SolveError::None);
      }
      for (const auto& copy : selected.copies) {
        assert(copy.users.size() == 2 && selected.storage[copy.backing].bytes == bytes);
      }
    }
    const auto rewritten = ir::pass::AutoLayout(&backend)(program);
    assert((rewritten->GetFunction("left") == left.function) == (control != Control::Both));
    assert(rewritten->GetFunction("right") != right.function);
  }
}

void TestOwnedMoveConfiguration() {
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto vec = ir::MemorySpace::Vec;
  const auto col = ir::TileLayout::col_major;
  const auto flat = ir::TileLayout::none_box;
  std::vector<ir::FunctionPtr> functions;
  std::vector<ir::VarPtr> receipts;
  for (const auto* name : {"alpha", "beta"}) {
    const auto fixture = MakeLoadedFixture(LoadCase::Ordinary, 128);
    auto fn = ir::MutableCopy(fixture.program->GetFunction("loaded_fanout"));
    auto body = ir::As<ir::SeqStmts>(fn->body_)->stmts_;
    body.resize(1);
    const auto mul = registry.Create("tile.mul", {fixture.matrix, fixture.matrix}, kSpan);
    const auto product = Var("product", mul->GetType());
    body.push_back(std::make_shared<ir::AssignStmt>(product, mul, kSpan));
    auto move = ir::MutableCopy(registry.Create("tile.move", {product}, {{"target_memory", vec}}, kSpan));
    move->attrs_.emplace_back("test_move_tag", std::string(name));
    const auto receipt = Var("receipt", move->GetType());
    body.push_back(std::make_shared<ir::AssignStmt>(receipt, move, kSpan));
    body.push_back(std::make_shared<ir::ReturnStmt>(std::vector<ir::ExprPtr>{}, kSpan));
    fn->name_ = name;
    fn->return_types_.clear();
    fn->body_ = std::make_shared<ir::SeqStmts>(std::move(body), kSpan);
    functions.push_back(fn);
    receipts.push_back(receipt);
  }
  const auto program = std::make_shared<ir::Program>(functions, "owned_moves", kSpan);
  enum class Control { Both, Stale, BorrowedBaseline, LocalReject, BatchReject };
  for (const auto control : {Control::Both, Control::Stale, Control::BorrowedBaseline, Control::LocalReject,
                             Control::BatchReject}) {
    auto graph = al::AnalyzeLayout(program);
    const auto alpha = graph.tensors[FindValue(graph, receipts[0])].defined_at;
    if (control == Control::Stale) {
      auto& source = graph.sites[alpha].uses.front();
      assert(source.kind == al::UseKind::Argument && source.slot == 0);
      source.observed.data = alpha;
    }
    size_t batch_checks = 0;
    size_t alpha_move_checks = 0;
    const auto can_lower = [&](const ir::CallPtr& call, const bl::ExecutionContext&) {
      if (ir::IsOp(call, "tile.mul")) {
        const auto view =
            ir::tile_view_semantics::GetEffectiveTileView(*ir::As<ir::TileType>(call->GetType()));
        return view.slayout == ir::TileLayout::row_major && call->args_[0] == call->args_[1];
      }
      if (!ir::IsOp(call, "tile.move") || call->GetKwarg<ir::TileLayout>("blayout") != col ||
          call->GetKwarg<ir::TileLayout>("slayout") != flat ||
          call->GetKwarg<ir::MemorySpace>("target_memory") != vec) {
        return false;
      }
      const auto typed = registry.Create("tile.move", call->args_, call->kwargs_, kSpan);
      const auto input = ir::As<ir::TileType>(call->args_[0]->GetType());
      const auto tag = call->GetAttr<std::string>("test_move_tag");
      return (tag == "alpha" || tag == "beta") && ir::structural_equal(typed->GetType(), call->GetType()) &&
             ir::tile_view_semantics::GetEffectiveTileView(*input).slayout == ir::TileLayout::row_major;
    };
    const backend::LayoutImplementation provider{
        [&](const auto& call, const auto& result, const bl::OperationFacts& facts) {
          if (!facts.output) return bl::OperationDescription{};
          const auto output = facts.output->declared;
          const auto bytes = AllocationBytes(*facts.output, output);
          bl::OperationDescription description{{{bytes}, bl::kNoExtraWorkspace, true}, {}};
          if (facts.ordinary_only || !facts.access || !ir::ReadsDataArgument(*facts.access, 0))
            return description;
          const bool move = ir::IsOp(call, "tile.move");
          const auto work = move ? bl::WorkKind::Transfer : bl::WorkKind::Pointwise;
          const std::vector<bl::InputPort> ports(facts.inputs.size(), {output, true, {}});
          auto ordinary = MakeRecipe({work, {}, {}, bl::Lowering::KeepOriginal, bl::Estimate{0, 10}}, bytes);
          if (control == Control::BorrowedBaseline && result == receipts[0]) {
            ordinary.output = {std::nullopt, true};
            description.ordinary.output = ordinary.output;
          }
          description.offers.push_back({ports, output, ordinary, true, {}});
          auto packed = Nz(*facts.output, false);
          bl::Work configured{work, {}, {}, bl::Lowering::Configured, bl::Estimate{0, 1}};
          configured.configured_result =
              backend::MakeVecNzTile(ir::As<ir::TileType>(result->GetType()), ir::CompactMode::null);
          auto destination = packed;
          if (move) {
            destination.scatter = flat;
            configured.layout_kwargs = {{"blayout", col}, {"slayout", flat}};
            configured.configured_result = ir::As<ir::TileType>(
                registry
                    .Create("tile.move", call->args_,
                            {{"target_memory", vec}, {"blayout", col}, {"slayout", flat}}, kSpan)
                    ->GetType());
          }
          const auto inputs = move ? std::vector<bl::InputPort>{{packed, true, {}}} : ports;
          description.offers.push_back({inputs, destination, MakeRecipe(configured, bytes), false, {}});
          return description;
        },
        [](const auto&, const auto&, const auto&, const auto&) -> std::optional<bl::Recipe> { return {}; },
        [&](const ir::CallPtr& call, const bl::ExecutionContext& context) {
          if (!can_lower(call, context)) return false;
          // The packed port needs one admission check with a synthetic
          // operand. Reject the actual SSA binding on the second check.
          return control != Control::LocalReject || !ir::IsOp(call, "tile.move") ||
                 call->GetAttr<std::string>("test_move_tag") != "alpha" || ++alpha_move_checks == 1;
        },
        [&](const auto& rewritten, const auto& results) -> std::optional<std::vector<bool>> {
          ++batch_checks;
          const auto snapshot = al::AnalyzeLayout(rewritten);
          std::vector<bool> verdicts;
          for (const auto& result : results) {
            const auto& site = snapshot.sites[snapshot.tensors[FindValue(snapshot, result)].defined_at];
            const auto call = ir::As<ir::Call>(site.invocation);
            assert(can_lower(call, {ir::FunctionType::InCore}));
            const auto name = snapshot.regions[site.region].function->name_;
            if (ir::IsOp(call, "tile.move")) {
              const auto& use = site.uses.front();
              const auto& input = snapshot.tensors[*use.tensor];
              assert(input.definition == call->args_[0] && input.storage.versions.Covers(use.observed));
            } else {
              assert(site.uses.size() == 2 && site.uses[0].slot == 0 && site.uses[1].slot == 1 &&
                     site.uses[0].tensor == site.uses[1].tensor);
            }
            verdicts.push_back(control != Control::BatchReject || name != "alpha" ||
                               !ir::IsOp(call, "tile.move"));
          }
          return verdicts;
        }};
    const ConfiguredGateBackend backend(provider);
    const auto instance = al::BuildLayoutInstance(std::move(graph), backend);
    assert(instance.Baseline());
    if (control == Control::Stale || control == Control::BorrowedBaseline) {
      const auto site = std::find_if(instance.Sites().begin(), instance.Sites().end(),
                                     [&](const auto& binding) { return binding.site == alpha; });
      assert(site == instance.Sites().end() || site->choices.size() == 1);
      assert(control != Control::BorrowedBaseline || site != instance.Sites().end());
      continue;
    }
    alpha_move_checks = 0;
    const auto rewritten = ir::pass::AutoLayoutWithPreflight(&backend, {})(program);
    const bool rejected = control == Control::BatchReject || control == Control::LocalReject;
    assert((rewritten->GetFunction("alpha") == functions[0]) == rejected);
    assert(rewritten->GetFunction("beta") != functions[1]);
    assert(batch_checks == (control == Control::BatchReject ? 2 : 1));
  }
}

void TestConfiguredBatchRecovery() {
  const auto& reference = backend::Backend950::Instance();
  const auto actual = backend::MakeAscendLayoutImplementation(reference);
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO, false, ir::kDefaultRuntimeKind, false);
  context.EnterContext();
  enum class Control {
    MissingLocal,
    MissingBatch,
    MissingBoth,
    Invalid,
    Malformed,
    One,
    Two,
    Coupled,
    Final,
    Combined,
    Retry
  };
  for (const bool copies : {false, true}) {
    for (const auto control : {Control::MissingLocal, Control::MissingBatch, Control::MissingBoth,
                               Control::Invalid, Control::Malformed, Control::One, Control::Two,
                               Control::Coupled, Control::Final, Control::Combined, Control::Retry}) {
      std::vector<ir::FunctionPtr> entries;
      for (const auto* name : {"alpha", "beta", "gamma"}) {
        auto fixture = MakeLoadedFixture(LoadCase::Ordinary, copies ? 48 : 128, ir::SplitMode::None,
                                         "tile.col_expand_mul", DataType::BF16);
        auto entry = ir::MutableCopy(fixture.program->GetFunction("loaded_fanout"));
        entry->name_ = name;
        entries.push_back(entry);
      }
      auto functions = entries;
      if (control == Control::Coupled) {
        const auto call = std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>("alpha"),
                                                     std::vector<ir::ExprPtr>{}, kSpan);
        functions.push_back(std::make_shared<ir::Function>(
            "group", std::vector<ir::VarPtr>{}, std::vector<ir::ParamDirection>{}, std::vector<ir::TypePtr>{},
            std::make_shared<ir::EvalStmt>(call, kSpan), kSpan, ir::FunctionType::Group));
      }
      const auto program = std::make_shared<ir::Program>(functions, "configured_gate", kSpan);
      const AscendOracleRates rates{10, {copies ? 100.0 : 12.0, copies ? 100.0 : 11.0}, {6, 6}, {2, 2}};
      auto provider = PriceAscendOffers(actual, rates);
      const auto describe = provider.DescribeOperation;
      const auto conversion = provider.DescribeConversion;
      if (control == Control::Coupled) {
        // Exercise the materializer's independent-domain requirement
        // without relying on the earlier target-specific group restriction.
        provider.DescribeOperation = [=](const auto& call, const auto& result, auto facts) {
          facts.context.independent_device_entry = true;
          return describe(call, result, facts);
        };
        provider.DescribeConversion = [=](const auto& tensor, const auto& from, const auto& to, auto facts) {
          facts.context.independent_device_entry = true;
          return conversion(tensor, from, to, facts);
        };
        provider.CanLowerConfiguredOperation = [&](const auto& call, auto execution) {
          execution.independent_device_entry = true;
          return actual.CanLowerConfiguredOperation(call, execution);
        };
      }
      if (control == Control::MissingLocal || control == Control::MissingBoth) {
        provider.CanLowerConfiguredOperation = {};
      }
      size_t checks = 0;
      size_t preflights = 0;
      if (control == Control::MissingBatch || control == Control::MissingBoth) {
        provider.CheckConfiguredResults = {};
      } else {
        provider.CheckConfiguredResults = [&](const auto& candidate,
                                              const auto& results) -> std::optional<std::vector<bool>> {
          ++checks;
          if (control == Control::Invalid) return std::nullopt;
          if (control == Control::Malformed) return std::vector<bool>(results.size() + 1, true);
          const auto graph = al::AnalyzeLayout(candidate);
          std::unordered_map<const ir::Var*, std::string> owners;
          for (const auto& tensor : graph.tensors) {
            owners.emplace(tensor.definition.get(),
                           graph.regions[graph.sites[tensor.defined_at].region].function->name_);
          }
          std::vector<bool> verdicts;
          for (const auto& result : results) {
            assert((result->name_hint_.find("auto_layout_copy_") == 0) == copies);
            const auto& name = owners.at(result.get());
            const bool reject_alpha = name == "alpha" && (control != Control::Retry || checks == 2);
            const bool reject_beta = name == "beta" && control == Control::Two;
            const bool reject_gamma = name == "gamma" && control == Control::Final && checks == 2;
            verdicts.push_back(!(reject_alpha || reject_beta || reject_gamma));
          }
          return verdicts;
        };
      }
      const ConfiguredGateBackend target(provider);
      const auto pass = ir::pass::AutoLayoutWithPreflight(
          &target, [&](const ir::ProgramPtr& candidate) -> std::optional<ir::pass::LayoutPreflightFailure> {
            ++preflights;
            assert(preflights <= 3);
            if ((control == Control::Combined || control == Control::Retry) &&
                candidate->GetFunction("beta") != entries[1]) {
              return ir::pass::LayoutPreflightFailure{{ir::MemorySpace::Vec, "beta"}, candidate};
            }
            return std::nullopt;
          });
      const auto result = pass(program);
      const bool incomplete = control == Control::MissingBatch || control == Control::MissingLocal ||
                              control == Control::MissingBoth;
      const bool rejected = incomplete || control == Control::Invalid || control == Control::Malformed ||
                            control == Control::Coupled || control == Control::Final;
      if (incomplete) {
        const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(program), target);
        assert(instance.Baseline());
        for (const auto& site : instance.Sites()) {
          assert(std::none_of(site.choices.begin(), site.choices.end(), [](const auto& choice) {
            return choice.recipe.actions.back().lowering == bl::Lowering::Configured;
          }));
        }
        for (const auto& copy : instance.Copies()) {
          assert(copy.recipe.recipe.actions.front().lowering != bl::Lowering::Configured);
        }
        assert(checks == 0);
        continue;
      }
      assert((result == program) == rejected);
      assert(result->GetFunction("alpha") == entries[0]);
      assert((result->GetFunction("gamma") == entries[2]) == rejected);
      assert(
          (result->GetFunction("beta") == entries[1]) ==
          (rejected || control == Control::Two || control == Control::Combined || control == Control::Retry));
      assert((preflights == 0) == rejected);
    }
  }
  context.ExitContext();
}

void TestIndependentLayoutBackend() {
  const auto fixture = MakeFixture();
  auto graph = al::AnalyzeLayout(fixture.program);
  graph.regions.front().executions = 2;
  const al::MemoryLimit limit{0, ir::MemorySpace::Vec, 4160};

  const IndependentLayoutBackend backend;
  const auto executable = al::BuildLayoutInstance(graph, backend);
  assert(executable.HasExecutableBindings() && executable.Baseline() &&
         HasIssue(executable, al::BuildIssue::Offer));
  assert(std::all_of(executable.Numeric().operations.begin(), executable.Numeric().operations.end(),
                     [](const auto& op) { return op.choices.size() == 1; }));
  const auto instance =
      al::BuildLayoutCostModelForTesting(graph, *backend.GetExtension<backend::LayoutImplementation>());
  assert(!instance.HasExecutableBindings() && instance.Baseline() && BaselineCost(instance) == 28);
  // Even the ordinary selection must not materialize from a test cost model.
  assert(!al::MaterializeLayout(instance, instance.Resolve(*instance.Baseline()), backend));
  assert(instance.Copies().empty() && HasIssue(instance, al::BuildIssue::Conversion));
  const auto fastest = al::Solve(instance.Numeric());
  assert(fastest.Feasible() && fastest.score.cycles == 17);
  assert(!al::MaterializeLayout(instance, instance.Resolve(fastest.choices), backend));
  const auto column = instance.Numeric().operations.front().choices[fastest.choices.front()].output_layout;
  const auto x = FindValue(instance.Analysis(), fixture.x);
  const auto& layout = instance.Layouts(x)[column];
  assert(layout && layout->block == ir::TileLayout::col_major && layout->scatter == ir::TileLayout::none_box);
  const auto& denied = instance.Numeric().values[x].forbidden_targets;
  assert((denied[0] & (uint64_t{1} << column)) && (denied[column] & 1));
  const auto memory = [&](const auto& assignment) {
    return instance.Resolve(assignment).MemoryRegions({limit});
  };
  const auto pressure = al::CheckCapacity(memory(fastest.choices).front());
  assert(pressure.error == al::SolveError::Capacity && pressure.peak == limit.bytes + 512);
  const auto repaired = al::SolveWithCapacity(instance.Numeric(), memory, {}, al::Algorithm::Treewidth,
                                              std::nullopt, instance.Baseline());
  assert(repaired.Feasible() && repaired.choices == *instance.Baseline() && repaired.score.cycles == 28);

  // Missing ordinary pricing fixes this producer on its authored layout.
  // Both transfers remain modeled, and the backend's ordinary storage
  // evidence still makes the resulting plan checkable.
  const IndependentLayoutBackend unpriced{false};
  const auto fallback = al::BuildLayoutCostModelForTesting(
      std::move(graph), *unpriced.GetExtension<backend::LayoutImplementation>());
  assert(fallback.Baseline() && fallback.Numeric().operations.size() == 2 &&
         HasIssue(fallback, al::BuildIssue::Price));
  const auto ordinary = al::Solve(fallback.Numeric());
  assert(ordinary.Feasible() && ordinary.choices == *fallback.Baseline() && ordinary.score.cycles == 10);
  const auto resolved = fallback.Resolve(ordinary.choices);
  const auto capacity = al::CheckCapacity(resolved.MemoryRegions({limit}).front());
  assert(resolved.copies.empty() && capacity.error == al::SolveError::None && capacity.peak == limit.bytes);
}

void TestMixedOperandEqualCostChoices() {
  auto& registry = ir::OpRegistry::GetInstance();
  const auto op =
      registry.Register("test.layout_mixed_operands")
          .set_op_category("TileOp")
          .set_description("Test pointwise operation with scalar, workspace and tile operands")
          .set_tile_result_coverage(ir::TileResultCoverage::CheckedDomain)
          .functional_execution_memory_access()
          .add_argument("scalar", "Scalar operand")
          .add_argument("workspace", "Workspace tile")
          .add_argument("data", "Tile operand")
          .set_workspace_arg(1)
          .set_arg_effect(1, ir::ArgEffect::Write)
          .forbid_output_alias(1)
          .set_logical_access(ir::PointwiseAccess{ir::ObjectKind::Mul, ir::PointwiseIndexing::Identity, {0}})
          .f_deduce_type([](const auto& args, const auto&) { return args.at(2)->GetType(); })
          .GetOp();
  const auto extent = [](int64_t rows, int64_t cols) {
    return std::make_shared<ir::MakeTuple>(
        std::vector<ir::ExprPtr>{ir::MakeIndexConst(rows, kSpan), ir::MakeIndexConst(cols, kSpan)}, kSpan);
  };
  const auto tile_shape = extent(32, 32);
  const auto gm =
      Var("gm", std::make_shared<ir::TensorType>(std::vector<int64_t>{32, 32}, DataType::FP16, std::nullopt));
  const auto load = registry.Create("tile.load", {gm, extent(0, 0), tile_shape, tile_shape},
                                    {{"target_memory", ir::MemorySpace::Vec}}, kSpan);
  const auto source = Var("source", load->GetType());
  const auto create =
      registry.Create("tile.create", {extent(1, 32)},
                      {{"target_memory", ir::MemorySpace::Vec}, {"dtype", DataType::FP16}}, kSpan);
  const auto tmp = Var("workspace", create->GetType());
  const auto scalar = std::make_shared<ir::ConstFloat>(2.0, DataType::FP16, kSpan);
  const auto mixed = [&](const ir::ExprPtr& workspace, const ir::ExprPtr& value) {
    return std::make_shared<ir::Call>(op, std::vector<ir::ExprPtr>{scalar, workspace, value},
                                      source->GetType(), kSpan);
  };
  const auto result = Var("result", source->GetType());
  const auto move = registry.Create("tile.move", {result}, {{"target_memory", ir::MemorySpace::Mat}}, kSpan);
  const auto output = Var("out", move->GetType());
  const auto set = [](const ir::VarPtr& variable, const ir::CallPtr& call) {
    return std::make_shared<ir::AssignStmt>(variable, call, kSpan);
  };
  const auto program = [&](const ir::CallPtr& operation) {
    const auto fn = std::make_shared<ir::Function>(
        "mixed", std::vector{gm}, std::vector{ir::ParamDirection::In}, std::vector{output->GetType()},
        std::make_shared<ir::SeqStmts>(
            std::vector<ir::StmtPtr>{
                set(source, load), set(tmp, create), set(result, operation), set(output, move),
                std::make_shared<ir::ReturnStmt>(std::vector<ir::ExprPtr>{output}, kSpan)},
            kSpan),
        kSpan, ir::FunctionType::InCore);
    return std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{fn}, "mixed", kSpan);
  };

  constexpr uint64_t bytes = 2048;
  const backend::LayoutImplementation target{
      [=](const auto& call, const auto&, const bl::OperationFacts& facts) {
        if (!facts.access || ir::IsOp(call, "tile.load")) {
          if (!facts.output) return bl::OperationDescription{};
          const auto& value = *facts.output;
          return bl::OperationDescription{
              {{ElementCount(value) * value.dtype.GetByte()}, bl::kNoExtraWorkspace, facts.load_initialized},
              {}};
        }
        const std::vector<bl::Temporary> no_workspace;
        if (ir::IsOp(call, "test.layout_mixed_operands")) {
          assert(facts.inputs.size() == 3 && !facts.inputs[0].tensor &&
                 facts.inputs[1].initialization == bl::OperandInitialization::Unproved);
          const auto flat = facts.inputs[2].tensor->declared;
          auto column = flat;
          column.block = ir::TileLayout::col_major;
          const bl::Work ordinary{
              bl::WorkKind::Pointwise, {}, {}, bl::Lowering::KeepOriginal, bl::Estimate{0, 10}};
          auto direct = ordinary;
          direct.lowering = bl::Lowering::Explicit;
          std::vector<bl::Offer> offers{
              {{{flat, true, {}}}, flat, {{ordinary}, {bytes}, no_workspace, true}, true, {}},
              {{{flat, true, {}}},
               column,
               {{direct}, {bytes}, std::vector<bl::Temporary>{{ir::MemorySpace::Vec, 128, 0, 0, {}}}, true},
               false,
               {}},
          };
          // A private adapter identifies the Tile by its original slot (2).
          // The same recipe incorrectly aimed at the scalar or workspace
          // must be discarded even though all three slots exist in the call.
          for (size_t slot : {2, 0, 1}) {
            const bl::Work repack{bl::WorkKind::Repack, slot, column, bl::Lowering::Explicit,
                                  bl::Estimate{0, 5}};
            offers.push_back({{{flat, true, {}}},
                              column,
                              {{repack, direct},
                               {bytes},
                               std::vector<bl::Temporary>{{ir::MemorySpace::Vec, bytes, 0, 1, slot}},
                               true},
                              false,
                              {}});
          }
          return bl::OperationDescription{{{bytes}, bl::kNoExtraWorkspace, true}, std::move(offers)};
        }
        auto column = facts.inputs[0].tensor->declared;
        column.block = ir::TileLayout::col_major;
        const bl::Work reader{bl::WorkKind::Transfer, {}, {}, bl::Lowering::KeepOriginal, bl::Estimate{0, 1}};
        return bl::OperationDescription{{{bytes}, bl::kNoExtraWorkspace},
                                        {{{{column, false, {}}},
                                          facts.output->declared,
                                          {{reader}, {bytes}, no_workspace, true},
                                          true,
                                          {}}}};
      },
      [](const auto&, const auto& from, const auto& to, const auto&) -> std::optional<bl::Recipe> {
        if (from.block != ir::TileLayout::row_major || to.block != ir::TileLayout::col_major) return {};
        const bl::Work copy{bl::WorkKind::Repack, {}, {}, bl::Lowering::Explicit, bl::Estimate{0, 3}};
        return MakeRecipe(copy, bytes);
      }};

  const auto instance =
      al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(program(mixed(tmp, source))), target);
  assert(instance.Baseline() && instance.Copies().size() == 1);
  const auto& operations = instance.Numeric().operations;
  assert(operations.size() == 2 && operations[0].choices.size() == 3 &&
         HasIssue(instance, al::BuildIssue::Offer));
  assert(operations[0].choices[0].cost == operations[0].choices[1].cost);
  const auto best = al::Solve(instance.Numeric());
  assert(best.Feasible() && best.score.cycles == 11 && best.choices == al::Assignment({1, 0}));
  const auto selected = instance.Resolve(best.choices);
  const auto baseline = instance.Resolve(*instance.Baseline());
  assert(selected.error == al::SolveError::None && selected.copies.empty() && baseline.copies.size() == 1);
  const auto& graph = instance.Analysis();
  const auto workspace_tensor = FindValue(graph, tmp);
  const auto workspace = *selected.tensor_backings[workspace_tensor];
  assert(instance.Numeric().values[workspace_tensor].native_boundary == 1);
  const auto anchor = graph.tensors[FindValue(graph, result)].defined_at;
  const auto event_for = [&](const al::SelectedPlan& plan, size_t step) {
    return std::find_if(plan.events.begin(), plan.events.end(), [&](const auto& event) {
      return event.anchor == anchor && event.step == step && event.owner;
    });
  };
  const auto event = event_for(selected, 0);
  assert(event != selected.events.end() && event->workspace == std::vector{workspace} &&
         event->reads.size() == 1 && selected.storage[workspace].last == event->time);
  const auto adapted = instance.Resolve({2, 0});
  const auto pack = event_for(adapted, 0);
  const auto main = event_for(adapted, 1);
  assert(adapted.error == al::SolveError::None && pack != adapted.events.end() &&
         main != adapted.events.end());
  assert(pack->reads == std::vector{*adapted.tensor_backings[FindValue(graph, source)]} && pack->write &&
         main->reads == std::vector{*pack->write});
  assert(adapted.storage[*pack->write].first == pack->time &&
         adapted.storage[*pack->write].last == main->time);
  assert(main->workspace == std::vector{*adapted.tensor_backings[FindValue(graph, tmp)]});
  const auto memory = [&](const auto& assignment) {
    return instance.Resolve(assignment).MemoryRegions({{0, ir::MemorySpace::Vec, 2 * bytes + 64}});
  };
  const auto fits = al::SolveWithCapacity(instance.Numeric(), memory, {}, al::Algorithm::Treewidth,
                                          std::nullopt, instance.Baseline());
  assert(fits.Feasible() && fits.choices == *instance.Baseline() && fits.score.cycles == 14);

  const auto aliased = al::AnalyzeLayout(program(mixed(source, source)));
  assert(aliased.tensors[FindValue(aliased, result)].storage.initialized.empty());
  const auto malformed = al::AnalyzeLayout(program(mixed(tmp, scalar)));
  assert(!malformed.sites[malformed.tensors[FindValue(malformed, result)].defined_at].access);
}

void TestComposedAdapterRecipes() {
  const auto& registry = ir::OpRegistry::GetInstance();
  constexpr uint64_t bytes = 32 * 32 * 2;
  const auto pair = [](int64_t rows, int64_t cols) {
    return std::make_shared<ir::MakeTuple>(
        std::vector<ir::ExprPtr>{ir::MakeIndexConst(rows, kSpan), ir::MakeIndexConst(cols, kSpan)}, kSpan);
  };
  const auto gm =
      Var("gm", std::make_shared<ir::TensorType>(std::vector<int64_t>{32, 32}, DataType::FP16, std::nullopt));
  const auto load = registry.Create("tile.load", {gm, pair(0, 0), pair(32, 32), pair(32, 32)},
                                    {{"target_memory", ir::MemorySpace::Vec}}, kSpan);
  const auto input = Var("input", load->GetType());
  const auto transpose = registry.Create(
      "tile.move", {input}, {{"target_memory", ir::MemorySpace::Vec}, {"blayout", ir::TileLayout::col_major}},
      kSpan);
  const auto column = Var("column", transpose->GetType());
  const auto transfer =
      registry.Create("tile.move", {column}, {{"target_memory", ir::MemorySpace::Mat}}, kSpan);
  const auto a = Var("a", transfer->GetType());
  const auto b = Var("b", transfer->GetType());
  const auto mutate = registry.Create(
      "tile.set_validshape", {column, ir::MakeIndexConst(16, kSpan), ir::MakeIndexConst(32, kSpan)}, kSpan);
  const auto narrowed = Var("narrowed", mutate->GetType());
  const auto assign = [](const ir::VarPtr& var, const ir::CallPtr& call) {
    return std::make_shared<ir::AssignStmt>(var, call, kSpan);
  };

  for (int control : {0, 1, 2}) {
    std::vector<ir::StmtPtr> body{assign(input, load), assign(column, transpose), assign(a, transfer)};
    if (control == 1) body.push_back(assign(narrowed, mutate));
    body.push_back(assign(b, transfer));
    body.push_back(std::make_shared<ir::ReturnStmt>(std::vector<ir::ExprPtr>{a, b}, kSpan));
    const auto fn = std::make_shared<ir::Function>(
        "chain", std::vector{gm}, std::vector{ir::ParamDirection::In},
        std::vector{a->GetType(), b->GetType()}, std::make_shared<ir::SeqStmts>(std::move(body), kSpan),
        kSpan, ir::FunctionType::InCore);
    const auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{fn}, "chain", kSpan);
    auto graph = al::AnalyzeLayout(program);
    graph.regions.front().executions = 3;

    const backend::LayoutImplementation target{
        [=](const auto&, const ir::VarPtr& result, const bl::OperationFacts& facts) {
          bl::OperationDescription desc{
              {{bytes}, bl::kNoExtraWorkspace, facts.load_initialized || facts.access.has_value()}, {}};
          if (!facts.access || !facts.output || !ir::ReadsDataArgument(*facts.access, 0)) return desc;
          const auto& declared = facts.inputs[0].tensor->declared;
          const auto& out = facts.output->declared;
          const bl::Work ordinary{bl::WorkKind::Transfer,
                                  {},
                                  {},
                                  bl::Lowering::KeepOriginal,
                                  bl::Estimate{0, result == column ? 1.0 : 10.0}};
          desc.offers.push_back({{{declared, true, {}}}, out, MakeRecipe(ordinary, bytes), true, {}});
          if (result == column) return desc;
          auto flat = declared;
          flat.block = ir::TileLayout::row_major;
          auto panel = declared;
          panel.scatter = ir::TileLayout::row_major;
          auto padded = panel;
          padded.pitch_bytes = 1088;
          const auto sources = std::vector{control == 2 && result == b ? flat : declared};
          const std::vector<bl::InputPort> ports{{flat, false, sources}};
          const bl::Work pack{bl::WorkKind::Repack, 0, panel, bl::Lowering::Explicit, bl::Estimate{1, 1}};
          const bl::Work adjust{bl::WorkKind::Repack, 0, padded, bl::Lowering::Explicit, bl::Estimate{1, 1}};
          auto final = ordinary;
          final.estimate = bl::Estimate{1, 4};
          desc.offers.push_back({ports,
                                 out,
                                 {{pack, final},
                                  {bytes},
                                  std::vector<bl::Temporary>{{ir::MemorySpace::Vec, bytes, 0, 1, 0}},
                                  true},
                                 false,
                                 {}});
          final.estimate = bl::Estimate{0, 1};
          desc.offers.push_back({ports,
                                 out,
                                 {{pack, adjust, final},
                                  {bytes},
                                  std::vector<bl::Temporary>{{ir::MemorySpace::Vec, bytes, 0, 1, 0},
                                                             {ir::MemorySpace::Vec, 2176, 1, 2, 0}},
                                  true},
                                 false,
                                 {}});
          // The first intermediate must end at its next use. Holding it until
          // the main action misrepresents the recipe's actual dataflow.
          auto malformed = desc.offers.back();
          malformed.recipe.temporaries->front().last_action = 2;
          desc.offers.push_back(std::move(malformed));
          return desc;
        },
        [](const auto&, const auto& from, const auto& to, const auto&) -> std::optional<bl::Recipe> {
          if (from.block != ir::TileLayout::col_major || to.block != ir::TileLayout::row_major) return {};
          const bl::Work copy{bl::WorkKind::Repack, {}, {}, bl::Lowering::Explicit, bl::Estimate{2, 1}};
          return MakeRecipe(copy, bytes);
        }};

    const auto instance = al::BuildLayoutCostModelForTesting(std::move(graph), target);
    assert(instance.Baseline() && instance.Copies().size() == 1 && HasIssue(instance, al::BuildIssue::Offer));
    const auto& choices = instance.Numeric().operations;
    assert(choices.size() == 3 && choices[1].choices.size() == 3 &&
           choices[2].choices.size() == (control ? 1 : 3));
    const auto best = al::Solve(instance.Numeric());
    assert(best.Feasible() && best.choices == al::Assignment({0, 2, uint16_t(control ? 0 : 2)}));
    const auto selected = instance.Resolve(best.choices);
    assert(selected.error == al::SolveError::None && selected.copies.size() == 1 &&
           selected.copies[0].users.size() == (control ? 1 : 2));
    assert(best.score.cycles == (control ? 49 : 30));

    const auto source = *selected.tensor_backings[FindValue(instance.Analysis(), column)];
    const auto shared = selected.copies.front().backing;
    assert(source != shared);
    const auto copy = std::find_if(selected.events.begin(), selected.events.end(),
                                   [&](const auto& event) { return event.write == shared; });
    assert(copy != selected.events.end() && copy->reads == std::vector{source});
    for (size_t reader = 1; reader < (control ? 2 : 3); ++reader) {
      std::vector<al::PlanEvent> steps;
      for (const auto& event : selected.events) {
        if (event.anchor == instance.Sites()[reader].site && event.work) steps.push_back(event);
      }
      assert(steps.size() == 3 && copy->time < steps[0].time);
      assert(steps[0].reads == std::vector{shared} && steps[0].write && steps[1].write &&
             steps[1].reads == std::vector{*steps[0].write} &&
             steps[2].reads == std::vector{*steps[1].write});
      const auto& first = selected.storage[*steps[0].write];
      const auto& second = selected.storage[*steps[1].write];
      assert(first.bytes == bytes && first.first == steps[0].time && first.last == steps[1].time);
      assert(second.bytes == 2176 && second.first == steps[1].time && second.last == steps[2].time);
      assert(steps[0].cycles == 4 && steps[1].cycles == 4 && steps[2].cycles == 3);
    }
    if (control) continue;
    const al::MemoryLimit limit{0, ir::MemorySpace::Vec, 4096};
    const auto memory = [&](const auto& assignment) {
      return instance.Resolve(assignment).MemoryRegions({limit});
    };
    const auto peak = al::CheckCapacity(memory(best.choices).front());
    assert(peak.error == al::SolveError::Capacity && peak.peak == 6272);
    const auto repaired = al::SolveWithCapacity(instance.Numeric(), memory, {}, al::Algorithm::Treewidth,
                                                std::nullopt, instance.Baseline());
    assert(repaired.Feasible() && repaired.choices == al::Assignment({0, 1, 1}) &&
           repaired.score.cycles == 42);
    assert(al::CheckCapacity(memory(repaired.choices).front()).peak == 4096);
  }
}

void TestSelectableViewStorage() {
  auto& registry = ir::OpRegistry::GetInstance();
  constexpr uint64_t bytes = 32 * 64 * 4;
  const auto dims = [](int64_t rows, int64_t cols) {
    return std::make_shared<ir::MakeTuple>(
        std::vector<ir::ExprPtr>{ir::MakeIndexConst(rows, kSpan), ir::MakeIndexConst(cols, kSpan)}, kSpan);
  };
  const auto gm =
      Var("gm", std::make_shared<ir::TensorType>(std::vector<int64_t>{32, 64}, DataType::FP32, std::nullopt));
  const auto size = dims(32, 64);
  const auto load = registry.Create("tile.load", {gm, dims(0, 0), size, size},
                                    {{"target_memory", ir::MemorySpace::Vec}}, kSpan);
  const auto input = Var("src", load->GetType());
  for (int control : {0, 1, 2, 3, 4}) {
    const auto layout = control == 3 ? ir::TileLayout::col_major : ir::TileLayout::row_major;
    const auto move = registry.Create("tile.move", {input},
                                      {{"target_memory", ir::MemorySpace::Vec}, {"blayout", layout}}, kSpan);
    const auto result = Var("move", move->GetType());
    const auto move_to_mat =
        registry.Create("tile.move", {result}, {{"target_memory", ir::MemorySpace::Mat}}, kSpan);
    const auto out = Var("out", move_to_mat->GetType());
    const auto assign = [](const ir::VarPtr& var, const ir::CallPtr& call) {
      return std::make_shared<ir::AssignStmt>(var, call, kSpan);
    };
    std::vector<ir::StmtPtr> body{assign(input, load), assign(result, move)};
    if (control == 1) {
      const auto change =
          registry.Create("tile.set_validshape",
                          {input, ir::MakeIndexConst(16, kSpan), ir::MakeIndexConst(64, kSpan)}, kSpan);
      body.push_back(assign(Var("narrowed", change->GetType()), change));
    }
    if (control != 2) body.push_back(assign(out, move_to_mat));
    const auto returned = control == 2 ? result : out;
    body.push_back(std::make_shared<ir::ReturnStmt>(std::vector<ir::ExprPtr>{returned}, kSpan));
    const auto fn = std::make_shared<ir::Function>(
        "selectable_view", std::vector{gm}, std::vector{ir::ParamDirection::In},
        std::vector{returned->GetType()}, std::make_shared<ir::SeqStmts>(std::move(body), kSpan), kSpan,
        ir::FunctionType::InCore);
    const auto program =
        std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{fn}, "selectable_view", kSpan);

    const backend::LayoutImplementation provider{
        [=](const auto&, const ir::VarPtr& var, const bl::OperationFacts& facts) {
          if (var == input && control == 4)
            return bl::OperationDescription{{{std::nullopt, true}, bl::kNoExtraWorkspace}, {}};
          bl::OperationDescription desc{
              {{bytes}, bl::kNoExtraWorkspace, facts.load_initialized || facts.access.has_value()}, {}};
          if (!facts.access || !facts.output || !ir::ReadsDataArgument(*facts.access, 0)) return desc;
          const auto in = facts.inputs.front().tensor->declared;
          const auto to = facts.output->declared;
          const std::vector<bl::InputPort> ports{{in, true, {}}};
          const bl::Work ordinary{
              bl::WorkKind::Transfer, {}, {}, bl::Lowering::KeepOriginal, bl::Estimate{0, 4}};
          desc.offers.push_back({ports, to, MakeRecipe(ordinary, bytes), true, {}});
          if (var == result) {
            const bl::Work view{bl::WorkKind::View, {}, {}, bl::Lowering::Explicit, bl::Estimate{0, 0}};
            const bl::Recipe recipe{{view}, {std::nullopt, false, 0}, std::vector<bl::Temporary>{}, true};
            desc.offers.push_back({ports, to, recipe, false, {}});
            desc.offers.push_back({{}, to, recipe, false, {}});  // Missing alias input.
          }
          return desc;
        },
        [](const auto&, const auto&, const auto&, const auto&) -> std::optional<bl::Recipe> { return {}; }};

    const IndependentLayoutBackend target(provider);
    const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(program), target);
    const auto rejection = control == 4 ? al::BuildIssue::PhysicalAccess : al::BuildIssue::Offer;
    assert(instance.HasExecutableBindings() && instance.Baseline() && HasIssue(instance, rejection));
    assert(instance.Numeric().operations.front().choices.size() == (control ? 1 : 2));
    const auto best = al::Solve(instance.Numeric());
    assert(best.Feasible());
    const auto selected = instance.Resolve(best.choices);
    assert(selected.error == al::SolveError::None);
    const auto rebuilt = al::MaterializeLayout(instance, selected, target);
    assert(rebuilt);
    if (control) {
      assert(best.choices == *instance.Baseline() && *rebuilt == program);
      continue;
    }

    assert(best.choices == al::Assignment({1, 0}) && *rebuilt != program);
    const auto diagnostics = ir::PropertyVerifierRegistry::GetInstance().VerifyProperties(
        ir::pass::kAutoLayoutProperties.produced, *rebuilt);
    assert(std::none_of(diagnostics.begin(), diagnostics.end(), [](const auto& diagnostic) {
      return diagnostic.severity == pypto::DiagnosticSeverity::Error;
    }));
    const auto rewritten = (*rebuilt)->GetFunction(fn->name_);
    const auto statements = ir::As<ir::SeqStmts>(rewritten->body_);
    assert(statements && statements->stmts_.size() == 4);
    const auto alias = ir::As<ir::AssignStmt>(statements->stmts_[1]);
    const auto consumer = ir::As<ir::AssignStmt>(statements->stmts_[2]);
    const auto consumer_call = consumer ? ir::As<ir::Call>(consumer->value_) : nullptr;
    assert(alias && alias->var_ == result && alias->value_ == input);
    assert(ir::IsOp(consumer_call, "tile.move") && consumer_call->args_.size() == 1 &&
           consumer_call->args_.front() == alias->var_ && consumer->var_ == out);
    const auto returned_value = ir::As<ir::ReturnStmt>(statements->stmts_.back());
    assert(returned_value && returned_value->value_ == std::vector<ir::ExprPtr>{consumer->var_});

    const auto& graph = instance.Analysis();
    const auto original = FindValue(graph, input);
    const auto view = FindValue(graph, result);
    const auto anchor = graph.tensors[view].defined_at;
    const auto ordinary = instance.Resolve(*instance.Baseline());
    assert(ordinary.error == al::SolveError::None);
    const auto backing = *selected.tensor_backings[original];
    assert(selected.tensor_backings[view] == backing &&
           ordinary.tensor_backings[view] != ordinary.tensor_backings[original]);
    assert(selected.storage.size() + 1 == ordinary.storage.size());
    const auto event = std::find_if(selected.events.begin(), selected.events.end(),
                                    [&](const auto& candidate) { return candidate.anchor == anchor; });
    assert(event != selected.events.end() && event->work == bl::WorkKind::View && !event->write &&
           event->reads.empty());
    const auto output = FindValue(graph, out);
    const auto reader = graph.tensors[output].defined_at;
    const auto last_read = std::find_if(selected.events.begin(), selected.events.end(),
                                        [&](const auto& candidate) { return candidate.anchor == reader; });
    const auto& storage = selected.storage[backing];
    assert(last_read != selected.events.end() && last_read->reads == std::vector{backing} &&
           storage.bytes == bytes && storage.last == last_read->time && storage.owners.size() == 1 &&
           std::get<al::OpId>(storage.owners.front()) == 0);
    assert(Capacity(ordinary, 0, ir::MemorySpace::Vec, bytes).error == al::SolveError::Capacity);
    assert(Capacity(selected, 0, ir::MemorySpace::Vec, bytes).error == al::SolveError::None);

    // The materializer still requires the resolved alias to share its source allocation.
    auto inconsistent = selected;
    inconsistent.tensor_backings[view] = selected.tensor_backings[output];
    assert(!al::MaterializeLayout(instance, inconsistent, target));
  }
}

void TestConfiguredReaderOccurrences() {
  auto& registry = ir::OpRegistry::GetInstance();
  constexpr auto scalar_reader = "test.configured_reader_scalar";
  constexpr auto tuple_reader = "test.configured_reader_tuple";
  constexpr size_t scalar_count = 65;
  auto& scalar_entry = registry.Register(scalar_reader)
                           .set_op_category("Test")
                           .set_description("Synthetic Tile reader with interposed scalar arguments")
                           .add_argument("lhs", "Tile");
  std::vector<size_t> scalar_slots;
  for (size_t slot = 1; slot <= scalar_count; ++slot) {
    scalar_entry.add_argument("scale" + std::to_string(slot), "Scalar");
    scalar_slots.push_back(slot);
  }
  scalar_entry.add_argument("rhs", "Tile")
      .f_deduce_type([](const auto& args, const auto&) { return args[0]->GetType(); })
      .set_logical_access(
          ir::PointwiseAccess{ir::ObjectKind::Mul, ir::PointwiseIndexing::Broadcast, std::move(scalar_slots)})
      .functional_execution_memory_access();
  registry.Register(tuple_reader)
      .set_op_category("Test")
      .set_description("Synthetic reader of a tuple of Tiles")
      .add_argument("values", "Tile tuple")
      .f_deduce_type([](const auto&, const auto&) { return ir::GetUnknownType(); })
      .set_arg_effect(0, ir::ArgEffect::Read);
  enum class Control {
    Distinct,
    RepeatBoth,
    RepeatFirst,
    RepeatSecond,
    DistinctFirst,
    DistinctSecond,
    Scalar,
    Tuple,
    WrongArity,
    Stale,
    Configured,
    Store
  };
  for (const auto control :
       {Control::Distinct, Control::RepeatBoth, Control::RepeatFirst, Control::RepeatSecond,
        Control::DistinctFirst, Control::DistinctSecond, Control::Scalar, Control::Tuple, Control::WrongArity,
        Control::Stale, Control::Configured, Control::Store}) {
    const auto fixture = MakeLoadedFixture(LoadCase::Ordinary, 128, ir::SplitMode::None,
                                           "tile.col_expand_mul", DataType::FP16);
    const auto original = fixture.program->GetFunction("loaded_fanout");
    const auto& statements = ir::As<ir::SeqStmts>(original->body_)->stmts_;
    const auto product = ir::As<ir::Call>(ir::As<ir::AssignStmt>(statements[2])->value_);
    const auto flat = ir::As<ir::TileType>(product->GetType());
    const auto nz = backend::MakeVecNzTile(flat, ir::CompactMode::row_plus_one);
    const auto first = Var("first_nz", nz);
    const auto second = Var("second_nz", nz);
    const auto write = std::make_shared<ir::Call>(product->op_, product->args_, nz, kSpan);
    std::vector<ir::StmtPtr> body{statements[0], statements[1],
                                  std::make_shared<ir::AssignStmt>(first, write, kSpan),
                                  std::make_shared<ir::AssignStmt>(second, write, kSpan)};
    const bool repeated =
        control == Control::RepeatBoth || control == Control::RepeatFirst || control == Control::RepeatSecond;
    std::vector<ir::ExprPtr> args{first, repeated ? first : second};
    auto op = registry.GetOp("tile.mul");
    std::vector<bool> grants{true, true};
    if (control == Control::RepeatFirst || control == Control::DistinctFirst) grants[1] = false;
    if (control == Control::RepeatSecond || control == Control::DistinctSecond) grants[0] = false;
    if (control == Control::WrongArity) grants.push_back(true);
    if (control == Control::Scalar) {
      op = registry.GetOp(scalar_reader);
      args.insert(args.begin() + 1, scalar_count,
                  std::make_shared<ir::ConstFloat>(2.0, DataType::FP16, kSpan));
      // Scalar claims cannot become Tile uses, including beyond a word-sized argument mask.
      grants.assign(args.size(), true);
    }
    if (control == Control::Tuple) {
      const auto tuple = std::make_shared<ir::MakeTuple>(args, kSpan);
      const auto value = Var("tuple", tuple->GetType());
      body.push_back(std::make_shared<ir::AssignStmt>(value, tuple, kSpan));
      op = registry.GetOp(tuple_reader);
      args = {value};
      grants = {true};
    }
    if (control == Control::Stale) {
      const auto extent = ir::MakeIndexConst(128, kSpan);
      const auto update = registry.Create("tile.set_validshape", {first, extent, extent}, kSpan);
      body.push_back(std::make_shared<ir::EvalStmt>(update, kSpan));
    }
    const auto output = control == Control::Configured ? nz : flat;
    ir::CallPtr reader = std::make_shared<ir::Call>(op, args, output, kSpan);
    if (control == Control::Store) {
      const auto zero = ir::MakeIndexConst(0, kSpan);
      const auto origin = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{zero, zero}, kSpan);
      reader = registry.Create("tile.store", {first, origin, original->params_.front()}, kSpan);
      body.push_back(std::make_shared<ir::EvalStmt>(reader, kSpan));
      grants = {true, false, false};
    } else {
      body.push_back(std::make_shared<ir::AssignStmt>(Var("reader", output), reader, kSpan));
    }
    auto function = ir::MutableCopy(original);
    function->body_ = std::make_shared<ir::SeqStmts>(std::move(body), kSpan);
    function->return_types_.clear();
    const auto program =
        std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{function}, "configured_reader", kSpan);
    const auto graph = al::AnalyzeLayout(program);
    const auto reader_site = std::find_if(graph.sites.begin(), graph.sites.end(),
                                          [&](const auto& site) { return site.invocation == reader; });
    assert(reader_site != graph.sites.end());
    const auto id = static_cast<al::SiteId>(reader_site - graph.sites.begin());
    backend::LayoutImplementation provider;
    provider.DescribeOperation = [&](const auto& call, const auto& result, const auto& facts) {
      assert(call == reader && facts.configured_reader_query && facts.ordinary_only);
      assert((result == nullptr) == (control == Control::Store));
      assert(facts.inputs[0].initialization != bl::OperandInitialization::Defined);
      bl::OrdinaryEvidence ordinary;
      ordinary.direct_configured_inputs = grants;
      return bl::OperationDescription{ordinary, {}};
    };
    std::vector<std::vector<bool>> reads(graph.sites.size());
    reads[id] = ir::layout_analysis::LayoutOperationEvidence(graph).InspectConfiguredReader(id, provider);
    const auto accepts = [&](const ir::VarPtr& source) {
      return ir::layout_analysis::ConfiguredResultReadersAccept(graph, FindValue(graph, source), reads);
    };
    const bool reject_first = control == Control::RepeatFirst || control == Control::RepeatSecond ||
                              control == Control::DistinctSecond || control == Control::Tuple ||
                              control == Control::WrongArity || control == Control::Stale;
    const bool reject_second =
        control == Control::DistinctFirst || control == Control::Tuple || control == Control::WrongArity;
    assert(accepts(first) == !reject_first && accepts(second) == !reject_second);
    if (control == Control::Scalar) {
      assert(std::count(reads[id].begin(), reads[id].end(), true) == 2);
    }
  }
}

void TestOwnedConfiguredComposition() {
  enum class Control {
    Mixed,
    Native,
    Fixed,
    Stale,
    DescriptorWrite,
    Partial,
    Ambiguous,
    Borrowed,
    BorrowedProved,
    Branch,
    Swapped,
    Selective
  };
  const auto vec = ir::MemorySpace::Vec;
  constexpr uint64_t bytes = 16 * 128 * 2;
  const auto& registry = ir::OpRegistry::GetInstance();
  const bl::Representation flat{vec, ir::TileLayout::row_major, ir::TileLayout::none_box, 512};
  const bl::Representation packed{vec, ir::TileLayout::col_major, ir::TileLayout::row_major, 512};
  const auto flat_type = Tile({16, 128}, {16, 128});
  auto nz_view = ir::tile_view_semantics::GetEffectiveTileView(*flat_type);
  nz_view.blayout = packed.block;
  nz_view.slayout = packed.scatter;
  const ir::TileTypePtr packed_type =
      std::make_shared<ir::TileType>(flat_type->shape_, flat_type->dtype_, std::nullopt, nz_view, vec);

  for (const auto& [control, trips] :
       {std::pair{Control::Mixed, 1}, std::pair{Control::Mixed, 3}, std::pair{Control::Native, 1},
        std::pair{Control::Fixed, 1}, std::pair{Control::Stale, 1}, std::pair{Control::DescriptorWrite, 1},
        std::pair{Control::Partial, 1}, std::pair{Control::Ambiguous, 1}, std::pair{Control::Borrowed, 1},
        std::pair{Control::BorrowedProved, 1}, std::pair{Control::Branch, 1}, std::pair{Control::Swapped, 1},
        std::pair{Control::Selective, 1}}) {
    const auto gm = Var("gm", std::make_shared<ir::TensorType>(flat_type->shape_, flat_type->dtype_));
    const auto origin = std::make_shared<ir::MakeTuple>(
        std::vector<ir::ExprPtr>{ir::MakeIndexConst(0, kSpan), ir::MakeIndexConst(0, kSpan)}, kSpan);
    const auto extent = std::make_shared<ir::MakeTuple>(flat_type->shape_, kSpan);
    const auto load =
        registry.Create("tile.load", {gm, origin, extent, extent}, {{"target_memory", vec}}, kSpan);
    std::vector<ir::StmtPtr> body;
    const auto assign = [&](const char* name, const ir::CallPtr& call, const ir::TypePtr& type) {
      const auto result = Var(name, type);
      body.push_back(std::make_shared<ir::AssignStmt>(
          result, std::make_shared<ir::Call>(call->op_, call->args_, call->kwargs_, type, kSpan), kSpan));
      return result;
    };
    const auto input = assign("input", load, flat_type);
    const auto producer = assign("product", registry.Create("tile.mul", {input, input}, kSpan), flat_type);
    const auto first = assign("first", registry.Create("tile.sub", {producer, producer}, kSpan), flat_type);
    if (control == Control::DescriptorWrite) {
      const auto alias = Var("alias", flat_type);
      body.push_back(std::make_shared<ir::AssignStmt>(alias, producer, kSpan));
      const auto change =
          registry.Create("tile.set_validshape",
                          {alias, ir::MakeIndexConst(16, kSpan), ir::MakeIndexConst(112, kSpan)}, kSpan);
      assign("narrowed", change, change->GetType());
    }
    const auto second = assign("second", registry.Create("tile.add", {producer, producer}, kSpan), flat_type);
    const auto last = assign("last", registry.Create("tile.abs", {producer}, kSpan), flat_type);
    if (control == Control::Branch) {
      auto then_body =
          std::make_shared<ir::ControlFlowBody>(std::vector{body.back()}, std::vector<ir::ExprPtr>{}, kSpan);
      auto else_body = std::make_shared<ir::ControlFlowBody>(std::vector<ir::StmtPtr>{},
                                                             std::vector<ir::ExprPtr>{}, kSpan);
      body.back() = std::make_shared<ir::IfStmt>(std::make_shared<ir::ConstBool>(true, kSpan), then_body,
                                                 else_body, std::vector<ir::VarPtr>{}, kSpan);
    }
    if (trips != 1) body = {WrapLayoutLoop(std::move(body), 0, trips, 1)};
    body.push_back(std::make_shared<ir::ReturnStmt>(std::vector<ir::ExprPtr>{}, kSpan));
    const auto function = std::make_shared<ir::Function>(
        "owned_copy", std::vector{gm}, std::vector{ir::ParamDirection::In}, std::vector<ir::TypePtr>{},
        std::make_shared<ir::SeqStmts>(std::move(body), kSpan), kSpan, ir::FunctionType::InCore);
    const auto program = std::make_shared<ir::Program>(std::vector{ir::FunctionPtr(function)}, "copy", kSpan);
    auto graph = al::AnalyzeLayout(program);
    const auto value = FindValue(graph, producer);
    const auto first_value = FindValue(graph, first);
    const auto second_value = FindValue(graph, second);
    const auto first_site = graph.tensors[first_value].defined_at;
    const auto second_site = graph.tensors[second_value].defined_at;
    if (control == Control::Stale || control == Control::Partial) {
      auto& reader = graph.sites[second_site];
      for (auto& use : reader.uses) {
        if (use.tensor != value) continue;
        if (control == Control::Stale) use.observed.data = graph.tensors[value].defined_at + 1;
        if (control == Control::Partial) use.initialized = false;
      }
    }

    if (control == Control::DescriptorWrite || control == Control::Branch) {
      const auto reader_site = control == Control::DescriptorWrite
                                   ? second_site
                                   : graph.tensors[FindValue(graph, last)].defined_at;
      const auto expected = control == Control::DescriptorWrite ? al::PlacementFailure::Descriptor
                                                                : al::PlacementFailure::Boundary;
      const auto& uses = graph.sites[reader_site].uses;
      size_t rejected = 0;
      for (size_t i = 0; i < uses.size(); ++i) {
        if (uses[i].tensor != value) continue;
        assert(graph.CheckPlacement(value, graph.tensors[value].defined_at, {reader_site, i}) == expected);
        ++rejected;
      }
      assert(rejected == (control == Control::DescriptorWrite ? 2 : 1));
    }

    size_t conversion_requests = 0;
    const auto can_lower = [&](const ir::CallPtr& call, const bl::ExecutionContext&) {
      const auto is = [&](size_t slot, const auto& layout) {
        return la::HasLayout(call->args_.at(slot)->GetType(), layout);
      };
      if (ir::IsOp(call, "tile.mul"))
        return is(0, flat) && is(1, flat) && la::HasLayout(call->GetType(), packed);
      if (!la::HasLayout(call->GetType(), flat)) return false;
      if (ir::IsOp(call, "tile.sub")) return is(1, packed) && (is(0, flat) || is(0, packed));
      if (ir::IsOp(call, "tile.add")) return (is(0, flat) && is(1, flat)) || (is(0, packed) && is(1, packed));
      return ir::IsOp(call, "tile.abs") && is(0, packed);
    };
    class VerifyConfiguredCalls final : public ir::IRVisitor {
     public:
      VerifyConfiguredCalls(const std::vector<ir::VarPtr>& accepted,
                            std::function<bool(const ir::CallPtr&, const bl::ExecutionContext&)> matches)
          : matches_(std::move(matches)) {
        for (const auto& result : accepted) pending_.insert(result.get());
      }

      bool AllMatched() const { return valid_ && pending_.empty(); }

     private:
      void VisitStmt_(const ir::AssignStmtPtr& assignment) override {
        if (pending_.erase(assignment->var_.get())) {
          const auto call = ir::As<ir::Call>(assignment->value_);
          valid_ &= call && matches_(call, {ir::FunctionType::InCore});
        }
        ir::IRVisitor::VisitStmt_(assignment);
      }

      const std::function<bool(const ir::CallPtr&, const bl::ExecutionContext&)> matches_;
      std::unordered_set<const ir::Var*> pending_;
      bool valid_ = true;
    };
    const backend::LayoutImplementation provider{
        [&](const auto&, const ir::VarPtr& var, const bl::OperationFacts& facts) {
          if (var == input) return bl::OperationDescription{{{bytes}, bl::kNoExtraWorkspace, true}, {}};
          if (!facts.access || (var == last && control == Control::Fixed)) return bl::OperationDescription{};
          std::vector<bl::InputPort> inputs(facts.inputs.size(), {flat, true, {}});
          const bl::Work ordinary{
              bl::WorkKind::Pointwise, {}, {}, bl::Lowering::KeepOriginal, bl::Estimate{0, 8}};
          auto baseline = MakeRecipe(ordinary, bytes);
          const bool borrowed =
              var == producer && (control == Control::Borrowed || control == Control::BorrowedProved);
          if (borrowed) {
            baseline.output = {std::nullopt, true};
            if (control == Control::BorrowedProved) baseline.preserved_external_result = producer;
          }
          bl::OperationDescription desc{{baseline.output, bl::kNoExtraWorkspace, true},
                                        {{inputs, flat, baseline, true, {}}}};
          if (borrowed) return desc;
          if (control == Control::Borrowed || control == Control::BorrowedProved) {
            for (auto& port : inputs) port = {packed, false, std::vector{flat, packed}};
          } else if (var == first || var == second) {
            // These ordinary readers are also available on the result of a
            // reverse copy when the target can provide that conversion.
            const bool native = control == Control::Native;
            const auto sources =
                control == Control::Selective ? std::vector{packed} : std::vector{flat, packed};
            const bl::InputPort reverse{flat, false, sources};
            inputs[0] = native ? bl::InputPort{packed, true, {}} : reverse;
            inputs[1] = native || var == first ? bl::InputPort{packed, true, {}} : reverse;
            if (control == Control::Swapped && var == first) std::swap(inputs[0], inputs[1]);
          } else if (var == last) {
            inputs[0] = {packed, true, {}};
          }
          for (auto& input_port : inputs) {
            if (input_port.layout == packed) input_port.owned_bytes = bytes;
          }
          bl::Work configured{bl::WorkKind::Pointwise, {}, {}, bl::Lowering::Configured, bl::Estimate{0, 1}};
          configured.configured_result = var == producer ? packed_type : flat_type;
          const auto output = var == producer ? packed : flat;
          desc.offers.push_back({inputs, output, MakeRecipe(configured, bytes), false, {}});
          if (var == producer && control == Control::Ambiguous) {
            auto alternative = ir::MutableCopy(packed_type);
            alternative->tile_view_->start_offset = ir::MakeIndexConst(0, kSpan);
            assert(!ir::structural_equal(alternative, packed_type));
            configured.configured_result = alternative;
            desc.offers.push_back({inputs, output, MakeRecipe(configured, bytes), false, {}});
          }
          return desc;
        },
        [&](const bl::TensorFacts& declared, const auto& from, const auto& to,
            const bl::PlacementFacts& facts) -> std::optional<bl::Recipe> {
          const bool forward = control == Control::Borrowed || control == Control::BorrowedProved;
          if (forward ? !(from == flat && to == packed) : !(from == packed && to == flat)) return {};
          ++conversion_requests;
          assert(declared.declared == flat && facts.source_storage && !facts.source_storage->alias_argument);
          if (forward) {
            assert(facts.source_storage->borrowed && !facts.source_storage->bytes &&
                   ir::structural_equal(facts.source->GetType(), flat_type));
          } else {
            assert(facts.source_storage->bytes == bytes && !facts.source_storage->borrowed &&
                   ir::structural_equal(facts.source->GetType(), packed_type));
          }
          const auto move = registry.Create(
              "tile.move", {facts.source},
              {{"target_memory", vec}, {"blayout", to.block}, {"slayout", to.scatter}}, kSpan);
          bl::Work conversion{bl::WorkKind::Repack, {}, {}, bl::Lowering::Explicit, bl::Estimate{0, 3}};
          conversion.call_template = move;
          return MakeRecipe(conversion, bytes);
        },
        can_lower,
        [&](const auto& rebuilt, const auto& selected) -> std::optional<std::vector<bool>> {
          VerifyConfiguredCalls confirm(selected, can_lower);
          confirm.VisitProgram(rebuilt);
          if (!confirm.AllMatched()) return std::nullopt;
          return std::vector<bool>(selected.size(), true);
        }};
    const IndependentLayoutBackend target(provider);
    const auto instance = al::BuildLayoutInstance(std::move(graph), target);
    assert(instance.HasExecutableBindings() && instance.Baseline());
    const auto best = al::Solve(instance.Numeric());
    assert(best.Feasible());
    const auto plan = instance.Resolve(best.choices);
    assert(plan.error == al::SolveError::None);
    const auto rewritten = al::MaterializeLayout(instance, plan, target);
    assert(rewritten);

    if (control == Control::Ambiguous) {
      // The NZ producer choices disagree on the descriptor. No reader can
      // demand that representation. The configured flat/flat add remains legal.
      bool selected_flat_add = false;
      for (size_t i = 0; i < instance.Sites().size(); ++i) {
        const auto& operation = instance.Numeric().operations[i];
        for (const auto& choice : operation.choices) {
          for (const auto& demand : choice.inputs) {
            if (demand.value == value) assert(demand.layout == 0);
          }
        }
        if (instance.Sites()[i].site == second_site) {
          selected_flat_add = best.choices[i] != (*instance.Baseline())[i];
        }
      }
      assert(selected_flat_add);
    }
    if (control == Control::Mixed) {
      assert(conversion_requests == 1 && plan.copies.size() == 1);
      const auto& copy = plan.copies.front();
      const auto& binding = instance.Copies()[copy.binding];
      assert(binding.conversion.value == value && binding.recipe.weighted_cycles.front() == 3 * trips);
      assert(plan.tensor_backings[value] != copy.backing && copy.users.size() == 3);
      assert(std::count_if(copy.users.begin(), copy.users.end(),
                           [&](const auto& use) { return use.site == first_site; }) == 1);
      const auto last_read = std::find_if(plan.reads.begin(), plan.reads.end(), [&](const auto& read) {
        return read.use.site == second_site && read.backing == copy.backing;
      });
      assert(last_read != plan.reads.end() &&
             plan.storage[copy.backing].last == plan.events[last_read->event].time);
      // The physical footprint of a shared copy persists at every event
      // through its final reader, including when both uses are in a loop.
      const auto region = plan.storage[copy.backing].region;
      al::MemoryLimit limit{region, vec, 1 << 20};
      auto memory = plan.MemoryRegions({limit}).front();
      const auto sufficient = al::CheckCapacity(memory);
      assert(sufficient.error == al::SolveError::None && sufficient.peak >= bytes);
      limit.bytes = sufficient.peak;
      assert(al::CheckCapacity(plan.MemoryRegions({limit}).front()).error == al::SolveError::None);
      --limit.bytes;
      assert(al::CheckCapacity(plan.MemoryRegions({limit}).front()).error != al::SolveError::None);
      auto inconsistent = plan;
      inconsistent.storage[*plan.tensor_backings[value]].borrowed = true;
      assert(!al::MaterializeLayout(instance, inconsistent, target));
    } else if (control == Control::BorrowedProved) {
      assert(conversion_requests == 1 && plan.copies.size() == 1 && plan.copies.front().users.size() == 5);
      const auto& receipt = plan.storage[*plan.tensor_backings[value]];
      assert(receipt.borrowed && !receipt.bytes && receipt.HasExternalBacking(producer.get()));
      assert(plan.copies.front().backing != *plan.tensor_backings[value]);
    } else if (control == Control::Native) {
      assert(conversion_requests == 0 && plan.copies.empty() && best.choices != *instance.Baseline());
    } else {
      assert(plan.copies.empty());
      const auto& operations = instance.Numeric().operations;
      const auto operation = std::find_if(operations.begin(), operations.end(),
                                          [&](const auto& candidate) { return candidate.output == value; });
      if (operation != operations.end()) {
        assert(operation->choices[best.choices[operation - operations.begin()]].output_layout == 0);
      }
      if (control == Control::Ambiguous || control == Control::Borrowed) assert(conversion_requests == 0);
    }
    ir::PropertyVerifierRegistry::GetInstance().VerifyOrThrow(
        {ir::IRProperty::AssignTypeSymmetry, ir::IRProperty::TileTypeCoherence, ir::IRProperty::UseAfterDef},
        *rewritten);
  }
}

void CheckTypedViewCopyComposition(const ir::ProgramPtr& program, const ir::VarPtr& view_result,
                                   const ir::VarPtr& consumer, const backend::LayoutImplementation& ascend) {
  enum class Conversion { Independent, WrongOperand, Ascend };
  for (const auto conversion : {Conversion::Independent, Conversion::WrongOperand, Conversion::Ascend}) {
    auto provider = ascend;
    provider.DescribeOperation = [&, describe = ascend.DescribeOperation](
                                     const auto& call, const auto& result, const bl::OperationFacts& facts) {
      if (result != consumer) return describe(call, result, facts);
      const auto flat = facts.inputs[0].tensor->declared;
      constexpr uint64_t bytes = 64 * 64 * 2;
      const bl::Work retained{bl::WorkKind::Transfer, {}, {}, bl::Lowering::KeepOriginal, bl::Estimate{0, 2}};
      const auto recipe = MakeRecipe(retained, bytes);
      return bl::OperationDescription{
          {{bytes}, bl::kNoExtraWorkspace, true},
          {{{{flat, true, {}}}, flat, recipe, true, {}}, {{{flat, false, {}}}, flat, recipe, false, {}}}};
    };
    if (conversion != Conversion::Ascend) {
      provider.DescribeConversion = [&, conversion](
                                        const auto&, const auto& from, const auto& to,
                                        const bl::PlacementFacts& placement) -> std::optional<bl::Recipe> {
        if (from.block != ir::TileLayout::col_major || to.block != ir::TileLayout::row_major) return {};
        assert(la::HasLayout(placement.source->GetType(), from));
        // The independent test backend exercises the typed transfer contract.
        // Ascend A5 does not offer this DN-to-ND move.
        const auto& input = conversion == Conversion::WrongOperand ? view_result : placement.source;
        const auto move = ir::OpRegistry::GetInstance().Create(
            "tile.move", {input}, {{"target_memory", to.space}, {"blayout", to.block}}, kSpan);
        bl::Work work{bl::WorkKind::Repack, {}, {}, bl::Lowering::Explicit, bl::Estimate{0, 1}};
        work.call_template = move;
        return MakeRecipe(work, 64 * 64 * 2);
      };
    }
    const IndependentLayoutBackend target(provider);
    const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(program), target);
    const auto best = al::Solve(instance.Numeric());
    assert(instance.Baseline() && best.Feasible());
    const auto selected = instance.Resolve(best.choices);
    assert(selected.error == al::SolveError::None);
    const auto rewritten = al::MaterializeLayout(instance, selected, target);
    assert(rewritten);
    if (conversion != Conversion::Independent) {
      assert(best.choices == *instance.Baseline() && selected.copies.empty() && *rewritten == program);
      continue;
    }

    assert(best.choices != *instance.Baseline() && selected.copies.size() == 1);
    const auto& copy = selected.copies.front();
    const auto& binding = instance.Copies()[copy.binding];
    const auto value = FindValue(instance.Analysis(), view_result);
    assert(binding.conversion.value == value && copy.users.size() == 1 &&
           selected.tensor_backings[value] != copy.backing);
    const auto diagnostics = ir::PropertyVerifierRegistry::GetInstance().VerifyProperties(
        ir::pass::kAutoLayoutProperties.produced, *rewritten);
    assert(std::none_of(diagnostics.begin(), diagnostics.end(), [](const auto& diagnostic) {
      return diagnostic.severity == pypto::DiagnosticSeverity::Error;
    }));
    const auto fn = (*rewritten)->GetFunction("transpose_views");
    const auto stmts = ir::As<ir::SeqStmts>(fn->body_);
    assert(stmts && stmts->stmts_.size() == 6);
    const auto view = ir::As<ir::AssignStmt>(stmts->stmts_[1]);
    const auto moved = ir::As<ir::AssignStmt>(stmts->stmts_[2]);
    const auto read = ir::As<ir::AssignStmt>(stmts->stmts_[3]);
    assert(view && moved && read && read->var_ == consumer);
    assert(ir::IsOp(ir::As<ir::Call>(view->value_), "tile.transpose_view"));
    const auto move_call = ir::As<ir::Call>(moved->value_);
    const auto read_call = ir::As<ir::Call>(read->value_);
    assert(ir::IsOp(move_call, "tile.move") && ir::IsOp(read_call, "tile.move"));
    assert(move_call->args_ == std::vector<ir::ExprPtr>{view->var_} &&
           read_call->args_ == std::vector<ir::ExprPtr>{moved->var_});
    assert(ir::structural_equal(binding.recipe.recipe.actions.front().call_template->args_[0]->GetType(),
                                view->var_->GetType()));
  }
}

void TestAscendTransposeViews() {
  const auto& target = backend::Backend950::Instance();
  const auto provider = backend::MakeAscendLayoutImplementation(target);
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto vec = ir::MemorySpace::Vec;
  const auto dims = [](int64_t rows, int64_t cols) {
    return std::make_shared<ir::MakeTuple>(
        std::vector<ir::ExprPtr>{ir::MakeIndexConst(rows, kSpan), ir::MakeIndexConst(cols, kSpan)}, kSpan);
  };
  enum class Control { None, PinnedReader, ExplicitTemporary, SharedTemporary, Partial, Split, ComposedCopy };
  for (const auto [rows, control] :
       {std::pair{32, Control::None}, std::pair{64, Control::None}, std::pair{64, Control::PinnedReader},
        std::pair{64, Control::ExplicitTemporary}, std::pair{64, Control::SharedTemporary},
        std::pair{64, Control::Partial}, std::pair{64, Control::Split},
        std::pair{64, Control::ComposedCopy}}) {
    const auto gm_type =
        std::make_shared<ir::TensorType>(std::vector<int64_t>{rows, 64}, DataType::BF16, std::nullopt);
    const auto gm = Var("gm", gm_type);
    const auto out = Var("out", gm_type);
    const auto origin = dims(0, 0);
    const auto shape = dims(rows, 64);
    const auto valid = control == Control::Partial ? dims(rows - 1, 64) : shape;
    const auto load =
        registry.Create("tile.load", {gm, origin, shape, valid}, {{"target_memory", vec}}, kSpan);
    const auto input = Var("input", load->GetType());
    std::vector<ir::StmtPtr> body;
    const auto append = [&](const ir::VarPtr& var, const ir::CallPtr& call) {
      body.push_back(std::make_shared<ir::AssignStmt>(var, call, kSpan));
    };
    append(input, load);
    const auto make_scratch = [&](const ir::MakeTuplePtr& extents) {
      const auto create = registry.Create("tile.create", {extents},
                                          {{"dtype", DataType::BF16}, {"target_memory", vec}}, kSpan);
      const auto scratch = Var("scratch", create->GetType());
      append(scratch, create);
      return scratch;
    };
    const auto transpose = [&](const ir::VarPtr& src, const ir::VarPtr& scratch, const char* name) {
      const auto call = registry.Create(
          "tile.transpose", {src, ir::MakeIndexConst(-2, kSpan), ir::MakeIndexConst(-1, kSpan), scratch}, {},
          kSpan);
      const auto inferred = ir::As<ir::TileType>(call->GetType());
      const auto descriptor = std::make_shared<ir::TileType>(inferred->shape_, inferred->dtype_, std::nullopt,
                                                             inferred->tile_view_, vec);
      std::vector<std::pair<std::string, std::any>> attrs;
      if (control != Control::ExplicitTemporary)
        attrs.emplace_back(ir::kCompilerTransposeTemporaryAttr, true);
      const auto var = Var(name, descriptor);
      append(var,
             std::make_shared<ir::Call>(call->op_, call->args_, call->kwargs_, attrs, descriptor, kSpan));
      return var;
    };
    const auto scratch = make_scratch(shape);
    const auto first = transpose(input, scratch, "first");
    if (rows == 32) {
      const auto marked = ir::As<ir::Call>(ir::As<ir::AssignStmt>(body.back())->value_);
      assert(ir::op_predicates::BufferCallAttributes(*marked).empty());
      auto malformed = ir::MutableCopy(marked);
      malformed->attrs_.front().second = false;
      assert(ir::op_predicates::BufferCallAttributes(*malformed).size() == 1);
      malformed->attrs_ = marked->attrs_;
      malformed->attrs_.push_back(marked->attrs_.front());
      assert(ir::op_predicates::BufferCallAttributes(*malformed).size() == 2);
      malformed->attrs_.back() = {"unrelated", true};
      assert(ir::op_predicates::BufferCallAttributes(*malformed).size() == 2);
    }
    if (control == Control::PinnedReader) {
      const auto side = registry.Create("tile.store", {first, origin, out}, kSpan);
      append(Var("side", side->GetType()), side);
    }
    ir::VarPtr second;
    ir::VarPtr second_scratch;
    if (control == Control::ComposedCopy) {
      const auto move = registry.Create("tile.move", {first}, {{"target_memory", vec}}, kSpan);
      second = Var("consumer", move->GetType());
      append(second, move);
    } else {
      second_scratch = control == Control::SharedTemporary ? scratch : make_scratch(dims(64, rows));
      second = transpose(first, second_scratch, "second");
    }
    const auto store = registry.Create("tile.store", {second, origin, out}, kSpan);
    const auto stored = Var("stored", store->GetType());
    append(stored, store);
    body.push_back(std::make_shared<ir::ReturnStmt>(std::vector<ir::ExprPtr>{stored}, kSpan));
    auto fn = std::make_shared<ir::Function>(
        "transpose_views", std::vector{gm, out}, std::vector{ir::ParamDirection::In, ir::ParamDirection::Out},
        std::vector{stored->GetType()}, std::make_shared<ir::SeqStmts>(body, kSpan), kSpan,
        ir::FunctionType::InCore);
    if (control == Control::Split) fn->attrs_.emplace_back("split", static_cast<int>(ir::SplitMode::UpDown));
    const auto program =
        std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{fn}, "transpose_views", kSpan);
    if (control == Control::ComposedCopy) {
      CheckTypedViewCopyComposition(program, first, second, provider);
      continue;
    }
    const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(program), provider, true);
    const auto best = al::Solve(instance.Numeric());
    assert(instance.Baseline() && best.Feasible());
    if (control != Control::None) {
      assert(best.choices == *instance.Baseline());
      if (control == Control::ExplicitTemporary) {
        const auto& graph = instance.Analysis();
        const auto site = graph.tensors[FindValue(graph, first)].defined_at;
        const auto& evidence = instance.SiteEvidence()[site];
        assert(evidence.ordinary && evidence.ordinary->defines_valid_result && evidence.offered == 0 &&
               evidence.priced == 0 && !evidence.scratch_unknown);
        const auto baseline = instance.Resolve(*instance.Baseline());
        const auto input_backing = *baseline.tensor_backings[FindValue(graph, input)];
        const auto output_backing = *baseline.tensor_backings[FindValue(graph, first)];
        const auto scratch_backing = *baseline.tensor_backings[FindValue(graph, scratch)];
        assert(input_backing != output_backing && scratch_backing != output_backing);
        const auto event = std::find_if(baseline.events.begin(), baseline.events.end(),
                                        [&](const auto& candidate) { return candidate.anchor == site; });
        assert(event != baseline.events.end() && event->reads == std::vector{input_backing} &&
               event->workspace == std::vector{scratch_backing});
      }
      continue;
    }
    const auto& graph = instance.Analysis();
    const auto baseline = instance.Resolve(*instance.Baseline());
    const auto selected = instance.Resolve(best.choices);
    assert(selected.error == al::SolveError::None && baseline.error == al::SolveError::None);
    const auto backing = *selected.tensor_backings[FindValue(graph, input)];
    const auto first_id = FindValue(graph, first);
    const auto second_id = FindValue(graph, second);
    assert(selected.tensor_backings[first_id] == backing && selected.tensor_backings[second_id] == backing);
    assert(!selected.tensor_backings[FindValue(graph, scratch)] &&
           !selected.tensor_backings[FindValue(graph, second_scratch)]);
    assert(baseline.tensor_backings[first_id] != baseline.tensor_backings[second_id]);
    assert(best.score.cycles == 0 && baseline.events.size() == selected.events.size());
    size_t aliases = 0;
    for (const auto& event : selected.events) {
      if (event.work == bl::WorkKind::View) {
        ++aliases;
        assert(!event.write && event.reads.empty() && event.workspace.empty());
      }
      if (ir::IsOp(ir::As<ir::Call>(graph.sites[event.anchor].invocation), "tile.store")) {
        assert(event.reads == std::vector{backing} && selected.storage[backing].last == event.time);
      }
    }
    assert(aliases == 2);
    const auto rewritten = al::MaterializeLayout(instance, selected, target);
    assert(rewritten);
    const auto kernel = (*rewritten)->GetFunction("transpose_views");
    std::vector<ir::CallPtr> views;
    for (const auto& stmt : ir::As<ir::SeqStmts>(kernel->body_)->stmts_) {
      const auto assign = ir::As<ir::AssignStmt>(stmt);
      const auto call = assign ? ir::As<ir::Call>(assign->value_) : nullptr;
      if (ir::IsOp(call, "tile.transpose_view")) views.push_back(call);
      assert(!ir::IsOp(call, "tile.transpose") && !ir::IsOp(call, "tile.create"));
    }
    assert(views.size() == 2);
    const auto intermediate = ir::As<ir::TileType>(views[0]->GetType());
    const auto final = ir::As<ir::TileType>(views[1]->GetType());
    const auto& first_access = *graph.sites[graph.tensors[first_id].defined_at].access;
    const auto& second_access = *graph.sites[graph.tensors[second_id].defined_at].access;
    assert(ir::ProvesTypedView(first_access, ir::As<ir::TileType>(input->GetType()), intermediate));
    assert(ir::ProvesTypedView(second_access, intermediate, final));
    auto invalid = ir::MutableCopy(intermediate);
    invalid->tile_view_->stride = {ir::MakeIndexConst(1, kSpan), ir::MakeIndexConst(rows + 1, kSpan)};
    assert(!ir::ProvesTypedView(second_access, invalid, final));
  }
}

void TestAscendLayoutImplementation() {
  const auto& a5 = backend::Backend950::Instance();
  const auto& a2a3 = backend::Backend910::Instance();
  for (int64_t size : {32, 64}) {
    const auto fixture = MakeLoadedFixture(LoadCase::Ordinary, size);
    CheckAscendFanout(a5, fixture, size, true);
    CheckAscendFanout(
        a2a3, MakeLoadedFixture(LoadCase::Ordinary, size, ir::SplitMode::None, "tile.mul", DataType::FP16),
        size, false);
    CheckAscendFanout(a5, MakeLoadedFixture(LoadCase::Packed, size), size, false);
  }
  for (const auto* spelling : {"tile.add", "tile.col_expand_mul", "tile.col_expand_add"}) {
    const auto alternative = MakeLoadedFixture(LoadCase::Ordinary, 32, ir::SplitMode::None, spelling);
    CheckAscendFanout(a5, alternative, 32, true);
    CheckAscendFanout(
        a2a3, MakeLoadedFixture(LoadCase::Ordinary, 32, ir::SplitMode::None, spelling, DataType::FP16), 32,
        false);
  }

  const auto fixture = MakeLoadedFixture();
  const auto unchanged = [&](const al::LayoutInstance& instance) {
    assert(instance.Analysis().program == fixture.program && !instance.Baseline() &&
           instance.Sites().empty());
  };
  unchanged(al::BuildLayoutInstance(al::AnalyzeLayout(fixture.program), BackendWithoutLayout{}));
  backend::BackendConfig::ResetForTesting();
  unchanged(al::BuildLayoutInstance(al::AnalyzeLayout(fixture.program)));
  backend::BackendConfig::SetBackendType(backend::BackendType::Ascend950);
  unchanged(al::BuildLayoutInstance(al::AnalyzeLayout(fixture.program)));
  backend::BackendConfig::ResetForTesting();
  ir::PassContext context({});
  context.EnterContext();
  unchanged(al::BuildLayoutInstance(al::AnalyzeLayout(fixture.program)));
  backend::BackendConfig::SetBackendType(backend::BackendType::Ascend950);
  const auto configured = al::BuildLayoutInstance(al::AnalyzeLayout(fixture.program));
  context.ExitContext();
  backend::BackendConfig::ResetForTesting();
  assert(configured.Baseline());
  const auto frozen = configured.Resolve(*configured.Baseline());
  assert(std::count_if(frozen.events.begin(), frozen.events.end(),
                       [](const auto& event) { return event.work == al::WorkKind::Repack; }) == 2);

  for (const auto& unsupported : {MakeLoadedFixture(LoadCase::TPop), MakeLoadedFixture(LoadCase::Unknown),
                                  MakeLoadedFixture(LoadCase::Clamped),
                                  MakeLoadedFixture(LoadCase::Ordinary, 32, ir::SplitMode::UpDown)}) {
    for (const auto* target : std::array<const backend::Backend*, 2>{&a5, &a2a3}) {
      const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(unsupported.program), *target);
      assert(instance.Baseline() && instance.Sites().empty());
      const auto selected = instance.Resolve(*instance.Baseline());
      assert(selected.error == al::SolveError::None && selected.unknown_scratch.size() == 1);
      const auto& graph = instance.Analysis();
      const auto region = graph.sites[graph.tensors[FindValue(graph, unsupported.product)].defined_at].region;
      assert(
          Capacity(selected, region, ir::MemorySpace::Vec, target->GetMemSize(ir::MemorySpace::Vec)).error ==
          al::SolveError::InvalidLifetime);
    }
  }
  const auto packed = MakeLoadedFixture(LoadCase::Packed);
  const auto packed_910 = al::BuildLayoutInstance(al::AnalyzeLayout(packed.program), a2a3);
  assert(packed_910.Baseline() && packed_910.Sites().empty());
}

template <class Callback>
void EachAssignment(const al::Problem& problem, Callback callback) {
  al::Assignment choices(problem.operations.size());
  const auto enumerate = [&](const auto& self, size_t op) -> void {
    if (op == choices.size()) {
      callback(choices);
      return;
    }
    for (size_t i = 0; i < problem.operations[op].choices.size(); ++i) {
      choices[op] = static_cast<uint16_t>(i);
      self(self, op + 1);
    }
  };
  enumerate(enumerate, 0);
}

al::LayoutSolverResult Force(const al::Problem& problem, const al::Assignment& selected) {
  auto forced = problem;
  for (size_t op = 0; op < selected.size(); ++op) {
    auto choice = forced.operations[op].choices.at(selected[op]);
    forced.operations[op].choices = {std::move(choice)};
  }
  return al::Solve(forced, al::Algorithm::Treewidth);
}

bool Deferred(const Scenario& scenario, const TargetOptions& options, const Plan& plan) {
  return std::any_of(plan.actions.begin(), plan.actions.end(), [&](const Action& action) {
    if (scenario.limit == Limit::Selective && !scenario.flat_side_read) {
      // The numerical factor has a single source matrix. The first reader
      // cannot selectively reject padded-to-plain while keeping flat-to-plain.
      if (action.write == Mat(0) && action.read == Shared(Plain)) return true;
    }
    return options.unknown_price && action.kind == ActionKind::Pack && action.write == Shared(Plain) &&
           action.read == Producer(Flat);
  });
}

void CheckPhysicalCapacity(const Fixture& fixture, const Plan& physical, const al::SelectedPlan& selected) {
  const auto& shape = fixture.geometry;
  // Both external tiles are live through the writer, and are dead before
  // any optional pack or reader. Their allocations are outside P2.0's ledger.
  const auto external = static_cast<uint64_t>((shape.rows + 1) * shape.columns * 2);
  const auto vec =
      std::max(physical.vec.front() + external, *std::max_element(physical.vec.begin(), physical.vec.end()));
  const auto mat = *std::max_element(physical.mat.begin(), physical.mat.end());
  for (auto [space, peak] : {std::pair{ir::MemorySpace::Vec, vec}, std::pair{ir::MemorySpace::Mat, mat}}) {
    const auto at_peak = Capacity(selected, 0, space, peak);
    const auto below = Capacity(selected, 0, space, peak - 1);
    assert(at_peak.error == al::SolveError::None && at_peak.peak == peak);
    assert(below.error == al::SolveError::Capacity || below.error == al::SolveError::FixedCapacity);
    assert(below.peak == peak);
  }
}

void CheckBuilderOracle(const std::string& name, const Scenario& scenario, TargetOptions options,
                        const std::string& arithmetic = "tile.mul") {
  const auto fixture = MakeFixture(scenario.flat_side_read, false, false, scenario.pinned_producer,
                                   arithmetic, false, "fanout", scenario.geometry);
  auto graph = al::AnalyzeLayout(fixture.program);
  graph.regions.front().executions = scenario.executions;
  options.pitches = scenario.pitches.size();
  options.pack = scenario.plain_pack;
  const auto selective_site = graph.tensors[FindValue(graph, fixture.outputs[0])].defined_at;
  if (scenario.limit == Limit::Selective) {
    options.selective_reader = fixture.outputs[0];
    options.private_baseline = true;
  }
  options.forbid_identity = scenario.limit == Limit::PlainIdentity;
  const auto instance = al::BuildLayoutCostModelForTesting(std::move(graph), SyntheticTarget(options));
  const auto& problem = instance.Numeric();
  assert(instance.Baseline() && problem.operations.size() == 1 + scenario.geometry.readers);
  const auto baseline = instance.Resolve(*instance.Baseline());
  const auto baseline_physical = PhysicalFanout(instance, baseline, fixture);
  const auto baseline_expected =
      WriterPrice(scenario, Flat) + scenario.geometry.readers * TransferPrice(scenario) +
      (options.private_baseline ? scenario.geometry.readers * PrivatePrice(scenario, Plain)
                                : SharedPrice(scenario, Flat, Plain));
  assert(std::abs(Cost(baseline_physical) - baseline_expected) < 1e-9);

  auto expected = PhysicalPlans(scenario, PhysicalRows(scenario));
  const auto size = expected.size();
  expected.erase(std::remove_if(expected.begin(), expected.end(),
                                [&](const Plan& plan) { return Deferred(scenario, options, plan); }),
                 expected.end());
  if (expected.size() != size) {
    const auto value = FindValue(instance.Analysis(), fixture.x);
    const auto identified = [&](const al::BuildDiagnostic& diagnostic) {
      if (!diagnostic.conversion || diagnostic.conversion->value != value) return false;
      const auto copy = *diagnostic.conversion;
      if (PitchOf(*instance.Layouts(value)[copy.target]) != Plain) return false;
      if (options.unknown_price) {
        return diagnostic.issue == al::BuildIssue::Price &&
               PitchOf(*instance.Layouts(value)[copy.source]) == Flat;
      }
      return diagnostic.issue == al::BuildIssue::SelectiveSharing && diagnostic.use &&
             diagnostic.use->site == selective_site &&
             PitchOf(*instance.Layouts(value)[copy.source]) == Padded;
    };
    assert(std::any_of(instance.Diagnostics().begin(), instance.Diagnostics().end(), identified));
  }
  assert(Contains(expected, baseline_physical));

  std::vector<Plan> seen;
  EachAssignment(problem, [&](const al::Assignment& assignment) {
    const auto legal = Force(problem, assignment);
    const auto selected = instance.Resolve(assignment);
    assert(legal.error == al::SolveError::None &&
           legal.Feasible() == (selected.error == al::SolveError::None));
    if (!legal.Feasible()) return;
    auto projection = PhysicalFanout(instance, selected, fixture);
    assert(Contains(expected, projection));
    assert(std::abs(Cost(projection) - legal.score.cycles) < 1e-9);
    CheckPhysicalCapacity(fixture, projection, selected);
    if (!Contains(seen, projection)) seen.push_back(std::move(projection));
  });
  for (const auto& plan : expected) assert(Contains(seen, plan));
  const auto best = std::min_element(expected.begin(), expected.end(),
                                     [](const Plan& a, const Plan& b) { return Cost(a) < Cost(b); });
  assert(best != expected.end());
  const auto solved = al::Solve(problem, al::Algorithm::Treewidth);
  assert(solved.Feasible() && std::abs(solved.score.cycles - Cost(*best)) < 1e-9);
  std::cout << "oracle " << name << " plans=" << seen.size() << " deferred=" << size - expected.size()
            << " optimum=" << solved.score.cycles << " baseline=" << baseline_expected << '\n';
}

void TestBuilderOracle() {
  CheckBuilderOracle("plain expensive", {{Plain}, 6}, {});
  CheckBuilderOracle("plain cheap", {{Plain}, 3}, {});
  CheckBuilderOracle("two pitches", {}, {});
  CheckBuilderOracle("native alias side read", {{Plain, Padded}, 6, true}, {});
  Scenario wide{{Plain, Padded}, 5, false, Limit::None, {16, 48, 3, true}, 2};
  CheckBuilderOracle("wide reversed explicit multiply", wide, {}, "tile.col_expand_mul");
  const Scenario narrow{{Plain, Padded}, 8, false, Limit::None, {48, 16, 1, false}, 3};
  CheckBuilderOracle(
      "narrow pinned producer",
      {narrow.pitches, narrow.plain_pack, false, narrow.limit, narrow.geometry, narrow.executions, true}, {});
  TargetOptions addition;
  addition.support_add = true;
  const Scenario tail{{Plain, Padded}, 4.5, false, Limit::None, {32, 48, 2, true, 23, 41}};
  CheckBuilderOracle("masked add", tail, addition, "tile.add");
  CheckBuilderOracle("masked explicit add", tail, addition, "tile.col_expand_add");
  CheckBuilderOracle("selective sharing", {{Plain, Padded}, 6, false, Limit::Selective}, {});
  CheckBuilderOracle("selective sharing with native side", {{Plain, Padded}, 6, true, Limit::Selective}, {});
  CheckBuilderOracle("forbidden plain identity", {{Plain, Padded}, 6, false, Limit::PlainIdentity}, {});
  TargetOptions unpriced;
  unpriced.private_baseline = true;
  unpriced.unknown_price = true;
  CheckBuilderOracle("unpriced plain pack", {}, unpriced);
}

void TestReencodedModes() {
  struct Mode {
    const char* name;
    al::Algorithm algorithm;
    al::LayoutSolverConfig limits;
  };
  al::LayoutSolverConfig fallback;
  fallback.max_treewidth = 0;
  const std::array modes{Mode{"auto", al::Algorithm::Auto, {}},
                         Mode{"treewidth", al::Algorithm::Treewidth, {}},
                         Mode{"fallback", al::Algorithm::Auto, fallback},
                         Mode{"greedy", al::Algorithm::Greedy, {}}, Mode{"fm", al::Algorithm::GreedyFM, {}}};
  for (double pack : {6.0, 3.0}) {
    const Scenario scenario{{Plain}, pack};
    const auto rows = PhysicalRows(scenario);
    const auto expanded = Encode(scenario, rows, false);
    const auto compact = Encode(scenario, rows, true);
    const auto oracle = PhysicalPlans(scenario, rows);
    const auto fixture = MakeFixture();
    const auto instance =
        al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(fixture.program), SyntheticTarget({1, pack}));
    al::Assignment explicit_baseline{0};
    for (const auto& reader : expanded.bindings) {
      const auto choice = std::find_if(reader.begin(), reader.end(), [](const ReaderRow& row) {
        return row.source == Flat && row.pitch == Plain && row.route == Route::Shared;
      });
      assert(choice != reader.end());
      explicit_baseline.push_back(static_cast<uint16_t>(choice - reader.begin()));
    }
    const al::Assignment ordinary_baseline{0, 0, 0};
    const double optimum = std::min(14 + pack, 18.0);
    for (const auto& mode : modes) {
      const auto explicit_result =
          al::Solve(expanded.problem, mode.algorithm, mode.limits, explicit_baseline);
      const auto compact_result = al::Solve(compact.problem, mode.algorithm, mode.limits, ordinary_baseline);
      const auto built_result =
          al::Solve(instance.Numeric(), mode.algorithm, mode.limits, instance.Baseline());
      const auto report = [&](const char* encoding, const al::LayoutSolverResult& result) {
        std::cout << "solver pack=" << pack << " encoding=" << encoding << " mode=" << mode.name
                  << " cycles=" << result.score.cycles << " violations=" << result.score.violations
                  << " evaluations=" << result.stats.evaluated_moves
                  << " termination=" << result.stats.termination_reason << '\n';
        assert(result.Feasible() && result.score.cycles >= optimum);
        if (mode.algorithm == al::Algorithm::Treewidth ||
            (mode.algorithm == al::Algorithm::Auto && mode.limits.max_treewidth != 0)) {
          assert(std::abs(result.score.cycles - optimum) < 1e-9);
        }
      };
      report("expanded", explicit_result);
      report("compact-control", compact_result);
      report("builder", built_result);
      const auto explicit_plan = Decode(expanded, explicit_result.choices);
      const auto compact_plan = Decode(compact, compact_result.choices);
      const auto built_plan = PhysicalFanout(instance, instance.Resolve(built_result.choices), fixture);
      assert(explicit_plan && Contains(oracle, *explicit_plan) &&
             Cost(*explicit_plan) == explicit_result.score.cycles);
      assert(compact_plan && Contains(oracle, *compact_plan) &&
             Cost(*compact_plan) == compact_result.score.cycles);
      assert(Contains(oracle, built_plan) && Cost(built_plan) == built_result.score.cycles);
      if (pack == 6 && mode.algorithm == al::Algorithm::Greedy) {
        // Expanded native rows require a simultaneous producer/reader flip.
        // The direct writer can improve an ordinary demand without that flip.
        assert(explicit_result.score.cycles == 20 && built_result.score.cycles == 18);
      }
    }
  }
}

void TestHighFanoutCounts() {
  constexpr size_t readers = 256;
  const auto fixture =
      MakeFixture(false, false, false, false, "tile.mul", false, "fanout", {32, 32, readers});
  const auto graph = al::AnalyzeLayout(fixture.program);
  assert(graph.sites.size() == readers + 3 && graph.tensors.size() == readers + 3);
  const auto x = FindValue(graph, fixture.x);
  assert(graph.tensors[x].users.size() == readers);
  size_t occurrences = 0;
  for (const auto& site : graph.sites) occurrences += site.uses.size();
  assert(occurrences == 2 * readers + 2);
  size_t offer_queries = 0;
  size_t copy_queries = 0;
  const auto fixture_target = SyntheticTarget({});
  const auto instance = [&] {
    const backend::LayoutImplementation counted{
        [&](const auto& call, const auto& result, const auto& facts) {
          ++offer_queries;
          return fixture_target.DescribeOperation(call, result, facts);
        },
        [&](const auto& tensor, const auto& from, const auto& to, const auto& placement) {
          ++copy_queries;
          return fixture_target.DescribeConversion(tensor, from, to, placement);
        }};
    return al::BuildLayoutCostModelForTesting(graph, counted);
  }();
  assert(instance.Baseline() && instance.Copies().size() == 2);
  // Two flat-to-NZ candidates and two unsupported cross-pitch candidates
  // reach the target once each, regardless of the number of readers.
  assert(offer_queries == readers + 1 && copy_queries == 4);
  const auto selected = instance.Resolve(*instance.Baseline());
  assert(selected.error == al::SolveError::None && selected.copies.size() == 1);
  assert(selected.copies.front().users.size() == readers && selected.reads.size() == occurrences);
  assert(offer_queries == readers + 1 && copy_queries == 4);
  std::cout << "fanout readers=" << readers << " sites=" << graph.sites.size() << " uses=" << occurrences
            << " implementations=" << offer_queries << " conversions=" << copy_queries
            << " resolved_copy_users=" << selected.copies.front().users.size() << '\n';
}

void TestSingleRepresentationOnBuiltPorts() {
  const auto fixture = MakeFixture();
  const auto instance =
      al::BuildLayoutCostModelForTesting(al::AnalyzeLayout(fixture.program), SyntheticTarget({}));
  auto restricted = instance.Numeric();
  restricted.values[FindValue(instance.Analysis(), fixture.x)].single_representation = true;
  const Scenario scenario;
  auto expected = PhysicalPlans(scenario, PhysicalRows(scenario));
  expected.erase(std::remove_if(expected.begin(), expected.end(),
                                [](const Plan& plan) {
                                  uint64_t requested = 0;
                                  for (const auto& action : plan.actions) {
                                    if (action.kind != ActionKind::Transfer) continue;
                                    const auto [kind, pitch, reader] = *action.read;
                                    requested |= Bit(kind == StorageKind::Private ? Flat : pitch);
                                  }
                                  return (requested & (requested - 1)) != 0;
                                }),
                 expected.end());

  // Both ordinary readers request one execution pitch, even when supplied
  // by a flat producer. The expanded control's extra native demand makes
  // that same physical plan unrepresentable under its single-layout factor.
  const auto baseline = Force(restricted, *instance.Baseline());
  assert(baseline.Feasible() && baseline.score.cycles == 20);
  std::vector<Plan> seen;
  EachAssignment(restricted, [&](const al::Assignment& assignment) {
    if (!Force(restricted, assignment).Feasible()) return;
    auto plan = PhysicalFanout(instance, instance.Resolve(assignment), fixture);
    assert(Contains(expected, plan));
    if (!Contains(seen, plan)) seen.push_back(std::move(plan));
  });
  for (const auto& plan : expected) assert(Contains(seen, plan));
}

}  // namespace

int RunAutoLayoutCoverage(int argc, char** argv);

int main(int argc, char** argv) {
  if (argc > 1) return RunAutoLayoutCoverage(argc, argv);
  TestFanout();
  TestCounterexamples();
  TestLoadedFanoutEvidence();
  TestBuildFanout();
  TestBuildLegality();
  TestRecipeEvidence();
  TestPhysicalWriteEvidence();
  TestPointwiseCostModelUsesOrderedAccessWithoutArithmetic();
  TestSourceSelectiveBuild();
  TestLateBoundaryIsLocal();
  TestResolvedPhysicalFanout();
  TestAutomaticC2VReserve();
  TestResolvedCapacity();
  TestEqualPeaksAtDifferentEvents();
  TestUnknownCapacityAndMalformedRecipes();
  TestOrdinaryStorageEvidence();
  TestFixedCallsUseOnlyOrdinaryEvidence();
  TestAscendLayoutImplementation();
  TestA5FlatTransferGeometry();
  TestAscendNestedStaticFanout();
  TestAscendMixedRegions();
  TestAscendRetainedLoadAndCast();
  TestAscendShortPointwiseResults();
  TestDefaultUnaryOffersRequireBackendEvidence();
  TestAscendStagedCastStorage();
  TestAscendDeferredDeclaredAllocation();
  TestAscendPhysicalFallbackLineage();
  TestAscendExtractWorkspaceScope();
  TestAscendCapturedReceiptCapacity();
  TestAscendDirectFlatTransfer();
  TestAscendFixedUnaryAndMatLoad();
  TestAscendFixedUnaryReadBounds();
  TestAscendFixedScalarProducer();
  TestAscendAuditedProducerChains();
  TestAscendFixedWorkspace();
  TestFixedCrossingMemory();
  TestAscendRecipePricing();
  TestRegisteredPointwiseBaselinePrice();
  TestFixedLoadPointwiseComposition();
  TestAscendSharedPacks();
  TestExecutableRecipeAdmission();
  TestAscendDirectWriter();
  TestAscendCubeDelivery();
  TestAscendRealProviderOracle();
  TestAscendProviderFanoutAndConfiguredOffers();
  TestIndependentLayoutBackend();
  TestCheckedStoreBoundary();
  TestNativeDnStoreWithoutTranspose();
  TestRowReductionBackendEvidence();
  TestReceiptReadersCompose();
  TestStoreRepairRecovery();
  TestExternalDescriptorReservation();
  TestOwnedMoveConfiguration();
  TestConfiguredBatchRecovery();
  TestMixedOperandEqualCostChoices();
  TestComposedAdapterRecipes();
  TestSelectableViewStorage();
  TestAscendTransposeViews();
  TestOwnedConfiguredComposition();
  TestConfiguredReaderOccurrences();
  TestBuilderOracle();
  TestReencodedModes();
  TestHighFanoutCounts();
  TestSingleRepresentationOnBuiltPorts();
}
