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
#include <vector>

#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "src/ir/transforms/auto_layout/capacity.h"
#include "src/ir/transforms/auto_layout/instance.h"
#include "src/ir/transforms/auto_layout/problem.h"
#include "src/ir/transforms/auto_layout/solver.h"

namespace al = pypto::ir::auto_layout;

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

struct TargetOptions {
  size_t pitches = 2;
  double pack = 6;
  al::SiteId selective_reader = 0;
  bool private_baseline = false;
  bool unknown_price = false;
  bool copy_padding_as_bytes = false;
  bool forbid_identity = false;
  bool require_disjoint = false;
  bool no_private_storage = false;
  al::SiteId identity_rejected_reader = 0;
  al::SiteId fallback_reader = 0;
  al::SiteId decline_padded_at = 0;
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
  return {{std::move(work)}, output_bytes, std::vector<al::Temporary>{}};
}

al::LayoutTarget SyntheticTarget(TargetOptions options) {
  return {
      [options](const al::SiteAccess& access, const al::SiteFacts& facts) {
        std::vector<al::Offer> offers;
        const auto elements = ElementCount(facts.output);
        const auto declared = facts.output.declared;
        const auto output_bytes = AllocationBytes(facts.output, declared);
        if (const auto* pointwise = std::get_if<al::PointwiseSiteAccess>(&access)) {
          if (pointwise->scalar_op != ir::ObjectKind::Mul &&
              !(options.support_add && pointwise->scalar_op == ir::ObjectKind::Add)) {
            return offers;
          }
          std::vector<al::InputPort> inputs;
          for (const auto& arg : facts.inputs) inputs.push_back({arg.declared, true, std::nullopt});
          offers.push_back({inputs,
                            declared,
                            MakeRecipe({al::WorkKind::Pointwise, elements, TraversalRuns(facts.output, false),
                                        0, 0, std::nullopt, std::nullopt, pointwise->scalar_op},
                                       output_bytes),
                            true,
                            {}});
          for (size_t pitch = 0; pitch < options.pitches; ++pitch) {
            const auto out = Nz(facts.output, pitch == 1);
            auto recipe = MakeRecipe({al::WorkKind::Pointwise, elements, TraversalRuns(facts.output, true), 0,
                                      out.pitch_bytes, std::nullopt, std::nullopt, pointwise->scalar_op},
                                     AllocationBytes(facts.output, out));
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

        const auto& input = facts.inputs.at(0);
        for (size_t pitch = 0; pitch < options.pitches; ++pitch) {
          const bool fallback = facts.site == options.fallback_reader;
          if (fallback && pitch == 0) continue;
          const auto required = Nz(input, pitch == 1);
          const bool byte_copy =
              (pitch == 0 && facts.output.shape == facts.output.valid) || options.copy_padding_as_bytes;
          const al::Work transfer{byte_copy ? al::WorkKind::ByteCopy : al::WorkKind::Transfer,
                                  elements,
                                  TraversalRuns(facts.output, true),
                                  required.pitch_bytes,
                                  declared.pitch_bytes,
                                  {},
                                  {},
                                  {}};
          al::InputPort ordinary{required, false, std::nullopt};
          if (pitch == 0 && (facts.site == options.selective_reader || options.forbid_identity)) {
            ordinary.sources = {input.declared};
            if (!options.forbid_identity) ordinary.sources->push_back(required);
          }
          offers.push_back({{ordinary},
                            declared,
                            MakeRecipe(transfer, output_bytes),
                            fallback || (pitch == 0 && !options.private_baseline),
                            {}});
          if (fallback || facts.site == options.identity_rejected_reader) continue;

          al::Recipe local{{{al::WorkKind::Repack,
                             elements,
                             TraversalRuns(input, true),
                             0,
                             required.pitch_bytes,
                             0,
                             required,
                             {}},
                            transfer},
                           output_bytes,
                           std::vector<al::Temporary>{}};
          if (!options.no_private_storage) {
            local.temporaries->push_back({required.space, AllocationBytes(input, required), 0, 1, 0});
          }
          if (options.private_scratch) {
            local.temporaries->push_back(
                {required.space, options.private_scratch, 0, 0,
                 options.bad_adapter_marker ? std::optional<size_t>{42} : std::nullopt});
          }
          offers.push_back({{{input.declared, true, {}}},
                            declared,
                            std::move(local),
                            pitch == 0 && options.private_baseline,
                            {}});
        }
        if (facts.site == options.identity_rejected_reader) {
          // The flat transfer variant only accepts bytes unpacked from NZ.
          const auto recipe = MakeRecipe(
              {al::WorkKind::Transfer, elements, TraversalRuns(facts.output, true), 0, 0, {}, {}, {}},
              output_bytes);
          offers.push_back(
              {{{input.declared, false, std::vector{Nz(input, false)}}}, declared, recipe, false, {}});
        }
        return offers;
      },
      [options](const al::TensorFacts& tensor, const al::Representation& from, const al::Representation& to,
                const al::Placement& placement) -> std::optional<al::Recipe> {
        if (placement.after == options.decline_padded_at && to.pitch_bytes) return std::nullopt;
        const bool flat = from.scatter == ir::TileLayout::none_box;
        const bool padded_to_plain =
            options.selective_reader != 0 && from.pitch_bytes > 0 && to.pitch_bytes == 0;
        const bool unpack = options.identity_rejected_reader != 0 && !flat && from.pitch_bytes == 0 &&
                            to.scatter == ir::TileLayout::none_box;
        if (!unpack && (to.scatter == ir::TileLayout::none_box || (!flat && !padded_to_plain))) {
          return std::nullopt;
        }
        auto recipe = MakeRecipe({al::WorkKind::Repack,
                                  ElementCount(tensor),
                                  TraversalRuns(tensor, to.scatter != ir::TileLayout::none_box),
                                  from.pitch_bytes,
                                  to.pitch_bytes,
                                  {},
                                  {},
                                  {}},
                                 AllocationBytes(tensor, to));
        if (options.shared_scratch || options.bad_copy_marker) {
          recipe.temporaries->push_back({to.space, options.shared_scratch, 0, 0,
                                         options.bad_copy_marker ? std::optional<size_t>{0} : std::nullopt});
        }
        return recipe;
      },
      [options](const al::Recipe& recipe) -> std::optional<std::vector<al::LayoutTarget::Estimate>> {
        std::vector<al::LayoutTarget::Estimate> prices;
        for (const auto& action : recipe.actions) {
          double recurring = 0;
          switch (action.kind) {
            case al::WorkKind::Pointwise:
              recurring = 4.0 * action.runs + (action.destination_pitch_bytes ? 1 : 0);
              prices.push_back({6, recurring});
              continue;
            case al::WorkKind::Transfer:
            case al::WorkKind::ByteCopy:
              recurring = static_cast<double>(action.runs);
              break;
            case al::WorkKind::Repack:
              if (action.argument) {
                recurring = options.private_price * action.runs / 2;
              } else if (action.source_pitch_bytes) {
                recurring = 7.0 * action.runs / 2;
              } else if (action.destination_pitch_bytes) {
                recurring = options.padded_pack * action.runs / 2;
              } else {
                if (options.unknown_price) return std::nullopt;
                recurring = options.pack * action.runs / 2;
              }
              break;
          }
          prices.push_back({0, recurring});
        }
        return prices;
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
        al::BuildLayoutInstance(al::AnalyzeLayout(fixture.program), SyntheticTarget({1, pack}));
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

  const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(fixture.program), SyntheticTarget({}));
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
    assert(recipe.output_bytes == 2048);
    const auto& local = instance.Sites()[i].choices[3].recipe;
    assert(local.temporaries->at(0).bytes == 2112 && local.temporaries->at(0).last_action == 1);
  }
  assert(numeric.operations[1].output != numeric.operations[2].output);

  auto weighted_graph = al::AnalyzeLayout(fixture.program);
  weighted_graph.regions.front().executions = 2;
  const auto weighted = al::BuildLayoutInstance(std::move(weighted_graph), SyntheticTarget({1, 6}));
  assert(BaselineCost(weighted) == 34);
  assert(weighted.Copies().size() == 1 && weighted.Copies().front().recipe.weighted_cycles[0] == 12);
}

void TestBuildLegality() {
  const auto fixture = MakeFixture();
  const auto x = FindValue(al::AnalyzeLayout(fixture.program), fixture.x);
  TargetOptions options;
  options.forbid_identity = true;
  const auto masked = al::BuildLayoutInstance(al::AnalyzeLayout(fixture.program), SyntheticTarget(options));
  const auto& value = masked.Numeric().values[x];
  assert(value.forbidden_targets[1] & (uint64_t{1} << 1));
  assert(!(value.forbidden_targets[0] & (uint64_t{1} << 1)));
  assert(BaselineCost(masked) == 20);

  options = {};
  options.private_baseline = true;
  options.unknown_price = true;
  options.pitches = 1;
  const auto unknown = al::BuildLayoutInstance(al::AnalyzeLayout(fixture.program), SyntheticTarget(options));
  assert(BaselineCost(unknown) == 30 && unknown.Copies().empty() && HasIssue(unknown, al::BuildIssue::Price));

  options = {};
  options.copy_padding_as_bytes = true;
  options.no_private_storage = true;
  const auto invalid = al::BuildLayoutInstance(al::AnalyzeLayout(fixture.program), SyntheticTarget(options));
  assert(BaselineCost(invalid) == 20 && invalid.Copies().size() == 1);
  assert(invalid.Numeric().operations[1].choices.size() == 1 && HasIssue(invalid, al::BuildIssue::Offer));

  const auto external = MakeFixture(false, false, true);
  options = {};
  options.private_baseline = true;
  options.pitches = 1;
  const auto missing = al::BuildLayoutInstance(al::AnalyzeLayout(external.program), SyntheticTarget(options));
  assert(BaselineCost(missing) == 20 && missing.Copies().empty() &&
         HasIssue(missing, al::BuildIssue::Placement));
  assert(missing.Numeric().operations[0].choices[0].inputs[0].native);

  const auto repeated = MakeFixture(false, true);
  const auto occurrences = al::BuildLayoutInstance(al::AnalyzeLayout(repeated.program), SyntheticTarget({}));
  const auto& operands = occurrences.Numeric().operations[0].choices[0].inputs;
  assert(operands.size() == 2 && operands[0].value == operands[1].value);
  const auto& binding = occurrences.Sites()[0];
  assert(occurrences.Analysis().sites[binding.site].uses[binding.ports[1].occurrence].slot == 1);

  const auto pinned = MakeFixture(false, false, false, true);
  const auto preserved = al::BuildLayoutInstance(al::AnalyzeLayout(pinned.program), SyntheticTarget({}));
  assert(preserved.Numeric().operations[0].choices.size() == 1 && BaselineCost(preserved) == 20);
  const auto fixed = MakeFixture(false, false, false, false, "tile.mul", true);
  for (size_t pitches : {1, 2}) {
    const auto original =
        al::BuildLayoutInstance(al::AnalyzeLayout(fixed.program), SyntheticTarget({pitches}));
    assert(HasIssue(original, al::BuildIssue::Fixed));
    assert(original.Numeric().values[FindValue(original.Analysis(), fixed.x)].native_boundary == 1);
    assert(BaselineCost(original) == 20);
    const auto selected = al::Solve(original.Numeric());
    assert(selected.Feasible() && selected.choices[0] == 0);
    assert(selected.score.cycles == (pitches == 1 ? 20 : 19));
  }

  options = {};
  options.require_disjoint = true;
  const auto implicit = al::BuildLayoutInstance(al::AnalyzeLayout(fixture.program), SyntheticTarget(options));
  assert(implicit.Numeric().operations[0].choices.size() == 1 && HasIssue(implicit, al::BuildIssue::Offer));
  const auto explicit_fixture = MakeFixture(false, false, false, false, "tile.col_expand_mul");
  const auto explicit_layout =
      al::BuildLayoutInstance(al::AnalyzeLayout(explicit_fixture.program), SyntheticTarget(options));
  assert(explicit_layout.Numeric().operations[0].choices.size() == 3);

  const auto unsupported = MakeFixture(false, false, false, false, "tile.add");
  const auto local = al::BuildLayoutInstance(al::AnalyzeLayout(unsupported.program), SyntheticTarget({}));
  assert(local.Numeric().operations.size() == 2 && HasIssue(local, al::BuildIssue::Fixed));
  assert(BaselineCost(local) == 10);
}

void TestSourceSelectiveBuild() {
  for (bool side : {false, true}) {
    const auto fixture = MakeFixture(side);
    auto analysis = al::AnalyzeLayout(fixture.program);
    TargetOptions options;
    options.selective_reader = analysis.tensors[FindValue(analysis, fixture.outputs[0])].defined_at;
    options.private_baseline = true;
    const auto instance = al::BuildLayoutInstance(std::move(analysis), SyntheticTarget(options));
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
  options.selective_reader = analysis.tensors[FindValue(analysis, fixture.outputs[0])].defined_at;
  const auto fixed = al::BuildLayoutInstance(std::move(analysis), SyntheticTarget(options));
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
    options.identity_rejected_reader = analysis.tensors[kept_result].defined_at;
    options.fallback_reader = analysis.tensors[fixed_result].defined_at;
    options.decline_padded_at = analysis.tensors[x].defined_at;
    const auto instance = al::BuildLayoutInstance(std::move(analysis), SyntheticTarget(options));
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
    projected.actions.push_back({time, kind, read, labels.at(*event.write), Effect::Ordinary, event.cycles});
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
  const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(fixture.program), SyntheticTarget({}));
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
  const auto with_side = al::BuildLayoutInstance(al::AnalyzeLayout(side.program), SyntheticTarget({}));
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
        al::BuildLayoutInstance(al::AnalyzeLayout(fixture.program), SyntheticTarget(options));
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
  const auto instance =
      al::BuildLayoutInstance(al::AnalyzeLayout(fixture.program), SyntheticTarget(private_pressure));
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
  const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(fixture.program), SyntheticTarget(options));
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
  const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(program), SyntheticTarget({}));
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
      al::BuildLayoutInstance(al::AnalyzeLayout(ordinary.program), SyntheticTarget(options));
  assert(HasIssue(bad_private, al::BuildIssue::Offer) &&
         bad_private.Numeric().operations[1].choices.size() == 2);
  options = {};
  options.bad_copy_marker = true;
  options.private_baseline = true;
  const auto bad_copy =
      al::BuildLayoutInstance(al::AnalyzeLayout(ordinary.program), SyntheticTarget(options));
  assert(bad_copy.Copies().empty() && HasIssue(bad_copy, al::BuildIssue::Conversion));
  assert(bad_copy.Resolve(*bad_copy.Baseline()).error == al::SolveError::None);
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
  if (scenario.limit == Limit::Selective) {
    options.selective_reader = graph.tensors[FindValue(graph, fixture.outputs[0])].defined_at;
    options.private_baseline = true;
  }
  options.forbid_identity = scenario.limit == Limit::PlainIdentity;
  const auto instance = al::BuildLayoutInstance(std::move(graph), SyntheticTarget(options));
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
             diagnostic.use->site == options.selective_reader &&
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
        al::BuildLayoutInstance(al::AnalyzeLayout(fixture.program), SyntheticTarget({1, pack}));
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
  size_t price_queries = 0;
  const auto fixture_target = SyntheticTarget({});
  const al::LayoutTarget counted{
      [&](const auto& access, const auto& facts) {
        ++offer_queries;
        return fixture_target.implementations(access, facts);
      },
      [&](const auto& tensor, const auto& from, const auto& to, const auto& placement) {
        ++copy_queries;
        return fixture_target.conversion(tensor, from, to, placement);
      },
      [&](const auto& recipe) {
        ++price_queries;
        return fixture_target.price(recipe);
      }};
  const auto instance = al::BuildLayoutInstance(graph, counted);
  assert(instance.Baseline() && instance.Copies().size() == 2);
  // Two flat-to-NZ candidates and two unsupported cross-pitch candidates
  // reach the target once each, regardless of the number of readers.
  assert(offer_queries == readers + 1 && copy_queries == 4 && price_queries == readers * 4 + 5);
  const auto selected = instance.Resolve(*instance.Baseline());
  assert(selected.error == al::SolveError::None && selected.copies.size() == 1);
  assert(selected.copies.front().users.size() == readers && selected.reads.size() == occurrences);
  std::cout << "fanout readers=" << readers << " sites=" << graph.sites.size() << " uses=" << occurrences
            << " implementations=" << offer_queries << " conversions=" << copy_queries
            << " prices=" << price_queries << " resolved_copy_users=" << selected.copies.front().users.size()
            << '\n';
}

void TestSingleRepresentationOnBuiltPorts() {
  const auto fixture = MakeFixture();
  const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(fixture.program), SyntheticTarget({}));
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

int main() {
  TestFanout();
  TestCounterexamples();
  TestBuildFanout();
  TestBuildLegality();
  TestSourceSelectiveBuild();
  TestLateBoundaryIsLocal();
  TestResolvedPhysicalFanout();
  TestResolvedCapacity();
  TestEqualPeaksAtDifferentEvents();
  TestUnknownCapacityAndMalformedRecipes();
  TestBuilderOracle();
  TestReencodedModes();
  TestHighFanoutCounts();
  TestSingleRepresentationOnBuiltPorts();
}
