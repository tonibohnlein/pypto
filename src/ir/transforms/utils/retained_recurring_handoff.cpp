/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "src/ir/transforms/utils/conservative_sync_dataflow.h"
#include "src/ir/transforms/utils/retained_sync_child.h"
#include "src/ir/transforms/utils/scoped_token_families.h"
#include "src/ir/transforms/utils/sync_transform_common.h"

namespace pypto::ir::sync {
namespace {

using Window = backend::BufferSyncByteWindow;
using Prefix = std::array<size_t, kPhysicalPipeCount>;
using Visits = std::vector<std::pair<ForStmtPtr, int64_t>>;
constexpr size_t kMaxPayloadsPerVisit = 256;
constexpr size_t kMaxProofWork = 4 * 1024 * 1024;
constexpr size_t kMaxFrames = 16;
constexpr size_t kVisitsIncludingSteadyBackedge = 3;

using OriginalSites = std::map<const Call*, const ConservativeSyncSite*>;

void Charge(size_t& work) {
  CHECK(work > 0) << "Recurring child memory proof exceeded its work budget";
  --work;
}

bool Intersects(Window a, Window b) { return a.begin < b.end && b.begin < a.end; }

// A physical hull is sufficient across different canonical bases. Within
// one compact basis the original per-visit row, column and slot retain the
// fragments that would be merged by a hull over the entire child.
struct Effect {
  MemorySpace space;
  bool write;
  Window bytes;
  size_t gm_domain = 0;
  const SyncStorage* basis = nullptr;
  Window rows{}, columns{};
};

bool Conflicts(const Effect& a, const Effect& b) {
  if (a.space != b.space || (!a.write && !b.write)) {
    return false;
  }
  if (a.space == MemorySpace::DDR) {
    return !a.gm_domain || !b.gm_domain || a.gm_domain == b.gm_domain;
  }
  if (!Intersects(a.bytes, b.bytes)) {
    return false;
  }
  return !a.basis || a.basis != b.basis || (Intersects(a.rows, b.rows) && Intersects(a.columns, b.columns));
}

void AddGmEffects(const ConservativeSyncSite& site, std::vector<Effect>& effects) {
  for (const auto& [space, pipe, write, domain] : site.effects) {
    if (space == MemorySpace::DDR) {
      CHECK(pipe == site.pipe) << "Recurring proof needs one pipe for each original GM issue";
      effects.push_back({space, write, {}, domain});
    }
  }
}

int64_t VisitDigit(const Visits& visits, const ForStmtPtr& frame) {
  const auto found =
      std::find_if(visits.begin(), visits.end(), [&](const auto& v) { return v.first == frame; });
  CHECK(found != visits.end()) << "Recurring proof cannot bind an enclosing storage coordinate";
  return found->second;
}

Effect PlacedEffect(const SyncStorage& storage, const SyncAccess& access, const Visits& visits) {
  CHECK(storage.HasPhysicalBoundary() && storage.address >= 0 && storage.bytes > 0 &&
        storage.slot_count > 0 && storage.rows > 0 && storage.columns > 0 && !storage.row_block &&
        !storage.column_block && storage.row_parameters.empty() && storage.column_parameters.empty() &&
        !storage.row_extent_parameter && !storage.invocation_translation && !access.external &&
        access.exact_footprint && access.rows > 0 && access.columns > 0)
      << "Recurring child has unproved original local storage geometry";
  const auto stride = storage.slot_count == 1 ? storage.bytes : storage.slot_bytes;
  CHECK(stride > 0 && __int128(stride) * storage.slot_count == storage.bytes)
      << "Recurring child has an unavailable slot basis";
  const auto slot_digit = access.slot_step ? VisitDigit(visits, access.slot_coordinate_frame) : 0;
  const auto cell_digit =
      access.row_step || access.column_step ? VisitDigit(visits, access.coordinate_frame) : 0;
  const auto residue =
      (__int128(access.slot_first) + __int128(slot_digit) * access.slot_step) % storage.slot_count;
  const auto slot = residue < 0 ? residue + storage.slot_count : residue;
  const auto base = __int128(storage.address) + slot * stride;
  const auto row = __int128(access.row) + __int128(cell_digit) * access.row_step;
  const auto column = __int128(access.column) + __int128(cell_digit) * access.column_step;
  CHECK(base + stride <= std::numeric_limits<int64_t>::max() && row >= 0 &&
        row + access.rows <= storage.rows && column >= 0 && column + access.columns <= storage.columns)
      << "Recurring child geometry exceeds its original storage window";
  return {storage.space,
          access.write,
          {static_cast<int64_t>(base), static_cast<int64_t>(base + stride)},
          0,
          &storage,
          {static_cast<int64_t>(row), static_cast<int64_t>(row + access.rows)},
          {static_cast<int64_t>(column), static_cast<int64_t>(column + access.columns)}};
}

struct Payload {
  CallPtr operation;
  PipeType pipe;
  Visits visits;
  std::vector<Effect> effects;
};

std::optional<Window> OriginalSlot(const ConservativeLocalByteEffect& effect, const Visits& visits) {
  if (!effect.slot) {
    return std::nullopt;
  }
  const auto& fiber = *effect.slot;
  const auto& basis = fiber.basis;
  const auto found = std::find_if(visits.begin(), visits.end(), [&](const auto& visit) {
    return fiber.frame && visit.first->loop_var_ == fiber.frame->loop_var_;
  });
  CHECK(found != visits.end() && !fiber.symbolic_base && fiber.modulus > 0 && basis.slot_stride > 0 &&
        basis.space == effect.space && basis.kind == IterationFiberBasis::Kind::SlotPartition)
      << "Recurring proof cannot specialize the original slot selector";
  const auto residue = (__int128(fiber.coeff) * found->second + fiber.offset) % fiber.modulus;
  const auto slot = residue < 0 ? residue + fiber.modulus : residue;
  const auto base = __int128(basis.byte_origin) + slot * basis.slot_stride;
  CHECK(base >= 0 && base + basis.slot_stride <= std::numeric_limits<int64_t>::max())
      << "Recurring proof cannot name the original placed slot";
  return Window{static_cast<int64_t>(base), static_cast<int64_t>(base + basis.slot_stride)};
}

bool CoversOriginalEffect(const ConservativeLocalByteEffect& original, const Payload& payload, bool write,
                          const std::optional<Window>& slot) {
  if (!original.possible || original.possible->begin < 0 ||
      original.possible->end < original.possible->begin) {
    return false;
  }
  return std::any_of(payload.effects.begin(), payload.effects.end(), [&](const auto& effect) {
    const auto* basis = effect.basis;
    return basis && effect.space == original.space && effect.write == write &&
           basis->address <= original.possible->begin &&
           __int128(basis->address) + basis->bytes >= original.possible->end &&
           (!slot || (slot->begin == effect.bytes.begin && slot->end == effect.bytes.end));
  });
}

std::string DescribePlacedEffects(const ConservativeLocalByteEffect& original, const Payload& payload,
                                  const std::optional<Window>& slot) {
  std::ostringstream description;
  description << payload.operation->op_->name_ << ", original " << MemorySpaceToString(original.space);
  const auto show = [&](const std::optional<Window>& window) {
    if (window) {
      description << " [" << window->begin << ", " << window->end << ')';
    } else {
      description << " unavailable";
    }
  };
  show(original.possible);
  description << ", selected original slot";
  show(slot);
  for (const auto& effect : payload.effects) {
    if (effect.basis) {
      description << "; retained " << MemorySpaceToString(effect.space) << " basis " << effect.basis->address
                  << "+" << effect.basis->bytes << " slot";
      show(effect.bytes);
    }
  }
  return description.str();
}

const ConservativeSyncSite& Original(const OriginalSites& original, const CallPtr& operation, PipeType pipe) {
  const auto found = original.find(operation.get());
  CHECK(found != original.end() && found->second->pipe == pipe &&
        static_cast<size_t>(pipe) < kPhysicalPipeCount)
      << "Recurring payload has no matching original pipe and cut";
  return *found->second;
}

void AddOutsideEffects(const ConservativeSyncSite& site, std::vector<Effect>& effects) {
  CHECK(site.buffer_operation && site.buffer_operation->Implementation().ImplicitEffects().empty() &&
        site.buffer_operation->Implementation().Claims().empty())
      << "Recurring parent payload has an opaque native effect";
  AddGmEffects(site, effects);
  for (const auto& [space, pipe, write, domain] : site.effects) {
    if (space == MemorySpace::DDR) {
      continue;
    }
    CHECK(std::any_of(
        site.local_crossing_effects.begin(), site.local_crossing_effects.end(),
        [&](const auto& e) { return e.space == space && e.pipe == pipe && (write ? e.write : e.read); }))
        << "Recurring parent effect lacks an original placed window";
  }
  for (const auto& effect : site.local_crossing_effects) {
    CHECK(effect.pipe == site.pipe && effect.possible && effect.possible->begin >= 0 &&
          effect.possible->end >= effect.possible->begin)
        << "Recurring parent effect has an unavailable physical extent";
    if (effect.read) {
      effects.push_back({effect.space, false, *effect.possible});
    }
    if (effect.write) {
      effects.push_back({effect.space, true, *effect.possible});
    }
  }
}

class ChildOccurrences {
 public:
  ChildOccurrences(const ScopedSyncProtocol& protocol, const CompactSyncInput& placed,
                   const OriginalSites& original, size_t& work)
      : input_(placed), original_(original), work_(work) {
    CHECK(input_.region_tree) << "Recurring compact child needs its original source tree";
    CheckCoordinateIdentity(protocol.Input());
    for (const auto& omitted : input_.unavailable_storage_spaces) {
      CHECK(omitted.first == MemorySpace::DDR) << "Recurring compact child omits a local space";
    }
    Visits visits;
    Visit(*input_.region_tree, visits);
    CHECK(!payloads.empty()) << "Recurring child never issues";
    dependencies.resize(payloads.size());
    for (const auto& family : protocol.Families()) {
      for (int64_t n = 0; n < family.count; ++n) {
        Charge(work_);
        const auto from =
            DecodeSyncFamilyEndpoint(family, n, SyncEndpointKind::Source, SyncEmptyAxes::Singleton);
        const auto to =
            DecodeSyncFamilyEndpoint(family, n, SyncEndpointKind::Target, SyncEmptyAxes::Singleton);
        CHECK(from && to && positions_.count(*from) && positions_.count(*to))
            << "Recurring child token endpoint has no original payload";
        const auto source = positions_.at(*from), target = positions_.at(*to);
        CHECK(source < target) << "Recurring child token order is not forward";
        dependencies[target].push_back(source);
      }
    }
  }

  size_t Endpoint(const SyncRetainedEventEndpoint& endpoint, PipeType pipe) const {
    std::optional<size_t> result;
    for (size_t i = 0; i < payloads.size(); ++i) {
      const auto& payload = payloads[i];
      if (payload.operation != endpoint.operation || payload.pipe != pipe ||
          payload.visits.size() != endpoint.visits.size()) {
        continue;
      }
      const bool matches =
          std::equal(payload.visits.begin(), payload.visits.end(), endpoint.visits.begin(),
                     [](const auto& a, const auto& b) {
                       return a.first->loop_var_ == b.first->loop_var_ && a.second == b.second;
                     });
      if (matches) {
        CHECK(!result) << "Recurring endpoint is ambiguous";
        result = i;
      }
    }
    CHECK(result) << "Recurring endpoint is outside the original child";
    return *result;
  }

  std::vector<Payload> payloads;
  std::vector<std::vector<size_t>> dependencies;

 private:
  void CheckCoordinateIdentity(const CompactSyncInput& protocol) const {
    const auto same_loop = [](const ForStmtPtr& a, const ForStmtPtr& b) {
      return a == b || (a && b && a->loop_var_ == b->loop_var_);
    };
    CHECK(protocol.segments.size() == input_.segments.size())
        << "Placed child does not match the retained token segment inventory";
    for (size_t r = 0; r < input_.segments.size(); ++r) {
      const auto& a = input_.segments[r];
      const auto& b = protocol.segments[r];
      CHECK(a.count == b.count && a.start == b.start && a.step == b.step &&
            same_loop(a.original_loop, b.original_loop) && a.nested_frames.size() == b.nested_frames.size() &&
            a.sites.size() == b.sites.size())
          << "Placed child does not match the retained token coordinates";
      CHECK(std::equal(a.nested_frames.begin(), a.nested_frames.end(), b.nested_frames.begin(),
                       [&](const auto& x, const auto& y) {
                         return same_loop(x.loop, y.loop) && x.count == y.count && x.start == y.start &&
                                x.step == y.step && x.start_expression == y.start_expression;
                       }))
          << "Placed child does not match the retained token visit frames";
      CHECK(std::equal(a.sites.begin(), a.sites.end(), b.sites.begin(), [&](const auto& x, const auto& y) {
        return x.original == y.original && x.continuation == y.continuation && x.pipe == y.pipe &&
               same_loop(x.initialization_scope, y.initialization_scope);
      })) << "Placed child does not match the retained token payload cuts";
    }
  }

  void Insert(size_t r, const SyncSegment& segment, const Visits& visits) {
    __int128 ordinal = 0;
    CHECK(segment.nested_frames.size() == visits.size()) << "Recurring child lost its original visit path";
    for (size_t i = 0; i < visits.size(); ++i) {
      const auto& frame = segment.nested_frames[i];
      CHECK(frame.loop == visits[i].first && visits[i].second < frame.count)
          << "Recurring child visit disagrees with the original loop frame";
      ordinal = ordinal * frame.count + visits[i].second;
      CHECK(ordinal < std::numeric_limits<int64_t>::max()) << "Recurring child ordinal overflow";
    }
    for (size_t s = 0; s < segment.sites.size(); ++s) {
      const auto& site = segment.sites[s];
      CHECK(payloads.size() < kMaxPayloadsPerVisit) << "Recurring child original visit exceeds work budget";
      auto operation = site.original;
      if (site.continuation) {
        const auto frame = site.initialization_scope ? site.initialization_scope : segment.original_loop;
        const auto start =
            std::find_if(visits.begin(), visits.end(), [&](const auto& v) { return v.first == frame; });
        CHECK(site.initializes_accumulator && start != visits.end())
            << "Recurring initialization arm is not uniform per original visit";
        if (std::any_of(start, visits.end(), [](const auto& digit) { return digit.second != 0; })) {
          operation = site.continuation;
        }
      }
      const auto& original = Original(original_, operation, site.pipe);
      Payload payload{operation, site.pipe, visits, {}};
      AddGmEffects(original, payload.effects);
      for (const auto& access : site.accesses) {
        Charge(work_);
        const auto& storage = input_.storage.at(access.storage);
        if (storage.space != MemorySpace::DDR) {
          payload.effects.push_back(PlacedEffect(storage, access, visits));
        }
      }
      for (const auto& effect : original.local_crossing_effects) {
        const auto slot = OriginalSlot(effect, visits);
        CHECK(effect.pipe == site.pipe &&
              (!effect.read || CoversOriginalEffect(effect, payload, false, slot)) &&
              (!effect.write || CoversOriginalEffect(effect, payload, true, slot)))
            << "Recurring child model did not retain the original operand's placed storage: "
            << DescribePlacedEffects(effect, payload, slot);
      }
      CHECK(positions_.emplace(Occurrence{r, static_cast<int64_t>(ordinal), s}, payloads.size()).second)
          << "Recurring child occurrence is not unique";
      payloads.push_back(std::move(payload));
    }
  }

  void Visit(const SyncRegion& region, Visits& visits) {
    Charge(work_);
    CHECK(visits.size() < kMaxFrames) << "Recurring child exceeds visit path depth budget";
    if (region.leaf) {
      const auto& segment = input_.segments.at(*region.leaf);
      if (!segment.original_loop) {
        Insert(*region.leaf, segment, visits);
        return;
      }
      CHECK(!segment.nested_frames.empty() && segment.nested_frames.back().loop == segment.original_loop)
          << "Recurring leaf lost its original loop frame";
      const auto count = segment.nested_frames.back().count;
      for (int64_t n = 0; n < count; ++n) {
        Charge(work_);
        visits.emplace_back(segment.original_loop, n);
        Insert(*region.leaf, segment, visits);
        visits.pop_back();
      }
      return;
    }
    const auto count = region.repetition ? region.repetition->count : 1;
    for (int64_t n = 0; n < count; ++n) {
      Charge(work_);
      if (region.repetition) {
        visits.emplace_back(region.repetition->loop, n);
      }
      for (const auto& member : region.children) {
        Visit(member, visits);
      }
      if (region.repetition) {
        visits.pop_back();
      }
    }
  }

  const CompactSyncInput& input_;
  const OriginalSites& original_;
  size_t& work_;
  std::map<Occurrence, size_t> positions_;
};

void Include(Prefix& into, const Prefix& from) {
  for (size_t p = 0; p < into.size(); ++p) {
    into[p] = std::max(into[p], from[p]);
  }
}

bool QuietStatement(const StmtPtr& stmt, const std::string& target) {
  using transform_utils::ExprContainsCallLike;
  if (const auto seq = As<SeqStmts>(stmt)) {
    return std::all_of(seq->stmts_.begin(), seq->stmts_.end(),
                       [&](const auto& member) { return QuietStatement(member, target); });
  }
  if (const auto branch = As<IfStmt>(stmt)) {
    const auto pure_yields = [](const ControlFlowBodyPtr& body) {
      return std::none_of(body->yield_values_.begin(), body->yield_values_.end(), ExprContainsCallLike);
    };
    return !ExprContainsCallLike(branch->condition_) && pure_yields(branch->then_body_) &&
           pure_yields(branch->else_body_) && QuietStatement(branch->then_body_->stmts_, target) &&
           QuietStatement(branch->else_body_->stmts_, target);
  }
  if (const auto call = transform_utils::GetCallFromStmt(stmt)) {
    return std::none_of(call->args_.begin(), call->args_.end(), ExprContainsCallLike) &&
           backend::QualifyBufferSyncNonPayload(call, target).has_value();
  }
  if (const auto assign = As<AssignStmt>(stmt)) {
    return !ExprContainsCallLike(assign->value_);
  }
  if (const auto eval = As<EvalStmt>(stmt)) {
    return !ExprContainsCallLike(eval->expr_);
  }
  return false;
}

struct ParentStep {
  enum class Kind { Payload, Child, Token, Wait };
  Kind kind;
  size_t index;
};

struct Token {
  PipeType pipe;
  bool recorded;
};

struct ParentTape {
  std::vector<ParentStep> steps;
  std::vector<Payload> payloads;
  std::vector<Token> tokens;
  std::optional<size_t> removed;
};

// Rebind the unchanged lexical parent to original payload calls and to the
// selected direct parent token pairs. Only the generated entry pair can be
// suppressed, and only after its first invocation.
ParentTape BuildTape(const ForStmtPtr& original, const ForStmtPtr& parent, const ForStmtPtr& child,
                     const OriginalSites& sites, SyncDirection removed, const std::string& target) {
  CHECK(original->kind_ == ForKind::Sequential && parent->kind_ == ForKind::Sequential &&
        original->iter_args_.empty() && parent->iter_args_.empty() && original->return_vars_.empty() &&
        parent->return_vars_.empty())
      << "Recurring proof needs a coordinate-only sequential parent";
  std::vector<const Call*> cuts;
  for (const auto& stmt : original->body_->stmts_->stmts_) {
    if (const auto loop = As<ForStmt>(stmt)) {
      CHECK(loop->loop_var_ == child->loop_var_) << "Recurring parent has another original repeated child";
      cuts.push_back(nullptr);
    } else if (const auto call = transform_utils::GetCallFromStmt(stmt); call && sites.count(call.get())) {
      cuts.push_back(call.get());
    } else {
      CHECK(QuietStatement(stmt, target)) << "Recurring parent has control-dependent original side effects";
    }
  }
  CHECK(std::count(cuts.begin(), cuts.end(), nullptr) == 1)
      << "Recurring child is not a direct original member";
  ParentTape result;
  std::vector<const Call*> logical_cuts;
  std::map<const Expr*, size_t> tokens;
  std::vector<size_t> uses;
  for (const auto& stmt : parent->body_->stmts_->stmts_) {
    if (stmt == child) {
      logical_cuts.push_back(nullptr);
      result.steps.push_back({ParentStep::Kind::Child, 0});
      continue;
    }
    const auto call = transform_utils::GetCallFromStmt(stmt);
    if (IsOp(call, "sync.record") || IsOp(call, "sync.completed")) {
      const auto def = As<AssignStmt>(stmt);
      CHECK(def && call->args_.empty() && tokens.emplace(def->var_.get(), result.tokens.size()).second)
          << "Recurring parent cannot bind an original token";
      const auto pipe = RequireSyncPipeKwarg(call, "pipe");
      CHECK(static_cast<size_t>(pipe) < kPhysicalPipeCount) << "Recurring parent token uses an opaque pipe";
      result.steps.push_back({ParentStep::Kind::Token, result.tokens.size()});
      result.tokens.push_back({pipe, IsOp(call, "sync.record")});
      uses.push_back(0);
    } else if (IsOp(call, "sync.wait")) {
      CHECK(As<EvalStmt>(stmt) && call->args_.size() == 1 && tokens.count(call->args_.front().get()))
          << "Recurring parent cannot prove a wait's source";
      const auto token = tokens.at(call->args_.front().get());
      const auto destination = RequireSyncPipeKwarg(call, "dst_pipe");
      CHECK(static_cast<size_t>(destination) < kPhysicalPipeCount)
          << "Recurring parent wait uses an opaque pipe";
      ++uses[token];
      if (result.tokens[token].recorded && SyncDirection{result.tokens[token].pipe, destination} == removed &&
          std::find(logical_cuts.begin(), logical_cuts.end(), nullptr) == logical_cuts.end()) {
        CHECK(!result.removed && !result.steps.empty() &&
              result.steps.back().kind == ParentStep::Kind::Token && result.steps.back().index == token)
            << "Recurring parent entry pair is not unique and adjacent";
        result.removed = result.steps.size();
      }
      result.steps.push_back(
          {ParentStep::Kind::Wait, token * kPhysicalPipeCount + static_cast<size_t>(destination)});
    } else if (call && sites.count(call.get())) {
      const auto& producer = *sites.at(call.get());
      CHECK(static_cast<size_t>(producer.pipe) < kPhysicalPipeCount) << "Recurring parent has an opaque pipe";
      Payload payload{call, producer.pipe, {}, {}};
      AddOutsideEffects(producer, payload.effects);
      logical_cuts.push_back(call.get());
      result.steps.push_back({ParentStep::Kind::Payload, result.payloads.size()});
      result.payloads.push_back(std::move(payload));
    } else {
      CHECK(QuietStatement(stmt, target))
          << "Recurring parent has a conditional service or unsupported effect";
    }
  }
  CHECK(logical_cuts == cuts && result.removed &&
        uses[result.steps[*result.removed].index / kPhysicalPipeCount] == 1)
      << "Recurring parent does not preserve its original cuts and single consuming entry";
  return result;
}

class DemandReplay {
 public:
  DemandReplay(bool scalar_serial, bool check_hazards, size_t& work)
      : scalar_serial_(scalar_serial), check_hazards_(check_hazards), work_(work) {}

  Prefix Issue(const Payload& payload, bool child, size_t visit) {
    Charge(work_);
    const auto p = static_cast<size_t>(payload.pipe);
    const auto rank = ++issued_[p];
    if (check_hazards_) {
      RequireOriginalHazards(payload, p, child, visit);
      history_.push_back({&payload, p, rank, visit, child});
    }
    Include(completed_[p], gates[p]);
    completed_[p][p] = rank;
    if (payload.pipe == PipeType::S && scalar_serial_) {
      gates[p] = completed_[p];
    }
    return completed_[p];
  }

  Prefix Capture(PipeType pipe) const {
    const auto p = static_cast<size_t>(pipe);
    auto captured = completed_[p];
    Include(captured, gates[p]);
    return captured;
  }

  std::array<Prefix, kPhysicalPipeCount> gates{};

 private:
  void RequireOriginalHazards(const Payload& payload, size_t p, bool child, size_t visit) {
    for (const auto& producer : history_) {
      // The borrowed child keeps its checked internal protocol. Native
      // protection there can justify conflicts without a completion edge.
      if ((child && producer.child && visit == producer.visit) || gates[p][producer.pipe] >= producer.rank) {
        continue;
      }
      for (const auto& a : producer.payload->effects) {
        for (const auto& b : payload.effects) {
          Charge(work_);
          CHECK_SPAN(!Conflicts(a, b), payload.operation->span_)
              << "Recurring handoff would leave an original byte hazard unordered: "
              << producer.payload->operation->op_->name_ << " -> " << payload.operation->op_->name_;
        }
      }
    }
  }

  struct Seen {
    const Payload* payload;
    size_t pipe, rank, visit;
    bool child;
  };
  std::vector<Seen> history_;
  std::array<Prefix, kPhysicalPipeCount> completed_{};
  Prefix issued_{};
  bool scalar_serial_;
  bool check_hazards_;
  size_t& work_;
};

template <typename Observe>
void ReplayParent(const ParentTape& tape, const ChildOccurrences& occurrences,
                  const std::vector<std::vector<size_t>>& repeated, bool replace, bool scalar_serial,
                  size_t& work, Observe observe) {
  DemandReplay replay(scalar_serial, replace, work);
  std::vector<Prefix> previous(occurrences.payloads.size()), current(previous.size());
  const auto issue = [&](const Payload& payload, bool child, size_t visit) {
    observe(payload, replay.gates[static_cast<size_t>(payload.pipe)]);
    return replay.Issue(payload, child, visit);
  };

  // Replay first entry, its successor, and one subsequent steady entry.
  // Only the first visit of the replacement runs the original entry wait.
  // The third proves the steady seam without relying on that first wait:
  // a completion from the second visit necessarily has a later rank.
  // The placed child has uniform local geometry and the outer GM classes
  // enclose every parent coordinate. An older producer completes before
  // its counterpart in the preceding visit by native completion FIFO.
  for (size_t visit = 0; visit < kVisitsIncludingSteadyBackedge; ++visit) {
    const bool steady_replacement = replace && visit != 0;
    std::vector<Prefix> tokens(tape.tokens.size());
    for (size_t i = 0; i < tape.steps.size(); ++i) {
      const auto& step = tape.steps[i];
      switch (step.kind) {
        case ParentStep::Kind::Payload:
          issue(tape.payloads[step.index], false, visit);
          break;
        case ParentStep::Kind::Child:
          for (size_t n = 0; n < occurrences.payloads.size(); ++n) {
            const auto& payload = occurrences.payloads[n];
            auto& gate = replay.gates[static_cast<size_t>(payload.pipe)];
            for (size_t source : occurrences.dependencies[n]) {
              Include(gate, current[source]);
            }
            if (steady_replacement) {
              for (size_t source : repeated[n]) {
                Include(gate, previous[source]);
              }
            }
            current[n] = issue(payload, true, visit);
          }
          break;
        case ParentStep::Kind::Token: {
          const auto& token = tape.tokens[step.index];
          if (token.recorded) {
            tokens[step.index] = replay.Capture(token.pipe);
          }
          break;
        }
        case ParentStep::Kind::Wait:
          if (!steady_replacement || i != tape.removed) {
            Include(replay.gates[step.index % kPhysicalPipeCount], tokens[step.index / kPhysicalPipeCount]);
          }
          break;
      }
    }
    previous.swap(current);
  }
}

ForStmtPtr DirectOriginalParent(const FunctionPtr& original, const FunctionPtr& logical,
                                const ForStmtPtr& parent, const OriginalSites& sites,
                                const std::string& target) {
  const auto root = As<SeqStmts>(original->body_);
  const auto staged = As<SeqStmts>(logical->body_);
  CHECK(root && staged && std::count(staged->stmts_.begin(), staged->stmts_.end(), parent) == 1)
      << "Recurring proof needs one outer loop in the generated owner";
  ForStmtPtr found;
  for (const auto& stmt : root->stmts_) {
    if (const auto loop = As<ForStmt>(stmt); loop && loop->loop_var_ == parent->loop_var_) {
      CHECK(!found && loop->start_ == parent->start_ && loop->stop_ == parent->stop_ &&
            loop->step_ == parent->step_)
          << "Recurring parent differs from the original loop coordinates";
      found = loop;
    } else if (const auto terminal = As<ReturnStmt>(stmt); terminal && stmt == root->stmts_.back()) {
      CHECK(std::none_of(terminal->value_.begin(), terminal->value_.end(),
                         transform_utils::ExprContainsCallLike))
          << "Recurring proof does not cover effects in a return operand";
    } else {
      const auto call = transform_utils::GetCallFromStmt(stmt);
      CHECK(QuietStatement(stmt, target) && (!call || !sites.count(call.get())))
          << "Recurring proof cannot account for work outside the original parent";
    }
  }
  return found;
}

CompactSyncInput ImportOriginalChild(const FunctionPtr& original, const ForStmtPtr& parent,
                                     const ForStmtPtr& staged_child, const std::string& target,
                                     const SyncParameterBounds& parameters,
                                     const std::optional<std::pair<int64_t, int64_t>>& blocks) {
  ForStmtPtr child;
  for (const auto& statement : parent->body_->stmts_->stmts_) {
    if (const auto candidate = As<ForStmt>(statement);
        candidate && candidate->loop_var_ == staged_child->loop_var_) {
      CHECK(!child) << "Original recurring child is ambiguous";
      child = candidate;
    }
  }
  CHECK(child) << "Original recurring child is missing";
  const auto readonly = HasReadonlyExternalSyncEffects(child, original->func_type_, target);
  const SyncRegionBindings bindings(original, target, parameters, blocks);
  const auto context =
      bindings.Bind(child, readonly ? SyncExternalPolicy::ReadOnlyProjection : SyncExternalPolicy::Geometry);
  const auto projected = ProjectSyncParameterBounds(original, context.binding_owner, parameters);
  const auto bounds = ProjectEnclosingLoopBounds(context, bindings.Prover(), child, projected);
  return readonly ? ImportReadonlyExternalSync(context.binding_owner, target, bounds, blocks)
                  : ImportPlacedSync(context.binding_owner, false, target, bounds, blocks);
}

}  // namespace

bool ProveRetainedRecurringHandoff(const FunctionPtr& original, const FunctionPtr& logical,
                                   const ForStmtPtr& parent, const ForStmtPtr& child, SyncDirection removed,
                                   const std::vector<SyncRetainedRecurringBank>& banks,
                                   const AssignedSyncPlan& assignment, const std::string& target,
                                   const SyncParameterBounds& parameters,
                                   const std::optional<std::pair<int64_t, int64_t>>& blocks,
                                   const GmAliasPartition& gm, std::string* refusal) {
  if (!original || !logical || !parent || !child || !assignment.Protocol() || banks.empty() ||
      original->func_type_ != logical->func_type_) {
    if (refusal) {
      *refusal = "Recurring handoff lacks an original owner or a checked child assignment";
    }
    return false;
  }
  try {
    const auto inventory =
        AnalyzeConservativeSync(original, target, {}, {}, false, false, false, parameters, blocks,
                                /*enable_loop_prefixes=*/false, nullptr, false, false, gm);
    OriginalSites sites;
    for (const auto& site : inventory.Sites()) {
      CHECK(sites.emplace(site.operation.get(), &site).second)
          << "Original recurring payload cut is ambiguous";
    }
    const auto original_parent = DirectOriginalParent(original, logical, parent, sites, target);
    CHECK(original_parent) << "Original recurring parent is missing";
    const auto tape = BuildTape(original_parent, parent, child, sites, removed, target);
    const auto placed = ImportOriginalChild(original, original_parent, child, target, parameters, blocks);
    size_t work = kMaxProofWork;
    const ChildOccurrences occurrences(*assignment.Protocol(), placed, sites, work);
    std::vector<std::vector<size_t>> repeated(occurrences.payloads.size());
    for (const auto& bank : banks) {
      CHECK(bank.direction == removed) << "Recurring proof only replaces one directional service";
      const auto source = occurrences.Endpoint(bank.publish_after, removed.first);
      const auto destination = occurrences.Endpoint(bank.consume_before, removed.second);
      repeated[destination].push_back(source);
    }

    const auto& contract = backend::RequireLocalSyncExecutionContract(target);
    CHECK(tape.payloads.size() <= kMaxPayloadsPerVisit - occurrences.payloads.size())
        << "Recurring parent residual payloads exceed replay budget";
    std::vector<Prefix> incumbent;
    incumbent.reserve(kVisitsIncludingSteadyBackedge * (tape.payloads.size() + occurrences.payloads.size()));
    ReplayParent(tape, occurrences, repeated, /*replace=*/false, contract.scalar_prefix_serialized, work,
                 [&](const auto&, const auto& frontier) { incumbent.push_back(frontier); });

    // The two tapes process the same original payload order, so completion
    // ranks are comparable pipe by pipe. A completion frontier represents
    // every older completion on each pipe through native completion FIFO.
    // Compare every issue, including residual parent operations and relays.
    size_t issues = 0;
    bool reduces_order = false;
    ReplayParent(tape, occurrences, repeated, /*replace=*/true, contract.scalar_prefix_serialized, work,
                 [&](const Payload& payload, const Prefix& frontier) {
                   INTERNAL_CHECK(issues < incumbent.size())
                       << "Recurring rewrite would add a payload occurrence";
                   const auto& before = incumbent[issues++];
                   for (size_t p = 0; p < frontier.size(); ++p) {
                     CHECK_SPAN(frontier[p] <= before[p], payload.operation->span_)
                         << "Recurring handoff would add a completion before original payload: "
                         << payload.operation->op_->name_;
                     reduces_order |= frontier[p] < before[p];
                   }
                 });
    INTERNAL_CHECK(issues == incumbent.size()) << "Recurring rewrite would omit a payload occurrence";
    CHECK(reduces_order) << "Recurring handoff leaves every original payload completion frontier unchanged";
    return true;
  } catch (const pypto::ValueError& error) {
    if (refusal) {
      *refusal = error.what();
    }
    return false;
  }
}

}  // namespace pypto::ir::sync
