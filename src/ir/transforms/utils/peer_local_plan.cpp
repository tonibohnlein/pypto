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

#include "src/ir/transforms/utils/peer_local_plan.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/core/logging.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "src/ir/transforms/utils/closed_prefix_sync.h"
#include "src/ir/transforms/utils/conservative_sync_dataflow.h"
#include "src/ir/transforms/utils/fold_uniform_sync_branches.h"
#include "src/ir/transforms/utils/local_completion_relay.h"
#include "src/ir/transforms/utils/peer_local_effects.h"
#include "src/ir/transforms/utils/peer_local_work_loop.h"
#include "src/ir/transforms/utils/physical_sync_plan.h"
#include "src/ir/transforms/utils/staged_sync_plan.h"
#include "src/ir/transforms/utils/sync_scalar_readiness.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"
#include "src/ir/transforms/utils/token_sync_lowering.h"

namespace pypto::ir::sync {

bool RetainsAuthoredPeerPrefix(const std::vector<StmtPtr>& prefix, const std::vector<StmtPtr>& body,
                               size_t entry) {
  if (entry > prefix.size() || entry > body.size()) return false;
  return std::equal(prefix.begin(), prefix.begin() + static_cast<std::ptrdiff_t>(entry), body.begin(),
                    [](const StmtPtr& original, const StmtPtr& current) {
    if (original == current) return true;
    const auto old = As<AssignStmt>(original), now = As<AssignStmt>(current);
    // The attached commands still reference this exact binder. A rebuilt
    // definition must preserve both that binder and all free operands.
    return old && now && old->var_ == now->var_ && structural_equal(old, now);
  });
}

namespace {

struct PeerPhase {
  size_t first;
  size_t region;
  CompactSyncResult math;
  std::set<SyncDirection> events;
  PeerWorkPairs seam;

  Occurrence Local(Occurrence occurrence) const {
    std::get<0>(occurrence) -= first;
    return occurrence;
  }
};

SyncDirection SeamPair(PipeType source, PipeType target) {
  return {std::min(source, target), std::max(source, target)};
}

// Finite regions still use the ordinary rotating/static demand provider.
// A runtime item is one invocation of that finite model. Keep original visit
// ordinals and call cuts, offsetting only the phase's segment indices.
PeerPhase AnalyzePeerPhase(const CompactSyncInput& input, PeerWorkRange range, size_t region,
                           bool scalar_serial, std::vector<PhysicalSyncFamily>& families) {
  CompactSyncInput finite;
  finite.owner = input.owner;
  finite.hardware_target = input.hardware_target;
  finite.storage = input.storage;
  finite.segments.assign(input.segments.begin() + range.first, input.segments.begin() + range.second);
  PeerPhase phase{range.first, region, AnalyzeCompactSync(std::move(finite)), {}, {}};
  const auto append = [&](PhysicalSyncFamily family) {
    const auto [source, target] = SyncFamilyPipes(input, family);
    if (source != PipeType::S || target != source || !scalar_serial) {
      families.push_back(std::move(family));
    }
    if (source != target) {
      phase.events.emplace(source, target);
    }
  };
  const auto& segments = phase.math.State().segments;
  for (size_t i = 0; i < segments.size(); ++i) {
    const auto& segment = segments[i];
    const auto r = i + range.first;
    for (const auto& demand : segment.demands) {
      if (segment.count > demand.distance) {
        append({r, demand.source, r, demand.target, 0, demand.distance, segment.count - demand.distance, {}});
      }
    }
  }
  const auto crossings = phase.math.ExportCrossingDemands();
  CHECK(crossings) << "Peer local region has no complete crossing demand export";
  for (const auto& edge : *crossings) {
    const auto& [r, v, s] = edge.first;
    const auto& [t, w, u] = edge.second;
    append({r + range.first, s, t + range.first, u, v, w, 1, {}});
  }
  return phase;
}

PeerWorkSeamIds ReserveWorkSeams(const PeerLocalLane& lane, const std::vector<PeerPhase>& phases,
                                 SyncNativeReservations& reserved) {
  PeerWorkSeamIds ids;
  const auto reserve = [&](SyncDirection direction) {
    if (ids.count(direction)) {
      return;
    }
    const auto eligible =
        SyncEligibleIds(lane.input, lane.input.hardware_target, direction, std::nullopt, lane.reservations);
    CHECK(!eligible.empty()) << "Runtime work-item seam has no eligible directional event";
    const auto id = eligible.back();
    ids.emplace(direction, id);
    reserved[direction].insert(id);
  };
  for (const auto& phase : phases) {
    for (const auto& [source, target] : phase.seam) {
      if (source != target) {
        reserve({source, target});
        reserve({target, source});
      }
    }
  }
  return ids;
}

void AnalyzePeerWorkSeams(const CompactSyncInput& input, const PeerLocalRegion& region, PeerPhase& before,
                          PeerPhase& body, const PeerPhase& after) {
  const auto& work = *region.work_loop;
  const PeerWorkRange prefix{region.first, work.first}, item{work.first, work.end},
      suffix{work.end, region.end};
  AddPeerWorkConflicts(input, work, prefix, item, before.seam);
  // A zero-trip path goes directly from prefix to suffix. Even on a nonempty
  // path a disjoint item may leave a prefix hazard live until that suffix.
  AddPeerWorkConflicts(input, work, prefix, suffix, before.seam);
  AddPeerWorkConflicts(input, work, item, item, body.seam, /*consecutive_items=*/true);
  AddPeerWorkConflicts(input, work, item, suffix, body.seam);
  for (const auto& direction : before.events) {
    if (body.events.count(direction) || after.events.count(direction)) {
      before.seam.insert(SeamPair(direction.first, direction.second));
    }
  }
  // Within-item allocations are proved in the finite model. Its last WAIT
  // must also precede the first SET of the next item on that event bank.
  for (const auto& [source, target] : body.events) {
    body.seam.insert(SeamPair(source, target));
  }
}

FunctionPtr PlanLane(const PeerLocalLane& lane, const backend::LocalSyncExecutionContract& execution) {
  const auto& input = lane.input;
  std::vector<PhysicalSyncFamily> families;
  std::vector<PeerPhase> phases;
  std::vector<size_t> phase_by_segment(input.segments.size());
  std::vector<PeerWorkPlacement> placements;
  const auto add_phase = [&](PeerWorkRange range, size_t region) {
    std::fill(phase_by_segment.begin() + range.first, phase_by_segment.begin() + range.second, phases.size());
    phases.push_back(AnalyzePeerPhase(input, range, region, execution.scalar_prefix_serialized, families));
  };
  for (size_t i = 0; i < lane.regions.size(); ++i) {
    const auto& region = lane.regions[i];
    if (!region.work_loop) {
      add_phase({region.first, region.end}, i);
      continue;
    }
    const auto& work = *region.work_loop;
    const auto first = phases.size();
    add_phase({region.first, work.first}, i);
    add_phase({work.first, work.end}, i);
    add_phase({work.end, region.end}, i);
    AnalyzePeerWorkSeams(input, region, phases[first], phases[first + 1], phases[first + 2]);
    placements.push_back(
        {&work, ClosePeerWorkPairs(phases[first].seam), ClosePeerWorkPairs(phases[first + 1].seam)});
  }
  DirectSyncOrder order;
  order.precedes = [&](const Occurrence& a, const Occurrence& b) {
    const auto ar = std::get<0>(a), br = std::get<0>(b);
    const auto i = phase_by_segment[ar], j = phase_by_segment[br];
    const auto& phase = phases[i];
    if (i == j) {
      return phase.math.Precedes(phase.Local(a), true, phase.Local(b), false);
    }
    if (phase.region != phases[j].region) {
      // The authored hard MIX SYNCALL drains both directions. Any earlier
      // event WAIT has completed when a later region can issue its SET.
      return i < j;
    }
    // Reuse queries compare WAIT and SET cuts on the same directional bank.
    // The earlier phase's seam consumes waits on the destination queue
    // before a later phase can publish again on the source queue.
    const auto pair = SeamPair(input.segments[ar].sites[std::get<2>(a)].pipe,
                               input.segments[br].sites[std::get<2>(b)].pipe);
    return i < j && phase.seam.count(pair) != 0;
  };
  order.reference_before = [&](const Occurrence& a, const Occurrence& b) {
    const auto i = phase_by_segment[std::get<0>(a)], j = phase_by_segment[std::get<0>(b)];
    const auto& phase = phases[i];
    return i == j ? phase.math.ReferenceBefore(phase.Local(a), phase.Local(b)) : i < j;
  };
  order.threshold = [&](size_t r, size_t a, size_t b) {
    const auto& phase = phases[phase_by_segment[r]];
    return phase.math.State().segments.at(r - phase.first).Threshold(a, true, b, false);
  };
  order.allow_transfer_barriers = true;
  order.finite_minimum = input.segments.size() == 1;
  order.imported_native_claims = &lane.reservations;
  SyncNativeReservations seam_reservations;
  const auto ids = ReserveWorkSeams(lane, phases, seam_reservations);
  SyncSchedulePolicy policy;
  if (!placements.empty() || lane.regions.size() > 1) {
    // Every call, descriptor and FIFO operation stays at its authored cut.
    policy.mode = "guarded";
    policy.boundary_motion = false;
  }
  auto realized = AllocateDirectSync(input, std::move(families), order, input.hardware_target, std::nullopt,
                                     seam_reservations);
  const auto& assigned = realized.assignment->PeriodicPlacement();
  INTERNAL_CHECK(assigned) << "Direct peer lane requires an original flat periodic placement";
  if (!placements.empty()) {
    std::vector<std::vector<const PeriodicPhysicalHandoff*>> by_region(lane.regions.size());
    for (const auto& handoff : assigned->handoffs) {
      const auto region = phases[phase_by_segment[std::get<0>(handoff.publication)]].region;
      INTERNAL_CHECK(region == phases[phase_by_segment[std::get<0>(handoff.consumption)]].region)
          << "A finite work-item event cannot cross a MIX region";
      by_region[region].push_back(&handoff);
    }
    size_t placement = 0;
    for (size_t region = 0; region < lane.regions.size(); ++region) {
      if (lane.regions[region].work_loop) {
        SelectPeerWorkSeams(input, lane.regions[region], by_region[region], ids,
                            execution.scalar_prefix_serialized, placements[placement++]);
      }
    }
  }
  EmitAssignedSync(input, realized, policy);
  const auto result = placements.empty() ? realized.function
                                         : AddPeerWorkSeams(realized.function, placements, ids, execution);
  CHECK(VerifySyncPlacementResources(input.owner, result,
                                     {input.hardware_target, input.owner->func_type_, lane.reservations}))
      << "Peer lane uses a local event reserved by its native implementation";
  return result;
}

// The importer has ruled out earlier exits. Visit each path separately so
// an explicit return in one arm does not hide a sibling's fallthrough.
class CompletePeerPath : public SyncStatementMutator {
 public:
  CompletePeerPath(FunctionType type, const char* operation)
      : core_(type == FunctionType::AIC ? "aic" : "aiv"), operation_(operation) {}

  StmtPtr Run(const StmtPtr& body) {
    auto completed = VisitStmt(body);
    if (has_return_) {
      return completed;
    }
    return SeqStmts::Flatten({completed, Drain(body->span_)}, body->span_);
  }

 private:
  const std::string core_;
  const char* operation_;
  bool has_return_ = false;

  StmtPtr Drain(const Span& span) const {
    const auto drain = OpRegistry::GetInstance().Create(operation_, {}, {{"core_type", core_}}, span);
    return std::make_shared<EvalStmt>(drain, span);
  }

  StmtPtr VisitStmt_(const ReturnStmtPtr& stmt) override {
    has_return_ = true;
    return std::make_shared<SeqStmts>(std::vector<StmtPtr>{Drain(stmt->span_), stmt}, stmt->span_);
  }
};

FunctionPtr CompleteTerminalLanes(const FunctionPtr& owner, std::vector<StmtPtr> statements,
                                  const ControlFlowBodyPtr& else_body, const char* completion_op) {
  const auto original = As<IfStmt>(statements.back());
  auto branch = MutableCopy(original);
  const auto complete = [&](const ControlFlowBodyPtr& arm) {
    auto statements = CompletePeerPath(owner->func_type_, completion_op).Run(arm->stmts_);
    return arm->WithStmts(EnsureFlatSeqStmts(statements, arm->stmts_));
  };
  branch->then_body_ = complete(original->then_body_);
  branch->else_body_ = complete(else_body);
  statements.back() = branch;
  auto result = MutableCopy(owner);
  result->body_ = SeqStmts::Flatten(std::move(statements), owner->span_);
  return result;
}

// Each lane is planned in its original lexical scope. The endpoint has a
// single terminal subblock branch, so the arms can share exactly the prefix
// whose physical commands agree on both paths.
FunctionPtr JoinLanes(const FunctionPtr& then_plan, const FunctionPtr& else_plan, const char* completion_op) {
  auto left = transform_utils::FlattenToStmts(then_plan->body_);
  auto right = transform_utils::FlattenToStmts(else_plan->body_);
  CHECK(!left.empty() && left.size() == right.size())
      << "Peer local lane schedules disagree before the branch";
  const auto a = As<IfStmt>(left.back()), b = As<IfStmt>(right.back());
  CHECK(a && b && a->HasElse() && b->HasElse() && a->condition_ == b->condition_)
      << "Missing original peer subblock branch";
  for (size_t i = 0; i + 1 < left.size(); ++i) {
    if (left[i] == right[i]) continue;
    // Independently generated SSA definitions cannot be shared across arms.
    const auto lhs = As<EvalStmt>(left[i]), rhs = As<EvalStmt>(right[i]);
    CHECK(lhs && rhs && structural_equal(lhs, rhs)) << "Peer local lane schedules disagree before the branch";
  }
  return CompleteTerminalLanes(then_plan, std::move(left), b->else_body_, completion_op);
}

FunctionPtr RefineStructuredPrefixes(const PhysicalSyncRealization& physical,
                                     const ConservativeSyncAnalysis& analysis, const ImportedLocalSync& imported,
                                     const std::string& target, const SyncNativeReservations& reserved,
                                     const SyncParameterBounds& parameters, bool precise) {
  const auto refine = [&](const FunctionPtr& function, const std::vector<EarlierPeerPrefix>& moves) {
    const auto moved = precise ? MoveEarlierPeerPrefixes(function, analysis, imported, target, parameters, moves)
                               : function;
    return RefineLocalCompletionPlan(moved, imported.calls, target, reserved);
  };
  const auto baseline = refine(physical.function, {});
  if (const auto release = TryEarlierReaderReleases(physical, analysis, imported, target, reserved, parameters)) {
    const auto candidate = refine(release->function, release->moves);
    if (OnlyAdvancesReaderRelease(baseline, candidate)) {
      return OmitDrainedWorkEntryPairs(candidate, imported.calls, target, reserved, parameters);
    }
  }
  return OmitDrainedWorkEntryPairs(baseline, imported.calls, target, reserved, parameters);
}

FunctionPtr PlanStructuredEndpoint(const PeerLocalEffects& effects) {
  const auto& imported = *effects.structured;
  const auto& input = effects.lanes.front().input;
  const auto& target = input.hardware_target;
  SyncNativeReservations reserved;
  for (const auto& lane : effects.lanes) {
    for (const auto& [direction, ids] : lane.reservations) {
      reserved[direction].insert(ids.begin(), ids.end());
    }
  }
  const auto bind = [&](const FunctionPtr& logical) {
    return TryLowerClosedPrefixSync(logical, target, std::nullopt, reserved, effects.parameters,
                                   input.block_bounds, &imported);
  };

  // A qualified reader transfer already supplies the release at the original
  // cut. Reserve and verify it with the native claims before attempting any
  // of the whole-endpoint closed-prefix refinements.
  for (const bool precise : {true, false}) {
    std::optional<ConservativeSyncAnalysis> analysis;
    try {
      analysis = AnalyzeLocalRegionPrefixes(imported.owner, target, effects.parameters, input.block_bounds,
                                            {}, {}, &imported, precise);
    } catch (const ValueError&) {
      if (!precise) {
        throw;
      }
      continue;
    }
    if (const auto logical = TryExportLocalReaderBoundary(*analysis)) {
      CheckGeneratedLogicalSync(logical);
      std::optional<PhysicalSyncRealization> regional;
      try {
        regional = bind(logical);
      } catch (const ValueError&) {
        // This binding may need more directional resources than the prefix
        // schedule. The same imported analysis still certifies that schedule.
      }
      if (regional) {
        auto result = MutableCopy(regional->function);
        for (auto& [name, value] : result->attrs_) {
          if (name == kAttrAutosyncRealizationOrder) {
            value = std::string("regional_last_reader");
          }
        }
        return result;
      }
    }

    // Separating captures and waits may require more simultaneously live
    // event IDs. Keep the adjacent-prefix encoding for the remaining classes.
    const auto logical = InsertConservativePrefixes(*analysis);
    CheckGeneratedLogicalSync(logical);
    std::optional<PhysicalSyncRealization> physical;
    try {
      physical = bind(logical);
    } catch (const ValueError&) {
      if (!precise) {
        throw;
      }
    }
    if (physical) {
      return RefineStructuredPrefixes(*physical, *analysis, imported, target, reserved, effects.parameters,
                                      precise);
    }
  }
  CHECK(false) << "No closed-prefix schedule for the imported peer endpoint";
  return nullptr;
}

// The peer importer qualified native commands and original GM effects.
// This composition admits one path with event-only boundary cuts.
struct AuthoredRegionEnvelope {
  std::vector<StmtPtr> prefix;
  std::vector<std::pair<size_t, StmtPtr>> before;
  std::vector<StmtPtr> after;
  StmtPtr terminal;

  FunctionPtr Attach(const FunctionPtr& original, const FunctionPtr& physical,
                     const char* completion_op) const {
    const auto body = transform_utils::FlattenToStmts(physical->body_);
    const size_t entry = before.back().first;
    CHECK(physical->params_ == original->params_ && physical->param_directions_ == original->param_directions_ &&
          body.size() >= entry + 2 && RetainsAuthoredPeerPrefix(prefix, body, entry))
        << "Exact local realization did not retain the original entry cut and its definitions";
    CHECK(structural_equal(body.back(), terminal) &&
          IsOp(transform_utils::GetCallFromStmt(body[body.size() - 2]), completion_op))
        << "Exact local realization did not preserve the authored publication cut before the final drain";
    std::vector<StmtPtr> result;
    size_t start = 0;
    for (const auto& [at, statement] : before) {
      result.insert(result.end(), body.begin() + start, body.begin() + at);
      result.push_back(statement);
      start = at;
    }
    result.insert(result.end(), body.begin() + start, body.end() - 2);
    result.insert(result.end(), after.begin(), after.end());
    result.insert(result.end(), body.end() - 2, body.end());
    auto owner = MutableCopy(physical);
    owner->body_ = SeqStmts::Flatten(std::move(result), original->body_->span_);
    if (!owner->HasAttr(kAttrAutosyncAnalysisPolicy)) {
      owner->attrs_.emplace_back(kAttrAutosyncAnalysisPolicy, std::string(kExactCompactPolicy));
    }
    owner->attrs_.erase(std::remove_if(owner->attrs_.begin(), owner->attrs_.end(), [](const auto& attr) {
                         return attr.first == kAttrAutosyncAccessPrecision;
                       }), owner->attrs_.end());
    owner->attrs_.emplace_back(kAttrAutosyncAccessPrecision, std::string("exact_local_demands"));
    CheckPhysicalSyncResult(owner);
    return owner;
  }
};

}  // namespace

FunctionPtr RealizePeerLocalPlan(const PeerLocalEffects& effects) {
  CHECK(!effects.lanes.empty() && effects.lanes.size() <= 2)
      << "Peer local physical schedule lacks a qualified lane";
  const auto& input = effects.lanes.front().input;
  CHECK(input.owner) << "Peer local physical schedule lacks an endpoint owner";
  const auto& execution = backend::RequireLocalSyncExecutionContract(input.hardware_target);
  CHECK(execution.set_completes_source_prefix && execution.wait_consumes_before_advance &&
        execution.terminal_completion_op)
      << "Unavailable peer local event execution contract";
  auto plan =
      effects.structured ? PlanStructuredEndpoint(effects) : PlanLane(effects.lanes.front(), execution);
  if (effects.structured && effects.structured->terminal_branch) {
    auto body = transform_utils::FlattenToStmts(plan->body_);
    const auto branch = body.empty() ? nullptr : As<IfStmt>(body.back());
    INTERNAL_CHECK(branch && branch->HasElse() &&
                   branch->condition_ == effects.structured->terminal_branch->condition_)
        << "Original terminal peer branches must retain their control cut";
    plan = CompleteTerminalLanes(plan, std::move(body), branch->else_body_, execution.terminal_completion_op);
  } else if (effects.lanes.size() == 2) {
    const auto& other = effects.lanes.back();
    INTERNAL_CHECK(other.input.owner == input.owner && other.input.hardware_target == input.hardware_target);
    plan = JoinLanes(plan, PlanLane(other, execution), execution.terminal_completion_op);
  } else {
    auto completed = MutableCopy(plan);
    completed->body_ = CompletePeerPath(plan->func_type_, execution.terminal_completion_op).Run(plan->body_);
    plan = completed;
  }
  std::set<const Var*> work_ivs;
  for (const auto& lane : effects.lanes) {
    for (const auto& region : lane.regions) {
      if (region.work_loop) {
        work_ivs.insert(region.work_loop->original->loop_var_.get());
      }
    }
  }
  plan = SpecializePeerWorkGuards(plan, work_ivs);
  SyncNativeReservations reservations;
  for (const auto& lane : effects.lanes) {
    for (const auto& [direction, ids] : lane.reservations) {
      reservations[direction].insert(ids.begin(), ids.end());
    }
  }
  plan = FoldVerifiedSyncBranches(plan, input.hardware_target, nullptr, effects.parameters,
                                  input.block_bounds, reservations);
  CheckPhysicalSyncResult(plan);
  return plan;
}

ExactPeerRegionPlan TryRealizeExactPeerRegion(const PeerLocalEffects& effects, const VarPtr& workspace,
                                             const AuthoredGroupLaunch& launch, const GmAliasPartition& gm,
                                             const ExactPeerRegionPlanner& plan_local) {
  if (!plan_local || !effects.structured || effects.structured->terminal_branch || effects.lanes.size() != 1 ||
      std::any_of(effects.gm_phases.begin(), effects.gm_phases.end(),
                  [](const auto& phase) { return !phase.scalar_reads.empty(); })) {
    return {};
  }
  const auto& imported = *effects.structured;
  const auto& owner = imported.owner;
  const auto source = transform_utils::FlattenToStmts(owner->body_);
  if (source.empty() || !As<ReturnStmt>(source.back())) {
    return {};
  }

  AuthoredRegionEnvelope envelope;
  envelope.terminal = source.back();
  std::vector<StmtPtr> local;
  std::set<const Call*> markers;
  std::set<const Var*> ready;
  for (const auto& parameter : owner->params_) ready.insert(parameter.get());
  bool seen_payload = false, setup = false, event = false;
  for (const auto& stmt : source) {
    const auto call = transform_utils::GetCallFromStmt(stmt);
    const auto effect = call ? imported.calls.find(call.get()) : imported.calls.end();
    if (call && cross_core_pipe::IsAuthoredGMProtocolCall(call)) {
      const bool base = IsOp(call, "system.set_ffts");
      const bool wait = IsOp(call, "system.sync_wait");
      const bool signal = IsOp(call, "system.sync_set");
      CHECK(As<EvalStmt>(stmt) && effect != imported.calls.end() && effect->second.statement == stmt.get() &&
            !effect->second.pipe && effect->second.effects.empty() && !effect->second.HasOpaqueProtocol() &&
            !effect->second.authored_prefix_delivery &&
            effect->second.local_completion == ImportedLocalCut::LocalCompletion::Opaque &&
            (base || wait || signal) && (base ? !setup : setup))
          << "Authored peer command is not an independent FFTS setup or boundary event";
      for (const auto& arg : call->args_) {
        CheckSyncScalarReadiness(arg, [&](const VarPtr& var) { return ready.count(var.get()); });
      }
      markers.insert(call.get());
      if (signal) {
        CHECK(seen_payload) << "Authored publication precedes local payloads";
        envelope.after.push_back(stmt);
      } else {
        CHECK(!seen_payload) << "Authored setup or acquire occurs after local payloads";
        envelope.before.emplace_back(local.size(), stmt);
      }
      setup |= base;
      event |= wait || signal;
      continue;
    }
    CHECK(envelope.after.empty() || stmt == source.back())
        << "Authored publication is followed by another original operation";
    const auto assign = As<AssignStmt>(stmt);
    if (!seen_payload && assign && (!call || (effect != imported.calls.end() && !effect->second.pipe &&
                                              !effect->second.HasOpaqueProtocol()))) {
      envelope.prefix.push_back(stmt);
      ready.insert(assign->var_.get());
    } else {
      seen_payload = true;
    }
    local.push_back(stmt);
  }
  if (!setup || !event) {
    return {};
  }
  // A nested/authored cut or implicit transport effect cannot cross this
  // isolated region. Effects of ordinary payloads stay with their analyzer.
  for (const auto& [call, cut] : imported.calls) {
    if (cut.is_transport || cut.authored_prefix_delivery ||
        cut.local_completion != ImportedLocalCut::LocalCompletion::Opaque ||
        ((IsOp(call->op_, "system.set_ffts") || IsOp(call->op_, "system.sync_wait") ||
          IsOp(call->op_, "system.sync_set") || IsOp(call->op_, "system.cacheinvalid") ||
          IsOp(call->op_, "system.fence") || IsOp(call->op_, "system.syncall")) &&
         !markers.count(call))) {
      return {};
    }
  }
  auto projected = MutableCopy(owner);
  projected->body_ = SeqStmts::Flatten(std::move(local), owner->body_->span_);
  var_collectors::VarDefUseCollector uses;
  uses.VisitStmt(projected->body_);
  if (uses.var_uses.count(workspace.get())) {
    return {};
  }
  auto plan = plan_local(projected, launch, gm, effects.lanes.front().reservations);
  if (!plan.function) {
    return plan;
  }
  const auto& target = effects.lanes.front().input.hardware_target;
  const auto& execution = backend::RequireLocalSyncExecutionContract(target);
  try {
    plan.function = envelope.Attach(owner, plan.function, execution.terminal_completion_op);
    CHECK(VerifySyncPlacementResources(owner, plan.function,
                                       {target, owner->func_type_, effects.lanes.front().reservations}))
        << "Authored endpoint attachment violates the selected local event resources";
  } catch (const ValueError& error) {
    plan.function.reset();
    plan.refusal = error.what();
  }
  return plan;
}

}  // namespace pypto::ir::sync
