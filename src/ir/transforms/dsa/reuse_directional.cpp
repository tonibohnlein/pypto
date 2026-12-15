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

#include "reuse_directional.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string_view>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "reuse_access_analysis.h"
#include "reuse_access_contracts.h"
#include "reuse_access_facts.h"
#include "reuse_control_flow.h"
#include "reuse_execution_paths.h"
#include "reuse_footprint.h"
#include "reuse_witness.h"

namespace pypto::ir::dsa_adapter::reuse_access {

namespace {
bool SameWindow(const std::vector<ExprPtr>& extents, const ExprPtr& tuple) {
  const auto dims = As<MakeTuple>(tuple);
  return dims && AreExprVectorsEqual(extents, dims->elements_);
}

}  // namespace

/// Direct use of the returned tensor proves an SSA dependency. Equal offsets
/// and logical windows on the unchanged ND destination establish the GM RAW.
/// This alone supplies no hardware event for releasing the old local source.
const char* DescribeStoreReload(const RecordedOperation& old, const RecordedOperation& next) {
  const auto& store = old.call;
  const auto& load = next.call;
  if (!store || !load || !IsOp(store, "tile.store") || !IsOp(load, "tile.load") || !old.result ||
      store->args_.size() < 3 || load->args_.size() < 3) {
    return "unknown_value_dependency";
  }
  if (AsVarLike(load->args_[0]) != old.result) return "unknown_gm_alias";

  const auto stored = As<TileType>(store->args_[0]->GetType());
  const auto destination = AsTensorTypeLike(store->args_[2]->GetType());
  const auto version = AsTensorTypeLike(old.result->GetType());
  const auto reloaded = next.result ? As<TileType>(next.result->GetType()) : nullptr;
  const auto offsets = As<MakeTuple>(store->args_[1]);
  if (!stored || !reloaded || !IsOrdinaryNdTensor(destination) || !IsOrdinaryNdTensor(version) || !offsets ||
      stored->dtype_ != destination->dtype_ || reloaded->dtype_ != destination->dtype_ ||
      version->dtype_ != destination->dtype_ || !AreExprVectorsEqual(version->shape_, destination->shape_) ||
      !SameWindow(offsets->elements_, load->args_[1]) ||
      offsets->elements_.size() != destination->shape_.size()) {
    return "proved_ssa_unknown_gm_window";
  }
  if (destination->memref_ && version->memref_) {
    const auto& dest_memref = *destination->memref_;
    const auto& result_memref = *version->memref_;
    if (dest_memref->base_ != result_memref->base_ ||
        !AreExprsEqual(dest_memref->byte_offset_, result_memref->byte_offset_)) {
      return "proved_ssa_unknown_gm_window";
    }
  }
  const auto stored_shape = GetValidShape(stored);
  if (store->args_.size() == 4 && destination->shape_.size() > 2) {
    const auto partition = As<MakeTuple>(store->args_[3]);
    const auto& load_window = load->args_.size() == 4 ? load->args_[3] : load->args_[2];
    return partition && MatchesFlattenedNdShape(partition->elements_, stored_shape) &&
                   MatchesFlattenedNdShape(partition->elements_, GetValidShape(reloaded)) &&
                   SameWindow(partition->elements_, load_window)
               ? "proved_same_gm_raw"
               : "proved_ssa_unknown_gm_window";
  }
  return stored_shape.size() == destination->shape_.size() &&
                 AreExprVectorsEqual(stored_shape, GetValidShape(reloaded))
             ? "proved_same_gm_raw"
             : "proved_ssa_unknown_gm_window";
}

namespace {
/// Follow expressions for index, scalar and predicate dependencies. Treat
/// call results as versioned values, including the initial and yielded
/// versions of IterArgs. Reaching a definition does not prove pipe completion.
bool UsesValue(const ExprPtr& expression, const Var* source, const AccessAnalysis& analysis,
               const CountedLoop* carried, size_t& budget) {
  if (!expression || budget == 0) return false;
  --budget;
  if (const auto ref = AsVarLike(expression); ref && ref.get() == source) return true;
  if (const auto arg = As<IterArg>(expression)) {
    // Same-iteration SSA flow through the incoming carry depends on the
    // iteration number. Its initializer can only identify the first iteration.
    if (!carried) return false;
    if (!carried->statement) return false;
    const auto& args = carried->statement->iter_args_;
    const auto it = std::find(args.begin(), args.end(), arg);
    if (it == args.end()) return false;
    const size_t index = static_cast<size_t>(it - args.begin());
    const auto& yielded = carried->statement->body_->yield_values_;
    return index < yielded.size() && UsesValue(yielded[index], source, analysis, nullptr, budget);
  }
  if (const auto ref = AsVarLike(expression)) {
    return UsesValue(analysis.DefinitionOf(ref), source, analysis, carried, budget);
  }
  if (const auto call = As<Call>(expression)) {
    // Only byte-order-preserving identity views can preserve the direct
    // provenance of a local payload. An arbitrary call is a different result.
    if (!call->args_.empty() &&
        (IsOp(call, "tile.reshape") || IsOp(call, "tile.slice") || IsOp(call, "tile.reinterpret_view") ||
         IsOp(call, "tile.set_validshape") || IsOp(call, "tensor.view") || IsOp(call, "tensor.reshape"))) {
      return UsesValue(call->args_[0], source, analysis, carried, budget);
    }
    return false;
  }
  // Scalar expressions and index tuples can contain nontrivial chains of
  // arithmetic definitions. Walk their immediate operands, preserving the
  // same work budget across fan-out.
  if (const auto binary = std::dynamic_pointer_cast<const BinaryExpr>(expression)) {
    return UsesValue(binary->left_, source, analysis, carried, budget) ||
           UsesValue(binary->right_, source, analysis, carried, budget);
  }
  if (const auto unary = std::dynamic_pointer_cast<const UnaryExpr>(expression)) {
    return UsesValue(unary->operand_, source, analysis, carried, budget);
  }
  if (const auto tuple = As<MakeTuple>(expression)) {
    for (const auto& item : tuple->elements_) {
      if (budget == 0) break;
      if (UsesValue(item, source, analysis, carried, budget)) return true;
    }
  }
  return false;
}

}  // namespace

const char* DirectionalValueDependency(const AccessEndpoint& old, const AccessEndpoint& next,
                                       const AccessAnalysis& analysis, const CountedLoop* carried) {
  const auto [old_call, result] = GetStatementCall(old.statement);
  const auto [next_call, next_result] = GetStatementCall(next.statement);
  if (!old_call || !result || !next_call) return "unknown_value_dependency";
  if (!carried) {
    const auto* raw = DescribeStoreReload({old_call, result, old}, {next_call, next_result, next});
    if (std::string_view(raw) == "proved_same_gm_raw" ||
        std::string_view(raw) == "proved_ssa_unknown_gm_window") {
      return raw;
    }
  }
  if (IsOp(next_call, "tile.load") && next_call->args_.size() >= 2) {
    size_t budget = kGuardExpressionLimit;
    if (UsesValue(next_call->args_[1], result.get(), analysis, carried, budget)) return "proved_index_ssa";
    budget = kGuardExpressionLimit;
    if (UsesValue(next_call->args_[0], result.get(), analysis, carried, budget)) {
      return carried ? "proved_yielded_ssa_unknown_gm_window" : "proved_view_ssa_unknown_gm_window";
    }
  }
  for (const auto& branch : next.branch_path) {
    size_t budget = kGuardExpressionLimit;
    if (UsesValue(analysis.Guards().at(branch.id), result.get(), analysis, carried, budget)) {
      return "proved_predicate_ssa";
    }
  }
  return "unknown_value_dependency";
}

const char* CoversCompletion(const DirectionalAccess& old, const DirectionalAccess& next,
                             const AccessAnalysis& analysis, const ExecutionChoice& before,
                             const ExecutionChoice& after, bool carried) {
  if (old.pipe && old.pipe == next.pipe) return "proved_same_pipe";
  if (HasCompletingFence(old.endpoint, next.endpoint, analysis, before, after, carried)) {
    return "proved_all_pipe_fence";
  }
  return nullptr;
}

bool ConsumesLocalWrite(const DirectionalAccess& old, const DirectionalAccess& next,
                        const AccessAnalysis& analysis) {
  if (old.endpoint.access_kind != AccessKind::Write || next.endpoint.access_kind != AccessKind::Read) {
    return false;
  }
  const auto [old_call, result] = GetStatementCall(old.endpoint.statement);
  const auto next_call = GetStatementCall(next.endpoint.statement).first;
  if (!old_call || !result || !next_call || next_call->args_.empty()) return false;
  // The current exact read contracts use the first operand, or the second
  // operand for col_expand. That SSA payload establishes a read-after-write.
  const size_t payload = IsOp(next_call, "tile.col_expand") ? 1 : 0;
  if (payload >= next_call->args_.size()) return false;
  size_t budget = kGuardExpressionLimit;
  return UsesValue(next_call->args_[payload], result.get(), analysis, nullptr, budget);
}

namespace {
std::vector<ByteSpan> SubtractBytes(const std::vector<ByteSpan>& ranges, ByteSpan covered) {
  std::vector<ByteSpan> uncovered;
  for (const auto& span : ranges) {
    if (!span.Overlaps(covered)) {
      uncovered.push_back(span);
    } else {
      if (span.begin < covered.begin) uncovered.push_back({span.begin, covered.begin});
      if (covered.end < span.end) uncovered.push_back({covered.end, span.end});
    }
  }
  return uncovered;
}

}  // namespace

std::vector<ByteSpan> QualifiedBytes(const DirectionalAccess& anchor,
                                     const std::vector<DirectionalAccess>& accesses,
                                     const ExecutionChoice& choice, const AccessAnalysis& analysis,
                                     bool initial, const char** reason) {
  if (!anchor.bytes || (initial && !anchor.pure_write)) {
    *reason = initial ? "unknown_first_write_coverage" : "unknown_last_access_coverage";
    return {};
  }
  std::vector<ByteSpan> remaining{*anchor.bytes};
  bool concurrent_later_access = false;
  for (const auto& other : accesses) {
    if (&other == &anchor || (!initial && other.initial_only) ||
        (other.bytes && !anchor.bytes->Overlaps(*other.bytes))) {
      continue;
    }
    if (initial ? other.endpoint.node > anchor.endpoint.node : other.endpoint.node <= anchor.endpoint.node) {
      continue;
    }
    if (!ControlPathsCompatible(anchor.endpoint.branch_path, other.endpoint.branch_path, std::nullopt)) {
      continue;
    }
    if (other.endpoint.loop_stack != anchor.endpoint.loop_stack) {
      *reason = "unknown_other_iteration_access";
      return {};
    }
    const auto active = Executes(other.endpoint, choice, analysis);
    if (active == false) continue;
    if (!other.bytes || !active) {
      *reason = initial ? "unknown_prior_access" : "unknown_later_access";
      return {};
    }
    if (!initial && !CoversCompletion(anchor, other, analysis, choice, choice, false) &&
        !ConsumesLocalWrite(anchor, other, analysis)) {
      concurrent_later_access = true;
      continue;
    }
    // Subtract only bytes covered by the other access on this execution.
    // Endpoints come from at most 32 accesses, with no per-byte work.
    remaining = SubtractBytes(remaining, *other.bytes);
    if (remaining.empty()) {
      *reason = initial ? "prior_access_touches_bytes" : "later_completion_covers_bytes";
      return {};
    }
  }
  *reason = initial                   ? "proved_first_definition"
            : concurrent_later_access ? "possibly_outstanding_terminal"
                                      : "proved_last_access";
  return remaining;
}

namespace {
const char* CheckFirstDefinitions(std::vector<ByteSpan> undefined,
                                  const std::vector<DirectionalAccess>& accesses,
                                  const AccessEndpoint& context, const ExecutionChoice& choice,
                                  const AccessAnalysis& analysis) {
  for (const auto& access : accesses) {
    if (undefined.empty()) return nullptr;
    if (access.bytes && std::none_of(undefined.begin(), undefined.end(),
                                     [&](ByteSpan span) { return span.Overlaps(*access.bytes); })) {
      continue;
    }
    if (access.endpoint.loop_stack != context.loop_stack) return "unknown_other_iteration_access";
    const auto active = Executes(access.endpoint, choice, analysis);
    if (active == false) continue;
    if (!active || !access.bytes) return "unknown_first_use_on_incoming_path";
    if (!access.pure_write) return "read_before_first_write";
    undefined = SubtractBytes(undefined, *access.bytes);
  }
  // An execution that never touches these bytes need not initialize them.
  return nullptr;
}

}  // namespace

std::vector<ByteSpan> UniversallyFirstBytes(const DirectionalAccess& next,
                                            const std::vector<DirectionalAccess>& accesses,
                                            const AccessAnalysis& analysis, const char** reason) {
  // A first write covering every other access path has no bypass to
  // check. Require a fully evaluated guard, just as in the scenario walk.
  const auto* execution = analysis.ExecutionAt(next.endpoint.node);
  if (execution && execution->must == execution->may && next.bytes && next.pure_write &&
      &next == &accesses.front() &&
      std::all_of(accesses.begin(), accesses.end(), [&](const DirectionalAccess& other) {
        return CoversControlPath(next.endpoint, other.endpoint);
      })) {
    *reason = "proved_first_definition";
    return {*next.bytes};
  }
  const CountedLoop* unused = nullptr;
  // Use only the writer's guard. An old access's guard must not hide an
  // incoming path on which the write is preceded by a read or another write.
  const auto scenarios = HandoffScenarios(next, next, false, analysis, &unused, reason, true);
  if (scenarios.empty() || !next.bytes) return {};
  std::vector<ByteSpan> common{*next.bytes};
  for (const auto& scenario : scenarios) {
    const auto active = Executes(next.endpoint, scenario.after, analysis);
    if (active == false) continue;
    if (!active) {
      *reason = "unknown_initial_predicate";
      return {};
    }
    const auto first = QualifiedBytes(next, accesses, scenario.after, analysis, true, reason);
    std::vector<ByteSpan> intersection;
    for (const auto& a : common) {
      for (const auto& b : first) {
        if (a.Overlaps(b)) intersection.push_back({std::max(a.begin, b.begin), std::min(a.end, b.end)});
      }
    }
    if (intersection.empty()) return {};
    common = std::move(intersection);
  }
  for (const auto& scenario : scenarios) {
    if (const char* blocker =
            CheckFirstDefinitions(common, accesses, next.endpoint, scenario.after, analysis)) {
      *reason = blocker;
      return {};
    }
  }
  *reason = "proved_first_definition";
  return common;
}

bool IsExternalRoot(const AllocationPlan& plan, size_t interval, const AccessAnalysis& analysis) {
  if (analysis.IsParameterInterval(interval)) return true;
  const auto value = plan.intervals[interval].variable;
  if (!analysis.DefinitionOf(value)) return true;
  const auto base = GetDefinedMemRef(As<TileType>(value->GetType()))->base_.get();
  return plan.declared_allocation_sizes.count(base) != 0;
}

namespace {
bool CanCarryDirectional(const AccessEndpoint& access, const AccessAnalysis& analysis) {
  if (access.loop_stack.size() != 1) return false;
  const auto& loop = analysis.Loops().at(access.loop_stack.front());
  return loop.statement && loop.statement->kind_ == ForKind::Sequential && loop.trip_count &&
         *loop.trip_count > 1 && !loop.has_pipeline_membership;
}

}  // namespace

DirectionalRoles BuildDirectionalRoles(const AllocationPlan& plan, size_t interval,
                                       const AccessAnalysis& analysis, ReuseRecognitionWork* work) {
  DirectionalRoles roles;
  const auto& accesses = analysis.DirectionalAccesses(interval);
  if (accesses.size() > kDirectionalAccessLimit) {
    if (work) ++work->bounded_analysis_fallbacks;
    return roles;
  }
  if (accesses.empty() || IsExternalRoot(plan, interval, analysis)) return roles;
  const ByteSpan whole{0, plan.intervals[interval].size};
  const bool old_is_complete = std::all_of(accesses.begin(), accesses.end(), [](const auto& access) {
    return access.bytes.has_value() && access.pipe.has_value();
  });
  const bool carried = analysis.HasRepeatingLoop();
  for (const auto& access : accesses) {
    if (!access.bytes || !whole.Contains(*access.bytes) ||
        (carried && !CanCarryDirectional(access.endpoint, analysis))) {
      continue;
    }
    const auto call = GetStatementCall(access.endpoint.statement).first;
    if (old_is_complete && access.pipe == PipeType::MTE3 && access.endpoint.access_kind == AccessKind::Read &&
        IsOp(call, "tile.store")) {
      roles.stores.push_back(&access);
    }
    if (access.pure_write && access.pipe == PipeType::V &&
        (IsOp(call, "tile.full") || (!carried && IsOp(call, "tile.muls")))) {
      const char* reason = nullptr;
      const auto initial = UniversallyFirstBytes(access, accesses, analysis, &reason);
      if (initial.size() == 1 && initial.front().Contains(whole)) roles.initial_writes.push_back(&access);
    }
  }
  return roles;
}

bool HasUnresolvedFence(const DirectionalAccess& old, const DirectionalAccess& next,
                        const HandoffScenario& scenario, bool carried, const AccessAnalysis& analysis) {
  for (const auto& fence : analysis.AllPipeFences()) {
    const bool follows_old = old.endpoint.node < fence.node;
    const bool precedes_next = fence.node < next.endpoint.node;
    if (carried ? !follows_old && !precedes_next : !follows_old || !precedes_next) continue;
    // An intervening barrier in a different loop may also complete the old
    // local access. Nested-loop fencing needs a separate execution model.
    if (fence.loop_stack != old.endpoint.loop_stack) {
      // A fence outside the crossed loop cannot intervene between two visits.
      if (carried && old.endpoint.loop_stack.size() == 1 &&
          (fence.loop_stack.empty() || fence.loop_stack.front() != old.endpoint.loop_stack.front())) {
        continue;
      }
      return true;
    }
    if ((follows_old && !Executes(fence, scenario.before, analysis)) ||
        (precedes_next && !Executes(fence, scenario.after, analysis))) {
      return true;
    }
  }
  return false;
}

// The old root can be touched again before the write on the successor
// visit, or the new root after the store on the predecessor visit. In
// either case the proposed two-site handoff would skip an intervening access.
bool HasInterveningLoopAccess(ByteSpan bytes, const std::vector<DirectionalAccess>& accesses,
                              const AccessEndpoint& boundary, const ExecutionChoice& choice,
                              const AccessAnalysis& analysis, bool prefix) {
  return std::any_of(accesses.begin(), accesses.end(), [&](const auto& access) {
    const auto& endpoint = access.endpoint;
    if ((prefix ? endpoint.node >= boundary.node : endpoint.node <= boundary.node) ||
        (access.bytes && !bytes.Overlaps(*access.bytes))) {
      return false;
    }
    if (endpoint.loop_stack != boundary.loop_stack) {
      return !endpoint.loop_stack.empty() && endpoint.loop_stack.front() == boundary.loop_stack.front();
    }
    return Executes(endpoint, choice, analysis) != false;
  });
}

namespace {
using WindowKey = std::array<uint64_t, 4>;

void CollectDirectionalEvents(const AllocationPlan& plan, const AccessAnalysis& analysis,
                              const DirectionalRoles& old, const DirectionalRoles& next, size_t old_interval,
                              size_t new_interval, bool carried, PairHandoff& handoff,
                              std::set<WindowKey>& domains, ReuseRecognitionWork* work) {
  if (old.stores.empty() || next.initial_writes.empty()) return;
  // A fill has no GM, index or value dependency on the store. A multiply
  // needs both its operands from before the store for the same guarantee.
  const auto& accesses = analysis.DirectionalAccesses(old_interval);
  const auto& incoming = analysis.DirectionalAccesses(new_interval);
  const uint64_t old_bytes = plan.intervals[old_interval].size;
  // Rows of one pitched store are consecutive occurrences of the same
  // operand. Qualify all rows together on each visit before deduplication.
  for (size_t begin = 0, end = 0; begin < old.stores.size(); begin = end) {
    const auto* store = old.stores[begin];
    const auto site = store->endpoint.GetSite();
    for (end = begin + 1; end < old.stores.size(); ++end) {
      const auto other = old.stores[end]->endpoint.GetSite();
      if (other.statement != site.statement || other.expression != site.expression ||
          other.operand != site.operand) {
        break;
      }
    }
    for (const auto* write : next.initial_writes) {
      if (work) ++work->endpoint_tests;
      if (!write->bytes || (!carried && store->endpoint.node >= write->endpoint.node)) continue;
      const ByteSpan new_span = *write->bytes;
      const auto writer = GetStatementCall(write->endpoint.statement).first;
      if (IsOp(writer, "tile.muls") &&
          !analysis.OperandsPredateStore(writer, store->endpoint, write->endpoint)) {
        continue;
      }
      // A whole-root exclusion also rules out every narrower byte proof.
      // Do not enumerate positive scenarios again for incompatible visits.
      const auto status = EvaluateHandoff(store->endpoint, write->endpoint, carried, analysis);
      if (status == HandoffStatus::Impossible || status == HandoffStatus::Completed) continue;
      std::set<std::vector<WindowKey>> groups;
      const CountedLoop* crossed = nullptr;
      const char* reason = nullptr;
      for (const auto& scenario : HandoffScenarios(*store, *write, carried, analysis, &crossed, &reason)) {
        if (CoversCompletion(*store, *write, analysis, scenario.before, scenario.after, carried) ||
            HasUnresolvedFence(*store, *write, scenario, carried, analysis)) {
          continue;
        }
        if (carried &&
            HasInterveningLoopAccess(new_span, incoming, store->endpoint, scenario.before, analysis, false)) {
          continue;
        }
        std::vector<WindowKey> fragments;
        for (size_t row = begin; row < end; ++row) {
          const auto terminal =
              QualifiedBytes(*old.stores[row], accesses, scenario.before, analysis, false, &reason);
          for (const auto& span : terminal) {
            if (carried &&
                HasInterveningLoopAccess(span, accesses, write->endpoint, scenario.after, analysis, true)) {
              continue;
            }
            fragments.push_back({span.begin, span.end, new_span.begin, new_span.end});
          }
        }
        // One group denotes simultaneous fragments. Different surviving
        // sets require independent counts even at identical operand sites.
        if (fragments.empty() || !groups.insert(fragments).second) continue;
        for (const auto& window : fragments) {
          const auto [lo, hi, first, last] = window;
          HandoffEvent event{
              site,
              write->endpoint.GetSite(),
              old_interval,
              carried ? IterationRelation::NextIteration : IterationRelation::Forward,
              crossed ? std::optional<size_t>(store->endpoint.loop_stack.front()) : std::nullopt,
              std::nullopt,
              groups.size() - 1};
          if (lo == 0 && hi == old_bytes) {
            // Whole-root overlap subsumes the solver windows. Keep all
            // other sites and groups for profiles of paths that bypass it.
            handoff.origin = ReusePenaltyOrigin::DirectionalWhole;
          } else {
            const WindowKey reversed{first, last, lo, hi};
            if (domains.size() <= kDirectionalAccessLimit) {
              domains.insert(old_interval < new_interval ? window : reversed);
            }
            event.window = dsa::PairedReuseWindow{{lo, hi}, {first, last}};
          }
          handoff.alternatives.push_back(event);
        }
      }
    }
  }
}
}  // namespace

std::optional<PairHandoff> DirectionalPenalty(const AllocationPlan& plan, const AccessAnalysis& analysis,
                                              const DirectionalRoles& earlier, const DirectionalRoles& later,
                                              size_t earlier_interval, size_t later_interval,
                                              ReuseRecognitionWork* work) {
  const bool carried = analysis.HasRepeatingLoop();
  constexpr size_t kEndpointPairLimit = 16;
  const size_t forward_pairs = earlier.stores.size() * later.initial_writes.size();
  const size_t reverse_pairs = carried ? later.stores.size() * earlier.initial_writes.size() : 0;
  if (forward_pairs + reverse_pairs > kEndpointPairLimit) {
    if (work) ++work->bounded_analysis_fallbacks;
    return std::nullopt;
  }
  PairHandoff handoff{ReusePenaltyOrigin::DirectionalWindows, {}};
  // Both directions share one window budget and one cost. Keep witnesses
  // oriented as store-to-fill and count normalized byte domains for the cap.
  std::set<WindowKey> domains;
  if (reverse_pairs) {
    CollectDirectionalEvents(plan, analysis, later, earlier, later_interval, earlier_interval, true, handoff,
                             domains, work);
  }
  if (forward_pairs) {
    CollectDirectionalEvents(plan, analysis, earlier, later, earlier_interval, later_interval, carried,
                             handoff, domains, work);
  }
  if (handoff.origin != ReusePenaltyOrigin::DirectionalWhole && domains.size() > kDirectionalAccessLimit) {
    if (work) ++work->bounded_analysis_fallbacks;
    return std::nullopt;
  }
  if (handoff.alternatives.empty()) return std::nullopt;
  return handoff;
}

// Both accumulator and Vec stores read asynchronously. Evaluate the actual
// issuing pipes and intervening fences independently of the bytes they touch.
ReadCompletion StoreReadCompletion(const DirectionalAccess& old, const DirectionalAccess& next,
                                   const AccessAnalysis& analysis, bool carried) {
  const HandoffScenario scenario{};
  if (const auto* reason = CoversCompletion(old, next, analysis, scenario.before, scenario.after, carried)) {
    return {reason, CompletionState::Complete};
  }
  if (analysis.HasUnmodelledSync()) return {"unmodelled_sync", CompletionState::Unknown};
  if (analysis.AllPipeFences().size() > kDirectionalAccessLimit) {
    return {"fence_analysis_limit", CompletionState::Unknown};
  }
  if (HasUnresolvedFence(old, next, scenario, carried, analysis)) {
    return {"unknown_fence_guard", CompletionState::Unknown};
  }
  return {"potentially_outstanding", CompletionState::PotentiallyOutstanding};
}

}  // namespace pypto::ir::dsa_adapter::reuse_access
