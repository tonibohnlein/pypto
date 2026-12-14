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
  const auto& fences = analysis.AllPipeFences();
  if (fences.size() > kDirectionalAccessLimit) return nullptr;
  for (const auto& fence : fences) {
    if (fence.loop_stack != old.endpoint.loop_stack) continue;
    const bool follows_old = old.endpoint.node < fence.node;
    const bool precedes_next = fence.node < next.endpoint.node;
    if ((!carried && follows_old && precedes_next && Executes(fence, before, analysis) == true) ||
        (carried && ((follows_old && Executes(fence, before, analysis) == true) ||
                     (precedes_next && Executes(fence, after, analysis) == true)))) {
      return "proved_all_pipe_fence";
    }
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
  for (const auto& access : accesses) {
    if (!access.bytes || !whole.Contains(*access.bytes)) continue;
    const auto call = GetStatementCall(access.endpoint.statement).first;
    if (old_is_complete && access.pipe == PipeType::MTE3 && access.endpoint.access_kind == AccessKind::Read &&
        IsOp(call, "tile.store")) {
      roles.stores.push_back(&access);
    }
    if (access.pure_write && access.pipe == PipeType::V &&
        (IsOp(call, "tile.full") || IsOp(call, "tile.muls"))) {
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
    if (fence.loop_stack != old.endpoint.loop_stack) return true;
    if ((follows_old && !Executes(fence, scenario.before, analysis)) ||
        (precedes_next && !Executes(fence, scenario.after, analysis))) {
      return true;
    }
  }
  return false;
}

std::optional<std::vector<dsa::PairedReuseWindow>> DirectionalPenalty(
    const AccessAnalysis& analysis, const DirectionalRoles& old, const DirectionalRoles& next,
    size_t old_interval, uint64_t old_bytes, bool swap_windows, ReuseRecognitionWork* work) {
  // A fill has no GM, index or value dependency on the store. A multiply
  // needs both its operands from before the store for the same guarantee.
  constexpr size_t kEndpointPairLimit = 16;
  if (old.stores.size() * next.initial_writes.size() > kEndpointPairLimit) {
    if (work) ++work->bounded_analysis_fallbacks;
    return std::nullopt;
  }
  std::set<std::array<uint64_t, 4>> window_keys;
  bool exceeded = false;
  const auto& accesses = analysis.DirectionalAccesses(old_interval);
  for (const auto* store : old.stores) {
    for (const auto* write : next.initial_writes) {
      if (work) ++work->endpoint_tests;
      if (!write->bytes || store->endpoint.node >= write->endpoint.node) continue;
      const ByteSpan new_span = *write->bytes;
      const auto writer = GetStatementCall(write->endpoint.statement).first;
      if (IsOp(writer, "tile.muls") &&
          !analysis.OperandsPredateStore(writer, store->endpoint, write->endpoint)) {
        continue;
      }
      const CountedLoop* crossed = nullptr;
      const char* reason = nullptr;
      for (const auto& scenario : HandoffScenarios(*store, *write, false, analysis, &crossed, &reason)) {
        if (CoversCompletion(*store, *write, analysis, scenario.before, scenario.after, false) ||
            HasUnresolvedFence(*store, *write, scenario, false, analysis)) {
          continue;
        }
        const auto terminal = QualifiedBytes(*store, accesses, scenario.before, analysis, false, &reason);
        if (terminal.size() != 1) continue;
        const auto& old_span = terminal.front();
        if (old_span.Contains({0, old_bytes})) return std::vector<dsa::PairedReuseWindow>{};

        // The allocation pair is the unit of cost. Equivalent paths and
        // aliased views provide alternative windows for that same charge.
        const auto first = swap_windows ? new_span : old_span;
        const auto second = swap_windows ? old_span : new_span;
        if (!exceeded) {
          window_keys.insert({first.begin, first.end, second.begin, second.end});
          exceeded = window_keys.size() > kDirectionalAccessLimit;
        }
      }
    }
  }
  if (exceeded && work) ++work->bounded_analysis_fallbacks;
  if (exceeded || window_keys.empty()) return std::nullopt;
  std::vector<dsa::PairedReuseWindow> windows;
  windows.reserve(window_keys.size());
  for (const auto& key : window_keys) {
    windows.push_back({{key[0], key[1]}, {key[2], key[3]}});
  }
  return windows;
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
