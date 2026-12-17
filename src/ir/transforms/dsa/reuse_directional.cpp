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

#include "src/ir/transforms/dsa/reuse_directional.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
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
#include "src/ir/transforms/dsa/reuse_access_analysis.h"
#include "src/ir/transforms/dsa/reuse_access_contracts.h"
#include "src/ir/transforms/dsa/reuse_access_facts.h"
#include "src/ir/transforms/dsa/reuse_control_flow.h"
#include "src/ir/transforms/dsa/reuse_execution_paths.h"
#include "src/ir/transforms/dsa/reuse_footprint.h"
#include "src/ir/transforms/dsa/reuse_witness.h"

namespace pypto::ir::dsa_adapter::reuse_access {

namespace {
const char* DependencyName(ReloadDependency dependency) {
  switch (dependency) {
    case ReloadDependency::UnknownAlias:
      return "unknown_gm_alias";
    case ReloadDependency::VersionOnly:
      return "proved_ssa_unknown_gm_window";
    case ReloadDependency::SameWindow:
      return "proved_same_gm_raw";
    default:
      return "unknown_value_dependency";
  }
}
}  // namespace

const char* DescribeStoreReload(const RecordedOperation& old, const RecordedOperation& next) {
  return DependencyName(ClassifyStoreReload(old.call, old.result, next.call, next.result));
}

namespace {
/// Follow expressions for index, scalar and predicate dependencies. Treat
/// call results as versioned values, including the initial and yielded
/// versions of IterArgs. Reaching a definition does not prove pipe completion.
bool UsesValue(const ExprPtr& expression, const Var* source, const AccessAnalysis& analysis,
               const CountedLoop* carried, size_t& budget) {
  if (!expression || budget == 0) return false;
  --budget;
  if (const auto ref = AsVarLike(expression); ref && ref.get() == source) {
    return true;
  }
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

// A load's address may need a scalar lane produced by the very V operation
// whose input it could overwrite. This rules out independent issue, without
// establishing a general pipe completion or GM alias guarantee.
bool LoadIndexRequiresResult(const AccessEndpoint& old, const AccessEndpoint& next,
                             const AccessAnalysis& analysis) {
  if (old.route.resource != AccessResource::VectorCompute || old.access_kind != AccessKind::Read ||
      next.route.resource != AccessResource::InboundDma || old.loop_stack != next.loop_stack ||
      old.branch_path != next.branch_path || analysis.DirectionalPolicyBlocker()) {
    return false;
  }
  const auto load = GetStatementCall(next.statement).first;
  const auto result = GetStatementCall(old.statement).second;
  if (!result || !IsOp(load, "tile.load") || load->args_.size() < 2) return false;
  const auto id = analysis.IntervalOf(result);
  if (!id || analysis.TileEscapes(*id)) return false;
  const auto& uses = analysis.DirectionalAccesses(*id);
  if (uses.size() > kDirectionalAccessLimit) return false;
  size_t budget = kGuardExpressionLimit;
  const DirectionalAccess* writer = nullptr;
  for (const auto& use : uses) {
    const auto& site = use.endpoint;
    if (site.global_order < old.global_order) continue;
    if (site.global_order >= next.global_order || !budget) break;
    if (site.access_kind == AccessKind::Write) {
      if (site.global_order != old.global_order || site.operand_position != OperandPosition::Result ||
          !use.bytes) {
        return false;
      }
      writer = &use;
      continue;
    }
    if (!writer || !use.bytes || !writer->bytes->Contains(*use.bytes) || site.loop_stack != old.loop_stack ||
        site.branch_path != old.branch_path) {
      continue;
    }
    const auto [read, scalar] = GetStatementCall(site.statement);
    if (scalar && IsOp(read, "tile.read") && read->args_.size() == 2 &&
        AsVarLike(read->args_.front()) == result &&
        UsesValue(load->args_[1], scalar.get(), analysis, nullptr, budget)) {
      return analysis.HasWholeValidityAt(result, writer->endpoint,
                                         writer->overwrite && writer->overwrite->declares_descriptor);
    }
  }
  return false;
}

const char* DirectionalValueDependency(const AccessEndpoint& old, const AccessEndpoint& next,
                                       const AccessAnalysis& analysis, const CountedLoop* carried) {
  const auto [old_call, result] = GetStatementCall(old.statement);
  const auto [next_call, next_result] = GetStatementCall(next.statement);
  if (!old_call || !result || !next_call) return "unknown_value_dependency";
  if (!carried) {
    const auto raw = ClassifyStoreReload(old_call, result, next_call, next_result);
    if (raw == ReloadDependency::SameWindow || raw == ReloadDependency::VersionOnly) {
      return DependencyName(raw);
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
  const auto payload = next.endpoint.GetSite();
  if (!old_call || !result || !next_call || payload.position != OperandPosition::Argument ||
      payload.operand >= next_call->args_.size() || next.initial_only ||
      !ArgEffectReads(GetArgumentEffect(next_call, payload.operand))) {
    return false;
  }
  // 'next' is a recorded physical read with exact bytes, so its own
  // operand may witness the dependency through a storage-preserving view.
  const auto& input = next_call->args_[payload.operand];
  if (!SameAllocation(AsVarLike(input), result)) return false;
  size_t budget = kGuardExpressionLimit;
  return UsesValue(input, result.get(), analysis, nullptr, budget);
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

template <typename Active, typename Completed>
std::vector<ByteSpan> QualifyBytes(const DirectionalAccess& anchor,
                                   const std::vector<DirectionalAccess>& accesses, bool initial,
                                   const Active& executes, const Completed& completed, const char** reason,
                                   ReuseRecognitionWork* work) {
  if (!anchor.bytes || (initial && !anchor.pure_write)) {
    *reason = initial ? "unknown_first_write_coverage" : "unknown_last_access_coverage";
    return {};
  }
  std::vector<ByteSpan> remaining{*anchor.bytes};
  bool concurrent_later_access = false;
  for (const auto& other : accesses) {
    if (work) ++work->directional_byte_probes;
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
    const auto active = executes(other.endpoint);
    if (active == false) continue;
    if (!other.bytes || !active) {
      *reason = initial ? "unknown_prior_access" : "unknown_later_access";
      return {};
    }
    if (!initial && !completed(other)) {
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

}  // namespace

std::vector<ByteSpan> QualifiedBytes(const DirectionalAccess& anchor,
                                     const std::vector<DirectionalAccess>& accesses,
                                     const ExecutionChoice& choice, const AccessAnalysis& analysis,
                                     bool initial, const char** reason) {
  const auto active = [&](const AccessEndpoint& endpoint) { return Executes(endpoint, choice, analysis); };
  const auto completed = [&](const DirectionalAccess& other) {
    return CoversCompletion(anchor, other, analysis, choice, choice, false) ||
           CompletionOrdered(analysis.Order(), anchor.endpoint, other.endpoint) ||
           ConsumesLocalWrite(anchor, other, analysis);
  };
  return QualifyBytes(anchor, accesses, initial, active, completed, reason, nullptr);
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

bool IsDirectionalStore(const DirectionalAccess& access) {
  return access.pipe == PipeType::MTE3 && access.endpoint.access_kind == AccessKind::Read &&
         access.endpoint.operand_index == 0 &&
         IsOp(GetStatementCall(access.endpoint.statement).first, "tile.store");
}

// A loop constrains only roots touched in its body. Never mix scopes
// within a root, or infer a successor for a concurrent or unknown loop.
VisitDomain DirectionalDomain(const AccessAnalysis& analysis, size_t interval) {
  const auto& accesses = analysis.DirectionalAccesses(interval);
  if (accesses.empty() || accesses.size() > kDirectionalAccessLimit) return VisitDomain::Unsupported;
  const auto& scope = accesses.front().endpoint.loop_stack;
  if (std::any_of(accesses.begin(), accesses.end(),
                  [&](const auto& a) { return a.endpoint.loop_stack != scope; })) {
    return VisitDomain::Unsupported;
  }
  for (size_t id : scope) {
    const auto& loop = analysis.Loops().at(id);
    if (!loop.statement || loop.statement->kind_ != ForKind::Sequential || !loop.trip_count ||
        *loop.trip_count == 0 || loop.has_pipeline_membership) {
      return VisitDomain::Unsupported;
    }
    if (*loop.trip_count > 1) {
      return scope.size() == 1 ? VisitDomain::Adjacent : VisitDomain::Unsupported;
    }
  }
  return VisitDomain::Single;
}

size_t DirectionalVisits(const AccessEndpoint& endpoint, const AccessAnalysis& analysis) {
  if (const auto* execution = analysis.ExecutionAt(endpoint.node)) return execution->visits;
  if (endpoint.loop_stack.size() == 1) {
    const auto count = analysis.Loops().at(endpoint.loop_stack.front()).trip_count;
    if (count && *count <= kLoopIterationLimit) return *count;
  }
  return 1;
}

namespace {
uint16_t ExecutionBits(const AccessEndpoint& endpoint, size_t visit, uint16_t assignments,
                       const AccessAnalysis& analysis, bool possible) {
  if (const auto* execution = analysis.ExecutionAt(endpoint.node)) {
    return (possible ? execution->may : execution->must)[visit];
  }
  // The index is omitted for unguarded functions. An absent conditional
  // entry supplies no proof of execution or bypass.
  return possible || endpoint.branch_path.empty() ? assignments : 0;
}

size_t FencesAfter(const FenceIntervals& fences, size_t node) {
  return std::upper_bound(fences.nodes.begin(), fences.nodes.end(), node) - fences.nodes.begin();
}

size_t FencesBefore(const FenceIntervals& fences, size_t node) {
  return std::lower_bound(fences.nodes.begin(), fences.nodes.end(), node) - fences.nodes.begin();
}

std::vector<DirectionalRoles::TerminalFragment> BuildTerminalFragments(
    const DirectionalAccess& store, const std::vector<DirectionalAccess>& accesses,
    const AccessAnalysis& analysis, size_t visits, uint16_t assignments, ReuseRecognitionWork* work) {
  const auto* fences = analysis.FencesIn(store.endpoint.loop_stack);
  const size_t begin = fences ? FencesAfter(*fences, store.endpoint.node) : 0;
  std::map<std::pair<uint64_t, uint64_t>, VisitMasks> states;
  for (size_t visit = 0; visit < visits; ++visit) {
    const auto executing = ExecutionBits(store.endpoint, visit, assignments, analysis, false);
    for (uint32_t bit = 1; bit <= executing; bit <<= 1) {
      if (!(executing & bit)) continue;
      if (work) ++work->directional_terminal_states;
      const auto active = [&](const AccessEndpoint& endpoint) -> std::optional<bool> {
        if (ExecutionBits(endpoint, visit, assignments, analysis, false) & bit) return true;
        if (!(ExecutionBits(endpoint, visit, assignments, analysis, true) & bit)) return false;
        return std::nullopt;
      };
      const auto completed = [&](const DirectionalAccess& other) {
        if (store.pipe == other.pipe || CompletionOrdered(analysis.Order(), store.endpoint, other.endpoint)) {
          return true;
        }
        if (!fences) return false;
        if (work) ++work->directional_fence_queries;
        const size_t end = FencesBefore(*fences, other.endpoint.node);
        return begin < end && (fences->ranges[begin][end][visit] & bit) != 0;
      };
      const char* reason = nullptr;
      for (const auto span : QualifyBytes(store, accesses, false, active, completed, &reason, work)) {
        states[{span.begin, span.end}][visit] |= static_cast<uint16_t>(bit);
      }
    }
  }
  std::vector<DirectionalRoles::TerminalFragment> fragments;
  fragments.reserve(states.size());
  for (const auto& [span, mask] : states) fragments.push_back({{span.first, span.second}, mask});
  return fragments;
}
}  // namespace

const char* InitialOverwriteBlocker(const DirectionalAccess& access, VisitDomain domain,
                                    const AccessAnalysis& analysis) {
  if (!access.overwrite) return "unproved_overwrite_effects";
  if (access.overwrite->reads_inputs && domain != VisitDomain::Single) return "potentially_repeating_loop";
  const auto [call, result] = GetStatementCall(access.endpoint.statement);
  if (!result ||
      !analysis.HasWholeValidityAt(result, access.endpoint, access.overwrite->declares_descriptor)) {
    return "unproved_descriptor_validity";
  }
  if (access.overwrite->reads_inputs) {
    for (const auto& argument : call->args_) {
      const auto input = AsVarLike(argument);
      if (input && As<TileType>(input->GetType()) && !analysis.HasWholeValidityAt(input, access.endpoint)) {
        return "unproved_descriptor_validity";
      }
    }
  }
  return nullptr;
}

const char* OverwriteIssueBlocker(size_t old_interval, const DirectionalAccess& terminal,
                                  const DirectionalAccess& initial, const AccessAnalysis& analysis) {
  if (initial.overwrite && initial.overwrite->reads_inputs &&
      !analysis.OperandsPredateStore(GetStatementCall(initial.endpoint.statement).first, terminal.endpoint,
                                     initial.endpoint, old_interval)) {
    return "unproved_pre_store_operand_version";
  }
  return nullptr;
}

std::vector<const DirectionalAccess*> CollectInitialOverwrites(const std::vector<DirectionalAccess>& accesses,
                                                               ByteSpan whole, VisitDomain domain,
                                                               const AccessAnalysis& analysis,
                                                               bool extension) {
  std::vector<const DirectionalAccess*> writes;
  for (const auto& access : accesses) {
    if (!access.bytes || !whole.Contains(*access.bytes) || !access.overwrite ||
        access.overwrite->extension != extension || InitialOverwriteBlocker(access, domain, analysis)) {
      continue;
    }
    const char* reason = nullptr;
    const auto initial = UniversallyFirstBytes(access, accesses, analysis, &reason);
    if (initial.size() == 1 && initial.front().Contains(whole)) writes.push_back(&access);
  }
  return writes;
}

DirectionalRoles BuildDirectionalRoles(const AllocationPlan& plan, size_t interval,
                                       const AccessAnalysis& analysis, VisitDomain domain,
                                       ReuseRecognitionWork* work) {
  DirectionalRoles roles;
  const auto& accesses = analysis.DirectionalAccesses(interval);
  if (accesses.empty() || analysis.BooleanParameters().size() > kBooleanParameterLimit ||
      IsExternalRoot(plan, interval, analysis)) {
    return roles;
  }
  roles.visits = DirectionalVisits(accesses.front().endpoint, analysis);
  roles.assignment_mask = static_cast<uint16_t>((1U << (1U << analysis.BooleanParameters().size())) - 1);

  const ByteSpan whole{0, plan.intervals[interval].size};
  const bool old_is_complete = std::all_of(accesses.begin(), accesses.end(), [](const auto& access) {
    return access.bytes.has_value() && access.pipe.has_value();
  });
  roles.domain = domain;
  for (const auto& access : accesses) {
    if (!access.bytes || !whole.Contains(*access.bytes)) {
      continue;
    }
    if (old_is_complete && IsDirectionalStore(access)) {
      roles.stores.push_back({&access, BuildTerminalFragments(access, accesses, analysis, roles.visits,
                                                              roles.assignment_mask, work)});
    }
  }
  roles.initial_writes = CollectInitialOverwrites(accesses, whole, domain, analysis, false);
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

// A fence in a different iteration domain cannot be mapped to either
// visit's mask. Retain the conservative range exclusion for such fences.
bool HasForeignFence(const AccessEndpoint& old, const AccessEndpoint& next, bool carried,
                     const AccessAnalysis& analysis, const FenceIntervals* scope,
                     ReuseRecognitionWork* work) {
  const auto& fences = analysis.AllPipeFences();
  if ((scope ? scope->nodes.size() : 0) == fences.size()) return false;
  for (const auto& fence : fences) {
    if (work) ++work->directional_fence_queries;
    if (fence.loop_stack == old.loop_stack) continue;
    const bool follows = old.node < fence.node;
    const bool precedes = fence.node < next.node;
    if (!carried && follows && precedes) return true;
    if (carried && (follows || precedes) && !fence.loop_stack.empty() &&
        fence.loop_stack.front() == old.loop_stack.front()) {
      return true;
    }
  }
  return false;
}

size_t NextVisit(size_t visit, size_t visits, bool carried) {
  return carried && visits > 1 ? visit + 1 : visit;
}

VisitMasks OutstandingVisits(const DirectionalAccess& store, const DirectionalAccess& write,
                             const DirectionalRoles& old, const AccessAnalysis& analysis, bool carried,
                             ReuseRecognitionWork* work) {
  VisitMasks result{};
  const auto* scope = analysis.FencesIn(store.endpoint.loop_stack);
  if (HasForeignFence(store.endpoint, write.endpoint, carried, analysis, scope, work)) return result;
  const size_t left = scope ? FencesAfter(*scope, store.endpoint.node) : 0;
  const size_t right = scope ? FencesBefore(*scope, write.endpoint.node) : 0;
  for (size_t visit = 0; visit < old.visits; ++visit) {
    const size_t after = NextVisit(visit, old.visits, carried);
    if (after == old.visits) break;
    if (work) ++work->directional_visit_pairs;
    auto active = ExecutionBits(store.endpoint, visit, old.assignment_mask, analysis, false) &
                  ExecutionBits(write.endpoint, after, old.assignment_mask, analysis, false);
    if (scope) {
      // Positive evidence needs a proved bypass of every in-range fence.
      // The must-only range used by whole-root exclusion would miss unknowns.
      if (work) ++work->directional_fence_queries;
      const auto& may = scope->possible_ranges;
      if (carried) {
        active &= ~(may[left].back()[visit] | may.front()[right][after]);
      } else if (left < right) {
        active &= ~may[left][right][visit];
      }
    }
    result[visit] = static_cast<uint16_t>(active);
  }
  return result;
}

VisitMasks InterveningVisits(ByteSpan bytes, const std::vector<DirectionalAccess>& accesses,
                             const AccessEndpoint& boundary, const DirectionalRoles& root,
                             const AccessAnalysis& analysis, bool prefix, ReuseRecognitionWork* work) {
  VisitMasks result{};
  // The root inventory is in traversal order and shares the crossed loop.
  if (prefix ? accesses.front().endpoint.node >= boundary.node
             : accesses.back().endpoint.node <= boundary.node) {
    return result;
  }
  for (const auto& access : accesses) {
    if (work) ++work->directional_intervening_probes;
    if ((prefix ? access.endpoint.node >= boundary.node : access.endpoint.node <= boundary.node) ||
        (access.bytes && !bytes.Overlaps(*access.bytes))) {
      continue;
    }
    for (size_t visit = 0; visit < root.visits; ++visit) {
      result[visit] |= ExecutionBits(access.endpoint, visit, root.assignment_mask, analysis, true);
    }
  }
  return result;
}

struct ActiveFragment {
  WindowKey window;
  VisitMasks visits;
};

bool AnyVisit(const VisitMasks& visits) {
  return std::any_of(visits.begin(), visits.end(), [](uint16_t active) { return active != 0; });
}

void CollectDirectionalEvents(const AllocationPlan& plan, const AccessAnalysis& analysis,
                              const DirectionalRoles& old, const DirectionalRoles& next, size_t old_interval,
                              size_t new_interval, bool carried, PairHandoff& handoff,
                              std::set<WindowKey>& domains, ReuseRecognitionWork* work, bool extension) {
  const auto& writes = extension ? next.extended_writes : next.initial_writes;
  if (old.stores.empty() || writes.empty()) return;
  const auto& accesses = analysis.DirectionalAccesses(old_interval);
  const auto& incoming = analysis.DirectionalAccesses(new_interval);
  const uint64_t old_bytes = plan.intervals[old_interval].size;
  for (size_t begin = 0, end = 0; begin < old.stores.size(); begin = end) {
    const auto& store = *old.stores[begin].access;
    const auto site = store.endpoint.GetSite();
    // Rows of one pitched store share an occurrence. Keep their simultaneous
    // fragments together, in the same order as the original physical reads.
    for (end = begin + 1; end < old.stores.size(); ++end) {
      const auto other = old.stores[end].access->endpoint.GetSite();
      if (other.statement != site.statement || other.expression != site.expression ||
          other.operand != site.operand) {
        break;
      }
    }
    for (const auto* write : writes) {
      if (work) ++work->endpoint_tests;
      if (!write->bytes || store.endpoint.loop_stack != write->endpoint.loop_stack ||
          (!carried && store.endpoint.node >= write->endpoint.node)) {
        continue;
      }
      const ByteSpan new_span = *write->bytes;
      if (OverwriteIssueBlocker(old_interval, store, *write, analysis)) continue;
      const auto relation = carried ? IterationRelation::NextIteration : IterationRelation::Forward;
      // The conservative prefilter admits all later visits. OutstandingVisits
      // below checks the adjacency and matching guards of the concrete event.
      const auto prefilter = carried ? IterationRelation::LaterVisit : relation;
      if (ClassifyHandoff(analysis, store.endpoint, write->endpoint, prefilter).blocker) continue;
      auto active = OutstandingVisits(store, *write, old, analysis, carried, work);
      if (!AnyVisit(active)) continue;
      if (carried) {
        const auto suffix =
            InterveningVisits(new_span, incoming, store.endpoint, next, analysis, false, work);
        for (size_t visit = 0; visit < old.visits; ++visit) active[visit] &= ~suffix[visit];
        if (!AnyVisit(active)) continue;
      }
      std::vector<ActiveFragment> fragments;
      for (size_t row = begin; row < end; ++row) {
        for (const auto& fragment : old.stores[row].fragments) {
          VisitMasks states{};
          const auto prefix = carried ? InterveningVisits(fragment.bytes, accesses, write->endpoint, old,
                                                          analysis, true, work)
                                      : VisitMasks{};
          for (size_t visit = 0; visit < old.visits; ++visit) {
            const size_t after = NextVisit(visit, old.visits, carried);
            if (after == old.visits) break;
            states[visit] = active[visit] & fragment.states[visit] & ~prefix[after];
          }
          if (AnyVisit(states)) {
            fragments.push_back(
                {{fragment.bytes.begin, fragment.bytes.end, new_span.begin, new_span.end}, states});
          }
        }
      }
      if (fragments.empty()) continue;
      const auto emit = [&](const std::vector<WindowKey>& windows, size_t group) {
        for (const auto& window : windows) {
          const auto [lo, hi, first, last] = window;
          HandoffEvent event{
              site,
              write->endpoint.GetSite(),
              old_interval,
              relation,
              carried ? std::optional<size_t>(store.endpoint.loop_stack.front()) : std::nullopt,
              std::nullopt,
              group};
          if (lo == 0 && hi == old_bytes) {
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
      };
      std::vector<WindowKey> windows;
      windows.reserve(fragments.size());
      if (std::all_of(fragments.begin(), fragments.end(), [&](const ActiveFragment& fragment) {
            return fragment.visits == fragments.front().visits;
          })) {
        // The ordinary case has one set of simultaneous fragments across
        // all live visits. No individual Boolean scenario is reconstructed.
        for (const auto& fragment : fragments) windows.push_back(fragment.window);
        emit(windows, 0);
        continue;
      }
      // Visit/assignment order determines group numbering. Keep the group
      // identities stable even when different paths give the same windows.
      std::set<std::vector<WindowKey>> groups;
      for (size_t visit = 0; visit < old.visits; ++visit) {
        for (uint32_t bit = 1; bit <= active[visit]; bit <<= 1) {
          if (!(active[visit] & bit)) continue;
          windows.clear();
          for (const auto& fragment : fragments) {
            if (fragment.visits[visit] & bit) windows.push_back(fragment.window);
          }
          if (!windows.empty() && groups.insert(windows).second) emit(windows, groups.size() - 1);
        }
      }
    }
  }
}
}  // namespace

std::optional<PairHandoff> DirectionalPenalty(const AllocationPlan& plan, const AccessAnalysis& analysis,
                                              const DirectionalRoles& earlier, const DirectionalRoles& later,
                                              size_t earlier_interval, size_t later_interval,
                                              ReuseRecognitionWork* work, bool extension) {
  if (earlier.domain == VisitDomain::Unsupported || earlier.domain != later.domain) return std::nullopt;
  const bool carried = earlier.domain == VisitDomain::Adjacent;
  constexpr size_t kEndpointPairLimit = 16;
  const size_t forward_pairs = earlier.stores.size() * later.initial_writes.size();
  const size_t reverse_pairs = carried ? later.stores.size() * earlier.initial_writes.size() : 0;
  const size_t new_pairs = extension ? earlier.stores.size() * later.extended_writes.size() : 0;
  if (extension && new_pairs == 0) return std::nullopt;
  if (forward_pairs + reverse_pairs + new_pairs > kEndpointPairLimit) {
    if (work) ++work->bounded_analysis_fallbacks;
    return std::nullopt;
  }
  PairHandoff handoff{ReusePenaltyOrigin::DirectionalWindows, {}};
  // Both directions share one window budget and one cost. Keep witnesses
  // oriented as store-to-fill and count normalized byte domains for the cap.
  std::set<WindowKey> domains;
  if (!extension && reverse_pairs) {
    CollectDirectionalEvents(plan, analysis, later, earlier, later_interval, earlier_interval, true, handoff,
                             domains, work, false);
  }
  if (extension || forward_pairs) {
    CollectDirectionalEvents(plan, analysis, earlier, later, earlier_interval, later_interval, carried,
                             handoff, domains, work, extension);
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
                                   const AccessAnalysis& analysis, bool carried,
                                   const HandoffScenario& scenario) {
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

ReadCompletion ForwardStoreReadCompletion(const DirectionalAccess& old, const DirectionalAccess& next,
                                          const AccessAnalysis& analysis, const ExecutionChoice& first) {
  if (CompletionOrdered(analysis.Order(), old.endpoint, next.endpoint)) {
    return {"proved_ordered_completion", CompletionState::Complete};
  }
  if (analysis.HasSyncBetween(old.endpoint.global_order, next.endpoint.global_order)) {
    return {"unmodelled_sync", CompletionState::Unknown};
  }
  if (analysis.HasAllPipeFenceBetween(old.endpoint.global_order, next.endpoint.global_order)) {
    if (analysis.AllPipeFences().size() > kDirectionalAccessLimit) {
      return {"fence_analysis_limit", CompletionState::Unknown};
    }
    if (const auto* reason = CoversCompletion(old, next, analysis, first, first, false)) {
      return {reason, CompletionState::Complete};
    }
    if (HasUnresolvedFence(old, next, {first, first}, false, analysis)) {
      return {"unknown_fence_guard", CompletionState::Unknown};
    }
  }
  return {"potentially_outstanding", CompletionState::PotentiallyOutstanding};
}

}  // namespace pypto::ir::dsa_adapter::reuse_access
