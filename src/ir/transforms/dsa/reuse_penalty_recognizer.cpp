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

#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"

#include <algorithm>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/dsa/caller_gm_disjointness.h"
#include "src/ir/transforms/dsa/dynamic_store_reuse.h"
#include "src/ir/transforms/dsa/reuse_access_analysis.h"
#include "src/ir/transforms/dsa/reuse_access_contracts.h"
#include "src/ir/transforms/dsa/reuse_access_facts.h"
#include "src/ir/transforms/dsa/reuse_accumulator.h"
#include "src/ir/transforms/dsa/reuse_candidates.h"
#include "src/ir/transforms/dsa/reuse_directional.h"
#include "src/ir/transforms/dsa/reuse_execution_paths.h"
#include "src/ir/transforms/dsa/reuse_footprint.h"
#include "src/ir/transforms/dsa/reuse_frontier.h"
#include "src/ir/transforms/dsa/reuse_handoff.h"
#include "src/ir/transforms/dsa/reuse_issue_dependency.h"
#include "src/ir/transforms/dsa/reuse_mat_transfers.h"
#include "src/ir/transforms/dsa/reuse_penalty_policy.h"
#include "src/ir/transforms/dsa/reuse_recognition.h"
#include "src/ir/transforms/dsa/reuse_witness.h"

namespace pypto::ir::dsa_adapter {

namespace reuse_access {
// Complexity. Let V be the statements of one InCore function, E its
// dependency edges, D its control nesting depth, A its recorded allocation
// accesses, a_i the accesses of allocation i, k the fixed number of abstract
// access resources (`kResourceCount`), and C the allocation pairs the sweep
// examines.
//
//   access collection + ordering index   O(D * (V + E) + k * (V + E))
//   completion frontiers                 O(sum_i a_i^2)
//   pair enumeration (indexed sweep)     O(B log B + k^2 * C)
//
// The D factor is the per-region dependency graph: one region's construction
// aggregates the uses and defs of each top-level statement's whole subtree, so
// a statement is walked once per enclosing region. The DSL caps nesting well
// below 20, so this is a small constant in practice.
//
// Ordering is answered in O(1) by a chain-cover reachability index rather than
// by per-statement transitive predecessor sets. The frontier scans are
// pairwise because a chain runs through both arms of a branch: reachability
// alone would order two accesses that never execute together, so each pair
// also needs its control paths compared. The initial frontier scans all
// accesses of its allocation. Promotion can examine |terminal(u)| * |initial(v)|
// endpoint pairs in each direction for each enumerated allocation pair.
//
// C counts candidate pairs, including those whose last use and definition
// coincide. Promotion can reject a candidate for overlapping effective
// lifetimes, a hard separation, a shared statement or incompatible paths.
// C is Theta(B^2) in the worst case for B reusable buffers, and so is
// the reported set, which no pair enumeration can beat. The sweep's value is
// that C collapses to near zero when the kernel has no cross-resource reuse,
// where an all-pairs scan would still pay Theta(B^2). Nothing here performs a
// nested traversal of the full IR for each candidate pair.

PrefetchSource ResolvePrefetchSource(const AccessAnalysis& analysis, const CountedLoop* loop,
                                     const CallPtr& load) {
  const auto source = AsVarLike(load->args_.front());
  if (!source ||
      !(loop ? analysis.IsLoopInvariantValue(source.get(), *loop) : analysis.IsParameter(source.get()))) {
    return {};
  }
  return {source.get(), GmStorageKey(source)};
}

bool HasIndependentPrefetchAddress(const AccessAnalysis& analysis, const CountedLoop* loop,
                                   const CallPtr& load, const AccessEndpoint& incoming,
                                   const AccessEndpoint& outgoing, const Var* source) {
  struct Context {
    const AccessAnalysis& analysis;
    const CountedLoop* loop;
    const AccessEndpoint& incoming;
    size_t earlier_node;
    size_t issue_node;
    const Var* earlier_result = nullptr;
    bool IsParameter(const Var* var) const {
      return loop ? analysis.IsLoopInvariantValue(var, *loop) : analysis.IsParameter(var);
    }
    bool IsLoopInduction(const Var* var) const { return loop && loop->statement->loop_var_.get() == var; }
    ExprPtr Definition(const VarPtr& var) const { return analysis.DefinitionOf(var); }
    std::optional<size_t> DefinitionNode(const Var* var) const { return analysis.DefinitionNode(var); }
    bool IsConditionalDefinition(const Var* var) const {
      return analysis.IsConditionalDefinition(var, incoming);
    }
    std::optional<bool> Stable(const VarPtr&, size_t&) const { return false; }
    const char* StabilityBlocker() const { return "cross_visit_tile"; }
    bool PredecessorLoadCompleted(size_t) const { return false; }
  } context{analysis, loop, incoming, outgoing.node, incoming.node};
  IssueDependency issue;
  issue.Visit(load, context);
  return !issue.blocker && !issue.reaches_earlier_result && issue.gm_load_bases.size() == 1 &&
         issue.gm_load_bases.count(source);
}

namespace {
enum class PrefetchGmEvidence { DistinctFormals, NoCompatibleWrite };

bool IndependentPrefetch(const AccessAnalysis& analysis, const CountedLoop& loop, const CallPtr& load,
                         const AccessEndpoint& incoming, const AccessEndpoint& outgoing,
                         PrefetchGmEvidence gm_evidence) {
  const auto source = ResolvePrefetchSource(analysis, &loop, load);
  if (!source.storage || loop.gm_writes.size() > kDirectionalAccessLimit) return false;
  for (const auto& [written, path] : loop.gm_writes) {
    if (!ControlPathsCompatible(outgoing.branch_path, path, std::nullopt)) continue;
    // Distinct formal GM roots can be independent. Their caller may
    // still alias them. This is only a potential concurrency score.
    if (gm_evidence != PrefetchGmEvidence::DistinctFormals || !written || source.storage == written ||
        !analysis.UniqueTensorParameter(source.storage) || !analysis.UniqueTensorParameter(written)) {
      return false;
    }
  }
  return HasIndependentPrefetchAddress(analysis, &loop, load, incoming, outgoing, source.value);
}

// Index first inbound DMAs, last outbound DMAs and private vector workspace
// by stage. A live-in has no local creation and a payload has its own write.
// Neither is a private workspace read. Ambiguous paths fail closed.
struct StageAccess {
  size_t id;
  const AccessEndpoint* endpoint;
  CallPtr call;
};
struct WorkspaceUse {
  StageAccess site;
  bool single_use;
  bool dense_descriptor;
};
struct StageBoundary {
  std::vector<StageAccess> loads, stores;
  std::vector<WorkspaceUse> workspace;
  std::vector<const AccessEndpoint*> workspace_sites;
};

bool IsScratchOperand(const DirectionalAccess& access, const CallPtr& call) {
  const auto& endpoint = access.endpoint;
  const auto* entry = call ? LookupOpEntry(call->op_) : nullptr;
  return access.pipe == PipeType::V && entry && endpoint.operand_position == OperandPosition::Argument &&
         endpoint.operand_index < call->args_.size() && entry->GetIRStage() == OpIRStage::Functional &&
         !entry->GetCrossCoreRole() &&
         entry->GetLaneInvariantArgKind(endpoint.operand_index) == LaneInvariantArg::Scratch &&
         !entry->IsWorkspaceArg(endpoint.operand_index);
}

std::vector<WorkspaceUse> TerminalWorkspaceUses(const AllocationPlan& plan, size_t id,
                                                const AccessAnalysis& analysis,
                                                const std::vector<DirectionalAccess>& accesses) {
  const auto& root = plan.intervals[id];
  if (analysis.TileEscapes(id)) return {};
  const auto declaration = As<Call>(analysis.DefinitionOf(root.variable));
  if (!declaration ||
      FootprintAnalysis::ResolveAccessEvidence(declaration, {root.variable}) !=
          ExecutionMemoryAccessEvidence::NoAccess ||
      std::any_of(declaration->args_.begin(), declaration->args_.end(),
                  [](const auto& argument) { return As<TileType>(argument->GetType()) != nullptr; })) {
    return {};
  }
  const auto& scope = accesses.front().endpoint.loop_stack;
  if (scope.empty()) return {};
  const auto& loop = analysis.Loops().at(scope.back());
  if (!loop.statement || loop.statement->kind_ != ForKind::Sequential || loop.has_all_pipe_fence ||
      loop.trip_count.value_or(0) < 2) {
    return {};
  }
  std::vector<WorkspaceUse> uses;
  for (const auto& access : accesses) {
    const auto& endpoint = access.endpoint;
    const auto call = GetStatementCall(endpoint.statement).first;
    if (endpoint.loop_stack != scope || !IsScratchOperand(access, call)) return {};
    const auto operand = AsVarLike(call->args_[endpoint.operand_index]);
    if (!operand || analysis.IntervalOf(operand) != id) return {};
    const bool dense = SingleVecStorage(operand) &&
                       IsWholeDenseVecView(operand, root.size, analysis.Footprints().Views()) &&
                       analysis.HasWholeValidityAt(operand, endpoint);
    // Both phases of a scratch operand have the same guarded native use.
    const auto site = endpoint.GetSite();
    if (std::none_of(uses.begin(), uses.end(), [&](const auto& use) {
          const auto prior = use.site.endpoint->GetSite();
          return site.statement == prior.statement && site.expression == prior.expression &&
                 site.operand == prior.operand;
        })) {
      uses.push_back({{id, &endpoint, call}, accesses.size() == 1, dense});
    }
  }
  std::vector<WorkspaceUse> terminal;
  for (auto it = uses.begin(); it != uses.end(); ++it) {
    if (std::none_of(std::next(it), uses.end(), [&](const auto& later) {
          return MayExecuteOnSameVisit(analysis, *it->site.endpoint, *later.site.endpoint);
        })) {
      terminal.push_back(*it);
    }
  }
  return terminal;
}

bool HasDemotableStageSeparation(const AllocationPlan& plan, size_t first, size_t second) {
  if (first == second || plan.effective_lifetimes[first].Overlaps(plan.effective_lifetimes[second])) {
    return false;
  }
  const auto pair = NormalizePair(first, second);
  const auto key = std::pair{pair.first, pair.second};
  const auto it = std::lower_bound(plan.separations.begin(), plan.separations.end(), key,
                                   [](const auto& separation, const auto& ids) {
                                     return std::pair{separation.first, separation.second} < ids;
                                   });
  return it != plan.separations.end() && std::make_pair(it->first, it->second) == key &&
         it->reasons.size() == 1 && it->reasons.front() == AllocationSeparationReason::PipelineStage;
}

// A reduction with an opaque workspace can still have an exact payload
// read. Use the operand index without promoting its whole-operation frontier.
// Walk only the bounded, contiguous issue prefix immediately after the loop.
// A missing node, control transfer or unproved DMA ends that prefix.
void RecognizeExitRefills(const AllocationPlan& plan, const AccessAnalysis& analysis,
                          ReusePenaltyPolicy& policy, size_t prior, const DirectionalAccess& last,
                          bool workspace, size_t& budget, ReuseRecognitionWork* work) {
  const auto& read = last.endpoint;
  if (read.loop_stack.empty() || read.access_kind != AccessKind::Read ||
      read.operand_position != OperandPosition::Argument || analysis.TileEscapes(prior))
    return;
  const auto& loop = analysis.Loops().at(read.loop_stack.back());
  if (!loop.statement || loop.has_pipeline_membership || !loop.statement->attrs_.empty() ||
      loop.trip_count.value_or(0) < 2 || !loop.gm_writes.empty())
    return;
  const auto [begin, end] = analysis.DenseVectorReads(read.global_order);
  if (!workspace && std::none_of(begin, end, [&](const auto& entry) {
        return entry.second.statement == read.node && entry.second.operand == read.operand_index;
      }))
    return;
  const auto [op, result] = GetStatementCall(read.statement);
  if (!op || !result || read.operand_index >= op->args_.size() || analysis.IntervalOf(result) == prior)
    return;
  const auto source = AsVarLike(op->args_[read.operand_index]);
  if (!source || analysis.IntervalOf(source) != prior ||
      !IsWholeDenseVecView(source, plan.intervals[prior].size, analysis.Footprints().Views()) ||
      !analysis.HasWholeValidityAt(source, read) ||
      std::count_if(op->args_.begin(), op->args_.end(), [&](const auto& arg) {
        const auto v = AsVarLike(arg);
        return v && analysis.IntervalOf(v) == prior;
      }) != 1)
    return;
  std::optional<VisitStatus> sample;
  for (size_t i = 0; i < kDirectionalAccessLimit; ++i) {
    // VisitRegionStatement inserts a synthetic exit after a nonempty
    // compound statement. It summarizes the body, but issues no operation.
    const auto* next = analysis.OperationAtNode(loop.end_node + 1 + i);
    if (!next || next->loop_stack.size() + 1 != read.loop_stack.size() ||
        next->branch_path != read.branch_path)
      break;
    const auto [call, value] = GetStatementCall(next->statement);
    if (!call || !value || call->HasAttr(kPipelineMembershipAttr)) break;
    if (!IsOp(call, "tile.load")) {
      if (FootprintAnalysis::ResolveAccessEvidence(call, {value}) !=
              ExecutionMemoryAccessEvidence::Functional ||
          !SingleVecStorage(value))
        break;
      continue;
    }
    const auto id = analysis.IntervalOf(value);
    if (!id || call->args_.empty() || !SingleVecStorage(value) || plan.intervals[*id].variable != value ||
        IsExternalRoot(plan, *id, analysis) ||
        !analysis.Footprints().WholeAlignedLoad(value, plan.intervals[*id].size) ||
        !IndependentPrefetch(analysis, loop, call, *next, read, PrefetchGmEvidence::NoCompatibleWrite))
      break;
    const auto& writes = analysis.DirectionalAccesses(*id);
    if (writes.empty() || writes.front().endpoint.node != next->node ||
        writes.front().pipe != PipeType::MTE2 || !writes.front().pure_write)
      break;
    const auto load = writes.front().endpoint.GetSite();
    if (!analysis.Footprints()
             .QualifyAccess(call, As<TileType>(value->GetType()), load, PipeType::MTE2)
             .ordinary_dma)
      break;
    if (work) ++work->endpoint_tests;
    if (!HasVisitEvidence(FindSampledForwardVisit(analysis, read.GetSite(), load, sample, budget))) break;
    if (!HasStrictForwardGap(plan, prior, *id) || !policy.Eligible({prior, *id})) continue;
    if (work) ++work->candidate_pairs;
    std::optional<dsa::PairedReuseWindow> window;
    if (!workspace) {
      window = dsa::PairedReuseWindow{{0, plan.intervals[prior].size}, {0, plan.intervals[*id].size}};
    }
    policy.Submit({prior, *id},
                  {ReusePenaltyOrigin::VectorReadRefill,
                   {{read.GetSite(), load, prior, IterationRelation::Forward, std::nullopt, window}}});
  }
}

void RecognizeVecStagesAndIndexWorkspace(const AllocationPlan& plan, const AccessAnalysis& analysis,
                                         ReusePenaltyPolicy& policy, ReuseRecognition& result,
                                         WorkspaceReads& workspace, ReuseRecognitionWork* work) {
  if (analysis.HasUnmodelledSync()) return;
  using Group = std::pair<size_t, int32_t>;
  std::map<Group, std::map<int32_t, StageBoundary>> groups;
  size_t exit_budget = 262'144;
  std::set<size_t> incomplete_scopes;
  for (size_t id = 0; id < plan.intervals.size(); ++id) {
    const auto& root = plan.intervals[id];
    if (root.memory_space != MemorySpace::Vec) continue;
    const auto& accesses = analysis.DirectionalAccesses(id);
    if (accesses.empty()) continue;
    for (const auto& access : accesses) {
      const auto& endpoint = access.endpoint;
      if (endpoint.loop_stack.empty()) continue;
      const auto loop_id = endpoint.loop_stack.back();
      if (accesses.size() > kDirectionalAccessLimit) incomplete_scopes.insert(loop_id);
      const auto call = GetStatementCall(endpoint.statement).first;
      if (!IsScratchOperand(access, call)) continue;
      // Record the physical site before testing privacy or layout. An
      // escaped later workspace still prevents an earlier wrap witness.
      for (const auto& [group, stage] :
           ParsePipelineMembership(call->GetAttr<std::string>(kPipelineMembershipAttr, ""))) {
        auto& sites = groups[{loop_id, group}][stage].workspace_sites;
        if (sites.size() <= kDirectionalAccessLimit &&
            (sites.empty() || sites.back()->node != endpoint.node)) {
          sites.push_back(&endpoint);
        }
      }
    }
    if (accesses.size() > kDirectionalAccessLimit || IsExternalRoot(plan, id, analysis)) continue;
    const auto ref = SingleVecStorage(root.variable);
    if (!ref || ref->size_ != root.size || ConstantValue(ref->byte_offset_) != 0) continue;
    bool terminal_workspace = false;
    for (auto& use : TerminalWorkspaceUses(plan, id, analysis, accesses)) {
      const auto loop_id = use.site.endpoint->loop_stack.back();
      const auto site = use.site.endpoint->GetSite();
      if (use.dense_descriptor && site.phase == AccessKind::Read &&
          !use.site.call->HasAttr(kPipelineMembershipAttr)) {
        const auto& call = use.site.call;
        const auto source =
            analysis.Footprints()
                .QualifyAccess(call, As<TileType>(call->args_[site.operand]->GetType()), site, PipeType::V)
                .scratch_source;
        const auto input = source && *source < call->args_.size() ? AsVarLike(call->args_[*source]) : nullptr;
        if (input && analysis.HasWholeValidityAt(input, *use.site.endpoint)) {
          workspace.emplace(site.expression, std::pair{id, site});
          terminal_workspace |= use.site.endpoint == &accesses.back().endpoint;
        }
      }
      for (const auto& [group, stage] :
           ParsePipelineMembership(use.site.call->GetAttr<std::string>(kPipelineMembershipAttr, ""))) {
        groups[{loop_id, group}][stage].workspace.push_back(use);
      }
    }
    RecognizeExitRefills(plan, analysis, policy, id, accesses.back(), terminal_workspace, exit_budget, work);
    for (bool first : {true, false}) {
      const auto& access = first ? accesses.front() : accesses.back();
      const auto& op = access.endpoint;
      if (op.loop_stack.empty() || op.access_kind != (first ? AccessKind::Write : AccessKind::Read)) continue;
      const auto loop_id = op.loop_stack.back();
      const auto& loop = analysis.Loops().at(loop_id);
      if (!loop.statement || loop.statement->kind_ != ForKind::Sequential || loop.has_all_pipe_fence ||
          loop.trip_count.value_or(0) < 2)
        continue;
      const auto call = GetStatementCall(op.statement).first;
      if (!call || call->args_.empty()) continue;
      const bool store = access.pipe == PipeType::MTE3 && IsOp(call, "tile.store") && op.operand_index == 0;
      if (first ? (access.pipe != PipeType::MTE2 || !IsOp(call, "tile.load")) : !store) continue;
      // Stores can be outside the scheduling tags. The source descriptor
      // identifies which stage produced the drained allocation.
      const auto source = AsVarLike(call->args_[0]);
      if (store && (!source || !SingleVecStorage(source))) continue;
      const auto producer = store ? As<Call>(analysis.DefinitionOf(source)) : call;
      if (!producer) continue;
      for (const auto& [group, stage] :
           ParsePipelineMembership(producer->GetAttr<std::string>(kPipelineMembershipAttr, ""))) {
        auto& boundary = groups[{loop_id, group}][stage];
        auto& sites = first ? boundary.loads : boundary.stores;
        sites.push_back({id, &op, call});
      }
    }
  }
  for (const auto& [key, stages] : groups) {
    const auto& loop = analysis.Loops().at(key.first);
    for (const auto& [stage, sites] : stages) {
      if (sites.loads.empty() || sites.loads.size() > kDirectionalAccessLimit) continue;
      const auto earlier = [](const StageAccess& a, const StageAccess& b) {
        return a.endpoint->global_order < b.endpoint->global_order;
      };
      const auto& in = *std::min_element(sites.loads.begin(), sites.loads.end(), earlier);
      if (!sites.stores.empty()) {
        const auto& out = *std::max_element(sites.stores.begin(), sites.stores.end(), earlier);
        const auto read = out.endpoint->GetSite(), write = in.endpoint->GetSite();
        if (work) ++work->endpoint_tests;
        if (HasStrictForwardGap(plan, in.id, out.id) &&
            HasVisitEvidence(FindVisit(analysis, read, write, IterationRelation::NextIteration, key.first)) &&
            IndependentPrefetch(analysis, loop, in.call, *in.endpoint, *out.endpoint,
                                PrefetchGmEvidence::DistinctFormals)) {
          const HandoffEvent event{read,      write,       out.id, IterationRelation::NextIteration,
                                   key.first, std::nullopt};
          policy.Submit({in.id, out.id}, {ReusePenaltyOrigin::DynamicStore, {event}});
        }
      }
    }
    if (stages.size() < 2) continue;
    const auto qualify = [&](const StageAccess& out, const StageAccess& in, bool extension) {
      const auto& old = *out.endpoint;
      const auto& next = *in.endpoint;
      if (work) ++work->endpoint_tests;
      return old.global_order > next.global_order && old.loop_stack == next.loop_stack &&
             !ClassifyHandoff(analysis, old, next, IterationRelation::NextIteration).blocker &&
             IndependentPrefetch(analysis, loop, in.call, next, old, PrefetchGmEvidence::NoCompatibleWrite) &&
             ClassifyRecurringGuard(
                 analysis, loop, old, next,
                 extension ? RecurringGuardMode::AllowExactMasks : RecurringGuardMode::InvariantOnly) !=
                 RecurringGuard::Unproved;
    };
    const auto emit = [&](const StageAccess& out, int32_t out_stage, const StageAccess& in,
                          int32_t in_stage) {
      const auto& old = *out.endpoint;
      const auto read = old.GetSite(), write = in.endpoint->GetSite();
      result.pipeline_turnovers.push_back({out.id,
                                           in.id,
                                           key.first,
                                           key.second,
                                           out_stage,
                                           in_stage,
                                           old.branch_path.empty() || !old.branch_path.back().alternative,
                                           {read.statement, read.expression, read.operand},
                                           {write.statement, write.expression, write.operand}});
    };
    size_t load_count = 0, workspace_count = 0;
    for (const auto& [stage, boundary] : stages) {
      static_cast<void>(stage);
      load_count += boundary.loads.size();
      workspace_count += boundary.workspace_sites.size();
    }
    const auto incumbent_stage = [](const auto& item) {
      const auto& boundary = item.second;
      return !boundary.loads.empty() || !boundary.stores.empty() ||
             std::any_of(boundary.workspace.begin(), boundary.workspace.end(),
                         [](const auto& use) { return use.single_use; });
    };
    const auto first = std::find_if(stages.begin(), stages.end(), incumbent_stage);
    const auto last = std::find_if(stages.rbegin(), stages.rend(), incumbent_stage);
    const auto incumbent_reads =
        last == stages.rend() ? 0
                              : std::count_if(last->second.workspace.begin(), last->second.workspace.end(),
                                              [](const auto& use) { return use.single_use; });
    for (const auto& [stage, boundary] : stages) {
      for (const auto& use : boundary.workspace) {
        const auto& out = use.site;
        bool incumbent = false;
        if (use.single_use && first != stages.end() && last != stages.rend() && first->first != stage &&
            stage == last->first && static_cast<size_t>(incumbent_reads) <= kDirectionalAccessLimit &&
            first->second.loads.size() <= kDirectionalAccessLimit) {
          for (const auto& in : first->second.loads) {
            if (!qualify(out, in, false)) continue;
            emit(out, stage, in, first->first);
            incumbent = true;
          }
        }
        if (incumbent || !use.dense_descriptor || load_count > kDirectionalAccessLimit ||
            workspace_count > kDirectionalAccessLimit || incomplete_scopes.count(key.first)) {
          continue;
        }
        const auto& terminal = *out.endpoint;
        const bool has_later_use = std::any_of(stages.begin(), stages.end(), [&](const auto& item) {
          return std::any_of(item.second.workspace_sites.begin(), item.second.workspace_sites.end(),
                             [&](const auto* later) {
                               return terminal.global_order < later->global_order &&
                                      MayExecuteOnSameVisit(analysis, terminal, *later);
                             });
        });
        if (has_later_use) continue;
        // The next visit's first compatible prefetch is chosen by issue
        // site. Unrelated stage tags do not establish an ordering edge.
        const StageAccess* earliest = nullptr;
        int32_t earliest_stage = 0;
        for (const auto& [candidate_stage, candidates] : stages) {
          if (candidate_stage == stage) continue;
          for (const auto& in : candidates.loads) {
            if ((!earliest || in.endpoint->global_order < earliest->endpoint->global_order) &&
                HasDemotableStageSeparation(plan, out.id, in.id) && qualify(out, in, true)) {
              earliest = &in;
              earliest_stage = candidate_stage;
            }
          }
        }
        if (earliest) emit(out, stage, *earliest, earliest_stage);
      }
    }
  }
}

}  // namespace

ReuseRecognition RecognizeFromAccesses(const FunctionPtr& func, const backend::Backend& backend,
                                       const AllocationPlan& allocation_plan, const AccessAnalysis& analysis,
                                       ReuseEnumeration enumeration, CallerGmDisjointness& caller,
                                       ReuseRecognitionWork* work, RecognitionTrace* trace) {
  auto models = BuildFrontiers(allocation_plan, analysis, work);
  ReusePenaltyPolicy policy(allocation_plan, trace ? &trace->pairs : nullptr);
  auto deferred = EnumerateCandidates(policy, allocation_plan, models, analysis, enumeration,
                                      trace ? &trace->pairs : nullptr, work);

  RecognizeAccumulatorHandoffs(func, allocation_plan, analysis, caller, policy, work);

  ReuseRecognition result;
  std::vector<PairKey> stream_pairs;
  const auto* target = backend.GetExtension<backend::AscendTargetSpec>();
  const bool staged_tiles = target && target->toolchain.has_staged_tile_transfer_contract &&
                            !func->GetAttr<bool>(kAttrBufferIrSelected, false);
  if (staged_tiles && !analysis.HasEarlyExit() && analysis.HasRepeatingLoop() &&
      !analysis.ExceedsDirectionalControlDepth()) {
    RecognizeConcurrentTransfers(allocation_plan, analysis, result);
    WorkspaceReads workspace;
    RecognizeVecStagesAndIndexWorkspace(allocation_plan, analysis, policy, result, workspace, work);
    // Loop-local witnesses inspect every statement in the crossed body.
    // Synchronization outside it cannot retire a store between visits.
    RecognizeDynamicStores(func, caller, allocation_plan, analysis, policy, workspace,
                           trace ? &trace->dynamic_stores : nullptr, work);
  }
  if (staged_tiles) {
    RecognizeMatTransfers(func, caller, allocation_plan, analysis, policy, stream_pairs, work);
  }
  // Newly admitted writers must not replace a witness selected by any
  // incumbent family, including those outside the indexed pair search.
  for (auto& [pair, witness] : deferred) policy.Submit(pair, std::move(witness));
  // Preserve all direct evidence, including deferred windows. Submit
  // deduplicates unordered pairs and charges each remaining root pair once.
  for (const auto& pair : stream_pairs) policy.Submit(pair, {ReusePenaltyOrigin::MatStreamOverlap, {}});
  if (trace) trace->models = std::move(models);
  return std::move(policy).Finish(std::move(result), backend);
}
}  // namespace reuse_access

const char* ReusePenaltyOriginName(ReusePenaltyOrigin origin) {
  switch (origin) {
    case ReusePenaltyOrigin::Legacy:
      return "legacy";
    case ReusePenaltyOrigin::ExplicitNdStore:
      return "explicit_nd_store";
    case ReusePenaltyOrigin::OperandRoles:
      return "operand_roles";
    case ReusePenaltyOrigin::DirectionalWhole:
      return "directional_whole";
    case ReusePenaltyOrigin::DirectionalWindows:
      return "directional_windows";
    case ReusePenaltyOrigin::AccumulatorFix:
      return "accumulator_fix";
    case ReusePenaltyOrigin::GuardedAccStore:
      return "guarded_acc_store";
    case ReusePenaltyOrigin::MatrixOperandRefill:
      return "matrix_operand_refill";
    case ReusePenaltyOrigin::MatTransferRefill:
      return "mat_transfer_refill";
    case ReusePenaltyOrigin::MatStreamOverlap:
      return "mat_stream_overlap";
    case ReusePenaltyOrigin::VectorReadRefill:
      return "vector_read_refill";
    case ReusePenaltyOrigin::DynamicStore:
      return "dynamic_store";
  }
  INTERNAL_UNREACHABLE << "Unknown DSA reuse penalty origin";
  return "";
}

std::vector<RecognizedReusePenalty> RecognizeReusePenalties(const FunctionPtr& func,
                                                            const AllocationPlan& allocation_plan,
                                                            const backend::Backend& backend,
                                                            ReuseEnumeration enumeration,
                                                            const ProgramPtr& program) {
  CHECK(!program || (func && program->GetFunction(func->name_) == func))
      << "Caller evidence requires the exact function from the supplied program";
  CallerGmDisjointness caller(program);
  return RecognizeWithCaller(func, allocation_plan, backend, enumeration, caller).penalties;
}

ReuseRecognition RecognizeWithCaller(const FunctionPtr& func, const AllocationPlan& allocation_plan,
                                     const backend::Backend& backend, ReuseEnumeration enumeration,
                                     CallerGmDisjointness& caller, ReuseRecognitionWork* work) {
  if (!func || allocation_plan.intervals.empty()) return {};
  const reuse_access::AccessAnalysis analysis(func, allocation_plan, backend, nullptr, work);
  return reuse_access::RecognizeFromAccesses(func, backend, allocation_plan, analysis, enumeration, caller,
                                             work, nullptr);
}

}  // namespace pypto::ir::dsa_adapter
