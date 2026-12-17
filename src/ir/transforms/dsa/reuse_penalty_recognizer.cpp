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
#include <tuple>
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
#include "pypto/ir/transforms/structural_comparison.h"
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

namespace {
enum class PrefetchGmEvidence { DistinctFormals, NoCompatibleWrite, MatDiagnostic };

// A prefetch may issue independently only when its address is available
// without executing the prior visit. Reuse the scalar issue analysis.
bool IndependentPrefetch(const AccessAnalysis& analysis, const CountedLoop* loop, const CallPtr& load,
                         const AccessEndpoint& incoming, const AccessEndpoint& outgoing,
                         PrefetchGmEvidence gm_evidence) {
  const auto source = AsVarLike(load->args_.front());
  if (!source ||
      !(loop ? analysis.IsLoopInvariantValue(source.get(), *loop) : analysis.IsParameter(source.get()))) {
    return false;
  }
  const auto storage = GmStorageKey(source);
  if (!storage) return false;
  if (gm_evidence == PrefetchGmEvidence::MatDiagnostic) {
    // Earlier compatible GM writes can delay a load even when the source
    // is a different formal. A shared loop may also carry an earlier write.
    const auto& writes = analysis.MatGmWritesForExplanation();
    if (writes.size() > kDirectionalAccessLimit ||
        std::any_of(writes.begin(), writes.end(), [&](const auto& write) {
          const bool carried = !incoming.loop_stack.empty() && !write.loop_stack.empty() &&
                               incoming.loop_stack.front() == write.loop_stack.front();
          const auto depth = carried ? std::optional<size_t>(1) : std::nullopt;
          return (carried || write.global_order < outgoing.global_order) &&
                 ControlPathsCompatible(incoming.branch_path, write.branch_path, depth) &&
                 ControlPathsCompatible(outgoing.branch_path, write.branch_path, depth);
        })) {
      return false;
    }
  } else {
    if (!loop) return false;
    if (loop->gm_writes.size() > kDirectionalAccessLimit) return false;
    for (const auto& [written, path] : loop->gm_writes) {
      if (!ControlPathsCompatible(outgoing.branch_path, path, std::nullopt)) continue;
      // Distinct formal GM roots can be independent. Their caller may
      // still alias them. This is only a potential concurrency score.
      if (gm_evidence != PrefetchGmEvidence::DistinctFormals || !written || storage == written ||
          !analysis.UniqueTensorParameter(storage) || !analysis.UniqueTensorParameter(written)) {
        return false;
      }
    }
  }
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
         issue.gm_load_bases.count(source.get());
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
        !IndependentPrefetch(analysis, &loop, call, *next, read, PrefetchGmEvidence::NoCompatibleWrite))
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
            IndependentPrefetch(analysis, &loop, in.call, *in.endpoint, *out.endpoint,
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
             IndependentPrefetch(analysis, &loop, in.call, next, old,
                                 PrefetchGmEvidence::NoCompatibleWrite) &&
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

struct MatIssueContext {
  CallerGmDisjointness& caller;
  const FunctionPtr& function;
  const CountedLoop* loop = nullptr;
};

bool IndependentMatRefill(const AccessAnalysis& analysis, const AccessEndpoint& old,
                          const AccessEndpoint& next, const MatIssueContext& scope) {
  const auto* loop = scope.loop;
  const auto [load, result] = GetStatementCall(next.statement);
  const auto old_result = GetStatementCall(old.statement).second;
  if (!load || !result || !old_result) return false;
  const auto source = AsVarLike(load->args_.front());
  if (!source) return false;
  // Scalar address producers already defined on this path cannot depend on
  // the MTE1 issue. Later definitions must be transparent to the SSA walk.
  struct Context {
    const AccessAnalysis& analysis;
    const AccessEndpoint& incoming;
    size_t earlier_node;
    size_t issue_node;
    const Var* earlier_result;
    bool IsParameter(const Var* var) const {
      const auto definition = analysis.DefinitionNode(var);
      return analysis.IsParameter(var) ||
             (As<ScalarType>(var->GetType()) && definition && *definition < earlier_node &&
              analysis.DefinitionCoversPath(var, incoming));
    }
    bool IsLoopInduction(const Var* var) const {
      // All of these loops were qualified on the same concrete visit, even
      // if their trip counts are dynamic.
      return std::any_of(incoming.loop_stack.begin(), incoming.loop_stack.end(), [&](size_t id) {
        return analysis.Loops().at(id).statement->loop_var_.get() == var;
      });
    }
    ExprPtr Definition(const VarPtr& var) const { return analysis.DefinitionOf(var); }
    std::optional<size_t> DefinitionNode(const Var* var) const { return analysis.DefinitionNode(var); }
    bool IsConditionalDefinition(const Var* var) const {
      return !analysis.DefinitionCoversPath(var, incoming);
    }
    std::optional<bool> Stable(const VarPtr&, size_t&) const { return false; }
    const char* StabilityBlocker() const { return "unknown_mat_refill_address"; }
    bool PredecessorLoadCompleted(size_t) const { return false; }
  } context{analysis, next, loop ? loop->node : old.node, next.node, old_result.get()};
  IssueDependency issue;
  issue.track_tensor_indices = loop != nullptr;
  issue.Visit(load, context);
  if (issue.blocker || issue.reaches_earlier_result || !issue.gm_load_bases.count(source.get())) return false;
  if (!loop) {
    if (issue.gm_load_bases.size() != 1) return false;
    if (!analysis.HasMatGmWriteBetween(old.global_order, next.global_order)) return true;
    if (analysis.MatIssueEffects().size() > kLoopPlacementAccessLimit) return false;
  }
  for (const auto* base : issue.gm_load_bases) {
    if (!base || (base != source.get() && !analysis.IsReadOnlyTensorParameter(base))) return false;
  }
  // Inspect the suffix of this iteration and prefix of its successor under
  // their respective paths. An outbound FIX notification does not consume
  // an MTE1 credit. Inbound waits, barriers and unknown effects block.
  for (const auto& [effect, destination] : analysis.MatIssueEffects()) {
    if (loop) {
      if (effect.node <= loop->node || effect.node >= loop->end_node) continue;
      const bool suffix =
          effect.node > old.node && ControlPathsCompatible(effect.branch_path, old.branch_path, {});
      const bool prefix =
          effect.node < next.node && ControlPathsCompatible(effect.branch_path, next.branch_path, {});
      if (!suffix && !prefix) continue;
    } else if (effect.global_order <= old.global_order || effect.global_order >= next.global_order) {
      continue;
    }
    const auto call = GetStatementCall(effect.statement).first;
    if (!destination) {
      // FindSampledNextVisit checks ALL fences at the exact induction
      // value on each side of the loop boundary.
      if (IsAllPipeBarrier(call)) continue;
      if (IsOp(call, "system.sync_set") &&
          (call->args_.empty() || (call->args_.size() == 1 && As<ConstInt>(call->args_.front()))) &&
          call->GetKwarg<int>("pipe", -1) == static_cast<int>(PipeType::FIX))
        continue;
      return false;
    }
    if (!IsOp(call, "tile.store") ||
        scope.caller.Prove(scope.function, destination, issue.gm_load_bases).size() !=
            issue.gm_load_bases.size())
      return false;
  }
  return true;
}

std::vector<HandoffEvent> MatRefillWindows(size_t interval, const MatRefillTransfer& old,
                                           const MatRefillTransfer& next, uint64_t next_size) {
  const auto& read = *old.read_bytes;
  std::vector<HandoffEvent> events;
  // Both accesses supply lower bounds. Enumerate their actual runs, keeping
  // their relative offsets distinct. The cap bounds solver and trace work.
  for (const auto& range : *next.payload) {
    if (!range.rows || !range.width) continue;
    const auto write = range.CoalesceAdjacent(next_size);
    if (!write || read.rows > (kDirectionalAccessLimit - events.size()) / write->rows) return {};
    for (uint64_t row = 0; row < read.rows; ++row) {
      const auto from = read.offset + row * read.pitch;
      for (uint64_t group = 0; group < write->rows; ++group) {
        const auto to = write->offset + group * write->pitch;
        const dsa::PairedReuseWindow window{{from, from + read.width}, {to, to + write->width}};
        events.push_back({*old.read, *next.load, interval, IterationRelation::Forward, std::nullopt, window});
      }
    }
  }
  return events;
}

// A refill can switch matrix operands. The incoming MTE2 footprint is
// independent of the layout of its later MTE1 read (e.g. a transpose view).
// Use the last read on each outgoing path and the first load per incoming
// path. The path sample is one positive witness, never an exclusion proof.
void RecognizeCarriedMatRefills(const FunctionPtr& func, CallerGmDisjointness& caller,
                                const AllocationPlan& plan, const AccessAnalysis& analysis,
                                ReusePenaltyPolicy& policy, std::vector<PairKey>& stream_pairs,
                                ReuseRecognitionWork* work) {
  const auto& transfers = analysis.MatRefillTransfers();
  if (analysis.HasEarlyExit() || analysis.ExceedsDirectionalControlDepth() || !analysis.HasRepeatingLoop() ||
      transfers.size() > kLoopPlacementAccessLimit ||
      analysis.MatIssueEffects().size() > kLoopPlacementAccessLimit)
    return;

  struct Member {
    size_t id;
    size_t stream;
    MemorySpace side;
    const AccessEndpoint* load;
    const AccessEndpoint* read;
  };
  using Path = std::tuple<size_t, std::vector<size_t>, std::vector<BranchChoice>>;
  std::map<Path, size_t> first_load, last_read;
  std::map<std::pair<const Var*, MemorySpace>, size_t> streams;
  std::vector<Member> members;
  for (const auto& [id, t] : transfers) {
    if (!t.load || !t.payload || !t.side || !t.read || analysis.TileEscapes(id)) continue;
    const auto* load = analysis.OperationAt(*t.load);
    const auto* read = analysis.OperationAt(*t.read);
    if (!load || !read || load->loop_stack.empty()) continue;
    const auto call = GetStatementCall(load->statement).first;
    const auto source = call ? AsVarLike(call->args_.front()) : nullptr;
    if (!source || !analysis.IsParameter(source.get())) continue;
    const size_t stream = streams.try_emplace({source.get(), *t.side}, id).first->second;
    members.push_back({id, stream, *t.side, load, read});
    const Path path{stream, load->loop_stack, load->branch_path};
    auto& first = first_load.try_emplace(path, load->node).first->second;
    first = std::min(first, load->node);
    auto& last = last_read[path];
    last = std::max(last, read->node);
  }

  // At most 64 roots and 64 indexed effects. Keep one stream relation
  // per carrying loop, independent of how many paths supply witnesses.
  std::set<std::tuple<size_t, size_t, size_t>> carried;
  size_t budget = 262'144;
  for (const auto& out : members) {
    const auto& prior = transfers.at(out.id);
    if (prior.incomplete || !prior.read_bytes ||
        last_read.at({out.stream, out.load->loop_stack, out.load->branch_path}) != out.read->node)
      continue;
    // Carry across panel visits while retaining the terminal reduction's
    // own loop scope and operand identity.
    const auto owner = out.load->loop_stack.back();
    const auto& loop = analysis.Loops().at(owner);
    if (loop.trip_count && *loop.trip_count < 2) continue;
    for (const auto& in : members) {
      if (!budget || in.side == out.side || in.load->node <= loop.node ||
          first_load.at({in.stream, in.load->loop_stack, in.load->branch_path}) != in.load->node ||
          !HasStrictForwardGap(plan, in.id, out.id) || !policy.Eligible({out.id, in.id}))
        continue;
      if (work) ++work->candidate_pairs;
      const auto& next = transfers.at(in.id);
      if (!IndependentMatRefill(analysis, *out.read, *in.load, {caller, func, &loop})) continue;
      const auto allowance = std::min<size_t>(budget, 32768);
      size_t remaining = allowance;
      const auto visit = FindSampledNextVisit(analysis, *out.read, *in.load, owner, remaining);
      budget -= allowance - remaining;
      if (work) {
        ++work->endpoint_tests;
        work->guard_nodes += allowance - remaining;
        if (!remaining && visit != VisitStatus::Witnessed) ++work->bounded_analysis_fallbacks;
      }
      if (visit != VisitStatus::Witnessed) continue;
      auto windows = MatRefillWindows(out.id, prior, next, plan.intervals[in.id].size);
      for (auto& event : windows) {
        event.relation = IterationRelation::NextIteration;
        event.crossed_loop = owner;
      }
      if (policy.Submit({out.id, in.id}, {ReusePenaltyOrigin::MatTransferRefill, std::move(windows)}))
        carried.emplace(owner, out.stream, in.stream);
    }
  }

  // Alternative transfers can keep a shared loop wait live even when
  // the witnessed byte windows are disjoint. Collect only eligible pairs
  // in those streams. A shared wait does not imply a joint execution.
  if (carried.empty()) return;
  for (const auto& a : members) {
    const auto owner = a.load->loop_stack.back();
    const auto& loop = analysis.Loops().at(owner);
    for (const auto& b : members) {
      if (b.load->node > loop.node && b.load->node < loop.end_node &&
          carried.count({owner, a.stream, b.stream}) && HasStrictForwardGap(plan, b.id, a.id) &&
          policy.Eligible({a.id, b.id}))
        stream_pairs.push_back(NormalizePair(a.id, b.id));
    }
  }
}

void RecognizeMatRefills(const MatIssueContext& context, const AllocationPlan& plan,
                         const AccessAnalysis& analysis, ReusePenaltyPolicy& policy,
                         ReuseRecognitionWork* work) {
  if (analysis.HasEarlyExit() || analysis.ExceedsDirectionalControlDepth()) return;
  // Partial loads can also follow their own operand stream across
  // unrelated transfers. Keep that search and its sample budget separate
  // from adjacent runs, which can refill either side.
  using Scope = std::tuple<std::vector<size_t>, std::vector<BranchChoice>, MemorySpace>;
  struct Event {
    size_t order;
    size_t interval;
    bool read;
  };
  const auto& transfers = analysis.MatRefillTransfers();
  std::map<Scope, std::vector<Event>> scopes;
  for (const auto& [id, transfer] : transfers) {
    if (!transfer.load) continue;
    const auto* load = analysis.OperationAt(*transfer.load);
    if (!load) continue;
    const auto record = [&](MemorySpace side) {
      auto& stream = scopes[{load->loop_stack, load->branch_path, side}];
      stream.push_back({load->global_order, id, false});
      if (transfer.read && !transfer.incomplete && !analysis.TileEscapes(id)) {
        stream.push_back({transfer.read->expression, id, true});
      }
    };
    if (transfer.side && !transfer.incomplete) {
      record(*transfer.side);
      record(MemorySpace::Mat);
    } else {
      // An unclassified refill may belong to either operand stream. It
      // delimits the conservative search even without a byte proof.
      record(MemorySpace::Mat);
      record(MemorySpace::Left);
      record(MemorySpace::Right);
    }
  }
  // Sort each common scope once. For the per-operand streams a
  // refill ends this search opportunity, without proving any read completed.
  size_t same_budget = 262'144;
  size_t combined_budget = 262'144;
  constexpr size_t kScopeSampleBudget = 32'768;
  for (auto& [scope, events] : scopes) {
    const bool combined = std::get<2>(scope) == MemorySpace::Mat;
    auto& function_sample_budget = combined ? combined_budget : same_budget;
    const auto allowance = std::min(kScopeSampleBudget, function_sample_budget);
    size_t sample_budget = allowance;
    std::sort(events.begin(), events.end(), [](const auto& a, const auto& b) { return a.order < b.order; });
    std::optional<size_t> terminal;
    std::optional<VisitStatus> visit_sample;
    const auto offer = [&](size_t prior, size_t incoming) {
      const auto& old = transfers.at(prior);
      const auto& next = transfers.at(incoming);
      if (!next.payload || !next.read || next.incomplete || analysis.TileEscapes(incoming) ||
          !HasStrictForwardGap(plan, prior, incoming) || !policy.Eligible({prior, incoming}))
        return;
      if (work) {
        ++work->candidate_pairs;
        ++work->endpoint_tests;
      }
      const auto* read = analysis.OperationAt(*old.read);
      const auto* load = analysis.OperationAt(*next.load);
      if (!read || !load ||
          !HasVisitEvidence(
              FindSampledForwardVisit(analysis, *old.read, *next.load, visit_sample, sample_budget)) ||
          !IndependentMatRefill(analysis, *read, *load, context))
        return;
      auto windows = MatRefillWindows(prior, old, next, plan.intervals[incoming].size);
      if (windows.empty() && work) ++work->bounded_analysis_fallbacks;
      policy.Submit({prior, incoming}, {ReusePenaltyOrigin::MatTransferRefill, std::move(windows)});
    };
    struct Transition {
      std::vector<size_t> reads;
      std::vector<size_t> fills;
    };
    std::map<size_t, Transition> transitions;
    for (const auto& event : events) {
      const auto& transfer = transfers.at(event.interval);
      if (combined) {
        if (event.read) {
          transitions[transfer.read_epoch].reads.push_back(event.interval);
        } else {
          transitions[transfer.fill_epoch].fills.push_back(event.interval);
        }
      } else if (event.read) {
        terminal = event.interval;
      } else if (const auto prior = std::exchange(terminal, std::nullopt)) {
        const auto& old = transfers.at(*prior);
        if (old.partial || transfer.partial) offer(*prior, event.interval);
      }
    }
    // A read run followed by a fill run can expose more than just the
    // adjacent pair. Never filter on the current solution's collisions.
    // Epochs include accesses in other scopes, so a hidden intermediate
    // fill cannot make two peeled panels look adjacent.
    for (const auto& [epoch, run] : transitions) {
      if (run.reads.empty() || run.fills.empty()) continue;
      if (run.reads.size() > kLoopPlacementAccessLimit / run.fills.size()) {
        if (work) ++work->bounded_analysis_fallbacks;
        continue;
      }
      for (const auto prior : run.reads) {
        for (const auto incoming : run.fills) offer(prior, incoming);
      }
    }
    function_sample_budget -= allowance - sample_budget;
    if (work) {
      work->guard_nodes += allowance - sample_budget;
      if (!sample_budget && visit_sample == VisitStatus::Unknown) ++work->bounded_analysis_fallbacks;
    }
  }
}

bool HasMatIssueOpportunity(const AllocationPlan& plan, const AccessAnalysis& analysis, size_t a, size_t b,
                            const Site& older_read) {
  const auto& transfers = analysis.StagedTransfers();
  const auto& first = transfers.at(a);
  const auto& next = transfers.at(b);
  return a != b && first.load.expression < next.load.expression &&
         plan.effective_lifetimes[a].Overlaps(plan.effective_lifetimes[b]) &&
         HasVisitEvidence(FindVisit(analysis, next.load, older_read, IterationRelation::Forward));
}

// An MTE2 prefetch for a later stage can overlap an MTE1 read of
// the previous stage. Pair by producer stream, independently of MAD
// structure, tile type, loop stride or the number of consumers.
// The index has one entry per (loop, pipeline, GM source, stage).
void RecognizeConcurrentTransfers(const AllocationPlan& plan, const AccessAnalysis& analysis,
                                  ReuseRecognition& result) {
  using Stream = std::tuple<size_t, int32_t, const Var*>;
  std::map<Stream, std::map<int32_t, std::optional<size_t>>> streams;
  const auto& transfers = analysis.StagedTransfers();
  std::map<size_t, size_t> loads;
  std::map<size_t, std::set<size_t>> groups;
  for (const auto& [id, transfer] : transfers) {
    loads.emplace(transfer.load.expression, id);
    if (!transfer.source || !transfer.read || !transfer.last_read) continue;
    const auto* load = analysis.OperationAt(transfer.load);
    const auto* read = analysis.OperationAt(*transfer.read);
    if (!load || !read || load->loop_stack.empty() || load->branch_path != read->branch_path ||
        !analysis.HasStructuralExecution(*load) || !analysis.HasStructuralExecution(*read))
      continue;
    const auto loop = load->loop_stack.back();
    const auto& facts = analysis.Loops().at(loop);
    if (facts.trip_count.value_or(0) < 2 || facts.has_all_pipe_fence) continue;
    for (const auto& [pipeline, stage] : transfer.stages) {
      auto& stream = streams[{loop, pipeline, transfer.source}];
      auto [it, unique] = stream.try_emplace(stage, id);
      if (!unique) it->second.reset();
    }
  }
  for (const auto& [key, stages] : streams) {
    auto previous = stages.end();
    for (auto it = stages.begin(); it != stages.end(); ++it) {
      auto prior = previous;
      previous = it;
      if (prior == stages.end() || !prior->second || !it->second ||
          static_cast<int64_t>(prior->first) + 1 != it->first)
        continue;
      const auto a = *prior->second, b = *it->second;
      const auto& first = transfers.at(a);
      const auto& next = transfers.at(b);
      if (plan.intervals[a].size != plan.intervals[b].size ||
          !HasMatIssueOpportunity(plan, analysis, a, b, *first.read))
        continue;
      const auto last = first.last_consumer, consumer = next.first_consumer;
      if (last == consumer || plan.intervals[last].memory_space != plan.intervals[consumer].memory_space)
        continue;
      result.concurrent_transfers.push_back({a, b, last, consumer});
      auto& members = groups[std::get<0>(key)];
      members.insert(a);
      members.insert(b);
    }
  }
  // Source identity indexes the streams but must never decide search order.
  auto& pairs = result.concurrent_transfers;
  const auto ids = [](const auto& pair) { return std::tie(pair.first, pair.second); };
  std::sort(pairs.begin(), pairs.end(), [&](const auto& a, const auto& b) { return ids(a) < ids(b); });
  pairs.erase(
      std::unique(pairs.begin(), pairs.end(), [&](const auto& a, const auto& b) { return ids(a) == ids(b); }),
      pairs.end());

  // A shorter final visit may be peeled into the enclosing region.
  // Price the first continuing DMA against still-outstanding MTE1 reads.
  // The lexical successor index excludes a different intervening load.
  for (const auto& [loop, members] : groups) {
    size_t end = 0;
    for (auto id : members) end = std::max(end, transfers.at(id).last_read->expression);
    const auto successor = loads.upper_bound(end);
    if (successor == loads.end()) continue;
    const auto to = successor->second;
    const auto& refill = transfers.at(to);
    const auto* incoming = analysis.OperationAt(refill.load);
    if (!incoming || !refill.source || !refill.read) continue;
    const auto continues = [&](size_t id) {
      const auto& source = transfers.at(id);
      const auto* op = analysis.OperationAt(source.load);
      return source.source == refill.source && op->loop_stack.back() == loop &&
             op->loop_stack.size() == incoming->loop_stack.size() + 1 &&
             std::equal(incoming->loop_stack.begin(), incoming->loop_stack.end(), op->loop_stack.begin()) &&
             op->branch_path == incoming->branch_path;
    };
    if (!std::any_of(members.begin(), members.end(), continues)) continue;
    for (auto id : members) {
      if (HasStrictForwardGap(plan, id, to) &&
          HasVisitEvidence(
              FindVisit(analysis, *transfers.at(id).last_read, refill.load, IterationRelation::Forward)))
        result.drain_refills.emplace_back(id, to);
    }
  }
}

bool HasReachingL0Consumers(const AccessAnalysis& analysis, const MatTransferRead& read,
                            const AccessEndpoint& production) {
  const auto& summary = analysis.Summaries()[read.consumer];
  if (summary.unsupported_accesses || summary.accesses.size() > kDirectionalAccessLimit) return false;
  bool producer = false;
  bool consumer = false;
  for (const auto& access : summary.accesses) {
    if (access.global_order < read.site.expression) continue;
    if (access.global_order == read.site.expression) {
      if (producer || access.access_kind != AccessKind::Write || !access.whole_matrix_operand) return false;
      producer = true;
      continue;
    }
    if (access.access_kind == AccessKind::Write) break;
    if (!access.whole_matrix_operand || access.route.resource != AccessResource::MatrixCompute ||
        !CoversControlPath(production, access)) {
      return false;
    }
    consumer |= analysis.HasStructuralExecution(access);
  }
  return producer && consumer;
}

bool HasUnfencedCommonVisit(const AccessAnalysis& analysis, const AccessEndpoint& load,
                            const AccessEndpoint& read) {
  const auto* incoming = analysis.ExecutionAt(load.node);
  const auto* outgoing = analysis.ExecutionAt(read.node);
  const auto* fences = analysis.FencesIn(load.loop_stack);
  if (!incoming || !outgoing) {
    return !fences && load.branch_path.empty() && read.branch_path.empty();
  }
  if (incoming->visits != outgoing->visits) return false;
  const size_t left = incoming->preceding_fences, right = outgoing->preceding_fences;
  for (size_t visit = 0; visit < incoming->visits; ++visit) {
    const auto completed = fences && left < right ? fences->possible_ranges[left][right][visit] : 0;
    if (incoming->must[visit] & outgoing->must[visit] & ~completed) return true;
  }
  return false;
}
}  // namespace

std::optional<MatTransferOverlap> ExplainMatTransferOverlap(const AllocationPlan& plan,
                                                            const AccessAnalysis& analysis, PairKey pair) {
  if (plan.intervals[pair.first].memory_space != MemorySpace::Mat ||
      plan.intervals[pair.second].memory_space != MemorySpace::Mat || analysis.HasEarlyExit() ||
      analysis.HasUnmodelledSync() || analysis.ExceedsDirectionalControlDepth()) {
    return std::nullopt;
  }
  const auto& transfers = analysis.StagedTransfers();
  const auto a = transfers.find(pair.first), b = transfers.find(pair.second);
  if (a == transfers.end() || b == transfers.end() || !a->second.source || !b->second.source) return {};
  if (a->second.load.expression > b->second.load.expression) std::swap(pair.first, pair.second);
  const auto& prior = transfers.at(pair.first);
  const auto& next = transfers.at(pair.second);
  const auto* load = analysis.OperationAt(prior.load);
  const auto* incoming = analysis.OperationAt(next.load);
  if (!load || !incoming || load->loop_stack != incoming->loop_stack ||
      !analysis.HasStructuralExecution(*load) || !analysis.HasStructuralExecution(*incoming)) {
    return {};
  }
  for (size_t id : load->loop_stack) {
    const auto& enclosing = analysis.Loops().at(id);
    if (!enclosing.statement || enclosing.statement->kind_ != ForKind::Sequential ||
        !enclosing.trip_count.value_or(0)) {
      return {};
    }
  }
  const auto* loop = load->loop_stack.empty() ? nullptr : &analysis.Loops().at(load->loop_stack.back());
  const auto& details = analysis.MatTransfersForExplanation();
  const auto old_reads = details.find(pair.first), new_reads = details.find(pair.second);
  if (old_reads == details.end() || new_reads == details.end()) return {};
  const auto complete = [&](size_t id, const MatTransferDetails& stream, const AccessEndpoint& producer) {
    return !analysis.TileEscapes(id) && stream.load_bytes && !stream.incomplete && !stream.reads.empty() &&
           std::all_of(stream.reads.begin(), stream.reads.end(), [&](const auto& read) {
             const auto* op = analysis.OperationAt(read.site);
             return read.bytes && op && producer.global_order < op->global_order &&
                    CoversControlPath(producer, *op) && HasReachingL0Consumers(analysis, read, *op);
           });
  };
  if (!complete(pair.first, old_reads->second, *load) ||
      !complete(pair.second, new_reads->second, *incoming)) {
    return {};
  }
  // The actual read sequence is collected in issue order. Only sites after
  // the incoming load in this scope can be exposed. A shared consumer root
  // anywhere in either stream makes the independent correspondence ambiguous.
  const auto& previous = old_reads->second.reads;
  const auto& following = new_reads->second.reads;
  for (const auto& read : previous) {
    if (std::any_of(following.begin(), following.end(),
                    [&](const auto& peer) { return read.consumer == peer.consumer; })) {
      return {};
    }
  }
  const auto start =
      std::upper_bound(previous.begin(), previous.end(), next.load.expression,
                       [](size_t order, const auto& read) { return order < read.site.expression; });
  const auto call = GetStatementCall(incoming->statement).first;
  if (!call) return {};
  for (auto it = start; it != previous.end(); ++it) {
    const auto* read = analysis.OperationAt(it->site);
    if (HasMatIssueOpportunity(plan, analysis, pair.first, pair.second, it->site) &&
        HasUnfencedCommonVisit(analysis, *incoming, *read) &&
        IndependentPrefetch(analysis, loop, call, *incoming, *read, PrefetchGmEvidence::MatDiagnostic)) {
      auto load_site = next.load;
      load_site.position = OperandPosition::Result;
      return MatTransferOverlap{pair.first, pair.second, it->site,
                                load_site,  *it->bytes,  *new_reads->second.load_bytes};
    }
  }
  return {};
}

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
  if (target && target->toolchain.has_staged_tile_transfer_contract &&
      !func->GetAttr<bool>(kAttrBufferIrSelected, false) && !analysis.HasEarlyExit() &&
      analysis.HasRepeatingLoop() && !analysis.ExceedsDirectionalControlDepth()) {
    RecognizeConcurrentTransfers(allocation_plan, analysis, result);
    WorkspaceReads workspace;
    RecognizeVecStagesAndIndexWorkspace(allocation_plan, analysis, policy, result, workspace, work);
    // A2/A3 calibration, not a physical bank assignment. The separation
    // score is secondary to ordinary reuse and imposes no capacity constraint.
    if (!result.concurrent_transfers.empty())
      result.transfer_boundary = backend.GetMemSize(MemorySpace::Mat) / 2;
    // Loop-local witnesses inspect every statement in the crossed body.
    // Synchronization outside it cannot retire a store between visits.
    RecognizeDynamicStores(func, caller, allocation_plan, analysis, policy, workspace,
                           trace ? &trace->dynamic_stores : nullptr, work);
  }
  if (target && target->toolchain.has_staged_tile_transfer_contract &&
      !func->GetAttr<bool>(kAttrBufferIrSelected, false)) {
    RecognizeMatRefills({caller, func}, allocation_plan, analysis, policy, work);
    RecognizeCarriedMatRefills(func, caller, allocation_plan, analysis, policy, stream_pairs, work);
  }
  // Newly admitted writers must not replace a witness selected by any
  // incumbent family, including those outside the indexed pair search.
  for (auto& [pair, witness] : deferred) policy.Submit(pair, std::move(witness));
  // Preserve all direct evidence, including deferred windows. Submit
  // deduplicates unordered pairs and charges each remaining root pair once.
  for (const auto& pair : stream_pairs) policy.Submit(pair, {ReusePenaltyOrigin::MatStreamOverlap, {}});
  if (trace) trace->models = std::move(models);
  result.penalties = std::move(policy).Finish();
  return result;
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
