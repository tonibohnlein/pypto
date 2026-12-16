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
// A prefetch may issue independently only when its address is available
// without executing the prior visit. Reuse the scalar issue analysis.
bool IndependentPrefetch(const AccessAnalysis& analysis, const CountedLoop& loop, const CallPtr& load,
                         const AccessEndpoint& incoming, const AccessEndpoint& outgoing) {
  const auto source = AsVarLike(load->args_.front());
  if (!source || !analysis.IsLoopInvariantValue(source.get(), loop) ||
      loop.gm_writes.size() > kDirectionalAccessLimit)
    return false;
  const auto storage = GmStorageKey(source);
  if (!storage) return false;
  for (const auto& [written, path] : loop.gm_writes) {
    if (!ControlPathsCompatible(outgoing.branch_path, path, std::nullopt)) continue;
    // Distinct formal GM roots can be independent. Their caller may
    // still alias them. This is only a potential concurrency score.
    if (outgoing.route.resource != AccessResource::OutboundDma || !written || storage == written ||
        !analysis.UniqueTensorParameter(storage) || !analysis.UniqueTensorParameter(written))
      return false;
  }
  struct Context {
    const AccessAnalysis& analysis;
    const CountedLoop& loop;
    const AccessEndpoint& incoming;
    size_t earlier_node;
    size_t issue_node;
    const Var* earlier_result = nullptr;
    bool IsParameter(const Var* var) const { return analysis.IsLoopInvariantValue(var, loop); }
    bool IsLoopInduction(const Var* var) const { return loop.statement->loop_var_.get() == var; }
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

// A conditional backedge has to stay on the same arm in the next visit.
// Match predicates by their values, never by the identities of their Ifs.
// A dynamic invariant bound gives evidence conditional on entering that
// arm. Compound predicates require an actual shared execution witness.
bool SameVisitPredicate(const AccessAnalysis& analysis, const CountedLoop& loop, const AccessEndpoint& old,
                        const AccessEndpoint& next) {
  if (old.branch_path.size() != next.branch_path.size() || !analysis.HasStructuralExecution(old) ||
      !analysis.HasStructuralExecution(next))
    return false;
  bool conditional = false;
  for (size_t i = 0; i < old.branch_path.size(); ++i) {
    const auto a = old.branch_path[i], b = next.branch_path[i];
    const auto guard = analysis.Guards().at(a.id);
    if (a.alternative != b.alternative || !AreExprsEqual(guard, analysis.Guards().at(b.id))) return false;
    size_t budget = kGuardExpressionLimit;
    if (const auto constant = EvaluateGuard(guard, {}, analysis, budget)) {
      if (*constant == a.alternative) return false;
      continue;
    }
    if (conditional) return false;
    conditional = true;
    if (const auto var = AsVarLike(guard)) {
      if (!analysis.IsLoopInvariantValue(var.get(), loop)) return false;
      continue;
    }
    const auto cmp = As<BinaryExpr>(guard);
    if (!cmp || !As<Eq>(guard)) return false;
    const auto arg = ConstantValue(cmp->left_) ? cmp->right_ : cmp->left_;
    const auto other = arg == cmp->right_ ? cmp->left_ : cmp->right_;
    const auto v = AsVarLike(arg);
    if (!ConstantValue(other) || !v || !analysis.IsLoopInvariantValue(v.get(), loop)) return false;
  }
  return true;
}

// Index first inbound DMAs, last outbound DMAs and private vector workspace
// by stage. A live-in has no local creation and a payload has its own write.
// Neither is a private workspace read. Ambiguous paths fail closed.
struct StageAccess {
  size_t id;
  const AccessEndpoint* endpoint;
  CallPtr call;
};
struct StageBoundary {
  std::vector<StageAccess> loads, stores, workspace;
};
void RecognizeStagedVec(const AllocationPlan& plan, const AccessAnalysis& analysis,
                        ReusePenaltyPolicy& policy, ReuseRecognition& result, ReuseRecognitionWork* work) {
  if (analysis.HasUnmodelledSync()) return;
  using Group = std::pair<size_t, int32_t>;
  std::map<Group, std::map<int32_t, StageBoundary>> groups;
  for (size_t id = 0; id < plan.intervals.size(); ++id) {
    const auto& root = plan.intervals[id];
    if (root.memory_space != MemorySpace::Vec || IsExternalRoot(plan, id, analysis)) continue;
    const auto& accesses = analysis.DirectionalAccesses(id);
    if (accesses.empty() || accesses.size() > kDirectionalAccessLimit) continue;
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
      const auto& registry = OpRegistry::GetInstance();
      const bool scratch = access.pipe == PipeType::V && accesses.size() == 1 &&
                           op.operand_position == OperandPosition::Argument && call->op_ &&
                           registry.IsRegistered(call->op_->name_) &&
                           registry.GetEntry(call->op_->name_).GetLaneInvariantArgKind(op.operand_index) ==
                               LaneInvariantArg::Scratch &&
                           IsOp(As<Call>(analysis.DefinitionOf(root.variable)), "tile.create");
      if (first ? (access.pipe != PipeType::MTE2 || !IsOp(call, "tile.load")) : (!store && !scratch))
        continue;
      const auto ref = SingleVecStorage(root.variable);
      if (!ref || ref->size_ != root.size || ConstantValue(ref->byte_offset_) != 0) continue;
      // Stores can be outside the scheduling tags. The source descriptor
      // identifies which stage produced the drained allocation.
      const auto source = AsVarLike(call->args_[0]);
      if (store && (!source || !SingleVecStorage(source))) continue;
      const auto producer = store ? As<Call>(analysis.DefinitionOf(source)) : call;
      if (!producer) continue;
      for (const auto& [group, stage] :
           ParsePipelineMembership(producer->GetAttr<std::string>(kPipelineMembershipAttr, ""))) {
        auto& boundary = groups[{loop_id, group}][stage];
        auto& sites = first ? boundary.loads : (store ? boundary.stores : boundary.workspace);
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
        if (HasStrictForwardGap(plan, in.id, out.id) && CanIssueHandoff(analysis, read, write, true) &&
            IndependentPrefetch(analysis, loop, in.call, *in.endpoint, *out.endpoint)) {
          const HandoffEvent event{read,      write,       out.id, IterationRelation::NextIteration,
                                   key.first, std::nullopt};
          policy.Submit({in.id, out.id}, {ReusePenaltyOrigin::DynamicStore, {event}});
        }
      }
    }
    const auto& loads = stages.begin()->second.loads;
    const auto& reads = stages.rbegin()->second.workspace;
    if (stages.size() < 2 || loads.size() > kDirectionalAccessLimit || reads.size() > kDirectionalAccessLimit)
      continue;
    for (const auto& out : reads) {
      for (const auto& in : loads) {
        const auto& old = *out.endpoint;
        const auto& next = *in.endpoint;
        if (work) ++work->endpoint_tests;
        if (old.global_order <= next.global_order || ExecutionBlocker(old, next, true, analysis) ||
            !IndependentPrefetch(analysis, loop, in.call, next, old))
          continue;
        if (SameVisitPredicate(analysis, loop, old, next)) {
          const auto read = old.GetSite(), write = next.GetSite();
          result.pipeline_turnovers.push_back({out.id,
                                               in.id,
                                               key.first,
                                               key.second,
                                               stages.rbegin()->first,
                                               stages.begin()->first,
                                               old.branch_path.empty() || !old.branch_path.back().alternative,
                                               {read.statement, read.expression, read.operand},
                                               {write.statement, write.expression, write.operand}});
        }
      }
    }
  }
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
      if (a == b || first.load.expression >= next.load.expression ||
          plan.intervals[a].size != plan.intervals[b].size ||
          !plan.effective_lifetimes[a].Overlaps(plan.effective_lifetimes[b]) ||
          !CanIssueHandoff(analysis, next.load, *first.read))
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
          CanIssueHandoff(analysis, *transfers.at(id).last_read, refill.load))
        result.drain_refills.emplace_back(id, to);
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
  EnumerateCandidates(policy, allocation_plan, models, analysis, enumeration, trace ? &trace->pairs : nullptr,
                      work);

  RecognizeAccumulatorHandoffs(func, allocation_plan, analysis, caller, policy, work);

  ReuseRecognition result;
  const auto* target = backend.GetExtension<backend::AscendTargetSpec>();
  if (target && target->toolchain.has_staged_tile_transfer_contract &&
      !func->GetAttr<bool>(kAttrBufferIrSelected, false) && !analysis.HasEarlyExit() &&
      analysis.HasRepeatingLoop() && !analysis.ExceedsDirectionalControlDepth()) {
    RecognizeConcurrentTransfers(allocation_plan, analysis, result);
    RecognizeStagedVec(allocation_plan, analysis, policy, result, work);
    // A2/A3 calibration, not a physical bank assignment. The separation
    // score is secondary to ordinary reuse and imposes no capacity constraint.
    if (!result.concurrent_transfers.empty())
      result.transfer_boundary = backend.GetMemSize(MemorySpace::Mat) / 2;
    // Loop-local witnesses inspect every statement in the crossed body.
    // Synchronization outside it cannot retire a store between visits.
    RecognizeDynamicStores(func, caller, allocation_plan, analysis, policy,
                           trace ? &trace->dynamic_stores : nullptr, work);
  }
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
