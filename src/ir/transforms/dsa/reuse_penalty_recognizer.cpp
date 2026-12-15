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

#include <optional>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/core/logging.h"
#include "pypto/ir/function.h"
#include "pypto/ir/program.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "src/ir/transforms/dsa/caller_gm_disjointness.h"
#include "src/ir/transforms/dsa/dynamic_store_reuse.h"
#include "src/ir/transforms/dsa/mat_pipeline_recognizer.h"
#include "src/ir/transforms/dsa/pipeline_reuse.h"
#include "src/ir/transforms/dsa/reuse_access_analysis.h"
#include "src/ir/transforms/dsa/reuse_access_facts.h"
#include "src/ir/transforms/dsa/reuse_accumulator.h"
#include "src/ir/transforms/dsa/reuse_candidates.h"
#include "src/ir/transforms/dsa/reuse_frontier.h"
#include "src/ir/transforms/dsa/reuse_matrix_pipeline.h"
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

ReuseRecognition RecognizeFromAccesses(const FunctionPtr& func, const backend::Backend& backend,
                                       const AllocationPlan& allocation_plan, const AccessAnalysis& analysis,
                                       ReuseEnumeration enumeration, CallerGmDisjointness& caller,
                                       ReuseRecognitionWork* work, RecognitionTrace* trace,
                                       bool collect_pipeline_turnovers) {
  auto models = BuildFrontiers(allocation_plan, analysis, work);
  ReusePenaltyPolicy policy(allocation_plan, trace ? &trace->pairs : nullptr);
  EnumerateCandidates(policy, allocation_plan, models, analysis, enumeration, trace ? &trace->pairs : nullptr,
                      work);

  RecognizeAccumulatorHandoffs(func, allocation_plan, analysis, caller, policy, work);

  ReuseRecognition result;
  const auto* target = backend.GetExtension<backend::AscendTargetSpec>();
  if (target && target->toolchain.has_staged_tile_transfer_contract &&
      !func->GetAttr<bool>(kAttrBufferIrSelected, false) && !analysis.HasEarlyExit() &&
      !analysis.HasUnmodelledSync()) {
    const auto& ids = analysis.IntervalsByBase();
    for (const auto& [load, store, load_result, store_result, loop] :
         DiscoverPipelineHandoffs(allocation_plan, backend, analysis,
                                  collect_pipeline_turnovers ? &result.pipeline_turnovers : nullptr)) {
      const auto a = ids.find(load), b = ids.find(store);
      if (a == ids.end() || b == ids.end() || a->second == b->second) continue;
      if (work) ++work->candidate_pairs;
      const HandoffEvent event{analysis.AssignmentSite(store_result, AccessKind::Read),
                               analysis.AssignmentSite(load_result, AccessKind::Write),
                               b->second,
                               IterationRelation::NextIteration,
                               loop,
                               std::nullopt};
      policy.Submit({a->second, b->second}, {ReusePenaltyOrigin::PipelineSplitStore, {event}});
    }
    if (analysis.AllPipeFences().empty() && analysis.HasRepeatingLoop() &&
        !analysis.ExceedsDirectionalControlDepth()) {
      RecognizeDynamicStores(func, caller, allocation_plan, analysis, policy,
                             trace ? &trace->dynamic_stores : nullptr, work);
    }
  }
  if (target && target->toolchain.pto_target_arch == "a2a3" &&
      !func->GetAttr<bool>(kAttrBufferIrSelected, false) && !analysis.ExceedsDirectionalControlDepth()) {
    result.mat_preference = RecognizeMatTransfers(allocation_plan, analysis);
    RecognizeMatrixHandoffs(allocation_plan, analysis, models, policy, work);
    if (analysis.HasRepeatingLoop()) {
      RecognizeFlattenedStores(func, caller, allocation_plan, analysis, policy,
                               trace ? &trace->dynamic_stores : nullptr, work);
    }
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
    case ReusePenaltyOrigin::PipelineSplitStore:
      return "pipeline_split_store";
    case ReusePenaltyOrigin::DynamicStore:
      return "dynamic_store";
    case ReusePenaltyOrigin::FlattenedStoreBackedge:
      return "flattened_store_backedge";
    case ReusePenaltyOrigin::RightRefill:
      return "right_refill";
    case ReusePenaltyOrigin::GuardedAccStore:
      return "guarded_acc_store";
    case ReusePenaltyOrigin::PipelinedAccHandoff:
      return "pipelined_acc_handoff";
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
                                     CallerGmDisjointness& caller, ReuseRecognitionWork* work,
                                     bool collect_pipeline_turnovers) {
  if (!func || allocation_plan.intervals.empty()) return {};
  const reuse_access::AccessAnalysis analysis(func, allocation_plan, backend, nullptr, work);
  return reuse_access::RecognizeFromAccesses(func, backend, allocation_plan, analysis, enumeration, caller,
                                             work, nullptr, collect_pipeline_turnovers);
}

}  // namespace pypto::ir::dsa_adapter
