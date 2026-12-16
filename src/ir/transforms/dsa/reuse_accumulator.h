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

#ifndef SRC_IR_TRANSFORMS_DSA_REUSE_ACCUMULATOR_H_
#define SRC_IR_TRANSFORMS_DSA_REUSE_ACCUMULATOR_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "src/ir/transforms/dsa/caller_gm_disjointness.h"
#include "src/ir/transforms/dsa/reuse_access_analysis.h"
#include "src/ir/transforms/dsa/reuse_directional.h"
#include "src/ir/transforms/dsa/reuse_penalty_policy.h"

namespace pypto::ir::dsa_adapter::reuse_access {

struct AccessFrontiers;

using AccumulatorGenerations = std::pair<AccumulatorMode, AccumulatorMode>;
AccumulatorGenerations ClassifyAccumulatorGenerations(const CallPtr& call, const AccessEndpoint& endpoint,
                                                      AccumulatorMode mode, const AccessAnalysis& analysis);

enum class GmDependency { NotExamined, NoLoads, Disjoint, Unknown };

struct MadIssueEvidence {
  bool reaches_store_result = false;
  const char* blocker = nullptr;
  GmDependency gm = GmDependency::NotExamined;
  std::vector<std::pair<size_t, size_t>> disjoint_parameters;
  std::optional<size_t> blocking_node;
  std::optional<size_t> blocking_interval;
};

// Both operands execute on the first visit. Indexed order, FIX completion
// and issue dependence are separate queries.
struct AccumulatorHandoff {
  Site store;
  Site mad;
  bool ordered_in_index;
  AccumulatorMode first_generation;
  ByteSpan old_read;
  ByteSpan new_write;
  uint64_t new_allocation_size;
  ReadCompletion completion;
  MadIssueEvidence issue;
  bool roots_supported;

  [[nodiscard]] std::optional<dsa::PairedReuseWindow> Window() const;
};

enum class AccumulatorQuery { Placement, Explanation };
std::optional<AccumulatorHandoff> AnalyzeAccumulatorHandoff(
    size_t prior, size_t following, const AllocationPlan& plan, const AccessAnalysis& analysis,
    const FunctionPtr& callee, CallerGmDisjointness& caller_storage, AccumulatorQuery query);

std::optional<AccumulatorHandoff> FindDrainRefillExposure(
    size_t prior, size_t following, const AllocationPlan& plan, const AccessAnalysis& analysis,
    const AccessFrontiers& frontiers, const FunctionPtr& callee, CallerGmDisjointness& caller_storage);

void RecognizeAccumulatorHandoffs(const FunctionPtr& callee, const AllocationPlan& plan,
                                  const AccessAnalysis& analysis, CallerGmDisjointness& caller_storage,
                                  ReusePenaltyPolicy& policy, ReuseRecognitionWork* work);

}  // namespace pypto::ir::dsa_adapter::reuse_access
#endif  // SRC_IR_TRANSFORMS_DSA_REUSE_ACCUMULATOR_H_
