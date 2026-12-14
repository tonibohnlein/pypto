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
#ifndef PYPTO_IR_TRANSFORMS_DSA_REUSE_RECOGNITION_H_
#define PYPTO_IR_TRANSFORMS_DSA_REUSE_RECOGNITION_H_

#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "caller_gm_disjointness.h"
#include "pypto/backend/common/backend.h"
#include "pypto/ir/function.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "reuse_access_analysis.h"
#include "reuse_candidates.h"
#include "reuse_frontier.h"
#include "reuse_handoff.h"

namespace pypto::ir::dsa_adapter::reuse_access {

// Only pair diagnostics request a trace. Keep diagnostic operands and
// rendering out of the production path. Models borrow endpoints from the
// analysis and are consumed before it leaves scope.
struct RecognitionTrace {
  RecognitionTrace(PairKey pair, ReusePairExplanation& output)
      : frontier{pair.first, pair.second, output.explicit_frontier_comparisons},
        candidate{pair, false, std::nullopt},
        dynamic_stores(output.dynamic_store_decisions) {}

  FrontierTrace frontier;
  CandidateTrace candidate;
  std::map<std::string, size_t>& dynamic_stores;
  AccessFrontiers models;

  void RecordStructuralEdge(const RecognizedReusePenalty& edge) {
    if (candidate.requested == PairKey{edge.first_interval, edge.second_interval}) {
      candidate.visited = true;
      candidate.origin = edge.origin;
    }
  }
};

std::vector<RecognizedReusePenalty> RecognizeFromAccesses(
    const FunctionPtr& func, const backend::Backend& backend, const AllocationPlan& allocation_plan,
    const AccessAnalysis& analysis, ReuseEnumeration enumeration, CallerGmDisjointness& caller,
    ReuseRecognitionWork* work, RecognitionTrace* trace);
}  // namespace pypto::ir::dsa_adapter::reuse_access
#endif  // PYPTO_IR_TRANSFORMS_DSA_REUSE_RECOGNITION_H_
