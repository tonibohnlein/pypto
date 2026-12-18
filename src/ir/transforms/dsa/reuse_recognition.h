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
#ifndef SRC_IR_TRANSFORMS_DSA_REUSE_RECOGNITION_H_
#define SRC_IR_TRANSFORMS_DSA_REUSE_RECOGNITION_H_

#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/ir/function.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "src/ir/transforms/dsa/caller_gm_disjointness.h"
#include "src/ir/transforms/dsa/reuse_access_analysis.h"
#include "src/ir/transforms/dsa/reuse_candidates.h"
#include "src/ir/transforms/dsa/reuse_frontier.h"
#include "src/ir/transforms/dsa/reuse_witness.h"

namespace pypto::ir::dsa_adapter {

// Production entry point. The caller owns the provenance cache for the entire program.
ReuseRecognition RecognizeWithCaller(const FunctionPtr& func, const AllocationPlan& plan,
                                     const backend::Backend& backend, ReuseEnumeration enumeration,
                                     CallerGmDisjointness& caller, ReuseRecognitionWork* work = nullptr);

}  // namespace pypto::ir::dsa_adapter

namespace pypto::ir::dsa_adapter::reuse_access {

// Only pair diagnostics request a trace. Keep diagnostic operands and
// rendering out of the production path. Models borrow endpoints from the
// analysis and are consumed before it leaves scope.
struct RecognitionTrace {
  PairObservations pairs;
  std::map<std::string, size_t> dynamic_stores;
  AccessFrontiers models;
};

struct MatTransferOverlap {
  size_t reader_interval;
  size_t load_interval;
  Site read;
  Site load;
  ByteSpan read_bytes;
  ByteSpan load_bytes;
};

std::optional<MatTransferOverlap> ExplainMatTransferOverlap(const AllocationPlan& plan,
                                                            const AccessAnalysis& analysis, PairKey pair);

ReuseRecognition RecognizeFromAccesses(const FunctionPtr& func, const backend::Backend& backend,
                                       const AllocationPlan& allocation_plan, const AccessAnalysis& analysis,
                                       ReuseEnumeration enumeration, CallerGmDisjointness& caller,
                                       ReuseRecognitionWork* work, RecognitionTrace* trace);
}  // namespace pypto::ir::dsa_adapter::reuse_access
#endif  // SRC_IR_TRANSFORMS_DSA_REUSE_RECOGNITION_H_
