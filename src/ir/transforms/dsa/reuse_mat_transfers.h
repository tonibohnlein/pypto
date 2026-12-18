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
#ifndef SRC_IR_TRANSFORMS_DSA_REUSE_MAT_TRANSFERS_H_
#define SRC_IR_TRANSFORMS_DSA_REUSE_MAT_TRANSFERS_H_

#include <cstddef>
#include <vector>

#include "pypto/ir/function.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "src/ir/transforms/dsa/reuse_access_facts.h"
#include "src/ir/transforms/dsa/reuse_witness.h"

namespace pypto::ir::dsa_adapter {

class CallerGmDisjointness;

namespace reuse_access {

class AccessAnalysis;
class ReusePenaltyPolicy;

bool HasMatIssueOpportunity(const AllocationPlan& plan, const AccessAnalysis& analysis, size_t a, size_t b,
                            const Site& older_read);

void RecognizeConcurrentTransfers(const AllocationPlan& plan, const AccessAnalysis& analysis,
                                  ReuseRecognition& result);

void RecognizeMatTransfers(const FunctionPtr& func, CallerGmDisjointness& caller, const AllocationPlan& plan,
                           const AccessAnalysis& analysis, ReusePenaltyPolicy& policy,
                           std::vector<PairKey>& stream_pairs, ReuseRecognitionWork* work);
}  // namespace reuse_access
}  // namespace pypto::ir::dsa_adapter

#endif  // SRC_IR_TRANSFORMS_DSA_REUSE_MAT_TRANSFERS_H_
