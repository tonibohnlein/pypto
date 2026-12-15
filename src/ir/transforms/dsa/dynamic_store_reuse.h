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

#ifndef SRC_IR_TRANSFORMS_DSA_DYNAMIC_STORE_REUSE_H_
#define SRC_IR_TRANSFORMS_DSA_DYNAMIC_STORE_REUSE_H_

#include <cstddef>
#include <map>
#include <string>

#include "pypto/ir/function.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "src/ir/transforms/dsa/caller_gm_disjointness.h"
#include "src/ir/transforms/dsa/reuse_access_analysis.h"
#include "src/ir/transforms/dsa/reuse_penalty_policy.h"

namespace pypto::ir::dsa_adapter {
using DynamicStoreDecisions = std::map<std::string, size_t>;
void RecognizeDynamicStores(const FunctionPtr& func, CallerGmDisjointness& caller, const AllocationPlan& plan,
                            const reuse_access::AccessAnalysis& analysis,
                            reuse_access::ReusePenaltyPolicy& policy,
                            DynamicStoreDecisions* decisions = nullptr, ReuseRecognitionWork* work = nullptr);
namespace reuse_access {
void RecognizeFlattenedStores(const FunctionPtr& func, CallerGmDisjointness& caller,
                              const AllocationPlan& plan, const AccessAnalysis& analysis,
                              ReusePenaltyPolicy& policy, DynamicStoreDecisions* decisions,
                              ReuseRecognitionWork* work);
}  // namespace reuse_access
ReuseRecognition RecognizeWithCaller(const FunctionPtr& func, const AllocationPlan& plan,
                                     const backend::Backend& backend, ReuseEnumeration enumeration,
                                     CallerGmDisjointness& caller, ReuseRecognitionWork* work = nullptr,
                                     bool collect_pipeline_turnovers = false);
}  // namespace pypto::ir::dsa_adapter

#endif  // SRC_IR_TRANSFORMS_DSA_DYNAMIC_STORE_REUSE_H_
