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
#ifndef SRC_IR_TRANSFORMS_DSA_REUSE_HANDOFF_H_
#define SRC_IR_TRANSFORMS_DSA_REUSE_HANDOFF_H_

#include <cstddef>
#include <optional>

#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "src/ir/transforms/dsa/reuse_access_analysis.h"
#include "src/ir/transforms/dsa/reuse_access_contracts.h"
#include "src/ir/transforms/dsa/reuse_frontier.h"
#include "src/ir/transforms/dsa/reuse_witness.h"

namespace pypto::ir::dsa_adapter::reuse_access {

bool HasStrictForwardGap(const AllocationPlan& plan, size_t earlier, size_t later);
const char* FrontierBlocker(const AllocationFrontier& prior, const AllocationFrontier& next);
const char* HandoffBlocker(const AccessAnalysis& analysis, const AllocationFrontier& prior,
                           const AccessEndpoint& terminal, const AccessEndpoint& initial, bool loop_carried,
                           std::optional<size_t>* crossed_loop = nullptr);
const char* ExplicitStoreRuleBlocker(const AccessAnalysis& analysis, const AccessEndpoint& terminal,
                                     const AccessEndpoint& initial, bool loop_carried);
const char* OperandRoleRuleBlocker(const AllocationFrontier& prior, const AllocationFrontier& next,
                                   const AccessEndpoint& terminal, const AccessEndpoint& initial);
bool CanIssueMatrixRefill(const AccessAnalysis& analysis, const AccessEndpoint& terminal,
                          const AccessEndpoint& initial);

std::optional<PairHandoff> FindPairHandoff(const AllocationPlan& plan, const AccessAnalysis& analysis,
                                           const AccessFrontiers& models, PairKey pair,
                                           ReuseRecognitionWork* work);
}  // namespace pypto::ir::dsa_adapter::reuse_access
#endif  // SRC_IR_TRANSFORMS_DSA_REUSE_HANDOFF_H_
