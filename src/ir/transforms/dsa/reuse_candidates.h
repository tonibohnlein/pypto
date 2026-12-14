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
#ifndef PYPTO_IR_TRANSFORMS_DSA_REUSE_CANDIDATES_H_
#define PYPTO_IR_TRANSFORMS_DSA_REUSE_CANDIDATES_H_

#include <cstddef>
#include <optional>
#include <vector>

#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "reuse_access_analysis.h"
#include "reuse_access_contracts.h"
#include "reuse_frontier.h"
#include "reuse_handoff.h"

namespace pypto::ir::dsa_adapter::reuse_access {

// An optional observer for a single canonical pair. Enumeration cannot
// inspect diagnostic operands or previously reported rejection reasons.
struct CandidateTrace {
  PairKey requested;
  bool visited = false;
  std::optional<ReusePenaltyOrigin> origin;
};
std::vector<RecognizedReusePenalty> EnumerateCandidates(const AllocationPlan& plan,
                                                        const AccessFrontiers& models,
                                                        const AccessAnalysis& analysis,
                                                        ReuseEnumeration enumeration, CandidateTrace* trace,
                                                        ReuseRecognitionWork* work);
}  // namespace pypto::ir::dsa_adapter::reuse_access
#endif  // PYPTO_IR_TRANSFORMS_DSA_REUSE_CANDIDATES_H_
