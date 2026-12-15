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

#ifndef SRC_IR_TRANSFORMS_DSA_REUSE_MATRIX_PIPELINE_H_
#define SRC_IR_TRANSFORMS_DSA_REUSE_MATRIX_PIPELINE_H_

#include <optional>
#include <vector>

#include "src/ir/transforms/dsa/reuse_access_analysis.h"
#include "src/ir/transforms/dsa/reuse_frontier.h"
#include "src/ir/transforms/dsa/reuse_penalty_policy.h"

namespace pypto::ir::dsa_adapter::reuse_access {
// A sequential, closed SSA reduction. Each fresh extraction must feed a
// MAD exactly once. Index by value so independent extracts may interleave.
struct ReductionStep {
  VarPtr left;
  VarPtr right;
  CallPtr mad;
  VarPtr result;
};
struct MatrixReduction {
  ExprPtr lhs;
  ExprPtr rhs;
  std::vector<ReductionStep> steps;
};
std::optional<MatrixReduction> ReadMatrixReduction(const ForStmtPtr& loop);

void RecognizeMatrixHandoffs(const AllocationPlan& plan, const AccessAnalysis& analysis,
                             const AccessFrontiers& models, ReusePenaltyPolicy& policy,
                             ReuseRecognitionWork* work);
}  // namespace pypto::ir::dsa_adapter::reuse_access
#endif  // SRC_IR_TRANSFORMS_DSA_REUSE_MATRIX_PIPELINE_H_
