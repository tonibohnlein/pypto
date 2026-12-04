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

#ifndef SRC_IR_TRANSFORMS_UTILS_FINITE_VEC_ACTIVATION_GUARD_H_
#define SRC_IR_TRANSFORMS_UTILS_FINITE_VEC_ACTIVATION_GUARD_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "pypto/ir/function.h"
#include "pypto/ir/stmt.h"

namespace pypto::ir::sync {
inline constexpr size_t kFiniteVecPredicateLimit = 4;
using FiniteVecActivation = std::pair<int64_t, size_t>;  // Original block and invariant predicate mask.
using FiniteVecActivationVisits = std::map<FiniteVecActivation, std::set<int64_t>>;

// Translate a certified ordinal to the original induction expression.
ExprPtr FiniteVecVisitCoordinate(const ForStmtPtr& loop, int64_t ordinal, const Span& span);

// The static cut already proves its original activity. Factor equal residual
// worker and visit selectors and reduce their invariant predicate masks on
// that reachable domain. No expression or command is moved to another cut.
ExprPtr FiniteVecActivationGuard(const ExprPtr& block, std::pair<int64_t, int64_t> blocks,
                                 const std::vector<ExprPtr>& predicates, const ForStmtPtr& loop,
                                 const FiniteVecActivationVisits& selected,
                                 const FiniteVecActivationVisits& active, const Span& span, size_t& budget);

// Replay can know a predicate's outcome before its operands are defined in the IR.
// Check the realized owner, where each generated guard actually executes.
void RequireFiniteVecGuardScope(const FunctionPtr& function);
}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_FINITE_VEC_ACTIVATION_GUARD_H_
