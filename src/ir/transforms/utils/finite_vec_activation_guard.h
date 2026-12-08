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
#include <memory>
#include <set>
#include <utility>
#include <vector>

#include "pypto/ir/function.h"
#include "pypto/ir/stmt.h"
#include "src/ir/transforms/utils/physical_sync_commands.h"

namespace pypto::ir::sync {
inline constexpr size_t kFiniteVecPredicateLimit = 8;
using FiniteVecActivation = std::pair<int64_t, size_t>;  // Original block and invariant predicate mask.
using FiniteVecActivationVisits = std::map<FiniteVecActivation, std::set<int64_t>>;

struct FiniteVecVisitContext {
  explicit FiniteVecVisitContext(bool& used) : used_relative_guard(used) {}

  bool& used_relative_guard;
  // Counts come from the original frame, never from the set of active cuts.
  std::map<int64_t, int64_t> trip_counts;
  ForStmtPtr outer;
  int64_t outer_count = 0;
};

// Translate a certified ordinal to the original induction expression.
ExprPtr FiniteVecVisitCoordinate(const ForStmtPtr& loop, int64_t ordinal, const Span& span);

// Build the scope RadixBoxGuard representing the active visit domain at a cut.
physical::RadixBoxGuard BuildFiniteVecActiveScope(
    const std::shared_ptr<physical::GuardDomainArena>& arena, const ExprPtr& block,
    std::pair<int64_t, int64_t> blocks, const std::vector<ExprPtr>& predicates, const ForStmtPtr& loop,
    const FiniteVecActivationVisits& active, const Span& span,
    physical::AxisMotionPolicy predicate_motion = physical::AxisMotionPolicy::PinnedToCut);

// Build a scope-aware RadixBoxGuard for a finite-Vec activation selection.
// Shared by both logical export (exact_finite_vec_export / region_sequence_export)
// and physical emission (PrepareAllocatedVisitScripts / finite_vec_token_binding).
physical::RadixBoxGuard BuildFiniteVecActivationGuard(
    const std::shared_ptr<physical::GuardDomainArena>& arena, const ExprPtr& block,
    std::pair<int64_t, int64_t> blocks, const std::vector<ExprPtr>& predicates, const ForStmtPtr& loop,
    const FiniteVecActivationVisits& selected, const FiniteVecActivationVisits& active, const Span& span,
    size_t& budget, const FiniteVecVisitContext* visit_context = nullptr,
    physical::AxisMotionPolicy predicate_motion = physical::AxisMotionPolicy::PinnedToCut,
    const physical::RadixBoxGuard* prebuilt_scope = nullptr);

// The static cut already proves its original activity. Factor equal residual
// worker and visit selectors and reduce their invariant predicate masks on
// that reachable domain. No expression or command is moved to another cut.
ExprPtr FiniteVecActivationGuard(const ExprPtr& block, std::pair<int64_t, int64_t> blocks,
                                 const std::vector<ExprPtr>& predicates, const ForStmtPtr& loop,
                                 const FiniteVecActivationVisits& selected,
                                 const FiniteVecActivationVisits& active, const Span& span, size_t& budget,
                                 const FiniteVecVisitContext* visit_context = nullptr);

// Replay can know a predicate's outcome before its operands are defined in the IR.
// Check the realized owner, where each generated guard actually executes.
void RequireFiniteVecGuardScope(const FunctionPtr& function);
}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_FINITE_VEC_ACTIVATION_GUARD_H_
