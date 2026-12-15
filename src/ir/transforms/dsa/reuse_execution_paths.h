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
#ifndef SRC_IR_TRANSFORMS_DSA_REUSE_EXECUTION_PATHS_H_
#define SRC_IR_TRANSFORMS_DSA_REUSE_EXECUTION_PATHS_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"
#include "src/ir/transforms/dsa/reuse_access_analysis.h"
#include "src/ir/transforms/dsa/reuse_access_contracts.h"

namespace pypto::ir::dsa_adapter::reuse_access {

// Qualify a handoff using concrete choices for a bounded set of Boolean
// parameters and constant induction values. A forward witness in one
// unguarded counted-loop body is conditional on entering that body. A reverse
// witness needs an actual next iteration.
struct ExecutionChoice {
  std::vector<std::pair<const Var*, bool>> booleans;
  const Var* induction = nullptr;
  std::optional<int64_t> index;
  // MAD generation analysis can evaluate two induction variables and
  // opt into checked addition for an initialization predicate.
  const Var* second_induction = nullptr;
  std::optional<int64_t> second_index;
  bool allow_checked_addition = false;
  // Structural guards can refer to any ancestor of their owning loop.
  const std::vector<std::pair<const Var*, int64_t>>* enclosing_indices = nullptr;
};

constexpr size_t kGuardExpressionLimit = 24;
constexpr size_t kBooleanParameterLimit = 4;

struct HandoffScenario {
  ExecutionChoice before;
  ExecutionChoice after;
};

// Whole-root rules retain possible handoffs when bounded evaluation cannot
// resolve the guards. A definite exclusion must cover every execution.
enum class HandoffStatus { Possible, Impossible, Completed, Unknown };
const char* ExecutionBlocker(const AccessEndpoint& terminal, const AccessEndpoint& initial, bool loop_carried,
                             const AccessAnalysis& analysis);
// Structural rules establish operand roles themselves, but must qualify
// the same execution and completion facts as frontier-based handoffs.
bool CanIssueHandoff(const AccessAnalysis& analysis, const Site& terminal, const Site& initial,
                     bool carried = false, bool allow_sampled = true);
bool DistinctOverlappingGuards(const AccessAnalysis& analysis, const AccessEndpoint& first,
                               const AccessEndpoint& second);
bool HasCompletingFence(const AccessEndpoint& old, const AccessEndpoint& next, const AccessAnalysis& analysis,
                        const ExecutionChoice& before, const ExecutionChoice& after, bool carried);

using IterationPair = std::pair<std::optional<int64_t>, std::optional<int64_t>>;

// Bound expressions may contain index arithmetic. The pipeline guard
// proof only admits boolean combinations of comparisons.
enum class InvariantUse { LoopBound, Predicate };
bool IsInvariantExpression(const ExprPtr& expr, const CountedLoop& loop, const AccessAnalysis& analysis,
                           InvariantUse use, size_t& budget);
bool HasSequentialBackedge(const CountedLoop& loop);
bool CompletionOrdered(const OrderIndex& order, const AccessEndpoint& earlier, const AccessEndpoint& later);
bool CoversControlPath(const AccessEndpoint& dominating, const AccessEndpoint& guarded);
std::optional<int64_t> EvaluateGuard(const ExprPtr& expression, const ExecutionChoice& choice,
                                     const AccessAnalysis& analysis, size_t& budget);

// Unknown guards are distinct from executions that provably skip the access.
std::optional<bool> Executes(const AccessEndpoint& access, const ExecutionChoice& choice,
                             const AccessAnalysis& analysis);
std::vector<IterationPair> EnumerateIterations(const CountedLoop* loop, bool carried);
std::vector<HandoffScenario> HandoffScenarios(const DirectionalAccess& old, const DirectionalAccess& next,
                                              bool carried, const AccessAnalysis& analysis,
                                              const CountedLoop** crossed, const char** reason,
                                              bool include_bypass = false);

}  // namespace pypto::ir::dsa_adapter::reuse_access
#endif  // SRC_IR_TRANSFORMS_DSA_REUSE_EXECUTION_PATHS_H_
