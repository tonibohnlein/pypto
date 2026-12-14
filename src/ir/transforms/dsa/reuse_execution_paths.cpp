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

#include "reuse_execution_paths.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "reuse_access_analysis.h"
#include "reuse_access_contracts.h"
#include "reuse_control_flow.h"

namespace pypto::ir::dsa_adapter::reuse_access {

bool CoversControlPath(const AccessEndpoint& dominating, const AccessEndpoint& guarded) {
  return dominating.loop_stack == guarded.loop_stack &&
         std::includes(guarded.branch_path.begin(), guarded.branch_path.end(), dominating.branch_path.begin(),
                       dominating.branch_path.end());
}

std::optional<int64_t> EvaluateGuard(const ExprPtr& expression, const ExecutionChoice& choice,
                                     const AccessAnalysis& analysis, size_t& budget) {
  if (!expression || budget == 0) return std::nullopt;
  --budget;
  if (const auto constant = As<ConstInt>(expression)) return constant->value_;
  if (const auto constant = As<ConstBool>(expression)) return constant->value_;
  if (const auto var = AsVarLike(expression)) {
    if (var.get() == choice.induction) return choice.index;
    if (var.get() == choice.second_induction) return choice.second_index;
    for (const auto& [parameter, value] : choice.booleans) {
      if (var.get() == parameter) return value;
    }
    return EvaluateGuard(analysis.DefinitionOf(var), choice, analysis, budget);
  }
  if (const auto logical_not = As<Not>(expression)) {
    const auto value = EvaluateGuard(logical_not->operand_, choice, analysis, budget);
    if (value) return !*value;
    return std::nullopt;
  }
  const auto binary = std::dynamic_pointer_cast<const BinaryExpr>(expression);
  if (!binary) return std::nullopt;
  const auto lhs = EvaluateGuard(binary->left_, choice, analysis, budget);
  const auto rhs = EvaluateGuard(binary->right_, choice, analysis, budget);
  if (!lhs || !rhs) return std::nullopt;
  switch (expression->GetKind()) {
    case ObjectKind::Add: {
      if (!choice.allow_checked_addition) return std::nullopt;
      const auto type = As<ScalarType>(expression->GetType());
      const auto left_type = As<ScalarType>(binary->left_->GetType());
      const auto right_type = As<ScalarType>(binary->right_->GetType());
      if (!type || !left_type || !right_type ||
          (type->dtype_ != DataType::INDEX && type->dtype_ != DataType::INT64) ||
          left_type->dtype_ != type->dtype_ || right_type->dtype_ != type->dtype_) {
        return std::nullopt;
      }
      int64_t result;
      if (__builtin_add_overflow(*lhs, *rhs, &result)) {
        return std::nullopt;
      }
      return result;
    }
    case ObjectKind::Eq:
      return *lhs == *rhs;
    case ObjectKind::Ne:
      return *lhs != *rhs;
    case ObjectKind::Lt:
      return *lhs < *rhs;
    case ObjectKind::Le:
      return *lhs <= *rhs;
    case ObjectKind::Gt:
      return *lhs > *rhs;
    case ObjectKind::Ge:
      return *lhs >= *rhs;
    case ObjectKind::And:
      return *lhs && *rhs;
    case ObjectKind::Or:
      return *lhs || *rhs;
    default:
      return std::nullopt;
  }
}

std::optional<bool> Executes(const AccessEndpoint& access, const ExecutionChoice& choice,
                             const AccessAnalysis& analysis) {
  bool unknown = false;
  for (const auto& branch : access.branch_path) {
    size_t budget = kGuardExpressionLimit;
    const auto value = EvaluateGuard(analysis.Guards().at(branch.id), choice, analysis, budget);
    if (!value) {
      unknown = true;
    } else if (static_cast<bool>(*value) == branch.alternative) {
      return false;
    }
  }
  if (unknown) return std::nullopt;
  return true;
}

// Enumerate only bounded, constant loop values. The null pair preserves the
// handoff analysis fallback for an unenumerated loop or no enclosing loop.
std::vector<IterationPair> EnumerateIterations(const CountedLoop* loop, bool carried) {
  std::vector<IterationPair> iterations;
  if (loop && loop->trip_count && *loop->trip_count <= kLoopIterationLimit) {
    const auto step = transform_utils::EvalConstInt(loop->statement->step_);
    const auto start = transform_utils::EvalConstInt(loop->statement->start_);
    if (!step || !start) return {};
    int64_t current = *start;
    for (uint64_t iteration = 0; iteration < *loop->trip_count; ++iteration) {
      if (!carried) iterations.emplace_back(current, current);
      if (iteration + 1 == *loop->trip_count) break;
      // A successor within the signed loop bounds is representable.
      const int64_t following = current + *step;
      if (carried) iterations.emplace_back(current, following);
      current = following;
    }
  } else {
    // Without enumerated IV values, an independent or unconditional guard
    // can still witness a handoff if the loop executes. An IV-dependent guard
    // remains unknown. The reverse case above requires two actual trips.
    iterations.emplace_back(std::nullopt, std::nullopt);
  }
  return iterations;
}

bool HasCompletingFence(const AccessEndpoint& old, const AccessEndpoint& next, const AccessAnalysis& analysis,
                        const ExecutionChoice& before, const ExecutionChoice& after, bool carried) {
  const auto& fences = analysis.AllPipeFences();
  if (fences.size() > kDirectionalAccessLimit) return false;
  for (const auto& fence : fences) {
    if (fence.loop_stack != old.loop_stack) continue;
    const bool follows_old = old.node < fence.node;
    const bool precedes_next = fence.node < next.node;
    if ((!carried && follows_old && precedes_next && Executes(fence, before, analysis) == true) ||
        (carried && ((follows_old && Executes(fence, before, analysis) == true) ||
                     (precedes_next && Executes(fence, after, analysis) == true)))) {
      return true;
    }
  }
  return false;
}

namespace {
enum class ScenarioScope { Executing, IncludeBypass, AllVisits };

std::vector<HandoffScenario> EnumerateScenarios(const AccessEndpoint& old, const AccessEndpoint& next,
                                                bool carried, const AccessAnalysis& analysis,
                                                const CountedLoop** crossed, const char** reason,
                                                ScenarioScope scope, bool& exhaustive) {
  *reason = "unknown_loop_scope";
  const auto& loops = old.loop_stack;
  if (loops != next.loop_stack || (carried && loops.size() != 1)) return {};
  if (analysis.HasEarlyExit()) {
    *reason = "unknown_early_exit";
    return {};
  }
  if (!carried && !ControlPathsCompatible(old.branch_path, next.branch_path, std::nullopt)) {
    *reason = "mutually_exclusive";
    return {};
  }
  for (const auto id : loops) {
    const auto& loop = analysis.Loops().at(id);
    if (!loop.statement || loop.statement->kind_ != ForKind::Sequential) return {};
    if (loop.trip_count == 0) {
      *reason = "zero_trip";
      return {};
    }
  }
  const CountedLoop* loop = loops.size() == 1 ? &analysis.Loops().at(loops.front()) : nullptr;
  const auto count = loop ? loop->trip_count : std::nullopt;
  if (carried) {
    *crossed = loop;
    if (!count) {
      *reason = "unknown_trip_count";
      return {};
    }
    if (*count < 2) {
      *reason = "single_trip";
      return {};
    }
  }
  auto iterations = EnumerateIterations(loop, carried);
  if (iterations.empty()) return {};
  // The directional rule asks for an immediate successor. To disprove a
  // general backedge also check nonadjacent visits (e.g. i == 0 or i == 2).
  if (scope == ScenarioScope::AllVisits && carried && iterations.size() > 1) {
    const size_t adjacent = iterations.size();
    for (size_t i = 0; i < adjacent; ++i) {
      for (size_t j = i + 1; j < adjacent; ++j) {
        const auto pair = IterationPair{iterations[i].first, iterations[j].second};
        iterations.push_back(pair);
      }
    }
  }

  const auto& parameters = analysis.BooleanParameters();
  if (parameters.size() > kBooleanParameterLimit) {
    *reason = "guard_analysis_limit";
    return {};
  }
  std::vector<HandoffScenario> scenarios;
  bool unknown_guard = false;
  const auto* induction = loop ? loop->statement->loop_var_.get() : nullptr;
  for (const auto& [before, after] : iterations) {
    for (size_t assignment = 0; assignment < (size_t{1} << parameters.size()); ++assignment) {
      HandoffScenario scenario{{{}, induction, before}, {{}, induction, after}};
      for (size_t i = 0; i < parameters.size(); ++i) {
        scenario.before.booleans.emplace_back(parameters[i], (assignment & (size_t{1} << i)) != 0);
      }
      scenario.after.booleans = scenario.before.booleans;
      if (scope == ScenarioScope::IncludeBypass) {
        scenarios.push_back(std::move(scenario));
        continue;
      }
      const auto old_executes = Executes(old, scenario.before, analysis);
      const auto new_executes = Executes(next, scenario.after, analysis);
      if (old_executes == false || new_executes == false) continue;
      if (!old_executes || !new_executes) {
        unknown_guard = true;
      } else {
        scenarios.push_back(std::move(scenario));
      }
    }
  }
  exhaustive = !unknown_guard;
  if (scenarios.empty()) {
    *reason = unknown_guard ? "unknown_predicate" : "incompatible_predicates";
  } else {
    *reason = carried                    ? "proved_next_iteration"
              : !loops.empty() && !count ? "same_iteration_if_entered"
                                         : "proved_same_iteration";
  }
  return scenarios;
}

bool FenceOnIntermediateVisit(const AccessEndpoint& old, const AccessAnalysis& analysis,
                              const HandoffScenario& scenario, const std::vector<IterationPair>& visits) {
  if (visits.size() < 3 || !scenario.before.index || !scenario.after.index ||
      analysis.AllPipeFences().size() > kDirectionalAccessLimit) {
    return false;
  }
  const auto [low, high] = std::minmax(*scenario.before.index, *scenario.after.index);
  auto choice = scenario.before;
  for (const auto& visit : visits) {
    if (!visit.first || *visit.first <= low || *visit.first >= high) continue;
    choice.index = visit.first;
    for (const auto& fence : analysis.AllPipeFences()) {
      if (fence.loop_stack == old.loop_stack && Executes(fence, choice, analysis) == true) return true;
    }
  }
  return false;
}

}  // namespace

std::vector<HandoffScenario> HandoffScenarios(const DirectionalAccess& old, const DirectionalAccess& next,
                                              bool carried, const AccessAnalysis& analysis,
                                              const CountedLoop** crossed, const char** reason,
                                              bool include_bypass) {
  bool exhaustive = false;
  const auto scope = include_bypass ? ScenarioScope::IncludeBypass : ScenarioScope::Executing;
  return EnumerateScenarios(old.endpoint, next.endpoint, carried, analysis, crossed, reason, scope,
                            exhaustive);
}

HandoffStatus EvaluateHandoff(const AccessEndpoint& old, const AccessEndpoint& next, bool carried,
                              const AccessAnalysis& analysis) {
  if (analysis.AllPipeFences().empty() && old.branch_path.empty() && next.branch_path.empty()) {
    return HandoffStatus::Possible;
  }
  if (analysis.ExceedsDirectionalControlDepth()) return HandoffStatus::Unknown;
  const CountedLoop* crossed = nullptr;
  const char* reason = nullptr;
  bool exhaustive = false;
  const auto scenarios = EnumerateScenarios(old, next, carried, analysis, &crossed, &reason,
                                            ScenarioScope::AllVisits, exhaustive);
  // A later visit can skip one or more iterations of the guarded body.
  // A fence in any skipped iteration still completes the earlier transfer.
  const auto visits = crossed && !analysis.AllPipeFences().empty() ? EnumerateIterations(crossed, false)
                                                                   : std::vector<IterationPair>{};
  for (const auto& scenario : scenarios) {
    if (HasCompletingFence(old, next, analysis, scenario.before, scenario.after, carried)) continue;
    if (!FenceOnIntermediateVisit(old, analysis, scenario, visits)) return HandoffStatus::Possible;
  }
  if (!exhaustive) return HandoffStatus::Unknown;
  return scenarios.empty() ? HandoffStatus::Impossible : HandoffStatus::Completed;
}

}  // namespace pypto::ir::dsa_adapter::reuse_access
