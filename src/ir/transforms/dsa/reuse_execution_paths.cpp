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
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "reuse_access_analysis.h"
#include "reuse_access_contracts.h"
#include "reuse_access_facts.h"
#include "reuse_control_flow.h"
#include "reuse_execution_order.h"

namespace pypto::ir::dsa_adapter::reuse_access {

bool HasSequentialBackedge(const CountedLoop& loop) {
  if (!loop.statement || loop.statement->kind_ != ForKind::Sequential || !loop.trip_count ||
      *loop.trip_count < 2) {
    return false;
  }
  const auto step = transform_utils::EvalConstInt(loop.statement->step_);
  return step && *step > 0;
}

// A scalar defined before the loop has the same SSA value on both visits.
// In-loop values, including carried arguments and induction variables, do
// not establish recurrence even when the stage guards are identical.
bool IsInvariantExpression(const ExprPtr& expr, const CountedLoop& loop, const AccessAnalysis& analysis,
                           InvariantUse use, size_t& budget) {
  if (!expr || budget == 0 || As<IterArg>(expr)) return false;
  --budget;
  if (As<ConstInt>(expr) || (use == InvariantUse::Predicate && As<ConstBool>(expr))) return true;
  if (const auto var = AsVarLike(expr)) {
    return As<ScalarType>(var->GetType()) && analysis.IsLoopInvariantValue(var.get(), loop);
  }
  if (use == InvariantUse::Predicate) {
    if (const auto negate = As<Not>(expr)) {
      return IsInvariantExpression(negate->operand_, loop, analysis, use, budget);
    }
    switch (expr->GetKind()) {
      case ObjectKind::Eq:
      case ObjectKind::Ne:
      case ObjectKind::Lt:
      case ObjectKind::Le:
      case ObjectKind::Gt:
      case ObjectKind::Ge:
      case ObjectKind::And:
      case ObjectKind::Or:
        break;
      default:
        return false;
    }
  }
  const auto binary = std::dynamic_pointer_cast<const BinaryExpr>(expr);
  return binary && IsInvariantExpression(binary->left_, loop, analysis, use, budget) &&
         IsInvariantExpression(binary->right_, loop, analysis, use, budget);
}

/// True when `earlier`'s access is guaranteed to finish before `later`'s
/// begins. Reachability alone is not enough: a resource's issue chain runs
/// through both arms of a branch, so it can connect two accesses that never
/// execute together. Mutually exclusive accesses order neither way.
bool CompletionOrdered(const OrderIndex& order, const AccessEndpoint& earlier, const AccessEndpoint& later) {
  // A break, continue or conditional return can bypass a lexically later
  // access, even when its branch ancestry covers the earlier one.
  if (earlier.preceding_early_exits != later.preceding_early_exits) return false;
  if (!ControlPathsCompatible(earlier.branch_path, later.branch_path, std::nullopt)) return false;
  if (order.MustPrecede(earlier.node, later.node)) return true;
  // A nested direct consumer needs its input on the paths where it runs.
  // No subtree summary or intervening operation is needed for this proof.
  if (earlier.node >= later.node || earlier.access_kind != AccessKind::Write ||
      later.access_kind != AccessKind::Read) {
    return false;
  }
  const auto result = GetStatementCall(earlier.statement).second;
  const auto consumer = GetStatementCall(later.statement).first;
  return result && consumer &&
         std::any_of(consumer->args_.begin(), consumer->args_.end(),
                     [&](const ExprPtr& input) { return input.get() == result.get(); });
}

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

namespace {
std::optional<bool> CheckGuards(const AccessEndpoint& access, const ExecutionChoice& choice,
                                const AccessAnalysis& analysis, size_t* nodes) {
  bool unknown = false;
  for (const auto& branch : access.branch_path) {
    size_t budget = kGuardExpressionLimit;
    const auto value = EvaluateGuard(analysis.Guards().at(branch.id), choice, analysis, budget);
    if (nodes) *nodes += kGuardExpressionLimit - budget;
    if (!value) {
      unknown = true;
    } else if (static_cast<bool>(*value) == branch.alternative) {
      return false;
    }
  }
  if (unknown) return std::nullopt;
  return true;
}

}  // namespace

std::optional<bool> Executes(const AccessEndpoint& access, const ExecutionChoice& choice,
                             const AccessAnalysis& analysis) {
  return CheckGuards(access, choice, analysis, nullptr);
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
enum class ScenarioScope { Executing, IncludeBypass };

std::vector<HandoffScenario> EnumerateScenarios(const AccessEndpoint& old, const AccessEndpoint& next,
                                                bool carried, const AccessAnalysis& analysis,
                                                const CountedLoop** crossed, const char** reason,
                                                ScenarioScope scope) {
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
  if (scenarios.empty()) {
    *reason = unknown_guard ? "unknown_predicate" : "incompatible_predicates";
  } else {
    *reason = carried                    ? "proved_next_iteration"
              : !loops.empty() && !count ? "same_iteration_if_entered"
                                         : "proved_same_iteration";
  }
  return scenarios;
}

}  // namespace

std::vector<HandoffScenario> HandoffScenarios(const DirectionalAccess& old, const DirectionalAccess& next,
                                              bool carried, const AccessAnalysis& analysis,
                                              const CountedLoop** crossed, const char** reason,
                                              bool include_bypass) {
  const auto scope = include_bypass ? ScenarioScope::IncludeBypass : ScenarioScope::Executing;
  return EnumerateScenarios(old.endpoint, next.endpoint, carried, analysis, crossed, reason, scope);
}

// Whole-root queries only need exclusion proofs. Build each statement's
// truth table once, in a deterministic order independent of pair enumeration.
// An omitted statement has unknown execution, never an empty execution set.
void AccessAnalysis::BuildExecutionMasks(ReuseRecognitionWork* work) {
  if (summaries_.size() < 2 || (guards_.empty() && all_pipe_fences_.empty()) || HasEarlyExit() ||
      ExceedsDirectionalControlDepth()) {
    return;
  }
  if (boolean_parameters_.size() > kBooleanParameterLimit) {
    if (work) ++work->bounded_analysis_fallbacks;
    return;
  }
  static_assert(kBooleanParameterLimit <= 4);
  constexpr size_t kScenarioBudget = 65'536;
  constexpr size_t kGuardNodeBudget = 524'288;
  const size_t assignments = size_t{1} << boolean_parameters_.size();
  std::vector<ExecutionChoice> choices(assignments);
  for (size_t bit = 0; bit < assignments; ++bit) {
    for (size_t i = 0; i < boolean_parameters_.size(); ++i) {
      choices[bit].booleans.emplace_back(boolean_parameters_[i], (bit & (size_t{1} << i)) != 0);
    }
  }
  size_t scenarios = 0, nodes = 0;
  const auto add = [&](const AccessEndpoint& access) {
    if (executions_.count(access.node)) return true;
    for (const size_t id : access.loop_stack) {
      const auto& loop = loops_.at(id);
      if (!loop.statement || loop.statement->kind_ != ForKind::Sequential || loop.trip_count == 0) {
        return true;
      }
    }
    const auto* loop = access.loop_stack.size() == 1 ? &loops_.at(access.loop_stack.front()) : nullptr;
    const auto visits = EnumerateIterations(loop, false);
    if (visits.empty()) return true;
    const size_t count = assignments * visits.size();
    if (count > kScenarioBudget - scenarios ||
        count * access.branch_path.size() * kGuardExpressionLimit > kGuardNodeBudget - nodes) {
      return false;
    }
    scenarios += count;
    auto& entry = executions_[access.node];
    entry.visits = visits.size();
    if (const auto* fences = FencesIn(access.loop_stack)) {
      const auto& list = fences->nodes;
      entry.preceding_fences = std::lower_bound(list.begin(), list.end(), access.node) - list.begin();
    }
    for (size_t i = 0; i < visits.size(); ++i) {
      for (size_t bit = 0; bit < assignments; ++bit) {
        auto& choice = choices[bit];
        choice.induction = loop ? loop->statement->loop_var_.get() : nullptr;
        choice.index = visits[i].first;
        const auto active = CheckGuards(access, choice, *this, &nodes);
        const auto mask = static_cast<uint16_t>(1U << bit);
        if (active == true) entry.must[i] |= mask;
        if (active != false) entry.may[i] |= mask;
      }
    }
    return true;
  };

  // Only proved executions of a fence can certify completion. At most
  // 32*33/2 range extensions, each covering at most eight visits.
  bool complete = true;
  if (all_pipe_fences_.size() <= kDirectionalAccessLimit) {
    for (const auto& fence : all_pipe_fences_) {
      if (!add(fence)) {
        complete = false;
        break;
      }
      if (ExecutionAt(fence.node)) fence_intervals_[fence.loop_stack].nodes.push_back(fence.node);
    }
    for (auto& item : fence_intervals_) {
      auto& [list, ranges] = item.second;
      std::sort(list.begin(), list.end());
      ranges.resize(list.size() + 1, std::vector<VisitMasks>(list.size() + 1));
      for (size_t i = 0; i < list.size(); ++i) {
        for (size_t j = i; j < list.size(); ++j) {
          const auto& fence = executions_.at(list[j]);
          if (work) ++work->fence_probes;
          for (size_t v = 0; v < fence.visits; ++v) {
            ranges[i][j + 1][v] = ranges[i][j][v] | fence.must[v];
          }
        }
      }
    }
  } else if (work) {
    ++work->bounded_analysis_fallbacks;
  }
  for (const auto& summary : summaries_) {
    if (!complete) break;
    if (summary.unsupported_accesses) continue;
    complete = std::all_of(summary.accesses.begin(), summary.accesses.end(), add);
  }
  // Partial Vec summaries can also have directional witnesses. Reuse
  // the same exclusion index there, after reserving whole-root proofs.
  for (const auto& item : directional_accesses_) {
    if (!complete) break;
    if (item.second.size() > kDirectionalAccessLimit) continue;
    complete = std::all_of(item.second.begin(), item.second.end(),
                           [&](const DirectionalAccess& access) { return add(access.endpoint); });
  }
  execution_budget_exhausted_ = !complete;
  if (work) {
    work->execution_scenarios += scenarios;
    work->guard_nodes += nodes;
    if (!complete) ++work->bounded_analysis_fallbacks;
  }
}

static HandoffStatus EvaluateHandoff(const AccessEndpoint& old, const AccessEndpoint& next, bool carried,
                                     const AccessAnalysis& analysis) {
  if (analysis.AllPipeFences().empty() && old.branch_path.empty() && next.branch_path.empty()) {
    return HandoffStatus::Possible;
  }
  if (old.loop_stack != next.loop_stack || (carried && old.loop_stack.size() != 1)) {
    return HandoffStatus::Unknown;
  }
  const auto* a = analysis.ExecutionAt(old.node);
  const auto* b = analysis.ExecutionAt(next.node);
  if (!a || !b) return HandoffStatus::Unknown;
  if (carried) {
    const auto count = analysis.Loops().at(old.loop_stack.front()).trip_count;
    if (!count || *count < 2) return HandoffStatus::Unknown;
  } else if (!ControlPathsCompatible(old.branch_path, next.branch_path, std::nullopt)) {
    return HandoffStatus::Unknown;
  }

  const auto* fences = analysis.FencesIn(old.loop_stack);
  const size_t left = a->preceding_fences, right = b->preceding_fences;
  bool possible = false, unknown = false;
  for (size_t i = 0; i < a->visits; ++i) {
    // With more than eight visits the single abstract visit represents
    // any iteration. Only IV-independent guards can establish a proof.
    const size_t first = carried && a->visits > 1 ? i + 1 : i;
    const size_t end = carried ? b->visits : i + 1;
    uint16_t completed = 0;
    if (fences) {
      if (carried) {
        completed = fences->ranges[left].back()[i];
      } else if (left < right) {
        completed = fences->ranges[left][right][i];
      }
    }
    for (size_t j = first; j < end; ++j) {
      const auto must = a->must[i] & b->must[j];
      const auto may = a->may[i] & b->may[j];
      possible |= must != 0;
      unknown |= may != must;
      uint16_t covered = completed;
      if (carried && fences) {
        covered |= fences->ranges.front()[right][j];
        // For a still later successor this entire visit intervenes.
        completed |= fences->ranges.front().back()[j];
      }
      if (must & ~covered) return HandoffStatus::Possible;
    }
  }
  if (unknown) return HandoffStatus::Unknown;
  return possible ? HandoffStatus::Completed : HandoffStatus::Impossible;
}

const char* ExecutionBlocker(const AccessEndpoint& terminal, const AccessEndpoint& initial, bool loop_carried,
                             const AccessAnalysis& analysis) {
  if (terminal.route.resource == initial.route.resource) return "same_resource";
  // Two endpoints of one operation are governed by its alias contract.
  if (terminal.statement == initial.statement) return "same_statement";
  const auto unreachable = [&](size_t id) { return analysis.Loops().at(id).trip_count == 0; };
  if (std::any_of(terminal.loop_stack.begin(), terminal.loop_stack.end(), unreachable) ||
      std::any_of(initial.loop_stack.begin(), initial.loop_stack.end(), unreachable)) {
    return "zero_trip";
  }
  const auto status = EvaluateHandoff(terminal, initial, loop_carried, analysis);
  if (status == HandoffStatus::Completed) return "ordered_completion";
  if (status == HandoffStatus::Impossible) return "incompatible_predicates";
  return nullptr;
}

}  // namespace pypto::ir::dsa_adapter::reuse_access
