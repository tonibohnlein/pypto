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

#include "src/ir/transforms/dsa/reuse_execution_paths.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/dsa/reuse_access_analysis.h"
#include "src/ir/transforms/dsa/reuse_access_contracts.h"
#include "src/ir/transforms/dsa/reuse_control_flow.h"
#include "src/ir/transforms/dsa/reuse_execution_order.h"

namespace pypto::ir::dsa_adapter::reuse_access {

/// True when `earlier`'s access is guaranteed to finish before `later`'s
/// begins. Reachability alone is not enough: a resource's issue chain runs
/// through both arms of a branch, so it can connect two accesses that never
/// execute together. Mutually exclusive accesses order neither way.
bool CompletionOrdered(const OrderIndex& order, const AccessEndpoint& earlier, const AccessEndpoint& later) {
  // A break, continue or conditional return can bypass a lexically later
  // access, even when its branch ancestry covers the earlier one.
  if (earlier.preceding_early_exits != later.preceding_early_exits) return false;
  if (!ControlPathsCompatible(earlier.branch_path, later.branch_path, std::nullopt)) return false;
  return order.CompletesBefore(earlier.node, later.node);
}

bool CoversControlPath(const AccessEndpoint& dominating, const AccessEndpoint& guarded) {
  return dominating.loop_stack == guarded.loop_stack &&
         std::includes(guarded.branch_path.begin(), guarded.branch_path.end(), dominating.branch_path.begin(),
                       dominating.branch_path.end());
}

namespace {

struct BlockLaunch {
  int64_t index;
  int64_t count;
};

struct StructuralGuardProbe {
  static constexpr size_t kSampleLimit = 12;
  std::optional<int64_t> sample;
  std::set<int64_t>* candidates;
  std::optional<BlockLaunch> launch;
  const Call* read = nullptr;
  bool needs_sample = false;
  bool queries_launch = false;
  bool sample_dynamic_loops = false;
  bool used_tensor_value = false;
  std::optional<int64_t> uniform_tensor_value = std::nullopt;
  std::set<int64_t>* divisors = nullptr;
  size_t expression_limit = kGuardExpressionLimit;

  void RecordLiteral(int64_t value) {
    if (!candidates || candidates->size() >= kSampleLimit) return;
    candidates->insert(value);
    if (value > std::numeric_limits<int64_t>::min() && candidates->size() < kSampleLimit)
      candidates->insert(value - 1);
    if (value < std::numeric_limits<int64_t>::max() && candidates->size() < kSampleLimit)
      candidates->insert(value + 1);
  }
};

bool FitsInteger(int64_t value, DataType dtype) {
  const auto bits = dtype.GetBit();
  if (!dtype.IsInt() || bits == 0) return false;
  if (bits >= 64) return dtype.IsSignedInt() || value >= 0;
  const auto limit = int64_t{1} << (bits - dtype.IsSignedInt());
  return value >= (dtype.IsSignedInt() ? -limit : 0) && value < limit;
}

bool IsLosslessIntegerCast(DataType input, DataType result) {
  if (!input.IsInt() || !result.IsInt()) return false;
  if (input.IsSignedInt() == result.IsSignedInt()) return input.GetBit() <= result.GetBit();
  return result.IsSignedInt() && input.GetBit() < result.GetBit();
}

std::optional<int64_t> EvaluateCheckedArithmetic(const BinaryExpr& expression, int64_t lhs, int64_t rhs,
                                                 const ExecutionChoice& choice,
                                                 const StructuralGuardProbe* probe, bool fixed) {
  const auto kind = expression.GetKind();
  const auto type = As<ScalarType>(expression.GetType());
  if (!type) return std::nullopt;
  if (fixed) {
    // The address witness has a smaller domain than guard arithmetic.
    constexpr auto limit = FixedVecValues::kIndexOperandLimit;
    if (type->dtype_ != DataType::INDEX || lhs < 0 || rhs < 0 || lhs > limit || rhs > limit)
      return std::nullopt;
  } else {
    if (!probe && !choice.evaluate_loop_bounds &&
        !(kind == ObjectKind::Add && choice.allow_checked_addition) &&
        !(kind == ObjectKind::Mul && choice.allow_checked_multiplication))
      return std::nullopt;
    const auto left = As<ScalarType>(expression.left_->GetType());
    const auto right = As<ScalarType>(expression.right_->GetType());
    if (!left || !right || (type->dtype_ != DataType::INDEX && type->dtype_ != DataType::INT64) ||
        left->dtype_ != type->dtype_ || right->dtype_ != type->dtype_)
      return std::nullopt;
  }
  if (kind == ObjectKind::Min) return std::min(lhs, rhs);
  if (kind == ObjectKind::Max) return std::max(lhs, rhs);
  if (kind == ObjectKind::FloorDiv || kind == ObjectKind::FloorMod) {
    const bool remainder = kind == ObjectKind::FloorMod;
    if (lhs < 0 || rhs <= 0 ||
        (remainder && !fixed && !choice.evaluate_loop_bounds && !(probe && probe->sample_dynamic_loops)))
      return std::nullopt;
    return remainder ? lhs % rhs : lhs / rhs;
  }
  int64_t result;
  const auto overflow = kind == ObjectKind::Sub   ? __builtin_sub_overflow(lhs, rhs, &result)
                        : kind == ObjectKind::Mul ? __builtin_mul_overflow(lhs, rhs, &result)
                                                  : __builtin_add_overflow(lhs, rhs, &result);
  if (overflow) return std::nullopt;
  return result;
}

std::optional<int64_t> EvaluateGuardImpl(const ExprPtr& expression, const ExecutionChoice& choice,
                                         const AccessAnalysis& analysis, size_t* budget,
                                         StructuralGuardProbe* probe, const FixedVecValues* fixed = nullptr,
                                         size_t depth = 0) {
  if (!expression || (fixed && depth > 16) || (budget && !*budget)) return std::nullopt;
  if (budget) --*budget;
  const auto evaluate = [&](const ExprPtr& operand) {
    return EvaluateGuardImpl(operand, choice, analysis, budget, probe, fixed, depth + 1);
  };
  if (const auto constant = As<ConstInt>(expression)) {
    if (probe) probe->RecordLiteral(constant->value_);
    return constant->value_;
  }
  if (const auto constant = As<ConstBool>(expression)) {
    if (!fixed) return constant->value_;
    return std::nullopt;
  }
  if (const auto var = AsVarLike(expression)) {
    if (fixed) {
      if (const auto local = fixed->locals.find(var.get()); local != fixed->locals.end())
        return local->second;
      if (fixed->inputs && fixed->inputs->unit_stride == var.get()) return FixedVecInputs::kUnitStride;
      const auto type = As<ScalarType>(var->GetType());
      if (fixed->inputs && type && type->dtype_.IsInt() && analysis.IsParameter(var.get()))
        return fixed->inputs->ParameterValue(var.get());
      // An enclosing iteration can define offsets and valid extents used
      // by the inner loop. Follow only index SSA under the same bindings.
      if (fixed->inputs && type && type->dtype_ == DataType::INDEX)
        return evaluate(analysis.DefinitionOf(var));
      return std::nullopt;
    }
    if (var.get() == choice.induction) return choice.index;
    if (var.get() == choice.second_induction) return choice.second_index;
    if (choice.enclosing_indices) {
      for (const auto& [induction, index] : *choice.enclosing_indices)
        if (var.get() == induction) return index;
    }
    for (const auto& [parameter, value] : choice.booleans) {
      if (var.get() == parameter) return value;
    }
    if (probe && analysis.IsParameter(var.get())) {
      const auto type = As<ScalarType>(var->GetType());
      if (type && type->dtype_.IsInt()) {
        // Try one consistent assignment across all integer inputs. This
        // is only a positive witness and cannot exclude other assignments.
        probe->needs_sample = true;
        if (probe->sample && FitsInteger(*probe->sample, type->dtype_)) return probe->sample;
      }
    }
    if (choice.evaluate_loop_bounds || (probe && probe->sample_dynamic_loops)) {
      if (const auto* join = analysis.ScalarJoinOf(var.get())) {
        const auto condition = evaluate(join->condition);
        if (!condition) return std::nullopt;
        return evaluate(*condition ? join->yes : join->no);
      }
    }
    return evaluate(analysis.DefinitionOf(var));
  }
  if (fixed || probe || choice.evaluate_loop_bounds) {
    if (const auto cast = As<Cast>(expression)) {
      const auto type = As<ScalarType>(cast->GetType());
      const auto input = As<ScalarType>(cast->operand_->GetType());
      if (fixed) {
        if (!type || type->dtype_ != DataType::INDEX || !input || !input->dtype_.IsInt()) return std::nullopt;
        const auto value = evaluate(cast->operand_);
        if (value && *value >= 0 && *value <= FixedVecValues::kIndexOperandLimit) return value;
        return std::nullopt;
      }
      const bool accepts_bool = choice.evaluate_loop_bounds || (probe && probe->sample_dynamic_loops);
      if (type && input &&
          (IsLosslessIntegerCast(input->dtype_, type->dtype_) ||
           (accepts_bool && input->dtype_ == DataType::BOOL && type->dtype_.IsInt())))
        return evaluate(cast->operand_);
    }
  }
  if (fixed) {
    const auto call = As<Call>(expression);
    if (IsOp(call, "tile.get_block_idx") && call->args_.empty()) return FixedVecInputs::kWorker;
  } else if (probe) {
    const auto call = As<Call>(expression);
    // Subblock zero is a possible participant. Never use a sample
    // to prove exclusion or completion for other participants.
    if (IsOp(call, "tile.get_subblock_idx")) return 0;
    if (IsOp(call, "tile.get_block_idx") || IsOp(call, "tile.get_block_num")) {
      probe->queries_launch = true;
      if (!probe->launch) return std::nullopt;
      return IsOp(call, "tile.get_block_idx") ? probe->launch->index : probe->launch->count;
    }
    if (IsOp(call, "tensor.read") && call->args_.size() == 2) {
      const auto param = AsVarLike(call->args_[0]);
      const auto type = As<ScalarType>(call->GetType());
      if (probe->sample_dynamic_loops) {
        probe->used_tensor_value = true;
        if (!param || !type || !FitsInteger(probe->uniform_tensor_value.value_or(0), type->dtype_) ||
            !analysis.IsReadOnlyTensorParameter(param.get())) {
          return std::nullopt;
        }
        const auto tensor = As<TensorType>(param->GetType());
        const auto index = As<MakeTuple>(call->args_[1]);
        if (!index || !tensor || index->elements_.size() != tensor->shape_.size()) return std::nullopt;
        for (size_t i = 0; i < index->elements_.size(); ++i) {
          const auto axis = evaluate(index->elements_[i]);
          const auto length = ConstantValue(tensor->shape_[i]);
          if (!axis || !length || *axis < 0 || *axis >= *length) return std::nullopt;
        }
        return probe->uniform_tensor_value;
      }
      // All references along the path must use the same read. Distinct
      // reads could alias or have dependent contents.
      if (param && analysis.IsParameter(param.get()) && type && type->dtype_.IsInt() &&
          (!probe->read || probe->read == call.get())) {
        probe->read = call.get();
        probe->needs_sample = true;
        if (probe->sample && FitsInteger(*probe->sample, type->dtype_)) return probe->sample;
      }
      return std::nullopt;
    }
  }
  if (const auto logical_not = As<Not>(expression)) {
    if (fixed) return std::nullopt;
    const auto value = evaluate(logical_not->operand_);
    if (value) return !*value;
    return std::nullopt;
  }
  const auto binary = std::dynamic_pointer_cast<const BinaryExpr>(expression);
  if (!binary) return std::nullopt;
  const auto lhs = evaluate(binary->left_);
  const auto rhs = evaluate(binary->right_);
  if (probe && probe->divisors && rhs && *rhs > 1 && As<FloorDiv>(expression) &&
      probe->divisors->size() < 4) {
    probe->divisors->insert(*rhs);
  }
  if (!lhs || !rhs) return std::nullopt;
  switch (expression->GetKind()) {
    case ObjectKind::Sub:
    case ObjectKind::Min:
    case ObjectKind::Max:
    case ObjectKind::FloorDiv:
    case ObjectKind::FloorMod:
    case ObjectKind::Add:
    case ObjectKind::Mul:
      return EvaluateCheckedArithmetic(*binary, *lhs, *rhs, choice, probe, fixed != nullptr);
    default:
      break;
  }
  if (fixed) return std::nullopt;
  switch (expression->GetKind()) {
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

std::optional<bool> CheckGuards(const AccessEndpoint& access, const ExecutionChoice& choice,
                                const AccessAnalysis& analysis, size_t* nodes,
                                StructuralGuardProbe* probe = nullptr) {
  bool unknown = false;
  for (const auto& branch : access.branch_path) {
    size_t budget = kGuardExpressionLimit;
    const auto value = EvaluateGuardImpl(analysis.Guards().at(branch.id), choice, analysis, &budget, probe);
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

std::optional<int64_t> EvaluateGuard(const ExprPtr& expression, const ExecutionChoice& choice,
                                     const AccessAnalysis& analysis, size_t& budget) {
  return EvaluateGuardImpl(expression, choice, analysis, &budget, nullptr);
}

std::optional<int64_t> FixedVecValues::Evaluate(const ExprPtr& expression) const {
  size_t budget = 128;
  return EvaluateGuardImpl(expression, {}, analysis, &budget, nullptr, this);
}

std::optional<bool> Executes(const AccessEndpoint& access, const ExecutionChoice& choice,
                             const AccessAnalysis& analysis) {
  return CheckGuards(access, choice, analysis, nullptr);
}

std::vector<std::pair<int64_t, int64_t>> EnumerateAdjacentVisits(int64_t start, int64_t stop, int64_t step) {
  const auto count =
      std::min<uint64_t>(transform_utils::ComputeUnsignedTripCount(start, stop, step), kLoopIterationLimit);
  std::vector<std::pair<int64_t, int64_t>> visits;
  for (uint64_t i = 1; i < count; ++i) {
    // Both endpoints lie within the signed loop bounds by construction.
    const int64_t next = start + step;
    visits.emplace_back(start, next);
    start = next;
  }
  return visits;
}

// Enumerate only bounded, constant loop values. The null pair preserves the
// handoff analysis fallback for an unenumerated loop or no enclosing loop.
std::vector<IterationPair> EnumerateIterations(const CountedLoop* loop, bool carried) {
  std::vector<IterationPair> iterations;
  if (loop && loop->trip_count && *loop->trip_count <= kLoopIterationLimit) {
    const auto step = transform_utils::EvalConstInt(loop->statement->step_);
    const auto start = transform_utils::EvalConstInt(loop->statement->start_);
    if (!step || !start) return {};
    if (carried) {
      const auto stop = transform_utils::EvalConstInt(loop->statement->stop_);
      if (!stop) return {};
      for (const auto& [first, next] : EnumerateAdjacentVisits(*start, *stop, *step)) {
        iterations.emplace_back(first, next);
      }
      return iterations;
    }
    int64_t current = *start;
    for (uint64_t iteration = 0; iteration < *loop->trip_count; ++iteration) {
      iterations.emplace_back(current, current);
      if (iteration + 1 == *loop->trip_count) break;
      // A successor within the signed loop bounds is representable.
      current += *step;
    }
  } else {
    // Without enumerated IV values, an independent or unconditional guard
    // can still witness a handoff if the loop executes. An IV-dependent guard
    // remains unknown. The reverse case above requires two actual trips.
    iterations.emplace_back(std::nullopt, std::nullopt);
  }
  return iterations;
}

bool IsLoopPrefix(const std::vector<size_t>& prefix, const std::vector<size_t>& scope) {
  return prefix.size() <= scope.size() && std::equal(prefix.begin(), prefix.end(), scope.begin());
}

bool BindLoopSuffix(const AccessAnalysis& analysis, const std::vector<size_t>& prefix,
                    const std::vector<size_t>& scope, LoopBoundary boundary, ExecutionChoice& choice,
                    LoopBindings& indices, size_t& budget) {
  if (!IsLoopPrefix(prefix, scope)) return false;
  choice.enclosing_indices = &indices;
  for (size_t depth = prefix.size(); depth < scope.size(); ++depth) {
    const auto& loop = analysis.Loops().at(scope[depth]);
    if (!loop.statement || loop.statement->kind_ != ForKind::Sequential || loop.trip_count == 0) return false;
    if (boundary == LoopBoundary::Last) {
      const auto visits = EnumerateIterations(&loop, false);
      if (visits.empty() || !visits.back().first) return false;
      indices.emplace_back(loop.statement->loop_var_.get(), *visits.back().first);
      continue;
    }
    const auto start = EvaluateGuard(loop.statement->start_, choice, analysis, budget);
    if (!loop.trip_count) {
      const auto stop = EvaluateGuard(loop.statement->stop_, choice, analysis, budget);
      const auto step = EvaluateGuard(loop.statement->step_, choice, analysis, budget);
      if (!start || !stop || !step || *step <= 0 || *start >= *stop) return false;
    }
    // A known nonempty loop can still establish a first visit when the
    // initializer and guards do not require its unresolved IV value.
    if (start) indices.emplace_back(loop.statement->loop_var_.get(), *start);
  }
  return true;
}

static bool HasCompletingFence(const AccessEndpoint& old, const AccessEndpoint& next,
                               const AccessAnalysis& analysis, const ExecutionChoice& before,
                               const ExecutionChoice& after, bool carried) {
  if (!carried && analysis.HasUnconditionalFenceBetween(old.node, next.node)) return true;
  const auto& fences = analysis.ScopedFences();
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

namespace {

bool HasVisit(const VisitMasks& masks) {
  return std::any_of(masks.begin(), masks.end(), [](auto mask) { return mask != 0; });
}

std::optional<int64_t> DistributedStop(const CountedLoop& loop, const AccessAnalysis& analysis) {
  if (!loop.statement || loop.statement->kind_ != ForKind::Sequential || loop.trip_count) return {};
  const auto query = [&](ExprPtr value) -> CallPtr {
    // Bound the walk through scalar relabels independently of loop trips.
    constexpr size_t kMaxQueryCasts = 8;
    for (size_t depth = 0; depth <= kMaxQueryCasts; ++depth) {
      if (const auto var = AsVarLike(value)) value = analysis.DefinitionOf(var);
      if (auto call = As<Call>(value)) return call;
      const auto cast = As<Cast>(value);
      if (!cast) break;
      const auto input = As<ScalarType>(cast->operand_->GetType());
      const auto output = As<ScalarType>(cast->GetType());
      if (!input || !output || !IsLosslessIntegerCast(input->dtype_, output->dtype_)) break;
      value = cast->operand_;
    }
    return {};
  };
  if (!IsOp(query(loop.statement->start_), "tile.get_block_idx") ||
      !IsOp(query(loop.statement->step_), "tile.get_block_num"))
    return {};
  return transform_utils::EvalConstInt(loop.statement->stop_);
}

// A branch is evaluated at its own enclosing loop depth, even when the
// operation lives in a deeper reduction. Keep at most eight concrete visits
// across the ancestors. A missing induction value leaves its uses unresolved.
std::vector<LoopBindings> GuardVisits(const AccessEndpoint& access, const AccessAnalysis& analysis) {
  std::vector<LoopBindings> visits(1);
  const auto depth = access.branch_path.back().loop_depth;
  for (size_t i = 0; i < depth; ++i) {
    const auto& loop = analysis.Loops().at(access.loop_stack[i]);
    auto iterations = EnumerateIterations(&loop, false);
    std::vector<LoopBindings> next;
    for (const auto& visit : visits) {
      for (const auto& iteration : iterations) {
        if (next.size() == kLoopIterationLimit) break;
        auto indices = visit;
        if (iteration.first) indices.emplace_back(loop.statement->loop_var_.get(), *iteration.first);
        next.push_back(std::move(indices));
      }
      if (next.size() == kLoopIterationLimit) break;
    }
    visits = std::move(next);
  }
  return visits;
}

struct ExecutionBudget {
  static constexpr size_t kScenarioLimit = 65'536;
  static constexpr size_t kGuardNodeLimit = 524'288;
  size_t scenarios = 0;
  size_t nodes = 0;
  bool exhausted = false;

  bool Reserve(size_t count, size_t branches) {
    if (count > kScenarioLimit - scenarios ||
        count * branches * kGuardExpressionLimit > kGuardNodeLimit - nodes) {
      exhausted = true;
      return false;
    }
    scenarios += count;
    return true;
  }
};

bool ProbeGuard(const AccessEndpoint& operation, const AccessAnalysis& analysis,
                const std::vector<LoopBindings>& visits, std::vector<ExecutionChoice>& choices,
                StructuralGuardProbe& probe, ExecutionBudget& budget) {
  for (const auto& visit : visits) {
    for (auto& choice : choices) {
      if (!budget.Reserve(1, operation.branch_path.size())) return false;
      choice.enclosing_indices = &visit;
      probe.read = nullptr;
      const auto active = CheckGuards(operation, choice, analysis, &budget.nodes, &probe);
      choice.enclosing_indices = nullptr;
      if (active == true) return true;
    }
  }
  return false;
}

struct SampledSuccessor {
  const AccessEndpoint& initial;
  size_t owner_depth;
  LoopBindings terminal_suffix;
};

bool HasSampledVisit(const AccessEndpoint& access, const AccessAnalysis& analysis, size_t& budget,
                     const SampledSuccessor* successor = nullptr, size_t expression_limit = 384);

bool HasDynamicLoop(const AccessEndpoint& access, const AccessAnalysis& analysis) {
  return std::any_of(access.loop_stack.begin(), access.loop_stack.end(),
                     [&](size_t id) { return !analysis.Loops().at(id).trip_count; });
}

std::optional<LoopEntryMasks> BuildLoopEntryMasks(const std::vector<size_t>& loop_stack,
                                                  const AccessAnalysis& analysis,
                                                  const std::vector<ExecutionChoice>& choices,
                                                  ExecutionBudget& budget) {
  // Leave ancestor IVs unbound. If an inner bound depends on one, no
  // sampled ancestor value can prove that the entire scope is empty.
  if (!budget.Reserve(choices.size(), 3 * loop_stack.size())) return std::nullopt;
  LoopEntryMasks masks;
  for (size_t bit = 0; bit < choices.size(); ++bit) {
    auto choice = choices[bit];
    choice.evaluate_loop_bounds = true;
    const auto evaluate = [&](const ExprPtr& expr) {
      size_t remaining = kGuardExpressionLimit;
      const auto value = EvaluateGuard(expr, choice, analysis, remaining);
      budget.nodes += kGuardExpressionLimit - remaining;
      return value;
    };
    bool known = true, empty = false, may_repeat = true;
    for (const auto id : loop_stack) {
      const auto& loop = analysis.Loops().at(id);
      if (loop.trip_count == 0) {
        empty = true;
        break;
      }
      if (loop.trip_count) {
        if (id == loop_stack.back()) may_repeat = *loop.trip_count > 1;
        continue;
      }
      if (!loop.statement || loop.statement->kind_ != ForKind::Sequential) {
        known = false;
        continue;
      }
      const auto start = evaluate(loop.statement->start_);
      const auto stop = evaluate(loop.statement->stop_);
      const auto step = evaluate(loop.statement->step_);
      if (!start || !stop || !step || *step <= 0) {
        known = false;
      } else if (*start >= *stop) {
        empty = true;
        break;
      } else if (id == loop_stack.back()) {
        may_repeat = transform_utils::ComputeUnsignedTripCount(*start, *stop, *step) > 1;
      }
    }
    if (empty) continue;
    const auto mask = static_cast<uint16_t>(1U << bit);
    masks.may |= mask;
    if (may_repeat && (loop_stack.empty() || !analysis.Loops().at(loop_stack.back()).at_most_once))
      masks.may_repeat |= mask;
    if (known) masks.must |= mask;
  }
  return masks;
}

bool QualifyStructuralGuard(const AccessEndpoint& operation, const AccessAnalysis& analysis,
                            std::vector<ExecutionChoice>& choices, ExecutionBudget& budget) {
  // A branch can be satisfiable only when an enclosing loop is empty.
  // Use one assignment for the complete visit, including loops inside the
  // arm. A positive sample never populates the exclusion or fence masks.
  if (HasDynamicLoop(operation, analysis)) {
    const auto allowance = std::min<size_t>(32'768, ExecutionBudget::kGuardNodeLimit - budget.nodes);
    size_t remaining = allowance;
    // Keep the control index's per-expression bound. Dedicated transfer
    // queries have a separate budget for deeper address expressions.
    const bool witnessed = HasSampledVisit(operation, analysis, remaining, nullptr, kGuardExpressionLimit);
    budget.nodes += allowance - remaining;
    budget.exhausted |= budget.nodes == ExecutionBudget::kGuardNodeLimit;
    return witnessed;
  }

  bool queries_launch = false;
  const auto visits = GuardVisits(operation, analysis);
  const auto try_launch = [&](std::optional<BlockLaunch> launch) {
    std::set<int64_t> samples;
    StructuralGuardProbe discovery{std::nullopt, &samples, launch};
    if (ProbeGuard(operation, analysis, visits, choices, discovery, budget)) return true;
    queries_launch |= discovery.queries_launch;
    if (discovery.needs_sample) {
      for (const auto sample : samples) {
        if (budget.exhausted) break;
        StructuralGuardProbe probe{sample, nullptr, launch};
        if (ProbeGuard(operation, analysis, visits, choices, probe, budget)) return true;
      }
    }
    return false;
  };
  if (try_launch(std::nullopt)) return true;
  const auto blocks = analysis.StructuralBlockCount();
  return queries_launch && blocks > 0 && !budget.exhausted &&
         (try_launch(BlockLaunch{0, blocks}) || try_launch(BlockLaunch{blocks - 1, blocks}));
}

std::vector<ExecutionChoice> BooleanChoices(const std::vector<const Var*>& parameters) {
  static_assert(kBooleanParameterLimit <= 4);
  const size_t assignments = size_t{1} << parameters.size();
  std::vector<ExecutionChoice> choices(assignments);
  for (size_t bit = 0; bit < assignments; ++bit) {
    for (size_t i = 0; i < parameters.size(); ++i) {
      choices[bit].booleans.emplace_back(parameters[i], (bit & (size_t{1} << i)) != 0);
    }
  }
  return choices;
}

}  // namespace

void AccessAnalysis::RefineDistributedVisits(const FunctionPtr& function, CallerGmDisjointness& caller) {
  if (function->func_type_ != FunctionType::AIV) return;
  for (auto& [id, loop] : loops_) {
    const auto stop = DistributedStop(loop, *this);
    if (!stop || *stop <= 0) continue;
    const auto width = caller.MinimumLaunchWidth(function);
    if (!width) return;
    // Worker i starts at i and advances by the launch width. Even worker
    // zero cannot reach a second iteration when width >= exclusive stop.
    loop.at_most_once = *width >= *stop;
  }
}

// Whole-root queries only need exclusion proofs. Build each statement's
// truth table once, in a deterministic order independent of pair enumeration.
// An omitted statement has unknown execution, never an empty execution set.
void AccessAnalysis::BuildExecutionMasks(ReuseRecognitionWork* work) {
  if (summaries_.size() < 2 || HasEarlyExit() || ExceedsDirectionalControlDepth()) return;
  if (guards_.empty() && scoped_fences_.empty()) {
    // A Boolean bound alone can rule out a second visit.
    if (boolean_parameters_.empty() ||
        std::none_of(loops_.begin(), loops_.end(), [](const auto& item) { return !item.second.trip_count; }))
      return;
  }
  if (boolean_parameters_.size() > kBooleanParameterLimit) {
    if (work) ++work->bounded_analysis_fallbacks;
    return;
  }
  auto choices = BooleanChoices(boolean_parameters_);
  const size_t assignments = choices.size();
  ExecutionBudget budget;
  std::set<std::vector<size_t>> dynamic_scopes;
  const auto add = [&](const AccessEndpoint& access) {
    if (executions_.count(access.node)) return true;
    bool dynamic = false;
    for (const size_t id : access.loop_stack) {
      const auto& loop = loops_.at(id);
      dynamic |= !loop.trip_count.has_value();
      if (!loop.statement || loop.statement->kind_ != ForKind::Sequential || loop.trip_count == 0) {
        return true;
      }
    }
    const auto* loop = access.loop_stack.size() == 1 ? &loops_.at(access.loop_stack.front()) : nullptr;
    const auto visits = EnumerateIterations(loop, false);
    if (visits.empty()) return true;
    if (!budget.Reserve(assignments * visits.size(), access.branch_path.size())) return false;
    if (dynamic) dynamic_scopes.insert(access.loop_stack);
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
        const auto active = CheckGuards(access, choice, *this, &budget.nodes);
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
  if (scoped_fences_.size() <= kDirectionalAccessLimit) {
    for (const auto& fence : scoped_fences_) {
      if (!add(fence)) {
        complete = false;
        break;
      }
      if (ExecutionAt(fence.node)) fence_intervals_[fence.loop_stack].nodes.push_back(fence.node);
    }
    for (auto& item : fence_intervals_) {
      auto& [list, ranges, possible_ranges] = item.second;
      std::sort(list.begin(), list.end());
      ranges.resize(list.size() + 1, std::vector<VisitMasks>(list.size() + 1));
      possible_ranges = ranges;
      for (size_t i = 0; i < list.size(); ++i) {
        for (size_t j = i; j < list.size(); ++j) {
          const auto& fence = executions_.at(list[j]);
          if (work) ++work->fence_probes;
          for (size_t v = 0; v < fence.visits; ++v) {
            ranges[i][j + 1][v] = ranges[i][j][v] | fence.must[v];
            possible_ranges[i][j + 1][v] = possible_ranges[i][j][v] | fence.may[v];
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
  // Structural operations can use the remaining budget without discarding
  // the completed frontier proofs. The work counters cover both stages.
  execution_budget_exhausted_ = !complete;
  for (const auto& [node, operation] : operations_) {
    if (!complete) break;
    complete = add(operation);
  }
  // Share one positive witness per arm and loop scope. The masks and
  // fence ranges above never receive concrete tensor data or launch choices.
  for (auto& choice : choices) {
    choice.induction = nullptr;
    choice.index = std::nullopt;
  }
  for (const auto& scope : dynamic_scopes) {
    if (!complete) break;
    const auto entry = BuildLoopEntryMasks(scope, *this, choices, budget);
    if (entry) {
      loop_entries_.emplace(scope, *entry);
    } else {
      complete = false;
    }
  }
  for (const auto& [node, operation] : operations_) {
    if (!complete || (!track_matrix_operands_ && !(use_directional_policy_ && HasRepeatingLoop()))) break;
    if (operation.branch_path.empty()) continue;
    const auto* masks = ExecutionAt(node);
    if (!masks || !HasVisit(masks->may) || (HasVisit(masks->must) && !HasDynamicLoop(operation, *this)))
      continue;
    auto [entry, inserted] = structural_guards_.try_emplace(
        std::make_pair(operation.branch_path.back(), operation.loop_stack), false);
    if (!inserted) continue;
    entry->second = QualifyStructuralGuard(operation, *this, choices, budget);
    complete = !budget.exhausted;
  }
  if (work) {
    work->execution_scenarios += budget.scenarios;
    work->guard_nodes += budget.nodes;
    if (!complete) ++work->bounded_analysis_fallbacks;
  }
}

bool AccessAnalysis::HasStructuralExecution(const AccessEndpoint& access) const {
  for (const auto id : access.loop_stack) {
    const auto& loop = loops_.at(id);
    if (!loop.statement || loop.statement->kind_ != ForKind::Sequential || loop.trip_count == 0) return false;
    if (const auto stop = DistributedStop(loop, *this); stop && *stop <= 0) {
      return false;
    }
  }
  if (access.branch_path.empty()) return true;
  const auto* masks = ExecutionAt(access.node);
  if (!masks || !HasVisit(masks->may)) return false;
  if (HasVisit(masks->must) && !HasDynamicLoop(access, *this)) return true;
  const auto witness = structural_guards_.find({access.branch_path.back(), access.loop_stack});
  return witness != structural_guards_.end() && witness->second;
}

// Mask rows are comparable only within one lexical loop scope.
static std::optional<std::pair<const ExecutionMasks*, const ExecutionMasks*>> MatchedVisitMasks(
    const AccessAnalysis& analysis, const AccessEndpoint& first, const AccessEndpoint& second) {
  if (first.loop_stack != second.loop_stack) return std::nullopt;
  const auto* lhs = analysis.ExecutionAt(first.node);
  const auto* rhs = analysis.ExecutionAt(second.node);
  if (!lhs || !rhs || lhs->visits != rhs->visits) return std::nullopt;
  return std::pair{lhs, rhs};
}

bool MayExecuteOnSameVisit(const AccessAnalysis& analysis, const AccessEndpoint& first,
                           const AccessEndpoint& second) {
  if (!ControlPathsCompatible(first.branch_path, second.branch_path, std::nullopt)) return false;
  const auto masks = MatchedVisitMasks(analysis, first, second);
  if (!masks) return true;
  const auto [lhs, rhs] = *masks;
  for (size_t visit = 0; visit < lhs->visits; ++visit) {
    if (lhs->may[visit] & rhs->may[visit]) return true;
  }
  return false;
}

// A conditional backedge has to stay on the same arm in the next visit.
// Match predicates by their values, never by the identities of their Ifs.
// A dynamic invariant bound gives evidence conditional on entering that
// arm. Compound predicates require an actual shared execution witness.
static bool HasInvariantVisitPredicate(const AccessAnalysis& analysis, const CountedLoop& loop,
                                       const AccessEndpoint& old, const AccessEndpoint& next) {
  if (!analysis.HasStructuralExecution(old) || !analysis.HasStructuralExecution(next)) return false;
  bool conditional = false;
  for (size_t i = 0; i < old.branch_path.size(); ++i) {
    const auto a = old.branch_path[i], b = next.branch_path[i];
    const auto guard = analysis.Guards().at(a.id);
    if (a.alternative != b.alternative || !AreExprsEqual(guard, analysis.Guards().at(b.id))) return false;
    size_t budget = kGuardExpressionLimit;
    if (const auto constant = EvaluateGuard(guard, {}, analysis, budget)) {
      if (*constant == a.alternative) return false;
      continue;
    }
    if (conditional) return false;
    conditional = true;
    if (const auto var = AsVarLike(guard)) {
      if (!analysis.IsLoopInvariantValue(var.get(), loop)) return false;
      continue;
    }
    const auto cmp = As<BinaryExpr>(guard);
    if (!cmp || !As<Eq>(guard)) return false;
    const auto arg = ConstantValue(cmp->left_) ? cmp->right_ : cmp->left_;
    const auto other = arg == cmp->right_ ? cmp->left_ : cmp->right_;
    const auto v = AsVarLike(arg);
    if (!ConstantValue(other) || !v || !analysis.IsLoopInvariantValue(v.get(), loop)) return false;
  }
  return true;
}

RecurringGuard ClassifyRecurringGuard(const AccessAnalysis& analysis, const CountedLoop& loop,
                                      const AccessEndpoint& terminal, const AccessEndpoint& initial,
                                      RecurringGuardMode mode) {
  if (terminal.loop_stack != initial.loop_stack || terminal.branch_path.size() != initial.branch_path.size())
    return RecurringGuard::Unproved;
  if (HasInvariantVisitPredicate(analysis, loop, terminal, initial))
    return RecurringGuard::InvariantPredicate;
  // Exact masks can qualify equivalent expressions. The same nonempty
  // assignments must execute both endpoints on every represented visit.
  if (mode == RecurringGuardMode::InvariantOnly || terminal.branch_path.empty() ||
      terminal.branch_path.back().alternative != initial.branch_path.back().alternative)
    return RecurringGuard::Unproved;
  const auto masks = MatchedVisitMasks(analysis, terminal, initial);
  if (!masks) return RecurringGuard::Unproved;
  const auto [lhs, rhs] = *masks;
  if (lhs->visits < 2 || lhs->must[0] == 0) return RecurringGuard::Unproved;
  for (size_t visit = 0; visit < lhs->visits; ++visit) {
    if (lhs->must[visit] != lhs->must[0] || lhs->must[visit] != lhs->may[visit] ||
        rhs->must[visit] != lhs->must[visit] || rhs->must[visit] != rhs->may[visit])
      return RecurringGuard::Unproved;
  }
  return RecurringGuard::ExactMasks;
}

// A store window and its guard must hold for the same worker, scalar
// stride and address origin. An independent positive sample is insufficient.
// The straight-line body has one enclosing path, so check it once per loop.
VisitStatus FindFixedStoreVisit(const AccessAnalysis& analysis, const Site& anchor, size_t carrying_loop,
                                const FixedVecInputs& inputs) {
  const auto* op = analysis.OperationAt(anchor);
  if (!op || analysis.HasEarlyExit() || analysis.ExceedsDirectionalControlDepth() || op->loop_stack.empty() ||
      op->loop_stack.back() != carrying_loop)
    return VisitStatus::Unknown;
  const auto& loop = analysis.Loops().at(carrying_loop);
  if (loop.at_most_once) return VisitStatus::Impossible;
  for (auto id : op->loop_stack) {
    if (analysis.Loops().at(id).trip_count == 0) return VisitStatus::Impossible;
  }
  if (loop.has_all_pipe_fence) return VisitStatus::Unknown;
  if (op->branch_path.empty()) {
    // The carrying loop has two concrete visits. An enclosing loop may
    // still require an additional entry condition.
    for (auto id : op->loop_stack) {
      if (id != carrying_loop && !analysis.Loops().at(id).trip_count) return VisitStatus::ConditionalOnEntry;
    }
    return VisitStatus::Witnessed;
  }
  if (op->loop_stack.size() != 1 || op->branch_path.back().loop_depth != 0 ||
      analysis.BooleanParameters().size() > kBooleanParameterLimit)
    return VisitStatus::Unknown;
  auto choices = BooleanChoices(analysis.BooleanParameters());
  LoopBindings bindings;
  if (inputs.unit_stride)
    bindings.emplace_back(inputs.unit_stride, inputs.ParameterValue(inputs.unit_stride));
  StructuralGuardProbe probe{FixedVecInputs::kDefaultInteger, nullptr, std::nullopt};
  if (analysis.StructuralBlockCount() > 0)
    probe.launch = BlockLaunch{FixedVecInputs::kWorker, analysis.StructuralBlockCount()};
  ExecutionBudget budget;
  return ProbeGuard(*op, analysis, {bindings}, choices, probe, budget) ? VisitStatus::Witnessed
                                                                       : VisitStatus::Unknown;
}

enum class HandoffEvidence { Conservative, Positive };

static HandoffStatus EvaluateHandoff(const AccessEndpoint& old, const AccessEndpoint& next,
                                     IterationRelation relation, const AccessAnalysis& analysis,
                                     HandoffEvidence evidence) {
  const bool carried = relation != IterationRelation::Forward;
  if (!carried && analysis.HasUnconditionalFenceBetween(old.node, next.node)) return HandoffStatus::Completed;
  const auto* entry = analysis.LoopEntryAt(old.loop_stack);
  if (!entry && old.branch_path.empty() && next.branch_path.empty() && analysis.ScopedFences().empty())
    return HandoffStatus::Possible;
  if (evidence == HandoffEvidence::Positive && ExceedsScopedFenceLimit(analysis))
    return HandoffStatus::Unknown;
  if (old.loop_stack != next.loop_stack || (carried && old.loop_stack.size() != 1)) {
    return HandoffStatus::Unknown;
  }
  const auto* a = analysis.ExecutionAt(old.node);
  const auto* b = analysis.ExecutionAt(next.node);
  if (!a || !b) return HandoffStatus::Unknown;
  if (carried) {
    const auto count = analysis.Loops().at(old.loop_stack.front()).trip_count;
    if (count && *count < 2) return HandoffStatus::Unknown;
    if (!count && (!entry || evidence == HandoffEvidence::Positive)) return HandoffStatus::Unknown;
  } else if (!ControlPathsCompatible(old.branch_path, next.branch_path, std::nullopt)) {
    return HandoffStatus::Unknown;
  }

  // Dynamic scopes have one abstract visit. Exclude assignments that cannot
  // enter (or repeat) before comparing the guards and intervening fences.
  // A possible repeat never suffices for a positive carried witness above.
  const auto feasible =
      entry ? (carried ? entry->may_repeat : entry->may) : std::numeric_limits<uint16_t>::max();
  const auto* fences = analysis.FencesIn(old.loop_stack);
  const size_t left = a->preceding_fences, right = b->preceding_fences;
  bool possible = false, unknown = false;
  for (size_t i = 0; i < a->visits; ++i) {
    // With more than eight visits the single abstract visit represents
    // any iteration. Only IV-independent guards can establish a proof.
    const size_t first = carried && a->visits > 1 ? i + 1 : i;
    const size_t end = !carried                                    ? i + 1
                       : relation == IterationRelation::LaterVisit ? b->visits
                                                                   : std::min(first + 1, b->visits);
    uint16_t completed = 0, possibly_completed = 0;
    if (fences) {
      if (carried) {
        completed = fences->ranges[left].back()[i];
        possibly_completed = fences->possible_ranges[left].back()[i];
      } else if (left < right) {
        completed = fences->ranges[left][right][i];
        possibly_completed = fences->possible_ranges[left][right][i];
      }
    }
    for (size_t j = first; j < end; ++j) {
      const auto must = feasible & a->must[i] & b->must[j];
      const auto may = feasible & a->may[i] & b->may[j];
      possible |= must != 0;
      unknown |= may != must;
      uint16_t covered = completed, possibly_covered = possibly_completed;
      if (carried && fences) {
        covered |= fences->ranges.front()[right][j];
        possibly_covered |= fences->possible_ranges.front()[right][j];
        // For a still later successor this entire visit intervenes.
        completed |= fences->ranges.front().back()[j];
        possibly_completed |= fences->possible_ranges.front().back()[j];
      }
      if (must & ~covered) {
        if (evidence == HandoffEvidence::Conservative || (must & ~possibly_covered))
          return HandoffStatus::Possible;
        unknown = true;
      }
    }
  }
  if (unknown) return HandoffStatus::Unknown;
  return possible ? HandoffStatus::Completed : HandoffStatus::Impossible;
}

// The execution index handles fences in one loop stack. A fallback
// witness cannot bypass an intervening fence without an indexed proof.
static bool HasPotentialForwardFence(const AccessEndpoint& old, const AccessEndpoint& next,
                                     const AccessAnalysis& analysis, bool exclude_indexed) {
  const auto& fences = analysis.ScopedFences();
  return std::any_of(fences.begin(), fences.end(), [&](const AccessEndpoint& fence) {
    if (fence.global_order <= old.global_order || next.global_order <= fence.global_order) return false;
    if (exclude_indexed && old.loop_stack == next.loop_stack && old.loop_stack == fence.loop_stack)
      return false;
    return ControlPathsCompatible(old.branch_path, fence.branch_path, std::nullopt) &&
           ControlPathsCompatible(fence.branch_path, next.branch_path, std::nullopt);
  });
}

// Join only facts from the same Boolean assignment. For a dynamic scope the
// guard index leaves IVs unresolved, so must guards hold on any entered visit
// and may fences block unless they are false on that assignment.
static VisitStatus FindDynamicForwardVisit(const AccessAnalysis& analysis, const AccessEndpoint& old,
                                           const AccessEndpoint& next) {
  if (ExceedsScopedFenceLimit(analysis)) return VisitStatus::Unknown;
  if (const auto* entry = analysis.LoopEntryAt(old.loop_stack)) {
    if (!entry->may) return VisitStatus::Impossible;
    const auto* a = analysis.ExecutionAt(old.node);
    const auto* b = analysis.ExecutionAt(next.node);
    if (a && b) {
      const auto joint = entry->may & a->may[0] & b->may[0];
      if (!joint) return VisitStatus::Impossible;
      const auto* fences = analysis.FencesIn(old.loop_stack);
      const size_t left = a->preceding_fences, right = b->preceding_fences;
      const auto completed = fences && left < right ? fences->ranges[left][right][0] : 0;
      const auto possibly_completed = fences && left < right ? fences->possible_ranges[left][right][0] : 0;
      if (!(joint & ~completed)) return VisitStatus::Completed;
      if (entry->must & a->must[0] & b->must[0] & ~possibly_completed) return VisitStatus::Witnessed;
    }
  }
  // The supplemental sample is keyed by the complete scope and shared arm.
  // Two independently satisfiable sibling guards do not prove a joint visit.
  if (old.branch_path != next.branch_path ||
      HasPotentialForwardFence(old, next, analysis, /*exclude_indexed=*/false))
    return VisitStatus::Unknown;
  if (old.branch_path.empty()) return VisitStatus::ConditionalOnEntry;
  return analysis.HasStructuralExecution(old) ? VisitStatus::Witnessed : VisitStatus::Unknown;
}

static const char* UnreachableHandoff(const AccessEndpoint& terminal, const AccessEndpoint& initial,
                                      const AccessAnalysis& analysis) {
  // Two endpoints of one operation are governed by its alias contract.
  if (terminal.statement == initial.statement) return "same_statement";
  const auto unreachable = [&](size_t id) { return analysis.Loops().at(id).trip_count == 0; };
  if (std::any_of(terminal.loop_stack.begin(), terminal.loop_stack.end(), unreachable) ||
      std::any_of(initial.loop_stack.begin(), initial.loop_stack.end(), unreachable))
    return "zero_trip";
  return nullptr;
}

static HandoffClassification ClassifyPath(const AccessAnalysis& analysis, const AccessEndpoint& terminal,
                                          const AccessEndpoint& initial, IterationRelation relation) {
  if (const auto* reason = UnreachableHandoff(terminal, initial, analysis))
    return {HandoffStatus::Impossible, reason};
  const auto status = EvaluateHandoff(terminal, initial, relation, analysis, HandoffEvidence::Conservative);
  if (status == HandoffStatus::Completed) return {status, "ordered_completion"};
  if (status == HandoffStatus::Impossible) return {status, "incompatible_predicates"};
  return {status};
}

HandoffClassification ClassifyHandoff(const AccessAnalysis& analysis, const AccessEndpoint& terminal,
                                      const AccessEndpoint& initial, IterationRelation relation) {
  if (terminal.route.resource == initial.route.resource) return {HandoffStatus::Completed, "same_resource"};
  return ClassifyPath(analysis, terminal, initial, relation);
}

static std::optional<VisitStatus> ForwardIssueBlocker(const AccessAnalysis& analysis,
                                                      const AccessEndpoint& terminal,
                                                      const AccessEndpoint& initial) {
  if (terminal.global_order >= initial.global_order) return VisitStatus::Impossible;
  if (analysis.HasUnconditionalFenceBetween(terminal.node, initial.node) ||
      CompletionOrdered(analysis.Order(), terminal, initial))
    return VisitStatus::Completed;
  // An unmodelled sync blocks an issue witness without proving completion.
  if (analysis.HasSyncBetween(terminal.global_order, initial.global_order)) return VisitStatus::Blocked;
  return std::nullopt;
}

VisitStatus FindVisit(const AccessAnalysis& analysis, const Site& terminal, const Site& initial,
                      IterationRelation relation, std::optional<size_t> carrying_loop) {
  const auto* old = analysis.OperationAt(terminal);
  const auto* next = analysis.OperationAt(initial);
  if (!old || !next || analysis.HasEarlyExit() || analysis.ExceedsDirectionalControlDepth())
    return VisitStatus::Unknown;
  const bool carried = relation != IterationRelation::Forward;
  if (carried) {
    if (!carrying_loop || old->loop_stack.empty() || old->loop_stack.back() != *carrying_loop ||
        analysis.Loops().at(*carrying_loop).at_most_once || old->loop_stack != next->loop_stack ||
        terminal.expression <= initial.expression)
      return VisitStatus::Impossible;
  } else {
    if (const auto blocker = ForwardIssueBlocker(analysis, *old, *next)) return *blocker;
    if (HasPotentialForwardFence(*old, *next, analysis, /*exclude_indexed=*/true))
      return VisitStatus::Blocked;
  }
  if (UnreachableHandoff(*old, *next, analysis)) return VisitStatus::Impossible;
  if (!carried && old->loop_stack == next->loop_stack && HasDynamicLoop(*old, analysis))
    return FindDynamicForwardVisit(analysis, *old, *next);
  if (carried && !analysis.Loops().at(*carrying_loop).has_all_pipe_fence) {
    // A fence outside the crossed loop cannot intervene. With a shared
    // enclosing arm the caller must still establish two actual loop visits.
    if (old->branch_path.empty() && next->branch_path.empty()) return VisitStatus::ConditionalOnEntry;
    if (old->loop_stack.size() == 1 && old->branch_path == next->branch_path && !old->branch_path.empty() &&
        old->branch_path.back().loop_depth == 0 && analysis.HasStructuralExecution(*old) &&
        analysis.HasStructuralExecution(*next))
      return VisitStatus::ConditionalOnEntry;
  }
  switch (EvaluateHandoff(*old, *next, relation, analysis, HandoffEvidence::Positive)) {
    case HandoffStatus::Possible:
      return HasDynamicLoop(*old, analysis) || HasDynamicLoop(*next, analysis)
                 ? VisitStatus::ConditionalOnEntry
                 : VisitStatus::Witnessed;
    case HandoffStatus::Completed:
      return VisitStatus::Completed;
    case HandoffStatus::Impossible:
      return VisitStatus::Impossible;
    case HandoffStatus::Unknown:
      if (!carried && !ExceedsScopedFenceLimit(analysis) && old->branch_path == next->branch_path &&
          analysis.HasStructuralExecution(*old) && analysis.HasStructuralExecution(*next) &&
          !HasPotentialForwardFence(*old, *next, analysis, /*exclude_indexed=*/false))
        return VisitStatus::ConditionalOnEntry;
      return VisitStatus::Unknown;
  }
  return VisitStatus::Unknown;
}

namespace {
std::optional<int64_t> EvaluateSample(const ExprPtr& value, const ExecutionChoice& choice,
                                      const AccessAnalysis& analysis, StructuralGuardProbe& probe,
                                      size_t& budget) {
  // An expression gets a fixed bound as well as sharing the function budget.
  const size_t allowance = std::min(budget, probe.expression_limit);
  size_t remaining = allowance;
  const auto evaluated = EvaluateGuardImpl(value, choice, analysis, &remaining, &probe);
  budget -= allowance - remaining;
  return evaluated;
}

// A fence shares sampled indices only along the same lexical loop prefix.
// An unknown guard in a sibling loop must still block the handoff.
bool SampledFenceFree(const AccessAnalysis& analysis, const AccessEndpoint& access,
                      const ExecutionChoice& choice, const LoopBindings& indices, StructuralGuardProbe& probe,
                      size_t& budget, size_t begin, size_t end) {
  for (const auto& fence : analysis.ScopedFences()) {
    if (fence.node <= begin || fence.node >= end) continue;
    const auto [common, unmatched] = std::mismatch(access.loop_stack.begin(), access.loop_stack.end(),
                                                   fence.loop_stack.begin(), fence.loop_stack.end());
    LoopBindings fence_indices(indices.begin(), indices.begin() + (common - access.loop_stack.begin()));
    for (auto loop_id = unmatched; loop_id != fence.loop_stack.end(); ++loop_id) {
      // A different loop can reuse an IV identity. Never interpret its
      // guard with a binding inherited from the sampled endpoint.
      const auto* loop = analysis.Loops().at(*loop_id).statement;
      if (!loop) continue;
      const auto* iv = loop->loop_var_.get();
      fence_indices.erase(std::remove_if(fence_indices.begin(), fence_indices.end(),
                                         [&](const auto& binding) { return binding.first == iv; }),
                          fence_indices.end());
    }
    auto fence_choice = choice;
    fence_choice.enclosing_indices = &fence_indices;
    const bool skipped =
        std::any_of(fence.branch_path.begin(), fence.branch_path.end(), [&](const BranchChoice& branch) {
          const auto guard =
              EvaluateSample(analysis.Guards().at(branch.id), fence_choice, analysis, probe, budget);
          return guard && (*guard != 0) == branch.alternative;
        });
    if (!skipped) return false;
  }
  return true;
}

bool SampledEndpointActive(const AccessEndpoint& access, const ExecutionChoice& choice,
                           const AccessAnalysis& analysis, StructuralGuardProbe& probe, size_t& budget) {
  for (const auto& branch : access.branch_path) {
    const auto guard = EvaluateSample(analysis.Guards().at(branch.id), choice, analysis, probe, budget);
    if (!guard || (*guard != 0) == branch.alternative) return false;
  }
  return true;
}

bool ProbeDynamicVisit(const AccessEndpoint& access, const AccessAnalysis& analysis, size_t depth,
                       const ExecutionChoice& choice, LoopBindings& indices, StructuralGuardProbe& probe,
                       size_t ancestor_visits, size_t& budget, const SampledSuccessor* successor = nullptr,
                       const CountedLoop* incoming_owner = nullptr) {
  if (!budget) return false;
  --budget;
  if (depth == access.loop_stack.size()) {
    if (!SampledEndpointActive(access, choice, analysis, probe, budget)) return false;
    return !incoming_owner || SampledFenceFree(analysis, access, choice, indices, probe, budget,
                                               incoming_owner->node, access.node);
  }
  const auto& loop = analysis.Loops().at(access.loop_stack[depth]);
  const auto start = EvaluateSample(loop.statement->start_, choice, analysis, probe, budget);
  const auto stop = EvaluateSample(loop.statement->stop_, choice, analysis, probe, budget);
  const auto step = EvaluateSample(loop.statement->step_, choice, analysis, probe, budget);
  if (!start || !stop || !step || *step <= 0) return false;
  auto index = *start;
  const bool carries = successor && depth == successor->owner_depth;
  const bool innermost = depth + 1 == access.loop_stack.size();
  const auto visit_limit =
      ancestor_visits == 0 ? 1 : (carries || innermost ? kLoopIterationLimit : ancestor_visits);
  for (size_t i = 0; i < visit_limit && index < *stop && budget; ++i) {
    indices.emplace_back(loop.statement->loop_var_.get(), index);
    bool witnessed = false;
    if (carries) {
      int64_t next;
      // The terminal suffix is exact. Discard these bindings before
      // advancing the owner and evaluating the incoming first suffix.
      const size_t common = indices.size();
      indices.insert(indices.end(), successor->terminal_suffix.begin(), successor->terminal_suffix.end());
      --budget;
      const bool active = SampledEndpointActive(access, choice, analysis, probe, budget);
      const bool adjacent = !__builtin_add_overflow(index, *step, &next) && next < *stop;
      const bool clear =
          active && adjacent &&
          SampledFenceFree(analysis, access, choice, indices, probe, budget, access.node, loop.end_node);
      indices.resize(common);
      if (clear) {
        indices.back().second = next;
        witnessed = ProbeDynamicVisit(successor->initial, analysis, depth + 1, choice, indices, probe, 0,
                                      budget, nullptr, &loop);
      }
    } else {
      witnessed = ProbeDynamicVisit(access, analysis, depth + 1, choice, indices, probe, ancestor_visits,
                                    budget, successor, incoming_owner);
    }
    indices.pop_back();
    if (witnessed) return true;
    if (__builtin_add_overflow(index, *step, &index)) break;
  }
  return false;
}

std::vector<int64_t> SampleTensorValues(const std::vector<int64_t>& nearby,
                                        const std::set<int64_t>& divisors) {
  constexpr size_t kTensorSampleLimit = 64;
  std::vector<int64_t> values = nearby;
  std::set<int64_t> seen(nearby.begin(), nearby.end());
  const auto append = [&](int64_t value) {
    if (values.size() < kTensorSampleLimit && seen.insert(value).second) values.push_back(value);
  };
  // A floor division by a non-power of two may make a narrow guard interval
  // fall entirely between geometric probes. Try the discovered divisor's
  // boundaries for the small quotients and nearby guard literals too.
  const auto sample_quotient = [&](int64_t quotient) {
    if (quotient <= 0) return;
    for (const auto divisor : divisors) {
      int64_t value;
      if (__builtin_mul_overflow(divisor, quotient, &value)) continue;
      append(value);
      if (value < std::numeric_limits<int64_t>::max()) append(value + 1);
    }
  };
  for (int64_t quotient = 1; quotient <= 4; ++quotient) sample_quotient(quotient);
  // Use scale and its successor to cover intervals between the sampled
  // boundaries. This search does not depend on a tensor or tile shape.
  for (int64_t power = 2; power <= (int64_t{1} << 16); power *= 2) {
    append(power);
    append(power + 1);
  }
  for (const auto value : nearby) sample_quotient(value);
  return values;
}

bool HasSampledVisit(const AccessEndpoint& access, const AccessAnalysis& analysis, size_t& budget,
                     const SampledSuccessor* successor, size_t expression_limit) {
  if (analysis.BooleanParameters().size() > kBooleanParameterLimit) return false;
  const int64_t blocks = analysis.StructuralBlockCount();
  std::set<int64_t> constants{0, 1};
  std::set<int64_t> divisors;
  StructuralGuardProbe discovery{std::nullopt, &constants, std::nullopt};
  discovery.expression_limit = expression_limit;
  discovery.sample_dynamic_loops = true;
  discovery.divisors = &divisors;
  const auto discover = [&](const AccessEndpoint& endpoint, size_t first_loop, size_t depth) {
    for (size_t i = first_loop; i < depth; ++i) {
      const auto* loop = analysis.Loops().at(endpoint.loop_stack[i]).statement;
      for (const auto& bound : {loop->start_, loop->stop_, loop->step_}) {
        EvaluateSample(bound, {}, analysis, discovery, budget);
      }
    }
    for (const auto& branch : endpoint.branch_path) {
      EvaluateSample(analysis.Guards().at(branch.id), {}, analysis, discovery, budget);
    }
  };
  const auto sampled_depth = successor ? successor->owner_depth + 1 : access.loop_stack.size();
  discover(access, 0, sampled_depth);
  if (successor) discover(successor->initial, sampled_depth, successor->initial.loop_stack.size());
  // Bound sampling separately from expression work. The initial probes use
  // simple nonnegative magnitudes, then values found in control expressions.
  std::vector<int64_t> samples{1, 0};
  for (const auto value : constants) {
    if (value != 0 && value != 1) samples.push_back(value);
  }
  const auto tensor_samples = SampleTensorValues(samples, divisors);
  const auto candidates = BooleanChoices(analysis.BooleanParameters());
  std::set<int64_t> workers{0, std::max<int64_t>(0, blocks - 1)};
  // A distributed loop may stop before the last worker of a full launch.
  for (size_t depth = 0; depth < sampled_depth; ++depth) {
    const auto stop = DistributedStop(analysis.Loops().at(access.loop_stack[depth]), analysis);
    if (blocks > 0 && stop && *stop > 0) workers.insert(std::min(blocks, *stop) - 1);
  }
  if (blocks > 1) {
    samples.erase(std::remove(samples.begin(), samples.end(), blocks), samples.end());
    samples.insert(samples.begin(), blocks);
  }
  // Try the first visit of every ancestor across all inputs before scanning
  // later ancestor visits. Give each trial its own cap so a deep nest does
  // not monopolize the shared scope budget.
  for (const size_t ancestor_visits : {size_t{1}, kLoopIterationLimit}) {
    if (ancestor_visits > 1 && sampled_depth < 2) break;
    for (const auto worker : workers) {
      const auto launch = blocks > 0 ? std::optional<BlockLaunch>{{worker, blocks}} : std::nullopt;
      for (const auto scalar : samples) {
        for (const auto tensor_value : tensor_samples) {
          bool used_tensor_value = false;
          for (auto choice : candidates) {
            if (!budget) return false;
            LoopBindings indices;
            choice.enclosing_indices = &indices;
            StructuralGuardProbe probe{scalar, nullptr, launch};
            probe.expression_limit = expression_limit;
            probe.sample_dynamic_loops = true;
            probe.uniform_tensor_value = tensor_value;
            const size_t allowance = std::min<size_t>(budget, 4096);
            size_t remaining = allowance;
            const bool witnessed = ProbeDynamicVisit(access, analysis, 0, choice, indices, probe,
                                                     ancestor_visits, remaining, successor);
            budget -= allowance - remaining;
            if (witnessed) return true;
            used_tensor_value |= probe.used_tensor_value;
          }
          // If no Boolean choice consulted a tensor, varying the tensor
          // sample only repeats this trial and can starve later scalars.
          if (!used_tensor_value) break;
        }
      }
    }
  }
  return false;
}
}  // namespace

VisitStatus FindSampledNextVisit(const AccessAnalysis& analysis, const AccessEndpoint& terminal,
                                 const AccessEndpoint& initial, size_t carrying_loop, size_t& budget) {
  const auto& loops = terminal.loop_stack;
  const auto owner = std::find(loops.begin(), loops.end(), carrying_loop);
  if (ExceedsScopedFenceLimit(analysis) || owner == loops.end()) return VisitStatus::Unknown;
  if (analysis.Loops().at(carrying_loop).at_most_once) return VisitStatus::Impossible;
  const std::vector<size_t> prefix(loops.begin(), owner + 1);
  if (!IsLoopPrefix(prefix, initial.loop_stack)) return VisitStatus::Unknown;
  std::set<const Var*> bound;
  for (auto id : initial.loop_stack) {
    const auto* loop = analysis.Loops().at(id).statement;
    if (!loop || loop->kind_ != ForKind::Sequential || !loop->iter_args_.empty() ||
        !bound.insert(loop->loop_var_.get()).second)
      return VisitStatus::Unknown;
  }
  SampledSuccessor successor{initial, prefix.size() - 1, {}};
  ExecutionChoice terminal_choice;
  if (!BindLoopSuffix(analysis, prefix, loops, LoopBoundary::Last, terminal_choice, successor.terminal_suffix,
                      budget))
    return VisitStatus::Unknown;
  bound.clear();
  for (auto id : prefix) bound.insert(analysis.Loops().at(id).statement->loop_var_.get());
  for (const auto& binding : successor.terminal_suffix) {
    if (!bound.insert(binding.first).second) return VisitStatus::Unknown;
  }
  return HasSampledVisit(terminal, analysis, budget, &successor) ? VisitStatus::Witnessed
                                                                 : VisitStatus::Unknown;
}

VisitStatus FindSampledForwardVisit(const AccessAnalysis& analysis, const Site& terminal, const Site& initial,
                                    std::optional<VisitStatus>& sample, size_t& budget) {
  const auto* old = analysis.OperationAt(terminal);
  const auto* next = analysis.OperationAt(initial);
  if (!old || !next || analysis.HasEarlyExit() || analysis.ExceedsDirectionalControlDepth() ||
      !IsLoopPrefix(next->loop_stack, old->loop_stack) || old->branch_path != next->branch_path)
    return VisitStatus::Unknown;
  if (const auto blocker = ForwardIssueBlocker(analysis, *old, *next)) return *blocker;
  // This guard is pair-specific. A cached scope sample cannot bypass a
  // fence between the particular terminal slice and its incoming load.
  if (analysis.HasAllPipeFenceBetween(terminal.expression, initial.expression)) return VisitStatus::Unknown;
  const auto classification = ClassifyPath(analysis, *old, *next, IterationRelation::Forward);
  if (classification.status == HandoffStatus::Completed) return VisitStatus::Completed;
  if (classification.status == HandoffStatus::Impossible) return VisitStatus::Impossible;
  // Only fold a proven nonempty suffix. Guards are shared, so the
  // incoming scope witnesses the same path for every terminal slice.
  bool dynamic = false;
  for (size_t depth = 0; depth < old->loop_stack.size(); ++depth) {
    const auto& loop = analysis.Loops().at(old->loop_stack[depth]);
    if (!loop.statement || loop.statement->kind_ != ForKind::Sequential || loop.trip_count == 0 ||
        (depth >= next->loop_stack.size() && !loop.trip_count))
      return VisitStatus::Unknown;
    dynamic |= !loop.trip_count.has_value();
  }
  if (!dynamic) {
    const auto visit = FindVisit(analysis, terminal, initial, IterationRelation::Forward);
    if (HasVisitEvidence(visit)) return visit;
  }
  if (!sample)
    sample = HasSampledVisit(*next, analysis, budget) ? VisitStatus::Witnessed : VisitStatus::Unknown;
  return *sample;
}

std::vector<DrainOverlapVisit> DrainOverlapVisits(const AccessAnalysis& analysis, const AccessEndpoint& drain,
                                                  const AccessEndpoint& first, const AccessEndpoint& second,
                                                  const AccessEndpoint* refill) {
  if (drain.loop_stack != first.loop_stack || drain.loop_stack != second.loop_stack) return {};
  if (first.global_order >= second.global_order ||
      !HasVisitEvidence(FindVisit(analysis, drain.GetSite(), first.GetSite(), IterationRelation::Forward)) ||
      !HasVisitEvidence(FindVisit(analysis, drain.GetSite(), second.GetSite(), IterationRelation::Forward)))
    return {};
  if (refill && (refill->loop_stack != drain.loop_stack || refill->global_order <= first.global_order ||
                 refill->global_order >= second.global_order ||
                 !HasVisitEvidence(
                     FindVisit(analysis, drain.GetSite(), refill->GetSite(), IterationRelation::Forward)))) {
    return {};
  }
  const auto* old = analysis.ExecutionAt(drain.node);
  const auto* a = analysis.ExecutionAt(first.node);
  const auto* b = analysis.ExecutionAt(second.node);
  const auto* incoming = refill ? analysis.ExecutionAt(refill->node) : nullptr;
  if (!old || !a || !b || (refill && !incoming)) {
    // A straight-line body with no guards or same-scope fences needs no
    // execution mask index. The checked issue sites are the joint witness.
    if (refill && drain.loop_stack.empty() && drain.branch_path.empty() && first.branch_path.empty() &&
        second.branch_path.empty() && refill->branch_path.empty() && !analysis.FencesIn(drain.loop_stack)) {
      return {{1, 1, 1, 1, 1}};
    }
    return {};
  }
  if (old->visits != a->visits || old->visits != b->visits || (incoming && old->visits != incoming->visits)) {
    return {};
  }
  // Separate pair witnesses may use different assignments. The joint case
  // and each independent exposure require an assignment with proven entry.
  // A positive structural sample does not establish a must bit.
  const auto* entry = analysis.LoopEntryAt(drain.loop_stack);
  if (!entry && HasDynamicLoop(drain, analysis)) return {};
  constexpr auto all = std::numeric_limits<uint16_t>::max();
  const auto must_enter = entry ? entry->must : all;
  const auto may_enter = entry ? entry->may : all;
  const auto* fences = analysis.FencesIn(drain.loop_stack);
  const size_t left = old->preceding_fences, right = b->preceding_fences;
  std::vector<DrainOverlapVisit> visits;
  for (size_t i = 0; i < old->visits; ++i) {
    const auto completed = fences && left < right ? fences->possible_ranges[left][right][i] : 0;
    const auto drain_must = static_cast<uint16_t>(old->must[i] & must_enter);
    const auto drain_may = static_cast<uint16_t>(old->may[i] & may_enter);
    const auto both = static_cast<uint16_t>(a->must[i] & b->must[i] & must_enter);
    const auto either = static_cast<uint16_t>((a->may[i] | b->may[i]) & may_enter);
    auto joint = static_cast<uint16_t>(drain_must & both & ~completed);
    if (incoming) joint &= incoming->must[i];
    visits.push_back({joint, drain_must, drain_may, both, either});
  }
  return visits;
}

const char* CoversCompletion(const DirectionalAccess& old, const DirectionalAccess& next,
                             const AccessAnalysis& analysis, const ExecutionChoice& before,
                             const ExecutionChoice& after, bool carried) {
  if (old.pipe && old.pipe == next.pipe) return "proved_same_pipe";
  if (HasCompletingFence(old.endpoint, next.endpoint, analysis, before, after, carried)) {
    return "proved_all_pipe_fence";
  }
  return nullptr;
}

size_t DirectionalVisits(const AccessEndpoint& endpoint, const AccessAnalysis& analysis) {
  if (const auto* execution = analysis.ExecutionAt(endpoint.node)) return execution->visits;
  if (endpoint.loop_stack.size() == 1) {
    const auto count = analysis.Loops().at(endpoint.loop_stack.front()).trip_count;
    if (count && *count <= kLoopIterationLimit) return *count;
  }
  return 1;
}

uint16_t ExecutionBits(const AccessEndpoint& endpoint, size_t visit, uint16_t assignments,
                       const AccessAnalysis& analysis, bool possible) {
  if (const auto* execution = analysis.ExecutionAt(endpoint.node)) {
    return (possible ? execution->may : execution->must)[visit];
  }
  // The index is omitted for unguarded functions. An absent conditional
  // entry supplies no proof of execution or bypass.
  return possible || endpoint.branch_path.empty() ? assignments : 0;
}

namespace {
size_t FencesAfter(const FenceIntervals& fences, size_t node) {
  return std::upper_bound(fences.nodes.begin(), fences.nodes.end(), node) - fences.nodes.begin();
}

size_t FencesBefore(const FenceIntervals& fences, size_t node) {
  return std::lower_bound(fences.nodes.begin(), fences.nodes.end(), node) - fences.nodes.begin();
}

}  // namespace

bool HasUnresolvedFence(const DirectionalAccess& old, const DirectionalAccess& next,
                        const HandoffScenario& scenario, bool carried, const AccessAnalysis& analysis) {
  for (const auto& fence : analysis.ScopedFences()) {
    const bool follows_old = old.endpoint.node < fence.node;
    const bool precedes_next = fence.node < next.endpoint.node;
    if (carried ? !follows_old && !precedes_next : !follows_old || !precedes_next) continue;
    // An intervening barrier in a different loop may also complete the old
    // local access. Nested-loop fencing needs a separate execution model.
    if (fence.loop_stack != old.endpoint.loop_stack) {
      // A fence outside the crossed loop cannot intervene between two visits.
      if (carried && old.endpoint.loop_stack.size() == 1 &&
          (fence.loop_stack.empty() || fence.loop_stack.front() != old.endpoint.loop_stack.front())) {
        continue;
      }
      return true;
    }
    if ((follows_old && !Executes(fence, scenario.before, analysis)) ||
        (precedes_next && !Executes(fence, scenario.after, analysis))) {
      return true;
    }
  }
  return false;
}

namespace {
// A fence in a different iteration domain cannot be mapped to either
// visit's mask. Retain the conservative range exclusion for such fences.
bool HasForeignFence(const AccessEndpoint& old, const AccessEndpoint& next, bool carried,
                     const AccessAnalysis& analysis, const FenceIntervals* scope,
                     ReuseRecognitionWork* work) {
  const auto& fences = analysis.ScopedFences();
  if ((scope ? scope->nodes.size() : 0) == fences.size()) return false;
  for (const auto& fence : fences) {
    if (work) ++work->directional_fence_queries;
    if (fence.loop_stack == old.loop_stack) continue;
    const bool follows = old.node < fence.node;
    const bool precedes = fence.node < next.node;
    if (!carried && follows && precedes) return true;
    if (carried && (follows || precedes) && !fence.loop_stack.empty() &&
        fence.loop_stack.front() == old.loop_stack.front()) {
      return true;
    }
  }
  return false;
}

}  // namespace

VisitMasks OutstandingVisits(const AccessEndpoint& store, const AccessEndpoint& write,
                             const AccessAnalysis& analysis, size_t visits, uint16_t assignments,
                             bool carried, ReuseRecognitionWork* work) {
  VisitMasks result{};
  if (!carried && analysis.HasUnconditionalFenceBetween(store.node, write.node)) return result;
  const auto* scope = analysis.FencesIn(store.loop_stack);
  if (HasForeignFence(store, write, carried, analysis, scope, work)) return result;
  const size_t left = scope ? FencesAfter(*scope, store.node) : 0;
  const size_t right = scope ? FencesBefore(*scope, write.node) : 0;
  for (size_t visit = 0; visit < visits; ++visit) {
    const size_t after = carried && visits > 1 ? visit + 1 : visit;
    if (after == visits) break;
    if (work) ++work->directional_visit_pairs;
    auto active = ExecutionBits(store, visit, assignments, analysis, false) &
                  ExecutionBits(write, after, assignments, analysis, false);
    if (scope) {
      // Positive evidence needs a proved bypass of every in-range fence.
      // The must-only range used by whole-root exclusion would miss unknowns.
      if (work) ++work->directional_fence_queries;
      const auto& may = scope->possible_ranges;
      if (carried) {
        active &= ~(may[left].back()[visit] | may.front()[right][after]);
      } else if (left < right) {
        active &= ~may[left][right][visit];
      }
    }
    result[visit] = static_cast<uint16_t>(active);
  }
  return result;
}

// Both accumulator and Vec stores read asynchronously. Evaluate the actual
// issuing pipes and intervening fences independently of the bytes they touch.
ReadCompletion StoreReadCompletion(const DirectionalAccess& old, const DirectionalAccess& next,
                                   const AccessAnalysis& analysis, bool carried,
                                   const HandoffScenario& scenario) {
  if (const auto* reason = CoversCompletion(old, next, analysis, scenario.before, scenario.after, carried)) {
    return {reason, CompletionState::Complete};
  }
  if (analysis.HasUnmodelledSync()) return {"unmodelled_sync", CompletionState::Unknown};
  if (ExceedsScopedFenceLimit(analysis)) {
    return {"fence_analysis_limit", CompletionState::Unknown};
  }
  if (HasUnresolvedFence(old, next, scenario, carried, analysis)) {
    return {"unknown_fence_guard", CompletionState::Unknown};
  }
  return {"potentially_outstanding", CompletionState::PotentiallyOutstanding};
}

ReadCompletion ForwardStoreReadCompletion(const DirectionalAccess& old, const DirectionalAccess& next,
                                          const AccessAnalysis& analysis, const ExecutionChoice& first) {
  if (CompletionOrdered(analysis.Order(), old.endpoint, next.endpoint)) {
    return {"proved_ordered_completion", CompletionState::Complete};
  }
  if (analysis.HasUnconditionalFenceBetween(old.endpoint.node, next.endpoint.node))
    return {"proved_all_pipe_fence", CompletionState::Complete};
  if (analysis.HasSyncBetween(old.endpoint.global_order, next.endpoint.global_order)) {
    return {"unmodelled_sync", CompletionState::Unknown};
  }
  if (analysis.HasAllPipeFenceBetween(old.endpoint.global_order, next.endpoint.global_order)) {
    if (ExceedsScopedFenceLimit(analysis)) {
      return {"fence_analysis_limit", CompletionState::Unknown};
    }
    if (const auto* reason = CoversCompletion(old, next, analysis, first, first, false)) {
      return {reason, CompletionState::Complete};
    }
    if (HasUnresolvedFence(old, next, {first, first}, false, analysis)) {
      return {"unknown_fence_guard", CompletionState::Unknown};
    }
  }
  return {"potentially_outstanding", CompletionState::PotentiallyOutstanding};
}

bool HasUnfencedCommonVisit(const AccessAnalysis& analysis, const AccessEndpoint& load,
                            const AccessEndpoint& read) {
  if (analysis.HasUnconditionalFenceBetween(load.node, read.node)) return false;
  const auto* incoming = analysis.ExecutionAt(load.node);
  const auto* outgoing = analysis.ExecutionAt(read.node);
  const auto* fences = analysis.FencesIn(load.loop_stack);
  if (!incoming || !outgoing) {
    return !fences && load.branch_path.empty() && read.branch_path.empty();
  }
  if (incoming->visits != outgoing->visits) return false;
  const size_t left = incoming->preceding_fences, right = outgoing->preceding_fences;
  for (size_t visit = 0; visit < incoming->visits; ++visit) {
    const auto completed = fences && left < right ? fences->possible_ranges[left][right][visit] : 0;
    if (incoming->must[visit] & outgoing->must[visit] & ~completed) return true;
  }
  return false;
}
bool PredecessorLoadCompleted(const AccessAnalysis& analysis, const AccessEndpoint& store,
                              size_t earlier_node, bool common_visit, size_t load_node) {
  if (analysis.HasUnconditionalFenceBetween(load_node, earlier_node)) return true;
  if (ExceedsScopedFenceLimit(analysis)) return false;
  const auto& fences = analysis.ScopedFences();
  return std::any_of(fences.begin(), fences.end(), [&](const auto& fence) {
    if (load_node >= fence.node || fence.node >= earlier_node) return false;
    if (!common_visit) return fence.branch_path.empty() && fence.loop_stack.empty();
    return fence.loop_stack.size() <= store.loop_stack.size() &&
           std::equal(fence.loop_stack.begin(), fence.loop_stack.end(), store.loop_stack.begin()) &&
           std::includes(store.branch_path.begin(), store.branch_path.end(), fence.branch_path.begin(),
                         fence.branch_path.end());
  });
}

bool ExceedsScopedFenceLimit(const AccessAnalysis& analysis) {
  return analysis.ScopedFences().size() > kDirectionalAccessLimit;
}

bool HasExactVisitMasks(const AccessAnalysis& analysis, const AccessEndpoint& endpoint) {
  const auto* execution = analysis.ExecutionAt(endpoint.node);
  return execution && execution->must == execution->may;
}

StoreCompletionOnVisit::StoreCompletionOnVisit(const AccessAnalysis& analysis, const DirectionalAccess& store)
    : analysis_(analysis),
      store_(store),
      fences_(analysis.FencesIn(store.endpoint.loop_stack)),
      begin_(fences_ ? FencesAfter(*fences_, store.endpoint.node) : 0) {}

bool StoreCompletionOnVisit::Before(const DirectionalAccess& other, size_t visit, uint16_t assignment,
                                    ReuseRecognitionWork* work) const {
  if (store_.pipe == other.pipe || CompletionOrdered(analysis_.Order(), store_.endpoint, other.endpoint))
    return true;
  if (analysis_.HasUnconditionalFenceBetween(store_.endpoint.node, other.endpoint.node)) return true;
  if (!fences_) return false;
  if (work) ++work->directional_fence_queries;
  const size_t end = FencesBefore(*fences_, other.endpoint.node);
  return begin_ < end && (fences_->ranges[begin_][end][visit] & assignment) != 0;
}

}  // namespace pypto::ir::dsa_adapter::reuse_access
