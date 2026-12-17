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

std::optional<int64_t> EvaluateGuardImpl(const ExprPtr& expression, const ExecutionChoice& choice,
                                         const AccessAnalysis& analysis, size_t& budget,
                                         StructuralGuardProbe* probe) {
  if (!expression || budget == 0) return std::nullopt;
  --budget;
  if (const auto constant = As<ConstInt>(expression)) {
    if (probe) probe->RecordLiteral(constant->value_);
    return constant->value_;
  }
  if (const auto constant = As<ConstBool>(expression)) return constant->value_;
  if (const auto var = AsVarLike(expression)) {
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
    if (probe && probe->sample_dynamic_loops) {
      if (const auto* join = analysis.ScalarJoinOf(var.get())) {
        const auto condition = EvaluateGuardImpl(join->condition, choice, analysis, budget, probe);
        if (!condition) return std::nullopt;
        return EvaluateGuardImpl(*condition ? join->yes : join->no, choice, analysis, budget, probe);
      }
    }
    return EvaluateGuardImpl(analysis.DefinitionOf(var), choice, analysis, budget, probe);
  }
  if (probe) {
    if (const auto cast = As<Cast>(expression)) {
      const auto type = As<ScalarType>(cast->GetType());
      const auto input = As<ScalarType>(cast->operand_->GetType());
      if (type && input &&
          (IsLosslessIntegerCast(input->dtype_, type->dtype_) ||
           (probe->sample_dynamic_loops && input->dtype_ == DataType::BOOL && type->dtype_.IsInt())))
        return EvaluateGuardImpl(cast->operand_, choice, analysis, budget, probe);
    }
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
          const auto axis = EvaluateGuardImpl(index->elements_[i], choice, analysis, budget, probe);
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
    const auto value = EvaluateGuardImpl(logical_not->operand_, choice, analysis, budget, probe);
    if (value) return !*value;
    return std::nullopt;
  }
  const auto binary = std::dynamic_pointer_cast<const BinaryExpr>(expression);
  if (!binary) return std::nullopt;
  const auto lhs = EvaluateGuardImpl(binary->left_, choice, analysis, budget, probe);
  const auto rhs = EvaluateGuardImpl(binary->right_, choice, analysis, budget, probe);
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
    case ObjectKind::Mul: {
      if (!probe && !(As<Add>(expression) && choice.allow_checked_addition) &&
          !(As<Mul>(expression) && choice.allow_checked_multiplication))
        return std::nullopt;
      const auto type = As<ScalarType>(expression->GetType());
      const auto left_type = As<ScalarType>(binary->left_->GetType());
      const auto right_type = As<ScalarType>(binary->right_->GetType());
      if (!type || !left_type || !right_type ||
          (type->dtype_ != DataType::INDEX && type->dtype_ != DataType::INT64) ||
          left_type->dtype_ != type->dtype_ || right_type->dtype_ != type->dtype_) {
        return std::nullopt;
      }
      if (As<Min>(expression)) return std::min(*lhs, *rhs);
      if (As<Max>(expression)) return std::max(*lhs, *rhs);
      if (As<FloorDiv>(expression) || As<FloorMod>(expression)) {
        if (*lhs < 0 || *rhs <= 0 || (As<FloorMod>(expression) && !probe->sample_dynamic_loops)) {
          return std::nullopt;
        }
        return As<FloorDiv>(expression) ? *lhs / *rhs : *lhs % *rhs;
      }
      int64_t result;
      if (As<Sub>(expression)) {
        if (__builtin_sub_overflow(*lhs, *rhs, &result)) return std::nullopt;
        return result;
      }
      const bool overflow = As<Mul>(expression) ? __builtin_mul_overflow(*lhs, *rhs, &result)
                                                : __builtin_add_overflow(*lhs, *rhs, &result);
      if (overflow) return std::nullopt;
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

std::optional<bool> CheckGuards(const AccessEndpoint& access, const ExecutionChoice& choice,
                                const AccessAnalysis& analysis, size_t* nodes,
                                StructuralGuardProbe* probe = nullptr) {
  bool unknown = false;
  for (const auto& branch : access.branch_path) {
    size_t budget = kGuardExpressionLimit;
    const auto value = EvaluateGuardImpl(analysis.Guards().at(branch.id), choice, analysis, budget, probe);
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
  return EvaluateGuardImpl(expression, choice, analysis, budget, nullptr);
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

namespace {

bool HasVisit(const VisitMasks& masks) {
  return std::any_of(masks.begin(), masks.end(), [](auto mask) { return mask != 0; });
}

using GuardIndices = std::vector<std::pair<const Var*, int64_t>>;

std::optional<int64_t> DistributedStop(const CountedLoop& loop, const AccessAnalysis& analysis) {
  if (!loop.statement || loop.statement->kind_ != ForKind::Sequential || loop.trip_count) return {};
  const auto query = [&](const ExprPtr& value) {
    const auto var = AsVarLike(value);
    return As<Call>(var ? analysis.DefinitionOf(var) : value);
  };
  if (!IsOp(query(loop.statement->start_), "tile.get_block_idx") ||
      !IsOp(query(loop.statement->step_), "tile.get_block_num"))
    return {};
  return transform_utils::EvalConstInt(loop.statement->stop_);
}

// A branch is evaluated at its own enclosing loop depth, even when the
// operation lives in a deeper reduction. Keep at most eight concrete visits
// across the ancestors. A missing induction value leaves its uses unresolved.
std::vector<GuardIndices> GuardVisits(const AccessEndpoint& access, const AccessAnalysis& analysis) {
  std::vector<GuardIndices> visits(1);
  const auto depth = access.branch_path.back().loop_depth;
  for (size_t i = 0; i < depth; ++i) {
    const auto& loop = analysis.Loops().at(access.loop_stack[i]);
    auto iterations = EnumerateIterations(&loop, false);
    std::vector<GuardIndices> next;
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
                const std::vector<GuardIndices>& visits, std::vector<ExecutionChoice>& choices,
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

bool HasSampledForwardVisit(const AccessEndpoint& access, const AccessAnalysis& analysis, size_t& budget,
                            const AccessEndpoint* successor = nullptr, size_t expression_limit = 384);

bool HasDynamicLoop(const AccessEndpoint& access, const AccessAnalysis& analysis) {
  return std::any_of(access.loop_stack.begin(), access.loop_stack.end(),
                     [&](size_t id) { return !analysis.Loops().at(id).trip_count; });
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
    const bool witnessed =
        HasSampledForwardVisit(operation, analysis, remaining, nullptr, kGuardExpressionLimit);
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
  auto choices = BooleanChoices(boolean_parameters_);
  const size_t assignments = choices.size();
  ExecutionBudget budget;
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
    if (!budget.Reserve(assignments * visits.size(), access.branch_path.size())) return false;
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
  if (all_pipe_fences_.size() <= kDirectionalAccessLimit) {
    for (const auto& fence : all_pipe_fences_) {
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
  for (auto& choice : choices) choice.induction = nullptr;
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

// A store window and its guard must hold for the same worker, scalar
// stride and address origin. An independent positive sample is insufficient.
// The straight-line body has one enclosing path, so check it once per loop.
bool AccessAnalysis::HasStoreExecution(const Site& site, const Var* unit_stride) const {
  const auto* op = OperationAt(site);
  if (!op) return false;
  if (op->branch_path.empty()) return true;
  if (op->branch_path.back().loop_depth != 0 || boolean_parameters_.size() > kBooleanParameterLimit ||
      ExceedsDirectionalControlDepth())
    return false;
  auto choices = BooleanChoices(boolean_parameters_);
  GuardIndices inputs;
  if (unit_stride) inputs.emplace_back(unit_stride, 1);
  StructuralGuardProbe probe{0, nullptr, std::nullopt};
  if (structural_block_count_ > 0) probe.launch = BlockLaunch{0, structural_block_count_};
  ExecutionBudget budget;
  return ProbeGuard(*op, *this, {inputs}, choices, probe, budget);
}

static HandoffStatus EvaluateHandoff(const AccessEndpoint& old, const AccessEndpoint& next, bool carried,
                                     const AccessAnalysis& analysis, bool require_witness) {
  if (old.branch_path.empty() && next.branch_path.empty()) {
    if (analysis.AllPipeFences().empty()) return HandoffStatus::Possible;
    // The structural backedge is conditional on a next visit. A fence
    // outside the crossed loop cannot intervene, even for a dynamic trip count.
    if (require_witness && carried && !old.loop_stack.empty() && old.loop_stack == next.loop_stack &&
        !analysis.Loops().at(old.loop_stack.back()).has_all_pipe_fence)
      return HandoffStatus::Possible;
  }
  // An enclosing arm is chosen once for the entire loop. A witness
  // for entering that arm suffices given two visits proved by the caller.
  if (require_witness && carried && old.loop_stack.size() == 1 && old.loop_stack == next.loop_stack &&
      !old.branch_path.empty() && old.branch_path == next.branch_path &&
      old.branch_path.back().loop_depth == 0 &&
      !analysis.Loops().at(old.loop_stack.front()).has_all_pipe_fence &&
      analysis.HasStructuralExecution(old) && analysis.HasStructuralExecution(next))
    return HandoffStatus::Possible;
  if (require_witness && analysis.AllPipeFences().size() > kDirectionalAccessLimit)
    return HandoffStatus::Unknown;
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
      const auto must = a->must[i] & b->must[j];
      const auto may = a->may[i] & b->may[j];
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
        if (!require_witness || (must & ~possibly_covered)) return HandoffStatus::Possible;
        unknown = true;
      }
    }
  }
  if (unknown) return HandoffStatus::Unknown;
  return possible ? HandoffStatus::Completed : HandoffStatus::Impossible;
}

// The execution index handles fences in one loop stack. A fallback
// witness cannot bypass an intervening fence without an indexed proof.
static bool HasForwardFence(const AccessEndpoint& old, const AccessEndpoint& next,
                            const AccessAnalysis& analysis, bool exclude_indexed) {
  const auto& fences = analysis.AllPipeFences();
  return std::any_of(fences.begin(), fences.end(), [&](const AccessEndpoint& fence) {
    if (fence.global_order <= old.global_order || next.global_order <= fence.global_order) return false;
    if (exclude_indexed && old.loop_stack == next.loop_stack && old.loop_stack == fence.loop_stack)
      return false;
    return ControlPathsCompatible(old.branch_path, fence.branch_path, std::nullopt) &&
           ControlPathsCompatible(fence.branch_path, next.branch_path, std::nullopt);
  });
}

static const char* PathBlocker(const AccessEndpoint& terminal, const AccessEndpoint& initial,
                               bool loop_carried, const AccessAnalysis& analysis, bool require_witness) {
  // Two endpoints of one operation are governed by its alias contract.
  if (terminal.statement == initial.statement) return "same_statement";
  const auto unreachable = [&](size_t id) { return analysis.Loops().at(id).trip_count == 0; };
  if (std::any_of(terminal.loop_stack.begin(), terminal.loop_stack.end(), unreachable) ||
      std::any_of(initial.loop_stack.begin(), initial.loop_stack.end(), unreachable)) {
    return "zero_trip";
  }
  const auto status = EvaluateHandoff(terminal, initial, loop_carried, analysis, require_witness);
  if (require_witness && status == HandoffStatus::Unknown &&
      (loop_carried || analysis.AllPipeFences().size() > kDirectionalAccessLimit ||
       terminal.branch_path != initial.branch_path || !analysis.HasStructuralExecution(terminal) ||
       !analysis.HasStructuralExecution(initial) ||
       HasForwardFence(terminal, initial, analysis, /*exclude_indexed=*/false)))
    return "unproven_execution";
  if (status == HandoffStatus::Completed) return "ordered_completion";
  if (status == HandoffStatus::Impossible) return "incompatible_predicates";
  return nullptr;
}

const char* ExecutionBlocker(const AccessEndpoint& terminal, const AccessEndpoint& initial, bool loop_carried,
                             const AccessAnalysis& analysis) {
  if (terminal.route.resource == initial.route.resource) return "same_resource";
  return PathBlocker(terminal, initial, loop_carried, analysis, false);
}

bool CanIssueHandoff(const AccessAnalysis& analysis, const Site& terminal, const Site& initial,
                     bool carried) {
  const auto* old = analysis.OperationAt(terminal);
  const auto* next = analysis.OperationAt(initial);
  if (!old || !next || analysis.HasEarlyExit() || analysis.ExceedsDirectionalControlDepth()) return false;
  if (carried) {
    if (old->loop_stack.empty() || old->loop_stack != next->loop_stack ||
        terminal.expression <= initial.expression)
      return false;
  } else if (terminal.expression >= initial.expression ||
             analysis.HasSyncBetween(terminal.expression, initial.expression) ||
             CompletionOrdered(analysis.Order(), *old, *next) ||
             HasForwardFence(*old, *next, analysis, /*exclude_indexed=*/true)) {
    return false;
  }
  return !PathBlocker(*old, *next, carried, analysis, true);
}

namespace {
std::optional<int64_t> EvaluateSample(const ExprPtr& value, const ExecutionChoice& choice,
                                      const AccessAnalysis& analysis, StructuralGuardProbe& probe,
                                      size_t& budget) {
  // An expression gets a fixed bound as well as sharing the function budget.
  const size_t allowance = std::min(budget, probe.expression_limit);
  size_t remaining = allowance;
  const auto evaluated = EvaluateGuardImpl(value, choice, analysis, remaining, &probe);
  budget -= allowance - remaining;
  return evaluated;
}

// Only rule out a fence when its guard is false on the actual sampled
// visit. Unknown guards (including unbound nested loop indices) block.
bool SampledFenceFree(const AccessAnalysis& analysis, const ExecutionChoice& choice,
                      StructuralGuardProbe& probe, size_t& budget, size_t begin, size_t end) {
  for (const auto& fence : analysis.AllPipeFences()) {
    if (fence.node <= begin || fence.node >= end) continue;
    const bool skipped =
        std::any_of(fence.branch_path.begin(), fence.branch_path.end(), [&](const BranchChoice& branch) {
          const auto guard = EvaluateSample(analysis.Guards().at(branch.id), choice, analysis, probe, budget);
          return guard && (*guard != 0) == branch.alternative;
        });
    if (!skipped) return false;
  }
  return true;
}

bool ProbeDynamicVisit(const AccessEndpoint& access, const AccessAnalysis& analysis, size_t depth,
                       const ExecutionChoice& choice, GuardIndices& indices, StructuralGuardProbe& probe,
                       size_t ancestor_visits, size_t& budget, const AccessEndpoint* successor = nullptr) {
  if (!budget) return false;
  --budget;
  if (depth == access.loop_stack.size()) {
    for (const auto& branch : access.branch_path) {
      const auto guard = EvaluateSample(analysis.Guards().at(branch.id), choice, analysis, probe, budget);
      if (!guard || (*guard != 0) == branch.alternative) return false;
    }
    return true;
  }
  const auto* loop = analysis.Loops().at(access.loop_stack[depth]).statement;
  const auto start = EvaluateSample(loop->start_, choice, analysis, probe, budget);
  const auto stop = EvaluateSample(loop->stop_, choice, analysis, probe, budget);
  const auto step = EvaluateSample(loop->step_, choice, analysis, probe, budget);
  if (!start || !stop || !step || *step <= 0) return false;
  auto index = *start;
  const auto visit_limit =
      ancestor_visits == 0 ? 1
                           : (depth + 1 == access.loop_stack.size() ? kLoopIterationLimit : ancestor_visits);
  for (size_t i = 0; i < visit_limit && index < *stop && budget; ++i) {
    indices.emplace_back(loop->loop_var_.get(), index);
    bool witnessed = ProbeDynamicVisit(access, analysis, depth + 1, choice, indices, probe, ancestor_visits,
                                       budget, successor);
    if (witnessed && successor && depth + 1 == access.loop_stack.size()) {
      // Re-evaluate the guards and nested loop bounds at i+step. Retain all
      // outer indices, the worker and the sampled parameter assignment.
      int64_t next;
      witnessed = !__builtin_add_overflow(index, *step, &next) && next < *stop;
      const auto& owner = analysis.Loops().at(access.loop_stack.back());
      if (witnessed) {
        witnessed = SampledFenceFree(analysis, choice, probe, budget, access.node, owner.end_node);
      }
      if (witnessed) {
        indices.back().second = next;
        witnessed = SampledFenceFree(analysis, choice, probe, budget, owner.node, successor->node) &&
                    ProbeDynamicVisit(*successor, analysis, depth + 1, choice, indices, probe, 0, budget);
      }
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

bool HasSampledForwardVisit(const AccessEndpoint& access, const AccessAnalysis& analysis, size_t& budget,
                            const AccessEndpoint* successor, size_t expression_limit) {
  if (analysis.BooleanParameters().size() > kBooleanParameterLimit) return false;
  const int64_t blocks = analysis.StructuralBlockCount();
  std::set<int64_t> constants{0, 1};
  std::set<int64_t> divisors;
  StructuralGuardProbe discovery{std::nullopt, &constants, std::nullopt};
  discovery.expression_limit = expression_limit;
  discovery.sample_dynamic_loops = true;
  discovery.divisors = &divisors;
  const auto discover = [&](const AccessEndpoint& endpoint, size_t first_loop) {
    for (size_t i = first_loop; i < endpoint.loop_stack.size(); ++i) {
      const auto* loop = analysis.Loops().at(endpoint.loop_stack[i]).statement;
      for (const auto& bound : {loop->start_, loop->stop_, loop->step_}) {
        EvaluateSample(bound, {}, analysis, discovery, budget);
      }
    }
    for (const auto& branch : endpoint.branch_path) {
      EvaluateSample(analysis.Guards().at(branch.id), {}, analysis, discovery, budget);
    }
  };
  discover(access, 0);
  if (successor) discover(*successor, access.loop_stack.size());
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
  for (const auto id : access.loop_stack) {
    const auto stop = DistributedStop(analysis.Loops().at(id), analysis);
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
    if (ancestor_visits > 1 && access.loop_stack.size() < 2) break;
    for (const auto worker : workers) {
      const auto launch = blocks > 0 ? std::optional<BlockLaunch>{{worker, blocks}} : std::nullopt;
      for (const auto scalar : samples) {
        for (const auto tensor_value : tensor_samples) {
          bool used_tensor_value = false;
          for (auto choice : candidates) {
            if (!budget) return false;
            GuardIndices indices;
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

bool HasSampledNextVisit(const AccessAnalysis& analysis, const AccessEndpoint& terminal,
                         const AccessEndpoint& initial, size_t& budget) {
  const auto& loops = terminal.loop_stack;
  if (analysis.AllPipeFences().size() > kDirectionalAccessLimit || loops.empty() ||
      loops.size() > initial.loop_stack.size() ||
      !std::equal(loops.begin(), loops.end(), initial.loop_stack.begin()))
    return false;
  for (auto id : initial.loop_stack) {
    const auto* loop = analysis.Loops().at(id).statement;
    if (!loop || loop->kind_ != ForKind::Sequential || !loop->iter_args_.empty()) return false;
  }
  return HasSampledForwardVisit(terminal, analysis, budget, &initial);
}

bool CanIssueWithSampledForwardPath(const AccessAnalysis& analysis, const Site& terminal, const Site& initial,
                                    std::optional<bool>& visit_witness, size_t& sample_budget) {
  const auto* old = analysis.OperationAt(terminal);
  const auto* next = analysis.OperationAt(initial);
  if (!old || !next || analysis.HasEarlyExit() || analysis.ExceedsDirectionalControlDepth() ||
      terminal.expression >= initial.expression || old->loop_stack.size() < next->loop_stack.size() ||
      !std::equal(next->loop_stack.begin(), next->loop_stack.end(), old->loop_stack.begin()) ||
      old->branch_path != next->branch_path ||
      analysis.HasSyncBetween(terminal.expression, initial.expression) ||
      analysis.HasAllPipeFenceBetween(terminal.expression, initial.expression) ||
      CompletionOrdered(analysis.Order(), *old, *next) || PathBlocker(*old, *next, false, analysis, false)) {
    return false;
  }
  // Only fold a proven nonempty suffix. Guards are shared, so the
  // incoming scope witnesses the same path for every terminal slice.
  bool dynamic = false;
  for (size_t depth = 0; depth < old->loop_stack.size(); ++depth) {
    const auto& loop = analysis.Loops().at(old->loop_stack[depth]);
    if (!loop.statement || loop.statement->kind_ != ForKind::Sequential || loop.trip_count == 0 ||
        (depth >= next->loop_stack.size() && !loop.trip_count))
      return false;
    dynamic |= !loop.trip_count.has_value();
  }
  if (!dynamic && CanIssueHandoff(analysis, terminal, initial)) return true;
  if (!visit_witness) visit_witness = HasSampledForwardVisit(*next, analysis, sample_budget);
  return *visit_witness;
}

std::vector<DrainOverlapVisit> DrainOverlapVisits(const AccessAnalysis& analysis, const AccessEndpoint& drain,
                                                  const AccessEndpoint& first, const AccessEndpoint& second,
                                                  const AccessEndpoint* refill) {
  if (drain.loop_stack != first.loop_stack || drain.loop_stack != second.loop_stack) return {};
  if (first.global_order >= second.global_order ||
      !CanIssueHandoff(analysis, drain.GetSite(), first.GetSite()) ||
      !CanIssueHandoff(analysis, drain.GetSite(), second.GetSite()))
    return {};
  if (refill && (refill->loop_stack != drain.loop_stack || refill->global_order <= first.global_order ||
                 refill->global_order >= second.global_order ||
                 !CanIssueHandoff(analysis, drain.GetSite(), refill->GetSite()))) {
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
  // Separate pair witnesses may use different assignments. Check that
  // a single assignment can reach both consumers before any completion.
  const auto* fences = analysis.FencesIn(drain.loop_stack);
  const size_t left = old->preceding_fences, right = b->preceding_fences;
  std::vector<DrainOverlapVisit> visits;
  for (size_t i = 0; i < old->visits; ++i) {
    const auto completed = fences && left < right ? fences->possible_ranges[left][right][i] : 0;
    const auto both = static_cast<uint16_t>(a->must[i] & b->must[i]);
    auto joint = static_cast<uint16_t>(old->must[i] & both & ~completed);
    if (incoming) joint &= incoming->must[i];
    visits.push_back({joint, old->must[i], old->may[i], both, static_cast<uint16_t>(a->may[i] | b->may[i])});
  }
  return visits;
}

}  // namespace pypto::ir::dsa_adapter::reuse_access
