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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "caller_gm_disjointness.h"
#include "pypto/backend/common/backend.h"
#include "pypto/core/logging.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "pypto/ir/type.h"
#include "reuse_access_analysis.h"
#include "reuse_access_contracts.h"
#include "reuse_access_facts.h"
#include "reuse_control_flow.h"
#include "reuse_directional.h"
#include "reuse_execution_order.h"
#include "reuse_execution_paths.h"
#include "reuse_frontier.h"
#include "reuse_handoff.h"
#include "reuse_index_dependency.h"
#include "reuse_issue_dependency.h"
#include "reuse_recognition.h"
#include "reuse_witness.h"

namespace pypto::ir::dsa_adapter {

namespace reuse_access {
namespace {
struct PairRecorder {
  PairRecorder(size_t first, size_t second, ReusePairExplanation& explanation, const FunctionPtr& callee,
               const ProgramPtr& program)
      : first(first),
        second(second),
        explanation(explanation),
        inventory(explanation.accesses),
        callee(callee),
        caller_storage(program) {
    inventory.pair.emplace(first, second);
  }

  size_t first;
  size_t second;
  ReusePairExplanation& explanation;
  AccessRecorder inventory;
  const FunctionPtr& callee;
  CallerGmDisjointness caller_storage;
};

using AccumulatorGenerations = std::pair<AccumulatorMode, AccumulatorMode>;

// A skipped or unresolved operation cannot prove its generation's mode.
// Both joins use bounded choices; disagreement across Boolean assignments is
// unknown, while different concrete iterations may prove mixed later modes.
AccumulatorGenerations ClassifyAccumulatorGenerations(const RecordedOperation& operation,
                                                      AccumulatorMode mode, const AccessAnalysis& analysis) {
  constexpr AccumulatorGenerations unknown{AccumulatorMode::Unknown, AccumulatorMode::Unknown};
  const auto& loop_stack = operation.endpoint.loop_stack;
  if (loop_stack.empty() || loop_stack.size() > 2 || analysis.HasEarlyExit()) {
    return unknown;
  }
  std::vector<const CountedLoop*> loops;
  uint64_t total = 1;
  for (const auto id : loop_stack) {
    const auto& loop = analysis.Loops().at(id);
    if (!loop.statement || loop.statement->kind_ != ForKind::Sequential || !loop.trip_count) {
      return unknown;
    }
    if (*loop.trip_count == 0) {
      return {AccumulatorMode::None, AccumulatorMode::None};
    }
    if (*loop.trip_count > kLoopIterationLimit / total) {
      return unknown;
    }
    total *= *loop.trip_count;
    loops.push_back(&loop);
  }
  const auto& parameters = analysis.BooleanParameters();
  if (parameters.size() > kBooleanParameterLimit) {
    return unknown;
  }
  const auto outer = EnumerateIterations(loops[0], false);
  const auto inner = loops.size() == 2 ? EnumerateIterations(loops[1], false)
                                       : std::vector<IterationPair>{{std::nullopt, std::nullopt}};
  if (loops[0]->trip_count != outer.size() || (loops.size() == 2 && loops[1]->trip_count != inner.size())) {
    return unknown;
  }
  std::vector<ExecutionChoice> choices;
  for (const auto& outer_iteration : outer) {
    if (!outer_iteration.second) {
      return unknown;
    }
    for (const auto& inner_iteration : inner) {
      if (loops.size() == 2 && !inner_iteration.second) {
        return unknown;
      }
      ExecutionChoice choice{{}, loops[0]->statement->loop_var_.get(), outer_iteration.second};
      if (loops.size() == 2) {
        choice.second_induction = loops[1]->statement->loop_var_.get();
        choice.second_index = inner_iteration.second;
      }
      choice.diagnostic_arithmetic = true;
      choices.push_back(std::move(choice));
    }
  }
  std::optional<AccumulatorMode> first;
  std::optional<AccumulatorMode> later;
  for (size_t tuple_index = 0; tuple_index < choices.size(); ++tuple_index) {
    std::optional<AccumulatorMode> iteration_mode;
    for (size_t assignment = 0; assignment < (size_t{1} << parameters.size()); ++assignment) {
      auto choice = choices[tuple_index];
      for (size_t j = 0; j < parameters.size(); ++j) {
        choice.booleans.emplace_back(parameters[j], (assignment & (size_t{1} << j)) != 0);
      }
      auto observed = AccumulatorMode::Unknown;
      if (Executes(operation.endpoint, choice, analysis) == true) {
        observed = mode;
        if (observed == AccumulatorMode::Conditional) {
          size_t budget = kGuardExpressionLimit;
          const auto init = EvaluateGuard(operation.call->args_[3], choice, analysis, budget);
          observed = !init   ? AccumulatorMode::Unknown
                     : *init ? AccumulatorMode::Initialize
                             : AccumulatorMode::Accumulate;
        }
      }
      if (!iteration_mode) {
        iteration_mode = observed;
      } else if (*iteration_mode != observed) {
        iteration_mode = AccumulatorMode::Unknown;
      }
    }
    auto& generation = tuple_index == 0 ? first : later;
    const auto observed = iteration_mode.value_or(AccumulatorMode::Unknown);
    if (!generation) {
      generation = observed;
    } else if (*generation == AccumulatorMode::Unknown || observed == AccumulatorMode::Unknown) {
      generation = AccumulatorMode::Unknown;
    } else if (*generation != observed) {
      generation = AccumulatorMode::Mixed;
    }
  }
  return {first.value_or(AccumulatorMode::Unknown),
          later.value_or(total == 1 ? AccumulatorMode::None : AccumulatorMode::Unknown)};
}

void RecordAccumulatorGenerations(AccessRecorder& recorder, const AccessAnalysis& analysis) {
  // Pair filtering can omit intervening operands. Key by static call and
  // expression site rather than relying on diagnostic-record adjacency.
  using Key = std::tuple<const Call*, size_t, size_t>;
  std::map<Key, AccumulatorGenerations> cache;
  for (size_t i = 0; i < recorder.operations.size(); ++i) {
    auto& access = recorder.accesses[i];
    auto& operation = recorder.operations[i];
    if (!operation.accumulator_mode || operation.endpoint.loop_stack.empty()) continue;
    const Key key{operation.call.get(), operation.endpoint.node, operation.endpoint.global_order};
    auto found = cache.find(key);
    if (found == cache.end()) {
      found =
          cache.emplace(key, ClassifyAccumulatorGenerations(operation, *operation.accumulator_mode, analysis))
              .first;
    }
    operation.first_generation = found->second.first;
    access.accumulator_first_generation = AccumulatorModeName(operation.first_generation);
    access.accumulator_later_generations = AccumulatorModeName(found->second.second);
  }
}

ReuseHandoffWitness DescribeWitness(const PairRecorder& recorder, const OrderIndex& order,
                                    const AccessEndpoint& old, const AccessEndpoint& next, bool loop_carried,
                                    const char* blocker, std::optional<size_t> crossed_loop) {
  const auto& first = recorder.explanation.accesses[old.record];
  const auto& second = recorder.explanation.accesses[next.record];
  ReuseHandoffWitness witness{old.record,
                              next.record,
                              crossed_loop,
                              blocker ? blocker : "candidate",
                              "not_evaluated",
                              "not_evaluated",
                              "not_evaluated",
                              "not_evaluated",
                              {},
                              "not_evaluated"};
  if (blocker) return witness;

  // Compare spans at equal bases only. The planner still owns the relative
  // placement, and a diagnostic must not claim the allocations actually alias.
  witness.local_intersection =
      first.footprint == "exact" && second.footprint == "exact" ? "proved_at_equal_bases" : "unknown";
  if (loop_carried) {
    witness.indexed_order = "loop_backedge_not_in_index";
    witness.value_dependency = "unknown_value_dependency";
  } else {
    witness.indexed_order = order.HappensBefore(old.node, next.node) ? "ordered_in_index" : "not_in_index";
    witness.value_dependency = DescribeStoreReload(recorder.inventory.operations[old.record],
                                                   recorder.inventory.operations[next.record]);
  }
  witness.completion =
      !loop_carried && !CoversControlPath(next, old) ? "unknown_bypass_path" : "unknown_async_release";
  return witness;
}

enum class GmDependency { NotExamined, NoLoads, Disjoint, Unknown };

struct MadIssueEvidence {
  bool reaches_store_result = false;
  const char* blocker = nullptr;
  GmDependency gm = GmDependency::NotExamined;
  std::vector<std::pair<size_t, size_t>> disjoint_parameters;
  std::optional<size_t> blocking_node;
  std::optional<size_t> blocking_interval;
};

MadIssueEvidence AnalyzeMadIssue(const RecordedOperation& store, const RecordedOperation& first,
                                 const AccessAnalysis& analysis, const FunctionPtr& callee,
                                 CallerGmDisjointness& caller_storage) {
  const auto& mad = first.endpoint;
  struct IssueContext {
    const AccessAnalysis& analysis;
    const Var* store_result;
    size_t store_node;
    size_t mad_node;
    const AccessEndpoint& mad;
    mutable std::optional<size_t> blocking_node;
    mutable std::optional<size_t> blocking_interval;
    mutable const char* stability_blocker = "unknown_issue_budget";
    ExprPtr Definition(const VarPtr& var) const { return analysis.DefinitionOf(var); }
    std::optional<size_t> DefinitionNode(const Var* var) const { return analysis.DefinitionNode(var); }
    bool IsParameter(const Var* var) const { return analysis.IsParameter(var); }
    bool IsLoopInduction(const Var* var) const {
      return std::any_of(mad.loop_stack.begin(), mad.loop_stack.end(), [&](size_t id) {
        const auto found = analysis.Loops().find(id);
        return found != analysis.Loops().end() && found->second.statement &&
               found->second.statement->loop_var_.get() == var;
      });
    }
    bool IsConditionalDefinition(const Var* var) const { return analysis.IsConditionalDefinition(var, mad); }
    bool PreStoreLoadFinished(size_t load_node) const {
      const auto& fences = analysis.AllPipeFences();
      if (fences.size() > kDirectionalAccessLimit) return false;
      return std::any_of(fences.begin(), fences.end(), [&](const auto& fence) {
        return load_node < fence.node && fence.node < store_node && fence.branch_path.empty() &&
               fence.loop_stack.empty();
      });
    }
    std::optional<bool> Stable(const VarPtr& var, size_t& budget) const {
      if (analysis.DiagnosticWritesOverflow()) {
        stability_blocker = "unknown_write_index_limit";
        return std::nullopt;
      }
      const auto interval = analysis.IntervalOf(var);
      if (!interval) {
        stability_blocker = "unknown_untracked_local_storage";
        return false;
      }
      const auto definition = analysis.DefinitionNode(var.get());
      const auto written =
          analysis.MayWriteBetween(*interval, definition, mad_node, budget, blocking_node, blocking_interval);
      stability_blocker = written ? "unknown_intervening_write" : "unknown_issue_budget";
      return written ? std::optional{!*written} : std::nullopt;
    }
    const char* StabilityBlocker() const { return stability_blocker; }
  } context{analysis, store.result.get(), store.endpoint.node, mad.node,
            mad,      std::nullopt,       std::nullopt,        "unknown_issue_budget"};
  IssueDependency issue;
  if (analysis.DiagnosticWritesOverflow()) issue.Block("unknown_write_index_limit");
  const auto& call = first.call;
  const size_t first_input = IsOp(call, "tile.matmul_acc") ? 1 : 0;
  if (!call || call->args_.size() < first_input + 2) {
    issue.Block("unknown_mad_operands");
  } else {
    // The old accumulator argument is intentionally excluded only after the
    // first-generation initializer has been proved above.
    for (size_t i = first_input; i < call->args_.size(); ++i) {
      if (issue.budget == 0) {
        issue.Block("unknown_issue_budget");
        break;
      }
      issue.Visit(call->args_[i], context);
    }
  }
  for (const auto id : mad.loop_stack) {
    const auto found = analysis.Loops().find(id);
    if (found == analysis.Loops().end() || !found->second.statement) {
      issue.Block("unknown_loop_control");
      continue;
    }
    const auto* loop = found->second.statement;
    if (issue.budget == 0) {
      issue.Block("unknown_issue_budget");
      break;
    }
    issue.Visit(loop->start_, context);
    issue.Visit(loop->stop_, context);
    issue.Visit(loop->step_, context);
  }
  for (const auto& branch : mad.branch_path) {
    issue.Visit(analysis.Guards().at(branch.id), context);
  }
  MadIssueEvidence result{issue.reaches_store_result, issue.blocker,
                          GmDependency::NotExamined,  {},
                          context.blocking_node,      context.blocking_interval};
  if (issue.blocker) return result;
  if (issue.gm_load_bases.empty()) {
    result.gm = GmDependency::NoLoads;
  } else {
    if (store.call->args_.size() > 2) {
      result.disjoint_parameters =
          caller_storage.Prove(callee, AsVarLike(store.call->args_[2]).get(), issue.gm_load_bases);
    }
    result.gm = result.disjoint_parameters.size() == issue.gm_load_bases.size() ? GmDependency::Disjoint
                                                                                : GmDependency::Unknown;
  }
  return result;
}

std::optional<ByteSpan> ExactContiguousSpan(const std::optional<ReusePhysicalFootprint>& range) {
  if (!range || !range->must || !range->may) return std::nullopt;
  const auto& a = *range->must;
  const auto& b = *range->may;
  if (a.rows != 1 || b.rows != 1 || a.offset != b.offset || a.width != b.width || a.width == 0 ||
      a.width > std::numeric_limits<uint64_t>::max() - a.offset) {
    return std::nullopt;
  }
  return ByteSpan{a.offset, a.offset + a.width};
}

// Both endpoints execute in forward order on the first visit. The dependency
// index separately records whether it already orders those two instructions.
struct AccumulatorHandoff {
  size_t old_access;
  size_t new_access;
  bool ordered_in_index;
  AccumulatorMode first_generation;
  ByteSpan old_read;
  ByteSpan new_write;
  uint64_t new_allocation_size;
  ReadCompletion completion;
  MadIssueEvidence issue;

  [[nodiscard]] std::optional<dsa::PairedReuseWindow> Window() const {
    if (first_generation != AccumulatorMode::Initialize ||
        completion.state != CompletionState::PotentiallyOutstanding || issue.blocker ||
        issue.reaches_store_result ||
        (issue.gm != GmDependency::Disjoint && issue.gm != GmDependency::NoLoads) || new_write.begin != 0 ||
        new_write.end != new_allocation_size) {
      return std::nullopt;
    }
    return dsa::PairedReuseWindow{{old_read.begin, old_read.end}, {new_write.begin, new_write.end}};
  }
};

std::optional<AccumulatorHandoff> AnalyzeAccumulatorHandoff(
    size_t prior, size_t following, const AllocationPlan& plan, const AccessAnalysis& analysis,
    const AccessRecorder& inventory, const FunctionPtr& callee, CallerGmDisjointness& caller_storage) {
  if (plan.intervals[prior].memory_space != MemorySpace::Acc ||
      plan.intervals[following].memory_space != MemorySpace::Acc || analysis.HasEarlyExit() ||
      analysis.ExceedsDirectionalControlDepth() || IsExternalRoot(plan, prior, analysis) ||
      IsExternalRoot(plan, following, analysis)) {
    return std::nullopt;
  }

  const auto& accesses = inventory.accesses;
  const auto& operations = inventory.operations;
  std::optional<size_t> terminal;
  std::optional<size_t> initial;
  for (size_t i = 0; i < accesses.size(); ++i) {
    const auto& access = accesses[i];
    if (operations[i].metadata) continue;
    if (access.interval == prior) {
      terminal = i;
    } else if (access.interval == following && !initial) {
      initial = i;
    }
  }
  if (!terminal || !initial) return std::nullopt;
  const auto& store = operations[*terminal];
  const auto& first = operations[*initial];
  // Find the write phase by stable occurrence coordinates. Pair-filtered
  // records can omit any number of other operands between the two phases.
  size_t write = *initial;
  if (first.endpoint.access_kind == AccessKind::Read && first.accumulator_mode) {
    const Site site = first.endpoint.GetSite();
    const auto found = std::find_if(operations.begin(), operations.end(), [&](const auto& operation) {
      const Site candidate = operation.endpoint.GetSite();
      return operation.call == first.call && candidate.statement == site.statement &&
             candidate.expression == site.expression && candidate.position == site.position &&
             candidate.operand == site.operand && candidate.phase == AccessKind::Write;
    });
    if (found == operations.end()) return std::nullopt;
    write = static_cast<size_t>(found - operations.begin());
  }
  if (write >= accesses.size() || accesses[write].interval != following ||
      operations[write].call != first.call || operations[write].endpoint.node != first.endpoint.node ||
      !first.endpoint.branch_path.empty() || !store.endpoint.branch_path.empty() ||
      !store.endpoint.loop_stack.empty() || store.endpoint.node >= first.endpoint.node ||
      (store.endpoint.statement->GetKind() != ObjectKind::AssignStmt &&
       store.endpoint.statement->GetKind() != ObjectKind::EvalStmt) ||
      (first.endpoint.statement->GetKind() != ObjectKind::AssignStmt &&
       first.endpoint.statement->GetKind() != ObjectKind::EvalStmt)) {
    return std::nullopt;
  }
  const auto old_range = ExactContiguousSpan(accesses[*terminal].physical_footprint);
  const auto new_range = ExactContiguousSpan(accesses[write].physical_footprint);
  const auto mode = operations[write].first_generation;
  if ((mode != AccumulatorMode::Initialize && mode != AccumulatorMode::Accumulate) ||
      !operations[write].supported || operations[write].endpoint.access_kind != AccessKind::Write ||
      store.endpoint.access_kind != AccessKind::Read || store.endpoint.operand_index != 0 ||
      !IsOp(store.call, "tile.store") || !old_range || !new_range) {
    return std::nullopt;
  }
  const DirectionalAccess old{store.endpoint, PipeType::FIX, std::nullopt};
  const DirectionalAccess next{operations[write].endpoint, PipeType::M, std::nullopt};
  MadIssueEvidence issue;
  if (mode == AccumulatorMode::Initialize) {
    issue = AnalyzeMadIssue(store, operations[write], analysis, callee, caller_storage);
  }
  return AccumulatorHandoff{*terminal,
                            write,
                            analysis.Order().HappensBefore(old.endpoint.node, next.endpoint.node),
                            mode,
                            *old_range,
                            *new_range,
                            plan.intervals[following].size,
                            StoreReadCompletion(old, next, analysis, false),
                            std::move(issue)};
}

ReuseHandoffWitness DescribeAccumulatorHandoff(const AccumulatorHandoff& handoff) {
  const auto& issue = handoff.issue;
  ReuseHandoffWitness witness{};
  witness.old_access = handoff.old_access;
  witness.new_access = handoff.new_access;
  witness.reason = "boxed_accumulator_handoff";
  witness.last_access = "terminal_fix_read";
  const bool fresh = handoff.first_generation == AccumulatorMode::Initialize;
  witness.first_definition = fresh ? "initializing_mad_on_first_iteration" : "accumulates_live_value";
  witness.execution_path = "proved_forward";
  witness.indexed_order = handoff.ordered_in_index ? "ordered_in_index" : "not_in_index";
  witness.local_intersection =
      handoff.old_read.Overlaps(handoff.new_write) ? "proved_at_equal_bases" : "disjoint_at_equal_bases";
  witness.explicit_store_rule = "not_evaluated";
  witness.old_byte_offset = handoff.old_read.begin;
  witness.old_byte_size = handoff.old_read.end - handoff.old_read.begin;
  witness.new_byte_offset = handoff.new_write.begin;
  witness.new_byte_size = handoff.new_write.end - handoff.new_write.begin;
  witness.completion = handoff.completion.reason;
  witness.issue_blocking_node = issue.blocking_node;
  witness.issue_blocking_interval = issue.blocking_interval;
  witness.value_dependency = !fresh                       ? "requires_live_accumulator"
                             : issue.reaches_store_result ? "proved_store_result_ssa_path"
                             : issue.blocker              ? issue.blocker
                                                          : "proved_no_store_result_ssa_path";
  switch (issue.gm) {
    case GmDependency::NoLoads:
      witness.gm_alias = "not_applicable";
      break;
    case GmDependency::Disjoint:
      witness.gm_alias = "proved_caller_disjoint";
      break;
    case GmDependency::Unknown:
      witness.gm_alias = "unknown_gm_alias";
      break;
    case GmDependency::NotExamined:
      witness.gm_alias = "unknown_not_examined";
      break;
  }
  witness.gm_disjoint_parameters = issue.disjoint_parameters;
  if (auto window = handoff.Window()) witness.shadow_windows.push_back(*window);
  return witness;
}

// Enrich a bounded copy for the requested pair only. A diagnostic proof about
// a sliced gather must never alter the frontiers used to price allocation.
std::vector<DirectionalAccess> DirectionalAccessesForExplanation(size_t interval, const AllocationPlan& plan,
                                                                 const AccessAnalysis& analysis,
                                                                 const PairRecorder& recorder) {
  auto accesses = analysis.DirectionalAccesses(interval);
  for (auto& access : accesses) {
    if (access.endpoint.record == kNoAccessRecord || access.endpoint.access_kind != AccessKind::Write) {
      continue;
    }
    const auto& footprint = recorder.explanation.accesses[access.endpoint.record].physical_footprint;
    if (footprint && footprint->reason == "proved_alternating_gather_result") {
      // The proof requires a fresh output distinct from the source allocation.
      access.bytes = ByteSpan{0, plan.intervals[interval].size};
      access.pure_write = true;
    }
  }
  return accesses;
}

ReuseDirectionExplanation ExplainDirectionalProof(size_t old_interval, size_t new_interval, bool carried,
                                                  const AllocationPlan& plan, const AccessAnalysis& analysis,
                                                  const PairRecorder& recorder,
                                                  bool forward_carried = false) {
  ReuseDirectionExplanation result{old_interval, new_interval, carried, "no_exact_handoff", {}};
  if (analysis.ExceedsDirectionalControlDepth()) {
    result.reason = "control_depth_limit";
    return result;
  }
  const auto old_accesses = DirectionalAccessesForExplanation(old_interval, plan, analysis, recorder);
  const auto new_accesses = DirectionalAccessesForExplanation(new_interval, plan, analysis, recorder);
  if (old_accesses.size() > kDirectionalAccessLimit || new_accesses.size() > kDirectionalAccessLimit) {
    result.reason = "access_analysis_limit";
    return result;
  }
  if (old_accesses.empty() || new_accesses.empty()) return result;
  if (IsExternalRoot(plan, old_interval, analysis) || IsExternalRoot(plan, new_interval, analysis)) {
    result.reason = "external_or_declared_root";
    return result;
  }
  const auto append = [&](ReuseHandoffWitness witness) {
    constexpr size_t kWitnessLimit = 256;
    if (result.witnesses.size() < kWitnessLimit) {
      result.witnesses.push_back(std::move(witness));
      return true;
    }
    result.witnesses_truncated = true;
    if (witness.reason != "candidate") return true;
    result.witnesses.back() = std::move(witness);
    return false;
  };
  for (const auto& old : old_accesses) {
    if (!old.bytes || old.initial_only) continue;
    for (const auto& next : new_accesses) {
      if (!next.bytes || !next.pure_write || old.endpoint.node == next.endpoint.node ||
          (old.endpoint.node > next.endpoint.node) != (carried && !forward_carried)) {
        continue;
      }
      const CountedLoop* crossed = nullptr;
      const char* execution = nullptr;
      const auto scenarios = HandoffScenarios(old, next, carried, analysis, &crossed, &execution);
      const auto crossed_id = crossed ? std::optional<size_t>(old.endpoint.loop_stack.back()) : std::nullopt;
      auto witness = DescribeWitness(recorder, analysis.Order(), old.endpoint, next.endpoint, carried,
                                     "unqualified", crossed_id);
      witness.execution_path = execution;
      witness.value_dependency = DirectionalValueDependency(old.endpoint, next.endpoint, analysis, crossed);
      const auto old_call = GetStatementCall(old.endpoint.statement).first;
      const auto writer = GetStatementCall(next.endpoint.statement).first;
      const bool carried_store_fill =
          carried && IsOp(old_call, "tile.store") && old.pipe == PipeType::MTE3 && IsOp(writer, "tile.full");
      if (forward_carried && !carried_store_fill) continue;
      if (const char* blocker = analysis.DirectionalPolicyBlocker(carried_store_fill)) {
        witness.directional_policy = blocker;
      } else if (carried_store_fill && crossed && crossed->has_pipeline_membership) {
        witness.directional_policy = "software_pipeline_membership";
      } else if (IsOp(writer, "tile.muls") &&
                 !analysis.OperandsPredateStore(writer, old.endpoint, next.endpoint)) {
        witness.directional_policy = "unproved_pre_store_operand_version";
      }
      witness.completion = "not_evaluated";
      witness.local_intersection =
          old.bytes->Overlaps(*next.bytes) ? "proved_at_equal_bases" : "disjoint_at_equal_bases";
      witness.old_byte_offset = old.bytes->begin;
      witness.old_byte_size = old.bytes->end - old.bytes->begin;
      witness.new_byte_offset = next.bytes->begin;
      witness.new_byte_size = next.bytes->end - next.bytes->begin;
      if (scenarios.empty()) witness.reason = execution;
      const char* first_definition = "not_evaluated";
      const auto initial = scenarios.empty()
                               ? std::vector<ByteSpan>{}
                               : UniversallyFirstBytes(next, new_accesses, analysis, &first_definition);
      for (const auto& scenario : scenarios) {
        const char* last_access = nullptr;
        const auto terminal =
            QualifiedBytes(old, old_accesses, scenario.before, analysis, false, &last_access);
        witness.last_access = last_access;
        witness.first_definition = first_definition;
        if (terminal.empty() || initial.empty()) {
          witness.reason = terminal.empty() ? last_access : first_definition;
          continue;
        }
        if (const char* completion =
                CoversCompletion(old, next, analysis, scenario.before, scenario.after, carried)) {
          witness.completion = completion;
          witness.reason = "ordered_completion";
          continue;
        }
        witness.completion = "unknown_async_release";
        if (witness.directional_policy == "not_evaluated" &&
            HasUnresolvedFence(old, next, scenario, carried, analysis)) {
          witness.directional_policy = "unresolved_fence";
        }
        if (initial.size() != 1) {
          witness.reason = "multiple_exact_segments";
          continue;
        }
        const ByteSpan incoming = initial.front();
        if (carried_store_fill && HasInterveningLoopAccess(incoming, new_accesses, old.endpoint,
                                                           scenario.before, analysis, false)) {
          witness.reason = "intervening_new_root_access";
          continue;
        }
        const auto source = writer && !writer->args_.empty() ? AsVarLike(writer->args_[0]) : nullptr;
        const auto source_interval = analysis.IntervalOf(source);
        // A shadow window requires issue independence in addition to the
        // first/terminal byte query. In particular, the gather must not read
        // the reused old root, and its already-defined input must be stable.
        // Identical scope and no unresolved fence keep both endpoints on the
        // same visit; later consumers of the gathered value are unaffected.
        const auto& records = recorder.explanation.accesses;
        const auto& result_footprint = next.endpoint.record < records.size()
                                           ? records[next.endpoint.record].physical_footprint
                                           : std::optional<ReusePhysicalFootprint>{};
        const bool shadow = !carried && IsOp(old_call, "tile.store") && old.pipe == PipeType::MTE3 &&
                            old.endpoint.access_kind == AccessKind::Read && old.endpoint.operand_index == 0 &&
                            IsOp(writer, "tile.gather_mask") && next.pipe == PipeType::V &&
                            next.endpoint.access_kind == AccessKind::Write &&
                            next.endpoint.operand_position == OperandPosition::Result && result_footprint &&
                            result_footprint->reason == "proved_alternating_gather_result" &&
                            source_interval && *source_interval != old_interval &&
                            *source_interval != new_interval &&
                            old.endpoint.branch_path == next.endpoint.branch_path &&
                            old.endpoint.loop_stack == next.endpoint.loop_stack && !analysis.HasEarlyExit() &&
                            !analysis.HasUnmodelledSync() &&
                            analysis.OperandsPredateStore(writer, old.endpoint, next.endpoint) &&
                            !HasUnresolvedFence(old, next, scenario, false, analysis);
        witness.new_byte_offset = incoming.begin;
        witness.new_byte_size = incoming.end - incoming.begin;
        // A later completed access can split a single store. Report each
        // surviving span under the original site, just like production.
        bool qualified = false;
        for (const auto span : terminal) {
          if (carried_store_fill &&
              HasInterveningLoopAccess(span, old_accesses, next.endpoint, scenario.after, analysis, true)) {
            continue;
          }
          qualified = true;
          witness.reason = "candidate";
          result.reason = "candidate";
          witness.old_byte_offset = span.begin;
          witness.old_byte_size = span.end - span.begin;
          witness.local_intersection =
              span.Overlaps(incoming) ? "proved_at_equal_bases" : "disjoint_at_equal_bases";
          if (shadow) {
            witness.shadow_windows = {{{span.begin, span.end}, {incoming.begin, incoming.end}}};
          }
          if (!append(witness)) return result;
        }
        if (qualified) break;
        witness.reason = "intervening_old_root_access";
      }
      if (witness.reason != "candidate" && !append(std::move(witness))) return result;
    }
  }
  return result;
}

void RecordGmDependencies(PairRecorder& recorder, const OrderIndex& order) {
  std::unordered_map<const Var*, size_t> store_by_result;
  for (size_t index = 0; index < recorder.inventory.operations.size(); ++index) {
    const auto& op = recorder.inventory.operations[index];
    const auto& access = recorder.explanation.accesses[index];
    if (!op.call || !op.result) continue;
    if (op.endpoint.access_kind == AccessKind::Read && IsOp(op.call, "tile.store") && access.index == 0) {
      store_by_result.emplace(op.result.get(), index);
      continue;
    }
    if (op.endpoint.access_kind != AccessKind::Write || !IsOp(op.call, "tile.load") ||
        op.call->args_.empty()) {
      continue;
    }
    const auto store = store_by_result.find(AsVarLike(op.call->args_[0]).get());
    if (store == store_by_result.end()) continue;
    const auto& old = recorder.inventory.operations[store->second];
    if (recorder.explanation.accesses[store->second].interval == access.interval ||
        !CoversControlPath(old.endpoint, op.endpoint)) {
      continue;
    }
    auto witness = DescribeWitness(recorder, order, old.endpoint, op.endpoint, false, nullptr, std::nullopt);
    witness.reason = "store_to_reload_ssa";
    if (witness.value_dependency == "proved_same_gm_raw") {
      const auto tensor = AsTensorTypeLike(old.result->GetType());
      witness.gm_base = tensor->memref_ ? (*tensor->memref_)->base_->name_hint_ : old.result->name_hint_;
    }
    recorder.explanation.gm_dependencies.push_back(std::move(witness));
  }
}

enum class HandoffRule : uint8_t { Legacy, ExplicitStore, OperandRoles };

ReuseDirectionExplanation ExplainDirection(size_t old, size_t next, bool loop_carried,
                                           const AllocationFrontier& prior, const AllocationFrontier& later,
                                           const PairRecorder& recorder, const OrderIndex& order,
                                           const AccessAnalysis& analysis, HandoffRule rule) {
  ReuseDirectionExplanation direction{old, next, loop_carried, "no_handoff", {}};
  if (rule == HandoffRule::Legacy && (prior.Extended() || later.Extended())) {
    direction.reason = prior.Extended() ? "incomplete_old_accesses" : "incomplete_new_accesses";
    return direction;
  }
  if (const char* blocker = FrontierBlocker(prior, later)) {
    direction.reason = blocker;
    return direction;
  }
  constexpr size_t kWitnessLimit = 256;
  for (const auto& terminal : prior.terminal) {
    for (const auto& initial : later.initial_write) {
      std::optional<size_t> loop;
      const char* blocker = HandoffBlocker(analysis, prior, terminal, initial, loop_carried, &loop);
      const char* extension_blocker = nullptr;
      if (rule == HandoffRule::ExplicitStore && !blocker) {
        extension_blocker = ExplicitStoreRuleBlocker(analysis, terminal, initial, loop_carried);
      }
      if (rule == HandoffRule::OperandRoles && !blocker) {
        extension_blocker = OperandRoleRuleBlocker(prior, later, terminal, initial);
      }
      const bool eligible = !blocker && !extension_blocker;
      if (extension_blocker && direction.reason == "no_handoff") direction.reason = "no_qualified_handoff";
      if (direction.witnesses.size() == kWitnessLimit) {
        direction.witnesses_truncated = true;
        if (direction.reason == "candidate") return direction;
        if (!eligible) continue;
        // Preserve a qualifying endpoint pair even when the first one comes
        // after the diagnostics cap. Promotion itself never uses this cap.
        direction.witnesses.pop_back();
      }
      if (eligible) direction.reason = "candidate";
      const auto* witness_blocker =
          rule == HandoffRule::OperandRoles && !blocker ? extension_blocker : blocker;
      auto witness = DescribeWitness(recorder, order, terminal, initial, loop_carried, witness_blocker, loop);
      if (rule == HandoffRule::ExplicitStore && !blocker) {
        witness.explicit_store_rule = extension_blocker ? extension_blocker : "qualified";
        if (witness.explicit_store_rule == "shared_gm_storage") {
          witness.value_dependency = "proved_shared_gm_storage_unknown_window";
        }
      }
      direction.witnesses.push_back(std::move(witness));
      if (direction.witnesses_truncated && eligible) return direction;
    }
  }
  return direction;
}

// Explain a bounded SSA path from the later root's writer through a scalar
// tile.read into a different tile.read's index. This does not establish that
// aliases have not overwritten the producer's storage, nor any FIX/DMA wait.
void RecordIndexDependency(size_t incoming, const AccessAnalysis& analysis, PairRecorder& recorder) {
  auto& report = recorder.explanation;
  report.index_dependency_status = "no_matching_tile_read_index";
  if (analysis.IndexReadSitesOverflow()) {
    report.index_dependency_status = "read_site_limit";
    return;
  }
  if (analysis.ExceedsDirectionalControlDepth()) {
    report.index_dependency_status = "control_depth_limit";
    return;
  }
  if (recorder.inventory.operations.size() > 256) {
    report.index_dependency_status = "pair_access_limit";
    return;
  }
  const auto& reads = analysis.IndexReadSites();
  const auto& operations = recorder.inventory.operations;
  const auto& accesses = recorder.inventory.accesses;
  size_t remaining = 4096;
  for (const auto& source : reads) {
    if (remaining == 0) {
      report.index_dependency_status = "index_trace_budget";
      return;
    }
    --remaining;
    if (source.interval != incoming) continue;
    const VarPtr payload = AsVarLike(source.call->args_[0]);
    const auto producer = payload ? As<Call>(analysis.DefinitionOf(payload)) : nullptr;
    std::optional<size_t> writer_index;
    std::optional<size_t> read_index;
    for (size_t i = 0; i < operations.size(); ++i) {
      if (remaining == 0) {
        report.index_dependency_status = "index_trace_budget";
        return;
      }
      --remaining;
      if (accesses[i].interval != incoming) continue;
      if (operations[i].call == producer && operations[i].result == payload &&
          operations[i].endpoint.access_kind == AccessKind::Write &&
          operations[i].endpoint.operand_position == OperandPosition::Result) {
        writer_index = i;
      }
      if (operations[i].call == source.call && operations[i].endpoint.node == source.endpoint.node &&
          operations[i].endpoint.global_order == source.endpoint.global_order &&
          operations[i].endpoint.access_kind == AccessKind::Read) {
        read_index = i;
      }
    }
    if (!writer_index || !read_index) {
      report.index_dependency_status = "unknown_writer_or_read";
      continue;
    }
    const auto& writer = operations[*writer_index].endpoint;
    for (const auto& consumer : reads) {
      if (remaining == 0) {
        report.index_dependency_status = "index_trace_budget";
        return;
      }
      --remaining;
      if (consumer.interval == incoming || consumer.endpoint.node <= source.endpoint.node ||
          consumer.endpoint.global_order <= source.endpoint.global_order) {
        continue;
      }
      struct TraceContext {
        const AccessAnalysis& analysis;
        const AccessEndpoint& endpoint;
        [[nodiscard]] ExprPtr Definition(const VarPtr& value) const { return analysis.DefinitionOf(value); }
        std::optional<std::pair<size_t, size_t>> SiteOf(const Var* var) const {
          const auto node = analysis.DefinitionNode(var);
          const auto order = analysis.DefinitionOrder(var);
          return node && order ? std::optional{std::make_pair(*node, *order)} : std::nullopt;
        }
        bool IsParameter(const Var* var) const { return analysis.IsParameter(var); }
        bool IsLoopInduction(const Var* var) const { return analysis.IsLoopInduction(var, endpoint); }
      } context{analysis, consumer.endpoint};
      IndexTrace trace;
      trace.budget = std::min<size_t>(remaining, 128);
      const size_t initial_budget = trace.budget;
      const auto path = trace.Visit(consumer.call->args_[1], source.result.get(), context,
                                    consumer.endpoint.node, consumer.endpoint.global_order);
      remaining -= initial_budget - trace.budget;
      if (trace.exhausted) {
        report.index_dependency_status = "index_trace_budget";
        return;
      }
      if (path == IndexTraceResult::Unknown) {
        report.index_dependency_status = "unknown_index_expression";
        continue;
      }
      if (path != IndexTraceResult::Found) continue;
      // A direct SSA use is not an execution witness across different arms,
      // unrelated loops or a carried generation. A producer outside a loop is
      // valid for its first visit only when every intervening loop is nonempty.
      bool scope = writer.node < source.endpoint.node && writer.global_order < source.endpoint.global_order &&
                   source.endpoint.branch_path == consumer.endpoint.branch_path &&
                   source.endpoint.loop_stack == consumer.endpoint.loop_stack &&
                   writer.loop_stack.size() <= source.endpoint.loop_stack.size() &&
                   std::equal(writer.loop_stack.begin(), writer.loop_stack.end(),
                              source.endpoint.loop_stack.begin()) &&
                   std::includes(source.endpoint.branch_path.begin(), source.endpoint.branch_path.end(),
                                 writer.branch_path.begin(), writer.branch_path.end());
      for (size_t i = 0; scope && i < source.endpoint.loop_stack.size(); ++i) {
        const auto found = analysis.Loops().find(source.endpoint.loop_stack[i]);
        scope = found != analysis.Loops().end() && found->second.statement &&
                found->second.statement->kind_ == ForKind::Sequential && found->second.trip_count &&
                *found->second.trip_count > 0;
      }
      if (!scope) {
        report.index_dependency_status = "unknown_scope_or_generation";
        continue;
      }
      ReuseIndexDependency dependency{*writer_index,
                                      *read_index,
                                      consumer.interval,
                                      consumer.endpoint.node,
                                      consumer.endpoint.global_order,
                                      std::nullopt,
                                      std::nullopt,
                                      "same_iteration_if_executed",
                                      "not_proved"};
      if (trace.cast_site) {
        dependency.cast_container_statement = trace.cast_site->first;
        dependency.cast_container_expression = trace.cast_site->second;
      }
      report.index_dependencies.push_back(std::move(dependency));
      report.index_dependency_status = "proved_ssa_index_path";
      return;
    }
  }
}

void ExplainRequestedPair(const AllocationPlan& plan, const AccessAnalysis& analysis,
                          const AccessFrontiers& models, PairRecorder& recorder) {
  const auto& augmented = models.augmented_order ? *models.augmented_order : analysis.Order();
  auto& explanation = recorder.explanation;
  RecordAccumulatorGenerations(recorder.inventory, analysis);
  RecordGmDependencies(recorder, analysis.Order());
  const PairKey requested{recorder.first, recorder.second};
  for (const auto& separation : plan.separations) {
    if (NormalizePair(separation.first, separation.second) == requested) {
      explanation.separations.insert(explanation.separations.end(), separation.reasons.begin(),
                                     separation.reasons.end());
    }
  }
  explanation.pair_gate = "eligible";
  if (!explanation.separations.empty()) {
    explanation.pair_gate = "hard_separation";
  } else if (const char* blocker = LifetimePairBlocker(plan, requested)) {
    explanation.pair_gate = blocker;
  }
  if (explanation.visited_by_enumerator) {
    explanation.enumeration_reason = "visited";
  } else if (explanation.pair_gate != "eligible" && explanation.pair_gate != "hard_separation") {
    explanation.enumeration_reason = explanation.pair_gate;
  } else if (!models.roots[requested.first].complete || !models.roots[requested.second].complete) {
    explanation.enumeration_reason = "incomplete_accesses";
  } else {
    explanation.enumeration_reason = "no_cross_resource_frontiers";
  }

  const auto ordered = LifetimeOrder(plan, requested);
  if (plan.intervals[ordered.first].memory_space == MemorySpace::Vec &&
      plan.intervals[ordered.second].memory_space == MemorySpace::Vec) {
    RecordIndexDependency(ordered.second, analysis, recorder);
  }
  if (explanation.pair_gate != "eligible") return;
  if (auto handoff =
          AnalyzeAccumulatorHandoff(ordered.first, ordered.second, plan, analysis, recorder.inventory,
                                    recorder.callee, recorder.caller_storage)) {
    explanation.accumulator_handoffs.push_back(DescribeAccumulatorHandoff(*handoff));
  }
  const auto describe = [&](const std::vector<AllocationFrontier>& views, const OrderIndex& order,
                            HandoffRule rule) {
    return std::vector<ReuseDirectionExplanation>{
        ExplainDirection(ordered.first, ordered.second, false, views[ordered.first], views[ordered.second],
                         recorder, order, analysis, rule),
        ExplainDirection(ordered.second, ordered.first, true, views[ordered.second], views[ordered.first],
                         recorder, order, analysis, rule)};
  };
  explanation.legacy_directions = describe(models.roots, analysis.Order(), HandoffRule::Legacy);
  explanation.directional_proofs = {
      ExplainDirectionalProof(ordered.first, ordered.second, false, plan, analysis, recorder),
      ExplainDirectionalProof(ordered.second, ordered.first, true, plan, analysis, recorder)};
  if (analysis.HasRepeatingLoop() && !models.roots[ordered.first].directional.stores.empty() &&
      !models.roots[ordered.second].directional.initial_writes.empty()) {
    explanation.directional_proofs.push_back(
        ExplainDirectionalProof(ordered.first, ordered.second, true, plan, analysis, recorder, true));
  }
  explanation.explicit_store_directions = describe(models.roots, augmented, HandoffRule::ExplicitStore);
  if (analysis.HasOperandRoles()) {
    const auto& views = models.roots;
    if (HasStrictForwardGap(plan, ordered.first, ordered.second)) {
      explanation.operand_role_direction =
          ExplainDirection(ordered.first, ordered.second, false, views[ordered.first], views[ordered.second],
                           recorder, augmented, analysis, HandoffRule::OperandRoles);
    } else {
      explanation.operand_role_direction =
          ReuseDirectionExplanation{ordered.first, ordered.second, false, "same_lifetime_point", {}};
    }
  }
}

}  // namespace
}  // namespace reuse_access

ReusePairExplanation ExplainReusePenalties(const FunctionPtr& func, const AllocationPlan& allocation_plan,
                                           const backend::Backend& backend, size_t first_interval,
                                           size_t second_interval, ReuseEnumeration enumeration,
                                           const ProgramPtr& program) {
  CHECK(func && first_interval != second_interval && first_interval < allocation_plan.intervals.size() &&
        second_interval < allocation_plan.intervals.size())
      << "ExplainReusePenalties requires two distinct interval IDs in the supplied allocation plan";
  CHECK(!program || program->GetFunction(func->name_) == func)
      << "Caller evidence requires the exact function from the supplied program";
  ReusePairExplanation result;
  result.target = backend.GetTargetName();
  result.buffer_ir_selected = func->GetAttr<bool>(kAttrBufferIrSelected, false);
  const auto pair = reuse_access::NormalizePair(first_interval, second_interval);
  reuse_access::PairRecorder recorder{pair.first, pair.second, result, func, program};
  const reuse_access::AccessAnalysis analysis(func, allocation_plan, backend, &recorder.inventory);
  reuse_access::RecognitionTrace trace(pair, result);
  result.production_edges = reuse_access::RecognizeFromAccesses(
      func, backend, allocation_plan, analysis, enumeration, recorder.caller_storage, nullptr, &trace);
  if (const auto& accepted = trace.accepted.evidence) {
    const auto lookup = [&](const reuse_access::Site& site) {
      const auto position = site.position == reuse_access::OperandPosition::Result ? "result" : "argument";
      const auto phase = site.phase == reuse_access::AccessKind::Read ? "read" : "write";
      const auto found =
          std::find_if(result.accesses.begin(), result.accesses.end(), [&](const auto& access) {
            return access.statement == site.statement && access.expression == site.expression &&
                   access.position == position && access.index == site.operand && access.phase == phase;
          });
      INTERNAL_CHECK(found != result.accesses.end()) << "Missing accepted DSA handoff operand";
      return static_cast<size_t>(found - result.accesses.begin());
    };
    for (const auto& event : accepted->alternatives) {
      using Relation = reuse_access::IterationRelation;
      const auto iteration = event.relation == Relation::Forward      ? "forward"
                             : event.relation == Relation::LaterVisit ? "later_visit"
                                                                      : "next_iteration";
      result.activations.push_back(
          {lookup(event.terminal), lookup(event.initial), iteration, event.crossed_loop, event.window});
    }
  }
  result.visited_by_enumerator = trace.candidate.visited;
  // Attribute only the accepted edge, including structural witnesses that
  // the indexed search never visited.
  for (const auto& edge : result.production_edges) {
    if (edge.first_interval == pair.first && edge.second_interval == pair.second) {
      result.visited_by_enumerator = true;
      result.edge_origin = ReusePenaltyOriginName(edge.origin);
      break;
    }
  }
  reuse_access::ExplainRequestedPair(allocation_plan, analysis, trace.models, recorder);
  return result;
}

}  // namespace pypto::ir::dsa_adapter
