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

#include "src/ir/transforms/dsa/reuse_accumulator.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/dsa/caller_gm_disjointness.h"
#include "src/ir/transforms/dsa/reuse_access_analysis.h"
#include "src/ir/transforms/dsa/reuse_access_contracts.h"
#include "src/ir/transforms/dsa/reuse_directional.h"
#include "src/ir/transforms/dsa/reuse_execution_paths.h"
#include "src/ir/transforms/dsa/reuse_footprint.h"
#include "src/ir/transforms/dsa/reuse_frontier.h"
#include "src/ir/transforms/dsa/reuse_handoff.h"
#include "src/ir/transforms/dsa/reuse_issue_dependency.h"
#include "src/ir/transforms/dsa/reuse_penalty_policy.h"
#include "src/ir/transforms/dsa/reuse_witness.h"

namespace pypto::ir::dsa_adapter::reuse_access {

// A skipped or unresolved operation cannot prove its generation's mode.
// Both joins use bounded choices; disagreement across Boolean assignments is
// unknown, while different concrete iterations may prove mixed later modes.
AccumulatorGenerations ClassifyAccumulatorGenerations(const CallPtr& call, const AccessEndpoint& endpoint,
                                                      AccumulatorMode mode, const AccessAnalysis& analysis) {
  constexpr AccumulatorGenerations unknown{AccumulatorMode::Unknown, AccumulatorMode::Unknown};
  const auto& loop_stack = endpoint.loop_stack;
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
      choice.allow_checked_addition = true;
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
      if (Executes(endpoint, choice, analysis) == true) {
        observed = mode;
        if (observed == AccumulatorMode::Conditional) {
          size_t budget = kGuardExpressionLimit;
          const auto init = EvaluateGuard(call->args_[3], choice, analysis, budget);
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

namespace {
MadIssueEvidence AnalyzeMadIssue(const AccumulatorAccess& store, const AccumulatorAccess& first,
                                 const AccessAnalysis& analysis, const FunctionPtr& callee,
                                 CallerGmDisjointness& caller_storage, bool same_path_definitions = false,
                                 bool common_visit = false) {
  const auto& mad = first.endpoint;
  struct IssueContext {
    const AccessAnalysis& analysis;
    const Var* earlier_result;
    size_t earlier_node;
    size_t issue_node;
    const AccessEndpoint& store;
    const AccessEndpoint& mad;
    bool same_path_definitions;
    bool common_visit;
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
    bool IsConditionalDefinition(const Var* var) const {
      if (common_visit) return !analysis.DefinitionCoversPath(var, mad);
      if (!analysis.IsConditionalDefinition(var, mad)) return false;
      if (!same_path_definitions) return true;
      // The exact joint proof permits an earlier producer on this MAD's
      // own guarded path. A sibling arm or another loop still cannot supply
      // the incoming value.
      const auto site = analysis.AssignmentSite(var, AccessKind::Write);
      const auto* producer = site ? analysis.OperationAt(*site) : nullptr;
      return !producer || !CoversControlPath(*producer, mad);
    }
    bool PredecessorLoadCompleted(size_t load_node) const {
      const auto& fences = analysis.AllPipeFences();
      if (fences.size() > kDirectionalAccessLimit) return false;
      return std::any_of(fences.begin(), fences.end(), [&](const auto& fence) {
        if (load_node >= fence.node || fence.node >= earlier_node) return false;
        if (!common_visit) return fence.branch_path.empty() && fence.loop_stack.empty();
        return fence.loop_stack.size() <= store.loop_stack.size() &&
               std::equal(fence.loop_stack.begin(), fence.loop_stack.end(), store.loop_stack.begin()) &&
               std::includes(store.branch_path.begin(), store.branch_path.end(), fence.branch_path.begin(),
                             fence.branch_path.end());
      });
    }
    std::optional<bool> Stable(const VarPtr& var, size_t& budget) const {
      if (analysis.IssueWritesOverflow()) {
        stability_blocker = "unknown_write_index_limit";
        return std::nullopt;
      }
      const auto interval = analysis.IntervalOf(var);
      if (!interval) {
        stability_blocker = "unknown_untracked_local_storage";
        return false;
      }
      const auto definition = analysis.DefinitionNode(var.get());
      size_t end = issue_node;
      if (common_visit) {
        // A producer above a common repeating loop can have its bytes
        // overwritten after this MAD on the previous visit. The extra MAD
        // loops are proved to be on their first visit, so have no such tail.
        for (const auto id : store.loop_stack) {
          const auto& loop = analysis.Loops().at(id);
          if ((!definition || *definition < loop.node) && (!loop.trip_count || *loop.trip_count > 1)) {
            end = std::max(end, loop.end_node);
            break;
          }
        }
      }
      const auto written =
          analysis.MayWriteBetween(*interval, definition, end, budget, blocking_node, blocking_interval);
      stability_blocker = written ? "unknown_intervening_write" : "unknown_issue_budget";
      return written ? std::optional{!*written} : std::nullopt;
    }
    const char* StabilityBlocker() const { return stability_blocker; }
  } context{analysis,
            store.result.get(),
            store.endpoint.node,
            mad.node,
            store.endpoint,
            mad,
            same_path_definitions,
            common_visit,
            std::nullopt,
            std::nullopt,
            "unknown_issue_budget"};
  IssueDependency issue;
  if (analysis.IssueWritesOverflow()) issue.Block("unknown_write_index_limit");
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
  MadIssueEvidence result{issue.reaches_earlier_result, issue.blocker,
                          GmDependency::NotExamined,    {},
                          context.blocking_node,        context.blocking_interval};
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

bool IsStatementIssue(const AccessEndpoint& endpoint) {
  return endpoint.statement->GetKind() == ObjectKind::AssignStmt ||
         endpoint.statement->GetKind() == ObjectKind::EvalStmt;
}

bool HasPipelineIssue(const AccumulatorAccess& access, const AccessAnalysis& analysis) {
  return access.call->HasAttr(kPipelineMembershipAttr) ||
         std::any_of(access.endpoint.loop_stack.begin(), access.endpoint.loop_stack.end(),
                     [&](size_t id) { return analysis.Loops().at(id).has_pipeline_membership; });
}
// The store dominates the MAD's enclosing reduction, so a store visit and
// the first visit of every extra loop form one dynamic path. Keep common
// induction variables symbolic. A sample witnessing the guarded store
// and loop entry cannot turn an IV-dependent initializer into a constant.
std::optional<AccumulatorMode> FirstHandoffMode(const AccessEndpoint& store, const AccumulatorAccess& mad,
                                                const AccessAnalysis& analysis, ExecutionChoice& first,
                                                std::vector<std::pair<const Var*, int64_t>>& indices) {
  const auto& write = mad.endpoint;
  if (store.loop_stack.size() > write.loop_stack.size() ||
      !std::equal(store.loop_stack.begin(), store.loop_stack.end(), write.loop_stack.begin()) ||
      !std::includes(write.branch_path.begin(), write.branch_path.end(), store.branch_path.begin(),
                     store.branch_path.end()) ||
      !analysis.HasStructuralExecution(store)) {
    return std::nullopt;
  }
  first.enclosing_indices = &indices;
  first.allow_checked_addition = true;
  size_t budget = kGuardExpressionLimit;
  for (size_t i = store.loop_stack.size(); i < write.loop_stack.size(); ++i) {
    const auto& loop = analysis.Loops().at(write.loop_stack[i]);
    if (!loop.statement || loop.statement->kind_ != ForKind::Sequential || loop.trip_count == 0) {
      return std::nullopt;
    }
    const auto start = EvaluateGuard(loop.statement->start_, first, analysis, budget);
    if (!loop.trip_count) {
      const auto stop = EvaluateGuard(loop.statement->stop_, first, analysis, budget);
      const auto step = EvaluateGuard(loop.statement->step_, first, analysis, budget);
      if (!start || !stop || !step || *step <= 0 || *start >= *stop) return std::nullopt;
    }
    if (start) indices.emplace_back(loop.statement->loop_var_.get(), *start);
  }
  for (const auto& branch : write.branch_path) {
    if (std::binary_search(store.branch_path.begin(), store.branch_path.end(), branch)) continue;
    const auto taken = EvaluateGuard(analysis.Guards().at(branch.id), first, analysis, budget);
    if (!taken || (*taken != 0) == branch.alternative) return std::nullopt;
  }
  if (mad.mode != AccumulatorMode::Conditional) return mad.mode;
  if (mad.call->args_.size() < 4) return std::nullopt;
  const auto init = EvaluateGuard(mad.call->args_[3], first, analysis, budget);
  if (!init) return std::nullopt;
  return *init ? AccumulatorMode::Initialize : AccumulatorMode::Accumulate;
}

// A conditional MAD is a fresh generation only if its first visit
// overwrites the accumulator. Unknown induction values cannot prove this.
bool InitializesStage(const AccumulatorAccess& mad, const AccessAnalysis& analysis) {
  if (mad.mode == AccumulatorMode::Initialize) return true;
  if (mad.mode != AccumulatorMode::Conditional || mad.call->args_.size() < 4 ||
      mad.endpoint.loop_stack.empty())
    return false;
  const auto& loop = analysis.Loops().at(mad.endpoint.loop_stack.back());
  if (!loop.statement || loop.statement->kind_ != ForKind::Sequential || !loop.trip_count.value_or(0))
    return false;
  // The initializer must actually run at the first induction value.
  // An inner predicate can skip that visit even when a later one executes.
  if (!mad.endpoint.branch_path.empty() &&
      mad.endpoint.branch_path.back().loop_depth == mad.endpoint.loop_stack.size())
    return false;
  ExecutionChoice first;
  first.induction = loop.statement->loop_var_.get();
  first.index = ConstantValue(loop.statement->start_);
  first.allow_checked_addition = true;
  size_t budget = kGuardExpressionLimit;
  return first.index && EvaluateGuard(mad.call->args_[3], first, analysis, budget) == true;
}

// Join accepted L0 refills to accumulator generations by the actual
// consuming MAD. Unrelated instructions and either operand side are fine.
const AccessEndpoint* FirstMatrixConsumer(size_t incoming, const AccessAnalysis& analysis) {
  const auto& uses = analysis.Summaries()[incoming].accesses;
  if (uses.size() > kDirectionalAccessLimit) return nullptr;
  const auto consumer = std::find_if(uses.begin(), uses.end(), [](const auto& use) {
    return use.access_kind == AccessKind::Read && use.whole_matrix_operand;
  });
  return consumer == uses.end() ? nullptr : &*consumer;
}

bool WholeInitializingGeneration(size_t id, const AccumulatorAccesses& root, const AllocationPlan& plan,
                                 const AccessAnalysis& analysis) {
  return root.first_mad && root.first_mad->bytes.Contains({0, plan.intervals[id].size}) &&
         InitializesStage(*root.first_mad, analysis);
}

void PriceExposedDrains(const AllocationPlan& plan, const AccessAnalysis& analysis,
                        ReusePenaltyPolicy& policy) {
  if (policy.OperandRefills().empty()) return;
  const auto& roots = analysis.AccumulatorRoots();
  std::map<size_t, size_t> by_node;
  for (const auto& [id, root] : roots) {
    if (WholeInitializingGeneration(id, root, plan, analysis))
      by_node.emplace(root.first_mad->endpoint.node, id);
  }
  // An initializing MAD can consume a refill and also supply the last
  // read before another refill. Keep both directions, regardless of sweep order.
  std::map<size_t, std::set<std::pair<size_t, size_t>>> chains;
  for (const auto& [old, incoming] : policy.OperandRefills()) {
    const auto first = by_node.find(old.statement);
    if (first == by_node.end()) continue;
    const auto* use = FirstMatrixConsumer(incoming, analysis);
    if (!use) continue;
    const auto second = by_node.find(use->node);
    if (second != by_node.end() && first != second && use->global_order > old.expression) {
      const auto pair = std::make_pair(first->second, second->second);
      chains[pair.first].insert(pair);
      chains[pair.second].insert(pair);
    }
  }
  policy.PriceGuardedStores([&](size_t a, size_t b) {
    const auto order = LifetimeOrder(plan, {a, b});
    const auto prior = roots.find(order.first);
    const auto chain = chains.find(order.second);
    if (prior == roots.end() || chain == chains.end() || !prior->second.terminal_fix) return false;
    const auto& drain = *prior->second.terminal_fix;
    if (!drain.bytes.Contains({0, plan.intervals[order.first].size}) ||
        chain->second.size() > kDirectionalAccessLimit)
      return false;
    for (const auto& [left, right] : chain->second) {
      const auto& first = roots.at(left).first_mad->endpoint;
      const auto& second = roots.at(right).first_mad->endpoint;
      if (drain.endpoint.loop_stack.empty()) continue;
      if (GuardedDrainPriceApplies(DrainOverlapVisits(analysis, drain.endpoint, first, second))) {
        return true;
      }
    }
    return false;
  });
}

// Require actual coverage of the old root. View count, order and sizes
// are immaterial. Disjoint paths cannot be combined into a full drain.
bool CoversRoot(const AccumulatorAccesses& root, uint64_t size, const AccessAnalysis& analysis,
                const Site& write) {
  if (root.drains.empty()) return false;
  const auto* last = analysis.OperationAt(root.drains.back().first);
  if (!last) return false;
  std::vector<ByteSpan> spans;
  for (const auto& [site, span] : root.drains) {
    const auto* op = analysis.OperationAt(site);
    if (!op || op->branch_path != last->branch_path || op->loop_stack != last->loop_stack) return false;
    if (!CanIssueHandoff(analysis, site, write)) return false;
    spans.push_back(span);
  }
  std::sort(spans.begin(), spans.end(), [](ByteSpan a, ByteSpan b) { return a.begin < b.begin; });
  uint64_t end = 0;
  for (const auto span : spans) {
    if (span.begin > end) return false;
    end = std::max(end, span.end);
  }
  return end == size;
}

// A staged drain may still be reading Acc when the next generation
// starts. Sweep adjacent generations only, with no pipeline reconstruction.
void RecognizeStagedDrains(const AllocationPlan& plan, const AccessAnalysis& analysis,
                           ReusePenaltyPolicy& policy, ReuseRecognitionWork* work) {
  const auto& roots = analysis.AccumulatorRoots();
  std::vector<size_t> ordered;
  for (const auto& [id, root] : roots) {
    if (root.first_payload) ordered.push_back(id);
  }
  std::sort(ordered.begin(), ordered.end(), [&](size_t a, size_t b) {
    return roots.at(a).first_payload->expression < roots.at(b).first_payload->expression;
  });
  for (size_t i = 1; i < ordered.size(); ++i) {
    const auto a = ordered[i - 1], b = ordered[i];
    const auto& prior = roots.at(a);
    const auto& mad = roots.at(b).first_mad;
    if (!mad || !mad->call->HasAttr(kPipelineMembershipAttr) || !HasStrictForwardGap(plan, a, b) ||
        !policy.Eligible({a, b}) || IsExternalRoot(plan, a, analysis) || IsExternalRoot(plan, b, analysis))
      continue;
    if (work) {
      ++work->candidate_pairs;
      ++work->endpoint_tests;
    }
    if (!mad->bytes.Contains({0, plan.intervals[b].size}) || !InitializesStage(*mad, analysis) ||
        !CoversRoot(prior, plan.intervals[a].size, analysis, mad->endpoint.GetSite()))
      continue;
    const auto& read = prior.drains.back().first;
    const auto write = mad->endpoint.GetSite();
    const HandoffEvent event{read, write, a, IterationRelation::Forward, std::nullopt, std::nullopt};
    policy.Submit({a, b}, {ReusePenaltyOrigin::AccumulatorFix, {event}});
  }
}
}  // namespace

std::optional<dsa::PairedReuseWindow> AccumulatorHandoff::Window() const {
  if (!roots_supported || first_generation != AccumulatorMode::Initialize ||
      completion.state != CompletionState::PotentiallyOutstanding || issue.blocker ||
      issue.reaches_store_result ||
      (issue.gm != GmDependency::Disjoint && issue.gm != GmDependency::NoLoads) || new_write.begin != 0 ||
      new_write.end != new_allocation_size) {
    return std::nullopt;
  }
  return dsa::PairedReuseWindow{{old_read.begin, old_read.end}, {new_write.begin, new_write.end}};
}

std::optional<AccumulatorHandoff> AnalyzeAccumulatorHandoff(
    size_t prior, size_t following, const AllocationPlan& plan, const AccessAnalysis& analysis,
    const FunctionPtr& callee, CallerGmDisjointness& caller_storage, AccumulatorQuery query) {
  const auto& roots = analysis.AccumulatorRoots();
  const auto old_root = roots.find(prior);
  const auto new_root = roots.find(following);
  if (old_root == roots.end() || new_root == roots.end() || analysis.HasEarlyExit() ||
      analysis.ExceedsDirectionalControlDepth() || IsExternalRoot(plan, prior, analysis) ||
      IsExternalRoot(plan, following, analysis)) {
    return std::nullopt;
  }

  const auto& terminal = old_root->second.terminal_fix;
  const auto& initial = new_root->second.first_mad;
  if (!terminal || !initial) return std::nullopt;
  const auto& store = *terminal;
  const auto& mad = *initial;
  if (!IsStatementIssue(store.endpoint) || !IsStatementIssue(mad.endpoint) ||
      store.endpoint.node >= mad.endpoint.node) {
    return std::nullopt;
  }

  const bool roots_supported = !old_root->second.unsupported && !new_root->second.unsupported &&
                               analysis.Summaries()[prior].unsupported_accesses == 0 &&
                               analysis.Summaries()[following].unsupported_accesses == 0 &&
                               !store.call->HasAttr(kPipelineMembershipAttr) &&
                               !mad.call->HasAttr(kPipelineMembershipAttr);
  // Pipeline tags on other operations in the loop do not change this
  // already-lowered forward path. Tagged endpoints use the staged proof.
  ExecutionChoice first;
  std::vector<std::pair<const Var*, int64_t>> indices;
  const auto mode = FirstHandoffMode(store.endpoint, mad, analysis, first, indices);
  if (mode != AccumulatorMode::Initialize && mode != AccumulatorMode::Accumulate) return std::nullopt;

  const DirectionalAccess old{store.endpoint, PipeType::FIX, std::nullopt};
  const DirectionalAccess next{mad.endpoint, PipeType::M, std::nullopt};
  const auto completion = ForwardStoreReadCompletion(old, next, analysis, first);
  const uint64_t size = plan.intervals[following].size;
  MadIssueEvidence issue;
  // Skip caller queries if completion or coverage already rules out placement.
  // Diagnostics still report issue dependence separately.
  if (mode == AccumulatorMode::Initialize &&
      (query == AccumulatorQuery::Explanation ||
       (roots_supported && completion.state == CompletionState::PotentiallyOutstanding &&
        mad.bytes.begin == 0 && mad.bytes.end == size))) {
    issue = AnalyzeMadIssue(store, mad, analysis, callee, caller_storage, false, true);
  }
  return AccumulatorHandoff{store.endpoint.GetSite(),
                            mad.endpoint.GetSite(),
                            analysis.Order().HappensBefore(old.endpoint.node, next.endpoint.node),
                            *mode,
                            store.bytes,
                            mad.bytes,
                            size,
                            completion,
                            std::move(issue),
                            roots_supported};
}

namespace {
const AccessEndpoint* FirstConsumerRefill(const AllocationPlan& plan, const AccessAnalysis& analysis,
                                          const AccessFrontiers& frontiers, const AccumulatorAccess& first,
                                          const AccumulatorAccess& second, size_t old_root, size_t new_root) {
  if (!HasStrictForwardGap(plan, old_root, new_root)) return nullptr;
  const auto& prior = frontiers.roots[old_root];
  const auto& next = frontiers.roots[new_root];
  if (FrontierBlocker(prior, next)) return nullptr;
  const auto* consumer = FirstMatrixConsumer(new_root, analysis);
  if (!consumer || consumer->node != second.endpoint.node || next.initial_write.size() != 1) return nullptr;
  const auto& uses = analysis.Summaries()[new_root].accesses;
  if (std::count_if(uses.begin(), uses.end(),
                    [](const auto& use) { return use.access_kind == AccessKind::Write; }) != 1) {
    return nullptr;
  }
  const auto& refill = next.initial_write.front();
  for (const auto& terminal : prior.terminal) {
    if (terminal.node == first.endpoint.node && !HandoffBlocker(analysis, prior, terminal, refill, false) &&
        CanIssueMatrixRefill(analysis, terminal, refill)) {
      return &refill;
    }
  }
  return nullptr;
}

const AccessEndpoint* FindGenerationRefill(const AllocationPlan& plan, const AccessAnalysis& analysis,
                                           const AccessFrontiers& frontiers, const AccumulatorAccess& first,
                                           const AccumulatorAccess& second, MemorySpace side) {
  const auto interval = [&](const AccumulatorAccess& consumer) -> std::optional<size_t> {
    for (const auto& operand : consumer.call->args_) {
      const auto value = AsVarLike(operand);
      if (GetMemorySpace(value) == side) return analysis.IntervalOf(value);
    }
    return std::nullopt;
  };
  const auto a = interval(first), b = interval(second);
  return a && b && a != b ? FirstConsumerRefill(plan, analysis, frontiers, first, second, *a, *b) : nullptr;
}

bool IndependentIssue(const MadIssueEvidence& issue) {
  return !issue.blocker && !issue.reaches_store_result &&
         (issue.gm == GmDependency::NoLoads || issue.gm == GmDependency::Disjoint);
}

std::optional<ReadCompletion> OutstandingDrain(const AccessAnalysis& analysis, const AccessEndpoint& drain,
                                               const AccessEndpoint& first, const AccessEndpoint& second,
                                               const std::vector<DrainOverlapVisit>& visits) {
  const auto* loop = drain.loop_stack.size() == 1 ? &analysis.Loops().at(drain.loop_stack.front()) : nullptr;
  if (loop && !loop->statement) return std::nullopt;
  const auto indices = EnumerateIterations(loop, false);
  const auto& parameters = analysis.BooleanParameters();
  if (parameters.size() > kBooleanParameterLimit) return std::nullopt;
  const DirectionalAccess old{drain, PipeType::FIX, std::nullopt};
  const DirectionalAccess first_write{first, PipeType::M, std::nullopt};
  const DirectionalAccess second_write{second, PipeType::M, std::nullopt};
  for (size_t i = 0; i < visits.size() && i < indices.size(); ++i) {
    for (size_t bit = 0; bit < (size_t{1} << parameters.size()); ++bit) {
      if (!(visits[i].joint_unfenced & (uint16_t{1} << bit))) continue;
      ExecutionChoice choice{{}, loop ? loop->statement->loop_var_.get() : nullptr, indices[i].first};
      for (size_t j = 0; j < parameters.size(); ++j) {
        choice.booleans.emplace_back(parameters[j], (bit & (size_t{1} << j)) != 0);
      }
      const HandoffScenario scenario{choice, choice};
      const auto a = StoreReadCompletion(old, first_write, analysis, false, scenario);
      const auto b = StoreReadCompletion(old, second_write, analysis, false, scenario);
      if (a.state == CompletionState::PotentiallyOutstanding &&
          b.state == CompletionState::PotentiallyOutstanding) {
        return b;
      }
    }
  }
  return std::nullopt;
}
}  // namespace

std::optional<AccumulatorHandoff> FindDrainRefillExposure(
    size_t prior, size_t following, const AllocationPlan& plan, const AccessAnalysis& analysis,
    const AccessFrontiers& frontiers, const FunctionPtr& callee, CallerGmDisjointness& caller_storage) {
  // Diagnostics only. Search each requested accumulator pair independently
  // of priced L0 edges, without borrowing the production accumulator budget.
  const auto& roots = analysis.AccumulatorRoots();
  if (roots.size() > kDirectionalAccessLimit || analysis.HasEarlyExit() || analysis.HasUnmodelledSync() ||
      analysis.ExceedsDirectionalControlDepth() || !HasStrictForwardGap(plan, prior, following)) {
    return std::nullopt;
  }
  const auto old = roots.find(prior), next = roots.find(following);
  if (old == roots.end() || next == roots.end() || !old->second.terminal_fix || old->second.unsupported ||
      analysis.Summaries()[prior].unsupported_accesses || IsExternalRoot(plan, prior, analysis)) {
    return std::nullopt;
  }
  const auto fresh = [&](size_t id, const AccumulatorAccesses& root) {
    return !root.unsupported && !analysis.Summaries()[id].unsupported_accesses &&
           !IsExternalRoot(plan, id, analysis) && WholeInitializingGeneration(id, root, plan, analysis) &&
           IsStatementIssue(root.first_mad->endpoint) && !HasPipelineIssue(*root.first_mad, analysis);
  };
  const auto& drain = *old->second.terminal_fix;
  if (!IsStatementIssue(drain.endpoint) || HasPipelineIssue(drain, analysis) ||
      !fresh(following, next->second)) {
    return std::nullopt;
  }
  const auto& writer = *next->second.first_mad;
  for (const auto& [id, root] : roots) {
    if (id == prior || id == following || !fresh(id, root)) continue;
    const auto& other = *root.first_mad;
    const bool follows = writer.endpoint.global_order < other.endpoint.global_order;
    const auto& first = follows ? writer : other;
    const auto& second = follows ? other : writer;
    for (const auto side : {MemorySpace::Left, MemorySpace::Right}) {
      const auto* refill = FindGenerationRefill(plan, analysis, frontiers, first, second, side);
      if (!refill || !IsStatementIssue(*refill)) continue;
      auto visits = DrainOverlapVisits(analysis, drain.endpoint, first.endpoint, second.endpoint, refill);
      if ((first.mode == AccumulatorMode::Conditional || second.mode == AccumulatorMode::Conditional) &&
          visits.size() > 1) {
        // The generation claim is justified only on the first visit.
        visits.resize(1);
      }
      const auto completion =
          OutstandingDrain(analysis, drain.endpoint, first.endpoint, second.endpoint, visits);
      if (!completion) continue;
      auto issue = AnalyzeMadIssue(drain, writer, analysis, callee, caller_storage, true);
      if (!IndependentIssue(issue) ||
          !IndependentIssue(AnalyzeMadIssue(drain, other, analysis, callee, caller_storage, true))) {
        continue;
      }
      return AccumulatorHandoff{drain.endpoint.GetSite(),
                                writer.endpoint.GetSite(),
                                analysis.Order().HappensBefore(drain.endpoint.node, writer.endpoint.node),
                                AccumulatorMode::Initialize,
                                drain.bytes,
                                writer.bytes,
                                plan.intervals[following].size,
                                *completion,
                                std::move(issue),
                                true};
    }
  }
  return std::nullopt;
}

void RecognizeAccumulatorHandoffs(const FunctionPtr& callee, const AllocationPlan& plan,
                                  const AccessAnalysis& analysis, CallerGmDisjointness& caller_storage,
                                  ReusePenaltyPolicy& policy, ReuseRecognitionWork* work) {
  if (analysis.AccumulatorRoots().empty() || analysis.HasEarlyExit() ||
      analysis.ExceedsDirectionalControlDepth()) {
    return;
  }
  PriceExposedDrains(plan, analysis, policy);
  RecognizeStagedDrains(plan, analysis, policy, work);
  constexpr size_t kPairLimit = 128;
  std::vector<size_t> stores;
  std::vector<size_t> mads;
  for (const auto& [interval, root] : analysis.AccumulatorRoots()) {
    if (root.unsupported || analysis.Summaries()[interval].unsupported_accesses ||
        IsExternalRoot(plan, interval, analysis)) {
      continue;
    }
    if (root.terminal_fix) {
      if (stores.size() <= kPairLimit) stores.push_back(interval);
    }
    if (root.first_mad && root.first_mad->mode != AccumulatorMode::Accumulate &&
        root.first_mad->bytes.Contains({0, plan.intervals[interval].size})) {
      if (mads.size() <= kPairLimit) mads.push_back(interval);
    }
  }
  // Admit the whole supplemental candidate set or none. The cap must not
  // depend on enumeration order, accepted legacy edges or diagnostic scope.
  if (stores.size() * mads.size() > kPairLimit) {
    if (work) ++work->bounded_analysis_fallbacks;
    return;
  }
  for (const size_t prior : stores) {
    for (const size_t following : mads) {
      if (!HasStrictForwardGap(plan, prior, following) || !policy.Eligible({prior, following})) continue;
      if (work) {
        ++work->candidate_pairs;
        ++work->endpoint_tests;
      }
      const auto handoff = AnalyzeAccumulatorHandoff(prior, following, plan, analysis, callee, caller_storage,
                                                     AccumulatorQuery::Placement);
      if (!handoff) continue;
      if (const auto window = handoff->Window()) {
        const HandoffEvent event{handoff->store, handoff->mad, prior, IterationRelation::Forward,
                                 std::nullopt,   window};
        policy.Submit({prior, following}, {ReusePenaltyOrigin::AccumulatorFix, {event}});
      }
    }
  }
}

}  // namespace pypto::ir::dsa_adapter::reuse_access
