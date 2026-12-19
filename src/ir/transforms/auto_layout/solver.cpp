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

#include "src/ir/transforms/auto_layout/solver.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

#include "src/ir/transforms/auto_layout/problem.h"
#include "src/ir/transforms/auto_layout/search.h"

namespace pypto::ir::auto_layout {

namespace detail {
namespace {

// Propagate fixed choices in topological order but spend the budget only on
// unresolved operations. For values restricted to a single representation,
// include fixed readers up front so their demands constrain earlier choices.
void TopologicalSeed(const IndexedProblem& problem, const LayoutSolverConfig& config,
                     const std::vector<bool>& unresolved, Assignment& choices, LayoutSolverStats& stats) {
  const size_t num_vals = problem.NumValues();
  std::vector<uint16_t> produced(num_vals);
  std::vector<LayoutDemands> requested(num_vals);
  for (ValueId v = 0; v < num_vals; ++v) {
    const auto& value = problem.Values()[v];
    produced[v] = value.default_source_idx;
    requested[v] = {value.boundary_demand_mask, value.incompatible_boundary_demand_mask};
  }

  for (const auto& op : problem.Ops()) {
    if (op.costs.size() != 1) continue;
    for (const auto& use : op.config_uses.front()) {
      if (problem.Values()[use.value_id].forbid_multi_rep) AddDemand(requested[use.value_id], use);
    }
  }

  for (OpId op_idx : problem.TopoOrder()) {
    const auto& op = problem.Ops()[op_idx];
    auto& choice = choices[op_idx];
    if (unresolved[op_idx]) {
      LayoutSearchScore best_cost = kWorstCost;
      const auto& out_info = problem.Values()[op.output_value];
      const double penalty = problem.Penalty();
      for (uint16_t q = 0; q < static_cast<uint16_t>(op.costs.size()); ++q) {
        if (stats.evaluated_moves >= config.max_evaluations) {
          stats.termination_reason = "evaluation_budget";
          return;
        }
        ++stats.evaluated_moves;
        LayoutSearchScore cost{op.incompatible_configs[q], op.costs[q]};
        const uint16_t out_lay = op.output_layout_indices[q];
        AddFactorScore(cost, out_info, penalty, out_lay, requested[op.output_value]);
        for (const auto& use : op.config_uses[q]) {
          const ValueId v = use.value_id;
          const auto& v_info = problem.Values()[v];
          const uint16_t src_idx = produced[v];
          const auto old_demands = requested[v];
          auto new_demands = old_demands;
          AddDemand(new_demands, use);
          AddFactorScore(cost, v_info, penalty, src_idx, new_demands, old_demands);
        }
        if (BetterCost(cost, best_cost, config.tolerance)) {
          best_cost = cost;
          choice = q;
        }
      }
    }
    produced[op.output_value] = op.output_layout_indices[choice];
    for (const auto& use : op.config_uses[choice]) AddDemand(requested[use.value_id], use);
  }
}

LayoutSolverResult Search(const IndexedProblem& problem, Algorithm algorithm,
                          const LayoutSolverConfig& config, const std::optional<Assignment>& initial) {
  LayoutSolverResult result;
  auto& stats = result.stats;
  const bool use_dp = algorithm == Algorithm::Treewidth || algorithm == Algorithm::Auto;
  ActiveDecomposition graph;
  std::vector<size_t> fallback;
  if (use_dp) {
    result.error =
        SolveTreewidth(problem, config, algorithm == Algorithm::Treewidth, graph, fallback, result);
    if (result.error != SolveError::None) return result;
    if (fallback.empty()) {
      result.score = IncrementalState(problem, result.choices).SearchCost();
      stats.initial_cost_cycles = result.score.cycles;
      stats.termination_reason = "optimal";
      return result;
    }
  } else if (algorithm == Algorithm::GreedyFM) {
    graph = FindComponents(problem);
    fallback.resize(graph.components.size());
    std::iota(fallback.begin(), fallback.end(), 0);
  }

  // Exact and fixed choices survive both a caller-supplied seed and a
  // budget-limited seed. Only active local-search variables may be replaced.
  if (!use_dp) result.choices.resize(problem.NumOps());
  std::vector<bool> unresolved(problem.NumOps(), false);
  if (algorithm == Algorithm::Greedy) {
    for (OpId u : problem.TopoOrder()) unresolved[u] = problem.Ops()[u].costs.size() > 1;
  } else {
    for (size_t c : fallback) {
      for (OpId u : graph.components[c]) unresolved[u] = true;
    }
  }
  if (initial) {
    for (OpId u : problem.TopoOrder()) {
      if (unresolved[u]) result.choices[u] = (*initial)[u];
    }
  } else {
    TopologicalSeed(problem, config, unresolved, result.choices, stats);
  }
  IncrementalState state(problem, std::move(result.choices));
  stats.initial_cost_cycles = state.Cost();
  if (stats.termination_reason != "evaluation_budget") {
    if (algorithm == Algorithm::Greedy) {
      GreedyRefineOps(state, problem.TopoOrder(), config, stats);
    } else {
      GreedyIncumbentAndFM(state, graph, fallback, config, stats);
    }
  }
  result.choices = state.Choices();
  result.score = state.SearchCost();
  return result;
}
}  // namespace
}  // namespace detail

LayoutSolverResult Solve(const Problem& input, Algorithm algorithm, const LayoutSolverConfig& config,
                         const std::optional<Assignment>& initial) {
  LayoutSolverResult result;
  if (config.max_evaluations < 1 || config.max_greedy_sweeps < 1 || config.max_treewidth < 0 ||
      config.max_bag_states < 1 || !std::isfinite(config.tolerance) || config.tolerance < 0) {
    result.error = SolveError::InvalidLimits;
    return result;
  }
  detail::IndexedProblem problem;
  result.error = problem.Build(input);
  if (result.error != SolveError::None) return result;
  if (initial && !problem.Contains(*initial)) {
    result.error = SolveError::InvalidAssignment;
    return result;
  }
  result = detail::Search(problem, algorithm, config, initial);
  if (!std::isfinite(result.score.cycles)) result.error = SolveError::InvalidCost;
  return result;
}

}  // namespace pypto::ir::auto_layout
