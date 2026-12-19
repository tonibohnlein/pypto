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

#ifndef PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_SOLVER_H_
#define PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_SOLVER_H_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "src/ir/transforms/auto_layout/problem.h"

namespace pypto::ir::auto_layout {

enum class Algorithm { Auto, Treewidth, Greedy, GreedyFM };
enum class SolveError {
  None,
  InvalidLimits,
  InvalidCost,
  InvalidLayout,
  InvalidOperation,
  InvalidAssignment,
  LayoutLimit,
  ChoiceLimit,
  Cycle,
  ComponentLimit,
  TreewidthLimit,
  StateLimit,
  EvaluationLimit,
  Capacity,
  FixedCapacity,
  InvalidLifetime
};

/// Deterministic search limits, with costs expressed in modeled cycles.
struct LayoutSolverConfig {
  // Charge DP states and local candidate evaluations to a single budget.
  // Fixed operations and reusing an exact decision require no search.
  int64_t max_evaluations = 100000;
  int64_t max_greedy_sweeps = 100;
  int64_t max_treewidth = 8;
  int64_t max_bag_states = 100000;
  double tolerance = 1e-9;
  /// Auto/DP report full min-fill diagnostics for graphs of up to 256 operations.
  /// When the report is disabled or exceeds this limit, both reported widths are -1.
  bool collect_treewidth_stats = true;
};

/// Treewidth and DP state-space diagnostics for a problem.
struct TreewidthStats {
  int64_t num_values = 0;
  int64_t num_operations = 0;
  int64_t num_movable_operations = 0;
  int64_t dataflow_treewidth = 0;
  int64_t primal_treewidth = 0;
  int64_t active_primal_treewidth = 0;
  int64_t max_bag_size = 0;
  int64_t max_active_bag_size = 0;
  int64_t max_bag_domain_product = 0;
  int64_t total_dp_states = 0;
  std::vector<OpId> elimination_order;
  std::vector<std::vector<OpId>> bags;
};

/// Search accounting and structural treewidth metadata.
struct LayoutSolverStats {
  int64_t evaluated_moves = 0;
  int64_t moves_applied = 0;
  int64_t greedy_sweeps = 0;
  double initial_cost_cycles = 0.0;
  std::string termination_reason = "local_optimum";
  int64_t treewidth = 0;
  int64_t active_treewidth = 0;
};

/// Search orders writeback violations before the modeled cycle cost. A gain
/// uses the same fields for the reductions in each part of that cost.
struct LayoutSearchScore {
  int64_t violations = 0;
  double cycles = 0.0;
};

struct LayoutSolverResult {
  Assignment choices;
  LayoutSearchScore score;
  LayoutSolverStats stats;
  std::optional<TreewidthStats> treewidth_stats;
  SolveError error = SolveError::None;

  [[nodiscard]] bool Feasible() const { return error == SolveError::None && score.violations == 0; }
};

/// Strict treewidth reports limit failures. Auto solves components that fit
/// exactly and uses greedy plus FM for the rest. An initial assignment seeds
/// local search only. It cannot override DP choices or disable refinement.
[[nodiscard]] LayoutSolverResult Solve(const Problem& input, Algorithm algorithm = Algorithm::Auto,
                                       const LayoutSolverConfig& config = {},
                                       const std::optional<Assignment>& initial = std::nullopt);

}  // namespace pypto::ir::auto_layout

#endif  // PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_SOLVER_H_
