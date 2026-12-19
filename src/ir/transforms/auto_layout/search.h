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

#ifndef PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_SEARCH_H_
#define PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_SEARCH_H_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "src/ir/transforms/auto_layout/problem.h"
#include "src/ir/transforms/auto_layout/solver.h"

namespace pypto::ir::auto_layout::detail {

/// Layouts requested by selected readers, including the subset whose invocation
/// counts or producer implementation prevent them from using a converted copy.
struct LayoutDemands {
  uint64_t layouts = 0;
  uint64_t incompatible = 0;
};

/// Dense integer-indexed problem representation for fast DP and incremental search.
class IndexedProblem {
 public:
  struct ValueInfo {
    struct Consumer {
      OpId op_id;
      size_t input_slot;
    };

    std::optional<OpId> producer_op;
    std::vector<OpId> participants;
    /// One entry per consuming operation, even when it uses the value multiple times.
    std::vector<Consumer> consumers;
    /// Layouts that every consumer can request for all its occurrences of this value.
    uint64_t common_consumer_layouts = UINT64_MAX;
    uint16_t default_source_idx = 0;
    uint64_t boundary_demand_mask = 0;
    std::vector<int64_t> boundary_counts;
    /// Flat `[src_idx * num_layouts + dst_idx]` precomputed conversion costs.
    std::vector<double> conv_costs;
    double max_conversion_cost = 0.0;
    uint64_t incompatible_boundary_demand_mask = 0;
    bool has_incompatible_readers = false;
    bool forbid_multi_rep = false;
    /// Per-source masks of layout pairs that writeback cannot materialize.
    std::vector<uint64_t> unsupported_target_masks;
    bool has_repeated_operand = false;
  };

  struct OpConfigUse {
    ValueId value_id = 0;
    uint64_t demand_mask = 0;
    uint64_t incompatible_mask = 0;
    /// Parallel `(local_layout_idx, count)` pairs for incremental reference counting.
    std::vector<std::pair<uint16_t, int64_t>> layout_counts;
  };

  struct OpInfo {
    ValueId output_value = 0;
    std::vector<double> costs;
    std::vector<bool> incompatible_configs;
    std::vector<uint16_t> output_layout_indices;
    /// One entry per distinct input value, in the same order for every configuration.
    std::vector<std::vector<OpConfigUse>> config_uses;
  };

  [[nodiscard]] SolveError Build(const Problem& input);
  [[nodiscard]] bool Contains(const Assignment& choices) const {
    if (choices.size() != ops_.size()) return false;
    for (size_t i = 0; i < choices.size(); ++i) {
      if (choices[i] >= ops_[i].costs.size()) return false;
    }
    return true;
  }

  [[nodiscard]] double Penalty() const { return penalty_; }
  [[nodiscard]] size_t NumValues() const { return values_.size(); }
  [[nodiscard]] size_t NumOps() const { return ops_.size(); }
  [[nodiscard]] const std::vector<ValueInfo>& Values() const { return values_; }
  [[nodiscard]] const std::vector<OpInfo>& Ops() const { return ops_; }
  [[nodiscard]] const std::vector<OpId>& TopoOrder() const { return topo_order_; }

 private:
  double penalty_ = 0;
  std::vector<ValueInfo> values_;
  std::vector<OpInfo> ops_;
  std::vector<OpId> topo_order_;
};
/// Demand counts and conversion terms for incremental move evaluation.
class IncrementalState {
 public:
  using ChoiceChange = std::pair<OpId, uint16_t>;

  struct BlockEvaluation {
    struct Factor {
      ValueId value;
      uint16_t source;
      std::vector<int64_t> counts;
      std::vector<int64_t> incompatible_counts;
      LayoutDemands demands;
    };

    double gain = 0.0;
    int64_t violation_reduction = 0;
    std::vector<Factor> factors;
  };

  /// The index must outlive this search state.
  IncrementalState(const IndexedProblem& problem, std::vector<uint16_t> choices);
  IncrementalState(const IndexedProblem&&, std::vector<uint16_t>) = delete;

  /// Omit a factor when ranking choices within a fan-out move with a prescribed input layout.
  [[nodiscard]] LayoutSearchScore GainScore(OpId op_idx, uint16_t new_choice,
                                            std::optional<ValueId> omitted_factor = std::nullopt) const;
  void Apply(OpId op_idx, uint16_t new_choice);
  /// Stage the net changes from distinct operations without changing the current assignment.
  [[nodiscard]] BlockEvaluation EvaluateBlock(const std::vector<ChoiceChange>& choices) const;
  /// Apply a staged evaluation while its operation choices and factors are still current.
  void ApplyBlock(const std::vector<ChoiceChange>& choices, const BlockEvaluation& evaluation);

  [[nodiscard]] double Cost() const { return cost_.Value(); }
  [[nodiscard]] LayoutSearchScore SearchCost() const { return {cost_.violations, Cost()}; }
  [[nodiscard]] const std::vector<uint16_t>& Choices() const { return choices_; }
  [[nodiscard]] const std::vector<uint16_t>& Sources() const { return sources_; }
  [[nodiscard]] const std::vector<std::vector<int64_t>>& Counts() const { return counts_; }
  [[nodiscard]] const std::vector<int64_t>& IncompatibleCounts(ValueId value) const {
    return incompatible_counts_[value];
  }
  [[nodiscard]] LayoutDemands Demands(ValueId value) const {
    return {demand_masks_[value], incompatible_demand_masks_[value]};
  }
  [[nodiscard]] const IndexedProblem& Problem() const { return problem_; }

 private:
  struct CostSum {
    void Add(double value);
    void Replace(double before, double after);
    [[nodiscard]] double Value() const { return sum + correction; }

    double sum = 0.0;
    double correction = 0.0;
    int64_t violations = 0;
  };

  void AddFactorCostDelta(CostSum& cost, ValueId value, uint16_t old_source, LayoutDemands old_demands,
                          uint16_t new_source, LayoutDemands new_demands) const;
  void CommitFactor(ValueId value, LayoutDemands old_demands, uint16_t new_source);

  const IndexedProblem& problem_;
  std::vector<uint16_t> choices_;
  std::vector<uint16_t> sources_;
  std::vector<uint64_t> demand_masks_;
  std::vector<std::vector<int64_t>> counts_;
  std::vector<uint64_t> incompatible_demand_masks_;
  // Allocated only for values with readers or a boundary demand that cannot share a copy.
  std::vector<std::vector<int64_t>> incompatible_counts_;
  CostSum cost_;
};

struct MinFillResult {
  std::vector<OpId> elim_order;
  std::vector<std::vector<OpId>> bags;
  std::vector<std::optional<size_t>> parents;
  int64_t treewidth = 0;
  int64_t max_bag_states = 0;
  // An empty count represents overflow, which cannot fit any evaluation budget.
  std::optional<int64_t> total_states = 0;

  [[nodiscard]] bool FitsEvaluationBudget(int64_t remaining) const {
    return total_states && *total_states <= remaining;
  }
};

struct ActiveDecomposition {
  std::vector<MinFillResult> component_decomps;
  std::vector<std::vector<OpId>> components;
  std::vector<std::vector<ValueId>> component_factors;
};

// FM needs connected components only. DP additionally computes elimination
// orders and writes the selected choices for components it solves exactly.
ActiveDecomposition FindComponents(const IndexedProblem& problem);
SolveError SolveTreewidth(const IndexedProblem& problem, const LayoutSolverConfig& config, bool strict,
                          ActiveDecomposition& graph, std::vector<size_t>& fallback,
                          LayoutSolverResult& result);

inline constexpr LayoutSearchScore kWorstCost{std::numeric_limits<int64_t>::max(),
                                              std::numeric_limits<double>::infinity()};

inline bool BetterCost(LayoutSearchScore lhs, LayoutSearchScore rhs, double tolerance) {
  if (lhs.violations != rhs.violations) return lhs.violations < rhs.violations;
  return lhs.cycles < rhs.cycles - tolerance;
}

inline bool HasMultipleRepresentations(uint64_t mask) { return (mask & (mask - 1)) != 0; }

inline void AddDemand(LayoutDemands& demands, const IndexedProblem::OpConfigUse& use) {
  demands.layouts |= use.demand_mask;
  demands.incompatible |= use.incompatible_mask;
}

inline void SetDemandPresence(uint64_t& mask, uint16_t layout, int64_t count) {
  const uint64_t bit = uint64_t{1} << layout;
  if (count > 0) {
    mask |= bit;
  } else {
    mask &= ~bit;
  }
}

inline uint64_t IncompatibleConversions(uint16_t source, LayoutDemands demands) {
  return demands.incompatible & ~(uint64_t{1} << source);
}

inline int64_t FactorViolations(const IndexedProblem::ValueInfo& value, uint16_t source,
                                LayoutDemands demands) {
  const int64_t multiple = value.forbid_multi_rep && HasMultipleRepresentations(demands.layouts);
  uint64_t unsupported = IncompatibleConversions(source, demands);
  if (!value.unsupported_target_masks.empty()) {
    unsupported |= demands.layouts & value.unsupported_target_masks[source];
  }
  return multiple + __builtin_popcountll(unsupported);
}

inline double FactorConversionCost(const IndexedProblem::ValueInfo& value, uint16_t source, uint16_t target,
                                   uint64_t incompatible, double penalty) {
  if (((incompatible >> target) & 1) != 0 && source != target) return penalty;
  return value.conv_costs[static_cast<size_t>(source) * value.boundary_counts.size() + target];
}

// One objective for DP, topological seeding and incremental moves. An empty
// old demand set gives the full factor score. Report individual replacements
// so incremental accumulation can retain small terms across large penalties.
template <typename Replace>
int64_t FactorDelta(const IndexedProblem::ValueInfo& value, double penalty, uint16_t old_source,
                    LayoutDemands before, uint16_t source, LayoutDemands after, Replace replace) {
  uint64_t changed = old_source == source
                         ? (before.layouts ^ after.layouts) | (before.incompatible ^ after.incompatible)
                         : before.layouts | after.layouts;
  if (!changed) return 0;
  if (value.forbid_multi_rep) {
    replace(HasMultipleRepresentations(before.layouts) ? penalty : 0.0,
            HasMultipleRepresentations(after.layouts) ? penalty : 0.0);
  }
  for (; changed; changed &= changed - 1) {
    const auto target = static_cast<uint16_t>(__builtin_ctzll(changed));
    const uint64_t bit = uint64_t{1} << target;
    replace((before.layouts & bit)
                ? FactorConversionCost(value, old_source, target, before.incompatible, penalty)
                : 0.0,
            (after.layouts & bit) ? FactorConversionCost(value, source, target, after.incompatible, penalty)
                                  : 0.0);
  }
  return FactorViolations(value, source, after) - FactorViolations(value, old_source, before);
}

inline void AddFactorScore(LayoutSearchScore& score, const IndexedProblem::ValueInfo& value, double penalty,
                           uint16_t source, LayoutDemands demands, LayoutDemands before = {}) {
  score.violations += FactorDelta(value, penalty, source, before, source, demands,
                                  [&](double old_cost, double cost) { score.cycles += cost - old_cost; });
}

// Report only net changes so the frontier invalidates scores only for affected factors.
template <typename Visit>
void ForEachDemandDelta(const IndexedProblem::OpConfigUse& old_use,
                        const IndexedProblem::OpConfigUse& new_use, Visit visit) {
  const auto find_count = [](const auto& use, uint16_t layout) {
    for (const auto& [index, count] : use.layout_counts) {
      if (index == layout) return count;
    }
    return int64_t{0};
  };
  for (const auto& [layout, old_count] : old_use.layout_counts) {
    const auto delta = find_count(new_use, layout) - old_count;
    if (delta != 0) visit(layout, delta);
  }
  for (const auto& [layout, new_count] : new_use.layout_counts) {
    if ((old_use.demand_mask & (uint64_t{1} << layout)) == 0) visit(layout, new_count);
  }
}

// Each reader config contributes one exact-source requirement per layout,
// independently of ordinary demand counts (which can include repeated operands).
template <typename Visit>
void ForEachIncompatibleDelta(const IndexedProblem::OpConfigUse& old_use,
                              const IndexedProblem::OpConfigUse& new_use, Visit visit) {
  for (uint64_t changed = old_use.incompatible_mask ^ new_use.incompatible_mask; changed;
       changed &= changed - 1) {
    const auto layout = static_cast<uint16_t>(__builtin_ctzll(changed));
    visit(layout, (new_use.incompatible_mask & (uint64_t{1} << layout)) ? 1 : -1);
  }
}

void GreedyRefineOps(IncrementalState& state, const std::vector<OpId>& ops, const LayoutSolverConfig& config,
                     LayoutSolverStats& stats);
void GreedyIncumbentAndFM(IncrementalState& state, const ActiveDecomposition& graph,
                          const std::vector<size_t>& components, const LayoutSolverConfig& config,
                          LayoutSolverStats& stats);

}  // namespace pypto::ir::auto_layout::detail

#endif  // PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_SEARCH_H_
