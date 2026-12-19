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

#include "src/ir/transforms/auto_layout/problem.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/ir/transforms/auto_layout/search.h"
#include "src/ir/transforms/auto_layout/solver.h"

namespace pypto::ir::auto_layout::detail {

namespace {

bool ValidCost(double cost) { return std::isfinite(cost) && cost >= 0; }

SolveError IndexValue(const Value& value, double penalty, IndexedProblem::ValueInfo& info) {
  const size_t n = value.boundary_counts.size();
  if (n > 64) return SolveError::LayoutLimit;
  if (!n || value.default_source >= n || value.conversion_costs.size() != n * n ||
      (!value.forbidden_targets.empty() && value.forbidden_targets.size() != n)) {
    return SolveError::InvalidLayout;
  }
  const uint64_t valid = UINT64_MAX >> (64 - n);
  for (size_t i = 0; i < n; ++i) {
    if (value.boundary_counts[i] < 0 || value.conversion_costs[i * n + i] != 0) {
      return SolveError::InvalidLayout;
    }
    if (value.boundary_counts[i]) info.boundary_demand_mask |= uint64_t{1} << i;
    if (!value.forbidden_targets.empty() && (value.forbidden_targets[i] & ~valid)) {
      return SolveError::InvalidLayout;
    }
  }
  if (value.native_boundary & ~info.boundary_demand_mask) return SolveError::InvalidLayout;
  info.default_source_idx = value.default_source;
  info.boundary_counts.assign(value.boundary_counts.begin(), value.boundary_counts.end());
  info.incompatible_boundary_demand_mask = value.native_boundary;
  info.forbid_multi_rep = value.single_representation;
  info.unsupported_target_masks = value.forbidden_targets;
  info.conv_costs = value.conversion_costs;
  info.max_conversion_cost = value.native_boundary ? penalty : 0;
  for (double cost : info.conv_costs) {
    if (!ValidCost(cost)) return SolveError::InvalidCost;
    info.max_conversion_cost = std::max(info.max_conversion_cost, cost);
  }
  return SolveError::None;
}

// A factor has one reader per operation. Preserve multiplicities within that
// reader for incremental updates, even when a configuration repeats a value.
SolveError IndexOperation(OpId id, const Operation& op, IndexedProblem::OpInfo& out,
                          std::vector<IndexedProblem::ValueInfo>& values) {
  if (op.choices.size() > UINT16_MAX) return SolveError::ChoiceLimit;
  if (op.choices.empty() || op.output >= values.size() || values[op.output].producer_op) {
    return SolveError::InvalidOperation;
  }
  auto& output = values[op.output];
  output.producer_op = id;
  output.participants.push_back(id);
  out.output_value = op.output;
  std::unordered_map<ValueId, size_t> slots;
  std::vector<uint64_t> single_layouts;
  for (const auto& choice : op.choices) {
    if (!ValidCost(choice.cost)) return SolveError::InvalidCost;
    if (choice.output_layout >= output.boundary_counts.size()) return SolveError::InvalidLayout;
    const bool first = out.config_uses.empty();
    auto& uses = out.config_uses.emplace_back(slots.size());
    for (const auto& request : choice.inputs) {
      const ValueId v = request.value;
      if (v >= values.size()) return SolveError::InvalidOperation;
      auto& value = values[v];
      if (request.layout >= value.boundary_counts.size()) return SolveError::InvalidLayout;
      auto [it, inserted] = slots.try_emplace(v, slots.size());
      if (inserted) {
        if (!first) return SolveError::InvalidOperation;
        uses.emplace_back();
        single_layouts.push_back(0);
        value.participants.push_back(id);
        value.consumers.push_back({id, it->second});
      }
      auto& use = uses[it->second];
      value.has_repeated_operand |= use.demand_mask != 0;
      use.value_id = v;
      const uint64_t bit = uint64_t{1} << request.layout;
      use.demand_mask |= bit;
      if (request.native) {
        use.incompatible_mask |= bit;
        value.has_incompatible_readers = true;
      }
      auto pos = std::find_if(use.layout_counts.begin(), use.layout_counts.end(),
                              [&](auto pair) { return pair.first == request.layout; });
      if (pos == use.layout_counts.end()) {
        use.layout_counts.emplace_back(request.layout, 1);
      } else {
        ++pos->second;
      }
    }
    for (size_t i = 0; i < uses.size(); ++i) {
      if (!uses[i].demand_mask) return SolveError::InvalidOperation;
      if (uses[i].layout_counts.size() == 1) single_layouts[i] |= uses[i].demand_mask;
    }
    out.costs.push_back(choice.cost);
    out.output_layout_indices.push_back(choice.output_layout);
    out.incompatible_configs.push_back(choice.incompatible);
  }
  for (const auto& [v, slot] : slots) values[v].common_consumer_layouts &= single_layouts[slot];
  return SolveError::None;
}

}  // namespace

SolveError IndexedProblem::Build(const Problem& input) {
  if (!ValidCost(input.penalty)) return SolveError::InvalidCost;
  if (input.values.size() > UINT32_MAX || input.operations.size() > UINT32_MAX) {
    return SolveError::InvalidOperation;
  }
  penalty_ = input.penalty;
  values_.assign(input.values.size(), {});
  ops_.assign(input.operations.size(), {});
  topo_order_.clear();
  for (ValueId v = 0; v < NumValues(); ++v) {
    auto err = IndexValue(input.values[v], penalty_, values_[v]);
    if (err != SolveError::None) return err;
  }
  for (OpId id = 0; id < NumOps(); ++id) {
    auto err = IndexOperation(id, input.operations[id], ops_[id], values_);
    if (err != SolveError::None) return err;
  }

  // One result per operation and one edge per distinct input. A min-heap
  // preserves the reference tie order for independent producers.
  std::vector<size_t> degree(NumOps());
  for (auto& value : values_) {
    if (value.has_incompatible_readers) {
      value.max_conversion_cost = std::max(value.max_conversion_cost, penalty_);
    }
    if (value.producer_op) {
      for (const auto& consumer : value.consumers) ++degree[consumer.op_id];
    }
  }
  std::priority_queue<OpId, std::vector<OpId>, std::greater<>> ready;
  for (OpId id = 0; id < NumOps(); ++id) {
    if (!degree[id]) ready.push(id);
  }
  while (!ready.empty()) {
    const auto id = ready.top();
    ready.pop();
    topo_order_.push_back(id);
    for (const auto& consumer : values_[ops_[id].output_value].consumers) {
      if (--degree[consumer.op_id] == 0) ready.push(consumer.op_id);
    }
  }
  return topo_order_.size() == NumOps() ? SolveError::None : SolveError::Cycle;
}

IncrementalState::IncrementalState(const IndexedProblem& problem, std::vector<uint16_t> choices)
    : problem_(problem), choices_(std::move(choices)) {
  const size_t num_vals = problem_.NumValues();
  const size_t num_ops = problem_.NumOps();
  sources_.resize(num_vals);
  demand_masks_.resize(num_vals);
  counts_.resize(num_vals);
  incompatible_demand_masks_.resize(num_vals);
  incompatible_counts_.resize(num_vals);

  for (ValueId v = 0; v < num_vals; ++v) {
    const auto& v_info = problem_.Values()[v];
    sources_[v] = v_info.default_source_idx;
    demand_masks_[v] = v_info.boundary_demand_mask;
    counts_[v] = v_info.boundary_counts;
    incompatible_demand_masks_[v] = v_info.incompatible_boundary_demand_mask;
    if (v_info.has_incompatible_readers || v_info.incompatible_boundary_demand_mask != 0) {
      incompatible_counts_[v].assign(v_info.boundary_counts.size(), 0);
      for (auto bits = v_info.incompatible_boundary_demand_mask; bits; bits &= bits - 1) {
        incompatible_counts_[v][__builtin_ctzll(bits)] = 1;
      }
    }
  }

  for (OpId u = 0; u < num_ops; ++u) {
    const auto& op = problem_.Ops()[u];
    const uint16_t q = choices_[u];
    sources_[op.output_value] = op.output_layout_indices[q];
    for (const auto& use : op.config_uses[q]) {
      const ValueId v = use.value_id;
      demand_masks_[v] |= use.demand_mask;
      for (const auto& [lay_idx, cnt] : use.layout_counts) {
        counts_[v][lay_idx] += cnt;
        if (use.incompatible_mask & (uint64_t{1} << lay_idx)) ++incompatible_counts_[v][lay_idx];
      }
      incompatible_demand_masks_[v] |= use.incompatible_mask;
    }
  }

  for (OpId u = 0; u < num_ops; ++u) {
    const auto& op = problem_.Ops()[u];
    cost_.Add(op.costs[choices_[u]]);
    cost_.violations += op.incompatible_configs[choices_[u]];
  }
  for (ValueId v = 0; v < num_vals; ++v) {
    AddFactorCostDelta(cost_, v, sources_[v], {}, sources_[v], Demands(v));
  }
}

void IncrementalState::CostSum::Add(double value) {
  const double next = sum + value;
  // Neumaier summation retains small terms while an unsupported layout penalty is active.
  correction += std::abs(sum) >= std::abs(value) ? (sum - next) + value : (value - next) + sum;
  sum = next;
}

void IncrementalState::CostSum::Replace(double before, double after) {
  if (before != after) {
    Add(-before);
    Add(after);
  }
}

void IncrementalState::AddFactorCostDelta(CostSum& cost, ValueId value, uint16_t old_source,
                                          LayoutDemands old_demands, uint16_t new_source,
                                          LayoutDemands new_demands) const {
  cost.violations +=
      FactorDelta(problem_.Values()[value], problem_.Penalty(), old_source, old_demands, new_source,
                  new_demands, [&](double before, double after) { cost.Replace(before, after); });
}

LayoutSearchScore IncrementalState::GainScore(OpId op_idx, uint16_t new_choice,
                                              std::optional<ValueId> omitted_factor) const {
  const auto& op = problem_.Ops()[op_idx];
  const uint16_t old_choice = choices_[op_idx];
  if (old_choice == new_choice) {
    return {};
  }
  CostSum delta;
  delta.Replace(op.costs[old_choice], op.costs[new_choice]);
  delta.violations += op.incompatible_configs[new_choice] - op.incompatible_configs[old_choice];

  const auto& old_uses = op.config_uses[old_choice];
  const auto& new_uses = op.config_uses[new_choice];

  // All configurations of one operation have the same factor scope. The
  // single-producer graph is acyclic, so the output factor is separate.
  for (size_t i = 0; i < old_uses.size(); ++i) {
    const auto& old_use = old_uses[i];
    const ValueId v = old_use.value_id;
    if (v == omitted_factor) continue;
    const auto old_demands = Demands(v);
    auto new_demands = old_demands;
    ForEachDemandDelta(old_use, new_uses[i], [&](uint16_t layout, int64_t count_delta) {
      SetDemandPresence(new_demands.layouts, layout, counts_[v][layout] + count_delta);
    });
    ForEachIncompatibleDelta(old_use, new_uses[i], [&](uint16_t layout, int64_t count_delta) {
      SetDemandPresence(new_demands.incompatible, layout, incompatible_counts_[v][layout] + count_delta);
    });
    AddFactorCostDelta(delta, v, sources_[v], old_demands, sources_[v], new_demands);
  }
  if (op.output_value != omitted_factor) {
    const auto demands = Demands(op.output_value);
    AddFactorCostDelta(delta, op.output_value, sources_[op.output_value], demands,
                       op.output_layout_indices[new_choice], demands);
  }

  return {-delta.violations, -delta.Value()};
}

void IncrementalState::Apply(OpId op_idx, uint16_t new_choice) {
  const uint16_t old_choice = choices_[op_idx];
  if (old_choice == new_choice) {
    return;
  }
  const auto& op = problem_.Ops()[op_idx];

  const auto& old_uses = op.config_uses[old_choice];
  const auto& new_uses = op.config_uses[new_choice];
  for (size_t i = 0; i < old_uses.size(); ++i) {
    const auto value = old_uses[i].value_id;
    const auto old_demands = Demands(value);
    const auto& use = old_uses[i];
    ForEachDemandDelta(use, new_uses[i], [&](uint16_t layout, int64_t delta) {
      SetDemandPresence(demand_masks_[value], layout, counts_[value][layout] += delta);
    });
    ForEachIncompatibleDelta(use, new_uses[i], [&](uint16_t layout, int64_t delta) {
      SetDemandPresence(incompatible_demand_masks_[value], layout,
                        incompatible_counts_[value][layout] += delta);
    });
    CommitFactor(value, old_demands, sources_[value]);
  }

  CommitFactor(op.output_value, Demands(op.output_value), op.output_layout_indices[new_choice]);
  cost_.Replace(op.costs[old_choice], op.costs[new_choice]);
  cost_.violations += op.incompatible_configs[new_choice] - op.incompatible_configs[old_choice];
  choices_[op_idx] = new_choice;
}

IncrementalState::BlockEvaluation IncrementalState::EvaluateBlock(
    const std::vector<ChoiceChange>& choices) const {
  // Keep factors in first-touch order so floating-point summation follows a
  // deterministic order. Each factor sees every consumer and source change.
  BlockEvaluation evaluation;
  auto& factors = evaluation.factors;
  std::unordered_map<ValueId, size_t> factor_positions;
  const auto get_factor = [&](ValueId value) -> BlockEvaluation::Factor& {
    auto [it, inserted] = factor_positions.try_emplace(value, factors.size());
    if (inserted) {
      factors.push_back({value, sources_[value], counts_[value], incompatible_counts_[value], {}});
    }
    return factors[it->second];
  };

  CostSum delta;
  for (const auto& [op_idx, new_choice] : choices) {
    const auto& op = problem_.Ops()[op_idx];
    const auto old_choice = choices_[op_idx];
    delta.Replace(op.costs[old_choice], op.costs[new_choice]);
    delta.violations += op.incompatible_configs[new_choice] - op.incompatible_configs[old_choice];
    const uint16_t new_source = op.output_layout_indices[new_choice];
    if (new_source != sources_[op.output_value]) get_factor(op.output_value).source = new_source;

    const auto& old_uses = op.config_uses[old_choice];
    const auto& new_uses = op.config_uses[new_choice];
    for (size_t i = 0; i < old_uses.size(); ++i) {
      ForEachDemandDelta(old_uses[i], new_uses[i], [&](uint16_t layout, int64_t count_delta) {
        auto& factor = get_factor(old_uses[i].value_id);
        factor.counts[layout] += count_delta;
      });
      ForEachIncompatibleDelta(old_uses[i], new_uses[i], [&](uint16_t layout, int64_t count_delta) {
        get_factor(old_uses[i].value_id).incompatible_counts[layout] += count_delta;
      });
    }
  }
  for (auto& factor : factors) {
    for (size_t layout = 0; layout < factor.counts.size(); ++layout) {
      if (factor.counts[layout] > 0) factor.demands.layouts |= uint64_t{1} << layout;
      if (!factor.incompatible_counts.empty() && factor.incompatible_counts[layout] > 0) {
        factor.demands.incompatible |= uint64_t{1} << layout;
      }
    }
    AddFactorCostDelta(delta, factor.value, sources_[factor.value], Demands(factor.value), factor.source,
                       factor.demands);
  }
  evaluation.gain = -delta.Value();
  evaluation.violation_reduction = -delta.violations;
  return evaluation;
}

void IncrementalState::ApplyBlock(const std::vector<ChoiceChange>& choices,
                                  const BlockEvaluation& evaluation) {
  for (const auto& factor : evaluation.factors) {
    const auto old_demands = Demands(factor.value);
    counts_[factor.value] = factor.counts;
    demand_masks_[factor.value] = factor.demands.layouts;
    incompatible_counts_[factor.value] = factor.incompatible_counts;
    incompatible_demand_masks_[factor.value] = factor.demands.incompatible;
    CommitFactor(factor.value, old_demands, factor.source);
  }
  for (const auto& [op_idx, new_choice] : choices) {
    const auto& op = problem_.Ops()[op_idx];
    cost_.Replace(op.costs[choices_[op_idx]], op.costs[new_choice]);
    cost_.violations += op.incompatible_configs[new_choice] - op.incompatible_configs[choices_[op_idx]];
    choices_[op_idx] = new_choice;
  }
}

void IncrementalState::CommitFactor(ValueId value, LayoutDemands old_demands, uint16_t new_source) {
  AddFactorCostDelta(cost_, value, sources_[value], old_demands, new_source, Demands(value));
  sources_[value] = new_source;
}

}  // namespace pypto::ir::auto_layout::detail
