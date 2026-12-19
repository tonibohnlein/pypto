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
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/ir/transforms/auto_layout/problem.h"
#include "src/ir/transforms/auto_layout/search.h"
#include "src/ir/transforms/auto_layout/solver.h"

namespace pypto::ir::auto_layout::detail {

namespace {

// Min-fill works on at most 256 movable operations per component. The
// exact DP scales with the product of choice counts in each bag. Check
// width, state and evaluation budgets before allocating separator tables.
struct MinFillKey {
  int fill = 0;
  int degree = 0;
  OpId original_id = 0;

  bool operator<(const MinFillKey& other) const {
    return std::tie(fill, degree, original_id) < std::tie(other.fill, other.degree, other.original_id);
  }
};

// Bound each dense elimination independently. Apply the same cap before
// collecting whole-graph diagnostics, including their primal clique edges.
constexpr size_t kMaxMinFillOps = 256;

template <typename AddEdge>
void AddCliqueEdges(const std::vector<OpId>& scope, const AddEdge& add_edge) {
  for (size_t i = 0; i < scope.size(); ++i) {
    for (size_t j = i + 1; j < scope.size(); ++j) {
      add_edge(scope[i], scope[j]);
    }
  }
}

template <typename VisitEdges>
MinFillResult MinFillDecomposition(const std::vector<OpId>& vertices, VisitEdges visit_edges) {
  MinFillResult result;
  if (vertices.empty()) {
    return result;
  }

  std::vector<OpId> sorted_verts = vertices;
  std::sort(sorted_verts.begin(), sorted_verts.end());
  sorted_verts.erase(std::unique(sorted_verts.begin(), sorted_verts.end()), sorted_verts.end());

  const size_t n = sorted_verts.size();
  std::unordered_map<OpId, size_t> local_of;
  local_of.reserve(n * 2);
  for (size_t i = 0; i < n; ++i) {
    local_of.emplace(sorted_verts[i], i);
  }

  // Fill the bounded adjacency matrix directly. Multiple values can connect
  // the same operators without creating duplicate entries in an edge list.
  std::vector<std::bitset<kMaxMinFillOps>> adj(n);
  visit_edges([&](OpId u, OpId v) {
    const auto local_u = local_of.at(u);
    const auto local_v = local_of.at(v);
    adj[local_u].set(local_v);
    adj[local_v].set(local_u);
  });

  auto compute_key = [&](size_t v) -> MinFillKey {
    const auto& nb = adj[v];
    const int deg = static_cast<int>(nb.count());
    int fill2 = 0;
    // Each missing edge between neighbors is counted from both ends.
    for (size_t u = 0; u < n; ++u) {
      if (nb[u]) fill2 += static_cast<int>((nb & ~adj[u]).count()) - 1;
    }
    return MinFillKey{fill2 >> 1, deg, sorted_verts[v]};
  };

  std::vector<bool> alive(n, true);
  std::vector<MinFillKey> keys(n);
  for (size_t i = 0; i < n; ++i) {
    keys[i] = compute_key(i);
  }

  result.elim_order.reserve(n);
  result.bags.reserve(n);
  std::vector<size_t> step_of(n, 0);

  for (size_t step = 0; step < n; ++step) {
    size_t best_local = n;
    for (size_t i = 0; i < n; ++i) {
      if (!alive[i]) {
        continue;
      }
      if (best_local == n || keys[i] < keys[best_local]) {
        best_local = i;
      }
    }

    const auto neighbors = adj[best_local];
    std::vector<OpId> bag{sorted_verts[best_local]};
    bag.reserve(neighbors.count() + 1);

    // Eliminate the vertex, complete its neighborhood into a clique and
    // refresh only vertices whose degree or missing-edge count can change.
    auto dirty = neighbors;
    for (size_t u = 0; u < n; ++u) {
      if (!neighbors[u]) continue;
      bag.push_back(sorted_verts[u]);
      adj[u] |= neighbors;
      adj[u].reset(u).reset(best_local);
      dirty |= adj[u];
    }
    alive[best_local] = false;
    for (size_t w = 0; w < n; ++w) {
      if (dirty[w] && alive[w]) keys[w] = compute_key(w);
    }

    step_of[best_local] = step;
    result.elim_order.push_back(sorted_verts[best_local]);
    result.bags.push_back(std::move(bag));
  }

  result.parents.reserve(n);
  int64_t max_bag_len = 0;
  for (const auto& bag : result.bags) {
    max_bag_len = std::max(max_bag_len, static_cast<int64_t>(bag.size()));
    if (bag.size() <= 1) {
      result.parents.emplace_back(std::nullopt);
    } else {
      size_t min_step = n;
      for (size_t i = 1; i < bag.size(); ++i) {
        const size_t local_u = local_of[bag[i]];
        min_step = std::min(min_step, step_of[local_u]);
      }
      result.parents.emplace_back(min_step);
    }
  }
  result.treewidth = std::max<int64_t>(0, max_bag_len - 1);
  return result;
}

int64_t SaturatingAdd(int64_t a, int64_t b) {
  const auto limit = std::numeric_limits<int64_t>::max();
  return a > limit - b ? limit : a + b;
}

std::optional<int64_t> BagStates(const IndexedProblem& problem, const std::vector<OpId>& bag) {
  int64_t states = 1;
  for (OpId op : bag) {
    const auto domain = static_cast<int64_t>(problem.Ops()[op].costs.size());
    if (states > std::numeric_limits<int64_t>::max() / domain) return std::nullopt;
    states *= domain;
  }
  return states;
}

TreewidthStats ComputeProblemTreewidthInternal(const IndexedProblem& problem,
                                               const ActiveDecomposition& decomp) {
  const size_t num_ops = problem.NumOps();
  std::vector<OpId> all_ops(num_ops);
  std::iota(all_ops.begin(), all_ops.end(), 0);
  const auto df_res = MinFillDecomposition(all_ops, [&](const auto& add_edge) {
    for (const auto& value : problem.Values()) {
      if (!value.producer_op) continue;
      const OpId producer = *value.producer_op;
      for (OpId user : value.participants) {
        if (user != producer) add_edge(producer, user);
      }
    }
  });
  auto primal_res = MinFillDecomposition(all_ops, [&](const auto& add_edge) {
    for (const auto& value : problem.Values()) AddCliqueEdges(value.participants, add_edge);
  });

  int64_t max_bag_size = 0;
  for (const auto& bag : primal_res.bags) {
    max_bag_size = std::max(max_bag_size, static_cast<int64_t>(bag.size()));
  }
  TreewidthStats stats;
  stats.num_values = static_cast<int64_t>(problem.NumValues());
  stats.num_operations = static_cast<int64_t>(num_ops);
  stats.dataflow_treewidth = df_res.treewidth;
  stats.primal_treewidth = primal_res.treewidth;
  stats.max_bag_size = max_bag_size;
  for (const auto& dec : decomp.component_decomps) {
    stats.num_movable_operations += static_cast<int64_t>(dec.bags.size());
    stats.active_primal_treewidth = std::max(stats.active_primal_treewidth, dec.treewidth);
    stats.max_active_bag_size = std::max(stats.max_active_bag_size, dec.treewidth + 1);
    stats.max_bag_domain_product = std::max(stats.max_bag_domain_product, dec.max_bag_states);
    stats.total_dp_states =
        SaturatingAdd(stats.total_dp_states, dec.total_states.value_or(std::numeric_limits<int64_t>::max()));
  }
  if (num_ops > 0 && decomp.components.empty()) {
    stats.max_bag_domain_product = 1;
    stats.total_dp_states = 1;
  }
  stats.elimination_order = std::move(primal_res.elim_order);
  stats.bags = std::move(primal_res.bags);
  return stats;
}

// Find components on the op/value incidence graph. A shared value connects its
// participants via one factor; expanding to pairwise edges here would be quadratic.
// nullopt requests just the components for FM, with no elimination ordering.
ActiveDecomposition ComputeActiveDecomposition(const IndexedProblem& problem,
                                               std::optional<int64_t> width_limit) {
  ActiveDecomposition out;
  std::vector<std::vector<ValueId>> factors_by_op(problem.NumOps());
  std::vector<std::vector<OpId>> scopes(problem.NumValues());
  for (ValueId v = 0; v < problem.NumValues(); ++v) {
    for (OpId u : problem.Values()[v].participants) {
      if (problem.Ops()[u].costs.size() > 1) {
        scopes[v].push_back(u);
        factors_by_op[u].push_back(v);
      }
    }
  }

  std::vector<bool> seen_op(problem.NumOps(), false);
  std::vector<bool> seen_value(problem.NumValues(), false);
  for (OpId start = 0; start < problem.NumOps(); ++start) {
    if (seen_op[start] || problem.Ops()[start].costs.size() <= 1) continue;
    auto& ops = out.components.emplace_back();
    ops.push_back(start);
    seen_op[start] = true;
    auto& factors = out.component_factors.emplace_back();
    int64_t lower_bound = 0;
    for (size_t i = 0; i < ops.size(); ++i) {
      for (ValueId v : factors_by_op[ops[i]]) {
        if (seen_value[v]) continue;
        seen_value[v] = true;
        factors.push_back(v);
        lower_bound = std::max(lower_bound, static_cast<int64_t>(scopes[v].size()) - 1);
        for (OpId u : scopes[v]) {
          if (!seen_op[u]) {
            seen_op[u] = true;
            ops.push_back(u);
          }
        }
      }
    }
    std::sort(ops.begin(), ops.end());
    auto& dec = out.component_decomps.emplace_back();
    // Each factor induces a clique. This bound suffices to reject DP without
    // building the clique or running min-fill on this component.
    dec.treewidth = lower_bound;
    if (!width_limit || ops.size() > kMaxMinFillOps || lower_bound > *width_limit) continue;
    dec = MinFillDecomposition(ops, [&](const auto& add_edge) {
      for (ValueId v : factors) AddCliqueEdges(scopes[v], add_edge);
    });
    for (const auto& bag : dec.bags) {
      const auto states = BagStates(problem, bag);
      constexpr auto max_states = std::numeric_limits<int64_t>::max();
      dec.max_bag_states = std::max(dec.max_bag_states, states.value_or(max_states));
      if (states && dec.total_states && *dec.total_states <= max_states - *states) {
        *dec.total_states += *states;
      } else {
        dec.total_states.reset();
      }
    }
  }
  return out;
}

/// Precomputed descriptor for one tensor factor assigned to a DP bag.
struct BagFactorDesc {
  ValueId value_id = 0;
  int prod_bag_pos = -1;  ///< -1 when producer is fixed/external; else index in bag.
  uint16_t fixed_source_idx = 0;
  LayoutDemands base_demands;
  struct ConsumerEntry {
    size_t bag_pos = 0;
    std::vector<LayoutDemands> demand_by_choice;
  };
  std::vector<ConsumerEntry> consumers;
};

/// Precomputed descriptor for one child bag message lookup.
struct ChildMessageDesc {
  size_t child_step = 0;
  size_t elim_stride = 0;
  std::vector<size_t> sep_strides;  ///< Aligned with parent bag's separator positions.
};

struct DPContext {
  std::vector<bool> is_movable;
  std::vector<LayoutDemands> base_demands;
  std::vector<uint16_t> base_source;
  std::vector<std::vector<std::pair<ValueId, size_t>>> comp_factors;
};

DPContext BuildDPContext(const IndexedProblem& problem, const ActiveDecomposition& decomp) {
  const size_t num_ops = problem.NumOps();
  const size_t num_vals = problem.NumValues();
  const size_t num_comps = decomp.component_decomps.size();
  DPContext ctx;
  ctx.is_movable.assign(num_ops, false);
  for (OpId u = 0; u < num_ops; ++u) {
    if (problem.Ops()[u].costs.size() > 1) {
      ctx.is_movable[u] = true;
    }
  }

  ctx.base_demands.resize(num_vals);
  ctx.base_source.assign(num_vals, 0);
  for (ValueId v = 0; v < num_vals; ++v) {
    const auto& info = problem.Values()[v];
    ctx.base_demands[v] = {info.boundary_demand_mask, info.incompatible_boundary_demand_mask};
    ctx.base_source[v] = info.default_source_idx;
  }
  for (OpId u = 0; u < num_ops; ++u) {
    if (ctx.is_movable[u]) {
      continue;
    }
    const auto& op = problem.Ops()[u];
    ctx.base_source[op.output_value] = op.output_layout_indices[0];
    for (const auto& use : op.config_uses[0]) {
      AddDemand(ctx.base_demands[use.value_id], use);
    }
  }

  std::vector<int> comp_of_op(num_ops, -1);
  std::vector<size_t> step_of_op(num_ops);
  for (size_t c = 0; c < num_comps; ++c) {
    const auto& dec = decomp.component_decomps[c];
    for (size_t s = 0; s < dec.elim_order.size(); ++s) {
      comp_of_op[dec.elim_order[s]] = static_cast<int>(c);
      step_of_op[dec.elim_order[s]] = s;
    }
  }

  // O(V + E) linear-time factor placement across all connected components.
  ctx.comp_factors.resize(num_comps);
  std::vector<size_t> comp_min_step(num_comps, std::numeric_limits<size_t>::max());
  std::vector<size_t> touched_comps;
  for (ValueId v = 0; v < num_vals; ++v) {
    touched_comps.clear();
    for (OpId p : problem.Values()[v].participants) {
      const int c = comp_of_op[p];
      if (c >= 0) {
        const size_t cu = static_cast<size_t>(c);
        if (comp_min_step[cu] == std::numeric_limits<size_t>::max()) {
          touched_comps.push_back(cu);
        }
        comp_min_step[cu] = std::min(comp_min_step[cu], step_of_op[p]);
      }
    }
    for (size_t cu : touched_comps) {
      ctx.comp_factors[cu].emplace_back(v, comp_min_step[cu]);
      comp_min_step[cu] = std::numeric_limits<size_t>::max();
    }
  }
  return ctx;
}

bool RunTreewidthDPOnSingleComponent(const IndexedProblem& problem, const ActiveDecomposition& decomp,
                                     const DPContext& ctx, size_t comp_idx, const LayoutSolverConfig& config,
                                     int64_t& evaluated_moves, std::vector<uint16_t>& out_choices) {
  const auto& dec = decomp.component_decomps[comp_idx];
  // Auto can consume part of the budget on earlier components. Check the
  // remainder before allocating any separator tables for this component.
  if (!dec.FitsEvaluationBudget(config.max_evaluations - evaluated_moves)) return false;
  const size_t num_bags = dec.bags.size();
  if (num_bags == 0) {
    return true;
  }

  std::vector<std::vector<ValueId>> factors_at_bag(num_bags);
  for (const auto& [v, first_step] : ctx.comp_factors[comp_idx]) {
    factors_at_bag[first_step].push_back(v);
  }

  std::vector<std::vector<size_t>> children_of(num_bags);
  for (size_t s = 0; s < num_bags; ++s) {
    if (const auto parent = dec.parents[s]) {
      children_of[*parent].push_back(s);
    }
  }

  // Precompute mixed-radix separator sizes and strides for each bag.
  std::vector<size_t> sep_sizes(num_bags, 1);
  std::vector<std::vector<size_t>> sep_strides(num_bags);
  for (size_t s = 0; s < num_bags; ++s) {
    const size_t sep_len = dec.bags[s].size() - 1;
    sep_strides[s].assign(sep_len, 1);
    size_t stride = 1;
    for (int j = static_cast<int>(sep_len) - 1; j >= 0; --j) {
      sep_strides[s][static_cast<size_t>(j)] = stride;
      const OpId u = dec.bags[s][static_cast<size_t>(j) + 1];
      stride *= problem.Ops()[u].costs.size();
    }
    sep_sizes[s] = stride;
  }

  const double penalty = problem.Penalty();
  std::vector<std::vector<LayoutSearchScore>> messages(num_bags);
  std::vector<std::vector<uint16_t>> backpointers(num_bags);

  std::unordered_map<OpId, size_t> bag_pos;
  std::vector<uint16_t> sep_q;
  std::vector<uint16_t> bag_q;

  for (size_t s = 0; s < num_bags; ++s) {
    const auto& bag = dec.bags[s];
    const OpId elim_u = bag[0];
    const size_t sep_len = bag.size() - 1;
    const size_t sep_size = sep_sizes[s];
    const size_t elim_dom = problem.Ops()[elim_u].costs.size();

    bag_pos.clear();
    for (size_t idx = 0; idx < bag.size(); ++idx) {
      bag_pos[bag[idx]] = idx;
    }

    std::vector<ChildMessageDesc> child_descs;
    child_descs.reserve(children_of[s].size());
    for (size_t c : children_of[s]) {
      ChildMessageDesc cd;
      cd.child_step = c;
      cd.sep_strides.assign(sep_len, 0);
      const auto& c_bag = dec.bags[c];
      for (size_t cj = 1; cj < c_bag.size(); ++cj) {
        const OpId cw = c_bag[cj];
        const size_t p_pos = bag_pos[cw];
        const size_t c_stride = sep_strides[c][cj - 1];
        if (p_pos == 0) {
          cd.elim_stride = c_stride;
        } else {
          cd.sep_strides[p_pos - 1] = c_stride;
        }
      }
      child_descs.push_back(std::move(cd));
    }

    std::vector<BagFactorDesc> factor_descs;
    factor_descs.reserve(factors_at_bag[s].size());
    for (ValueId v : factors_at_bag[s]) {
      const auto& v_info = problem.Values()[v];
      BagFactorDesc fd;
      fd.value_id = v;
      fd.base_demands = ctx.base_demands[v];
      fd.fixed_source_idx = ctx.base_source[v];
      if (v_info.producer_op.has_value() && ctx.is_movable[*v_info.producer_op]) {
        fd.prod_bag_pos = static_cast<int>(bag_pos[*v_info.producer_op]);
      }
      for (const auto& consumer : v_info.consumers) {
        const OpId op_id = consumer.op_id;
        if (!ctx.is_movable[op_id]) continue;
        BagFactorDesc::ConsumerEntry ce;
        ce.bag_pos = bag_pos.at(op_id);
        const auto& configs = problem.Ops()[op_id].config_uses;
        ce.demand_by_choice.reserve(configs.size());
        for (const auto& uses : configs) {
          const auto& use = uses[consumer.input_slot];
          ce.demand_by_choice.push_back({use.demand_mask, use.incompatible_mask});
        }
        fd.consumers.push_back(std::move(ce));
      }
      factor_descs.push_back(std::move(fd));
    }

    messages[s].resize(sep_size);
    backpointers[s].assign(sep_size, 0);
    sep_q.assign(sep_len, 0);
    bag_q.assign(bag.size(), 0);

    const auto& elim_costs = problem.Ops()[elim_u].costs;
    for (size_t sep_idx = 0; sep_idx < sep_size; ++sep_idx) {
      for (size_t j = 0; j < sep_len; ++j) {
        bag_q[j + 1] = sep_q[j];
      }
      LayoutSearchScore best_val = kWorstCost;
      uint16_t best_q = 0;
      for (uint16_t q_elim = 0; q_elim < static_cast<uint16_t>(elim_dom); ++q_elim) {
        ++evaluated_moves;
        bag_q[0] = q_elim;
        LayoutSearchScore val{problem.Ops()[elim_u].incompatible_configs[q_elim], elim_costs[q_elim]};

        for (const auto& fd : factor_descs) {
          const auto& v_info = problem.Values()[fd.value_id];
          uint16_t src_idx = fd.fixed_source_idx;
          if (fd.prod_bag_pos >= 0) {
            const OpId prod_op = bag[static_cast<size_t>(fd.prod_bag_pos)];
            const uint16_t prod_q = bag_q[static_cast<size_t>(fd.prod_bag_pos)];
            src_idx = problem.Ops()[prod_op].output_layout_indices[prod_q];
          }
          auto demands = fd.base_demands;
          for (const auto& ce : fd.consumers) {
            const auto demand = ce.demand_by_choice[bag_q[ce.bag_pos]];
            demands.layouts |= demand.layouts;
            demands.incompatible |= demand.incompatible;
          }
          AddFactorScore(val, v_info, penalty, src_idx, demands);
        }

        for (const auto& cd : child_descs) {
          size_t c_idx = static_cast<size_t>(q_elim) * cd.elim_stride;
          for (size_t j = 0; j < sep_len; ++j) {
            c_idx += static_cast<size_t>(sep_q[j]) * cd.sep_strides[j];
          }
          const auto& child_score = messages[cd.child_step][c_idx];
          val.violations += child_score.violations;
          val.cycles += child_score.cycles;
        }

        if (BetterCost(val, best_val, 0.0)) {
          best_val = val;
          best_q = q_elim;
        }
      }
      messages[s][sep_idx] = best_val;
      backpointers[s][sep_idx] = best_q;

      // Advance mixed-radix odometer for sep_q.
      for (int j = static_cast<int>(sep_len) - 1; j >= 0; --j) {
        const size_t jj = static_cast<size_t>(j);
        const OpId sep_op = bag[jj + 1];
        const uint16_t dom = static_cast<uint16_t>(problem.Ops()[sep_op].costs.size());
        if (++sep_q[jj] < dom) {
          break;
        }
        sep_q[jj] = 0;
      }
    }
  }

  // Backtrack optimal choices in reverse elimination order.
  for (int s = static_cast<int>(num_bags) - 1; s >= 0; --s) {
    const size_t ss = static_cast<size_t>(s);
    const auto& bag = dec.bags[ss];
    const OpId elim_u = bag[0];
    size_t sep_idx = 0;
    for (size_t j = 1; j < bag.size(); ++j) {
      sep_idx += static_cast<size_t>(out_choices[bag[j]]) * sep_strides[ss][j - 1];
    }
    out_choices[elim_u] = backpointers[ss][sep_idx];
  }

  return true;
}

SolveError CheckLimits(const ActiveDecomposition& graph, size_t c, const LayoutSolverConfig& config,
                       bool strict, int64_t& remaining) {
  const auto& dec = graph.component_decomps[c];
  if (graph.components[c].size() > kMaxMinFillOps) return SolveError::ComponentLimit;
  if (dec.treewidth > config.max_treewidth) return SolveError::TreewidthLimit;
  if (dec.max_bag_states > config.max_bag_states) return SolveError::StateLimit;
  if (!dec.total_states || *dec.total_states > remaining) return SolveError::EvaluationLimit;
  if (strict) remaining -= *dec.total_states;
  return SolveError::None;
}

}  // namespace

ActiveDecomposition FindComponents(const IndexedProblem& problem) {
  return ComputeActiveDecomposition(problem, std::nullopt);
}

// Strict mode preflights the complete request. Auto can solve a later small
// component even if an earlier, larger component exceeded the remaining budget.
SolveError SolveTreewidth(const IndexedProblem& problem, const LayoutSolverConfig& config, bool strict,
                          ActiveDecomposition& graph, std::vector<size_t>& fallback,
                          LayoutSolverResult& result) {
  const bool report = config.collect_treewidth_stats && problem.NumOps() <= kMaxMinFillOps;
  graph = ComputeActiveDecomposition(problem, report ? INT64_MAX : config.max_treewidth);
  if (report) result.treewidth_stats = ComputeProblemTreewidthInternal(problem, graph);
  result.stats.treewidth = report ? result.treewidth_stats->primal_treewidth : -1;
  result.stats.active_treewidth = report ? result.treewidth_stats->active_primal_treewidth : -1;

  std::vector<size_t> candidates;
  int64_t remaining = config.max_evaluations;
  for (size_t c = 0; c < graph.components.size(); ++c) {
    auto error = CheckLimits(graph, c, config, strict, remaining);
    if (error != SolveError::None) {
      if (strict) return error;
      fallback.push_back(c);
    } else {
      candidates.push_back(c);
    }
  }
  result.choices.assign(problem.NumOps(), 0);
  if (!candidates.empty()) {
    const auto ctx = BuildDPContext(problem, graph);
    for (auto c : candidates) {
      if (!RunTreewidthDPOnSingleComponent(problem, graph, ctx, c, config, result.stats.evaluated_moves,
                                           result.choices)) {
        if (strict) return SolveError::EvaluationLimit;
        fallback.push_back(c);
      }
    }
  }
  return SolveError::None;
}

}  // namespace pypto::ir::auto_layout::detail
