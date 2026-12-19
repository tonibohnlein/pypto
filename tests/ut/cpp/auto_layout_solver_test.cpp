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
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <tuple>
#include <variant>
#include <vector>

#include "src/ir/transforms/auto_layout/capacity.h"
#include "src/ir/transforms/auto_layout/problem.h"
#include "src/ir/transforms/auto_layout/search.h"
#include "src/ir/transforms/auto_layout/solver.h"

namespace al = pypto::ir::auto_layout;

namespace {

al::Value TwoLayouts(double forward = 6, double backward = 7) {
  return {{0, 0}, 0, 0, false, {0, forward, backward, 0}, {0, 0}};
}

// Independent evaluator. Walk reader occurrences and bill each demanded
// layout once, without using any indexed solver structures or cost helpers.
al::LayoutSearchScore Evaluate(const al::Problem& problem, const al::Assignment& selected) {
  al::LayoutSearchScore result;
  std::vector<uint16_t> sources;
  std::vector<std::vector<bool>> demands;
  std::vector<uint64_t> native;
  for (const auto& value : problem.values) {
    sources.push_back(value.default_source);
    demands.emplace_back(value.boundary_counts.begin(), value.boundary_counts.end());
    native.push_back(value.native_boundary);
  }
  for (size_t i = 0; i < problem.operations.size(); ++i) {
    const auto& op = problem.operations[i];
    const auto& choice = op.choices.at(selected.at(i));
    result.cycles += choice.cost;
    result.violations += choice.incompatible;
    sources[op.output] = choice.output_layout;
    for (const auto& d : choice.inputs) {
      demands[d.value][d.layout] = true;
      if (d.native) native[d.value] |= uint64_t{1} << d.layout;
    }
  }
  for (size_t i = 0; i < problem.values.size(); ++i) {
    const auto& v = problem.values[i];
    const auto& requested = demands[i];
    if (v.single_representation && std::count(requested.begin(), requested.end(), true) > 1) {
      ++result.violations;
      result.cycles += problem.penalty;
    }
    for (size_t j = 0; j < requested.size(); ++j) {
      if (!requested[j]) continue;
      const bool incompatible = j != sources[i] && ((native[i] >> j) & 1);
      if (incompatible || (!v.forbidden_targets.empty() && ((v.forbidden_targets[sources[i]] >> j) & 1))) {
        ++result.violations;
      }
      result.cycles += incompatible ? problem.penalty : v.conversion_costs[sources[i] * requested.size() + j];
    }
  }
  return result;
}

void CheckScore(al::LayoutSearchScore a, al::LayoutSearchScore b) {
  assert(a.violations == b.violations);
  assert(std::abs(a.cycles - b.cycles) < 1e-8);
}

al::Problem Fanout(double conversion) {
  // A producer can supply layout 1 directly or supply 0 and pay for
  // one shared conversion. Both readers still incur their own work.
  return {{TwoLayouts(conversion), TwoLayouts(), TwoLayouts()},
          {{0, {{0, 10, {}}, {1, 14, {}}}}, {1, {{0, 2, {{0, 1}, {0, 1}}}}}, {2, {{0, 2, {{0, 1}}}}}}};
}

void TestSharingAndNativeConstraints() {
  auto p = Fanout(6);
  auto direct = al::Solve(p);
  assert(direct.Feasible() && direct.choices[0] == 1 && direct.score.cycles == 18);
  p = Fanout(3);
  auto copy = al::Solve(p);
  assert(copy.Feasible() && copy.choices[0] == 0 && copy.score.cycles == 17);
  p.operations[1].choices[0].inputs[0].native = true;
  p.operations[0].choices[1].cost = 2 * p.penalty;
  assert(al::Solve(p).choices[0] == 1);
  p.values[0].boundary_counts[0] = 2;
  p.values[0].native_boundary = 1;
  assert(!al::Solve(p).Feasible());

  // Two disjoint sharing scopes for one external input use separate value
  // IDs. Repeated demands share the copy within each scope only.
  al::Problem scoped;
  scoped.values = {TwoLayouts(3), TwoLayouts(3), TwoLayouts()};
  scoped.operations = {{2, {{0, 0, {{0, 1}, {0, 1}, {1, 1}}}}}};
  const auto separate = al::Solve(scoped);
  assert(separate.Feasible() && separate.score.cycles == 6);

  // An external output can demand a converted layout with no internal reader.
  p = Fanout(3);
  p.values[1].boundary_counts[1] = 2;
  assert(al::Solve(p).score.cycles == 23);
  p.operations[0].choices[1].cost = 13 - 1e-10;
  assert(al::Solve(p, al::Algorithm::Treewidth).choices[0] == 1);
  p.operations[0].choices[1].cost = 13;
  assert(al::Solve(p).choices[0] == 0);
}

// Compare DP to every assignment on small deterministic DAGs. Exercise
// repeated arguments, asymmetric prices, multiple layouts, fixed readers,
// isolated components and conflicts that cannot all be satisfied.
void TestAgainstOracle() {
  std::mt19937 random(419);
  for (int sample = 0; sample < 200; ++sample) {
    al::Problem p;
    p.penalty = 1000;
    p.values.push_back(TwoLayouts());
    const unsigned count = 1 + random() % 7;
    for (unsigned i = 0; i < count; ++i) {
      const auto forward = static_cast<double>(random() % 7);
      auto value = TwoLayouts(forward, static_cast<double>(random() % 11));
      value.single_representation = random() % 3 == 0;
      value.forbidden_targets[0] = random() % 4 == 0 ? 2 : 0;
      if (random() % 3 == 0) {
        value.boundary_counts[1] = 2;
        value.native_boundary = random() % 2 == 0 ? 2 : 0;
      }
      p.values.push_back(value);
      al::Operation op{i + 1, {}};
      const unsigned a = random() % (i + 1);
      const unsigned b = random() % (i + 1);
      const int choices = random() % 4 ? 2 : 1;
      for (int q = 0; q < choices; ++q) {
        const auto bit = [&]() { return static_cast<uint16_t>(random() % 2); };
        op.choices.push_back({bit(),
                              static_cast<double>(random() % 17),
                              {{a, bit(), bit() != 0}, {b, bit()}, {a, bit()}},
                              random() % 9 == 0});
      }
      p.operations.push_back(op);
    }
    // The input order need not be a topological order.
    std::reverse(p.operations.begin(), p.operations.end());
    al::Assignment choices(count);
    auto best = Evaluate(p, choices);
    al::detail::IndexedProblem index;
    assert(index.Build(p) == al::SolveError::None);
    al::detail::IncrementalState state(index, choices);
    for (unsigned mask = 0; mask < (1u << count); ++mask) {
      std::vector<al::detail::IncrementalState::ChoiceChange> changes;
      for (unsigned i = 0; i < count; ++i) {
        if (p.operations[i].choices.size() == 1) continue;
        choices[i] = (mask >> i) & 1;
        if (state.Choices()[i] != choices[i]) changes.emplace_back(i, choices[i]);
      }
      state.ApplyBlock(changes, state.EvaluateBlock(changes));
      const auto score = Evaluate(p, choices);
      CheckScore(state.SearchCost(), score);
      if (std::tie(score.violations, score.cycles) < std::tie(best.violations, best.cycles)) best = score;
    }
    for (auto algorithm :
         {al::Algorithm::Auto, al::Algorithm::Treewidth, al::Algorithm::Greedy, al::Algorithm::GreedyFM}) {
      const auto solution = al::Solve(p, algorithm);
      assert(solution.error == al::SolveError::None);
      CheckScore(solution.score, Evaluate(p, solution.choices));
      if (algorithm == al::Algorithm::Auto || algorithm == al::Algorithm::Treewidth) {
        CheckScore(solution.score, best);
      }
    }
  }
}

// A single reader cannot pay for the conversion. A coordinated move of all
// four readers can, including the reader with two occurrences of the input.
void TestFanoutFallback() {
  al::Problem p;
  p.values.assign(5, TwoLayouts(10));
  p.values[0].single_representation = true;
  p.operations.push_back({1,
                          {{0, 3, {{0, 0}, {0, 0}}},
                           {0, 3.25, {{0, 0}, {0, 0}}},
                           {0, 0, {{0, 1}, {0, 0}}},
                           {0, 2, {{0, 1}, {0, 1}}},
                           {0, 0, {{0, 1}, {0, 1}}}}});
  for (unsigned i = 2; i <= 4; ++i) {
    p.operations.push_back({i, {{0, 3, {{0, 0}}}, {0, 3.25, {{0, 0}}}, {0, 0, {{0, 1}}}}});
  }
  al::LayoutSolverConfig config;
  config.max_greedy_sweeps = 1;
  config.max_treewidth = 0;
  assert(al::Solve(p, al::Algorithm::Greedy, config).score.cycles == 12);
  for (auto algorithm : {al::Algorithm::Auto, al::Algorithm::GreedyFM}) {
    auto result = al::Solve(p, algorithm, config);
    assert(result.Feasible() && result.score.cycles == 10);
    assert(result.choices == al::Assignment({4, 2, 2, 2}));
    // The same starting assignment must still permit coordinated moves.
    const auto seeded = al::Solve(p, algorithm, config, al::Assignment(4, 0));
    assert(seeded.Feasible() && seeded.choices == result.choices);
  }
}

void TestPenaltyRollback() {
  auto p = Fanout(0.1);
  p.operations[0].choices = {{0, 400003.9, {}}};
  p.operations[1].choices = {{0, 0, {{0, 1}}}, {0, 0, {{0, 0}}}};
  p.operations[2].choices = {{0, 0, {{0, 0}}}, {0, 0, {{0, 1, true}}}};
  al::detail::IndexedProblem index;
  assert(index.Build(p) == al::SolveError::None);
  al::detail::IncrementalState state(index, {0, 0, 0});
  // The large penalty must not erase the small normal conversion cost.
  state.Apply(2, 1);
  state.Apply(2, 0);
  assert(std::abs(state.Cost() - 400004.0) < 1e-9);
  CheckScore(state.SearchCost(), Evaluate(p, state.Choices()));
}

void TestLimits() {
  assert(al::Solve({}).Feasible());
  auto p = Fanout(3);
  al::LayoutSolverConfig config;
  config.max_evaluations = 1;
  assert(al::Solve(p, al::Algorithm::Treewidth, config).error == al::SolveError::EvaluationLimit);
  assert(al::Solve(p, al::Algorithm::Auto, config).stats.evaluated_moves == 1);
  assert(al::Solve(p, al::Algorithm::Auto, {}, al::Assignment{0}).error == al::SolveError::InvalidAssignment);
  auto overflow = Fanout(3);
  for (auto& op : overflow.operations) {
    for (auto& choice : op.choices) choice.cost = std::numeric_limits<double>::max();
  }
  assert(al::Solve(overflow).error == al::SolveError::InvalidCost);
  p.operations[0].choices[0].cost = std::numeric_limits<double>::infinity();
  assert(al::Solve(p).error == al::SolveError::InvalidCost);
  p = Fanout(3);
  p.operations[0].choices[0].inputs.push_back({2, 0});
  p.operations[0].choices[1].inputs.push_back({2, 1});
  assert(al::Solve(p).error == al::SolveError::Cycle);
  p = Fanout(3);
  p.operations[0].choices.resize(65536);
  assert(al::Solve(p).error == al::SolveError::ChoiceLimit);
  p = Fanout(3);
  auto& v = p.values[0];
  v.boundary_counts.resize(64);
  v.forbidden_targets.resize(64);
  v.conversion_costs.assign(v.boundary_counts.size() * v.boundary_counts.size(), 0);
  v.boundary_counts[63] = 1;
  v.native_boundary = uint64_t{1} << 63;
  p.operations[0].choices[1].output_layout = 63;
  assert(al::Solve(p).choices[0] == 1);
  v.boundary_counts.resize(65);
  assert(al::Solve(p).error == al::SolveError::LayoutLimit);
}

void TestComponentBudgets() {
  al::Problem p;
  p.values.push_back(TwoLayouts());
  // Shared input creates a clique. An isolated second component still fits.
  for (unsigned i = 1; i <= 70; ++i) {
    p.values.push_back(TwoLayouts());
    p.operations.push_back({i, {{0, 1, {{0, 0}}}, {0, 2, {{0, 1}}}}});
  }
  p.values.push_back(TwoLayouts());
  p.operations.push_back({71, {{0, 2, {}}, {0, 1, {}}}});
  assert(al::Solve(p, al::Algorithm::Treewidth).error == al::SolveError::TreewidthLimit);
  auto result = al::Solve(p);
  assert(result.Feasible() && result.choices.back() == 1);
  assert(result.treewidth_stats && result.treewidth_stats->active_primal_treewidth == 69);
  al::LayoutSolverConfig config;
  config.max_treewidth = 80;
  config.max_bag_states = INT64_MAX;
  assert(al::Solve(p, al::Algorithm::Treewidth, config).error == al::SolveError::EvaluationLimit);
  config.max_evaluations = 2;
  config.collect_treewidth_stats = false;
  result = al::Solve(p, al::Algorithm::Auto, config);
  assert(result.choices.back() == 1 && result.stats.evaluated_moves == 2);
}

void TestMixedBudget() {
  // Two evaluations suffice for DP and three for the unresolved component.
  // Neither the exact component nor a fixed producer should be priced again.
  const al::Operation exact{0, {{0, 2, {}}, {0, 1, {}}}};
  const al::Operation fallback{1, {{0, 0, {{2, 0}}, true}, {0, 4, {{2, 0}}}, {0, 3, {{2, 0}}}}};
  const al::Operation fixed{2, {{0, 0, {}}}};
  al::Problem p{{TwoLayouts(), TwoLayouts(), TwoLayouts()}, {fixed, exact, fallback}};
  al::LayoutSolverConfig config;
  config.max_bag_states = 2;
  config.max_evaluations = 5;
  for (int order = 0; order < 2; ++order) {
    const auto result = al::Solve(p, al::Algorithm::Auto, config);
    assert(result.Feasible() && result.score.cycles == 4 && result.stats.evaluated_moves == 5);
    std::swap(p.operations[1], p.operations[2]);
  }
  // A seed must not overwrite the exact decision, even at the budget limit.
  config.max_evaluations = 2;
  const auto seeded = al::Solve(p, al::Algorithm::Auto, config, al::Assignment{0, 0, 2});
  assert(seeded.Feasible() && seeded.choices == al::Assignment({0, 1, 2}));
}

void TestCapacityPolicy() {
  al::Problem p{{TwoLayouts()}, {{0, {{0, 0, {}}, {0, 10, {}}, {0, 1, {}}}}}};
  auto plan = [](const al::Assignment& choices) {
    al::MemoryRegion region{1, 0, {0}, {}};
    if (choices[0] == 0) region.allocations.push_back({0, 0, 2, 0, {al::OpId{0}}});
    return std::vector{region};
  };
  // After the three-state solve there is room for only one more evaluation.
  // Auto may use it for a heuristic. Strict DP must report the limit.
  al::LayoutSolverConfig config;
  config.max_evaluations = 4;
  const auto strict = al::SolveWithCapacity(p, plan, config, al::Algorithm::Treewidth);
  assert(strict.error == al::SolveError::EvaluationLimit && strict.stats.evaluated_moves == 3);
  assert(strict.stats.termination_reason == "evaluation_budget");
  const auto heuristic = al::SolveWithCapacity(p, plan, config);
  assert(heuristic.Feasible() && heuristic.score.cycles == 10);
  config.max_evaluations = 5;
  const auto exact = al::SolveWithCapacity(p, plan, config, al::Algorithm::Treewidth);
  assert(exact.Feasible() && exact.score.cycles == 1 && exact.stats.evaluated_moves == 5);

  // A memory planner cannot construct lifetimes for incompatible choices.
  // Verify the guard on both the initial candidate and the restricted retry.
  p.operations[0].choices.resize(2);
  p.operations[0].choices[1].incompatible = true;
  int calls = 0;
  auto checked_plan = [&](const al::Assignment& choices) {
    ++calls;
    assert(choices[0] == 0);
    return plan(choices);
  };
  assert(!al::SolveWithCapacity(p, checked_plan).Feasible() && calls == 1);
  // When the budget stops on an illegal seed, a verified declared choice
  // remains available. No callback may see the rejected seed.
  std::swap(p.operations[0].choices[0], p.operations[0].choices[1]);
  config.max_evaluations = 1;
  auto legal_only = [](const al::Assignment& choices) {
    assert(choices[0] == 1);
    return std::vector<al::MemoryRegion>{};
  };
  const auto declared =
      al::SolveWithCapacity(p, legal_only, config, al::Algorithm::Auto, std::nullopt, al::Assignment{1});
  assert(declared.Feasible() && declared.choices[0] == 1);
  p.operations[0].choices[1].incompatible = true;
  calls = 0;
  assert(!al::SolveWithCapacity(p, checked_plan).Feasible() && calls == 0);
}

void TestResources() {
  al::MemoryRegion region{100, 0, {10, 30, 10}, {{0, 2, 40, 15, {}}, {0, 0, 20, 25, {}}}};
  assert(al::CheckCapacity(region).peak == 95);
  region.allocations[0].last = 3;
  assert(al::CheckCapacity(region).error == al::SolveError::InvalidLifetime);
  region = {100, 101, {}, {}};
  assert(al::CheckCapacity(region).error == al::SolveError::FixedCapacity);

  // A late fixed reservation displaces only the oversized copy. Its scratch
  // must not exclude the smaller copy at the same insertion point.
  region = {100, 0, {0, 0}, {{0, 1, 40, 30, {al::OpId{0}}}, {0, 1, 45, 5, {al::OpId{1}}}, {0, 1, 50, 0, {}}}};
  const auto pressure = al::CheckCapacity(region);
  assert(pressure.error == al::SolveError::Capacity && pressure.peak == 165);
  assert(pressure.conflicts.size() == 1);
  const auto* rejected = std::get_if<al::OpId>(&pressure.conflicts.front());
  assert(rejected && *rejected == 0);

  // Two cheap variants share the same output layout. On each retry the
  // physical plan sees the original choice ID, including after two removals.
  auto p = Fanout(3);
  p.operations[0].choices = {{1, 1, {}}, {1, 2, {}}, {1, 3, {}}};
  auto plan = [](const al::Assignment& choices) {
    al::MemoryRegion r{100, 0, {80, 80}, {}};
    if (choices[0] != 2) r.allocations.push_back({0, 1, 21, 0, {al::OpId{0}}});
    return std::vector{r};
  };
  const auto repaired = al::SolveWithCapacity(p, plan);
  assert(repaired.Feasible() && repaired.choices[0] == 2 && repaired.score.cycles == 7);
  al::LayoutSolverConfig config;
  config.max_evaluations = 3;
  assert(al::SolveWithCapacity(p, plan, config).error == al::SolveError::Capacity);
  auto fallback =
      al::SolveWithCapacity(p, plan, config, al::Algorithm::Auto, std::nullopt, al::Assignment{2, 0, 0});
  assert(fallback.Feasible() && fallback.choices[0] == 2);

  auto copy_plan = [](const al::Assignment& choices) {
    al::MemoryRegion r{64, 0, {0, 0}, {}};
    if (choices[0] == 0) r.allocations.push_back({0, 1, 64, 1, {al::Conversion{0, 0, 1}}});
    return std::vector{r};
  };
  auto no_copy = al::SolveWithCapacity(Fanout(3), copy_plan);
  assert(no_copy.Feasible() && no_copy.choices[0] == 1 && no_copy.score.cycles == 18);
}

}  // namespace

int main() {
  TestSharingAndNativeConstraints();
  TestAgainstOracle();
  TestFanoutFallback();
  TestPenaltyRollback();
  TestLimits();
  TestComponentBudgets();
  TestMixedBudget();
  TestCapacityPolicy();
  TestResources();
  std::cout << "AutoLayout solver tests passed\n";
}
