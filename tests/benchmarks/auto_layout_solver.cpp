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

// Replay a numeric instance independently of the frontend and target.
// Input is whitespace-delimited. Each counted list follows its length.
//   value_count op_count penalty
//   per value: n default single native_mask, n boundary counts, n*n costs, n forbidden masks
//   per op: output_id choice_count
//   per choice: output_layout cost incompatible demand_count, then (value layout native) per demand
// Output rows contain cost, violations, evaluations, termination and choice indices.
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string_view>

#include "src/ir/transforms/auto_layout/problem.h"
#include "src/ir/transforms/auto_layout/solver.h"

namespace al = pypto::ir::auto_layout;

namespace {

bool ReadProblem(std::istream& in, al::Problem& problem) {
  size_t values, operations;
  in >> values >> operations >> problem.penalty;
  for (size_t i = 0; i < values; ++i) {
    auto& v = problem.values.emplace_back();
    size_t n;
    in >> n >> v.default_source >> v.single_representation >> v.native_boundary;
    if (n == 0 || n > 64) return false;
    v.boundary_counts.resize(n);
    v.conversion_costs.resize(n * n);
    v.forbidden_targets.resize(n);
    for (auto& count : v.boundary_counts) in >> count;
    for (auto& cost : v.conversion_costs) in >> cost;
    for (auto& mask : v.forbidden_targets) in >> mask;
  }
  for (size_t i = 0; i < operations; ++i) {
    auto& op = problem.operations.emplace_back();
    size_t count;
    in >> op.output >> count;
    if (count == 0 || count > UINT16_MAX) return false;
    for (size_t j = 0; j < count; ++j) {
      auto& choice = op.choices.emplace_back();
      size_t inputs;
      in >> choice.output_layout >> choice.cost >> choice.incompatible >> inputs;
      for (size_t k = 0; k < inputs; ++k) {
        auto& demand = choice.inputs.emplace_back();
        in >> demand.value >> demand.layout >> demand.native;
      }
    }
  }
  return true;
}

}  // namespace

int main() try {
  std::cin.exceptions(std::ios::failbit | std::ios::badbit);
  al::Problem problem;
  if (!ReadProblem(std::cin, problem)) {
    std::cerr << "Invalid layout or choice count\n";
    return 1;
  }
  for (std::string_view mode : {"auto", "fallback", "greedy", "fm"}) {
    al::LayoutSolverConfig config;
    auto algorithm = al::Algorithm::Auto;
    if (mode == "fallback") config.max_bag_states = 1;
    if (mode == "greedy") algorithm = al::Algorithm::Greedy;
    if (mode == "fm") algorithm = al::Algorithm::GreedyFM;
    auto result = al::Solve(problem, algorithm, config);
    if (result.error != al::SolveError::None) {
      std::cerr << "Solver rejected input in " << mode << " (error " << static_cast<int>(result.error)
                << ")\n";
      return 1;
    }
    std::cout << std::setprecision(17) << result.score.cycles << ' ' << result.score.violations << ' '
              << result.stats.evaluated_moves << ' ' << result.stats.termination_reason;
    for (auto q : result.choices) std::cout << ' ' << q;
    std::cout << '\n';
  }
  return 0;
} catch (const std::exception& error) {
  std::cerr << "Cannot replay numeric problem: " << error.what() << '\n';
  return 1;
}
