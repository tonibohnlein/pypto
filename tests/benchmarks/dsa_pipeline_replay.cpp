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

// Host-only replay. With BUILD_TESTING enabled, build the
// pypto_dsa_pipeline_replay target and run tests/ut/cpp/pypto_dsa_pipeline_replay
// from the build directory.
#include <cstdint>
#include <iostream>
#include <set>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/transforms/dsa/memref_dsa_adapter.h"

namespace {
namespace adapter = pypto::ir::dsa_adapter;
namespace dsa = pypto::ir::dsa;
using Edge = std::pair<dsa::BufferId, dsa::BufferId>;

void Require(bool condition, const char* message) { INTERNAL_CHECK(condition) << message; }

// Frozen Ascend910 Right-space inputs. Each came from the main region of
// pl.pipeline(0, 60, 1, stage=D) with one 128 x N BF16 Right operand per
// clone. Lowering emitted range(0, 60, D), ordinals 0..D-1, no rotation,
// no remainder. The half-open DSA intervals are [first+6*i, first+6*i+2).
// Every pair had one pipeline owner. No preexisting penalties, reservations
// or co-live operands appeared in the Right problem.
struct Snapshot {
  uint64_t bytes;
  dsa::BufferId period;
  int64_t first;
};

constexpr Snapshot kRight[] = {{20480, 3, 33}, {20480, 4, 41}, {20480, 5, 49}, {20480, 6, 57},
                               {32768, 2, 25}, {32768, 3, 33}, {32768, 4, 41}, {32768, 5, 49}};

adapter::PreparedProblem MakeProblem(const Snapshot& snapshot) {
  Require(snapshot.period >= 2 && 60 % snapshot.period == 0 && 60 / snapshot.period >= 2,
          "expected two or more complete visits");
  adapter::PreparedProblem result{dsa::DsaProblem::Create(65536).value(), {}, {}, {}, {0}};
  for (dsa::BufferId i = 0; i < snapshot.period; ++i) {
    const auto start = snapshot.first + 6 * static_cast<int64_t>(i);
    Require(result.strict_problem.AddBuffer({i, snapshot.bytes, 512, {start, start + 2}}), "buffer");
  }
  for (dsa::BufferId i = 0; i < snapshot.period; ++i) {
    for (dsa::BufferId j = i + 1; j < snapshot.period; ++j) {
      Require(result.strict_problem.AddSeparation({i, j}), "pipeline separation");
      result.pipeline_pairs.push_back({i, j});
    }
  }
  return result;
}

void PrintEdges(const std::set<Edge>& edges) {
  for (const auto& [a, b] : edges) std::cout << ' ' << a << '/' << b;
}

void Replay(const char* label, const adapter::PreparedProblem& problem, dsa::SolveStatus expected_strict) {
  const auto& strict = problem.strict_problem;
  const auto result = adapter::SolveWithPipelineIntent(problem);
  Require(result.strict_status == expected_strict, "strict status mismatch");
  const bool retry = expected_strict != dsa::SolveStatus::kFeasible;
  Require(result.relaxed_problem.has_value() == retry, "wrong problem selected");
  Require(result.result.status == dsa::SolveStatus::kFeasible && result.result.solution.has_value(),
          "expected feasible replay");
  const auto& final_problem = result.relaxed_problem ? *result.relaxed_problem : strict;
  const auto& solution = *result.result.solution;
  Require(dsa::ValidateSolution(final_problem, solution).empty(), "invalid placement");
  Require(dsa::EvaluateReuseCost(final_problem, solution) == result.result.reuse_cost, "cost mismatch");

  std::set<Edge> eligible;
  for (const auto& pair : problem.pipeline_pairs) {
    eligible.emplace(pair.first, pair.second);
  }
  Require(eligible.size() == problem.pipeline_pairs.size(), "duplicate eligible pair");
  // Check the remaining constraints directly. A dropped hard pair could
  // happen to land at disjoint addresses even if its constraint was lost.
  std::set<Edge> hard;
  for (const auto& pair : final_problem.Separations()) {
    Require(hard.emplace(pair.first, pair.second).second, "duplicate final hard pair");
  }
  std::set<Edge> released;
  std::set<Edge> overlaps;
  for (const auto& pair : strict.Separations()) {
    const Edge edge{pair.first, pair.second};
    if (!hard.erase(edge)) released.insert(edge);
    if (dsa::CountOverlappingPairs(strict, solution, {pair}) == 0) continue;
    Require(released.count(edge) != 0, "overlap of protected pair");
    overlaps.insert(edge);
  }
  Require(hard.empty(), "unexpected new hard pair");
  Require(retry ? released == eligible : released.empty(), "expected all or none of the eligible pairs");
  Require(final_problem.ReusePenalties().size() == released.size(), "expected one penalty per released pair");
  const auto period = static_cast<dsa::BufferId>(strict.Buffers().size());
  const auto& stats = result.result.statistics;
  const char* strict_label = "feasible";
  if (result.strict_status == dsa::SolveStatus::kNoFit) strict_label = "capacity-proof";
  if (result.strict_status == dsa::SolveStatus::kHeuristicMiss) strict_label = "heuristic-miss";
  std::cout << label << " bytes=" << strict.Buffers().front().size << " stages=" << period
            << " strict=" << strict_label;
  std::cout << " released=" << released.size() << '/' << eligible.size();
  PrintEdges(released);
  std::cout << " overlaps=" << overlaps.size();
  PrintEdges(overlaps);
  std::cout << " wrap=" << overlaps.count({0, period - 1}) << " cost=" << result.result.reuse_cost
            << " peak=" << dsa::PeakUsage(final_problem, solution)
            << " final_attempts=" << stats.attempts_evaluated << " offsets";
  for (const auto& buffer : strict.Buffers()) std::cout << ' ' << solution.offsets.at(buffer.id);
  std::cout << '\n';
}

void Controls() {
  // Keep the affordable three-stage snapshot's hard constraints without any eligible pairs.
  auto no_eligible = MakeProblem(kRight[0]);
  no_eligible.pipeline_pairs.clear();
  no_eligible.pipeline_groups.clear();
  Replay("no-eligible", no_eligible, dsa::SolveStatus::kFeasible);

  // The canonical order starts with 0/1, 0/2. Keep 0/2 hard through retry.
  auto mandatory = MakeProblem(kRight[1]);
  mandatory.pipeline_pairs.erase(mandatory.pipeline_pairs.begin() + 1);
  Replay("hard", mandatory, dsa::SolveStatus::kNoFit);
}
}  // namespace

int main() {
  for (const auto& snapshot : kRight) {
    // All stages are mutually separated and each size is alignment-multiple.
    const auto expected =
        snapshot.bytes * snapshot.period <= 65536 ? dsa::SolveStatus::kFeasible : dsa::SolveStatus::kNoFit;
    Replay("Right", MakeProblem(snapshot), expected);
  }
  Controls();
}
