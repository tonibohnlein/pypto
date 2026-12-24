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

// Host-only diagnostic. Link with the native PyPTO objects containing
// SolveWithPipelineIntent. No compiler pass, device runtime or Python binding
// is needed. The replay changes only the owner distances of a copied problem.
//
// Manual run from the repository root, after a normal Ninja build. Use the
// C++ compiler configured for the build and its matching ABI flags.
//   flags="-std=c++17 -Iinclude -I. -Iruntime/src/common -I3rdparty/msgpack-c/include"
//   flags="$flags -isystem build/3rdparty/libbacktrace/include -DMSGPACK_NO_BOOST -UNDEBUG"
//   c++ $flags -c tests/benchmarks/dsa_pipeline_replay.cpp -o build/p4b-manual.o
// In build/, obtain the last link command from
//   ninja -t commands pypto_backend_extension_test
// Replace the backend_extension_test.cpp.o input with p4b-manual.o and the
// -o target with p4b-manual. Keep all other inputs and libraries. Execute
// that link command and run ./p4b-manual.
//
// Each output row lists the strict witness, final released stage pairs,
// physical overlaps (including last-to-first wrap), cost and final solve
// statistics. Intermediate retries are observable only via separate tracing.
// Across the eight snapshots the linear and cyclic arms respectively released
// 20 and 25 pairs. Both placed 13 overlaps, with three versus two wrap
// overlaps. The cyclic four-stage 20 KiB case released both opposite pairs,
// while the three- and five-stage 32 KiB cases released every eligible pair.
// In the traced runs, six cases required relaxation in each arm. Linear
// distance found six feasible intermediate placements. Cyclic distance
// found four. Both 32 KiB cases (three and five stages) succeeded with
// all pairs released. Each first cut used a capacity witness. The second
// cut for five stages at 32 KiB had no witness.
// These are host placement observations, with no device latency implication.
#include <algorithm>
#include <cstddef>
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
  adapter::PreparedProblem result{dsa::DsaProblem::Create(65536).value(), {}, {}, {{0, snapshot.period}}};
  for (dsa::BufferId i = 0; i < snapshot.period; ++i) {
    const auto start = snapshot.first + 6 * static_cast<int64_t>(i);
    Require(result.strict_problem.AddBuffer({i, snapshot.bytes, 512, {start, start + 2}}), "buffer");
  }
  for (dsa::BufferId i = 0; i < snapshot.period; ++i) {
    for (dsa::BufferId j = i + 1; j < snapshot.period; ++j) {
      Require(result.strict_problem.AddSeparation({i, j}), "pipeline separation");
      result.pipeline_pairs.push_back({{i, j}, {{0, j - i}}, false});
    }
  }
  return result;
}

adapter::PreparedProblem WithWraparound(adapter::PreparedProblem copy, size_t period) {
  Require(copy.pipeline_depths.at(0) == period, "period mismatch");
  for (auto& pair : copy.pipeline_pairs) {
    for (auto& [group, distance] : pair.owners) {
      // Only group zero has the independently verified repeating period.
      if (group != 0) continue;
      Require(distance > 0 && distance < period, "invalid stage distance");
      distance = std::min(distance, period - distance);
    }
  }
  return copy;
}

void PrintEdges(const std::set<Edge>& edges) {
  for (const auto& [a, b] : edges) std::cout << ' ' << a << '/' << b;
}

void Replay(const char* label, const adapter::PreparedProblem& problem) {
  const auto& strict = problem.strict_problem;
  const auto initial = dsa::CanonicalGreedySolver().Solve(strict);
  const auto result = adapter::SolveWithPipelineIntent(problem);
  Require(initial.status == result.strict_status, "strict status mismatch");
  Require(result.result.status == dsa::SolveStatus::kFeasible && result.result.solution.has_value(),
          "expected feasible replay");
  const auto& final_problem = result.relaxed_problem ? *result.relaxed_problem : strict;
  const auto& solution = *result.result.solution;
  Require(dsa::ValidateSolution(final_problem, solution).empty(), "invalid placement");
  Require(dsa::EvaluateReuseCost(final_problem, solution) == result.result.reuse_cost, "cost mismatch");

  std::set<Edge> eligible;
  for (const auto& pair : problem.pipeline_pairs) {
    eligible.emplace(pair.separation.first, pair.separation.second);
  }
  std::set<Edge> released;
  for (const auto& pair : result.released) released.emplace(pair.first, pair.second);
  Require(std::includes(eligible.begin(), eligible.end(), released.begin(), released.end()),
          "released mandatory pair");
  std::set<Edge> overlaps;
  for (const auto& pair : strict.Separations()) {
    if (dsa::CountOverlappingPairs(strict, solution, {pair}) == 0) continue;
    const Edge edge{pair.first, pair.second};
    Require(released.count(edge) != 0, "overlap of protected pair");
    overlaps.insert(edge);
  }
  const auto period = static_cast<dsa::BufferId>(problem.pipeline_depths.at(0));
  const auto& stats = result.result.statistics;
  std::cout << label << " bytes=" << strict.Buffers().front().size << " stages=" << period
            << " strict=" << static_cast<int>(initial.status) << " witness";
  if (initial.capacity_conflict) {
    for (const auto id : *initial.capacity_conflict) std::cout << ' ' << id;
  }
  std::cout << " released=" << released.size() << '/' << eligible.size();
  PrintEdges(released);
  std::cout << " overlaps=" << overlaps.size();
  PrintEdges(overlaps);
  std::cout << " wrap=" << overlaps.count({0, period - 1}) << " cost=" << result.result.reuse_cost
            << " peak=" << dsa::PeakUsage(final_problem, solution)
            << " final_orders=" << stats.orders_evaluated << " final_exact=" << stats.exact_fallback_used
            << " offsets";
  for (const auto& buffer : strict.Buffers()) std::cout << ' ' << solution.offsets.at(buffer.id);
  std::cout << '\n';
}

// Synthetic controls are separate from the captured problems. A second owner
// with distance one protects an opposite pair during the first cut. A hard
// separation stays excluded from every round, including all-soft fallback.
void Controls() {
  auto nested = MakeProblem(kRight[1]);
  nested.pipeline_depths.emplace(1, 2);
  for (auto& pair : nested.pipeline_pairs) {
    if (pair.separation.first == 0 && pair.separation.second == 2) pair.owners.emplace_back(1, 1);
  }
  Replay("nested", WithWraparound(nested, 4));
  auto mandatory = MakeProblem(kRight[1]);
  mandatory.pipeline_pairs.erase(
      std::remove_if(
          mandatory.pipeline_pairs.begin(), mandatory.pipeline_pairs.end(),
          [](const auto& pair) { return pair.separation.first == 0 && pair.separation.second == 2; }),
      mandatory.pipeline_pairs.end());
  Replay("hard", WithWraparound(mandatory, 4));
}
}  // namespace

int main() {
  for (const auto& snapshot : kRight) {
    const auto linear = MakeProblem(snapshot);
    Replay("linear", linear);
    Replay("cyclic", WithWraparound(linear, snapshot.period));
  }
  Controls();
}
