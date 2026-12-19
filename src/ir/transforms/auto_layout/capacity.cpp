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

#include "src/ir/transforms/auto_layout/capacity.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "src/ir/transforms/auto_layout/problem.h"
#include "src/ir/transforms/auto_layout/search.h"
#include "src/ir/transforms/auto_layout/solver.h"

namespace pypto::ir::auto_layout {

namespace {
// Range maximum and range addition keep each selected copy's capacity check
// logarithmic in the number of events, even for long-lived shared copies.
class Pressure {
 public:
  explicit Pressure(const std::vector<uint64_t>& original)
      : size_(original.size()), maximum_(4 * size_), added_(4 * size_) {
    Build(original, 1, 0, size_);
  }

  [[nodiscard]] uint64_t Peak(size_t first, size_t last) const { return Peak(1, 0, size_, first, last + 1); }

  void Add(size_t first, size_t last, uint64_t bytes) { Add(1, 0, size_, first, last + 1, bytes); }

 private:
  void Build(const std::vector<uint64_t>& original, size_t node, size_t begin, size_t end) {
    if (end - begin == 1) {
      maximum_[node] = original[begin];
      return;
    }
    const size_t mid = begin + (end - begin) / 2;
    Build(original, 2 * node, begin, mid);
    Build(original, 2 * node + 1, mid, end);
    maximum_[node] = std::max(maximum_[2 * node], maximum_[2 * node + 1]);
  }

  [[nodiscard]] uint64_t Peak(size_t node, size_t begin, size_t end, size_t first, size_t last) const {
    if (first <= begin && end <= last) return maximum_[node];
    const size_t mid = begin + (end - begin) / 2;
    uint64_t peak = 0;
    if (first < mid) peak = Peak(2 * node, begin, mid, first, last);
    if (mid < last) peak = std::max(peak, Peak(2 * node + 1, mid, end, first, last));
    return peak + added_[node];
  }

  void Add(size_t node, size_t begin, size_t end, size_t first, size_t last, uint64_t bytes) {
    if (first <= begin && end <= last) {
      maximum_[node] += bytes;
      added_[node] += bytes;
      return;
    }
    const size_t mid = begin + (end - begin) / 2;
    if (first < mid) Add(2 * node, begin, mid, first, last, bytes);
    if (mid < last) Add(2 * node + 1, mid, end, first, last, bytes);
    maximum_[node] = std::max(maximum_[2 * node], maximum_[2 * node + 1]) + added_[node];
  }

  size_t size_;
  std::vector<uint64_t> maximum_;
  std::vector<uint64_t> added_;
};

// Restrict a private copy of the problem. The search can renumber choices
// after removal, but the memory adapter and caller always see original IDs.
struct Restrictions {
  Problem problem;
  std::vector<Assignment> original;

  explicit Restrictions(const Problem& input) : problem(input), original(input.operations.size()) {
    for (size_t i = 0; i < original.size(); ++i) {
      original[i].resize(input.operations[i].choices.size());
      std::iota(original[i].begin(), original[i].end(), 0);
    }
  }

  bool Exclude(const Exclusion& conflict, const Assignment& selected) {
    if (const auto* op = std::get_if<OpId>(&conflict)) {
      if (*op >= selected.size()) return false;
      auto& ids = original[*op];
      auto& choices = problem.operations[*op].choices;
      if (ids.size() <= 1) return false;
      auto it = std::find(ids.begin(), ids.end(), selected[*op]);
      if (it == ids.end()) return false;
      choices.erase(choices.begin() + (it - ids.begin()));
      ids.erase(it);
      return true;
    }
    const auto [value, source, target] = std::get<Conversion>(conflict);
    if (value >= problem.values.size()) return false;
    auto& v = problem.values[value];
    const auto n = v.boundary_counts.size();
    if (source >= n || target >= n || source == target) return false;
    if (v.forbidden_targets.empty()) v.forbidden_targets.resize(n);
    const uint64_t bit = uint64_t{1} << target;
    if (v.forbidden_targets[source] & bit) return false;
    v.forbidden_targets[source] |= bit;
    return true;
  }
};

SolveError CheckPlan(const PlanMemory& plan, const Assignment& choices, std::vector<Exclusion>& conflicts) {
  conflicts.clear();
  for (const auto& region : plan(choices)) {
    auto report = CheckCapacity(region);
    if (report.error == SolveError::None) continue;
    if (report.error != SolveError::Capacity) return report.error;
    conflicts.insert(conflicts.end(), report.conflicts.begin(), report.conflicts.end());
  }
  return conflicts.empty() ? SolveError::None : SolveError::Capacity;
}

// Only the restricted search sees compacted choice indices. Publish a new
// assignment after validating the original IDs with the memory planner.
SolveError RepairCapacity(const Problem& problem, const PlanMemory& plan, const LayoutSolverConfig& config,
                          Algorithm algorithm, std::vector<Exclusion>& conflicts,
                          LayoutSolverResult& result) {
  Restrictions remaining(problem);
  auto limits = config;
  auto selected = result.choices;
  auto& stats = result.stats;
  constexpr int kMaxRetries = 3;
  for (int attempt = 0; attempt < kMaxRetries; ++attempt) {
    bool changed = false;
    for (const auto& conflict : conflicts) changed |= remaining.Exclude(conflict, selected);
    if (!changed) break;
    limits.max_evaluations = config.max_evaluations - stats.evaluated_moves;
    if (limits.max_evaluations <= 0) {
      return algorithm == Algorithm::Treewidth ? SolveError::EvaluationLimit : SolveError::Capacity;
    }
    auto candidate = Solve(remaining.problem, algorithm, limits);
    stats.evaluated_moves += candidate.stats.evaluated_moves;
    stats.moves_applied += candidate.stats.moves_applied;
    stats.greedy_sweeps += candidate.stats.greedy_sweeps;
    if (candidate.error != SolveError::None) return candidate.error;
    if (!candidate.Feasible()) break;
    for (size_t i = 0; i < selected.size(); ++i) selected[i] = remaining.original[i][candidate.choices[i]];
    const auto status = CheckPlan(plan, selected, conflicts);
    if (status == SolveError::Capacity) continue;
    if (status != SolveError::None) return status;
    result.choices = std::move(selected);
    result.score = candidate.score;
    stats.termination_reason = "capacity_repaired";
    return SolveError::None;
  }
  return SolveError::Capacity;
}

}  // namespace

CapacityReport CheckCapacity(const MemoryRegion& region) {
  CapacityReport report;
  report.peak = region.mandatory;
  for (auto bytes : region.baseline) report.peak = std::max(report.peak, bytes);
  if (report.peak > region.capacity) report.error = SolveError::FixedCapacity;
  if (region.allocations.empty()) return report;

  // Bounding the sum before updating the range tree also protects lazy tags.
  uint64_t bound = report.peak;
  for (const auto& allocation : region.allocations) {
    if (allocation.first > allocation.last || allocation.last >= region.baseline.size() ||
        allocation.bytes > UINT64_MAX - bound || allocation.scratch > UINT64_MAX - bound - allocation.bytes) {
      report.error = SolveError::InvalidLifetime;
      return report;
    }
    bound += allocation.bytes + allocation.scratch;
  }
  Pressure pressure(region.baseline);
  std::vector<uint64_t> scratch(region.baseline.size());
  auto reserve = [&](const Allocation& a) {
    pressure.Add(a.first, a.last, a.bytes);
    auto& reserved = scratch[a.first];
    if (reserved < a.scratch) {
      pressure.Add(a.first, a.first, a.scratch - reserved);
      reserved = a.scratch;
    }
  };
  const auto last = region.baseline.size() - 1;
  for (const auto& a : region.allocations) {
    if (a.owners.empty()) reserve(a);
  }
  if (pressure.Peak(0, last) > region.capacity) report.error = SolveError::FixedCapacity;

  // A rejected copy must not crowd out later copies that would otherwise fit.
  // Add it back only when measuring the peak of the original assignment.
  std::vector<const Allocation*> rejected;
  for (const auto& a : region.allocations) {
    if (a.owners.empty()) continue;
    const auto extra = a.scratch - std::min(a.scratch, scratch[a.first]);
    const auto peak = std::max(pressure.Peak(a.first, a.last), pressure.Peak(a.first, a.first) + extra);
    if (report.error == SolveError::FixedCapacity || peak + a.bytes <= region.capacity) {
      reserve(a);
    } else {
      rejected.push_back(&a);
      report.error = SolveError::Capacity;
      report.conflicts.insert(report.conflicts.end(), a.owners.begin(), a.owners.end());
    }
  }
  for (const auto* a : rejected) reserve(*a);
  report.peak = std::max(report.peak, pressure.Peak(0, last));
  return report;
}

LayoutSolverResult SolveWithCapacity(const Problem& problem, const PlanMemory& plan,
                                     const LayoutSolverConfig& config, Algorithm algorithm,
                                     const std::optional<Assignment>& initial,
                                     const std::optional<Assignment>& declared) {
  auto result = Solve(problem, algorithm, config, initial);
  if (result.error != SolveError::None) return result;
  std::vector<Exclusion> conflicts;
  // An assignment with violations has no legal physical realization. Only
  // separately verified incumbents can rescue it.
  if (result.Feasible()) result.error = CheckPlan(plan, result.choices, conflicts);
  if (result.Feasible() || result.error == SolveError::FixedCapacity ||
      result.error == SolveError::InvalidLifetime) {
    return result;
  }

  auto& stats = result.stats;
  if (result.error == SolveError::Capacity) {
    result.error = RepairCapacity(problem, plan, config, algorithm, conflicts, result);
    if (result.error != SolveError::None) {
      stats.termination_reason =
          result.error == SolveError::EvaluationLimit ? "evaluation_budget" : "capacity_failed";
      if (result.error != SolveError::Capacity) return result;
    }
  }

  // Re-evaluate incumbents against the original, unrestricted factors.
  const bool repaired = result.Feasible();
  if (initial || (!repaired && declared)) {
    detail::IndexedProblem index;
    const auto error = index.Build(problem);
    if (error != SolveError::None) {
      result.error = error;
      return result;
    }
    auto consider = [&](const Assignment& choices, const char* reason) {
      if (!index.Contains(choices)) return;
      const auto score = detail::IncrementalState(index, choices).SearchCost();
      if (score.violations || !std::isfinite(score.cycles) ||
          (result.Feasible() && score.cycles >= result.score.cycles - config.tolerance)) {
        return;
      }
      if (CheckPlan(plan, choices, conflicts) != SolveError::None) return;
      result.choices = choices;
      result.score = score;
      result.error = SolveError::None;
      stats.termination_reason = reason;
    };
    if (initial) consider(*initial, "feasible_initial");
    if (!repaired && declared) consider(*declared, "feasible_declared");
  }
  return result;
}

}  // namespace pypto::ir::auto_layout
