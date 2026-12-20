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

#include "pypto/ir/transforms/dsa/memref_dsa_adapter.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/core/logging.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_allocator_policy.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/span.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "pypto/ir/transforms/utils/lifetime_analysis.h"
#include "pypto/ir/transforms/utils/memref_collectors.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {
namespace dsa_adapter {
namespace {

uint64_t SaturatingAdd(uint64_t first, uint64_t second) {
  return first > std::numeric_limits<uint64_t>::max() - second ? std::numeric_limits<uint64_t>::max()
                                                               : first + second;
}

dsa::Interval ConvertLifetime(const LifetimeInterval& lifetime) {
  INTERNAL_CHECK(lifetime.def_point >= 0 && lifetime.last_use_point >= lifetime.def_point)
      << "Invalid allocation lifetime [" << lifetime.def_point << ", " << lifetime.last_use_point << "]";

  // Reads happen at 2*p and writes at 2*p+1. Thus an input whose final read is
  // at statement p may share storage with an output written by that statement.
  const int64_t begin = 2 * static_cast<int64_t>(lifetime.def_point) + 1;
  const int64_t final_read_end = 2 * static_cast<int64_t>(lifetime.last_use_point) + 1;
  return {begin, std::max(begin + 1, final_read_end)};
}

}  // namespace

PreparedProblems BuildProblems(const FunctionPtr& func, const AllocationPlan& allocation_plan,
                               const MemoryAllocatorPolicy& policy,
                               const std::unordered_map<MemorySpace, uint64_t>& reserved_end_by_space,
                               const backend::Backend* backend) {
  INTERNAL_CHECK(func != nullptr) << "DSA-RP cannot analyze a null function";

  const auto mx_bases = memref_collectors::CollectMxFp8Bases(func->body_);
  PreparedProblems problems;
  std::vector<std::optional<dsa::BufferId>> buffer_by_interval(allocation_plan.intervals.size());
  std::map<MemorySpace, std::vector<size_t>> by_space;
  for (size_t i = 0; i < allocation_plan.intervals.size(); ++i) {
    const auto space = allocation_plan.intervals[i].memory_space;
    if (space != MemorySpace::DDR && policy.ShouldAllocate(space)) by_space[space].push_back(i);
  }
  for (const auto& [space, indices] : by_space) {
    const auto reserved = reserved_end_by_space.find(space);
    const uint64_t prefix = reserved == reserved_end_by_space.end() ? 0 : reserved->second;
    const auto alignment = [&](const LifetimeInterval& lifetime) {
      const auto type = As<TileType>(lifetime.variable->GetType());
      INTERNAL_CHECK_SPAN(type && type->memref_.has_value(), lifetime.variable->span_)
          << "DSA-RP expected a tile with a MemRef";
      return std::max<uint64_t>(
          mx_bases.count(GetDefinedMemRef(type)->base_.get()) ? kMxFp8OperandAlignment : 1,
          policy.AlignAddress(1, lifetime.memory_space));
    };
    uint64_t capacity = backend ? backend->GetMemSize(space) : 0;
    if (!capacity) {
      // Without a target limit, retain the aligned no-reuse bound.
      capacity = prefix;
      for (size_t index : indices) {
        const auto& lifetime = allocation_plan.intervals[index];
        const auto mask = alignment(lifetime) - 1;
        capacity = SaturatingAdd(capacity, SaturatingAdd(lifetime.size, mask) & ~mask);
      }
    }

    auto problem = dsa::DsaProblem::Create(capacity);
    INTERNAL_CHECK_SPAN(problem && (!prefix || problem->Reserve({0, prefix})), func->span_)
        << "Invalid DSA-RP capacity or reservation in " << MemorySpaceToString(space);
    PreparedProblem prepared{std::move(*problem), {}, {}, {}};
    const auto depths = allocation_plan.pipeline_depths.find(space);
    if (depths != allocation_plan.pipeline_depths.end()) prepared.pipeline_depths = depths->second;
    for (size_t index : indices) {
      const auto& lifetime = allocation_plan.intervals[index];
      const size_t local = prepared.strict_problem.Buffers().size();
      INTERNAL_CHECK_SPAN(local <= std::numeric_limits<dsa::BufferId>::max(), func->span_)
          << "Too many allocation identities for DSA-RP";
      const auto id = static_cast<dsa::BufferId>(local);
      const auto align = alignment(lifetime);
      const auto memref = GetDefinedMemRef(As<TileType>(lifetime.variable->GetType()));
      INTERNAL_CHECK_SPAN(
          prepared.strict_problem.AddBuffer({id, lifetime.size, align, ConvertLifetime(lifetime)}),
          lifetime.variable->span_)
          << "Invalid DSA-RP buffer " << id;
      buffer_by_interval[index] = id;
      const auto inserted = prepared.buffer_id_by_base.emplace(memref->base_.get(), id);
      INTERNAL_CHECK_SPAN(inserted.second, lifetime.variable->span_)
          << "DSA-RP produced duplicate allocation identity for base '" << memref->base_->name_hint_ << "'";
    }
    problems.emplace(space, std::move(prepared));
  }

  // Qualify both endpoints before using local IDs. Equal numeric IDs in
  // different spaces have no relationship, even for the same statement.
  using BufferPair = std::pair<dsa::BufferId, dsa::BufferId>;
  using SpacePair = std::pair<MemorySpace, BufferPair>;
  const auto local_pair = [&](size_t i, size_t j) -> std::optional<SpacePair> {
    INTERNAL_CHECK(i < buffer_by_interval.size() && j < buffer_by_interval.size())
        << "DSA-RP relation references an out-of-range interval";
    const auto space = allocation_plan.intervals[i].memory_space;
    if (space != allocation_plan.intervals[j].memory_space || !buffer_by_interval[i] ||
        !buffer_by_interval[j]) {
      return std::nullopt;
    }
    return SpacePair{space, std::minmax(*buffer_by_interval[i], *buffer_by_interval[j])};
  };

  std::vector<std::pair<size_t, size_t>> pipeline_hazards;
  const std::vector<RecognizedReusePenalty> recognized =
      backend != nullptr ? RecognizeReusePenalties(func, allocation_plan, *backend, &pipeline_hazards)
                         : std::vector<RecognizedReusePenalty>{};
  std::sort(pipeline_hazards.begin(), pipeline_hazards.end());

  // The plan lists each interval pair once in canonical order, and local
  // numbering preserves interval order within each memory space.
  for (const AllocationSeparation& separation : allocation_plan.separations) {
    const auto local = local_pair(separation.first, separation.second);
    if (!local) continue;
    const auto& [space, pair] = *local;
    auto& prepared = problems.at(space);
    INTERNAL_CHECK(!separation.reasons.empty()) << "DSA-RP separation must carry at least one typed reason";
    INTERNAL_CHECK_SPAN(prepared.strict_problem.AddSeparation({pair.first, pair.second}), func->span_)
        << "Invalid DSA-RP separation in " << MemorySpaceToString(space);
    const dsa::Buffer& first = prepared.strict_problem.Buffers()[pair.first];
    const dsa::Buffer& second = prepared.strict_problem.Buffers()[pair.second];
    // A pipeline relation between co-live buffers is redundant with ordinary
    // DSA interference. It can never become legal physical reuse, so do not
    // turn it into a soft edge during the bounded fallback.
    if (separation.IsPipelineOnly() && !first.lifetime.Overlaps(second.lifetime)) {
      INTERNAL_CHECK(!separation.pipeline_owners.empty()) << "DSA-RP pipeline separation has no stage owner";
      const bool has_hazard = std::binary_search(pipeline_hazards.begin(), pipeline_hazards.end(),
                                                 std::pair{separation.first, separation.second});
      prepared.pipeline_pairs.push_back({{pair.first, pair.second}, separation.pipeline_owners, has_hazard});
    }
  }

  std::map<SpacePair, uint64_t> penalty_weights;
  for (const RecognizedReusePenalty& penalty : recognized) {
    const auto pair = local_pair(penalty.first_interval, penalty.second_interval);
    if (!pair) continue;
    auto& weight = penalty_weights[*pair];
    weight = SaturatingAdd(weight, penalty.cost);
  }
  for (const auto& [key, weight] : penalty_weights) {
    const auto& [space, pair] = key;
    if (weight != 0) {
      INTERNAL_CHECK_SPAN(
          problems.at(space).strict_problem.AddReusePenalty({pair.first, pair.second, weight}), func->span_)
          << "Invalid DSA-RP penalty in " << MemorySpaceToString(space) << " between buffers " << pair.first
          << " and " << pair.second;
    }
  }

  return problems;
}

namespace {

std::vector<dsa::Separation> AllPipelineSeparations(const PreparedProblem& prepared) {
  std::vector<dsa::Separation> separations;
  separations.reserve(prepared.pipeline_pairs.size());
  for (const auto& pair : prepared.pipeline_pairs) separations.push_back(pair.separation);
  return separations;
}

// Lower depths just enough to release one still-protected pair. A witness
// restricts the choice to pairs internal to the conflicting clique.
bool LowerPipelineDepth(const PreparedProblem& prepared,
                        const std::optional<std::vector<dsa::BufferId>>& capacity_conflict,
                        PipelineDepths& depths) {
  std::set<dsa::BufferId> clique;
  if (capacity_conflict) clique.insert(capacity_conflict->begin(), capacity_conflict->end());

  const PipelinePair* chosen = nullptr;
  std::tuple<size_t, size_t, uint64_t> best_rank{};
  for (const auto& pair : prepared.pipeline_pairs) {
    const auto [first, second] = pair.separation;
    if (capacity_conflict && (!clique.count(first) || !clique.count(second))) continue;

    size_t nearest = std::numeric_limits<size_t>::max();
    size_t depth_loss = 0;
    std::optional<int32_t> previous_group;
    for (const auto& [group, distance] : pair.owners) {
      // Owners are sorted by (group, distance). The smallest distance in
      // a group determines the greatest depth that releases all its claims.
      if (previous_group == group) continue;
      previous_group = group;
      // Distance describes physical adjacency across all owners, even
      // when an earlier cut has already lifted one of their protections.
      nearest = std::min(nearest, distance);
      const size_t depth = depths.at(group);
      depth_loss += depth - std::min(depth, distance);
    }
    if (depth_loss == 0) continue;

    const auto relief =
        std::min(prepared.strict_problem.Find(first)->size, prepared.strict_problem.Find(second)->size);
    // Prefer distant pairs, then smaller depth reductions, then larger
    // potential byte relief. Canonical pair order breaks any remaining tie.
    const auto rank = std::tuple{nearest, std::numeric_limits<size_t>::max() - depth_loss, relief};
    if (!chosen || rank > best_rank) {
      chosen = &pair;
      best_rank = rank;
    }
  }
  if (!chosen) return false;
  for (const auto& [group, distance] : chosen->owners) {
    auto& depth = depths.at(group);
    depth = std::min(depth, distance);
  }
  return true;
}

std::vector<dsa::Separation> ReleasedPipelineSeparations(const PreparedProblem& prepared,
                                                         const PipelineDepths& depths) {
  std::vector<dsa::Separation> released;
  for (const auto& pair : prepared.pipeline_pairs) {
    if (std::none_of(pair.owners.begin(), pair.owners.end(),
                     [&](const auto& owner) { return owner.second < depths.at(owner.first); })) {
      released.push_back(pair.separation);
    }
  }
  return released;
}

}  // namespace

PipelineSolveResult SolveWithPipelineIntent(const PreparedProblem& prepared) {
  const dsa::CanonicalGreedySolver solver;
  PipelineSolveResult selected{
      solver.Solve(prepared.strict_problem), std::nullopt, {}, dsa::SolveStatus::kInvalidSolution};
  selected.strict_status = selected.result.status;
  if (prepared.pipeline_pairs.empty()) return selected;

  const auto needs_relaxation = [](dsa::SolveStatus status) {
    return status == dsa::SolveStatus::kNoFit || status == dsa::SolveStatus::kSearchExhausted;
  };
  if (!needs_relaxation(selected.result.status)) return selected;

  constexpr size_t kMaxIntermediateAttempts = 2;
  dsa::CanonicalGreedyOptions constructive_options;
  constructive_options.exact_search_candidate_budget = 0;
  const dsa::CanonicalGreedySolver constructive(constructive_options);
  auto depths = prepared.pipeline_depths;
  for (size_t attempt = 0; attempt <= kMaxIntermediateAttempts && needs_relaxation(selected.result.status);
       ++attempt) {
    const auto& witness = selected.result.capacity_conflict;
    const bool lowered = LowerPipelineDepth(prepared, witness, depths);
    // Removing constraints outside the clique cannot invalidate this proof.
    if (!lowered && witness) break;

    selected.released = lowered && attempt < kMaxIntermediateAttempts
                            ? ReleasedPipelineSeparations(prepared, depths)
                            : AllPipelineSeparations(prepared);
    const bool all_soft = selected.released.size() == prepared.pipeline_pairs.size();
    // Always derive the retry from the original hard problem so it adds only
    // one unit per pair, even when several group cuts release that pair.
    selected.relaxed_problem = prepared.strict_problem.RelaxSeparationsToPenalties(selected.released, 1);
    INTERNAL_CHECK(selected.relaxed_problem) << "Invalid DSA-RP pipeline relaxation";
    selected.result = (all_soft ? solver : constructive).Solve(*selected.relaxed_problem);
    if (all_soft) break;
  }
  return selected;
}

}  // namespace dsa_adapter
}  // namespace ir
}  // namespace pypto
