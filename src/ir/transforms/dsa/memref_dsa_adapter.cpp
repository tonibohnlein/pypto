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

size_t PreparedProblem::CountPipelineHazards(const dsa::DsaSolution& solution) const {
  // The relaxed policy counts whole buffers. Independent evidence is
  // narrower: at least one paired window must overlap at these addresses.
  const auto active = [&](const dsa::ReusePenalty& penalty) {
    const auto* first = strict_problem.Find(penalty.first);
    const auto* second = strict_problem.Find(penalty.second);
    const auto* a = solution.Find(penalty.first);
    const auto* b = solution.Find(penalty.second);
    if (!first || !second || !a || !b || *a > std::numeric_limits<uint64_t>::max() - first->size ||
        *b > std::numeric_limits<uint64_t>::max() - second->size)
      return false;
    const auto overlaps = [&](dsa::AddressRange x, dsa::AddressRange y) {
      return x.begin < x.end && x.end <= first->size && y.begin < y.end && y.end <= second->size &&
             *a + x.begin < *b + y.end && *b + y.begin < *a + x.end;
    };
    if (penalty.windows.empty()) return overlaps({0, first->size}, {0, second->size});
    return std::any_of(penalty.windows.begin(), penalty.windows.end(),
                       [&](const auto& pair) { return overlaps(pair.first, pair.second); });
  };
  return std::count_if(pipeline_hazard_pairs.begin(), pipeline_hazard_pairs.end(), active);
}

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
    PreparedProblem prepared{std::move(*problem), {}, {}, {}, {}};
    for (size_t index : indices) {
      const auto& lifetime = allocation_plan.intervals[index];
      const size_t local = prepared.strict_problem.Buffers().size();
      INTERNAL_CHECK_SPAN(local <= std::numeric_limits<dsa::BufferId>::max(), func->span_)
          << "Too many allocation identities for DSA-RP";
      const auto id = static_cast<dsa::BufferId>(local);
      const auto align = alignment(lifetime);
      INTERNAL_CHECK_SPAN(
          prepared.strict_problem.AddBuffer({id, lifetime.size, align, ConvertLifetime(lifetime)}),
          lifetime.variable->span_)
          << "Invalid DSA-RP buffer " << id;
      buffer_by_interval[index] = id;
      prepared.variable_by_buffer.push_back(lifetime.variable);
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

  std::vector<RecognizedReusePenalty> pipeline_hazards;
  const std::vector<RecognizedReusePenalty> recognized =
      backend != nullptr ? RecognizeReusePenalties(func, allocation_plan, *backend, &pipeline_hazards)
                         : std::vector<RecognizedReusePenalty>{};
  const auto translate = [&](const std::vector<RecognizedReusePenalty>& source) {
    std::map<SpacePair, dsa::ReusePenalty> result;
    for (const auto& penalty : source) {
      const auto pair = local_pair(penalty.first_interval, penalty.second_interval);
      if (!pair) continue;
      const auto& [first, second] = pair->second;
      auto windows = penalty.windows;
      if (*buffer_by_interval[penalty.first_interval] != first) {
        for (auto& window : windows) std::swap(window.first, window.second);
      }
      const auto inserted =
          result.emplace(*pair, dsa::ReusePenalty{first, second, penalty.cost, std::move(windows)});
      INTERNAL_CHECK(inserted.second) << "Duplicate DSA-RP reuse relation";
    }
    return result;
  };
  const auto hazards = translate(pipeline_hazards);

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
    // turn it into a soft edge during relaxation.
    if (separation.IsPipelineOnly() && !first.lifetime.Overlaps(second.lifetime)) {
      INTERNAL_CHECK(!separation.pipeline_owners.empty()) << "DSA-RP pipeline separation has no stage owner";
      const auto hazard = hazards.find(*local);
      const dsa::Separation eligible{pair.first, pair.second};
      prepared.pipeline_pairs.push_back(eligible);
      if (hazard != hazards.end()) prepared.pipeline_hazard_pairs.push_back(hazard->second);
      prepared.pipeline_groups.insert(separation.pipeline_owners.begin(), separation.pipeline_owners.end());
    }
  }

  for (const auto& [key, penalty] : translate(recognized)) {
    const auto& [space, pair] = key;
    if (penalty.weight != 0) {
      INTERNAL_CHECK_SPAN(problems.at(space).strict_problem.AddReusePenalty(penalty), func->span_)
          << "Invalid DSA-RP penalty in " << MemorySpaceToString(space) << " between buffers " << pair.first
          << " and " << pair.second;
    }
  }

  return problems;
}

PipelineSolveResult SolveWithPipelineIntent(const PreparedProblem& prepared,
                                            uint64_t relaxed_pipeline_weight) {
  const dsa::CanonicalGreedySolver solver;
  auto strict = solver.Solve(prepared.strict_problem);
  const auto strict_status = strict.status;
  if (prepared.pipeline_pairs.empty() || strict_status == dsa::SolveStatus::kFeasible) {
    return {std::move(strict), std::nullopt, strict_status};
  }

  // Each eligible pair appears once, even when several pipeline groups own it.
  auto relaxed =
      prepared.strict_problem.RelaxSeparationsToPenalties(prepared.pipeline_pairs, relaxed_pipeline_weight);
  INTERNAL_CHECK(relaxed) << "DSA-RP pipeline relaxation failed for " << prepared.pipeline_pairs.size()
                          << " pairs at weight " << relaxed_pipeline_weight
                          << ": invalid separation or total penalty weight overflow";
  auto result = solver.Solve(*relaxed);
  return {std::move(result), std::move(relaxed), strict_status};
}

}  // namespace dsa_adapter
}  // namespace ir
}  // namespace pypto
