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
#include <memory>
#include <optional>
#include <set>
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
#include "pypto/ir/transforms/dsa/dsa_allocation_decision.h"
#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "pypto/ir/transforms/utils/lifetime_analysis.h"
#include "pypto/ir/transforms/utils/memref_collectors.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/dsa/reuse_penalty_policy.h"

namespace pypto {
namespace ir {
namespace dsa_adapter {
namespace {

dsa::PoolId ToPoolId(MemorySpace space) { return static_cast<dsa::PoolId>(space); }

std::pair<dsa::BufferId, dsa::BufferId> CanonicalPair(dsa::BufferId first, dsa::BufferId second) {
  return first < second ? std::make_pair(first, second) : std::make_pair(second, first);
}

uint64_t SaturatingAdd(uint64_t first, uint64_t second) {
  return first > std::numeric_limits<uint64_t>::max() - second ? std::numeric_limits<uint64_t>::max()
                                                               : first + second;
}

void LowerMatPreference(const MatTransferPreference& evidence,
                        const std::vector<std::optional<dsa::BufferId>>& buffers, PreparedProblem& prepared) {
  auto& problem = prepared.strict_problem;
  const auto pool = std::find_if(problem.pools.begin(), problem.pools.end(),
                                 [](const auto& p) { return p.id == ToPoolId(MemorySpace::Mat); });
  if (pool == problem.pools.end() || pool->capacity != 2 * evidence.boundary ||
      !pool->reserved_ranges.empty())
    return;
  dsa::AddressPreference preference;
  preference.boundary = evidence.boundary;
  std::set<dsa::BufferId> roots;
  for (auto id : evidence.roots) {
    if (!buffers.at(id)) return;
    roots.insert(*buffers[id]);
  }
  for (const auto& pair : prepared.pipeline_pairs) {
    if (roots.count(pair.first) || roots.count(pair.second)) preference.required_disjoint.push_back(pair);
  }
  for (const auto& [id, label] : evidence.slots) {
    if (!buffers.at(id)) return;
    preference.slots.push_back({*buffers[id], label});
  }
  for (const auto& [a, b] : evidence.opposite_sides) {
    preference.opposite_sides.push_back({buffers.at(a).value(), buffers.at(b).value()});
  }
  for (const auto& [a, b] : evidence.avoid_overlap) {
    preference.avoid_overlap.push_back({buffers.at(a).value(), buffers.at(b).value()});
  }
  problem.address_preference = std::move(preference);
}

}  // namespace

PreparedProblem BuildProblem(const FunctionPtr& func, const AllocationPlan& allocation_plan,
                             const MemoryAllocatorPolicy& policy,
                             const std::unordered_map<MemorySpace, uint64_t>& reserved_end_by_space,
                             const backend::Backend* backend, const ReuseRecognition& recognition,
                             DsaAllocationDecision* decision) {
  INTERNAL_CHECK(func != nullptr) << "DSA-RP cannot analyze a null function";

  const auto mx_bases = memref_collectors::CollectMxFp8Bases(func->body_);
  PreparedProblem prepared;
  std::vector<std::optional<dsa::BufferId>> buffer_by_interval(allocation_plan.intervals.size());
  std::map<MemorySpace, dsa::Pool> pools;
  std::map<MemorySpace, uint64_t> fallback_capacity;

  for (size_t index = 0; index < allocation_plan.intervals.size(); ++index) {
    const LifetimeInterval& lifetime = allocation_plan.intervals[index];
    if (lifetime.memory_space == MemorySpace::DDR || !policy.ShouldAllocate(lifetime.memory_space)) {
      continue;
    }

    INTERNAL_CHECK(prepared.strict_problem.buffers.size() <=
                   static_cast<size_t>(std::numeric_limits<dsa::BufferId>::max()))
        << "Too many allocation identities for DSA-RP";
    const auto id = static_cast<dsa::BufferId>(prepared.strict_problem.buffers.size());
    const auto tile_type = As<TileType>(lifetime.variable->GetType());
    INTERNAL_CHECK_SPAN(tile_type != nullptr && tile_type->memref_.has_value(), lifetime.variable->span_)
        << "DSA-RP expected representative '" << lifetime.variable->name_hint_ << "' to carry a MemRef";
    const MemRefPtr memref = GetDefinedMemRef(tile_type);

    const uint64_t alignment =
        std::max<uint64_t>(mx_bases.count(memref->base_.get()) ? kMxFp8OperandAlignment : 1,
                           policy.AlignAddress(1, lifetime.memory_space));
    prepared.strict_problem.buffers.push_back({id, lifetime.size, alignment, ToPoolId(lifetime.memory_space),
                                               allocation_plan.effective_lifetimes[index]});
    buffer_by_interval[index] = id;
    if (decision) decision->buffer_origins.push_back({id, index, lifetime.variable->name_hint_});

    const auto inserted = prepared.buffer_id_by_base.emplace(memref->base_.get(), id);
    INTERNAL_CHECK_SPAN(inserted.second, lifetime.variable->span_)
        << "DSA-RP produced duplicate allocation identity for base '" << memref->base_->name_hint_ << "'";

    dsa::Pool& pool = pools[lifetime.memory_space];
    pool.id = ToPoolId(lifetime.memory_space);
    const auto reserved = reserved_end_by_space.find(lifetime.memory_space);
    if (reserved != reserved_end_by_space.end() && reserved->second > 0 && pool.reserved_ranges.empty()) {
      pool.reserved_ranges.push_back({0, reserved->second});
      fallback_capacity[lifetime.memory_space] = reserved->second;
    }
    const uint64_t aligned_size = (lifetime.size + alignment - 1) & ~(alignment - 1);
    fallback_capacity[lifetime.memory_space] =
        SaturatingAdd(fallback_capacity[lifetime.memory_space], aligned_size);
  }

  for (auto& [space, pool] : pools) {
    const uint64_t capacity = backend ? backend->GetMemSize(space) : 0;
    pool.capacity = capacity > 0 ? capacity : fallback_capacity[space];
    prepared.strict_problem.pools.push_back(std::move(pool));
  }

  using BufferPair = std::pair<dsa::BufferId, dsa::BufferId>;
  std::map<BufferPair, std::set<AllocationSeparationReason>> hard_reasons;
  for (const AllocationSeparation& separation : allocation_plan.separations) {
    INTERNAL_CHECK(separation.first < buffer_by_interval.size() &&
                   separation.second < buffer_by_interval.size())
        << "DSA-RP separation references an out-of-range interval";
    const std::optional<dsa::BufferId> first_buffer = buffer_by_interval[separation.first];
    const std::optional<dsa::BufferId> second_buffer = buffer_by_interval[separation.second];
    if (!first_buffer.has_value() || !second_buffer.has_value()) {
      continue;
    }
    const BufferPair pair = CanonicalPair(*first_buffer, *second_buffer);
    // Physical memory spaces are independent DSA problems. A relation between
    // two spaces cannot constrain reuse because those addresses never alias.
    if (prepared.strict_problem.buffers[pair.first].pool !=
        prepared.strict_problem.buffers[pair.second].pool) {
      continue;
    }
    auto& reasons = hard_reasons[pair];
    INTERNAL_CHECK(!separation.reasons.empty()) << "DSA-RP separation must carry at least one typed reason";
    reasons.insert(separation.reasons.begin(), separation.reasons.end());
  }
  for (const auto& [pair, reasons] : hard_reasons) {
    prepared.strict_problem.separations.push_back({pair.first, pair.second});
    if (decision) decision->strict_separation_reasons.emplace_back(reasons.begin(), reasons.end());
    const dsa::Buffer& first = prepared.strict_problem.buffers[pair.first];
    const dsa::Buffer& second = prepared.strict_problem.buffers[pair.second];
    // A pipeline relation between co-live buffers is redundant with ordinary
    // DSA interference. It can never become legal physical reuse, so do not
    // turn it into a soft edge during the bounded fallback.
    if (reasons.size() == 1 && reasons.count(AllocationSeparationReason::PipelineStage) != 0 &&
        !first.lifetime.Overlaps(second.lifetime)) {
      prepared.pipeline_pairs.push_back({pair.first, pair.second});
    }
  }

  // Demotable pairs were emitted in canonical buffer-pair order above.
  for (const auto& witness : recognition.pipeline_turnovers) {
    const auto& terminal = buffer_by_interval.at(witness.terminal_interval);
    const auto& initial = buffer_by_interval.at(witness.initial_interval);
    if (!terminal || !initial) continue;
    const auto pair = CanonicalPair(*terminal, *initial);
    const auto allowed = std::lower_bound(prepared.pipeline_pairs.begin(), prepared.pipeline_pairs.end(),
                                          pair, [](const dsa::Separation& edge, BufferPair key) {
                                            return BufferPair{edge.first, edge.second} < key;
                                          });
    if (allowed == prepared.pipeline_pairs.end() || std::make_pair(allowed->first, allowed->second) != pair) {
      continue;
    }
    prepared.guarded_scratch_pairs.insert(pair);
    if (decision) decision->pipeline_turnovers.push_back(witness);
  }

  std::set<BufferPair> same_base_or_disjoint;
  for (const AllocationSameBaseOrDisjoint& relation : allocation_plan.same_base_or_disjoint) {
    INTERNAL_CHECK(relation.first < buffer_by_interval.size() && relation.second < buffer_by_interval.size())
        << "DSA-RP same-base-or-disjoint relation references an out-of-range interval";
    const auto& first_id = buffer_by_interval[relation.first];
    const auto& second_id = buffer_by_interval[relation.second];
    if (!first_id.has_value() || !second_id.has_value()) continue;
    const BufferPair pair = CanonicalPair(first_id.value(), second_id.value());
    if (prepared.strict_problem.buffers[pair.first].pool !=
        prepared.strict_problem.buffers[pair.second].pool) {
      continue;
    }
    same_base_or_disjoint.insert(pair);
  }
  for (const BufferPair& pair : same_base_or_disjoint) {
    prepared.strict_problem.same_base_or_disjoint.push_back({pair.first, pair.second});
  }

  // The recognizer already returns one relation per unordered pair, sorted and
  // normalized, and interval -> buffer is injective, so distinct interval
  // pairs cannot collide into one buffer pair. Accumulating them through a map
  // would merge nothing and re-derive an order we were handed.
  prepared.strict_problem.reuse_penalties.reserve(recognition.penalties.size());
  for (const RecognizedReusePenalty& penalty : recognition.penalties) {
    INTERNAL_CHECK(penalty.first_interval < buffer_by_interval.size() &&
                   penalty.second_interval < buffer_by_interval.size())
        << "DSA-RP recognizer returned an out-of-range interval";
    const std::optional<dsa::BufferId> first_buffer = buffer_by_interval[penalty.first_interval];
    const std::optional<dsa::BufferId> second_buffer = buffer_by_interval[penalty.second_interval];
    if (!first_buffer.has_value() || !second_buffer.has_value() || penalty.cost == 0) {
      continue;
    }
    const BufferPair pair = CanonicalPair(*first_buffer, *second_buffer);
    const auto& first = prepared.strict_problem.buffers[pair.first];
    const auto& second = prepared.strict_problem.buffers[pair.second];
    if (first.pool != second.pool || first.lifetime.Overlaps(second.lifetime)) continue;
    auto windows = penalty.windows;
    if (pair.first != *first_buffer) {
      for (auto& window : windows) std::swap(window.first, window.second);
    }
    prepared.strict_problem.reuse_penalties.push_back(
        {pair.first, pair.second, penalty.cost, std::move(windows)});
  }

  if (recognition.mat_preference) {
    LowerMatPreference(*recognition.mat_preference, buffer_by_interval, prepared);
  }
  return prepared;
}

dsa::DsaProblem RelaxPipelineIntent(const PreparedProblem& prepared, DsaAllocationDecision* decision) {
  return reuse_access::PricePipelineRelaxation(prepared.strict_problem, prepared.pipeline_pairs,
                                               prepared.guarded_scratch_pairs, decision);
}

std::vector<std::pair<const MemRef*, MemRefPtr>> BuildMemRefReplacements(
    const PreparedProblem& prepared, const dsa::DsaSolution& solution,
    const std::vector<MemRefWithSpace>& memrefs, const MemoryAllocatorPolicy& policy,
    const RelativeMemRefOffsets& relative_offsets) {
  std::vector<std::pair<const MemRef*, MemRefPtr>> replacements;
  replacements.reserve(memrefs.size());
  for (const auto& [old_memref, memory_space] : memrefs) {
    if (memory_space == MemorySpace::DDR || !policy.ShouldAllocate(memory_space)) {
      continue;
    }
    const auto buffer = prepared.buffer_id_by_base.find(old_memref->base_.get());
    INTERNAL_CHECK_SPAN(buffer != prepared.buffer_id_by_base.end(), old_memref->span_)
        << "DSA-RP writeback could not find allocation base '" << old_memref->base_->name_hint_ << "'";
    const uint64_t* offset = solution.Find(buffer->second);
    INTERNAL_CHECK_SPAN(offset != nullptr, old_memref->span_)
        << "DSA-RP writeback has no placement for buffer " << buffer->second;

    // A symbolic offset is kept for every base, not only declared allocations:
    // see MakeAbsoluteMemRefAddress.
    auto new_memref = std::make_shared<MemRef>(
        old_memref->name_hint_, old_memref->base_,
        MakeAbsoluteMemRefAddress(*offset, old_memref, relative_offsets), old_memref->size_,
        old_memref->span_, old_memref->is_pinned_, old_memref->slot_count_, old_memref->slot_index_);
    replacements.emplace_back(old_memref.get(), std::move(new_memref));
  }

  return replacements;
}

}  // namespace dsa_adapter
}  // namespace ir
}  // namespace pypto
