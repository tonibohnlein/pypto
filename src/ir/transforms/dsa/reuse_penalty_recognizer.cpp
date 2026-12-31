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

#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/dsa/access_footprint.h"
#include "src/ir/transforms/dsa/execution_analysis.h"
#include "src/ir/transforms/dsa/operation_effects.h"

namespace pypto {
namespace ir {
namespace dsa_adapter {
namespace {

// Index each eligible access once. The lifetime sweep takes O(N log N + E)
// for input size N and E examined cross-pipe endpoint pairs, including
// rejects. Compare uses bounded precomputed states, even across a backedge.
constexpr size_t kResourceCount = static_cast<size_t>(PipeType::ALL);
struct Endpoint {
  size_t interval;
  AccessId id;
};

using Buckets = std::array<std::vector<Endpoint>, kResourceCount>;

struct Endpoints {
  Buckets old;
  Buckets incoming;
};

struct PairKey {
  size_t first = 0;
  size_t second = 0;

  bool operator==(const PairKey& other) const { return first == other.first && second == other.second; }
};

struct PairKeyHash {
  size_t operator()(const PairKey& pair) const {
    const size_t first_hash = std::hash<size_t>{}(pair.first);
    const size_t second_hash = std::hash<size_t>{}(pair.second);
    return first_hash ^ (second_hash + 0x9e3779b9U + (first_hash << 6U) + (first_hash >> 2U));
  }
};

PairKey NormalizePair(size_t first, size_t second) {
  return first < second ? PairKey{first, second} : PairKey{second, first};
}

}  // namespace

void ReuseWindows::Add(size_t old_interval, size_t incoming_interval,
                       std::vector<dsa::PairedReuseWindow> windows) {
  if (windows.empty()) {
    // A whole-root witness subsumes every partial alternative.
    partial_.CoverWhole();
    return;
  }
  for (auto& window : windows) {
    if (old_interval > incoming_interval) std::swap(window.first, window.second);
    partial_.Add(window);
  }
}

bool ReuseWindows::Finish(std::vector<dsa::PairedReuseWindow>& windows) {
  return partial_.Finish(Order::Excluded, &windows) == Order::Exposed;
}

std::vector<RecognizedReusePenalty> RecognizeReusePenalties(
    const FunctionPtr& func, const AllocationPlan& allocation_plan, const backend::Backend& backend,
    std::vector<RecognizedReusePenalty>* pipeline_hazards) {
  if (pipeline_hazards) pipeline_hazards->clear();
  if (!func || allocation_plan.intervals.empty()) return {};

  ExecutionControl control;
  const auto sites = CollectOperationSites(func, backend, &control);
  const FootprintAnalysis footprints(backend, func, sites, IndexAllocationExtents(allocation_plan));
  if (!footprints.NativeDsaRP()) return {};
  const ExecutionAnalysis execution(backend, func, control, sites, footprints);
  const bool debug = LoggerManager::GetLevel() <= LogLevel::DEBUG;

  std::unordered_map<const Var*, size_t> interval_by_base;
  std::map<MemorySpace, std::vector<size_t>> intervals_by_space;
  std::vector<Endpoints> endpoints(allocation_plan.intervals.size());
  for (size_t index = 0; index < allocation_plan.intervals.size(); ++index) {
    const auto& interval = allocation_plan.intervals[index];
    const auto tile = As<TileType>(interval.variable->GetType());
    if (!tile || !tile->memref_) continue;
    interval_by_base.emplace(GetDefinedMemRef(tile)->base_.get(), index);
    intervals_by_space[interval.memory_space].push_back(index);
  }
  for (const auto& endpoint : execution.Endpoints()) {
    const auto found = interval_by_base.find(endpoint.root);
    if (debug) {
      LOG_DEBUG << "DSA-RP interval site=" << endpoint.id.site << " access=" << endpoint.id.access
                << " incoming=" << endpoint.incoming << " matched="
                << (found != interval_by_base.end() &&
                    allocation_plan.intervals[found->second].memory_space == endpoint.space);
      if (found != interval_by_base.end()) {
        const auto& interval = allocation_plan.intervals[found->second];
        LOG_DEBUG << "DSA-RP lifetime interval=" << found->second << " def=" << interval.def_point
                  << " last=" << interval.last_use_point;
      }
    }
    if (found == interval_by_base.end() ||
        allocation_plan.intervals[found->second].memory_space != endpoint.space)
      continue;
    auto& buckets = endpoints[found->second];
    buckets.old[endpoint.pipe].push_back({found->second, endpoint.id});
    if (endpoint.incoming) buckets.incoming[endpoint.pipe].push_back({found->second, endpoint.id});
  }

  std::unordered_map<PairKey, bool, PairKeyHash> separated;
  separated.reserve(allocation_plan.separations.size());
  for (const AllocationSeparation& separation : allocation_plan.separations) {
    separated.emplace(NormalizePair(separation.first, separation.second), separation.IsPipelineOnly());
  }

  // Preserve discovery order. Each comparison contributes at most kMaxRanges
  // witnesses, so even provisional overflow costs O(E) storage and work.
  std::vector<std::pair<PairKey, ReuseWindows>> candidates;
  std::unordered_map<PairKey, size_t, PairKeyHash> recognized;
  const auto compare = [&](const Endpoint& old, const Endpoint& incoming) {
    const auto pair = NormalizePair(old.interval, incoming.interval);
    if (pair.first == pair.second) return;
    const auto hard = separated.find(pair);
    const auto found = recognized.find(pair);
    if (hard != separated.end() && (!pipeline_hazards || !hard->second)) return;
    if (found != recognized.end() && candidates[found->second].second.Whole()) return;
    std::vector<dsa::PairedReuseWindow> windows;
    if (execution.Compare(old.id, incoming.id, &windows) != Order::Exposed) return;
    const size_t index = found == recognized.end() ? candidates.size() : found->second;
    if (index == candidates.size()) {
      recognized.emplace(pair, index);
      candidates.emplace_back(pair, ReuseWindows{});
    }
    candidates[index].second.Add(old.interval, incoming.interval, std::move(windows));
  };

  for (auto& [space, indices] : intervals_by_space) {
    static_cast<void>(space);
    std::vector<size_t> by_definition = indices;
    std::vector<size_t> by_end = std::move(indices);
    const auto def_key = [&](size_t index) {
      return std::pair{allocation_plan.intervals[index].def_point, index};
    };
    const auto end_key = [&](size_t index) {
      return std::pair{allocation_plan.intervals[index].last_use_point, index};
    };
    std::sort(by_definition.begin(), by_definition.end(),
              [&](size_t lhs, size_t rhs) { return def_key(lhs) < def_key(rhs); });
    std::sort(by_end.begin(), by_end.end(),
              [&](size_t lhs, size_t rhs) { return end_key(lhs) < end_key(rhs); });

    size_t end_cursor = 0;
    Endpoints reusable;
    for (size_t current : by_definition) {
      const auto definition = allocation_plan.intervals[current].def_point;
      while (end_cursor < by_end.size() &&
             allocation_plan.intervals[by_end[end_cursor]].last_use_point <= definition) {
        const auto& prior = endpoints[by_end[end_cursor++]];
        for (size_t pipe = 0; pipe < kResourceCount; ++pipe) {
          reusable.old[pipe].insert(reusable.old[pipe].end(), prior.old[pipe].begin(), prior.old[pipe].end());
          reusable.incoming[pipe].insert(reusable.incoming[pipe].end(), prior.incoming[pipe].begin(),
                                         prior.incoming[pipe].end());
        }
      }

      // Lifetimes admit reuse in either dynamic direction. Only the
      // execution index can say which endpoint actually precedes the other.
      const auto& next = endpoints[current];
      for (size_t from = 0; from < kResourceCount; ++from) {
        for (size_t to = 0; to < kResourceCount; ++to) {
          if (from == to) continue;
          for (const auto& write : next.incoming[to]) {
            for (const auto& old : reusable.old[from]) compare(old, write);
          }
          for (const auto& old : next.old[from]) {
            for (const auto& write : reusable.incoming[to]) compare(old, write);
          }
        }
      }
    }
  }
  std::vector<RecognizedReusePenalty> penalties;
  for (auto& [pair, candidate] : candidates) {
    RecognizedReusePenalty penalty{pair.first, pair.second, 1};
    if (!candidate.Finish(penalty.windows)) continue;
    auto& output = separated.count(pair) ? *pipeline_hazards : penalties;
    output.push_back(std::move(penalty));
  }
  return penalties;
}

}  // namespace dsa_adapter
}  // namespace ir
}  // namespace pypto
