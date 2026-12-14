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

#include "reuse_candidates.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <map>
#include <optional>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/ir/memory_space.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "reuse_access_analysis.h"
#include "reuse_execution_order.h"
#include "reuse_frontier.h"
#include "reuse_handoff.h"

namespace pypto::ir::dsa_adapter::reuse_access {

namespace {
/// Shared promotion decision for one ordered allocation pair.
class PairPromoter {
 public:
  PairPromoter(const AllocationPlan& plan, const FrontierModels& models, const AccessAnalysis& analysis,
               CandidateTrace* trace, ReuseRecognitionWork* work)
      : plan_(plan), models_(models), analysis_(analysis), trace_(trace), work_(work) {
    // A correctness separation removes the pair from the model entirely, and a
    // pipeline-only separation is performance intent owned by the no-fit
    // relaxation. Neither may also carry a hazard penalty.
    for (const AllocationSeparation& separation : plan.separations) {
      separated_.insert(NormalizePair(separation.first, separation.second));
    }
  }

  /// Evaluate one unordered allocation pair exactly once.
  void Consider(size_t first, size_t second, std::vector<RecognizedReusePenalty>* penalties) {
    if (first == second) return;
    const PairKey pair = NormalizePair(first, second);
    if (!evaluated_.insert(pair).second) return;
    if (work_) ++work_->candidate_pairs;
    const bool recording = trace_ && trace_->requested == pair;
    if (recording) trace_->visited = true;
    if (separated_.count(pair) != 0) return;

    if (LifetimePairBlocker(plan_, pair)) return;

    auto handoff = FindPairHandoff(plan_, analysis_, models_, pair, work_);
    if (!handoff) return;
    if (recording) trace_->origin = handoff->origin;
    // The historical policy charges once per allocation pair, including when
    // more than one paired window overlaps.
    penalties->push_back({pair.first, pair.second, 1, std::move(handoff->windows), handoff->origin});
  }

 private:
  const AllocationPlan& plan_;
  const FrontierModels& models_;
  const AccessAnalysis& analysis_;
  CandidateTrace* trace_;
  ReuseRecognitionWork* work_;
  std::unordered_set<PairKey, PairKeyHash> separated_;
  std::unordered_set<PairKey, PairKeyHash> evaluated_;
};

/// Readable specification of the pair universe: every allocation pair. Used by
/// tests to pin the indexed sweep below.
std::vector<RecognizedReusePenalty> EnumerateAllPairs(const AllocationPlan& plan,
                                                      const FrontierModels& models,
                                                      const AccessAnalysis& analysis, CandidateTrace* trace) {
  PairPromoter promoter(plan, models, analysis, trace, nullptr);
  std::vector<RecognizedReusePenalty> penalties;
  for (size_t first = 0; first < models.legacy.size(); ++first) {
    for (size_t second = first + 1; second < models.legacy.size(); ++second) {
      promoter.Consider(first, second, &penalties);
    }
  }
  return penalties;
}

template <typename Visit>
void VisitIndexedResources(const FrontierModels& models, size_t interval, bool terminal, Visit visit) {
  std::array<bool, kResourceCount> visited{};
  for (const auto* model : {&models.legacy, &models.explicit_store, &models.operand_roles}) {
    if (model->empty()) continue;
    const auto& frontier = (*model)[interval];
    if (!terminal && frontier.conservative_initial_anchor) continue;
    for (size_t resource : terminal ? frontier.terminal_resources : frontier.initial_resources) {
      if (!std::exchange(visited[resource], true)) visit(resource);
    }
  }
  if (!models.directional.empty()) {
    const auto& role = models.directional[interval];
    const size_t resource =
        ResourceIndex(terminal ? AccessResource::OutboundDma : AccessResource::VectorCompute);
    if (!(terminal ? role.stores : role.initial_writes).empty() && !std::exchange(visited[resource], true)) {
      visit(resource);
    }
  }
}

/// Sweep each memory space for cross-resource candidates. The coarse test
/// last_use_point <= def_point includes touching lifetimes. PairPromoter
/// checks the effective read/write intervals before admitting a penalty.
std::vector<RecognizedReusePenalty> EnumerateIndexedSweep(const AllocationPlan& plan,
                                                          const FrontierModels& models,
                                                          const AccessAnalysis& analysis,
                                                          CandidateTrace* trace, ReuseRecognitionWork* work) {
  PairPromoter promoter(plan, models, analysis, trace, work);
  std::vector<RecognizedReusePenalty> penalties;

  std::map<MemorySpace, std::vector<size_t>> active_by_space;
  for (size_t index = 0; index < models.legacy.size(); ++index) {
    if (!models.legacy[index].complete &&
        (models.explicit_store.empty() || !models.explicit_store[index].complete) &&
        (models.operand_roles.empty() || !models.operand_roles[index].complete) &&
        (models.directional.empty() ||
         (models.directional[index].stores.empty() && models.directional[index].initial_writes.empty()))) {
      continue;
    }
    active_by_space[plan.intervals[index].memory_space].push_back(index);
  }

  for (auto& [space, active] : active_by_space) {
    static_cast<void>(space);
    std::vector<size_t> by_definition = active;
    std::vector<size_t> by_end = active;
    const auto definition_key = [&](size_t index) {
      return std::pair{plan.intervals[index].def_point, index};
    };
    const auto end_key = [&](size_t index) { return std::pair{plan.intervals[index].last_use_point, index}; };
    std::sort(by_definition.begin(), by_definition.end(),
              [&](size_t lhs, size_t rhs) { return definition_key(lhs) < definition_key(rhs); });
    std::sort(by_end.begin(), by_end.end(),
              [&](size_t lhs, size_t rhs) { return end_key(lhs) < end_key(rhs); });

    // Allocations whose lifetime has ended, bucketed by the resources they
    // expose on each side of a handoff.
    std::array<std::vector<size_t>, kResourceCount> terminal_bucket;
    std::array<std::vector<size_t>, kResourceCount> initial_bucket;
    size_t end_cursor = 0;
    for (size_t current : by_definition) {
      const int current_definition = plan.intervals[current].def_point;
      while (end_cursor < by_end.size() &&
             plan.intervals[by_end[end_cursor]].last_use_point <= current_definition) {
        const size_t closed = by_end[end_cursor++];
        VisitIndexedResources(models, closed, true,
                              [&](size_t resource) { terminal_bucket[resource].push_back(closed); });
        VisitIndexedResources(models, closed, false,
                              [&](size_t resource) { initial_bucket[resource].push_back(closed); });
      }

      // Forward handoff: a closed allocation hands its bytes to `current`.
      VisitIndexedResources(models, current, false, [&](size_t initial_resource) {
        for (size_t resource = 0; resource < kResourceCount; ++resource) {
          if (resource == initial_resource) continue;
          for (size_t prior : terminal_bucket[resource]) {
            promoter.Consider(prior, current, &penalties);
          }
        }
      });
      // Loop-carried handoff: `current` hands its bytes back to a closed
      // allocation's first write in the next iteration.
      VisitIndexedResources(models, current, true, [&](size_t terminal_resource) {
        for (size_t resource = 0; resource < kResourceCount; ++resource) {
          if (resource == terminal_resource) continue;
          for (size_t next : initial_bucket[resource]) {
            promoter.Consider(next, current, &penalties);
          }
        }
      });
    }
  }
  return penalties;
}

}  // namespace

std::vector<RecognizedReusePenalty> EnumerateCandidates(const AllocationPlan& plan,
                                                        const FrontierModels& models,
                                                        const AccessAnalysis& analysis,
                                                        ReuseEnumeration enumeration, CandidateTrace* trace,
                                                        ReuseRecognitionWork* work) {
  return enumeration == ReuseEnumeration::ReferenceAllPairs
             ? EnumerateAllPairs(plan, models, analysis, trace)
             : EnumerateIndexedSweep(plan, models, analysis, trace, work);
}
}  // namespace pypto::ir::dsa_adapter::reuse_access
