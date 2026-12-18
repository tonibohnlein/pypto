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

#include "src/ir/transforms/dsa/reuse_candidates.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/ir/memory_space.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "src/ir/transforms/dsa/reuse_access_analysis.h"
#include "src/ir/transforms/dsa/reuse_execution_order.h"
#include "src/ir/transforms/dsa/reuse_frontier.h"
#include "src/ir/transforms/dsa/reuse_handoff.h"
#include "src/ir/transforms/dsa/reuse_penalty_policy.h"
#include "src/ir/transforms/dsa/reuse_witness.h"

namespace pypto::ir::dsa_adapter::reuse_access {

namespace {
// Multiple resource buckets can expose the same pair. Visit it once
// regardless of whether the handoff analysis produces evidence.
class PairSearch {
 public:
  PairSearch(ReusePenaltyPolicy& policy, const AllocationPlan& plan, const AccessFrontiers& models,
             const AccessAnalysis& analysis, PairObservations* trace, ReuseRecognitionWork* work)
      : policy_(policy), plan_(plan), models_(models), analysis_(analysis), trace_(trace), work_(work) {}

  void Consider(size_t first, size_t second) {
    if (first == second) return;
    const PairKey pair = NormalizePair(first, second);
    if (!evaluated_.insert(pair).second) return;
    MarkVisited(pair);
    if (!policy_.Eligible(pair)) return;
    if (auto handoff = FindPairHandoff(plan_, analysis_, models_, pair, work_)) {
      policy_.Submit(pair, std::move(*handoff));
    }
  }

  void ConsiderExtension(size_t old, size_t next) {
    const auto& terminal = models_.roots[old].directional;
    const auto& initial = models_.roots[next].directional;
    if (terminal.domain != initial.domain || terminal.stores.empty() || initial.extended_writes.empty() ||
        terminal.stores.front().access->endpoint.loop_stack !=
            initial.extended_writes.front()->endpoint.loop_stack ||
        !HasStrictForwardGap(plan_, old, next)) {
      return;
    }
    const auto pair = NormalizePair(old, next);
    if (!evaluated_.count(pair)) MarkVisited(pair);
    if (!policy_.Eligible(pair)) return;
    if (auto handoff = DirectionalPenalty(plan_, analysis_, terminal, initial, old, next, work_, true)) {
      extensions_.emplace_back(pair, std::move(*handoff));
    }
  }

  std::vector<std::pair<PairKey, PairHandoff>> TakeExtensions() && { return std::move(extensions_); }

 private:
  void MarkVisited(PairKey pair) {
    if (work_) ++work_->candidate_pairs;
    if (trace_) {
      const auto it = trace_->find(pair);
      if (it != trace_->end()) it->second.visited = true;
    }
  }

  ReusePenaltyPolicy& policy_;
  const AllocationPlan& plan_;
  const AccessFrontiers& models_;
  const AccessAnalysis& analysis_;
  PairObservations* trace_;
  ReuseRecognitionWork* work_;
  std::unordered_set<PairKey, PairKeyHash> evaluated_;
  std::vector<std::pair<PairKey, PairHandoff>> extensions_;
};

template <typename Visit>
void VisitIndexedResources(const AccessFrontiers& models, size_t interval, bool terminal, Visit visit) {
  const auto& root = models.roots[interval];
  const auto& resources = terminal ? root.terminal_resources : root.initial_resources;
  const bool whole = terminal || !root.conservative_initial_anchor;
  if (whole) {
    for (size_t resource : resources) visit(resource);
  }
  if (terminal ? root.directional.stores.empty() : root.directional.initial_writes.empty()) return;
  const size_t resource =
      ResourceIndex(terminal ? AccessResource::OutboundDma : AccessResource::VectorCompute);
  if (!whole || std::find(resources.begin(), resources.end(), resource) == resources.end()) visit(resource);
}

/// Sweep each memory space for cross-resource candidates. The coarse test
/// last_use_point <= def_point includes touching lifetimes. The policy
/// checks the effective intervals before requesting a handoff.
void EnumerateIndexedSweep(const AllocationPlan& plan, const AccessFrontiers& models, PairSearch& search) {
  std::map<MemorySpace, std::vector<size_t>> active_by_space;
  for (size_t index = 0; index < models.roots.size(); ++index) {
    const auto& root = models.roots[index];
    if (!root.complete && root.directional.stores.empty() && root.directional.initial_writes.empty() &&
        root.directional.extended_writes.empty()) {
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
    // Index by the last region touched, so an unconditional ALL closes
    // earlier buckets before pair deduplication. No top-level fence can
    // intervene between visits to the same loop.
    using Bucket = std::map<size_t, std::vector<size_t>>;
    std::array<Bucket, kResourceCount> terminal_bucket;
    std::array<Bucket, kResourceCount> initial_bucket;
    // Supplemental candidates share the sweep, but only pair with terminal
    // stores in the visit scope used to reserve their endpoint work.
    std::map<std::vector<size_t>, Bucket> extension_terminal_bucket;
    size_t end_cursor = 0;
    for (size_t current : by_definition) {
      const int current_definition = plan.intervals[current].def_point;
      while (end_cursor < by_end.size() &&
             plan.intervals[by_end[end_cursor]].last_use_point <= current_definition) {
        const size_t closed = by_end[end_cursor++];
        const auto region = models.roots[closed].last_region;
        VisitIndexedResources(models, closed, true,
                              [&](size_t resource) { terminal_bucket[resource][region].push_back(closed); });
        VisitIndexedResources(models, closed, false,
                              [&](size_t resource) { initial_bucket[resource][region].push_back(closed); });
        const auto& terminal = models.roots[closed].directional;
        if (terminal.domain == VisitDomain::Single && !terminal.stores.empty()) {
          extension_terminal_bucket[terminal.stores.front().access->endpoint.loop_stack][region].push_back(
              closed);
        }
      }

      auto visit = [&](const Bucket& bucket, auto consider) {
        for (auto it = bucket.lower_bound(models.roots[current].first_region); it != bucket.end(); ++it) {
          for (size_t prior : it->second) (search.*consider)(prior, current);
        }
      };
      // Forward handoff: a closed allocation hands its bytes to `current`.
      VisitIndexedResources(models, current, false, [&](size_t initial_resource) {
        for (size_t resource = 0; resource < kResourceCount; ++resource) {
          if (resource == initial_resource) continue;
          visit(terminal_bucket[resource], &PairSearch::Consider);
        }
      });
      // Loop-carried handoff: `current` hands its bytes back to a closed
      // allocation's first write in the next iteration.
      VisitIndexedResources(models, current, true, [&](size_t terminal_resource) {
        for (size_t resource = 0; resource < kResourceCount; ++resource) {
          if (resource == terminal_resource) continue;
          visit(initial_bucket[resource], &PairSearch::Consider);
        }
      });
      const auto& extensions = models.roots[current].directional.extended_writes;
      if (!extensions.empty()) {
        const auto it = extension_terminal_bucket.find(extensions.front()->endpoint.loop_stack);
        if (it != extension_terminal_bucket.end()) {
          visit(it->second, &PairSearch::ConsiderExtension);
        }
      }
    }
  }
}

}  // namespace

std::vector<std::pair<PairKey, PairHandoff>> EnumerateCandidates(
    ReusePenaltyPolicy& policy, const AllocationPlan& plan, const AccessFrontiers& models,
    const AccessAnalysis& analysis, ReuseEnumeration enumeration, PairObservations* trace,
    ReuseRecognitionWork* work) {
  const bool reference = enumeration == ReuseEnumeration::ReferenceAllPairs;
  PairSearch search(policy, plan, models, analysis, trace, reference ? nullptr : work);
  if (!reference) {
    EnumerateIndexedSweep(plan, models, search);
  } else {
    for (size_t first = 0; first < models.roots.size(); ++first) {
      for (size_t second = first + 1; second < models.roots.size(); ++second) {
        search.Consider(first, second);
        const auto [old, next] = LifetimeOrder(plan, {first, second});
        search.ConsiderExtension(old, next);
      }
    }
  }
  return std::move(search).TakeExtensions();
}
}  // namespace pypto::ir::dsa_adapter::reuse_access
