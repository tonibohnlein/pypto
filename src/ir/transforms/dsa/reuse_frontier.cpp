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

#include "reuse_frontier.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "reuse_access_analysis.h"
#include "reuse_access_contracts.h"
#include "reuse_access_facts.h"
#include "reuse_control_flow.h"
#include "reuse_directional.h"
#include "reuse_execution_order.h"
#include "reuse_execution_paths.h"
#include "reuse_guarded_transfer.h"

namespace pypto::ir::dsa_adapter::reuse_access {

namespace {
/// True when `earlier`'s access is guaranteed to finish before `later`'s
/// begins. Reachability alone is not enough: a resource's issue chain runs
/// through both arms of a branch, so it can connect two accesses that never
/// execute together. Mutually exclusive accesses order neither way.
bool CompletionOrdered(const OrderIndex& order, const AccessEndpoint& earlier, const AccessEndpoint& later) {
  // A break, continue or conditional return can bypass a lexically later
  // access, even when its branch ancestry covers the earlier one.
  if (earlier.preceding_early_exits != later.preceding_early_exits) return false;
  if (!ControlPathsCompatible(earlier.branch_path, later.branch_path, std::nullopt)) return false;
  return order.HappensBefore(earlier.node, later.node);
}

auto ProjectedEndpointKey(const AccessEndpoint& access) {
  return std::tie(access.route.resource, access.memory_space, access.branch_path, access.loop_stack,
                  access.preceding_early_exits, access.range_known, access.byte_offset, access.byte_size);
}

/// Maximal accesses under happens-before: those no other access follows.
std::vector<AccessEndpoint> BuildTerminalFrontier(const std::vector<AccessEndpoint>& accesses,
                                                  const OrderIndex& order, ReuseRecognitionWork* work) {
  // One representative per (resource, control path, byte range): the latest on
  // its chain dominates the others by chain order.
  using FrontierKey = std::tuple<AccessResource, MemorySpace, std::vector<BranchChoice>, std::vector<size_t>,
                                 size_t, bool, uint64_t, uint64_t>;
  std::map<FrontierKey, AccessEndpoint> representatives;
  for (const AccessEndpoint& access : accesses) {
    const FrontierKey key = ProjectedEndpointKey(access);
    const auto found = representatives.find(key);
    if (work && found != representatives.end()) ++work->frontier_dominance_comparisons;
    if (found == representatives.end() ||
        order.ChainIndexOf(found->second.node) <= order.ChainIndexOf(access.node)) {
      representatives[key] = access;
    }
  }

  std::vector<AccessEndpoint> candidates;
  candidates.reserve(representatives.size());
  for (auto& [key, access] : representatives) {
    static_cast<void>(key);
    candidates.push_back(std::move(access));
  }

  // A candidate is maximal when no other candidate follows it. The set is one
  // entry per (resource, control path, byte range), so it is far smaller than
  // the access list and this stays cheap even though it is pairwise.
  std::vector<AccessEndpoint> maximal;
  maximal.reserve(candidates.size());
  for (const AccessEndpoint& candidate : candidates) {
    const bool dominated =
        std::any_of(candidates.begin(), candidates.end(), [&](const AccessEndpoint& other) {
          if (work) ++work->frontier_dominance_comparisons;
          // A later access in an optional arm cannot discharge a prior
          // access on executions that bypass the arm.
          return CompletionOrdered(order, candidate, other) && CoversControlPath(other, candidate);
        });
    if (!dominated) maximal.push_back(candidate);
  }
  return maximal;
}

/// Minimal accesses under happens-before. Axiom A3 requires each of them to
/// define the allocation; a minimal read leaves initialization unproven.
std::vector<AccessEndpoint> BuildInitialWriteFrontier(const std::vector<AccessEndpoint>& accesses,
                                                      const OrderIndex& order, bool* conservative_anchor,
                                                      bool require_initial_path_coverage,
                                                      ReuseRecognitionWork* work) {
  if (conservative_anchor != nullptr) *conservative_anchor = false;
  if (accesses.empty()) return {};

  // A source-order "first access" is not sufficient inside structured control:
  // two writes in opposite branches are both minimal. Keep the whole antichain.
  std::vector<AccessEndpoint> minimal;
  for (const AccessEndpoint& access : accesses) {
    const bool has_predecessor =
        std::any_of(accesses.begin(), accesses.end(), [&](const AccessEndpoint& other) {
          if (work) ++work->frontier_dominance_comparisons;
          return CompletionOrdered(order, other, access) &&
                 (!require_initial_path_coverage || CoversControlPath(other, access));
        });
    if (!has_predecessor) minimal.push_back(access);
  }

  INTERNAL_CHECK(!minimal.empty()) << "Internal error: a finite access order has no minimal access";
  // Axiom A3 requires every minimal access to define the allocation. A minimal
  // read leaves initialization unproven, so the allocation must not be reused
  // as a penalty target.
  if (conservative_anchor != nullptr) {
    *conservative_anchor = std::any_of(minimal.begin(), minimal.end(), [](const AccessEndpoint& access) {
      return access.access_kind != AccessKind::Write;
    });
  }
  return minimal;
}

std::vector<size_t> DistinctResources(const std::vector<AccessEndpoint>& accesses) {
  std::set<size_t> resources;
  for (const AccessEndpoint& access : accesses) resources.insert(ResourceIndex(access.route.resource));
  return {resources.begin(), resources.end()};
}

// Refine the union at a join when it is small enough to retain per-terminal
// guards. Larger frontiers retain all possible terminals. No IR is revisited.
constexpr size_t kProjectedSummaryAccessLimit = 32;

void RefineTerminalPaths(AllocationFrontier& frontier, const OrderIndex& order, ReuseRecognitionWork* work) {
  auto& terminals = frontier.terminal;
  if (terminals.size() > kProjectedSummaryAccessLimit) {
    if (work) ++work->bounded_analysis_fallbacks;
    return;
  }
  if (std::none_of(terminals.begin(), terminals.end(),
                   [](const AccessEndpoint& access) { return !access.branch_path.empty(); })) {
    return;
  }
  for (const auto& old : terminals) {
    for (const auto& next : terminals) {
      if (next.branch_path.empty() || old.loop_stack != next.loop_stack) continue;
      if (work) ++work->frontier_dominance_comparisons;
      if (!CompletionOrdered(order, old, next)) continue;
      frontier.retired_on[old.node].Add(next.branch_path);
    }
  }
  terminals.erase(std::remove_if(terminals.begin(), terminals.end(),
                                 [&](const AccessEndpoint& access) {
                                   const auto found = frontier.retired_on.find(access.node);
                                   return found != frontier.retired_on.end() &&
                                          found->second.Covers(access.branch_path);
                                 }),
                  terminals.end());
}

AllocationFrontier BuildFrontier(const AllocationAccessSummary& summary, const OrderIndex& order,
                                 bool require_initial_path_coverage, ReuseRecognitionWork* work) {
  AllocationFrontier frontier;
  if (summary.unsupported_accesses != 0 || summary.accesses.empty()) return frontier;
  frontier.complete = true;
  frontier.terminal = BuildTerminalFrontier(summary.accesses, order, work);
  frontier.initial_write = BuildInitialWriteFrontier(
      summary.accesses, order, &frontier.conservative_initial_anchor, require_initial_path_coverage, work);
  RefineTerminalPaths(frontier, order, work);
  frontier.terminal_resources = DistinctResources(frontier.terminal);
  frontier.initial_resources = DistinctResources(frontier.initial_write);
  return frontier;
}

// This bounded whole-root transfer walks guarded occurrences in statement
// order in the frozen explicit-store projection. A site keeps its branch tags:
// an access in an optional arm cannot retire an earlier site on the bypass,
// and an initial access can be suppressed only by a predecessor covering its
// path. Opposite arms therefore remain separate at the implicit join. The
// resource index supplies the historical completion relation; this is not a
// general region summary or a new completion proof. Loop joins are deferred.
constexpr size_t kProjectedSummaryDepthLimit = 16;

const char* ProjectedSummaryFallback(const AllocationAccessSummary& summary) {
  if (summary.unsupported_accesses || summary.accesses.empty()) return "incomplete";
  if (summary.accesses.size() > kProjectedSummaryAccessLimit) return "access_limit";
  for (const auto& access : summary.accesses) {
    if (!access.loop_stack.empty()) return "loop";
    if (access.branch_path.size() > kProjectedSummaryDepthLimit) return "control_depth";
  }
  return nullptr;
}

AllocationFrontier BuildBoundedGuardedTransfer(const AllocationAccessSummary& summary,
                                               const OrderIndex& order, ReuseRecognitionWork* work) {
  AllocationFrontier frontier;
  if (summary.unsupported_accesses || summary.accesses.empty()) return frontier;
  frontier.complete = true;
  std::vector<size_t> sequence;
  sequence.reserve(summary.accesses.size());
  for (size_t i = 0; i < summary.accesses.size(); ++i) sequence.push_back(i);
  std::stable_sort(sequence.begin(), sequence.end(), [&](size_t lhs, size_t rhs) {
    return summary.accesses[lhs].node < summary.accesses[rhs].node;
  });
  const auto compose = [&](const auto& self, size_t begin, size_t end) -> reuse_access::GuardedTransferState {
    if (end - begin == 1) return {{sequence[begin]}, {sequence[begin]}};
    const size_t middle = begin + (end - begin) / 2;
    auto left = self(self, begin, middle);
    auto right = self(self, middle, end);
    return reuse_access::ComposeGuarded(std::move(left), right, summary.accesses, order, ProjectedEndpointKey,
                                        CompletionOrdered, CoversControlPath, [&] {
                                          if (work) ++work->frontier_dominance_comparisons;
                                        });
  };
  auto state = compose(compose, 0, sequence.size());
  std::sort(state.first.begin(), state.first.end());
  std::sort(state.terminal.begin(), state.terminal.end(), [&](size_t lhs, size_t rhs) {
    return ProjectedEndpointKey(summary.accesses[lhs]) < ProjectedEndpointKey(summary.accesses[rhs]);
  });
  for (size_t index : state.first) {
    frontier.initial_write.push_back(summary.accesses[index]);
    frontier.conservative_initial_anchor |= summary.accesses[index].access_kind != AccessKind::Write;
  }
  for (size_t index : state.terminal) frontier.terminal.push_back(summary.accesses[index]);
  RefineTerminalPaths(frontier, order, work);
  frontier.terminal_resources = DistinctResources(frontier.terminal);
  frontier.initial_resources = DistinctResources(frontier.initial_write);
  return frontier;
}

// Both projections resolve an existing unsupported-statement count with
// independently proved occurrences. Never allow either projection to repair
// evidence from the other interpretation.
class ProjectedInput {
 public:
  ProjectedInput(const AllocationAccessSummary& original, size_t resolved,
                 const std::vector<AccessEndpoint>* additions)
      : original_(original), valid_(original.unsupported_accesses == resolved) {
    INTERNAL_CHECK(original.unsupported_accesses >= resolved);
    if (valid_ && (resolved != 0 || (additions && !additions->empty()))) {
      merged_ = original;
      merged_->unsupported_accesses = 0;
      if (additions) merged_->accesses.insert(merged_->accesses.end(), additions->begin(), additions->end());
    }
  }
  [[nodiscard]] bool valid() const { return valid_; }
  [[nodiscard]] const AllocationAccessSummary& summary() const { return merged_ ? *merged_ : original_; }

 private:
  const AllocationAccessSummary& original_;
  bool valid_;
  std::optional<AllocationAccessSummary> merged_;
};

AllocationFrontier BuildExtendedFrontier(const AccessAnalysis& analysis, const OrderIndex& order,
                                         const AllocationPlan& plan, size_t interval, bool reference = false,
                                         std::string* implementation = nullptr,
                                         ReuseRecognitionWork* work = nullptr) {
  if (implementation) *implementation = "ineligible_pool";
  if (plan.intervals[interval].memory_space != MemorySpace::Vec) return {};
  const auto& original = analysis.Summaries()[interval];
  const auto stores = analysis.ProvedStores().find(interval);
  const size_t additions = stores == analysis.ProvedStores().end() ? 0 : stores->second.size();
  const ProjectedInput input(original, additions, additions ? &stores->second : nullptr);
  if (!input.valid()) {
    if (implementation) *implementation = "incomplete";
    return {};
  }
  const auto& summary = input.summary();
  const char* fallback = ProjectedSummaryFallback(summary);
  if (implementation) *implementation = fallback ? fallback : "composed";
  if (work && fallback && !summary.accesses.empty()) ++work->bounded_analysis_fallbacks;
  AllocationFrontier frontier =
      reference || fallback ? BuildFrontier(summary, order, /*require_initial_path_coverage=*/true, work)
                            : BuildBoundedGuardedTransfer(summary, order, work);
  for (auto& access : frontier.initial_write) {
    access.proved_whole_load = analysis.IsProvedWholeLoad(access, plan.intervals[interval].size);
  }
  // The extra sweep buckets only need the two roles admitted by the new rule.
  // Keep the remaining frontier accesses for path coverage and diagnostics.
  frontier.terminal_resources.clear();
  if (std::any_of(frontier.terminal.begin(), frontier.terminal.end(),
                  [](const AccessEndpoint& access) { return access.proved_explicit_store; })) {
    frontier.terminal_resources.push_back(ResourceIndex(AccessResource::OutboundDma));
  }
  frontier.initial_resources.clear();
  if (std::any_of(frontier.initial_write.begin(), frontier.initial_write.end(),
                  [](const AccessEndpoint& access) { return access.proved_whole_load; })) {
    frontier.initial_resources.push_back(ResourceIndex(AccessResource::InboundDma));
  }
  return frontier;
}

AllocationFrontier BuildOperandRoleFrontier(const AccessAnalysis& analysis, const OrderIndex& order,
                                            const AllocationPlan& plan, size_t interval,
                                            ReuseRecognitionWork* work) {
  if (plan.intervals[interval].memory_space != MemorySpace::Vec) return {};
  const auto& original = analysis.Summaries()[interval];
  const auto found = analysis.OperandRoleUpdates().find(interval);
  const bool updated = found != analysis.OperandRoleUpdates().end();
  const size_t resolved = updated ? found->second.resolved_statements : 0;
  const ProjectedInput input(original, resolved, updated ? &found->second.accesses : nullptr);
  if (!input.valid()) return {};
  AllocationFrontier frontier =
      BuildFrontier(input.summary(), order, /*require_initial_path_coverage=*/true, work);
  frontier.used_operand_role_proof = updated;
  // Check endpoint precision after computing the frontiers. A classified
  // access with unproved coverage still constrains which accesses are last
  // or first and may prevent an earlier exact witness from qualifying.
  const auto filter_exact = [&](std::vector<AccessEndpoint>& accesses) {
    accesses.erase(std::remove_if(accesses.begin(), accesses.end(),
                                  [&](const AccessEndpoint& access) {
                                    return !analysis.IsExactOperandRoleEndpoint(access, interval);
                                  }),
                   accesses.end());
    return DistinctResources(accesses);
  };
  frontier.terminal_resources = filter_exact(frontier.terminal);
  const auto initial_count = frontier.initial_write.size();
  frontier.initial_resources = filter_exact(frontier.initial_write);
  frontier.conservative_initial_anchor |= frontier.initial_write.size() != initial_count;
  return frontier;
}

// Testing-only differential includes the selected representative, not just
// the eventual pair edges. These fields are consumed by promotion and by the
// explanation interface; equal resources alone are insufficient.
bool SameProjectedEndpoint(const AccessEndpoint& lhs, const AccessEndpoint& rhs) {
  return std::tie(lhs.node, lhs.statement, lhs.global_order, lhs.operand_position, lhs.operand_index,
                  lhs.access_kind, lhs.route.source, lhs.route.destination, lhs.route.resource,
                  lhs.memory_space, lhs.branch_path, lhs.loop_stack, lhs.byte_offset, lhs.byte_size,
                  lhs.range_known, lhs.full_allocation, lhs.record, lhs.proved_explicit_store,
                  lhs.proved_whole_load, lhs.exact_operand_role_access) ==
         std::tie(rhs.node, rhs.statement, rhs.global_order, rhs.operand_position, rhs.operand_index,
                  rhs.access_kind, rhs.route.source, rhs.route.destination, rhs.route.resource,
                  rhs.memory_space, rhs.branch_path, rhs.loop_stack, rhs.byte_offset, rhs.byte_size,
                  rhs.range_known, rhs.full_allocation, rhs.record, rhs.proved_explicit_store,
                  rhs.proved_whole_load, rhs.exact_operand_role_access);
}

bool SameProjectedFrontier(const AllocationFrontier& lhs, const AllocationFrontier& rhs) {
  const auto same = [](const std::vector<AccessEndpoint>& a, const std::vector<AccessEndpoint>& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), SameProjectedEndpoint);
  };
  return lhs.complete == rhs.complete && lhs.conservative_initial_anchor == rhs.conservative_initial_anchor &&
         lhs.used_operand_role_proof == rhs.used_operand_role_proof &&
         lhs.terminal_resources == rhs.terminal_resources && lhs.initial_resources == rhs.initial_resources &&
         lhs.retired_on == rhs.retired_on && same(lhs.terminal, rhs.terminal) &&
         same(lhs.initial_write, rhs.initial_write);
}

}  // namespace

FrontierModels BuildFrontiers(const AllocationPlan& allocation_plan, const AccessAnalysis& analysis,
                              ReuseEnumeration enumeration, FrontierTrace* trace,
                              ReuseRecognitionWork* work) {
  FrontierModels models;
  const auto interval_count = analysis.Summaries().size();
  models.legacy.reserve(interval_count);
  for (size_t index = 0; index < analysis.Summaries().size(); ++index) {
    models.legacy.push_back(BuildFrontier(analysis.Summaries()[index], analysis.Order(),
                                          /*require_initial_path_coverage=*/false, work));
  }
  auto& extended_order = models.extended_order;
  if (!analysis.ProvedStores().empty()) {
    extended_order.emplace(analysis.Order().WithAdditionalAccesses(analysis.ProvedStoreNodes()));
    models.explicit_store.reserve(interval_count);
    for (size_t index = 0; index < interval_count; ++index) {
      std::string implementation;
      auto frontier = BuildExtendedFrontier(analysis, *extended_order, allocation_plan, index, false,
                                            trace ? &implementation : nullptr, work);
      // The exhaustive enumeration testing entry point also checks roots that
      // cannot form any pair; ordinary compilation executes one engine only.
      if (enumeration == ReuseEnumeration::ReferenceAllPairs || trace) {
        const auto reference = BuildExtendedFrontier(analysis, *extended_order, allocation_plan, index, true);
        const bool equal = SameProjectedFrontier(frontier, reference);
        INTERNAL_CHECK(equal) << "Explicit-store projected frontier mismatch at allocation " << index << " ("
                              << (implementation.empty() ? "comparison" : implementation) << ")";
        if (trace && (index == trace->first || index == trace->second)) {
          trace->comparisons.push_back({index, implementation, equal});
        }
      }
      models.explicit_store.push_back(std::move(frontier));
    }
  }
  auto& operand_role_order = models.operand_role_order;
  if (!analysis.OperandRoleNodes().empty()) {
    operand_role_order.emplace(analysis.Order().WithAdditionalAccesses(analysis.OperandRoleNodes()));
    models.operand_roles.reserve(interval_count);
    for (size_t index = 0; index < interval_count; ++index) {
      models.operand_roles.push_back(
          BuildOperandRoleFrontier(analysis, *operand_role_order, allocation_plan, index, work));
    }
  }
  const char* directional_blocker = analysis.DirectionalPolicyBlocker();
  if (!directional_blocker) {
    models.directional.reserve(interval_count);
    for (size_t index = 0; index < interval_count; ++index) {
      models.directional.push_back(BuildDirectionalRoles(allocation_plan, index, analysis, work));
    }
  } else if (work && (analysis.ExceedsDirectionalControlDepth() ||
                      std::string_view(directional_blocker) == "fence_analysis_limit")) {
    ++work->bounded_analysis_fallbacks;
  }

  return models;
}
}  // namespace pypto::ir::dsa_adapter::reuse_access
