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
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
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
  if (order.MustPrecede(earlier.node, later.node)) return true;
  // A nested direct consumer needs its input on the paths where it runs.
  // No subtree summary or intervening operation is needed for this proof.
  if (earlier.node >= later.node || earlier.access_kind != AccessKind::Write ||
      later.access_kind != AccessKind::Read) {
    return false;
  }
  const auto result = GetStatementCall(earlier.statement).second;
  const auto consumer = GetStatementCall(later.statement).first;
  return result && consumer &&
         std::any_of(consumer->args_.begin(), consumer->args_.end(),
                     [&](const ExprPtr& input) { return input.get() == result.get(); });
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
  // entry per (resource, control path, byte range). Distinct guards can
  // keep every entry live, so reserve for the full scan before we start.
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
          return CompletionOrdered(order, other, access) && CoversControlPath(other, access);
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
                                 ReuseRecognitionWork* work) {
  AllocationFrontier frontier;
  if (summary.unsupported_accesses != 0 || summary.accesses.empty()) return frontier;
  frontier.complete = true;
  frontier.terminal = BuildTerminalFrontier(summary.accesses, order, work);
  frontier.initial_write =
      BuildInitialWriteFrontier(summary.accesses, order, &frontier.conservative_initial_anchor, work);
  RefineTerminalPaths(frontier, order, work);
  frontier.terminal_resources = DistinctResources(frontier.terminal);
  frontier.initial_resources = DistinctResources(frontier.initial_write);
  return frontier;
}

// This bounded whole-root transfer walks guarded occurrences in statement
// order in the selected resource index. A site keeps its branch tags:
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

// Qualify endpoints after dominance. An inexact occurrence can displace a
// prior access even when it cannot itself witness a vector/DMA handoff.
void QualifyEndpoints(AllocationFrontier& frontier, const AccessAnalysis& analysis,
                      const AllocationPlan& plan, size_t index) {
  const auto& summary = analysis.Summaries()[index];
  frontier.used_explicit_store = summary.used_explicit_store;
  frontier.used_operand_roles = summary.used_operand_roles;
  for (auto& access : frontier.initial_write) {
    access.proved_whole_load = analysis.IsProvedWholeLoad(access, plan.intervals[index].size);
  }
  if (!analysis.HasOperandRoles()) return;
  for (auto& access : frontier.terminal) {
    access.exact_operand_role_access = analysis.IsExactOperandRoleEndpoint(access, index);
  }
  for (auto& access : frontier.initial_write) {
    access.exact_operand_role_access = analysis.IsExactOperandRoleEndpoint(access, index);
    frontier.exact_initial_writes &= access.exact_operand_role_access;
  }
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
         lhs.terminal_resources == rhs.terminal_resources && lhs.initial_resources == rhs.initial_resources &&
         lhs.retired_on == rhs.retired_on && same(lhs.terminal, rhs.terminal) &&
         same(lhs.initial_write, rhs.initial_write);
}

// A root can meet another lifetime in its pool iff some interval ends
// before its start or starts after its end. The effective lifetimes are
// nonempty and half-open, so the root itself cannot satisfy either test.
struct PoolBounds {
  int64_t first_end = std::numeric_limits<int64_t>::max();
  int64_t last_begin = std::numeric_limits<int64_t>::min();
};

// Reserve work in allocation order before constructing a summary. Each
// of the initial, terminal and retirement scans costs at most n*n probes.
// The same reservation covers both frontier engines, independent of early
// returns, requested explanations and enumeration strategy.
class FrontierBudget {
 public:
  FrontierBudget(size_t root_work, size_t pair_work) : remaining_(root_work), pair_remaining_(pair_work) {}

  bool Reserve(size_t count) {
    constexpr size_t kMaxRootAccesses = 128;
    if (count > kMaxRootAccesses || count * count > remaining_) return false;
    // Charge pair expansion too. At most count endpoints can appear on
    // either side of a handoff. Reserve before the sweep to avoid making
    // the result depend on the traversal order of candidate pairs.
    if (count * prior_ > pair_remaining_) return false;
    pair_remaining_ -= count * prior_;
    prior_ += count;
    remaining_ -= count * count;
    return true;
  }

 private:
  size_t remaining_;
  size_t pair_remaining_;
  size_t prior_ = 0;
};

}  // namespace

AccessFrontiers BuildFrontiers(const AllocationPlan& allocation_plan, const AccessAnalysis& analysis,
                               ReuseEnumeration enumeration, FrontierTrace* trace,
                               ReuseRecognitionWork* work) {
  AccessFrontiers result;
  if (!analysis.AdditionalNodes().empty()) {
    result.augmented_order.emplace(analysis.Order().WithAdditionalAccesses(analysis.AdditionalNodes()));
  }
  const bool carried_directional = analysis.HasRepeatingLoop();
  const char* directional_blocker = analysis.DirectionalPolicyBlocker(carried_directional);
  if (work && directional_blocker &&
      (analysis.ExceedsDirectionalControlDepth() ||
       std::string_view(directional_blocker) == "fence_analysis_limit")) {
    ++work->bounded_analysis_fallbacks;
  }

  std::map<MemorySpace, PoolBounds> bounds;
  for (size_t i = 0; i < allocation_plan.intervals.size(); ++i) {
    auto& pool = bounds[allocation_plan.intervals[i].memory_space];
    const auto& lifetime = allocation_plan.effective_lifetimes[i];
    pool.first_end = std::min(pool.first_end, lifetime.end);
    pool.last_begin = std::max(pool.last_begin, lifetime.begin);
  }
  FrontierBudget budget(262'144, 4'194'304);
  // Separate caps on summed squares and cross-root access products keep
  // carried proofs from displacing already-admitted whole-root proofs.
  FrontierBudget carried_budget(65'536, 1'048'576);
  result.roots.reserve(analysis.Summaries().size());
  for (size_t index = 0; index < analysis.Summaries().size(); ++index) {
    const auto& summary = analysis.Summaries()[index];
    const auto& pool = bounds.at(allocation_plan.intervals[index].memory_space);
    const auto& lifetime = allocation_plan.effective_lifetimes[index];
    if (pool.first_end > lifetime.begin && pool.last_begin < lifetime.end) {
      result.roots.emplace_back();
      continue;
    }
    const size_t whole = summary.unsupported_accesses ? 0 : summary.accesses.size();
    const size_t directional = directional_blocker ? 0 : analysis.DirectionalAccesses(index).size();
    if (!budget.Reserve(carried_directional ? whole : std::max(whole, directional))) {
      // Never certify a prefix. A missing optimization leaves all hard
      // allocation constraints and independent structural proofs intact.
      if (work) ++work->bounded_analysis_fallbacks;
      result.roots.emplace_back();
      continue;
    }
    const bool qualify =
        result.augmented_order && allocation_plan.intervals[index].memory_space == MemorySpace::Vec;
    INTERNAL_CHECK(!summary.Extended() || qualify) << "Missing order for proved Vec access";
    const auto& order =
        summary.Extended() && result.augmented_order ? *result.augmented_order : analysis.Order();
    const char* fallback = qualify ? ProjectedSummaryFallback(summary) : "ineligible_pool";
    if (qualify && work && fallback && summary.unsupported_accesses == 0 && !summary.accesses.empty()) {
      ++work->bounded_analysis_fallbacks;
    }
    auto frontier =
        fallback ? BuildFrontier(summary, order, work) : BuildBoundedGuardedTransfer(summary, order, work);
    if (qualify) {
      // Compare only admitted summaries. Both engines use the same budget.
      if (enumeration == ReuseEnumeration::ReferenceAllPairs || trace) {
        const auto reference = BuildFrontier(summary, order, nullptr);
        const bool equal = SameProjectedFrontier(frontier, reference);
        INTERNAL_CHECK(equal) << "Guarded frontier mismatch at allocation " << index;
        if (trace && (index == trace->first || index == trace->second)) {
          trace->comparisons.push_back({index, fallback ? fallback : "composed", equal});
        }
      }
      QualifyEndpoints(frontier, analysis, allocation_plan, index);
    }
    if (!directional_blocker && directional > 0) {
      if (!carried_directional || carried_budget.Reserve(directional)) {
        frontier.directional = BuildDirectionalRoles(allocation_plan, index, analysis, work);
      } else if (work) {
        ++work->bounded_analysis_fallbacks;
      }
    }
    result.roots.push_back(std::move(frontier));
  }
  return result;
}
}  // namespace pypto::ir::dsa_adapter::reuse_access
