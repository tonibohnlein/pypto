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

#include "src/ir/transforms/dsa/reuse_frontier.h"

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
#include "src/ir/transforms/dsa/reuse_access_analysis.h"
#include "src/ir/transforms/dsa/reuse_access_contracts.h"
#include "src/ir/transforms/dsa/reuse_access_facts.h"
#include "src/ir/transforms/dsa/reuse_control_flow.h"
#include "src/ir/transforms/dsa/reuse_directional.h"
#include "src/ir/transforms/dsa/reuse_execution_order.h"
#include "src/ir/transforms/dsa/reuse_execution_paths.h"

namespace pypto::ir::dsa_adapter::reuse_access {

namespace {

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

  // Compress only the output candidates. A nonterminal direct consumer
  // can prove a write has completed even when a later alias cannot.
  std::vector<AccessEndpoint> maximal;
  maximal.reserve(representatives.size());
  for (const auto& entry : representatives) {
    const auto& candidate = entry.second;
    const bool dominated = std::any_of(accesses.begin(), accesses.end(), [&](const AccessEndpoint& other) {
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

void RefineTerminalPaths(AllocationFrontier& frontier, const std::vector<AccessEndpoint>& accesses,
                         const OrderIndex& order, ReuseRecognitionWork* work) {
  auto& terminals = frontier.terminal;
  if (terminals.size() > kProjectedSummaryAccessLimit) {
    if (work) ++work->bounded_analysis_fallbacks;
    return;
  }
  if (std::none_of(accesses.begin(), accesses.end(),
                   [](const AccessEndpoint& access) { return !access.branch_path.empty(); })) {
    return;
  }
  for (const auto& old : terminals) {
    // Include intermediate consumers on the paths where they run. The
    // representative for their resource need not name the original value.
    for (const auto& next : accesses) {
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
  RefineTerminalPaths(frontier, summary.accesses, order, work);
  frontier.terminal_resources = DistinctResources(frontier.terminal);
  frontier.initial_resources = DistinctResources(frontier.initial_write);
  return frontier;
}

// Qualify endpoints after dominance. An inexact occurrence can displace a
// prior access even when it cannot itself witness a vector/DMA handoff.
void QualifyEndpoints(AllocationFrontier& frontier, const AccessAnalysis& analysis,
                      const AllocationPlan& plan, size_t index) {
  for (auto& access : frontier.initial_write) {
    access.proved_whole_load = analysis.IsProvedWholeLoad(access, plan.intervals[index].size);
  }
  for (auto& access : frontier.terminal) {
    access.exact_operand_role_access = analysis.IsExactOperandRoleEndpoint(access, index);
  }
  for (auto& access : frontier.initial_write) {
    access.exact_operand_role_access = analysis.IsExactOperandRoleEndpoint(access, index);
    frontier.exact_initial_writes &= access.exact_operand_role_access;
  }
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
// Reserve before enumeration so tracing and traversal order cannot affect eligibility.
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

// Admit whole directional roots in allocation order. Cache reservations
// cover local qualification and the maximum number of stored fragments.
// Separate pair reservations cover partner-dependent scans and grouping,
// including the fallback when several simultaneous fragment sets survive.
class DirectionalBudget {
 public:
  bool ReserveCache(size_t count, size_t visits, size_t assignments) {
    const size_t units = 3 * count * count * visits * assignments;
    if (units > cache_remaining_) return false;
    cache_remaining_ -= units;
    return true;
  }

  bool ReservePairs(const DirectionalRoles& roles, const std::vector<DirectionalAccess>& accesses,
                    size_t assignments) {
    if (roles.stores.empty() && roles.initial_writes.empty()) return true;
    size_t terminal = 0;
    for (const auto& store : roles.stores) {
      terminal += std::max(size_t{1}, store.fragments.size()) *
                  (roles.visits * (accesses.size() + assignments + 2) + kDirectionalAccessLimit);
    }
    const size_t initial = InitialUnits(roles.initial_writes.size(), roles, accesses.size());
    auto& prior = pools_[accesses.front().endpoint.loop_stack];
    const size_t units = terminal * prior.initial + initial * prior.terminal;
    if (units > pair_remaining_) return false;
    prior.initial += initial;
    prior.terminal += terminal;
    pair_remaining_ -= units;
    return true;
  }

  bool ReserveExtension(const DirectionalRoles& roles, size_t count, size_t writes,
                        const std::vector<size_t>& loop_stack) {
    if (writes == 0) return true;
    const auto it = pools_.find(loop_stack);
    if (it == pools_.end()) return false;
    // All incumbent terminals, including roots later in allocation order,
    // have reserved their work. New initial roles add no terminal units.
    const size_t units = InitialUnits(writes, roles, count) * it->second.terminal;
    if (units > pair_remaining_) return false;
    pair_remaining_ -= units;
    return true;
  }

 private:
  static size_t InitialUnits(size_t writes, const DirectionalRoles& roles, size_t count) {
    return writes * (1 + roles.visits * count);
  }

  struct Scope {
    size_t terminal = 0;
    size_t initial = 0;
  };
  size_t cache_remaining_ = 524'288;
  size_t pair_remaining_ = 8'388'608;
  std::map<std::vector<size_t>, Scope> pools_;
};

}  // namespace

AccessFrontiers BuildFrontiers(const AllocationPlan& allocation_plan, const AccessAnalysis& analysis,
                               ReuseRecognitionWork* work) {
  AccessFrontiers result;
  if (!analysis.AdditionalNodes().empty()) {
    result.augmented_order.emplace(analysis.Order().WithAdditionalAccesses(analysis.AdditionalNodes()));
  }
  const char* directional_blocker = analysis.DirectionalPolicyBlocker();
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
  DirectionalBudget directional_budget;
  const auto boolean_parameters = analysis.BooleanParameters().size();
  const size_t assignments =
      boolean_parameters <= kBooleanParameterLimit ? size_t{1} << boolean_parameters : 0;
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
    const auto& accesses = analysis.DirectionalAccesses(index);
    const size_t directional = directional_blocker ? 0 : accesses.size();
    if (work && directional > kDirectionalAccessLimit) ++work->bounded_analysis_fallbacks;
    const auto domain = directional ? DirectionalDomain(analysis, index) : VisitDomain::Unsupported;
    const bool carried_directional = domain == VisitDomain::Adjacent;
    if (!budget.Reserve(domain == VisitDomain::Single ? std::max(whole, directional) : whole)) {
      // Never certify a prefix. A missing optimization leaves all hard
      // allocation constraints and independent structural proofs intact.
      if (work) ++work->bounded_analysis_fallbacks;
      result.roots.emplace_back();
      continue;
    }
    const bool qualify =
        result.augmented_order && allocation_plan.intervals[index].memory_space == MemorySpace::Vec;
    INTERNAL_CHECK(!summary.capabilities.needs_augmented_order || result.augmented_order)
        << "Missing order for proved lowered access";
    const auto& order = summary.capabilities.needs_augmented_order && result.augmented_order
                            ? *result.augmented_order
                            : analysis.Order();
    // CompletionOrdered is a sufficient proof, not a transitive relation.
    // A nonminimal predecessor can be the only direct proof for an alias.
    auto frontier = BuildFrontier(summary, order, work);
    // Use statement order for both inventories. Lifetime points belong to
    // a different index and cannot be compared to fence positions.
    size_t first = std::numeric_limits<size_t>::max(), last = 0;
    auto include = [&](const AccessEndpoint& site) {
      const auto region = analysis.CompletionRegion(site.node);
      first = std::min(first, region);
      last = std::max(last, region);
    };
    for (const auto& site : summary.accesses) include(site);
    for (const auto& access : accesses) include(access.endpoint);
    // A truncated prefix can omit a later access across a fence. Only a
    // complete inventory can justify reporting ordered completion.
    frontier.has_region =
        frontier.complete || (!accesses.empty() && accesses.size() <= kDirectionalAccessLimit &&
                              !analysis.ExceedsDirectionalControlDepth());
    frontier.first_region = std::min(first, last);
    frontier.last_region = last;
    frontier.capabilities = summary.capabilities;
    if (qualify) QualifyEndpoints(frontier, analysis, allocation_plan, index);
    if (domain != VisitDomain::Unsupported && directional > 0 && assignments != 0) {
      const auto visits = DirectionalVisits(accesses.front().endpoint, analysis);
      if (!carried_directional || carried_budget.Reserve(directional)) {
        if (directional_budget.ReserveCache(directional, visits, assignments)) {
          auto roles = BuildDirectionalRoles(allocation_plan, index, analysis, domain, work);
          if (directional_budget.ReservePairs(roles, accesses, assignments)) {
            frontier.directional = std::move(roles);
          } else if (work) {
            ++work->directional_budget_fallbacks;
            ++work->bounded_analysis_fallbacks;
          }
        } else if (work) {
          ++work->directional_budget_fallbacks;
          ++work->bounded_analysis_fallbacks;
        }
      } else if (work) {
        ++work->bounded_analysis_fallbacks;
      }
    }
    result.roots.push_back(std::move(frontier));
  }
  for (size_t index = 0; index < result.roots.size(); ++index) {
    auto& roles = result.roots[index].directional;
    if (roles.domain != VisitDomain::Single) continue;
    const auto& accesses = analysis.DirectionalAccesses(index);
    if (std::none_of(accesses.begin(), accesses.end(),
                     [](const auto& access) { return access.overwrite && access.overwrite->extension; })) {
      continue;
    }
    if (directional_budget.ReserveCache(accesses.size(), roles.visits, assignments)) {
      const ByteSpan whole{0, allocation_plan.intervals[index].size};
      auto writes = CollectInitialOverwrites(accesses, whole, roles.domain, analysis, true);
      if (directional_budget.ReserveExtension(roles, accesses.size(), writes.size(),
                                              accesses.front().endpoint.loop_stack)) {
        roles.extended_writes = std::move(writes);
        continue;
      }
    }
    if (work) {
      ++work->directional_budget_fallbacks;
      ++work->bounded_analysis_fallbacks;
    }
  }
  return result;
}
}  // namespace pypto::ir::dsa_adapter::reuse_access
