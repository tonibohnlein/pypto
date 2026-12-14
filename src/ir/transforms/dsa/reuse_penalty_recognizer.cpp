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
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "caller_gm_disjointness.h"
#include "dynamic_store_reuse.h"
#include "loop_placement_ranges.h"
#include "pipeline_reuse.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_allocator_policy.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"
#include "pypto/ir/transforms/dsa/memref_dsa_adapter.h"
#include "pypto/ir/transforms/printer.h"
#include "pypto/ir/transforms/utils/buffer_ir_selection.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/reserve_buffer_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "reuse_access_analysis.h"
#include "reuse_access_contracts.h"
#include "reuse_access_facts.h"
#include "reuse_control_flow.h"
#include "reuse_execution_order.h"
#include "reuse_footprint.h"
#include "reuse_guarded_transfer.h"
#include "reuse_index_dependency.h"
#include "reuse_issue_dependency.h"

namespace pypto {
namespace ir {
namespace dsa_adapter {
namespace {

using reuse_access::AccessKind;
using reuse_access::AccessResource;
using reuse_access::BranchChoice;
using reuse_access::ByteSpan;
using reuse_access::CoveredBranchPaths;
using reuse_access::kResourceCount;
using reuse_access::OperandPosition;
using reuse_access::OrderIndex;
using reuse_access::ResourceIndex;
using reuse_access::Site;

using reuse_access::AccessEndpoint;
using reuse_access::AccumulatorMode;
using reuse_access::AccumulatorModeName;
using reuse_access::GetArgumentEffect;
using reuse_access::GetStatementCall;
using reuse_access::IsAllPipeBarrier;
using reuse_access::IsManualSync;
using reuse_access::IsOrdinaryNdTensor;
using reuse_access::kDirectionalAccessLimit;
using reuse_access::kNoAccessRecord;
using reuse_access::MatchesFlattenedNdShape;
using reuse_access::SameAllocation;

using reuse_access::AccessAnalysis;
using reuse_access::AccessRecorder;
using reuse_access::AllocationAccessSummary;
using reuse_access::CountedLoop;
using reuse_access::DirectionalAccess;
using reuse_access::kLoopPlacementAccessLimit;
using reuse_access::RecordedOperation;
// Complexity. Let V be the statements of one InCore function, E its
// dependency edges, D its control nesting depth, A its recorded allocation
// accesses, a_i the accesses of allocation i, k the fixed number of abstract
// access resources (`kResourceCount`), and C the allocation pairs the sweep
// examines.
//
//   access collection + ordering index   O(D * (V + E) + k * (V + E))
//   completion frontiers                 O(sum_i a_i^2)
//   pair enumeration (indexed sweep)     O(B log B + k^2 * C)
//
// The D factor is the per-region dependency graph: one region's construction
// aggregates the uses and defs of each top-level statement's whole subtree, so
// a statement is walked once per enclosing region. The DSL caps nesting well
// below 20, so this is a small constant in practice.
//
// Ordering is answered in O(1) by a chain-cover reachability index rather than
// by per-statement transitive predecessor sets. The frontier scans are
// pairwise because a chain runs through both arms of a branch: reachability
// alone would order two accesses that never execute together, so each pair
// also needs its control paths compared. The initial frontier scans all
// accesses of its allocation. Promotion can examine |terminal(u)| * |initial(v)|
// endpoint pairs in each direction for each enumerated allocation pair.
//
// C counts candidate pairs, including those whose last use and definition
// coincide. Promotion can reject a candidate for overlapping effective
// lifetimes, a hard separation, a shared statement or incompatible paths.
// C is Theta(B^2) in the worst case for B reusable buffers, and so is
// the reported set, which no pair enumeration can beat. The sweep's value is
// that C collapses to near zero when the kernel has no cross-resource reuse,
// where an all-pairs scan would still pay Theta(B^2). Nothing here performs a
// nested traversal of the full IR for each candidate pair.

using loop_placement::ClassifyOverlap;
using loop_placement::IntersectLoopRanges;
using loop_placement::IsEmpty;
using loop_placement::LoopPlacementBudget;
using loop_placement::SubtractLoopRanges;
using loop_placement::TranslateRows;

constexpr size_t kLoopPlacementWitnessLimit = 256;

struct PairRecorder {
  PairRecorder(size_t first, size_t second, ReusePairExplanation& explanation, const FunctionPtr& callee,
               const ProgramPtr& program)
      : first(first),
        second(second),
        explanation(explanation),
        inventory(explanation.accesses),
        callee(callee),
        caller_storage(program) {
    inventory.pair.emplace(first, second);
  }

  size_t first;
  size_t second;
  ReusePairExplanation& explanation;
  AccessRecorder inventory;
  const FunctionPtr& callee;
  CallerGmDisjointness caller_storage;

  [[nodiscard]] bool Matches(size_t lhs, size_t rhs) const { return lhs == first && rhs == second; }
};

// ---------------------------------------------------------------------------
// Completion frontiers
// ---------------------------------------------------------------------------

struct AllocationFrontier {
  /// Every access of this allocation is classified, backend supported, and
  /// covers the full allocation.
  bool complete = false;
  /// A minimal access is not a write, so axiom A3's initialization guarantee
  /// is unproven and the allocation must not be reused as a penalty target.
  bool conservative_initial_anchor = false;
  /// At least one otherwise unsupported statement has been resolved for this allocation.
  bool used_operand_role_proof = false;
  std::vector<AccessEndpoint> terminal;
  // Conditional successors that retire a terminal on only some paths.
  std::map<size_t, CoveredBranchPaths> retired_on;
  std::vector<AccessEndpoint> initial_write;
  /// Resources appearing in `terminal` / `initial_write`, for the sweep index.
  std::vector<size_t> terminal_resources;
  std::vector<size_t> initial_resources;
};

bool CoversControlPath(const AccessEndpoint& dominating, const AccessEndpoint& guarded);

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

struct FrontierModels {
  struct DirectionalRoles {
    std::vector<const DirectionalAccess*> stores;
    std::vector<const DirectionalAccess*> initial_writes;
  };

  std::vector<AllocationFrontier> legacy;
  std::vector<AllocationFrontier> explicit_store;
  std::vector<AllocationFrontier> operand_roles;
  std::vector<DirectionalRoles> directional;
};

std::optional<std::vector<dsa::PairedReuseWindow>> DirectionalPenalty(
    const AccessAnalysis& analysis, const FrontierModels::DirectionalRoles& old,
    const FrontierModels::DirectionalRoles& next, size_t old_interval, uint64_t old_bytes, bool swap_windows,
    ReuseRecognitionWork* work);

// ---------------------------------------------------------------------------
// Pair promotion
// ---------------------------------------------------------------------------

/// True when giving `next` the bytes of `prior` requires a completion handoff
/// between two different resources. `prior`'s maximal accesses must finish
/// before `next`'s first write begins, and the compiler cannot prove that
/// ordering across resources at this point in the pipeline.
const char* FrontierBlocker(const AllocationFrontier& prior, const AllocationFrontier& next) {
  if (!prior.complete) return "incomplete_old_accesses";
  if (!next.complete) return "incomplete_new_accesses";
  if (next.conservative_initial_anchor) return "unproved_initial_write";
  return nullptr;
}

const char* HandoffBlocker(const AccessAnalysis& analysis, const AllocationFrontier& prior,
                           const AccessEndpoint& terminal, const AccessEndpoint& initial, bool loop_carried,
                           std::optional<size_t>* crossed_loop = nullptr) {
  if (terminal.route.resource == initial.route.resource) return "same_resource";
  // Two endpoints of one operation are governed by its alias contract.
  if (terminal.statement == initial.statement) return "same_statement";
  const auto unreachable = [&](size_t id) { return analysis.Loops().at(id).trip_count == 0; };
  if (std::any_of(terminal.loop_stack.begin(), terminal.loop_stack.end(), unreachable) ||
      std::any_of(initial.loop_stack.begin(), initial.loop_stack.end(), unreachable)) {
    return "zero_trip";
  }
  const auto retired = prior.retired_on.find(terminal.node);
  auto retired_on_incoming_path = [&](std::optional<size_t> crossed_depth) {
    return retired != prior.retired_on.end() && retired->second.Covers(initial.branch_path, crossed_depth);
  };
  if (!loop_carried) {
    if (terminal.global_order > initial.global_order) return "lexically_reversed";
    if (!ControlPathsCompatible(terminal.branch_path, initial.branch_path, std::nullopt)) {
      return "mutually_exclusive";
    }
    return retired_on_incoming_path(std::nullopt) ? "superseded_on_path" : nullptr;
  }
  // The reversed handoff can occur only at a loop backedge.
  if (terminal.global_order <= initial.global_order) return "not_a_backedge";
  if (terminal.loop_stack.empty() || initial.loop_stack.empty() ||
      terminal.loop_stack.front() != initial.loop_stack.front()) {
    return "no_shared_loop";
  }
  const char* blocker = "mutually_exclusive";
  const size_t limit = std::min(terminal.loop_stack.size(), initial.loop_stack.size());
  for (size_t i = 0; i < limit && terminal.loop_stack[i] == initial.loop_stack[i]; ++i) {
    const size_t id = terminal.loop_stack[i];
    // Any compatible enclosing loop can carry the handoff, including an outer
    // loop around a single-trip inner loop. An unknown count may repeat.
    if (analysis.Loops().at(id).trip_count == 1) {
      blocker = "single_trip";
      continue;
    }
    if (!ControlPathsCompatible(terminal.branch_path, initial.branch_path, i + 1)) continue;
    if (retired_on_incoming_path(i + 1)) {
      blocker = "superseded_on_path";
      continue;
    }
    if (crossed_loop) *crossed_loop = id;
    return nullptr;
  }
  return blocker;
}

bool RequiresHandoff(const AccessAnalysis& analysis, const AllocationFrontier& prior,
                     const AllocationFrontier& next, bool loop_carried, ReuseRecognitionWork* work) {
  if (FrontierBlocker(prior, next)) return false;
  for (const AccessEndpoint& terminal : prior.terminal) {
    for (const AccessEndpoint& initial : next.initial_write) {
      if (work) ++work->endpoint_tests;
      if (!HandoffBlocker(analysis, prior, terminal, initial, loop_carried)) return true;
    }
  }
  return false;
}

const char* ExplicitStoreRuleBlocker(const AccessAnalysis& analysis, const AccessEndpoint& terminal,
                                     const AccessEndpoint& initial, bool loop_carried) {
  if (!terminal.proved_explicit_store || !initial.proved_whole_load) return "requires_exact_store_and_load";
  if (loop_carried) return "unproved_next_iteration";
  if (terminal.branch_path != initial.branch_path || terminal.loop_stack != initial.loop_stack) {
    return "different_control_context";
  }
  return analysis.SharedGmBlocker(terminal, initial);
}

bool RequiresExplicitStoreHandoff(const AccessAnalysis& analysis, const AllocationFrontier& prior,
                                  const AllocationFrontier& next, ReuseRecognitionWork* work) {
  if (FrontierBlocker(prior, next)) return false;
  for (const auto& terminal : prior.terminal) {
    if (!terminal.proved_explicit_store) continue;
    for (const auto& initial : next.initial_write) {
      if (work) ++work->endpoint_tests;
      if (!HandoffBlocker(analysis, prior, terminal, initial, false) &&
          !ExplicitStoreRuleBlocker(analysis, terminal, initial, false)) {
        return true;
      }
    }
  }
  return false;
}

const char* OperandRoleRuleBlocker(const AllocationFrontier& prior, const AllocationFrontier& next,
                                   const AccessEndpoint& terminal, const AccessEndpoint& initial) {
  if (!prior.used_operand_role_proof && !next.used_operand_role_proof) return "requires_operand_role_proof";
  if (terminal.branch_path != initial.branch_path || terminal.loop_stack != initial.loop_stack) {
    return "different_control_context";
  }
  const auto old = terminal.route.resource;
  const auto later = initial.route.resource;
  const auto is_dma = [](AccessResource resource) {
    return resource == AccessResource::InboundDma || resource == AccessResource::OutboundDma;
  };
  return (old == AccessResource::VectorCompute && is_dma(later)) ||
                 (later == AccessResource::VectorCompute && is_dma(old))
             ? nullptr
             : "requires_vector_dma_handoff";
}

bool RequiresOperandRoleHandoff(const AccessAnalysis& analysis, const AllocationFrontier& prior,
                                const AllocationFrontier& next, ReuseRecognitionWork* work) {
  if (FrontierBlocker(prior, next)) return false;
  return std::any_of(prior.terminal.begin(), prior.terminal.end(), [&](const AccessEndpoint& terminal) {
    return std::any_of(next.initial_write.begin(), next.initial_write.end(),
                       [&](const AccessEndpoint& initial) {
                         if (work) ++work->endpoint_tests;
                         return !HandoffBlocker(analysis, prior, terminal, initial, false) &&
                                !OperandRoleRuleBlocker(prior, next, terminal, initial);
                       });
  });
}

bool HasStrictForwardGap(const AllocationPlan& plan, size_t earlier, size_t later) {
  // Equality admits a same-point read/write boundary in the coarse lifetime
  // test. The allocator may keep the old root live through that write.
  // Keep this forward rule off that boundary, including descriptor-only uses.
  return plan.intervals[earlier].last_use_point < plan.intervals[later].def_point;
}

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

const char* LifetimePairBlocker(const AllocationPlan& plan, PairKey pair) {
  if (plan.intervals[pair.first].memory_space != plan.intervals[pair.second].memory_space) {
    return "different_memory_spaces";
  }
  if (plan.effective_lifetimes[pair.first].Overlaps(plan.effective_lifetimes[pair.second])) {
    return "overlapping_lifetimes";
  }
  return nullptr;
}

PairKey LifetimeOrder(const AllocationPlan& plan, PairKey pair) {
  if (plan.intervals[pair.second].last_use_point <= plan.intervals[pair.first].def_point) {
    std::swap(pair.first, pair.second);
  }
  return pair;
}

/// Shared promotion decision for one ordered allocation pair.
class PairPromoter {
 public:
  PairPromoter(const AllocationPlan& plan, const FrontierModels& models, const AccessAnalysis& analysis,
               PairRecorder* recorder, ReuseRecognitionWork* work)
      : plan_(plan), models_(models), analysis_(analysis), recorder_(recorder), work_(work) {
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
    const bool recording = recorder_ && recorder_->Matches(pair.first, pair.second);
    if (recording) recorder_->explanation.visited_by_enumerator = true;
    if (separated_.count(pair) != 0) return;

    if (LifetimePairBlocker(plan_, pair)) return;
    const auto [earlier, later] = LifetimeOrder(plan_, pair);

    // Each additional proof uses its own augmented order. An inserted
    // resource-chain node cannot remove or reprice an established relation.
    const auto& [legacy, explicit_store, operand_roles, directional] = models_;
    ReusePenaltyOrigin origin;
    std::vector<dsa::PairedReuseWindow> windows;
    if (RequiresHandoff(analysis_, legacy[earlier], legacy[later], false, work_) ||
        RequiresHandoff(analysis_, legacy[later], legacy[earlier], true, work_)) {
      origin = ReusePenaltyOrigin::Legacy;
    } else if (!explicit_store.empty() && RequiresExplicitStoreHandoff(analysis_, explicit_store[earlier],
                                                                       explicit_store[later], work_)) {
      origin = ReusePenaltyOrigin::ExplicitNdStore;
    } else if (!operand_roles.empty() && HasStrictForwardGap(plan_, earlier, later) &&
               RequiresOperandRoleHandoff(analysis_, operand_roles[earlier], operand_roles[later], work_)) {
      origin = ReusePenaltyOrigin::OperandRoles;
    } else if (!directional.empty() && HasStrictForwardGap(plan_, earlier, later)) {
      auto bounds = DirectionalPenalty(analysis_, directional[earlier], directional[later], earlier,
                                       plan_.intervals[earlier].size, earlier != pair.first, work_);
      if (!bounds) return;
      windows = std::move(*bounds);
      origin =
          windows.empty() ? ReusePenaltyOrigin::DirectionalWhole : ReusePenaltyOrigin::DirectionalWindows;
    } else {
      return;
    }
    if (recording) recorder_->explanation.edge_origin = ReusePenaltyOriginName(origin);
    penalties->push_back({pair.first, pair.second, 1, std::move(windows), origin});
  }

 private:
  const AllocationPlan& plan_;
  const FrontierModels& models_;
  const AccessAnalysis& analysis_;
  PairRecorder* recorder_;
  ReuseRecognitionWork* work_;
  std::unordered_set<PairKey, PairKeyHash> separated_;
  std::unordered_set<PairKey, PairKeyHash> evaluated_;
};

/// Readable specification of the pair universe: every allocation pair. Used by
/// tests to pin the indexed sweep below.
std::vector<RecognizedReusePenalty> EnumerateAllPairs(const AllocationPlan& plan,
                                                      const FrontierModels& models,
                                                      const AccessAnalysis& analysis,
                                                      PairRecorder* recorder) {
  PairPromoter promoter(plan, models, analysis, recorder, nullptr);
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
                                                          PairRecorder* recorder,
                                                          ReuseRecognitionWork* work) {
  PairPromoter promoter(plan, models, analysis, recorder, work);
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

bool SameWindow(const std::vector<ExprPtr>& extents, const ExprPtr& tuple) {
  const auto dims = As<MakeTuple>(tuple);
  return dims && AreExprVectorsEqual(extents, dims->elements_);
}

/// Direct use of the returned tensor proves an SSA dependency. Equal offsets
/// and logical windows on the unchanged ND destination establish the GM RAW.
/// This alone supplies no hardware event for releasing the old local source.
const char* DescribeStoreReload(const RecordedOperation& old, const RecordedOperation& next) {
  const auto& store = old.call;
  const auto& load = next.call;
  if (!store || !load || !IsOp(store, "tile.store") || !IsOp(load, "tile.load") || !old.result ||
      store->args_.size() < 3 || load->args_.size() < 3) {
    return "unknown_value_dependency";
  }
  if (AsVarLike(load->args_[0]) != old.result) return "unknown_gm_alias";

  const auto stored = As<TileType>(store->args_[0]->GetType());
  const auto destination = AsTensorTypeLike(store->args_[2]->GetType());
  const auto version = AsTensorTypeLike(old.result->GetType());
  const auto reloaded = next.result ? As<TileType>(next.result->GetType()) : nullptr;
  const auto offsets = As<MakeTuple>(store->args_[1]);
  if (!stored || !reloaded || !IsOrdinaryNdTensor(destination) || !IsOrdinaryNdTensor(version) || !offsets ||
      stored->dtype_ != destination->dtype_ || reloaded->dtype_ != destination->dtype_ ||
      version->dtype_ != destination->dtype_ || !AreExprVectorsEqual(version->shape_, destination->shape_) ||
      !SameWindow(offsets->elements_, load->args_[1]) ||
      offsets->elements_.size() != destination->shape_.size()) {
    return "proved_ssa_unknown_gm_window";
  }
  if (destination->memref_ && version->memref_) {
    const auto& dest_memref = *destination->memref_;
    const auto& result_memref = *version->memref_;
    if (dest_memref->base_ != result_memref->base_ ||
        !AreExprsEqual(dest_memref->byte_offset_, result_memref->byte_offset_)) {
      return "proved_ssa_unknown_gm_window";
    }
  }
  const auto stored_shape = GetValidShape(stored);
  if (store->args_.size() == 4 && destination->shape_.size() > 2) {
    const auto partition = As<MakeTuple>(store->args_[3]);
    const auto& load_window = load->args_.size() == 4 ? load->args_[3] : load->args_[2];
    return partition && MatchesFlattenedNdShape(partition->elements_, stored_shape) &&
                   MatchesFlattenedNdShape(partition->elements_, GetValidShape(reloaded)) &&
                   SameWindow(partition->elements_, load_window)
               ? "proved_same_gm_raw"
               : "proved_ssa_unknown_gm_window";
  }
  return stored_shape.size() == destination->shape_.size() &&
                 AreExprVectorsEqual(stored_shape, GetValidShape(reloaded))
             ? "proved_same_gm_raw"
             : "proved_ssa_unknown_gm_window";
}

bool CoversControlPath(const AccessEndpoint& dominating, const AccessEndpoint& guarded) {
  return dominating.loop_stack == guarded.loop_stack &&
         std::includes(guarded.branch_path.begin(), guarded.branch_path.end(), dominating.branch_path.begin(),
                       dominating.branch_path.end());
}

// Qualify a handoff using concrete choices for a bounded set of Boolean
// parameters and constant induction values. A forward witness in one
// unguarded counted-loop body is conditional on entering that body. A reverse
// witness needs an actual next iteration.
struct ExecutionChoice {
  std::vector<std::pair<const Var*, bool>> booleans;
  const Var* induction = nullptr;
  std::optional<int64_t> index;
  // Only the diagnostic MAD analysis supplies a second induction variable
  // and enables arithmetic; production handoff evaluation stays unchanged.
  const Var* second_induction = nullptr;
  std::optional<int64_t> second_index;
  bool diagnostic_arithmetic = false;
};

constexpr size_t kGuardExpressionLimit = 24;
constexpr size_t kBooleanParameterLimit = 4;
constexpr uint64_t kLoopIterationLimit = 8;

std::optional<int64_t> EvaluateGuard(const ExprPtr& expression, const ExecutionChoice& choice,
                                     const AccessAnalysis& analysis, size_t& budget) {
  if (!expression || budget == 0) return std::nullopt;
  --budget;
  if (const auto constant = As<ConstInt>(expression)) return constant->value_;
  if (const auto constant = As<ConstBool>(expression)) return constant->value_;
  if (const auto var = AsVarLike(expression)) {
    if (var.get() == choice.induction) return choice.index;
    if (var.get() == choice.second_induction) return choice.second_index;
    for (const auto& [parameter, value] : choice.booleans) {
      if (var.get() == parameter) return value;
    }
    return EvaluateGuard(analysis.DefinitionOf(var), choice, analysis, budget);
  }
  if (const auto logical_not = As<Not>(expression)) {
    const auto value = EvaluateGuard(logical_not->operand_, choice, analysis, budget);
    if (value) return !*value;
    return std::nullopt;
  }
  const auto binary = std::dynamic_pointer_cast<const BinaryExpr>(expression);
  if (!binary) return std::nullopt;
  const auto lhs = EvaluateGuard(binary->left_, choice, analysis, budget);
  const auto rhs = EvaluateGuard(binary->right_, choice, analysis, budget);
  if (!lhs || !rhs) return std::nullopt;
  switch (expression->GetKind()) {
    case ObjectKind::Add: {
      if (!choice.diagnostic_arithmetic) return std::nullopt;
      const auto type = As<ScalarType>(expression->GetType());
      const auto left_type = As<ScalarType>(binary->left_->GetType());
      const auto right_type = As<ScalarType>(binary->right_->GetType());
      if (!type || !left_type || !right_type ||
          (type->dtype_ != DataType::INDEX && type->dtype_ != DataType::INT64) ||
          left_type->dtype_ != type->dtype_ || right_type->dtype_ != type->dtype_) {
        return std::nullopt;
      }
      int64_t result;
      if (__builtin_add_overflow(*lhs, *rhs, &result)) {
        return std::nullopt;
      }
      return result;
    }
    case ObjectKind::Eq:
      return *lhs == *rhs;
    case ObjectKind::Ne:
      return *lhs != *rhs;
    case ObjectKind::Lt:
      return *lhs < *rhs;
    case ObjectKind::Le:
      return *lhs <= *rhs;
    case ObjectKind::Gt:
      return *lhs > *rhs;
    case ObjectKind::Ge:
      return *lhs >= *rhs;
    case ObjectKind::And:
      return *lhs && *rhs;
    case ObjectKind::Or:
      return *lhs || *rhs;
    default:
      return std::nullopt;
  }
}

std::optional<bool> Executes(const AccessEndpoint& access, const ExecutionChoice& choice,
                             const AccessAnalysis& analysis) {
  bool unknown = false;
  for (const auto& branch : access.branch_path) {
    size_t budget = kGuardExpressionLimit;
    const auto value = EvaluateGuard(analysis.Guards().at(branch.id), choice, analysis, budget);
    if (!value) {
      unknown = true;
    } else if (static_cast<bool>(*value) == branch.alternative) {
      return false;
    }
  }
  if (unknown) return std::nullopt;
  return true;
}

/// Follow expressions for index, scalar and predicate dependencies. Treat
/// call results as versioned values, including the initial and yielded
/// versions of IterArgs. Reaching a definition does not prove pipe completion.
bool UsesValue(const ExprPtr& expression, const Var* source, const AccessAnalysis& analysis,
               const CountedLoop* carried, size_t& budget) {
  if (!expression || budget == 0) return false;
  --budget;
  if (const auto ref = AsVarLike(expression); ref && ref.get() == source) return true;
  if (const auto arg = As<IterArg>(expression)) {
    // Same-iteration SSA flow through the incoming carry depends on the
    // iteration number. Its initializer can only identify the first iteration.
    if (!carried) return false;
    if (!carried->statement) return false;
    const auto& args = carried->statement->iter_args_;
    const auto it = std::find(args.begin(), args.end(), arg);
    if (it == args.end()) return false;
    const size_t index = static_cast<size_t>(it - args.begin());
    const auto& yielded = carried->statement->body_->yield_values_;
    return index < yielded.size() && UsesValue(yielded[index], source, analysis, nullptr, budget);
  }
  if (const auto ref = AsVarLike(expression)) {
    return UsesValue(analysis.DefinitionOf(ref), source, analysis, carried, budget);
  }
  if (const auto call = As<Call>(expression)) {
    // Only byte-order-preserving identity views can preserve the direct
    // provenance of a local payload. An arbitrary call is a different result.
    if (!call->args_.empty() &&
        (IsOp(call, "tile.reshape") || IsOp(call, "tile.slice") || IsOp(call, "tile.reinterpret_view") ||
         IsOp(call, "tile.set_validshape") || IsOp(call, "tensor.view") || IsOp(call, "tensor.reshape"))) {
      return UsesValue(call->args_[0], source, analysis, carried, budget);
    }
    return false;
  }
  // Scalar expressions and index tuples can contain nontrivial chains of
  // arithmetic definitions. Walk their immediate operands, preserving the
  // same work budget across fan-out.
  if (const auto binary = std::dynamic_pointer_cast<const BinaryExpr>(expression)) {
    return UsesValue(binary->left_, source, analysis, carried, budget) ||
           UsesValue(binary->right_, source, analysis, carried, budget);
  }
  if (const auto unary = std::dynamic_pointer_cast<const UnaryExpr>(expression)) {
    return UsesValue(unary->operand_, source, analysis, carried, budget);
  }
  if (const auto tuple = As<MakeTuple>(expression)) {
    for (const auto& item : tuple->elements_) {
      if (budget == 0) break;
      if (UsesValue(item, source, analysis, carried, budget)) return true;
    }
  }
  return false;
}

const char* DirectionalValueDependency(const AccessEndpoint& old, const AccessEndpoint& next,
                                       const AccessAnalysis& analysis, const CountedLoop* carried) {
  const auto [old_call, result] = GetStatementCall(old.statement);
  const auto [next_call, next_result] = GetStatementCall(next.statement);
  if (!old_call || !result || !next_call) return "unknown_value_dependency";
  if (!carried) {
    const auto* raw = DescribeStoreReload({old_call, result, old}, {next_call, next_result, next});
    if (std::string_view(raw) == "proved_same_gm_raw" ||
        std::string_view(raw) == "proved_ssa_unknown_gm_window") {
      return raw;
    }
  }
  if (IsOp(next_call, "tile.load") && next_call->args_.size() >= 2) {
    size_t budget = kGuardExpressionLimit;
    if (UsesValue(next_call->args_[1], result.get(), analysis, carried, budget)) return "proved_index_ssa";
    budget = kGuardExpressionLimit;
    if (UsesValue(next_call->args_[0], result.get(), analysis, carried, budget)) {
      return carried ? "proved_yielded_ssa_unknown_gm_window" : "proved_view_ssa_unknown_gm_window";
    }
  }
  for (const auto& branch : next.branch_path) {
    size_t budget = kGuardExpressionLimit;
    if (UsesValue(analysis.Guards().at(branch.id), result.get(), analysis, carried, budget)) {
      return "proved_predicate_ssa";
    }
  }
  return "unknown_value_dependency";
}

const char* CoversCompletion(const DirectionalAccess& old, const DirectionalAccess& next,
                             const AccessAnalysis& analysis, const ExecutionChoice& before,
                             const ExecutionChoice& after, bool carried) {
  if (old.pipe && old.pipe == next.pipe) return "proved_same_pipe";
  const auto& fences = analysis.AllPipeFences();
  if (fences.size() > kDirectionalAccessLimit) return nullptr;
  for (const auto& fence : fences) {
    if (fence.loop_stack != old.endpoint.loop_stack) continue;
    const bool follows_old = old.endpoint.node < fence.node;
    const bool precedes_next = fence.node < next.endpoint.node;
    if ((!carried && follows_old && precedes_next && Executes(fence, before, analysis) == true) ||
        (carried && ((follows_old && Executes(fence, before, analysis) == true) ||
                     (precedes_next && Executes(fence, after, analysis) == true)))) {
      return "proved_all_pipe_fence";
    }
  }
  return nullptr;
}

bool ConsumesLocalWrite(const DirectionalAccess& old, const DirectionalAccess& next,
                        const AccessAnalysis& analysis) {
  if (old.endpoint.access_kind != AccessKind::Write || next.endpoint.access_kind != AccessKind::Read) {
    return false;
  }
  const auto [old_call, result] = GetStatementCall(old.endpoint.statement);
  const auto next_call = GetStatementCall(next.endpoint.statement).first;
  if (!old_call || !result || !next_call || next_call->args_.empty()) return false;
  // The current exact read contracts use the first operand, or the second
  // operand for col_expand. That SSA payload establishes a read-after-write.
  const size_t payload = IsOp(next_call, "tile.col_expand") ? 1 : 0;
  if (payload >= next_call->args_.size()) return false;
  size_t budget = kGuardExpressionLimit;
  return UsesValue(next_call->args_[payload], result.get(), analysis, nullptr, budget);
}

std::vector<ByteSpan> SubtractBytes(const std::vector<ByteSpan>& ranges, ByteSpan covered) {
  std::vector<ByteSpan> uncovered;
  for (const auto& span : ranges) {
    if (!span.Overlaps(covered)) {
      uncovered.push_back(span);
    } else {
      if (span.begin < covered.begin) uncovered.push_back({span.begin, covered.begin});
      if (covered.end < span.end) uncovered.push_back({covered.end, span.end});
    }
  }
  return uncovered;
}

std::vector<ByteSpan> QualifiedBytes(const DirectionalAccess& anchor,
                                     const std::vector<DirectionalAccess>& accesses,
                                     const ExecutionChoice& choice, const AccessAnalysis& analysis,
                                     bool initial, const char** reason) {
  if (!anchor.bytes || (initial && !anchor.pure_write)) {
    *reason = initial ? "unknown_first_write_coverage" : "unknown_last_access_coverage";
    return {};
  }
  std::vector<ByteSpan> remaining{*anchor.bytes};
  bool concurrent_later_access = false;
  for (const auto& other : accesses) {
    if (&other == &anchor || (!initial && other.initial_only) ||
        (other.bytes && !anchor.bytes->Overlaps(*other.bytes))) {
      continue;
    }
    if (initial ? other.endpoint.node > anchor.endpoint.node : other.endpoint.node <= anchor.endpoint.node) {
      continue;
    }
    if (!ControlPathsCompatible(anchor.endpoint.branch_path, other.endpoint.branch_path, std::nullopt)) {
      continue;
    }
    if (other.endpoint.loop_stack != anchor.endpoint.loop_stack) {
      *reason = "unknown_other_iteration_access";
      return {};
    }
    const auto active = Executes(other.endpoint, choice, analysis);
    if (active == false) continue;
    if (!other.bytes || !active) {
      *reason = initial ? "unknown_prior_access" : "unknown_later_access";
      return {};
    }
    if (!initial && !CoversCompletion(anchor, other, analysis, choice, choice, false) &&
        !ConsumesLocalWrite(anchor, other, analysis)) {
      concurrent_later_access = true;
      continue;
    }
    // Subtract only bytes covered by the other access on this execution.
    // Endpoints come from at most 32 accesses, with no per-byte work.
    remaining = SubtractBytes(remaining, *other.bytes);
    if (remaining.empty()) {
      *reason = initial ? "prior_access_touches_bytes" : "later_completion_covers_bytes";
      return {};
    }
  }
  *reason = initial                   ? "proved_first_definition"
            : concurrent_later_access ? "possibly_outstanding_terminal"
                                      : "proved_last_access";
  return remaining;
}

struct HandoffScenario {
  ExecutionChoice before;
  ExecutionChoice after;
};

using IterationPair = std::pair<std::optional<int64_t>, std::optional<int64_t>>;

// Enumerate only bounded, constant loop values. The null pair preserves the
// handoff analysis fallback for an unenumerated loop or no enclosing loop.
std::vector<IterationPair> EnumerateIterations(const CountedLoop* loop, bool carried) {
  std::vector<IterationPair> iterations;
  if (loop && loop->trip_count && *loop->trip_count <= kLoopIterationLimit) {
    const auto step = transform_utils::EvalConstInt(loop->statement->step_);
    const auto start = transform_utils::EvalConstInt(loop->statement->start_);
    if (!step || !start) return {};
    int64_t current = *start;
    for (uint64_t iteration = 0; iteration < *loop->trip_count; ++iteration) {
      if (!carried) iterations.emplace_back(current, current);
      if (iteration + 1 == *loop->trip_count) break;
      // A successor within the signed loop bounds is representable.
      const int64_t following = current + *step;
      if (carried) iterations.emplace_back(current, following);
      current = following;
    }
  } else {
    // Without enumerated IV values, an independent or unconditional guard
    // can still witness a handoff if the loop executes. An IV-dependent guard
    // remains unknown. The reverse case above requires two actual trips.
    iterations.emplace_back(std::nullopt, std::nullopt);
  }
  return iterations;
}

std::vector<HandoffScenario> HandoffScenarios(const DirectionalAccess& old, const DirectionalAccess& next,
                                              bool carried, const AccessAnalysis& analysis,
                                              const CountedLoop** crossed, const char** reason,
                                              bool include_bypass = false) {
  *reason = "unknown_loop_scope";
  const auto& loops = old.endpoint.loop_stack;
  if (loops != next.endpoint.loop_stack || (carried && loops.size() != 1)) return {};
  if (analysis.HasEarlyExit()) {
    *reason = "unknown_early_exit";
    return {};
  }
  if (!carried &&
      !ControlPathsCompatible(old.endpoint.branch_path, next.endpoint.branch_path, std::nullopt)) {
    *reason = "mutually_exclusive";
    return {};
  }
  for (const auto id : loops) {
    const auto& loop = analysis.Loops().at(id);
    if (!loop.statement || loop.statement->kind_ != ForKind::Sequential) return {};
    if (loop.trip_count == 0) {
      *reason = "zero_trip";
      return {};
    }
  }
  const CountedLoop* loop = loops.size() == 1 ? &analysis.Loops().at(loops.front()) : nullptr;
  const auto count = loop ? loop->trip_count : std::nullopt;
  if (carried) {
    *crossed = loop;
    if (!count) {
      *reason = "unknown_trip_count";
      return {};
    }
    if (*count < 2) {
      *reason = "single_trip";
      return {};
    }
  }
  const auto iterations = EnumerateIterations(loop, carried);

  const auto& parameters = analysis.BooleanParameters();
  if (parameters.size() > kBooleanParameterLimit) {
    *reason = "guard_analysis_limit";
    return {};
  }
  std::vector<HandoffScenario> scenarios;
  bool unknown_guard = false;
  const auto* induction = loop ? loop->statement->loop_var_.get() : nullptr;
  for (const auto& [before, after] : iterations) {
    for (size_t assignment = 0; assignment < (size_t{1} << parameters.size()); ++assignment) {
      HandoffScenario scenario{{{}, induction, before}, {{}, induction, after}};
      for (size_t i = 0; i < parameters.size(); ++i) {
        scenario.before.booleans.emplace_back(parameters[i], (assignment & (size_t{1} << i)) != 0);
      }
      scenario.after.booleans = scenario.before.booleans;
      if (include_bypass) {
        scenarios.push_back(std::move(scenario));
        continue;
      }
      const auto old_executes = Executes(old.endpoint, scenario.before, analysis);
      const auto new_executes = Executes(next.endpoint, scenario.after, analysis);
      if (old_executes == false || new_executes == false) continue;
      if (!old_executes || !new_executes) {
        unknown_guard = true;
      } else {
        scenarios.push_back(std::move(scenario));
      }
    }
  }
  if (scenarios.empty()) {
    *reason = unknown_guard ? "unknown_predicate" : "incompatible_predicates";
  } else {
    *reason = carried                    ? "proved_next_iteration"
              : !loops.empty() && !count ? "same_iteration_if_entered"
                                         : "proved_same_iteration";
  }
  return scenarios;
}

using AccumulatorGenerations = std::pair<AccumulatorMode, AccumulatorMode>;

// A skipped or unresolved operation cannot prove its generation's mode.
// Both joins use bounded choices; disagreement across Boolean assignments is
// unknown, while different concrete iterations may prove mixed later modes.
AccumulatorGenerations ClassifyAccumulatorGenerations(const RecordedOperation& operation,
                                                      AccumulatorMode mode, const AccessAnalysis& analysis) {
  constexpr AccumulatorGenerations unknown{AccumulatorMode::Unknown, AccumulatorMode::Unknown};
  const auto& loop_stack = operation.endpoint.loop_stack;
  if (loop_stack.empty() || loop_stack.size() > 2 || analysis.HasEarlyExit()) {
    return unknown;
  }
  std::vector<const CountedLoop*> loops;
  uint64_t total = 1;
  for (const auto id : loop_stack) {
    const auto& loop = analysis.Loops().at(id);
    if (!loop.statement || loop.statement->kind_ != ForKind::Sequential || !loop.trip_count) {
      return unknown;
    }
    if (*loop.trip_count == 0) {
      return {AccumulatorMode::None, AccumulatorMode::None};
    }
    if (*loop.trip_count > kLoopIterationLimit / total) {
      return unknown;
    }
    total *= *loop.trip_count;
    loops.push_back(&loop);
  }
  const auto& parameters = analysis.BooleanParameters();
  if (parameters.size() > kBooleanParameterLimit) {
    return unknown;
  }
  const auto outer = EnumerateIterations(loops[0], false);
  const auto inner = loops.size() == 2 ? EnumerateIterations(loops[1], false)
                                       : std::vector<IterationPair>{{std::nullopt, std::nullopt}};
  if (loops[0]->trip_count != outer.size() || (loops.size() == 2 && loops[1]->trip_count != inner.size())) {
    return unknown;
  }
  std::vector<ExecutionChoice> choices;
  for (const auto& outer_iteration : outer) {
    if (!outer_iteration.second) {
      return unknown;
    }
    for (const auto& inner_iteration : inner) {
      if (loops.size() == 2 && !inner_iteration.second) {
        return unknown;
      }
      ExecutionChoice choice{{}, loops[0]->statement->loop_var_.get(), outer_iteration.second};
      if (loops.size() == 2) {
        choice.second_induction = loops[1]->statement->loop_var_.get();
        choice.second_index = inner_iteration.second;
      }
      choice.diagnostic_arithmetic = true;
      choices.push_back(std::move(choice));
    }
  }
  std::optional<AccumulatorMode> first;
  std::optional<AccumulatorMode> later;
  for (size_t tuple_index = 0; tuple_index < choices.size(); ++tuple_index) {
    std::optional<AccumulatorMode> iteration_mode;
    for (size_t assignment = 0; assignment < (size_t{1} << parameters.size()); ++assignment) {
      auto choice = choices[tuple_index];
      for (size_t j = 0; j < parameters.size(); ++j) {
        choice.booleans.emplace_back(parameters[j], (assignment & (size_t{1} << j)) != 0);
      }
      auto observed = AccumulatorMode::Unknown;
      if (Executes(operation.endpoint, choice, analysis) == true) {
        observed = mode;
        if (observed == AccumulatorMode::Conditional) {
          size_t budget = kGuardExpressionLimit;
          const auto init = EvaluateGuard(operation.call->args_[3], choice, analysis, budget);
          observed = !init   ? AccumulatorMode::Unknown
                     : *init ? AccumulatorMode::Initialize
                             : AccumulatorMode::Accumulate;
        }
      }
      if (!iteration_mode) {
        iteration_mode = observed;
      } else if (*iteration_mode != observed) {
        iteration_mode = AccumulatorMode::Unknown;
      }
    }
    auto& generation = tuple_index == 0 ? first : later;
    const auto observed = iteration_mode.value_or(AccumulatorMode::Unknown);
    if (!generation) {
      generation = observed;
    } else if (*generation == AccumulatorMode::Unknown || observed == AccumulatorMode::Unknown) {
      generation = AccumulatorMode::Unknown;
    } else if (*generation != observed) {
      generation = AccumulatorMode::Mixed;
    }
  }
  return {first.value_or(AccumulatorMode::Unknown),
          later.value_or(total == 1 ? AccumulatorMode::None : AccumulatorMode::Unknown)};
}

void RecordAccumulatorGenerations(AccessRecorder& recorder, const AccessAnalysis& analysis) {
  // Pair filtering can omit intervening operands. Key by static call and
  // expression site rather than relying on diagnostic-record adjacency.
  using Key = std::tuple<const Call*, size_t, size_t>;
  std::map<Key, AccumulatorGenerations> cache;
  for (size_t i = 0; i < recorder.operations.size(); ++i) {
    auto& access = recorder.accesses[i];
    auto& operation = recorder.operations[i];
    if (!operation.accumulator_mode || operation.endpoint.loop_stack.empty()) continue;
    const Key key{operation.call.get(), operation.endpoint.node, operation.endpoint.global_order};
    auto found = cache.find(key);
    if (found == cache.end()) {
      found =
          cache.emplace(key, ClassifyAccumulatorGenerations(operation, *operation.accumulator_mode, analysis))
              .first;
    }
    operation.first_generation = found->second.first;
    access.accumulator_first_generation = AccumulatorModeName(operation.first_generation);
    access.accumulator_later_generations = AccumulatorModeName(found->second.second);
  }
}

const char* CheckFirstDefinitions(std::vector<ByteSpan> undefined,
                                  const std::vector<DirectionalAccess>& accesses,
                                  const AccessEndpoint& context, const ExecutionChoice& choice,
                                  const AccessAnalysis& analysis) {
  for (const auto& access : accesses) {
    if (undefined.empty()) return nullptr;
    if (access.bytes && std::none_of(undefined.begin(), undefined.end(),
                                     [&](ByteSpan span) { return span.Overlaps(*access.bytes); })) {
      continue;
    }
    if (access.endpoint.loop_stack != context.loop_stack) return "unknown_other_iteration_access";
    const auto active = Executes(access.endpoint, choice, analysis);
    if (active == false) continue;
    if (!active || !access.bytes) return "unknown_first_use_on_incoming_path";
    if (!access.pure_write) return "read_before_first_write";
    undefined = SubtractBytes(undefined, *access.bytes);
  }
  // An execution that never touches these bytes need not initialize them.
  return nullptr;
}

std::vector<ByteSpan> UniversallyFirstBytes(const DirectionalAccess& next,
                                            const std::vector<DirectionalAccess>& accesses,
                                            const AccessAnalysis& analysis, const char** reason) {
  const CountedLoop* unused = nullptr;
  // Use only the writer's guard. An old access's guard must not hide an
  // incoming path on which the write is preceded by a read or another write.
  const auto scenarios = HandoffScenarios(next, next, false, analysis, &unused, reason, true);
  if (scenarios.empty() || !next.bytes) return {};
  std::vector<ByteSpan> common{*next.bytes};
  for (const auto& scenario : scenarios) {
    const auto active = Executes(next.endpoint, scenario.after, analysis);
    if (active == false) continue;
    if (!active) {
      *reason = "unknown_initial_predicate";
      return {};
    }
    const auto first = QualifiedBytes(next, accesses, scenario.after, analysis, true, reason);
    std::vector<ByteSpan> intersection;
    for (const auto& a : common) {
      for (const auto& b : first) {
        if (a.Overlaps(b)) intersection.push_back({std::max(a.begin, b.begin), std::min(a.end, b.end)});
      }
    }
    if (intersection.empty()) return {};
    common = std::move(intersection);
  }
  for (const auto& scenario : scenarios) {
    if (const char* blocker =
            CheckFirstDefinitions(common, accesses, next.endpoint, scenario.after, analysis)) {
      *reason = blocker;
      return {};
    }
  }
  *reason = "proved_first_definition";
  return common;
}

bool IsExternalRoot(const AllocationPlan& plan, size_t interval, const AccessAnalysis& analysis) {
  if (analysis.IsParameterInterval(interval)) return true;
  const auto value = plan.intervals[interval].variable;
  if (!analysis.DefinitionOf(value)) return true;
  const auto base = GetDefinedMemRef(As<TileType>(value->GetType()))->base_.get();
  return plan.declared_allocation_sizes.count(base) != 0;
}

FrontierModels::DirectionalRoles BuildDirectionalRoles(const AllocationPlan& plan, size_t interval,
                                                       const AccessAnalysis& analysis,
                                                       ReuseRecognitionWork* work) {
  FrontierModels::DirectionalRoles roles;
  const auto& accesses = analysis.DirectionalAccesses(interval);
  if (accesses.size() > kDirectionalAccessLimit) {
    if (work) ++work->bounded_analysis_fallbacks;
    return roles;
  }
  if (accesses.empty() || IsExternalRoot(plan, interval, analysis)) return roles;
  const ByteSpan whole{0, plan.intervals[interval].size};
  const bool old_is_complete = std::all_of(accesses.begin(), accesses.end(), [](const auto& access) {
    return access.bytes.has_value() && access.pipe.has_value();
  });
  for (const auto& access : accesses) {
    if (!access.bytes || !whole.Contains(*access.bytes)) continue;
    const auto call = GetStatementCall(access.endpoint.statement).first;
    if (old_is_complete && access.pipe == PipeType::MTE3 && access.endpoint.access_kind == AccessKind::Read &&
        IsOp(call, "tile.store")) {
      roles.stores.push_back(&access);
    }
    if (access.pure_write && access.pipe == PipeType::V &&
        (IsOp(call, "tile.full") || IsOp(call, "tile.muls"))) {
      const char* reason = nullptr;
      const auto initial = UniversallyFirstBytes(access, accesses, analysis, &reason);
      if (initial.size() == 1 && initial.front().Contains(whole)) roles.initial_writes.push_back(&access);
    }
  }
  return roles;
}

bool HasUnresolvedFence(const DirectionalAccess& old, const DirectionalAccess& next,
                        const HandoffScenario& scenario, bool carried, const AccessAnalysis& analysis) {
  for (const auto& fence : analysis.AllPipeFences()) {
    const bool follows_old = old.endpoint.node < fence.node;
    const bool precedes_next = fence.node < next.endpoint.node;
    if (carried ? !follows_old && !precedes_next : !follows_old || !precedes_next) continue;
    // An intervening barrier in a different loop may also complete the old
    // local access. Nested-loop fencing needs a separate execution model.
    if (fence.loop_stack != old.endpoint.loop_stack) return true;
    if ((follows_old && !Executes(fence, scenario.before, analysis)) ||
        (precedes_next && !Executes(fence, scenario.after, analysis))) {
      return true;
    }
  }
  return false;
}

std::optional<std::vector<dsa::PairedReuseWindow>> DirectionalPenalty(
    const AccessAnalysis& analysis, const FrontierModels::DirectionalRoles& old,
    const FrontierModels::DirectionalRoles& next, size_t old_interval, uint64_t old_bytes, bool swap_windows,
    ReuseRecognitionWork* work) {
  // A fill has no GM, index or value dependency on the store. A multiply
  // needs both its operands from before the store for the same guarantee.
  constexpr size_t kEndpointPairLimit = 16;
  if (old.stores.size() * next.initial_writes.size() > kEndpointPairLimit) {
    if (work) ++work->bounded_analysis_fallbacks;
    return std::nullopt;
  }
  std::set<std::array<uint64_t, 4>> window_keys;
  bool exceeded = false;
  const auto& accesses = analysis.DirectionalAccesses(old_interval);
  for (const auto* store : old.stores) {
    for (const auto* write : next.initial_writes) {
      if (work) ++work->endpoint_tests;
      if (!write->bytes || store->endpoint.node >= write->endpoint.node) continue;
      const ByteSpan new_span = *write->bytes;
      const auto writer = GetStatementCall(write->endpoint.statement).first;
      if (IsOp(writer, "tile.muls") &&
          !analysis.OperandsPredateStore(writer, store->endpoint, write->endpoint)) {
        continue;
      }
      const CountedLoop* crossed = nullptr;
      const char* reason = nullptr;
      for (const auto& scenario : HandoffScenarios(*store, *write, false, analysis, &crossed, &reason)) {
        if (CoversCompletion(*store, *write, analysis, scenario.before, scenario.after, false) ||
            HasUnresolvedFence(*store, *write, scenario, false, analysis)) {
          continue;
        }
        const auto terminal = QualifiedBytes(*store, accesses, scenario.before, analysis, false, &reason);
        if (terminal.size() != 1) continue;
        const auto& old_span = terminal.front();
        if (old_span.Contains({0, old_bytes})) return std::vector<dsa::PairedReuseWindow>{};

        // The allocation pair is the unit of cost. Equivalent paths and
        // aliased views provide alternative windows for that same charge.
        const auto first = swap_windows ? new_span : old_span;
        const auto second = swap_windows ? old_span : new_span;
        if (!exceeded) {
          window_keys.insert({first.begin, first.end, second.begin, second.end});
          exceeded = window_keys.size() > kDirectionalAccessLimit;
        }
      }
    }
  }
  if (exceeded && work) ++work->bounded_analysis_fallbacks;
  if (exceeded || window_keys.empty()) return std::nullopt;
  std::vector<dsa::PairedReuseWindow> windows;
  windows.reserve(window_keys.size());
  for (const auto& key : window_keys) {
    windows.push_back({{key[0], key[1]}, {key[2], key[3]}});
  }
  return windows;
}

ReuseHandoffWitness DescribeWitness(const PairRecorder& recorder, const OrderIndex& order,
                                    const AccessEndpoint& old, const AccessEndpoint& next, bool loop_carried,
                                    const char* blocker, std::optional<size_t> crossed_loop) {
  const auto& first = recorder.explanation.accesses[old.record];
  const auto& second = recorder.explanation.accesses[next.record];
  ReuseHandoffWitness witness{old.record,
                              next.record,
                              crossed_loop,
                              blocker ? blocker : "candidate",
                              "not_evaluated",
                              "not_evaluated",
                              "not_evaluated",
                              "not_evaluated",
                              {},
                              "not_evaluated"};
  if (blocker) return witness;

  // Compare spans at equal bases only. The planner still owns the relative
  // placement, and a diagnostic must not claim the allocations actually alias.
  witness.local_intersection =
      first.footprint == "exact" && second.footprint == "exact" ? "proved_at_equal_bases" : "unknown";
  if (loop_carried) {
    witness.indexed_order = "loop_backedge_not_in_index";
    witness.value_dependency = "unknown_value_dependency";
  } else {
    witness.indexed_order = order.HappensBefore(old.node, next.node) ? "ordered_in_index" : "not_in_index";
    witness.value_dependency = DescribeStoreReload(recorder.inventory.operations[old.record],
                                                   recorder.inventory.operations[next.record]);
  }
  witness.completion =
      !loop_carried && !CoversControlPath(next, old) ? "unknown_bypass_path" : "unknown_async_release";
  return witness;
}

enum class CompletionState { Complete, PotentiallyOutstanding, Unknown, NotApplicable };

struct ReadCompletion {
  const char* reason;
  CompletionState state;
};

// Both accumulator and Vec stores read asynchronously. Evaluate the actual
// issuing pipes and intervening fences independently of the bytes they touch.
ReadCompletion StoreReadCompletion(const DirectionalAccess& old, const DirectionalAccess& next,
                                   const AccessAnalysis& analysis, bool carried) {
  const HandoffScenario scenario{};
  if (const auto* reason = CoversCompletion(old, next, analysis, scenario.before, scenario.after, carried)) {
    return {reason, CompletionState::Complete};
  }
  if (analysis.HasUnmodelledSync()) return {"unmodelled_sync", CompletionState::Unknown};
  if (analysis.AllPipeFences().size() > kDirectionalAccessLimit) {
    return {"fence_analysis_limit", CompletionState::Unknown};
  }
  if (HasUnresolvedFence(old, next, scenario, carried, analysis)) {
    return {"unknown_fence_guard", CompletionState::Unknown};
  }
  return {"potentially_outstanding", CompletionState::PotentiallyOutstanding};
}

enum class GmDependency { NotExamined, NoLoads, Disjoint, Unknown };

struct MadIssueEvidence {
  bool reaches_store_result = false;
  const char* blocker = nullptr;
  GmDependency gm = GmDependency::NotExamined;
  std::vector<std::pair<size_t, size_t>> disjoint_parameters;
  std::optional<size_t> blocking_node;
  std::optional<size_t> blocking_interval;
};

MadIssueEvidence AnalyzeMadIssue(const RecordedOperation& store, const RecordedOperation& first,
                                 const AccessAnalysis& analysis, const FunctionPtr& callee,
                                 CallerGmDisjointness& caller_storage) {
  const auto& mad = first.endpoint;
  struct IssueContext {
    const AccessAnalysis& analysis;
    const Var* store_result;
    size_t store_node;
    size_t mad_node;
    const AccessEndpoint& mad;
    mutable std::optional<size_t> blocking_node;
    mutable std::optional<size_t> blocking_interval;
    mutable const char* stability_blocker = "unknown_issue_budget";
    ExprPtr Definition(const VarPtr& var) const { return analysis.DefinitionOf(var); }
    std::optional<size_t> DefinitionNode(const Var* var) const { return analysis.DefinitionNode(var); }
    bool IsParameter(const Var* var) const { return analysis.IsParameter(var); }
    bool IsLoopInduction(const Var* var) const {
      return std::any_of(mad.loop_stack.begin(), mad.loop_stack.end(), [&](size_t id) {
        const auto found = analysis.Loops().find(id);
        return found != analysis.Loops().end() && found->second.statement &&
               found->second.statement->loop_var_.get() == var;
      });
    }
    bool IsConditionalDefinition(const Var* var) const { return analysis.IsConditionalDefinition(var, mad); }
    bool PreStoreLoadFinished(size_t load_node) const {
      const auto& fences = analysis.AllPipeFences();
      if (fences.size() > kDirectionalAccessLimit) return false;
      return std::any_of(fences.begin(), fences.end(), [&](const auto& fence) {
        return load_node < fence.node && fence.node < store_node && fence.branch_path.empty() &&
               fence.loop_stack.empty();
      });
    }
    std::optional<bool> Stable(const VarPtr& var, size_t& budget) const {
      if (analysis.DiagnosticWritesOverflow()) {
        stability_blocker = "unknown_write_index_limit";
        return std::nullopt;
      }
      const auto interval = analysis.IntervalOf(var);
      if (!interval) {
        stability_blocker = "unknown_untracked_local_storage";
        return false;
      }
      const auto definition = analysis.DefinitionNode(var.get());
      const auto written =
          analysis.MayWriteBetween(*interval, definition, mad_node, budget, blocking_node, blocking_interval);
      stability_blocker = written ? "unknown_intervening_write" : "unknown_issue_budget";
      return written ? std::optional{!*written} : std::nullopt;
    }
    const char* StabilityBlocker() const { return stability_blocker; }
  } context{analysis, store.result.get(), store.endpoint.node, mad.node,
            mad,      std::nullopt,       std::nullopt,        "unknown_issue_budget"};
  reuse_access::IssueDependency issue;
  if (analysis.DiagnosticWritesOverflow()) issue.Block("unknown_write_index_limit");
  const auto& call = first.call;
  const size_t first_input = IsOp(call, "tile.matmul_acc") ? 1 : 0;
  if (!call || call->args_.size() < first_input + 2) {
    issue.Block("unknown_mad_operands");
  } else {
    // The old accumulator argument is intentionally excluded only after the
    // first-generation initializer has been proved above.
    for (size_t i = first_input; i < call->args_.size(); ++i) {
      if (issue.budget == 0) {
        issue.Block("unknown_issue_budget");
        break;
      }
      issue.Visit(call->args_[i], context);
    }
  }
  for (const auto id : mad.loop_stack) {
    const auto found = analysis.Loops().find(id);
    if (found == analysis.Loops().end() || !found->second.statement) {
      issue.Block("unknown_loop_control");
      continue;
    }
    const auto* loop = found->second.statement;
    if (issue.budget == 0) {
      issue.Block("unknown_issue_budget");
      break;
    }
    issue.Visit(loop->start_, context);
    issue.Visit(loop->stop_, context);
    issue.Visit(loop->step_, context);
  }
  for (const auto& branch : mad.branch_path) {
    issue.Visit(analysis.Guards().at(branch.id), context);
  }
  MadIssueEvidence result{issue.reaches_store_result, issue.blocker,
                          GmDependency::NotExamined,  {},
                          context.blocking_node,      context.blocking_interval};
  if (issue.blocker) return result;
  if (issue.gm_load_bases.empty()) {
    result.gm = GmDependency::NoLoads;
  } else {
    if (store.call->args_.size() > 2) {
      result.disjoint_parameters =
          caller_storage.Prove(callee, AsVarLike(store.call->args_[2]).get(), issue.gm_load_bases);
    }
    result.gm = result.disjoint_parameters.size() == issue.gm_load_bases.size() ? GmDependency::Disjoint
                                                                                : GmDependency::Unknown;
  }
  return result;
}

std::optional<ByteSpan> ExactContiguousSpan(const std::optional<ReusePhysicalFootprint>& range) {
  if (!range || !range->must || !range->may) return std::nullopt;
  const auto& a = *range->must;
  const auto& b = *range->may;
  if (a.rows != 1 || b.rows != 1 || a.offset != b.offset || a.width != b.width || a.width == 0 ||
      a.width > std::numeric_limits<uint64_t>::max() - a.offset) {
    return std::nullopt;
  }
  return ByteSpan{a.offset, a.offset + a.width};
}

// Both endpoints execute in forward order on the first visit. The dependency
// index separately records whether it already orders those two instructions.
struct AccumulatorHandoff {
  size_t old_access;
  size_t new_access;
  bool ordered_in_index;
  AccumulatorMode first_generation;
  ByteSpan old_read;
  ByteSpan new_write;
  uint64_t new_allocation_size;
  ReadCompletion completion;
  MadIssueEvidence issue;

  [[nodiscard]] std::optional<dsa::PairedReuseWindow> Window() const {
    if (first_generation != AccumulatorMode::Initialize ||
        completion.state != CompletionState::PotentiallyOutstanding || issue.blocker ||
        issue.reaches_store_result ||
        (issue.gm != GmDependency::Disjoint && issue.gm != GmDependency::NoLoads) || new_write.begin != 0 ||
        new_write.end != new_allocation_size) {
      return std::nullopt;
    }
    return dsa::PairedReuseWindow{{old_read.begin, old_read.end}, {new_write.begin, new_write.end}};
  }
};

std::optional<AccumulatorHandoff> AnalyzeAccumulatorHandoff(
    size_t prior, size_t following, const AllocationPlan& plan, const AccessAnalysis& analysis,
    const AccessRecorder& inventory, const FunctionPtr& callee, CallerGmDisjointness& caller_storage) {
  if (plan.intervals[prior].memory_space != MemorySpace::Acc ||
      plan.intervals[following].memory_space != MemorySpace::Acc || analysis.HasEarlyExit() ||
      analysis.ExceedsDirectionalControlDepth() || IsExternalRoot(plan, prior, analysis) ||
      IsExternalRoot(plan, following, analysis)) {
    return std::nullopt;
  }

  const auto& accesses = inventory.accesses;
  const auto& operations = inventory.operations;
  std::optional<size_t> terminal;
  std::optional<size_t> initial;
  for (size_t i = 0; i < accesses.size(); ++i) {
    const auto& access = accesses[i];
    if (operations[i].metadata) continue;
    if (access.interval == prior) {
      terminal = i;
    } else if (access.interval == following && !initial) {
      initial = i;
    }
  }
  if (!terminal || !initial) return std::nullopt;
  const auto& store = operations[*terminal];
  const auto& first = operations[*initial];
  // Find the write phase by stable occurrence coordinates. Pair-filtered
  // records can omit any number of other operands between the two phases.
  size_t write = *initial;
  if (first.endpoint.access_kind == AccessKind::Read && first.accumulator_mode) {
    const Site site = first.endpoint.GetSite();
    const auto found = std::find_if(operations.begin(), operations.end(), [&](const auto& operation) {
      const Site candidate = operation.endpoint.GetSite();
      return operation.call == first.call && candidate.statement == site.statement &&
             candidate.expression == site.expression && candidate.position == site.position &&
             candidate.operand == site.operand && candidate.phase == AccessKind::Write;
    });
    if (found == operations.end()) return std::nullopt;
    write = static_cast<size_t>(found - operations.begin());
  }
  if (write >= accesses.size() || accesses[write].interval != following ||
      operations[write].call != first.call || operations[write].endpoint.node != first.endpoint.node ||
      !first.endpoint.branch_path.empty() || !store.endpoint.branch_path.empty() ||
      !store.endpoint.loop_stack.empty() || store.endpoint.node >= first.endpoint.node ||
      (store.endpoint.statement->GetKind() != ObjectKind::AssignStmt &&
       store.endpoint.statement->GetKind() != ObjectKind::EvalStmt) ||
      (first.endpoint.statement->GetKind() != ObjectKind::AssignStmt &&
       first.endpoint.statement->GetKind() != ObjectKind::EvalStmt)) {
    return std::nullopt;
  }
  const auto old_range = ExactContiguousSpan(accesses[*terminal].physical_footprint);
  const auto new_range = ExactContiguousSpan(accesses[write].physical_footprint);
  const auto mode = operations[write].first_generation;
  if ((mode != AccumulatorMode::Initialize && mode != AccumulatorMode::Accumulate) ||
      !operations[write].supported || operations[write].endpoint.access_kind != AccessKind::Write ||
      store.endpoint.access_kind != AccessKind::Read || store.endpoint.operand_index != 0 ||
      !IsOp(store.call, "tile.store") || !old_range || !new_range) {
    return std::nullopt;
  }
  const DirectionalAccess old{store.endpoint, PipeType::FIX, std::nullopt};
  const DirectionalAccess next{operations[write].endpoint, PipeType::M, std::nullopt};
  MadIssueEvidence issue;
  if (mode == AccumulatorMode::Initialize) {
    issue = AnalyzeMadIssue(store, operations[write], analysis, callee, caller_storage);
  }
  return AccumulatorHandoff{*terminal,
                            write,
                            analysis.Order().HappensBefore(old.endpoint.node, next.endpoint.node),
                            mode,
                            *old_range,
                            *new_range,
                            plan.intervals[following].size,
                            StoreReadCompletion(old, next, analysis, false),
                            std::move(issue)};
}

ReuseHandoffWitness DescribeAccumulatorHandoff(const AccumulatorHandoff& handoff) {
  const auto& issue = handoff.issue;
  ReuseHandoffWitness witness{};
  witness.old_access = handoff.old_access;
  witness.new_access = handoff.new_access;
  witness.reason = "boxed_accumulator_handoff";
  witness.last_access = "terminal_fix_read";
  const bool fresh = handoff.first_generation == AccumulatorMode::Initialize;
  witness.first_definition = fresh ? "initializing_mad_on_first_iteration" : "accumulates_live_value";
  witness.execution_path = "proved_forward";
  witness.indexed_order = handoff.ordered_in_index ? "ordered_in_index" : "not_in_index";
  witness.local_intersection =
      handoff.old_read.Overlaps(handoff.new_write) ? "proved_at_equal_bases" : "disjoint_at_equal_bases";
  witness.explicit_store_rule = "not_evaluated";
  witness.old_byte_offset = handoff.old_read.begin;
  witness.old_byte_size = handoff.old_read.end - handoff.old_read.begin;
  witness.new_byte_offset = handoff.new_write.begin;
  witness.new_byte_size = handoff.new_write.end - handoff.new_write.begin;
  witness.completion = handoff.completion.reason;
  witness.issue_blocking_node = issue.blocking_node;
  witness.issue_blocking_interval = issue.blocking_interval;
  witness.value_dependency = !fresh                       ? "requires_live_accumulator"
                             : issue.reaches_store_result ? "proved_store_result_ssa_path"
                             : issue.blocker              ? issue.blocker
                                                          : "proved_no_store_result_ssa_path";
  switch (issue.gm) {
    case GmDependency::NoLoads:
      witness.gm_alias = "not_applicable";
      break;
    case GmDependency::Disjoint:
      witness.gm_alias = "proved_caller_disjoint";
      break;
    case GmDependency::Unknown:
      witness.gm_alias = "unknown_gm_alias";
      break;
    case GmDependency::NotExamined:
      witness.gm_alias = "unknown_not_examined";
      break;
  }
  witness.gm_disjoint_parameters = issue.disjoint_parameters;
  if (auto window = handoff.Window()) witness.shadow_windows.push_back(*window);
  return witness;
}

// Enrich a bounded copy for the requested pair only. A diagnostic proof about
// a sliced gather must never alter the frontiers used to price allocation.
std::vector<DirectionalAccess> DirectionalAccessesForExplanation(size_t interval, const AllocationPlan& plan,
                                                                 const AccessAnalysis& analysis,
                                                                 const PairRecorder& recorder) {
  auto accesses = analysis.DirectionalAccesses(interval);
  for (auto& access : accesses) {
    if (access.endpoint.record == kNoAccessRecord || access.endpoint.access_kind != AccessKind::Write) {
      continue;
    }
    const auto& footprint = recorder.explanation.accesses[access.endpoint.record].physical_footprint;
    if (footprint && footprint->reason == "proved_alternating_gather_result") {
      // The proof requires a fresh output distinct from the source allocation.
      access.bytes = ByteSpan{0, plan.intervals[interval].size};
      access.pure_write = true;
    }
  }
  return accesses;
}

ReuseDirectionExplanation ExplainDirectionalProof(size_t old_interval, size_t new_interval, bool carried,
                                                  const AllocationPlan& plan, const AccessAnalysis& analysis,
                                                  const PairRecorder& recorder) {
  ReuseDirectionExplanation result{old_interval, new_interval, carried, "no_exact_handoff", {}};
  if (analysis.ExceedsDirectionalControlDepth()) {
    result.reason = "control_depth_limit";
    return result;
  }
  const auto old_accesses = DirectionalAccessesForExplanation(old_interval, plan, analysis, recorder);
  const auto new_accesses = DirectionalAccessesForExplanation(new_interval, plan, analysis, recorder);
  if (old_accesses.size() > kDirectionalAccessLimit || new_accesses.size() > kDirectionalAccessLimit) {
    result.reason = "access_analysis_limit";
    return result;
  }
  if (old_accesses.empty() || new_accesses.empty()) return result;
  if (IsExternalRoot(plan, old_interval, analysis) || IsExternalRoot(plan, new_interval, analysis)) {
    result.reason = "external_or_declared_root";
    return result;
  }
  constexpr size_t kWitnessLimit = 256;
  for (const auto& old : old_accesses) {
    if (!old.bytes || old.initial_only) continue;
    for (const auto& next : new_accesses) {
      if (!next.bytes || !next.pure_write || old.endpoint.node == next.endpoint.node ||
          (old.endpoint.node > next.endpoint.node) != carried) {
        continue;
      }
      const CountedLoop* crossed = nullptr;
      const char* execution = nullptr;
      const auto scenarios = HandoffScenarios(old, next, carried, analysis, &crossed, &execution);
      const auto crossed_id = crossed ? std::optional<size_t>(old.endpoint.loop_stack.back()) : std::nullopt;
      auto witness = DescribeWitness(recorder, analysis.Order(), old.endpoint, next.endpoint, carried,
                                     "unqualified", crossed_id);
      witness.execution_path = execution;
      witness.value_dependency = DirectionalValueDependency(old.endpoint, next.endpoint, analysis, crossed);
      const auto writer = GetStatementCall(next.endpoint.statement).first;
      if (const char* blocker = analysis.DirectionalPolicyBlocker()) {
        witness.directional_policy = blocker;
      } else if (IsOp(writer, "tile.muls") &&
                 !analysis.OperandsPredateStore(writer, old.endpoint, next.endpoint)) {
        witness.directional_policy = "unproved_pre_store_operand_version";
      }
      witness.completion = "not_evaluated";
      witness.local_intersection =
          old.bytes->Overlaps(*next.bytes) ? "proved_at_equal_bases" : "disjoint_at_equal_bases";
      witness.old_byte_offset = old.bytes->begin;
      witness.old_byte_size = old.bytes->end - old.bytes->begin;
      witness.new_byte_offset = next.bytes->begin;
      witness.new_byte_size = next.bytes->end - next.bytes->begin;
      if (scenarios.empty()) witness.reason = execution;
      const char* first_definition = "not_evaluated";
      const auto initial = scenarios.empty()
                               ? std::vector<ByteSpan>{}
                               : UniversallyFirstBytes(next, new_accesses, analysis, &first_definition);
      for (const auto& scenario : scenarios) {
        const char* last_access = nullptr;
        const auto terminal =
            QualifiedBytes(old, old_accesses, scenario.before, analysis, false, &last_access);
        witness.last_access = last_access;
        witness.first_definition = first_definition;
        if (terminal.empty() || initial.empty()) {
          witness.reason = terminal.empty() ? last_access : first_definition;
          continue;
        }
        if (const char* completion =
                CoversCompletion(old, next, analysis, scenario.before, scenario.after, carried)) {
          witness.completion = completion;
          witness.reason = "ordered_completion";
          continue;
        }
        witness.completion = "unknown_async_release";
        if (!analysis.DirectionalPolicyBlocker() &&
            HasUnresolvedFence(old, next, scenario, carried, analysis)) {
          witness.directional_policy = "unresolved_fence";
        }
        if (terminal.size() != 1 || initial.size() != 1) {
          witness.reason = "multiple_exact_segments";
          continue;
        }
        witness.old_byte_offset = terminal.front().begin;
        witness.old_byte_size = terminal.front().end - terminal.front().begin;
        witness.new_byte_offset = initial.front().begin;
        witness.new_byte_size = initial.front().end - initial.front().begin;
        witness.local_intersection =
            terminal.front().Overlaps(initial.front()) ? "proved_at_equal_bases" : "disjoint_at_equal_bases";
        witness.reason = "candidate";
        result.reason = "candidate";
        const auto old_call = GetStatementCall(old.endpoint.statement).first;
        const auto source = writer && !writer->args_.empty() ? AsVarLike(writer->args_[0]) : nullptr;
        const auto source_interval = analysis.IntervalOf(source);
        // A shadow window requires issue independence in addition to the
        // first/terminal byte query. In particular, the gather must not read
        // the reused old root, and its already-defined input must be stable.
        // Identical scope and no unresolved fence keep both endpoints on the
        // same visit; later consumers of the gathered value are unaffected.
        const auto& records = recorder.explanation.accesses;
        const auto& result_footprint = next.endpoint.record < records.size()
                                           ? records[next.endpoint.record].physical_footprint
                                           : std::optional<ReusePhysicalFootprint>{};
        if (!carried && IsOp(old_call, "tile.store") && old.pipe == PipeType::MTE3 &&
            old.endpoint.access_kind == AccessKind::Read && old.endpoint.operand_index == 0 &&
            IsOp(writer, "tile.gather_mask") && next.pipe == PipeType::V &&
            next.endpoint.access_kind == AccessKind::Write &&
            next.endpoint.operand_position == OperandPosition::Result && result_footprint &&
            result_footprint->reason == "proved_alternating_gather_result" && source_interval &&
            *source_interval != old_interval && *source_interval != new_interval &&
            old.endpoint.branch_path == next.endpoint.branch_path &&
            old.endpoint.loop_stack == next.endpoint.loop_stack && !analysis.HasEarlyExit() &&
            !analysis.HasUnmodelledSync() &&
            analysis.OperandsPredateStore(writer, old.endpoint, next.endpoint) &&
            !HasUnresolvedFence(old, next, scenario, false, analysis)) {
          witness.shadow_windows.push_back(
              {{terminal.front().begin, terminal.front().end}, {initial.front().begin, initial.front().end}});
        }
        break;
      }
      if (result.witnesses.size() == kWitnessLimit) {
        result.witnesses_truncated = true;
        if (witness.reason == "candidate") {
          result.witnesses.back() = std::move(witness);
          return result;
        }
      } else {
        result.witnesses.push_back(std::move(witness));
      }
    }
  }
  return result;
}

void RecordGmDependencies(PairRecorder& recorder, const OrderIndex& order) {
  std::unordered_map<const Var*, size_t> store_by_result;
  for (size_t index = 0; index < recorder.inventory.operations.size(); ++index) {
    const auto& op = recorder.inventory.operations[index];
    const auto& access = recorder.explanation.accesses[index];
    if (!op.call || !op.result) continue;
    if (op.endpoint.access_kind == AccessKind::Read && IsOp(op.call, "tile.store") && access.index == 0) {
      store_by_result.emplace(op.result.get(), index);
      continue;
    }
    if (op.endpoint.access_kind != AccessKind::Write || !IsOp(op.call, "tile.load") ||
        op.call->args_.empty()) {
      continue;
    }
    const auto store = store_by_result.find(AsVarLike(op.call->args_[0]).get());
    if (store == store_by_result.end()) continue;
    const auto& old = recorder.inventory.operations[store->second];
    if (recorder.explanation.accesses[store->second].interval == access.interval ||
        !CoversControlPath(old.endpoint, op.endpoint)) {
      continue;
    }
    auto witness = DescribeWitness(recorder, order, old.endpoint, op.endpoint, false, nullptr, std::nullopt);
    witness.reason = "store_to_reload_ssa";
    if (witness.value_dependency == "proved_same_gm_raw") {
      const auto tensor = AsTensorTypeLike(old.result->GetType());
      witness.gm_base = tensor->memref_ ? (*tensor->memref_)->base_->name_hint_ : old.result->name_hint_;
    }
    recorder.explanation.gm_dependencies.push_back(std::move(witness));
  }
}

enum class HandoffRule : uint8_t { Legacy, ExplicitStore, OperandRoles };

ReuseDirectionExplanation ExplainDirection(size_t old, size_t next, bool loop_carried,
                                           const AllocationFrontier& prior, const AllocationFrontier& later,
                                           const PairRecorder& recorder, const OrderIndex& order,
                                           const AccessAnalysis& analysis, HandoffRule rule) {
  ReuseDirectionExplanation direction{old, next, loop_carried, "no_handoff", {}};
  if (const char* blocker = FrontierBlocker(prior, later)) {
    direction.reason = blocker;
    return direction;
  }
  constexpr size_t kWitnessLimit = 256;
  for (const auto& terminal : prior.terminal) {
    for (const auto& initial : later.initial_write) {
      std::optional<size_t> loop;
      const char* blocker = HandoffBlocker(analysis, prior, terminal, initial, loop_carried, &loop);
      const char* extension_blocker = nullptr;
      if (rule == HandoffRule::ExplicitStore && !blocker) {
        extension_blocker = ExplicitStoreRuleBlocker(analysis, terminal, initial, loop_carried);
      }
      if (rule == HandoffRule::OperandRoles && !blocker) {
        extension_blocker = OperandRoleRuleBlocker(prior, later, terminal, initial);
      }
      const bool eligible = !blocker && !extension_blocker;
      if (extension_blocker && direction.reason == "no_handoff") direction.reason = "no_qualified_handoff";
      if (direction.witnesses.size() == kWitnessLimit) {
        direction.witnesses_truncated = true;
        if (direction.reason == "candidate") return direction;
        if (!eligible) continue;
        // Preserve a qualifying endpoint pair even when the first one comes
        // after the diagnostics cap. Promotion itself never uses this cap.
        direction.witnesses.pop_back();
      }
      if (eligible) direction.reason = "candidate";
      const auto* witness_blocker =
          rule == HandoffRule::OperandRoles && !blocker ? extension_blocker : blocker;
      auto witness = DescribeWitness(recorder, order, terminal, initial, loop_carried, witness_blocker, loop);
      if (rule == HandoffRule::ExplicitStore && !blocker) {
        witness.explicit_store_rule = extension_blocker ? extension_blocker : "qualified";
        if (witness.explicit_store_rule == "shared_gm_storage") {
          witness.value_dependency = "proved_shared_gm_storage_unknown_window";
        }
      }
      direction.witnesses.push_back(std::move(witness));
      if (direction.witnesses_truncated && eligible) return direction;
    }
  }
  return direction;
}

// Explain a bounded SSA path from the later root's writer through a scalar
// tile.read into a different tile.read's index. This does not establish that
// aliases have not overwritten the producer's storage, nor any FIX/DMA wait.
void RecordIndexDependency(size_t incoming, const AccessAnalysis& analysis, PairRecorder& recorder) {
  auto& report = recorder.explanation;
  report.index_dependency_status = "no_matching_tile_read_index";
  if (analysis.IndexReadSitesOverflow()) {
    report.index_dependency_status = "read_site_limit";
    return;
  }
  if (analysis.ExceedsDirectionalControlDepth()) {
    report.index_dependency_status = "control_depth_limit";
    return;
  }
  if (recorder.inventory.operations.size() > 256) {
    report.index_dependency_status = "pair_access_limit";
    return;
  }
  const auto& reads = analysis.IndexReadSites();
  const auto& operations = recorder.inventory.operations;
  const auto& accesses = recorder.inventory.accesses;
  size_t remaining = 4096;
  for (const auto& source : reads) {
    if (remaining == 0) {
      report.index_dependency_status = "index_trace_budget";
      return;
    }
    --remaining;
    if (source.interval != incoming) continue;
    const VarPtr payload = AsVarLike(source.call->args_[0]);
    const auto producer = payload ? As<Call>(analysis.DefinitionOf(payload)) : nullptr;
    std::optional<size_t> writer_index;
    std::optional<size_t> read_index;
    for (size_t i = 0; i < operations.size(); ++i) {
      if (remaining == 0) {
        report.index_dependency_status = "index_trace_budget";
        return;
      }
      --remaining;
      if (accesses[i].interval != incoming) continue;
      if (operations[i].call == producer && operations[i].result == payload &&
          operations[i].endpoint.access_kind == AccessKind::Write &&
          operations[i].endpoint.operand_position == OperandPosition::Result) {
        writer_index = i;
      }
      if (operations[i].call == source.call && operations[i].endpoint.node == source.endpoint.node &&
          operations[i].endpoint.global_order == source.endpoint.global_order &&
          operations[i].endpoint.access_kind == AccessKind::Read) {
        read_index = i;
      }
    }
    if (!writer_index || !read_index) {
      report.index_dependency_status = "unknown_writer_or_read";
      continue;
    }
    const auto& writer = operations[*writer_index].endpoint;
    for (const auto& consumer : reads) {
      if (remaining == 0) {
        report.index_dependency_status = "index_trace_budget";
        return;
      }
      --remaining;
      if (consumer.interval == incoming || consumer.endpoint.node <= source.endpoint.node ||
          consumer.endpoint.global_order <= source.endpoint.global_order) {
        continue;
      }
      struct TraceContext {
        const AccessAnalysis& analysis;
        const AccessEndpoint& endpoint;
        [[nodiscard]] ExprPtr Definition(const VarPtr& value) const { return analysis.DefinitionOf(value); }
        std::optional<std::pair<size_t, size_t>> SiteOf(const Var* var) const {
          const auto node = analysis.DefinitionNode(var);
          const auto order = analysis.DefinitionOrder(var);
          return node && order ? std::optional{std::make_pair(*node, *order)} : std::nullopt;
        }
        bool IsParameter(const Var* var) const { return analysis.IsParameter(var); }
        bool IsLoopInduction(const Var* var) const { return analysis.IsLoopInduction(var, endpoint); }
      } context{analysis, consumer.endpoint};
      reuse_access::IndexTrace trace;
      trace.budget = std::min<size_t>(remaining, 128);
      const size_t initial_budget = trace.budget;
      const auto path = trace.Visit(consumer.call->args_[1], source.result.get(), context,
                                    consumer.endpoint.node, consumer.endpoint.global_order);
      remaining -= initial_budget - trace.budget;
      if (trace.exhausted) {
        report.index_dependency_status = "index_trace_budget";
        return;
      }
      if (path == reuse_access::IndexTraceResult::Unknown) {
        report.index_dependency_status = "unknown_index_expression";
        continue;
      }
      if (path != reuse_access::IndexTraceResult::Found) continue;
      // A direct SSA use is not an execution witness across different arms,
      // unrelated loops or a carried generation. A producer outside a loop is
      // valid for its first visit only when every intervening loop is nonempty.
      bool scope = writer.node < source.endpoint.node && writer.global_order < source.endpoint.global_order &&
                   source.endpoint.branch_path == consumer.endpoint.branch_path &&
                   source.endpoint.loop_stack == consumer.endpoint.loop_stack &&
                   writer.loop_stack.size() <= source.endpoint.loop_stack.size() &&
                   std::equal(writer.loop_stack.begin(), writer.loop_stack.end(),
                              source.endpoint.loop_stack.begin()) &&
                   std::includes(source.endpoint.branch_path.begin(), source.endpoint.branch_path.end(),
                                 writer.branch_path.begin(), writer.branch_path.end());
      for (size_t i = 0; scope && i < source.endpoint.loop_stack.size(); ++i) {
        const auto found = analysis.Loops().find(source.endpoint.loop_stack[i]);
        scope = found != analysis.Loops().end() && found->second.statement &&
                found->second.statement->kind_ == ForKind::Sequential && found->second.trip_count &&
                *found->second.trip_count > 0;
      }
      if (!scope) {
        report.index_dependency_status = "unknown_scope_or_generation";
        continue;
      }
      ReuseIndexDependency dependency{*writer_index,
                                      *read_index,
                                      consumer.interval,
                                      consumer.endpoint.node,
                                      consumer.endpoint.global_order,
                                      std::nullopt,
                                      std::nullopt,
                                      "same_iteration_if_executed",
                                      "not_proved"};
      if (trace.cast_site) {
        dependency.cast_container_statement = trace.cast_site->first;
        dependency.cast_container_expression = trace.cast_site->second;
      }
      report.index_dependencies.push_back(std::move(dependency));
      report.index_dependency_status = "proved_ssa_index_path";
      return;
    }
  }
}

void ExplainRequestedPair(const AllocationPlan& plan, const AccessAnalysis& analysis,
                          const FrontierModels& models, const OrderIndex* extended_order,
                          const OrderIndex* operand_role_order, PairRecorder& recorder) {
  auto& explanation = recorder.explanation;
  RecordAccumulatorGenerations(recorder.inventory, analysis);
  RecordGmDependencies(recorder, analysis.Order());
  const PairKey requested{recorder.first, recorder.second};
  for (const auto& separation : plan.separations) {
    if (NormalizePair(separation.first, separation.second) == requested) {
      explanation.separations.insert(explanation.separations.end(), separation.reasons.begin(),
                                     separation.reasons.end());
    }
  }
  explanation.pair_gate = "eligible";
  if (!explanation.separations.empty()) {
    explanation.pair_gate = "hard_separation";
  } else if (const char* blocker = LifetimePairBlocker(plan, requested)) {
    explanation.pair_gate = blocker;
  }
  if (explanation.visited_by_enumerator) {
    explanation.enumeration_reason = "visited";
  } else if (explanation.pair_gate != "eligible" && explanation.pair_gate != "hard_separation") {
    explanation.enumeration_reason = explanation.pair_gate;
  } else if (!models.legacy[requested.first].complete || !models.legacy[requested.second].complete) {
    explanation.enumeration_reason = "incomplete_accesses";
  } else {
    explanation.enumeration_reason = "no_cross_resource_frontiers";
  }

  const auto ordered = LifetimeOrder(plan, requested);
  if (plan.intervals[ordered.first].memory_space == MemorySpace::Vec &&
      plan.intervals[ordered.second].memory_space == MemorySpace::Vec) {
    RecordIndexDependency(ordered.second, analysis, recorder);
  }
  if (explanation.pair_gate != "eligible") return;
  if (auto handoff =
          AnalyzeAccumulatorHandoff(ordered.first, ordered.second, plan, analysis, recorder.inventory,
                                    recorder.callee, recorder.caller_storage)) {
    explanation.accumulator_handoffs.push_back(DescribeAccumulatorHandoff(*handoff));
  }
  const auto describe = [&](const std::vector<AllocationFrontier>& views, const OrderIndex& order,
                            HandoffRule rule) {
    return std::vector<ReuseDirectionExplanation>{
        ExplainDirection(ordered.first, ordered.second, false, views[ordered.first], views[ordered.second],
                         recorder, order, analysis, rule),
        ExplainDirection(ordered.second, ordered.first, true, views[ordered.second], views[ordered.first],
                         recorder, order, analysis, rule)};
  };
  explanation.legacy_directions = describe(models.legacy, analysis.Order(), HandoffRule::Legacy);
  explanation.directional_proofs = {
      ExplainDirectionalProof(ordered.first, ordered.second, false, plan, analysis, recorder),
      ExplainDirectionalProof(ordered.second, ordered.first, true, plan, analysis, recorder)};
  explanation.explicit_store_directions =
      extended_order ? describe(models.explicit_store, *extended_order, HandoffRule::ExplicitStore)
                     : describe(models.legacy, analysis.Order(), HandoffRule::ExplicitStore);
  if (operand_role_order) {
    const auto& views = models.operand_roles;
    if (HasStrictForwardGap(plan, ordered.first, ordered.second)) {
      explanation.operand_role_direction =
          ExplainDirection(ordered.first, ordered.second, false, views[ordered.first], views[ordered.second],
                           recorder, *operand_role_order, analysis, HandoffRule::OperandRoles);
    } else {
      explanation.operand_role_direction =
          ReuseDirectionExplanation{ordered.first, ordered.second, false, "same_lifetime_point", {}};
    }
  }
}

std::vector<RecognizedReusePenalty> RecognizeCollected(
    const FunctionPtr& func, const backend::Backend& backend, const AllocationPlan& allocation_plan,
    const AccessAnalysis& analysis, ReuseEnumeration enumeration, PairRecorder* recorder,
    CallerGmDisjointness& caller, ReuseRecognitionWork* work = nullptr) {
  FrontierModels models;
  const auto interval_count = analysis.Summaries().size();
  models.legacy.reserve(interval_count);
  for (size_t index = 0; index < analysis.Summaries().size(); ++index) {
    models.legacy.push_back(BuildFrontier(analysis.Summaries()[index], analysis.Order(),
                                          /*require_initial_path_coverage=*/false, work));
  }
  std::optional<OrderIndex> extended_order;
  if (!analysis.ProvedStores().empty()) {
    extended_order.emplace(analysis.Order().WithAdditionalAccesses(analysis.ProvedStoreNodes()));
    models.explicit_store.reserve(interval_count);
    for (size_t index = 0; index < interval_count; ++index) {
      std::string implementation;
      auto frontier = BuildExtendedFrontier(analysis, *extended_order, allocation_plan, index, false,
                                            recorder ? &implementation : nullptr, work);
      // The exhaustive enumeration testing entry point also checks roots that
      // cannot form any pair; ordinary compilation executes one engine only.
      if (enumeration == ReuseEnumeration::ReferenceAllPairs || recorder) {
        const auto reference = BuildExtendedFrontier(analysis, *extended_order, allocation_plan, index, true);
        const bool equal = SameProjectedFrontier(frontier, reference);
        INTERNAL_CHECK(equal) << "Explicit-store projected frontier mismatch at allocation " << index << " ("
                              << (implementation.empty() ? "comparison" : implementation) << ")";
        if (recorder && (index == recorder->first || index == recorder->second)) {
          recorder->explanation.explicit_frontier_comparisons.push_back({index, implementation, equal});
        }
      }
      models.explicit_store.push_back(std::move(frontier));
    }
  }
  std::optional<OrderIndex> operand_role_order;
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

  std::vector<RecognizedReusePenalty> penalties =
      enumeration == ReuseEnumeration::ReferenceAllPairs
          ? EnumerateAllPairs(allocation_plan, models, analysis, recorder)
          : EnumerateIndexedSweep(allocation_plan, models, analysis, recorder, work);
  if (backend.GetTargetName() == "a2a3" && !func->GetAttr<bool>(kAttrBufferIrSelected, false) &&
      !analysis.HasEarlyExit() && !analysis.HasUnmodelledSync() && analysis.AllPipeFences().empty()) {
    const auto candidates = FindSplitStoreHandoffs(func);
    if (!candidates.empty()) {
      std::unordered_set<PairKey, PairKeyHash> excluded;
      for (const auto& edge : penalties) excluded.insert({edge.first_interval, edge.second_interval});
      for (const auto& sep : allocation_plan.separations) {
        excluded.insert(NormalizePair(sep.first, sep.second));
      }
      const auto& ids = analysis.IntervalsByBase();
      for (const auto& [load, store] : candidates) {
        const auto a = ids.find(load), b = ids.find(store);
        if (a == ids.end() || b == ids.end() || a->second == b->second) continue;
        const auto pair = NormalizePair(a->second, b->second);
        if (work) ++work->candidate_pairs;
        if (LifetimePairBlocker(allocation_plan, pair) || !excluded.insert(pair).second) continue;
        penalties.push_back({pair.first, pair.second, 1, {}, ReusePenaltyOrigin::PipelineSplitStore});
        if (recorder && recorder->Matches(pair.first, pair.second)) {
          recorder->explanation.visited_by_enumerator = true;
          recorder->explanation.edge_origin = ReusePenaltyOriginName(ReusePenaltyOrigin::PipelineSplitStore);
        }
      }
    }
    if (analysis.HasRepeatingLoop() && !analysis.ExceedsDirectionalControlDepth()) {
      auto* decisions = recorder ? &recorder->explanation.dynamic_store_decisions : nullptr;
      for (auto& edge : RecognizeDynamicStores(func, caller, allocation_plan, penalties, decisions, work)) {
        if (recorder && recorder->Matches(edge.first_interval, edge.second_interval)) {
          recorder->explanation.visited_by_enumerator = true;
          recorder->explanation.edge_origin = ReusePenaltyOriginName(edge.origin);
        }
        penalties.push_back(std::move(edge));
      }
    }
  }
  std::sort(penalties.begin(), penalties.end(),
            [](const RecognizedReusePenalty& lhs, const RecognizedReusePenalty& rhs) {
              return std::tie(lhs.first_interval, lhs.second_interval) <
                     std::tie(rhs.first_interval, rhs.second_interval);
            });
  if (recorder) {
    ExplainRequestedPair(allocation_plan, analysis, models, extended_order ? &*extended_order : nullptr,
                         operand_role_order ? &*operand_role_order : nullptr, *recorder);
  }
  return penalties;
}

// The full allocation plan can materialize pairwise constraints. Check the
// number of physical roots with a linear walk before asking for that plan.
class LoopPlacementPreflight : public IRVisitor {
 public:
  explicit LoopPlacementPreflight(const MemoryAllocatorPolicy& policy) : policy_(policy) {}

  const ForStmt* loop = nullptr;
  size_t loop_count = 0;
  const char* reason = nullptr;

 protected:
  void VisitVarLike_(const VarPtr& var) override {
    const auto tile = As<TileType>(var->GetType());
    if (reason || !tile || !tile->memory_space_ || *tile->memory_space_ == MemorySpace::DDR ||
        !policy_.ShouldAllocate(*tile->memory_space_)) {
      return;
    }
    if (*tile->memory_space_ != MemorySpace::Vec) {
      reason = "unsupported_allocated_pool";
    } else if (!tile->memref_) {
      reason = "missing_preallocation_memref";
    } else {
      roots_.insert(GetDefinedMemRef(tile)->base_.get());
      if (roots_.size() > kLoopPlacementRootLimit) reason = "vec_root_limit";
    }
  }

  void VisitStmt_(const ForStmtPtr& op) override {
    ++loop_count;
    loop = op.get();
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const WhileStmtPtr& op) override {
    ++loop_count;
    IRVisitor::VisitStmt_(op);
  }

 private:
  const MemoryAllocatorPolicy& policy_;
  std::unordered_set<const Var*> roots_;
};

bool IsTopLevelLoop(const StmtPtr& statement, const ForStmt* loop) {
  if (statement.get() == loop) return true;
  const auto seq = As<SeqStmts>(statement);
  return seq && std::any_of(seq->stmts_.begin(), seq->stmts_.end(),
                            [&](const StmtPtr& child) { return IsTopLevelLoop(child, loop); });
}

// Expressions inside a qualifying statement can name or calculate operands,
// but they cannot launch an operation hidden from the statement inventory.
class NestedLoopEffect : public IRVisitor {
 public:
  bool found = false;

 protected:
  void VisitExpr_(const CallPtr&) override { found = true; }
  void VisitExpr_(const SubmitPtr&) override { found = true; }
};

bool ContainsOnlyBarriers(const ControlFlowBodyPtr& body) {
  return body->yield_values_.empty() &&
         std::all_of(body->stmts_->stmts_.begin(), body->stmts_->stmts_.end(),
                     [](const auto& stmt) { return IsAllPipeBarrier(GetStatementCall(stmt.get()).first); });
}

const char* CheckLoopBody(const ForStmt& loop) {
  NestedLoopEffect nested;
  for (const auto& yielded : loop.body_->yield_values_) nested.VisitExpr(yielded);
  for (const auto& stmt : loop.body_->stmts_->stmts_) {
    if (const auto branch = As<IfStmt>(stmt)) {
      // Conditional fences may occur between straight-line accesses, but
      // require their own completion proof. Branch-local local-memory effects
      // would require separate paths for every byte, so leave those unresolved.
      if (!ContainsOnlyBarriers(branch->then_body_) ||
          (branch->HasElse() && !ContainsOnlyBarriers(branch->else_body_))) {
        return "non_straight_line_loop";
      }
      nested.VisitExpr(branch->condition_);
      continue;
    }
    const auto assign = As<AssignStmt>(stmt);
    const auto eval = As<EvalStmt>(stmt);
    if (!assign && !eval) return "non_straight_line_loop";
    const auto value = assign ? assign->value_ : eval->expr_;
    const auto call = As<Call>(value);
    if (!call) {
      nested.VisitExpr(value);
      continue;
    }
    // Limit positive claims to the operations for which we have a local
    // footprint or metadata contract. An opaque operation may touch memory
    // even when it has no explicit Vec operand in the IR.
    if (!IsOp(call, "tile.full") && !IsOp(call, "tile.store") && !IsOp(call, "tile.set_validshape") &&
        !IsOp(call, "tile.slice") && !IsOp(call, "tile.reshape") && !IsOp(call, "tile.reinterpret_view") &&
        !IsOp(call, "tile.write") && !IsManualSync(call)) {
      return "unmodelled_loop_effect";
    }
    if (IsOp(call, "tile.write") && assign &&
        (call->args_.empty() || !SameAllocation(assign->var_, AsVarLike(call->args_[0])))) {
      return "unproved_scalar_write_alias";
    }
    for (const auto& arg : call->args_) nested.VisitExpr(arg);
  }
  return nested.found ? "unmodelled_loop_effect" : nullptr;
}

bool ExceedsLoopAccessLimit(const ForStmt& loop) {
  size_t count = 0;
  const auto uses_vec = [](const VarPtr& var) {
    const auto tile = var ? As<TileType>(var->GetType()) : nullptr;
    return tile && tile->memory_space_ == MemorySpace::Vec;
  };
  for (const auto& stmt : loop.body_->stmts_->stmts_) {
    const auto [call, result] = GetStatementCall(stmt.get());
    if (!call) continue;
    bool result_is_write_argument = false;
    for (size_t arg = 0; arg < call->args_.size(); ++arg) {
      const auto var = AsVarLike(call->args_[arg]);
      if (!uses_vec(var)) continue;
      const auto effect = GetArgumentEffect(call, arg);
      count += ArgEffectReads(effect);
      count += ArgEffectWrites(effect);
      if (ArgEffectWrites(effect) && SameAllocation(result, var)) result_is_write_argument = true;
      if (count > kLoopPlacementAccessLimit) return true;
    }
    if (uses_vec(result) && !result_is_write_argument && ++count > kLoopPlacementAccessLimit) return true;
  }
  return false;
}

bool IsInvariantLoopBound(const ExprPtr& expr, const CountedLoop& loop, const AccessAnalysis& analysis,
                          size_t& budget) {
  if (!expr || budget == 0) return false;
  --budget;
  if (As<ConstInt>(expr)) return true;
  if (As<IterArg>(expr)) return false;
  if (const auto var = AsVarLike(expr)) {
    return As<ScalarType>(var->GetType()) && analysis.IsInvariantLoopScalar(var.get(), loop);
  }
  if (const auto binary = std::dynamic_pointer_cast<const BinaryExpr>(expr)) {
    return IsInvariantLoopBound(binary->left_, loop, analysis, budget) &&
           IsInvariantLoopBound(binary->right_, loop, analysis, budget);
  }
  return false;
}

LoopPlacementLoop DescribeLoop(size_t id, const CountedLoop& facts, const AccessAnalysis& analysis) {
  const ForStmt& loop = *facts.statement;
  LoopPlacementLoop result{id,
                           loop.span_.to_string(),
                           loop.loop_var_->name_hint_,
                           PythonPrint(loop.start_),
                           PythonPrint(loop.stop_),
                           PythonPrint(loop.step_),
                           facts.trip_count,
                           {},
                           {},
                           {}};
  size_t budget = kGuardExpressionLimit;
  if (!IsInvariantLoopBound(loop.start_, facts, analysis, budget) ||
      !IsInvariantLoopBound(loop.stop_, facts, analysis, budget) ||
      !IsInvariantLoopBound(loop.step_, facts, analysis, budget) ||
      transform_utils::EvalConstInt(loop.step_).value_or(1) <= 0) {
    result.carried_status = "unresolved_successor";
    return result;
  }
  if (facts.trip_count == 0) {
    result.carried_status = "zero_trip";
    return result;
  }
  result.forward_condition = "i is a reachable iteration of this worker";
  if (facts.trip_count == 1) {
    result.carried_status = "single_trip";
    return result;
  }
  // Under i < stop, unsigned subtraction gives the mathematical distance
  // even across INT64_MIN..INT64_MAX. Checking the step against that distance
  // avoids evaluating i + step until a representable successor is known.
  result.carried_condition =
      result.forward_condition + " and i < stop and step > 0 and uint64(step) < uint64(stop) - uint64(i)";
  result.carried_status =
      facts.trip_count ? "proved_same_worker_successor" : "conditional_same_worker_successor";
  return result;
}

void MarkIncomplete(LoopPlacementExplanation& report, const char* reason) {
  report.complete = false;
  if (report.reason.empty()) report.reason = reason;
}

bool ValidateLoopPlacement(const AllocationPlan& plan, const PreparedProblem& prepared,
                           const std::map<size_t, uint64_t>& offsets, LoopPlacementExplanation& report) {
  const auto& problem = prepared.strict_problem;
  if (problem.pools.size() != 1 || problem.pools.front().id != static_cast<dsa::PoolId>(MemorySpace::Vec)) {
    report.reason = "unsupported_allocated_pool";
    return false;
  }
  dsa::DsaSolution solution;
  for (const auto& [interval, base] : offsets) {
    if (interval >= plan.intervals.size()) {
      report.validation_errors.push_back("unknown interval " + std::to_string(interval));
      continue;
    }
    const auto ref = GetTypeMemRef(plan.intervals[interval].variable->GetType());
    if (!ref || !*ref) {
      report.validation_errors.push_back("interval has no allocated base " + std::to_string(interval));
      continue;
    }
    const auto id = prepared.buffer_id_by_base.find((*ref)->base_.get());
    if (id == prepared.buffer_id_by_base.end()) {
      report.validation_errors.push_back("interval has no allocated base " + std::to_string(interval));
      continue;
    }
    if (!solution.offsets.emplace(id->second, base).second) {
      report.validation_errors.push_back("multiple placements name allocated buffer " +
                                         std::to_string(id->second));
    }
  }
  // The validator owns alignment, capacity, reserve, lifetime, hard
  // separations, operation alias constraints and complete solution coverage.
  const auto errors = dsa::ValidateSolution(problem, solution);
  report.validation_errors.insert(report.validation_errors.end(), errors.begin(), errors.end());
  if (!report.validation_errors.empty()) {
    report.validation = "invalid";
    report.reason = "invalid_strict_placement";
    return false;
  }
  report.validation = "valid";
  report.peak_vec_bytes = dsa::EvaluateObjective(problem, solution).peak_by_pool.at(problem.pools.front().id);
  return true;
}

bool CollectPlacementSpans(const AllocationPlan& plan, const std::map<size_t, uint64_t>& offsets,
                           std::vector<ReuseOperandAccess>& records, LoopPlacementBudget& budget,
                           LoopPlacementExplanation& report) {
  for (auto& access : records) {
    const auto found = offsets.find(access.interval);
    if (found == offsets.end()) {
      MarkIncomplete(report, "unplaced_access_root");
      return false;
    }
    const auto base = found->second;
    const auto size = plan.intervals[access.interval].size;
    LoopByteSpans must;
    LoopByteSpans may;
    if (access.physical_footprint) {
      const auto& footprint = *access.physical_footprint;
      const char* reason = footprint.reason.c_str();
      must = TranslateRows(footprint.must, base, size, budget, &reason);
      may = TranslateRows(footprint.may, base, size, budget, &reason);
      if (!must || !may) MarkIncomplete(report, reason);
    } else if (access.effect != "metadata") {
      // An operation with an unproved contract might touch padding or an
      // aliased view. Its allocation size alone cannot provide an upper bound.
      MarkIncomplete(report, "unproved_loop_access_effect");
    }
    if (budget.exhausted) return false;
    report.accesses.push_back({std::move(access), base, std::move(must), std::move(may)});
  }
  return true;
}

void RecordLoopDataFlow(size_t store, const std::vector<size_t>& writes, const AccessRecorder& recorder,
                        const AccessAnalysis& analysis, LoopPlacementBudget& budget,
                        LoopPlacementExplanation& report) {
  const auto& old = recorder.operations[store];
  for (const auto write : writes) {
    if (!budget.Charge()) return;
    const auto& definition = recorder.operations[write];
    if (definition.endpoint.node >= old.endpoint.node ||
        report.accesses[write].operand.interval != report.accesses[store].operand.interval ||
        !IsOp(definition.call, "tile.full") || !report.accesses[write].translated_must ||
        !report.accesses[store].translated_must) {
      continue;
    }
    const DirectionalAccess fill{definition.endpoint, PipeType::V, std::nullopt};
    const DirectionalAccess read{old.endpoint, PipeType::MTE3, std::nullopt};
    if (ConsumesLocalWrite(fill, read, analysis)) report.local_data_flow.emplace_back(write, store);
  }
}

bool RecordOverwrites(size_t store, const std::vector<size_t>& writes, const AccessRecorder& recorder,
                      const AccessAnalysis& analysis, LoopPlacementBudget& budget,
                      LoopPlacementExplanation& report) {
  if (!report.loop) return false;
  const auto& loop = *report.loop;
  const auto& read = report.accesses[store];
  const auto& source = recorder.operations[store];
  auto remaining_must = read.translated_must;
  auto remaining_may = read.translated_may;
  for (bool carried : {false, true}) {
    const auto& guard = carried ? loop.carried_condition : loop.forward_condition;
    if (guard.empty()) continue;
    for (const size_t write : writes) {
      const auto& destination = recorder.operations[write];
      if (!carried && destination.endpoint.node <= source.endpoint.node) continue;
      const auto& written = report.accesses[write];
      // Unknown geometry still participates as an intervening may-write.
      // A carried witness itself needs stable geometry at both endpoints.
      if (!carried || (read.translated_must && read.translated_may && written.translated_must &&
                       written.translated_may)) {
        if (report.witnesses.size() == kLoopPlacementWitnessLimit) {
          report.reason = "witness_limit";
          return false;
        }
        if (!budget.Charge()) return false;
        auto raw_must = IntersectLoopRanges(read.translated_must, written.translated_must, budget);
        auto raw_may = IntersectLoopRanges(read.translated_may, written.translated_may, budget);
        auto first_must = IntersectLoopRanges(remaining_must, written.translated_must, budget);
        auto first_may = IntersectLoopRanges(remaining_may, written.translated_may, budget);
        if (budget.exhausted) return false;
        const std::string_view overlap = ClassifyOverlap(raw_must, raw_may);
        const std::string_view first = ClassifyOverlap(first_must, first_may);
        const bool interposed = first == "disjoint" && overlap != "disjoint";
        const DirectionalAccess old{source.endpoint, PipeType::MTE3, std::nullopt};
        const DirectionalAccess next{destination.endpoint, std::nullopt, std::nullopt};
        const auto release = overlap == "disjoint"
                                 ? ReadCompletion{"not_applicable", CompletionState::NotApplicable}
                             : read.operand.issue_pipe != "MTE3"
                                 ? ReadCompletion{"unknown_issuing_pipe", CompletionState::Unknown}
                                 : StoreReadCompletion(old, next, analysis, carried);
        const auto* completion = release.reason;
        const bool uncertain = release.state == CompletionState::Unknown;
        const char* reason = interposed ? "earlier_definite_overwrite" : "";
        if (uncertain) MarkIncomplete(report, completion);
        if (overlap == "unresolved" || first == "unresolved") {
          reason = "unknown_byte_bound";
        } else if (uncertain) {
          reason = completion;
        }
        report.witnesses.push_back({store, write, carried ? "carried" : "forward", guard,
                                    std::string(overlap), std::move(raw_must), std::move(raw_may),
                                    std::move(first_must), std::move(first_may),
                                    interposed ? "excluded" : std::string(first), completion, reason});
      }
      // A possible earlier write defeats a guarantee of being first. A
      // definite earlier write removes its own bytes from the possible first
      // set. Neither operation is evidence that the MTE3 read completed.
      remaining_must = SubtractLoopRanges(remaining_must, written.translated_may, true, budget);
      remaining_may = SubtractLoopRanges(remaining_may, written.translated_must, false, budget);
      if (budget.exhausted) return false;
    }
  }
  return true;
}

}  // namespace

const char* ReusePenaltyOriginName(ReusePenaltyOrigin origin) {
  switch (origin) {
    case ReusePenaltyOrigin::Legacy:
      return "legacy";
    case ReusePenaltyOrigin::ExplicitNdStore:
      return "explicit_nd_store";
    case ReusePenaltyOrigin::OperandRoles:
      return "operand_roles";
    case ReusePenaltyOrigin::DirectionalWhole:
      return "directional_whole";
    case ReusePenaltyOrigin::DirectionalWindows:
      return "directional_windows";
    case ReusePenaltyOrigin::PipelineSplitStore:
      return "pipeline_split_store";
    case ReusePenaltyOrigin::DynamicStore:
      return "dynamic_store";
  }
  INTERNAL_UNREACHABLE << "Unknown DSA reuse penalty origin";
  return "";
}

std::vector<RecognizedReusePenalty> RecognizeReusePenalties(const FunctionPtr& func,
                                                            const AllocationPlan& allocation_plan,
                                                            const backend::Backend& backend,
                                                            ReuseEnumeration enumeration,
                                                            const ProgramPtr& program) {
  CHECK(!program || (func && program->GetFunction(func->name_) == func))
      << "Caller evidence requires the exact function from the supplied program";
  CallerGmDisjointness caller(program);
  return RecognizeWithCaller(func, allocation_plan, backend, enumeration, caller);
}

std::vector<RecognizedReusePenalty> RecognizeWithCaller(
    const FunctionPtr& func, const AllocationPlan& allocation_plan, const backend::Backend& backend,
    ReuseEnumeration enumeration, CallerGmDisjointness& caller, ReuseRecognitionWork* work) {
  if (!func || allocation_plan.intervals.empty()) return {};
  const AccessAnalysis analysis(func, allocation_plan, backend, nullptr, work);
  return RecognizeCollected(func, backend, allocation_plan, analysis, enumeration, nullptr, caller, work);
}

ReusePairExplanation ExplainReusePenalties(const FunctionPtr& func, const AllocationPlan& allocation_plan,
                                           const backend::Backend& backend, size_t first_interval,
                                           size_t second_interval, ReuseEnumeration enumeration,
                                           const ProgramPtr& program) {
  CHECK(func && first_interval != second_interval && first_interval < allocation_plan.intervals.size() &&
        second_interval < allocation_plan.intervals.size())
      << "ExplainReusePenalties requires two distinct interval IDs in the supplied allocation plan";
  CHECK(!program || program->GetFunction(func->name_) == func)
      << "Caller evidence requires the exact function from the supplied program";
  ReusePairExplanation result;
  result.target = backend.GetTargetName();
  result.buffer_ir_selected = func->GetAttr<bool>(kAttrBufferIrSelected, false);
  const auto pair = NormalizePair(first_interval, second_interval);
  PairRecorder recorder{pair.first, pair.second, result, func, program};
  const AccessAnalysis analysis(func, allocation_plan, backend, &recorder.inventory);
  result.production_edges = RecognizeCollected(func, backend, allocation_plan, analysis, enumeration,
                                               &recorder, recorder.caller_storage);
  return result;
}

LoopPlacementExplanation ExplainLoopPlacement(const FunctionPtr& func,
                                              const std::map<size_t, uint64_t>& offsets,
                                              const backend::Backend& backend) {
  LoopPlacementExplanation report;
  if (!func || !IsInCoreType(func->func_type_)) {
    report.reason = "unsupported_function";
    return report;
  }
  if (offsets.size() > kLoopPlacementRootLimit) {
    report.reason = "vec_root_limit";
    return report;
  }
  BufferIRFunctionScope buffer_scope(func);
  const auto policy = backend.CreateMemoryAllocatorPolicy();
  INTERNAL_CHECK(policy) << "Backend::CreateMemoryAllocatorPolicy() returned null";
  LoopPlacementPreflight preflight(*policy);
  preflight.VisitFunction(func);
  if (preflight.loop_count == 0) {
    report.reason = "no_loop";
  } else if (preflight.loop_count > 1) {
    report.reason = "multiple_loops";
  } else if (preflight.reason) {
    report.reason = preflight.reason;
  } else if (!preflight.loop || preflight.loop->kind_ != ForKind::Sequential ||
             !IsTopLevelLoop(func->body_, preflight.loop)) {
    report.reason = "unknown_loop_scope";
  }
  if (!report.reason.empty()) return report;
  const auto* target = backend.GetExtension<backend::AscendTargetSpec>();
  if (func->GetAttr<bool>(kAttrBufferIrSelected, false) || !target ||
      target->toolchain.pto_target_arch != "a2a3") {
    report.reason = "unsupported_lowering";
    return report;
  }
  const char* body_reason = CheckLoopBody(*preflight.loop);
  if (ExceedsLoopAccessLimit(*preflight.loop)) {
    report.reason = "loop_access_limit";
    return report;
  }

  const auto plan = BuildDsaAllocationPlan(func);
  if (plan.intervals.size() > kLoopPlacementRootLimit) {
    report.reason = "allocation_interval_limit";
    return report;
  }
  std::vector<ReuseOperandAccess> records;
  AccessRecorder recorder(records);
  recorder.loop = preflight.loop;
  const AccessAnalysis analysis(func, plan, backend, &recorder);
  if (recorder.overflow) {
    report.reason = "loop_access_limit";
  } else if (analysis.ExceedsDirectionalControlDepth()) {
    report.reason = "control_depth_limit";
  } else if (analysis.HasEarlyExit()) {
    report.reason = "unknown_early_exit";
  }
  if (!report.reason.empty()) return report;
  const auto loop_id = recorder.loop_id;
  if (!loop_id) {
    report.reason = "unknown_loop_scope";
    return report;
  }
  if (analysis.BooleanParameters().size() > kBooleanParameterLimit) {
    report.reason = "guard_analysis_limit";
    return report;
  }
  const auto& loop = report.loop.emplace(DescribeLoop(*loop_id, analysis.Loops().at(*loop_id), analysis));

  const auto reserve = ResolveReserveBufferBases(func, *policy);
  CallerGmDisjointness caller(nullptr);
  const auto penalties =
      RecognizeCollected(func, backend, plan, analysis, ReuseEnumeration::IndexedSweep, nullptr, caller);
  const auto prepared =
      BuildProblem(func, plan, *policy, reserve.reserved_end_by_space, &backend, &penalties);
  if (!ValidateLoopPlacement(plan, prepared, offsets, report)) return report;
  if (body_reason) {
    report.reason = body_reason;
    return report;
  }
  if (loop.carried_status == "unresolved_successor") {
    report.reason = "unresolved_loop_bounds";
    return report;
  }
  report.complete = true;
  if (loop.trip_count == 0) return report;
  LoopPlacementBudget budget;
  if (!CollectPlacementSpans(plan, offsets, records, budget, report)) {
    if (budget.exhausted) report.reason = "segment_comparison_limit";
    report.complete = false;
    return report;
  }
  if (analysis.HasUnmodelledSync()) MarkIncomplete(report, "unmodelled_sync");
  if (analysis.AllPipeFences().size() > kDirectionalAccessLimit) {
    MarkIncomplete(report, "fence_analysis_limit");
    return report;
  }
  std::vector<size_t> writes;
  for (size_t index = 0; index < report.accesses.size(); ++index) {
    if (recorder.operations[index].endpoint.access_kind == AccessKind::Write &&
        report.accesses[index].operand.effect != "metadata") {
      writes.push_back(index);
    }
  }
  for (size_t index = 0; index < report.accesses.size(); ++index) {
    const auto& operation = recorder.operations[index];
    const auto& access = report.accesses[index];
    if (!IsOp(operation.call, "tile.store") || access.operand.index != 0 ||
        access.operand.position != "argument" || IsEmpty(access.translated_may)) {
      continue;
    }
    RecordLoopDataFlow(index, writes, recorder, analysis, budget, report);
    if (budget.exhausted || !RecordOverwrites(index, writes, recorder, analysis, budget, report)) {
      report.complete = false;
      if (budget.exhausted) report.reason = "segment_comparison_limit";
      break;
    }
  }
  return report;
}

}  // namespace dsa_adapter
}  // namespace ir
}  // namespace pypto
