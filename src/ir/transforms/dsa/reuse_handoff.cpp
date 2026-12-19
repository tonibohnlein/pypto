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

#include "src/ir/transforms/dsa/reuse_handoff.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <utility>

#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "src/ir/transforms/dsa/reuse_access_analysis.h"
#include "src/ir/transforms/dsa/reuse_access_contracts.h"
#include "src/ir/transforms/dsa/reuse_control_flow.h"
#include "src/ir/transforms/dsa/reuse_directional.h"
#include "src/ir/transforms/dsa/reuse_execution_order.h"
#include "src/ir/transforms/dsa/reuse_execution_paths.h"
#include "src/ir/transforms/dsa/reuse_frontier.h"
#include "src/ir/transforms/dsa/reuse_witness.h"

namespace pypto::ir::dsa_adapter::reuse_access {

// Explain both the endpoint rejections and the production decision with the
// same predicates. These queries do not examine placement or assign costs.
const char* FrontierBlocker(const AllocationFrontier& prior, const AllocationFrontier& next) {
  if (!prior.complete) return "incomplete_old_accesses";
  if (!next.complete) return "incomplete_new_accesses";
  if (next.conservative_initial_anchor) return "unproved_initial_write";
  return nullptr;
}

const char* HandoffBlocker(const AccessAnalysis& analysis, const AllocationFrontier& prior,
                           const AccessEndpoint& terminal, const AccessEndpoint& initial, bool loop_carried,
                           std::optional<size_t>* crossed_loop) {
  const auto relation = loop_carried ? IterationRelation::LaterVisit : IterationRelation::Forward;
  if (const char* reason = ClassifyHandoff(analysis, terminal, initial, relation).blocker) return reason;
  const auto retired = prior.retired_on.find(terminal.node);
  auto retired_on_incoming_path = [&](std::optional<size_t> crossed_depth) {
    return retired != prior.retired_on.end() && retired->second.Covers(initial.branch_path, crossed_depth);
  };
  if (!loop_carried) {
    if (terminal.global_order > initial.global_order) return "lexically_reversed";
    if (!ControlPathsCompatible(terminal.branch_path, initial.branch_path, std::nullopt)) {
      return "mutually_exclusive";
    }
    if (retired_on_incoming_path(std::nullopt)) return "superseded_on_path";
    return LoadIndexRequiresResult(terminal, initial, analysis) ? "load_index_requires_result" : nullptr;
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
    if (analysis.Loops().at(id).trip_count == 1 || analysis.Loops().at(id).at_most_once) {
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

const char* ExplicitStoreRuleBlocker(const AccessAnalysis& analysis, const AccessEndpoint& terminal,
                                     const AccessEndpoint& initial, bool loop_carried) {
  if (!terminal.proved_explicit_store || !initial.proved_whole_load) return "requires_exact_store_and_load";
  if (loop_carried) return "unproved_next_iteration";
  if (terminal.branch_path != initial.branch_path || terminal.loop_stack != initial.loop_stack) {
    return "different_control_context";
  }
  return analysis.SharedGmBlocker(terminal, initial);
}

const char* OperandRoleRuleBlocker(const AllocationFrontier& prior, const AllocationFrontier& next,
                                   const AccessEndpoint& terminal, const AccessEndpoint& initial) {
  if (!prior.capabilities.exact_vector_dma && !next.capabilities.exact_vector_dma) {
    return "requires_operand_role_proof";
  }
  if (terminal.proved_explicit_store) return "requires_exact_store_and_load";
  if (!terminal.exact_operand_role_access || !next.exact_initial_writes) return "inexact_operand_role";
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

bool HasStrictForwardGap(const AllocationPlan& plan, size_t earlier, size_t later) {
  // Equality admits a same-point read/write boundary in the coarse lifetime
  // test. The allocator may keep the old root live through that write.
  // Keep this forward rule off that boundary, including descriptor-only uses.
  return plan.intervals[earlier].last_use_point < plan.intervals[later].def_point;
}

bool CanIssueMatrixRefill(const AccessAnalysis& analysis, const AccessEndpoint& terminal,
                          const AccessEndpoint& initial) {
  return terminal.whole_matrix_operand && initial.whole_matrix_operand &&
         terminal.route.resource == AccessResource::MatrixCompute &&
         initial.route.resource == AccessResource::L1ToL0 && terminal.access_kind == AccessKind::Read &&
         initial.access_kind == AccessKind::Write &&
         HasVisitEvidence(
             FindVisit(analysis, terminal.GetSite(), initial.GetSite(), IterationRelation::Forward));
}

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

namespace {
std::optional<PairHandoff> WholeHandoff(const AccessAnalysis& analysis, size_t terminal_interval,
                                        const AllocationFrontier& prior, const AllocationFrontier& next,
                                        bool loop_carried, bool strict_gap, ReuseRecognitionWork* work) {
  if (FrontierBlocker(prior, next)) return std::nullopt;
  const bool exact_only = !prior.capabilities.general_handoff || !next.capabilities.general_handoff;
  if (exact_only && loop_carried) return std::nullopt;
  for (const auto& terminal : prior.terminal) {
    for (const auto& initial : next.initial_write) {
      if (work) ++work->endpoint_tests;
      std::optional<size_t> crossed;
      if (HandoffBlocker(analysis, prior, terminal, initial, loop_carried, &crossed)) continue;
      auto origin = ReusePenaltyOrigin::Legacy;
      // A matrix read of a Left or Right allocation can still be in
      // flight when MTE1 refills those bytes. The frontier supplies the
      // actual last reader and first writer independently of intervening
      // statements, their source buffers, sizes or the eventual consumer.
      if (exact_only) {
        if (strict_gap && CanIssueMatrixRefill(analysis, terminal, initial)) {
          origin = ReusePenaltyOrigin::MatrixOperandRefill;
        } else if (!ExplicitStoreRuleBlocker(analysis, terminal, initial, loop_carried)) {
          origin = ReusePenaltyOrigin::ExplicitNdStore;
        } else if (strict_gap && !OperandRoleRuleBlocker(prior, next, terminal, initial)) {
          origin = ReusePenaltyOrigin::OperandRoles;
        } else {
          continue;
        }
      }
      const auto relation = loop_carried ? IterationRelation::LaterVisit : IterationRelation::Forward;
      return PairHandoff{
          origin,
          {{terminal.GetSite(), initial.GetSite(), terminal_interval, relation, crossed, std::nullopt}}};
    }
  }
  return std::nullopt;
}
}  // namespace

std::optional<PairHandoff> FindPairHandoff(const AllocationPlan& plan, const AccessAnalysis& analysis,
                                           const AccessFrontiers& models, PairKey pair,
                                           ReuseRecognitionWork* work) {
  const auto [earlier, later] = LifetimeOrder(plan, pair);
  const auto& prior = models.roots[earlier];
  const auto& next = models.roots[later];
  const bool strict_gap = HasStrictForwardGap(plan, earlier, later);
  if (auto forward = WholeHandoff(analysis, earlier, prior, next, false, strict_gap, work)) {
    return forward;
  }
  if (auto reverse = WholeHandoff(analysis, later, next, prior, true, false, work)) return reverse;

  if (!strict_gap) return std::nullopt;
  return DirectionalPenalty(plan, analysis, prior.directional, next.directional, earlier, later, work);
}
}  // namespace pypto::ir::dsa_adapter::reuse_access
