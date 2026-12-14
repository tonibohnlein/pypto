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

#include "reuse_handoff.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "reuse_access_analysis.h"
#include "reuse_access_contracts.h"
#include "reuse_control_flow.h"
#include "reuse_directional.h"
#include "reuse_execution_order.h"
#include "reuse_frontier.h"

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

bool HasStrictForwardGap(const AllocationPlan& plan, size_t earlier, size_t later) {
  // Equality admits a same-point read/write boundary in the coarse lifetime
  // test. The allocator may keep the old root live through that write.
  // Keep this forward rule off that boundary, including descriptor-only uses.
  return plan.intervals[earlier].last_use_point < plan.intervals[later].def_point;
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

}  // namespace

std::optional<PairHandoff> FindPairHandoff(const AllocationPlan& plan, const AccessAnalysis& analysis,
                                           const FrontierModels& models, PairKey pair,
                                           ReuseRecognitionWork* work) {
  const auto [earlier, later] = LifetimeOrder(plan, pair);

  // Each additional proof uses its own augmented order. An inserted
  // resource-chain node cannot remove or reprice an established relation.
  ReusePenaltyOrigin origin;
  std::vector<dsa::PairedReuseWindow> windows;
  if (RequiresHandoff(analysis, models.legacy[earlier], models.legacy[later], false, work) ||
      RequiresHandoff(analysis, models.legacy[later], models.legacy[earlier], true, work)) {
    origin = ReusePenaltyOrigin::Legacy;
  } else if (!models.explicit_store.empty() &&
             RequiresExplicitStoreHandoff(analysis, models.explicit_store[earlier],
                                          models.explicit_store[later], work)) {
    origin = ReusePenaltyOrigin::ExplicitNdStore;
  } else if (!models.operand_roles.empty() && HasStrictForwardGap(plan, earlier, later) &&
             RequiresOperandRoleHandoff(analysis, models.operand_roles[earlier], models.operand_roles[later],
                                        work)) {
    origin = ReusePenaltyOrigin::OperandRoles;
  } else if (!models.directional.empty() && HasStrictForwardGap(plan, earlier, later)) {
    auto bounds = DirectionalPenalty(analysis, models.directional[earlier], models.directional[later],
                                     earlier, plan.intervals[earlier].size, earlier != pair.first, work);
    if (!bounds) return std::nullopt;
    windows = std::move(*bounds);
    origin = windows.empty() ? ReusePenaltyOrigin::DirectionalWhole : ReusePenaltyOrigin::DirectionalWindows;
  } else {
    return std::nullopt;
  }

  return PairHandoff{origin, std::move(windows)};
}
}  // namespace pypto::ir::dsa_adapter::reuse_access
