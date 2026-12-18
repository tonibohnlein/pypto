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
#include "src/ir/transforms/dsa/reuse_penalty_policy.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/dsa_allocation_decision.h"
#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "src/ir/transforms/dsa/reuse_execution_paths.h"
#include "src/ir/transforms/dsa/reuse_witness.h"

namespace pypto::ir::dsa_adapter::reuse_access {
namespace {
constexpr uint64_t kHandoffWeight = 1;
constexpr uint64_t kStageWeight = 1;
}  // namespace

ReusePenaltyPolicy::ReusePenaltyPolicy(const AllocationPlan& plan, PairObservations* trace)
    : plan_(plan), trace_(trace) {
  for (const auto& separation : plan.separations) {
    excluded_.insert(NormalizePair(separation.first, separation.second));
  }
}

bool GuardedDrainPriceApplies(const std::vector<DrainOverlapVisit>& visits) {
  // The calibrated surcharge has three execution-mask requirements.
  // A joint physical exposure alone does not establish this price.
  return std::any_of(visits.begin(), visits.end(), [](const auto& visit) {
    return visit.joint_unfenced && (visit.both_consumers_must & ~visit.drain_may) &&
           (visit.drain_must & ~visit.either_consumer_may);
  });
}

bool ReusePenaltyPolicy::Eligible(PairKey pair) const {
  return pair.first != pair.second && !excluded_.count(NormalizePair(pair.first, pair.second)) &&
         !LifetimePairBlocker(plan_, pair);
}

bool ReusePenaltyPolicy::Submit(PairKey pair, PairHandoff handoff) {
  // Only inferred MAT stream pairs lack a dynamic witness. An empty
  // activation list for these pairs prices overlap of the two whole roots.
  if (!Eligible(pair) ||
      handoff.alternatives.empty() != (handoff.origin == ReusePenaltyOrigin::MatStreamOverlap))
    return false;
  pair = NormalizePair(pair.first, pair.second);
  // Distinct events can activate at identical offsets. Keep the events
  // for explanation and charge the union of their paired alternatives once.
  std::set<std::array<uint64_t, 4>> keys;
  for (const auto& event : handoff.alternatives) {
    if (!event.window) {
      keys.clear();
      break;
    }
    auto [first, second] = *event.window;
    if (event.terminal_interval != pair.first) std::swap(first, second);
    keys.insert({first.begin, first.end, second.begin, second.end});
  }
  std::vector<dsa::PairedReuseWindow> windows;
  windows.reserve(keys.size());
  for (const auto& key : keys) windows.push_back({{key[0], key[1]}, {key[2], key[3]}});
  if (handoff.origin == ReusePenaltyOrigin::MatrixOperandRefill) {
    for (const auto& event : handoff.alternatives)
      operand_refills_.emplace_back(event.terminal,
                                    pair.first == event.terminal_interval ? pair.second : pair.first);
  }
  excluded_.insert(pair);
  penalties_.push_back({pair.first, pair.second, kHandoffWeight, std::move(windows), handoff.origin});
  if (trace_) {
    const auto it = trace_->find(pair);
    if (it != trace_->end()) it->second.evidence = std::move(handoff);
  }
  return true;
}

ReuseRecognition ReusePenaltyPolicy::Finish(ReuseRecognition result, const backend::Backend& backend) && {
  // A2/A3 calibration for qualified transfer pairs. This is a soft preference,
  // independent of capacity checks and without assumptions about physical banks.
  if (!result.concurrent_transfers.empty()) {
    result.transfer_boundary = backend.GetMemSize(MemorySpace::Mat) / 2;
  }
  std::sort(penalties_.begin(), penalties_.end(), [](const auto& lhs, const auto& rhs) {
    return std::tie(lhs.first_interval, lhs.second_interval) <
           std::tie(rhs.first_interval, rhs.second_interval);
  });
  result.penalties = std::move(penalties_);
  return result;
}

dsa::DsaProblem PricePipelineRelaxation(const dsa::DsaProblem& strict,
                                        const std::vector<dsa::Separation>& relaxable,
                                        const std::set<BufferPair>& guarded_scratch,
                                        DsaAllocationDecision* decision) {
  auto relaxed = dsa::RelaxSeparationsToPenalties(strict, relaxable, kStageWeight);
  // Only demoted pairs can receive a conditional contribution. In
  // particular, preserve ordinary penalties and their paired byte windows.
  std::set<BufferPair> boosted;
  for (const auto& relation : relaxable) {
    const BufferPair pair = std::minmax(relation.first, relation.second);
    const bool guarded = guarded_scratch.count(pair) != 0;
    if (guarded) boosted.insert(pair);
    if (decision) {
      decision->pipeline_relaxations.emplace(
          pair, guarded ? PipelineRelaxation{kStageWeight + kHandoffWeight,
                                             PipelineRelaxationReason::GuardedScratchHandoff}
                        : PipelineRelaxation{kStageWeight, PipelineRelaxationReason::PipelineStage});
    }
  }
  if (!boosted.empty()) {
    for (auto& edge : relaxed.reuse_penalties) {
      if (edge.windows.empty() && boosted.count(std::minmax(edge.first, edge.second))) {
        edge.weight += kHandoffWeight;
      }
    }
  }
  return relaxed;
}
}  // namespace pypto::ir::dsa_adapter::reuse_access
