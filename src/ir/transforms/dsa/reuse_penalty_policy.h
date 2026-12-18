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
#ifndef SRC_IR_TRANSFORMS_DSA_REUSE_PENALTY_POLICY_H_
#define SRC_IR_TRANSFORMS_DSA_REUSE_PENALTY_POLICY_H_

#include <set>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/dsa_allocation_decision.h"
#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "src/ir/transforms/dsa/reuse_witness.h"

namespace pypto::ir::dsa_adapter::reuse_access {

struct DrainOverlapVisit;
bool GuardedDrainPriceApplies(const std::vector<DrainOverlapVisit>& visits);

// A strict solve charges the first eligible witness once per unordered
// pair. Pair proofs run before loop store witnesses.
// Never union independent sides of window alternatives or accumulate cost
// for repeated evidence of the same handoff.
class ReusePenaltyPolicy {
 public:
  explicit ReusePenaltyPolicy(const AllocationPlan& plan, PairObservations* trace = nullptr);

  // Allows the sweep to skip expensive endpoint tests. Submit repeats the
  // gate for structural callers, which discover pairs outside that sweep.
  [[nodiscard]] bool Eligible(PairKey pair) const;
  bool Submit(PairKey pair, PairHandoff handoff);
  // The earlier matrix read and the destination of the next refill.
  // Index only accepted handoffs, independent of diagnostic collection.
  const auto& OperandRefills() const { return operand_refills_; }
  template <typename Qualifies>
  void PriceGuardedStores(Qualifies qualifies) {
    for (auto& edge : penalties_) {
      if (!edge.windows.empty() || !qualifies(edge.first_interval, edge.second_interval)) continue;
      edge.origin = ReusePenaltyOrigin::GuardedAccStore;
      ++edge.cost;
      if (trace_) {
        auto it = trace_->find({edge.first_interval, edge.second_interval});
        if (it != trace_->end()) it->second.evidence->origin = edge.origin;
      }
    }
  }
  [[nodiscard]] ReuseRecognition Finish(ReuseRecognition result, const backend::Backend& backend) &&;

 private:
  const AllocationPlan& plan_;
  PairObservations* trace_;
  std::unordered_set<PairKey, PairKeyHash> excluded_;
  std::vector<RecognizedReusePenalty> penalties_;
  std::vector<std::pair<Site, size_t>> operand_refills_;
};

// This policy applies only after a failed strict solve. Evidence uses solver
// buffer IDs here because the adapter has already filtered non-local roots.
using BufferPair = std::pair<dsa::BufferId, dsa::BufferId>;
dsa::DsaProblem PricePipelineRelaxation(const dsa::DsaProblem& strict,
                                        const std::vector<dsa::Separation>& relaxable,
                                        const std::set<BufferPair>& guarded_scratch,
                                        DsaAllocationDecision* decision);

}  // namespace pypto::ir::dsa_adapter::reuse_access
#endif  // SRC_IR_TRANSFORMS_DSA_REUSE_PENALTY_POLICY_H_
