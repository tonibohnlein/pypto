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

#ifndef PYPTO_IR_TRANSFORMS_DSA_DSA_ALLOCATION_DECISION_H_
#define PYPTO_IR_TRANSFORMS_DSA_DSA_ALLOCATION_DECISION_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/ir/function.h"
#include "pypto/ir/program.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"

namespace pypto::ir::dsa_adapter {

struct AllocationBufferOrigin {
  dsa::BufferId buffer_id;
  size_t interval_id;
  std::string name;
};

enum class PipelineRelaxationReason : uint8_t {
  PipelineStage,
  GuardedScratchHandoff,
};

struct PipelineRelaxation {
  // Weight added by relaxation, excluding any preexisting penalty.
  uint64_t weight;
  PipelineRelaxationReason reason;
};

enum class AllocationDecisionSkipReason : uint8_t {
  NotInCore,
  PtoAsDelegation,
  OtherPlanner,
};

/// A snapshot of one function's production DSA-RP decision. It owns only diagnostic data.
struct DsaAllocationDecision {
  std::optional<AllocationDecisionSkipReason> skip_reason;
  dsa::DsaProblem strict_problem;
  /// IDs in the graphs and placement refer to these pre-allocation interval IDs.
  std::vector<AllocationBufferOrigin> buffer_origins;
  /// Raw production recognition, including intervals outside the solver's allocated pools.
  std::vector<RecognizedReusePenalty> recognized_penalties;
  std::vector<std::string> interval_names;
  ReuseRecognitionWork recognition_work;
  /// Indexed in strict_problem.separations order. Ordinary interference uses the buffer lifetimes.
  std::vector<std::vector<AllocationSeparationReason>> strict_separation_reasons;
  std::vector<dsa::Separation> eligible_pipeline_pairs;
  std::vector<PipelineTurnoverWitness> pipeline_turnovers;
  std::map<std::pair<dsa::BufferId, dsa::BufferId>, PipelineRelaxation> pipeline_relaxations;
  /// A capacity proof can reject the problem before either solve is attempted.
  std::string capacity_error;
  std::optional<dsa::DsaResult> strict_result;
  std::optional<dsa::DsaProblem> relaxed_problem;
  std::optional<dsa::DsaResult> relaxed_result;
  /// Indexed in EffectiveProblem().reuse_penalties order. Populated for a validated placement.
  std::vector<uint64_t> penalty_contributions;
  size_t active_pipeline_pairs = 0;

  [[nodiscard]] const dsa::DsaProblem& EffectiveProblem() const {
    return relaxed_problem ? *relaxed_problem : strict_problem;
  }

  [[nodiscard]] const std::optional<dsa::DsaResult>& EffectiveResult() const {
    return relaxed_result ? relaxed_result : strict_result;
  }
};

/// Observe the selected production planner using the original pre-allocation program for caller facts.
[[nodiscard]] DsaAllocationDecision GetDsaAllocationDecisionForTesting(const FunctionPtr& func,
                                                                       const ProgramPtr& program = nullptr);

}  // namespace pypto::ir::dsa_adapter

#endif  // PYPTO_IR_TRANSFORMS_DSA_DSA_ALLOCATION_DECISION_H_
