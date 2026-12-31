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

#ifndef PYPTO_IR_TRANSFORMS_DSA_REUSE_PENALTY_RECOGNIZER_H_
#define PYPTO_IR_TRANSFORMS_DSA_REUSE_PENALTY_RECOGNIZER_H_

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "pypto/ir/function.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"

namespace pypto {
namespace backend {
class Backend;
}
namespace ir {
namespace dsa_adapter {

/**
 * @brief A legal but potentially costly physical-overlap relation.
 *
 * The interval indices refer to AllocationPlan::intervals. Cost is an abstract,
 * non-negative optimization priority; it is not a cycle estimate.
 */
struct RecognizedReusePenalty {
  size_t first_interval;
  size_t second_interval;
  uint64_t cost;
  /// Empty denotes a proved whole-pair handoff. Otherwise each alternative
  /// keeps both ranges from one execution, in the same order as the IDs.
  std::vector<dsa::PairedReuseWindow> windows{};
};

/**
 * @brief Recognize the compiler's built-in DSA reuse-penalty policy.
 *
 * On native Ascend A2/A3 Tile IR with DSA-RP, emit one unit-weight relation
 * per lifetime-compatible pair with a witnessed cross-pipe WAR or WAW.
 * One feasible execution must leave the earlier access pending at a first
 * overwrite of bytes in the other allocation, after dependencies and waits.
 * Either lifetime order may supply the earlier access, including across visits.
 * A pair charges once if any of its translated windows intersects.
 *
 * Unsupported targets, unresolved coverage and unproved handoffs supply
 * no witness. The recognizer does not invoke or simulate ptoas.
 *
 * When requested, retain independent hazard evidence for pipeline-only hard
 * pairs separately. These pairs still receive no recognizer penalty.
 */
[[nodiscard]] std::vector<RecognizedReusePenalty> RecognizeReusePenalties(
    const FunctionPtr& func, const AllocationPlan& allocation_plan, const backend::Backend& backend,
    std::vector<RecognizedReusePenalty>* pipeline_hazards = nullptr);

}  // namespace dsa_adapter
}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_TRANSFORMS_DSA_REUSE_PENALTY_RECOGNIZER_H_
