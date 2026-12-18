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
#ifndef SRC_IR_TRANSFORMS_DSA_REUSE_FRONTIER_H_
#define SRC_IR_TRANSFORMS_DSA_REUSE_FRONTIER_H_

#include <cstddef>
#include <map>
#include <optional>
#include <vector>

#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "src/ir/transforms/dsa/reuse_access_analysis.h"
#include "src/ir/transforms/dsa/reuse_access_contracts.h"
#include "src/ir/transforms/dsa/reuse_control_flow.h"
#include "src/ir/transforms/dsa/reuse_directional.h"
#include "src/ir/transforms/dsa/reuse_execution_order.h"

namespace pypto::ir::dsa_adapter::reuse_access {

struct AllocationFrontier {
  /// Every access of this allocation is classified, backend supported, and
  /// covers the full allocation.
  bool complete = false;
  /// A minimal access is not a write, so axiom A3's initialization guarantee
  /// is unproven and the allocation must not be reused as a penalty target.
  bool conservative_initial_anchor = false;
  // Inclusive completion region bounds from recorded whole or directional
  // endpoints. Region zero precedes the first unconditional fence.
  bool has_region = false;
  size_t first_region = 0;
  size_t last_region = 0;
  WholeRootCapabilities capabilities;
  bool exact_initial_writes = true;
  // Partial footprints qualify one direction independently of whole-root completeness.
  DirectionalRoles directional;
  std::vector<AccessEndpoint> terminal;
  // Conditional successors that retire a terminal on only some paths.
  std::map<size_t, CoveredBranchPaths> retired_on;
  std::vector<AccessEndpoint> initial_write;
  /// Resources appearing in `terminal` / `initial_write`, for the sweep index.
  std::vector<size_t> terminal_resources;
  std::vector<size_t> initial_resources;
};

// One summary per allocation. Only roots that depend on additional proofs
// use the augmented order, keeping unrelated base frontiers stable.
struct AccessFrontiers {
  std::vector<AllocationFrontier> roots;
  std::optional<OrderIndex> augmented_order;
};

AccessFrontiers BuildFrontiers(const AllocationPlan& allocation_plan, const AccessAnalysis& analysis,
                               ReuseRecognitionWork* work);
}  // namespace pypto::ir::dsa_adapter::reuse_access
#endif  // SRC_IR_TRANSFORMS_DSA_REUSE_FRONTIER_H_
