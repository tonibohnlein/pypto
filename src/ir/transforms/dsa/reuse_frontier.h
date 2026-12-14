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
#ifndef PYPTO_IR_TRANSFORMS_DSA_REUSE_FRONTIER_H_
#define PYPTO_IR_TRANSFORMS_DSA_REUSE_FRONTIER_H_

#include <cstddef>
#include <map>
#include <optional>
#include <vector>

#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "reuse_access_analysis.h"
#include "reuse_access_contracts.h"
#include "reuse_control_flow.h"
#include "reuse_directional.h"
#include "reuse_execution_order.h"

namespace pypto::ir::dsa_adapter::reuse_access {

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

// Retain separate order projections until a combined model is validated.
// Augmenting a chain can change reachability even between unrelated roots.
// Keep each optional order alive for explanations of its own frontiers.
struct FrontierModels {
  std::vector<AllocationFrontier> legacy;
  std::vector<AllocationFrontier> explicit_store;
  std::vector<AllocationFrontier> operand_roles;
  std::vector<DirectionalRoles> directional;

  std::optional<OrderIndex> extended_order;
  std::optional<OrderIndex> operand_role_order;
};

struct FrontierTrace {
  size_t first;
  size_t second;
  std::vector<ReuseFrontierComparison>& comparisons;
};
FrontierModels BuildFrontiers(const AllocationPlan& allocation_plan, const AccessAnalysis& analysis,
                              ReuseEnumeration enumeration, FrontierTrace* trace, ReuseRecognitionWork* work);
}  // namespace pypto::ir::dsa_adapter::reuse_access
#endif  // PYPTO_IR_TRANSFORMS_DSA_REUSE_FRONTIER_H_
