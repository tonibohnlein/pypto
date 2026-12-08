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

#ifndef SRC_IR_TRANSFORMS_UTILS_FINITE_VEC_TOKEN_BINDING_H_
#define SRC_IR_TRANSFORMS_UTILS_FINITE_VEC_TOKEN_BINDING_H_

#include <functional>
#include <optional>
#include <string>
#include <utility>

#include "src/ir/transforms/utils/physical_sync_plan.h"

namespace pypto::ir::sync {

// Recover the actual finite token instances and reuse the existing finite
// physical allocator. The returned body preserves every original payload cut.
using BindFlatVecTokens = std::function<FlatPhysicalSyncPlan(const FunctionPtr&, CompactSyncInput)>;
PhysicalSyncRealization BindFiniteVecCaptures(const FunctionPtr& owner, const std::string& target,
                                              const std::optional<std::pair<int64_t, int64_t>>& blocks,
                                              const BindFlatVecTokens& allocate,
                                              const std::optional<std::vector<int>>& eligible,
                                              bool optimize_boundaries, const SyncSchedulePolicy& policy);
}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_FINITE_VEC_TOKEN_BINDING_H_
