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

#ifndef SRC_IR_TRANSFORMS_UTILS_PEER_LOCAL_PLAN_H_
#define SRC_IR_TRANSFORMS_UTILS_PEER_LOCAL_PLAN_H_

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

#include "pypto/ir/function.h"
#include "src/ir/transforms/utils/physical_sync_allocation.h"
#include "src/ir/transforms/utils/sync_gm_invocation.h"

namespace pypto::ir::sync {

struct PeerLocalEffects;

struct ExactPeerRegionPlan {
  FunctionPtr function;
  std::string refusal;
};

using ExactPeerRegionPlanner = std::function<ExactPeerRegionPlan(
    const FunctionPtr& local_region, const AuthoredGroupLaunch&, const GmAliasPartition&,
    const SyncNativeReservations&)>;

// An authored cut still sees the same ordered definitions and SSA operands.
bool RetainsAuthoredPeerPrefix(const std::vector<StmtPtr>& prefix, const std::vector<StmtPtr>& body,
                               size_t entry);

// Compose the original external cuts with a fully verified ordinary local
// plan. An unqualified envelope or a changed boundary cut returns no plan.
ExactPeerRegionPlan TryRealizeExactPeerRegion(const PeerLocalEffects& effects, const VarPtr& workspace,
                                             const AuthoredGroupLaunch& launch, const GmAliasPartition& gm,
                                             const ExactPeerRegionPlanner& plan_local);

// Build and verify a complete endpoint candidate without publishing ownership.
// The driver publishes local candidates at the granularity of its PTOAS invocation.
FunctionPtr RealizePeerLocalPlan(const PeerLocalEffects& effects);

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_PEER_LOCAL_PLAN_H_
