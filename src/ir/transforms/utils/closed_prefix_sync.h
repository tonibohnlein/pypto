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
#ifndef SRC_IR_TRANSFORMS_UTILS_CLOSED_PREFIX_SYNC_H_
#define SRC_IR_TRANSFORMS_UTILS_CLOSED_PREFIX_SYNC_H_

#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "pypto/ir/transforms/utils/compact_sync_analysis.h"
#include "src/ir/transforms/utils/physical_sync_allocation.h"

namespace pypto::ir::sync {
struct SyncResourcePlan;

struct ImportedLocalSync;
struct StagedSyncPlan;
// A2/A3 current-prefix completion for an available pipe. Scalar completion is
// native and therefore has no explicit barrier operation.
const char* RequireLocalSyncBarrier(PipeType pipe, FunctionType core);

// Syntactic routing only; this does not establish matching, resource, or native
// execution qualification. It lets public lowering avoid unrelated occurrence
// bound recovery when the actual program uses only current-cut transactions.
bool HasOnlyClosedPrefixSyntax(const FunctionPtr& function, const StagedSyncPlan& plan);
bool HasClosedSyncChild(const FunctionPtr& function);
// Compare a claimed literal bank inventory with a bound retained recipe.
void CheckRetainedRecipeBanks(const StmtPtr& recipe, const SyncEventBankMap& banks);
// For an unmarked retained recipe under the conservative-prefix policy,
// report generated event directions (including synthesized reverse ACKs)
// before lane allocation. A structured token recipe can require another route.
std::optional<std::set<SyncDirection>> PlanClosedPrefixEventDirections(
    const FunctionPtr& function, const SyncParameterBounds& parameters,
    const std::optional<std::pair<int64_t, int64_t>>& blocks);
// Establish operation/native-resource eligibility even for an empty logical
// program. This interprets no required-order edges and supplies no coverage
// claim: explicit LowerSync still consumes the caller's actual token program.
bool QualifyLocalSyncInvocation(const FunctionPtr& function, const std::string& target,
                                const GmAliasPartition* gm = nullptr);
// Interpret actual four-command logical transactions at original structured
// cuts. Absence means the token language is not this class; a qualified-looking
// program with unavailable native/resource evidence refuses before any emission.
// No memory-derived demand analysis is consulted. An owner providing terminal
// completion may reduce generated entry handoffs with bounded physical replay.
std::optional<PhysicalSyncRealization> TryLowerClosedPrefixSync(
    const FunctionPtr& function, const std::string& target,
    const std::optional<std::vector<int>>& eligible_ids,
    const SyncNativeReservations& extra_reservations = {}, const SyncParameterBounds& parameters = {},
    const std::optional<std::pair<int64_t, int64_t>>& blocks = std::nullopt,
    const ImportedLocalSync* imported = nullptr, const SyncSchedulePolicy& schedule_policy = {},
    bool complete_invocation = false, const GmAliasPartition* gm = nullptr,
    const FunctionPtr& generated_sync_source = {}, const SyncResourcePlan* loaded_rotation = nullptr,
    std::optional<int64_t> launch_count = std::nullopt);

std::optional<SyncResourcePlan> PrepareRotatingResourcePlan(
    const FunctionPtr& owner, const std::string& target, const SyncParameterBounds& parameters,
    const std::optional<std::pair<int64_t, int64_t>>& blocks, const GmAliasPartition& gm,
    std::optional<int64_t> launch_count);

// Qualified original-cut snapshot. A childless, nonrotating owner carries
// its full overlay. A regional or retained reader owner carries the transport
// placement and binds the ordinary parent/child commands around its reserved
// lanes. The caller still owes any target-qualified terminal completion.
std::vector<uint8_t> FreezeClosedPrefixSyncPlan(const FunctionPtr& original, const std::string& target,
                                                const std::optional<std::vector<int>>& eligible,
                                                const SyncParameterBounds& parameters,
                                                const std::optional<std::pair<int64_t, int64_t>>& blocks,
                                                bool complete_invocation);
PhysicalSyncRealization RebindClosedPrefixSyncPlan(const FunctionPtr& original, const std::string& target,
                                                   const std::optional<std::vector<int>>& eligible,
                                                   const SyncParameterBounds& parameters,
                                                   const std::optional<std::pair<int64_t, int64_t>>& blocks,
                                                   bool complete_invocation,
                                                   const std::vector<uint8_t>& bytes);
}  // namespace pypto::ir::sync
#endif  // SRC_IR_TRANSFORMS_UTILS_CLOSED_PREFIX_SYNC_H_
