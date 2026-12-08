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

#ifndef SRC_IR_TRANSFORMS_UTILS_REGIONAL_SYNC_HANDOFF_H_
#define SRC_IR_TRANSFORMS_UTILS_REGIONAL_SYNC_HANDOFF_H_

#include <array>
#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "pypto/ir/function.h"
#include "pypto/ir/stmt.h"
#include "src/ir/transforms/utils/physical_sync_allocation.h"
#include "src/ir/transforms/utils/physical_sync_replay.h"

namespace pypto::ir::sync {

struct PhysicalSyncRealization;
class SyncControlRangeProver;

struct HandoffLoop {
  const ForStmt* original;
  bool positive_trip;
  bool at_most_one;
};

struct HandoffEntry {
  std::vector<StmtPtr> commands;
  ForStmtPtr repeated_parent;
  ForStmtPtr child;
};

// Bind each child resource contract to its original parent cut and to the
// physical commands of the checked retained recipe. The recipe stays borrowed.
struct RetainedRegionResourceContracts {
  std::map<const ForStmt*, SyncRegionResourceSummary> scopes;
  std::map<const Stmt*, const ForStmt*> command_owners;

  bool Allows(const Stmt* command, const replay::Step& step) const;
};

// A command slot is relative to its original logical statement. A single
// consuming wait may generate a forward wait followed by a reverse SET/WAIT.
struct ClosedPrefixCommandSite {
  const Stmt* cut = nullptr;
  size_t slot = 0;

  bool operator==(const ClosedPrefixCommandSite& other) const {
    return cut == other.cut && slot == other.slot;
  }
  bool operator<(const ClosedPrefixCommandSite& other) const {
    if (cut == other.cut) {
      return slot < other.slot;
    }
    return std::less<const Stmt*>{}(cut, other.cut);
  }
};
using ClosedPrefixCommandOverlay = std::map<const Stmt*, std::vector<replay::Step>>;
using ClosedPrefixSitePair = std::array<ClosedPrefixCommandSite, 2>;

struct ClosedPrefixAckSelection {
  std::vector<ClosedPrefixSitePair> removed;
  std::map<ClosedPrefixCommandSite, int> reassigned;
  std::vector<SyncAllocationAttemptReceipt> receipts;
};

// Replay the same bounded consuming-event proof over original logical
// cuts and a typed overlay. An empty entry replaces an erased token cut.
ClosedPrefixAckSelection SelectClosedPrefixAcks(const FunctionPtr& function, const std::string& target,
                                                const SyncControlRangeProver& prover,
                                                const ClosedPrefixCommandOverlay& overlay,
                                                const std::vector<ClosedPrefixSitePair>& acks,
                                                const std::vector<ClosedPrefixSitePair>& forward_pairs,
                                                const SyncNativeReservations& unavailable_ids,
                                                const std::optional<std::vector<int>>& restricted_ids);

bool VerifyMaterializedEventLifetimes(const FunctionPtr& function, const std::string& target,
                                      const SyncControlRangeProver& prover);

bool VerifyClosedPrefixEventPlan(const FunctionPtr& function, const std::string& target,
                                 const SyncControlRangeProver& prover,
                                 const ClosedPrefixCommandOverlay& overlay,
                                 const std::map<ClosedPrefixCommandSite, size_t>& original_pairs);

struct ClosedPrefixEventAlternatives {
  // Only pairs owned by the parent can be rebound. Child commands and
  // native reservations contribute exclusions, including synthesized ACKs.
  std::vector<std::array<StmtPtr, 2>> forward_pairs;
  SyncNativeReservations unavailable_ids;
  std::optional<std::vector<int>> restricted_ids;
};

// Query generated parent commands at a retained child's entry against each
// reachable regional state. The caller owns terminal invocation completion.
// Loop facts map emitted loops to the original loops with proved bounds.
void ReduceRegionalSyncHandoffs(PhysicalSyncRealization& result, const std::string& target,
                                const std::vector<HandoffEntry>& handoffs,
                                const std::map<const ForStmt*, HandoffLoop>& loops, size_t guard_node_limit,
                                const RetainedRegionResourceContracts* retained = nullptr);

// Extend the qualified child banks only after the caller approves the byte
// obligations for the same generated parent entry. The physical candidate
// must independently preserve every consuming bank's lifetime.
bool ExtendRetainedRecurringHandoff(PhysicalSyncRealization& result, const std::string& target,
                                    const HandoffEntry& entry,
                                    const std::vector<SyncRetainedRecurringBank>& banks,
                                    const SyncNativeReservations& native,
                                    const RetainedRegionResourceContracts& retained, size_t control_budget,
                                    std::string& refusal);

// Recheck all allocated directional banks before deleting generated return
// acknowledgments. A forward pair can change ID while retaining its cuts and
// logical delivery.
void ReduceClosedPrefixAcks(PhysicalSyncRealization& result, const std::string& target,
                            const std::vector<std::array<StmtPtr, 2>>& acks,
                            const SyncControlRangeProver& prover,
                            const ClosedPrefixEventAlternatives& alternatives,
                            std::vector<HandoffEntry>& handoffs, std::map<const ForStmt*, HandoffLoop>& loops,
                            const RetainedRegionResourceContracts* retained = nullptr);

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_REGIONAL_SYNC_HANDOFF_H_
