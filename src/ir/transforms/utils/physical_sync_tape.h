/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#ifndef SRC_IR_TRANSFORMS_UTILS_PHYSICAL_SYNC_TAPE_H_
#define SRC_IR_TRANSFORMS_UTILS_PHYSICAL_SYNC_TAPE_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

#include "src/ir/transforms/utils/physical_sync_plan.h"
#include "src/ir/transforms/utils/physical_sync_replay.h"

namespace pypto::ir::sync {

class ScopedSyncProtocol;
class SyncTokenNames;
using GuardedEligibleIds = std::map<SyncDirection, std::vector<int>>;
namespace physical {
struct SelectedSyncSchedule;
}

// Payload events are original dynamic occurrences and have no command. Every
// other entry is a literal, already-selected guarded command. The interpreter
// owns traversal and condition binding; this layer owns logical obligations
// and the consuming-event resource proof.
struct GuardedTapeEntry {
  std::optional<Occurrence> payload;
  replay::Step command{};
};

// Expanded proof is bounded and is separate from allocation or profitability.
// False is a failed proof; nullopt is an unsupported domain or work budget.
std::optional<bool> VerifyGuardedSyncTape(const ScopedSyncProtocol& protocol,
                                          const PhysicalSyncResources& resources,
                                          const std::optional<std::vector<int>>& restricted,
                                          const std::vector<GuardedTapeEntry>& tape,
                                          const GuardedEligibleIds* qualified = nullptr);

// Uses the verified original guard/domain proof without recoloring. The
// optional archive is produced only for the supported bounded subset.
std::optional<FunctionPtr> TryEmitGuardedSyncPlan(const ScopedSyncProtocol& protocol,
                                                  const physical::SelectedSyncSchedule& selected,
                                                  const PhysicalSyncResources& resources,
                                                  const GuardedEligibleIds& qualified,
                                                  PhysicalSyncRealization& work, SyncTokenNames& names,
                                                  size_t& proof_work,
                                                  std::vector<uint8_t>* archive = nullptr);
FunctionPtr RebindGuardedSyncPlan(const ScopedSyncProtocol& protocol, const std::string& target,
                                  const std::optional<std::vector<int>>& restricted,
                                  const std::vector<uint8_t>& archive);

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_PHYSICAL_SYNC_TAPE_H_
