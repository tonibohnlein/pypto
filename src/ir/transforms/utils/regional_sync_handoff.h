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
#include <map>
#include <string>
#include <vector>

#include "pypto/ir/function.h"
#include "pypto/ir/stmt.h"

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
  const ForStmt* repeated_parent;
};

// Query generated parent commands at a retained child's entry against each
// reachable regional state. The caller owns terminal invocation completion.
// Loop facts map emitted loops to the original loops with proved bounds.
void ReduceRegionalSyncHandoffs(PhysicalSyncRealization& result, const std::string& target,
                                const std::vector<HandoffEntry>& handoffs,
                                const std::map<const ForStmt*, HandoffLoop>& loops, size_t guard_node_limit);

// Recheck all allocated directional banks before deleting generated return
// acknowledgments. The forward logical record and wait are never candidates.
void ReduceClosedPrefixAcks(PhysicalSyncRealization& result, const std::string& target,
                            const std::vector<std::array<StmtPtr, 2>>& acks,
                            const SyncControlRangeProver& prover,
                            std::vector<HandoffEntry>& handoffs,
                            std::map<const ForStmt*, HandoffLoop>& loops);

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_REGIONAL_SYNC_HANDOFF_H_
