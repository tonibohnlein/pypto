/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#ifndef SRC_IR_TRANSFORMS_UTILS_REGIONAL_READER_SYNC_H_
#define SRC_IR_TRANSFORMS_UTILS_REGIONAL_READER_SYNC_H_

#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "pypto/ir/function.h"
#include "pypto/ir/memory_space.h"
#include "src/ir/transforms/utils/physical_sync_allocation.h"

namespace pypto::ir::sync {

struct ConservativeSyncSite;
struct ConservativeStorageDomain;

// This transfer is independent of the token and directional palette. The
// inactive child is identity: the parent keeps its incoming reader or proves
// absence if the incoming arm is inactive, too. Unsupported queries stay unknown.
struct RegionalReaderBoundary {
  enum class Status { Unknown, Absent, Identity, LastReader };
  Status status = Status::Unknown;
  ForStmtPtr parent, loop;
  IfStmtPtr child;
  IfStmtPtr incoming;
  StmtPtr overwrite;
  MemorySpace space = MemorySpace::Vec;
  size_t domain = 0;
  PipeType source = PipeType::V;
  PipeType destination = PipeType::MTE2;
  // Existing same-pipe demands previously provided through the wider prefix.
  std::vector<StmtPtr> restore_local_services;
};

RegionalReaderBoundary QueryRegionalReaderBoundary(const FunctionPtr& owner,
                                                   const std::vector<ConservativeSyncSite>& sites,
                                                   const std::vector<ConservativeStorageDomain>& domains);
FunctionPtr ExportRegionalReaderBoundary(const FunctionPtr& logical, const RegionalReaderBoundary& boundary);

// Physical lowering parses the actual token SSA and rederives activation.
// The new flags reserve exclusive directional IDs alongside native and child
// claims. The same original cuts survive ordinary closed-prefix emission.
struct RegionalReaderProtocol {
  FunctionPtr stripped;
  PipeType source, destination;
  StmtPtr last_reader_cut, incoming_reader_cut, overwrite;
  ExprPtr last_visit, child_present, incoming_present;
  bool reuse_proved;
  int forward = -1, ack = -1;
};

bool HasRegionalReaderProtocol(const FunctionPtr& function);
std::optional<RegionalReaderProtocol> ParseRegionalReaderProtocol(const FunctionPtr& function);
void ReserveRegionalReaderProtocol(RegionalReaderProtocol& protocol, const std::string& target,
                                   const std::optional<std::vector<int>>& eligible,
                                   SyncNativeReservations& unavailable, SyncNativeReservations& reservations,
                                   PhysicalSyncRealization& result);
using RegionalReaderFlag = std::function<CallPtr(bool, SyncDirection, int, const Span&)>;
FunctionPtr EmitRegionalReaderProtocol(const FunctionPtr& physical, const RegionalReaderProtocol& protocol,
                                       const RegionalReaderFlag& flag, PhysicalSyncRealization& result);

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_REGIONAL_READER_SYNC_H_
