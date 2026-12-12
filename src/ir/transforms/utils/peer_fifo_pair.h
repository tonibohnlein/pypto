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

#ifndef SRC_IR_TRANSFORMS_UTILS_PEER_FIFO_PAIR_H_
#define SRC_IR_TRANSFORMS_UTILS_PEER_FIFO_PAIR_H_

#include <map>
#include <set>
#include <string>
#include <vector>

#include "pypto/ir/program.h"
#include "pypto/ir/transforms/utils/compact_sync_analysis.h"
#include "src/ir/transforms/utils/peer_local_plan.h"

namespace pypto::ir::sync {

class InvocationGmEvidence;

// The backend has one switch for local insertion per emitted translation unit.
struct PeerLocalDecision {
  FunctionPtr function;  // Original on delegation, physically synchronized on publication.
  std::string fallback_reason;
  std::string verified_local_planner{};  // Survives rollback to the original body on unit delegation.
};

std::vector<PeerLocalDecision> PlanPeerLocalUnits(const ProgramPtr& program,
                                                  const SyncInvocationEvidence& invocation,
                                                  InvocationGmEvidence& gm,
                                                  const ExactPeerRegionPlanner& plan_exact,
                                                  bool allow_conservative);

// Explicit diagnostic for the authored protocol. RealizeSync does not call it.
std::map<std::string, std::string> InspectPeerFifoProtocols(const ProgramPtr& program);

// Test an already placed pair under explicit hypothetical launch evidence.
// The runtime must establish both empty initial counts and exclusive use
// throughout this invocation before production can credit the same exchange.
std::map<std::string, FunctionPtr> TestAuthoredRoundTripPlan(const ProgramPtr& program,
                                                             const std::set<int>& empty_exclusive_banks);

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_PEER_FIFO_PAIR_H_
