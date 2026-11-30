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

#ifndef SRC_IR_TRANSFORMS_UTILS_PHYSICAL_SYNC_PLAN_H_
#define SRC_IR_TRANSFORMS_UTILS_PHYSICAL_SYNC_PLAN_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "pypto/ir/function.h"
#include "src/ir/transforms/utils/physical_sync_allocation.h"

namespace pypto::ir::sync {

// Resource qualification is shared by finite token plans and the assigned
// family plans consumed by the structured materializer. Eligibility comes
// from the original target and the caller-supplied palette.
struct PhysicalSyncResources {
  std::string target;
  FunctionType core;
  SyncNativeReservations reservations;

  bool Allows(SyncDirection direction, int id, const std::vector<int>& eligible) const;
};

// The finite route numbers original logical cuts in lexical order. A given
// function and target own the inventory, and reloading requires independent
// validation of the original use and consuming-event proofs before emission.
struct FlatPhysicalHandoff {
  size_t publication;
  size_t consumption;
  PipeType source;
  PipeType destination;
  int id;
};
struct FlatPhysicalSyncPlan {
  using Barrier = std::pair<size_t, PipeType>;
  PhysicalSyncResources resources;
  std::vector<FlatPhysicalHandoff> handoffs;
  std::vector<Barrier> barriers;
};

FunctionPtr FlatPhysicalSyncPlanEnvelope(const FunctionPtr& original, const FlatPhysicalSyncPlan& plan);
FunctionPtr StripFlatPhysicalSyncPlanEnvelope(const FunctionPtr& envelope);
std::vector<uint8_t> SerializeFlatPhysicalSyncPlan(const FunctionPtr& original,
                                                   const FlatPhysicalSyncPlan& plan);
FlatPhysicalSyncPlan RebindFlatPhysicalSyncPlan(const FunctionPtr& original,
                                                const std::vector<uint8_t>& data);

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_PHYSICAL_SYNC_PLAN_H_
