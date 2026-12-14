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
#ifndef PYPTO_IR_TRANSFORMS_DSA_REUSE_WITNESS_H_
#define PYPTO_IR_TRANSFORMS_DSA_REUSE_WITNESS_H_

#include <cstddef>
#include <functional>
#include <vector>

#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"

namespace pypto::ir::dsa_adapter::reuse_access {

// Canonical keys use increasing allocation IDs. Only LifetimeOrder converts
// a key to execution order. Witnesses may arrive in either direction.
struct PairKey {
  size_t first = 0;
  size_t second = 0;

  bool operator==(const PairKey& other) const { return first == other.first && second == other.second; }
};

struct PairKeyHash {
  size_t operator()(const PairKey& pair) const {
    const size_t first_hash = std::hash<size_t>{}(pair.first);
    const size_t second_hash = std::hash<size_t>{}(pair.second);
    return first_hash ^ (second_hash + 0x9e3779b9U + (first_hash << 6U) + (first_hash >> 2U));
  }
};

PairKey NormalizePair(size_t first, size_t second);
const char* LifetimePairBlocker(const AllocationPlan& plan, PairKey pair);
PairKey LifetimeOrder(const AllocationPlan& plan, PairKey pair);

// Unpriced evidence. Window coordinates follow the pair as submitted.
// Empty windows describe a whole-root handoff.
struct PairHandoff {
  ReusePenaltyOrigin origin;
  std::vector<dsa::PairedReuseWindow> windows;
};
}  // namespace pypto::ir::dsa_adapter::reuse_access
#endif  // PYPTO_IR_TRANSFORMS_DSA_REUSE_WITNESS_H_
