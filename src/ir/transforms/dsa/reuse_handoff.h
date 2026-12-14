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
#ifndef PYPTO_IR_TRANSFORMS_DSA_REUSE_HANDOFF_H_
#define PYPTO_IR_TRANSFORMS_DSA_REUSE_HANDOFF_H_

#include <cstddef>
#include <functional>
#include <optional>
#include <vector>

#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "reuse_access_analysis.h"
#include "reuse_access_contracts.h"
#include "reuse_frontier.h"

namespace pypto::ir::dsa_adapter::reuse_access {

// Canonical keys use increasing allocation IDs. Only LifetimeOrder converts
// a key to execution order. Paired windows always follow the canonical IDs.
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
bool HasStrictForwardGap(const AllocationPlan& plan, size_t earlier, size_t later);
const char* FrontierBlocker(const AllocationFrontier& prior, const AllocationFrontier& next);
const char* HandoffBlocker(const AccessAnalysis& analysis, const AllocationFrontier& prior,
                           const AccessEndpoint& terminal, const AccessEndpoint& initial, bool loop_carried,
                           std::optional<size_t>* crossed_loop = nullptr);
const char* ExplicitStoreRuleBlocker(const AccessAnalysis& analysis, const AccessEndpoint& terminal,
                                     const AccessEndpoint& initial, bool loop_carried);
const char* OperandRoleRuleBlocker(const AllocationFrontier& prior, const AllocationFrontier& next,
                                   const AccessEndpoint& terminal, const AccessEndpoint& initial);

// Evidence for one lifetime-compatible, non-separated candidate. Preserve
// rule precedence and leave pricing to the consumer.
struct PairHandoff {
  ReusePenaltyOrigin origin;
  std::vector<dsa::PairedReuseWindow> windows;
};
std::optional<PairHandoff> FindPairHandoff(const AllocationPlan& plan, const AccessAnalysis& analysis,
                                           const AccessFrontiers& models, PairKey pair,
                                           ReuseRecognitionWork* work);
}  // namespace pypto::ir::dsa_adapter::reuse_access
#endif  // PYPTO_IR_TRANSFORMS_DSA_REUSE_HANDOFF_H_
