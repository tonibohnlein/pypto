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
#ifndef PYPTO_IR_TRANSFORMS_DSA_REUSE_DIRECTIONAL_H_
#define PYPTO_IR_TRANSFORMS_DSA_REUSE_DIRECTIONAL_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "reuse_access_analysis.h"
#include "reuse_access_contracts.h"
#include "reuse_access_facts.h"
#include "reuse_execution_paths.h"
#include "reuse_witness.h"

namespace pypto::ir::dsa_adapter::reuse_access {

// Directional frontiers borrow stable endpoints from AccessAnalysis.
// An empty set supplies no proof for that side of a handoff.
enum class VisitDomain { Unsupported, Single, Adjacent };
VisitDomain DirectionalDomain(const AccessAnalysis& analysis, size_t interval);

struct DirectionalRoles {
  VisitDomain domain = VisitDomain::Unsupported;
  std::vector<const DirectionalAccess*> stores;
  std::vector<const DirectionalAccess*> initial_writes;
};

enum class CompletionState { Complete, PotentiallyOutstanding, Unknown, NotApplicable };

struct ReadCompletion {
  const char* reason;
  CompletionState state;
};

const char* DescribeStoreReload(const RecordedOperation& old, const RecordedOperation& next);
const char* DirectionalValueDependency(const AccessEndpoint& old, const AccessEndpoint& next,
                                       const AccessAnalysis& analysis, const CountedLoop* carried);
const char* CoversCompletion(const DirectionalAccess& old, const DirectionalAccess& next,
                             const AccessAnalysis& analysis, const ExecutionChoice& before,
                             const ExecutionChoice& after, bool carried);
bool ConsumesLocalWrite(const DirectionalAccess& old, const DirectionalAccess& next,
                        const AccessAnalysis& analysis);
std::vector<ByteSpan> QualifiedBytes(const DirectionalAccess& anchor,
                                     const std::vector<DirectionalAccess>& accesses,
                                     const ExecutionChoice& choice, const AccessAnalysis& analysis,
                                     bool initial, const char** reason);
std::vector<ByteSpan> UniversallyFirstBytes(const DirectionalAccess& next,
                                            const std::vector<DirectionalAccess>& accesses,
                                            const AccessAnalysis& analysis, const char** reason);
bool IsExternalRoot(const AllocationPlan& plan, size_t interval, const AccessAnalysis& analysis);
DirectionalRoles BuildDirectionalRoles(const AllocationPlan& plan, size_t interval,
                                       const AccessAnalysis& analysis, VisitDomain domain);
bool HasUnresolvedFence(const DirectionalAccess& old, const DirectionalAccess& next,
                        const HandoffScenario& scenario, bool carried, const AccessAnalysis& analysis);
bool HasInterveningLoopAccess(ByteSpan bytes, const std::vector<DirectionalAccess>& accesses,
                              const AccessEndpoint& boundary, const ExecutionChoice& choice,
                              const AccessAnalysis& analysis, bool prefix);
ReadCompletion StoreReadCompletion(const DirectionalAccess& old, const DirectionalAccess& next,
                                   const AccessAnalysis& analysis, bool carried);

// When the pair revisits a loop body, either lifetime direction can hand off.
std::optional<PairHandoff> DirectionalPenalty(const AllocationPlan& plan, const AccessAnalysis& analysis,
                                              const DirectionalRoles& earlier, const DirectionalRoles& later,
                                              size_t earlier_interval, size_t later_interval,
                                              ReuseRecognitionWork* work);

}  // namespace pypto::ir::dsa_adapter::reuse_access
#endif  // PYPTO_IR_TRANSFORMS_DSA_REUSE_DIRECTIONAL_H_
