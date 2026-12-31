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

#ifndef PYPTO_SRC_IR_TRANSFORMS_DSA_EXECUTION_DATAFLOW_H_
#define PYPTO_SRC_IR_TRANSFORMS_DSA_EXECUTION_DATAFLOW_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "access_footprint.h"
#include "execution_control.h"
#include "operation_effects.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"

namespace pypto::ir::dsa_adapter {

// The index in accesses names one static effect across all loop visits.
// Slot ordinals distinguish repeated operands, tied arguments and tuple fields.
struct IndexedAccess {
  size_t site;
  size_t slot;
  Direction direction;
  PhysicalAccess physical;
};

struct ExecutionInput {
  ExecutionControl control;
  std::vector<OperationSite> sites;
  std::vector<IndexedAccess> accesses;
  // Site i issues [first[i], first[i+1]). Empty ranges still carry ordering.
  std::vector<size_t> first;
  size_t opaque_edges = 0;
  size_t unlisted_sites = 0;
  size_t submits = 0;
  FunctionType worker = FunctionType::Opaque;
  bool a2a3 = false;
};

ExecutionInput IndexExecution(const FunctionPtr& function, const backend::Backend& backend,
                              const AllocationPlan& plan);

// Borrowed during replay only. An unknown receiver queries the union of
// the concrete pipes. A bit can represent multiple dynamic instances.
struct PendingView {
  const uint64_t* rows;
  size_t words;
  bool Contains(std::optional<PipeType> receiver, size_t access) const;
};

struct AnalysisStats {
  bool over_budget = false;
  size_t state_bytes = 0;
  size_t reachable_sites = 0;
  size_t updates = 0;
  size_t merges = 0;
  size_t direct = 0;
  size_t barriers = 0;
  size_t waits = 0;
  size_t unsupported_ordering = 0;
};

enum class Baseline { Issues, Direct, Synchronized };

using Observe = std::function<void(size_t site, const PendingView&)>;

// Diagnostic only. The observer sees final pre-issue states exactly once.
AnalysisStats AnalyzeExecution(const ExecutionInput& input, const Observe& observe,
                               Baseline baseline = Baseline::Synchronized,
                               size_t budget_bytes = 64 * 1024 * 1024);

}  // namespace pypto::ir::dsa_adapter

#endif  // PYPTO_SRC_IR_TRANSFORMS_DSA_EXECUTION_DATAFLOW_H_
