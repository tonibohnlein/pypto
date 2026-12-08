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

#ifndef PYPTO_IR_TRANSFORMS_UTILS_ORDINARY_SYNC_H_
#define PYPTO_IR_TRANSFORMS_UTILS_ORDINARY_SYNC_H_

#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "pypto/ir/transforms/utils/compact_sync_analysis.h"
#include "src/ir/transforms/utils/exact_finite_vec_sync.h"
#include "src/ir/transforms/utils/exact_sync_chain.h"

namespace pypto::ir::sync {
struct RegionSequenceProof;
}

namespace pypto::ir::pass {

// A refused later stage retains the evidence produced by completed stages.
enum class OrdinarySyncStage { Analysis, LogicalExport, PhysicalBinding, Ownership, Ready };
const char* OrdinarySyncStageName(OrdinarySyncStage stage);

struct OrdinarySyncAttempt {
  std::string candidate;
  OrdinarySyncStage stage = OrdinarySyncStage::Analysis;
  std::string reason;
  std::variant<std::monostate, sync::CompactSyncResult, sync::SyncInvocationAnalysis, sync::ExactSyncChain,
               sync::ExactStructuredSyncChain, sync::ExactFiniteVecSync,
               std::shared_ptr<const sync::RegionSequenceProof>>
      mathematics;
  FunctionPtr logical;
};

struct OrdinarySyncReport {
  std::vector<OrdinarySyncAttempt> attempts;
  FunctionPtr function;
  // First missing proof when a repeated reader uses a conservative crossing.
  std::string regional_reader_limitation;
  // Diagnostic physical encoding at the accepted ownership boundary.
  std::unique_ptr<sync::PhysicalSyncRealization> schedule_receipt;
  const OrdinarySyncAttempt* FirstRefusal() const;
};

// Runs the ordinary-leaf driver with the current context and Program evidence.
// The optional palette permits resource refusals to be audited in isolation.
OrdinarySyncReport AuditOrdinarySync(const ProgramPtr& program, const std::string& function_name,
                                     bool bind_physical, const std::optional<std::vector<int>>& eligible_ids,
                                     std::optional<bool> regional_prefixes_with_workspace = std::nullopt,
                                     const sync::SyncSchedulePolicy* schedule_policy = nullptr);

}  // namespace pypto::ir::pass

#endif  // PYPTO_IR_TRANSFORMS_UTILS_ORDINARY_SYNC_H_
