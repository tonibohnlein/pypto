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

#ifndef PYPTO_SRC_IR_TRANSFORMS_UTILS_LAYOUT_FIXED_INPUT_H_
#define PYPTO_SRC_IR_TRANSFORMS_UTILS_LAYOUT_FIXED_INPUT_H_

#include <memory>
#include <optional>
#include <unordered_set>
#include <vector>

#include "pypto/backend/common/layout_implementation.h"
#include "src/ir/transforms/utils/layout/analysis.h"

namespace pypto::ir::layout_analysis {

class ExternalStorageIndex;
class LayoutOperationEvidence;

[[nodiscard]] bool AcceptsInputSource(const backend::layout::InputPort& port,
                                      const backend::layout::Representation& source);

struct FixedInputBinding {
  UseId use;
  backend::layout::InputPort port;
  std::shared_ptr<const backend::layout::Recipe> ordinary_repair;
  bool reads_borrowed_storage = false;
  std::optional<backend::layout::ResultStorage> repair_source_storage = std::nullopt;
};

[[nodiscard]] std::vector<std::optional<FixedInputBinding>> CollectFixedInputs(
    const LayoutAnalysis& graph, const backend::LayoutImplementation& target,
    const LayoutOperationEvidence& evidence, ExternalStorageIndex* external = nullptr);

/// Only replace the analyzed Tile read, after matching the current SSA operand.
[[nodiscard]] CallPtr BindFixedStoreInput(const LayoutAnalysis& original, UseId reader,
                                          const CallPtr& visited, const ExprPtr& visited_operand,
                                          const ExprPtr& replacement);

struct ReboundFixedInput {
  UseId original;
  StmtPtr statement;
  ExprPtr operand;
};

/// Resolve a new occurrence using the rebuilt graph and verify this exact read.
/// Outputs of checked borrowed copies may supply initialization evidence.
[[nodiscard]] bool CheckReboundFixedInput(const LayoutAnalysis& original, const ReboundFixedInput& change,
                                          const LayoutAnalysis& snapshot, SiteId site,
                                          const backend::LayoutImplementation& target,
                                          const LayoutOperationEvidence& evidence,
                                          ExternalStorageIndex& external,
                                          const std::unordered_set<const Var*>& external_copy_results);

}  // namespace pypto::ir::layout_analysis

#endif  // PYPTO_SRC_IR_TRANSFORMS_UTILS_LAYOUT_FIXED_INPUT_H_
