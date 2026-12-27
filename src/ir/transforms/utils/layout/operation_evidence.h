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

#ifndef PYPTO_SRC_IR_TRANSFORMS_UTILS_LAYOUT_OPERATION_EVIDENCE_H_
#define PYPTO_SRC_IR_TRANSFORMS_UTILS_LAYOUT_OPERATION_EVIDENCE_H_

#include <optional>
#include <vector>

#include "pypto/backend/common/layout_implementation.h"
#include "src/ir/transforms/utils/layout/analysis.h"

namespace pypto::ir::layout_analysis {

/// Convert the target's original argument grants into proved use occurrences.
/// A structural grant does not certify the current initialized data version.
[[nodiscard]] std::vector<bool> ConfiguredReaderUses(const LayoutAnalysis& graph, SiteId reader,
                                                     const std::vector<bool>& argument_grants);

/// All occurrences of the configured result must accept its original representation.
[[nodiscard]] bool ConfiguredResultReadersAccept(const LayoutAnalysis& graph, TensorId output,
                                                 const std::vector<std::vector<bool>>& reader_uses);

/// Collects ordered input, execution and initialized-storage facts. Callers
/// visit sites in analysis order and publish only agreed ordinary evidence.
class LayoutOperationEvidence {
 public:
  explicit LayoutOperationEvidence(const LayoutAnalysis& graph);
  const std::optional<backend::layout::TensorFacts>& Tensor(TensorId id) const { return facts_[id]; }
  bool Readable(TensorId id) const { return readable_[id]; }
  const backend::layout::ExecutionContext& Context(RegionId id) const { return contexts_[id]; }
  void Begin(SiteId id);
  backend::layout::OperationFacts ForCall(SiteId id, const CallPtr& call,
                                          std::optional<TensorId>& output) const;
  [[nodiscard]] std::vector<bool> InspectConfiguredReader(
      SiteId id, const backend::LayoutImplementation& implementation) const;
  bool CanPublish(SiteId id, TensorId output, const backend::layout::OperationFacts& facts,
                  const backend::layout::OrdinaryEvidence& ordinary, bool inputs_defined,
                  bool preserves_borrowed_backing = false) const;
  bool Publish(SiteId id, TensorId output, const backend::layout::OperationFacts& facts,
               const backend::layout::OrdinaryEvidence& ordinary, bool inputs_defined,
               bool preserves_borrowed_backing = false);
  bool PublishPadding(TensorId output);
  bool InputsDefined(SiteId id, const backend::layout::OperationFacts& facts) const;

 private:
  backend::layout::OperandInitialization Initialization(const LayoutUse& use) const;
  bool FullCoverage(TensorId id, bool allow_dynamic = false) const;
  bool OwnsWriteDestination(TensorId id) const;

  const LayoutAnalysis& graph_;
  std::vector<std::optional<backend::layout::TensorFacts>> facts_;
  std::vector<backend::layout::ExecutionContext> contexts_;
  std::vector<bool> readable_;
};

}  // namespace pypto::ir::layout_analysis

#endif  // PYPTO_SRC_IR_TRANSFORMS_UTILS_LAYOUT_OPERATION_EVIDENCE_H_
