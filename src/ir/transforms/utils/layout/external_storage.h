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

#ifndef PYPTO_SRC_IR_TRANSFORMS_UTILS_LAYOUT_EXTERNAL_STORAGE_H_
#define PYPTO_SRC_IR_TRANSFORMS_UTILS_LAYOUT_EXTERNAL_STORAGE_H_

#include <cstdint>
#include <map>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "pypto/backend/common/layout_implementation.h"
#include "src/ir/transforms/utils/layout/analysis.h"

namespace pypto::ir::layout_analysis {

// Index the complete site inventory of one immutable program snapshot.
// Targets see ordinary, changed, and opaque sites in allocation-domain order.
class ExternalStorageIndex {
 public:
  explicit ExternalStorageIndex(const LayoutAnalysis& graph);

  [[nodiscard]] const std::vector<RegionId>& Roots() const { return roots_; }
  [[nodiscard]] std::optional<RegionId> Domain(const Function* function) const;
  [[nodiscard]] std::optional<TensorId> FindResult(RegionId domain, const Var* result) const;
  [[nodiscard]] std::optional<SiteId> FindSite(RegionId domain, const Stmt* statement) const;
  [[nodiscard]] const backend::layout::ExternalStorageReservation& Reservation(
      const backend::LayoutImplementation& target, RegionId domain, MemorySpace space);
  [[nodiscard]] bool CoversReservation(const backend::LayoutImplementation& target, RegionId domain,
                                       MemorySpace space, std::optional<uint64_t> bytes,
                                       const std::vector<VarPtr>& backings);
  [[nodiscard]] const backend::layout::ExternalResultProof* OrdinaryInput(
      const backend::LayoutImplementation& target, TensorId value);
  [[nodiscard]] bool CheckReboundRead(const backend::LayoutImplementation& target, RegionId domain,
                                      const backend::layout::ExternalResultProof& original,
                                      const VarPtr& source, const StmtPtr& reader);
  [[nodiscard]] bool CheckChangedResult(const backend::LayoutImplementation& target,
                                        const backend::layout::ExternalResultProof& proof,
                                        const CallPtr& configured);

 private:
  struct IndexedReservation {
    backend::layout::ExternalStorageReservation evidence;
    std::unordered_set<const Var*> covered;
  };

  const LayoutAnalysis& graph_;
  std::vector<RegionId> roots_;
  std::unordered_map<const Function*, RegionId> domains_;
  std::vector<std::vector<backend::layout::ExternalStorageSite>> sites_;
  std::map<std::pair<RegionId, const Var*>, std::optional<TensorId>> results_;
  std::map<std::pair<RegionId, const Stmt*>, std::optional<SiteId>> statements_;
  std::map<std::pair<RegionId, MemorySpace>, IndexedReservation> reservations_;
  std::optional<std::vector<std::optional<backend::layout::ExternalResultProof>>> ordinary_inputs_;
};

/// Check the backing and the exact original read released by an external
/// proof. Other occurrences still require independent initialization.
[[nodiscard]] bool ProvesExternalRead(const LayoutAnalysis& graph, TensorId value, UseId reader,
                                      const backend::layout::ExternalResultProof* proof);

}  // namespace pypto::ir::layout_analysis

#endif  // PYPTO_SRC_IR_TRANSFORMS_UTILS_LAYOUT_EXTERNAL_STORAGE_H_
