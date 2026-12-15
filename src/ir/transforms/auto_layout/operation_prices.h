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

#ifndef SRC_IR_TRANSFORMS_AUTO_LAYOUT_OPERATION_PRICES_H_
#define SRC_IR_TRANSFORMS_AUTO_LAYOUT_OPERATION_PRICES_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/transforms/auto_layout/model.h"

namespace pypto::ir::auto_layout::detail {

struct FlatVecTransposePlan {
  bool row_view_before;
  bool column_view_after;
};

/// The physical TTRANS is row-to-row. One metadata view restores the
/// original axes at the opposite side of the physical reorder.
inline FlatVecTransposePlan PlanFlatVecTranspose(const LayoutSpec& source, const LayoutSpec& destination) {
  return {source == LayoutSpec::ColMajorFlat(), destination == LayoutSpec::ColMajorFlat()};
}

/// Extraction-only IR facts. Finalization uses the recipes and layouts that
/// survived the mutable, split FIFO and domain cleanup passes.
class OperationPriceExtraction {
 public:
  void RecordTile(const std::string& key, const TileTypePtr& type);
  void RecordCore(const std::string& op_id, const CallPtr& call, std::vector<size_t> runtime_tile_slots,
                  bool validity_lowering_known = true);
  void DropCore(const std::string& op_id) { cores_.erase(op_id); }
  void Freeze(LayoutProblemInstance& instance) const;

 private:
  struct Core {
    CallPtr call;
    std::vector<size_t> runtime_tile_slots;
    bool validity_lowering_known;
  };
  void FreezeOperator(LayoutProblemInstance& instance, const OperationNode& op) const;
  void FreezeConversions(LayoutProblemInstance& instance,
                         const std::unordered_map<std::string, const OperationNode*>& op_by_id) const;
  void RecordNativeProducer(LayoutProblemInstance& instance, const OperationNode& op,
                            size_t config_index) const;

  std::unordered_map<std::string, TileTypePtr> tiles_;
  std::unordered_map<std::string, Core> cores_;
};

/// Append each validated adapter to the price of its owning operation.
void PricePrivateVecAdapters(LayoutProblemInstance& instance);

/// Record optional diagnostic profiles and validate the final analytical prices.
void FreezeOperationPrices(LayoutProblemInstance& instance, const OperationPriceExtraction* pricing);

[[nodiscard]] bool NeedsFallbackHandoffRepack(const ValueNode& source, const ValueNode& target, bool is_move);
[[nodiscard]] double EstimateFallbackHandoffCost(const LayoutCostModel& model, const ValueNode& source,
                                                 const ValueNode& target, bool is_move);

}  // namespace pypto::ir::auto_layout::detail

#endif  // SRC_IR_TRANSFORMS_AUTO_LAYOUT_OPERATION_PRICES_H_
