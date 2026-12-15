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
                  double cycles, bool validity_lowering_known = true);
  size_t RecordHandoff(LayoutSpec execution, bool split, const VecToMatCost& cost, bool direct_register);
  void PrivatizeHandoffRepack(size_t index, double cycles);
  void Freeze(LayoutProblemInstance& instance) const;
  void RecordSharedNativeProducer(LayoutProblemInstance& instance, const OperationNode& op,
                                  size_t config_index) const;

 private:
  struct Core {
    CallPtr call;
    std::vector<size_t> runtime_tile_slots;
    double cycles;
    bool validity_lowering_known;
  };
  struct Handoff {
    LayoutSpec execution;
    bool split;
    VecToMatCost cost;
    bool direct_register;
  };
  void FreezeOperator(LayoutProblemInstance& instance, OperationNode& op,
                      const std::unordered_map<std::string, const OperationNode*>& op_by_id,
                      const std::unordered_set<std::string>& fused_cores) const;
  void FreezeConversions(LayoutProblemInstance& instance,
                         const std::unordered_map<std::string, const OperationNode*>& op_by_id) const;

  std::unordered_map<std::string, TileTypePtr> tiles_;
  std::unordered_map<std::string, Core> cores_;
  std::vector<Handoff> handoffs_;
};

}  // namespace pypto::ir::auto_layout::detail

#endif  // SRC_IR_TRANSFORMS_AUTO_LAYOUT_OPERATION_PRICES_H_
