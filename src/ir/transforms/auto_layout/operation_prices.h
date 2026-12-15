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
#include <memory>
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
  struct HandoffPrice {
    LayoutSpec execution;
    VecToMatCost cost;
    bool split;
    // A copy privatized after enumeration is added in operand order, after
    // the original route total, to preserve the original arithmetic.
    bool deferred_repack = false;

    [[nodiscard]] double BaseCycles() const;
  };

  void RecordTile(const std::string& key, const TileTypePtr& type);
  void RecordCore(const std::string& op_id, const CallPtr& call, std::vector<size_t> runtime_tile_slots,
                  bool validity_lowering_known = true);
  size_t RecordCandidateCore(double cycles);
  /// A sanitized candidate has no native implementation recipe to match.
  void DropCandidateCoreGroup(const std::string& op_id);
  size_t RecordHandoff(LayoutSpec execution, bool split, const VecToMatCost& cost);
  [[nodiscard]] const HandoffPrice& GetHandoff(size_t index) const { return handoffs_.at(index); }
  [[nodiscard]] HandoffPrice& GetHandoff(size_t index) { return handoffs_.at(index); }
  void PrivatizeHandoffRepack(size_t index);
  void Freeze(LayoutProblemInstance& instance) const;
  void RecordSharedNativeProducer(LayoutProblemInstance& instance, const OperationNode& op,
                                  size_t config_index) const;

 private:
  struct Core {
    CallPtr call;
    std::vector<size_t> runtime_tile_slots;
    bool validity_lowering_known;
  };
  void FreezeOperator(LayoutProblemInstance& instance, OperationNode& op,
                      const std::unordered_map<std::string, const OperationNode*>& op_by_id,
                      const std::unordered_set<std::string>& fused_cores) const;
  void FreezeConversions(LayoutProblemInstance& instance,
                         const std::unordered_map<std::string, const OperationNode*>& op_by_id) const;

  std::unordered_map<std::string, TileTypePtr> tiles_;
  std::unordered_map<std::string, Core> cores_;
  // OperatorConfig uses the same transient handle for a native core or a
  // handoff. vec_to_mat_source distinguishes the two catalogs.
  std::vector<double> candidate_cores_;
  std::vector<HandoffPrice> handoffs_;
};

enum class AnalyticalFormula : uint8_t {
  ControlTransfer,
  MetadataView,
  Opaque,
  OutputElements,
  AxisReduction,
  SingletonRowSumCopy,
  RowExpandAdd,
  RowExpandWithVbrcb,
  ColExpand,
  Pointwise,
  Load,
  Move,
  Store,
  Transpose,
  Matmul,
  MxMatmul,
  RhsTranspose,
  Handoff,
  FallbackHandoff,
};

struct AnalyticalPriceBinding {
  AnalyticalFormula formula;
  bool collect_core_evidence;
};

struct LoadPriceBinding {
  size_t operation_index;
  // A projected operand and a transferred partition may have different shapes
  // from the source and destination allocations in the layout graph.
  std::unique_ptr<ValueNode> projected_source;
  std::unique_ptr<ValueNode> transferred_partition;
  std::optional<LayoutCostModel::NzLoadAccess> nz;
};

struct AnalyticalPriceBindings {
  // One formula per operation in catalog order. Loads own additional geometry.
  std::vector<AnalyticalPriceBinding> operations;
  std::vector<LoadPriceBinding> loads;
  OperationPriceExtraction recipes;
};

/// Evaluate candidate prices before sanitization needs their analytical minima.
void EvaluateAnalyticalPrices(LayoutProblemInstance& instance, AnalyticalPriceBindings& bindings,
                              OperationPriceExtraction* pricing);
/// Resolve optional evidence, then use the frozen conversion prices for shared writers.
void FreezeOperationPrices(LayoutProblemInstance& instance, const OperationPriceExtraction* pricing);

[[nodiscard]] bool NeedsFallbackHandoffRepack(const ValueNode& source, const ValueNode& target, bool is_move);

}  // namespace pypto::ir::auto_layout::detail

#endif  // SRC_IR_TRANSFORMS_AUTO_LAYOUT_OPERATION_PRICES_H_
