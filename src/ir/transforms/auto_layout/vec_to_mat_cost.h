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

#ifndef SRC_IR_TRANSFORMS_AUTO_LAYOUT_VEC_TO_MAT_COST_H_
#define SRC_IR_TRANSFORMS_AUTO_LAYOUT_VEC_TO_MAT_COST_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_layout_spec.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/transforms/auto_layout/model.h"

namespace pypto::ir::auto_layout::detail {

struct RhsTransposeCost {
  double cycles;
  uint64_t private_vec_bytes;
};

/// Price the exclusive RHS chain, including the ordinary mixed FIFO adapter.
[[nodiscard]] RhsTransposeCost PriceRhsTranspose(const LayoutCostModel& model, const ValueNode& source,
                                                 const ValueNode& right, RhsTransposeRoute route);

/// Facts proven by extraction. No traversal, writeback bindings or allocation
/// decisions are needed to price an already legal set of routes.
struct VecToMatSite {
  const ValueNode& source;
  const ValueNode& target;
  const backend::AscendLayoutSpec& spec;
  backend::VecToMatProtocol protocol;
  std::optional<std::pair<int64_t, int64_t>> offset = std::nullopt;
  TileTypePtr joined_slot = nullptr;
  CallPtr split_cast = nullptr;
  OpPtr native_producer = nullptr;
  std::optional<int64_t> cast_stores = std::nullopt;
  int64_t epochs = 1;
  size_t reads = 0;
  bool same_domain = false;
  bool all_handoffs = false;
  bool from_load = false;
  bool one_flat_fifo = false;
  bool has_producer = false;
  bool register_cast = false;
  bool shared_native_producer = false;
  bool partial_window = false;
  bool top_level_sequential_loop = false;
};

enum class VecToMatRecipe { Existing, Repack, Register };

struct VecToMatCandidate {
  VecToMatRecipe recipe;
  LayoutSpec pitch;
  // Executed full-mask stores grouped by register width. Borrowed only
  // during pricing. A missing count cannot justify a zero-cost store.
  const std::map<int64_t, double>* stores = nullptr;
};

struct VecToMatRoutePrice {
  VecToMatRecipe recipe;
  LayoutSpec pitch;
  VecToMatCost cost;
  VecToMatPriceSource source;
  VecToMatTieBreak tie_break = VecToMatTieBreak::None;
};

struct VecToMatPrices {
  std::vector<VecToMatRoutePrice> routes;
  std::optional<CompactMode> shared_pitch;
  bool extrapolated = false;
};

/// One result per input candidate. Order conveys preferences on ties only.
/// Feasibility, lifetimes and materialization still belong to the solver.
[[nodiscard]] VecToMatPrices PriceVecToMatRoutes(const LayoutCostModel& model, const VecToMatSite& site,
                                                 const std::vector<VecToMatCandidate>& candidates);

}  // namespace pypto::ir::auto_layout::detail

#endif  // SRC_IR_TRANSFORMS_AUTO_LAYOUT_VEC_TO_MAT_COST_H_
