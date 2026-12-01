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

#ifndef PYPTO_BACKEND_ASCEND_ASCEND_LAYOUT_SPEC_H_
#define PYPTO_BACKEND_ASCEND_ASCEND_LAYOUT_SPEC_H_

#include <cstdint>
#include <optional>

namespace pypto::backend {

/// Recurring GM-to-Mat load costs; bandwidth is bytes per core cycle.
struct GmToMatCostModel {
  double nz_bytes_per_cycle = 123.0;
  double nd_bytes_per_cycle = 77.0;
  double nd_contiguous_bytes_per_cycle = 102.0;
  double nd_row_penalty_cycles = 0.0;
  double nd_short_row_penalty_cycles = 2.5;
  // No calibrated incremental issue charge for split NZ loads yet.
  double nz_extra_burst_cycles = 0.0;
};

/// Dense NZ stores one 32-byte C0 block per row in each column block. Offsets
/// change the base pointer, not the distance between successive column blocks.
struct NzMatLoadWindow {
  int64_t parent_rows;
  int64_t valid_rows;  // Zero gives the worst-case gap for a symbolic row count.
  int64_t column_blocks;
};

/// Encoding used by the pinned PTO-ISA GM-to-Mat NZ load.
enum class NzMatLoadEncoding { Gap16, Gap16WithSplit, BytePitch40WithSplit };

/// Number of DMA instructions per matrix (upper bound for symbolic valid rows).
/// An empty result means the selected encoding cannot represent the window.
[[nodiscard]] std::optional<int64_t> NzMatLoadInstructions(NzMatLoadEncoding encoding,
                                                           const NzMatLoadWindow& window);

struct VecBroadcastCosts {
  double fixed_cycles;
  double cycles_per_row;
};

struct AscendLayoutSpec {
  NzMatLoadEncoding nz_mat_load_encoding = NzMatLoadEncoding::Gap16;
  GmToMatCostModel gm_to_mat_costs{};
  /// Relayout a Vec subview into compact storage with a different physical pitch.
  bool supports_strided_vec_relayout = false;
  /// Cost charged for expanding a column into a Vec row-broadcast operand.
  std::optional<VecBroadcastCosts> vec_broadcast_costs = VecBroadcastCosts{4.0, 0.5};
  /// Include the L0 drain's fixed cost and narrow-row floor in Acc-to-ND estimates.
  bool models_acc_to_nd_drain_overhead = false;
};

/// Conservative standalone layout rules when no device target is configured.
inline constexpr AscendLayoutSpec kUnconfiguredAscendLayoutSpec{};

[[nodiscard]] const AscendLayoutSpec& GetAscend910LayoutSpec();
[[nodiscard]] const AscendLayoutSpec& GetAscend950LayoutSpec();

}  // namespace pypto::backend

#endif  // PYPTO_BACKEND_ASCEND_ASCEND_LAYOUT_SPEC_H_
