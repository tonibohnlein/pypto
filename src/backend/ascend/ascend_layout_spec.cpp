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

#include "pypto/backend/ascend/ascend_layout_spec.h"

#include <cstdint>
#include <optional>

namespace pypto::backend {

std::optional<int64_t> NzMatLoadInstructions(NzMatLoadEncoding encoding, const NzMatLoadWindow& window) {
  const auto [rows, valid_rows, bursts] = window;
  if (bursts < 1 || rows < 1 || valid_rows < 0 || valid_rows > rows) return std::nullopt;
  // A single burst never advances the source pointer.
  if (bursts == 1) return 1;
  if (encoding == NzMatLoadEncoding::BytePitch40WithSplit) {
    // TLoadCubeInstr compares the start-to-start pitch in bytes. Compare in
    // rows to avoid overflowing when converting the parent pitch to bytes.
    constexpr int64_t kMaxPitchRows = ((int64_t{1} << 40) - 1) / 32;
    return rows <= kMaxPitchRows ? 1 : bursts;
  }
  if (rows - valid_rows <= UINT16_MAX) return 1;
  if (encoding == NzMatLoadEncoding::Gap16WithSplit) return bursts;
  return std::nullopt;
}

const AscendLayoutSpec& GetAscend910LayoutSpec() {
  static constexpr AscendLayoutSpec spec{NzMatLoadEncoding::Gap16WithSplit};
  return spec;
}

const AscendLayoutSpec& GetAscend950LayoutSpec() {
  static constexpr AscendLayoutSpec spec{
      /*nz_mat_load_encoding=*/NzMatLoadEncoding::BytePitch40WithSplit,
      /*gm_to_mat_costs=*/{},
      /*supports_strided_vec_relayout=*/true,
      /*vec_broadcast_costs=*/std::nullopt,
      /*models_acc_to_nd_drain_overhead=*/true,
  };
  return spec;
}

}  // namespace pypto::backend
