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

#ifndef SRC_IR_TRANSFORMS_UTILS_L0_SCHEDULE_EXPLORATION_H_
#define SRC_IR_TRANSFORMS_UTILS_L0_SCHEDULE_EXPLORATION_H_

#include <cstdint>
#include <vector>

#include "pypto/ir/transforms/utils/l0_tile_chooser.h"

namespace pypto::ir::utils {
// Diagnostic replay for a single planning problem. Ordinals are local to this
// enumeration; callers must verify the recorded schedule and cost on replay.
struct L0ScheduleSample {
  int m, n, k;
  Stationarity stationarity;
  bool double_buffer_c;
  int64_t cycles;
};

struct L0ScheduleExploration {
  int index = -1;  // -1 collects the catalog and returns the ordinary winner.
  std::vector<L0ScheduleSample> catalog;
};

L0TileResult ExploreL0Tiles(const L0TileConfig& cfg, L0ScheduleExploration* exploration);
}  // namespace pypto::ir::utils

#endif  // SRC_IR_TRANSFORMS_UTILS_L0_SCHEDULE_EXPLORATION_H_
