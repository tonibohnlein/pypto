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

#ifndef SRC_IR_TRANSFORMS_AUTO_LAYOUT_AUTO_LAYOUT_PASS_H_
#define SRC_IR_TRANSFORMS_AUTO_LAYOUT_AUTO_LAYOUT_PASS_H_

#include <functional>
#include <optional>

#include "pypto/ir/transforms/passes.h"
#include "src/ir/transforms/allocation_capacity_error.h"

namespace pypto::ir::pass {

// The allocator reports a lowered function. Keep its input for exact attribution.
struct LayoutPreflightFailure {
  AllocationCapacityFailure allocation;
  ProgramPtr lowered;
};

// Return an engaged result only for physical capacity overflow. Other failures propagate.
using LayoutPreflight = std::function<std::optional<LayoutPreflightFailure>(const ProgramPtr&)>;

Pass AutoLayoutWithPreflight(const backend::Backend* pipeline_backend, LayoutPreflight preflight);

}  // namespace pypto::ir::pass

#endif  // SRC_IR_TRANSFORMS_AUTO_LAYOUT_AUTO_LAYOUT_PASS_H_
