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

#ifndef SRC_IR_TRANSFORMS_AUTO_LAYOUT_VEC_PIPE_STORAGE_H_
#define SRC_IR_TRANSFORMS_AUTO_LAYOUT_VEC_PIPE_STORAGE_H_

#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/auto_layout/model.h"

namespace pypto::backend {
class Backend;
}

namespace pypto::ir::auto_layout::detail {

struct VecPipeAnalysis {
  VecMemoryRegion::PipeStorage storage;
  std::vector<VarPtr> popped_vec;
  std::vector<VarPtr> allocated_vec;
  std::vector<AssignStmtPtr> casts;
};

/// Analyze transport geometry and the allocations that can overlap its ring.
[[nodiscard]] VecPipeAnalysis AnalyzeVecPipeStorage(const FunctionPtr& function,
                                                    const backend::Backend& target);

}  // namespace pypto::ir::auto_layout::detail

#endif  // SRC_IR_TRANSFORMS_AUTO_LAYOUT_VEC_PIPE_STORAGE_H_
