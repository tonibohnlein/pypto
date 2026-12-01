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

#ifndef PYPTO_IR_TRANSFORMS_AUTO_LAYOUT_JOINT_MATMUL_H_
#define PYPTO_IR_TRANSFORMS_AUTO_LAYOUT_JOINT_MATMUL_H_

#include "pypto/ir/transforms/passes.h"

namespace pypto::ir::pass {
/// Run before ordinary L0 tiling. Optimize direct matmul schedules and storage layouts
/// together and run ordinary tiling and memory inference for other kernels.
Pass JointAutoLayout(AutoLayoutOptions options = {});
}  // namespace pypto::ir::pass

#endif  // PYPTO_IR_TRANSFORMS_AUTO_LAYOUT_JOINT_MATMUL_H_
