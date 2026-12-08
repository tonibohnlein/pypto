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

#ifndef SRC_IR_TRANSFORMS_UTILS_PLACED_NATIVE_WORKSPACE_H_
#define SRC_IR_TRANSFORMS_UTILS_PLACED_NATIVE_WORKSPACE_H_

#include "pypto/ir/function.h"

namespace pypto::backend {
class Backend;
}

namespace pypto::ir::sync {

// Optional placed candidate. The caller must qualify and realize it before
// replacing the original function.
FunctionPtr SelectRowBroadcastWorkspace(const FunctionPtr& function, const backend::Backend& selected_target);

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_PLACED_NATIVE_WORKSPACE_H_
