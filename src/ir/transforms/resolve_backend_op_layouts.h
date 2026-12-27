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

#ifndef PYPTO_SRC_IR_TRANSFORMS_RESOLVE_BACKEND_OP_LAYOUTS_H_
#define PYPTO_SRC_IR_TRANSFORMS_RESOLVE_BACKEND_OP_LAYOUTS_H_

#include "pypto/ir/function.h"

namespace pypto::backend {
class Backend;
}  // namespace pypto::backend

namespace pypto::ir {

/// Resolve the target's ordinary layout rules and checked repairs for this function.
[[nodiscard]] FunctionPtr ResolveFunctionBackendLayouts(const FunctionPtr& function,
                                                        const backend::Backend& backend);

/// Bind checked ordinary repairs of borrowed inputs while the function's
/// original execution and external storage inventory is still visible.
[[nodiscard]] FunctionPtr RepairBorrowedBackendInputs(const FunctionPtr& function,
                                                      const backend::Backend& backend);

}  // namespace pypto::ir

#endif  // PYPTO_SRC_IR_TRANSFORMS_RESOLVE_BACKEND_OP_LAYOUTS_H_
