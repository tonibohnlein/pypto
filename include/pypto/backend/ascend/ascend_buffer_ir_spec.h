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

#ifndef PYPTO_BACKEND_ASCEND_ASCEND_BUFFER_IR_SPEC_H_
#define PYPTO_BACKEND_ASCEND_ASCEND_BUFFER_IR_SPEC_H_

#include <vector>

#include "pypto/ir/expr.h"

namespace pypto::backend {

class Backend;

struct AscendBufferIrSpec {
  bool supports_selection = false;
  bool supports_conversion_and_indexed_ops = false;
  bool requires_a2a3_column_broadcast_encoding = false;
  bool supports_scalar_access = false;
  bool supports_accumulator_row_trim = false;
};

[[nodiscard]] const AscendBufferIrSpec& GetAscend910BufferIrSpec();
[[nodiscard]] const AscendBufferIrSpec& GetAscend950DmaBufferIrSpec();

// Host codegen capability only. The VPTO helper needs separate completion
// and publication qualification before PyPTO can own its callers.
[[nodiscard]] bool SupportsBufferGMBypassRead(const std::vector<ir::ExprPtr>& args, bool aiv,
                                              const Backend* target);

}  // namespace pypto::backend

#endif  // PYPTO_BACKEND_ASCEND_ASCEND_BUFFER_IR_SPEC_H_
