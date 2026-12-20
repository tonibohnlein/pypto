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

#ifndef PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_BIND_H_
#define PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_BIND_H_

#include <optional>
#include <string>
#include <vector>

#include "pypto/backend/common/layout_implementation.h"
#include "pypto/ir/stmt.h"

namespace pypto::ir::auto_layout {

struct BoundDirectPointwise {
  FunctionPtr helper;
  VarPtr result;
  std::vector<StmtPtr> statements;
};

/// Check the closed VF and its input/output types before accepting an offer.
[[nodiscard]] bool ValidateDirectPointwise(const backend::layout::Work& action, const CallPtr& original,
                                           const VarPtr& original_result);

/// Create the fresh destination and the aliasing VF result. The caller owns
/// fresh symbol reservation and remapping uses of original_result to result.
[[nodiscard]] std::optional<BoundDirectPointwise> BindDirectPointwise(const backend::layout::Work& action,
                                                                      const CallPtr& original,
                                                                      const VarPtr& original_result,
                                                                      const std::string& helper_name,
                                                                      const std::string& destination_name);

}  // namespace pypto::ir::auto_layout

#endif  // PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_BIND_H_
