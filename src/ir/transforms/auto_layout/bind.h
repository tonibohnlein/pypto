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
#include <vector>

#include "pypto/backend/common/layout_implementation.h"
#include "pypto/ir/stmt.h"

namespace pypto::ir::auto_layout {

enum class OperationBinding { RetainedCall, Alias, TypedView, ConfiguredCall };

struct BoundOperation {
  OperationBinding kind;
  CallPtr configured_call = nullptr;
};

/// The operation must have an executable binding for a change at its site.
[[nodiscard]] std::optional<BoundOperation> CheckOperationBinding(const backend::layout::Recipe& recipe,
                                                                  const CallPtr& original,
                                                                  const VarPtr& result,
                                                                  const SiteAccess& access,
                                                                  const CallPtr& routed = nullptr);

/// Bind the configuration using replacements in original argument order.
/// The caller establishes the SSA origin and version of each replacement.
[[nodiscard]] CallPtr BindConfiguredCall(const CallPtr& call, const VarPtr& original_result,
                                         const backend::layout::Work& configuration, const SiteAccess& access,
                                         const std::vector<ExprPtr>& selected_args);

[[nodiscard]] bool RetainsResultStorage(const backend::layout::Recipe& ordinary,
                                        const backend::layout::Recipe& candidate);

}  // namespace pypto::ir::auto_layout

#endif  // PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_BIND_H_
