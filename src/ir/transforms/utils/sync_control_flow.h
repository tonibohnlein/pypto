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
#ifndef SRC_IR_TRANSFORMS_UTILS_SYNC_CONTROL_FLOW_H_
#define SRC_IR_TRANSFORMS_UTILS_SYNC_CONTROL_FLOW_H_

#include <memory>
#include <optional>
#include <vector>

#include "pypto/ir/stmt.h"

namespace pypto::ir {

/// Construct guarded effects without introducing SSA results at the join.
inline IfStmtPtr MakeResultlessIf(const ExprPtr& condition, const StmtPtr& then_stmt,
                                  const std::optional<StmtPtr>& else_stmt, const Span& span) {
  const auto arm = [&](const StmtPtr& stmt) -> ControlFlowBodyPtr {
    if (!stmt) return std::make_shared<ControlFlowBody>(span);
    return std::make_shared<ControlFlowBody>(EnsureFlatSeqStmts(stmt), std::vector<ExprPtr>{}, span);
  };
  return std::make_shared<IfStmt>(condition, arm(then_stmt), arm(else_stmt.value_or(nullptr)),
                                  std::vector<VarPtr>{}, span);
}

}  // namespace pypto::ir

#endif  // SRC_IR_TRANSFORMS_UTILS_SYNC_CONTROL_FLOW_H_
