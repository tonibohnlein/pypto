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
#ifndef SRC_IR_TRANSFORMS_UTILS_ROTATING_PREFIX_SYNTAX_H_
#define SRC_IR_TRANSFORMS_UTILS_ROTATING_PREFIX_SYNTAX_H_

#include <limits>
#include <vector>

#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/sync.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"
#include "src/ir/transforms/utils/sync_transform_common.h"

namespace pypto::ir::sync::rotating_prefix {

inline constexpr auto kRecord = LogicalSyncKind::Record;
inline constexpr auto kWait = LogicalSyncKind::Wait;
inline constexpr int64_t kMaxFixedReaderPhases = 8;

inline CallPtr SyncCall(const StmtPtr& statement, LogicalSyncKind kind) {
  if (kind == kWait ? !As<EvalStmt>(statement) : !As<AssignStmt>(statement)) {
    return nullptr;
  }
  const auto call = transform_utils::GetCallFromStmt(statement);
  return call && GetLogicalSyncKind(call->op_) == kind ? call : nullptr;
}

inline std::vector<StmtPtr> Statements(const StmtPtr& stmt) {
  if (const auto seq = As<SeqStmts>(stmt)) {
    return seq->stmts_;
  }
  return {stmt};
}

inline bool SameIndex(const ExprPtr& a, const ExprPtr& b) {
  const auto left = As<ConstInt>(a);
  const auto right = As<ConstInt>(b);
  return a == b || (left && right && left->dtype() == right->dtype() && left->value_ == right->value_);
}

inline bool UnitSequentialLoop(const ForStmtPtr& loop) {
  const auto domain = LiteralIndexLoop::From(loop.get(), std::numeric_limits<int64_t>::max());
  return domain && domain->start == 0 && domain->step == 1 &&
         loop->hardware_loop_policy_ == HardwareLoopPolicy::Auto;
}

inline PipeType SyncPipe(const CallPtr& call, const char* name) {
  return RequireSyncPipeKwarg(call, name, "Missing rotating prefix pipe");
}

inline bool FirstVisit(const IfStmtPtr& gate, const ForStmtPtr& loop) {
  const auto eq = As<Eq>(gate->condition_);
  return eq && eq->left_ == loop->loop_var_ && SameIndex(eq->right_, loop->start_) && !gate->else_body_ &&
         gate->return_vars_.empty();
}

inline ExprPtr ReaderPhaseGuard(const ForStmtPtr& visits, const ForStmtPtr& uses, int64_t phase,
                                bool crosses_visit, bool publish, const Span& span) {
  const auto value = std::make_shared<ConstInt>(phase, DataType::INDEX, span);
  const auto at_phase = MakeEq(uses->loop_var_, value, span);
  if (!crosses_visit) {
    return at_phase;
  }
  const auto last =
      std::make_shared<ConstInt>(As<ConstInt>(visits->stop_)->value_ - 1, DataType::INDEX, span);
  const auto active =
      publish ? MakeLt(visits->loop_var_, last, span) : MakeNe(visits->loop_var_, visits->start_, span);
  return MakeAnd(at_phase, active, span);
}

inline bool NextVisit(const IfStmtPtr& branch, const ForStmtPtr& loop, const std::vector<StmtPtr>& body) {
  const auto lt = As<Lt>(branch->condition_);
  if (!lt || !SameIndex(lt->right_, loop->stop_)) {
    return false;
  }
  ExprPtr next = lt->left_;
  for (const auto& statement : body) {
    if (statement == branch) {
      break;
    }
    if (const auto assign = As<AssignStmt>(statement); assign && assign->var_ == next) {
      next = assign->value_;
      break;
    }
  }
  const auto add = As<Add>(next);
  return add && add->left_ == loop->loop_var_ && SameIndex(add->right_, loop->step_);
}

}  // namespace pypto::ir::sync::rotating_prefix

#endif  // SRC_IR_TRANSFORMS_UTILS_ROTATING_PREFIX_SYNTAX_H_
