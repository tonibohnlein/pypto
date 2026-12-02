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

#ifndef SRC_IR_TRANSFORMS_UTILS_FINITE_VEC_ACTIVE_ROWS_H_
#define SRC_IR_TRANSFORMS_UTILS_FINITE_VEC_ACTIVE_ROWS_H_

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"

namespace pypto::ir::sync {

// Counted block-strided rows form an initial prefix of the original visits.
// The immutable row bound only selects its length. The inner tail predicate
// follows from the enclosing positive remainder and its literal cap.
struct FiniteVecActiveRows {
  ForStmtPtr outer;
  IfStmtPtr arm;
  VarPtr block;
  VarPtr extent;
  int64_t start, step, scale, count;

  int64_t Origin(int64_t block_index, int64_t visit) const {
    return static_cast<int64_t>((__int128(block ? block_index : start) + __int128(visit) * step) * scale);
  }

  ExprPtr HasVisit(int64_t visit, const Span& span) const {
    const auto base = block ? ExprPtr(block) : std::make_shared<ConstInt>(start, DataType::INDEX, span);
    const auto offset = std::make_shared<ConstInt>(visit * step, DataType::INDEX, span);
    const auto multiplier = std::make_shared<ConstInt>(scale, DataType::INDEX, span);
    const auto coordinate = visit == 0 ? base : std::make_shared<Add>(base, offset, DataType::INDEX, span);
    return std::make_shared<Lt>(std::make_shared<Mul>(coordinate, multiplier, DataType::INDEX, span), extent,
                                DataType::BOOL, span);
  }
};

inline std::vector<StmtPtr> ActiveRowsStatements(const StmtPtr& statement) {
  if (const auto seq = As<SeqStmts>(statement)) {
    return seq->stmts_;
  }
  return {statement};
}

inline bool IsActiveRowsIndex(const ExprPtr& expression) {
  const auto type = expression ? As<ScalarType>(expression->GetType()) : nullptr;
  return type && type->dtype_ == DataType::INDEX;
}

inline std::optional<FiniteVecActiveRows> RecognizeFiniteVecActiveRows(
    const FunctionPtr& owner, std::optional<std::pair<int64_t, int64_t>> blocks) {
  VarPtr block;
  ForStmtPtr outer;
  for (const auto& statement : ActiveRowsStatements(owner->body_)) {
    if (const auto assign = As<AssignStmt>(statement)) {
      if (IsOp(As<Call>(assign->value_), "buffer.get_block_idx")) {
        if (block || outer) {
          return std::nullopt;
        }
        block = assign->var_;
      }
    } else if (const auto loop = As<ForStmt>(statement); loop && !outer) {
      outer = loop;
    } else if (!As<ReturnStmt>(statement)) {
      return std::nullopt;
    }
  }
  if (!outer || outer->kind_ != ForKind::Sequential ||
      outer->hardware_loop_policy_ != HardwareLoopPolicy::Auto || !IsActiveRowsIndex(outer->loop_var_) ||
      !IsActiveRowsIndex(outer->start_) || !IsActiveRowsIndex(outer->stop_) ||
      !IsActiveRowsIndex(outer->step_)) {
    return std::nullopt;
  }
  const auto start = As<ConstInt>(outer->start_), stop = As<ConstInt>(outer->stop_);
  const auto step = As<ConstInt>(outer->step_);
  if (!stop || !step || step->value_ <= 0 || (!start && (!block || outer->start_ != block || !blocks))) {
    return std::nullopt;
  }
  if (start) {
    block.reset();
  }
  const int64_t lo = start ? start->value_ : blocks->first, hi = start ? start->value_ : blocks->second;
  if (lo < 0 || hi < lo || hi >= stop->value_) {
    return std::nullopt;
  }
  const auto count = 1 + (__int128(stop->value_) - lo - 1) / step->value_;
  if (count > 64 || count != 1 + (__int128(stop->value_) - hi - 1) / step->value_ ||
      __int128(hi) + count * step->value_ > std::numeric_limits<int64_t>::max()) {
    return std::nullopt;
  }
  std::map<const Expr*, ExprPtr> definitions;
  IfStmtPtr arm;
  for (const auto& child : ActiveRowsStatements(outer->body_)) {
    if (const auto assign = As<AssignStmt>(child); assign && !arm) {
      definitions.emplace(assign->var_.get(), assign->value_);
    } else if (const auto branch = As<IfStmt>(child); branch && !arm) {
      arm = branch;
    } else if (!As<YieldStmt>(child)) {
      return std::nullopt;
    }
  }
  if (!arm) {
    return std::nullopt;
  }
  for (const auto& child : ActiveRowsStatements(arm->else_body_.value_or(nullptr))) {
    if (child && !As<YieldStmt>(child)) {
      return std::nullopt;
    }
  }
  const auto condition = As<Lt>(arm->condition_);
  const auto extent = condition ? As<Var>(condition->right_) : nullptr;
  if (!extent || !IsActiveRowsIndex(extent) || !IsActiveRowsIndex(condition->left_) ||
      std::find(owner->params_.begin(), owner->params_.end(), extent) == owner->params_.end()) {
    return std::nullopt;
  }
  const auto definition = definitions.find(condition->left_.get());
  const auto product = As<Mul>(definition == definitions.end() ? condition->left_ : definition->second);
  const auto scale = product ? As<ConstInt>(product->right_) : nullptr;
  if (!scale || !IsActiveRowsIndex(scale) || scale->value_ <= 0 || !IsActiveRowsIndex(product) ||
      product->left_ != outer->loop_var_ ||
      (__int128(hi) + (count - 1) * step->value_) * scale->value_ >= std::numeric_limits<int64_t>::max()) {
    return std::nullopt;
  }
  // This adapter serves nested regions only. Keep the existing straight-line
  // prefix proof and its handling of unrelated activation predicates.
  const auto children = ActiveRowsStatements(arm->then_body_);
  if (std::none_of(children.begin(), children.end(), [](const auto& stmt) { return As<ForStmt>(stmt); })) {
    return std::nullopt;
  }
  return FiniteVecActiveRows{outer, arm,          block,         extent,
                             lo,    step->value_, scale->value_, static_cast<int64_t>(count)};
}

inline bool IsImpliedActiveRowGuard(const FiniteVecActiveRows& rows, const ExprPtr& guard,
                                    const std::map<const Expr*, ExprPtr>& definitions) {
  const auto both = As<And>(guard);
  const auto lower = both ? As<Gt>(both->left_) : nullptr;
  const auto upper = both ? As<Le>(both->right_) : nullptr;
  const auto zero = lower ? As<ConstInt>(lower->right_) : nullptr;
  const auto capacity = upper ? As<ConstInt>(upper->right_) : nullptr;
  if (!lower || !upper || !zero || zero->value_ != 0 || !capacity || capacity->value_ <= 0 ||
      lower->left_ != upper->left_ || !IsActiveRowsIndex(lower->left_)) {
    return false;
  }
  const auto definition = definitions.find(lower->left_.get());
  const auto minimum = definition == definitions.end() ? nullptr : As<Min>(definition->second);
  const auto literal = minimum ? As<ConstInt>(minimum->right_) : nullptr;
  const auto subtract = minimum ? As<Sub>(minimum->left_) : nullptr;
  const auto cut = As<Lt>(rows.arm->condition_);
  return literal && IsActiveRowsIndex(minimum) && IsActiveRowsIndex(literal) &&
         literal->value_ == capacity->value_ && subtract && IsActiveRowsIndex(subtract) &&
         subtract->left_ == rows.extent && subtract->right_ == cut->left_;
}

}  // namespace pypto::ir::sync
#endif  // SRC_IR_TRANSFORMS_UTILS_FINITE_VEC_ACTIVE_ROWS_H_
