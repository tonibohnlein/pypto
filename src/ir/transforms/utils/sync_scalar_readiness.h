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

#ifndef SRC_IR_TRANSFORMS_UTILS_SYNC_SCALAR_READINESS_H_
#define SRC_IR_TRANSFORMS_UTILS_SYNC_SCALAR_READINESS_H_

#include <functional>
#include <set>
#include <unordered_set>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/type.h"

namespace pypto::ir::sync {
// A bounded, total integer or boolean expression over already available SSA values.
inline bool IsSyncPredicateScalar(const ExprPtr& value) {
  const auto type = As<ScalarType>(value->GetType());
  return type && (type->dtype_ == DataType::BOOL || type->dtype_ == DataType::INDEX || type->dtype_.IsInt());
}

template <typename IsReady>
bool MatchReadySyncPredicate(const ExprPtr& value, const IsReady& ready, size_t& remaining,
                             bool defined_value) {
  if (!value || !remaining) {
    return false;
  }
  --remaining;
  if (!IsSyncPredicateScalar(value)) {
    return false;
  }
  if (const auto variable = AsVarLike(value)) {
    return ready(variable);
  }
  if (As<ConstInt>(value) || As<ConstBool>(value)) {
    return true;
  }
  if (const auto negation = As<Not>(value)) {
    return MatchReadySyncPredicate(negation->operand_, ready, remaining, defined_value);
  }
  if (const auto cast = As<Cast>(value)) {
    return MatchReadySyncPredicate(cast->operand_, ready, remaining, defined_value);
  }
  const auto binary = As<BinaryExpr>(value);
  if (!binary) return false;
  const auto divisor = As<ConstInt>(binary->right_);
  const bool fixed_division = (As<FloorDiv>(value) || As<FloorMod>(value)) && divisor && divisor->value_ > 0;
  // Arithmetic in an earlier SSA definition has already executed. Retain
  // inline arithmetic guards and definitions with an unproved divisor.
  const bool ready_arithmetic = defined_value && (As<Add>(value) || As<Sub>(value) || As<Mul>(value) ||
                                                  As<Min>(value) || As<Max>(value) || fixed_division);
  if (!As<Eq>(value) && !As<Ne>(value) && !As<Lt>(value) && !As<Le>(value) && !As<Gt>(value) &&
      !As<Ge>(value) && !As<And>(value) && !As<Or>(value) && !ready_arithmetic) {
    return false;
  }
  return MatchReadySyncPredicate(binary->left_, ready, remaining, defined_value) &&
         MatchReadySyncPredicate(binary->right_, ready, remaining, defined_value);
}

inline bool IsReadySyncPredicate(const ExprPtr& value, const std::set<const Var*>& ready, size_t& remaining,
                                 bool defined_value = false) {
  return MatchReadySyncPredicate(value, [&](const VarPtr& var) { return ready.count(var.get()) != 0; },
                                 remaining, defined_value);
}

// Enumerate operands whose readiness suffices for this non-variable expression.
template <typename Visit>
void VisitSyncScalarOperands(const ExprPtr& current, Visit visit) {
  if (As<ConstInt>(current) || As<ConstFloat>(current) || As<ConstBool>(current)) {
    return;
  } else if (const auto binary = As<BinaryExpr>(current)) {
    visit(binary->left_);
    visit(binary->right_);
  } else if (const auto unary = As<UnaryExpr>(current)) {
    visit(unary->operand_);
  } else if (const auto tuple = As<MakeTuple>(current)) {
    for (const auto& element : tuple->elements_) visit(element);
  } else if (const auto item = As<TupleGetItemExpr>(current)) {
    visit(item->tuple_);
  } else {
    CHECK_SPAN(false, current->span_)
        << "Synchronization: control/metadata expression requires an explicit readiness and visibility "
           "contract (nested calls and scalar memory reads are unavailable)";
  }
}

// Readiness is distinct from a numerical range. Pure original machine
// expressions keep their original semantics; scalar memory reads and nested
// calls need a separate visibility contract and are never admitted here.
inline size_t CheckSyncScalarReadiness(const ExprPtr& expression,
                                       const std::function<bool(const VarPtr&)>& ready) {
  std::unordered_set<const Expr*> visited;
  std::vector<ExprPtr> pending{expression};
  while (!pending.empty()) {
    const auto current = pending.back();
    pending.pop_back();
    CHECK(current) << "Synchronization: missing expression";
    if (!visited.insert(current.get()).second) continue;
    if (const auto variable = AsVarLike(current)) {
      CHECK_SPAN(ready(variable), current->span_)
          << "Synchronization: scalar or descriptor use lacks a ready definition";
    } else {
      VisitSyncScalarOperands(current, [&](const ExprPtr& child) { pending.push_back(child); });
    }
  }
  return visited.size();
}
}  // namespace pypto::ir::sync
#endif  // SRC_IR_TRANSFORMS_UTILS_SYNC_SCALAR_READINESS_H_
