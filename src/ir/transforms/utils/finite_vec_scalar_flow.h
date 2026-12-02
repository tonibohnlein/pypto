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

#ifndef SRC_IR_TRANSFORMS_UTILS_FINITE_VEC_SCALAR_FLOW_H_
#define SRC_IR_TRANSFORMS_UTILS_FINITE_VEC_SCALAR_FLOW_H_

#include <map>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/arith/const_fold.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/stmt.h"

namespace pypto::ir::sync {

using FiniteScalarFacts = std::map<const Expr*, ExprPtr>;
inline constexpr int64_t kFiniteScalarScanVisits = 1024;

// Interpret source integer control only when every operand is known. Buffer
// scalar reads are issue sites; their values are intentionally opaque here.
inline ExprPtr FoldFiniteScalarValue(const ExprPtr& expr, const FiniteScalarFacts& facts, size_t& work,
                                     size_t depth) {
  CHECK(depth < 64 && ++work <= 512) << "Finite scalar expression exceeds its proof budget";
  if (!expr) return nullptr;
  if (const auto integer = As<ConstInt>(expr)) {
    return arith::TryConstFoldCast(integer, integer->dtype()) ? expr : nullptr;
  }
  if (As<ConstBool>(expr)) return expr;
  if (const auto known = facts.find(expr.get()); known != facts.end()) return known->second;
  if (const auto cast = As<Cast>(expr)) {
    const auto value = FoldFiniteScalarValue(cast->operand_, facts, work, depth + 1);
    return value ? arith::TryConstFoldCast(value, GetScalarDtype(expr)) : nullptr;
  }
  if (const auto negation = As<Not>(expr)) {
    const auto value = As<ConstBool>(FoldFiniteScalarValue(negation->operand_, facts, work, depth + 1));
    return value ? std::make_shared<ConstBool>(!value->value_, expr->span_) : nullptr;
  }
  const auto binary = As<BinaryExpr>(expr);
  if (!binary) return nullptr;
  const auto kind = expr->GetKind();
  if (!As<Add>(expr) && !As<Sub>(expr) && !As<Mul>(expr) && !As<Min>(expr) && !As<Max>(expr) &&
      !As<FloorDiv>(expr) && !As<FloorMod>(expr) && !As<Eq>(expr) && !As<Ne>(expr) && !As<Lt>(expr) &&
      !As<Le>(expr) && !As<Gt>(expr) && !As<Ge>(expr) && !As<And>(expr) && !As<Or>(expr))
    return nullptr;
  const auto lhs = FoldFiniteScalarValue(binary->left_, facts, work, depth + 1);
  const auto rhs = FoldFiniteScalarValue(binary->right_, facts, work, depth + 1);
  if (!lhs || !rhs || GetScalarDtype(lhs) != GetScalarDtype(rhs)) return nullptr;
  if (As<FloorDiv>(expr) || As<FloorMod>(expr)) {
    const auto divisor = As<ConstInt>(rhs);
    if (!divisor || divisor->value_ <= 0) return nullptr;
  }
  const auto dtype = GetScalarDtype(expr);
  const auto value = arith::TryConstFoldBinary(kind, lhs, rhs, dtype);
  if (const auto integer = As<ConstInt>(value)) return arith::TryConstFoldCast(integer, dtype);
  return value;
}

inline ExprPtr FiniteScalarValue(const ExprPtr& expr, const FiniteScalarFacts& facts) {
  size_t work = 0;
  return FoldFiniteScalarValue(expr, facts, work, 0);
}

inline bool IsFiniteScalarValueRegion(const StmtPtr& stmt, size_t depth = 0) {
  if (!stmt) return true;
  if (depth >= 64) return false;
  if (const auto seq = As<SeqStmts>(stmt)) {
    if (seq->stmts_.size() > 512) return false;
    for (const auto& child : seq->stmts_) {
      if (!IsFiniteScalarValueRegion(child, depth + 1)) return false;
    }
    return true;
  }
  if (const auto assign = As<AssignStmt>(stmt)) {
    return As<ScalarType>(assign->var_->GetType()) && !As<Call>(assign->value_);
  }
  if (const auto branch = As<IfStmt>(stmt)) {
    return IsFiniteScalarValueRegion(branch->then_body_, depth + 1) &&
           IsFiniteScalarValueRegion(branch->else_body_.value_or(nullptr), depth + 1);
  }
  return As<YieldStmt>(stmt) != nullptr;
}

inline void AssignFiniteScalarResults(const std::vector<VarPtr>& results, const std::vector<ExprPtr>& values,
                                      FiniteScalarFacts& facts) {
  CHECK(results.size() == values.size()) << "Finite scalar flow result arity mismatch";
  for (size_t i = 0; i < values.size(); ++i) facts[results[i].get()] = values[i];
}

inline std::vector<ExprPtr> JoinFiniteScalarValues(std::vector<ExprPtr> lhs,
                                                   const std::vector<ExprPtr>& rhs) {
  CHECK(lhs.size() == rhs.size()) << "Finite scalar value-only arm result arity mismatch";
  for (size_t i = 0; i < lhs.size(); ++i) {
    const auto ai = As<ConstInt>(lhs[i]), bi = As<ConstInt>(rhs[i]);
    const auto ab = As<ConstBool>(lhs[i]), bb = As<ConstBool>(rhs[i]);
    if (!((ai && bi && ai->value_ == bi->value_ && ai->dtype() == bi->dtype()) ||
          (ab && bb && ab->value_ == bb->value_)))
      lhs[i].reset();
  }
  return lhs;
}

}  // namespace pypto::ir::sync
#endif  // SRC_IR_TRANSFORMS_UTILS_FINITE_VEC_SCALAR_FLOW_H_
