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

#ifndef SRC_IR_TRANSFORMS_UTILS_FINITE_VEC_REPEATED_REGION_H_
#define SRC_IR_TRANSFORMS_UTILS_FINITE_VEC_REPEATED_REGION_H_

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "src/ir/transforms/utils/finite_vec_active_rows.h"
#include "src/ir/transforms/utils/sync_coordinate_eval.h"

namespace pypto::ir::sync {

// The mask arms have no payload outside their shared then path. Each original
// work coordinate either issues the complete payload recipe or remains idle.
struct FiniteVecRepeatedRegion {
  ForStmtPtr loop;
  VarPtr block;
  std::pair<int64_t, int64_t> workers;
  std::vector<IfStmtPtr> masks;
  int64_t stop;
  int64_t step;
  int64_t Count(int64_t worker) const { return 1 + (stop - worker - 1) / step; }
  int64_t Coordinate(int64_t worker, int64_t visit) const { return worker + visit * step; }
};

inline std::optional<FiniteVecRepeatedRegion> RecognizeFiniteVecRepeatedRegion(
    const FunctionPtr& owner, std::optional<std::pair<int64_t, int64_t>> workers) {
  VarPtr block;
  ForStmtPtr loop;
  for (const auto& statement : ActiveRowsStatements(owner->body_)) {
    if (const auto assign = As<AssignStmt>(statement); assign && !loop) {
      if (IsOp(As<Call>(assign->value_), "buffer.get_block_idx")) {
        if (block) return std::nullopt;
        block = assign->var_;
      }
    } else if (const auto frame = As<ForStmt>(statement); frame && !loop) {
      loop = frame;
    } else if (!As<ReturnStmt>(statement)) {
      return std::nullopt;
    }
  }
  if (!loop || !workers || !block || loop->start_ != block || workers->first < 0 ||
      workers->second < workers->first || workers->second - workers->first >= 64) {
    return std::nullopt;
  }
  const auto stop = As<ConstInt>(loop->stop_), step = As<ConstInt>(loop->step_);
  if (!stop || !step || step->value_ <= 0 || workers->second >= stop->value_) {
    return std::nullopt;
  }
  FiniteVecRepeatedRegion result{loop, block, *workers, {}, stop->value_, step->value_};
  if (result.Count(workers->first) > 64 ||
      __int128(workers->second) + __int128(result.Count(workers->first)) * result.step >
          std::numeric_limits<int64_t>::max()) {
    return std::nullopt;
  }
  auto inactive = [](const StmtPtr& statement) {
    const auto children = ActiveRowsStatements(statement);
    return std::all_of(children.begin(), children.end(),
                       [](const auto& stmt) { return !stmt || As<YieldStmt>(stmt); });
  };
  auto body = loop->body_;
  while (result.masks.size() < 4) {
    IfStmtPtr arm;
    for (const auto& child : ActiveRowsStatements(body)) {
      if (As<YieldStmt>(child)) continue;
      if (const auto assign = As<AssignStmt>(child);
          !arm && assign && !As<SyncTokenType>(assign->var_->GetType())) {
        continue;
      }
      const auto candidate = As<IfStmt>(child);
      if (arm || !candidate || !inactive(candidate->else_body_.value_or(nullptr))) {
        arm.reset();
        break;
      }
      arm = candidate;
    }
    if (!arm) break;
    result.masks.push_back(arm);
    body = arm->then_body_;
  }
  return result.masks.size() >= 2 ? std::optional<FiniteVecRepeatedRegion>(result) : std::nullopt;
}

inline ExprPtr RepeatedRegionMode(const FunctionPtr& owner, const ExprPtr& condition,
                                  const std::map<const Expr*, ExprPtr>& definitions) {
  const auto equality = As<Eq>(condition);
  if (!equality || !As<ConstInt>(equality->right_)) return nullptr;
  auto scalar = equality->left_;
  for (auto found = definitions.find(scalar.get()); found != definitions.end();
       found = definitions.find(scalar.get())) {
    scalar = found->second;
  }
  if (!IsActiveRowsIndex(scalar) ||
      std::find(owner->params_.begin(), owner->params_.end(), scalar) == owner->params_.end()) {
    return nullptr;
  }
  return std::make_shared<Eq>(scalar, equality->right_, DataType::BOOL, condition->span_);
}

// Fold the original INDEX expression at a bounded worker and visit. A row
// proof rejects dynamic parameters, unavailable SSA, and every intermediate
// result outside its source integer representation.
class FiniteVecCoordinateFold {
 public:
  FiniteVecCoordinateFold(const std::map<const Expr*, ExprPtr>& definitions, const VarPtr& worker,
                          const VarPtr& induction, int64_t block, int64_t value)
      : definitions_(definitions) {
    cache_.emplace(worker.get(), std::make_shared<ConstInt>(block, DataType::INDEX, worker->span_));
    cache_.emplace(induction.get(), std::make_shared<ConstInt>(value, DataType::INDEX, induction->span_));
  }

  std::optional<int64_t> At(const ExprPtr& expr) {
    const auto integer = As<ConstInt>(Fold(expr));
    return integer ? std::optional<int64_t>(integer->value_) : std::nullopt;
  }

 private:
  const std::map<const Expr*, ExprPtr>& definitions_;
  std::map<const Expr*, ExprPtr> cache_;
  size_t work_ = 0;

  ExprPtr Fold(const ExprPtr& expr) {
    if (!expr || ++work_ > 8192) return nullptr;
    if (const auto found = cache_.find(expr.get()); found != cache_.end()) return found->second;
    ExprPtr value;
    if (const auto definition = definitions_.find(expr.get()); definition != definitions_.end()) {
      value = Fold(definition->second);
    } else if (!As<Var>(expr)) {
      value = FoldCoordinate(expr, [this](const auto& operand) { return Fold(operand); });
    }
    cache_.emplace(expr.get(), value);
    return value;
  }
};

}  // namespace pypto::ir::sync
#endif  // SRC_IR_TRANSFORMS_UTILS_FINITE_VEC_REPEATED_REGION_H_
