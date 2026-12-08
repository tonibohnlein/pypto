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

#ifndef SRC_IR_TRANSFORMS_UTILS_STRUCTURED_TOKEN_CUTS_H_
#define SRC_IR_TRANSFORMS_UTILS_STRUCTURED_TOKEN_CUTS_H_

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/verifier/verifier.h"
#include "src/ir/transforms/utils/sync_scalar_readiness.h"
#include "src/ir/transforms/utils/sync_transform_common.h"

namespace pypto::ir::sync {

struct TokenCoordinateComparison {
  ObjectKind kind;
  ExprPtr threshold;
};

// Compare the original INDEX SSA induction variable, in either operand
// order. A cast, substitution or similarly named variable proves no identity.
inline std::optional<TokenCoordinateComparison> MatchTokenCoordinateComparison(const ExprPtr& condition,
                                                                                 const VarPtr& iv) {
  const auto comparison = As<BinaryExpr>(condition);
  if (!comparison || (comparison->left_ != iv && comparison->right_ != iv)) {
    return std::nullopt;
  }
  const bool reverse = comparison->right_ == iv;
  const auto threshold = reverse ? comparison->left_ : comparison->right_;
  const auto type = As<ScalarType>(threshold->GetType());
  const auto iv_type = As<ScalarType>(iv->GetType());
  if (!type || !iv_type || iv_type->dtype_ != DataType::INDEX || type->dtype_ != iv_type->dtype_) {
    return std::nullopt;
  }
  switch (condition->GetKind()) {
    case ObjectKind::Eq:
    case ObjectKind::Ne:
      return TokenCoordinateComparison{condition->GetKind(), threshold};
    case ObjectKind::Lt:
      return TokenCoordinateComparison{reverse ? ObjectKind::Gt : ObjectKind::Lt, threshold};
    case ObjectKind::Le:
      return TokenCoordinateComparison{reverse ? ObjectKind::Ge : ObjectKind::Le, threshold};
    case ObjectKind::Gt:
      return TokenCoordinateComparison{reverse ? ObjectKind::Lt : ObjectKind::Gt, threshold};
    case ObjectKind::Ge:
      return TokenCoordinateComparison{reverse ? ObjectKind::Le : ObjectKind::Ge, threshold};
    default:
      return std::nullopt;
  }
}

using TokenVisitInterval = std::pair<int64_t, int64_t>;

inline bool ScalarIndependentTokenWait(const ExprPtr& token, PipeType destination) {
  const auto type = As<SyncTokenType>(token->GetType());
  return type && type->pipe_ != PipeType::S && destination != PipeType::S;
}

// Exact truth set on IV = start + step * visit with positive step, restricted
// to reachable visits. Delta is widened before subtraction by the caller.
// The binders only support contiguous comparison domains.
inline std::optional<TokenVisitInterval> TokenComparisonVisits(ObjectKind comparison, __int128 delta,
                                                                int64_t step, int64_t count) {
  INTERNAL_CHECK(step > 0 && count >= 0) << "Invalid token comparison frame";
  const auto clamp = [count](__int128 visit) {
    return static_cast<int64_t>(std::clamp<__int128>(visit, 0, count));
  };
  const auto first_ge = clamp(-FloorDiv128(-delta, step));
  const auto first_gt = clamp(FloorDiv128(delta, step) + 1);
  switch (comparison) {
    case ObjectKind::Eq:
      return TokenVisitInterval{first_ge, first_gt};
    case ObjectKind::Lt:
      return TokenVisitInterval{0, first_ge};
    case ObjectKind::Le:
      return TokenVisitInterval{0, first_gt};
    case ObjectKind::Gt:
      return TokenVisitInterval{first_gt, count};
    case ObjectKind::Ge:
      return TokenVisitInterval{first_ge, count};
    case ObjectKind::Ne:
      if (first_ge == first_gt) {
        return TokenVisitInterval{0, count};
      }
      if (first_ge == 0) {
        return TokenVisitInterval{first_gt, count};
      }
      if (first_gt == count) {
        return TokenVisitInterval{0, first_ge};
      }
      return std::nullopt;
    default:
      return std::nullopt;
  }
}

// Direct physical commands remain attached to the producer and consumer
// payloads. Independent scalar definitions keep their original payload
// position. Reuse lexical readiness verification before crossing a pure
// scalar definition. Callers still keep S-pipe waits and records in place so
// moving a command cannot change the scalar prefix or expose a late value.
class StructuredTokenReadiness {
 public:
  explicit StructuredTokenReadiness(const FunctionPtr& stripped) : stripped_(stripped) {}

  static bool IsTransparent(const AssignStmtPtr& assignment) {
    constexpr size_t kScalarNodeBudget = 128;
    size_t remaining = kScalarNodeBudget;
    return IsSyncPredicateScalar(assignment->var_) &&
           MatchReadySyncPredicate(assignment->value_, [](const VarPtr&) { return true; }, remaining, true);
  }

  void RequireReady() {
    if (!verified_) {
      auto program =
          std::make_shared<Program>(std::vector<FunctionPtr>{stripped_}, stripped_->name_, stripped_->span_);
      std::vector<Diagnostic> diagnostics;
      CreateLexicalUseAfterDefPropertyVerifier()->Verify(program, diagnostics);
      for (const auto& diagnostic : diagnostics) {
        CHECK_SPAN(diagnostic.severity != DiagnosticSeverity::Error, diagnostic.span)
            << "Structured token cut crosses an unready scalar definition: " << diagnostic.message;
      }
      verified_ = true;
    }
  }

 private:
  FunctionPtr stripped_;
  bool verified_ = false;
};

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_STRUCTURED_TOKEN_CUTS_H_
