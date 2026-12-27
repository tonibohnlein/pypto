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

#include "pypto/ir/transforms/utils/transform_utils.h"

#include <functional>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/backend/common/layout_implementation.h"
#include "pypto/core/logging.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/layout_access.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/type_inference.h"

namespace pypto::ir::transform_utils {

namespace {

StmtPtr AppendInScope(const StmtPtr& body, const std::vector<StmtPtr>& stmts) {
  auto children = FlattenToStmts(body);
  if (!children.empty()) {
    auto& last = children.back();
    if (auto scope = As<RuntimeScopeStmt>(last)) {
      auto copy = MutableCopy(scope);
      copy->body_ = AppendInScope(scope->body_, stmts);
      last = copy;
      return SeqStmts::Flatten(children, body->span_);
    }
    if (auto scope = As<SplitAivScopeStmt>(last)) {
      auto copy = MutableCopy(scope);
      copy->body_ = AppendInScope(scope->body_, stmts);
      last = copy;
      return SeqStmts::Flatten(children, body->span_);
    }
  }
  children.insert(children.end(), stmts.begin(), stmts.end());
  return SeqStmts::Flatten(children, body->span_);
}

/// Seeds IRMutator::var_remap_ from the user-supplied substitution map; the
/// base mutator's type-aware visitors do the rest.
template <typename ValueT>
class SubstituteMutator : public IRMutator {
 public:
  explicit SubstituteMutator(const std::unordered_map<const Var*, ValueT>& var_map) {
    for (const auto& [k, v] : var_map) {
      var_remap_[k] = v;
    }
  }

 protected:
  ExprPtr VisitExpr_(const CallPtr& op) override {
    auto rewritten = As<Call>(IRMutator::VisitExpr_(op));
    auto kwargs = rewritten->kwargs_;
    bool changed = false;
    for (auto& [key, value] : kwargs) {
      auto mapped = MapAttrExprs(value, [this](const ExprPtr& expr) { return VisitExpr(expr); });
      if (mapped) {
        value = std::move(*mapped);
        changed = true;
      }
    }
    if (!changed) return rewritten;
    auto result = MutableCopy(rewritten);
    result->kwargs_ = std::move(kwargs);
    return result;
  }
};

class CallLikeFinder : public IRVisitor {
 public:
  bool found = false;

 private:
  // Finding the outer call is sufficient; its arguments cannot change the answer.
  void VisitExpr_(const CallPtr&) override { found = true; }
  void VisitExpr_(const SubmitPtr&) override { found = true; }
};

}  // namespace

ControlFlowBodyPtr AppendInTrailingScope(const ControlFlowBodyPtr& body, const std::vector<StmtPtr>& stmts) {
  if (stmts.empty()) return body;
  return body->WithStmts(EnsureFlatSeqStmts(AppendInScope(body->stmts_, stmts)));
}

bool ExprContainsCallLike(const ExprPtr& expr) {
  if (!expr) return false;
  CallLikeFinder finder;
  finder.VisitExpr(expr);
  return finder.found;
}

// Var* → VarPtr
ExprPtr Substitute(const ExprPtr& expr, const std::unordered_map<const Var*, VarPtr>& var_map) {
  SubstituteMutator<VarPtr> mutator(var_map);
  return mutator.VisitExpr(expr);
}
StmtPtr Substitute(const StmtPtr& body, const std::unordered_map<const Var*, VarPtr>& var_map) {
  SubstituteMutator<VarPtr> mutator(var_map);
  return mutator.VisitStmt(body);
}
ControlFlowBodyPtr Substitute(const ControlFlowBodyPtr& body,
                              const std::unordered_map<const Var*, VarPtr>& var_map) {
  SubstituteMutator<VarPtr> mutator(var_map);
  return mutator.VisitControlFlowBody(body);
}

// Var* → ExprPtr
ExprPtr Substitute(const ExprPtr& expr, const std::unordered_map<const Var*, ExprPtr>& var_map) {
  SubstituteMutator<ExprPtr> mutator(var_map);
  return mutator.VisitExpr(expr);
}
StmtPtr Substitute(const StmtPtr& body, const std::unordered_map<const Var*, ExprPtr>& var_map) {
  SubstituteMutator<ExprPtr> mutator(var_map);
  return mutator.VisitStmt(body);
}
ControlFlowBodyPtr Substitute(const ControlFlowBodyPtr& body,
                              const std::unordered_map<const Var*, ExprPtr>& var_map) {
  SubstituteMutator<ExprPtr> mutator(var_map);
  return mutator.VisitControlFlowBody(body);
}

CallPtr CarryPhysicalResultLayout(const CallPtr& original, const CallPtr& rebuilt) {
  const auto* entry = LookupOpEntry(original->op_);
  if (!entry || !entry->GetLogicalAccess() || entry->GetOutputReusesInputArg() ||
      original->args_.size() != rebuilt->args_.size()) {
    return rebuilt;
  }
  const auto& access = *entry->GetLogicalAccess();
  const bool pointwise = std::holds_alternative<PointwiseAccess>(access);
  const bool transfer = std::holds_alternative<TransferAccess>(access) && rebuilt->args_.size() == 1;
  if (!pointwise && !transfer) return rebuilt;
  const auto compatible_space = [](const TileType& lhs, const TileType& rhs) {
    return !lhs.memory_space_ || !rhs.memory_space_ || lhs.memory_space_ == rhs.memory_space_;
  };
  for (size_t i = 0; i < original->args_.size(); ++i) {
    const auto& before = original->args_[i];
    const auto& after = rebuilt->args_[i];
    if (before == after) continue;
    const auto lhs = As<TileType>(before->GetType());
    const auto rhs = As<TileType>(after->GetType());
    if (!lhs && !rhs) continue;
    if (!lhs || !rhs || lhs->dtype_ != rhs->dtype_ || !compatible_space(*lhs, *rhs) ||
        !ValidExtentsEqual(lhs->shape_, rhs->shape_) ||
        tile_view_semantics::GetEffectiveTileView(*lhs) != tile_view_semantics::GetEffectiveTileView(*rhs)) {
      return rebuilt;
    }
  }
  const auto before = As<TileType>(original->GetType());
  const auto after = As<TileType>(rebuilt->GetType());
  if (!before || !after || !before->tile_view_ || before->dtype_ != after->dtype_ ||
      !compatible_space(*before, *after) || !ValidExtentsEqual(before->shape_, after->shape_) ||
      (after->memref_ && (!before->memref_ || !structural_equal(*before->memref_, *after->memref_)))) {
    return rebuilt;
  }
  auto inferred = tile_view_semantics::GetEffectiveTileView(*after);
  const auto authored = tile_view_semantics::GetEffectiveTileView(*before);
  if (authored.blayout != TileLayout::col_major || authored.slayout != TileLayout::row_major ||
      !ValidExtentsEqual(authored.valid_shape, inferred.valid_shape) || authored == inferred ||
      authored.stride != inferred.stride || authored.start_offset != inferred.start_offset ||
      authored.pad != inferred.pad) {
    return rebuilt;
  }
  if (pointwise) {
    const auto* context = PassContext::Current();
    const auto* target = context ? context->TryGetBackend() : nullptr;
    if (!target && backend::BackendConfig::IsConfigured()) target = PassContext::CurrentBackend();
    const auto* implementation = target ? target->GetExtension<backend::LayoutImplementation>() : nullptr;
    if (!implementation || !implementation->HasAuthoredResultBinding ||
        !implementation->HasAuthoredResultBinding(original)) {
      return rebuilt;
    }
  }
  if (transfer) {
    const auto source = As<TileType>(rebuilt->args_.front()->GetType());
    // The typed destination specifies a pitch on the ordinary Vec-to-Vec
    // move. Its other addressing fields must be deduced from the call.
    auto expected = inferred;
    expected.compact = authored.compact;
    if (!source || (source->memory_space_ && source->memory_space_ != MemorySpace::Vec) ||
        before->memory_space_ != MemorySpace::Vec || expected != authored) {
      return rebuilt;
    }
  }
  // Preserve physical addressing independently of allocation ownership.
  // The defining assignment carries its binding through its storage remap.
  inferred.blayout = authored.blayout;
  inferred.slayout = authored.slayout;
  inferred.fractal = authored.fractal;
  inferred.compact = authored.compact;
  auto type = std::make_shared<TileType>(after->shape_, after->dtype_, after->memref_, inferred,
                                         after->memory_space_ ? after->memory_space_ : before->memory_space_);
  return std::make_shared<Call>(rebuilt->op_, rebuilt->args_, rebuilt->kwargs_, rebuilt->attrs_, type,
                                rebuilt->span_);
}

CallPtr RebuildRegisteredCall(const CallPtr& original, const std::vector<ExprPtr>& rewritten_args,
                              const std::function<ExprPtr(const ExprPtr&)>& remap_expr) {
  INTERNAL_CHECK(original) << "Internal error: rebuilding an operator requires an original Call";
  auto& registry = OpRegistry::GetInstance();
  INTERNAL_CHECK_SPAN(original->op_ && !As<GlobalVar>(original->op_) &&
                          registry.IsRegistered(original->op_->name_) &&
                          !registry.GetEntry(original->op_->name_).RequiresExplicitType() && remap_expr,
                      original->span_)
      << "Internal error: registered-call rebuilding requires a type-deducible operator and remapper";
  auto remap_fields = [&](const auto& fields) {
    auto updated = fields;
    for (auto& [key, value] : updated) {
      if (auto mapped = MapAttrExprs(value, remap_expr)) value = std::move(*mapped);
    }
    return updated;
  };
  auto kwargs = remap_fields(original->kwargs_);
  auto attrs = remap_fields(original->attrs_);
  auto deduced = registry.Create(original->op_->name_, rewritten_args, kwargs, original->span_);
  return CarryPhysicalResultLayout(original, PreserveCallAttrs(attrs, deduced));
}

// ---------------------------------------------------------------------------
// CollectDefVars
// ---------------------------------------------------------------------------

void CollectDefVars(const StmtPtr& stmt, std::vector<VarPtr>& result) {
  if (!stmt) return;

  auto kind = stmt->GetKind();
  switch (kind) {
    case ObjectKind::AssignStmt: {
      auto assign = std::static_pointer_cast<const AssignStmt>(stmt);
      result.push_back(assign->var_);
      break;
    }
    case ObjectKind::SeqStmts: {
      auto seq = std::static_pointer_cast<const SeqStmts>(stmt);
      for (const auto& s : seq->stmts_) {
        CollectDefVars(s, result);
      }
      break;
    }
    case ObjectKind::ForStmt: {
      auto for_stmt = std::static_pointer_cast<const ForStmt>(stmt);
      CollectDefVars(for_stmt->body_->stmts_, result);
      break;
    }
    case ObjectKind::WhileStmt: {
      auto while_stmt = std::static_pointer_cast<const WhileStmt>(stmt);
      CollectDefVars(while_stmt->body_->stmts_, result);
      break;
    }
    case ObjectKind::IfStmt: {
      auto if_stmt = std::static_pointer_cast<const IfStmt>(stmt);
      CollectDefVars(if_stmt->then_body_->stmts_, result);
      if (if_stmt->HasElse()) {
        CollectDefVars(if_stmt->else_body_->stmts_, result);
      }
      break;
    }
    case ObjectKind::InCoreScopeStmt:
    case ObjectKind::ClusterScopeStmt:
    case ObjectKind::HierarchyScopeStmt:
    case ObjectKind::SpmdScopeStmt:
    case ObjectKind::SplitAivScopeStmt:
    case ObjectKind::RegScopeStmt:
    case ObjectKind::GraphScopeStmt: {
      auto scope = std::static_pointer_cast<const ScopeStmt>(stmt);
      CollectDefVars(scope->body_, result);
      break;
    }
    default:
      // ReturnStmt, EvalStmt, BreakStmt, ContinueStmt — no DEFs
      break;
  }
}

}  // namespace pypto::ir::transform_utils
