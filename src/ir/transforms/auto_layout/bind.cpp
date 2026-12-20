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

#include "src/ir/transforms/auto_layout/bind.h"

#include <any>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "pypto/core/error.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/deep_clone_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/type_inference.h"

namespace pypto::ir::auto_layout {
namespace {

bool SameLogicalTile(const TileTypePtr& expected, const TileTypePtr& actual) {
  return expected && actual && expected->dtype_ == actual->dtype_ &&
         expected->memory_space_ == actual->memory_space_ &&
         ValidExtentsEqual(expected->shape_, actual->shape_) &&
         ValidExtentsEqual(GetValidShape(expected), GetValidShape(actual));
}

class PrototypeBody : public IRVisitor {
 public:
  explicit PrototypeBody(const FunctionPtr& vf) : destination_(vf->params_.back().get()) {
    for (const auto& param : vf->params_) {
      if (!visible_.insert(param.get()).second) valid = false;
      var_collectors::VisitTypeExprFields(*this, param->GetType());
    }
  }

  bool valid = true;
  bool writes_destination = false;

  void VisitStmt(const StmtPtr& stmt) override {
    if (As<SeqStmts>(stmt) || As<AssignStmt>(stmt) || As<ForStmt>(stmt)) {
      IRVisitor::VisitStmt(stmt);
    } else {
      valid = false;
    }
  }

 protected:
  void VisitExpr_(const VarPtr& var) override {
    if (!visible_.count(var.get())) valid = false;
  }
  void VisitExpr_(const IterArgPtr&) override { valid = false; }

  void VisitStmt_(const AssignStmtPtr& stmt) override {
    VisitExpr(stmt->value_);
    var_collectors::VisitTypeExprFields(*this, stmt->var_->GetType());
    if (!structural_equal(stmt->var_->GetType(), stmt->value_->GetType())) valid = false;
    if (auto tile = As<TileType>(stmt->var_->GetType()); tile && tile->memref_) valid = false;
    if (!visible_.insert(stmt->var_.get()).second) valid = false;
    locals_.push_back(stmt->var_.get());
  }

  void VisitStmt_(const ForStmtPtr& loop) override {
    if (loop->hardware_loop_policy_ != HardwareLoopPolicy::Require || loop->kind_ != ForKind::Sequential ||
        !loop->attrs_.empty() || !loop->iter_args_.empty() || !loop->return_vars_.empty() ||
        !loop->body_->yield_values_.empty()) {
      valid = false;
      return;
    }
    VisitExpr(loop->start_);
    VisitExpr(loop->stop_);
    VisitExpr(loop->step_);
    const auto scope = locals_.size();
    if (!visible_.insert(loop->loop_var_.get()).second) valid = false;
    locals_.push_back(loop->loop_var_.get());
    VisitStmt(loop->body_->stmts_);
    while (locals_.size() > scope) {
      visible_.erase(locals_.back());
      locals_.pop_back();
    }
  }

  void VisitExpr_(const CallPtr& call) override {
    const auto* entry = LookupOpEntry(call->op_);
    if (!entry || entry->GetOpCategory() != "RegOp" || !entry->GetRegSpec()) {
      valid = false;
      return;
    }
    const auto inferred =
        OpRegistry::GetInstance().Create(call->op_->name_, call->args_, call->kwargs_, call->span_);
    if (!structural_equal(inferred->GetType(), call->GetType())) valid = false;
    for (size_t i = 0; i < call->args_.size(); ++i) {
      const auto& arg = call->args_[i];
      if (!As<TileType>(arg->GetType())) continue;
      const auto effect = entry->GetArgEffect(i, call->kwargs_);
      const bool destination = AsVarLike(arg).get() == destination_;
      valid &= destination ? effect == ArgEffect::Write : effect == ArgEffect::Read;
      writes_destination |= destination && effect == ArgEffect::Write;
    }
    IRVisitor::VisitExpr_(call);
  }

 private:
  const Var* destination_;
  std::unordered_set<const Var*> visible_;
  std::vector<const Var*> locals_;
};

}  // namespace

bool ValidateDirectPointwise(const backend::layout::Work& action, const CallPtr& original,
                             const VarPtr& original_result) {
  using backend::layout::Lowering;
  using backend::layout::WorkKind;
  const auto& vf = action.vf;
  if (!vf || !original || !original_result || action.kind != WorkKind::Pointwise ||
      action.lowering != Lowering::Explicit || action.argument || action.execution_layout ||
      !action.scalar_op || vf->func_type_ != FunctionType::VF || vf->level_ || vf->role_ ||
      vf->requires_runtime_binding_ || !vf->attrs_.empty() ||
      vf->params_.size() != original->args_.size() + 1 ||
      vf->param_directions_.size() != vf->params_.size() || vf->return_types_.size() != 1 ||
      vf->param_directions_.back() != ParamDirection::InOut) {
    return false;
  }
  const auto result = As<TileType>(original_result->GetType());
  const auto dst = As<TileType>(vf->params_.back()->GetType());
  if (!SameLogicalTile(result, dst) || result->memref_ || dst->memref_ ||
      !structural_equal(dst, vf->return_types_.front())) {
    return false;
  }
  for (size_t i = 0; i < original->args_.size(); ++i) {
    const auto formal = As<TileType>(vf->params_[i]->GetType());
    const auto actual = As<TileType>(original->args_[i]->GetType());
    if (vf->param_directions_[i] != ParamDirection::In || !SameLogicalTile(formal, actual) ||
        formal->memref_ || actual->memref_ ||
        tile_view_semantics::GetEffectiveTileView(*formal) !=
            tile_view_semantics::GetEffectiveTileView(*actual)) {
      return false;
    }
  }
  const auto body = As<SeqStmts>(vf->body_);
  if (!body || body->stmts_.size() != 2 || !As<ReturnStmt>(body->stmts_.back())) return false;
  const auto scope = As<RegScopeStmt>(body->stmts_.front());
  if (!scope || !scope->attrs_.empty()) return false;
  const auto ret = As<ReturnStmt>(body->stmts_.back());
  if (ret->value_.size() != 1 || ret->value_[0] != vf->params_.back()) return false;

  try {
    PrototypeBody verifier(vf);
    verifier.VisitStmt(scope->body_);
    const auto lineage = return_lineage::ReturnedParamIndices(vf, nullptr);
    return verifier.valid && verifier.writes_destination && lineage.size() == 1 &&
           lineage[0] == original->args_.size();
  } catch (const ValueError&) {
    return false;
  } catch (const TypeError&) {
    return false;
  }
}

std::optional<BoundDirectPointwise> BindDirectPointwise(const backend::layout::Work& action,
                                                        const CallPtr& original,
                                                        const VarPtr& original_result,
                                                        const std::string& helper_name,
                                                        const std::string& destination_name) {
  if (!ValidateDirectPointwise(action, original, original_result)) return std::nullopt;
  const auto helper = MutableCopy(action.vf);
  helper->name_ = helper_name;
  std::unordered_map<const Var*, ExprPtr> formals;
  for (auto& param : helper->params_) {
    auto fresh = std::make_shared<Var>(param->name_hint_, param->GetType(), param->span_);
    formals.emplace(param.get(), fresh);
    param = std::move(fresh);
  }
  helper->body_ = DeepClone(helper->body_, formals).cloned_body;
  const auto type = As<TileType>(helper->return_types_.front());
  const auto span = original->span_;
  const auto destination = std::make_shared<Var>(destination_name, type, span);
  auto create = std::make_shared<Call>(OpRegistry::GetInstance().GetOp("tile.create"),
                                       std::vector<ExprPtr>{std::make_shared<MakeTuple>(type->shape_, span)},
                                       std::vector<std::pair<std::string, std::any>>{
                                           {"target_memory", MemorySpace::Vec}, {"dtype", type->dtype_}},
                                       type, span);
  auto args = original->args_;
  args.push_back(destination);
  auto call =
      std::make_shared<Call>(std::make_shared<GlobalVar>(helper_name), std::move(args),
                             std::vector<std::pair<std::string, std::any>>{}, original->attrs_, type, span);
  const auto result = std::make_shared<Var>(original_result->name_hint_, type, original_result->span_);
  return BoundDirectPointwise{helper,
                              result,
                              {std::make_shared<AssignStmt>(destination, std::move(create), span),
                               std::make_shared<AssignStmt>(result, std::move(call), span)}};
}

}  // namespace pypto::ir::auto_layout
