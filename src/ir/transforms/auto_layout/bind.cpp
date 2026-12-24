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

#include <algorithm>
#include <any>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>

#include "pypto/core/error.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/deep_clone_utils.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/type_inference.h"

namespace pypto::ir::auto_layout {
namespace {

using backend::layout::Lowering;
using backend::layout::Representation;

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

bool ValidateTypedCall(const CallPtr& prototype, const TileTypePtr& source, const TileTypePtr& target);

bool ValidateRetainedTemplate(const CallPtr& prototype, const CallPtr& original, const VarPtr& result) {
  if (original->args_.size() != 1 || prototype->args_ != original->args_ || !original->args_.front() ||
      prototype->attrs_.size() != original->attrs_.size() + 1) {
    return false;
  }
  const auto& marker = prototype->attrs_.back();
  const auto* enabled = std::any_cast<bool>(&marker.second);
  if (marker.first != backend::layout::kAttrRetainedLayoutHint || !enabled || !*enabled ||
      original->HasAttr(marker.first)) {
    return false;
  }
  // Removing the backend's marker must recover the original typed call.
  // The source must remain the same SSA value even after other rewrites.
  auto unmarked = MutableCopy(prototype);
  unmarked->attrs_.pop_back();
  try {
    return structural_equal(prototype->GetType(), result->GetType()) &&
           structural_equal(unmarked, original) &&
           ValidateTypedCall(prototype, As<TileType>(original->args_.front()->GetType()),
                             As<TileType>(result->GetType()));
  } catch (const StructuralComparisonUnsupported&) {
    return false;
  }
}

}  // namespace

bool HasLayout(const TypePtr& type, const Representation& layout) {
  const auto tile = As<TileType>(type);
  if (!tile || tile->memory_space_ != layout.space) return false;
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  return view.blayout == layout.block && view.slayout == layout.scatter && view.fractal == layout.fractal &&
         view.pad == layout.pad && view.compact == layout.compact && layout.pitch_bytes == 0;
}

std::optional<OperationBinding> CheckOperationBinding(const backend::layout::Recipe& recipe,
                                                      const CallPtr& original, const VarPtr& result,
                                                      const SiteAccess& access) {
  if (!original || !result || recipe.actions.size() != 1 || !recipe.temporaries ||
      !recipe.proves_valid_access) {
    return std::nullopt;
  }
  const auto& action = recipe.actions.front();
  if (action.argument || action.execution_layout) return std::nullopt;
  const auto alias = recipe.output.alias_argument;
  if (action.lowering == Lowering::KeepOriginal) {
    if (action.vf || action.original_call || alias ||
        std::any_of(recipe.temporaries->begin(), recipe.temporaries->end(),
                    [](const auto& temporary) { return temporary.adapted_argument.has_value(); })) {
      return std::nullopt;
    }
    if (action.call_template && (!recipe.temporaries->empty() || action.scalar_op ||
                                 !ValidateRetainedTemplate(action.call_template, original, result))) {
      return std::nullopt;
    }
    return OperationBinding::RetainedCall;
  }
  if (!recipe.temporaries->empty() || recipe.output.borrowed || action.borrowed_receipt) {
    return std::nullopt;
  }
  if (alias) {
    if (action.vf || action.scalar_op || action.original_call || *alias >= original->args_.size())
      return std::nullopt;
    if (action.call_template && *alias == 0) {
      return OperationBinding::TypedView;
    }
    if (action.call_template || !std::holds_alternative<TransferSiteAccess>(access) ||
        !structural_equal(original->args_[*alias]->GetType(), result->GetType())) {
      return std::nullopt;
    }
    return OperationBinding::Alias;
  }
  if (action.vf && !action.call_template) return OperationBinding::DestinationWriter;
  return std::nullopt;
}

bool RetainsResultStorage(const backend::layout::Recipe& ordinary, const backend::layout::Recipe& candidate) {
  return ordinary.output == candidate.output &&
         ordinary.actions.back().borrowed_receipt == candidate.actions.back().borrowed_receipt;
}

CallPtr BindTypedView(const CallPtr& prototype, const ExprPtr& source, const VarPtr& result,
                      const SiteAccess& access) {
  if (!prototype || prototype->args_.size() != 1 || !prototype->args_.front() || !source ||
      !prototype->attrs_.empty() || !prototype->kwargs_.empty()) {
    return nullptr;
  }
  const auto* entry = LookupOpEntry(prototype->op_);
  if (!entry || !entry->OutputMemoryInheritsInput() || !entry->IsInplaceSafe() ||
      entry->GetExecutionMemoryAccessEvidence() != ExecutionMemoryAccessEvidence::NoAccess ||
      entry->GetArgEffect(0, prototype->kwargs_) != ArgEffect::Read) {
    return nullptr;
  }
  const auto type = As<TileType>(prototype->GetType());
  if (!SameLogicalTile(As<TileType>(result->GetType()), type) ||
      !ProvesTypedView(access, As<TileType>(source->GetType()), type)) {
    return nullptr;
  }
  try {
    auto inferred = OpRegistry::GetInstance().Create(prototype->op_->name_, {source}, {}, prototype->span_);
    return structural_equal(type, inferred->GetType()) ? inferred : nullptr;
  } catch (const ValueError&) {
    return nullptr;
  } catch (const TypeError&) {
    return nullptr;
  }
}

namespace {

bool ValidateTypedCall(const CallPtr& prototype, const TileTypePtr& source, const TileTypePtr& target) {
  if (!source || prototype->args_.size() != 1 || !prototype->args_.front()) {
    return false;
  }
  const auto* entry = LookupOpEntry(prototype->op_);
  if (!entry || !target) return false;
  try {
    if (!structural_equal(source, prototype->args_.front()->GetType())) return false;
    AccessFailure failure;
    const auto access = ResolveSiteAccess(*entry, *prototype, target, failure);
    if (!access || !std::holds_alternative<TransferSiteAccess>(*access) ||
        entry->GetArgEffect(0, prototype->kwargs_) != ArgEffect::Read) {
      return false;
    }
    auto inferred = As<TileType>(
        OpRegistry::GetInstance()
            .Create(prototype->op_->name_, prototype->args_, prototype->kwargs_, prototype->span_)
            ->GetType());
    if (!SameLogicalTile(target, inferred)) return false;
    auto expected = tile_view_semantics::GetEffectiveTileView(*inferred);
    const auto actual = tile_view_semantics::GetEffectiveTileView(*target);
    // The compiler-owned pitch is part of the frozen result descriptor.
    // The public element-preserving move still infers its logical view.
    expected.compact = actual.compact;
    return expected == actual;
  } catch (const ValueError&) {
    return false;
  } catch (const TypeError&) {
    return false;
  }
}

bool ValidateDestinationWriter(const FunctionPtr& vf, const std::vector<ExprPtr>& operands,
                               const TileTypePtr& result, const std::vector<size_t>& scalar_slots = {}) {
  if (!vf || vf->func_type_ != FunctionType::VF || vf->level_ || vf->role_ || vf->requires_runtime_binding_ ||
      !vf->attrs_.empty() || vf->params_.size() != operands.size() + 1 ||
      vf->param_directions_.size() != vf->params_.size() || vf->return_types_.size() != 1 ||
      vf->param_directions_.back() != ParamDirection::InOut ||
      std::any_of(vf->params_.begin(), vf->params_.end(), [](const auto& param) { return !param; })) {
    return false;
  }
  const auto dst = As<TileType>(vf->params_.back()->GetType());
  if (!SameLogicalTile(result, dst) || dst->memory_space_ != MemorySpace::Vec || result->memref_ ||
      dst->memref_ || !structural_equal(dst, vf->return_types_.front())) {
    return false;
  }
  const auto view = tile_view_semantics::GetEffectiveTileView(*dst);
  if (!view.stride.empty() || (view.start_offset && !IsConstValue(view.start_offset, 0))) return false;
  for (size_t i = 0; i < operands.size(); ++i) {
    if (!operands[i] || vf->param_directions_[i] != ParamDirection::In) return false;
    const auto& formal_type = vf->params_[i]->GetType();
    const auto& actual_type = operands[i]->GetType();
    if (std::find(scalar_slots.begin(), scalar_slots.end(), i) != scalar_slots.end()) {
      // Rebinding only substitutes an existing SSA value or an inert
      // literal into the VF region.
      if (!As<ScalarType>(formal_type) || !structural_equal(formal_type, actual_type) ||
          (!AsVarLike(operands[i]) && !As<ConstInt>(operands[i]) && !As<ConstFloat>(operands[i]))) {
        return false;
      }
      continue;
    }
    const auto formal = As<TileType>(formal_type);
    const auto actual = As<TileType>(actual_type);
    if (!SameLogicalTile(formal, actual) || formal->memref_ || actual->memref_ ||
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
           lineage[0] == operands.size();
  } catch (const ValueError&) {
    return false;
  } catch (const TypeError&) {
    return false;
  }
}

BoundDestinationWriter BindDestinationWriter(const FunctionPtr& writer, std::vector<ExprPtr> args,
                                             const VarPtr& original_result, const Span& span,
                                             const std::vector<std::pair<std::string, std::any>>& attrs,
                                             const std::string& helper_name,
                                             const std::string& destination_name) {
  const auto helper = MutableCopy(writer);
  helper->name_ = helper_name;
  std::unordered_map<const Var*, ExprPtr> formals;
  for (auto& param : helper->params_) {
    auto fresh = std::make_shared<Var>(param->name_hint_, param->GetType(), param->span_);
    formals.emplace(param.get(), fresh);
    param = std::move(fresh);
  }
  helper->body_ = DeepClone(helper->body_, formals).cloned_body;
  const auto type = As<TileType>(helper->return_types_.front());
  const auto destination = std::make_shared<Var>(destination_name, type, span);
  auto create = std::make_shared<Call>(OpRegistry::GetInstance().GetOp("tile.create"),
                                       std::vector<ExprPtr>{std::make_shared<MakeTuple>(type->shape_, span)},
                                       std::vector<std::pair<std::string, std::any>>{
                                           {"target_memory", MemorySpace::Vec}, {"dtype", type->dtype_}},
                                       type, span);
  args.push_back(destination);
  auto call = std::make_shared<Call>(std::make_shared<GlobalVar>(helper_name), std::move(args),
                                     std::vector<std::pair<std::string, std::any>>{}, attrs, type, span);
  const auto result = std::make_shared<Var>(original_result->name_hint_, type, original_result->span_);
  return {helper,
          result,
          {std::make_shared<AssignStmt>(destination, std::move(create), span),
           std::make_shared<AssignStmt>(result, std::move(call), span)}};
}

}  // namespace

TileTypePtr CheckCopyBinding(const backend::layout::Recipe& recipe, const ExprPtr& source,
                             const Representation& from, const Representation& to) {
  // An inserted copy writes one owned result without separately modeled
  // scratch. The backend proves the actual accesses for either binding.
  if (!source || recipe.actions.size() != 1 || !recipe.proves_valid_access || !recipe.temporaries ||
      !recipe.temporaries->empty() || !recipe.output.bytes || recipe.output.borrowed ||
      recipe.output.alias_argument || !HasLayout(source->GetType(), from)) {
    return {};
  }
  const auto& action = recipe.actions.front();
  const bool has_writer = action.vf != nullptr;
  const bool has_call = action.call_template != nullptr;
  if (action.lowering != Lowering::Explicit || action.argument || action.execution_layout ||
      action.scalar_op || action.original_call || action.borrowed_receipt || has_writer == has_call) {
    return {};
  }
  const auto input = As<TileType>(source->GetType());
  TileTypePtr target;
  if (has_writer) {
    if (!ValidateDestinationWriter(action.vf, {source}, input)) return {};
    target = As<TileType>(action.vf->return_types_.front());
  } else {
    target = As<TileType>(action.call_template->GetType());
    if (!action.call_template->attrs_.empty() || !ValidateTypedCall(action.call_template, input, target)) {
      return {};
    }
  }
  return SameLogicalTile(input, target) && !target->memref_ && HasLayout(target, to) &&
                 utils::StaticPhysicalAllocationBytes(target, to.space) == recipe.output.bytes
             ? target
             : nullptr;
}

CallPtr BindCallTemplate(const CallPtr& prototype, const ExprPtr& source, const Span& span) {
  return std::make_shared<Call>(prototype->op_, std::vector<ExprPtr>{source}, prototype->kwargs_,
                                prototype->attrs_, prototype->GetType(), span);
}

bool ValidateDirectPointwise(const backend::layout::Work& action, const CallPtr& call,
                             const VarPtr& original_result, const CallPtr& invocation) {
  if (!call || !original_result || action.lowering != Lowering::Explicit || action.argument ||
      action.execution_layout || action.call_template ||
      action.scalar_op.has_value() == static_cast<bool>(action.original_call)) {
    return false;
  }
  const auto* entry = LookupOpEntry(call->op_);
  const auto* logical = entry && entry->GetIRStage() == OpIRStage::Functional && entry->GetLogicalAccess()
                            ? std::get_if<PointwiseAccess>(&*entry->GetLogicalAccess())
                            : nullptr;
  if (!logical || logical->scalar_op != action.scalar_op) return false;
  if (action.original_call) {
    const auto& source = invocation ? invocation : call;
    if (action.original_call != source || source->args_.size() != 1 || call->args_.size() != 1 ||
        !source->args_[0] || !call->args_[0] || logical->indexing != PointwiseIndexing::Identity ||
        !logical->scalar_args.empty()) {
      return false;
    }
    try {
      if (!structural_equal(source->GetType(), original_result->GetType()) ||
          !structural_equal(source->args_[0]->GetType(), call->args_[0]->GetType())) {
        return false;
      }
      if (source != call) {
        // The caller already proved which SSA operand can substitute for
        // this slot. Compare the rest of the call against its frozen contract.
        auto rebound = MutableCopy(call);
        rebound->args_ = source->args_;
        if (!structural_equal(rebound, source)) return false;
      }
    } catch (const StructuralComparisonUnsupported&) {
      return false;
    }
  }
  for (size_t slot : logical->scalar_args) {
    if (slot >= call->args_.size() || entry->IsWorkspaceArg(slot) ||
        entry->GetArgEffect(slot, call->kwargs_) != ArgEffect::Read) {
      return false;
    }
  }
  return ValidateDestinationWriter(action.vf, call->args_, As<TileType>(original_result->GetType()),
                                   logical->scalar_args);
}

std::optional<BoundDestinationWriter> BindDirectPointwise(const backend::layout::Work& action,
                                                          const CallPtr& call, const VarPtr& original_result,
                                                          const std::string& helper_name,
                                                          const std::string& destination_name,
                                                          const CallPtr& invocation) {
  if (!ValidateDirectPointwise(action, call, original_result, invocation)) return std::nullopt;
  return BindDestinationWriter(action.vf, call->args_, original_result, call->span_, call->attrs_,
                               helper_name, destination_name);
}

BoundDestinationWriter BindCopyWriter(const FunctionPtr& writer, const ExprPtr& source, const VarPtr& result,
                                      const std::string& helper_name, const std::string& destination_name) {
  return BindDestinationWriter(writer, {source}, result, result->span_, {}, helper_name, destination_name);
}

}  // namespace pypto::ir::auto_layout
