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

#include "src/ir/transforms/utils/layout/copy_binding.h"

#include <algorithm>
#include <any>
#include <memory>
#include <unordered_map>

#include "pypto/core/error.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/type_inference.h"

namespace pypto::ir::layout_analysis {

using backend::layout::Lowering;
using backend::layout::Recipe;
using backend::layout::Representation;

bool SameLogicalTile(const TileTypePtr& expected, const TileTypePtr& actual) {
  return expected && actual && expected->dtype_ == actual->dtype_ &&
         expected->memory_space_ == actual->memory_space_ &&
         ValidExtentsEqual(expected->shape_, actual->shape_) &&
         ValidExtentsEqual(GetValidShape(expected), GetValidShape(actual));
}

bool HasLayout(const TypePtr& type, const Representation& layout) {
  const auto tile = As<TileType>(type);
  if (!tile || tile->memory_space_ != layout.space) return false;
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  return view.blayout == layout.block && view.slayout == layout.scatter && view.fractal == layout.fractal &&
         view.pad == layout.pad && view.compact == layout.compact && layout.pitch_bytes == 0;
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

TileTypePtr CopyResultType(const Recipe& recipe) {
  if (recipe.expanded_copy) {
    const auto& body = recipe.expanded_copy->statements;
    return body.empty() || !body.back() || !body.back()->var_ ? nullptr
                                                              : As<TileType>(body.back()->var_->GetType());
  }
  if (recipe.actions.empty()) return nullptr;
  const auto& call = recipe.actions.front().call_template;
  return call ? As<TileType>(call->GetType()) : nullptr;
}

namespace {

// A physical transpose and its inverse logical view implement one repack.
// Validate the exact allocation, write and alias chain before rebinding SSA.
bool ValidateTransposeAndViewCopy(const Recipe& recipe, const ExprPtr& source, const Representation& to) {
  const auto& copy = *recipe.expanded_copy;
  if (!copy.source || !copy.backing || !structural_equal(source->GetType(), copy.source->GetType()) ||
      copy.scratch.size() != 1 || recipe.temporaries->size() != 1 || copy.statements.size() != 3) {
    return false;
  }
  const auto& scratch = copy.statements[0];
  const auto& write = copy.statements[1];
  const auto& view = copy.statements[2];
  if (!scratch || !write || !view || !scratch->var_ || !write->var_ || !view->var_ ||
      scratch->var_ != copy.scratch.front() || write->var_ != copy.backing || scratch->var_ == write->var_ ||
      scratch->var_ == copy.source || write->var_ == copy.source || view->var_ == copy.source ||
      view->var_ == scratch->var_ || view->var_ == write->var_) {
    return false;
  }
  const auto allocation = As<Call>(scratch->value_);
  const auto transpose = As<Call>(write->value_);
  const auto alias = As<Call>(view->value_);
  const auto tile = As<TileType>(scratch->var_->GetType());
  const auto backing = As<TileType>(write->var_->GetType());
  const auto input = As<TileType>(copy.source->GetType());
  const auto& temporary = recipe.temporaries->front();
  if (!allocation || !transpose || !alias || !input || !tile || tile->memref_ || !backing ||
      backing->memref_ || !structural_equal(tile, input) || !allocation->attrs_.empty() ||
      !transpose->attrs_.empty() || !transpose->kwargs_.empty() ||
      !structural_equal(tile, allocation->GetType()) || !structural_equal(backing, transpose->GetType()) ||
      !structural_equal(view->var_->GetType(), alias->GetType()) || tile->memory_space_ != temporary.space ||
      backing->memory_space_ != to.space || temporary.first_action != 0 || temporary.last_action != 0 ||
      temporary.adapted_argument ||
      utils::StaticPhysicalAllocationBytes(tile, temporary.space) != temporary.bytes ||
      utils::StaticPhysicalAllocationBytes(backing, to.space) != recipe.output.bytes) {
    return false;
  }
  const auto* allocate = LookupOpEntry(allocation->op_);
  const auto* compute = LookupOpEntry(transpose->op_);
  if (!allocate || !compute || allocate->GetIRStage() != OpIRStage::Functional ||
      compute->GetIRStage() != OpIRStage::Functional ||
      allocate->GetExecutionMemoryAccessEvidence() != ExecutionMemoryAccessEvidence::NoAccess ||
      op_predicates::OutputInheritsSourceBuffer(allocation->op_->name_) ||
      op_predicates::OutputInheritsSourceBuffer(transpose->op_->name_) || allocation->args_.size() != 1 ||
      transpose->args_.size() != 4 || alias->args_.size() != 1 || transpose->args_[0] != copy.source ||
      transpose->args_[3] != scratch->var_ || alias->args_[0] != write->var_) {
    return false;
  }
  const auto dims = As<MakeTuple>(allocation->args_[0]);
  if (!dims ||
      !std::all_of(dims->elements_.begin(), dims->elements_.end(),
                   [](const auto& expr) { return As<ConstInt>(expr) != nullptr; }) ||
      !std::all_of(allocation->kwargs_.begin(), allocation->kwargs_.end(), [](const auto& item) {
        return item.second.type() == typeid(DataType) || item.second.type() == typeid(MemorySpace) ||
               item.second.type() == typeid(bool);
      })) {
    return false;
  }
  AccessFailure failure;
  const auto access = ResolveSiteAccess(*compute, *transpose, backing, failure);
  const auto* swap = access ? std::get_if<AxisSwapSiteAccess>(&*access) : nullptr;
  if (!swap || swap->temporary != 3 || compute->GetArgEffect(0, transpose->kwargs_) != ArgEffect::Read) {
    return false;
  }
  const AxisSwapSiteAccess inverse{std::nullopt, true, swap->axes};
  if (!BindTypedView(alias, write->var_, view->var_, inverse)) return false;
  try {
    const auto& registry = OpRegistry::GetInstance();
    const auto allocated =
        registry.Create(allocation->op_->name_, allocation->args_, allocation->kwargs_, allocation->span_);
    const auto typed = registry.Create(transpose->op_->name_, transpose->args_, {}, transpose->span_);
    return structural_equal(tile, allocated->GetType()) && structural_equal(backing, typed->GetType());
  } catch (const ValueError&) {
    return false;
  } catch (const TypeError&) {
    return false;
  }
}

}  // namespace

BoundExpandedCopy BindExpandedCopy(const backend::layout::CopyExpansion& copy, const ExprPtr& source,
                                   const std::function<std::string()>& fresh_name,
                                   std::vector<StmtPtr>& statements) {
  std::unordered_map<const Var*, ExprPtr> mapped{{copy.source.get(), source}};
  // The checked expansion is allocation, physical transpose (source read),
  // and inverse view. Keep the exact read for a borrowed source's release.
  const auto source_read = statements.size() + 1;
  VarPtr result;
  for (const auto& statement : copy.statements) {
    const auto call = MutableCopy(As<Call>(statement->value_));
    for (auto& arg : call->args_) {
      if (const auto var = AsVarLike(arg)) arg = mapped.at(var.get());
    }
    result = std::make_shared<Var>(fresh_name(), statement->var_->GetType(), statement->span_);
    mapped.emplace(statement->var_.get(), result);
    statements.push_back(std::make_shared<AssignStmt>(result, call, statement->span_));
  }
  return {result, statements[source_read]};
}

TileTypePtr CheckCopyBinding(const backend::layout::Recipe& recipe, const ExprPtr& source,
                             const Representation& from, const Representation& to) {
  // The backend proves the logical access and owned output. Expanded
  // conversions can also declare their complete explicit working storage.
  if (!source || recipe.actions.size() != 1 || !recipe.proves_valid_access || !recipe.temporaries ||
      !recipe.output.bytes || recipe.output.borrowed || recipe.output.alias_argument ||
      recipe.changed_external_result || !HasLayout(source->GetType(), from)) {
    return {};
  }
  const auto& action = recipe.actions.front();
  if ((action.lowering != Lowering::Explicit && action.lowering != Lowering::Configured) || action.argument ||
      action.execution_layout || action.borrowed_receipt || action.configured_result ||
      !action.layout_kwargs.empty()) {
    return {};
  }
  const auto input = As<TileType>(source->GetType());
  const auto target = CopyResultType(recipe);
  if (recipe.expanded_copy) {
    if (action.lowering != Lowering::Explicit || action.call_template ||
        !ValidateTransposeAndViewCopy(recipe, source, to)) {
      return {};
    }
  } else if (!recipe.temporaries->empty() || !action.call_template || !action.call_template->attrs_.empty() ||
             !ValidateTypedCall(action.call_template, input, target)) {
    return {};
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

}  // namespace pypto::ir::layout_analysis
