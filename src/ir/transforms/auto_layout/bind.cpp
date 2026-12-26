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
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/type_inference.h"

namespace pypto::ir::auto_layout {
namespace {

using backend::layout::Lowering;
using backend::layout::Recipe;
using backend::layout::Representation;
using backend::layout::Work;

bool SameLogicalTile(const TileTypePtr& expected, const TileTypePtr& actual) {
  return expected && actual && expected->dtype_ == actual->dtype_ &&
         expected->memory_space_ == actual->memory_space_ &&
         ValidExtentsEqual(expected->shape_, actual->shape_) &&
         ValidExtentsEqual(GetValidShape(expected), GetValidShape(actual));
}

bool ValidateTypedCall(const CallPtr& prototype, const TileTypePtr& source, const TileTypePtr& target);

bool ValidateRetainedTemplate(const CallPtr& prototype, const CallPtr& original, const VarPtr& result) {
  if (original->args_.size() != 1 || prototype->args_ != original->args_ || !original->args_.front() ||
      prototype->attrs_.size() != original->attrs_.size() + 1) {
    return false;
  }
  const auto& marker = prototype->attrs_.back();
  if (original->HasAttr(marker.first)) return false;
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

CallPtr RebuildTransfer(const CallPtr& original, const Work& configuration, const std::vector<ExprPtr>& args,
                        const OpRegistryEntry& entry) {
  const auto& semantics = entry.GetLogicalAccess();
  const auto* transfer = semantics ? std::get_if<TransferAccess>(&*semantics) : nullptr;
  if (!transfer || transfer->layout_fields.empty() ||
      configuration.layout_kwargs.size() > transfer->layout_fields.size()) {
    return nullptr;
  }
  auto kwargs = original->kwargs_;
  std::unordered_set<std::string> authored_keys;
  for (const auto& field : kwargs) {
    if (!authored_keys.insert(field.first).second) return nullptr;
  }
  for (const auto& [key, layout] : configuration.layout_kwargs) {
    if (std::count_if(configuration.layout_kwargs.begin(), configuration.layout_kwargs.end(),
                      [&](const auto& field) { return field.first == key; }) != 1 ||
        std::find(transfer->layout_fields.begin(), transfer->layout_fields.end(), key) ==
            transfer->layout_fields.end()) {
      return nullptr;
    }
    if (layout != TileLayout::row_major && layout != TileLayout::col_major &&
        layout != TileLayout::none_box) {
      return nullptr;
    }
    // A configuration can supply missing fields and replace fields whose
    // compiler provenance is validated by the operator registry.
    if (!authored_keys.count(key)) {
      kwargs.emplace_back(key, layout);
    } else if (original->GetKwarg<TileLayout>(key) != layout) {
      if (!transfer->has_inferred_layout_fields || !transfer->has_inferred_layout_fields(*original))
        return nullptr;
      const auto field =
          std::find_if(kwargs.begin(), kwargs.end(), [&](const auto& item) { return item.first == key; });
      field->second = layout;
    }
  }
  const auto inferred = OpRegistry::GetInstance().Create(original->op_->name_, args, kwargs, original->span_);
  if (!structural_equal(inferred->GetType(), configuration.configured_result)) {
    return nullptr;
  }
  return std::make_shared<Call>(original->op_, args, std::move(kwargs), original->attrs_, inferred->GetType(),
                                original->span_);
}

}  // namespace

bool HasLayout(const TypePtr& type, const Representation& layout) {
  const auto tile = As<TileType>(type);
  if (!tile || tile->memory_space_ != layout.space) return false;
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  return view.blayout == layout.block && view.slayout == layout.scatter && view.fractal == layout.fractal &&
         view.pad == layout.pad && view.compact == layout.compact && layout.pitch_bytes == 0;
}

CallPtr BindConfiguredCall(const CallPtr& call, const VarPtr& original_result,
                           const backend::layout::Work& configuration, const SiteAccess& access,
                           const std::vector<ExprPtr>& selected_args) {
  const auto& configured_result = configuration.configured_result;
  const auto original_type = original_result ? As<TileType>(original_result->GetType()) : nullptr;
  if (!call || !SameLogicalTile(original_type, configured_result) || original_type->memref_ ||
      configured_result->memref_ || call->args_.size() != selected_args.size()) {
    return nullptr;
  }
  const auto* entry = LookupOpEntry(call->op_);
  if (!entry || entry->GetIRStage() != OpIRStage::Functional || entry->GetOutputReusesInputArg() ||
      !entry->GetTupleResultAliases().empty()) {
    return nullptr;
  }
  try {
    if (!structural_equal(call->GetType(), original_type)) return nullptr;
    AccessFailure failure;
    const auto initial = ResolveSiteAccess(*entry, *call, original_type, failure);
    if (!initial || !SameLogicalAccess(access, *initial)) return nullptr;
    std::unordered_set<ExprPtr> authored_args;
    if (selected_args != call->args_) authored_args.insert(call->args_.begin(), call->args_.end());
    for (size_t slot = 0; slot < selected_args.size(); ++slot) {
      const auto& original = call->args_[slot];
      const auto& selected = selected_args[slot];
      // Selected copies and rewritten definitions have fresh SSA identities.
      // An authored operand can only appear in its own original positions.
      if (!original || !selected || (selected != original && authored_args.count(selected)) ||
          (ReadsDataArgument(access, slot)
               ? !SameLogicalTile(As<TileType>(original->GetType()), As<TileType>(selected->GetType()))
               : original != selected)) {
        return nullptr;
      }
    }
    CallPtr typed;
    if (std::holds_alternative<TransferSiteAccess>(access)) {
      typed = RebuildTransfer(call, configuration, selected_args, *entry);
    } else if (std::holds_alternative<PointwiseSiteAccess>(access) && configuration.layout_kwargs.empty()) {
      // Pointwise lowering takes its configuration from the result type.
      typed = std::make_shared<Call>(call->op_, selected_args, call->kwargs_, call->attrs_, configured_result,
                                     call->span_);
    }
    if (!typed) return nullptr;
    // The same registered op and unchanged semantic fields preserve scalar
    // semantics. Kwarg-dependent effects still need a verdict for each slot.
    for (size_t slot = 0; slot < selected_args.size(); ++slot) {
      const auto effect = entry->GetArgEffect(slot, call->kwargs_);
      if (effect != ArgEffect::Read || effect != entry->GetArgEffect(slot, typed->kwargs_) ||
          entry->IsWorkspaceArg(slot)) {
        return nullptr;
      }
    }
    const auto rebound = ResolveSiteAccess(*entry, *typed, configured_result, failure);
    return rebound && SameLogicalAccess(*initial, *rebound) ? typed : nullptr;
  } catch (const ValueError&) {
    return nullptr;
  } catch (const TypeError&) {
    return nullptr;
  }
}

std::optional<BoundOperation> CheckOperationBinding(const backend::layout::Recipe& recipe,
                                                    const CallPtr& original, const VarPtr& result,
                                                    const SiteAccess& access, const CallPtr& routed) {
  if (!original || !result || recipe.actions.size() != 1 || !recipe.temporaries ||
      !recipe.proves_valid_access) {
    return std::nullopt;
  }
  const auto& action = recipe.actions.front();
  if (action.argument || action.execution_layout) return std::nullopt;
  const auto alias = recipe.output.alias_argument;
  if (action.lowering == Lowering::Configured) {
    const auto& external = recipe.changed_external_result;
    if (action.call_template || action.borrowed_receipt || alias || recipe.preserved_external_result ||
        !recipe.temporaries->empty() ||
        (external ? (!recipe.output.borrowed || recipe.output.bytes || external->backing != result)
                  : (recipe.output.borrowed || !recipe.output.bytes || !*recipe.output.bytes))) {
      return std::nullopt;
    }
    if (routed && !original->attrs_.empty()) {
      // Reusing the authored metadata requires its SSA references to remain current.
      const auto metadata = std::make_shared<Call>(original->op_, original->args_, routed->kwargs_,
                                                   routed->attrs_, original->GetType(), original->span_);
      try {
        if (!structural_equal(metadata, original)) return std::nullopt;
      } catch (const StructuralComparisonUnsupported&) {
        return std::nullopt;
      }
    }
    const auto configured =
        BindConfiguredCall(original, result, action, access, routed ? routed->args_ : original->args_);
    if (!configured) return std::nullopt;
    return BoundOperation{OperationBinding::ConfiguredCall, configured};
  }
  if (action.configured_result || !action.layout_kwargs.empty() || recipe.changed_external_result) {
    return std::nullopt;
  }
  if (action.lowering == Lowering::KeepOriginal) {
    if (alias || std::any_of(recipe.temporaries->begin(), recipe.temporaries->end(),
                             [](const auto& temporary) { return temporary.adapted_argument.has_value(); })) {
      return std::nullopt;
    }
    if (action.call_template &&
        (!recipe.temporaries->empty() ||
         !ValidateRetainedTemplate(action.call_template, routed ? routed : original, result))) {
      return std::nullopt;
    }
    return BoundOperation{OperationBinding::RetainedCall};
  }
  if (!recipe.temporaries->empty() || recipe.output.borrowed || action.borrowed_receipt) {
    return std::nullopt;
  }
  if (alias) {
    if (*alias >= original->args_.size()) return std::nullopt;
    if (action.call_template && *alias == 0) {
      return BoundOperation{OperationBinding::TypedView};
    }
    if (action.call_template || !std::holds_alternative<TransferSiteAccess>(access) ||
        !structural_equal((routed ? routed : original)->args_[*alias]->GetType(), result->GetType())) {
      return std::nullopt;
    }
    return BoundOperation{OperationBinding::Alias};
  }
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

}  // namespace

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

static bool CheckCopyExpansion(const Recipe& recipe, const ExprPtr& source, const Representation& to) {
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

VarPtr BindExpandedCopy(const backend::layout::CopyExpansion& copy, const ExprPtr& source,
                        const std::function<std::string()>& fresh_name, std::vector<StmtPtr>& statements) {
  std::unordered_map<const Var*, ExprPtr> mapped{{copy.source.get(), source}};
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
  return result;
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
        !CheckCopyExpansion(recipe, source, to)) {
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

}  // namespace pypto::ir::auto_layout
