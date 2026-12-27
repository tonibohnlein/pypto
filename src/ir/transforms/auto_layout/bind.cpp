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
#include <memory>
#include <unordered_set>
#include <utility>
#include <variant>

#include "pypto/core/error.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "src/ir/transforms/utils/layout/copy_binding.h"

namespace pypto::ir::auto_layout {
namespace {

using backend::layout::Lowering;
using backend::layout::Recipe;
using backend::layout::Work;
using layout_analysis::SameLogicalTile;
using layout_analysis::ValidateTypedCall;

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
      const auto role = entry->ResolveCallOperandRole(*call, slot);
      const auto rebound_role = entry->ResolveCallOperandRole(*typed, slot);
      const bool read_proved = !ReadsDataArgument(access, slot) || entry->HasExplicitArgEffect(slot) ||
                               role == CallOperandRole::Read ||
                               entry->GetExecutionMemoryAccessEvidence() == ExecutionMemoryAccessEvidence::Functional;
      if (!read_proved || effect != ArgEffect::Read || effect != entry->GetArgEffect(slot, typed->kwargs_) ||
          entry->IsWorkspaceArg(slot) || role == CallOperandRole::Scratch || role != rebound_role) {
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

}  // namespace pypto::ir::auto_layout
