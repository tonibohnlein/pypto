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

#include "src/ir/transforms/dsa/operation_effects.h"

#include <cstddef>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_buffer_ir_spec.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/ascend/ascend_tile_access.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/buffer_axis_recipes.h"
#include "pypto/backend/common/buffer_indexed_recipes.h"
#include "pypto/backend/common/buffer_transpose_recipe.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/result_alias_utils.h"
#include "pypto/ir/type.h"
#include "src/ir/op/distributed/async_transfer.h"

namespace pypto::ir::dsa_adapter {
namespace {

using TupleResultElements = std::unordered_map<const Var*, std::map<int, VarPtr>>;

class TupleResultCollector : public IRVisitor {
 public:
  const TupleResultElements& Elements() const { return elements_; }

 protected:
  void VisitStmt_(const AssignStmtPtr& op) override {
    if (const auto get_item = As<TupleGetItemExpr>(op->value_)) {
      if (const VarPtr tuple = AsVarLike(get_item->tuple_); tuple && get_item->index_ >= 0) {
        elements_[tuple.get()][get_item->index_] = op->var_;
      }
    }
    IRVisitor::VisitStmt_(op);
  }

 private:
  TupleResultElements elements_;
};

// A matched operand pattern establishes roles, not execution evidence.
enum class Signature { Unknown, Ordinary, Synchronization, Transfer };

bool IsSupportedEventTransfer(const CallPtr& call) {
  return IsTileEventTransfer(call) && (call->args_.size() == 4 || call->args_.size() == 5);
}

bool IsExplicitOrdering(const CallPtr& call) {
  return core_affinity::IsPipeBarrier(call) || core_affinity::IsBufferToken(call) ||
         IsOp(call, "system.set_flag") || IsOp(call, "system.wait_flag") || IsOp(call, "system.fence") ||
         IsOp(call, "system.sync_src") || IsOp(call, "system.sync_dst") || IsOp(call, "system.sync_set") ||
         IsOp(call, "system.sync_wait") || IsOp(call, "system.set_intra_block") ||
         IsOp(call, "system.wait_intra_block") || IsOp(call, "pld.system.wait_event");
}

// Assign each argument role once, using the original index. A sparse
// argument list can omit scalar controls and shape tuples.
Signature AssignRoles(const CallPtr& call, const OpRegistryEntry& entry, const backend::Backend& backend,
                      bool use_buffer_ir, bool buffer_selected, std::vector<SlotEffects>& slots) {
  const size_t arity = call->args_.size();
  auto assign = [&](auto role) {
    for (auto& slot : slots) {
      if (!slot.is_result) slot.role = role(slot.index);
    }
    return Signature::Ordinary;
  };
  // These optional temporaries have no lane-invariant declaration.
  const bool ci = IsOp(call, "tile.ci");
  const bool transpose = IsOp(call, "tile.transpose");
  auto is_workspace = [&](size_t index) {
    return entry.IsWorkspaceArg(index) || entry.GetLaneInvariantArgKind(index) == LaneInvariantArg::Scratch ||
           (ci && index == 2) || (transpose && index == 3);
  };
  if (entry.GetExecutionMemoryAccessEvidence() == ExecutionMemoryAccessEvidence::Functional) {
    const bool load = IsOp(call, "tile.load");
    return assign([&](size_t index) {
      if (is_workspace(index)) return Role::Workspace;
      if (As<TileType>(call->args_[index]->GetType()) || (index == 0 && load)) {
        return Role::Payload;
      }
      return Role::Unknown;
    });
  }
  if (!use_buffer_ir && backend::SupportsTileScalarAccess(backend, call)) {
    // TSETVAL writes the original tile, and the emitter binds the result
    // to that value. This is a semantic tie independent of the MemRefs.
    for (auto& slot : slots) {
      if (slot.is_result)
        slot.aliased_argument = 0;
      else
        slot.role = Role::Payload;
    }
    return Signature::Ordinary;
  }
  if (!use_buffer_ir && backend::SupportsTileMxProduct(backend, call)) {
    // The address binding is a handle. The MX instruction consumes the
    // actual scale payloads alongside the two matrices and optional bias.
    return assign([](size_t) { return Role::Payload; });
  }
  if (!use_buffer_ir && backend::SupportsTileIndexedAccess(backend, call)) {
    return assign([&](size_t index) { return is_workspace(index) ? Role::Workspace : Role::Payload; });
  }
  if (IsOp(call, "system.syncall")) {
    const auto mode = GetStringKwarg(call->kwargs_, "mode", "hard");
    if ((mode == "hard" && arity == 0) || (mode == "soft" && (arity == 1 || arity == 2))) {
      assign([](size_t index) { return index == 0 ? Role::Workspace : Role::Unknown; });
      return Signature::Synchronization;
    }
    return Signature::Unknown;
  }
  if (IsExplicitOrdering(call)) return Signature::Synchronization;

  if ((!use_buffer_ir || buffer_selected) &&
      backend::SupportsTilePayloadPush(backend, call, buffer_selected)) {
    // The local payload is consumed, but the FIFO can retain ownership
    // after the push. The transfer signature leaves release unresolved.
    assign([](size_t) { return Role::Payload; });
    return Signature::Transfer;
  }

  const bool staged = (IsOp(call, "pld.tile.get") || IsOp(call, "pld.tile.put")) &&
                      (arity == 4 || arity == 5 || arity == 7 || arity == 8);
  if (IsSupportedEventTransfer(call) || staged || (IsOp(call, "pld.tile.remote_store") && arity == 4) ||
      (IsOp(call, "pld.tile.remote_load") && (arity == 4 || arity == 5)) ||
      (IsOp(call, "pld.system.make_session") && (arity == 1 || arity == 2))) {
    assign([&](size_t index) {
      if (entry.GetMutableSessionArg() == index) return Role::Session;
      if (entry.IsWorkspaceArg(index) || (staged && index >= 3)) return Role::Workspace;
      return Role::Payload;
    });
    return Signature::Transfer;
  }
  if (arity == 2 && (IsOp(call, "tile.col_expand") || IsOp(call, "tile.row_expand"))) {
    // The target provides the output shape. Only the vector is consumed.
    return assign([](size_t index) { return index == 0 ? Role::Descriptor : Role::Payload; });
  }
  if ((arity == 2 || arity == 3) && IsOp(call, "tile.row_expand_add")) {
    return assign([](size_t index) { return index == 2 ? Role::Workspace : Role::Payload; });
  }
  if (arity >= 3 && arity <= 5 && IsOp(call, "tile.mrgsort_format2")) {
    return assign([&](size_t index) { return index + 1 == arity ? Role::Workspace : Role::Payload; });
  }
  if (arity >= 2 && arity <= 4 && IsOp(call, "tile.mgather")) {
    // Mat row mode uses a non-storage valid-shape tuple at position 2.
    return assign([&](size_t index) {
      if (index < 2) return Role::Payload;
      if (index == 2 && AsTensorTypeLike(call->args_[index]->GetType())) return Role::Workspace;
      return Role::Unknown;
    });
  }
  if ((arity == 3 && IsOp(call, "tile.gather_compare")) ||
      ((arity == 4 || arity == 5) && IsOp(call, "tile.extract")) ||
      (arity == 5 && IsOp(call, "tile.matmul_mx_acc")) ||
      (arity >= 3 && arity <= 5 && IsOp(call, "tile.store")) ||
      ((arity == 3 || arity == 4) && IsOp(call, "tile.assemble")) ||
      (arity == 4 && IsOp(call, "tile.extract_into")) || ((arity == 3 || arity == 4) && transpose)) {
    return assign([&](size_t index) { return is_workspace(index) ? Role::Workspace : Role::Payload; });
  }

  // These reductions share a single source and a scratch tile, except for
  // the single-source form of col_sum. Scratch use depends on the lowering.
  if (((arity == 1 || arity == 2) && IsOp(call, "tile.col_sum")) ||
      (arity == 2 &&
       (IsOp(call, "tile.row_sum") || IsOp(call, "tile.row_min") || IsOp(call, "tile.row_max") ||
        IsOp(call, "tile.row_prod") || IsOp(call, "tile.row_argmax") || IsOp(call, "tile.row_argmin") ||
        IsOp(call, "tile.col_argmax") || IsOp(call, "tile.col_argmin")))) {
    return assign([](size_t index) { return index == 0 ? Role::Payload : Role::Workspace; });
  }
  // An unsupported form can still have a declared workspace.
  assign([&](size_t index) { return is_workspace(index) ? Role::Workspace : Role::Unknown; });
  return Signature::Unknown;
}

void DescribeArgument(const CallPtr& call, const OpRegistryEntry& entry, SlotEffects& slot) {
  if (slot.role == Role::Descriptor) {
    slot.read = slot.write = Effect::Never;
    return;
  }
  if (slot.role == Role::Unknown) return;

  // A blanket no_arg_writes() or the registry's default Read cannot
  // establish a scratch read. Only an explicit write can classify a workspace here.
  if (slot.role == Role::Workspace &&
      (!entry.HasDeclaredArgEffect(slot.index) || !entry.MayWriteArg(slot.index))) {
    return;
  }
  // Resolve the actual kwargs, including an atomic store's destination read.
  // An assembly preserves untouched data logically, without proving a physical read.
  const ArgEffect effect = entry.GetArgEffect(slot.index, call->kwargs_);
  slot.read = ArgEffectReads(effect) ? Effect::Always : Effect::Never;
  slot.write = ArgEffectWrites(effect) ? Effect::Always : Effect::Never;
  if (slot.role == Role::Workspace && IsOp(call, "tile.gather")) slot.write = Effect::Unknown;
  if (slot.index != 0) return;
  // Preserving untouched elements is not evidence that the hardware
  // reads them. This applies to assembly, scalar and indexed updates.
  if (IsOp(call, "tile.assemble") || IsOp(call, "tile.write") || IsOp(call, "tile.scatter") ||
      IsOp(call, "tile.scatter_mask") || IsOp(call, "tile.gather_row")) {
    slot.read = Effect::Unknown;
  }

  // Both accumulator instructions write the destination. Only the
  // accumulating form reads its old value. MX forms have no init_cond.
  if (call->args_.size() != 4 || !(IsOp(call, "tile.matmul_acc") || IsOp(call, "tile.gemv_acc") ||
                                   IsOp(call, "tile.batch_matmul_acc"))) {
    return;
  }
  const auto& init = call->args_[3];
  if (const auto literal = As<ConstBool>(init)) {
    slot.read = literal->value_ ? Effect::Never : Effect::Always;
  } else if (const auto integer = As<ConstInt>(init)) {
    slot.read = integer->value_ != 0 ? Effect::Never : Effect::Always;
  } else {
    slot.read = {Effect::If, init, false};
  }
}

void ApplyBufferArgument(const OpRegistryEntry& entry, size_t physical, SlotEffects& slot) {
  slot.role = entry.IsWorkspaceArg(physical) ? Role::Workspace : Role::Payload;
  const auto& access = entry.GetBufferArgEffect(physical);
  // Metadata reads describe the handle, not the incoming scratch payload.
  slot.read = access.data == BufferAccess::Read || access.data == BufferAccess::ReadWrite ? Effect::Always
                                                                                          : Effect::Never;
  slot.write = access.data == BufferAccess::Write || access.data == BufferAccess::ReadWrite ? Effect::Always
                                                                                            : Effect::Never;
}

void ApplyIndexedRecipe(const backend::BufferIndexedRecipe& recipe, OperationEffects& effects) {
  // Selection validates the projections. A sparse or unbound call has no
  // explicit Buffer destination for every logical result.
  for (const auto& slot : effects.slots) {
    if (slot.is_result && !slot.binding) return;
  }
  const auto& entry = OpRegistry::GetInstance().GetEntry(recipe.buffer_op);
  if (recipe.compare) {
    // The mask is a prefix view into the full workspace. Both contracts
    // must describe the same access before folding them into logical arg 2.
    const auto& mask = entry.GetBufferArgEffect(2);
    const auto& backing = entry.GetBufferArgEffect(3);
    if (mask.data != backing.data || mask.metadata != backing.metadata) return;
  }
  effects.may_have_unlisted_effects = false;
  effects.ordering = Ordering::None;
  for (auto& slot : effects.slots) {
    if (slot.aliased_argument) continue;
    size_t physical = slot.index;
    if (slot.is_result) {
      physical += recipe.input_count;
    } else if (recipe.scatter) {
      // The selected zero base is the destination, after source and indices.
      physical = slot.index == 0 ? recipe.input_count : slot.index - 1;
    } else if (recipe.compare && slot.index == 2) {
      physical = 3;
    }
    ApplyBufferArgument(entry, physical, slot);
  }
}

// The allocator sees Tile IR on both paths. LowerTileToBuffer keeps the
// axis inputs in order and appends the destination. Transpose drops the
// two axis scalars, placing logical scratch 3 at physical argument 1.
void ApplyBufferRecipe(const CallPtr& call, bool buffer_selected, OperationEffects& effects) {
  if (buffer_selected) {
    if (const auto* indexed = backend::FindLogicalBufferIndexedRecipe(call->op_->name_)) {
      if (backend::SupportsLogicalBufferIndexed(*indexed, call)) ApplyIndexedRecipe(*indexed, effects);
      return;
    }
  }
  const auto* axis = backend::FindLogicalBufferAxisRecipe(call->op_->name_);
  const bool transpose = IsOp(call, "tile.transpose");
  if (transpose) {
    if (!backend::SupportsLogicalBufferTranspose(call)) return;
  } else if (!axis || !backend::SupportsLogicalBufferAxis(*axis, call)) {
    return;
  }
  const auto& entry = OpRegistry::GetInstance().GetEntry(transpose ? "buffer.transpose" : axis->buffer_op);
  effects.may_have_unlisted_effects = false;
  for (auto& slot : effects.slots) {
    size_t physical = slot.index;
    if (slot.is_result) physical = entry.GetArgumentCount() - 1;
    if (transpose && !slot.is_result && slot.index == 3) physical = 1;
    ApplyBufferArgument(entry, physical, slot);
  }
}

void ApplyLowering(const CallPtr& call, const backend::Backend& backend, bool use_buffer_ir,
                   bool buffer_selected, OperationEffects& effects) {
  if (use_buffer_ir) {
    const auto* spec = backend.GetExtension<backend::AscendBufferIrSpec>();
    if (spec && spec->supports_selection) ApplyBufferRecipe(call, buffer_selected, effects);
    return;
  }
  if (backend::IsUnusedRowReductionScratch(backend.GetExtension<backend::AscendTargetSpec>(), call,
                                           effects.pipe)) {
    // The source is still available through the original call. A wider
    // reduction needs live validity evidence before claiming any scratch use.
    for (auto& slot : effects.slots) {
      if (!slot.is_result && slot.index == 1) slot.read = slot.write = Effect::Never;
    }
  }
}

// Slots retain the original argument positions and tuple field numbers
// even when storage is unbound or two operands name the same value.
std::vector<SlotEffects> BuildSlots(const ExprPtr& operation, const std::vector<VarPtr>& results,
                                    const OpRegistryEntry* entry) {
  std::vector<SlotEffects> slots;
  const auto call = As<Call>(operation);
  const auto& args = call ? call->args_ : As<Submit>(operation)->args_;
  const bool event_transfer = entry && IsSupportedEventTransfer(call);
  for (size_t i = 0; i < args.size(); ++i) {
    const bool session = event_transfer && entry->GetMutableSessionArg() == i;
    if (session || As<ShapedType>(args[i]->GetType())) slots.push_back({i, false, AsVarLike(args[i])});
  }
  const auto tuple = As<TupleType>(operation->GetType());
  const auto tuple_aliases = call && tuple ? TupleResultAliasOperands(call) : std::vector<ExprPtr>{};
  for (size_t i = 0; i < results.size(); ++i) {
    const auto& type = tuple ? tuple->types_[i] : operation->GetType();
    if (!As<ShapedType>(type)) continue;
    SlotEffects slot{i, true, results[i]};
    if (entry && !tuple) {
      slot.aliased_argument = ResultAliasedArgIndex(call);
      if (!slot.aliased_argument && !args.empty() &&
          op_predicates::IsBufferAliasingViewOp(call->op_->name_)) {
        slot.aliased_argument = 0;
      }
    } else if (!tuple_aliases.empty() && tuple_aliases[i]) {
      // The alias helper checks field and operand bounds. Recover the
      // declared position rather than looking for the first matching value.
      slot.aliased_argument = entry->GetTupleResultAliases().at(i);
    }
    slots.push_back(std::move(slot));
  }
  return slots;
}

// Classify each occurrence before consulting storage. A known role can still
// have unresolved directions, independently of other operands or the pipe.
OperationEffects DescribeOperation(const ExprPtr& operation, const std::vector<VarPtr>& results,
                                   const backend::Backend& backend, bool use_buffer_ir,
                                   bool buffer_selected) {
  OperationEffects effects;
  const auto call = As<Call>(operation);
  const auto* entry = call ? LookupOpEntry(call->op_) : nullptr;
  effects.slots = BuildSlots(operation, results, entry);
  if (entry) {
    effects.evidence = entry->GetExecutionMemoryAccessEvidence();
    effects.pipe = backend.TryInferPipe(call);
  }

  const bool no_access = effects.evidence == ExecutionMemoryAccessEvidence::NoAccess;
  const bool can_describe = entry && !no_access && entry->GetIRStage() == OpIRStage::Functional;
  const Signature signature =
      can_describe ? AssignRoles(call, *entry, backend, use_buffer_ir, buffer_selected, effects.slots)
                   : Signature::Unknown;
  // The runtime can consult a communication context or write GM descriptor
  // scratch supplied through function parameters rather than call operands.
  // A native wait also polls a completion queue through opaque dispatch state.
  effects.may_have_unlisted_effects = (!no_access && signature == Signature::Unknown) ||
                                      signature == Signature::Transfer || IsOp(call, "pld.system.wait_event");
  // Transfer signatures identify operand effects, not when a peer or DMA
  // engine releases local storage. An opaque call or Submit also remains open.
  if (signature == Signature::Synchronization) {
    effects.ordering = Ordering::Explicit;
  } else if (no_access || signature == Signature::Ordinary) {
    effects.ordering = Ordering::None;
  }
  const auto tuple = As<TupleType>(operation->GetType());
  for (auto& slot : effects.slots) {
    if (no_access) {
      slot.role = Role::Descriptor;
      slot.read = slot.write = Effect::Never;
    } else if (!slot.is_result) {
      if (buffer_selected && signature == Signature::Transfer && op_predicates::IsTPush(call)) {
        // LowerTileToBuffer keeps the payload at argument 0 and appends
        // the valid extents as a non-memory operand.
        ApplyBufferArgument(OpRegistry::GetInstance().GetEntry("buffer.peer_push"), 0, slot);
      } else if (can_describe) {
        DescribeArgument(call, *entry, slot);
      }
    } else if (slot.aliased_argument) {
      slot.role = Role::Payload;
      slot.read = slot.write = Effect::Never;
    } else if (signature != Signature::Unknown &&
               As<TileType>(tuple ? tuple->types_[slot.index] : operation->GetType())) {
      slot.role = Role::Payload;
      slot.read = Effect::Never;
      slot.write = Effect::Always;
    }
    if (slot.role == Role::Unknown) effects.may_have_unlisted_effects = true;
  }
  if (!use_buffer_ir && signature == Signature::Ordinary && IsOp(call, "tile.gather")) {
    const auto writes = backend::TileGatherWritesScratch(backend, call);
    for (auto& slot : effects.slots) {
      if (slot.role == Role::Workspace && writes) slot.write = *writes ? Effect::Always : Effect::Never;
    }
  }
  if (can_describe) ApplyLowering(call, backend, use_buffer_ir, buffer_selected, effects);
  return effects;
}

class SiteCollector : public IRVisitor {
 public:
  SiteCollector(const TupleResultElements& tuple_results, const backend::Backend& backend, bool use_buffer_ir,
                bool buffer_selected)
      : tuple_results_(tuple_results),
        backend_(backend),
        use_buffer_ir_(use_buffer_ir),
        buffer_selected_(buffer_selected) {}

  std::vector<OperationSite> Collect(const StmtPtr& body) {
    VisitStmt(body);
    return std::move(sites_);
  }

 protected:
  void VisitStmt_(const AssignStmtPtr& op) override {
    RecordSite(op->value_, op->var_);
    ++global_order_;
  }

  void VisitStmt_(const EvalStmtPtr& op) override {
    RecordSite(op->expr_, nullptr);
    ++global_order_;
  }

  void VisitStmt_(const ReturnStmtPtr& op) override {
    for (const ExprPtr& value : op->value_) {
      RecordSite(value, nullptr);
    }
    ++global_order_;
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    const StructuredPath parent = current_path_;
    current_path_ = {next_path_id_++, parent.in_loop};
    VisitControlFlowBody(op->then_body_);
    current_path_ = parent;
    if (op->HasElse()) {
      current_path_ = {next_path_id_++, parent.in_loop};
      VisitControlFlowBody(op->else_body_);
      current_path_ = parent;
    }
  }

  void VisitLoopStmt_(const LoopStmtPtr& op) override {
    const StructuredPath parent = current_path_;
    current_path_ = {next_path_id_++, true};
    VisitControlFlowBody(op->body_);
    current_path_ = parent;
  }

 private:
  std::vector<VarPtr> ResolveCallResults(const ExprPtr& operation, const VarPtr& result) const {
    const auto tuple = As<TupleType>(operation->GetType());
    if (!tuple) return {result};
    // Unprojected fields still have effects. A null binding means that
    // storage is unresolved, not that the field has disappeared.
    std::vector<VarPtr> results(tuple->types_.size());
    if (!result) return results;
    const auto found = tuple_results_.find(result.get());
    if (found == tuple_results_.end()) return results;
    for (const auto& [index, element] : found->second) {
      if (static_cast<size_t>(index) < results.size()) results[index] = element;
    }
    return results;
  }

  void RecordSite(const ExprPtr& operation, const VarPtr& result) {
    if (!As<Call>(operation) && !As<Submit>(operation)) return;
    sites_.push_back({operation, result, global_order_, current_path_,
                      DescribeOperation(operation, ResolveCallResults(operation, result), backend_,
                                        use_buffer_ir_, buffer_selected_)});
  }

  const TupleResultElements& tuple_results_;
  const backend::Backend& backend_;
  const bool use_buffer_ir_;
  const bool buffer_selected_;
  std::vector<OperationSite> sites_;
  size_t global_order_ = 0;
  size_t next_path_id_ = 1;
  StructuredPath current_path_;
};

}  // namespace

std::vector<OperationSite> CollectOperationSites(const FunctionPtr& func, const backend::Backend& backend) {
  TupleResultCollector tuple_result_collector;
  tuple_result_collector.VisitStmt(func->body_);
  // Allocation has already selected the function's lowering. Read that
  // scope once, before traversing the original Tile operations.
  const auto* context = PassContext::Current();
  const bool use_buffer_ir = context && context->GetEnableBufferIR();
  // An enabled scope can also cover an unselected function. Only explicit
  // selection certifies exclusive zero-base scatter and canonical projections.
  const bool buffer_selected = use_buffer_ir && func->GetAttr<bool>(kAttrBufferIrSelected, false);
  return SiteCollector(tuple_result_collector.Elements(), backend, use_buffer_ir, buffer_selected)
      .Collect(func->body_);
}

}  // namespace pypto::ir::dsa_adapter
