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

// The registry leaves these signatures open because a shape-only operand
// or optional scratch precludes the ordinary all-payload rule. Classify
// the call once and use that answer for its operands and fresh result.
enum class Signature {
  Unknown,
  Functional,
  Reduction,
  Expand,
  RowExpandAdd,
  MergeSort,
  Mgather,
  Payload,
  Synchronization,
  Transfer
};

bool IsExplicitOrdering(const CallPtr& call) {
  return core_affinity::IsPipeBarrier(call) || core_affinity::IsBufferToken(call) ||
         IsOp(call, "system.set_flag") || IsOp(call, "system.wait_flag") || IsOp(call, "system.fence") ||
         IsOp(call, "system.sync_src") || IsOp(call, "system.sync_dst") || IsOp(call, "system.sync_set") ||
         IsOp(call, "system.sync_wait") || IsOp(call, "system.set_intra_block") ||
         IsOp(call, "system.wait_intra_block") || IsOp(call, "pld.system.wait_event");
}

Signature ResolveSignature(const CallPtr& call, const OpRegistryEntry& entry) {
  if (entry.GetExecutionMemoryAccessEvidence() == ExecutionMemoryAccessEvidence::Functional) {
    return Signature::Functional;
  }
  const size_t arity = call->args_.size();
  if (IsOp(call, "system.syncall")) {
    const auto mode = GetStringKwarg(call->kwargs_, "mode", "hard");
    if ((mode == "hard" && arity == 0) || (mode == "soft" && (arity == 1 || arity == 2))) {
      return Signature::Synchronization;
    }
    return Signature::Unknown;
  }
  if (IsExplicitOrdering(call)) return Signature::Synchronization;

  if ((IsTileEventTransfer(call) && (arity == 4 || arity == 5)) ||
      ((IsOp(call, "pld.tile.get") || IsOp(call, "pld.tile.put")) &&
       (arity == 4 || arity == 5 || arity == 7 || arity == 8)) ||
      (IsOp(call, "pld.tile.remote_store") && arity == 4) ||
      (IsOp(call, "pld.tile.remote_load") && (arity == 4 || arity == 5)) ||
      (IsOp(call, "pld.system.make_session") && (arity == 1 || arity == 2))) {
    return Signature::Transfer;
  }
  if (arity == 2 && (IsOp(call, "tile.col_expand") || IsOp(call, "tile.row_expand"))) {
    return Signature::Expand;
  }
  if ((arity == 2 || arity == 3) && IsOp(call, "tile.row_expand_add")) return Signature::RowExpandAdd;
  if (arity >= 3 && arity <= 5 && IsOp(call, "tile.mrgsort_format2")) return Signature::MergeSort;
  if (arity >= 2 && arity <= 4 && IsOp(call, "tile.mgather")) return Signature::Mgather;
  if ((arity == 3 && IsOp(call, "tile.gather_compare")) ||
      ((arity == 4 || arity == 5) && IsOp(call, "tile.extract")) ||
      (arity == 5 && IsOp(call, "tile.matmul_mx_acc")) ||
      (arity >= 3 && arity <= 5 && IsOp(call, "tile.store")) ||
      ((arity == 3 || arity == 4) && IsOp(call, "tile.assemble")) ||
      (arity == 4 && IsOp(call, "tile.extract_into")) ||
      ((arity == 3 || arity == 4) && IsOp(call, "tile.transpose"))) {
    return Signature::Payload;
  }

  // These reductions share a single source and a scratch tile, except for
  // the single-source form of col_sum. Scratch use depends on the lowering.
  if ((arity == 1 || arity == 2) && IsOp(call, "tile.col_sum")) return Signature::Reduction;
  if (arity == 2 &&
      (IsOp(call, "tile.row_sum") || IsOp(call, "tile.row_min") || IsOp(call, "tile.row_max") ||
       IsOp(call, "tile.row_prod") || IsOp(call, "tile.row_argmax") || IsOp(call, "tile.row_argmin") ||
       IsOp(call, "tile.col_argmax") || IsOp(call, "tile.col_argmin"))) {
    return Signature::Reduction;
  }
  return Signature::Unknown;
}

Role ArgumentRole(const CallPtr& call, const OpRegistryEntry& entry, Signature signature, size_t index) {
  if (signature == Signature::Synchronization) {
    return IsOp(call, "system.syncall") && index == 0 ? Role::Workspace : Role::Unknown;
  }
  if (signature == Signature::Transfer) {
    // The session is opaque queue state, not tile scratch. It has no
    // allocation interval and the handle remains on the original call.
    if (entry.GetMutableSessionArg() == index) return Role::Session;
    if (entry.IsWorkspaceArg(index)) return Role::Workspace;
    if (IsOp(call, "pld.tile.get") || IsOp(call, "pld.tile.put")) {
      return index >= 3 ? Role::Workspace : Role::Payload;
    }
    return Role::Payload;
  }
  if (signature == Signature::Reduction) return index == 0 ? Role::Payload : Role::Workspace;
  if (signature == Signature::RowExpandAdd) return index == 2 ? Role::Workspace : Role::Payload;
  if (signature == Signature::Expand) {
    // Only the vector is emitted as an input. The first tile supplies the result shape.
    return index == 0 ? Role::Descriptor : Role::Payload;
  }
  if (signature == Signature::MergeSort) {
    return index + 1 == call->args_.size() ? Role::Workspace : Role::Payload;
  }
  if (signature == Signature::Mgather) {
    // Only Mat element mode has a shaped operand at position 2. Mat row mode
    // uses a valid-shape tuple there, which is not a storage operand.
    if (index < 2) return Role::Payload;
    if (index == 2 && AsTensorTypeLike(call->args_[index]->GetType())) return Role::Workspace;
    return Role::Unknown;
  }
  if (entry.IsWorkspaceArg(index) || entry.GetLaneInvariantArgKind(index) == LaneInvariantArg::Scratch ||
      (IsOp(call, "tile.ci") && index == 2) || (IsOp(call, "tile.transpose") && index == 3)) {
    return Role::Workspace;
  }
  if (IsOp(call, "tile.load") && index == 0) return Role::Payload;
  if (signature == Signature::Payload) return Role::Payload;
  if (signature == Signature::Functional && As<TileType>(call->args_[index]->GetType())) {
    return Role::Payload;
  }
  return Role::Unknown;
}

void DescribeArgument(const CallPtr& call, const OpRegistryEntry& entry, Signature signature,
                      SlotEffects& slot) {
  slot.role = ArgumentRole(call, entry, signature, slot.index);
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
  if (slot.index != 0) return;
  if (IsOp(call, "tile.assemble")) slot.read = Effect::Unknown;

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

// The allocator sees Tile IR on both paths. LowerTileToBuffer keeps the
// axis inputs in order and appends the destination. Transpose drops the
// two axis scalars, placing logical scratch 3 at physical argument 1.
void ApplyBufferRecipe(const CallPtr& call, OperationEffects& effects) {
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
    slot.role = entry.IsWorkspaceArg(physical) ? Role::Workspace : Role::Payload;
    const auto& access = entry.GetBufferArgEffect(physical);
    // Metadata reads describe the handle, not the incoming scratch payload.
    slot.read = access.data == BufferAccess::Read || access.data == BufferAccess::ReadWrite ? Effect::Always
                                                                                            : Effect::Never;
    slot.write = access.data == BufferAccess::Write || access.data == BufferAccess::ReadWrite ? Effect::Always
                                                                                              : Effect::Never;
  }
}

void ApplyLowering(const CallPtr& call, const backend::Backend& backend, bool use_buffer_ir,
                   OperationEffects& effects) {
  if (use_buffer_ir) {
    const auto* spec = backend.GetExtension<backend::AscendBufferIrSpec>();
    if (spec && spec->supports_selection) ApplyBufferRecipe(call, effects);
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

// Classify each occurrence before consulting storage. A known role can still
// have unresolved directions, independently of other operands or the pipe.
OperationEffects DescribeOperation(const ExprPtr& operation, const std::vector<VarPtr>& results,
                                   const backend::Backend& backend, bool use_buffer_ir) {
  OperationEffects effects;
  const auto call = As<Call>(operation);
  const auto submit = As<Submit>(operation);
  const auto* entry = call ? LookupOpEntry(call->op_) : nullptr;
  if (entry) {
    effects.evidence = entry->GetExecutionMemoryAccessEvidence();
    effects.pipe = backend.TryInferPipe(call);
  }

  const bool no_access = effects.evidence == ExecutionMemoryAccessEvidence::NoAccess;
  const bool can_describe = entry && !no_access && entry->GetIRStage() == OpIRStage::Functional;
  const Signature signature = can_describe ? ResolveSignature(call, *entry) : Signature::Unknown;
  // Session creation reads the opaque communication context. Native waits
  // poll the completion queue using dispatch state outside the storage slots.
  // A deferred wait hands completion to the task and is not a local wait.
  effects.may_have_unlisted_effects = (!no_access && signature == Signature::Unknown) ||
                                      IsOp(call, "pld.system.make_session") ||
                                      IsOp(call, "pld.system.wait_event");
  // Transfer signatures identify operand effects, not when a peer or DMA
  // engine releases local storage. An opaque call or Submit also remains open.
  if (signature == Signature::Synchronization) {
    effects.ordering = Ordering::Explicit;
  } else if (no_access || (signature != Signature::Unknown && signature != Signature::Transfer)) {
    effects.ordering = Ordering::None;
  }
  auto record = [&](SlotEffects slot) {
    if (no_access) {
      slot.role = Role::Descriptor;
      slot.read = slot.write = Effect::Never;
    }
    if (slot.role == Role::Unknown) effects.may_have_unlisted_effects = true;
    effects.slots.push_back(std::move(slot));
  };
  const auto& args = call ? call->args_ : submit->args_;
  for (size_t i = 0; i < args.size(); ++i) {
    const bool session = signature == Signature::Transfer && entry->GetMutableSessionArg() == i;
    if (!session && !As<ShapedType>(args[i]->GetType())) continue;
    SlotEffects slot{i, false, AsVarLike(args[i])};
    if (can_describe) {
      DescribeArgument(call, *entry, signature, slot);
    }
    record(std::move(slot));
  }
  const auto tuple = As<TupleType>(operation->GetType());
  const auto tuple_aliases = call && tuple ? TupleResultAliasOperands(call) : std::vector<ExprPtr>{};
  for (size_t i = 0; i < results.size(); ++i) {
    // A direct return or evaluation still computes a result without an SSA binding.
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
    if (slot.aliased_argument) {
      slot.role = Role::Payload;
      slot.read = slot.write = Effect::Never;
    } else if (signature != Signature::Unknown && As<TileType>(type)) {
      slot.role = Role::Payload;
      slot.read = Effect::Never;
      slot.write = Effect::Always;
    }
    record(std::move(slot));
  }
  if (can_describe) ApplyLowering(call, backend, use_buffer_ir, effects);
  return effects;
}

class SiteCollector : public IRVisitor {
 public:
  SiteCollector(const TupleResultElements& tuple_results, const backend::Backend& backend, bool use_buffer_ir)
      : tuple_results_(tuple_results), backend_(backend), use_buffer_ir_(use_buffer_ir) {}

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
    sites_.push_back(
        {operation, result, global_order_, current_path_,
         DescribeOperation(operation, ResolveCallResults(operation, result), backend_, use_buffer_ir_)});
  }

  const TupleResultElements& tuple_results_;
  const backend::Backend& backend_;
  const bool use_buffer_ir_;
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
  return SiteCollector(tuple_result_collector.Elements(), backend, use_buffer_ir).Collect(func->body_);
}

}  // namespace pypto::ir::dsa_adapter
