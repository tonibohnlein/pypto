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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "memory_reuse/internal.h"
#include "memory_reuse/storage.h"
#include "pypto/backend/ascend/ascend_buffer_ir_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/backend/common/buffer_axis_recipes.h"
#include "pypto/backend/common/buffer_conversion_recipes.h"
#include "pypto/backend/common/buffer_elementwise_recipes.h"
#include "pypto/backend/common/buffer_indexed_recipes.h"
#include "pypto/backend/common/buffer_scalar_recipes.h"
#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/backend/common/buffer_transpose_recipe.h"
#include "pypto/backend/common/buffer_type_support.h"
#include "pypto/backend/common/buffer_view_semantics.h"
#include "pypto/codegen/gm_pipe_layout_evidence.h"
#include "pypto/core/error.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/blocked_store_descriptor.h"
#include "pypto/ir/transforms/utils/buffer_acc_trim_analysis.h"
#include "pypto/ir/transforms/utils/buffer_active_domain_analysis.h"
#include "pypto/ir/transforms/utils/buffer_indexed_analysis.h"
#include "pypto/ir/transforms/utils/buffer_ir_selection.h"
#include "pypto/ir/transforms/utils/buffer_minimum_fillpad_analysis.h"
#include "pypto/ir/transforms/utils/buffer_runtime_valid_analysis.h"
#include "pypto/ir/transforms/utils/buffer_scalar_staging.h"
#include "pypto/ir/transforms/utils/buffer_tuple_results.h"
#include "pypto/ir/transforms/utils/buffer_valid_analysis.h"
#include "pypto/ir/transforms/utils/buffer_view_analysis.h"
#include "pypto/ir/transforms/utils/compact_sync_analysis.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/loop_step_qualification.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/multi_buffer_geometry.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/per_kernel_memory_planner.h"
#include "pypto/ir/transforms/utils/slot_index_qualification.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/backend/common/blocked_store_support.h"
#include "src/ir/transforms/a5_dma_pilot.h"
#include "src/ir/transforms/buffer_ir_admission.h"

namespace pypto {
namespace ir {
namespace {

bool HasSlotStorage(const ExprPtr& expr) {
  const auto tile = As<TileType>(expr->GetType());
  const auto memory = tile ? tile->memref_.value_or(nullptr) : nullptr;
  return memory && (memory->slot_count_ > 1 || memory->slot_index_);
}

bool HasDynamicSlot(const ExprPtr& expr) {
  const auto tile = As<TileType>(expr->GetType());
  const auto memory = tile ? tile->memref_.value_or(nullptr) : nullptr;
  return memory && memory->slot_index_ && !As<ConstInt>(*memory->slot_index_);
}

// Capability is decided before any Buffer-specific storage mutation. This is
// deliberately narrower than the explicit low-level lowering API. No exception
// is interpreted as an unsupported capability: malformed selected IR must fail.
class BufferKernelSupport : public IRVisitor {
 public:
  explicit BufferKernelSupport(const FunctionPtr& function, const BufferAccTrimAnalysis& acc_trims,
                               const std::vector<int>& positive_formals, const backend::Backend* target)
      : target_(target),
        acc_trims_(acc_trims),
        function_(function),
        core_(function->func_type_),
        body_(function->body_),
        lane_returns_(cross_core_pipe::TerminalPeerLaneReturns(function)),
        addressed_(GetFunctionMemoryPlanner(function) != MemoryPlanner::PtoAS),
        return_types_(function->return_types_),
        views_(function->body_),
        indexed_(function->body_),
        tuples_(function->body_) {
    step_proof_.BindCallerParameters(function, positive_formals);
    for (size_t i = 0; i < function->params_.size(); ++i) {
      const auto& param = function->params_[i];
      if (As<TensorType>(param->GetType())) {
        tensor_aliases_.emplace(param.get(), param);
        directions_.emplace(param.get(), function->param_directions_[i]);
      }
    }
  }

  BufferAdmission admission;
  bool has_load = false;
  bool has_fill = false;
  bool has_store = false;
  bool has_scalar_write = false;
  bool has_peer_setup = false;
  bool has_peer_payload = false;
  bool has_authored_flags = false;
  bool guarded_minimum_fillpad = false;
  std::vector<int> required_positive_formals;

  bool HasSlotFamilies() const { return !slot_descriptors_.empty(); }

  // Both addressed planners can start a ring at the end of another allocation
  // in its pool. Selection precedes placement, so require the pool's allocation
  // sizes to preserve the native alignment in every placement order.
  bool HasAlignedSlotBases() const {
    return std::all_of(slot_alignments_.begin(), slot_alignments_.end(), [&](const auto& requirement) {
      const auto sizes = allocation_granularity_.find(requirement.first);
      return sizes != allocation_granularity_.end() && sizes->second % requirement.second == 0;
    });
  }

  static bool ConstantEquals(const ExprPtr& value, int64_t expected) {
    const auto constant = As<ConstInt>(value);
    return constant && constant->value_ == expected;
  }

  static bool SameShape(const std::vector<ExprPtr>& lhs, const std::vector<ExprPtr>& rhs) {
    return lhs.size() == rhs.size() &&
           std::equal(lhs.begin(), lhs.end(), rhs.begin(),
                      [](const ExprPtr& a, const ExprPtr& b) { return structural_equal(a, b); });
  }

  static bool StaticShape(const std::vector<ExprPtr>& shape) {
    if (shape.size() == 1) {
      return As<ConstInt>(shape[0]) && As<ConstInt>(shape[0])->value_ > 1;
    }
    return shape.size() == 2 && As<ConstInt>(shape[0]) && As<ConstInt>(shape[1]) &&
           As<ConstInt>(shape[0])->value_ > 0 && As<ConstInt>(shape[1])->value_ > 1;
  }

  void CheckType(const TypePtr& type) {
    if (!checked_types_.insert(type.get()).second) return;
    if (auto tile = As<TileType>(type)) {
      const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
      const bool column = backend::IsColumnVectorBufferTile(tile, view);
      if (column && NeedsRuntimeBufferValid(tile)) {
        // Runtime column/row aliases use separately owned metadata objects at
        // proved placed addresses. Native addressless reinterpretation has no
        // corresponding metadata export; retain Functional IR before planning.
        admission.Require(GetFunctionMemoryPlanner(function_) != MemoryPlanner::PtoAS,
                          BufferAdmissionProperty::TypeLayout);
      }
      if (!column && !StaticShape(tile->shape_)) {
        admission.Require(false, BufferAdmissionProperty::TileShape);
        return;
      }
      const auto cols = As<ConstInt>(tile->shape_.back())->value_;
      const auto space = tile->GetMemorySpace();
      const bool one_d = tile->shape_.size() == 1;
      if (one_d && space && backend::IsMatrixBufferSpace(*space)) {
        admission.Require(false, BufferAdmissionProperty::TypeLayout);
        return;
      }
      if (space && backend::IsMatrixBufferSpace(*space)) {
        const auto box = tile_view_semantics::GetBoxedTileAlignment(view, tile->dtype_);
        const bool full_valid = view.valid_shape.empty() || SameShape(view.valid_shape, tile->shape_);
        const auto rows = As<ConstInt>(tile->shape_.front())->value_;
        const auto valid_rows =
            As<ConstInt>(view.valid_shape.empty() ? tile->shape_.front() : view.valid_shape.front());
        admission.Require(
            backend::IsMatrixBufferDtype(*space, tile->dtype_) && box &&
                (view.fractal == (*space == MemorySpace::Acc ? 1024 : 512)) &&
                (view.blayout == TileLayout::row_major || view.blayout == TileLayout::col_major) &&
                backend::SupportsMatrixBufferPadding(*space, tile->dtype_, view.pad, full_valid) &&
                backend::SupportsMatrixBufferCompact(*space, tile->dtype_, view.compact, rows,
                                                     valid_rows ? valid_rows->value_ : -1) &&
                view.stride.empty(),
            BufferAdmissionProperty::TypeLayout);
        if (box)
          admission.Require(As<ConstInt>(tile->shape_[0])->value_ % box->rows == 0 && cols % box->cols == 0,
                            BufferAdmissionProperty::TypeLayout);
      } else if (column) {
        const auto rows = As<ConstInt>(tile->shape_[0])->value_;
        admission.Require(
            view.stride.empty() || (view.stride.size() == 2 && ConstantEquals(view.stride[0], 1) &&
                                    ConstantEquals(view.stride[1], rows)),
            BufferAdmissionProperty::TypeLayout);
      } else {
        const bool padded = backend::IsFullPaddedVec(tile, view) || backend::IsEmptyPaddedVec(tile, view) ||
                            backend::IsMinimumPaddedVecRowPrefix(tile, view);
        // Pad mode belongs to a native tile object. Only placed plans can
        // declare independent metadata objects for reused padded storage.
        admission.Require(!padded || GetFunctionMemoryPlanner(function_) != MemoryPlanner::PtoAS,
                          BufferAdmissionProperty::TypeLayout);
        admission.Require((padded || backend::IsDenseVecBufferTile(tile, view)) &&
                              cols % (256 / tile->dtype_.GetBit()) == 0,
                          BufferAdmissionProperty::TypeLayout);
        admission.Require(view.stride.empty() ||
                              (one_d ? (view.stride.size() == 1 && ConstantEquals(view.stride[0], 1))
                                     : (view.stride.size() == 2 && ConstantEquals(view.stride[0], cols) &&
                                        ConstantEquals(view.stride[1], 1))),
                          BufferAdmissionProperty::TypeLayout);
      }
      admission.Require(!view.start_offset || ConstantEquals(view.start_offset, 0),
                        BufferAdmissionProperty::TypeLayout);
      if (!view.valid_shape.empty()) {
        admission.Require(view.valid_shape.size() == tile->shape_.size(),
                          BufferAdmissionProperty::TypeLayout);
        for (size_t i = 0; admission.supported() && i < view.valid_shape.size(); ++i) {
          const auto valid = As<ConstInt>(view.valid_shape[i]);
          const auto scalar = As<ScalarType>(view.valid_shape[i]->GetType());
          admission.Require(valid
                                ? valid->value_ >= 0 && valid->value_ <= As<ConstInt>(tile->shape_[i])->value_
                                : (space == MemorySpace::Vec || acc_trims_.Qualifies(tile)) && scalar &&
                                      (scalar->dtype_ == DataType::INDEX || scalar->dtype_.IsSignedInt()),
                            BufferAdmissionProperty::TypeLayout);
          if (space != MemorySpace::Vec && !acc_trims_.Qualifies(tile))
            admission.Require(valid && valid->value_ > 0, BufferAdmissionProperty::TypeLayout);
          if (column && i == 1)
            admission.Require(valid && valid->value_ == 1, BufferAdmissionProperty::TypeLayout);
        }
      }
      if (const auto memory = tile->memref_.value_or(nullptr)) {
        admission.Require(!memory->is_pinned_, BufferAdmissionProperty::TypeLayout);
        if (memory->slot_count_ > 1 || memory->slot_index_)
          admission.Require(QualifySlot(tile, memory), BufferAdmissionProperty::SlotGeometry);
      }
    } else if (auto tensor = As<TensorType>(type)) {
      if (backend::IsBufferScalarGMSource(tensor)) return;
      if (tensor->shape_.size() == 5 && tensor->tensor_view_ &&
          (tensor->tensor_view_->layout == TensorLayout::NC1HWC0 ||
           tensor->tensor_view_->layout == TensorLayout::NZ)) {
        const auto& view = *tensor->tensor_view_;
        admission.Require(view.pad == PadValue::null &&
                              (view.valid_shape.empty() || SameShape(view.valid_shape, tensor->shape_)) &&
                              std::all_of(tensor->shape_.begin(), tensor->shape_.end(),
                                          [](const auto& dim) {
                                            const auto value = As<ConstInt>(dim);
                                            return value && value->value_ > 0;
                                          }),
                          BufferAdmissionProperty::TypeLayout);
        return;
      }
      admission.Require(
          backend::IsBufferTensorShape(tensor->shape_) &&
              (backend::IsDenseBufferTransferDtype(tensor->dtype_) || tensor->dtype_ == DataType::INT8),
          BufferAdmissionProperty::TypeLayout);
      for (const auto& dim : tensor->shape_) {
        if (!As<ConstInt>(dim)) VisitExpr(dim);
      }
      if (admission.supported() && tensor->tensor_view_) {
        const auto& view = *tensor->tensor_view_;
        admission.Require(view.layout == TensorLayout::ND && view.pad == PadValue::null,
                          BufferAdmissionProperty::TypeLayout);
        admission.Require(view.valid_shape.empty() || SameShape(view.valid_shape, tensor->shape_),
                          BufferAdmissionProperty::TypeLayout);
        if (tensor->shape_.size() == 1) {
          admission.Require(
              view.stride.empty() || (view.stride.size() == 1 && ConstantEquals(view.stride[0], 1)),
              BufferAdmissionProperty::TypeLayout);
        } else {
          const auto rows = As<ConstInt>(tensor->shape_[0]);
          const auto cols = As<ConstInt>(tensor->shape_[1]);
          const auto row_stride = view.stride.size() == 2 ? As<ConstInt>(view.stride[0]) : nullptr;
          const bool single_row = rows && rows->value_ == 1;
          const bool pitched_vec = core_ == FunctionType::AIV && backend::HasA2A3LocalSyncRecipes(target_) &&
                                   backend::IsA2A3PitchedNdGmTensor(tensor);
          admission.Require(pitched_vec || view.stride.empty() ||
                                (view.stride.size() == 2 && ConstantEquals(view.stride[1], 1) &&
                                 (structural_equal(view.stride[0], tensor->shape_[1]) ||
                                  (single_row && cols && row_stride && row_stride->value_ >= cols->value_))),
                            BufferAdmissionProperty::TypeLayout);
        }
      }
    } else if (!As<ScalarType>(type) && !As<PtrType>(type) && !As<VoidType>(type) && !As<TupleType>(type)) {
      admission.Require(false, BufferAdmissionProperty::TypeLayout);
    }
  }

  void VisitExpr(const ExprPtr& expr) override {
    if (!admission.supported() || !expr) return;
    auto context = admission.At(expr.get());
    if (const auto tile = As<TileType>(expr->GetType()); tile && !live_peer_borrows_.empty()) {
      // Runtime-valid operations can introduce control flow during Buffer lowering.
      const auto valid = ValidShape(tile);
      admission.Require(std::all_of(valid.begin(), valid.end(),
                                    [](const ExprPtr& e) { return As<ConstInt>(e) != nullptr; }),
                        BufferAdmissionProperty::PeerTransport);
    }
    if (As<TupleGetItemExpr>(expr) || As<Submit>(expr) || As<Pow>(expr)) {
      admission.Require(false, BufferAdmissionProperty::ExpressionForm);
      return;
    }
    const auto physical_result = assigned_slot_types_.find(expr.get());
    // The authored operations carry legacy UnknownType; assignments and
    // actual operands still go through ordinary type admission.
    const auto call = As<Call>(expr);
    if (!op_predicates::IsInitializePipe(call) && !op_predicates::IsTPush(call) &&
        !op_predicates::IsTPop(call) && !op_predicates::IsTFree(call) &&
        !cross_core_pipe::IsHardMixedSyncAll(call) && !cross_core_pipe::IsAuthoredGMProtocolCall(call) &&
        !IsOp(call, "system.set_flag") && !IsOp(call, "system.wait_flag")) {
      CheckType(physical_result == assigned_slot_types_.end() ? expr->GetType() : physical_result->second);
    }
    if (const auto var = AsVarLike(expr)) {
      if (As<TupleType>(var->GetType())) {
        admission.Require(false, BufferAdmissionProperty::ExpressionForm);
        return;
      }
      if (const auto tile = As<TileType>(var->GetType())) {
        if (const auto memory = tile->memref_.value_or(nullptr)) {
          const auto offset = As<ConstInt>(memory->byte_offset_);
          const auto view = views_.Get(var);
          // Only a slice with a known typed parent can carry a symbolic
          // member offset. Allocation origins themselves remain static.
          if (memory->slot_count_ > 1 || memory->slot_index_) {
            const auto index = memory->slot_index_.value_or(nullptr);
            admission.Require(index && !view.window, BufferAdmissionProperty::ExpressionForm);
            ExprPtr previous;
            if (admission.supported() && !loop_slots_.Allows(memory->base_.get(), index, &previous)) {
              admission.Require(CanMaterializeFixedSlots(tile, memory, previous, index),
                                BufferAdmissionProperty::ExpressionForm);
            }
          } else {
            admission.Require(offset ? offset->value_ >= 0 && offset->value_ % 32 == 0
                                     : view.window && view.root && view.row_bytes.has_value(),
                              BufferAdmissionProperty::ExpressionForm);
          }
        }
      }
    }
    IRVisitor::VisitExpr(expr);
  }

  void VisitStmt(const StmtPtr& stmt) override {
    if (!admission.supported()) return;
    const auto assign = As<AssignStmt>(stmt);
    const auto call = assign ? As<Call>(assign->value_) : nullptr;
    auto context = admission.At(call ? static_cast<const IRNode*>(call.get()) : stmt.get());
    if (!As<SeqStmts>(stmt) && !As<AssignStmt>(stmt) && !As<EvalStmt>(stmt) && !As<ReturnStmt>(stmt) &&
        !As<IfStmt>(stmt) && !As<ForStmt>(stmt) && !As<WhileStmt>(stmt)) {
      admission.Require(false, BufferAdmissionProperty::StatementForm);
      return;
    }
    IRVisitor::VisitStmt(stmt);
  }

 protected:
  void VisitVarLike_(const VarPtr&) override {}

  void VisitBinaryExpr_(const BinaryExprPtr& expr) override {
    admission.Require(!GetScalarDtype(expr).IsUnsignedInt() && !GetScalarDtype(expr->left_).IsUnsignedInt() &&
                          !GetScalarDtype(expr->right_).IsUnsignedInt(),
                      BufferAdmissionProperty::ScalarArithmetic);
    IRVisitor::VisitBinaryExpr_(expr);
  }

  void VisitUnaryExpr_(const UnaryExprPtr& expr) override {
    const auto source = GetScalarDtype(expr->operand_);
    const auto target = GetScalarDtype(expr);
    if (As<Cast>(expr)) {
      admission.Require((!source.IsUnsignedInt() && !target.IsUnsignedInt()) || source == DataType::INDEX ||
                            source == target ||
                            (!source.IsFloat() && target != DataType::INDEX && !target.IsFloat() &&
                             source.GetBit() == target.GetBit()),
                        BufferAdmissionProperty::ScalarArithmetic);
    } else {
      admission.Require(!source.IsUnsignedInt() && !target.IsUnsignedInt(),
                        BufferAdmissionProperty::ScalarArithmetic);
    }
    IRVisitor::VisitUnaryExpr_(expr);
  }

  void VisitStmt_(const AssignStmtPtr& assign) override {
    const auto definition = As<Call>(assign->value_);
    if (op_predicates::IsTPop(definition)) {
      peer_views_.insert(assign->var_.get());
      live_peer_borrows_.insert(assign->var_.get());
    } else if (!peer_views_.empty() &&
               peer_views_.count(AsVarLike(op_predicates::GetBufferAliasSource(assign->value_)).get())) {
      peer_views_.insert(assign->var_.get());
    }
    if (IsIdentityTileSlice(assign)) {
      const auto source = As<Call>(assign->value_)->args_[0];
      VisitExpr(assign->var_);
      VisitExpr(source);
      const auto alias = StableAlias(source);
      matrix_aliases_.emplace(assign->var_.get(), alias ? alias : assign->var_);
      return;
    }
    if (As<TupleType>(assign->var_->GetType())) {
      const auto result = tuples_.Get(assign->var_);
      admission.Require(result && result->call == assign->value_, BufferAdmissionProperty::StatementForm);
      if (result && admission.supported()) {
        for (const auto& output : result->outputs) {
          CheckType(output->GetType());
          admission.Require(!addressed_ || !HasDynamicSlot(output), BufferAdmissionProperty::SlotGeometry);
        }
        VisitExpr(result->call);
      }
      return;
    }
    if (tuples_.IsProjection(assign)) {
      VisitExpr(assign->var_);
      return;
    }
    if (const auto call = As<Call>(assign->value_)) {
      const auto source = As<TileType>(call->GetType());
      const auto result = As<TileType>(assign->var_->GetType());
      const auto source_memory = source ? source->memref_.value_or(nullptr) : nullptr;
      const auto result_memory = result ? result->memref_.value_or(nullptr) : nullptr;
      if (source_memory && source_memory->slot_index_ && source_memory->size_ == 0) {
        // InitMemRef resolves assignment destinations, while operation result
        // types may retain their frontend slot template. Lowering obtains the
        // physical descriptor from that destination. Accept only an identical
        // logical template bound to the same resolved family and selector.
        // The template may remain pinned: InitMemRef clears that declaration
        // marker only on the destination and preserves isolation on tile.alloc.
        if (!ConstantEquals(source_memory->byte_offset_, 0) || !result_memory ||
            !result_memory->slot_index_ || source_memory->base_ != result_memory->base_ ||
            source_memory->slot_count_ != result_memory->slot_count_ ||
            !structural_equal(*source_memory->slot_index_, *result_memory->slot_index_) ||
            !structural_equal(CloneTypeWithoutMemRef(source), CloneTypeWithoutMemRef(result))) {
          admission.Require(false, BufferAdmissionProperty::OperationRecipe);
          return;
        }
        assigned_slot_types_.emplace(call.get(), result);
      }
    }
    if (auto call = As<Call>(assign->value_); IsOp(call, "tile.matmul_acc") && call->args_.size() >= 3) {
      const auto output = As<TileType>(assign->var_->GetType());
      const auto memory = output ? output->memref_.value_or(nullptr) : nullptr;
      if (memory && (memory->slot_count_ > 1 || memory->slot_index_)) {
        const auto lhs = As<TileType>(call->args_[1]->GetType());
        const auto rhs = As<TileType>(call->args_[2]->GetType());
        if (!lhs || !rhs) {
          admission.Require(false, BufferAdmissionProperty::OperationRecipe);
          return;
        }
        const auto output_valid = ValidShape(output);
        const auto lhs_valid = ValidShape(lhs);
        const auto rhs_valid = ValidShape(rhs);
        // A narrowed product needs a write view; the initial slot adapter keeps
        // one complete descriptor rather than manufacturing partial slot aliases.
        admission.Require(output_valid.size() == 2 && lhs_valid.size() == 2 && rhs_valid.size() == 2 &&
                              structural_equal(output_valid[0], lhs_valid[0]) &&
                              structural_equal(output_valid[1], rhs_valid[1]),
                          BufferAdmissionProperty::OperationRecipe);
      }
    }
    if (auto call = As<Call>(assign->value_); IsOp(call, "tile.alloc") && call->args_.size() == 2) {
      if (auto capacity = As<ConstInt>(call->args_[1]); capacity && capacity->value_ > 0) {
        const auto bytes = static_cast<uint64_t>(capacity->value_);
        allocation_capacities_.emplace(assign->var_.get(), bytes);
        if (const auto space = As<ConstInt>(call->args_[0])) {
          auto& granularity = allocation_granularity_[static_cast<MemorySpace>(space->value_)];
          granularity = std::gcd(granularity, bytes);
        }
      }
    }
    const auto* previous_definition = scalar_definition_;
    scalar_definition_ = As<Call>(assign->value_).get();
    IRVisitor::VisitStmt_(assign);
    scalar_definition_ = previous_definition;
    if (!admission.supported()) return;
    if (const auto call = As<Call>(assign->value_); IsOp(call, "tile.write")) {
      admission.Require(backend::LogicalScalarWriteSharesStorage(call, assign->var_->GetType()),
                        BufferAdmissionProperty::OperationRecipe);
    }
    if (As<ScalarType>(assign->var_->GetType())) {
      scalar_multiples_.emplace(assign->var_.get(), KnownAlignmentMultiple(assign->value_));
      step_proof_.Define(assign->var_, assign->value_);
    }
    if (IsMatrixType(assign->var_->GetType())) {
      ExprPtr source = assign->value_;
      if (auto call = As<Call>(source);
          call && (IsOp(call, "tile.matmul_acc") || IsOp(call, "tile.transpose_view") ||
                   IsOp(call, "tile.assemble"))) {
        source = call->args_[0];
        if (IsOp(call, "tile.assemble") && !call->args_.empty()) {
          const auto target = As<TileType>(call->args_[0]->GetType());
          const auto dest = As<TileType>(assign->var_->GetType());
          const auto target_mem = target ? target->memref_.value_or(nullptr) : nullptr;
          const auto dest_mem = dest ? dest->memref_.value_or(nullptr) : nullptr;
          if (target_mem && dest_mem && !structural_equal(target_mem, dest_mem)) {
            // Only a full overwrite can discard the old target. The result
            // then names fresh storage rather than aliasing the target.
            admission.Require(
                backend::ClassifyA2A3AccReluAssemble(call) == backend::MatrixInsertCoverage::Full,
                BufferAdmissionProperty::MatrixRecipe);
            source = assign->var_;
          }
        }
      }
      const auto alias = StableAlias(source);
      matrix_aliases_.emplace(assign->var_.get(), alias ? alias : assign->var_);
      return;
    }
    if (!As<TensorType>(assign->var_->GetType())) return;
    ExprPtr source = assign->value_;
    if (auto call = As<Call>(source); IsSupportedBufferStoreCall(call)) {
      source = call->args_[2];
    }
    auto var = AsVarLike(source);
    auto alias = tensor_aliases_.find(var.get());
    if (alias != tensor_aliases_.end()) tensor_aliases_.emplace(assign->var_.get(), alias->second);
  }

  void VisitStmt_(const EvalStmtPtr& eval) override {
    if (auto call = As<Call>(eval->expr_); IsOp(call, "tile.set_validshape") || IsOp(call, "tile.read")) {
      // Conversion needs the original SSA result carrying the new metadata
      // or the scalar value. A discarded read remains an effectful payload;
      // neither synthesize a dummy result nor erase it during selection.
      admission.Require(false, BufferAdmissionProperty::OperationRecipe);
      return;
    }
    const auto* original = evaluation_;
    evaluation_ = As<Call>(eval->expr_).get();
    IRVisitor::VisitStmt_(eval);
    evaluation_ = original;
  }

  void VisitStmt_(const ReturnStmtPtr& ret) override {
    // Buffer lowering erases store-result and plain GM aliases. Its codegen ABI
    // requires the resulting parameter type to match the declared result,
    // including TensorView metadata introduced by earlier frontend passes.
    if ((region_ && ret != lane_returns_.first && ret != lane_returns_.second) ||
        ret->value_.size() != return_types_.size()) {
      admission.Require(false, BufferAdmissionProperty::OperationRecipe);
      return;
    }
    for (size_t i = 0; i < ret->value_.size(); ++i) {
      auto value = AsVarLike(ret->value_[i]);
      auto alias = tensor_aliases_.find(value.get());
      if (alias == tensor_aliases_.end() ||
          !structural_equal(CloneTypeWithoutMemRef(alias->second->GetType()),
                            CloneTypeWithoutMemRef(return_types_[i]))) {
        admission.Require(false, BufferAdmissionProperty::OperationRecipe);
        return;
      }
      // The pipe address has no tensor view. Check its identity and result
      // type above, but do not apply the rank-two transfer rules to it.
      if (value.get() != workspace) {
        CheckType(return_types_[i]);
        VisitExpr(value);
      }
    }
  }

  void VisitStmt_(const IfStmtPtr& branch) override {
    VisitExpr(branch->condition_);
    Region then_region(branch->return_vars_);
    CheckRegion(branch->then_body_, then_region);
    Region else_region(branch->return_vars_);
    if (branch->HasElse()) CheckRegion(branch->else_body_, else_region);
    for (size_t i = 0; admission.supported() && i < branch->return_vars_.size(); ++i) {
      const auto& result = branch->return_vars_[i];
      CheckRegionType(result->GetType());
      if (NeedsStableAlias(result->GetType())) {
        const auto& alias = then_region.aliases[i];
        if (!AliasesAgree(alias, else_region.aliases[i])) {
          admission.Require(false, BufferAdmissionProperty::OperationRecipe);
          return;
        }
        AliasMap(result->GetType()).emplace(result.get(), alias);
      }
    }
  }

  void VisitControlFlowBody(const ControlFlowBodyPtr& yield) override {
    VisitStmt(yield->stmts_);
    if (yield->yield_values_.empty()) return;
    if (!region_ || yield->yield_values_.size() != region_->results.size()) {
      admission.Require(false, BufferAdmissionProperty::OperationRecipe);
      return;
    }
    region_->yielded = true;
    for (size_t i = 0; admission.supported() && i < yield->yield_values_.size(); ++i) {
      CheckRegionType(region_->results[i]->GetType());
      VisitExpr(yield->yield_values_[i]);
      CheckRegionValid(yield->yield_values_[i]->GetType(), region_->results[i]->GetType());
      // A region result cannot export a branch-local window handle. Window
      // carries require scalar metadata and explicit reconstruction first.
      admission.Require(!views_.IsWindow(yield->yield_values_[i]), BufferAdmissionProperty::OperationRecipe);
      if (NeedsStableAlias(region_->results[i]->GetType())) {
        region_->aliases[i] = StableAlias(yield->yield_values_[i]);
        admission.Require(region_->aliases[i] != nullptr, BufferAdmissionProperty::OperationRecipe);
      }
    }
  }

  void VisitLoopStmt_(const LoopStmtPtr& loop) override {
    if (const auto counted = As<ForStmt>(loop)) {
      admission.Require(GetScalarDtype(counted->loop_var_) == DataType::INDEX,
                        BufferAdmissionProperty::OperationRecipe);
      for (const auto& bound : {counted->start_, counted->stop_, counted->step_}) {
        VisitExpr(bound);
        const auto dtype = GetScalarDtype(bound);
        admission.Require(dtype == DataType::INDEX || dtype.IsSignedInt(),
                          BufferAdmissionProperty::OperationRecipe);
      }
      // Buffer conversion preserves the original loop; it needs positivity, not
      // a numerical trip count. In particular get_block_num is positive by its
      // operation contract. Unknown signed scalar steps remain unqualified.
      admission.Require(step_proof_.IsPositive(counted->step_), BufferAdmissionProperty::LoopStep);
      if (const auto formal = step_proof_.CallerParameter(counted->step_)) {
        required_positive_formals.push_back(*formal);
      }
    }
    loop_slots_.EnterLoop();
    CheckLoop(loop);
    loop_slots_.ExitLoop();
  }

  void VisitExpr_(const SubmitPtr&) override {
    admission.Require(false, BufferAdmissionProperty::OperationRecipe);
  }
  void VisitExpr_(const CallPtr& call) override {
    if (As<GlobalVar>(call->op_)) {
      admission.Require(false, BufferAdmissionProperty::OperationRecipe);
      return;
    }
    const bool view_operation = IsOp(call, "tile.slice") || IsOp(call, "tile.assemble") ||
                                IsOp(call, "tile.reshape") || IsOp(call, "tile.reinterpret_view") ||
                                IsOp(call, "tile.transpose_view") || IsOp(call, "tile.set_validshape");
    if (view_operation && std::any_of(call->args_.begin(), call->args_.end(), HasSlotStorage)) {
      admission.Require(false, BufferAdmissionProperty::OperationRecipe);
      return;
    }
    // Storage membership and diagnostic origins do not affect Buffer IR eligibility.
    // Selection must reject other metadata that the final lowering cannot carry.
    if (!StripAttr(StripAttr(call->attrs_, kPipelineMembershipAttr), kPipelineOriginsAttr).empty()) {
      admission.Require(false, BufferAdmissionProperty::OperationRecipe);
      return;
    }
    if (cross_core_pipe::IsHardMixedSyncAll(call)) {
      admission.Require(scalar_definition_ != call.get(), BufferAdmissionProperty::OperationRecipe);
    } else if (IsOp(call, "system.set_flag") || IsOp(call, "system.wait_flag")) {
      has_authored_flags = true;
      admission.Require(evaluation_ == call.get(), BufferAdmissionProperty::OperationRecipe);
    } else if (cross_core_pipe::IsAuthoredGMProtocolCall(call)) {
      admission.Require(evaluation_ == call.get(), BufferAdmissionProperty::OperationRecipe);
      if (IsOp(call, "system.set_ffts")) {
        // Only the directly bound parameter may bypass tile-transfer type
        // admission. Every other use still traverses the ordinary type checks.
        const auto workspace = As<Var>(call->args_.front());
        admission.Require(directions_.count(workspace.get()) != 0, BufferAdmissionProperty::ParameterABI);
      }
      return;
    } else if (cross_core_pipe::IsPeerPipeSetup(call)) {
      has_peer_setup = true;
      if (IsOp(call, "system.reserve_buffer") || IsOp(call, "system.import_peer_buffer")) {
        admission.Require(scalar_definition_ == call.get(), BufferAdmissionProperty::PeerTransport);
      }
    } else if (op_predicates::IsTPush(call) || op_predicates::IsTPop(call) || op_predicates::IsTFree(call)) {
      has_peer_payload = true;
      if (op_predicates::IsTFree(call) && !call->args_.empty())
        live_peer_borrows_.erase(AsVarLike(call->args_[0]).get());
      // Buffer peer_free carries the split from its originating pop explicitly.
      // Tile effects can also be inspected before StampTfreeSplit has run.
      admission.Require(!op_predicates::IsTFree(call) || call->HasKwarg("split"),
                        BufferAdmissionProperty::PeerTransport);
    } else if (IsOp(call, "tile.load")) {
      has_load = true;
      const auto source_tensor = As<TensorType>(call->args_[0]->GetType());
      admission.Require(source_tensor && source_tensor->shape_.size() <= 2,
                        BufferAdmissionProperty::TransferTypes);
      const auto tile = As<TileType>(call->GetType());
      admission.Require(!tile || tile_view_semantics::GetEffectiveTileView(*tile).pad == PadValue::null,
                        BufferAdmissionProperty::TransferOptions);
      CheckTransferParameter(call, 0, true);
      CheckTransferTypes(call, true);
      if (const auto source = As<TensorType>(call->args_[0]->GetType()); source && source->shape_.size() == 1)
        admission.Require(backend::SupportsLogicalBufferScalarTransfer(call) ||
                              backend::SupportsLogicalVector1DBufferTransfer(call),
                          BufferAdmissionProperty::TransferTypes);
      const int cache = GetIntKwarg(call->kwargs_, "cache", static_cast<int>(CachePolicy::kDefault));
      admission.Require(
          cache == static_cast<int>(CachePolicy::kDefault) || cache == static_cast<int>(CachePolicy::kBypass),
          BufferAdmissionProperty::OperationRecipe);
    } else if (IsOp(call, "tile.store")) {
      has_store = true;
      const auto source = As<TileType>(call->args_[0]->GetType());
      const auto destination = As<TensorType>(call->args_[2]->GetType());
      const auto blocked = call->args_.size() == 4 && destination && destination->shape_.size() == 5
                               ? DescribeBlockedStore(source, destination, As<MakeTuple>(call->args_[1]),
                                                      As<MakeTuple>(call->args_[3]))
                               : std::nullopt;
      if (blocked) {
        // Only a proof from the original enclosing loop/SSA definitions may
        // admit a symbolic C1 window. Construct this index once and only for
        // functions that actually contain a blocked store.
        if (!blocked_facts_) {
          const auto program = std::make_shared<Program>(std::vector<FunctionPtr>{function_},
                                                         "BlockedStoreAdmission", function_->span_);
          blocked_facts_ = std::make_unique<scalar_offset_facts::ScalarOffsetFactStore>(program);
        }
        admission.Require(BlockedStoreOffsetsInBounds(*blocked, blocked_facts_->Facts()),
                          BufferAdmissionProperty::TransferOptions);
      }
      // The Buffer store recipe uses the three-operand form; accept an explicit
      // rank-2 partition tuple matching the source tile's physical shape.
      admission.Require(blocked.has_value() || IsSupportedBufferStoreCall(call),
                        BufferAdmissionProperty::OperationRecipe);
      CheckTransferParameter(call, 2, false);
      if (!blocked) CheckTransferTypes(call, false);
      if (const auto destination = As<TensorType>(call->args_[2]->GetType());
          destination && destination->shape_.size() == 1)
        admission.Require(backend::SupportsLogicalBufferScalarTransfer(call) ||
                              backend::SupportsLogicalVector1DBufferTransfer(call),
                          BufferAdmissionProperty::TransferTypes);
      const auto store_source = As<TileType>(call->args_[0]->GetType());
      const auto store_destination = As<TensorType>(call->args_[2]->GetType());
      const auto pre_quant = GetOptionalDoubleKwarg(call->kwargs_, "pre_quant");
      if (blocked) {
        admission.Require(backend::SupportsBlockedAccStore(target_, core_, *blocked, store_source->dtype_,
                                                           store_destination->dtype_, pre_quant.has_value()),
                          BufferAdmissionProperty::TransferTypes);
      }
      const bool store_mode = store_source && store_destination &&
                              backend::SupportsBufferStoreMode(
                                  GetIntKwarg(call->kwargs_, "atomic", 0), store_source->GetMemorySpace(),
                                  store_source->dtype_, store_destination->dtype_);
      admission.Require(store_mode, BufferAdmissionProperty::AtomicStore);
      // Preserve the original conjunction's short-circuiting of kwarg checks.
      admission.Require(store_mode && (!blocked || GetIntKwarg(call->kwargs_, "atomic", 0) == 0) &&
                            GetIntKwarg(call->kwargs_, "st_phase", 0) == 0 &&
                            (!pre_quant || blocked.has_value()) &&
                            !GetKwargOr<bool>(call->kwargs_, "pre_relu", false) &&
                            GetIntKwarg(call->kwargs_, "cache", 0) == 0,
                        BufferAdmissionProperty::TransferOptions);
    } else if (IsOp(call, "tile.set_validshape")) {
      admission.Require(call->args_.size() == 3 && call->kwargs_.empty() &&
                            (As<TileType>(call->GetType())->GetMemorySpace() == MemorySpace::Vec ||
                             acc_trims_.Qualifies(call)),
                        BufferAdmissionProperty::OperationRecipe);
      if (admission.supported()) {
        const auto source = views_.Get(call->args_[0]);
        // A setter reconstructs the original slice. Relabelled windows have no
        // such coordinate recipe and need a separate typed-parent conversion.
        admission.Require(!peer_views_.count(AsVarLike(call->args_[0]).get()) &&
                              (!source.window || (source.root && source.slice)),
                          BufferAdmissionProperty::OperationRecipe);
      }
    } else if (IsOp(call, "tile.slice") || IsOp(call, "tile.assemble")) {
      if (IsOp(call, "tile.assemble") && !call->args_.empty())
        admission.Require(!peer_views_.count(AsVarLike(call->args_[0]).get()),
                          BufferAdmissionProperty::PeerTransport);
      CheckWindowCall(call);
    } else if (IsOp(call, "tile.reshape") || IsOp(call, "tile.reinterpret_view")) {
      const auto source = call->args_.empty() ? nullptr : As<TileType>(call->args_[0]->GetType());
      const auto destination = As<TileType>(call->GetType());
      const auto source_bytes = TileBytes(source);
      // Row reductions use a contiguous column descriptor, not a padded
      // row-major [R,1] box. The existing typed-root owner preserves its bytes
      // when the upstream layout resolver relabels it as a single dense row.
      const bool contiguous_window_relabel =
          views_.IsWindow(call->args_[0]) && views_.Get(call->args_[0]).offsets.has_value() &&
          backend::IsContiguousVectorReshape(backend::StaticLogicalBufferDescriptor(source),
                                             backend::StaticLogicalBufferDescriptor(destination));
      const bool vector_relabel =
          source && destination && IsOp(call, "tile.reshape") && views_.HasDenseRowPitch(call->args_[0]) &&
          ((!views_.IsWindow(call->args_[0]) &&
            (backend::IsContiguousVectorReshape(backend::StaticLogicalBufferDescriptor(source),
                                                backend::StaticLogicalBufferDescriptor(destination)) ||
             backend::SupportsLogicalContiguousVectorReshape(call))) ||
           contiguous_window_relabel);
      admission.Require(source && destination && source->GetMemorySpace() == MemorySpace::Vec &&
                            destination->GetMemorySpace() == MemorySpace::Vec &&
                            (vector_relabel || (source_bytes && source_bytes == TileBytes(destination) &&
                                                views_.HasDenseRowPitch(call->args_[0]) &&
                                                (!views_.IsWindow(call->args_[0]) ||
                                                 views_.Get(call->args_[0]).offsets.has_value()))),
                        BufferAdmissionProperty::OperationRecipe);
      if (IsOp(call, "tile.reshape")) {
        admission.Require(call->args_.size() == 2 && call->kwargs_.empty() && source && destination &&
                              source->dtype_ == destination->dtype_,
                          BufferAdmissionProperty::OperationRecipe);
      } else {
        admission.Require((call->args_.size() == 1 || call->args_.size() == 2) && call->kwargs_.size() == 1 &&
                              call->kwargs_[0].first == "dtype",
                          BufferAdmissionProperty::OperationRecipe);
      }
    } else if (IsOp(call, "tile.move") || IsOp(call, "tile.extract") || IsOp(call, "tile.transpose_view") ||
               IsOp(call, "tile.matmul") || IsOp(call, "tile.matmul_acc")) {
      CheckMatrixCall(call);
    } else if (IsOp(call, "tile.create")) {
      admission.Require(As<TileType>(call->GetType()) != nullptr, BufferAdmissionProperty::OperationRecipe);
    } else if (IsOp(call, "tile.get_block_idx") || IsOp(call, "tile.get_block_num") ||
               IsOp(call, "tile.get_subblock_idx")) {
      admission.Require(call->args_.empty() && call->kwargs_.empty(),
                        BufferAdmissionProperty::OperationRecipe);
    } else if (IsOp(call, "tensor.read")) {
      const auto scalar = As<ScalarType>(call->GetType());
      // Eligible opt-in DMA staging has already replaced the Tile read.
      // For a retained pointer read, autosync must separately prove visibility.
      const bool bypass = op_predicates::IsDCacheBypassRead(call);
      const bool recipe =
          bypass ? backend::SupportsBufferGMBypassRead(call->args_, core_ == FunctionType::AIV, target_)
                 : (core_ == FunctionType::AIC || core_ == FunctionType::AIV) &&
                       backend::SupportsBufferGMRead(call->args_) && call->kwargs_.empty();
      admission.Require(recipe && scalar_definition_ == call.get() && scalar &&
                            scalar->dtype_ == As<TensorType>(call->args_[0]->GetType())->dtype_,
                        BufferAdmissionProperty::OperationRecipe);
      if (admission.supported()) CheckTransferParameter(call, 0, /*load=*/true);
    } else if (IsOp(call, "tile.read") || IsOp(call, "tile.write")) {
      const auto* spec = target_ ? target_->GetExtension<backend::AscendBufferIrSpec>() : nullptr;
      admission.Require(core_ == FunctionType::AIV && spec && spec->supports_scalar_access &&
                            backend::SupportsLogicalBufferScalar(call) &&
                            (!IsOp(call, "tile.read") || scalar_definition_ == call.get()) &&
                            views_.HasDenseRowPitch(call->args_[0]),
                        BufferAdmissionProperty::OperationRecipe);
      if (admission.supported()) {
        if (!logical_validity_) {
          logical_validity_.emplace(function_, false, false, required_positive_formals);
        }
        admission.Require(logical_validity_->ProvesLogicalScalarPoint(call),
                          BufferAdmissionProperty::OperationRecipe);
      }
      // A qualified SetValue initializes the point consumed by a staged
      // scalar store; that leaf need not contain an unrelated load or fill.
      has_scalar_write |= admission.supported() && IsOp(call, "tile.write");
    } else if (IsOp(call, "tile.ci")) {
      admission.Require(backend::SupportsLogicalBufferCi(call) &&
                            (call->args_.size() < 3 || !views_.IsWindow(call->args_[2])),
                        BufferAdmissionProperty::OperationRecipe);
      has_fill = true;
    } else if (const auto* indexed = backend::FindLogicalBufferIndexedRecipe(call->op_->name_)) {
      admission.Require(
          backend::SupportsLogicalBufferIndexed(*indexed, call) &&
              (!indexed->scatter || indexed_.HasExclusiveZeroBase(call)) &&
              (!indexed->compare ||
               (!HasSlotStorage(call->args_[2]) && (!addressed_ || !HasDynamicSlot(call->args_[0])))),
          BufferAdmissionProperty::OperationRecipe);
      for (const auto& arg : call->args_)
        admission.Require(!views_.IsWindow(arg), BufferAdmissionProperty::OperationRecipe);
    } else if (const auto* conversion = backend::FindLogicalBufferConversionRecipe(call->op_->name_)) {
      admission.Require(
          backend::SupportsLogicalBufferConversion(*conversion, call) &&
              (conversion->kind != backend::BufferConversionKind::FillPad || core_ == FunctionType::AIV),
          BufferAdmissionProperty::OperationRecipe);
      if (admission.supported() && conversion->kind == backend::BufferConversionKind::FillPad &&
          call->GetKwarg<PadValue>("pad_value", PadValue::zero) == PadValue::min &&
          NeedsRuntimeBufferValid(call->args_[0]->GetType())) {
        if (!logical_validity_) {
          logical_validity_.emplace(function_, false, false, required_positive_formals);
        }
        if (!logical_validity_->ProvesLogicalMinimumFillPad(call)) {
          if (!minimum_fills_) {
            minimum_fills_.emplace(body_);
          }
          const bool supported = minimum_fills_->Handles(call);
          admission.Require(supported, BufferAdmissionProperty::DynamicValidRecipe);
          guarded_minimum_fillpad |= supported;
        }
      }
      for (size_t index = 0; index < call->args_.size(); ++index) {
        const auto& arg = call->args_[index];
        // A statically valid dense window has the same native cast geometry
        // as a standalone tile. Select can retain the physical row pitch via TPARTSEL.
        const bool dense_cast_window = conversion->kind == backend::BufferConversionKind::Cast &&
                                       !NeedsRuntimeBufferValid(arg->GetType()) &&
                                       !NeedsRuntimeBufferValid(call->GetType()) &&
                                       views_.HasDenseRowPitch(arg);
        const bool select_data_window =
            conversion->kind == backend::BufferConversionKind::Select && (index == 1 || index == 2);
        admission.Require(!views_.IsWindow(arg) || dense_cast_window || select_data_window,
                          BufferAdmissionProperty::OperationRecipe);
      }
    } else if (IsOp(call, "tile.transpose")) {
      admission.Require(backend::SupportsLogicalBufferTranspose(call),
                        BufferAdmissionProperty::OperationRecipe);
      // A logical window can retain a wider physical pitch than its descriptor.
      for (const auto& arg : call->args_)
        admission.Require(!views_.IsWindow(arg), BufferAdmissionProperty::OperationRecipe);
    } else if (const auto* axis_recipe = backend::FindLogicalBufferAxisRecipe(call->op_->name_)) {
      admission.Require(backend::SupportsLogicalBufferAxis(*axis_recipe, call, target_),
                        BufferAdmissionProperty::OperationRecipe);
      // Native axis recipes below are dense allocations. A slice retains a
      // different physical pitch and needs its own reduction/broadcast recipe,
      // except a contiguous column relabel or a one-row window used by
      // A2/A3 TColExpandMul. Its carrier has zero repeat stride, and a
      // one-row matrix issues a single repeat, so neither uses a second row.
      for (const auto& arg : call->args_) {
        const auto view = views_.Get(arg);
        const auto tile = As<TileType>(arg->GetType());
        const bool single_row_mul = IsOp(call, "tile.col_expand_mul") && view.slice && view.offsets && tile &&
                                    tile->shape_.size() == 2 && ConstantEquals(tile->shape_[0], 1) &&
                                    SameShape(ValidShape(tile), tile->shape_);
        admission.Require(!view.window || view.contiguous_column_relabel || single_row_mul,
                          BufferAdmissionProperty::OperationRecipe);
      }
    } else if (!IsOp(call, "tile.alloc")) {
      const auto* recipe = backend::FindLogicalBufferElementwiseRecipe(call);
      admission.Require(
          recipe && recipe->default_enabled && backend::SupportsLogicalBufferElementwise(*recipe, call),
          BufferAdmissionProperty::OperationRecipe);
      if (admission.supported() && IsOp(call, "tile.concat")) {
        // TCONCAT bakes each row stride into the tile descriptor. A narrow
        // window may retain its parent's pitch even with fully valid extents.
        admission.Require(core_ == FunctionType::AIV, BufferAdmissionProperty::OperationRecipe);
        for (const auto& arg : call->args_) {
          const auto view = views_.Get(arg);
          admission.Require(views_.HasDenseRowPitch(arg) && (!view.window || view.offsets.has_value()),
                            BufferAdmissionProperty::OperationRecipe);
        }
      }
      if (admission.supported() && IsOp(call, "tile.rsqrt") && call->args_.size() == 2) {
        admission.Require(QualifyRsqrtWorkspace(call), BufferAdmissionProperty::OperationRecipe);
      }
      if (IsOp(call, "tile.full")) has_fill = true;
    }
    IRVisitor::VisitExpr_(call);
  }

 private:
  static constexpr int64_t kWindowAlignmentBytes = 32;

  bool QualifyRsqrtWorkspace(const CallPtr& call) const {
    const auto& scratch = call->args_[1];
    const auto scratch_view = views_.Get(scratch);
    // Slice admission already checks bounds and byte alignment. Keep only
    // fixed-origin dense views so the scratch enclosure has proved geometry.
    if (!scratch_view.root || !scratch_view.offsets || !views_.HasDenseRowPitch(scratch)) return false;
    const auto source_view = views_.Get(call->args_[0]);
    if (!source_view.root) return false;
    const auto memory = GetTypeMemRef(scratch_view.root->GetType()).value_or(nullptr);
    const auto source_memory = GetTypeMemRef(source_view.root->GetType()).value_or(nullptr);
    // Selection precedes address placement. The Buffer verifier later checks
    // physical separation of all three operands, even across different roots.
    return memory && memory->base_ && source_memory && source_memory->base_ &&
           memory->base_ != source_memory->base_;
  }

  // Cache scalar SSA facts and expression nodes once. Unknown values have no
  // guaranteed factor beyond one; arithmetic preserves only proven multiples.
  int64_t KnownAlignmentMultiple(const ExprPtr& expr) {
    const auto cached = expression_multiples_.find(expr.get());
    if (cached != expression_multiples_.end()) return cached->second;
    int64_t multiple = 1;
    if (const auto constant = As<ConstInt>(expr)) {
      multiple = std::gcd(constant->value_ % kWindowAlignmentBytes, kWindowAlignmentBytes);
    } else if (const auto var = AsVarLike(expr)) {
      const auto found = scalar_multiples_.find(var.get());
      if (found != scalar_multiples_.end()) multiple = found->second;
    } else if (const auto cast = As<Cast>(expr)) {
      const auto source = GetScalarDtype(cast->operand_);
      const auto target = GetScalarDtype(cast);
      const auto integer = [](DataType dtype) {
        return dtype == DataType::INDEX || dtype.IsSignedInt() || dtype.IsUnsignedInt();
      };
      if (integer(source) && integer(target) && source.GetBit() >= 5 && target.GetBit() >= 5) {
        multiple = KnownAlignmentMultiple(cast->operand_);
      }
    } else if (const auto binary = As<BinaryExpr>(expr);
               binary && (As<Add>(expr) || As<Sub>(expr) || As<Mul>(expr))) {
      const auto lhs = KnownAlignmentMultiple(binary->left_);
      const auto rhs = KnownAlignmentMultiple(binary->right_);
      multiple = As<Mul>(expr) ? std::gcd(lhs * rhs, kWindowAlignmentBytes) : std::gcd(lhs, rhs);
    }
    expression_multiples_.emplace(expr.get(), multiple);
    return multiple;
  }

  std::optional<int64_t> WindowOffsetResidue(const ExprPtr& offset, int64_t stride_bytes) {
    const auto stride = stride_bytes % kWindowAlignmentBytes;
    if (const auto constant = As<ConstInt>(offset)) {
      const auto residue =
          (constant->value_ % kWindowAlignmentBytes + kWindowAlignmentBytes) % kWindowAlignmentBytes;
      return residue * stride % kWindowAlignmentBytes;
    }
    if (KnownAlignmentMultiple(offset) * stride % kWindowAlignmentBytes == 0) return 0;
    return std::nullopt;
  }

  void CheckMatrixAssembleCall(const CallPtr& call) {
    if (call->GetKwarg<bool>("pre_relu", false)) {
      admission.Require(core_ == FunctionType::AIC && backend::HasA2A3LocalSyncRecipes(target_) &&
                            backend::ClassifyA2A3AccReluAssemble(call).has_value(),
                        BufferAdmissionProperty::MatrixRecipe);
      return;
    }
    const auto target = As<TileType>(call->args_[0]->GetType());
    const auto source = As<TileType>(call->args_[1]->GetType());
    const auto destination = As<TileType>(call->GetType());
    const auto offsets = As<MakeTuple>(call->args_[2]);
    if (!target || !source || !destination || !offsets || offsets->elements_.size() != 2 ||
        call->args_.size() != 3 || target->GetMemorySpace() != MemorySpace::Mat ||
        destination->GetMemorySpace() != MemorySpace::Mat || source->GetMemorySpace() != MemorySpace::Acc ||
        target->dtype_ != destination->dtype_ ||
        (target->dtype_ != DataType::BF16 && target->dtype_ != DataType::FP16) ||
        source->dtype_ != DataType::FP32 || !StaticShape(target->shape_) || !StaticShape(source->shape_) ||
        !StaticShape(destination->shape_) || !SameShape(target->shape_, destination->shape_) ||
        !SameShape(ValidShape(target), target->shape_) || !SameShape(ValidShape(source), source->shape_) ||
        !SameShape(ValidShape(destination), destination->shape_) ||
        GetOptionalDoubleKwarg(call->kwargs_, "pre_quant").has_value() ||
        GetIntKwarg(call->kwargs_, "cache", 0) != 0) {
      admission.Require(false, BufferAdmissionProperty::MatrixRecipe);
      return;
    }
    for (size_t i = 0; i < 2; ++i) {
      const auto offset = As<ConstInt>(offsets->elements_[i]);
      const auto scalar = As<ScalarType>(offsets->elements_[i]->GetType());
      const auto limit =
          As<ConstInt>(destination->shape_[i])->value_ - As<ConstInt>(source->shape_[i])->value_;
      admission.Require(
          limit >= 0 && scalar && (scalar->dtype_ == DataType::INDEX || scalar->dtype_.IsSignedInt()) &&
              (!offset || (offset->value_ >= 0 && offset->value_ <= limit && offset->value_ % 16 == 0)),
          BufferAdmissionProperty::MatrixRecipe);
    }
  }

  void CheckWindowCall(const CallPtr& call) {
    const bool slice = IsOp(call, "tile.slice");
    if (call->args_.size() < 3) {
      admission.Require(false, BufferAdmissionProperty::WindowGeometry);
      return;
    }
    const auto parent = As<TileType>(call->args_[0]->GetType());
    if (!slice && parent && parent->GetMemorySpace() == MemorySpace::Mat) {
      CheckMatrixAssembleCall(call);
      return;
    }
    const auto window = As<TileType>(slice ? call->GetType() : call->args_[1]->GetType());
    const auto offsets = As<MakeTuple>(call->args_[2]);
    if (!parent || !window || parent->GetMemorySpace() != MemorySpace::Vec ||
        window->GetMemorySpace() != MemorySpace::Vec || parent->dtype_ != window->dtype_ ||
        !StaticShape(parent->shape_) || !StaticShape(window->shape_) || !offsets ||
        offsets->elements_.size() != 2) {
      admission.Require(false, BufferAdmissionProperty::WindowGeometry);
      return;
    }
    // Explicit-valid slices and assemble destinations bypass slice
    // canonicalization. Prove their byte address alignment independently,
    // using the inherited parent pitch rather than the window's own width.
    const auto row_bytes = views_.Get(call->args_[0]).row_bytes;
    const auto row_residue =
        row_bytes ? WindowOffsetResidue(offsets->elements_[0], *row_bytes) : std::nullopt;
    const auto col_residue =
        WindowOffsetResidue(offsets->elements_[1], static_cast<int64_t>(window->dtype_.GetBit() / 8));
    admission.Require(
        row_residue && col_residue && (*row_residue + *col_residue) % kWindowAlignmentBytes == 0,
        BufferAdmissionProperty::WindowGeometry);
    for (size_t i = 0; i < 2; ++i) {
      const auto offset = As<ConstInt>(offsets->elements_[i]);
      const auto scalar = As<ScalarType>(offsets->elements_[i]->GetType());
      const auto limit = As<ConstInt>(parent->shape_[i])->value_ - As<ConstInt>(window->shape_[i])->value_;
      // Dynamic bounds remain the slice/assemble caller's precondition. They
      // never establish a precise range for alias analysis.
      admission.Require(limit >= 0 && scalar &&
                            (scalar->dtype_ == DataType::INDEX || scalar->dtype_.IsSignedInt()) &&
                            (!offset || (offset->value_ >= 0 && offset->value_ <= limit)),
                        BufferAdmissionProperty::WindowGeometry);
    }
    if (slice) {
      admission.Require(call->kwargs_.empty() && call->args_.size() <= 5,
                        BufferAdmissionProperty::WindowGeometry);
      const auto parent_view = views_.Get(call->args_[0]);
      admission.Require(!parent_view.window || parent_view.root != nullptr,
                        BufferAdmissionProperty::WindowGeometry);
      if (call->args_.size() == 5) {
        const auto dropped = As<MakeTuple>(call->args_[4]);
        admission.Require(dropped && dropped->elements_.empty(), BufferAdmissionProperty::WindowGeometry);
      }
    } else {
      admission.Require(call->args_.size() == 3 && !views_.IsWindow(call->args_[0]) &&
                            !GetOptionalDoubleKwarg(call->kwargs_, "pre_quant") &&
                            !GetKwargOr<bool>(call->kwargs_, "pre_relu", false) &&
                            GetIntKwarg(call->kwargs_, "cache", 0) == 0,
                        BufferAdmissionProperty::WindowGeometry);
      // Native Vec TMOV starts at each window's base. A one-row window has
      // no second row to reach, so different parent pitches are harmless.
      // Multiple rows still require the existing matching-pitch recipe.
      const auto source_view = views_.Get(call->args_[1]);
      const bool single_row = ConstantEquals(window->shape_[0], 1);
      admission.Require(source_view.row_bytes &&
                            (single_row || source_view.row_bytes == views_.Get(call->args_[0]).row_bytes) &&
                            (!source_view.window || (source_view.root && source_view.slice)),
                        BufferAdmissionProperty::WindowGeometry);
    }
    if (!views_.IsWindow(call->args_[0])) {
      const auto memory = parent->memref_.value_or(nullptr);
      if (memory) {
        const auto [entry, inserted] = window_parents_.emplace(memory->base_.get(), parent);
        // One symbolic allocation can have only one native typed parent.
        // Conflicting parent interpretations need additional legalization.
        admission.Require(inserted || (entry->second->dtype_ == parent->dtype_ &&
                                       SameShape(entry->second->shape_, parent->shape_)),
                          BufferAdmissionProperty::WindowGeometry);
      }
    }
  }

  bool CanMaterializeFixedSlots(const TileTypePtr& tile, const MemRefPtr& memory, const ExprPtr& earlier,
                                const ExprPtr& current) {
    const auto space = tile->GetMemorySpace();
    if (GetFunctionMemoryPlanner(function_) == MemoryPlanner::PtoAS || !space ||
        !backend::IsMatrixBufferSpace(*space) || !As<ConstInt>(earlier) || !As<ConstInt>(current) ||
        symbolic_slot_families_.count(memory->base_.get())) {
      return false;
    }
    fixed_slot_families_.insert(memory->base_.get());
    return true;
  }

  bool QualifySlot(const TileTypePtr& tile, const MemRefPtr& memory) {
    const auto space = tile->GetMemorySpace();
    if (!space || (*space != MemorySpace::Vec && !backend::IsMatrixBufferSpace(*space)) || !memory->base_ ||
        !memory->slot_index_ || !*memory->slot_index_ || memory->slot_count_ == 0 || memory->slot_count_ > kMaxRotatingSlots)
      return false;
    if (!As<ConstInt>(*memory->slot_index_)) {
      if (fixed_slot_families_.count(memory->base_.get())) {
        return false;
      }
      symbolic_slot_families_.insert(memory->base_.get());
    }
    const auto capacity = allocation_capacities_.find(memory->base_.get());
    const auto bytes = TileBytes(tile);
    const auto origin = FixedMultiBufferBase(memory);
    const auto alignment = target_ ? target_->GetMemAlignment(*space) : 0;
    if (!bytes || !origin || *origin != 0 || !alignment || *bytes % alignment != 0 ||
        memory->size_ != *bytes || capacity == allocation_capacities_.end() ||
        capacity->second / memory->slot_count_ != *bytes || capacity->second % memory->slot_count_ != 0) {
      return false;
    }
    const auto valid = StaticSlotValidExtents(tile);
    if (!valid || valid->first <= 0 || valid->second <= 0) return false;
    if (addressed_ && memory->slot_count_ > 1) slot_alignments_[*space] = alignment;
    // Earlier shape qualification proves whole dense/fractal boxes. Their
    // physical bytes equal this dense byte count. Keep every layout/valid field
    // identical across the family; later lowering rechecks final placement.
    auto descriptor = CloneTypeWithoutMemRef(tile);
    auto [entry, inserted] = slot_descriptors_.emplace(memory->base_.get(), descriptor);
    return inserted || structural_equal(entry->second, descriptor);
  }

  static std::optional<uint64_t> TileBytes(const TileTypePtr& tile) {
    if (!tile || !StaticShape(tile->shape_)) return std::nullopt;
    std::vector<int64_t> extents;
    for (const auto& extent : tile->shape_) extents.push_back(As<ConstInt>(extent)->value_);
    const auto shape = backend::NormalizeBufferTileExtents(std::move(extents), int64_t{1});
    return backend::PhysicalBufferBytes(std::make_shared<BufferType>(shape, tile->dtype_, MemorySpace::Vec));
  }

  static std::vector<ExprPtr> ValidShape(const TileTypePtr& tile) {
    const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
    return view.valid_shape.empty() ? tile->shape_ : view.valid_shape;
  }

  void CheckTransferTypes(const CallPtr& call, bool load) {
    if (call->args_.size() < 3) {
      admission.Require(false, BufferAdmissionProperty::TransferTypes);
      return;
    }
    const auto tile = As<TileType>(load ? call->GetType() : call->args_[0]->GetType());
    const auto tensor = As<TensorType>(call->args_[load ? 0 : 2]->GetType());
    if (!tile || !tensor) {
      admission.Require(false, BufferAdmissionProperty::TransferTypes);
      return;
    }
    const auto space = tile->GetMemorySpace();
    if (core_ == FunctionType::AIV && backend::HasA2A3LocalSyncRecipes(target_) &&
        backend::IsA2A3PitchedNdGmTensor(tensor)) {
      admission.Require(backend::IsAlignedDenseVecBufferGeometry(backend::PhysicalLogicalVecDescriptor(tile)),
                        BufferAdmissionProperty::TransferTypes);
    }
    // DN-to-DN preserves packed singleton columns. A column into a wider
    // ND tensor still needs a separate layout/footprint construction.
    const auto tensor_columns = As<ConstInt>(tensor->shape_.back());
    if (!backend::SupportsLogicalBufferScalarTransfer(call) &&
        (backend::IsColumnVectorBufferTile(tile, tile_view_semantics::GetEffectiveTileView(*tile)) ||
         (tensor_columns && tensor_columns->value_ == 1))) {
      admission.Require(
          backend::SupportsPackedColumnBufferTransfer(tensor, backend::StaticLogicalBufferDescriptor(tile)),
          BufferAdmissionProperty::TransferTypes);
    }
    if (space == MemorySpace::Vec || (load && space == MemorySpace::Mat)) {
      admission.Require(tile->dtype_ == tensor->dtype_, BufferAdmissionProperty::TransferTypes);
    } else {
      admission.Require(
          !load && space == MemorySpace::Acc && CubeWritebackSupportsDataType(tile->dtype_, tensor->dtype_),
          BufferAdmissionProperty::TransferTypes);
    }
  }

  void CheckMatrixCall(const CallPtr& call) {
    const auto destination = As<TileType>(call->GetType());
    const auto source = call->args_.empty() ? nullptr : As<TileType>(call->args_[0]->GetType());
    if (!source || !destination) {
      admission.Require(false, BufferAdmissionProperty::MatrixRecipe);
      return;
    }
    if (IsOp(call, "tile.move") && source->GetMemorySpace() == MemorySpace::Vec &&
        destination->GetMemorySpace() == MemorySpace::Vec) {
      admission.Require(core_ == FunctionType::AIV && !views_.IsWindow(call->args_[0]) &&
                            backend::SupportsLogicalBufferVecCopy(call),
                        BufferAdmissionProperty::OperationRecipe);
      return;
    }
    if (IsOp(call, "tile.move") || IsOp(call, "tile.extract")) {
      if (IsOp(call, "tile.extract") && source->GetMemorySpace() == MemorySpace::Vec &&
          destination->GetMemorySpace() == MemorySpace::Vec) {
        bool valid_kwargs = true;
        for (const auto& [key, value] : call->kwargs_) {
          if (key != "target_memory") {
            valid_kwargs = false;
            break;
          }
          const auto* mem = std::any_cast<MemorySpace>(&value);
          if (!mem || *mem != MemorySpace::Vec) {
            valid_kwargs = false;
            break;
          }
        }
        const auto source_view = tile_view_semantics::GetEffectiveTileView(*source);
        // In a full-valid materialized pad tile the native Vec extract
        // reads ordinary lanes at the selected coordinates.
        admission.Require(call->args_.size() == 4 && valid_kwargs && source->shape_.size() == 2 &&
                              destination->shape_.size() == 2 && StaticShape(source->shape_) &&
                              StaticShape(destination->shape_) && source->dtype_ == destination->dtype_ &&
                              !views_.IsWindow(call->args_[0]) &&
                              (backend::IsDenseVecBufferTile(source, source_view) ||
                               backend::IsFullPaddedVec(source, source_view)) &&
                              backend::IsDenseVecBufferTile(
                                  destination, tile_view_semantics::GetEffectiveTileView(*destination)),
                          BufferAdmissionProperty::OperationRecipe);
        if (!admission.supported()) return;
        const int64_t elem_bytes = source->dtype_.GetBit() / 8;
        const auto col_residue = WindowOffsetResidue(call->args_[2], elem_bytes);
        admission.Require(col_residue && *col_residue == 0, BufferAdmissionProperty::OperationRecipe);
        for (size_t axis = 0; axis < 2; ++axis) {
          const auto off = As<ConstInt>(call->args_[1 + axis]);
          const auto scalar = As<ScalarType>(call->args_[1 + axis]->GetType());
          const auto limit =
              As<ConstInt>(source->shape_[axis])->value_ - As<ConstInt>(destination->shape_[axis])->value_;
          admission.Require(limit >= 0 && scalar &&
                                (scalar->dtype_ == DataType::INDEX || scalar->dtype_.IsSignedInt()) &&
                                (!off || (off->value_ >= 0 && off->value_ <= limit)),
                            BufferAdmissionProperty::OperationRecipe);
          if (off) {
            const auto src_valid = As<ConstInt>(ValidShape(source)[axis]);
            const auto dst_valid = As<ConstInt>(ValidShape(destination)[axis]);
            if (src_valid && dst_valid) {
              const int64_t available = std::max<int64_t>(0, src_valid->value_ - off->value_);
              admission.Require(dst_valid->value_ <= available, BufferAdmissionProperty::OperationRecipe);
            }
          }
        }
        return;
      }
      admission.Require(!GetOptionalDoubleKwarg(call->kwargs_, "pre_quant") &&
                            !GetKwargOr<bool>(call->kwargs_, "pre_relu", false) &&
                            source->GetMemorySpace() == MemorySpace::Mat &&
                            (destination->GetMemorySpace() == MemorySpace::Left ||
                             destination->GetMemorySpace() == MemorySpace::Right) &&
                            source->dtype_ == destination->dtype_,
                        BufferAdmissionProperty::MatrixRecipe);
      if (IsOp(call, "tile.move")) {
        admission.Require(call->args_.size() == 1 && GetIntKwarg(call->kwargs_, "st_phase", 0) == 0 &&
                              SameShape(source->shape_, destination->shape_) &&
                              SameShape(ValidShape(source), ValidShape(destination)),
                          BufferAdmissionProperty::MatrixRecipe);
      } else {
        admission.Require(call->args_.size() == 4, BufferAdmissionProperty::MatrixRecipe);
      }
    } else if (IsOp(call, "tile.transpose_view")) {
      admission.Require(
          call->args_.size() == 1 && call->kwargs_.empty() && source->GetMemorySpace() == MemorySpace::Mat &&
              destination->GetMemorySpace() == MemorySpace::Mat && source->dtype_ == destination->dtype_ &&
              TileBytes(source) && TileBytes(source) == TileBytes(destination),
          BufferAdmissionProperty::MatrixRecipe);
    } else {
      const bool accumulate = IsOp(call, "tile.matmul_acc");
      const size_t lhs_index = accumulate ? 1 : 0;
      if (call->args_.size() < lhs_index + 2) {
        admission.Require(false, BufferAdmissionProperty::MatrixRecipe);
        return;
      }
      const auto lhs = As<TileType>(call->args_[lhs_index]->GetType());
      const auto rhs = As<TileType>(call->args_[lhs_index + 1]->GetType());
      admission.Require(lhs && rhs && call->kwargs_.empty() && call->args_.size() <= (accumulate ? 4 : 2) &&
                            destination->GetMemorySpace() == MemorySpace::Acc,
                        BufferAdmissionProperty::MatrixRecipe);
      if (!admission.supported()) return;
      admission.Require(lhs->GetMemorySpace() == MemorySpace::Left &&
                            rhs->GetMemorySpace() == MemorySpace::Right && lhs->dtype_ == rhs->dtype_ &&
                            backend::IsCubeOperandDtype(lhs->dtype_) &&
                            destination->dtype_ == MatmulAccumulatorDataType(lhs->dtype_, rhs->dtype_),
                        BufferAdmissionProperty::MatrixRecipe);
      if (accumulate)
        admission.Require(source->GetMemorySpace() == MemorySpace::Acc,
                          BufferAdmissionProperty::MatrixRecipe);
    }
  }

  void CheckRegionType(const TypePtr& type) {
    admission.Require(As<TileType>(type) || As<TensorType>(type) || As<ScalarType>(type),
                      BufferAdmissionProperty::RegionType);
    CheckType(type);
    if (auto tile = As<TileType>(type)) {
      const auto memory = tile->memref_.value_or(nullptr);
      admission.Require(!memory || (memory->slot_count_ == 1 && !memory->slot_index_),
                        BufferAdmissionProperty::RegionType);
    }
  }

  void CheckRegionValid(const TypePtr& source, const TypePtr& destination) {
    const auto from = As<TileType>(source);
    const auto to = As<TileType>(destination);
    if (!from || !to || !(NeedsRuntimeBufferValid(from) || NeedsRuntimeBufferValid(to))) return;
    // Canonical storage carries bytes, not a choice of valid expressions.
    // Changing valid state must be carried explicitly as scalar SSA and used
    // to reconstruct a view; silently inheriting either arm's metadata is wrong.
    admission.Require(SameShape(ValidShape(from), ValidShape(to)), BufferAdmissionProperty::RegionValidState);
  }

  struct Region {
    explicit Region(const std::vector<VarPtr>& results) : results(results), aliases(results.size()) {}
    const std::vector<VarPtr>& results;
    std::vector<VarPtr> aliases;
    bool yielded = false;
  };

  static bool IsSupportedBufferStoreCall(const CallPtr& call) {
    if (!call || !IsOp(call, "tile.store")) return false;
    if (call->args_.size() == 3) {
      const auto tensor = As<TensorType>(call->args_[2]->GetType());
      return tensor && tensor->shape_.size() <= 2;
    }
    if (call->args_.size() != 4) return false;
    const auto source = As<TileType>(call->args_[0]->GetType());
    const auto tensor = As<TensorType>(call->args_[2]->GetType());
    const auto partition = As<MakeTuple>(call->args_[3]);
    if (tensor && tensor->shape_.size() == 5)
      return DescribeBlockedStore(source, tensor, As<MakeTuple>(call->args_[1]), partition).has_value();
    return source && tensor && tensor->shape_.size() == 2 && partition &&
           SameShape(partition->elements_, source->shape_);
  }

  static bool IsMatrixType(const TypePtr& type) {
    const auto tile = As<TileType>(type);
    return tile && tile->GetMemorySpace() && backend::IsMatrixBufferSpace(*tile->GetMemorySpace());
  }

  static bool NeedsStableAlias(const TypePtr& type) { return As<TensorType>(type) || IsMatrixType(type); }

  std::unordered_map<const Var*, VarPtr>& AliasMap(const TypePtr& type) {
    return IsMatrixType(type) ? matrix_aliases_ : tensor_aliases_;
  }

  // Selection precedes storage legalization. Reuse its liveness-checked Acc
  // phi plan instead of demanding that a fresh seed already have the carry's
  // SSA identity. Planning is read-only and lazy, at most once per function;
  // the existing semantic pass remains responsible for applying the rewrites.
  bool AliasesAgree(const VarPtr& left, const VarPtr& right) {
    if (!left || !right) return false;
    if (left == right) return true;
    const auto a = As<TileType>(left->GetType());
    const auto b = As<TileType>(right->GetType());
    if (!a || !b || a->GetMemorySpace() != MemorySpace::Acc || b->GetMemorySpace() != MemorySpace::Acc)
      return false;
    if (!accumulator_plan_) accumulator_plan_ = memory_reuse::PlanAccumulatorIfPhis(body_);
    auto planned = [&](const VarPtr& value, const TileTypePtr& original) {
      const auto found = accumulator_plan_->find(value);
      const auto type = found == accumulator_plan_->end() ? original : As<TileType>(found->second);
      return type ? type->memref_.value_or(nullptr) : nullptr;
    };
    return memory_reuse::SamePhysicalWindow(planned(left, a), planned(right, b));
  }

  const backend::Backend* target_;
  const BufferAccTrimAnalysis& acc_trims_;
  const FunctionPtr& function_;
  std::optional<BufferRuntimeValidAnalysis> logical_validity_;
  std::optional<BufferMinimumFillPadAnalysis> minimum_fills_;
  FunctionType core_;
  StmtPtr body_;
  std::pair<ReturnStmtPtr, ReturnStmtPtr> lane_returns_;
  std::optional<std::map<VarPtr, TypePtr>> accumulator_plan_;
  std::unique_ptr<scalar_offset_facts::ScalarOffsetFactStore> blocked_facts_;

  VarPtr StableAlias(const ExprPtr& value) {
    const auto var = AsVarLike(value);
    auto& aliases = AliasMap(value->GetType());
    const auto alias = aliases.find(var.get());
    return alias == aliases.end() ? nullptr : alias->second;
  }

  std::unordered_set<const Var*> peer_views_;
  std::unordered_set<const Var*> live_peer_borrows_;

  void CheckRegion(const ControlFlowBodyPtr& body, Region& region) {
    admission.Require(live_peer_borrows_.empty(), BufferAdmissionProperty::PeerTransport);
    auto* outer = region_;
    region_ = &region;
    VisitControlFlowBody(body);
    admission.Require(live_peer_borrows_.empty(), BufferAdmissionProperty::PeerTransport);
    admission.Require(region.results.empty() || region.yielded, BufferAdmissionProperty::RegionYield);
    region_ = outer;
  }

  void CheckLoop(const LoopStmtPtr& loop) {
    if (!admission.supported() || loop->iter_args_.size() != loop->return_vars_.size()) {
      admission.Require(false, BufferAdmissionProperty::LoopCarry);
      return;
    }
    // SSA identities are unique across regions. Retaining each normalized alias
    // once avoids copying an ever-growing map at nested branches and loops.
    for (size_t i = 0; admission.supported() && i < loop->iter_args_.size(); ++i) {
      const auto& argument = loop->iter_args_[i];
      CheckRegionType(argument->GetType());
      CheckRegionType(loop->return_vars_[i]->GetType());
      VisitExpr(argument->initValue_);
      CheckRegionValid(argument->initValue_->GetType(), argument->GetType());
      CheckRegionValid(argument->GetType(), loop->return_vars_[i]->GetType());
      admission.Require(!views_.IsWindow(argument->initValue_), BufferAdmissionProperty::LoopCarry);
      if (NeedsStableAlias(argument->GetType())) {
        const auto alias = StableAlias(argument->initValue_);
        if (!alias) {
          admission.Require(false, BufferAdmissionProperty::LoopCarry);
          return;
        }
        AliasMap(argument->GetType()).emplace(argument.get(), alias);
      }
    }
    if (const auto conditional = As<WhileStmt>(loop)) VisitExpr(conditional->condition_);
    Region region(loop->return_vars_);
    CheckRegion(loop->body_, region);
    for (size_t i = 0; admission.supported() && i < loop->iter_args_.size(); ++i) {
      const auto& argument = loop->iter_args_[i];
      if (NeedsStableAlias(argument->GetType())) {
        const auto initial = StableAlias(argument->initValue_);
        if (!AliasesAgree(region.aliases[i], initial)) {
          admission.Require(false, BufferAdmissionProperty::LoopCarry);
          return;
        }
        AliasMap(argument->GetType()).emplace(loop->return_vars_[i].get(), initial);
      }
    }
  }

  void CheckTransferParameter(const CallPtr& call, size_t index, bool load) {
    if (index >= call->args_.size()) {
      admission.Require(false, BufferAdmissionProperty::TransferParameter);
      return;
    }
    const auto value = AsVarLike(call->args_[index]);
    const auto alias = tensor_aliases_.find(value.get());
    if (alias == tensor_aliases_.end()) {
      admission.Require(false, BufferAdmissionProperty::TransferParameter);
      return;
    }
    const auto direction = directions_.at(alias->second.get());
    admission.Require(load ? direction != ParamDirection::Out : direction != ParamDirection::In,
                      BufferAdmissionProperty::TransferParameter);
  }

  std::unordered_map<const Var*, uint64_t> allocation_capacities_;
  std::unordered_map<const Var*, TypePtr> slot_descriptors_;
  BufferLoopSlotUses loop_slots_;
  // Greatest common divisor of allocation sizes (bytes) per memory space.
  std::unordered_map<MemorySpace, uint64_t> allocation_granularity_;
  std::unordered_map<MemorySpace, uint64_t> slot_alignments_;
  std::unordered_set<const Var*> fixed_slot_families_;
  std::unordered_set<const Var*> symbolic_slot_families_;
  bool addressed_;
  Region* region_ = nullptr;
  const std::vector<TypePtr>& return_types_;
  BufferViewAnalysis views_;
  BufferIndexedAnalysis indexed_;
  BufferTupleResults tuples_;
  std::unordered_map<const Var*, int64_t> scalar_multiples_;
  std::unordered_map<const Expr*, int64_t> expression_multiples_;
  std::unordered_map<const Var*, TileTypePtr> window_parents_;
  std::unordered_map<const Var*, ParamDirection> directions_;
  std::unordered_map<const Var*, VarPtr> tensor_aliases_;
  std::unordered_map<const Var*, VarPtr> matrix_aliases_;
  std::unordered_set<const Type*> checked_types_;
  std::unordered_map<const Expr*, TypePtr> assigned_slot_types_;
  PositiveLoopStepProof step_proof_;
  const Call* scalar_definition_ = nullptr;
  const Call* evaluation_ = nullptr;
};

bool SupportsDelegatedPeerTransport(const FunctionPtr& function) {
  if (GetFunctionMemoryPlanner(function) == MemoryPlanner::PtoAS) {
    return false;
  }
  const auto transport = cross_core_pipe::AnalyzePeerTransportEffects(function);
  if (!transport.unavailable.empty() || transport.sites.empty()) {
    return false;
  }
  // Full boxes and empty Vec lanes have the same transport encoding before
  // and after conversion. Partial logical variants can request a separate
  // native transport box and metadata rebind and require their own recipe.
  return std::all_of(transport.sites.begin(), transport.sites.end(), [](const auto& site) {
    const auto& type = site.descriptor;
    return type->valid_shape_ == type->shape_ || (type->memory_space_ == MemorySpace::Vec &&
                                                  type->valid_shape_[0] == 0 && type->valid_shape_[1] == 0);
  });
}

// Preserve a successful caller proof in executable scalar IR. At every
// original invocation max(width, 1) is the identity. The independent Buffer
// verifier sees the complete [1, capacity] clamp without caller metadata.
FunctionPtr MaterializeFillTailBounds(const FunctionPtr& function, const sync::SyncParameterBounds& bounds) {
  BufferRuntimeValidAnalysis proof(function, false, false, {}, bounds);
  if (!proof.HasCheckedTails()) return function;
  class Rewriter : public IRMutator {
   public:
    explicit Rewriter(const BufferRuntimeValidAnalysis& proof) : proof_(proof) {}
    ExprPtr VisitExpr(const ExprPtr& expr) override { return expr; }
    StmtPtr VisitStmt_(const AssignStmtPtr& statement) override {
      if (!proof_.HasFillTailWitness(statement)) return statement;
      const auto one = std::make_shared<ConstInt>(1, GetScalarDtype(statement->value_), statement->span_);
      return std::make_shared<AssignStmt>(statement->var_, MakeMax(statement->value_, one, statement->span_),
                                          statement->span_);
    }

   private:
    const BufferRuntimeValidAnalysis& proof_;
  };
  return Rewriter(proof).VisitFunction(function);
}

struct SelectionRequirements {
  bool caller_acc_bounds = false;
  bool guarded_minimum_fillpad = false;
};

FunctionPtr SelectBufferFunction(const FunctionPtr& original, bool device_helper,
                                 const sync::SyncParameterBounds& invocation_bounds,
                                 SelectionRequirements& requirements, bool materialize_fill_tails = false) {
  requirements = {};
  if (!IsInCoreType(original->func_type_) || original->ir_stage_ == FunctionIRStage::Buffer ||
      original->HasAttr(kAttrBufferIrSelected)) {
    return original;
  }
  const auto* context = PassContext::Current();
  const auto* target =
      context ? context->TryGetBackend()
              : (backend::BackendConfig::IsConfigured() ? backend::BackendConfig::GetBackend() : nullptr);
  const auto* spec = target ? target->GetExtension<backend::AscendBufferIrSpec>() : nullptr;
  const auto* execution = target ? target->GetExtension<backend::LocalSyncExecutionContract>() : nullptr;
  const bool a5 = execution && execution->native_recipes == backend::LocalSyncNativeRecipes::A5Dma;
  A5DmaPilot pilot(/*buffer=*/false);
  if (a5) {
    pilot.VisitStmt(original->body_);
  }
  const bool a5_eligible =
      !a5 || (context && context->GetEnablePyptoAutoSync() &&
              context->GetSyncStrategy() == AutoSyncStrategy::Event &&
              original->func_type_ == FunctionType::AIV && !device_helper && pilot.supported &&
              pilot.bypass_reads <= 1 && pilot.sources.size() == 1 && pilot.destinations.size() == 1);
  auto function = original;
  if (!device_helper && (!context || context->GetEnableBufferIR()) && spec && spec->supports_selection) {
    // Value-definedness and observable-use evidence qualify an explicit Tile
    // candidate; they do not weaken whole-function recipe/storage admission.
    // In particular, no normalized metadata escapes on the Functional route.
    function = NormalizeBufferActiveDomains(original).Candidate();
    // Staging changes the selected native implementation and is initially
    // explicit/default-off. Ordinary whole-function admission must accept the
    // complete candidate, otherwise the original Functional body is retained.
    if (context && context->GetEnableScalarGMDMA() && function->func_type_ == FunctionType::AIV)
      function = StageBufferScalarAccesses(function);
  }
  if (materialize_fill_tails) function = MaterializeFillTailBounds(function, invocation_bounds);
  const BufferAccTrimAnalysis acc_trims(function, GetFunctionMemoryPlanner(function) != MemoryPlanner::PtoAS,
                                        invocation_bounds);
  requirements.caller_acc_bounds = acc_trims.NeedsCallerBounds();
  std::vector<int> positive_formals;
  for (const auto& [index, range] : invocation_bounds) {
    if (index >= function->params_.size() || index > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        range.first <= 0) {
      continue;
    }
    const auto scalar = As<ScalarType>(function->params_[index]->GetType());
    if (scalar && (scalar->dtype_ == DataType::INDEX || scalar->dtype_.IsSignedInt())) {
      positive_formals.push_back(static_cast<int>(index));
    }
  }
  BufferKernelSupport support(function, acc_trims, positive_formals, target);
  auto function_context = support.admission.At(function.get());
  support.admission.Require(!device_helper, BufferAdmissionProperty::DeviceHelper);
  support.admission.Require(!a5 || pilot.control_supported, BufferAdmissionProperty::A5DmaControl);
  support.admission.Require(a5_eligible, BufferAdmissionProperty::Target);
  support.admission.Require(!context || context->GetEnableBufferIR(), BufferAdmissionProperty::Disabled);
  support.admission.Require(target != nullptr, BufferAdmissionProperty::Backend);
  if (support.admission.supported()) {
    support.admission.Require(spec && spec->supports_selection, BufferAdmissionProperty::Target);
  }
  for (const auto& param : function->params_) {
    auto parameter_context = support.admission.At(param.get());
    // Device Tile parameters still require a separate helper ABI.
    support.admission.Require(As<TensorType>(param->GetType()) || As<ScalarType>(param->GetType()),
                              BufferAdmissionProperty::ParameterABI);
    if (!cross_core_pipe::IsFFTSWorkspace(As<TensorType>(param->GetType()))) {
      support.CheckType(param->GetType());
    }
  }
  for (const auto& type : function->return_types_) {
    support.admission.Require(As<TensorType>(type) != nullptr, BufferAdmissionProperty::ReturnABI);
    support.CheckType(type);
  }
  support.VisitStmt(function->body_);
  if (support.admission.supported() && support.HasSlotFamilies()) {
    // Selecting Buffer must remain executable even when optional autosync later
    // declines. Share the existing downstream canonical-slot qualification.
    CanonicalSlotCollector slots;
    slots.VisitStmt(function->body_);
    auto slot_context = support.admission.At(
        slots.first_unsupported ? static_cast<const IRNode*>(slots.first_unsupported.get()) : function.get());
    support.admission.Require(slots.unsupported_bases.empty() && support.HasAlignedSlotBases(),
                              BufferAdmissionProperty::CanonicalSlots);
  }
  if (support.admission.supported()) {
    const BufferValidAnalysis valid(function->body_, target, &acc_trims,
                                    function->func_type_ == FunctionType::AIV);
    auto valid_context = support.admission.At(valid.first_obligation()
                                                  ? static_cast<const IRNode*>(valid.first_obligation().get())
                                                  : function.get());
    support.admission.Require(valid.supported(), BufferAdmissionProperty::DynamicValidRecipe);
  }
  if (support.has_peer_setup || support.has_peer_payload) {
    if (support.admission.supported()) {
      support.admission.Require(SupportsDelegatedPeerTransport(function),
                                BufferAdmissionProperty::PeerTransport);
    }
  } else {
    support.admission.Require(!support.has_authored_flags, BufferAdmissionProperty::OperationRecipe);
    support.admission.Require(
        (support.has_load || support.has_fill || support.has_scalar_write) && support.has_store,
        BufferAdmissionProperty::KernelShape);
  }
  requirements.guarded_minimum_fillpad = support.admission.supported() && support.guarded_minimum_fillpad;
  auto selected = std::make_shared<Function>(support.admission.supported() ? *function : *original);
  auto& step_formals = support.required_positive_formals;
  if (support.admission.supported() && !step_formals.empty()) {
    std::sort(step_formals.begin(), step_formals.end());
    step_formals.erase(std::unique(step_formals.begin(), step_formals.end()), step_formals.end());
    selected->attrs_.emplace_back(kAttrBufferPositiveStepParameters, std::move(step_formals));
  }
  selected->attrs_.emplace_back(kAttrBufferIrSelected, support.admission.supported());
  support.admission.AppendTo(*selected);
  return selected;
}

// A GM-shaped function called from device code is still a helper, not a
// separately dispatched kernel. Keep both caller and callee out of this rollout.
class DeviceHelperCollector : public IRVisitor {
 public:
  std::unordered_set<std::string> callees;
  std::unordered_set<std::string> imported_peers;
  bool has_peer = false;

 protected:
  void VisitVarLike_(const VarPtr&) override {}
  void VisitExpr_(const CallPtr& call) override {
    const bool fifo =
        op_predicates::IsTPush(call) || op_predicates::IsTPop(call) || op_predicates::IsTFree(call);
    if (fifo) {
      // Explicitly typed IR calls can bypass the registry builder. Diagnose a
      // malformed source operation even if another site delegates this unit.
      const auto& schema = OpRegistry::GetInstance().GetOp(call->op_->name_)->GetAttrs();
      ValidateKwargs(call->kwargs_, schema, call->op_->name_);
    }
    has_peer |= fifo || cross_core_pipe::IsPeerPipeSetup(call);
    if (IsOp(call, "system.import_peer_buffer")) {
      imported_peers.insert(call->GetKwarg<std::string>("peer_func", ""));
    }
    Collect(call);
  }
  void VisitExpr_(const SubmitPtr& submit) override {
    Collect(submit);
    for (const auto& dep : submit->deps_) VisitExpr(dep);
  }

 private:
  template <typename CallLike>
  void Collect(const CallLike& call) {
    if (auto global = As<GlobalVar>(call->op_)) callees.insert(global->name_);
    for (const auto& arg : call->args_) VisitExpr(arg);
  }
};

using Selection = std::map<std::string, FunctionPtr>;

void RefuseCompilationMember(const FunctionPtr& original, Selection& selected) {
  auto& candidate = selected.at(original->name_);
  if (candidate->ir_stage_ == FunctionIRStage::Buffer || !IsBufferIRSelected(candidate)) {
    return;
  }
  auto delegated = std::make_shared<Function>(*original);
  BufferAdmission admission;
  auto context = admission.At(original.get());
  admission.Require(false, BufferAdmissionProperty::PeerCompilationUnit);
  delegated->attrs_.emplace_back(kAttrBufferIrSelected, false);
  admission.AppendTo(*delegated);
  candidate = delegated;
}

void QualifyPeerCompilationUnits(const ProgramPtr& program,
                                 const std::map<std::string, DeviceHelperCollector>& inventories,
                                 Selection& selected) {
  std::map<std::string, std::vector<std::string>> peers;
  std::unordered_set<std::string> refused;
  codegen::gm_pipe::LayoutEvidence workspace(program);
  const auto link = [&](const std::string& a, const std::string& b) {
    peers[a].push_back(b);
    peers[b].push_back(a);
  };
  const auto uses_buffer = [](const FunctionPtr& candidate) {
    return candidate->ir_stage_ == FunctionIRStage::Buffer || IsBufferIRSelected(candidate);
  };
  for (const auto& [name, inventory] : inventories) {
    const auto original = program->GetFunction(name);
    if (original->func_type_ == FunctionType::Group) {
      const bool peer_unit =
          std::any_of(inventory.callees.begin(), inventory.callees.end(), [&](const auto& member) {
            const auto found = inventories.find(member);
            return found != inventories.end() && found->second.has_peer;
          });
      if (!peer_unit) {
        continue;
      }
      for (const auto& member : inventory.callees) {
        const auto entry = selected.find(member);
        if (entry != selected.end() && IsInCoreType(entry->second->func_type_)) {
          link(name, member);
          if (!uses_buffer(entry->second)) {
            refused.insert(member);
          }
        }
      }
      try {
        if (!workspace.BindRoot(original)) {
          refused.insert(name);
        }
      } catch (const pypto::ValueError&) {
        // Workspace inference is optional evidence for this selection. The
        // original delegated path retains its existing diagnostics and ABI.
        refused.insert(name);
      }
    } else if (inventory.has_peer) {
      if (!uses_buffer(selected.at(name))) {
        refused.insert(name);
      }
      for (const auto& peer : inventory.imported_peers) {
        const auto entry = selected.find(peer);
        if (entry != selected.end() && IsInCoreType(entry->second->func_type_)) {
          link(name, peer);
          if (!uses_buffer(entry->second)) {
            refused.insert(peer);
          }
        } else {
          refused.insert(name);
        }
      }
    }
  }
  std::vector<std::string> work(refused.begin(), refused.end());
  while (!work.empty()) {
    const auto name = work.back();
    work.pop_back();
    const auto original = program->GetFunction(name);
    if (IsInCoreType(original->func_type_)) {
      RefuseCompilationMember(original, selected);
    }
    for (const auto& peer : peers[name]) {
      if (refused.insert(peer).second) {
        work.push_back(peer);
      }
    }
  }
}

ProgramPtr SelectBufferFunctions(const ProgramPtr& program) {
  std::map<std::string, DeviceHelperCollector> inventories;
  std::unordered_set<std::string> helpers;
  bool has_peer = false;
  for (const auto& [global, function] : program->functions_) {
    const bool device = IsInCoreType(function->func_type_);
    if (!device && function->func_type_ != FunctionType::Group) {
      continue;
    }
    auto& inventory = inventories[function->name_];
    inventory.VisitStmt(function->body_);
    has_peer |= inventory.has_peer;
    if (device) {
      helpers.insert(inventory.callees.begin(), inventory.callees.end());
    }
  }
  Selection selected;
  std::optional<sync::SyncInvocationEvidence> invocation;
  for (const auto& [global, function] : program->functions_) {
    const bool device_helper = helpers.count(function->name_) != 0;
    SelectionRequirements requirements;
    auto candidate = SelectBufferFunction(function, device_helper, {}, requirements);
    const auto refusal = candidate->GetAttr<std::string>(kAttrBufferAdmissionProperty, "");
    const auto needs_fill_tail = [&]() {
      return requirements.guarded_minimum_fillpad ||
             (candidate->GetAttr<std::string>(kAttrBufferAdmissionProperty, "") ==
                  BufferAdmissionPropertyName(BufferAdmissionProperty::DynamicValidRecipe) &&
              candidate->GetAttr<std::string>(kAttrBufferAdmissionOperation, "") == "tile.fillpad");
    };
    if (needs_fill_tail() || refusal == BufferAdmissionPropertyName(BufferAdmissionProperty::LoopStep) ||
        (requirements.caller_acc_bounds &&
         refusal == BufferAdmissionPropertyName(BufferAdmissionProperty::TypeLayout))) {
      // Most kernels are locally provable. Collect caller bounds once if
      // selection reaches an unproved loop step, Acc row extent, or fill width.
      if (!invocation) {
        invocation.emplace(sync::CollectSyncInvocationEvidence(program));
      }
      const auto bounds = invocation->parameters.find(function->name_);
      if (bounds != invocation->parameters.end()) {
        if (!needs_fill_tail()) {
          candidate = SelectBufferFunction(function, device_helper, bounds->second, requirements);
        }
        if (needs_fill_tail()) {
          SelectionRequirements proved_requirements;
          auto proved = SelectBufferFunction(function, device_helper, bounds->second, proved_requirements,
                                             /*materialize_fill_tails=*/true);
          if (IsBufferIRSelected(proved)) {
            candidate = std::move(proved);
          }
        }
      }
    }
    selected.emplace(function->name_, std::move(candidate));
  }
  if (has_peer) {
    QualifyPeerCompilationUnits(program, inventories, selected);
  }
  std::vector<FunctionPtr> functions;
  functions.reserve(program->functions_.size());
  for (const auto& [global, function] : program->functions_) {
    functions.push_back(selected.at(function->name_));
  }
  return std::make_shared<Program>(functions, program->name_, program->span_);
}

}  // namespace

namespace pass {

Pass SelectBufferIRFunctions() {
  return CreateProgramPass(SelectBufferFunctions, "SelectBufferIRFunctions",
                           kSelectBufferIRFunctionsProperties);
}

}  // namespace pass
}  // namespace ir
}  // namespace pypto
