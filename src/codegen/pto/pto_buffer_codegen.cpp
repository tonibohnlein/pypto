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
#include <any>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_buffer_ir_spec.h"
#include "pypto/backend/ascend/ascend_kernel_abi.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/buffer_axis_recipes.h"
#include "pypto/backend/common/buffer_conversion_recipes.h"
#include "pypto/backend/common/buffer_elementwise_recipes.h"
#include "pypto/backend/common/buffer_indexed_recipes.h"
#include "pypto/backend/common/buffer_scalar_recipes.h"
#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/backend/common/buffer_type_support.h"
#include "pypto/backend/common/buffer_view_semantics.h"
#include "pypto/backend/common/cube_operand_types.h"
#include "pypto/backend/common/pto_native_ops.h"
#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/codegen/pto/pto_type_utils.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/arith/analyzer.h"
#include "pypto/ir/cast_saturation.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/blocked_store_descriptor.h"
#include "pypto/ir/transforms/utils/buffer_runtime_valid_analysis.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/loop_step_qualification.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/multi_buffer_geometry.h"
#include "pypto/ir/transforms/utils/slot_index_qualification.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/type.h"
#include "pypto/ir/verifier/verifier.h"
#include "src/backend/ascend/a5_nz_insert.h"
#include "src/backend/ascend/pto_ops_internal.h"
#include "src/codegen/pto/buffer_emitter.h"
#include "src/codegen/pto/pto_function_state.h"
#include "src/codegen/pto/vf_emitter.h"
#include "src/codegen/pto/pto_scalar_floor_div_mod_plan.h"
#include "src/codegen/pto/pto_tensor_view_plan.h"
#include "src/ir/transforms/utils/a5_resident_sync.h"
#include "src/ir/transforms/utils/sync_footprint_resolver.h"

namespace pypto {
namespace codegen {
namespace {

using ir::As;

ir::ConstFloatPtr NonFiniteFullTileSplat(const ir::CallPtr& call) {
  if (!ir::IsOp(call, "buffer.full")) return nullptr;
  const auto literal = As<ir::ConstFloat>(call->args_[0]);
  const auto type = As<ir::BufferType>(call->args_[1]->GetType());
  return literal && !std::isfinite(literal->value_) && type->dtype_.IsFloat() &&
                 type->shape_ == type->valid_shape_
             ? literal
             : nullptr;
}

// BufferType is already a physical descriptor; no logical shape, layout, or
// packing is inferred. Vec descriptors are dense row-major or FP32 reduction
// column vectors; Mat/Left/Right/Acc
// descriptors carry their resolved fractal layout and must be whole boxes.
bool NeedsDynamicZeroExtents(const ir::BufferTypePtr& type) {
  return backend::IsEmptyPaddedVec(type) || (backend::IsA5NZInsertDescriptor(type, ir::MemorySpace::Vec) &&
                                             (type->valid_shape_[0] == 0 || type->valid_shape_[1] == 0));
}

std::string BufferTypeString(const ir::BufferTypePtr& type, const ir::Span& span,
                             std::optional<DataType> bitcast_dtype = std::nullopt) {
  CHECK_SPAN(type->shape_.size() == 1 || type->shape_.size() == 2, span)
      << "Direct Buffer IR codegen supports only rank-1 or rank-2 buffers";
  const auto space = type->memory_space_;
  if (backend::IsMatrixBufferSpace(space)) {
    CHECK_SPAN(type->shape_.size() == 2 && backend::IsMatrixBufferDtype(space, type->dtype_) &&
                   backend::SupportsMatrixBufferPadding(space, type->dtype_, type->pad_,
                                                        type->shape_ == type->valid_shape_) &&
                   backend::SupportsMatrixBufferCompact(space, type->dtype_, type->compact_, type->shape_[0],
                                                        type->valid_shape_[0]),
               span)
        << "Direct Buffer IR codegen requires qualified rank-2 cube operand or accumulator geometry in "
        << ir::MemorySpaceToString(space);
  } else if (!backend::IsColumnVectorBufferGeometry(type) && !backend::IsA5NZInsertDescriptor(type, space)) {
    CHECK_SPAN(space == ir::MemorySpace::Vec &&
                   (backend::IsDenseBufferTransferDtype(type->dtype_) || type->dtype_ == DataType::UINT8 ||
                    type->dtype_ == DataType::INT16 || type->dtype_ == DataType::UINT32) &&
                   type->blayout_ == ir::TileLayout::row_major &&
                   type->slayout_ == ir::TileLayout::none_box && type->fractal_ == 512 &&
                   (type->pad_ == ir::PadValue::null || backend::IsFullPaddedVec(type) ||
                    backend::IsEmptyPaddedVec(type) || backend::IsMinimumPaddedVecRowGeometry(type)) &&
                   type->compact_ == ir::CompactMode::null,
               span)
        << "Direct Buffer IR codegen currently requires dense row-major Vec "
           "FP16/BF16/FP32/INT32/INT16/UINT8/UINT32 "
           "buffers "
           "with fractal=512, no compact mode, and qualified padding";
  }
  const bool vector = type->shape_.size() == 1;
  const int64_t rows = vector ? 1 : type->shape_[0];
  const int64_t cols = type->shape_.back();
  const bool empty_padded = NeedsDynamicZeroExtents(type);
  const int64_t valid_rows = empty_padded ? -1 : (vector ? 1 : type->valid_shape_[0]);
  const int64_t valid_cols = empty_padded ? -1 : type->valid_shape_.back();
  TileTypeComponents components;
  components.rows = rows;
  components.cols = cols;
  components.slayout = type->slayout_;
  components.fractal = type->fractal_;
  CheckBoxedTileExtents(type->dtype_, space, components, &span);
  INTERNAL_CHECK(!bitcast_dtype || bitcast_dtype->GetBit() == type->dtype_.GetBit());
  return FormatTileBufTypeString(MemorySpaceToMLIR(space),
                                 DataTypeToMLIR(bitcast_dtype.value_or(type->dtype_)), rows, cols,
                                 type->blayout_, type->slayout_, type->fractal_, type->pad_, type->compact_,
                                 valid_rows, valid_cols, valid_rows == -1, valid_cols == -1);
}

void CheckBufferTensorParameter(const ir::TensorTypePtr& tensor, const ir::Span& span,
                                bool allow_pitched_vec) {
  if (backend::IsBufferScalarGMSource(tensor) || ir::cross_core_pipe::IsFFTSWorkspace(tensor)) {
    return;
  }
  if (tensor->shape_.size() == 5 && tensor->tensor_view_ &&
      (tensor->tensor_view_->layout == ir::TensorLayout::NC1HWC0 ||
       tensor->tensor_view_->layout == ir::TensorLayout::NZ)) {
    CHECK_SPAN(tensor->tensor_view_->pad == ir::PadValue::null &&
                   std::all_of(tensor->shape_.begin(), tensor->shape_.end(),
                               [](const auto& dim) {
                                 const auto value = As<ir::ConstInt>(dim);
                                 return value && value->value_ > 0;
                               }),
               span)
        << "Blocked Buffer GM parameters require static positive unpadded dimensions";
    return;
  }
  CHECK_SPAN((tensor->shape_.size() == 1 || tensor->shape_.size() == 2) &&
                 (backend::IsDenseBufferTransferDtype(tensor->dtype_) ||
                  backend::IsCubeOperandDtype(tensor->dtype_)),
             span)
      << "Direct Buffer IR GM parameters currently require rank-1/rank-2 FP16/BF16/FP32/INT32/INT8 tensors";
  CHECK_SPAN(backend::IsBufferTensorShape(tensor->shape_), span)
      << "Direct Buffer IR GM parameters require positive static or INDEX tensor extents";
  if (allow_pitched_vec && backend::IsA2A3PitchedNdGmTensor(tensor)) return;
  if (tensor->tensor_view_) {
    const auto& view = *tensor->tensor_view_;
    CHECK_SPAN(view.layout == ir::TensorLayout::ND && view.pad == ir::PadValue::null, span)
        << "Direct Buffer IR GM parameters currently require unpadded ND layout";
    if (!view.stride.empty()) {
      if (tensor->shape_.size() == 1) {
        auto s0 = As<ir::ConstInt>(view.stride[0]);
        CHECK_SPAN(view.stride.size() == 1 && s0 && s0->value_ == 1, span)
            << "Direct Buffer IR rank-1 GM parameters require unit stride";
      } else {
        CHECK_SPAN(view.stride.size() == 2, span)
            << "Direct Buffer IR GM parameters require rank-2 packed strides";
        auto cols = As<ir::ConstInt>(tensor->shape_[1]);
        auto rows = As<ir::ConstInt>(tensor->shape_[0]);
        auto row_stride = As<ir::ConstInt>(view.stride[0]);
        auto col_stride = As<ir::ConstInt>(view.stride[1]);
        const bool single_row = rows && rows->value_ == 1;
        CHECK_SPAN(col_stride && col_stride->value_ == 1 &&
                       (ir::structural_equal(view.stride[0], tensor->shape_[1]) ||
                        (single_row && cols && row_stride && row_stride->value_ >= cols->value_)),
                   span)
            << "Direct Buffer IR GM parameters currently require packed row-major strides";
      }
    }
  }
}

bool IsResidentVectorConversion(const ir::CallPtr& call) {
  if (ir::IsOp(call, "buffer.cast")) return true;
  return ir::IsOp(call, "buffer.copy") && call->args_.size() == 2 && call->args_[0] && call->args_[1] &&
         backend::IsA5NDToNZ(As<ir::BufferType>(call->args_[0]->GetType()),
                             As<ir::BufferType>(call->args_[1]->GetType()));
}

class BufferFunctionDetector : public ir::IRVisitor {
 public:
  bool found = false;
  bool has_scalar_points = false;
  bool has_blocked_stores = false;
  bool has_resident_bind = false;
  bool has_vector_conversion = false;

  void VisitFunction(const ir::FunctionPtr& function) override {
    for (const auto& type : function->return_types_) VisitType(type);
    IRVisitor::VisitFunction(function);
  }

  void VisitExpr(const ir::ExprPtr& expr) override {
    if (!expr) return;
    VisitType(expr->GetType());
    IRVisitor::VisitExpr(expr);
  }

  void VisitStmt(const ir::StmtPtr& stmt) override {
    // The default visitor omits For attrs and some scope kinds' attrs. A
    // buffer referenced only there must still select representation validation
    // rather than silently disappearing through the legacy emitter.
    if (auto scope = As<ir::ScopeStmt>(stmt)) VisitAttrs(scope->attrs_);
    if (auto loop = As<ir::ForStmt>(stmt)) VisitAttrs(loop->attrs_);
    IRVisitor::VisitStmt(stmt);
  }

 protected:
  void VisitVarLike_(const ir::VarPtr&) override {}

  [[nodiscard]] bool ShouldVisitScopeAttr(const std::string&) const override { return false; }

  void VisitExpr_(const ir::CallPtr& call) override {
    VisitAttrs(call->kwargs_);
    if (!call->op_) {
      found = true;
      IRVisitor::VisitExpr_(call);
      return;
    }
    const auto& registry = ir::OpRegistry::GetInstance();
    const auto& name = call->op_->name_;
    if (!As<ir::GlobalVar>(call->op_)) {
      // Include malformed buffer-family calls so the representation verifier
      // diagnoses them instead of falling through the legacy Tile emitter.
      found |= name.rfind("buffer.", 0) == 0 ||
               (registry.IsRegistered(name) && registry.GetEntry(name).GetIRStage() == ir::OpIRStage::Buffer);
      has_resident_bind |= ir::IsOp(call, "buffer.bind_reserved_mat");
      has_vector_conversion |= IsResidentVectorConversion(call);
      has_scalar_points |= ir::IsOp(call, "buffer.read") || ir::IsOp(call, "buffer.write");
      if (ir::IsOp(call, "buffer.store") && call->args_.size() == 4 && call->args_[3]) {
        const auto tensor = As<ir::TensorType>(call->args_[3]->GetType());
        has_blocked_stores |= tensor && tensor->shape_.size() == 5;
      }
    }
    IRVisitor::VisitExpr_(call);
  }

  void VisitExpr_(const ir::SubmitPtr& submit) override {
    VisitAttrs(submit->kwargs_);
    IRVisitor::VisitExpr_(submit);
  }

 private:
  void VisitType(const ir::TypePtr& type) {
    if (!type || !visited_types_.insert(type.get()).second) return;
    found |= As<ir::BufferType>(type) != nullptr || As<ir::MultiBufferType>(type) != nullptr;
    if (auto tuple = As<ir::TupleType>(type)) {
      for (const auto& element : tuple->types_) VisitType(element);
    } else {
      ir::var_collectors::VisitTypeExprFields(*this, type);
      if (auto tensor = ir::AsTensorTypeLike(type); tensor && tensor->memref_ && *tensor->memref_) {
        const auto& memref = *tensor->memref_;
        if (visited_memrefs_.insert(memref.get()).second) {
          VisitExpr(memref->base_);
          VisitExpr(memref->byte_offset_);
        }
      }
    }
  }

  void VisitAttrs(const std::vector<std::pair<std::string, std::any>>& attrs) {
    for (const auto& [key, value] : attrs) {
      ir::ForEachAttrExpr(value, [this](const ir::ExprPtr& expr) { VisitExpr(expr); });
    }
  }

  std::unordered_set<const ir::Type*> visited_types_;
  std::unordered_set<const ir::MemRef*> visited_memrefs_;
};

// One additional walk rejects unsupported native recipes before emission. The
// representation verifier separately owns SSA, dominance, and op contracts.
class BufferEmissionPreflight : public ir::IRVisitor {
 public:
  bool has_slots = false;
  explicit BufferEmissionPreflight(ir::FunctionPtr function, bool conversion_supported,
                                   const backend::Backend* backend, const ir::ProgramPtr& program)
      : function_(std::move(function)),
        lane_returns_(ir::cross_core_pipe::TerminalPeerLaneReturns(function_)),
        conversion_supported_(conversion_supported),
        backend_(backend),
        program_(program) {
    step_proof_.BindCallerParameters(
        function_, function_->GetAttr<std::vector<int>>(ir::kAttrBufferPositiveStepParameters, {}));
    for (size_t i = 0; i < function_->params_.size(); ++i) {
      if (auto tensor = As<ir::TensorType>(function_->params_[i]->GetType())) {
        CheckBufferTensorParameter(
            tensor, function_->params_[i]->span_,
            function_->func_type_ == ir::FunctionType::AIV && backend::HasA2A3LocalSyncRecipes(backend_));
        tensor_parameters_.emplace(function_->params_[i].get(), function_->param_directions_[i]);
      }
    }
    for (const auto& result_type : function_->return_types_) {
      CHECK_SPAN(As<ir::TensorType>(result_type), function_->span_)
          << "Direct Buffer IR codegen supports only normalized GM tensor parameter returns";
    }
  }

  void CheckReturns() const {
    CHECK_SPAN(function_->return_types_.empty() || returned_ || lane_returns_.first, function_->span_)
        << "Direct Buffer IR function results require a final normalized GM tensor return";
  }

  void VisitExpr(const ir::ExprPtr& expr) override {
    if (!expr) return;
    // The inherited visitor has default traversal-only handlers as well as
    // native scalar emitters. Reject those traversal-only kinds explicitly.
    using ir::ObjectKind;
    switch (expr->GetKind()) {
      case ObjectKind::Var:
      case ObjectKind::IterArg:
      case ObjectKind::ConstInt:
      case ObjectKind::ConstFloat:
      case ObjectKind::ConstBool:
      case ObjectKind::Call:
      case ObjectKind::MakeTuple:
      case ObjectKind::Add:
      case ObjectKind::Sub:
      case ObjectKind::Mul:
      case ObjectKind::FloorDiv:
      case ObjectKind::FloorMod:
      case ObjectKind::FloatDiv:
      case ObjectKind::Min:
      case ObjectKind::Max:
      case ObjectKind::Eq:
      case ObjectKind::Ne:
      case ObjectKind::Lt:
      case ObjectKind::Le:
      case ObjectKind::Gt:
      case ObjectKind::Ge:
      case ObjectKind::Cast:
      case ObjectKind::And:
      case ObjectKind::Or:
      case ObjectKind::Xor:
      case ObjectKind::BitAnd:
      case ObjectKind::BitOr:
      case ObjectKind::BitXor:
      case ObjectKind::BitShiftLeft:
      case ObjectKind::BitShiftRight:
      case ObjectKind::Not:
      case ObjectKind::Neg:
      case ObjectKind::Abs:
      case ObjectKind::BitNot:
        break;
      default:
        CHECK_SPAN(false, expr->span_)
            << "Expression '" << expr->TypeName() << "' is not supported by direct Buffer IR codegen";
    }
    if (auto type = As<ir::BufferType>(expr->GetType())) {
      const bool reserve = ir::IsOp(As<ir::Call>(expr), "buffer.peer_reserve") ||
                           peer_reserves_.count(ir::AsVarLike(expr).get());
      if (!reserve && descriptors_.insert(type.get()).second) {
        CheckDescriptor(type, expr->span_);
      }
    }
    if (auto multi = As<ir::MultiBufferType>(expr->GetType())) {
      has_slots = true;
      const auto space = multi->element_type_->memory_space_;
      CHECK_SPAN(
          multi->slot_count_ <= ir::kMaxRotatingSlots &&
              (space == ir::MemorySpace::Vec || backend::IsMatrixBufferSpace(space)),
          expr->span_)
          << "Direct Buffer multi-buffer emission requires at most 16 slots in Vec or matrix memory";
      CheckDescriptor(multi->element_type_, expr->span_);
      const auto bytes = backend::PhysicalBufferBytes(multi->element_type_);
      const auto alignment = backend_->GetMemAlignment(space);
      CHECK_SPAN(multi->slot_count_ == 1 || (bytes && alignment > 0 && *bytes % alignment == 0), expr->span_)
          << "Direct Buffer multi-buffer requires native-aligned physical slot stride";
    }
    CHECK_SPAN(!As<ir::Submit>(expr) && !As<ir::TupleGetItemExpr>(expr), expr->span_)
        << "Direct Buffer IR codegen does not yet support task submissions or tuple projections";
    IRVisitor::VisitExpr(expr);
  }

  void VisitControlFlowBody(const ir::ControlFlowBodyPtr& body) override {
    CheckScalarRegionValues(body->yield_values_, body->yield_span_);
    IRVisitor::VisitControlFlowBody(body);
  }

  void CheckDescriptor(const ir::BufferTypePtr& type, const ir::Span& span) const {
    CHECK_SPAN(conversion_supported_ || type->pad_ != ir::PadValue::min, span)
        << "Direct Buffer minimum padding requires A2/A3";
    if (type->memory_space_ == ir::MemorySpace::Vec &&
        backend::IsA5NZInsertDescriptor(type, ir::MemorySpace::Vec)) {
      const auto* spec = backend_->GetExtension<backend::AscendCrossCoreSpec>();
      CHECK_SPAN(spec && spec->SupportsAIVNZMatInsert(type->dtype_), span) << "NZ Vec storage requires A5";
    }
    BufferTypeString(type, span);
  }

  void VisitStmt(const ir::StmtPtr& stmt) override {
    if (!stmt) return;
    CHECK_SPAN(!returned_, stmt->span_) << "Direct Buffer IR codegen requires return to end the function";
    const bool region = As<ir::IfStmt>(stmt) || As<ir::ForStmt>(stmt) || As<ir::WhileStmt>(stmt);
    CHECK_SPAN(region || As<ir::SeqStmts>(stmt) || As<ir::AssignStmt>(stmt) || As<ir::EvalStmt>(stmt) ||
                   As<ir::ReturnStmt>(stmt),
               stmt->span_)
        << "Statement '" << stmt->TypeName() << "' is not supported by direct Buffer IR codegen";
    if (auto ret = As<ir::ReturnStmt>(stmt)) {
      CHECK_SPAN(depth_ == 0 || ret == lane_returns_.first || ret == lane_returns_.second, ret->span_)
          << "Direct Buffer IR codegen supports only final function or peer lane returns";
      CHECK_SPAN(ret->value_.size() == function_->return_types_.size(), ret->span_)
          << "Direct Buffer IR return values must match the declared GM tensor results";
      for (size_t i = 0; i < ret->value_.size(); ++i) {
        auto value = ir::AsVarLike(ret->value_[i]);
        CHECK_SPAN(value && tensor_parameters_.count(value.get()) != 0 &&
                       ir::structural_equal(ir::CloneTypeWithoutMemRef(value->GetType()),
                                            ir::CloneTypeWithoutMemRef(function_->return_types_[i])),
                   ret->span_)
            << "Direct Buffer IR returns must be normalized GM tensor parameters";
      }
      returned_ = depth_ == 0;
    }
    if (auto assign = As<ir::AssignStmt>(stmt)) {
      if (ir::IsOp(As<ir::Call>(assign->value_), "buffer.peer_reserve")) {
        peer_reserves_.insert(assign->var_.get());
      }
      if (As<ir::ScalarType>(assign->var_->GetType())) step_proof_.Define(assign->var_, assign->value_);
      CHECK_SPAN(As<ir::BufferType>(assign->var_->GetType()) ||
                     As<ir::MultiBufferType>(assign->var_->GetType()) ||
                     As<ir::ScalarType>(assign->var_->GetType()),
                 assign->span_)
          << "Direct Buffer IR codegen supports only scalar or buffer assignments";
    }
    if (auto branch = As<ir::IfStmt>(stmt)) CheckScalarRegionValues(branch->return_vars_, stmt->span_);
    if (auto loop = As<ir::WhileStmt>(stmt)) {
      CheckScalarRegionValues(loop->iter_args_, stmt->span_);
      CheckScalarRegionValues(loop->return_vars_, stmt->span_);
    }
    if (auto loop = As<ir::ForStmt>(stmt)) {
      CheckScalarRegionValues(loop->iter_args_, stmt->span_);
      CheckScalarRegionValues(loop->return_vars_, stmt->span_);
      CHECK_SPAN(ir::GetScalarDtype(loop->loop_var_) == DataType::INDEX, loop->span_)
          << "Direct Buffer IR codegen requires an INDEX for-loop induction variable";
      for (const auto& bound : {loop->start_, loop->stop_, loop->step_}) {
        const auto dtype = ir::GetScalarDtype(bound);
        CHECK_SPAN(dtype == DataType::INDEX || dtype.IsSignedInt(), bound->span_)
            << "Direct Buffer IR codegen requires INDEX or signed integer for-loop bounds";
      }
      // scf.for needs a positive step, not a constant one. Share the native
      // launch-count bound with Buffer selection; arbitrary scalar steps still
      // require evidence and remain rejected here.
      CHECK_SPAN(step_proof_.IsPositive(loop->step_), loop->step_->span_)
          << "Direct Buffer IR codegen requires a provably positive for-loop step";
    }
    const bool loop_scope = As<ir::ForStmt>(stmt) || As<ir::WhileStmt>(stmt);
    if (loop_scope) {
      loop_slots_.EnterLoop();
    }
    if (region) ++depth_;
    IRVisitor::VisitStmt(stmt);
    if (region) --depth_;
    if (loop_scope) {
      loop_slots_.ExitLoop();
    }
  }

 protected:
  ir::ProgramPtr program_;
  std::vector<ir::sync::ResidentCoordinates> resident_coords_{1};
  std::map<const ir::Var*, ir::CallPtr> reserve_addresses_;

  void VisitStmt_(const ir::ForStmtPtr& loop) override {
    if (conversion_supported_ || function_->func_type_ != ir::FunctionType::AIV)
      return IRVisitor::VisitStmt_(loop);
    auto enclosing = resident_coords_;
    const auto visits = ir::sync::ResidentCoordinates::LoopVisits(loop);
    // LocalPlan expands one level. Outside that domain an IV must be
    // irrelevant to the window for its coordinates to remain provable.
    if (loop_slots_.InOutermostLoop() && !visits.empty()) {
      resident_coords_.assign(visits.size(), enclosing.front());
      for (size_t i = 0; i < visits.size(); ++i) resident_coords_[i].BindVisit(loop->loop_var_, visits[i]);
    }
    IRVisitor::VisitStmt_(loop);
    resident_coords_ = std::move(enclosing);
  }

  void VisitStmt_(const ir::AssignStmtPtr& stmt) override {
    if (!conversion_supported_ && As<ir::ScalarType>(stmt->var_->GetType()) &&
        function_->func_type_ == ir::FunctionType::AIV) {
      for (auto& coordinates : resident_coords_) coordinates.Define(stmt);
    }
    const auto call = As<ir::Call>(stmt->value_);
    if (ir::IsOp(call, "system.reserve_buffer") || ir::IsOp(call, "system.import_peer_buffer"))
      reserve_addresses_.emplace(stmt->var_.get(), call);
    if (ir::IsOp(call, "buffer.bind_reserved_mat")) {
      const auto found = reserve_addresses_.find(ir::AsVarLike(call->args_.at(0)).get());
      CHECK_SPAN(found != reserve_addresses_.end(), stmt->span_) << "Unbound shared Mat address";
      const auto descriptor = ir::As<ir::BufferType>(call->GetType());
      const auto bytes = backend::PhysicalBufferBytes(descriptor);
      auto reservation = found->second;
      const bool imported = ir::IsOp(reservation, "system.import_peer_buffer");
      CHECK_SPAN(function_->func_type_ == (imported ? ir::FunctionType::AIV : ir::FunctionType::AIC),
                 stmt->span_)
          << "Invalid endpoint for a shared Mat binding";
      if (imported) {
        const auto owner =
            program_ ? program_->GetFunction(reservation->GetKwarg<std::string>("peer_func", "")) : nullptr;
        const auto name = reservation->GetKwarg<std::string>("name", "");
        CHECK_SPAN(owner && owner->func_type_ == ir::FunctionType::AIC && !name.empty(), stmt->span_)
            << "Unknown owner of shared Mat reservation";
        ir::VarPtr address;
        bool matches = false;
        for (const auto& op : ir::transform_utils::FlattenToStmts(owner->body_)) {
          const auto decl = ir::As<ir::AssignStmt>(op);
          const auto init = decl ? ir::As<ir::Call>(decl->value_) : nullptr;
          if (ir::IsOp(init, "system.reserve_buffer") && init->GetKwarg<std::string>("name", "") == name) {
            CHECK_SPAN(!address, stmt->span_) << "Ambiguous shared Mat reservation";
            address = decl->var_;
            reservation = init;
          } else if (address && ir::IsOp(init, "buffer.bind_reserved_mat") && init->args_.size() == 1 &&
                     ir::AsVarLike(init->args_[0]) == address) {
            matches |= ir::structural_equal(descriptor, init->GetType());
          }
        }
        CHECK_SPAN(matches, stmt->span_) << "Imported shared Mat descriptor differs from its owner";
      }
      const int base = reservation->GetKwarg<int>("base", -1), size = reservation->GetKwarg<int>("size", 0);
      CHECK_SPAN(bytes && size > 0 && *bytes == static_cast<uint64_t>(size) && base >= 0 &&
                     backend_->GetMemAlignment(ir::MemorySpace::Mat) &&
                     base % backend_->GetMemAlignment(ir::MemorySpace::Mat) == 0 &&
                     uint64_t(base) + size <= backend_->GetMemSize(ir::MemorySpace::Mat),
                 stmt->span_)
          << "Shared Mat descriptor exceeds its placed reservation";
    }
    IRVisitor::VisitStmt_(stmt);
  }
  void VisitBinaryExpr_(const ir::BinaryExprPtr& expr) override {
    CheckSignedArithmetic(expr);
    CheckSignedArithmetic(expr->left_);
    CheckSignedArithmetic(expr->right_);
    IRVisitor::VisitBinaryExpr_(expr);
  }

  void VisitUnaryExpr_(const ir::UnaryExprPtr& expr) override {
    if (As<ir::Cast>(expr)) {
      const auto source = ir::GetScalarDtype(expr->operand_);
      const auto target = ir::GetScalarDtype(expr);
      // The inherited emitter supports BOOL/index -> unsigned and same-width
      // integer bitcasts. Other unsigned casts need a separate native recipe.
      CHECK_SPAN((!source.IsUnsignedInt() && !target.IsUnsignedInt()) || source == DataType::INDEX ||
                     source == DataType::BOOL || source == target ||
                     (!source.IsFloat() && target != DataType::INDEX && !target.IsFloat() &&
                      source.GetBit() == target.GetBit()),
                 expr->span_)
          << "Unsigned scalar cast is not supported by direct Buffer IR codegen; "
             "pass unsigned address/valid operands directly to buffer operations";
    } else {
      CheckSignedArithmetic(expr);
      CheckSignedArithmetic(expr->operand_);
    }
    IRVisitor::VisitUnaryExpr_(expr);
  }

  void VisitExpr_(const ir::CallPtr& call) override {
    const auto* shared_mat = backend_->GetExtension<backend::AscendCrossCoreSpec>();
    if (shared_mat && shared_mat->SupportsAIVNZMatInsert(DataType::BF16) &&
        (ir::IsOp(call, "system.reserve_buffer") || ir::IsOp(call, "system.import_peer_buffer") ||
         ir::IsOp(call, "system.set_intra_block") || ir::IsOp(call, "system.wait_intra_block") ||
         ir::IsOp(call, "buffer.bind_reserved_mat"))) {
      IRVisitor::VisitExpr_(call);
      return;
    }
    if (ir::cross_core_pipe::IsAuthoredGMProtocolCall(call)) {
      CHECK_SPAN(conversion_supported_, call->span_) << "Direct Buffer GM protocol requires A2/A3";
      if (ir::IsOp(call, "system.set_ffts")) {
        CHECK_SPAN(tensor_parameters_.count(ir::As<ir::Var>(call->args_.front()).get()), call->span_)
            << "Direct Buffer FFTS workspace must be a formal tensor";
      }
      return;
    }
    if (ir::cross_core_pipe::IsPeerPipeSetup(call) || ir::cross_core_pipe::IsBufferPeerTransport(call) ||
        ir::cross_core_pipe::IsHardMixedSyncAll(call)) {
      CHECK_SPAN(conversion_supported_, call->span_) << "Direct Buffer peer transport requires A2/A3";
      IRVisitor::VisitExpr_(call);
      return;
    }
    // Physical synchronization has no Tile/MemRef operands. Admit the existing
    // operations here and let the ordinary backend validate/emit them; Buffer
    // IR must not need a second flag emitter or reconstruct logical Tile IR.
    // Use the existing physical-barrier inventory, including DMA/FIX pipes.
    // Closed current-prefix protocols can drain any qualified local pipe; the
    // ordinary backend still checks and emits its existing native operation.
    if (ir::IsOp(call, "system.set_flag") || ir::IsOp(call, "system.wait_flag") ||
        ir::core_affinity::IsPipeBarrier(call)) {
      IRVisitor::VisitExpr_(call);
      return;
    }
    if (ir::IsOp(call, "buffer.gm_read_bypass")) {
      CHECK_SPAN(backend::SupportsBufferGMBypassRead(
                     call->args_, function_->func_type_ == ir::FunctionType::AIV, backend_),
                 call->span_)
          << "Direct Buffer DCache bypass requires a static packed A5 AIV i32 point";
      IRVisitor::VisitExpr_(call);
      return;
    }
    if (ir::IsOp(call, "buffer.read") || ir::IsOp(call, "buffer.write") || ir::IsOp(call, "buffer.gm_read")) {
      const bool gm_read = ir::IsOp(call, "buffer.gm_read");
      const bool supported_core = function_->func_type_ == ir::FunctionType::AIV ||
                                  (gm_read && function_->func_type_ == ir::FunctionType::AIC);
      const auto* spec = backend_->GetExtension<backend::AscendBufferIrSpec>();
      CHECK_SPAN(spec && spec->supports_scalar_access && supported_core, call->span_)
          << (gm_read ? "Direct Buffer GM scalar read requires A2/A3 AIC or AIV"
                      : "Direct Buffer local scalar access requires A2/A3 AIV");
      IRVisitor::VisitExpr_(call);
      return;
    }
    const bool resident_vector = !conversion_supported_ && IsResidentVectorConversion(call);
    const auto resident_variant =
        resident_vector ? backend::SelectA5ResidentNativeVariant(call, function_->func_type_, *backend_)
                        : backend::BufferNativeVariant{};
    CHECK_SPAN(!resident_vector || resident_variant.sync_qualified, call->span_)
        << (ir::IsOp(call, "buffer.cast")
                ? "This Buffer cast variant currently supports A2/A3 only"
                : "Direct A5 layout conversion requires a qualified native variant");
    if (backend::FindBufferConversionRecipe(call->op_->name_) ||
        backend::FindBufferIndexedRecipe(call->op_->name_) || ir::IsOp(call, "buffer.ci") ||
        ir::IsOp(call, "buffer.ci_workspace")) {
      CHECK_SPAN(conversion_supported_ || resident_vector, call->span_)
          << "Direct Buffer cast/compare/select, sequence and "
             "indexed operations currently supports A2/A3 only";
    }
    if (const auto* axis = backend::FindBufferAxisRecipe(call->op_->name_); axis) {
      CHECK_SPAN(!axis->explicit_workspace ||
                     (conversion_supported_ && function_->func_type_ == ir::FunctionType::AIV),
                 call->span_)
          << "Explicit row broadcast workspace requires the qualified A2/A3 AIV implementation";
      if (axis->explicit_workspace) {
        if (!workspace_footprints_) {
          workspace_footprints_ =
              std::make_unique<ir::sync::SyncFootprintResolver>(function_, nullptr, false, *backend_);
        }
        const auto operation =
            backend::QualifyBufferSyncOperation(call, function_->func_type_, *backend_, false);
        workspace_footprints_->RequireWorkspaceSeparation(operation);
      }
      if (conversion_supported_) {
        backend::ValidateA2A3BufferAxisEncoding(*axis, call);
      }
      bool runtime_valid = false;
      for (const auto& arg : call->args_) {
        if (const auto type = As<ir::BufferType>(arg->GetType())) {
          runtime_valid |=
              std::find(type->valid_shape_.begin(), type->valid_shape_.end(), -1) != type->valid_shape_.end();
        }
      }
      CHECK_SPAN(!runtime_valid || conversion_supported_, call->span_)
          << "Runtime-valid Buffer row operations currently support A2/A3 only";
    }
    if (ir::IsOp(call, "buffer.concat")) {
      CHECK_SPAN(conversion_supported_ && function_->func_type_ == ir::FunctionType::AIV, call->span_)
          << "Direct Buffer concat requires the qualified A2/A3 AIV implementation";
    }
    if (ir::IsOp(call, "buffer.insert") &&
        As<ir::BufferType>(call->args_[0]->GetType())->memory_space_ == ir::MemorySpace::Vec) {
      const auto destination = As<ir::BufferType>(call->args_[3]->GetType());
      const auto* spec = backend_->GetExtension<backend::AscendCrossCoreSpec>();
      const bool supported =
          destination->memory_space_ == ir::MemorySpace::Mat
              ? spec && spec->SupportsAIVNZMatInsert(destination->dtype_) &&
                    std::all_of(resident_coords_.begin(), resident_coords_.end(),
                                [&](const auto& coords) {
                                  return backend::A5NZInsertOperands(coords.AtLane(call, 0)) &&
                                         backend::A5NZInsertOperands(coords.AtLane(call, 1));
                                })
              : conversion_supported_;
      CHECK_SPAN(supported && function_->func_type_ == ir::FunctionType::AIV, call->span_)
          << (destination->memory_space_ == ir::MemorySpace::Mat
                  ? "Direct Buffer Vec to Mat insertion requires a qualified A5 AIV window"
                  : "Direct Buffer Vec insertion requires the qualified A2/A3 AIV implementation");
    }
    if (ir::IsOp(call, "buffer.insert") && call->GetKwarg<bool>("pre_relu", false)) {
      CHECK_SPAN(backend::HasA2A3LocalSyncRecipes(backend_) && function_->func_type_ == ir::FunctionType::AIC,
                 call->span_)
          << "Direct Buffer FIXPIPE pre_relu insertion requires A2/A3 AIC execution";
    }
    for (size_t i = 0; i < call->args_.size(); ++i) {
      if (!backend::IsA5NZInsertDescriptor(As<ir::BufferType>(call->args_[i]->GetType()),
                                           ir::MemorySpace::Vec))
        continue;
      CHECK_SPAN((ir::IsOp(call, "buffer.insert") && i == 0 &&
                  backend::IsA5NZInsertDescriptor(As<ir::BufferType>(call->args_[3]->GetType()),
                                                  ir::MemorySpace::Mat)) ||
                     (ir::IsOp(call, "buffer.copy") && i == 1 &&
                      backend::IsA5NDToNZ(As<ir::BufferType>(call->args_[0]->GetType()),
                                          As<ir::BufferType>(call->args_[1]->GetType()))),
                 call->span_)
          << "Unsupported use of NZ Vec storage";
    }
    const auto role = ir::OpRegistry::GetInstance().GetEntry(call->op_->name_).GetBufferOpRole();
    const bool direct_non_payload =
        role == ir::BufferOpRole::Allocation || role == ir::BufferOpRole::ViewAlias ||
        role == ir::BufferOpRole::MetadataUpdate || role == ir::BufferOpRole::ReadyScalar;
    auto selected_variant = resident_variant;
    if (!resident_vector && role == ir::BufferOpRole::Payload)
      selected_variant = backend::SelectBufferNativeVariant(call, function_->func_type_, backend_);
    const bool direct_payload =
        role == ir::BufferOpRole::Payload && selected_variant.native_op != nullptr &&
        !ir::IsOp(call, "buffer.gm_read") && !ir::IsOp(call, "buffer.read") &&
        !ir::IsOp(call, "buffer.write");
    CHECK_SPAN(direct_non_payload || direct_payload, call->span_)
        << "Operation '" << call->op_->name_ << "' is not supported by direct Buffer IR codegen";
    const bool cube_matmul = ir::IsOp(call, "buffer.matmul") || ir::IsOp(call, "buffer.matmul_acc");
    const bool row_stage = selected_variant.variant_id == "aic_mat_to_left_row";
    if (cube_matmul) {
      const auto support = backend_->CheckOpSupport(call);
      CHECK_SPAN(support.status != backend::OpSupportStatus::Unsupported, call->span_) << support.reason;
      const auto lhs = As<ir::BufferType>(call->args_[0]->GetType());
      const auto acc = As<ir::BufferType>(call->args_[2]->GetType());
      CHECK_SPAN(!backend::HasA2A3LocalSyncRecipes(backend_) ||
                     backend::HasA2A3MatmulRowBacking(lhs->valid_shape_[0], lhs->shape_[0], acc->shape_[0]),
                 call->span_)
          << "A2/A3 TMATMUL with active M=1 requires 16 physical rows in Left and Acc";
    }
    if ((cube_matmul || row_stage) && backend::HasA2A3LocalSyncRecipes(backend_)) {
      if (!workspace_footprints_)
        workspace_footprints_ =
            std::make_unique<ir::sync::SyncFootprintResolver>(function_, nullptr, false, *backend_);
      workspace_footprints_->RequireCubePlacement(call, row_stage);
    }
    if (direct_payload) {
      for (size_t i = 0; i < selected_variant.operand_contracts.size() && i < call->args_.size(); ++i) {
        const auto& contract = selected_variant.operand_contracts[i];
        if (!contract.may_read || contract.read_granularity_bytes <= 0) continue;
        if (!workspace_footprints_) {
          workspace_footprints_ =
              std::make_unique<ir::sync::SyncFootprintResolver>(function_, nullptr, false, *backend_);
        }
        const auto* view = workspace_footprints_->ViewOf(call->args_[i]);
        if (view && view->byte_hull) {
          (void)ir::sync::WidenVecReadWindowForGranularity(
              *view, *view->byte_hull, contract.read_granularity_bytes,
              backend_->GetMemSize(ir::MemorySpace::Vec));
        } else if (resident_vector || !workspace_footprints_->Roots().empty()) {
          CHECK_SPAN(false, call->span_)
              << "Placed native vector read with " << contract.read_granularity_bytes
              << "-byte repeat granularity requires a proved UB address";
        }
      }
    }
    if (ir::IsOp(call, "buffer.alloc_multi") && call->args_.size() == 2) {
      const auto multi = As<ir::MultiBufferType>(call->GetType());
      const auto alignment = backend_->GetMemAlignment(multi->element_type_->memory_space_);
      const auto address = As<ir::ConstInt>(call->args_[1]);
      CHECK_SPAN(multi->slot_count_ == 1 ||
                     (address && alignment > 0 && static_cast<uint64_t>(address->value_) % alignment == 0),
                 call->span_)
          << "Direct Buffer multi-buffer requires a proved native-aligned allocation base";
    }
    if (ir::IsOp(call, "buffer.slot") && !function_->GetAttr<bool>(ir::kAttrPyptoAutosync)) {
      const auto group = ir::AsVarLike(call->args_[0]);
      // Only downstream automatic synchronization is subject to PTOAS #1519.
      CHECK_SPAN(loop_slots_.Allows(group.get(), call->args_[1]), call->span_)
          << "Direct Buffer multi-buffer with distinct co-live loop slots requires qualified "
             "PyPTO synchronization (PTOAS #1519)";
    }
    if (ir::IsOp(call, "buffer.load") || ir::IsOp(call, "buffer.store")) {
      const bool load = ir::IsOp(call, "buffer.load");
      const auto buffer = As<ir::BufferType>(call->args_[load ? 3 : 0]->GetType());
      const auto tensor_type = As<ir::TensorType>(call->args_[load ? 0 : 3]->GetType());
      if (function_->func_type_ == ir::FunctionType::AIV && backend::HasA2A3LocalSyncRecipes(backend_) &&
          backend::IsA2A3PitchedNdGmTensor(tensor_type)) {
        CHECK_SPAN(backend::IsAlignedDenseVecBufferGeometry(buffer), call->span_)
            << "Pitched ND Buffer DMA requires a dense aligned Vec buffer";
      }
      const auto tensor_columns = tensor_type ? As<ir::ConstInt>(tensor_type->shape_.back()) : nullptr;
      // A point-shaped partition may also satisfy an ordinary vector or
      // rectangle DMA contract on a target without scalar GM staging.
      const bool scalar_point = conversion_supported_ && function_->func_type_ == ir::FunctionType::AIV &&
                                backend::SupportsBufferScalarTransfer(call->args_, load);
      const bool vector_1d = backend::SupportsBufferVector1DTransfer(call->args_, load);
      CHECK_SPAN(tensor_type->shape_.size() != 1 || scalar_point || vector_1d, call->span_)
          << "Rank-one Buffer transfer requires a qualified scalar point or vector transfer";
      CHECK_SPAN(
          scalar_point || vector_1d ||
              (!backend::IsColumnVectorBufferGeometry(buffer) &&
               (!tensor_columns || tensor_columns->value_ != 1)) ||
              (conversion_supported_ && backend::SupportsPackedColumnBufferTransfer(tensor_type, buffer)),
          call->span_)
          << "Direct Buffer IR column transfers require the qualified A2/A3 packed singleton-column "
             "GM tensor and "
             "a full-valid aligned FP32 column vector";
      auto tensor = ir::AsVarLike(call->args_[load ? 0 : 3]);
      auto parameter = tensor_parameters_.find(tensor.get());
      CHECK_SPAN(parameter != tensor_parameters_.end(), call->span_)
          << "Direct Buffer IR GM transfers currently require a tensor parameter operand";
      CHECK_SPAN(
          load ? parameter->second != ir::ParamDirection::Out : parameter->second != ir::ParamDirection::In,
          call->span_)
          << "Direct Buffer IR GM transfer conflicts with the tensor parameter direction";
      if (load) {
        const auto policy = static_cast<ir::CachePolicy>(call->GetKwarg<int>("cache", 0));
        CHECK_SPAN(policy == ir::CachePolicy::kDefault || policy == ir::CachePolicy::kBypass, call->span_)
            << "Direct Buffer load supports only DEFAULT and BYPASS cache policies";
      }
    }
    if (ir::IsOp(call, "buffer.set_validshape")) {
      const auto type = As<ir::BufferType>(call->args_[0]->GetType());
      // PTOAS mutates both native valid fields. A fixed field, including the
      // implicit row of rank-1 buffers, has no mutable runtime counterpart.
      CHECK_SPAN(type->valid_shape_.size() == 2 && type->valid_shape_[0] == -1 && type->valid_shape_[1] == -1,
                 call->span_)
          << "Direct Buffer IR set_validshape requires a rank-2 buffer with both valid dimensions dynamic";
    }
    IRVisitor::VisitExpr_(call);
  }

 private:
  template <typename T>
  static void CheckScalarRegionValues(const std::vector<T>& values, const ir::Span& span) {
    for (const auto& value : values) {
      CHECK_SPAN(As<ir::ScalarType>(value->GetType()), span)
          << "Direct Buffer IR codegen currently supports only scalar region results and carries";
    }
  }

  static void CheckSignedArithmetic(const ir::ExprPtr& expr) {
    CHECK_SPAN(!ir::GetScalarDtype(expr).IsUnsignedInt(), expr->span_)
        << "Unsigned scalar arithmetic is not supported by direct Buffer IR codegen; "
           "use INDEX or signed integer arithmetic";
  }

  bool returned_ = false;
  size_t depth_ = 0;
  ir::BufferLoopSlotUses loop_slots_;
  ir::PositiveLoopStepProof step_proof_;
  ir::FunctionPtr function_;
  std::pair<ir::ReturnStmtPtr, ir::ReturnStmtPtr> lane_returns_;
  bool conversion_supported_;
  const backend::Backend* backend_;
  std::unique_ptr<ir::sync::SyncFootprintResolver> workspace_footprints_;
  std::unordered_map<const ir::Var*, ir::ParamDirection> tensor_parameters_;
  std::unordered_set<const ir::BufferType*> descriptors_;
  std::unordered_set<const ir::Var*> peer_reserves_;
};

}  // namespace

struct BufferIREmitter::FunctionState {
  // These identities and SSA names belong to the currently emitted Buffer function.
  std::map<const ir::Var*, ir::ExprPtr> normalized_slot_indices;
  std::unordered_set<const ir::Call*> nonempty_transfers;
  std::unordered_set<std::string> subview_ssas;
};

BufferIREmitter::BufferIREmitter(PTOCodegen& cg) : cg_(cg) {}

void BufferIREmitter::Reset() { state_ = nullptr; }

bool BufferIREmitter::UsesBufferIR(const ir::FunctionPtr& func) {
  if (func->ir_stage_ == ir::FunctionIRStage::Buffer) {
    return true;
  }
  // Transitional compatibility for manually constructed, unmarked Buffer IR.
  BufferFunctionDetector detector;
  detector.VisitFunction(func);
  return detector.found;
}

void BufferIREmitter::GenerateFunction(const ir::FunctionPtr& func) {
  FunctionState state;
  struct ActiveScope {
    FunctionState*& active;
    FunctionState* previous;
    ~ActiveScope() { active = previous; }
  } active_scope{state_, std::exchange(state_, &state)};

  cg_.PrepareFunctionEmission(func);
  auto& core = cg_.fs_->core;
  auto& abi_state = cg_.fs_->abi;
  auto& stream = cg_.stream_;
  const auto& target = cg_.GetBackend();
  auto verified = func;
  if (func->ir_stage_ != ir::FunctionIRStage::Buffer) {
    BufferFunctionDetector detector;
    detector.VisitFunction(func);
    const auto* cross_core = target.GetExtension<backend::AscendCrossCoreSpec>();
    const bool resident_conversion =
        detector.has_vector_conversion && cross_core && cross_core->SupportsAIVNZMatInsert(DataType::BF16);
    if (detector.has_scalar_points || detector.has_blocked_stores || detector.has_resident_bind ||
        resident_conversion) {
      // Unmarked bodies using these recipes need the same lexical and storage
      // checks, including disjoint input and output for layout conversions.
      auto explicit_buffer = std::make_shared<ir::Function>(*func);
      explicit_buffer->ir_stage_ = ir::FunctionIRStage::Buffer;
      verified = explicit_buffer;
    }
  }
  auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{verified}, "BufferCodegen", func->span_);
  std::vector<Diagnostic> diagnostics;
  ir::CreateBufferIRPropertyVerifier()->Verify(program, diagnostics);
  for (const auto& diagnostic : diagnostics) {
    CHECK_SPAN(diagnostic.severity != DiagnosticSeverity::Error, diagnostic.span)
        << "Invalid Buffer IR (" << diagnostic.rule_name << "): " << diagnostic.message;
  }
  for (const auto& param : func->params_) {
    CHECK_SPAN(As<ir::ScalarType>(param->GetType()) || As<ir::TensorType>(param->GetType()), param->span_)
        << "Direct Buffer IR codegen currently supports only scalar and ordinary GM tensor parameters; "
           "the device buffer-parameter ABI is not yet implemented";
  }
  const auto* spec = target.GetExtension<backend::AscendBufferIrSpec>();
  BufferEmissionPreflight preflight(
      func, spec && spec->supports_conversion_and_indexed_ops, &target,
      cg_.scalar_offset_program_ ? cg_.scalar_offset_program_ : cg_.vf_emitter_->Program());
  const auto abi = backend::AnalyzeAscendKernelAbi(func, target);
  preflight.VisitFunction(func);
  preflight.CheckReturns();
  const auto parameters = PrepareEntryParameters(*func, {}, cg_.fs_->cross_core.gm_pipe_workspace_parameter);

  if (preflight.has_slots) {
    ir::CanonicalSlotCollector canonical_slots;
    canonical_slots.VisitFunction(func);
    CHECK_SPAN(func->GetAttr<bool>(ir::kAttrPyptoAutosync) || canonical_slots.unsupported_bases.empty(),
               func->span_)
        << "Direct Buffer delegated slot selection requires a bounded constant or a canonical nonnegative "
           "modulo";
    core.unsigned_slot_remainders = std::move(canonical_slots.remainders);
    state.normalized_slot_indices = std::move(canonical_slots.normalized_indices);
  }
  state.nonempty_transfers =
      ir::BufferRuntimeValidAnalysis(func, /*collect_guards=*/true).NonEmptyTransfers();
  stream << "  func.func @" << func->name_ << "(";
  for (size_t i = 0; i < parameters.abi_order.size(); ++i) {
    const auto& param = parameters.abi_order[i];
    const std::string name = "%arg" + std::to_string(i);
    core.used_ssa_names.insert(name.substr(1));
    cg_.BindVarToMlir(param, name);
    if (i != 0) stream << ", ";
    stream << name << ": ";
    if (auto tensor = As<ir::TensorType>(param->GetType())) {
      stream << "!pto.ptr<" << cg_.GetTypeString(tensor->dtype_) << ">";
      if (!cg_.BindGMPipeWorkspace(param)) {
        cg_.RegisterBasePtr(param, name);
      }
    } else {
      stream << cg_.GetTypeString(As<ir::ScalarType>(param->GetType())->dtype_);
    }
  }
  // Use the same identity-based collector as the wrapper and Tile emitter.
  // Explicit scalar dimensions are already bound; shared implicit dimensions
  // get one trailing INDEX argument even when multiple tensors reference them.
  const auto dynamic_dimensions = CollectTensorShapeDynVars(func);
  for (size_t i = 0; i < dynamic_dimensions.size(); ++i) {
    const std::string name = "%arg" + std::to_string(parameters.abi_order.size() + i);
    core.used_ssa_names.insert(name.substr(1));
    cg_.BindVarToMlir(dynamic_dimensions[i], name);
    if (!parameters.abi_order.empty() || i) stream << ", ";
    stream << name << ": index";
  }
  // The wrapper supplies SPMD identities after all user parameters. Detect
  // these scalar queries during preflight, without legacy storage discovery.
  bool has_parameters = !parameters.abi_order.empty() || !dynamic_dimensions.empty();
  const auto append_identity = [&](std::string& binding, const char* name) {
    binding = std::string("%") + name;
    core.used_ssa_names.insert(name);
    if (has_parameters) stream << ", ";
    stream << binding << ": i32";
    has_parameters = true;
  };
  if (abi.uses_l2_cache_offset) {
    abi_state.l2_cache_offset_arg = "%__pypto_l2_cache_offset";
    core.used_ssa_names.insert("__pypto_l2_cache_offset");
    if (has_parameters) stream << ", ";
    stream << abi_state.l2_cache_offset_arg << ": i64";
    has_parameters = true;
  }
  if (abi.uses_spmd_block_ops) {
    append_identity(abi_state.spmd_block_idx_arg, "__pypto_spmd_block_idx");
    append_identity(abi_state.spmd_block_num_arg, "__pypto_spmd_block_num");
  }
  if (abi.uses_subblock_param) {
    append_identity(abi_state.spmd_subblock_idx_arg, "__pypto_spmd_subblock_idx");
  }
  // Reserve every ABI name before assigning view names.
  for (const auto& view : parameters.views) {
    cg_.BindTensorView(view.parameter, cg_.NewNamedTemp(view.parameter->name_hint_ + "_view"));
  }
  stream << ")";
  if (func->func_type_ == ir::FunctionType::AIC) {
    stream << " attributes {pto.kernel_kind = #pto.kernel_kind<cube>}";
  } else if (func->func_type_ == ir::FunctionType::AIV) {
    stream << " attributes {pto.kernel_kind = #pto.kernel_kind<vector>}";
  }
  stream << " {\n";
  ++cg_.indent_level_;
  core.constants_indent = cg_.GetIndent();
  auto saved_stream = std::move(stream);
  stream = std::move(core.body_section);
  cg_.EmitMakeTensorViews(parameters.views);
  if (func->body_) cg_.VisitStmt(func->body_);
  const std::string body = stream.str();
  stream = std::move(saved_stream);
  stream << core.constants_section.str() << body << cg_.GetIndent() << "return\n";
  --cg_.indent_level_;
  stream << "  }\n";
}

std::string BufferIREmitter::BufferInsOutsClause(const std::vector<ir::ExprPtr>& inputs,
                                                 const ir::ExprPtr& destination,
                                                 const std::string& attributes) {
  return BufferInsOutsClause(inputs, std::vector<ir::ExprPtr>{destination}, attributes);
}

std::string BufferIREmitter::BufferInsOutsClause(const std::vector<ir::ExprPtr>& inputs,
                                                 const std::vector<ir::ExprPtr>& destinations,
                                                 const std::string& attributes) {
  const auto resolve = [this](const std::vector<ir::ExprPtr>& operands) {
    std::vector<std::pair<std::string, std::string>> values;
    values.reserve(operands.size());
    for (const auto& operand : operands) {
      values.emplace_back(cg_.GetExprAsCode(operand), "");
    }
    for (size_t i = 0; i < operands.size(); ++i) {
      values[i].second = cg_.GetExprTypeAnnotation(operands[i]);
    }
    return values;
  };
  // Resolve the two lists in order; formatting cannot discover or repair storage.
  const auto ins = resolve(inputs);
  const auto outs = resolve(destinations);
  return backend::pto_ops_detail::FormatInsOutsClause(ins, outs, attributes);
}

bool BufferIREmitter::TryEmitCall(const ir::CallPtr& call, const ir::VarPtr& result) {
  if (!IsActive() || !call) return false;
  const auto& registry = ir::OpRegistry::GetInstance();
  if (As<ir::GlobalVar>(call->op_) || !registry.IsRegistered(call->op_->name_) ||
      registry.GetEntry(call->op_->name_).GetIRStage() != ir::OpIRStage::Buffer) {
    return false;
  }
  PTOCodegen::SpanScope call_loc(&cg_, &call->span_);
  if (ir::IsOp(call, "buffer.peer_reserve") || ir::IsOp(call, "buffer.peer_pop")) {
    INTERNAL_CHECK_SPAN(result, call->span_) << "Buffer receive storage requires an SSA result";
    const auto name = cg_.NewNamedTemp(result->name_hint_);
    cg_.BindVarToMlir(result, name);
    cg_.SetCurrentResultBuf(name);
    if (ir::IsOp(call, "buffer.peer_reserve")) {
      backend::pto_ops_detail::EmitPeerReserve(call, cg_);
    } else {
      const auto type = As<ir::BufferType>(result->GetType());
      cg_.RegisterTileBufType(name, BufferTypeString(type, call->span_));
      std::pair<std::string, std::string> valid;
      if (type->valid_shape_ != type->shape_) {
        const auto extents = As<ir::MakeTuple>(call->args_[1]);
        valid.first = cg_.EmitArithOperand(extents->elements_[0], "index");
        valid.second = cg_.EmitArithOperand(extents->elements_[1], "index");
      }
      backend::pto_ops_detail::EmitBufferPeerTransport(call, cg_, valid);
    }
    cg_.SetCurrentResultBuf("");
  } else if (ir::IsOp(call, "buffer.bind_reserved_mat")) {
    const auto type = As<ir::BufferType>(result->GetType());
    const auto name = cg_.NewNamedTemp(result->name_hint_);
    const auto descriptor = BufferTypeString(type, call->span_);
    const auto address = cg_.NewTemp();
    cg_.Emit(address + " = arith.extui " + cg_.GetExprAsCode(call->args_[0]) + " : i32 to i64");
    cg_.Emit(name + " = pto.alloc_tile addr = " + address + " : " + descriptor);
    cg_.BindVarToMlir(result, name);
    cg_.RegisterTileBufType(name, descriptor);
  } else if (ir::IsOp(call, "buffer.peer_reserve_addr")) {
    INTERNAL_CHECK_SPAN(result, call->span_) << "Buffer reserve address requires an SSA result";
    cg_.BindVarToMlir(result, cg_.GetExprAsCode(call->args_[0]));
  } else if (ir::cross_core_pipe::IsBufferPeerTransport(call)) {
    backend::pto_ops_detail::EmitBufferPeerTransport(call, cg_);
  } else if (ir::IsOp(call, "buffer.get_block_idx") || ir::IsOp(call, "buffer.get_block_num") ||
             ir::IsOp(call, "buffer.get_subblock_idx")) {
    INTERNAL_CHECK_SPAN(result, call->span_) << "Internal error: Buffer SPMD query needs an SSA result";
    const std::string argument = ir::IsOp(call, "buffer.get_block_idx")   ? cg_.GetSpmdBlockIdxArgSSA()
                                 : ir::IsOp(call, "buffer.get_block_num") ? cg_.GetSpmdBlockNumArgSSA()
                                                                          : cg_.GetSpmdSubblockIdxArgSSA();
    INTERNAL_CHECK_SPAN(!argument.empty(), call->span_)
        << "Internal error: Buffer SPMD query requires a kernel ABI parameter";
    const auto name = cg_.NewNamedTemp(result->name_hint_);
    cg_.Emit(name + " = arith.index_cast " + argument + " : i32 to index");
    cg_.BindVarToMlir(result, name);
  } else if (ir::IsOp(call, "buffer.gm_read") || ir::IsOp(call, "buffer.gm_read_bypass")) {
    INTERNAL_CHECK_SPAN(result, call->span_) << "Buffer GM scalar read requires an SSA result";
    registry.ValidateBufferCall(call);
    const auto name = cg_.NewNamedTemp(result->name_hint_);
    backend::pto_ops_detail::EmitScalarTensorRead(call, cg_, name);
    cg_.BindVarToMlir(result, name);
  } else if (ir::IsOp(call, "buffer.read") || ir::IsOp(call, "buffer.write")) {
    // Registry validation proves physical layout and native offset capacity.
    // Function preflight proves range for each runtime coordinate.
    // Keep the exact payload cut: the result is a blocking S value, not a
    // speculative descriptor read or a cacheable GM scalar load.
    registry.ValidateBufferCall(call);
    const bool read = ir::IsOp(call, "buffer.read");
    INTERNAL_CHECK_SPAN(read == static_cast<bool>(result), call->span_)
        << "Internal error: scalar Buffer result binding disagrees with its operation";
    const auto type = As<ir::BufferType>(call->args_[0]->GetType());
    const auto indices = As<ir::MakeTuple>(call->args_[1]);
    const auto layout = backend::GetBufferScalarPointLayout(type, indices);
    INTERNAL_CHECK_SPAN(layout, call->span_) << "Internal error: missing checked scalar point layout";
    const auto scaled = [&](const ir::ExprPtr& coordinate, int64_t stride) {
      if (const auto constant = As<ir::ConstInt>(coordinate)) {
        return constant->value_ == 0 ? std::string{}
                                     : cg_.GetOrEmitConstant(constant->value_ * stride, DataType::INDEX);
      }
      const auto value = cg_.EmitArithOperand(coordinate, "index");
      if (stride == 1) return value;
      const auto factor = cg_.GetOrEmitConstant(stride, DataType::INDEX);
      const auto result = cg_.NewTemp();
      cg_.Emit(result + " = arith.muli " + value + ", " + factor + " : index");
      return result;
    };
    const auto row = As<ir::ConstInt>(indices->elements_[0]);
    const auto col = As<ir::ConstInt>(indices->elements_[1]);
    std::string index;
    if (row && col) {
      index = cg_.GetOrEmitConstant(row->value_ * layout->row_stride + col->value_ * layout->col_stride,
                                    DataType::INDEX);
    } else {
      const auto row_offset = scaled(indices->elements_[0], layout->row_stride);
      const auto col_offset = scaled(indices->elements_[1], layout->col_stride);
      if (row_offset.empty() || col_offset.empty()) {
        index = row_offset.empty() ? col_offset : row_offset;
      } else {
        index = cg_.NewTemp();
        cg_.Emit(index + " = arith.addi " + row_offset + ", " + col_offset + " : index");
      }
    }
    const auto source = cg_.GetExprAsCode(call->args_[0]);
    const auto descriptor = cg_.GetExprTypeAnnotation(call->args_[0]);
    if (read) {
      const auto name = cg_.NewNamedTemp(result->name_hint_);
      cg_.Emit(name + " = pto.tgetval ins(" + source + ", " + index + " : " + descriptor +
               ", index) outs : " + cg_.GetTypeString(type->dtype_));
      cg_.BindVarToMlir(result, name);
    } else {
      cg_.Emit("pto.tsetval ins(" + index + ", " + cg_.GetExprAsCode(call->args_[2]) + " : index, " +
               cg_.GetExprTypeAnnotation(call->args_[2]) + ") outs(" + source + " : " + descriptor + ")");
    }
  } else if (ir::IsOp(call, "buffer.alloc_multi")) {
    INTERNAL_CHECK_SPAN(result, call->span_) << "Internal error: multi-buffer allocation needs an SSA result";
    const auto multi = As<ir::MultiBufferType>(result->GetType());
    INTERNAL_CHECK_SPAN(multi, call->span_) << "Internal error: multi-buffer allocation has wrong result";
    const std::string address = call->args_.size() == 2 ? cg_.EmitArithOperand(call->args_[1], "i64") : "";
    const std::string name = cg_.NewNamedTemp(result->name_hint_);
    const std::string element = BufferTypeString(multi->element_type_, call->span_);
    // A one-slot family is still useful to the analysis, but PTOAS's multi
    // descriptor requires count >= 2. Its unique slot is the ordinary allocation.
    const std::string descriptor =
        multi->slot_count_ == 1
            ? element
            : FormatMultiTileBufTypeString(element, static_cast<uint64_t>(multi->slot_count_));
    cg_.Emit(name + (multi->slot_count_ == 1 ? " = pto.alloc_tile" : " = pto.alloc_multi_tile") +
             (address.empty() ? "" : " addr = " + address) + " : " + descriptor);
    cg_.BindVarToMlir(result, name);
    cg_.RegisterTileBufType(name, descriptor);
  } else if (ir::IsOp(call, "buffer.slot")) {
    INTERNAL_CHECK_SPAN(result, call->span_) << "Internal error: slot selection needs an SSA result";
    const auto multi = As<ir::MultiBufferType>(call->args_[0]->GetType());
    INTERNAL_CHECK_SPAN(multi, call->span_) << "Internal error: slot selection requires a multi-buffer";
    const std::string source = cg_.GetExprAsCode(call->args_[0]);
    const std::string element = BufferTypeString(multi->element_type_, call->span_);
    if (multi->slot_count_ == 1) {
      cg_.BindVarToMlir(result, source);
    } else {
      const auto normalized = state_->normalized_slot_indices.find(result.get());
      const auto& slot_index =
          normalized == state_->normalized_slot_indices.end() ? call->args_[1] : normalized->second;
      const std::string index = cg_.EmitArithOperand(slot_index, "index");
      const std::string name = cg_.NewNamedTemp(result->name_hint_);
      cg_.Emit(name + " = pto.multi_tile_get " + source + "[" + index +
               "] : " + FormatMultiTileBufTypeString(element, static_cast<uint64_t>(multi->slot_count_)) +
               " -> " + element);
      cg_.BindVarToMlir(result, name);
      cg_.RegisterTileBufType(name, element);
    }
  } else if (ir::IsOp(call, "buffer.alloc")) {
    INTERNAL_CHECK_SPAN(result, call->span_) << "Internal error: buffer.alloc needs its explicit SSA result";
    const auto type = As<ir::BufferType>(result->GetType());
    INTERNAL_CHECK_SPAN(type, call->span_) << "Internal error: buffer.alloc result must be BufferType";
    const auto valid = As<ir::MakeTuple>(call->args_[0]);
    // Native allocation operands are present only for dynamic type dimensions.
    // Static extents (including the implicit row of a rank-1 buffer) live in
    // the immutable descriptor; supplying both representations is invalid PTO.
    std::vector<std::string> dimensions(2);
    size_t dynamic = 0;
    const size_t first_native_axis = 2 - type->shape_.size();
    const bool empty_padded = NeedsDynamicZeroExtents(type);
    for (size_t axis = 0; axis < type->valid_shape_.size(); ++axis) {
      if (type->valid_shape_[axis] == -1) {
        dimensions[first_native_axis + axis] = cg_.EmitArithOperand(valid->elements_[dynamic++], "index");
      } else if (empty_padded) {
        // PTO-ISA has no static-zero valid-extent overload. Initialize the
        // native dynamic descriptor from the immutable logical zero.
        dimensions[first_native_axis + axis] =
            cg_.GetOrEmitConstant(type->valid_shape_[axis], DataType::INDEX);
      }
    }
    const std::string address = call->args_.size() == 2 ? cg_.EmitArithOperand(call->args_[1], "i64") : "";
    const std::string name = cg_.NewNamedTemp(result->name_hint_);
    const std::string descriptor = BufferTypeString(type, call->span_);
    cg_.Emit(name + " = pto.alloc_tile" + (address.empty() ? "" : " addr = " + address) +
             (dimensions[0].empty() ? "" : " valid_row = " + dimensions[0]) +
             (dimensions[1].empty() ? "" : " valid_col = " + dimensions[1]) + " : " + descriptor);
    cg_.BindVarToMlir(result, name);
    cg_.RegisterTileBufType(name, descriptor);
  } else if (ir::IsOp(call, "buffer.subview") || ir::IsOp(call, "buffer.reshape")) {
    const auto type = As<ir::BufferType>(call->GetType());
    const std::string descriptor = BufferTypeString(type, call->span_);
    const std::string name = cg_.NewNamedTemp(result->name_hint_);
    const std::string source = cg_.GetExprAsCode(call->args_[0]);
    const std::string source_type = cg_.GetExprTypeAnnotation(call->args_[0]);
    if (ir::IsOp(call, "buffer.subview")) {
      const auto offsets = As<ir::MakeTuple>(call->args_[1]);
      const auto row = cg_.EmitArithOperand(offsets->elements_[0], "index");
      const auto col = cg_.EmitArithOperand(offsets->elements_[1], "index");
      // PTOAS types each result valid dimension from the explicit clause:
      // a constant operand for a static dimension, an SSA value for `?`.
      std::string valid;
      if (call->args_.size() == 3) {
        const auto extents = As<ir::MakeTuple>(call->args_[2]);
        valid = " valid [" + cg_.EmitArithOperand(extents->elements_[0], "index") + ", " +
                cg_.EmitArithOperand(extents->elements_[1], "index") + "]";
      }
      cg_.Emit(name + " = pto.subview " + source + "[" + row + ", " + col + "] sizes [" +
               std::to_string(type->shape_[0]) + ", " + std::to_string(type->shape_[1]) + "]" + valid +
               " : " + source_type + " -> " + descriptor);
    } else {
      cg_.Emit(name + " = pto.treshape " + source + " : " + source_type + " -> " + descriptor);
    }
    if (ir::IsOp(call, "buffer.subview") || state_->subview_ssas.count(source))
      state_->subview_ssas.insert(name);
    cg_.BindVarToMlir(result, name);
    cg_.RegisterTileBufType(name, descriptor);
  } else if (ir::IsOp(call, "buffer.set_validshape")) {
    const auto shape = As<ir::MakeTuple>(call->args_[1]);
    std::vector<std::string> dimensions;
    if (shape->elements_.size() == 1)
      dimensions.push_back(cg_.GetOrEmitConstant(int64_t{1}, DataType::INDEX));
    for (const auto& extent : shape->elements_) {
      dimensions.push_back(cg_.EmitArithOperand(extent, "index"));
    }
    cg_.Emit("pto.set_validshape " + cg_.GetExprAsCode(call->args_[0]) + ", " + dimensions[0] + ", " +
             dimensions[1] + " : " + cg_.GetExprTypeAnnotation(call->args_[0]));
  } else {
    // Share backend native variant selection with AutoSync so codegen and sync
    // analysis consume the exact same selected instruction descriptor.
    const bool select_subview =
        ir::IsOp(call, "buffer.sel") && (state_->subview_ssas.count(cg_.GetExprAsCode(call->args_[1])) ||
                                         state_->subview_ssas.count(cg_.GetExprAsCode(call->args_[2])) ||
                                         state_->subview_ssas.count(cg_.GetExprAsCode(call->args_[4])));
    const auto selected_variant = backend::SelectBufferNativeVariant(
        call, cg_.fs_->core.current_function->func_type_, cg_.GetBackend(),
        select_subview ? backend::SelectBacking::Subview : backend::SelectBacking::Dense);
    INTERNAL_CHECK_SPAN(selected_variant.native_op != nullptr, call->span_)
        << "Internal error: missing selected native variant for " << call->op_->name_;
    const std::string native_op = selected_variant.native_op;
    if (ir::IsOp(call, "buffer.load") || ir::IsOp(call, "buffer.store")) {
      const bool load = ir::IsOp(call, "buffer.load");
      const auto tensor = ir::AsVarLike(call->args_[load ? 0 : 3]);
      const auto buffer = call->args_[load ? 3 : 0];
      const auto offsets = As<ir::MakeTuple>(call->args_[1]);
      const auto extents = As<ir::MakeTuple>(call->args_[2]);
      if (ir::tile_view_semantics::HasZeroValidExtent(extents->elements_)) return true;
      std::vector<std::string> offset_values;
      std::vector<std::string> extent_values;
      for (const auto& offset : offsets->elements_) {
        offset_values.push_back(cg_.EmitArithOperand(offset, "index"));
      }
      for (const auto& extent : extents->elements_) {
        extent_values.push_back(cg_.EmitArithOperand(extent, "index"));
      }
      const auto type = As<ir::TensorType>(tensor->GetType());
      const auto blocked =
          !load && type->shape_.size() == 5
              ? ir::DescribeBlockedStore(As<ir::BufferType>(buffer->GetType()), type, offsets, extents)
              : std::nullopt;
      if (!load && type->shape_.size() == 5) {
        CHECK_SPAN(blocked && selected_variant.sync_qualified &&
                       ir::BlockedStoreOffsetsInBounds(*blocked, cg_.GetScalarOffsetFacts()),
                   call->span_)
            << "Blocked Buffer store requires qualified target, geometry and in-bounds offsets";
      }
      const std::string partition_type = backend::pto_ops_detail::MakePartitionTensorViewType(
          backend::pto_ops_detail::GetDimStrings(extents->elements_), cg_.GetTypeString(type->dtype_));
      const auto tensor_view = backend::pto_ops_detail::GetTransferTensorView(tensor, call, cg_);
      const bool guarded =
          state_->nonempty_transfers.count(call.get()) == 0 &&
          backend::pto_ops_detail::BeginNonEmptyRegion(extents->elements_, cg_, extent_values);
      const std::string partition = backend::pto_ops_detail::EmitPartitionViewPTO(
          tensor->name_hint_, tensor_view, cg_.GetTensorViewTypeString(type.get()), partition_type,
          offset_values, extent_values, cg_);
      std::string buffer_operand = cg_.GetExprAsCode(buffer) + " : " + cg_.GetExprTypeAnnotation(buffer);
      if (blocked) {
        if (const auto scale = ir::GetOptionalDoubleKwarg(call->kwargs_, "pre_quant")) {
          buffer_operand +=
              ", " + backend::pto_ops_detail::EmitFixpipeScalarWord(cg_, type->dtype_, scale) + " : i64";
        }
      }
      const std::string tensor_operand = partition + " : " + partition_type;
      std::string attributes;
      if (load && static_cast<ir::CachePolicy>(call->GetKwarg<int>("cache", 0)) == ir::CachePolicy::kBypass) {
        if (cg_.GetBackend().RequireExtension<backend::AscendTargetSpec>().toolchain.pto_target_arch ==
            "a5") {
          attributes = " {l2_hint = #pto.load_l2_hint<not_alloc_keep>}";
        } else {
          attributes = " {cache_policy = #pto.load_cache_policy<l2_bypass>}";
          if (!cg_.GetL2CacheOffsetArgSSA().empty()) {
            attributes += " offset = " + cg_.GetL2CacheOffsetArgSSA() + " : i64";
          }
        }
      } else if (!load && call->GetKwarg<int>("atomic", 0) != 0) {
        const auto source = As<ir::BufferType>(buffer->GetType());
        CHECK_SPAN(cg_.GetBackend().RequireExtension<backend::AscendTargetSpec>().toolchain.pto_target_arch ==
                           "a2a3" &&
                       source &&
                       backend::SupportsBufferStoreMode(call->GetKwarg<int>("atomic", 0),
                                                        source->memory_space_, source->dtype_, type->dtype_),
                   call->span_)
            << "Atomic store requires the qualified A2/A3 FP32 Acc writeback";
        attributes = " {atomicType = #pto<atomic_type atomic_add>}";
      }
      cg_.Emit(load ? native_op + " ins(" + tensor_operand + ") outs(" + buffer_operand + ")" + attributes
                    : native_op + " ins(" + buffer_operand + ") outs(" + tensor_operand + ")" + attributes);
      backend::pto_ops_detail::EndNonEmptyRegion(guarded, cg_);
    } else if (const auto literal = NonFiniteFullTileSplat(call)) {
      const auto& destination = call->args_[1];
      const auto type = As<ir::BufferType>(destination->GetType());
      const auto integer = type->dtype_ == DataType::FP32 ? DataType::INT32 : DataType::INT16;
      const auto scalar = cg_.NewTemp();
      const auto view = cg_.NewTemp();
      const auto integer_type = DataTypeToMLIR(integer);
      const auto native_view = BufferTypeString(type, call->span_, integer);
      cg_.Emit(scalar + " = arith.constant " + FormatFloatConstant(literal->value_, type->dtype_) + " : " +
               integer_type);
      cg_.Emit(view + " = pto.bitcast " + cg_.GetExprAsCode(destination) + " : " +
               cg_.GetExprTypeAnnotation(destination) + " -> " + native_view);
      cg_.Emit(
          native_op + " " +
          backend::pto_ops_detail::FormatInsOutsClause({{scalar, integer_type}}, {{view, native_view}}, ""));
    } else if (ir::IsOp(call, "buffer.ci") || ir::IsOp(call, "buffer.ci_workspace")) {
      const std::string start = cg_.GetExprAsCode(call->args_[0]);
      const std::string start_type = cg_.GetExprTypeAnnotation(call->args_[0]);
      const std::string descending = call->GetKwarg<bool>("descending", false) ? "true" : "false";
      if (ir::IsOp(call, "buffer.ci_workspace")) {
        cg_.Emit(native_op + " ins(" + start + ", " + cg_.GetExprAsCode(call->args_[1]) + " : " + start_type +
                 ", " + cg_.GetExprTypeAnnotation(call->args_[1]) + ") outs(" +
                 cg_.GetExprAsCode(call->args_[2]) + " : " + cg_.GetExprTypeAnnotation(call->args_[2]) +
                 ") {descending = " + descending + "}");
      } else {
        cg_.Emit(native_op + " ins(" + start + " : " + start_type + ") outs(" +
                 cg_.GetExprAsCode(call->args_[1]) + " : " + cg_.GetExprTypeAnnotation(call->args_[1]) +
                 ") {descending = " + descending + "}");
      }
    } else if (const auto* indexed = backend::FindBufferIndexedRecipe(call->op_->name_)) {
      if (indexed->compare) {
        const std::string mode = call->GetKwarg<int>("cmp_mode") == 0 ? "eq" : "gt";
        cg_.Emit(native_op + " " +
                 BufferInsOutsClause({call->args_[0], call->args_[1], call->args_[2]},
                                     std::vector<ir::ExprPtr>{call->args_[4], call->args_[5]}) +
                 " {cmpMode = #pto<cmp " + mode +
                 ">, offset = " + std::to_string(call->GetKwarg<int>("offset", 0)) + " : i32}");
      } else {
        cg_.Emit(native_op + " " +
                 BufferInsOutsClause({call->args_.begin(), call->args_.end() - 1}, call->args_.back()));
      }
    } else if (const auto* conversion = backend::FindBufferConversionRecipe(call->op_->name_)) {
      std::string attributes;
      using K = backend::BufferConversionKind;
      if (conversion->kind == K::Cast) {
        const auto mode = call->GetKwarg<int>("mode", 0);
        const auto dst_type = ir::As<ir::BufferType>(call->args_.back()->GetType());
        const int default_sat =
            dst_type ? static_cast<int>(ir::EmittedSaturationModeFor(dst_type->dtype_)) : 0;
        const int sat = call->GetKwarg<int>("saturation_mode", default_sat);
        attributes = "{rmode = #pto<round_mode " + backend::pto_ops_detail::round_modes.at(mode) +
                     ">, satmode = #pto<saturation_mode " + ir::SaturationModeToPTOString(sat) + ">}";
      } else if (conversion->kind == K::Compare || conversion->kind == K::CompareScalar) {
        attributes = "{cmpMode = #pto<cmp " +
                     backend::pto_ops_detail::cmp_modes.at(call->GetKwarg<int>("cmp_type")) + ">}";
      }
      cg_.Emit(
          native_op + " " +
          BufferInsOutsClause({call->args_.begin(), call->args_.end() - 1}, call->args_.back(), attributes));
    } else if (ir::IsOp(call, "buffer.matmul") || ir::IsOp(call, "buffer.matmul_acc")) {
      cg_.CheckCubeInstruction(call, 0, 1);
      const bool accumulate = ir::IsOp(call, "buffer.matmul_acc");
      std::vector<ir::ExprPtr> inputs{call->args_[0], call->args_[1]};
      if (accumulate) inputs.insert(inputs.begin(), call->args_[2]);
      cg_.Emit(
          native_op + " " + BufferInsOutsClause(inputs, call->args_[2]) +
          FormatMatmulTf32Attr(
              call, cg_.GetBackend().RequireExtension<backend::AscendTargetSpec>().supports_matmul_tf32));
    } else if (ir::IsOp(call, "buffer.extract") || ir::IsOp(call, "buffer.insert")) {
      if (ir::IsOp(call, "buffer.extract") &&
          cg_.GetBackend().RequireExtension<backend::AscendTargetSpec>().toolchain.pto_target_arch ==
              "a2a3") {
        INTERNAL_CHECK_SPAN(call->args_.size() == 4 && call->args_[0] && call->args_[3], call->span_)
            << "Internal error: buffer.extract requires a source buffer, offsets and a destination buffer";
        const auto source = As<ir::BufferType>(call->args_[0]->GetType());
        const auto destination = As<ir::BufferType>(call->args_[3]->GetType());
        INTERNAL_CHECK_SPAN(source && source->shape_.size() == 2 && destination &&
                                destination->shape_.size() == 2 && destination->valid_shape_.size() == 2,
                            call->span_)
            << "Internal error: buffer.extract requires rank-two source and destination buffers";
        backend::pto_ops_detail::CheckA2A3ExtractCoordinate(call->args_[1], "row", source->shape_[0],
                                                            destination->shape_[0]);
        backend::pto_ops_detail::CheckA2A3ExtractCoordinate(call->args_[2], "column", source->shape_[1],
                                                            destination->shape_[1]);
        if (source->memory_space_ == ir::MemorySpace::Vec &&
            destination->memory_space_ == ir::MemorySpace::Vec) {
          for (size_t dim = 0; dim < 2; ++dim) {
            const int64_t valid = destination->valid_shape_[dim];
            backend::pto_ops_detail::CheckA2A3VecExtractValidExtent(
                valid >= 0 ? std::optional<int64_t>{valid} : std::nullopt, destination->shape_[dim],
                dim == 0 ? "row" : "column", call->span_);
          }
        }
      }
      if (ir::IsOp(call, "buffer.insert") &&
          backend::IsA5NZInsertDescriptor(As<ir::BufferType>(call->args_[0]->GetType()),
                                          ir::MemorySpace::Vec) &&
          NeedsDynamicZeroExtents(As<ir::BufferType>(call->args_[0]->GetType())))
        return true;
      const std::string row = cg_.EmitArithOperand(call->args_[1], "index");
      const std::string col = cg_.EmitArithOperand(call->args_[2], "index");
      const auto attributes = ir::IsOp(call, "buffer.insert") && call->GetKwarg<bool>("pre_relu", false)
                                  ? " {reluPreMode = #pto<relu_pre_mode normal_relu>}"
                                  : "";
      cg_.Emit(native_op + " ins(" + cg_.GetExprAsCode(call->args_[0]) + ", " + row + ", " + col + " : " +
               cg_.GetExprTypeAnnotation(call->args_[0]) + ", index, index) outs(" +
               cg_.GetExprAsCode(call->args_[3]) + " : " + cg_.GetExprTypeAnnotation(call->args_[3]) + ")" +
               attributes);
    } else if (ir::IsOp(call, "buffer.transpose")) {
      cg_.Emit(native_op + " " + BufferInsOutsClause({call->args_[0], call->args_[1]}, call->args_[2]));
    } else {
      const auto* recipe = backend::FindBufferElementwiseRecipe(call->op_->name_);
      const auto* axis_recipe = backend::FindBufferAxisRecipe(call->op_->name_);
      INTERNAL_CHECK_SPAN(recipe || axis_recipe || ir::IsOp(call, "buffer.copy"), call->span_)
          << "Internal error: missing preflighted buffer emitter for " << call->op_->name_;
      const size_t input_count = recipe ? recipe->inputs.size() : axis_recipe ? axis_recipe->InputCount() : 1;
      std::ostringstream line;
      line << native_op << " "
           << BufferInsOutsClause(
                  {call->args_.begin(), call->args_.begin() + static_cast<std::ptrdiff_t>(input_count)},
                  call->args_.back());
      if (recipe && recipe->precision != backend::BufferPrecisionKind::None &&
          call->GetKwarg<bool>("high_precision", false)) {
        line << backend::pto_ops_detail::FormatPrecisionAttribute(
            backend::BufferPrecisionAttributeName(recipe->precision));
        cg_.WarnIfHighPrecisionIgnored(recipe->logical_op, recipe->native_op, call->span_);
      }
      cg_.Emit(line.str());
    }
  }
  cg_.fs_->core.current_expr_value.clear();
  return true;
}

}  // namespace codegen
}  // namespace pypto
