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

#include "src/ir/transforms/dsa/access_footprint.h"

#include <any>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/ascend/ascend_tile_access.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/core/dtype.h"
#include "pypto/ir/cast_saturation.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/storage_size.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/utils/buffer_view_analysis.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/per_kernel_memory_planner.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/ir/transforms/dsa/operation_effects.h"

namespace pypto::ir::dsa_adapter {
namespace {

StorageRef StorageOf(const TypePtr& type) {
  const auto shaped = As<ShapedType>(type);
  if (!shaped) return {};
  const auto ref = GetTypeMemRef(type).value_or(nullptr);
  return {shaped->GetMemorySpace(), ref ? ref->base_ : nullptr};
}

TypePtr SlotType(const OperationSite& site, const SlotEffects& slot) {
  if (slot.binding) return slot.binding->GetType();
  if (slot.is_result) {
    const auto type = site.operation->GetType();
    const auto tuple = As<TupleType>(type);
    return tuple ? tuple->types_[slot.index] : type;
  }
  const auto call = As<Call>(site.operation);
  return (call ? call->args_ : As<Submit>(site.operation)->args_)[slot.index]->GetType();
}

using Rectangle = std::array<uint64_t, 2>;

// Index direct assignments for scalar evaluation and storage provenance.
// A loop argument or join does not identify a unique definition.
class DefinitionIndex : public IRVisitor {
 public:
  DefinitionIndex(std::unordered_map<const Var*, ExprPtr>& definitions,
                  std::function<void(const ExprPtr&, const Var*)> record_alias)
      : definitions_(definitions), record_alias_(std::move(record_alias)) {}

  std::vector<AssignStmtPtr> assignments;
  std::vector<ForStmtPtr> counted_loops;
  std::unordered_set<const Var*> loop_indices;

 private:
  // Only statements define bindings. A shared expression DAG must not
  // expand into a traversal for each path to a leaf.
  void VisitExpr(const ExprPtr&) override {}

  void VisitStmt_(const AssignStmtPtr& stmt) override {
    assignments.push_back(stmt);
    definitions_.emplace(stmt->var_.get(), stmt->value_);
    if (AsVarLike(stmt->value_)) record_alias_(stmt->value_, stmt->var_.get());
  }

  void VisitStmt_(const IfStmtPtr& stmt) override {
    IRVisitor::VisitStmt_(stmt);
    // IfStmt always has two bodies with matching yields. An omitted else
    // is an empty body with no result slots.
    for (size_t i = 0; i < stmt->return_vars_.size(); ++i) {
      const auto* result = stmt->return_vars_[i].get();
      record_alias_(stmt->then_body_->yield_values_.at(i), result);
      record_alias_(stmt->else_body_->yield_values_.at(i), result);
    }
  }

  void VisitLoopStmt_(const LoopStmtPtr& stmt) override {
    if (const auto loop = As<ForStmt>(stmt)) {
      counted_loops.push_back(loop);
      loop_indices.insert(loop->loop_var_.get());
    }
    IRVisitor::VisitLoopStmt_(stmt);
    for (size_t i = 0; i < stmt->iter_args_.size(); ++i) {
      const auto& carry = stmt->iter_args_[i];
      // Include zero trips, the backedge and the final carried value.
      record_alias_(carry->initValue_, carry.get());
      record_alias_(stmt->body_->yield_values_.at(i), carry.get());
      record_alias_(carry, stmt->return_vars_.at(i).get());
    }
  }

  std::unordered_map<const Var*, ExprPtr>& definitions_;
  std::function<void(const ExprPtr&, const Var*)> record_alias_;
};

struct Scalars {
  const std::unordered_map<const Var*, ExprPtr>& definitions;
  const VisitFacts& visit;

  std::optional<int64_t> Get(const ExprPtr& expr) const {
    // Bound the total number of nodes, including shared subexpressions.
    unsigned remaining = 32;
    return Evaluate(expr, remaining);
  }

 private:
  std::optional<int64_t> Evaluate(const ExprPtr& expr, unsigned& remaining) const {
    if (!expr || !remaining) return std::nullopt;
    --remaining;
    const auto type = As<ScalarType>(expr->GetType());
    if (!type) return std::nullopt;
    const auto dtype = type->dtype_;
    if (const auto literal = As<ConstBool>(expr)) return literal->value_;
    const auto binding = visit.values.find(expr.get());
    int64_t value;
    if (const auto literal = As<ConstInt>(expr)) {
      value = literal->value_;
    } else if (binding != visit.values.end()) {
      value = binding->second;
    } else if (const auto var = As<Var>(expr)) {
      const auto def = definitions.find(var.get());
      if (def == definitions.end()) return std::nullopt;
      const auto resolved = Evaluate(def->second, remaining);
      if (!resolved) return std::nullopt;
      value = *resolved;
    } else {
      const auto binary = As<BinaryExpr>(expr);
      if (!binary || !dtype.IsIndexLike()) return std::nullopt;
      const auto left = Evaluate(binary->left_, remaining);
      const auto right = Evaluate(binary->right_, remaining);
      if (!left || !right) return std::nullopt;
      if (As<Add>(binary)) {
        if (__builtin_add_overflow(*left, *right, &value)) return std::nullopt;
      } else if (As<Mul>(binary)) {
        if (__builtin_mul_overflow(*left, *right, &value)) return std::nullopt;
      } else if (As<FloorDiv>(binary) && *left >= 0 && *right > 0) {
        value = *left / *right;
      } else if (As<FloorMod>(binary) && *right > 0) {
        value = *left % *right;
        if (value < 0) value += *right;
      } else {
        return std::nullopt;
      }
    }
    if (dtype == DataType::BOOL && (value == 0 || value == 1)) return value;
    if (!dtype.IsIndexLike() || (dtype.IsUnsignedInt() && value < 0)) return std::nullopt;
    return value;
  }
};

std::optional<Rectangle> BoundRectangle(const std::vector<ExprPtr>& dimensions, const Scalars& scalars) {
  if (dimensions.size() != 2) return std::nullopt;
  const auto rows = scalars.Get(dimensions[0]);
  const auto cols = scalars.Get(dimensions[1]);
  if (!rows || !cols || *rows < 0 || *cols < 0) return std::nullopt;
  return Rectangle{static_cast<uint64_t>(*rows), static_cast<uint64_t>(*cols)};
}

std::optional<Rectangle> StaticRectangle(const std::vector<ExprPtr>& dimensions) {
  if (dimensions.size() != 2) return std::nullopt;
  const auto rows = GetConstantDimension(dimensions[0]);
  const auto cols = GetConstantDimension(dimensions[1]);
  if (!rows || !cols || *rows < 0 || *cols < 0) return std::nullopt;
  return Rectangle{static_cast<uint64_t>(*rows), static_cast<uint64_t>(*cols)};
}

bool Fits(const Rectangle& child, const Rectangle& origin, const Rectangle& parent) {
  for (size_t i = 0; i < 2; ++i) {
    if (origin[i] > parent[i] || child[i] > parent[i] - origin[i]) return false;
  }
  return true;
}

bool PlainVec(const TileTypePtr& tile, PadValue pad = PadValue::null) {
  if (!tile || tile->memory_space_ != MemorySpace::Vec || tile->shape_.size() != 2 ||
      tile->dtype_.GetBit() < 8 || tile->dtype_.GetBit() % 8 != 0 || tile->dtype_.IsPackedFp4()) {
    return false;
  }
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  return view.blayout == TileLayout::row_major && view.slayout == TileLayout::none_box && view.pad == pad &&
         view.compact == CompactMode::null &&
         (!view.start_offset || GetConstantDimension(view.start_offset) == 0) &&
         (view.stride.empty() ||
          (view.stride.size() == 2 && GetConstantDimension(view.stride[1]) == 1 &&
           GetConstantDimension(view.stride[0]) == GetConstantDimension(tile->shape_[1])));
}

// The native Tile emitter maps a singleton trailing GM dimension to DN.
// Require an ordinary ND partition and a representable GM row stride.
bool FitsPartition(const ExprPtr& tensor, const ExprPtr& offsets, const TileTypePtr& tile,
                   const Rectangle& valid, const Scalars& scalars,
                   const std::unordered_set<const Var*>* runtime_origins = nullptr) {
  const auto gm = AsTensorTypeLike(tensor->GetType());
  const auto tuple = As<MakeTuple>(offsets);
  if (!AsVarLike(tensor) || !gm || gm->dtype_ != tile->dtype_ || !tuple ||
      !tensor_view_semantics::IsStaticContiguousTensor(*gm)) {
    return false;
  }
  const auto shape = StaticRectangle(gm->shape_);
  if (!shape || tuple->elements_.size() != 2 || (*shape)[0] == 0 || (*shape)[1] <= 1 ||
      (*shape)[1] > std::numeric_limits<int32_t>::max() / tile->dtype_.GetByte() ||
      !Fits(valid, {0, 0}, *shape)) {
    return false;
  }
  // ND DMA uses the GM origin only to select the external address. For
  // fully valid local tiles accept an unbound index, never a failed
  // evaluation of an arbitrary expression or a known invalid origin.
  for (size_t axis = 0; axis < 2; ++axis) {
    const auto& expr = tuple->elements_[axis];
    if (const auto offset = scalars.Get(expr)) {
      if (*offset < 0 || static_cast<uint64_t>(*offset) > (*shape)[axis] - valid[axis]) return false;
    } else {
      const auto var = As<Var>(expr);
      if (!runtime_origins || !var || !runtime_origins->count(var.get()) ||
          scalars.visit.values.count(var.get()) || scalars.definitions.count(var.get()) ||
          (*shape)[0] > std::numeric_limits<int64_t>::max() / tile->dtype_.GetByte() / (*shape)[1]) {
        return false;
      }
    }
  }
  if (!gm->tensor_view_) return true;
  const auto& view = *gm->tensor_view_;
  return view.pad == PadValue::null &&
         (view.valid_shape.empty() || StaticRectangle(view.valid_shape) == shape) &&
         (view.stride.empty() || StaticRectangle(view.stride) == Rectangle{(*shape)[1], 1});
}

bool OrdinaryLoad(const CallPtr& call, const TileTypePtr& tile, const Rectangle& shape,
                  const Rectangle& valid_shape, const Scalars& scalars) {
  if (call->args_.size() != 3 && call->args_.size() != 4) return false;
  // The native emitter uses the physical shape when valid_shape is omitted.
  const auto sizes = As<MakeTuple>(call->args_[2]);
  const auto valid = call->args_.size() == 4 ? As<MakeTuple>(call->args_[3]) : sizes;
  const auto source = AsTensorTypeLike(call->args_[0]->GetType());
  const auto offsets = As<MakeTuple>(call->args_[1]);
  // GM offsets affect the DMA proof but cannot change the allocated
  // native tile's physical pitch or the origin of a later scalar access.
  return source && AsVarLike(call->args_[0]) && source->dtype_ == tile->dtype_ && offsets &&
         offsets->elements_.size() == 2 && sizes && valid && StaticRectangle(sizes->elements_) == shape &&
         BoundRectangle(valid->elements_, scalars) == valid_shape;
}

bool LiteralFill(const CallPtr& call, const TileTypePtr& tile, const Rectangle& shape) {
  if (call->args_.size() != 2 || call->GetKwarg<DataType>("dtype", DataType{}) != tile->dtype_) return false;
  const auto sizes = As<MakeTuple>(call->args_[0]);
  return sizes && StaticRectangle(sizes->elements_) == shape &&
         (As<ConstInt>(call->args_[1]) || As<ConstFloat>(call->args_[1]));
}

// MemRef offsets already include the slot. Check the selected range before
// interpreting the offset, including for slices that narrow the MemRef size.
std::optional<uint64_t> CheckedOffset(const MemRefPtr& ref, uint64_t extent, const Scalars& scalars,
                                      bool owner = false) {
  if (!ref || ref->is_pinned_ || !ref->slot_count_ || extent % ref->slot_count_ != 0) return std::nullopt;
  const auto offset = scalars.Get(ref->byte_offset_);
  if (!offset || *offset < 0) return std::nullopt;
  const auto slot = ref->slot_index_ ? scalars.Get(*ref->slot_index_) : std::optional<int64_t>{0};
  if (!slot || *slot < 0 || static_cast<uint64_t>(*slot) >= ref->slot_count_ ||
      (ref->slot_count_ > 1 && !ref->slot_index_)) {
    return std::nullopt;
  }
  const uint64_t size = extent / ref->slot_count_;
  const uint64_t start = static_cast<uint64_t>(*slot) * size;
  const uint64_t origin = static_cast<uint64_t>(*offset);
  // The multi-buffer emitter selects the slot's start for a direct owner.
  // Only a proven subview or lane may add an intra-slot displacement.
  if (owner && origin != start) return std::nullopt;
  if (origin < start || origin > start + size || ref->size_ > start + size - origin) return std::nullopt;
  return origin;
}

std::optional<VecWindow> StorageWindow(const backend::Backend& backend, const VarPtr& result,
                                       const AllocationExtents& extents, const BufferViewAnalysis::View& view,
                                       const Scalars& scalars, PadValue pad = PadValue::null) {
  const auto tile = As<TileType>(result->GetType());
  if (!PlainVec(tile, pad)) return std::nullopt;
  const auto ref = GetTypeMemRef(tile).value_or(nullptr);
  if (!ref || !ref->base_) return std::nullopt;
  const auto extent = extents.find(ref->base_.get());
  if (extent == extents.end() || extent->second > backend.GetMemSize(MemorySpace::Vec) ||
      utils::StaticPhysicalAllocationBytes(tile, MemorySpace::Vec) != ref->size_) {
    return std::nullopt;
  }
  const auto offset = CheckedOffset(ref, extent->second, scalars, true);
  if (!offset || ref->size_ != extent->second / ref->slot_count_) return std::nullopt;
  const auto shape = StaticRectangle(tile->shape_);
  const auto valid = BoundRectangle(GetValidShape(tile), scalars);
  if (!shape || !valid || view.window || !view.row_bytes || !Fits(*valid, {0, 0}, *shape)) {
    return std::nullopt;
  }
  return VecWindow{result.get(), *shape, *valid, *offset, static_cast<uint64_t>(*view.row_bytes)};
}

std::optional<VecWindow> RootWindow(const backend::Backend& backend, const CallPtr& call,
                                    const VarPtr& result, const AllocationExtents& extents,
                                    const BufferViewAnalysis::View& view, const Scalars& scalars) {
  const bool load = IsOp(call, "tile.load");
  const bool create = IsOp(call, "tile.create");
  if (!result || (!load && !create && !IsOp(call, "tile.full")) || !backend.GetOpInfo(call->op_->name_) ||
      backend.CheckOpSupport(call).status != backend::OpSupportStatus::Supported) {
    return std::nullopt;
  }
  const auto window = StorageWindow(backend, result, extents, view, scalars);
  if (!window) return std::nullopt;
  const auto tile = As<TileType>(result->GetType());
  const auto& shape = window->shape;
  const auto& valid = window->valid;
  if (load) {
    if (!OrdinaryLoad(call, tile, shape, valid, scalars)) return std::nullopt;
  } else if (create) {
    if (call->args_.size() != 1 || call->GetKwarg<DataType>("dtype", DataType{}) != tile->dtype_) {
      return std::nullopt;
    }
    const auto sizes = As<MakeTuple>(call->args_[0]);
    if (!sizes || StaticRectangle(sizes->elements_) != shape || valid != shape) return std::nullopt;
  } else if (valid != shape || !LiteralFill(call, tile, shape)) {
    return std::nullopt;
  }
  return window;
}

bool FullShape(const TileTypePtr& tile, const Rectangle& shape) {
  return PlainVec(tile) && shape[0] && shape[1] && StaticRectangle(tile->shape_) == shape &&
         StaticRectangle(GetValidShape(tile)) == shape;
}

// TBinOp, TBinSOp, TUnaryOp and TCvt use 32-byte blocks. A masked
// final repeat is exact only at a block boundary. TCvtTail steps by
// the physical row pitch in an eight-bit repeat-stride field.
bool FullBlockRows(const TileTypePtr& tile, const Rectangle& shape) {
  const auto bytes = tile->dtype_.GetByte();
  return shape[1] <= 255 * 32 / bytes && shape[1] * bytes % 32 == 0;
}

bool SupportsDirectVecDestination(const backend::Backend& backend, const CallPtr& call,
                                  const TileTypePtr& result, const BufferViewAnalysis& views) {
  const bool binary = IsOp(call, "tile.add") || IsOp(call, "tile.sub") || IsOp(call, "tile.mul") ||
                      IsOp(call, "tile.minimum") || IsOp(call, "tile.maximum");
  const bool scalar = IsOp(call, "tile.adds") || IsOp(call, "tile.subs") || IsOp(call, "tile.muls");
  const bool cast = IsOp(call, "tile.cast");
  if ((!binary && !scalar && !cast && !IsOp(call, "tile.abs")) ||
      call->args_.size() != (binary || scalar ? 2 : 1) || (!cast && !call->kwargs_.empty()) || !result ||
      (result->dtype_ != DataType::FP32 && result->dtype_ != DataType::FP16 &&
       !(cast && result->dtype_ == DataType::BF16))) {
    return false;
  }
  const auto* info = backend.GetOpInfo(call->op_->name_);
  if (!info || !info->codegen_func ||
      backend.CheckOpSupport(call).status != backend::OpSupportStatus::Supported) {
    return false;
  }
  const auto shape = StaticRectangle(result->shape_);
  const auto type = As<TileType>(call->GetType());
  if (!shape || !FullShape(type, *shape) || type->dtype_ != result->dtype_) return false;
  for (size_t i = 0; i < (binary ? 2 : 1); ++i) {
    const auto& arg = call->args_[i];
    const auto input = As<TileType>(arg->GetType());
    if (!AsVarLike(arg) || !FullShape(input, *shape) || (!cast && input->dtype_ != result->dtype_) ||
        views.IsWindow(arg) || !views.HasDenseRowPitch(arg) ||
        StorageOf(input).base == StorageOf(result).base) {
      return false;
    }
  }
  if (scalar) {
    const auto value = As<ScalarType>(call->args_[1]->GetType());
    return value && value->dtype_ == DataType::FP32 && result->dtype_ == DataType::FP32;
  }
  // The simple arithmetic emitters bind their result directly. tcvt only uses
  // GenerateInsOutsClause when neither explicit nor implicit scratch is needed.
  if (!cast) return true;
  const auto src = As<TileType>(call->args_[0]->GetType());
  const auto narrow = [](DataType dtype) { return dtype == DataType::FP16 || dtype == DataType::BF16; };
  if (call->GetKwarg<DataType>("target_type", DataType{}) != result->dtype_ ||
      !((src->dtype_ == DataType::FP32 && narrow(result->dtype_)) ||
        (narrow(src->dtype_) && result->dtype_ == DataType::FP32))) {
    return false;
  }
  const backend::OpScratchRequest request{
      src->dtype_, std::nullopt, result->dtype_,
      GetEmittedSaturationMode(call) == static_cast<int>(SaturationMode::kOn), src};
  const auto plan = backend.PlanOpScratch(call->op_->name_, request);
  return plan && plan->status == backend::OpScratchStatus::NotRequired;
}

bool VectorInstructionRows(const CallPtr& call, const Rectangle& shape) {
  // An aligned destination can still support an ordinary store when
  // the producer has a partial block or an unrepresentable stride.
  if (!FullBlockRows(As<TileType>(call->GetType()), shape)) return false;
  for (const auto& arg : call->args_) {
    if (const auto tile = As<TileType>(arg->GetType()); tile && !FullBlockRows(tile, shape)) return false;
  }
  return true;
}

bool SupportsLiteralVectorFill(const CallPtr& call, const TileTypePtr& tile, const Rectangle& shape) {
  // TExpandS.hpp uses a contiguous vector_dup count for full row-major
  // tiles. Restrict the proof to the native 16- and 32-bit lane types.
  const auto dtype = tile->dtype_;
  return (dtype == DataType::FP16 || dtype == DataType::BF16 || dtype == DataType::FP32 ||
          dtype == DataType::INT16 || dtype == DataType::INT32) &&
         FullShape(As<TileType>(call->GetType()), shape) && As<TileType>(call->GetType())->dtype_ == dtype &&
         FullBlockRows(tile, shape);
}

// InitMemRef emits allocs for parameters too, and preserves pinning on
// the allocation statement. Check both before trusting an addressed handle.
using LocalBases = std::unordered_map<const Var*, MemorySpace>;

LocalBases IndexLocalBases(const FunctionPtr& function, const AllocationExtents& extents) {
  LocalBases bases;
  const auto body = As<SeqStmts>(function->body_);
  if (!body) return bases;
  for (const auto& stmt : body->stmts_) {
    const auto assign = As<AssignStmt>(stmt);
    if (!assign) continue;
    const auto alloc = As<Call>(assign->value_);
    if (!IsOp(alloc, "tile.alloc") || alloc->args_.size() != 2 || GetPinnedAllocBase(stmt)) continue;
    const auto space = As<ConstInt>(alloc->args_[0]);
    const auto bytes = As<ConstInt>(alloc->args_[1]);
    const auto extent = extents.find(assign->var_.get());
    if (space && space->value_ >= static_cast<int64_t>(MemorySpace::Vec) &&
        space->value_ <= static_cast<int64_t>(MemorySpace::Acc) && bytes && bytes->value_ > 0 &&
        extent != extents.end() && extent->second == static_cast<uint64_t>(bytes->value_)) {
      bases.emplace(assign->var_.get(), static_cast<MemorySpace>(space->value_));
    }
  }
  for (const auto& param : function->params_) {
    const auto storage = StorageOf(param->GetType());
    bases.erase(storage.base.get());
  }
  return bases;
}

bool LocalSingleSlot(const TileTypePtr& tile, const LocalBases& local_bases) {
  const auto ref = GetTypeMemRef(tile).value_or(nullptr);
  if (!ref || ref->is_pinned_ || ref->slot_count_ != 1 || ref->slot_index_) return false;
  const auto found = local_bases.find(ref->base_.get());
  return found != local_bases.end() && found->second == tile->memory_space_;
}

std::optional<VecWindow> DeclaredWindow(const backend::Backend& backend, const VarPtr& result,
                                        const AllocationExtents& extents,
                                        const BufferViewAnalysis::View& view, const LocalBases& local_bases,
                                        const Scalars& scalars, PadValue pad = PadValue::null) {
  const auto tile = As<TileType>(result->GetType());
  if (!LocalSingleSlot(tile, local_bases)) return std::nullopt;
  const auto window = StorageWindow(backend, result, extents, view, scalars, pad);
  if (!window || !window->shape[0] || !window->shape[1] || window->offset != 0 ||
      window->pitch != window->shape[1] * tile->dtype_.GetByte() ||
      StaticRectangle(GetValidShape(tile)) != window->shape) {
    return std::nullopt;
  }
  return window;
}

bool IsSpecialVec(const CallPtr& call) {
  return IsOp(call, "tile.col_expand") || IsOp(call, "tile.gather_mask") || IsOp(call, "tile.gather");
}

bool GatherType(DataType dtype) {
  return dtype == DataType::FP16 || dtype == DataType::FP32 || dtype == DataType::INT16 ||
         dtype == DataType::INT32;
}

bool SupportedBlockType(DataType dtype) {
  return GatherType(dtype) || dtype == DataType::BF16 || dtype == DataType::INT8 ||
         dtype == DataType::UINT8 || dtype == DataType::UINT16 || dtype == DataType::UINT32;
}

// The row-axis mask selects columns in each repeat. A compact destination
// gives no evidence about the exact source blocks consumed by VREDUCEv2.
bool MaskResult(const CallPtr& call, const TileTypePtr& src, const TileTypePtr& dst, const VecWindow& input,
                const VecWindow& output) {
  int pattern = 0;
  std::optional<DataType> dtype;
  for (const auto& [key, value] : call->kwargs_) {
    if (key == "mask_pattern") {
      const auto* mask = std::any_cast<int>(&value);
      if (!mask || pattern) return false;
      pattern = *mask;
    } else if (key == "output_dtype") {
      const auto* requested = std::any_cast<DataType>(&value);
      if (!requested || dtype) return false;
      dtype = *requested;
    } else {
      return false;
    }
  }
  if (pattern < 1 || pattern > 7 || !GatherType(src->dtype_) || dtype.value_or(src->dtype_) != dst->dtype_ ||
      dst->dtype_.GetBit() != src->dtype_.GetBit() || input.shape[0] > 255 || input.pitch > 255 * 32 ||
      input.pitch % 32 || input.offset % 32) {
    return false;
  }
  const uint64_t stride = pattern == 7 ? 1 : (pattern <= 2 ? 2 : 4);
  return input.shape[0] == output.shape[0] && input.shape[1] == output.shape[1] * stride;
}

bool TiedToInput(const OperationSite& site) {
  const auto& slots = site.effects.slots;
  if (!site.result || slots.empty()) return false;
  const auto& result = slots.back();
  return result.is_result && result.index == 0 && result.binding == site.result &&
         result.aliased_argument == 0;
}

// Both names need an addressed declaration. A copy retains the native
// origin for subviews, while reshape starts a new row pitch at the same byte.
std::optional<VecWindow> AliasWindow(const backend::Backend& backend, const VarPtr& source,
                                     const VarPtr& result, const OperationSite* reshape,
                                     const AllocationExtents& extents, const BufferViewAnalysis& views,
                                     const LocalBases& local_bases, const Scalars& scalars) {
  const auto parent = DeclaredWindow(backend, source, extents, views.Get(source), local_bases, scalars);
  const auto native = views.Get(result);
  auto child = DeclaredWindow(backend, result, extents, native, local_bases, scalars);
  if (!parent || !child) return std::nullopt;
  const auto src = As<TileType>(source->GetType());
  const auto dst = As<TileType>(result->GetType());
  const auto from = GetDefinedMemRef(src);
  const auto to = GetDefinedMemRef(dst);
  if (src->dtype_ != dst->dtype_ || from->base_ != to->base_ || from->size_ != to->size_ ||
      parent->offset != child->offset) {
    return std::nullopt;
  }
  if (!reshape) {
    if (parent->shape != child->shape || parent->pitch != child->pitch) return std::nullopt;
    child->native_root = native.root.get();
    return child;
  }
  const auto call = As<Call>(reshape->operation);
  const auto requested = As<MakeTuple>(call->args_[1]);
  const auto type = As<TileType>(call->GetType());
  if (!TiedToInput(*reshape) || reshape->effects.may_have_unlisted_effects || !call->kwargs_.empty() ||
      !backend.GetOpInfo(call->op_->name_) ||
      backend.CheckOpSupport(call).status != backend::OpSupportStatus::Supported || !requested ||
      StaticRectangle(requested->elements_) != child->shape || !PlainVec(type) ||
      type->dtype_ != dst->dtype_ || StaticRectangle(type->shape_) != child->shape ||
      StaticRectangle(GetValidShape(type)) != child->shape || native.root != result) {
    return std::nullopt;
  }
  return child;
}

bool DirectPayloadResult(const OperationSite& site) {
  const auto& effects = site.effects;
  if (effects.may_have_unlisted_effects || effects.slots.empty()) return false;
  const auto& output = effects.slots.back();
  if (!output.is_result || output.index != 0 || output.binding != site.result || output.aliased_argument ||
      output.role != Role::Payload || output.read.kind != Effect::Never ||
      output.write.kind != Effect::Always) {
    return false;
  }
  for (size_t i = 0; i + 1 < effects.slots.size(); ++i) {
    const auto& input = effects.slots[i];
    if (input.is_result || input.role != Role::Payload || input.read.kind != Effect::Always ||
        input.write.kind != Effect::Never) {
      return false;
    }
  }
  return true;
}

std::optional<VecWindow> SliceWindow(const CallPtr& call, const VarPtr& result, const VecWindow& parent,
                                     const AllocationExtents& extents, const BufferViewAnalysis::View& view,
                                     const Scalars& scalars) {
  if ((call->args_.size() != 3 && call->args_.size() != 4) || !call->kwargs_.empty()) return std::nullopt;
  const auto tile = As<TileType>(result->GetType());
  const auto source = As<TileType>(call->args_[0]->GetType());
  if (!PlainVec(tile) || tile->dtype_ != source->dtype_) return std::nullopt;
  const auto ref = GetTypeMemRef(tile).value_or(nullptr);
  const auto source_ref = GetDefinedMemRef(source);
  if (!ref || ref->base_ != source_ref->base_ || ref->slot_count_ != source_ref->slot_count_ ||
      ref->slot_index_ != source_ref->slot_index_) {
    return std::nullopt;
  }
  const auto sizes = As<MakeTuple>(call->args_[1]);
  const auto offsets = As<MakeTuple>(call->args_[2]);
  const auto requested = call->args_.size() == 4 ? As<MakeTuple>(call->args_[3]) : sizes;
  if (!sizes || !offsets || !requested) return std::nullopt;
  const auto shape = StaticRectangle(sizes->elements_);
  const auto origin = BoundRectangle(offsets->elements_, scalars);
  const auto valid = BoundRectangle(GetValidShape(tile), scalars);
  if (!shape || !origin || !valid || !(*shape)[0] || !(*shape)[1] || StaticRectangle(tile->shape_) != shape ||
      (!requested->elements_.empty() ? BoundRectangle(requested->elements_, scalars) : shape) != valid ||
      !Fits(*shape, *origin, parent.shape) || !Fits(*valid, {0, 0}, *shape) ||
      !Fits(*valid, *origin, parent.valid)) {
    return std::nullopt;
  }

  // Every parent window fits a checked Vec allocation. Its shape bounds
  // both the native displacement and the smaller logical-width displacement.
  const auto bytes = tile->dtype_.GetByte();
  const auto [row, col] = *origin;
  const auto offset = parent.offset + row * parent.pitch + col * bytes;
  if (view.root.get() != parent.native_root || view.slice != call ||
      view.row_bytes != static_cast<int64_t>(parent.pitch)) {
    return std::nullopt;
  }
  // BufferViewAnalysis records only literal offsets. For a dynamic chain
  // the checked parent and the evaluated native indices establish the origin.
  if (view.offsets) {
    const auto [r, c] = *view.offsets;
    const auto root_offset = scalars.Get(GetDefinedMemRef(As<TileType>(view.root->GetType()))->byte_offset_);
    if (!root_offset || offset != *root_offset + r * parent.pitch + c * bytes) return std::nullopt;
  }
  // InitMemRef flattens each step using the intermediate logical width.
  // Accept that annotation only after proving this exact native slice.
  const auto extent = extents.at(ref->base_.get());
  const auto stored = CheckedOffset(ref, extent, scalars);
  const auto parent_stored = CheckedOffset(source_ref, extent, scalars);
  if (!stored || !parent_stored ||
      (*stored != offset && *stored != *parent_stored + (row * parent.shape[1] + col) * bytes)) {
    return std::nullopt;
  }
  return VecWindow{parent.native_root, *shape, *valid, offset, parent.pitch};
}

bool SupportedDmaType(DataType dtype) {
  return SupportedBlockType(dtype) || dtype == DataType::INT64 || dtype == DataType::UINT64;
}

bool OrdinaryStore(const backend::Backend& backend, const OperationSite& site, const CallPtr& call,
                   const TileTypePtr& tile, const Scalars& scalars,
                   const std::unordered_set<const Var*>* runtime_origins, PadValue pad) {
  if (site.effects.pipe != PipeType::MTE3 || call->args_.size() != 3 || !PlainVec(tile, pad) ||
      !SupportedDmaType(tile->dtype_) || GetIntKwarg(call->kwargs_, "st_phase", 0) != 0 ||
      GetIntKwarg(call->kwargs_, "atomic", 0) != 0 || GetOptionalDoubleKwarg(call->kwargs_, "pre_quant") ||
      call->GetKwarg<bool>("pre_relu", false) || !backend.GetOpInfo(call->op_->name_) ||
      backend.CheckOpSupport(call).status != backend::OpSupportStatus::Supported) {
    return false;
  }
  const auto valid = BoundRectangle(GetValidShape(tile), scalars);
  return valid && FitsPartition(call->args_[2], call->args_[1], tile, *valid, scalars, runtime_origins);
}

std::optional<std::vector<ByteRun>> WholeBlockRows(const VecWindow& window, const TileTypePtr& tile,
                                                   uint64_t extent) {
  const auto width = window.valid[1] * tile->dtype_.GetByte();
  // A partial block leaves padding access uncertain.
  if (!window.pitch || window.offset % 32 || window.pitch % 32 || width % 32 ||
      width > window.pitch - window.offset % window.pitch) {
    return std::nullopt;
  }
  return ExactRuns(extent, {{window.offset, window.valid[0], window.pitch, width}});
}

std::optional<std::vector<ByteRun>> DmaRows(const VecWindow& window, const TileTypePtr& tile,
                                            uint64_t extent) {
  // ND DMA encodes the UB gap in 32-byte blocks and uses fewer than
  // 4096 bursts. A refill also requires full validity at the caller.
  if (!SupportedDmaType(tile->dtype_) || window.valid[0] >= 4096) return std::nullopt;
  return WholeBlockRows(window, tile, extent);
}

std::optional<std::vector<ByteRun>> ScalarLane(const CallPtr& call, const TileTypePtr& tile,
                                               const VecWindow& window, uint64_t extent,
                                               const Scalars& scalars) {
  const auto indices = As<MakeTuple>(call->args_[1]);
  const auto row = scalars.Get(indices->elements_[0]);
  const auto col = scalars.Get(indices->elements_[1]);
  const auto rows = GetConstantDimension(tile->shape_[0]);
  const auto cols = GetConstantDimension(tile->shape_[1]);
  if (!row || !col || !rows || !cols || *row < 0 || *col < 0 || *row >= *rows || *col >= *cols) {
    return std::nullopt;
  }
  // TGETVAL/TSETVAL flatten by the tile shape in signed index arithmetic.
  // The dense root proof bounds the whole product, including the last lane.
  if (*rows > std::numeric_limits<int64_t>::max() / *cols) return std::nullopt;
  const auto offset =
      storage_size::StaticLogicalOffsetToByte(static_cast<uint64_t>(*row * *cols + *col), tile->dtype_);
  if (!offset) return std::nullopt;
  return ExactRuns(extent, {{window.offset + *offset, 1, 0, tile->dtype_.GetByte()}});
}

struct BoxedTile {
  CallPtr definition;
  TileTypePtr tile;
  Rectangle shape;
  Rectangle valid;
  uint64_t extent;
  bool local = false;
};

std::optional<BoxedTile> DescribeBoxedTile(const backend::Backend& backend, const VarPtr& value,
                                           const CallPtr& definition, MemorySpace space,
                                           const AllocationExtents& extents) {
  if (!value || !definition || !backend.GetOpInfo(definition->op_->name_) ||
      backend.CheckOpSupport(definition).status != backend::OpSupportStatus::Supported) {
    return std::nullopt;
  }
  const auto tile = As<TileType>(value->GetType());
  if (!tile || tile->memory_space_ != space) return std::nullopt;
  const auto ref = GetTypeMemRef(tile).value_or(nullptr);
  if (!ref || !ref->base_ || ref->is_pinned_ || ref->slot_index_ || ref->slot_count_ != 1 ||
      GetConstantDimension(ref->byte_offset_) != 0) {
    return std::nullopt;
  }
  const auto extent = extents.find(ref->base_.get());
  if (extent == extents.end() || extent->second != ref->size_ || extent->second > backend.GetMemSize(space) ||
      utils::StaticPhysicalAllocationBytes(tile, space, backend) != ref->size_) {
    return std::nullopt;
  }
  using tile_view_semantics::TileLayoutSpec;
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  const auto layout = TileLayoutSpec::From(view);
  if (view.pad != PadValue::null || view.compact != CompactMode::null || !view.stride.empty() ||
      (view.start_offset && GetConstantDimension(view.start_offset) != 0) ||
      (space == MemorySpace::Mat && layout != TileLayoutSpec::NZ()) ||
      (space == MemorySpace::Right && layout != TileLayoutSpec::ZN()) ||
      (space == MemorySpace::Left && layout != TileLayoutSpec::ZZ() && layout != TileLayoutSpec::NZ()) ||
      (space == MemorySpace::Acc && !tile_view_semantics::GetAccumulatorTileGeometry(*tile))) {
    return std::nullopt;
  }
  const auto shape = StaticRectangle(tile->shape_);
  const auto valid = StaticRectangle(view.valid_shape);
  const auto box = tile_view_semantics::GetBoxedTileAlignment(*tile);
  if (!shape || !valid || !box || !(*valid)[0] || !(*valid)[1] || !Fits(*valid, {0, 0}, *shape) ||
      (*shape)[0] % box->rows || (*shape)[1] % box->cols) {
    return std::nullopt;
  }
  return BoxedTile{definition, tile, *shape, *valid, extent->second};
}

// A direct MAD update can carry one Acc descriptor through a counted
// loop. Verify every binding, including SSA copies of the tied result.
// A bypass or an early exit cannot establish that update.
void IndexAccCarries(const backend::Backend& backend, const std::vector<ForStmtPtr>& loops,
                     const std::unordered_map<const Var*, const OperationSite*>& sites,
                     const AllocationExtents& extents, const LocalBases& local_bases,
                     const std::unordered_set<const Var*>& conflicts,
                     std::unordered_map<const Var*, ExprPtr>& definitions) {
  for (const auto& loop : loops) {
    if (loop->kind_ != ForKind::Sequential || transform_utils::EvalConstTripCount(loop).value_or(0) <= 0)
      continue;
    std::unordered_set<const Var*> direct;
    bool straight = true;
    for (const auto& stmt : loop->body_->stmts_->stmts_) {
      if (const auto assign = As<AssignStmt>(stmt))
        direct.insert(assign->var_.get());
      else if (!As<EvalStmt>(stmt))
        straight = false;
    }
    if (!straight) continue;
    for (size_t i = 0; i < loop->iter_args_.size(); ++i) {
      const auto& carry = loop->iter_args_[i];
      const auto init = AsVarLike(carry->initValue_);
      const auto source = sites.find(init.get());
      if (source == sites.end()) continue;
      const auto owner = As<Call>(source->second->operation);
      if (!IsOp(owner, "tile.create") && !IsOp(owner, "tile.matmul") && !IsOp(owner, "tile.matmul_acc")) {
        continue;
      }
      const auto seed = DescribeBoxedTile(backend, init, owner, MemorySpace::Acc, extents);
      if (!seed || seed->shape != seed->valid || !LocalSingleSlot(seed->tile, local_bases)) continue;
      const auto matches = [&](const VarPtr& value) {
        if (!value || conflicts.count(value.get())) return false;
        const auto tile = DescribeBoxedTile(backend, value, owner, MemorySpace::Acc, extents);
        if (!tile || tile->shape != seed->shape || tile->valid != seed->valid ||
            tile->tile->dtype_ != seed->tile->dtype_ ||
            GetDefinedMemRef(tile->tile)->base_ != GetDefinedMemRef(seed->tile)->base_)
          return false;
        const auto a = tile_view_semantics::GetEffectiveTileView(*tile->tile);
        const auto b = tile_view_semantics::GetEffectiveTileView(*seed->tile);
        return a.blayout == b.blayout && a.slayout == b.slayout && a.fractal == b.fractal;
      };
      const auto& result = loop->return_vars_[i];
      if (!matches(carry) || !matches(result)) continue;
      auto yielded = AsVarLike(loop->body_->yield_values_[i]);
      for (unsigned depth = 0; depth < 16 && yielded && direct.count(yielded.get()) && matches(yielded);
           ++depth) {
        const auto writer = sites.find(yielded.get());
        if (writer != sites.end()) {
          const auto update = As<Call>(writer->second->operation);
          if (IsOp(update, "tile.matmul_acc") && TiedToInput(*writer->second) && !update->args_.empty() &&
              update->args_[0] == carry) {
            definitions.emplace(carry.get(), owner);
            definitions.emplace(result.get(), update);
          }
          break;
        }
        const auto copy = definitions.find(yielded.get());
        if (copy == definitions.end()) break;
        yielded = AsVarLike(copy->second);
      }
    }
  }
}

// Each NZ column group contains one 32-byte line for every physical row.
// A logical tail alone cannot establish padding access. All products are
// bounded by the validated physical size and the in-bounds window.
std::optional<std::vector<ByteRun>> NzGroups(const BoxedTile& source, Rectangle origin, Rectangle window) {
  constexpr uint64_t line = tensor_view_semantics::kNzC0SizeByte;
  const auto bytes = source.tile->dtype_.GetByte();
  if (!Fits(window, origin, source.shape) || origin[1] * bytes % line || window[1] * bytes % line) {
    return std::nullopt;
  }
  const auto pitch = source.shape[0] * line;
  const auto offset = origin[1] * bytes / line * pitch + origin[0] * line;
  return ExactRuns(source.extent, {{offset, window[1] * bytes / line, pitch, window[0] * line}});
}

bool BlockedNzPartition(const CallPtr& call, const TensorType& tensor, const Rectangle& shape) {
  using namespace tensor_view_semantics;
  const auto& view = tensor.tensor_view_;
  const auto offsets = As<MakeTuple>(call->args_[1]);
  if (!view || view->layout != TensorLayout::NZ || view->pad != PadValue::null || view->c0 ||
      !IsBlockedNzShape(tensor.shape_, tensor.dtype_) || view->stride.size() != kNzBlockedRank ||
      (!view->valid_shape.empty() && view->valid_shape.size() != kNzBlockedRank) || !offsets ||
      offsets->elements_.size() != kNzBlockedRank) {
    return false;
  }
  // CheckNzFormat and TLoadGm2L1Nz2nz use one burst per column
  // block. The partition comes from valid_shape when present.
  const uint64_t c0 = kNzC0SizeByte / tensor.dtype_.GetByte();
  const auto [rows, cols] = shape;
  if (rows % kNzFractalRow || cols % c0 || rows > 65535 || cols / c0 >= 4096) return false;
  const std::array<uint64_t, kNzBlockedRank> partition{1, cols / c0, rows / kNzFractalRow, kNzFractalRow, c0};
  for (size_t arg = 2; arg < call->args_.size(); ++arg) {
    const auto dims = As<MakeTuple>(call->args_[arg]);
    if (!dims || dims->elements_.size() != kNzBlockedRank) return false;
    for (size_t axis = 0; axis < kNzBlockedRank; ++axis) {
      if (GetConstantDimension(dims->elements_[axis]) != static_cast<int64_t>(partition[axis])) return false;
    }
  }
  // The emitter's dense blocked strides are in elements. Bound their
  // product in bytes before any address arithmetic, including batch stride.
  int64_t stride = 1;
  const int64_t limit = std::numeric_limits<int64_t>::max() / tensor.dtype_.GetByte();
  for (size_t axis = kNzBlockedRank; axis-- > 0;) {
    const auto size = GetConstantDimension(tensor.shape_[axis]);
    const auto offset = GetConstantDimension(offsets->elements_[axis]);
    if (!size || *size <= 0 || *size > std::numeric_limits<int32_t>::max() || !offset || *offset < 0 ||
        *offset > *size - static_cast<int64_t>(partition[axis]) ||
        GetConstantDimension(view->stride[axis]) != stride ||
        (!view->valid_shape.empty() && GetConstantDimension(view->valid_shape[axis]) != size) ||
        *size > limit / stride) {
      return false;
    }
    stride *= *size;
  }
  // TLoadInstrGm2L1 falls back to one burst at a time for wide GM gaps.
  return true;
}

bool IsMatLoad(const BoxedTile& mat, const Scalars& scalars,
               const std::unordered_set<const Var*>* runtime_origins) {
  const auto& call = mat.definition;
  const auto dtype = mat.tile->dtype_;
  if (!IsOp(call, "tile.load") ||
      (dtype != DataType::INT8 && dtype != DataType::FP16 && dtype != DataType::BF16) ||
      mat.valid != mat.shape || (call->args_.size() != 3 && call->args_.size() != 4) ||
      !AsVarLike(call->args_[0]) ||
      call->GetKwarg<MemorySpace>("target_memory", MemorySpace::Mat) != MemorySpace::Mat) {
    return false;
  }
  const auto gm = AsTensorTypeLike(call->args_[0]->GetType());
  if (!gm || gm->dtype_ != dtype) return false;
  if (tensor_view_semantics::GetTensorLayout(*gm) == TensorLayout::NZ) {
    return mat.local && BlockedNzPartition(call, *gm, mat.shape);
  }
  if (mat.shape[0] > 16384 || mat.shape[1] > 65535 ||
      !OrdinaryLoad(call, mat.tile, mat.shape, mat.valid, scalars) ||
      !FitsPartition(call->args_[0], call->args_[1], mat.tile, mat.valid, scalars, runtime_origins)) {
    return false;
  }
  // TLoadGm2L1Nd2nz encodes the GM row stride in 16 bits.
  return GetConstantDimension(gm->shape_[1]) <= 65535;
}

std::optional<std::vector<ByteRun>> MatTransfer(const BoxedTile& mat, const BoxedTile& dst,
                                                const CallPtr& call, Direction direction,
                                                const Scalars& scalars,
                                                const std::unordered_set<const Var*>* runtime_origins) {
  if (!IsMatLoad(mat, scalars, runtime_origins) || mat.tile->dtype_ != dst.tile->dtype_ ||
      dst.valid != dst.shape || call->GetKwarg<bool>("pre_relu", false) ||
      GetOptionalDoubleKwarg(call->kwargs_, "pre_quant") || GetIntKwarg(call->kwargs_, "st_phase", 0) != 0 ||
      call->HasKwarg("dtype")) {
    return std::nullopt;
  }
  const bool right = dst.tile->memory_space_ == MemorySpace::Right;
  // TMOV retains NZ on Left. TEXTRACT chooses ZZ. Both use the
  // non-transpose path because their inner layout matches Mat.
  using tile_view_semantics::TileLayoutSpec;
  const auto left_layout = IsOp(call, "tile.move") ? TileLayoutSpec::NZ() : TileLayoutSpec::ZZ();
  if (!right && tile_view_semantics::GetEffectiveTileLayout(*dst.tile) != left_layout) {
    return std::nullopt;
  }
  Rectangle origin{0, 0};
  if (IsOp(call, "tile.extract") && call->args_.size() == 4) {
    const auto sizes = As<MakeTuple>(call->args_[3]);
    const auto row = scalars.Get(call->args_[1]);
    const auto col = scalars.Get(call->args_[2]);
    if (!sizes || StaticRectangle(sizes->elements_) != dst.shape || !row || !col || *row < 0 || *col < 0) {
      return std::nullopt;
    }
    origin = {static_cast<uint64_t>(*row), static_cast<uint64_t>(*col)};
  } else if (!IsOp(call, "tile.move") || call->args_.size() != 1 || mat.shape != dst.shape) {
    return std::nullopt;
  }
  // Right transposes NZ to ZN. One-byte inputs take the compact transpose
  // path even with CompactMode::null. Its uint16 destination stride is
  // ceil(cols / 16) * 256, and the 32x32 bricks must be complete.
  const bool int8 = mat.tile->dtype_ == DataType::INT8;
  const uint64_t rows = right && int8 ? 32 : 16;
  const uint64_t cols = int8 ? 32 : 16;
  if (!Fits(dst.shape, origin, mat.shape) || mat.shape[0] % rows || origin[0] % rows || origin[1] % cols ||
      dst.shape[0] % rows || dst.shape[1] % cols || (right && int8 && dst.shape[1] > 65535 / 16)) {
    return std::nullopt;
  }
  if (direction == Direction::Read) return NzGroups(mat, origin, dst.shape);
  return ExactRuns(dst.extent, {{0, 1, 0, dst.extent}});
}

std::optional<std::vector<ByteRun>> AccPrefix(const BoxedTile& acc, Rectangle touched) {
  const auto geometry = tile_view_semantics::GetAccumulatorTileGeometry(*acc.tile);
  if (!geometry || !Fits(touched, {0, 0}, acc.valid) ||
      touched[0] != static_cast<uint64_t>(geometry->col_stride) || touched[1] % geometry->box.cols ||
      touched[0] > 4095 || touched[1] > 4095) {
    return std::nullopt;
  }
  // Full physical rows make consecutive box columns contiguous. A partial
  // row box or a promoted single row cannot establish coverage of padding.
  return ExactRuns(acc.extent, {{0, 1, 0, touched[0] * touched[1] * acc.tile->dtype_.GetByte()}});
}

bool IsMadInput(const BoxedTile& tile) {
  const auto& call = tile.definition;
  return (IsOp(call, "tile.extract") && call->args_.size() == 4) ||
         (IsOp(call, "tile.move") && call->args_.size() == 1) ||
         (IsOp(call, "tile.create") && call->args_.size() == 1);
}

std::optional<std::vector<ByteRun>> MadBytes(const BoxedTile& lhs, const BoxedTile& rhs,
                                             const BoxedTile& acc) {
  const auto dtype = lhs.tile->dtype_;
  if (!IsMadInput(lhs) || !IsMadInput(rhs) || dtype != rhs.tile->dtype_ ||
      !((dtype == DataType::INT8 && acc.tile->dtype_ == DataType::INT32) ||
        ((dtype == DataType::FP16 || dtype == DataType::BF16) && acc.tile->dtype_ == DataType::FP32))) {
    return std::nullopt;
  }
  const auto [m, k] = lhs.valid;
  const auto [rhs_k, n] = rhs.valid;
  if (m == 1 || k != rhs_k || k > 4095 || k % (32 / dtype.GetByte()) ||
      acc.shape != Rectangle{lhs.shape[0], rhs.shape[1]} || lhs.shape[1] != rhs.shape[0]) {
    return std::nullopt;
  }
  return AccPrefix(acc, {m, n});
}

}  // namespace

std::optional<std::vector<ByteRun>> ExactRuns(uint64_t extent, std::vector<ByteRun> runs) {
  if (runs.size() > 2) return std::nullopt;
  for (auto& run : runs) {
    // Subtract before multiplying so an overflowing last end cannot pass.
    if (!run.count || !run.width || run.offset > extent || run.width > extent - run.offset ||
        (run.count > 1 && run.pitch > (extent - run.offset - run.width) / (run.count - 1))) {
      return std::nullopt;
    }
    if (run.count > 1 && run.pitch == run.width) {
      run.width *= run.count;
      run.count = 1;
    }
    if (run.count == 1) run.pitch = 0;
  }
  return runs;
}

AllocationExtents IndexAllocationExtents(const AllocationPlan& plan) {
  AllocationExtents extents;
  for (const auto& interval : plan.intervals) {
    const auto storage = StorageOf(interval.variable->GetType());
    if (storage.base) extents.emplace(storage.base.get(), interval.size);
  }
  return extents;
}

FootprintAnalysis::FootprintAnalysis(const backend::Backend& backend, const FunctionPtr& function,
                                     const std::vector<OperationSite>& sites, AllocationExtents extents)
    : backend_(backend), extents_(std::move(extents)) {
  const auto* target = backend.GetExtension<backend::AscendTargetSpec>();
  const auto* context = PassContext::Current();
  const auto planner = GetFunctionMemoryPlanner(function);
  native_a2a3_ = target && target->toolchain.pto_target_arch == "a2a3" &&
                 function->ir_stage_ == FunctionIRStage::Functional && planner != MemoryPlanner::PtoAS &&
                 !(context && context->GetEnableBufferIR());
  dsa_rp_ = native_a2a3_ && planner == MemoryPlanner::DsaRP;
  // A tied result can be rebound by the emitter despite a different MemRef.
  // Propagate the conflict along alias edges, independently of site order.
  std::unordered_map<const Var*, std::vector<const Var*>> dependents;
  std::vector<const Var*> worklist;
  const auto record_alias = [&](const ExprPtr& input, const Var* output) {
    if (!As<ShapedType>(output->GetType())) return;
    const auto source = AsVarLike(input);
    const auto origin = StorageOf(input->GetType());
    const auto result = StorageOf(output->GetType());
    if (source) dependents[source.get()].push_back(output);
    if (!source || !origin.base || origin.base != result.base || origin.space != result.space) {
      worklist.push_back(output);
    }
  };
  // SSA copies and control-flow forwarding have no OperationSite.
  DefinitionIndex index(definitions_, record_alias);
  index.VisitStmt(function->body_);
  std::unordered_map<const Var*, const OperationSite*> bound_sites;
  for (const auto& site : sites) {
    const auto call = As<Call>(site.operation);
    if (!call) continue;
    if (site.result) bound_sites.emplace(site.result.get(), &site);
    for (const auto& slot : site.effects.slots) {
      if (!slot.aliased_argument || !slot.binding) continue;
      record_alias(call->args_[*slot.aliased_argument], slot.binding.get());
    }
  }
  while (!worklist.empty()) {
    const auto* value = worklist.back();
    worklist.pop_back();
    if (!uncertain_roots_.insert(value).second) continue;
    const auto found = dependents.find(value);
    if (found != dependents.end()) {
      worklist.insert(worklist.end(), found->second.begin(), found->second.end());
    }
  }
  if (!native_a2a3_) return;

  // A copy has no site. For calls, match both the assignment and its
  // binding, since the same expression can occur in multiple statements.
  const BufferViewAnalysis views(function->body_);
  if (dsa_rp_) {
    local_bases_ = IndexLocalBases(function, extents_);
    IndexAccCarries(backend_, index.counted_loops, bound_sites, extents_, local_bases_, uncertain_roots_,
                    definitions_);
    runtime_origins_ = std::move(index.loop_indices);
    for (const auto& param : function->params_) {
      const auto type = As<ScalarType>(param->GetType());
      if (type && type->dtype_.IsIndexLike()) runtime_origins_.insert(param.get());
    }
  }
  const VisitFacts empty;
  for (const auto& stmt : index.assignments) {
    const auto& result = stmt->var_;
    const auto* key = result.get();
    if (uncertain_roots_.count(key)) continue;
    const auto call = As<Call>(stmt->value_);
    const OperationSite* site = nullptr;
    if (call) {
      const auto found = bound_sites.find(key);
      if (found == bound_sites.end() || found->second->operation != call) continue;
      site = found->second;
    }
    if (!As<TileType>(result->GetType())) continue;
    const auto native = views.Get(result);
    if (!native.root) continue;
    if (!call || IsOp(call, "tile.reshape")) {
      if (call && call->args_.size() != 2) continue;
      const auto source = AsVarLike(call ? call->args_[0] : stmt->value_);
      const auto parent = windows_.find(source.get());
      if (parent == windows_.end() || !parent->second.fixed || parent->second.native.window) continue;
      const auto window =
          AliasWindow(backend_, source, result, site, extents_, views, local_bases_, {definitions_, empty});
      if (window && window->native_root == (call ? key : parent->second.fixed->native_root)) {
        windows_.emplace(key, WindowDefinition{call, native, key, window, true});
      }
      continue;
    }
    if (dsa_rp_ && (IsSpecialVec(call) || IsOp(call, "tile.fillpad"))) {
      if (const auto window = SpecialVecWindow(*site, call, native)) {
        windows_.emplace(key, WindowDefinition{call, native, key, window, true});
      }
      continue;
    }
    const Var* descriptor = key;
    if (IsOp(call, "tile.slice")) {
      if (call->args_.empty()) continue;
      const auto parent = windows_.find(AsVarLike(call->args_[0]).get());
      if (parent == windows_.end()) continue;
      descriptor = parent->second.descriptor;
    } else if (!IsOp(call, "tile.load") && !IsOp(call, "tile.full") && !IsOp(call, "tile.create")) {
      if (site->effects.pipe != PipeType::V ||
          !SupportsDirectVecDestination(backend_, call, As<TileType>(result->GetType()), views) ||
          !DirectPayloadResult(*site)) {
        continue;
      }
      const auto window =
          DeclaredWindow(backend_, result, extents_, native, local_bases_, {definitions_, empty});
      if (window) {
        windows_.emplace(key, WindowDefinition{call, native, key, window, true,
                                               VectorInstructionRows(call, window->shape)});
      }
      continue;
    }
    auto& definition = windows_.emplace(key, WindowDefinition{call, native, descriptor, {}}).first->second;
    definition.fixed = ResolveWindow(result, empty, 0);
    if (definition.fixed && !native.window &&
        DeclaredWindow(backend_, result, extents_, native, local_bases_, {definitions_, empty})) {
      definition.local_dense = true;
      definition.vector_result =
          IsOp(call, "tile.full") && site->effects.pipe == PipeType::V && DirectPayloadResult(*site) &&
          SupportsLiteralVectorFill(call, As<TileType>(result->GetType()), definition.fixed->shape);
    }
  }

  // Collect mutations after indexing all definitions. A later update
  // inside a loop can affect an earlier use on the next visit.
  // Tied results identify the mutated descriptor only. They never supply
  // a window for a later access, even if they declare full validity.
  std::unordered_map<const Var*, const Var*> mutation_aliases;
  for (const auto& site : sites) {
    const auto call = As<Call>(site.operation);
    if (!IsOp(call, "tile.set_validshape")) continue;
    if (call->args_.empty()) {
      unresolved_vec_mutation_ = true;
      continue;
    }
    const auto input = AsVarLike(call->args_[0]);
    const auto tile = As<TileType>(call->args_[0]->GetType());
    if (!tile || !tile->memory_space_) {
      mutable_spaces_.insert({MemorySpace::Mat, MemorySpace::Left, MemorySpace::Right, MemorySpace::Acc});
    } else if (tile->memory_space_ != MemorySpace::Vec) {
      const auto definition = definitions_.find(input.get());
      const auto owner = definition == definitions_.end() ? nullptr : As<Call>(definition->second);
      if (!owner || !IsOp(owner, "tile.create") || site.path.in_loop) {
        mutable_spaces_.insert(*tile->memory_space_);
      } else {
        ++descriptor_updates_[input.get()];
      }
      continue;
    }
    const auto window = windows_.find(input.get());
    const auto alias = mutation_aliases.find(input.get());
    const auto* descriptor = window != windows_.end()          ? window->second.descriptor
                             : alias != mutation_aliases.end() ? alias->second
                                                               : nullptr;
    if (!descriptor) {
      unresolved_vec_mutation_ = true;
    } else {
      mutable_descriptors_.insert(descriptor);
      if (TiedToInput(site) && !uncertain_roots_.count(site.result.get()) &&
          LocalSingleSlot(tile, local_bases_) &&
          LocalSingleSlot(As<TileType>(site.result->GetType()), local_bases_)) {
        mutation_aliases.emplace(site.result.get(), descriptor);
      }
    }
  }
}

std::optional<VecWindow> FootprintAnalysis::SpecialVecWindow(const OperationSite& site, const CallPtr& call,
                                                             const BufferViewAnalysis::View& native) const {
  const bool pad = IsOp(call, "tile.fillpad");
  const bool broadcast = IsOp(call, "tile.col_expand");
  const bool indexed = IsOp(call, "tile.gather");
  const auto* info = backend_.GetOpInfo(call->op_->name_);
  const auto& slots = site.effects.slots;
  const size_t arity = indexed ? 3 : broadcast ? 2 : 1;
  if (site.effects.pipe != PipeType::V || !info || !info->codegen_func || call->args_.size() != arity ||
      slots.size() != arity + 1 || slots.back().binding != site.result || slots.back().aliased_argument ||
      (!pad && site.effects.may_have_unlisted_effects) ||
      backend_.CheckOpSupport(call).status != backend::OpSupportStatus::Supported) {
    return std::nullopt;
  }
  PadValue padding = PadValue::null;
  if (pad) {
    padding = PadValue::zero;
    if (!call->kwargs_.empty()) {
      const auto& [key, value] = call->kwargs_.front();
      const auto* requested = std::any_cast<PadValue>(&value);
      if (call->kwargs_.size() != 1 || key != "pad_value" || !requested) return std::nullopt;
      padding = *requested;
    }
    if (padding != PadValue::zero && padding != PadValue::min && padding != PadValue::max) {
      return std::nullopt;
    }
  }
  const VisitFacts empty;
  const auto output =
      DeclaredWindow(backend_, site.result, extents_, native, local_bases_, {definitions_, empty}, padding);
  const auto dst = As<TileType>(site.result->GetType());
  const auto type = As<TileType>(call->GetType());
  if (!output || !SupportedBlockType(dst->dtype_) || !PlainVec(type, padding) ||
      type->dtype_ != dst->dtype_ || StaticRectangle(type->shape_) != output->shape ||
      StaticRectangle(GetValidShape(type)) != output->shape || !FullBlockRows(dst, output->shape)) {
    return std::nullopt;
  }

  // Require separate pre-placement allocation roots. Placement can reuse
  // their addresses. A mask may use one aligned row of a certified dense root.
  std::array<const Var*, 4> bases{StorageOf(dst).base.get()};
  for (size_t i = 0; i < arity; ++i) {
    const auto& arg = call->args_[i];
    const auto tile = As<TileType>(arg->GetType());
    const auto input = windows_.find(AsVarLike(arg).get());
    if (slots[i].binding != arg || slots[i].is_result || slots[i].index != i || input == windows_.end() ||
        !input->second.fixed || !LocalSingleSlot(tile, local_bases_)) {
      return std::nullopt;
    }
    const auto& window = *input->second.fixed;
    const auto* base = StorageOf(tile).base.get();
    for (size_t j = 0; j <= i; ++j) {
      if (bases[j] == base) return std::nullopt;
    }
    bases[i + 1] = base;
    if (pad) {
      // TFILLPAD can become in-place after placement. Only certify the
      // full padded destination descriptor for an ordinary downstream store.
      if (!IsOp(input->second.call, "tile.load") || tile->dtype_ != dst->dtype_ ||
          !GatherType(tile->dtype_) || window.shape != output->shape ||
          StaticRectangle(GetValidShape(tile)) != window.valid || !window.valid[0] ||
          window.valid[1] != window.shape[1] || window.pitch != output->pitch || window.offset) {
        return std::nullopt;
      }
      return output;
    }
    if (!FullShape(tile, window.shape) || !FullBlockRows(tile, window.shape)) return std::nullopt;
    if (!input->second.local_dense) {
      const auto root = windows_.find(window.native_root);
      if (!IsOp(call, "tile.gather_mask") || !input->second.native.window || window.shape[0] != 1 ||
          root == windows_.end() || !root->second.local_dense || !root->second.fixed || window.offset % 32) {
        return std::nullopt;
      }
    }
  }

  const auto src = As<TileType>(call->args_[0]->GetType());
  const auto& input = *windows_.at(slots[0].binding.get()).fixed;
  if (IsOp(call, "tile.gather_mask")) {
    return MaskResult(call, src, dst, input, *output) ? output : std::nullopt;
  }
  if (!call->kwargs_.empty() || src->dtype_ != dst->dtype_) return std::nullopt;
  const auto payload = As<TileType>(call->args_[1]->GetType());
  const auto& row = *windows_.at(slots[1].binding.get()).fixed;
  if (broadcast) {
    if (input.shape != output->shape || payload->dtype_ != dst->dtype_ ||
        row.shape != Rectangle{1, output->shape[1]}) {
      return std::nullopt;
    }
  } else {
    const auto tmp = As<TileType>(call->args_[2]->GetType());
    const auto& scratch = windows_.at(slots[2].binding.get());
    if (!GatherType(src->dtype_) || payload->dtype_ != DataType::INT32 || tmp->dtype_ != DataType::INT32 ||
        row.shape != output->shape || scratch.fixed->shape != output->shape ||
        !IsOp(scratch.call, "tile.create")) {
      return std::nullopt;
    }
  }
  return output;
}

bool FootprintAnalysis::LiveDescriptor(const WindowDefinition& handle) const {
  return !unresolved_vec_mutation_ && !mutable_descriptors_.count(handle.descriptor);
}

std::optional<std::vector<ByteRun>> FootprintAnalysis::SpecialVecAccess(const OperationSite& site,
                                                                        const CallPtr& call,
                                                                        const SlotEffects& slot,
                                                                        Direction direction) const {
  const auto result = windows_.find(site.result.get());
  if (result == windows_.end() || result->second.call != call || !LiveDescriptor(result->second)) {
    return std::nullopt;
  }
  for (const auto& arg : call->args_) {
    if (!LiveDescriptor(windows_.at(AsVarLike(arg).get()))) return std::nullopt;
  }
  const bool indexed = IsOp(call, "tile.gather");
  const bool write = direction == Direction::Write;
  if (slot.is_result) {
    if (!write || slot.index != 0 || slot.binding != site.result) return std::nullopt;
  } else if (slot.index >= call->args_.size() || slot.binding != call->args_[slot.index] ||
             (write ? !indexed || slot.index != 2 : slot.index != 1)) {
    return std::nullopt;
  }
  const auto tile = As<TileType>(slot.binding->GetType());
  const auto extent = extents_.at(StorageOf(tile).base.get());
  return ExactRuns(extent, {{0, 1, 0, extent}});
}

std::optional<VecWindow> FootprintAnalysis::ResolveWindow(const VarPtr& value, const VisitFacts& visit,
                                                          unsigned depth) const {
  const auto found = windows_.find(value.get());
  if (found == windows_.end()) return std::nullopt;
  const auto& definition = found->second;
  if (definition.fixed) return definition.fixed;
  // Only unresolved links require per-visit work. Static chains are
  // memoized during construction, and dynamic ancestry is bounded.
  if (depth >= 16) return std::nullopt;
  const Scalars scalars{definitions_, visit};
  const auto& call = definition.call;
  if (!call) return std::nullopt;
  if (!IsOp(call, "tile.slice")) {
    return RootWindow(backend_, call, value, extents_, definition.native, scalars);
  }
  const auto parent = ResolveWindow(AsVarLike(call->args_[0]), visit, depth + 1);
  if (!parent) return std::nullopt;
  return SliceWindow(call, value, *parent, extents_, definition.native, scalars);
}

std::optional<std::vector<ByteRun>> FootprintAnalysis::RowReduction(const OperationSite& site,
                                                                    const CallPtr& call,
                                                                    const SlotEffects& slot,
                                                                    Direction direction,
                                                                    const VisitFacts& visit) const {
  if (call->args_.size() != 2 || !site.result || unresolved_vec_mutation_ ||
      mutable_descriptors_.count(site.result.get()) || uncertain_roots_.count(site.result.get())) {
    return std::nullopt;
  }
  const auto source = AsVarLike(call->args_[0]);
  const auto scratch = AsVarLike(call->args_[1]);
  const auto src = ResolveWindow(source, visit, 0);
  const auto tmp = ResolveWindow(scratch, visit, 0);
  if (!src || !tmp || !IsOp(windows_.at(scratch.get()).call, "tile.create") ||
      mutable_descriptors_.count(source.get()) || mutable_descriptors_.count(scratch.get())) {
    return std::nullopt;
  }
  const auto& producer = windows_.at(source.get());
  if (!IsOp(producer.call, "tile.load") &&
      !(dsa_rp_ && IsOp(producer.call, "tile.full") && producer.vector_result)) {
    return std::nullopt;
  }
  // The target instruction has three separate handles. In particular,
  // consuming the scratch just written cannot depend on incoming scratch.
  const auto input = StorageOf(source->GetType()).base;
  const auto workspace = StorageOf(scratch->GetType()).base;
  const auto result = StorageOf(site.result->GetType()).base;
  const auto output = As<TileType>(site.result->GetType());
  const Scalars scalars{definitions_, visit};
  if (!output || !result || result == input || result == workspace || input == workspace ||
      !extents_.count(result.get()) ||
      BoundRectangle(GetValidShape(output), scalars) != Rectangle{src->valid[0], 1}) {
    return std::nullopt;
  }
  const auto geometry = backend::GetRowReductionScratchGeometry(backend_, call, site.effects.pipe,
                                                                src->valid[0], src->valid[1]);
  if (!geometry || geometry->rows > tmp->shape[0] ||
      (geometry->rows && geometry->pitch_bytes != tmp->pitch)) {
    return std::nullopt;
  }
  // Preserve the original narrow load/create scratch proof outside DSA-RP.
  // New proofs require three distinct, addressed local declarations.
  if (!dsa_rp_) {
    if (slot.role != Role::Workspace || !IsOp(call, "tile.row_sum") ||
        src->valid[1] * output->dtype_.GetByte() >= 512) {
      return std::nullopt;
    }
  } else {
    const auto source_tile = As<TileType>(source->GetType());
    const auto scratch_tile = As<TileType>(scratch->GetType());
    const auto type = As<TileType>(call->GetType());
    const auto definition = definitions_.find(site.result.get());
    const auto matches_column = [&](const TileTypePtr& tile) {
      if (!tile || tile->memory_space_ != MemorySpace::Vec || tile->dtype_ != source_tile->dtype_ ||
          StaticRectangle(tile->shape_) != Rectangle{src->shape[0], 1} ||
          BoundRectangle(GetValidShape(tile), scalars) != Rectangle{src->valid[0], 1}) {
        return false;
      }
      const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
      return view.slayout == TileLayout::none_box && view.pad == PadValue::null &&
             view.compact == CompactMode::null && !view.start_offset && view.stride.empty();
    };
    if (!LocalSingleSlot(source_tile, local_bases_) || !LocalSingleSlot(scratch_tile, local_bases_) ||
        !LocalSingleSlot(output, local_bases_) || src->offset || tmp->offset ||
        definition == definitions_.end() || definition->second != call || !matches_column(type) ||
        !matches_column(output)) {
      return std::nullopt;
    }
    // TRowReduceInstr passes TileDataOut::Cols as the destination stride.
    // An unpadded single column receives one adjacent element per live row.
    const auto ref = GetDefinedMemRef(output);
    const auto extent = extents_.at(result.get());
    if (GetConstantDimension(ref->byte_offset_) != 0 || ref->size_ != extent ||
        utils::StaticPhysicalAllocationBytes(output, MemorySpace::Vec) != extent ||
        extent > backend_.GetMemSize(MemorySpace::Vec)) {
      return std::nullopt;
    }
    if (slot.role == Role::Payload) {
      if (slot.is_result && slot.index == 0 && slot.binding == site.result && direction == Direction::Write) {
        using tile_view_semantics::GetEffectiveTileLayout;
        if (!GetEffectiveTileLayout(*type).IsDN() || !GetEffectiveTileLayout(*output).IsDN() || extent % 32 ||
            src->valid[0] * output->dtype_.GetByte() % 32) {
          return std::nullopt;
        }
        return ExactRuns(extent, {{0, 1, 0, src->valid[0] * output->dtype_.GetByte()}});
      }
      if (!slot.is_result && slot.index == 0 && slot.binding == source && direction == Direction::Read) {
        return WholeBlockRows(*src, source_tile, extents_.at(input.get()));
      }
      return std::nullopt;
    }
  }
  if (slot.binding != scratch || slot.index != 1 || slot.is_result) return std::nullopt;
  if (!geometry->rows || direction == Direction::Read) return std::vector<ByteRun>{};
  return ExactRuns(extents_.at(workspace.get()),
                   {{tmp->offset, geometry->rows, geometry->pitch_bytes, geometry->width_bytes}});
}

std::optional<std::vector<ByteRun>> FootprintAnalysis::BoxedAccess(const OperationSite& site,
                                                                   const SlotEffects& slot,
                                                                   Direction direction,
                                                                   const VisitFacts& visit) const {
  const auto call = As<Call>(site.operation);
  const Scalars scalars{definitions_, visit};
  const auto* origins = dsa_rp_ ? &runtime_origins_ : nullptr;
  const auto descriptor = [&](const VarPtr& value, MemorySpace space) -> std::optional<BoxedTile> {
    if (!value || mutable_spaces_.count(space) || uncertain_roots_.count(value.get()) ||
        descriptor_updates_.count(value.get())) {
      return std::nullopt;
    }
    const auto found = definitions_.find(value.get());
    if (found == definitions_.end()) return std::nullopt;
    const auto definition = As<Call>(found->second);
    auto tile = DescribeBoxedTile(backend_, value, definition, space, extents_);
    if (tile && dsa_rp_) {
      if (!LocalSingleSlot(tile->tile, local_bases_)) return std::nullopt;
      tile->local = true;
    }
    if (!tile || !IsOp(definition, "tile.set_validshape")) return tile;
    // A single, straight-line relabel of a direct tile.create supplies the
    // current handle. The original handle remains invalidated throughout.
    if (definition->args_.size() != 3 || (space != MemorySpace::Left && space != MemorySpace::Right)) {
      return std::nullopt;
    }
    const auto parent = AsVarLike(definition->args_[0]);
    const auto updates = descriptor_updates_.find(parent.get());
    if (updates == descriptor_updates_.end() || updates->second != 1) return std::nullopt;
    const auto owner =
        DescribeBoxedTile(backend_, parent, As<Call>(definitions_.at(parent.get())), space, extents_);
    if (!owner || !IsOp(owner->definition, "tile.create") || owner->shape != tile->shape ||
        owner->tile->dtype_ != tile->tile->dtype_ ||
        GetDefinedMemRef(owner->tile)->base_ != GetDefinedMemRef(tile->tile)->base_ ||
        GetConstantDimension(definition->args_[1]) != static_cast<int64_t>(tile->valid[0]) ||
        GetConstantDimension(definition->args_[2]) != static_cast<int64_t>(tile->valid[1])) {
      return std::nullopt;
    }
    tile->definition = owner->definition;
    return tile;
  };

  if (slot.index == 0 && slot.is_result && direction == Direction::Write &&
      site.effects.pipe == PipeType::MTE2 && IsOp(call, "tile.load")) {
    const auto mat = descriptor(slot.binding, MemorySpace::Mat);
    if (!mat || mat->definition != call || !IsMatLoad(*mat, scalars, origins)) return std::nullopt;
    return NzGroups(*mat, {0, 0}, mat->shape);
  }
  if (slot.index == 0 && site.effects.pipe == PipeType::MTE1 &&
      (IsOp(call, "tile.extract") || IsOp(call, "tile.move")) &&
      slot.is_result == (direction == Direction::Write) && !call->args_.empty() && site.result) {
    const auto mat = descriptor(AsVarLike(call->args_[0]), MemorySpace::Mat);
    const auto space = StorageOf(site.result->GetType()).space;
    if (!mat || (space != MemorySpace::Left && space != MemorySpace::Right)) return std::nullopt;
    const auto dst = descriptor(site.result, *space);
    if (!dst || dst->definition != call ||
        GetDefinedMemRef(dst->tile)->base_ == GetDefinedMemRef(mat->tile)->base_) {
      return std::nullopt;
    }
    return MatTransfer(*mat, *dst, call, direction, scalars, origins);
  }
  if (slot.index == 0 && site.effects.pipe == PipeType::FIX && !slot.is_result &&
      direction == Direction::Read && IsOp(call, "tile.store") && call->args_.size() == 3) {
    const auto acc = descriptor(slot.binding, MemorySpace::Acc);
    if (!acc || (acc->tile->dtype_ != DataType::FP32 && acc->tile->dtype_ != DataType::INT32) ||
        (!IsOp(acc->definition, "tile.matmul") && !IsOp(acc->definition, "tile.matmul_acc")) ||
        acc->valid != acc->shape || GetIntKwarg(call->kwargs_, "atomic", 0) != 0 ||
        GetIntKwarg(call->kwargs_, "st_phase", 0) != 0 || call->GetKwarg<bool>("pre_relu", false) ||
        GetOptionalDoubleKwarg(call->kwargs_, "pre_quant") ||
        !FitsPartition(call->args_[2], call->args_[1], acc->tile, acc->valid, scalars) ||
        backend_.CheckOpSupport(call).status != backend::OpSupportStatus::Supported) {
      return std::nullopt;
    }
    // TStoreAccNz2nd masks N to 12 bits. AccPrefix checks this limit
    // and requires full pitch and complete box columns.
    return AccPrefix(*acc, acc->valid);
  }

  const bool update = IsOp(call, "tile.matmul_acc");
  const size_t left = update ? 1 : 0;
  const bool operand = dsa_rp_ && !slot.is_result && direction == Direction::Read &&
                       (slot.index == left || slot.index == left + 1);
  const bool accumulator =
      slot.index == 0 && (update ? !slot.is_result : slot.is_result && direction == Direction::Write);
  if (site.effects.pipe != PipeType::M || (!operand && !accumulator) ||
      !(update ? (call->args_.size() == 3 || call->args_.size() == 4)
               : (IsOp(call, "tile.matmul") && call->args_.size() == 2))) {
    return std::nullopt;
  }
  const auto acc = descriptor(site.result, MemorySpace::Acc);
  const auto lhs = descriptor(AsVarLike(call->args_[left]), MemorySpace::Left);
  const auto rhs = descriptor(AsVarLike(call->args_[left + 1]), MemorySpace::Right);
  if (!acc || acc->definition != call || !lhs || !rhs) return std::nullopt;
  if (update) {
    const auto prior = descriptor(AsVarLike(call->args_[0]), MemorySpace::Acc);
    if (!prior || prior->shape != acc->shape || prior->valid != acc->valid ||
        prior->tile->dtype_ != acc->tile->dtype_ ||
        GetDefinedMemRef(prior->tile)->base_ != GetDefinedMemRef(acc->tile)->base_ ||
        (!IsOp(prior->definition, "tile.matmul") && !IsOp(prior->definition, "tile.matmul_acc") &&
         !IsOp(prior->definition, "tile.create"))) {
      return std::nullopt;
    }
  }
  const auto bytes = MadBytes(*lhs, *rhs, *acc);
  if (!operand || !bytes) return bytes;
  // TMATMUL and TMATMUL_ACC both derive M,K from Left and N from
  // Right. Initialization only changes the Acc read. A full input
  // proof needs complete boxes on both sides, with no promoted row.
  if (lhs->valid != lhs->shape || rhs->valid != rhs->shape || acc->valid != acc->shape ||
      slot.binding != AsVarLike(call->args_[slot.index]) || slot.role != Role::Payload ||
      site.effects.may_have_unlisted_effects || (update && !TiedToInput(site))) {
    return std::nullopt;
  }
  const auto& input = slot.index == left ? *lhs : *rhs;
  return ExactRuns(input.extent, {{0, 1, 0, input.extent}});
}

bool FootprintAnalysis::LocalDeclaration(const TileTypePtr& tile) const {
  return dsa_rp_ && tile && LocalSingleSlot(tile, local_bases_);
}

std::optional<uint64_t> FootprintAnalysis::LocalExtent(const TileTypePtr& tile) const {
  if (!LocalDeclaration(tile)) return std::nullopt;
  const auto found = extents_.find(GetDefinedMemRef(tile)->base_.get());
  if (found == extents_.end()) return std::nullopt;
  return found->second;
}

bool FootprintAnalysis::WholeLocal(const TileTypePtr& tile, const PhysicalAccess& access) const {
  if (!access.storage.base || !access.bytes || access.bytes->size() != 1) return false;
  const auto& run = access.bytes->front();
  return run.offset == 0 && run.count == 1 && LocalExtent(tile) == run.width;
}

StorageRef FootprintAnalysis::Storage(const OperationSite& site, const SlotEffects& slot) const {
  auto storage = StorageOf(SlotType(site, slot));
  if (uncertain_roots_.count(slot.binding.get())) storage.base.reset();
  return storage;
}

PhysicalAccess FootprintAnalysis::Describe(const OperationSite& site, const SlotEffects& slot,
                                           Direction direction, const VisitFacts& visit) const {
  PhysicalAccess access{Storage(site, slot), std::nullopt};
  const auto& effect = direction == Direction::Read ? slot.read : slot.write;
  const Scalars scalars{definitions_, visit};
  if (effect.kind == Effect::Unknown && native_a2a3_ && slot.role == Role::Workspace && !slot.is_result &&
      slot.index == 1 && slot.binding) {
    const auto call = As<Call>(site.operation);
    if (IsOp(call, "tile.row_sum") || IsOp(call, "tile.row_max") || IsOp(call, "tile.row_min")) {
      access.bytes = RowReduction(site, call, slot, direction, visit);
    }
    return access;
  }
  if (effect.kind == Effect::If) {
    const auto predicate = scalars.Get(effect.condition);
    if (!predicate) return access;
    if ((*predicate != 0) != effect.sense) {
      access.bytes.emplace();
      return access;
    }
  } else if (effect.kind == Effect::Never) {
    access.bytes.emplace();
    return access;
  } else if (effect.kind != Effect::Always) {
    return access;
  }
  if (!native_a2a3_ || !slot.binding) return access;
  const auto call = As<Call>(site.operation);
  if (!call) return access;
  if (dsa_rp_ && IsSpecialVec(call)) {
    access.bytes = SpecialVecAccess(site, call, slot, direction);
    return access;
  }
  if (dsa_rp_ && slot.role == Role::Payload &&
      (IsOp(call, "tile.row_sum") || IsOp(call, "tile.row_max") || IsOp(call, "tile.row_min"))) {
    access.bytes = RowReduction(site, call, slot, direction, visit);
    return access;
  }
  if (access.storage.space == MemorySpace::Mat || access.storage.space == MemorySpace::Acc ||
      access.storage.space == MemorySpace::Right || access.storage.space == MemorySpace::Left) {
    access.bytes = BoxedAccess(site, slot, direction, visit);
    return access;
  }
  const bool store = !slot.is_result && slot.index == 0 && direction == Direction::Read;
  const bool gm_write = !slot.is_result && slot.index == 2 && direction == Direction::Write;
  const auto found = windows_.find(slot.binding.get());
  const bool dense = found != windows_.end() && found->second.local_dense;
  const auto* origins = dense ? &runtime_origins_ : nullptr;
  if ((store || gm_write) && IsOp(call, "tile.store")) {
    const auto source = As<TileType>(call->args_[0]->GetType());
    const auto pad = dense && IsOp(found->second.call, "tile.fillpad")
                         ? tile_view_semantics::GetEffectiveTileView(*source).pad
                         : PadValue::null;
    if (!OrdinaryStore(backend_, site, call, source, scalars, origins, pad)) return access;
    // The emitter elides a statically empty ordinary store before reading
    // the live descriptor. This proof needs no allocation or view origin.
    if (tile_view_semantics::HasZeroValidExtent(GetValidShape(source))) {
      access.bytes.emplace();
      return access;
    }
  }
  if (found == windows_.end()) return access;
  const auto tile = As<TileType>(slot.binding->GetType());
  const auto window = ResolveWindow(slot.binding, visit, 0);
  const auto extent = extents_.find(access.storage.base.get());
  if (!window || extent == extents_.end()) return access;
  const auto& geometry = *window;
  const auto& definition = found->second;
  const bool live = LiveDescriptor(definition);
  // All supported vector paths take the execution rectangle from dst.
  // Even an unchanged source therefore needs live destination validity.
  // A repeated operand retains both slots and each needs its own storage.
  if (dense && live && slot.role == Role::Payload && site.effects.pipe == PipeType::V) {
    const auto result = windows_.find(site.result.get());
    if (result != windows_.end() && result->second.vector_result && result->second.call == call &&
        LiveDescriptor(result->second) &&
        ((slot.is_result && direction == Direction::Write) ||
         (!slot.is_result && direction == Direction::Read))) {
      // TADDS and TSUBS only execute when the live source and destination
      // shapes agree. The destination declaration still proves a later store.
      if (slot.is_result && (IsOp(call, "tile.adds") || IsOp(call, "tile.subs"))) {
        const auto source = windows_.find(AsVarLike(call->args_[0]).get());
        if (source == windows_.end() || !source->second.local_dense || !LiveDescriptor(source->second)) {
          return access;
        }
      }
      access.bytes = ExactRuns(extent->second, {{0, 1, 0, extent->second}});
      return access;
    }
  }
  if (slot.index != 0) return access;
  const bool load = IsOp(definition.call, "tile.load");
  const bool refill = load && slot.is_result && direction == Direction::Write &&
                      geometry.valid == geometry.shape && site.effects.pipe == PipeType::MTE2 &&
                      call == definition.call &&
                      FitsPartition(call->args_[0], call->args_[1], tile, geometry.valid, scalars, origins);
  if ((store && IsOp(call, "tile.store")) || refill) {
    if (live) {
      access.bytes = DmaRows(geometry, tile, extent->second);
    }
  } else if ((load || IsOp(definition.call, "tile.full")) && !slot.is_result &&
             geometry.valid == geometry.shape &&
             IsOp(call, direction == Direction::Read ? "tile.read" : "tile.write") &&
             backend::SupportsTileScalarAccess(backend_, call)) {
    // Scalar instructions flatten the physical root shape, independent
    // of live validity. Their subview lowering needs separate proof.
    access.bytes = ScalarLane(call, tile, geometry, extent->second, scalars);
  }
  return access;
}

}  // namespace pypto::ir::dsa_adapter
