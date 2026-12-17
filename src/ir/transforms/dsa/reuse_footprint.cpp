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

#include "src/ir/transforms/dsa/reuse_footprint.h"

#include <algorithm>
#include <any>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/ascend/ascend_tile_access.h"
#include "pypto/backend/common/backend.h"
#include "pypto/core/dtype.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "pypto/ir/transforms/utils/buffer_view_analysis.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/physical_access.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/ir/transforms/dsa/reuse_access_contracts.h"
#include "src/ir/transforms/dsa/reuse_access_facts.h"
#include "src/ir/transforms/dsa/reuse_execution_order.h"

namespace pypto::ir::dsa_adapter::reuse_access {

using backend::IsOrdinaryNdTensor;
using backend::IsOrdinaryStoreControl;
using backend::MatchesFlattenedNdShape;
using backend::TileRowSupport;

std::optional<int64_t> ConstantValue(const ExprPtr& value) {
  const auto constant = As<ConstInt>(value);
  return constant ? std::optional<int64_t>(constant->value_) : std::nullopt;
}

namespace {
bool SameWindow(const std::vector<ExprPtr>& extents, const ExprPtr& tuple) {
  const auto dims = As<MakeTuple>(tuple);
  return dims && AreExprVectorsEqual(extents, dims->elements_);
}

bool SameGmOrigin(const ExprPtr& destination, const ExprPtr& source, const VarPtr& version) {
  if (destination == source) return true;
  const auto dst = AsTensorTypeLike(destination->GetType());
  const auto src = AsTensorTypeLike(source->GetType());
  if (!dst || !src) return false;
  // The store result is specified to alias its destination. For other
  // spellings require the same physical base and byte offset.
  if (!dst->memref_ && !src->memref_) return source == version;
  if (!dst->memref_ || !src->memref_) return false;
  const auto& a = *dst->memref_;
  const auto& b = *src->memref_;
  return a->base_ == b->base_ && a->slot_count_ == 1 && b->slot_count_ == 1 && !a->slot_index_ &&
         !b->slot_index_ && AreExprsEqual(a->byte_offset_, b->byte_offset_);
}

bool IsStoreReload(const CallPtr& store, const CallPtr& load) {
  return IsOp(store, "tile.store") && IsOp(load, "tile.load") && store->args_.size() >= 3 &&
         store->args_.size() <= 4 && load->args_.size() >= 3 && load->args_.size() <= 4;
}

// Match the logical geometry of the native ND transfer. It may still
// describe an empty or symbolic window.
bool HasMatchingGmWindow(const CallPtr& store, const CallPtr& load, const VarPtr& load_result) {
  const auto stored = As<TileType>(store->args_[0]->GetType());
  const auto destination = AsTensorTypeLike(store->args_[2]->GetType());
  const auto source = AsTensorTypeLike(load->args_[0]->GetType());
  const auto reloaded = load_result ? As<TileType>(load_result->GetType()) : nullptr;
  const auto offsets = As<MakeTuple>(store->args_[1]);
  if (!stored || !reloaded || !IsOrdinaryNdTensor(destination) || !IsOrdinaryNdTensor(source) || !offsets ||
      stored->dtype_ != destination->dtype_ || reloaded->dtype_ != destination->dtype_ ||
      source->dtype_ != destination->dtype_ || !AreExprVectorsEqual(source->shape_, destination->shape_) ||
      !SameWindow(offsets->elements_, load->args_[1]) ||
      offsets->elements_.size() != destination->shape_.size()) {
    return false;
  }

  const auto stored_shape = GetValidShape(stored);
  const auto& load_window = load->args_.back();
  if (store->args_.size() == 4 && destination->shape_.size() > 2) {
    const auto partition = As<MakeTuple>(store->args_[3]);
    return partition && MatchesFlattenedNdShape(partition->elements_, stored_shape) &&
           MatchesFlattenedNdShape(partition->elements_, GetValidShape(reloaded)) &&
           SameWindow(partition->elements_, load_window);
  }
  return stored_shape.size() == destination->shape_.size() &&
         (store->args_.size() == 3 || SameWindow(stored_shape, store->args_[3])) &&
         SameWindow(stored_shape, load_window) && AreExprVectorsEqual(stored_shape, GetValidShape(reloaded));
}

// Validate the extent actually emitted for each GM axis, including its
// bounds in the parent descriptor and in the load's requested window.
bool IsNonemptyInBounds(const std::vector<ExprPtr>& extents, const std::vector<ExprPtr>& offsets,
                        const std::vector<ExprPtr>& shape, const std::vector<ExprPtr>& load_shape) {
  if (extents.size() != shape.size() || offsets.size() != shape.size() || load_shape.size() != shape.size() ||
      extents.empty()) {
    return false;
  }
  for (size_t i = 0; i < extents.size(); ++i) {
    const auto extent = transform_utils::EvalConstInt(extents[i]);
    const auto offset = transform_utils::EvalConstInt(offsets[i]);
    const auto parent = transform_utils::EvalConstInt(shape[i]);
    const auto load_extent = transform_utils::EvalConstInt(load_shape[i]);
    if (!extent || *extent <= 0 || !offset || *offset < 0 || !parent || *offset > *parent ||
        *extent > *parent - *offset || !load_extent || *extent > *load_extent) {
      return false;
    }
  }
  return true;
}

}  // namespace

ReloadDependency ClassifyStoreReload(const CallPtr& store, const VarPtr& version, const CallPtr& load,
                                     const VarPtr& load_result) {
  if (!version || !IsStoreReload(store, load)) return ReloadDependency::Unknown;
  if (AsVarLike(load->args_[0]) != version) return ReloadDependency::UnknownAlias;
  return SameGmOrigin(store->args_[2], load->args_[0], version) &&
                 HasMatchingGmWindow(store, load, load_result)
             ? ReloadDependency::SameWindow
             : ReloadDependency::VersionOnly;
}

CompletionProof ProveStoreReloadCompletion(const CallPtr& store, const VarPtr& version, const CallPtr& load,
                                           const VarPtr& load_result) {
  if (!IsStoreReload(store, load) || !IsOrdinaryStoreControl(store) ||
      GetIntKwarg(store->kwargs_, "atomic", 0) != 0 || GetIntKwarg(store->kwargs_, "cache", 0) != 0 ||
      GetIntKwarg(load->kwargs_, "cache", 0) != 0 ||
      !SameGmOrigin(store->args_[2], load->args_[0], version) ||
      !HasMatchingGmWindow(store, load, load_result)) {
    return CompletionProof::Unknown;
  }
  const auto destination = AsTensorTypeLike(store->args_[2]->GetType());
  const auto extents = As<MakeTuple>(load->args_.back());
  const auto offsets = As<MakeTuple>(load->args_[1]);
  const auto shape = As<MakeTuple>(load->args_[2]);
  const auto dtype = destination->dtype_;
  return dtype.GetBit() >= 8 && dtype.GetBit() % 8 == 0 && !dtype.IsPackedFp4() && extents && offsets &&
                 shape &&
                 IsNonemptyInBounds(extents->elements_, offsets->elements_, destination->shape_,
                                    shape->elements_)
             ? CompletionProof::NonemptyGmRaw
             : CompletionProof::Unknown;
}

const Var* GmStorageKey(const ExprPtr& value) {
  const auto var = AsVarLike(value);
  const auto tensor = var ? AsTensorTypeLike(var->GetType()) : nullptr;
  if (!tensor) return nullptr;
  return tensor->memref_ ? (*tensor->memref_)->base_.get() : var.get();
}

MemRefPtr SingleVecStorage(const ExprPtr& value) {
  const auto tile = value ? As<TileType>(value->GetType()) : nullptr;
  if (!tile || tile->memory_space_ != MemorySpace::Vec || !tile->memref_) return {};
  auto ref = GetDefinedMemRef(tile);
  if (ref->slot_count_ != 1 || ref->slot_index_ || ref->is_pinned_) return {};
  return ref;
}

bool HasPlainVecLayout(const TileTypePtr& tile, bool allow_pad) {
  if (!tile || tile->memory_space_ != MemorySpace::Vec) return false;
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  return view.blayout == TileLayout::row_major && view.slayout == TileLayout::none_box &&
         (allow_pad || view.pad == PadValue::null) && view.compact == CompactMode::null &&
         view.stride.empty();
}

namespace {
constexpr int64_t kVecBlockBytes = 32;

// Convert a row/column in a proven view to an allocation-relative address.
// The callers establish geometry and ownership independently; this helper only
// checks the arithmetic and does not imply that any resulting bytes are touched.
std::optional<uint64_t> RootRelativeOffset(uint64_t origin, uint64_t row, uint64_t pitch, uint64_t col,
                                           uint64_t element_bytes) {
  constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
  if ((row && pitch > kMax / row) || (col && element_bytes > kMax / col)) return std::nullopt;
  const uint64_t row_offset = row * pitch;
  const uint64_t col_offset = col * element_bytes;
  if (row_offset > kMax - origin || col_offset > kMax - origin - row_offset) return std::nullopt;
  return origin + row_offset + col_offset;
}

}  // namespace

std::vector<std::optional<int64_t>> ShapeEvidence(const std::vector<ExprPtr>& shape) {
  std::vector<std::optional<int64_t>> result;
  result.reserve(shape.size());
  for (const auto& dim : shape) result.push_back(ConstantValue(dim));
  return result;
}

std::optional<StaticRectangle> GetStaticRectangle(const std::vector<ExprPtr>& shape) {
  if (shape.size() != 2) return std::nullopt;
  const auto rows = ConstantValue(shape[0]);
  const auto cols = ConstantValue(shape[1]);
  if (!rows || !cols) return std::nullopt;
  return StaticRectangle{*rows, *cols};
}

namespace {
bool FitsRectangle(StaticRectangle shape, StaticRectangle offset, StaticRectangle parent) {
  for (size_t axis = 0; axis < shape.size(); ++axis) {
    if (shape[axis] <= 0 || offset[axis] < 0 || offset[axis] > parent[axis] ||
        shape[axis] > parent[axis] - offset[axis]) {
      return false;
    }
  }
  return true;
}

// A full-height prefix of complete NZ box columns is contiguous. Callers
// supply the extents of the instruction that touches the bytes, independently
// of the reservation size. Partial boxes need a different padding contract.
std::optional<ReuseByteRows> BoxedAccumulatorPrefix(const TileType& tile, StaticRectangle touched,
                                                    uint64_t capacity) {
  const auto geometry = tile_view_semantics::GetAccumulatorTileGeometry(tile);
  const auto [rows, cols] = touched;
  const auto shape = GetStaticRectangle(tile.shape_);
  if (!geometry || !shape || !FitsRectangle(touched, {0, 0}, *shape) || rows != geometry->col_stride ||
      cols % geometry->box.cols != 0 || rows > 4095 || cols > 4095) {
    return std::nullopt;
  }
  const auto bytes = static_cast<uint64_t>(rows * cols) * tile.dtype_.GetByte();
  if (bytes > capacity) return std::nullopt;
  return ReuseByteRows{0, 1, 0, bytes};
}

bool IsOrdinaryVecFootprintLayout(const TileTypePtr& tile) {
  if (!HasPlainVecLayout(tile) || !tile->memref_ || tile->shape_.size() != 2) return false;
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  return !view.start_offset || ConstantValue(view.start_offset) == 0;
}

bool IsByteAddressableUnpacked(DataType dtype) {
  return dtype.GetBit() >= 8 && dtype.GetBit() % 8 == 0 && !dtype.IsPackedFp4();
}

enum class DenseScalarIssue { RequiresValidRectangle, SkipsInvalidRectangle };

std::optional<DenseScalarIssue> DenseScalarElementwise(const CallPtr& call) {
  if ((!IsOp(call, "tile.adds") && !IsOp(call, "tile.muls")) || call->args_.size() != 2 ||
      !call->kwargs_.empty()) {
    return std::nullopt;
  }
  const auto input = As<TileType>(call->args_[0]->GetType());
  const auto scalar = As<ScalarType>(call->args_[1]->GetType());
  const auto output = As<TileType>(call->GetType());
  // The Tile emitter lowers these FP32 signatures to one TADDS/TMULS, with
  // no scratch or old-destination read. In PTO-ISA 01439aa71 TAddS.hpp and
  // TMulS.hpp require matching, nonempty valid rectangles. This is static
  // geometry only. The directional proof also checks the live descriptors.
  if (!input || !scalar || !output || input->dtype_ != DataType::FP32 || scalar->dtype_ != input->dtype_ ||
      output->dtype_ != input->dtype_ || !AreExprVectorsEqual(input->shape_, output->shape_) ||
      !AreExprVectorsEqual(GetValidShape(input), input->shape_) ||
      !AreExprVectorsEqual(GetValidShape(output), output->shape_)) {
    return std::nullopt;
  }
  // TADDS guards the instruction. TMULS asserts its validity precondition.
  return IsOp(call, "tile.adds") ? DenseScalarIssue::SkipsInvalidRectangle
                                 : DenseScalarIssue::RequiresValidRectangle;
}

}  // namespace

/// Prove that one view covers a complete allocation in ordinary row-major
/// order. MemRef size alone cannot distinguish padding or inherited pitch.
bool IsWholeDenseVecView(const VarPtr& value, uint64_t allocation_bytes, const BufferViewAnalysis& views) {
  const auto tile = As<TileType>(value->GetType());
  if (!tile || !tile->memref_ || tile->shape_.size() != 2 || tile->memory_space_ != MemorySpace::Vec ||
      !IsByteAddressableUnpacked(tile->dtype_)) {
    return false;
  }
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  if (view.blayout != TileLayout::row_major || view.slayout != TileLayout::none_box ||
      view.pad != PadValue::null || view.compact != CompactMode::null ||
      (view.start_offset && ConstantValue(view.start_offset) != 0) ||
      !AreExprVectorsEqual(view.valid_shape, tile->shape_)) {
    return false;
  }
  if (!view.stride.empty() && (view.stride.size() != 2 || ConstantValue(view.stride[1]) != 1 ||
                               ConstantValue(view.stride[0]) != ConstantValue(tile->shape_[1]))) {
    return false;
  }
  const auto memref = GetDefinedMemRef(tile);
  return ConstantValue(memref->byte_offset_) == 0 && memref->size_ == allocation_bytes &&
         utils::StaticPhysicalAllocationBytes(tile, MemorySpace::Vec) == allocation_bytes &&
         !views.IsWindow(value) && views.HasDenseRowPitch(value);
}

FootprintAnalysis::FootprintAnalysis(const AllocationPlan& plan, const backend::Backend& backend,
                                     StmtPtr body, bool buffer_ir_selected)
    : plan_(plan), backend_(&backend), body_(std::move(body)), buffer_ir_selected_(buffer_ir_selected) {
  for (size_t index = 0; index < plan.intervals.size(); ++index) {
    const auto tile = As<TileType>(plan.intervals[index].variable->GetType());
    if (!tile || !tile->memref_) continue;
    interval_by_base_.emplace(GetDefinedMemRef(tile)->base_.get(), index);
  }
}
std::optional<size_t> FootprintAnalysis::FindInterval(const VarPtr& var) const {
  if (!var) return std::nullopt;
  const auto tile = As<TileType>(var->GetType());
  if (!tile || !tile->memref_) return std::nullopt;
  const MemRefPtr memref = GetDefinedMemRef(tile);
  const auto found = interval_by_base_.find(memref->base_.get());
  return found == interval_by_base_.end() ? std::nullopt : std::optional<size_t>(found->second);
}

AccessRange FootprintAnalysis::GetAccessRange(const VarPtr& var, size_t interval) const {
  AccessRange range;
  const auto tile = As<TileType>(var->GetType());
  if (!tile || !tile->memref_) return range;
  const MemRefPtr memref = GetDefinedMemRef(tile);
  const auto offset = As<ConstInt>(memref->byte_offset_);
  if (!offset || offset->value_ < 0) return range;
  range.offset = static_cast<uint64_t>(offset->value_);
  range.size = memref->size_;
  range.known = true;
  // A view that covers the allocation's bytes but only part of its logical
  // window is still a partial access.
  range.full_allocation = range.offset == 0 &&
                          range.size == static_cast<uint64_t>(plan_.intervals[interval].size) &&
                          IsFullyValidTile(tile);
  return range;
}

// Full FIX descriptors can drain separate views of the same physical
// allocation. A split FIFO transport needs a separate per-lane proof.
std::optional<ByteSpan> FootprintAnalysis::AccumulatorDrain(const Operand& operand, const CallPtr& call,
                                                            std::optional<PipeType> pipe) const {
  const bool push = IsOp(call, "tile.tpush_to_aiv") && call->GetKwarg<int>("split", 0) == 0;
  if (!push && !(pipe == PipeType::FIX && IsOp(call, "tile.store") && IsOrdinaryStoreControl(call) &&
                 GetIntKwarg(call->kwargs_, "atomic", 0) == 0))
    return {};
  const auto tile = As<TileType>(operand.value->GetType());
  const auto range = GetAccessRange(operand.value, operand.interval);
  const auto size = plan_.intervals[operand.interval].size;
  if (!IsFullyValidTile(tile) || !range.known || !range.size || range.size > size ||
      range.offset > size - range.size || !tile_view_semantics::GetAccumulatorTileGeometry(*tile))
    return {};
  const auto ref = GetDefinedMemRef(tile);
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  if (ref->slot_index_ || ref->slot_count_ != 1 || ref->is_pinned_ || !view.stride.empty() ||
      view.start_offset || view.compact != CompactMode::null ||
      utils::StaticPhysicalAllocationBytes(tile, MemorySpace::Acc) != range.size)
    return {};
  return ByteSpan{range.offset, range.offset + range.size};
}

bool FootprintAnalysis::IsFullyValidTile(const TileTypePtr& tile) {
  return tile && AreExprVectorsEqual(GetValidShape(tile), tile->shape_);
}

bool FootprintAnalysis::IsZeroOffsetTuple(const ExprPtr& expression, size_t expected_rank) {
  const auto offsets = As<MakeTuple>(expression);
  if (!offsets || offsets->elements_.size() != expected_rank) return false;
  return std::all_of(offsets->elements_.begin(), offsets->elements_.end(), [](const ExprPtr& offset) {
    const auto value = As<ConstInt>(offset);
    return value && value->value_ == 0;
  });
}

bool FootprintAnalysis::IsProvablyWholeStore(const CallPtr& call) {
  if (!IsOp(call, "tile.store") || call->args_.size() != 3) return false;
  return IsFullyValidTile(As<TileType>(call->args_[0]->GetType()));
}

const TransferViewAnalysis& FootprintAnalysis::Views() const {
  if (!views_) views_.emplace(body_);
  return *views_;
}

const char* FootprintAnalysis::CheckStoreViewChain(const Operand& operand, const VarPtr& root,
                                                   uint64_t root_origin, StaticRectangle root_shape,
                                                   uint64_t pitch, uint64_t element_bytes) const {
  constexpr size_t kViewDepthLimit = 16;
  const uint64_t allocation = plan_.intervals[operand.interval].size;
  VarPtr value = operand.value;
  for (size_t depth = 0; value != root; ++depth) {
    if (depth == kViewDepthLimit) return "view_depth_limit";
    const auto definition = Views().DefinitionOf(value);
    const auto call = As<Call>(definition);
    const bool slice = IsOp(call, "tile.slice");
    const bool relabel = IsOp(call, "tile.set_validshape");
    VarPtr parent = AsVarLike(definition);
    if ((slice || relabel) && !call->args_.empty()) parent = AsVarLike(call->args_[0]);
    if (!SameAllocation(value, parent)) return "unproved_view_provenance";

    const auto type = As<TileType>(value->GetType());
    const auto parent_type = As<TileType>(parent->GetType());
    if (!IsOrdinaryVecFootprintLayout(type) || !IsOrdinaryVecFootprintLayout(parent_type) ||
        type->dtype_ != parent_type->dtype_) {
      return "unsupported_tile_layout";
    }
    const auto memory = GetDefinedMemRef(type);
    const auto parent_memory = GetDefinedMemRef(parent_type);
    const auto stored = ConstantValue(memory->byte_offset_);
    const auto parent_stored = ConstantValue(parent_memory->byte_offset_);
    if (memory->slot_count_ != 1 || memory->slot_index_ || !stored || *stored < 0 || !parent_stored ||
        *parent_stored < 0 || static_cast<uint64_t>(*parent_stored) > allocation ||
        static_cast<uint64_t>(*stored) > allocation || memory->size_ > allocation - *stored) {
      return "unproved_memref_bounds";
    }

    const auto shape = GetStaticRectangle(type->shape_);
    const auto parent_shape = GetStaticRectangle(parent_type->shape_);
    if (slice) {
      if (call->args_.size() != 3 && call->args_.size() != 4) return "unsupported_subview_signature";
      const auto shape_tuple = As<MakeTuple>(call->args_[1]);
      const auto offset_tuple = As<MakeTuple>(call->args_[2]);
      const auto offsets = offset_tuple ? GetStaticRectangle(offset_tuple->elements_) : std::nullopt;
      const auto native_offsets = Views().Get(value).offsets;
      if (!shape || !parent_shape || !offsets || !native_offsets) return "non_static_slice";
      if (!shape_tuple || GetStaticRectangle(shape_tuple->elements_) != shape) {
        return "inconsistent_subview_shape";
      }
      if (!FitsRectangle(*parent_shape, {0, 0}, root_shape) ||
          !FitsRectangle(*shape, *offsets, *parent_shape) ||
          !FitsRectangle(*shape, *native_offsets, root_shape)) {
        return "slice_out_of_bounds";
      }

      // An explicit validity tuple is passed directly to pto.subview. For
      // the implicit form prove the whole window valid, so differing parent
      // descriptor conventions cannot change the native valid extents.
      const auto valid_tuple = call->args_.size() == 4 ? As<MakeTuple>(call->args_[3]) : nullptr;
      if (call->args_.size() == 4 && !valid_tuple) return "unsupported_subview_signature";
      const auto requested =
          valid_tuple && !valid_tuple->elements_.empty() ? GetStaticRectangle(valid_tuple->elements_) : shape;
      const auto valid = GetStaticRectangle(GetValidShape(type));
      const auto parent_valid = GetStaticRectangle(GetValidShape(parent_type));
      if (!valid || !parent_valid || valid != requested || !FitsRectangle(*valid, {0, 0}, *shape) ||
          !FitsRectangle(*parent_valid, {0, 0}, *parent_shape) ||
          !FitsRectangle(*valid, *offsets, *parent_valid)) {
        return "unproved_subview_validity";
      }

      // InitMemRef can annotate a nested slice using each parent's logical
      // width. The Tile emitter consumes the subview itself, whose native
      // address uses the inherited physical pitch at every step.
      const uint64_t native =
          root_origin + (*native_offsets)[0] * pitch + (*native_offsets)[1] * element_bytes;
      const uint64_t delta = ((*offsets)[0] * (*parent_shape)[1] + (*offsets)[1]) * element_bytes;
      if (*stored != *parent_stored && static_cast<uint64_t>(*stored) != native &&
          (delta > allocation - *parent_stored || static_cast<uint64_t>(*stored) != *parent_stored + delta)) {
        return "inconsistent_memref_offset";
      }
    } else if ((relabel && Views().IsWindow(parent)) || shape != parent_shape || stored != parent_stored) {
      return "unproved_view_provenance";
    } else if (!relabel && !AreExprVectorsEqual(GetValidShape(type), GetValidShape(parent_type))) {
      return "ambiguous_validshape_update";
    }
    value = std::move(parent);
  }
  return nullptr;
}

const char* FootprintAnalysis::CheckStorePartition(const CallPtr& call, const TileTypePtr& tile,
                                                   const std::optional<StaticRectangle>& valid) {
  const auto destination = AsTensorTypeLike(call->args_[2]->GetType());
  const auto offsets = As<MakeTuple>(call->args_[1]);
  if (!AsVarLike(call->args_[2]) || !IsOrdinaryNdTensor(destination) || destination->dtype_ != tile->dtype_ ||
      destination->shape_.size() != 2 || !offsets || offsets->elements_.size() != 2) {
    return "unsupported_nd_partition";
  }
  const auto gm = GetStaticRectangle(destination->shape_);
  if (!gm) return "non_static_gm_shape";
  // The Tile emitter maps a singleton trailing GM dimension to DN.
  if ((*gm)[1] == 1) return "unsupported_nd_partition";
  if ((*gm)[0] <= 0 || (*gm)[1] <= 0) return "partition_out_of_bounds";
  if (!valid) return nullptr;
  if (!FitsRectangle(*valid, {0, 0}, *gm)) return "partition_out_of_bounds";
  const uint64_t element_bytes = tile->dtype_.GetByte();
  if (static_cast<uint64_t>((*gm)[1]) > std::numeric_limits<int32_t>::max() / element_bytes) {
    return "store_descriptor_limit";
  }
  for (size_t axis = 0; axis < valid->size(); ++axis) {
    const auto offset = ConstantValue(offsets->elements_[axis]);
    if (offset && (*offset < 0 || *offset > (*gm)[axis] - (*valid)[axis])) return "partition_out_of_bounds";
  }
  return nullptr;
}

const char* FootprintAnalysis::DescribeStoreFootprint(const Operand& operand, const CallPtr& call,
                                                      const TileTypePtr& tile, TileRowSupport support,
                                                      physical::AccessBounds& result) const {
  if (support == TileRowSupport::UnsupportedSignature) return "unsupported_store_signature";
  if (!IsOrdinaryVecFootprintLayout(tile)) return "unsupported_tile_layout";
  if (support == TileRowSupport::UnsupportedDtype) return "unsupported_store_dtype";
  const auto valid_shape = tile_view_semantics::GetEffectiveTileView(*tile).valid_shape;
  // The Tile emitter elides this ordinary store before creating its partition.
  if (valid_shape.size() == 2 && tile_view_semantics::HasZeroValidExtent(valid_shape)) {
    if (const char* reason = CheckStorePartition(call, tile, std::nullopt)) return reason;
    result.logical_valid_rows = result.must = result.may = ReuseByteRows{};
    return "statically_elided_store";
  }
  const auto valid = GetStaticRectangle(valid_shape);
  const auto shape = GetStaticRectangle(tile->shape_);
  if (!valid || !shape) return "non_static_tile_extents";
  if (!FitsRectangle(*valid, {0, 0}, *shape)) return "invalid_tile_extents";
  // TStoreUb2gmNd2nd uses the penultimate GM dimension as the burst count.
  if ((*valid)[0] >= 4096) return "store_descriptor_limit";

  const auto view = Views().Get(operand.value);
  if (!view.root || !view.offsets || !view.row_bytes || !SameAllocation(operand.value, view.root)) {
    return "unproved_view_provenance";
  }
  const auto root_type = As<TileType>(view.root->GetType());
  if (!IsOrdinaryVecFootprintLayout(root_type) || root_type->dtype_ != tile->dtype_) {
    return "unsupported_tile_layout";
  }
  const auto definition = As<Call>(Views().DefinitionOf(view.root));
  if (!IsOp(definition, "tile.full") && !IsOp(definition, "tile.load") && !IsOp(definition, "tile.create")) {
    return "unproved_storage_owner";
  }
  const auto memory = GetDefinedMemRef(root_type);
  const auto root_origin = ConstantValue(memory->byte_offset_);
  const uint64_t allocation = plan_.intervals[operand.interval].size;
  const uint64_t capacity = backend_->GetMemSize(MemorySpace::Vec);
  if (!root_origin || *root_origin < 0 || memory->slot_count_ != 1 || memory->slot_index_ ||
      static_cast<uint64_t>(*root_origin) > allocation || memory->size_ > allocation - *root_origin ||
      allocation > capacity) {
    return "unproved_memref_bounds";
  }
  const auto root_shape = GetStaticRectangle(root_type->shape_);
  if (!root_shape || !FitsRectangle(*shape, *view.offsets, *root_shape)) return "slice_out_of_bounds";
  const uint64_t pitch = *view.row_bytes;
  const uint64_t element_bytes = tile->dtype_.GetByte();
  if (pitch == 0 || pitch % element_bytes != 0 ||
      pitch / element_bytes != static_cast<uint64_t>((*root_shape)[1]) ||
      static_cast<uint64_t>((*root_shape)[0]) > memory->size_ / pitch) {
    return "unproved_storage_bounds";
  }
  // The root geometry bounds all products below by the checked Vec capacity.
  if (const char* reason =
          CheckStoreViewChain(operand, view.root, *root_origin, *root_shape, pitch, element_bytes)) {
    return reason;
  }
  if (!Views().AllowsStaticValidity(memory->base_.get(), *valid, view.window)) {
    return "ambiguous_validshape_update";
  }
  const auto [row, col] = *view.offsets;
  const auto root_offset = RootRelativeOffset(*root_origin, row, pitch, col, element_bytes);
  if (!root_offset) return "unproved_storage_bounds";
  const uint64_t offset = *root_offset;
  const uint64_t width = (*valid)[1] * element_bytes;
  const uint64_t rows = (*valid)[0];
  result.logical_valid_rows = ReuseByteRows{offset, rows, pitch, width};
  if (const char* reason = CheckStorePartition(call, tile, valid)) return reason;

  // PTO-ISA 01439aa7 TStoreUb2gmNd2nd passes a byte burst length and a UB
  // gap in whole 32-byte blocks to the A2/A3 aligned-copy instruction. For
  // an aligned origin and pitch the programmed UB stride is the inherited
  // pitch. The valid bytes are required; the descriptors leave any padding
  // reads unresolved. The aligned burst must also fit in the owning row.
  const uint64_t rounded_width = (width + kVecBlockBytes - 1) / kVecBlockBytes * kVecBlockBytes;
  if (pitch % kVecBlockBytes != 0 || offset % kVecBlockBytes != 0) return "unaligned_store_geometry";
  if (rounded_width > pitch - col * element_bytes) return "unproved_storage_bounds";
  result.must = result.logical_valid_rows;
  // A complete number of UB blocks leaves no partial block at either
  // end. The programmed gap skips whole blocks between consecutive bursts.
  if (width == rounded_width) {
    result.may = result.must;
    return offset == static_cast<uint64_t>(*root_origin) && rows == static_cast<uint64_t>((*root_shape)[0]) &&
                   width == pitch
               ? "proved_dense_store"
               : "proved_block_aligned_store";
  }
  result.may = ReuseByteRows{static_cast<uint64_t>(*root_origin), 1, 0, (*root_shape)[0] * pitch};
  return "conservative_storage_envelope";
}

std::optional<StaticRectangle> FootprintAnalysis::StaticOperandDescriptor(const VarPtr& value,
                                                                          MemorySpace space) const {
  const auto type = value ? As<TileType>(value->GetType()) : nullptr;
  if (!type || !type->memref_ || type->memory_space_ != space || Views().IsWindow(value)) {
    return std::nullopt;
  }
  const auto mem = GetDefinedMemRef(type);
  const auto view = tile_view_semantics::GetEffectiveTileView(*type);
  const auto shape = GetStaticRectangle(type->shape_);
  const auto valid = GetStaticRectangle(view.valid_shape);
  if (!shape || !valid || !FitsRectangle(*valid, {0, 0}, *shape) || mem->slot_count_ != 1 ||
      mem->slot_index_ || ConstantValue(mem->byte_offset_) != 0 || !view.stride.empty() ||
      view.start_offset || view.compact != CompactMode::null ||
      !Views().AllowsStaticValidity(mem->base_.get(), *valid, false)) {
    return std::nullopt;
  }
  return valid;
}

std::optional<ReuseByteRows> FootprintAnalysis::AccStoreReadBytes(const Operand& operand, const CallPtr& call,
                                                                  const TileTypePtr& tile) const {
  const auto valid = StaticOperandDescriptor(operand.value, MemorySpace::Acc);
  // A2/A3 TStoreAccNz2nd programs m/n from the source valid extents and
  // source stride from the physical height. Limit this to the ordinary
  // unquantized full-shape ND store whose partition agrees with that view.
  if ((tile->dtype_ != DataType::FP32 && tile->dtype_ != DataType::INT32) || !valid ||
      valid != GetStaticRectangle(tile->shape_) || call->args_.size() != 3 || !IsOrdinaryStoreControl(call) ||
      GetIntKwarg(call->kwargs_, "atomic", 0) != 0 || CheckStorePartition(call, tile, valid)) {
    return std::nullopt;
  }
  return BoxedAccumulatorPrefix(
      *tile, *valid,
      std::min<uint64_t>(GetDefinedMemRef(tile)->size_, plan_.intervals[operand.interval].size));
}

// A2/A3 TMATMUL uses Left.ValidRow and Right.ValidCol. In ordinary boxed
// Acc storage, complete block columns are contiguous when MAD covers all
// physical rows. An INT32 allocation may reserve more rows than MAD writes.
std::optional<ReuseByteRows> FootprintAnalysis::MadWriteBytes(const Operand& operand, const CallPtr& call,
                                                              const VarPtr& result) const {
  const auto* target = backend_->GetExtension<backend::AscendTargetSpec>();
  if (buffer_ir_selected_ || !target || target->toolchain.pto_target_arch != "a2a3" ||
      !SameAllocation(operand.value, result)) {
    return std::nullopt;
  }
  const size_t lhs_index = IsOp(call, "tile.matmul") ? 0 : 1;
  if (call->args_.size() < lhs_index + 2) return std::nullopt;
  // Use the result handle, as PTO codegen does for both forms of MAD. Each
  // operand must have an independently known descriptor. Windows, slots and
  // conflicting descriptor updates need their actual lowering semantics.
  const auto left = AsVarLike(call->args_[lhs_index]);
  const auto right = AsVarLike(call->args_[lhs_index + 1]);
  const auto materialized = [&](const VarPtr& value) {
    if (!value) return false;
    auto definition = As<Call>(Views().DefinitionOf(value));
    if (IsOp(definition, "tile.set_validshape") && !definition->args_.empty()) {
      const auto parent = AsVarLike(definition->args_[0]);
      if (!SameAllocation(parent, value)) return false;
      definition = As<Call>(Views().DefinitionOf(parent));
    }
    return IsOp(definition, "tile.create") || IsOp(definition, "tile.extract") ||
           IsOp(definition, "tile.move");
  };
  if (!materialized(left) || !materialized(right)) return std::nullopt;
  const auto lhs = StaticOperandDescriptor(left, MemorySpace::Left);
  const auto rhs = StaticOperandDescriptor(right, MemorySpace::Right);
  const auto dst = StaticOperandDescriptor(result, MemorySpace::Acc);
  if (!lhs || !rhs || !dst || StaticOperandDescriptor(operand.value, MemorySpace::Acc) != dst) {
    return std::nullopt;
  }
  const auto acc = As<TileType>(result->GetType());
  const auto source = As<TileType>(operand.value->GetType());
  if (source->dtype_ != acc->dtype_ ||
      GetStaticRectangle(source->shape_) != GetStaticRectangle(acc->shape_) ||
      !tile_view_semantics::GetAccumulatorTileGeometry(*source)) {
    return std::nullopt;
  }
  const auto m = (*lhs)[0];
  const auto k = (*lhs)[1];
  const auto n = (*rhs)[1];
  // Restrict the proof to complete boxes. Partial-box writes (including
  // the hardware m==1 promotion) and their padding are not proved here.
  if ((*rhs)[0] != k || (*dst)[0] != m || n > (*dst)[1] || k > 4095) {
    return std::nullopt;
  }
  const auto input_dtype = As<TileType>(left->GetType())->dtype_;
  if (input_dtype != As<TileType>(right->GetType())->dtype_ ||
      !((input_dtype == DataType::INT8 && acc->dtype_ == DataType::INT32) ||
        ((input_dtype == DataType::BF16 || input_dtype == DataType::FP16) &&
         acc->dtype_ == DataType::FP32))) {
    return std::nullopt;
  }
  return BoxedAccumulatorPrefix(
      *acc, {m, n}, std::min<uint64_t>(GetDefinedMemRef(acc)->size_, plan_.intervals[operand.interval].size));
}

namespace {
using tensor_view_semantics::kNzC0SizeByte;
using tensor_view_semantics::kNzFractalRow;

bool HasOrdinaryNzLayout(const TileType& tile, const TileView& view) {
  const auto dtype = tile.dtype_;
  const bool supported = (dtype.IsInt() && IsByteAddressableUnpacked(dtype) && dtype.GetByte() <= 4) ||
                         dtype == DataType::FP16 || dtype == DataType::BF16 || dtype == DataType::FP32;
  return supported && view.blayout == TileLayout::col_major && view.slayout == TileLayout::row_major &&
         view.fractal == 512 && view.pad == PadValue::null;
}

std::optional<StaticRectangle> GetPartitionRectangle(const ExprPtr& tuple) {
  const auto dimensions = As<MakeTuple>(tuple);
  return dimensions ? GetStaticRectangle(dimensions->elements_) : std::nullopt;
}

// One C0 group contains physical_rows rows of 32 bytes. Keep the optional
// last group separate instead of treating a valid rectangle as a byte prefix.
std::array<ReuseByteRows, 2> NzPayload(StaticRectangle shape, StaticRectangle start, StaticRectangle extent,
                                       uint64_t element_bytes, uint64_t base) {
  const uint64_t group_pitch = static_cast<uint64_t>(shape[0]) * kNzC0SizeByte;
  const uint64_t columns = static_cast<uint64_t>(extent[1]) * element_bytes;
  const uint64_t rows = extent[0];
  const uint64_t groups = columns / kNzC0SizeByte;
  const uint64_t tail = columns % kNzC0SizeByte;
  const uint64_t offset =
      base + (start[1] * element_bytes / kNzC0SizeByte) * group_pitch + start[0] * kNzC0SizeByte;
  return {ReuseByteRows{offset, groups, group_pitch, rows * kNzC0SizeByte},
          ReuseByteRows{offset + groups * group_pitch, tail ? rows : 0, kNzC0SizeByte, tail}};
}
// PTO-ISA b226bae3f, a2a3/TLoad.hpp TLoadGm2L1Nz2nz writes one
// validRow-line burst per C0 group, at a pitch of TileData::Rows lines.
// Only accept canonical, static, full partitions after BlockNzTensorViews.
bool IsBlockedNzLoad(const CallPtr& call, const TensorType& tensor, StaticRectangle shape) {
  using tensor_view_semantics::kNzBlockedRank;
  const auto& view = tensor.tensor_view_;
  const auto offsets = As<MakeTuple>(call->args_[1]);
  if (!view || tensor_view_semantics::GetTensorLayout(tensor) != TensorLayout::NZ ||
      view->pad != PadValue::null || tensor.shape_.size() != kNzBlockedRank ||
      view->stride.size() != kNzBlockedRank || !offsets || offsets->elements_.size() != kNzBlockedRank)
    return false;
  const auto c0 = kNzC0SizeByte / tensor.dtype_.GetByte();
  const auto [rows, cols] = shape;
  if (rows % kNzFractalRow || cols % c0 || rows > 65535 || ConstantValue(tensor.shape_[3]) != kNzFractalRow ||
      ConstantValue(tensor.shape_[4]) != c0 || ConstantValue(view->stride[4]) != 1 ||
      ConstantValue(view->stride[3]) != c0 || ConstantValue(view->stride[2]) != kNzFractalRow * c0 ||
      ConstantValue(offsets->elements_[3]) != 0 || ConstantValue(offsets->elements_[4]) != 0)
    return false;
  const auto stride = ConstantValue(view->stride[1]);
  if (!stride || *stride % c0 || *stride / c0 < rows) return false;
  for (size_t i = 2; i < call->args_.size(); ++i) {
    const auto dims = As<MakeTuple>(call->args_[i]);
    if (!dims || dims->elements_.size() != kNzBlockedRank) return false;
    const auto& d = dims->elements_;
    const auto batches = ConstantValue(d[0]);
    const auto bursts = ConstantValue(d[1]);
    if (!batches || !bursts || *batches <= 0 || *bursts <= 0 || *bursts > 4095 || cols / c0 % *bursts ||
        cols / c0 / *bursts != *batches || ConstantValue(d[2]) != rows / kNzFractalRow ||
        ConstantValue(d[3]) != kNzFractalRow || ConstantValue(d[4]) != c0)
      return false;
  }
  return true;
}
}  // namespace

std::optional<std::array<ReuseByteRows, 2>> FootprintAnalysis::MatLoadPayload(const CallPtr& call,
                                                                              const Operand& write,
                                                                              bool blocked_nz) const {
  const auto* target = backend_->GetExtension<backend::AscendTargetSpec>();
  const auto valid = StaticOperandDescriptor(write.value, MemorySpace::Mat);
  if (buffer_ir_selected_ || !target || !target->toolchain.has_staged_tile_transfer_contract || !valid ||
      !IsOp(call, "tile.load") || (call->args_.size() != 3 && call->args_.size() != 4)) {
    return std::nullopt;
  }
  const auto tile = As<TileType>(write.value->GetType());
  const auto tensor = As<TensorType>(call->args_.front()->GetType());
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  const auto shape = GetStaticRectangle(tile->shape_);
  const auto offsets = As<MakeTuple>(call->args_[1]);
  if (!tensor || !shape || tensor->dtype_ != tile->dtype_ || !offsets || !HasOrdinaryNzLayout(*tile, view))
    return std::nullopt;
  if (blocked_nz && valid == shape && IsBlockedNzLoad(call, *tensor, *shape)) {
    const auto payload = NzPayload(*shape, {0, 0}, *shape, tile->dtype_.GetByte(), 0);
    if (!payload.front().FitsWithin(plan_.intervals[write.interval].size)) return std::nullopt;
    return payload;
  }
  if (tensor->shape_.size() != 2 || offsets->elements_.size() != 2 ||
      shape != GetPartitionRectangle(call->args_[2]) || valid != GetPartitionRectangle(call->args_.back())) {
    return std::nullopt;
  }
  const auto gm_width = ConstantValue(tensor->shape_[1]);
  const auto* gm_view = tensor->tensor_view_ ? &*tensor->tensor_view_ : nullptr;
  const auto stride = gm_view && !gm_view->stride.empty() ? GetStaticRectangle(gm_view->stride)
                                                          : std::optional<StaticRectangle>{};
  if (tensor_view_semantics::GetTensorLayout(*tensor) != TensorLayout::ND || !gm_width || *gm_width <= 1 ||
      (*valid)[1] > *gm_width ||
      (gm_view &&
       (gm_view->pad != PadValue::null ||
        (!gm_view->stride.empty() && (!stride || (*stride)[1] != 1 || (*stride)[0] < *gm_width))))) {
    return std::nullopt;
  }
  const auto bytes = tile->dtype_.GetByte();
  const auto c0 = kNzC0SizeByte / bytes;
  const auto [rows, cols] = *shape;
  if (rows % kNzFractalRow || cols % c0 || rows > 16384 || (*valid)[1] > 65535) return std::nullopt;
  // PTO-ISA b226bae3f TLoadGm2L1Nd2nz programs the GM partition's valid
  // rectangle and uses TileData::Rows for the destination C0 pitch. The
  // A2/A3 large-source-stride fallback issues one row at a time with the
  // same destination layout. Only the logical payload is guaranteed here.
  const auto payload = NzPayload(*shape, {0, 0}, *valid, bytes, 0);
  const auto extent = plan_.intervals[write.interval].size;
  if (!std::all_of(payload.begin(), payload.end(),
                   [&](const auto& range) { return range.FitsWithin(extent); }))
    return std::nullopt;
  return payload;
}

std::optional<ReuseByteRows> FootprintAnalysis::MatReadFootprint(const CallPtr& call, const Operand& read,
                                                                 std::optional<StaticRectangle> origin,
                                                                 const Operand& write) const {
  const auto source_valid = StaticOperandDescriptor(read.value, MemorySpace::Mat);
  const auto source = As<TileType>(read.value->GetType());
  const auto result = As<TileType>(write.value->GetType());
  if (!source_valid || read.index != 0 || !result || result->dtype_ != source->dtype_ ||
      (result->memory_space_ != MemorySpace::Left && result->memory_space_ != MemorySpace::Right)) {
    return std::nullopt;
  }
  const auto destination_valid = StaticOperandDescriptor(write.value, *result->memory_space_);
  if (!destination_valid) return std::nullopt;
  const auto src_view = tile_view_semantics::GetEffectiveTileView(*source);
  const auto dst_view = tile_view_semantics::GetEffectiveTileView(*result);
  const bool left = result->memory_space_ == MemorySpace::Left;
  if (!HasOrdinaryNzLayout(*source, src_view) || dst_view.fractal != 512 || dst_view.pad != PadValue::null ||
      dst_view.slayout != (left ? TileLayout::row_major : TileLayout::col_major)) {
    return std::nullopt;
  }
  StaticRectangle start{0, 0};
  const auto shape = GetStaticRectangle(source->shape_);
  const auto moved = GetStaticRectangle(result->shape_);
  if (IsOp(call, "tile.extract") && call->args_.size() == 4) {
    if (!origin || moved != GetPartitionRectangle(call->args_[3])) return std::nullopt;
    start = *origin;
  } else if (!IsOp(call, "tile.move") || call->args_.size() != 1 || shape != moved) {
    return std::nullopt;
  }
  const auto bytes = source->dtype_.GetByte();
  const auto c0 = kNzC0SizeByte / bytes;
  // PTO-ISA b226bae3f textract_common.hpp TExtractToBTransposeCompact:
  // one-byte NZ -> Right uses 32x32 transpose bricks even for CompactMode::Null.
  // Each repeat advances by srcRows/32 bricks in NZ. Require no rounding
  // of valid extents and a representable uint16 destination stride.
  if (!left && bytes == 1) {
    if (!shape || !moved || source_valid != shape || destination_valid != moved || (*shape)[0] % c0 ||
        (*shape)[1] % c0 || start[0] % c0 || start[1] % c0 || (*moved)[0] % c0 || (*moved)[1] % c0 ||
        (*moved)[1] > 65535 / kNzFractalRow)
      return std::nullopt;
  }
  // The Left nontranspose uses C0 column alignment. The Right transpose
  // requires 16 columns even when four-byte elements make C0 only eight.
  const auto column_alignment = left ? c0 : kNzFractalRow;
  if (!shape || !moved || !FitsRectangle(*moved, start, *shape) || (*shape)[0] % kNzFractalRow ||
      (*shape)[1] % column_alignment || start[0] % kNzFractalRow || start[1] % column_alignment ||
      (*moved)[0] % kNzFractalRow || (*moved)[1] % column_alignment || start[0] > 65535 || start[1] > 65535) {
    return std::nullopt;
  }
  // The noncompact TExtractToA/B paths in PTO-ISA b226bae3f use static
  // destination extents. A valid-shape tail on these descriptors does not
  // shorten the MTE1 read. Indirect/window reads remain unknown.
  const auto payload = NzPayload(*shape, start, *moved, bytes, 0);
  return payload.front().CoalesceAdjacent(plan_.intervals[read.interval].size);
}

std::optional<OperandFootprint> FootprintAnalysis::DescribePhysicalFootprint(
    const Operand& operand, const AccessEndpoint& endpoint, const CallPtr& call, const TileTypePtr& tile,
    std::optional<PipeType> pipe, const Occurrence& fact) const {
  if (endpoint.memory_space == MemorySpace::Acc && operand.index == 0 &&
      endpoint.access_kind == AccessKind::Read && pipe == PipeType::FIX && IsOp(call, "tile.store")) {
    const auto* spec = backend_->GetExtension<backend::AscendTargetSpec>();
    if (!buffer_ir_selected_ && spec && spec->toolchain.pto_target_arch == "a2a3") {
      if (const auto bytes = AccStoreReadBytes(operand, call, tile)) {
        return OperandFootprint{{std::nullopt, bytes, bytes}, "proved_boxed_fix_read"};
      }
    }
    return std::nullopt;
  }
  const auto support = fact.native.rows;
  if (endpoint.memory_space != MemorySpace::Vec || support == TileRowSupport::NotApplicable) {
    return std::nullopt;
  }
  OperandFootprint result;
  if (buffer_ir_selected_) {
    result.reason = kAttrBufferIrSelected;
  } else if (support == TileRowSupport::UnsupportedTarget) {
    result.reason = "unsupported_target";
  } else if (endpoint.branch_path.size() + endpoint.loop_stack.size() > kDirectionalControlDepthLimit) {
    result.reason = "control_depth_limit";
  } else if (fact.site.phase == AccessKind::Read) {
    result.reason = DescribeStoreFootprint(operand, call, tile, support, result.bounds);
  } else {
    result.reason = "unproved_dense_fill";
    const auto memory = GetDefinedMemRef(tile);
    if (!fact.exact || memory->slot_count_ != 1 || memory->slot_index_ || memory->size_ == 0 ||
        memory->size_ > backend_->GetMemSize(MemorySpace::Vec)) {
      return result;
    }
    const auto shape = GetStaticRectangle(tile->shape_);
    const auto row_bytes = Views().Get(operand.value).row_bytes;
    if (!shape || !row_bytes) return result;
    const auto pitch = static_cast<uint64_t>(*row_bytes);
    result.bounds.logical_valid_rows = result.bounds.must = result.bounds.may =
        ReuseByteRows{0, static_cast<uint64_t>((*shape)[0]), pitch, pitch};
    result.reason = "proved_dense_fill";
  }
  return result;
}

const Var* FootprintAnalysis::GmRoot(VarPtr value) const {
  std::vector<VarPtr> aliases;
  const Var* root = value.get();
  while (value) {
    if (const auto known = gm_roots_.find(value.get()); known != gm_roots_.end()) {
      root = known->second;
      break;
    }
    root = value.get();
    aliases.push_back(value);
    const auto definition = Views().DefinitionOf(value);
    const auto call = As<Call>(definition);
    if (call && call->args_.size() >= 3 && IsOp(call, "tile.store")) {
      value = AsVarLike(call->args_[2]);
    } else if (call && !call->args_.empty() && (IsOp(call, "tensor.view") || IsOp(call, "tensor.reshape"))) {
      value = AsVarLike(call->args_[0]);
    } else {
      value = AsVarLike(definition);
    }
  }
  for (const auto& alias : aliases) gm_roots_.emplace(alias.get(), root);
  return root;
}

bool FootprintAnalysis::HasBlockAlignedRows(const VarPtr& value) const {
  const auto pitch = Views().Get(value).row_bytes;
  return pitch && *pitch % kVecBlockBytes == 0;
}

bool FootprintAnalysis::IsFullVectorBlockView(const VarPtr& value) {
  const auto interval = FindInterval(value);
  if (!interval) return false;
  const auto bytes = plan_.intervals[*interval].size;
  const auto type = As<TileType>(value->GetType());
  const auto memref = GetDefinedMemRef(type);
  if (memref->slot_count_ != 1 || memref->slot_index_) return false;
  if (IsWholeDenseVecView(value, bytes, Views())) return HasBlockAlignedRows(value);

  // A packed rank-one load can be relabeled as the single row of
  // TCOLEXPAND. BufferViewAnalysis has no pitch for rank one, so prove this
  // specific relabel without assuming that arbitrary reshapes are dense.
  const auto reshape = As<Call>(Views().DefinitionOf(value));
  if (type->shape_.size() != 2 || ConstantValue(type->shape_[0]) != 1 || Views().IsWindow(value) ||
      bytes % kVecBlockBytes != 0 || !IsOp(reshape, "tile.reshape") || reshape->args_.size() != 2) {
    return false;
  }
  const auto parent = AsVarLike(reshape->args_[0]);
  if (!SameAllocation(value, parent)) return false;
  const auto parent_type = As<TileType>(parent->GetType());
  const auto load = As<Call>(Views().DefinitionOf(parent));
  if (!IsOp(load, "tile.load") || parent_type->shape_.size() != 1 ||
      !AreExprsEqual(type->shape_[1], parent_type->shape_[0]) || type->dtype_ != parent_type->dtype_) {
    return false;
  }
  for (const auto& tile : {type, parent_type}) {
    const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
    const auto reference = GetDefinedMemRef(tile);
    if (tile->memory_space_ != MemorySpace::Vec || view.blayout != TileLayout::row_major ||
        view.slayout != TileLayout::none_box || view.pad != PadValue::null ||
        view.compact != CompactMode::null || (view.start_offset && ConstantValue(view.start_offset) != 0) ||
        !view.stride.empty() || !IsFullyValidTile(tile) || ConstantValue(reference->byte_offset_) != 0 ||
        reference->slot_count_ != 1 || reference->slot_index_ || reference->size_ != bytes ||
        utils::StaticPhysicalAllocationBytes(tile, MemorySpace::Vec) != bytes) {
      return false;
    }
  }
  return true;
}

bool FootprintAnalysis::UsesDenseVectorOperandContract() const {
  const auto* target = backend_->GetExtension<backend::AscendTargetSpec>();
  return !buffer_ir_selected_ && target && target->toolchain.has_dense_tcolexpand_and_mask_tgather_contract;
}

bool FootprintAnalysis::SupportsDenseWrites() const {
  const auto* target = backend_->GetExtension<backend::AscendTargetSpec>();
  return !buffer_ir_selected_ && target && target->toolchain.has_dense_vec_write_contract;
}

backend::TileAccessRule FootprintAnalysis::QualifyAccess(const CallPtr& call, const TileTypePtr& tile,
                                                         const Site& site,
                                                         std::optional<PipeType> pipe) const {
  const auto* target = buffer_ir_selected_ ? nullptr : backend_->GetExtension<backend::AscendTargetSpec>();
  return backend::QualifyTileAccess(target, call, {site.position, site.operand, site.phase}, tile, pipe);
}

bool FootprintAnalysis::HasExactVectorFootprint(const backend::TileAccessRule& rule, const VarPtr& value,
                                                size_t interval, bool allow_bf16) const {
  // The historical operand-role projection excludes BF16 fills.
  const bool fill =
      rule.literal_fill && (allow_bf16 || As<TileType>(value->GetType())->dtype_ != DataType::BF16);
  return (rule.ordinary_dma || fill) && IsWholeDenseVecView(value, plan_.intervals[interval].size, Views()) &&
         HasBlockAlignedRows(value);
}

bool FootprintAnalysis::HasExactVectorTransform(const CallPtr& call, const Operand& operand,
                                                const VarPtr& result, const Occurrence& fact,
                                                std::optional<PipeType> pipe) {
  if (pipe != PipeType::V || !SupportsDenseWrites() || !result || operand.index != 0 ||
      (!fact.native.dense_conversion && !DenseScalarElementwise(call))) {
    return false;
  }
  const auto source = AsVarLike(call->args_[0]);
  const auto source_interval = FindInterval(source);
  const auto dest_interval = FindInterval(result);
  if (!source_interval || !dest_interval || *source_interval == *dest_interval ||
      operand.value != (fact.site.phase == AccessKind::Read ? source : result)) {
    return false;
  }
  for (const auto& value : {source, result}) {
    const auto reference = GetDefinedMemRef(As<TileType>(value->GetType()));
    if (reference->slot_count_ != 1 || reference->slot_index_) return false;
  }
  return IsWholeDenseVecView(source, plan_.intervals[*source_interval].size, Views()) &&
         HasBlockAlignedRows(source) &&
         IsWholeDenseVecView(result, plan_.intervals[*dest_interval].size, Views()) &&
         HasBlockAlignedRows(result);
}

std::optional<VectorOverwrite> FootprintAnalysis::DescribeVectorOverwrite(const CallPtr& call,
                                                                          const Operand& operand,
                                                                          const VarPtr& result,
                                                                          const Occurrence& fact) {
  if (!fact.supported || !fact.exact || fact.site.position != OperandPosition::Result ||
      fact.site.phase != AccessKind::Write || operand.value != result) {
    return std::nullopt;
  }
  const bool declares_descriptor = result == plan_.intervals[operand.interval].variable;
  if (fact.native.literal_fill) return VectorOverwrite{false, declares_descriptor, false};
  const auto issue = DenseScalarElementwise(call);
  if (!issue && !fact.native.dense_conversion) return std::nullopt;
  for (size_t i = 0; i < call->args_.size(); ++i) {
    const auto& argument = call->args_[i];
    if (GetArgumentEffect(call, i) != ArgEffect::Read ||
        FindInterval(AsVarLike(argument)) == operand.interval) {
      return std::nullopt;
    }
  }
  // Preserve the old reservation tier at the contract boundary. It plays no
  // role in the physical overwrite or issuing predicates.
  return VectorOverwrite{true, declares_descriptor,
                         fact.native.dense_conversion || issue == DenseScalarIssue::SkipsInvalidRectangle};
}

bool FootprintAnalysis::HasDenseAbsFootprint(const CallPtr& call, const Operand& operand,
                                             const VarPtr& result, AccessKind kind,
                                             std::optional<PipeType> pipe) {
  // A2/A3 TABS uses TUNARY with matching full valid FP32 rectangles. Its
  // vector mask covers exactly the dense rectangle; partial valid shapes,
  // aliases and other target implementations need independent proof.
  const auto* target = backend_->GetExtension<backend::AscendTargetSpec>();
  if (buffer_ir_selected_ || !target || target->toolchain.pto_target_arch != "a2a3" || pipe != PipeType::V ||
      !IsOp(call, "tile.abs") || call->args_.size() != 1 || !call->kwargs_.empty() || operand.index != 0 ||
      !result) {
    return false;
  }
  const auto source = AsVarLike(call->args_[0]);
  const auto source_interval = FindInterval(source);
  const auto dest_interval = FindInterval(result);
  if (!source_interval || !dest_interval || *source_interval == *dest_interval ||
      operand.value != (kind == AccessKind::Read ? source : result)) {
    return false;
  }
  const auto src = As<TileType>(source->GetType());
  const auto dst = As<TileType>(result->GetType());
  if (!src || !dst || !src->memref_ || !dst->memref_ || src->dtype_ != DataType::FP32 ||
      dst->dtype_ != src->dtype_ || !AreExprVectorsEqual(src->shape_, dst->shape_)) {
    return false;
  }
  for (const auto& value : {source, result}) {
    const auto ref = GetDefinedMemRef(As<TileType>(value->GetType()));
    const auto interval = FindInterval(value);
    const auto shape = GetStaticRectangle(As<TileType>(value->GetType())->shape_);
    if (ref->slot_count_ != 1 || ref->slot_index_ || !interval || !shape ||
        !IsWholeDenseVecView(value, plan_.intervals[*interval].size, Views()) ||
        !Views().AllowsStaticValidity(ref->base_.get(), *shape, Views().IsWindow(value)) ||
        !HasBlockAlignedRows(value)) {
      return false;
    }
  }
  return true;
}

// Bounds only constants and monotone min/max, with bounded SSA following.
// Unknown arithmetic stays unknown; this avoids overflow-prone evaluation.
std::pair<std::optional<int64_t>, std::optional<int64_t>> FootprintAnalysis::ScalarBounds(const ExprPtr& expr,
                                                                                          size_t& budget) {
  if (!expr || budget == 0) {
    return {};
  }
  --budget;
  if (const auto value = ConstantValue(expr)) {
    return {*value, *value};
  }
  if (const auto var = AsVarLike(expr)) {
    return ScalarBounds(Views().DefinitionOf(var), budget);
  }
  const auto minimum = As<Min>(expr);
  const auto maximum = As<Max>(expr);
  if (!minimum && !maximum) {
    return {};
  }
  const auto binary = std::dynamic_pointer_cast<const BinaryExpr>(expr);
  const auto [left_lo, left_hi] = ScalarBounds(binary->left_, budget);
  const auto [right_lo, right_hi] = ScalarBounds(binary->right_, budget);
  if (minimum) {
    const auto lo = left_lo && right_lo ? std::optional{std::min(*left_lo, *right_lo)} : std::nullopt;
    const auto hi = left_hi && right_hi ? std::optional{std::min(*left_hi, *right_hi)}
                    : left_hi           ? left_hi
                                        : right_hi;
    return {lo, hi};
  }
  const auto lo = left_lo && right_lo ? std::optional{std::max(*left_lo, *right_lo)}
                  : left_lo           ? left_lo
                                      : right_lo;
  const auto hi = left_hi && right_hi ? std::optional{std::max(*left_hi, *right_hi)} : std::nullopt;
  return {lo, hi};
}

std::optional<OperandFootprint> FootprintAnalysis::DescribeFillpadSource(const CallPtr& call,
                                                                         const Operand& operand,
                                                                         const VarPtr& result) {
  OperandFootprint unknown{{}, "fillpad_source_footprint_unproved"};
  if (call->args_.size() != 1 || !result || FindInterval(result) == operand.interval ||
      !FindInterval(result)) {
    return unknown;
  }
  const auto source = AsVarLike(call->args_[0]);
  const auto tile = source ? As<TileType>(source->GetType()) : nullptr;
  const auto output = As<TileType>(call->GetType());
  const auto src_ref = tile && tile->memref_ ? GetDefinedMemRef(tile) : nullptr;
  if (!tile || !output || !src_ref || tile->dtype_ != DataType::FP32 || output->dtype_ != tile->dtype_ ||
      !AreExprVectorsEqual(tile->shape_, output->shape_) || Views().IsWindow(source) ||
      !IsOp(As<Call>(Views().DefinitionOf(source)), "tile.load") || src_ref->slot_count_ != 1 ||
      src_ref->slot_index_ || ConstantValue(src_ref->byte_offset_) != 0) {
    return unknown;
  }
  const auto shape = GetStaticRectangle(tile->shape_);
  const auto valid = GetValidShape(tile);
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  const auto pitch = Views().Get(source).row_bytes;
  if (!shape || (*shape)[0] <= 0 || (*shape)[1] <= 0 ||
      static_cast<uint64_t>((*shape)[1]) > std::numeric_limits<uint64_t>::max() / 4 || valid.size() != 2 ||
      !AreExprsEqual(valid[1], tile->shape_[1]) || !pitch || *pitch <= 0 ||
      static_cast<uint64_t>(*pitch) != static_cast<uint64_t>((*shape)[1]) * 4 ||
      static_cast<uint64_t>((*shape)[0]) >
          std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(*pitch) ||
      *pitch % kVecBlockBytes != 0 || view.blayout != TileLayout::row_major ||
      view.slayout != TileLayout::none_box || view.pad != PadValue::null ||
      view.compact != CompactMode::null || !view.stride.empty() ||
      (view.start_offset && ConstantValue(view.start_offset) != 0) ||
      !Views().AllowsStaticValidity(src_ref->base_.get(), *shape, false) ||
      src_ref->size_ != plan_.intervals[operand.interval].size ||
      src_ref->size_ != static_cast<uint64_t>((*shape)[0]) * static_cast<uint64_t>(*pitch)) {
    return unknown;
  }
  size_t bounds_budget = 64;
  const auto [lower_rows, upper_rows] = ScalarBounds(valid[0], bounds_budget);
  if (!lower_rows || !upper_rows || *lower_rows < 0 || *upper_rows > (*shape)[0]) {
    return unknown;
  }
  const ReuseByteRows may{0, static_cast<uint64_t>((*shape)[0]), static_cast<uint64_t>(*pitch),
                          static_cast<uint64_t>(*pitch)};
  // Even a static source descriptor does not prove a read: TFILLPAD can
  // return when its destination descriptor is empty or was narrowed.
  return OperandFootprint{{std::nullopt, std::nullopt, may}, "proved_fillpad_source_rows"};
}

std::optional<int> FootprintAnalysis::GatherMaskPattern(const CallPtr& call, const TileTypePtr& src,
                                                        const TileTypePtr& dst) {
  int pattern = 0;
  DataType output_dtype = src->dtype_;
  for (const auto& [key, value] : call->kwargs_) {
    if (key == "mask_pattern") {
      const auto* mask = std::any_cast<int>(&value);
      if (!mask) {
        return std::nullopt;
      }
      pattern = *mask;
    } else if (key == "output_dtype") {
      const auto* dtype = std::any_cast<DataType>(&value);
      if (!dtype) {
        return std::nullopt;
      }
      output_dtype = *dtype;
    } else {
      return std::nullopt;
    }
  }
  if (pattern < 1 || pattern > 7 ||
      (src->dtype_ != DataType::FP16 && src->dtype_ != DataType::FP32 && src->dtype_ != DataType::INT16 &&
       src->dtype_ != DataType::INT32) ||
      dst->dtype_ != output_dtype || dst->dtype_.GetBit() != src->dtype_.GetBit()) {
    return std::nullopt;
  }
  return pattern;
}

std::optional<OperandFootprint> FootprintAnalysis::DescribeAlternatingGatherResult(const CallPtr& call,
                                                                                   const Operand& operand,
                                                                                   const VarPtr& result) {
  if (call->args_.size() != 1 || !result || result != operand.value) {
    return std::nullopt;
  }
  // This diagnostic accepts the two alternating-lane patterns only. The
  // input may be a checked contiguous slice of a larger dense root, as in
  // top-k; no source-range fact is inferred from the compacted result.
  const auto source = AsVarLike(call->args_[0]);
  const auto src = source ? As<TileType>(source->GetType()) : nullptr;
  const auto dst = As<TileType>(result->GetType());
  const auto source_interval = FindInterval(source);
  if (!src || !dst || !src->memref_ || !dst->memref_ || !source_interval ||
      *source_interval == operand.interval || src->dtype_ != DataType::FP32 ||
      (dst->dtype_ != DataType::FP32 && dst->dtype_ != DataType::INT32) ||
      GetDefinedMemRef(src)->slot_count_ != 1 || GetDefinedMemRef(src)->slot_index_ ||
      GetDefinedMemRef(dst)->slot_count_ != 1 || GetDefinedMemRef(dst)->slot_index_) {
    return std::nullopt;
  }
  const auto pattern = GatherMaskPattern(call, src, dst);
  if (!pattern || (*pattern != 1 && *pattern != 2)) {
    return std::nullopt;
  }
  const auto src_shape = GetStaticRectangle(src->shape_);
  const auto dst_shape = GetStaticRectangle(dst->shape_);
  const auto root = Views().Get(source).root;
  const auto root_type = root ? As<TileType>(root->GetType()) : nullptr;
  const auto root_shape = root_type ? GetStaticRectangle(root_type->shape_) : std::nullopt;
  if (!src_shape || !dst_shape || !root_type || !root_type->memref_ || !root_shape || (*src_shape)[0] != 1 ||
      (*dst_shape)[0] != 1 || (*src_shape)[1] <= 0 || (*src_shape)[1] > 2040 || (*src_shape)[1] % 16 != 0 ||
      (*dst_shape)[1] != (*src_shape)[1] / 2 || !IsFullyValidTile(src) ||
      !IsWholeDenseVecView(result, plan_.intervals[operand.interval].size, Views()) ||
      !Views().AllowsStaticValidity(GetDefinedMemRef(root_type)->base_.get(), *root_shape, false) ||
      !Views().AllowsStaticValidity(GetDefinedMemRef(dst)->base_.get(), *dst_shape, false) ||
      !(IsFullVectorBlockView(source) || ContiguousSlice(source, *source_interval))) {
    return std::nullopt;
  }
  const auto bytes = plan_.intervals[operand.interval].size;
  const ReuseByteRows rows{0, 1, 0, bytes};
  return OperandFootprint{{std::nullopt, rows, rows}, "", OperandProof::AlternatingGatherResult};
}

std::optional<OperandFootprint> FootprintAnalysis::DescribeRowMaxScratch(const CallPtr& call,
                                                                         const Operand& operand,
                                                                         const VarPtr& result) {
  if (call->args_.size() != 2) {
    return std::nullopt;
  }
  OperandFootprint unknown{{}, "row_max_scratch_geometry_unproved"};
  const auto source = AsVarLike(call->args_[0]);
  const auto source_interval = FindInterval(source);
  const auto tile = As<TileType>(operand.value->GetType());
  const auto src = source ? As<TileType>(source->GetType()) : nullptr;
  const auto result_interval = FindInterval(result);
  if (!source_interval || !result_interval || *result_interval == *source_interval ||
      *result_interval == operand.interval || *source_interval == operand.interval || !tile || !src ||
      !tile->memref_ || !src->memref_ || tile->dtype_ != DataType::FP32 || src->dtype_ != DataType::FP32 ||
      !IsWholeDenseVecView(source, plan_.intervals[*source_interval].size, Views()) ||
      !IsWholeDenseVecView(operand.value, plan_.intervals[operand.interval].size, Views()) ||
      GetDefinedMemRef(tile)->slot_count_ != 1 || GetDefinedMemRef(tile)->slot_index_ ||
      GetDefinedMemRef(src)->slot_count_ != 1 || GetDefinedMemRef(src)->slot_index_) {
    return unknown;
  }
  const auto source_shape = GetStaticRectangle(src->shape_);
  const auto scratch_shape = GetStaticRectangle(tile->shape_);
  if (!source_shape || source_shape != scratch_shape ||
      !Views().AllowsStaticValidity(GetDefinedMemRef(src)->base_.get(), *source_shape,
                                    Views().IsWindow(source))) {
    return unknown;
  }
  const auto [rows, cols] = *source_shape;
  // PTO-ISA 01439aa71, include/pto/npu/a2a3/TRowReduceOps.hpp, TryOptimizeFP32Reduce:
  // for fully valid FP32 inputs of these shapes and compatible output layouts, TRowReduceInstr
  // selects ReduceOptFP32_* with different scratch layouts. This diagnostic does not check the
  // output layout, so conservatively return unknown for all four shapes. Recheck on ISA updates.
  // With the row, stride and full-repeat bounds below, both other paths use one 256-byte scratch
  // segment per row. TRowReduceWithinRowFold updates the segment in place, while the across-row
  // path uses FillTmp and TmpProc. Both preserve the row pitch.
  const bool optimized = (rows == 64 && cols == 128) || (rows == 32 && cols == 256) ||
                         (rows == 16 && cols == 512) || (rows == 8 && cols == 1024);
  if (optimized || rows <= 0 || rows >= 255 || cols < 128 || cols % 64 != 0 || cols / 8 > 255) {
    return unknown;
  }
  const ReuseByteRows bytes{0, static_cast<uint64_t>(rows), static_cast<uint64_t>(cols) * 4, 256};
  return OperandFootprint{{std::nullopt, bytes, bytes}, "proved_row_max_scratch_rows"};
}

std::optional<OperandFootprint> FootprintAnalysis::DescribeSpecialOperandFootprint(
    const CallPtr& call, const Operand& operand, const VarPtr& result, std::optional<PipeType> pipe) {
  const auto* target = backend_->GetExtension<backend::AscendTargetSpec>();
  if (buffer_ir_selected_ || !target || target->toolchain.pto_target_arch != "a2a3" || pipe != PipeType::V ||
      !call) {
    return std::nullopt;
  }
  if (IsOp(call, "tile.fillpad") && operand.index == 0 && std::string_view(operand.position) == "argument") {
    return DescribeFillpadSource(call, operand, result);
  }
  if (IsOp(call, "tile.gather_mask") && operand.index == 0 &&
      std::string_view(operand.position) == "result") {
    return DescribeAlternatingGatherResult(call, operand, result);
  }
  if (IsOp(call, "tile.row_max") && operand.index == 1 && std::string_view(operand.position) == "argument") {
    return DescribeRowMaxScratch(call, operand, result);
  }
  return std::nullopt;
}

// A reshape can hide the pitch of a slice. Trace only byte-preserving
// relabels, then prove the original window contiguous in its root. This
// proof does not depend on the operation that produced the stored value.
std::optional<ByteSpan> FootprintAnalysis::ContiguousStoreWindow(const VarPtr& source,
                                                                 size_t interval) const {
  const auto& allocation = plan_.intervals.at(interval);
  VarPtr value = source;
  std::optional<uint64_t> extent;
  // Bound view-chain work per query, independently of allocation count.
  for (size_t depth = 0; value && depth < kDirectionalControlDepthLimit; ++depth) {
    const auto tile = As<TileType>(value->GetType());
    if (!tile || !tile->memref_ || !IsByteAddressableUnpacked(tile->dtype_) ||
        !IsOrdinaryVecFootprintLayout(tile) || !IsFullyValidTile(tile))
      return {};
    const auto shape = GetStaticRectangle(tile->shape_);
    const auto ref = GetDefinedMemRef(tile);
    if (!shape || (*shape)[0] <= 0 || (*shape)[1] <= 0 || ref->slot_index_ || ref->slot_count_ != 1 ||
        ref->is_pinned_ || static_cast<uint64_t>((*shape)[1]) > allocation.size / tile->dtype_.GetByte())
      return {};
    const uint64_t pitch = (*shape)[1] * tile->dtype_.GetByte();
    if (pitch % kVecBlockBytes || static_cast<uint64_t>((*shape)[0]) > allocation.size / pitch) return {};
    const uint64_t bytes = pitch * (*shape)[0];
    if (extent && *extent != bytes) return {};
    extent = bytes;
    const auto op = As<Call>(Views().DefinitionOf(value));
    if (!IsOp(op, "tile.reshape")) {
      if (value == allocation.variable && IsWholeDenseVecView(value, allocation.size, Views()) &&
          bytes == allocation.size)
        return ByteSpan{0, bytes};
      const auto window = ContiguousSlice(value, interval);
      if (!window || window->end - window->begin != bytes) return {};
      // A detached reshape descriptor cannot establish a nonzero origin.
      if (value != source && window->begin != 0) return {};
      return window;
    }
    if (op->args_.empty() || ConstantValue(ref->byte_offset_) != 0) return {};
    auto parent = AsVarLike(op->args_[0]);
    if (!SameAllocation(parent, value) || As<TileType>(parent->GetType())->dtype_ != tile->dtype_) return {};
    value = std::move(parent);
  }
  return {};
}

bool FootprintAnalysis::WholeAlignedLoad(const VarPtr& tile, uint64_t size) const {
  const auto t = As<TileType>(tile->GetType());
  if (!t || !t->memref_ || t->shape_.size() != 2 || t->memory_space_ != MemorySpace::Vec) return false;
  const auto ref = GetDefinedMemRef(t);
  if (ref->slot_index_ || ref->slot_count_ != 1 || ref->is_pinned_) return false;
  if (IsWholeDenseVecView(tile, size, Views())) return HasBlockAlignedRows(tile);
  // A column vector has one contiguous physical column, not N short rows.
  const auto layout = tile_view_semantics::GetEffectiveTileView(*t);
  const auto rows = ConstantValue(t->shape_[0]);
  return layout.blayout == TileLayout::col_major && layout.slayout == TileLayout::none_box &&
         layout.pad == PadValue::null && layout.compact == CompactMode::null && layout.stride.empty() &&
         (!layout.start_offset || ConstantValue(layout.start_offset) == 0) && !Views().IsWindow(tile) &&
         AreExprVectorsEqual(GetValidShape(t), t->shape_) && ConstantValue(t->shape_[1]) == 1 && rows &&
         *rows > 0 && IsByteAddressableUnpacked(t->dtype_) && size % kVecBlockBytes == 0 &&
         size / t->dtype_.GetByte() == static_cast<uint64_t>(*rows) && ref->size_ == size &&
         ConstantValue(ref->byte_offset_) == 0;
}

std::optional<ByteSpan> FootprintAnalysis::ContiguousSlice(const VarPtr& value, size_t interval) const {
  const auto view = Views().Get(value);
  const auto tile = As<TileType>(value->GetType());
  const uint64_t bytes = plan_.intervals[interval].size;
  if (!view.window || !view.root || !view.offsets || !view.row_bytes || *view.row_bytes <= 0 ||
      !SameAllocation(value, view.root) || !IsWholeDenseVecView(view.root, bytes, Views()) ||
      tile->shape_.size() != 2 || !IsFullyValidTile(tile)) {
    return std::nullopt;
  }
  const auto layout = tile_view_semantics::GetEffectiveTileView(*tile);
  const auto root = As<TileType>(view.root->GetType());
  const auto rows = ConstantValue(tile->shape_[0]);
  const auto cols = ConstantValue(tile->shape_[1]);
  const auto root_rows = ConstantValue(root->shape_[0]);
  const auto root_cols = ConstantValue(root->shape_[1]);
  const auto [row, col] = *view.offsets;
  if (tile->dtype_ != root->dtype_ || layout.blayout != TileLayout::row_major ||
      layout.slayout != TileLayout::none_box || layout.pad != PadValue::null ||
      layout.compact != CompactMode::null ||
      (layout.start_offset && ConstantValue(layout.start_offset) != 0) || !layout.stride.empty() || !rows ||
      !cols || !root_rows || !root_cols || *rows <= 0 || *cols <= 0 || row > *root_rows ||
      *rows > *root_rows - row || col > *root_cols || *cols > *root_cols - col ||
      (*rows > 1 && *cols != *root_cols)) {
    return std::nullopt;
  }
  // The bounds above and the root's checked physical size bound the products.
  const uint64_t row_bytes = *view.row_bytes;
  const uint64_t width = static_cast<uint64_t>(*cols) * tile->dtype_.GetByte();
  const auto root_offset = RootRelativeOffset(0, row, row_bytes, col, tile->dtype_.GetByte());
  if (!root_offset) return std::nullopt;
  const uint64_t offset = *root_offset;
  const uint64_t size = static_cast<uint64_t>(*rows) * width;
  const auto reference = GetDefinedMemRef(tile);
  const auto stored_offset = ConstantValue(reference->byte_offset_);
  // A logical slice can carry the allocation MemRef unchanged. If the
  // MemRef already carries the slice offset, use the root-relative value once.
  if (offset > bytes || size > bytes - offset || offset % kVecBlockBytes != 0 ||
      width % kVecBlockBytes != 0 || !stored_offset || *stored_offset < 0 ||
      (*stored_offset != 0 && static_cast<uint64_t>(*stored_offset) != offset) ||
      reference->slot_count_ != 1 || reference->slot_index_) {
    return std::nullopt;
  }
  return ByteSpan{offset, offset + size};
}

std::optional<ByteSpan> FootprintAnalysis::ScalarLane(const CallPtr& call, const Operand& operand) {
  if (buffer_ir_selected_ || !call || !backend_->GetExtension<backend::AscendTargetSpec>() ||
      operand.index != 0 || (!IsOp(call, "tile.read") && !IsOp(call, "tile.write")) ||
      call->args_.size() != (IsOp(call, "tile.read") ? 2U : 3U) ||
      !IsWholeDenseVecView(operand.value, plan_.intervals[operand.interval].size, Views())) {
    return std::nullopt;
  }
  const auto indices = As<MakeTuple>(call->args_[1]);
  if (!indices || indices->elements_.size() != 2) return std::nullopt;
  const auto tile = As<TileType>(operand.value->GetType());
  const auto row = ConstantValue(indices->elements_[0]);
  const auto col = ConstantValue(indices->elements_[1]);
  const auto rows = ConstantValue(tile->shape_[0]);
  const auto cols = ConstantValue(tile->shape_[1]);
  if (!row || !col || !rows || !cols || *row < 0 || *row >= *rows || *col < 0 || *col >= *cols) {
    return std::nullopt;
  }
  const uint64_t width = tile->dtype_.GetByte();
  const uint64_t offset = (static_cast<uint64_t>(*row) * *cols + *col) * width;
  return ByteSpan{offset, offset + width};
}

std::optional<VectorOperandProof> FootprintAnalysis::ProveVectorOperandRoles(const CallPtr& call,
                                                                             const VarPtr& result,
                                                                             std::optional<PipeType> pipe) {
  const bool broadcast = IsOp(call, "tile.col_expand");
  if (!broadcast && !IsOp(call, "tile.gather_mask")) return std::nullopt;
  // Neither unary form has a Buffer recipe. The similarly named binary
  // broadcast and indexed gather lower to different, multi-input ops.
  if (!UsesDenseVectorOperandContract() || pipe != PipeType::V ||
      call->args_.size() != (broadcast ? 2U : 1U) || !result) {
    return std::nullopt;
  }

  const size_t payload_index = broadcast ? 1 : 0;
  const auto source = AsVarLike(call->args_[payload_index]);
  const auto src = source ? As<TileType>(source->GetType()) : nullptr;
  const auto dst = As<TileType>(result->GetType());
  if (!src || !dst || src->memory_space_ != MemorySpace::Vec || dst->memory_space_ != MemorySpace::Vec ||
      src->shape_.size() != 2 || dst->shape_.size() != 2 || !IsByteAddressableUnpacked(src->dtype_)) {
    return std::nullopt;
  }
  if (broadcast) {
    // The Tile emitter passes only arg 1 to TCOLEXPAND. Arg 0 supplies
    // the shape and validity from which the result descriptor was inferred.
    const auto shape = As<TileType>(call->args_[0]->GetType());
    if (!call->kwargs_.empty() || !shape || shape->memory_space_ != MemorySpace::Vec) return std::nullopt;
    VectorOperandProof proof{payload_index};
    const auto valid = GetValidShape(dst);
    if (IsFullVectorBlockView(source) && src->dtype_ == dst->dtype_ && ConstantValue(src->shape_[0]) == 1 &&
        AreExprsEqual(src->shape_[1], dst->shape_[1]) && valid.size() == 2 &&
        ConstantValue(valid[0]).value_or(0) > 0 && AreExprsEqual(src->shape_[1], valid[1]) &&
        (src->dtype_.GetByte() == 1 || src->dtype_.GetByte() == 2 || src->dtype_.GetByte() == 4)) {
      proof.payload_coverage = PayloadCoverage::Whole;
      proof.whole_result = AreExprVectorsEqual(shape->shape_, dst->shape_) &&
                           AreExprVectorsEqual(GetValidShape(shape), GetValidShape(dst)) &&
                           !SameAllocation(source, result) && IsFullVectorBlockView(result);
    }
    return proof;
  }

  // Exactly the row-axis TGATHER mask overload: the pattern is an
  // instruction attribute. There are no index or scratch operands.
  const auto pattern = GatherMaskPattern(call, src, dst);
  if (!pattern) return std::nullopt;
  VectorOperandProof proof{payload_index};
  if (!IsFullVectorBlockView(source)) return proof;

  // A2/A3 VREDUCEv2 consumes source rows in whole blocks and compacts
  // the selected lanes into a dense destination. Keep the source as an
  // upper bound because the selected lanes are not its physical access map.
  constexpr int64_t kMaxRepeatField = 255;
  const auto rows = ConstantValue(src->shape_[0]);
  const auto cols = ConstantValue(src->shape_[1]);
  const auto pitch = Views().Get(source).row_bytes;
  if (!rows || !cols || !pitch || *rows > kMaxRepeatField || *pitch / kVecBlockBytes > kMaxRepeatField) {
    return proof;
  }
  proof.payload_coverage = PayloadCoverage::Bounded;
  const int64_t stride = *pattern == 7 ? 1 : (*pattern <= 2 ? 2 : 4);
  proof.whole_result = *cols % stride == 0 && ConstantValue(dst->shape_[0]) == *rows &&
                       ConstantValue(dst->shape_[1]) == *cols / stride && !SameAllocation(source, result) &&
                       IsFullVectorBlockView(result);
  return proof;
}

bool FootprintAnalysis::HasDenseVecProvenance(VarPtr value, uint64_t bytes) {
  // Reshape and reinterpret are metadata-only relabels in Tile lowering.
  // Check both ends, the materialized identity and the byte order at each
  // step before treating a relabeled MemRef as a dense allocation.
  std::vector<const Var*> inspected;
  bool proved = false;
  while (value) {
    if (const auto known = dense_vec_provenance_.find(value.get()); known != dense_vec_provenance_.end()) {
      proved = known->second;
      break;
    }
    // Each link has the same allocation base, so the requested byte count
    // is fixed for a value. Cache the walk even if it reaches a bad view.
    inspected.push_back(value.get());
    if (!IsWholeDenseVecView(value, bytes, Views())) break;
    const auto definition = Views().DefinitionOf(value);
    if (!definition) break;
    VarPtr parent = AsVarLike(definition);
    if (!parent) {
      const auto call = As<Call>(definition);
      if (!call || !call->op_) break;
      const bool reinterpret = IsOp(call, "tile.reinterpret_view");
      if (!IsOp(call, "tile.reshape") && !reinterpret && !IsOp(call, "tile.set_validshape")) {
        // Originating executable writes are validated independently by
        // the allocation frontier. Opaque aliases cannot establish pitch.
        if (std::any_of(call->args_.begin(), call->args_.end(),
                        [&](const ExprPtr& arg) { return SameAllocation(value, AsVarLike(arg)); })) {
          break;
        }
        proved = ResolveAccessEvidence(call, {value}) == ExecutionMemoryAccessEvidence::Functional;
        // A vector result can be dense even when the registry cannot
        // classify every input. Reuse the production proof, including its
        // target, validity and source-layout checks, once per origin.
        if (!proved && (IsOp(call, "tile.col_expand") || IsOp(call, "tile.gather_mask"))) {
          const auto roles = ProveVectorOperandRoles(call, value, backend_->TryInferPipe(call));
          proved = roles && roles->whole_result;
        }
        break;
      }
      if (call->args_.empty()) break;
      parent = AsVarLike(call->args_[0]);
      const auto parent_tile = parent ? As<TileType>(parent->GetType()) : nullptr;
      if (!parent_tile || (!reinterpret && parent_tile->dtype_ != As<TileType>(value->GetType())->dtype_)) {
        break;
      }
    }
    if (!SameAllocation(value, parent)) break;
    value = std::move(parent);
  }
  for (const Var* item : inspected) dense_vec_provenance_.emplace(item, proved);
  return proved;
}

ExplicitStoreAccess FootprintAnalysis::DescribeExplicitStore(const CallPtr& call, const Operand& operand,
                                                             std::optional<PipeType> pipe) {
  if (!IsOrdinaryStoreControl(call)) {
    return {ExplicitStoreStatus::FixpipeControl};
  }
  if (GetIntKwarg(call->kwargs_, "atomic", 0) != 0) return {ExplicitStoreStatus::AtomicStore};
  if (buffer_ir_selected_ || pipe != PipeType::MTE3) return {ExplicitStoreStatus::UnsupportedStoreRoute};

  const auto source = As<TileType>(operand.value->GetType());
  const auto destination = AsTensorTypeLike(call->args_[2]->GetType());
  if (!AsVarLike(call->args_[2]) || !IsOrdinaryNdTensor(destination)) {
    return {ExplicitStoreStatus::NonDenseNdDestination};
  }
  if (source->dtype_ != destination->dtype_ || !IsByteAddressableUnpacked(source->dtype_)) {
    return {ExplicitStoreStatus::PackedOrMismatchedDtype};
  }
  const auto partition = As<MakeTuple>(call->args_[3]);
  const auto offsets = As<MakeTuple>(call->args_[1]);
  const size_t rank = destination->shape_.size();
  // The Tile emitter uses the explicit partition only for a rank-N GM
  // tensor. Its row order is the dense flattening of the leading axes.
  if (rank <= 2 || !partition || !offsets || partition->elements_.size() != rank ||
      offsets->elements_.size() != rank || source->shape_.size() != 2) {
    return {ExplicitStoreStatus::UnsupportedPartitionSignature};
  }
  if (!IsFullyValidTile(source)) return {ExplicitStoreStatus::PartialOrDynamicValidity};
  for (size_t axis = 0; axis < rank; ++axis) {
    const auto size = ConstantValue(partition->elements_[axis]);
    if (!size || *size <= 0) return {ExplicitStoreStatus::NonStaticPartition};
    const auto parent = ConstantValue(destination->shape_[axis]);
    const auto offset = ConstantValue(offsets->elements_[axis]);
    if ((parent && *size > *parent) || (offset && (*offset < 0 || (parent && *offset > *parent - *size)))) {
      return {ExplicitStoreStatus::PartitionOutOfBounds};
    }
  }
  if (!MatchesFlattenedNdShape(partition->elements_, source->shape_)) {
    return {ExplicitStoreStatus::PartitionShapeMismatch};
  }
  Views();
  if (!HasDenseVecProvenance(operand.value, plan_.intervals[operand.interval].size)) {
    return {ExplicitStoreStatus::UnprovedDenseVecProvenance};
  }
  if (!HasBlockAlignedRows(operand.value)) return {ExplicitStoreStatus::UnalignedDmaRows};
  return {ExplicitStoreStatus::ProvedWholeContiguousNdStore, plan_.intervals[operand.interval].size};
}

bool FootprintAnalysis::IsProvablyWholeAssemble(const CallPtr& call, const std::vector<VarPtr>& results) {
  if (!IsOp(call, "tile.assemble") || call->args_.size() != 3 || results.size() != 1) return false;

  const VarPtr target_var = AsVarLike(call->args_[0]);
  const VarPtr source_var = AsVarLike(call->args_[1]);
  const VarPtr& result_var = results.front();
  const auto target = target_var ? As<TileType>(target_var->GetType()) : nullptr;
  const auto source = source_var ? As<TileType>(source_var->GetType()) : nullptr;
  const auto result = result_var ? As<TileType>(result_var->GetType()) : nullptr;
  if (!target || !source || !result || !target->memref_ || !source->memref_ || !result->memref_) {
    return false;
  }
  if (!AreExprVectorsEqual(target->shape_, source->shape_) ||
      !AreExprVectorsEqual(target->shape_, result->shape_)) {
    return false;
  }
  if (!IsFullyValidTile(target) || !IsFullyValidTile(source) || !IsFullyValidTile(result)) return false;
  if (!IsZeroOffsetTuple(call->args_[2], target->shape_.size())) return false;
  return SameAllocation(target_var, result_var);
}

bool FootprintAnalysis::IsProvablyBoundScaleExtract(const CallPtr& call, const std::vector<VarPtr>& results) {
  if (!IsOp(call, "tile.extract_into") || call->args_.size() != 4 || results.size() != 1) {
    return false;
  }
  const auto dst_var = AsVarLike(call->args_[0]);
  const auto dst = dst_var ? As<TileType>(dst_var->GetType()) : nullptr;
  // The pre-existing MX path writes an address-bound scale handle and
  // returns that storage. A general caller-owned L0 window is not evidence
  // of a whole-allocation transfer, so do not promote it.
  return dst &&
         (dst->memory_space_ == MemorySpace::LeftScale || dst->memory_space_ == MemorySpace::RightScale) &&
         SameAllocation(dst_var, results.front());
}

ExecutionMemoryAccessEvidence FootprintAnalysis::ResolveAccessEvidence(const CallPtr& call,
                                                                       const std::vector<VarPtr>& results) {
  const auto& registry = OpRegistry::GetInstance();
  if (!registry.IsRegistered(call->op_->name_)) return ExecutionMemoryAccessEvidence::Unknown;

  const ExecutionMemoryAccessEvidence registered =
      registry.GetEntry(call->op_->name_).GetExecutionMemoryAccessEvidence();
  if (registered != ExecutionMemoryAccessEvidence::Unknown) return registered;

  // Destination-passing and subrange operations remain Unknown by default.
  // These cases are promoted locally only when their operands prove an
  // exact whole-window access.
  if (IsProvablyWholeStore(call) || IsProvablyWholeAssemble(call, results) ||
      IsProvablyBoundScaleExtract(call, results)) {
    return ExecutionMemoryAccessEvidence::Functional;
  }
  return ExecutionMemoryAccessEvidence::Unknown;
}

}  // namespace pypto::ir::dsa_adapter::reuse_access
