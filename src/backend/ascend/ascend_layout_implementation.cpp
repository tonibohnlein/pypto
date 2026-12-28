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

#include "src/backend/ascend/ascend_layout_implementation.h"

#include <algorithm>
#include <any>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "pypto/backend/ascend/ascend_buffer_ir_spec.h"
#include "pypto/backend/ascend/ascend_cast_spec.h"
#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/buffer_type_support.h"
#include "pypto/ir/cast_saturation.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/type_inference.h"
#include "src/backend/ascend/layout_pointwise.h"
#include "src/backend/ascend/ordinary_column_broadcast.h"
#include "src/backend/ascend/ordinary_pointwise.h"
#include "src/backend/ascend/pto_ops_internal.h"
#include "src/backend/ascend/vec_nz_geometry.h"
#include "src/ir/transforms/utils/layout/analysis.h"
#include "src/ir/transforms/utils/layout/operation_evidence.h"

namespace pypto::backend {
namespace {

namespace view = ir::tile_view_semantics;
namespace la = ir::layout_analysis;
using ir::As;
using ir::IsOp;
using ir::MemorySpace;
using layout::OperationDescription;
using layout::OperationFacts;
using layout::Representation;

bool OrdinaryTensor(const ir::ExprPtr& value) {
  const auto tensor = As<ir::TensorType>(value->GetType());
  return tensor && (!tensor->tensor_view_ || tensor->tensor_view_->layout == ir::TensorLayout::ND ||
                    tensor->tensor_view_->layout == ir::TensorLayout::DN);
}

bool PlainAddressing(const Representation& layout, bool allow_pad = false) {
  return layout.pitch_bytes == 0 && layout.compact == ir::CompactMode::null &&
         (allow_pad || layout.pad == ir::PadValue::null);
}

bool FlatVec(const Representation& layout, bool allow_pad = false) {
  return layout.space == MemorySpace::Vec && layout.block == ir::TileLayout::row_major &&
         layout.scatter == ir::TileLayout::none_box && PlainAddressing(layout, allow_pad);
}

std::optional<view::BoxedTileAlignment> FullBox(const layout::TensorFacts& facts, const ir::TileView& view,
                                                bool allow_pad = false) {
  const auto box = ir::tile_view_semantics::GetBoxedTileAlignment(view, facts.dtype);
  if (!box || !PlainAddressing(facts.declared, allow_pad) || facts.valid != facts.shape ||
      facts.shape[0] % box->rows != 0 || facts.shape[1] % box->cols != 0) {
    return std::nullopt;
  }
  return box;
}

bool OrdinaryLocalMove(const ir::TileType& source, const ir::TileType& target,
                       const layout::TensorFacts& input, const layout::TensorFacts& output) {
  const auto target_view = view::GetEffectiveTileView(target);
  if (input.declared.space == MemorySpace::Mat) {
    // The native Mat-to-L0 move copies complete boxes. An unchanged pad
    // descriptor adds no workspace or additional data movement.
    const auto source_view = view::GetEffectiveTileView(source);
    return (output.declared.space == MemorySpace::Left || output.declared.space == MemorySpace::Right) &&
           source_view.pad == target_view.pad && FullBox(input, source_view, true) &&
           FullBox(output, target_view, true);
  }
  if (!FullBox(output, target_view)) return false;
  const auto nz = view::GetImplicitTileView(target.shape_, MemorySpace::Mat);
  return FlatVec(input.declared) && input.valid == input.shape && output.declared.space == MemorySpace::Vec &&
         target_view.blayout == nz.blayout && target_view.slayout == nz.slayout &&
         target_view.fractal == nz.fractal;
}

using ir::PointwiseSiteAccess;

bool OrdinaryPointwise(const BackendTileLayoutSpec* rules, const OperationFacts& facts,
                       const PointwiseSiteAccess& access) {
  if (!facts.output || !FlatVec(facts.output->declared) ||
      (rules && (rules->output_layout != facts.output->declared.block ||
                 rules->input_layouts.size() != facts.inputs.size()))) {
    return false;
  }
  if (access.inputs.size() != facts.inputs.size()) return false;
  for (size_t i = 0; i < facts.inputs.size(); ++i) {
    if (!access.inputs[i]) continue;
    const auto& input = facts.inputs[i].tensor;
    const bool coefficient = access.inputs[i] == ir::kRowCoefficient;
    const bool native =
        input && (coefficient ? input->declared.space == MemorySpace::Vec &&
                                    input->declared.block == ir::TileLayout::col_major &&
                                    input->declared.scatter == ir::TileLayout::none_box &&
                                    PlainAddressing(input->declared) && !facts.context.aligns_cast_vectors
                              : FlatVec(input->declared));
    if (!native || (rules ? rules->input_layouts[i] != input->declared.block : !input->fresh)) {
      // Layout-aware column expand can materialize subviews in codegen.
      // Restrict this proof to operands already in their own Tile storage.
      return false;
    }
  }
  return true;
}

bool OrdinaryVecLoadDma(const Backend& backend, AscendPtoTarget target, const ir::CallPtr& call,
                        DataType dtype, uint64_t rows, uint64_t cols, bool retained) {
  const auto src = As<ir::TensorType>(call->args_[0]->GetType());
  if (!src || src->shape_.size() != 2 || src->dtype_ != dtype || dtype.IsPackedFp4()) return false;
  const auto pitch = As<ir::ConstInt>(src->shape_[1]);
  const auto dtype_bytes = dtype.GetByte();
  // Prove the ordinary aligned ND-to-ND DMA: source-window coverage comes
  // from analysis, and the hardware burst reads and writes whole 32B blocks.
  const auto offset = As<ir::MakeTuple>(call->args_[1]);
  const auto col_offset =
      offset && offset->elements_.size() == 2 ? As<ir::ConstInt>(offset->elements_[1]) : nullptr;
  constexpr uint64_t kDmaBlock = 32;
  const auto ub_bytes = backend.GetMemSize(MemorySpace::Vec);
  if ((!retained && (!pitch || !col_offset)) || !dtype_bytes || dtype_bytes > 8 || dtype.GetBit() < 8 ||
      !rows || cols > ub_bytes / dtype_bytes / rows || cols % (kDmaBlock / dtype_bytes) ||
      (pitch && (pitch->value_ <= 0 || pitch->value_ % (kDmaBlock / dtype_bytes))) ||
      (col_offset && (col_offset->value_ < 0 || col_offset->value_ % (kDmaBlock / dtype_bytes)))) {
    return false;
  }
  // PTO-ISA TLoadGm2ubNd2nd checks A2/A3 rows <4096 and passes the
  // GM gap as uint32 on the native path. A5 TLoadVecAxisSwapImpl takes
  // uint32 byte lengths and LoadOpL2Base uses a 40-bit source stride.
  // A retained A5 load leaves runtime source addressing unchanged. Only
  // its full, block-aligned destination is used as producer evidence here.
  const auto source_pitch = pitch ? static_cast<uint64_t>(pitch->value_) : 0;
  if (target == AscendPtoTarget::kA2A3) {
    if (rows >= 4096 || source_pitch < cols ||
        source_pitch - cols > std::numeric_limits<uint32_t>::max() / dtype_bytes) {
      return false;
    }
  } else if (source_pitch > ((1ULL << 40) - 1) / dtype_bytes) {
    return false;
  }
  if (!src->tensor_view_) return true;
  const auto& view = *src->tensor_view_;
  return view.layout == ir::TensorLayout::ND &&
         (view.stride.empty() ||
          ir::ValidExtentsEqual(view.stride, {src->shape_[1], ir::MakeIndexConst(1, call->span_)}));
}

bool ProvesOrdinaryVecLoad(const Backend& backend, const ir::CallPtr& call, const ir::TileTypePtr& tile,
                           const OperationFacts& facts) {
  const auto& result = *facts.output;
  const auto* target = backend.GetExtension<AscendTargetSpec>();
  if (!target) return false;
  const bool retained = target->target == AscendPtoTarget::kA5 && facts.retained_load_initialized;
  if (target->target == AscendPtoTarget::kA5 && (facts.load_initialized || retained) && result.fresh &&
      !facts.context.aligns_cast_vectors && IsDenseRowCoefficient(tile) && result.valid[1] == 1 &&
      result.valid[0] <= result.shape[0]) {
    // Native DN TLOAD uses one burst along the rows for a single column.
    // A cast elsewhere can pad this vector's pitch in InitMemRef.
    const auto gm = As<ir::TensorType>(call->args_[0]->GetType());
    const auto offset = As<ir::MakeTuple>(call->args_[1]);
    const auto row =
        offset && offset->elements_.size() == 2 ? As<ir::ConstInt>(offset->elements_[0]) : nullptr;
    const auto bytes = result.dtype.GetByte();
    if (gm && gm->dtype_ == result.dtype && gm->shape_.size() == 2 && ir::IsConstValue(gm->shape_[1], 1) &&
        row && row->value_ >= 0 && ir::IsConstValue(offset->elements_[1], 0) && bytes != 0 && bytes <= 4 &&
        result.valid[0] > 0 && result.valid[0] % (32 / bytes) == 0 &&
        static_cast<uint64_t>(row->value_) % (32 / bytes) == 0 &&
        result.shape[0] <= backend.GetMemSize(MemorySpace::Vec) / bytes) {
      return !gm->tensor_view_ ||
             (gm->tensor_view_->layout == ir::TensorLayout::DN &&
              (gm->tensor_view_->stride.empty() ||
               ir::ValidExtentsEqual(gm->tensor_view_->stride,
                                     {ir::MakeIndexConst(1, call->span_), gm->shape_[0]})));
    }
    return false;
  }
  return (facts.load_initialized || retained) && result.fresh && tile && !tile->memref_ &&
         FlatVec(result.declared) && result.shape == result.valid &&
         OrdinaryVecLoadDma(backend, target->target, call, result.dtype, result.shape[0], result.shape[1],
                            retained);
}

bool ProvesRetainedPanelLoad(const Backend& backend, const ir::CallPtr& call, const ir::TileTypePtr& tile,
                             const OperationFacts& facts) {
  const auto* target = backend.GetExtension<AscendTargetSpec>();
  if (!target || target->target != AscendPtoTarget::kA5 || !tile || tile->memref_ ||
      tile->memory_space_ != MemorySpace::Vec || tile->shape_.size() != 2 ||
      (!facts.load_initialized && !facts.retained_load_initialized)) {
    return false;
  }
  const auto src = As<ir::TensorType>(call->args_[0]->GetType());
  const auto dst = view::GetEffectiveTileView(*tile);
  if (!src || src->shape_.size() != 2 || src->dtype_ != tile->dtype_ ||
      (src->tensor_view_ && src->tensor_view_->layout != ir::TensorLayout::ND) ||
      dst.blayout != ir::TileLayout::row_major || dst.slayout != ir::TileLayout::none_box ||
      dst.compact != ir::CompactMode::null || !dst.stride.empty() ||
      (dst.start_offset && !ir::IsConstValue(dst.start_offset, 0)) || dst.pad != ir::PadValue::null) {
    return false;
  }
  const auto box =
      view::GetBoxedTileAlignment(view::GetImplicitTileView(tile->shape_, MemorySpace::Mat), tile->dtype_);
  const auto rows = As<ir::ConstInt>(tile->shape_[0]);
  const auto valid_columns = dst.valid_shape.size() == 2 ? As<ir::ConstInt>(dst.valid_shape[1]) : nullptr;
  const auto bytes = ir::utils::StaticPhysicalAllocationBytes(tile, MemorySpace::Vec, backend);
  // The ordinary A5 ND load issues the original masked rectangle. Its fixed
  // panel pitch bounds the destination independently of the runtime row mask.
  return box && rows && rows->value_ > 0 && rows->value_ <= std::numeric_limits<uint16_t>::max() &&
         ir::IsConstValue(tile->shape_[1], box->cols) && valid_columns && valid_columns->value_ >= 0 &&
         valid_columns->value_ <= box->cols && bytes && *bytes <= backend.GetMemSize(MemorySpace::Vec);
}

bool OrdinaryMatLoad(const Backend& backend, const ir::CallPtr& call, const ir::TileTypePtr& tile,
                     const OperationFacts& facts) {
  const auto* target = backend.GetExtension<AscendTargetSpec>();
  const auto& output = *facts.output;
  if (!target || target->target != AscendPtoTarget::kA5 ||
      (!facts.load_initialized && !facts.retained_load_initialized) || !output.fresh || !tile ||
      tile->memref_ || !target->memory.SupportsNzDmaDataType(output.dtype) || output.dtype.GetByte() > 4 ||
      output.declared.space != MemorySpace::Mat || output.shape[0] <= 1) {
    return false;
  }

  // TLoadCube's direct rectangle must use the native orientation for
  // its GM pitch. Extend ordinary evidence only to whole destination boxes.
  const auto* window = facts.access ? std::get_if<ir::LoadSiteAccess>(&*facts.access) : nullptr;
  if (!window) return false;
  const bool dn = window->layout == ir::TensorLayout::DN;
  auto expected = view::GetImplicitTileView(tile->shape_, MemorySpace::Mat);
  if (dn) std::swap(expected.blayout, expected.slayout);
  const auto dst = view::GetEffectiveTileView(*tile);
  if (dst != expected || !FullBox(output, dst)) return false;
  const auto src = As<ir::TensorType>(call->args_[window->source_slot]->GetType());
  if (!src || src->dtype_ != output.dtype) return false;
  constexpr uint64_t kMaxRows = 16384;  // TLoadCubeCheck's L1 row limit.
  constexpr uint64_t kMaxElements = 512 * 1024;
  constexpr uint64_t kMaxSrcStride = (1ULL << 40) - 1;
  constexpr uint64_t kMaxDstWidth = std::numeric_limits<uint32_t>::max();
  const auto bytes_per_element = output.dtype.GetByte();
  const auto pitch_axis = dn ? 1 : 0;
  const auto stride = As<ir::ConstInt>(window->strides[pitch_axis]);
  if (!stride || stride->value_ <= 0 ||
      static_cast<uint64_t>(stride->value_) > kMaxSrcStride / bytes_per_element ||
      output.shape[0] > kMaxRows || output.shape[1] > kMaxDstWidth ||
      output.shape[1] > kMaxElements / output.shape[0]) {
    return false;
  }
  return ir::IsConstValue(window->strides[1 - pitch_axis], 1) &&
         ir::ProveValidExtentEqual(window->strides[pitch_axis], window->source_shape[1 - pitch_axis]) ==
             ir::ProofResult::kTrue;
}

bool OrdinarySelsWorkspace(const Backend& backend, const ir::CallPtr& call, const ir::TileTypePtr& tile,
                           const OperationFacts& facts) {
  const auto* entry = ir::LookupOpEntry(call->op_);
  if (!entry || call->args_.size() != 4 || facts.inputs.size() != 4 || !tile || tile->memref_ ||
      !facts.output || !facts.output->fresh || !FlatVec(facts.output->declared) ||
      entry->GetWorkspaceArgs().size() != 1) {
    return false;
  }
  const auto slot = *entry->GetWorkspaceArgs().begin();
  if (slot >= facts.inputs.size()) return false;
  const auto src = As<ir::TileType>(call->args_[1]->GetType());
  if (!src || src->shape_.size() != 2 || !facts.inputs[0].tensor || !facts.inputs[1].tensor ||
      !facts.inputs[0].tensor->fresh || !facts.inputs[1].tensor->fresh ||
      !FlatVec(facts.inputs[0].tensor->declared) || !FlatVec(facts.inputs[1].tensor->declared)) {
    return false;
  }
  const auto cols = As<ir::ConstInt>(src->shape_[1]);
  const auto plan = backend.PlanOpScratch(
      call->op_->name_,
      {src->dtype_, cols ? std::optional{cols->value_} : std::nullopt, std::nullopt, std::nullopt, src});
  if (!plan) return false;
  if (plan->status == OpScratchStatus::NotRequired) return true;
  if (plan->status != OpScratchStatus::Required || !plan->spec) return false;

  // This is the exact compiler-owned workspace form described by the planner.
  // Other legal caller-owned descriptors stay conservative. The already live
  // Tile accounts for these bytes once and the operation adds no allocation.
  const auto& scratch = facts.inputs[slot];
  if (!scratch.tensor || !scratch.tensor->fresh || !FlatVec(scratch.tensor->declared) ||
      !IsOp(scratch.definition, "tile.create") || call->args_[slot] == call->args_[0] ||
      call->args_[slot] == call->args_[1]) {
    return false;
  }
  const auto tmp = As<ir::TileType>(call->args_[slot]->GetType());
  const auto& geometry = *plan->spec;
  // InitMemRef may round singleton Vec tiles to a wider block when another
  // cast of the same width requires it. This workspace is already aligned to
  // a full block for every supported byte-addressable cast dtype.
  constexpr int64_t kMaxBlockElements = 32;
  return tmp && !tmp->memref_ && geometry.rows > 0 && geometry.cols > 0 &&
         geometry.cols % kMaxBlockElements == 0 && scratch.tensor->dtype == geometry.dtype &&
         scratch.tensor->valid == scratch.tensor->shape &&
         scratch.tensor->shape ==
             std::array{static_cast<uint64_t>(geometry.rows), static_cast<uint64_t>(geometry.cols)} &&
         ir::utils::StaticPhysicalAllocationBytes(tmp, MemorySpace::Vec, backend).has_value();
}

bool PlainVecTile(const ir::TileTypePtr& tile, bool allow_zero_offset = false) {
  if (!tile || tile->memory_space_ != MemorySpace::Vec || tile->shape_.empty() || tile->shape_.size() > 2 ||
      tile->dtype_.GetBit() < 8 || tile->dtype_.IsPackedFp4()) {
    return false;
  }
  const auto view = ir::tile_view_semantics::GetEffectiveTileView(*tile);
  return view.blayout == ir::TileLayout::row_major && view.slayout == ir::TileLayout::none_box &&
         view.pad == ir::PadValue::null && view.compact == ir::CompactMode::null && view.stride.empty() &&
         (!view.start_offset || (allow_zero_offset && ir::IsConstValue(view.start_offset, 0)));
}

layout::OrdinaryEvidence DescribeOrdinaryCast(const Backend& backend, const ir::CallPtr& call,
                                              const ir::TileTypePtr& tile, const OperationFacts& facts) {
  const auto* target = backend.GetExtension<AscendTargetSpec>();
  const auto* casts = backend.GetExtension<AscendCastSpec>();
  // Explicit tmp has its own storage and emission path. Row-quant allocation
  // can pad singleton Vec pitches based on other casts in the function.
  if (!target || !casts || call->args_.size() != 1 || !call->HasKwarg("target_type") ||
      facts.context.aligns_cast_vectors || !PlainVecTile(tile, true)) {
    return {};
  }
  const auto src = As<ir::TileType>(call->args_[0]->GetType());
  const auto dst = call->GetKwarg<DataType>("target_type");
  const auto mode = call->GetKwarg<int>("mode", -1);
  const auto saturation = ir::GetEmittedSaturationMode(call);
  // A regular row-major cast reaches TCVT without a layout repair. The
  // native pair table is required even when support checking finds an emitter.
  if (!PlainVecTile(src, true) || tile->dtype_ != dst ||
      !view::ShapeExprListsEquivalent(src->shape_, tile->shape_) ||
      !view::ShapeExprListsEquivalent(ir::GetValidShape(src), ir::GetValidShape(tile)) ||
      std::find(casts->edges.begin(), casts->edges.end(), std::pair{src->dtype_, dst}) ==
          casts->edges.end() ||
      mode < 0 || static_cast<size_t>(mode) >= pto_ops_detail::round_modes.size() ||
      !ir::IsValidSaturationMode(saturation) ||
      backend.CheckOpSupport(call).status != OpSupportStatus::Supported) {
    return {};
  }
  const auto bytes = ir::utils::StaticPhysicalAllocationBytes(tile, MemorySpace::Vec, backend);
  if (!bytes) return {};
  const auto scratch = backend.PlanOpScratch(
      call->op_->name_,
      {src->dtype_, std::nullopt, dst, saturation == static_cast<int>(ir::SaturationMode::kOn), src});
  if (scratch && scratch->status == OpScratchStatus::Unsupported) return {};
  const auto memory = scratch && scratch->status == OpScratchStatus::NotRequired ? layout::kNoExtraWorkspace
                                                                                 : layout::FixedSiteMemory{};
  // A5's ordinary FP16/FP32 conversions use the same valid-domain store
  // contract in both directions. Rounding and saturation stay on the original call.
  const bool floating_pair = (src->dtype_ == DataType::FP16 && dst == DataType::FP32) ||
                             (src->dtype_ == DataType::FP32 && dst == DataType::FP16);
  bool defines_result = false;
  if (target->target == AscendPtoTarget::kA5 && floating_pair && !src->memref_ && !tile->memref_ &&
      facts.access && std::holds_alternative<PointwiseSiteAccess>(*facts.access) && facts.output &&
      facts.output->fresh && facts.inputs.size() == 1 && facts.inputs[0].tensor &&
      facts.inputs[0].tensor->fresh) {
    // Both flattened and row-wise TCVT use 16-bit repeat counts. Bound even
    // the smaller FP32 register width without assuming a full final chunk.
    const auto [rows, columns] = facts.output->valid;
    constexpr uint64_t kMaxRows = std::numeric_limits<uint16_t>::max();
    constexpr uint64_t kMaxElements = kMaxRows * 64;
    constexpr auto kMaxOffset = std::numeric_limits<int32_t>::max();
    defines_result =
        rows <= kMaxRows &&
        (rows == 0 || (columns <= kMaxElements / rows && facts.output->shape[1] <= kMaxOffset / rows));
  }
  // On a target that can select Buffer IR, its native cast recipe also uses
  // just the existing FP16/FP32 buffers. Both paths preserve the footprint.
  return {{tile->memref_ ? std::nullopt : bytes}, memory, defines_result};
}

bool FullUnboundVecTile(const ir::TileTypePtr& tile) {
  if (!PlainVecTile(tile) || tile->memref_) return false;
  const auto descriptor = view::GetEffectiveTileView(*tile);
  const auto native = view::GetImplicitTileView(tile->shape_, MemorySpace::Vec);
  return descriptor.fractal == native.fractal && ir::ValidExtentsEqual(descriptor.valid_shape, tile->shape_);
}

std::optional<A5VectorCounts> CompleteRegisterCastWork(const ir::CallPtr& call, const ir::TileTypePtr& result,
                                                        const OperationFacts& facts,
                                                        const layout::OrdinaryEvidence& ordinary) {
  if (!ordinary.defines_valid_result || !ordinary.memory.workspace || ordinary.memory.workspace->bytes ||
      !facts.output || facts.output->shape != facts.output->valid || facts.inputs.size() != 1 ||
      !facts.inputs[0].tensor || facts.inputs[0].tensor->shape != facts.output->shape ||
      facts.inputs[0].tensor->valid != facts.output->shape ||
      !FullUnboundVecTile(As<ir::TileType>(call->args_[0]->GetType())) || !FullUnboundVecTile(result)) {
    return std::nullopt;
  }
  const auto [rows, columns] = facts.output->shape;
  constexpr uint64_t lanes = kA5VectorRegisterBytes / 4;  // the checked FP16/FP32 pair
  const A5PointwiseTraversal traversal{rows, columns / lanes, columns % lanes, lanes};
  const bool widening = result->dtype_ == DataType::FP32;
  if (!rows || !columns || !traversal.FitsNativeIssueBounds() || !A5CastReadWithinTile(traversal, widening)) {
    return std::nullopt;
  }
  return CountA5CastArithmetic(traversal, widening);
}

layout::OrdinaryEvidence DescribeOrdinaryRankOneLoad(const Backend& backend, const ir::CallPtr& call,
                                                     const ir::TileTypePtr& tile) {
  const auto* target = backend.GetExtension<AscendTargetSpec>();
  if (!target || target->target != AscendPtoTarget::kA5 || call->args_.size() != 4 ||
      !FullUnboundVecTile(tile) || !IsDenseBufferTransferDtype(tile->dtype_) ||
      call->GetKwarg<bool>("clamp", false)) {
    return {};
  }
  const auto source = As<ir::TensorType>(call->args_[0]->GetType());
  const auto offsets = As<ir::MakeTuple>(call->args_[1]);
  const auto shape = As<ir::MakeTuple>(call->args_[2]);
  const auto valid = As<ir::MakeTuple>(call->args_[3]);
  if (!source || !ir::AsVarLike(call->args_[0]) || source->shape_.size() != 1 ||
      source->dtype_ != tile->dtype_ || !offsets || offsets->elements_.size() != 1 || !shape || !valid ||
      !ir::ValidExtentsEqual(shape->elements_, tile->shape_) ||
      !ir::ValidExtentsEqual(valid->elements_, tile->shape_)) {
    return {};
  }
  const auto source_view = source->tensor_view_.value_or(ir::TensorView{});
  if (source_view.layout != ir::TensorLayout::ND || source_view.pad != ir::PadValue::null ||
      (!source_view.stride.empty() &&
       (source_view.stride.size() != 1 || !ir::IsConstValue(source_view.stride.front(), 1))) ||
      !ir::ValidExtentsEqual(ir::GetEffectiveTensorValidShape(*source), source->shape_) ||
      backend.CheckOpSupport(call).status != OpSupportStatus::Supported) {
    return {};
  }
  constexpr uint64_t kDmaBlockBytes = 32;
  const auto bytes = ir::utils::StaticPhysicalAllocationBytes(tile, MemorySpace::Vec, backend);
  // The rank-one partition offset only selects the source address. The
  // native ND TLOAD writes its one packed row into the existing Vec tile.
  if (!bytes || *bytes % kDmaBlockBytes || *bytes > backend.GetMemSize(MemorySpace::Vec)) {
    return {};
  }
  return {{bytes}, layout::kNoExtraWorkspace};
}

bool UsesDenseColumnReshape(const ir::CallPtr& call, const ir::TileTypePtr& result,
                            const OperationFacts& facts, const PointwiseSiteAccess& access) {
  const auto* instruction = access.scalar_op ? FindColumnInstruction(*access.scalar_op) : nullptr;
  if (!instruction || !IsOp(call, instruction->fused_op) || facts.context.aligns_cast_vectors ||
      call->args_.size() != 2 || facts.inputs.size() != 2 || !facts.output || !facts.output->fresh ||
      !facts.inputs[0].tensor || !facts.inputs[0].tensor->fresh || !facts.inputs[1].tensor ||
      !facts.inputs[1].aliases_owned_tile) {
    return false;
  }
  const auto reshape = facts.inputs[1].definition;
  if (!IsOp(reshape, "tile.reshape") || reshape->args_.size() != 2) return false;
  const auto matrix = As<ir::TileType>(call->args_[0]->GetType());
  const auto row = As<ir::TileType>(call->args_[1]->GetType());
  const auto original = As<ir::TileType>(reshape->args_[0]->GetType());
  // A complete [N] -> [1,N] metadata reshape carries the same flat row.
  // No operand takes the emitter's subview materialization path.
  return FullUnboundVecTile(matrix) && FullUnboundVecTile(row) && FullUnboundVecTile(original) &&
         FullUnboundVecTile(result) && original->shape_.size() == 1 && row->shape_.size() == 2 &&
         ir::IsConstValue(row->shape_[0], 1) &&
         ir::ProveValidExtentEqual(row->shape_[1], original->shape_[0]) == ir::ProofResult::kTrue &&
         row->dtype_ == original->dtype_;
}

bool IsDenseExtractBox(const ir::TileType& tile, const ir::TileView& layout) {
  if (tile.shape_.size() != 2 || layout.fractal != 512 || !layout.stride.empty() || layout.start_offset) {
    return false;
  }
  const auto box = view::GetBoxedTileAlignment(layout, tile.dtype_);
  const auto rows = As<ir::ConstInt>(tile.shape_[0]);
  const auto cols = As<ir::ConstInt>(tile.shape_[1]);
  return box && rows && cols && rows->value_ > 0 && cols->value_ > 0 && rows->value_ % box->rows == 0 &&
         cols->value_ % box->cols == 0;
}

layout::OrdinaryEvidence DescribeOrdinaryExtract(const Backend& backend, const ir::CallPtr& call,
                                                 const ir::TileTypePtr& tile) {
  if (!tile || tile->memref_ || !tile->memory_space_ || call->args_.size() != 4 ||
      call->HasKwarg("pre_quant") || call->GetKwarg<bool>("pre_relu", false) ||
      !IsCubeOperandDtype(tile->dtype_)) {
    return {};
  }
  const auto space = *tile->memory_space_;
  const auto source = As<ir::TileType>(call->args_[0]->GetType());
  if ((space != MemorySpace::Left && space != MemorySpace::Right) || !source ||
      source->memory_space_ != MemorySpace::Mat || source->dtype_ != tile->dtype_) {
    return {};
  }
  const auto src = view::GetEffectiveTileView(*source);
  const auto dst = view::GetEffectiveTileView(*tile);
  const auto dst_scatter = space == MemorySpace::Left ? ir::TileLayout::row_major : ir::TileLayout::col_major;
  if (!IsDenseExtractBox(*source, src) || !IsDenseExtractBox(*tile, dst) || src.blayout == src.slayout ||
      src.compact != ir::CompactMode::null || dst.compact == ir::CompactMode::row_plus_one ||
      dst.blayout != ir::TileLayout::row_major || dst.slayout != dst_scatter ||
      backend.CheckOpSupport(call).status != OpSupportStatus::Supported) {
    return {};
  }
  // The fresh destination is allocated from the same TileType that TEXTRACT
  // prints for its output, so no type-mismatch fallback allocation is needed.
  // Buffer lowering also writes that destination directly. Neither path
  // proves any additional access to the result.
  const auto bytes = ir::utils::StaticPhysicalAllocationBytes(tile, space, backend);
  return bytes ? layout::OrdinaryEvidence{{bytes}, layout::kNoExtraWorkspace, false, 0}
               : layout::OrdinaryEvidence{};
}

layout::OrdinaryEvidence DescribeOrdinaryReduction(const Backend& backend, const ir::CallPtr& call,
                                                   const ir::TileTypePtr& tile, const OperationFacts& facts,
                                                   const ir::ReductionSiteAccess& access) {
  const auto* target = backend.GetExtension<AscendTargetSpec>();
  const auto* implementation = backend.GetOpInfo(call->op_->name_);
  const auto* binding = implementation ? implementation->GetLoweringSpec<RowReductionBinding>() : nullptr;
  if (!binding || implementation->alias_rule_func || implementation->scratch_plan_func ||
      access.input != 0 || access.axis != 1 || access.scratch != 1 || call->args_.size() != 2 ||
      facts.inputs.size() != call->args_.size() || !target || target->target != AscendPtoTarget::kA5 ||
      !tile || tile->memref_ || !facts.output || !facts.output->fresh) {
    return {};
  }
  const auto& input = facts.inputs[access.input].tensor;
  const auto& scratch = facts.inputs[*access.scratch].tensor;
  const auto& output = *facts.output;
  if (!input || !scratch || !scratch->fresh || output.dtype != input->dtype ||
      call->args_[access.input] == call->args_[*access.scratch] ||
      facts.inputs[access.input].initialization == layout::OperandInitialization::Unproved ||
      !FlatVec(input->declared) || !FlatVec(scratch->declared) ||
      output.declared.space != MemorySpace::Vec || output.declared.block != ir::TileLayout::col_major ||
      output.declared.scatter != ir::TileLayout::none_box || !PlainAddressing(output.declared) ||
      input->valid != input->shape || scratch->valid != scratch->shape || output.valid != output.shape ||
      (input->dtype != DataType::FP16 &&
       (*binding != RowReductionBinding::Sum || input->dtype != DataType::FP32)) ||
      input->shape[access.axis] % (kA5VectorRegisterBytes / input->dtype.GetByte()) != 0 ||
      // The flat temporary and the reduced column need whole 32-byte blocks.
      scratch->shape[1] % (kA5NzBlockBytes / input->dtype.GetByte()) != 0 ||
      output.shape[0] % (kA5NzBlockBytes / input->dtype.GetByte()) != 0) {
    return {};
  }
  const auto src = As<ir::TileType>(call->args_[access.input]->GetType());
  const auto tmp = As<ir::TileType>(call->args_[*access.scratch]->GetType());
  const auto source_bytes = ir::utils::StaticPhysicalAllocationBytes(src, MemorySpace::Vec, backend);
  const auto scratch_bytes = ir::utils::StaticPhysicalAllocationBytes(tmp, MemorySpace::Vec, backend);
  const auto output_bytes = ir::utils::StaticPhysicalAllocationBytes(tile, MemorySpace::Vec, backend);
  if (!source_bytes || !scratch_bytes || !output_bytes || *scratch_bytes < *source_bytes ||
      *scratch_bytes > backend.GetMemSize(MemorySpace::Vec) ||
      backend.CheckOpSupport(call).status != OpSupportStatus::Supported) {
    return {};
  }
  // The scratch argument is already a tracked Tile read/write interval. The
  // native reduction uses that buffer and preserves the registered order.
  return {{output_bytes}, layout::kNoExtraWorkspace, true};
}

layout::OrdinaryEvidence DescribeOrdinaryContraction(const Backend& backend, const ir::CallPtr& call,
                                                     const ir::TileTypePtr& tile, const OperationFacts& facts,
                                                     const ir::ContractionSiteAccess& access) {
  const auto* implementation = backend.GetOpInfo(call->op_->name_);
  if (!implementation || !implementation->GetLoweringSpec<FreshMatmulBinding>() ||
      call->args_.size() != 2 || !call->kwargs_.empty() || !call->attrs_.empty() ||
      access.left != 0 || access.right != 1 || access.axes != std::array<size_t, 2>{1, 0} ||
      access.accumulator || access.bias || access.scales || access.init_condition || access.batched ||
      !tile || tile->memref_ || !facts.output || !facts.output->fresh || facts.context.has_split_aiv ||
      facts.context.split_axis || access.left >= facts.inputs.size() || access.right >= facts.inputs.size()) {
    return {};
  }
  const auto& lhs = facts.inputs[access.left].tensor;
  const auto& rhs = facts.inputs[access.right].tensor;
  const auto canonical_box = [](const layout::TensorFacts& tensor, const ir::TileTypePtr& type) {
    if (!type) return false;
    const auto layout = view::GetEffectiveTileView(*type);
    return layout == view::GetImplicitTileView(type->shape_, tensor.declared.space) &&
           FullBox(tensor, layout);
  };
  if (!lhs || !rhs || lhs->dtype != rhs->dtype ||
      facts.inputs[access.left].initialization == layout::OperandInitialization::Unproved ||
      facts.inputs[access.right].initialization == layout::OperandInitialization::Unproved ||
      (lhs->dtype != DataType::FP16 && lhs->dtype != DataType::BF16 && lhs->dtype != DataType::FP32) ||
      !canonical_box(*lhs, As<ir::TileType>(call->args_[access.left]->GetType())) ||
      !canonical_box(*rhs, As<ir::TileType>(call->args_[access.right]->GetType())) ||
      !canonical_box(*facts.output, tile) ||
      backend.CheckOpSupport(call).status != OpSupportStatus::Supported) {
    return {};
  }
  const auto bytes = ir::utils::StaticPhysicalAllocationBytes(tile, MemorySpace::Acc, backend);
  return bytes ? layout::OrdinaryEvidence{{bytes}, layout::kNoExtraWorkspace, true}
               : layout::OrdinaryEvidence{};
}

layout::OrdinaryEvidence DescribeOrdinaryMatmulAcc(const Backend& backend, const ir::CallPtr& call,
                                                   const ir::TileTypePtr& tile) {
  if (!tile || tile->memref_ || tile->memory_space_ != MemorySpace::Acc ||
      (call->args_.size() != 3 && call->args_.size() != 4)) {
    return {};
  }
  const auto acc = As<ir::TileType>(call->args_[0]->GetType());
  const auto left = As<ir::TileType>(call->args_[1]->GetType());
  const auto right = As<ir::TileType>(call->args_[2]->GetType());
  if (!acc || !left || !right || left->memory_space_ != MemorySpace::Left ||
      right->memory_space_ != MemorySpace::Right ||
      !ir::structural_equal(ir::CloneTypeWithoutMemRef(acc), ir::CloneTypeWithoutMemRef(tile)) ||
      backend.CheckOpSupport(call).status != OpSupportStatus::Supported) {
    return {};
  }
  // The accumulating and initializing forms share the registered Acc binding.
  // Keep that reuse in the storage graph without charging another allocation.
  return {{std::nullopt, false, 0}, layout::kNoExtraWorkspace};
}

bool OrdinaryLocalOp(const Backend& backend, const Backend::BackendOpInfo& info, const ir::CallPtr& call,
                     const ir::TileTypePtr& tile, const OperationFacts& facts) {
  if (info.scratch_plan_func) {
    return IsOp(call, "tile.sels") && OrdinarySelsWorkspace(backend, call, tile, facts);
  }
  if (IsOp(call, "tile.load")) {
    return facts.output && call->args_.size() == 4 &&
           ((facts.output->declared.space == MemorySpace::Vec && OrdinaryTensor(call->args_[0])) ||
            OrdinaryMatLoad(backend, call, tile, facts));
  }
  if (IsOp(call, "tile.full")) {
    // TEXPANDS writes the existing destination without a workspace tile.
    return facts.output && call->args_.size() == 2 && FlatVec(facts.output->declared);
  }
  if (IsOp(call, "tile.store")) {
    if (call->args_.size() != 3 || !OrdinaryTensor(call->args_[2]) ||
        !std::all_of(call->kwargs_.begin(), call->kwargs_.end(),
                     [](const auto& kwarg) { return kwarg.first == "cache"; })) {
      return false;
    }
    const auto& input_facts = facts.inputs[0].tensor;
    if (input_facts && input_facts->declared.space == MemorySpace::Acc) return true;
    // A flat Vec-to-ND store emits one direct TSTORE, including a
    // descriptor-masked window. Its input and GM dtype are unchanged.
    const auto input = As<ir::TileType>(call->args_[0]->GetType());
    if (!input || input->memory_space_ != MemorySpace::Vec || input->shape_.size() != 2) return false;
    const auto output = As<ir::TensorType>(call->args_[2]->GetType());
    const auto source_view = view::GetEffectiveTileView(*input);
    return source_view.blayout == ir::TileLayout::row_major &&
           source_view.slayout == ir::TileLayout::none_box && source_view.compact == ir::CompactMode::null &&
           source_view.stride.empty() && !source_view.start_offset && output->shape_.size() == 2 &&
           input->dtype_ == output->dtype_ &&
           (!output->tensor_view_ || output->tensor_view_->layout == ir::TensorLayout::ND);
  }
  if (IsOp(call, "tile.matmul")) {
    return facts.output && facts.output->declared.space == MemorySpace::Acc && facts.inputs.size() == 2 &&
           facts.inputs[0].tensor && facts.inputs[0].tensor->declared.space == MemorySpace::Left &&
           facts.inputs[1].tensor && facts.inputs[1].tensor->declared.space == MemorySpace::Right;
  }
  return false;
}

layout::Work RepackWork(const VecNzPack& pack, std::optional<size_t> argument,
                        const A5LayoutPricing& pricing) {
  const auto& geometry = pack.geometry;
  return {layout::WorkKind::Repack, argument,
          argument ? std::optional{geometry.representation} : std::nullopt, layout::Lowering::Explicit,
          PriceA5VecNzPack(pack, pricing.vector)};
}

std::optional<VecNzTransfer> DescribePush(const Backend& backend, const ir::ExprPtr& source,
                                          const ir::TileTypePtr& target, const ir::Span& span,
                                          bool allow_pad = false) {
  const auto push = ir::OpRegistry::GetInstance().Create("tile.tpush_to_aic", {source}, {{"split", 0}}, span);
  return DescribeA5VecNzTransfer(backend, push, target, allow_pad);
}

layout::Work TransferWork(std::optional<layout::Estimate> estimate,
                          layout::Lowering lowering = layout::Lowering::KeepOriginal) {
  return {layout::WorkKind::Transfer, std::nullopt, std::nullopt, lowering, estimate};
}

bool CanUseDirectFlatTransfer(const Backend& backend, const ir::CallPtr& call, const ir::TileTypePtr& receipt,
                              const OperationFacts& facts) {
  if (facts.inputs.size() != 1 || facts.inputs[0].initialization == layout::OperandInitialization::Unproved ||
      (!facts.inputs[0].full_padding && !(facts.inputs[0].independent_full_load &&
                                          CanReadA5DirectFlatLoad(backend, facts.inputs[0].definition)))) {
    return false;
  }
  const auto push = ir::OpRegistry::GetInstance().Create("tile.tpush_to_aic", {call->args_.front()},
                                                         {{"split", 0}}, call->span_);
  return CanA5TransferFlatPanel(backend, push, receipt);
}

bool ValidateRetainedTransfer(const Backend& backend, const AscendCrossCoreSpec& cross_core,
                              const ir::CallPtr& original, const ir::CallPtr& candidate,
                              const ir::VarPtr& result, const OperationFacts& facts) {
  if (!ir::IsOp(original, "tile.move") || original->args_.size() != 1 || !result ||
      ir::core_affinity::ClassifyMoveDirection(original) != ir::core_affinity::CVDirection::VECTOR_TO_CUBE ||
      facts.context.function_type != ir::FunctionType::InCore || facts.context.split_axis ||
      facts.context.has_split_aiv || original->HasAttr(kAttrDirectFlatTransfer) ||
      original->GetKwarg<int>("split", 0) != 0 || original->GetKwarg<int>("lane_stride", 0) != 0 ||
      !facts.access || !std::holds_alternative<ir::TransferSiteAccess>(*facts.access) || !candidate ||
      candidate->attrs_.empty()) {
    return false;
  }
  const auto& marker = candidate->attrs_.back();
  const auto* enabled = std::any_cast<bool>(&marker.second);
  if (marker.first != kAttrDirectFlatTransfer || !enabled || !*enabled) return false;
  const auto tile = As<ir::TileType>(result->GetType());
  if (!tile || !tile->memory_space_) return false;
  const auto transfer =
      BuildAscendCrossCoreTransferView(cross_core, *tile->memory_space_, view::GetEffectiveTileView(*tile));
  const auto receipt =
      std::make_shared<ir::TileType>(tile->shape_, tile->dtype_, std::nullopt, transfer, MemorySpace::Mat);
  return CanUseDirectFlatTransfer(backend, original, receipt, facts);
}

OperationDescription DescribeCrossing(const Backend& backend, const AscendCrossCoreSpec& cross_core,
                                      const ir::CallPtr& call, const ir::VarPtr& assigned,
                                      const ir::TileTypePtr& target, const OperationFacts& facts,
                                      const A5LayoutPricing& pricing, const A5OfferWorkRecorder& record) {
  if (facts.context.function_type != ir::FunctionType::InCore || facts.context.split_axis ||
      facts.context.has_split_aiv || !facts.inputs[0].definition ||
      ir::op_predicates::IsTPop(facts.inputs[0].definition)) {
    return {};
  }
  const auto& input = *facts.inputs[0].tensor;
  const auto& output = *facts.output;
  const bool defined_input = facts.inputs[0].initialization == layout::OperandInitialization::Defined;
  const bool full_padding = facts.inputs[0].full_padding && defined_input;
  if ((!input.fresh && !full_padding) || !output.fresh || input.declared.space != MemorySpace::Vec ||
      input.valid != input.shape || input.valid[1] == 0 ||
      input.valid[0] > std::numeric_limits<uint64_t>::max() / input.valid[1]) {
    return {};
  }
  const auto& from = input.declared;
  const auto& to = output.declared;
  const bool cube_move = to.space == MemorySpace::Left || to.space == MemorySpace::Right;
  const bool flat = FlatVec(from, full_padding);
  const bool unproved = facts.inputs[0].initialization == layout::OperandInitialization::Unproved;
  const bool fixed_geometry = !full_padding && call->GetKwarg<int>("split", 0) == 0 &&
                              call->GetKwarg<int>("lane_stride", 0) == 0 &&
                              !call->HasAttr(kAttrDirectFlatTransfer);
  if (!facts.configured_reader_query && unproved && (!cube_move || !flat || !fixed_geometry)) return {};
  if (to.space != MemorySpace::Mat && (!cube_move || !cross_core.requires_vto_c_fractal_adapt)) return {};
  const auto requested_view = view::GetEffectiveTileView(*target);
  const auto transfer_view = BuildAscendCrossCoreTransferView(cross_core, to.space, requested_view);
  if (!FullBox(output, transfer_view, full_padding) ||
      transfer_view.fractal != view::GetImplicitTileView(target->shape_, MemorySpace::Mat).fractal) {
    return {};
  }

  // Expansion drains V→C through a Mat FIFO. An authored Left/Right
  // result is then placed by a separate Cube move, with Right's native ZN
  // layout recovered by the same move deduction as ordinary lowering.
  layout::ResultStorage result{std::nullopt, true};
  auto mat = target;
  if (cube_move) {
    mat = std::make_shared<ir::TileType>(target->shape_, target->dtype_, std::nullopt, transfer_view,
                                         MemorySpace::Mat);
    const auto source = std::make_shared<ir::Var>("receipt", mat, call->span_);
    const auto move = ir::OpRegistry::GetInstance().Create("tile.move", {source},
                                                           {{"target_memory", to.space}}, call->span_);
    const auto expected = As<ir::TileType>(move->GetType());
    const auto bytes = ir::utils::StaticPhysicalAllocationBytes(target, to.space, backend);
    if (!expected || view::GetEffectiveTileView(*expected) != requested_view ||
        !FullBox(output, requested_view, full_padding) || !bytes ||
        backend.CheckOpSupport(move).status != OpSupportStatus::Supported) {
      return {};
    }
    result = {*bytes, false};
  } else if (transfer_view != requested_view) {
    return {};
  }

  if (!cross_core.requires_vto_c_fractal_adapt) {
    // Ordinary GM transport already fixes the input layout and result ownership.
    return flat ? OperationDescription{{result, layout::kNoExtraWorkspace}, {}} : OperationDescription{};
  }

  const auto work = [&](const VecNzTransfer& candidate) {
    auto transfer = TransferWork(PriceA5VecNzTransfer(candidate, pricing.fifo));
    // The final Cube move is kept by every implementation and has the same
    // cost. Only the Vec adapter and transport vary between candidates.
    if (cube_move) transfer.borrowed_receipt = MemorySpace::Mat;
    return transfer;
  };
  auto push_source = call->args_[0];
  std::optional<VecNzPack> pack;
  if (flat) {
    const auto adapter_type = MakeVecNzTile(mat, ir::CompactMode::null, full_padding);
    if (!adapter_type) return {};
    pack = DescribeA5VecNzPack(backend, MakeVecNzMove(push_source, adapter_type, call->span_), full_padding);
    if (!pack) return {};
    push_source = std::make_shared<ir::Var>("packed", adapter_type, call->span_);
  }
  const auto transfer = DescribePush(backend, push_source, mat, call->span_, full_padding);
  if (!transfer || (!flat && !(from == transfer->source.representation))) return {};
  // This is the only A5 transport input that consumes the actual NZ layout.
  // Version and initialization checks belong to the ordered reader occurrence.
  const auto exact_inputs = fixed_geometry && !flat ? std::vector<bool>{true} : std::vector<bool>{};
  if (facts.configured_reader_query) {
    layout::OrdinaryEvidence reader;
    reader.direct_configured_inputs = exact_inputs;
    return {std::move(reader), {}};
  }
  auto memory = !flat && !cube_move ? layout::kNoExtraWorkspace : layout::FixedSiteMemory{};
  if (fixed_geometry) {
    // The ordinary pack is local to the crossing. Its Vec allocation does
    // not prove any bytes or ownership for the separate Mat FIFO receipt.
    memory.workspace = pack ? layout::FixedWorkspace{MemorySpace::Vec, pack->geometry.storage_bytes}
                            : layout::FixedWorkspace{};
    if (cube_move) memory.borrowed_receipt = MemorySpace::Mat;
  }
  const layout::OrdinaryEvidence evidence{result, memory, false, std::nullopt, exact_inputs};
  if (unproved || facts.ordinary_only) return {evidence, {}};
  const auto original_receipt = [&](const VecNzTransfer& candidate) -> ir::VarPtr {
    if (!assigned || cube_move || cross_core.requires_gm_pipe_buffer ||
        call->GetKwarg<int>("split", 0) != 0 || call->GetKwarg<int>("lane_stride", 0) != 0 ||
        call->HasAttr(kAttrDirectFlatTransfer)) {
      return {};
    }
    const auto bytes = ir::cross_core_pipe::TryGetTileSlotSizeBytes(mat);
    // DescribePush proved the same payload is written at the origin of the
    // unchanged Mat receipt. Expansion retains the original move site and
    // derives slot sizing and frees from the same logical extent and uses.
    return bytes && *bytes > 0 && static_cast<uint64_t>(*bytes) == candidate.source.logical_bytes ? assigned
                                                                                                  : nullptr;
  };
  OperationDescription description{evidence, {}};
  if (flat && defined_input) {
    if (!call->HasAttr(kAttrDirectFlatTransfer) && call->GetKwarg<int>("split", 0) == 0 &&
        call->GetKwarg<int>("lane_stride", 0) == 0 && CanUseDirectFlatTransfer(backend, call, mat, facts)) {
      // One flat panel and the NZ receipt have the same bytes, one burst
      // and no gaps. The alternate pays for the same transfer, without the
      // retained ordinary recipe's private Vec repack.
      auto direct = work(*transfer);
      auto marked = ir::MutableCopy(call);
      marked->attrs_.emplace_back(kAttrDirectFlatTransfer, true);
      direct.call_template = std::move(marked);
      description.offers.push_back({{{from, true, std::nullopt}},
                                    to,
                                    {{std::move(direct)}, result, std::vector<layout::Temporary>{}, true},
                                    false,
                                    {}});
      if (record) {
        auto fifo = DescribeA5VecNzTransferWork(*transfer);
        fifo.source_block = ir::TileLayout::row_major;
        record(description.offers.back(), {fifo});
      }
    }
    if (!full_padding) {
      const auto add_nz_input = [&](const VecNzTransfer& candidate) {
        const auto& input_layout = candidate.source.representation;
        layout::Recipe recipe{{work(candidate)}, result, std::vector<layout::Temporary>{}, true};
        recipe.preserved_external_result = original_receipt(candidate);
        // Identity from NZ remains valid even if a flat pack lacks proof.
        description.offers.push_back(
            {{{input_layout, false, std::vector{from, input_layout}}}, to, std::move(recipe), false, {}});
        if (record) record(description.offers.back(), {DescribeA5VecNzTransferWork(candidate)});
      };
      add_nz_input(*transfer);
      if (const auto padded = MakeVecNzTile(mat, ir::CompactMode::row_plus_one)) {
        const auto source = std::make_shared<ir::Var>("padded", padded, call->span_);
        if (const auto candidate = DescribePush(backend, source, mat, call->span_)) add_nz_input(*candidate);
      }
    }
  }
  // A fixed crossing still exposes its native input, private workspace and
  // borrowed receipt through ordinary evidence. Keep recipes for geometries
  // whose fixed workspace or receipt could not be proved.
  if (description.offers.empty() && fixed_geometry) return description;

  layout::Recipe ordinary{{}, result, std::vector<layout::Temporary>{}};
  if (pack) {
    // Original TMOV packing may retain its native tail. A new read needs
    // separate coverage.
    ordinary.actions.push_back(RepackWork(*pack, 0, pricing));
    ordinary.temporaries->push_back({MemorySpace::Vec, pack->geometry.storage_bytes, 0, 1, 0});
  }
  ordinary.actions.push_back(work(*transfer));
  ordinary.preserved_external_result = original_receipt(*transfer);
  description.offers.insert(description.offers.begin(),
                            {{{from, true, std::nullopt}}, to, std::move(ordinary), true, {}});
  if (record) {
    const auto fifo = DescribeA5VecNzTransferWork(*transfer);
    if (pack) {
      record(description.offers.front(), {DescribeA5VecNzPackWork(*pack), fifo});
    } else {
      record(description.offers.front(), {fifo});
    }
  }
  return description;
}

bool CanTransposeFlatVec(const Backend& backend, const layout::TensorFacts& tile,
                         const layout::ExecutionContext& context) {
  const auto* target = backend.GetExtension<AscendTargetSpec>();
  if (!target || target->target != AscendPtoTarget::kA5 ||
      context.function_type != ir::FunctionType::InCore || context.split_axis || context.has_split_aiv ||
      context.buffer_selected || tile.shape != tile.valid) {
    return false;
  }
  const auto [rows, cols] = tile.shape;
  const uint64_t bytes = tile.dtype.GetByte();
  // Only the full-register B16 and B32 conversion paths are proved here.
  return (bytes == 2 || bytes == 4) && tile.dtype.GetBit() == 8 * bytes &&
         FitsA5FlatTranspose(rows, cols, bytes);
}

bool CanStoreDenseDN(const Backend& backend, const ir::StoreSiteAccess& window,
                     const layout::TensorFacts& tile, DataType destination_dtype,
                     const layout::ExecutionContext& context) {
  const auto* target = backend.GetExtension<AscendTargetSpec>();
  if (!target || target->target != AscendPtoTarget::kA5 ||
      context.function_type != ir::FunctionType::InCore || context.split_axis || context.has_split_aiv ||
      context.buffer_selected || window.layout != ir::TensorLayout::DN || tile.shape != tile.valid ||
      window.strides != std::array<int64_t, 2>{1, window.destination[0]}) {
    return false;
  }
  const auto& from = tile.declared;
  const auto [rows, cols] = tile.shape;
  const auto bytes = tile.dtype.GetByte();
  // Keep the native vector exceptions. This fixed input describes only
  // a full matrix window in a dense, byte-addressable DN destination.
  if (rows == 1 || cols == 1 || tile.dtype.IsPackedFp4() || from.space != MemorySpace::Vec ||
      !PlainAddressing(from) ||
      (from.block != ir::TileLayout::row_major && from.block != ir::TileLayout::col_major) ||
      !pto_ops_detail::A5DnVecStoreBinding(tile.dtype, destination_dtype, ir::TileLayout::col_major,
                                           from.scatter, rows, cols)) {
    return false;
  }
  const int64_t align = kA5NzBlockBytes / bytes;
  constexpr auto max_dma_pitch_bytes = (uint64_t{1} << 40) - 1;
  // Store access already proves positive dimensions, containment, equal
  // element types and plain write effects. Check the physical byte pitch and origin.
  return window.strides[1] % align == 0 && window.offsets[0] % align == 0 &&
         static_cast<uint64_t>(window.strides[1]) <= max_dma_pitch_bytes / bytes &&
         static_cast<uint64_t>(window.destination[0]) <=
             INT64_MAX / bytes / static_cast<uint64_t>(window.destination[1]);
}

std::optional<layout::InputPort> DescribeAscendStoreInput(const Backend& backend, const ir::CallPtr& call,
                                                          const OperationFacts& facts) {
  const auto* window = facts.access ? std::get_if<ir::StoreSiteAccess>(&*facts.access) : nullptr;
  if (!window || facts.inputs.size() != 3 || !facts.inputs[0].tensor) return std::nullopt;
  const auto destination = As<ir::TensorType>(call->args_[2]->GetType());
  if (!destination ||
      !CanStoreDenseDN(backend, *window, *facts.inputs[0].tensor, destination->dtype_, facts.context) ||
      backend.CheckOpSupport(call).status != OpSupportStatus::Supported) {
    return std::nullopt;
  }
  const auto& from = facts.inputs[0].tensor->declared;
  auto dn = from;
  dn.block = ir::TileLayout::col_major;
  auto nd = dn;
  nd.block = ir::TileLayout::row_major;
  return layout::InputPort{dn, false, std::vector{nd, dn}};
}

// Use the same ordered, independently defining contraction as ordinary
// lowering. A transport additionally needs the current physical FP32 Acc
// payload at the precise move occurrence. The contraction proof owns
// the operand dtype and instruction checks.
bool IsInitializedFullAccumulator(const Backend& backend, const la::LayoutAnalysis& graph,
                                  const la::LayoutOperationEvidence& evidence, la::TensorId id,
                                  la::UseId reader) {
  const auto& value = graph.tensors[id];
  const auto& site = graph.sites[value.defined_at];
  const auto call = As<ir::Call>(site.invocation);
  const auto assign = As<ir::AssignStmt>(site.statement);
  const auto* access = site.access ? std::get_if<ir::ContractionSiteAccess>(&*site.access) : nullptr;
  const auto& result = value.descriptor;
  if (!call || !access || !assign || assign->value_ != call || assign->var_ != value.definition ||
      !value.storage.fresh || value.storage.root != value.definition || value.storage.memref ||
      value.storage.alias_of || value.storage.window || result->memory_space_ != MemorySpace::Acc ||
      result->dtype_ != DataType::FP32) {
    return false;
  }
  const auto& use = graph.sites[reader.site].uses[reader.occurrence];
  if (use.operand != value.definition ||
      graph.CheckPlacement(id, value.defined_at, reader, /*separately_initialized=*/true) !=
          la::PlacementFailure::None) {
    return false;
  }
  std::optional<la::TensorId> output;
  const auto facts = evidence.ForCall(value.defined_at, call, output);
  if (output != id ||
      !DescribeOrdinaryContraction(backend, call, result, facts, *access).defines_valid_result) {
    return false;
  }
  std::array<bool, 2> operands{};
  for (size_t occurrence = 0; occurrence < site.uses.size(); ++occurrence) {
    const auto& input = site.uses[occurrence];
    if (input.kind != la::UseKind::Argument || !ir::ReadsDataArgument(*site.access, input.slot)) continue;
    if ((input.slot != access->left && input.slot != access->right) || !input.tensor || input.workspace ||
        input.effect != la::OperandEffect::Read || input.operand != call->args_[input.slot]) {
      return false;
    }
    const auto& operand = graph.tensors[*input.tensor];
    const la::UseId read{value.defined_at, occurrence};
    const size_t position = input.slot == access->left ? 0 : 1;
    if (operands[position] ||
        graph.CheckPlacement(*input.tensor, operand.defined_at, read) != la::PlacementFailure::None) {
      return false;
    }
    operands[position] = true;
  }
  return operands[0] && operands[1];
}

bool IsBoundedC2VTransposeRead(const Backend& backend, const la::LayoutSite& reader,
                               const ir::TileTypePtr& source) {
  const auto call = As<ir::Call>(reader.invocation);
  const auto* swap = reader.access ? std::get_if<ir::AxisSwapSiteAccess>(&*reader.access) : nullptr;
  if (!call || !swap || swap->temporary != 3 || call->args_.size() != 4 || source->shape_.size() != 2 ||
      view::GetEffectiveTileView(*source).blayout != ir::TileLayout::row_major) {
    return false;
  }
  const auto scratch = As<ir::TileType>(call->args_[3]->GetType());
  const auto rows = As<ir::ConstInt>(source->shape_[0]);
  const auto cols = As<ir::ConstInt>(source->shape_[1]);
  const auto bytes = source->dtype_.GetByte();
  return rows && cols && rows->value_ > 0 && cols->value_ > 0 &&
         FitsA5FlatTranspose(rows->value_, cols->value_, bytes) && scratch && !scratch->memref_ &&
         ir::structural_equal(scratch, source) &&
         backend.CheckOpSupport(call).status == OpSupportStatus::Supported;
}

std::optional<A5ReceiptReader> CheckReceiptRead(const Backend& backend, const la::LayoutAnalysis& graph,
                                                la::TensorId receipt, la::UseId reader,
                                                const la::LayoutOperationEvidence* evidence = nullptr) {
  const auto& value = graph.tensors[receipt];
  const auto& site = graph.sites[reader.site];
  const auto& use = site.uses[reader.occurrence];
  const auto call = As<ir::Call>(site.invocation);
  const auto* entry = call ? ir::LookupOpEntry(call->op_) : nullptr;
  if (!entry || !site.access || site.opaque_execution || graph.IsFixed(reader.site) ||
      use.kind != la::UseKind::Argument || use.workspace || use.tensor != receipt ||
      use.operand != value.definition || use.slot >= call->args_.size() ||
      call->args_[use.slot] != use.operand || !ir::ReadsDataArgument(*site.access, use.slot) ||
      entry->GetIRStage() != ir::OpIRStage::Functional ||
      use.effect != la::OperandEffect::Read ||
      graph.CheckPlacement(receipt, value.defined_at, reader, /*separately_initialized=*/true) !=
          la::PlacementFailure::None) {
    return std::nullopt;
  }
  if (site.store_operands && site.store_operands->input_occurrence == reader.occurrence) {
    return A5ReceiptReader::Store;
  }
  if (IsBoundedC2VTransposeRead(backend, site, value.descriptor)) return A5ReceiptReader::Transpose;
  constexpr ir::Projection matrix{ir::Index::Row, ir::Index::Column};
  const auto* indexing = std::get_if<ir::PointwiseSiteAccess>(&*site.access);
  if (!indexing || use.slot >= indexing->inputs.size() || indexing->inputs[use.slot] != matrix ||
      site.results.size() != 1) {
    return std::nullopt;
  }
  const auto& output = graph.tensors[site.results.front()];
  if (!output.storage.fresh || output.storage.root != output.definition || output.storage.memref ||
      output.storage.alias_of || output.storage.window) {
    return std::nullopt;
  }
  if (value.users.size() != 1) return std::nullopt;

  std::optional<la::LayoutOperationEvidence> local_evidence;
  if (!evidence) evidence = &local_evidence.emplace(graph);
  std::optional<la::TensorId> result;
  const auto facts = evidence->ForCall(reader.site, call, result);
  if (result != site.results.front()) return std::nullopt;
  const auto* target = backend.GetExtension<AscendTargetSpec>();
  if (!target || target->target != AscendPtoTarget::kA5 || facts.context.buffer_selected ||
      (facts.context.buffer_may_select && SupportsAscendBufferIRSelection(&backend))) {
    return std::nullopt;
  }
  if (IsOp(call, "tile.cast")) {
    const auto ordinary = DescribeOrdinaryCast(backend, call, output.descriptor, facts);
    if (!CompleteRegisterCastWork(call, output.descriptor, facts, ordinary)) return std::nullopt;
  } else {
    const auto native = CheckNativePointwiseBinding(backend, target->target, call, output.descriptor,
                                                    *indexing, facts);
    if (!native || !native->full_register_work) return std::nullopt;
  }

  // The native check proves the shape, traversal and addresses relative to
  // each operand. The graph proves that each other operand supplies its
  // actual full payload at this read. A matching descriptor alone is insufficient.
  size_t peer_reads = 0;
  for (size_t occurrence = 0; occurrence < site.uses.size(); ++occurrence) {
    const auto& peer = site.uses[occurrence];
    if (occurrence == reader.occurrence || peer.kind != la::UseKind::Argument ||
        !ir::ReadsDataArgument(*site.access, peer.slot)) {
      continue;
    }
    const la::UseId peer_use{reader.site, occurrence};
    const auto load = la::CurrentIndependentFullLoad(graph, peer_use);
    if (!load || !peer.tensor || peer.effect != la::OperandEffect::Read || peer.tensor == receipt ||
        peer.slot >= call->args_.size() || peer.operand != call->args_[peer.slot]) {
      return std::nullopt;
    }
    const auto& source = graph.tensors[*peer.tensor];
    if (source.storage.root == value.storage.root || source.storage.root == output.storage.root ||
        graph.CheckPlacement(*peer.tensor, source.defined_at, peer_use) != la::PlacementFailure::None) {
      return std::nullopt;
    }
    std::optional<la::TensorId> loaded;
    const auto load_facts = evidence->ForCall(source.defined_at, load, loaded);
    if (loaded != peer.tensor || !load_facts.output ||
        !ProvesOrdinaryVecLoad(backend, load, source.descriptor, load_facts)) {
      return std::nullopt;
    }
    ++peer_reads;
  }
  const auto required = std::count_if(indexing->inputs.begin(), indexing->inputs.end(),
                                     [](const auto& projection) { return projection.has_value(); });
  return peer_reads + 1 == static_cast<size_t>(required) ? std::optional{A5ReceiptReader::Pointwise}
                                                         : std::nullopt;
}

std::optional<uint64_t> ProveOrdinaryC2VPayload(const Backend& backend, const la::LayoutAnalysis& graph,
                                                const la::LayoutOperationEvidence& evidence,
                                                la::TensorId id) {
  const auto& value = graph.tensors[id];
  const auto& site = graph.sites[value.defined_at];
  const auto move = As<ir::Call>(site.invocation);
  if (!IsOp(move, "tile.move") || !site.access ||
      !std::holds_alternative<ir::TransferSiteAccess>(*site.access) || !value.storage.fresh ||
      value.storage.root != value.definition || value.storage.memref || value.storage.alias_of ||
      value.storage.window || value.users.size() != 1 || value.descriptor->dtype_ != DataType::FP32 ||
      !CheckReceiptRead(backend, graph, id, value.users.front(), &evidence)) {
    return std::nullopt;
  }
  // The move reads Acc. Its separate receipt reader anchors the release.
  std::optional<la::UseId> acc_read;
  for (size_t occurrence = 0; occurrence < site.uses.size(); ++occurrence) {
    const auto& use = site.uses[occurrence];
    if (use.kind != la::UseKind::Argument || !use.tensor || use.workspace ||
        !ir::ReadsDataArgument(*site.access, use.slot) || use.operand != move->args_[use.slot]) {
      continue;
    }
    if (acc_read) return std::nullopt;
    acc_read = la::UseId{value.defined_at, occurrence};
  }
  if (!acc_read) return std::nullopt;
  const auto acc = *site.uses[acc_read->occurrence].tensor;
  const auto& descriptor = graph.tensors[acc].descriptor;
  if (!ir::cross_core_pipe::IsFullFlatAccToVec(*descriptor, *value.descriptor) ||
      !IsInitializedFullAccumulator(backend, graph, evidence, acc, *acc_read)) {
    return std::nullopt;
  }
  const auto bytes = ir::cross_core_pipe::TryGetTileSlotSizeBytes(descriptor);
  const auto payload = ir::utils::StaticPhysicalAllocationBytes(value.descriptor, MemorySpace::Vec, backend);
  return bytes && *bytes > 0 && payload && static_cast<uint64_t>(*bytes) == *payload ? payload : std::nullopt;
}

std::vector<std::optional<layout::ExternalResultProof>> DescribeOrdinaryC2VInputs(
    const Backend& backend, const la::LayoutAnalysis& graph) {
  struct Receipt {
    la::TensorId value;
    uint64_t bytes;
  };
  std::unordered_map<const ir::Function*, Receipt> candidates;
  std::unordered_map<const ir::Function*, std::vector<ir::cross_core_pipe::PipeSite>> sites;
  std::optional<la::LayoutOperationEvidence> evidence;
  for (la::TensorId id = 0; id < graph.tensors.size(); ++id) {
    const auto& value = graph.tensors[id];
    const auto& function = graph.regions[graph.sites[value.defined_at].region].function;
    if (function->func_type_ != ir::FunctionType::InCore ||
        value.descriptor->memory_space_ != MemorySpace::Vec ||
        !IsOp(As<ir::Call>(graph.sites[value.defined_at].invocation), "tile.move")) {
      continue;
    }
    if (!evidence) evidence.emplace(graph);
    if (const auto bytes = ProveOrdinaryC2VPayload(backend, graph, *evidence, id)) {
      candidates.emplace(function.get(), Receipt{id, *bytes});
    }
  }
  if (candidates.empty()) return {};
  for (const auto& site : graph.sites) {
    const auto& function = graph.regions[site.region].function;
    if (candidates.count(function.get())) {
      sites[function.get()].push_back(
          {site.statement, site.invocation, site.opaque_execution || site.boundary == la::Boundary::Submit});
    }
  }
  std::vector<std::optional<layout::ExternalResultProof>> proofs(graph.tensors.size());
  for (const auto& [function, candidate] : candidates) {
    const auto& value = graph.tensors[candidate.value];
    const auto reservation = ir::cross_core_pipe::DescribeAutomaticPipeReservation(
        *function, sites.at(function), backend, MemorySpace::Vec, /*require_single_c2v=*/true);
    if (!reservation.bytes || reservation.receipts.size() != 1 ||
        reservation.receipts.front() != value.definition.get() || candidate.bytes > *reservation.bytes) {
      continue;
    }
    // A single direct reader anchors the original release. The repair reads
    // only its full ND slot and acquires a distinct owned output and scratch.
    const auto& domain = graph.regions[graph.sites[value.defined_at].region].function;
    proofs[candidate.value] =
        layout::ExternalResultProof{value.definition,   domain,
                                    MemorySpace::Vec,   *reservation.bytes,
                                    candidate.bytes,    candidate.bytes,
                                    "a5_automatic_c2v", graph.sites[value.users.front().site].statement};
  }
  return proofs;
}

// The shared inventory has checked the original domain and release. The
// candidate still needs the same dense payload on an executable Acc path.
bool ValidateA5C2VResult(const Backend& backend, const ir::CallPtr& call,
                         const layout::ExternalResultProof& proof) {
  const auto* cross_core = backend.GetExtension<AscendCrossCoreSpec>();
  if (!cross_core || !cross_core->supports_c2v_fixpipe_epilogue || cross_core->requires_gm_pipe_buffer ||
      proof.protocol != "a5_automatic_c2v" || proof.space != MemorySpace::Vec || !IsOp(call, "tile.move") ||
      call->args_.size() != 1 || call->GetKwarg<int>("split", 0) != 0 ||
      call->GetKwarg<int>("lane_stride", 0) != 0) {
    return false;
  }
  const auto source = As<ir::TileType>(call->args_.front()->GetType());
  const auto result = As<ir::TileType>(call->GetType());
  if (!source || !result || !ir::cross_core_pipe::IsFullFlatAccToVec(*source, *result) ||
      result->dtype_ != DataType::FP32 || !call->HasKwarg("blayout") || !call->HasKwarg("slayout")) {
    return false;
  }
  const auto rows = result->shape_.size() == 2 ? As<ir::ConstInt>(result->shape_[0]) : nullptr;
  const auto cols = result->shape_.size() == 2 ? As<ir::ConstInt>(result->shape_[1]) : nullptr;
  // These dense FIFO endpoints transfer complete 16-by-16 FP32 Acc
  // boxes. Keep compact, dynamic and partial boxes out of selection.
  const auto box = view::GetBoxedTileAlignment(*source);
  if (!box || !rows || !cols || rows->value_ <= 0 || cols->value_ <= 0 || rows->value_ > UINT16_MAX ||
      cols->value_ > UINT16_MAX || rows->value_ % box->rows || cols->value_ % box->cols) {
    return false;
  }
  const auto bytes = ir::utils::StaticPhysicalAllocationBytes(result, MemorySpace::Vec, backend);
  return bytes && *bytes == proof.readable_bytes &&
         backend.CheckOpSupport(call).status == OpSupportStatus::Supported;
}

OperationDescription DescribeCubeDelivery(const Backend& backend, const ir::CallPtr& call,
                                          const ir::VarPtr& assigned, const OperationFacts& facts,
                                          const A5LayoutPricing& pricing, const A5OfferWorkRecorder& record) {
  // Automatic expansion gives the Vector consumer the C2V slot itself.
  // The shared reservation owns the physical storage for both endpoints.
  const layout::ResultStorage borrowed{std::nullopt, true};
  OperationDescription result{{borrowed, layout::kNoExtraWorkspace}, {}};
  const auto* proof = facts.ordinary_external;
  const auto* entry = ir::LookupOpEntry(call->op_);
  const auto* transfer = entry && entry->GetLogicalAccess()
                             ? std::get_if<ir::TransferAccess>(&*entry->GetLogicalAccess())
                             : nullptr;
  if (facts.ordinary_only || facts.configured_reader_query || !proof || proof->backing != assigned ||
      !transfer || !transfer->has_inferred_layout_fields || !transfer->has_inferred_layout_fields(*call) ||
      !ValidateA5C2VResult(backend, call, *proof)) {
    return result;
  }
  // Describe the endpoint layouts independently of the sink. The pipe
  // geometry and native FIXPIPE work are common across the dense modes.
  const auto estimate = PriceA5AccFifo(proof->readable_bytes, pricing.fifo);
  if (!estimate) return result;
  const auto nd = facts.output->declared;
  auto dn = nd;
  dn.block = ir::TileLayout::col_major;
  const std::vector<layout::InputPort> ports{{facts.inputs[0].tensor->declared, true, std::nullopt}};
  layout::Recipe ordinary{{TransferWork(estimate)}, borrowed, std::vector<layout::Temporary>{}, true};
  ordinary.preserved_external_result = assigned;
  result.offers.push_back({ports, nd, std::move(ordinary), true, {}});
  const auto record_delivery = [&](const auto& offer) {
    if (!record) return;
    if (const auto counts = CountA5AccFifo(proof->readable_bytes)) {
      record(offer, {A5FifoWork{*counts, MemorySpace::Acc, MemorySpace::Vec, ir::TileLayout::col_major,
                                offer.output.block, DataType::FP32.GetByte(), 0, 0}});
    }
  };
  record_delivery(result.offers.back());

  const auto& registry = ir::OpRegistry::GetInstance();
  auto kwargs = call->kwargs_;
  for (auto& [key, value] : kwargs) {
    if (key == "blayout") value = dn.block;
  }
  const auto typed = registry.Create(call->op_->name_, call->args_, kwargs, call->span_);
  const auto type = As<ir::TileType>(typed->GetType());
  if (!type || !ValidateA5C2VResult(backend, typed, *proof)) return result;
  auto direct_work = TransferWork(estimate, layout::Lowering::Configured);
  direct_work.configured_result = type;
  direct_work.layout_kwargs = {{"blayout", dn.block}, {"slayout", dn.scatter}};
  layout::Recipe direct{{std::move(direct_work)}, borrowed, std::vector<layout::Temporary>{}, true};
  direct.changed_external_result = *proof;
  result.offers.push_back({ports, dn, std::move(direct), false, {}});
  record_delivery(result.offers.back());
  return result;
}

std::optional<layout::Recipe> DescribeFlatVecTransposeCopy(
    const Backend& backend, const layout::TensorFacts& tensor, const Representation& from,
    const Representation& to, const layout::PlacementFacts& placement, const A5LayoutPricing& pricing,
    const A5CopyWorkRecorder& record) {
  auto dn = from;
  dn.block = ir::TileLayout::col_major;
  if (!tensor.fresh || !placement.source || !placement.source_storage ||
      placement.source_storage->alias_argument || !FlatVec(from) || !(to == dn) ||
      !CanTransposeFlatVec(backend, tensor, placement.context)) {
    return std::nullopt;
  }
  const auto type = As<ir::TileType>(placement.source->GetType());
  if (!type || type->memref_ || type->memory_space_ != MemorySpace::Vec || type->dtype_ != tensor.dtype ||
      type->shape_.size() != 2) {
    return std::nullopt;
  }
  const auto [rows, cols] = tensor.shape;
  const auto& span = placement.source->span_;
  if (!ir::IsConstValue(type->shape_[0], static_cast<int64_t>(rows)) ||
      !ir::IsConstValue(type->shape_[1], static_cast<int64_t>(cols))) {
    return std::nullopt;
  }
  const auto& registry = ir::OpRegistry::GetInstance();
  layout::CopyExpansion copy{placement.source, {}, {}, {}};
  const auto bind = [&](const char* name, const ir::CallPtr& call) -> ir::VarPtr {
    if (backend.CheckOpSupport(call).status != OpSupportStatus::Supported) return nullptr;
    auto value = std::make_shared<ir::Var>(name, call->GetType(), span);
    copy.statements.push_back(std::make_shared<ir::AssignStmt>(value, call, span));
    return value;
  };
  const auto shape = std::make_shared<ir::MakeTuple>(type->shape_, span);
  const auto scratch =
      bind("scratch", registry.Create("tile.create", {shape},
                                      {{"dtype", type->dtype_}, {"target_memory", MemorySpace::Vec}}, span));
  if (!scratch) return std::nullopt;
  const auto transposed = bind("transposed", registry.Create("tile.transpose",
                                                             {placement.source, ir::MakeIndexConst(0, span),
                                                              ir::MakeIndexConst(1, span), scratch},
                                                             {}, span));
  if (!transposed || !bind("column_view", registry.Create("tile.transpose_view", {transposed}, {}, span))) {
    return std::nullopt;
  }
  copy.backing = transposed;
  copy.scratch.push_back(scratch);
  const auto storage = [&](const ir::TileTypePtr& descriptor) {
    return ir::utils::StaticPhysicalAllocationBytes(descriptor, MemorySpace::Vec, backend);
  };
  const auto source_bytes = storage(type);
  const auto backing_bytes = storage(As<ir::TileType>(transposed->GetType()));
  const auto scratch_bytes = storage(As<ir::TileType>(scratch->GetType()));
  const auto price = PriceA5Transpose(rows, cols, type->dtype_.GetByte(), pricing.vector);
  const auto* external = placement.external_source;
  const auto readable = placement.source_storage->borrowed
                            ? external && external->backing == placement.source &&
                                      external->space == MemorySpace::Vec && external->release_after &&
                                      external->protocol == "a5_automatic_c2v" &&
                                      external->readable_bytes <= external->covered_bytes &&
                                      external->covered_bytes <= external->reservation_bytes
                                  ? std::optional<uint64_t>(external->readable_bytes)
                                  : std::nullopt
                            : placement.source_storage->bytes;
  // Both destination allocations must cover the full transpose. Their
  // lifetimes are distinct from the source and each other.
  if (!source_bytes || !readable || *source_bytes > *readable || backing_bytes != source_bytes ||
      scratch_bytes != source_bytes) {
    return std::nullopt;
  }
  layout::Work action{layout::WorkKind::Repack, {}, {}, layout::Lowering::Explicit, price};
  layout::Recipe recipe{{std::move(action)},
                        {*backing_bytes},
                        std::vector<layout::Temporary>{{MemorySpace::Vec, *scratch_bytes, 0, 0, {}}},
                        true};
  recipe.expanded_copy = std::move(copy);
  if (record) record(recipe, {DescribeA5TransposeWork(rows, cols, type->dtype_.GetByte())});
  return recipe;
}

std::optional<layout::Recipe> DescribeAscendConversion(const Backend& backend,
                                                       const layout::TensorFacts& tensor,
                                                       const Representation& from, const Representation& to,
                                                       const layout::PlacementFacts& placement,
                                                       const A5LayoutPricing& pricing,
                                                       const A5CopyWorkRecorder& record) {
  if (to.block == ir::TileLayout::col_major && to.scatter == ir::TileLayout::none_box) {
    return DescribeFlatVecTransposeCopy(backend, tensor, from, to, placement, pricing, record);
  }
  if (!placement.source || !CanConvertA5VecNz(placement.context) || !tensor.fresh ||
      !(from == tensor.declared) || !FlatVec(from) || to.space != MemorySpace::Vec) {
    return std::nullopt;
  }
  const auto source = As<ir::TileType>(placement.source->GetType());
  const auto target = MakeVecNzTile(source, to.compact);
  if (!target) return std::nullopt;
  const auto move = MakeVecNzMove(placement.source, target, placement.source->span_);
  const auto pack = DescribeA5VecNzPack(backend, move);
  if (!pack || !(to == pack->geometry.representation)) return std::nullopt;
  const auto recipe = [&](layout::Work action) -> layout::Recipe {
    return {
        {std::move(action)}, {pack->geometry.storage_bytes, false}, std::vector<layout::Temporary>{}, true};
  };
  if (pack->reads_within_tile) {
    auto action = RepackWork(*pack, std::nullopt, pricing);
    action.call_template = move;
    auto result = recipe(std::move(action));
    if (record) record(result, {DescribeA5VecNzPackWork(*pack)});
    return result;
  }
  // The existing TMOV can keep its full-width tail load at an authored
  // transfer. An inserted copy must consume only its source's valid bytes.
  std::optional<A5MemoryIssues> accesses;
  if (record) accesses.emplace();
  const auto match =
      MatchConfiguredPointwise(backend, move, placement.context, nullptr, accesses ? &*accesses : nullptr);
  if (!match) return std::nullopt;
  auto price = PriceA5Vector(match->work, pricing.vector);
  if (!price) return std::nullopt;
  layout::Work action{layout::WorkKind::Repack, {}, {}, layout::Lowering::Configured, price};
  action.call_template = move;
  auto result = recipe(std::move(action));
  if (record) record(result, {A5VectorWork{match->work, accesses}});
  return result;
}

OperationDescription DescribeA5Transpose(const Backend& backend, const ir::CallPtr& call,
                                         const ir::TileTypePtr& result, const OperationFacts& facts,
                                         const ir::AxisSwapSiteAccess& swap, const A5LayoutPricing& pricing,
                                         const A5OfferWorkRecorder& record) {
  const auto* target = backend.GetExtension<AscendTargetSpec>();
  if (!target || target->target != AscendPtoTarget::kA5 || !facts.output || !facts.output->fresh ||
      facts.context.split_axis || facts.context.has_split_aiv || call->args_.size() != 4 ||
      facts.inputs.size() != call->args_.size() || !facts.inputs[0].tensor || !facts.inputs[3].tensor ||
      !result || result->memref_) {
    return {};
  }
  const auto& input = *facts.inputs[0].tensor;
  const auto& output = *facts.output;
  const auto& scratch = *facts.inputs[3].tensor;
  const auto source = As<ir::TileType>(call->args_[0]->GetType());
  if (!source || source->memref_ || !FlatVec(input.declared) || !FlatVec(output.declared) ||
      !FlatVec(scratch.declared) || scratch.shape != input.shape || scratch.dtype != input.dtype ||
      input.shape != input.valid || output.shape != output.valid) {
    return {};
  }
  const auto dtype = input.dtype;
  const auto bytes = dtype.GetByte();
  if ((bytes != 1 && bytes != 2 && bytes != 4) || dtype.GetBit() != 8 * bytes) {
    return {};
  }
  const auto [rows, cols] = input.shape;
  if (!FitsA5Transpose(rows, cols, bytes) ||
      backend.CheckOpSupport(call).status != OpSupportStatus::Supported) {
    return {};
  }
  const auto output_bytes = ir::utils::StaticPhysicalAllocationBytes(result, MemorySpace::Vec, backend);
  if (!output_bytes) return {};
  OperationDescription description{{{output_bytes}, layout::kNoExtraWorkspace, true}, {}};
  if (facts.ordinary_only || !swap.view_allowed ||
      facts.inputs[0].initialization != layout::OperandInitialization::Defined) {
    return description;
  }

  // The caller chooses the native source. Both canonical dense orientations
  // can expose their transpose over the same allocation.
  for (const auto block : {ir::TileLayout::row_major, ir::TileLayout::col_major}) {
    auto source_view = view::GetEffectiveTileView(*source);
    source_view.blayout = block;
    const auto type =
        std::make_shared<ir::TileType>(source->shape_, dtype, std::nullopt, source_view, MemorySpace::Vec);
    const auto operand = std::make_shared<ir::Var>("input", type, call->span_);
    const auto view_call =
        ir::OpRegistry::GetInstance().Create("tile.transpose_view", {operand}, {}, call->span_);
    if (backend.CheckOpSupport(view_call).status != OpSupportStatus::Supported) continue;
    auto from = input.declared;
    from.block = block;
    auto to = output.declared;
    const auto view_type = As<ir::TileType>(view_call->GetType());
    to.block = view::GetEffectiveTileView(*view_type).blayout;
    layout::Work alias{layout::WorkKind::View, {}, {}, layout::Lowering::Explicit, layout::Estimate{0, 0}};
    alias.call_template = view_call;
    description.offers.push_back(
        {{{from, true, {}}},
         to,
         {{std::move(alias)}, {std::nullopt, false, 0}, std::vector<layout::Temporary>{}, true},
         false,
         {}});
    if (record) record(description.offers.back(), {A5ZeroWork{}});
  }
  if (description.offers.empty()) return description;

  const bool read_bounded = rows >= cols || cols % A5TransposeIssueLanes(bytes) == 0;
  layout::Work native{layout::WorkKind::Repack,
                      {},
                      {},
                      layout::Lowering::KeepOriginal,
                      PriceA5Transpose(rows, cols, bytes, pricing.vector)};
  description.offers.insert(description.offers.begin(),
                            {{{input.declared, true, {}}},
                             output.declared,
                             {{native}, {output_bytes}, std::vector<layout::Temporary>{}, read_bounded},
                             true,
                             {0}});
  if (record) record(description.offers.front(), {DescribeA5TransposeWork(rows, cols, bytes)});
  return description;
}

OperationDescription DescribeAscendOperation(const Backend& backend, const AscendCrossCoreSpec& cross_core,
                                             const ir::CallPtr& call, const ir::VarPtr& result,
                                             const OperationFacts& facts, const A5LayoutPricing& pricing,
                                             const A5OfferWorkRecorder& record = {}) {
  if (!ir::IsInCoreType(facts.context.function_type) || facts.context.buffer_selected) return {};
  const auto* info = backend.GetOpInfo(call->op_->name_);
  if (!info || std::any_of(call->args_.begin(), call->args_.end(), [&](const auto& arg) {
        return !arg || backend.CheckTypeSupport(arg->GetType(), true).status != OpSupportStatus::Supported;
      })) {
    return {};
  }
  const auto type = result ? result->GetType() : call->GetType();
  if (backend.CheckTypeSupport(type, true).status != OpSupportStatus::Supported ||
      (result && !ir::structural_equal(ir::CloneTypeWithoutMemRef(type),
                                       ir::CloneTypeWithoutMemRef(call->GetType())))) {
    return {};
  }
  const auto tile = As<ir::TileType>(type);
  if (facts.configured_reader_query && facts.access &&
      std::holds_alternative<ir::PointwiseSiteAccess>(*facts.access) && MayHaveConfiguredPointwise(backend, call)) {
    // This is a structural grant only. The shared ordered-use analysis
    // separately requires that each granted operand's backing is current.
    if (const auto match = MatchConfiguredPointwise(backend, call, facts.context)) {
      layout::OrdinaryEvidence reader;
      for (const auto& source : match->nz_inputs)
        reader.direct_configured_inputs.push_back(source.has_value());
      return {std::move(reader), {}};
    }
  }
  if (result && tile && tile->shape_.size() == 1 && IsOp(call, "tile.load")) {
    return {DescribeOrdinaryRankOneLoad(backend, call, tile), {}};
  }
  const bool configured_writer = !facts.ordinary_only && CanEmitConfiguredPointwise(backend, facts.context);
  if (IsOp(call, "tile.cast")) {
    if (!result) return {};
    const auto ordinary = DescribeOrdinaryCast(backend, call, tile, facts);
    const bool external = facts.inputs.size() == 1 && facts.inputs[0].ordinary_external_read;
    if (!facts.ordinary_only && (configured_writer || external) && ordinary.defines_valid_result &&
        ordinary.memory.workspace && ordinary.memory.workspace->bytes == 0) {
      const auto work = external ? CompleteRegisterCastWork(call, tile, facts, ordinary) : std::nullopt;
      if (auto pointwise = DescribeA5Pointwise(backend, call, tile, facts, pricing, true, work, record)) {
        return *pointwise;
      }
    }
    return {ordinary, {}};
  }
  if (result && IsOp(call, "tile.extract")) return {DescribeOrdinaryExtract(backend, call, tile), {}};
  const bool prospective_buffer =
      facts.context.buffer_may_select && SupportsAscendBufferIRSelection(&backend);
  if (facts.access) {
    if (const auto* reduction = std::get_if<ir::ReductionSiteAccess>(&*facts.access)) {
      auto ordinary = DescribeOrdinaryReduction(backend, call, tile, facts, *reduction);
      ordinary.defines_valid_result &= !prospective_buffer;
      return {ordinary, {}};
    }
    if (const auto* contraction = std::get_if<ir::ContractionSiteAccess>(&*facts.access)) {
      auto ordinary = DescribeOrdinaryContraction(backend, call, tile, facts, *contraction);
      ordinary.defines_valid_result &= !prospective_buffer;
      if (ordinary.output.bytes) return {ordinary, {}};
    }
  }
  if (result && IsOp(call, "tile.matmul_acc")) return {DescribeOrdinaryMatmulAcc(backend, call, tile), {}};
  if (const auto* swap = facts.access ? std::get_if<ir::AxisSwapSiteAccess>(&*facts.access) : nullptr) {
    return prospective_buffer ? OperationDescription{}
                              : DescribeA5Transpose(backend, call, tile, facts, *swap, pricing, record);
  }
  bool defines_valid_result = false;
  const auto* access = facts.access ? std::get_if<PointwiseSiteAccess>(&*facts.access) : nullptr;
  if (access) {
    const auto* target = backend.GetExtension<AscendTargetSpec>();
    if (!target || info->scratch_plan_func || info->alias_rule_func) {
      return {};
    }
    const bool ordinary =
        OrdinaryPointwise(info->tile_layout_spec ? &*info->tile_layout_spec : nullptr, facts, *access);
    if (!ordinary &&
        (target->target != AscendPtoTarget::kA5 || !UsesDenseColumnReshape(call, tile, facts, *access))) {
      return {};
    }
    const auto binding = CheckNativePointwiseBinding(backend, target->target, call, tile, *access, facts);
    if (!binding) return {};
    defines_valid_result = ordinary && binding->defines_valid_result && !prospective_buffer;
    const bool ordinary_external_read =
        std::any_of(facts.inputs.begin(), facts.inputs.end(),
                    [](const auto& input) { return input.ordinary_external_read; });
    if (ordinary && !facts.ordinary_only && (configured_writer || ordinary_external_read)) {
      if (auto pointwise = DescribeA5Pointwise(backend, call, tile, facts, pricing, defines_valid_result,
                                               binding->full_register_work, record)) {
        return *pointwise;
      }
    }
  } else if (backend.CheckOpSupport(call).status != OpSupportStatus::Supported) {
    return {};
  } else if (IsOp(call, "tile.load") && ProvesRetainedPanelLoad(backend, call, tile, facts)) {
    const auto bytes = ir::utils::StaticPhysicalAllocationBytes(tile, MemorySpace::Vec, backend);
    return {{{bytes}, layout::kNoExtraWorkspace, true}, {}};
  } else if (IsOp(call, "tile.fillpad")) {
    const auto* target = backend.GetExtension<AscendTargetSpec>();
    if (!target || target->target != AscendPtoTarget::kA5 || !facts.output || !facts.output->fresh ||
        !FlatVec(facts.output->declared, true) || facts.output->declared.pad == ir::PadValue::null ||
        facts.output->shape != facts.output->valid || facts.inputs.size() != 1) {
      return {};
    }
    const auto bytes = ir::utils::StaticPhysicalAllocationBytes(tile, MemorySpace::Vec, backend);
    // Native TFILLPAD reads only the source's current valid rectangle and
    // defines the entire destination. Logical storage separately verifies
    // that the destination and any descriptor-only aliases keep that proof.
    return {{{bytes},
             layout::kNoExtraWorkspace,
             facts.inputs[0].initialization == layout::OperandInitialization::Defined},
            {}};
  } else if (IsOp(call, "tile.move")) {
    if (!tile || !facts.access || !std::holds_alternative<ir::TransferSiteAccess>(*facts.access) ||
        !facts.output || facts.inputs.size() != 1 || !facts.inputs[0].tensor) {
      return {};
    }
    const auto direction = ir::core_affinity::ClassifyMoveDirection(call);
    if (direction == ir::core_affinity::CVDirection::VECTOR_TO_CUBE) {
      return DescribeCrossing(backend, cross_core, call, result, tile, facts, pricing, record);
    }
    const auto source = As<ir::TileType>(call->args_[0]->GetType());
    if (direction == ir::core_affinity::CVDirection::CUBE_TO_VECTOR && source &&
        !cross_core.requires_gm_pipe_buffer && facts.context.function_type == ir::FunctionType::InCore &&
        !facts.context.split_axis && !facts.context.has_split_aiv && facts.output->fresh &&
        ir::cross_core_pipe::IsFullFlatAccToVec(*source, *tile)) {
      return DescribeCubeDelivery(backend, call, result, facts, pricing, record);
    }
    if (direction != ir::core_affinity::CVDirection::NONE || !source) return {};
    const bool vec_nz = cross_core.requires_vto_c_fractal_adapt &&
                        source->memory_space_ == MemorySpace::Vec && tile->memory_space_ == MemorySpace::Vec;
    if (vec_nz) {
      const auto pack = DescribeA5VecNzPack(backend, call);
      if (!pack) return {};
      defines_valid_result =
          pack->reads_within_tile && facts.inputs[0].initialization == layout::OperandInitialization::Defined;
    } else {
      if (!OrdinaryLocalMove(*source, *tile, *facts.inputs[0].tensor, *facts.output)) return {};
      defines_valid_result = facts.inputs[0].initialization == layout::OperandInitialization::Defined;
    }
  } else if (!OrdinaryLocalOp(backend, *info, call, tile, facts)) {
    return {};
  } else if (IsOp(call, "tile.full")) {
    defines_valid_result = true;
  } else if (IsOp(call, "tile.load")) {
    defines_valid_result = facts.output->declared.space == MemorySpace::Vec
                               ? ProvesOrdinaryVecLoad(backend, call, tile, facts)
                               : OrdinaryMatLoad(backend, call, tile, facts);
  }
  // This proof describes Tile emission. If the target can still select
  // Buffer IR, retain ordinary evidence without enabling a new read on
  // the strength of a different lowering.
  if (prospective_buffer) defines_valid_result = false;
  const auto bytes = tile && facts.output ? ir::utils::StaticPhysicalAllocationBytes(
                                                tile, facts.output->declared.space, backend)
                                          : std::nullopt;
  // An ordered broadcast is expanded after layout analysis. Lack of a
  // VF execution context must not erase that expansion's temporary.
  const auto column = DescribeOrdinaryColumnBroadcast(*call, tile);
  return {{{bytes},
           !column || column->fused_op != nullptr ? layout::kNoExtraWorkspace : layout::FixedSiteMemory{},
           defines_valid_result},
          {}};
}

}  // namespace

std::optional<A5ReceiptReader> CheckA5ReceiptRead(const Backend& backend, const la::LayoutAnalysis& graph,
                                                  la::TensorId receipt, la::UseId reader) {
  return CheckReceiptRead(backend, graph, receipt, reader);
}

layout::OrdinaryEvidence DescribeAscendOrdinaryOperation(const Backend& backend, const ir::CallPtr& call,
                                                         const ir::VarPtr& result,
                                                         const layout::OperationFacts& facts) {
  const auto& cross_core = backend.RequireExtension<AscendCrossCoreSpec>();
  return DescribeAscendOperation(backend, cross_core, call, result, facts, {}).ordinary;
}

bool CanReadA5DirectFlatLoad(const Backend& backend, const ir::CallPtr& load) {
  const auto* target = backend.GetExtension<AscendTargetSpec>();
  if (!target || target->target != AscendPtoTarget::kA5 || !IsOp(load, "tile.load") ||
      load->args_.size() < 2 || load->GetKwarg<bool>("clamp", false)) {
    return false;
  }
  const auto tile = As<ir::TileType>(load->GetType());
  if (!tile || tile->shape_.size() != 2 || tile->memref_ || tile->memory_space_ != MemorySpace::Vec) {
    return false;
  }
  const auto rows = As<ir::ConstInt>(tile->shape_[0]);
  const auto cols = As<ir::ConstInt>(tile->shape_[1]);
  return rows && cols && rows->value_ > 0 && cols->value_ > 0 &&
         OrdinaryVecLoadDma(backend, target->target, load, tile->dtype_, rows->value_, cols->value_,
                            /*retained=*/false);
}

LayoutImplementation MakeAscendLayoutImplementation(const Backend& backend, A5LayoutPricing pricing,
                                                    const A5WorkCapture* capture) {
  const auto& cross_core = backend.RequireExtension<AscendCrossCoreSpec>();
  decltype(LayoutImplementation::DescribeFixedInput) fixed_reader;
  decltype(LayoutImplementation::DescribeOrdinaryExternalInputs) external_inputs;
  const auto* target = backend.GetExtension<AscendTargetSpec>();
  if (target && target->target == AscendPtoTarget::kA5) {
    external_inputs = [&backend](const auto& graph) { return DescribeOrdinaryC2VInputs(backend, graph); };
    fixed_reader = [&backend](const auto& call, const auto& facts) {
      return DescribeAscendStoreInput(backend, call, facts);
    };
  }
  return {[&backend, &cross_core, pricing, capture](const auto& call, const auto& result, const auto& facts) {
            A5OfferWorkRecorder recorder;
            if (capture && capture->offer) {
              recorder = [&](const auto& offer, std::initializer_list<A5ActionWork> work) {
                capture->offer(call, result, offer, work);
              };
            }
            return DescribeAscendOperation(backend, cross_core, call, result, facts, pricing, recorder);
          },
          [&backend, pricing, capture](const auto& tensor, const auto& from, const auto& to,
                                       const auto& placement) {
            return DescribeAscendConversion(backend, tensor, from, to, placement, pricing,
                                            capture ? capture->copy : A5CopyWorkRecorder{});
          },
          [&backend](const auto& call, const auto& context) {
            return !call->HasAttr(kAttrDirectFlatTransfer) &&
                   MatchConfiguredPointwise(backend, call, context).has_value();
          },
          [&backend](const auto& program, const auto& results) {
            return CheckConfiguredPointwiseResults(backend, program, results);
          },
          [&backend](const auto& analysis) { return AnalyzeConfiguredPointwiseOrdinary(backend, analysis); },
          [&backend, &cross_core](const auto& original, const auto& candidate, const auto& result,
                                  const auto& facts) {
            return ValidateRetainedTransfer(backend, cross_core, original, candidate, result, facts);
          },
          [&backend](const auto& domain, const auto& sites, MemorySpace space) {
            if (space != MemorySpace::Vec) return layout::ExternalStorageReservation{0, {}};
            std::vector<ir::cross_core_pipe::PipeSite> endpoints;
            endpoints.reserve(sites.size());
            for (const auto& site : sites) {
              endpoints.push_back({site.statement, site.invocation, site.opaque_execution});
            }
            auto reserve =
                ir::cross_core_pipe::DescribeAutomaticPipeReservation(domain, endpoints, backend, space);
            return layout::ExternalStorageReservation{reserve.bytes, std::move(reserve.receipts),
                                                      reserve.domain_local};
          },
          [&backend](const auto&, const auto& call, const auto& proof) {
            return ValidateA5C2VResult(backend, call, proof);
          },
          std::move(fixed_reader),
          std::move(external_inputs),
          [&backend](const auto& call) { return HasAuthoredPointwiseBinding(backend, call); }};
}

}  // namespace pypto::backend
