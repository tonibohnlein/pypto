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

#include "pypto/backend/ascend/ascend_layout_spec.h"

#include <algorithm>
#include <any>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/vec_to_mat_boundary.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/vec_to_mat_handoff.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/cast_saturation.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/storage_size.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/packed_fp4_cast.h"
#include "pypto/ir/transforms/utils/scalar_offset_facts.h"
#include "pypto/ir/type.h"

namespace pypto::backend {

namespace {

bool IsNZ(const ir::TileView& view) {
  return view.blayout == ir::TileLayout::col_major && view.slayout == ir::TileLayout::row_major &&
         view.fractal == 512;
}

}  // namespace

RhsTransposeSupport CheckMxRightTransposeView(const AscendLayoutSpec& spec, const ir::TileType& source,
                                              DataType carrier, const ir::TileType& right,
                                              const ir::Call& consumer) {
  using namespace ir;
  using namespace ir::tile_view_semantics;
  using Support = RhsTransposeSupport;
  if (!spec.supports_mx_right_transpose_view) return Support::UnsupportedTarget;
  if (source.GetMemorySpace() != MemorySpace::Vec || right.GetMemorySpace() != MemorySpace::Right ||
      source.dtype_ != DataType::FP8E4M3FN || right.dtype_ != source.dtype_ || carrier != DataType::INT8) {
    return Support::UnsupportedPayloadOrLayout;
  }
  const auto source_view = GetEffectiveTileView(source);
  const auto right_view = GetEffectiveTileView(right);
  const auto is_full_dense = [](const TileType& tile, const TileView& view) {
    return view.stride.empty() && (!view.start_offset || IsConstValue(view.start_offset, 0)) &&
           view.compact == CompactMode::null && view.pad == PadValue::null &&
           ShapeExprListsEquivalent(view.valid_shape, tile.shape_);
  };
  if (!is_full_dense(source, source_view) || !is_full_dense(right, right_view) ||
      source_view.blayout != TileLayout::row_major || source_view.slayout != TileLayout::none_box ||
      source_view.fractal != 512 || right_view.blayout != TileLayout::row_major ||
      right_view.slayout != TileLayout::col_major || right_view.fractal != 512) {
    return Support::UnsupportedPayloadOrLayout;
  }
  if (source.shape_.size() != 2 || right.shape_.size() != 2) return Support::UnsupportedGeometry;
  const auto n = As<ConstInt>(source.shape_[0]);
  const auto k = As<ConstInt>(source.shape_[1]);
  // The pack writes whole 16-by-32 FP8 NZ boxes, and the full unsplit
  // TINSERT uses the same box and pitch at the Mat destination. Its extents
  // and DMA parameters use uint16_t fields.
  TileView nz = source_view;
  nz.blayout = TileLayout::col_major;
  nz.slayout = TileLayout::row_major;
  const auto nz_box = GetBoxedTileAlignment(nz, source.dtype_);
  const auto zn_box = GetBoxedTileAlignment(right_view, right.dtype_);
  constexpr int64_t kMxKAlignment = 64;
  if (!n || !k || !nz_box || !zn_box || n->value_ <= 0 || k->value_ <= 0 || n->value_ > UINT16_MAX ||
      k->value_ > UINT16_MAX || !IsConstValue(right.shape_[0], k->value_) ||
      !IsConstValue(right.shape_[1], n->value_) || n->value_ % nz_box->rows || k->value_ % nz_box->cols ||
      k->value_ % zn_box->rows || n->value_ % zn_box->cols || n->value_ % nz_box->cols ||
      k->value_ % kMxKAlignment) {
    return Support::UnsupportedGeometry;
  }
  // The view swaps the outer extents and both box axes. Right loads this
  // ZN Mat descriptor through TExtractToB without transpose. The load
  // instruction represents N/16 and K/32 in separate uint8_t step fields.
  if (n->value_ / zn_box->cols > UINT8_MAX || k->value_ / zn_box->rows > UINT8_MAX) {
    return Support::UnsupportedGeometry;
  }

  if (!IsOp(consumer.op_, "tile.matmul_mx") || consumer.args_.size() != 4) {
    return Support::IncompatibleMxConsumer;
  }
  const auto operands = op_predicates::GetMxDataScalePairs(consumer);
  const auto [right_data, right_scale] = operands[1];
  const auto mx_right = As<TileType>(consumer.args_[right_data]->GetType());
  if (!mx_right || mx_right->dtype_ != right.dtype_ || mx_right->GetMemorySpace() != MemorySpace::Right ||
      !ShapeExprListsEquivalent(mx_right->shape_, right.shape_)) {
    return Support::IncompatibleMxConsumer;
  }
  const auto mx_right_view = GetEffectiveTileView(*mx_right);
  if (!is_full_dense(*mx_right, mx_right_view) || mx_right_view.blayout != right_view.blayout ||
      mx_right_view.slayout != right_view.slayout || mx_right_view.fractal != right_view.fractal) {
    return Support::IncompatibleMxConsumer;
  }
  const auto lhs = As<TileType>(consumer.args_[operands[0].first]->GetType());
  const auto rhs_scale = As<TileType>(consumer.args_[right_scale]->GetType());
  const auto m = lhs && lhs->shape_.size() == 2 ? As<ConstInt>(lhs->shape_[0]) : nullptr;
  if (!m || m->value_ <= 0 || m->value_ % 16 || !IsConstValue(lhs->shape_[1], k->value_) || !rhs_scale ||
      rhs_scale->GetMemorySpace() != MemorySpace::RightScale || rhs_scale->shape_.size() != 2 ||
      !IsMxScaleView(*rhs_scale) || !IsConstValue(rhs_scale->shape_[0], k->value_ / kMXGroupSize) ||
      !IsConstValue(rhs_scale->shape_[1], n->value_) ||
      !ShapeExprListsEquivalent(GetEffectiveTileView(*rhs_scale).valid_shape, rhs_scale->shape_)) {
    return Support::IncompatibleMxConsumer;
  }
  return Support::Supported;
}

bool NzHandoffPitches::Supports(ir::CompactMode pitch) const {
  return (pitch == ir::CompactMode::null && plain) ||
         (pitch == ir::CompactMode::row_plus_one && row_plus_one);
}

void NzHandoffPitches::Add(ir::CompactMode pitch) {
  INTERNAL_CHECK(pitch == ir::CompactMode::null || pitch == ir::CompactMode::row_plus_one)
      << "Unexpected Vec-to-Mat pitch";
  if (pitch == ir::CompactMode::null)
    plain = true;
  else
    row_plus_one = true;
}

VecToMatTransferSupport VecToMatCapabilities::Transfer(VecToMatTransfer transfer) const {
  switch (transfer) {
    case VecToMatTransfer::AivInsert:
      return aiv_insert;
    case VecToMatTransfer::UnsplitFifo:
      return unsplit_fifo;
    case VecToMatTransfer::SplitFifo:
      return split_fifo;
    case VecToMatTransfer::SplitGather:
      // Gather creates an up/down FIFO. Its selected source must also be
      // accepted by the physical split push checked during PTO emission.
      return {false,
              {split_gather.nz.plain && split_fifo.nz.plain,
               split_gather.nz.row_plus_one && split_fifo.nz.row_plus_one}};
  }
  return {};
}

bool VecToMatCapabilities::Available() const {
  return aiv_insert.Available() || unsplit_fifo.Available() || split_fifo.Available();
}

std::optional<int64_t> NativeVecToMatPanelColumns(DataType dtype) {
  // These are the validated payload types for the native transfer family.
  // MX FP8 staging uses its own capability and lowering.
  if (dtype != DataType::FP16 && dtype != DataType::BF16) return std::nullopt;
  return 32 / dtype.GetByte();
}

bool SupportsVecToMatRegisterProducer(const AscendLayoutSpec& spec, DataType dtype) {
  // The VF writes the 16-bit NZ panel via full 32-byte block stores.
  return spec.vec_to_mat.register_producer && (dtype == DataType::FP16 || dtype == DataType::BF16);
}

bool SupportsVecToMatEndpoint(const AscendLayoutSpec& spec, VecToMatTransfer transfer,
                              const ir::TileType& source, const ir::TileType& target) {
  if (!spec.vec_to_mat.Transfer(transfer).Available() || source.memory_space_ != ir::MemorySpace::Vec ||
      target.memory_space_ != ir::MemorySpace::Mat || source.dtype_ != target.dtype_ ||
      !NativeVecToMatPanelColumns(source.dtype_)) {
    return false;
  }
  const auto source_view = ir::tile_view_semantics::GetEffectiveTileView(source);
  const auto target_view = ir::tile_view_semantics::GetEffectiveTileView(target);
  return IsNZ(target_view) && target_view.compact == ir::CompactMode::null &&
         (source_view.compact == ir::CompactMode::null ||
          source_view.compact == ir::CompactMode::row_plus_one);
}

bool IsNativeVecToMatHandoff(const AscendLayoutSpec& spec, const ir::TileType& source,
                             const ir::TileType& target) {
  return SupportsVecToMatEndpoint(spec, VecToMatTransfer::AivInsert, source, target);
}

namespace {
VecToMatHandoff ClassifyInsertWindow(const AscendLayoutSpec& spec, const ir::TileType& source,
                                     const ir::TileType& target, const ir::MakeTuple& offsets,
                                     VecToMatTransfer transfer) {
  using ir::As;
  using ir::ConstInt;
  using ir::tile_view_semantics::GetEffectiveTileView;
  // TInsertNDImpl / ComputeNZBlockParams use uint16_t arguments for DMA
  // lengths, counts and gaps in 32-byte blocks, and for indices and validity.
  constexpr int64_t kMaxField = UINT16_MAX;
  const auto unsupported = VecToMatHandoff::Unsupported;
  if (!SupportsVecToMatEndpoint(spec, transfer, source, target) || source.shape_.size() != 2 ||
      target.shape_.size() != 2 || offsets.elements_.size() != 2) {
    return unsupported;
  }

  const auto src_view = GetEffectiveTileView(source);
  const auto dst_view = GetEffectiveTileView(target);
  const auto box = ir::tile_view_semantics::GetBoxedTileAlignment(dst_view, target.dtype_);
  if (!box) return unsupported;
  const auto [panel_rows, panel_cols] = *box;
  const auto support = spec.vec_to_mat.Transfer(transfer);
  const bool full_fifo = transfer == VecToMatTransfer::UnsplitFifo;
  // The unsplit FIFO caller has already proved equal, fully valid source
  // and slot shapes. Its repack and push transport only logical lanes, so
  // values specified for out-of-window reads have no effect.
  if (src_view.valid_shape.size() != 2 || dst_view.compact != ir::CompactMode::null ||
      (!full_fifo && (src_view.pad != ir::PadValue::null || dst_view.pad != ir::PadValue::null))) {
    return unsupported;
  }

  const auto src_rows = As<ConstInt>(source.shape_[0]);
  const auto src_cols = As<ConstInt>(source.shape_[1]);
  const auto dst_rows = As<ConstInt>(target.shape_[0]);
  const auto dst_cols = As<ConstInt>(target.shape_[1]);
  const auto valid_rows = As<ConstInt>(src_view.valid_shape[0]);
  const auto valid_cols = As<ConstInt>(src_view.valid_shape[1]);
  const auto row_offset = As<ConstInt>(offsets.elements_[0]);
  const auto col_offset = As<ConstInt>(offsets.elements_[1]);
  if (!src_rows || !dst_rows || !src_cols || !dst_cols || !valid_cols || !col_offset) {
    return unsupported;
  }
  const int64_t rows = src_rows->value_;
  const int64_t cols = src_cols->value_;
  const int64_t parent_rows = dst_rows->value_;
  const int64_t parent_cols = dst_cols->value_;
  const int64_t width = valid_cols->value_;
  const int64_t col = col_offset->value_;
  if (rows <= 0 || rows > kMaxField || parent_rows <= 0 || parent_rows > kMaxField ||
      parent_rows % panel_rows != 0 || cols <= 0 || cols > kMaxField || parent_cols <= 0 ||
      parent_cols > kMaxField || parent_cols % panel_cols != 0 || width <= 0 || width > cols ||
      width % panel_cols != 0 || col < 0 || col > parent_cols - width || col % panel_cols != 0 ||
      (valid_rows && (valid_rows->value_ <= 0 || valid_rows->value_ > rows)) ||
      (row_offset && (row_offset->value_ < 0 ||
                      row_offset->value_ > parent_rows - (valid_rows ? valid_rows->value_ : 1)))) {
    return unsupported;
  }

  const bool full_source = valid_rows && rows == valid_rows->value_ && width == cols;
  const bool full_static_window = row_offset && full_source;
  if (IsNZ(src_view)) {
    if (!support.nz.Supports(src_view.compact)) return unsupported;
    // Plain BF16 permits a partial source. The padded writer and reader agree
    // on a full source panel pitch; the destination row can still be dynamic.
    if (src_view.compact == ir::CompactMode::row_plus_one && !full_source) return unsupported;
    return cols % panel_cols == 0 && rows % panel_rows == 0 &&
                   (source.dtype_ == DataType::BF16 || full_static_window)
               ? VecToMatHandoff::DirectNZ
               : unsupported;
  }

  if (!full_static_window || src_view.blayout != ir::TileLayout::row_major ||
      src_view.slayout != ir::TileLayout::none_box || src_view.fractal != 512 ||
      src_view.compact != ir::CompactMode::null ||
      (!src_view.stride.empty() &&
       (src_view.stride.size() != 2 || !ir::IsConstValue(src_view.stride[0], cols) ||
        !ir::IsConstValue(src_view.stride[1], 1))) ||
      (src_view.start_offset && !ir::IsConstValue(src_view.start_offset, 0))) {
    return unsupported;
  }
  // TInsertNDImpl uses indexRow * parentCols + indexCol and never repacks.
  // ND and NZ have identical addresses across complete rows of a single panel.
  // A single panel is one 32-byte block per row. The uint16_t row bound
  // therefore also prevents truncating the DMA length in blocks.
  if (support.direct_nd && cols == panel_cols && parent_cols == panel_cols) return VecToMatHandoff::DirectND;
  return rows % panel_rows == 0 && (support.nz.plain || support.nz.row_plus_one) ? VecToMatHandoff::RepackNZ
                                                                                 : unsupported;
}

}  // namespace

VecToMatHandoff ClassifyVecToMatHandoff(const AscendLayoutSpec& spec, const ir::TileType& source,
                                        const ir::TileType& target, const ir::MakeTuple& offsets) {
  return ClassifyInsertWindow(spec, source, target, offsets, VecToMatTransfer::AivInsert);
}

VecToMatHandoff ClassifyVecToMatFifoHandoff(const AscendLayoutSpec& spec, const ir::TileType& source,
                                            const ir::TileType& target) {
  using ir::tile_view_semantics::GetEffectiveTileView;
  using ir::tile_view_semantics::ShapeExprListsEquivalent;
  if (!SupportsVecToMatEndpoint(spec, VecToMatTransfer::UnsplitFifo, source, target) ||
      !ShapeExprListsEquivalent(source.shape_, target.shape_) ||
      !ShapeExprListsEquivalent(source.shape_, GetEffectiveTileView(source).valid_shape) ||
      !ShapeExprListsEquivalent(target.shape_, GetEffectiveTileView(target).valid_shape)) {
    return VecToMatHandoff::Unsupported;
  }
  auto zero = std::make_shared<ir::ConstInt>(0, DataType::INDEX, ir::Span::unknown());
  ir::MakeTuple offsets({zero, zero}, ir::Span::unknown());
  return ClassifyInsertWindow(spec, source, target, offsets, VecToMatTransfer::UnsplitFifo);
}

bool AcceptsSplitFifoSource(const AscendLayoutSpec& spec, VecToMatTransfer transfer,
                            const ir::TileType& source, const ir::TileType& joined) {
  using ir::tile_view_semantics::GetEffectiveTileView;
  using ir::tile_view_semantics::ShapeExprListsEquivalent;
  if ((transfer != VecToMatTransfer::SplitFifo && transfer != VecToMatTransfer::SplitGather) ||
      !SupportsVecToMatEndpoint(spec, transfer, source, joined) || source.shape_.size() != 2 ||
      joined.shape_.size() != 2 ||
      !ShapeExprListsEquivalent(GetEffectiveTileView(source).valid_shape, source.shape_) ||
      !ShapeExprListsEquivalent(GetEffectiveTileView(joined).valid_shape, joined.shape_))
    return false;
  const auto rows = ir::As<ir::ConstInt>(source.shape_[0]);
  const auto cols = ir::As<ir::ConstInt>(source.shape_[1]);
  if (!rows || rows->value_ <= 0 || rows->value_ > UINT16_MAX / 2 || !cols ||
      !ir::IsConstValue(joined.shape_[0], 2 * rows->value_) ||
      !ir::IsConstValue(joined.shape_[1], cols->value_))
    return false;
  for (const int64_t row : {int64_t{0}, rows->value_}) {
    ir::MakeTuple offsets(
        {ir::MakeIndexConst(row, ir::Span::unknown()), ir::MakeIndexConst(0, ir::Span::unknown())},
        ir::Span::unknown());
    if (ClassifyInsertWindow(spec, source, joined, offsets, transfer) != VecToMatHandoff::DirectNZ)
      return false;
  }
  return true;
}

VecToMatHandoff VecToMatBoundary::Classify(const ir::TileType& source) const {
  return offsets ? ClassifyVecToMatHandoff(spec, source, *slot, *offsets)
                 : ClassifyVecToMatFifoHandoff(spec, source, *slot);
}

bool IsA5PartialWindowRepackSource(const ir::TileType& source,
                                   const ir::scalar_offset_facts::ScalarOffsetFacts& facts) {
  using namespace ir;
  using namespace ir::tile_view_semantics;
  if (source.dtype_ != DataType::BF16 || source.memory_space_ != MemorySpace::Vec ||
      source.shape_.size() != 2) {
    return false;
  }
  const auto view = GetEffectiveTileView(source);
  const auto box = GetBoxedTileAlignment(MatFifoView(view), source.dtype_);
  if (!box || view.valid_shape.size() != 2 || view.blayout != TileLayout::row_major ||
      view.slayout != TileLayout::none_box || view.fractal != 512 || view.compact != CompactMode::null ||
      view.pad != PadValue::null || (view.start_offset && !IsConstValue(view.start_offset, 0))) {
    return false;
  }
  const auto rows = As<ConstInt>(source.shape_[0]);
  const auto cols = As<ConstInt>(source.shape_[1]);
  const auto valid_cols = As<ConstInt>(view.valid_shape[1]);
  if (!rows || !cols || !valid_cols || rows->value_ <= 0 || rows->value_ > UINT16_MAX ||
      rows->value_ % box->rows != 0 || cols->value_ <= 0 || cols->value_ > UINT16_MAX ||
      cols->value_ % box->cols != 0 || valid_cols->value_ <= 0 || valid_cols->value_ > cols->value_ ||
      !IsValidA5NZInsertWindow(view.valid_shape, box->cols)) {
    return false;
  }
  if (IsConstValue(view.valid_shape[0], rows->value_)) {
    if (valid_cols->value_ == cols->value_) return false;
  } else if (valid_cols->value_ != box->cols || !scalar_offset_facts::IsProvableBoundedExtent(
                                                    view.valid_shape[0], box->rows, rows->value_, facts)) {
    // TMOV may lay out successive panels using the rounded valid row
    // count. TINSERT steps by the physical pitch. A single valid panel
    // uses only the common first-panel address.
    return false;
  }
  return view.stride.empty() || (view.stride.size() == 2 && IsConstValue(view.stride[0], cols->value_) &&
                                 IsConstValue(view.stride[1], 1));
}

bool VecToMatBoundary::CanRepackPartialWindow(const ir::TileType& source,
                                              const ir::scalar_offset_facts::ScalarOffsetFacts& facts) const {
  using namespace ir;
  using namespace ir::tile_view_semantics;
  if (!offsets || offsets->elements_.size() != 2 || slot->shape_.size() != 2 ||
      !IsA5PartialWindowRepackSource(source, facts) ||
      !ShapeExprListsEquivalent(GetEffectiveTileView(*slot).valid_shape, slot->shape_)) {
    return false;
  }
  // The assemble type still requires the physical source box to fit. The
  // native instruction copies only the valid panels of that same box.
  for (size_t i = 0; i < source.shape_.size(); ++i) {
    const auto offset = As<ConstInt>(offsets->elements_[i]);
    const auto parent = As<ConstInt>(slot->shape_[i]);
    const auto physical = As<ConstInt>(source.shape_[i]);
    if (!offset || !parent || parent->value_ < physical->value_ || offset->value_ < 0 ||
        offset->value_ > parent->value_ - physical->value_)
      return false;
  }
  auto view = MatFifoView(GetEffectiveTileView(source));
  view.stride.clear();
  return Classify(TileType(source.shape_, source.dtype_, std::nullopt, view, MemorySpace::Vec)) ==
         VecToMatHandoff::DirectNZ;
}

std::optional<VecToMatBoundary> ResolveVecToMatBoundary(const AscendLayoutSpec& spec,
                                                        const ir::TileTypePtr& source,
                                                        const ir::TileTypePtr& destination,
                                                        const ir::MakeTuplePtr& offsets) {
  if (!source || !destination || source->memory_space_ != ir::MemorySpace::Vec) {
    return std::nullopt;
  }
  auto slot = destination;
  if (!offsets && (destination->memory_space_ == ir::MemorySpace::Left ||
                   destination->memory_space_ == ir::MemorySpace::Right)) {
    auto view = MatFifoView(ir::tile_view_semantics::GetEffectiveTileView(*destination));
    slot = std::make_shared<ir::TileType>(destination->shape_, destination->dtype_, std::nullopt, view,
                                          ir::MemorySpace::Mat);
  }
  const auto transfer = offsets ? VecToMatTransfer::AivInsert : VecToMatTransfer::UnsplitFifo;
  if (!SupportsVecToMatEndpoint(spec, transfer, *source, *slot)) return std::nullopt;
  return VecToMatBoundary{spec, slot, offsets};
}

bool IsNativeVecToMatHandoff(const Backend& target, const ir::TileType& source,
                             const ir::TileType& destination) {
  const auto* spec = target.GetExtension<AscendLayoutSpec>();
  return spec && IsNativeVecToMatHandoff(*spec, source, destination);
}

VecToMatHandoff ClassifyVecToMatHandoff(const Backend& target, const ir::TileType& source,
                                        const ir::TileType& destination, const ir::MakeTuple& offsets) {
  const auto* spec = target.GetExtension<AscendLayoutSpec>();
  return spec ? ClassifyVecToMatHandoff(*spec, source, destination, offsets) : VecToMatHandoff::Unsupported;
}

VecToMatHandoff ClassifyVecToMatFifoHandoff(const Backend& target, const ir::TileType& source,
                                            const ir::TileType& destination) {
  const auto* spec = target.GetExtension<AscendLayoutSpec>();
  return spec ? ClassifyVecToMatFifoHandoff(*spec, source, destination) : VecToMatHandoff::Unsupported;
}

ir::CallPtr BuildVecToMatRepack(const ir::ExprPtr& source, ir::CompactMode compact, const ir::Span& span) {
  INTERNAL_CHECK_SPAN(compact == ir::CompactMode::null || compact == ir::CompactMode::row_plus_one, span)
      << "Internal error: invalid compact mode for a Vec-to-Mat repack";
  auto move = ir::As<ir::Call>(ir::OpRegistry::GetInstance().Create("tile.move", {source},
                                                                    {{"target_memory", ir::MemorySpace::Vec},
                                                                     {"blayout", ir::TileLayout::col_major},
                                                                     {"slayout", ir::TileLayout::row_major}},
                                                                    span));
  auto type = move ? ir::As<ir::TileType>(move->GetType()) : nullptr;
  INTERNAL_CHECK_SPAN(type, span) << "Internal error: Vec-to-Mat repack must produce a TileType";
  auto view = ir::tile_view_semantics::GetEffectiveTileView(*type);
  view.compact = compact;
  auto result_type =
      std::make_shared<ir::TileType>(type->shape_, type->dtype_, std::nullopt, view, type->memory_space_);
  return std::make_shared<ir::Call>(
      move->op_, move->args_, move->kwargs_,
      std::vector<std::pair<std::string, std::any>>{{kVecToMatRepackAttr, true}}, result_type, span);
}

bool SupportsFlatVecTransposeDtype(DataType dtype) {
  return dtype == DataType::FP16 || dtype == DataType::BF16 || dtype == DataType::FP32 ||
         dtype == DataType::INT8 || dtype == DataType::UINT8 || dtype == DataType::INT16 ||
         dtype == DataType::UINT16 || dtype == DataType::INT32 || dtype == DataType::UINT32;
}

bool HasDenseTileSpan(const ir::TileType& tile) {
  const auto view = ir::tile_view_semantics::GetEffectiveTileView(tile);
  const auto offset = ir::As<ir::ConstInt>(view.start_offset);
  return view.stride.empty() && (!view.start_offset || (offset && offset->value_ == 0)) &&
         view.pad == ir::PadValue::null && view.compact == ir::CompactMode::null &&
         ir::tile_view_semantics::ShapeExprListsEquivalent(view.valid_shape, tile.shape_);
}

std::optional<VecLoopOp> ClassifyVecLoop(const ir::CallPtr& call) {
  const bool binary = ir::IsOp(call, "tile.add") || ir::IsOp(call, "tile.sub") || ir::IsOp(call, "tile.mul");
  const bool cast = ir::IsOp(call, "tile.cast");
  if ((!binary && !cast) || call->args_.size() != (binary ? 2 : 1)) return std::nullopt;
  const auto src = ir::As<ir::TileType>(call->args_[0]->GetType());
  const auto dst = ir::As<ir::TileType>(call->GetType());
  if (!src || !dst) return std::nullopt;
  if (binary) {
    const auto rhs = ir::As<ir::TileType>(call->args_[1]->GetType());
    if (rhs && src->dtype_ == dst->dtype_ && rhs->dtype_ == dst->dtype_ &&
        (dst->dtype_ == DataType::FP16 || dst->dtype_ == DataType::FP32)) {
      return VecLoopOp{VecLoopKind::kBinary, src->dtype_, dst->dtype_};
    }
  } else {
    constexpr int kRoundToNearestEven = 1;  // tile.cast's RINT mode
    if (src->dtype_ == DataType::FP32 && dst->dtype_ == DataType::BF16 &&
        call->GetKwarg<int>("mode", -1) == kRoundToNearestEven) {
      return VecLoopOp{VecLoopKind::kNarrowCast, src->dtype_, dst->dtype_};
    }
  }
  return std::nullopt;
}

std::optional<VecLoopGeometry> GetVecLoopGeometry(const VecLoopOp& op, int64_t rows, int64_t cols) {
  if (rows <= 0 || cols <= 0) return std::nullopt;
  constexpr int64_t kRegisterBytes = 256;
  const int64_t lanes = kRegisterBytes * 8 / op.output_dtype.GetBit();
  const int64_t chunks = 1 + (cols - 1) / lanes;
  if (op.kind == VecLoopKind::kNarrowCast) {
    // Only the multirow native TCVT loop has a separate calibration.
    if (rows == 1) return std::nullopt;
    return VecLoopGeometry{rows, chunks, 0, false};
  }

  // TBinOps_1D_PostUpdate reads whole registers even for a masked tail
  // and uses a uint16_t repeat counter. Bound the product before multiplying.
  if (cols > lanes * std::numeric_limits<uint16_t>::max() / rows) return std::nullopt;
  const int64_t elements = rows * cols;
  return VecLoopGeometry{rows, chunks, (elements + lanes - 1) / lanes,
                         rows > 1 && cols % (lanes / 8) == 0 && elements % lanes == 0};
}

VecLoopPlan VecLoopCosts::Plan(const VecLoopOp& op, const VecLoopGeometry& geometry,
                               bool full_width_descriptors) const {
  const auto& [rows, chunks, repeats, admits_static_views] = geometry;
  if (op.kind == VecLoopKind::kNarrowCast) {
    return {setup + rows * std::max(row_overhead + chunks, narrow_cast_chunk_cycles * chunks), false};
  }
  const double flat = std::max(flat_setup + repeats, setup + binary_chunk_cycles * repeats);
  if (rows == 1) return {flat, false};
  const double loop = setup + rows * std::max(row_overhead + chunks, binary_chunk_cycles * chunks);
  // Keep the native row loop within a cycle of a tie.
  const bool specialize = full_width_descriptors && admits_static_views && flat + 1.0 < loop;
  return {specialize ? flat : loop, specialize};
}

bool CanFlattenVecNzPointwise(const ir::CallPtr& call) {
  // These operations visit corresponding elements in the physically flattened
  // NZ allocation. TSELS reads a packed predicate with its own row geometry.
  static const auto ops = [] {
    std::unordered_set<std::string> names;
    for (const auto* name : {
             "tile.add",     "tile.sub",      "tile.mul",      "tile.div",      "tile.maximum",
             "tile.minimum", "tile.part_add", "tile.part_max", "tile.part_min", "tile.part_mul",
             "tile.addc",    "tile.subc",     "tile.abs",      "tile.exp",      "tile.neg",
             "tile.sqrt",    "tile.rsqrt",    "tile.log",      "tile.recip",    "tile.not",
             "tile.relu",    "tile.lrelu",    "tile.adds",     "tile.subs",     "tile.muls",
             "tile.divs",    "tile.maximums", "tile.minimums", "tile.and",      "tile.or",
             "tile.shl",     "tile.shr",      "tile.ands",     "tile.ors",      "tile.shls",
             "tile.shrs",    "tile.fmod",     "tile.fmods",    "tile.addsc",    "tile.subsc",
         }) {
      names.insert(ir::OpRegistry::GetInstance().GetOp(name)->name_);
    }
    return names;
  }();
  if (!call) return false;
  const auto result = ir::As<ir::TileType>(call->GetType());
  if (!result || result->dtype_.IsPackedFp4()) return false;
  const bool cast = ir::IsOp(call, "tile.cast");
  if ((!cast && ops.count(call->op_->name_) == 0) || ir::IsDensePackedFp4DnCast(call)) return false;

  const auto& entry = ir::OpRegistry::GetInstance().GetEntry(call->op_->name_);
  const auto& pointwise = entry.GetPointwiseValidityArgs();
  for (size_t index = 0; index < call->args_.size(); ++index) {
    const auto tile = ir::As<ir::TileType>(call->args_[index]->GetType());
    if (!tile) continue;
    if (entry.IsWorkspaceArg(index) || entry.IsLaneInvariantArg(index) ||
        (!pointwise.empty() && pointwise.count(index) == 0) || tile->dtype_.IsPackedFp4()) {
      return false;
    }
    if (cast && ir::storage_size::GetStorageBitWidth(tile->dtype_) !=
                    ir::storage_size::GetStorageBitWidth(result->dtype_))
      return false;
  }
  return true;
}

std::optional<int64_t> NzMatLoadInstructions(NzMatLoadEncoding encoding, const NzMatLoadWindow& window) {
  const auto [rows, valid_rows, bursts] = window;
  if (bursts < 1 || rows < 1 || valid_rows < 0 || valid_rows > rows) return std::nullopt;
  // A single burst never advances the source pointer.
  if (bursts == 1) return 1;
  if (encoding == NzMatLoadEncoding::BytePitch40WithSplit) {
    // TLoadCubeInstr compares the start-to-start pitch in bytes. Compare in
    // rows to avoid overflowing when converting the parent pitch to bytes.
    constexpr int64_t kMaxPitchRows = ((int64_t{1} << 40) - 1) / 32;
    return rows <= kMaxPitchRows ? 1 : bursts;
  }
  if (rows - valid_rows <= UINT16_MAX) return 1;
  if (encoding == NzMatLoadEncoding::Gap16WithSplit) return bursts;
  return std::nullopt;
}

const AscendLayoutSpec& GetAscend910LayoutSpec() {
  static constexpr AscendLayoutSpec spec{NzMatLoadEncoding::Gap16WithSplit};
  return spec;
}

const AscendLayoutSpec& GetAscend950LayoutSpec() {
  static constexpr AscendLayoutSpec spec{
      /*nz_mat_load_encoding=*/NzMatLoadEncoding::BytePitch40WithSplit,
      /*supports_strided_vec_relayout=*/true,
      /*vec_to_mat=*/
      VecToMatCapabilities{
          /*aiv_insert=*/{true, {true, true}},
          /*unsplit_fifo=*/{true, {true, true}},
          /*split_fifo=*/{false, {true, true}},
          /*split_gather=*/{false, {true, true}},
          /*register_producer=*/true,
      },
      /*supports_mx_right_transpose_view=*/true,
      /*pricing=*/
      AscendLayoutPricing{
          /*gm_to_mat=*/{},
          /*vec_broadcast=*/std::nullopt,
          /*models_acc_to_nd_drain_overhead=*/true,
          /*vec_to_mat_analytical=*/{},
          /*column_arithmetic=*/VecBroadcastCosts{19, 6.3, 1.05},
          // Ascend950PR unsplit L0C -> UB. Normalize the measured 0.019 ns/element
          // and ND/DN/NZ intercepts (20/22/18 ns) at a nominal 1.65 cycles/ns.
          /*acc_to_vec=*/AccToVecCosts{128, 33, 36, 30, 64, 32},
          /*vec_transpose=*/VecTransposeCosts{32, 2.5, 60, 1.1, 5, 128},
          /*matrix_load=*/MatrixLoadCosts{3, 256},
          /*vec_pack=*/VecPackCosts{37, 16, 0.47, 27, 1.45, 44, 128},
          /*half_mad_min_long_side=*/3,
          /*vec_loop=*/VecLoopCosts{18, 5, 2.1, 2.75, 37},
      },
  };
  return spec;
}

}  // namespace pypto::backend
