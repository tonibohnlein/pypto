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
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/vec_to_mat_boundary.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/vec_to_mat_handoff.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/cast_saturation.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/type.h"

namespace pypto::backend {

namespace {

bool IsNZ(const ir::TileView& view) {
  return view.blayout == ir::TileLayout::col_major && view.slayout == ir::TileLayout::row_major &&
         view.fractal == 512;
}

}  // namespace

bool IsNativeVecToMatHandoff(const AscendLayoutSpec& spec, const ir::TileType& source,
                             const ir::TileType& target) {
  if (!spec.supports_vec_to_mat_handoff || source.memory_space_ != ir::MemorySpace::Vec ||
      target.memory_space_ != ir::MemorySpace::Mat || source.dtype_ != target.dtype_ ||
      (source.dtype_ != DataType::FP16 && source.dtype_ != DataType::BF16)) {
    return false;
  }
  const auto source_view = ir::tile_view_semantics::GetEffectiveTileView(source);
  const auto target_view = ir::tile_view_semantics::GetEffectiveTileView(target);
  return IsNZ(target_view) && target_view.compact == ir::CompactMode::null &&
         (source_view.compact == ir::CompactMode::null ||
          source_view.compact == ir::CompactMode::row_plus_one);
}

namespace {
VecToMatHandoff ClassifyInsertWindow(const AscendLayoutSpec& spec, const ir::TileType& source,
                                     const ir::TileType& target, const ir::MakeTuple& offsets,
                                     bool full_fifo) {
  using ir::As;
  using ir::ConstInt;
  using ir::tile_view_semantics::GetEffectiveTileView;
  constexpr int64_t kPanelCols = 16;
  constexpr int64_t kPanelRows = 16;
  // TInsertNDImpl / ComputeNZBlockParams use uint16_t arguments for DMA
  // lengths, counts and gaps in 32-byte blocks, and for indices and validity.
  constexpr int64_t kMaxField = UINT16_MAX;
  const auto unsupported = VecToMatHandoff::Unsupported;
  if (!IsNativeVecToMatHandoff(spec, source, target) || source.shape_.size() != 2 ||
      target.shape_.size() != 2 || offsets.elements_.size() != 2) {
    return unsupported;
  }

  const auto src_view = GetEffectiveTileView(source);
  const auto dst_view = GetEffectiveTileView(target);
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
      parent_rows % kPanelRows != 0 || cols <= 0 || cols > kMaxField || parent_cols <= 0 ||
      parent_cols > kMaxField || parent_cols % kPanelCols != 0 || width <= 0 || width > cols ||
      width % kPanelCols != 0 || col < 0 || col > parent_cols - width || col % kPanelCols != 0 ||
      (valid_rows && (valid_rows->value_ <= 0 || valid_rows->value_ > rows)) ||
      (row_offset && (row_offset->value_ < 0 ||
                      row_offset->value_ > parent_rows - (valid_rows ? valid_rows->value_ : 1)))) {
    return unsupported;
  }

  const bool full_source = valid_rows && rows == valid_rows->value_ && width == cols;
  const bool full_static_window = row_offset && full_source;
  if (IsNZ(src_view) &&
      (src_view.compact == ir::CompactMode::null || src_view.compact == ir::CompactMode::row_plus_one)) {
    // Plain BF16 permits a partial source. The padded writer and reader agree
    // on a full source panel pitch; the destination row can still be dynamic.
    if (src_view.compact == ir::CompactMode::row_plus_one && !full_source) return unsupported;
    return cols % kPanelCols == 0 && rows % kPanelRows == 0 &&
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
  // Here the single burst's length is rows * 16 * 2 / 32 == rows, so the
  // uint16_t row bound also prevents truncating the DMA length in blocks.
  if (cols == kPanelCols && parent_cols == kPanelCols) return VecToMatHandoff::DirectND;
  return rows % kPanelRows == 0 ? VecToMatHandoff::RepackNZ : unsupported;
}

}  // namespace

VecToMatHandoff ClassifyVecToMatHandoff(const AscendLayoutSpec& spec, const ir::TileType& source,
                                        const ir::TileType& target, const ir::MakeTuple& offsets) {
  return ClassifyInsertWindow(spec, source, target, offsets, false);
}

VecToMatHandoff ClassifyVecToMatFifoHandoff(const AscendLayoutSpec& spec, const ir::TileType& source,
                                            const ir::TileType& target) {
  using ir::tile_view_semantics::GetEffectiveTileView;
  using ir::tile_view_semantics::ShapeExprListsEquivalent;
  if (!IsNativeVecToMatHandoff(spec, source, target) ||
      !ShapeExprListsEquivalent(source.shape_, target.shape_) ||
      !ShapeExprListsEquivalent(source.shape_, GetEffectiveTileView(source).valid_shape) ||
      !ShapeExprListsEquivalent(target.shape_, GetEffectiveTileView(target).valid_shape)) {
    return VecToMatHandoff::Unsupported;
  }
  auto zero = std::make_shared<ir::ConstInt>(0, DataType::INDEX, ir::Span::unknown());
  ir::MakeTuple offsets({zero, zero}, ir::Span::unknown());
  return ClassifyInsertWindow(spec, source, target, offsets, true);
}

bool AcceptsSplitFifoSource(const AscendLayoutSpec& spec, const ir::TileType& source,
                            const ir::TileType& joined) {
  using ir::tile_view_semantics::GetEffectiveTileView;
  using ir::tile_view_semantics::ShapeExprListsEquivalent;
  if (source.shape_.size() != 2 || joined.shape_.size() != 2 ||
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
    if (ClassifyVecToMatHandoff(spec, source, joined, offsets) != VecToMatHandoff::DirectNZ) return false;
  }
  return true;
}

VecToMatHandoff VecToMatBoundary::Classify(const ir::TileType& source) const {
  return offsets ? ClassifyVecToMatHandoff(spec, source, *slot, *offsets)
                 : ClassifyVecToMatFifoHandoff(spec, source, *slot);
}

std::optional<VecToMatBoundary> ResolveVecToMatBoundary(const AscendLayoutSpec& spec,
                                                        const ir::TileTypePtr& source,
                                                        const ir::TileTypePtr& destination,
                                                        const ir::MakeTuplePtr& offsets) {
  if (!spec.supports_vec_to_mat_handoff || !source || !destination ||
      source->memory_space_ != ir::MemorySpace::Vec) {
    return std::nullopt;
  }
  auto slot = destination;
  if (!offsets && (destination->memory_space_ == ir::MemorySpace::Left ||
                   destination->memory_space_ == ir::MemorySpace::Right)) {
    auto view = MatFifoView(ir::tile_view_semantics::GetEffectiveTileView(*destination));
    slot = std::make_shared<ir::TileType>(destination->shape_, destination->dtype_, std::nullopt, view,
                                          ir::MemorySpace::Mat);
  }
  if (!IsNativeVecToMatHandoff(spec, *source, *slot)) return std::nullopt;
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

std::optional<VecToMatSingleUseModel::RouteCosts> VecToMatSingleUseModel::Estimate(int64_t rows,
                                                                                   int64_t columns) const {
  if (rows <= 0 || columns <= 0 || rows % 16 != 0 || columns % 16 != 0) return std::nullopt;
  // One panel has no inter-panel pitch. Pool the two packed routes at this width.
  if (columns == 16) {
    const double packed = one_panel_setup + one_panel_cycles_per_row * rows;
    return RouteCosts{0.0, packed, packed, rows > 64};
  }
  // The sweep bounds describe the evidence for the fit. Instruction and
  // allocation feasibility are checked separately for each candidate.
  const bool within_sweep =
      (columns == 32 || columns == 64 || columns == 128) && rows <= 128 && rows <= 8192 / columns;
  return RouteCosts{std::nullopt, wide_cycles_per_extra_panel_row * rows * (columns / 16 - 1), 0.0,
                    !within_sweep};
}

namespace {
// Nanoseconds saved by padded versus plain NZ, including the first handoff.
// The three points are paired full-route timings at 1, 16 and 64 epochs.
// band includes both the paired half-width and the same-binary control.
struct OrdinaryProfile {
  VecToMatProtocol protocol;
  DataType dtype;
  int rows, cols;
  size_t fanout;
  std::array<double, 3> saving, band;

  RepackRank Predict(int64_t epochs) const {
    const size_t i = epochs <= 16 ? 0 : 1;
    const double t = i == 0 ? (epochs - 1) / 15.0 : (epochs - 16) / 48.0;
    const double delta = saving[i] + t * (saving[i + 1] - saving[i]);
    // Beyond the final observation both endpoint uncertainties grow.
    const double uncertainty = std::abs(1.0 - t) * band[i] + t * band[i + 1];
    if (delta > uncertainty) return RepackRank::Padded;
    if (delta < -uncertainty) return RepackRank::Plain;
    return RepackRank::Tie;
  }
};

constexpr auto kFifo = VecToMatProtocol::MixedFifo;
constexpr auto kInsert = VecToMatProtocol::AivInsert;
constexpr OrdinaryProfile kOrdinaryProfiles[] = {
    {kFifo, DataType::BF16, 32, 32, 1, {-13.9, 103.0, 405.9}, {78.4, 55.7, 183.4}},
    {kFifo, DataType::BF16, 32, 32, 4, {14.7, 15.9, 15.6}, {7.9, 6.0, 4.9}},
    {kFifo, DataType::BF16, 32, 64, 1, {-7.1, 38.4, -69.6}, {110.6, 5.8, 13.9}},
    {kFifo, DataType::BF16, 32, 64, 4, {52.3, 59.4, 57.0}, {5.4, 25.4, 7.9}},
    {kFifo, DataType::BF16, 48, 64, 1, {28.3, 245.5, 622.3}, {79.4, 6.1, 6.3}},
    {kFifo, DataType::BF16, 48, 64, 4, {77.9, 76.5, 78.9}, {6.2, 8.3, 7.9}},
    {kFifo, DataType::BF16, 64, 128, 1, {266.1, 168.1, -339.7}, {7.2, 5.8, 6.3}},
    {kFifo, DataType::BF16, 64, 128, 4, {263.4, 226.0, 154.8}, {6.9, 153.1, 471.5}},
    {kFifo, DataType::BF16, 64, 64, 1, {94.7, 869.6, 3043.6}, {25.3, 6.9, 5.7}},
    {kFifo, DataType::BF16, 64, 64, 4, {127.1, 116.3, 115.8}, {4.7, 4.0, 6.8}},
    {kFifo, DataType::FP16, 48, 64, 1, {69.4, 244.9, 622.9}, {30.0, 4.5, 5.5}},
    {kFifo, DataType::FP16, 64, 64, 1, {92.9, 920.4, 3289.7}, {50.8, 6.8, 5.3}},
    {kFifo, DataType::FP16, 64, 64, 4, {116.8, 119.3, 114.6}, {4.7, 4.6, 9.7}},
    {kInsert, DataType::BF16, 32, 32, 1, {1.7, 245.6, 973.6}, {126.9, 9.4, 22.9}},
    {kInsert, DataType::BF16, 32, 32, 4, {8.8, 244.8, 971.0}, {18.0, 5.1, 4.8}},
    {kInsert, DataType::BF16, 32, 64, 1, {9.8, 814.9, 3259.8}, {134.4, 5.1, 7.5}},
    {kInsert, DataType::BF16, 32, 64, 4, {49.4, 820.0, 3264.9}, {5.9, 6.3, 14.2}},
    {kInsert, DataType::BF16, 48, 64, 1, {51.5, 1309.7, 5237.3}, {58.2, 8.3, 21.8}},
    {kInsert, DataType::BF16, 48, 64, 4, {80.8, 1308.2, 5232.9}, {4.8, 7.5, 8.8}},
    {kInsert, DataType::BF16, 64, 128, 1, {267.9, 4221.6, 16912.8}, {6.2, 14.3, 22.9}},
    {kInsert, DataType::BF16, 64, 128, 4, {272.1, 4231.8, 16909.3}, {8.4, 6.3, 17.9}},
    {kInsert, DataType::BF16, 64, 64, 1, {102.6, 1754.1, 7019.3}, {10.3, 5.3, 9.2}},
    {kInsert, DataType::BF16, 64, 64, 4, {111.7, 1756.3, 7019.2}, {7.7, 6.9, 26.7}},
    {kInsert, DataType::FP16, 48, 64, 1, {41.0, 1308.2, 5235.3}, {71.2, 8.8, 6.1}},
};
}  // namespace

std::optional<RepackRank> VecToMatDeviceRanking::Ordinary(VecToMatProtocol protocol, DataType dtype,
                                                          int64_t rows, int64_t cols, size_t fanout,
                                                          int64_t epochs) {
  if (rows <= 0 || rows % 16 || cols <= 16 || cols % 16 || fanout == 0 ||
      (dtype != DataType::BF16 && dtype != DataType::FP16))
    return std::nullopt;
  if (epochs <= 0) return RepackRank::Tie;

  // Use the most specific physical evidence. For an unmeasured fanout or
  // geometry require agreement across the available comparison groups.
  // A tie leaves both legal layouts available for capacity repair.
  int best_match = -1;
  RepackRank rank = RepackRank::Tie;
  for (const auto& p : kOrdinaryProfiles) {
    if (p.protocol != protocol || p.dtype != dtype) continue;
    const int match = 2 * (p.rows == rows && p.cols == cols) + (p.fanout == fanout);
    if (match < best_match) continue;
    const auto prediction = p.Predict(epochs);
    if (match > best_match) {
      best_match = match;
      rank = prediction;
    } else if (rank != prediction) {
      rank = RepackRank::Tie;
    }
  }
  // Without a matching physical first-use comparison, defer to the
  // single-use geometry estimate. The callers still enumerate both repacks.
  if (fanout == 1 && epochs == 1 && best_match != 3) return std::nullopt;
  return rank;
}

namespace {
struct RegisterContrasts {
  std::array<double, 4> ns;
  double band;
};

std::optional<RegisterContrasts> EstimateRegisterContrasts(VecToMatProtocol protocol, int64_t rows,
                                                           int64_t cols, int64_t stores, int64_t epochs) {
  if (protocol != VecToMatProtocol::MixedFifo || epochs <= 0 || rows <= 0 || rows % 16 || cols <= 0 ||
      cols % 64 || stores <= 0 || stores % rows || stores / rows != cols / 64)
    return std::nullopt;
  // 950PR BF16 mixed FIFO. Frozen full-dispatch contrasts use one first
  // handoff plus epochs - 1 incremental handoffs, each with stores 64-lane writes.
  const double repeats = epochs - 1;
  const double panels = cols / 16;
  return RegisterContrasts{
      {0., stores * repeats * (-0.8452473958333349 - 0.14424845377604242 * panels),
       stores * repeats * (-3.36483154296875 + 0.6261098225911462 * panels),
       stores * (-2.4057812499999955 + repeats * (-4.703507486979168 + 0.6889099121093752 * panels))},
      328.8447541783438 + repeats * 7.768229166666671};
}
}  // namespace

std::optional<RepackRank> VecToMatDeviceRanking::RegisterCast(VecToMatProtocol protocol, int64_t rows,
                                                              int64_t cols, int64_t stores, int64_t epochs) {
  const auto fit = EstimateRegisterContrasts(protocol, rows, cols, stores, epochs);
  if (!fit) return std::nullopt;
  return -fit->ns[1] > fit->band ? RepackRank::Padded : RepackRank::Tie;
}

std::optional<VecToMatDeviceRanking::RegisterOrder> VecToMatDeviceRanking::RegisterCastOrder(
    VecToMatProtocol protocol, int64_t rows, int64_t cols, int64_t stores, int64_t epochs) {
  const auto fit = EstimateRegisterContrasts(protocol, rows, cols, stores, epochs);
  if (!fit) return std::nullopt;
  using Route = RegisterHandoff;
  RegisterOrder order{Route::RepackPlain, Route::RepackPadded, Route::WritePlain, Route::WritePadded};
  const auto time = [&](Route r) { return fit->ns[static_cast<size_t>(r)]; };
  std::stable_sort(order.begin(), order.end(), [&](Route a, Route b) { return time(a) < time(b); });
  // Keep the incumbent first within the measured uncertainty of the best
  // remaining route. Pairwise approximate equality is not transitive.
  for (auto begin = order.begin(); begin != order.end();) {
    const double limit = time(*begin) + fit->band;
    const auto end = std::find_if(begin, order.end(), [&](Route r) { return time(r) > limit; });
    std::sort(begin, end);
    begin = end;
  }
  return order;
}

std::optional<NativeFifoRank> VecToMatDeviceRanking::NativeProducer(VecToMatProtocol protocol,
                                                                    const ir::OpPtr& producer, DataType dtype,
                                                                    int64_t rows, int64_t cols,
                                                                    int64_t epochs) {
  if (protocol != kFifo || rows < 16 || rows > 128 || rows % 16 || cols < 16 || cols > 144 || cols % 16 ||
      epochs < 16 || epochs > 64 || (dtype != DataType::BF16 && dtype != DataType::FP16)) {
    return std::nullopt;
  }
  // Paired register-minus-repack ns per row, averaged across equal NZ pitches.
  // The first coefficient predicts L=16; the second predicts each added epoch.
  // Fitting and controls are documented in a5-vec-to-mat-calibration.md.
  double mid, late;
  bool interpolated_width = false;
  if (ir::IsOp(producer, "tile.cast")) {
    if (dtype != DataType::BF16) return std::nullopt;
    const auto full = cols / 64;
    const bool tail = cols % 64 != 0;
    mid = -89.469918 + full * 74.410195 + tail * 488.749962;
    late = -5.575804 + full * 4.629040 + tail * 30.410653;
  } else if (ir::IsOp(producer, "tile.col_expand_mul")) {
    struct Profile {
      int panels;
      double mid, late;
    };
    constexpr std::array profiles = {Profile{1, 318.680013, 19.417548}, Profile{2, 312.481445, 19.792053},
                                     Profile{3, 304.227865, 18.686171}, Profile{4, -44.733398, -3.354329},
                                     Profile{8, -69.177246, -4.557037}, Profile{9, -69.384766, -4.392517}};
    const int panels = static_cast<int>(cols / 16);
    const auto hi = std::lower_bound(profiles.begin() + 1, profiles.end(), panels,
                                     [](const auto& p, int count) { return p.panels < count; });
    const auto lo = hi - 1;
    interpolated_width = panels != lo->panels && panels != hi->panels;
    const double t = static_cast<double>(panels - lo->panels) / (hi->panels - lo->panels);
    mid = lo->mid + t * (hi->mid - lo->mid);
    late = lo->late + t * (hi->late - lo->late);
  } else {
    return std::nullopt;
  }
  const double repeats = epochs - 16;
  const double delta = mid + repeats * late;
  const double band = 36.755208 + repeats * 0.817871;
  if (std::abs(delta) <= band) return std::nullopt;
  return NativeFifoRank{delta < 0, interpolated_width};
}

std::optional<RepackRank> VecToMatDeviceRanking::SplitNativeRepack(const ir::CallPtr& cast,
                                                                   const ir::TileType& joined) {
  if (!ir::IsOp(cast, "tile.cast") || cast->args_.size() != 1 || cast->GetKwarg<int>("mode", -1) != 1 ||
      ir::GetEmittedSaturationMode(cast) != static_cast<int>(ir::SaturationMode::kOff)) {
    return std::nullopt;
  }
  const auto source = ir::As<ir::TileType>(cast->args_.front()->GetType());
  const auto result = ir::As<ir::TileType>(cast->GetType());
  if (!source || !result || source->dtype_ != DataType::FP32 || result->dtype_ != DataType::FP16 ||
      joined.dtype_ != DataType::FP16 || joined.GetMemorySpace() != ir::MemorySpace::Mat ||
      joined.shape_.size() != 2 || !ir::IsConstValue(joined.shape_[0], 128) ||
      !ir::IsConstValue(joined.shape_[1], 128)) {
    return std::nullopt;
  }
  const auto full_flat_lane = [](const ir::TileType& tile) {
    const auto view = ir::tile_view_semantics::GetEffectiveTileView(tile);
    return tile.GetMemorySpace() == ir::MemorySpace::Vec && tile.shape_.size() == 2 &&
           ir::IsConstValue(tile.shape_[0], 64) && ir::IsConstValue(tile.shape_[1], 128) &&
           view.blayout == ir::TileLayout::row_major && view.slayout == ir::TileLayout::none_box &&
           view.fractal == 512 && view.pad == ir::PadValue::null && view.compact == ir::CompactMode::null &&
           ir::tile_view_semantics::ShapeExprListsEquivalent(view.valid_shape, tile.shape_) &&
           (!view.start_offset || ir::IsConstValue(view.start_offset, 0)) &&
           (view.stride.empty() || (view.stride.size() == 2 && ir::IsConstValue(view.stride[0], 128) &&
                                    ir::IsConstValue(view.stride[1], 1)));
  };
  const auto view = ir::tile_view_semantics::GetEffectiveTileView(joined);
  if (!full_flat_lane(*source) || !full_flat_lane(*result) || !IsNZ(view) ||
      view.compact != ir::CompactMode::null || view.pad != ir::PadValue::null ||
      !ir::tile_view_semantics::ShapeExprListsEquivalent(view.valid_shape, joined.shape_)) {
    return std::nullopt;
  }
  // The 950PR production comparison changes only the native repack pitch
  // (64 versus 65). Its whole-leaf ratio supplies an order for equal-price
  // candidates. See auto-layout-operation-costs.md for the archival control.
  return RepackRank::Padded;
}

const AscendLayoutSpec& GetAscend910LayoutSpec() {
  static constexpr AscendLayoutSpec spec{NzMatLoadEncoding::Gap16WithSplit};
  return spec;
}

const AscendLayoutSpec& GetAscend950LayoutSpec() {
  static constexpr AscendLayoutSpec spec{
      /*nz_mat_load_encoding=*/NzMatLoadEncoding::BytePitch40WithSplit,
      /*gm_to_mat_costs=*/{},
      /*supports_strided_vec_relayout=*/true,
      /*vec_broadcast_costs=*/std::nullopt,
      /*models_acc_to_nd_drain_overhead=*/true,
      /*supports_vec_to_mat_handoff=*/true,
      /*vec_to_mat_costs=*/{},
      // FP16/BF16, explicit and FIFO, 950PR_9599 camodel. See the training
      // contrasts and experiment scope in a5-vec-to-mat-calibration.md.
      /*single_use_vec_to_mat=*/VecToMatSingleUseModel{18.17, 1.072, 0.501},
      /*has_device_repack_ranking=*/true,
  };
  return spec;
}

}  // namespace pypto::backend
