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

#include "src/backend/ascend/vec_nz_geometry.h"

#include <any>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/common/backend.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/storage_size.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/type_inference.h"

namespace pypto::backend {
namespace {

namespace view = ir::tile_view_semantics;
using ir::As;
using ir::CompactMode;
using ir::MemorySpace;
using ir::TileLayout;
using ir::TileType;
using ir::TileTypePtr;

constexpr uint64_t kNzFractalBytes = 512;

std::optional<std::array<uint64_t, 2>> FullShape(const TileTypePtr& tile, bool allow_pad = false) {
  if (!tile || tile->shape_.size() != 2) return std::nullopt;
  const auto logical = view::GetEffectiveTileView(*tile);
  const auto rows = As<ir::ConstInt>(tile->shape_[0]);
  const auto cols = As<ir::ConstInt>(tile->shape_[1]);
  if (!rows || !cols || rows->value_ <= 0 || cols->value_ <= 0 || !logical.stride.empty() ||
      (logical.start_offset && !ir::IsConstValue(logical.start_offset, 0)) ||
      (!allow_pad && logical.pad != ir::PadValue::null) ||
      !ir::ValidExtentsEqual(logical.valid_shape, tile->shape_)) {
    return std::nullopt;
  }
  return std::array{static_cast<uint64_t>(rows->value_), static_cast<uint64_t>(cols->value_)};
}

bool MatchesBacking(const TileTypePtr& tile, uint64_t bytes) {
  if (!tile->memref_) return true;  // Backend allocation follows the descriptor.
  const auto& memref = *tile->memref_;
  const auto offset = As<ir::ConstInt>(memref->byte_offset_);
  return offset && offset->value_ >= 0 && offset->value_ % kA5NzBlockBytes == 0 && memref->size_ >= bytes &&
         !memref->slot_index_ && memref->slot_count_ == 1;
}

bool IsCanonicalNz(const ir::TileView& layout) {
  return layout.blayout == TileLayout::col_major && layout.slayout == TileLayout::row_major &&
         layout.fractal == kNzFractalBytes;
}

// These are the dtype contracts of the two ISA instructions. Neither is a
// register arithmetic capability, nor can one stand in for the other.
bool SupportsA5Nd2NzDtype(DataType dtype) {
  return dtype == DataType::FP16 || dtype == DataType::BF16 || dtype == DataType::FP32 ||
         dtype == DataType::INT32 || dtype == DataType::INT8 || dtype == DataType::UINT8 ||
         dtype == DataType::FP8E4M3FN || dtype == DataType::FP8E5M2 || dtype == DataType::HF8;
}

bool SupportsA5NzInsertDtype(DataType dtype) {
  return (SupportsA5Nd2NzDtype(dtype) && dtype != DataType::UINT8) || dtype == DataType::FP8E8M0;
}

bool SupportsType(const Backend& backend, const TileTypePtr& type) {
  return backend.CheckTypeSupport(type, true).status == OpSupportStatus::Supported;
}

}  // namespace

std::optional<uint64_t> VecNzGeometry::ElementOffset(uint64_t row, uint64_t column) const {
  if (row >= rows || column >= columns) return std::nullopt;
  return ((column / panel_columns) * panel_rows + row) * panel_columns + column % panel_columns;
}

bool VecNzGeometry::FitsRegisterBlockAccessFields() const {
  constexpr uint64_t kMaxBlockStride = std::numeric_limits<int16_t>::max();
  constexpr uint64_t kMaxElementOffset = std::numeric_limits<int32_t>::max();
  return panel_columns >= 8 && panel_rows <= kMaxBlockStride &&
         storage_bytes / (kA5NzBlockBytes / panel_columns) - 1 <= kMaxElementOffset;
}

std::optional<VecNzGeometry> GetVecNzGeometry(const TileTypePtr& tile, bool allow_pad) {
  const auto shape = FullShape(tile, allow_pad);
  if (!shape || tile->memory_space_ != MemorySpace::Vec) return std::nullopt;
  const auto layout = view::GetEffectiveTileView(*tile);
  const auto storage_bits = ir::storage_size::GetStorageBitWidth(tile->dtype_);
  if (!IsCanonicalNz(layout) || tile->dtype_.IsPackedFp4() || storage_bits == 0 || storage_bits % 8 != 0 ||
      kA5NzBlockBytes * 8 % storage_bits != 0 ||
      (layout.compact != CompactMode::null && layout.compact != CompactMode::row_plus_one)) {
    return std::nullopt;
  }
  const auto box = view::GetBoxedTileAlignment(layout, tile->dtype_);
  const auto [rows, columns] = *shape;
  if (!box || rows % box->rows != 0 || columns % box->cols != 0) return std::nullopt;

  const auto panel_columns = static_cast<uint64_t>(box->cols);
  const auto panels = columns / panel_columns;
  const auto panel_rows = rows + (layout.compact == CompactMode::row_plus_one ? 1 : 0);
  constexpr auto kMax = std::numeric_limits<uint64_t>::max();
  if (panel_rows > kMax / kA5NzBlockBytes) return std::nullopt;
  const auto panel_step_bytes = panel_rows * kA5NzBlockBytes;
  if (panels > kMax / panel_step_bytes) return std::nullopt;
  const auto storage_bytes = panels * panel_step_bytes;
  if (ir::utils::StaticPhysicalAllocationBytes(tile, MemorySpace::Vec) != storage_bytes ||
      !MatchesBacking(tile, storage_bytes)) {
    return std::nullopt;
  }
  return VecNzGeometry{
      {MemorySpace::Vec, layout.blayout, layout.slayout, layout.fractal, 0, layout.pad, layout.compact},
      rows,
      columns,
      panel_columns,
      panels,
      1 + (panels - 1) / (kA5NzPanelsPerRegister),
      panel_rows,
      panel_step_bytes,
      panels * rows * kA5NzBlockBytes,
      storage_bytes};
}

TileTypePtr MakeVecNzTile(const TileTypePtr& model, CompactMode compact, bool allow_pad) {
  const auto shape = FullShape(model, allow_pad);
  if (!shape || (compact != CompactMode::null && compact != CompactMode::row_plus_one)) return {};
  auto layout = view::GetImplicitTileView(model->shape_, MemorySpace::Mat);
  layout.compact = compact;
  if (allow_pad) layout.pad = view::GetEffectiveTileView(*model).pad;
  if (compact == CompactMode::row_plus_one) {
    const auto box = view::GetBoxedTileAlignment(layout, model->dtype_);
    if (!view::SupportsVecNzRowPlusOneDtype(model->dtype_) || !box || (*shape)[0] % box->rows != 0 ||
        (*shape)[1] % box->cols != 0) {
      return {};
    }
  }
  const auto tile =
      std::make_shared<TileType>(model->shape_, model->dtype_, std::nullopt, layout, MemorySpace::Vec);
  return GetVecNzGeometry(tile, allow_pad) ? tile : nullptr;
}

bool CanConvertA5VecNz(const layout::ExecutionContext& execution) {
  // The standalone pack is inserted before A5's mixed-core split. There is
  // no equivalent binding for a selected buffer kernel or split execution.
  return execution.function_type == ir::FunctionType::InCore && !execution.split_axis &&
         !execution.has_split_aiv && !execution.buffer_selected;
}

ir::CallPtr MakeVecNzMove(const ir::ExprPtr& source, const ir::TileTypePtr& destination,
                          const ir::Span& span) {
  const auto layout = view::GetEffectiveTileView(*destination);
  return std::make_shared<ir::Call>(
      ir::OpRegistry::GetInstance().GetOp("tile.move"), std::vector{source},
      std::vector<std::pair<std::string, std::any>>{
          {"target_memory", MemorySpace::Vec}, {"blayout", layout.blayout}, {"slayout", layout.slayout}},
      destination, span);
}

std::optional<VecNzPack> DescribeA5VecNzPack(const Backend& backend, const ir::CallPtr& move,
                                             bool allow_pad) {
  const auto* cross_core = backend.GetExtension<AscendCrossCoreSpec>();
  if (!cross_core || !cross_core->requires_vto_c_fractal_adapt || !ir::IsOp(move, "tile.move") ||
      move->args_.size() != 1 ||
      move->GetKwarg<MemorySpace>("target_memory", MemorySpace::Mat) != MemorySpace::Vec) {
    return std::nullopt;
  }
  const auto* entry = ir::LookupOpEntry(move->op_);
  const auto* access = entry && entry->GetLogicalAccess()
                           ? std::get_if<ir::TransferAccess>(&*entry->GetLogicalAccess())
                           : nullptr;
  if (!access || !access->preserves_elements || !access->preserves_elements(*move)) return std::nullopt;
  const auto source = As<TileType>(move->args_[0]->GetType());
  const auto destination = As<TileType>(move->GetType());
  const auto nz = GetVecNzGeometry(destination, allow_pad);
  const auto shape = FullShape(source, allow_pad);
  if (!nz || !shape || source->memory_space_ != MemorySpace::Vec || source->dtype_ != destination->dtype_ ||
      *shape != std::array{nz->rows, nz->columns} || !SupportsA5Nd2NzDtype(source->dtype_)) {
    return std::nullopt;
  }
  if ((source->memref_ && destination->memref_ &&
       ir::MemRef::MayAlias(*source->memref_, *destination->memref_)) ||
      move->GetKwarg<TileLayout>("blayout", nz->representation.block) != nz->representation.block ||
      move->GetKwarg<TileLayout>("slayout", nz->representation.scatter) != nz->representation.scatter) {
    return std::nullopt;
  }
  const auto nd = view::GetEffectiveTileView(*source);
  constexpr auto kMaxHalfword = std::numeric_limits<uint16_t>::max();
  constexpr auto kMaxLogicalBytes = std::numeric_limits<int32_t>::max();
  constexpr auto kMaxOffset = std::numeric_limits<uint32_t>::max();
  if (nd.blayout != TileLayout::row_major || nd.slayout != TileLayout::none_box ||
      nd.compact != CompactMode::null || nz->panel_rows > kMaxHalfword ||
      nz->register_chunks > kMaxHalfword || nz->logical_bytes > kMaxLogicalBytes ||
      nz->storage_bytes > kMaxOffset || !MatchesBacking(source, nz->logical_bytes) ||
      !SupportsType(backend, source) || !SupportsType(backend, destination) ||
      backend.CheckOpSupport(move).status != OpSupportStatus::Supported) {
    return std::nullopt;
  }
  // TMovNd2NzLoop predicates vsstb, but its vlds still loads a full repeat.
  // The last row of a tail chunk can otherwise read beyond the allocation.
  return VecNzPack{*nz, nz->panels % kA5NzPanelsPerRegister == 0};
}

std::optional<VecNzTransfer> DescribeA5VecNzTransfer(const Backend& backend, const ir::CallPtr& push,
                                                     const TileTypePtr& destination, bool allow_pad) {
  const auto* cross_core = backend.GetExtension<AscendCrossCoreSpec>();
  if (!cross_core || !cross_core->requires_vto_c_fractal_adapt || !ir::IsOp(push, "tile.tpush_to_aic") ||
      push->args_.size() != 1 || push->GetKwarg<int>("split", -1) != 0 ||
      push->GetKwarg<int>("lane_stride", 0) != 0) {
    return std::nullopt;
  }
  const auto source = As<TileType>(push->args_[0]->GetType());
  const auto nz = GetVecNzGeometry(source, allow_pad);
  const auto shape = FullShape(destination, allow_pad);
  if (!nz || !shape || destination->memory_space_ != MemorySpace::Mat ||
      source->dtype_ != destination->dtype_ || *shape != std::array{nz->rows, nz->columns} ||
      !SupportsA5NzInsertDtype(source->dtype_)) {
    return std::nullopt;
  }
  const auto mat = view::GetEffectiveTileView(*destination);
  constexpr auto kMaxHalfword = std::numeric_limits<uint16_t>::max();
  constexpr auto kMaxOffset = std::numeric_limits<uint32_t>::max();
  // A full equal-size unsplit receipt uses origin (0, 0), K bursts of M
  // complete blocks, and no destination gap.
  if (!IsCanonicalNz(mat) || mat.compact != CompactMode::null || nz->rows > kMaxHalfword ||
      nz->columns > kMaxHalfword || nz->storage_bytes > kMaxOffset ||
      !IsValidA5NZInsertWindow(mat.valid_shape, static_cast<int64_t>(nz->panel_columns)) ||
      ir::utils::StaticPhysicalAllocationBytes(destination, MemorySpace::Mat) != nz->logical_bytes ||
      !MatchesBacking(destination, nz->logical_bytes) || !SupportsType(backend, source) ||
      !SupportsType(backend, destination) ||
      backend.CheckOpSupport(push).status != OpSupportStatus::Supported) {
    return std::nullopt;
  }
  return VecNzTransfer{*nz, nz->panel_rows - nz->rows, 0};
}

bool CanA5TransferFlatPanel(const Backend& backend, const ir::CallPtr& push, const TileTypePtr& mat_receipt) {
  const auto* cross_core = backend.GetExtension<AscendCrossCoreSpec>();
  if (!cross_core || !cross_core->requires_vto_c_fractal_adapt || cross_core->requires_gm_pipe_buffer ||
      !ir::IsOp(push, "tile.tpush_to_aic") || push->args_.size() != 1 ||
      push->GetKwarg<int>("split", -1) != 0 || push->GetKwarg<int>("lane_stride", 0) != 0) {
    return false;
  }

  const auto source = As<TileType>(push->args_.front()->GetType());
  const auto shape = FullShape(source, /*allow_pad=*/true);
  const auto receipt_shape = FullShape(mat_receipt, /*allow_pad=*/true);
  if (!shape || shape != receipt_shape || source->memory_space_ != MemorySpace::Vec ||
      mat_receipt->memory_space_ != MemorySpace::Mat || source->dtype_ != mat_receipt->dtype_ ||
      !SupportsA5NzInsertDtype(source->dtype_)) {
    return false;
  }

  const auto flat = view::GetEffectiveTileView(*source);
  const auto nz = view::GetEffectiveTileView(*mat_receipt);
  const auto [rows, cols] = *shape;
  const auto bits = ir::storage_size::GetStorageBitWidth(source->dtype_);
  // PTO-ISA 0beeffdd dispatches an unsplit row-major TPUSH through
  // TInsertNDImpl. For full equal-width boxes it copies one contiguous
  // burst. An NZ receipt has exactly the same row order for a single
  // 32-byte panel. Its number of blocks is the u16 burst length.
  const auto box = view::GetBoxedTileAlignment(nz, mat_receipt->dtype_);
  if (flat.blayout != TileLayout::row_major || flat.slayout != TileLayout::none_box ||
      flat.compact != CompactMode::null || !IsCanonicalNz(nz) || nz.compact != CompactMode::null || !box ||
      cols != static_cast<uint64_t>(box->cols) || rows % box->rows != 0 || bits < 8 ||
      (kA5NzBlockBytes * 8) % bits != 0 || cols != (kA5NzBlockBytes * 8) / bits ||
      rows > std::numeric_limits<uint16_t>::max()) {
    return false;
  }
  const auto bytes = rows * kA5NzBlockBytes;
  return ir::utils::StaticPhysicalAllocationBytes(source, MemorySpace::Vec) == bytes &&
         ir::utils::StaticPhysicalAllocationBytes(mat_receipt, MemorySpace::Mat) == bytes &&
         MatchesBacking(source, bytes) && MatchesBacking(mat_receipt, bytes) &&
         SupportsType(backend, source) && SupportsType(backend, mat_receipt) &&
         backend.CheckOpSupport(push).status == OpSupportStatus::Supported;
}

}  // namespace pypto::backend
