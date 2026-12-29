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

#include "pypto/backend/ascend/ascend_tile_access.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "pypto/backend/ascend/ascend_buffer_ir_spec.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/core/dtype.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto::backend {

namespace {

constexpr uint64_t kRepeatBytes = 256;  // PTO-ISA REPEAT_BYTE

const AscendTargetSpec* SupportedTileTarget(const Backend& backend, const ir::CallPtr& call) {
  const auto* target = backend.GetExtension<AscendTargetSpec>();
  if (!target || !backend.GetOpInfo(call->op_->name_) ||
      backend.CheckOpSupport(call).status != OpSupportStatus::Supported) {
    return nullptr;
  }
  return target;
}

}  // namespace

bool SupportsTileScalarAccess(const Backend& backend, const ir::CallPtr& call) {
  const bool write = ir::IsOp(call, "tile.write");
  if (!write && !ir::IsOp(call, "tile.read")) return false;
  if (call->args_.size() != (write ? 3 : 2) || !call->kwargs_.empty()) return false;
  const auto* target = SupportedTileTarget(backend, call);
  if (!target) return false;
  const auto tile = ir::As<ir::TileType>(call->args_[0]->GetType());
  const auto indices = ir::As<ir::MakeTuple>(call->args_[1]);
  if (!tile || tile->memory_space_ != ir::MemorySpace::Vec || !indices ||
      indices->elements_.size() != tile->shape_.size() ||
      CheckAscendIncoreDataTypeSupport(*target, tile->dtype_).status != OpSupportStatus::Supported) {
    return false;
  }
  // Tile type deduction already checks the scalar value and index dtypes.
  return true;
}

bool SupportsTilePayloadPush(const Backend& backend, const ir::CallPtr& call, bool buffer_selected) {
  if (!ir::op_predicates::IsTPush(call) || ir::op_predicates::IsGmFifoEntryOp(call) ||
      !ir::IsOp(call, "tile.tpush_to_aiv") || call->args_.size() != 1) {
    return false;
  }
  // Only buffer.peer_push defaults an omitted split to zero. A GM entry
  // releases a descriptor and a lane stride selects a different transport.
  if (ir::GetIntKwarg(call->kwargs_, "split", buffer_selected ? 0 : -1) != ir::kSplitNone ||
      ir::GetIntKwarg(call->kwargs_, "id", 0) < 0 ||
      !std::all_of(call->kwargs_.begin(), call->kwargs_.end(),
                   [](const auto& option) { return option.first == "split" || option.first == "id"; })) {
    return false;
  }
  const auto* target = SupportedTileTarget(backend, call);
  const auto source = ir::AsVarLike(call->args_[0]);
  const auto tile = source ? ir::As<ir::TileType>(source->GetType()) : nullptr;
  if (!target || !tile || tile->GetMemorySpace() != ir::MemorySpace::Acc || tile->shape_.size() != 2 ||
      CheckAscendIncoreDataTypeSupport(*target, tile->dtype_).status != OpSupportStatus::Supported) {
    return false;
  }
  const auto& arch = target->toolchain.pto_target_arch;
  if (arch != "a2a3" && arch != "a5") return false;
  // The operand contract holds even with dynamic validity. Neither the
  // native instruction nor the selected Buffer recipe proves byte coverage.
  if (!buffer_selected) return true;
  const auto* spec = backend.GetExtension<AscendBufferIrSpec>();
  return spec && spec->supports_selection;
}

bool SupportsTileMxProduct(const Backend& backend, const ir::CallPtr& call) {
  const size_t arity = call->args_.size();
  if (!((arity == 4 && ir::IsOp(call, "tile.matmul_mx")) ||
        (arity == 5 && ir::IsOp(call, "tile.matmul_mx_bias")))) {
    return false;
  }
  const auto* target = SupportedTileTarget(backend, call);
  return target && target->toolchain.pto_target_arch == "a5";
}

bool SupportsTileIndexedAccess(const Backend& backend, const ir::CallPtr& call) {
  const size_t arity = call->args_.size();
  const bool gather = ir::IsOp(call, "tile.gather");
  const bool scatter_mask = ir::IsOp(call, "tile.scatter_mask");
  if (!((arity == 3 && (gather || ir::IsOp(call, "tile.scatter") || ir::IsOp(call, "tile.mscatter"))) ||
        (arity == 2 && (ir::IsOp(call, "tile.gatherb") || scatter_mask)) ||
        (arity == 1 && ir::IsOp(call, "tile.gather_mask")) ||
        ((arity == 5 || arity == 6) && ir::IsOp(call, "tile.gather_row")))) {
    return false;
  }
  const auto* target = SupportedTileTarget(backend, call);
  if (!target) return false;
  const auto& arch = target->toolchain.pto_target_arch;
  if (arch != "a2a3" && arch != "a5") return false;
  if (scatter_mask && arch != "a2a3") return false;
  if (gather && arch == "a2a3") {
    const auto index = ir::As<ir::TileType>(call->args_[1]->GetType());
    return index && index->dtype_ == DataType::INT32;
  }
  return true;
}

std::optional<bool> TileGatherWritesScratch(const Backend& backend, const ir::CallPtr& call) {
  const auto& arch = backend.RequireExtension<AscendTargetSpec>().toolchain.pto_target_arch;
  // A5 TGather.hpp dispatches all index forms without tmp. A2/A3 uses
  // dst for the scaled offsets on b32 and tmp for those offsets on b16.
  if (arch == "a5") return false;
  const auto src = ir::As<ir::TileType>(call->args_[0]->GetType());
  const auto index = ir::As<ir::TileType>(call->args_[1]->GetType());
  const auto scratch = ir::As<ir::TileType>(call->args_[2]->GetType());
  if (!src || !index || !scratch || scratch->dtype_ != index->dtype_ ||
      !ir::PhysicalShapesEqual(index->shape_, scratch->shape_) ||
      !ir::ValidExtentsEqual(ir::GetValidShape(index), ir::GetValidShape(scratch))) {
    return std::nullopt;
  }
  return src->dtype_.GetByte() == 2;
}

bool IsUnusedRowReductionScratch(const AscendTargetSpec* target, const ir::CallPtr& call,
                                 std::optional<ir::PipeType> pipe) {
  if (!target || target->toolchain.pto_target_arch != "a2a3" || pipe != ir::PipeType::V || !call ||
      call->args_.size() != 2 ||
      !(ir::IsOp(call, "tile.row_max") || ir::IsOp(call, "tile.row_min") || ir::IsOp(call, "tile.row_sum"))) {
    return false;
  }
  const auto src = ir::As<ir::TileType>(call->args_[0]->GetType());
  if (!src || src->memory_space_ != ir::MemorySpace::Vec || src->shape_.size() != 2 ||
      (src->dtype_ != DataType::FP32 && src->dtype_ != DataType::FP16)) {
    return false;
  }
  const auto view = ir::tile_view_semantics::GetEffectiveTileView(*src);
  if (view.blayout != ir::TileLayout::row_major || view.slayout != ir::TileLayout::none_box) return false;

  // A2/A3 TRowReduceOps.hpp dispatches OneRepeatProc on validCol. It only
  // takes src and dst. A physical upper bound covers every legal valid
  // width, even if a later operation changes the mask. For wider sources
  // the live valid width must be established separately at the visit.
  const auto cols = ir::GetConstantDimension(src->shape_.back());
  return cols && *cols > 0 && static_cast<uint64_t>(*cols) <= kRepeatBytes / src->dtype_.GetByte();
}

std::optional<RowReductionScratchGeometry> GetRowReductionScratchGeometry(const Backend& backend,
                                                                          const ir::CallPtr& call,
                                                                          std::optional<ir::PipeType> pipe,
                                                                          uint64_t valid_rows,
                                                                          uint64_t valid_cols) {
  const bool sum = ir::IsOp(call, "tile.row_sum");
  if ((!sum && !ir::IsOp(call, "tile.row_max") && !ir::IsOp(call, "tile.row_min")) ||
      call->args_.size() != 2 || !call->kwargs_.empty() || pipe != ir::PipeType::V) {
    return std::nullopt;
  }
  const auto* target = SupportedTileTarget(backend, call);
  if (!target || target->toolchain.pto_target_arch != "a2a3") return std::nullopt;
  const auto src = ir::As<ir::TileType>(call->args_[0]->GetType());
  const auto tmp = ir::As<ir::TileType>(call->args_[1]->GetType());
  const auto dst = ir::As<ir::TileType>(call->GetType());
  if (!src || !tmp || !dst || src->memory_space_ != ir::MemorySpace::Vec ||
      tmp->memory_space_ != ir::MemorySpace::Vec || dst->memory_space_ != ir::MemorySpace::Vec ||
      src->dtype_ != tmp->dtype_ || src->dtype_ != dst->dtype_ ||
      (src->dtype_ != DataType::FP32 && src->dtype_ != DataType::FP16) || src->shape_.size() != 2 ||
      tmp->shape_.size() != 2 || dst->shape_.size() != 2) {
    return std::nullopt;
  }
  using ir::tile_view_semantics::GetEffectiveTileLayout;
  if (!GetEffectiveTileLayout(*src).IsND() || !GetEffectiveTileLayout(*tmp).IsND() ||
      GetEffectiveTileLayout(*dst).IsBoxed() || ir::GetConstantDimension(dst->shape_[1]) != 1) {
    return std::nullopt;
  }
  const auto rows = ir::GetConstantDimension(src->shape_[0]);
  const auto cols = ir::GetConstantDimension(src->shape_[1]);
  const auto tmp_rows = ir::GetConstantDimension(tmp->shape_[0]);
  const auto tmp_cols = ir::GetConstantDimension(tmp->shape_[1]);
  if (!rows || !cols || !tmp_rows || !tmp_cols || *rows <= 0 || *cols <= 0 || *tmp_rows < *rows ||
      *tmp_cols < *cols || ir::GetConstantDimension(dst->shape_[0]) != rows || !valid_rows ||
      valid_rows >= 255 || valid_rows > static_cast<uint64_t>(*rows) || !valid_cols ||
      valid_cols > static_cast<uint64_t>(*cols)) {
    return std::nullopt;
  }
  // TRowReduceInstr encodes row strides in 32-byte blocks and the final
  // reduction has an 8-bit repeat count.
  const auto bytes = src->dtype_.GetByte();
  constexpr uint64_t kBlockBytes = 32;
  constexpr uint64_t kMaxPitch = 255 * kBlockBytes;
  if (static_cast<uint64_t>(*tmp_cols) > kMaxPitch / bytes || *cols * bytes % kBlockBytes ||
      *tmp_cols * bytes % kBlockBytes) {
    return std::nullopt;
  }
  const auto width = valid_cols * bytes;
  if (width <= kRepeatBytes) return RowReductionScratchGeometry{};

  // TryOptimizeFP32Reduce may use a compact scratch layout instead of
  // the pitched general path. Leave those full shapes unresolved.
  if (src->dtype_ == DataType::FP32 && valid_rows == static_cast<uint64_t>(*rows) &&
      valid_cols == static_cast<uint64_t>(*cols) &&
      ((*rows == 64 && *cols == 128) || (*rows == 32 && *cols == 256) || (*rows == 16 && *cols == 512) ||
       (*rows == 8 && *cols == 1024))) {
    return std::nullopt;
  }
  // Between one and two repeats the copy initializes one segment. Above
  // that, max/min fold into the first segment in both traversals. Sum's
  // FillTmp writes one segment per pair of full repeats. The odd repeat,
  // masked tail and TmpProc update only those initialized segments.
  const auto segments = sum && width >= 2 * kRepeatBytes ? width / (2 * kRepeatBytes) : 1;
  return RowReductionScratchGeometry{valid_rows, static_cast<uint64_t>(*tmp_cols) * bytes,
                                     segments * kRepeatBytes};
}

}  // namespace pypto::backend
