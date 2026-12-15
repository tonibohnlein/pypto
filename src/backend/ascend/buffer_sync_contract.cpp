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

#include "pypto/backend/common/buffer_sync_contract.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_fixpipe_spec.h"
#include "pypto/backend/ascend/ascend_l0_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/buffer_axis_recipes.h"
#include "pypto/backend/common/buffer_conversion_recipes.h"
#include "pypto/backend/common/buffer_elementwise_recipes.h"
#include "pypto/backend/common/buffer_indexed_recipes.h"
#include "pypto/backend/common/buffer_scalar_recipes.h"
#include "pypto/backend/common/buffer_type_support.h"
#include "pypto/backend/common/buffer_view_semantics.h"
#include "pypto/backend/common/cube_operand_types.h"
#include "pypto/backend/common/pto_native_ops.h"
#include "pypto/core/logging.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/transforms/utils/blocked_store_descriptor.h"
#include "pypto/ir/type_inference.h"
#include "pypto/sync/resource_catalog.h"
#include "src/backend/ascend/a5_nz_insert.h"
#include "src/backend/common/blocked_store_support.h"

namespace pypto::backend {

// Initial A5 DMA qualification is deliberately limited to the first 64 KiB
// and equally small dense GM tensors. This is a conservative pilot boundary,
// not a statement of hardware capacity or of the maximum instruction fields.
constexpr int64_t kA5DmaPilotBytes = 64 * 1024;
constexpr int64_t kFp32Bytes = 4;

static_assert(!std::is_default_constructible_v<BufferSyncImplementation>);
static_assert(!std::is_default_constructible_v<BufferSyncOperation>);
std::optional<size_t> CachedBufferGmReadOperand(const ir::CallPtr& call) {
  if (!call || !call->op_ || ir::As<ir::GlobalVar>(call->op_) || !ir::IsOp(call, "buffer.gm_read")) {
    return std::nullopt;
  }
  return 0;
}

const char* BufferNativeOperation(const ir::CallPtr& call, SelectBacking backing) {
  using ir::IsOp;
  if (!call || !call->op_ || ir::As<ir::GlobalVar>(call->op_)) return nullptr;
  if (IsOp(call, "buffer.load")) return "pto.tload";
  if (IsOp(call, "buffer.store")) return "pto.tstore";
  if (CachedBufferGmReadOperand(call)) return "pto.load";
  if (IsOp(call, "buffer.read")) return "pto.tgetval";
  if (IsOp(call, "buffer.write")) return "pto.tsetval";
  if (IsOp(call, "buffer.copy")) return "pto.tmov";
  if (IsOp(call, "buffer.extract")) return "pto.textract";
  if (IsOp(call, "buffer.insert")) return "pto.tinsert";
  if (IsOp(call, "buffer.transpose")) return GetPtoNativeOpSpec("tile.transpose").native_op;
  if (IsOp(call, "buffer.matmul")) return "pto.tmatmul";
  if (IsOp(call, "buffer.matmul_acc")) return "pto.tmatmul.acc";
  if (IsOp(call, "buffer.ci") || IsOp(call, "buffer.ci_workspace")) return "pto.tci";
  if (auto r = FindBufferElementwiseRecipe(call->op_->name_)) return r->native_op;
  if (auto r = FindBufferIndexedRecipe(call->op_->name_)) return r->native_op;
  if (auto r = FindBufferAxisRecipe(call->op_->name_)) return r->native_op;
  if (IsOp(call, "buffer.sel") && call->args_.size() == 5)
    return SelectBufferNativeOperation(call, backing == SelectBacking::Subview);
  if (auto r = FindBufferConversionRecipe(call->op_->name_)) return r->native_op;
  return nullptr;
}

const LocalSyncExecutionContract& RequireLocalSyncExecutionContract(const Backend& selected) {
  const auto* execution = selected.GetExtension<LocalSyncExecutionContract>();
  const auto* catalog = selected.GetExtension<sync::ResourceCatalog>();
  CHECK(execution) << "Unsupported physical target '"
                   << (catalog ? catalog->GetTarget() : selected.GetTypeName())
                   << "': backend has no qualified local native effects and completion contract";
  return *execution;
}

const LocalSyncExecutionContract& RequireLocalSyncExecutionContract(const std::string& target) {
  const auto* selected = FindBackendForPtoTarget(target);
  CHECK(selected) << "Unsupported physical target '" << target << "': no registered backend";
  return RequireLocalSyncExecutionContract(*selected);
}

bool HasA2A3LocalSyncRecipes(const Backend* selected) {
  const auto* execution = selected ? selected->GetExtension<LocalSyncExecutionContract>() : nullptr;
  return execution && execution->native_recipes == LocalSyncNativeRecipes::A2A3;
}

bool HasA2A3LocalSyncRecipes(const std::string& target) {
  return HasA2A3LocalSyncRecipes(FindBackendForPtoTarget(target));
}

bool IsA2A3LocalSyncPipe(ir::FunctionType core, ir::PipeType pipe) {
  using ir::FunctionType;
  using ir::PipeType;
  if (core == FunctionType::AIC) {
    return pipe == PipeType::S || pipe == PipeType::MTE2 || pipe == PipeType::MTE1 ||
           pipe == PipeType::M || pipe == PipeType::FIX;
  }
  return core == FunctionType::AIV &&
         (pipe == PipeType::S || pipe == PipeType::MTE2 || pipe == PipeType::MTE3 || pipe == PipeType::V);
}

const char* A2A3LocalSyncBarrierOp(ir::FunctionType core, ir::PipeType pipe) {
  using ir::FunctionType;
  using ir::PipeType;
  CHECK(IsA2A3LocalSyncPipe(core, pipe)) << "Invalid local sync pipe or endpoint";
  switch (pipe) {
    case PipeType::S:
      return nullptr;
    case PipeType::MTE2:
      return "system.bar_mte2";
    case PipeType::MTE3:
      return "system.bar_mte3";
    case PipeType::V:
      return "system.bar_v";
    case PipeType::MTE1:
      return "system.bar_mte1";
    case PipeType::M:
      return "system.bar_m";
    case PipeType::FIX:
      return "system.bar_fix";
    default:
      CHECK(false) << "Unavailable current-prefix completion pipe";
  }
  return nullptr;
}

const char* RequireLocalSyncBarrierOp(const std::string& target, ir::FunctionType core, ir::PipeType pipe) {
  const auto& contract = RequireLocalSyncExecutionContract(target);
  CHECK(contract.is_local_pipe && contract.is_local_pipe(core, pipe))
      << "Invalid local sync pipe or endpoint";
  CHECK(contract.local_barrier_op) << "Target '" << target << "' has no local barrier contract";
  return contract.local_barrier_op(core, pipe);
}

bool SupportsBlockedAccStore(const Backend* backend, ir::FunctionType core,
                             const ir::BlockedStoreDescriptor& store, DataType source, DataType destination,
                             bool scaled) {
  if (!HasA2A3LocalSyncRecipes(backend) || core != ir::FunctionType::AIC ||
      __int128(store.source_rows) * store.source_columns * source.GetByte() >
          backend->GetMemSize(ir::MemorySpace::Acc))
    return false;
  if (scaled) {
    const auto* fixpipe = backend->GetExtension<AscendFixpipeSpec>();
    return store.layout == ir::BlockedStoreLayout::NC1HWC0 && source == DataType::INT32 &&
           destination == DataType::FP16 && fixpipe &&
           fixpipe->SupportsFixpipePreQuant(source, destination, FixpipeDest::kGm, false);
  }
  if (!ir::CubeWritebackSupportsDataType(source, destination)) return false;
  if (store.layout != ir::BlockedStoreLayout::NZ) return true;
  const auto* l0 = backend->GetExtension<AscendL0Spec>();
  return l0 && store.source_columns <= l0->acc_to_nz_gm_store_max_cols;
}

// Bounded, full-boxed A5 resident Mat instructions. The caller separately
// qualifies actual placed addresses, native read tails and the reserve binding.
static std::optional<ir::PipeType> ResidentPayloadPipe(const ir::CallPtr& call, ir::FunctionType core,
                                                       const Backend& selected) {
  using namespace ir;
  const auto* spec = selected.GetExtension<AscendCrossCoreSpec>();
  if (!spec || !spec->SupportsAIVNZMatInsert(DataType::FP32) || !call->attrs_.empty()) return std::nullopt;
  const auto buf = [&](size_t i) { return As<BufferType>(call->args_.at(i)->GetType()); };
  const bool vector = core == FunctionType::AIV;
  const bool cast = IsOp(call, "buffer.cast");
  if (!cast && !call->kwargs_.empty()) return std::nullopt;
  if (cast && (call->GetKwarg<int>("mode", -1) != 2 || call->GetKwarg<int>("saturation_mode", 0) != 0))
    return std::nullopt;
  for (const auto& arg : call->args_) {
    const auto b = As<BufferType>(arg->GetType());
    if (!b) continue;
    if (b->shape_.size() != 2 || b->shape_[0] > 256 || b->shape_[1] > 256 || b->shape_[0] % 16 ||
        b->shape_[1] % 16 || !spec->SupportsAIVNZMatInsert(b->dtype_) || b->pad_ != PadValue::null ||
        (b->shape_ != b->valid_shape_ && !IsOp(call, "buffer.insert")))
      return std::nullopt;
    if (b->memory_space_ == MemorySpace::Vec) {
      if (!IsAlignedDenseVecBufferGeometry(b) && !IsA5NZInsertDescriptor(b, MemorySpace::Vec))
        return std::nullopt;
    } else {
      const bool right = b->memory_space_ == MemorySpace::Right;
      if (b->compact_ != CompactMode::null ||
          b->fractal_ != (b->memory_space_ == MemorySpace::Acc ? 1024u : 512u) ||
          b->blayout_ != (right ? TileLayout::row_major : TileLayout::col_major) ||
          b->slayout_ != (right ? TileLayout::col_major : TileLayout::row_major))
        return std::nullopt;
    }
  }
  if (IsOp(call, "buffer.insert") && vector && A5NZInsertOperands(call)) return PipeType::MTE3;
  if (cast && vector && IsAlignedDenseVecBufferGeometry(buf(0)) && IsAlignedDenseVecBufferGeometry(buf(1)) &&
      buf(0)->dtype_ != buf(1)->dtype_)
    return PipeType::V;
  if (IsOp(call, "buffer.copy")) {
    if (vector && IsA5NDToNZ(buf(0), buf(1))) return PipeType::V;
    if (!vector && buf(0)->memory_space_ == MemorySpace::Mat &&
        (buf(1)->memory_space_ == MemorySpace::Left || buf(1)->memory_space_ == MemorySpace::Right))
      return PipeType::MTE1;
  }
  if (!vector && IsOp(call, "buffer.matmul")) return PipeType::M;
  const bool load = IsOp(call, "buffer.load");
  if (!load && !IsOp(call, "buffer.store")) return std::nullopt;
  const auto local = buf(load ? 3 : 0);
  const auto tensor = As<TensorType>(call->args_[load ? 0 : 3]->GetType());
  const auto offsets = As<MakeTuple>(call->args_[1]), extents = As<MakeTuple>(call->args_[2]);
  if (!tensor || tensor->tensor_view_ || tensor->shape_.size() != 2 || tensor->dtype_ != local->dtype_ ||
      !offsets || !extents || offsets->elements_.size() != 2 || extents->elements_.size() != 2)
    return std::nullopt;
  for (size_t axis = 0; axis < 2; ++axis) {
    const auto dim = As<ConstInt>(tensor->shape_[axis]), off = As<ConstInt>(offsets->elements_[axis]);
    const auto size = As<ConstInt>(extents->elements_[axis]);
    if (!dim || !off || !size || dim->value_ <= 0 || dim->value_ > 256 || off->value_ < 0 ||
        size->value_ != local->shape_[axis] || off->value_ > dim->value_ - size->value_ ||
        (axis && (off->value_ % 16 || dim->value_ % 16)))
      return std::nullopt;
  }
  if (load && ((vector && IsAlignedDenseVecBufferGeometry(local)) ||
               (!vector && local->memory_space_ == MemorySpace::Mat)))
    return PipeType::MTE2;
  if (!load && !vector && local->memory_space_ == MemorySpace::Acc && local->dtype_ == DataType::FP32)
    return PipeType::FIX;
  return std::nullopt;
}

static BufferNativeVariant SelectNativeVariant(const ir::CallPtr& call, ir::FunctionType core,
                                               const Backend* selected, const std::string& target,
                                               bool resident, SelectBacking backing) {
  const auto* execution = selected ? selected->GetExtension<LocalSyncExecutionContract>() : nullptr;
  const bool a2a3 = execution && execution->native_recipes == LocalSyncNativeRecipes::A2A3;
  const bool a5_dma = execution && execution->native_recipes == LocalSyncNativeRecipes::A5Dma;
  using ir::As;
  using ir::BufferType;
  using ir::FunctionType;
  using ir::IsOp;
  using ir::MemorySpace;
  using ir::PipeType;
  BufferNativeVariant variant;
  int64_t stage_row_bytes = 0;
  auto reject = [&](std::string reason) {
    if (variant.sync_qualified) {
      variant.sync_qualified = false;
      variant.sync_rejection_reason = std::move(reason);
    }
  };
  const auto name = BufferNativeOperation(call, backing);
  if (!name) {
    reject("Unavailable instruction contract in synchronization import: " +
           (call && call->op_ ? call->op_->name_ : std::string("<null>")));
    return variant;
  }
  std::string macro(name + 4);
  std::transform(macro.begin(), macro.end(), macro.begin(),
                 [](unsigned char c) { return c == '.' ? '_' : std::toupper(c); });
  variant.native_op = name;
  variant.macro = "pto::" + macro;
  variant.pipe = PipeType::ALL;
  if (core != FunctionType::AIC && core != FunctionType::AIV) {
    reject("Payload pipe is unavailable on the owning synchronization core");
    return variant;
  }
  const auto resident_pipe = resident && a5_dma ? ResidentPayloadPipe(call, core, *selected) : std::nullopt;
  if (a5_dma && !resident_pipe) {
    const bool load = IsOp(call, "buffer.load");
    const bool store = IsOp(call, "buffer.store");
    const auto local = (load || store) && call->args_.size() == 4
                           ? As<BufferType>(call->args_[load ? 3 : 0]->GetType())
                           : nullptr;
    const auto global = (load || store) && call->args_.size() == 4
                            ? As<ir::TensorType>(call->args_[load ? 0 : 3]->GetType())
                            : nullptr;
    const bool static_global =
        global && global->shape_.size() == 2 &&
        std::all_of(global->shape_.begin(), global->shape_.end(), [](const ir::ExprPtr& extent) {
          const auto value = ir::As<ir::ConstInt>(extent);
          return value && value->value_ > 0;
        });
    bool static_window = false;
    if (local && local->shape_.size() == 2 && static_global) {
      const auto offsets = As<ir::MakeTuple>(call->args_[1]);
      const auto extents = As<ir::MakeTuple>(call->args_[2]);
      static_window = offsets && extents && offsets->elements_.size() == 2 && extents->elements_.size() == 2;
      for (size_t axis = 0; static_window && axis < 2; ++axis) {
        const auto offset = As<ir::ConstInt>(offsets->elements_[axis]);
        const auto extent = As<ir::ConstInt>(extents->elements_[axis]);
        const auto limit = As<ir::ConstInt>(global->shape_[axis]);
        static_window = offset && extent && offset->value_ >= 0 && extent->value_ == local->shape_[axis] &&
                        extent->value_ > 0 && extent->value_ <= limit->value_ &&
                        offset->value_ <= limit->value_ - extent->value_;
      }
      if (static_window) {
        const auto columns = As<ir::ConstInt>(global->shape_[1])->value_;
        const auto column_offset = As<ir::ConstInt>(offsets->elements_[1])->value_;
        constexpr int64_t kFp32ElementsPerBlock = 32 / kFp32Bytes;
        static_window = columns % kFp32ElementsPerBlock == 0 && column_offset % kFp32ElementsPerBlock == 0;
      }
    }
    // Keep the initial native encoding within a small, fully static window;
    // larger transfers need independent instruction-field qualification.
    const bool bounded =
        static_global && local && local->shape_.size() == 2 &&
        __int128(As<ir::ConstInt>(global->shape_[0])->value_) * As<ir::ConstInt>(global->shape_[1])->value_ <=
            kA5DmaPilotBytes / kFp32Bytes &&
        __int128(local->shape_[0]) * local->shape_[1] <= kA5DmaPilotBytes / kFp32Bytes;
    if (!(core == FunctionType::AIV && local && static_global && static_window && bounded &&
          !global->tensor_view_ && global->dtype_ == DataType::FP32 && local->dtype_ == DataType::FP32 &&
          IsAlignedDenseVecBufferGeometry(local) && local->shape_ == local->valid_shape_ &&
          call->kwargs_.empty() && call->attrs_.empty())) {
      reject("A5 synchronization supports only static full-valid FP32 AIV Vec DMA");
    }
  }
  if (CachedBufferGmReadOperand(call)) {
    if (!a2a3) reject("Blocking GM scalar access is qualified only for A2/A3, got '" + target + "'");
    variant.pipe = PipeType::S;
    variant.variant_id = "gm_cached_scalar_read";
    variant.produces_ready_scalar = true;
    variant.requires_read_only_gm = true;
    variant.signal_free_certified = a2a3;
  } else if (IsOp(call, "buffer.read") || IsOp(call, "buffer.write")) {
    if (!(core == FunctionType::AIV && a2a3))
      reject("Blocking local scalar access is qualified only for A2/A3 AIV Vec storage");
    variant.pipe = PipeType::S;
    variant.variant_id = IsOp(call, "buffer.read") ? "aiv_scalar_read" : "aiv_scalar_write";
    variant.produces_ready_scalar = IsOp(call, "buffer.read");
    variant.signal_free_certified = a2a3;
  } else if (IsOp(call, "buffer.load") || IsOp(call, "buffer.store")) {
    const bool load = IsOp(call, "buffer.load");
    const auto gm_tensor = As<ir::TensorType>(call->args_[load ? 0 : 3]->GetType());
    if (SupportsBufferScalarTransfer(call->args_, load)) {
      if (!(core == FunctionType::AIV && a2a3))
        reject("Scalar point Buffer DMA requires qualified A2/A3 AIV execution");
      variant.variant_id = load ? "aiv_scalar_load" : "aiv_scalar_store";
      variant.signal_free_certified = a2a3;
    } else if (gm_tensor && gm_tensor->shape_.size() == 1) {
      if (!(core == FunctionType::AIV && a2a3 && SupportsBufferVector1DTransfer(call->args_, load)))
        reject("Rank-one Buffer DMA requires a qualified A2/A3 AIV vector 1D transfer contract");
      variant.variant_id = load ? "aiv_vec_1d_load" : "aiv_vec_1d_store";
      variant.signal_free_certified = a2a3;
    } else {
      variant.signal_free_certified = a2a3 || (a5_dma && variant.sync_qualified);
      if (a5_dma && variant.sync_qualified) {
        variant.variant_id = load ? "aiv_fp32_dma_load" : "aiv_fp32_dma_store";
      }
    }
    const auto local = As<BufferType>(call->args_[load ? 3 : 0]->GetType());
    if (!(local && (local->memory_space_ == MemorySpace::Vec ||
                    local->memory_space_ == (load ? MemorySpace::Mat : MemorySpace::Acc)))) {
      reject("Only GM/Mat, Acc/GM and GM/Vec DMA contracts are qualified");
      return variant;
    }
    variant.pipe = load                                       ? PipeType::MTE2
                   : local->memory_space_ == MemorySpace::Vec ? PipeType::MTE3
                                                              : PipeType::FIX;
    if (!load && gm_tensor && gm_tensor->shape_.size() == 5) {
      const auto descriptor = ir::DescribeBlockedStore(local, gm_tensor, As<ir::MakeTuple>(call->args_[1]),
                                                       As<ir::MakeTuple>(call->args_[2]));
      const bool scaled = ir::GetOptionalDoubleKwarg(call->kwargs_, "pre_quant").has_value();
      if (!descriptor ||
          !SupportsBlockedAccStore(selected, core, *descriptor, local->dtype_, gm_tensor->dtype_, scaled)) {
        reject("Blocked Acc store requires a qualified A2/A3 FIXPIPE geometry and conversion");
      }
      variant.variant_id = descriptor && descriptor->layout == ir::BlockedStoreLayout::NZ
                               ? "aic_acc_nz_store"
                               : "aic_acc_nc1hwc0_store";
      variant.signal_free_certified = a2a3;
    }
    if ((a2a3 || a5_dma) && local->memory_space_ == MemorySpace::Vec) {
      variant.vec_first_element = VecFirstElement::NonEmptyTransfer;
    }
    if (!load && call->GetKwarg<int>("atomic", 0) != 0) {
      const auto tensor = As<ir::TensorType>(call->args_[3]->GetType());
      if (!(a2a3 && tensor &&
            SupportsBufferStoreMode(call->GetKwarg<int>("atomic", 0), local->memory_space_, local->dtype_,
                                    tensor->dtype_))) {
        reject("Atomic store requires the qualified A2/A3 FP32 Acc writeback");
      }
      variant.variant_id = "aic_atomic_acc_store";
      variant.signal_free_certified = a2a3;
    }
  } else if (IsOp(call, "buffer.copy") || IsOp(call, "buffer.extract")) {
    const bool extract = IsOp(call, "buffer.extract");
    const auto source = As<BufferType>(call->args_[0]->GetType());
    const auto destination = As<BufferType>(call->args_[extract ? 3 : 1]->GetType());
    if (source && destination && source->memory_space_ == MemorySpace::Vec &&
        destination->memory_space_ == MemorySpace::Vec) {
      variant.pipe = PipeType::V;
      if (!extract) {
        if (!resident_pipe && !(a2a3 && core == FunctionType::AIV && SupportsA2A3VecCopyDescriptor(source))) {
          reject("Vec copy needs full static dense A2/A3 AIV block-burst geometry or a qualified "
                 "minimum-padded row prefix or contiguous FP32 column");
        }
        variant.variant_id = "aiv_vec_copy";
        variant.signal_free_certified = a2a3;
      } else {
        variant.variant_id = "aiv_vec";
      }
    } else {
      if (!(source && destination && source->memory_space_ == MemorySpace::Mat &&
            (destination->memory_space_ == MemorySpace::Left ||
             destination->memory_space_ == MemorySpace::Right))) {
        reject("Only Mat to operand-buffer or Vec to Vec movement is qualified");
        return variant;
      }
      variant.pipe = PipeType::MTE1;
      variant.variant_id = extract ? "aic_mat_extract" : "aic_mat_copy";
      variant.signal_free_certified = a2a3;
      if (a2a3 && !extract && destination->memory_space_ == MemorySpace::Left && source->shape_[0] == 1 &&
          source->blayout_ == ir::TileLayout::row_major) {
        const bool row_descriptors =
            IsCubeOperandDtype(source->dtype_) && source->slayout_ == ir::TileLayout::none_box &&
            source->fractal_ == 512 && destination->blayout_ == ir::TileLayout::col_major &&
            destination->slayout_ == ir::TileLayout::row_major && destination->fractal_ == 512 &&
            source->compact_ == ir::CompactMode::null && destination->compact_ == ir::CompactMode::null &&
            source->pad_ == ir::PadValue::null && destination->pad_ == ir::PadValue::null &&
            source->valid_shape_[0] == 1;
        const auto width = row_descriptors
                               ? CubeStageRowBytes(source->dtype_, source->shape_[1], source->valid_shape_[1])
                               : std::nullopt;
        if (width) {
          stage_row_bytes = *width;
          variant.variant_id = "aic_mat_to_left_row";
        } else {
          reject("A2/A3 Mat-to-Left row staging requires static valid K and 512-byte physical blocks");
        }
      }
    }
  } else if (IsOp(call, "buffer.insert")) {
    const auto source = As<BufferType>(call->args_[0]->GetType());
    const auto destination = As<BufferType>(call->args_[3]->GetType());
    if (source && source->memory_space_ == MemorySpace::Vec) {
      if (!resident_pipe && !(core == FunctionType::AIV && a2a3 &&
                              SupportsA2A3VecInsert(source, destination, call->args_[1], call->args_[2]))) {
        reject("Vec insertion requires qualified A2/A3 AIV ND geometry");
      }
      variant.pipe = PipeType::V;
      variant.variant_id = "aiv_vec";
    } else {
      if (!(source && destination && source->memory_space_ == MemorySpace::Acc &&
            destination->memory_space_ == MemorySpace::Mat)) {
        reject("Only static ND Vec and Acc to Mat FIXPIPE insertions are qualified");
        return variant;
      }
      if (call->GetKwarg<bool>("pre_relu", false)) {
        if (!(a2a3 && core == FunctionType::AIC &&
              ClassifyA2A3AccReluInsert(source, destination, call->args_[1], call->args_[2]))) {
          reject("FIXPIPE pre_relu insertion requires qualified A2/A3 AIC geometry");
        }
      }
      variant.pipe = PipeType::FIX;
      variant.variant_id = "aic_acc_to_mat_fix";
      variant.signal_free_certified = a2a3;
    }
  } else if (IsOp(call, "buffer.matmul") || IsOp(call, "buffer.matmul_acc")) {
    variant.pipe = PipeType::M;
    variant.variant_id = "aic_mmad";
    variant.signal_free_certified = a2a3;
    const auto lhs = As<BufferType>(call->args_[0]->GetType());
    const auto rhs = As<BufferType>(call->args_[1]->GetType());
    const auto dst = As<BufferType>(call->args_[2]->GetType());
    if (selected) {
      const auto support = selected->CheckOpSupport(call);
      if (support.status == OpSupportStatus::Unsupported) reject(support.reason);
    }
    if (lhs && rhs && dst && lhs->valid_shape_.size() == 2 && rhs->valid_shape_.size() == 2 &&
        dst->valid_shape_.size() == 2) {
      const auto active = [](int64_t value) {
        return value < 0 ? std::nullopt : std::optional<int64_t>{value};
      };
      const auto m = active(lhs->valid_shape_[0]), k = active(lhs->valid_shape_[1]);
      const auto rhs_k = active(rhs->valid_shape_[0]), n = active(rhs->valid_shape_[1]);
      for (auto extent : {m, k, rhs_k, n}) {
        if (extent && !IsCubeActiveExtent(*extent))
          reject("Matmul has a static active extent outside [1,4095]");
      }
      if (!CubeActiveExtentsAgree(k, rhs_k) || !CubeActiveExtentsAgree(m, active(dst->valid_shape_[0])) ||
          !CubeActiveExtentsAgree(n, active(dst->valid_shape_[1]))) {
        reject("Matmul active M/N/K must describe a common product");
      }
      if (a2a3 && !HasA2A3MatmulRowBacking(lhs->valid_shape_[0], lhs->shape_[0], dst->shape_[0]))
        reject("A2/A3 TMATMUL with active M=1 requires 16 physical rows in Left and Acc");
    }
    variant.accumulator_size_eligible =
        a2a3 && lhs && rhs && dst && lhs->memory_space_ == MemorySpace::Left &&
        rhs->memory_space_ == MemorySpace::Right && dst->memory_space_ == MemorySpace::Acc &&
        IsCubeActiveExtent(lhs->shape_[0]) && IsCubeActiveExtent(lhs->shape_[1]) &&
        IsCubeActiveExtent(rhs->shape_[1]) && lhs->shape_[1] == rhs->shape_[0] &&
        dst->shape_[0] == lhs->shape_[0] && dst->shape_[1] == rhs->shape_[1] &&
        (lhs->shape_[0] / 16) * (rhs->shape_[1] / 16) >= 10;
  } else {
    if (const auto conversion = FindBufferConversionRecipe(call->op_->name_)) {
      if (conversion->kind == BufferConversionKind::CompareScalar) {
        reject("buffer.cmps (TCMPS) has unaudited MTE1->S native claim and 256-byte repeat rounding");
      } else if (conversion->kind != BufferConversionKind::Cast &&
                 conversion->kind != BufferConversionKind::FillPad &&
                 conversion->kind != BufferConversionKind::Compare &&
                 conversion->kind != BufferConversionKind::Select &&
                 conversion->kind != BufferConversionKind::SelectScalar) {
        reject("Synchronization conversion import requires a qualified AIV conversion variant");
      }
      if (conversion->kind == BufferConversionKind::Compare) {
        variant.variant_id = "aiv_cmp";
        variant.signal_free_certified = a2a3;
      } else if (conversion->kind == BufferConversionKind::Select) {
        const bool partial = std::string_view(name) == "pto.tpartsel";
        variant.variant_id =
            partial ? "aiv_partsel" : (backing == SelectBacking::Unknown ? "aiv_sel_family" : "aiv_sel");
        variant.signal_free_certified = a2a3;
        if (partial) {
          const auto dst = As<BufferType>(call->args_.back()->GetType());
          // Pinned FP32 VSEL uses count mode and advances each native
          // repeat by eight 32-byte blocks. Start with at most four repeats.
          if (!a2a3 || !dst || dst->valid_shape_.size() != 2 || dst->valid_shape_[1] <= 0 ||
              dst->valid_shape_[1] > 256 || dst->valid_shape_[1] % 64 != 0)
            reject("Partial select AutoSync requires A2/A3 FP32 complete 64-lane repeats up to 256 columns");
        }
      } else if (conversion->kind == BufferConversionKind::SelectScalar) {
        variant.variant_id = "aiv_sels";
      }
    }
    variant.pipe = PipeType::V;
  }
  if (IsOp(call, "buffer.ci_workspace")) {
    if (!(a2a3 && core == FunctionType::AIV))
      reject("Buffer sequence generation requires A2/A3 AIV explicit workspace form");
    variant.variant_id = "aiv_ci_workspace";
    variant.signal_free_certified = a2a3;
  } else if (IsOp(call, "buffer.ci")) {
    reject("Synchronization import requires explicit workspace buffer.ci_workspace");
  }
  if (IsOp(call, "buffer.concat")) {
    if (!(a2a3 && core == FunctionType::AIV))
      reject("Buffer concat requires the qualified A2/A3 AIV implementation");
    variant.variant_id = "aiv_full_blocks";
    variant.signal_free_certified = a2a3;
  }
  if (IsOp(call, "buffer.cast")) {
    const auto source = As<BufferType>(call->args_[0]->GetType());
    const auto target_type = As<BufferType>(call->args_[1]->GetType());
    variant.variant_id = "aiv_cast";
    variant.signal_free_certified = a2a3;
    if (source && target_type &&
        ((source->dtype_ == DataType::BF16 && target_type->dtype_ == DataType::FP32) ||
         (source->dtype_ == DataType::FP32 && target_type->dtype_ == DataType::BF16))) {
      if (!a2a3 && !resident_pipe)
        reject("Direct BF16/FP32 conversion requires a qualified native implementation");
      if (IsAlignedDenseVecBufferGeometry(source, source->pad_) &&
          IsAlignedDenseVecBufferGeometry(target_type, target_type->pad_)) {
        variant.vec_first_element = VecFirstElement::NonEmptyOperands;
      }
    }
  }
  if (IsOp(call, "buffer.fillpad")) {
    if (!(a2a3 && core == FunctionType::AIV))
      reject("FillPad requires the qualified A2/A3 AIV implementation");
    variant.variant_id = "aiv_non_byte_fillpad";
    variant.signal_free_certified = a2a3;
    const auto source = As<BufferType>(call->args_[0]->GetType());
    const auto destination = As<BufferType>(call->args_[1]->GetType());
    if (source && destination && IsAlignedDenseVecBufferGeometry(source, source->pad_) &&
        IsAlignedDenseVecBufferGeometry(destination, destination->pad_)) {
      variant.vec_first_element = VecFirstElement::NonEmptyOperands;
    }
  }
  if (IsOp(call, "buffer.rsqrt") || IsOp(call, "buffer.rsqrt_workspace")) {
    if (!a2a3) reject("Rsqrt requires a qualified native implementation");
    variant.variant_id = IsOp(call, "buffer.rsqrt_workspace") ? "aiv_rsqrt_workspace" : "aiv_rsqrt";
    variant.signal_free_certified = a2a3;
  }
  if (const auto row = FindBufferAxisRecipe(call->op_->name_); row && row->reduction && row->axis == 1) {
    if (!a2a3) reject("FP32 row reduction requires a qualified native implementation");
    const auto src = As<BufferType>(call->args_[0]->GetType());
    const bool fp32_row_reduction =
        core == FunctionType::AIV && src && src->dtype_ == DataType::FP32 &&
        (IsOp(call, "buffer.row_sum") || IsOp(call, "buffer.row_max") || IsOp(call, "buffer.row_min"));
    if (fp32_row_reduction) {
      variant.variant_id = "aiv_fp32_row_reduce";
      variant.signal_free_certified = a2a3;
    }
    const auto scratch = As<BufferType>(call->args_[1]->GetType());
    const auto dst = As<BufferType>(call->args_.back()->GetType());
    if (fp32_row_reduction && IsAlignedDenseVecBufferGeometry(src) &&
        IsAlignedDenseVecBufferGeometry(scratch) && IsColumnVectorBufferGeometry(dst)) {
      constexpr int64_t kElementsPerRepeat = 256 / 4;
      const auto columns = src->valid_shape_[1] < 0 ? src->shape_[1] : src->valid_shape_[1];
      if (columns <= kElementsPerRepeat) {
        variant.vec_first_element = VecFirstElement::RowReductionWithoutScratch;
      } else if (columns >= 2 * kElementsPerRepeat && scratch->shape_[1] >= kElementsPerRepeat) {
        variant.vec_first_element = VecFirstElement::NonEmptyOperands;
      }
    }
  }
  if (IsOp(call, "buffer.col_expand_mul")) {
    if (!a2a3) reject("Column broadcast requires a qualified native implementation");
    variant.variant_id = "aiv_col_expand_mul";
    variant.signal_free_certified = a2a3;
    variant.vec_first_element = VecFirstElement::NonEmptyOperands;
  }
  if (core == FunctionType::AIV && a2a3) {
    if (const auto* recipe = FindBufferElementwiseRecipe(call->op_->name_)) {
      const bool has_workspace = std::any_of(recipe->inputs.begin(), recipe->inputs.end(), [](const auto& in) {
        return in.kind == BufferElementwiseOperandKind::Workspace;
      });
      // Signal-freedom is a positive property of the audited recipe (default false);
      // unaudited recipes stay signal_free_certified=false and fail closed to Unknown.
      if (recipe->signal_free_a2a3) {
        variant.signal_free_certified = true;
      }
      if (recipe->types == BufferElementwiseTypePolicy::DenseFillVec) {
        const auto destination = As<BufferType>(call->args_.back()->GetType());
        if (destination && IsAlignedDenseVecBufferGeometry(destination, destination->pad_)) {
          variant.vec_first_element = VecFirstElement::NonEmptyOperands;
        }
      } else if (!has_workspace &&
                 (recipe->types == BufferElementwiseTypePolicy::DenseFP32 ||
                  recipe->types == BufferElementwiseTypePolicy::MatchingVec) &&
                 std::all_of(call->args_.begin(), call->args_.end(), [&](const auto& operand) {
                   if (const auto type = As<BufferType>(operand->GetType())) {
                     const bool ok_dtype =
                         recipe->types == BufferElementwiseTypePolicy::MatchingVec ||
                         type->dtype_ == DataType::FP32;
                     return ok_dtype && IsAlignedDenseVecBufferGeometry(type, type->pad_);
                   }
                   return As<ir::ScalarType>(operand->GetType()) != nullptr;
                 })) {
        variant.vec_first_element = VecFirstElement::NonEmptyOperands;
      }
    }
  }
  const auto* axis = FindBufferAxisRecipe(call->op_->name_);
  if (axis && a2a3 && variant.sync_qualified) {
    ValidateA2A3BufferAxisEncoding(*axis, call);
  }
  if (axis && !axis->reduction && axis->axis == 1) {
    if (!(a2a3 && core == FunctionType::AIV && (axis->explicit_workspace || axis->explicit_workspace_op))) {
      reject(std::string(axis->explicit_workspace ? "Row broadcast explicit workspace requires"
                                                  : "Row broadcast implicit effects require") +
             " a qualified native implementation");
    } else {
      variant.variant_id = axis->explicit_workspace ? "aiv_row_broadcast_explicit" : "aiv_row_broadcast_implicit";
      variant.vec_first_element = VecFirstElement::NonEmptyOperands;
      const auto scratch_window = execution->row_broadcast_scratch;
      CHECK(scratch_window.begin >= 0 && scratch_window.end > scratch_window.begin)
          << "Backend target has no qualified row-broadcast scratch window";
      variant.row_broadcast_scratch = scratch_window;
      if (!axis->explicit_workspace) {
        const auto bytes = A2A3RowBroadcastWorkspaceBytes(As<BufferType>(call->args_[1]->GetType()),
                                                          As<BufferType>(call->args_.back()->GetType()),
                                                          /*explicit_workspace=*/false);
        CHECK(bytes >= 0 && bytes <= scratch_window.end - scratch_window.begin)
            << "Row-broadcast native workspace exceeds the selected backend reservation";
        const int64_t effect_end = bytes ? scratch_window.begin + bytes : scratch_window.end;
        variant.implicit_effects.push_back({MemorySpace::Vec, scratch_window.begin, effect_end,
                                            ir::BufferAccess::ReadWrite,
                                            "a2a3-row-broadcast-mode1-implicit-scratch", false,
                                            scratch_window});
      }
      variant.signal_free_certified = true;
    }
  }
  // Populate per-operand (may_read, may_write, definite_overwrite, first-element,
  // native read repeat granularity) contracts from OpRegistry + selected variant.
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto& entry = registry.GetEntry(call->op_->name_);
  variant.operand_contracts.resize(call->args_.size());
  const bool is_load = IsOp(call, "buffer.load");
  const bool is_copy_extract_mm =
      IsOp(call, "buffer.copy") || IsOp(call, "buffer.extract") || IsOp(call, "buffer.matmul");
  const bool is_matmul_acc = IsOp(call, "buffer.matmul_acc");
  const bool is_ci_ws = IsOp(call, "buffer.ci_workspace");
  const bool is_elem = FindBufferElementwiseRecipe(call->op_->name_) != nullptr;
  const bool is_conv = FindBufferConversionRecipe(call->op_->name_) != nullptr;
  const bool is_cmp = IsOp(call, "buffer.cmp") || IsOp(call, "buffer.cmps");
  for (size_t i = 0; i < call->args_.size(); ++i) {
    const auto data = entry.GetBufferArgEffect(i, call->kwargs_).data;
    const bool workspace = entry.IsWorkspaceArg(i);
    auto& contract = variant.operand_contracts[i];
    contract.access_prefix_bytes = stage_row_bytes;
    contract.may_read = (data == ir::BufferAccess::Read || data == ir::BufferAccess::ReadWrite);
    contract.may_write = (data == ir::BufferAccess::Write || data == ir::BufferAccess::ReadWrite);
    const auto buf = As<BufferType>(call->args_[i]->GetType());
    const bool local_buf = buf && buf->memory_space_ != MemorySpace::DDR;
    if (local_buf && !workspace) {
      if (is_load && data == ir::BufferAccess::Write && buf->shape_.size() >= 2) {
        contract.definite_overwrite = true;
      } else if (is_copy_extract_mm && data == ir::BufferAccess::Write) {
        contract.definite_overwrite = true;
      } else if (is_matmul_acc && data == ir::BufferAccess::ReadWrite) {
        contract.definite_overwrite = true;
      } else if ((is_ci_ws || is_elem || is_conv) && data == ir::BufferAccess::Write &&
                 i + 1 == call->args_.size()) {
        contract.definite_overwrite = true;
      }
    }
    if (local_buf && buf->memory_space_ == MemorySpace::Vec && data != ir::BufferAccess::None) {
      if (variant.vec_first_element == VecFirstElement::NonEmptyTransfer ||
          variant.vec_first_element == VecFirstElement::NonEmptyOperands ||
          (variant.vec_first_element == VecFirstElement::RowReductionWithoutScratch && i != 1)) {
        contract.witnesses_first_element = true;
      }
      // PTO-ISA 01439aa7 TCMP enables all 64 FP32 lanes per repeat (256 bytes)
      // and rounds the element count up to full 64-element repeats.
      if (is_cmp && contract.may_read && buf->dtype_ == DataType::FP32) {
        contract.read_granularity_bytes = 256;
      }
      // The A5 ND-to-NZ copy reads a full VL at the end of the row.
      // Enclose the same read for the resident TCVT implementation.
      if (resident_pipe == PipeType::V && contract.may_read) contract.read_granularity_bytes = 256;
    }
  }
  if (resident_pipe) {
    variant.pipe = *resident_pipe;
    variant.variant_id = IsOp(call, "buffer.insert") ? "aiv_nz_mat_insert" : "a5_resident_full_box";
    variant.signal_free_certified = true;
  }
  const bool vector = core == FunctionType::AIV;
  const bool qualified_scalar =
      variant.requires_read_only_gm || (vector && (IsOp(call, "buffer.read") || IsOp(call, "buffer.write")));
  const auto legal_pipe = execution ? execution->is_local_pipe : IsA2A3LocalSyncPipe;
  if (!(legal_pipe(core, variant.pipe) && (variant.pipe != PipeType::S || qualified_scalar))) {
    reject("Payload pipe is unavailable on the owning synchronization core");
  }
  return variant;
}

BufferNativeVariant SelectA5ResidentNativeVariant(const ir::CallPtr& call, ir::FunctionType core,
                                                  const Backend& selected) {
  return SelectNativeVariant(call, core, &selected, selected.GetTypeName(), true, SelectBacking::Dense);
}

BufferNativeVariant SelectBufferNativeVariant(const ir::CallPtr& call, ir::FunctionType core,
                                              const Backend* selected, const std::string& target,
                                              SelectBacking backing) {
  return SelectNativeVariant(call, core, selected, target, false, backing);
}

BufferNativeVariant SelectBufferNativeVariant(const ir::CallPtr& call, ir::FunctionType core,
                                              const Backend& selected, SelectBacking backing) {
  return SelectBufferNativeVariant(call, core, &selected, selected.GetTypeName(), backing);
}

bool IsA2A3FullRowAccStore(const ir::CallPtr& call) {
  using namespace ir;
  if (!IsOp(call, "buffer.store") || call->args_.size() != 4 || !call->kwargs_.empty() ||
      !call->attrs_.empty()) return false;
  const auto source = As<BufferType>(call->args_[0]->GetType());
  const auto output = As<TensorType>(call->args_[3]->GetType());
  if (!source || !HasPackedNdGmLayout(output) || output->shape_.size() != 2 ||
      output->dtype_ != DataType::FP32 || source->memory_space_ != MemorySpace::Acc ||
      source->dtype_ != DataType::FP32 || source->shape_.size() != 2 ||
      source->valid_shape_ != source->shape_ || source->blayout_ != TileLayout::col_major ||
      source->slayout_ != TileLayout::row_major || source->fractal_ != 1024 ||
      source->compact_ != CompactMode::null || source->pad_ != PadValue::null) return false;
  const auto width = As<ConstInt>(output->shape_[1]);
  const auto rows = source->shape_[0], columns = source->shape_[1];
  // A2/A3 TStoreAccNz2nd emits one ND block. Its matrix m/n fields and
  // packed destination pitch describe only the active rectangle.
  return width && width->value_ == columns && rows > 0 && rows <= 8192 && rows % 16 == 0 &&
         columns > 0 && columns < 4096 && columns % 16 == 0 &&
         __int128(rows) * columns * 16 <= std::numeric_limits<uint16_t>::max();
}

BufferSyncImplementation SelectBufferSyncImplementation(const ir::CallPtr& call, ir::FunctionType core,
                                                        const std::string& target, SelectBacking backing) {
  return BufferSyncImplementation::Select(call, core, FindBackendForPtoTarget(target), target, backing);
}

BufferSyncImplementation SelectBufferSyncImplementation(const ir::CallPtr& call, ir::FunctionType core,
                                                        const Backend& selected, SelectBacking backing) {
  const auto& execution = RequireLocalSyncExecutionContract(selected);
  CHECK(execution.native_recipes == LocalSyncNativeRecipes::A2A3 ||
        execution.native_recipes == LocalSyncNativeRecipes::A5Dma)
      << "Backend has no qualified Buffer synchronization instruction recipe";
  return BufferSyncImplementation::Select(call, core, &selected, selected.GetTypeName(), backing);
}

BufferSyncImplementation BufferSyncImplementation::Select(const ir::CallPtr& call, ir::FunctionType core,
                                                          const Backend* selected, const std::string& target,
                                                          SelectBacking backing) {
  auto variant = SelectBufferNativeVariant(call, core, selected, target, backing);
  CHECK(variant.sync_qualified) << variant.sync_rejection_reason;
  return BufferSyncImplementation{std::move(variant), core, target, selected};
}

std::optional<size_t> BufferSyncOperation::ReadOnlyGMOperand() const {
  if (!implementation_ || !implementation_->RequiresReadOnlyGM()) return std::nullopt;
  const auto operand = CachedBufferGmReadOperand(operation_);
  INTERNAL_CHECK_SPAN(operand && *operand < operation_->args_.size() && operation_->args_[*operand],
                      operation_->span_)
      << "Internal error: qualified cached GM read requires a source operand";
  return operand;
}

VecNativeBytePattern BufferSyncOperation::VecBytePattern(size_t argument) const {
  using ir::IsOp;
  using ir::PipeType;
  const auto& implementation = Implementation();
  const auto& call = Operation();
  if (implementation.FirstElement() == VecFirstElement::NonEmptyTransfer)
    return VecNativeBytePattern::Transfer;
  if (implementation.Pipe() == PipeType::S && (IsOp(call, "buffer.read") || IsOp(call, "buffer.write")))
    return VecNativeBytePattern::ScalarPoint;
  if (implementation.Pipe() != PipeType::V) return VecNativeBytePattern::Enclosure;
  // ND TINSERT reads exactly the active source row and writes the selected row
  // interval when the original placement proves block geometry and no overlap.
  if (IsOp(call, "buffer.insert")) return VecNativeBytePattern::InsertRow;
  // Dense broadcast and the qualified FP32 reduction inputs touch every
  // full-valid element. Scratch and reduction outputs retain their contracts.
  if (implementation.FirstElement() != VecFirstElement::Unavailable &&
      (IsOp(call, "buffer.full") ||
       (argument == 0 &&
        (IsOp(call, "buffer.row_max") || IsOp(call, "buffer.row_min") || IsOp(call, "buffer.row_sum"))))) {
    return VecNativeBytePattern::StaticDense;
  }
  // A2/A3 TFillPad.hpp: positive source rows are copied and padded. A full
  // single-row destination writes its entire row in the non-byte Vec path.
  if (argument == 1 && IsOp(call, "buffer.fillpad") &&
      implementation.FirstElement() == VecFirstElement::NonEmptyOperands) {
    return VecNativeBytePattern::PaddedSingleRow;
  }
  return VecNativeBytePattern::Enclosure;
}

void RequireBufferSyncWorkspaceSeparation(
    const BufferSyncOperation& operation,
    const std::function<std::optional<BufferSyncByteWindow>(const ir::ExprPtr&)>& window) {
  const auto& call = operation.Operation();
  const auto* axis = FindBufferAxisRecipe(call->op_->name_);
  if (axis && axis->explicit_workspace) {
    const auto& reservation = operation.Implementation().Variant().row_broadcast_scratch;
    CHECK_SPAN(reservation, call->span_) << "Selected row broadcast has no qualified scratch reservation";
    const auto scratch_limit = reservation->begin;
    const auto scratch = window(call->args_[2]);
    const auto bytes = A2A3RowBroadcastWorkspaceBytes(ir::As<ir::BufferType>(call->args_[1]->GetType()),
                                                      ir::As<ir::BufferType>(call->args_.back()->GetType()),
                                                      /*explicit_workspace=*/true);
    CHECK_SPAN(bytes > 0 && scratch && scratch->begin >= 0 && scratch->begin % 32 == 0 &&
                   scratch->end <= scratch_limit && scratch->end - scratch->begin == bytes,
               call->span_)
        << "Explicit row broadcast workspace requires a placed ordinary Vec window";
    for (size_t arg : {size_t{0}, size_t{1}, size_t{3}}) {
      const auto operand = window(call->args_[arg]);
      CHECK_SPAN(operand && (scratch->end <= operand->begin || operand->end <= scratch->begin), call->span_)
          << "Explicit row broadcast workspace overlaps or has unproved separation from a payload operand";
    }
  }
  for (const auto& implicit : operation.Implementation().ImplicitEffects()) {
    const auto reservation = implicit.reserved_workspace;
    for (size_t arg = 0; arg < call->args_.size(); ++arg) {
      if (operation.ArgumentEffects()[arg].data == ir::BufferAccess::None) continue;
      const auto& operand = call->args_[arg];
      const auto buffer = ir::As<ir::BufferType>(operand->GetType());
      const auto space = buffer ? buffer->memory_space_ : ir::MemorySpace::DDR;
      if (space != implicit.space) continue;
      const auto bound = window(operand);
      CHECK_SPAN(bound && bound->begin >= 0 && bound->end > bound->begin &&
                     (bound->end <= reservation.begin || reservation.end <= bound->begin),
                 call->span_)
          << "Native implicit workspace separation is unproved for an explicit operand";
    }
  }
}

BufferSyncOperation DescribeBufferSyncOperation(const ir::CallPtr& call, ir::FunctionType core,
                                                const Backend& selected, SelectBacking backing) {
  return BufferSyncOperation::Describe(call, core, selected, backing);
}

BufferSyncOperation DescribeBufferSyncOperation(const ir::CallPtr& call, ir::FunctionType core,
                                                const std::string& target, SelectBacking backing) {
  return BufferSyncOperation::Describe(call, core, target, backing);
}

template <typename Target>
BufferSyncOperation BufferSyncOperation::Describe(const ir::CallPtr& call, ir::FunctionType core,
                                                  const Target& target, SelectBacking backing) {
  auto& registry = ir::OpRegistry::GetInstance();
  registry.ValidateBufferCall(call);
  auto implementation = SelectBufferSyncImplementation(call, core, target, backing);
  const auto& entry = registry.GetEntry(call->op_->name_);
  std::vector<ir::BufferArgEffect> effects;
  effects.reserve(call->args_.size());
  for (size_t arg = 0; arg < call->args_.size(); ++arg)
    effects.push_back(entry.GetBufferArgEffect(arg, call->kwargs_));
  return BufferSyncOperation(call, std::move(implementation), std::move(effects), entry.GetBufferResultSpec(),
                             BufferSyncOperationKind::Payload);
}

namespace {
BufferSyncOperation CheckReadOnlyGM(BufferSyncOperation operation, bool verify_readonly_gm_in_unit) {
  CHECK_SPAN(!operation.Implementation().RequiresReadOnlyGM() || verify_readonly_gm_in_unit,
             operation.Operation()->span_)
      << "Cached Buffer GM scalar read requires invocation-wide read-only alias evidence";
  return operation;
}
}  // namespace

BufferSyncOperation QualifyBufferSyncOperation(const ir::CallPtr& call, ir::FunctionType core,
                                               const Backend& selected, bool verify_readonly_gm_in_unit,
                                               SelectBacking backing) {
  return CheckReadOnlyGM(DescribeBufferSyncOperation(call, core, selected, backing),
                         verify_readonly_gm_in_unit);
}

BufferSyncOperation QualifyBufferSyncOperation(const ir::CallPtr& call, ir::FunctionType core,
                                               const std::string& target, bool verify_readonly_gm_in_unit,
                                               SelectBacking backing) {
  return CheckReadOnlyGM(DescribeBufferSyncOperation(call, core, target, backing),
                         verify_readonly_gm_in_unit);
}

std::optional<BufferSyncOperation> QualifyBufferSyncNonPayload(const ir::CallPtr& call,
                                                               const std::string& target) {
  return BufferSyncOperation::NonPayload(call, target);
}

std::optional<BufferSyncOperation> QualifyBufferSyncNonPayload(const ir::CallPtr& call,
                                                               const Backend& selected) {
  return BufferSyncOperation::NonPayload(call, selected);
}

template <typename Target>
std::optional<BufferSyncOperation> BufferSyncOperation::NonPayload(const ir::CallPtr& call,
                                                                   const Target& target) {
  auto& registry = ir::OpRegistry::GetInstance();
  if (!call || !call->op_ || !registry.IsRegistered(call->op_->name_)) return std::nullopt;
  const auto& entry = registry.GetEntry(call->op_->name_);
  if (entry.GetIRStage() != ir::OpIRStage::Buffer) return std::nullopt;
  using ir::BufferOpRole;
  const auto role = entry.GetBufferOpRole();
  // PeerHandle and LifetimeRelease (e.g. buffer.peer_free) carry cross-core
  // lifetime semantics and must never be conflated with descriptor updates.
  if (role != BufferOpRole::Allocation && role != BufferOpRole::ViewAlias &&
      role != BufferOpRole::MetadataUpdate && role != BufferOpRole::ReadyScalar) {
    return std::nullopt;
  }
  const auto recipes = RequireLocalSyncExecutionContract(target).native_recipes;
  CHECK(recipes == LocalSyncNativeRecipes::A2A3 ||
        (recipes == LocalSyncNativeRecipes::A5Dma && ir::IsOp(call, "buffer.alloc")))
      << "Backend has no qualified Buffer synchronization descriptor recipe";
  registry.ValidateBufferCall(call);
  if (recipes == LocalSyncNativeRecipes::A5Dma) {
    const auto buffer = ir::As<ir::BufferType>(call->GetType());
    const auto valid = ir::As<ir::MakeTuple>(call->args_[0]);
    const auto address = call->args_.size() == 2 ? ir::As<ir::ConstInt>(call->args_[1]) : nullptr;
    CHECK(buffer && buffer->dtype_ == DataType::FP32 && IsAlignedDenseVecBufferGeometry(buffer) &&
          buffer->shape_ == buffer->valid_shape_ && valid && valid->elements_.empty() && address &&
          address->value_ >= 0 && address->value_ % 32 == 0 &&
          __int128(address->value_) + __int128(buffer->shape_[0]) * buffer->shape_[1] * kFp32Bytes <=
              kA5DmaPilotBytes)
        << "A5 DMA requires a placed full-valid FP32 Vec descriptor";
  }
  CHECK(call->kwargs_.empty() && call->attrs_.empty())
      << "Descriptor/scalar synchronization contract requires the existing attribute-free native recipe";
  std::vector<ir::BufferArgEffect> effects;
  for (size_t arg = 0; arg < call->args_.size(); ++arg) {
    const auto effect = entry.GetBufferArgEffect(arg, call->kwargs_);
    INTERNAL_CHECK(effect.data == ir::BufferAccess::None)
        << "Internal error: descriptor/scalar recipe unexpectedly has payload effects";
    effects.push_back(effect);
  }
  const auto result = entry.GetBufferResultSpec();
  const auto expected = role == BufferOpRole::ReadyScalar ? ir::BufferResultBehavior::Value
                        : role == BufferOpRole::Allocation ? ir::BufferResultBehavior::Allocate
                        : role == BufferOpRole::ViewAlias  ? ir::BufferResultBehavior::Alias
                                                           : ir::BufferResultBehavior::None;
  INTERNAL_CHECK(result.behavior == expected)
      << "Internal error: selected descriptor/scalar recipe disagrees with registered result behavior";
  return BufferSyncOperation(
      call, std::nullopt, std::move(effects), result,
      role == BufferOpRole::ReadyScalar ? BufferSyncOperationKind::ReadyScalar
                                        : BufferSyncOperationKind::Descriptor);
}

IsaClaimResolution ResolveIsaMacroClaims(const Backend& backend, const std::string& macro,
                                         const std::string& variant_id, bool signal_free_certified,
                                         ir::FunctionType core) {
  const auto& execution = RequireLocalSyncExecutionContract(backend);
  CHECK(execution.native_recipes == LocalSyncNativeRecipes::A2A3 ||
        execution.native_recipes == LocalSyncNativeRecipes::A5Dma)
      << "Native resource claims require a qualified instruction recipe";
  const auto declaration = backend.FindIsaMacroResources(macro);
  if (!declaration) {
    if (signal_free_certified) {
      return {IsaClaimResolutionKind::SignalFree, {}};
    }
    // Fail closed: absence from the ISA resource catalog never certifies an
    // unaudited native macro as signal-free.
    return {IsaClaimResolutionKind::Unknown, {}};
  }
  const bool recognized_signal_free =
      signal_free_certified && !variant_id.empty() &&
      std::find(declaration->signal_free_variants.begin(), declaration->signal_free_variants.end(),
                variant_id) != declaration->signal_free_variants.end();
  const bool recognized_claim_variant =
      !variant_id.empty() &&
      std::any_of(declaration->claims.begin(), declaration->claims.end(),
                  [&](const auto& claim) { return !claim.variant.empty() && claim.variant == variant_id; });
  std::vector<sync::IsaResourceClaim> result;
  for (const auto& claim : declaration->claims) {
    using sync::CoreScope;
    using sync::IsaIdSource;
    using sync::IsaResourceLifetime;
    using sync::IsaSyncMode;
    using sync::ResourceKind;
    if (std::find(claim.modes.begin(), claim.modes.end(), IsaSyncMode::Manual) == claim.modes.end()) continue;
    // Only exclude a variant-tagged claim when variant_id is explicitly recognized
    // on this declaration (either as an audited signal_free_variant or as another
    // known claim variant). Empty or unrecognized tags retain all claims (fail closed).
    if (!claim.variant.empty()) {
      if (recognized_signal_free) continue;
      if (recognized_claim_variant && claim.variant != variant_id) continue;
    }
    CHECK(claim.pool.kind == ResourceKind::PipelineEvent &&
          claim.pool.core == (core == ir::FunctionType::AIV ? CoreScope::AIV : CoreScope::AIC) &&
          claim.pool.replica == 0 && claim.pool.src != claim.pool.dst &&
          execution.is_local_pipe(core, claim.pool.src) && execution.is_local_pipe(core, claim.pool.dst) &&
          claim.source == IsaIdSource::Fixed && claim.lifetime == IsaResourceLifetime::Invocation)
        << "Unavailable native flag owner/variant binding: " << macro;
    const auto spec = backend.RequireExtension<sync::ResourceCatalog>().FindPool(claim.pool);
    CHECK(spec && std::all_of(claim.ids.begin(), claim.ids.end(), [&](uint32_t id) {
            return id < spec->capacity &&
                   (spec->legal_ids.empty() ||
                    std::find(spec->legal_ids.begin(), spec->legal_ids.end(), id) != spec->legal_ids.end());
          }))
        << "Native flag reservation is outside the selected target pool: " << macro;
    result.push_back(claim);
  }
  if (signal_free_certified) {
    CHECK(result.empty())
        << "Audited signal-free native variant conflicts with its resource declaration: " << macro;
  }
  return {result.empty() ? IsaClaimResolutionKind::SignalFree : IsaClaimResolutionKind::KnownReservations,
          std::move(result)};
}

IsaClaimResolution BufferSyncImplementation::ResolveClaims() const {
  CHECK(backend_) << "Unsupported physical target '" << target_ << "': no registered backend";
  if (variant_.variant_id == "aiv_sel_family") {
    // Resource-only callers may lack descriptor provenance. Both pinned
    // macros dispatch to TSEL_IMPL with no variadic events. Refuse if future
    // resource declarations invalidate that common certificate.
    for (const auto& [macro, variant] :
         {std::pair{"pto::TSEL", "aiv_sel"}, std::pair{"pto::TPARTSEL", "aiv_partsel"}}) {
      const auto claims =
          ResolveIsaMacroClaims(*backend_, macro, variant, variant_.signal_free_certified, core_);
      CHECK(claims.kind == IsaClaimResolutionKind::SignalFree)
          << "Select with unavailable backing requires both native macros to be signal-free";
    }
    return {IsaClaimResolutionKind::SignalFree, {}};
  }
  return ResolveIsaMacroClaims(*backend_, variant_.macro, variant_.variant_id, variant_.signal_free_certified,
                               core_);
}

std::vector<sync::IsaResourceClaim> BufferSyncImplementation::Claims() const {
  const auto resolution = ResolveClaims();
  CHECK(resolution.kind != IsaClaimResolutionKind::Unknown)
      << "Native macro '" << variant_.macro
      << "' has no resource declaration and no audited signal-free certificate";
  return resolution.claims;
}
}  // namespace pypto::backend
