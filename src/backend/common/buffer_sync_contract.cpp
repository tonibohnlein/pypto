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
#include <type_traits>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/buffer_axis_recipes.h"
#include "pypto/backend/common/buffer_conversion_recipes.h"
#include "pypto/backend/common/buffer_elementwise_recipes.h"
#include "pypto/backend/common/buffer_indexed_recipes.h"
#include "pypto/backend/common/buffer_scalar_recipes.h"
#include "pypto/backend/common/buffer_type_support.h"
#include "pypto/backend/common/buffer_view_semantics.h"
#include "pypto/backend/common/pto_native_ops.h"
#include "pypto/core/logging.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/sync/resource_catalog.h"

namespace pypto::backend {
namespace {
// PTO-ISA's A2/A3 row broadcast macro uses a fixed private UB window.
constexpr int64_t kA2A3RowBroadcastScratchBegin = 184 * 1024;
constexpr int64_t kA2A3RowBroadcastScratchEnd = 192 * 1024;
}  // namespace

static_assert(!std::is_default_constructible_v<BufferSyncImplementation>);
static_assert(!std::is_default_constructible_v<BufferSyncOperation>);
const char* BufferNativeOperation(const ir::CallPtr& call) {
  using ir::IsOp;
  if (IsOp(call, "buffer.load")) return "pto.tload";
  if (IsOp(call, "buffer.store")) return "pto.tstore";
  if (IsOp(call, "buffer.gm_read")) return "pto.load";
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
  return execution && execution->native_recipes == LocalSyncNativeRecipes::AscendA2A3;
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

bool IsA2A3FullRowAccStore(const ir::CallPtr& call) {
  using namespace ir;
  if (!IsOp(call, "buffer.store") || call->args_.size() != 4 || !call->kwargs_.empty() ||
      !call->attrs_.empty()) return false;
  const auto source = As<BufferType>(call->args_[0]->GetType());
  const auto output = As<TensorType>(call->args_[3]->GetType());
  if (!source || !output || output->tensor_view_ || output->shape_.size() != 2 ||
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
                                                        const std::string& target) {
  return BufferSyncImplementation::Select(call, core, FindBackendForPtoTarget(target), target);
}

BufferSyncImplementation SelectBufferSyncImplementation(const ir::CallPtr& call, ir::FunctionType core,
                                                        const Backend& selected) {
  const auto& execution = RequireLocalSyncExecutionContract(selected);
  CHECK(execution.native_recipes == LocalSyncNativeRecipes::AscendA2A3)
      << "Backend has no qualified Buffer synchronization instruction recipe";
  return BufferSyncImplementation::Select(call, core, &selected, selected.GetTypeName());
}

BufferSyncImplementation BufferSyncImplementation::Select(const ir::CallPtr& call, ir::FunctionType core,
                                                          const Backend* selected,
                                                          const std::string& target) {
  const auto* execution = selected ? selected->GetExtension<LocalSyncExecutionContract>() : nullptr;
  const bool a2a3 = execution && execution->native_recipes == LocalSyncNativeRecipes::AscendA2A3;
  using ir::As;
  using ir::BufferType;
  using ir::FunctionType;
  using ir::IsOp;
  using ir::MemorySpace;
  using ir::PipeType;
  CHECK(core == FunctionType::AIC || core == FunctionType::AIV)
      << "Payload pipe is unavailable on the owning synchronization core";
  const auto name = BufferNativeOperation(call);
  CHECK(name) << "Unavailable instruction contract in synchronization import: " << call->op_->name_;
  std::string macro(name + 4);
  std::transform(macro.begin(), macro.end(), macro.begin(),
                 [](unsigned char c) { return c == '.' ? '_' : std::toupper(c); });
  BufferSyncImplementation result{PipeType::ALL, "pto::" + macro, core, target, selected};
  if (IsOp(call, "buffer.gm_read")) {
    CHECK(a2a3) << "Blocking GM scalar access is qualified only for A2/A3, got '" << target << "'";
    // PTOAS lowers pto.load on the raw pointer to a cacheable blocking
    // dereference. The invocation must exclude writes to that storage.
    result.pipe_ = PipeType::S;
    result.produces_ready_scalar_ = true;
    result.requires_read_only_gm_ = true;
    result.audited_signal_free_variant_ = true;
  } else if (IsOp(call, "buffer.read") || IsOp(call, "buffer.write")) {
    CHECK(core == FunctionType::AIV && a2a3)
        << "Blocking local scalar access is qualified only for A2/A3 AIV Vec storage";
    // TGETVAL/TSETVAL select Tile::GetValue/SetValue: synchronous typed UB
    // dereferences, without GM DCache accesses, asynchronous scratch or flags.
    // Operand/coordinate validation belongs to the registered Buffer recipe.
    result.pipe_ = PipeType::S;
    result.produces_ready_scalar_ = IsOp(call, "buffer.read");
    result.audited_signal_free_variant_ = true;
  } else if (IsOp(call, "buffer.load") || IsOp(call, "buffer.store")) {
    const bool load = IsOp(call, "buffer.load");
    const auto gm_tensor = As<ir::TensorType>(call->args_[load ? 0 : 3]->GetType());
    if (SupportsBufferScalarTransfer(call->args_, load)) {
      CHECK(core == FunctionType::AIV && a2a3)
          << "Scalar point Buffer DMA requires qualified A2/A3 AIV execution";
      // An ND unit partition in either supported rank gives nBurst=1 and
      // lenBurst=4 in the selected A2/A3 b32 path. TLOAD may write a local
      // alignment tail. TSTORE transfers only the four destination bytes.
      // Conservative import covers the full local carrier.
      result.audited_signal_free_variant_ = true;
    } else if (gm_tensor && gm_tensor->shape_.size() == 1) {
      CHECK(core == FunctionType::AIV && a2a3 && SupportsBufferVector1DTransfer(call->args_, load))
          << "Rank-one Buffer DMA requires a qualified A2/A3 AIV vector 1D transfer contract";
    }
    const auto local = As<BufferType>(call->args_[load ? 3 : 0]->GetType());
    CHECK(local && (local->memory_space_ == MemorySpace::Vec ||
                    local->memory_space_ == (load ? MemorySpace::Mat : MemorySpace::Acc)))
        << "Only GM/Mat, Acc/GM and GM/Vec DMA contracts are qualified";
    result.pipe_ = load                                       ? PipeType::MTE2
                   : local->memory_space_ == MemorySpace::Vec ? PipeType::MTE3
                                                              : PipeType::FIX;
    if (a2a3 && local->memory_space_ == MemorySpace::Vec) {
      // The Vec DMA starts at the local origin. Padded ends of a load
      // do not change the guaranteed first element.
      result.vec_first_element_ = VecFirstElement::NonEmptyTransfer;
    }
    if (!load && call->GetKwarg<int>("atomic", 0) != 0) {
      const auto tensor = As<ir::TensorType>(call->args_[3]->GetType());
      CHECK(a2a3 && tensor &&
            SupportsBufferStoreMode(call->GetKwarg<int>("atomic", 0), local->memory_space_, local->dtype_,
                                    tensor->dtype_))
          << "Atomic store requires the qualified A2/A3 FP32 Acc writeback";
      // pto-isa 5487a6b0 TStore.hpp: the default two-operand Acc overload
      // brackets TStoreAcc with SetAtomicAdd/SetAtomicNone, without scratch or
      // numbered events. Native configuration applies to the subsequent issued
      // transfer; this does not complete prior GM accesses or other workers.
      // https://asc.gitcode.com/api/SIMD-API/c_api/atomic/key_features.html
      result.audited_signal_free_variant_ = true;
    }
  } else if (IsOp(call, "buffer.copy") || IsOp(call, "buffer.extract")) {
    const bool extract = IsOp(call, "buffer.extract");
    const auto source = As<BufferType>(call->args_[0]->GetType());
    const auto destination = As<BufferType>(call->args_[extract ? 3 : 1]->GetType());
    if (source && destination && source->memory_space_ == MemorySpace::Vec &&
        destination->memory_space_ == MemorySpace::Vec) {
      result.pipe_ = PipeType::V;
      if (!extract) {
        CHECK(a2a3 && core == FunctionType::AIV && SupportsA2A3VecCopyDescriptor(source))
            << "Vec copy needs full static dense A2/A3 AIV block-burst geometry or a qualified "
               "minimum-padded row prefix or contiguous FP32 column";
        // The registered Vec copy has identical descriptors. A2/A3 TMovToVec
        // selects one copy_ubuf_to_ubuf burst on PIPE_V, with no implicit
        // storage or numbered events. For a contiguous FP32 column that burst
        // rounds active rows up to one complete block, bounded by the aligned
        // allocation. The importer proves placement and BufferRuntimeValidAnalysis
        // proves full columns and bounded active rows at runtime uses.
        result.audited_signal_free_variant_ = true;
      }
    } else {
      CHECK(source && destination && source->memory_space_ == MemorySpace::Mat &&
            (destination->memory_space_ == MemorySpace::Left ||
             destination->memory_space_ == MemorySpace::Right))
          << "Only Mat to operand-buffer or Vec to Vec movement is qualified";
      result.pipe_ = PipeType::MTE1;
      result.mat_to_operand_extract_ = extract;
    }
  } else if (IsOp(call, "buffer.insert")) {
    const auto source = As<BufferType>(call->args_[0]->GetType());
    const auto destination = As<BufferType>(call->args_[3]->GetType());
    if (source && source->memory_space_ == MemorySpace::Vec) {
      CHECK(core == FunctionType::AIV && a2a3 &&
            SupportsA2A3VecInsert(source, destination, call->args_[1], call->args_[2]))
          << "Vec insertion requires qualified A2/A3 AIV ND geometry";
      // ND TINSERT uses PIPE_V block copies and a masked PIPE_V tail.
      result.pipe_ = PipeType::V;
    } else {
      CHECK(source && destination && source->memory_space_ == MemorySpace::Acc &&
            destination->memory_space_ == MemorySpace::Mat)
          << "Only static ND Vec and Acc to Mat FIXPIPE insertions are qualified";
      result.pipe_ = PipeType::FIX;
      result.acc_to_mat_insert_ = true;
    }
  } else if (IsOp(call, "buffer.matmul") || IsOp(call, "buffer.matmul_acc")) {
    result.pipe_ = PipeType::M;
    const auto lhs = As<BufferType>(call->args_[0]->GetType());
    const auto rhs = As<BufferType>(call->args_[1]->GetType());
    const auto dst = As<BufferType>(call->args_[2]->GetType());
    // Existing Mmad size qualification, not a C->I ordering fact. The analysis
    // still proves identical physical accumulator storage and no interference.
    // https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/mmad_compute/Mmad.html
    result.accumulator_size_eligible_ =
        a2a3 && lhs && rhs && dst && lhs->memory_space_ == MemorySpace::Left &&
        rhs->memory_space_ == MemorySpace::Right && dst->memory_space_ == MemorySpace::Acc &&
        lhs->shape_[0] > 0 && lhs->shape_[0] <= 4095 && lhs->shape_[1] > 0 && lhs->shape_[1] <= 4095 &&
        rhs->shape_[1] > 0 && rhs->shape_[1] <= 4095 && lhs->shape_[1] == rhs->shape_[0] &&
        dst->shape_[0] == lhs->shape_[0] && dst->shape_[1] == rhs->shape_[1] &&
        (lhs->shape_[0] / 16) * (rhs->shape_[1] / 16) >= 10;
  } else {
    if (const auto conversion = FindBufferConversionRecipe(call->op_->name_))
      CHECK(conversion->kind == BufferConversionKind::Cast ||
            conversion->kind == BufferConversionKind::FillPad)
          << "Synchronization conversion import requires a qualified AIV cast or fillpad";
    result.pipe_ = PipeType::V;
  }
  if (IsOp(call, "buffer.ci_workspace")) {
    CHECK(a2a3 && core == FunctionType::AIV)
        << "Buffer sequence generation requires A2/A3 AIV explicit workspace form";
    // pto-isa a2a3/TCI.hpp: the explicit-workspace TCI variant executes pure
    // vector instructions on explicit tmp without EVENT_ID/TMP_UB_OFFSET.
    result.audited_signal_free_variant_ = true;
  } else if (IsOp(call, "buffer.ci")) {
    CHECK(false) << "Synchronization import requires explicit workspace buffer.ci_workspace";
  }
  if (IsOp(call, "buffer.concat")) {
    CHECK(a2a3 && core == FunctionType::AIV)
        << "Buffer concat requires the qualified A2/A3 AIV implementation";
    // In pto-isa A2/A3 TConcat.hpp the ordinary three-operand overload issues
    // only UB-to-UB copies on PIPE_V for block-aligned source widths. The
    // registry excludes scalar tails and indexed forms, which use EVENT_ID0.
    result.vec_concat_full_blocks_ = true;
  }
  if (IsOp(call, "buffer.cast")) {
    const auto source = As<BufferType>(call->args_[0]->GetType());
    const auto target_type = As<BufferType>(call->args_[1]->GetType());
    if (source && target_type &&
        ((source->dtype_ == DataType::BF16 && target_type->dtype_ == DataType::FP32) ||
         (source->dtype_ == DataType::FP32 && target_type->dtype_ == DataType::BF16))) {
      // pto-isa 5487a6b0 TCvt.hpp: selected direct BF16/FP32 head/tail loops
      // consume destination valid rows/columns and explicit source/destination
      // strides, including runtime-row descriptors. Integer scratch/event
      // branches are not selected. Retain existing conservative catalog claims.
      CHECK(a2a3) << "Direct BF16/FP32 conversion requires a qualified native implementation";
      if (IsAlignedDenseVecBufferGeometry(source, source->pad_) &&
          IsAlignedDenseVecBufferGeometry(target_type, target_type->pad_)) {
        result.vec_first_element_ = VecFirstElement::NonEmptyOperands;
      }
    }
  }
  if (IsOp(call, "buffer.fillpad")) {
    CHECK(a2a3 && core == FunctionType::AIV) << "FillPad requires the qualified A2/A3 AIV implementation";
    // The 2/4-byte Vec branch of A2/A3 TFillPad.hpp uses copies and vector
    // duplication on explicit operands. The one-byte helper with a private
    // V-to-S event is excluded by the registered dtype contract.
    result.vec_fillpad_non_byte_ = true;
    const auto source = As<BufferType>(call->args_[0]->GetType());
    const auto destination = As<BufferType>(call->args_[1]->GetType());
    if (source && destination && IsAlignedDenseVecBufferGeometry(source, source->pad_) &&
        IsAlignedDenseVecBufferGeometry(destination, destination->pad_)) {
      // With an active source, the explicit copy starts with its first
      // element and writes the first element of the padded destination.
      result.vec_first_element_ = VecFirstElement::NonEmptyOperands;
    }
  }
  if (IsOp(call, "buffer.rsqrt") || IsOp(call, "buffer.rsqrt_workspace")) {
    CHECK(a2a3) << "Rsqrt requires a qualified native implementation";
    // pto-isa 5487a6b0 TUnaryOp.hpp: the admitted two-operand default
    // TRSQRT_IMPL invokes TUNARY_IMPL<RsqrtOp> / vrsqrt, and the explicit
    // high-precision TRSQRT_IMPL uses vector_dup/vsqrt/vmul/vdiv on explicit tmp.
    // Neither uses hidden temporary or numbered-event operations.
    result.audited_signal_free_variant_ = true;
  }
  if (const auto row = FindBufferAxisRecipe(call->op_->name_); row && row->reduction && row->axis == 1) {
    CHECK(a2a3) << "FP32 row reduction requires a qualified native implementation";
    // PTO-ISA 45435c06 TRowSum, TRowMax and TRowMin dispatch FP32 to TRowReduceInstr on PIPE_V.
    // The explicit scratch and ordinary payload effects remain in the model.
    // The fixed V/S events in the macro catalog belong to the integer overload.
    const auto src = As<BufferType>(call->args_[0]->GetType());
    result.vec_fp32_row_reduction_ =
        core == FunctionType::AIV && src && src->dtype_ == DataType::FP32 &&
        (IsOp(call, "buffer.row_sum") || IsOp(call, "buffer.row_max") || IsOp(call, "buffer.row_min"));
    const auto scratch = As<BufferType>(call->args_[1]->GetType());
    const auto dst = As<BufferType>(call->args_.back()->GetType());
    if (result.vec_fp32_row_reduction_ && IsAlignedDenseVecBufferGeometry(src) &&
        IsAlignedDenseVecBufferGeometry(scratch) && IsColumnVectorBufferGeometry(dst)) {
      // FP32 within one repeat uses OneRepeatProc and does not access tmp.
      // Two complete repeats always write tmp[0] through FillTmp or an
      // optimized reduction. Dynamic row reductions require full columns.
      constexpr int64_t kElementsPerRepeat = 256 / 4;
      const auto columns = src->valid_shape_[1] < 0 ? src->shape_[1] : src->valid_shape_[1];
      if (columns <= kElementsPerRepeat) {
        result.vec_first_element_ = VecFirstElement::RowReductionWithoutScratch;
      } else if (columns >= 2 * kElementsPerRepeat && scratch->shape_[1] >= kElementsPerRepeat) {
        result.vec_first_element_ = VecFirstElement::NonEmptyOperands;
      }
    }
  }
  if (IsOp(call, "buffer.col_expand_mul")) {
    CHECK(a2a3) << "Column broadcast requires a qualified native implementation";
    // FP32 row-major TColExpandMul selects NormMode for fixed full columns
    // and CountMode for dynamic valid metadata. Both issue VMUL over explicit
    // inputs/output without temporary storage or numbered events. CountMode
    // sets the column count mask, loops active rows and restores mask state.
    // Runtime metadata relations and a positive-row guard are checked at the
    // function boundary by BufferRuntimeValidAnalysis; -1 fields prove none.
    // pto-isa 5487a6b0: a2a3/TColExpandMul.hpp and TColExpandBinOp.hpp.
    result.audited_signal_free_variant_ = true;
    result.vec_first_element_ = VecFirstElement::NonEmptyOperands;
  }
  if ((IsOp(call, "buffer.full") || IsOp(call, "buffer.add")) && a2a3) {
    const auto destination = As<BufferType>(call->args_.back()->GetType());
    if (destination && IsAlignedDenseVecBufferGeometry(destination, destination->pad_)) {
      // Dense scalar broadcast and addition operate on the first active element.
      result.vec_first_element_ = VecFirstElement::NonEmptyOperands;
    }
  }
  if (core == FunctionType::AIV && a2a3 &&
      (IsOp(call, "buffer.mul") || IsOp(call, "buffer.muls") || IsOp(call, "buffer.adds") ||
       IsOp(call, "buffer.sqrt") || IsOp(call, "buffer.recip") || IsOp(call, "buffer.sub") ||
       IsOp(call, "buffer.maximum") || IsOp(call, "buffer.exp"))) {
    // Selected FP32 ND pointwise kernels issue their mask/repeat from the
    // first element of every active data operand, without temporary effects.
    const auto recipe = FindBufferElementwiseRecipe(call->op_->name_);
    if (recipe && std::all_of(call->args_.begin(), call->args_.end(), [](const auto& operand) {
          if (const auto type = As<BufferType>(operand->GetType())) {
            return type->dtype_ == DataType::FP32 && IsAlignedDenseVecBufferGeometry(type, type->pad_);
          }
          return As<ir::ScalarType>(operand->GetType()) != nullptr;
        })) {
      result.vec_first_element_ = VecFirstElement::NonEmptyOperands;
    }
  }
  const auto* axis = FindBufferAxisRecipe(call->op_->name_);
  if (axis && a2a3) {
    ValidateA2A3BufferAxisEncoding(*axis, call);
  }
  if (axis && !axis->reduction && axis->axis == 1) {
    CHECK(a2a3 && core == FunctionType::AIV && (axis->explicit_workspace || axis->explicit_workspace_op))
        << (axis->explicit_workspace ? "Row broadcast explicit workspace requires"
                                     : "Row broadcast implicit effects require")
        << " a qualified native implementation";
    // PTO-ISA 45435c06: both overloads use the same FP32 Mode1 helper.
    // The three-argument overload points into TMP_UB_OFFSET. The four-argument
    // overload supplies the same broadcast/read workspace as an explicit tile.
    // Nonempty Mode1 reads the first matrix and column elements, writes the
    // first destination element, and broadcasts from the base of an explicit
    // workspace when supplied. The private scratch below remains an enclosure.
    result.vec_first_element_ = VecFirstElement::NonEmptyOperands;
    if (!axis->explicit_workspace) {
      const auto bytes = A2A3RowBroadcastWorkspaceBytes(As<BufferType>(call->args_[1]->GetType()),
                                                        As<BufferType>(call->args_.back()->GetType()),
                                                        /*explicit_workspace=*/false);
      const int64_t effect_end = bytes ? kA2A3RowBroadcastScratchBegin + bytes : kA2A3RowBroadcastScratchEnd;
      result.implicit_effects_.push_back({MemorySpace::Vec, kA2A3RowBroadcastScratchBegin, effect_end,
                                          ir::BufferAccess::ReadWrite,
                                          "a2a3-row-broadcast-mode1-implicit-scratch", false,
                                          {kA2A3RowBroadcastScratchBegin, kA2A3RowBroadcastScratchEnd}});
    }
    // These six selected wrappers and their shared Mode1 helper contain
    // PIPE_V barriers, but no SET/WAIT or compiler-allocated event operations.
    // This positive source audit, not absence from the signal catalog, supplies
    // the no-numbered-event premise for ADD/SUB/MUL/DIV/MAX/MIN.
    result.audited_signal_free_variant_ = true;
  }
  const bool vector = core == FunctionType::AIV;
  const bool qualified_scalar =
      result.RequiresReadOnlyGM() || (vector && (IsOp(call, "buffer.read") || IsOp(call, "buffer.write")));
  // Without a target contract the importer can only analyze the abstract pipe assignment.
  const auto legal_pipe = execution ? execution->is_local_pipe : IsA2A3LocalSyncPipe;
  CHECK(legal_pipe(core, result.pipe_) && (result.pipe_ != PipeType::S || qualified_scalar))
      << "Payload pipe is unavailable on the owning synchronization core";
  return result;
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
    const auto scratch = window(call->args_[2]);
    const auto bytes = A2A3RowBroadcastWorkspaceBytes(ir::As<ir::BufferType>(call->args_[1]->GetType()),
                                                      ir::As<ir::BufferType>(call->args_.back()->GetType()),
                                                      /*explicit_workspace=*/true);
    CHECK_SPAN(bytes > 0 && scratch && scratch->begin >= 0 && scratch->begin % 32 == 0 &&
                   scratch->end <= kA2A3RowBroadcastScratchBegin && scratch->end - scratch->begin == bytes,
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
                                                const Backend& selected) {
  return BufferSyncOperation::Describe(call, core, selected);
}

BufferSyncOperation DescribeBufferSyncOperation(const ir::CallPtr& call, ir::FunctionType core,
                                                const std::string& target) {
  return BufferSyncOperation::Describe(call, core, target);
}

template <typename Target>
BufferSyncOperation BufferSyncOperation::Describe(const ir::CallPtr& call, ir::FunctionType core,
                                                  const Target& target) {
  auto& registry = ir::OpRegistry::GetInstance();
  registry.ValidateBufferCall(call);
  auto implementation = SelectBufferSyncImplementation(call, core, target);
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
                                               const Backend& selected, bool verify_readonly_gm_in_unit) {
  return CheckReadOnlyGM(DescribeBufferSyncOperation(call, core, selected), verify_readonly_gm_in_unit);
}

BufferSyncOperation QualifyBufferSyncOperation(const ir::CallPtr& call, ir::FunctionType core,
                                               const std::string& target, bool verify_readonly_gm_in_unit) {
  return CheckReadOnlyGM(DescribeBufferSyncOperation(call, core, target), verify_readonly_gm_in_unit);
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
  using ir::IsOp;
  const bool query = IsOp(call, "buffer.get_block_idx") || IsOp(call, "buffer.get_block_num") ||
                     IsOp(call, "buffer.get_subblock_idx");
  const bool allocation = IsOp(call, "buffer.alloc") || IsOp(call, "buffer.alloc_multi");
  const bool alias =
      IsOp(call, "buffer.subview") || IsOp(call, "buffer.reshape") || IsOp(call, "buffer.slot");
  const bool setter = IsOp(call, "buffer.set_validshape");
  if (!query && !allocation && !alias && !setter) return std::nullopt;
  CHECK(RequireLocalSyncExecutionContract(target).native_recipes == LocalSyncNativeRecipes::AscendA2A3)
      << "Backend has no qualified Buffer synchronization descriptor recipe";
  auto& registry = ir::OpRegistry::GetInstance();
  registry.ValidateBufferCall(call);
  CHECK(call->kwargs_.empty() && call->attrs_.empty())
      << "Descriptor/scalar synchronization contract requires the existing attribute-free native recipe";
  const auto& entry = registry.GetEntry(call->op_->name_);
  std::vector<ir::BufferArgEffect> effects;
  for (size_t arg = 0; arg < call->args_.size(); ++arg) {
    const auto effect = entry.GetBufferArgEffect(arg, call->kwargs_);
    INTERNAL_CHECK(effect.data == ir::BufferAccess::None)
        << "Internal error: descriptor/scalar recipe unexpectedly has payload effects";
    effects.push_back(effect);
  }
  const auto result = entry.GetBufferResultSpec();
  const auto expected = query        ? ir::BufferResultBehavior::Value
                        : allocation ? ir::BufferResultBehavior::Allocate
                        : alias      ? ir::BufferResultBehavior::Alias
                                     : ir::BufferResultBehavior::None;
  INTERNAL_CHECK(result.behavior == expected)
      << "Internal error: selected descriptor/scalar recipe disagrees with registered result behavior";
  return BufferSyncOperation(
      call, std::nullopt, std::move(effects), result,
      query ? BufferSyncOperationKind::ReadyScalar : BufferSyncOperationKind::Descriptor);
}

std::vector<sync::IsaResourceClaim> BufferSyncImplementation::Claims() const {
  CHECK(backend_) << "Unsupported physical target '" << target_ << "': no registered backend";
  const auto& execution = RequireLocalSyncExecutionContract(*backend_);
  CHECK(execution.native_recipes == LocalSyncNativeRecipes::AscendA2A3)
      << "Native resource claims require a qualified instruction recipe";
  const auto declaration = backend_->FindIsaMacroResources(macro_);
  if (audited_signal_free_variant_) {
    CHECK(!declaration || declaration->claims.empty())
        << "Audited signal-free native variant conflicts with its resource declaration";
    return {};
  }
  std::vector<sync::IsaResourceClaim> result;
  if (!declaration) return result;  // Only the selected, audited variants above.
  for (const auto& claim : declaration->claims) {
    using sync::CoreScope;
    using sync::IsaIdSource;
    using sync::IsaResourceLifetime;
    using sync::IsaSyncMode;
    using sync::ResourceKind;
    if (std::find(claim.modes.begin(), claim.modes.end(), IsaSyncMode::Manual) == claim.modes.end()) continue;
    // This exclusion is authorized by the selected Mat->operand extract or
    // Acc->Mat FIXPIPE insert variant, never by the macro's name alone. The Vec
    // TEXTRACT / TINSERT helpers remain reserved when executed on AIV Vec.
    if ((mat_to_operand_extract_ || acc_to_mat_insert_) && claim.pool.core == CoreScope::AIV) continue;
    // These catalog entries also cover overloads with scalar padding or
    // scalar tails. Discharge only the known fixed events of those paths.
    using ir::PipeType;
    const auto& pool = claim.pool;
    const bool vector_to_scalar = pool.src == PipeType::V && pool.dst == PipeType::S;
    const bool vector_scalar_pair = vector_to_scalar || (pool.src == PipeType::S && pool.dst == PipeType::V);
    const bool concat_tail = vector_scalar_pair || (pool.src == PipeType::MTE2 && pool.dst == PipeType::S) ||
                             (pool.src == PipeType::S && pool.dst == PipeType::MTE3);
    if (((vec_fillpad_non_byte_ && vector_to_scalar) || (vec_fp32_row_reduction_ && vector_scalar_pair) ||
         (vec_concat_full_blocks_ && concat_tail)) &&
        pool.kind == ResourceKind::PipelineEvent && pool.core == CoreScope::AIV && pool.replica == 0 &&
        claim.source == IsaIdSource::Fixed && claim.lifetime == IsaResourceLifetime::Invocation &&
        claim.ids.size() == 1 && claim.ids.front() == 0) {
      continue;
    }
    CHECK(claim.pool.kind == ResourceKind::PipelineEvent &&
          claim.pool.core == (core_ == ir::FunctionType::AIV ? CoreScope::AIV : CoreScope::AIC) &&
          claim.pool.replica == 0 && claim.pool.src != claim.pool.dst &&
          execution.is_local_pipe(core_, claim.pool.src) && execution.is_local_pipe(core_, claim.pool.dst) &&
          claim.source == IsaIdSource::Fixed && claim.lifetime == IsaResourceLifetime::Invocation)
        << "Unavailable native flag owner/variant binding: " << macro_;
    const auto spec = backend_->RequireExtension<sync::ResourceCatalog>().FindPool(claim.pool);
    CHECK(spec && std::all_of(claim.ids.begin(), claim.ids.end(), [&](uint32_t id) {
            return id < spec->capacity &&
                   (spec->legal_ids.empty() ||
                    std::find(spec->legal_ids.begin(), spec->legal_ids.end(), id) != spec->legal_ids.end());
          }))
        << "Native flag reservation is outside the selected target pool: " << macro_;
    result.push_back(claim);
  }
  return result;
}
}  // namespace pypto::backend
