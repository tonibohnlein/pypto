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

#include "src/ir/transforms/utils/sync_footprint_resolver.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/buffer_axis_recipes.h"
#include "pypto/backend/common/buffer_conversion_recipes.h"
#include "pypto/backend/common/buffer_elementwise_recipes.h"
#include "pypto/backend/common/buffer_type_support.h"
#include "pypto/backend/common/buffer_view_semantics.h"
#include "pypto/core/logging.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_allocator_policy.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/blocked_store_descriptor.h"
#include "pypto/ir/transforms/utils/buffer_runtime_valid_analysis.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/verifier/verifier.h"
#include "src/ir/transforms/utils/placed_native_workspace.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"
#include "src/ir/transforms/utils/sync_token_names.h"
#include "src/ir/transforms/utils/sync_transform_common.h"

namespace pypto::ir::sync {
namespace {

bool HasFullStaticValidShape(const BufferTypePtr& type) {
  return type && type->memory_space_ != MemorySpace::DDR && type->shape_.size() == 2 && type->shape_[0] > 0 &&
         type->shape_[1] > 0 && (type->valid_shape_.empty() || type->valid_shape_ == type->shape_) &&
         type->compact_ == CompactMode::null;
}

bool IsMatrixSpace(MemorySpace space) {
  return space == MemorySpace::Mat || space == MemorySpace::Left || space == MemorySpace::Right ||
         space == MemorySpace::Acc;
}

bool IsGmDma(const CallPtr& call) { return IsOp(call, "buffer.load") || IsOp(call, "buffer.store"); }

// Intersect two periodic families of half-open intervals by projecting onto
// a common period. A wide interval covers the whole period.
bool PeriodicIntervalsMayOverlap(int64_t a, int64_t a_width, int64_t b, int64_t b_width, int64_t period) {
  if (period == 0 || a_width >= period || b_width >= period) return true;
  const int64_t delta = PositiveMod64(PositiveMod64(b, period) - PositiveMod64(a, period), period);
  return delta < a_width || __int128(delta) + b_width > period;
}

// For a blocked destination the common coordinate system of two stores is
// (physical channel block, byte within that block). Keeping both axes avoids
// treating the pitch gap between two written runs as a write.
std::optional<GmTransferFootprint> BlockedGmFootprint(const BlockedStoreDescriptor& store,
                                                      const ExprPtr& descriptor, const Stmt* cut,
                                                      const SyncControlRangeProver& prover) {
  const auto channel = prover.LookupAtCut(cut, store.gm.channel_start);
  const auto batch = As<ConstInt>(store.offsets[0]);
  if (!batch || !channel || channel->lo < 0 || channel->hi < channel->lo ||
      channel->hi > store.shape[1] - store.gm.run_count)
    return std::nullopt;
  const __int128 base = __int128(batch->value_) * store.shape[1];
  const __int128 end = base + channel->hi + store.gm.run_count;
  if (base < 0 || end > std::numeric_limits<int64_t>::max()) return std::nullopt;
  const auto first = static_cast<int64_t>(base + channel->lo);
  // Symbolic starts use a dense may-range; a proven fixed start has no uncertainty.
  const auto fixed = channel->lo == channel->hi;
  const GmTransferFootprint::Axis blocks{first, static_cast<int64_t>(end), store.gm.run_count, fixed ? 0 : 1,
                                         fixed ? first : 0};
  const auto offset = store.gm.within_block_start_bytes;
  const auto width = store.gm.run_width_bytes;
  const GmTransferFootprint::Axis bytes{offset, offset + width, width, 0, offset};
  return GmTransferFootprint{descriptor, blocks, bytes, std::nullopt, nullptr, std::nullopt};
}

std::optional<int64_t> GmViewOrigin(const CallPtr& call, const SyncResolvedView& parent,
                                    const TensorTypePtr& result, const Stmt* cut,
                                    const SyncControlRangeProver& prover) {
  const auto input = As<TensorType>(call->args_[0]->GetType());
  const auto result_pitch = backend::ConstantNdGmRowPitch(result);
  if (!parent.gm_byte_root || !input || result->dtype_ != input->dtype_ ||
      !backend::IsDenseBufferTransferDtype(input->dtype_) || !result_pitch)
    return std::nullopt;
  const auto pitch = backend::ConstantNdGmRowPitch(input);
  if (!pitch) return std::nullopt;
  if (!IsWindowTensorView(call)) return parent.gm_byte_origin;
  if (*result_pitch != *pitch) return std::nullopt;
  const auto offsets = As<MakeTuple>(call->args_[2]);
  if (!offsets || offsets->elements_.size() != 2) return std::nullopt;
  std::array<int64_t, 2> starts{};
  for (size_t axis = 0; axis < starts.size(); ++axis) {
    const auto offset = prover.LookupAtCut(cut, offsets->elements_[axis]);
    const auto capacity = As<ConstInt>(input->shape_[axis]);
    const auto extent = As<ConstInt>(result->shape_[axis]);
    if (!offset || !offset->is_const() || !capacity || !extent || extent->value_ <= 0 || offset->lo < 0 ||
        __int128(offset->lo) + extent->value_ > capacity->value_)
      return std::nullopt;
    starts[axis] = offset->lo;
  }
  const auto element_offset = __int128(starts[0]) * *pitch + starts[1];
  const auto bytes = input->dtype_.GetByte();
  const auto limit = (std::numeric_limits<int64_t>::max() - parent.gm_byte_origin) / bytes;
  if (element_offset > limit) return std::nullopt;
  return parent.gm_byte_origin + static_cast<int64_t>(element_offset) * bytes;
}

std::optional<GmTransferFootprint> ResolveDenseGmTransfer(const CallPtr& call, size_t arg_idx,
                                                          const SyncResolvedView* view, const Stmt* cut,
                                                          const SyncControlRangeProver& prover,
                                                          const OffsetAlignmentQuery& aligned_offset,
                                                          const BufferRuntimeValidAnalysis* runtime_valid,
                                                          bool full_static_local) {
  if (!view || !view->gm_descriptor || !IsGmDma(call) || call->args_.size() != 4) return std::nullopt;
  const bool load = IsOp(call, "buffer.load");
  if (arg_idx != (load ? 0 : 3)) return std::nullopt;
  const auto tensor = As<TensorType>(view->gm_descriptor->GetType());
  const auto buffer = As<BufferType>(call->args_[load ? 3 : 0]->GetType());
  const auto extents = As<MakeTuple>(call->args_[2]);
  if (!load && tensor && tensor->shape_.size() == 5 && full_static_local) {
    const auto store = DescribeBlockedStore(buffer, tensor, As<MakeTuple>(call->args_[1]), extents);
    if (!store) return std::nullopt;
    return BlockedGmFootprint(*store, view->gm_descriptor, cut, prover);
  }
  const bool acc_store = full_static_local && backend::IsA2A3FullRowAccStore(call);
  const bool dense_vec = backend::IsAlignedDenseVecBufferGeometry(buffer) &&
                         (buffer->shape_ == buffer->valid_shape_ ||
                          (runtime_valid && runtime_valid->ProvesExactVecTransferShape(call)));
  const auto pitch = backend::ConstantNdGmRowPitch(tensor);
  const bool packed = backend::HasPackedNdGmLayout(tensor);
  if (!pitch || (!dense_vec && !packed) || !buffer || buffer->dtype_ != tensor->dtype_ ||
      !backend::IsDenseBufferTransferDtype(tensor->dtype_) || (!dense_vec && !acc_store) || !extents ||
      extents->elements_.size() != 2)
    return std::nullopt;
  const auto offsets = FootprintRangeOperands(call);
  std::array<GmTransferFootprint::Axis, 2> axes{};
  std::optional<MonotoneRowStripe> stripe;
  for (size_t axis = 0; axis < axes.size(); ++axis) {
    const auto capacity = As<ConstInt>(tensor->shape_[axis]);
    const auto extent = As<ConstInt>(extents->elements_[axis]);
    const auto range = prover.LookupAtCut(cut, offsets[axis]);
    if (!capacity || !extent || !range || extent->value_ != buffer->shape_[axis]) return std::nullopt;
    auto lo = range->lo, hi = range->hi;
    if (axis == 0 && acc_store && range->row_stripe &&
        extent->value_ <= range->row_stripe->pitch - range->row_stripe->last) {
      stripe = range->row_stripe;
      lo = std::max(lo, stripe->min_row);
      hi = std::min(hi, stripe->max_row);
    }
    const __int128 end = __int128(hi) + extent->value_;
    if (lo < 0 || lo > hi || end > capacity->value_) return std::nullopt;
    axes[axis] = {lo, static_cast<int64_t>(end), extent->value_,
                  lo == hi ? 0 : range->congruence_step,
                  lo == hi ? lo : range->congruence_base};
  }
  const auto width = *pitch;
  const int64_t element_bytes = tensor->dtype_.GetByte();
  const auto block_elements = 32 / element_bytes;
  auto& columns = axes[1];
  // Full aligned rows use the dense Vec transfer burst. Keep the physical
  // pitch when it leaves gaps between native bursts.
  const __int128 end = __int128(axes[0].end - 1) * width + columns.end;
  if (width % block_elements || end > std::numeric_limits<int64_t>::max() / element_bytes)
    return std::nullopt;
  if (columns.residue % block_elements || columns.step % block_elements) {
    if (!aligned_offset || !aligned_offset(offsets[1], block_elements)) return std::nullopt;
    columns.step = block_elements;
    columns.residue = 0;
  }
  if (view->gm_byte_origin % 32 != 0) return std::nullopt;
  constexpr int64_t kMaxBurstCount = 4095;
  constexpr int64_t kMaxBlockField = std::numeric_limits<uint16_t>::max();
  if (!packed && (axes[0].width > kMaxBurstCount || columns.width % block_elements != 0 ||
                  columns.width / block_elements > kMaxBlockField ||
                  (width - columns.width) / block_elements > kMaxBlockField))
    return std::nullopt;

  GmTransferFootprint footprint{view->gm_descriptor, axes[0], columns, stripe, nullptr, std::nullopt};
  // The final element index above bounds this start before byte scaling.
  const auto first_element = static_cast<int64_t>(__int128(axes[0].begin) * width + columns.begin);
  const __int128 origin = __int128(view->gm_byte_origin) + __int128(first_element) * element_bytes;
  if (view->gm_byte_root && width <= std::numeric_limits<int64_t>::max() / element_bytes &&
      origin <= std::numeric_limits<int64_t>::max()) {
    const auto rows = axes[0].end - axes[0].begin;
    const auto span = (columns.end - columns.begin) * element_bytes;
    StridedByteFootprint bytes{static_cast<int64_t>(origin), width * element_bytes, rows, span, false};
    if (bytes.ByteHull()) {
      footprint.byte_root = view->gm_byte_root;
      footprint.byte_rows = bytes;
    }
  }
  if ((!packed || view->gm_descriptor != view->gm_byte_root) && !footprint.byte_rows) return std::nullopt;
  return footprint;
}

bool FitsAffineByteInterval(__int128 origin, __int128 extent) {
  constexpr auto kMax = std::numeric_limits<int64_t>::max();
  // The constant origin can be negative when the symbolic base adds a displacement.
  return origin >= std::numeric_limits<int64_t>::min() && origin <= kMax && extent > 0 && extent <= kMax &&
         origin + extent <= kMax;
}

IterationFiber MakeVecAffineFiber(const SymbolicIntRange& axis, int64_t stride_bytes, __int128 fixed_origin,
                                  __int128 extent) {
  const __int128 coeff = __int128(axis.affine_coeff) * stride_bytes;
  const __int128 origin = fixed_origin + __int128(axis.affine_base) * stride_bytes;
  if (coeff < std::numeric_limits<int64_t>::min() || coeff > std::numeric_limits<int64_t>::max() ||
      !FitsAffineByteInterval(origin, extent)) {
    return IterationFiber::Wildcard();
  }

  IterationFiber fiber;
  fiber.kind = IterationFiber::Kind::AffineSlice;
  fiber.frame = axis.affine_frame;
  fiber.coeff = static_cast<int64_t>(coeff);
  fiber.offset = static_cast<int64_t>(origin);
  fiber.extent = static_cast<int64_t>(extent);
  fiber.basis = {IterationFiberBasis::Kind::VecBytes, MemorySpace::Vec};
  if (axis.symbolic_base) {
    const auto& span = axis.symbolic_base->span_;
    fiber.symbolic_base = MakeMul(axis.symbolic_base, MakeIndexConst(stride_bytes, span), span);
  }
  return fiber;
}

bool IsTransposedMatPair(const SyncCanonicalRoot& root, const BufferTypePtr& type) {
  if (!root.canonical_layout || !type) return false;
  if (type->memory_space_ != MemorySpace::Mat || root.space != MemorySpace::Mat) return false;
  if (type->slayout_ == TileLayout::none_box || type->fractal_ != 16 * 16 * type->dtype_.GetByte())
    return false;
  if (root.canonical_layout->dtype_ != type->dtype_ || root.canonical_layout->fractal_ != type->fractal_)
    return false;
  if (root.rows != type->shape_[1] || root.columns != type->shape_[0]) return false;
  if (root.canonical_layout->blayout_ != type->slayout_ || root.canonical_layout->slayout_ != type->blayout_)
    return false;
  return (root.canonical_layout->blayout_ == TileLayout::col_major &&
          root.canonical_layout->slayout_ == TileLayout::row_major) ||
         (root.canonical_layout->blayout_ == TileLayout::row_major &&
          root.canonical_layout->slayout_ == TileLayout::col_major);
}

bool IsIdenticalMatLayout(const SyncCanonicalRoot& root, const BufferTypePtr& type) {
  if (!root.canonical_layout || !type) return false;
  return root.space == type->memory_space_ && root.rows == type->shape_[0] &&
         root.columns == type->shape_[1] && root.canonical_layout->dtype_ == type->dtype_ &&
         root.canonical_layout->fractal_ == type->fractal_ &&
         root.canonical_layout->blayout_ == type->blayout_ &&
         root.canonical_layout->slayout_ == type->slayout_;
}

// A full FIXPIPE insert fills complete 16x16 fractals in the selected slot.
// Its slot may move, but its geometry and valid extents must hold on every visit.
bool HasFullInsertSlot(const SyncFootprintResolver& resolver, const SyncResolvedView* view) {
  if (!view || !view->valid_matrix_coords || view->peer_borrow || !view->byte_hull ||
      !HasFullStaticValidShape(view->type) || resolver.OverlapsDynamicValid(view->space, *view->byte_hull)) {
    return false;
  }
  const auto& type = view->type;
  const auto* root = resolver.Root(view->root_id);
  if (!root || (!IsIdenticalMatLayout(*root, type) && !IsTransposedMatPair(*root, type))) return false;
  if (!view->static_full_valid && !(view->kind == SyncViewKind::Slot && view->slot_selector &&
                                    HasFullStaticValidShape(root->canonical_layout))) {
    return false;
  }
  const bool native_axes =
      (type->blayout_ == TileLayout::col_major && type->slayout_ == TileLayout::row_major) ||
      (type->blayout_ == TileLayout::row_major && type->slayout_ == TileLayout::col_major);
  return native_axes && type->fractal_ == 16 * 16 * type->dtype_.GetByte() && type->shape_[0] % 16 == 0 &&
         type->shape_[1] % 16 == 0 &&
         backend::SupportsMatrixBufferPadding(view->space, type->dtype_, type->pad_, true);
}

}  // namespace

void RequireBufferSyncScalarLayout(const FunctionPtr& owner) {
  class ScalarUse : public IRVisitor {
   public:
    bool found = false;
    void VisitExpr(const ExprPtr& expression) override {
      if (!found && expression && seen_.insert(expression.get()).second) IRVisitor::VisitExpr(expression);
    }

   protected:
    void VisitVarLike_(const VarPtr&) override {}
    void VisitExpr_(const IterArgPtr&) override {}
    void VisitExpr_(const CallPtr& call) override {
      found = IsOp(call, "buffer.read") || IsOp(call, "buffer.write");
      if (!found) IRVisitor::VisitExpr_(call);
    }

   private:
    std::unordered_set<const Expr*> seen_;
  } scalar;
  scalar.VisitFunction(owner);
  if (!scalar.found) return;
  CHECK(owner->ir_stage_ == FunctionIRStage::Buffer)
      << "Local scalar synchronization requires Buffer IR layout evidence";
  const auto program = std::make_shared<Program>(std::vector<FunctionPtr>{owner}, owner->name_, owner->span_);
  std::vector<Diagnostic> diagnostics;
  CreateBufferIRPropertyVerifier()->Verify(program, diagnostics);
  for (const auto& diagnostic : diagnostics)
    CHECK(diagnostic.severity != DiagnosticSeverity::Error) << diagnostic.message;
}

std::optional<backend::BufferSyncByteWindow> StridedByteFootprint::ByteHull() const {
  if (rows <= 0 || width <= 0 || base < 0 || (rows > 1 && pitch <= 0)) return std::nullopt;
  const __int128 end = __int128(base) + (rows > 1 ? __int128(rows - 1) * pitch : 0) + width;
  if (end <= base || end > std::numeric_limits<int64_t>::max()) return std::nullopt;
  return backend::BufferSyncByteWindow{base, static_cast<int64_t>(end)};
}

bool StridedByteFootprint::MayOverlap(const StridedByteFootprint& a, const StridedByteFootprint& b) {
  const auto ha = a.ByteHull();
  const auto hb = b.ByteHull();
  if (!ha || !hb) return true;
  if (ha->end <= hb->begin || hb->end <= ha->begin) return false;

  const int64_t p1 = a.rows > 1 ? a.pitch : 0;
  const int64_t p2 = b.rows > 1 ? b.pitch : 0;
  return PeriodicIntervalsMayOverlap(a.base, a.width, b.base, b.width, std::gcd(p1, p2));
}

bool GmTransferFootprint::MayOverlap(const GmTransferFootprint& other) const {
  if (byte_root && byte_root == other.byte_root && byte_rows && other.byte_rows &&
      !StridedByteFootprint::MayOverlap(*byte_rows, *other.byte_rows))
    return false;
  if (descriptor != other.descriptor) return true;
  const auto intersects = [](const Axis& a, const Axis& b) {
    if (a.end <= b.begin || b.end <= a.begin) return false;
    return PeriodicIntervalsMayOverlap(a.residue, a.width, b.residue, b.width, std::gcd(a.step, b.step));
  };
  if (!intersects(rows, other.rows) || !intersects(columns, other.columns)) return false;
  if (row_stripe && other.row_stripe && row_stripe->pitch == other.row_stripe->pitch) {
    const auto& a = *row_stripe;
    const auto& b = *other.row_stripe;
    if (a.last + rows.width <= b.first || b.last + other.rows.width <= a.first) return false;
    return PeriodicIntervalsMayOverlap(a.first, rows.width, b.first, other.rows.width, std::gcd(a.step, b.step));
  }
  return true;
}

bool MatrixBoxFootprint::MayOverlap(const MatrixBoxFootprint& a, const MatrixBoxFootprint& b,
                                    const std::vector<SyncCanonicalRoot>& roots) {
  if (a.root_id == 0 || b.root_id == 0) return true;
  if (a.root_id == b.root_id) {
    if (a.slot_hi < b.slot_lo || b.slot_hi < a.slot_lo) return false;
    if (a.row_end <= b.row_begin || b.row_end <= a.row_begin) return false;
    if (a.col_end <= b.col_begin || b.col_end <= a.col_begin) return false;
    return true;
  }
  const auto& ra = roots.at(a.root_id - 1);
  const auto& rb = roots.at(b.root_id - 1);
  if (!ra.placed || !rb.placed) return true;
  const __int128 a_begin = __int128(ra.address) + __int128(a.slot_lo) * ra.slot_bytes;
  const __int128 a_end = __int128(ra.address) + __int128(a.slot_hi + 1) * ra.slot_bytes;
  const __int128 b_begin = __int128(rb.address) + __int128(b.slot_lo) * rb.slot_bytes;
  const __int128 b_end = __int128(rb.address) + __int128(b.slot_hi + 1) * rb.slot_bytes;
  return a_begin < b_end && b_begin < a_end;
}

bool IterationFiber::HasComparableCoordinates(const IterationFiber& other) const {
  if (!frame || frame != other.frame || kind != other.kind || coeff != other.coeff ||
      basis.kind == IterationFiberBasis::Kind::Unknown || !(basis == other.basis)) {
    return false;
  }
  if (kind == Kind::ModularSlot) {
    return modulus > 0 && modulus == other.modulus;
  }
  if (kind != Kind::AffineSlice || slice_axis != other.slice_axis || extent <= 0 || other.extent <= 0) {
    return false;
  }
  if (symbolic_base == other.symbolic_base) {
    return true;
  }
  if (!symbolic_base || !other.symbolic_base) {
    return false;
  }
  try {
    return structural_equal(symbolic_base, other.symbolic_base, false);
  } catch (const StructuralComparisonUnsupported&) {
    return false;
  }
}

bool IterationFiber::MayOverlap(const IterationFiber& other) const {
  if (!HasComparableCoordinates(other)) {
    return true;
  }
  if (kind == Kind::ModularSlot) {
    return offset == other.offset;
  }
  return offset < __int128(other.offset) + other.extent && other.offset < __int128(offset) + extent;
}

bool ResolvedOperandFootprint::MayOverlap(const ResolvedOperandFootprint& other,
                                          const std::vector<SyncCanonicalRoot>& roots) const {
  if (space != other.space) {
    return false;
  }
  if (space == MemorySpace::DDR) {
    if (gm_root && other.gm_root && gm_root != other.gm_root) return false;
    return !gm_transfer || !other.gm_transfer || gm_transfer->MayOverlap(*other.gm_transfer);
  }
  if (!byte_hull || !other.byte_hull) {
    return true;
  }
  if (byte_hull->end <= other.byte_hull->begin || other.byte_hull->end <= byte_hull->begin) {
    return false;
  }
  if (vec_lattice && other.vec_lattice &&
      !StridedByteFootprint::MayOverlap(*vec_lattice, *other.vec_lattice)) {
    return false;
  }
  if (matrix_box && other.matrix_box &&
      !MatrixBoxFootprint::MayOverlap(*matrix_box, *other.matrix_box, roots)) {
    return false;
  }
  return slot_fiber.MayOverlap(other.slot_fiber) && fiber.MayOverlap(other.fiber);
}

bool ResolvedOperandFootprint::DefinitelyOverwritesWindow(
    const std::optional<backend::BufferSyncByteWindow>& window) const {
  return write && !read && definite_overwrite && window && window->begin < window->end &&
         definite_overwrite->begin <= window->begin && window->end <= definite_overwrite->end;
}

bool ResolvedOperandFootprint::DefinitelyOverwrites(const ResolvedOperandFootprint& other) const {
  return space == other.space && root_id != 0 && root_id == other.root_id &&
         DefinitelyOverwritesWindow(other.byte_hull);
}

std::array<ExprPtr, 2> FootprintRangeOperands(const CallPtr& call) {
  if (IsOp(call, "buffer.slot") && call->args_.size() == 2) {
    return {call->args_[1], nullptr};
  }
  if ((IsOp(call, "buffer.subview") || IsGmDma(call)) && call->args_.size() >= 2) {
    if (const auto offsets = As<MakeTuple>(call->args_[1]); offsets && offsets->elements_.size() == 2) {
      return {offsets->elements_[0], offsets->elements_[1]};
    }
  }
  if ((IsOp(call, "buffer.extract") || IsOp(call, "buffer.insert")) && call->args_.size() >= 4) {
    return {call->args_[1], call->args_[2]};
  }
  return {};
}

SyncFootprintResolver::SyncFootprintResolver(const FunctionPtr& owner, const SyncControlRangeProver* prover,
                                             bool run_scalar_layout_check, std::string target,
                                             bool resolve_peer_slots, OffsetAlignmentQuery aligned_offset,
                                             const BufferRuntimeValidAnalysis* runtime_valid)
    : SyncFootprintResolver(owner, prover, run_scalar_layout_check, target,
                            target.empty() ? nullptr : backend::FindBackendForPtoTarget(target),
                            resolve_peer_slots, std::move(aligned_offset), runtime_valid) {}

SyncFootprintResolver::SyncFootprintResolver(const FunctionPtr& owner, const SyncControlRangeProver* prover,
                                             bool run_scalar_layout_check, const backend::Backend& selected,
                                             bool resolve_peer_slots, OffsetAlignmentQuery aligned_offset,
                                             const BufferRuntimeValidAnalysis* runtime_valid)
    : SyncFootprintResolver(owner, prover, run_scalar_layout_check, {}, &selected, resolve_peer_slots,
                            std::move(aligned_offset), runtime_valid) {}

SyncFootprintResolver::SyncFootprintResolver(const FunctionPtr& owner, const SyncControlRangeProver* prover,
                                             bool run_scalar_layout_check, std::string target,
                                             const backend::Backend* selected, bool resolve_peer_slots,
                                             OffsetAlignmentQuery aligned_offset,
                                             const BufferRuntimeValidAnalysis* runtime_valid)
    : aligned_offset_(std::move(aligned_offset)),
      target_(std::move(target)),
      selected_(selected),
      core_(owner ? owner->func_type_ : FunctionType::AIV),
      resolve_peer_slots_(resolve_peer_slots),
      runtime_valid_(runtime_valid) {
  if (run_scalar_layout_check) RequireBufferSyncScalarLayout(owner);
  if (prover) {
    prover_ = prover;
  } else {
    owned_prover_ = std::make_unique<SyncControlRangeProver>(owner);
    prover_ = owned_prover_.get();
  }
  if (!owner) return;
  PrescanDynamicValidTargets(owner->body_);
  WalkFunction(owner);
  for (const auto* target : dynamic_valid_targets_) {
    if (const auto* v = ViewOf(target); v && v->byte_hull) {
      dynamic_valid_windows_[v->space].push_back(*v->byte_hull);
      if (v->root_id > 0 && v->root_id <= roots_.size()) {
        roots_[v->root_id - 1].touched_by_set_validshape = true;
      }
    } else if (v) {
      dynamic_valid_unbounded_spaces_.insert(v->space);
    } else if (target) {
      if (const auto bt = As<BufferType>(target->GetType())) {
        dynamic_valid_unbounded_spaces_.insert(bt->memory_space_);
      } else if (const auto mt = As<MultiBufferType>(target->GetType()); mt && mt->element_type_) {
        dynamic_valid_unbounded_spaces_.insert(mt->element_type_->memory_space_);
      }
    }
  }
  for (auto& entry : dynamic_valid_windows_) {
    auto& windows = entry.second;
    std::sort(windows.begin(), windows.end(), [](const auto& a, const auto& b) { return a.begin < b.begin; });
    size_t count = 0;
    for (const auto& window : windows) {
      if (count && window.begin <= windows[count - 1].end) {
        windows[count - 1].end = std::max(windows[count - 1].end, window.end);
      } else {
        windows[count++] = window;
      }
    }
    windows.resize(count);
  }
  for (auto& [expr_ptr, view] : views_) {
    if (IsDynamicValidTouched(expr_ptr) || dynamic_valid_unbounded_spaces_.count(view.space) != 0 ||
        (view.byte_hull && OverlapsDynamicValid(view.space, *view.byte_hull))) {
      view.static_full_valid = false;
      if (view.vec_lattice) view.vec_lattice->exact = false;
      if (view.matrix_box) view.matrix_box->exact = false;
    }
  }
}

const SyncCanonicalRoot* SyncFootprintResolver::Root(size_t root_id) const {
  if (root_id == 0 || root_id > roots_.size()) return nullptr;
  return &roots_[root_id - 1];
}

const SyncResolvedView* SyncFootprintResolver::ViewOf(const ExprPtr& expr) const {
  return ViewOf(expr.get());
}

const SyncResolvedView* SyncFootprintResolver::ViewOf(const Expr* expr) const {
  if (!expr) return nullptr;
  const auto it = views_.find(expr);
  return it == views_.end() ? nullptr : &it->second;
}

std::optional<backend::BufferSyncByteWindow> SyncFootprintResolver::ByteHull(const ExprPtr& expr) const {
  const auto* v = ViewOf(expr);
  return v ? (v->peer_borrow ? v->peer_reserve : v->byte_hull) : std::nullopt;
}

bool SyncFootprintResolver::IsDynamicValidTouched(const Expr* expr) const {
  return dynamic_valid_targets_.count(expr) != 0;
}

bool SyncFootprintResolver::OverlapsDynamicValid(MemorySpace space,
                                                 const backend::BufferSyncByteWindow& window) const {
  if (dynamic_valid_unbounded_spaces_.count(space) != 0) return true;
  const auto found = dynamic_valid_windows_.find(space);
  if (found == dynamic_valid_windows_.end()) return false;
  const auto& windows = found->second;
  const auto first = std::upper_bound(windows.begin(), windows.end(), window.begin,
                                      [](int64_t begin, const auto& other) { return begin < other.end; });
  return first != windows.end() && first->begin < window.end;
}

std::optional<backend::BufferSyncByteWindow> SyncFootprintResolver::ExactFullWindow(
    const ExprPtr& expr) const {
  if (!expr || IsDynamicValidTouched(expr.get())) return std::nullopt;
  const auto* v = ViewOf(expr);
  if (!v || v->peer_borrow || !v->byte_hull || !v->static_full_valid) return std::nullopt;
  if (v->slot_selector && !v->slot_selector->is_const()) return std::nullopt;
  if (v->kind == SyncViewKind::VecSubview && v->vec_lattice) {
    // A strided subview (width < pitch && rows > 1) is NOT a contiguous full-window overwrite,
    // wait: single-slot or subview with rows == 1 or width == pitch IS contiguous, AND
    // full-overwrite check in RefineStorage compares dom.enclosure / descriptor uniformity!
    if (v->vec_lattice->rows > 1 && v->vec_lattice->width != v->vec_lattice->pitch) {
      return std::nullopt;
    }
  }
  if (OverlapsDynamicValid(v->space, *v->byte_hull)) return std::nullopt;
  return v->byte_hull;
}

std::optional<backend::BufferSyncByteWindow> SyncFootprintResolver::ExactVecInsertRowWindow(
    const backend::BufferSyncOperation& operation, size_t argument) const {
  if ((argument != 0 && argument != 3) ||
      operation.VecBytePattern(argument) != backend::VecNativeBytePattern::InsertRow) {
    return std::nullopt;
  }
  const auto& call = operation.Operation();
  const auto source = As<BufferType>(call->args_[0]->GetType());
  const auto destination = As<BufferType>(call->args_[3]->GetType());
  const auto* src_view = ViewOf(call->args_[0]);
  const auto* dst_view = ViewOf(call->args_[3]);
  // The source's native descriptor determines copy width even if another
  // descriptor over the same storage has mutable validity.
  if (!source || !destination || source->dtype_ != destination->dtype_ ||
      !backend::IsAlignedDenseVecBufferGeometry(source, source->pad_) ||
      !backend::IsAlignedDenseVecBufferGeometry(destination, destination->pad_) ||
      source->valid_shape_.size() != 2 || source->valid_shape_[0] != 1 ||
      IsDynamicValidTouched(call->args_[0].get()) || !src_view || !src_view->fixed_vec_origin ||
      !src_view->byte_hull || !dst_view || !dst_view->fixed_vec_origin || !dst_view->byte_hull) {
    return std::nullopt;
  }
  // Establish the aligned native copy for both operands before narrowing
  // either side. Unaligned Vec inserts can access a surrounding block.
  constexpr int64_t kBlockBytes = 32;
  const auto row = As<ConstInt>(call->args_[1]);
  const auto column = As<ConstInt>(call->args_[2]);
  const auto columns = source->valid_shape_[1];
  const auto bytes = source->dtype_.GetByte();
  const auto width = __int128(columns) * bytes;
  if (!row || !column || row->value_ < 0 || row->value_ >= destination->shape_[0] || column->value_ < 0 ||
      columns <= 0 || columns > source->shape_[1] ||
      __int128(column->value_) + columns > destination->shape_[1] || width % kBlockBytes != 0) {
    return std::nullopt;
  }
  const auto displacement = __int128(column->value_) * bytes;
  const __int128 src = src_view->base_byte_offset;
  const auto dst =
      __int128(dst_view->base_byte_offset) + __int128(row->value_) * dst_view->row_pitch_bytes + displacement;
  if (displacement % kBlockBytes || src % kBlockBytes || dst % kBlockBytes ||
      src < src_view->byte_hull->begin || src + width > src_view->byte_hull->end ||
      dst < dst_view->byte_hull->begin || dst + width > dst_view->byte_hull->end) {
    return std::nullopt;
  }
  const auto begin = argument == 3 ? dst : src;
  return backend::BufferSyncByteWindow{static_cast<int64_t>(begin), static_cast<int64_t>(begin + width)};
}

void SyncFootprintResolver::RequireWorkspaceSeparation(const backend::BufferSyncOperation& operation) const {
  backend::RequireBufferSyncWorkspaceSeparation(operation,
                                                [this](const ExprPtr& value) { return ByteHull(value); });
}

void SyncFootprintResolver::RequireAccReluInsertPlacement(const CallPtr& call) const {
  if (!IsOp(call, "buffer.insert") || !call->GetKwarg<bool>("pre_relu", false)) return;
  const auto* source = ViewOf(call->args_[0]);
  const auto* destination = ViewOf(call->args_[3]);
  // Both importers interpret the native transfer in whole matrix boxes.
  // A changing valid shape on any alias invalidates this proof, even if
  // the operands advertise full-valid extents. Whole-slot placement also
  // preserves the alignment of each possible slot base.
  CHECK_SPAN(HasFullInsertSlot(*this, source) && HasFullInsertSlot(*this, destination) &&
                 source->byte_hull->begin % backend::kAccReluSourceAlignment == 0 &&
                 destination->byte_hull->begin % backend::kAccReluDestinationAlignment == 0,
             call->span_)
      << "FIXPIPE pre_relu insertion requires aligned, placed full-valid Acc and Mat matrix views";
}

std::optional<bool> SyncFootprintResolver::SelectHasSubviewBacking(const CallPtr& call) const {
  if (!IsOp(call, "buffer.sel") || call->args_.size() != 5) return std::nullopt;
  bool known = true;
  for (size_t index : {size_t{1}, size_t{2}, size_t{4}}) {
    const auto& arg = call->args_[index];
    if (subview_backing_.count(arg.get())) return true;
    known &= ViewOf(arg) != nullptr;
  }
  return known ? std::optional<bool>{false} : std::nullopt;
}

void SyncFootprintResolver::RequirePartialSelectPlacement(const CallPtr& call) const {
  CHECK(selected_) << "Partial select requires a selected backend";
  // The FP32 complete-repeat variant uses the destination's active R/C
  // on all value operands. The packed predicate fits its padded 32-byte
  // rows; two uint32 scratch slots fit the explicit 64-byte reservation.
  // Keep those descriptor enclosures, including all native row strides.
  const auto capacity = selected_->GetMemSize(MemorySpace::Vec);
  for (const auto& arg : call->args_) {
    const auto* view = ViewOf(arg);
    CHECK_SPAN(view && view->type && view->fixed_vec_origin && !view->peer_borrow && view->vec_lattice &&
                   view->byte_hull && view->byte_hull->end <= capacity && view->base_byte_offset % 32 == 0 &&
                   view->row_pitch_bytes > 0 && view->row_pitch_bytes % 32 == 0 &&
                   !OverlapsDynamicValid(MemorySpace::Vec, *view->byte_hull),
               call->span_)
        << "Partial select needs placed aligned Vec origins and static validity through all operands";
    const auto& type = view->type;
    CHECK_SPAN(view->vec_lattice->base == view->base_byte_offset &&
                   view->vec_lattice->pitch == view->row_pitch_bytes &&
                   view->vec_lattice->rows >= type->valid_shape_[0] &&
                   view->vec_lattice->width >= type->valid_shape_[1] * type->dtype_.GetByte(),
               call->span_)
        << "Partial select cannot prove the native rows at the inherited Vec pitch";
  }
  const auto* recipe = backend::FindBufferConversionRecipe(call->op_->name_);
  for (const auto& pair : backend::BufferConversionAliasPairs(*recipe)) {
    const auto* first = ViewOf(call->args_[pair.first]);
    const auto* second = ViewOf(call->args_[pair.second]);
    CHECK_SPAN(!StridedByteFootprint::MayOverlap(*first->vec_lattice, *second->vec_lattice) ||
                   (pair.exact_allowed && first->vec_lattice->SameGeometry(*second->vec_lattice) &&
                    first->type->valid_shape_ == second->type->valid_shape_),
               call->span_)
        << "Partial select requires separated mask and scratch and disjoint or identical data windows";
  }
}

void SyncFootprintResolver::RequireCubePlacement(const CallPtr& call, bool row_stage) const {
  if (!backend::HasA2A3LocalSyncRecipes(selected_)) return;
  if (!row_stage && !IsOp(call, "buffer.matmul") && !IsOp(call, "buffer.matmul_acc")) return;
  for (const auto& arg : call->args_) {
    const auto* view = ViewOf(arg);
    if (!view || !view->byte_hull) continue;
    const auto alignment = selected_->GetMemAlignment(view->space);
    CHECK_SPAN(alignment > 0 && view->byte_hull->begin % alignment == 0, call->span_)
        << call->op_->name_ << " requires a " << alignment << "-byte aligned "
        << MemorySpaceToString(view->space) << " address";
  }
}

void SyncFootprintResolver::RequireVecTransferPlacement(const backend::BufferSyncOperation& operation) const {
  const auto& call = operation.Operation();
  const bool insert = IsOp(call, "buffer.insert");
  if ((!insert && !IsOp(call, "buffer.copy")) || operation.Implementation().Pipe() != PipeType::V) return;
  constexpr int64_t kBlockBytes = 32;
  const char* name = insert ? "Vec insertion" : "Vec copy";
  const auto full_window = [&](const ExprPtr& operand) {
    const auto type = As<BufferType>(operand->GetType());
    const auto* view = ViewOf(operand);
    // Row-prefix TMOV uses a contiguous prefix of a placed allocation.
    // The allocation enclosure is suitable for alignment and separation,
    // but does not certify a whole-window overwrite.
    const bool row_prefix =
        backend::IsMinimumPaddedVecRowGeometry(type) || backend::IsColumnVectorBufferGeometry(type);
    auto window = row_prefix && view && view->kind == SyncViewKind::PlacedLocal && !view->peer_borrow
                      ? view->byte_hull
                      : ExactFullWindow(operand);
    if (insert) {
      // TINSERT consumes a partial-valid source but requires the same fixed
      // dense physical pitch. Native placement does not certify a full write.
      window.reset();
      const int64_t width = type->shape_[1] * type->dtype_.GetByte();
      if (view && !view->peer_borrow && view->byte_hull && view->vec_lattice &&
          view->vec_lattice->base == view->byte_hull->begin && view->vec_lattice->pitch == width &&
          view->vec_lattice->width == width && view->vec_lattice->rows == type->shape_[0]) {
        window = view->byte_hull;
      }
    }
    const auto bytes = backend::PhysicalBufferBytes(type);
    CHECK_SPAN(window && bytes && window->begin % kBlockBytes == 0 &&
                   __int128(window->end) - window->begin == *bytes,
               call->span_)
        << name << " needs an aligned, static contiguous placed byte window for each operand";
    return *window;
  };
  const auto source = full_window(call->args_[0]);
  const auto destination = full_window(call->args_[insert ? 3 : 1]);
  CHECK_SPAN(source.end <= destination.begin || destination.end <= source.begin, call->span_)
      << name << " requires physically disjoint source and destination windows";
}

void SyncFootprintResolver::PrescanDynamicValidTargets(const StmtPtr& stmt) {
  if (!stmt) return;
  if (const auto seq = As<SeqStmts>(stmt)) {
    for (const auto& c : seq->stmts_) PrescanDynamicValidTargets(c);
  } else if (const auto branch = As<IfStmt>(stmt)) {
    PrescanDynamicValidTargets(branch->then_body_->stmts_);
    if (branch->HasElse()) PrescanDynamicValidTargets(branch->else_body_->stmts_);
  } else if (const auto loop = As<ForStmt>(stmt)) {
    PrescanDynamicValidTargets(loop->body_->stmts_);
  } else if (const auto loop = As<WhileStmt>(stmt)) {
    PrescanDynamicValidTargets(loop->body_->stmts_);
  } else if (const auto eval = As<EvalStmt>(stmt)) {
    if (const auto call = As<Call>(eval->expr_);
        call && IsOp(call, "buffer.set_validshape") && !call->args_.empty()) {
      dynamic_valid_targets_.insert(call->args_[0].get());
    }
  }
}

void SyncFootprintResolver::WalkFunction(const FunctionPtr& owner) {
  for (const auto& param : owner->params_) {
    if (const auto tensor = As<TensorType>(param->GetType())) {
      const auto memory = tensor->memref_.value_or(nullptr);
      ExprPtr gm_root = memory ? ExprPtr(memory->base_) : ExprPtr(param);
      gm_roots_.emplace(param.get(), gm_root);
      SyncResolvedView view;
      view.kind = SyncViewKind::ExternalTensor;
      view.space = MemorySpace::DDR;
      view.gm_descriptor = param;
      view.gm_byte_root = param;
      views_.emplace(param.get(), std::move(view));
    }
  }
  WalkStmt(owner->body_);
}

void SyncFootprintResolver::WalkStmt(const StmtPtr& stmt) {
  if (!stmt) return;
  if (const auto seq = As<SeqStmts>(stmt)) {
    for (const auto& c : seq->stmts_) WalkStmt(c);
  } else if (const auto branch = As<IfStmt>(stmt)) {
    WalkStmt(branch->then_body_->stmts_);
    if (branch->HasElse()) WalkStmt(branch->else_body_->stmts_);
  } else if (const auto loop = As<ForStmt>(stmt)) {
    WalkStmt(loop->body_->stmts_);
  } else if (const auto loop = As<WhileStmt>(stmt)) {
    WalkStmt(loop->body_->stmts_);
  } else if (const auto assign = As<AssignStmt>(stmt)) {
    ResolveAssign(assign);
  }
}

void SyncFootprintResolver::ResolveAssign(const AssignStmtPtr& assign) {
  const auto& var = assign->var_;
  const auto& value = assign->value_;
  const auto definition = As<Call>(value);
  if (subview_backing_.count(value.get()) || IsOp(definition, "buffer.subview") ||
      (IsOp(definition, "buffer.reshape") && !definition->args_.empty() &&
       subview_backing_.count(definition->args_[0].get()))) {
    subview_backing_.insert(var.get());
  }

  if (const auto gm = gm_roots_.find(value.get()); gm != gm_roots_.end()) {
    gm_roots_.emplace(var.get(), gm->second);
  }
  if (const auto existing = ViewOf(value)) {
    SyncResolvedView copy = *existing;
    if (const auto buf_type = As<BufferType>(var->GetType())) {
      copy.type = buf_type;
      copy.static_full_valid = copy.static_full_valid && HasFullStaticValidShape(buf_type);
      if (copy.vec_lattice) copy.vec_lattice->exact = copy.static_full_valid;
      if (copy.matrix_box) copy.matrix_box->exact = copy.static_full_valid;
    }
    if (copy.gm_descriptor && var->GetType() != value->GetType()) {
      copy.gm_descriptor.reset();
      copy.gm_byte_root.reset();
    }
    views_.emplace(var.get(), std::move(copy));
    return;
  }

  const auto call = As<Call>(value);
  if (!call) return;

  // Handle GM tensor alias non-payload descriptors (e.g. tensor.view / tensor.alias).
  if (const auto tensor = As<TensorType>(var->GetType())) {
    if (IsOp(call, "tensor.view") && !call->args_.empty()) {
      const auto* parent = ViewOf(call->args_[0]);
      if (parent) {
        const auto origin = GmViewOrigin(call, *parent, tensor, assign.get(), *prover_);
        if (origin) {
          SyncResolvedView view;
          view.kind = SyncViewKind::ExternalTensor;
          view.gm_descriptor = var;
          view.gm_byte_root = parent->gm_byte_root;
          view.gm_byte_origin = *origin;
          views_.emplace(var.get(), std::move(view));
        }
      }
    }
    if (selected_ || !target_.empty()) {
      if (const auto descriptor = selected_ ? backend::QualifyBufferSyncNonPayload(call, *selected_)
                                            : backend::QualifyBufferSyncNonPayload(call, target_)) {
        const auto& ownership = descriptor->Result();
        if (ownership.behavior == BufferResultBehavior::Alias && ownership.alias_arg &&
            *ownership.alias_arg < call->args_.size()) {
          if (const auto found = gm_roots_.find(call->args_[*ownership.alias_arg].get());
              found != gm_roots_.end()) {
            gm_roots_.emplace(var.get(), found->second);
          }
        }
      }
      return;
    }
    if (!call->args_.empty()) {
      if (const auto found = gm_roots_.find(call->args_[0].get()); found != gm_roots_.end()) {
        if (IsOp(call, "tensor.view") || IsOp(call, "tensor.reshape")) {
          gm_roots_.emplace(var.get(), found->second);
        }
      }
    }
    return;
  }

  if (resolve_peer_slots_ && IsOp(call, "buffer.peer_reserve")) {
    const auto base = call->GetKwarg<int>("base", -1);
    const auto size = call->GetKwarg<int>("size", 0);
    if (base >= 0 && size > 0) {
      peer_reserves_.emplace(var.get(), backend::BufferSyncByteWindow{base, int64_t{base} + size});
    }
    return;
  }

  const bool peer_pop = resolve_peer_slots_ && IsOp(call, "buffer.peer_pop");
  if (peer_pop || IsOp(call, "buffer.alloc") || IsOp(call, "buffer.alloc_multi")) {
    if (call->args_.size() != 2) return;
    std::optional<int64_t> address;
    std::optional<backend::BufferSyncByteWindow> peer_reserve;
    if (peer_pop) {
      if (const auto found = peer_reserves_.find(call->args_[0].get()); found != peer_reserves_.end()) {
        address = found->second.begin;
        peer_reserve = found->second;
      }
    } else if (const auto placed = As<ConstInt>(call->args_[1])) {
      address = placed->value_;
    } else if (prover_) {
      if (const auto range = prover_->LookupAtCut(assign.get(), call->args_[1]); range && range->is_const()) {
        address = range->lo;
      }
    }
    const auto multi = As<MultiBufferType>(var->GetType());
    const auto elem_type = multi ? multi->element_type_ : As<BufferType>(var->GetType());
    const auto slot_bytes_opt = backend::PhysicalBufferBytes(elem_type);
    if (!address || *address < 0 || !slot_bytes_opt || !elem_type ||
        *slot_bytes_opt > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      return;
    }

    const int64_t slot_count = multi ? multi->slot_count_ : 1;
    if (slot_count <= 0) return;
    const int64_t slot_bytes = *slot_bytes_opt;
    if (multi && slot_count > 1) {
      // A placement-only query can use the current placement policy without
      // qualifying any target-specific payload effects.
      const auto* selected = !selected_ && target_.empty() ? PassContext::CurrentBackend() : selected_;
      if (!selected) return;
      const auto alignment = selected->GetMemAlignment(elem_type->memory_space_);
      if (!alignment || slot_bytes % alignment != 0) return;
    }
    const __int128 total_bytes = __int128(slot_bytes) * slot_count;
    const __int128 end = __int128(*address) + total_bytes;
    if (end > std::numeric_limits<int64_t>::max()) return;

    const int64_t rows = elem_type->shape_.size() >= 1 ? elem_type->shape_[0] : 0;
    const int64_t cols = elem_type->shape_.size() >= 2 ? elem_type->shape_[1] : 0;

    // Find matching co-addressed canonical root (including Mat NZ <-> ZN transpose views).
    size_t root_id = 0;
    bool axis_swapped = false;
    if (!peer_pop && IsMatrixSpace(elem_type->memory_space_)) {
      for (const auto& root : roots_) {
        if (!root.placed || root.peer_borrow || root.address != *address || root.bytes != total_bytes ||
            root.slot_count != slot_count)
          continue;
        if (IsIdenticalMatLayout(root, elem_type)) {
          root_id = root.id;
          axis_swapped = false;
          break;
        }
        if (IsTransposedMatPair(root, elem_type)) {
          root_id = root.id;
          axis_swapped = true;
          break;
        }
      }
    }
    if (root_id == 0) {
      root_id = roots_.size() + 1;
      SyncCanonicalRoot root;
      root.id = root_id;
      root.space = elem_type->memory_space_;
      root.placed = true;
      root.address = *address;
      root.bytes = static_cast<int64_t>(total_bytes);
      root.slot_count = slot_count;
      root.slot_bytes = slot_bytes;
      root.rows = rows;
      root.columns = cols;
      root.canonical_layout = IsMatrixSpace(elem_type->memory_space_) ? elem_type : nullptr;
      root.peer_borrow = peer_pop ? var.get() : nullptr;
      roots_.push_back(std::move(root));
    }

    SyncResolvedView view;
    view.kind = SyncViewKind::PlacedLocal;
    view.space = elem_type->memory_space_;
    view.root_id = root_id;
    view.type = elem_type;
    view.byte_hull = backend::BufferSyncByteWindow{*address, static_cast<int64_t>(end)};
    view.base_byte_offset = *address;
    view.fixed_vec_origin = view.space == MemorySpace::Vec && !multi && !peer_pop;
    view.peer_borrow = peer_pop ? var.get() : nullptr;
    view.peer_reserve = peer_reserve;
    view.axis_swapped = axis_swapped;
    view.valid_matrix_coords = IsMatrixSpace(elem_type->memory_space_);
    view.dynamic_valid_touched = IsDynamicValidTouched(var.get());
    view.static_full_valid = !multi && HasFullStaticValidShape(elem_type) && !view.dynamic_valid_touched;

    if (elem_type->memory_space_ == MemorySpace::Vec && elem_type->shape_.size() == 2 && rows > 0 &&
        cols > 0 && elem_type->dtype_.GetBit() % 8 == 0 &&
        (backend::DenseBufferBytes(elem_type) || backend::IsColumnVectorBufferGeometry(elem_type) ||
         backend::IsFullPaddedVec(elem_type) || backend::IsMinimumPaddedVecRowGeometry(elem_type))) {
      const int64_t elem_bytes = elem_type->dtype_.GetByte();
      view.row_pitch_bytes = cols * elem_bytes;
      if (!multi) {
        view.vec_lattice = StridedByteFootprint{*address, view.row_pitch_bytes, rows, cols * elem_bytes,
                                                view.static_full_valid};
      }
    } else if (!multi && IsMatrixSpace(elem_type->memory_space_)) {
      const auto& root = roots_[root_id - 1];
      view.matrix_box =
          MatrixBoxFootprint{root_id, 0, 0, 0, root.rows, 0, root.columns, view.static_full_valid};
    }

    views_.emplace(var.get(), std::move(view));
    return;
  }

  if (IsOp(call, "buffer.slot") && call->args_.size() == 2) {
    const auto* parent = ViewOf(call->args_[0]);
    const auto multi = As<MultiBufferType>(call->args_[0]->GetType());
    const auto dst_type = As<BufferType>(var->GetType());
    if (!parent || !parent->byte_hull || !multi || !dst_type || parent->root_id == 0) return;
    const auto& root = roots_[parent->root_id - 1];
    const auto idx_range = prover_->LookupAtCut(assign.get(), FootprintRangeOperands(call)[0]);
    if (!idx_range || idx_range->lo < 0 || idx_range->hi >= multi->slot_count_) {
      // Unproved slot index: leave unmapped (`Unknown`, byte_hull = std::nullopt) to preserve
      // workspace-separation refusals and Wildcard Domain 0 fallback.
      return;
    }

    const __int128 begin = __int128(root.address) + __int128(idx_range->lo) * root.slot_bytes;
    const __int128 end = __int128(root.address) + __int128(idx_range->hi + 1) * root.slot_bytes;
    if (end <= begin || end > parent->byte_hull->end) return;

    SyncResolvedView view;
    view.kind = SyncViewKind::Slot;
    view.space = dst_type->memory_space_;
    view.root_id = parent->root_id;
    view.type = dst_type;
    view.byte_hull = backend::BufferSyncByteWindow{static_cast<int64_t>(begin), static_cast<int64_t>(end)};
    view.base_byte_offset = static_cast<int64_t>(begin);
    view.row_pitch_bytes = parent->row_pitch_bytes;
    view.slot_selector = *idx_range;
    view.axis_swapped = parent->axis_swapped;
    view.valid_matrix_coords = parent->valid_matrix_coords && IsMatrixSpace(dst_type->memory_space_);
    const bool is_const_slot = idx_range->is_const();
    view.fixed_vec_origin = view.space == MemorySpace::Vec && is_const_slot && !root.peer_borrow;
    view.static_full_valid =
        is_const_slot && HasFullStaticValidShape(dst_type) && !IsDynamicValidTouched(var.get());

    if (dst_type->memory_space_ == MemorySpace::Vec && dst_type->shape_.size() == 2 &&
        dst_type->shape_[0] > 0 && dst_type->shape_[1] > 0 && dst_type->dtype_.GetBit() % 8 == 0 &&
        view.row_pitch_bytes > 0) {
      const int64_t elem_bytes = dst_type->dtype_.GetByte();
      if (is_const_slot) {
        view.vec_lattice =
            StridedByteFootprint{static_cast<int64_t>(begin), view.row_pitch_bytes, dst_type->shape_[0],
                                 dst_type->shape_[1] * elem_bytes, view.static_full_valid};
      } else {
        view.vec_lattice = StridedByteFootprint{static_cast<int64_t>(begin), view.row_pitch_bytes,
                                                (idx_range->hi - idx_range->lo + 1) * dst_type->shape_[0],
                                                dst_type->shape_[1] * elem_bytes, false};
      }
    } else if (IsMatrixSpace(dst_type->memory_space_)) {
      view.matrix_box =
          MatrixBoxFootprint{parent->root_id, idx_range->lo,         idx_range->hi, 0, root.rows, 0,
                             root.columns,    view.static_full_valid};
    }

    if (!is_const_slot && idx_range->affine_frame != nullptr && idx_range->modulus > 0) {
      view.slot_fiber = {
          IterationFiber::Kind::ModularSlot,
          idx_range->affine_frame,
          idx_range->modulus,
          idx_range->affine_coeff,
          idx_range->affine_base,
          1,
          0,
          nullptr,
          {IterationFiberBasis::Kind::SlotPartition, root.space, 0, root.address, root.slot_bytes}};
    }

    views_.emplace(var.get(), std::move(view));
    return;
  }

  if (IsOp(call, "buffer.subview") && call->args_.size() >= 2) {
    const auto* parent = ViewOf(call->args_[0]);
    const auto parent_type = As<BufferType>(call->args_[0]->GetType());
    const auto dst_type = As<BufferType>(var->GetType());
    const auto offsets = As<MakeTuple>(call->args_[1]);
    if (!parent || !parent->byte_hull) return;

    SyncResolvedView view;
    view.kind = SyncViewKind::VecSubview;
    view.space = dst_type ? dst_type->memory_space_ : parent->space;
    view.root_id = parent->root_id;
    view.type = dst_type;
    view.byte_hull = parent->byte_hull;
    view.base_byte_offset = parent->base_byte_offset;
    view.row_pitch_bytes = parent->row_pitch_bytes;
    view.slot_selector = parent->slot_selector;
    view.slot_fiber = parent->slot_fiber;
    view.peer_borrow = parent->peer_borrow;
    view.peer_reserve = parent->peer_reserve;
    view.axis_swapped = parent->axis_swapped;
    view.static_full_valid = false;

    if (parent_type && dst_type && offsets && offsets->elements_.size() == 2 &&
        parent_type->memory_space_ == MemorySpace::Vec && dst_type->memory_space_ == MemorySpace::Vec &&
        parent_type->shape_.size() == 2 && dst_type->shape_.size() == 2 && dst_type->shape_[0] > 0 &&
        dst_type->shape_[1] > 0 && dst_type->dtype_.GetBit() % 8 == 0 && parent->row_pitch_bytes > 0) {
      const int64_t elem_bytes = dst_type->dtype_.GetByte();
      const int64_t pitch = parent->row_pitch_bytes;
      const int64_t max_r = std::max<int64_t>(0, parent_type->shape_[0] - dst_type->shape_[0]);
      const int64_t max_c = std::max<int64_t>(0, parent_type->shape_[1] - dst_type->shape_[1]);

      const auto [row, col] = FootprintRangeOperands(call);
      const auto r_opt = prover_->LookupAtCut(assign.get(), row);
      const auto c_opt = prover_->LookupAtCut(assign.get(), col);
      int64_t r_lo = 0, r_hi = max_r;
      int64_t c_lo = 0, c_hi = max_c;
      if (r_opt) {
        r_lo = std::max<int64_t>(0, r_opt->lo);
        r_hi = std::min<int64_t>(max_r, r_opt->hi);
        if (r_lo > r_hi) {
          r_lo = 0;
          r_hi = max_r;
        }
      }
      if (c_opt) {
        c_lo = std::max<int64_t>(0, c_opt->lo);
        c_hi = std::min<int64_t>(max_c, c_opt->hi);
        if (c_lo > c_hi) {
          c_lo = 0;
          c_hi = max_c;
        }
      }
      // A moving parent's base_byte_offset is only a lower bound. For a chained
      // subview, require a lattice of exactly the parent's static shape: any
      // movement in the lattice adds rows or widens its byte intervals.
      const bool parent_static_origin =
          (parent->kind == SyncViewKind::PlacedLocal) ||
          (parent->kind == SyncViewKind::Slot && parent->slot_selector &&
           parent->slot_selector->is_const()) ||
          (parent->kind == SyncViewKind::VecSubview && parent->fiber.kind == IterationFiber::Kind::Wildcard &&
           parent->byte_hull->begin == parent->base_byte_offset && parent->vec_lattice.has_value() &&
           parent->vec_lattice->base == parent->base_byte_offset &&
           parent->vec_lattice->rows == parent_type->shape_[0] &&
           parent->vec_lattice->width == __int128(parent_type->shape_[1]) * elem_bytes);

      if (parent_static_origin) {
        const __int128 begin =
            __int128(parent->base_byte_offset) + __int128(r_lo) * pitch + __int128(c_lo) * elem_bytes;
        const __int128 end = __int128(parent->base_byte_offset) +
                             (__int128(r_hi) + dst_type->shape_[0] - 1) * pitch +
                             (__int128(c_hi) + dst_type->shape_[1]) * elem_bytes;
        if (begin >= parent->byte_hull->begin && end > begin && end <= parent->byte_hull->end) {
          view.byte_hull =
              backend::BufferSyncByteWindow{static_cast<int64_t>(begin), static_cast<int64_t>(end)};
          view.base_byte_offset = static_cast<int64_t>(begin);
          const bool const_offsets = (r_lo == r_hi && c_lo == c_hi);
          const auto valid = call->args_.size() == 3 ? As<MakeTuple>(call->args_[2]) : nullptr;
          const auto valid_matches_shape = [&](size_t axis) {
            if (!valid || valid->elements_.size() != 2) return false;
            const auto extent = As<ConstInt>(valid->elements_[axis]);
            return extent && extent->value_ == dst_type->shape_[axis];
          };
          const bool full_valid_operand =
              call->args_.size() == 2 || (valid_matches_shape(0) && valid_matches_shape(1));
          const bool proved_offsets = r_opt && c_opt && r_opt->is_const() && c_opt->is_const() &&
                                      r_opt->lo >= 0 && r_opt->hi <= max_r && c_opt->lo >= 0 &&
                                      c_opt->hi <= max_c;
          view.fixed_vec_origin = parent->fixed_vec_origin && proved_offsets;
          view.static_full_valid = parent->static_full_valid && proved_offsets && full_valid_operand &&
                                   HasFullStaticValidShape(dst_type) && !IsDynamicValidTouched(var.get());
          if (const_offsets) {
            view.vec_lattice = StridedByteFootprint{static_cast<int64_t>(begin), pitch, dst_type->shape_[0],
                                                    dst_type->shape_[1] * elem_bytes, view.static_full_valid};
          } else if (c_lo == c_hi) {
            if (dst_type->shape_[0] == 1 && r_opt && r_opt->affine_frame && r_opt->modulus == 0 &&
                r_opt->affine_coeff > 1 && !r_opt->symbolic_base && r_opt->lo >= 0 && r_opt->hi <= max_r &&
                r_lo == r_opt->lo && (r_hi - r_lo) % r_opt->affine_coeff == 0) {
              const __int128 step_bytes = __int128(r_opt->affine_coeff) * pitch;
              const int64_t count = (r_hi - r_lo) / r_opt->affine_coeff + 1;
              if (step_bytes <= std::numeric_limits<int64_t>::max()) {
                view.vec_lattice =
                    StridedByteFootprint{static_cast<int64_t>(begin), static_cast<int64_t>(step_bytes), count,
                                         dst_type->shape_[1] * elem_bytes, false};
              }
            }
            if (!view.vec_lattice) {
              view.vec_lattice =
                  StridedByteFootprint{static_cast<int64_t>(begin), pitch, r_hi - r_lo + dst_type->shape_[0],
                                       dst_type->shape_[1] * elem_bytes, false};
            }
          } else if (r_lo == r_hi && dst_type->shape_[0] == 1) {
            if (c_opt && c_opt->affine_frame && c_opt->modulus == 0 && c_opt->affine_coeff > 1 &&
                !c_opt->symbolic_base && c_opt->lo >= 0 && c_opt->hi <= max_c && c_lo == c_opt->lo &&
                (c_hi - c_lo) % c_opt->affine_coeff == 0) {
              const __int128 step_bytes = __int128(c_opt->affine_coeff) * elem_bytes;
              const int64_t count = (c_hi - c_lo) / c_opt->affine_coeff + 1;
              if (step_bytes <= std::numeric_limits<int64_t>::max()) {
                view.vec_lattice =
                    StridedByteFootprint{static_cast<int64_t>(begin), static_cast<int64_t>(step_bytes), count,
                                         dst_type->shape_[1] * elem_bytes, false};
              }
            }
            if (!view.vec_lattice) {
              view.vec_lattice =
                  StridedByteFootprint{static_cast<int64_t>(begin), pitch, 1,
                                       (c_hi - c_lo + dst_type->shape_[1]) * elem_bytes, false};
            }
          } else {
            // Both row and column vary: use bounding strided rows with combined column width.
            view.vec_lattice =
                StridedByteFootprint{static_cast<int64_t>(begin), pitch, r_hi - r_lo + dst_type->shape_[0],
                                     (c_hi - c_lo + dst_type->shape_[1]) * elem_bytes, false};
          }

          // Fiber consumers can compare distinct allocations whose byte hulls
          // overlap. Use the parent's physical origin and the fixed orthogonal
          // offset to put both fibers in the same byte coordinate system.
          const __int128 slice_extent =
              __int128(dst_type->shape_[0] - 1) * pitch + __int128(dst_type->shape_[1]) * elem_bytes;
          const __int128 parent_origin = parent->base_byte_offset;
          if (r_opt && r_opt->affine_frame && r_opt->modulus == 0 && r_opt->affine_coeff != 0 &&
              ((c_opt && !c_opt->affine_frame && c_opt->is_const()) || max_c == 0)) {
            view.fiber =
                MakeVecAffineFiber(*r_opt, pitch, parent_origin + __int128(c_lo) * elem_bytes, slice_extent);
          } else if (c_opt && c_opt->affine_frame && c_opt->modulus == 0 && c_opt->affine_coeff != 0 &&
                     ((r_opt && !r_opt->affine_frame && r_opt->is_const()) || max_r == 0) &&
                     dst_type->shape_[0] == 1) {
            view.fiber =
                MakeVecAffineFiber(*c_opt, elem_bytes, parent_origin + __int128(r_lo) * pitch, slice_extent);
          }
        }
      } else if (parent->vec_lattice && c_lo == c_hi && r_lo == r_hi && r_lo == 0 &&
                 dst_type->shape_[0] == parent_type->shape_[0]) {
        // Chained column subview inside a moving parent: preserve parent column movement!
        const __int128 parent_static_width = __int128(parent_type->shape_[1]) * elem_bytes;
        const __int128 col_spread = __int128(parent->vec_lattice->width) - parent_static_width;
        if (col_spread >= 0) {
          const __int128 new_base = __int128(parent->vec_lattice->base) + __int128(c_lo) * elem_bytes;
          const __int128 new_width = __int128(dst_type->shape_[1]) * elem_bytes + col_spread;
          const __int128 row_span = parent->vec_lattice->rows > 1
                                        ? __int128(parent->vec_lattice->rows - 1) * parent->vec_lattice->pitch
                                        : 0;
          if (new_base >= parent->byte_hull->begin &&
              new_base + row_span + new_width <= parent->byte_hull->end &&
              new_width <= std::numeric_limits<int64_t>::max() &&
              (parent->vec_lattice->rows == 1 || new_width <= parent->vec_lattice->pitch)) {
            view.vec_lattice =
                StridedByteFootprint{static_cast<int64_t>(new_base), parent->vec_lattice->pitch,
                                     parent->vec_lattice->rows, static_cast<int64_t>(new_width), false};
          }
          if (parent->fiber.kind == IterationFiber::Kind::AffineSlice && dst_type->shape_[0] == 1) {
            const __int128 slice_extent = __int128(dst_type->shape_[1]) * elem_bytes;
            // The parent fiber already carries the physical origin and movement.
            const __int128 new_off = __int128(parent->fiber.offset) + __int128(c_lo) * elem_bytes;
            if (FitsAffineByteInterval(new_off, slice_extent)) {
              view.fiber = parent->fiber;
              view.fiber.offset = static_cast<int64_t>(new_off);
              view.fiber.extent = static_cast<int64_t>(slice_extent);
            }
          }
        }
      }
    }

    views_.emplace(var.get(), std::move(view));
    return;
  }

  if (IsOp(call, "buffer.reshape") && call->args_.size() == 1) {
    const auto* parent = ViewOf(call->args_[0]);
    const auto src_type = As<BufferType>(call->args_[0]->GetType());
    const auto dst_type = As<BufferType>(var->GetType());
    if (!parent || !parent->byte_hull || !dst_type) return;

    SyncResolvedView view = *parent;
    view.kind = SyncViewKind::Reshape;
    view.type = dst_type;
    view.static_full_valid = false;

    if (dst_type->memory_space_ == MemorySpace::Vec) {
      const bool src_contiguous =
          src_type && src_type->shape_.size() == 2 &&
          (src_type->shape_[0] == 1 ||
           (src_type->dtype_.GetBit() % 8 == 0 &&
            parent->row_pitch_bytes == src_type->shape_[1] * src_type->dtype_.GetByte()));
      const auto bytes = backend::PhysicalBufferBytes(dst_type);
      const __int128 hull_bytes = __int128(parent->byte_hull->end) - parent->byte_hull->begin;
      if (src_contiguous && bytes && *bytes == hull_bytes && dst_type->shape_.size() == 2 &&
          dst_type->shape_[0] > 0 && dst_type->shape_[1] > 0 && dst_type->dtype_.GetBit() % 8 == 0) {
        view.row_pitch_bytes = dst_type->shape_[1] * dst_type->dtype_.GetByte();
        view.static_full_valid = parent->static_full_valid && HasFullStaticValidShape(dst_type) &&
                                 !IsDynamicValidTouched(var.get());
        view.vec_lattice =
            StridedByteFootprint{parent->byte_hull->begin, view.row_pitch_bytes, dst_type->shape_[0],
                                 view.row_pitch_bytes, view.static_full_valid};
      } else {
        view.fixed_vec_origin = false;
        view.row_pitch_bytes = 0;
        view.vec_lattice.reset();
      }
    } else if (IsMatrixSpace(dst_type->memory_space_) && parent->root_id > 0) {
      const auto& root = roots_[parent->root_id - 1];
      if (parent->valid_matrix_coords && IsIdenticalMatLayout(root, dst_type)) {
        view.axis_swapped = false;
        view.valid_matrix_coords = true;
      } else if (parent->valid_matrix_coords && IsTransposedMatPair(root, dst_type)) {
        view.axis_swapped = true;
        view.valid_matrix_coords = true;
      } else {
        view.axis_swapped = false;
        view.valid_matrix_coords = false;
      }
      if (view.valid_matrix_coords) {
        view.static_full_valid = parent->static_full_valid && HasFullStaticValidShape(dst_type) &&
                                 !IsDynamicValidTouched(var.get());
        if (parent->matrix_box) {
          view.matrix_box = parent->matrix_box;
          view.matrix_box->exact = view.static_full_valid;
        }
      } else {
        view.static_full_valid = false;
        view.matrix_box.reset();
      }
    }

    views_.emplace(var.get(), std::move(view));
    return;
  }
}

backend::BufferSyncOperation SyncFootprintResolver::QualifyPayload(const CallPtr& call, FunctionType core,
                                                                   bool verify_readonly_gm_in_unit) const {
  const auto select_subview = SelectHasSubviewBacking(call);
  CHECK(!IsOp(call, "buffer.sel") || select_subview.has_value()) << "Select backing is unavailable";
  auto operation = selected_ ? backend::QualifyBufferSyncOperation(call, core, *selected_,
                                                                   verify_readonly_gm_in_unit, select_subview)
                             : backend::QualifyBufferSyncOperation(
                                   call, core, target_, verify_readonly_gm_in_unit, select_subview);
  RequireVecTransferPlacement(operation);
  RequireAccReluInsertPlacement(call);
  RequireWorkspaceSeparation(operation);
  if (operation.Implementation().VariantId() == "aiv_partsel") RequirePartialSelectPlacement(call);
  return operation;
}

std::vector<ResolvedBufferAccess> SyncFootprintResolver::ResolvePayload(
    const Stmt* cut, const backend::BufferSyncOperation& op, bool use_gm_roots,
    const OffsetAlignmentQuery& aligned_offset) const {
  std::vector<ResolvedBufferAccess> accesses;
  accesses.reserve(op.ArgumentEffects().size() + op.Implementation().ImplicitEffects().size());
  const auto& call = op.Operation();
  for (size_t i = 0; i < op.ArgumentEffects().size(); ++i) {
    const auto mode = op.ArgumentEffects()[i].data;
    if (mode == BufferAccess::None) continue;
    const auto& operand = call->args_[i];
    const auto buffer = As<BufferType>(operand->GetType());
    CHECK_SPAN(buffer || As<TensorType>(operand->GetType()), operand->span_)
        << "Selected payload data operand has no qualified storage space";
    const auto space = buffer ? buffer->memory_space_ : MemorySpace::DDR;
    auto footprint = ResolveOperand(cut, call, i, mode, space, use_gm_roots, resolve_peer_slots_,
                                    &op.Implementation().OperandContract(i), aligned_offset);
    if (const auto row = ExactVecInsertRowWindow(op, i)) {
      const auto width = row->end - row->begin;
      footprint.byte_hull = row;
      footprint.vec_lattice = StridedByteFootprint{row->begin, width, 1, width, true};
      if (footprint.write && !footprint.read) {
        // Retire only readers covered by this native write. The rest of
        // the destination view remains live across the cut.
        footprint.definite_overwrite = row;
      }
    }
    accesses.push_back({i, std::move(footprint), std::nullopt});
  }
  for (const auto& effect : op.Implementation().ImplicitEffects()) {
    INTERNAL_CHECK_SPAN(effect.space != MemorySpace::DDR && effect.begin >= 0 && effect.begin < effect.end,
                        call->span_)
        << "Invalid physical bounds for qualified native scratch";
    ResolvedOperandFootprint footprint;
    footprint.space = effect.space;
    footprint.read = effect.data == BufferAccess::Read || effect.data == BufferAccess::ReadWrite;
    footprint.write = effect.data == BufferAccess::Write || effect.data == BufferAccess::ReadWrite;
    footprint.byte_hull = backend::BufferSyncByteWindow{effect.begin, effect.end};
    if (effect.space == MemorySpace::Vec) {
      const auto width = effect.end - effect.begin;
      footprint.vec_lattice = StridedByteFootprint{effect.begin, width, 1, width, effect.exact_footprint};
    }
    if (footprint.write && !footprint.read && effect.exact_footprint) {
      footprint.definite_overwrite = footprint.byte_hull;
    }
    accesses.push_back({std::nullopt, std::move(footprint), effect.reserved_workspace});
  }
  return accesses;
}

backend::BufferSyncByteWindow WidenVecReadWindowForGranularity(
    const SyncResolvedView& view, const backend::BufferSyncByteWindow& hull, int64_t granularity_bytes,
    uint64_t ub_capacity, std::optional<StridedByteFootprint>* vec_lattice) {
  if (granularity_bytes <= 0) return hull;
  __int128 rows = 0;
  __int128 row_width_bytes = 0;
  __int128 pitch = 0;
  __int128 last_row_start = 0;
  if (view.vec_lattice) {
    const auto& lattice = *view.vec_lattice;
    CHECK(lattice.rows > 0 && lattice.width > 0 && lattice.pitch > 0)
        << "Per-row native read rounding requires positive Vec lattice geometry";
    rows = lattice.rows;
    row_width_bytes = lattice.width;
    pitch = lattice.pitch;
    last_row_start = std::max<__int128>(__int128(lattice.base) + (rows - 1) * pitch,
                                        __int128(hull.end) - row_width_bytes);
  } else {
    CHECK(view.type && view.type->shape_.size() == 2 && view.type->dtype_.GetBit() % 8 == 0 &&
          view.row_pitch_bytes > 0)
        << "Per-row native read rounding requires rank-2 byte-addressable Vec geometry with positive pitch";
    rows = view.type->shape_[0];
    row_width_bytes = __int128(view.type->shape_[1]) * view.type->dtype_.GetByte();
    pitch = view.row_pitch_bytes;
    CHECK(rows > 0 && row_width_bytes > 0)
        << "Per-row native read rounding requires positive row count and row width";
    last_row_start = std::max<__int128>(__int128(hull.begin) + (rows - 1) * pitch,
                                        __int128(hull.end) - row_width_bytes);
  }
  const __int128 active_rows =
      (!view.dynamic_valid_touched && view.type && view.type->valid_shape_.size() == 2 &&
       view.type->valid_shape_[0] > 0 && view.type->valid_shape_[0] < rows)
          ? __int128(view.type->valid_shape_[0])
          : rows;
  if (view.vec_lattice) {
    const auto& lattice = *view.vec_lattice;
    last_row_start = active_rows < rows
                         ? __int128(lattice.base) + (active_rows - 1) * pitch
                         : std::max<__int128>(__int128(lattice.base) + (rows - 1) * pitch,
                                              __int128(hull.end) - row_width_bytes);
  } else {
    last_row_start = active_rows < rows
                         ? __int128(hull.begin) + (active_rows - 1) * pitch
                         : std::max<__int128>(__int128(hull.begin) + (rows - 1) * pitch,
                                              __int128(hull.end) - row_width_bytes);
  }
  const __int128 gran = granularity_bytes;
  const __int128 rounded_row_width = ((row_width_bytes + gran - 1) / gran) * gran;
  const __int128 widened_end = std::max<__int128>(hull.end, last_row_start + rounded_row_width);
  CHECK(hull.begin >= 0 && last_row_start >= hull.begin && widened_end >= hull.begin &&
        widened_end <= static_cast<__int128>(ub_capacity))
      << "Rounded per-row native vector read [" << hull.begin << ", "
      << static_cast<int64_t>(widened_end) << ") exceeds UB backing storage capacity (" << ub_capacity
      << " bytes)";
  backend::BufferSyncByteWindow widened{hull.begin, static_cast<int64_t>(widened_end)};
  if (vec_lattice && widened.end > hull.end) {
    if (view.vec_lattice && rounded_row_width < pitch) {
      const auto& lattice = *view.vec_lattice;
      *vec_lattice = StridedByteFootprint{lattice.base, lattice.pitch, lattice.rows,
                                          static_cast<int64_t>(rounded_row_width), false};
    } else {
      const int64_t span = widened.end - widened.begin;
      *vec_lattice = StridedByteFootprint{widened.begin, span, 1, span, false};
    }
  }
  return widened;
}

ResolvedOperandFootprint SyncFootprintResolver::ResolveOperand(
    const Stmt* cut, const CallPtr& call, size_t arg_idx, BufferAccess mode, MemorySpace space,
    bool disjoint_gm, bool peer_slot_relative,
    const backend::BufferOperandSyncContract* operand_contract,
    const OffsetAlignmentQuery& aligned_offset) const {
  ResolvedOperandFootprint out;
  out.space = space;
  out.read = (mode == BufferAccess::Read || mode == BufferAccess::ReadWrite);
  out.write = (mode == BufferAccess::Write || mode == BufferAccess::ReadWrite);
  if (!call || arg_idx >= call->args_.size()) return out;

  const auto& operand = call->args_[arg_idx];
  if (space == MemorySpace::DDR) {
    if (disjoint_gm) {
      if (const auto found = gm_roots_.find(operand.get()); found != gm_roots_.end()) {
        out.gm_root = found->second;
      }
    }
    if (backend::HasA2A3LocalSyncRecipes(selected_) && call->args_.size() == 4) {
      const auto* local = ViewOf(call->args_[IsOp(call, "buffer.load") ? 3 : 0]);
      const auto& offset_query = aligned_offset ? aligned_offset : aligned_offset_;
      out.gm_transfer = ResolveDenseGmTransfer(call, arg_idx, ViewOf(operand), cut, *prover_, offset_query,
                                               runtime_valid_, local && local->static_full_valid);
    }
    return out;
  }

  const auto* view = ViewOf(operand);
  if (!view) return out;
  if (view->peer_borrow && !peer_slot_relative) {
    out.byte_hull = view->peer_reserve;
    return out;
  }
  out.root_id = view->root_id;
  out.byte_hull = view->byte_hull;
  bool full_write_operand = false;
  int64_t read_granularity_bytes = 0;
  int64_t access_prefix_bytes = 0;
  if (operand_contract) {
    full_write_operand = operand_contract->definite_overwrite;
    read_granularity_bytes = operand_contract->read_granularity_bytes;
    access_prefix_bytes = operand_contract->access_prefix_bytes;
  } else if (call && arg_idx < call->args_.size() &&
             (out.write || (out.read && (space == MemorySpace::Vec || IsOp(call, "buffer.copy"))))) {
    const auto variant = selected_ ? backend::SelectBufferNativeVariant(call, core_, *selected_)
                                   : backend::SelectBufferNativeVariant(call, core_, nullptr, target_);
    if (arg_idx < variant.operand_contracts.size()) {
      full_write_operand = variant.operand_contracts[arg_idx].definite_overwrite;
      read_granularity_bytes = variant.operand_contracts[arg_idx].read_granularity_bytes;
      access_prefix_bytes = variant.operand_contracts[arg_idx].access_prefix_bytes;
    }
  }
  out.writes_full_view =
      full_write_operand && HasFullStaticValidShape(view->type) && !IsDynamicValidTouched(operand.get());
  out.slot_fiber = view->slot_fiber;
  out.fiber = view->fiber;

  if (space == MemorySpace::Vec) {
    out.vec_lattice = view->vec_lattice;
    if (out.read && read_granularity_bytes > 0 && out.byte_hull) {
      const uint64_t ub_capacity =
          selected_ ? selected_->GetMemSize(MemorySpace::Vec) : uint64_t{192 * 1024};
      const auto widened = WidenVecReadWindowForGranularity(*view, *out.byte_hull, read_granularity_bytes,
                                                            ub_capacity, &out.vec_lattice);
      if (widened.end > out.byte_hull->end) {
        out.byte_hull = widened;
        if (out.fiber.kind == IterationFiber::Kind::AffineSlice &&
            out.fiber.extent < widened.end - widened.begin) {
          out.fiber = IterationFiber{};
        }
      }
    }
    if (!out.vec_lattice && out.byte_hull) {
      out.vec_lattice = StridedByteFootprint{out.byte_hull->begin, out.byte_hull->end - out.byte_hull->begin,
                                             1, out.byte_hull->end - out.byte_hull->begin, false};
    }
    if (full_write_operand && ExactFullWindow(operand).has_value()) {
      out.definite_overwrite = out.byte_hull;
      if (out.vec_lattice) out.vec_lattice->exact = true;
    } else if (out.vec_lattice && !full_write_operand) {
      // Partial scalar writes (e.g. buffer.write) or indexed reads are not exact full overwrites.
      if (IsOp(call, "buffer.write") || IsOp(call, "buffer.read")) {
        out.vec_lattice->exact = false;
      }
    }
    return out;
  }

  // Matrix space: Mat, Left, Right, Acc.
  if (view->root_id == 0) return out;
  const auto& root = roots_[view->root_id - 1];
  if (access_prefix_bytes && selected_) {
    const auto has_fixed_stage_address = [&](const ExprPtr& argument) {
      const auto* staged = ViewOf(argument);
      if (!staged || staged->kind != SyncViewKind::PlacedLocal || staged->peer_borrow || !staged->byte_hull ||
          IsDynamicValidTouched(argument.get()) || OverlapsDynamicValid(staged->space, *staged->byte_hull))
        return false;
      const auto alignment = selected_->GetMemAlignment(staged->space);
      return alignment && staged->byte_hull->begin % alignment == 0 &&
             access_prefix_bytes <= staged->byte_hull->end - staged->byte_hull->begin;
    };
    if (std::all_of(call->args_.begin(), call->args_.end(), has_fixed_stage_address)) {
      out.byte_hull->end = out.byte_hull->begin + access_prefix_bytes;
    }
    // Staging does not inherit a generic matrix overwrite certificate.
    out.writes_full_view = false;
    return out;
  }
  out.matrix_box = view->matrix_box;

  // Subtile coordinate resolution for buffer.extract (Mat -> Left/Right) and buffer.insert (Acc -> Mat).
  const bool is_mat_extract =
      IsOp(call, "buffer.extract") && arg_idx == 0 && space == MemorySpace::Mat && call->args_.size() >= 4;
  const bool is_mat_insert =
      IsOp(call, "buffer.insert") && arg_idx == 3 && space == MemorySpace::Mat && call->args_.size() >= 4;
  if (view->valid_matrix_coords && (is_mat_extract || is_mat_insert)) {
    const auto sub_type = As<BufferType>(call->args_[is_mat_extract ? 3 : 0]->GetType());
    if (sub_type && sub_type->shape_.size() == 2 && sub_type->shape_[0] > 0 && sub_type->shape_[1] > 0) {
      int64_t sub_rows = sub_type->shape_[0];
      int64_t sub_cols = sub_type->shape_[1];
      const auto [row, col] = FootprintRangeOperands(call);
      auto r_opt = prover_->LookupAtCut(cut, row);
      auto c_opt = prover_->LookupAtCut(cut, col);
      if (view->axis_swapped) {
        std::swap(sub_rows, sub_cols);
        std::swap(r_opt, c_opt);
      }
      int64_t r_begin = 0, r_end = root.rows;
      int64_t c_begin = 0, c_end = root.columns;
      if (r_opt) {
        const int64_t lo = std::max<int64_t>(0, r_opt->lo);
        const int64_t hi = std::min<int64_t>(root.rows - sub_rows, r_opt->hi);
        if (lo <= hi) {
          r_begin = lo;
          r_end = hi + sub_rows;
        }
      }
      if (c_opt) {
        const int64_t lo = std::max<int64_t>(0, c_opt->lo);
        const int64_t hi = std::min<int64_t>(root.columns - sub_cols, c_opt->hi);
        if (lo <= hi) {
          c_begin = lo;
          c_end = hi + sub_cols;
        }
      }
      const bool const_coords = r_opt && c_opt && r_opt->is_const() && c_opt->is_const();
      const int64_t slot_lo = view->slot_selector ? view->slot_selector->lo : 0;
      const int64_t slot_hi = view->slot_selector ? view->slot_selector->hi : 0;
      const bool single_slot = slot_lo == slot_hi;
      const bool in_bounds = r_opt && c_opt && r_opt->lo >= 0 && c_opt->lo >= 0 &&
                             r_opt->hi <= root.rows - sub_rows && c_opt->hi <= root.columns - sub_cols;
      if (in_bounds) {
        out.matrix_subtile = MatrixSubtileFootprint{*r_opt, *c_opt, sub_rows, sub_cols};
      }
      const bool insert_geometry =
          !is_mat_insert ||
          (sub_type->memory_space_ == MemorySpace::Acc && sub_type->dtype_ == DataType::FP32 &&
           (view->type->dtype_ == DataType::FP16 || view->type->dtype_ == DataType::BF16) &&
           HasFullInsertSlot(*this, ViewOf(call->args_[0])) && HasFullInsertSlot(*this, view));
      const bool exact_insert =
          !is_mat_insert || (in_bounds && insert_geometry && r_begin % 16 == 0 && c_begin % 16 == 0);
      const bool box_exact = const_coords && single_slot && exact_insert && view->static_full_valid &&
                             (!out.byte_hull || !OverlapsDynamicValid(space, *out.byte_hull));
      out.matrix_box =
          MatrixBoxFootprint{view->root_id, slot_lo, slot_hi, r_begin, r_end, c_begin, c_end, box_exact};
      if (is_mat_insert) {
        // A range of partial inserts can enclose the whole root. Only one
        // rectangle covering it on every occurrence retires the whole view.
        out.writes_full_view = mode == BufferAccess::Write && insert_geometry && in_bounds &&
                               sub_rows == root.rows && sub_cols == root.columns;
      }

      // A comparable within-slot row or column fiber can coexist with the
      // modular slot fiber. The slot partition origin defines the matrix axes.
      if (out.matrix_subtile && out.fiber.kind == IterationFiber::Kind::Wildcard) {
        if (r_opt && r_opt->affine_frame && r_opt->modulus == 0 && r_opt->affine_coeff != 0 &&
            ((c_opt && !c_opt->affine_frame && c_opt->is_const()) || root.columns == sub_cols) &&
            !r_opt->symbolic_base && c_begin == 0 && c_end == root.columns &&
            __int128(r_opt->affine_base) + sub_rows <= std::numeric_limits<int64_t>::max()) {
          out.fiber.kind = IterationFiber::Kind::AffineSlice;
          out.fiber.frame = r_opt->affine_frame;
          out.fiber.coeff = r_opt->affine_coeff;
          out.fiber.offset = r_opt->affine_base;
          out.fiber.extent = sub_rows;
          out.fiber.slice_axis = 0;
        } else if (c_opt && c_opt->affine_frame && c_opt->modulus == 0 && c_opt->affine_coeff != 0 &&
                   ((r_opt && !r_opt->affine_frame && r_opt->is_const()) || root.rows == sub_rows) &&
                   !c_opt->symbolic_base && r_begin == 0 && r_end == root.rows &&
                   __int128(c_opt->affine_base) + sub_cols <= std::numeric_limits<int64_t>::max()) {
          out.fiber.kind = IterationFiber::Kind::AffineSlice;
          out.fiber.frame = c_opt->affine_frame;
          out.fiber.coeff = c_opt->affine_coeff;
          out.fiber.offset = c_opt->affine_base;
          out.fiber.extent = sub_cols;
          out.fiber.slice_axis = 1;
        }
        if (out.fiber.kind == IterationFiber::Kind::AffineSlice) {
          out.fiber.basis = {IterationFiberBasis::Kind::MatrixSlot, root.space, root.id,
                             single_slot ? view->base_byte_offset : root.address};
        }
      }
    }
  }

  if (out.writes_full_view && out.matrix_box && out.matrix_box->exact &&
      out.matrix_box->slot_lo == out.matrix_box->slot_hi && out.matrix_box->row_begin == 0 &&
      out.matrix_box->row_end == root.rows && out.matrix_box->col_begin == 0 &&
      out.matrix_box->col_end == root.columns &&
      (!out.byte_hull || !OverlapsDynamicValid(space, *out.byte_hull))) {
    out.definite_overwrite = out.byte_hull;
  }

  return out;
}

// Offer one explicit workspace per leaf at consecutive broadcasts immediately
// followed by a common consumer. A consumer of just one result can move the old
// barrier behind the other broadcast, introducing a new order with no savings.
// The planner sees the selected operand when solving every visit, including
// dependencies across a loop backedge.
FunctionPtr SelectRowBroadcastWorkspace(const FunctionPtr& function,
                                        const backend::Backend& selected_target) {
  if (function->func_type_ != FunctionType::AIV || !backend::HasA2A3LocalSyncRecipes(&selected_target)) {
    return nullptr;
  }
  using Window = backend::BufferSyncByteWindow;
  struct Pair {
    EvalStmtPtr second;
    CallPtr first_call;
    CallPtr second_call;
    CallPtr join;
    const backend::BufferAxisRecipe* recipe;
  };
  class Pairs : public IRVisitor {
   public:
    std::vector<Pair> pairs;
    std::unordered_map<const EvalStmt*, size_t> occurrences;
    void VisitExpr(const ExprPtr&) override {}
    void VisitStmt_(const EvalStmtPtr& stmt) override { ++occurrences[stmt.get()]; }
    void VisitStmt_(const SeqStmtsPtr& sequence) override {
      const auto payload = [](const StmtPtr& stmt) {
        const auto eval = As<EvalStmt>(stmt);
        return eval ? As<Call>(eval->expr_) : nullptr;
      };
      CallPtr previous;
      for (size_t i = 0; i + 1 < sequence->stmts_.size(); ++i) {
        const auto& stmt = sequence->stmts_[i];
        const auto call = payload(stmt);
        const auto* axis = call ? backend::FindBufferAxisRecipe(call->op_->name_) : nullptr;
        if (!axis || !axis->explicit_workspace_op || call->args_.size() != 3) {
          previous.reset();
          continue;
        }
        // An attributed call needs its own execution contract. Substituting
        // an attribute-free native call would bypass that qualification.
        if (previous && call->attrs_.empty()) {
          const auto join = payload(sequence->stmts_[i + 1]);
          const auto* elementwise = join ? backend::FindBufferElementwiseRecipe(join->op_->name_) : nullptr;
          if (elementwise && elementwise->inputs.size() == 2 &&
              elementwise->inputs[0].kind == backend::BufferElementwiseOperandKind::Buffer &&
              elementwise->inputs[1].kind == backend::BufferElementwiseOperandKind::Buffer) {
            pairs.push_back({As<EvalStmt>(stmt), previous, call, join, axis});
          }
        }
        previous = call;
      }
      IRVisitor::VisitStmt_(sequence);
    }
  } candidates;
  candidates.VisitFunction(function);
  if (candidates.pairs.empty()) return nullptr;

  const SyncFootprintResolver footprints(function, nullptr, false, selected_target);
  // Include the complete reservation of every allocation (including all
  // slots), and every native reservation, throughout this whole function.
  // Only known placed Vec data and modeled calls can use this allocation.
  class Reservations : public IRVisitor {
   public:
    Reservations(const SyncFootprintResolver& footprints, const backend::Backend& target)
        : footprints_(footprints), target_(target) {}
    std::vector<Window> spans;
    void VisitExpr(const ExprPtr& expr) override {
      if (expr && seen_.insert(expr.get()).second) {
        IRVisitor::VisitExpr(expr);
      }
    }
    void VisitExpr_(const CallPtr& call) override {
      if (IsOp(call, "tensor.view") || IsOp(call, "tensor.reshape")) {
        IRVisitor::VisitExpr_(call);
        return;
      }
      if (const auto metadata = backend::QualifyBufferSyncNonPayload(call, target_)) {
        IRVisitor::VisitExpr_(call);
        return;
      }
      const auto payload = backend::QualifyBufferSyncOperation(call, FunctionType::AIV, target_, true);
      for (const auto& effect : payload.Implementation().ImplicitEffects()) {
        if (effect.space == MemorySpace::Vec) spans.push_back(effect.reserved_workspace);
      }
      IRVisitor::VisitExpr_(call);
    }
    void VisitVarLike_(const VarPtr& var) override {
      const auto multi = As<MultiBufferType>(var->GetType());
      const auto type = multi ? multi->element_type_ : As<BufferType>(var->GetType());
      if (type && type->memory_space_ == MemorySpace::Vec) {
        const auto window = footprints_.ByteHull(var);
        CHECK(window && window->begin >= 0 && window->end > window->begin)
            << "New native workspace requires placed Vec storage";
      }
    }

   private:
    const SyncFootprintResolver& footprints_;
    const backend::Backend& target_;
    std::unordered_set<const Expr*> seen_;
  } reservations(footprints, selected_target);
  reservations.VisitFunction(function);
  for (const auto& root : footprints.Roots()) {
    if (root.space == MemorySpace::Vec) {
      CHECK(root.placed && !root.peer_borrow && root.address >= 0 && root.bytes > 0 &&
            root.address <= std::numeric_limits<int64_t>::max() - root.bytes)
          << "New native workspace requires an ordinary placed Vec allocation";
      reservations.spans.push_back({root.address, root.address + root.bytes});
    }
  }
  const auto capacity = selected_target.GetMemSize(MemorySpace::Vec);
  for (const auto& reservation : reservations.spans) {
    CHECK(reservation.begin >= 0 && reservation.end > reservation.begin)
        << "Invalid native workspace reservation";
  }
  std::sort(reservations.spans.begin(), reservations.spans.end(),
            [](const Window& a, const Window& b) { return a.begin < b.begin; });
  const auto placement = selected_target.CreateMemoryAllocatorPolicy();
  if (!placement) return nullptr;

  // Keep the first gap that can satisfy each new maximum size. A size
  // lookup then gives the earliest aligned placement, even under pressure.
  struct Gap {
    uint64_t bytes;
    uint64_t address;
  };
  std::vector<Gap> first_gaps;
  uint64_t next = 0;
  const auto record_gap = [&](uint64_t end) {
    if (next < end && (first_gaps.empty() || first_gaps.back().bytes < end - next)) {
      first_gaps.push_back({end - next, next});
    }
  };
  for (const auto& occupied : reservations.spans) {
    record_gap(std::min<uint64_t>(occupied.begin, capacity));
    const auto end = std::min<uint64_t>(occupied.end, capacity);
    next = placement->AlignAddress(std::max(next, end), MemorySpace::Vec);
  }
  record_gap(capacity);
  if (first_gaps.empty()) return nullptr;

  auto overlap = [](const Window& a, const Window& b) { return a.begin < b.end && b.begin < a.end; };
  for (const auto& pair : candidates.pairs) {
    if (candidates.occurrences.at(pair.second.get()) != 1) continue;
    const auto& first = pair.first_call;
    const auto& second = pair.second_call;
    const auto scratch_bytes = [](const CallPtr& call) {
      return backend::A2A3RowBroadcastWorkspaceBytes(As<BufferType>(call->args_[1]->GetType()),
                                                     As<BufferType>(call->args_.back()->GetType()),
                                                     /*explicit_workspace=*/true);
    };
    const auto bytes = scratch_bytes(second);
    if (!bytes || !scratch_bytes(first)) continue;
    std::array<std::optional<Window>, 3> lhs, rhs;
    for (size_t i = 0; i < lhs.size(); ++i) {
      lhs[i] = footprints.ExactFullWindow(first->args_[i]);
      rhs[i] = footprints.ExactFullWindow(second->args_[i]);
    }
    if (!lhs[2] || !rhs[2]) continue;
    bool independent = true;
    for (size_t i = 0; i < lhs.size(); ++i) {
      independent &= lhs[i] && rhs[i] && !overlap(*lhs[i], *rhs[2]) && !overlap(*rhs[i], *lhs[2]);
    }
    if (!independent) continue;

    // Only a whole-buffer native reader of both independently produced
    // windows supplies the already-required completion immediately after them.
    const auto join0 = footprints.ExactFullWindow(pair.join->args_[0]);
    const auto join1 = footprints.ExactFullWindow(pair.join->args_[1]);
    const auto matches = [](const Window& a, const Window& b) {
      return a.begin == b.begin && a.end == b.end;
    };
    if (!join0 || !join1 ||
        !((matches(*join0, *lhs[2]) && matches(*join1, *rhs[2])) ||
          (matches(*join1, *lhs[2]) && matches(*join0, *rhs[2])))) {
      continue;
    }

    const auto gap = std::lower_bound(first_gaps.begin(), first_gaps.end(), static_cast<uint64_t>(bytes),
                                      [](const Gap& free, uint64_t needed) { return free.bytes < needed; });
    if (gap == first_gaps.end()) continue;
    const auto address = gap->address;
    const auto& span = second->span_;
    auto scratch_type =
        std::make_shared<BufferType>(std::vector<int64_t>{1, bytes / 4}, DataType::FP32, MemorySpace::Vec);
    SyncTokenNames names(function);
    auto scratch = std::make_shared<Var>(names.Next("row_broadcast_workspace_"), scratch_type, span);
    auto& registry = OpRegistry::GetInstance();
    auto alloc = registry.CreateInternal(
        "buffer.alloc",
        {std::make_shared<MakeTuple>(std::vector<ExprPtr>{}, span), MakeIndexConst(address, span)}, {},
        scratch_type, span);
    auto explicit_call = registry.CreateInternal(
        pair.recipe->explicit_workspace_op, {second->args_[0], second->args_[1], scratch, second->args_[2]},
        second->kwargs_, span);
    const auto qualified =
        backend::QualifyBufferSyncOperation(explicit_call, FunctionType::AIV, selected_target, true);
    backend::RequireBufferSyncWorkspaceSeparation(
        qualified, [&](const ExprPtr& expr) -> std::optional<Window> {
          if (expr == scratch)
            return Window{static_cast<int64_t>(address), static_cast<int64_t>(address) + bytes};
          return footprints.ByteHull(expr);
        });
    class ReplaceBroadcast : public SyncStatementMutator {
     public:
      ReplaceBroadcast(const EvalStmt* cut, CallPtr replacement)
          : cut_(cut), replacement_(std::move(replacement)) {}
      bool replaced = false;
      StmtPtr VisitStmt_(const SeqStmtsPtr& sequence) override {
        std::shared_ptr<SeqStmts> changed;
        for (size_t i = 0; i < sequence->stmts_.size(); ++i) {
          const auto child = VisitStmt(sequence->stmts_[i]);
          if (child != sequence->stmts_[i]) {
            if (!changed) changed = MutableCopy(sequence);
            changed->stmts_[i] = child;
          }
        }
        return changed ? changed : sequence;
      }
      StmtPtr VisitStmt_(const EvalStmtPtr& stmt) override {
        if (stmt.get() != cut_) return stmt;
        replaced = true;
        auto result = MutableCopy(stmt);
        result->expr_ = replacement_;
        return result;
      }

     private:
      const EvalStmt* cut_;
      CallPtr replacement_;
    } rewrite(pair.second.get(), explicit_call);
    const auto body = rewrite.VisitStmt(function->body_);
    if (!rewrite.replaced) return nullptr;
    auto result = MutableCopy(function);
    result->body_ =
        SeqStmts::Flatten({std::make_shared<AssignStmt>(scratch, alloc, span), body}, function->span_);
    return result;
  }
  return nullptr;
}

}  // namespace pypto::ir::sync
