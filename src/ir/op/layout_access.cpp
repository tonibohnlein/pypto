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

#include "pypto/ir/layout_access.h"

#include <algorithm>
#include <any>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <tuple>

#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/type_inference.h"

namespace pypto::ir {

constexpr Projection kIdentity{Index::Row, Index::Column};
constexpr Projection kColumnExpansion{Index::Zero, Index::Column};

bool IsElementTile(const TileTypePtr& type) {
  // Packed carriers and MX scale tiles need their own access semantics.
  return type && type->shape_.size() == 2 &&
         (!type->tile_view_ || type->tile_view_->valid_shape.empty() ||
          type->tile_view_->valid_shape.size() == 2) &&
         !type->dtype_.IsPackedFp4() && !tile_view_semantics::IsMxScaleView(*type);
}

static bool ProvedEqual(const ExprPtr& lhs, const ExprPtr& rhs) {
  return ProveValidExtentEqual(lhs, rhs) == ProofResult::kTrue;
}

std::optional<std::array<size_t, 2>> ResolveAxisSwap(const ExprPtr& first, const ExprPtr& second,
                                                     size_t rank) {
  std::array<size_t, 2> axes{};
  const std::array args{first, second};
  const auto dimensions = static_cast<int64_t>(rank);
  for (size_t i = 0; i < args.size(); ++i) {
    const auto axis = As<ConstInt>(args[i]);
    if (!axis || axis->value_ < -dimensions || axis->value_ >= dimensions) {
      return std::nullopt;
    }
    axes[i] = axis->value_ < 0 ? dimensions + axis->value_ : axis->value_;
  }
  return axes[0] != axes[1] ? std::optional{axes} : std::nullopt;
}

static bool SwappedDomain(const TileTypePtr& source, const TileTypePtr& result) {
  if (!IsElementTile(source) || !IsElementTile(result) || source->dtype_ != result->dtype_) return false;
  const auto valid = GetValidShape(source);
  return ValidExtentsEqual(result->shape_, {source->shape_[1], source->shape_[0]}) &&
         ValidExtentsEqual(GetValidShape(result), {valid[1], valid[0]});
}

std::optional<size_t> AccessTemporary(const SiteAccess& access) {
  const auto* swap = std::get_if<AxisSwapSiteAccess>(&access);
  if (swap) return swap->temporary;
  if (const auto* reduction = std::get_if<ReductionSiteAccess>(&access)) return reduction->scratch;
  return std::nullopt;
}

bool SameLogicalAccess(const SiteAccess& original, const SiteAccess& rebound) {
  if (original.index() != rebound.index()) return false;
  if (const auto* pointwise = std::get_if<PointwiseSiteAccess>(&original)) {
    const auto& replacement = std::get<PointwiseSiteAccess>(rebound);
    return pointwise->scalar_op == replacement.scalar_op && pointwise->inputs == replacement.inputs &&
           pointwise->workspace == replacement.workspace;
  }
  if (const auto* swap = std::get_if<AxisSwapSiteAccess>(&original)) {
    const auto& replacement = std::get<AxisSwapSiteAccess>(rebound);
    return swap->axes == replacement.axes && swap->temporary == replacement.temporary &&
           swap->view_allowed == replacement.view_allowed;
  }
  if (const auto* store = std::get_if<StoreSiteAccess>(&original)) {
    const auto& replacement = std::get<StoreSiteAccess>(rebound);
    return std::tie(store->layout, store->destination, store->offsets, store->extents, store->strides) ==
           std::tie(replacement.layout, replacement.destination, replacement.offsets, replacement.extents,
                    replacement.strides);
  }
  if (const auto* load = std::get_if<LoadSiteAccess>(&original)) {
    const auto& other = std::get<LoadSiteAccess>(rebound);
    return load->source == other.source && load->layout == other.layout && load->cache == other.cache &&
           load->clamp == other.clamp && ValidExtentsEqual(load->source_shape, other.source_shape) &&
           ValidExtentsEqual(load->offsets, other.offsets) && ValidExtentsEqual(load->shape, other.shape) &&
           ValidExtentsEqual(load->valid, other.valid) && ValidExtentsEqual(load->strides, other.strides);
  }
  if (const auto* reduction = std::get_if<ReductionSiteAccess>(&original)) {
    const auto& other = std::get<ReductionSiteAccess>(rebound);
    return std::tie(reduction->input, reduction->axis, reduction->scratch) ==
           std::tie(other.input, other.axis, other.scratch);
  }
  if (const auto* contraction = std::get_if<ContractionSiteAccess>(&original)) {
    const auto& other = std::get<ContractionSiteAccess>(rebound);
    return contraction->left == other.left && contraction->right == other.right &&
           contraction->axes == other.axes && ProvedEqual(contraction->extent, other.extent);
  }
  // Resolved transfers have one source at slot zero with identity indexing.
  return std::holds_alternative<TransferSiteAccess>(original);
}

bool ProvesTypedView(const SiteAccess& access, const TileTypePtr& source, const TileTypePtr& result) {
  const auto* swap = std::get_if<AxisSwapSiteAccess>(&access);
  if (!swap || !swap->view_allowed) return false;
  if (!SwappedDomain(source, result) || !source->memory_space_ ||
      source->memory_space_ != result->memory_space_ || source->memref_ || result->memref_) {
    return false;
  }
  const auto from = tile_view_semantics::GetEffectiveTileView(*source);
  const auto to = tile_view_semantics::GetEffectiveTileView(*result);
  const auto canonical = [](const TileView& view) {
    return view.slayout == TileLayout::none_box && view.pad == PadValue::null &&
           view.compact == CompactMode::null && view.stride.empty() &&
           (!view.start_offset || IsConstValue(view.start_offset, 0));
  };
  if (!canonical(from) || !canonical(to) || from.fractal != to.fractal ||
      !ValidExtentsEqual(from.valid_shape, source->shape_) ||
      !ValidExtentsEqual(to.valid_shape, result->shape_)) {
    return false;
  }
  // Dense ND(i,j) is i*C+j. DN(j,i) has pitch C after the dimension swap.
  return (from.blayout == TileLayout::row_major && to.blayout == TileLayout::col_major) ||
         (from.blayout == TileLayout::col_major && to.blayout == TileLayout::row_major);
}

std::optional<ColumnBroadcastDomain> GetColumnBroadcastDomain(const TileTypePtr& lhs,
                                                              const TileTypePtr& rhs) {
  if (!IsElementTile(lhs) || !IsElementTile(rhs) || !ProvedEqual(lhs->shape_[1], rhs->shape_[1])) {
    return std::nullopt;
  }
  const auto one = MakeIndexConst(1, lhs->shape_[0]->span_);
  const bool lhs_row = ProvedEqual(lhs->shape_[0], one);
  const bool rhs_row = ProvedEqual(rhs->shape_[0], one);
  if (lhs_row == rhs_row) return std::nullopt;
  const auto& row = lhs_row ? lhs : rhs;
  const auto& matrix = lhs_row ? rhs : lhs;
  const auto row_valid = GetValidShape(row);
  const auto row_height = ProveValidExtentEqual(row_valid[0], one);
  const auto row_width = ProveValidExtentLessEqual(GetValidShape(matrix)[1], row_valid[1]);
  auto coverage = ProofResult::kUnknown;
  if (row_height == ProofResult::kFalse || row_width == ProofResult::kFalse) {
    coverage = ProofResult::kFalse;
  } else if (row_height == ProofResult::kTrue && row_width == ProofResult::kTrue) {
    coverage = ProofResult::kTrue;
  }
  return ColumnBroadcastDomain{lhs_row ? size_t{0} : size_t{1}, coverage};
}

static std::optional<StoreSiteAccess> ResolveStoreAccess(const OpRegistryEntry& entry, const Call& call) {
  if (call.args_.size() != 3 || !call.attrs_.empty() || entry.GetIRStage() != OpIRStage::Functional ||
      !entry.GetMemorySpec() || entry.GetMemorySpec()->output_reuses_input_arg != 2 ||
      std::any_of(call.args_.begin(), call.args_.end(), [](const auto& arg) { return !arg; })) {
    return std::nullopt;
  }
  for (const auto& [key, value] : call.kwargs_) {
    const auto* setting = std::any_cast<int>(&value);
    if (!setting ||
        (key != "cache" && (key != "atomic" || *setting != static_cast<int>(AtomicType::kNone)))) {
      return std::nullopt;
    }
  }
  if (entry.GetArgEffect(0, call.kwargs_) != ArgEffect::Read ||
      entry.GetArgEffect(2, call.kwargs_) != ArgEffect::Write) {
    return std::nullopt;
  }
  const auto tile = As<TileType>(call.args_[0]->GetType());
  const auto output = AsVarLike(call.args_[2]);
  // Match TensorType exactly. Distributed windows need separate proof of pitch and handle provenance.
  const auto tensor = output ? As<TensorType>(output->GetType()) : nullptr;
  const auto result = As<TensorType>(call.GetType());
  const auto offsets = As<MakeTuple>(call.args_[1]);
  if (!IsElementTile(tile) || !tensor || !result || !offsets || offsets->elements_.size() != 2 ||
      tensor->shape_.size() != 2 || tile->dtype_ != tensor->dtype_ || !structural_equal(tensor, result) ||
      !ValidExtentsEqual(GetValidShape(tile), tile->shape_)) {
    return std::nullopt;
  }
  const auto view = tensor->tensor_view_.value_or(TensorView{});
  if ((view.layout != TensorLayout::DN && view.layout != TensorLayout::ND) ||
      (!view.stride.empty() && view.stride.size() != 2) || view.pad != PadValue::null || view.c0) {
    return std::nullopt;
  }
  StoreSiteAccess window{view.layout, {}, {}, {}, {}};
  const auto valid = GetEffectiveTensorValidShape(*tensor);
  if (valid.size() != 2) return std::nullopt;
  for (size_t axis = 0; axis < 2; ++axis) {
    const auto offset = As<ConstInt>(offsets->elements_[axis]);
    const auto extent = As<ConstInt>(tile->shape_[axis]);
    const auto bound = As<ConstInt>(tensor->shape_[axis]);
    const auto live = As<ConstInt>(valid[axis]);
    if (!offset || !extent || !bound || !live || offset->value_ < 0 || extent->value_ <= 0 ||
        live->value_ > bound->value_ || offset->value_ > live->value_ ||
        extent->value_ > live->value_ - offset->value_) {
      return std::nullopt;
    }
    window.destination[axis] = bound->value_;
    window.offsets[axis] = offset->value_;
    window.extents[axis] = extent->value_;
    if (!view.stride.empty()) {
      const auto stride = As<ConstInt>(view.stride[axis]);
      if (!stride || stride->value_ <= 0) return std::nullopt;
      window.strides[axis] = stride->value_;
    }
  }
  if (view.stride.empty()) {
    window.strides = view.layout == TensorLayout::DN ? std::array<int64_t, 2>{1, window.destination[0]}
                                                     : std::array<int64_t, 2>{window.destination[1], 1};
  }
  return window;
}

static bool SameLoadDescriptor(const TileType& expected, const TileType& actual) {
  return !actual.memref_ && expected.dtype_ == actual.dtype_ &&
         expected.memory_space_ == actual.memory_space_ &&
         ValidExtentsEqual(expected.shape_, actual.shape_) &&
         tile_view_semantics::GetEffectiveTileView(expected) ==
             tile_view_semantics::GetEffectiveTileView(actual);
}

static std::optional<LoadSiteAccess> ResolveLoadAccess(const Call& call, const OpRegistryEntry& entry,
                                                       const TileTypePtr& result) {
  if (!result || call.args_.size() != 4 ||
      entry.GetExecutionMemoryAccessEvidence() != ExecutionMemoryAccessEvidence::Functional ||
      entry.GetIRStage() != OpIRStage::Functional) {
    return {};
  }
  if (!call.attrs_.empty() ||
      std::any_of(call.args_.begin(), call.args_.end(), [](const auto& arg) { return !arg; })) {
    return {};
  }
  std::optional<int> cache;
  bool clamp = false;
  for (const auto& [key, value] : call.kwargs_) {
    if (key == "cache" && value.type() == typeid(int)) {
      cache = std::any_cast<int>(value);
    } else if (key == "clamp" && value.type() == typeid(bool)) {
      clamp = std::any_cast<bool>(value);
    } else if (key != "target_memory" || value.type() != typeid(MemorySpace)) {
      return {};
    }
  }
  const auto source_var = AsVarLike(call.args_[0]);
  const auto source = source_var ? As<TensorType>(source_var->GetType()) : nullptr;
  const auto offsets = As<MakeTuple>(call.args_[1]);
  const auto declared = As<TileType>(call.GetType());
  if (!source || !offsets || !declared || source->shape_.size() != 2 || offsets->elements_.size() != 2 ||
      source->dtype_.IsPackedFp4()) {
    return {};
  }
  const auto source_view = source->tensor_view_.value_or(TensorView{});
  const auto layout = source_view.layout;
  if (!source_view.stride.empty() && source_view.stride.size() != 2) return {};
  if (layout != TensorLayout::ND && layout != TensorLayout::DN) return {};

  // The operator owns the result extent, including the clamp. A hand-built
  // call or assignment may claim a different view or a larger valid region.
  TileTypePtr inferred;
  try {
    inferred = As<TileType>(entry.GetDeduceType()(call.args_, call.kwargs_));
  } catch (const ValueError&) {
    return {};
  } catch (const TypeError&) {
    return {};
  }
  if (!inferred || !SameLoadDescriptor(*inferred, *declared) || !SameLoadDescriptor(*inferred, *result)) {
    return {};
  }

  auto valid = GetValidShape(inferred);
  const auto& source_valid = GetEffectiveTensorValidShape(*source);
  if (valid.size() != 2 || source_valid.size() != 2) return {};
  const auto zero = std::make_shared<ConstInt>(0, DataType::INDEX, call.span_);
  bool independently_bounded = true;
  for (size_t axis = 0; axis < valid.size(); ++axis) {
    const auto& offset = offsets->elements_[axis];
    const auto zero_offset = ProveValidExtentEqual(offset, zero) == ProofResult::kTrue;
    // Dynamic window conditions can be preconditions on an authored
    // load. They are insufficient for moving the load or reading new bytes.
    const auto valid_nonnegative = ProveValidExtentLessEqual(zero, valid[axis]);
    const auto within_tile = ProveValidExtentLessEqual(valid[axis], inferred->shape_[axis]);
    const auto nonnegative = ProveValidExtentLessEqual(zero, offset);
    if (nonnegative == ProofResult::kFalse || valid_nonnegative == ProofResult::kFalse ||
        within_tile == ProofResult::kFalse) {
      return {};
    }
    independently_bounded &= nonnegative == ProofResult::kTrue && valid_nonnegative == ProofResult::kTrue &&
                             within_tile == ProofResult::kTrue;
    for (const auto* bound : {&source->shape_[axis], &source_valid[axis]}) {
      const auto in_bounds = ProveValidExtentLessEqual(offset, *bound);
      const auto covered =
          ProveValidExtentLessEqual(valid[axis], zero_offset ? *bound : MakeSub(*bound, offset));
      if (in_bounds == ProofResult::kFalse || covered == ProofResult::kFalse) return {};
      independently_bounded &= in_bounds == ProofResult::kTrue && covered == ProofResult::kTrue;
    }
  }
  auto strides = source_view.stride;
  if (strides.empty()) {
    strides = tensor_view_semantics::BuildLogicalStridesFromLayout(source->shape_, layout);
  }
  return LoadSiteAccess{0,
                        source_var,
                        layout,
                        source->shape_,
                        offsets->elements_,
                        result->shape_,
                        std::move(valid),
                        std::move(strides),
                        result->memory_space_,
                        tile_view_semantics::GetEffectiveTileView(*result),
                        cache,
                        clamp,
                        independently_bounded};
}

static bool HasMatchingElementDomain(const TileTypePtr& declared, const TileTypePtr& result) {
  return IsElementTile(declared) && IsElementTile(result) && declared->dtype_ == result->dtype_ &&
         (!declared->memory_space_ || declared->memory_space_ == result->memory_space_) &&
         ValidExtentsEqual(declared->shape_, result->shape_) &&
         ValidExtentsEqual(GetValidShape(declared), GetValidShape(result));
}

static std::optional<ReductionSiteAccess> ResolveReductionAccess(const ReductionAccess& access,
                                                                 const OpRegistryEntry& entry,
                                                                 const Call& call,
                                                                 const TileTypePtr& result) {
  // Legacy reductions declare their temporary through the scratch role.
  // AccessTemporary marks the write for layout analysis without changing the
  // allocator's separate lifetime policy for explicit workspace operands.
  if (call.args_.size() != 2 || access.input >= 2 || access.scratch >= 2 || access.input == access.scratch ||
      access.axis >= 2 || !call.args_[access.input] || !call.args_[access.scratch] || !call.kwargs_.empty() ||
      !call.attrs_.empty() || entry.GetOutputReusesInputArg() || entry.IsInplaceSafe() ||
      entry.GetLaneInvariantArgKind(access.scratch) != LaneInvariantArg::Scratch ||
      entry.GetArgEffect(access.input, call.kwargs_) != ArgEffect::Read ||
      (entry.HasDeclaredArgEffect(access.scratch) &&
       entry.GetArgEffect(access.scratch, call.kwargs_) != ArgEffect::Write) ||
      !HasMatchingElementDomain(As<TileType>(call.GetType()), result)) {
    return {};
  }
  const auto input = As<TileType>(call.args_[access.input]->GetType());
  const auto scratch = As<TileType>(call.args_[access.scratch]->GetType());
  if (!IsElementTile(input) || !IsElementTile(scratch) || input->dtype_ != result->dtype_ ||
      scratch->dtype_ != input->dtype_) {
    return {};
  }
  auto shape = input->shape_;
  auto valid = GetValidShape(input);
  const auto one = MakeIndexConst(1, call.span_);
  if (ProveValidExtentLessEqual(one, valid[access.axis]) != ProofResult::kTrue) return {};
  shape[access.axis] = one;
  valid[access.axis] = one;
  if (!ValidExtentsEqual(result->shape_, shape) || !ValidExtentsEqual(GetValidShape(result), valid))
    return {};
  for (size_t axis = 0; axis < 2; ++axis) {
    if (ProveValidExtentLessEqual(input->shape_[axis], scratch->shape_[axis]) != ProofResult::kTrue)
      return {};
  }
  return ReductionSiteAccess{access.input, access.axis, access.scratch};
}

static std::optional<ContractionSiteAccess> ResolveContractionAccess(const ContractionAccess& access,
                                                                     const OpRegistryEntry& entry,
                                                                     const Call& call,
                                                                     const TileTypePtr& result) {
  // Phase-qualified, scaled and accumulating contractions need a separate
  // result-definition contract. Keep this to the ordinary independent write.
  if (call.args_.size() != 2 || access.left >= 2 || access.right >= 2 || access.left == access.right ||
      access.axes[0] >= 2 || access.axes[1] >= 2 || !call.args_[access.left] || !call.args_[access.right] ||
      !call.kwargs_.empty() || !call.attrs_.empty() || entry.GetOutputReusesInputArg() ||
      entry.GetArgEffect(access.left, call.kwargs_) != ArgEffect::Read ||
      entry.GetArgEffect(access.right, call.kwargs_) != ArgEffect::Read ||
      !HasMatchingElementDomain(As<TileType>(call.GetType()), result)) {
    return {};
  }
  const auto left = As<TileType>(call.args_[access.left]->GetType());
  const auto right = As<TileType>(call.args_[access.right]->GetType());
  if (!IsElementTile(left) || !IsElementTile(right) || left->memory_space_ != MemorySpace::Left ||
      right->memory_space_ != MemorySpace::Right || result->memory_space_ != MemorySpace::Acc) {
    return {};
  }
  const auto lv = GetValidShape(left);
  const auto rv = GetValidShape(right);
  const auto [lk, rk] = access.axes;
  const auto one = MakeIndexConst(1, call.span_);
  if (!ProvedEqual(left->shape_[lk], right->shape_[rk]) || !ProvedEqual(lv[lk], rv[rk]) ||
      ProveValidExtentLessEqual(one, lv[lk]) != ProofResult::kTrue ||
      !ValidExtentsEqual(result->shape_, {left->shape_[1 - lk], right->shape_[1 - rk]}) ||
      !ValidExtentsEqual(GetValidShape(result), {lv[1 - lk], rv[1 - rk]})) {
    return {};
  }
  try {
    const auto expected = As<TileType>(entry.GetDeduceType()(call.args_, call.kwargs_));
    if (!HasMatchingElementDomain(expected, result)) return {};
  } catch (const ValueError&) {
    return {};
  } catch (const TypeError&) {
    return {};
  }
  return ContractionSiteAccess{access.left, access.right, access.axes, lv[lk]};
}

std::optional<SiteAccess> ResolveSiteAccess(const OpRegistryEntry& entry, const Call& call,
                                            const TileTypePtr& result, AccessFailure& failure) {
  const auto& semantics = entry.GetLogicalAccess();
  if (!semantics) {
    failure = AccessFailure::Undeclared;
    return std::nullopt;
  }
  if (std::holds_alternative<StoreAccess>(*semantics)) {
    const auto window = ResolveStoreAccess(entry, call);
    failure = window ? AccessFailure::None : AccessFailure::IncompatibleCall;
    return window ? std::optional<SiteAccess>{*window} : std::nullopt;
  }
  if (std::holds_alternative<LoadAccess>(*semantics)) {
    const auto load = ResolveLoadAccess(call, entry, result);
    failure = load ? AccessFailure::None : AccessFailure::IncompatibleCall;
    return load ? std::optional<SiteAccess>{*load} : std::nullopt;
  }
  if (const auto* reduction = std::get_if<ReductionAccess>(&*semantics)) {
    const auto access = ResolveReductionAccess(*reduction, entry, call, result);
    failure = access ? AccessFailure::None : AccessFailure::IncompatibleCall;
    return access ? std::optional<SiteAccess>{*access} : std::nullopt;
  }
  if (const auto* contraction = std::get_if<ContractionAccess>(&*semantics)) {
    const auto access = ResolveContractionAccess(*contraction, entry, call, result);
    failure = access ? AccessFailure::None : AccessFailure::IncompatibleCall;
    return access ? std::optional<SiteAccess>{*access} : std::nullopt;
  }
  if (!IsElementTile(result)) {
    failure = AccessFailure::NonElementResult;
    return std::nullopt;
  }
  const auto* pointwise = std::get_if<PointwiseAccess>(&*semantics);
  const bool two_operand_row =
      pointwise && pointwise->indexing == PointwiseIndexing::RowExpand && call.args_.size() == 2;
  if (entry.GetExecutionMemoryAccessEvidence() != ExecutionMemoryAccessEvidence::Functional &&
      !two_operand_row && !std::holds_alternative<AxisSwapAccess>(*semantics)) {
    failure = AccessFailure::Effects;
    return std::nullopt;
  }
  failure = AccessFailure::IncompatibleCall;
  if (pointwise) {
    if (auto access = ResolvePointwiseAccess(*pointwise, call, result)) {
      failure = AccessFailure::None;
      return SiteAccess{*access};
    }
    return std::nullopt;
  }
  if (std::holds_alternative<AxisSwapAccess>(*semantics)) {
    if ((call.args_.size() != 3 && call.args_.size() != 4) || !call.kwargs_.empty()) {
      return std::nullopt;
    }
    const auto axes = ResolveAxisSwap(call.args_[1], call.args_[2], 2);
    if (!axes) return std::nullopt;
    const auto source = call.args_[0] ? As<TileType>(call.args_[0]->GetType()) : nullptr;
    const auto declared = As<TileType>(call.GetType());
    if (!SwappedDomain(source, result) || !SwappedDomain(source, declared) ||
        (declared->memory_space_ && declared->memory_space_ != result->memory_space_) ||
        (call.args_.size() == 4 &&
         (!call.args_[3] || !IsElementTile(As<TileType>(call.args_[3]->GetType()))))) {
      return std::nullopt;
    }
    const auto temporary = call.args_.size() == 4 ? std::optional<size_t>{3} : std::nullopt;
    const bool generated = call.attrs_.size() == 1 && op_predicates::HasCompilerTransposeTemporary(call);
    if (!call.attrs_.empty() && !generated) return std::nullopt;
    failure = AccessFailure::None;
    return AxisSwapSiteAccess{temporary, !temporary || generated, *axes};
  }
  const auto* transfer = std::get_if<TransferAccess>(&*semantics);
  if (!transfer || call.args_.size() != 1 || !call.args_[0] || !transfer->preserves_elements ||
      !transfer->preserves_elements(call)) {
    return std::nullopt;
  }
  const auto source = As<TileType>(call.args_[0]->GetType());
  const auto declared = As<TileType>(call.GetType());
  if (!IsElementTile(source) || !IsElementTile(declared) || source->dtype_ != result->dtype_ ||
      declared->dtype_ != result->dtype_ || declared->memory_space_ != result->memory_space_ ||
      !ValidExtentsEqual(source->shape_, result->shape_) ||
      !ValidExtentsEqual(declared->shape_, result->shape_) ||
      !ValidExtentsEqual(GetValidShape(source), GetValidShape(result)) ||
      !ValidExtentsEqual(GetValidShape(declared), GetValidShape(result))) {
    return std::nullopt;
  }
  failure = AccessFailure::None;
  return SiteAccess{TransferSiteAccess{}};
}

std::optional<PointwiseSiteAccess> ResolvePointwiseAccess(const PointwiseAccess& access, const Call& call,
                                                          const TileTypePtr& result) {
  const auto* entry = LookupOpEntry(call.op_);
  const auto declared = As<TileType>(call.GetType());
  const bool cast = entry && IsOp(call.op_, "tile.cast");
  // Only the unchanged ordinary cast has a one-to-one element access.
  // Explicit scratch, packed layouts and compact destinations have their own
  // lowering and do not inherit this identity proof.
  const bool ordinary_cast =
      cast && call.args_.size() == 1 &&
      std::all_of(call.kwargs_.begin(), call.kwargs_.end(), [](const auto& kwarg) {
        return kwarg.first == "target_type" || kwarg.first == "mode" || kwarg.first == "saturation_mode";
      });
  // The two-input coefficient form is independent of the optional
  // row_expand_add workspace and the packed carrier's block projection.
  const bool row_expand = access.indexing == PointwiseIndexing::RowExpand;
  if (!entry || !IsElementTile(result) || !IsElementTile(declared) ||
      (cast ? !ordinary_cast
            : call.args_.size() != (row_expand ? 2 : entry->GetArgumentCount()) || !call.kwargs_.empty()) ||
      !call.attrs_.empty() || declared->dtype_ != result->dtype_ ||
      (cast && call.GetKwarg<DataType>("target_type", declared->dtype_) != declared->dtype_) ||
      (declared->memory_space_ && declared->memory_space_ != result->memory_space_) ||
      !ValidExtentsEqual(declared->shape_, result->shape_) ||
      !ValidExtentsEqual(GetValidShape(declared), GetValidShape(result))) {
    return std::nullopt;
  }

  PointwiseSiteAccess resolved{access.scalar_op, {}};
  resolved.inputs.resize(call.args_.size());
  std::vector<size_t> data;
  for (size_t slot = 0; slot < call.args_.size(); ++slot) {
    const auto& arg = call.args_[slot];
    if (!arg) return std::nullopt;
    const auto& type = arg->GetType();
    const bool scalar =
        std::find(access.scalar_args.begin(), access.scalar_args.end(), slot) != access.scalar_args.end();
    const bool workspace = entry->IsWorkspaceArg(slot);
    if (workspace && !scalar && As<TileType>(type)) {
      resolved.workspace.push_back(slot);
      continue;
    }
    if (workspace || ArgEffectWrites(entry->GetArgEffect(slot, call.kwargs_))) return std::nullopt;
    if (scalar) {
      if (!As<ScalarType>(type)) return std::nullopt;
    } else {
      if (!IsElementTile(As<TileType>(type))) return std::nullopt;
      resolved.inputs[slot] = kIdentity;
      data.push_back(slot);
    }
  }
  if (std::any_of(access.scalar_args.begin(), access.scalar_args.end(),
                  [&](size_t slot) { return slot >= call.args_.size(); }) ||
      (!entry->GetWorkspaceArgs().empty() && *entry->GetWorkspaceArgs().rbegin() >= call.args_.size())) {
    return std::nullopt;
  }
  if (access.indexing == PointwiseIndexing::Identity) {
    if (data.size() != 1) return std::nullopt;
    const auto input = As<TileType>(call.args_[data.front()]->GetType());
    if ((!cast && input->dtype_ != result->dtype_) || !ValidExtentsEqual(input->shape_, result->shape_) ||
        !ValidExtentsEqual(GetValidShape(input), GetValidShape(result))) {
      return std::nullopt;
    }
    const auto zero = MakeIndexConst(0, call.span_);
    const auto valid = GetValidShape(result);
    for (size_t axis = 0; axis < kIdentity.size(); ++axis) {
      if (ProveValidExtentLessEqual(zero, valid[axis]) != ProofResult::kTrue ||
          ProveValidExtentLessEqual(valid[axis], result->shape_[axis]) != ProofResult::kTrue) {
        return std::nullopt;
      }
    }
    return resolved;
  }

  if (data.size() != 2) return std::nullopt;
  const std::array inputs{As<TileType>(call.args_[data[0]]->GetType()),
                          As<TileType>(call.args_[data[1]]->GetType())};
  if (PromoteDataTypes(inputs[0]->dtype_, inputs[1]->dtype_) != result->dtype_) return std::nullopt;

  const auto one = std::make_shared<ConstInt>(1, DataType::INDEX, call.span_);
  const std::array valid{GetValidShape(inputs[0]), GetValidShape(inputs[1])};
  const auto output_valid = GetValidShape(result);
  if (row_expand) {
    const auto view = tile_view_semantics::GetEffectiveTileView(*inputs[1]);
    const auto zero = MakeIndexConst(0, call.span_);
    if (view.blayout != TileLayout::col_major || view.slayout != TileLayout::none_box ||
        !ValidExtentsEqual(inputs[0]->shape_, result->shape_) || !ValidExtentsEqual(valid[0], output_valid) ||
        !ProvedEqual(inputs[1]->shape_[1], one) || !ProvedEqual(valid[1][1], one) ||
        !ProvedEqual(valid[1][0], output_valid[0]) ||
        ProveValidExtentLessEqual(zero, output_valid[0]) != ProofResult::kTrue ||
        ProveValidExtentLessEqual(valid[1][0], inputs[1]->shape_[0]) != ProofResult::kTrue ||
        ProveValidExtentLessEqual(output_valid[0], result->shape_[0]) != ProofResult::kTrue ||
        ProveValidExtentLessEqual(zero, output_valid[1]) != ProofResult::kTrue ||
        ProveValidExtentLessEqual(output_valid[1], result->shape_[1]) != ProofResult::kTrue) {
      return std::nullopt;
    }
    resolved.inputs[data[1]] = kRowCoefficient;
    return resolved;
  }
  if (access.indexing == PointwiseIndexing::ColumnExpand) {
    // The explicit operation promises this projection even when type
    // deduction could not prove the singleton or its coverage.
    if (!ValidExtentsEqual(inputs[0]->shape_, result->shape_) || !ValidExtentsEqual(valid[0], output_valid) ||
        !ProvedEqual(inputs[1]->shape_[0], one) || !ProvedEqual(inputs[1]->shape_[1], result->shape_[1]) ||
        !ProvedEqual(valid[1][0], one) ||
        ProveValidExtentLessEqual(output_valid[1], valid[1][1]) != ProofResult::kTrue) {
      return std::nullopt;
    }
    resolved.inputs[data[1]] = kColumnExpansion;
  } else if (access.indexing == PointwiseIndexing::Broadcast) {
    const auto shape = BroadcastShapes(inputs[0]->shape_, inputs[1]->shape_);
    if (!shape.success || !ValidExtentsEqual(shape.shape, result->shape_)) return std::nullopt;
    const auto domain = access.domain == BroadcastDomain::MatrixForSingleRow
                            ? GetColumnBroadcastDomain(inputs[0], inputs[1])
                            : std::nullopt;
    // Matrix-domain inference checks the matrix's validity. A resolved
    // call may narrow that result. Prove the actual output's coverage below
    // and leave exact native-validity matching to the backend.
    if (!domain && !BroadcastValidRegionsAgree(*inputs[0], *inputs[1])) return std::nullopt;
  } else {
    return std::nullopt;
  }

  for (size_t slot = 0; slot < inputs.size(); ++slot) {
    for (size_t axis = 0; axis < kIdentity.size(); ++axis) {
      if (ProvedEqual(inputs[slot]->shape_[axis], one)) {
        if (!ProvedEqual(valid[slot][axis], one)) return std::nullopt;
        (*resolved.inputs[data[slot]])[axis] = Index::Zero;
      } else if (!ProvedEqual(inputs[slot]->shape_[axis], result->shape_[axis]) ||
                 ProveValidExtentLessEqual(output_valid[axis], valid[slot][axis]) != ProofResult::kTrue) {
        return std::nullopt;
      }
    }
  }
  return resolved;
}

}  // namespace pypto::ir
