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
#include <utility>
#include <variant>
#include <vector>

#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/type_inference.h"
#include "src/backend/ascend/layout_pointwise.h"
#include "src/backend/ascend/ordinary_column_broadcast.h"
#include "src/backend/ascend/pto_ops_internal.h"
#include "src/backend/ascend/vec_nz_geometry.h"

namespace pypto::backend {
namespace {

namespace view = ir::tile_view_semantics;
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

bool PlainAddressing(const Representation& layout) {
  return layout.pitch_bytes == 0 && layout.compact == ir::CompactMode::null &&
         layout.pad == ir::PadValue::null;
}

bool FlatVec(const Representation& layout) {
  return layout.space == MemorySpace::Vec && layout.block == ir::TileLayout::row_major &&
         layout.scatter == ir::TileLayout::none_box && PlainAddressing(layout);
}

std::optional<view::BoxedTileAlignment> FullBox(const layout::TensorFacts& facts, const ir::TileView& view) {
  const auto box = ir::tile_view_semantics::GetBoxedTileAlignment(view, facts.dtype);
  if (!box || !PlainAddressing(facts.declared) || facts.valid != facts.shape ||
      facts.shape[0] % box->rows != 0 || facts.shape[1] % box->cols != 0) {
    return std::nullopt;
  }
  return box;
}

bool OrdinaryLocalMove(const ir::TileType& source, const ir::TileType& target,
                       const layout::TensorFacts& input, const layout::TensorFacts& output) {
  const auto target_view = view::GetEffectiveTileView(target);
  if (!FullBox(output, target_view)) return false;
  if (input.declared.space == MemorySpace::Mat) {
    return (output.declared.space == MemorySpace::Left || output.declared.space == MemorySpace::Right) &&
           FullBox(input, view::GetEffectiveTileView(source)).has_value();
  }
  const auto nz = view::GetImplicitTileView(target.shape_, MemorySpace::Mat);
  return FlatVec(input.declared) && input.valid == input.shape && output.declared.space == MemorySpace::Vec &&
         target_view.blayout == nz.blayout && target_view.slayout == nz.slayout &&
         target_view.fractal == nz.fractal;
}

using ir::auto_layout::PointwiseSiteAccess;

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
    if (!input || !FlatVec(input->declared) ||
        (rules ? rules->input_layouts[i] != input->declared.block : !input->fresh)) {
      // Layout-aware column expand can materialize subviews in codegen.
      // Restrict this proof to operands already in their own Tile storage.
      return false;
    }
  }
  return true;
}

bool OrdinarySingleTilePointwise(const Backend& backend, const Backend::BackendOpInfo& info,
                                 const ir::CallPtr& call, const ir::TileTypePtr& tile,
                                 const OperationFacts& facts, size_t slot) {
  const auto* target = backend.GetExtension<AscendTargetSpec>();
  if (!target || !info.check_support_func || !info.tile_layout_spec || info.alias_rule_func ||
      !facts.output || !facts.output->fresh || facts.output->valid != facts.output->shape ||
      !facts.inputs[slot].tensor || !facts.inputs[slot].tensor->fresh || !facts.inputs[slot].initialized ||
      facts.inputs[slot].tensor->valid != facts.inputs[slot].tensor->shape) {
    return false;
  }
  const auto input = As<ir::TileType>(call->args_[slot]->GetType());
  if (!input || input->memref_ || !tile || tile->memref_) return false;
  for (const auto& type : {input, tile}) {
    const auto layout = view::GetEffectiveTileView(*type);
    const auto native = view::GetImplicitTileView(type->shape_, MemorySpace::Vec);
    if (layout.fractal != native.fractal || !layout.stride.empty() || layout.start_offset) return false;
  }
  const auto bytes = ir::utils::StaticPhysicalAllocationBytes(input, MemorySpace::Vec, backend);
  return bytes && HasBoundedSingleTileRead(call->op_->name_, target->target, input, *bytes);
}

bool OrdinaryMatLoad(const Backend& backend, const ir::CallPtr& call, const ir::TileTypePtr& tile,
                     const OperationFacts& facts) {
  const auto* target = backend.GetExtension<AscendTargetSpec>();
  const auto& output = *facts.output;
  if (!target || target->target != AscendPtoTarget::kA5 || !facts.load_initialized || !output.fresh ||
      !tile || tile->memref_ || !target->memory.SupportsNzDmaDataType(output.dtype) ||
      output.dtype.GetByte() > 4 || output.declared.space != MemorySpace::Mat || output.shape[0] <= 1) {
    return false;
  }

  // TLOAD_TILE_IMPL uses TLoadCube's direct ND-to-NZ DMA path. The native
  // destination must contain whole boxes, and the source pitch must fit the
  // DMA field. Coverage of the actual window is proved by storage analysis.
  const auto dst = view::GetEffectiveTileView(*tile);
  if (dst != view::GetImplicitTileView(tile->shape_, MemorySpace::Mat) || !FullBox(output, dst)) {
    return false;
  }
  const auto src = As<ir::TensorType>(call->args_[0]->GetType());
  if (!src || src->shape_.size() != 2 || src->dtype_ != output.dtype) return false;
  constexpr uint64_t kMaxRows = 16384;  // TLoadCubeCheck's L1 row limit.
  constexpr uint64_t kMaxElements = 512 * 1024;
  constexpr uint64_t kMaxSrcStride = (1ULL << 40) - 1;
  constexpr uint64_t kMaxDstWidth = std::numeric_limits<uint32_t>::max();
  const auto bytes_per_element = output.dtype.GetByte();
  const auto cols = As<ir::ConstInt>(src->shape_[1]);
  if (!cols || cols->value_ <= 0 || static_cast<uint64_t>(cols->value_) > kMaxSrcStride / bytes_per_element ||
      output.shape[0] > kMaxRows || output.shape[1] > kMaxDstWidth ||
      output.shape[1] > kMaxElements / output.shape[0]) {
    return false;
  }
  if (!src->tensor_view_) return true;
  const auto& source_view = *src->tensor_view_;
  const auto one = ir::MakeIndexConst(1, call->span_);
  return source_view.layout == ir::TensorLayout::ND &&
         (source_view.stride.empty() || ir::ValidExtentsEqual(source_view.stride, {src->shape_[1], one}));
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
      !facts.inputs[0].initialized || !facts.inputs[1].initialized || !facts.inputs[0].tensor->fresh ||
      !facts.inputs[1].tensor->fresh || !FlatVec(facts.inputs[0].tensor->declared) ||
      !FlatVec(facts.inputs[1].tensor->declared)) {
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

bool OrdinaryLocalOp(const Backend& backend, const Backend::BackendOpInfo& info, const ir::CallPtr& call,
                     const ir::TileTypePtr& tile, const OperationFacts& facts) {
  if (info.scratch_plan_func) {
    return IsOp(call, "tile.sels") && OrdinarySelsWorkspace(backend, call, tile, facts);
  }
  // These registered lowering forms directly read their operands and write
  // their result/destination. Other forms may require hidden tile workspace.
  if (const auto* access = facts.access ? std::get_if<PointwiseSiteAccess>(&*facts.access) : nullptr) {
    if (!OrdinaryPointwise(info.tile_layout_spec ? &*info.tile_layout_spec : nullptr, facts, *access)) {
      return false;
    }
    if (facts.inputs.size() == 2 && access->inputs[0] && access->inputs[1]) {
      return HasSimpleBinaryLowering(call->op_->name_);
    }
    const auto data = std::find_if(access->inputs.begin(), access->inputs.end(),
                                   [](const auto& input) { return input.has_value(); });
    return data != access->inputs.end() &&
           OrdinarySingleTilePointwise(backend, info, call, tile, facts, data - access->inputs.begin());
  }
  if (IsOp(call, "tile.load")) {
    return facts.output && call->args_.size() == 4 &&
           ((facts.output->declared.space == MemorySpace::Vec && OrdinaryTensor(call->args_[0])) ||
            OrdinaryMatLoad(backend, call, tile, facts));
  }
  if (IsOp(call, "tile.store")) {
    return call->args_.size() == 3 && OrdinaryTensor(call->args_[2]) && facts.inputs[0].tensor &&
           facts.inputs[0].tensor->declared.space == MemorySpace::Acc &&
           std::all_of(call->kwargs_.begin(), call->kwargs_.end(),
                       [](const auto& kwarg) { return kwarg.first == "cache"; });
  }
  if (IsOp(call, "tile.matmul")) {
    return facts.output && facts.output->declared.space == MemorySpace::Acc && facts.inputs.size() == 2 &&
           facts.inputs[0].tensor && facts.inputs[0].tensor->declared.space == MemorySpace::Left &&
           facts.inputs[1].tensor && facts.inputs[1].tensor->declared.space == MemorySpace::Right;
  }
  return false;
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

layout::Work RepackWork(const VecNzPack& pack, std::optional<size_t> argument,
                        const A5LayoutPricing& pricing) {
  const auto& geometry = pack.geometry;
  return {layout::WorkKind::Repack,
          geometry.rows * geometry.columns,
          CountA5VecNzPack(pack).matrix_loads,
          geometry.logical_bytes / geometry.rows,
          geometry.panel_step_bytes,
          argument,
          argument ? std::optional{geometry.representation} : std::nullopt,
          std::nullopt,
          layout::Lowering::Explicit,
          PriceA5VecNzPack(pack, pricing.vector)};
}

std::optional<VecNzTransfer> DescribePush(const Backend& backend, const ir::ExprPtr& source,
                                          const ir::TileTypePtr& target, const ir::Span& span) {
  const auto push = ir::OpRegistry::GetInstance().Create("tile.tpush_to_aic", {source}, {{"split", 0}}, span);
  return DescribeA5VecNzTransfer(backend, push, target);
}

layout::Work TransferWork(const VecNzTransfer& transfer, const A5LayoutPricing& pricing) {
  const auto& geometry = transfer.source;
  return {layout::WorkKind::Transfer,
          geometry.rows * geometry.columns,
          geometry.panels,
          geometry.panel_step_bytes,
          geometry.logical_bytes / geometry.panels,
          std::nullopt,
          std::nullopt,
          std::nullopt,
          layout::Lowering::KeepOriginal,
          PriceA5VecNzTransfer(transfer, pricing.fifo)};
}

OperationDescription DescribeCrossing(const Backend& backend, const AscendCrossCoreSpec& cross_core,
                                      const ir::CallPtr& call, const ir::TileTypePtr& target,
                                      const OperationFacts& facts, const A5LayoutPricing& pricing) {
  if (facts.context.function_type != ir::FunctionType::InCore || facts.context.split_axis ||
      facts.context.has_split_aiv || facts.output->declared.space != MemorySpace::Mat ||
      !facts.inputs[0].definition || !facts.inputs[0].initialized ||
      ir::op_predicates::IsTPop(facts.inputs[0].definition)) {
    return {};
  }
  const auto& input = *facts.inputs[0].tensor;
  const auto& output = *facts.output;
  if (!input.fresh || !output.fresh || input.declared.space != MemorySpace::Vec ||
      input.valid != input.shape || input.valid[1] == 0 ||
      input.valid[0] > std::numeric_limits<uint64_t>::max() / input.valid[1]) {
    return {};
  }
  const auto& from = input.declared;
  const auto& to = output.declared;
  const auto transfer_view =
      BuildAscendCrossCoreTransferView(cross_core, MemorySpace::Mat, view::GetEffectiveTileView(*target));
  if (transfer_view.blayout != to.block || transfer_view.slayout != to.scatter ||
      !FullBox(output, transfer_view) ||
      transfer_view.fractal != view::GetImplicitTileView(target->shape_, MemorySpace::Mat).fractal) {
    return {};
  }

  const layout::ResultStorage receipt{std::nullopt, true};
  layout::Recipe ordinary{{}, receipt, std::vector<layout::Temporary>{}};
  const bool flat = FlatVec(from);
  if (!cross_core.requires_vto_c_fractal_adapt) {
    if (!flat) return {};
    // Ascend910 ordinary GM transport has no competing implementation.
    ordinary.actions.push_back({layout::WorkKind::Transfer, input.valid[0] * input.valid[1], 0, 0, 0,
                                std::nullopt, std::nullopt, std::nullopt, layout::Lowering::KeepOriginal,
                                layout::Estimate{0, 0}});
    return {{receipt, true}, {{{{from, true, std::nullopt}}, to, std::move(ordinary), true, {}}}};
  }

  auto push_source = call->args_[0];
  if (flat) {
    const auto adapter_type = MakeVecNzTile(target, ir::CompactMode::null);
    if (!adapter_type) return {};
    const auto pack = DescribeA5VecNzPack(backend, MakeVecNzMove(push_source, adapter_type, call->span_));
    if (!pack) return {};
    // The authored boundary retains its ordinary pack, including its
    // existing native tail. New conversions need separate read coverage.
    ordinary.actions.push_back(RepackWork(*pack, 0, pricing));
    ordinary.temporaries->push_back({MemorySpace::Vec, pack->geometry.storage_bytes, 0, 1, 0});
    push_source = std::make_shared<ir::Var>("packed", adapter_type, call->span_);
  }
  const auto transfer = DescribePush(backend, push_source, target, call->span_);
  if (!transfer || (!flat && !(from == transfer->source.representation))) return {};
  ordinary.actions.push_back(TransferWork(*transfer, pricing));
  OperationDescription description{{receipt, !flat},
                                   {{{{from, true, std::nullopt}}, to, std::move(ordinary), true, {}}}};
  if (!flat) return description;

  const auto add_nz_input = [&](const VecNzTransfer& candidate) {
    const auto& input_layout = candidate.source.representation;
    layout::Recipe recipe{{TransferWork(candidate, pricing)}, receipt, std::vector<layout::Temporary>{}};
    // Identity from NZ remains valid even if a flat pack lacks proof.
    description.offers.push_back(
        {{{input_layout, false, std::vector{from, input_layout}}}, to, std::move(recipe), false, {}});
  };
  add_nz_input(*transfer);
  if (const auto padded = MakeVecNzTile(target, ir::CompactMode::row_plus_one)) {
    const auto source = std::make_shared<ir::Var>("padded", padded, call->span_);
    if (const auto candidate = DescribePush(backend, source, target, call->span_)) add_nz_input(*candidate);
  }
  return description;
}

std::optional<layout::Recipe> DescribeAscendConversion(const Backend& backend,
                                                       const layout::TensorFacts& tensor,
                                                       const Representation& from, const Representation& to,
                                                       const layout::PlacementFacts& placement,
                                                       const A5LayoutPricing& pricing) {
  if (!placement.source || placement.context.function_type != ir::FunctionType::InCore ||
      placement.context.split_axis || placement.context.has_split_aiv || !tensor.fresh ||
      !(from == tensor.declared) || !FlatVec(from) || to.space != MemorySpace::Vec) {
    return std::nullopt;
  }
  const auto source = As<ir::TileType>(placement.source->GetType());
  const auto target = MakeVecNzTile(source, to.compact);
  if (!target) return std::nullopt;
  const auto move = MakeVecNzMove(placement.source, target, placement.source->span_);
  const auto pack = DescribeA5VecNzPack(backend, move);
  if (!pack || !(to == pack->geometry.representation) || !pack->reads_within_tile) return std::nullopt;
  return layout::Recipe{{RepackWork(*pack, std::nullopt, pricing)},
                        {pack->geometry.storage_bytes, false},
                        std::vector<layout::Temporary>{}};
}

OperationDescription DescribeAscendOperation(const Backend& backend, const AscendCrossCoreSpec& cross_core,
                                             const ir::CallPtr& call, const ir::VarPtr& result,
                                             const OperationFacts& facts, const A5LayoutPricing& pricing) {
  if (!ir::IsInCoreType(facts.context.function_type)) return {};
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
  if (facts.context.addressed_vf) {
    if (auto pointwise = DescribeA5ColumnPointwise(backend, call, tile, facts, pricing)) return *pointwise;
  }
  if (backend.CheckOpSupport(call).status != OpSupportStatus::Supported) return {};
  if (IsOp(call, "tile.move")) {
    if (!tile || !facts.access ||
        !std::holds_alternative<ir::auto_layout::TransferSiteAccess>(*facts.access) || !facts.output ||
        facts.inputs.size() != 1 || !facts.inputs[0].tensor) {
      return {};
    }
    const auto direction = ir::core_affinity::ClassifyMoveDirection(call);
    if (direction == ir::core_affinity::CVDirection::VECTOR_TO_CUBE) {
      return DescribeCrossing(backend, cross_core, call, tile, facts, pricing);
    }
    const auto source = As<ir::TileType>(call->args_[0]->GetType());
    if (direction != ir::core_affinity::CVDirection::NONE || !source) return {};
    const bool vec_nz = cross_core.requires_vto_c_fractal_adapt &&
                        source->memory_space_ == MemorySpace::Vec && tile->memory_space_ == MemorySpace::Vec;
    if (vec_nz ? !DescribeA5VecNzPack(backend, call)
               : !OrdinaryLocalMove(*source, *tile, *facts.inputs[0].tensor, *facts.output)) {
      return {};
    }
  } else if (!OrdinaryLocalOp(backend, *info, call, tile, facts)) {
    return {};
  }
  const auto bytes = tile && facts.output ? ir::utils::StaticPhysicalAllocationBytes(
                                                tile, facts.output->declared.space, backend)
                                          : std::nullopt;
  // An ordered broadcast is expanded after layout analysis. Lack of a
  // VF execution context must not erase that expansion's temporary.
  const auto column = DescribeOrdinaryColumnBroadcast(*call, tile);
  return {{{bytes}, !column || column->fused_op != nullptr}, {}};
}

}  // namespace

LayoutImplementation MakeAscendLayoutImplementation(const Backend& backend, A5LayoutPricing pricing) {
  const auto& cross_core = backend.RequireExtension<AscendCrossCoreSpec>();
  return {[&backend, &cross_core, pricing](const auto& call, const auto& result, const auto& facts) {
            return DescribeAscendOperation(backend, cross_core, call, result, facts, pricing);
          },
          [&backend, pricing](const auto& tensor, const auto& from, const auto& to, const auto& placement) {
            return DescribeAscendConversion(backend, tensor, from, to, placement, pricing);
          }};
}

}  // namespace pypto::backend
