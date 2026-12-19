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
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "src/backend/ascend/pto_ops_internal.h"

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

bool OrdinaryPointwise(const BackendTileLayoutSpec* rules, const OperationFacts& facts) {
  if (!facts.output || !FlatVec(facts.output->declared) || facts.inputs.size() != 2 ||
      (rules && (rules->output_layout != facts.output->declared.block ||
                 rules->input_layouts.size() != facts.inputs.size()))) {
    return false;
  }
  for (size_t i = 0; i < facts.inputs.size(); ++i) {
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

bool OrdinaryLocalOp(const Backend::BackendOpInfo& info, const ir::CallPtr& call,
                     const OperationFacts& facts) {
  // These registered lowering forms directly read their operands and write
  // their result/destination. Other forms may require hidden tile workspace.
  if (facts.access && std::holds_alternative<ir::auto_layout::PointwiseSiteAccess>(*facts.access)) {
    return HasSimpleBinaryLowering(call->op_->name_) &&
           OrdinaryPointwise(info.tile_layout_spec ? &*info.tile_layout_spec : nullptr, facts);
  }
  if (IsOp(call, "tile.load")) {
    return facts.output && facts.output->declared.space == MemorySpace::Vec && call->args_.size() == 4 &&
           OrdinaryTensor(call->args_[0]);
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

OperationDescription DescribeCrossing(const Backend& backend, const AscendCrossCoreSpec& cross_core,
                                      const ir::CallPtr& call, const ir::TileType& target,
                                      const OperationFacts& facts) {
  if (facts.context.function_type != ir::FunctionType::InCore || facts.context.split_axis ||
      facts.context.has_split_aiv || facts.output->declared.space != MemorySpace::Mat ||
      !facts.inputs[0].definition || !facts.inputs[0].initialized ||
      ir::op_predicates::IsTPop(facts.inputs[0].definition)) {
    return {};
  }
  const auto& input = *facts.inputs[0].tensor;
  const auto& output = *facts.output;
  if (!input.fresh || !output.fresh || input.declared.space != MemorySpace::Vec ||
      input.valid != input.shape || !PlainAddressing(input.declared) ||
      input.valid[0] > std::numeric_limits<uint64_t>::max() / input.valid[1]) {
    return {};
  }
  const auto& from = input.declared;
  const auto& to = output.declared;
  const auto transfer_view =
      BuildAscendCrossCoreTransferView(cross_core, MemorySpace::Mat, view::GetEffectiveTileView(target));
  const auto alignment = FullBox(output, transfer_view);
  if (transfer_view.blayout != to.block || transfer_view.slayout != to.scatter || !alignment ||
      transfer_view.fractal != view::GetImplicitTileView(target.shape_, MemorySpace::Mat).fractal) {
    return {};
  }

  // There is only one implementation of this authored boundary. Zero
  // relative cost preserves it without calibrating an optimization choice.
  const layout::Estimate invariant{0, 0};
  const auto elements = input.valid[0] * input.valid[1];
  layout::Recipe recipe{{}, {std::nullopt, true}, std::vector<layout::Temporary>{}};
  if (cross_core.requires_vto_c_fractal_adapt) {
    if (!IsValidA5NZInsertWindow(transfer_view.valid_shape, alignment->cols)) return {};
    auto required = to;
    required.space = MemorySpace::Vec;
    if (!(from == required)) {
      if (!FlatVec(from)) return {};
      const auto adapter_type = std::make_shared<ir::TileType>(target.shape_, target.dtype_, std::nullopt,
                                                               transfer_view, MemorySpace::Vec);
      const auto adapter = std::make_shared<ir::Call>(
          call->op_, call->args_,
          std::vector<std::pair<std::string, std::any>>{{"target_memory", MemorySpace::Vec},
                                                        {"blayout", transfer_view.blayout},
                                                        {"slayout", transfer_view.slayout}},
          adapter_type, call->span_);
      const auto bytes = ir::utils::StaticPhysicalAllocationBytes(adapter_type, MemorySpace::Vec, backend);
      if (!bytes || backend.CheckOpSupport(adapter).status != OpSupportStatus::Supported) return {};
      recipe.actions.push_back({layout::WorkKind::Repack, elements, 0, from.pitch_bytes, required.pitch_bytes,
                                0, required, std::nullopt, layout::Lowering::Explicit, invariant});
      recipe.temporaries->push_back({MemorySpace::Vec, *bytes, 0, 1, 0});
    }
  } else if (!FlatVec(from)) {
    return {};
  }
  recipe.actions.push_back({layout::WorkKind::Transfer, elements, 0, 0, 0, std::nullopt, std::nullopt,
                            std::nullopt, layout::Lowering::KeepOriginal, invariant});
  // The result borrows its Mat FIFO slot; there is no second Mat tile here.
  const bool zero_extra_scratch = recipe.temporaries->empty();
  layout::Offer original{{{from, true, std::nullopt}}, to, std::move(recipe), true, {}};
  return {{{std::nullopt, true}, zero_extra_scratch}, {std::move(original)}};
}

OperationDescription DescribeAscendOperation(const Backend& backend, const AscendCrossCoreSpec& cross_core,
                                             const ir::CallPtr& call, const ir::VarPtr& result,
                                             const OperationFacts& facts) {
  if (!ir::IsInCoreType(facts.context.function_type)) return {};
  const auto* info = backend.GetOpInfo(call->op_->name_);
  if (!info || info->scratch_plan_func || backend.CheckOpSupport(call).status != OpSupportStatus::Supported ||
      std::any_of(call->args_.begin(), call->args_.end(), [&](const auto& arg) {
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
  if (IsOp(call, "tile.move")) {
    if (!tile || !facts.access ||
        !std::holds_alternative<ir::auto_layout::TransferSiteAccess>(*facts.access) || !facts.output ||
        facts.inputs.size() != 1 || !facts.inputs[0].tensor) {
      return {};
    }
    const auto direction = ir::core_affinity::ClassifyMoveDirection(call);
    if (direction == ir::core_affinity::CVDirection::VECTOR_TO_CUBE) {
      return DescribeCrossing(backend, cross_core, call, *tile, facts);
    }
    const auto source = As<ir::TileType>(call->args_[0]->GetType());
    if (direction != ir::core_affinity::CVDirection::NONE || !source ||
        !OrdinaryLocalMove(*source, *tile, *facts.inputs[0].tensor, *facts.output)) {
      return {};
    }
  } else if (!OrdinaryLocalOp(*info, call, facts)) {
    return {};
  }
  const auto bytes = tile && facts.output ? ir::utils::StaticPhysicalAllocationBytes(
                                                tile, facts.output->declared.space, backend)
                                          : std::nullopt;
  return {{{bytes}, true}, {}};
}

}  // namespace

LayoutImplementation MakeAscendLayoutImplementation(const Backend& backend) {
  const auto& cross_core = backend.RequireExtension<AscendCrossCoreSpec>();
  return {[&backend, &cross_core](const auto& call, const auto& result, const auto& facts) {
            return DescribeAscendOperation(backend, cross_core, call, result, facts);
          },
          [](const auto&, const auto&, const auto&, const auto&) -> std::optional<layout::Recipe> {
            // Ordinary lowering only. Shared alternatives need independent
            // legality evidence and calibrated target costs.
            return std::nullopt;
          }};
}

}  // namespace pypto::backend
