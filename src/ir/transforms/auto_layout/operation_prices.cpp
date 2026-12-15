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

#include "src/ir/transforms/auto_layout/operation_prices.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/common/operation_cost.h"
#include "pypto/backend/common/pto_native_ops.h"
#include "pypto/core/logging.h"
#include "pypto/ir/cast_saturation.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/auto_layout/extractor.h"
#include "src/ir/transforms/auto_layout/vec_to_mat_cost.h"

namespace pypto::ir::auto_layout::detail {
namespace {

using backend::OperationCostBroadcastAxis;
using backend::OperationCostFamily;
using backend::OperationCostOperand;
using backend::OperationCostOwner;
using backend::OperationCostQuery;
using backend::OperationCostRecipe;
using backend::OperationCostRounding;
using backend::OperationCostScope;
using LayoutPair = std::pair<LayoutSpec, LayoutSpec>;

std::optional<std::vector<int64_t>> PtoExtents(std::optional<std::vector<int64_t>> shape) {
  if (!shape || shape->empty() || shape->size() > 2) return std::nullopt;
  if (shape->size() == 1) shape->insert(shape->begin(), 1);
  return shape;
}

void SetDenseStrides(OperationCostOperand& operand) {
  if (!operand.physical_extents || operand.slayout != TileLayout::none_box) return;
  const auto& shape = *operand.physical_extents;
  operand.strides_in_elements = operand.blayout == TileLayout::row_major ? std::vector<int64_t>{shape[1], 1}
                                                                         : std::vector<int64_t>{1, shape[0]};
}

OperationCostOperand DescribeOperand(const ValueNode& value, const TileTypePtr& tile,
                                     const LayoutSpec& layout, bool new_storage = false) {
  OperationCostOperand operand;
  operand.dtype = value.dtype;
  operand.space = value.memory_space;
  operand.logical_extents = value.shape;
  operand.blayout = layout.blayout;
  operand.slayout = layout.slayout;
  operand.fractal = layout.fractal;
  operand.compact = layout.compact;
  if (!tile) return operand;
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  operand.pad = view.pad;
  if (!value.has_mutated_vec_validity) operand.valid_extents = PtoExtents(StaticShape(view.valid_shape));
  if (view.start_offset) {
    if (const auto offset = As<ConstInt>(view.start_offset)) operand.offset_in_elements = offset->value_;
  } else {
    operand.offset_in_elements = 0;
  }
  // Buffer select can retain a parent's pitch despite a static child shape.
  if (value.is_strided_subview && !new_storage) return operand;
  operand.physical_extents = PtoExtents(StaticShape(tile->shape_));
  if (operand.physical_extents && !new_storage && layout == value.current_layout) {
    if (const auto pitch = tile_view_semantics::DenseVectorPitch(*tile)) {
      (*operand.physical_extents)[layout.blayout == TileLayout::col_major ? 0 : 1] = *pitch;
    }
  }
  if (layout == LayoutSpec::RowBcastFlat()) {
    if (const auto c0 = TryC0Elements(value.dtype); c0 && value.shape.size() == 2) {
      operand.physical_extents = std::vector<int64_t>{value.shape.front(), *c0};
      if (!value.has_mutated_vec_validity) operand.valid_extents = operand.physical_extents;
    }
  }
  if (new_storage) operand.offset_in_elements = 0;
  if (!view.stride.empty() && !new_storage) {
    operand.strides_in_elements = StaticShape(view.stride);
  } else {
    SetDenseStrides(operand);
  }
  return operand;
}

OperationCostQuery ConversionQuery(const ValueNode& value, const TileTypePtr& tile, const LayoutPair& pair,
                                   OperationCostOwner owner, std::optional<int64_t> invocations) {
  OperationCostQuery query;
  query.owner = owner;
  query.invocations = invocations;
  query.inputs = {DescribeOperand(value, tile, pair.first)};
  query.outputs = {DescribeOperand(value, tile, pair.second, true)};
  query.lowering_known = !value.has_mutated_vec_validity;
  if (IsFlatVecTransposePair(pair.first, pair.second)) {
    query.opcode = backend::GetPtoNativeOpSpec("tile.transpose").native_op;
    query.family = OperationCostFamily::Transpose;
    query.recipe = OperationCostRecipe::FlatTranspose;
    const auto plan = PlanFlatVecTranspose(pair.first, pair.second);
    auto& input = query.inputs.front();
    auto& output = query.outputs.front();
    if (!input.physical_extents || !input.valid_extents || !input.strides_in_elements ||
        input.strides_in_elements->size() != 2 || input.offset_in_elements != 0 ||
        input.pad != PadValue::null) {
      query.lowering_known = false;
      return query;
    }
    if (plan.row_view_before) {
      std::swap((*input.physical_extents)[0], (*input.physical_extents)[1]);
      std::swap((*input.valid_extents)[0], (*input.valid_extents)[1]);
      std::swap((*input.strides_in_elements)[0], (*input.strides_in_elements)[1]);
    }
    input.blayout = output.blayout = TileLayout::row_major;
    output.physical_extents =
        std::vector<int64_t>{(*input.physical_extents)[1], (*input.physical_extents)[0]};
    output.valid_extents = std::vector<int64_t>{(*input.valid_extents)[1], (*input.valid_extents)[0]};
    SetDenseStrides(output);
  } else if (pair.second == LayoutSpec::RowBcastFlat()) {
    query.opcode = "pto.trowexpand";
    query.family = OperationCostFamily::Broadcast;
    query.broadcast_axis = OperationCostBroadcastAxis::Columns;
  } else {
    query.opcode = "vec-to-mat-repack";
    query.family = OperationCostFamily::Repack;
    query.recipe = OperationCostRecipe::Repack;
  }
  return query;
}

OperationCostQuery CoreQuery(const CallPtr& call, int64_t invocations) {
  OperationCostQuery query;
  query.invocations = invocations;
  const auto& name = call->op_->name_;
  if (IsOp(call, "tile.transpose_view") || IsOp(call, "tile.reinterpret_view") ||
      IsOp(call, "tile.reshape")) {
    query.opcode = name;
    query.family = OperationCostFamily::View;
    query.recipe = OperationCostRecipe::MetadataView;
  } else if (IsOp(call, "tile.cast")) {
    query.opcode = "pto.tcvt";
    query.family = OperationCostFamily::Cast;
    const int mode = call->GetKwarg<int>("mode", -1);
    if (mode >= 0 && mode <= static_cast<int>(OperationCostRounding::CastRint)) {
      query.rounding = static_cast<OperationCostRounding>(mode);
    } else {
      query.lowering_known = false;
    }
    query.saturation = static_cast<SaturationMode>(GetEmittedSaturationMode(call));
    // Packed carriers can select a multi-instruction conversion recipe.
    for (const auto& arg : call->args_) {
      if (const auto tile = As<TileType>(arg->GetType()); tile && tile->dtype_.IsPackedFp4()) {
        query.lowering_known = false;
      }
    }
  } else if (const auto* native = backend::FindPtoNativeOpSpec(name)) {
    query.opcode = native->native_op;
    if (name.compare(0, 16, "tile.col_expand_") == 0) {
      query.family = OperationCostFamily::Broadcast;
      query.broadcast_axis = OperationCostBroadcastAxis::Rows;
    } else if (name.compare(0, 16, "tile.row_expand_") == 0) {
      query.family = OperationCostFamily::Broadcast;
      query.broadcast_axis = OperationCostBroadcastAxis::Columns;
    } else if (IsOp(call, "tile.transpose")) {
      query.family = OperationCostFamily::Transpose;
    }
  } else {
    query.lowering_known = false;
  }
  return query;
}

size_t RecordDiagnostic(LayoutProblemInstance& instance, const std::string& key, std::optional<size_t> config,
                        std::optional<LayoutPair> pair, std::optional<size_t> operand,
                        OperationCostQuery query, double legacy_cycles, double issue_cycles = 0.0,
                        OperationCostScope legacy_scope = OperationCostScope::Component) {
  auto attempt = instance.cost_model.TryPrice(query);
  auto& diagnostics = instance.operation_cost_diagnostics;
  diagnostics.push_back({key, config, std::move(pair), operand, std::move(query), legacy_scope, legacy_cycles,
                         issue_cycles, legacy_cycles, std::move(attempt)});
  return diagnostics.size() - 1;
}

}  // namespace

bool NeedsFallbackHandoffRepack(const ValueNode& source, const ValueNode& target, bool is_move) {
  const auto panel = backend::NativeVecToMatPanelColumns(source.dtype);
  return source.current_layout == LayoutSpec::RowMajorFlat() &&
         (is_move || !panel || source.shape[1] != *panel || target.shape[1] != *panel);
}

double EstimateFallbackHandoffCost(const LayoutCostModel& model, const ValueNode& source,
                                   const ValueNode& target, bool is_move) {
  const auto plain = LayoutSpec::FractalNZ();
  auto mat = target;
  mat.shape = source.shape;
  mat.memory_space = MemorySpace::Mat;
  double cycles = model.EstimateMoveCost(source, mat, plain, plain);
  if (NeedsFallbackHandoffRepack(source, target, is_move)) {
    cycles += model.EstimateVecToMatPackCost(source, plain);
  }
  if (target.memory_space != MemorySpace::Mat) {
    cycles += model.EstimateMoveCost(mat, target, plain, target.current_layout);
  }
  return cycles;
}

void OperationPriceExtraction::RecordTile(const std::string& key, const TileTypePtr& type) {
  tiles_.try_emplace(key, type);
}

void OperationPriceExtraction::RecordCore(const std::string& op_id, const CallPtr& call,
                                          std::vector<size_t> runtime_tile_slots,
                                          bool validity_lowering_known) {
  cores_.try_emplace(op_id, Core{call, std::move(runtime_tile_slots), validity_lowering_known});
}

namespace {
template <typename Fn>
void ForEachPrivateAdapter(const LayoutProblemInstance& instance, const OperationNode& op,
                           const OperatorConfig& config, Fn&& fn) {
  if (config.local_vec_load_layout) {
    fn(instance.values.at(op.output), LayoutPair{*config.local_vec_load_layout, config.output_layout},
       OperationCostOwner::PrivateOutput, std::nullopt);
  }
  for (const auto& [slot, target] : config.local_vec_conversions) {
    fn(instance.values.at(op.inputs[slot]), LayoutPair{config.input_layouts.at(slot), target},
       OperationCostOwner::PrivateInput, slot);
  }
}
}  // namespace

void PricePrivateVecAdapters(LayoutProblemInstance& instance) {
  for (auto& op : instance.operations) {
    for (auto& cfg : op.configs) {
      ForEachPrivateAdapter(instance, op, cfg, [&](const auto& value, const auto& pair, auto, auto) {
        cfg.op_cost_cycles += instance.cost_model.EstimateVecAdapterCost(value, pair.second);
      });
    }
  }
}

void OperationPriceExtraction::FreezeOperator(LayoutProblemInstance& instance,
                                              const OperationNode& op) const {
  const auto core = cores_.find(op.op_id);
  const auto* output_node = instance.FindValue(op.output);
  if (!output_node) return;
  const auto& output = *output_node;
  auto tile_for = [&](const ValueNode& value) -> TileTypePtr {
    const auto tile = tiles_.find(value.name);
    return tile != tiles_.end() ? tile->second : nullptr;
  };
  for (size_t i = 0; i < op.configs.size(); ++i) {
    const auto& cfg = op.configs[i];
    const bool native_nz_writer = output.has_native_fifo_writer && cfg.output_layout.IsVecToMatNz();
    double analytical = cfg.op_cost_cycles;
    ForEachPrivateAdapter(instance, op, cfg, [&](const auto& value, const auto& pair, auto, auto) {
      analytical -= instance.cost_model.EstimateVecAdapterCost(value, pair.second);
    });
    if (core != cores_.end() && !cfg.vec_to_mat_source && !native_nz_writer) {
      auto query = CoreQuery(core->second.call, op.invocations);
      if (query.recipe == OperationCostRecipe::NativeTile) {
        query.lowering_known &= core->second.validity_lowering_known && !output.has_mutated_vec_validity;
      }
      for (const auto slot : core->second.runtime_tile_slots) {
        const auto& value = instance.values.at(op.inputs[slot]);
        const auto layout = cfg.ExecutionInputLayout(slot);
        const bool local = layout != cfg.input_layouts[slot];
        if (query.recipe == OperationCostRecipe::NativeTile && value.has_mutated_vec_validity) {
          query.lowering_known = false;
        }
        if (query.broadcast_axis == OperationCostBroadcastAxis::Rows && !local &&
            (value.is_vec_slice || value.is_strided_subview)) {
          // PTO codegen decides whether to materialize a subview here.
          query.lowering_known = false;
        }
        query.inputs.push_back(DescribeOperand(value, tile_for(value), layout, local));
      }
      const auto native_output = cfg.local_vec_load_layout.value_or(cfg.output_layout);
      query.outputs.push_back(DescribeOperand(output, tile_for(output), native_output));
      if (query.lowering_known && query.recipe == OperationCostRecipe::NativeTile &&
          query.outputs.front().physical_extents && !output.is_vec_slice && !output.is_strided_subview) {
        // Ordinary results use alloc_tile's dynamic valid-column type. On
        // A5 the native VF specializes a single physical row, otherwise
        // dynamic valid columns select a row loop in the ISA.
        query.row_loop = query.outputs.front().physical_extents->front() != 1;
      }
      RecordDiagnostic(instance, op.op_id, i, std::nullopt, std::nullopt, std::move(query), analytical,
                       cfg.issue_cycles);
    }
    ForEachPrivateAdapter(
        instance, op, cfg, [&](const auto& value, const auto& pair, auto owner, std::optional<size_t> slot) {
          if (slot && cfg.vec_to_mat_source == slot) return;
          RecordDiagnostic(instance, op.op_id, i, pair, slot,
                           ConversionQuery(value, tile_for(value), pair, owner, op.invocations),
                           instance.cost_model.EstimateVecAdapterCost(value, pair.second));
        });
    if (native_nz_writer) RecordNativeProducer(instance, op, i);
    if (cfg.vec_to_mat_source) {
      const auto slot = *cfg.vec_to_mat_source;
      const auto& input = instance.values.at(op.inputs[slot]);
      const auto execution = cfg.ExecutionInputLayout(slot);
      const auto pitch =
          cfg.vec_to_mat_register_producer
              ? cfg.register_padding_begin ? LayoutSpec::FractalNZRowPlusOne() : LayoutSpec::FractalNZ()
              : execution;
      const bool split = op.op_name == "tile.aic_gather" || op.op_name == "tile.tpush_to_aic";
      auto cost = EstimateVecToMatTransfer(instance.cost_model, input, output, split);
      if (execution != cfg.input_layouts[slot]) {
        cost.repack = VecToMatCost::Repack::Private;
        cost.repack_cycles = instance.cost_model.EstimateVecToMatPackCost(input, execution);
      } else if (cfg.HasSharedVecToMatPack()) {
        cost.repack = VecToMatCost::Repack::Shared;
      }
      cost.store_cycles = std::max(0.0, cfg.op_cost_cycles - cost.TotalCycles());
      OperationCostQuery query;
      query.opcode = "vec-to-mat-transfer";
      query.family = OperationCostFamily::Handoff;
      query.recipe = OperationCostRecipe::Handoff;
      query.owner = OperationCostOwner::Handoff;
      query.split_fifo = split;
      query.invocations = op.invocations;
      query.inputs = {DescribeOperand(input, tile_for(input), pitch, pitch != input.current_layout)};
      query.outputs = {DescribeOperand(output, tile_for(output), cfg.output_layout)};
      const auto record = RecordDiagnostic(instance, op.op_id, i, std::nullopt, slot, std::move(query),
                                           cost.transfer_cycles, 0, OperationCostScope::Component);
      instance.operation_cost_diagnostics[record].vec_to_mat_cost = cost;
    }
  }
}

void OperationPriceExtraction::FreezeConversions(
    LayoutProblemInstance& instance,
    const std::unordered_map<std::string, const OperationNode*>& op_by_id) const {
  std::unordered_map<std::string, std::set<LayoutPair>> used_pairs;
  for (const auto& op : instance.operations) {
    for (const auto& cfg : op.configs) {
      for (size_t i = 0; i < op.inputs.size(); ++i) {
        const auto& value = instance.values.at(op.inputs[i]);
        if (value.memory_space != MemorySpace::Vec || value.has_mutable_vec_backing) continue;
        for (const auto& source : value.admissible_layouts) {
          const auto& target = cfg.input_layouts[i];
          if (!instance.cost_model.SupportsVecTileConversion(value, source, target)) continue;
          used_pairs[value.name].emplace(source, target);
          // Check both directions to expose asymmetric profile coverage.
          if (instance.cost_model.SupportsVecTileConversion(value, target, source)) {
            used_pairs[value.name].emplace(target, source);
          }
        }
      }
    }
  }
  for (const auto& key : instance.value_order) {
    const auto pairs = used_pairs.find(key);
    if (pairs == used_pairs.end()) continue;
    const auto& value = instance.values.at(key);
    const auto tile = tiles_.find(key);
    const auto invocations = OnChipConversionInvocations(value, op_by_id);
    for (const auto& pair : pairs->second) {
      auto query = ConversionQuery(value, tile != tiles_.end() ? tile->second : nullptr, pair,
                                   OperationCostOwner::SharedConversion, invocations);
      const auto cycles = instance.EstimateConversionCost(value, pair.first, pair.second);
      RecordDiagnostic(instance, key, std::nullopt, pair, std::nullopt, std::move(query), cycles);
    }
  }
}

void OperationPriceExtraction::Freeze(LayoutProblemInstance& instance) const {
  std::unordered_map<std::string, const OperationNode*> op_by_id;
  for (const auto& op : instance.operations) {
    op_by_id.emplace(op.op_id, &op);
    FreezeOperator(instance, op);
  }
  FreezeConversions(instance, op_by_id);
}

void OperationPriceExtraction::RecordNativeProducer(LayoutProblemInstance& instance, const OperationNode& op,
                                                    size_t config_index) const {
  const auto core = cores_.find(op.op_id);
  auto query = core == cores_.end() ? OperationCostQuery{} : CoreQuery(core->second.call, op.invocations);
  // A fused helper owns several VMI operations. It needs its own matching
  // estimate rather than the profile for the native tile instruction.
  query.opcode = "vec-to-mat-native-register:" + op.op_name;
  query.family = OperationCostFamily::Repack;
  query.recipe = OperationCostRecipe::RegisterProducer;
  query.owner = OperationCostOwner::RegisterProducer;
  query.invocations = op.invocations;
  query.row_loop = true;
  const auto& cfg = op.configs.at(config_index);
  const auto describe = [&](const std::string& name, const LayoutSpec& layout) {
    const auto tile = tiles_.find(name);
    return DescribeOperand(instance.values.at(name), tile == tiles_.end() ? nullptr : tile->second, layout);
  };
  for (size_t i = 0; i < op.inputs.size(); ++i)
    query.inputs.push_back(describe(op.inputs[i], cfg.input_layouts[i]));
  query.outputs = {describe(op.output, cfg.output_layout)};
  RecordDiagnostic(instance, op.op_id, config_index, std::nullopt, std::nullopt, std::move(query),
                   cfg.op_cost_cycles, cfg.issue_cycles);
}

void FreezeOperationPrices(LayoutProblemInstance& instance, const OperationPriceExtraction* pricing) {
  if (pricing) pricing->Freeze(instance);
  for (const auto& op : instance.operations) {
    for (const auto& cfg : op.configs) {
      CHECK(std::isfinite(cfg.op_cost_cycles) && std::isfinite(cfg.issue_cycles) && cfg.issue_cycles >= 0.0 &&
            cfg.issue_cycles <= cfg.op_cost_cycles)
          << "Invalid modeled price for '" << op.op_id << "': " << cfg.op_cost_cycles << " cycles including "
          << cfg.issue_cycles << " issue cycles";
    }
  }
}

}  // namespace pypto::ir::auto_layout::detail
