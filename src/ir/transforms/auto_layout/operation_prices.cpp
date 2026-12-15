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
using backend::OperationCycleEstimate;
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

const OperationCycleEstimate* ComparableComponent(const OperationCostDiagnostic& record) {
  if (!record.attempt.estimate) return nullptr;
  const auto& estimate = *record.attempt.estimate;
  if (estimate.evidence.scope != OperationCostScope::Component ||
      estimate.evidence.comparison_basis.empty() ||
      estimate.issue_cycles.value_or(record.legacy_issue_cycles) > estimate.cycles) {
    return nullptr;
  }
  return &estimate;
}

double InvariantCoreWork(AnalyticalFormula formula, const LayoutProblemInstance& instance,
                         const OperationNode& op, const ValueNode& output) {
  const auto& model = instance.cost_model;
  const auto cycles = [&](int64_t elements) {
    return static_cast<double>(elements) / model.vec_elements_per_cycle;
  };
  const auto input = [&]() -> const ValueNode& { return instance.values.at(op.inputs.front()); };
  switch (formula) {
    case AnalyticalFormula::ControlTransfer:
    case AnalyticalFormula::MetadataView:
    case AnalyticalFormula::Opaque:
      // Control transfers, aliases and unmodeled authored instructions have
      // no core charge. Explicit private adapters still contribute separately.
      return 0.0;
    case AnalyticalFormula::OutputElements:
      return cycles(output.NumElements());
    case AnalyticalFormula::AxisReduction:
      return cycles(input().NumElements());
    case AnalyticalFormula::SingletonRowSumCopy:
      // This lowering copies a compact column through a row-oriented view.
      return model.EstimateMoveCost(input(), output, LayoutSpec::RowMajorFlat(), LayoutSpec::RowMajorFlat());
    case AnalyticalFormula::RowExpandAdd:
    case AnalyticalFormula::ColExpand:
      return cycles(std::max(input().NumElements(), output.NumElements()));
    case AnalyticalFormula::RowExpandWithVbrcb: {
      const auto& data = input();
      const int64_t rows = data.shape.size() >= 2 ? data.shape[data.shape.size() - 2] : 1;
      // Other row ops still expand locally as part of their native lowering.
      return cycles(std::max(data.NumElements(), output.NumElements())) + model.EstimateVbrcbCost(rows);
    }
    case AnalyticalFormula::Transpose:
    case AnalyticalFormula::Pointwise: {
      int64_t elements = output.NumElements();
      // Preserve the analytical work bound across representations. Profile
      // queries separately omit workspace slots from the runtime operands.
      for (const auto& name : op.inputs)
        elements = std::max(elements, instance.values.at(name).NumElements());
      return cycles(elements);
    }
    case AnalyticalFormula::Matmul:
      return model.EstimateMatmulCost(input(), instance.values.at(op.inputs[1]), output);
    case AnalyticalFormula::MxMatmul: {
      const ValueNode* lhs = nullptr;
      const ValueNode* rhs = nullptr;
      for (const auto& name : op.inputs) {
        const auto& value = instance.values.at(name);
        if (value.memory_space == MemorySpace::Left) lhs = &value;
        if (value.memory_space == MemorySpace::Right) rhs = &value;
      }
      INTERNAL_CHECK(lhs && rhs) << "Missing MX matrix operands at '" << op.op_id << "'";
      return model.EstimateMatmulCost(*lhs, *rhs, output);
    }
    case AnalyticalFormula::Load:
    case AnalyticalFormula::Move:
    case AnalyticalFormula::Store:
    case AnalyticalFormula::RhsTranspose:
    case AnalyticalFormula::Handoff:
    case AnalyticalFormula::FallbackHandoff:
      return 0.0;  // The price depends on the selected implementation.
  }
  INTERNAL_UNREACHABLE << "Unexpected analytical formula for '" << op.op_id << "'";
}

double EvaluateCore(AnalyticalFormula formula, double work_cycles, const LayoutProblemInstance& instance,
                    const OperationNode& op, const ValueNode& output, const LoadPriceBinding* load,
                    OperatorConfig& cfg) {
  const auto& model = instance.cost_model;
  switch (formula) {
    case AnalyticalFormula::Load: {
      INTERNAL_CHECK(load != nullptr);
      const auto& source =
          load->projected_source ? *load->projected_source : instance.values.at(op.inputs[0]);
      const auto& tile = load->transferred_partition ? *load->transferred_partition : output;
      // The source layout describes the actual transfer. A redirected mutable
      // destination keeps the native load layout in local_vec_load_layout.
      const auto price = model.EstimateLoadPrice(source, tile, cfg.input_layouts[0], load->nz);
      cfg.issue_cycles = price.issue_cycles;
      return price.cycles;
    }
    case AnalyticalFormula::Move:
      return model.EstimateMoveCost(instance.values.at(op.inputs[0]), output, cfg.ExecutionInputLayout(0),
                                    cfg.output_layout);
    case AnalyticalFormula::Store: {
      // Additional stores consume the existing GM descriptor and produce a
      // bookkeeping sink with the source tile layout.
      const bool additional = op.inputs.size() == 2;
      const auto& tensor = additional ? instance.values.at(op.inputs[1]) : output;
      const auto& layout = additional ? cfg.input_layouts[1] : cfg.output_layout;
      return model.EstimateStoreCost(instance.values.at(op.inputs[0]), tensor, layout,
                                     cfg.ExecutionInputLayout(0));
    }
    case AnalyticalFormula::RhsTranspose: {
      INTERNAL_CHECK(cfg.rhs_transpose != RhsTransposeRoute::None)
          << "Missing RHS transpose route at '" << op.op_id << "'";
      const auto price =
          PriceRhsTranspose(model, instance.values.at(op.inputs[0]), output, cfg.rhs_transpose);
      cfg.private_vec_bytes = price.private_vec_bytes;
      return price.cycles;
    }
    case AnalyticalFormula::FallbackHandoff: {
      const bool is_move = op.inputs.size() == 1;
      const auto& source = instance.values.at(op.inputs[is_move ? 0 : 1]);
      const auto plain = LayoutSpec::FractalNZ();
      auto mat = output;
      mat.shape = source.shape;
      mat.memory_space = MemorySpace::Mat;
      double cycles = model.EstimateMoveCost(source, mat, plain, plain);
      if (NeedsFallbackHandoffRepack(source, output, is_move)) {
        cycles += model.EstimateVecToMatRepackCost(source, plain);
      }
      if (output.memory_space != MemorySpace::Mat)
        cycles += model.EstimateMoveCost(mat, output, plain, output.current_layout);
      return cycles;
    }
    default:
      break;
  }
  if (formula == AnalyticalFormula::RowExpandAdd) {
    const auto carrier = cfg.ExecutionInputLayout(1);
    INTERNAL_CHECK(carrier == LayoutSpec::ColMajorFlat() || carrier == LayoutSpec::RowBcastFlat())
        << "Invalid row-expand-add carrier at '" << cfg.op_id << "'";
    // Both carriers use the same native throughput. Their preparation has
    // its own private or shared conversion charge.
  }
  return work_cycles;
}

}  // namespace

bool NeedsFallbackHandoffRepack(const ValueNode& source, const ValueNode& target, bool is_move) {
  return source.current_layout == LayoutSpec::RowMajorFlat() &&
         (is_move || source.shape[1] != 16 || target.shape[1] != 16);
}

double OperationPriceExtraction::HandoffPrice::BaseCycles() const {
  if (!deferred_repack) return cost.TotalCycles();
  auto route = cost;
  route.repack_cycles = 0.0;
  return route.TotalCycles();
}

void EvaluateAnalyticalPrices(LayoutProblemInstance& instance, AnalyticalPriceBindings& bindings,
                              OperationPriceExtraction* pricing) {
  INTERNAL_CHECK(bindings.operations.size() == instance.operations.size())
      << "Every layout operation must have an analytical formula";
  const auto& model = instance.cost_model;
  auto load = bindings.loads.begin();
  for (size_t i = 0; i < instance.operations.size(); ++i) {
    const auto& binding = bindings.operations[i];
    const LoadPriceBinding* load_facts = nullptr;
    if (binding.formula == AnalyticalFormula::Load) {
      INTERNAL_CHECK(load != bindings.loads.end() && load->operation_index == i);
      load_facts = &*load++;
    }
    auto& op = instance.operations[i];
    if (op.configs.empty()) continue;
    const auto& output = instance.values.at(op.output);
    const double work_cycles = InvariantCoreWork(binding.formula, instance, op, output);
    for (auto& cfg : op.configs) {
      OperationPriceExtraction::HandoffPrice* handoff = nullptr;
      if (binding.formula == AnalyticalFormula::Handoff) {
        INTERNAL_CHECK(cfg.vec_to_mat_source && cfg.price_recipe_index)
            << "Missing handoff price for '" << op.op_id << "'";
        handoff = &bindings.recipes.GetHandoff(*cfg.price_recipe_index);
      } else {
        INTERNAL_CHECK(!cfg.price_recipe_index && !cfg.vec_to_mat_source)
            << "Stale handoff price for '" << op.op_id << "'";
      }
      const double core =
          handoff ? handoff->BaseCycles()
                  : EvaluateCore(binding.formula, work_cycles, instance, op, output, load_facts, cfg);
      cfg.op_cost_cycles = core;
      // Keep the analytical core first in the sum, followed by adapters in
      // their original order, to preserve the floating-point evaluation.
      // Extraction validated these private adapters. The producer's
      // shared-copy headroom says nothing about space at this operation.
      if (cfg.local_vec_load_layout) {
        cfg.op_cost_cycles += model.EstimateVecAdapterCost(output, cfg.output_layout);
      }
      for (const auto& [slot, target] : cfg.local_vec_conversions) {
        const bool handoff_source = handoff && cfg.vec_to_mat_source == slot;
        // The early route estimate already includes its native private copy.
        if (handoff_source && !handoff->deferred_repack) continue;
        const auto& value = instance.values.at(op.inputs[slot]);
        const double cycles = model.EstimateVecAdapterCost(value, target);
        cfg.op_cost_cycles += cycles;
        if (handoff_source) handoff->cost.repack_cycles = cycles;
      }
      if (binding.collect_core_evidence) {
        INTERNAL_CHECK(pricing != nullptr);
        cfg.price_recipe_index = pricing->RecordCandidateCore(core);
      }
      if (handoff && !pricing) cfg.price_recipe_index.reset();
    }
  }
  INTERNAL_CHECK(load == bindings.loads.end()) << "Unused load addressing facts";
}

void OperationPriceExtraction::RecordTile(const std::string& key, const TileTypePtr& type) {
  tiles_.try_emplace(key, type);
}

void OperationPriceExtraction::RecordCore(const std::string& op_id, const CallPtr& call,
                                          std::vector<size_t> runtime_tile_slots,
                                          bool validity_lowering_known) {
  cores_.try_emplace(op_id, Core{call, std::move(runtime_tile_slots), validity_lowering_known});
}

size_t OperationPriceExtraction::RecordCandidateCore(double cycles) {
  candidate_cores_.push_back(cycles);
  return candidate_cores_.size() - 1;
}

void OperationPriceExtraction::DropCandidateCoreGroup(const std::string& op_id) { cores_.erase(op_id); }

size_t OperationPriceExtraction::RecordHandoff(LayoutSpec execution, bool split, const VecToMatCost& cost) {
  handoffs_.push_back({std::move(execution), cost, split});
  return handoffs_.size() - 1;
}

void OperationPriceExtraction::PrivatizeHandoffRepack(size_t index) {
  auto& handoff = handoffs_.at(index);
  INTERNAL_CHECK(handoff.cost.repack == VecToMatCost::Repack::Shared && handoff.cost.repack_cycles == 0.0);
  handoff.cost.repack = VecToMatCost::Repack::Private;
  handoff.deferred_repack = true;
}

void OperationPriceExtraction::FreezeOperator(
    LayoutProblemInstance& instance, OperationNode& op,
    const std::unordered_map<std::string, const OperationNode*>& op_by_id,
    const std::unordered_set<std::string>& fused_cores) const {
  std::vector<size_t> core_records;
  std::vector<std::pair<size_t, size_t>> handoff_records;
  const auto core = cores_.find(op.op_id);
  const auto* output_node = instance.FindValue(op.output);
  if (!output_node) return;
  const auto& output = *output_node;
  auto tile_for = [&](const ValueNode& value) -> TileTypePtr {
    const auto tile = tiles_.find(value.name);
    return tile != tiles_.end() ? tile->second : nullptr;
  };
  for (size_t i = 0; i < op.configs.size(); ++i) {
    auto& cfg = op.configs[i];
    const bool has_handoff = cfg.vec_to_mat_source && cfg.price_recipe_index;
    const bool shared_producer = output.shared_vec_to_mat_readers &&
                                 cfg.vec_to_mat_price_source == VecToMatPriceSource::SamePitchNativeEstimate;
    if (core != cores_.end() && !has_handoff && !shared_producer) {
      INTERNAL_CHECK(cfg.price_recipe_index.has_value())
          << "Missing analytical price for '" << op.op_id << "' configuration " << i;
      const double analytical = candidate_cores_.at(*cfg.price_recipe_index);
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
      core_records.push_back(RecordDiagnostic(instance, op.op_id, i, std::nullopt, std::nullopt,
                                              std::move(query), analytical, cfg.issue_cycles));
    }
    auto record_adapter = [&](const ValueNode& value, const LayoutPair& pair, OperationCostOwner owner,
                              std::optional<size_t> slot) {
      RecordDiagnostic(instance, op.op_id, i, pair, slot,
                       ConversionQuery(value, tile_for(value), pair, owner, op.invocations),
                       instance.cost_model.EstimateVecAdapterCost(value, pair.second));
    };
    if (cfg.local_vec_load_layout) {
      record_adapter(output, {*cfg.local_vec_load_layout, cfg.output_layout},
                     OperationCostOwner::PrivateOutput, std::nullopt);
    }
    for (const auto& [slot, layout] : cfg.local_vec_conversions) {
      if (cfg.vec_to_mat_source == slot) continue;  // Included in the handoff's route charge.
      const auto& value = instance.values.at(op.inputs[slot]);
      record_adapter(value, {cfg.input_layouts[slot], layout}, OperationCostOwner::PrivateInput, slot);
    }
    if (!has_handoff) continue;
    const auto& handoff = GetHandoff(*cfg.price_recipe_index);
    const auto slot = *cfg.vec_to_mat_source;
    const auto& input = instance.values.at(op.inputs[slot]);
    const bool shared = input.shared_vec_to_mat_readers && cfg.required_source_layout.has_value();
    OperationCostQuery query;
    query.opcode = shared          ? "vec-to-mat-shared-transfer"
                   : handoff.split ? "vec-to-mat-split-fifo"
                                   : "vec-to-mat";
    query.family = OperationCostFamily::Handoff;
    query.recipe = OperationCostRecipe::Handoff;
    query.owner = OperationCostOwner::Handoff;
    query.split_fifo = handoff.split;
    query.invocations = op.invocations;
    const auto producer = input.producer_op_id ? op_by_id.find(*input.producer_op_id) : op_by_id.end();
    if (producer != op_by_id.end()) query.producer_invocations = producer->second->invocations;
    query.inputs = {DescribeOperand(input, tile_for(input), handoff.execution,
                                    handoff.execution != input.current_layout)};
    query.outputs = {DescribeOperand(output, tile_for(output), cfg.output_layout)};
    const auto scope =
        handoff.split || shared ? OperationCostScope::Component : OperationCostScope::WholeRoute;
    const auto record = RecordDiagnostic(
        instance, op.op_id, i, std::nullopt, slot, query,
        handoff.split || shared ? handoff.cost.transfer_cycles : cfg.op_cost_cycles, cfg.issue_cycles, scope);
    instance.operation_cost_diagnostics[record].vec_to_mat_cost = handoff.cost;
    handoff_records.emplace_back(i, record);
    const bool direct = cfg.vec_to_mat_register_producer;
    if (!shared && (direct || (handoff.split && handoff.execution != input.current_layout))) {
      query.opcode = direct ? "vec-to-mat-register-producer" : "vec-to-mat-repack";
      query.family = OperationCostFamily::Repack;
      query.recipe = direct ? OperationCostRecipe::RegisterProducer : OperationCostRecipe::Repack;
      query.owner = direct ? OperationCostOwner::RegisterProducer : OperationCostOwner::PrivateInput;
      query.outputs = std::move(query.inputs);
      query.inputs = {DescribeOperand(input, tile_for(input), input.current_layout)};
      const double cycles = handoff.split ? handoff.cost.repack_cycles + handoff.cost.baseline_cycles +
                                                handoff.cost.producer_cycles
                                          : handoff.cost.RouteCycles();
      RecordDiagnostic(instance, op.op_id, i, std::nullopt, slot, std::move(query), cycles, 0.0, scope);
    }
  }
  if (instance.cost_model.use_comparable_operation_costs) {
    auto& diagnostics = instance.operation_cost_diagnostics;
    const auto* first =
        core_records.empty() ? nullptr : ComparableComponent(diagnostics[core_records.front()]);
    // A direct writer can replace this instruction. Its matched native
    // price alone cannot establish a comparison with the fused route.
    const bool comparable =
        first && core_records.size() == op.configs.size() && !fused_cores.count(op.op_id) &&
        std::all_of(core_records.begin(), core_records.end(), [&](size_t index) {
          const auto* peer = ComparableComponent(diagnostics[index]);
          return peer && peer->evidence.comparison_basis == first->evidence.comparison_basis;
        });
    if (comparable) {
      for (const auto index : core_records) {
        auto& record = diagnostics[index];
        auto& cfg = op.configs[*record.config_index];
        const auto& estimate = *record.attempt.estimate;
        // Replace only the core, preserving private adapters at their
        // operation and invocation scopes.
        cfg.op_cost_cycles += estimate.cycles - record.legacy_cycles;
        cfg.issue_cycles = estimate.issue_cycles.value_or(cfg.issue_cycles);
        record.active_cycles = estimate.cycles;
      }
    }
    if (!instance.cost_model.vec_to_mat_override && !instance.cost_model.vec_to_mat_force) {
      for (const auto& [i, index] : handoff_records) {
        auto& cfg = op.configs[i];
        const auto& handoff = GetHandoff(*cfg.price_recipe_index);
        auto& record = diagnostics[index];
        const auto& ranking = record.attempt.ranking;
        // Only cycle differences can update a tied route. A split transfer
        // recorded on its own cannot absorb a producer delta.
        if (!cfg.vec_to_mat_register_producer || handoff.split || cfg.required_source_layout || !ranking ||
            ranking->units != backend::OperationRelativeRanking::Units::Cycles ||
            ranking->evidence.scope != OperationCostScope::WholeRoute ||
            ranking->evidence.comparison_basis.empty() ||
            record.query.producer_invocations != record.query.invocations ||
            !std::isfinite(ranking->difference)) {
          continue;
        }
        const bool has_common_baseline =
            std::any_of(handoff_records.begin(), handoff_records.end(), [&](const auto& peer_entry) {
              const auto& peer_cfg = op.configs[peer_entry.first];
              const auto& peer = GetHandoff(*peer_cfg.price_recipe_index);
              return !peer_cfg.vec_to_mat_register_producer && peer.execution == handoff.execution &&
                     peer.split == handoff.split && peer_cfg.input_layouts == cfg.input_layouts &&
                     peer_cfg.output_layout == cfg.output_layout &&
                     peer_cfg.op_cost_cycles == cfg.op_cost_cycles &&
                     peer_cfg.issue_cycles == cfg.issue_cycles;
            });
        const double adjusted = cfg.op_cost_cycles + ranking->difference;
        const double adjusted_route = handoff.cost.RouteCycles() + ranking->difference;
        if (has_common_baseline && std::isfinite(adjusted) && adjusted >= cfg.issue_cycles &&
            std::isfinite(adjusted_route) && adjusted_route >= 0.0) {
          cfg.op_cost_cycles = adjusted;
          record.active_cycles += ranking->difference;
        }
      }
    }
  }
  for (auto& cfg : op.configs) cfg.price_recipe_index.reset();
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
  CustomConversionCostMap active;
  for (const auto& key : instance.value_order) {
    const auto pairs = used_pairs.find(key);
    if (pairs == used_pairs.end()) continue;
    const auto& value = instance.values.at(key);
    const auto tile = tiles_.find(key);
    const auto invocations = OnChipConversionInvocations(value, op_by_id);
    std::map<LayoutPair, size_t> record_indices;
    for (const auto& pair : pairs->second) {
      auto query = ConversionQuery(value, tile != tiles_.end() ? tile->second : nullptr, pair,
                                   OperationCostOwner::SharedConversion, invocations);
      const auto cycles = instance.EstimateConversionCost(value, pair.first, pair.second);
      record_indices.emplace(
          pair, RecordDiagnostic(instance, key, std::nullopt, pair, std::nullopt, std::move(query), cycles));
    }
    if (!instance.cost_model.use_comparable_operation_costs) continue;
    for (const auto& [pair, index] : record_indices) {
      auto& record = instance.operation_cost_diagnostics[index];
      const auto* estimate = ComparableComponent(record);
      if (!estimate || record.query.family != OperationCostFamily::Transpose) continue;
      const auto reverse = record_indices.find({pair.second, pair.first});
      if (reverse == record_indices.end()) continue;
      const auto* peer = ComparableComponent(instance.operation_cost_diagnostics[reverse->second]);
      // Shared conversions have one base price and no separate issue charge.
      if (peer && estimate->evidence.comparison_basis == peer->evidence.comparison_basis &&
          estimate->issue_cycles.value_or(0.0) == 0.0 && peer->issue_cycles.value_or(0.0) == 0.0) {
        active[key].emplace(pair, estimate->cycles);
        record.active_cycles = estimate->cycles;
      }
    }
  }
  if (!active.empty()) {
    instance.frozen_conversion_costs = std::make_shared<const CustomConversionCostMap>(std::move(active));
  }
}

void OperationPriceExtraction::Freeze(LayoutProblemInstance& instance) const {
  std::unordered_map<std::string, const OperationNode*> op_by_id;
  std::unordered_set<std::string> fused_cores;
  for (const auto& op : instance.operations) {
    op_by_id.emplace(op.op_id, &op);
    for (const auto& cfg : op.configs) {
      if (!cfg.vec_to_mat_register_producer || !cfg.vec_to_mat_source) continue;
      const auto& input = instance.values.at(op.inputs[*cfg.vec_to_mat_source]);
      if (input.producer_op_id) fused_cores.insert(*input.producer_op_id);
    }
  }
  for (auto& op : instance.operations) FreezeOperator(instance, op, op_by_id, fused_cores);
  FreezeConversions(instance, op_by_id);
}

void OperationPriceExtraction::RecordSharedNativeProducer(LayoutProblemInstance& instance,
                                                          const OperationNode& op,
                                                          size_t config_index) const {
  const auto core = cores_.find(op.op_id);
  auto query = core == cores_.end() ? OperationCostQuery{} : CoreQuery(core->second.call, op.invocations);
  // A fused helper owns several VMI operations. It needs its own matching
  // estimate rather than the profile for the native tile instruction.
  query.opcode = "vec-to-mat-shared-register:" + op.op_name;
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
  for (auto& op : instance.operations) {
    const auto& value = instance.values.at(op.output);
    for (size_t i = 0; i < op.configs.size(); ++i) {
      auto& cfg = op.configs[i];
      if (value.shared_vec_to_mat_readers &&
          cfg.vec_to_mat_price_source == VecToMatPriceSource::SamePitchNativeEstimate) {
        // Equal-multiplicity direct writers carry the price of the single
        // equivalent materialized repack, using the frozen conversion prices.
        cfg.op_cost_cycles += instance.EstimateConversionCost(value, value.current_layout, cfg.output_layout);
        if (pricing) pricing->RecordSharedNativeProducer(instance, op, i);
      }
      INTERNAL_CHECK(!cfg.price_recipe_index) << "Unreleased price recipe for '" << op.op_id << "'";
      CHECK(std::isfinite(cfg.op_cost_cycles) && std::isfinite(cfg.issue_cycles) && cfg.issue_cycles >= 0.0 &&
            cfg.issue_cycles <= cfg.op_cost_cycles)
          << "Invalid modeled price for '" << op.op_id << "': " << cfg.op_cost_cycles << " cycles including "
          << cfg.issue_cycles << " issue cycles";
    }
  }
}

}  // namespace pypto::ir::auto_layout::detail
