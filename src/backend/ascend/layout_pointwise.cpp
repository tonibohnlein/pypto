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

#include "src/backend/ascend/layout_pointwise.h"

#include <any>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "pypto/backend/ascend/ascend_buffer_ir_spec.h"
#include "pypto/backend/ascend/ascend_reg_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/buffer_axis_recipes.h"
#include "pypto/core/error.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/type_inference.h"
#include "src/backend/ascend/ordinary_column_broadcast.h"

namespace pypto::backend {
namespace {

using ir::As;
using ir::CallPtr;
using ir::ExprPtr;
using ir::FunctionPtr;
using ir::Span;
using ir::StmtPtr;
using ir::TileType;
using ir::TileTypePtr;
using ir::VarPtr;
using Kwargs = std::vector<std::pair<std::string, std::any>>;

bool SupportsColumnArithmetic(const Backend& backend, const ColumnInstruction& instruction, DataType dtype,
                              const Span& span) {
  const auto lanes = kA5VectorRegisterBytes / dtype.GetByte();
  const auto type = std::make_shared<ir::RegType>(lanes, dtype, ir::RegKind::VecReg);
  if (backend.CheckTypeSupport(type, true).status != OpSupportStatus::Supported) return false;
  const auto value = std::make_shared<ir::Var>("value", type, span);
  try {
    const auto op = ir::OpRegistry::GetInstance().Create(instruction.register_op, {value, value}, span);
    return backend.CheckOpSupport(op).status == OpSupportStatus::Supported;
  } catch (const ValueError&) {
    return false;
  } catch (const TypeError&) {
    return false;
  }
}

bool FullDenseVec(const TileTypePtr& tile) {
  if (!tile || tile->memory_space_ != ir::MemorySpace::Vec || tile->memref_ || tile->shape_.size() != 2) {
    return false;
  }
  const auto view = ir::tile_view_semantics::GetEffectiveTileView(*tile);
  return view.blayout == ir::TileLayout::row_major && view.slayout == ir::TileLayout::none_box &&
         view.compact == ir::CompactMode::null && view.pad == ir::PadValue::null && view.stride.empty() &&
         (!view.start_offset || ir::IsConstValue(view.start_offset, 0)) &&
         ir::ValidExtentsEqual(view.valid_shape, tile->shape_);
}

VarPtr Formal(const std::string& name, const TileTypePtr& type, const Span& span) {
  auto descriptor = ir::MutableCopy(type);
  descriptor->tile_view_ = ir::tile_view_semantics::GetEffectiveTileView(*type);
  return std::make_shared<ir::Var>(name, std::move(descriptor), span);
}

class DirectWriter {
 public:
  DirectWriter(const Backend& backend, const ColumnInstruction& instruction, const VecNzGeometry& geometry,
               const A5ColumnTraversal& traversal, size_t scale_slot,
               const std::array<TileTypePtr, 2>& inputs, const TileTypePtr& destination, const Span& span)
      : backend_(backend),
        instruction_(instruction),
        geometry_(geometry),
        traversal_(traversal),
        scale_slot_(scale_slot),
        span_(span),
        dtype_(destination->dtype_),
        lanes_(kA5VectorRegisterBytes / dtype_.GetByte()),
        formals_{Formal("lhs", inputs[0], span), Formal("rhs", inputs[1], span),
                 Formal("destination", destination, span)} {}

  FunctionPtr Build() {
    std::vector<StmtPtr> scope;
    if (traversal_.full_chunks != 0) {
      const auto mask = Bind(scope, "full_mask", "reg.full_mask", {}, {{"lanes", lanes_}});
      const auto chunk = Index("chunk");
      std::vector<StmtPtr> chunks;
      const auto column = ir::MakeMul(chunk, Constant(lanes_), span_);
      EmitChunk(chunks, column, mask, nullptr);
      scope.push_back(Loop(chunk, traversal_.full_chunks, std::move(chunks)));
    }
    if (traversal_.tail_columns != 0) {
      const auto tail = static_cast<int>(traversal_.tail_columns);
      const auto index_dtype = dtype_.GetByte() == 4 ? DataType::UINT32 : DataType::UINT16;
      const auto zero = std::make_shared<ir::ConstInt>(0, index_dtype, span_);
      const auto mask = Bind(scope, "tail_mask", "reg.active_mask", {Constant(tail)}, {{"lanes", tail}});
      const auto indices =
          Bind(scope, "tail_indices", "reg.index_gen", {zero}, {{"lanes", tail}, {"dtype", index_dtype}});
      EmitChunk(scope, Constant(traversal_.full_chunks * lanes_), mask, indices);
    }
    if (!supported_) return nullptr;
    const auto scope_stmt = std::make_shared<ir::RegScopeStmt>(
        "", std::make_shared<ir::SeqStmts>(std::move(scope), span_), span_);
    const auto ret = std::make_shared<ir::ReturnStmt>(std::vector<ExprPtr>{formals_.back()}, span_);
    const auto body = std::make_shared<ir::SeqStmts>(std::vector<StmtPtr>{scope_stmt, ret}, span_);
    return std::make_shared<ir::Function>(
        "column_pointwise", std::move(formals_),
        std::vector{ir::ParamDirection::In, ir::ParamDirection::In, ir::ParamDirection::InOut},
        std::vector{ret->value_[0]->GetType()}, body, span_, ir::FunctionType::VF);
  }

 private:
  ExprPtr Constant(int64_t value) const { return ir::MakeIndexConst(value, span_); }

  VarPtr Index(const char* name) const {
    return std::make_shared<ir::Var>(name, std::make_shared<ir::ScalarType>(DataType::INDEX), span_);
  }

  StmtPtr Loop(const VarPtr& index, uint64_t trip_count, std::vector<StmtPtr> statements) const {
    const auto body =
        std::make_shared<ir::ControlFlowBody>(std::move(statements), std::vector<ExprPtr>{}, span_);
    return std::make_shared<ir::ForStmt>(index, Constant(0), Constant(static_cast<int64_t>(trip_count)),
                                         Constant(1), std::vector<ir::IterArgPtr>{}, body,
                                         std::vector<VarPtr>{}, span_, ir::ForKind::Sequential, Kwargs{},
                                         std::vector<std::string>{}, ir::HardwareLoopPolicy::Require);
  }

  VarPtr Bind(std::vector<StmtPtr>& statements, const char* name, const char* operation,
              const std::vector<ExprPtr>& args, const Kwargs& kwargs = {}) {
    const auto call = ir::OpRegistry::GetInstance().Create(operation, args, kwargs, span_);
    supported_ &= backend_.CheckOpSupport(call).status == OpSupportStatus::Supported &&
                  backend_.CheckTypeSupport(call->GetType(), true).status == OpSupportStatus::Supported;
    auto var = std::make_shared<ir::Var>(name, call->GetType(), span_);
    statements.push_back(std::make_shared<ir::AssignStmt>(var, call, span_));
    return var;
  }

  VarPtr Load(std::vector<StmtPtr>& statements, const char* name, const VarPtr& source, const ExprPtr& offset,
              const VarPtr& mask, const VarPtr& indices) {
    if (indices) return Bind(statements, name, "reg.gather", {source, indices, mask, offset});
    return Bind(statements, name, "reg.load", {source, offset}, {{"lanes", lanes_}});
  }

  void EmitChunk(std::vector<StmtPtr>& chunk, const ExprPtr& column, const VarPtr& mask,
                 const VarPtr& indices) {
    const auto scale = Load(chunk, "scale", formals_[scale_slot_], column, mask, indices);
    const auto row = Index("row");
    std::vector<StmtPtr> body;
    const auto input_offset =
        ir::MakeAdd(ir::MakeMul(row, Constant(geometry_.columns), span_), column, span_);
    const auto value = Load(body, "matrix", formals_[1 - scale_slot_], input_offset, mask, indices);
    std::array<ExprPtr, 2> ordered{value, value};
    ordered[scale_slot_] = scale;
    const auto computed = Bind(body, "computed", instruction_.register_op, {ordered[0], ordered[1], mask});
    const auto output_offset = ir::MakeAdd(ir::MakeMul(row, Constant(geometry_.panel_columns), span_),
                                           ir::MakeMul(column, Constant(geometry_.panel_rows), span_), span_);
    // The register emitter requires a named SSA version for a store. The
    // write is observable through the captured destination itself.
    Bind(body, "written", "reg.store", {formals_.back(), output_offset, computed, mask},
         {{"block_stride", static_cast<int>(geometry_.panel_rows)}});
    chunk.push_back(Loop(row, traversal_.rows, std::move(body)));
  }

  const Backend& backend_;
  const ColumnInstruction& instruction_;
  const VecNzGeometry& geometry_;
  const A5ColumnTraversal& traversal_;
  size_t scale_slot_;
  Span span_;
  DataType dtype_;
  int lanes_;
  std::vector<VarPtr> formals_;
  bool supported_ = true;
};

FunctionPtr BuildDirectWriter(const Backend& backend, const ColumnInstruction& instruction,
                              const VecNzGeometry& geometry, const A5ColumnTraversal& traversal,
                              size_t scale_slot, const std::array<TileTypePtr, 2>& inputs,
                              const TileTypePtr& destination, const Span& span) {
  constexpr auto kMaxTripCount = std::numeric_limits<int16_t>::max();
  // With complete panels, the chunk bases are 32-byte aligned. Every full
  // load stays in one logical row; the tail gathers only [0, tail_columns).
  // Each active store block lands at the same row of one occupied panel
  // because the store stride is exactly the checked physical panel pitch.
  if (!geometry.FitsRegisterStoreFields() || traversal.rows > kMaxTripCount ||
      traversal.full_chunks > kMaxTripCount ||
      (traversal.tail_columns != 0 && destination->dtype_.GetByte() < 2) ||
      backend.CheckTypeSupport(destination, true).status != OpSupportStatus::Supported) {
    return nullptr;
  }
  try {
    return DirectWriter(backend, instruction, geometry, traversal, scale_slot, inputs, destination, span)
        .Build();
  } catch (const ValueError&) {
    return nullptr;
  } catch (const TypeError&) {
    return nullptr;
  }
}

}  // namespace

std::optional<layout::OperationDescription> DescribeA5ColumnPointwise(const Backend& backend,
                                                                      const CallPtr& call,
                                                                      const TileTypePtr& result,
                                                                      const layout::OperationFacts& facts,
                                                                      const A5LayoutPricing& pricing) {
  if (!backend.GetExtension<AscendRegSpec>() || !facts.access || !facts.output || !facts.output->fresh ||
      facts.context.split_axis || facts.context.has_split_aiv || facts.inputs.size() != 2 ||
      !facts.inputs[0].initialized || !facts.inputs[1].initialized || !facts.inputs[0].tensor ||
      !facts.inputs[1].tensor || !facts.inputs[0].tensor->fresh || !facts.inputs[1].tensor->fresh ||
      !FullDenseVec(result)) {
    return std::nullopt;
  }
  using ir::Index;
  using ir::PointwiseSiteAccess;
  using ir::Projection;
  const auto* access = std::get_if<PointwiseSiteAccess>(&*facts.access);
  if (!access || !access->scalar_op || access->inputs.size() != 2) return std::nullopt;
  const auto* instruction = FindColumnInstruction(*access->scalar_op);
  if (!instruction) return std::nullopt;
  constexpr Projection kMatrix{Index::Row, Index::Column};
  constexpr Projection kScale{Index::Zero, Index::Column};
  const size_t scale_slot = access->inputs[0] == kScale ? 0 : 1;
  if (access->inputs[scale_slot] != kScale || access->inputs[1 - scale_slot] != kMatrix) return std::nullopt;

  const std::array inputs{As<TileType>(call->args_[0]->GetType()), As<TileType>(call->args_[1]->GetType())};
  if (!FullDenseVec(inputs[0]) || !FullDenseVec(inputs[1]) || result->dtype_ != inputs[0]->dtype_ ||
      result->dtype_ != inputs[1]->dtype_) {
    return std::nullopt;
  }
  const auto plain_type = MakeVecNzTile(result, ir::CompactMode::null);
  const auto plain = GetVecNzGeometry(plain_type);
  if (!plain) return std::nullopt;
  const auto traversal = MakeA5ColumnTraversal(*plain);
  const auto* entry = ir::LookupOpEntry(call->op_);
  const auto* semantics = entry && entry->GetLogicalAccess()
                              ? std::get_if<ir::PointwiseAccess>(&*entry->GetLogicalAccess())
                              : nullptr;
  if (!semantics) return std::nullopt;

  const bool implicit = semantics->indexing == ir::PointwiseIndexing::Broadcast;
  const auto ordinary_binding = implicit ? DescribeOrdinaryColumnBroadcast(*call, result) : std::nullopt;
  if (implicit && !ordinary_binding) return std::nullopt;
  const bool ordered = ordinary_binding && !ordinary_binding->fused_op;
  const bool ordinary_legal = backend.CheckOpSupport(call).status == OpSupportStatus::Supported;
  const bool ordinary_supported = ordinary_legal && traversal.tail_columns == 0 &&
                                  traversal.rows <= std::numeric_limits<uint16_t>::max() &&
                                  traversal.full_chunks <= std::numeric_limits<uint16_t>::max();
  std::optional<layout::Estimate> ordinary_price;
  std::vector<layout::Temporary> ordinary_temps;
  if (ordered) ordinary_temps.push_back({ir::MemorySpace::Vec, plain->logical_bytes, 0, 0, std::nullopt});
  if (ordinary_supported) {
    ordinary_price = ordered ? PriceA5OrderedColumn(traversal, pricing.vector)
                             : PriceA5Vector(CountA5ColumnArithmetic(traversal), pricing.vector);
  }

  const uint64_t elements = plain->rows * plain->columns;
  const std::vector<layout::InputPort> ports{{facts.inputs[0].tensor->declared, true, std::nullopt},
                                             {facts.inputs[1].tensor->declared, true, std::nullopt}};
  const layout::ResultStorage storage{plain->logical_bytes, false};
  const layout::Work original{
      layout::WorkKind::Pointwise,    elements,      0, 0, 0, std::nullopt, std::nullopt, access->scalar_op,
      layout::Lowering::KeepOriginal, ordinary_price};
  layout::OperationDescription description;
  if (ordinary_legal) {
    description.ordinary = {storage, !ordered, ordinary_supported};
    description.offers.push_back({ports,
                                  facts.output->declared,
                                  {{original}, storage, std::move(ordinary_temps), ordinary_supported},
                                  true,
                                  {}});
  }

  if (!SupportsColumnArithmetic(backend, *instruction, result->dtype_, call->span_) ||
      !facts.context.addressed_vf ||
      (facts.context.function_type != ir::FunctionType::InCore &&
       facts.context.function_type != ir::FunctionType::AIV)) {
    return description;
  }
  if (facts.context.buffer_may_select && SupportsAscendBufferIRSelection(&backend) && !ordered) {
    // The ordered path includes tile.col_expand, which has no Buffer recipe.
    // For fused arithmetic, preserve prospective Buffer selection if the
    // actual matrix-first native form has a supported Buffer recipe.
    auto native = call;
    if (implicit) {
      native = std::make_shared<ir::Call>(ir::OpRegistry::GetInstance().GetOp(instruction->fused_op),
                                          std::vector{call->args_[1 - scale_slot], call->args_[scale_slot]},
                                          result, call->span_);
    }
    const auto* recipe = FindLogicalBufferAxisRecipe(instruction->fused_op);
    if (recipe && SupportsLogicalBufferAxis(*recipe, native)) return description;
  }
  const auto add_direct = [&](const TileTypePtr& type, const VecNzGeometry& geometry) {
    const auto direct_price = PriceA5Vector(CountA5DirectColumn(geometry), pricing.vector);
    if (!direct_price) return;
    const auto writer =
        BuildDirectWriter(backend, *instruction, geometry, traversal, scale_slot, inputs, type, call->span_);
    if (!writer) return;
    layout::Work action{layout::WorkKind::Pointwise,
                        elements,
                        geometry.register_chunks,
                        geometry.logical_bytes / geometry.rows,
                        geometry.panel_step_bytes,
                        std::nullopt,
                        std::nullopt,
                        access->scalar_op,
                        layout::Lowering::Explicit,
                        direct_price,
                        writer};
    description.offers.push_back(
        {ports,
         geometry.representation,
         {{std::move(action)}, {geometry.storage_bytes, false}, std::vector<layout::Temporary>{}, true},
         false,
         {0, 1}});
  };
  add_direct(plain_type, *plain);
  const auto padded_type = MakeVecNzTile(result, ir::CompactMode::row_plus_one);
  if (const auto padded = GetVecNzGeometry(padded_type)) add_direct(padded_type, *padded);
  return description;
}

}  // namespace pypto::backend
