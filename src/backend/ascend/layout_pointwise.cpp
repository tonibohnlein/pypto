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
#include "pypto/backend/common/buffer_elementwise_recipes.h"
#include "pypto/core/error.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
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

bool SupportsRegisterArithmetic(const Backend& backend, const ColumnInstruction& instruction, DataType dtype,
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

class DirectWriter {
 public:
  DirectWriter(const Backend& backend, const char* arithmetic, const VecNzGeometry& geometry,
               const A5PointwiseTraversal& traversal, const std::vector<bool>& broadcast_rows,
               const std::vector<TileTypePtr>& inputs, const TileTypePtr& destination, const Span& span)
      : backend_(backend),
        arithmetic_(arithmetic),
        geometry_(geometry),
        traversal_(traversal),
        broadcast_rows_(broadcast_rows),
        span_(span),
        dtype_(destination->dtype_),
        lanes_(kA5VectorRegisterBytes / dtype_.GetByte()) {
    // Reuse canonical types so implicit input views stay absent and the NZ pitch stays explicit.
    constexpr std::array names{"lhs", "rhs"};
    formals_.reserve(inputs.size() + 1);
    for (size_t slot = 0; slot < inputs.size(); ++slot) {
      formals_.push_back(std::make_shared<ir::Var>(names[slot], inputs[slot], span));
    }
    formals_.push_back(std::make_shared<ir::Var>("destination", destination, span));
  }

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
    std::vector directions(formals_.size(), ir::ParamDirection::In);
    directions.back() = ir::ParamDirection::InOut;
    return std::make_shared<ir::Function>("nz_writer", std::move(formals_), std::move(directions),
                                          std::vector{ret->value_[0]->GetType()}, body, span_,
                                          ir::FunctionType::VF);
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
    const auto row = Index("row");
    std::vector<StmtPtr> body;
    const auto input_offset =
        ir::MakeAdd(ir::MakeMul(row, Constant(geometry_.columns), span_), column, span_);
    std::vector<ExprPtr> ordered(broadcast_rows_.size());
    constexpr std::array names{"lhs_value", "rhs_value"};
    for (size_t slot = 0; slot < ordered.size(); ++slot) {
      // The projection determines the load's address and where it runs.
      // Keep the loaded operands in call order, including row minus matrix.
      if (broadcast_rows_[slot]) {
        ordered[slot] = Load(chunk, names[slot], formals_[slot], column, mask, indices);
      } else {
        ordered[slot] = Load(body, names[slot], formals_[slot], input_offset, mask, indices);
      }
    }
    const auto computed =
        arithmetic_ ? Bind(body, "computed", arithmetic_, {ordered[0], ordered[1], mask}) : ordered.front();
    const auto output_offset = ir::MakeAdd(ir::MakeMul(row, Constant(geometry_.panel_columns), span_),
                                           ir::MakeMul(column, Constant(geometry_.panel_rows), span_), span_);
    // The register emitter requires a named SSA version for a store. The
    // write is observable through the captured destination itself.
    Bind(body, "written", "reg.store", {formals_.back(), output_offset, computed, mask},
         {{"block_stride", static_cast<int>(geometry_.panel_rows)}});
    chunk.push_back(Loop(row, traversal_.rows, std::move(body)));
  }

  const Backend& backend_;
  const char* arithmetic_;  ///< Null for an element-preserving copy.
  const VecNzGeometry& geometry_;
  const A5PointwiseTraversal& traversal_;
  const std::vector<bool>& broadcast_rows_;
  Span span_;
  DataType dtype_;
  int lanes_;
  std::vector<VarPtr> formals_;
  bool supported_ = true;
};

FunctionPtr BuildDirectWriter(const Backend& backend, const char* arithmetic, const VecNzGeometry& geometry,
                              const A5PointwiseTraversal& traversal, const std::vector<bool>& broadcast_rows,
                              const std::vector<TileTypePtr>& inputs, const TileTypePtr& destination,
                              const Span& span) {
  constexpr auto kMaxTripCount = std::numeric_limits<int16_t>::max();
  // With complete panels, the chunk bases are 32-byte aligned. Every full
  // load stays in one logical row; the tail gathers only [0, tail_columns).
  // Each active store block lands at the same row of one occupied panel
  // because the store stride is exactly the checked physical panel pitch.
  if (inputs.size() != (arithmetic ? 2 : 1) || broadcast_rows.size() != inputs.size() ||
      !geometry.FitsRegisterStoreFields() || traversal.rows > kMaxTripCount ||
      traversal.full_chunks > kMaxTripCount ||
      (traversal.tail_columns != 0 && destination->dtype_.GetByte() < 2) ||
      backend.CheckTypeSupport(destination, true).status != OpSupportStatus::Supported) {
    return nullptr;
  }
  try {
    return DirectWriter(backend, arithmetic, geometry, traversal, broadcast_rows, inputs, destination, span)
        .Build();
  } catch (const ValueError&) {
    return nullptr;
  } catch (const TypeError&) {
    return nullptr;
  }
}

}  // namespace

std::optional<layout::Work> DescribeA5RegisterNzCopy(const Backend& backend, const TileTypePtr& source,
                                                     const TileTypePtr& destination,
                                                     const VecNzGeometry& geometry, const Span& span,
                                                     const A5VectorRates& rates) {
  if (!backend.GetExtension<AscendRegSpec>() || !FullDenseVec(source)) return std::nullopt;
  const auto traversal = MakeA5PointwiseTraversal(geometry);
  const std::vector<bool> broadcast_rows{false};
  const auto price = PriceA5Vector(CountA5DirectPointwise(geometry, traversal, broadcast_rows, false), rates);
  if (!price) return std::nullopt;
  const auto writer =
      BuildDirectWriter(backend, nullptr, geometry, traversal, broadcast_rows, {source}, destination, span);
  if (!writer) return std::nullopt;
  return layout::Work{layout::WorkKind::Repack, {}, {}, {}, layout::Lowering::Explicit, price, writer};
}

std::optional<layout::OperationDescription> DescribeA5BinaryPointwise(
    const Backend& backend, const CallPtr& call, const TileTypePtr& result,
    const layout::OperationFacts& facts, const A5LayoutPricing& pricing, bool defines_valid_result) {
  if (!backend.GetExtension<AscendRegSpec>() || !facts.access || !facts.output || !facts.output->fresh ||
      facts.context.split_axis || facts.context.has_split_aiv || facts.inputs.size() != 2 ||
      facts.inputs[0].initialization != layout::OperandInitialization::Defined ||
      facts.inputs[1].initialization != layout::OperandInitialization::Defined || !facts.inputs[0].tensor ||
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
  constexpr Projection kBroadcastRow{Index::Zero, Index::Column};
  std::vector<bool> broadcast_rows(2);
  for (size_t slot = 0; slot < broadcast_rows.size(); ++slot) {
    broadcast_rows[slot] = access->inputs[slot] == kBroadcastRow;
    if (!broadcast_rows[slot] && access->inputs[slot] != kMatrix) return std::nullopt;
  }
  const bool broadcast = broadcast_rows[0] || broadcast_rows[1];

  const std::vector inputs{As<TileType>(call->args_[0]->GetType()), As<TileType>(call->args_[1]->GetType())};
  // The audited native kernels decompose 64-bit arithmetic into multiple
  // instructions. The one-instruction price and register substitute do not apply.
  if (result->dtype_.GetByte() > 4 || !FullDenseVec(inputs[0]) || !FullDenseVec(inputs[1]) ||
      result->dtype_ != inputs[0]->dtype_ || result->dtype_ != inputs[1]->dtype_) {
    return std::nullopt;
  }
  const auto plain_type = MakeVecNzTile(result, ir::CompactMode::null);
  const auto plain = GetVecNzGeometry(plain_type);
  if (!plain) return std::nullopt;
  const auto traversal = MakeA5PointwiseTraversal(*plain);
  const bool implicit = broadcast && !ir::IsOp(call, instruction->fused_op);
  const auto ordinary_binding = implicit ? DescribeOrdinaryColumnBroadcast(*call, result) : std::nullopt;
  if (implicit && !ordinary_binding) return std::nullopt;
  const bool ordered = ordinary_binding && !ordinary_binding->fused_op;
  auto native = call;
  if (ordinary_binding && ordinary_binding->fused_op) {
    const auto row = ordinary_binding->row_operand;
    native =
        std::make_shared<ir::Call>(ir::OpRegistry::GetInstance().GetOp(ordinary_binding->fused_op),
                                   std::vector{call->args_[1 - row], call->args_[row]}, result, call->span_);
  }
  const bool ordinary_legal = backend.CheckOpSupport(native).status == OpSupportStatus::Supported;
  const auto chunks = traversal.full_chunks + (traversal.tail_columns != 0);
  const bool ordinary_supported = ordinary_legal && traversal.rows <= std::numeric_limits<uint16_t>::max() &&
                                  chunks <= std::numeric_limits<uint16_t>::max();
  std::optional<layout::Estimate> ordinary_price;
  std::vector<layout::Temporary> ordinary_temps;
  if (ordered) ordinary_temps.push_back({ir::MemorySpace::Vec, plain->logical_bytes, 0, 0, std::nullopt});
  if (ordinary_supported) {
    if (ordered) {
      ordinary_price = PriceA5OrderedColumn(traversal, pricing.vector);
    } else {
      const auto counts = broadcast ? CountA5ColumnArithmetic(traversal) : CountA5BinaryArithmetic(traversal);
      ordinary_price = PriceA5Vector(counts, pricing.vector);
    }
  }

  const std::vector<layout::InputPort> ports{{facts.inputs[0].tensor->declared, true, std::nullopt},
                                             {facts.inputs[1].tensor->declared, true, std::nullopt}};
  const layout::ResultStorage storage{plain->logical_bytes, false};
  const layout::Work original{layout::WorkKind::Pointwise,    std::nullopt,  std::nullopt, access->scalar_op,
                              layout::Lowering::KeepOriginal, ordinary_price};
  layout::OperationDescription description;
  if (ordinary_legal) {
    description.ordinary = {storage, !ordered, defines_valid_result};
    description.offers.push_back(
        {ports,
         facts.output->declared,
         {{original}, storage, std::move(ordinary_temps), ordinary_supported && traversal.tail_columns == 0},
         true,
         {}});
  }

  if (!ordinary_price || !SupportsRegisterArithmetic(backend, *instruction, result->dtype_, call->span_) ||
      !facts.context.addressed_vf ||
      (facts.context.function_type != ir::FunctionType::InCore &&
       facts.context.function_type != ir::FunctionType::AIV)) {
    return description;
  }
  if (facts.context.buffer_may_select && SupportsAscendBufferIRSelection(&backend) && !ordered) {
    // The ordered path includes tile.col_expand, which has no Buffer recipe.
    // For fused arithmetic, preserve prospective Buffer selection if the
    // actual matrix-first native form has a supported Buffer recipe.
    if (broadcast) {
      const auto* recipe = FindLogicalBufferAxisRecipe(native->op_->name_);
      if (recipe && SupportsLogicalBufferAxis(*recipe, native)) return description;
    } else {
      const auto* recipe = FindLogicalBufferElementwiseRecipe(native->op_->name_);
      if (recipe && recipe->default_enabled && SupportsLogicalBufferElementwise(*recipe, native)) {
        return description;
      }
    }
  }
  const auto add_direct = [&](const TileTypePtr& type, const VecNzGeometry& geometry) {
    const auto direct_price =
        PriceA5Vector(CountA5DirectPointwise(geometry, traversal, broadcast_rows), pricing.vector);
    if (!direct_price) return;
    const auto writer = BuildDirectWriter(backend, instruction->register_op, geometry, traversal,
                                          broadcast_rows, inputs, type, call->span_);
    if (!writer) return;
    layout::Work action{layout::WorkKind::Pointwise, std::nullopt, std::nullopt, access->scalar_op,
                        layout::Lowering::Explicit,  direct_price, writer};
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
