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
#include "pypto/backend/common/buffer_conversion_recipes.h"
#include "pypto/backend/common/buffer_elementwise_recipes.h"
#include "pypto/core/error.h"
#include "pypto/ir/cast_saturation.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/type_inference.h"
#include "src/backend/ascend/ordinary_column_broadcast.h"
#include "src/backend/ascend/pto_ops_internal.h"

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
using ir::TypePtr;
using ir::VarPtr;
using Kwargs = std::vector<std::pair<std::string, std::any>>;

constexpr ir::Projection kMatrix{ir::Index::Row, ir::Index::Column};
constexpr ir::Projection kBroadcastRow{ir::Index::Zero, ir::Index::Column};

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

std::optional<Kwargs> CastRegisterAttributes(const CallPtr& call, DataType source, DataType destination) {
  const auto mode = call->GetKwarg<int>("mode", -1);
  if (mode < 0 || static_cast<size_t>(mode) >= pto_ops_detail::round_modes.size()) return std::nullopt;
  const auto& round = pto_ops_detail::round_modes[mode];
  Kwargs attrs{{"dtype", destination}};
  if (source == DataType::FP16 && destination == DataType::FP32) {
    // Native cast16to32<void, EXPAND> ignores round and saturation settings.
    return attrs;
  }
  if (source != DataType::FP32 || destination != DataType::FP16 ||
      ir::GetEmittedSaturationMode(call) != static_cast<int>(ir::SaturationMode::kOff)) {
    return std::nullopt;
  }
  // Native CTRL saturation and VMI SAT differ for overflow, infinities and
  // NaNs. Only the non-saturating instruction has matching behavior.
  const char* normalized = nullptr;
  if (round == "NONE" || round == "RINT" || round == "CAST_RINT") normalized = "R";
  if (round == "ROUND") normalized = "A";
  if (round == "TRUNC") normalized = "Z";
  if (!normalized) return std::nullopt;
  attrs.emplace_back("rounding", std::string(normalized));
  attrs.emplace_back("saturate", false);
  return attrs;
}

class DirectWriter {
 public:
  DirectWriter(const Backend& backend, const char* arithmetic, ExprPtr scalar, bool negate_operand,
               const VecNzGeometry& geometry, const A5PointwiseTraversal& traversal,
               const std::vector<std::optional<ir::Projection>>& projections,
               const std::vector<TypePtr>& inputs, const TileTypePtr& destination, const Span& span,
               const Kwargs& arithmetic_attrs)
      : backend_(backend),
        arithmetic_(arithmetic),
        scalar_(std::move(scalar)),
        negate_operand_(negate_operand),
        geometry_(geometry),
        traversal_(traversal),
        projections_(projections),
        arithmetic_attrs_(arithmetic_attrs),
        span_(span),
        dtype_(destination->dtype_),
        source_dtype_(As<TileType>(inputs.front())->dtype_),
        lanes_(static_cast<int>(traversal_.chunk_columns)) {
    // Reuse canonical types so implicit input views stay absent and the NZ pitch stays explicit.
    constexpr std::array names{"lhs", "rhs"};
    formals_.reserve(inputs.size() + 1);
    for (size_t slot = 0; slot < inputs.size(); ++slot) {
      formals_.push_back(
          std::make_shared<ir::Var>(projections_[slot] ? names[slot] : "scalar", inputs[slot], span));
    }
    formals_.push_back(std::make_shared<ir::Var>("destination", destination, span));
  }

  FunctionPtr Build() {
    std::vector<StmtPtr> scope;
    if (negate_operand_) {
      // TSUBS uses vadds with the typed negated scalar.
      const auto negated = ir::MakeNeg(formals_[1], span_);
      negated_operand_ = std::make_shared<ir::Var>("negated_scalar", negated->GetType(), span_);
      scope.push_back(std::make_shared<ir::AssignStmt>(negated_operand_, negated, span_));
    }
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
      const auto index_dtype = source_dtype_.GetByte() == 4 ? DataType::UINT32 : DataType::UINT16;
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
    std::vector<ExprPtr> ordered(projections_.size());
    constexpr std::array names{"lhs_value", "rhs_value"};
    for (size_t slot = 0; slot < ordered.size(); ++slot) {
      // The projection determines the load's address and where it runs.
      // Keep the loaded operands in call order, including row minus matrix.
      if (!projections_[slot]) {
        ordered[slot] = negated_operand_ ? negated_operand_ : formals_[slot];
      } else if (projections_[slot] == ir::kRowCoefficient) {
        const auto lanes = indices ? static_cast<int>(traversal_.tail_columns) : lanes_;
        const auto scalar = Bind(body, "coefficient", "reg.load", {formals_[slot], row}, {{"lanes", 1}});
        ordered[slot] =
            Bind(body, names[slot], "reg.broadcast", {scalar}, {{"lanes", lanes}, {"dtype", dtype_}});
      } else if (projections_[slot] == kBroadcastRow) {
        ordered[slot] = Load(chunk, names[slot], formals_[slot], column, mask, indices);
      } else {
        ordered[slot] = Load(body, names[slot], formals_[slot], input_offset, mask, indices);
      }
    }
    auto computed = ordered.front();
    if (arithmetic_) {
      if (scalar_) ordered.push_back(scalar_);
      // Widen the bounded FP16 result without a convert mask. A widening
      // mask would select a VMI source layout incompatible with tail gathers.
      if (source_dtype_.GetByte() >= dtype_.GetByte()) ordered.push_back(mask);
      computed = Bind(body, "computed", arithmetic_, ordered, arithmetic_attrs_);
    }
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
  const ExprPtr scalar_;
  const bool negate_operand_;
  const VecNzGeometry& geometry_;
  const A5PointwiseTraversal& traversal_;
  const std::vector<std::optional<ir::Projection>>& projections_;
  const Kwargs& arithmetic_attrs_;
  Span span_;
  DataType dtype_;
  DataType source_dtype_;
  int lanes_;
  std::vector<VarPtr> formals_;
  VarPtr negated_operand_;
  bool supported_ = true;
};

FunctionPtr BuildDirectWriter(const Backend& backend, const char* arithmetic, ExprPtr scalar,
                              bool negate_operand, const VecNzGeometry& geometry,
                              const A5PointwiseTraversal& traversal,
                              const std::vector<std::optional<ir::Projection>>& projections,
                              const std::vector<TypePtr>& inputs, const TileTypePtr& destination,
                              const Span& span, const Kwargs& arithmetic_attrs = {}) {
  constexpr auto kMaxTripCount = std::numeric_limits<int16_t>::max();
  // With complete panels, the chunk bases are 32-byte aligned. Every full
  // load stays in one logical row; the tail gathers only [0, tail_columns).
  // Each active store block lands at the same row of one occupied panel
  // because the store stride is exactly the checked physical panel pitch.
  if (inputs.empty() || inputs.size() > 2 || projections.size() != inputs.size() ||
      !geometry.FitsRegisterStoreFields() || traversal.rows > kMaxTripCount ||
      traversal.full_chunks > kMaxTripCount ||
      (traversal.tail_columns != 0 && destination->dtype_.GetByte() < 2) ||
      backend.CheckTypeSupport(destination, true).status != OpSupportStatus::Supported) {
    return nullptr;
  }
  try {
    return DirectWriter(backend, arithmetic, std::move(scalar), negate_operand, geometry, traversal,
                        projections, inputs, destination, span, arithmetic_attrs)
        .Build();
  } catch (const ValueError&) {
    return nullptr;
  } catch (const TypeError&) {
    return nullptr;
  }
}

}  // namespace

bool IsDenseRowCoefficient(const TileTypePtr& tile) {
  if (!tile || tile->memory_space_ != ir::MemorySpace::Vec || tile->memref_ || tile->shape_.size() != 2 ||
      !ir::IsConstValue(tile->shape_[1], 1)) {
    return false;
  }
  const auto view = ir::tile_view_semantics::GetEffectiveTileView(*tile);
  return view.blayout == ir::TileLayout::col_major && view.slayout == ir::TileLayout::none_box &&
         view.compact == ir::CompactMode::null && view.pad == ir::PadValue::null && view.stride.empty() &&
         !view.start_offset;
}

std::optional<layout::Work> DescribeA5RegisterNzCopy(const Backend& backend, const TileTypePtr& source,
                                                     const TileTypePtr& destination,
                                                     const VecNzGeometry& geometry, const Span& span,
                                                     const A5VectorRates& rates) {
  if (!backend.GetExtension<AscendRegSpec>() || !FullDenseVec(source)) return std::nullopt;
  const auto traversal = MakeA5PointwiseTraversal(geometry);
  const std::vector<std::optional<ir::Projection>> projections{kMatrix};
  const auto price = PriceA5Vector(CountA5DirectPointwise(geometry, traversal, projections, false), rates);
  if (!price) return std::nullopt;
  const auto writer = BuildDirectWriter(backend, nullptr, nullptr, false, geometry, traversal, projections,
                                        {source}, destination, span);
  if (!writer) return std::nullopt;
  return layout::Work{layout::WorkKind::Repack, {}, {}, {}, layout::Lowering::Explicit, price, writer};
}

std::optional<layout::OperationDescription> DescribeA5Pointwise(const Backend& backend, const CallPtr& call,
                                                                const TileTypePtr& result,
                                                                const layout::OperationFacts& facts,
                                                                const A5LayoutPricing& pricing,
                                                                bool defines_valid_result) {
  if (!backend.GetExtension<AscendRegSpec>() || !facts.access || !facts.output || !facts.output->fresh ||
      facts.context.split_axis || facts.context.has_split_aiv || !FullDenseVec(result)) {
    return std::nullopt;
  }
  const auto* access = std::get_if<ir::PointwiseSiteAccess>(&*facts.access);
  if (!access) return std::nullopt;
  const bool exact_exp =
      !access->scalar_op && ir::IsOp(call, "tile.exp") && call->kwargs_.empty() && call->attrs_.empty();
  const bool exact_cast = !access->scalar_op && ir::IsOp(call, "tile.cast");
  if (!access->scalar_op && !exact_exp && !exact_cast) return std::nullopt;
  // A scalar slot has no projection and must contain a scalar, not a
  // workspace Tile. The resolved access comes from the registered schema.
  const auto scalar_type =
      call->args_.size() == 2 && call->args_[1] && access->inputs.size() == 2 && !access->inputs[1]
          ? As<ir::ScalarType>(call->args_[1]->GetType())
          : nullptr;
  const auto* instruction = access->scalar_op ? FindColumnInstruction(*access->scalar_op) : nullptr;
  const bool subs = scalar_type && access->scalar_op == ir::ObjectKind::Sub;
  const auto dtype = result->dtype_;
  const char* arithmetic = nullptr;
  ExprPtr scalar;
  Kwargs arithmetic_attrs;
  auto source_dtype = dtype;
  // The native 64-bit kernels decompose arithmetic. A5's register ABS
  // and MULS must also support the exact dtype used by TABS and TNEG.
  if (dtype.GetByte() > 4) return std::nullopt;
  if (exact_cast) {
    if (call->args_.size() != 1 || !call->attrs_.empty()) return std::nullopt;
    const auto source = As<TileType>(call->args_.front()->GetType());
    if (!source) return std::nullopt;
    source_dtype = source->dtype_;
    const auto attrs = CastRegisterAttributes(call, source_dtype, dtype);
    if (!attrs) return std::nullopt;
    arithmetic_attrs = *attrs;
    arithmetic = "reg.convert";
  } else if (exact_exp) {
    // Default TEXP dispatches to masked vexp. Precision modes are distinct
    // arithmetic and never enter this replacement.
    arithmetic = "reg.exp";
  } else if (scalar_type) {
    if (*access->scalar_op == ir::ObjectKind::Mul) {
      arithmetic = "reg.muls";
    } else if (*access->scalar_op == ir::ObjectKind::Add || subs) {
      arithmetic = "reg.adds";
    } else {
      return std::nullopt;
    }
  } else if (instruction) {
    arithmetic = instruction->register_op;
  } else if (*access->scalar_op == ir::ObjectKind::Abs) {
    arithmetic = "reg.abs";
  } else if (*access->scalar_op == ir::ObjectKind::Neg) {
    // TNEG is TMULS(-1), including for floating-point types.
    if (dtype.IsFloat()) {
      scalar = std::make_shared<ir::ConstFloat>(-1.0, dtype, call->span_);
    } else if (dtype.IsSignedInt()) {
      scalar = std::make_shared<ir::ConstInt>(-1, dtype, call->span_);
    } else {
      return std::nullopt;
    }
    arithmetic = "reg.muls";
  } else {
    return std::nullopt;
  }
  const size_t arity = (instruction || scalar_type) ? 2 : 1;
  if (facts.inputs.size() != arity || call->args_.size() != arity || access->inputs.size() != arity) {
    return std::nullopt;
  }
  bool runtime_scalar = false;
  std::vector<TypePtr> inputs;
  std::vector<layout::InputPort> ports;
  std::vector<size_t> disjoint_slots;
  bool broadcast = false;
  bool coefficient = false;
  for (size_t slot = 0; slot < arity; ++slot) {
    const auto& input = facts.inputs[slot];
    const auto& argument = call->args_[slot];
    const auto& projection = access->inputs[slot];
    if (scalar_type && slot == 1) {
      runtime_scalar = ir::AsVarLike(argument) != nullptr;
      // Literals remain inside the VF after binding. Addressed VF's scalar
      // capture ABI accepts f32 and integer element values, but no f16/bf16.
      if (scalar_type->dtype_ != dtype ||
          (!runtime_scalar && !As<ir::ConstInt>(argument) && !As<ir::ConstFloat>(argument)) ||
          (runtime_scalar && dtype != DataType::FP32 && !dtype.IsInt()) ||
          (subs && dtype != DataType::FP16 && dtype != DataType::FP32)) {
        return std::nullopt;
      }
      inputs.push_back(scalar_type);
      continue;
    }
    const auto tile = As<TileType>(argument->GetType());
    const bool row = instruction && !scalar_type && projection == kBroadcastRow;
    const bool column = instruction && !scalar_type && projection == ir::kRowCoefficient;
    if ((!row && !column && projection != kMatrix) ||
        !(column ? IsDenseRowCoefficient(tile) : FullDenseVec(tile)) || tile->dtype_ != source_dtype ||
        input.initialization != layout::OperandInitialization::Defined || !input.tensor ||
        !input.tensor->fresh) {
      return std::nullopt;
    }
    broadcast |= row;
    coefficient |= column;
    inputs.push_back(tile);
    ports.push_back({input.tensor->declared, true, std::nullopt});
    disjoint_slots.push_back(slot);
  }
  const auto plain_type = MakeVecNzTile(result, ir::CompactMode::null);
  const auto plain = GetVecNzGeometry(plain_type);
  if (!plain) return std::nullopt;
  const auto lanes = kA5VectorRegisterBytes / std::max(source_dtype.GetByte(), dtype.GetByte());
  const auto traversal = MakeA5PointwiseTraversal(*plain, lanes);
  const bool widening = source_dtype.GetByte() < dtype.GetByte();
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
  if (!instruction && !ordinary_legal) return std::nullopt;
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
      auto counts = exact_cast                    ? CountA5CastArithmetic(traversal, widening)
                    : coefficient                 ? CountA5RowArithmetic(traversal, *plain)
                    : !instruction || scalar_type ? CountA5UnaryArithmetic(traversal)
                    : broadcast                   ? CountA5ColumnArithmetic(traversal)
                                                  : CountA5BinaryArithmetic(traversal);
      // The typed scalar and its negation are invariant across native chunks.
      counts.scalar_operations = subs && runtime_scalar;
      ordinary_price = PriceA5Vector(counts, pricing.vector);
    }
  }

  const layout::ResultStorage storage{plain->logical_bytes, false};
  const layout::Work original{layout::WorkKind::Pointwise,    std::nullopt,  std::nullopt, access->scalar_op,
                              layout::Lowering::KeepOriginal, ordinary_price};
  layout::OperationDescription description;
  if (ordinary_legal) {
    const auto row_group = coefficient ? GetA5PackedRowGroupSize(*plain) : 0;
    const bool bounded_loads =
        exact_cast && !widening && traversal.rows > 1
            ? plain->columns % (2 * lanes) == 0
            : traversal.tail_columns == 0 || (row_group && traversal.rows % row_group == 0);
    description.ordinary = {storage, ordered ? layout::FixedSiteMemory{} : layout::kNoExtraWorkspace,
                            defines_valid_result};
    description.offers.push_back(
        {ports,
         facts.output->declared,
         {{original}, storage, std::move(ordinary_temps), ordinary_supported && bounded_loads},
         true,
         {}});
  }

  // A full source load keeps its native 32-byte alignment on every
  // logical row, even when the destination panel has fewer lanes.
  if ((exact_cast && traversal.full_chunks != 0 &&
       plain->columns % (kA5NzBlockBytes / source_dtype.GetByte()) != 0) ||
      !ordinary_price || !facts.context.addressed_vf ||
      (facts.context.function_type != ir::FunctionType::InCore &&
       facts.context.function_type != ir::FunctionType::AIV)) {
    return description;
  }
  if (facts.context.buffer_may_select && SupportsAscendBufferIRSelection(&backend) && !ordered) {
    // The ordered path includes tile.col_expand, which has no Buffer recipe.
    // For fused arithmetic, preserve prospective Buffer selection if the
    // actual matrix-first native form has a supported Buffer recipe.
    if (exact_cast) {
      const auto* recipe = FindLogicalBufferConversionRecipe(native->op_->name_);
      if (recipe && SupportsLogicalBufferConversion(*recipe, native)) return description;
    } else if (broadcast || coefficient) {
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
    auto counts = CountA5DirectPointwise(geometry, traversal, access->inputs);
    counts.scalar_operations = subs && runtime_scalar;
    if (exact_cast) {
      counts.lane_rearrangements = widening ? counts.gathers : counts.block_stores;
      // VMI has separate load/convert and store predicates at the two
      // element widths. Widening shares a full source predicate and needs
      // an additional bounded source predicate for a gather tail.
      counts.predicates =
          widening ? counts.predicates + 1 + (traversal.tail_columns != 0) : 2 * counts.predicates;
    }
    const auto direct_price = PriceA5Vector(counts, pricing.vector);
    if (!direct_price) return;
    const auto writer = BuildDirectWriter(backend, arithmetic, scalar, subs, geometry, traversal,
                                          access->inputs, inputs, type, call->span_, arithmetic_attrs);
    if (!writer) return;
    layout::Work action{layout::WorkKind::Pointwise, std::nullopt, std::nullopt, access->scalar_op,
                        layout::Lowering::Explicit,  direct_price, writer};
    if (exact_exp || exact_cast) action.original_call = call;
    description.offers.push_back(
        {ports,
         geometry.representation,
         {{std::move(action)}, {geometry.storage_bytes, false}, std::vector<layout::Temporary>{}, true},
         false,
         disjoint_slots});
  };
  add_direct(plain_type, *plain);
  const auto padded_type = MakeVecNzTile(result, ir::CompactMode::row_plus_one);
  if (const auto padded = GetVecNzGeometry(padded_type)) add_direct(padded_type, *padded);
  return description;
}

}  // namespace pypto::backend
