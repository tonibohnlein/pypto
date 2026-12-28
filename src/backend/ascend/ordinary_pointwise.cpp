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

#include "src/backend/ascend/ordinary_pointwise.h"

#include <algorithm>
#include <any>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "pypto/backend/ascend/ascend_buffer_ir_spec.h"
#include "pypto/backend/ascend/ascend_reg_spec.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/core/error.h"
#include "pypto/ir/cast_saturation.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/auto_name_utils.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type_inference.h"
#include "pypto/ir/verifier/property_verifier_registry.h"
#include "src/backend/ascend/ascend_layout_implementation.h"
#include "src/backend/ascend/ordinary_column_broadcast.h"
#include "src/backend/ascend/pto_ops_internal.h"
#include "src/ir/transforms/resolve_backend_op_layouts.h"
#include "src/ir/transforms/utils/layout/operation_evidence.h"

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
               const std::vector<std::optional<VecNzGeometry>>& nz_inputs, const std::vector<TypePtr>& inputs,
               const TileTypePtr& destination, const Span& span, const Kwargs& arithmetic_attrs,
               std::optional<DataType> transpose_index_dtype, A5MemoryIssues* accesses)
      : backend_(backend),
        arithmetic_(arithmetic),
        scalar_(std::move(scalar)),
        negate_operand_(negate_operand),
        geometry_(geometry),
        traversal_(traversal),
        projections_(projections),
        nz_inputs_(nz_inputs),
        arithmetic_attrs_(arithmetic_attrs),
        transpose_index_dtype_(transpose_index_dtype),
        span_(span),
        dtype_(destination->dtype_),
        source_dtype_(As<TileType>(inputs.front())->dtype_),
        lanes_(static_cast<int>(traversal_.chunk_columns)),
        accesses_(accesses) {
    // Reuse canonical types so implicit input views stay absent and the NZ pitch stays explicit.
    constexpr std::array names{"lhs", "rhs"};
    formals_.reserve(inputs.size() + 1);
    for (size_t slot = 0; slot < inputs.size(); ++slot) {
      formals_.push_back(
          std::make_shared<ir::Var>(projections_[slot] ? names[slot] : "scalar", inputs[slot], span));
    }
    formals_.push_back(std::make_shared<ir::Var>("destination", destination, span));
  }

  std::optional<A5VectorCounts> Check() {
    emit_ = false;
    (void)Chunks();
    return supported_ ? std::optional{work_} : std::nullopt;
  }

  FunctionPtr Build(const std::string& name) {
    auto scope = Chunks();
    if (!supported_) return nullptr;
    const auto scope_stmt = std::make_shared<ir::RegScopeStmt>(
        "", std::make_shared<ir::SeqStmts>(std::move(scope), span_), span_);
    const auto ret = std::make_shared<ir::ReturnStmt>(std::vector<ExprPtr>{formals_.back()}, span_);
    const auto body = std::make_shared<ir::SeqStmts>(std::vector<StmtPtr>{scope_stmt, ret}, span_);
    std::vector directions(formals_.size(), ir::ParamDirection::In);
    directions.back() = ir::ParamDirection::InOut;
    return std::make_shared<ir::Function>(name, std::move(formals_), std::move(directions),
                                          std::vector{ret->value_[0]->GetType()}, body, span_,
                                          ir::FunctionType::VF);
  }

 private:
  // The capability query type-checks the same register operations with
  // detached operands. Only the ordinary emitter constructs statements.
  std::vector<StmtPtr> Chunks() {
    std::vector<StmtPtr> scope;
    if (negate_operand_) {
      // TSUBS uses vadds with the typed negated scalar.
      const auto negated = ir::MakeNeg(formals_[1], span_);
      negated_operand_ = std::make_shared<ir::Var>("negated_scalar", negated->GetType(), span_);
      if (emit_) scope.push_back(std::make_shared<ir::AssignStmt>(negated_operand_, negated, span_));
    }
    const auto [full, tail_group] = traversal_.IssueGroups();
    if (full.repetitions != 0) {
      ++work_.predicates;
      work_.chunk_iterations += full.repetitions;
      const auto mask = Bind(scope, "full_mask", "reg.full_mask", {}, {{"lanes", lanes_}});
      const auto chunk = Index("chunk");
      std::vector<StmtPtr> chunks;
      const auto column = ir::MakeMul(chunk, Constant(lanes_), span_);
      EmitChunk(chunks, column, mask, nullptr, full);
      if (emit_) scope.push_back(Loop(chunk, full.repetitions, std::move(chunks)));
    }
    if (tail_group.repetitions != 0) {
      ++work_.predicates;
      ++work_.index_generations;
      const auto tail = static_cast<int>(tail_group.lanes);
      const auto index_dtype =
          transpose_index_dtype_.value_or(source_dtype_.GetByte() == 4 ? DataType::UINT32 : DataType::UINT16);
      const auto zero = std::make_shared<ir::ConstInt>(0, index_dtype, span_);
      const auto mask = Bind(scope, "tail_mask", "reg.active_mask", {Constant(tail)}, {{"lanes", tail}});
      const auto indices =
          Bind(scope, "tail_indices", "reg.index_gen", {zero}, {{"lanes", tail}, {"dtype", index_dtype}});
      EmitChunk(scope, Constant(full.repetitions * lanes_), mask, indices, tail_group);
    }
    if (source_dtype_.GetByte() != dtype_.GetByte()) {
      // VMI expands or packs the element widths in the register read/write path.
      const bool widening = source_dtype_.GetByte() < dtype_.GetByte();
      work_.lane_rearrangements = widening ? work_.gathers : work_.block_stores;
      work_.predicates =
          widening ? work_.predicates + 1 + (traversal_.tail_columns != 0) : 2 * work_.predicates;
    }
    return scope;
  }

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
    if (emit_) statements.push_back(std::make_shared<ir::AssignStmt>(var, call, span_));
    return var;
  }

  VarPtr Load(std::vector<StmtPtr>& statements, const char* name, size_t slot, const ExprPtr& offset,
              const VarPtr& mask, const VarPtr& indices, A5IssueGroup group, uint64_t& dense_loads) {
    if (accesses_) {
      const auto bytes = As<TileType>(formals_[slot]->GetType())->dtype_.GetByte();
      const auto mode = indices                    ? A5AccessMode::Gather
                        : bytes < dtype_.GetByte() ? A5AccessMode::PackedHalf
                                                   : A5AccessMode::Contiguous;
      accesses_->Add(
          {slot, mode, bytes, static_cast<uint64_t>(lanes_), group.lanes, 0, bytes, group.repetitions});
    }
    if (indices) {
      work_.gathers += group.repetitions;
      return Bind(statements, name, "reg.gather", {formals_[slot], indices, mask, offset});
    }
    dense_loads += group.repetitions;
    return Bind(statements, name, "reg.load", {formals_[slot], offset}, {{"lanes", lanes_}});
  }

  void EmitChunk(std::vector<StmtPtr>& chunk, const ExprPtr& column, const VarPtr& mask,
                 const VarPtr& indices, A5IssueGroup group) {
    const auto repetitions = group.repetitions;
    const auto row_repetitions = repetitions * traversal_.rows;
    const auto row_group = A5IssueGroup{group.lanes, row_repetitions};
    work_.row_iterations += row_repetitions;
    const auto row = Index("row");
    std::vector<StmtPtr> body;
    const auto input_offset =
        ir::MakeAdd(ir::MakeMul(row, Constant(geometry_.columns), span_), column, span_);
    VarPtr transpose_indices;
    if (transpose_index_dtype_) {
      const auto zero = std::make_shared<ir::ConstInt>(0, *transpose_index_dtype_, span_);
      const auto rows = std::make_shared<ir::ConstInt>(static_cast<int64_t>(geometry_.rows),
                                                       *transpose_index_dtype_, span_);
      const auto indices_in_row = indices ? indices
                                          : Bind(chunk, "indices_in_row", "reg.index_gen", {zero},
                                                 {{"lanes", lanes_}, {"dtype", *transpose_index_dtype_}});
      transpose_indices = Bind(chunk, "transpose_indices", "reg.muls", {indices_in_row, rows, mask});
      work_.index_generations += indices ? 0 : repetitions;
      work_.arithmetic += repetitions;
    }
    std::vector<ExprPtr> ordered(projections_.size());
    constexpr std::array names{"lhs_value", "rhs_value"};
    for (size_t slot = 0; slot < ordered.size(); ++slot) {
      // The projection determines the load's address and where it runs.
      // Keep the loaded operands in call order, including row minus matrix.
      if (!projections_[slot]) {
        ordered[slot] = negated_operand_ ? negated_operand_ : formals_[slot];
      } else if (projections_[slot] == ir::kRowCoefficient) {
        // PTOAS combines the one-lane load and its broadcast into BRC.
        work_.coefficient_loads += row_repetitions;
        if (accesses_) {
          const auto bytes = As<TileType>(formals_[slot]->GetType())->dtype_.GetByte();
          accesses_->Add({slot, A5AccessMode::Broadcast, bytes, 1, 1, 0, bytes, row_repetitions});
        }
        const auto lanes = static_cast<int>(group.lanes);
        const auto scalar = Bind(body, "coefficient", "reg.load", {formals_[slot], row}, {{"lanes", 1}});
        ordered[slot] =
            Bind(body, names[slot], "reg.broadcast", {scalar}, {{"lanes", lanes}, {"dtype", dtype_}});
      } else if (projections_[slot] == kBroadcastRow) {
        ordered[slot] = Load(chunk, names[slot], slot, column, mask, indices, group, work_.row_loads);
      } else if (transpose_indices) {
        // A row of the logical DN tile is a strided column of the ND
        // transpose view. Each active lane reads exactly one source element.
        const auto origin = ir::MakeAdd(row, ir::MakeMul(column, Constant(geometry_.rows), span_), span_);
        work_.gathers += row_repetitions;
        const auto bytes = source_dtype_.GetByte();
        if (accesses_)
          accesses_->Add({slot, A5AccessMode::Gather, bytes, static_cast<uint64_t>(lanes_), group.lanes, 0,
                          bytes * geometry_.rows, row_repetitions});
        ordered[slot] =
            Bind(body, names[slot], "reg.gather", {formals_[slot], transpose_indices, mask, origin});
      } else if (slot < nz_inputs_.size() && nz_inputs_[slot]) {
        const auto& source = *nz_inputs_[slot];
        // The source's element width determines the row block, and its
        // own pitch determines the distance between panels in this chunk.
        const auto offset = ir::MakeAdd(ir::MakeMul(row, Constant(source.panel_columns), span_),
                                        ir::MakeMul(column, Constant(source.panel_rows), span_), span_);
        const auto load = A5BlockIssue(source, group, lanes_, slot);
        work_.block_loads += load.repetitions;
        if (accesses_) accesses_->Add(load);
        ordered[slot] = Bind(
            body, names[slot], "reg.load", {formals_[slot], offset},
            {{"lanes", lanes_}, {"block_stride", static_cast<int>(load.stride_bytes / kA5NzBlockBytes)}});
      } else {
        ordered[slot] =
            Load(body, names[slot], slot, input_offset, mask, indices, row_group, work_.matrix_loads);
      }
    }
    auto computed = ordered.front();
    if (arithmetic_) {
      work_.arithmetic += row_repetitions;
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
    const auto store =
        A5BlockIssue(geometry_, group, kA5VectorRegisterBytes / dtype_.GetByte(), std::nullopt);
    Bind(body, "written", "reg.store", {formals_.back(), output_offset, computed, mask},
         {{"block_stride", static_cast<int>(store.stride_bytes / kA5NzBlockBytes)}});
    CountA5BlockStore(work_, store, geometry_.representation.compact);
    if (accesses_) accesses_->Add(store);
    if (emit_) chunk.push_back(Loop(row, traversal_.rows, std::move(body)));
  }

  const Backend& backend_;
  const char* arithmetic_;  ///< Null for an element-preserving copy.
  const ExprPtr scalar_;
  const bool negate_operand_;
  const VecNzGeometry& geometry_;
  const A5PointwiseTraversal& traversal_;
  const std::vector<std::optional<ir::Projection>>& projections_;
  const std::vector<std::optional<VecNzGeometry>>& nz_inputs_;
  const Kwargs& arithmetic_attrs_;
  const std::optional<DataType> transpose_index_dtype_;
  Span span_;
  DataType dtype_;
  DataType source_dtype_;
  int lanes_;
  std::vector<VarPtr> formals_;
  VarPtr negated_operand_;
  A5VectorCounts work_;
  A5MemoryIssues* accesses_;
  bool supported_ = true;
  bool emit_ = true;
};

}  // namespace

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

namespace {

DirectWriter MakeWriter(const Backend& backend, const CallPtr& call, const MatchedPointwiseWriter& match,
                        A5MemoryIssues* accesses = nullptr) {
  std::vector<TypePtr> inputs;
  inputs.reserve(call->args_.size());
  for (const auto& arg : call->args_) inputs.push_back(arg->GetType());
  return DirectWriter(backend, match.arithmetic, match.scalar, match.negate_operand, match.geometry,
                      match.traversal, match.projections, match.nz_inputs, inputs,
                      As<TileType>(ir::CloneTypeWithoutMemRef(call->GetType())), call->span_,
                      match.arithmetic_attributes, match.transpose_index_dtype, accesses);
}

std::optional<A5VectorCounts> CheckWriter(const Backend& backend, const CallPtr& call,
                                          const MatchedPointwiseWriter& match,
                                          A5MemoryIssues* accesses = nullptr) {
  constexpr auto max_trip_count = std::numeric_limits<int16_t>::max();
  const auto& traversal = match.traversal;
  const auto& destination = As<TileType>(call->GetType());
  if (!match.geometry.FitsRegisterBlockAccessFields() || traversal.rows > max_trip_count ||
      traversal.full_chunks > max_trip_count ||
      (traversal.tail_columns && destination->dtype_.GetByte() < 2) ||
      backend.CheckTypeSupport(destination, true).status != OpSupportStatus::Supported ||
      std::any_of(call->args_.begin(), call->args_.end(), [&](const auto& arg) {
        return backend.CheckTypeSupport(arg->GetType(), true).status != OpSupportStatus::Supported;
      })) {
    return std::nullopt;
  }
  try {
    return MakeWriter(backend, call, match, accesses).Check();
  } catch (const ValueError&) {
    return std::nullopt;
  } catch (const TypeError&) {
    return std::nullopt;
  }
}

CallPtr WithResult(const CallPtr& call, const TypePtr& result) {
  return std::make_shared<ir::Call>(call->op_, call->args_, call->kwargs_, call->attrs_, result, call->span_);
}

A5MemoryIssues DescribeNativeArithmeticAccesses(const MatchedPointwiseWriter& writer, uint64_t packed_rows) {
  const auto& geometry = writer.geometry;
  const auto bytes = kA5NzBlockBytes / geometry.panel_columns;
  const auto& traversal = writer.traversal;
  auto issues = traversal;
  const bool paired = writer.cast && !writer.widening && traversal.rows > 1;
  if (paired) {
    // TCVT uses a deinterleaving load and two conversion operations per pair.
    issues = MakeA5PointwiseTraversal(geometry, 2 * traversal.chunk_columns);
  } else if (packed_rows) {
    // One contiguous instruction spans a group of complete short rows.
    issues = {1, traversal.rows / packed_rows, 0, packed_rows * geometry.columns};
  }
  A5MemoryIssues accesses;
  const auto add_data = [&](A5IssueGroup group, uint64_t row_repetitions, uint64_t issue_lanes) {
    for (size_t slot = 0; slot < writer.projections.size(); ++slot) {
      if (!writer.projections[slot] || writer.projections[slot] == ir::kRowCoefficient) continue;
      const auto mode = paired            ? A5AccessMode::Deinterleave
                        : writer.widening ? A5AccessMode::PackedHalf
                                          : A5AccessMode::Contiguous;
      const auto source_bytes = writer.cast ? (writer.widening ? 2u : 4u) : bytes;
      // The native binary/broadcast and cast paths can read the whole issue
      // even for a short final store. Read safety is proved independently.
      accesses.Add({slot, mode, source_bytes, issue_lanes, issue_lanes, 0, source_bytes, row_repetitions});
    }
    accesses.Add(
        {std::nullopt, A5AccessMode::Contiguous, bytes, issue_lanes, group.lanes, 0, bytes, row_repetitions});
  };
  if (const auto coefficient =
          std::find(writer.projections.begin(), writer.projections.end(), ir::kRowCoefficient);
      coefficient != writer.projections.end()) {
    accesses.Add({static_cast<size_t>(coefficient - writer.projections.begin()), A5AccessMode::Broadcast,
                  bytes, 1, 1, 0, bytes, traversal.rows});
  }
  for (const auto& group : issues.IssueGroups()) {
    if (group.repetitions) add_data(group, group.repetitions * issues.rows, issues.chunk_columns);
  }
  if (packed_rows && traversal.rows % packed_rows) {
    add_data({geometry.columns, traversal.rows % packed_rows}, traversal.rows % packed_rows,
             traversal.chunk_columns);
  }
  return accesses;
}

A5MemoryIssues DescribeNativeExpansionAccesses(const MatchedPointwiseWriter& writer) {
  const auto& traversal = writer.traversal;
  const auto bytes = kA5NzBlockBytes / writer.geometry.panel_columns;
  const auto slot =
      static_cast<size_t>(std::find(writer.projections.begin(), writer.projections.end(), kBroadcastRow) -
                          writer.projections.begin());
  A5MemoryIssues accesses;
  for (const auto& group : traversal.IssueGroups()) {
    accesses.Add({slot, A5AccessMode::Contiguous, bytes, traversal.chunk_columns, traversal.chunk_columns, 0,
                  bytes, group.repetitions});
    accesses.Add({std::nullopt, A5AccessMode::Contiguous, bytes, traversal.chunk_columns, group.lanes, 0,
                  bytes, traversal.rows * group.repetitions});
  }
  return accesses;
}

std::optional<NativePointwiseWork> DescribeNativeWork(const MatchedPointwiseWriter& writer, bool coefficient,
                                                      bool broadcast, bool ordered) {
  const auto& traversal = writer.traversal;
  if (!traversal.FitsNativeIssueBounds()) return std::nullopt;
  A5VectorCounts counts;
  if (writer.cast) {
    counts = CountA5CastArithmetic(traversal, writer.widening);
  } else if (coefficient) {
    counts = CountA5RowArithmetic(traversal, writer.geometry);
  } else if (writer.projections.size() == 1 || !writer.projections[1]) {
    counts = CountA5UnaryArithmetic(traversal);
  } else {
    counts = broadcast && !ordered ? CountA5ColumnArithmetic(traversal) : CountA5BinaryArithmetic(traversal);
  }
  counts.scalar_operations = writer.negate_operand && writer.runtime_scalar;
  const auto row_group = coefficient ? GetA5PackedRowGroupSize(writer.geometry) : 0;
  const bool bounded = writer.cast ? A5CastReadWithinTile(traversal, writer.widening)
                                   : traversal.tail_columns == 0 ||
                                         (row_group && traversal.rows % row_group == 0);
  return NativePointwiseWork{
      counts, ordered ? std::optional{CountA5OrderedColumnExpansion(traversal)} : std::nullopt, bounded};
}

}  // namespace

A5MemoryIssues DescribeA5NativeArithmeticAccesses(const MatchedPointwiseWriter& writer) {
  const bool coefficient = std::find(writer.projections.begin(), writer.projections.end(),
                                     ir::kRowCoefficient) != writer.projections.end();
  return DescribeNativeArithmeticAccesses(writer, coefficient ? GetA5PackedRowGroupSize(writer.geometry) : 0);
}

A5MemoryIssues DescribeA5NativeExpansionAccesses(const MatchedPointwiseWriter& writer) {
  return DescribeNativeExpansionAccesses(writer);
}

std::optional<PointwiseModel> AnalyzePointwise(const Backend& backend, const CallPtr& call,
                                               const TileTypePtr& result, bool allow_nz_inputs) {
  const auto* entry = LookupOpEntry(call->op_);
  const auto* indexing = entry && entry->GetLogicalAccess()
                             ? std::get_if<ir::PointwiseAccess>(&*entry->GetLogicalAccess())
                             : nullptr;
  const auto* binding = FindPointwiseRegisterBinding(backend, call->op_);
  if (!indexing || !binding || binding->instruction.empty() || !FullDenseVec(result) ||
      !binding->SupportsConfiguredDtype(result->dtype_)) {
    return std::nullopt;
  }
  auto access = ResolvePointwiseAccess(*indexing, *call, result);
  if (!access) return std::nullopt;
  const bool exact_cast = binding->native == PointwiseInstruction::kCast;
  if (exact_cast && access->scalar_op) return std::nullopt;
  const auto arity = binding->arity;
  if (arity == 0 || arity > 2 || call->args_.size() != arity || access->inputs.size() != arity) {
    return std::nullopt;
  }
  // A scalar slot has no projection and must contain a scalar, not a
  // workspace Tile. The resolved access comes from the registered schema.
  const auto scalar_type =
      call->args_.size() == 2 && call->args_[1] && access->inputs.size() == 2 && !access->inputs[1]
          ? As<ir::ScalarType>(call->args_[1]->GetType())
          : nullptr;
  const bool subs = scalar_type && access->scalar_op == ir::ObjectKind::Sub;
  const auto dtype = result->dtype_;
  const char* arithmetic = binding->instruction.c_str();
  ExprPtr scalar;
  Kwargs arithmetic_attrs;
  auto source_dtype = dtype;
  // The native 64-bit kernels decompose arithmetic. A5's register ABS
  // and MULS must also support the exact dtype used by TABS and TNEG.
  if (dtype.GetByte() > 4) return std::nullopt;
  if (exact_cast) {
    if (call->args_.size() != 1 || !call->attrs_.empty() || call->HasKwarg("layout") ||
        call->HasKwarg("compact")) {
      return std::nullopt;
    }
    const auto source = As<TileType>(call->args_.front()->GetType());
    if (!source) return std::nullopt;
    source_dtype = source->dtype_;
    const auto attrs = CastRegisterAttributes(call, source_dtype, dtype);
    if (!attrs) return std::nullopt;
    arithmetic_attrs = *attrs;
  } else if (access->scalar_op == ir::ObjectKind::Neg) {
    // TNEG is TMULS(-1), including for floating-point types.
    if (dtype.IsFloat()) {
      scalar = std::make_shared<ir::ConstFloat>(-1.0, dtype, call->span_);
    } else if (dtype.IsSignedInt()) {
      scalar = std::make_shared<ir::ConstInt>(-1, dtype, call->span_);
    } else {
      return std::nullopt;
    }
  }
  const bool binary_tiles = arity == 2 && !scalar_type;
  bool runtime_scalar = false;
  bool broadcast = false;
  bool coefficient = false;
  std::vector<std::optional<VecNzGeometry>> nz_inputs(arity);
  auto native_args = call->args_;
  for (size_t slot = 0; slot < arity; ++slot) {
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
      continue;
    }
    const auto tile = As<TileType>(argument->GetType());
    const bool row = binary_tiles && binding->AllowsColumnBroadcast() && projection == kBroadcastRow;
    const bool column = binary_tiles && binding->native == PointwiseInstruction::kRowExpand &&
                        projection == ir::kRowCoefficient;
    if (!tile || tile->dtype_ != source_dtype || (!row && !column && projection != kMatrix)) {
      return std::nullopt;
    }
    if (!(column ? IsDenseRowCoefficient(tile) : FullDenseVec(tile))) {
      // This path reads whole NZ rows only. Aliases, named or borrowed
      // storage and projections need another checked input contract.
      if (!allow_nz_inputs || projection != kMatrix || tile->memref_ ||
          !ir::ValidExtentsEqual(tile->shape_, result->shape_)) {
        return std::nullopt;
      }
      nz_inputs[slot] = GetVecNzGeometry(tile);
      if (!nz_inputs[slot]) return std::nullopt;
      // Check native arithmetic support using its ordinary flat operand.
      // The configured helper reads the actual NZ operand.
      const auto flat = std::make_shared<TileType>(tile->shape_, tile->dtype_, std::nullopt, std::nullopt,
                                                   ir::MemorySpace::Vec);
      native_args[slot] = std::make_shared<ir::Var>("native_operand", flat, argument->span_);
    }
    broadcast |= row;
    coefficient |= column;
  }
  const auto plain_type = MakeVecNzTile(result, ir::CompactMode::null);
  const auto plain = GetVecNzGeometry(plain_type);
  if (!plain) return std::nullopt;
  const auto lanes = kA5VectorRegisterBytes / std::max(source_dtype.GetByte(), dtype.GetByte());
  const auto traversal = MakeA5PointwiseTraversal(*plain, lanes);
  const bool has_nz = native_args != call->args_;
  for (const auto& source : nz_inputs) {
    if (!source) continue;
    const auto last = source->ElementOffset(source->rows - 1, source->columns - 1);
    // Each issue accesses complete 32-byte blocks within the full initialized
    // row. FP16 widening uses the 64-lane VSLDB predicate for four
    // source panels. Other audited loads fill their source register.
    const bool full_register = lanes * source_dtype.GetByte() == kA5VectorRegisterBytes;
    const bool widening_load =
        exact_cast && source_dtype == DataType::FP16 && dtype == DataType::FP32 && lanes == 64;
    if (traversal.tail_columns || (!full_register && !widening_load) || lanes % source->panel_columns ||
        !source->FitsRegisterBlockAccessFields() || !last ||
        *last >= source->storage_bytes / source_dtype.GetByte()) {
      return std::nullopt;
    }
  }
  if (has_nz && (coefficient || broadcast)) return std::nullopt;
  const bool widening = source_dtype.GetByte() < dtype.GetByte();
  // Matrix arithmetic and native row coefficients need no column fusion.
  // A row projection additionally needs a proved ordinary broadcast binding.
  const auto* fusion = broadcast && access->scalar_op ? FindColumnInstruction(*access->scalar_op) : nullptr;
  if (broadcast && !fusion) return std::nullopt;
  const bool implicit = fusion && !ir::IsOp(call, fusion->fused_op);
  const auto ordinary_binding = implicit ? DescribeOrdinaryColumnBroadcast(*call, result) : std::nullopt;
  if (implicit && !ordinary_binding) return std::nullopt;
  const bool ordered = ordinary_binding && !ordinary_binding->fused_op;
  auto native =
      std::make_shared<ir::Call>(call->op_, native_args, call->kwargs_, call->attrs_, result, call->span_);
  if (ordinary_binding && ordinary_binding->fused_op) {
    const auto row = ordinary_binding->row_operand;
    native = std::make_shared<ir::Call>(ir::OpRegistry::GetInstance().GetOp(ordinary_binding->fused_op),
                                        std::vector{call->args_[1 - row], call->args_[row]}, call->kwargs_,
                                        call->attrs_, result, call->span_);
  }
  const bool ordinary_legal = binding->native == PointwiseInstruction::kMatrixBinary
                                  ? ProvesNativeMatrixBinary(backend, native, result, *binding)
                                  : backend.CheckOpSupport(native).status == OpSupportStatus::Supported;
  MatchedPointwiseWriter writer{*plain,     traversal,         std::move(access->inputs),
                                arithmetic, std::move(scalar), std::move(arithmetic_attrs),
                                subs,       runtime_scalar,    exact_cast,
                                widening};
  writer.nz_inputs = std::move(nz_inputs);
  auto work = has_nz ? std::nullopt : DescribeNativeWork(writer, coefficient, broadcast, ordered);
  return PointwiseModel{std::move(writer), std::move(work), ordinary_legal, ordered};
}

bool HasAuthoredPointwiseBinding(const Backend& backend, const CallPtr& call) {
  const auto result = As<TileType>(call->GetType());
  const auto* entry = LookupOpEntry(call->op_);
  const auto* binding = FindPointwiseRegisterBinding(backend, call->op_);
  const auto* access = entry && entry->GetLogicalAccess()
                           ? std::get_if<ir::PointwiseAccess>(&*entry->GetLogicalAccess())
                           : nullptr;
  // Keep authored addressing for families with an established flat-result
  // repair. The typed ordinary call may use a different dtype or a scratch
  // form that the direct register writer cannot emit.
  return result && access && binding && !binding->instruction.empty() &&
         (binding->native != PointwiseInstruction::kCast || !call->HasKwarg("layout"));
}

bool MayHaveConfiguredPointwise(const Backend& backend, const CallPtr& call) {
  const auto tile = As<TileType>(call->GetType());
  if (!tile || tile->memory_space_ != ir::MemorySpace::Vec ||
      (!ir::IsOp(call, "tile.move") && !HasAuthoredPointwiseBinding(backend, call))) return false;
  const auto view = ir::tile_view_semantics::GetEffectiveTileView(*tile);
  return view.blayout == ir::TileLayout::col_major && view.slayout == ir::TileLayout::row_major;
}

bool CanEmitConfiguredPointwise(const Backend& backend, const layout::ExecutionContext& execution) {
  // The final Buffer selector works on whole lowered kernels. Before mixed
  // expansion and allocation, a prospective choice is unknown whenever the
  // backend can select it. An earlier explicit Tile decision is conclusive.
  const bool buffer_possible = execution.buffer_may_select && SupportsAscendBufferIRSelection(&backend);
  return backend.GetExtension<AscendRegSpec>() && execution.independent_device_entry &&
         execution.uses_pypto_planner && !execution.split_axis && !execution.has_split_aiv &&
         !execution.buffer_selected && !buffer_possible &&
         (execution.function_type == ir::FunctionType::InCore ||
          execution.function_type == ir::FunctionType::AIV);
}

std::optional<MatchedPointwiseWriter> MatchConfiguredPointwise(const Backend& backend, const CallPtr& call,
                                                               const layout::ExecutionContext& execution,
                                                               const PointwiseModel* analyzed,
                                                               A5MemoryIssues* accesses) {
  if (!CanEmitConfiguredPointwise(backend, execution) || !MayHaveConfiguredPointwise(backend, call)) {
    return std::nullopt;
  }
  const auto result = As<TileType>(call->GetType());
  const auto geometry = GetVecNzGeometry(result);
  if (!geometry || result->memref_) return std::nullopt;

  std::optional<MatchedPointwiseWriter> match;
  if (ir::IsOp(call, "tile.move")) {
    const auto pack = DescribeA5VecNzPack(backend, call);
    if (!pack || pack->reads_within_tile || !FullDenseVec(As<TileType>(call->args_.front()->GetType()))) {
      return std::nullopt;
    }
    match = MatchedPointwiseWriter{
        *geometry, MakeA5PointwiseTraversal(*geometry), {kMatrix}, nullptr, nullptr, {}, false, false, false,
        false};
  } else {
    const auto flat = std::make_shared<TileType>(result->shape_, result->dtype_, std::nullopt, std::nullopt,
                                                 ir::MemorySpace::Vec);
    const auto local =
        analyzed ? std::nullopt : AnalyzePointwise(backend, call, flat, /*allow_nz_inputs=*/true);
    const auto* pointwise = analyzed ? analyzed : local ? &*local : nullptr;
    if (!pointwise || !pointwise->ordinary_legal || !pointwise->writer.arithmetic ||
        !*pointwise->writer.arithmetic) {
      return std::nullopt;
    }
    const auto& source = As<TileType>(call->args_.front()->GetType());
    if (pointwise->writer.cast && pointwise->writer.traversal.full_chunks != 0 &&
        geometry->columns % (kA5NzBlockBytes / source->dtype_.GetByte()) != 0) {
      return std::nullopt;
    }
    match = pointwise->writer;
    match->geometry = *geometry;
  }
  const auto work = CheckWriter(backend, call, *match, accesses);
  if (!work) return std::nullopt;
  match->work = *work;
  match->work.scalar_operations = match->negate_operand && match->runtime_scalar;
  return match;
}

namespace {

bool MayHaveDnVecLoad(const CallPtr& call) {
  if (!ir::IsOp(call, "tile.load") || call->args_.empty()) return false;
  const auto source = As<ir::TensorType>(call->args_[0]->GetType());
  const auto tile = As<TileType>(call->GetType());
  return source && source->tensor_view_ && source->tensor_view_->layout == ir::TensorLayout::DN && tile &&
         tile->GetMemorySpace() == ir::MemorySpace::Vec && tile->shape_.size() == 2;
}

class ConfiguredPointwiseDetector : public ir::IRVisitor {
 public:
  explicit ConfiguredPointwiseDetector(const Backend& backend) : backend_(backend) {}
  bool found = false;

 private:
  void VisitStmt_(const ir::AssignStmtPtr& assign) override {
    const auto call = As<ir::Call>(assign->value_);
    found |= call && (MayHaveConfiguredPointwise(backend_, call) || MayHaveDnVecLoad(call));
  }

  const Backend& backend_;
};

using Matches = std::unordered_map<const ir::AssignStmt*, MatchedPointwiseWriter>;
namespace la = ir::layout_analysis;

struct DnLoadPack {
  TileTypePtr native_load;
  TileTypePtr transpose_view;
  TileTypePtr result;
  uint64_t result_bytes;
  uint64_t workspace_bytes;
  // With no NZ writer the original flat result is restored by TTRANS.
  std::optional<MatchedPointwiseWriter> writer;
  ir::CallPtr scratch;
  std::vector<std::pair<la::SiteId, layout::OrdinaryEvidence>> readers;
};

using DnLoadPacks = std::unordered_map<const ir::AssignStmt*, DnLoadPack>;

std::optional<DataType> CheckDnGatherIndices(DataType dtype, const VecNzGeometry& geometry,
                                             const A5PointwiseTraversal& traversal) {
  // The unchanged value is the gather result. Byte gathers extend their
  // elements and require a separate proof for repacking that result.
  const uint64_t bytes = dtype.GetByte();
  if ((bytes != 2 && bytes != 4) || dtype.GetBit() != 8 * bytes) return std::nullopt;
  const uint64_t index_limit = bytes == 4 ? UINT32_MAX : UINT16_MAX;
  const uint64_t elements = geometry.logical_bytes / bytes;
  const auto rows = geometry.rows;
  if (rows > index_limit || elements > INT32_MAX) return std::nullopt;
  const auto fits_issue = [&](uint64_t column, uint64_t lanes) {
    // A lane reads row + (column + lane) * rows. Bound the register
    // product before multiplication and prove the largest scalar base
    // plus that product is inside the initialized dense transpose view.
    if (lanes - 1 > index_limit / rows || column > (elements - rows) / rows) return false;
    const auto base = rows - 1 + column * rows;
    return (lanes - 1) * rows <= elements - 1 - base;
  };
  const auto full_columns = traversal.full_chunks * traversal.chunk_columns;
  if ((traversal.full_chunks &&
       !fits_issue(full_columns - traversal.chunk_columns, traversal.chunk_columns)) ||
      (traversal.tail_columns && !fits_issue(full_columns, traversal.tail_columns))) {
    return std::nullopt;
  }
  return bytes == 4 ? DataType::UINT32 : DataType::UINT16;
}

DnLoadPacks PlanDnLoadPacks(const Backend& backend, const la::LayoutAnalysis& graph) {
  DnLoadPacks packs;
  const auto* target = backend.GetExtension<AscendTargetSpec>();
  if (!target || target->target != AscendPtoTarget::kA5) return packs;
  const auto& registry = ir::OpRegistry::GetInstance();
  const la::LayoutOperationEvidence evidence(graph);
  for (const auto& site : graph.sites) {
    const auto* window = site.access ? std::get_if<ir::LoadSiteAccess>(&*site.access) : nullptr;
    const auto call = As<ir::Call>(site.invocation);
    const auto assign = As<ir::AssignStmt>(site.statement);
    const auto& context = evidence.Context(site.region);
    if (!window || window->layout != ir::TensorLayout::DN || !assign || site.results.size() != 1 ||
        !MayHaveDnVecLoad(call) || window->clamp || !window->independently_bounded || site.retained_load ||
        context.function_type != ir::FunctionType::InCore || context.split_axis || context.has_split_aiv) {
      continue;
    }
    const auto& loaded = graph.tensors[site.results.front()];
    const auto& type = loaded.descriptor;
    if (!FullDenseVec(type) || !loaded.storage.fresh || loaded.storage.initialized.empty() ||
        !ir::ValidExtentsEqual(loaded.storage.initialized, type->shape_) || loaded.users.empty()) {
      continue;
    }
    const auto height = As<ir::ConstInt>(type->shape_[0]);
    const auto width = As<ir::ConstInt>(type->shape_[1]);
    const auto element_bytes = type->dtype_.GetByte();
    if (!height || !width || height->value_ <= 0 || width->value_ <= 0 ||
        (element_bytes != 2 && element_bytes != 4) || type->dtype_.GetBit() != 8 * element_bytes) {
      continue;
    }
    const auto rows = static_cast<uint64_t>(height->value_);
    const auto columns = static_cast<uint64_t>(width->value_);
    const auto row_offset = As<ir::ConstInt>(window->offsets[0]);
    const auto stride = As<ir::ConstInt>(window->strides[1]);
    const auto block_elements = kA5NzBlockBytes / element_bytes;
    constexpr uint64_t max_dma_pitch_bytes = (1ULL << 40) - 1;
    constexpr uint64_t max_dma_burst_field = (1ULL << 21) - 1;
    const auto source = As<ir::TensorType>(window->source->GetType());
    const auto source_view = source->tensor_view_.value_or(ir::TensorView{});
    if (source_view.pad != ir::PadValue::null || source_view.c0 ||
        (window->cache && !ir::IsTileCachePolicy(*window->cache)) || !row_offset || row_offset->value_ < 0 ||
        static_cast<uint64_t>(row_offset->value_) % block_elements || !stride || stride->value_ <= 0 ||
        static_cast<uint64_t>(stride->value_) % block_elements ||
        static_cast<uint64_t>(stride->value_) > max_dma_pitch_bytes / element_bytes ||
        !ir::IsConstValue(window->strides[0], 1) ||
        ir::ProveValidExtentEqual(window->strides[1], window->source_shape[0]) != ir::ProofResult::kTrue ||
        rows % block_elements || rows > max_dma_burst_field / element_bytes ||
        columns > max_dma_burst_field) {
      continue;
    }
    // The signed INDEX address must cover the last byte of the window.
    // Bounding whole DN columns includes every possible row offset within
    // the pitch, and avoids multiplying either a symbolic origin or a large shape.
    const auto pitch_bytes = static_cast<uint64_t>(stride->value_) * element_bytes;
    const auto columns_in_address_range = INT64_MAX / pitch_bytes;
    if (columns > columns_in_address_range ||
        (ir::ProveValidExtentLessEqual(window->source_shape[1],
                                       ir::MakeIndexConst(columns_in_address_range, call->span_)) !=
             ir::ProofResult::kTrue &&
         ir::ProveValidExtentLessEqual(window->offsets[1],
                                       ir::MakeIndexConst(columns_in_address_range - columns, call->span_)) !=
             ir::ProofResult::kTrue)) {
      continue;
    }

    auto dn_view = ir::tile_view_semantics::GetEffectiveTileView(*type);
    dn_view.blayout = ir::TileLayout::col_major;
    const auto native =
        std::make_shared<TileType>(type->shape_, type->dtype_, std::nullopt, dn_view, ir::MemorySpace::Vec);
    const auto native_operand = std::make_shared<ir::Var>("native_dn", native, call->span_);
    const auto view = registry.Create("tile.transpose_view", {native_operand}, {}, call->span_);
    const auto transposed = As<TileType>(view->GetType());
    const auto native_bytes = ir::utils::StaticPhysicalAllocationBytes(native, ir::MemorySpace::Vec, backend);
    const auto capacity = backend.GetMemSize(ir::MemorySpace::Vec);
    if (!FullDenseVec(transposed) || !native_bytes || *native_bytes > capacity ||
        backend.CheckTypeSupport(native, true).status != OpSupportStatus::Supported ||
        backend.CheckOpSupport(WithResult(call, native)).status != OpSupportStatus::Supported ||
        backend.CheckOpSupport(view).status != OpSupportStatus::Supported) {
      continue;
    }

    const auto packed = MakeVecNzTile(type, ir::CompactMode::null);
    const auto geometry = GetVecNzGeometry(packed);
    const auto packed_operand = geometry ? std::make_shared<ir::Var>("packed", packed, call->span_) : nullptr;
    std::vector<std::pair<la::SiteId, layout::OrdinaryEvidence>> readers;
    const bool direct_readers =
        geometry && CanEmitConfiguredPointwise(backend, context) &&
        std::all_of(loaded.users.begin(), loaded.users.end(), [&](const auto& reader) {
          const auto& consumer = graph.sites[reader.site];
          const auto& use = consumer.uses[reader.occurrence];
          const auto move = As<ir::Call>(consumer.invocation);
          const auto assignment = As<ir::AssignStmt>(consumer.statement);
          if (!consumer.access || !std::holds_alternative<ir::TransferSiteAccess>(*consumer.access) ||
              !ir::IsOp(move, "tile.move") || !assignment || assignment->value_ != move ||
              use.kind != la::UseKind::Argument || use.slot != 0 || use.operand != loaded.definition ||
              !use.HasCurrentInitialization(loaded.storage.versions) ||
              graph.CheckPlacement(site.results.front(), loaded.defined_at, reader) !=
                  la::PlacementFailure::None) {
            return false;
          }
          const auto dst = As<TileType>(move->GetType());
          const auto rebound = ir::MutableCopy(move);
          rebound->args_[0] = packed_operand;
          try {
            const auto deduced =
                registry.Create(move->op_->name_, rebound->args_, rebound->kwargs_, move->span_);
            if (!ir::structural_equal(deduced->GetType(), dst) ||
                !ir::structural_equal(assignment->var_->GetType(), dst)) {
              return false;
            }
          } catch (const TypeError&) {
            return false;
          } catch (const ValueError&) {
            return false;
          }
          std::optional<la::TensorId> output;
          auto facts = evidence.ForCall(reader.site, move, output);
          if (!facts.inputs[0].tensor) return false;
          facts.inputs[0].tensor->declared = geometry->representation;
          facts.inputs[0].initialization = layout::OperandInitialization::Defined;
          facts.ordinary_only = true;
          auto ordinary = DescribeAscendOrdinaryOperation(backend, rebound, assignment->var_, facts);
          // Only the direct native reader grant proves this exact rebound
          // transport. A generic borrowed result does not certify its pipe.
          if (!ordinary.output.borrowed || !ordinary.memory.workspace || ordinary.memory.workspace->bytes ||
              use.slot >= ordinary.direct_configured_inputs.size() ||
              !ordinary.direct_configured_inputs[use.slot]) {
            return false;
          }
          readers.emplace_back(reader.site, std::move(ordinary));
          return true;
        });
    const auto transposed_operand = std::make_shared<ir::Var>("transposed", transposed, call->span_);
    if (direct_readers && *native_bytes == geometry->logical_bytes &&
        geometry->storage_bytes <= capacity - *native_bytes) {
      const auto traversal = MakeA5PointwiseTraversal(*geometry);
      const auto index_type = CheckDnGatherIndices(type->dtype_, *geometry, traversal);
      if (index_type) {
        MatchedPointwiseWriter match{*geometry, traversal, {kMatrix}, nullptr, nullptr,
                                     {},        false,     false,     false,   false};
        match.transpose_index_dtype = index_type;
        const auto copy = MakeVecNzMove(transposed_operand, packed, call->span_);
        if (const auto work = CheckWriter(backend, copy, match)) {
          match.work = *work;
          packs.emplace(assign.get(),
                        DnLoadPack{native, transposed, packed, geometry->storage_bytes, *native_bytes,
                                   std::move(match), nullptr, std::move(readers)});
          continue;
        }
      }
    }

    // Keep the authored row-major snapshot for readers that require it.
    // Transposing the row-major view of the DN load restores the original
    // axes and produces independent row-major storage. Both input and scratch
    // are live at the transpose together with its destination.
    if (*native_bytes > capacity / 3 || !FitsA5FlatTranspose(columns, rows, element_bytes)) continue;
    const auto& span = call->span_;
    const auto shape = std::make_shared<ir::MakeTuple>(transposed->shape_, span);
    const auto scratch = registry.Create(
        "tile.create", {shape}, {{"dtype", type->dtype_}, {"target_memory", ir::MemorySpace::Vec}}, span);
    const auto scratch_type = As<TileType>(scratch->GetType());
    const auto scratch_var = std::make_shared<ir::Var>("scratch", scratch_type, span);
    const auto transpose = registry.Create(
        "tile.transpose",
        {transposed_operand, ir::MakeIndexConst(0, span), ir::MakeIndexConst(1, span), scratch_var}, {},
        span);
    if (ir::utils::StaticPhysicalAllocationBytes(type, ir::MemorySpace::Vec, backend) != native_bytes ||
        ir::utils::StaticPhysicalAllocationBytes(scratch_type, ir::MemorySpace::Vec, backend) !=
            native_bytes ||
        backend.CheckOpSupport(scratch).status != OpSupportStatus::Supported ||
        backend.CheckOpSupport(WithResult(transpose, type)).status != OpSupportStatus::Supported) {
      continue;
    }
    packs.emplace(
        assign.get(),
        DnLoadPack{native, transposed, type, *native_bytes, 2 * *native_bytes, std::nullopt, scratch, {}});
  }
  return packs;
}

bool SameTileDomain(const TileTypePtr& reference, const TileTypePtr& other) {
  return reference && other && reference->dtype_ == other->dtype_ &&
         (!reference->memory_space_ || !other->memory_space_ ||
          reference->memory_space_ == other->memory_space_) &&
         ir::ValidExtentsEqual(reference->shape_, other->shape_) &&
         ir::ValidExtentsEqual(ir::GetValidShape(reference), ir::GetValidShape(other));
}

bool SameTileAddressing(const TileTypePtr& lhs, const TileTypePtr& rhs) {
  return SameTileDomain(lhs, rhs) && ir::tile_view_semantics::GetEffectiveTileView(*lhs) ==
                                         ir::tile_view_semantics::GetEffectiveTileView(*rhs);
}

TileTypePtr WithTileAddressing(const TileTypePtr& original, const TileTypePtr& model) {
  auto view = ir::tile_view_semantics::GetEffectiveTileView(*model);
  view.valid_shape = ir::GetValidShape(original);
  return std::make_shared<TileType>(original->shape_, original->dtype_, original->memref_, view,
                                    original->memory_space_);
}

// Only replace layout inherited from the old inference or alias. A separately
// declared view or allocation retains its own contract.
TileTypePtr ChangedInheritedTile(const TypePtr& declared, const TypePtr& before, const TypePtr& after) {
  if (before == after) return nullptr;
  const auto type = As<TileType>(declared);
  const auto old_model = As<TileType>(before);
  const auto new_model = As<TileType>(after);
  if (!SameTileDomain(type, old_model) || !SameTileDomain(type, new_model) || type->memref_ ||
      old_model->memref_ != new_model->memref_) {
    return nullptr;
  }
  const auto mode = ir::tile_view_semantics::GetEffectiveTileView(*type);
  const auto old_view = ir::tile_view_semantics::GetEffectiveTileView(*WithTileAddressing(type, old_model));
  if (mode != old_view) return nullptr;
  auto updated = WithTileAddressing(type, new_model);
  return ir::tile_view_semantics::GetEffectiveTileView(*updated) != mode ? updated : nullptr;
}

TileTypePtr FlatAlternative(const la::LayoutTensor& tensor) {
  const auto& type = tensor.descriptor;
  const auto view = ir::tile_view_semantics::GetEffectiveTileView(*type);
  if (!tensor.field.empty() || tensor.storage.window || type->memref_ ||
      type->memory_space_ != ir::MemorySpace::Vec || type->shape_.size() != 2 ||
      view.blayout != ir::TileLayout::col_major || view.slayout != ir::TileLayout::row_major ||
      !view.stride.empty() || view.start_offset || view.pad != ir::PadValue::null) {
    return nullptr;
  }
  return WithTileAddressing(type, std::make_shared<TileType>(type->shape_, type->dtype_, std::nullopt,
                                                             std::nullopt, ir::MemorySpace::Vec));
}

// An unsized named declaration obtains its backing from InitMemRef.
// Only the geometry query uses an unbound type; the final write keeps the
// named binding so InitMemRef sizes that slot from the authored descriptor.
TileTypePtr DeferredNzDestination(const TileTypePtr& type) {
  if (!type || !type->memref_) return nullptr;
  const auto& memory = *type->memref_;
  if (!memory->is_pinned_ || memory->size_ != 0 || !memory->base_ ||
      !As<ir::PtrType>(memory->base_->GetType()) || memory->slot_index_ || memory->slot_count_ != 1 ||
      !ir::IsConstValue(memory->byte_offset_, 0)) {
    return nullptr;
  }
  const auto detached = As<TileType>(ir::CloneTypeWithoutMemRef(type));
  return GetVecNzGeometry(detached) ? detached : nullptr;
}

CallPtr RestoreGeometryCall(const CallPtr& move) {
  const auto detached = DeferredNzDestination(As<TileType>(move->GetType()));
  return detached ? WithResult(move, detached) : move;
}

CallPtr InferCall(const CallPtr& call, const std::vector<ExprPtr>& args) {
  return ir::OpRegistry::GetInstance().Create(call->op_->name_, args, call->kwargs_, call->span_);
}

bool IsFlatStore(const CallPtr& call, size_t slot, const TileTypePtr& flat) {
  if (slot != 0 || !ir::IsOp(call, "tile.store")) return false;
  const auto count = call->args_.size();
  if (count != 3 && (count != 4 || !As<ir::TupleType>(call->args_[3]->GetType()))) return false;
  const auto target = As<ir::TensorType>(call->args_[2]->GetType());
  return target && target->shape_.size() == 2 && target->dtype_ == flat->dtype_ &&
         (!target->tensor_view_ || target->tensor_view_->layout == ir::TensorLayout::ND);
}

bool RequiresFlatArgument(const Backend& backend, const CallPtr& call, size_t slot, const TileTypePtr& flat) {
  if (IsFlatStore(call, slot, flat)) return true;
  const auto* spec = backend.GetTileLayoutSpec(call->op_->name_);
  return spec && slot < spec->input_layouts.size() && spec->input_layouts[slot] == ir::TileLayout::row_major;
}

bool AcceptsFlatArgument(const Backend& backend, const CallPtr& call, size_t slot, const TileTypePtr& flat) {
  if (IsFlatStore(call, slot, flat)) return true;
  if (slot == 0 && ir::IsOp(call, "tile.set_validshape")) return true;
  if (slot == 0 && ir::IsOp(call, "tile.move")) {
    const auto result = As<TileType>(call->GetType());
    const bool inherits_vec_layout = result && result->memory_space_ == ir::MemorySpace::Vec &&
                                     !call->HasKwarg("blayout") && !call->HasKwarg("slayout");
    // The normal mixed lowering already adapts a flat Vec payload for Cube.
    return inherits_vec_layout || (result && (result->memory_space_ == ir::MemorySpace::Left ||
                                              result->memory_space_ == ir::MemorySpace::Right ||
                                              result->memory_space_ == ir::MemorySpace::Mat));
  }
  return RequiresFlatArgument(backend, call, slot, flat);
}

bool IsNzVecOperand(const ExprPtr& operand) {
  const auto type = As<TileType>(operand->GetType());
  if (!type || type->memory_space_ != ir::MemorySpace::Vec) return false;
  const auto view = ir::tile_view_semantics::GetEffectiveTileView(*type);
  return view.blayout == ir::TileLayout::col_major && view.slayout == ir::TileLayout::row_major;
}

bool UsesOrdinaryLayoutRepair(const Backend& backend, const la::LayoutAnalysis& graph,
                              const la::LayoutSite& site, const CallPtr& call) {
  const auto* spec = backend.GetTileLayoutSpec(call->op_->name_);
  if (!spec || spec->output_layout != ir::TileLayout::row_major) return false;
  for (size_t slot = 0; slot < call->args_.size(); ++slot) {
    const auto& operand = call->args_[slot];
    if (!IsNzVecOperand(operand)) continue;
    const auto type = As<TileType>(operand->GetType());
    const auto geometry = GetVecNzGeometry(type);
    if (slot >= spec->input_layouts.size() || spec->input_layouts[slot] != ir::TileLayout::row_major ||
        !geometry || geometry->representation.compact != ir::CompactMode::null) {
      return false;
    }
    const auto use = std::find_if(site.uses.begin(), site.uses.end(), [&](const auto& argument) {
      return argument.kind == la::UseKind::Argument && argument.slot == slot && argument.operand == operand &&
             !argument.workspace && argument.tensor;
    });
    if (use == site.uses.end()) return false;
    const auto& source = graph.tensors[*use->tensor];
    if (source.definition != operand || !source.storage.versions.Covers(use->observed)) return false;
    if (use->HasCurrentInitialization(source.storage.versions)) continue;
    const auto producer = As<ir::Call>(graph.sites[source.defined_at].invocation);
    if (producer && source.storage.fresh && source.storage.root == source.definition &&
        ir::core_affinity::ClassifyMoveDirection(producer) ==
            ir::core_affinity::CVDirection::CUBE_TO_VECTOR) {
      continue;  // Mixed expansion owns the inherited transport and its read.
    }
    // Keep the original resolved MemRef on the legacy repair path. A
    // sized binding is already resolved and never enters the addressed
    // writer. This path grants no initialization evidence.
    if (!type->memref_ || source.storage.memref != *type->memref_ ||
        source.storage.root != (*type->memref_)->base_ || source.storage.window ||
        (*type->memref_)->size_ < geometry->storage_bytes) {
      return false;
    }
  }
  // The original dense repair also sees inherited plain NZ descriptors
  // from boxed Cube receipts before mixed expansion. Leave that binding to
  // the ordinary resolver. A different result pitch or a rebound NZ input
  // still needs the configured access proof.
  try {
    const auto deduced = InferCall(call, call->args_);
    return SameTileAddressing(As<TileType>(call->GetType()), As<TileType>(deduced->GetType()));
  } catch (const TypeError&) {
    return false;
  } catch (const ValueError&) {
    return false;
  }
}

void CheckNativePointwiseOperands(const Backend& backend, const CallPtr& original, const CallPtr& routed, bool ordinary_repair) {
  CHECK_SPAN(!MayHaveConfiguredPointwise(backend, original) || ir::IsOp(original, "tile.move") ||
                 std::none_of(routed->args_.begin(), routed->args_.end(), IsNzVecOperand) ||
                 (ordinary_repair && original->args_ == routed->args_),
             routed->span_)
      << "Cannot prove full initialized Vec NZ operands for " << original->op_->name_;
}

struct FallbackPlan {
  std::unordered_set<const ir::Stmt*> ordinary_nz_repairs;
  std::unordered_map<const ir::Var*, TileTypePtr> flat_types;
  std::unordered_map<const ir::Var*, TileTypePtr> restore;
  std::unordered_map<const ir::Var*, MatchedPointwiseWriter> bounded_restores;
  std::unordered_set<const ir::Var*> blocked_restores;
  // Null means the original flat temporary cannot provide this version.
  std::unordered_map<const ir::Stmt*, std::map<size_t, const ir::Var*>> flat_arguments;
};

bool ReadOnlyUse(const la::LayoutSite& site, const la::LayoutUse& use) {
  if (const auto assign = As<ir::AssignStmt>(site.statement);
      assign && !site.invocation && use.kind == la::UseKind::Value && assign->value_ == use.operand &&
      ir::AsVarLike(use.operand)) {
    return true;  // The alias's own users are checked through the same root.
  }
  const auto call = As<ir::Call>(site.invocation);
  const auto* entry = call ? LookupOpEntry(call->op_) : nullptr;
  if (!entry || entry->GetIRStage() != ir::OpIRStage::Functional || site.opaque_execution ||
      use.kind != la::UseKind::Argument || use.workspace || use.slot >= call->args_.size() ||
      use.operand != call->args_[use.slot] || entry->GetOutputReusesInputArg() == use.slot) {
    return false;
  }
  return (entry->HasDeclaredArgEffect(use.slot) ||
          entry->GetExecutionMemoryAccessEvidence() == ir::ExecutionMemoryAccessEvidence::Functional) &&
         entry->GetArgEffect(use.slot, call->kwargs_) == ir::ArgEffect::Read;
}

std::unordered_set<const ir::Var*> ReadOnlyVfParameters(const la::LayoutAnalysis& graph) {
  std::unordered_set<const ir::Var*> read_only;
  std::vector<const ir::Var*> origins(graph.tensors.size(), nullptr);
  for (la::TensorId id = 0; id < graph.tensors.size(); ++id) {
    const auto& tensor = graph.tensors[id];
    const auto& site = graph.sites[tensor.defined_at];
    const auto& function = graph.regions[site.region].function;
    if (function->func_type_ != ir::FunctionType::VF) continue;
    if (site.boundary == la::Boundary::Entry && tensor.field.empty() &&
        function->param_directions_[tensor.result_slot] == ir::ParamDirection::In) {
      origins[id] = tensor.definition.get();
      read_only.insert(origins[id]);
    } else if (tensor.storage.alias_of) {
      origins[id] = origins[*tensor.storage.alias_of];
    }
    if (!origins[id]) continue;
    for (const auto& reader : tensor.users) {
      const auto& consumer = graph.sites[reader.site];
      if (!ReadOnlyUse(consumer, consumer.uses[reader.occurrence])) read_only.erase(origins[id]);
    }
  }
  return read_only;
}

void PlanFlatArguments(const Backend& backend, const la::LayoutAnalysis& graph, const Matches& matches,
                       FallbackPlan& plan) {
  std::unordered_map<const ir::Var*, la::TensorId> restored_roots;
  for (la::TensorId id = 0; id < graph.tensors.size(); ++id) {
    const auto& tensor = graph.tensors[id];
    if (tensor.storage.fresh && plan.restore.count(tensor.definition.get())) {
      restored_roots.emplace(tensor.storage.root.get(), id);
    }
  }
  if (plan.restore.empty()) return;

  // A fresh root that never escapes or receives a descriptor or data write
  // can cross an opaque scheduling barrier (such as a raw register scope).
  // Count effects through its aliases, including inside nested regions.
  const auto vf_inputs = ReadOnlyVfParameters(graph);
  std::unordered_map<const ir::Var*, la::SiteId> first_possible_change;
  for (const auto& tensor : graph.tensors) {
    const auto* root = tensor.storage.root.get();
    if (!restored_roots.count(root)) continue;
    for (const auto& reader : tensor.users) {
      const auto& site = graph.sites[reader.site];
      const auto& use = site.uses[reader.occurrence];
      if (ReadOnlyUse(site, use)) continue;
      const auto call = As<ir::Call>(site.invocation);
      if (call && As<ir::GlobalVar>(call->op_) && use.kind == la::UseKind::Argument &&
          use.slot < call->args_.size() && use.operand == call->args_[use.slot]) {
        const auto callee = graph.program->GetFunction(call->op_->name_);
        if (callee && use.slot < callee->params_.size() && vf_inputs.count(callee->params_[use.slot].get()))
          continue;
      }
      auto [change, inserted] = first_possible_change.emplace(root, reader.site);
      if (!inserted) change->second = std::min(change->second, reader.site);
    }
  }
  for (la::TensorId id = 0; id < graph.tensors.size(); ++id) {
    const auto& tensor = graph.tensors[id];
    const bool named = tensor.storage.memref && plan.restore.count(tensor.definition.get());
    const auto root = restored_roots.find(tensor.storage.root.get());
    if (!named && root == restored_roots.end()) continue;
    // A named slot can hold several SSA results. The proof always starts
    // from the result used by this reader, never the first write to a base.
    const auto origin = named ? id : root->second;
    const auto& value = graph.tensors[origin];
    const auto& definition = graph.sites[value.defined_at];
    const auto& flat_type = plan.restore.at(value.definition.get());
    for (const auto& reader : tensor.users) {
      const auto& site = graph.sites[reader.site];
      const auto& use = site.uses[reader.occurrence];
      const auto call = As<ir::Call>(site.invocation);
      const auto assign = As<ir::AssignStmt>(site.statement);
      const auto eval = As<ir::EvalStmt>(site.statement);
      if (matches.count(assign.get()) || !call ||
          (assign ? assign->value_ != call : !eval || eval->expr_ != call) || !ReadOnlyUse(site, use) ||
          !RequiresFlatArgument(backend, call, use.slot, flat_type)) {
        continue;
      }
      const bool same_region = site.region == definition.region && value.defined_at < reader.site;
      const bool same_descriptor = ir::structural_equal(tensor.descriptor, value.descriptor);
      // The arithmetic itself defines the valid payload. Forwarding its
      // result needs a version check, regardless of the pricing interval or
      // of later users that might cause the original root to escape.
      const auto& region = graph.regions[site.region];
      const bool observed_versions = !region.enclosing_site || region.allows_local_choices;
      const bool current = observed_versions && id == origin && use.observed.data &&
                           (!named || value.storage.versions.data == use.observed.data) &&
                           value.storage.versions.Covers(use.observed);
      const auto change = first_possible_change.find(tensor.storage.root.get());
      // In an unmodeled loop a later write can precede a read in another
      // iteration. Use an independent immutability proof there.
      const bool unchanged = !named && (change == first_possible_change.end() ||
                                        (observed_versions && reader.site < change->second));
      const bool direct_value = !tensor.storage.window && use.operand == tensor.definition;
      const auto* source = same_region && same_descriptor && direct_value && (current || unchanged)
                               ? value.definition.get()
                               : nullptr;
      auto [argument, inserted] = plan.flat_arguments[site.statement.get()].emplace(use.slot, source);
      if (!inserted && argument->second != source) argument->second = nullptr;
      if (!argument->second) plan.blocked_restores.insert(value.definition.get());
    }
  }
}

// Plan the descriptor changes before rewriting. An inherited descriptor or
// structured port group can change only as a unit. An unavailable definition
// or an opaque use pins its connected descriptors in one monotone traversal.
FallbackPlan PlanFallbacks(const Backend& backend, const la::LayoutAnalysis& graph, const Matches& matches) {
  const auto count = graph.tensors.size();
  std::vector<TileTypePtr> flat(count);
  std::vector<bool> defined(count);
  std::vector<bool> fixed(count);
  std::vector<TileTypePtr> arithmetic(count);
  std::vector<std::vector<la::TensorId>> coupled(count);
  std::unordered_map<const ir::Var*, la::TensorId> values;
  for (la::TensorId id = 0; id < count; ++id) {
    const auto& tensor = graph.tensors[id];
    flat[id] = FlatAlternative(tensor);
    if (tensor.field.empty()) values.emplace(tensor.definition.get(), id);
  }
  const auto couple = [&](auto a, auto b) {
    coupled[a].push_back(b);
    coupled[b].push_back(a);
  };
  const auto port = [&](const VarPtr& var) -> std::optional<la::TensorId> {
    const auto found = values.find(var.get());
    return found == values.end() ? std::nullopt : std::optional{found->second};
  };
  for (const auto& site : graph.sites) {
    const auto& region = graph.regions[site.region];
    const auto assign = As<ir::AssignStmt>(site.statement);
    const auto call = As<ir::Call>(site.invocation);
    // Yield sites may reuse the body's statement pointer. Only its actual
    // definition site has an SSA result or an invocation.
    const auto output = assign && site.results.size() == 1 && graph.tensors[site.results[0]].field.empty()
                            ? std::optional{site.results[0]}
                            : std::nullopt;
    if (site.boundary == la::Boundary::LoopEntry) {
      const auto loop = As<ir::LoopStmt>(graph.sites[*region.enclosing_site].statement);
      for (const auto id : site.results) {
        if (!flat[id]) continue;
        if (const auto result = port(loop->return_vars_[graph.tensors[id].result_slot])) {
          couple(id, *result);
          defined[id] = true;
          defined[*result] = true;
        }
      }
    }

    std::vector<la::TensorId> arguments;
    bool recoverable_arguments = true;
    auto args = call ? call->args_ : std::vector<ExprPtr>{};
    for (const auto& use : site.uses) {
      if (use.kind == la::UseKind::Yield || use.kind == la::UseKind::Value) {
        const auto loop = As<ir::LoopStmt>(site.statement);
        const auto owner = use.kind == la::UseKind::Yield && region.enclosing_site
                               ? As<ir::ControlFlowStmt>(graph.sites[*region.enclosing_site].statement)
                               : nullptr;
        const auto control = use.kind == la::UseKind::Yield ? owner : loop;
        if (control && use.slot < control->return_vars_.size()) {
          if (const auto result = port(control->return_vars_[use.slot])) {
            defined[*result] = true;
            if (use.tensor && ir::AsVarLike(use.operand) &&
                SameTileAddressing(graph.tensors[*result].descriptor,
                                   graph.tensors[*use.tensor].descriptor)) {
              couple(*result, *use.tensor);
              continue;
            }
            fixed[*result] = true;
          }
        } else if (output && use.tensor && assign->value_ == use.operand && ir::AsVarLike(use.operand) &&
                   SameTileAddressing(graph.tensors[*output].descriptor,
                                      graph.tensors[*use.tensor].descriptor)) {
          couple(*output, *use.tensor);
          defined[*output] = true;
          continue;
        }
      }
      if (!use.tensor || !flat[*use.tensor]) continue;
      if (matches.count(assign.get())) {
        // A selected writer must see the arguments used in its checked
        // access plan. Fallback cannot alter their addressing underneath it.
        fixed[*use.tensor] = true;
        continue;
      }
      if (call && !site.opaque_execution && !use.workspace && use.kind == la::UseKind::Argument &&
          use.slot < args.size() && use.operand == call->args_[use.slot] && ir::AsVarLike(use.operand) &&
          AcceptsFlatArgument(backend, call, use.slot, flat[*use.tensor])) {
        if (!IsFlatStore(call, use.slot, flat[*use.tensor])) {
          arguments.push_back(*use.tensor);
          const auto root = port(graph.tensors[*use.tensor].storage.root);
          recoverable_arguments &=
              root && arithmetic[*root] && RequiresFlatArgument(backend, call, use.slot, flat[*use.tensor]);
          args[use.slot] = std::make_shared<ir::Var>("input", flat[*use.tensor], use.operand->span_);
        }
      } else {
        fixed[*use.tensor] = true;
      }
    }
    if (!call || (!output && arguments.empty())) continue;
    const auto* entry = LookupOpEntry(call->op_);
    if (!entry || entry->GetIRStage() != ir::OpIRStage::Functional || entry->RequiresExplicitType()) {
      for (const auto id : arguments) fixed[id] = true;
      continue;
    }
    const bool pointwise = output && MayHaveConfiguredPointwise(backend, call) && !ir::IsOp(call, "tile.move") &&
                           !matches.count(assign.get()) && !entry->GetOutputReusesInputArg();
    const auto named = pointwise ? DeferredNzDestination(graph.tensors[*output].descriptor) : nullptr;
    const bool candidate = pointwise && (graph.tensors[*output].storage.fresh || named);
    if (!candidate && arguments.empty()) continue;
    bool accepted = false;
    try {
      const auto before = InferCall(call, call->args_);
      const auto after = InferCall(call, args);
      const auto result = As<TileType>(call->GetType());
      const auto deduced = As<TileType>(after->GetType());
      const auto inherited = ChangedInheritedTile(result, before->GetType(), deduced);
      if (candidate && named && arguments.empty() && SameTileDomain(named, deduced) &&
          FullDenseVec(deduced)) {
        // Read the arithmetic operands into a distinct flat allocation
        // before writing the named slot, which may share a declared base.
        arithmetic[*output] = deduced;
        fixed[*output] = true;
        accepted = true;
      } else if (candidate && flat[*output] && SameTileDomain(result, deduced) &&
                 ir::tile_view_semantics::GetEffectiveTileView(*flat[*output]) ==
                     ir::tile_view_semantics::GetEffectiveTileView(*deduced)) {
        defined[*output] = true;
        if (inherited && !recoverable_arguments) {
          // Keep native layout inference coupled to its operands. A pinned
          // input without a computed flat value still needs ordinary repair.
          couple(*output, arguments.front());
        } else {
          // A separately constrained output can require a restore. A
          // flat-only read of a recovered operand can follow its flat
          // version even when the original operand stays NZ.
          arithmetic[*output] = flat[*output];
        }
        accepted = true;
      } else if (inherited && output && flat[*output] && ir::structural_equal(inherited, flat[*output])) {
        defined[*output] = true;
        const auto* layouts = backend.GetTileLayoutSpec(call->op_->name_);
        if (recoverable_arguments && !arguments.empty() && graph.tensors[*output].storage.fresh && layouts &&
            layouts->output_layout == ir::TileLayout::row_major) {
          arithmetic[*output] = flat[*output];
        } else if (!arguments.empty()) {
          couple(*output, arguments.front());
        }
        accepted = true;
      } else if (!inherited && SameTileDomain(result, deduced) &&
                 ir::structural_equal(before->GetType(), deduced)) {
        accepted = true;
      }
    } catch (const TypeError&) {
      // The original ordered operands remain legal when this trial is rejected.
    } catch (const ValueError&) {
    }
    if (!accepted) {
      for (const auto id : arguments) fixed[id] = true;
    } else {
      for (size_t i = 1; i < arguments.size(); ++i) couple(arguments.front(), arguments[i]);
    }
  }
  std::vector<la::TensorId> pending;
  for (la::TensorId id = 0; id < count; ++id) {
    fixed[id] = fixed[id] || !defined[id] || !flat[id];
    if (fixed[id]) pending.push_back(id);
  }
  for (size_t next = 0; next < pending.size(); ++next) {
    for (const auto id : coupled[pending[next]]) {
      if (fixed[id]) continue;
      fixed[id] = true;
      pending.push_back(id);
    }
  }
  FallbackPlan plan;
  for (const auto& site : graph.sites) {
    const auto assign = As<ir::AssignStmt>(site.statement);
    const auto call = As<ir::Call>(site.invocation);
    if (assign && call && !matches.count(assign.get()) && MayHaveConfiguredPointwise(backend, call) &&
        std::any_of(call->args_.begin(), call->args_.end(), IsNzVecOperand) &&
        UsesOrdinaryLayoutRepair(backend, graph, site, call)) {
      plan.ordinary_nz_repairs.insert(assign.get());
    }
  }
  const la::LayoutOperationEvidence evidence(graph);
  for (la::TensorId id = 0; id < count; ++id) {
    const auto& value = graph.tensors[id];
    if (!fixed[id]) {
      plan.flat_types.emplace(value.definition.get(), flat[id]);
    } else if (arithmetic[id]) {
      plan.restore.emplace(value.definition.get(), arithmetic[id]);
      const auto move =
          MakeVecNzMove(std::make_shared<ir::Var>("flat", arithmetic[id], value.definition->span_),
                        value.descriptor, value.definition->span_);
      const auto& execution = evidence.Context(graph.sites[value.defined_at].region);
      if (auto match = MatchConfiguredPointwise(backend, RestoreGeometryCall(move), execution)) {
        plan.bounded_restores.emplace(value.definition.get(), std::move(*match));
      }
    }
  }
  PlanFlatArguments(backend, graph, matches, plan);
  return plan;
}

class ConfiguredPointwiseLowering final : public ir::IRMutator {
 public:
  ConfiguredPointwiseLowering(const Backend& backend, const ir::Program& program, const Matches& matches,
                              const FallbackPlan& fallback, const DnLoadPacks& dn_loads)
      : backend_(backend), matches_(matches), fallback_(fallback), dn_loads_(dn_loads) {
    for (const auto& [symbol, function] : program.functions_) globals_.insert(symbol->name_);
  }

  ir::ProgramPtr Run(const ir::ProgramPtr& program) {
    const auto lowered = VisitProgram(program);
    if (changed_functions_.empty()) return lowered;
    changed_functions_.insert(changed_functions_.end(), helpers_.begin(), helpers_.end());
    ir::PropertyVerifierRegistry::GetInstance().VerifyOrThrow(
        {ir::IRProperty::AssignTypeSymmetry, ir::IRProperty::TileTypeCoherence},
        std::make_shared<ir::Program>(changed_functions_, program->name_, program->span_));

    if (helpers_.empty()) return lowered;
    auto result = ir::MutableCopy(lowered);
    for (const auto& helper : helpers_) {
      result->functions_.emplace(std::make_shared<ir::GlobalVar>(helper->name_), helper);
    }
    return result;
  }

 private:
  FunctionPtr VisitFunction(const FunctionPtr& function) override {
    if (!ir::IsInCoreType(function->func_type_) || !function->body_) return function;
    locals_.clear();
    suffixes_.clear();
    for (const auto& param : function->params_) locals_.insert(param->name_hint_);
    for (const auto& var : ir::transform_utils::CollectDefVars(function->body_))
      locals_.insert(var->name_hint_);
    const auto lowered = IRMutator::VisitFunction(function);
    if (lowered != function) changed_functions_.push_back(lowered);
    return lowered;
  }

  ExprPtr ForwardFlatArguments(const ir::Stmt& statement, const ExprPtr& value) {
    const auto forwarding = fallback_.flat_arguments.find(&statement);
    if (forwarding == fallback_.flat_arguments.end()) return value;
    auto result = ir::MutableCopy(As<ir::Call>(value));
    for (const auto& [slot, source] : forwarding->second) {
      CHECK_SPAN(source, value->span_)
          << result->op_->name_ << " requires the current flat value of its authored Vec NZ source"
          << " at argument " << slot;
      result->args_[slot] = flat_results_.at(source);
    }
    return result;
  }

  StmtPtr VisitStmt_(const ir::EvalStmtPtr& statement) override {
    const auto remapped = As<ir::EvalStmt>(IRMutator::VisitStmt_(statement));
    const auto forwarded = ForwardFlatArguments(*statement, remapped->expr_);
    if (forwarded == remapped->expr_) return remapped;
    auto updated = ir::MutableCopy(remapped);
    updated->expr_ = forwarded;
    return updated;
  }

  ExprPtr VisitVarDefinition(const VarPtr& var) override {
    const auto mapped = IRMutator::VisitVarDefinition(var);
    const auto type = fallback_.flat_types.find(var.get());
    if (type == fallback_.flat_types.end()) return mapped;
    if (const auto carry = As<ir::IterArg>(mapped)) {
      return std::make_shared<ir::IterArg>(carry->name_hint_, type->second, carry->initValue_, carry->span_);
    }
    const auto updated = std::make_shared<ir::Var>(var->name_hint_, type->second, var->span_);
    var_remap_[var.get()] = updated;
    return updated;
  }

  StmtPtr VisitStmt_(const ir::AssignStmtPtr& assign) override {
    if (const auto load = dn_loads_.find(assign.get()); load != dn_loads_.end()) {
      return EmitDnLoadPack(assign, load->second);
    }
    auto remapped = As<ir::AssignStmt>(IRMutator::VisitStmt_(assign));
    const auto forwarded = ForwardFlatArguments(*assign, remapped->value_);
    if (forwarded != remapped->value_) {
      auto updated = ir::MutableCopy(remapped);
      updated->value_ = forwarded;
      remapped = std::move(updated);
    }
    const auto call = As<ir::Call>(remapped->value_);
    if (!call) return remapped;
    const auto original = As<ir::Call>(assign->value_);
    const bool ordinary_repair = fallback_.ordinary_nz_repairs.count(assign.get()) != 0;
    if (remapped->var_->GetType() != assign->var_->GetType()) {
      if (original) CheckNativePointwiseOperands(backend_, original, call, ordinary_repair);
      auto updated = ir::MutableCopy(remapped);
      updated->value_ = WithResult(call, remapped->var_->GetType());
      return updated;
    }
    if (const auto restore = fallback_.restore.find(assign->var_.get()); restore != fallback_.restore.end()) {
      if (original) CheckNativePointwiseOperands(backend_, original, call, ordinary_repair);
      const auto name =
          ir::auto_name::ReserveUniqueName(assign->var_->name_hint_ + "_flat", locals_, &suffixes_);
      const auto flat = std::make_shared<ir::Var>(name, restore->second, call->span_);
      flat_results_.emplace(assign->var_.get(), flat);
      const auto arithmetic =
          std::make_shared<ir::AssignStmt>(flat, WithResult(call, restore->second), assign->span_);
      const auto move = MakeVecNzMove(flat, As<TileType>(assign->var_->GetType()), call->span_);
      const auto pack = DescribeA5VecNzPack(backend_, RestoreGeometryCall(move));
      CHECK_SPAN(pack, call->span_) << call->op_->name_ << " cannot restore its authored Vec NZ layout";
      StmtPtr write = std::make_shared<ir::AssignStmt>(assign->var_, move, assign->span_);
      if (!pack->reads_within_tile) {
        const auto match = fallback_.bounded_restores.find(assign->var_.get());
        CHECK_SPAN(match != fallback_.bounded_restores.end(), call->span_)
            << call->op_->name_ << " cannot restore its authored Vec NZ layout with a bounded read";
        write = EmitWriter(As<ir::AssignStmt>(write), move, match->second);
      }
      return std::make_shared<ir::SeqStmts>(std::vector<StmtPtr>{arithmetic, write}, assign->span_);
    }
    const auto found = matches_.find(assign.get());
    if (found == matches_.end() && original) CheckNativePointwiseOperands(backend_, original, call, ordinary_repair);
    const auto destination = As<TileType>(remapped->var_->GetType());
    if (found == matches_.end() && destination && destination->memref_ && MayHaveConfiguredPointwise(backend_, call) &&
        !ir::IsOp(call, "tile.move")) {
      const auto& memory = **destination->memref_;
      const auto bytes =
          ir::utils::StaticPhysicalAllocationBytes(destination, ir::MemorySpace::Vec, backend_);
      CHECK_SPAN(!bytes || memory.size_ == 0 || memory.size_ >= *bytes, call->span_)
          << "Declared Vec NZ backing has " << memory.size_ << " bytes but needs " << *bytes;
      CHECK_SPAN(false, call->span_)
          << call->op_->name_ << " cannot restore its authored Vec NZ layout into the declared backing";
    }
    return found == matches_.end() ? remapped : EmitWriter(remapped, call, found->second);
  }

  StmtPtr EmitDnLoadPack(const ir::AssignStmtPtr& assign, const DnLoadPack& plan) {
    const auto call = As<ir::Call>(VisitExpr(assign->value_));
    const auto& span = assign->span_;
    const auto name = [&](const char* base) {
      return ir::auto_name::ReserveUniqueName(base, locals_, &suffixes_);
    };
    const auto native = std::make_shared<ir::Var>(name("dn_load"), plan.native_load, span);
    const auto view = std::make_shared<ir::Var>(name("dn_load_view"), plan.transpose_view, span);
    const auto& registry = ir::OpRegistry::GetInstance();
    const auto transposed = registry.Create("tile.transpose_view", {native}, {}, span);
    std::vector<StmtPtr> statements{
        std::make_shared<ir::AssignStmt>(native, WithResult(call, plan.native_load), span),
        std::make_shared<ir::AssignStmt>(view, transposed, span)};
    auto replacement = ir::MutableCopy(assign);
    if (plan.writer) {
      const auto packed = std::make_shared<ir::Var>(assign->var_->name_hint_, plan.result, span);
      const auto copy = MakeVecNzMove(view, plan.result, span);
      replacement->var_ = packed;
      replacement->value_ = copy;
      var_remap_[assign->var_.get()] = packed;
      statements.push_back(EmitWriter(replacement, copy, *plan.writer));
    } else {
      const auto scratch = std::make_shared<ir::Var>(name("dn_load_scratch"), plan.scratch->GetType(), span);
      statements.push_back(std::make_shared<ir::AssignStmt>(scratch, plan.scratch, span));
      const auto transpose = registry.Create(
          "tile.transpose", {view, ir::MakeIndexConst(0, span), ir::MakeIndexConst(1, span), scratch}, {},
          span);
      replacement->value_ = WithResult(transpose, plan.result);
      statements.push_back(replacement);
    }
    return std::make_shared<ir::SeqStmts>(std::move(statements), span);
  }

  StmtPtr EmitWriter(const ir::AssignStmtPtr& assign, const CallPtr& call,
                     const MatchedPointwiseWriter& match) {
    const auto helper_name =
        ir::auto_name::ReserveUniqueName("configured_pointwise_vf", globals_, &global_suffixes_);
    auto writer = MakeWriter(backend_, call, match).Build(helper_name);
    INTERNAL_CHECK_SPAN(writer, call->span_) << "Configured pointwise match failed register emission";
    const auto destination_name =
        ir::auto_name::ReserveUniqueName("configured_pointwise_destination", locals_, &suffixes_);
    const auto type = As<TileType>(call->GetType());
    const auto destination = std::make_shared<ir::Var>(destination_name, type, call->span_);
    const auto create = std::make_shared<ir::Call>(
        ir::OpRegistry::GetInstance().GetOp("tile.create"),
        std::vector<ExprPtr>{std::make_shared<ir::MakeTuple>(type->shape_, call->span_)},
        Kwargs{{"target_memory", ir::MemorySpace::Vec}, {"dtype", type->dtype_}}, type, call->span_);
    auto args = call->args_;
    args.push_back(destination);
    auto replacement = ir::MutableCopy(assign);
    replacement->value_ =
        std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>(helper_name), std::move(args), Kwargs{},
                                   call->attrs_, type, call->span_);
    helpers_.push_back(std::move(writer));
    return std::make_shared<ir::SeqStmts>(
        std::vector<StmtPtr>{std::make_shared<ir::AssignStmt>(destination, create, call->span_), replacement},
        assign->span_);
  }

  const Backend& backend_;
  const Matches& matches_;
  const FallbackPlan& fallback_;
  const DnLoadPacks& dn_loads_;
  std::unordered_map<const ir::Var*, VarPtr> flat_results_;
  std::set<std::string> globals_;
  std::set<std::string> locals_;
  ir::auto_name::NameSuffixCursors global_suffixes_;
  ir::auto_name::NameSuffixCursors suffixes_;
  std::vector<FunctionPtr> helpers_;
  std::vector<FunctionPtr> changed_functions_;
};

struct ConfiguredEligibility {
  Matches matches;
  std::unordered_set<const ir::Var*> reader_rejections;
};

// A structural NZ read grant for another configured pointwise call is
// conditional on that reader surviving its own eligibility checks. Reject
// each connected group of dependent matches once, then plan ordinary
// fallback with a stable set of writer bindings.
void RejectIncompleteNzChains(const la::LayoutAnalysis& graph,
                              const std::vector<std::vector<bool>>& direct_uses,
                              ConfiguredEligibility& eligibility) {
  std::vector<std::vector<la::SiteId>> dependent(graph.sites.size());
  std::vector<la::SiteId> rejected;
  std::vector<bool> pending(graph.sites.size());
  auto reject = [&](la::SiteId id) {
    if (pending[id]) return;
    pending[id] = true;
    rejected.push_back(id);
  };
  for (const auto& tensor : graph.tensors) {
    const auto& writer = graph.sites[tensor.defined_at];
    const auto assign = As<ir::AssignStmt>(writer.statement);
    if (!eligibility.matches.count(assign.get()) || ir::IsOp(As<ir::Call>(writer.invocation), "tile.move")) {
      continue;
    }
    for (const auto& user : tensor.users) {
      const auto& reader = graph.sites[user.site];
      const auto& grants = direct_uses[user.site];
      if (user.occurrence >= grants.size() || !grants[user.occurrence] || !reader.access ||
          !std::holds_alternative<ir::PointwiseSiteAccess>(*reader.access)) {
        continue;
      }
      const auto reader_assign = As<ir::AssignStmt>(reader.statement);
      if (!eligibility.matches.count(reader_assign.get())) {
        reject(tensor.defined_at);
        continue;
      }
      // Either endpoint may become ordinary. The reader can no longer use
      // the proof supplied by this writer, and the writer cannot keep its
      // NZ result for a reader that has fallen back.
      dependent[tensor.defined_at].push_back(user.site);
      dependent[user.site].push_back(tensor.defined_at);
    }
  }
  for (size_t head = 0; head < rejected.size(); ++head) {
    const auto id = rejected[head];
    const auto assign = As<ir::AssignStmt>(graph.sites[id].statement);
    eligibility.matches.erase(assign.get());
    eligibility.reader_rejections.insert(assign->var_.get());
    for (auto neighbor : dependent[id]) reject(neighbor);
  }
}

ConfiguredEligibility AnalyzeConfiguredPointwise(const Backend& backend, const la::LayoutAnalysis& graph) {
  la::LayoutOperationEvidence evidence(graph);
  std::vector<std::vector<bool>> direct_uses(graph.sites.size());
  std::vector<bool> check_reader(graph.sites.size());
  for (const auto& tensor : graph.tensors) {
    const auto writer = As<ir::Call>(graph.sites[tensor.defined_at].invocation);
    if (!writer || !MayHaveConfiguredPointwise(backend, writer)) continue;
    for (const auto& reader : tensor.users) check_reader[reader.site] = true;
  }
  // Inspect reader structure without relying on any configured producer's
  // publication. Use the actual argument type and transfer geometry here.
  const auto* implementation = backend.GetExtension<LayoutImplementation>();
  if (implementation) {
    for (la::SiteId id = 0; id < graph.sites.size(); ++id) {
      if (check_reader[id]) direct_uses[id] = evidence.InspectConfiguredReader(id, *implementation);
    }
  }

  ConfiguredEligibility eligibility;
  for (la::SiteId id = 0; id < graph.sites.size(); ++id) {
    evidence.Begin(id);
    const auto& site = graph.sites[id];
    const auto call = As<ir::Call>(site.invocation);
    const auto assign = As<ir::AssignStmt>(site.statement);
    if (!call || !assign || site.opaque_execution || !LookupOpEntry(call->op_)) continue;
    std::optional<la::TensorId> output;
    auto facts = evidence.ForCall(id, call, output);
    if (!output) continue;
    facts.ordinary_only = true;
    const bool inputs_defined = evidence.InputsDefined(id, facts);
    auto match =
        facts.output && facts.output->fresh && ir::structural_equal(assign->var_->GetType(), call->GetType())
            ? MatchConfiguredPointwise(backend, call, facts.context)
            : std::nullopt;
    if (match) {
      bool proved_backing = true;
      for (size_t slot = 0; slot < match->nz_inputs.size(); ++slot) {
        if (!match->nz_inputs[slot]) continue;
        const auto& input = facts.inputs[slot];
        proved_backing &= input.tensor && input.tensor->fresh &&
                          input.initialization == layout::OperandInitialization::Defined;
      }
      if (!proved_backing) match.reset();
    }
    if (match) {
      const layout::OrdinaryEvidence configured{
          {match->geometry.storage_bytes}, layout::kNoExtraWorkspace, true};
      if (evidence.CanPublish(id, *output, facts, configured, inputs_defined)) {
        // A bounded pack implements an exact authored move. Its readers keep
        // the descriptor and allocation contract they had before lowering.
        if (ir::IsOp(call, "tile.move") || la::ConfiguredResultReadersAccept(graph, *output, direct_uses)) {
          evidence.Publish(id, *output, facts, configured, inputs_defined);
          eligibility.matches.emplace(assign.get(), std::move(*match));
          continue;
        }
        eligibility.reader_rejections.insert(assign->var_.get());
      }
    }
    const auto ordinary = DescribeAscendOrdinaryOperation(backend, call, assign->var_, facts);
    evidence.Publish(id, *output, facts, ordinary, inputs_defined);
    evidence.PublishPadding(*output);
  }
  RejectIncompleteNzChains(graph, direct_uses, eligibility);
  return eligibility;
}

void DescribeFlatTile(layout::TensorFacts& facts, const TileTypePtr& flat) {
  const auto view = ir::tile_view_semantics::GetEffectiveTileView(*flat);
  facts.declared = {*flat->memory_space_, view.blayout, view.slayout, view.fractal, 0, view.pad,
                    view.compact};
}

layout::OrdinaryEvidence DescribeRestoredPointwise(const Backend& backend, const CallPtr& call,
                                                   const TileTypePtr& physical, const TileTypePtr& flat,
                                                   layout::OperationFacts facts, bool forwarded,
                                                   bool bounded) {
  const auto move =
      MakeVecNzMove(std::make_shared<ir::Var>("flat", flat, call->span_), physical, call->span_);
  const auto pack = DescribeA5VecNzPack(backend, RestoreGeometryCall(move));
  if (!pack || (!pack->reads_within_tile && !bounded)) return {};
  layout::OrdinaryEvidence ordinary{{pack->geometry.storage_bytes}, {}};
  // The arithmetic destination is scratch only when all of its uses end
  // here. A forwarded argument prolongs the actual allocation.
  if (forwarded) return ordinary;
  auto scratch = ir::utils::StaticPhysicalAllocationBytes(flat, ir::MemorySpace::Vec, backend);
  if (!scratch || !facts.output) return ordinary;
  DescribeFlatTile(*facts.output, flat);
  const auto column = DescribeOrdinaryColumnBroadcast(*call, flat);
  std::optional<uint64_t> native_workspace;
  if (column && !column->fused_op) {
    const auto row = As<TileType>(call->args_[column->row_operand]->GetType());
    const auto matrix = As<TileType>(call->args_[1 - column->row_operand]->GetType());
    const auto expanded = DescribeOrderedColumnExpansion(matrix, row, flat);
    if (expanded)
      native_workspace = ir::utils::StaticPhysicalAllocationBytes(expanded, ir::MemorySpace::Vec, backend);
  } else {
    const auto flat_result = std::make_shared<ir::Var>("flat", flat, call->span_);
    const auto native = DescribeAscendOrdinaryOperation(backend, WithResult(call, flat), flat_result, facts);
    const auto workspace = native.memory.workspace;
    if (workspace && (!workspace->bytes || workspace->space == ir::MemorySpace::Vec)) {
      native_workspace = workspace->bytes;
    }
  }
  if (native_workspace && *native_workspace <= std::numeric_limits<uint64_t>::max() - *scratch) {
    ordinary.memory.workspace = layout::FixedWorkspace{ir::MemorySpace::Vec, *scratch + *native_workspace};
  }
  return ordinary;
}

}  // namespace

std::optional<std::vector<bool>> CheckConfiguredPointwiseResults(const Backend& backend,
                                                                 const ir::ProgramPtr& program,
                                                                 const std::vector<VarPtr>& results) {
  if (!program) return std::nullopt;
  if (results.empty()) return std::vector<bool>{};
  const auto eligibility = AnalyzeConfiguredPointwise(backend, la::AnalyzeLayout(program));
  std::unordered_set<const ir::Var*> lowered;
  for (const auto& [assign, match] : eligibility.matches) lowered.insert(assign->var_.get());
  std::vector<bool> verdicts;
  verdicts.reserve(results.size());
  for (const auto& result : results) {
    if (lowered.count(result.get())) {
      verdicts.push_back(true);
    } else if (eligibility.reader_rejections.count(result.get())) {
      verdicts.push_back(false);
    } else {
      return std::nullopt;
    }
  }
  return verdicts;
}

std::vector<std::optional<layout::ConfiguredOrdinaryEvidence>> AnalyzeConfiguredPointwiseOrdinary(
    const Backend& backend, const la::LayoutAnalysis& graph) {
  const bool has_configurations = std::any_of(graph.sites.begin(), graph.sites.end(), [&](const auto& site) {
    const auto call = As<ir::Call>(site.invocation);
    return call && (MayHaveConfiguredPointwise(backend, call) || MayHaveDnVecLoad(call));
  });
  if (!has_configurations) return {};

  const auto dn_loads = PlanDnLoadPacks(backend, graph);
  const auto eligibility = AnalyzeConfiguredPointwise(backend, graph);
  const auto fallback = PlanFallbacks(backend, graph, eligibility.matches);
  std::unordered_set<const ir::Var*> forwarded;
  for (const auto& [stmt, arguments] : fallback.flat_arguments) {
    for (const auto& [slot, source] : arguments) {
      if (source) forwarded.insert(source);
    }
  }
  la::LayoutOperationEvidence types(graph);
  std::vector<std::optional<layout::ConfiguredOrdinaryEvidence>> ordinary(graph.sites.size());
  for (const auto& [assignment, load] : dn_loads) {
    for (const auto& [site, reader] : load.readers)
      ordinary[site] = layout::ConfiguredOrdinaryEvidence{reader};
  }
  for (la::SiteId id = 0; id < graph.sites.size(); ++id) {
    if (ordinary[id]) continue;
    const auto& site = graph.sites[id];
    const auto call = As<ir::Call>(site.invocation);
    if (!call || site.opaque_execution || !LookupOpEntry(call->op_)) continue;
    const auto assign = As<ir::AssignStmt>(site.statement);
    const auto result = assign ? assign->var_ : nullptr;
    if (const auto load = dn_loads.find(assign.get()); load != dn_loads.end()) {
      const auto& plan = load->second;
      // The view aliases staging. This ordinary repair preserves the
      // authored uses. The original load is still an incompatible DMA
      // binding on the selection snapshot and cannot prove new reads.
      ordinary[id] = layout::ConfiguredOrdinaryEvidence{
          {{plan.result_bytes},
           {{layout::FixedWorkspace{ir::MemorySpace::Vec, plan.workspace_bytes}}},
           false}};
      continue;
    }
    if (const auto matched = eligibility.matches.find(assign.get()); matched != eligibility.matches.end()) {
      ordinary[id] = layout::ConfiguredOrdinaryEvidence{
          {{matched->second.geometry.storage_bytes}, layout::kNoExtraWorkspace, true}, true};
      continue;
    }
    const auto restore = fallback.restore.find(result.get());
    const auto flat_output = fallback.flat_types.find(result.get());
    const auto flat_arguments = fallback.flat_arguments.find(site.statement.get());
    const bool retyped_input = std::any_of(call->args_.begin(), call->args_.end(), [&](const auto& arg) {
      return fallback.flat_types.count(ir::AsVarLike(arg).get()) != 0;
    });
    if (restore == fallback.restore.end() && flat_output == fallback.flat_types.end() &&
        flat_arguments == fallback.flat_arguments.end() && !retyped_input) {
      if (MayHaveConfiguredPointwise(backend, call) && !ir::IsOp(call, "tile.move")) {
        ordinary[id] = layout::ConfiguredOrdinaryEvidence{};
      }
      continue;
    }
    auto rebound = ir::MutableCopy(call);
    auto assigned = result;
    std::optional<la::TensorId> output;
    auto facts = types.ForCall(id, call, output);
    facts.ordinary_only = true;
    if (flat_arguments != fallback.flat_arguments.end()) {
      bool current = true;
      for (const auto& [slot, source] : flat_arguments->second) {
        if (!source) {
          current = false;
          break;
        }
        const auto& type = fallback.restore.at(source);
        rebound->args_[slot] = std::make_shared<ir::Var>(source->name_hint_, type, source->span_);
        if (facts.inputs[slot].tensor) DescribeFlatTile(*facts.inputs[slot].tensor, type);
      }
      if (!current) {
        ordinary[id] = layout::ConfiguredOrdinaryEvidence{};
        continue;
      }
    }
    for (size_t i = 0; i < call->args_.size(); ++i) {
      const auto input = ir::AsVarLike(call->args_[i]);
      const auto selected = fallback.flat_types.find(input.get());
      if (selected == fallback.flat_types.end()) continue;
      rebound->args_[i] = std::make_shared<ir::Var>(input->name_hint_, selected->second, input->span_);
      if (facts.inputs[i].tensor) DescribeFlatTile(*facts.inputs[i].tensor, selected->second);
    }
    if (restore != fallback.restore.end()) {
      ordinary[id] = layout::ConfiguredOrdinaryEvidence{
          fallback.blocked_restores.count(result.get())
              ? layout::OrdinaryEvidence{}
              : DescribeRestoredPointwise(backend, rebound, As<TileType>(result->GetType()), restore->second,
                                          facts, forwarded.count(result.get()),
                                          fallback.bounded_restores.count(result.get()))};
      continue;
    }
    CallPtr actual = rebound;
    if (flat_output != fallback.flat_types.end()) {
      assigned = std::make_shared<ir::Var>(result->name_hint_, flat_output->second, result->span_);
      actual = WithResult(rebound, flat_output->second);
      if (facts.output) DescribeFlatTile(*facts.output, flat_output->second);
    }
    auto description = DescribeAscendOrdinaryOperation(backend, actual, assigned, facts);
    // The instance still models the authored descriptor at this fixed site.
    description.defines_valid_result = false;
    ordinary[id] = layout::ConfiguredOrdinaryEvidence{description};
  }
  return ordinary;
}

ir::Pass LowerConfiguredPointwise(const Backend& backend) {
  return ir::pass::CreateProgramPass(
      [&backend](const ir::ProgramPtr& program) -> ir::ProgramPtr {
        bool found = false;
        std::shared_ptr<ir::Program> prepared;
        for (const auto& [symbol, function] : program->functions_) {
          if (!ir::IsInCoreType(function->func_type_) || !function->body_) continue;
          ConfiguredPointwiseDetector detector(backend);
          detector.VisitStmt(function->body_);
          if (!detector.found) continue;
          found = true;
          // Bind the ordinary external read before new VF calls make the
          // whole-domain FIFO inventory opaque.
          const auto repaired = ir::RepairBorrowedBackendInputs(function, backend);
          if (repaired != function) {
            if (!prepared) prepared = ir::MutableCopy(program);
            prepared->functions_.at(symbol) = repaired;
          }
        }
        if (!found) return program;

        const ir::ProgramPtr source = prepared ? prepared : program;
        const auto graph = la::AnalyzeLayout(source);
        const auto eligibility = AnalyzeConfiguredPointwise(backend, graph);
        const auto& matches = eligibility.matches;
        return ConfiguredPointwiseLowering(backend, *source, matches, PlanFallbacks(backend, graph, matches),
                                           PlanDnLoadPacks(backend, graph))
            .Run(source);
      },
      "LowerConfiguredPointwise", ir::pass::kLowerConfiguredPointwiseProperties);
}

}  // namespace pypto::backend
