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

#include "src/backend/ascend/ordinary_column_broadcast.h"

#include <array>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/error.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/layout_access.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/utils/auto_name_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type_inference.h"

namespace pypto::backend {
namespace {

using ir::As;
using ir::AssignStmt;
using ir::AssignStmtPtr;
using ir::Call;
using ir::ExprPtr;
using ir::FunctionPtr;
using ir::IRMutator;
using ir::MemorySpace;
using ir::ObjectKind;
using ir::OpRegistry;
using ir::Pass;
using ir::PointwiseAccess;
using ir::PointwiseIndexing;
using ir::ProofResult;
using ir::SeqStmts;
using ir::StmtPtr;
using ir::TileLayout;
using ir::TileType;
using ir::TileTypePtr;
using ir::Var;

constexpr ColumnInstruction kColumnInstructions[] = {
    {ObjectKind::Add, "tile.col_expand_add", true},
    {ObjectKind::Mul, "tile.col_expand_mul", true},
    {ObjectKind::Sub, "tile.col_expand_sub", false},
};

bool IsFullDenseVec(const TileTypePtr& type) {
  if (!type) return false;
  const auto view = ir::tile_view_semantics::GetEffectiveTileView(*type);
  return (!type->memory_space_ || type->memory_space_ == MemorySpace::Vec) &&
         view.blayout == TileLayout::row_major && view.slayout == TileLayout::none_box &&
         !view.start_offset && view.stride.empty() && ValidExtentsEqual(view.valid_shape, type->shape_);
}

class ColumnBroadcastMutator : public IRMutator {
 public:
  ColumnBroadcastMutator(bool ordered, const FunctionPtr& function) : ordered_(ordered) {
    if (!ordered_) return;
    for (const auto& param : function->params_) names_.insert(param->name_hint_);
    for (const auto& def : ir::transform_utils::CollectDefVars(function->body_))
      names_.insert(def->name_hint_);
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& stmt) override {
    const auto assign = As<AssignStmt>(IRMutator::VisitStmt_(stmt));
    const auto call = As<Call>(assign->value_);
    if (!call) return assign;
    const auto result = As<TileType>(assign->var_->GetType());
    const auto binding = DescribeOrdinaryColumnBroadcast(*call, result);
    if (!binding || (!ordered_ && !binding->fused_op)) return assign;

    auto& registry = OpRegistry::GetInstance();
    const auto& row = call->args_[binding->row_operand];
    const auto& matrix = call->args_[1 - binding->row_operand];
    if (!ordered_) {
      auto fused =
          std::make_shared<Call>(registry.GetOp(binding->fused_op), std::vector<ExprPtr>{matrix, row},
                                 call->kwargs_, call->attrs_, call->GetType(), call->span_);
      return std::make_shared<AssignStmt>(assign->var_, std::move(fused), assign->span_);
    }

    const auto row_type = As<TileType>(row->GetType());
    const auto matrix_type = As<TileType>(matrix->GetType());
    const auto vec_type = DescribeOrderedColumnExpansion(matrix_type, row_type, result);
    CHECK_SPAN(vec_type, call->span_)
        << call->op_->name_ << " ordered column broadcast requires full dense Vec tiles of the same dtype";

    // The first argument is only a shape model. Allocate new Vec storage for
    // the expansion. Its no-alias rule protects the row, while the matrix
    // remains live until the following ordered arithmetic.
    const auto expand = registry.Create("tile.col_expand", {matrix, row}, call->span_);
    const auto name =
        ir::auto_name::ReserveUniqueName(assign->var_->name_hint_ + "_expanded", names_, &suffixes_);
    const auto temporary = std::make_shared<Var>(name, vec_type, call->span_);
    auto expanded = std::make_shared<Call>(expand->op_, expand->args_, vec_type, call->span_);
    auto args = call->args_;
    args[binding->row_operand] = temporary;
    auto binary = std::make_shared<Call>(call->op_, std::move(args), call->kwargs_, call->attrs_,
                                         call->GetType(), call->span_);
    std::vector<StmtPtr> statements{
        std::make_shared<AssignStmt>(temporary, std::move(expanded), call->span_),
        std::make_shared<AssignStmt>(assign->var_, std::move(binary), assign->span_),
    };
    return std::make_shared<SeqStmts>(std::move(statements), assign->span_);
  }

 private:
  bool ordered_;
  std::set<std::string> names_;
  ir::auto_name::NameSuffixCursors suffixes_;
};

Pass ColumnBroadcastPass(bool ordered, const char* name) {
  return ir::pass::CreateFunctionPass(
      [ordered](const FunctionPtr& function) -> FunctionPtr {
        if (!IsInCoreType(function->func_type_) || !function->body_) return function;
        return ColumnBroadcastMutator(ordered, function).VisitFunction(function);
      },
      name);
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

const ColumnInstruction* FindColumnInstruction(ir::ObjectKind scalar_op) {
  for (const auto& instruction : kColumnInstructions) {
    if (instruction.scalar_op == scalar_op) return &instruction;
  }
  return nullptr;
}

bool HasMatchingColumnBinaryDomain(const ir::TileTypePtr& lhs, const ir::TileTypePtr& rhs,
                                   const ir::TileTypePtr& result) {
  const auto row = GetColumnBroadcastDomain(lhs, rhs);
  if (!row || !result) return false;
  const auto& matrix = row->row_operand == 0 ? rhs : lhs;
  const auto valid = GetValidShape(result);
  // The larger descriptor still determines the allocation and row pitch.
  // Only the valid row is read and written, in either operand order.
  return ValidExtentsEqual(matrix->shape_, result->shape_) && ValidExtentsEqual(GetValidShape(lhs), valid) &&
         ValidExtentsEqual(GetValidShape(rhs), valid);
}

std::optional<OrdinaryColumnBroadcast> DescribeOrdinaryColumnBroadcast(const ir::Call& call,
                                                                       const ir::TileTypePtr& result) {
  const auto* entry = LookupOpEntry(call.op_);
  if (!entry || !entry->GetLogicalAccess() || call.args_.size() != 2) return std::nullopt;
  const auto* pointwise = std::get_if<PointwiseAccess>(&*entry->GetLogicalAccess());
  if (!pointwise || pointwise->indexing != PointwiseIndexing::Broadcast ||
      pointwise->domain != ir::BroadcastDomain::MatrixForSingleRow || !pointwise->scalar_op ||
      !call.args_[0] || !call.args_[1]) {
    return std::nullopt;
  }

  const std::array inputs{As<TileType>(call.args_[0]->GetType()), As<TileType>(call.args_[1]->GetType())};
  const auto row = GetColumnBroadcastDomain(inputs[0], inputs[1]);
  if (!row || HasMatchingColumnBinaryDomain(inputs[0], inputs[1], result) ||
      !ResolvePointwiseAccess(*pointwise, call, result)) {
    return std::nullopt;
  }

  const auto* instruction = FindColumnInstruction(*pointwise->scalar_op);
  if (!instruction) return std::nullopt;
  const auto& matrix = inputs[1 - row->row_operand];
  const auto result_valid = GetValidShape(result);
  // The ISA chooses the matrix operand using an exact valid-shape match.
  // ResolvePointwiseAccess already proved the row covers its columns.
  if ((row->row_operand == 1 || instruction->can_swap) &&
      ValidExtentsEqual(GetValidShape(matrix), result_valid)) {
    return OrdinaryColumnBroadcast{row->row_operand, instruction->fused_op};
  }
  return OrdinaryColumnBroadcast{row->row_operand, nullptr};
}

TileTypePtr DescribeOrderedColumnExpansion(const TileTypePtr& matrix, const TileTypePtr& row,
                                           const TileTypePtr& result) {
  if (!IsFullDenseVec(row) || !IsFullDenseVec(matrix) || !IsFullDenseVec(result) ||
      row->dtype_ != result->dtype_ || matrix->dtype_ != result->dtype_) {
    return nullptr;
  }
  // The shape model determines the destination geometry of tile.col_expand.
  const auto view = ir::tile_view_semantics::GetEffectiveTileView(*matrix);
  return std::make_shared<TileType>(matrix->shape_, row->dtype_, std::nullopt, view, MemorySpace::Vec);
}

ir::Pass NormalizeColumnBroadcasts() { return ColumnBroadcastPass(false, "NormalizeColumnBroadcasts"); }

ir::Pass LowerOrderedColumnBroadcasts() { return ColumnBroadcastPass(true, "LowerOrderedColumnBroadcasts"); }

}  // namespace pypto::backend
