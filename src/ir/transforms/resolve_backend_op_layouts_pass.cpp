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

#include <any>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/auto_name_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/normalize_stmt_structure.h"
#include "pypto/ir/transforms/utils/packed_fp4_cast.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/ir/transforms/auto_layout/bind.h"
#include "src/ir/transforms/auto_layout/instance.h"
#include "src/ir/transforms/resolve_backend_op_layouts.h"
#include "src/ir/transforms/utils/layout/operation_evidence.h"

namespace pypto {
namespace ir {

namespace {

StmtPtr MakeSeqOrSingle(std::vector<StmtPtr> stmts, const Span& span) {
  if (stmts.empty()) {
    return std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, span);
  }
  if (stmts.size() == 1) {
    return stmts.front();
  }
  return std::make_shared<SeqStmts>(std::move(stmts), span);
}

TileLayout GetTileLayout(const TileTypePtr& tile_type) {
  if (!tile_type) {
    return TileLayout::row_major;
  }
  return tile_view_semantics::GetEffectiveTileView(*tile_type).blayout;
}

bool IsConstOne(const ExprPtr& expr) { return IsConstValue(expr, 1); }

bool IsColumnVectorColMajor(const TileTypePtr& tile_type) {
  return tile_type && tile_type->shape_.size() == 2 && IsConstOne(tile_type->shape_[1]) &&
         GetTileLayout(tile_type) == TileLayout::col_major;
}

bool IsColumnVector(const TileTypePtr& tile_type) {
  return tile_type && tile_type->shape_.size() == 2 && IsConstOne(tile_type->shape_[1]);
}

bool RequiresRowMajor(const std::optional<TileLayout>& required_layout) {
  return required_layout.has_value() && required_layout.value() == TileLayout::row_major;
}

bool IsRowMajor(const TileTypePtr& tile_type) { return GetTileLayout(tile_type) == TileLayout::row_major; }

ExprPtr MakeShapeTuple(const std::vector<ExprPtr>& dims, const Span& span) {
  return std::make_shared<MakeTuple>(dims, span);
}

CallPtr CreateReshapeCall(const ExprPtr& input, const std::vector<ExprPtr>& shape, const Span& span) {
  auto expr =
      OpRegistry::GetInstance().Create("tile.reshape", {input, MakeShapeTuple(shape, span)}, {}, span);
  auto call = As<Call>(expr);
  INTERNAL_CHECK_SPAN(call, span) << "ResolveBackendOpLayouts: tile.reshape must produce a Call";
  return call;
}

std::vector<ExprPtr> MakeRowVectorShape(const TileTypePtr& tile_type) {
  INTERNAL_CHECK(IsColumnVector(tile_type))
      << "ResolveBackendOpLayouts expects a [N,1] tile for vector repair";
  return {std::make_shared<ConstInt>(1, DataType::INDEX, Span::unknown()), tile_type->shape_[0]};
}

MemorySpace GetRepairTargetMemory(const TileTypePtr& tile_type) {
  INTERNAL_CHECK(tile_type)
      << "ResolveBackendOpLayouts expects synthesized tile.move repairs to use tile inputs";
  const auto& memory_space = tile_type->memory_space_;
  INTERNAL_CHECK(memory_space.has_value())
      << "ResolveBackendOpLayouts expects synthesized tile.move repairs to preserve memory space";
  return *memory_space;
}

std::vector<std::pair<std::string, std::any>> MakeLayoutMoveKwargs(MemorySpace target_memory,
                                                                   TileLayout blayout, TileLayout slayout) {
  return {
      {"target_memory", std::any(target_memory)},
      {"blayout", std::any(blayout)},
      {"slayout", std::any(slayout)},
  };
}

CallPtr CreateLayoutMoveCall(const ExprPtr& input, MemorySpace target_memory, TileLayout blayout,
                             TileLayout slayout, const Span& span) {
  auto expr = OpRegistry::GetInstance().Create("tile.move", {input},
                                               MakeLayoutMoveKwargs(target_memory, blayout, slayout), span);
  auto call = As<Call>(expr);
  INTERNAL_CHECK_SPAN(call, span) << "ResolveBackendOpLayouts: tile.move must produce a Call";
  return call;
}

bool NeedsInputRepair(const CallPtr& call, const backend::BackendTileLayoutSpec& spec) {
  if (IsDensePackedFp4DnCast(call) ||
      (IsDirectFp4E2M1ToFp8Cast(call) &&
       HasDirectFp4ToFp8SourceGeometry(As<TileType>(call->args_[0]->GetType())))) {
    return false;
  }
  for (size_t i = 0; i < spec.input_layouts.size() && i < call->args_.size(); ++i) {
    const auto& required_layout = spec.input_layouts[i];
    if (!RequiresRowMajor(required_layout)) {
      continue;
    }
    auto tile_type = As<TileType>(call->args_[i]->GetType());
    if (!tile_type) {
      continue;  // Non-tile inputs (scalars, shapes) are not subject to layout repair
    }
    if (!IsRowMajor(tile_type)) {
      return true;
    }
  }
  return false;
}

bool NeedsOutputRepair(const TileTypePtr& result_tile_type, const backend::BackendTileLayoutSpec& spec) {
  return RequiresRowMajor(spec.output_layout) && result_tile_type && !IsRowMajor(result_tile_type);
}

bool NeedsRepair(const CallPtr& call, const TileTypePtr& result_tile_type,
                 const backend::BackendTileLayoutSpec& spec) {
  if (IsDensePackedFp4DnCast(call) ||
      (IsDirectFp4E2M1ToFp8Cast(call) &&
       HasDirectFp4ToFp8SourceGeometry(As<TileType>(call->args_[0]->GetType())))) {
    return false;
  }
  return NeedsInputRepair(call, spec) || NeedsOutputRepair(result_tile_type, spec);
}

/// Shape the repaired call must still produce for the restoration below to be
/// able to hand @p result_tile_type back to the assignment target.
///
/// The `[M, 1]` -> `[1, M]` operand reshape is a shortcut over `tile.move`,
/// and it silently assumes the operator's result shape is *transparent* to it:
/// true for the elementwise families, whose result shape is their operand
/// shape, and false for an operator that derives its result extent from the
/// operand's column count. `tile.cmp` / `tile.cmps` are the latter -- their
/// packed predicate mask is `[M, round_up(ceil(N/8), 32)]`, so reshaping a
/// `[16, 1]` operand to `[1, 16]` turns a `[16, 32]` mask into a `[1, 32]` one,
/// and neither restoration path can put that back: the reshape arm is only
/// reached for a column-vector result, and the `tile.move` arm preserves the
/// shape it is given. The caller compares against this and retries without the
/// shortcut, which keeps every operand at its original extent.
std::vector<ExprPtr> ExpectedRepairedResultShape(const TileTypePtr& result_tile_type,
                                                 bool restoration_reshapes_result) {
  if (restoration_reshapes_result) {
    return MakeRowVectorShape(result_tile_type);
  }
  return result_tile_type->shape_;
}

class FixedInputProbe : public IRVisitor {
 public:
  bool found = false;

  void VisitExpr_(const CallPtr& call) override {
    if (found) return;
    const auto* entry = LookupOpEntry(call->op_);
    if (entry && entry->GetLogicalAccess() &&
        std::holds_alternative<StoreAccess>(*entry->GetLogicalAccess())) {
      AccessFailure failure;
      found = ResolveSiteAccess(*entry, *call, nullptr, failure).has_value();
    }
  }
};

enum class RepairScope { All, BorrowedInputs };

class BackendLayoutRepairMutator : public IRMutator {
 public:
  BackendLayoutRepairMutator(const FunctionPtr& function, const backend::Backend& backend, RepairScope scope)
      : backend_(backend), scope_(scope) {
    const auto* target = backend.GetExtension<backend::LayoutImplementation>();
    if (!target || !target->DescribeFixedInput || !target->DescribeOperation || !target->DescribeConversion ||
        (scope_ == RepairScope::BorrowedInputs && !target->DescribeOrdinaryExternalInputs)) {
      return;
    }
    FixedInputProbe probe;
    probe.VisitStmt(function->body_);
    if (!probe.found) return;
    const auto graph = layout_analysis::AnalyzeLayoutFunction(function);
    layout_analysis::LayoutOperationEvidence evidence(graph);
    if (scope_ == RepairScope::All) PublishOrdinaryResults(graph, *target, evidence);
    const auto inputs = auto_layout::CollectFixedInputs(graph, *target, evidence);
    std::unordered_set<const backend::layout::Recipe*> seen;
    for (const auto& input : inputs) {
      if (!input || !input->ordinary_repair ||
          (scope_ == RepairScope::BorrowedInputs && !input->reads_borrowed_storage)) {
        continue;
      }
      const auto& site = graph.sites[input->use.site];
      const auto& use = site.uses[input->use.occurrence];
      const auto anchor = graph.tensors[*use.tensor].defined_at;
      if (seen.insert(input->ordinary_repair.get()).second) {
        copies_[graph.sites[anchor].statement.get()].push_back(input->ordinary_repair);
      }
      readers_.emplace(site.statement.get(), input->ordinary_repair.get());
    }
  }

  FunctionPtr Run(const FunctionPtr& function) {
    if (scope_ == RepairScope::BorrowedInputs && copies_.empty()) return function;
    const auto body = VisitStmt(function->body_);
    if (body == function->body_) return function;
    auto updated = MutableCopy(function);
    updated->body_ = body;
    return NormalizeStmtStructure(updated);
  }

 private:
  static void PublishOrdinaryResults(const layout_analysis::LayoutAnalysis& graph,
                                     const backend::LayoutImplementation& target,
                                     layout_analysis::LayoutOperationEvidence& evidence) {
    for (layout_analysis::SiteId id = 0; id < graph.sites.size(); ++id) {
      evidence.Begin(id);
      const auto& site = graph.sites[id];
      const auto call = As<Call>(site.invocation);
      const auto result = As<AssignStmt>(site.statement);
      if (!call || !result || site.results.empty() || !LookupOpEntry(call->op_) || site.opaque_execution)
        continue;
      std::optional<layout_analysis::TensorId> output;
      auto facts = evidence.ForCall(id, call, output);
      if (!output) continue;
      facts.ordinary_only = true;
      const auto ordinary = target.DescribeOperation(call, result->var_, facts).ordinary;
      const auto defined = layout_analysis::LayoutOperationEvidence::InputsDefined(facts);
      evidence.Publish(id, *output, facts, ordinary, defined);
    }
  }

  StmtPtr ApplyFixedInputRepair(const StmtPtr& statement, StmtPtr current) {
    if (const auto reader = readers_.find(statement.get()); reader != readers_.end()) {
      const auto& source = results_.at(reader->second);
      if (const auto assign = As<AssignStmt>(current)) {
        auto rebound = MutableCopy(assign);
        auto call = MutableCopy(As<Call>(rebound->value_));
        call->args_[0] = source;
        rebound->value_ = std::move(call);
        current = std::move(rebound);
      } else {
        auto rebound = MutableCopy(As<EvalStmt>(current));
        auto call = MutableCopy(As<Call>(rebound->expr_));
        call->args_[0] = source;
        rebound->expr_ = std::move(call);
        current = std::move(rebound);
      }
    }
    if (const auto anchor = copies_.find(statement.get()); anchor != copies_.end()) {
      std::vector<StmtPtr> emitted{current};
      for (const auto& recipe : anchor->second) {
        const auto& copy = *recipe->expanded_copy;
        const auto source = VisitExpr(copy.source);
        auto output = auto_layout::BindExpandedCopy(
            copy, source,
            [&] {
              return NextTempName(
                  copy.source->name_hint_,
                  {scope_ == RepairScope::BorrowedInputs ? "borrowed_layout_copy" : "layout_copy"});
            },
            emitted);
        results_.emplace(recipe.get(), std::move(output));
      }
      return MakeSeqOrSingle(std::move(emitted), statement->span_);
    }
    return current;
  }

  std::string NextTempName(const std::string& base, const std::vector<std::string>& qualifiers) {
    return auto_name::BuildName(auto_name::GetBaseName(base), qualifiers, "tmp",
                                static_cast<int>(temp_var_id_++));
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    return ApplyFixedInputRepair(
        op, scope_ == RepairScope::All ? RepairAssignment(op) : IRMutator::VisitStmt_(op));
  }

  StmtPtr RepairAssignment(const AssignStmtPtr& op) {
    auto call = As<Call>(op->value_);
    if (!call) {
      return IRMutator::VisitStmt_(op);
    }

    auto* layout_spec = backend_.GetTileLayoutSpec(call->op_->name_);
    auto result_tile_type = As<TileType>(op->var_->GetType());
    if (!layout_spec || !NeedsRepair(call, result_tile_type, *layout_spec)) {
      return IRMutator::VisitStmt_(op);
    }

    INTERNAL_CHECK_SPAN(result_tile_type, op->span_)
        << "ResolveBackendOpLayouts expects constrained op assignment targets to be TileType";

    const bool restoration_reshapes_result =
        NeedsOutputRepair(result_tile_type, *layout_spec) && IsColumnVector(result_tile_type);
    const std::vector<ExprPtr> expected_result_shape =
        ExpectedRepairedResultShape(result_tile_type, restoration_reshapes_result);

    std::vector<StmtPtr> rewritten;
    std::vector<ExprPtr> new_args;
    CallPtr repaired_call;

    // Try the cheap column-vector reshape first, then fall back to a
    // shape-preserving tile.move when the operator's result shape did not
    // survive it (see ExpectedRepairedResultShape).
    for (const bool allow_vector_reshape : {true, false}) {
      rewritten.clear();
      new_args = call->args_;

      for (size_t i = 0; i < layout_spec->input_layouts.size() && i < call->args_.size(); ++i) {
        const auto& required_layout = layout_spec->input_layouts[i];
        if (!RequiresRowMajor(required_layout)) {
          continue;
        }

        auto tile_type = As<TileType>(call->args_[i]->GetType());
        if (!tile_type || IsRowMajor(tile_type)) {
          continue;
        }

        auto repair_var_name =
            NextTempName(op->var_->name_hint_, {auto_name::RowMajorQualifier(), auto_name::ArgQualifier(i)});
        if (allow_vector_reshape && IsColumnVectorColMajor(tile_type)) {
          auto reshape_call = CreateReshapeCall(call->args_[i], MakeRowVectorShape(tile_type), call->span_);
          auto reshape_var = std::make_shared<Var>(repair_var_name, reshape_call->GetType(), call->span_);
          rewritten.push_back(std::make_shared<AssignStmt>(reshape_var, reshape_call, op->span_));
          new_args[i] = reshape_var;
          continue;
        }

        auto move_call = CreateLayoutMoveCall(call->args_[i], GetRepairTargetMemory(tile_type),
                                              TileLayout::row_major, TileLayout::none_box, call->span_);
        auto move_var = std::make_shared<Var>(repair_var_name, move_call->GetType(), call->span_);
        rewritten.push_back(std::make_shared<AssignStmt>(move_var, move_call, op->span_));
        new_args[i] = move_var;
      }

      auto repaired_expr =
          OpRegistry::GetInstance().Create(call->op_->name_, new_args, call->kwargs_, call->span_);
      repaired_call = As<Call>(repaired_expr);
      INTERNAL_CHECK_SPAN(repaired_call, call->span_)
          << "ResolveBackendOpLayouts: repaired consumer must remain a Call";

      auto repaired_result = As<TileType>(repaired_call->GetType());
      if (!repaired_result ||
          tile_view_semantics::ShapeExprListsEquivalent(repaired_result->shape_, expected_result_shape)) {
        break;
      }
      // The tile.move round has no shortcut left to drop, so a mismatch there
      // is the operator disagreeing with its own declared result -- a bug in
      // the layout declaration, not something the pass can repair.
      INTERNAL_CHECK_SPAN(allow_vector_reshape, call->span_)
          << "Internal error: ResolveBackendOpLayouts repaired " << call->op_->name_
          << " into a call whose result shape " << FormatShape(repaired_result->shape_)
          << " does not match the assignment target's " << FormatShape(expected_result_shape)
          << " even with every operand kept at its original extent. The operator's row_major "
             "declaration and its type deduction disagree.";
    }

    if (NeedsOutputRepair(result_tile_type, *layout_spec)) {
      auto row_major_var = std::make_shared<Var>(NextTempName(op->var_->name_hint_, {"row_major"}),
                                                 repaired_call->GetType(), call->span_);
      rewritten.push_back(std::make_shared<AssignStmt>(row_major_var, repaired_call, op->span_));

      CallPtr restore_call;
      if (IsColumnVector(result_tile_type)) {
        restore_call = CreateReshapeCall(row_major_var, result_tile_type->shape_, call->span_);
      } else {
        auto target_view = tile_view_semantics::GetEffectiveTileView(*result_tile_type);
        restore_call = CreateLayoutMoveCall(row_major_var, GetRepairTargetMemory(result_tile_type),
                                            target_view.blayout, target_view.slayout, call->span_);
      }
      auto replacement = MutableCopy(op);
      replacement->value_ = restore_call;
      rewritten.push_back(std::move(replacement));
      return MakeSeqOrSingle(std::move(rewritten), op->span_);
    }

    auto replacement = MutableCopy(op);
    replacement->value_ = repaired_call;
    rewritten.push_back(std::move(replacement));
    return MakeSeqOrSingle(std::move(rewritten), op->span_);
  }

  StmtPtr VisitStmt_(const EvalStmtPtr& op) override {
    return ApplyFixedInputRepair(
        op, scope_ == RepairScope::All ? RepairEvaluation(op) : IRMutator::VisitStmt_(op));
  }

  StmtPtr RepairEvaluation(const EvalStmtPtr& op) {
    auto call = As<Call>(op->expr_);
    if (!call) {
      return IRMutator::VisitStmt_(op);
    }

    auto* layout_spec = backend_.GetTileLayoutSpec(call->op_->name_);
    if (!layout_spec || !NeedsInputRepair(call, *layout_spec)) {
      return IRMutator::VisitStmt_(op);
    }

    std::vector<StmtPtr> rewritten;
    std::vector<ExprPtr> new_args = call->args_;

    for (size_t i = 0; i < layout_spec->input_layouts.size() && i < call->args_.size(); ++i) {
      const auto& required_layout = layout_spec->input_layouts[i];
      if (!RequiresRowMajor(required_layout)) {
        continue;
      }
      auto tile_type = As<TileType>(call->args_[i]->GetType());
      if (!tile_type || IsRowMajor(tile_type)) {
        continue;
      }
      auto repair_var_name = NextTempName("layout_fix", {"row_major", "arg" + std::to_string(i)});
      if (IsColumnVectorColMajor(tile_type)) {
        auto reshape_call = CreateReshapeCall(call->args_[i], MakeRowVectorShape(tile_type), call->span_);
        auto reshape_var = std::make_shared<Var>(repair_var_name, reshape_call->GetType(), call->span_);
        rewritten.push_back(std::make_shared<AssignStmt>(reshape_var, reshape_call, op->span_));
        new_args[i] = reshape_var;
        continue;
      }

      auto move_call = CreateLayoutMoveCall(call->args_[i], GetRepairTargetMemory(tile_type),
                                            TileLayout::row_major, TileLayout::none_box, call->span_);
      auto move_var = std::make_shared<Var>(repair_var_name, move_call->GetType(), call->span_);
      rewritten.push_back(std::make_shared<AssignStmt>(move_var, move_call, op->span_));
      new_args[i] = move_var;
    }

    auto repaired_expr =
        OpRegistry::GetInstance().Create(call->op_->name_, new_args, call->kwargs_, call->span_);
    auto replacement = MutableCopy(op);
    replacement->expr_ = repaired_expr;
    rewritten.push_back(std::move(replacement));
    return MakeSeqOrSingle(std::move(rewritten), op->span_);
  }

  const backend::Backend& backend_;
  const RepairScope scope_;
  std::unordered_map<const Stmt*, std::vector<std::shared_ptr<const backend::layout::Recipe>>> copies_;
  std::unordered_map<const Stmt*, const backend::layout::Recipe*> readers_;
  std::unordered_map<const backend::layout::Recipe*, VarPtr> results_;
  size_t temp_var_id_ = 0;
};

FunctionPtr RewriteFunction(const FunctionPtr& func) {
  if (!IsInCoreType(func->func_type_)) {
    return func;
  }
  const auto* context = PassContext::Current();
  const auto* target = context ? context->TryGetBackend() : nullptr;
  if (!target && backend::BackendConfig::IsConfigured()) target = backend::GetBackend();
  if (!target) return func;

  return BackendLayoutRepairMutator(func, *target, RepairScope::All).Run(func);
}

}  // namespace

FunctionPtr RepairBorrowedBackendInputs(const FunctionPtr& function, const backend::Backend& backend) {
  return BackendLayoutRepairMutator(function, backend, RepairScope::BorrowedInputs).Run(function);
}

namespace pass {

Pass ResolveBackendOpLayouts() {
  return CreateFunctionPass(RewriteFunction, "ResolveBackendOpLayouts", kResolveBackendOpLayoutsProperties);
}

}  // namespace pass

}  // namespace ir
}  // namespace pypto
