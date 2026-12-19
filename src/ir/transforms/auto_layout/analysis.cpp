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

#include "src/ir/transforms/auto_layout/analysis.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/parent_stmt_analysis.h"
#include "pypto/ir/transforms/utils/result_alias_utils.h"
#include "pypto/ir/transforms/utils/split_axis_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto::ir::auto_layout {
namespace detail {
void AnalyzeStorage(LayoutAnalysis& analysis);
}

namespace {

// Containers keep field bindings together so a projection selects its own
// Tile, including when several fields share the same type or storage.
struct Binding {
  std::optional<TensorId> tile;
  std::vector<Binding> fields;
};

std::optional<int> SplitAxis(SplitMode mode) {
  if (mode == SplitMode::None) return std::nullopt;
  return split_axis::SplitDimension(mode);
}

constexpr Projection kIdentity{Index::Row, Index::Column};
constexpr Projection kColumnExpansion{Index::Zero, Index::Column};

bool IsElementTile(const TileTypePtr& type) {
  // Packed carriers and MX scale tiles need their own access semantics.
  return type && type->shape_.size() == 2 &&
         (!type->tile_view_ || type->tile_view_->valid_shape.empty() ||
          type->tile_view_->valid_shape.size() == 2) &&
         !type->dtype_.IsPackedFp4() && !tile_view_semantics::IsMxScaleView(*type);
}

bool ProvedEqual(const ExprPtr& lhs, const ExprPtr& rhs) {
  return ProveValidExtentEqual(lhs, rhs) == ProofResult::kTrue;
}

std::optional<PointwiseSiteAccess> ResolvePointwise(const PointwiseAccess& access, const Call& call,
                                                    const TileTypePtr& result) {
  if (call.args_.size() != 2 || !call.kwargs_.empty()) return std::nullopt;
  const std::array inputs{As<TileType>(call.args_[0]->GetType()), As<TileType>(call.args_[1]->GetType())};
  if (!IsElementTile(inputs[0]) || !IsElementTile(inputs[1]) ||
      PromoteDataTypes(inputs[0]->dtype_, inputs[1]->dtype_) != result->dtype_) {
    return std::nullopt;
  }

  const auto one = std::make_shared<ConstInt>(1, DataType::INDEX, call.span_);
  const std::array valid{GetValidShape(inputs[0]), GetValidShape(inputs[1])};
  const auto output_valid = GetValidShape(result);
  PointwiseSiteAccess resolved{access.scalar_op, {kIdentity, kIdentity}};
  if (access.indexing == PointwiseIndexing::ColumnExpand) {
    // The explicit operation promises this projection even when type
    // deduction could not prove the singleton or its coverage.
    if (!ValidExtentsEqual(inputs[0]->shape_, result->shape_) || !ValidExtentsEqual(valid[0], output_valid) ||
        !ProvedEqual(inputs[1]->shape_[0], one) || !ProvedEqual(inputs[1]->shape_[1], result->shape_[1]) ||
        !ProvedEqual(valid[1][0], one) || !ProvedEqual(valid[1][1], output_valid[1])) {
      return std::nullopt;
    }
    resolved.inputs[1] = kColumnExpansion;
  } else {
    const auto shape = BroadcastShapes(inputs[0]->shape_, inputs[1]->shape_);
    if (!shape.success || !ValidExtentsEqual(shape.shape, result->shape_) ||
        !BroadcastValidRegionsAgree(*inputs[0], *inputs[1])) {
      return std::nullopt;
    }
  }

  for (size_t slot = 0; slot < inputs.size(); ++slot) {
    for (size_t axis = 0; axis < kIdentity.size(); ++axis) {
      if (ProvedEqual(inputs[slot]->shape_[axis], one)) {
        if (!ProvedEqual(valid[slot][axis], one)) return std::nullopt;
        resolved.inputs[slot][axis] = Index::Zero;
      } else if (!ProvedEqual(inputs[slot]->shape_[axis], result->shape_[axis]) ||
                 ProveValidExtentLessEqual(output_valid[axis], valid[slot][axis]) != ProofResult::kTrue) {
        // The result can have a narrower valid domain, for example when
        // inference takes the valid rows from the left broadcast operand.
        return std::nullopt;
      }
    }
  }
  return resolved;
}

std::optional<SiteAccess> ResolveAccess(const OpRegistryEntry& entry, const Call& call,
                                        const TileTypePtr& result) {
  const auto& semantics = entry.GetLogicalAccess();
  if (!semantics || !IsElementTile(result) ||
      entry.GetExecutionMemoryAccessEvidence() != ExecutionMemoryAccessEvidence::Functional) {
    return std::nullopt;
  }
  if (const auto pointwise = std::get_if<PointwiseAccess>(&*semantics)) {
    if (auto access = ResolvePointwise(*pointwise, call, result)) return SiteAccess{*access};
    return std::nullopt;
  }
  const auto& transfer = std::get<TransferAccess>(*semantics);
  if (call.args_.size() != 1 || !transfer.preserves_elements || !transfer.preserves_elements(call)) {
    return std::nullopt;
  }
  const auto source = As<TileType>(call.args_[0]->GetType());
  const auto declared = As<TileType>(call.GetType());
  if (!IsElementTile(source) || !IsElementTile(declared) || source->dtype_ != result->dtype_ ||
      declared->dtype_ != result->dtype_ || declared->memory_space_ != result->memory_space_ ||
      !ValidExtentsEqual(source->shape_, result->shape_) ||
      !ValidExtentsEqual(declared->shape_, result->shape_) ||
      !ValidExtentsEqual(GetValidShape(source), GetValidShape(result)) ||
      !ValidExtentsEqual(GetValidShape(declared), GetValidShape(result))) {
    return std::nullopt;
  }
  return SiteAccess{TransferSiteAccess{}};
}

bool SameLoadDescriptor(const TileType& expected, const TileType& actual) {
  return !actual.memref_ && expected.dtype_ == actual.dtype_ &&
         expected.memory_space_ == actual.memory_space_ &&
         ValidExtentsEqual(expected.shape_, actual.shape_) &&
         tile_view_semantics::GetEffectiveTileView(expected) ==
             tile_view_semantics::GetEffectiveTileView(actual);
}

std::optional<LoadSiteCoverage> ResolveLoadCoverage(const CallPtr& call, const OpRegistryEntry& entry,
                                                    const TileTypePtr& result) {
  if (!result || !IsOp(call, "tile.load") || call->args_.size() != 4 ||
      entry.GetExecutionMemoryAccessEvidence() != ExecutionMemoryAccessEvidence::Functional ||
      entry.GetIRStage() != OpIRStage::Functional) {
    return {};
  }
  const auto source_var = AsVarLike(call->args_[0]);
  const auto source = source_var ? As<TensorType>(source_var->GetType()) : nullptr;
  const auto offsets = As<MakeTuple>(call->args_[1]);
  const auto declared = As<TileType>(call->GetType());
  if (!source || !offsets || !declared || source->shape_.size() != 2 || offsets->elements_.size() != 2 ||
      source->dtype_.IsPackedFp4()) {
    return {};
  }
  const auto layout = source->tensor_view_.value_or(TensorView{}).layout;
  if (layout != TensorLayout::ND && layout != TensorLayout::DN) return {};

  // The operator owns the result extent, including the clamp. A hand-built
  // call or assignment may claim a different view or a larger valid region.
  TileTypePtr inferred;
  try {
    inferred = As<TileType>(entry.GetDeduceType()(call->args_, call->kwargs_));
  } catch (const ValueError&) {
    return {};
  }
  if (!inferred || !SameLoadDescriptor(*inferred, *declared) || !SameLoadDescriptor(*inferred, *result)) {
    return {};
  }

  auto valid = GetValidShape(inferred);
  const auto& source_valid = GetEffectiveTensorValidShape(*source);
  if (valid.size() != 2 || source_valid.size() != 2) return {};
  const auto zero = std::make_shared<ConstInt>(0, DataType::INDEX, call->span_);
  for (size_t axis = 0; axis < valid.size(); ++axis) {
    const auto& offset = offsets->elements_[axis];
    const auto zero_offset = ProveValidExtentEqual(offset, zero) == ProofResult::kTrue;
    // Type deduction may trust an undecidable window precondition. A storage
    // proof requires nonnegative extents and a provably in-bounds read.
    if (ProveValidExtentLessEqual(zero, offset) != ProofResult::kTrue ||
        ProveValidExtentLessEqual(zero, valid[axis]) != ProofResult::kTrue ||
        ProveValidExtentLessEqual(valid[axis], inferred->shape_[axis]) != ProofResult::kTrue) {
      return {};
    }
    for (const auto* bound : {&source->shape_[axis], &source_valid[axis]}) {
      if (ProveValidExtentLessEqual(offset, *bound) != ProofResult::kTrue ||
          ProveValidExtentLessEqual(valid[axis], zero_offset ? *bound : MakeSub(*bound, offset)) !=
              ProofResult::kTrue) {
        return {};
      }
    }
  }
  return LoadSiteCoverage{source_var, std::move(valid)};
}

class Analyzer final : public IRVisitor {
 public:
  LayoutAnalysis Analyze(ProgramPtr program) {
    result_.program = std::move(program);
    VisitProgram(result_.program);
    detail::AnalyzeStorage(result_);
    return std::move(result_);
  }

 private:
  void VisitFunction(const FunctionPtr& function) override {
    // A Var is keyed by identity within one function; neither name hints nor a
    // callee's body determine the identity of a caller's result or use.
    bindings_.clear();
    parents_.BuildMap(function);
    region_ = result_.regions.size();
    result_.regions.push_back(
        {function, std::nullopt, SplitAxis(function->GetSplitMode().value_or(SplitMode::None)), 1});
    site_ = NewSite(nullptr, Boundary::Entry);
    DefineResults(function->params_);
    for (const auto& [key, value] : function->attrs_) {
      ForEachAttrExpr(value, [this](const ExprPtr& expr) { VisitExpr(expr); });
    }
    VisitStmt(function->body_);
  }

  SiteId NewSite(const StmtPtr& stmt, Boundary boundary) {
    const auto id = result_.sites.size();
    result_.sites.push_back(
        {region_, stmt, parents_.GetParent(stmt), nullptr, boundary, std::nullopt, {}, {}});
    return id;
  }

  RegionId NewRegion(std::optional<int> split_axis = std::nullopt,
                     std::optional<uint64_t> executions = std::nullopt) {
    const auto id = result_.regions.size();
    result_.regions.push_back({result_.regions[region_].function, site_, split_axis, executions});
    return id;
  }

  void VisitStmt(const StmtPtr& stmt) override {
    if (!stmt) return;
    const RegionId outer_region = region_;
    const SiteId outer_site = site_;
    const auto parent = parents_.GetParent(stmt);
    // Scope attributes execute in the surrounding region. Only the scope
    // body's statement tree crosses into the new execution region.
    if (As<ScopeStmt>(parent) || As<SimtScopeStmt>(parent)) {
      std::optional<int> axis;
      if (const auto split = As<SplitAivScopeStmt>(parent)) axis = SplitAxis(split->split_);
      if (const auto incore = As<InCoreScopeStmt>(parent)) axis = SplitAxis(incore->split_);
      region_ = NewRegion(axis);
    }
    if (!As<SeqStmts>(stmt)) {
      Boundary boundary = Boundary::Opaque;
      if (As<ScopeStmt>(stmt) || As<SimtScopeStmt>(stmt)) boundary = Boundary::Scope;
      site_ = NewSite(stmt, boundary);
    }
    IRVisitor::VisitStmt(stmt);
    if (!As<SeqStmts>(stmt) && result_.IsFixed(site_)) {
      for (auto& use : result_.sites[site_].uses) use.fixed = true;
    }
    site_ = outer_site;
    region_ = outer_region;
  }

  void VisitStmt_(const AssignStmtPtr& stmt) override {
    ObserveValue(stmt->value_, stmt->var_->GetType());
    Define(stmt->var_, 0, As<Call>(stmt->value_));
  }

  void VisitStmt_(const EvalStmtPtr& stmt) override { ObserveValue(stmt->expr_); }

  void VisitStmt_(const ReturnStmtPtr& stmt) override {
    result_.sites[site_].boundary = Boundary::Return;
    RecordOperands(stmt->value_, UseKind::Value);
  }

  void VisitStmt_(const IfStmtPtr& stmt) override {
    result_.sites[site_].boundary = Boundary::ControlFlow;
    RecordOperand(stmt->condition_, UseKind::Metadata, 0);
    VisitControlFlowBody(stmt->then_body_);
    VisitControlFlowBody(stmt->else_body_);
    DefineResults(stmt->return_vars_);
  }

  void VisitLoopStmt_(const LoopStmtPtr& stmt) override {
    result_.sites[site_].boundary = Boundary::ControlFlow;
    if (const auto loop = As<ForStmt>(stmt)) {
      RecordOperand(loop->start_, UseKind::Metadata, 0);
      RecordOperand(loop->stop_, UseKind::Metadata, 1);
      RecordOperand(loop->step_, UseKind::Metadata, 2);
    }
    for (size_t slot = 0; slot < stmt->iter_args_.size(); ++slot) {
      RecordOperand(stmt->iter_args_[slot]->initValue_, UseKind::Value, slot);
    }
    VisitControlFlowBody(stmt->body_);
    DefineResults(stmt->return_vars_);
  }

  void VisitControlFlowBody(const ControlFlowBodyPtr& body) override {
    if (!body) return;
    const RegionId outer_region = region_;
    const SiteId outer_site = site_;
    const auto loop = As<LoopStmt>(result_.sites[site_].statement);
    std::optional<uint64_t> executions;
    if (const auto for_loop = As<ForStmt>(loop)) {
      const auto trips = transform_utils::EvalConstTripCount(for_loop);
      const auto outer_trips = result_.regions[region_].executions;
      if (trips == 0 || outer_trips == 0) {
        executions = 0;
      } else if (trips && *trips > 0 && outer_trips && *outer_trips <= UINT64_MAX / *trips) {
        executions = *outer_trips * static_cast<uint64_t>(*trips);
      }
    }
    region_ = NewRegion(std::nullopt, executions);
    if (loop) {
      site_ = NewSite(nullptr, Boundary::Entry);
      DefineResults(loop->iter_args_);
      // The while predicate observes the current carried values. Its uses
      // belong to the loop's entry region, whereas init operands are outside.
      if (const auto while_loop = As<WhileStmt>(loop)) {
        RecordOperand(while_loop->condition_, UseKind::Metadata, 0);
      }
    }
    VisitStmt(body->stmts_);
    if (!body->yield_values_.empty()) {
      site_ = NewSite(body->stmts_, Boundary::ControlFlow);
      RecordOperands(body->yield_values_, UseKind::Yield);
    }
    site_ = outer_site;
    region_ = outer_region;
  }

  void VisitStmt_(const SimtLaunchStmtPtr& stmt) override {
    result_.sites[site_].boundary = Boundary::Call;
    RecordOperands(stmt->args_, UseKind::Argument);
    RecordOperands(stmt->block_dims_, UseKind::Metadata);
    DefineResults(stmt->results_);
  }

  void ObserveValue(const ExprPtr& value, const TypePtr& result_type = nullptr) {
    if (const auto call = As<Call>(value)) {
      auto& site = result_.sites[site_];
      site.invocation = call;
      const auto* entry = LookupOpEntry(call->op_);
      if (As<GlobalVar>(call->op_)) {
        site.boundary = Boundary::Call;
      } else if (entry) {
        if (As<TupleType>(call->GetType())) site.boundary = Boundary::Tuple;
        if (const auto tile_result = As<TileType>(result_type);
            tile_result && As<TileType>(call->GetType())) {
          site.boundary = Boundary::None;
          site.load_coverage = ResolveLoadCoverage(call, *entry, tile_result);
        }
      }
      RecordOperands(call->args_, UseKind::Argument);
      RecordAttributes(call->attrs_, 0);
      RecordAttributes(call->kwargs_, call->attrs_.size());
      if (entry) {
        for (auto& use : site.uses) {
          if (use.kind == UseKind::Argument && use.tensor) {
            use.forbids_output_alias =
                !entry->IsInplaceSafe() || entry->ForbidOutputAliasArgs().count(use.slot);
          }
        }
        if (site.boundary == Boundary::None) {
          site.access = ResolveAccess(*entry, *call, As<TileType>(result_type));
          if (!site.access) site.boundary = Boundary::Opaque;
        }
      }
    } else if (const auto submit = As<Submit>(value)) {
      result_.sites[site_].invocation = submit;
      result_.sites[site_].boundary = Boundary::Submit;
      RecordOperands(submit->args_, UseKind::Argument);
      RecordOperands(submit->deps_, UseKind::Dependency);
      if (submit->core_num_) RecordOperand(*submit->core_num_, UseKind::Metadata, 0);
      if (submit->predicate_) RecordOperand(*submit->predicate_, UseKind::Metadata, 1);
      RecordAttributes(submit->attrs_, 2);
      RecordAttributes(submit->kwargs_, submit->attrs_.size() + 2);
    } else {
      if (As<TupleGetItemExpr>(value) || As<MakeTuple>(value) || As<TupleType>(value->GetType())) {
        result_.sites[site_].boundary = Boundary::Tuple;
      }
      RecordOperand(value, UseKind::Value, 0);
    }
  }

  template <class Attributes>
  void RecordAttributes(const Attributes& attrs, size_t offset) {
    for (size_t i = 0; i < attrs.size(); ++i) {
      ForEachAttrExpr(attrs[i].second, [this, slot = i + offset](const ExprPtr& expr) {
        RecordOperand(expr, UseKind::Metadata, slot);
      });
    }
  }

  template <class Vars>
  void DefineResults(const Vars& vars) {
    for (size_t slot = 0; slot < vars.size(); ++slot) Define(vars[slot], slot);
  }

  void Define(const VarPtr& var, size_t slot, const CallPtr& call = nullptr) {
    const auto tuple_aliases = call ? TupleResultAliasOperands(call) : std::vector<ExprPtr>{};
    ExprPtr alias;
    if (const auto index = ResultAliasedArgIndex(call)) alias = call->args_[*index];
    std::vector<size_t> field;
    bindings_.emplace(var.get(), DefineFields(var, var->GetType(), slot, field, alias, tuple_aliases));
  }

  Binding DefineFields(const VarPtr& var, const TypePtr& type, size_t slot, std::vector<size_t>& field,
                       const ExprPtr& alias, const std::vector<ExprPtr>& tuple_aliases) {
    if (const auto tile = As<TileType>(type)) {
      const auto id = result_.tensors.size();
      result_.tensors.push_back({var, site_, slot, field, tile, alias, {}, {}});
      result_.sites[site_].results.push_back(id);
      return {id, {}};
    }
    Binding binding;
    if (const auto tuple = As<TupleType>(type)) {
      for (size_t i = 0; i < tuple->types_.size(); ++i) {
        field.push_back(i);
        binding.fields.push_back(DefineFields(var, tuple->types_[i], slot, field,
                                              tuple_aliases.empty() ? alias : tuple_aliases[i], {}));
        field.pop_back();
      }
    }
    return binding;
  }

  const Binding* FindBinding(const ExprPtr& expr, ExprPtr& backing) const {
    std::vector<size_t> fields;
    backing = expr;
    while (const auto projection = As<TupleGetItemExpr>(backing)) {
      fields.push_back(static_cast<size_t>(projection->index_));
      backing = projection->tuple_;
    }
    const auto var = AsVarLike(backing);
    if (!var) return nullptr;
    const auto it = bindings_.find(var.get());
    if (it == bindings_.end()) return nullptr;
    const auto* binding = &it->second;
    for (auto field = fields.rbegin(); field != fields.rend(); ++field) {
      binding = &binding->fields.at(*field);
    }
    return binding;
  }

  template <class ExprVector>
  void RecordOperands(const ExprVector& operands, UseKind kind) {
    for (size_t slot = 0; slot < operands.size(); ++slot) RecordOperand(operands[slot], kind, slot);
  }

  void RecordOperand(const ExprPtr& expr, UseKind kind, size_t slot) {
    const auto saved_kind = kind_;
    const auto saved_slot = slot_;
    kind_ = kind;
    slot_ = slot;
    const auto before = result_.sites[site_].uses.size();
    VisitExpr(expr);
    if (before == result_.sites[site_].uses.size()) AppendUse(expr, std::nullopt);
    kind_ = saved_kind;
    slot_ = saved_slot;
  }

  void VisitExpr(const ExprPtr& expr) override {
    if (!expr) return;
    auto& boundary = result_.sites[site_].boundary;
    if (kind_ == UseKind::Argument && As<TupleType>(expr->GetType()) && boundary == Boundary::None) {
      boundary = Boundary::Tuple;
    }
    ExprPtr backing;
    if (const auto* binding = FindBinding(expr, backing)) {
      RecordBinding(expr, *binding);
      return;
    }
    if (AsVarLike(expr)) {
      AppendUse(expr, std::nullopt);
      return;
    }
    if (backing != expr) {
      // No SSA binding proves which Tile the projection observes. Retain the
      // outer occurrence and visit the underlying expression once for its uses.
      if (boundary == Boundary::None) boundary = Boundary::Opaque;
      VisitExpr(backing);
      AppendUse(expr, std::nullopt);
      return;
    }
    // The normal Tile IR takes named operands. A nested call remains opaque,
    // but visiting it still records all of the tiles it may observe.
    if (As<Call>(expr) || As<Submit>(expr)) {
      result_.sites[site_].opaque_execution = true;
      if (boundary == Boundary::None) boundary = Boundary::Opaque;
    }
    IRVisitor::VisitExpr(expr);
    if (const auto call = As<Call>(expr)) VisitNestedKeywords(call->kwargs_);
    if (const auto submit = As<Submit>(expr)) VisitNestedKeywords(submit->kwargs_);
  }

  template <class Keywords>
  void VisitNestedKeywords(const Keywords& keywords) {
    for (const auto& [key, value] : keywords) {
      ForEachAttrExpr(value, [this](const ExprPtr& expr) { VisitExpr(expr); });
    }
  }

  void RecordBinding(const ExprPtr& expr, const Binding& binding) {
    if (binding.fields.empty()) AppendUse(expr, binding.tile);
    for (const auto& field : binding.fields) RecordBinding(expr, field);
  }

  void AppendUse(const ExprPtr& expr, std::optional<TensorId> tensor) {
    auto& site = result_.sites[site_];
    const bool crossing = tensor && result_.sites[result_.tensors[*tensor].defined_at].region != region_;
    if (!tensor && As<TileType>(expr->GetType()) && site.boundary == Boundary::None) {
      site.boundary = Boundary::Opaque;
    }
    const auto occurrence = site.uses.size();
    site.uses.push_back({kind_,
                         slot_,
                         expr,
                         tensor,
                         result_.IsFixed(site_) || crossing || kind_ == UseKind::Metadata,
                         false,
                         {},
                         false});
    if (tensor) result_.tensors[*tensor].users.push_back({site_, occurrence});
  }

  LayoutAnalysis result_;
  ParentStmtAnalysis parents_;
  std::unordered_map<const Var*, Binding> bindings_;
  RegionId region_ = 0;
  SiteId site_ = 0;
  UseKind kind_ = UseKind::Metadata;
  size_t slot_ = 0;
};

}  // namespace

bool LayoutAnalysis::IsFixed(SiteId id) const {
  const auto& site = sites.at(id);
  const auto& region = regions[site.region];
  return site.boundary != Boundary::None || region.enclosing_site.has_value() ||
         region.split_axis.has_value();
}

LayoutAnalysis AnalyzeLayout(ProgramPtr program) { return Analyzer{}.Analyze(std::move(program)); }

}  // namespace pypto::ir::auto_layout
