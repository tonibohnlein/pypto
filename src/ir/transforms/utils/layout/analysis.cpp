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

#include "src/ir/transforms/utils/layout/analysis.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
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
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/parent_stmt_analysis.h"
#include "pypto/ir/transforms/utils/result_alias_utils.h"
#include "pypto/ir/transforms/utils/split_axis_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto::ir::layout_analysis {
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

class Analyzer final : public IRVisitor {
 public:
  LayoutAnalysis Analyze(ProgramPtr program) {
    result_.program = std::move(program);
    VisitProgram(result_.program);
    return Finish();
  }

  LayoutAnalysis Analyze(const FunctionPtr& function) {
    VisitFunction(function);
    return Finish();
  }

 private:
  LayoutAnalysis Finish() {
    FinalizeRegions();
    detail::AnalyzeStorage(result_);
    return std::move(result_);
  }

  void VisitFunction(const FunctionPtr& function) override {
    // A Var is keyed by identity within one function; neither name hints nor a
    // callee's body determine the identity of a caller's result or use.
    bindings_.clear();
    parents_.BuildMap(function);
    region_ = result_.regions.size();
    result_.regions.push_back({function, std::nullopt,
                               SplitAxis(function->GetSplitMode().value_or(SplitMode::None)), 1, 1,
                               std::nullopt, true});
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

  RegionId NewRegion(RegionRole role, std::optional<int> split_axis = std::nullopt) {
    const auto id = result_.regions.size();
    result_.regions.push_back({result_.regions[region_].function, site_, split_axis, std::nullopt});
    result_.regions.back().role = role;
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
      region_ = NewRegion(RegionRole::Scope, axis);
    }
    if (!As<SeqStmts>(stmt)) {
      Boundary boundary = Boundary::Opaque;
      if (As<ScopeStmt>(stmt) || As<SimtScopeStmt>(stmt)) boundary = Boundary::Scope;
      site_ = NewSite(stmt, boundary);
    }
    IRVisitor::VisitStmt(stmt);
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
    const auto first = result_.regions.size();
    VisitBody(stmt->then_body_, RegionRole::Then);
    const auto after_then = result_.regions.size();
    VisitBody(stmt->else_body_, RegionRole::Else);
    FinishControl(stmt, first, stmt->else_body_ ? std::optional<RegionId>{after_then} : std::nullopt);
  }

  void VisitLoopStmt_(const LoopStmtPtr& stmt) override {
    result_.sites[site_].boundary = Boundary::ControlFlow;
    if (const auto loop = As<ForStmt>(stmt)) {
      RecordOperand(loop->start_, UseKind::Metadata, 0);
      RecordOperand(loop->stop_, UseKind::Metadata, 1);
      RecordOperand(loop->step_, UseKind::Metadata, 2);
      RecordAttributes(loop->attrs_, 3);
    }
    for (size_t slot = 0; slot < stmt->iter_args_.size(); ++slot) {
      RecordOperand(stmt->iter_args_[slot]->initValue_, UseKind::Value, slot);
    }
    const auto first = result_.regions.size();
    VisitBody(stmt->body_, RegionRole::Loop);
    FinishControl(stmt, first);
  }

  void VisitBody(const ControlFlowBodyPtr& body, RegionRole role) {
    if (!body) return;
    const RegionId outer_region = region_;
    const SiteId outer_site = site_;
    const auto control = result_.sites[site_].statement;
    const auto loop = As<LoopStmt>(control);
    region_ = NewRegion(role);
    auto& region = result_.regions[region_];
    // With dynamic bounds a counted loop is only admitted when its stride
    // still proves progression. Count saturation remains wholly unpriced.
    if (const auto counted = As<ForStmt>(loop)) {
      const auto step = transform_utils::EvalConstInt(counted->step_);
      const auto trips = transform_utils::EvalConstTripCount(counted);
      if (trips && *trips < INT64_MAX && step && *step != 0) {
        region.local_executions = static_cast<uint64_t>(*trips);
      }
      const bool serial =
          counted->kind_ == ForKind::Sequential ||
          (counted->kind_ == ForKind::Pipeline && counted->GetAttr<int>(kPipelineStagesAttr, 0) == 1);
      region.allows_local_choices =
          serial && !counted->HasAttr(kSoftwarePipelineSlotsAttr) && step && *step != 0 && trips != INT64_MAX;
    } else if (const auto conditional = As<WhileStmt>(loop)) {
      const auto literal = As<ConstBool>(conditional->condition_);
      if (literal && !literal->value_) region.local_executions = 0;
      region.allows_local_choices = true;
    } else if (const auto branch = As<IfStmt>(control)) {
      const auto literal = As<ConstBool>(branch->condition_);
      if (literal) region.local_executions = literal->value_ == (role == RegionRole::Then) ? 1 : 0;
      region.allows_local_choices = true;
    }
    if (loop) {
      site_ = NewSite(nullptr, Boundary::LoopEntry);
      DefineLoopPorts(loop->iter_args_, loop->iter_args_);
      // The while predicate observes the current carried values. Its uses
      // belong to the loop's entry region, whereas init operands are outside.
      if (const auto while_loop = As<WhileStmt>(loop)) {
        RecordOperand(while_loop->condition_, UseKind::Metadata, 0);
      }
    } else {
      site_ = NewSite(nullptr, Boundary::BranchEntry);
    }
    VisitStmt(body->stmts_);
    if (!body->yield_values_.empty()) {
      site_ = NewSite(body->stmts_, Boundary::ControlFlow);
      RecordOperands(body->yield_values_, UseKind::Yield);
    }
    site_ = outer_site;
    region_ = outer_region;
  }

  template <class Control>
  void FinishControl(const Control& stmt, RegionId first, std::optional<RegionId> second = std::nullopt) {
    const auto exit = NewSite(nullptr, Boundary::ControlExit);
    result_.regions[first].exit_site = exit;
    if (second) result_.regions[*second].exit_site = exit;
    const auto owner = site_;
    site_ = exit;
    if (const auto loop = As<LoopStmt>(StmtPtr(stmt))) {
      DefineLoopPorts(stmt->return_vars_, loop->iter_args_);
    } else if (const auto branch = As<IfStmt>(StmtPtr(stmt))) {
      DefineResults(branch->return_vars_);
      for (const auto result : result_.sites[exit].results) {
        auto& tensor = result_.tensors[result];
        auto& sources = tensor.branch_sources.emplace();
        for (const auto& arm : {branch->then_body_, branch->else_body_}) {
          ExprPtr backing;
          const auto* binding = FindBinding(arm->yield_values_[tensor.result_slot], backing);
          if (!tensor.field.empty() || !binding || !binding->tile) {
            sources.clear();
            break;
          }
          sources.push_back(*binding->tile);
        }
      }
    }
    site_ = owner;
  }

  void FinalizeRegions() {
    std::vector<bool> jumps(result_.regions.size());
    std::vector<bool> returns(result_.regions.size());
    std::vector<bool> nonreturning(result_.regions.size());
    std::vector<bool> nonreturning_exit(result_.sites.size());
    for (const auto& site : result_.sites) {
      if (site.boundary == Boundary::Return) returns[site.region] = true;
      if (As<BreakStmt>(site.statement) || As<ContinueStmt>(site.statement)) jumps[site.region] = true;
    }
    // Fold escapes and possible non-return through the region tree once.
    // A child cannot be counted as covering the suffix after its own exit.
    for (RegionId id = result_.regions.size(); id-- > 0;) {
      auto& region = result_.regions[id];
      if (!region.enclosing_site) continue;
      const auto& owner = result_.sites[*region.enclosing_site];
      region.allows_local_choices &= !jumps[id] && !returns[id];
      const bool inactive = region.local_executions == 0;
      if (!inactive && jumps[id] && region.role != RegionRole::Loop) jumps[owner.region] = true;
      if (!inactive && returns[id]) returns[owner.region] = true;
      const bool may_not_return = nonreturning[id] || returns[id] || As<WhileStmt>(owner.statement);
      if (!inactive && may_not_return) {
        nonreturning[owner.region] = true;
        if (region.exit_site) nonreturning_exit[*region.exit_site] = true;
      }
    }
    for (RegionId id = 0; id < result_.regions.size(); ++id) {
      auto& region = result_.regions[id];
      if (!region.enclosing_site) continue;
      const auto& outer = result_.regions[result_.sites[*region.enclosing_site].region];
      region.allows_local_choices &= outer.allows_local_choices && !outer.split_axis;
      if (outer.executions == 0 || region.local_executions == 0) {
        region.executions = 0;
      } else if (region.local_executions && !nonreturning[id] && !jumps[id] && !returns[id]) {
        const auto outer_count = outer.PricingExecutions();
        if (outer_count && *outer_count <= UINT64_MAX / *region.local_executions) {
          auto& count = outer.executions ? region.executions : region.relative_executions;
          count = *outer_count * *region.local_executions;
        }
      } else if (region.allows_local_choices) {
        // A dynamic predicate creates a new count. The first local unit is
        // one visit to the body, with no assumed absolute frequency.
        region.relative_executions = 1;
      }
    }
    std::vector<SiteId> interval(result_.regions.size());
    std::vector<bool> blocked(result_.regions.size());
    std::unordered_map<const Function*, std::unordered_set<const Var*>> gm_bases;
    for (SiteId id = 0; id < result_.sites.size(); ++id) {
      auto& site = result_.sites[id];
      auto& region = result_.regions[site.region];
      if (site.boundary == Boundary::Entry || site.boundary == Boundary::LoopEntry ||
          site.boundary == Boundary::BranchEntry || site.boundary == Boundary::ControlExit) {
        interval[site.region] = id;
      }
      if (region.enclosing_site && result_.sites[*region.enclosing_site].blocked_suffix) {
        region.allows_local_choices = false;
        blocked[site.region] = true;
      }
      site.blocked_suffix = blocked[site.region] || nonreturning_exit[id];
      blocked[site.region] = site.blocked_suffix;
      site.interval_start = interval[site.region];
      if (result_.IsFixed(id)) {
        for (auto& use : site.uses) use.fixed = true;
      }
      if (site.boundary == Boundary::Entry && !region.enclosing_site) {
        auto& bases = gm_bases[region.function.get()];
        for (const auto& param : region.function->params_) {
          if (As<TensorType>(param->GetType())) bases.insert(param.get());
        }
      } else if (site.store_operands && !site.opaque_execution && !result_.IsFixed(id)) {
        auto& bases = gm_bases[region.function.get()];
        // An assignment-form write preserves the destination handle for
        // subsequent stores, including when its own Tile read is fixed.
        auto& store = *site.store_operands;
        const auto assign = As<AssignStmt>(site.statement);
        const auto eval = As<EvalStmt>(site.statement);
        const auto& call = site.invocation;
        const bool assigns_destination =
            assign && assign->value_ == call && structural_equal(assign->var_->GetType(), call->GetType());
        if (bases.count(store.destination.get()) && (assigns_destination || (eval && eval->expr_ == call))) {
          store.gm_write_chain = true;
          if (assign) bases.insert(assign->var_.get());
        }
      }
      if (site.boundary == Boundary::ControlFlow || site.boundary == Boundary::Scope ||
          site.boundary == Boundary::Call || site.boundary == Boundary::Submit ||
          site.boundary == Boundary::Return || site.opaque_execution || As<InlineStmt>(site.statement)) {
        interval[site.region] = id + 1;
      }
    }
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
      const auto* mapping = entry && entry->GetLogicalAccess() ? &*entry->GetLogicalAccess() : nullptr;
      const bool load = mapping && std::holds_alternative<LoadAccess>(*mapping);
      const bool store = mapping && std::holds_alternative<StoreAccess>(*mapping);
      if (As<GlobalVar>(call->op_)) {
        site.boundary = Boundary::Call;
      } else if (entry) {
        if (As<TupleType>(call->GetType())) site.boundary = Boundary::Tuple;
        if (const auto tile_result = As<TileType>(result_type);
            tile_result && As<TileType>(call->GetType())) {
          site.boundary = Boundary::None;
        } else if (store) {
          site.access = ResolveSiteAccess(*entry, *call, nullptr, site.access_failure);
          if (site.access) site.boundary = Boundary::None;
        }
      }
      const auto tile_result = As<TileType>(result_type);
      if (load) site.load = ResolveLoadAccess(*call, *entry, tile_result);
      if (entry && site.boundary == Boundary::None && !site.access) {
        if (load) {
          if (site.load) {
            site.access = *site.load;
          } else {
            site.access_failure = AccessFailure::IncompatibleCall;
          }
        } else {
          site.access = ResolveSiteAccess(*entry, *call, tile_result, site.access_failure);
        }
        if (!site.access) site.boundary = Boundary::Opaque;
      }
      for (size_t slot = 0; slot < call->args_.size(); ++slot) {
        const bool window_metadata = (load && slot != 0) || (store && slot == 1);
        const bool descriptor = entry && entry->IsDescriptorArg(slot);
        RecordOperand(call->args_[slot], window_metadata || descriptor ? UseKind::Metadata : UseKind::Argument,
                      slot);
      }
      RecordAttributes(call->attrs_, 0);
      RecordAttributes(call->kwargs_, call->attrs_.size());
      if (entry && entry->GetIRStage() == OpIRStage::Functional) {
        ResolveEffects(site, *call, *entry, tile_result);
        if (store) RecordStoreOperands(site, *call, *entry);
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

  void ResolveEffects(LayoutSite& site, const Call& call, const OpRegistryEntry& entry,
                      const TileTypePtr& result) {
    const auto execution = entry.GetExecutionMemoryAccessEvidence();
    const auto coverage = entry.GetTileResultCoverage(call);
    const bool functional = execution == ExecutionMemoryAccessEvidence::Functional;
    const bool no_access = execution == ExecutionMemoryAccessEvidence::NoAccess;
    site.result_allocation = functional || entry.AllocatesTileResult();
    site.result_may_write = !no_access;
    site.unknown_effects = !functional && !no_access && !entry.HasDeclaredArgEffects() &&
                           !entry.HasCompleteCallOperandRoles(call);
    if (const auto patch = entry.ResolveTileOriginWrite(call)) {
      site.origin_write = std::array{patch->destination, patch->source};
    }
    for (auto& use : site.uses) {
      if (use.kind != UseKind::Argument ||
          (!use.tensor && !As<TileType>(use.operand->GetType()) && !AsTensorTypeLike(use.operand->GetType()))) {
        continue;
      }
      if (use.operand != call.args_[use.slot]) {
        use.effect = OperandEffect::Unknown;
        continue;
      }
      const auto role = entry.ResolveCallOperandRole(call, use.slot);
      use.workspace = entry.IsWorkspaceArg(use.slot) || role == CallOperandRole::Scratch;
      use.fixed |= use.workspace || entry.GetOutputReusesInputArg() == use.slot;
      use.forbids_output_alias = !entry.IsInplaceSafe() || entry.ForbidOutputAliasArgs().count(use.slot);
      if (use.workspace) {
        use.effect = OperandEffect::Write;
      } else if (no_access) {
        if (entry.GetOutputReusesInputArg() == use.slot) use.effect = OperandEffect::DescriptorWrite;
      } else if (role == CallOperandRole::Read) {
        use.effect = OperandEffect::Read;
      } else if (entry.HasExplicitArgEffect(use.slot)) {
        switch (entry.GetArgEffect(use.slot, call.kwargs_)) {
          case ArgEffect::Read:
            use.effect = OperandEffect::Read;
            break;
          case ArgEffect::Write:
            use.effect = OperandEffect::Write;
            break;
          case ArgEffect::ReadWrite:
            use.effect = OperandEffect::ReadWrite;
            break;
        }
      } else if (functional && (use.tensor || As<TileType>(use.operand->GetType()))) {
        use.effect = OperandEffect::Read;
      } else if (entry.HasDeclaredArgEffect(use.slot)) {
        use.effect = OperandEffect::ReadOnly;
      } else {
        use.effect = OperandEffect::Unknown;
      }
    }
    const auto declared = As<TileType>(call.GetType());
    if (declared && result && declared->dtype_ == result->dtype_ &&
        (!declared->memory_space_ || !result->memory_space_ || declared->memory_space_ == result->memory_space_) &&
        ValidExtentsEqual(declared->shape_, result->shape_) &&
        ValidExtentsEqual(GetValidShape(declared), GetValidShape(result))) {
      site.result_defines_valid = coverage == TileResultCoverage::ValidRegion ||
                                  (coverage == TileResultCoverage::CheckedDomain && site.access.has_value());
    }
  }

  void RecordStoreOperands(LayoutSite& site, const Call& call, const OpRegistryEntry& entry) {
    const auto slot = entry.GetOutputReusesInputArg();
    if (!slot || *slot >= call.args_.size() || !entry.HasExplicitArgEffect(*slot) ||
        entry.GetArgEffect(*slot, call.kwargs_) != ArgEffect::Write) {
      return;
    }
    auto destination = AsVarLike(call.args_[*slot]);
    if (!destination) return;
    site.store_operands = StoreOperands{std::nullopt, *slot, std::move(destination)};
    if (!site.access) return;
    size_t tile_ports = 0;
    for (size_t occurrence = 0; occurrence < site.uses.size(); ++occurrence) {
      const auto& use = site.uses[occurrence];
      if (use.effect != OperandEffect::Read || !ReadsDataArgument(*site.access, use.slot)) continue;
      auto& input = site.store_operands->input_occurrence;
      if (++tile_ports == 1 && use.tensor && use.operand == call.args_[use.slot]) {
        input = occurrence;
      } else {
        input.reset();
      }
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
  void DefineLoopPorts(const Vars& vars, const std::vector<IterArgPtr>& args) {
    for (size_t slot = 0; slot < vars.size(); ++slot) {
      Define(vars[slot], slot);
      if (slot >= args.size() || !As<TileType>(vars[slot]->GetType())) continue;
      const auto init = AsVarLike(args[slot]->initValue_);
      const auto binding = bindings_.find(init.get());
      if (binding == bindings_.end() || !binding->second.tile) continue;
      result_.tensors[*bindings_.at(vars[slot].get()).tile].carry_init = binding->second.tile;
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
    if (!expr) return;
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
    site.uses.push_back(
        {kind_, slot_, expr, tensor, crossing || kind_ == UseKind::Metadata, false, {}, false});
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
  return site.boundary != Boundary::None || site.blocked_suffix || !region.allows_local_choices ||
         region.split_axis.has_value();
}

std::optional<UseId> FindFixedStoreInput(const LayoutAnalysis& graph, SiteId id) {
  if (id >= graph.sites.size()) return std::nullopt;
  const auto& site = graph.sites[id];
  const auto& store = site.store_operands;
  if (!store || !store->gm_write_chain || !store->input_occurrence ||
      *store->input_occurrence >= site.uses.size()) {
    return std::nullopt;
  }
  const auto& use = site.uses[*store->input_occurrence];
  const auto call = As<Call>(site.invocation);
  if (!call || !site.access || use.kind != UseKind::Argument || use.workspace || !use.tensor ||
      *use.tensor >= graph.tensors.size() || use.slot >= call->args_.size() ||
      !ReadsDataArgument(*site.access, use.slot) || use.operand != call->args_[use.slot]) {
    return std::nullopt;
  }
  return UseId{id, *store->input_occurrence};
}

std::optional<TensorId> FindPrivateTemporary(const LayoutAnalysis& graph, SiteId id) {
  const auto& site = graph.sites[id];
  const auto slot = site.access ? AccessTemporary(*site.access) : std::nullopt;
  if (!slot) return std::nullopt;
  for (const auto& use : site.uses) {
    if (!use.workspace || use.slot != *slot || !use.tensor) continue;
    const auto& temporary = graph.tensors[*use.tensor];
    const auto& definition = graph.sites[temporary.defined_at];
    if (temporary.storage.fresh && !temporary.storage.memref && temporary.users.size() == 1 &&
        temporary.defined_at < id && definition.region == site.region &&
        definition.interval_start == site.interval_start && As<AssignStmt>(definition.statement) &&
        IsOp(As<Call>(definition.invocation), "tile.create")) {
      return use.tensor;
    }
  }
  return std::nullopt;
}

LayoutAnalysis AnalyzeLayout(ProgramPtr program) { return Analyzer{}.Analyze(std::move(program)); }

LayoutAnalysis AnalyzeLayoutFunction(const FunctionPtr& function) { return Analyzer{}.Analyze(function); }

}  // namespace pypto::ir::layout_analysis
