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

#include "src/ir/transforms/utils/sync_gm_invocation.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_handler.h"
#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/codegen/gm_pipe_layout_evidence.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/sync.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/alloc_batching.h"
#include "pypto/ir/transforms/utils/compact_sync_analysis.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/transforms/utils/scalar_offset_facts.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/wrapper_call_utils.h"

namespace pypto::ir::sync {

bool IsHostOrchestrator(const FunctionPtr& function) {
  // The public distributed entry has an explicit HOST role. The generic
  // Orchestration function type denotes a CHIP body.
  return function->func_type_ == FunctionType::Opaque && function->level_ == Level::HOST &&
         function->role_ == Role::Orchestrator && function->body_ && !function->requires_runtime_binding_ &&
         !function->HasAttr(kAttrExternalSource) && !function->HasAttr(kAttrBuiltinTemplateDir);
}

namespace {

bool IsPlainTensor(const VarPtr& value) {
  const auto tensor = value ? As<TensorType>(value->GetType()) : nullptr;
  return tensor && !tensor->tensor_view_;
}

bool IsManagedPlaceholder(const TypePtr& type) {
  const auto tensor = As<TensorType>(type);
  return tensor && !tensor->tensor_view_ && tensor->dtype_ == DataType::FP32 && tensor->shape_.size() == 1 &&
         transform_utils::EvalConstInt(tensor->shape_.front()) == 1;
}

bool IsManagedCreate(const AssignStmtPtr& statement) {
  const auto call = As<Call>(statement->value_);
  if (!alloc_batching::IsInjectedGMPipeCreateVar(statement->var_) || !IsOp(call, "tensor.create") ||
      call->args_.size() != 1 || !IsManagedPlaceholder(statement->var_->GetType()) ||
      !IsManagedPlaceholder(call->GetType())) {
    return false;
  }
  const auto shape = As<MakeTuple>(call->args_.front());
  return shape && shape->elements_.size() == 1 &&
         transform_utils::EvalConstInt(shape->elements_.front()) == 1 &&
         call->GetKwarg<DataType>("dtype", DataType::FP32) == DataType::FP32 &&
         call->GetKwarg<TensorLayout>("layout", TensorLayout::ND) == TensorLayout::ND &&
         call->GetKwarg<bool>("manual_dep", false);
}

enum class OriginKind { Formal, Fresh, Unknown };
struct Origin {
  const Var* root = nullptr;
  OriginKind kind = OriginKind::Unknown;

  bool Known() const { return kind != OriginKind::Unknown; }
  bool operator==(const Origin& other) const { return root == other.root && kind == other.kind; }
};

// Empty alternatives start at the fixed point's bottom. An opaque origin or
// a union beyond the bound moves to top and can alias any actual.
struct OriginAlternatives {
  static constexpr size_t kMaxRoots = 8;

  bool unknown = false;
  std::vector<Origin> roots;

  bool Join(const OriginAlternatives& incoming) {
    if (unknown || this == &incoming) {
      return false;
    }
    if (incoming.unknown) {
      *this = {true, {}};
      return true;
    }
    const auto before = roots.size();
    for (const auto& origin : incoming.roots) {
      const bool already_present = std::find(roots.begin(), roots.end(), origin) != roots.end();
      if (already_present) {
        continue;
      }
      const bool at_capacity = roots.size() == kMaxRoots;
      if (at_capacity) {
        *this = {true, {}};
        return true;
      }
      roots.push_back(origin);
    }
    return roots.size() != before;
  }

  Origin Singleton() const { return roots.size() == 1 ? roots.front() : Origin{}; }
};

// A tensor-valued path within an SSA binding. Tensor variables use the empty
// path. Tuple projections and yields use the same equations as scalar bindings.
struct StorageSlot {
  const Var* value = nullptr;
  std::vector<size_t> path;

  bool operator<(const StorageSlot& other) const {
    if (value != other.value) return std::less<const Var*>{}(value, other.value);
    return path < other.path;
  }
};

struct Site {
  struct Actual {
    const Var* value;
    AssignStmtPtr managed_create;
    StorageSlot storage;
    bool tensor;
    ArgDirection direction;
  };

  Span span;
  bool qualified;
  StmtPtr statement;
  const SeqStmts* sequence;
  std::vector<Actual> arguments;
  // TaskId and the tuple binding of its directly named producer.
  std::vector<std::pair<const Var*, const Var*>> direct_dependencies;
  bool manual;
  bool repeated;
  bool runtime_cluster_count;
  const Var* cluster_count_binding;
  ExprPtr effective_count;
};

// A formal carries the dispatch width only if all incoming sites agree.
void JoinCoordinates(std::optional<SyncDispatchCoordinates>& coordinates, int64_t minimum, int64_t maximum,
                     std::set<size_t> formals) {
  if (!coordinates) {
    coordinates = SyncDispatchCoordinates{{minimum, maximum}, std::move(formals)};
    return;
  }
  coordinates->block_count.first = std::min(coordinates->block_count.first, minimum);
  coordinates->block_count.second = std::max(coordinates->block_count.second, maximum);
  auto& common = coordinates->width_parameters;
  for (auto it = common.begin(); it != common.end();) {
    if (!formals.count(*it)) {
      it = common.erase(it);
    } else {
      ++it;
    }
  }
}

// An identical physical base can expose an already-known external alias.
// Unequal bases do not imply separation of externally supplied tensors.
const Expr* KnownAliasIdentity(const Origin& origin) {
  if (origin.kind != OriginKind::Formal) return origin.root;
  const auto tensor = As<TensorType>(origin.root->GetType());
  const auto memref = tensor->memref_.value_or(nullptr);
  return memref && memref->base_ ? memref->base_.get() : origin.root;
}

using ReturnParamCache = std::unordered_map<const Function*, std::vector<std::optional<size_t>>>;

std::vector<std::optional<size_t>> QualifiedReturnParams(const FunctionPtr& callee) {
  if (!callee->body_) {
    return {};
  }
  if (callee->HasAttr(kAttrExternalSource)) {
    return return_lineage::ExplicitReturnedParamIndices(callee);
  }
  // Public sync passes can see early returns. Visit statements alone so
  // finding those exits does not walk shared expression DAGs.
  class ReturnSites final : public IRVisitor {
   public:
    std::vector<ReturnStmtPtr> statements;
    void VisitExpr(const ExprPtr&) override {}

   protected:
    void VisitStmt_(const ReturnStmtPtr& statement) override { statements.push_back(statement); }
  } exits;
  exits.VisitStmt(callee->body_);
  if (exits.statements.empty()) {
    return {};
  }
  std::unordered_map<const Var*, size_t> positions;
  for (size_t i = 0; i < callee->params_.size(); ++i) {
    positions.emplace(callee->params_[i].get(), i);
  }
  const auto& first = exits.statements.front()->value_;
  std::vector<std::optional<size_t>> parameters(first.size());
  for (size_t i = 0; i < first.size(); ++i) {
    if (const auto position = positions.find(AsVarLike(first[i]).get()); position != positions.end()) {
      parameters[i] = position->second;
    }
  }
  for (const auto& statement : exits.statements) {
    if (statement->value_.size() != parameters.size()) {
      return {};
    }
    for (size_t i = 0; i < parameters.size(); ++i) {
      if (parameters[i] && statement->value_[i] != callee->params_.at(*parameters[i])) {
        parameters[i].reset();
      }
    }
  }

  // Host tuple aliases use the structural parameter map only when it covers
  // every tensor result. A positional fallback otherwise affects the whole
  // tuple, including slots with known returns. The callee's signature does
  // not include the TaskId appended to a Submit result.
  const auto& results = callee->return_types_;
  if (results.size() > 1) {
    if (parameters.size() < results.size()) {
      return {};
    }
    for (size_t i = 0; i < results.size(); ++i) {
      if (AsTensorTypeLike(results[i]) && !parameters[i]) {
        return {};
      }
    }
  }
  return parameters;
}

bool IsChipOrchestrator(const FunctionPtr& function) {
  return function->func_type_ == FunctionType::Orchestration && function->level_ == Level::CHIP &&
         function->role_ == Role::Orchestrator;
}

// Graph and HOST/CHIP forwarding prove explicit dispatches, allocation/view
// operations and ordinary SSA control. A direct return of a formal cannot
// qualify a body containing a nested or unknown call.
class GmForwardingBody final : public IRVisitor {
 public:
  GmForwardingBody(const ProgramPtr& program, bool host) : program_(program), host_(host) {}

  bool valid = true;
  std::set<std::string> forwarders;

  void VisitStmt(const StmtPtr& stmt) override {
    if (!stmt || !valid) return;
    valid = As<SeqStmts>(stmt) || As<AssignStmt>(stmt) || As<EvalStmt>(stmt) || As<IfStmt>(stmt) ||
            As<ForStmt>(stmt) || As<ReturnStmt>(stmt) || As<YieldStmt>(stmt) || As<RuntimeScopeStmt>(stmt);
    if (valid) IRVisitor::VisitStmt(stmt);
  }

  void VisitExpr(const ExprPtr& expr) override {
    if (!expr || !valid) return;
    if (As<Call>(expr) || As<Submit>(expr)) {
      // Check calls at each position, even when the expression is shared.
      // Only a complete assignment RHS or evaluation can submit work.
      valid = expr.get() == direct_ && IsDispatchOrHostValue(transform_utils::AsCallOrSubmitView(expr));
      if (valid) IRVisitor::VisitExpr(expr);
      return;
    }
    if (!visited_.insert(expr.get()).second) return;
    valid = AsVarLike(expr) || As<ConstInt>(expr) || As<ConstFloat>(expr) || As<ConstBool>(expr) ||
            As<BinaryExpr>(expr) || As<UnaryExpr>(expr) || As<MakeTuple>(expr) || As<TupleGetItemExpr>(expr);
    if (valid) IRVisitor::VisitExpr(expr);
  }

 protected:
  void VisitStmt_(const AssignStmtPtr& stmt) override { VisitDirect(stmt->value_); }
  void VisitStmt_(const EvalStmtPtr& stmt) override { VisitDirect(stmt->expr_); }

 private:
  const ProgramPtr& program_;
  bool host_;
  const Expr* direct_ = nullptr;
  std::unordered_set<const Expr*> visited_;

  void VisitDirect(const ExprPtr& expr) {
    direct_ = expr.get();
    VisitExpr(expr);
    direct_ = nullptr;
  }

  bool IsDispatchOrHostValue(const CallPtr& call) {
    if (const auto global = As<GlobalVar>(call->op_)) {
      const auto callee = program_->GetFunction(global->name_);
      if (!callee || !callee->body_ || callee->requires_runtime_binding_ ||
          callee->HasAttr(kAttrExternalSource) || callee->HasAttr(kAttrBuiltinTemplateDir)) {
        return false;
      }
      const bool forwarder = host_ ? IsChipOrchestrator(callee) : callee->func_type_ == FunctionType::Graph;
      if (forwarder) {
        forwarders.insert(global->name_);
        return true;
      }
      return !host_ && (callee->func_type_ == FunctionType::Spmd ||
                        callee->func_type_ == FunctionType::Group || IsInCoreType(callee->func_type_));
    }
    return IsOp(call, "tensor.create") || IsOp(call, "tensor.reshape") || IsOp(call, "tensor.slice") ||
           IsOp(call, "tensor.dim") || IsOp(call, "system.available_cluster_count") ||
           IsOp(call, "system.available_aiv_count");
  }
};

// A root inventory records exact storage-origin equations at lexical cuts.
// Tensor creates name fresh allocations. Formal names and memrefs cannot prove
// separation of externally supplied buffers. The bounded union grows
// monotonically through joins and loop cycles. Peer checks use its singleton
// projection and ordinary GM separation can use every enumerated origin.
class RootInventory final : public IRVisitor {
 public:
  RootInventory(const FunctionPtr& root, const std::set<std::string>& dispatches, const ProgramPtr& program,
                ReturnParamCache& returns, int64_t max_clusters, bool allow_slice_origins = false)
      : dispatches_(dispatches),
        program_(program),
        returns_(returns),
        max_clusters_(max_clusters),
        allow_slice_origins_(allow_slice_origins) {
    for (size_t i = 0; i < root->params_.size(); ++i) {
      const auto& formal = root->params_[i];
      formal_names_.insert(formal->name_hint_);
      Define(formal);
      if (IsPlainTensor(formal)) {
        formal_positions_.emplace(formal.get(), i);
        Update({formal.get(), {}}, {false, {{formal.get(), OriginKind::Formal}}});
      }
    }
    VisitStmt(root->body_);
    Propagate(0);
    const size_t settled = pending_.size();
    for (const auto& [value, flow] : flows_) {
      if (!flow.origins.unknown && flow.origins.roots.empty()) {
        Update(value, kUnknown);
      }
    }
    Propagate(settled);
  }

  void Check(const FunctionPtr& launch, const std::set<size_t>& ordinary_formals, size_t workspace_formal,
             int64_t elements, const SyncInvocationEvidence& invocation, bool sharded) const {
    const auto found = calls_.find(launch->name_);
    CHECK(found != calls_.end()) << "Peer Group invocation lacks a visible root call";
    for (const auto& site : found->second) {
      CHECK_SPAN(site.qualified, site.span)
          << "Peer Group GM proof requires a direct root invocation with explicit tensor actuals";
      CheckArguments(site, ordinary_formals, workspace_formal);
      CheckSite(launch, site, workspace_formal, elements, invocation, sharded);
    }
  }

  std::optional<SyncDispatchCoordinates> LaunchCoordinates(const FunctionPtr& launch,
                                                           const SyncInvocationEvidence& invocation) const {
    const auto found = calls_.find(launch->name_);
    if (found == calls_.end() || launch->func_type_ != FunctionType::Spmd) return std::nullopt;
    std::optional<SyncDispatchCoordinates> coordinates;
    for (const auto& site : found->second) {
      const auto& count = site.effective_count;
      if (!site.qualified || !count ||
          (site.cluster_count_binding && definitions_.at(site.cluster_count_binding) != 1)) {
        return std::nullopt;
      }
      const auto maximum = MaxLaunchCount(launch, count, site, invocation);
      if (maximum <= 0 || maximum > std::numeric_limits<int16_t>::max()) return std::nullopt;
      // The dispatch accepts a nonempty positive width. Only a representable
      // width can also denote the original scalar after LaunchSpec conversion.
      const int64_t minimum = transform_utils::EvalConstInt(count).value_or(1);
      std::set<size_t> formals;
      if (const auto variable = AsVarLike(count)) {
        for (size_t i = 0; i < site.arguments.size(); ++i) {
          if (site.arguments[i].value == variable.get() && As<ScalarType>(launch->params_[i]->GetType()) &&
              GetScalarDtype(launch->params_[i]) == GetScalarDtype(variable)) {
            formals.insert(i);
          }
        }
      }
      JoinCoordinates(coordinates, minimum, maximum, std::move(formals));
    }
    return coordinates;
  }

  void CheckHostRankOneExtent(const FunctionPtr& launch, size_t formal, const TensorType& expected) const {
    const auto matches = [&](const Var* value) {
      const auto type = value ? As<TensorType>(value->GetType()) : nullptr;
      return type && !type->tensor_view_ && type->dtype_ == expected.dtype_ &&
             tile_view_semantics::ShapeExprListsEquivalent(type->shape_, expected.shape_);
    };
    CHECK(matches(launch->params_.at(formal).get()))
        << "Peer scalar GM address requires its original packed rank-one launch shape";
    for (const auto& site : calls_.at(launch->name_)) {
      const auto* argument = site.arguments.at(formal).value;
      const auto origin = StorageOf(argument);
      // The actual root formal is described by the runtime Tensor ABI,
      // whose shapes[0] is uint32_t. Do not use this evidence for constructed
      // views or for a value that merely shares the original backing storage.
      CHECK_SPAN(origin.kind == OriginKind::Formal && origin.root == argument && matches(argument), site.span)
          << "Peer scalar GM address requires a direct bounded host Tensor extent";
    }
  }

  void CheckScalarReads(const FunctionPtr& launch, const InvocationGmEffects& effects,
                        bool disjoint_gm) const {
    const auto sites = calls_.find(launch->name_);
    CHECK(sites != calls_.end() && !sites->second.empty()) << "Cached scalar GM read has no known launch";
    for (const auto& site : sites->second) {
      CHECK_SPAN(site.qualified, site.span) << "Cached scalar GM read requires a qualified root launch";
      std::unordered_set<const Expr*> writes;
      bool writes_formal = false;
      for (const auto write : effects.writes) {
        const auto origin = StorageOf(site.arguments.at(write).value);
        writes.insert(KnownAliasIdentity(origin));
        writes_formal |= origin.kind == OriginKind::Formal;
      }
      for (const auto read : effects.scalar_reads) {
        const auto read_origin = StorageOf(site.arguments.at(read).value);
        CHECK_SPAN(
            read_origin.Known() && !writes.count(nullptr) && !writes.count(KnownAliasIdentity(read_origin)),
            site.span)
            << "Cached scalar GM read aliases a GM write in the dispatch";
        CHECK_SPAN(disjoint_gm || read_origin.kind == OriginKind::Fresh || !writes_formal, site.span)
            << "Cached scalar GM read may alias a GM write without a disjoint GM contract";
      }
    }
  }

  const std::vector<Site>* Sites(const std::string& callee) const {
    const auto found = calls_.find(callee);
    return found == calls_.end() ? nullptr : &found->second;
  }

  const auto& AllSites() const { return calls_; }
  bool HasOpaqueManualEffect() const { return has_opaque_manual_effect_; }

  bool OptsOutOfTaskTracking(const Site& site, size_t formal) const {
    const auto& actual = site.arguments.at(formal);
    if (site.manual || actual.direction == ArgDirection::NoDep) return true;
    const auto& origins = ActualOrigins(site, formal);
    return std::any_of(origins.roots.begin(), origins.roots.end(), [&](const auto& origin) {
      return manual_tensor_roots_.count(origin.root) != 0;
    });
  }

  bool ExplicitlyOrdered(const Site& a, const Site& b) const {
    if (!a.qualified || !b.qualified || !a.sequence || a.sequence != b.sequence || a.repeated || b.repeated) {
      return false;
    }
    return DependsOn(a, b) || DependsOn(b, a);
  }

  const OriginAlternatives& ActualOrigins(const Site& site, size_t formal) const {
    return StorageAlternativesOf(site.arguments.at(formal).storage);
  }

  size_t FormalPosition(const Origin& origin) const { return formal_positions_.at(origin.root); }

  bool FreshAfterOpaqueActual(const Site& site, size_t fresh, size_t opaque) const {
    const auto* fresh_var = site.arguments.at(fresh).value;
    const auto* opaque_var = site.arguments.at(opaque).value;
    const auto fresh_def = linear_definitions_.find(fresh_var);
    const auto opaque_def = linear_definitions_.find(opaque_var);
    // Both handles must be defined directly in the launch's statement list.
    // An opaque result already bound before an allocation cannot reference
    // that new storage. A later result, join, or loop-carried alias can.
    return site.sequence && fresh_def != linear_definitions_.end() && opaque_def != linear_definitions_.end() &&
           fresh_def->second.first == site.sequence && opaque_def->second.first == site.sequence &&
           StorageOf(fresh_var) == Origin{fresh_var, OriginKind::Fresh} &&
           definitions_.at(fresh_var) == 1 && definitions_.at(opaque_var) == 1 &&
           opaque_def->second.second < fresh_def->second.second;
  }

  void RetainIsolated(const FunctionPtr& launch, const std::set<size_t>& ordinary, std::set<size_t>& isolated,
                      bool allow_alternatives = false, bool disjoint_formals = false) const {
    const auto found = calls_.find(launch->name_);
    if (found == calls_.end()) {
      isolated.clear();
      return;
    }
    for (const auto& site : found->second) {
      if (!site.qualified) {
        isolated.clear();
        return;
      }
      std::unordered_map<const Expr*, size_t> first_formal;
      for (const auto formal : ordinary) {
        const auto& actual = ActualOrigins(site, formal);
        // An opaque actual could itself be a view of any fresh allocation at this site.
        const bool singleton = actual.roots.size() == 1;
        if (actual.unknown || actual.roots.empty() || (!allow_alternatives && !singleton)) {
          isolated.clear();
          return;
        }
        for (const auto& origin : actual.roots) {
          if (origin.kind != OriginKind::Fresh && !disjoint_formals) {
            isolated.erase(formal);
            continue;
          }
          const auto [prior, unique] = first_formal.emplace(KnownAliasIdentity(origin), formal);
          if (!unique && prior->second != formal) {
            isolated.erase(prior->second);
            isolated.erase(formal);
          }
        }
      }
    }
  }

  void CheckArguments(const FunctionPtr& launch, const std::set<size_t>& ordinary_formals,
                      size_t workspace_formal) const {
    for (const auto& site : calls_.at(launch->name_)) {
      CheckArguments(site, ordinary_formals, workspace_formal);
    }
  }

  void VisitStmt(const StmtPtr& statement) override {
    const bool previous = qualified_;
    const auto previous_statement = statement_;
    const auto depth = live_order_.size();
    statement_ = statement;
    qualified_ &= As<SeqStmts>(statement) || As<RuntimeScopeStmt>(statement) || As<AssignStmt>(statement) ||
                  As<EvalStmt>(statement) || As<IfStmt>(statement) || As<ForStmt>(statement) ||
                  As<WhileStmt>(statement);
    IRVisitor::VisitStmt(statement);
    if (!qualified_) Restore(depth);
    statement_ = previous_statement;
    qualified_ = previous;
  }

  void VisitExpr(const ExprPtr& expression) override {
    if (const auto var = AsVarLike(expression)) {
      ++uses_[var.get()];
    } else if (expression && (expression.get() == direct_ || visited_.insert(expression.get()).second)) {
      // Read a direct RHS at every statement cut. A nested expression is
      // traversed once, which suffices to refuse every nested Group use.
      IRVisitor::VisitExpr(expression);
    }
  }

 protected:
  void VisitStmt_(const AssignStmtPtr& assignment) override {
    VisitDirect(assignment->value_);
    const auto& variable = assignment->var_;
    const auto value = assignment->value_;
    const auto call = transform_utils::AsCallOrSubmitView(value);
    const bool fresh = IsOp(call, "tensor.create") && IsPlainTensor(variable);
    if (!fresh && !live_.count(variable.get())) Connect(variable, value);
    const bool first = Define(variable);
    assignments_.emplace(variable.get(), assignment);
    if (first && qualified_ && sequence_) {
      linear_definitions_.emplace(variable.get(), std::make_pair(sequence_, linear_definitions_.size()));
    }
    if (first && fresh) {
      Update({variable.get(), {}}, {false, {{variable.get(), OriginKind::Fresh}}});
      if (call->GetKwarg<bool>("manual_dep", false)) manual_tensor_roots_.insert(variable.get());
    }
    if (qualified_ && sequence_ && !formal_names_.count(variable->name_hint_) &&
        IsManagedCreate(assignment)) {
      active_creates_.try_emplace(variable.get(), sequence_, assignment);
    }
  }

  void VisitStmt_(const EvalStmtPtr& evaluation) override { VisitDirect(evaluation->expr_); }

  void VisitStmt_(const SeqStmtsPtr& sequence) override {
    const auto* parent = sequence_;
    sequence_ = sequence.get();
    IRVisitor::VisitStmt_(sequence);
    sequence_ = parent;
  }

  void VisitStmt_(const RuntimeScopeStmtPtr& scope) override {
    const auto* parent = sequence_;
    const bool previous_manual = manual_scope_;
    manual_scope_ |= scope->manual_;
    sequence_ = nullptr;
    // Runtime scopes are transparent to SSA; sizing consumers still have to
    // share the exact statement list used by the allocation emitter.
    IRVisitor::VisitStmt_(scope);
    sequence_ = parent;
    manual_scope_ = previous_manual;
  }

  void VisitStmt_(const IfStmtPtr& branch) override {
    VisitExpr(branch->condition_);
    const auto depth = live_order_.size();
    const auto walk_arm = [&](const StmtPtr& body) {
      if (body) VisitStmt(body);
      const auto yield = transform_utils::GetLastYieldStmt(body);
      for (size_t i = 0; i < branch->return_vars_.size(); ++i) {
        Connect(branch->return_vars_[i], YieldValue(yield, i));
      }
      Restore(depth);
    };
    walk_arm(branch->then_body_);
    walk_arm(branch->else_body_.value_or(nullptr));
    for (const auto& result : branch->return_vars_) Define(result);
  }

  void VisitStmt_(const ForStmtPtr& loop) override {
    VisitExpr(loop->start_);
    VisitExpr(loop->stop_);
    VisitExpr(loop->step_);
    VisitLoop(loop->iter_args_, loop->body_, loop->return_vars_);
  }

  void VisitStmt_(const WhileStmtPtr& loop) override {
    VisitExpr(loop->condition_);
    VisitLoop(loop->iter_args_, loop->body_, loop->return_vars_);
  }

  void VisitExpr_(const CallPtr& call) override {
    Record(call.get(), call);
    IRVisitor::VisitExpr_(call);
  }

  void VisitExpr_(const SubmitPtr& submit) override {
    Record(submit.get(), transform_utils::AsCallOrSubmitView(submit), submit);
    IRVisitor::VisitExpr_(submit);
  }

 private:
  struct Flow {
    OriginAlternatives origins;
    std::vector<StorageSlot> users;
  };

  const std::set<std::string>& dispatches_;
  ProgramPtr program_;
  ReturnParamCache& returns_;
  int64_t max_clusters_;
  bool allow_slice_origins_;
  bool qualified_ = true;
  bool manual_scope_ = false;
  bool inside_loop_ = false;
  bool has_opaque_manual_effect_ = false;
  const Expr* direct_ = nullptr;
  const SeqStmts* sequence_ = nullptr;
  StmtPtr statement_;
  std::set<std::string> formal_names_;
  std::unordered_map<const Var*, size_t> formal_positions_;
  std::unordered_set<const Expr*> visited_;
  std::unordered_set<const Var*> manual_tensor_roots_;
  std::unordered_set<const Var*> live_;
  std::vector<const Var*> live_order_;
  std::vector<StorageSlot> pending_;
  std::map<StorageSlot, Flow> flows_;
  std::unordered_map<const Var*, AssignStmtPtr> assignments_;
  std::unordered_map<const Var*, std::pair<const SeqStmts*, size_t>> linear_definitions_;
  std::unordered_map<const Var*, std::pair<const SeqStmts*, AssignStmtPtr>> active_creates_;
  std::unordered_map<const Var*, size_t> uses_, definitions_;
  std::map<std::string, std::vector<Site>> calls_;

  inline static const OriginAlternatives kUnknown{true, {}};

  void Propagate(size_t from) {
    for (size_t i = from; i < pending_.size(); ++i) {
      const auto& flow = flows_.at(pending_[i]);
      for (const auto& user : flow.users) {
        Update(user, flow.origins);
      }
    }
  }

  void Update(const StorageSlot& value, const OriginAlternatives& incoming) {
    if (flows_.at(value).origins.Join(incoming)) {
      pending_.push_back(value);
    }
  }

  template <typename Visitor>
  static void VisitTensorPaths(const TypePtr& type, std::vector<size_t>& path, const Visitor& visit) {
    if (As<TensorType>(type)) {
      visit(path);
    } else if (const auto tuple = As<TupleType>(type)) {
      for (size_t i = 0; i < tuple->types_.size(); ++i) {
        path.push_back(i);
        VisitTensorPaths(tuple->types_[i], path, visit);
        path.pop_back();
      }
    }
  }

  bool Define(const VarPtr& variable) {
    if (live_.insert(variable.get()).second) live_order_.push_back(variable.get());
    auto [entry, first] = definitions_.try_emplace(variable.get(), 1);
    if (!first) ++entry->second;
    std::vector<size_t> path;
    VisitTensorPaths(variable->GetType(), path, [&](const auto& tensor_path) {
      const StorageSlot slot{variable.get(), tensor_path};
      flows_.try_emplace(slot);
      // Public entry points also accept non-SSA callers. A repeated binding
      // invalidates every slot and its existing downstream equations.
      if (!first) Update(slot, kUnknown);
    });
    return first;
  }

  void Restore(size_t depth) {
    while (live_order_.size() > depth) {
      live_.erase(live_order_.back());
      live_order_.pop_back();
    }
  }

  const OriginAlternatives& StorageAlternativesOf(const StorageSlot& value) const {
    const auto found = flows_.find(value);
    return found == flows_.end() ? kUnknown : found->second.origins;
  }

  Origin StorageOf(const Var* value) const { return StorageAlternativesOf({value, {}}).Singleton(); }

  const Var* LiveVar(const ExprPtr& expression) const {
    const auto value = AsVarLike(expression);
    return live_.count(value.get()) ? value.get() : nullptr;
  }

  void Connect(const VarPtr& value, const ExprPtr& expression) {
    std::vector<size_t> path;
    VisitTensorPaths(value->GetType(), path, [&](const auto& tensor_path) {
      const StorageSlot slot{value.get(), tensor_path};
      const auto source = SourceOf(expression, tensor_path);
      flows_.try_emplace(slot);
      if (source.value) {
        flows_[source].users.push_back(slot);
      } else {
        Update(slot, kUnknown);
      }
    });
  }

  static ExprPtr YieldValue(const YieldStmtPtr& yield, size_t i) {
    return yield && i < yield->value_.size() ? yield->value_[i] : nullptr;
  }

  void VisitLoop(const std::vector<IterArgPtr>& iter_args, const StmtPtr& body,
                 const std::vector<VarPtr>& results) {
    const auto depth = live_order_.size();
    for (const auto& arg : iter_args) {
      VisitExpr(arg->initValue_);
      Connect(arg, arg->initValue_);
    }
    for (const auto& arg : iter_args) Define(arg);
    const bool previous_loop = inside_loop_;
    inside_loop_ = true;
    VisitStmt(body);
    inside_loop_ = previous_loop;
    const auto yield = transform_utils::GetLastYieldStmt(body);
    for (size_t i = 0; i < iter_args.size(); ++i) Connect(iter_args[i], YieldValue(yield, i));
    for (size_t i = 0; i < results.size(); ++i) {
      // The carry equation contains both the zero-trip initial value and all
      // loop backedges. Taking its origin is safe even when a loop never runs.
      Connect(results[i], i < iter_args.size() ? iter_args[i] : nullptr);
    }
    Restore(depth);
    for (const auto& result : results) Define(result);
  }

  const Var* ReturnOrigin(const CallPtr& call, size_t index) {
    const auto global = call ? As<GlobalVar>(call->op_) : nullptr;
    const auto callee = global ? program_->GetFunction(global->name_) : nullptr;
    if (!callee || callee->func_type_ == FunctionType::Opaque) return nullptr;
    auto [entry, first] = returns_.try_emplace(callee.get());
    if (first) {
      entry->second = QualifiedReturnParams(callee);
    }
    if (index >= entry->second.size() || !entry->second[index]) return nullptr;
    return LiveVar(transform_utils::CallerSuppliedArg(call, callee, *entry->second[index]));
  }

  StorageSlot SourceOf(const ExprPtr& expression, std::vector<size_t> path = {}) {
    if (const auto call = transform_utils::AsCallOrSubmitView(expression)) {
      // The allocation proof uses only storage identity from a host view,
      // never its projected box. Keep the existing managed-workspace proof's
      // stricter original-argument scope for the separate FIFO route.
      const bool host_slice = allow_slice_origins_ && IsOp(call, "tensor.slice");
      if (path.empty() && (IsOp(call, "tensor.reshape") || IsOp(call, "tensor.assemble") || host_slice) &&
          !call->args_.empty()) {
        return {LiveVar(call->args_.front()), {}};
      }
      return path.size() <= 1 ? StorageSlot{ReturnOrigin(call, path.empty() ? 0 : path.front()), {}}
                              : StorageSlot{};
    }
    if (const auto project = As<TupleGetItemExpr>(expression)) {
      path.insert(path.begin(), static_cast<size_t>(project->index_));
      return SourceOf(project->tuple_, std::move(path));
    }
    if (const auto values = As<MakeTuple>(expression)) {
      if (path.empty() || path.front() >= values->elements_.size()) {
        return {};
      }
      const auto& item = values->elements_[path.front()];
      path.erase(path.begin());
      return SourceOf(item, std::move(path));
    }
    return {LiveVar(expression), std::move(path)};
  }

  void VisitDirect(const ExprPtr& expression) {
    direct_ = expression.get();
    VisitExpr(expression);
    direct_ = nullptr;
  }

  bool DependsOn(const Site& consumer, const Site& producer) const {
    const auto assign = As<AssignStmt>(producer.statement);
    if (!assign || !As<Submit>(assign->value_) || definitions_.at(assign->var_.get()) != 1) return false;
    return std::any_of(consumer.direct_dependencies.begin(), consumer.direct_dependencies.end(),
                       [&](const auto& dep) {
                         return dep.second == assign->var_.get() && definitions_.at(dep.first) == 1;
                       });
  }

  const Var* DirectTaskProducer(const Var* task_id) const {
    const auto type = task_id ? As<ScalarType>(task_id->GetType()) : nullptr;
    if (!type || type->dtype_ != DataType::TASK_ID) return nullptr;
    const auto definition = assignments_.find(task_id);
    if (definition == assignments_.end()) return nullptr;
    const auto project = As<TupleGetItemExpr>(definition->second->value_);
    const auto tuple = project ? AsVarLike(project->tuple_) : nullptr;
    const auto result = tuple ? As<TupleType>(tuple->GetType()) : nullptr;
    if (!result || result->types_.empty() ||
        static_cast<size_t>(project->index_) != result->types_.size() - 1) {
      return nullptr;
    }
    // Both definitions must be in the consumer's statement list. The
    // lexical walk has already seen them, so this also establishes order.
    const auto projection = linear_definitions_.find(task_id);
    const auto producer = linear_definitions_.find(tuple.get());
    if (projection == linear_definitions_.end() || producer == linear_definitions_.end() ||
        projection->second.first != sequence_ || producer->second.first != sequence_ ||
        producer->second.second >= projection->second.second) {
      return nullptr;
    }
    return tuple.get();
  }

  void Record(const Expr* original, const CallPtr& call, const SubmitPtr& submit = nullptr) {
    const auto global = As<GlobalVar>(call->op_);
    if (!global || !dispatches_.count(global->name_)) {
      has_opaque_manual_effect_ |= manual_scope_ && (global || HasOpaqueTensorEffect(call));
      return;
    }
    const auto callee = program_->GetFunction(global->name_);
    Site site{original->span_, qualified_ && original == direct_, statement_, sequence_, {}, {},
              manual_scope_, inside_loop_, false, nullptr, nullptr};
    if (site.qualified) {
      if (submit && !inside_loop_) {
        for (const auto& dep : submit->deps_) {
          const auto* task_id = LiveVar(dep);
          if (const auto* producer = DirectTaskProducer(task_id)) {
            site.direct_dependencies.emplace_back(task_id, producer);
          }
        }
      }
      const auto directions = call->GetArgDirections();
      const auto overrides = call->GetAttr<std::vector<int32_t>>(kAttrArgDirectionOverrides);
      const std::set<int32_t> opt_out(overrides.begin(), overrides.end());
      for (size_t i = 0; i < callee->params_.size(); ++i) {
        const auto actual = transform_utils::CallerSuppliedArg(call, callee, i);
        const auto* value = LiveVar(actual);
        AssignStmtPtr managed_create;
        // The injected allocator searches only later statements in this same
        // sequence. Retain the matching create for every operand independently.
        if (const auto create = active_creates_.find(value);
            create != active_creates_.end() && create->second.first == sequence_) {
          managed_create = create->second.second;
        }
        const bool tensor = AsTensorTypeLike(callee->params_[i]->GetType()) != nullptr;
        auto direction = actual && i < directions.size() ? directions[i] : AbiDirection(callee, i);
        if (actual && i <= static_cast<size_t>(std::numeric_limits<int32_t>::max()) &&
            opt_out.count(static_cast<int32_t>(i))) {
          direction = ArgDirection::NoDep;
        }
        site.arguments.push_back({value, std::move(managed_create), SourceOf(actual), tensor, direction});
      }
      auto count = IsOrchestrationLike(callee->func_type_) ? nullptr
                                                         : alloc_batching::EffectiveCoreNum(call, callee);
      site.effective_count = count;
      if (auto variable = LiveVar(count)) {
        const auto definition = assignments_.find(variable);
        if (definition != assignments_.end()) {
          count = definition->second->value_;
          site.cluster_count_binding = variable;
        }
      }
      const auto query = As<Call>(count);
      site.runtime_cluster_count = IsOp(query, "system.available_cluster_count") && query->args_.empty();
    }
    calls_[global->name_].push_back(std::move(site));
  }

  static ArgDirection AbiDirection(const FunctionPtr& callee, size_t formal) {
    switch (callee->param_directions_[formal]) {
      case ParamDirection::In:
        return ArgDirection::Input;
      case ParamDirection::InOut:
        return ArgDirection::InOut;
      case ParamDirection::Out:
        return ArgDirection::OutputExisting;
    }
    return ArgDirection::NoDep;
  }

  static bool HasOpaqueTensorEffect(const CallPtr& call) {
    if (IsOp(call, "tensor.reshape") || IsOp(call, "tensor.slice") || IsOp(call, "tensor.dim")) {
      return false;
    }
    return std::any_of(call->args_.begin(), call->args_.end(),
                       [](const auto& arg) { return AsTensorTypeLike(arg->GetType()) != nullptr; });
  }

  int64_t MaxLaunchCount(const FunctionPtr& launch, const ExprPtr& count, const Site& site,
                         const SyncInvocationEvidence& invocation) const {
    if (const auto constant = transform_utils::EvalConstInt(count)) return *constant;
    const auto bound = invocation.block_counts.find(launch->name_);
    if (bound == invocation.block_counts.end() || bound->second.first <= 0) return 0;
    auto maximum = bound->second.second;
    if (site.runtime_cluster_count &&
        (!site.cluster_count_binding || definitions_.at(site.cluster_count_binding) == 1)) {
      maximum = std::min(maximum, max_clusters_);
    }
    return maximum;
  }

  void CheckArguments(const Site& site, const std::set<size_t>& ordinary_formals,
                      size_t workspace_formal) const {
    for (const auto formal : ordinary_formals) {
      const auto actual = StorageOf(site.arguments[formal].value);
      CHECK_SPAN(actual.Known(), site.span)
          << "Peer Group GM tensor must forward an original root formal or fresh allocation";
      CHECK_SPAN(actual.root != site.arguments[workspace_formal].value, site.span)
          << "Peer Group managed workspace aliases an ordinary root tensor";
    }
  }

  void CheckSite(const FunctionPtr& launch, const Site& site, size_t workspace_formal, int64_t elements,
                 const SyncInvocationEvidence& invocation, bool sharded) const {
    const auto& workspace_arg = site.arguments[workspace_formal];
    const auto* workspace = workspace_arg.value;
    const auto uses = uses_.find(workspace);
    const auto definitions = definitions_.find(workspace);
    CHECK_SPAN(workspace_arg.managed_create && uses != uses_.end() && uses->second == 1 &&
                   definitions != definitions_.end() && definitions->second == 1,
               site.span)
        << "Peer Group managed workspace requires a unique injected root tensor.create";
    // Direct siblings with one workspace use have the same sizing consumer
    // when irrelevant siblings are omitted.
    const auto use = alloc_batching::ResolveGMPipeCreateUse({workspace_arg.managed_create, site.statement}, 0,
                                                            workspace_arg.managed_create->var_, program_, {});
    CHECK_SPAN(use && use->callee == launch, site.span)
        << "Peer Group is not the workspace allocation's concrete sizing consumer";
    const auto blocks = use->core_num ? MaxLaunchCount(launch, use->core_num, site, invocation) : 1;
    CHECK_SPAN(blocks > 0 && (blocks == 1 || sharded) && elements > 0 &&
                   elements <= std::numeric_limits<int32_t>::max() / blocks,
               site.span)
        << "Peer Group workspace launch has no bounded, nonoverlapping native partition";
  }
};

// Each tensor must reach the same formal position at the inner call. A mixed
// launch also requires the explicit return recognized by its code generator.
bool DirectForwarding(const FunctionPtr& wrapper, const FunctionPtr& callee_fn) {
  const auto body = transform_utils::FlattenToStmts(wrapper->body_);
  if (body.empty()) return false;
  const bool has_return = As<ReturnStmt>(body.back()) != nullptr;
  const bool ordinary = callee_fn->func_type_ != FunctionType::Group;
  if (!has_return && (!ordinary || body.size() != 1 || !As<EvalStmt>(body.front()))) return false;
  if (ordinary && has_return) {
    // A nested second call in a return expression is not positional forwarding.
    for (const auto& value : As<ReturnStmt>(body.back())->value_)
      if (!AsVarLike(value)) return false;
  }
  ExprPtr expression;
  VarPtr result;
  if (const auto assignment = As<AssignStmt>(body.front())) {
    expression = assignment->value_;
    result = assignment->var_;
  } else if (const auto evaluation = As<EvalStmt>(body.front())) {
    expression = evaluation->expr_;
  }
  const auto call = As<Call>(expression);
  const auto callee = call ? As<GlobalVar>(call->op_) : nullptr;
  if (!callee || callee->name_ != callee_fn->name_ || call->HasAttr(kAttrCoreNum) ||
      call->HasAttr(kAttrPredicate) || call->HasAttr(kAttrSyncStart) ||
      wrapper->params_.size() != callee_fn->params_.size() ||
      call->args_.size() != callee_fn->params_.size()) {
    return false;
  }
  // Outlined multi-result wrappers can retain pure output projections, even
  // when returning the existing output formals instead of these locals.
  const auto tuple = result ? As<TupleType>(result->GetType()) : nullptr;
  for (size_t i = 1; i + 1 < body.size(); ++i) {
    const auto assignment = As<AssignStmt>(body[i]);
    const auto item = assignment ? As<TupleGetItemExpr>(assignment->value_) : nullptr;
    if (!item || !tuple || item->tuple_ != result || item->index_ < 0 ||
        static_cast<size_t>(item->index_) >= tuple->types_.size()) {
      return false;
    }
  }
  for (size_t i = 0; i < call->args_.size(); ++i) {
    if (call->args_[i] != wrapper->params_[i]) return false;
    if (const auto scalar = As<ScalarType>(wrapper->params_[i]->GetType());
        scalar && (!As<ScalarType>(callee_fn->params_[i]->GetType()) ||
                   scalar->dtype_ != GetScalarDtype(callee_fn->params_[i]))) {
      return false;
    }
  }
  return true;
}

bool HasNativeSharding(const FunctionPtr& group, const ProgramPtr& program) {
  class BlockUse final : public IRVisitor {
   public:
    bool found = false;

   protected:
    void VisitExpr_(const CallPtr& call) override {
      // Match _SPMD_BLOCK_OPS in the mixed kernel wrapper generator.
      found |= IsOp(call, "tile.get_block_idx") || IsOp(call, "tile.get_block_num") ||
               IsOp(call, "buffer.get_block_idx") || IsOp(call, "buffer.get_block_num");
      if (!found) IRVisitor::VisitExpr_(call);
    }
  };
  for (const auto& child : CollectInnerCalls(group, program)) {
    BlockUse visitor;
    visitor.VisitStmt(child.inner_callee->body_);
    if (visitor.found) return true;
  }
  return false;
}

}  // namespace

ExprPtr GmAliasPartition::Representative(size_t formal) const {
  const auto found = representatives_.find(formal);
  return found == representatives_.end() ? nullptr : found->second;
}

GmAliasPartition GmAliasPartition::FromEvidence(const FunctionPtr& function,
                                                const std::set<size_t>& participating,
                                                std::set<size_t> isolated) {
  GmAliasPartition partition;
  if (isolated.empty()) {
    return partition;
  }
  partition.isolated_ = std::move(isolated);
  // Only an isolated formal gets a class of its own. Other participating
  // formals can alias each other at a launch and share one representative.
  ExprPtr remainder;
  for (const auto formal : participating) {
    const auto& parameter = function->params_.at(formal);
    const bool is_isolated = partition.isolated_.count(formal) != 0;
    if (!is_isolated && !remainder) {
      remainder = parameter;
    }
    partition.representatives_.emplace(formal, is_isolated ? ExprPtr(parameter) : remainder);
  }
  return partition;
}

GmAliasPartition GmAliasPartition::ProjectToLocalFormals(
    const FunctionPtr& local, const std::map<size_t, size_t>& local_to_group) const {
  std::map<size_t, size_t> group_arity;
  std::unordered_map<const Expr*, size_t> placed_arity;
  for (const auto& [formal, actual] : local_to_group) {
    ++group_arity[actual];
    ++placed_arity[KnownAliasIdentity({local->params_.at(formal).get(), OriginKind::Formal})];
  }
  std::set<size_t> participating, isolated;
  for (const auto& [formal, actual] : local_to_group) {
    participating.insert(formal);
    const auto* placed = KnownAliasIdentity({local->params_.at(formal).get(), OriginKind::Formal});
    if (isolated_.count(actual) && group_arity.at(actual) == 1 && placed_arity.at(placed) == 1) {
      isolated.insert(formal);
    }
  }
  return FromEvidence(local, participating, std::move(isolated));
}

struct InvocationGmEvidence::State {
  ProgramPtr program;
  const backend::Backend* selected_target;
  const int64_t max_clusters;
  std::optional<scalar_offset_facts::ScalarOffsetFactStore> offset_facts;
  std::map<std::pair<ExprPtr, int64_t>, DmaOffsetProof> offset_alignments;
  const SyncInvocationEvidence& invocation;
  std::optional<codegen::gm_pipe::LayoutEvidence> layout;
  std::set<std::string> dispatches;
  std::map<std::string, std::set<std::string>> callers;
  // Both inventory modes analyze the same original callees; share the
  // structural return proof across callers and policies.
  ReturnParamCache returns;
  std::map<std::string, std::unique_ptr<RootInventory>> roots;
  std::map<std::string, std::unique_ptr<RootInventory>> view_roots;
  std::map<std::string, bool> qualified_forwarders;
  std::map<std::string, std::optional<std::set<size_t>>> native_writes;

  bool QualifiesForwarder(const FunctionPtr& function, size_t depth = 0);
  bool IsHostRoot(const FunctionPtr& function);
  RootInventory& Inventory(const FunctionPtr& function, bool allow_views);
  const std::optional<std::set<size_t>>& NativeDispatchWrites(const std::string& callee, size_t depth = 0);
  class CallerProof;
  std::map<std::string, std::vector<std::pair<RootInventory*, FunctionPtr>>> qualified;
  std::map<std::string, bool> sharding;
  std::map<std::string, std::optional<SyncDispatchCoordinates>> coordinates;

  State(const ProgramPtr& owner, const SyncInvocationEvidence& proof, const backend::Backend* target)
      : program(owner),
        selected_target(target),
        // The runtime has one AIC per schedulable block, with associated
        // AIVs. SoC clusters also model standalone AIVs on A2/A3.
        max_clusters(target ? target->GetCoreCount(CoreType::CUBE) : 0),
        invocation(proof) {
    for (const auto& [global, function] : program->functions_) {
      if (function->func_type_ == FunctionType::Group || function->func_type_ == FunctionType::Spmd ||
          function->func_type_ == FunctionType::AIC || function->func_type_ == FunctionType::AIV ||
          function->func_type_ == FunctionType::Graph || IsChipOrchestrator(function)) {
        dispatches.insert(global->name_);
      }
    }
    for (const auto& [caller, children] : invocation.callees) {
      for (const auto& callee : children) {
        callers[callee].insert(caller);
      }
    }
  }
};

namespace {
constexpr size_t kMaxGmCallerDepth = 64;
constexpr size_t kMaxGmCallerProofWork = 65536;
}  // namespace

bool InvocationGmEvidence::State::QualifiesForwarder(const FunctionPtr& function, size_t depth) {
  if (depth == kMaxGmCallerDepth) return false;
  const auto [entry, first] = qualified_forwarders.try_emplace(function->name_, false);
  if (!first) return entry->second;  // An unfinished entry also refuses recursive Graphs.
  if (!function->body_ || function->requires_runtime_binding_ || function->HasAttr(kAttrExternalSource) ||
      function->HasAttr(kAttrBuiltinTemplateDir)) {
    return false;
  }
  // A communication window or runtime-managed tensor has no allocation
  // origin in this proof. The cross-level forwarding path covers plain
  // CHIP arguments supplied by the public HOST invocation.
  if (!std::all_of(function->params_.begin(), function->params_.end(), [](const auto& param) {
        return As<TensorType>(param->GetType()) || As<ScalarType>(param->GetType());
      })) {
    return false;
  }
  GmForwardingBody body(program, IsHostOrchestrator(function));
  body.VisitFunction(function);
  entry->second =
      body.valid && std::all_of(body.forwarders.begin(), body.forwarders.end(), [&](const auto& name) {
        return QualifiesForwarder(program->GetFunction(name), depth + 1);
      });
  return entry->second;
}

bool InvocationGmEvidence::State::IsHostRoot(const FunctionPtr& function) {
  if (!function || !function->body_ || function->requires_runtime_binding_ ||
      function->HasAttr(kAttrExternalSource) || function->HasAttr(kAttrBuiltinTemplateDir) ||
      callers.count(function->name_)) {
    return false;
  }
  return function->func_type_ == FunctionType::Orchestration ||
         ((function->func_type_ == FunctionType::Graph || IsHostOrchestrator(function)) &&
          QualifiesForwarder(function));
}

RootInventory& InvocationGmEvidence::State::Inventory(const FunctionPtr& function, bool allow_views) {
  auto& inventories = allow_views ? view_roots : roots;
  auto& inventory = inventories[function->name_];
  if (!inventory) {
    inventory =
        std::make_unique<RootInventory>(function, dispatches, program, returns, max_clusters, allow_views);
  }
  return *inventory;
}

// Evaluate each obligation independently at every caller site. A local fresh
// allocation settles a distinctness comparison there. Only unresolved formal
// positions propagate outward, so the meet never mixes actuals from two calls.
class InvocationGmEvidence::State::CallerProof {
 public:
  CallerProof(State& state, bool disjoint_root_formals)
      : state_(state), disjoint_root_formals_(disjoint_root_formals) {}

  bool HasLaunch(const FunctionPtr& function) {
    return state_.callers.count(function->name_) &&
           Prove(function, {Requirement::Dispatch}) == Result::Proved;
  }

  void RetainIsolated(const FunctionPtr& function, const std::set<size_t>& formals,
                      std::set<size_t>& isolated, bool allow_alternatives, bool root_contract) {
    for (auto it = isolated.begin(); it != isolated.end();) {
      const auto formal = *it;
      const bool fresh = root_contract || Prove(function, {Requirement::Fresh, formal, 0,
                                                           allow_alternatives}) == Result::Proved;
      const bool separate =
          fresh && std::all_of(formals.begin(), formals.end(), [&](size_t other) {
            return formal == other || Separate(function, formal, other, allow_alternatives, root_contract);
          });
      if (separate) {
        ++it;
      } else {
        it = isolated.erase(it);
      }
    }
  }

  bool Known(const FunctionPtr& function, size_t formal, bool allow_alternatives = false) {
    return Prove(function, {Requirement::Known, formal, 0, allow_alternatives}) == Result::Proved;
  }

  bool HasStableRead(const FunctionPtr& function, size_t formal, bool allow_alternatives = false) {
    stability_refusal_.clear();
    return Prove(function, {Requirement::StableRead, formal, 0, allow_alternatives, disjoint_root_formals_}) ==
           Result::Proved;
  }

  const std::string& StabilityRefusal() const { return stability_refusal_; }

  const char* CachedReadRefusal(const FunctionPtr& function, const InvocationGmEffects& effects,
                                bool allow_alternatives = false) {
    for (const auto read : effects.scalar_reads) {
      if (!Known(function, read, allow_alternatives)) return "Cached scalar GM read has an unknown actual";
      for (const auto write : effects.writes) {
        const auto outcome =
            Prove(function, {Requirement::Separate, read, write, allow_alternatives, disjoint_root_formals_});
        if (outcome == Result::Alias) return "Cached scalar GM read aliases a GM write in the dispatch";
        if (outcome == Result::Unknown) return "Cached scalar GM read may alias a GM write in the dispatch";
      }
      if (!HasStableRead(function, read, allow_alternatives)) {
        return "Cached scalar GM read has no stability proof across sibling dispatches";
      }
    }
    return nullptr;
  }

  bool Separate(const FunctionPtr& function, size_t first, size_t second, bool allow_alternatives,
                bool root_contract) {
    return Prove(function, {Requirement::Separate, first, second, allow_alternatives, root_contract}) ==
           Result::Proved;
  }

 private:
  enum class Requirement { Dispatch, Known, Fresh, Separate, StableRead };
  enum class Result { Unknown, Proved, Alias };
  struct Query {
    Requirement requirement;
    size_t first = 0;
    size_t second = 0;
    bool allow_alternatives = false;
    bool root_contract = false;
  };
  using Key = std::tuple<std::string, Requirement, size_t, size_t, bool, bool>;

  State& state_;
  bool disjoint_root_formals_;
  size_t remaining_ = kMaxGmCallerProofWork;
  std::map<Key, Result> results_;
  std::string stability_refusal_;

  bool Spend() {
    if (!remaining_) return false;
    --remaining_;
    return true;
  }

  Result Prove(const FunctionPtr& function, Query query, size_t depth = 0) {
    if (depth == kMaxGmCallerDepth || !Spend()) return Result::Unknown;
    if (query.requirement == Requirement::Separate) {
      if (query.first > query.second) std::swap(query.first, query.second);
      const auto& left = function->params_.at(query.first);
      const auto& right = function->params_.at(query.second);
      if (!As<TensorType>(left->GetType()) || !As<TensorType>(right->GetType())) return Result::Unknown;
      const Origin lhs{left.get(), OriginKind::Formal};
      const Origin rhs{right.get(), OriginKind::Formal};
      if (KnownAliasIdentity(lhs) == KnownAliasIdentity(rhs)) return Result::Alias;
    }
    const auto [entry, fresh] =
        results_.try_emplace({function->name_, query.requirement, query.first, query.second,
                              query.allow_alternatives, query.root_contract},
                             Result::Unknown);
    if (fresh) entry->second = CheckCallers(function, query, depth);
    return entry->second;
  }

  Result CheckCallers(const FunctionPtr& function, const Query& query, size_t depth) {
    const auto callers = state_.callers.find(function->name_);
    if (callers == state_.callers.end()) {
      const bool valid =
          state_.IsHostRoot(function) &&
          (query.requirement == Requirement::Dispatch || query.requirement == Requirement::Known ||
           query.requirement == Requirement::StableRead ||
           (query.requirement == Requirement::Separate && query.root_contract));
      return valid ? Result::Proved : Result::Unknown;
    }
    for (const auto& name : callers->second) {
      const auto caller = state_.program->GetFunction(name);
      if (caller->func_type_ == FunctionType::Spmd) {
        if (caller->requires_runtime_binding_ || caller->HasAttr(kAttrExternalSource) ||
            caller->HasAttr(kAttrBuiltinTemplateDir) || state_.invocation.callees.at(name).size() != 1 ||
            !DirectForwarding(caller, function)) {
          return Result::Unknown;
        }
        const auto forwarded = Prove(caller, query, depth + 1);
        if (forwarded != Result::Proved) return forwarded;
        continue;
      }
      if (IsChipOrchestrator(function)) {
        if (!IsHostOrchestrator(caller) || !state_.IsHostRoot(caller)) return Result::Unknown;
      } else if (caller->func_type_ == FunctionType::Graph ||
                 (IsChipOrchestrator(caller) && state_.callers.count(name))) {
        if (!state_.QualifiesForwarder(caller)) return Result::Unknown;
      } else if (!state_.IsHostRoot(caller)) {
        return Result::Unknown;
      }
      const auto& inventory = state_.Inventory(caller, true);
      const auto* sites = inventory.Sites(function->name_);
      if (!sites || sites->empty()) return Result::Unknown;
      for (const auto& site : *sites) {
        if (!Spend() || !site.qualified) return Result::Unknown;
        const auto actuals = CheckSite(caller, inventory, site, query, depth + 1);
        if (actuals != Result::Proved) return actuals;
      }
    }
    return Result::Proved;
  }

  Result CheckSite(const FunctionPtr& caller, const RootInventory& inventory, const Site& site, Query query,
                   size_t depth) {
    if (query.requirement == Requirement::Dispatch) return Prove(caller, query, depth);
    const auto& lhs = inventory.ActualOrigins(site, query.first);
    if (query.requirement != Requirement::Separate) {
      if (!ValidOrigins(lhs, query)) return Result::Unknown;
      if (query.requirement == Requirement::StableRead &&
          !StableAcrossDispatches(caller, inventory, site, query, depth)) {
        return Result::Unknown;
      }
      for (const auto& origin : lhs.roots) {
        if (origin.kind == OriginKind::Fresh) continue;
        query.first = inventory.FormalPosition(origin);
        const auto forwarded = Prove(caller, query, depth);
        if (forwarded != Result::Proved) return forwarded;
      }
      return Result::Proved;
    }
    const auto& rhs = inventory.ActualOrigins(site, query.second);
    if (!ValidOrigins(lhs, query) || !ValidOrigins(rhs, query)) {
      const bool separate =
          (ValidOrigins(lhs, query) && inventory.FreshAfterOpaqueActual(site, query.first, query.second)) ||
          (ValidOrigins(rhs, query) && inventory.FreshAfterOpaqueActual(site, query.second, query.first));
      return separate ? Result::Proved : Result::Unknown;
    }
    return SeparateOrigins(caller, inventory, lhs, rhs, query, depth);
  }

  static bool ValidOrigins(const OriginAlternatives& origins, const Query& query) {
    return !origins.unknown && !origins.roots.empty() &&
           (query.allow_alternatives || origins.roots.size() == 1);
  }

  bool StableAcrossDispatches(const FunctionPtr& caller, const RootInventory& inventory,
                              const Site& site, Query query, size_t depth) {
    if (inventory.HasOpaqueManualEffect()) return RefuseStability("unknown effect in a manual scope");
    const auto& read = inventory.ActualOrigins(site, query.first);
    const auto direction = site.arguments.at(query.first).direction;
    const bool tracked_read = !inventory.OptsOutOfTaskTracking(site, query.first) &&
                              (direction == ArgDirection::Input || direction == ArgDirection::InOut);
    query.requirement = Requirement::Separate;
    // A successor cannot write during this invocation. A predecessor's
    // outputs are visible under the A2/A3 task-input contract: explicit
    // and inferred edges feed the same gate and input invalidation follows it.
    for (const auto& [callee, peers] : inventory.AllSites()) {
      for (const auto& peer : peers) {
        if (!Spend()) return RefuseStability("caller proof work limit");
        if (&peer == &site && !site.repeated) continue;
        if (!peer.qualified) return RefuseStability("unqualified sibling site " + callee);
        if (inventory.ExplicitlyOrdered(site, peer)) continue;
        const auto& writes = state_.NativeDispatchWrites(callee);
        if (!writes && (!tracked_read || peer.manual)) {
          return RefuseStability("unknown native writes from " + callee);
        }
        for (size_t i = 0; i < peer.arguments.size(); ++i) {
          if (!peer.arguments[i].tensor || (writes && !writes->count(i))) continue;
          const auto arg_direction = peer.arguments[i].direction;
          const bool opts_out = inventory.OptsOutOfTaskTracking(peer, i);
          const bool tracked_write = !opts_out && (arg_direction == ArgDirection::OutputExisting ||
                                                   arg_direction == ArgDirection::InOut ||
                                                   arg_direction == ArgDirection::Output);
          // Without a direct native summary, the automatic runtime uses
          // the wrapper's ABI contract. Direct Buffer writes must agree
          // with the tracking direction or prove separation independently.
          if (tracked_read && (tracked_write || (!writes && !opts_out))) continue;
          const auto& write = inventory.ActualOrigins(peer, i);
          if (!ValidOrigins(write, query) ||
              SeparateOrigins(caller, inventory, read, write, query, depth) != Result::Proved) {
            return RefuseStability("potential unordered write from " + callee + " formal " + std::to_string(i));
          }
        }
      }
    }
    return true;
  }

  bool RefuseStability(std::string reason) {
    stability_refusal_ = std::move(reason);
    return false;
  }

  Result SeparateOrigins(const FunctionPtr& caller, const RootInventory& inventory,
                         const OriginAlternatives& lhs, const OriginAlternatives& rhs, Query query,
                         size_t depth) {
    for (const auto& a : lhs.roots) {
      for (const auto& b : rhs.roots) {
        if (!Spend()) return Result::Unknown;
        if (KnownAliasIdentity(a) == KnownAliasIdentity(b)) return Result::Alias;
        if (a.kind == OriginKind::Formal && b.kind == OriginKind::Formal) {
          query.first = inventory.FormalPosition(a);
          query.second = inventory.FormalPosition(b);
          const auto forwarded = Prove(caller, query, depth);
          if (forwarded != Result::Proved) return forwarded;
        }
      }
    }
    return Result::Proved;
  }
};

const DmaOffsetProof& InvocationGmEvidence::ProveDmaOffsetAlignment(const ExprPtr& offset, int64_t divisor) {
  auto [it, fresh] = state_->offset_alignments.try_emplace({offset, divisor});
  if (fresh) {
    if (!state_->offset_facts) state_->offset_facts.emplace(state_->program);
    int budget = scalar_offset_facts::kScalarOffsetProofStepBudget;
    auto facts = state_->offset_facts->Facts();
    auto& proof = it->second;
    facts.on_parameter_multiple = [&](const VarPtr& param, int64_t multiple) {
      auto& required = proof.caller_multiples[param];
      required = std::max(required, multiple);
    };
    proof.aligned = scalar_offset_facts::IsProvableMultipleOf(offset, divisor, facts, &budget);
    if (!proof.aligned) proof.caller_multiples.clear();
  }
  return it->second;
}

InvocationGmEvidence::InvocationGmEvidence(const ProgramPtr& program,
                                           const SyncInvocationEvidence& invocation,
                                           const backend::Backend* selected_target)
    : state_(std::make_unique<State>(program, invocation, selected_target)) {}

InvocationGmEvidence::~InvocationGmEvidence() = default;

const backend::Backend* InvocationGmEvidence::SelectedTarget() const { return state_->selected_target; }

const std::set<std::string>& InvocationGmEvidence::CallersOf(const std::string& callee) const {
  static const std::set<std::string> empty;
  const auto found = state_->callers.find(callee);
  return found == state_->callers.end() ? empty : found->second;
}

bool GmAliasPartition::CertifiesCachedRead(const CallPtr& call) const {
  return !cached_read_roots_.empty() && IsOp(call, "buffer.gm_read") && !call->args_.empty() &&
         cached_read_roots_.count(call->args_.front());
}

namespace {
// Discover obligations from selected native operations, irrespective of the direction
// annotation on the tensor formal. Interpretation of a cached read follows proof.
class OrdinaryGmUses : public IRVisitor {
 public:
  bool has_cached_read = false;
  bool opaque = false;
  std::vector<CallPtr> calls;
  void VisitExpr(const ExprPtr& value) override {
    if (value && visited_.insert(value.get()).second) IRVisitor::VisitExpr(value);
  }
  void VisitExpr_(const CallPtr& call) override {
    if (GetLogicalSyncKind(call->op_) == LogicalSyncKind::None) {
      calls.push_back(call);
      has_cached_read |= IsOp(call, "buffer.gm_read");
    }
    IRVisitor::VisitExpr_(call);
  }
  void VisitExpr_(const SubmitPtr&) override { opaque = true; }
  void VisitStmt_(const InlineStmtPtr&) override { opaque = true; }

 private:
  std::unordered_set<const Expr*> visited_;
};

std::optional<InvocationGmEffects> NativeGmEffects(const FunctionPtr& fn, const OrdinaryGmUses& uses,
                                                  const std::string& target, bool include_reads) {
  if (uses.opaque) return std::nullopt;
  InvocationGmEffects effects;
  for (const auto& call : uses.calls) {
    if (backend::QualifyBufferSyncNonPayload(call, target)) continue;
    const auto op = backend::DescribeBufferSyncOperation(call, fn->func_type_, target);
    const auto& native = op.Implementation();
    for (const auto& implicit : native.ImplicitEffects()) {
      if (implicit.space == MemorySpace::DDR && implicit.data != BufferAccess::Read) return std::nullopt;
    }
    for (size_t arg = 0; arg < call->args_.size(); ++arg) {
      const auto tensor = As<TensorType>(call->args_[arg]->GetType());
      const auto effect = op.ArgumentEffects()[arg].data;
      if (!tensor || effect == BufferAccess::None) continue;
      const bool writes = effect == BufferAccess::Write || effect == BufferAccess::ReadWrite;
      const bool requires_read_only = include_reads && native.RequiresReadOnlyGM();
      if (!include_reads && !writes) continue;
      const auto index = std::find(fn->params_.begin(), fn->params_.end(), call->args_[arg]);
      if (index == fn->params_.end()) return std::nullopt;
      const size_t formal = index - fn->params_.begin();
      if (writes) effects.writes.insert(formal);
      if (!requires_read_only) continue;
      // For an in-bounds source coordinate, the entire native signed byte
      // offset must be representable, independent of the value read there.
      int64_t bytes = tensor->dtype_.GetByte();
      for (const auto& extent : tensor->shape_) {
        const auto n = As<ConstInt>(extent);
        if (!n || n->value_ <= 0 || n->value_ > std::numeric_limits<int64_t>::max() / bytes) {
          return std::nullopt;
        }
        bytes *= n->value_;
      }
      effects.scalar_reads.insert(formal);
    }
  }
  for (auto read : effects.scalar_reads) {
    for (auto write : effects.writes) {
      if (KnownAliasIdentity({fn->params_[read].get(), OriginKind::Formal}) ==
          KnownAliasIdentity({fn->params_[write].get(), OriginKind::Formal}))
        return std::nullopt;
    }
  }
  return effects;
}
}  // namespace

const std::optional<std::set<size_t>>& InvocationGmEvidence::State::NativeDispatchWrites(
    const std::string& callee, size_t depth) {
  const auto [entry, first] = native_writes.try_emplace(callee);
  if (!first || !selected_target || depth == kMaxGmCallerDepth) return entry->second;
  const auto function = program->GetFunction(callee);
  if (!function || !function->body_ ||
      function->requires_runtime_binding_ || function->HasAttr(kAttrExternalSource) ||
      function->HasAttr(kAttrBuiltinTemplateDir)) {
    return entry->second;
  }
  if (function->func_type_ == FunctionType::Spmd) {
    const auto inner = FindFirstInnerCall(function, program);
    if (inner.inner_callee && DirectForwarding(function, inner.inner_callee)) {
      entry->second = NativeDispatchWrites(inner.inner_callee->name_, depth + 1);
    }
    return entry->second;
  }
  if (function->ir_stage_ != FunctionIRStage::Buffer ||
      (function->func_type_ != FunctionType::AIC && function->func_type_ != FunctionType::AIV)) {
    return entry->second;
  }
  OrdinaryGmUses uses;
  uses.VisitFunction(function);
  try {
    if (auto effects = NativeGmEffects(function, uses, selected_target->GetHandler()->GetPtoTargetArch(),
                                       /*include_reads=*/false)) {
      entry->second = std::move(effects->writes);
    }
  } catch (const pypto::ValueError&) {
    // A sibling with an unknown native effect might write the cached source.
  }
  return entry->second;
}

GmAliasPartition InvocationGmEvidence::OrdinaryGmPartition(const FunctionPtr& leaf, bool disjoint_gm) {
  GmAliasPartition unresolved;
  unresolved.validated_disjoint_gm_ = false;
  std::set<size_t> tensors;
  for (size_t i = 0; i < leaf->params_.size(); ++i) {
    const auto& type = leaf->params_[i]->GetType();
    if (As<TensorType>(type))
      tensors.insert(i);
    else if (!As<ScalarType>(type))
      return unresolved;  // Unqualified ABI storage could alias a tensor.
  }
  const auto& callers = CallersOf(leaf->name_);
  auto isolated = tensors.size() > 1 && (disjoint_gm || !callers.empty()) ? tensors : std::set<size_t>{};
  std::unordered_map<const Expr*, size_t> placed;
  for (auto formal : tensors) {
    const auto* base = KnownAliasIdentity({leaf->params_[formal].get(), OriginKind::Formal});
    const auto [earlier, distinct] = placed.emplace(base, formal);
    if (!distinct) {
      isolated.erase(earlier->second);
      isolated.erase(formal);
    }
  }
  const auto finish = [&] {
    const bool contract = disjoint_gm && (tensors.size() < 2 || isolated.size() == tensors.size());
    auto proof = GmAliasPartition::FromEvidence(leaf, tensors, std::move(isolated));
    proof.validated_disjoint_gm_ = contract;
    return proof;
  };
  if (tensors.empty() || callers.empty()) return finish();
  InvocationGmEffects effects;
  OrdinaryGmUses uses;
  uses.VisitFunction(leaf);
  const auto children = state_->invocation.callees.find(leaf->name_);
  if (const auto* target = SelectedTarget();
      target && uses.has_cached_read &&
      (children == state_->invocation.callees.end() || children->second.empty())) {
    try {
      if (auto native = NativeGmEffects(leaf, uses, target->GetHandler()->GetPtoTargetArch(),
                                      /*include_reads=*/true)) {
        effects = std::move(*native);
      }
    } catch (const pypto::ValueError&) {
      // Unknown native effects leave the read uncertified.
    }
  }
  if (isolated.empty() && effects.scalar_reads.empty()) return unresolved;
  State::CallerProof proof_at_launch(*state_, disjoint_gm);
  if (!proof_at_launch.HasLaunch(leaf)) return unresolved;
  proof_at_launch.RetainIsolated(leaf, tensors, isolated, true, disjoint_gm);
  if (proof_at_launch.CachedReadRefusal(leaf, effects, true)) effects.scalar_reads.clear();
  auto proof = finish();
  for (auto formal : effects.scalar_reads) proof.cached_read_roots_.insert(leaf->params_[formal]);
  proof.cached_read_formals_ = std::move(effects.scalar_reads);
  return proof;
}

void InvocationGmEvidence::Check(const FunctionPtr& group, const std::set<size_t>& ordinary_formals,
                                 size_t workspace_formal) {
  CHECK(group && workspace_formal < group->params_.size() && IsPlainTensor(group->params_[workspace_formal]))
      << "Peer Group has no plain managed workspace formal";
  for (const auto formal : ordinary_formals) {
    CHECK(formal < group->params_.size() && formal != workspace_formal &&
          IsPlainTensor(group->params_[formal]))
        << "Peer Group has no distinct ordinary GM tensor formal";
  }
  if (const auto checked = state_->qualified.find(group->name_); checked != state_->qualified.end()) {
    for (const auto& [inventory, launch] : checked->second) {
      inventory->CheckArguments(launch, ordinary_formals, workspace_formal);
    }
    return;
  }
  const auto& callers = CallersOf(group->name_);
  CHECK(!callers.empty()) << "Peer Group has no root managed workspace allocation";
  if (!state_->layout) state_->layout.emplace(state_->program);
  const auto group_layout = state_->layout->BindRoot(group);
  std::vector<std::pair<RootInventory*, FunctionPtr>> qualified;
  std::optional<SyncDispatchCoordinates> coordinates;
  bool complete_coordinates = true;
  for (const auto& caller : callers) {
    const auto enclosing = state_->program->GetFunction(caller);
    CHECK(enclosing) << "Peer Group GM forwarding has no enclosing function";
    const bool spmd = enclosing->func_type_ == FunctionType::Spmd;
    const auto launch = spmd ? enclosing : group;
    auto launch_layout = group_layout;
    if (spmd) {
      CHECK(DirectForwarding(launch, group))
          << "Peer Group SPMD wrapper must directly forward the dispatch ABI";
      launch_layout = state_->layout->BindRoot(launch);
      CHECK(launch_layout->Layout().offsets == group_layout->Layout().offsets &&
            launch_layout->Layout().bytes == group_layout->Layout().bytes)
          << "Peer Group SPMD wrapper uses another workspace layout";
    }
    const auto roots = spmd ? CallersOf(caller) : std::set<std::string>{caller};
    CHECK(!roots.empty()) << "Peer Group SPMD launch has no root managed workspace allocation";
    bool sharded = false;
    if (spmd) {
      const auto [sharding, first] = state_->sharding.try_emplace(group->name_, false);
      if (first) sharding->second = HasNativeSharding(group, state_->program);
      sharded = sharding->second;
    }
    for (const auto& name : roots) {
      const auto root = state_->program->GetFunction(name);
      CHECK(state_->IsHostRoot(root)) << "Peer Group GM forwarding requires a qualified direct root";
      auto* inventory = &state_->Inventory(root, false);
      inventory->Check(launch, ordinary_formals, workspace_formal, launch_layout->Layout().Elements(),
                       state_->invocation, sharded);
      if (complete_coordinates) {
        if (auto evidence = inventory->LaunchCoordinates(launch, state_->invocation)) {
          JoinCoordinates(coordinates, evidence->block_count.first, evidence->block_count.second,
                          std::move(evidence->width_parameters));
        } else {
          complete_coordinates = false;
        }
      }
      qualified.emplace_back(inventory, launch);
    }
  }
  state_->qualified.emplace(group->name_, std::move(qualified));
  if (complete_coordinates) {
    state_->coordinates.emplace(group->name_, std::move(coordinates));
  }
}

std::optional<SyncDispatchCoordinates> InvocationGmEvidence::TryLaunchCoordinates(const FunctionPtr& group,
                                                                                  size_t workspace_formal) {
  const auto& callers = CallersOf(group->name_);
  if (callers.empty() || !std::all_of(callers.begin(), callers.end(), [&](const auto& caller) {
        const auto function = state_->program->GetFunction(caller);
        return function && function->func_type_ == FunctionType::Spmd;
      })) {
    return std::nullopt;
  }
  try {
    // Optional loop evidence cannot report a workspace refusal before the
    // definitive verification knows all of this endpoint's ordinary operands.
    Check(group, {}, workspace_formal);
  } catch (const ValueError&) {
    return std::nullopt;
  }
  const auto found = state_->coordinates.find(group->name_);
  return found == state_->coordinates.end() ? std::nullopt : found->second;
}

void InvocationGmEvidence::CheckHostRankOneExtent(const FunctionPtr& group, size_t formal) const {
  const auto expected = As<TensorType>(group->params_.at(formal)->GetType());
  const auto extent = expected && expected->shape_.size() == 1 ? As<Var>(expected->shape_.front()) : nullptr;
  CHECK(expected && !expected->tensor_view_ && extent && GetScalarDtype(extent) == DataType::INDEX)
      << "Peer scalar GM address requires a plain symbolic rank-one Group formal";
  for (const auto& [inventory, launch] : state_->qualified.at(group->name_)) {
    inventory->CheckHostRankOneExtent(launch, formal, *expected);
  }
}

AuthoredGmPartitions InvocationGmEvidence::CheckAuthoredGM(const FunctionPtr& group, size_t workspace_formal,
                                                       const std::vector<InvocationGmEffects>& phases,
                                                       bool disjoint_gm) {
  std::set<size_t> ordinary;
  for (const auto& phase : phases) ordinary.insert(phase.formals.begin(), phase.formals.end());
  State::CallerProof proof(*state_, disjoint_gm);
  CHECK(proof.HasLaunch(group)) << "Authored GM group requires a qualified original root launch";
  CHECK(proof.Known(group, workspace_formal)) << "Authored FFTS workspace requires a known root allocation";
  for (const auto formal : ordinary) {
    CHECK(proof.Separate(group, workspace_formal, formal, false, disjoint_gm))
        << "Authored FFTS workspace lacks separation from an ordinary GM access";
  }
  for (const auto& phase : phases) {
    if (const auto* refusal = proof.CachedReadRefusal(group, phase)) CHECK(false) << refusal;
  }
  auto isolated = ordinary;
  proof.RetainIsolated(group, ordinary, isolated, false, false);
  auto conservative = GmAliasPartition::FromEvidence(group, ordinary, isolated);
  if (disjoint_gm) {
    isolated = ordinary;
    proof.RetainIsolated(group, ordinary, isolated, false, true);
  }
  return {std::move(conservative), GmAliasPartition::FromEvidence(group, ordinary, std::move(isolated))};
}

AuthoredGroupLaunch InvocationGmEvidence::AuthoredLaunch(const FunctionPtr& group) const {
  AuthoredGroupLaunch result;
  const auto& callers = CallersOf(group->name_);
  if (callers.empty()) return result;
  bool complete_count = true;
  for (const auto& name : callers) {
    const auto caller = state_->program->GetFunction(name);
    if (!caller || caller->func_type_ != FunctionType::Spmd || caller->requires_runtime_binding_ ||
        caller->HasAttr(kAttrExternalSource) || caller->HasAttr(kAttrBuiltinTemplateDir) ||
        state_->invocation.callees.at(name).size() != 1 || !DirectForwarding(caller, group)) {
      return {};
    }
    const auto blocks = state_->invocation.block_indices.find(name);
    // The SPMD wrapper forwards logical worker indices, which can span
    // more workers than the concurrently resident hardware clusters.
    if (blocks == state_->invocation.block_indices.end()) return {};
    if (!result.blocks) {
      result.blocks = blocks->second;
    } else {
      result.blocks->first = std::min(result.blocks->first, blocks->second.first);
      result.blocks->second = std::max(result.blocks->second, blocks->second.second);
    }
    const auto count = state_->invocation.block_counts.find(name);
    if (count == state_->invocation.block_counts.end() || count->second.first != count->second.second ||
        (result.count && *result.count != count->second.first)) {
      complete_count = false;
    } else {
      result.count = count->second.first;
    }
  }
  if (!complete_count) result.count.reset();
  return result;
}

GmAliasPartition InvocationGmEvidence::FifoGmPartition(const FunctionPtr& group,
                                                       const std::set<size_t>& ordinary) const {
  auto isolated = ordinary;
  for (const auto& [inventory, launch] : state_->qualified.at(group->name_)) {
    inventory->RetainIsolated(launch, ordinary, isolated);
  }
  return GmAliasPartition::FromEvidence(group, ordinary, std::move(isolated));
}

void InvocationGmEvidence::CheckScalarReads(const FunctionPtr& group, const InvocationGmEffects& effects,
                                            bool disjoint_gm) const {
  if (effects.scalar_reads.empty()) {
    return;
  }
  for (const auto& [inventory, launch] : state_->qualified.at(group->name_)) {
    inventory->CheckScalarReads(launch, effects, disjoint_gm);
  }
  State::CallerProof proof(*state_, disjoint_gm);
  for (const auto formal : effects.scalar_reads) {
    CHECK(proof.HasStableRead(group, formal))
        << "Cached scalar GM read has no stability proof across sibling dispatches for "
        << group->params_.at(formal)->name_hint_ << ": " << proof.StabilityRefusal();
  }
}

}  // namespace pypto::ir::sync
