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
#include <any>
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

#include "pypto/backend/ascend/ascend_sync_resources.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/backend/common/buffer_view_semantics.h"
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
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/printer.h"
#include "pypto/ir/transforms/utils/alloc_batching.h"
#include "pypto/ir/transforms/utils/compact_sync_analysis.h"
#include "pypto/ir/transforms/utils/compiler_task_id_uses.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/parent_stmt_analysis.h"
#include "pypto/ir/transforms/utils/result_alias_utils.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/transforms/utils/scalar_offset_facts.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/wrapper_call_utils.h"
#include "src/ir/transforms/utils/sync_managed_table.h"
#include "src/ir/transforms/utils/sync_task_occurrence.h"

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
  bool early_resolve;
  bool manual;
  bool repeated;
  bool runtime_cluster_count;
  const Var* cluster_count_binding;
  ExprPtr effective_count;
  size_t ordinal;
};

// Device summaries use declaration-relative formal numbers. Known writes and
// possible writes retain the native source even when aliases collapse to one
// formal. Unknown reach is independent of the identified formal effects.
struct DispatchWrites {
  enum class Reach { Known, Possible, Unknown };
  using Effect = std::tuple<Reach, size_t, std::string, bool>;
  std::set<Effect> effects;
  std::set<size_t> cached_reads;
  bool cached_read_origins_complete = true;
  bool independently_completes = false;
  bool retryable = false;

  void Add(Reach reach, size_t formal, const std::string& source, bool publishes = false) {
    effects.emplace(reach, formal, source, publishes);
  }
  void Unknown(const std::string& source, bool publishes = false) {
    independently_completes = false;
    Add(Reach::Unknown, 0, source, publishes);
  }
};

using CachedReadSites = std::map<size_t, std::set<std::string>>;

struct ScopedOperation {
  StmtPtr statement;
  CallPtr call;
  std::vector<StorageSlot> arguments;
  bool manual;
  bool ffts_configured;
  bool direct;
  std::string name;
};

bool IsTensorView(const CallPtr& call) {
  const bool view = IsOp(call, "tensor.reshape") || IsOp(call, "tensor.slice") || IsOp(call, "tensor.view") ||
                    IsOp(call, "tensor.reinterpret_view") || IsOp(call, "tensor.transpose");
  return view && !call->args_.empty() && As<TensorType>(call->GetType()) &&
         As<TensorType>(call->args_.front()->GetType());
}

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

struct RootGmContract {
  std::set<std::pair<size_t, size_t>> pairs;
  std::set<size_t> formals;

  bool Separates(size_t first, size_t second) const {
    return pairs.count(std::minmax(first, second)) != 0;
  }
};

std::pair<size_t, size_t> CheckRootGmPair(const FunctionPtr& function, int32_t first, int32_t second) {
  const auto& span = function->span_;
  CHECK_SPAN(first >= 0 && second >= 0 && static_cast<size_t>(first) < function->params_.size() &&
                 static_cast<size_t>(second) < function->params_.size(),
             span)
      << kAttrGmDisjointPairs << " pair (" << first << ", " << second << ") has an out-of-range formal";
  const auto lhs = static_cast<size_t>(first);
  const auto rhs = static_cast<size_t>(second);
  CHECK_SPAN(lhs != rhs && backend::HasPackedNdGmLayout(As<TensorType>(function->params_[lhs]->GetType())) &&
                 backend::HasPackedNdGmLayout(As<TensorType>(function->params_[rhs]->GetType())),
             span)
      << kAttrGmDisjointPairs << " pair (" << first << ", " << second
      << ") requires two distinct plain GM tensor formals";
  return std::minmax(lhs, rhs);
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
            As<ForStmt>(stmt) || As<ReturnStmt>(stmt) || As<RuntimeScopeStmt>(stmt);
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
                ReturnParamCache& returns, int64_t max_clusters,
                const std::unordered_set<std::string>& compiler_task_keys, bool allow_slice_origins = false,
                bool declaration = false, const RootGmContract* contract = nullptr)
      : dispatches_(dispatches),
        program_(program),
        body_(root->body_),
        chip_(root->func_type_ == FunctionType::Orchestration),
        compiler_task_keys_(compiler_task_keys),
        returns_(returns),
        max_clusters_(max_clusters),
        allow_slice_origins_(allow_slice_origins),
        declaration_(declaration),
        contract_(contract) {
    for (size_t i = 0; i < root->params_.size(); ++i) {
      const auto& formal = root->params_[i];
      formal_names_.insert(formal->name_hint_);
      Define(formal);
      const auto tensor = As<TensorType>(formal->GetType());
      if (chip_ && !declaration_) {
        if (As<ScalarType>(formal->GetType())) entry_scalars_.insert(formal.get());
        if (tensor) {
          for (const auto& dim : tensor->shape_) {
            if (const auto var = AsVarLike(dim)) entry_scalars_.insert(var.get());
          }
        }
      }
      if (tensor && (declaration_ || backend::HasPackedNdGmLayout(tensor))) {
        formal_positions_.emplace(formal.get(), i);
        Update({formal.get(), {}}, {false, {{formal.get(), OriginKind::Formal}}});
      }
    }
    entry_sequence_ = As<SeqStmts>(transform_utils::UnwrapAutoScope(body_)).get();
    VisitStmt(root->body_);
    Propagate(0);
    const size_t settled = pending_.size();
    for (const auto& [value, flow] : flows_) {
      if (!flow.origins.unknown && flow.origins.roots.empty()) {
        Update(value, kUnknown);
      }
    }
    Propagate(settled);
    if (chip_ && !declaration_ && !non_ssa_) CollectModifierBindings();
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
      return backend::HasPackedNdGmLayout(type) && type->dtype_ == expected.dtype_ &&
             tile_view_semantics::ShapeExprListsEquivalent(type->shape_, expected.shape_);
    };
    CHECK(matches(launch->params_.at(formal).get()))
        << "Peer scalar GM address requires its original packed rank-one launch shape";
    for (const auto& site : calls_.at(launch->name_)) {
      const auto* argument = site.arguments.at(formal).value;
      const auto origin = StorageOf(argument);
      // The entry ABI supplies uint32 extents. A direct allocation also has
      // that bound if its actual size operand is the very same immutable
      // entry dimension (a type annotation alone is insufficient).
      bool bounded = origin.kind == OriginKind::Formal;
      if (!non_ssa_ && origin.kind == OriginKind::Fresh && origin.root == argument) {
        const auto def = assignments_.find(argument);
        const auto create = def == assignments_.end() ? nullptr : As<Call>(def->second->value_);
        const auto shape = IsOp(create, "tensor.create") && create->args_.size() == 1
                               ? As<MakeTuple>(create->args_.front())
                               : nullptr;
        const auto dim = shape && shape->elements_.size() == 1 ? As<Var>(shape->elements_[0]) : nullptr;
        const auto actual_type = As<TensorType>(argument->GetType());
        if (dim && entry_scalars_.count(dim.get()) && actual_type && actual_type->shape_.size() == 1 &&
            actual_type->shape_[0] == dim) {
          for (const auto& [param, pos] : formal_positions_) {
            const auto ext = As<TensorType>(param->GetType());
            if (ext && ext->shape_.size() == 1 && ext->shape_[0] == dim) {
              bounded = true;
              break;
            }
          }
        }
      }
      CHECK_SPAN(bounded && origin.root == argument && matches(argument), site.span)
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
      std::vector<size_t> formal_writes;
      for (const auto write : effects.writes) {
        const auto origin = StorageOf(site.arguments.at(write).value);
        writes.insert(KnownAliasIdentity(origin));
        if (origin.kind == OriginKind::Formal) {
          formal_writes.push_back(FormalPosition(origin));
        }
      }
      for (const auto read : effects.scalar_reads) {
        const auto read_origin = StorageOf(site.arguments.at(read).value);
        CHECK_SPAN(
            read_origin.Known() && !writes.count(nullptr) && !writes.count(KnownAliasIdentity(read_origin)),
            site.span)
            << "Cached scalar GM read aliases a GM write in the dispatch";
        const bool separate = disjoint_gm || read_origin.kind == OriginKind::Fresh ||
                              std::all_of(formal_writes.begin(), formal_writes.end(), [&](size_t write) {
                                return contract_ && contract_->Separates(FormalPosition(read_origin), write);
                              });
        CHECK_SPAN(separate, site.span)
            << "Cached scalar GM read may alias a GM write without a disjoint GM contract";
      }
    }
  }

  const std::vector<Site>* Sites(const std::string& callee) const {
    const auto found = calls_.find(callee);
    return found == calls_.end() ? nullptr : &found->second;
  }

  const auto& AllSites() const { return calls_; }
  const auto& Operations() const { return operations_; }

  const OriginAlternatives& Origins(const StorageSlot& slot) const { return StorageAlternativesOf(slot); }

  // TensorMap performs a CHIP tensor.write synchronously. A private allocation
  // cannot alias work from another invocation. When its write is in an earlier
  // outermost statement, every visit to the later submission picks up after
  // that write, even if the writer and reader are nested in different loops.
  bool InitializesBeforePickup(const StmtPtr& write, const StmtPtr& read, const OriginAlternatives& target,
                               const OriginAlternatives& source) const {
    if (non_ssa_ || target.unknown || source.unknown || target.Singleton().kind != OriginKind::Fresh ||
        !(target.Singleton() == source.Singleton()) || repeated_statements_.count(write.get()) ||
        repeated_statements_.count(read.get()))
      return false;
    const auto a = entry_cuts_.find(write.get()), b = entry_cuts_.find(read.get());
    return a != entry_cuts_.end() && b != entry_cuts_.end() && a->second < b->second;
  }

  bool OptsOutOfTaskTracking(const Site& site, size_t formal) const {
    const auto& actual = site.arguments.at(formal);
    if (site.manual || actual.direction == ArgDirection::NoDep) return true;
    const auto& origins = ActualOrigins(site, formal);
    return origins.unknown ||
           std::any_of(origins.roots.begin(), origins.roots.end(),
                       [&](const auto& origin) { return manual_tensor_roots_.count(origin.root) != 0; });
  }

  std::string OrderedOccurrences(const TaskOccurrenceQuery& query, bool independent_budget = false) const {
    if (non_ssa_) {
      return "non-SSA bindings in task occurrence proof";
    }
    const auto key = std::make_tuple(query.source, query.sink, query.renews_storage,
                                     query.runtime_wait_edges, query.needs_cache_visibility,
                                     query.publishes_to_gm, query.automatic_predecessor);
    const auto [entry, fresh] = task_proofs_.try_emplace(key);
    if (fresh && !OppositeEntryArms(query.source, query.sink)) {
      size_t per_query = kTaskOccurrenceWork;
      entry->second = ProveTaskOccurrenceOrder(body_, task_sites_, compiler_task_keys_, query,
                                               independent_budget ? per_query : task_proof_work_);
    }
    return entry->second;
  }

  const Stmt* RenewedStorage(const Site& read, size_t reader_arg, const Site& write, size_t writer_arg) const {
    const auto origin = ActualOrigins(read, reader_arg).Singleton();
    if (origin.kind != OriginKind::Fresh || !(ActualOrigins(write, writer_arg).Singleton() == origin) ||
        read.arguments[reader_arg].value != origin.root || write.arguments[writer_arg].value != origin.root) {
      return nullptr;
    }
    return assignments_.at(origin.root).get();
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

  void RetainIsolated(const FunctionPtr& launch, const std::set<size_t>& ordinary,
                      std::set<size_t>& isolated) const {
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
        const auto origin = actual.Singleton();
        if (!origin.Known()) {
          isolated.clear();
          return;
        }
        if (origin.kind != OriginKind::Fresh && !contract_) {
          isolated.erase(formal);
          continue;
        }
        const auto [prior, unique] = first_formal.emplace(KnownAliasIdentity(origin), formal);
        if (!unique) {
          isolated.erase(prior->second);
          isolated.erase(formal);
        }
      }
      if (contract_) {
        for (auto it = isolated.begin(); it != isolated.end();) {
          if (ExternalIsolationAtSite(site, ordinary, *it, *contract_)) {
            ++it;
          } else {
            it = isolated.erase(it);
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
    if (chip_ && !declaration_ && (As<AssignStmt>(statement) || As<EvalStmt>(statement))) {
      if (entry_cut_) entry_cuts_.emplace(statement.get(), *entry_cut_);
      if (auto [it, first] = statement_arms_.try_emplace(statement.get(), active_arms_); !first) {
        it->second.clear();
        repeated_statements_.insert(statement.get());
      }
    }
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

  void VisitStmt_(const InlineStmtPtr&) override {
    operations_.push_back({statement_, nullptr, {}, manual_scope_, ffts_configured_, true, "inline statement"});
  }

  void VisitStmt_(const SimtLaunchStmtPtr&) override {
    operations_.push_back({statement_, nullptr, {}, manual_scope_, ffts_configured_, true, "SIMT launch"});
  }

  void VisitStmt_(const SeqStmtsPtr& sequence) override {
    const auto* parent = sequence_;
    sequence_ = sequence.get();
    if (sequence.get() == entry_sequence_ && chip_ && !declaration_) {
      for (size_t i = 0; i < sequence->stmts_.size(); ++i) {
        entry_cut_ = i;
        VisitStmt(sequence->stmts_[i]);
      }
      entry_cut_.reset();
    } else {
      IRVisitor::VisitStmt_(sequence);
    }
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
    const bool incoming_ffts = ffts_configured_;
    const bool entry_guard = chip_ && !declaration_ && IsEntryGuard(branch.get());
    const auto walk_arm = [&](const ControlFlowBodyPtr& body) {
      if (entry_guard) active_arms_.emplace_back(branch.get(), body == branch->then_body_);
      ffts_configured_ = incoming_ffts;
      VisitControlFlowBody(body);
      for (size_t i = 0; i < branch->return_vars_.size(); ++i) {
        Connect(branch->return_vars_[i], YieldValue(body, i));
      }
      Restore(depth);
      if (entry_guard) active_arms_.pop_back();
      return ffts_configured_;
    };
    const auto condition = As<ConstBool>(branch->condition_);
    const bool then_ready = (condition && !condition->value_) || walk_arm(branch->then_body_);
    const bool else_ready = (condition && condition->value_) || walk_arm(branch->else_body_);
    ffts_configured_ = then_ready && else_ready;
    for (const auto& result : branch->return_vars_) Define(result);
  }

  void VisitStmt_(const ForStmtPtr& loop) override {
    entry_scalars_.erase(loop->loop_var_.get());
    VisitExpr(loop->start_);
    VisitExpr(loop->stop_);
    VisitExpr(loop->step_);
    const bool can_run = TaskOccurrenceTripCount(loop).value_or(1) != 0;
    VisitLoop(loop->iter_args_, can_run ? loop->body_ : nullptr, loop->return_vars_);
  }

  void VisitStmt_(const WhileStmtPtr& loop) override {
    VisitExpr(loop->condition_);
    const auto condition = As<ConstBool>(loop->condition_);
    VisitLoop(loop->iter_args_, !condition || condition->value_ ? loop->body_ : nullptr, loop->return_vars_);
  }

  void VisitExpr_(const CallPtr& call) override {
    Record(call.get(), call);
    IRVisitor::VisitExpr_(call);
  }

  void VisitExpr_(const SubmitPtr& submit) override {
    Record(submit.get(), transform_utils::AsCallOrSubmitView(submit));
    IRVisitor::VisitExpr_(submit);
  }

 private:
  // TensorMap hashes the allocation address, then intersects descriptor ranges.
  // A direct private create denotes the same nonempty interval on both sides.
  bool IsModifierDescriptor(const Site& site, size_t i) const {
    const auto* actual = site.arguments[i].value;
    const auto origin = ActualOrigins(site, i).Singleton();
    if (origin.kind != OriginKind::Fresh || actual != origin.root || OptsOutOfTaskTracking(site, i))
      return false;
    const auto tensor = As<TensorType>(actual->GetType());
    const auto create = As<Call>(assignments_.at(actual)->value_);
    const auto shape = create && create->args_.size() == 1 ? As<MakeTuple>(create->args_.front()) : nullptr;
    if (!backend::HasPackedNdGmLayout(tensor) || !shape || shape->elements_.empty() ||
        shape->elements_.size() != tensor->shape_.size())
      return false;
    // The generated runtime shapes and strides are uint32_t.
    uint64_t elements = 1;
    for (size_t d = 0; d < shape->elements_.size(); ++d) {
      const auto extent = transform_utils::EvalConstInt(shape->elements_[d]);
      if (!extent || *extent <= 0 || extent != transform_utils::EvalConstInt(tensor->shape_[d]) ||
          static_cast<uint64_t>(*extent) > std::numeric_limits<uint32_t>::max() / elements)
        return false;
      elements *= static_cast<uint64_t>(*extent);
    }
    return true;
  }

  void CollectModifierBindings() {
    for (const auto& [callee, sites] : calls_) {
      for (const auto& site : sites) {
        auto task = task_sites_.find(site.statement.get());
        if (!site.qualified || task == task_sites_.end() || repeated_statements_.count(site.statement.get()))
          continue;
        for (size_t i = 0; i < site.arguments.size(); ++i) {
          const auto& actual = site.arguments[i];
          if (!IsModifierDescriptor(site, i)) continue;
          if (actual.direction == ArgDirection::Input || actual.direction == ArgDirection::InOut)
            task->second.modifier_inputs.push_back(actual.value);
          if (actual.direction == ArgDirection::OutputExisting || actual.direction == ArgDirection::InOut)
            task->second.modifier_outputs.push_back(actual.value);
        }
      }
    }
  }

  bool ExternalIsolationAtSite(const Site& site, const std::set<size_t>& ordinary, size_t formal,
                               const RootGmContract& contract) const {
    const auto origin = ActualOrigins(site, formal).Singleton();
    if (origin.kind == OriginKind::Fresh) {
      return true;
    }
    const auto root = FormalPosition(origin);
    return contract.formals.count(root) && std::all_of(ordinary.begin(), ordinary.end(), [&](size_t other) {
             const auto actual = ActualOrigins(site, other).Singleton();
             return formal == other || actual.kind == OriginKind::Fresh ||
                    contract.Separates(root, FormalPosition(actual));
           });
  }

  struct Flow {
    OriginAlternatives origins;
    std::vector<StorageSlot> users;
  };

  // Both visits of this very IfStmt select the same arm when its operands
  // are immutable CHIP entry scalars (including dimensions of entry tensors).
  std::unordered_set<const Var*> entry_scalars_;
  using Arms = std::vector<std::pair<const IfStmt*, bool>>;
  Arms active_arms_;
  std::unordered_set<const Stmt*> repeated_statements_;
  std::map<const Stmt*, Arms> statement_arms_;

  bool IsEntryGuard(const IfStmt* branch) const {
    const auto stable = [&](const ExprPtr& e) {
      const auto v = AsVarLike(e);
      return As<ConstInt>(e) || As<ConstBool>(e) || (v && entry_scalars_.count(v.get()));
    };
    if (const auto eq = As<Eq>(branch->condition_)) return stable(eq->left_) && stable(eq->right_);
    return stable(branch->condition_);
  }
  bool OppositeEntryArms(const Stmt* a, const Stmt* b) const {
    const auto left = statement_arms_.find(a), right = statement_arms_.find(b);
    if (left == statement_arms_.end() || right == statement_arms_.end()) return false;
    // Paths have a common prefix up to their first differing branch or arm.
    const auto count = std::min(left->second.size(), right->second.size());
    for (size_t i = 0; i < count; ++i) {
      const auto& [branch, arm] = left->second[i];
      if (branch != right->second[i].first) return false;
      if (arm != right->second[i].second) return IsEntryGuard(branch);
    }
    return false;
  }

  const std::set<std::string>& dispatches_;
  ProgramPtr program_;
  StmtPtr body_;
  bool chip_;
  static constexpr size_t kTaskOccurrenceWork = 262144;
  std::map<const Stmt*, TaskOccurrenceSite> task_sites_;
  using TaskProofKey = std::tuple<const Stmt*, const Stmt*, const Stmt*, bool, bool, bool, bool>;
  mutable std::map<TaskProofKey, std::string> task_proofs_;
  mutable size_t task_proof_work_ = kTaskOccurrenceWork;
  const std::unordered_set<std::string>& compiler_task_keys_;
  ReturnParamCache& returns_;
  int64_t max_clusters_;
  bool allow_slice_origins_;
  bool qualified_ = true;
  bool manual_scope_ = false;
  bool inside_loop_ = false;
  bool declaration_;
  const RootGmContract* contract_;
  bool ffts_configured_ = false;
  bool non_ssa_ = false;
  size_t next_site_ = 0;
  const Expr* direct_ = nullptr;
  const SeqStmts* sequence_ = nullptr;
  const SeqStmts* entry_sequence_ = nullptr;
  std::optional<size_t> entry_cut_;
  std::unordered_map<const Stmt*, size_t> entry_cuts_;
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
  std::vector<ScopedOperation> operations_;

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
    entry_scalars_.erase(variable.get());
    if (live_.insert(variable.get()).second) live_order_.push_back(variable.get());
    auto [entry, first] = definitions_.try_emplace(variable.get(), 1);
    if (!first) {
      ++entry->second;
      non_ssa_ = true;
    }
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

  static ExprPtr YieldValue(const ControlFlowBodyPtr& body, size_t i) {
    return body && i < body->yield_values_.size() ? body->yield_values_[i] : nullptr;
  }

  void VisitLoop(const std::vector<IterArgPtr>& iter_args, const ControlFlowBodyPtr& body,
                 const std::vector<VarPtr>& results) {
    const auto depth = live_order_.size();
    for (const auto& arg : iter_args) {
      VisitExpr(arg->initValue_);
      Connect(arg, arg->initValue_);
    }
    for (const auto& arg : iter_args) Define(arg);
    const bool previous_loop = inside_loop_;
    const bool incoming_ffts = ffts_configured_;
    inside_loop_ = true;
    if (body) {
      VisitControlFlowBody(body);
      for (size_t i = 0; i < iter_args.size(); ++i) Connect(iter_args[i], YieldValue(body, i));
    }
    inside_loop_ = previous_loop;
    ffts_configured_ = incoming_ffts;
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
      const bool view = IsOp(call, "tensor.reshape") || (allow_slice_origins_ && IsTensorView(call));
      if (path.empty()) {
        if (view && !call->args_.empty()) return SourceOf(call->args_.front());
        if (const auto alias = ResultAliasedArgIndex(call)) return SourceOf(call->args_[*alias]);
      } else if (!As<GlobalVar>(call->op_)) {
        // The registry maps only storage-bearing results. A sibling completion
        // event cannot inherit the transfer destination's identity.
        const auto aliases = TupleResultAliasOperands(call);
        const auto field = path.front();
        if (field >= aliases.size() || !aliases[field]) return {};
        path.erase(path.begin());
        return SourceOf(aliases[field], std::move(path));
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

  static bool MayHaveOrchestrationEffects(const CallPtr& call) {
    const auto* schema = LookupOpEntry(call->op_);
    if (schema && schema->GetExecutionMemoryAccessEvidence() == ExecutionMemoryAccessEvidence::NoAccess) {
      return false;
    }
    // Unknown effects can be implicit even on scalar-returning builtins.
    // Known pure orchestration recipes are filtered when using the inventory.
    return true;
  }

  void Record(const Expr* original, const CallPtr& call) {
    const auto global = As<GlobalVar>(call->op_);
    if (!global || !dispatches_.count(global->name_)) {
      const bool dummy = IsOp(call, "system.task_dummy") && call->args_.empty() &&
                         call->GetAttr<bool>(kAttrDummyTask, false);
      if (chip_ && dummy && original == direct_ && qualified_) {
        task_sites_.try_emplace(statement_.get(), TaskOccurrenceSite{true, false});
      }
      if (declaration_ || global || MayHaveOrchestrationEffects(call)) {
        ScopedOperation operation{statement_, call, {}, manual_scope_, ffts_configured_,
                                  original == direct_ && qualified_, call->op_->name_};
        for (const auto& actual : call->args_) operation.arguments.push_back(SourceOf(actual));
        operations_.push_back(std::move(operation));
        // If the setup later fails native or origin qualification, its own
        // inventory entry remains opaque. Only a directly evaluated setup
        // can establish an FFTS binding for following native effects.
        ffts_configured_ |= declaration_ && original == direct_ && IsOp(call, "system.set_ffts");
      }
      return;
    }
    const auto callee = program_->GetFunction(global->name_);
    Site site{original->span_,
              qualified_ && original == direct_,
              statement_,
              sequence_,
              {},
              call->GetAttr<bool>("allow_early_resolve", false),
              manual_scope_,
              inside_loop_,
              false,
              nullptr,
              nullptr,
              next_site_++};
    if (site.qualified) {
      const auto type = callee->func_type_;
      if (chip_ && (type == FunctionType::Spmd || type == FunctionType::Group || IsInCoreType(type))) {
        task_sites_.try_emplace(statement_.get(), TaskOccurrenceSite{true, site.early_resolve,
                                                         call->GetAttr<bool>(kManagedTableDependency, false)});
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
        const auto formal_type = As<TensorType>(callee->params_[i]->GetType());
        const auto actual_type = actual ? As<TensorType>(actual->GetType()) : nullptr;
        // Only matching tensor ABI operands can carry a storage formal
        // through a device wrapper. Unknown and runtime-filled slots stay
        // unknown even if a nearby SSA tensor has a compatible name.
        const bool typed = formal_type && actual_type && formal_type->dtype_ == actual_type->dtype_;
        site.arguments.push_back(
            {value, std::move(managed_create), typed ? SourceOf(actual) : StorageSlot{}, tensor, direction});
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
  if (has_return) {
    // Returning already computed SSA values forwards the dispatch. Evaluating
    // a call here could execute it again, even when it names the same Group.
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
  std::map<const Function*, RootGmContract> root_contracts;
  // Both inventory modes analyze the same original callees; share the
  // structural return proof across callers and policies.
  std::unordered_set<std::string> compiler_task_keys;
  ReturnParamCache returns;
  std::map<std::string, std::unique_ptr<RootInventory>> roots;
  std::map<std::string, std::unique_ptr<RootInventory>> view_roots;
  std::map<std::string, bool> qualified_forwarders;
  std::map<std::string, DispatchWrites> native_writes;
  // Populated only for diagnostic replay. Keep native access expressions through wrapper permutations.
  std::optional<std::map<std::string, CachedReadSites>> cached_read_sites;
  std::set<std::string> active_write_summaries;
  bool task_tracking = false;

  bool QualifiesForwarder(const FunctionPtr& function, size_t depth = 0);
  bool IsHostRoot(const FunctionPtr& function);
  void CheckRootGmContracts();
  const RootGmContract* RootContract(const FunctionPtr& function) const;
  RootInventory& Inventory(const FunctionPtr& function, bool allow_views);
  DispatchWrites NativeDispatchWrites(const std::string& callee, size_t depth, size_t& work);
  const DispatchWrites& NativeDispatchWrites(const std::string& callee);
  std::map<std::string, DispatchWrites> launch_write_refusals;
  DispatchWrites CollectDispatchWrites(const std::string& callee, size_t depth, size_t& work);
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
    const auto* context = PassContext::Current();
    task_tracking = context && context->GetRuntime() == RuntimeKind::TensorMapAndRingBuffer &&
                    backend::HasA2A3LocalSyncRecipes(target);
    if (task_tracking) {
      transform_utils::CompilerTaskIdUses uses;
      uses.VisitProgram(program);
      compiler_task_keys = std::move(uses.keys);
    }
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
    CheckRootGmContracts();
  }
};

namespace {
using WriteReach = DispatchWrites::Reach;

bool WritesData(BufferAccess data) { return data == BufferAccess::Write || data == BufferAccess::ReadWrite; }

// These orchestration emitters only read data or manipulate descriptors.
// CHIP tensor.assemble binds an alias after the kernel's submitted write.
bool IsOrchestrationWithoutGmWrite(const FunctionPtr& caller, const CallPtr& call) {
  const bool chip = caller->func_type_ == FunctionType::Orchestration;
  const bool chip_assemble = chip && IsOp(call, "tensor.assemble");
  // EmitDummyTask creates just a TaskId using an empty, dependency-only
  // submission. Codegen emits the invalid form as a scalar sentinel.
  if (chip && IsOp(call, "system.task_is_valid") && call->args_.size() == 1) {
    return true;
  }
  if (chip &&
      ((IsOp(call, "system.task_dummy") && call->GetAttr<bool>(kAttrDummyTask, false)) ||
       IsOp(call, "system.task_invalid")) &&
      call->args_.empty())
    return true;
  return call &&
         (IsTensorView(call) || IsOp(call, "tensor.create") || IsOp(call, "tensor.dim") ||
          IsOp(call, "tensor.read") || chip_assemble || IsOp(call, "system.available_cluster_count") ||
          IsOp(call, "system.available_aiv_count") || IsOp(call, "array.create") ||
          IsOp(call, "array.get_element") || IsOp(call, "array.update_element"));
}

bool IsReadOnlyOpaqueForwarder(const ProgramPtr& program, const CallPtr& call) {
  const auto global = call ? As<GlobalVar>(call->op_) : nullptr;
  const auto fn = global ? program->GetFunction(global->name_) : nullptr;
  if (!fn || !fn->body_ || fn->func_type_ != FunctionType::Opaque || fn->requires_runtime_binding_ ||
      fn->HasAttr(kAttrExternalSource) || fn->HasAttr(kAttrBuiltinTemplateDir))
    return false;
  const auto statements = transform_utils::FlattenToStmts(fn->body_);
  const auto ret = statements.size() == 1 ? As<ReturnStmt>(statements.front()) : nullptr;
  return ret && std::all_of(ret->value_.begin(), ret->value_.end(),
                            [](const auto& value) { return AsVarLike(value) != nullptr; });
}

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

void InvocationGmEvidence::State::CheckRootGmContracts() {
  for (const auto& [global, function] : program->functions_) {
    if (!function->HasAttr(kAttrGmDisjointPairs)) {
      continue;
    }
    const auto& span = function->span_;
    CHECK_SPAN(global->name_ == function->name_ && !callers.count(global->name_) && function->body_ &&
                   !function->requires_runtime_binding_ && !function->HasAttr(kAttrExternalSource) &&
                   !function->HasAttr(kAttrBuiltinTemplateDir) &&
                   (function->func_type_ == FunctionType::Orchestration || IsHostOrchestrator(function)),
               span)
        << kAttrGmDisjointPairs << " requires an external orchestration entry: " << function->name_;
    for (const auto& [key, value] : function->attrs_) {
      if (key != kAttrGmDisjointPairs) {
        continue;
      }
      const auto [entry, unique] = root_contracts.try_emplace(function.get());
      CHECK_SPAN(unique, span) << kAttrGmDisjointPairs << " is duplicated on " << function->name_;
      const auto* positions = std::any_cast<std::vector<int32_t>>(&value);
      CHECK_SPAN(positions && positions->size() % 2 == 0, span)
          << kAttrGmDisjointPairs << " requires an integer list of consecutive formal pairs";
      auto& contract = entry->second;
      for (size_t i = 0; i < positions->size(); i += 2) {
        const auto pair = CheckRootGmPair(function, (*positions)[i], (*positions)[i + 1]);
        CHECK_SPAN(contract.pairs.insert(pair).second, span)
            << kAttrGmDisjointPairs << " repeats pair (" << pair.first << ", " << pair.second << ")";
        contract.formals.insert(pair.first);
        contract.formals.insert(pair.second);
      }
    }
  }
}

const RootGmContract* InvocationGmEvidence::State::RootContract(const FunctionPtr& function) const {
  const auto contract = root_contracts.find(function.get());
  return contract == root_contracts.end() || contract->second.pairs.empty() ? nullptr : &contract->second;
}

RootInventory& InvocationGmEvidence::State::Inventory(const FunctionPtr& function, bool allow_views) {
  auto& inventories = allow_views ? view_roots : roots;
  auto& inventory = inventories[function->name_];
  if (!inventory) {
    inventory =
        std::make_unique<RootInventory>(function, dispatches, program, returns, max_clusters,
                                        compiler_task_keys, allow_views, false, RootContract(function));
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
      const bool eligible =
          root_contract ||
          Prove(function, {Requirement::IsolationOrigin, formal, 0, allow_alternatives}) == Result::Proved;
      // A declared external origin is eligible for isolation only after the
      // caller proof also separates it from every participating tensor.
      const bool separate =
          eligible && std::all_of(formals.begin(), formals.end(), [&](size_t other) {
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
    const bool stable = Prove(function, {Requirement::StableRead, formal, 0, allow_alternatives,
                                         disjoint_root_formals_}) == Result::Proved;
    if (!stable && stability_refusal_.empty()) stability_refusal_ = "caller or storage origin is unqualified";
    if (!stable) stability_refusal_ = DescribeReadRefusal(function, formal, stability_refusal_);
    return stable;
  }

  const std::string& StabilityRefusal() const { return stability_refusal_; }

  std::string CachedReadRefusal(const FunctionPtr& function, const InvocationGmEffects& effects,
                                bool allow_alternatives = false) {
    for (const auto read : effects.scalar_reads) {
      if (!Known(function, read, allow_alternatives)) {
        return DescribeReadRefusal(function, read, "unknown actual");
      }
      for (const auto write : effects.writes) {
        const auto outcome =
            Prove(function, {Requirement::Separate, read, write, allow_alternatives, disjoint_root_formals_});
        if (outcome != Result::Proved) {
          const std::string relationship = outcome == Result::Alias ? "aliases" : "may alias";
          return DescribeReadRefusal(function, read, relationship + " a GM write in the dispatch through " +
                                                         DescribeFormal(function, write));
        }
      }
      if (!HasStableRead(function, read, allow_alternatives)) {
        return StabilityRefusal();
      }
    }
    return {};
  }

  bool Separate(const FunctionPtr& function, size_t first, size_t second, bool allow_alternatives,
                bool root_contract) {
    return Prove(function, {Requirement::Separate, first, second, allow_alternatives, root_contract}) ==
           Result::Proved;
  }

  using AuditRow = std::map<std::string, std::string>;
  void AuditEntry(const FunctionPtr& entry, const std::set<std::string>& readers, std::set<std::string>& found,
                  std::vector<AuditRow>& rows);

 private:
  enum class Requirement { Dispatch, Known, IsolationOrigin, Separate, StableRead };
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

  static std::string DescribeFormal(const FunctionPtr& function, size_t formal) {
    return "formal " + std::to_string(formal) + " (" + function->params_.at(formal)->name_hint_ + ")";
  }

  static std::string DescribeReadRefusal(const FunctionPtr& function, size_t formal,
                                         const std::string& reason) {
    return "Cached scalar GM read requires invocation-wide read-only alias evidence for " +
           function->params_.at(formal)->name_hint_ + " in " + function->name_ + " (formal " +
           std::to_string(formal) + "): " + reason;
  }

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
      return CheckRoot(function, query);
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

  Result CheckRoot(const FunctionPtr& function, const Query& query) {
    if (!state_.IsHostRoot(function)) {
      return Result::Unknown;
    }
    const auto* contract = state_.RootContract(function);
    if (query.requirement == Requirement::Separate) {
      return query.root_contract || (contract && contract->Separates(query.first, query.second))
                 ? Result::Proved
                 : Result::Unknown;
    }
    if (query.requirement == Requirement::IsolationOrigin) {
      return contract && contract->formals.count(query.first) ? Result::Proved : Result::Unknown;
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

  bool TaskEdgesAvailable(const FunctionPtr& caller) const {
    return state_.task_tracking && caller->func_type_ == FunctionType::Orchestration;
  }

  bool AutomaticallyTrackedPredecessor(const RootInventory& inventory, const Site& reader,
                                       size_t input, const Site& writer, size_t output) const {
    const auto& actual = reader.arguments.at(input);
    const auto& written = writer.arguments.at(output);
    const bool reads = actual.direction == ArgDirection::Input || actual.direction == ArgDirection::InOut;
    const bool writes = written.direction == ArgDirection::OutputExisting ||
                        written.direction == ArgDirection::InOut;
    // TensorMap sees the same descriptor only when these bindings denote the
    // same value on these visits. An early-resolve writer can let the reader
    // invalidate its cache before the producer finishes.
    return !writer.early_resolve && !(writer.repeated && reader.repeated) && actual.value &&
           actual.value == written.value && reads && writes && !inventory.OptsOutOfTaskTracking(reader, input) &&
           !inventory.OptsOutOfTaskTracking(writer, output);
  }

  struct DispatchOrders {
    std::optional<TaskOccurrenceQuery> before, after;
  };

  static DispatchOrders LifetimeQueries(const Site& read, const Site& write, const Stmt* renews_storage,
                                        bool edges, bool publishes, bool automatic) {
    DispatchOrders orders;
    // Repeated sites may execute in either order, including distinct visits to one statement.
    const bool repeated = read.repeated || write.repeated;
    if (repeated || write.ordinal < read.ordinal)
      orders.before = TaskOccurrenceQuery{
          write.statement.get(), read.statement.get(), renews_storage, edges, true, publishes, automatic};
    if (repeated || read.ordinal < write.ordinal)
      orders.after = TaskOccurrenceQuery{
          read.statement.get(), write.statement.get(), renews_storage, edges, false, false, false};
    return orders;
  }

  std::string DispatchLifetime(const RootInventory& inventory, const Site& read, const Site& write,
                               const Stmt* renews_storage, bool edges, bool publishes, bool automatic) const {
    const auto orders = LifetimeQueries(read, write, renews_storage, edges, publishes, automatic);
    if (orders.before) {
      const auto reason = inventory.OrderedOccurrences(*orders.before);
      if (!reason.empty())
        return "earlier writer, missing GM publication before cached reader pickup: " + reason;
    }
    if (orders.after) {
      const auto reason = inventory.OrderedOccurrences(*orders.after);
      if (!reason.empty())
        return "later writer, missing cached reader completion before overwrite: " + reason;
    }
    return {};
  }

  static std::string DescribeActual(const Site& site, size_t formal, const OriginAlternatives& origins) {
    const auto* actual = site.arguments.at(formal).value;
    std::string description = actual ? actual->name_hint_ : "<unknown binding>";
    if (origins.unknown || origins.roots.empty()) {
      return description + " (unknown storage origin)";
    }
    description += " (origins ";
    std::string separator;
    for (const auto& origin : origins.roots) {
      description += separator + (origin.kind == OriginKind::Fresh ? "allocation " : "formal ") +
                     origin.root->name_hint_;
      separator = ", ";
    }
    return description + ")";
  }

  static std::string DescribeWriteActual(const Site& site, size_t formal, const OriginAlternatives& origins,
                                         Result separation) {
    std::string description = ". Writer actual " + DescribeActual(site, formal, origins);
    description += separation == Result::Alias ? ". Potentially shared storage origin"
                                              : ". Storage separation unproved";
    if (site.early_resolve) {
      description += ". Writer allows early resolve";
    }
    return description;
  }

  bool StableAcrossDispatches(const FunctionPtr& caller, const RootInventory& inventory,
                              const Site& site, Query query, size_t depth) {
    const auto& read = inventory.ActualOrigins(site, query.first);
    const bool task_edges = TaskEdgesAvailable(caller);
    query.requirement = Requirement::Separate;
    const auto separation = [&](const OriginAlternatives& writes) {
      if (writes.unknown || writes.roots.empty()) {
        return Result::Unknown;
      }
      return SeparateOrigins(caller, inventory, read, writes, query, depth);
    };
    const auto refuse = [&](const std::string& effect) {
      return RefuseStability("enclosing call in " + caller->name_ + ": " + effect);
    };
    for (const auto& operation : inventory.Operations()) {
      if (!Spend()) {
        return refuse("caller proof work limit");
      }
      if (IsOrchestrationWithoutGmWrite(caller, operation.call) ||
          IsReadOnlyOpaqueForwarder(state_.program, operation.call)) {
        continue;
      }
      const std::string source = (operation.manual ? "manual operation " : "caller operation ") + operation.name;
      const bool scalar_write = task_edges && IsOp(operation.call, "tensor.write");
      const bool host_assemble = IsHostOrchestrator(caller) && IsOp(operation.call, "tensor.assemble");
      const bool bounded = (scalar_write || host_assemble) && operation.arguments.size() == 3;
      if (bounded && separation(inventory.Origins(operation.arguments.front())) == Result::Proved) {
        continue;
      }
      if (scalar_write && bounded && operation.direct && site.qualified &&
          inventory.InitializesBeforePickup(operation.statement, site.statement,
                                            inventory.Origins(operation.arguments.front()), read)) {
        continue;
      }
      const auto* effect = operation.statement.get();
      const auto* launch = site.statement.get();
      if (operation.direct && effect != launch &&
          inventory.OrderedOccurrences({effect, launch}).empty() &&
          inventory.OrderedOccurrences({launch, effect}).empty()) {
        continue;  // A synchronous orchestration effect in a disjoint arm.
      }
      return refuse(bounded ? source + " may write the cached storage" : "unknown write reach from " + source);
    }

    for (const auto& [callee, peers] : inventory.AllSites()) {
      for (const auto& peer : peers) {
        if (!Spend()) {
          return refuse("caller proof work limit");
        }
        if (&peer == &site && !site.repeated) {
          continue;
        }
        if (!peer.qualified || (&peer != &site && peer.statement == site.statement)) {
          return refuse("unqualified sibling site " + callee);
        }
        for (const auto& [reach, formal, source, publishes] : state_.NativeDispatchWrites(callee).effects) {
          if (!Spend()) {
            return refuse("caller proof work limit");
          }
          const bool bounded = reach != WriteReach::Unknown;
          const auto* write = bounded ? &inventory.ActualOrigins(peer, formal) : nullptr;
          const auto relationship = write ? separation(*write) : Result::Unknown;
          if (relationship == Result::Proved) {
            continue;
          }
          const auto* renews = bounded ? inventory.RenewedStorage(site, query.first, peer, formal) : nullptr;
          const bool automatic = task_edges && bounded && reach == WriteReach::Known &&
                                 AutomaticallyTrackedPredecessor(inventory, site, query.first, peer, formal);
          const auto missing = DispatchLifetime(inventory, site, peer, renews, task_edges, publishes, automatic);
          if (!missing.empty()) {
            const auto effect = bounded ? "potential unordered write from " + callee + " formal " +
                                          std::to_string(formal) : "unknown write reach from " + callee;
            auto witness = effect + " via " + source + " (" + missing + "). Reader actual " +
                           DescribeActual(site, query.first, read);
            if (write) {
              witness += DescribeWriteActual(peer, formal, *write, relationship);
            }
            if (site.repeated || peer.repeated) {
              witness += ". Repeated dispatch site";
            }
            return refuse(witness);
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

namespace {
std::string AuditContext(const ParentStmtAnalysis& parents, StmtPtr stmt) {
  std::string context;
  while (auto parent = parents.GetParent(stmt)) {
    std::string frame;
    if (const auto loop = As<ForStmt>(parent)) frame = "for " + loop->loop_var_->name_hint_;
    if (const auto loop = As<WhileStmt>(parent)) frame = "while " + PythonPrint(loop->condition_);
    if (const auto branch = As<IfStmt>(parent)) {
      frame = (stmt == branch->then_body_->stmts_ ? "then " : "else ") + PythonPrint(branch->condition_);
    }
    if (!frame.empty()) context = frame + (context.empty() ? "" : " / " + context);
    stmt = parent;
  }
  return context.empty() ? "entry" : context;
}

// Relative to the actual descriptor, independent of its address or the offset of a sliced view.
std::string AuditPackedBytes(const Var* actual) {
  const auto tensor = actual ? As<TensorType>(actual->GetType()) : nullptr;
  if (!backend::HasPackedNdGmLayout(tensor) || tensor->dtype_.GetBit() % 8 != 0) return "unknown";
  int64_t bytes = tensor->dtype_.GetByte();
  for (const auto& dim : tensor->shape_) {
    const auto extent = transform_utils::EvalConstInt(dim);
    if (!extent || *extent <= 0 || bytes > std::numeric_limits<int64_t>::max() / *extent) return "unknown";
    bytes *= *extent;
  }
  return "[0," + std::to_string(bytes) + ")";
}

const char* AuditBool(bool value) { return value ? "true" : "false"; }
}  // namespace

void InvocationGmEvidence::State::CallerProof::AuditEntry(const FunctionPtr& caller,
                                                          const std::set<std::string>& readers,
                                                          std::set<std::string>& found,
                                                          std::vector<AuditRow>& rows) {
  const auto& inventory = state_.Inventory(caller, true);
  ParentStmtAnalysis parents;
  parents.BuildMap(caller);
  const auto site_id = [&](const Site& s) { return caller->name_ + "#" + std::to_string(s.ordinal); };
  for (const auto& [name, sites] : inventory.AllSites()) {
    for (const auto& site : sites) {
      rows.push_back({{"kind", "submission"},
                      {"id", site_id(site)},
                      {"callee", name},
                      {"context", AuditContext(parents, site.statement)},
                      {"ir", PythonPrint(site.statement)},
                      {"early_resolve", AuditBool(site.early_resolve)},
                      {"qualified", AuditBool(site.qualified)}});
      for (size_t i = 0; i < site.arguments.size(); ++i) {
        const auto& arg = site.arguments[i];
        if (!arg.tensor) continue;
        std::string formals;
        const auto& origins = inventory.ActualOrigins(site, i);
        for (const auto& origin : origins.roots) {
          if (origin.kind != OriginKind::Formal) continue;
          if (!formals.empty()) formals += ", ";
          formals += DescribeFormal(caller, inventory.FormalPosition(origin));
        }
        rows.push_back({{"kind", "argument"},
                        {"entry_formals", origins.unknown ? "unknown" : formals},
                        {"site", site_id(site)},
                        {"index", std::to_string(i)},
                        {"actual", DescribeActual(site, i, inventory.ActualOrigins(site, i))},
                        {"type", arg.value ? PythonPrint(arg.value->GetType()) : "unknown"},
                        {"direction", ArgDirectionToString(arg.direction)},
                        {"descriptor_byte_enclosure", AuditPackedBytes(arg.value)},
                        {"opts_out_of_tracking", AuditBool(inventory.OptsOutOfTaskTracking(site, i))}});
      }
    }
  }
  for (const auto& op : inventory.Operations()) {
    if (IsOp(op.call, "system.task_dummy")) {
      rows.push_back({{"kind", "relay"},
                      {"entry", caller->name_},
                      {"ir", PythonPrint(op.statement)},
                      {"context", AuditContext(parents, op.statement)}});
    }
  }
  for (const auto& [reader, submissions] : inventory.AllSites()) {
    // Accept a Group name so every outlined SPMD wrapper is inventoried, including clones.
    std::set<std::string> units;
    if (readers.count(reader)) units.insert(reader);
    const auto children = state_.invocation.callees.find(reader);
    if (children != state_.invocation.callees.end() &&
        state_.program->GetFunction(reader)->func_type_ == FunctionType::Spmd) {
      for (const auto& child : children->second) {
        if (readers.count(child)) units.insert(child);
      }
    }
    if (units.empty()) continue;
    found.insert(units.begin(), units.end());
    const auto& summary = state_.NativeDispatchWrites(reader);
    const auto incomplete = [&](const std::string& reason) {
      rows.push_back(
          {{"kind", "incomplete"}, {"entry", caller->name_}, {"reader", reader}, {"reason", reason}});
    };
    if (!summary.cached_read_origins_complete) incomplete("cached read with unbound declaration origin");
    if (summary.cached_reads.empty()) incomplete("no declaration-relative cached read recovered");
    for (const auto& [reach, formal, source, publishes] : summary.effects) {
      if (reach == WriteReach::Unknown) incomplete(source);
    }
    for (const auto& read : submissions) {
      if (!read.qualified) {
        incomplete("unqualified reader " + site_id(read));
        continue;
      }
      for (const auto input : summary.cached_reads) {
        const auto& lhs = inventory.ActualOrigins(read, input);
        for (const auto& access : (*state_.cached_read_sites)[reader][input]) {
          rows.push_back({{"kind", "cached_load"},
                          {"reader", site_id(read)},
                          {"input", std::to_string(input)},
                          {"native_access", access}});
        }
        for (const auto& unit : units) {
          rows.push_back({{"kind", "reader"},
                          {"site", site_id(read)},
                          {"unit", unit},
                          {"input", std::to_string(input)}});
        }
        for (const auto& op : inventory.Operations()) {
          if (IsOrchestrationWithoutGmWrite(caller, op.call) ||
              IsReadOnlyOpaqueForwarder(state_.program, op.call))
            continue;
          const bool bounded =
              TaskEdgesAvailable(caller) && IsOp(op.call, "tensor.write") && op.arguments.size() == 3;
          const auto site_context = AuditContext(parents, op.statement);
          if (!bounded) {
            incomplete("unknown caller write " + op.name + " in " + site_context);
            continue;
          }
          const auto& target = inventory.Origins(op.arguments.front());
          Query query{Requirement::Separate, input, 0, true, false};
          CallerProof comparison(state_, false);
          const bool separate =
              ValidOrigins(lhs, query) && ValidOrigins(target, query) &&
              comparison.SeparateOrigins(caller, inventory, lhs, target, query, 0) == Result::Proved;
          const bool initialization =
              op.direct && inventory.InitializesBeforePickup(op.statement, read.statement, target, lhs);
          const bool exclusive =
              !separate && !initialization && op.direct && op.statement != read.statement &&
              inventory.OrderedOccurrences({op.statement.get(), read.statement.get()}, true).empty() &&
              inventory.OrderedOccurrences({read.statement.get(), op.statement.get()}, true).empty();
          rows.push_back({{"kind", "caller_write"},
                          {"reader", site_id(read)},
                          {"input", std::to_string(input)},
                          {"operation", PythonPrint(op.statement)},
                          {"context", site_context},
                          {"status", separate         ? "proved_disjoint"
                                     : initialization ? "initialized_before_pickup"
                                     : exclusive      ? "mutually_exclusive"
                                                      : "unresolved_semantics"}});
        }
        for (const auto& [callee, peers] : inventory.AllSites()) {
          for (const auto& peer : peers) {
            if (!peer.qualified || (&peer != &read && peer.statement == read.statement)) {
              incomplete("unqualified writer " + site_id(peer));
              continue;
            }
            for (const auto& [reach, output, source, publishes] :
                 state_.NativeDispatchWrites(callee).effects) {
              const bool bounded = reach != WriteReach::Unknown;
              Query query{Requirement::Separate, input, output, true, false};
              const auto* rhs = bounded ? &inventory.ActualOrigins(peer, output) : nullptr;
              // Use an independent caller-proof budget for each separation comparison.
              CallerProof comparison(state_, false);
              const auto separation = rhs && ValidOrigins(lhs, query) && ValidOrigins(*rhs, query)
                                          ? comparison.SeparateOrigins(caller, inventory, lhs, *rhs, query, 0)
                                          : Result::Unknown;
              const auto* renews = bounded ? inventory.RenewedStorage(read, input, peer, output) : nullptr;
              const bool edges = TaskEdgesAvailable(caller);
              const bool automatic = edges && reach == WriteReach::Known &&
                                     AutomaticallyTrackedPredecessor(inventory, read, input, peer, output);
              AuditRow row{{"kind", "witness"},
                           {"reader", site_id(read)},
                           {"writer", site_id(peer)},
                           {"input", std::to_string(input)},
                           {"output", bounded ? std::to_string(output) : "unknown"},
                           {"source", source},
                           {"publishes_to_gm", AuditBool(publishes)},
                           {"reach", reach == WriteReach::Known ? "known"
                                     : bounded                  ? "possible"
                                                                : "unknown"},
                           {"storage", separation == Result::Alias    ? "shared"
                                       : separation == Result::Proved ? "disjoint"
                                                                      : "may_alias"},
                           {"access_byte_bounds", "unknown"},
                           {"expected_value", "unresolved"}};
              const auto emit = [&](const char* direction, const TaskOccurrenceQuery* order) {
                row["direction"] = direction;
                row["automatic_predecessor"] = AuditBool(order && order->automatic_predecessor);
                std::string reason;
                if (separation == Result::Proved) {
                  row["status"] = "proved_disjoint";
                } else if (!order) {
                  row["status"] = "unresolved_semantics";
                  reason = "same dispatch: inter-task ordering cannot order the endpoints";
                } else {
                  reason = inventory.OrderedOccurrences(*order, true);
                  row["status"] = reason.empty() ? "already_ordered" : "proof_limitation";
                }
                if (separation == Result::Proved) {
                  row["expected_value"] = "unaffected_by_this_writer";
                } else if (order && reason.empty()) {
                  row["expected_value"] = order->needs_cache_visibility
                                              ? "published_value_if_coexecuted_and_overlapping"
                                              : "value_before_this_overwrite_if_coexecuted";
                } else {
                  row["expected_value"] = "unresolved";
                }
                row["first_unproved_step"] = reason;
                row["budget_limited"] =
                    AuditBool(reason.find("limit") != std::string::npos ||
                              source.find("work limit") != std::string::npos || comparison.remaining_ == 0);
                rows.push_back(row);
              };
              if (&read == &peer) emit("same_dispatch", nullptr);
              const auto orders = LifetimeQueries(read, peer, renews, edges, publishes, automatic);
              if (orders.before) emit("publication_before_pickup", &*orders.before);
              if (orders.after) emit("reader_completion_before_overwrite", &*orders.after);
            }
          }
        }
      }
    }
  }
}

std::vector<std::map<std::string, std::string>> InvocationGmEvidence::AuditCachedReads(
    const ProgramPtr& original, const std::set<std::string>& readers) {
  const auto* context = PassContext::Current();
  CHECK(context && context->GetRuntime() == RuntimeKind::TensorMapAndRingBuffer &&
        backend::HasA2A3LocalSyncRecipes(context->TryGetBackend()) && context->GetEnableBufferIR() &&
        context->GetEnablePyptoAutoSync() && context->GetMemoryPlanner() != MemoryPlanner::PtoAS)
      << "Cached read inventory requires the A2/A3 TensorMap AutoSync pipeline";
  const auto* target = context->GetBackend();
  const auto original_evidence = CollectSyncInvocationEvidence(original);
  InvocationGmEvidence initial(original, original_evidence, target);
  CHECK(!context->GetAutoSyncDisjointGM() &&
        std::none_of(initial.state_->root_contracts.begin(), initial.state_->root_contracts.end(),
                     [](const auto& entry) { return !entry.second.pairs.empty(); }))
      << "May-alias inventory requires uncontracted entry formals";
  const auto program = initial.PrepareManagedCachedTableDependencies();
  const auto evidence = CollectSyncInvocationEvidence(program);
  InvocationGmEvidence audit(program, evidence, target);
  audit.state_->cached_read_sites.emplace();
  State::CallerProof proof(*audit.state_, false);
  std::vector<State::CallerProof::AuditRow> rows;
  std::set<std::string> found;
  for (const auto& [global, fn] : program->functions_) {
    if (fn->func_type_ == FunctionType::Orchestration && audit.state_->IsHostRoot(fn))
      proof.AuditEntry(fn, readers, found, rows);
  }
  for (const auto& reader : readers) {
    if (!found.count(reader))
      rows.push_back({{"kind", "incomplete"},
                      {"reader", reader},
                      {"reason", "no matching submission in a root chip entry"}});
  }
  std::sort(rows.begin(), rows.end());
  rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
  return rows;
}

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
                                                   const backend::Backend& target) {
  if (uses.opaque) return std::nullopt;
  InvocationGmEffects effects;
  for (const auto& call : uses.calls) {
    // The instruction touches the credit bank. The visitor records any call
    // that computes its dynamic ID separately.
    if (backend::DescribeAuthoredBufferCredit(call, fn->func_type_, target)) continue;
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
      const bool requires_read_only = native.RequiresReadOnlyGM();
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

namespace {
bool IsGmOperand(const TypePtr& type) {
  if (const auto buffer = As<BufferType>(type)) return buffer->memory_space_ == MemorySpace::DDR;
  const auto shaped = As<ShapedType>(type);
  return shaped && shaped->GetMemorySpace() == MemorySpace::DDR;
}

void AddWriteOrigins(DispatchWrites& summary, const RootInventory& inventory,
                     const OriginAlternatives& origins, WriteReach reach, const std::string& source,
                     bool publishes = false) {
  if (origins.unknown || origins.roots.empty()) {
    summary.Unknown(source + " has an unbound write operand", publishes);
    return;
  }
  // Each bounded alternative may be selected on a different visit or arm.
  if (origins.roots.size() > 1) reach = WriteReach::Possible;
  for (const auto& origin : origins.roots) {
    if (origin.kind == OriginKind::Formal) {
      summary.Add(reach, inventory.FormalPosition(origin), source, publishes);
    } else if (origin.kind != OriginKind::Fresh) {
      summary.Unknown(source + " has an unqualified write origin", publishes);
    }
  }
}

// Reuse the actual selected A2/A3 transport and the ABI binding used
// by PTO codegen. Push can write the GM ring; pop writes its local reserve
// and free carries no native payload. Setup and nonempty push are bounded by
// the bound workspace even if the formal is declared Input.
struct PeerGmWrites {
  const Var* workspace = nullptr;
  std::map<const Call*, std::optional<WriteReach>> effects;
};

PeerGmWrites PeerWorkspaceWrites(const FunctionPtr& function, const backend::Backend& target,
                                 codegen::gm_pipe::LayoutEvidence& layout) {
  const auto transport = cross_core_pipe::AnalyzePeerTransportEffects(function, &target);
  CHECK(transport.unavailable.empty()) << transport.unavailable;
  PeerGmWrites result;
  const auto context = layout.BindRoot(function);
  result.workspace = context->WorkspaceParameter(function);
  CHECK(result.workspace) << "Native FIFO has no bound GM workspace";
  for (const auto& [id, pipe] : transport.pipes) {
    result.effects.emplace(pipe.initializer.get(), WriteReach::Possible);
  }
  for (const auto& site : transport.sites) {
    const auto call = transform_utils::GetCallFromStmt(site.statement);
    const bool gm_write = site.kind == cross_core_pipe::PeerTransportKind::Push && !site.empty_payload;
    result.effects.emplace(call.get(), gm_write ? std::optional(WriteReach::Known) : std::nullopt);
  }
  return result;
}

void CollectNativeOperationWrites(const ScopedOperation& operation, const FunctionPtr& function,
                                  const RootInventory& inventory, const backend::Backend& target,
                                  DispatchWrites& summary, CachedReadSites* read_sites) {
  const auto& call = operation.call;
  const std::string source = function->name_ + " operation " + operation.name;
  if (!call || As<GlobalVar>(call->op_)) {
    summary.Unknown(source + " has no selected native effect contract");
    return;
  }
  // A standalone publisher may use ordinary local buffers and DMA.
  // Authored waits, hidden communications, and external effects do not
  // establish that delaying its consumers preserves progress.
  summary.independently_completes &=
      IsOp(call, "buffer.alloc") || IsOp(call, "buffer.load") || IsOp(call, "buffer.read") ||
      IsOp(call, "buffer.store") || IsOp(call, "buffer.write");
  if (GetLogicalSyncKind(call->op_) != LogicalSyncKind::None) return;
  // RootInventory visits the ID operand too. Its evaluation can have GM
  // effects even when the selected get_buf/rls_buf instruction has none.
  if (backend::DescribeAuthoredBufferCredit(call, function->func_type_, target)) return;
  if (!backend::HasA2A3LocalSyncRecipes(&target)) {
    summary.Unknown(source + " has no target GM effect contract");
    return;
  }
  const auto write = [&](size_t arg, WriteReach reach, bool publishes = false) {
    AddWriteOrigins(summary, inventory, inventory.Origins(operation.arguments.at(arg)), reach, source, publishes);
  };
  if (cross_core_pipe::IsAuthoredGMProtocolCall(call)) {
    // The A2/A3 authored protocol binds FFTS through set_ffts to this
    // workspace. Carry its possible writes without assuming that the wrapper
    // flags the formal as a runtime-tracked output.
    if (IsOp(call, "system.set_ffts")) {
      write(0, WriteReach::Possible);
    } else if ((IsOp(call, "system.sync_set") || IsOp(call, "system.sync_wait")) &&
               !operation.ffts_configured) {
      summary.Unknown(source + " has no dominating FFTS workspace binding");
    }
    return;
  }
  if (cross_core_pipe::IsHardMixedSyncAll(call) || IsOp(call, "system.set_flag") ||
      IsOp(call, "system.wait_flag") || core_affinity::IsPipeBarrier(call))
    return;
  // These tensor descriptors are storage-preserving IR operations.
  // Resolve the selected payload's operand through the view below.
  if (IsTensorView(call)) return;
  if (function->ir_stage_ != FunctionIRStage::Buffer) {
    summary.Unknown(source + " has no Functional native GM effect contract");
    return;
  }
  if (backend::QualifyBufferSyncNonPayload(call, target)) return;
  const auto native = backend::DescribeBufferSyncOperation(call, function->func_type_, target);
  if (native.Implementation().RequiresReadOnlyGM() && !operation.arguments.empty()) {
    const auto& origins = inventory.Origins(operation.arguments.front());
    const auto origin = origins.Singleton();
    if (!origins.unknown && origin.kind == OriginKind::Formal) {
      const auto formal = inventory.FormalPosition(origin);
      summary.cached_reads.insert(formal);
      if (read_sites) (*read_sites)[formal].insert(function->name_ + " " + PythonPrint(call));
    } else if (origins.unknown || origin.kind != OriginKind::Fresh) {
      summary.cached_read_origins_complete = false;
    }
  }
  // TSTORE and the FIX writeback publish to GM once their native pipe
  // completes. Generated endpoints drain these pipes at kernel return
  // (the terminal completion op on the owned route, PTOAS tail on fallback).
  // A PIPE_S store can leave dirty scalar D-cache lines at the same cut.
  const auto pipe = native.Implementation().Pipe();
  const bool publishes = pipe == PipeType::MTE3 || pipe == PipeType::FIX;
  for (const auto& implicit : native.Implementation().ImplicitEffects()) {
    if (implicit.space == MemorySpace::DDR && WritesData(implicit.data)) {
      summary.Unknown(source + " has an unbound implicit GM effect", publishes);
    }
  }
  for (size_t arg = 0; arg < call->args_.size(); ++arg) {
    if (WritesData(native.ArgumentEffects()[arg].data) && IsGmOperand(call->args_[arg]->GetType())) {
      write(arg, WriteReach::Known, publishes);
    }
  }
}
}  // namespace

DispatchWrites InvocationGmEvidence::State::CollectDispatchWrites(const std::string& callee, size_t depth,
                                                                  size_t& work) {
  DispatchWrites summary;
  const auto function = program->GetFunction(callee);
  if (!selected_target || !function || !function->body_ || function->requires_runtime_binding_ ||
      function->HasAttr(kAttrExternalSource) || function->HasAttr(kAttrBuiltinTemplateDir)) {
    summary.Unknown(callee + " has no selected language body for its runtime-bound or external effects");
    return summary;
  }
  const bool wrapper =
      function->func_type_ == FunctionType::Group || function->func_type_ == FunctionType::Spmd;
  summary.independently_completes =
      function->func_type_ == FunctionType::AIV && function->ir_stage_ == FunctionIRStage::Buffer;
  if (!wrapper && function->func_type_ != FunctionType::AIC && function->func_type_ != FunctionType::AIV) {
    summary.Unknown(callee + " has no supported native dispatch contract");
    return summary;
  }

  const RootInventory inventory(function, dispatches, program, returns, max_clusters, compiler_task_keys,
                                /*allow_slice_origins=*/true, /*declaration=*/true);
  auto* read_sites = cached_read_sites ? &(*cached_read_sites)[callee] : nullptr;
  std::optional<PeerGmWrites> peer_writes;
  for (const auto& operation : inventory.Operations()) {
    if (work == 0) {
      summary.Unknown(callee + " reached the native write summary work limit");
      summary.retryable = true;
      return summary;
    }
    --work;
    try {
      if (wrapper) {
        // Wrapper alias/view definitions are pure descriptor operations. Any
        // other builtin executed in the wrapper needs a native contract.
        if (!IsTensorView(operation.call)) {
          summary.Unknown(callee + " operation " + operation.name + " in dispatch wrapper");
        }
      } else if (cross_core_pipe::IsPeerPipeSetup(operation.call) ||
                 cross_core_pipe::IsBufferPeerTransport(operation.call)) {
        summary.independently_completes = false;
        const auto& call = operation.call;
        if (!op_predicates::IsInitializePipe(call) && !cross_core_pipe::IsBufferPeerTransport(call)) {
          // Native peer reservations and their address queries name on-chip
          // storage only. They do not access the GM pipe ring.
          continue;
        }
        if (!peer_writes) {
          // Engage the cache before qualifying so a refusal reported for
          // the first FIFO operation is not recomputed at every other cut.
          peer_writes.emplace();
          if (!layout) layout.emplace(program);
          *peer_writes = PeerWorkspaceWrites(function, *selected_target, *layout);
        }
        if (!peer_writes->workspace) continue;
        const auto effect = peer_writes->effects.find(call.get());
        CHECK(effect != peer_writes->effects.end())
            << "Native FIFO operation has no qualified transport effect";
        if (effect->second) {
          AddWriteOrigins(summary, inventory, inventory.Origins({peer_writes->workspace, {}}),
                          *effect->second, callee + " operation " + operation.name + " (GM FIFO workspace)");
        }
      } else {
        CollectNativeOperationWrites(operation, function, inventory, *selected_target, summary, read_sites);
      }
    } catch (const pypto::ValueError& error) {
      summary.Unknown(callee + " operation " + operation.name +
                      " has no selected native GM contract: " + error.what());
    }
  }
  for (const auto& [child, sites] : inventory.AllSites()) {
    if (!wrapper) {
      summary.Unknown(callee + " makes an unsupported device call to " + child);
      continue;
    }
    const auto child_writes = NativeDispatchWrites(child, depth + 1, work);
    summary.retryable |= child_writes.retryable;
    summary.cached_read_origins_complete &= child_writes.cached_read_origins_complete;
    for (const auto& site : sites) {
      if (!site.qualified) {
        summary.Unknown(callee + " has an unqualified call to " + child);
        continue;
      }
      for (const auto formal : child_writes.cached_reads) {
        const auto& origins = inventory.ActualOrigins(site, formal);
        const auto origin = origins.Singleton();
        if (!origins.unknown && origin.kind == OriginKind::Formal) {
          const auto parent = inventory.FormalPosition(origin);
          summary.cached_reads.insert(parent);
          if (read_sites) {
            const auto& sites = cached_read_sites->at(child)[formal];
            (*read_sites)[parent].insert(sites.begin(), sites.end());
          }
        } else if (origins.unknown || origin.kind != OriginKind::Fresh) {
          summary.cached_read_origins_complete = false;
        }
      }
      for (const auto& [reach, formal, source, publishes] : child_writes.effects) {
        if (work == 0) {
          summary.Unknown(callee + " reached the native write summary work limit");
          summary.retryable = true;
          return summary;
        }
        --work;
        if (reach == WriteReach::Unknown) {
          summary.Unknown(source, publishes);
        } else {
          AddWriteOrigins(summary, inventory, inventory.ActualOrigins(site, formal), reach, source, publishes);
        }
      }
    }
  }
  return summary;
}

DispatchWrites InvocationGmEvidence::State::NativeDispatchWrites(const std::string& callee, size_t depth,
                                                                 size_t& work) {
  if (const auto found = native_writes.find(callee); found != native_writes.end()) return found->second;
  DispatchWrites summary;
  if (depth == kMaxGmCallerDepth || work == 0) {
    summary.Unknown(callee + " reached the native write summary work limit");
    summary.retryable = true;
    return summary;
  }
  --work;
  if (!active_write_summaries.insert(callee).second) {
    summary.Unknown(callee + " has a recursive native invocation");
    summary.retryable = true;
    return summary;
  }
  summary = CollectDispatchWrites(callee, depth, work);
  active_write_summaries.erase(callee);
  // A caller's remaining budget or active stack does not constrain an
  // independent invocation of this declaration.
  if (!summary.retryable) native_writes.emplace(callee, summary);
  if (summary.effects.empty()) LOG_DEBUG << "GM write summary for " << callee << " is complete and empty";
  for (const auto& [reach, formal, source, publishes] : summary.effects) {
    if (reach == WriteReach::Unknown) {
      LOG_DEBUG << "GM write summary for " << callee << " has unknown reach from " << source;
    } else {
      LOG_DEBUG << "GM write summary for " << callee
                << (reach == WriteReach::Known ? " writes formal " : " may write formal ") << formal
                << " via " << source;
    }
  }
  return summary;
}

const DispatchWrites& InvocationGmEvidence::State::NativeDispatchWrites(const std::string& callee) {
  if (const auto found = native_writes.find(callee); found != native_writes.end()) return found->second;
  if (const auto found = launch_write_refusals.find(callee); found != launch_write_refusals.end()) {
    return found->second;
  }
  size_t work = kMaxGmCallerProofWork;
  auto summary = NativeDispatchWrites(callee, 0, work);
  if (summary.retryable) return launch_write_refusals.emplace(callee, std::move(summary)).first->second;
  return native_writes.at(callee);
}

ProgramPtr InvocationGmEvidence::PrepareManagedCachedTableDependencies() {
  if (!state_->task_tracking) return state_->program;
  const auto reads_cached = [&](const std::string& name, size_t formal) {
    return state_->NativeDispatchWrites(name).cached_reads.count(formal) != 0;
  };
  const auto publishes_independently = [&](const std::string& name, size_t formal) {
    const auto& summary = state_->NativeDispatchWrites(name);
    return summary.independently_completes &&
           std::any_of(summary.effects.begin(), summary.effects.end(), [&](const auto& effect) {
             const auto& [reach, written, source, publishes] = effect;
             return reach == DispatchWrites::Reach::Known && written == formal && publishes;
           });
  };
  const auto already_ordered = [&](const FunctionPtr& caller, const Stmt* allocation,
                                   const Stmt* writer, const Stmt* reader) {
    const auto& inventory = state_->Inventory(caller, /*allow_views=*/true);
    return inventory.OrderedOccurrences({writer, reader, allocation, true, true, true, false}).empty() &&
           inventory.OrderedOccurrences({reader, writer, allocation, true, false, false, false}).empty();
  };
  return ChainManagedCachedTableDependencies(state_->program, reads_cached, publishes_independently,
                                              already_ordered);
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
      if (auto native = NativeGmEffects(leaf, uses, *target)) {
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
  auto refusal = proof_at_launch.CachedReadRefusal(leaf, effects, true);
  if (!refusal.empty()) effects.scalar_reads.clear();
  auto proof = finish();
  proof.cached_read_refusal_ = std::move(refusal);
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
          backend::HasPackedNdGmLayout(As<TensorType>(group->params_[formal]->GetType())))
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
  CHECK(backend::HasPackedNdGmLayout(expected) && extent && GetScalarDtype(extent) == DataType::INDEX)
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
    const auto refusal = proof.CachedReadRefusal(group, phase);
    CHECK(refusal.empty()) << refusal;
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
    CHECK(proof.HasStableRead(group, formal)) << proof.StabilityRefusal();
  }
}

}  // namespace pypto::ir::sync
