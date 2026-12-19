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

#include "src/ir/transforms/dsa/caller_gm_disjointness.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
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

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/transforms/utils/spmd_launch_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"

namespace pypto::ir::dsa_adapter {
namespace {

struct TensorDefinition {
  size_t region;
  size_t order;
  bool fresh;
};

struct Caller {
  FunctionPtr function;
  std::vector<VarPtr> roots;
  std::unordered_map<const Var*, size_t> tensor_parameters;
  std::unordered_map<const Var*, size_t> storage_origins;
  std::vector<ExprPtr> actuals;
  std::optional<std::vector<std::optional<size_t>>> origins;
  std::unordered_map<const Var*, std::optional<TensorDefinition>> tensor_definitions;
  // Each structured region occupies one interval in preorder. A definition
  // inside it cannot dominate a later site after the region exits.
  std::vector<size_t> region_ends{0};
  size_t next_order = 0;
};

struct Site {
  Caller* caller;
  size_t begin;
  size_t count;
  size_t order;
  bool sequential;
  ExprPtr launch_width;
  bool inherits_launch;
};

constexpr size_t kMaxCallerDepth = 32;

}  // namespace

// Include asynchronous launches. Trace storage lineage only on queried paths.

class CallerGmDisjointness::Index : public IRVisitor {
 public:
  explicit Index(const ProgramPtr& program) : program_(program) {
    for (const auto& [_, func] : program->functions_) {
      if (!func->body_) continue;
      auto& caller = callers_[func.get()];
      caller.function = func;
      caller.roots = func->params_;
      current_ = &caller;
      for (size_t i = 0; i < func->params_.size(); ++i) {
        const auto& param = func->params_[i];
        // Only ordinary tensor arguments participate in this caller proof.
        if (As<TensorType>(param->GetType())) caller.tensor_parameters.emplace(param.get(), i);
        RecordTensorDefinition(param);
      }
      VisitStmt(func->body_);
      caller.region_ends[0] = caller.next_order;
    }
  }

  std::optional<size_t> TensorParameter(const FunctionPtr& func, const Var* var) const {
    const auto caller = callers_.find(func.get());
    if (caller == callers_.end()) return {};
    const auto& params = caller->second.tensor_parameters;
    const auto it = params.find(var);
    if (it == params.end()) return {};
    return it->second;
  }

  bool Disjoint(const FunctionPtr& callee, size_t a, size_t b, size_t depth = 0) {
    if (a == b || depth >= kMaxCallerDepth) return false;
    const ParameterPair pair{callee->name_, std::min(a, b), std::max(a, b)};
    // The same parameter pair can be reached with different forwarding
    // budgets. Cycle detection still tracks the pair itself across depths.
    if (active_.count(pair)) return false;
    auto [entry, inserted] = memo_.try_emplace({pair, kMaxCallerDepth - depth}, false);
    if (inserted) {
      active_.insert(pair);
      entry->second = DisjointAtAllSites(callee, a, b, depth);
      active_.erase(pair);
    }
    return entry->second;
  }

  std::optional<int64_t> MinimumLaunchWidth(const FunctionPtr& callee, size_t depth = 0) {
    if (depth >= kMaxCallerDepth) return {};
    // The empty entry also breaks cycles. An unspecified dispatch or a
    // dynamic width anywhere prevents a lower bound across all callers.
    auto [entry, inserted] = widths_.try_emplace(callee.get());
    if (!inserted) return entry->second;
    const auto found = sites_.find(callee.get());
    if (found == sites_.end()) return {};
    std::optional<int64_t> minimum;
    for (const auto& site : found->second) {
      std::optional<int64_t> width;
      if (site.inherits_launch) {
        width = MinimumLaunchWidth(site.caller->function, depth + 1);
      } else if (site.launch_width) {
        width = transform_utils::EvalConstInt(site.launch_width);
      }
      if (!width || *width <= 0) return {};
      if (!minimum || *width < *minimum) minimum = width;
    }
    widths_.at(callee.get()) = minimum;
    return minimum;
  }

 protected:
  void VisitStmt_(const SpmdScopeStmtPtr& op) override {
    // Before outlining the enclosing scope takes precedence over the call.
    const auto previous = scope_width_;
    scope_width_ = op->core_num_;
    IRVisitor::VisitStmt_(op);
    scope_width_ = previous;
  }
  void VisitExpr_(const CallPtr& op) override {
    Record(op->op_, op->args_, op->GetAttr<ExprPtr>(kAttrCoreNum, nullptr), true);
    IRVisitor::VisitExpr_(op);
  }
  void VisitExpr_(const SubmitPtr& op) override {
    Record(op->op_, op->args_, op->core_num_.value_or(nullptr), false);
    IRVisitor::VisitExpr_(op);
  }
  void VisitStmt_(const SimtLaunchStmtPtr& op) override {
    Record(op->callee_, op->args_, nullptr, false);
    IRVisitor::VisitStmt_(op);
  }
  void VisitStmt_(const AssignStmtPtr& op) override {
    const bool fresh = IsOp(As<Call>(op->value_), "tensor.create");
    if (fresh) {
      current_->storage_origins.emplace(op->var_.get(), current_->roots.size());
      current_->roots.push_back(op->var_);
    }
    IRVisitor::VisitStmt_(op);
    RecordTensorDefinition(op->var_, fresh);
    // Return lineage intentionally stops at shape changes. For storage
    // disjointness only, a view preserves the identity of a parameter or
    // fresh allocation. A second view of that allocation gets the same
    // index, including when both actuals have different shapes.
    const auto call = As<Call>(op->value_);
    if ((IsOp(call, "tensor.reshape") || IsOp(call, "tensor.view") ||
         IsOp(call, "tensor.reinterpret_view")) &&
        !call->args_.empty()) {
      const auto root = AsVarLike(call->args_.front());
      const auto param = current_->tensor_parameters.find(root.get());
      const auto view = current_->storage_origins.find(root.get());
      if (param != current_->tensor_parameters.end()) {
        current_->storage_origins.emplace(op->var_.get(), param->second);
      } else if (view != current_->storage_origins.end()) {
        current_->storage_origins.emplace(op->var_.get(), view->second);
      }
    }
  }
  void VisitStmt_(const IfStmtPtr& op) override {
    IRVisitor::VisitStmt_(op);
    // The result is defined at the join even if the storage origin differs
    // between arms. Only its existence is needed for the fresh-allocation proof.
    for (const auto& result : op->return_vars_) RecordTensorDefinition(result);
  }
  void VisitLoopStmt_(const LoopStmtPtr& op) override {
    const auto counted = As<ForStmt>(op);
    const bool sequential = counted && counted->kind_ == ForKind::Sequential;
    if (!sequential) ++nonsequential_depth_;
    IRVisitor::VisitLoopStmt_(op);
    if (!sequential) --nonsequential_depth_;
  }
  void VisitStmt(const StmtPtr& stmt) override {
    if (!As<ScopeStmt>(stmt)) {
      IRVisitor::VisitStmt(stmt);
      return;
    }
    const size_t parent = EnterRegion();
    IRVisitor::VisitStmt(stmt);
    ExitRegion(parent);
  }
  void VisitControlFlowBody(const ControlFlowBodyPtr& body) override {
    const size_t parent = EnterRegion();
    IRVisitor::VisitControlFlowBody(body);
    ExitRegion(parent);
  }

 private:
  ExprPtr scope_width_;
  std::unordered_map<const Function*, std::optional<int64_t>> widths_;
  const ProgramPtr& program_;
  Caller* current_ = nullptr;
  size_t region_ = 0;
  size_t nonsequential_depth_ = 0;
  std::unordered_map<const Function*, Caller> callers_;
  std::unordered_map<const Function*, std::vector<Site>> sites_;
  using ParameterPair = std::tuple<std::string, size_t, size_t>;
  std::set<ParameterPair> active_;
  std::map<std::pair<ParameterPair, size_t>, bool> memo_;

  size_t EnterRegion() {
    const size_t parent = region_;
    region_ = current_->region_ends.size();
    current_->region_ends.push_back(0);
    return parent;
  }

  void ExitRegion(size_t parent) {
    current_->region_ends[region_] = current_->next_order;
    region_ = parent;
  }

  void RecordTensorDefinition(const VarPtr& var, bool fresh = false) {
    if (!var || !As<TensorType>(var->GetType())) return;
    auto [entry, inserted] = current_->tensor_definitions.try_emplace(
        var.get(), TensorDefinition{region_, current_->next_order++, fresh});
    // A non-SSA rebinding does not have a known dominating definition.
    if (!inserted) entry->second.reset();
  }

  static bool FreshAfterExisting(const Site& site, size_t a, size_t b) {
    if (!site.sequential) return false;
    const auto& caller = *site.caller;
    const auto definition = [&](size_t i) -> std::optional<TensorDefinition> {
      const auto var = AsVarLike(caller.actuals[site.begin + i]);
      const auto found = caller.tensor_definitions.find(var.get());
      return found == caller.tensor_definitions.end() ? std::nullopt : found->second;
    };
    auto earlier = definition(a);
    auto later = definition(b);
    if (!earlier || !later) return false;
    if (earlier->order > later->order) std::swap(earlier, later);
    // Existing storage cannot refer to this later tensor.create on the same
    // structured visit. Require both dominance links and the direct allocation
    // result at the call: a view or join made after creation can alias it.
    const auto dominates = [&](const TensorDefinition& def, size_t order) {
      return def.order < order && order < caller.region_ends[def.region];
    };
    return later->fresh && dominates(*earlier, later->order) && dominates(*later, site.order);
  }

  bool DisjointAtAllSites(const FunctionPtr& callee, size_t a, size_t b, size_t depth) {
    const auto sites = sites_.find(callee.get());
    if (sites == sites_.end()) return false;
    for (const auto& site : sites->second) {
      if (a >= site.count || b >= site.count) return false;
      auto& caller = *site.caller;
      if (!caller.origins) {
        // Index this body and trace its actuals once, even for many repeated
        // calls. Strict tuple/writeback lineage rejects ambiguous returns.
        caller.origins = return_lineage::TraceExprsToParamIndices(
            caller.actuals, caller.function->body_, caller.roots, program_, caller.function->params_.size(),
            /*trace_if_merges=*/true);
      }
      const auto storage = [&](size_t i) -> std::optional<size_t> {
        if (const auto root = (*caller.origins)[site.begin + i]) return root;
        const auto var = AsVarLike(caller.actuals[site.begin + i]);
        const auto it = caller.storage_origins.find(var.get());
        if (it != caller.storage_origins.end()) return it->second;
        return {};
      };
      const auto x = storage(a);
      const auto y = storage(b);
      if (!x || !y) {
        if (!FreshAfterExisting(site, a, b)) return false;
        continue;
      }
      if (x == y) return false;
      const size_t params = caller.function->params_.size();
      // A fresh local is disjoint from every incoming parameter and other
      // fresh allocation. Two forwarded parameters must be proved upstream.
      if (*x < params && *y < params && !Disjoint(caller.function, *x, *y, depth + 1)) return false;
    }
    return true;
  }

  void Record(const OpPtr& op, const std::vector<ExprPtr>& args, ExprPtr width, bool synchronous) {
    if (!op) return;
    const auto target = program_->GetFunction(op->name_);
    if (!target) return;
    // Submit can omit trailing output parameters ahead of the CommCtx suffix.
    // Only the supplied prefix has positional GM provenance. A zero-length
    // site still counts and prevents a proof for missing arguments.
    const auto ctx = transform_utils::TrailingCommCtxParamCount(target);
    const size_t count = args.size() >= ctx && args.size() <= target->params_.size() ? args.size() - ctx : 0;
    if (scope_width_) width = scope_width_;
    const bool inherits = synchronous && !width && IsLaunchWrapper(current_->function);
    if (!width && !inherits) width = target->GetAttr<ExprPtr>(kAttrCoreNum, nullptr);
    sites_[target.get()].push_back({current_, current_->actuals.size(), count, current_->next_order++,
                                    nonsequential_depth_ == 0, width, inherits});
    current_->actuals.insert(current_->actuals.end(), args.begin(),
                             args.begin() + static_cast<std::ptrdiff_t>(count));
  }
};

CallerGmDisjointness::CallerGmDisjointness(ProgramPtr program) : program_(std::move(program)) {}
CallerGmDisjointness::~CallerGmDisjointness() = default;

std::optional<int64_t> CallerGmDisjointness::MinimumLaunchWidth(const FunctionPtr& callee) {
  if (!program_ || !callee) return {};
  if (!index_) index_ = std::make_unique<Index>(program_);
  return index_->MinimumLaunchWidth(callee);
}

std::vector<std::pair<size_t, size_t>> CallerGmDisjointness::Prove(
    const FunctionPtr& callee, const Var* destination, const std::unordered_set<const Var*>& loads) {
  std::vector<std::pair<size_t, size_t>> pairs;
  if (!program_ || !destination || loads.empty()) return pairs;
  if (!As<TensorType>(destination->GetType())) return pairs;
  if (!index_) index_ = std::make_unique<Index>(program_);
  const auto dst = index_->TensorParameter(callee, destination);
  if (!dst) return pairs;
  for (const auto* load : loads) {
    const auto src = index_->TensorParameter(callee, load);
    if (src && index_->Disjoint(callee, *dst, *src)) pairs.emplace_back(*dst, *src);
  }
  // Retain the former parameter order even when loads come from a hash set.
  std::sort(pairs.begin(), pairs.end());
  return pairs;
}
}  // namespace pypto::ir::dsa_adapter
