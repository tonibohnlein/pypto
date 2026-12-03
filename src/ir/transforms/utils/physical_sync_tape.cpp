/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#include "src/ir/transforms/utils/physical_sync_tape.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <utility>

#include "pypto/core/logging.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/serialization/deserializer.h"
#include "pypto/ir/serialization/serializer.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "src/ir/transforms/utils/closed_prefix_sync.h"
#include "src/ir/transforms/utils/fold_uniform_sync_branches.h"
#include "src/ir/transforms/utils/physical_sync_schedule.h"
#include "src/ir/transforms/utils/scoped_token_families.h"
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"
#include "src/ir/transforms/utils/sync_token_names.h"

namespace pypto::ir::sync {
namespace {

constexpr size_t kTapeBudget = 4096;

bool EnumerateSource(const SyncRegion& region, const CompactSyncInput& input, std::vector<int64_t>& visits,
                     std::vector<Occurrence>& tape, size_t& budget) {
  if (budget == 0) return false;
  --budget;
  if (region.leaf) {
    const size_t leaf = *region.leaf;
    const auto& segment = input.segments.at(leaf);
    const auto count = segment.original_loop ? segment.nested_frames.back().count : 1;
    for (int64_t local = 0; local < count; ++local) {
      if (segment.sites.size() >= budget) return false;
      budget -= 1 + segment.sites.size();
      const auto visit = visits.at(leaf)++;
      for (size_t site = 0; site < segment.sites.size(); ++site) {
        tape.emplace_back(leaf, visit, site);
      }
    }
    return true;
  }
  const auto count = region.repetition ? region.repetition->count : 1;
  for (int64_t visit = 0; visit < count; ++visit) {
    if (budget == 0) return false;
    --budget;
    for (const auto& child : region.children) {
      if (!EnumerateSource(child, input, visits, tape, budget)) return false;
    }
  }
  return true;
}

struct CutRecipe {
  SeqStmtsPtr before, after;
};
using Recipes = std::map<const Call*, CutRecipe>;

// The archive uses lexical statement order, not pointer ordering or names.
// The exact source match allows the same traversal to rebind original Vars.
class LexicalInventory : public IRVisitor {
 public:
  std::vector<CallPtr> sites;
  std::vector<VarPtr> variables;
  bool unique = true, complete = true;
  size_t work = 0;

  void VisitStmt(const StmtPtr& stmt) override {
    if (!Enter()) return;
    if (const auto call = transform_utils::GetCallFromStmt(stmt)) {
      unique &= calls_.insert(call.get()).second;
      sites.push_back(call);
    }
    IRVisitor::VisitStmt(stmt);
    --depth_;
  }
  void VisitExpr(const ExprPtr& expression) override {
    if (expression && complete && expressions_.insert(expression.get()).second && Enter()) {
      if (const auto var = As<Var>(expression)) variables.push_back(var);
      IRVisitor::VisitExpr(expression);
      --depth_;
    }
  }

 private:
  size_t depth_ = 0;
  bool Enter() {
    if (!complete || work == kTapeBudget || depth_ == 64) {
      complete = false;
      return false;
    }
    ++depth_;
    ++work;
    return true;
  }

  std::set<const Call*> calls_;
  std::set<const Expr*> expressions_;
};

class InstallRecipes : public IRMutator {
 public:
  explicit InstallRecipes(const Recipes& scripts) : scripts_(scripts) {}

 protected:
  StmtPtr VisitStmt_(const EvalStmtPtr& s) override { return Wrap(s); }
  StmtPtr VisitStmt_(const AssignStmtPtr& s) override { return Wrap(s); }

 private:
  const Recipes& scripts_;

  StmtPtr Wrap(const StmtPtr& statement) const {
    const auto call = transform_utils::GetCallFromStmt(statement);
    const auto found = scripts_.find(call.get());
    if (found == scripts_.end()) return statement;
    auto body = found->second.before->stmts_;
    body.push_back(statement);
    const auto& after = found->second.after->stmts_;
    body.insert(body.end(), after.begin(), after.end());
    return std::make_shared<SeqStmts>(std::move(body), statement->span_);
  }
};

std::optional<replay::Step> ReadStep(const ExprPtr& expression, FunctionType core) {
  const auto call = As<Call>(expression);
  if (!call || !call->args_.empty() || !call->attrs_.empty()) return std::nullopt;
  if (core != FunctionType::AIC && core != FunctionType::AIV) return std::nullopt;
  if (call->GetKwarg<std::string>("core_type", "") != (core == FunctionType::AIC ? "aic" : "aiv"))
    return std::nullopt;
  if (IsOp(call, "system.set_flag") || IsOp(call, "system.wait_flag")) {
    const auto from = call->GetKwarg<int>("src_pipe", -1), to = call->GetKwarg<int>("dst_pipe", -1);
    if (call->kwargs_.size() != 4 || from < 0 || to < 0 || static_cast<size_t>(from) >= kPipeCount ||
        static_cast<size_t>(to) >= kPipeCount)
      return std::nullopt;
    const auto kind = IsOp(call, "system.set_flag") ? replay::StepKind::Set : replay::StepKind::Wait;
    return replay::Step{
        kind, {static_cast<PipeType>(from), static_cast<PipeType>(to)}, call->GetKwarg<int>("event_id", -1)};
  }
  if (call->kwargs_.size() != 1) return std::nullopt;
  const auto local = core == FunctionType::AIC
                         ? std::vector<PipeType>{PipeType::MTE2, PipeType::MTE1, PipeType::M, PipeType::FIX}
                         : std::vector<PipeType>{PipeType::MTE2, PipeType::MTE3, PipeType::V};
  for (const auto pipe : local) {
    if (IsOp(call, RequireLocalSyncBarrier(pipe, core))) {
      return replay::Step{replay::StepKind::Barrier, {pipe, pipe}};
    }
  }
  return std::nullopt;
}

std::vector<int> Eligible(const CompactSyncInput& input, const PhysicalSyncResources& resources,
                          SyncDirection direction, const std::optional<std::vector<int>>& restricted,
                          const GuardedEligibleIds* qualified) {
  if (!qualified)
    return SyncEligibleIds(input, resources.target, direction, restricted, resources.reservations);
  const auto found = qualified->find(direction);
  return found == qualified->end() ? std::vector<int>{} : found->second;
}

std::optional<DataType> CoordinateType(const ExprPtr& expression) {
  if (!expression) return std::nullopt;
  const auto type = As<ScalarType>(expression->GetType());
  if (!type || (type->dtype_ != DataType::INDEX && type->dtype_ != DataType::BOOL)) return std::nullopt;
  if ((As<ConstInt>(expression) && type->dtype_ != DataType::INDEX) ||
      (As<ConstBool>(expression) && type->dtype_ != DataType::BOOL))
    return std::nullopt;
  return type->dtype_;
}

bool TypedCoordinateBinary(const BinaryExprPtr& binary, DataType result) {
  if (!binary || !physical::IsCommandCoordinateBinary(binary)) return false;
  const auto left = CoordinateType(binary->left_), right = CoordinateType(binary->right_);
  if (!left || left != right) return false;
  switch (binary->GetKind()) {
    case ObjectKind::Add:
    case ObjectKind::Sub:
    case ObjectKind::Mul:
    case ObjectKind::FloorDiv:
    case ObjectKind::FloorMod:
      return *left == DataType::INDEX && result == DataType::INDEX;
    case ObjectKind::Lt:
    case ObjectKind::Le:
    case ObjectKind::Gt:
    case ObjectKind::Ge:
      return *left == DataType::INDEX && result == DataType::BOOL;
    case ObjectKind::Eq:
    case ObjectKind::Ne:
      return result == DataType::BOOL;
    case ObjectKind::And:
    case ObjectKind::Or:
      return *left == DataType::BOOL && result == DataType::BOOL;
    default:
      return false;
  }
}

// A complete static recipe check precedes variable rebinding and emission.
using Visible = std::set<const Var*>;

class RecipeSyntax {
 public:
  RecipeSyntax(const PhysicalSyncResources& resources, const CompactSyncInput& input,
               const std::optional<std::vector<int>>& restricted,
               const GuardedEligibleIds* qualified = nullptr)
      : resources_(resources), input_(input), restricted_(restricted), qualified_(qualified) {}

  size_t Work() const { return kTapeBudget - remaining_; }

  bool Script(const StmtPtr& stmt, Visible& ready, size_t depth = 0) {
    if (!Spend(depth)) return false;
    if (const auto seq = As<SeqStmts>(stmt)) {
      for (const auto& child : seq->stmts_) {
        if (!Script(child, ready, depth + 1)) return false;
      }
      return true;
    }
    if (const auto branch = As<IfStmt>(stmt)) {
      const auto type = As<ScalarType>(branch->condition_->GetType());
      if (!branch->return_vars_.empty() || !type || type->dtype_ != DataType::BOOL ||
          !Expr(branch->condition_, ready, depth + 1))
        return false;
      auto branch_vars = ready;
      if (!Script(branch->then_body_, branch_vars, depth + 1)) return false;
      branch_vars = ready;
      return !branch->else_body_ || Script(*branch->else_body_, branch_vars, depth + 1);
    }
    if (const auto assignment = As<AssignStmt>(stmt)) {
      const auto type = As<ScalarType>(assignment->var_->GetType());
      const auto value_type = As<ScalarType>(assignment->value_->GetType());
      return type && value_type && type->dtype_ == value_type->dtype_ &&
             (type->dtype_ == DataType::INDEX || type->dtype_ == DataType::BOOL) &&
             Expr(assignment->value_, ready, depth + 1) && assigned_.insert(assignment->var_.get()).second &&
             ready.insert(assignment->var_.get()).second;
    }
    const auto eval = As<EvalStmt>(stmt);
    const auto step = eval ? ReadStep(eval->expr_, resources_.core) : std::nullopt;
    if (!step) return false;
    if (step->kind == replay::StepKind::Barrier) return true;
    const auto [from, to] = step->direction;
    if (from == to || step->id < 0) return false;
    auto found = eligible_.find(step->direction);
    if (found == eligible_.end()) {
      found = eligible_
                  .emplace(step->direction,
                           Eligible(input_, resources_, step->direction, restricted_, qualified_))
                  .first;
    }
    return resources_.Allows(step->direction, step->id, found->second);
  }

  bool Owner(const StmtPtr& stmt, const Recipes& recipes, Visible& axes, size_t depth = 0) {
    if (!Spend(depth)) return false;
    if (const auto seq = As<SeqStmts>(stmt)) {
      for (const auto& child : seq->stmts_) {
        if (!Owner(child, recipes, axes, depth + 1)) return false;
      }
      return true;
    }
    if (const auto branch = As<IfStmt>(stmt)) {
      return Owner(branch->then_body_, recipes, axes, depth + 1) &&
             (!branch->else_body_ || Owner(*branch->else_body_, recipes, axes, depth + 1));
    }
    if (const auto loop = As<ForStmt>(stmt)) {
      if (!axes.insert(loop->loop_var_.get()).second) return false;
      const bool result = Owner(loop->body_, recipes, axes, depth + 1);
      axes.erase(loop->loop_var_.get());
      return result;
    }
    const auto found = recipes.find(transform_utils::GetCallFromStmt(stmt).get());
    if (found == recipes.end()) return true;
    auto ready = axes;
    if (!Script(found->second.before, ready)) return false;
    ready = axes;
    return Script(found->second.after, ready);
  }

 private:
  const PhysicalSyncResources& resources_;
  const CompactSyncInput& input_;
  std::optional<std::vector<int>> restricted_;
  const GuardedEligibleIds* qualified_;
  size_t remaining_ = kTapeBudget;
  Visible assigned_;
  std::map<SyncDirection, std::vector<int>> eligible_;

  bool Spend(size_t depth) {
    if (!remaining_ || depth > 64) return false;
    --remaining_;
    return true;
  }

  bool Expr(const ExprPtr& value, const Visible& ready, size_t depth) {
    if (!value || !Spend(depth)) return false;
    const auto type = CoordinateType(value);
    if (!type) return false;
    if (const auto var = As<Var>(value)) return ready.count(var.get());
    if (As<ConstInt>(value) || As<ConstBool>(value)) return true;
    const auto binary = As<BinaryExpr>(value);
    if (!TypedCoordinateBinary(binary, *type)) return false;
    if (As<FloorDiv>(value) || As<FloorMod>(value)) {
      const auto divisor = As<ConstInt>(binary->right_);
      if (!divisor || divisor->value_ <= 0) return false;
    }
    return Expr(binary->left_, ready, depth + 1) && Expr(binary->right_, ready, depth + 1);
  }
};

// The bounded reader evaluates original loop coordinates and selected predicate
// expressions directly. Unknown coordinates are a refusal, even for one arm.
class GuardedTapeReader {
 public:
  GuardedTapeReader(const CompactSyncInput& input, const Recipes& cuts)
      : input_(input), cuts_(cuts), visits_(input.segments.size()) {
    for (size_t l = 0; l < input.segments.size(); ++l) {
      for (size_t s = 0; s < input.segments[l].sites.size(); ++s) {
        const auto& site = input.segments[l].sites[s];
        valid_ &= sites_.emplace(site.original.get(), std::make_pair(l, s)).second;
        if (site.continuation) {
          valid_ &= sites_.emplace(site.continuation.get(), std::make_pair(l, s)).second;
        }
      }
    }
  }

  bool Read() {
    LexicalInventory original;
    original.VisitFunction(input_.owner);
    for (const auto& var : original.variables) original_vars_.insert(var.get());
    original_work_ = original.work;
    return valid_ && original.complete && original.unique && Walk(input_.owner->body_, 0) &&
           visited_.size() == cuts_.size();
  }
  size_t Work() const { return original_work_ + kTapeBudget - budget_; }
  std::vector<GuardedTapeEntry> tape;

 private:
  const CompactSyncInput& input_;
  const Recipes& cuts_;
  std::vector<int64_t> visits_;
  std::map<const Call*, std::pair<size_t, size_t>> sites_;
  std::map<const Var*, int64_t> coordinates_;
  std::set<const Var*> original_vars_, local_vars_;
  std::set<const Call*> visited_;
  bool valid_ = true;
  size_t budget_ = kTapeBudget, original_work_ = 0;

  bool Spend(size_t depth) {
    if (!budget_ || depth > 64) return false;
    --budget_;
    return true;
  }

  std::optional<int64_t> Evaluate(const ExprPtr& value, size_t depth) {
    if (!value || !Spend(depth)) return std::nullopt;
    const auto type = CoordinateType(value);
    if (!type) return std::nullopt;
    if (const auto integer = As<ConstInt>(value)) return integer->value_;
    if (const auto boolean = As<ConstBool>(value)) return boolean->value_;
    if (const auto var = As<Var>(value)) {
      const auto found = coordinates_.find(var.get());
      return found == coordinates_.end() ? std::nullopt : std::make_optional(found->second);
    }
    const auto binary = As<BinaryExpr>(value);
    if (!TypedCoordinateBinary(binary, *type)) return std::nullopt;
    const auto l = Evaluate(binary->left_, depth + 1), r = Evaluate(binary->right_, depth + 1);
    if (!l || !r) return std::nullopt;
    __int128 result;
    switch (value->GetKind()) {
      case ObjectKind::Add:
        result = __int128(*l) + *r;
        break;
      case ObjectKind::Sub:
        result = __int128(*l) - *r;
        break;
      case ObjectKind::Mul:
        result = __int128(*l) * *r;
        break;
      case ObjectKind::FloorDiv:
        return *l >= 0 && *r > 0 ? std::make_optional(*l / *r) : std::nullopt;
      case ObjectKind::FloorMod:
        return *l >= 0 && *r > 0 ? std::make_optional(*l % *r) : std::nullopt;
      case ObjectKind::Eq:
        return *l == *r;
      case ObjectKind::Ne:
        return *l != *r;
      case ObjectKind::Lt:
        return *l < *r;
      case ObjectKind::Le:
        return *l <= *r;
      case ObjectKind::Gt:
        return *l > *r;
      case ObjectKind::Ge:
        return *l >= *r;
      case ObjectKind::And:
        return *l && *r;
      case ObjectKind::Or:
        return *l || *r;
      default:
        return std::nullopt;
    }
    if (result < std::numeric_limits<int64_t>::min() || result > std::numeric_limits<int64_t>::max())
      return std::nullopt;
    return static_cast<int64_t>(result);
  }

  bool Script(const StmtPtr& stmt, size_t depth) {
    if (!Spend(depth)) return false;
    if (const auto seq = As<SeqStmts>(stmt)) {
      for (const auto& child : seq->stmts_) {
        if (!Script(child, depth + 1)) return false;
      }
      return true;
    }
    if (const auto branch = As<IfStmt>(stmt)) {
      if (!branch->return_vars_.empty()) return false;
      const auto type = As<ScalarType>(branch->condition_->GetType());
      const auto value = Evaluate(branch->condition_, depth + 1);
      if (!type || type->dtype_ != DataType::BOOL || !value) return false;
      return *value ? Script(branch->then_body_, depth + 1)
                    : !branch->else_body_ || Script(*branch->else_body_, depth + 1);
    }
    if (const auto assign = As<AssignStmt>(stmt)) {
      if (original_vars_.count(assign->var_.get()) || !local_vars_.insert(assign->var_.get()).second)
        return false;
      const auto value = Evaluate(assign->value_, depth + 1);
      if (!value) return false;
      coordinates_.emplace(assign->var_.get(), *value);
      return true;
    }
    const auto eval = As<EvalStmt>(stmt);
    const auto step = eval ? ReadStep(eval->expr_, input_.owner->func_type_) : std::nullopt;
    if (!step) return false;
    tape.push_back({{}, *step});
    return true;
  }

  bool Recipe(const StmtPtr& stmt, size_t depth) {
    const auto accepted = Script(stmt, depth);
    for (const auto* var : local_vars_) coordinates_.erase(var);
    local_vars_.clear();
    return accepted;
  }

  bool AtCall(const CallPtr& call, size_t depth) {
    const auto where = sites_.find(call.get());
    if (where == sites_.end()) return cuts_.find(call.get()) == cuts_.end();
    const auto [leaf, site] = where->second;
    const auto recipes = cuts_.find(call.get());
    if (recipes != cuts_.end()) {
      visited_.insert(call.get());
      if (!Recipe(recipes->second.before, depth + 1)) return false;
    }
    tape.push_back({Occurrence{leaf, visits_.at(leaf), site}, {}});
    if (site + 1 == input_.segments[leaf].sites.size()) ++visits_.at(leaf);
    return recipes == cuts_.end() || Recipe(recipes->second.after, depth + 1);
  }

  bool Walk(const StmtPtr& statement, size_t depth) {
    if (!Spend(depth)) return false;
    if (const auto seq = As<SeqStmts>(statement)) {
      for (const auto& child : seq->stmts_) {
        if (!Walk(child, depth + 1)) return false;
      }
      return true;
    }
    if (const auto loop = As<ForStmt>(statement)) {
      const auto visits = LiteralIndexLoop::From(loop.get(), static_cast<int64_t>(budget_));
      if (!loop->iter_args_.empty() || !loop->return_vars_.empty()) return false;
      if (!visits) {
        const auto begin = As<ConstInt>(loop->start_), end = As<ConstInt>(loop->stop_);
        const auto step = As<ConstInt>(loop->step_);
        const auto type = As<ScalarType>(loop->loop_var_->GetType());
        return loop->kind_ == ForKind::Sequential && type && type->dtype_ == DataType::INDEX && begin &&
               end && step && begin->dtype() == DataType::INDEX && end->dtype() == DataType::INDEX &&
               step->dtype() == DataType::INDEX && step->value_ > 0 && begin->value_ >= end->value_;
      }
      for (int64_t digit = 0; digit < visits->count; ++digit) {
        coordinates_.insert_or_assign(
            loop->loop_var_.get(),
            static_cast<int64_t>(__int128(visits->start) + __int128(digit) * visits->step));
        if (!Walk(loop->body_, depth + 1)) return false;
      }
      coordinates_.erase(loop->loop_var_.get());
      return true;
    }
    if (const auto branch = As<IfStmt>(statement)) {
      if (!branch->return_vars_.empty()) return false;
      const auto known = input_.static_branches.find(branch.get());
      const auto value = known != input_.static_branches.end() ? std::optional<int64_t>(known->second)
                         : CoordinateType(branch->condition_) == DataType::BOOL
                             ? Evaluate(branch->condition_, depth + 1)
                             : std::nullopt;
      if (!value) return false;
      return *value ? Walk(branch->then_body_, depth + 1)
                    : !branch->else_body_ || Walk(*branch->else_body_, depth + 1);
    }
    if (const auto call = transform_utils::GetCallFromStmt(statement)) return AtCall(call, depth);
    if (const auto assign = As<AssignStmt>(statement)) {
      if (const auto value = Evaluate(assign->value_, depth + 1))
        coordinates_.insert_or_assign(assign->var_.get(), *value);
      else
        coordinates_.erase(assign->var_.get());
      return true;
    }
    if (const auto yield = As<YieldStmt>(statement)) return yield->value_.empty();
    return As<ReturnStmt>(statement) != nullptr;
  }
};

constexpr char kCarrierName[] = "pypto_guarded_sync_recipes";
constexpr char kCarrierCuts[] = "pypto.guarded_sync_cuts";
constexpr char kCarrierSchema[] = "pypto.guarded_sync_schema";
constexpr size_t kArchiveLimit = 16 * 1024 * 1024;

class RebindVars : public IRMutator {
 public:
  RebindVars(const std::vector<VarPtr>& saved, const std::vector<VarPtr>& original) {
    CHECK(saved.size() == original.size()) << "Guarded physical plan variable inventory differs";
    for (size_t i = 0; i < saved.size(); ++i) remap_.emplace(saved[i].get(), original[i]);
  }

 protected:
  ExprPtr VisitExpr_(const VarPtr& var) override {
    const auto found = remap_.find(var.get());
    return found == remap_.end() ? var : found->second;
  }
  StmtPtr VisitStmt_(const SeqStmtsPtr& block) override {
    // A command sequence is an archive field even when it contains one
    // command. The generic mutator flattens a rewritten singleton to its
    // child, which would discard this typed insertion-cut boundary.
    auto result = MutableCopy(block);
    for (auto& statement : result->stmts_) statement = VisitStmt(statement);
    return result;
  }

 private:
  std::map<const Var*, VarPtr> remap_;
};

std::vector<uint8_t> ArchiveGuardedPlan(const ScopedSyncProtocol& protocol,
                                        const PhysicalSyncResources& resources,
                                        const LexicalInventory& lexical, const Recipes& recipes) {
  const auto owner = FlatPhysicalSyncPlanEnvelope(protocol.Tokens(), {resources, {}, {}});
  CHECK(owner->name_ != kCarrierName) << "Guarded physical plan archive has a conflicting owner name";
  std::vector<StmtPtr> scripts;
  std::vector<int32_t> cuts;
  for (size_t index = 0; index < lexical.sites.size(); ++index) {
    const auto found = recipes.find(lexical.sites[index].get());
    if (found == recipes.end()) continue;
    cuts.push_back(static_cast<int32_t>(index));
    scripts.push_back(std::make_shared<SeqStmts>(
        std::vector<StmtPtr>{found->second.before, found->second.after}, owner->span_));
  }
  auto carrier = std::make_shared<Function>(
      kCarrierName, std::vector<VarPtr>{}, std::vector<ParamDirection>{}, std::vector<TypePtr>{},
      std::make_shared<SeqStmts>(std::move(scripts), owner->span_), owner->span_);
  carrier->attrs_.emplace_back(kCarrierSchema, 1);
  carrier->attrs_.emplace_back(kCarrierCuts, std::move(cuts));
  auto archive = serialization::Serialize(
      std::make_shared<Program>(std::vector<FunctionPtr>{owner, carrier}, kCarrierName, owner->span_));
  CHECK(archive.size() <= kArchiveLimit) << "Guarded physical plan exceeds archive budget";
  return archive;
}

}  // namespace

std::optional<bool> VerifyGuardedSyncTape(const ScopedSyncProtocol& protocol,
                                          const PhysicalSyncResources& resources,
                                          const std::optional<std::vector<int>>& restricted,
                                          const std::vector<GuardedTapeEntry>& tape,
                                          const GuardedEligibleIds* qualified) {
  const auto& input = protocol.Input();
  if (!input.region_tree || input.invocation_coordinate || !input.parameter_bounds.empty() ||
      (input.block_bounds && input.block_bounds->first != input.block_bounds->second) ||
      tape.size() > kTapeBudget) {
    return std::nullopt;
  }
  if (input.hardware_target != resources.target || input.owner->func_type_ != resources.core) {
    return false;
  }
  if (SyncNativeClaims(input, resources.target) != resources.reservations) return false;
  size_t budget = kTapeBudget;
  std::vector<int64_t> visits(input.segments.size());
  std::vector<Occurrence> obligations;
  if (!EnumerateSource(*input.region_tree, input, visits, obligations, budget)) return std::nullopt;
  for (size_t leaf = 0; leaf < visits.size(); ++leaf) {
    if (visits[leaf] != input.segments[leaf].count) return std::nullopt;
  }
  std::map<Occurrence, std::vector<Occurrence>> incoming;
  for (const auto& family : protocol.Families()) {
    if (family.count <= 0 || static_cast<uint64_t>(family.count) > budget) return std::nullopt;
    budget -= static_cast<size_t>(family.count);
    for (int64_t i = 0; i < family.count; ++i) {
      const auto source =
          DecodeSyncFamilyEndpoint(family, i, SyncEndpointKind::Source, SyncEmptyAxes::Singleton);
      const auto target =
          DecodeSyncFamilyEndpoint(family, i, SyncEndpointKind::Target, SyncEmptyAxes::Singleton);
      if (!source || !target) return std::nullopt;
      incoming[*target].push_back(*source);
    }
  }
  replay::QueryQueues queues(false);
  std::map<Occurrence, size_t> issued;
  std::array<size_t, kPipeCount> latest{};
  std::array<std::map<size_t, size_t>, kPipeCount> consuming;
  std::map<std::tuple<PipeType, PipeType, int>, size_t> publications;
  std::map<SyncDirection, std::vector<int>> eligible;
  size_t next = 0;
  for (const auto& entry : tape) {
    if (!entry.payload) {
      const auto& step = entry.command;
      const auto [from, to] = step.direction;
      if (static_cast<size_t>(from) >= kPipeCount || static_cast<size_t>(to) >= kPipeCount ||
          step.kind == replay::StepKind::Payload) {
        return false;
      }
      if (step.kind == replay::StepKind::Barrier) {
        if (from != to || step.id != 0) return false;
      } else {
        if (from == to || step.id < 0) return false;
        auto found = eligible.find(step.direction);
        if (found == eligible.end()) {
          found =
              eligible
                  .emplace(step.direction, Eligible(input, resources, step.direction, restricted, qualified))
                  .first;
        }
        if (!resources.Allows(step.direction, step.id, found->second)) return false;
      }
      if (!queues.Apply(step)) return false;
      if (step.kind == replay::StepKind::Barrier) {
        ++consuming[to][latest[to]];
      } else if (step.kind == replay::StepKind::Set) {
        publications.emplace(std::make_tuple(from, to, step.id), latest[from]);
      } else {
        const auto event = publications.find(std::make_tuple(from, to, step.id));
        if (event == publications.end()) return false;
        ++consuming[to][event->second];
        publications.erase(event);
      }
      continue;
    }
    const auto occurrence = *entry.payload;
    if (next == obligations.size() || obligations[next++] != occurrence) return false;
    const auto [leaf, visit, site] = occurrence;
    const auto pipe = input.segments[leaf].sites[site].pipe;
    replay::Ranks required{};
    if (const auto demands = incoming.find(occurrence); demands != incoming.end()) {
      for (const auto& source : demands->second) {
        const auto found = issued.find(source);
        if (found == issued.end()) return false;
        const auto use = consuming[pipe].find(found->second);
        // Distinct authored waits retain distinct dynamic consumption even
        // when the completion watermark would only require one of them.
        if (use == consuming[pipe].end() || !use->second) return false;
        --use->second;
        const auto source_pipe = input.segments[std::get<0>(source)].sites[std::get<2>(source)].pipe;
        required[source_pipe] = std::max(required[source_pipe], found->second);
      }
      incoming.erase(demands);
    }
    if (std::any_of(consuming[pipe].begin(), consuming[pipe].end(),
                    [](const auto& entry) { return entry.second != 0; }) ||
        !queues.Apply({replay::StepKind::Payload, {pipe, pipe}}, &required))
      return false;
    issued.emplace(occurrence, queues.Cut());
    latest[pipe] = queues.Cut();
    consuming[pipe].clear();
  }
  return next == obligations.size() && incoming.empty() && queues.AllConsumed() &&
         std::all_of(consuming.begin(), consuming.end(), [](const auto& pending) { return pending.empty(); });
}

std::optional<FunctionPtr> TryEmitGuardedSyncPlan(const ScopedSyncProtocol& protocol,
                                                  const physical::SelectedSyncSchedule& selected,
                                                  const PhysicalSyncResources& resources,
                                                  const GuardedEligibleIds& qualified,
                                                  PhysicalSyncRealization& work, SyncTokenNames& names,
                                                  size_t& proof_work, std::vector<uint8_t>* archive) {
  const auto& input = protocol.Input();
  if (selected.owner != input.owner || !selected.boundaries.empty() || selected.cuts.size() > kTapeBudget ||
      !input.region_tree || input.invocation_coordinate || !input.parameter_bounds.empty() ||
      (input.block_bounds && input.block_bounds->first != input.block_bounds->second))
    return std::nullopt;
  size_t budget = kTapeBudget;
  for (const auto& segment : input.segments) {
    if (segment.count < 0 || static_cast<uint64_t>(segment.count) > budget ||
        (!segment.sites.empty() && static_cast<uint64_t>(segment.count) > budget / segment.sites.size()))
      return std::nullopt;
    budget -= static_cast<size_t>(segment.count) * segment.sites.size();
  }
  std::map<const Call*, const physical::PhysicalCuts*> all_cuts;
  const auto append = [&](const physical::CutInventory& inventory) {
    if (inventory.size() > kTapeBudget - all_cuts.size()) return false;
    for (const auto& [site, cut] : inventory) {
      if (!all_cuts.emplace(site, cut.get()).second) return false;
    }
    return true;
  };
  if (!append(selected.cuts)) return std::nullopt;
  size_t payloads = 0;
  for (const auto& [original, plan] : selected.loops) {
    if (!plan.identity || plan.loop.loop.get() != original || !plan.groups.empty() ||
        plan.versions.size() != 1 || plan.versions.front().size() != 1)
      return std::nullopt;
    const auto& phase = plan.versions.front().front();
    if (phase.first != 0 || phase.end != plan.loop.count || phase.period != 1 || phase.visits.size() != 1 ||
        !phase.entry.empty() || !phase.exit.empty() || !append(phase.visits.front()))
      return std::nullopt;
    payloads += plan.loop.payloads;
  }
  LexicalInventory lexical;
  lexical.VisitFunction(input.owner);
  proof_work += lexical.work;
  if (!lexical.complete || !lexical.unique) return std::nullopt;
  budget = kTapeBudget;
  std::set<const physical::PhysicalCuts*> seen;
  for (const auto& [anchor, cut] : all_cuts) {
    if (!seen.insert(cut).second) return std::nullopt;
    for (const auto* forest : {&cut->before, &cut->after}) {
      const physical::CaseCodeSize size(*forest);
      if (size.statements > budget || size.expressions > budget - size.statements) return std::nullopt;
      budget -= size.statements + size.expressions;
    }
  }
  size_t matched = 0;
  Recipes scripts;
  PhysicalSyncRealization staged;
  auto staged_names = names;
  for (const auto& call : lexical.sites) {
    const auto found = all_cuts.find(call.get());
    if (found == all_cuts.end()) continue;
    const auto& cut = *found->second;
    // Matmul initialization macros use their shared arms as a single cut and
    // retain their existing emitter's first-visit guard coalescing.
    ++matched;
    const auto bind = [&](const physical::ControlForest& forest) {
      return std::make_shared<SeqStmts>(physical::MaterializeFrozenCommands(forest, staged_names, staged),
                                        call->span_);
    };
    if (!cut.before.empty() || !cut.after.empty())
      scripts.emplace(call.get(), CutRecipe{bind(cut.before), bind(cut.after)});
  }
  if (matched != all_cuts.size()) return std::nullopt;
  Visible axes;
  RecipeSyntax syntax(resources, input, std::nullopt, &qualified);
  const bool qualified_syntax = syntax.Owner(input.owner->body_, scripts, axes);
  proof_work += syntax.Work();
  if (!qualified_syntax) return std::nullopt;
  GuardedTapeReader reader(input, scripts);
  const bool read = reader.Read();
  proof_work += reader.Work() + reader.tape.size();
  if (!read || VerifyGuardedSyncTape(protocol, resources, std::nullopt, reader.tape, &qualified) != true)
    return std::nullopt;
  if (archive) *archive = ArchiveGuardedPlan(protocol, resources, lexical, scripts);
  names = std::move(staged_names);
  work.control_statement_visits += staged.control_statement_visits;
  work.control_expression_visits += staged.control_expression_visits;
  work.shared_control_values += staged.shared_control_values;
  work.materialized_control_statements += staged.materialized_control_statements;
  work.regular_schedule_body_copies += selected.loops.size();
  work.regular_schedule_payload_copies += payloads;
  return InstallRecipes(scripts).VisitFunction(input.owner);
}

FunctionPtr RebindGuardedSyncPlan(const ScopedSyncProtocol& protocol, const std::string& target,
                                  const std::optional<std::vector<int>>& restricted,
                                  const std::vector<uint8_t>& archive) {
  CHECK(!archive.empty() && archive.size() <= kArchiveLimit) << "Invalid guarded physical plan size";
  const auto program = As<Program>(serialization::Deserialize(archive));
  CHECK(program && program->name_ == kCarrierName && program->functions_.size() == 2)
      << "Unsupported guarded physical plan schema";
  const auto carrier = program->GetFunction(kCarrierName);
  const auto saved = program->GetFunction(protocol.Tokens()->name_);
  CHECK(carrier && saved && carrier != saved && carrier->GetAttr<int>(kCarrierSchema, 0) == 1)
      << "Guarded physical plan lost its original owner or cut schema";
  // Compare complete logical owners, then independently derive original
  // obligations from the supplied protocol. The archived owner never emits.
  const auto source = StripFlatPhysicalSyncPlanEnvelope(saved);
  CHECK(serialization::Serialize(source) == serialization::Serialize(protocol.Tokens()))
      << "Guarded physical plan belongs to a different original function";
  const auto resources = RebindFlatPhysicalSyncPlan(protocol.Tokens(), serialization::Serialize(saved));
  CHECK(resources.resources.target == target && resources.handoffs.empty() && resources.barriers.empty())
      << "Guarded physical plan has a different target or command schema";
  const auto commands = As<SeqStmts>(carrier->body_);
  const auto cuts = carrier->GetAttr<std::vector<int32_t>>(kCarrierCuts);
  CHECK(commands && commands->stmts_.size() == cuts.size() && cuts.size() <= kTapeBudget)
      << "Invalid guarded physical plan command inventory";
  LexicalInventory archived_vars, original_vars, owner;
  archived_vars.VisitFunction(source);
  original_vars.VisitFunction(protocol.Tokens());
  owner.VisitFunction(protocol.Input().owner);
  CHECK(archived_vars.complete && original_vars.complete && owner.complete && owner.unique)
      << "Guarded physical plan original cut inventory is ambiguous or exceeds its proof budget";
  RebindVars rebind(archived_vars.variables, original_vars.variables);
  Recipes recipes;
  RecipeSyntax archive_syntax(resources.resources, protocol.Input(), restricted);
  Visible archived_bindings;
  for (const auto& variable : archived_vars.variables) archived_bindings.insert(variable.get());
  for (size_t index = 0; index < cuts.size(); ++index) {
    const auto cut = cuts[index];
    const auto pair = As<SeqStmts>(commands->stmts_[index]);
    CHECK(cut >= 0 && static_cast<size_t>(cut) < owner.sites.size() && pair && pair->stmts_.size() == 2 &&
          As<SeqStmts>(pair->stmts_[0]) && As<SeqStmts>(pair->stmts_[1]))
        << "Invalid guarded physical plan cut";
    auto ready = archived_bindings;
    CHECK(archive_syntax.Script(pair->stmts_[0], ready)) << "Invalid guarded physical plan recipe";
    ready = archived_bindings;
    CHECK(archive_syntax.Script(pair->stmts_[1], ready)) << "Invalid guarded physical plan recipe";
    CHECK(recipes
              .emplace(owner.sites[cut].get(), CutRecipe{As<SeqStmts>(rebind.VisitStmt(pair->stmts_[0])),
                                                         As<SeqStmts>(rebind.VisitStmt(pair->stmts_[1]))})
              .second)
        << "Duplicate guarded physical plan cut";
  }
  Visible axes;
  CHECK(RecipeSyntax(resources.resources, protocol.Input(), restricted)
            .Owner(protocol.Input().owner->body_, recipes, axes))
      << "Guarded physical plan recipe does not bind to its original cut";
  GuardedTapeReader reader(protocol.Input(), recipes);
  CHECK(reader.Read() &&
        VerifyGuardedSyncTape(protocol, resources.resources, restricted, reader.tape) == true)
      << "Guarded physical plan fails original-cut or event replay";
  return FoldEquivalentSyncBranches(InstallRecipes(recipes).VisitFunction(protocol.Input().owner), target,
                                    nullptr, /*final_encoding=*/true);
}

}  // namespace pypto::ir::sync
