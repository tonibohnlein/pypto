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
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/core/logging.h"
#include "pypto/ir/arith/const_fold.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/serialization/deserializer.h"
#include "pypto/ir/serialization/serializer.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/printer.h"
#include "pypto/ir/transforms/structural_comparison.h"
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
      : resources_(resources),
        execution_(backend::RequireLocalSyncExecutionContract(resources.target)),
        input_(input),
        restricted_(restricted),
        qualified_(qualified) {}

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
      if (!Script(branch->then_body_->stmts_, branch_vars, depth + 1)) return false;
      branch_vars = ready;
      return !branch->HasElse() || Script(branch->else_body_->stmts_, branch_vars, depth + 1);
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
    const auto step = eval ? ReadPhysicalSyncStep(eval->expr_, resources_.core, execution_) : std::nullopt;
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
      return Owner(branch->then_body_->stmts_, recipes, axes, depth + 1) &&
             (!branch->HasElse() || Owner(branch->else_body_->stmts_, recipes, axes, depth + 1));
    }
    if (const auto loop = As<ForStmt>(stmt)) {
      if (!axes.insert(loop->loop_var_.get()).second) return false;
      const bool result = Owner(loop->body_->stmts_, recipes, axes, depth + 1);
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
  const backend::LocalSyncExecutionContract& execution_;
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
      : input_(input),
        execution_(backend::RequireLocalSyncExecutionContract(input.hardware_target)),
        cuts_(cuts),
        visits_(input.segments.size()) {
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
  const backend::LocalSyncExecutionContract& execution_;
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
      return *value ? Script(branch->then_body_->stmts_, depth + 1)
                    : !branch->HasElse() || Script(branch->else_body_->stmts_, depth + 1);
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
    const auto step = eval ? ReadPhysicalSyncStep(eval->expr_, input_.owner->func_type_, execution_) : std::nullopt;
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
        if (!Walk(loop->body_->stmts_, depth + 1)) return false;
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
      return *value ? Walk(branch->then_body_->stmts_, depth + 1)
                    : !branch->HasElse() || Walk(branch->else_body_->stmts_, depth + 1);
    }
    if (const auto call = transform_utils::GetCallFromStmt(statement)) return AtCall(call, depth);
    if (const auto assign = As<AssignStmt>(statement)) {
      if (const auto value = Evaluate(assign->value_, depth + 1))
        coordinates_.insert_or_assign(assign->var_.get(), *value);
      else
        coordinates_.erase(assign->var_.get());
      return true;
    }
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

namespace physical {
namespace {

// Each checked gap lies between the same payload/control cuts. Opaque but
// pure comparison terms can vary independently. Sharing a term preserves
// correlations between its thresholds without assuming an execution trace.
class CommandGapProof {
 public:
  using DefinedRange = std::function<std::optional<SymbolicIntRange>(const ExprPtr&)>;
  CommandGapProof(const FunctionPtr& owner, const SyncParameterBounds& parameters, size_t& remaining,
                  DefinedRange defined_range, bool normalize_floor, ExprPtr evaluated = nullptr)
      : owner_(owner), parameters_(parameters), remaining_(remaining), defined_range_(std::move(defined_range)),
        normalize_floor_(normalize_floor), evaluated_(std::move(evaluated)) {}

  bool Add(const ExprPtr& expression, bool incumbent) {
    return Predicate(expression, incumbent, true).has_value();
  }

  std::optional<bool> Value(const ExprPtr& expression) { return Predicate(expression, false, false); }

  template <typename Check>
  bool CheckCases(const Check& check, size_t axis = 0) {
    if (!Spend()) return false;
    if (axis == terms_.size()) return check();
    auto& term = terms_[axis];
    for (const auto value : term.samples) {
      term.value = value;
      if (!CheckCases(check, axis + 1)) return false;
    }
    return true;
  }

 private:
  struct Term {
    ExprPtr key;
    int64_t lower, upper, value = 0;
    std::set<int64_t> samples;
  };
  const FunctionPtr& owner_;
  const SyncParameterBounds& parameters_;
  size_t& remaining_;
  DefinedRange defined_range_;
  bool normalize_floor_;
  ExprPtr evaluated_;
  std::vector<Term> terms_;

  bool Spend() {
    if (!remaining_) return false;
    --remaining_;
    return true;
  }

  std::pair<int64_t, int64_t> Domain(const ExprPtr& key, bool boolean) const {
    if (boolean) return {0, 1};
    if (const auto value = As<ConstInt>(key)) return {value->value_, value->value_};
    for (const auto& [position, range] : parameters_) {
      if (position < owner_->params_.size() && owner_->params_[position] == key) return range;
    }
    return {std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max()};
  }

  Term* Lookup(const ExprPtr& key, bool incumbent, bool boolean) {
    const auto found = std::find_if(terms_.begin(), terms_.end(),
                                    [&](const Term& term) { return structural_equal(term.key, key); });
    if (found != terms_.end()) return &*found;
    if (!incumbent || terms_.size() == 8) return nullptr;
    size_t syntax = 32;
    const auto ready = [](const VarPtr&) { return true; };
    auto domain = Domain(key, boolean);
    if (!MatchReadySyncPredicate(key, ready, syntax, false)) {
      // A fold can bring a condition out of an arm. Prove each inline
      // arithmetic term is defined at gap entry, even on skipped paths.
      syntax = 32;
      if (boolean || !MatchReadySyncPredicate(key, ready, syntax, true)) return nullptr;
      if (key != evaluated_) {
        const auto range = defined_range_(key);
        if (!range) return nullptr;
        domain = {range->lo, range->hi};
      }
    }
    const auto [lower, upper] = domain;
    if (lower > upper) return nullptr;
    return &terms_.emplace_back(Term{key, lower, upper, 0, {lower, upper}});
  }

  static std::optional<int64_t> SignedLiteral(const ExprPtr& expr, DataType dtype) {
    if ((dtype != DataType::INDEX && !dtype.IsSignedInt()) || GetScalarDtype(expr) != dtype) {
      return std::nullopt;
    }
    const auto limit = __int128{1} << (dtype.GetBit() - 1);
    if (const auto value = As<ConstInt>(expr)) {
      if (-limit <= value->value_ && value->value_ < limit) return value->value_;
      return std::nullopt;
    }
    const auto add = As<pypto::ir::Add>(expr);
    const auto left = add ? As<ConstInt>(add->left_) : nullptr;
    const auto right = add ? As<ConstInt>(add->right_) : nullptr;
    if (!left || !right || !SignedLiteral(left, dtype) || !SignedLiteral(right, dtype)) {
      return std::nullopt;
    }
    const auto value = __int128{left->value_} + right->value_;
    if (-limit <= value && value < limit) return static_cast<int64_t>(value);
    return std::nullopt;
  }

  static void SampleAround(Term& term, __int128 cut) {
    for (int offset = -1; offset <= 1; ++offset) {
      const auto sample = cut + offset;
      if (sample >= term.lower && sample <= term.upper) term.samples.insert(static_cast<int64_t>(sample));
    }
  }

  std::optional<bool> Compare(const BinaryExprPtr& binary, bool incumbent, bool collect) {
    const auto dtype = GetScalarDtype(binary->left_);
    if (dtype != GetScalarDtype(binary->right_) || (dtype != DataType::INDEX && !dtype.IsSignedInt())) {
      return std::nullopt;
    }
    auto coordinate = binary->left_;
    const auto literal = As<ConstInt>(binary->right_);
    auto bound = normalize_floor_ ? SignedLiteral(binary->right_, dtype)
                                  : literal ? std::make_optional(literal->value_) : std::nullopt;
    const bool reversed = !bound;
    if (reversed && normalize_floor_) {
      coordinate = binary->right_;
      bound = SignedLiteral(binary->left_, dtype);
    }
    if (!bound) return std::nullopt;
    int64_t divisor = 1;
    const auto division = normalize_floor_ ? As<FloorDiv>(coordinate) : nullptr;
    if (division) {
      const auto value = SignedLiteral(division->right_, dtype);
      if (!value || *value <= 0 || GetScalarDtype(division->left_) != dtype) return std::nullopt;
      divisor = *value;
      coordinate = division->left_;
    }
    auto* term = Lookup(coordinate, incumbent, false);
    if (!term) return std::nullopt;
    if (collect) {
      // A floor quotient can change the predicate at either edge of the
      // entire bucket. Check each open interval and both of its boundaries.
      SampleAround(*term, __int128{divisor} * *bound);
      if (division) SampleAround(*term, __int128{divisor} * (__int128{*bound} + 1));
    }
    const auto quotient = term->value / divisor - (term->value % divisor < 0 ? 1 : 0);
    const auto left = reversed ? *bound : quotient;
    const auto right = reversed ? quotient : *bound;
    if (As<Eq>(binary)) return left == right;
    if (As<Ne>(binary)) return left != right;
    if (As<Lt>(binary)) return left < right;
    if (As<Le>(binary)) return left <= right;
    if (As<Gt>(binary)) return left > right;
    if (As<Ge>(binary)) return left >= right;
    return std::nullopt;
  }

  std::optional<bool> Predicate(const ExprPtr& expression, bool incumbent, bool collect, size_t depth = 0) {
    if (!Spend() || depth == 32 || GetScalarDtype(expression) != DataType::BOOL) return std::nullopt;
    if (const auto value = As<ConstBool>(expression)) return value->value_;
    if (const auto negate = As<Not>(expression)) {
      const auto value = Predicate(negate->operand_, incumbent, collect, depth + 1);
      return value ? std::make_optional(!*value) : std::nullopt;
    }
    if (const auto binary = As<BinaryExpr>(expression)) {
      if (As<And>(binary) || As<Or>(binary)) {
        const auto left = Predicate(binary->left_, incumbent, collect, depth + 1);
        const auto right = Predicate(binary->right_, incumbent, collect, depth + 1);
        if (!left || !right) return std::nullopt;
        return As<And>(binary) ? *left && *right : *left || *right;
      }
      if (const auto comparison = Compare(binary, incumbent, collect)) return comparison;
    }
    auto* term = Lookup(expression, incumbent, true);
    return term ? std::make_optional(term->value != 0) : std::nullopt;
  }
};

using PhaseAliases = std::map<const Var*, VarPtr>;

bool IsPureIndexCoordinate(const ExprPtr& value, size_t& budget, size_t depth = 0) {
  if (!budget || depth == 32 || CoordinateType(value) != DataType::INDEX) {
    return false;
  }
  --budget;
  if (As<ConstInt>(value) || As<Var>(value)) {
    return true;
  }
  const auto binary = As<BinaryExpr>(value);
  return TypedCoordinateBinary(binary, DataType::INDEX) &&
         IsPureIndexCoordinate(binary->left_, budget, depth + 1) &&
         IsPureIndexCoordinate(binary->right_, budget, depth + 1);
}

class PhaseAliasReferences final : public IRMutator {
 public:
  explicit PhaseAliasReferences(const PhaseAliases& aliases) {
    for (const auto& [variable, canonical] : aliases) {
      var_remap_.emplace(variable, canonical);
    }
  }
};

// Specialize a bounded visit to its original coordinate. Pair local
// definitions by lexical definition, keeping unrelated captures distinct.
class FixedVisit : public IRMutator {
 public:
  using SafeCoordinate = std::function<bool(const ExprPtr&)>;

  FixedVisit(const VarPtr& iv, int64_t coordinate, std::vector<VarPtr>& definitions, size_t& next,
             size_t& remaining, const SafeCoordinate& safe_coordinate,
             const PhaseAliases& aliases = {})
      : definitions_(definitions), next_(next), remaining_(remaining), safe_coordinate_(safe_coordinate) {
    for (const auto& [variable, canonical] : aliases) {
      var_remap_.emplace(variable, canonical);
    }
    var_remap_[iv.get()] = std::make_shared<ConstInt>(coordinate, DataType::INDEX, iv->span_);
  }

  StmtPtr VisitStmt(const StmtPtr& stmt) override {
    Spend();
    CHECK(As<SeqStmts>(stmt) || As<IfStmt>(stmt) || As<AssignStmt>(stmt) || As<EvalStmt>(stmt))
        << "Loop phase replay needs innermost visit statements";
    return IRMutator::VisitStmt(stmt);
  }

 protected:
  StmtPtr VisitStmt_(const SeqStmtsPtr& seq) override {
    std::vector<StmtPtr> output;
    for (const auto& child : seq->stmts_) output.push_back(VisitStmt(child));
    return SeqStmts::Flatten(std::move(output), seq->span_);
  }

  ExprPtr VisitBinaryExpr_(const BinaryExprPtr& expr) override {
    Spend();
    const auto value = IRMutator::VisitBinaryExpr_(expr);
    const auto binary = As<BinaryExpr>(value);
    const auto literal = [](const ExprPtr& operand) {
      return As<ConstBool>(operand) ||
             (As<ConstInt>(operand) && arith::TryEvaluateIntConstant(operand).has_value());
    };
    if (!binary || !IsCommandCoordinateBinary(binary) || !literal(binary->left_) || !literal(binary->right_))
      return value;
    if (const auto type = As<ScalarType>(value->GetType());
        type && (type->dtype_ == DataType::INDEX || type->dtype_.IsInt())) {
      const auto checked = arith::TryEvaluateIntConstant(value);
      return checked ? std::make_shared<ConstInt>(*checked, type->dtype_, value->span_) : value;
    }
    const auto checked = arith::TryConstFold(value);
    return checked ? checked : value;
  }

  ExprPtr VisitUnaryExpr_(const UnaryExprPtr& expr) override {
    Spend();
    const auto value = IRMutator::VisitUnaryExpr_(expr);
    const auto negate = As<Not>(value);
    if (!negate || !As<ConstBool>(negate->operand_)) return value;
    const auto checked = arith::TryConstFold(negate);
    return checked ? checked : value;
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& assignment) override {
    const auto value = VisitExpr(assignment->value_);
    // Remove only pure, defined INDEX computations from the comparison.
    // The emitted visits retain their original assignments. Substituting here
    // preserves the expression at each use, so neither the ordinal nor any
    // payload or command operand is inferred from the assignment's position.
    const bool redundant_coordinate = CoordinateType(assignment->var_) == DataType::INDEX &&
                                      IsPureIndexCoordinate(value, remaining_) && safe_coordinate_(value);
    if (As<ConstInt>(value) || As<ConstBool>(value) || redundant_coordinate) {
      var_remap_[assignment->var_.get()] = value;
      return Empty(assignment->span_);
    }
    const auto type = RemapTypeViaVisitor(assignment->var_->GetType());
    if (next_ == definitions_.size())
      definitions_.push_back(std::make_shared<Var>("sync_tape_definition", type, assignment->span_));
    const auto& canonical = definitions_.at(next_++);
    CHECK(structural_equal(type, canonical->GetType())) << "Loop phase changed a local definition type";
    var_remap_[assignment->var_.get()] = canonical;
    return std::make_shared<AssignStmt>(canonical, value, assignment->span_);
  }

  StmtPtr VisitStmt_(const IfStmtPtr& branch) override {
    CHECK(branch->return_vars_.empty()) << "Loop phase replay needs an uncarried branch";
    const auto condition = VisitExpr(branch->condition_);
    const auto incoming = var_remap_;
    if (const auto known = As<ConstBool>(condition)) {
      const auto arm = known->value_       ? VisitStmt(branch->then_body_->stmts_)
                       : branch->HasElse() ? VisitStmt(branch->else_body_->stmts_)
                                           : Empty(branch->span_);
      var_remap_ = incoming;
      return arm;
    }
    const auto yes = VisitControlFlowBody(branch->then_body_);
    var_remap_ = incoming;
    const auto no = VisitControlFlowBody(branch->else_body_);
    var_remap_ = incoming;
    return std::make_shared<IfStmt>(condition, yes, no, std::vector<VarPtr>{}, branch->span_);
  }

 private:
  std::vector<VarPtr>& definitions_;
  size_t& next_;
  size_t& remaining_;
  const SafeCoordinate& safe_coordinate_;

  void Spend() {
    CHECK(remaining_) << "Loop phase tape exceeded its expanded proof budget";
    --remaining_;
  }

  static StmtPtr Empty(const Span& span) { return std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, span); }
};

std::optional<LiteralIndexLoop> FixedLoop(const ForStmtPtr& loop) {
  if (!loop || !loop->iter_args_.empty() || !loop->return_vars_.empty() || !loop->attrs_.empty() ||
      loop->hardware_loop_policy_ != HardwareLoopPolicy::Auto)
    return std::nullopt;
  return LiteralIndexLoop::From(loop.get(), kTapeBudget);
}

class FinalEncodingProof {
 public:
  FinalEncodingProof(const FunctionPtr& owner, const FunctionPtr& candidate, const std::string& target,
                     const SyncParameterBounds& parameters, const std::vector<SyncEventMerge>& merges,
                     const SyncNativeReservations& reservations,
                     std::optional<std::pair<int64_t, int64_t>> blocks, bool allow_loop_phases)
      : owner_(owner),
        candidate_(candidate),
        target_(target),
        execution_(backend::RequireLocalSyncExecutionContract(target)),
        parameters_(parameters),
        reservations_(reservations),
        blocks_(blocks),
        allow_loop_phases_(allow_loop_phases) {
    for (const auto& [from, to, keep, replace] : merges) ids_.emplace(std::make_tuple(from, to, replace), keep);
  }

  bool Body(const StmtPtr& incumbent, const StmtPtr& candidate, size_t depth = 0) {
    if (!remaining_ || depth == 64) return false;
    if (ids_.empty() && phase_aliases_.empty() && incumbent == candidate) return true;
    const auto old = transform_utils::FlattenToStmts(incumbent);
    const auto now = transform_utils::FlattenToStmts(candidate);
    size_t i = 0, j = 0;
    while (i < old.size() || j < now.size()) {
      std::vector<StmtPtr> before, after;
      while (i < old.size() && IsCommandTree(old[i], 0)) before.push_back(old[i++]);
      while (j < now.size() && IsCommandTree(now[j], 0)) {
        after.push_back(Canonical(now[j++]));
      }
      if (!VerifyGap(before, after)) {
        if (allow_loop_phases_) {
          LOG_DEBUG << "Loop phase proof for " << owner_->name_ << " failed command gap at depth "
                    << depth << " after source/candidate statements " << i << '/' << j;
          if (phase_source_cut_) {
            LOG_DEBUG << "Original commands: " << PythonPrint(SeqStmts::Flatten(before, incumbent->span_), "pl", true)
                      << "\nCandidate commands: " << PythonPrint(SeqStmts::Flatten(after, candidate->span_), "pl", true);
          }
        }
        return false;
      }
      if (i == old.size() || j == now.size()) return i == old.size() && j == now.size();
      const auto old_loop = As<ForStmt>(old[i]), new_loop = As<ForStmt>(now[j]);
      if (allow_loop_phases_ && old_loop && new_loop && old_loop->loop_var_ != new_loop->loop_var_) {
        if (!LoopPhases(old_loop, now, j)) return false;
        ++i;
        continue;
      }
      if (!Landmark(old[i], now[j], depth + 1)) {
        if (allow_loop_phases_) {
          LOG_DEBUG << "Loop phase proof for " << owner_->name_ << " failed landmark at depth "
                    << depth << " at source/candidate statements " << i << '/' << j
                    << " (kinds " << static_cast<int>(old[i]->GetKind()) << '/'
                    << static_cast<int>(now[j]->GetKind()) << ')';
          if (As<AssignStmt>(old[i]) && As<AssignStmt>(now[j])) {
            LOG_DEBUG << PythonPrint(old[i], "pl", true) << " vs " << PythonPrint(now[j], "pl", true);
          }
        }
        return false;
      }
      ++i;
      ++j;
    }
    return true;
  }

 private:
  const FunctionPtr& owner_;
  const FunctionPtr& candidate_;
  const std::string& target_;
  const backend::LocalSyncExecutionContract& execution_;
  const SyncParameterBounds& parameters_;
  const SyncNativeReservations& reservations_;
  const std::optional<std::pair<int64_t, int64_t>> blocks_;
  bool allow_loop_phases_;
  bool verified_phase_bindings_ = false;
  const Stmt* phase_source_cut_ = nullptr;
  std::optional<SyncControlRangeProver> ranges_;
  size_t range_queries_ = 64;
  size_t remaining_ = 65536;
  std::map<std::tuple<PipeType, PipeType, int>, int> ids_;
  std::map<SyncDirection, std::vector<int>> eligible_;
  PhaseAliases phase_aliases_;
  std::vector<const Var*> phase_alias_scope_;
  // Visit expansion creates temporary statements. Keep classified keys alive
  // until replay finishes so an address cannot acquire an old classification.
  std::map<StmtPtr, bool> command_trees_;

  bool Spend() {
    if (!remaining_) return false;
    --remaining_;
    return true;
  }

  StmtPtr Canonical(const StmtPtr& statement) const {
    return phase_aliases_.empty() ? statement : PhaseAliasReferences(phase_aliases_).VisitStmt(statement);
  }

  ExprPtr Canonical(const ExprPtr& expression) const {
    return phase_aliases_.empty() ? expression : PhaseAliasReferences(phase_aliases_).VisitExpr(expression);
  }

  bool ScopedBody(const StmtPtr& incumbent, const StmtPtr& candidate, size_t depth) {
    const size_t scope_start = phase_alias_scope_.size();
    const bool matches = Body(incumbent, candidate, depth);
    while (phase_alias_scope_.size() > scope_start) {
      phase_aliases_.erase(phase_alias_scope_.back());
      phase_alias_scope_.pop_back();
    }
    return matches;
  }

  void VerifyPhaseBindings() {
    if (!verified_phase_bindings_) {
      verify_structural_bindings(owner_);
      verify_structural_bindings(candidate_);
      verified_phase_bindings_ = true;
    }
  }

  bool RangeProvesCoordinate(const Stmt* cut, const ExprPtr& value) {
    if (!range_queries_) {
      return false;
    }
    --range_queries_;
    if (!ranges_) {
      ranges_.emplace(owner_, parameters_, blocks_);
    }
    return ranges_->LookupAtCut(cut, value).has_value();
  }

  bool PairCoordinateDefinitions(const AssignStmtPtr& before, const AssignStmtPtr& after) {
    if (!allow_loop_phases_ || !ids_.empty() || CoordinateType(before->var_) != DataType::INDEX ||
        CoordinateType(after->var_) != DataType::INDEX ||
        !IsPureIndexCoordinate(before->value_, remaining_) ||
        !structural_equal(before->value_, Canonical(after->value_)) ||
        !RangeProvesCoordinate(before.get(), before->value_)) {
      return false;
    }
    // Only definitions at the same original cut can bind an alias. Check the
    // complete lexical owners before comparing any downstream use under it.
    VerifyPhaseBindings();
    // Aliases map candidate references directly to incumbent references.
    // Never create chains across the two original SSA identity domains.
    if (phase_aliases_.count(before->var_.get()) ||
        std::any_of(phase_aliases_.begin(), phase_aliases_.end(),
                    [&](const auto& alias) { return alias.second == after->var_; }) ||
        !phase_aliases_.emplace(after->var_.get(), before->var_).second) {
      return false;
    }
    phase_alias_scope_.push_back(after->var_.get());
    return true;
  }

  bool LoopPhases(const ForStmtPtr& incumbent, const std::vector<StmtPtr>& candidate, size_t& position) {
    const auto source = FixedLoop(incumbent);
    if (!source || !ids_.empty()) {
      LOG_DEBUG << "Loop phase proof for " << owner_->name_ << " declined original loop header "
                << incumbent->loop_var_->name_hint_;
      return false;
    }
    std::multimap<uint64_t, std::pair<ExprPtr, bool>> checked_coordinates;
    const FixedVisit::SafeCoordinate safe_coordinate = [&](const ExprPtr& value) {
      if (As<ConstInt>(value)) {
        return true;
      }
      const auto hash = structural_hash(value);
      const auto [first, last] = checked_coordinates.equal_range(hash);
      for (auto it = first; it != last; ++it) {
        if (structural_equal(it->second.first, value)) {
          return it->second.second;
        }
      }
      // FixedVisit substituted the original induction literals and dominating
      // aliases. The remaining operands must be defined at original entry and
      // every operation must fit in its declared machine width.
      const bool safe = RangeProvesCoordinate(incumbent.get(), value);
      if (safe) {
        VerifyPhaseBindings();
      }
      checked_coordinates.emplace(hash, std::make_pair(value, safe));
      return safe;
    };
    int64_t visit = 0;
    while (visit < source->count) {
      if (position == candidate.size()) return false;
      const auto phase = As<ForStmt>(candidate[position++]);
      const auto range = FixedLoop(phase);
      const auto start = __int128(source->start) + __int128(visit) * source->step;
      if (!range || range->start != start || range->step % source->step != 0) {
        LOG_DEBUG << "Loop phase proof for " << owner_->name_ << " declined candidate header at visit "
                  << visit << " in " << incumbent->loop_var_->name_hint_;
        return false;
      }
      const auto period = range->step / source->step;
      if (period > 4 || __int128(period) * range->count > source->count - visit) return false;
      for (int64_t group = 0; group < range->count; ++group) {
        std::vector<VarPtr> definitions;
        std::vector<StmtPtr> expected;
        size_t next = 0;
        for (int64_t residue = 0; residue < period; ++residue, ++visit) {
          const auto coordinate =
              static_cast<int64_t>(__int128(source->start) + __int128(visit) * source->step);
          expected.push_back(FixedVisit(incumbent->loop_var_, coordinate, definitions, next, remaining_, safe_coordinate)
                                 .VisitStmt(incumbent->body_->stmts_));
        }
        const auto group_start = static_cast<int64_t>(start + __int128(group) * range->step);
        const auto expected_definitions = definitions.size();
        next = 0;
        const auto observed = FixedVisit(phase->loop_var_, group_start, definitions, next, remaining_, safe_coordinate)
                                  .VisitStmt(phase->body_->stmts_);
        if (next != expected_definitions) {
          LOG_DEBUG << "Fixed phase replay of " << owner_->name_ << '/' << incumbent->loop_var_->name_hint_
                    << " differed at local definitions for visit starting at " << group_start
                    << " (expected " << expected_definitions << ", observed " << next
                    << ", coordinate queries left " << range_queries_ << ')';
          return false;
        }
        // Expanded visit statements are synthetic and have no range index
        // entries. Their residual coordinates refer to values dominating the
        // original loop entry. Use that conservative cut for range premises.
        const auto saved_cut = std::exchange(phase_source_cut_, incumbent.get());
        const bool matches = Body(SeqStmts::Flatten(std::move(expected), incumbent->span_), observed);
        phase_source_cut_ = saved_cut;
        if (!matches) {
          LOG_DEBUG << "Fixed phase replay of " << owner_->name_ << '/' << incumbent->loop_var_->name_hint_
                    << " differed at a payload or command cut for visit starting at " << group_start;
          return false;
        }
      }
    }
    return true;
  }

  bool Classify(const StmtPtr& stmt, size_t depth) {
    if (const auto seq = As<SeqStmts>(stmt)) {
      return std::all_of(seq->stmts_.begin(), seq->stmts_.end(),
                         [&](const auto& child) { return IsCommandTree(child, depth + 1); });
    }
    if (const auto branch = As<IfStmt>(stmt)) {
      return branch->return_vars_.empty() && IsCommandTree(branch->then_body_->stmts_, depth + 1) &&
             (!branch->HasElse() || IsCommandTree(branch->else_body_->stmts_, depth + 1));
    }
    const auto eval = As<EvalStmt>(stmt);
    return eval && ReadPhysicalSyncStep(eval->expr_, owner_->func_type_, execution_).has_value();
  }

  bool IsCommandTree(const StmtPtr& stmt, size_t depth) {
    if (!stmt || depth == 64 || !Spend()) return false;
    const auto [entry, first] = command_trees_.try_emplace(stmt, false);
    if (first) entry->second = Classify(stmt, depth);
    return entry->second;
  }

  bool Landmark(const StmtPtr& before, const StmtPtr& after, size_t depth) {
    if (!Spend()) return false;
    if (const auto loop = As<ForStmt>(before)) {
      const auto now = As<ForStmt>(after);
      if (!now || loop->loop_var_ != now->loop_var_ || loop->iter_args_ != now->iter_args_ ||
          loop->return_vars_ != now->return_vars_) return false;
      auto envelope = MutableCopy(now);
      envelope->body_ = loop->body_;
      envelope->start_ = Canonical(now->start_);
      envelope->stop_ = Canonical(now->stop_);
      envelope->step_ = Canonical(now->step_);
      return structural_equal(loop, envelope) && loop->body_->yield_values_ == now->body_->yield_values_ &&
             ScopedBody(loop->body_->stmts_, now->body_->stmts_, depth);
    }
    if (const auto branch = As<IfStmt>(before)) {
      const auto now = As<IfStmt>(after);
      return now && branch->return_vars_ == now->return_vars_ &&
             branch->then_body_->yield_values_ == now->then_body_->yield_values_ &&
             branch->else_body_->yield_values_ == now->else_body_->yield_values_ &&
             branch->HasElse() == now->HasElse() && structural_equal(branch->condition_, Canonical(now->condition_)) &&
             ScopedBody(branch->then_body_->stmts_, now->then_body_->stmts_, depth) &&
             (!branch->HasElse() || ScopedBody(branch->else_body_->stmts_, now->else_body_->stmts_, depth));
    }
    if (const auto assignment = As<AssignStmt>(before)) {
      const auto now = As<AssignStmt>(after);
      if (!now) {
        return false;
      }
      if (assignment->var_ != now->var_) {
        return PairCoordinateDefinitions(assignment, now);
      }
    }
    // Other control nodes are outside this certificate. Identity preserves
    // them only when no recolor has been requested under that opaque cut.
    return (As<AssignStmt>(before) || As<EvalStmt>(before) || As<ReturnStmt>(before) ||
            (ids_.empty() && before == after)) && structural_equal(before, Canonical(after));
  }

  bool ReadGap(const StmtPtr& stmt, CommandGapProof& proof, bool incumbent, bool collect,
               std::vector<replay::Step>& commands) {
    if (!Spend()) return false;
    if (const auto seq = As<SeqStmts>(stmt)) return ReadGap(seq->stmts_, proof, incumbent, collect, commands);
    if (const auto branch = As<IfStmt>(stmt)) {
      if (collect) {
        return proof.Add(branch->condition_, incumbent) &&
               ReadGap(branch->then_body_->stmts_, proof, incumbent, true, commands) &&
               (!branch->HasElse() || ReadGap(branch->else_body_->stmts_, proof, incumbent, true, commands));
      }
      const auto taken = proof.Value(branch->condition_);
      return taken && (*taken ? ReadGap(branch->then_body_->stmts_, proof, incumbent, false, commands)
                              : !branch->HasElse() ||
                                    ReadGap(branch->else_body_->stmts_, proof, incumbent, false, commands));
    }
    const auto eval = As<EvalStmt>(stmt);
    auto command = eval ? ReadPhysicalSyncStep(eval->expr_, owner_->func_type_, execution_) : std::nullopt;
    if (!command) return false;
    if (command->kind != replay::StepKind::Barrier) {
      const auto [from, to] = command->direction;
      if (incumbent) {
        const auto mapped = ids_.find({from, to, command->id});
        if (mapped != ids_.end()) command->id = mapped->second;
      }
      const auto [pool, first] = eligible_.try_emplace(command->direction);
      if (first) pool->second = SyncEligibleIds(owner_, target_, command->direction, std::nullopt, reservations_);
      if (std::find(pool->second.begin(), pool->second.end(), command->id) == pool->second.end()) return false;
    }
    if (!collect) commands.push_back(*command);
    return true;
  }

  bool ReadGap(const std::vector<StmtPtr>& statements, CommandGapProof& proof, bool incumbent, bool collect,
               std::vector<replay::Step>& commands) {
    return std::all_of(statements.begin(), statements.end(),
                       [&](const auto& stmt) { return ReadGap(stmt, proof, incumbent, collect, commands); });
  }

  bool SameGuardAtCut(const ExprPtr& before, const ExprPtr& after, size_t depth = 0) {
    if (!Spend() || depth == 32) return false;
    if (before == after) return true;
    if (const auto old = As<Not>(before)) {
      const auto now = As<Not>(after);
      return now && SameGuardAtCut(old->operand_, now->operand_, depth + 1);
    }
    if (As<And>(before) || As<Or>(before)) {
      if (before->GetKind() != after->GetKind()) return false;
      const auto old = As<BinaryExpr>(before), now = As<BinaryExpr>(after);
      return SameGuardAtCut(old->left_, now->left_, depth + 1) &&
             SameGuardAtCut(old->right_, now->right_, depth + 1);
    }
    const auto old = As<BinaryExpr>(before), now = As<BinaryExpr>(after);
    if (!old || !now || (!As<Lt>(after) && !As<Ge>(after)) || !As<ConstInt>(now->right_)) return false;
    auto division = As<FloorDiv>(old->left_);
    if (!division) division = As<FloorDiv>(old->right_);
    if (!division || division->left_ != now->left_) return false;
    // The same dividend is still evaluated at precisely the original cut,
    // under the same short-circuit prefix. No speculation of its arithmetic.
    CommandGapProof proof(owner_, parameters_, remaining_, [](const ExprPtr&) { return std::nullopt; },
                          /*normalize_floor=*/true, division->left_);
    return proof.Add(before, true) && proof.Add(after, false) && proof.CheckCases([&] {
      const auto left = proof.Value(before), right = proof.Value(after);
      return left && right && *left == *right;
    });
  }

  bool SameCommandsAtCut(const StmtPtr& before, const StmtPtr& after, size_t depth = 0) {
    if (!Spend() || depth == 32) return false;
    if (before == after) return true;
    if (const auto old = As<SeqStmts>(before)) {
      const auto now = As<SeqStmts>(after);
      return now && std::equal(old->stmts_.begin(), old->stmts_.end(), now->stmts_.begin(), now->stmts_.end(),
                               [&](const auto& a, const auto& b) { return SameCommandsAtCut(a, b, depth + 1); });
    }
    const auto old = As<IfStmt>(before), now = As<IfStmt>(after);
    return old && now && old->return_vars_.empty() && now->return_vars_.empty() &&
           old->HasElse() == now->HasElse() && SameGuardAtCut(old->condition_, now->condition_) &&
           SameCommandsAtCut(old->then_body_->stmts_, now->then_body_->stmts_, depth + 1) &&
           (!old->HasElse() ||
            SameCommandsAtCut(old->else_body_->stmts_, now->else_body_->stmts_, depth + 1));
  }

  bool VerifyGap(const std::vector<StmtPtr>& before, const std::vector<StmtPtr>& after) {
    if (ids_.empty() &&
        std::equal(before.begin(), before.end(), after.begin(), after.end(),
                   [&](const auto& a, const auto& b) { return SameCommandsAtCut(a, b); })) return true;
    CommandGapProof proof(owner_, parameters_, remaining_, [&](const ExprPtr& expression) {
      if (before.empty() || !range_queries_) return std::optional<SymbolicIntRange>{};
      --range_queries_;
      if (!ranges_) ranges_.emplace(owner_, parameters_, blocks_);
      const auto* original_cut = phase_source_cut_ ? phase_source_cut_ : before.front().get();
      return ranges_->LookupAtCut(original_cut, expression);
    }, /*normalize_floor=*/ids_.empty());
    std::vector<replay::Step> old, now;
    if (!ReadGap(before, proof, true, true, old) || !ReadGap(after, proof, false, true, now)) return false;
    return proof.CheckCases([&] {
      old.clear();
      now.clear();
      return ReadGap(before, proof, true, false, old) && ReadGap(after, proof, false, false, now) &&
             std::equal(old.begin(), old.end(), now.begin(), now.end(), [](const auto& a, const auto& b) {
               return a.kind == b.kind && a.direction == b.direction && a.id == b.id;
             });
    });
  }
};

}  // namespace

bool VerifyFixedScheduleEncoding(const FunctionPtr& incumbent, const FunctionPtr& candidate,
                                 const std::string& target, const SyncParameterBounds& parameters,
                                 const std::vector<SyncEventMerge>& merges,
                                 const SyncNativeReservations& reservations,
                                 std::optional<std::pair<int64_t, int64_t>> blocks, bool allow_loop_phases) {
  if (!incumbent || !candidate || incumbent->params_ != candidate->params_ ||
      incumbent->param_directions_ != candidate->param_directions_ ||
      incumbent->func_type_ != candidate->func_type_) {
    return false;
  }
  try {
    return FinalEncodingProof(incumbent, candidate, target, parameters, merges, reservations, blocks,
                              allow_loop_phases)
        .Body(incumbent->body_, candidate->body_);
  } catch (const pypto::ValueError& error) {
    LOG_DEBUG << "Fixed schedule replay of " << incumbent->name_ << " declined: " << error.what();
    return false;
  } catch (const pypto::TypeError& error) {
    LOG_DEBUG << "Fixed schedule replay of " << incumbent->name_ << " declined: " << error.what();
    return false;
  }
}

}  // namespace physical

FunctionPtr FoldVerifiedSyncBranches(const FunctionPtr& function, const std::string& target,
                                     PhysicalSyncRealization* work, const SyncParameterBounds& parameters,
                                     std::optional<std::pair<int64_t, int64_t>> blocks,
                                     const SyncNativeReservations& reservations, bool incumbent_already_encoded) {
  const auto incumbent = incumbent_already_encoded
                             ? function : FoldEquivalentSyncBranches(function, target, work, /*final_encoding=*/true);
  PhysicalSyncRealization encoding;
  auto candidate = FoldEquivalentSyncBranches(incumbent, target, &encoding, /*final_encoding=*/true,
                                               false, nullptr, {}, /*signed_floor_only=*/true);
  if (work) {
    work->control_statement_visits += encoding.control_statement_visits;
    work->control_expression_visits += encoding.control_expression_visits;
  }
  if (candidate == incumbent) return incumbent;
  auto unavailable = reservations;
  if (work) {
    for (const auto& [from, to, id] : work->native_reserved_ids) unavailable[{from, to}].insert(id);
  }
  if (!physical::VerifyFixedScheduleEncoding(incumbent, candidate, target, parameters, {}, unavailable, blocks)) {
    return incumbent;
  }
  if (work) work->simplified_guard_sites += encoding.simplified_guard_sites;
  return candidate;
}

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
  const auto& execution = backend::RequireLocalSyncExecutionContract(resources.target);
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
          !execution.is_local_pipe(resources.core, from) || !execution.is_local_pipe(resources.core, to) ||
          step.kind == replay::StepKind::Payload) {
        return false;
      }
      if (step.kind == replay::StepKind::Barrier) {
        if (from != to || step.id != 0 || !execution.local_barrier_op ||
            !execution.local_barrier_op(resources.core, from)) return false;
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
  const auto resources =
      RebindFlatPhysicalSyncPlan(protocol.Tokens(), target, serialization::Serialize(saved));
  CHECK(resources.handoffs.empty() && resources.barriers.empty())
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
  return FoldVerifiedSyncBranches(InstallRecipes(recipes).VisitFunction(protocol.Input().owner), target,
                                  nullptr, protocol.Input().parameter_bounds, protocol.Input().block_bounds,
                                  resources.resources.reservations);
}

}  // namespace pypto::ir::sync
