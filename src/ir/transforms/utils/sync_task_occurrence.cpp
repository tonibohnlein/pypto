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

#include "src/ir/transforms/utils/sync_task_occurrence.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/ir/kind_traits.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/transform_utils.h"

namespace pypto::ir::sync {
namespace {

std::optional<int64_t> SignedLiteral(const ExprPtr& expr) {
  const auto literal = As<ConstInt>(expr);
  if (!literal) {
    return std::nullopt;
  }
  const auto type = As<ScalarType>(literal->GetType());
  if (!type || (!type->dtype_.IsSignedInt() && type->dtype_ != DataType::INDEX)) {
    return std::nullopt;
  }
  const auto width = type->dtype_.GetBit();
  if (width >= std::numeric_limits<int64_t>::digits + 1) {
    return literal->value_;
  }
  const auto limit = int64_t{1} << (width - 1);
  return literal->value_ >= -limit && literal->value_ < limit ? std::optional{literal->value_} : std::nullopt;
}

}  // namespace

std::optional<int64_t> TaskOccurrenceTripCount(const ForStmtPtr& loop) {
  if (!SignedLiteral(loop->start_) || !SignedLiteral(loop->stop_) || !SignedLiteral(loop->step_)) {
    return std::nullopt;
  }
  return transform_utils::EvalConstTripCount(loop);
}

namespace {

// Check a universal occurrence relation by nondeterministically watching one
// source visit. Each binding records whether using it as a dependency orders
// the consumer after that particular visit. Distinct executions of the same
// statement need not carry the same mark. The state is finite once scalar
// coordinates are widened, so reaching a loop-head state again closes the
// recurrence without guessing a distance or merging the first and later visit.
// A2/A3 TensorMap executor invalidates ENTIRE_DATA_CACHE when picking up
// each dispatch payload, before the early-dispatch doorbell. A dependency
// may suffice for execution and still permit an invalidate too early. A
// non-early producer blocks speculative pickup (or is already completed);
// a transitive path can preserve an already-proved pickup boundary.
enum class Wait { None, BeforeExecute, BeforePickup };
constexpr size_t kMaxStates = 48;
constexpr size_t kMaxDepth = 96;
constexpr size_t kMaxBindingNodes = 64;
constexpr int64_t kMaxExactTrips = 16;
constexpr int64_t kMaxArraySlots = 64;

struct Binding {
  Wait wait = Wait::None;
  std::optional<int64_t> integer;
  const Var* array = nullptr;
  std::vector<Binding> tuple;
  size_t nodes = 1;
  // Codegen can name an outer array's backing through a scope-local SSA
  // alias even after the alias's whole-array dependency registration ends.
  bool array_wait_registered = false;

  bool operator==(const Binding& rhs) const {
    return std::tie(wait, integer, array, tuple, array_wait_registered) ==
           std::tie(rhs.wait, rhs.integer, rhs.array, rhs.tuple, rhs.array_wait_registered);
  }
  static Binding Task(Wait fact) { return {fact, {}, nullptr, {}}; }
};

struct State {
  bool watched = false;
  std::map<const Var*, Binding> bindings;
  std::map<const Var*, std::vector<Wait>> arrays;
  std::optional<std::vector<Binding>> yields;

  bool operator==(const State& rhs) const {
    return std::tie(watched, bindings, arrays, yields) ==
           std::tie(rhs.watched, rhs.bindings, rhs.arrays, rhs.yields);
  }
};
using States = std::vector<State>;

bool MayContainTaskArray(const TypePtr& type, size_t& remaining) {
  if (!remaining) {
    return true;
  }
  --remaining;
  if (const auto array = As<ArrayType>(type)) {
    return array->dtype_ == DataType::TASK_ID;
  }
  if (const auto tuple = As<TupleType>(type)) {
    return std::any_of(tuple->types_.begin(), tuple->types_.end(),
                       [&](const auto& item) { return MayContainTaskArray(item, remaining); });
  }
  return false;
}

bool IsTaskArray(const ExprPtr& expr) {
  const auto type = expr ? As<ArrayType>(expr->GetType()) : nullptr;
  return type && type->dtype_ == DataType::TASK_ID;
}

class OccurrenceProof {
 public:
  OccurrenceProof(const std::map<const Stmt*, TaskOccurrenceSite>& tasks, const TaskOccurrenceQuery& query,
                  size_t& work)
      : tasks_(tasks), query_(query), work_(work) {}

  std::string Run(const StmtPtr& body) {
    if (!IsEffectCut(query_.source) || !IsEffectCut(query_.sink)) {
      return "unmodeled task occurrence cut";
    }
    const auto source = tasks_.find(query_.source);
    const auto sink = tasks_.find(query_.sink);
    // Compiler-managed tables carry explicit scalar TaskIds. Project away
    // array-derived dependencies for this pair: ignoring a WAIT can only
    // weaken the ordering evidence. Array-backed predicates stay unknown.
    scalar_task_ids_ = source != tasks_.end() && sink != tasks_.end() &&
                      source->second.managed_table_dependency && sink->second.managed_table_dependency;
    Walk(body, {State{}}, 0);
    return failure_;
  }

 private:
  const std::map<const Stmt*, TaskOccurrenceSite>& tasks_;
  const TaskOccurrenceQuery& query_;
  size_t& work_;
  std::string failure_;
  bool in_parallel_collection_ = false;
  bool scalar_task_ids_ = false;

  static bool IsEffectCut(const Stmt* stmt) {
    return stmt &&
           (stmt->GetKind() == ObjectKind::AssignStmt || stmt->GetKind() == ObjectKind::EvalStmt ||
            stmt->GetKind() == ObjectKind::InlineStmt || stmt->GetKind() == ObjectKind::SimtLaunchStmt);
  }
  bool Spend(size_t depth);
  bool CanEvaluateYield(const ExprPtr& expr, size_t depth);
  void Add(States& states, State state);
  Binding Resolve(const ExprPtr& expr, const State& state, size_t depth = 0);
  Binding ArrayRead(const CallPtr& call, const State& state, size_t depth);
  Binding ArrayWrite(const VarPtr& lhs, const CallPtr& call, State& state);
  Wait Dependency(const ExprPtr& expr, const State& state);
  Wait Dependencies(const ExprPtr& expr, const State& state);
  void Bind(const VarPtr& lhs, const ExprPtr& rhs, State& state, const TaskOccurrenceSite* site,
            Wait incoming, bool watching);
  States Step(const StmtPtr& stmt, const VarPtr& lhs, const ExprPtr& rhs, State state);
  States Walk(const ControlFlowBodyPtr& body, States states, size_t depth);
  States Walk(const StmtPtr& stmt, States states, size_t depth);
  States WalkOne(const StmtPtr& stmt, State state, size_t depth);
  States Branch(const IfStmtPtr& branch, const State& entry, size_t depth);
  States Repeat(const ControlFlowBodyPtr& body, const std::vector<IterArgPtr>& args,
                const std::vector<VarPtr>& results, const ForStmtPtr& loop, const State& entry, size_t depth);
  void CheckSink(Wait incoming, const TaskOccurrenceSite* site);
};

bool OccurrenceProof::Spend(size_t depth) {
  if (!failure_.empty()) {
    return false;
  }
  if (work_ == 0 || depth >= kMaxDepth) {
    failure_ = "task occurrence proof work or expansion limit";
    return false;
  }
  --work_;
  return true;
}

void OccurrenceProof::Add(States& states, State state) {
  if (std::find(states.begin(), states.end(), state) != states.end()) {
    return;
  }
  if (states.size() >= kMaxStates) {
    failure_ = "task occurrence proof path-state limit";
    return;
  }
  states.push_back(std::move(state));
}

Binding OccurrenceProof::ArrayRead(const CallPtr& call, const State& state, size_t depth) {
  const auto array = Resolve(call->args_[0], state, depth + 1).array;
  const auto index = Resolve(call->args_[1], state, depth + 1).integer;
  const auto slots = state.arrays.find(array);
  if (!index || slots == state.arrays.end() || *index < 0 ||
      static_cast<uint64_t>(*index) >= slots->second.size()) {
    return {};
  }
  return Binding::Task(slots->second[static_cast<size_t>(*index)]);
}

static std::optional<int64_t> EvaluateBinary(const BinaryExprPtr& expr, int64_t lhs, int64_t rhs) {
  int64_t result = 0;
  if (As<Add>(expr) && !__builtin_add_overflow(lhs, rhs, &result)) {
    return result;
  }
  if (As<Sub>(expr) && !__builtin_sub_overflow(lhs, rhs, &result)) {
    return result;
  }
  if (As<Mul>(expr) && !__builtin_mul_overflow(lhs, rhs, &result)) {
    return result;
  }
  if (As<FloorMod>(expr) && rhs > 0 && lhs >= 0) {
    return lhs % rhs;
  }
  if (As<Eq>(expr)) {
    return lhs == rhs;
  }
  if (As<Ne>(expr)) {
    return lhs != rhs;
  }
  if (As<Lt>(expr)) {
    return lhs < rhs;
  }
  if (As<Le>(expr)) {
    return lhs <= rhs;
  }
  if (As<Gt>(expr)) {
    return lhs > rhs;
  }
  if (As<Ge>(expr)) {
    return lhs >= rhs;
  }
  return std::nullopt;
}

Binding OccurrenceProof::Resolve(const ExprPtr& expr, const State& state, size_t depth) {
  if (!expr || !Spend(depth)) {
    return {};
  }
  if (const auto var = AsVarLike(expr)) {
    const auto found = state.bindings.find(var.get());
    return found == state.bindings.end() ? Binding{} : found->second;
  }
  if (const auto literal = SignedLiteral(expr)) {
    return {Wait::None, literal, nullptr, {}};
  }
  if (const auto flag = As<ConstBool>(expr)) {
    return {Wait::None, flag->value_, nullptr, {}};
  }
  if (const auto project = As<TupleGetItemExpr>(expr)) {
    const auto tuple = Resolve(project->tuple_, state, depth + 1);
    const auto index = static_cast<size_t>(project->index_);
    return index < tuple.tuple.size() ? tuple.tuple[index] : Binding{};
  }
  if (const auto tuple = As<MakeTuple>(expr)) {
    Binding value;
    for (const auto& item : tuple->elements_) {
      auto element = Resolve(item, state, depth + 1);
      if (element.nodes > kMaxBindingNodes - value.nodes) {
        return {};
      }
      value.nodes += element.nodes;
      value.tuple.push_back(std::move(element));
    }
    return value;
  }
  if (const auto call = As<Call>(expr);
      IsOp(call, "array.get_element") && call->args_.size() == 2 && IsTaskArray(call->args_[0])) {
    return ArrayRead(call, state, depth);
  }
  if (const auto binary = As<BinaryExpr>(expr)) {
    const auto lhs = Resolve(binary->left_, state, depth + 1).integer;
    const auto rhs = Resolve(binary->right_, state, depth + 1).integer;
    const auto type = As<ScalarType>(binary->GetType());
    // Evaluate arithmetic only for index/int64 results. Narrower arithmetic
    // can overflow even when its C++ int64 calculation would fit.
    const auto known = lhs && rhs && type &&
                       (type->dtype_ == DataType::INDEX || type->dtype_ == DataType::INT64 ||
                        type->dtype_ == DataType::BOOL);
    return {Wait::None, known ? EvaluateBinary(binary, *lhs, *rhs) : std::nullopt, nullptr, {}};
  }
  return {};
}

Binding OccurrenceProof::ArrayWrite(const VarPtr& lhs, const CallPtr& call, State& state) {
  if (scalar_task_ids_) return {};
  if (IsOp(call, "array.create") && lhs) {
    const auto type = As<ArrayType>(lhs->GetType());
    const auto size = transform_utils::EvalConstInt(type->extent());
    if (size && *size > 0 && *size <= kMaxArraySlots) {
      // A still-live alias to a prior visit may name a different allocation.
      // In that case keep both generations unproved instead of conflating them.
      if (state.arrays.count(lhs.get())) {
        failure_ = "task-ID array allocation overlaps a prior generation";
        return {};
      }
      state.arrays[lhs.get()] = std::vector<Wait>(static_cast<size_t>(*size));
      Binding value;
      value.array = lhs.get();
      value.array_wait_registered = true;
      return value;
    }
  }
  if (!IsOp(call, "array.update_element") || call->args_.size() != 3) {
    return {};
  }
  if (in_parallel_collection_) {
    failure_ = "unsupported parallel task-ID array update";
    return {};
  }
  const auto value = Resolve(call->args_[0], state);
  const auto index = Resolve(call->args_[1], state).integer;
  const auto stored = Resolve(call->args_[2], state).wait;
  const auto slots = state.arrays.find(value.array);
  if (slots == state.arrays.end()) {
    // An unqualified alias can overwrite any of the tracked arrays.
    for (auto& [array, cells] : state.arrays) {
      std::fill(cells.begin(), cells.end(), Wait::None);
    }
  } else if (index && *index >= 0 && static_cast<uint64_t>(*index) < slots->second.size()) {
    slots->second[static_cast<size_t>(*index)] = stored;
  } else {
    // Unknown index may replace any cell. Retain only the common evidence.
    for (auto& cell : slots->second) {
      cell = std::min(cell, stored);
    }
  }
  return value;
}

Wait OccurrenceProof::Dependency(const ExprPtr& expr, const State& state) {
  const auto value = Resolve(expr, state);
  const auto slots = state.arrays.find(value.array);
  if (value.array_wait_registered && slots != state.arrays.end() && !slots->second.empty()) {
    return *std::max_element(slots->second.begin(), slots->second.end());
  }
  return value.wait;
}

Wait OccurrenceProof::Dependencies(const ExprPtr& expr, const State& state) {
  Wait incoming = Wait::None;
  if (!query_.runtime_wait_edges) {
    return incoming;
  }
  const auto collect = [&](const auto& deps) {
    for (const auto& dep : deps) {
      incoming = std::max(incoming, Dependency(dep, state));
    }
  };
  if (const auto submit = As<Submit>(expr)) {
    collect(submit->deps_);
  } else if (const auto call = As<Call>(expr)) {
    // Deliberately exclude compiler-derived edges, whose out-of-scope
    // bindings the orchestration emitter may discard.
    collect(call->GetAttr<std::vector<VarPtr>>(kAttrManualDepEdges));
  }
  return incoming;
}

void OccurrenceProof::Bind(const VarPtr& lhs, const ExprPtr& rhs, State& state,
                           const TaskOccurrenceSite* site, Wait incoming, bool watching) {
  if (!lhs) {
    return;
  }
  Binding value;
  if (site && site->submits) {
    const bool ordered = watching || incoming != Wait::None;
    // TensorMap propagates a producer's early-dispatch credit only after its
    // blocks have been published. A relay held until the watched writer
    // completes therefore cannot grant its successor early pickup before
    // that completion. A relay allowed to stage early has no such guarantee.
    const auto outgoing = !ordered                                                 ? Wait::None
                          : !site->early_resolve || incoming == Wait::BeforePickup ? Wait::BeforePickup
                                                                                   : Wait::BeforeExecute;
    if (const auto submit = As<Submit>(rhs)) {
      if (const auto tuple = As<TupleType>(submit->GetType());
          tuple && !tuple->types_.empty() && tuple->types_.size() < kMaxBindingNodes) {
        value.nodes += tuple->types_.size();
        value.tuple.resize(tuple->types_.size());
        value.tuple.back() = Binding::Task(outgoing);
      }
    } else if (IsOp(As<Call>(rhs), "system.task_dummy")) {
      value = Binding::Task(outgoing);
    }
  } else if (const auto call = As<Call>(rhs); call && IsTaskArray(lhs)) {
    value = ArrayWrite(lhs, call, state);
  } else {
    value = Resolve(rhs, state);
  }
  if (!(value == Binding{})) {
    state.bindings[lhs.get()] = std::move(value);
  }
}

void OccurrenceProof::CheckSink(Wait incoming, const TaskOccurrenceSite* site) {
  if (query_.needs_cache_visibility && !query_.runtime_wait_edges) {
    failure_ = "selected target/runtime has no PIPE_S cache visibility contract for authored task waits";
  } else if (!site || !site->submits || incoming == Wait::None || !query_.runtime_wait_edges) {
    failure_ = "no authored dependency from the earlier task occurrence";
  } else if (query_.needs_cache_visibility && (!query_.publishes_to_gm || incoming != Wait::BeforePickup)) {
    failure_ = "no A2/A3 TensorMap PIPE_S cache visibility contract for the predecessor";
  }
}

States OccurrenceProof::Step(const StmtPtr& stmt, const VarPtr& lhs, const ExprPtr& rhs, State state) {
  if (state.watched && stmt.get() == query_.renews_storage) {
    return {};
  }
  if (lhs && state.bindings.count(lhs.get())) {
    failure_ = "non-SSA assignment in task occurrence proof";
    return {};
  }
  const auto found = tasks_.find(stmt.get());
  const auto* task = found != tasks_.end() ? &found->second : nullptr;
  auto incoming = task ? Dependencies(rhs, state) : Wait::None;
  if (state.watched && stmt.get() == query_.sink) {
    if (query_.automatic_predecessor) {
      // TensorMap is an alternate edge only for a proved identical tracked
      // descriptor and non-early writer. It never supplies a reader-to-writer edge.
      incoming = Wait::BeforePickup;
    }
    CheckSink(incoming, task);
  }
  if (const auto call = As<Call>(rhs); IsOp(call, "array.update_element") && !lhs && !call->args_.empty() &&
                                       IsTaskArray(call->args_.front())) {
    ArrayWrite(AsVarLike(call->args_.front()), call, state);
  } else if (As<InlineStmt>(stmt) || As<SimtLaunchStmt>(stmt)) {
    for (auto& [var, value] : state.bindings) {
      value = {};
    }
    for (auto& [array, cells] : state.arrays) {
      std::fill(cells.begin(), cells.end(), Wait::None);
    }
  } else if (!task && rhs) {
    const auto call = transform_utils::AsCallOrSubmitView(rhs);
    size_t type_budget = kMaxBindingNodes;
    if (call && !IsOp(call, "array.get_element") && !IsOp(call, "array.update_element") &&
        std::any_of(call->args_.begin(), call->args_.end(),
                    [&](const auto& arg) { return MayContainTaskArray(arg->GetType(), type_budget); })) {
      for (auto& [array, cells] : state.arrays) {
        std::fill(cells.begin(), cells.end(), Wait::None);
      }
    }
  }
  States next;
  if (!state.watched && stmt.get() == query_.source) {
    auto watched = state;
    watched.watched = true;
    Bind(lhs, rhs, watched, task, incoming, true);
    next.push_back(std::move(watched));
  }
  Bind(lhs, rhs, state, task, incoming, false);
  next.push_back(std::move(state));
  return next;
}

static std::vector<Binding> BoundValues(const std::vector<VarPtr>& vars,
                                        const std::optional<std::vector<Binding>>& yields) {
  return yields && yields->size() == vars.size() ? *yields : std::vector<Binding>(vars.size());
}

static void BindValues(State& state, const std::vector<VarPtr>& vars, const std::vector<Binding>& values) {
  for (size_t i = 0; i < vars.size(); ++i) {
    if (values[i] == Binding{}) {
      state.bindings.erase(vars[i].get());
    } else {
      state.bindings[vars[i].get()] = values[i];
    }
  }
  state.yields.reset();
}

static void ForgetDeadHandles(Binding& value, const State& state) {
  if (value.array && !state.arrays.count(value.array)) {
    value.array = nullptr;
    value.array_wait_registered = false;
  }
  for (auto& element : value.tuple) {
    ForgetDeadHandles(element, state);
  }
}

static void ExitScope(State& state, const State& entry, bool preserve_backing_aliases = false) {
  // Forget both local cells and all handles to them before another visit.
  for (auto it = state.arrays.begin(); it != state.arrays.end();) {
    if (entry.arrays.count(it->first)) {
      ++it;
    } else {
      it = state.arrays.erase(it);
    }
  }
  for (auto it = state.bindings.begin(); it != state.bindings.end();) {
    if (entry.bindings.count(it->first)) {
      ForgetDeadHandles(it->second, state);
      ++it;
    } else if (preserve_backing_aliases && state.arrays.count(it->second.array)) {
      it->second.array_wait_registered = false;
      ++it;
    } else {
      it = state.bindings.erase(it);
    }
  }
  if (state.yields) {
    for (auto& value : *state.yields) {
      ForgetDeadHandles(value, state);
    }
  }
}

States OccurrenceProof::Branch(const IfStmtPtr& branch, const State& entry, size_t depth) {
  const auto condition = Resolve(branch->condition_, entry).integer;
  States joined;
  const auto arm = [&](const ControlFlowBodyPtr& body) {
    for (auto& state : Walk(body, {entry}, depth + 1)) {
      ExitScope(state, entry);
      BindValues(state, branch->return_vars_, BoundValues(branch->return_vars_, state.yields));
      Add(joined, std::move(state));
    }
  };
  if (!condition || *condition) {
    arm(branch->then_body_);
  }
  if (!condition || !*condition) {
    arm(branch->else_body_);
  }
  return joined;
}

struct TripPlan {
  bool exact = false;
  int64_t trips = 0;
  int64_t start = 0;
  int64_t step = 0;
};

static TripPlan SmallTripPlan(const ForStmtPtr& loop) {
  const auto trips = TaskOccurrenceTripCount(loop);
  if (!trips || *trips > kMaxExactTrips) {
    return {};
  }
  const auto start = *SignedLiteral(loop->start_);
  const auto step = *SignedLiteral(loop->step_);
  int64_t advance = 0;
  int64_t exit = 0;
  // The emitted int64 IV advances even on the last executing visit.
  if (__builtin_mul_overflow(*trips, step, &advance) || __builtin_add_overflow(start, advance, &exit)) {
    return {};
  }
  return {true, *trips, start, step};
}

States OccurrenceProof::Repeat(const ControlFlowBodyPtr& body, const std::vector<IterArgPtr>& args,
                               const std::vector<VarPtr>& results, const ForStmtPtr& loop, const State& entry,
                               size_t depth) {
  const std::vector<VarPtr> carries(args.begin(), args.end());
  std::vector<Binding> init;
  for (const auto& arg : args) {
    auto value = Resolve(arg->initValue_, entry);
    if (value.array && !value.array_wait_registered) {
      // The emitter can copy from this raw array name into a different
      // loop carry when no array binding is registered in the current scope.
      value = {};
    }
    init.push_back(std::move(value));
  }
  const auto trip = SmallTripPlan(loop);
  State first = entry;
  BindValues(first, carries, init);
  States heads{std::move(first)}, completed, seen;
  int64_t visit = 0;
  int64_t induction = trip.start;
  while (!heads.empty() && Spend(depth)) {
    States next;
    for (auto& state : heads) {
      if (!trip.exact) {
        if (std::find(seen.begin(), seen.end(), state) != seen.end()) {
          continue;
        }
        Add(seen, state);
      }
      const bool done = trip.exact && visit == trip.trips;
      if (done || !trip.exact) {
        auto end = state;
        std::vector<Binding> values;
        for (const auto& arg : carries) {
          values.push_back(Resolve(arg, end));
        }
        values.resize(results.size());
        ExitScope(end, entry);
        for (auto& value : values) {
          ForgetDeadHandles(value, end);
        }
        BindValues(end, results, values);
        Add(completed, std::move(end));
      }
      if (done) {
        continue;
      }
      if (trip.exact) {
        state.bindings[loop->loop_var_.get()].integer = induction;
      }
      // Loop body bindings are lexical. The yield is evaluated inside the
      // scope, then written simultaneously to the backedge carries.
      for (auto& back : Walk(body, {state}, depth + 1)) {
        auto values = BoundValues(carries, back.yields);
        for (size_t i = 0; i < carries.size(); ++i) {
          if (!trip.exact) {
            values[i].integer.reset();
          }
          const auto previous = Resolve(carries[i], state).array;
          if (IsTaskArray(carries[i]) && values[i].array != previous) {
            // Array rebinding can entail a codegen copy to the carry's
            // existing backing store. Keep no affected cell proof.
            for (auto& [array, cells] : back.arrays) {
              std::fill(cells.begin(), cells.end(), Wait::None);
            }
            values[i].array = nullptr;
            values[i].array_wait_registered = false;
          }
        }
        ExitScope(back, entry);
        for (auto& value : values) {
          ForgetDeadHandles(value, back);
        }
        BindValues(back, carries, values);
        Add(next, std::move(back));
      }
    }
    if (trip.exact && !next.empty()) {
      ++visit;
      induction += trip.step;
    }
    heads = std::move(next);
  }
  return completed;
}

States OccurrenceProof::WalkOne(const StmtPtr& stmt, State state, size_t depth) {
  if (const auto assign = As<AssignStmt>(stmt)) {
    return Step(stmt, assign->var_, assign->value_, std::move(state));
  }
  if (const auto eval = As<EvalStmt>(stmt)) {
    return Step(stmt, nullptr, eval->expr_, std::move(state));
  }
  if (const auto branch = As<IfStmt>(stmt)) {
    return Branch(branch, state, depth);
  }
  if (const auto loop = As<ForStmt>(stmt)) {
    const bool parallel = loop->kind_ == ForKind::Parallel;
    if (parallel) {
      size_t type_budget = kMaxBindingNodes;
      for (const auto& arg : loop->iter_args_) {
        const auto scalar = As<ScalarType>(arg->GetType());
        if ((scalar && scalar->dtype_ == DataType::TASK_ID) ||
            (!scalar_task_ids_ && MayContainTaskArray(arg->GetType(), type_budget))) {
          failure_ = "unsupported parallel task-ID collection";
          return {};
        }
      }
    }
    const bool enclosing_parallel = in_parallel_collection_;
    in_parallel_collection_ |= parallel;
    auto exits = Repeat(loop->body_, loop->iter_args_, loop->return_vars_, loop, state, depth);
    in_parallel_collection_ = enclosing_parallel;
    return exits;
  }
  if (const auto scope = As<RuntimeScopeStmt>(stmt)) {
    auto states = Walk(scope->body_, {state}, depth + 1);
    for (auto& exit : states) {
      ExitScope(exit, state, /*preserve_backing_aliases=*/true);
    }
    return states;
  }
  if (As<InlineStmt>(stmt) || As<SimtLaunchStmt>(stmt)) {
    return Step(stmt, nullptr, nullptr, std::move(state));
  } else if (!As<ReturnStmt>(stmt)) {
    failure_ = "unsupported statement in task occurrence proof";
  }
  // The CHIP emitter's ReturnStmt emits no C++ return.
  return {std::move(state)};
}

// Resolve reads bindings without executing a statement. In unflattened IR,
// even an unused tuple field may mutate a task array that a later submit reads.
bool OccurrenceProof::CanEvaluateYield(const ExprPtr& expr, size_t depth) {
  if (!expr || !Spend(depth)) return false;
  const auto operand = [&](const ExprPtr& arg) { return CanEvaluateYield(arg, depth + 1); };
  if (const auto call = As<Call>(expr)) {
    return (IsOp(call, "array.get_element") || IsOp(call, "system.task_invalid")) &&
           std::all_of(call->args_.begin(), call->args_.end(), operand);
  }
  if (const auto tuple = As<MakeTuple>(expr))
    return std::all_of(tuple->elements_.begin(), tuple->elements_.end(), operand);
  if (const auto project = As<TupleGetItemExpr>(expr)) return operand(project->tuple_);
  if (const auto binary = As<BinaryExpr>(expr)) return operand(binary->left_) && operand(binary->right_);
  if (const auto unary = As<UnaryExpr>(expr)) return operand(unary->operand_);
  return AsVarLike(expr) || As<ConstInt>(expr) || As<ConstBool>(expr) || As<ConstFloat>(expr);
}

States OccurrenceProof::Walk(const ControlFlowBodyPtr& body, States states, size_t depth) {
  auto exits = Walk(body->stmts_, std::move(states), depth);
  if (exits.empty() || !failure_.empty()) return exits;
  for (const auto& value : body->yield_values_) {
    if (!CanEvaluateYield(value, depth)) {
      if (failure_.empty()) failure_ = "unmodeled expression in task occurrence yield";
      return {};
    }
  }
  for (auto& exit : exits) {
    exit.yields.emplace();
    for (const auto& expr : body->yield_values_) exit.yields->push_back(Resolve(expr, exit));
  }
  return exits;
}

States OccurrenceProof::Walk(const StmtPtr& stmt, States states, size_t depth) {
  if (!stmt || states.empty() || !Spend(depth)) {
    return states;
  }
  if (const auto sequence = As<SeqStmts>(stmt)) {
    for (const auto& child : sequence->stmts_) {
      states = Walk(child, std::move(states), depth + 1);
      if (states.empty() || !failure_.empty()) {
        break;
      }
    }
    return states;
  }
  States next;
  for (auto& state : states) {
    if (state.yields) {
      failure_ = "unexpected statement after a task occurrence yield";
      break;
    }
    for (auto& after : WalkOne(stmt, std::move(state), depth)) {
      Add(next, std::move(after));
    }
  }
  return next;
}

}  // namespace

std::string ProveTaskOccurrenceOrder(const StmtPtr& body,
                                     const std::map<const Stmt*, TaskOccurrenceSite>& tasks,
                                     const TaskOccurrenceQuery& query, size_t& work) {
  return OccurrenceProof(tasks, query, work).Run(body);
}

}  // namespace pypto::ir::sync
