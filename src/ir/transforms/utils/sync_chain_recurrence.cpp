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

#include <cstdint>
#include <map>
#include <utility>
#include <vector>

#include "pypto/ir/kind_traits.h"
#include "pypto/ir/scalar_expr.h"
#include "src/ir/transforms/utils/exact_sync_chain.h"

namespace pypto::ir::sync {
namespace {

// Partition paths by the destination of the last consuming wait. Within a
// partition, keep the possible INDEX values that can distinguish a pipe
// history guard. All other integers share one bit and are never compared.
constexpr int kInitial = -1;
constexpr uint16_t kOther = 1u << (static_cast<int>(PipeType::ALL) + 1);
constexpr uint16_t kAny = (kOther << 1) - 1;
// This optional proof bounds the state copied at each branch and backedge.
// Facts beyond the limit stay unknown; if that obscures a handoff, the
// ordinary closed-prefix allocator checks and closes its recurrence instead.
constexpr size_t kMaxFactsPerPipe = 32;
using Environment = std::map<const Var*, uint16_t>;
using States = std::map<int, Environment>;

uint16_t Literal(int64_t value) {
  return value >= kInitial && value < PipeType::ALL ? uint16_t{1} << (value + 1) : kOther;
}

bool IsIndex(const ExprPtr& expression) {
  const auto type = As<ScalarType>(expression->GetType());
  return type && type->dtype_ == DataType::INDEX;
}

uint16_t Values(const Environment& environment, const ExprPtr& value) {
  if (!IsIndex(value)) return kAny;
  if (const auto constant = As<ConstInt>(value)) return Literal(constant->value_);
  if (const auto variable = AsVarLike(value)) {
    const auto found = environment.find(variable.get());
    if (found != environment.end()) return found->second;
  }
  return kAny;
}

void Bind(Environment& environment, const Var* var, uint16_t values) {
  if (values == kAny) {
    environment.erase(var);
  } else if (const auto found = environment.find(var); found != environment.end()) {
    found->second = values;
  } else if (environment.size() < kMaxFactsPerPipe) {
    environment.emplace(var, values);
  }
}

void Include(States& states, int last, const Environment& incoming) {
  auto [it, inserted] = states.try_emplace(last, incoming);
  if (inserted) return;
  auto& common = it->second;
  for (auto fact = common.begin(); fact != common.end();) {
    const auto other = incoming.find(fact->first);
    if (other == incoming.end() || (other->second | fact->second) == kAny) {
      fact = common.erase(fact);
    } else {
      fact->second |= other->second;
      ++fact;
    }
  }
}

template <class Vars>
bool BindResults(States& states, const Vars& vars, const std::vector<ExprPtr>& expressions) {
  if (vars.size() != expressions.size()) return false;
  for (auto& [last, environment] : states) {
    std::vector<uint16_t> values;
    values.reserve(expressions.size());
    for (const auto& expression : expressions) values.push_back(Values(environment, expression));
    for (size_t i = 0; i < vars.size(); ++i) Bind(environment, vars[i].get(), values[i]);
  }
  return true;
}

void Assume(States& states, const ExprPtr& condition, bool taken) {
  if (const auto literal = As<ConstBool>(condition)) {
    if (literal->value_ != taken) states.clear();
    return;
  }
  const auto eq = As<Eq>(condition);
  if (!eq || !IsIndex(eq->left_) || !IsIndex(eq->right_)) return;
  const auto constant = As<ConstInt>(eq->right_);
  if (!constant) return;
  if (const auto left = As<ConstInt>(eq->left_)) {
    if ((left->value_ == constant->value_) != taken) states.clear();
    return;
  }
  const auto var = AsVarLike(eq->left_);
  if (!var) return;
  const uint16_t value = Literal(constant->value_);
  if (value == kOther) return;
  for (auto it = states.begin(); it != states.end();) {
    auto& environment = it->second;
    const uint16_t selected = Values(environment, var) & (taken ? value : static_cast<uint16_t>(~value));
    if (!selected) {
      it = states.erase(it);
    } else {
      Bind(environment, var.get(), selected);
      ++it;
    }
  }
}

class Recurrence {
 public:
  explicit Recurrence(const std::vector<ExactSyncChainTokenPair>& pairs)
      : remaining_work_(64 * (pairs.size() + 256)) {
    for (const auto& pair : pairs) pairs_.emplace(pair.record, &pair);
  }

  bool Prove(const FunctionPtr& owner) {
    States states{{kInitial, {}}};
    return Region(owner->body_, states, {}, true);
  }

 private:
  std::map<const Stmt*, const ExactSyncChainTokenPair*> pairs_;
  size_t remaining_work_;

  bool Charge(size_t units) {
    if (units > remaining_work_) return false;
    remaining_work_ -= units;
    return true;
  }

  bool Step(const StmtPtr& statement, States& states) {
    if (const auto branch = As<IfStmt>(statement)) {
      auto alternative = states;
      Assume(states, branch->condition_, true);
      Assume(alternative, branch->condition_, false);
      if (!Region(branch->then_body_, states, branch->return_vars_)) return false;
      if (branch->else_body_) {
        if (!Region(*branch->else_body_, alternative, branch->return_vars_)) return false;
      } else if (!branch->return_vars_.empty()) {
        return false;
      }
      for (const auto& [last, environment] : alternative) Include(states, last, environment);
      return true;
    }
    if (const auto loop = As<ForStmt>(statement)) {
      if (loop->kind_ != ForKind::Sequential || loop->return_vars_.size() != loop->iter_args_.size())
        return false;
      // Initial and exit binding each scan the carried tuple. Charge its
      // width before constructing the vectors, including on a nested replay.
      if (!Charge(loop->iter_args_.size())) return false;
      std::vector<VarPtr> arguments(loop->iter_args_.begin(), loop->iter_args_.end());
      std::vector<ExprPtr> initial;
      for (const auto& arg : loop->iter_args_) initial.push_back(arg->initValue_);
      if (!BindResults(states, arguments, initial)) return false;
      // Any number of visits, including zero. This finite lattice only adds
      // reachable pipes/values. The shared work budget bounds nested replay.
      for (;;) {
        auto next = states;
        for (auto& [last, environment] : next) environment.erase(loop->loop_var_.get());
        if (!Region(loop->body_, next, arguments)) return false;
        auto before = states;
        for (const auto& [last, environment] : next) Include(states, last, environment);
        if (states == before) break;
      }
      return BindResults(states, loop->return_vars_,
                         std::vector<ExprPtr>(arguments.begin(), arguments.end()));
    }
    if (const auto seq = As<SeqStmts>(statement)) return Region(seq, states, {});
    if (const auto assign = As<AssignStmt>(statement)) {
      for (auto& [last, environment] : states) environment.erase(assign->var_.get());
      return true;
    }
    return static_cast<bool>(As<EvalStmt>(statement));
  }

  bool Region(const StmtPtr& body, States& states, const std::vector<VarPtr>& results, bool root = false) {
    if (!Charge(1)) return false;
    const auto seq = As<SeqStmts>(body);
    const size_t length = seq ? seq->stmts_.size() : 1;
    for (size_t i = 0; i < length; ++i) {
      if (!Charge(1)) return false;
      const auto& stmt = seq ? seq->stmts_[i] : body;
      if (const auto yield = As<YieldStmt>(stmt)) {
        return !root && i + 1 == length && Charge(yield->value_.size()) &&
               BindResults(states, results, yield->value_);
      }
      if (As<ReturnStmt>(stmt)) return root && i + 1 == length;
      const auto record = pairs_.find(stmt.get());
      if (record != pairs_.end()) {
        const auto& pair = *record->second;
        if (!seq || i + 1 == length || seq->stmts_[++i].get() != pair.wait) return false;
        States next;
        for (const auto& [last, environment] : states) {
          if (last != kInitial && last != pair.source) return false;
          Include(next, pair.destination, environment);
        }
        states = std::move(next);
      } else if (!Step(stmt, states)) {
        return false;
      }
    }
    return results.empty();
  }
};

}  // namespace

bool ProveStructuredSyncChainRecurrence(const FunctionPtr& owner,
                                        const std::vector<ExactSyncChainTokenPair>& pairs) {
  return !pairs.empty() && Recurrence(pairs).Prove(owner);
}

}  // namespace pypto::ir::sync
