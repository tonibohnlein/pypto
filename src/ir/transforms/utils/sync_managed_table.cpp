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

#include "src/ir/transforms/utils/sync_managed_table.h"

#include <algorithm>
#include <cstddef>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/auto_name_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/transform_utils.h"

namespace pypto::ir::sync {
namespace {

bool HasLocalBody(const FunctionPtr& function) {
  return function && function->body_ && !function->requires_runtime_binding_ &&
         !function->HasAttr(kAttrExternalSource) && !function->HasAttr(kAttrBuiltinTemplateDir);
}

struct Launch {
  AssignStmtPtr binding;
  SubmitPtr submit;
  const ForStmt* loop;
  const ForStmt* enclosing_loop;
  const ForStmt* parallel_parent;
  std::vector<const ControlFlowBody*> arms;
  size_t order;
};

struct TableLifetime {
  AssignStmtPtr writer;
  std::vector<AssignStmtPtr> readers;
};

class LaunchInventory : public IRVisitor {
 public:
  LaunchInventory(const ProgramPtr& program, const FunctionPtr& caller,
                  const ManagedTableFormalQuery& reads_cached,
                  const ManagedTableFormalQuery& publishes_independently,
                  const ManagedTableOrderQuery& already_ordered)
      : program_(program),
        caller_(caller),
        reads_cached_(reads_cached),
        publishes_independently_(publishes_independently),
        already_ordered_(already_ordered) {}

  std::set<std::string> TakeUsedNames() { return std::move(used_names_); }

  std::map<const ForStmt*, std::vector<TableLifetime>> Lifetimes() {
    std::map<const ForStmt*, std::vector<TableLifetime>> lifetimes;
    std::set<const AssignStmt*> claimed_submits;
    // Iterate tables in deterministic lexical discovery order (never raw Var* pointer order).
    for (const Var* table : table_order_) {
      const auto& references = launches_.at(table);
      if (references.size() < 2 || uses_.at(table) != references.size()) continue;
      const auto allocation = allocations_.find(table);
      if (allocation == allocations_.end()) continue;
      const auto& [writer, output] = references[0];
      if (allocation->second.loop != writer.enclosing_loop ||
          allocation->second.parallel_parent != writer.parallel_parent)
        continue;
      const auto writer_callee = As<GlobalVar>(writer.submit->op_);
      if (writer.submit->GetArgDirections()[output] != ArgDirection::InOut ||
          !publishes_independently_(writer_callee->name_, output) || !IsPrivateWriter(writer, table))
        continue;
      bool valid_readers = true;
      std::vector<AssignStmtPtr> readers;
      std::set<const AssignStmt*> seen_readers;
      readers.reserve(references.size() - 1);
      for (size_t r = 1; r < references.size(); ++r) {
        const auto& [reader, input] = references[r];
        if (writer.loop != reader.loop || writer.order >= reader.order ||
            writer.arms.size() > reader.arms.size() ||
            !std::equal(writer.arms.begin(), writer.arms.end(), reader.arms.begin())) {
          valid_readers = false;
          break;
        }
        const auto reader_callee = As<GlobalVar>(reader.submit->op_);
        if (reader.submit->GetArgDirections()[input] != ArgDirection::Input ||
            !reads_cached_(reader_callee->name_, input)) {
          valid_readers = false;
          break;
        }
        // Deduplicate when the same reader submit passes the table in multiple argument slots.
        if (!seen_readers.insert(reader.binding.get()).second) continue;
        if (!already_ordered_(caller_, allocation->second.statement, writer.binding.get(),
                              reader.binding.get())) {
          readers.push_back(reader.binding);
        }
      }
      if (!valid_readers || readers.empty()) continue;
      if (claimed_submits.count(writer.binding.get())) continue;
      bool submit_conflict = false;
      for (const auto& r : readers) {
        if (claimed_submits.count(r.get())) submit_conflict = true;
      }
      if (submit_conflict) continue;
      claimed_submits.insert(writer.binding.get());
      for (const auto& r : readers) claimed_submits.insert(r.get());
      lifetimes[writer.loop].push_back(TableLifetime{writer.binding, std::move(readers)});
    }
    return lifetimes;
  }

 private:
  const ProgramPtr& program_;
  const FunctionPtr& caller_;
  const ManagedTableFormalQuery& reads_cached_;
  const ManagedTableFormalQuery& publishes_independently_;
  const ManagedTableOrderQuery& already_ordered_;
  std::set<std::string> used_names_;
  std::map<const Var*, size_t> uses_;
  struct Allocation {
    const Stmt* statement;
    const ForStmt* loop;
    const ForStmt* parallel_parent;
  };
  std::map<const Var*, Allocation> allocations_;
  std::set<const Var*> definitions_;
  std::vector<const Var*> table_order_;
  std::map<const Var*, std::vector<std::pair<Launch, size_t>>> launches_;
  const ForStmt* loop_ = nullptr;
  // Keep lexical ancestry across runtime scopes, which reset launch eligibility.
  const ForStmt* lexical_loop_ = nullptr;
  const ForStmt* enclosing_loop_ = nullptr;
  const ForStmt* parallel_ = nullptr;
  bool in_while_ = false;
  std::vector<const ControlFlowBody*> arms_;
  size_t order_ = 0;

  bool IsPrivateWriter(const Launch& launch, const Var* table) {
    for (const auto& arg : launch.submit->args_) {
      if (As<ScalarType>(arg->GetType())) continue;
      const auto actual = AsVarLike(arg);
      if (!actual) return false;
      const auto allocation = allocations_.find(actual.get());
      if (allocation == allocations_.end() || allocation->second.parallel_parent != launch.parallel_parent ||
          (actual.get() != table && uses_.at(actual.get()) != 1)) {
        return false;
      }
    }
    return !launch.submit->core_num_;
  }

  void VisitVarLike_(const VarPtr& var) override {
    ++uses_[var.get()];
    used_names_.insert(var->name_hint_);
  }

  bool IsCandidateSubmit(const SubmitPtr& submit) const {
    if (!submit || submit->predicate_ || submit->HasAttr(kManagedTableDependency) ||
        submit->GetArgDirections().size() != submit->args_.size())
      return false;
    const auto callee = As<GlobalVar>(submit->op_);
    const auto function = callee ? program_->GetFunction(callee->name_) : nullptr;
    // This lowering requires the fully forwarded ABI. Leave explicit
    // omitted-Out and CommCtx suffixes to their existing lowering.
    if (!function || function->params_.size() != submit->args_.size() ||
        transform_utils::TrailingCommCtxParamCount(function) != 0)
      return false;
    const auto tuple = As<TupleType>(submit->GetType());
    const auto tail = tuple && !tuple->types_.empty() ? As<ScalarType>(tuple->types_.back()) : nullptr;
    return tail && tail->dtype_ == DataType::TASK_ID;
  }

  void VisitStmt_(const AssignStmtPtr& assign) override {
    used_names_.insert(assign->var_->name_hint_);
    const auto* definition = assign->var_.get();
    const bool first = definitions_.insert(definition).second;
    if (!first) allocations_.erase(definition);
    if (const auto call = As<Call>(assign->value_); first && !manual_ && !in_while_ &&
                                                    IsOp(call, "tensor.create") &&
                                                    !call->GetKwarg<bool>("manual_dep", false)) {
      allocations_.try_emplace(definition, Allocation{assign.get(), lexical_loop_, parallel_});
    }
    if (const auto submit = As<Submit>(assign->value_);
        !manual_ && !in_while_ && loop_ && IsCandidateSubmit(submit)) {
      const Launch launch{assign, submit, loop_, enclosing_loop_, parallel_, arms_, order_++};
      for (size_t index = 0; index < submit->args_.size(); ++index) {
        if (const auto actual = AsVarLike(submit->args_[index]); actual && allocations_.count(actual.get())) {
          auto& entries = launches_[actual.get()];
          if (entries.empty()) table_order_.push_back(actual.get());
          entries.emplace_back(launch, index);
        }
      }
    }
    // These are uses of the allocation only if they occur in the RHS.
    VisitExpr(assign->value_);
  }

  void VisitStmt_(const IfStmtPtr& branch) override {
    for (const auto& output : branch->return_vars_) used_names_.insert(output->name_hint_);
    VisitExpr(branch->condition_);
    for (const auto& arm : {branch->then_body_, branch->else_body_}) {
      arms_.push_back(arm.get());
      VisitControlFlowBody(arm);
      arms_.pop_back();
    }
  }

  void VisitStmt_(const ForStmtPtr& loop) override {
    const auto* outer = loop_;
    const auto* parallel_parent = parallel_;
    const auto* previous_parent = std::exchange(enclosing_loop_, lexical_loop_);
    const auto* previous_loop = std::exchange(lexical_loop_, loop.get());
    // The allocation must be made in the same parallel context as the
    // two launches. A distinct allocation per parallel visit does not
    // require a TaskId carry between those visits.
    if (loop->kind_ == ForKind::Parallel) parallel_ = loop.get();
    loop_ = loop->kind_ == ForKind::Sequential ? loop.get() : nullptr;
    IRVisitor::VisitStmt_(loop);
    loop_ = outer;
    lexical_loop_ = previous_loop;
    enclosing_loop_ = previous_parent;
    parallel_ = parallel_parent;
  }

  void VisitStmt_(const WhileStmtPtr& loop) override {
    const bool old = std::exchange(in_while_, true);
    IRVisitor::VisitStmt_(loop);
    in_while_ = old;
  }

  void VisitStmt_(const RuntimeScopeStmtPtr& scope) override {
    const auto* outer = std::exchange(loop_, nullptr);
    // Count references in manual scopes to detect escape, but do not select
    // their allocations or dispatches as compiler scheduling candidates.
    const bool old_manual = std::exchange(manual_, manual_ || scope->manual_);
    IRVisitor::VisitStmt_(scope);
    manual_ = old_manual;
    loop_ = outer;
  }

  bool manual_ = false;
};

class ChainTaskIds : public IRMutator {
 public:
  ChainTaskIds(const std::map<const ForStmt*, std::vector<TableLifetime>>& lifetimes,
               std::set<std::string> used_names)
      : lifetimes_(lifetimes), used_names_(std::move(used_names)) {}

 private:
  const std::map<const ForStmt*, std::vector<TableLifetime>>& lifetimes_;
  std::set<std::string> used_names_;
  const TypePtr task_id_ = std::make_shared<ScalarType>(DataType::TASK_ID);

  struct Carry {
    VarPtr writer;
    std::vector<VarPtr> readers;
  };

  std::string Name() { return auto_name::ReserveUniqueName("managed_table_task", used_names_); }

  void AmendSubmit(const AssignStmtPtr& binding, bool writer, size_t reader_idx, const Carry& previous,
                   Carry& current, const VarPtr& existing_tid, std::vector<StmtPtr>& statements) {
    auto submit = MutableCopy(As<Submit>(binding->value_));
    if (writer) {
      // Creator and modifier lookup already orders tracked writers, but the
      // explicit carry also lets the occurrence proof handle skipped reads.
      submit->deps_.push_back(previous.writer);
      for (const auto& prev_reader : previous.readers) {
        submit->deps_.push_back(prev_reader);
      }
      submit->allow_early_resolve_ = false;
    } else {
      submit->deps_.push_back(current.writer);
    }
    submit->attrs_.emplace_back(kManagedTableDependency, true);
    auto rewritten = MutableCopy(binding);
    rewritten->value_ = submit;
    statements.push_back(std::move(rewritten));
    auto& current_id = writer ? current.writer : current.readers[reader_idx];
    if (existing_tid) {
      current_id = existing_tid;
      return;
    }
    current_id = std::make_shared<Var>(Name(), task_id_, binding->span_);
    const auto tuple = As<TupleType>(binding->value_->GetType());
    const auto last = static_cast<int>(tuple->types_.size() - 1);
    auto project = std::make_shared<TupleGetItemExpr>(binding->var_, last, binding->span_);
    statements.push_back(std::make_shared<AssignStmt>(current_id, project, binding->span_));
  }

  VarPtr Capture(const SeqStmtsPtr& seq, size_t launch) const {
    // Reuse the immediate projections from the same launch. A projection
    // after other work might not dominate a newly inserted dependency.
    const auto submit = As<AssignStmt>(seq->stmts_[launch]);
    const auto tuple = As<TupleType>(submit->value_->GetType());
    for (size_t i = launch + 1; i < seq->stmts_.size(); ++i) {
      const auto binding = As<AssignStmt>(seq->stmts_[i]);
      const auto projection = binding ? As<TupleGetItemExpr>(binding->value_) : nullptr;
      if (!projection || projection->tuple_ != submit->var_) break;
      const auto scalar = As<ScalarType>(binding->var_->GetType());
      if (scalar && scalar->dtype_ == DataType::TASK_ID && projection->index_ >= 0 &&
          static_cast<size_t>(projection->index_) + 1 == tuple->types_.size()) {
        return binding->var_;
      }
    }
    return nullptr;
  }

  StmtPtr Thread(const StmtPtr& stmt, const TableLifetime& lifetime, const Carry& previous, Carry& current) {
    if (const auto seq = As<SeqStmts>(stmt)) {
      auto rewritten = MutableCopy(seq);
      rewritten->stmts_.clear();
      for (size_t i = 0; i < seq->stmts_.size(); ++i) {
        const auto& child = seq->stmts_[i];
        if (child == lifetime.writer) {
          AmendSubmit(As<AssignStmt>(child), true, 0, previous, current, Capture(seq, i), rewritten->stmts_);
        } else {
          auto it = std::find(lifetime.readers.begin(), lifetime.readers.end(), child);
          if (it != lifetime.readers.end()) {
            const size_t ridx = static_cast<size_t>(it - lifetime.readers.begin());
            AmendSubmit(As<AssignStmt>(child), false, ridx, previous, current, Capture(seq, i),
                        rewritten->stmts_);
          } else {
            rewritten->stmts_.push_back(Thread(child, lifetime, previous, current));
          }
        }
      }
      return rewritten;
    }
    if (const auto branch = As<IfStmt>(stmt)) {
      auto lhs = current;
      auto rhs = current;
      auto then_body = MutableCopy(branch->then_body_);
      auto else_body = MutableCopy(branch->else_body_);
      then_body->stmts_ = As<SeqStmts>(Thread(then_body->stmts_, lifetime, previous, lhs));
      else_body->stmts_ = As<SeqStmts>(Thread(else_body->stmts_, lifetime, previous, rhs));
      auto rewritten = MutableCopy(branch);
      const auto merge = [&](const VarPtr& left, const VarPtr& right, VarPtr& value) {
        if (left == right) return;
        value = std::make_shared<Var>(Name(), task_id_, branch->span_);
        rewritten->return_vars_.push_back(value);
        then_body->yield_values_.push_back(left);
        else_body->yield_values_.push_back(right);
      };
      merge(lhs.writer, rhs.writer, current.writer);
      for (size_t r = 0; r < current.readers.size(); ++r) {
        merge(lhs.readers[r], rhs.readers[r], current.readers[r]);
      }
      rewritten->then_body_ = std::move(then_body);
      rewritten->else_body_ = std::move(else_body);
      return rewritten;
    }
    return stmt;
  }

  StmtPtr VisitStmt_(const ForStmtPtr& loop) override {
    const auto found = lifetimes_.find(loop.get());
    if (found == lifetimes_.end() || found->second.empty()) return IRMutator::VisitStmt_(loop);

    auto rewritten = MutableCopy(As<ForStmt>(IRMutator::VisitStmt_(loop)));
    auto seed = std::make_shared<Var>(Name(), task_id_, loop->span_);
    auto empty = std::make_shared<Call>(OpRegistry::GetInstance().GetOp("system.task_invalid"),
                                        std::vector<ExprPtr>{}, task_id_, loop->span_);
    auto body = MutableCopy(rewritten->body_);
    for (const auto& lifetime : found->second) {
      auto writer = std::make_shared<IterArg>(Name(), task_id_, seed, loop->span_);
      std::vector<VarPtr> reader_vars;
      std::vector<IterArgPtr> reader_args;
      reader_vars.reserve(lifetime.readers.size());
      reader_args.reserve(lifetime.readers.size());
      for (size_t r = 0; r < lifetime.readers.size(); ++r) {
        auto rarg = std::make_shared<IterArg>(Name(), task_id_, seed, loop->span_);
        reader_vars.push_back(rarg);
        reader_args.push_back(std::move(rarg));
      }
      const Carry previous{writer, reader_vars};
      auto current = previous;
      body->stmts_ = As<SeqStmts>(Thread(body->stmts_, lifetime, previous, current));
      body->yield_values_.push_back(current.writer);
      for (const auto& cr : current.readers) body->yield_values_.push_back(cr);
      const size_t first_carry = rewritten->iter_args_.size();
      rewritten->iter_args_.push_back(writer);
      for (const auto& rarg : reader_args) rewritten->iter_args_.push_back(rarg);
      const size_t total_carries = 1 + reader_args.size();
      for (size_t i = 0; i < total_carries; ++i) {
        rewritten->attrs_.emplace_back(IterArgRebindAttrKey(first_carry + i), true);
        rewritten->return_vars_.push_back(std::make_shared<Var>(Name(), task_id_, loop->span_));
      }
    }
    rewritten->body_ = std::move(body);
    return std::make_shared<SeqStmts>(
        std::vector<StmtPtr>{std::make_shared<AssignStmt>(seed, empty, loop->span_), rewritten}, loop->span_);
  }
};

}  // namespace

ProgramPtr ChainManagedCachedTableDependencies(const ProgramPtr& program,
                                               const ManagedTableFormalQuery& reads_cached,
                                               const ManagedTableFormalQuery& publishes_independently,
                                               const ManagedTableOrderQuery& already_ordered) {
  auto functions = program->functions_;
  bool changed = false;
  for (auto& [symbol, function] : functions) {
    if (function->func_type_ != FunctionType::Orchestration || !HasLocalBody(function)) continue;
    LaunchInventory inventory(program, function, reads_cached, publishes_independently, already_ordered);
    inventory.VisitStmt(function->body_);
    const auto lifetimes = inventory.Lifetimes();
    if (lifetimes.empty()) continue;
    auto rewritten = MutableCopy(function);
    auto names = inventory.TakeUsedNames();
    for (const auto& param : function->params_) names.insert(param->name_hint_);
    rewritten->body_ = ChainTaskIds(lifetimes, std::move(names)).VisitStmt(function->body_);
    function = std::move(rewritten);
    changed = true;
  }
  return changed ? std::make_shared<Program>(std::move(functions), program->name_, program->span_) : program;
}

}  // namespace pypto::ir::sync
