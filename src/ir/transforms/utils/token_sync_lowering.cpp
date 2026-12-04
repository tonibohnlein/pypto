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

// Finite RFC token interpretation. Fixed-size pipe frontiers make propagation
// O(k*(N+E)); ordered maps and the shared lane sweep add O((N+F) log(N+F)).
// E counts distinct token-expression edges and F actual consuming handoffs.
// This is command semantics, not access-conflict analysis or demand reduction.
// Original operation/footprint import is reused for pipe/native qualification;
// its normalization costs are separate from these token-interpretation bounds.
// OptimizeSync is independent of physical qualification. Its shared join
// simplifier and backward liveness expand each expression DAG node once.
#include "src/ir/transforms/utils/token_sync_lowering.h"

#include <algorithm>
#include <array>
#include <deque>
#include <iterator>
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

#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/backend/common/buffer_type_support.h"
#include "pypto/core/logging.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/sync.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/buffer_runtime_valid_analysis.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/verifier/sync.h"
#include "src/ir/transforms/utils/closed_prefix_sync.h"
#include "src/ir/transforms/utils/exact_finite_vec_sync.h"
#include "src/ir/transforms/utils/exact_sync_chain.h"
#include "src/ir/transforms/utils/finite_vec_activation_guard.h"
#include "src/ir/transforms/utils/finite_vec_token_binding.h"
#include "src/ir/transforms/utils/fold_uniform_sync_branches.h"
#include "src/ir/transforms/utils/physical_sync_allocation.h"
#include "src/ir/transforms/utils/physical_sync_plan.h"
#include "src/ir/transforms/utils/physical_sync_schedule.h"
#include "src/ir/transforms/utils/region_sequence_export.h"
#include "src/ir/transforms/utils/retained_sync_child.h"
#include "src/ir/transforms/utils/scoped_logical_sync.h"
#include "src/ir/transforms/utils/sync_footprint_resolver.h"
#include "src/ir/transforms/utils/sync_scalar_readiness.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"
#include "src/ir/transforms/utils/sync_transform_common.h"

namespace pypto::ir::sync {
namespace {
using Row = std::array<size_t, kPipeCount>;
using Token = std::optional<size_t>;  // Index of a position-sensitive record; null is completed.

void Join(Row& target, const Row& source) {
  for (size_t pipe = 0; pipe < kPipeCount; ++pipe) target[pipe] = std::max(target[pipe], source[pipe]);
}
StmtPtr Empty(const Span& span) { return std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, span); }
// Discovery and admission use the canonical logical-op classification. Cache
// expression nodes because token joins and scalar metadata are shared DAGs.
class FindLogical : public IRVisitor {
 public:
  explicit FindLogical(bool check_lowerable = false) : check_lowerable_(check_lowerable) {}
  bool found = false;
  void VisitExpr(const ExprPtr& expression) override {
    if ((check_lowerable_ || !found) && expression && seen_.insert(expression.get()).second)
      IRVisitor::VisitExpr(expression);
  }

 protected:
  void VisitExpr_(const CallPtr& call) override {
    const auto kind = GetLogicalSyncKind(call->op_);
    if (kind != LogicalSyncKind::None) found = true;
    CHECK(!check_lowerable_ ||
          (kind != LogicalSyncKind::MemoryOverlaps && kind != LogicalSyncKind::VFBarrier))
        << "LowerSync unsupported logical operation: " << call->op_->name_;
    IRVisitor::VisitExpr_(call);
  }

 private:
  bool check_lowerable_;
  std::set<const Expr*> seen_;
};

// Statement-only rewriting deliberately preserves original expression DAGs.
// The base mutator dispatches sequence children directly through StmtFunctor,
// bypassing a generic VisitStmt override. Own the sequence traversal explicitly
// so admission and replacement run on every occurrence, including nested Seq.
class FiniteStatements : public IRMutator {
 public:
  StmtPtr VisitStmt(const StmtPtr& op) override {
    CHECK(As<SeqStmts>(op) || As<AssignStmt>(op) || As<EvalStmt>(op) || As<ReturnStmt>(op))
        << "LowerSync structured token transport is unavailable";
    return IRMutator::VisitStmt(op);
  }

 protected:
  StmtPtr VisitStmt_(const SeqStmtsPtr& op) override {
    return RewriteSyncSequence(op, [this](const StmtPtr& child) { return VisitStmt(child); });
  }
  StmtPtr VisitStmt_(const AssignStmtPtr& op) override { return op; }
  StmtPtr VisitStmt_(const EvalStmtPtr& op) override { return op; }
  StmtPtr VisitStmt_(const ReturnStmtPtr& op) override { return op; }
};

// Erasure supplies only the payload/native-variant importer. It never escapes
// as executable output and never supplies dependency edges.
class StripTokens : public FiniteStatements {
 protected:
  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    return As<SyncTokenType>(op->var_->GetType()) ? Empty(op->span_) : op;
  }
  StmtPtr VisitStmt_(const EvalStmtPtr& op) override {
    return IsOp(As<Call>(op->expr_), "sync.wait") ? Empty(op->span_) : op;
  }
};

struct Record {
  AssignStmtPtr cut;
  PipeType pipe;
  Row ancestors;
  size_t payload;  // Latest source-pipe payload number, zero if the prefix is empty.
};
struct Handoff {
  size_t record;
  EvalStmtPtr cut;
  PipeType destination;
  size_t wait_rank;
  int id = -1;
};

class FiniteLowering {
 public:
  FiniteLowering(const FunctionPtr& function, CompactSyncInput input, const std::string& target,
                 const std::optional<std::vector<int>>& eligible,
                 SyncNativeReservations extra_reservations = {}, bool allow_vec_transfer_barriers = false)
      : function_(function),
        input_(std::move(input)),
        target_(target),
        eligible_(eligible),
        extra_reservations_(std::move(extra_reservations)),
        allow_vec_transfer_barriers_(allow_vec_transfer_barriers) {
    for (const auto& segment : input_.segments) {
      CHECK(!segment.original_loop && segment.nested_frames.empty() && segment.count == 1)
          << "LowerSync structured token transport is unavailable";
      for (const auto& site : segment.sites) {
        CHECK(!site.continuation) << "LowerSync structured token transport is unavailable";
        CHECK(pipes_.emplace(site.original.get(), site.pipe).second)
            << "LowerSync requires distinct original payload occurrence anchors";
      }
    }
  }
  FlatPhysicalSyncPlan Freeze() {
    const auto reservations = ReadOriginal();
    Allocate(reservations);
    auto plan = Describe(reservations);
    Verify(plan, reservations);
    return plan;
  }

  PhysicalSyncRealization Run(bool dry_run_only = false) {
    const auto plan = Freeze();
    if (dry_run_only) {
      result_.barrier_sites = plan.barriers.size();
      result_.function = function_;
      return std::move(result_);
    }
    return EmitPlan(plan);
  }

  PhysicalSyncRealization Run(const FlatPhysicalSyncPlan& plan) {
    const auto reservations = ReadOriginal();
    Verify(plan, reservations);
    return EmitPlan(plan);
  }

 private:
  SyncNativeReservations ReadOriginal() {
    scalar_native_order_ = backend::RequireLocalSyncExecutionContract(target_).scalar_prefix_serialized;
    Read(function_->body_);
    auto reservations = SyncNativeClaims(input_, target_);
    for (const auto& [direction, ids] : reservations) {
      for (int id : ids) {
        result_.native_reserved_ids.emplace_back(direction.first, direction.second, id);
      }
    }
    for (const auto& [direction, ids] : extra_reservations_) {
      reservations[direction].insert(ids.begin(), ids.end());
    }
    return reservations;
  }

  void Allocate(const SyncNativeReservations& reservations) {
    std::map<SyncDirection, std::vector<size_t>> directions;
    for (size_t i = 0; i < handoffs_.size(); ++i)
      directions[{records_[handoffs_[i].record].pipe, handoffs_[i].destination}].push_back(i);
    for (auto& [direction, lanes] : directions) {
      std::sort(lanes.begin(), lanes.end(), [&](size_t a, size_t b) {
        return std::make_pair(handoffs_[a].record, a) < std::make_pair(handoffs_[b].record, b);
      });
      const auto colors = ColorOrderedSyncLanes(
          lanes.size(), direction,
          [&](size_t a, size_t b) { return handoffs_[lanes[a]].wait_rank < handoffs_[lanes[b]].wait_rank; },
          [&](size_t a, size_t b) {
            ++result_.reuse_queries;
            const auto& consumed = handoffs_[lanes[a]];
            const auto& publication = records_[handoffs_[lanes[b]].record];
            return publication.ancestors[consumed.destination] >= consumed.wait_rank;
          },
          // Minimum for this selected per-use physical handoff graph only;
          // no alternative fanout protocol or hardware timing claim is made.
          SyncEligibleIds(input_, target_, direction, eligible_, reservations), true);
      for (size_t i = 0; i < lanes.size(); ++i) handoffs_[lanes[i]].id = colors[i];
    }
  }

  FlatPhysicalSyncPlan Describe(const SyncNativeReservations& reservations) const {
    FlatPhysicalSyncPlan plan{{target_, function_->func_type_, reservations}, {}, {}};
    for (const auto& handoff : handoffs_) {
      const auto& record = records_[handoff.record];
      plan.handoffs.push_back({token_cuts_.at(record.cut.get()), token_cuts_.at(handoff.cut.get()),
                               record.pipe, handoff.destination, handoff.id});
    }
    plan.barriers.assign(barriers_.begin(), barriers_.end());
    return plan;
  }

  void Verify(const FlatPhysicalSyncPlan& plan, const SyncNativeReservations& reservations) const {
    CHECK(plan.resources.target == target_ && plan.resources.core == function_->func_type_)
        << "Physical synchronization plan target or core differs from lowering";
    CHECK(plan.resources.reservations == reservations)
        << "Physical synchronization plan native reservations changed";
    CHECK(plan.handoffs.size() == handoffs_.size() && plan.barriers.size() == barriers_.size() &&
          std::equal(plan.barriers.begin(), plan.barriers.end(), barriers_.begin(),
                     [](const auto& a, const auto& b) { return a.first == b.first && a.second == b.second; }))
        << "Physical synchronization plan omits or adds an original wait or barrier";
    std::map<SyncDirection, std::vector<int>> pools;
    std::vector<std::vector<size_t>> publishing(records_.size());
    for (size_t index = 0; index < handoffs_.size(); ++index) {
      const auto& logical = handoffs_[index];
      const auto& record = records_[logical.record];
      const auto& command = plan.handoffs[index];
      CHECK(command.publication == token_cuts_.at(record.cut.get()) &&
            command.consumption == token_cuts_.at(logical.cut.get()) && command.source == record.pipe &&
            command.destination == logical.destination)
          << "Physical synchronization plan changes an original token use";
      const SyncDirection direction{command.source, command.destination};
      const auto [pool, created] = pools.try_emplace(direction);
      if (created) {
        pool->second = SyncEligibleIds(input_, target_, direction, eligible_, reservations);
      }
      CHECK(plan.resources.Allows(direction, command.id, pool->second))
          << "Physical synchronization plan uses an unavailable or native-reserved ID";
      publishing[logical.record].push_back(index);
    }
    std::map<std::tuple<PipeType, PipeType, int>, size_t> previous;
    for (size_t record = 0; record < publishing.size(); ++record) {
      for (const auto index : publishing[record]) {
        const auto& command = plan.handoffs[index];
        const auto key = std::make_tuple(command.source, command.destination, command.id);
        const auto [publication, first] = previous.try_emplace(key, index);
        if (!first) {
          const auto& wait = handoffs_[publication->second];
          CHECK(records_[record].ancestors[wait.destination] >= wait.wait_rank)
              << "Physical synchronization plan reuses an event before consumption";
          publication->second = index;
        }
      }
    }
  }

  PhysicalSyncRealization EmitPlan(const FlatPhysicalSyncPlan& plan) {
    SyncRegionResourceSummary resources{target_, function_->func_type_, {}, {}, {}, {}};
    for (const auto& [source, destination, id] : result_.native_reserved_ids) {
      resources.native[{source, destination}].insert(id);
    }
    for (const auto& handoff : plan.handoffs) {
      resources.consuming[{handoff.source, handoff.destination}].insert(handoff.id);
    }
    result_.region_resources = std::make_shared<const SyncRegionResourceSummary>(std::move(resources));
    std::map<const Stmt*, std::vector<StmtPtr>> emitted;
    for (const auto& handoff : plan.handoffs) {
      const auto& record = original_cuts_.at(handoff.publication);
      const auto& wait = original_cuts_.at(handoff.consumption);
      emitted[record.get()].push_back(Flag("system.set_flag", handoff, record->span_));
      emitted[wait.get()].push_back(Flag("system.wait_flag", handoff, wait->span_));
    }
    for (const auto& [cut, pipe] : plan.barriers) {
      const auto& wait = original_cuts_.at(cut);
      const auto barrier = OpRegistry::GetInstance().Create(
          RequireLocalSyncBarrier(pipe, function_->func_type_), {},
          {{"core_type", std::string(function_->func_type_ == FunctionType::AIV ? "aiv" : "aic")}},
          wait->span_);
      emitted[wait.get()].push_back(std::make_shared<EvalStmt>(barrier, wait->span_));
    }
    result_.set_sites = result_.wait_sites = result_.reserved_lanes = plan.handoffs.size();
    result_.barrier_sites = plan.barriers.size();
    class Emit : public FiniteStatements {
     public:
      explicit Emit(const std::map<const Stmt*, std::vector<StmtPtr>>& replacements)
          : replacements_(replacements) {}
      StmtPtr VisitStmt(const StmtPtr& op) override {
        const auto found = replacements_.find(op.get());
        if (found != replacements_.end()) return SeqStmts::Flatten(found->second, op->span_);
        if (auto assign = As<AssignStmt>(op))
          if (As<SyncTokenType>(assign->var_->GetType())) return Empty(op->span_);
        if (auto eval = As<EvalStmt>(op))
          if (IsOp(As<Call>(eval->expr_), "sync.wait")) return Empty(op->span_);
        // Scalar/descriptor/payload expressions are unchanged. Only statement
        // sequences contain replacement cuts; do not rewalk shared expression
        // DAGs during emission.
        return FiniteStatements::VisitStmt(op);
      }

     private:
      const std::map<const Stmt*, std::vector<StmtPtr>>& replacements_;
    };
    result_.function = Emit(emitted).VisitFunction(function_);
    return std::move(result_);
  }

 private:
  FunctionPtr function_;
  CompactSyncInput input_;
  std::string target_;
  const std::optional<std::vector<int>>& eligible_;
  SyncNativeReservations extra_reservations_;
  bool allow_vec_transfer_barriers_;
  std::map<const Call*, PipeType> pipes_;
  std::map<const Var*, Token> variables_;
  std::map<const Expr*, Token> values_;
  std::map<const Stmt*, size_t> token_cuts_;
  std::vector<StmtPtr> original_cuts_;
  std::array<Row, kPipeCount> starts_{}, completions_{}, gates_{};
  std::array<size_t, kPipeCount> payloads_{}, wait_ranks_{};
  std::vector<Record> records_;
  std::vector<Handoff> handoffs_;
  std::map<size_t, PipeType> barriers_;
  PhysicalSyncRealization result_;
  bool returned_ = false;
  bool scalar_native_order_ = false;

  Token Value(const ExprPtr& expression) {
    const auto cached = values_.find(expression.get());
    if (cached != values_.end()) return cached->second;
    Token result;
    if (auto var = As<Var>(expression)) {
      const auto found = variables_.find(var.get());
      CHECK(found != variables_.end()) << "LowerSync token definition is unavailable";
      result = found->second;
    } else if (auto call = As<Call>(expression)) {
      if (IsOp(call, "sync.completed")) {
        result = std::nullopt;
      } else if (IsOp(call, "sync.join")) {
        const auto a = Value(call->args_[0]), b = Value(call->args_[1]);
        // In one straight-line execution, later records on the same pipe
        // include earlier payload completions and imported waits. Thus the
        // later prefix is exactly the conjunction, not a stronger substitute.
        result = !a ? b : (!b ? a : Token(std::max(*a, *b)));
      } else {
        CHECK(false) << "LowerSync unsupported token expression: " << call->op_->name_;
      }
    } else {
      CHECK(false) << "LowerSync token value transport is unavailable";
    }
    values_.emplace(expression.get(), result);
    return result;
  }
  size_t AddCut(const StmtPtr& statement) {
    const auto index = original_cuts_.size();
    CHECK(token_cuts_.emplace(statement.get(), index).second)
        << "LowerSync requires distinct token occurrence cuts";
    original_cuts_.push_back(statement);
    return index;
  }

  void Read(const StmtPtr& statement) {
    if (auto seq = As<SeqStmts>(statement)) {
      for (const auto& child : seq->stmts_) Read(child);
      return;
    }
    CHECK(!returned_) << "LowerSync requires a terminal return; unreachable token cuts are unsupported";
    if (As<ReturnStmt>(statement)) {
      returned_ = true;
    } else if (auto assign = As<AssignStmt>(statement)) {
      if (!As<SyncTokenType>(assign->var_->GetType())) return;
      AddCut(statement);
      auto call = As<Call>(assign->value_);
      Token token;
      if (IsOp(call, "sync.record")) {
        const auto pipe = RequireSyncPipeKwarg(call, "pipe");
        Row row = completions_[pipe];
        Join(row, gates_[pipe]);
        // A record of a genuinely empty prefix denotes the same satisfied
        // fact as completed. An imported wait makes that prefix nonempty even
        // when this pipe has issued no payload of its own.
        const bool imported = std::any_of(row.begin(), row.end(), [](size_t rank) { return rank != 0; });
        if (payloads_[pipe] || imported) {
          token = records_.size();
          records_.push_back({assign, pipe, row, payloads_[pipe]});
        }
      } else {
        token = Value(assign->value_);
      }
      variables_.emplace(assign->var_.get(), token);
    } else if (auto eval = As<EvalStmt>(statement)) {
      const auto call = As<Call>(eval->expr_);
      if (IsOp(call, "sync.wait")) {
        const auto cut = AddCut(statement);
        const auto token = Value(call->args_[0]);
        if (!token) return;  // No completion obligation, and no consuming event.
        const auto destination = RequireSyncPipeKwarg(call, "dst_pipe");
        const auto& record = records_[*token];
        Row row = starts_[destination];
        Join(row, gates_[destination]);
        Join(row, record.ancestors);
        row[destination] = ++wait_ranks_[destination];
        gates_[destination] = row;
        if (record.pipe == destination) {
          // The wait cut dominates following issues on this pipe. A barrier
          // here also completes payloads issued since the record.
          if ((destination == PipeType::S && scalar_native_order_) || !record.payload) return;
          const bool vec_transfer = allow_vec_transfer_barriers_ &&
                                    function_->func_type_ == FunctionType::AIV &&
                                    (destination == PipeType::MTE2 || destination == PipeType::MTE3);
          CHECK(destination == PipeType::M || destination == PipeType::V || vec_transfer)
              << "LowerSync same-pipe barrier mechanism is unavailable";
          barriers_.emplace(cut, destination);
        } else {
          handoffs_.push_back({*token, eval, destination, wait_ranks_[destination], -1});
        }
      } else {
        const auto found = pipes_.find(call.get());
        CHECK(found != pipes_.end()) << "LowerSync payload pipe/native contract is unavailable";
        const auto pipe = found->second;
        Row start = starts_[pipe];
        Join(start, gates_[pipe]);
        // This is the shared target's qualified scalar order, not a barrier.
        if (pipe == PipeType::S && scalar_native_order_) Join(start, completions_[pipe]);
        starts_[pipe] = start;
        Join(completions_[pipe], start);
        ++payloads_[pipe];
      }
    }
  }
  StmtPtr Flag(const char* name, const FlatPhysicalHandoff& handoff, const Span& span) const {
    const auto call = OpRegistry::GetInstance().Create(
        name, {},
        {{"src_pipe", static_cast<int>(handoff.source)},
         {"dst_pipe", static_cast<int>(handoff.destination)},
         {"event_id", handoff.id},
         {"core_type", std::string(function_->func_type_ == FunctionType::AIV ? "aiv" : "aic")}},
        span);
    return std::make_shared<EvalStmt>(call, span);
  }
};
}  // namespace
bool HasLogicalSync(const FunctionPtr& function) {
  FindLogical logical;
  logical.VisitFunction(function);
  return logical.found;
}
void CheckPhysicalSyncResult(const FunctionPtr& function) {
  // A successful physical result must be standalone executable IR. Looking
  // only for logical calls misses aliases, carries, tuple members and signatures
  // left behind after their token-producing definitions have been erased.
  class PhysicalResult : public IRVisitor {
   public:
    void CheckType(const TypePtr& type, const Span& span) {
      if (!type || !types_.insert(type.get()).second) return;
      INTERNAL_CHECK_SPAN(!As<SyncTokenType>(type), span)
          << "Internal error: physical synchronization left a logical token type";
      if (const auto tuple = As<TupleType>(type))
        for (const auto& member : tuple->types_) CheckType(member, span);
    }
    void VisitExpr(const ExprPtr& expression) override {
      if (!expression || !seen_.insert(expression.get()).second) return;
      CheckType(expression->GetType(), expression->span_);
      IRVisitor::VisitExpr(expression);
    }

   protected:
    void VisitExpr_(const CallPtr& call) override {
      INTERNAL_CHECK_SPAN(GetLogicalSyncKind(call->op_) == LogicalSyncKind::None, call->span_)
          << "Internal error: physical synchronization left a logical operation";
      IRVisitor::VisitExpr_(call);
    }

   private:
    std::set<const Expr*> seen_;
    std::set<const Type*> types_;
  } physical;
  for (const auto& type : function->return_types_) physical.CheckType(type, function->span_);
  physical.VisitFunction(function);
}
void CheckGeneratedLogicalSync(const FunctionPtr& function) {
  std::vector<Diagnostic> diagnostics;
  VerifyLogicalSync(function, diagnostics);
  if (!diagnostics.empty()) {
    INTERNAL_CHECK_SPAN(false, diagnostics.front().span)
        << "Internal error: synchronization insertion produced invalid logical IR: "
        << diagnostics.front().message;
  }
}
namespace {

// #3375 Pass 2 (`OptimizeSync`):
// 1. Forward CFG simplification over SyncTokenType values:
//    - eliminate waits on `sync.completed` / completed aliases,
//    - simplify `sync.join` with completed/identical operands,
//    - eliminate dominated duplicate `(token, dst)` waits,
//    - eliminate intra-bundle FIFO-subsumed waits on the same producer pipe.
// 2. Backward liveness DCE removing dead `sync.record`/`sync.completed`/`sync.join` bindings.
class ForwardSyncOptimizer : public SyncStatementMutator {
 protected:
  StmtPtr VisitStmt_(const SeqStmtsPtr& op) override {
    std::vector<StmtPtr> rewritten;
    rewritten.reserve(op->stmts_.size());
    for (const auto& child : op->stmts_) {
      auto next = VisitStmt(child);
      if (const auto nested = As<SeqStmts>(next)) {
        for (const auto& s : nested->stmts_) rewritten.push_back(s);
      } else {
        rewritten.push_back(std::move(next));
      }
    }
    std::vector<StmtPtr> pruned;
    pruned.reserve(rewritten.size());
    size_t i = 0;
    while (i < rewritten.size()) {
      auto wait_info = ParseWait(rewritten[i]);
      if (!wait_info) {
        pruned.push_back(std::move(rewritten[i++]));
        continue;
      }
      size_t j = i;
      struct BundleWait {
        StmtPtr stmt;
        const Var* tok;
        PipeType dst;
        bool drop = false;
      };
      std::vector<BundleWait> bundle;
      while (j < rewritten.size()) {
        auto info = ParseWait(rewritten[j]);
        if (!info) break;
        bundle.push_back({rewritten[j], info->first.get(), info->second, false});
        ++j;
      }
      // Single reverse pass per (dst_pipe, src_pipe, scope_id) drops earlier dominated waits in O(K).
      std::map<std::tuple<PipeType, PipeType, size_t>, size_t> max_seq_after;
      for (size_t k = bundle.size(); k-- > 0;) {
        const auto rec = local_record_.find(bundle[k].tok);
        if (rec == local_record_.end()) continue;
        const auto key = std::make_tuple(bundle[k].dst, rec->second.pipe, rec->second.scope_id);
        const auto [it, inserted] = max_seq_after.emplace(key, rec->second.seq);
        if (!inserted) {
          if (rec->second.seq < it->second) {
            bundle[k].drop = true;
          } else if (rec->second.seq > it->second) {
            it->second = rec->second.seq;
          }
        }
      }
      for (auto& item : bundle) {
        if (!item.drop) pruned.push_back(std::move(item.stmt));
      }
      i = j;
    }
    return std::make_shared<SeqStmts>(std::move(pruned), op->span_);
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    if (!As<SyncTokenType>(op->var_->GetType())) return op;
    alias_of_.erase(op->var_.get());
    completed_.erase(op->var_.get());
    local_record_.erase(op->var_.get());
    waited_masks_.erase(op->var_.get());
    if (const auto rhs_var = AsVarLike(op->value_)) {
      return BindAlias(op, Canonical(rhs_var));
    }
    if (const auto call = As<Call>(op->value_)) {
      if (IsOp(call, "sync.completed")) {
        completed_.insert(op->var_.get());
        return op;
      }
      if (IsOp(call, "sync.record")) {
        local_record_[op->var_.get()] = {RequireSyncPipeKwarg(call, "pipe"), scope_depth_, record_seq_++};
        return op;
      }
      if (IsOp(call, "sync.join")) {
        const ExprPtr simplified_rhs = SimplifyJoin(call);
        if (const auto v = AsVarLike(simplified_rhs)) {
          return BindAlias(op, v);
        }
        if (IsCompleted(simplified_rhs)) {
          completed_.insert(op->var_.get());
        }
        if (simplified_rhs.get() != op->value_.get()) {
          return std::make_shared<AssignStmt>(op->var_, simplified_rhs, op->span_, op->leading_comments_);
        }
      }
    }
    return op;
  }

  StmtPtr VisitStmt_(const EvalStmtPtr& op) override {
    const auto info = ParseWait(op);
    if (!info) return op;
    const VarPtr root = Canonical(info->first);
    const size_t pipe_idx = static_cast<size_t>(info->second);
    INTERNAL_CHECK(pipe_idx < 32) << "Pipe index out of bitmask range";
    const uint32_t pipe_bit = uint32_t{1} << pipe_idx;
    uint32_t& mask = waited_masks_[root.get()];
    if (completed_.count(root.get()) || (mask & pipe_bit) != 0) {
      return std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, op->span_);
    }
    mask |= pipe_bit;
    if (root.get() != info->first.get()) {
      const auto old_call = As<Call>(op->expr_);
      auto new_call =
          OpRegistry::GetInstance().Create(old_call->op_->name_, {root}, old_call->kwargs_, old_call->span_);
      return std::make_shared<EvalStmt>(std::move(new_call), op->span_, op->leading_comments_);
    }
    return op;
  }

  StmtPtr VisitStmt_(const YieldStmtPtr& op) override {
    bool changed = false;
    std::vector<ExprPtr> values = op->value_;
    for (auto& value : values) {
      if (const auto tok = AsVarLike(value); tok && As<SyncTokenType>(tok->GetType())) {
        const VarPtr root = Canonical(tok);
        if (root.get() != tok.get()) {
          value = root;
          changed = true;
        }
      }
    }
    if (!changed) return op;
    return std::make_shared<YieldStmt>(std::move(values), op->span_, op->leading_comments_);
  }

  StmtPtr VisitStmt_(const IfStmtPtr& op) override {
    const auto saved_waited = waited_masks_;
    const auto saved_completed = completed_;
    const auto saved_aliases = alias_of_;
    scope_depth_ = next_scope_id_++;
    StmtPtr then_body = VisitStmt(op->then_body_);
    const auto then_waited = std::move(waited_masks_);
    waited_masks_ = saved_waited;
    completed_ = saved_completed;
    alias_of_ = saved_aliases;
    std::optional<StmtPtr> else_body;
    if (op->else_body_) {
      scope_depth_ = next_scope_id_++;
      else_body = VisitStmt(*op->else_body_);
    }
    const auto& else_waited = op->else_body_ ? waited_masks_ : saved_waited;
    std::unordered_map<const Var*, uint32_t> intersected;
    for (const auto& [tok, then_mask] : then_waited) {
      const auto eit = else_waited.find(tok);
      if (eit == else_waited.end()) continue;
      const uint32_t merged = then_mask & eit->second;
      if (merged != 0) intersected.emplace(tok, merged);
    }
    waited_masks_ = std::move(intersected);
    completed_ = saved_completed;
    alias_of_ = saved_aliases;
    scope_depth_ = next_scope_id_++;
    return std::make_shared<IfStmt>(op->condition_, then_body, else_body, op->return_vars_, op->span_,
                                    op->leading_comments_);
  }

  StmtPtr VisitStmt_(const ForStmtPtr& op) override {
    const auto saved_waited = waited_masks_;
    const auto saved_completed = completed_;
    const auto saved_aliases = alias_of_;
    waited_masks_.erase(op->loop_var_.get());
    completed_.erase(op->loop_var_.get());
    alias_of_.erase(op->loop_var_.get());
    local_record_.erase(op->loop_var_.get());
    for (const auto& arg : op->iter_args_) {
      waited_masks_.erase(arg.get());
      completed_.erase(arg.get());
      alias_of_.erase(arg.get());
      local_record_.erase(arg.get());
    }
    const size_t outer_scope = next_scope_id_++;
    scope_depth_ = next_scope_id_++;
    StmtPtr body = VisitStmt(op->body_);
    waited_masks_ = saved_waited;
    completed_ = saved_completed;
    alias_of_ = saved_aliases;
    scope_depth_ = outer_scope;
    return std::make_shared<ForStmt>(op->loop_var_, op->start_, op->stop_, op->step_, op->iter_args_, body,
                                     op->return_vars_, op->span_, op->kind_, op->attrs_,
                                     op->leading_comments_, op->hardware_loop_policy_);
  }

  StmtPtr VisitStmt_(const WhileStmtPtr& op) override {
    const auto saved_waited = waited_masks_;
    const auto saved_completed = completed_;
    const auto saved_aliases = alias_of_;
    for (const auto& arg : op->iter_args_) {
      waited_masks_.erase(arg.get());
      completed_.erase(arg.get());
      alias_of_.erase(arg.get());
      local_record_.erase(arg.get());
    }
    const size_t outer_scope = next_scope_id_++;
    scope_depth_ = next_scope_id_++;
    StmtPtr body = VisitStmt(op->body_);
    waited_masks_ = saved_waited;
    completed_ = saved_completed;
    alias_of_ = saved_aliases;
    scope_depth_ = outer_scope;
    return std::make_shared<WhileStmt>(op->condition_, op->iter_args_, body, op->return_vars_, op->span_,
                                       op->leading_comments_);
  }

 private:
  struct RecordInfo {
    PipeType pipe;
    size_t scope_id;
    size_t seq;
  };
  StmtPtr BindAlias(const AssignStmtPtr& assignment, const VarPtr& root) {
    const auto* target = assignment->var_.get();
    alias_of_[target] = root;
    if (completed_.count(root.get())) {
      completed_.insert(target);
    }
    if (const auto record = local_record_.find(root.get()); record != local_record_.end()) {
      local_record_[target] = record->second;
    }
    if (root == assignment->value_) {
      return assignment;
    }
    return std::make_shared<AssignStmt>(assignment->var_, root, assignment->span_,
                                        assignment->leading_comments_);
  }

  bool IsCompleted(const ExprPtr& expression) const {
    if (const auto call = As<Call>(expression)) {
      return IsOp(call, "sync.completed");
    }
    const auto var = AsVarLike(expression);
    return var && completed_.count(var.get()) != 0;
  }

  ExprPtr SimplifyJoin(const ExprPtr& expression) {
    if (const auto var = AsVarLike(expression)) {
      return Canonical(var);
    }
    const auto join = As<Call>(expression);
    if (!join || !IsOp(join, "sync.join")) {
      return expression;
    }
    if (const auto found = simplified_joins_.find(join.get()); found != simplified_joins_.end()) {
      return found->second;
    }
    auto result = SimplifyJoinOperands(join);
    simplified_joins_.emplace(join.get(), result);
    return result;
  }

  ExprPtr SimplifyJoinOperands(const CallPtr& join) {
    auto lhs = SimplifyJoin(join->args_[0]);
    auto rhs = SimplifyJoin(join->args_[1]);
    if (IsCompleted(rhs) || lhs == rhs) {
      return lhs;
    }
    if (IsCompleted(lhs)) {
      return rhs;
    }
    if (lhs == join->args_[0] && rhs == join->args_[1]) {
      return join;
    }
    return OpRegistry::GetInstance().Create(join->op_->name_, {std::move(lhs), std::move(rhs)}, join->kwargs_,
                                            join->span_);
  }

  VarPtr Canonical(VarPtr v) const {
    while (v) {
      const auto it = alias_of_.find(v.get());
      if (it == alias_of_.end() || it->second.get() == v.get()) break;
      v = it->second;
    }
    return v;
  }
  static std::optional<std::pair<VarPtr, PipeType>> ParseWait(const StmtPtr& stmt) {
    const auto eval = As<EvalStmt>(stmt);
    const auto call = eval ? As<Call>(eval->expr_) : nullptr;
    if (!call || !IsOp(call, "sync.wait") || call->args_.empty()) return std::nullopt;
    const auto tok = AsVarLike(call->args_[0]);
    if (!tok) return std::nullopt;
    return std::make_pair(tok, RequireSyncPipeKwarg(call, "dst_pipe"));
  }
  std::unordered_map<const Var*, uint32_t> waited_masks_;
  std::unordered_set<const Var*> completed_;
  std::unordered_map<const Var*, RecordInfo> local_record_;
  std::unordered_map<const Var*, VarPtr> alias_of_;
  // The verified input owns the keys for this whole function rewrite. Each
  // operand has one SSA binding in every scope where the join can occur, so
  // the alias/completed facts for a pure join are independent of the use site.
  // A record is processed per assignment because its capture depends on position.
  std::unordered_map<const Call*, ExprPtr> simplified_joins_;
  size_t record_seq_ = 0;
  size_t scope_depth_ = 0;
  size_t next_scope_id_ = 1;
};

bool CanEraseTokenDefinition(const AssignStmtPtr& assignment) {
  if (!As<SyncTokenType>(assignment->var_->GetType())) {
    return false;
  }
  if (const auto call = As<Call>(assignment->value_)) {
    const auto kind = GetLogicalSyncKind(call->op_);
    return kind == LogicalSyncKind::Completed || kind == LogicalSyncKind::Record ||
           kind == LogicalSyncKind::Join;
  }
  return static_cast<bool>(AsVarLike(assignment->value_));
}

class SyncLivenessCollector : public IRVisitor {
 public:
  std::unordered_set<const Var*> Solve(const StmtPtr& body) {
    // Collect removable definitions and seed the worklist with references from
    // statements that will remain, including yields and loop initializers.
    VisitStmt(body);
    while (!pending_.empty()) {
      const auto* variable = pending_.front();
      pending_.pop_front();
      if (const auto definition = definitions_.find(variable); definition != definitions_.end()) {
        VisitExpr(definition->second);
      }
    }
    return std::move(live_);
  }

  void VisitExpr(const ExprPtr& expression) override {
    // Every reached expression contributes its token references to the same
    // live set. Deferring removable RHSs avoids marking a dead use as reached.
    if (expression && reached_.insert(expression.get()).second) {
      IRVisitor::VisitExpr(expression);
    }
  }

 protected:
  void VisitVarLike_(const VarPtr& variable) override {
    if (As<SyncTokenType>(variable->GetType()) && live_.insert(variable.get()).second) {
      pending_.push_back(variable.get());
    }
    IRVisitor::VisitVarLike_(variable);
  }

  void VisitStmt_(const AssignStmtPtr& assignment) override {
    if (CanEraseTokenDefinition(assignment)) {
      definitions_.emplace(assignment->var_.get(), assignment->value_);
    } else {
      IRVisitor::VisitStmt_(assignment);
    }
  }

 private:
  std::unordered_set<const Var*> live_;
  std::unordered_set<const Expr*> reached_;
  std::unordered_map<const Var*, ExprPtr> definitions_;
  std::deque<const Var*> pending_;
};

class DeadSyncTokenEraser : public SyncStatementMutator {
 public:
  explicit DeadSyncTokenEraser(std::unordered_set<const Var*> live) : live_(std::move(live)) {}

 protected:
  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    if (CanEraseTokenDefinition(op) && !live_.count(op->var_.get())) {
      return Empty(op->span_);
    }
    return op;
  }

 private:
  std::unordered_set<const Var*> live_;
};

}  // namespace

FunctionPtr OptimizeLogicalSync(const FunctionPtr& function) {
  CheckLogicalSync(function);
  if (!HasLogicalSync(function)) return function;
  StmtPtr simplified = ForwardSyncOptimizer().VisitStmt(function->body_);
  std::unordered_set<const Var*> live = SyncLivenessCollector().Solve(simplified);
  StmtPtr cleaned = DeadSyncTokenEraser(std::move(live)).VisitStmt(simplified);
  if (cleaned == function->body_) return function;
  auto result = std::make_shared<Function>(
      function->name_, function->params_, function->param_directions_, function->return_types_, cleaned,
      function->span_, function->func_type_, function->level_, function->role_, function->attrs_,
      function->requires_runtime_binding_, function->ir_stage_);
  CheckLogicalSync(result);
  return result;
}

std::vector<uint8_t> FreezeFiniteLogicalSyncPlan(const FunctionPtr& owner, const std::string& target,
                                                 const std::optional<std::vector<int>>& eligible) {
  CheckLogicalSync(owner);
  RequireBufferSyncScalarLayout(owner);
  RequireBufferRuntimeValid(owner);
  const auto payloads = StripTokens().VisitFunction(owner);
  auto plan = FiniteLowering(owner, ImportSyncPayloads(payloads, target), target, eligible).Freeze();
  return SerializeFlatPhysicalSyncPlan(owner, plan);
}

PhysicalSyncRealization EmitFiniteLogicalSyncPlan(const FunctionPtr& owner, const std::string& target,
                                                  const std::optional<std::vector<int>>& eligible,
                                                  const std::vector<uint8_t>& data) {
  const auto plan = RebindFlatPhysicalSyncPlan(owner, data);
  CHECK(plan.resources.target == target) << "Physical synchronization plan target differs from lowering";
  CheckLogicalSync(owner);
  RequireBufferSyncScalarLayout(owner);
  RequireBufferRuntimeValid(owner);
  const auto payloads = StripTokens().VisitFunction(owner);
  auto physical = FiniteLowering(owner, ImportSyncPayloads(payloads, target), target, eligible).Run(plan);
  CheckPhysicalSyncResult(physical.function);
  return physical;
}

namespace {
class OriginalScalarDefinitions : public IRVisitor {
 public:
  std::unordered_set<const Var*> variables;
  void VisitExpr(const ExprPtr&) override {}

 private:
  void VisitStmt_(const AssignStmtPtr& statement) override { variables.insert(statement->var_.get()); }
};

// Only materializer-created scalar definitions may be expanded. They were
// already qualified on this arm. Each use will stay within that arm's guard.
class ExpandCommandSelectors : public IRMutator {
 public:
  explicit ExpandCommandSelectors(const FunctionPtr& source) { originals_.VisitFunction(source); }

  bool Observe(const StmtPtr& statement) {
    const auto assignment = As<AssignStmt>(statement);
    if (!assignment || originals_.variables.count(assignment->var_.get())) {
      return false;
    }
    CHECK(IsSyncPredicateScalar(assignment->value_)) << "Scalar case has a generated nonselector definition";
    CheckSyncScalarReadiness(assignment->value_, [](const VarPtr&) { return true; });
    CHECK(definitions_.emplace(assignment->var_.get(), VisitExpr(assignment->value_)).second)
        << "Scalar case selector has multiple definitions";
    return true;
  }

 private:
  OriginalScalarDefinitions originals_;
  std::unordered_map<const Var*, ExprPtr> definitions_;
  ExprPtr VisitExpr_(const VarPtr& variable) override {
    const auto found = definitions_.find(variable.get());
    return found == definitions_.end() ? variable : found->second;
  }
};

class ScalarSyncCaseFusion {
 public:
  ScalarSyncCaseFusion(ExprPtr active, const FunctionPtr& positive, const FunctionPtr& zero,
                       const SyncSchedulePolicy& policy)
      : active_(std::move(active)), positive_(positive), zero_(zero), policy_(policy) {}
  StmtPtr Merge(const StmtPtr& active, const StmtPtr& skipped) {
    const auto left = Statements(active), right = Statements(skipped);
    size_t a = 0, b = 0;
    std::vector<StmtPtr> output;
    while (a < left.size() || b < right.size()) {
      std::vector<StmtPtr> before, after;
      auto collect = [&](const auto& statements, auto& position, auto& commands, auto& definitions) {
        while (position < statements.size()) {
          const auto& statement = statements[position];
          if (definitions.Observe(statement)) {
            ++position;
            continue;
          }
          if (!CommandOnly(statement)) {
            break;
          }
          commands.push_back(definitions.VisitStmt(statement));
          ++position;
        }
      };
      collect(left, a, before, positive_);
      collect(right, b, after, zero_);
      for (auto& command : after) {
        command = rename_.VisitStmt(command);
      }
      AddCommands(before, after, output, active->span_);
      if (a < left.size() && OptionalTrim(left[a])) {
        output.push_back(Choose(positive_.VisitStmt(left[a++]), nullptr));
        continue;
      }
      if (a == left.size() && b == right.size()) {
        break;
      }
      CHECK(a < left.size() && b < right.size()) << "Scalar cases have different original payloads";
      output.push_back(Match(left[a++], right[b++]));
    }
    return SeqStmts::Flatten(std::move(output), active->span_);
  }

 private:
  class Rename : public IRMutator {
   public:
    std::unordered_map<const Var*, VarPtr> variables;

   private:
    ExprPtr VisitExpr_(const VarPtr& variable) override {
      const auto found = variables.find(variable.get());
      return found == variables.end() ? variable : found->second;
    }
  } rename_;

  ExprPtr active_;
  ExpandCommandSelectors positive_, zero_;
  const SyncSchedulePolicy& policy_;
  size_t loop_depth_ = 0;
  size_t duplicated_payloads_ = 0, duplicated_control_ = 0;
  std::unordered_map<const Stmt*, bool> command_only_;

  static std::vector<StmtPtr> Statements(const StmtPtr& statement) {
    const auto flattened = SeqStmts::Flatten({statement}, statement->span_);
    const auto sequence = As<SeqStmts>(flattened);
    return sequence ? sequence->stmts_ : std::vector<StmtPtr>{flattened};
  }
  bool CommandOnly(const StmtPtr& statement) {
    if (const auto found = command_only_.find(statement.get()); found != command_only_.end()) {
      return found->second;
    }
    const auto small = [&]() {
      if (const auto eval = As<EvalStmt>(statement)) {
        const auto call = As<Call>(eval->expr_);
        if (IsOp(call, "system.set_flag") || IsOp(call, "system.wait_flag")) {
          return true;
        }
        for (const auto pipe : {PipeType::MTE2, PipeType::MTE1, PipeType::M, PipeType::FIX}) {
          if (IsOp(call, RequireLocalSyncBarrier(pipe, FunctionType::AIC))) {
            return true;
          }
        }
        return false;
      }
      if (const auto sequence = As<SeqStmts>(statement)) {
        return std::all_of(sequence->stmts_.begin(), sequence->stmts_.end(),
                           [&](const auto& item) { return CommandOnly(item); });
      }
      if (const auto branch = As<IfStmt>(statement)) {
        return branch->return_vars_.empty() && CommandOnly(branch->then_body_) &&
               (!branch->else_body_ || CommandOnly(*branch->else_body_));
      }
      return false;
    }();
    command_only_.emplace(statement.get(), small);
    return small;
  }
  bool OptionalTrim(const StmtPtr& statement) {
    const auto branch = As<IfStmt>(statement);
    if (!branch || branch->else_body_ || !branch->return_vars_.empty()) {
      return false;
    }
    size_t stores = 0;
    for (const auto& child : Statements(branch->then_body_)) {
      if (CommandOnly(child) || As<YieldStmt>(child)) {
        continue;
      }
      const auto eval = As<EvalStmt>(child);
      const auto call = eval ? As<Call>(eval->expr_) : nullptr;
      if (IsOp(call, "buffer.set_validshape")) {
        continue;
      }
      if (!IsOp(call, "buffer.store") || call->args_.empty() ||
          !backend::IsBufferAccRowTrimDescriptor(As<BufferType>(call->args_[0]->GetType()))) {
        return false;
      }
      ++stores;
    }
    return stores == 1;
  }
  StmtPtr Choose(const StmtPtr& positive, const StmtPtr& zero) const {
    const auto span = positive ? positive->span_ : zero->span_;
    if (!positive) {
      return std::make_shared<IfStmt>(std::make_shared<Not>(active_, DataType::BOOL, span), zero,
                                      std::nullopt, std::vector<VarPtr>{}, span);
    }
    return std::make_shared<IfStmt>(active_, positive, zero ? std::optional<StmtPtr>(zero) : std::nullopt,
                                    std::vector<VarPtr>{}, span);
  }
  StmtPtr ShareCommandPredicate(const StmtPtr& positive, const StmtPtr& zero) {
    const auto first = As<IfStmt>(positive);
    const auto second = As<IfStmt>(zero);
    if (!first || !second || !structural_equal(first->condition_, second->condition_)) {
      return Choose(positive, zero);
    }
    // The predicate is read at this cut in both cases. Test it once before
    // selecting the script, and retain each arm's original command order.
    auto result = MutableCopy(first);
    std::vector<StmtPtr> then_commands, else_commands;
    AddCommands(Statements(first->then_body_), Statements(second->then_body_), then_commands, first->span_);
    AddCommands(first->else_body_ ? Statements(*first->else_body_) : std::vector<StmtPtr>{},
                second->else_body_ ? Statements(*second->else_body_) : std::vector<StmtPtr>{}, else_commands,
                first->span_);
    result->then_body_ = SeqStmts::Flatten(std::move(then_commands), first->span_);
    result->else_body_ =
        else_commands.empty()
            ? std::nullopt
            : std::optional<StmtPtr>(SeqStmts::Flatten(std::move(else_commands), first->span_));
    return result;
  }
  void AddCommands(const std::vector<StmtPtr>& left, const std::vector<StmtPtr>& right,
                   std::vector<StmtPtr>& output, const Span& span) {
    size_t first = 0, a = left.size(), b = right.size();
    while (first < a && first < b && structural_equal(left[first], right[first])) {
      output.push_back(left[first++]);
    }
    size_t suffix = 0;
    while (a > first && b > first && structural_equal(left[a - 1], right[b - 1])) {
      --a;
      --b;
      ++suffix;
    }
    auto range = [&](const auto& statements, size_t end) -> StmtPtr {
      return end > first
                 ? SeqStmts::Flatten(
                       std::vector<StmtPtr>(statements.begin() + first, statements.begin() + end), span)
                 : nullptr;
    };
    if (a > first || b > first) {
      // Both plans execute their own script at this original cut. Equal
      // commands outside the divergent middle run once, in original order.
      output.push_back(ShareCommandPredicate(range(left, a), range(right, b)));
    }
    output.insert(output.end(), left.end() - suffix, left.end());
  }
  // A case switch outside a loop trades static code for fewer repeated
  // choices. Keep the outer shared frame, and debit the added payload and
  // control against the existing growth budget.
  bool SelectRepeatedRegion(const ForStmtPtr& left, const ForStmtPtr& right) {
    if (policy_.no_clone || !loop_depth_) {
      return false;
    }
    const auto start = As<ConstInt>(left->start_), stop = As<ConstInt>(left->stop_),
               step = As<ConstInt>(left->step_);
    if (!start || !stop || !step || step->value_ <= 0 || start->value_ >= stop->value_) {
      return false;
    }
    const __int128 count = 1 + (__int128(stop->value_) - start->value_ - 1) / step->value_;
    if (count < 2) {
      return false;
    }
    struct Sites : IRVisitor {
      size_t payloads = 0, guards = 0;
      void VisitExpr(const ExprPtr&) override {}
      void VisitStmt_(const IfStmtPtr& branch) override {
        ++guards;
        IRVisitor::VisitStmt_(branch);
      }
      void VisitStmt_(const EvalStmtPtr& statement) override {
        const auto call = As<Call>(statement->expr_);
        const auto entry = call ? LookupOpEntry(call->op_) : nullptr;
        if (entry && entry->GetIRStage() == OpIRStage::Buffer && !IsOp(call, "buffer.set_validshape")) {
          ++payloads;
        }
      }
    } positive, zero;
    positive.VisitStmt(left->body_);
    zero.VisitStmt(right->body_);
    // Guard counts differ only when the two scripts have divergent work.
    // This forecast is a source-size heuristic, not a claim about cycles.
    const auto payloads = std::max(positive.payloads, zero.payloads);
    const int64_t difference =
        static_cast<int64_t>(std::max(positive.guards, zero.guards) - std::min(positive.guards, zero.guards));
    if (!payloads || !difference || count * difference <= payloads ||
        payloads > policy_.max_extra_payload_sites - duplicated_payloads_) {
      return false;
    }
    const auto control = physical::ExpandedSyncScheduleNodes({right});
    if (!control || *control >= policy_.max_extra_control_nodes - duplicated_control_) {
      return false;
    }
    duplicated_payloads_ += payloads;
    duplicated_control_ += *control + 1;
    return true;
  }
  StmtPtr Match(const StmtPtr& positive, const StmtPtr& zero) {
    auto left = [&](const ExprPtr& expression) { return positive_.VisitExpr(expression); };
    auto right = [&](const ExprPtr& expression) { return rename_.VisitExpr(zero_.VisitExpr(expression)); };
    if (const auto a = As<AssignStmt>(positive)) {
      const auto b = As<AssignStmt>(zero);
      CHECK(b && structural_equal(a->var_->GetType(), b->var_->GetType()) &&
            structural_equal(left(a->value_), right(b->value_)) &&
            rename_.variables.emplace(b->var_.get(), a->var_).second)
          << "Scalar cases have different original definitions";
    } else if (const auto a = As<ForStmt>(positive)) {
      const auto b = As<ForStmt>(zero);
      CHECK(b && a->kind_ == b->kind_ && a->hardware_loop_policy_ == b->hardware_loop_policy_ &&
            a->iter_args_.empty() && b->iter_args_.empty() && a->return_vars_.empty() &&
            b->return_vars_.empty() && a->attrs_.empty() && b->attrs_.empty() &&
            structural_equal(left(a->start_), right(b->start_)) &&
            structural_equal(left(a->stop_), right(b->stop_)) &&
            structural_equal(left(a->step_), right(b->step_)) &&
            structural_equal(a->loop_var_->GetType(), b->loop_var_->GetType()))
          << "Scalar cases have different original loop frames";
      if (SelectRepeatedRegion(a, b)) {
        return Choose(positive_.VisitStmt(a), rename_.VisitStmt(zero_.VisitStmt(b)));
      }
      CHECK(rename_.variables.emplace(b->loop_var_.get(), a->loop_var_).second)
          << "Scalar cases have repeated loop frame definitions";
      auto loop = MutableCopy(a);
      ++loop_depth_;
      loop->body_ = Merge(a->body_, b->body_);
      --loop_depth_;
      return loop;
    } else if (const auto a = As<IfStmt>(positive)) {
      const auto b = As<IfStmt>(zero);
      CHECK(b && a->return_vars_.empty() && b->return_vars_.empty() &&
            a->else_body_.has_value() == b->else_body_.has_value() &&
            structural_equal(left(a->condition_), right(b->condition_)))
          << "Scalar cases have different original control";
      auto branch = MutableCopy(a);
      branch->then_body_ = Merge(a->then_body_, b->then_body_);
      if (a->else_body_) {
        branch->else_body_ = Merge(*a->else_body_, *b->else_body_);
      }
      return branch;
    } else {
      CHECK(structural_equal(positive_.VisitStmt(positive), rename_.VisitStmt(zero_.VisitStmt(zero))))
          << "Scalar cases have different original cuts";
    }
    return positive_.VisitStmt(positive);
  }
};

LoweredLogicalSync FinishEmittedLowering(PhysicalSyncRealization result, const SyncSchedulePolicy& policy,
                                        const std::string& target, const SyncParameterBounds& parameters,
                                        std::optional<std::pair<int64_t, int64_t>> blocks,
                                        const SyncNativeReservations& reservations) {
  result.function = policy.defer_fixed_recolor
                        ? FoldEquivalentSyncBranches(result.function, target, &result, /*final_encoding=*/true)
                        : FoldVerifiedSyncBranches(result.function, target, &result, parameters, blocks,
                                                   reservations);
  CheckPhysicalSyncResult(result.function);
  FinishSyncScheduleReceipt(result.function, result, policy);
  LoweredLogicalSync lowered{
      result.function, result.schedule_emitted_set_sites, result.schedule_emitted_wait_sites, {}};
  lowered.physical_cases.push_back(std::move(result));
  return lowered;
}
}  // namespace

LoweredLogicalSync LowerLogicalSync(const FunctionPtr& function, const std::string& target,
                                    const std::optional<std::vector<int>>& eligible_ids,
                                    const SyncParameterBounds& parameters,
                                    std::optional<std::pair<int64_t, int64_t>> blocks,
                                    const SyncSchedulePolicy& requested_policy,
                                    SyncExternalPolicy external_policy, std::optional<int64_t> launch_count,
                                    const SyncNativeReservations& extra_reservations, bool dry_run_only,
                                    bool complete_invocation, bool retained_vector_child,
                                    const GmAliasPartition* gm) {
  auto policy = requested_policy;
  const bool experimental = policy.mode == physical::kExperimentalLoopPhaseMode;
  if (experimental) {
    policy.max_extra_payload_sites = std::min<size_t>(56, policy.max_extra_payload_sites);
    policy.max_extra_control_nodes = std::min<size_t>(4096, policy.max_extra_control_nodes);
    // Hold the directional allocation and event IDs fixed in both test arms.
    policy.defer_fixed_recolor = true;
  }
  CheckLogicalSync(function);
  CheckSyncNativeReservations(function, target, extra_reservations);
  RequireBufferSyncScalarLayout(function);
  RequireBufferRuntimeValid(function);
  if (function->HasAttr(kLogicalSyncNonzeroParameter)) {
    const auto position = function->GetAttr<int>(kLogicalSyncNonzeroParameter);
    CHECK(function->func_type_ == FunctionType::AIC && position >= 0 &&
          static_cast<size_t>(position) < function->params_.size())
        << "Scalar synchronization case has no original formal";
    const auto parameter = static_cast<size_t>(position);
    const auto bounds = parameters.find(parameter);
    const auto sequence = As<SeqStmts>(function->body_);
    CHECK(bounds != parameters.end() && bounds->second.first >= 0 &&
          bounds->second.first <= bounds->second.second && sequence && sequence->stmts_.size() == 2 &&
          As<ReturnStmt>(sequence->stmts_.back()))
        << "Scalar synchronization cases lack a complete nonnegative invocation domain";
    const auto branch = As<IfStmt>(sequence->stmts_.front());
    const auto condition = branch ? As<Gt>(branch->condition_) : nullptr;
    const auto zero = condition ? As<ConstInt>(condition->right_) : nullptr;
    CHECK(branch && branch->else_body_ && branch->return_vars_.empty() && condition &&
          condition->left_ == function->params_[parameter] && zero && zero->value_ == 0)
        << "Scalar synchronization cases require the original nonzero guard";
    auto lower = [&](const StmtPtr& body, bool positive, const SyncSchedulePolicy& arm_policy,
                     FunctionPtr* source = nullptr) {
      const auto seq = As<SeqStmts>(body);
      CHECK(seq && !seq->stmts_.empty()) << "Missing scalar invocation arm";
      auto statements = seq->stmts_;
      if (const auto yield = As<YieldStmt>(statements.back()); yield && yield->value_.empty()) {
        statements.pop_back();
      }
      statements.push_back(sequence->stmts_.back());
      auto arm = std::make_shared<Function>(*function);
      arm->body_ = std::make_shared<SeqStmts>(std::move(statements), body->span_);
      arm->attrs_.erase(
          std::remove_if(arm->attrs_.begin(), arm->attrs_.end(),
                         [](const auto& attr) { return attr.first == kLogicalSyncNonzeroParameter; }),
          arm->attrs_.end());
      auto refined = parameters;
      if (positive) {
        refined.at(parameter).first = 1;
      } else {
        refined.at(parameter).second = 0;
      }
      if (source) {
        *source = arm;
      }
      return LowerLogicalSync(arm, target, eligible_ids, refined, blocks, arm_policy, external_policy,
                              launch_count, extra_reservations, dry_run_only, complete_invocation,
                              retained_vector_child, gm);
    };
    if (bounds->second.first > 0) {
      return lower(branch->then_body_, true, policy);
    }
    if (bounds->second.second == 0) {
      return lower(*branch->else_body_, false, policy);
    }
    // Each case has its own physical proof. Share the surrounding payload
    // skeleton while keeping hot, divergent command scripts in their loops.
    auto bind = [&](const SyncSchedulePolicy& arm_policy) {
      FunctionPtr positive_source, skipped_source;
      auto unfused = arm_policy;
      unfused.defer_fixed_recolor = true;
      // Case fusion still requires the original common payload shape. The
      // experimental phase chooser cannot charge separately materialized arms.
      if (experimental) unfused.no_clone = true;
      auto positive = lower(branch->then_body_, true, unfused, &positive_source);
      auto skipped = lower(*branch->else_body_, false, unfused, &skipped_source);
      FunctionPtr physical = function;
      auto sets = positive.set_sites + skipped.set_sites;
      auto waits = positive.wait_sites + skipped.wait_sites;
      if (!dry_run_only) {
        auto shared = MutableCopy(positive.function);
        shared->body_ = ScalarSyncCaseFusion(branch->condition_, positive_source, skipped_source, arm_policy)
                            .Merge(positive.function->body_, skipped.function->body_);
        auto& receipt = positive.physical_cases.front();
        physical = FoldEquivalentSyncBranches(shared, target, &receipt, /*final_encoding=*/true);
        if (!arm_policy.defer_fixed_recolor && blocks) {
          std::vector<PhysicalSyncRealization*> cases;
          for (auto& item : positive.physical_cases) cases.push_back(&item);
          for (auto& item : skipped.physical_cases) cases.push_back(&item);
          physical = sync::physical::PreferFixedScheduleEncoding(function, physical, target, *blocks, cases,
                                                                  parameters);
        }
        if (!arm_policy.defer_fixed_recolor) {
          physical = FoldVerifiedSyncBranches(physical, target, &receipt, parameters, blocks, extra_reservations,
                                              /*incumbent_already_encoded=*/true);
        }
        CheckPhysicalSyncResult(physical);
        FinishSyncScheduleReceipt(physical, receipt, arm_policy);
        sets = receipt.schedule_emitted_set_sites;
        waits = receipt.schedule_emitted_wait_sites;
      }
      positive.physical_cases.insert(positive.physical_cases.end(),
                                     std::make_move_iterator(skipped.physical_cases.begin()),
                                     std::make_move_iterator(skipped.physical_cases.end()));
      if (!dry_run_only) {
        // Case receipts own allocation evidence, while the shared function is
        // returned once above them. No independently materialized arm remains
        // the script for its case after payload fusion and joint recoloring.
        for (size_t i = 0; i < positive.physical_cases.size(); ++i) {
          auto& item = positive.physical_cases[i];
          item.function.reset();
          if (i == 0) continue;
          item.schedule_emitted_payload_sites = 0;
          item.schedule_emitted_control_nodes = 0;
          item.schedule_emitted_if_sites = 0;
          item.schedule_emitted_set_sites = 0;
          item.schedule_emitted_wait_sites = 0;
          item.schedule_emitted_barrier_sites = 0;
        }
      }
      return LoweredLogicalSync{physical, sets, waits, std::move(positive.physical_cases)};
    };
    try {
      return bind(policy);
    } catch (const pypto::ValueError&) {
      if (policy.no_clone || dry_run_only) {
        throw;
      }
      // Independent case specialization can produce different loop shapes.
      // Retry with original loop frames so the same two exact scripts can
      // share payload cuts without relying on that specialization.
      auto guarded = policy;
      guarded.mode = "guarded";
      guarded.no_clone = true;
      return bind(guarded);
    }
  }
  if (!HasLogicalSync(function)) {
    if (dry_run_only) return {function, 0, 0, {}};
    PhysicalSyncRealization result;
    result.function = function;
    CheckPhysicalSyncResult(result.function);
    FinishSyncScheduleReceipt(function, result, policy);
    // Existing physical commands are described by the receipt. They are not
    // evidence that this pass realized a logical plan or acquired ownership.
    return {function, 0, 0, {std::move(result)}};
  }
  FindLogical(true).VisitFunction(function);
  const bool closed_syntax = HasOnlyClosedPrefixSyntax(function);
  const auto analysis = function->GetAttr<std::string>(kAttrAutosyncAnalysisPolicy);
  const bool finite_vec = analysis == kExactFiniteVecPolicy;
  const bool region_sequence = analysis == kRegionSequencePolicy;
  const auto bind_finite = [&]() -> LoweredLogicalSync {
    const bool optimize_boundaries =
        policy.boundary_motion &&
        (policy.mode == "auto" || policy.mode == "auto_boundary" || policy.mode == "boundary");
    auto result = BindFiniteVecCaptures(
        function, target, blocks,
        [&](const auto& flat, auto input) {
          return FiniteLowering(flat, std::move(input), target, eligible_ids, extra_reservations,
                                /*allow_vec_transfer_barriers=*/true)
              .Freeze();
        },
        eligible_ids, optimize_boundaries, dry_run_only ? SyncSchedulePolicy{} : policy);
    if (dry_run_only) {
      return {function, result.set_sites, result.wait_sites, {std::move(result)}};
    }
    return FinishEmittedLowering(std::move(result), policy, target, parameters, blocks, extra_reservations);
  };
  const auto bind_closed = [&]() -> std::optional<LoweredLogicalSync> {
    if (auto closed = TryLowerClosedPrefixSync(function, target, eligible_ids, extra_reservations, parameters,
                                               blocks, nullptr, dry_run_only ? SyncSchedulePolicy{} : policy,
                                               complete_invocation && !dry_run_only, gm)) {
      if (!dry_run_only) {
        auto compact_policy = policy;
        if (experimental) compact_policy.no_clone = true;
        auto compact = CompactBoundStructuredChain(closed->function, target, parameters, blocks,
                                                   compact_policy, *closed);
        if (compact != closed->function) {
          closed->function = FoldEquivalentSyncBranches(compact, target, &*closed);
        }
      }
      if (finite_vec || region_sequence) {
        RequireFiniteVecGuardScope(closed->function);
      }
      if (dry_run_only) {
        return LoweredLogicalSync{closed->function, closed->set_sites, closed->wait_sites, {}};
      }
      return FinishEmittedLowering(std::move(*closed), policy, target, parameters, blocks, extra_reservations);
    }
    return std::nullopt;
  };
  if (region_sequence) {
    // The composer checked the order of the closed-prefix binder's optional
    // reuse repair. Both staged and fused lowering must bind that protocol.
    auto closed = bind_closed();
    CHECK(closed) << "Regional sequence requires its original closed-prefix token protocol";
    return std::move(*closed);
  }
  if (function->GetAttr<bool>(kFiniteVecRepeatedMasks) || function->GetAttr<bool>(kFiniteVecScalarScans))
    return bind_finite();
  // A complete finite owner can allocate its actual record/wait occurrences
  // directly. The allocator proves consumption before every same-ID reuse.
  // Partial regions also owe their parent a composable resource summary.
  if (finite_vec && complete_invocation && closed_syntax) {
    try {
      return bind_finite();
    } catch (const pypto::ValueError&) {
      if (auto closed = bind_closed()) return std::move(*closed);
      throw;
    }
  }
  if (closed_syntax) {
    if (auto closed = bind_closed()) return std::move(*closed);
  }
  if (finite_vec) return bind_finite();
  class Structure : public IRVisitor {
   public:
    bool loop = false;

   protected:
    void VisitStmt_(const ForStmtPtr&) override { loop = true; }
    void VisitExpr(const ExprPtr&) override {}
  } structure;
  structure.VisitFunction(function);
  if (structure.loop) {
    auto result = LowerStructuredLogicalSync(function, target, eligible_ids, parameters, blocks, policy,
                                             external_policy, launch_count, extra_reservations, dry_run_only,
                                             retained_vector_child);
    if (!dry_run_only) {
      CheckPhysicalSyncResult(result.function);
      // All invocation cases share one emitted body. Its first receipt counts
      // the literal commands after loop specialization and guard folding.
      // The construction counts can be zero even when that body owns events.
      INTERNAL_CHECK(!result.physical_cases.empty());
      const auto& emitted = result.physical_cases.front();
      result.set_sites = emitted.schedule_emitted_set_sites;
      result.wait_sites = emitted.schedule_emitted_wait_sites;
    }
    return result;
  }
  auto stripped = StripTokens().VisitFunction(function);
  // No storage-demand importer or GM partition authorizes this lowering.
  // Actual token uses, including manually supplied ordering, are authoritative.
  auto input = ImportSyncPayloads(stripped, target, parameters, blocks, external_policy);
  auto result =
      FiniteLowering(function, std::move(input), target, eligible_ids, extra_reservations).Run(dry_run_only);
  if (dry_run_only) {
    return {result.function, result.set_sites, result.wait_sites, {std::move(result)}};
  }
  return FinishEmittedLowering(std::move(result), policy, target, parameters, blocks, extra_reservations);
}
}  // namespace pypto::ir::sync
