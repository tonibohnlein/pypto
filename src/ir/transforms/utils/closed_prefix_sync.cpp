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

#include "src/ir/transforms/utils/closed_prefix_sync.h"

#include <algorithm>
#include <array>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/core/any_cast.h"
#include "pypto/core/logging.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/serialization/deserializer.h"
#include "pypto/ir/serialization/serializer.h"
#include "pypto/ir/sync.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/utils/buffer_runtime_valid_analysis.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/verifier/sync.h"
#include "src/ir/transforms/utils/conservative_sync_dataflow.h"
#include "src/ir/transforms/utils/exact_sync_chain.h"
#include "src/ir/transforms/utils/fold_uniform_sync_branches.h"
#include "src/ir/transforms/utils/physical_sync_allocation.h"
#include "src/ir/transforms/utils/physical_sync_plan.h"
#include "src/ir/transforms/utils/physical_sync_schedule.h"
#include "src/ir/transforms/utils/reader_sync_placement.h"
#include "src/ir/transforms/utils/regional_reader_sync.h"
#include "src/ir/transforms/utils/regional_sync_handoff.h"
#include "src/ir/transforms/utils/retained_sync_child.h"
#include "src/ir/transforms/utils/rotating_prefix_sync.h"
#include "src/ir/transforms/utils/staged_sync_plan.h"
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"
#include "src/ir/transforms/utils/sync_resource_contract.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"
#include "src/ir/transforms/utils/sync_transform_common.h"
#include "src/ir/transforms/utils/token_sync_lowering.h"

namespace pypto::ir::sync {

const char* RequireLocalSyncBarrier(PipeType pipe, FunctionType core) {
  return backend::RequireLocalSyncBarrierOp("a2a3", core, pipe);
}

namespace {
constexpr size_t kRelayPipeCount = 7;  // MTE1..FIX.
using RelayMask = uint32_t;
using RelayMatrix = std::array<RelayMask, kRelayPipeCount>;

RelayMask RelayPipeBit(PipeType pipe) {
  if (pipe == PipeType::ALL) return (RelayMask{1} << kRelayPipeCount) - 1;
  const int index = static_cast<int>(pipe);
  if (index < 0 || static_cast<size_t>(index) >= kRelayPipeCount) return 0;
  return RelayMask{1} << static_cast<size_t>(index);
}

RelayMatrix IdentityRelay() {
  RelayMatrix m{};
  for (size_t i = 0; i < kRelayPipeCount; ++i) m[i] = RelayMask{1} << i;
  return m;
}

RelayMatrix IntersectRelay(const RelayMatrix& a, const RelayMatrix& b) {
  RelayMatrix out{};
  for (size_t i = 0; i < kRelayPipeCount; ++i) out[i] = a[i] & b[i];
  return out;
}

RelayMask RelayReach(const RelayMatrix& matrix, RelayMask sources) {
  RelayMask reached = 0;
  for (size_t i = 0; i < kRelayPipeCount; ++i) {
    if ((sources & (RelayMask{1} << i)) != 0) {
      reached |= matrix[i];
    }
  }
  return reached;
}

RelayMatrix ComposeRelay(const RelayMatrix& first, const RelayMatrix& second) {
  RelayMatrix out{};
  for (size_t i = 0; i < kRelayPipeCount; ++i) {
    out[i] = first[i] | RelayReach(second, first[i]);
  }
  return out;
}

void ApplyCapturedRelayEdge(RelayMatrix& matrix, const RelayMatrix& captured, RelayMask source,
                            RelayMask destination) {
  for (size_t i = 0; i < kRelayPipeCount; ++i) {
    if ((captured[i] & source) != 0) {
      matrix[i] |= destination;
    }
  }
}

struct SeqWaitEdge {
  size_t rec_idx;
  size_t wait_idx;
  PipeType src;
  PipeType dst;
};

struct SeqRelays {
  // Cut i is before child i, and cut n is after the last child.
  std::vector<RelayMatrix> prefix;  // Reachability from cut 0 to cut i.
  std::vector<RelayMatrix> suffix;  // Reachability from cut i to cut n.
};

SeqRelays ComputeSequenceRelays(const std::vector<RelayMatrix>& children,
                                const std::vector<SeqWaitEdge>& waits, size_t& suffix_visits) {
  const size_t n = children.size();
  const auto identity = IdentityRelay();
  SeqRelays out{std::vector<RelayMatrix>(n + 1, identity), std::vector<RelayMatrix>(n + 1, identity)};
  std::vector<const SeqWaitEdge*> capture_at(n, nullptr);
  for (const auto& wait : waits) {
    // Discover accepts only one wait per record on this lowering path.
    capture_at[wait.rec_idx] = &wait;
  }

  // Each child connects adjacent cuts. Each capture connects the cut before
  // its record to the cut after its wait. Both kinds of edges go forward.
  for (size_t i = 0; i < n; ++i) {
    const auto flow = children[i] == identity ? out.prefix[i] : ComposeRelay(out.prefix[i], children[i]);
    for (size_t p = 0; p < kRelayPipeCount; ++p) {
      out.prefix[i + 1][p] |= flow[p];
    }
    if (const auto* wait = capture_at[i]) {
      ApplyCapturedRelayEdge(out.prefix[wait->wait_idx + 1], out.prefix[i], RelayPipeBit(wait->src),
                             RelayPipeBit(wait->dst));
    }
  }

  // Reverse the cut traversal to summarize every suffix in one pass. The
  // capture edge contributes only at its record cut, so a suffix starting
  // after the record cannot acquire facts from its later wait.
  for (size_t cut = n; cut > 0; --cut) {
    ++suffix_visits;
    const size_t i = cut - 1;
    out.suffix[i] = children[i] == identity ? out.suffix[cut] : ComposeRelay(children[i], out.suffix[cut]);
    if (const auto* wait = capture_at[i]) {
      ++suffix_visits;
      const auto source = RelayPipeBit(wait->src);
      const auto reached = RelayReach(out.suffix[wait->wait_idx + 1], RelayPipeBit(wait->dst));
      for (size_t p = 0; p < kRelayPipeCount; ++p) {
        if ((source & (RelayMask{1} << p)) != 0) {
          out.suffix[i][p] |= reached;
        }
      }
    }
  }
  return out;
}

RelayMatrix ComputeChildLoopRelayMatrix(const StmtPtr& root, const SyncControlRangeProver& prover) {
  struct TokenSource {
    RelayMask src_bit = 0;
    RelayMatrix captured{};
  };
  using TokenMap = std::unordered_map<const Var*, std::vector<TokenSource>>;
  TokenMap tokens;

  std::function<RelayMatrix(const StmtPtr&, RelayMatrix)> walk = [&](const StmtPtr& stmt,
                                                                     RelayMatrix cur) -> RelayMatrix {
    if (!stmt) return cur;
    if (const auto seq = As<SeqStmts>(stmt)) {
      for (const auto& child : seq->stmts_) cur = walk(child, cur);
      return cur;
    }
    if (const auto branch = As<IfStmt>(stmt)) {
      const TokenMap saved = tokens;
      const RelayMatrix then_cur = walk(branch->then_body_->stmts_, cur);
      tokens = saved;
      const RelayMatrix else_cur = branch->HasElse() ? walk(branch->else_body_->stmts_, cur) : cur;
      tokens = saved;
      return IntersectRelay(then_cur, else_cur);
    }
    if (const auto loop = As<ForStmt>(stmt)) {
      if (!prover.IsPositiveTripCompatible(loop.get())) return cur;
      const TokenMap saved = tokens;
      const RelayMatrix out = walk(loop->body_->stmts_, cur);
      tokens = saved;
      return out;
    }
    if (As<WhileStmt>(stmt)) {
      return cur;
    }
    if (const auto assign = As<AssignStmt>(stmt)) {
      if (As<SyncTokenType>(assign->var_->GetType())) {
        if (const auto rhs = AsVarLike(assign->value_)) {
          const auto found = tokens.find(rhs.get());
          tokens[assign->var_.get()] = found == tokens.end() ? std::vector<TokenSource>{} : found->second;
        } else if (const auto call = As<Call>(assign->value_)) {
          if (IsOp(call, "sync.record")) {
            if (const auto p = TryGetSyncPipeKwarg(call, "pipe")) {
              tokens[assign->var_.get()] = {{RelayPipeBit(*p), cur}};
            }
          } else if (IsOp(call, "sync.completed")) {
            tokens[assign->var_.get()] = {};
          } else if (IsOp(call, "sync.join")) {
            std::vector<TokenSource> joined;
            for (const auto& arg : call->args_) {
              const auto v = AsVarLike(arg);
              const auto found = v ? tokens.find(v.get()) : tokens.end();
              if (found != tokens.end()) {
                joined.insert(joined.end(), found->second.begin(), found->second.end());
              }
            }
            tokens[assign->var_.get()] = std::move(joined);
          }
        }
      }
      return cur;
    }
    if (const auto eval = As<EvalStmt>(stmt)) {
      if (const auto call = As<Call>(eval->expr_); call && IsOp(call, "sync.wait") && !call->args_.empty()) {
        const auto v = AsVarLike(call->args_[0]);
        const auto found = v ? tokens.find(v.get()) : tokens.end();
        const auto dst = TryGetSyncPipeKwarg(call, "dst_pipe");
        if (found != tokens.end() && dst) {
          for (const auto& src : found->second) {
            ApplyCapturedRelayEdge(cur, src.captured, src.src_bit, RelayPipeBit(*dst));
          }
        }
      }
      return cur;
    }
    return cur;
  };

  return walk(root, IdentityRelay());
}

PipeType Pipe(const CallPtr& operation, const char* key) {
  return RequireSyncPipeKwarg(operation, key, "Internal error: missing pipeline attribute");
}

CallPtr SyncRecord(const StmtPtr& statement) {
  const auto assignment = As<AssignStmt>(statement);
  const auto call = assignment ? As<Call>(assignment->value_) : nullptr;
  return call && IsOp(call, "sync.record") ? call : nullptr;
}

CallPtr SyncWait(const StmtPtr& statement) {
  const auto evaluation = As<EvalStmt>(statement);
  const auto call = evaluation ? As<Call>(evaluation->expr_) : nullptr;
  return call && IsOp(call, "sync.wait") ? call : nullptr;
}

// Local same-pipe hardware barrier (`record(p); wait(p)`).
struct LocalCompletion {
  PipeType pipe;
  std::array<StmtPtr, 2> cuts;
};

// #3375 1-way logical synchronization edge (`tok = record(src); ...; wait(tok, dst)`).
struct OneWayTransaction {
  PipeType source;
  PipeType destination;
  StmtPtr record_cut;
  StmtPtr wait_cut;
  std::vector<const Stmt*> loop_stack;
  uint32_t loop_scope_id = 0;
  bool needs_return_ack = false;
  RelayMask loop_pre_reach = 0;
  RelayMask loop_post_reach = 0;
  int forward_id = -1;
  int return_id = -1;
  uint64_t record_seq = 0;
  const SeqStmts* parent_seq = nullptr;
  size_t rec_idx = 0;
  size_t wait_idx = 0;
};

class Discover : public IRVisitor {
 public:
  explicit Discover(const SyncControlRangeProver* prover = nullptr) : prover_(prover) {}
  std::vector<LocalCompletion> local;
  std::vector<OneWayTransaction> one_way;
  std::vector<StmtPtr> erased_waits;
  std::vector<StmtPtr> erased_defs;
  std::vector<ForStmtPtr> children;
  std::map<const ForStmt*, RelayMatrix> entries;
  std::unordered_set<const ForStmt*> loop_nested_children;
  std::map<const Stmt*, uint32_t> loop_scope_ids;
  std::unordered_set<const ForStmt*> spmd_one_trip_loops;
  bool unsupported_syntax = false;
  bool has_closed_pair = false;
  bool has_for = false;
  bool has_while = false;
  bool has_if = false;
  bool has_payload = false;

  void VisitExpr(const ExprPtr&) override {}

  void VisitFunction(const FunctionPtr& function) override {
    IRVisitor::VisitFunction(function);
    for (const auto& [var, pending] : pending_records_) {
      (void)var;
      if (!pending.used) unsupported_syntax = true;
    }
  }

 protected:
  void VisitStmt_(const EvalStmtPtr& eval) override {
    if (const auto call = As<Call>(eval->expr_)) {
      if (GetLogicalSyncKind(call->op_) != LogicalSyncKind::None) {
        unsupported_syntax = true;
      } else if (!IsSyncNonPayloadCall(call)) {
        has_payload = true;
      }
    }
    IRVisitor::VisitStmt_(eval);
  }
  void VisitStmt_(const AssignStmtPtr& assign) override {
    if (As<SyncTokenType>(assign->var_->GetType())) {
      unsupported_syntax = true;
    } else {
      ssa_defs_[assign->var_.get()] = assign->value_;
    }
    if (const auto call = As<Call>(assign->value_)) {
      if (GetLogicalSyncKind(call->op_) != LogicalSyncKind::None) {
        unsupported_syntax = true;
      } else if (!IsSyncNonPayloadCall(call)) {
        has_payload = true;
      }
    }
    IRVisitor::VisitStmt_(assign);
  }
  void VisitStmt_(const IfStmtPtr& branch) override {
    for (const auto& rv : branch->return_vars_) {
      if (ContainsSyncTokenType(rv->GetType())) unsupported_syntax = true;
    }
    has_if = true;
    control_stack_.push_back(branch.get());
    VisitExpr(branch->condition_);
    VisitStmt(branch->then_body_->stmts_);
    if (branch->HasElse()) VisitStmt(branch->else_body_->stmts_);
    control_stack_.pop_back();
  }
  void VisitStmt_(const ForStmtPtr& loop) override {
    if (loop->HasAttr(kClosedSyncChildAttr)) {
      CHECK(loop->GetAttr<int>(kClosedSyncChildAttr) == 1) << "Unsupported closed-child routing version";
      if (!loop_stack_.empty()) loop_nested_children.insert(loop.get());
      children.push_back(loop);
      return;  // Actual child tokens are independently parsed below.
    }
    for (const auto& arg : loop->iter_args_) {
      if (ContainsSyncTokenType(arg->GetType())) unsupported_syntax = true;
    }
    for (const auto& rv : loop->return_vars_) {
      if (ContainsSyncTokenType(rv->GetType())) unsupported_syntax = true;
    }
    has_for = true;
    if (IsSpmdAtMostOneTripFor(loop, ssa_defs_) ||
        (prover_ && !As<ConstInt>(loop->start_) && prover_->IsAtMostOneTrip(loop.get()))) {
      spmd_one_trip_loops.insert(loop.get());
      control_stack_.push_back(loop.get());
      IRVisitor::VisitStmt_(loop);
      control_stack_.pop_back();
      return;
    }
    loop_stack_.push_back(loop.get());
    control_stack_.push_back(loop.get());
    const uint32_t scope_id = ++next_loop_scope_id_;
    loop_scope_ids.emplace(loop.get(), scope_id);
    loop_scope_stack_.push_back(scope_id);
    IRVisitor::VisitStmt_(loop);
    loop_scope_stack_.pop_back();
    control_stack_.pop_back();
    loop_stack_.pop_back();
  }

  void VisitStmt_(const WhileStmtPtr& loop) override {
    for (const auto& arg : loop->iter_args_) {
      if (ContainsSyncTokenType(arg->GetType())) unsupported_syntax = true;
    }
    for (const auto& rv : loop->return_vars_) {
      if (ContainsSyncTokenType(rv->GetType())) unsupported_syntax = true;
    }
    has_while = true;
    loop_stack_.push_back(loop.get());
    control_stack_.push_back(loop.get());
    const uint32_t scope_id = ++next_loop_scope_id_;
    loop_scope_ids.emplace(loop.get(), scope_id);
    loop_scope_stack_.push_back(scope_id);
    IRVisitor::VisitStmt_(loop);
    loop_scope_stack_.pop_back();
    control_stack_.pop_back();
    loop_stack_.pop_back();
  }

  void VisitStmt_(const SeqStmtsPtr& sequence) override {
    const auto& statements = sequence->stmts_;
    // An entry rearm orders work issued before the contiguous handoff starts.
    // A token recorded before an intervening payload or child cannot prove it.
    RelayMatrix preceding_relay = IdentityRelay();
    size_t relay_start = 0;
    const auto reset_relay = [&](size_t index) {
      relay_start = index + 1;
      preceding_relay = IdentityRelay();
    };
    for (size_t index = 0; index < statements.size(); ++index) {
      if (const auto child = As<ForStmt>(statements[index]); child && child->HasAttr(kClosedSyncChildAttr)) {
        entries.emplace(child.get(), preceding_relay);
      }
      if (const auto assign = As<AssignStmt>(statements[index]);
          assign && As<SyncTokenType>(assign->var_->GetType())) {
        if (const auto call = As<Call>(assign->value_)) {
          if (IsOp(call, "sync.completed")) {
            completed_tokens_.insert(assign->var_.get());
            erased_defs.push_back(statements[index]);
            reset_relay(index);
            continue;
          }
        } else if (const auto alias = As<Var>(assign->value_);
                   alias && completed_tokens_.count(alias.get())) {
          completed_tokens_.insert(assign->var_.get());
          erased_defs.push_back(statements[index]);
          reset_relay(index);
          continue;
        }
      }
      if (const auto w = SyncWait(statements[index])) {
        const auto token = As<Var>(w->args_.empty() ? ExprPtr{} : w->args_[0]);
        if (token && completed_tokens_.count(token.get())) {
          erased_waits.push_back(statements[index]);
          continue;
        }
      }

      // Record whether this function contains an explicit 4-command closed pair
      // so HasOnlyClosedPrefixSyntax keeps closed-prefix ownership without
      // bypassing general 1-way allocation.
      if (index + 3 < statements.size()) {
        const auto r0 = SyncRecord(statements[index]);
        const auto w0 = SyncWait(statements[index + 1]);
        const auto r1 = SyncRecord(statements[index + 2]);
        const auto w1 = SyncWait(statements[index + 3]);
        if (r0 && w0 && r1 && w1) {
          const auto src = Pipe(r0, "pipe");
          const auto dst = Pipe(w0, "dst_pipe");
          const auto t0 = As<AssignStmt>(statements[index])->var_;
          const auto t1 = As<AssignStmt>(statements[index + 2])->var_;
          if (src != dst && Pipe(r1, "pipe") == dst && Pipe(w1, "dst_pipe") == src && w0->args_.size() == 1 &&
              w0->args_[0] == t0 && w1->args_.size() == 1 && w1->args_[0] == t1) {
            has_closed_pair = true;
          }
        }
      }

      // Recognize local two-command same-pipe barrier patterns first.
      if (index + 1 < statements.size()) {
        const auto r0 = SyncRecord(statements[index]);
        const auto w0 = SyncWait(statements[index + 1]);
        if (r0 && w0) {
          const auto src = Pipe(r0, "pipe");
          const auto dst = Pipe(w0, "dst_pipe");
          const auto t0 = As<AssignStmt>(statements[index])->var_;
          if (src == dst && w0->args_.size() == 1 && w0->args_[0] == t0) {
            local.push_back({src, {statements[index], statements[index + 1]}});
            index += 1;
            continue;
          }
        }
      }

      if (const auto rec = SyncRecord(statements[index])) {
        const auto var = As<AssignStmt>(statements[index])->var_;
        auto it = pending_records_.find(var.get());
        if (it != pending_records_.end() && !it->second.used) {
          unsupported_syntax = true;
        }
        pending_records_[var.get()] = {Pipe(rec, "pipe"),
                                       statements[index],
                                       control_stack_,
                                       sequence.get(),
                                       index,
                                       preceding_relay,
                                       false};
        continue;
      }
      if (const auto w = SyncWait(statements[index])) {
        const auto token = As<Var>(w->args_.empty() ? ExprPtr{} : w->args_[0]);
        if (!token) {
          unsupported_syntax = true;
          reset_relay(index);
          continue;
        }
        const auto rec_it = pending_records_.find(token.get());
        if (rec_it == pending_records_.end() || rec_it->second.used ||
            rec_it->second.control_stack != control_stack_) {
          unsupported_syntax = true;
          reset_relay(index);
          continue;
        }
        rec_it->second.used = true;
        const auto src = rec_it->second.pipe;
        const auto dst = Pipe(w, "dst_pipe");
        if (src == dst) {
          local.push_back({src, {rec_it->second.stmt, statements[index]}});
        } else {
          const bool same_seq = rec_it->second.seq == sequence.get();
          one_way.push_back({src, dst, rec_it->second.stmt, statements[index], loop_stack_,
                             loop_scope_stack_.back(), false, 0, 0, -1, -1, 0,
                             same_seq ? sequence.get() : nullptr, same_seq ? rec_it->second.index_in_seq : 0,
                             same_seq ? index : 0});
          if (same_seq && rec_it->second.index_in_seq >= relay_start) {
            ApplyCapturedRelayEdge(preceding_relay, rec_it->second.captured_relay, RelayPipeBit(src),
                                   RelayPipeBit(dst));
          }
        }
        continue;
      }

      reset_relay(index);
      VisitStmt(statements[index]);
    }
  }

 private:
  struct PendingRecord {
    PipeType pipe;
    StmtPtr stmt;
    std::vector<const Stmt*> control_stack;
    const SeqStmts* seq = nullptr;
    size_t index_in_seq = 0;
    RelayMatrix captured_relay{};
    bool used = false;
  };
  const SyncControlRangeProver* prover_ = nullptr;
  std::set<const Var*> completed_tokens_;
  std::unordered_map<const Var*, PendingRecord> pending_records_;
  std::unordered_map<const Var*, ExprPtr> ssa_defs_;
  std::vector<const Stmt*> loop_stack_;
  std::vector<const Stmt*> control_stack_;
  std::vector<uint32_t> loop_scope_stack_{0};
  uint32_t next_loop_scope_id_ = 0;
};

class NativeOperations : public IRVisitor {
 public:
  NativeOperations(FunctionType core, std::string target, const ImportedLocalSync* imported = nullptr,
                   const GmAliasPartition* gm = nullptr)
      : core_(core), target_(std::move(target)), imported_(imported), gm_(gm) {
    CHECK(core == FunctionType::AIC || core == FunctionType::AIV)
        << "Closed prefix protocols require one AIC/AIV invocation owner";
  }
  bool HasImportedNativeCuts() const { return imported_ != nullptr; }
  bool HasCachedGmRead() const { return has_cached_gm_read_; }
  std::vector<CallPtr> payloads;
  std::vector<CallPtr> all_native_payloads;

 protected:
  void VisitExpr(const ExprPtr& expression) override {
    if (visited_.insert(expression.get()).second) IRVisitor::VisitExpr(expression);
  }
  void VisitStmt(const StmtPtr& statement) override {
    if (!statement) return;
    if (in_child_scope_ == 0) {
      CHECK(As<SeqStmts>(statement) || As<AssignStmt>(statement) || As<EvalStmt>(statement) ||
            As<IfStmt>(statement) || As<ForStmt>(statement) || As<WhileStmt>(statement) ||
            As<ReturnStmt>(statement))
          << "Closed prefix protocols require local structured sequential control";
    }
    IRVisitor::VisitStmt(statement);
  }
  void VisitStmt_(const ForStmtPtr& loop) override {
    if (loop->HasAttr(kClosedSyncChildAttr)) {
      ++in_child_scope_;
      VisitControlFlowBody(loop->body_);
      --in_child_scope_;
      return;
    }
    if (in_child_scope_ == 0) {
      CHECK(loop->kind_ == ForKind::Sequential)
          << "Closed prefix reuse requires a sequential loop after scheduling";
      for (const auto& argument : loop->iter_args_) VisitExpr(argument->initValue_);
    }
    VisitControlFlowBody(loop->body_);
  }
  void VisitExpr_(const SubmitPtr&) override {
    CHECK(false) << "Closed prefix protocols require an intra-leaf execution owner";
  }
  void VisitExpr_(const CallPtr& call) override {
    if (GetLogicalSyncKind(call->op_) == LogicalSyncKind::None) {
      if (!imported_ && CheckCachedGmRead(call, gm_)) {
        // Ownership qualification also runs for token-free invocations,
        // which have no later native resource binding step.
        (void)backend::QualifyBufferSyncOperation(call, core_, target_, true);
        has_cached_gm_read_ = true;
      }
      if (imported_) {
        const auto found = imported_->calls.find(call.get());
        CHECK_SPAN(found != imported_->calls.end(), call->span_)
            << "Closed prefix protocols require the original imported native cuts";
      } else if (in_child_scope_ == 0) {
        CHECK(call->attrs_.empty())
            << "Closed prefix operation attributes require an explicit native execution contract";
        if (const auto descriptor = backend::QualifyBufferSyncNonPayload(call, target_)) {
          CHECK(descriptor->SignalFree()) << "Closed prefix descriptor has unqualified event resources";
        } else {
          payloads.push_back(call);
          all_native_payloads.push_back(call);
        }
      } else if (!backend::QualifyBufferSyncNonPayload(call, target_)) {
        all_native_payloads.push_back(call);
      }
    }
    IRVisitor::VisitExpr_(call);
  }

 private:
  FunctionType core_;
  std::string target_;
  const ImportedLocalSync* imported_;
  const GmAliasPartition* gm_;
  bool has_cached_gm_read_ = false;
  size_t in_child_scope_ = 0;
  std::set<const Expr*> visited_;
};

enum class CommandKind { Erase, SetFlag, WaitFlag, Barrier, SetWaitAck };
struct AssignedCommand {
  CommandKind kind;
  SyncDirection direction;
  int id = -1;
  SyncDirection ack_direction{};
  int ack_id = -1;
};

// Discovery has matched this wait to an earlier record in the same control scope.
bool NeedsLocalBarrier(FunctionType core, PipeType pipe, const backend::LocalSyncExecutionContract& contract) {
  CHECK(contract.is_local_pipe && contract.is_local_pipe(core, pipe))
      << "Current-prefix completion requires a legal target pipe";
  if (pipe == PipeType::S) {
    CHECK(contract.scalar_prefix_serialized) << "Scalar current-prefix completion lacks native order evidence";
    return false;
  }
  CHECK(contract.local_barrier_op && contract.local_barrier_op(core, pipe))
      << "Selected target has no qualified current-prefix barrier for the requested pipe";
  return true;
}

enum class ChainBanks { Unproven, PerTransaction, SharedByDirection };

ChainBanks ProveChainBanks(const FunctionPtr& owner, const Discover& discovered) {
  if (!discovered.children.empty() || !discovered.local.empty()) {
    return ChainBanks::Unproven;
  }
  const auto analysis = DecodeStagedSyncPlan(owner).analysis;
  if (analysis != StagedSyncAnalysis::ExactStructuredChain && analysis != StagedSyncAnalysis::ExactLocalChain) {
    return ChainBanks::Unproven;
  }
  std::vector<ExactSyncChainTokenPair> pairs;
  pairs.reserve(discovered.one_way.size());
  for (const auto& transaction : discovered.one_way) {
    pairs.push_back({transaction.record_cut.get(), transaction.wait_cut.get(), transaction.source,
                     transaction.destination});
  }
  if (analysis == StagedSyncAnalysis::ExactStructuredChain) {
    return ProveStructuredSyncChainRecurrence(owner, pairs) ? ChainBanks::SharedByDirection
                                                           : ChainBanks::Unproven;
  }
  return ProveExactSyncChainTokenRecurrence(owner, pairs) ? ChainBanks::PerTransaction
                                                         : ChainBanks::Unproven;
}

class Assignment {
 public:
  // The loop-closure decision determines which physical directions exist,
  // independently of their lane assignment. Retained children use the same
  // decision before the parent plans its entry protocols.
  static size_t PlanOneWayClosure(const FunctionPtr& owner, Discover& discovered,
                                  const SyncControlRangeProver& prover, ChainBanks banks) {
    if (banks != ChainBanks::Unproven) {
      // The certificate closes the recurrence at every original transaction.
      for (auto& transaction : discovered.one_way) {
        transaction.needs_return_ack = false;
        transaction.loop_pre_reach = 0;
        transaction.loop_post_reach = 0;
      }
      return 0;
    }
    // Fall back to the 4-command protocol when a 1-way loop edge lacks an
    // unconditional reverse cycle.
    std::unordered_map<const SeqStmts*, std::vector<SeqWaitEdge>> seq_wait_edges;
    for (const auto& ow : discovered.one_way) {
      if (ow.parent_seq) {
        seq_wait_edges[ow.parent_seq].push_back({ow.rec_idx, ow.wait_idx, ow.source, ow.destination});
      }
    }

    // Precompute bottom-up relay summaries and cut tables in O(statements + waits)
    // so each transaction checks loop backedge closure in O(nesting_depth).
    struct AncestorLink {
      const Stmt* parent = nullptr;
      size_t index_in_seq = 0;
    };
    std::unordered_map<const Stmt*, SeqRelays> seq_relays;
    std::unordered_map<const Stmt*, AncestorLink> ancestors;
    size_t suffix_visits = 0;

    std::function<RelayMatrix(const StmtPtr&)> precompute = [&](const StmtPtr& s) -> RelayMatrix {
      if (!s) return IdentityRelay();
      if (const auto seq = As<SeqStmts>(s)) {
        const size_t n = seq->stmts_.size();
        std::vector<RelayMatrix> child_sums(n, IdentityRelay());
        for (size_t i = 0; i < n; ++i) {
          const auto& c = seq->stmts_[i];
          if (c) ancestors[c.get()] = {seq.get(), i};
          child_sums[i] = precompute(c);
        }
        const auto found = seq_wait_edges.find(seq.get());
        const std::vector<SeqWaitEdge> no_waits;
        SeqRelays sr = ComputeSequenceRelays(
            child_sums, found == seq_wait_edges.end() ? no_waits : found->second, suffix_visits);
        const RelayMatrix total = sr.prefix[n];
        seq_relays.emplace(seq.get(), std::move(sr));
        return total;
      }
      if (const auto branch = As<IfStmt>(s)) {
        ancestors[branch->then_body_->stmts_.get()] = {branch.get(), 0};
        if (branch->HasElse()) ancestors[branch->else_body_->stmts_.get()] = {branch.get(), 0};
        const RelayMatrix then_sum = precompute(branch->then_body_->stmts_);
        const RelayMatrix else_sum =
            branch->HasElse() ? precompute(branch->else_body_->stmts_) : IdentityRelay();
        return IntersectRelay(then_sum, else_sum);
      }
      if (const auto loop = As<ForStmt>(s)) {
        if (loop->HasAttr(kClosedSyncChildAttr)) {
          return prover.IsPositiveTripCompatible(loop.get())
                     ? ComputeChildLoopRelayMatrix(loop->body_->stmts_, prover)
                     : IdentityRelay();
        }
        ancestors[loop->body_->stmts_.get()] = {loop.get(), 0};
        const RelayMatrix body_relay = precompute(loop->body_->stmts_);
        return prover.IsPositiveTrip(loop.get()) ? body_relay : IdentityRelay();
      }
      if (const auto loop = As<WhileStmt>(s)) {
        ancestors[loop->body_->stmts_.get()] = {loop.get(), 0};
        precompute(loop->body_->stmts_);
        return IdentityRelay();
      }
      return IdentityRelay();
    };
    const bool has_loop_one_way =
        std::any_of(discovered.one_way.begin(), discovered.one_way.end(),
                    [](const OneWayTransaction& ow) { return !ow.loop_stack.empty(); });
    if (has_loop_one_way) precompute(owner->body_);

    for (auto& ow : discovered.one_way) {
      if (ow.loop_stack.empty()) {
        ow.needs_return_ack = false;
        continue;
      }
      bool closed_all = true;
      RelayMask pre_reach_all = (RelayMask{1} << kRelayPipeCount) - 1;
      RelayMask post_reach_all = (RelayMask{1} << kRelayPipeCount) - 1;
      const Stmt* cur_rec = ow.record_cut.get();
      const Stmt* cur_wt = ow.wait_cut.get();
      RelayMatrix rec_prefix = IdentityRelay();
      RelayMatrix wt_suffix = IdentityRelay();
      for (size_t li = ow.loop_stack.size(); li-- > 0;) {
        const Stmt* target_loop = ow.loop_stack[li];
        auto advance = [&](const Stmt*& cur, RelayMatrix& mat, bool is_prefix) -> bool {
          while (cur != target_loop) {
            const auto ait = ancestors.find(cur);
            if (ait == ancestors.end()) return false;
            const AncestorLink& link = ait->second;
            if (const auto sit = seq_relays.find(link.parent); sit != seq_relays.end()) {
              mat = is_prefix ? ComposeRelay(sit->second.prefix[link.index_in_seq], mat)
                              : ComposeRelay(mat, sit->second.suffix[link.index_in_seq + 1]);
            }
            cur = link.parent;
          }
          return true;
        };
        if (!advance(cur_rec, rec_prefix, true) || !advance(cur_wt, wt_suffix, false)) {
          closed_all = false;
          pre_reach_all = 0;
          post_reach_all = 0;
          break;
        }
        RelayMask pre_mask = 0;
        const RelayMask src_bit = RelayPipeBit(ow.source);
        for (size_t p = 0; p < kRelayPipeCount; ++p) {
          if ((rec_prefix[p] & src_bit) != 0) pre_mask |= (RelayMask{1} << p);
        }
        pre_reach_all &= pre_mask;
        post_reach_all &= wt_suffix[static_cast<size_t>(ow.destination)];
        const RelayMatrix back = ComposeRelay(wt_suffix, rec_prefix);
        if ((back[static_cast<size_t>(ow.destination)] & RelayPipeBit(ow.source)) == 0) {
          closed_all = false;
          break;
        }
      }
      ow.needs_return_ack = !closed_all;
      ow.loop_pre_reach = closed_all ? pre_reach_all : 0;
      ow.loop_post_reach = closed_all ? post_reach_all : 0;
    }
    return suffix_visits;
  }

  Assignment(const FunctionPtr& owner, Discover& discovered, const NativeOperations& native_ops,
             const std::string& target, const std::optional<std::vector<int>>& eligible,
             const SyncNativeReservations& extra_reservations, const SyncControlRangeProver& prover,
             const GmAliasPartition* gm, ChainBanks chain_banks) {
    const auto& native = backend::RequireLocalSyncExecutionContract(target);
    CHECK(native.set_completes_source_prefix && native.wait_consumes_before_advance)
        << "Closed prefix protocols require ordered consuming event commands";
    reservations_ = native_ops.HasImportedNativeCuts()
                        ? extra_reservations
                        : SyncNativeClaims(owner, native_ops.all_native_payloads, target, gm);
    for (const auto& [direction, ids] : reservations_)
      for (int id : ids) native_claimed_.emplace_back(direction.first, direction.second, id);
    if (!native_ops.HasImportedNativeCuts()) {
      for (const auto& [direction, ids] : extra_reservations)
        reservations_[direction].insert(ids.begin(), ids.end());
    }
    native_exclusions_ = reservations_;

    suffix_visits_ = PlanOneWayClosure(owner, discovered, prover, chain_banks);

    // Allocate directional IDs for all 1-way transactions (both 2-cmd and 4-cmd fallback),
    // tracking in-flight lifetimes so concurrent operations never share a flag ID and
    // reusing non-overlapping idle IDs when causally safe.
    struct ActiveId {
      int id;
      bool in_flight;
      RelayMask reach_from_dst;
      bool acyclic;
      RelayMask loop_pre_reach = 0;
      RelayMask loop_post_reach = 0;
      uint32_t loop_scope_id = 0;
      uint64_t wait_seq = 0;
      std::array<uint64_t, kRelayPipeCount> pipe_reach_seq{};
      bool is_ack = false;

      void AddReach(PipeType pipe, uint64_t seq) {
        const RelayMask bit = RelayPipeBit(pipe);
        if (bit == 0) return;
        const int idx = static_cast<int>(pipe);
        if ((reach_from_dst & bit) == 0) {
          reach_from_dst |= bit;
          if (idx >= 0 && static_cast<size_t>(idx) < kRelayPipeCount) {
            pipe_reach_seq[static_cast<size_t>(idx)] = seq;
          }
        }
      }
      bool ReachedAtOrBefore(PipeType pipe, uint64_t seq) const {
        const RelayMask bit = RelayPipeBit(pipe);
        if ((reach_from_dst & bit) == 0) return false;
        const int idx = static_cast<int>(pipe);
        return idx >= 0 && static_cast<size_t>(idx) < kRelayPipeCount &&
               pipe_reach_seq[static_cast<size_t>(idx)] <= seq;
      }
      void IntersectReach(const ActiveId& other) {
        reach_from_dst &= other.reach_from_dst;
        for (size_t p = 0; p < kRelayPipeCount; ++p) {
          if ((reach_from_dst & (RelayMask{1} << p)) != 0) {
            pipe_reach_seq[p] = std::max(pipe_reach_seq[p], other.pipe_reach_seq[p]);
          } else {
            pipe_reach_seq[p] = 0;
          }
        }
      }
    };
    uint64_t next_seq = 1;
    std::map<SyncDirection, std::vector<ActiveId>> active_by_dir;
    std::map<SyncDirection, std::vector<int>> one_way_pools;
    auto pool_for = [&](SyncDirection dir) -> const std::vector<int>& {
      auto it = one_way_pools.find(dir);
      if (it != one_way_pools.end()) return it->second;
      return one_way_pools.emplace(dir, SyncEligibleIds(owner, target, dir, eligible, reservations_))
          .first->second;
    };
    std::map<const Stmt*, OneWayTransaction*> wait_to_ow;
    std::map<const Stmt*, OneWayTransaction*> record_to_ow;
    for (auto& ow : discovered.one_way) {
      record_to_ow[ow.record_cut.get()] = &ow;
      wait_to_ow[ow.wait_cut.get()] = &ow;
    }

    auto merge_loop_exit = [&](const std::map<SyncDirection, std::vector<ActiveId>>& saved,
                               uint32_t outer_scope_id, uint32_t inner_scope_id, bool positive_trip) {
      for (auto& [dir, vec] : active_by_dir) {
        const auto sit = saved.find(dir);
        for (auto& entry : vec) {
          const ActiveId* matched_se = nullptr;
          if (sit != saved.end()) {
            for (const auto& se : sit->second) {
              if (se.id == entry.id) {
                matched_se = &se;
                break;
              }
            }
          }
          if (outer_scope_id != 0) {
            if (matched_se) {
              const bool touched =
                  entry.wait_seq != matched_se->wait_seq || entry.in_flight != matched_se->in_flight;
              if (touched) {
                if (positive_trip && !entry.in_flight && entry.acyclic) {
                  entry.loop_scope_id = outer_scope_id;
                  entry.loop_pre_reach = 0;
                  entry.loop_post_reach = 0;
                } else if (!positive_trip && !entry.in_flight && entry.acyclic && !matched_se->in_flight &&
                           matched_se->acyclic) {
                  entry.IntersectReach(*matched_se);
                  entry.acyclic = true;
                  entry.loop_scope_id = (matched_se->loop_scope_id == 0) ? 0 : outer_scope_id;
                  entry.loop_pre_reach = 0;
                  entry.loop_post_reach = 0;
                } else {
                  entry.reach_from_dst = 0;
                  entry.pipe_reach_seq.fill(0);
                  entry.acyclic = false;
                  entry.loop_pre_reach = 0;
                  entry.loop_post_reach = 0;
                  entry.loop_scope_id = outer_scope_id;
                }
              } else {
                if (!positive_trip) {
                  entry.IntersectReach(*matched_se);
                  entry.acyclic = entry.acyclic && matched_se->acyclic;
                  entry.loop_pre_reach &= matched_se->loop_pre_reach;
                  entry.loop_post_reach &= matched_se->loop_post_reach;
                }
                if (entry.loop_scope_id == inner_scope_id) {
                  entry.loop_scope_id = outer_scope_id;
                  entry.loop_pre_reach = 0;
                  entry.loop_post_reach = 0;
                }
              }
              entry.in_flight = entry.in_flight || matched_se->in_flight;
              entry.wait_seq = std::max(entry.wait_seq, matched_se->wait_seq);
            } else {
              if (!entry.in_flight && entry.acyclic) {
                entry.loop_scope_id = outer_scope_id;
                entry.loop_pre_reach = 0;
                entry.loop_post_reach = 0;
              } else {
                entry.reach_from_dst = 0;
                entry.pipe_reach_seq.fill(0);
                entry.acyclic = false;
                entry.loop_pre_reach = 0;
                entry.loop_post_reach = 0;
                entry.loop_scope_id = outer_scope_id;
              }
            }
          } else {
            if (!matched_se) {
              entry.in_flight = false;
              entry.AddReach(dir.second, entry.wait_seq);
              entry.acyclic = true;
              entry.loop_pre_reach = 0;
              entry.loop_post_reach = 0;
              entry.loop_scope_id = 0;
            } else {
              if (entry.wait_seq != matched_se->wait_seq) {
                entry.AddReach(dir.second, entry.wait_seq);
              }
              if (!positive_trip) {
                entry.IntersectReach(*matched_se);
              }
              entry.in_flight = entry.in_flight || matched_se->in_flight;
              entry.acyclic = positive_trip ? true : matched_se->acyclic;
              entry.loop_pre_reach = positive_trip ? 0 : matched_se->loop_pre_reach;
              entry.loop_post_reach = positive_trip ? 0 : matched_se->loop_post_reach;
              entry.loop_scope_id = 0;
              entry.wait_seq = std::max(entry.wait_seq, matched_se->wait_seq);
            }
          }
        }
      }
    };

    size_t loop_depth = 0;
    std::vector<uint32_t> walk_loop_scopes{0};
    std::vector<std::map<SyncDirection, std::set<int>>> branch_disjoint_ids_;
    auto is_branch_blocked = [&](SyncDirection dir, int id) -> bool {
      for (const auto& frame : branch_disjoint_ids_) {
        const auto fit = frame.find(dir);
        if (fit != frame.end() && fit->second.count(id)) return true;
      }
      return false;
    };

    std::function<void(const StmtPtr&)> allocate_walk = [&](const StmtPtr& stmt) {
      if (!stmt) return;
      if (const auto seq = As<SeqStmts>(stmt)) {
        for (const auto& child : seq->stmts_) allocate_walk(child);
        return;
      }
      if (const auto branch = As<IfStmt>(stmt)) {
        auto saved = active_by_dir;
        allocate_walk(branch->then_body_->stmts_);
        auto then_active = active_by_dir;
        active_by_dir = saved;
        if (branch->HasElse()) {
          if (loop_depth > 0) {
            std::map<SyncDirection, std::set<int>> then_touched;
            for (const auto& [dir, then_vec] : then_active) {
              const auto sit = saved.find(dir);
              for (const auto& te : then_vec) {
                const ActiveId* matched_se = nullptr;
                if (sit != saved.end()) {
                  for (const auto& se : sit->second) {
                    if (se.id == te.id) {
                      matched_se = &se;
                      break;
                    }
                  }
                }
                if (!matched_se || te.wait_seq != matched_se->wait_seq ||
                    te.in_flight != matched_se->in_flight) {
                  then_touched[dir].insert(te.id);
                }
              }
            }
            branch_disjoint_ids_.push_back(std::move(then_touched));
            allocate_walk(branch->else_body_->stmts_);
            branch_disjoint_ids_.pop_back();
          } else {
            allocate_walk(branch->else_body_->stmts_);
          }
        }
        for (auto& [dir, vec] : active_by_dir) {
          const auto tit = then_active.find(dir);
          if (tit == then_active.end()) {
            // Every entry in `vec` was freshly allocated in `else_body_` (none
            // existed in `saved[dir]` or `then_active[dir]`). On the `then` path
            // these IDs were never issued, so they retain their `else_body_` reachability.
            continue;
          }
          for (auto& entry : vec) {
            const ActiveId* matched_te = nullptr;
            for (const auto& te : tit->second) {
              if (te.id == entry.id) {
                matched_te = &te;
                break;
              }
            }
            if (matched_te) {
              entry.in_flight = entry.in_flight || matched_te->in_flight;
              entry.IntersectReach(*matched_te);
              entry.acyclic = entry.acyclic && matched_te->acyclic;
              const bool same_scope = entry.loop_scope_id == matched_te->loop_scope_id;
              entry.loop_pre_reach = same_scope ? (entry.loop_pre_reach & matched_te->loop_pre_reach) : 0;
              entry.loop_post_reach = same_scope ? (entry.loop_post_reach & matched_te->loop_post_reach) : 0;
              entry.wait_seq = std::max(entry.wait_seq, matched_te->wait_seq);
              if (matched_te->loop_scope_id != 0) entry.loop_scope_id = matched_te->loop_scope_id;
            }
            // If `!matched_te`, `entry` was freshly allocated in `else_body_` and
            // never touched on the `then` path; retain its `else_body_` reachability.
          }
          for (const auto& te : tit->second) {
            if (std::none_of(vec.begin(), vec.end(),
                             [&](const ActiveId& entry) { return entry.id == te.id; })) {
              // Freshly allocated in `then_body_` and untouched in `else_body_`.
              vec.push_back(te);
            }
          }
        }
        for (const auto& [dir, then_vec] : then_active) {
          if (active_by_dir.count(dir)) continue;
          auto& dst_vec = active_by_dir[dir];
          for (const auto& te : then_vec) {
            // Freshly allocated in `then_body_` and untouched in `else_body_`.
            dst_vec.push_back(te);
          }
        }
        return;
      }
      if (const auto loop = As<ForStmt>(stmt)) {
        if (loop->HasAttr(kClosedSyncChildAttr)) {
          if (prover.IsPositiveTripCompatible(loop.get())) {
            const RelayMatrix child_relay = ComputeChildLoopRelayMatrix(loop->body_->stmts_, prover);
            const uint64_t seq_now = next_seq++;
            for (auto& [dir, vec] : active_by_dir) {
              for (auto& entry : vec) {
                if (entry.in_flight) continue;
                RelayMask extra = 0;
                for (size_t p = 0; p < kRelayPipeCount; ++p) {
                  if ((entry.reach_from_dst & (RelayMask{1} << p)) != 0) extra |= child_relay[p];
                }
                for (size_t q = 0; q < kRelayPipeCount; ++q) {
                  if ((extra & (RelayMask{1} << q)) != 0) entry.AddReach(static_cast<PipeType>(q), seq_now);
                }
              }
            }
          }
          return;
        }
        const bool positive_trip = prover.IsPositiveTrip(loop.get());
        const bool at_most_one = prover.IsAtMostOneTrip(loop.get());
        if (positive_trip && at_most_one) {
          allocate_walk(loop->body_->stmts_);
          return;
        }
        if (discovered.spmd_one_trip_loops.count(loop.get()) || (!positive_trip && at_most_one)) {
          auto saved = active_by_dir;
          allocate_walk(loop->body_->stmts_);
          for (auto& [dir, vec] : active_by_dir) {
            const auto sit = saved.find(dir);
            if (sit == saved.end()) {
              // Freshly allocated inside a <=1-trip loop; untouched on 0-trip path.
              continue;
            }
            for (auto& entry : vec) {
              const ActiveId* matched_se = nullptr;
              for (const auto& se : sit->second) {
                if (se.id == entry.id) {
                  matched_se = &se;
                  break;
                }
              }
              if (matched_se) {
                entry.in_flight = entry.in_flight || matched_se->in_flight;
                entry.IntersectReach(*matched_se);
                entry.acyclic = entry.acyclic && matched_se->acyclic;
                entry.loop_pre_reach &= matched_se->loop_pre_reach;
                entry.loop_post_reach &= matched_se->loop_post_reach;
                entry.wait_seq = std::max(entry.wait_seq, matched_se->wait_seq);
              }
              // If `!matched_se`, freshly allocated inside a <=1-trip loop; untouched on 0-trip path.
            }
          }
          return;
        }
        const uint32_t outer_scope_id = walk_loop_scopes.back();
        const uint32_t this_scope_id = discovered.loop_scope_ids.at(loop.get());
        auto saved = active_by_dir;
        ++loop_depth;
        walk_loop_scopes.push_back(this_scope_id);
        allocate_walk(loop->body_->stmts_);
        walk_loop_scopes.pop_back();
        --loop_depth;
        merge_loop_exit(saved, outer_scope_id, this_scope_id, positive_trip);
        return;
      }
      if (const auto loop = As<WhileStmt>(stmt)) {
        const uint32_t outer_scope_id = walk_loop_scopes.back();
        const uint32_t this_scope_id = discovered.loop_scope_ids.at(loop.get());
        auto saved = active_by_dir;
        ++loop_depth;
        walk_loop_scopes.push_back(this_scope_id);
        allocate_walk(loop->body_->stmts_);
        walk_loop_scopes.pop_back();
        --loop_depth;
        merge_loop_exit(saved, outer_scope_id, this_scope_id, /*positive_trip=*/false);
        return;
      }
      if (const auto rit = record_to_ow.find(stmt.get()); rit != record_to_ow.end()) {
        OneWayTransaction& ow = *rit->second;
        ow.record_seq = next_seq++;
        const SyncDirection dir{ow.source, ow.destination};
        auto& active = active_by_dir[dir];
        const bool may_reuse = ow.loop_stack.empty() || ow.needs_return_ack;
        int chosen = -1;
        for (auto& entry : active) {
          if (entry.in_flight || is_branch_blocked(dir, entry.id)) continue;
          if (ow.loop_scope_id != 0 && entry.is_ack) continue;
          if ((entry.reach_from_dst & RelayPipeBit(ow.source)) == 0) continue;
          if (entry.loop_scope_id != ow.loop_scope_id && entry.loop_scope_id != 0) continue;
          const bool acyclic_reuse = (may_reuse || entry.loop_scope_id == 0) && entry.acyclic;
          const bool loop_closed_reuse = ow.loop_scope_id != 0 && entry.loop_scope_id == ow.loop_scope_id &&
                                         (entry.loop_post_reach & ow.loop_pre_reach) != 0 &&
                                         (ow.loop_post_reach & entry.loop_pre_reach) != 0;
          if (!acyclic_reuse && !loop_closed_reuse) continue;
          chosen = entry.id;
          entry.in_flight = true;
          entry.is_ack = false;
          entry.reach_from_dst = 0;
          entry.pipe_reach_seq.fill(0);
          entry.loop_scope_id = ow.loop_scope_id;
          entry.acyclic = may_reuse;
          if (acyclic_reuse) {
            entry.loop_pre_reach = ow.loop_pre_reach;
            entry.loop_post_reach = ow.loop_post_reach;
          } else {
            entry.loop_pre_reach &= ow.loop_pre_reach;
            entry.loop_post_reach &= ow.loop_post_reach;
          }
          break;
        }
        if (chosen < 0) {
          for (int candidate : pool_for(dir)) {
            if (!is_branch_blocked(dir, candidate) &&
                std::none_of(active.begin(), active.end(),
                             [&](const ActiveId& e) { return e.id == candidate; })) {
              chosen = candidate;
              active.push_back({chosen,
                                true,
                                0,
                                may_reuse,
                                ow.loop_pre_reach,
                                ow.loop_post_reach,
                                ow.loop_scope_id,
                                0,
                                {},
                                false});
              if (reservations_[dir].insert(chosen).second) ++roles_count_;
              break;
            }
          }
        }
        CHECK(chosen >= 0)
            << "Closed prefix role reservation unavailable; this is not a fixed-plan capacity lower bound";
        ow.forward_id = chosen;
        return;
      }
      if (const auto wit = wait_to_ow.find(stmt.get()); wit != wait_to_ow.end()) {
        OneWayTransaction& ow = *wit->second;
        const SyncDirection fwd{ow.source, ow.destination};
        const uint64_t seq_now = next_seq++;
        for (auto& entry : active_by_dir[fwd]) {
          if (entry.id == ow.forward_id) {
            entry.in_flight = false;
            entry.wait_seq = seq_now;
          }
        }
        for (auto& [dir, vec] : active_by_dir) {
          for (auto& entry : vec) {
            if (dir == fwd && entry.id == ow.forward_id) {
              entry.AddReach(ow.destination, seq_now);
              if (ow.needs_return_ack) entry.AddReach(ow.source, seq_now);
            } else if (entry.wait_seq <= ow.record_seq && entry.ReachedAtOrBefore(ow.source, ow.record_seq)) {
              entry.AddReach(ow.destination, seq_now);
              if (ow.needs_return_ack) entry.AddReach(ow.source, seq_now);
            }
          }
        }
        if (ow.needs_return_ack) {
          const SyncDirection rev{ow.destination, ow.source};
          auto& rev_active = active_by_dir[rev];
          int ack_chosen = -1;
          for (auto& entry : rev_active) {
            if (!entry.in_flight && entry.acyclic && (ow.loop_scope_id == 0 || entry.is_ack) &&
                (entry.loop_scope_id == ow.loop_scope_id || entry.loop_scope_id == 0) &&
                (entry.reach_from_dst & RelayPipeBit(rev.first)) != 0 && !is_branch_blocked(rev, entry.id)) {
              ack_chosen = entry.id;
              entry.is_ack = true;
              entry.reach_from_dst = 0;
              entry.pipe_reach_seq.fill(0);
              entry.AddReach(rev.second, seq_now);
              entry.loop_scope_id = ow.loop_scope_id;
              entry.acyclic = true;
              entry.loop_pre_reach = 0;
              entry.loop_post_reach = 0;
              entry.wait_seq = seq_now;
              break;
            }
          }
          if (ack_chosen < 0) {
            for (int candidate : pool_for(rev)) {
              if (!is_branch_blocked(rev, candidate) &&
                  std::none_of(rev_active.begin(), rev_active.end(),
                               [&](const ActiveId& e) { return e.id == candidate; })) {
                ack_chosen = candidate;
                ActiveId fresh{ack_chosen, false, 0, true, 0, 0, ow.loop_scope_id, seq_now, {}, true};
                fresh.AddReach(rev.second, seq_now);
                rev_active.push_back(fresh);
                if (reservations_[rev].insert(ack_chosen).second) ++roles_count_;
                break;
              }
            }
          }
          CHECK(ack_chosen >= 0)
              << "Closed prefix role reservation unavailable; this is not a fixed-plan capacity lower bound";
          ow.return_id = ack_chosen;
          // `SetWaitAck` appends `set_flag(rev) ; wait_flag(rev)` at `ow.wait_cut`,
          // ordering `rev.first -> rev.second` after every prior idle completion.
          for (auto& [dir, vec] : active_by_dir) {
            for (auto& entry : vec) {
              if (dir == rev && entry.id == ack_chosen) continue;
              if (!entry.in_flight && (entry.reach_from_dst & RelayPipeBit(rev.first)) != 0) {
                entry.AddReach(rev.second, seq_now);
              }
            }
          }
        }
        return;
      }
    };
    if (chain_banks == ChainBanks::SharedByDirection) {
      // On every path the previous consuming wait is issued on the next
      // publishing pipe. That order composes through arbitrarily many pairs,
      // including skipped branches and loop backedges.
      for (auto& transaction : discovered.one_way) {
        const SyncDirection direction{transaction.source, transaction.destination};
        const auto& pool = pool_for(direction);
        CHECK(!pool.empty()) << "No eligible directional event for structured completion chain";
        transaction.forward_id = pool.front();
        if (reservations_[direction].insert(pool.front()).second) ++roles_count_;
      }
    } else {
      allocate_walk(owner->body_);
    }

    for (const auto& w : discovered.erased_waits) {
      commands_.emplace(w.get(), AssignedCommand{CommandKind::Erase, {}, -1});
    }
    for (const auto& d : discovered.erased_defs) {
      commands_.emplace(d.get(), AssignedCommand{CommandKind::Erase, {}, -1});
    }
    for (const auto& ow : discovered.one_way) {
      const SyncDirection fwd{ow.source, ow.destination};
      if (!ow.needs_return_ack) {
        CHECK(
            commands_.emplace(ow.record_cut.get(), AssignedCommand{CommandKind::SetFlag, fwd, ow.forward_id})
                .second)
            << "One-way prefix protocol reuses an original static command cut";
        CHECK(commands_.emplace(ow.wait_cut.get(), AssignedCommand{CommandKind::WaitFlag, fwd, ow.forward_id})
                  .second)
            << "One-way prefix protocol reuses an original static command cut";
        ++one_way_sites_;
      } else {
        const SyncDirection rev{ow.destination, ow.source};
        CHECK(
            commands_.emplace(ow.record_cut.get(), AssignedCommand{CommandKind::SetFlag, fwd, ow.forward_id})
                .second)
            << "Fallback prefix protocol reuses an original static command cut";
        CHECK(commands_
                  .emplace(ow.wait_cut.get(),
                           AssignedCommand{CommandKind::SetWaitAck, fwd, ow.forward_id, rev, ow.return_id})
                  .second)
            << "Fallback prefix protocol reuses an original static command cut";
        one_way_fallback_sites_ += 2;
      }
    }
    for (const auto& local : discovered.local) {
      const bool barrier = NeedsLocalBarrier(owner->func_type_, local.pipe, native);
      CHECK(commands_.emplace(local.cuts[0].get(), AssignedCommand{CommandKind::Erase, {}, -1}).second)
          << "Local completion reuses an original static cut";
      CHECK(
          commands_
              .emplace(local.cuts[1].get(),
                       AssignedCommand{
                           barrier ? CommandKind::Barrier : CommandKind::Erase, {local.pipe, local.pipe}, -1})
              .second)
          << "Local completion reuses an original static cut";
      if (barrier) ++barriers_;
    }
  }

  const AssignedCommand* Find(const StmtPtr& statement) const {
    const auto found = commands_.find(statement.get());
    return found == commands_.end() ? nullptr : &found->second;
  }
  const SyncNativeReservations& Reservations() const { return reservations_; }
  const SyncNativeReservations& NativeExclusions() const { return native_exclusions_; }
  const std::map<const Stmt*, AssignedCommand>& Commands() const { return commands_; }
  const std::vector<std::tuple<PipeType, PipeType, int>>& NativeClaimed() const { return native_claimed_; }
  size_t Roles() const { return roles_count_; }
  size_t Barriers() const { return barriers_; }
  size_t OneWaySites() const { return one_way_sites_; }
  size_t OneWayFallbackSites() const { return one_way_fallback_sites_; }
  size_t SuffixVisits() const { return suffix_visits_; }

 private:
  std::map<const Stmt*, AssignedCommand> commands_;
  SyncNativeReservations reservations_;
  SyncNativeReservations native_exclusions_;
  std::vector<std::tuple<PipeType, PipeType, int>> native_claimed_;
  size_t roles_count_ = 0;
  size_t barriers_ = 0;
  size_t one_way_sites_ = 0;
  size_t one_way_fallback_sites_ = 0;
  size_t suffix_visits_ = 0;
};

std::vector<replay::Step> AssignedSyncScript(const AssignedCommand& assigned) {
  using replay::StepKind;
  switch (assigned.kind) {
    case CommandKind::SetWaitAck:
      return {{StepKind::Wait, assigned.direction, assigned.id},
              {StepKind::Set, assigned.ack_direction, assigned.ack_id},
              {StepKind::Wait, assigned.ack_direction, assigned.ack_id}};
    case CommandKind::SetFlag:
      return {{StepKind::Set, assigned.direction, assigned.id}};
    case CommandKind::WaitFlag:
      return {{StepKind::Wait, assigned.direction, assigned.id}};
    case CommandKind::Barrier:
      return {{StepKind::Barrier, assigned.direction, 0}};
    case CommandKind::Erase:
      return {};
  }
  INTERNAL_CHECK(false) << "Unrecognized closed-prefix assignment";
  return {};
}

struct ClosedPrefixPlan {
  PhysicalSyncResources resources;
  PhysicalSyncCutScripts commands;
  ClosedPrefixUniformArms equivalent_arms;
  std::string terminal_completion;
};

ClosedPrefixPlan SelectClosedPrefixPlan(const FunctionPtr& function, const std::string& target,
                                        const Assignment& assignment, const Discover& discovered,
                                        const SyncControlRangeProver& prover,
                                        const std::optional<std::vector<int>>& eligible_ids,
                                        bool complete_invocation, bool reconsider_acknowledgments,
                                        PhysicalSyncRealization& receipt) {
  using replay::StepKind;
  ClosedPrefixPlan plan{
      {target, function->func_type_, assignment.NativeExclusions()},
      {},
      {},
      complete_invocation ? backend::RequireLocalSyncExecutionContract(target).terminal_completion_op : ""};
  for (const auto& [cut, assigned] : assignment.Commands()) {
    plan.commands.emplace(cut, AssignedSyncScript(assigned));
  }
  if (reconsider_acknowledgments) {
    std::vector<ClosedPrefixSitePair> acks, forwards;
    for (const auto& transaction : discovered.one_way) {
      const auto* wait = transaction.wait_cut.get();
      forwards.push_back(
          {ClosedPrefixCommandSite{transaction.record_cut.get(), 0}, ClosedPrefixCommandSite{wait, 0}});
      if (transaction.needs_return_ack) {
        acks.push_back({ClosedPrefixCommandSite{wait, 1}, ClosedPrefixCommandSite{wait, 2}});
      }
    }
    const auto selected = SelectClosedPrefixAcks(function, target, prover, plan.commands, acks, forwards,
                                                 assignment.Reservations(), eligible_ids);
    for (const auto& [site, id] : selected.reassigned) {
      plan.commands.at(site.cut).at(site.slot).id = id;
    }
    for (const auto& ack : selected.removed) {
      INTERNAL_CHECK(ack[0].cut == ack[1].cut && ack[0].slot == 1 && ack[1].slot == 2)
          << "Closed-prefix replay changed the reverse protocol cut";
      plan.commands.at(ack[0].cut).resize(1);
    }
    receipt.closed_prefix_removed_ack_pairs += selected.removed.size();
    receipt.set_sites -= selected.removed.size();
    receipt.wait_sites -= selected.removed.size();
    receipt.reserved_lanes += selected.receipts.size();
    receipt.allocation_attempts.insert(receipt.allocation_attempts.end(), selected.receipts.begin(),
                                       selected.receipts.end());
  }
  SyncPlacementPalette palette(function, plan.resources, eligible_ids);
  for (const auto& [cut, commands] : plan.commands) {
    for (const auto& command : commands) {
      if (command.kind == StepKind::Barrier) continue;
      INTERNAL_CHECK_SPAN(palette.Allows(command.direction, command.id), cut->span_)
          << "Closed-prefix candidate uses an unqualified directional ID";
    }
  }
  if (complete_invocation) {
    FoldUniformSyncBranches fold(function, target, &plan.commands);
    fold.VisitStmt(function->body_);
    plan.equivalent_arms = fold.TakeArmSelections();
    receipt.control_statement_visits += fold.InspectedStatements();
    receipt.control_expression_visits += fold.InspectedExpressions();
    receipt.simplified_guard_sites += fold.FoldedBranches();
  }
  return plan;
}

struct ClosedPrefixWire {
  std::vector<int32_t> commands;
  std::vector<int32_t> arms;
};

ClosedPrefixWire EncodeClosedPrefix(const ClosedPrefixPlan& plan, const OriginalSyncCutInventory& cuts) {
  ClosedPrefixWire out;
  for (const auto* cut : cuts.cuts) {
    if (const auto commands = plan.commands.find(cut); commands != plan.commands.end()) {
      out.commands.push_back(cuts.Ordinal(cut));
      out.commands.push_back(static_cast<int32_t>(commands->second.size()));
      for (const auto& step : commands->second) {
        out.commands.insert(out.commands.end(),
                            {static_cast<int32_t>(step.kind), static_cast<int32_t>(step.direction.first),
                             static_cast<int32_t>(step.direction.second), step.id});
      }
    }
    if (cut->GetKind() == ObjectKind::IfStmt) {
      const auto branch = static_cast<const IfStmt*>(cut);
      if (const auto arm = plan.equivalent_arms.find(branch); arm != plan.equivalent_arms.end()) {
        out.arms.push_back(cuts.Ordinal(cut));
        out.arms.push_back(static_cast<int32_t>(arm->second.size()));
        for (const auto& site : arm->second) {
          out.arms.insert(out.arms.end(), {cuts.Ordinal(site.cut), static_cast<int32_t>(site.slot)});
        }
      }
    }
  }
  return out;
}

void DecodeClosedPrefix(ClosedPrefixPlan& decoded, const ClosedPrefixWire& wire,
                        const OriginalSyncCutInventory& cuts) {
  size_t i = 0;
  while (i < wire.commands.size()) {
    CHECK(wire.commands.size() - i >= 2) << "Incomplete closed-prefix command cut";
    const auto* cut = cuts.At(wire.commands[i++]);
    const auto count = wire.commands[i++];
    CHECK(count >= 0 && count <= 3 && static_cast<size_t>(count) <= (wire.commands.size() - i) / 4)
        << "Invalid closed-prefix command count";
    auto [entry, inserted] = decoded.commands.try_emplace(cut);
    CHECK(inserted) << "Duplicate closed-prefix command cut";
    for (int j = 0; j < count; ++j) {
      const auto kind = wire.commands[i++];
      const auto source = wire.commands[i++];
      const auto target = wire.commands[i++];
      const auto id = wire.commands[i++];
      CHECK((kind == static_cast<int32_t>(replay::StepKind::Set) ||
             kind == static_cast<int32_t>(replay::StepKind::Wait) ||
             kind == static_cast<int32_t>(replay::StepKind::Barrier)) &&
            source >= static_cast<int32_t>(PipeType::MTE1) && source < static_cast<int32_t>(PipeType::ALL) &&
            target >= static_cast<int32_t>(PipeType::MTE1) && target < static_cast<int32_t>(PipeType::ALL) &&
            id >= 0)
          << "Invalid closed-prefix command";
      entry->second.push_back({static_cast<replay::StepKind>(kind),
                               {static_cast<PipeType>(source), static_cast<PipeType>(target)},
                               id});
    }
  }
  i = 0;
  while (i < wire.arms.size()) {
    CHECK(wire.arms.size() - i >= 2) << "Incomplete closed-prefix guard";
    const auto* cut = cuts.At(wire.arms[i++]);
    const auto count = wire.arms[i++];
    CHECK(cut->GetKind() == ObjectKind::IfStmt && count > 0 && count <= 16 &&
          static_cast<size_t>(count) <= (wire.arms.size() - i) / 2)
        << "Invalid closed-prefix guard arm";
    auto [entry, inserted] = decoded.equivalent_arms.try_emplace(static_cast<const IfStmt*>(cut));
    CHECK(inserted) << "Duplicate closed-prefix guard";
    for (int j = 0; j < count; ++j) {
      const auto* site = cuts.At(wire.arms[i++]);
      const auto slot = wire.arms[i++];
      const auto commands = decoded.commands.find(site);
      CHECK(slot >= 0 && commands != decoded.commands.end() &&
            static_cast<size_t>(slot) < commands->second.size())
          << "Closed-prefix guard references a missing command";
      entry->second.push_back({site, static_cast<size_t>(slot)});
    }
  }
}

std::string ClosedPlanEvidence(const ClosedPrefixPlan& plan, const std::optional<std::vector<int>>& eligible,
                               const SyncParameterBounds& parameters,
                               const std::optional<std::pair<int64_t, int64_t>>& blocks) {
  // Labels delimit the typed fields; all changing numeric fields use decimal
  // serialization. The native completion op belongs to the target's contract.
  auto evidence = plan.terminal_completion + "|palette";
  if (eligible) {
    for (const int id : *eligible) {
      evidence += ":" + std::to_string(id);
    }
  } else {
    evidence += ":default";
  }
  evidence += "|blocks";
  if (blocks) {
    evidence += ":" + std::to_string(blocks->first) + ":" + std::to_string(blocks->second);
  }
  evidence += "|parameters";
  for (const auto& [index, bounds] : parameters) {
    evidence += ":" + std::to_string(index) + ":" + std::to_string(bounds.first) + ":" +
                std::to_string(bounds.second);
  }
  evidence += "|reservations";
  for (const auto& [direction, ids] : plan.resources.reservations) {
    for (const int id : ids) {
      evidence += ":" + std::to_string(static_cast<int>(direction.first)) + ":" +
                  std::to_string(static_cast<int>(direction.second)) + ":" + std::to_string(id);
    }
  }
  return evidence;
}

void VerifyClosedPrefixPlan(const FunctionPtr& original, const ClosedPrefixPlan& plan, Discover& discovered,
                            const SyncControlRangeProver& prover,
                            const std::optional<std::vector<int>>& eligible, bool complete_invocation,
                            PhysicalSyncRealization& result) {
  using replay::StepKind;
  const auto& contract = backend::RequireLocalSyncExecutionContract(plan.resources.target);
  std::set<const Stmt*> checked;
  const auto commands_at = [&](const StmtPtr& cut) -> const std::vector<replay::Step>& {
    const auto found = plan.commands.find(cut.get());
    CHECK_SPAN(found != plan.commands.end() && checked.insert(cut.get()).second, cut->span_)
        << "Closed-prefix plan misses an original logical cut";
    return found->second;
  };
  for (const auto& cut : discovered.erased_defs) {
    CHECK(commands_at(cut).empty()) << "Closed-prefix token erase unexpectedly emits a command";
  }
  for (const auto& cut : discovered.erased_waits) {
    CHECK(commands_at(cut).empty()) << "Closed-prefix completed wait unexpectedly emits a command";
  }
  for (const auto& local : discovered.local) {
    CHECK(commands_at(local.cuts[0]).empty()) << "Closed-prefix local record unexpectedly emits a command";
    const auto& wait = commands_at(local.cuts[1]);
    const bool barrier = NeedsLocalBarrier(original->func_type_, local.pipe, contract);
    CHECK((!barrier && wait.empty()) ||
          (barrier && wait.size() == 1 && wait.front().kind == StepKind::Barrier &&
           wait.front().direction == SyncDirection(local.pipe, local.pipe) && wait.front().id == 0))
        << "Closed-prefix plan changes an authored local barrier";
  }

  const auto recurrence = ProveChainBanks(original, discovered);
  result.closed_prefix_suffix_visits = Assignment::PlanOneWayClosure(original, discovered, prover, recurrence);
  bool verified_chain_banks = recurrence != ChainBanks::Unproven;
  std::set<std::pair<SyncDirection, int>> chain_banks;
  std::map<ClosedPrefixCommandSite, size_t> pairs;
  size_t family = 0;
  const auto register_pair = [&](ClosedPrefixCommandSite set, ClosedPrefixCommandSite wait) {
    ++family;
    CHECK(pairs.emplace(set, family).second && pairs.emplace(wait, family).second)
        << "Duplicate closed-prefix publication/consumption role";
  };
  for (const auto& transaction : discovered.one_way) {
    const auto& record = commands_at(transaction.record_cut);
    const auto& wait = commands_at(transaction.wait_cut);
    const SyncDirection direction{transaction.source, transaction.destination};
    CHECK(record.size() == 1 && record[0].kind == StepKind::Set && record[0].direction == direction &&
          (wait.size() == 1 || wait.size() == 3) && wait[0].kind == StepKind::Wait &&
          wait[0].direction == direction && wait[0].id == record[0].id)
        << "Closed-prefix plan changes an authored publication or consuming wait";
    register_pair({transaction.record_cut.get(), 0}, {transaction.wait_cut.get(), 0});
    if (verified_chain_banks) {
      verified_chain_banks = wait.size() == 1 &&
                             (recurrence == ChainBanks::SharedByDirection ||
                              chain_banks.emplace(direction, record[0].id).second);
    }
    if (wait.size() == 3) {
      const SyncDirection reverse{direction.second, direction.first};
      CHECK(transaction.needs_return_ack && wait[1].kind == StepKind::Set && wait[2].kind == StepKind::Wait &&
            wait[1].direction == reverse && wait[2].direction == reverse && wait[1].id == wait[2].id)
          << "Closed-prefix plan has an invalid reverse acknowledgment";
      register_pair({transaction.wait_cut.get(), 1}, {transaction.wait_cut.get(), 2});
    } else if (transaction.needs_return_ack) {
      CHECK(complete_invocation) << "Closed-prefix plan removed an acknowledgment at a partial boundary";
      ++result.closed_prefix_removed_ack_pairs;
    }
  }
  CHECK(checked.size() == plan.commands.size()) << "Closed-prefix plan replaces a non-token cut";

  SyncPlacementPalette palette(original, plan.resources, eligible);
  SyncNativeReservations used;
  for (const auto& [cut, commands] : plan.commands) {
    for (const auto& command : commands) {
      if (command.kind == StepKind::Barrier) {
        ++result.barrier_sites;
        continue;
      }
      CHECK_SPAN(palette.Allows(command.direction, command.id), cut->span_)
          << "Closed-prefix plan uses an ineligible or natively reserved directional ID";
      if (used[command.direction].insert(command.id).second) {
        ++result.reserved_lanes;
      }
      result.set_sites += command.kind == StepKind::Set;
      result.wait_sites += command.kind == StepKind::Wait;
    }
  }
  CHECK(verified_chain_banks ||
        VerifyClosedPrefixEventPlan(original, plan.resources.target, prover, plan.commands, pairs))
      << "Closed-prefix plan cannot prove consuming-event reuse on every path";
  if (!plan.equivalent_arms.empty()) {
    CHECK(complete_invocation) << "Closed-prefix plan changes guard encoding at a partial boundary";
    FoldUniformSyncBranches fold(original, plan.resources.target, &plan.commands, &plan.equivalent_arms);
    fold.VisitStmt(original->body_);
    CHECK(fold.TakeArmSelections().size() == plan.equivalent_arms.size())
        << "Closed-prefix plan has an unproved equivalent guard arm";
    result.control_statement_visits += fold.InspectedStatements();
    result.control_expression_visits += fold.InspectedExpressions();
    result.simplified_guard_sites += fold.FoldedBranches();
  }
}

std::shared_ptr<const SyncRegionResourceSummary> SummarizeClosedPrefixResources(
    const ClosedPrefixPlan& plan, const PhysicalSyncRealization& result) {
  SyncRegionResourceSummary summary{plan.resources.target,   plan.resources.core, {}, {}, {},
                                    plan.terminal_completion};
  // Native reservations in the source are separate from banks unavailable
  // only because the child borrows a parent's qualified palette.
  for (const auto& [source, destination, id] : result.native_reserved_ids) {
    summary.native[{source, destination}].insert(id);
  }
  for (const auto& [cut, commands] : plan.commands) {
    for (const auto& command : commands) {
      if (command.kind == replay::StepKind::Set || command.kind == replay::StepKind::Wait) {
        summary.consuming[command.direction].insert(command.id);
      }
    }
  }
  return std::make_shared<const SyncRegionResourceSummary>(std::move(summary));
}

// Consume a verified original-cut overlay directly. The emitter performs
// no matching, ID selection, or conditional equivalence queries.
class EmitClosedPrefixPlan : public FixedSyncCutMaterializer {
 public:
  explicit EmitClosedPrefixPlan(const ClosedPrefixPlan& plan)
      : FixedSyncCutMaterializer(plan.commands, plan.resources), plan_(plan) {}

 protected:
  StmtPtr VisitStmt_(const IfStmtPtr& original) override {
    const auto arm = plan_.equivalent_arms.find(original.get());
    if (arm == plan_.equivalent_arms.end()) {
      return SyncStatementMutator::VisitStmt_(original);
    }
    std::vector<StmtPtr> commands;
    commands.reserve(arm->second.size());
    for (const auto& site : arm->second) {
      auto call = PhysicalSyncCommandCall(plan_.commands.at(site.cut).at(site.slot), plan_.resources.core,
                                          site.cut->span_, execution_);
      commands.push_back(std::make_shared<EvalStmt>(std::move(call), site.cut->span_));
    }
    return std::make_shared<SeqStmts>(std::move(commands), original->span_);
  }

 private:
  const ClosedPrefixPlan& plan_;
};

class Emit : public SyncStatementMutator {
 public:
  Emit(const Assignment& assignment, FunctionType core, const backend::LocalSyncExecutionContract& execution,
       const std::map<const ForStmt*, StmtPtr>& children, const SyncControlRangeProver* handoff_prover,
       bool collect_forward_commands)
      : assignment_(assignment),
        execution_(execution),
        core_(core),
        children_(children),
        handoff_prover_(handoff_prover),
        collect_forward_commands_(collect_forward_commands) {}

  std::vector<HandoffEntry> handoffs;
  std::vector<std::array<StmtPtr, 2>> acknowledgments;
  std::map<const Stmt*, StmtPtr> forward_commands;
  std::map<const ForStmt*, HandoffLoop> handoff_loops;

  FunctionPtr Rewrite(const FunctionPtr& function) {
    const auto body = VisitStmt(function->body_);
    return std::make_shared<Function>(function->name_, function->params_, function->param_directions_,
                                      function->return_types_, body, function->span_, function->func_type_,
                                      function->level_, function->role_, function->attrs_,
                                      function->requires_runtime_binding_, function->ir_stage_);
  }

 protected:
  StmtPtr VisitStmt_(const SeqStmtsPtr& sequence) override {
    std::vector<StmtPtr> rewritten;
    rewritten.reserve(sequence->stmts_.size());
    std::vector<StmtPtr> generated_tail;
    for (const auto& statement : sequence->stmts_) {
      auto next = VisitStmt(statement);
      // Keep each contiguous run of generated commands at its own entry.
      // The regional query distinguishes reaching predecessors and visits.
      if (handoff_prover_) {
        const auto loop = As<ForStmt>(statement);
        if (loop && children_.count(loop.get())) {
          if (!generated_tail.empty()) {
            handoffs.push_back({std::move(generated_tail), repeated_parent_, loop});
          }
          generated_tail.clear();
        } else if (assignment_.Find(statement)) {
          if (const auto commands = As<SeqStmts>(next))
            generated_tail.insert(generated_tail.end(), commands->stmts_.begin(), commands->stmts_.end());
          else
            generated_tail.push_back(next);
        } else {
          generated_tail.clear();
        }
      }
      if (const auto nested = As<SeqStmts>(next)) {
        for (const auto& item : nested->stmts_) rewritten.push_back(item);
      } else {
        rewritten.push_back(std::move(next));
      }
    }
    return std::make_shared<SeqStmts>(std::move(rewritten), sequence->span_);
  }

  StmtPtr VisitStmt_(const ForStmtPtr& loop) override {
    const auto found = children_.find(loop.get());
    if (found != children_.end()) {
      return found->second;
    }
    const auto enclosing = repeated_parent_;
    const bool qualified = handoff_prover_ && loop->kind_ == ForKind::Sequential &&
                           handoff_prover_->HasSafeNonnegativeLoopBounds(loop.get()) &&
                           loop->hardware_loop_policy_ == HardwareLoopPolicy::Auto;
    if (!qualified) {
      repeated_parent_ = nullptr;
    }
    const auto at_most_one = qualified && handoff_prover_->IsAtMostOneTrip(loop.get());
    if (qualified && !at_most_one) {
      const bool ready_start = GetScalarDtype(loop->start_) == DataType::INDEX &&
                               (As<Var>(loop->start_) || As<ConstInt>(loop->start_));
      repeated_parent_ = ready_start ? loop : nullptr;
    }
    auto rewritten = SyncStatementMutator::VisitStmt_(loop);
    repeated_parent_ = enclosing;
    if (qualified) {
      handoff_loops.emplace(
          As<ForStmt>(rewritten).get(),
          HandoffLoop{loop.get(), handoff_prover_->IsPositiveTrip(loop.get()), at_most_one});
    }
    return rewritten;
  }

  StmtPtr VisitStmt_(const WhileStmtPtr& loop) override {
    const auto enclosing = std::exchange(repeated_parent_, nullptr);
    auto rewritten = SyncStatementMutator::VisitStmt_(loop);
    repeated_parent_ = enclosing;
    return rewritten;
  }

 public:
  StmtPtr VisitStmt(const StmtPtr& statement) override {
    const auto command = assignment_.Find(statement);
    if (!command) {
      return SyncStatementMutator::VisitStmt(statement);
    }
    auto materialized =
        MaterializeSyncPlacementScript(AssignedSyncScript(*command), core_, statement->span_, execution_);
    switch (command->kind) {
      case CommandKind::SetWaitAck: {
        const auto& commands = As<SeqStmts>(materialized)->stmts_;
        if (collect_forward_commands_) {
          forward_commands.emplace(statement.get(), commands[0]);
        }
        acknowledgments.push_back({commands[1], commands[2]});
        break;
      }
      case CommandKind::SetFlag:
      case CommandKind::WaitFlag:
        if (collect_forward_commands_) {
          forward_commands.emplace(statement.get(), materialized);
        }
        break;
      case CommandKind::Barrier:
      case CommandKind::Erase:
        break;
    }
    return materialized;
  }

 private:
  const Assignment& assignment_;
  const backend::LocalSyncExecutionContract& execution_;
  FunctionType core_;
  const std::map<const ForStmt*, StmtPtr>& children_;
  const SyncControlRangeProver* handoff_prover_;
  bool collect_forward_commands_;
  ForStmtPtr repeated_parent_;
};

}  // namespace

bool QualifyLocalSyncInvocation(const FunctionPtr& function, const std::string& target,
                                const GmAliasPartition* gm) {
  if (!function || function->ir_stage_ != FunctionIRStage::Buffer ||
      (function->func_type_ != FunctionType::AIC && function->func_type_ != FunctionType::AIV))
    return false;
  if (function->requires_runtime_binding_ || function->HasAttr(kAttrExternalSource) ||
      function->HasAttr(kAttrBuiltinTemplateDir))
    return false;
  backend::RequireLocalSyncExecutionContract(target);
  NativeOperations native(function->func_type_, target, nullptr, gm);
  native.VisitFunction(function);
  const BufferRuntimeValidAnalysis metadata(function);
  if (const auto& issue = metadata.issue()) CHECK_SPAN(false, issue->call->span_) << issue->message;
  return !native.payloads.empty();
}

namespace {
bool HasMatchingClosedPrefixUses(const FunctionPtr& function, const Discover& discovered,
                                 bool has_boundary_reader = false) {
  if (discovered.unsupported_syntax) return false;
  if (!has_boundary_reader && discovered.local.empty() && discovered.one_way.empty() &&
      discovered.children.empty()) {
    return false;
  }

  // Reject token fanout, carried iter_args, or non-trivial token containers (e.g. TupleType([SyncTokenType]))
  // so both HasOnlyClosedPrefixSyntax and TryLowerClosedPrefixSync agree on finite/exact shapes.
  class CombinedTokenCheck : public IRVisitor {
   public:
    size_t uses = 0;
    bool supported = true;
    explicit CombinedTokenCheck(const std::vector<ForStmtPtr>& children) {
      for (const auto& child : children) child_scopes_.insert(child.get());
    }
    void VisitStmt_(const ForStmtPtr& loop) override {
      if (child_scopes_.count(loop.get())) return;
      IRVisitor::VisitStmt_(loop);
    }
    void VisitStmt_(const AssignStmtPtr& statement) override {
      if (As<SyncTokenType>(statement->var_->GetType())) return;
      IRVisitor::VisitStmt_(statement);
    }
    void VisitStmt_(const EvalStmtPtr& statement) override {
      if (const auto call = As<Call>(statement->expr_); call && IsOp(call, "sync.wait")) {
        if (!call->args_.empty()) ++uses;
        return;
      }
      IRVisitor::VisitStmt_(statement);
    }
    void VisitExpr(const ExprPtr& expression) override {
      if (!expression || !visited_.insert(expression.get()).second) return;
      if (ContainsSyncTokenType(expression->GetType())) supported = false;
      IRVisitor::VisitExpr(expression);
    }
    void VisitExpr_(const CallPtr& call) override {
      if (IsOp(call, "sync.wait") && !call->args_.empty()) ++uses;
      IRVisitor::VisitExpr_(call);
    }

   private:
    std::set<const ForStmt*> child_scopes_;
    std::unordered_set<const Expr*> visited_;
  } check(discovered.children);
  check.VisitFunction(function);
  if (!check.supported) return false;
  const size_t expected_uses =
      discovered.local.size() + discovered.one_way.size() + discovered.erased_waits.size();
  return check.uses == expected_uses;
}

class RetainedCommandInventory : public IRVisitor {
 public:
  RetainedCommandInventory(const ForStmt* owner, RetainedRegionResourceContracts* retained)
      : owner_(owner), retained_(retained) {}

  SyncNativeReservations consuming;
  std::set<SyncDirection> dynamic;

  void VisitStmt_(const EvalStmtPtr& statement) override {
    const auto call = As<Call>(statement->expr_);
    if (!IsOp(call, "system.set_flag") && !IsOp(call, "system.wait_flag")) {
      return;
    }
    const SyncDirection direction{Pipe(call, "src_pipe"), Pipe(call, "dst_pipe")};
    const auto id = call->GetKwarg<int>("event_id", -1);
    if (id < 0 || !call->args_.empty()) {
      dynamic.insert(direction);
    } else {
      consuming[direction].insert(id);
    }
    if (retained_) {
      const auto [where, inserted] = retained_->command_owners.emplace(statement.get(), owner_);
      INTERNAL_CHECK(inserted || where->second == owner_)
          << "Synchronization command has overlapping retained resource owners";
    }
  }
  void VisitExpr(const ExprPtr&) override {}

 private:
  const ForStmt* owner_;
  RetainedRegionResourceContracts* retained_;
};

// Bind the independently selected resource summary to the original child
// cut. Fixed scoped assignments can also prove the local rearm legs on the
// edges of a bank's clipped progression. A parent must still establish its
// access obligations and activity on both sides of the backedge.
void BindRetainedChildResources(const ForStmtPtr& child, const FunctionPtr& logical, const StmtPtr& physical,
                                const LoweredLogicalSync& lowered, const std::string& target,
                                RetainedRegionResourceContracts& retained, bool recurring) {
  RetainedCommandInventory inventory(child.get(), &retained);
  inventory.VisitStmt(physical);
  NativeOperations native(logical->func_type_, target);
  native.VisitFunction(logical);
  auto fixed = SyncNativeClaims(logical, native.all_native_payloads, target);
  SyncRegionResourceSummary resource{target,
                                     logical->func_type_,
                                     std::move(fixed),
                                     std::move(inventory.consuming),
                                     std::move(inventory.dynamic),
                                     {}};
  if (lowered.physical_cases.size() == 1 && lowered.physical_cases.front().region_resources) {
    const auto& claim = *lowered.physical_cases.front().region_resources;
    CHECK_SPAN(claim.target == resource.target && claim.core == resource.core &&
                   claim.native == resource.native && claim.consuming == resource.consuming &&
                   claim.dynamic_consuming == resource.dynamic_consuming &&
                   claim.terminal_completion_op.empty(),
               child->span_)
        << "Retained child resource contract differs from its emitted commands or borrowing boundary";
    resource = claim;
  }
  if (recurring && lowered.physical_cases.size() == 1 && lowered.physical_cases.front().assignment) {
    resource.recurring_banks =
        FindRetainedRecurringBanks(child, physical, *lowered.physical_cases.front().assignment, resource);
  }
  retained.scopes.emplace(child.get(), std::move(resource));
}

void ExcludeRetainedBanks(const SyncRegionResourceSummary& resource, const FunctionPtr& owner,
                          const std::optional<std::vector<int>>& eligible,
                          SyncNativeReservations& unavailable) {
  for (const auto* claims : {&resource.native, &resource.consuming}) {
    for (const auto& [direction, ids] : *claims) {
      unavailable[direction].insert(ids.begin(), ids.end());
    }
  }
  for (const auto& direction : resource.dynamic_consuming) {
    const auto remaining = SyncEligibleIds(owner, resource.target, direction, eligible, unavailable);
    unavailable[direction].insert(remaining.begin(), remaining.end());
  }
}

using RecurringAssignments = std::map<const ForStmt*, std::shared_ptr<const AssignedSyncPlan>>;

bool TryExtendAutoSyncRecurrence(PhysicalSyncRealization& result, const FunctionPtr& original,
                                 const FunctionPtr& logical, const std::string& target,
                                 const SyncParameterBounds& parameters,
                                 const std::optional<std::pair<int64_t, int64_t>>& blocks,
                                 const GmAliasPartition& gm, const std::vector<HandoffEntry>& handoffs,
                                 const RetainedRegionResourceContracts& retained,
                                 const RecurringAssignments& assignments, SyncNativeReservations native,
                                 size_t control_budget) {
  if (assignments.empty()) {
    return false;
  }
  for (const auto& [source, destination, id] : result.native_reserved_ids) {
    native[{source, destination}].insert(id);
  }
  for (const auto& [scope, resources] : retained.scopes) {
    (void)scope;
    for (const auto& [direction, ids] : resources.native) {
      native[direction].insert(ids.begin(), ids.end());
    }
  }
  // Replaying a parent is optional and bounded. Promote at most one entry per
  // owner; its certificate is derived from the still-unmodified logical plan.
  size_t attempts = 0;
  constexpr size_t kRecurrenceAttemptLimit = 8;
  for (const auto& handoff : handoffs) {
    const auto assignment = assignments.find(handoff.child.get());
    if (!handoff.repeated_parent || assignment == assignments.end()) {
      continue;
    }
    std::map<SyncDirection, std::vector<SyncRetainedRecurringBank>> candidates;
    for (const auto& bank : retained.scopes.at(handoff.child.get()).recurring_banks) {
      candidates[bank.direction].push_back(bank);
    }
    for (const auto& [direction, banks] : candidates) {
      if (++attempts > kRecurrenceAttemptLimit) {
        return false;
      }
      std::string refusal = "Original parent crossing obligations are unproved";
      try {
        if (ProveRetainedRecurringHandoff(original, logical, handoff.repeated_parent, handoff.child,
                                          direction, banks, *assignment->second, target, parameters, blocks,
                                          gm, &refusal) &&
            ExtendRetainedRecurringHandoff(result, target, handoff, banks, native, retained, control_budget,
                                           refusal)) {
          result.allocation_attempts.push_back({direction.first, direction.second,
                                                "retained_recurring_handoff",
                                                "Extended qualified child banks"});
          return true;
        }
      } catch (const pypto::ValueError& error) {
        // An optional recurrence must leave the independently checked
        // generated parent entry and child assignment usable on refusal.
        refusal = error.what();
      }
      result.allocation_attempts.push_back(
          {direction.first, direction.second, "retained_recurring_handoff_declined", std::move(refusal)});
    }
  }
  return false;
}

void AppendChildScheduleReceipt(PhysicalSyncRealization& parent, PhysicalSyncRealization& child,
                                const std::string& region) {
  // Bindings have local loop ordinals and may use a standalone "<function>"
  // receipt. Qualify both choices and their gap references at the splice site.
  for (auto& choice : child.schedule_choices) {
    choice.loop = region + choice.loop;
    parent.schedule_choices.push_back(std::move(choice));
  }
  for (auto& gap : child.schedule_parent_gaps) {
    gap.loop = region + gap.loop;
    parent.schedule_parent_gaps.push_back(std::move(gap));
  }
  for (auto& fold : child.deferred_payload_flag_folds) {
    parent.deferred_payload_flag_folds.push_back(std::move(fold));
  }
  // Add schedule work for each invocation case. The shared schedule compiler
  // charges invocation-wide work to the first case. Growth uses the budget
  // debits below, and the final census measures the composed function.
  for (auto member : {&PhysicalSyncRealization::guard_sites,
                      &PhysicalSyncRealization::shared_guard_sites,
                      &PhysicalSyncRealization::control_statement_visits,
                      &PhysicalSyncRealization::shared_composed_guard_sites,
                      &PhysicalSyncRealization::simplified_guard_sites,
                      &PhysicalSyncRealization::shared_control_values,
                      &PhysicalSyncRealization::cut_domain_interval_visits,
                      &PhysicalSyncRealization::cut_case_comparisons,
                      &PhysicalSyncRealization::coalesced_cut_cases,
                      &PhysicalSyncRealization::case_sequence_visits,
                      &PhysicalSyncRealization::case_sequence_comparisons,
                      &PhysicalSyncRealization::factored_case_cuts,
                      &PhysicalSyncRealization::shared_disjoint_case_cuts,
                      &PhysicalSyncRealization::endpoint_domain_entries,
                      &PhysicalSyncRealization::endpoint_predicates_constructed,
                      &PhysicalSyncRealization::normalized_endpoint_bounds,
                      &PhysicalSyncRealization::control_descriptors,
                      &PhysicalSyncRealization::materialized_control_statements,
                      &PhysicalSyncRealization::invocation_scheduled_loops,
                      &PhysicalSyncRealization::invocation_schedule_groups,
                      &PhysicalSyncRealization::invocation_schedule_visits,
                      &PhysicalSyncRealization::invocation_schedule_comparisons,
                      &PhysicalSyncRealization::invocation_schedule_model_saving,
                      &PhysicalSyncRealization::schedule_name_scans,
                      &PhysicalSyncRealization::schedule_name_visits,
                      &PhysicalSyncRealization::schedule_inspected_descriptors,
                      &PhysicalSyncRealization::schedule_inspected_expressions,
                      &PhysicalSyncRealization::regular_schedule_candidates,
                      &PhysicalSyncRealization::regular_schedule_loops,
                      &PhysicalSyncRealization::regular_schedule_boundaries,
                      &PhysicalSyncRealization::regular_schedule_body_copies,
                      &PhysicalSyncRealization::regular_schedule_payload_copies,
                      &PhysicalSyncRealization::regular_schedule_model_saving,
                      &PhysicalSyncRealization::assigned_schedule_endpoints,
                      &PhysicalSyncRealization::schedule_candidates,
                      &PhysicalSyncRealization::scheduled_loops,
                      &PhysicalSyncRealization::schedule_boundary_commands,
                      &PhysicalSyncRealization::schedule_size_refusals,
                      &PhysicalSyncRealization::schedule_body_visits,
                      &PhysicalSyncRealization::schedule_descriptor_visits,
                      &PhysicalSyncRealization::schedule_original_nodes,
                      &PhysicalSyncRealization::schedule_candidate_nodes,
                      &PhysicalSyncRealization::control_expression_visits}) {
    auto& total = parent.*member;
    total += std::min(child.*member, std::numeric_limits<size_t>::max() - total);
  }
}

// Walk original control cuts with actual child directions. Both arms start
// with the entering claims; only a following cut sees the union of the arms.
class ChildEntryVerifier : public IRVisitor {
 public:
  ChildEntryVerifier(const Discover& discovered, const RetainedRegionResourceContracts& retained)
      : discovered_(discovered), retained_(retained) {}

 protected:
  void VisitExpr(const ExprPtr&) override {}
  void VisitStmt_(const IfStmtPtr& branch) override {
    const uint64_t before = prior_directions_;
    VisitStmt(branch->then_body_->stmts_);
    const uint64_t after_then = prior_directions_;
    prior_directions_ = before;
    if (branch->HasElse()) {
      VisitStmt(branch->else_body_->stmts_);
    }
    prior_directions_ |= after_then;
  }
  void VisitStmt_(const ForStmtPtr& loop) override {
    const auto child = retained_.scopes.find(loop.get());
    if (child == retained_.scopes.end()) {
      IRVisitor::VisitStmt_(loop);
      return;
    }
    const auto entry = discovered_.entries.find(loop.get());
    CHECK(entry != discovered_.entries.end()) << "Closed child lacks an original entry protocol cut";
    const bool loop_nested = discovered_.loop_nested_children.count(loop.get()) != 0;
    const bool first_visit = loop->HasAttr(kClosedSyncChildFirstVisitAttr);
    CHECK(!first_visit || !loop_nested)
        << "First-visit closed child cannot appear inside a multi-trip loop or after an earlier child";
    const auto& resource = child->second;
    std::set<SyncDirection> directions = resource.dynamic_consuming;
    for (const auto* claims : {&resource.native, &resource.consuming}) {
      for (const auto& [direction, ids] : *claims) {
        if (direction.first != direction.second && !ids.empty()) {
          directions.insert(direction);
        }
      }
    }
    uint64_t mask = 0;
    for (const auto& [producer, consumer] : directions) {
      const auto bit = SyncDirectionBit(producer, consumer);
      const bool prior_claim = (prior_directions_ & bit) != 0;
      CHECK(!first_visit || !prior_claim)
          << "First-visit closed child cannot appear inside a multi-trip loop or after an earlier child";
      if (!first_visit && (loop_nested || prior_directions_ == 0 || prior_claim)) {
        CHECK((entry->second[static_cast<size_t>(consumer)] & RelayPipeBit(producer)) != 0)
            << "Closed child entry lacks a participating-pipe acknowledgment; cross-visit rearm unproved";
      }
      mask |= bit;
    }
    prior_directions_ |= mask;
  }

 private:
  const Discover& discovered_;
  const RetainedRegionResourceContracts& retained_;
  uint64_t prior_directions_ = 0;
};
}  // namespace

void CheckRetainedRecipeBanks(const StmtPtr& recipe, const SyncEventBankMap& banks) {
  RetainedCommandInventory observed(nullptr, nullptr);
  observed.VisitStmt(recipe);
  CHECK(observed.dynamic.empty() && observed.consuming == banks)
      << "Retained resource claim disagrees with the recipe's consuming banks";
}

bool HasOnlyClosedPrefixSyntax(const FunctionPtr& function, const StagedSyncPlan& plan) {
  if (HasRegionalReaderProtocol(function) || function->GetAttr<bool>(kAttrAutosyncRetainedReaderExports) ||
      ParseClosedRotatingPrefixes(function)) {
    return true;
  }
  Discover discovered;
  discovered.VisitFunction(function);
  if (!HasMatchingClosedPrefixUses(function, discovered)) return false;
  if (plan.PrefersClosedPrefix()) {
    return true;
  }
  if (discovered.has_closed_pair || !discovered.children.empty()) return true;
  return discovered.has_while || !discovered.has_payload || (discovered.has_if && !discovered.has_for);
}

std::optional<std::set<SyncDirection>> PlanClosedPrefixEventDirections(
    const FunctionPtr& function, const SyncParameterBounds& parameters,
    const std::optional<std::pair<int64_t, int64_t>>& blocks) {
  const SyncControlRangeProver prover(function, parameters, blocks);
  Discover discovered(&prover);
  discovered.VisitFunction(function);
  if (!HasMatchingClosedPrefixUses(function, discovered) || !discovered.children.empty()) {
    return std::nullopt;
  }
  Assignment::PlanOneWayClosure(function, discovered, prover, ProveChainBanks(function, discovered));
  std::set<SyncDirection> directions;
  for (const auto& transaction : discovered.one_way) {
    directions.emplace(transaction.source, transaction.destination);
    if (transaction.needs_return_ack) {
      directions.emplace(transaction.destination, transaction.source);
    }
  }
  return directions;
}

bool HasClosedSyncChild(const FunctionPtr& function) {
  if (!function || !function->body_) return false;
  class Finder : public IRVisitor {
   public:
    bool found = false;
    void VisitExpr(const ExprPtr&) override {}
    void VisitStmt(const StmtPtr& s) override {
      if (!found && s) IRVisitor::VisitStmt(s);
    }
    void VisitStmt_(const ForStmtPtr& loop) override {
      if (loop->HasAttr(kClosedSyncChildAttr)) {
        found = true;
        return;
      }
      IRVisitor::VisitStmt_(loop);
    }
  } finder;
  finder.VisitFunction(function);
  return finder.found;
}

namespace {
PhysicalSyncRealization FinishClosedPrefixPlacement(
    const FunctionPtr& owner, const ClosedPrefixPlan& plan, Discover& discovered,
    const SyncControlRangeProver& prover, const std::optional<std::vector<int>>& eligible,
    const SyncParameterBounds& parameters, const std::optional<std::pair<int64_t, int64_t>>& blocks,
    bool complete_invocation, bool verify_live, std::vector<uint8_t>* frozen,
    PhysicalSyncRealization result) {
  result.terminal_completion_op = plan.terminal_completion;
  if (verify_live) {
    VerifyClosedPrefixPlan(owner, plan, discovered, prover, eligible, complete_invocation, result);
  } else if (frozen) {
    PhysicalSyncRealization verified;
    VerifyClosedPrefixPlan(owner, plan, discovered, prover, eligible, complete_invocation, verified);
  }
  result.region_resources = SummarizeClosedPrefixResources(plan, result);
  if (frozen) {
    CHECK(std::none_of(owner->attrs_.begin(), owner->attrs_.end(), [](const auto& attr) {
      return IsClosedPlanAttribute(attr.first);
    })) << "Original closed-prefix owner has plan-envelope attributes";
    OriginalSyncCutInventory cuts;
    cuts.VisitStmt(owner->body_);
    const auto wire = EncodeClosedPrefix(plan, cuts);
    auto envelope = MutableCopy(owner);
    envelope->attrs_.emplace_back(kClosedPlanTag, 1);
    envelope->attrs_.emplace_back(kClosedPlanTarget, plan.resources.target);
    envelope->attrs_.emplace_back(kClosedPlanEvidence,
                                  ClosedPlanEvidence(plan, eligible, parameters, blocks));
    envelope->attrs_.emplace_back(kClosedPlanCommands, wire.commands);
    envelope->attrs_.emplace_back(kClosedPlanArms, wire.arms);
    auto bytes = serialization::Serialize(envelope);
    CHECK(bytes.size() <= kClosedPlanBytes) << "Closed-prefix plan exceeds its serialization budget";
    *frozen = std::move(bytes);
    return result;
  }
  auto materialized = MutableCopy(owner);
  materialized->body_ = EmitClosedPrefixPlan(plan).VisitStmt(owner->body_);
  result.function = std::move(materialized);
  return result;
}

std::optional<PhysicalSyncRealization> TryBindExactChainPlacement(
    const FunctionPtr& owner, Discover& discovered, const NativeOperations& native,
    const SyncControlRangeProver& prover, const std::string& target,
    const std::optional<std::vector<int>>& eligible, const SyncNativeReservations& reservations,
    const SyncParameterBounds& parameters, const std::optional<std::pair<int64_t, int64_t>>& blocks,
    bool complete_invocation, std::vector<uint8_t>* frozen, const GmAliasPartition* gm) {
  const auto& execution = backend::RequireLocalSyncExecutionContract(target);
  CHECK(execution.set_completes_source_prefix && execution.wait_consumes_before_advance)
      << "Exact local chain requires ordered consuming event commands";
  PhysicalSyncRealization result;
  ClosedPrefixPlan plan{
      {target, owner->func_type_, SyncNativeClaims(owner, native.all_native_payloads, target, gm)},
      {},
      {},
      complete_invocation ? execution.terminal_completion_op : ""};
  for (const auto& [direction, ids] : plan.resources.reservations) {
    for (const auto id : ids) result.native_reserved_ids.emplace_back(direction.first, direction.second, id);
  }
  for (const auto& [direction, ids] : reservations) {
    plan.resources.reservations[direction].insert(ids.begin(), ids.end());
  }

  // Each syntactic transaction is one periodic stream. Its matching wait
  // precedes the recurrence publication by the proved pipe cycle. Preserve
  // the incumbent distinct lanes for transactions in the same direction.
  std::map<SyncDirection, std::pair<std::vector<int>, size_t>> pools;
  for (const auto& transaction : discovered.one_way) {
    const SyncDirection direction{transaction.source, transaction.destination};
    auto [pool, inserted] = pools.try_emplace(direction);
    auto& [ids, next] = pool->second;
    if (inserted) ids = SyncEligibleIds(owner, target, direction, eligible, plan.resources.reservations);
    CHECK(!ids.empty()) << "No eligible directional event for the fixed exact local chain";
    // A shortened, staged loop can admit lifetime sharing on a smaller bank.
    // Let the general allocator prove it when distinct lanes do not fit.
    if (next == ids.size()) return std::nullopt;
    const auto id = ids[next++];
    CHECK(plan.commands
              .emplace(transaction.record_cut.get(),
                       std::vector<replay::Step>{{replay::StepKind::Set, direction, id}})
              .second &&
          plan.commands
              .emplace(transaction.wait_cut.get(),
                       std::vector<replay::Step>{{replay::StepKind::Wait, direction, id}})
              .second)
        << "Exact local chain requires distinct original command cuts";
  }
  for (const auto& cut : discovered.erased_defs) plan.commands.try_emplace(cut.get());
  for (const auto& cut : discovered.erased_waits) plan.commands.try_emplace(cut.get());
  if (complete_invocation) {
    FoldUniformSyncBranches fold(owner, target, &plan.commands);
    fold.VisitStmt(owner->body_);
    plan.equivalent_arms = fold.TakeArmSelections();
    result.control_statement_visits = fold.InspectedStatements();
    result.control_expression_visits = fold.InspectedExpressions();
  }
  return FinishClosedPrefixPlacement(owner, plan, discovered, prover, eligible, parameters, blocks,
                                     complete_invocation, true, frozen, std::move(result));
}

struct RotatingBankAssignment {
  SyncResourcePlan plan;
  SyncNativeReservations reservations;
  std::vector<SyncAllocationAttemptReceipt> attempts;
  size_t lanes = 0;
};

RotatingBankAssignment BindRotatingBanks(
    const FunctionPtr& owner, const NativeOperations& native, Discover& discovered,
    ClosedRotatingPrefixes& carried, const std::string& target,
    const std::optional<std::vector<int>>& eligible_ids, const SyncParameterBounds& parameters,
    const std::optional<std::pair<int64_t, int64_t>>& blocks,
    const SyncNativeReservations& extra_reservations, const GmAliasPartition* gm, bool freeze,
    const SyncResourcePlan* loaded, std::optional<int64_t> launch_count) {
  const auto& function = carried.stripped;
  RotatingBankAssignment result;
  auto& allocated = result.plan;
  const auto native_claims = SyncNativeClaims(function, native.all_native_payloads, target, gm);
  SyncEventPalette palette(function, target, eligible_ids, native_claims, extra_reservations);
  const auto reserve = [&](auto& transaction, size_t phases) {
    const SyncDirection direction{transaction.source, transaction.destination};
    std::vector<int> chosen;
    std::string reason;
    const auto status = palette.ReservePhaseGroup(direction, phases, chosen, &reason);
    CHECK(status == SyncBindingStatus::Ok)
        << "Not enough events for consuming rotating prefix transport (" << reason << ")";
    const size_t index = allocated.phase_groups.size();
    if (loaded) {
      CHECK(index < loaded->phase_groups.size() && loaded->phase_groups[index].first == direction &&
            loaded->phase_groups[index].second == chosen)
          << "Rotating resource group or literal ID mismatch";
    }
    const auto& group =
        allocated.phase_groups.emplace_back(direction, loaded ? loaded->phase_groups[index].second : chosen)
            .second;
    std::string receipt = "Directional IDs";
    for (size_t phase = 0; phase < phases; ++phase) {
      const auto id = group[phase];
      transaction.ids[phase] = id;
      receipt += " " + std::to_string(id);
      ++result.lanes;
    }
    result.attempts.push_back(
        {direction.first, direction.second, "closed_rotating_prefix", std::move(receipt)});
  };
  for (auto& stream : carried.streams) {
    reserve(stream, stream.ids.size());
  }
  std::map<size_t, std::array<int, 1>> release_ids;
  for (auto& release : carried.releases) {
    const auto [lane, inserted] = release_ids.try_emplace(release.lane);
    if (inserted) {
      reserve(release, release.ids.size());
      lane->second = release.ids;
    } else {
      release.ids = lane->second;
    }
  }
  const auto detach_rearm = [&](const RotatingPrefixRearm& rearm) {
    const auto matched =
        std::find_if(discovered.one_way.begin(), discovered.one_way.end(), [&](const auto& pair) {
          return pair.record_cut == rearm.record && pair.wait_cut == rearm.wait &&
                 pair.source == rearm.source && pair.destination == rearm.destination;
        });
    CHECK(matched != discovered.one_way.end()) << "Rotating prefix requires a retained reverse completion";
    discovered.one_way.erase(matched);
  };
  if (!carried.reader_readiness.empty()) {
    auto& first = carried.reader_readiness.front();
    const SyncDirection direction{first.source, first.destination};
    if (palette.AvailableIds(direction).size() < first.ids.size()) {
      carried.reader_readiness.clear();
    } else {
      reserve(first, first.ids.size());
      for (auto& rearm : carried.reader_readiness) {
        detach_rearm(rearm);
        rearm.ids = first.ids;
      }
    }
  }

  // These two original reverse pairs stay at their original cuts. Their
  // source is the consumer pipe, and the forward capture following a rearm
  // on the opposite pipe includes the consuming reverse wait. The forward
  // wait executes one visit later (in the seed's first visit), before the
  // next same-ID reverse publication, also across enclosing visits.
  for (size_t i = 0; i < carried.rearms.size(); ++i) {
    auto& rearm = carried.rearms[i];
    detach_rearm(rearm);
    reserve(rearm, i == 0 ? 1 : rearm.ids.size());
  }
  if (freeze || loaded) {
    allocated.target = target;
    allocated.owner_digest = ComputeSyncOwnerDigest(owner);
    const ClosedPrefixPlan evidence{{target, owner->func_type_, palette.AllReservations()}, {}, {}, ""};
    allocated.assumptions_digest = ClosedPlanEvidence(evidence, eligible_ids, parameters, blocks);
    allocated.assumptions_digest +=
        "|launch=" + (launch_count ? std::to_string(*launch_count) : std::string("unknown"));
    if (gm) {
      allocated.assumptions_digest += gm->ValidatedDisjointGM().value_or(false) ? "|disjoint" : "|may_alias";
      for (auto i : gm->IsolatedFormals()) allocated.assumptions_digest += "|isolated=" + std::to_string(i);
      for (auto i : gm->CachedReadFormals()) allocated.assumptions_digest += "|cached=" + std::to_string(i);
    }
    CHECK(!loaded || (loaded->entries.empty() && loaded->schema_version == allocated.schema_version &&
                      loaded->target == target && loaded->owner_digest == allocated.owner_digest &&
                      loaded->assumptions_digest == allocated.assumptions_digest &&
                      loaded->phase_groups.size() == allocated.phase_groups.size()))
        << "Stale rotating sync resource plan, owner, or assumptions";
  }
  result.reservations = palette.DynamicReservations();
  return result;
}

std::optional<PhysicalSyncRealization> TryLowerClosedPrefixSyncImpl(
    const FunctionPtr& original, const std::string& target,
    const std::optional<std::vector<int>>& eligible_ids, const SyncNativeReservations& extra_reservations,
    const SyncParameterBounds& parameters, const std::optional<std::pair<int64_t, int64_t>>& blocks,
    const ImportedLocalSync* imported, const SyncSchedulePolicy& schedule_policy, bool complete_invocation,
    std::vector<uint8_t>* frozen, const GmAliasPartition* gm, const FunctionPtr& generated_sync_source,
    const ReaderPlanWire* loaded_reader = nullptr, const SyncResourcePlan* loaded_rotation = nullptr,
    std::optional<int64_t> launch_count = std::nullopt) {
  auto boundary = ParseRegionalReaderProtocol(original);
  auto retained_readers = imported || boundary ? std::nullopt : ParseRetainedReaderProtocol(original);
  auto carried =
      imported || boundary || retained_readers ? std::nullopt : ParseClosedRotatingPrefixes(original);
  CHECK(!loaded_rotation || carried) << "Staged rotating resource plan requires its original protocol";
  const auto& function = boundary           ? boundary->stripped
                         : retained_readers ? retained_readers->stripped
                         : carried          ? carried->stripped
                                            : original;
  const SyncControlRangeProver prover(function, parameters, blocks);
  Discover discovered(&prover);
  discovered.VisitFunction(function);
  if (!HasMatchingClosedPrefixUses(function, discovered, boundary.has_value())) return std::nullopt;
  CHECK(!frozen || (!imported && !carried && (boundary || retained_readers || discovered.children.empty())))
      << "Closed-prefix plan serialization requires a complete childless, nonrotating owner";
  CHECK(!loaded_reader || boundary || retained_readers)
      << "Closed-prefix reader placement has no original reader protocol";
  CHECK(!imported ||
        (discovered.children.empty() && imported->owner && imported->owner->name_ == function->name_ &&
         imported->owner->params_ == function->params_ &&
         imported->owner->func_type_ == function->func_type_))
      << "Imported local prefix protocols require their original native owner";
  CHECK(!function->requires_runtime_binding_ && !function->HasAttr(kAttrExternalSource) &&
        !function->HasAttr(kAttrBuiltinTemplateDir))
      << "Closed prefix protocols cannot replace an external invocation owner";

  NativeOperations native(function->func_type_, target, imported, gm);
  native.VisitFunction(function);
  auto reservations = extra_reservations;
  PhysicalSyncRealization boundary_resources;
  std::optional<ReaderSyncPlacement> reader_placement;
  if (boundary || retained_readers) {
    auto unavailable = SyncNativeClaims(function, native.all_native_payloads, target, gm);
    ReaderPlanWire wire;
    const auto* regional = boundary ? &*boundary : nullptr;
    const auto* retained = retained_readers ? &*retained_readers : nullptr;
    if (frozen || loaded_reader) {
      wire.cuts = ReaderPlanCuts(function, regional, retained);
      const auto& contract = backend::RequireLocalSyncExecutionContract(target);
      const ClosedPrefixPlan evidence{{target, function->func_type_, unavailable}, {}, {},
                                      complete_invocation ? contract.terminal_completion_op : ""};
      wire.evidence = ClosedPlanEvidence(evidence, eligible_ids, parameters, blocks);
      CHECK(!loaded_reader || (wire.cuts == loaded_reader->cuts && wire.evidence == loaded_reader->evidence))
          << "Closed-prefix reader placement changes an original capture cut or invocation evidence";
    }
    for (const auto& [direction, ids] : extra_reservations) {
      unavailable[direction].insert(ids.begin(), ids.end());
    }
    reader_placement = BindReaderSyncPlacement(regional, retained, target, eligible_ids, std::move(unavailable),
                                               reservations, boundary_resources,
                                               loaded_reader ? &loaded_reader->ids : nullptr);
    if (frozen) {
      wire.ids = ReaderPlacementIds(*reader_placement);
      *frozen = SerializeReaderPlan(original, target, wire);
    }
  }
  RotatingBankAssignment rotating_banks;
  if (carried) {
    rotating_banks =
        BindRotatingBanks(original, native, discovered, *carried, target, eligible_ids, parameters, blocks,
                          extra_reservations, gm, false, loaded_rotation, launch_count);
    reservations = std::move(rotating_banks.reservations);
  }
  const auto chain_banks = ProveChainBanks(function, discovered);
  if (!imported && !carried && !reader_placement && chain_banks == ChainBanks::PerTransaction) {
    if (auto chain =
            TryBindExactChainPlacement(function, discovered, native, prover, target, eligible_ids,
                                       reservations, parameters, blocks, complete_invocation, frozen, gm)) {
      return chain;
    }
  }
  const Assignment assignment(function, discovered, native, target, eligible_ids, reservations, prover, gm,
                              chain_banks);
  // The optional command replayers do not carry invocation-wide GM evidence.
  // Preserve the verified baseline commands when they encounter a cached read.
  // The optional deletion proofs use the stripped parent. In a composed
  // rotating owner its carried publications are materialized later. Preserve
  // the original child-entry services until a deletion can use that full tape.
  const bool can_replay = !imported && !native.HasCachedGmRead() && !(carried && !discovered.children.empty());
  const bool reconsider_acknowledgments =
      complete_invocation && can_replay && assignment.OneWayFallbackSites() != 0;
  ClosedPrefixEventAlternatives alternatives;
  if (reconsider_acknowledgments) {
    alternatives.unavailable_ids = assignment.Reservations();
    alternatives.restricted_ids = eligible_ids;
  }

  std::map<const ForStmt*, StmtPtr> children;
  RetainedRegionResourceContracts retained;
  RecurringAssignments recurrence_assignments;
  size_t child_sets = 0, child_waits = 0, child_barriers = 0, child_lanes = 0, child_suffix_visits = 0;
  const auto bindings =
      discovered.children.empty()
          ? std::optional<SyncRegionBindings>{}
          : std::optional<SyncRegionBindings>{std::in_place, function, target, parameters, blocks};
  std::unordered_set<const ForStmt*> reader_children;
  if (retained_readers) {
    for (const auto& transport : retained_readers->transports) {
      reader_children.insert(transport.loop.get());
    }
  }
  auto remaining_schedule = schedule_policy;
  PhysicalSyncRealization result;
  for (size_t ordinal = 0; ordinal < discovered.children.size(); ++ordinal) {
    const auto& child = discovered.children[ordinal];
    SyncExternalPolicy external_policy = SyncExternalPolicy::Geometry;
    bool check_gm_separation = false;
    if (child->HasAttr(kClosedSyncChildExternalPolicyAttr)) {
      const auto policy_attr = child->GetAttr<std::string>(kClosedSyncChildExternalPolicyAttr);
      if (policy_attr == "readonly_projection") {
        CHECK(HasReadonlyExternalSyncEffects(child, function->func_type_, target))
            << "Closed child readonly projection policy is no longer valid";
        external_policy = SyncExternalPolicy::ReadOnlyProjection;
      } else if (policy_attr == "geometry" || policy_attr == "geometry_may_alias") {
        (void)HasReadonlyExternalSyncEffects(child, function->func_type_, target);
        check_gm_separation = policy_attr == "geometry";
        external_policy = SyncExternalPolicy::Geometry;
      } else {
        CHECK(false) << "Unsupported closed child external policy: " << policy_attr;
      }
    } else {
      external_policy = HasReadonlyExternalSyncEffects(child, function->func_type_, target)
                            ? SyncExternalPolicy::ReadOnlyProjection
                            : SyncExternalPolicy::Geometry;
    }
    auto context = bindings->Bind(child, external_policy);
    if (check_gm_separation) {
      size_t tensors = 0;
      size_t isolated = 0;
      for (const auto& parameter : context.binding_owner->params_) {
        if (!As<TensorType>(parameter->GetType())) continue;
        ++tensors;
        const auto original = std::find(function->params_.begin(), function->params_.end(), parameter);
        if (gm && original != function->params_.end() &&
            gm->IsolatedFormals().count(original - function->params_.begin())) {
          ++isolated;
        }
      }
      // Older generated Geometry recipes did not distinguish conservative
      // imports from a declared disjoint ABI. Without present evidence there
      // is no way to recover their omitted cross-formal dependencies.
      CHECK(tensors < 2 || tensors == isolated)
          << "Closed child requires current caller-proved GM separation; rebuild the logical sync plan";
    }
    CheckLogicalSync(context.binding_owner);
    const bool is_subblock = child->HasAttr(kClosedSyncChildSubblockAttr);
    auto unmarked = std::make_shared<ForStmt>(*child);
    unmarked->attrs_.erase(std::remove_if(unmarked->attrs_.begin(), unmarked->attrs_.end(),
                                          [](const auto& attribute) {
                                            return attribute.first == kClosedSyncChildAttr ||
                                                   attribute.first == kClosedSyncChildExternalPolicyAttr ||
                                                   attribute.first == kClosedSyncChildFirstVisitAttr ||
                                                   attribute.first == kClosedSyncChildSubblockAttr;
                                          }),
                           unmarked->attrs_.end());
    if (reader_children.count(child.get())) {
      // This loop's final-visit capture is bound to the original payload
      // occurrence. The regular scheduler excludes attributed loops from
      // its cloning path, including identity schedules that rename the IV.
      unmarked->attrs_.emplace_back(kAttrAutosyncRetainedReaderExports, true);
    }
    class Replace : public SyncStatementMutator {
     public:
      Replace(ForStmtPtr before, ForStmtPtr after) : before_(std::move(before)), after_(std::move(after)) {}

     protected:
      StmtPtr VisitStmt_(const ForStmtPtr& loop) override {
        return loop == before_ ? after_ : SyncStatementMutator::VisitStmt_(loop);
      }

     private:
      ForStmtPtr before_, after_;
    } replace(child, unmarked);
    auto actual = MutableCopy(context.binding_owner);
    actual->body_ = replace.VisitStmt(context.binding_owner->body_);
    if (DecodeStagedSyncPlan(actual).analysis == StagedSyncAnalysis::RegionalSequence) {
      // The temporary owner holds only the retained compact child. The
      // composed policy certifies the parent protocol at its tail cuts.
      actual->attrs_.erase(std::remove_if(actual->attrs_.begin(), actual->attrs_.end(),
                                          [](const auto& attribute) {
                                            return attribute.first == kAttrAutosyncAnalysisPolicy ||
                                                   attribute.first == kAttrAutosyncRegionProviders;
                                          }),
                           actual->attrs_.end());
    }
    // Unified per-direction resource management: forward `eligible_ids` along
    // with per-direction parent reservations instead of a flat global subtraction.
    auto child_bounds = ProjectSyncParameterBounds(function, actual, parameters);
    child_bounds = ProjectEnclosingLoopBounds(context, bindings->Prover(), child, child_bounds);
    auto child_policy = remaining_schedule;
    child_policy.defer_payload_flag_folds = true;
    auto lowered = LowerLogicalSync(actual, target, eligible_ids, child_bounds, blocks, child_policy,
                                    external_policy, std::nullopt, assignment.Reservations(),
                                    /*dry_run_only=*/false, /*complete_invocation=*/false,
                                    /*retained_vector_child=*/function->func_type_ == FunctionType::AIV);
    const auto original_body = As<SeqStmts>(actual->body_);
    const auto lowered_body = As<SeqStmts>(lowered.function->body_);
    INTERNAL_CHECK(original_body && lowered_body) << "Internal error: child binding body is not a sequence";
    std::set<const Var*> descriptor_variables;
    for (const auto& statement : original_body->stmts_)
      if (const auto assignment_stmt = As<AssignStmt>(statement))
        descriptor_variables.insert(assignment_stmt->var_.get());
    std::vector<StmtPtr> recipe;
    for (const auto& statement : lowered_body->stmts_) {
      if (As<ReturnStmt>(statement)) continue;
      const auto assignment_stmt = As<AssignStmt>(statement);
      if (assignment_stmt && descriptor_variables.count(assignment_stmt->var_.get())) continue;
      if (is_subblock) {
        if (const auto lowered_loop = As<ForStmt>(statement);
            lowered_loop && lowered_loop->loop_var_ == child->loop_var_) {
          var_collectors::VarDefUseCollector uses;
          uses.VisitStmt(lowered_loop->body_->stmts_);
          INTERNAL_CHECK(!uses.var_uses.count(child->loop_var_.get()))
              << "Internal error: lowered sub-block window retains synthetic loop coordinate uses";
          INTERNAL_CHECK(lowered_loop->body_->yield_values_.empty())
              << "Internal error: sub-block unwrap encountered non-empty loop yield";
          const auto& inner = lowered_loop->body_->stmts_->stmts_;
          recipe.insert(recipe.end(), inner.begin(), inner.end());
          continue;
        }
      }
      recipe.push_back(statement);
    }
    const auto body = std::make_shared<SeqStmts>(std::move(recipe), child->span_);
    BindRetainedChildResources(child, context.binding_owner, body, lowered, target, retained,
                               discovered.loop_nested_children.count(child.get()) && !is_subblock);
    const auto& resources = retained.scopes.at(child.get());
    if (generated_sync_source && !resources.recurring_banks.empty()) {
      recurrence_assignments.emplace(child.get(), lowered.physical_cases.front().assignment);
    }
    if (reconsider_acknowledgments) {
      ExcludeRetainedBanks(resources, function, eligible_ids, alternatives.unavailable_ids);
    }
    result.retained_region_resources.push_back(resources);
    children.emplace(child.get(), body);
    child_sets += lowered.set_sites;
    child_waits += lowered.wait_sites;
    const auto region = "retained[" + std::to_string(ordinal) + "]:" + child->loop_var_->name_hint_ + "/";
    for (auto& plan : lowered.physical_cases) {
      child_barriers += plan.barrier_sites;
      child_lanes += plan.reserved_lanes;
      child_suffix_visits += plan.closed_prefix_suffix_visits;
      INTERNAL_CHECK(plan.schedule_payload_growth_debit <= remaining_schedule.max_extra_payload_sites &&
                     plan.schedule_control_growth_debit <= remaining_schedule.max_extra_control_nodes)
          << "Child synchronization schedule exceeds its inherited growth budget";
      remaining_schedule.max_extra_payload_sites -= plan.schedule_payload_growth_debit;
      remaining_schedule.max_extra_control_nodes -= plan.schedule_control_growth_debit;
      AppendChildScheduleReceipt(result, plan, region);
    }
  }

  if (!retained.scopes.empty()) {
    ChildEntryVerifier(discovered, retained).VisitFunction(function);
  }
  const bool reduce_handoffs =
      complete_invocation && !boundary && can_replay && !discovered.children.empty() &&
      DecodeStagedSyncPlan(function).analysis == StagedSyncAnalysis::ConservativePrefix;
  result.set_sites = assignment.OneWaySites() + assignment.OneWayFallbackSites() + child_sets;
  result.wait_sites = assignment.OneWaySites() + assignment.OneWayFallbackSites() + child_waits;
  result.barrier_sites = assignment.Barriers() + child_barriers;
  result.reserved_lanes = assignment.Roles() + child_lanes;
  result.closed_prefix_suffix_visits = assignment.SuffixVisits() + child_suffix_visits;
  result.schedule_payload_growth_debit =
      schedule_policy.max_extra_payload_sites - remaining_schedule.max_extra_payload_sites;
  result.schedule_control_growth_debit =
      schedule_policy.max_extra_control_nodes - remaining_schedule.max_extra_control_nodes;
  result.native_reserved_ids = assignment.NativeClaimed();
  if (!imported && !carried && !reader_placement && children.empty()) {
    auto selected = SelectClosedPrefixPlan(function, target, assignment, discovered, prover, eligible_ids,
                                           complete_invocation, reconsider_acknowledgments, result);
    return FinishClosedPrefixPlacement(function, selected, discovered, prover, eligible_ids, parameters,
                                       blocks, complete_invocation, false, frozen, std::move(result));
  }

  // Retained recipes and rotating streams still use their own qualified
  // cut/guard construction. Do not publish an incomplete parent overlay.
  Emit emit(assignment, function->func_type_, backend::RequireLocalSyncExecutionContract(target), children,
            reduce_handoffs ? &prover : nullptr, reconsider_acknowledgments);
  result.function = emit.Rewrite(function);
  if (carried) {
    auto selected = EmitClosedRotatingPrefixes(result.function, *carried);
    result.function = std::move(selected.function);
    result.set_sites += selected.sets;
    result.wait_sites += selected.waits;
    result.reserved_lanes += rotating_banks.lanes;
    result.allocation_attempts = std::move(rotating_banks.attempts);
  }
  const auto materialize_readers = [&] {
    result.function = MaterializeReaderSyncPlacement(result.function, *reader_placement, target, result);
    result.reserved_lanes += boundary_resources.reserved_lanes;
    auto& attempts = boundary_resources.allocation_attempts;
    result.allocation_attempts.insert(result.allocation_attempts.end(),
                                      std::make_move_iterator(attempts.begin()),
                                      std::make_move_iterator(attempts.end()));
  };
  if (retained_readers) {
    materialize_readers();
  }
  // The logical deliveries stay fixed while proving consuming reuse. Do
  // this before any physical rewrite can use an ACK to cover a payload.
  if (reconsider_acknowledgments && !emit.acknowledgments.empty()) {
    for (const auto& pair : discovered.one_way) {
      const auto set = emit.forward_commands.find(pair.record_cut.get());
      const auto wait = emit.forward_commands.find(pair.wait_cut.get());
      if (set != emit.forward_commands.end() && wait != emit.forward_commands.end()) {
        alternatives.forward_pairs.push_back({set->second, wait->second});
      }
    }
    const SyncControlRangeProver physical_prover(result.function, parameters, blocks);
    ReduceClosedPrefixAcks(result, target, emit.acknowledgments, physical_prover, alternatives, emit.handoffs,
                           emit.handoff_loops, &retained);
  }
  if (reduce_handoffs) {
    // The byte certificate uses the other generated logical services. Keep
    // them in the candidate rather than first reducing them with the old entry.
    const bool extended = generated_sync_source && gm && !retained_readers && !carried &&
                          remaining_schedule.boundary_motion &&
                          result.schedule_control_growth_debit < schedule_policy.max_extra_control_nodes &&
                          TryExtendAutoSyncRecurrence(
                              result, generated_sync_source, function, target, parameters, blocks, *gm,
                              emit.handoffs, retained, recurrence_assignments, extra_reservations,
                              schedule_policy.max_extra_control_nodes - result.schedule_control_growth_debit);
    if (!extended) {
      ReduceRegionalSyncHandoffs(result, target, emit.handoffs, emit.handoff_loops,
                                 remaining_schedule.max_extra_control_nodes, &retained);
    }
  }
  if (boundary) {
    materialize_readers();
    return result;
  }
  result.function = physical::ApplyDeferredPayloadFlagFolds(result.function, target, schedule_policy, result);
  return result;
}
}  // namespace

std::optional<SyncResourcePlan> PrepareRotatingResourcePlan(
    const FunctionPtr& owner, const std::string& target, const SyncParameterBounds& parameters,
    const std::optional<std::pair<int64_t, int64_t>>& blocks, const GmAliasPartition& gm,
    std::optional<int64_t> launch_count) {
  auto carried = ParseClosedRotatingPrefixes(owner);
  if (!carried) return std::nullopt;
  const SyncControlRangeProver prover(carried->stripped, parameters, blocks);
  Discover discovered(&prover);
  discovered.VisitFunction(carried->stripped);
  NativeOperations native(owner->func_type_, target, nullptr, &gm);
  native.VisitFunction(carried->stripped);
  try {
    auto plan = BindRotatingBanks(owner, native, discovered, *carried, target, std::nullopt, parameters,
                                  blocks, {}, &gm, true, nullptr, launch_count).plan;
    // Publishing a combined candidate commits the public staged API to the same
    // backedge and child-entry proof that the fused owner must pass.
    if (!discovered.children.empty()) {
      const auto bound = LowerLogicalSync(owner, target, std::nullopt, parameters, blocks,
                                          physical::LocalSyncSchedulePolicy(), SyncExternalPolicy::Geometry,
                                          launch_count, {}, false, true, false, &gm);
      plan.composed_commands = CollectSyncPlacedCommands(bound.function, target);
      CHECK(!plan.composed_commands.empty()) << "Missing combined rotating command placement";
    }
    return plan;
  } catch (const pypto::ValueError&) {
    if (discovered.children.empty()) throw;
    return std::nullopt;
  }
}

std::optional<PhysicalSyncRealization> TryLowerClosedPrefixSync(
    const FunctionPtr& function, const std::string& target,
    const std::optional<std::vector<int>>& eligible_ids, const SyncNativeReservations& extra_reservations,
    const SyncParameterBounds& parameters, const std::optional<std::pair<int64_t, int64_t>>& blocks,
    const ImportedLocalSync* imported, const SyncSchedulePolicy& policy, bool complete_invocation,
    const GmAliasPartition* gm, const FunctionPtr& generated_sync_source,
    const SyncResourcePlan* loaded_rotation, std::optional<int64_t> launch_count) {
  const auto lower = [&](const SyncSchedulePolicy& selected) {
    auto result = TryLowerClosedPrefixSyncImpl(function, target, eligible_ids, extra_reservations, parameters,
                                               blocks, imported, selected, complete_invocation, nullptr, gm,
                                               generated_sync_source, nullptr, loaded_rotation, launch_count);
    if (result) {
      result->function = FoldEquivalentSyncBranches(result->function, target, &*result);
    }
    return result;
  };
  auto trial = lower(policy);
  if (!trial || policy.mode != physical::kExperimentalLoopPhaseMode) {
    return trial;
  }
  const auto selected_phase = [](const SyncScheduleCandidateReceipt& choice) {
    return choice.selected && choice.mode == physical::kExperimentalLoopPhaseMode;
  };
  if (std::none_of(trial->schedule_choices.begin(), trial->schedule_choices.end(), selected_phase)) {
    return trial;
  }

  // A specialized child is verified before the parent assigns and joins
  // child transport and/or extends recurrence into a wider reuse scope.
  // Rebuild the same allocated rolled policy and check the finished owners:
  // cloned payload identities can make a later parent optimization decline
  // even when both child tapes were equal in isolation.
  auto rolled = policy;
  rolled.no_clone = true;
  auto incumbent = lower(rolled);
  if (!incumbent) {
    return std::nullopt;
  }
  if (physical::VerifyFixedScheduleEncoding(incumbent->function, trial->function, target, parameters, {},
                                            extra_reservations, blocks, /*allow_loop_phases=*/true)) {
    return trial;
  }
  // The rolled replay has its own no-clone refusals. Report the original
  // trial's actual budget decisions for those loops alongside the rollback.
  std::set<std::string> attempted;
  std::vector<SyncScheduleCandidateReceipt> rejected;
  for (auto& choice : trial->schedule_choices) {
    if (selected_phase(choice)) {
      choice.selected = false;
      choice.status = "equivalence_unproved";
      choice.reason = "finished retained owner did not prove the same allocated command tape";
      choice.leaf_after = choice.leaf_before;
    } else if (choice.mode != physical::kExperimentalLoopPhaseMode || choice.status != "over_budget") {
      continue;
    }
    attempted.insert(choice.loop);
    rejected.push_back(std::move(choice));
  }
  auto& choices = incumbent->schedule_choices;
  choices.erase(std::remove_if(choices.begin(), choices.end(), [&](const auto& choice) {
                  return choice.mode == physical::kExperimentalLoopPhaseMode && attempted.count(choice.loop);
                }),
                choices.end());
  choices.insert(choices.end(), std::make_move_iterator(rejected.begin()), std::make_move_iterator(rejected.end()));
  return incumbent;
}

std::vector<uint8_t> FreezeClosedPrefixSyncPlan(const FunctionPtr& original, const std::string& target,
                                                const std::optional<std::vector<int>>& eligible,
                                                const SyncParameterBounds& parameters,
                                                const std::optional<std::pair<int64_t, int64_t>>& blocks,
                                                bool complete_invocation) {
  CHECK(original && original->ir_stage_ == FunctionIRStage::Buffer)
      << "Closed-prefix plan requires an original Buffer owner";
  CheckLogicalSync(original);
  (void)QualifyLocalSyncInvocation(original, target);
  std::vector<uint8_t> data;
  const auto plan = TryLowerClosedPrefixSyncImpl(original, target, eligible, {}, parameters, blocks, nullptr,
                                                 {}, complete_invocation, &data, nullptr, nullptr);
  CHECK(plan && !data.empty()) << "Closed-prefix plan is unavailable for this original owner";
  return data;
}

PhysicalSyncRealization RebindClosedPrefixSyncPlan(const FunctionPtr& original, const std::string& target,
                                                   const std::optional<std::vector<int>>& eligible,
                                                   const SyncParameterBounds& parameters,
                                                   const std::optional<std::pair<int64_t, int64_t>>& blocks,
                                                   bool complete_invocation,
                                                   const std::vector<uint8_t>& bytes) {
  CHECK(original && original->ir_stage_ == FunctionIRStage::Buffer)
      << "Closed-prefix plan requires an original Buffer owner";
  CheckLogicalSync(original);
  (void)QualifyLocalSyncInvocation(original, target);
  CHECK(!bytes.empty() && bytes.size() <= kClosedPlanBytes) << "Invalid closed-prefix plan size";
  const auto envelope = As<Function>(serialization::Deserialize(bytes));
  const auto tag = envelope ? envelope->GetAttr<int>(kClosedPlanTag, 0) : 0;
  CHECK((tag == 1 && envelope->HasAttr(kClosedPlanCommands) && envelope->HasAttr(kClosedPlanArms)) ||
        (tag == 2 && envelope->HasAttr(kReaderPlanCuts) && envelope->HasAttr(kReaderPlanIds)))
      << "Invalid closed-prefix plan envelope";
  CHECK(envelope->GetAttr<std::string>(kClosedPlanTarget) == target)
      << "Closed-prefix plan target or invocation evidence differs";
  auto decoded_owner = MutableCopy(envelope);
  decoded_owner->attrs_.erase(
      std::remove_if(decoded_owner->attrs_.begin(), decoded_owner->attrs_.end(),
                     [](const auto& attr) { return IsClosedPlanAttribute(attr.first); }),
      decoded_owner->attrs_.end());
  CHECK(serialization::Serialize(decoded_owner) == serialization::Serialize(original))
      << "Closed-prefix plan belongs to a different original owner";

  if (tag == 2) {
    const auto wire = ReadReaderPlan(envelope);
    auto result = TryLowerClosedPrefixSyncImpl(original, target, eligible, {}, parameters, blocks, nullptr, {},
                                               complete_invocation, nullptr, nullptr, nullptr, &wire);
    CHECK(result) << "Closed-prefix reader placement is unavailable for this original owner";
    result->function = FoldEquivalentSyncBranches(result->function, target, &*result);
    result->function = FoldVerifiedSyncBranches(result->function, target, &*result, parameters, blocks);
    CheckPhysicalSyncResult(result->function);
    FinishSyncScheduleReceipt(result->function, *result, {});
    return std::move(*result);
  }

  SyncControlRangeProver prover(original, parameters, blocks);
  Discover discovered(&prover);
  discovered.VisitFunction(original);
  CHECK(HasMatchingClosedPrefixUses(original, discovered) && discovered.children.empty() &&
        !ParseClosedRotatingPrefixes(original) && !original->requires_runtime_binding_ &&
        !original->HasAttr(kAttrExternalSource) && !original->HasAttr(kAttrBuiltinTemplateDir))
      << "Closed-prefix plan serialization requires a complete childless, nonrotating owner";
  NativeOperations native(original->func_type_, target);
  native.VisitFunction(original);
  const auto& contract = backend::RequireLocalSyncExecutionContract(target);
  ClosedPrefixPlan plan{
      {target, original->func_type_, SyncNativeClaims(original, native.all_native_payloads, target)},
      {},
      {},
      complete_invocation ? contract.terminal_completion_op : ""};
  CHECK(envelope->GetAttr<std::string>(kClosedPlanEvidence) ==
        ClosedPlanEvidence(plan, eligible, parameters, blocks))
      << "Closed-prefix plan target or invocation evidence differs";
  OriginalSyncCutInventory cuts;
  cuts.VisitStmt(original->body_);
  const ClosedPrefixWire wire{envelope->GetAttr<std::vector<int32_t>>(kClosedPlanCommands),
                              envelope->GetAttr<std::vector<int32_t>>(kClosedPlanArms)};
  DecodeClosedPrefix(plan, wire, cuts);
  PhysicalSyncRealization result;
  VerifyClosedPrefixPlan(original, plan, discovered, prover, eligible, complete_invocation, result);
  result.terminal_completion_op = plan.terminal_completion;
  for (const auto& [direction, ids] : plan.resources.reservations) {
    for (const auto id : ids) {
      result.native_reserved_ids.emplace_back(direction.first, direction.second, id);
    }
  }
  result.region_resources = SummarizeClosedPrefixResources(plan, result);
  auto physical = MutableCopy(original);
  physical->body_ = EmitClosedPrefixPlan(plan).VisitStmt(original->body_);
  result.function = FoldVerifiedSyncBranches(physical, target, &result, parameters, blocks);
  CheckPhysicalSyncResult(result.function);
  FinishSyncScheduleReceipt(result.function, result, {});
  return result;
}
}  // namespace pypto::ir::sync
