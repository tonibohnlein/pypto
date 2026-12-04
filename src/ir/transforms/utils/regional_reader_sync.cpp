/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#include "src/ir/transforms/utils/regional_reader_sync.h"

#include <algorithm>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/core/logging.h"
#include "pypto/ir/arith/analyzer.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/verifier/sync.h"
#include "src/ir/transforms/utils/conservative_sync_dataflow.h"
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"
#include "src/ir/transforms/utils/sync_region_boundary.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"
#include "src/ir/transforms/utils/sync_token_names.h"
#include "src/ir/transforms/utils/sync_transform_common.h"

namespace pypto::ir::sync {
namespace {

constexpr const char* kRegionalReader = "autosync_regional_reader_boundary";

std::vector<StmtPtr> Statements(const StmtPtr& stmt) {
  if (auto seq = As<SeqStmts>(stmt)) {
    return seq->stmts_;
  }
  return {stmt};
}

std::vector<StmtPtr> PayloadBlock(const StmtPtr& stmt) {
  auto items = Statements(stmt);
  if (!items.empty() && As<YieldStmt>(items.back())) {
    items.pop_back();
  }
  return items;
}

bool IsInt(const ExprPtr& expr, int64_t value) {
  const auto constant = As<ConstInt>(expr);
  return constant && constant->value_ == value;
}

bool IsFormal(const FunctionPtr& owner, const ExprPtr& expression) {
  return std::find(owner->params_.begin(), owner->params_.end(), expression) != owner->params_.end();
}

bool IsReadyBoolean(const FunctionPtr& owner, const ExprPtr& expr) {
  return As<ConstBool>(expr) || IsFormal(owner, expr);
}

struct PeriodicReader {
  // The child evaluates the guard only on nonnegative inner loop visits.
  ExprPtr last_visit;
  ExprPtr present;
};

std::optional<PeriodicReader> ReaderActivation(const FunctionPtr& owner, const ForStmtPtr& outer,
                                               const ForStmtPtr& inner, const ExprPtr& condition) {
  if (!IsInt(inner->start_, 0) || !IsInt(inner->step_, 1) || inner->kind_ != ForKind::Sequential ||
      (!As<ConstInt>(inner->stop_) && inner->stop_ != outer->loop_var_ && !IsFormal(owner, inner->stop_))) {
    return std::nullopt;
  }
  ExprPtr gate, recurrence = condition;
  if (const auto and_expr = As<And>(condition)) {
    if (IsReadyBoolean(owner, and_expr->left_)) {
      gate = and_expr->left_;
      recurrence = and_expr->right_;
    } else if (IsReadyBoolean(owner, and_expr->right_)) {
      gate = and_expr->right_;
      recurrence = and_expr->left_;
    } else {
      return std::nullopt;
    }
  }
  const auto equality = As<Eq>(recurrence);
  const auto remainder = equality ? As<FloorMod>(equality->left_) : nullptr;
  const auto residue = equality ? As<ConstInt>(equality->right_) : nullptr;
  const auto period = remainder ? As<ConstInt>(remainder->right_) : nullptr;
  if (!remainder || remainder->left_ != inner->loop_var_ || !period || !residue || period->value_ <= 0 ||
      residue->value_ < 0 || residue->value_ >= period->value_ ||
      !As<ScalarType>(inner->loop_var_->GetType()) ||
      As<ScalarType>(inner->loop_var_->GetType())->dtype_ != DataType::INDEX ||
      !As<ScalarType>(inner->stop_->GetType()) ||
      As<ScalarType>(inner->stop_->GetType())->dtype_ != DataType::INDEX ||
      period->dtype() != DataType::INDEX || residue->dtype() != DataType::INDEX) {
    return std::nullopt;
  }
  const auto& span = inner->span_;
  auto present = MakeLt(residue, inner->stop_, span);
  if (gate) {
    present = MakeAnd(gate, present, span);
  }
  // At a taken read, stop is positive. Subtraction by one positive signed
  // period is defined even when stop is the maximum index. No future guard
  // evaluation or speculative payload is needed.
  return PeriodicReader{MakeGe(inner->loop_var_, MakeSub(inner->stop_, period, span), span), present};
}

const ImportedLocalCut* OriginalImportedCut(const ConservativeSyncSite& site,
                                               const ImportedLocalSync* imported) {
  if (!imported) return nullptr;
  const auto found = imported->calls.find(site.operation.get());
  return found != imported->calls.end() && found->second.statement == site.cut.get()
             ? &found->second
             : nullptr;
}

bool HasPrimitiveEffects(const ConservativeSyncSite& site, const ImportedLocalSync* imported) {
  if (imported) {
    const auto* native = OriginalImportedCut(site, imported);
    if (!native || native->pipe != site.pipe || native->HasOpaqueProtocol() || native->has_implicit_effects ||
        native->authored_prefix_delivery || !native->last_borrow_readers.empty() ||
        native->local_completion != ImportedLocalCut::LocalCompletion::Opaque) return false;
  }
  if (!site.buffer_operation) return imported != nullptr;
  const auto& implementation = site.buffer_operation->Implementation();
  return implementation.Claims().empty() && implementation.ImplicitEffects().empty();
}

using Status = RegionalReaderBoundary::Status;
using SiteIndex = std::unordered_map<const Stmt*, const ConservativeSyncSite*>;

struct RequestedSlot {
  size_t domain;
  RegionByteAccess access;
};

std::optional<RequestedSlot> OverwriteSlot(const Function* owner, const ConservativeSyncSite& site,
                                           const RegionStorageDomains& domains,
                                           const ImportedLocalSync* imported) {
  std::optional<RequestedSlot> slot;
  for (const auto& [space, pipe, write, domain] : site.effects) {
    if (pipe != site.pipe) return std::nullopt;
    if (space == MemorySpace::DDR && !write) continue;
    const auto found = domains.find({space, domain});
    if (slot || !write || found == domains.end() || !found->second->enclosure) return std::nullopt;
    const auto& bytes = found->second->enclosure;
    bool covers = std::find(site.refreshed_domains.begin(), site.refreshed_domains.end(),
                            std::pair{space, domain}) != site.refreshed_domains.end();
    if (const auto* native = OriginalImportedCut(site, imported)) {
      covers = std::any_of(native->effects.begin(), native->effects.end(), [&](const auto& effect) {
        const auto& footprint = effect.footprint;
        return footprint.space == space && footprint.DefinitelyOverwritesWindow(bytes) &&
               footprint.HistoryFiber().kind == IterationFiber::Kind::Wildcard;
      });
    }
    if (!covers) return std::nullopt;
    slot = RequestedSlot{domain, {owner, space, bytes, true, RegionBoundaryQuality::Exact}};
  }
  return slot;
}

Status ReaderForSlot(const ConservativeSyncSite& site, const RequestedSlot& slot,
                     const RegionStorageDomains& domains) {
  const auto boundary = QueryConservativeSiteBytes(site, domains, slot.access);
  if (boundary.quality == RegionBoundaryQuality::Unknown) return Status::Unknown;
  for (const auto& port : boundary.outstanding) {
    if (port.overlap == RegionOverlap::Unknown || port.pipe != site.pipe || port.access.write) {
      return Status::Unknown;
    }
  }
  return boundary.outstanding.empty() ? Status::Identity : Status::LastReader;
}

const ConservativeSyncSite* FindSite(const SiteIndex& sites, const StmtPtr& cut) {
  const auto found = sites.find(cut.get());
  return found == sites.end() ? nullptr : found->second;
}

struct ReaderArm {
  std::vector<StmtPtr> reads;
  StmtPtr capture;
  bool guaranteed = false;

  void Append(ReaderArm other) {
    reads.insert(reads.end(), other.reads.begin(), other.reads.end());
    if (other.capture) capture = std::move(other.capture);
    guaranteed |= other.guaranteed;
  }
};

struct GuardedReaderArms {
  ReaderArm taken, bypass;
};

struct ReaderByteQuery {
  const FunctionPtr& owner;
  PipeType source;
  const RequestedSlot& slot;
  const SiteIndex& sites;
  const RegionStorageDomains& domains;
  const ImportedLocalSync* imported;

  std::optional<ReaderArm> Sequence(const std::vector<StmtPtr>& statements, unsigned depth) const {
    ReaderArm result;
    for (const auto& statement : statements) {
      auto next = At(statement, depth);
      if (!next) return std::nullopt;
      result.Append(std::move(*next));
    }
    return result;
  }

  std::optional<GuardedReaderArms> Arms(const IfStmtPtr& branch, unsigned depth = 0) const {
    if (!branch || !branch->return_vars_.empty() || depth == 16) return std::nullopt;
    auto taken = Sequence(PayloadBlock(branch->then_body_), depth + 1);
    auto bypass = branch->else_body_ ? Sequence(PayloadBlock(*branch->else_body_), depth + 1)
                                     : std::make_optional(ReaderArm{});
    if (!taken || !bypass) return std::nullopt;
    return GuardedReaderArms{std::move(*taken), std::move(*bypass)};
  }

  std::optional<ReaderArm> At(const StmtPtr& statement, unsigned depth = 0) const {
    if (const auto* site = FindSite(sites, statement)) {
      if (!HasPrimitiveEffects(*site, imported)) return std::nullopt;
      const auto selected = ReaderForSlot(*site, slot, domains);
      if (selected == Status::Identity) return ReaderArm{};
      if (selected == Status::LastReader && site->pipe == source) {
        return ReaderArm{{statement}, statement, true};
      }
      return std::nullopt;
    }
    if (const auto branch = As<IfStmt>(statement); branch && IsReadyBoolean(owner, branch->condition_)) {
      auto arms = Arms(branch, depth);
      if (!arms) return std::nullopt;
      const bool guaranteed = arms->taken.guaranteed && arms->bypass.guaranteed;
      arms->taken.Append(std::move(arms->bypass));
      if (arms->taken.capture) arms->taken.capture = statement;
      arms->taken.guaranteed = guaranteed;
      return std::move(arms->taken);
    }
    return std::nullopt;
  }

  bool CoversOtherReads(const ReaderArm& child, const ReaderArm& incoming) const {
    // Delivery clears debt only for this slot on the source pipe. Parent
    // replay still checks every other outstanding debt and relay path.
    std::unordered_set<const Stmt*> readers;
    for (const auto& read : child.reads) readers.insert(read.get());
    for (const auto& read : incoming.reads) readers.insert(read.get());
    for (const auto& [cut, site] : sites) {
      if (site->pipe == source && !readers.count(cut) &&
          ReaderForSlot(*site, slot, domains) != Status::Identity)
        return false;
    }
    return true;
  }
};

RegionalReaderBoundary FindReaderBoundary(const ForStmtPtr& outer, size_t overwrite_at,
                                          const std::vector<StmtPtr>& body,
                                          const ConservativeSyncSite& writer, const ReaderByteQuery& query) {
  ForStmtPtr inner;
  IfStmtPtr periodic, incoming;
  ReaderArm child, prior;
  for (size_t i = 0; i < overwrite_at; ++i) {
    const auto& statement = body[i];
    if (const auto loop = As<ForStmt>(statement)) {
      if (inner || !loop->iter_args_.empty() || !loop->return_vars_.empty()) return {};
      inner = loop;
      for (const auto& item : PayloadBlock(inner->body_)) {
        const auto branch = As<IfStmt>(item);
        if (branch && ReaderActivation(query.owner, outer, inner, branch->condition_)) {
          if (periodic) return {};
          auto arm = query.Arms(branch);
          if (!arm || arm->bypass.capture || (arm->taken.capture && !arm->taken.guaranteed)) return {};
          periodic = branch;
          child = std::move(arm->taken);
        } else {
          auto effect = query.At(item);
          if (!effect || effect->capture) return {};
        }
      }
    } else {
      auto effect = query.At(statement);
      if (!effect) return {};
      if (!effect->capture) continue;
      if (inner || incoming) return {};
      auto branch = As<IfStmt>(statement);
      auto arm = query.Arms(branch);
      if (!arm || !arm->taken.guaranteed || arm->bypass.capture) return {};
      incoming = std::move(branch);
      prior = std::move(arm->taken);
    }
  }
  if (!periodic || !query.CoversOtherReads(child, prior)) return {};
  const auto count = As<ConstInt>(inner->stop_);
  if (!child.capture || (count && count->value_ <= 0)) {
    RegionalReaderBoundary result;
    result.status = prior.capture ? Status::Identity : Status::Absent;
    return result;
  }
  return {Status::LastReader, outer,         inner,
          periodic,           incoming,      writer.cut,
          child.capture,      prior.capture, query.slot.access.space,
          query.slot.domain,  query.source,  writer.pipe};
}

RegionalReaderBoundary ComposeReaderBoundary(const FunctionPtr& owner, const ForStmtPtr& outer,
                                             const SiteIndex& sites, const RegionStorageDomains& domains,
                                             const ImportedLocalSync* imported, size_t& requests_remaining) {
  if (outer->kind_ != ForKind::Sequential) return {};
  const auto body = PayloadBlock(outer->body_);
  RegionalReaderBoundary fallback;
  bool has_inner = false;
  for (size_t i = 0; i < body.size(); ++i) {
    if (As<ForStmt>(body[i])) {
      has_inner = true;
      continue;
    }
    const auto* writer = has_inner ? FindSite(sites, body[i]) : nullptr;
    if (!writer || writer->pipe == PipeType::S || !HasPrimitiveEffects(*writer, imported)) continue;
    const auto slot = OverwriteSlot(owner.get(), *writer, domains, imported);
    if (!slot || slot->access.space == MemorySpace::DDR) continue;
    for (const auto source : writer->source_pipes) {
      if (source == writer->pipe || source == PipeType::S) continue;
      if (!requests_remaining) return fallback;
      --requests_remaining;
      auto result =
          FindReaderBoundary(outer, i, body, *writer, {owner, source, *slot, sites, domains, imported});
      if (result.status == Status::LastReader) return result;
      if (result.status != Status::Unknown) fallback = std::move(result);
    }
  }
  return fallback;
}

VarPtr MakeToken(SyncTokenNames& names, const TypePtr& type, const Span& span) {
  return std::make_shared<Var>(names.Next("sync_regional_reader_"), type, span);
}

StmtPtr CreateYield(const ExprPtr& value, const Span& span) {
  return std::make_shared<YieldStmt>(std::vector<ExprPtr>{value}, span);
}

// Sync insertion can rebuild a join while preserving its guard and every
// original payload. An original payload identifies which occurrence joined.
class ReaderCutPayload : public IRVisitor {
 public:
  void VisitExpr(const ExprPtr&) override {}
  StmtPtr first;
  const Stmt* sought = nullptr;
  bool found = false;

 protected:
  void VisitStmt_(const EvalStmtPtr& statement) override {
    const auto call = As<Call>(statement->expr_);
    if (!call || IsOp(call, "sync.wait") || IsOp(call, "system.set_flag") || IsOp(call, "system.wait_flag") ||
        core_affinity::IsPipeBarrier(call))
      return;
    if (!first) first = statement;
    found |= statement.get() == sought;
  }
};

struct ReaderCut {
  explicit ReaderCut(StmtPtr anchor) : original(std::move(anchor)), branch(As<IfStmt>(original)) {
    if (branch) {
      ReaderCutPayload scan;
      scan.VisitStmt(branch);
      payload = std::move(scan.first);
    }
  }

  bool Matches(const StmtPtr& candidate) const {
    if (candidate == original) return true;
    const auto join = branch ? As<IfStmt>(candidate) : nullptr;
    if (!join || join->condition_ != branch->condition_ || !payload) return false;
    ReaderCutPayload scan;
    scan.sought = payload.get();
    scan.VisitStmt(join);
    return scan.found;
  }

  StmtPtr original;
  IfStmtPtr branch;
  StmtPtr payload;
};

IfStmtPtr AppendReaderToken(const IfStmtPtr& branch, const StmtPtr& reader, const VarPtr& prior,
                            PipeType source, SyncTokenNames& names) {
  const auto& span = branch->span_;
  auto then_body = PayloadBlock(branch->then_body_);
  const ReaderCut anchor(reader);
  const auto cut = std::find_if(then_body.begin(), then_body.end(),
                                [&](const auto& item) { return anchor.Matches(item); });
  if (cut == then_body.end()) return nullptr;
  const auto record =
      OpRegistry::GetInstance().Create("sync.record", {}, {{"pipe", static_cast<int>(source)}}, span);
  const auto value = MakeToken(names, prior->GetType(), span);
  then_body.insert(std::next(cut), std::make_shared<AssignStmt>(value, record, span));
  then_body.push_back(CreateYield(value, span));
  auto replacement = MutableCopy(branch);
  replacement->then_body_ = std::make_shared<SeqStmts>(std::move(then_body), span);
  if (branch->else_body_) {
    auto bypass = PayloadBlock(*branch->else_body_);
    bypass.push_back(CreateYield(prior, span));
    replacement->else_body_ = std::make_shared<SeqStmts>(std::move(bypass), span);
  } else {
    replacement->else_body_ = CreateYield(prior, span);
  }
  replacement->return_vars_ = {MakeToken(names, prior->GetType(), span)};
  return replacement;
}

template <typename Replace>
FunctionPtr RewriteOuter(const FunctionPtr& function, Replace replace) {
  const auto root = As<SeqStmts>(function->body_);
  if (!root) {
    return nullptr;
  }
  auto top = root->stmts_;
  bool replaced = false;
  for (auto& statement : top) {
    const auto outer = As<ForStmt>(statement);
    if (!outer) {
      continue;
    }
    const auto body = As<SeqStmts>(outer->body_);
    if (!body || outer->kind_ != ForKind::Sequential) {
      continue;
    }
    auto updated = replace(outer, body->stmts_);
    if (updated) {
      CHECK(!replaced) << "Regional reader protocol requires one outer invocation";
      auto copy = MutableCopy(outer);
      copy->body_ = std::make_shared<SeqStmts>(std::move(*updated), body->span_);
      statement = std::move(copy);
      replaced = true;
    }
  }
  if (!replaced) {
    return nullptr;
  }
  auto result = MutableCopy(function);
  result->body_ = std::make_shared<SeqStmts>(std::move(top), root->span_);
  return result;
}

CallPtr AssignedCall(const StmtPtr& stmt, const char* name, const VarPtr& result = nullptr) {
  const auto assign = As<AssignStmt>(stmt);
  if (!assign || (result && assign->var_ != result)) {
    return nullptr;
  }
  const auto op = As<Call>(assign->value_);
  return op && IsOp(op, name) ? op : nullptr;
}

CallPtr WaitCall(const StmtPtr& stmt, const VarPtr& token) {
  const auto eval = As<EvalStmt>(stmt);
  const auto call = eval ? As<Call>(eval->expr_) : nullptr;
  return call && IsOp(call, "sync.wait") && call->args_.size() == 1 && call->args_[0] == token ? call
                                                                                               : nullptr;
}

bool HasReadinessPair(const std::vector<StmtPtr>& body, size_t reader, PipeType source,
                      PipeType destination) {
  // A direct p->q acquire before each possible selected q read places its
  // SET(p,q) after the previous p overwrite and forward WAIT in the p FIFO.
  // The selected q SET follows that acquire, even across skipped visits.
  for (size_t i = 1; i < reader; ++i) {
    const auto record = AssignedCall(body[i - 1], "sync.record");
    if (!record || RequireSyncPipeKwarg(record, "pipe") != destination) {
      continue;
    }
    const auto wait = WaitCall(body[i], As<AssignStmt>(body[i - 1])->var_);
    if (wait && RequireSyncPipeKwarg(wait, "dst_pipe") == source) {
      return true;
    }
  }
  return false;
}

struct ParsedArm {
  IfStmtPtr stripped;
  StmtPtr reader;
  bool reuse = false;
};

std::optional<ParsedArm> StripReaderArm(const IfStmtPtr& branch, const VarPtr& prior, PipeType source,
                                        PipeType destination) {
  if (!branch || !branch->else_body_ || branch->return_vars_.size() != 1) {
    return std::nullopt;
  }
  auto bypass_body = Statements(*branch->else_body_);
  const auto bypass = bypass_body.empty() ? nullptr : As<YieldStmt>(bypass_body.back());
  auto body = Statements(branch->then_body_);
  const auto yield = body.empty() ? nullptr : As<YieldStmt>(body.back());
  const auto value = yield && yield->value_.size() == 1 ? As<Var>(yield->value_.front()) : nullptr;
  if (!bypass || bypass->value_.size() != 1 || bypass->value_.front() != prior || !value || body.size() < 3) {
    return std::nullopt;
  }
  body.pop_back();
  bypass_body.pop_back();
  const auto plain = [](const auto& item) {
    return As<EvalStmt>(item) || As<AssignStmt>(item) || As<IfStmt>(item);
  };
  if (!std::all_of(body.begin(), body.end(), plain) ||
      !std::all_of(bypass_body.begin(), bypass_body.end(), plain)) {
    return std::nullopt;
  }
  const auto capture = std::find_if(body.begin(), body.end(),
                                    [&](const auto& item) { return AssignedCall(item, "sync.record", value); });
  if (capture == body.begin() || capture == body.end() ||
      RequireSyncPipeKwarg(AssignedCall(*capture, "sync.record", value), "pipe") != source) {
    return std::nullopt;
  }
  const auto reader = *std::prev(capture);
  if (!As<EvalStmt>(reader) && !As<IfStmt>(reader)) return std::nullopt;
  const bool reuse = HasReadinessPair(body, (capture - body.begin()) - 1, source, destination);
  body.erase(capture);
  auto stripped = MutableCopy(branch);
  stripped->then_body_ = std::make_shared<SeqStmts>(std::move(body), branch->then_body_->span_);
  if (bypass_body.empty()) {
    stripped->else_body_.reset();
  } else {
    stripped->else_body_ = std::make_shared<SeqStmts>(std::move(bypass_body), (*branch->else_body_)->span_);
  }
  stripped->return_vars_.clear();
  return ParsedArm{stripped, reader, reuse};
}
// Ordinary assignment must emit the reverse acquire at each original
// selected reader. Recheck the actual adjacent command pair in that lexical
// sequence before relying on it in place of an allocated acknowledgment.
void CheckEmittedReaderAcquires(const FunctionPtr& physical, const RegionalReaderProtocol& protocol) {
  class Verify : public IRVisitor {
   public:
    explicit Verify(const RegionalReaderProtocol& protocol)
        : protocol_(protocol), child_(protocol.last_reader_cut), incoming_(protocol.incoming_reader_cut) {}
    void VisitExpr(const ExprPtr&) override {}

   protected:
    void VisitStmt_(const SeqStmtsPtr& sequence) override {
      bool acquired = false;
      CallPtr previous;
      for (const auto& stmt : sequence->stmts_) {
        if (child_.Matches(stmt) || incoming_.Matches(stmt)) {
          CHECK(acquired) << "Regional reader lost its original reverse acquire during emission";
          proved.insert(stmt.get());
        }
        const auto eval = As<EvalStmt>(stmt);
        const auto current = eval ? As<Call>(eval->expr_) : nullptr;
        if (IsFlag(previous, "system.set_flag") && IsFlag(current, "system.wait_flag") &&
            previous->GetKwarg<int>("event_id", -1) == current->GetKwarg<int>("event_id", -2)) {
          acquired = true;
        }
        previous = current;
        VisitStmt(stmt);
      }
    }

   private:
    bool IsFlag(const CallPtr& call, const char* name) const {
      return call && IsOp(call, name) && TryGetSyncPipeKwarg(call, "src_pipe") == protocol_.destination &&
             TryGetSyncPipeKwarg(call, "dst_pipe") == protocol_.source;
    }

    const RegionalReaderProtocol& protocol_;
    ReaderCut child_, incoming_;

   public:
    std::set<const Stmt*> proved;
  } verify(protocol);
  verify.VisitFunction(physical);
  CHECK(verify.proved.size() == (protocol.incoming_reader_cut ? 2 : 1))
      << "Regional reader cannot rebind its original reverse acquires";
}
}  // namespace

RegionalReaderBoundary QueryRegionalReaderBoundary(const FunctionPtr& owner,
                                                   const std::vector<ConservativeSyncSite>& all,
                                                   const std::vector<ConservativeStorageDomain>& catalog,
                                                   const ImportedLocalSync* imported) {
  if ((owner->func_type_ != FunctionType::AIV && owner->func_type_ != FunctionType::AIC) ||
      (imported && (imported->owner != owner || imported->terminal_branch))) return {};
  const auto root = As<SeqStmts>(owner->body_);
  if (!root) {
    return {};
  }
  SiteIndex sites;
  for (const auto& site : all) {
    if (!sites.emplace(site.cut.get(), &site).second) {
      return {};
    }
  }
  const auto domains = IndexRegionStorageDomains(catalog);
  // Each complete crossing replays the owner inventory. Bound the total
  // full replays while scanning for qualifying writers in any outer loop.
  constexpr size_t kMaximumReaderCrossingReplays = 4;
  size_t requests_remaining = kMaximumReaderCrossingReplays;
  RegionalReaderBoundary fallback;
  for (const auto& statement : root->stmts_) {
    const auto outer = As<ForStmt>(statement);
    if (!outer) continue;
    auto result = ComposeReaderBoundary(owner, outer, sites, domains, imported, requests_remaining);
    if (result.status == Status::LastReader) return result;
    if (result.status != Status::Unknown) fallback = std::move(result);
  }
  return fallback;
}

FunctionPtr ExportRegionalReaderBoundary(const FunctionPtr& logical, const RegionalReaderBoundary& boundary) {
  if (boundary.status != RegionalReaderBoundary::Status::LastReader) {
    return nullptr;
  }
  SyncTokenNames names(logical);
  const ReaderCut incoming_cut(boundary.incoming);
  auto result = RewriteOuter(
      logical,
      [&](const ForStmtPtr& outer, const std::vector<StmtPtr>& body) -> std::optional<std::vector<StmtPtr>> {
        if (outer->loop_var_ != boundary.parent->loop_var_) {
          return std::nullopt;
        }
        std::vector<StmtPtr> output;
        bool reached_overwrite = false;
        const auto& span = boundary.loop->span_;
        const auto completed = OpRegistry::GetInstance().Create(
            "sync.completed", {}, {{"pipe", static_cast<int>(boundary.source)}}, span);
        const auto empty = MakeToken(names, completed->GetType(), span);
        VarPtr before = empty, result_token;
        for (const auto& statement : body) {
          if (const auto branch = As<IfStmt>(statement); branch && incoming_cut.Matches(statement)) {
            output.push_back(std::make_shared<AssignStmt>(empty, completed, span));
            const auto incoming = AppendReaderToken(branch, boundary.incoming_read, empty, boundary.source, names);
            if (!incoming) return std::nullopt;
            before = incoming->return_vars_.front();
            output.push_back(incoming);
          } else if (const auto inner = As<ForStmt>(statement);
                     inner && inner->loop_var_ == boundary.loop->loop_var_) {
            if (!boundary.incoming) {
              output.push_back(std::make_shared<AssignStmt>(empty, completed, span));
            }
            const auto arg = std::make_shared<IterArg>(names.Next("sync_regional_reader_"), before->GetType(),
                                                       before, span);
            auto inner_body = PayloadBlock(inner->body_);
            const ReaderCut anchor(boundary.child);
            const auto selected = std::find_if(inner_body.begin(), inner_body.end(),
                                               [&](const auto& item) { return anchor.Matches(item); });
            if (selected == inner_body.end() || !inner->iter_args_.empty()) return std::nullopt;
            const auto updated =
                AppendReaderToken(As<IfStmt>(*selected), boundary.last_read, arg, boundary.source, names);
            if (!updated) return std::nullopt;
            *selected = updated;
            inner_body.push_back(CreateYield(updated->return_vars_.front(), span));
            auto carried = MutableCopy(inner);
            carried->body_ = std::make_shared<SeqStmts>(std::move(inner_body), span);
            carried->iter_args_ = {arg};
            result_token = MakeToken(names, before->GetType(), span);
            carried->return_vars_ = {result_token};
            carried->attrs_.emplace_back(kRegionalReader, true);
            output.push_back(std::move(carried));
          } else if (statement == boundary.overwrite && result_token) {
            reached_overwrite = true;
            const auto wait = OpRegistry::GetInstance().Create(
                "sync.wait", {result_token}, {{"dst_pipe", static_cast<int>(boundary.destination)}}, span);
            output.push_back(std::make_shared<EvalStmt>(wait, span));
            output.push_back(statement);
          } else {
            output.push_back(statement);
          }
        }
        return reached_overwrite ? std::optional(std::move(output)) : std::nullopt;
      });
  if (!result) {
    return nullptr;
  }
  auto marked = MutableCopy(result);
  marked->attrs_.emplace_back(kRegionalReader, true);
  CheckLogicalSync(marked);
  return marked;
}

bool HasRegionalReaderProtocol(const FunctionPtr& function) {
  return function->GetAttr<bool>(kRegionalReader);
}

std::optional<RegionalReaderProtocol> ParseRegionalReaderProtocol(const FunctionPtr& function) {
  if (!HasRegionalReaderProtocol(function)) {
    return std::nullopt;
  }
  RegionalReaderProtocol protocol{};
  auto stripped = RewriteOuter(
      function,
      [&](const ForStmtPtr& outer, std::vector<StmtPtr> body) -> std::optional<std::vector<StmtPtr>> {
        const auto marked = std::find_if(body.begin(), body.end(), [](const StmtPtr& statement) {
          const auto loop = As<ForStmt>(statement);
          return loop && loop->GetAttr<bool>(kRegionalReader);
        });
        if (marked == body.end()) return std::nullopt;
        const auto inner = As<ForStmt>(*marked);
        if (inner->iter_args_.size() != 1 || inner->return_vars_.size() != 1) return std::nullopt;

        const auto consumer = std::find_if(std::next(marked), body.end(), [&](const auto& item) {
          return WaitCall(item, inner->return_vars_.front()) != nullptr;
        });
        if (consumer == body.end() || std::next(consumer) == body.end() ||
            !As<EvalStmt>(*std::next(consumer)))
          return std::nullopt;
        const auto wait = WaitCall(*consumer, inner->return_vars_.front());
        const auto initial = As<Var>(inner->iter_args_.front()->initValue_);
        if (!initial) return std::nullopt;

        const auto defines_if = [](const StmtPtr& statement, const ExprPtr& value) {
          const auto branch = As<IfStmt>(statement);
          return branch && branch->return_vars_.size() == 1 && branch->return_vars_.front() == value;
        };
        const auto incoming_at =
            std::find_if(body.begin(), marked, [&](const auto& item) { return defines_if(item, initial); });
        auto empty = initial;
        if (incoming_at != marked) {
          const auto branch = As<IfStmt>(*incoming_at);
          if (!branch->else_body_) return std::nullopt;
          const auto bypass = Statements(*branch->else_body_);
          const auto yield = bypass.empty() ? nullptr : As<YieldStmt>(bypass.back());
          if (!yield || yield->value_.size() != 1) return std::nullopt;
          empty = As<Var>(yield->value_.front());
          if (!empty) return std::nullopt;
        }
        const auto completed_at = std::find_if(body.begin(), incoming_at, [&](const auto& item) {
          return AssignedCall(item, "sync.completed", empty) != nullptr;
        });
        if (completed_at == incoming_at) return std::nullopt;
        const auto completed = AssignedCall(*completed_at, "sync.completed", empty);
        const auto source = RequireSyncPipeKwarg(completed, "pipe");
        const auto destination = RequireSyncPipeKwarg(wait, "dst_pipe");
        if (source == destination || source == PipeType::S || destination == PipeType::S) return std::nullopt;

        std::optional<ParsedArm> incoming;
        ExprPtr incoming_present;
        if (incoming_at != marked) {
          const auto branch = As<IfStmt>(*incoming_at);
          incoming = StripReaderArm(branch, empty, source, destination);
          if (!incoming || !IsReadyBoolean(function, branch->condition_)) return std::nullopt;
          incoming_present = branch->condition_;
          *incoming_at = incoming->stripped;
        }
        auto tail = Statements(inner->body_);
        const auto yield = tail.empty() ? nullptr : As<YieldStmt>(tail.back());
        if (!yield || yield->value_.size() != 1) return std::nullopt;
        const auto selected = std::find_if(tail.begin(), std::prev(tail.end()), [&](const auto& item) {
          return defines_if(item, yield->value_.front());
        });
        if (selected == std::prev(tail.end())) return std::nullopt;
        const auto branch = As<IfStmt>(*selected);
        const auto taken = StripReaderArm(branch, inner->iter_args_.front(), source, destination);
        if (!taken) return std::nullopt;
        const auto activation = ReaderActivation(function, outer, inner, branch->condition_);
        if (!activation) {
          return std::nullopt;
        }
        *selected = taken->stripped;
        tail.back() = std::make_shared<YieldStmt>(std::vector<ExprPtr>{}, yield->span_);
        auto child = MutableCopy(inner);
        child->body_ = std::make_shared<SeqStmts>(std::move(tail), inner->span_);
        child->iter_args_.clear();
        child->return_vars_.clear();
        auto& loop_attrs = child->attrs_;
        loop_attrs.erase(std::remove_if(loop_attrs.begin(), loop_attrs.end(),
                                        [](const auto& attr) { return attr.first == kRegionalReader; }),
                         loop_attrs.end());
        *marked = std::move(child);
        protocol.source = source;
        protocol.destination = destination;
        protocol.last_reader_cut = taken->reader;
        protocol.incoming_reader_cut = incoming ? incoming->reader : nullptr;
        protocol.overwrite = *std::next(consumer);
        protocol.last_visit = activation->last_visit;
        protocol.child_present = activation->present;
        protocol.incoming_present = incoming_present;
        protocol.reuse_proved = taken->reuse && (!incoming || incoming->reuse);
        body.erase(consumer);
        body.erase(completed_at);
        return body;
      });
  CHECK(stripped) << "Regional reader tokens do not prove matched conditional capture and replay";
  auto unmarked = MutableCopy(stripped);
  auto& attrs = unmarked->attrs_;
  attrs.erase(std::remove_if(attrs.begin(), attrs.end(),
                             [&](const auto& attr) { return attr.first == kRegionalReader; }),
              attrs.end());
  CheckLogicalSync(unmarked);
  protocol.stripped = std::move(unmarked);
  return protocol;
}

void ReserveRegionalReaderProtocol(RegionalReaderProtocol& protocol, const std::string& target,
                                   const std::optional<std::vector<int>>& eligible,
                                   SyncNativeReservations& unavailable, SyncNativeReservations& reservations,
                                   PhysicalSyncRealization& result) {
  const auto& contract = backend::RequireLocalSyncExecutionContract(target);
  CHECK(contract.set_completes_source_prefix && contract.wait_consumes_before_advance)
      << "Regional reader transport requires consuming directional events";
  const auto reserve = [&](const SyncDirection& direction) {
    const auto available = SyncEligibleIds(protocol.stripped, target, direction, eligible, unavailable);
    CHECK(!available.empty()) << "No eligible directional event ID for the regional reader boundary";
    const auto id = available.front();
    unavailable[direction].insert(id);
    reservations[direction].insert(id);
    ++result.reserved_lanes;
    result.allocation_attempts.push_back({direction.first, direction.second, "regional_reader_boundary",
                                          "Directional ID " + std::to_string(id)});
    return id;
  };
  protocol.forward = reserve({protocol.source, protocol.destination});
  if (!protocol.reuse_proved) {
    protocol.ack = reserve({protocol.destination, protocol.source});
  }
}

FunctionPtr EmitRegionalReaderProtocol(const FunctionPtr& physical, const RegionalReaderProtocol& protocol,
                                       const RegionalReaderFlag& build_flag,
                                       PhysicalSyncRealization& result) {
  if (protocol.reuse_proved) {
    CheckEmittedReaderAcquires(physical, protocol);
  }
  auto flag = [&](bool set, bool reverse, const Span& span) -> StmtPtr {
    const auto source = reverse ? protocol.destination : protocol.source;
    const auto destination = reverse ? protocol.source : protocol.destination;
    const auto id = reverse ? protocol.ack : protocol.forward;
    if (set) {
      ++result.set_sites;
    } else {
      ++result.wait_sites;
    }
    return std::make_shared<EvalStmt>(build_flag(set, {source, destination}, id, span), span);
  };
  const auto guarded = [](const ExprPtr& condition, std::vector<StmtPtr> commands,
                          const Span& span) -> StmtPtr {
    return std::make_shared<IfStmt>(condition, SeqStmts::Flatten(std::move(commands), span), std::nullopt,
                                    std::vector<VarPtr>{}, span);
  };
  struct CommandAtCut {
    ReaderCut cut;
    StmtPtr before, after;
  };
  std::vector<CommandAtCut> replacements;
  const auto publish = [&](const StmtPtr& cut, const ExprPtr& active) {
    const auto& span = cut->span_;
    replacements.push_back({ReaderCut(cut), nullptr, guarded(active, {flag(true, false, span)}, span)});
  };
  publish(protocol.last_reader_cut, protocol.last_visit);
  if (protocol.incoming_reader_cut) {
    publish(protocol.incoming_reader_cut,
            MakeNot(protocol.child_present, protocol.incoming_reader_cut->span_));
  }
  const auto& span = protocol.overwrite->span_;
  const auto active = protocol.incoming_present
                          ? MakeOr(protocol.incoming_present, protocol.child_present, span)
                          : protocol.child_present;
  std::vector<StmtPtr> consume{flag(false, false, span)};
  if (protocol.ack >= 0) {
    // The same outer visit orders forward consumption before the reverse SET.
    // The consuming reverse WAIT orders the next forward SET on the source.
    consume.push_back(flag(true, true, span));
    consume.push_back(flag(false, true, span));
  }
  replacements.push_back({ReaderCut(protocol.overwrite), guarded(active, std::move(consume), span), nullptr});
  class Apply : public SyncStatementMutator {
   public:
    explicit Apply(const std::vector<CommandAtCut>& replacements) : replacements_(replacements) {}
    StmtPtr VisitStmt(const StmtPtr& stmt) override {
      const auto found = std::find_if(replacements_.begin(), replacements_.end(),
                                      [&](const auto& item) { return item.cut.Matches(stmt); });
      if (found == replacements_.end()) return SyncStatementMutator::VisitStmt(stmt);
      CHECK(visited.insert(found->cut.original.get()).second)
          << "Regional reader physical plan duplicates an original cut";
      std::vector<StmtPtr> output;
      if (found->before) output.push_back(found->before);
      output.push_back(SyncStatementMutator::VisitStmt(stmt));
      if (found->after) output.push_back(found->after);
      return SeqStmts::Flatten(std::move(output), stmt->span_);
    }
    std::set<const Stmt*> visited;

   private:
    const std::vector<CommandAtCut>& replacements_;
  } apply(replacements);
  auto emitted = apply.VisitFunction(physical);
  CHECK(apply.visited.size() == replacements.size())
      << "Regional reader physical plan changed an original command cut";
  return emitted;
}

namespace {
bool RetainedReaderFrameMustReachYield(const StmtPtr& statement) {
  if (const auto body = As<SeqStmts>(statement)) {
    return std::all_of(body->stmts_.begin(), body->stmts_.end(), RetainedReaderFrameMustReachYield);
  }
  if (const auto branch = As<IfStmt>(statement)) {
    return RetainedReaderFrameMustReachYield(branch->then_body_) &&
           (!branch->else_body_ || RetainedReaderFrameMustReachYield(*branch->else_body_));
  }
  return As<AssignStmt>(statement) || As<EvalStmt>(statement) || As<YieldStmt>(statement);
}

bool HasRetainedReaderRearm(const std::vector<StmtPtr>& statements, size_t first, size_t end,
                            SyncDirection direction, bool physical) {
  // The destination FIFO executes this reverse SET after the parent wait.
  // The source FIFO then executes its consuming WAIT before the next child
  // can publish. Lexical host enqueue order alone cannot establish reuse.
  const auto [source, destination] = direction;
  for (size_t i = first + 1; i < end; ++i) {
    if (!physical) {
      const auto record = AssignedCall(statements[i - 1], "sync.record");
      if (!record || RequireSyncPipeKwarg(record, "pipe") != destination) {
        continue;
      }
      const auto wait = WaitCall(statements[i], As<AssignStmt>(statements[i - 1])->var_);
      if (wait && RequireSyncPipeKwarg(wait, "dst_pipe") == source) {
        return true;
      }
      continue;
    }
    const auto set = transform_utils::GetCallFromStmt(statements[i - 1]);
    const auto wait = transform_utils::GetCallFromStmt(statements[i]);
    if (IsOp(set, "system.set_flag") && IsOp(wait, "system.wait_flag") && set->args_.empty() &&
        wait->args_.empty() && TryGetSyncPipeKwarg(set, "src_pipe") == destination &&
        TryGetSyncPipeKwarg(wait, "src_pipe") == destination &&
        TryGetSyncPipeKwarg(set, "dst_pipe") == source && TryGetSyncPipeKwarg(wait, "dst_pipe") == source &&
        set->GetKwarg<int>("event_id", -1) >= 0 &&
        set->GetKwarg<int>("event_id", -1) == wait->GetKwarg<int>("event_id", -2)) {
      return true;
    }
  }
  return false;
}
}  // namespace

std::vector<std::optional<RetainedReaderCapture>> FindRetainedReaderCaptures(const ForStmtPtr& loop) {
  if (!loop || !loop->HasAttr(kClosedSyncChildAttr) ||
      loop->hardware_loop_policy_ != HardwareLoopPolicy::Auto) {
    return {};
  }
  const auto body = As<SeqStmts>(loop->body_);
  const auto yield = body && !body->stmts_.empty() ? As<YieldStmt>(body->stmts_.back()) : nullptr;
  if (!yield || yield->value_.size() != loop->return_vars_.size() ||
      !RetainedReaderFrameMustReachYield(body)) {
    return {};
  }
  std::vector<std::optional<RetainedReaderCapture>> results(loop->return_vars_.size());
  std::unordered_map<const Var*, std::vector<size_t>> yielded;
  for (size_t result = 0; result < results.size(); ++result) {
    if (const auto value = As<Var>(yield->value_[result]);
        value && As<SyncTokenType>(loop->return_vars_[result]->GetType())) {
      yielded[value.get()].push_back(result);
    }
  }
  for (size_t i = 1; i + 1 < body->stmts_.size(); ++i) {
    const auto record = AssignedCall(body->stmts_[i], "sync.record");
    if (!record) {
      continue;
    }
    const auto& reader = body->stmts_[i - 1];
    const auto payload = transform_utils::GetCallFromStmt(reader);
    const auto matches = yielded.find(As<AssignStmt>(body->stmts_[i])->var_.get());
    // A direct record on the final iteration is a must definition. Phi
    // results, incoming iteration values and conditional readers need a
    // separate activation proof.
    if (matches != yielded.end() && payload && GetLogicalSyncKind(payload->op_) == LogicalSyncKind::None) {
      for (const size_t result : matches->second) {
        results[result] = RetainedReaderCapture{reader, RequireSyncPipeKwarg(record, "pipe")};
      }
    }
  }
  return results;
}

bool RetainedReaderAcquires(const ForStmtPtr& loop, const RetainedReaderCapture& capture, PipeType origin,
                            const CallPtr& last_conflict) {
  bool after_conflict = !last_conflict;
  VarPtr recorded;
  // Both commands must execute on the selected final visit. Track only
  // direct cuts after the last conflicting origin access.
  for (const auto& statement : As<SeqStmts>(loop->body_)->stmts_) {
    if (statement == capture.reader) {
      break;
    }
    if (!after_conflict) {
      after_conflict = transform_utils::GetCallFromStmt(statement) == last_conflict;
      continue;
    }
    if (const auto record = AssignedCall(statement, "sync.record");
        record && RequireSyncPipeKwarg(record, "pipe") == origin) {
      recorded = As<AssignStmt>(statement)->var_;
    }
    if (recorded) {
      if (const auto wait = WaitCall(statement, recorded);
          wait && RequireSyncPipeKwarg(wait, "dst_pipe") == capture.source) {
        return true;
      }
    }
  }
  return false;
}

std::optional<RetainedReaderProtocol> ParseRetainedReaderProtocol(const FunctionPtr& function) {
  if (!function->GetAttr<bool>(kRetainedReaderExports)) {
    return std::nullopt;
  }
  const auto root = As<SeqStmts>(function->body_);
  CHECK(root) << "Retained reader exports require a single-invocation root sequence";
  auto statements = root->stmts_;
  std::map<VarPtr, std::pair<ForStmtPtr, size_t>> results;
  RetainedReaderProtocol protocol;
  std::vector<std::optional<RetainedReaderCapture>> captures;
  for (size_t i = 0; i < statements.size(); ++i) {
    auto& statement = statements[i];
    if (const auto child = As<ForStmt>(statement); child && child->HasAttr(kClosedSyncChildAttr)) {
      results.clear();
      captures = FindRetainedReaderCaptures(child);
      for (size_t result = 0; result < child->return_vars_.size(); ++result) {
        results.emplace(child->return_vars_[result], std::make_pair(child, result));
      }
      continue;
    }
    const auto eval = As<EvalStmt>(statement);
    if (!eval && !As<AssignStmt>(statement)) {
      results.clear();
    }
    const auto call = eval ? As<Call>(eval->expr_) : nullptr;
    if (!IsOp(call, "sync.wait") || call->args_.size() != 1) {
      continue;
    }
    const auto match = results.find(As<Var>(call->args_.front()));
    if (match == results.end()) {
      continue;
    }
    const auto& [loop, result] = match->second;
    const auto capture = result < captures.size() ? captures[result] : std::nullopt;
    const auto visits = LiteralIndexLoop::From(loop.get(), std::numeric_limits<int64_t>::max());
    const auto destination = RequireSyncPipeKwarg(call, "dst_pipe");
    CHECK_SPAN(capture && visits && capture->source != destination && capture->source != PipeType::S &&
                   destination != PipeType::S,
               statement->span_)
        << "Retained reader result needs an unconditional record in a nonempty loop";
    const auto& span = statement->span_;
    auto final_visit =
        visits->count == 1 ? nullptr : MakeEq(loop->loop_var_, visits->At(visits->count - 1, span), span);
    // The placeholder owns the precise parent wait cut while ordinary prefix
    // lowering plans the remaining tokens and child recipes independently.
    statement = std::make_shared<EvalStmt>(std::make_shared<ConstInt>(0, DataType::INDEX, span), span);
    protocol.transports.push_back(
        {loop, capture->reader, statement, {capture->source, destination}, std::move(final_visit)});
    results.erase(match);
  }
  CHECK(!protocol.transports.empty()) << "Retained reader protocol has no matching result use";
  auto stripped = MutableCopy(function);
  auto& attrs = stripped->attrs_;
  attrs.erase(std::remove_if(attrs.begin(), attrs.end(),
                             [](const auto& attr) { return attr.first == kRetainedReaderExports; }),
              attrs.end());
  stripped->body_ = std::make_shared<SeqStmts>(std::move(statements), root->span_);
  protocol.stripped = std::move(stripped);
  return protocol;
}

void ReserveRetainedReaderProtocol(RetainedReaderProtocol& protocol, const std::string& target,
                                   const std::optional<std::vector<int>>& eligible,
                                   SyncNativeReservations& unavailable, SyncNativeReservations& reservations,
                                   PhysicalSyncRealization& result) {
  const auto& contract = backend::RequireLocalSyncExecutionContract(target);
  CHECK(contract.set_completes_source_prefix && contract.wait_consumes_before_advance)
      << "Retained reader transport requires consuming directional events";
  const auto& statements = As<SeqStmts>(protocol.stripped->body_)->stmts_;
  std::map<const Stmt*, size_t> position;
  for (size_t i = 0; i < statements.size(); ++i) {
    position.emplace(statements[i].get(), i);
  }
  std::map<SyncDirection, std::map<int, size_t>> consumers;
  for (auto& transport : protocol.transports) {
    const auto& direction = transport.direction;
    auto& history = consumers[direction];
    const size_t publisher = position.at(transport.loop.get());
    const auto reusable = std::find_if(history.begin(), history.end(), [&](const auto& previous) {
      return previous.second < publisher &&
             HasRetainedReaderRearm(statements, previous.second + 1, publisher, direction, false);
    });
    if (reusable != history.end()) {
      transport.id = reusable->first;
    } else {
      const auto available = SyncEligibleIds(protocol.stripped, target, direction, eligible, unavailable);
      CHECK(!available.empty()) << "No eligible directional event ID for a retained reader result";
      transport.id = available.front();
      unavailable[direction].insert(transport.id);
      reservations[direction].insert(transport.id);
      ++result.reserved_lanes;
    }
    history[transport.id] = position.at(transport.wait.get());
    result.allocation_attempts.push_back({direction.first, direction.second, "retained_reader_exit",
                                          "Directional ID " + std::to_string(transport.id)});
  }
}

namespace {
std::optional<bool> FinalReaderBranch(const IfStmtPtr& branch, const VarPtr& iv,
                                      const LiteralIndexLoop& visits) {
  if (!branch || visits.count < 2) {
    return std::nullopt;
  }
  const auto comparison = As<BinaryExpr>(branch->condition_);
  const auto simple = [&](const ExprPtr& value) { return value == iv || As<ConstInt>(value); };
  if (!comparison || !simple(comparison->left_) || !simple(comparison->right_)) {
    return std::nullopt;
  }
  // Try substituting the last ordinal and bounding all preceding visits.
  // If the predicate is complementary on that entire enclosure, merging
  // these guards changes neither activation nor any command order.
  const auto penultimate = As<ConstInt>(visits.At(visits.count - 2, iv->span_))->value_;
  const auto last = As<ConstInt>(visits.At(visits.count - 1, iv->span_))->value_;
  try {
    arith::Analyzer earlier, final;
    earlier.Bind(iv, visits.start, penultimate + 1);
    final.Bind(iv, last, last + 1);
    if (final.CanProve(branch->condition_) && earlier.CanProve(MakeNot(branch->condition_))) {
      return true;
    }
    if (final.CanProve(MakeNot(branch->condition_)) && earlier.CanProve(branch->condition_)) {
      return false;
    }
  } catch (const StructuralComparisonUnsupported&) {
    return std::nullopt;
  }
  return std::nullopt;
}

IfStmtPtr AddReaderPublication(const IfStmtPtr& branch, bool on_true, const StmtPtr& publication) {
  auto result = MutableCopy(branch);
  const auto& span = publication->span_;
  if (on_true) {
    result->then_body_ = SeqStmts::Flatten({publication, branch->then_body_}, span);
  } else {
    result->else_body_ =
        branch->else_body_ ? SeqStmts::Flatten({publication, *branch->else_body_}, span) : publication;
  }
  return result;
}
}  // namespace

FunctionPtr EmitRetainedReaderProtocol(const FunctionPtr& physical, const RetainedReaderProtocol& protocol,
                                       const RegionalReaderFlag& build_flag,
                                       PhysicalSyncRealization& result) {
  const auto root = As<SeqStmts>(physical->body_);
  CHECK(root) << "Retained reader transport lost its single-invocation sequence";
  std::map<const Var*, std::vector<const RetainedReaderTransport*>> children;
  std::map<const Stmt*, const RetainedReaderTransport*> waits;
  for (const auto& transport : protocol.transports) {
    children[transport.loop->loop_var_.get()].push_back(&transport);
    waits.emplace(transport.wait.get(), &transport);
  }
  const auto flag = [&](const RetainedReaderTransport& transport, bool set, const Span& span) {
    return std::make_shared<EvalStmt>(build_flag(set, transport.direction, transport.id, span), span);
  };
  auto statements = root->stmts_;
  std::map<std::pair<SyncDirection, int>, size_t> consumed;
  std::set<std::pair<SyncDirection, int>> published;
  size_t publications = 0, consumptions = 0;
  for (size_t i = 0; i < statements.size(); ++i) {
    auto& statement = statements[i];
    if (const auto wait = waits.find(statement.get()); wait != waits.end()) {
      const auto key = std::make_pair(wait->second->direction, wait->second->id);
      CHECK(published.erase(key) == 1) << "Retained reader result has no preceding publication";
      consumed[key] = i;
      ++consumptions;
      statement = flag(*wait->second, false, statement->span_);
      continue;
    }
    const auto loop = As<ForStmt>(statement);
    const auto child = loop ? children.find(loop->loop_var_.get()) : children.end();
    if (child == children.end()) {
      continue;
    }
    const auto original =
        LiteralIndexLoop::From(child->second.front()->loop.get(), std::numeric_limits<int64_t>::max());
    const auto emitted = LiteralIndexLoop::From(loop.get(), std::numeric_limits<int64_t>::max());
    const auto body = As<SeqStmts>(loop->body_);
    CHECK_SPAN(body && emitted && emitted->start == original->start && emitted->step == original->step &&
                   emitted->count == original->count,
               loop->span_)
        << "Retained reader publication moved out of its final-visit frame";
    std::map<const Stmt*, std::vector<const RetainedReaderTransport*>> readers;
    for (const auto transport : child->second) {
      const auto key = std::make_pair(transport->direction, transport->id);
      const auto previous = consumed.find(key);
      CHECK_SPAN(published.insert(key).second &&
                     (previous == consumed.end() || HasRetainedReaderRearm(statements, previous->second + 1,
                                                                           i, transport->direction, true)),
                 loop->span_)
          << "Retained reader event reuse lost its consuming reverse acquire during emission";
      readers[transport->reader.get()].push_back(transport);
    }
    std::vector<StmtPtr> commands;
    for (size_t j = 0; j < body->stmts_.size(); ++j) {
      const auto& item = body->stmts_[j];
      commands.push_back(item);
      const auto match = readers.find(item.get());
      if (match == readers.end()) {
        continue;
      }
      const auto& span = item->span_;
      const auto next = j + 1 < body->stmts_.size() ? As<IfStmt>(body->stmts_[j + 1]) : nullptr;
      const auto final_arm = FinalReaderBranch(next, loop->loop_var_, *emitted);
      auto branch = next;
      for (const auto transport : match->second) {
        StmtPtr command = flag(*transport, true, span);
        if (final_arm) {
          branch = AddReaderPublication(branch, *final_arm, command);
        } else {
          if (transport->final_visit) {
            command = std::make_shared<IfStmt>(transport->final_visit, command, std::nullopt,
                                               std::vector<VarPtr>{}, span);
          }
          commands.push_back(std::move(command));
        }
        ++publications;
      }
      if (final_arm) {
        commands.push_back(branch);
        ++j;
      }
    }
    auto updated = MutableCopy(loop);
    updated->body_ = std::make_shared<SeqStmts>(std::move(commands), body->span_);
    auto& attrs = updated->attrs_;
    attrs.erase(std::remove_if(attrs.begin(), attrs.end(),
                               [](const auto& attr) { return attr.first == kRetainedReaderExports; }),
                attrs.end());
    statement = std::move(updated);
  }
  CHECK(publications == protocol.transports.size() && consumptions == protocol.transports.size())
      << "Retained reader transport could not rebind its original publication and wait cuts";
  auto updated = MutableCopy(physical);
  updated->body_ = std::make_shared<SeqStmts>(std::move(statements), root->span_);
  result.set_sites += publications;
  result.wait_sites += consumptions;
  return updated;
}

}  // namespace pypto::ir::sync
