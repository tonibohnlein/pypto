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
#include <utility>

#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/core/logging.h"
#include "pypto/ir/arith/analyzer.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/verifier/sync.h"
#include "src/ir/transforms/utils/conservative_sync_dataflow.h"
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"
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

bool Primitive(const ConservativeSyncSite& site) {
  return site.buffer_operation && !site.precise_capture && !site.post_destination && !site.guarded_capture &&
         site.guarded_services.empty() && !site.loop_entry &&
         site.buffer_operation->Implementation().Claims().empty() &&
         site.buffer_operation->Implementation().ImplicitEffects().empty();
}

using ByteWindow = backend::BufferSyncByteWindow;
struct RequestedSlot {
  MemorySpace space;
  size_t domain;
  ByteWindow bytes;
};

std::optional<RequestedSlot> OverwriteSlot(
    const ConservativeSyncSite& site, const std::map<size_t, const ConservativeStorageDomain*>& domains) {
  std::optional<RequestedSlot> slot;
  for (const auto& [space, pipe, write, domain] : site.effects) {
    if (pipe != site.pipe) {
      return std::nullopt;
    }
    if (space == MemorySpace::DDR && !write) {
      continue;
    }
    const auto found = domains.find(domain);
    if (slot || !write || found == domains.end() || !found->second->enclosure ||
        std::find(site.refreshed_domains.begin(), site.refreshed_domains.end(), std::pair{space, domain}) ==
            site.refreshed_domains.end()) {
      return std::nullopt;
    }
    slot = RequestedSlot{space, domain, *found->second->enclosure};
  }
  return slot;
}

RegionalReaderBoundary::Status ReaderForSlot(
    const ConservativeSyncSite& site, const RequestedSlot& slot,
    const std::map<size_t, const ConservativeStorageDomain*>& domains) {
  using Status = RegionalReaderBoundary::Status;
  bool reads = false;
  for (const auto& [space, pipe, write, domain] : site.effects) {
    if (pipe != site.pipe) {
      return Status::Unknown;
    }
    if (space != slot.space) {
      continue;
    }
    const auto found = domains.find(domain);
    if (found == domains.end() || !found->second->enclosure) {
      return Status::Unknown;
    }
    const auto& bytes = *found->second->enclosure;
    if (bytes.begin >= slot.bytes.end || slot.bytes.begin >= bytes.end) {
      continue;
    }
    if (write || domain != slot.domain) {
      return Status::Unknown;
    }
    reads = true;
  }
  return reads ? Status::LastReader : Status::Identity;
}

const ConservativeSyncSite* FindSite(
    const std::unordered_map<const Stmt*, const ConservativeSyncSite*>& sites, const StmtPtr& cut) {
  const auto found = sites.find(cut.get());
  return found == sites.end() ? nullptr : found->second;
}

const ConservativeSyncSite* ConditionalPayload(
    const IfStmtPtr& branch, const std::unordered_map<const Stmt*, const ConservativeSyncSite*>& sites) {
  if (!branch || branch->else_body_ || !branch->return_vars_.empty()) {
    return nullptr;
  }
  const auto body = PayloadBlock(branch->then_body_);
  return body.size() == 1 ? FindSite(sites, body.front()) : nullptr;
}

using SiteIndex = std::unordered_map<const Stmt*, const ConservativeSyncSite*>;
using DomainIndex = std::map<size_t, const ConservativeStorageDomain*>;

struct ChildReaderQuery {
  using Status = RegionalReaderBoundary::Status;
  Status status = Status::Unknown;
  IfStmtPtr reader;
  const Stmt* read_cut = nullptr;
};

// Query the requested child's transfer on one physical slot/pipe. A
// nonempty domain with a supported activation has a last original reader;
// its inactive paths are identity. A later alias cannot satisfy identity.
ChildReaderQuery QueryChildReader(const FunctionPtr& owner, const ForStmtPtr& parent, const ForStmtPtr& loop,
                                  PipeType source, const RequestedSlot& slot, const SiteIndex& sites,
                                  const DomainIndex& domains) {
  using Status = ChildReaderQuery::Status;
  if (!loop || !loop->iter_args_.empty() || !loop->return_vars_.empty()) {
    return {};
  }
  const auto body = PayloadBlock(loop->body_);
  const auto branch = body.empty() ? nullptr : As<IfStmt>(body.front());
  const auto reader = ConditionalPayload(branch, sites);
  if (!reader || !Primitive(*reader) || reader->pipe != source ||
      !ReaderActivation(owner, parent, loop, branch->condition_)) {
    return {};
  }
  const auto selected = ReaderForSlot(*reader, slot, domains);
  if (selected == Status::Unknown) {
    return {};
  }
  for (size_t i = 1; i < body.size(); ++i) {
    const auto tail = FindSite(sites, body[i]);
    if (!tail || !Primitive(*tail) || tail->pipe != source ||
        ReaderForSlot(*tail, slot, domains) != Status::Identity) {
      return {};
    }
  }
  const auto count = As<ConstInt>(loop->stop_);
  if (selected == Status::Identity || (count && count->value_ <= 0)) {
    return {Status::Identity, nullptr, reader->cut.get()};
  }
  return {Status::LastReader, branch, reader->cut.get()};
}

RegionalReaderBoundary ComposeReaderBoundary(const FunctionPtr& owner, const ForStmtPtr& outer,
                                             const SiteIndex& sites, const DomainIndex& domains) {
  using Status = RegionalReaderBoundary::Status;
  const auto body = PayloadBlock(outer->body_);
  if (outer->kind_ != ForKind::Sequential || (body.size() != 2 && body.size() != 3)) {
    return {};
  }
  const auto writer = FindSite(sites, body.back());
  if (!writer || !Primitive(*writer)) {
    return {};
  }
  std::optional<PipeType> crossing;
  for (const auto pipe : writer->source_pipes) {
    if (pipe != writer->pipe) {
      if (crossing) {
        return {};
      }
      crossing = pipe;
    }
  }
  if (!crossing) {
    return {};
  }
  const auto source = *crossing;
  const auto slot = OverwriteSlot(*writer, domains);
  if (!slot || slot->space == MemorySpace::DDR || source == writer->pipe || source == PipeType::S ||
      writer->pipe == PipeType::S) {
    return {};
  }
  const auto inner = As<ForStmt>(body[body.size() - 2]);
  const auto child = QueryChildReader(owner, outer, inner, source, *slot, sites, domains);
  if (child.status == Status::Unknown) {
    return {};
  }
  const auto incoming = body.size() == 3 ? As<IfStmt>(body.front()) : nullptr;
  const ConservativeSyncSite* prior = nullptr;
  if (body.size() == 3) {
    prior = ConditionalPayload(incoming, sites);
    if (!prior || !Primitive(*prior) || prior->pipe != source ||
        ReaderForSlot(*prior, *slot, domains) != Status::LastReader ||
        !IsReadyBoolean(owner, incoming->condition_)) {
      return {};
    }
  }
  // Reads of this slot must be owned by this invocation seam. A sibling may
  // issue on the same pipe if its physical effects are disjoint. Additional
  // dependencies, including GM and incidental relays, are checked by the
  // full parent debt replay before changing the original overwrite service.
  for (const auto& [cut, site] : sites) {
    if (site->pipe == source && cut != child.read_cut && (!prior || cut != prior->cut.get()) &&
        ReaderForSlot(*site, *slot, domains) != Status::Identity) {
      return {};
    }
  }
  if (child.status == Status::Identity) {
    // The child carries the incoming reader on all paths. With no incoming
    // reader in the parent seam, the result is known absent.
    RegionalReaderBoundary answer;
    answer.status = prior ? Status::Identity : Status::Absent;
    return answer;
  }

  return {Status::LastReader, outer,       inner,        child.reader, incoming,
          writer->cut,        slot->space, slot->domain, source,       writer->pipe};
}

VarPtr MakeToken(SyncTokenNames& names, const TypePtr& type, const Span& span) {
  return std::make_shared<Var>(names.Next("sync_regional_reader_"), type, span);
}

StmtPtr CreateYield(const ExprPtr& value, const Span& span) {
  return std::make_shared<YieldStmt>(std::vector<ExprPtr>{value}, span);
}

IfStmtPtr AppendReaderToken(const IfStmtPtr& branch, const VarPtr& prior, PipeType source,
                            SyncTokenNames& names) {
  const auto& span = branch->span_;
  auto then_body = PayloadBlock(branch->then_body_);
  const auto record =
      OpRegistry::GetInstance().Create("sync.record", {}, {{"pipe", static_cast<int>(source)}}, span);
  const auto value = MakeToken(names, prior->GetType(), span);
  then_body.push_back(std::make_shared<AssignStmt>(value, record, span));
  then_body.push_back(CreateYield(value, span));
  auto replacement = MutableCopy(branch);
  replacement->then_body_ = std::make_shared<SeqStmts>(std::move(then_body), span);
  replacement->else_body_ = CreateYield(prior, span);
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

bool HasReadinessPair(const std::vector<StmtPtr>& body, PipeType source, PipeType destination) {
  // A direct p->q acquire before each possible selected q read places its
  // SET(p,q) after the previous p overwrite and forward WAIT in the p FIFO.
  // The selected q SET follows that acquire, even across skipped visits.
  for (size_t i = 1; i + 1 < body.size(); ++i) {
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
  const auto bypass = As<YieldStmt>(*branch->else_body_);
  auto body = Statements(branch->then_body_);
  const auto yield = body.empty() ? nullptr : As<YieldStmt>(body.back());
  const auto value = yield && yield->value_.size() == 1 ? As<Var>(yield->value_.front()) : nullptr;
  if (!bypass || bypass->value_.size() != 1 || bypass->value_.front() != prior || !value || body.size() < 3) {
    return std::nullopt;
  }
  const auto record = AssignedCall(body[body.size() - 2], "sync.record", value);
  if (!record || RequireSyncPipeKwarg(record, "pipe") != source) {
    return std::nullopt;
  }
  body.resize(body.size() - 2);
  const auto reader = body.back();
  if (!As<EvalStmt>(reader) || !std::all_of(body.begin(), body.end(), [](const auto& item) {
        return As<EvalStmt>(item) || As<AssignStmt>(item);
      })) {
    return std::nullopt;
  }
  const bool reuse = HasReadinessPair(body, source, destination);
  auto stripped = MutableCopy(branch);
  stripped->then_body_ = std::make_shared<SeqStmts>(std::move(body), branch->then_body_->span_);
  stripped->else_body_.reset();
  stripped->return_vars_.clear();
  return ParsedArm{stripped, reader, reuse};
}
// Ordinary assignment must emit the reverse acquire at each original
// selected reader. Recheck the actual adjacent command pair in that lexical
// sequence before relying on it in place of an allocated acknowledgment.
void CheckEmittedReaderAcquires(const FunctionPtr& physical, const RegionalReaderProtocol& protocol) {
  class Verify : public IRVisitor {
   public:
    explicit Verify(const RegionalReaderProtocol& protocol) : protocol_(protocol) {}
    void VisitExpr(const ExprPtr&) override {}

   protected:
    void VisitStmt_(const SeqStmtsPtr& sequence) override {
      bool acquired = false;
      CallPtr previous;
      for (const auto& stmt : sequence->stmts_) {
        if (stmt == protocol_.last_reader_cut || stmt == protocol_.incoming_reader_cut) {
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
                                                   const std::vector<ConservativeStorageDomain>& catalog) {
  using Status = RegionalReaderBoundary::Status;
  if (owner->func_type_ != FunctionType::AIV) {
    return {};
  }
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
  DomainIndex domains;
  for (const auto& domain : catalog) {
    domains.emplace(domain.id, &domain);
  }
  // At most four plausible seams replay the shared site inventory. Further
  // candidates retain the original prefix rather than introduce N*N search.
  constexpr size_t kMaxCandidates = 4;
  size_t candidates = 0;
  for (const auto& statement : root->stmts_) {
    const auto outer = As<ForStmt>(statement);
    if (!outer) {
      continue;
    }
    if (candidates++ == kMaxCandidates) {
      break;
    }
    auto result = ComposeReaderBoundary(owner, outer, sites, domains);
    if (result.status != Status::Unknown) {
      return result;
    }
  }
  return {};
}

FunctionPtr ExportRegionalReaderBoundary(const FunctionPtr& logical, const RegionalReaderBoundary& boundary) {
  if (boundary.status != RegionalReaderBoundary::Status::LastReader) {
    return nullptr;
  }
  SyncTokenNames names(logical);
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
          if (const auto branch = As<IfStmt>(statement);
              branch && boundary.incoming && branch->condition_ == boundary.incoming->condition_) {
            output.push_back(std::make_shared<AssignStmt>(empty, completed, span));
            const auto incoming = AppendReaderToken(branch, empty, boundary.source, names);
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
            const auto child = inner_body.empty() ? nullptr : As<IfStmt>(inner_body.front());
            if (!child || child->condition_ != boundary.child->condition_ || !inner->iter_args_.empty()) {
              return std::nullopt;
            }
            const auto updated = AppendReaderToken(child, arg, boundary.source, names);
            inner_body.front() = updated;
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
        size_t end = body.size();
        if (end && As<YieldStmt>(body.back())) {
          --end;
        }
        if (end < 4 || !As<EvalStmt>(body[end - 1])) {
          return std::nullopt;
        }
        const auto marked = std::find_if(body.begin(), body.end(), [](const StmtPtr& statement) {
          const auto loop = As<ForStmt>(statement);
          return loop && loop->GetAttr<bool>(kRegionalReader);
        });
        const auto inner_at = static_cast<size_t>(marked - body.begin());
        if ((inner_at != 1 && inner_at != 2) || inner_at >= end - 2) {
          return std::nullopt;
        }
        const auto completed = AssignedCall(body[0], "sync.completed");
        const auto inner = As<ForStmt>(*marked);
        if (!completed || inner->iter_args_.size() != 1 || inner->return_vars_.size() != 1) {
          return std::nullopt;
        }
        const auto wait = WaitCall(body[end - 2], inner->return_vars_.front());
        if (!wait) {
          return std::nullopt;
        }
        const auto empty = As<AssignStmt>(body[0])->var_;
        const auto source = RequireSyncPipeKwarg(completed, "pipe");
        const auto destination = RequireSyncPipeKwarg(wait, "dst_pipe");
        if (source == destination || source == PipeType::S || destination == PipeType::S) {
          return std::nullopt;
        }
        const auto initial = inner->iter_args_.front()->initValue_;
        std::optional<ParsedArm> incoming;
        ExprPtr incoming_present;
        if (inner_at == 2) {
          const auto branch = As<IfStmt>(body[1]);
          incoming = StripReaderArm(branch, empty, source, destination);
          if (!incoming || branch->return_vars_.front() != initial ||
              !IsReadyBoolean(function, branch->condition_)) {
            return std::nullopt;
          }
          incoming_present = branch->condition_;
          body[1] = incoming->stripped;
        } else if (initial != empty) {
          return std::nullopt;
        }
        auto tail = Statements(inner->body_);
        const auto branch = tail.empty() ? nullptr : As<IfStmt>(tail.front());
        const auto taken = StripReaderArm(branch, inner->iter_args_.front(), source, destination);
        const auto yield = tail.empty() ? nullptr : As<YieldStmt>(tail.back());
        if (!taken || !yield || yield->value_.size() != 1 ||
            yield->value_.front() != branch->return_vars_.front()) {
          return std::nullopt;
        }
        if (!std::all_of(std::next(tail.begin()), std::prev(tail.end()),
                         [](const auto& item) { return As<EvalStmt>(item) || As<AssignStmt>(item); }) ||
            !std::all_of(std::next(marked), body.begin() + static_cast<std::ptrdiff_t>(end - 2),
                         [](const auto& item) { return As<EvalStmt>(item) || As<AssignStmt>(item); })) {
          return std::nullopt;
        }
        const auto activation = ReaderActivation(function, outer, inner, branch->condition_);
        if (!activation) {
          return std::nullopt;
        }
        tail.front() = taken->stripped;
        tail.back() = std::make_shared<YieldStmt>(std::vector<ExprPtr>{}, yield->span_);
        auto child = MutableCopy(inner);
        child->body_ = std::make_shared<SeqStmts>(std::move(tail), inner->span_);
        child->iter_args_.clear();
        child->return_vars_.clear();
        auto& loop_attrs = child->attrs_;
        loop_attrs.erase(std::remove_if(loop_attrs.begin(), loop_attrs.end(),
                                        [](const auto& attr) { return attr.first == kRegionalReader; }),
                         loop_attrs.end());
        body[inner_at] = std::move(child);
        protocol.source = source;
        protocol.destination = destination;
        protocol.last_reader_cut = taken->reader;
        protocol.incoming_reader_cut = incoming ? incoming->reader : nullptr;
        protocol.overwrite = body[end - 1];
        protocol.last_visit = activation->last_visit;
        protocol.child_present = activation->present;
        protocol.incoming_present = incoming_present;
        protocol.reuse_proved = taken->reuse && (!incoming || incoming->reuse);
        body.erase(body.begin() + static_cast<std::ptrdiff_t>(end - 2));
        body.erase(body.begin());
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
  std::map<const Stmt*, StmtPtr> replacements;
  const auto publish = [&](const StmtPtr& cut, const ExprPtr& active) {
    const auto& span = cut->span_;
    replacements.emplace(cut.get(),
                         SeqStmts::Flatten({cut, guarded(active, {flag(true, false, span)}, span)}, span));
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
    // The same outer visit orders forward consumption before the reverse
    // SET. Queue order puts the reverse WAIT after all intervening source
    // issues and before the next forward SET. Visits without a record emit
    // no commands and cannot leave either flag live.
    consume.push_back(flag(true, true, span));
    consume.push_back(flag(false, true, span));
  }
  replacements.emplace(
      protocol.overwrite.get(),
      SeqStmts::Flatten({guarded(active, std::move(consume), span), protocol.overwrite}, span));
  class Apply : public SyncStatementMutator {
   public:
    explicit Apply(const std::map<const Stmt*, StmtPtr>& replacements) : replacements_(replacements) {}
    StmtPtr VisitStmt(const StmtPtr& stmt) override {
      const auto found = replacements_.find(stmt.get());
      if (found == replacements_.end()) {
        return SyncStatementMutator::VisitStmt(stmt);
      }
      CHECK(visited.insert(stmt.get()).second) << "Regional reader physical plan duplicates an original cut";
      return found->second;
    }
    std::set<const Stmt*> visited;

   private:
    const std::map<const Stmt*, StmtPtr>& replacements_;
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
