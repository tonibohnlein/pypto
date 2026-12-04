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

bool IsFormal(const FunctionPtr& owner, const ExprPtr& expression) {
  return std::find(owner->params_.begin(), owner->params_.end(), expression) != owner->params_.end();
}

bool IsReadyBoolean(const FunctionPtr& owner, const ExprPtr& expr) {
  return As<ConstBool>(expr) || IsFormal(owner, expr);
}

bool ReaderFrameFallsThrough(const StmtPtr& statement) {
  if (const auto body = As<SeqStmts>(statement)) {
    return std::all_of(body->stmts_.begin(), body->stmts_.end(), ReaderFrameFallsThrough);
  }
  if (const auto branch = As<IfStmt>(statement)) {
    return ReaderFrameFallsThrough(branch->then_body_) &&
           (!branch->else_body_ || ReaderFrameFallsThrough(*branch->else_body_));
  }
  if (const auto loop = As<ForStmt>(statement)) {
    return loop->kind_ == ForKind::Sequential && ReaderFrameFallsThrough(loop->body_);
  }
  return As<AssignStmt>(statement) || As<EvalStmt>(statement) || As<YieldStmt>(statement);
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

struct RequestedSlot {
  std::vector<size_t> domains;
  RegionByteAccess access;
  std::optional<backend::BufferSyncByteWindow> placed;
  bool fully_refreshed = true;
};

std::optional<RequestedSlot> OverwriteSlot(const Function* owner, const ConservativeSyncSite& site,
                                           const RegionStorageDomains& domains,
                                           const ImportedLocalSync* imported) {
  std::optional<RequestedSlot> slot;
  for (const auto& [space, pipe, write, domain] : site.effects) {
    if (pipe != site.pipe) return std::nullopt;
    if (space == MemorySpace::DDR && !write) continue;
    const auto found = domains.find({space, domain});
    if (!write || found == domains.end() || !found->second->enclosure ||
        (slot && slot->access.space != space)) {
      return std::nullopt;
    }
    const auto& bytes = found->second->enclosure;
    // The conservative fixed point tracks reads by domain. Query the full
    // domain even for a partial overwrite so that removing its source
    // prefix cannot erase an unrecorded read elsewhere in that domain.
    if (!slot) {
      slot = RequestedSlot{{domain}, {owner, space, bytes, true, RegionBoundaryQuality::Enclosure}, {}};
    } else {
      slot->domains.push_back(domain);
      auto& extent = *slot->access.bytes;
      extent.begin = std::min(extent.begin, bytes->begin);
      extent.end = std::max(extent.end, bytes->end);
    }
    if (const auto* native = OriginalImportedCut(site, imported)) {
      slot->fully_refreshed &=
          std::any_of(native->effects.begin(), native->effects.end(), [&](const auto& effect) {
            const auto& footprint = effect.footprint;
            return footprint.space == space && footprint.DefinitelyOverwritesWindow(bytes) &&
                   footprint.HistoryFiber().kind == IterationFiber::Kind::Wildcard;
          });
    } else {
      slot->fully_refreshed &= std::find(site.refreshed_domains.begin(), site.refreshed_domains.end(),
                                         std::pair{space, domain}) != site.refreshed_domains.end();
    }
  }
  if (slot) {
    auto& ids = slot->domains;
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    for (const auto& effect : site.local_crossing_effects) {
      if (!effect.write || effect.space != slot->access.space) {
        continue;
      }
      if (!effect.possible || effect.slot) {
        slot->placed.reset();
        break;
      }
      if (!slot->placed) {
        slot->placed = effect.possible;
      } else {
        slot->placed->begin = std::min(slot->placed->begin, effect.possible->begin);
        slot->placed->end = std::max(slot->placed->end, effect.possible->end);
      }
    }
  }
  return slot;
}

// The exporter still implements a single guarded prefix token. Select only a
// crossing the token can represent. The shared query owns byte and path
// discovery; this layer proves where the token can actually be recorded.
struct ReaderCapture {
  StmtPtr anchor;
  std::unordered_set<const Stmt*> reads;
  bool guaranteed = false;
};

RegionReaderArms ReaderArms(const StmtPtr& taken, const StmtPtr& bypass) {
  return taken ? (bypass ? RegionReaderArms::Both : RegionReaderArms::Taken) : RegionReaderArms::Bypassed;
}

RegionalReaderBoundary UnavailableReader(const char* limitation) {
  RegionalReaderBoundary result;
  result.limitation = limitation;
  return result;
}

class RegionalCaptureSelector {
 public:
  RegionalCaptureSelector(const FunctionPtr& owner, const RegionSiteIndex& sites,
                          const RegionStorageDomains& domains, const std::string& target,
                          const ImportedLocalSync* imported)
      : owner_(owner), sites_(sites), domains_(domains), target_(target), imported_(imported) {}

  RegionalReaderBoundary Select(const ForStmtPtr& outer, size_t& budget) const {
    if (outer->kind_ != ForKind::Sequential) {
      return {};
    }
    const auto body = PayloadBlock(outer->body_);
    RegionalReaderBoundary fallback;
    bool seen_loop = false;
    for (size_t i = 0; i < body.size(); ++i) {
      if (As<ForStmt>(body[i])) {
        seen_loop = true;
        continue;
      }
      const auto found = seen_loop ? sites_.find(body[i].get()) : sites_.end();
      if (found == sites_.end()) {
        continue;
      }
      const auto& writer = *found->second;
      if (writer.pipe == PipeType::S || !HasPrimitiveEffects(writer, imported_)) {
        continue;
      }
      const auto slot = OverwriteSlot(owner_.get(), writer, domains_, imported_);
      if (!slot || slot->access.space == MemorySpace::DDR) {
        continue;
      }
      for (const auto source : writer.source_pipes) {
        if (source == writer.pipe || source == PipeType::S) {
          continue;
        }
        if (!budget) {
          return fallback;
        }
        --budget;
        // A return or other early exit could bypass the consuming wait.
        if (!ReaderFrameFallsThrough(outer->body_)) {
          return UnavailableReader("reader region can leave before its consuming cut");
        }
        auto result = SelectToken(outer, body, i, writer, *slot, source);
        if (result.status == Status::LastReader) {
          return result;
        }
        if (result.status != Status::Unknown || fallback.limitation.empty()) {
          fallback = std::move(result);
        }
      }
    }
    return fallback;
  }

 private:
  std::optional<ReaderCapture> Query(const StmtPtr& scope, const RequestedSlot& slot, PipeType source,
                                     const ForStmt* frame = nullptr,
                                     std::optional<RegionReadPhase> phase = {}) const {
    const auto boundary = QueryStructuredRegionBytes(owner_, scope, sites_, domains_, slot.access, target_,
                                                     imported_, frame, phase);
    if (boundary.quality == RegionBoundaryQuality::Unknown || boundary.may_execute_opaque) {
      return std::nullopt;
    }
    ReaderCapture result;
    for (const auto& use : boundary.uses) {
      const auto site = sites_.find(use.cut.get());
      if (site == sites_.end() || !HasPrimitiveEffects(*site->second, imported_) ||
          use.overlap == RegionOverlap::Unknown || use.access.write || use.pipe != source) {
        return std::nullopt;
      }
      result.reads.insert(use.cut.get());
    }
    if (!result.reads.empty()) {
      result.guaranteed = boundary.must_issue_possible_reader & PipeToMask(source);
      // A join is itself a legal capture only when the token is published
      // inside an enclosing taken arm. The join can protect alternative reads.
      result.anchor = As<SeqStmts>(scope) ? nullptr : scope;
      if (const auto sequence = As<SeqStmts>(scope)) {
        for (const auto& cut : sequence->stmts_) {
          const auto part = QueryStructuredRegionBytes(owner_, cut, sites_, domains_, slot.access, target_,
                                                       imported_, frame, phase);
          if (!part.uses.empty()) {
            result.anchor = cut;
          }
        }
      }
    }
    return result;
  }

  std::optional<ReaderCapture> ArmCapture(const StmtPtr& arm, const RequestedSlot& slot, PipeType source,
                                          const ForStmt* frame = nullptr,
                                          std::optional<RegionReadPhase> phase = {}) const {
    auto capture = Query(arm, slot, source, frame, phase);
    if (!capture || (!capture->reads.empty() && (!capture->guaranteed || !capture->anchor))) {
      return std::nullopt;
    }
    return capture;
  }

  int64_t ReaderPeriod(const ForStmtPtr& loop, const ReaderCapture& capture, MemorySpace space) const {
    constexpr int64_t kMaximumSlotPeriod = 16;
    int64_t period = 0;
    for (const auto cut : capture.reads) {
      for (const auto& effect : sites_.at(cut)->local_crossing_effects) {
        if (effect.space != space || !effect.read || !effect.slot || effect.slot->frame != loop.get()) {
          continue;
        }
        const auto modulus = effect.slot->modulus;
        if (modulus <= 0 || modulus > kMaximumSlotPeriod || (period && period != modulus)) {
          return 0;
        }
        period = modulus;
      }
    }
    return period;
  }

  std::optional<RegionReadPhase> SelectSlotPhase(const ForStmtPtr& outer, const ForStmtPtr& loop,
                                                 const IfStmtPtr& branch, const RequestedSlot& overwrite,
                                                 PipeType source, ReaderCapture& taken,
                                                 ReaderCapture& bypass) const {
    const auto period = ReaderPeriod(loop, taken.anchor ? taken : bypass, overwrite.access.space);
    if (period <= 1 || !overwrite.placed) {
      return {};
    }
    auto slot = overwrite;
    slot.access.bytes = overwrite.placed;
    std::optional<RegionReadPhase> active;
    ReaderCapture active_taken, active_bypass;
    for (int64_t residue = 0; residue < period; ++residue) {
      const RegionReadPhase phase{period, residue};
      auto yes = ArmCapture(branch->then_body_, slot, source, loop.get(), phase);
      auto no = ArmCapture(branch->else_body_.value_or(nullptr), slot, source, loop.get(), phase);
      if (!yes || !no) {
        return {};
      }
      if (yes->reads.empty() && no->reads.empty()) {
        continue;
      }
      if (active || !ProveRegionReaderRepeat(owner_, outer, loop, branch->condition_,
                                             ReaderArms(yes->anchor, no->anchor), phase)) {
        return {};
      }
      active = phase;
      active_taken = std::move(*yes);
      active_bypass = std::move(*no);
    }
    if (active) {
      taken = std::move(active_taken);
      bypass = std::move(active_bypass);
    }
    return active;
  }

  bool CoversSourceReads(const RequestedSlot& slot, PipeType source, const ReaderCapture& child,
                         const ReaderCapture& incoming) const {
    // A swallowed source prefix can also have ordered a different reader
    // on this storage. Keep the incumbent if that original cut is missing.
    for (const auto& [cut, site] : sites_) {
      if (site->pipe != source || child.reads.count(cut) || incoming.reads.count(cut)) {
        continue;
      }
      const auto boundary = QueryConservativeSiteBytes(*site, domains_, slot.access);
      if (boundary.quality == RegionBoundaryQuality::Unknown || !boundary.outstanding.empty()) {
        return false;
      }
    }
    return true;
  }

  RegionalReaderBoundary SelectToken(const ForStmtPtr& outer, const std::vector<StmtPtr>& body,
                                     size_t overwrite, const ConservativeSyncSite& writer,
                                     const RequestedSlot& slot, PipeType source) const {
    ForStmtPtr loop;
    IfStmtPtr periodic, incoming;
    ReaderCapture child, alternate, prior;
    for (size_t i = 0; i < overwrite; ++i) {
      if (const auto inner = As<ForStmt>(body[i])) {
        if (loop || !inner->iter_args_.empty() || !inner->return_vars_.empty()) {
          return {};
        }
        loop = inner;
        for (const auto& cut : PayloadBlock(loop->body_)) {
          const auto branch = As<IfStmt>(cut);
          const auto effects = Query(cut, slot, source);
          if (!effects) {
            return UnavailableReader("reader arm or storage overlap is unresolved");
          }
          if (effects->reads.empty() && !branch) {
            continue;
          }
          if (!branch || !branch->return_vars_.empty()) {
            if (!effects->reads.empty()) {
              return UnavailableReader("reader repeat has no representable capture");
            }
            continue;
          }
          auto taken = ArmCapture(branch->then_body_, slot, source);
          auto bypass = ArmCapture(branch->else_body_.value_or(nullptr), slot, source);
          if (!taken || !bypass) {
            return UnavailableReader("reader arm has no guaranteed capture");
          }
          const auto proof = ProveRegionReaderRepeat(owner_, outer, loop, branch->condition_,
                                                     ReaderArms(taken->anchor, bypass->anchor));
          const bool has_reader = taken->anchor || bypass->anchor;
          const bool already_selected = child.anchor || alternate.anchor;
          if (!proof || (!effects->reads.empty() && !has_reader) || (already_selected && has_reader)) {
            if (!effects->reads.empty()) {
              return UnavailableReader("reader repeat has no certified activation");
            }
            continue;
          }
          if (!periodic || has_reader) {
            periodic = branch;
            child = std::move(*taken);
            alternate = std::move(*bypass);
          }
        }
        continue;
      }
      const auto effects = Query(body[i], slot, source);
      if (!effects) {
        return {};
      }
      if (effects->reads.empty()) {
        continue;
      }
      const auto branch = As<IfStmt>(body[i]);
      if (loop || incoming || !branch || !IsReadyBoolean(owner_, branch->condition_)) {
        return {};
      }
      const auto bypass = Query(branch->else_body_.value_or(nullptr), slot, source);
      auto capture = ArmCapture(branch->then_body_, slot, source);
      if (!bypass || !bypass->reads.empty() || !capture || !capture->guaranteed ||
          !branch->return_vars_.empty()) {
        return {};
      }
      incoming = branch;
      prior = std::move(*capture);
    }
    if (!periodic) {
      return {};
    }
    auto requested = slot;
    const auto phase = SelectSlotPhase(outer, loop, periodic, slot, source, child, alternate);
    if (!phase && !slot.fully_refreshed) {
      return UnavailableReader("slot phase unavailable for the overwrite's byte interval");
    }
    if (phase) {
      requested.access.bytes = slot.placed;
    }
    child.reads.insert(alternate.reads.begin(), alternate.reads.end());
    if (!CoversSourceReads(requested, source, child, prior)) {
      return UnavailableReader("overwrite has a reader outside the certified region boundary");
    }
    const auto count = As<ConstInt>(loop->stop_);
    if ((!child.anchor && !alternate.anchor) || (count && count->value_ <= 0)) {
      RegionalReaderBoundary result;
      result.status = prior.anchor ? Status::Identity : Status::Absent;
      return result;
    }
    RegionalReaderBoundary result{Status::LastReader,
                                  outer,
                                  loop,
                                  periodic,
                                  incoming,
                                  writer.cut,
                                  child.anchor,
                                  prior.anchor,
                                  alternate.anchor,
                                  slot.access.space,
                                  slot.domains,
                                  source,
                                  writer.pipe,
                                  {},
                                  phase,
                                  {}};
    if (!phase && slot.placed && slot.access.bytes &&
        (slot.placed->begin != slot.access.bytes->begin || slot.placed->end != slot.access.bytes->end)) {
      result.limitation = "slot phase unavailable for the overwrite's byte interval";
    }
    return result;
  }

  const FunctionPtr& owner_;
  const RegionSiteIndex& sites_;
  const RegionStorageDomains& domains_;
  const std::string& target_;
  const ImportedLocalSync* imported_;
};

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

std::optional<std::vector<StmtPtr>> AppendArmCapture(const StmtPtr& arm, const StmtPtr& reader,
                                                     const VarPtr& prior, PipeType source,
                                                     SyncTokenNames& names, const ExprPtr& phase,
                                                     const Span& span) {
  auto body = arm ? PayloadBlock(arm) : std::vector<StmtPtr>{};
  if (!reader) {
    body.push_back(CreateYield(prior, span));
    return body;
  }
  const ReaderCut anchor(reader);
  const auto cut =
      std::find_if(body.begin(), body.end(), [&](const auto& item) { return anchor.Matches(item); });
  if (cut == body.end()) {
    return std::nullopt;
  }
  const auto record =
      OpRegistry::GetInstance().Create("sync.record", {}, {{"pipe", static_cast<int>(source)}}, span);
  const auto recorded = MakeToken(names, prior->GetType(), span);
  StmtPtr capture = std::make_shared<AssignStmt>(recorded, record, span);
  auto selected = recorded;
  if (phase) {
    selected = MakeToken(names, prior->GetType(), span);
    auto taken = SeqStmts::Flatten({capture, CreateYield(recorded, span)}, span);
    capture = std::make_shared<IfStmt>(phase, std::move(taken), CreateYield(prior, span),
                                       std::vector<VarPtr>{selected}, span);
  }
  body.insert(std::next(cut), std::move(capture));
  body.push_back(CreateYield(selected, span));
  return body;
}

IfStmtPtr AppendReaderToken(const IfStmtPtr& branch, const StmtPtr& reader, const StmtPtr& alternate,
                            const VarPtr& prior, PipeType source, SyncTokenNames& names,
                            const ExprPtr& phase = nullptr) {
  const auto& span = branch->span_;
  auto taken = AppendArmCapture(branch->then_body_, reader, prior, source, names, phase, span);
  auto bypass =
      AppendArmCapture(branch->else_body_.value_or(nullptr), alternate, prior, source, names, phase, span);
  if (!taken || !bypass) {
    return nullptr;
  }
  auto replacement = MutableCopy(branch);
  replacement->then_body_ = std::make_shared<SeqStmts>(std::move(*taken), span);
  replacement->else_body_ = SeqStmts::Flatten(std::move(*bypass), span);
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

struct ParsedCapture {
  StmtPtr reader;
  std::optional<RegionReadPhase> phase;
  bool reuse = false;
};

std::optional<RegionReadPhase> ParseCapturePhase(const IfStmtPtr& branch, const ForStmtPtr& loop,
                                                 const VarPtr& prior, PipeType source) {
  if (!loop || !branch->else_body_) {
    return std::nullopt;
  }
  const auto bypass_body = Statements(*branch->else_body_);
  const auto bypass = bypass_body.size() == 1 ? As<YieldStmt>(bypass_body.front()) : nullptr;
  const auto capture = Statements(branch->then_body_);
  if (!bypass || bypass->value_ != std::vector<ExprPtr>{prior} || capture.size() != 2) {
    return std::nullopt;
  }
  const auto yield = As<YieldStmt>(capture.back());
  const auto value = yield && yield->value_.size() == 1 ? As<Var>(yield->value_.front()) : nullptr;
  const auto record = value ? AssignedCall(capture.front(), "sync.record", value) : nullptr;
  if (!record || RequireSyncPipeKwarg(record, "pipe") != source) {
    return std::nullopt;
  }
  return ReadRegionPhase(loop, branch->condition_);
}

std::optional<ParsedCapture> StripArmCapture(std::vector<StmtPtr>& body, const ForStmtPtr& loop,
                                             const VarPtr& prior, PipeType source, PipeType destination) {
  const auto yield = body.empty() ? nullptr : As<YieldStmt>(body.back());
  if (!yield || yield->value_.size() != 1) {
    return std::nullopt;
  }
  const auto value = yield->value_.front();
  body.pop_back();
  if (value == prior) {
    return ParsedCapture{};
  }
  const auto result = As<Var>(value);
  if (!result) {
    return std::nullopt;
  }
  for (size_t i = 1; i < body.size(); ++i) {
    const auto record = AssignedCall(body[i], "sync.record", result);
    const auto branch = As<IfStmt>(body[i]);
    std::optional<RegionReadPhase> phase;
    if (record) {
      if (RequireSyncPipeKwarg(record, "pipe") != source) {
        return std::nullopt;
      }
    } else if (branch && branch->return_vars_ == std::vector<VarPtr>{result}) {
      phase = ParseCapturePhase(branch, loop, prior, source);
      if (!phase) {
        return std::nullopt;
      }
    } else {
      continue;
    }
    const auto reader = body[i - 1];
    if (!As<EvalStmt>(reader) && !As<IfStmt>(reader)) {
      return std::nullopt;
    }
    const bool reuse = HasReadinessPair(body, i - 1, source, destination);
    body.erase(body.begin() + i);
    return ParsedCapture{reader, phase, reuse};
  }
  return std::nullopt;
}

struct ParsedArm {
  IfStmtPtr stripped;
  ParsedCapture taken, bypass;
};

std::optional<ParsedArm> StripReaderArm(const IfStmtPtr& branch, const VarPtr& prior, PipeType source,
                                        PipeType destination, const ForStmtPtr& loop = nullptr) {
  if (!branch || !branch->else_body_ || branch->return_vars_.size() != 1) {
    return std::nullopt;
  }
  auto taken = Statements(branch->then_body_);
  auto bypass = Statements(*branch->else_body_);
  const auto yes = StripArmCapture(taken, loop, prior, source, destination);
  const auto no = StripArmCapture(bypass, loop, prior, source, destination);
  const auto plain = [](const auto& item) {
    return As<EvalStmt>(item) || As<AssignStmt>(item) || As<IfStmt>(item);
  };
  if (!yes || !no || (!yes->reader && !no->reader) || (!loop && no->reader) ||
      (yes->reader && no->reader && !(yes->phase == no->phase)) ||
      !std::all_of(taken.begin(), taken.end(), plain) || !std::all_of(bypass.begin(), bypass.end(), plain)) {
    return std::nullopt;
  }
  auto stripped = MutableCopy(branch);
  stripped->then_body_ = std::make_shared<SeqStmts>(std::move(taken), branch->then_body_->span_);
  if (bypass.empty()) {
    stripped->else_body_.reset();
  } else {
    stripped->else_body_ = std::make_shared<SeqStmts>(std::move(bypass), (*branch->else_body_)->span_);
  }
  stripped->return_vars_.clear();
  return ParsedArm{stripped, *yes, *no};
}
// Ordinary assignment must emit the reverse acquire at each original
// selected reader. Recheck the actual adjacent command pair in that lexical
// sequence before relying on it in place of an allocated acknowledgment.
void CheckEmittedReaderAcquires(const FunctionPtr& physical, const RegionalReaderProtocol& protocol) {
  class Verify : public IRVisitor {
   public:
    explicit Verify(const RegionalReaderProtocol& protocol)
        : protocol_(protocol),
          child_(protocol.last_reader_cut),
          alternate_(protocol.alternate_reader_cut),
          incoming_(protocol.incoming_reader_cut) {}
    void VisitExpr(const ExprPtr&) override {}

   protected:
    void VisitStmt_(const SeqStmtsPtr& sequence) override {
      bool acquired = false;
      CallPtr previous;
      for (const auto& stmt : sequence->stmts_) {
        if (child_.Matches(stmt) || alternate_.Matches(stmt) || incoming_.Matches(stmt)) {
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
    ReaderCut child_, alternate_, incoming_;

   public:
    std::set<const Stmt*> proved;
  } verify(protocol);
  verify.VisitFunction(physical);
  const size_t captures = (protocol.last_reader_cut ? 1 : 0) + (protocol.alternate_reader_cut ? 1 : 0) +
                          (protocol.incoming_reader_cut ? 1 : 0);
  CHECK(verify.proved.size() == captures) << "Regional reader cannot rebind its original reverse acquires";
}
}  // namespace

RegionalReaderBoundary QueryRegionalReaderBoundary(const FunctionPtr& owner,
                                                   const std::vector<ConservativeSyncSite>& all,
                                                   const std::vector<ConservativeStorageDomain>& catalog,
                                                   const std::string& target,
                                                   const ImportedLocalSync* imported) {
  if ((owner->func_type_ != FunctionType::AIV && owner->func_type_ != FunctionType::AIC) ||
      (imported && (imported->owner != owner || imported->terminal_branch))) return {};
  const auto root = As<SeqStmts>(owner->body_);
  if (!root) {
    return {};
  }
  RegionSiteIndex sites;
  for (const auto& site : all) {
    if (!sites.emplace(site.cut.get(), &site).second) {
      return {};
    }
  }
  const auto domains = IndexRegionStorageDomains(catalog);
  const RegionalCaptureSelector selector(owner, sites, domains, target, imported);
  // Each complete crossing replays the owner inventory. Bound the total
  // full replays while scanning for qualifying writers in any outer loop.
  constexpr size_t kMaximumReaderCrossingReplays = 4;
  size_t requests_remaining = kMaximumReaderCrossingReplays;
  RegionalReaderBoundary fallback;
  for (const auto& statement : root->stmts_) {
    const auto outer = As<ForStmt>(statement);
    if (!outer) continue;
    auto result = selector.Select(outer, requests_remaining);
    if (result.status == Status::LastReader) return result;
    if (result.status != Status::Unknown || fallback.limitation.empty()) fallback = std::move(result);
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
            const auto incoming =
                AppendReaderToken(branch, boundary.incoming_read, nullptr, empty, boundary.source, names);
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
            const auto phase = boundary.phase ? RegionPhaseCondition(inner, *boundary.phase) : nullptr;
            const auto updated =
                AppendReaderToken(As<IfStmt>(*selected), boundary.last_read, boundary.alternate_read, arg,
                                  boundary.source, names, phase);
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
  // Public staged lowering and fused realization share the same parser.
  // Refuse unsupported capture shapes before returning a marked function.
  (void)ParseRegionalReaderProtocol(marked);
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
        if (!ReaderFrameFallsThrough(outer->body_)) return std::nullopt;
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
        const auto taken = StripReaderArm(branch, inner->iter_args_.front(), source, destination, inner);
        if (!taken) return std::nullopt;
        const auto arms = ReaderArms(taken->taken.reader, taken->bypass.reader);
        const auto phase = taken->taken.reader ? taken->taken.phase : taken->bypass.phase;
        const auto activation =
            ProveRegionReaderRepeat(function, outer, inner, branch->condition_, arms, phase);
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
        protocol.last_reader_cut = taken->taken.reader;
        protocol.alternate_reader_cut = taken->bypass.reader;
        protocol.incoming_reader_cut = incoming ? incoming->taken.reader : nullptr;
        protocol.overwrite = *std::next(consumer);
        protocol.last_visit = activation->last_visit;
        protocol.child_present = activation->present;
        protocol.incoming_present = incoming_present;
        protocol.reuse_proved = (!taken->taken.reader || taken->taken.reuse) &&
                                (!taken->bypass.reader || taken->bypass.reuse) &&
                                (!incoming || incoming->taken.reuse);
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
  if (protocol.last_reader_cut) {
    publish(protocol.last_reader_cut, protocol.last_visit);
  }
  if (protocol.alternate_reader_cut) {
    publish(protocol.alternate_reader_cut, protocol.last_visit);
  }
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
