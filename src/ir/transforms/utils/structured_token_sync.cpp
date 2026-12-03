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

// Canonical direct-cut token transport. This parser proves the relation
// between actual SSA token uses and original payload occurrences; it does not
// regenerate storage demands. Numerical frontiers and allocation are shared.
#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/sync.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "src/ir/transforms/utils/physical_sync_allocation.h"
#include "src/ir/transforms/utils/rotating_sync_analysis.h"
#include "src/ir/transforms/utils/scoped_token_families.h"
#include "src/ir/transforms/utils/scoped_token_order.h"
#include "src/ir/transforms/utils/structured_token_cuts.h"
#include "src/ir/transforms/utils/sync_boundary_graph.h"
#include "src/ir/transforms/utils/sync_invocation_domains.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"
#include "src/ir/transforms/utils/sync_transform_common.h"
#include "src/ir/transforms/utils/token_sync_lowering.h"

namespace pypto::ir::sync {
namespace {
using Site = std::pair<size_t, size_t>;
StmtPtr Empty(const Span& span) { return std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, span); }
bool EmptyBody(const StmtPtr& body) {
  const auto seq = As<SeqStmts>(body);
  return seq && seq->stmts_.empty();
}
ExprPtr TokenYield(StmtPtr body) {
  while (auto sequence = As<SeqStmts>(body)) {
    if (sequence->stmts_.size() != 1) return nullptr;
    body = sequence->stmts_.front();
  }
  auto yield = As<YieldStmt>(body);
  if (!yield || yield->value_.size() != 1 || !As<SyncTokenType>(yield->value_.front()->GetType()))
    return nullptr;
  return yield->value_.front();
}
// The erased function is used for shared payload/native import and, only after
// the parser certifies all actual token cuts, for shared direct-cut emission.
class Erase : public SyncStatementMutator {
 public:
  explicit Erase(bool allow_nested = false) : allow_nested_(allow_nested) {}
  std::map<const ForStmt*, ForStmtPtr> loops;
  std::map<const IfStmt*, IfStmtPtr> branches;

 protected:
  StmtPtr VisitStmt_(const SeqStmtsPtr& op) override {
    return RewriteSyncSequence(op, [this](const StmtPtr& child) { return VisitStmt(child); });
  }
  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    if (!As<SyncTokenType>(op->var_->GetType())) return op;
    ++erased_tokens_;
    return Empty(op->span_);
  }
  StmtPtr VisitStmt_(const EvalStmtPtr& op) override {
    if (!IsOp(As<Call>(op->expr_), "sync.wait")) return op;
    ++erased_tokens_;
    return Empty(op->span_);
  }
  StmtPtr VisitStmt_(const IfStmtPtr& op) override {
    for (const auto& result : op->return_vars_) {
      if (!As<SyncTokenType>(result->GetType())) continue;
      CHECK(op->return_vars_.size() == 1 && op->else_body_ && TokenYield(op->then_body_) &&
            TokenYield(*op->else_body_))
          << "Token capture cannot contain payload or scalar effects";
      ++erased_tokens_;
      return Empty(op->span_);  // Pure token selection; the parser must qualify its recurrence.
    }
    const size_t before = erased_tokens_;
    auto body = VisitStmt(op->then_body_);
    auto other = op->else_body_ ? VisitStmt(*op->else_body_) : nullptr;
    if (EmptyBody(body) && (!other || EmptyBody(other))) return Empty(op->span_);
    if (erased_tokens_ != before) {
      CHECK_SPAN(allow_nested_ && op->return_vars_.empty() && op->else_body_, op->span_)
          << "Scalar or payload effects in a guarded logical-token cut are unavailable";
      // The importer must resolve this original payload branch in every
      // invocation case. Preserve both erased arms until that proof exists.
      const auto branch = std::make_shared<IfStmt>(op->condition_, body, other, op->return_vars_,
                                                    op->span_, op->leading_comments_);
      branches.emplace(op.get(), branch);
      return branch;
    }
    return op;
  }
  StmtPtr VisitStmt_(const ForStmtPtr& op) override {
    CHECK(allow_nested_ || !active_) << "LowerSync nested token frames are unavailable";
    CHECK(op->iter_args_.size() == op->return_vars_.size()) << "Token loop result arity mismatch";
    std::vector<IterArgPtr> arguments;
    std::vector<VarPtr> results;
    for (size_t i = 0; i < op->iter_args_.size(); ++i) {
      const bool token = static_cast<bool>(As<SyncTokenType>(op->iter_args_[i]->GetType()));
      CHECK(token == static_cast<bool>(As<SyncTokenType>(op->return_vars_[i]->GetType())))
          << "Token loop argument/result kinds disagree";
      if (token) ++erased_tokens_;
      if (!token) {
        arguments.push_back(op->iter_args_[i]);
        results.push_back(op->return_vars_[i]);
      }
    }
    const bool parent = active_;
    active_ = true;
    auto body = VisitStmt(op->body_);
    active_ = parent;
    auto loop = std::make_shared<ForStmt>(op->loop_var_, op->start_, op->stop_, op->step_, arguments, body,
                                          results, op->span_, op->kind_, op->attrs_, op->leading_comments_,
                                          op->hardware_loop_policy_);
    loops.emplace(op.get(), loop);
    return loop;
  }
  StmtPtr VisitStmt_(const YieldStmtPtr& op) override {
    std::vector<ExprPtr> values;
    for (const auto& value : op->value_) {
      if (As<SyncTokenType>(value->GetType())) {
        ++erased_tokens_;
      } else {
        values.push_back(value);
      }
    }
    return std::make_shared<YieldStmt>(values, op->span_, op->leading_comments_);
  }

 private:
  bool active_ = false;
  bool allow_nested_;
  size_t erased_tokens_ = 0;
};
enum class BindingKind { Completed, Current, Previous, Final, Captured };
struct Binding {
  BindingKind kind = BindingKind::Completed;
  Site site{};
  int64_t lag = 0;
  int64_t visit = 0;
};
struct Wait {
  ExprPtr token;
  PipeType destination;
  std::optional<TokenVisitInterval> visits;
};
struct CaptureEquation {
  Binding record;
  const Var* previous;
  int64_t visit;
};
struct Use {
  Wait wait;
  Site consumer;
};
struct Cursor {
  std::optional<size_t> loop;
  std::optional<Site> last;
  std::vector<Wait> pending;
  YieldStmtPtr yield;
  bool returned = false;
  bool crossed_scalar = false;
};
class Parse {
 public:
  Parse(const FunctionPtr& original, const CompactSyncInput& input,
        const std::map<const ForStmt*, ForStmtPtr>& erased)
      : original_(original), input_(input), readiness_(input.owner) {
    CHECK(!input.region_tree) << "LowerSync nested regional token transport is unavailable";
    std::map<const ForStmt*, size_t> regions;
    for (size_t r = 0; r < input.segments.size(); ++r) {
      const auto& segment = input.segments[r];
      CHECK(segment.nested_frames.empty()) << "LowerSync nested token frames are unavailable";
      if (segment.original_loop) regions.emplace(segment.original_loop.get(), r);
      for (size_t s = 0; s < segment.sites.size(); ++s)
        CHECK(sites_.emplace(segment.sites[s].original.get(), Site{r, s}).second)
            << "LowerSync requires distinct original payload anchors";
    }
    for (const auto& [original_loop, stripped] : erased) {
      const auto found = regions.find(stripped.get());
      CHECK(found != regions.end()) << "Missing original token loop frame";
      loops_.emplace(original_loop, found->second);
    }
  }
  std::vector<PhysicalSyncFamily> Run() {
    Cursor cursor;
    Read(original_->body_, cursor);
    CHECK(cursor.pending.empty()) << "Logical wait has no direct consumer cut";
    std::vector<PhysicalSyncFamily> families;
    for (const auto& use : uses_) {
      auto binding = Resolve(use.wait.token);
      if (binding.kind == BindingKind::Completed) continue;
      const auto [sr, ss] = binding.site;
      const auto [tr, ts] = use.consumer;
      const auto& source = input_.segments[sr];
      const auto& target = input_.segments[tr];
      if (!source.count || !target.count) continue;
      const auto visits = use.wait.visits.value_or(TokenVisitInterval{0, target.count});
      int64_t first = 0, target_first = 0, count = 0;
      if (sr == tr) {
        CHECK(binding.kind == BindingKind::Current || binding.kind == BindingKind::Previous)
            << "Token result re-enters its own invocation";
        const bool previous = binding.kind == BindingKind::Previous;
        target_first = previous ? std::min(binding.lag, target.count) : 0;
        const auto expected = TokenVisitInterval{target_first, target.count};
        CHECK(visits == expected ||
              (visits.first == visits.second && expected.first == expected.second))
            << "Unsupported token activation: expected exact current/previous visit guard";
        CHECK(previous || ss < ts) << "Logical token does not precede its direct consumer";
        count = source.count - target_first;
      } else {
        CHECK(sr < tr && ((binding.kind == BindingKind::Final && binding.lag == 1) ||
                          binding.kind == BindingKind::Captured ||
                          (binding.kind == BindingKind::Current && !source.original_loop)))
            << "Unavailable cross-invocation token frame";
        CHECK(visits.second - visits.first <= 1)
            << "Crossing token requires an exact target visit";
        if (visits.first == visits.second) {
          continue;
        }
        first = binding.kind == BindingKind::Captured ? binding.visit : source.count - 1;
        target_first = visits.first;
        count = 1;
      }
      if (count <= 0) continue;
      families.push_back({sr, ss, tr, ts, first, target_first, count, {}});
    }
    return families;
  }

 private:
  FunctionPtr original_;
  const CompactSyncInput& input_;
  StructuredTokenReadiness readiness_;
  std::map<const Call*, Site> sites_;
  std::map<const ForStmt*, size_t> loops_;
  std::map<const Var*, Binding> bindings_;
  std::map<const Var*, ExprPtr> aliases_;
  std::map<const Var*, std::pair<size_t, ExprPtr>> shifts_;
  std::map<const Var*, CaptureEquation> captures_;
  std::vector<Use> uses_;
  Binding Resolve(const ExprPtr& expression) {
    // Each equation has one successor. Resolve iteratively, then memoize the
    // path in reverse; explicit large histories do not consume the C++ stack.
    std::vector<std::pair<const Var*, std::optional<size_t>>> path;
    std::set<const Var*> seen;
    ExprPtr next = expression;
    Binding binding;
    while (true) {
      const auto var = AsVarLike(next);
      CHECK(var) << "Structured token transport requires named completion facts";
      const auto bound = bindings_.find(var.get());
      if (bound != bindings_.end()) {
        binding = bound->second;
        break;
      }
      CHECK(!captures_.count(var.get())) << "Captured token may only be used through its final loop result";
      CHECK(seen.insert(var.get()).second) << "Cyclic token history does not establish a current record";
      const auto shift = shifts_.find(var.get());
      if (shift != shifts_.end()) {
        path.emplace_back(var.get(), shift->second.first);
        next = shift->second.second;
      } else {
        const auto alias = aliases_.find(var.get());
        CHECK(alias != aliases_.end()) << "Unavailable structured token binding";
        path.emplace_back(var.get(), std::nullopt);
        next = alias->second;
      }
    }
    for (auto step = path.rbegin(); step != path.rend(); ++step) {
      if (step->second) {
        CHECK((binding.kind == BindingKind::Current || binding.kind == BindingKind::Previous) &&
              binding.site.first == *step->second && binding.lag < std::numeric_limits<int64_t>::max())
            << "Token history must end at this invocation's unconditional current record";
        ++binding.lag;
        binding.kind = BindingKind::Previous;
      }
      bindings_.emplace(step->first, binding);
    }
    return binding;
  }
  void Waits(const StmtPtr& stmt, Cursor& cursor, std::optional<TokenVisitInterval> visits = std::nullopt) {
    if (auto seq = As<SeqStmts>(stmt)) {
      for (const auto& child : seq->stmts_) Waits(child, cursor, visits);
      return;
    }
    auto eval = As<EvalStmt>(stmt);
    auto call = eval ? As<Call>(eval->expr_) : nullptr;
    CHECK(IsOp(call, "sync.wait")) << "Unsupported conditional token operation";
    if (cursor.pending.empty()) {
      cursor.crossed_scalar = false;
    }
    cursor.pending.push_back({call->args_.at(0), RequireSyncPipeKwarg(call, "dst_pipe"), visits});
    cursor.last.reset();
  }
  bool HasSiteOrWait(const StmtPtr& stmt) const {
    if (!stmt) return false;
    if (const auto seq = As<SeqStmts>(stmt)) {
      return std::any_of(seq->stmts_.begin(), seq->stmts_.end(),
                         [&](const StmtPtr& child) { return HasSiteOrWait(child); });
    }
    if (const auto branch = As<IfStmt>(stmt)) {
      return HasSiteOrWait(branch->then_body_) || (branch->else_body_ && HasSiteOrWait(*branch->else_body_));
    }
    if (const auto loop = As<ForStmt>(stmt)) return HasSiteOrWait(loop->body_);
    if (const auto eval = As<EvalStmt>(stmt)) {
      const auto call = As<Call>(eval->expr_);
      return call && (sites_.count(call.get()) || IsOp(call, "sync.wait"));
    }
    return false;
  }

  void Read(const StmtPtr& stmt, Cursor& cursor) {
    if (auto seq = As<SeqStmts>(stmt)) {
      for (const auto& child : seq->stmts_) Read(child, cursor);
      return;
    }
    CHECK(!cursor.returned && !cursor.yield) << "Unreachable structured token cut";
    if (const auto branch = As<IfStmt>(stmt); branch && branch->return_vars_.empty()) {
      if (const auto resolved = input_.static_branches.find(branch.get());
          resolved != input_.static_branches.end()) {
        if (resolved->second) {
          Read(branch->then_body_, cursor);
        } else if (branch->else_body_) {
          Read(*branch->else_body_, cursor);
        }
        return;
      }
    }
    CallPtr call = nullptr;
    if (const auto eval = As<EvalStmt>(stmt)) {
      call = As<Call>(eval->expr_);
    } else if (const auto branch = As<IfStmt>(stmt); branch && branch->return_vars_.empty()) {
      call = FindSiteCallInStmt(branch->then_body_, sites_);
      if (!call && branch->else_body_) call = FindSiteCallInStmt(*branch->else_body_, sites_);
    }
    const auto payload = sites_.find(call.get());
    if (payload != sites_.end()) {
      const auto site = payload->second;
      CHECK(!cursor.loop || *cursor.loop == site.first) << "Incompatible original token occurrence frame";
      if (!cursor.pending.empty() && cursor.crossed_scalar) {
        readiness_.RequireReady();
      }
      for (const auto& wait : cursor.pending) {
        CHECK(wait.destination == input_.segments[site.first].sites[site.second].pipe)
            << "Logical wait is not at its destination payload cut";
        uses_.push_back({wait, site});
      }
      cursor.pending.clear();
      cursor.last = site;
      cursor.crossed_scalar = false;
      return;
    }
    if (auto eval = As<EvalStmt>(stmt)) {
      Waits(eval, cursor);
      return;
    }
    if (auto branch = As<IfStmt>(stmt)) {
      if (!branch->return_vars_.empty() &&
          std::none_of(branch->return_vars_.begin(), branch->return_vars_.end(),
                       [](const VarPtr& v) { return static_cast<bool>(As<SyncTokenType>(v->GetType())); }) &&
          !HasSiteOrWait(branch->then_body_) &&
          (!branch->else_body_ || !HasSiteOrWait(*branch->else_body_))) {
        CHECK(cursor.pending.empty()) << "Scalar coordinate selection cannot interrupt pending token waits";
        cursor.last.reset();
        return;
      }
      if (!input_.static_branches.empty() && branch->return_vars_.empty()) {
        const bool then_live = HasSiteOrWait(branch->then_body_);
        const bool else_live = branch->else_body_ && HasSiteOrWait(*branch->else_body_);
        if (then_live != else_live) {
          Read(then_live ? branch->then_body_ : *branch->else_body_, cursor);
          return;
        }
        if (!then_live && !else_live) return;
      }
      CHECK(cursor.loop) << "Conditional token transport requires its original loop";
      const auto& segment = input_.segments[*cursor.loop];
      const auto comparison =
          MatchTokenCoordinateComparison(branch->condition_, segment.original_loop->loop_var_);
      const auto threshold = comparison ? As<ConstInt>(comparison->threshold) : nullptr;
      CHECK(comparison && threshold)
          << "Unsupported token guard: original first/later coordinate proof is unavailable";
      const auto visits =
          TokenComparisonVisits(comparison->kind, __int128(threshold->value_) - segment.start, segment.step,
                                segment.count);
      CHECK(visits) << "Unsupported token guard: exact visit interval is unavailable";
      if (!branch->return_vars_.empty()) {
        CHECK(cursor.pending.empty() && branch->return_vars_.size() == 1 && branch->else_body_ &&
              visits->second - visits->first <= 1)
            << "Unavailable token capture control";
        const auto current = TokenYield(branch->then_body_);
        const auto previous = TokenYield(*branch->else_body_);
        CHECK(current && previous && AsVarLike(previous))
            << "Capture must select a current record or its carry";
        auto record = Resolve(current);
        CHECK(record.kind == BindingKind::Current && record.site.first == *cursor.loop)
            << "Capture needs this invocation's unconditional current record";
        const auto visit = visits->first == visits->second ? segment.count : visits->first;
        captures_.emplace(branch->return_vars_.front().get(),
                          CaptureEquation{record, AsVarLike(previous).get(), visit});
        cursor.last.reset();
        return;
      }
      CHECK(!branch->else_body_) << "Unsupported conditional token transport";
      Waits(branch->then_body_, cursor, visits);
      return;
    }
    if (auto assign = As<AssignStmt>(stmt)) {
      if (As<SyncTokenType>(assign->var_->GetType())) {
        const auto token = As<Call>(assign->value_);
        if (IsOp(token, "sync.record")) {
          CHECK(cursor.last && cursor.pending.empty()) << "Token record is not at a direct payload cut";
          const auto [r, s] = *cursor.last;
          CHECK(RequireSyncPipeKwarg(token, "pipe") == input_.segments[r].sites[s].pipe)
              << "Record pipe differs from its direct payload";
          if (cursor.crossed_scalar) {
            readiness_.RequireReady();
          }
          bindings_.emplace(assign->var_.get(), Binding{BindingKind::Current, {r, s}});
        } else if (IsOp(token, "sync.completed")) {
          bindings_.emplace(assign->var_.get(), Binding{});
        } else {
          CHECK(AsVarLike(assign->value_)) << "Structured token joins require a prefix qualification";
          aliases_.emplace(assign->var_.get(), assign->value_);
        }
      } else {
        const bool non_scalar_record =
            cursor.last &&
            input_.segments[cursor.last->first].sites[cursor.last->second].pipe != PipeType::S;
        const bool non_scalar_waits =
            !cursor.pending.empty() && std::all_of(cursor.pending.begin(), cursor.pending.end(),
                                                   [](const Wait& wait) {
                                                     return ScalarIndependentTokenWait(wait.token,
                                                                                       wait.destination);
                                                   });
        if ((non_scalar_record || non_scalar_waits) && StructuredTokenReadiness::IsTransparent(assign)) {
          cursor.crossed_scalar = true;
          return;
        }
        CHECK(cursor.pending.empty()) << "Scalar operation separates a token wait from its consumer";
        cursor.last.reset();
      }
      return;
    }
    CHECK(cursor.pending.empty()) << "Token wait crosses an unsupported control cut";
    cursor.last.reset();
    if (auto loop = As<ForStmt>(stmt)) {
      CHECK(!cursor.loop) << "Nested structured token frames are unavailable";
      const auto region = loops_.at(loop.get());
      const auto count = input_.segments[region].count;
      for (const auto& arg : loop->iter_args_)
        CHECK(Resolve(arg->initValue_).kind == BindingKind::Completed)
            << "Structured token carry requires completed entry";
      Cursor body;
      body.loop = region;
      if (count) Read(loop->body_, body);
      CHECK(body.pending.empty()) << "Token wait at loop exit has no direct payload consumer";
      CHECK(!count || (loop->iter_args_.empty() && (!body.yield || body.yield->value_.empty())) ||
            (body.yield && body.yield->value_.size() == loop->iter_args_.size()))
          << "Unavailable unconditional token yield";
      if (count) {
        for (size_t i = 0; i < loop->iter_args_.size(); ++i) {
          const auto yielded = AsVarLike(body.yield->value_[i]);
          const auto captured = yielded ? captures_.find(yielded.get()) : captures_.end();
          if (captured == captures_.end()) {
            shifts_.emplace(loop->iter_args_[i].get(), std::make_pair(region, body.yield->value_[i]));
          } else {
            const auto& capture = captured->second;
            CHECK(capture.previous == loop->iter_args_[i].get() && capture.record.site.first == region)
                << "Capture must preserve its own original invocation carry";
            auto binding = capture.record;
            binding.kind = BindingKind::Captured;
            binding.visit = capture.visit;
            if (capture.visit >= count) binding = Binding{};
            bindings_.emplace(loop->return_vars_[i].get(), binding);
          }
        }
      }
      for (size_t i = 0; i < loop->iter_args_.size(); ++i) {
        if (bindings_.count(loop->return_vars_[i].get())) continue;
        auto binding = count ? Resolve(loop->iter_args_[i]) : Binding{};
        if (count && binding.lag <= count)
          binding.kind = BindingKind::Final;
        else
          binding = Binding{};
        bindings_.emplace(loop->return_vars_[i].get(), binding);
      }
      return;
    }
    if (auto yield = As<YieldStmt>(stmt)) {
      CHECK(cursor.loop) << "Token yield outside original loop";
      cursor.yield = yield;
      return;
    }
    if (As<ReturnStmt>(stmt)) {
      CHECK(!cursor.loop) << "Return inside token loop is unavailable";
      cursor.returned = true;
      return;
    }
    CHECK(false) << "Unsupported structured token statement";
  }
};
// Retained numerical order derives only from actual token uses. Storage access
// and cover fields are intentionally not constructed or exposed as a result.
class Order {
 public:
  Order(const CompactSyncInput& input, const std::vector<PhysicalSyncFamily>& families) {
    segments_.resize(input.segments.size());
    for (size_t r = 0; r < segments_.size(); ++r) {
      auto& segment = segments_[r];
      segment.count = input.segments[r].count;
      segment.core_frontiers = true;
      for (const auto& site : input.segments[r].sites) segment.pipes.push_back(site.pipe);
    }
    for (const auto& f : families)
      if (f.source_region == f.target_region)
        segments_[f.source_region].generators.push_back(
            {f.source_site, f.target_site, f.target_first - f.source_first});
    for (auto& segment : segments_) BuildPeriodicCoreFrontiers(segment);
    if (segments_.size() > 1) {
      std::vector<Occurrence> ports;
      for (const auto& family : families) {
        if (family.source_region == family.target_region) continue;
        ports.emplace_back(family.source_region, family.source_first, family.source_site);
        ports.emplace_back(family.target_region, family.target_first, family.target_site);
      }
      graph_ = std::make_unique<SyncBoundaryGraph>(segments_, ports);
    }
    for (const auto& f : families)
      if (f.source_region != f.target_region)
        graph_->Add({{f.source_region, f.source_first, f.source_site}, true},
                    {{f.target_region, f.target_first, f.target_site}, false});
  }
  DirectSyncOrder View() const {
    return {[&](const Occurrence& a, const Occurrence& b) {
              const auto [ar, av, as] = a;
              const auto [br, bv, bs] = b;
              if (ar == br) return segments_[ar].Precedes(av, as, true, bv, bs, false);
              return ar < br && graph_->Precedes(segments_, a, true, b, false);
            },
            [](const Occurrence& a, const Occurrence& b) { return a < b; },
            [&](size_t r, size_t a, size_t b) { return segments_[r].Threshold(a, true, b, false); },
            {},
            false};
  }

 private:
  std::vector<CompactSegmentResult> segments_;
  std::unique_ptr<SyncBoundaryGraph> graph_;
};

// A flat family advances both endpoints one visit at a time. Queue issue
// ranks are affine in each visit number, so a unit rank gap at the first pair
// stays exact only when the two regions issue equally many payloads on that pipe.
class FlatPipeIssueRanks {
 public:
  FlatPipeIssueRanks(const CompactSyncInput& input, PipeType pipe) {
    __int128 start = 0;
    for (const auto& segment : input.segments) {
      auto& region = regions_.emplace_back();
      region.start = start;
      for (const auto& site : segment.sites) {
        region.before.push_back(region.per_visit);
        region.per_visit += site.pipe == pipe;
      }
      start += __int128(segment.count) * region.per_visit;
    }
  }

  bool Adjacent(const PhysicalSyncFamily& family) const {
    const auto& source = regions_.at(family.source_region);
    const auto& target = regions_.at(family.target_region);
    return (family.count == 1 || source.per_visit == target.per_visit) &&
           target.Rank(family.target_first, family.target_site) -
                   source.Rank(family.source_first, family.source_site) ==
               1;
  }

 private:
  struct Region {
    __int128 start = 0;
    size_t per_visit = 0;
    std::vector<size_t> before;

    __int128 Rank(int64_t visit, size_t site) const {
      return start + __int128(visit) * per_visit + before.at(site);
    }
  };
  std::vector<Region> regions_;
};
}  // namespace
StrippedLogicalSync StripStructuredLogicalSync(const FunctionPtr& function, bool allow_nested) {
  Erase erase(allow_nested);
  auto stripped = MutableCopy(function);
  stripped->body_ = erase.VisitStmt(function->body_);
  return {std::move(stripped), std::move(erase.loops), std::move(erase.branches)};
}
namespace {
void RestoreOriginalBranchFacts(CompactSyncInput& input, const StrippedLogicalSync& stripped) {
  for (const auto& [original, erased] : stripped.branches) {
    const auto resolved = input.static_branches.find(erased.get());
    CHECK(resolved != input.static_branches.end())
        << "Guarded payload selection is not resolved on the original invocation case";
    input.static_branches.emplace(original, resolved->second);
  }
}
}  // namespace
LoweredLogicalSync LowerStructuredLogicalSync(
    const FunctionPtr& function, const std::string& target, const std::optional<std::vector<int>>& eligible,
    const SyncParameterBounds& parameters, std::optional<std::pair<int64_t, int64_t>> blocks,
    const SyncSchedulePolicy& policy, SyncExternalPolicy external_policy, std::optional<int64_t> launch_count,
    const SyncNativeReservations& extra_reservations, bool dry_run_only, bool retained_vector_child) {
  auto stripped = StripStructuredLogicalSync(function, true);
  if (blocks) {
    const auto partition = PartitionSyncInvocation(stripped.function, parameters, *blocks, launch_count);
    if (partition.intervals.size() > 1 || partition.coordinate) {
      std::vector<std::unique_ptr<ScopedTokenOrder>> owners;
      std::vector<PhysicalSyncRealization> plans;
      plans.reserve(partition.intervals.size());
      std::vector<AssignedSyncCase> cases;
      LoweredLogicalSync result;
      for (const auto& domain : partition.intervals) {
        auto input = ImportSyncPayloads(stripped.function, target, parameters, domain, external_policy,
                                        partition.coordinate);
        RestoreOriginalBranchFacts(input, stripped);
        auto families = ParseScopedTokenProtocol(function, std::move(input), stripped.loops);
        owners.push_back(PrepareScopedTokenOrder(std::move(families)));
        const auto& order = *owners.back();
        plans.push_back(AllocateDirectSync(order.Input(), order.Families(), order.View(), target, eligible,
                                           extra_reservations));
        cases.push_back({&order.Input(), plans.back().assignment, &plans.back()});
      }
      result.function = dry_run_only
                            ? stripped.function
                            : EmitAssignedSyncCases(stripped.function, parameters, *blocks, cases, policy);
      for (const auto& plan : plans) {
        result.set_sites += plan.set_sites;
        result.wait_sites += plan.wait_sites;
      }
      result.physical_cases = std::move(plans);
      return result;
    }
  }
  auto input = ImportSyncPayloads(stripped.function, target, parameters, blocks, external_policy);
  RestoreOriginalBranchFacts(input, stripped);
  if (input.region_tree) {
    auto families = ParseScopedTokenProtocol(function, std::move(input), stripped.loops);
    auto prepared = PrepareScopedTokenOrder(std::move(families));
    const auto& order = *prepared;
    // The callbacks borrow this owner until shared allocation/emission finishes.
    // An unavailable proof refuses; it never substitutes a new demand analysis.
    auto result = dry_run_only ? AllocateDirectSync(order.Input(), order.Families(), order.View(), target,
                                                    eligible, extra_reservations)
                               : RealizeDirectSync(order.Input(), order.Families(), order.View(), target,
                                                   eligible, policy, extra_reservations);
    return {result.function, result.set_sites, result.wait_sites, {std::move(result)}};
  }
  auto families = Parse(function, input, stripped.loops).Run();
  Order order(input, families);
  auto view = order.View();
  std::optional<FlatPipeIssueRanks> mte2_ranks;
  if (retained_vector_child) {
    mte2_ranks.emplace(input, PipeType::MTE2);
    view.retained_mte2_barrier = [&mte2_ranks](const auto& family) { return mte2_ranks->Adjacent(family); };
  }
  auto result =
      dry_run_only
          ? AllocateDirectSync(input, std::move(families), view, target, eligible, extra_reservations)
          : RealizeDirectSync(input, std::move(families), view, target, eligible, policy, extra_reservations);
  return {result.function, result.set_sites, result.wait_sites, {std::move(result)}};
}
}  // namespace pypto::ir::sync
