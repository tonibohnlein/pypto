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
#include <algorithm>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/verifier/sync.h"
#include "src/ir/transforms/utils/conservative_sync_dataflow.h"
#include "src/ir/transforms/utils/staged_sync_plan.h"
#include "src/ir/transforms/utils/sync_control_flow.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"
#include "src/ir/transforms/utils/sync_token_names.h"

namespace pypto::ir::sync {
namespace {
// Freshen only logical completion identities through the parent's naming owner.
// Payload variables, original induction variables and storage descriptors retain
// their original identities; cloning all definitions would lose region frames.
class FreshChildTokens : public IRMutator {
 public:
  explicit FreshChildTokens(SyncTokenNames& names) : names_(names) {}

 protected:
  ExprPtr VisitExpr_(const VarPtr& variable) override {
    const auto found = variables_.find(variable.get());
    return found == variables_.end() ? variable : found->second;
  }
  ExprPtr VisitExpr_(const IterArgPtr& variable) override { return VisitExpr_(VarPtr(variable)); }
  StmtPtr VisitStmt_(const AssignStmtPtr& assignment) override {
    const auto value = VisitExpr(assignment->value_);
    const auto variable = Fresh(assignment->var_);
    if (variable == assignment->var_ && value == assignment->value_) return assignment;
    return std::make_shared<AssignStmt>(variable, value, assignment->span_, assignment->leading_comments_);
  }
  StmtPtr VisitStmt_(const ForStmtPtr& loop) override {
    std::vector<IterArgPtr> arguments;
    for (const auto& argument : loop->iter_args_) {
      CHECK(As<SyncTokenType>(argument->GetType()))
          << "Eventful child scalar carries need original-frame binding evidence";
      auto fresh = std::make_shared<IterArg>(names_.Next("sync_child_completion_"), argument->GetType(),
                                             VisitExpr(argument->initValue_), argument->span_);
      variables_.emplace(argument.get(), fresh);
      arguments.push_back(fresh);
    }
    std::vector<VarPtr> results;
    for (const auto& variable : loop->return_vars_) results.push_back(Fresh(variable));
    return std::make_shared<ForStmt>(loop->loop_var_, loop->start_, loop->stop_, loop->step_, arguments,
                                     VisitControlFlowBody(loop->body_), results, loop->span_, loop->kind_,
                                     loop->attrs_, loop->leading_comments_, loop->hardware_loop_policy_);
  }
  StmtPtr VisitStmt_(const IfStmtPtr& branch) override {
    std::vector<VarPtr> results;
    for (const auto& variable : branch->return_vars_) results.push_back(Fresh(variable));
    const auto other = VisitControlFlowBody(branch->else_body_);
    return std::make_shared<IfStmt>(branch->condition_, VisitControlFlowBody(branch->then_body_), other,
                                    results, branch->span_, branch->leading_comments_);
  }

 private:
  SyncTokenNames& names_;
  std::unordered_map<const Var*, VarPtr> variables_;
  VarPtr Fresh(const VarPtr& variable) {
    if (!As<SyncTokenType>(variable->GetType())) return variable;
    const auto found = variables_.find(variable.get());
    if (found != variables_.end()) return found->second;
    auto fresh =
        std::make_shared<Var>(names_.Next("sync_child_completion_"), variable->GetType(), variable->span_);
    variables_.emplace(variable.get(), fresh);
    return fresh;
  }
};

class Insert : public IRMutator {
 public:
  Insert(const ConservativeSyncAnalysis& analysis, const std::vector<EarlierReaderRelease>& releases,
         bool use_consumer_prefixes, bool use_reader_boundary, bool use_retained_reader_exits)
      : names_(analysis.Function()) {
    // Build the full replacement inventory first. Ordinary services use
    // the consumer's current cut. A certified eager service runs in its
    // producer's original branch and leaves no outstanding logical token.
    // Reusing the same static statement in two contexts requires
    // distinct original cut evidence and is refused rather than conflated.
    for (const auto& release : releases) {
      const auto& delivery = release.delivery;
      const auto token =
          Record(delivery.source, release_records_[release.record_after], release.record_after->span_);
      INTERNAL_CHECK(release_waits_.emplace(std::make_pair(delivery.consumer, delivery.source), token).second)
          << "Internal error: reader release replaces the same service twice";
    }
    const auto& alternate = analysis.ConsumerPrefixes();
    const auto& sites = use_consumer_prefixes && alternate ? *alternate : analysis.Sites();
    const auto& reader_boundary = analysis.ReaderBoundary();
    // Every selected result must refer to the very same freshly named child
    // recipe that will be spliced into the parent. Reuse one fresh recipe per
    // child even when more than one directional use is exported.
    std::map<const ForStmt*, StmtPtr> recipes;
    std::map<const ForStmt*, const ConservativeSyncChildEntry*> eventful;
    if (use_retained_reader_exits) {
      for (const auto& entry : analysis.ChildEntries()) {
        if (entry.eventful && !entry.IsSubblockSlice()) {
          eventful.emplace(entry.scope.get(), &entry);
        }
      }
    }
    std::unordered_set<const Stmt*> restored_local_services;
    if (use_reader_boundary) {
      for (const auto& cut : reader_boundary.restore_local_services) {
        restored_local_services.insert(cut.get());
      }
    }
    for (const auto& site : sites) {
      if (!site.loop_entry) {
        continue;
      }
      for (const auto& [source, cut] : site.loop_entry->captures) {
        const auto token = Record(source, entry_records_[cut.get()], cut->span_);
        INTERNAL_CHECK(
            entry_tokens_.emplace(std::make_pair(site.loop_entry->loop.get(), source), token).second)
            << "Internal error: duplicate parent capture for a child entry";
      }
    }
    std::map<const Stmt*, StmtPtr> records, child_records, waits;
    for (const auto& site : sites) {
      if (site.guarded_capture && site.guarded_capture->inside_inline_child) {
        std::vector<StmtPtr> pair;
        AppendPair(site.pipe, site.guarded_capture->destination, pair, site.cut->span_);
        auto transfer = MakeResultlessIf(site.guarded_capture->condition,
                                         SeqStmts::Flatten(std::move(pair), site.cut->span_), std::nullopt,
                                         site.cut->span_);
        INTERNAL_CHECK(child_records.emplace(site.cut.get(), std::move(transfer)).second);
      }
      if (!site.precise_capture) continue;
      const auto& [consumer, destination, inside_inline_child] = *site.precise_capture;
      std::vector<StmtPtr> commands;
      const auto token = Record(site.pipe, commands, site.cut->span_);
      Wait(token, destination, commands, consumer->span_);
      auto& inventory = inside_inline_child ? child_records : records;
      INTERNAL_CHECK(inventory.emplace(site.cut.get(), commands.front()).second)
          << "Internal error: a precise prefix shares a capture cut";
      INTERNAL_CHECK(waits.emplace(consumer.get(), commands.back()).second)
          << "Internal error: a precise prefix shares a consumer cut";
    }
    for (const auto& site : sites) {
      if ((site.precise_capture && site.precise_capture->inside_inline_child) ||
          (site.guarded_capture && site.guarded_capture->inside_inline_child)) {
        continue;
      }
      const auto destination = site.pipe;
      const auto exit = use_retained_reader_exits ? site.retained_reader_exit : std::nullopt;
      StmtPtr exit_wait;
      if (exit) {
        const auto child = exit->child.get();
        auto [recipe, inserted] = recipes.try_emplace(child);
        if (inserted) {
          const auto& entry = *eventful.at(child);
          recipe->second = entry.eventful->FreshLogicalRecipe(names_, entry.first_visit);
        }
        auto loop = As<ForStmt>(recipe->second);
        if (const auto seq = As<SeqStmts>(recipe->second); seq && !seq->stmts_.empty()) {
          loop = As<ForStmt>(seq->stmts_.back());
        }
        INTERNAL_CHECK(loop && exit->result < loop->return_vars_.size())
            << "Internal error: a retained reader export has no corresponding fresh completion result";
        std::vector<StmtPtr> commands;
        Wait(loop->return_vars_[exit->result], destination, commands, site.cut->span_);
        exit_wait = commands.front();
      }
      std::vector<std::pair<PipeType, PipeType>> services;
      for (const auto source : site.source_pipes) {
        if (use_reader_boundary && site.cut == reader_boundary.overwrite && source == reader_boundary.source) {
          continue;
        }
        if (exit && source == exit->source) continue;
        if (site.loop_entry && IsPhaseOnly(*site.loop_entry, source)) continue;
        services.emplace_back(source, destination);
      }
      if (restored_local_services.count(site.cut.get())) {
        const auto local = std::make_pair(destination, destination);
        services.insert(std::lower_bound(services.begin(), services.end(), local), local);
      }
      const auto phased = site.loop_entry ? PrepareLoopEntry(*site.loop_entry, destination) : nullptr;
      const auto post = site.post_destination
                            ? std::make_optional(std::make_pair(destination, *site.post_destination))
                            : std::nullopt;
      const auto record = records.find(site.cut.get());
      const auto wait = waits.find(site.cut.get());
      StmtPtr capture = record == records.end() ? nullptr : record->second;
      if (site.guarded_capture) {
        std::vector<StmtPtr> commands;
        const auto& span = site.cut->span_;
        AppendPair(site.pipe, site.guarded_capture->destination, commands, span);
        const auto guarded =
            MakeResultlessIf(site.guarded_capture->condition, SeqStmts::Flatten(std::move(commands), span),
                             std::nullopt, span);
        capture = capture ? SeqStmts::Flatten({capture, guarded}, span) : StmtPtr(guarded);
      }
      Wrap(site.cut, services, nullptr, post, phased, capture, wait == waits.end() ? exit_wait : wait->second,
           site.guarded_services);
    }
    for (const auto& entry : analysis.ChildEntries()) {
      if (entry.inline_subblock) {
        const auto& block = *entry.inline_subblock;
        const auto first_stmt = entry.window_seq->stmts_[entry.window_begin];
        std::vector<StmtPtr> statements;
        for (const auto& [source, destination] : entry.services) {
          if (auto capture = waits.find(first_stmt.get()); capture != waits.end()) {
            INTERNAL_CHECK(entry.services.size() == 1)
                << "Internal error: an earlier child capture must identify its entry service";
            statements.push_back(capture->second);
            waits.erase(capture);
            continue;
          }
          if (use_consumer_prefixes && entry.guarded_entry_service &&
              entry.guarded_entry_service->direction == std::make_pair(source, destination)) {
            std::vector<StmtPtr> pair;
            const auto& span = first_stmt->span_;
            AppendPair(source, destination, pair, span);
            statements.push_back(MakeResultlessIf(entry.guarded_entry_service->condition,
                                                  SeqStmts::Flatten(std::move(pair), span), std::nullopt,
                                                  span));
          } else {
            AppendPair(source, destination, statements, first_stmt->span_);
          }
        }
        const auto recipe = As<SeqStmts>(block.spliced_seq);
        INTERNAL_CHECK(recipe) << "Internal error: inline child requires a straight-line recipe";
        FreshChildTokens fresh(names_);
        for (const auto& statement : recipe->stmts_) {
          if (const auto record = child_records.find(statement.get()); record != child_records.end()) {
            statements.push_back(record->second);
            child_records.erase(record);
          }
          statements.push_back(fresh.VisitStmt(statement));
        }
        CHECK(replacements_
                  .emplace(first_stmt.get(),
                           std::make_shared<SeqStmts>(std::move(statements), first_stmt->span_))
                  .second)
            << "Conservative prefix entries require distinct original static cuts";
        for (size_t k = entry.window_begin + 1; k < entry.window_end; ++k) {
          const auto& drop = entry.window_seq->stmts_[k];
          CHECK(replacements_
                    .emplace(drop.get(), std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, drop->span_))
                    .second)
              << "Conservative prefix sub-block statements require distinct original cuts";
        }
        continue;
      }

      const auto reused = recipes.find(entry.scope.get());
      auto recipe = reused != recipes.end() ? reused->second
                    : entry.eventful        ? entry.eventful->FreshLogicalRecipe(names_, entry.first_visit)
                                            : StmtPtr(entry.scope);
      if (entry.IsSubblockSlice()) {
        const auto first_stmt = entry.window_seq->stmts_[entry.window_begin];
        Wrap(first_stmt, entry.services, recipe);
        for (size_t k = entry.window_begin + 1; k < entry.window_end; ++k) {
          const auto& drop = entry.window_seq->stmts_[k];
          CHECK(replacements_
                    .emplace(drop.get(), std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, drop->span_))
                    .second)
              << "Conservative prefix sub-block statements require distinct original cuts";
        }
      } else {
        Wrap(entry.scope, entry.services, recipe);
      }
    }
    INTERNAL_CHECK(child_records.empty()) << "Internal error: capture has no original inline child cut";
  }
  StmtPtr VisitStmt(const StmtPtr& statement) override {
    if (auto replacement = replacements_.find(statement.get()); replacement != replacements_.end())
      return replacement->second;
    return IRMutator::VisitStmt(statement);
  }

 protected:
  // Compound-statement mutators dispatch direct arm/body statements through
  // StmtFunctor. Handle leaves here as well as through generic VisitStmt, so a
  // one-operation If arm receives exactly the same services as a Seq body.
  StmtPtr VisitStmt_(const EvalStmtPtr& statement) override {
    const auto replacement = replacements_.find(statement.get());
    return replacement == replacements_.end() ? StmtPtr(statement) : replacement->second;
  }
  StmtPtr VisitStmt_(const AssignStmtPtr& statement) override {
    const auto replacement = replacements_.find(statement.get());
    return replacement == replacements_.end() ? StmtPtr(statement) : replacement->second;
  }
  StmtPtr VisitStmt_(const ForStmtPtr& loop) override {
    const auto replacement = replacements_.find(loop.get());
    if (replacement != replacements_.end()) return replacement->second;
    auto lowered = IRMutator::VisitStmt_(loop);
    const auto entry = entries_.find(loop.get());
    return entry == entries_.end() ? lowered : SeqStmts::Flatten({entry->second, lowered}, loop->span_);
  }
  StmtPtr VisitStmt_(const SeqStmtsPtr& sequence) override {
    return RewriteSyncSequence(sequence, [this](const StmtPtr& statement) { return VisitStmt(statement); });
  }
  ExprPtr VisitExpr(const ExprPtr& expression) override { return expression; }

 private:
  SyncTokenNames names_;
  std::map<const Stmt*, StmtPtr> replacements_;
  std::map<const ForStmt*, StmtPtr> entries_;
  std::unordered_map<const Stmt*, std::vector<StmtPtr>> release_records_;
  std::map<std::pair<const Stmt*, PipeType>, VarPtr> release_waits_;
  std::unordered_map<const Stmt*, std::vector<StmtPtr>> entry_records_;
  std::map<std::pair<const ForStmt*, PipeType>, VarPtr> entry_tokens_;
  static bool IsPhaseOnly(const ConservativeLoopEntryServices& phase, PipeType source) {
    return std::binary_search(phase.entry_only.begin(), phase.entry_only.end(), source) ||
           std::binary_search(phase.backedge_only.begin(), phase.backedge_only.end(), source);
  }
  StmtPtr PrepareLoopEntry(const ConservativeLoopEntryServices& phase, PipeType destination) {
    const auto& loop = phase.loop;
    const auto& span = loop->span_;
    auto pairs = [&](const std::vector<PipeType>& sources) -> StmtPtr {
      std::vector<StmtPtr> statements;
      for (const auto source : sources) AppendPair(source, destination, statements, span);
      return std::make_shared<SeqStmts>(std::move(statements), span);
    };
    std::vector<StmtPtr> entry_commands;
    for (const auto source : phase.entry_only) {
      const auto token = entry_tokens_.find({loop.get(), source});
      if (token == entry_tokens_.end()) {
        AppendPair(source, destination, entry_commands, span);
      } else {
        INTERNAL_CHECK(!phase.guard_nonempty)
            << "Internal error: unguarded parent capture for a skipped loop";
        Wait(token->second, destination, entry_commands, span);
      }
    }
    StmtPtr entry = std::make_shared<SeqStmts>(std::move(entry_commands), span);
    if (phase.guard_nonempty) {
      entry = MakeResultlessIf(MakeLt(loop->start_, loop->stop_, span), entry, std::nullopt, span);
    }
    if (!phase.entry_only.empty()) {
      INTERNAL_CHECK(entries_.emplace(loop.get(), std::move(entry)).second)
          << "Internal error: multiple entry plans for one loop";
    }
    if (phase.backedge_only.empty()) return nullptr;
    return MakeResultlessIf(MakeNe(loop->loop_var_, loop->start_, span), pairs(phase.backedge_only),
                            std::nullopt, span);
  }

  void Wrap(const StmtPtr& cut, const std::vector<std::pair<PipeType, PipeType>>& services,
            StmtPtr retained = nullptr, std::optional<std::pair<PipeType, PipeType>> post = std::nullopt,
            StmtPtr phased = nullptr, StmtPtr record = nullptr, StmtPtr wait = nullptr,
            const std::vector<ConservativeGuardedService>& guarded = {}) {
    std::vector<StmtPtr> statements;
    if (const auto records = entry_records_.find(cut.get()); records != entry_records_.end()) {
      statements.insert(statements.end(), records->second.begin(), records->second.end());
    }
    if (const auto recipe = As<SeqStmts>(retained)) {
      CHECK(!recipe->stmts_.empty()) << "Eventful child recipe has no whole invocation";
      statements.insert(statements.end(), recipe->stmts_.begin(), recipe->stmts_.end() - 1);
      retained = recipe->stmts_.back();
    }
    if (wait) statements.push_back(std::move(wait));
    for (const auto& [source, destination] : services) {
      const auto release = release_waits_.find({cut.get(), source});
      if (release != release_waits_.end()) {
        Wait(release->second, destination, statements, cut->span_);
      } else {
        const auto service = std::find_if(guarded.begin(), guarded.end(), [&](const auto& guarded_service) {
          return guarded_service.source == source;
        });
        if (service == guarded.end()) {
          AppendPair(source, destination, statements, cut->span_);
        } else {
          std::vector<StmtPtr> pair;
          AppendPair(source, destination, pair, cut->span_);
          statements.push_back(MakeResultlessIf(
              service->condition, SeqStmts::Flatten(std::move(pair), cut->span_), std::nullopt, cut->span_));
        }
      }
    }
    if (phased) statements.push_back(std::move(phased));
    if (record) statements.push_back(std::move(record));
    statements.push_back(retained ? std::move(retained) : cut);
    if (post) AppendPair(post->first, post->second, statements, cut->span_);
    if (const auto records = release_records_.find(cut.get()); records != release_records_.end()) {
      statements.insert(statements.end(), records->second.begin(), records->second.end());
    }
    CHECK(replacements_.emplace(cut.get(), std::make_shared<SeqStmts>(statements, cut->span_)).second)
        << "Conservative prefix entries require distinct original static cuts";
  }
  void AppendPair(PipeType source, PipeType destination, std::vector<StmtPtr>& output, const Span& span) {
    const auto forward = Record(source, output, span);
    Wait(forward, destination, output, span);
  }
  VarPtr Record(PipeType pipe, std::vector<StmtPtr>& output, const Span& span) {
    const auto operation =
        OpRegistry::GetInstance().Create("sync.record", {}, {{"pipe", static_cast<int>(pipe)}}, span);
    const auto variable =
        std::make_shared<Var>(names_.Next("sync_parent_completion_"), operation->GetType(), span);
    output.push_back(std::make_shared<AssignStmt>(variable, operation, span));
    return variable;
  }
  static void Wait(const VarPtr& token, PipeType destination, std::vector<StmtPtr>& output,
                   const Span& span) {
    const auto operation = OpRegistry::GetInstance().Create(
        "sync.wait", {token}, {{"dst_pipe", static_cast<int>(destination)}}, span);
    output.push_back(std::make_shared<EvalStmt>(operation, span));
  }
};
}  // namespace

StmtPtr EventfulSyncChild::FreshLogicalRecipe(SyncTokenNames& names, bool first_visit) const {
  auto recipe = FreshChildTokens(names).VisitStmt(LogicalRecipe());
  if (!first_visit) return recipe;
  // Freshening can unwrap a singleton sequence. Completed-token definitions,
  // when present, stay before the loop that owns the entry protocol.
  const auto sequence = As<SeqStmts>(recipe);
  INTERNAL_CHECK(!sequence || !sequence->stmts_.empty()) << "Missing retained child invocation";
  const auto loop = As<ForStmt>(sequence ? sequence->stmts_.back() : recipe);
  INTERNAL_CHECK(loop && loop->HasAttr(kClosedSyncChildAttr)) << "Missing retained child loop marker";
  auto marked = MutableCopy(loop);
  marked->attrs_.emplace_back(kClosedSyncChildFirstVisitAttr, true);
  if (!sequence) return marked;
  auto result = MutableCopy(sequence);
  result->stmts_.back() = std::move(marked);
  return result;
}

FunctionPtr TryExportLocalReaderBoundary(const ConservativeSyncAnalysis& analysis) {
  if (analysis.ReaderBoundary().status != RegionalReaderBoundary::Status::LastReader) {
    return nullptr;
  }
  return InsertConservativePrefixes(analysis, {}, false, true);
}

FunctionPtr InsertConservativePrefixes(const ConservativeSyncAnalysis& analysis,
                                       const std::vector<EarlierReaderRelease>& releases,
                                       bool use_consumer_prefixes, bool use_reader_boundary,
                                       bool use_retained_reader_exits) {
  auto result =
      Insert(analysis, releases, use_consumer_prefixes, use_reader_boundary, use_retained_reader_exits)
          .VisitFunction(analysis.Function());
  if (use_reader_boundary) {
    result = ExportRegionalReaderBoundary(result, analysis.ReaderBoundary());
    if (!result) {
      return nullptr;
    }
  }
  CheckLogicalSync(result);
  auto reported = std::make_shared<Function>(*result);
  if (use_retained_reader_exits) {
    reported->attrs_.emplace_back(kAttrAutosyncRetainedReaderExports, true);
  }
  reported->attrs_.emplace_back(kAttrAutosyncAnalysisPolicy, std::string(kConservativePrefixPolicy));
  reported->attrs_.emplace_back(kAttrAutosyncAccessPrecision, std::string("qualified_storage_enclosures"));
  reported->attrs_.emplace_back(kAttrAutosyncRealizationOrder, std::string("preserves_selected_token_order"));
  // Reporting only: the immutable analysis owns the actual mathematics and
  // original scopes. LowerSync never treats these counters as certificates.
  const auto& selection = analysis.ChildSelection();
  reported->attrs_.emplace_back(kAttrAutosyncChildAttemptCount, static_cast<int>(selection.attempts.size()));
  const auto retained_child_count = static_cast<int>(std::count_if(
      analysis.ChildEntries().begin(), analysis.ChildEntries().end(),
      [](const ConservativeSyncChildEntry& entry) { return !entry.inline_subblock.has_value(); }));
  reported->attrs_.emplace_back(kAttrAutosyncRetainedChildCount, retained_child_count);
  std::string refusals;
  for (const auto& attempt : selection.attempts) {
    if (attempt.child) continue;
    if (!refusals.empty()) refusals += "\n";
    refusals += attempt.scope->loop_var_->name_hint_ + ": " + EventfulSyncChildStageName(attempt.stage) +
                ": " + attempt.reason;
  }
  if (!refusals.empty()) {
    reported->attrs_.emplace_back(kAttrAutosyncChildRefusals, refusals);
  }
  return reported;
}
}  // namespace pypto::ir::sync
