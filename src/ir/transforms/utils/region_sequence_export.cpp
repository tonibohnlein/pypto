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

#include "src/ir/transforms/utils/region_sequence_export.h"

#include <algorithm>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/verifier/sync.h"
#include "src/ir/transforms/utils/exact_finite_vec_sync.h"
#include "src/ir/transforms/utils/retained_sync_child.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"
#include "src/ir/transforms/utils/sync_token_names.h"

namespace pypto::ir::sync {
namespace {
constexpr size_t kMaxServiceGuardWork = 1024;

class Export : public SyncStatementMutator {
 public:
  Export(const FunctionPtr& owner, const EventfulSyncChild& compact, const ExactFiniteVecSync& tail,
         const RegionSequenceServices& services)
      : names_(owner), compact_(compact), tail_(tail), services_(services) {}

  StmtPtr Run(const StmtPtr& body) {
    auto result = VisitStmt(body);
    CHECK(inserted_child_ && inserted_cuts_.size() == services_.size())
        << "Region sequence recipe does not cover all original cuts";
    return result;
  }

  StmtPtr VisitStmt(const StmtPtr& statement) override {
    if (statement == compact_.Scope()) {
      CHECK(!inserted_child_) << "Region sequence repeats its compact child at multiple lexical cuts";
      inserted_child_ = true;
      // The regular prefix is the first and only retained child in this invocation.
      return compact_.FreshLogicalRecipe(names_, /*first_visit=*/true);
    }
    const auto cut = services_.find(statement.get());
    if (cut == services_.end()) return SyncStatementMutator::VisitStmt(statement);
    CHECK(inserted_cuts_.insert(statement.get()).second)
        << "Region sequence reuses a finite service cut at multiple lexical positions";
    const auto& recipe = cut->second;
    const auto& span = statement->span_;
    std::set<PipeType> sources;
    for (const auto& [coordinates, visits] : recipe.visits) {
      for (const auto& [source, active] : visits.sources) {
        sources.insert(source);
      }
    }
    std::vector<StmtPtr> commands;
    // Capture the destination's own prefix before importing another pipe's
    // completion. This is the same local-first ordering as finite-Vec export.
    if (sources.erase(recipe.destination)) {
      Emit(recipe, recipe.destination, span, commands);
    }
    for (const auto source : sources) {
      Emit(recipe, source, span, commands);
    }
    if (commands.empty()) {
      return statement;
    }
    commands.push_back(statement);
    return std::make_shared<SeqStmts>(std::move(commands), span);
  }

 private:
  SyncTokenNames names_;
  const EventfulSyncChild& compact_;
  const ExactFiniteVecSync& tail_;
  const RegionSequenceServices& services_;
  bool inserted_child_ = false;
  std::set<const Stmt*> inserted_cuts_;
  size_t guard_budget_ = kMaxServiceGuardWork;

  void Append(PipeType source, PipeType destination, const Span& span, const ExprPtr& guard,
              std::vector<StmtPtr>& output) {
    const auto& ops = OpRegistry::GetInstance();
    const auto record = ops.Create("sync.record", {}, {{"pipe", static_cast<int>(source)}}, span);
    const auto token = std::make_shared<Var>(names_.Next(), record->GetType(), span);
    const auto wait = ops.Create("sync.wait", {token}, {{"dst_pipe", static_cast<int>(destination)}}, span);
    std::vector<StmtPtr> commands{std::make_shared<AssignStmt>(token, record, span),
                                  std::make_shared<EvalStmt>(wait, span)};
    if (guard) {
      output.push_back(std::make_shared<IfStmt>(guard, SeqStmts::Flatten(commands, span), std::nullopt,
                                                std::vector<VarPtr>{}, span));
    } else {
      output.insert(output.end(), commands.begin(), commands.end());
    }
  }

  void Emit(const RegionSequenceCutServices& cut, PipeType source, const Span& span,
            std::vector<StmtPtr>& output) {
    const bool uniform = std::all_of(cut.visits.begin(), cut.visits.end(), [&](const auto& group) {
      const auto selected = group.second.sources.find(source);
      return selected != group.second.sources.end() && selected->second == group.second.active;
    });
    if (uniform) {
      Append(source, cut.destination, span, nullptr, output);
      return;
    }
    const auto blocks = tail_.block ? *tail_.block_bounds : std::pair<int64_t, int64_t>{0, 0};
    const auto loop = cut.frames.empty() ? nullptr : cut.frames.back();
    for (const auto& [enclosing, group] : cut.visits) {
      const auto selected = group.sources.find(source);
      if (selected == group.sources.end()) {
        continue;
      }
      auto guard = FiniteVecActivationGuard(tail_.block, blocks, tail_.predicates, loop, selected->second,
                                            group.active, span, guard_budget_);
      if (cut.visits.size() > 1) {
        // The inner guard only describes this enclosing tuple. Conjoin the
        // original outer coordinates so another visit cannot run its commands.
        CHECK(enclosing.size() <= guard_budget_) << "Region sequence service guard exceeds its work budget";
        guard_budget_ -= enclosing.size();
        for (size_t i = 0; i < enclosing.size(); ++i) {
          const auto& frame = cut.frames[i];
          const auto at = std::make_shared<Eq>(
              frame->loop_var_, FiniteVecVisitCoordinate(frame, enclosing[i], span), DataType::BOOL, span);
          guard = guard ? std::make_shared<And>(at, guard, DataType::BOOL, span) : ExprPtr(at);
        }
      }
      Append(source, cut.destination, span, guard, output);
    }
  }
};
}  // namespace

FunctionPtr ExportRegionSequence(const FunctionPtr& owner,
                                 const std::shared_ptr<const EventfulSyncChild>& compact,
                                 const ExactFiniteVecSync& tail, const RegionSequenceServices& services) {
  CHECK(compact && compact->Owner() == owner && !compact->IsSubblock())
      << "Region sequence requires a compact loop bound to its original owner";
  auto logical = MutableCopy(owner);
  logical->body_ = Export(owner, *compact, tail, services).Run(owner->body_);
  logical->attrs_.emplace_back(kAttrAutosyncAnalysisPolicy, std::string(kRegionSequencePolicy));
  logical->attrs_.emplace_back(kAttrAutosyncRegionProviders, std::string("compact,finite_vec"));
  logical->attrs_.emplace_back(kAttrAutosyncAccessPrecision, std::string("exact_local_demands"));
  logical->attrs_.emplace_back(kAttrAutosyncRealizationOrder, std::string("preserves_selected_token_order"));
  CheckLogicalSync(logical);
  RequireFiniteVecGuardScope(logical);
  return logical;
}
}  // namespace pypto::ir::sync
