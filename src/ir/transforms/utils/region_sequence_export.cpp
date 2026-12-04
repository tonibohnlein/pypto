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

#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/verifier/sync.h"
#include "src/ir/transforms/utils/retained_sync_child.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"
#include "src/ir/transforms/utils/sync_token_names.h"

namespace pypto::ir::sync {
namespace {
class Export : public SyncStatementMutator {
 public:
  Export(const FunctionPtr& owner, const EventfulSyncChild& compact, const RegionSequenceServices& services)
      : names_(owner), compact_(compact), services_(services) {}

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
    const auto& [destination, sources] = cut->second;
    const auto& span = statement->span_;
    std::vector<StmtPtr> commands;
    const auto append = [&](PipeType source) {
      auto& ops = OpRegistry::GetInstance();
      const auto record = ops.Create("sync.record", {}, {{"pipe", static_cast<int>(source)}}, span);
      const auto token = std::make_shared<Var>(names_.Next(), record->GetType(), span);
      commands.push_back(std::make_shared<AssignStmt>(token, record, span));
      const auto wait = ops.Create("sync.wait", {token}, {{"dst_pipe", static_cast<int>(destination)}}, span);
      commands.push_back(std::make_shared<EvalStmt>(wait, span));
    };
    // Capture the destination's own prefix before importing another pipe's
    // completion. This is the same local-first ordering as finite-Vec export.
    if (sources.count(destination)) append(destination);
    for (const auto source : sources) {
      if (source != destination) append(source);
    }
    commands.push_back(statement);
    return std::make_shared<SeqStmts>(std::move(commands), span);
  }

 private:
  SyncTokenNames names_;
  const EventfulSyncChild& compact_;
  const RegionSequenceServices& services_;
  bool inserted_child_ = false;
  std::set<const Stmt*> inserted_cuts_;
};
}  // namespace

FunctionPtr ExportRegionSequence(const FunctionPtr& owner,
                                 const std::shared_ptr<const EventfulSyncChild>& compact,
                                 const RegionSequenceServices& services) {
  CHECK(compact && compact->Owner() == owner && !compact->IsSubblock())
      << "Region sequence requires a compact loop bound to its original owner";
  auto logical = MutableCopy(owner);
  logical->body_ = Export(owner, *compact, services).Run(owner->body_);
  logical->attrs_.emplace_back(kAttrAutosyncAnalysisPolicy, std::string("regional_sequence"));
  logical->attrs_.emplace_back(kAttrAutosyncRegionProviders, std::string("compact,finite_vec"));
  logical->attrs_.emplace_back(kAttrAutosyncAccessPrecision, std::string("exact_local_demands"));
  logical->attrs_.emplace_back(kAttrAutosyncRealizationOrder, std::string("preserves_selected_token_order"));
  CheckLogicalSync(logical);
  return logical;
}
}  // namespace pypto::ir::sync
