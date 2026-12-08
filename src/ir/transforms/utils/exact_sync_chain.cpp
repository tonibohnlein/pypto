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

#include "src/ir/transforms/utils/exact_sync_chain.h"

#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <tuple>
#include <utility>

#include "pypto/core/logging.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/buffer_runtime_valid_analysis.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "src/ir/transforms/utils/staged_sync_plan.h"
#include "src/ir/transforms/utils/sync_control_flow.h"
#include "src/ir/transforms/utils/sync_footprint_resolver.h"
#include "src/ir/transforms/utils/sync_region_import.h"
#include "src/ir/transforms/utils/sync_scalar_readiness.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"
#include "src/ir/transforms/utils/sync_token_names.h"

namespace pypto::ir::sync {
namespace {

std::vector<StmtPtr> Statements(const StmtPtr& body) {
  if (const auto seq = As<SeqStmts>(body)) {
    return seq->stmts_;
  }
  return {body};
}

bool IsIndex(const ExprPtr& expression) {
  const auto type = As<ScalarType>(expression->GetType());
  return type && type->dtype_ == DataType::INDEX;
}

ForStmtPtr FindOnlyPayloadLoop(const FunctionPtr& owner) {
  CHECK(owner && owner->func_type_ == FunctionType::AIV) << "Exact local chain requires one AIV owner";
  ForStmtPtr loop;
  auto statements = Statements(owner->body_);
  if (!statements.empty()) {
    if (const auto terminal = As<ReturnStmt>(statements.back())) {
      for (const auto& value : terminal->value_) {
        CheckSyncScalarReadiness(value, [](const VarPtr&) { return true; });
      }
      statements.pop_back();
    }
  }
  for (const auto& statement : statements) {
    if (!loop && As<AssignStmt>(statement)) {
      continue;
    }
    CHECK(!loop && As<ForStmt>(statement))
        << "Exact local chain requires one source loop after its definitions";
    loop = As<ForStmt>(statement);
  }
  CHECK(loop && As<ConstInt>(loop->start_) && As<ConstInt>(loop->stop_) && As<ConstInt>(loop->step_))
      << "Exact local chain requires a constant counted loop";
  const auto start = As<ConstInt>(loop->start_)->value_, stop = As<ConstInt>(loop->stop_)->value_;
  const auto step = As<ConstInt>(loop->step_)->value_;
  CHECK(loop->kind_ == ForKind::Sequential && loop->iter_args_.empty() && loop->return_vars_.empty() &&
        IsIndex(loop->loop_var_) && IsIndex(loop->start_) && IsIndex(loop->stop_) && IsIndex(loop->step_) &&
        start >= 0 && step > 0)
      << "Exact local chain requires a forward coordinate-only INDEX loop";
  if (stop > start) {
    const auto visits = 1 + (__int128(stop) - start - 1) / step;
    CHECK(start + visits * step <= std::numeric_limits<int64_t>::max())
        << "Exact local chain requires a nonoverflowing original induction";
  }
  return loop;
}

// Admit an original comparison of the induction value against an invariant
// expression. Strict/non-strict and both operand orientations have the same
// suffix property. The expression itself retains its original machine type.
std::pair<ExprPtr, bool> QualifySuffix(const FunctionPtr& owner, const ForStmtPtr& loop,
                                       const IfStmtPtr& activation) {
  CHECK(activation->return_vars_.empty() && !activation->HasElse())
      << "Exact local chain activation requires an empty inactive arm";
  const auto condition = activation->condition_;
  const auto binary = As<BinaryExpr>(condition);
  const bool strict = As<Lt>(condition) || As<Gt>(condition);
  ExprPtr threshold;
  if ((As<Le>(condition) || As<Lt>(condition)) && binary->right_ == loop->loop_var_) {
    threshold = binary->left_;
  } else if ((As<Ge>(condition) || As<Gt>(condition)) && binary->left_ == loop->loop_var_) {
    threshold = binary->right_;
  }
  CHECK(threshold && IsIndex(threshold))
      << "Exact local chain activation must be an increasing suffix of the original loop";
  std::set<const Var*> parameters;
  for (const auto& parameter : owner->params_) {
    if (As<ScalarType>(parameter->GetType())) {
      parameters.insert(parameter.get());
    }
  }
  CheckSyncScalarReadiness(threshold,
                           [&](const VarPtr& variable) { return parameters.count(variable.get()); });
  return {threshold, strict};
}

ExprPtr HistoryGuard(const ForStmtPtr& loop, const ExprPtr& threshold, bool strict, const Span& span) {
  const auto has_previous = std::make_shared<Gt>(loop->loop_var_, loop->start_, DataType::BOOL, span);
  if (!threshold) {
    return has_previous;
  }
  // INDEX is signed. Even at startup the subtraction stays in range because
  // the induction is nonnegative and the positive step is an INDEX constant.
  const auto previous = std::make_shared<Sub>(loop->loop_var_, loop->step_, DataType::INDEX, span);
  ExprPtr active;
  if (strict) {
    active = std::make_shared<Lt>(threshold, previous, DataType::BOOL, span);
  } else {
    active = std::make_shared<Le>(threshold, previous, DataType::BOOL, span);
  }
  return std::make_shared<And>(has_previous, active, DataType::BOOL, span);
}

std::vector<EvalStmtPtr> CollectPayloads(const ControlFlowBodyPtr& body) {
  std::vector<EvalStmtPtr> payloads;
  std::set<const Call*> calls;
  for (const auto& statement : body->stmts_->stmts_) {
    if (As<AssignStmt>(statement)) {
      continue;
    }
    const auto evaluation = As<EvalStmt>(statement);
    const auto call = evaluation ? As<Call>(evaluation->expr_) : nullptr;
    CHECK(call && calls.insert(call.get()).second)
        << "Exact local chain requires uniquely anchored straight-line payloads";
    payloads.push_back(evaluation);
  }
  CHECK(!payloads.empty()) << "Exact local chain requires at least one payload";
  return payloads;
}

const SyncAccess& ChainAccess(const CompactSyncInput& input, const SyncSite& site) {
  CHECK(site.accesses.size() == 1) << "Exact local chain needs one exact local window per payload";
  const auto& access = site.accesses.front();
  const auto& storage = input.storage.at(access.storage);
  CHECK(storage.space == MemorySpace::Vec && storage.byte_coordinates && storage.slot_count == 1 &&
        access.physical_interval && !access.coordinate_frame && !access.slot_coordinate_frame)
      << "Exact local chain requires a stationary exact Vec byte window";
  return access;
}

ExactSyncChainDemand DemandFor(const CompactSyncInput& input, const std::vector<EvalStmtPtr>& payloads,
                               size_t source, size_t target, int64_t distance) {
  const auto& sites = input.segments.front().sites;
  const auto& a = ChainAccess(input, sites.at(source));
  const auto& b = ChainAccess(input, sites.at(target));
  const auto begin = std::max(a.physical_interval->first, b.physical_interval->first);
  const auto end = std::min(a.physical_interval->second, b.physical_interval->second);
  CHECK(a.storage == b.storage && (a.write || b.write) && begin < end)
      << "Consecutive payloads do not have a mandatory local storage conflict";
  CHECK(sites[source].pipe != sites[target].pipe)
      << "Exact local chain requires a cross-pipe native demand at every cut";
  return {payloads.at(source), payloads.at(target), sites[source].pipe, sites[target].pipe, distance,
          {begin, end}};
}

class InsertPairs : public SyncStatementMutator {
 public:
  InsertPairs(const ExactSyncChain& analysis, ExprPtr threshold, bool strict)
      : analysis_(analysis), threshold_(std::move(threshold)), strict_(strict), names_(analysis.Owner()) {
    for (const auto& demand : analysis.Demands()) {
      incoming_.emplace(demand.target.get(), &demand);
    }
  }

 protected:
  StmtPtr VisitStmt_(const EvalStmtPtr& payload) override {
    const auto incoming = incoming_.find(payload.get());
    if (incoming == incoming_.end()) {
      return payload;
    }
    const auto& demand = *incoming->second;
    const auto& span = payload->span_;
    // In this certificate the source is the immediately preceding payload.
    // Its pipe prefix at the target cut cannot include any newer payload.
    auto& registry = OpRegistry::GetInstance();
    auto type = std::make_shared<SyncTokenType>(demand.source_pipe);
    auto token = std::make_shared<Var>(names_.Next(), type, span);
    const auto record =
        registry.Create("sync.record", {}, {{"pipe", static_cast<int>(demand.source_pipe)}}, span);
    const auto wait =
        registry.Create("sync.wait", {token}, {{"dst_pipe", static_cast<int>(demand.target_pipe)}}, span);
    StmtPtr pair = SeqStmts::Flatten(
        {std::make_shared<AssignStmt>(token, record, span), std::make_shared<EvalStmt>(wait, span)}, span);
    if (demand.distance != 0) {
      pair = GuardBackedge(pair, span);
    }
    return SeqStmts::Flatten({pair, payload}, span);
  }

 private:
  const ExactSyncChain& analysis_;
  ExprPtr threshold_;
  bool strict_;
  SyncTokenNames names_;
  std::map<const Stmt*, const ExactSyncChainDemand*> incoming_;

  StmtPtr GuardBackedge(StmtPtr pair, const Span& span) const {
    auto condition = HistoryGuard(analysis_.Loop(), threshold_, strict_, span);
    return MakeResultlessIf(condition, pair, std::nullopt, span);
  }
};

// The dynamic handoff stream is one suffix of a repeated pipe cycle. The
// first active visit omits only the leading history pair. Every later active
// visit takes that pair. A consuming wait is issued on the next publisher's
// pipe, so it completes before that publication. Along the pipe cycle this
// gives consumption-before-republication for every static pair on its bank.
class ChainTokenRecurrence {
 public:
  ChainTokenRecurrence(const FunctionPtr& owner, const ForStmtPtr& loop,
                       const std::vector<ExactSyncChainTokenPair>& pairs) {
    fixed_variables_.insert(loop->loop_var_.get());
    for (const auto& parameter : owner->params_) {
      fixed_variables_.insert(parameter.get());
    }
    for (const auto& pair : pairs) {
      pairs_.emplace(pair.record, &pair);
    }
  }

  bool Prove(const ControlFlowBodyPtr& active_body, const ExprPtr& expected_history) {
    const auto statements = active_body->stmts_->stmts_;
    bool has_history = false;
    for (size_t i = 0; i < statements.size(); ++i) {
      const auto& statement = statements[i];
      if (const auto branch = As<IfStmt>(statement)) {
        if (has_history || first_source_ || !MatchHistory(branch, expected_history)) {
          return false;
        }
        has_history = true;
      } else if (pairs_.count(statement.get())) {
        if (i + 1 == statements.size() || !MatchPair(statement, statements[i + 1])) {
          return false;
        }
        ++i;
      } else if (!IsStraightLine(statement)) {
        return false;
      }
    }
    return has_history && seen_.size() == pairs_.size() && first_source_ &&
           last_destination_ == first_source_;
  }

 private:
  std::set<const Var*> fixed_variables_;
  std::map<const Stmt*, const ExactSyncChainTokenPair*> pairs_;
  std::set<const Stmt*> seen_;
  std::optional<PipeType> first_source_, last_destination_;

  bool IsStraightLine(const StmtPtr& statement) const {
    if (const auto assignment = As<AssignStmt>(statement)) {
      return !fixed_variables_.count(assignment->var_.get());
    }
    return static_cast<bool>(As<EvalStmt>(statement));
  }

  bool MatchPair(const StmtPtr& record, const StmtPtr& wait) {
    const auto it = pairs_.find(record.get());
    if (it == pairs_.end() || it->second->wait != wait.get() || !seen_.insert(record.get()).second) {
      return false;
    }
    const auto& pair = *it->second;
    if (last_destination_ && *last_destination_ != pair.source) {
      return false;
    }
    if (!first_source_) {
      first_source_ = pair.source;
    }
    last_destination_ = pair.destination;
    return true;
  }

  bool MatchHistory(const IfStmtPtr& branch, const ExprPtr& expected) {
    if (!branch->return_vars_.empty() || branch->HasElse() ||
        !structural_equal(branch->condition_, expected)) {
      return false;
    }
    const auto body = branch->then_body_->stmts_->stmts_;
    return body.size() == 2 && MatchPair(body[0], body[1]);
  }
};

}  // namespace

ExactSyncChain AnalyzeExactSyncChain(const FunctionPtr& function, const std::string& target,
                                     const SyncRegionImport* shared_import) {
  ExactSyncChain analysis;
  analysis.owner_ = function;
  analysis.loop_ = FindOnlyPayloadLoop(function);
  auto active_body = analysis.loop_->body_;
  const auto body = active_body->stmts_->stmts_;
  if (body.size() == 1) {
    analysis.activation_ = As<IfStmt>(body.front());
  }
  if (analysis.activation_) {
    auto [threshold, strict] = QualifySuffix(function, analysis.loop_, analysis.activation_);
    analysis.threshold_ = std::move(threshold);
    analysis.strict_ = strict;
    active_body = analysis.activation_->then_body_;
  }
  const auto payloads = CollectPayloads(active_body);
  if (shared_import && shared_import->MatchesBounds(function, target, {}, std::nullopt)) {
    shared_import->RequireScalarLayout();
    shared_import->RequireRuntimeValid();
  } else {
    RequireBufferSyncScalarLayout(function);
    RequireBufferRuntimeValid(function);
  }
  const auto effects = ImportExactSyncChainLocalEffects(function, target, analysis.loop_,
                                                        active_body->stmts_, shared_import);
  const auto& segment = effects.segments.front();
  INTERNAL_CHECK(segment.sites.size() == payloads.size()) << "Qualified chain lost an original payload";
  CHECK(segment.count > 1) << "Exact local chain requires repeated source visits";
  // Every adjacent pair is mandatory, so all earlier-to-later completion
  // requirements follow transitively for every valid external address or
  // alias. No adjacent pair itself has an intervening payload to imply it.
  analysis.demands_.push_back(DemandFor(effects, payloads, payloads.size() - 1, 0, 1));
  for (size_t i = 1; i < payloads.size(); ++i) {
    analysis.demands_.push_back(DemandFor(effects, payloads, i - 1, i, 0));
  }
  return analysis;
}

FunctionPtr RealizeExactSyncChain(const ExactSyncChain& analysis) {
  auto result = MutableCopy(
      InsertPairs(analysis, analysis.threshold_, analysis.strict_).VisitFunction(analysis.Owner()));
  // Persist syntactic routing through serialization. Physical lowering still
  // qualifies the actual matched token uses and native resource contract.
  result->attrs_.emplace_back(kAttrAutosyncAnalysisPolicy, std::string(kExactLocalChainPolicy));
  return result;
}

bool ProveExactSyncChainTokenRecurrence(const FunctionPtr& owner,
                                        const std::vector<ExactSyncChainTokenPair>& pairs) {
  if (pairs.size() < 2) {
    return false;
  }
  try {
    const auto loop = FindOnlyPayloadLoop(owner);
    auto active_body = loop->body_;
    const auto statements = active_body->stmts_->stmts_;
    ExprPtr threshold;
    bool strict = false;
    if (statements.size() == 1) {
      if (const auto activation = As<IfStmt>(statements.front())) {
        std::tie(threshold, strict) = QualifySuffix(owner, loop, activation);
        active_body = activation->then_body_;
      }
    }
    const auto history = HistoryGuard(loop, threshold, strict, loop->span_);
    return ChainTokenRecurrence(owner, loop, pairs).Prove(active_body, history);
  } catch (const pypto::ValueError&) {
    return false;
  }
}

}  // namespace pypto::ir::sync
