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

#include "src/ir/transforms/utils/reader_sync_placement.h"

#include <algorithm>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <utility>

#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/core/logging.h"
#include "pypto/ir/arith/analyzer.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/serialization/serializer.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/verifier/sync.h"
#include "src/ir/transforms/utils/physical_sync_plan.h"
#include "src/ir/transforms/utils/sync_control_flow.h"
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"
#include "src/ir/transforms/utils/sync_transform_common.h"

namespace pypto::ir::sync {

void OriginalSyncCutInventory::VisitStmt(const StmtPtr& statement) {
  if (!ordinals_.emplace(statement.get(), cuts.size()).second) {
    ambiguous_.insert(statement.get());
  }
  cuts.push_back(statement.get());
  IRVisitor::VisitStmt(statement);
}

int32_t OriginalSyncCutInventory::Ordinal(const Stmt* statement) const {
  const auto id = ordinals_.find(statement);
  CHECK(id != ordinals_.end() && !ambiguous_.count(statement) &&
        id->second <= static_cast<size_t>(std::numeric_limits<int32_t>::max()))
      << "Closed-prefix plan requires an unambiguous original statement cut";
  return static_cast<int32_t>(id->second);
}

const Stmt* OriginalSyncCutInventory::At(int32_t ordinal) const {
  CHECK(ordinal >= 0 && static_cast<size_t>(ordinal) < cuts.size())
      << "Closed-prefix plan names an invalid original cut";
  const auto* cut = cuts[static_cast<size_t>(ordinal)];
  CHECK(!ambiguous_.count(cut)) << "Closed-prefix plan names an ambiguous original cut";
  return cut;
}

bool IsClosedPlanAttribute(const std::string& key) {
  return key == kClosedPlanTag || key == kClosedPlanTarget || key == kClosedPlanEvidence ||
         key == kClosedPlanCommands || key == kClosedPlanArms || key == kReaderPlanCuts ||
         key == kReaderPlanIds;
}

std::vector<int32_t> ReaderPlanCuts(const FunctionPtr& owner, const RegionalReaderProtocol* regional,
                                    const RetainedReaderProtocol* retained) {
  OriginalSyncCutInventory cuts;
  cuts.VisitStmt(owner->body_);
  const auto cut = [&](const StmtPtr& item) { return item ? cuts.Ordinal(item.get()) : int32_t{-1}; };
  if (regional) {
    return {cut(regional->last_reader_cut), cut(regional->alternate_reader_cut),
            cut(regional->incoming_reader_cut), cut(regional->overwrite)};
  }
  std::vector<int32_t> result;
  for (const auto& item : retained->transports) {
    result.insert(result.end(), {cut(item.loop), cut(item.reader), cut(item.wait)});
  }
  return result;
}

std::vector<uint8_t> SerializeReaderPlan(const FunctionPtr& original, const std::string& target,
                                         const ReaderPlanWire& wire) {
  CHECK(std::none_of(original->attrs_.begin(), original->attrs_.end(), [](const auto& attr) {
    return IsClosedPlanAttribute(attr.first);
  })) << "Original closed-prefix owner has plan-envelope attributes";
  auto envelope = MutableCopy(original);
  envelope->attrs_.emplace_back(kClosedPlanTag, 2);
  envelope->attrs_.emplace_back(kClosedPlanTarget, target);
  envelope->attrs_.emplace_back(kClosedPlanEvidence, wire.evidence);
  envelope->attrs_.emplace_back(kReaderPlanCuts, wire.cuts);
  envelope->attrs_.emplace_back(kReaderPlanIds, wire.ids);
  auto bytes = serialization::Serialize(envelope);
  CHECK(bytes.size() <= kClosedPlanBytes) << "Closed-prefix plan exceeds its serialization budget";
  return bytes;
}

ReaderPlanWire ReadReaderPlan(const FunctionPtr& envelope) {
  return {envelope->GetAttr<std::vector<int32_t>>(kReaderPlanCuts),
          envelope->GetAttr<std::vector<int32_t>>(kReaderPlanIds),
          envelope->GetAttr<std::string>(kClosedPlanEvidence)};
}

namespace {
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
        core_affinity::IsPipeBarrier(call)) {
      return;
    }
    if (!first) {
      first = statement;
    }
    found |= statement.get() == sought;
  }
};

}  // namespace

ReaderCut::ReaderCut(StmtPtr anchor) : original(std::move(anchor)), branch_(As<IfStmt>(original)) {
  if (branch_) {
    ReaderCutPayload scan;
    scan.VisitStmt(branch_);
    payload_ = std::move(scan.first);
  }
}

bool ReaderCut::Matches(const StmtPtr& candidate) const {
  if (candidate == original) {
    return true;
  }
  const auto join = branch_ ? As<IfStmt>(candidate) : nullptr;
  if (!join || join->condition_ != branch_->condition_ || !payload_) {
    return false;
  }
  ReaderCutPayload scan;
  scan.sought = payload_.get();
  scan.VisitStmt(join);
  return scan.found;
}

namespace {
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
bool HasRetainedReaderRearm(const std::vector<StmtPtr>& statements, size_t first, size_t end,
                            SyncDirection direction, bool physical) {
  // The destination FIFO executes this reverse SET after the parent wait.
  // The source FIFO then executes its consuming WAIT before the next child
  // can publish. Lexical host enqueue order alone cannot establish reuse.
  const auto [source, destination] = direction;
  for (size_t i = first + 1; i < end; ++i) {
    const auto set = transform_utils::GetCallFromStmt(statements[i - 1]);
    const auto wait = transform_utils::GetCallFromStmt(statements[i]);
    if (!physical) {
      const auto definition = As<AssignStmt>(statements[i - 1]);
      if (definition && IsOp(set, "sync.record") && RequireSyncPipeKwarg(set, "pipe") == destination &&
          IsOp(wait, "sync.wait") && wait->args_.size() == 1 && wait->args_.front() == definition->var_ &&
          RequireSyncPipeKwarg(wait, "dst_pipe") == source) {
        return true;
      }
      continue;
    }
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

namespace {
struct ReaderLanes {
  const FunctionPtr& owner;
  PhysicalSyncResources resources;
  const std::optional<std::vector<int>>& eligible;
  SyncNativeReservations& reservations;
  PhysicalSyncRealization& receipt;
  const std::vector<int32_t>* loaded;
  size_t cursor = 0;

  int Take(SyncDirection direction, const char* status, const char* scarcity, int reusable = -1) {
    // An eligible loaded bank can be shared only when the current lifetime
    // verifier identifies that exact earlier consumer and its reverse acquire.
    int id = reusable;
    if (loaded) {
      CHECK(cursor < loaded->size()) << "Reader placement has a missing directional event ID";
      id = (*loaded)[cursor++];
    }
    if (id < 0 || id != reusable) {
      const auto ids = SyncEligibleIds(owner, resources.target, direction, eligible, resources.reservations);
      if (loaded) {
        CHECK(resources.Allows(direction, id, ids))
            << "Reader placement uses an ineligible, reserved or overlapping directional event ID";
      } else {
        CHECK(!ids.empty()) << scarcity;
        id = ids.front();
      }
      resources.reservations[direction].insert(id);
      reservations[direction].insert(id);
      ++receipt.reserved_lanes;
    }
    receipt.allocation_attempts.push_back(
        {direction.first, direction.second, status, "Directional ID " + std::to_string(id)});
    return id;
  }
};

FunctionPtr MaterializeRegionalReader(const FunctionPtr& physical, const RegionalReaderPlacement& placement,
                                      const backend::LocalSyncExecutionContract& execution,
                                      PhysicalSyncRealization& result) {
  const auto& protocol = placement.protocol;
  if (protocol.reuse_proved) {
    CheckEmittedReaderAcquires(physical, protocol);
  }
  const auto core = physical->func_type_;
  const SyncDirection forward{protocol.source, protocol.destination};
  const SyncDirection reverse{protocol.destination, protocol.source};
  struct CommandAtCut {
    ReaderCut cut;
    ExprPtr guard;
    std::vector<replay::Step> script;
    bool before;
  };
  using replay::StepKind;
  std::vector<CommandAtCut> replacements;
  const auto publish = [&](const StmtPtr& cut, const ExprPtr& active) {
    replacements.push_back({ReaderCut(cut), active, {{StepKind::Set, forward, placement.forward}}, false});
    ++result.set_sites;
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
  std::vector<replay::Step> consume{{StepKind::Wait, forward, placement.forward}};
  ++result.wait_sites;
  if (placement.ack) {
    // Forward consumption precedes the reverse SET on the destination
    // FIFO. The reverse WAIT precedes the next publication on the source.
    consume.push_back({StepKind::Set, reverse, *placement.ack});
    consume.push_back({StepKind::Wait, reverse, *placement.ack});
    ++result.set_sites;
    ++result.wait_sites;
  }
  replacements.push_back({ReaderCut(protocol.overwrite), active, std::move(consume), true});
  class Apply final : public PhysicalSyncCutMaterializer {
   public:
    Apply(const std::vector<CommandAtCut>& replacements, FunctionType core,
          const backend::LocalSyncExecutionContract& execution)
        : replacements_(replacements), core_(core), execution_(execution) {}
    std::set<const Stmt*> visited;

   protected:
    StmtPtr PlacementAt(const StmtPtr& stmt) override {
      const auto found = std::find_if(replacements_.begin(), replacements_.end(),
                                      [&](const auto& item) { return item.cut.Matches(stmt); });
      if (found == replacements_.end()) {
        return nullptr;
      }
      CHECK(visited.insert(found->cut.original.get()).second)
          << "Regional reader physical plan duplicates an original cut";
      const auto& span = stmt->span_;
      auto commands = MaterializeSyncPlacementScript(found->script, core_, span, execution_);
      auto guarded = MakeResultlessIf(found->guard, commands, std::nullopt, span);
      auto payload = SyncStatementMutator::VisitStmt(stmt);
      return SeqStmts::Flatten(
          found->before ? std::vector<StmtPtr>{guarded, payload} : std::vector<StmtPtr>{payload, guarded},
          span);
    }

   private:
    const std::vector<CommandAtCut>& replacements_;
    FunctionType core_;
    const backend::LocalSyncExecutionContract& execution_;
  } apply(replacements, core, execution);
  auto emitted = apply.VisitFunction(physical);
  CHECK(apply.visited.size() == replacements.size())
      << "Regional reader physical plan changed an original command cut";
  return emitted;
}

RetainedReaderPlacement BindRetainedReaderLanes(const RetainedReaderProtocol& protocol, ReaderLanes& lanes) {
  const auto& statements = As<SeqStmts>(protocol.stripped->body_)->stmts_;
  std::map<const Stmt*, size_t> position;
  for (size_t i = 0; i < statements.size(); ++i) {
    position.emplace(statements[i].get(), i);
  }
  std::map<SyncDirection, std::map<int, size_t>> consumers;
  RetainedReaderPlacement placement;
  for (const auto& transport : protocol.transports) {
    const auto& direction = transport.direction;
    auto& history = consumers[direction];
    const size_t publisher = position.at(transport.loop.get());
    const auto reusable = std::find_if(history.begin(), history.end(), [&](const auto& previous) {
      return previous.second < publisher &&
             (!lanes.loaded ||
              (lanes.cursor < lanes.loaded->size() && (*lanes.loaded)[lanes.cursor] == previous.first)) &&
             HasRetainedReaderRearm(statements, previous.second + 1, publisher, direction, false);
    });
    const auto id = lanes.Take(direction, "retained_reader_exit",
                               "No eligible directional event ID for a retained reader result",
                               reusable == history.end() ? -1 : reusable->first);
    history[id] = position.at(transport.wait.get());
    placement.transports.push_back({transport, id});
  }
  return placement;
}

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
  if (on_true) {
    result->then_body_ = branch->then_body_->PrependStmt(publication);
  } else {
    result->else_body_ = branch->else_body_->PrependStmt(publication);
  }
  return result;
}
FunctionPtr MaterializeRetainedReader(const FunctionPtr& physical, const RetainedReaderPlacement& placement,
                                      PhysicalSyncRealization& result) {
  const auto& transports = placement.transports;
  const auto root = As<SeqStmts>(physical->body_);
  CHECK(root) << "Retained reader transport lost its single-invocation sequence";
  std::map<const Var*, std::vector<const BoundReaderTransport*>> children;
  std::map<const Stmt*, const BoundReaderTransport*> waits;
  for (const auto& transport : transports) {
    children[transport.transport.loop->loop_var_.get()].push_back(&transport);
    waits.emplace(transport.transport.wait.get(), &transport);
  }
  const auto flag = [&](const BoundReaderTransport& bound, bool set, const Span& span) {
    return std::make_shared<EvalStmt>(
        PhysicalSyncFlagCall(
            {set ? replay::StepKind::Set : replay::StepKind::Wait, bound.transport.direction, bound.id},
            physical->func_type_, span),
        span);
  };
  auto statements = root->stmts_;
  std::map<std::pair<SyncDirection, int>, size_t> consumed;
  std::set<std::pair<SyncDirection, int>> published;
  size_t publications = 0, consumptions = 0;
  for (size_t i = 0; i < statements.size(); ++i) {
    auto& statement = statements[i];
    if (const auto wait = waits.find(statement.get()); wait != waits.end()) {
      const auto key = std::make_pair(wait->second->transport.direction, wait->second->id);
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
    const auto original = LiteralIndexLoop::From(child->second.front()->transport.loop.get(),
                                                 std::numeric_limits<int64_t>::max());
    const auto emitted = LiteralIndexLoop::From(loop.get(), std::numeric_limits<int64_t>::max());
    const auto body = loop->body_->stmts_;
    CHECK_SPAN(body && original && emitted && emitted->start == original->start &&
                   emitted->step == original->step && emitted->count == original->count,
               loop->span_)
        << "Retained reader publication moved out of its final-visit frame";
    std::map<const Stmt*, std::vector<const BoundReaderTransport*>> readers;
    for (const auto transport : child->second) {
      const auto key = std::make_pair(transport->transport.direction, transport->id);
      const auto previous = consumed.find(key);
      CHECK_SPAN(
          published.insert(key).second &&
              (previous == consumed.end() || HasRetainedReaderRearm(statements, previous->second + 1, i,
                                                                    transport->transport.direction, true)),
          loop->span_)
          << "Retained reader event reuse lost its consuming reverse acquire during emission";
      readers[transport->transport.reader.get()].push_back(transport);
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
          if (transport->transport.final_visit) {
            command = MakeResultlessIf(transport->transport.final_visit, command, std::nullopt, span);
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
    updated->body_ = loop->body_->WithStmts(std::move(commands));
    auto& attrs = updated->attrs_;
    attrs.erase(
        std::remove_if(attrs.begin(), attrs.end(),
                       [](const auto& attr) { return attr.first == kAttrAutosyncRetainedReaderExports; }),
        attrs.end());
    statement = std::move(updated);
  }
  CHECK(publications == transports.size() && consumptions == transports.size())
      << "Retained reader transport could not rebind its original publication and wait cuts";
  auto updated = MutableCopy(physical);
  updated->body_ = std::make_shared<SeqStmts>(std::move(statements), root->span_);
  result.set_sites += publications;
  result.wait_sites += consumptions;
  return updated;
}

// Reader banks are exclusive to the transport descriptor. Check the rebound
// ordinary parent and child recipes before adding the descriptor's commands.
void CheckReaderBanks(const FunctionPtr& physical, const ReaderSyncPlacement& placement) {
  SyncNativeReservations banks;
  if (const auto regional = std::get_if<RegionalReaderPlacement>(&placement)) {
    const auto source = regional->protocol.source;
    const auto destination = regional->protocol.destination;
    banks[{source, destination}].insert(regional->forward);
    if (regional->ack) {
      banks[{destination, source}].insert(*regional->ack);
    }
  } else {
    for (const auto& item : std::get<RetainedReaderPlacement>(placement).transports) {
      banks[item.transport.direction].insert(item.id);
    }
  }
  class Verify final : public IRVisitor {
   public:
    explicit Verify(const SyncNativeReservations& banks) : banks_(banks) {}
    void VisitExpr(const ExprPtr&) override {}

   protected:
    void VisitStmt_(const EvalStmtPtr& statement) override {
      const auto call = As<Call>(statement->expr_);
      if (!IsOp(call, "system.set_flag") && !IsOp(call, "system.wait_flag")) {
        return;
      }
      const auto from = TryGetSyncPipeKwarg(call, "src_pipe");
      const auto to = TryGetSyncPipeKwarg(call, "dst_pipe");
      if (!from || !to) {
        return;
      }
      if (const auto bank = banks_.find({*from, *to}); bank != banks_.end()) {
        const auto id = call->GetKwarg<int>("event_id", -1);
        CHECK_SPAN(call->args_.empty() && id >= 0 && !bank->second.count(id), statement->span_)
            << "Reader placement collides with a parent or child directional event";
      }
    }

   private:
    const SyncNativeReservations& banks_;
  } verify(banks);
  verify.VisitFunction(physical);
}

}  // namespace

ReaderSyncPlacement BindReaderSyncPlacement(const RegionalReaderProtocol* regional,
                                            const RetainedReaderProtocol* retained, const std::string& target,
                                            const std::optional<std::vector<int>>& eligible,
                                            SyncNativeReservations unavailable,
                                            SyncNativeReservations& reservations,
                                            PhysicalSyncRealization& receipt,
                                            const std::vector<int32_t>* loaded_ids) {
  INTERNAL_CHECK(bool(regional) != bool(retained)) << "Expected exactly one reader transport protocol";
  const auto& contract = backend::RequireLocalSyncExecutionContract(target);
  CHECK(contract.set_completes_source_prefix && contract.wait_consumes_before_advance)
      << "Reader transport requires consuming directional events";
  const auto& owner = regional ? regional->stripped : retained->stripped;
  ReaderLanes lanes{owner,    {target, owner->func_type_, std::move(unavailable)},
                    eligible, reservations,
                    receipt,  loaded_ids};
  const auto bind = [&]() -> ReaderSyncPlacement {
    if (!regional) {
      return BindRetainedReaderLanes(*retained, lanes);
    }
    const auto reserve = [&](SyncDirection direction) {
      return lanes.Take(direction, "regional_reader_boundary",
                        "No eligible directional event ID for the regional reader boundary");
    };
    const auto forward = reserve({regional->source, regional->destination});
    const auto ack = regional->reuse_proved
                         ? std::nullopt
                         : std::optional<int>(reserve({regional->destination, regional->source}));
    return RegionalReaderPlacement{*regional, forward, ack};
  };
  auto placement = bind();
  CHECK(!loaded_ids || lanes.cursor == loaded_ids->size())
      << "Reader placement has an extra directional event ID";
  return placement;
}

std::vector<int32_t> ReaderPlacementIds(const ReaderSyncPlacement& placement) {
  if (const auto regional = std::get_if<RegionalReaderPlacement>(&placement)) {
    if (regional->ack) {
      return {regional->forward, *regional->ack};
    }
    return {regional->forward};
  }
  std::vector<int32_t> ids;
  for (const auto& item : std::get<RetainedReaderPlacement>(placement).transports) {
    ids.push_back(item.id);
  }
  return ids;
}

FunctionPtr MaterializeReaderSyncPlacement(const FunctionPtr& physical, const ReaderSyncPlacement& placement,
                                           const std::string& target, PhysicalSyncRealization& receipt) {
  CheckReaderBanks(physical, placement);
  if (const auto regional = std::get_if<RegionalReaderPlacement>(&placement)) {
    return MaterializeRegionalReader(physical, *regional, backend::RequireLocalSyncExecutionContract(target),
                                     receipt);
  }
  return MaterializeRetainedReader(physical, std::get<RetainedReaderPlacement>(placement), receipt);
}

}  // namespace pypto::ir::sync
