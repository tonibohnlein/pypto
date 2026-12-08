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

#include "src/ir/transforms/utils/sync_resource_contract.h"

#include <algorithm>
#include <charconv>
#include <limits>
#include <sstream>
#include <unordered_map>

#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/core/logging.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/serialization/serializer.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "src/ir/transforms/utils/physical_sync_plan.h"
#include "src/ir/transforms/utils/regional_sync_handoff.h"
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"

namespace pypto::ir::sync {
namespace {

std::string HexEncode(const std::vector<uint8_t>& bytes) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2);
  for (uint8_t b : bytes) {
    out.push_back(kHex[b >> 4]);
    out.push_back(kHex[b & 0x0f]);
  }
  return out;
}

// Collect all statements in `owner->body_` in deterministic DFS preorder.
struct StatementTable {
  std::vector<StmtPtr> stmts;
  std::unordered_map<const Stmt*, size_t> index;

  std::unordered_map<const Stmt*, std::vector<const ForStmt*>> enclosing;
  using GuardPath = std::vector<std::pair<const IfStmt*, bool>>;
  std::unordered_map<const Stmt*, GuardPath> guards;
  bool unambiguous = true;

  static StatementTable Build(const FunctionPtr& owner) {
    StatementTable table;
    if (!owner || !owner->body_) return table;
    class Collector : public IRVisitor {
     public:
      StatementTable* tbl;
      StmtPtr terminal;
      std::vector<const ForStmt*> loops;
      GuardPath guards;
      bool supported = true;
      void VisitStmt(const StmtPtr& stmt) override {
        if (!stmt) return;
        if (tbl->index.emplace(stmt.get(), tbl->stmts.size()).second) {
          tbl->stmts.push_back(stmt);
          if (supported) tbl->enclosing.emplace(stmt.get(), loops);
          tbl->guards.emplace(stmt.get(), guards);
          const auto loop = As<ForStmt>(stmt);
          const bool outer = supported;
          supported = outer && (As<SeqStmts>(stmt) || As<IfStmt>(stmt) ||
                                (loop && loop->kind_ == ForKind::Sequential));
          if (loop) loops.push_back(loop.get());
          IRVisitor::VisitStmt(stmt);
          supported = outer;
          if (loop) loops.pop_back();
        } else {
          tbl->unambiguous = false;
        }
      }
      void VisitStmt_(const ReturnStmtPtr& stmt) override { tbl->unambiguous &= stmt == terminal; }
      void VisitStmt_(const BreakStmtPtr&) override { tbl->unambiguous = false; }
      void VisitStmt_(const ContinueStmtPtr&) override { tbl->unambiguous = false; }
      void VisitStmt_(const IfStmtPtr& branch) override {
        guards.emplace_back(branch.get(), true);
        VisitControlFlowBody(branch->then_body_);
        if (branch->HasElse()) {
          guards.back().second = false;
          VisitControlFlowBody(branch->else_body_);
        }
        guards.pop_back();
      }
      void VisitExpr(const ExprPtr&) override {}
    };
    Collector c;
    c.tbl = &table;
    if (auto root = As<SeqStmts>(owner->body_); root && !root->stmts_.empty())
      c.terminal = root->stmts_.back();
    c.VisitStmt(owner->body_);
    return table;
  }
};

bool ValidCut(const StatementTable& table, const SyncEventPalette& palette, const RegionPayloadEvent& event,
              PipeType pipe, bool completion, bool& repeated) {
  const auto path = table.enclosing.find(event.cut.get());
  if (!table.unambiguous || path == table.enclosing.end() || event.completion != completion ||
      path->second.size() != event.visits.size())
    return false;
  for (size_t i = 0; i < event.visits.size(); ++i) {
    const auto& [loop, ordinal] = event.visits[i];
    if (loop.get() != path->second[i]) return false;
    const auto frame = LiteralIndexLoop::From(loop.get(), std::numeric_limits<int64_t>::max());
    if (!frame || !ordinal || *ordinal < 0 || *ordinal >= frame->count) return false;
    repeated |= frame->count > 1;
  }
  const auto call = transform_utils::GetCallFromStmt(event.cut);
  if (!call) return false;
  try {
    return backend::QualifyBufferSyncOperation(call, palette.Owner()->func_type_, palette.Target())
               .Implementation()
               .Pipe() == pipe;
  } catch (const pypto::ValueError&) {
    return false;
  }
}

// Compare the concrete dynamic visits before comparing cuts within a visit.
bool SetBeforeWait(const StatementTable& table, const SyncEventBinding& binding) {
  const auto& set = binding.set_event;
  const auto& wait = binding.wait_event;
  for (size_t i = 0; i < std::min(set.visits.size(), wait.visits.size()); ++i) {
    if (set.visits[i].first != wait.visits[i].first) break;
    if (set.visits[i].second != wait.visits[i].second) return set.visits[i].second < wait.visits[i].second;
  }
  return table.index.at(set.cut.get()) < table.index.at(wait.cut.get());
}

std::string DirectionName(SyncDirection dir) {
  return std::to_string(static_cast<int>(dir.first)) + "->" + std::to_string(static_cast<int>(dir.second));
}

}  // namespace

SyncEventPalette::SyncEventPalette(FunctionPtr owner, std::string target,
                                   const std::optional<std::vector<int>>& eligible_ids,
                                   const SyncNativeReservations& native_claims,
                                   const SyncNativeReservations& extra_reservations)
    : owner_(std::move(owner)), target_(std::move(target)), eligible_ids_(eligible_ids) {
  CHECK(owner_) << "SyncEventPalette requires a non-null owner function";
  reservations_ = native_claims;
  for (const auto& [dir, ids] : extra_reservations) {
    reservations_[dir].insert(ids.begin(), ids.end());
    dynamic_reservations_[dir].insert(ids.begin(), ids.end());
  }
}

std::vector<int> SyncEventPalette::AvailableIds(SyncDirection direction) const {
  return SyncEligibleIds(owner_, target_, direction, eligible_ids_, reservations_);
}

SyncBindingStatus SyncEventPalette::ReservePhaseGroup(SyncDirection direction, size_t phases,
                                                      std::vector<int>& out_ids, std::string* reason) {
  const auto available = AvailableIds(direction);
  if (available.size() < phases) {
    if (reason) {
      *reason = "Palette exhausted for direction " + DirectionName(direction) + ": needed " +
                std::to_string(phases) + ", available " + std::to_string(available.size());
    }
    return SyncBindingStatus::PaletteExhausted;
  }
  out_ids.clear();
  out_ids.reserve(phases);
  for (size_t i = 0; i < phases; ++i) {
    const int id = available[i];
    out_ids.push_back(id);
    reservations_[direction].insert(id);
    dynamic_reservations_[direction].insert(id);
  }
  return SyncBindingStatus::Ok;
}

SyncCommandOrderOracle MakeComposedOrderOracle(
    const std::shared_ptr<const ComposedSyncRegion>& region,
    std::function<RegionReachability(const RegionPayloadEvent&, const RegionPayloadEvent&)> backedge_order) {
  CHECK(region) << "MakeComposedOrderOracle requires a non-null ComposedSyncRegion";
  SyncCommandOrderOracle oracle;
  oracle.forward_order = [region](const RegionPayloadEvent& from, const RegionPayloadEvent& to) {
    return region->Ordered(from, to);
  };
  oracle.backedge_order = std::move(backedge_order);
  return oracle;
}

SyncPlacedCommands CollectSyncPlacedCommands(const FunctionPtr& function, const std::string& target) {
  class Inventory : public IRVisitor {
   public:
    Inventory(FunctionType core, const backend::LocalSyncExecutionContract& execution)
        : core_(core), execution_(execution) {}
    SyncPlacedCommands commands;
    void VisitStmt(const StmtPtr& stmt) override {
      const size_t cut = next_++;
      if (const auto call = transform_utils::GetCallFromStmt(stmt)) {
        if (const auto command = ReadPhysicalSyncStep(call, core_, execution_))
          commands.emplace_back(cut, *command);
      }
      IRVisitor::VisitStmt(stmt);
    }
    void VisitExpr(const ExprPtr&) override {}

   private:
    size_t next_ = 0;
    FunctionType core_;
    const backend::LocalSyncExecutionContract& execution_;
  } inventory(function->func_type_, backend::RequireLocalSyncExecutionContract(target));
  inventory.VisitFunction(function);
  return std::move(inventory.commands);
}

bool SyncResourceContract::VerifyPlacement(const FunctionPtr& owner, const FunctionPtr& materialized,
                                           const PhysicalSyncResources& resources,
                                           const std::optional<std::vector<int>>& eligible,
                                           const SyncControlRangeProver& prover) {
  return VerifySyncPlacementResources(owner, materialized, resources, eligible) &&
         VerifyMaterializedEventLifetimes(materialized, resources.target, prover);
}

SyncBindingResult SyncResourceContract::CheckOrderedReuse(const SyncEventBinding& prev,
                                                          const SyncEventBinding& next,
                                                          const SyncCommandOrderOracle& oracle) {
  if (prev.in_loop_backedge != next.in_loop_backedge) {
    return {SyncBindingStatus::UnsafeReuse, -1, "Unequal activation domains for shared event ID"};
  }
  if (!oracle.forward_order) {
    return {SyncBindingStatus::UnsafeReuse, -1, "Missing forward command-order oracle"};
  }
  const auto fwd = oracle.forward_order(prev.wait_event, next.set_event);
  if (fwd != RegionReachability::Ordered) {
    return {SyncBindingStatus::UnsafeReuse, -1,
            "Cannot reuse event ID on direction " + DirectionName(prev.direction) + ": prior wait (" +
                prev.role + ") does not precede next set (" + next.role + ")"};
  }
  // If both bindings participate in a loop backedge (e.g. rotating-prefix + child on a
  // backedge, or repeated parent/child bindings in a loop), next's wait must also precede
  // prev's set across the backedge so iteration k+1 cannot collide with iteration k.
  if (prev.in_loop_backedge && next.in_loop_backedge) {
    if (!oracle.backedge_order ||
        oracle.backedge_order(next.wait_event, prev.set_event) != RegionReachability::Ordered) {
      return {SyncBindingStatus::UnsafeBackedgeReuse, -1,
              "Cannot reuse event ID across loop backedge on direction " + DirectionName(prev.direction) +
                  ": wait (" + next.role + ") does not precede next-iteration set (" + prev.role + ")"};
    }
  }
  return {SyncBindingStatus::Ok, prev.event_id, ""};
}

SyncBindingResult SyncResourceContract::VerifyPlan(const SyncEventPalette& palette,
                                                   const std::vector<SyncEventBinding>& bindings,
                                                   const SyncCommandOrderOracle& oracle) {
  if (!oracle.forward_order) {
    return {SyncBindingStatus::UnsafeReuse, -1, "VerifyPlan requires a forward command-order oracle"};
  }
  const auto table = StatementTable::Build(palette.Owner());
  // 1. Validate every event ID against the palette (catalog + native claims + reservations).
  for (size_t i = 0; i < bindings.size(); ++i) {
    const auto& b = bindings[i];
    bool repeated = false;
    if (b.direction.first == b.direction.second ||
        !ValidCut(table, palette, b.set_event, b.direction.first, true, repeated) ||
        !ValidCut(table, palette, b.wait_event, b.direction.second, false, repeated) ||
        table.guards.at(b.set_event.cut.get()) != table.guards.at(b.wait_event.cut.get()) ||
        (!table.guards.at(b.set_event.cut.get()).empty() && b.set_event.visits != b.wait_event.visits) ||
        !SetBeforeWait(table, b) || (repeated && !b.in_loop_backedge)) {
      return {SyncBindingStatus::StaleOwnerOrCut, b.event_id, "Invalid event cut, pipe, or loop occurrence"};
    }
    const auto ids = palette.AvailableIds(b.direction);
    if (std::find(ids.begin(), ids.end(), b.event_id) == ids.end()) {
      return {SyncBindingStatus::InvalidId, b.event_id,
              "Event ID " + std::to_string(b.event_id) + " is not eligible on direction " +
                  DirectionName(b.direction) + " (role=" + b.role + ")"};
    }
    // Single binding reused on the next activation of its ID must prove its own
    // wait precedes its own next-iteration set across the backedge.
    if (b.in_loop_backedge) {
      if (!oracle.backedge_order ||
          oracle.backedge_order(b.wait_event, b.set_event) != RegionReachability::Ordered) {
        return {SyncBindingStatus::UnsafeBackedgeReuse, b.event_id,
                "Event ID " + std::to_string(b.event_id) + " on direction " + DirectionName(b.direction) +
                    " lacks backedge wait->set proof for self-reuse (role=" + b.role + ")"};
      }
    }
  }

  // 2. For every pair sharing (direction, event_id), prove non-overlapping lifetimes
  //    (old-wait precedes next-set) on the combined parent-child command graph, plus
  //    backedge safety when both participate in a loop backedge.
  for (size_t i = 0; i < bindings.size(); ++i) {
    for (size_t j = i + 1; j < bindings.size(); ++j) {
      const auto& bi = bindings[i];
      const auto& bj = bindings[j];
      if (bi.direction != bj.direction || bi.event_id != bj.event_id) continue;

      const auto ij = CheckOrderedReuse(bi, bj, oracle);
      if (ij.Ok()) continue;
      const auto ji = CheckOrderedReuse(bj, bi, oracle);
      if (ji.Ok()) continue;

      // Prefer reporting UnsafeBackedgeReuse if forward order succeeded in either direction
      // and only the backedge check failed.
      if (ij.status == SyncBindingStatus::UnsafeBackedgeReuse) return ij;
      if (ji.status == SyncBindingStatus::UnsafeBackedgeReuse) return ji;
      return {SyncBindingStatus::UnsafeReuse, bi.event_id,
              "Overlapping or unproved event ID " + std::to_string(bi.event_id) + " reuse on direction " +
                  DirectionName(bi.direction) + " between (" + bi.role + ") and (" + bj.role + ")"};
    }
  }
  return {SyncBindingStatus::Ok, -1, ""};
}

SyncBindingResult SyncResourceContract::Allocate(const SyncEventPalette& palette,
                                                 const SyncEventBinding& request,
                                                 const SyncCommandOrderOracle& oracle,
                                                 std::vector<SyncEventBinding>& existing) {
  const auto valid = VerifyPlan(palette, existing, oracle);
  if (!valid.Ok()) return valid;
  const auto eligible = palette.AvailableIds(request.direction);
  auto candidate = existing;
  candidate.push_back(request);
  for (const int id : eligible) {
    candidate.back().event_id = id;
    const auto check = VerifyPlan(palette, candidate, oracle);
    if (check.Ok()) {
      existing.push_back(candidate.back());
      return {SyncBindingStatus::Ok, id, ""};
    }
    if (check.status != SyncBindingStatus::UnsafeReuse &&
        check.status != SyncBindingStatus::UnsafeBackedgeReuse)
      return check;
    if (check.status == SyncBindingStatus::UnsafeBackedgeReuse &&
        !VerifyPlan(palette, {candidate.back()}, oracle).Ok())
      return check;
  }
  return {SyncBindingStatus::PaletteExhausted, -1,
          "Palette exhausted for direction " + DirectionName(request.direction) + " (role=" + request.role +
              ", eligible=" + std::to_string(eligible.size()) + ")"};
}

std::string SyncPlanAssumptions::Digest() const {
  std::ostringstream os;
  os << "target=" << target << ";disjoint_gm=" << (disjoint_gm ? 1 : 0) << ";launch=";
  if (launch_count) {
    os << *launch_count;
  } else {
    os << "none";
  }
  os << ";bounds=[";
  for (const auto& [param, range] : param_bounds) {
    os << param << ":" << range.first << ".." << range.second << ",";
  }
  os << "];res=[";
  for (const auto& [dir, ids] : extra_reservations) {
    os << static_cast<int>(dir.first) << ":" << static_cast<int>(dir.second) << "={";
    for (int id : ids) os << id << ",";
    os << "};";
  }
  os << "]";
  return os.str();
}

std::string ComputeSyncOwnerDigest(const FunctionPtr& owner) {
  CHECK(owner) << "ComputeSyncOwnerDigest requires a non-null owner";
  return HexEncode(serialization::Serialize(owner));
}

SyncResourcePlan BuildSyncResourcePlan(const FunctionPtr& owner, const SyncPlanAssumptions& assumptions,
                                       const std::vector<SyncEventBinding>& bindings) {
  CHECK(owner) << "BuildSyncResourcePlan requires a non-null owner";
  const auto table = StatementTable::Build(owner);
  auto encode_visits = [&](const RegionVisitPath& visits) {
    std::vector<std::pair<size_t, std::optional<int64_t>>> encoded;
    encoded.reserve(visits.size());
    for (const auto& [loop, ord] : visits) {
      const auto it = table.index.find(loop.get());
      CHECK(it != table.index.end()) << "SyncResourcePlan visit frame does not belong to owner";
      encoded.emplace_back(it->second, ord);
    }
    return encoded;
  };

  SyncResourcePlan plan;
  plan.schema_version = kSyncResourcePlanSchemaVersion;
  plan.target = assumptions.target;
  plan.owner_digest = ComputeSyncOwnerDigest(owner);
  plan.assumptions_digest = assumptions.Digest();
  plan.entries.reserve(bindings.size());
  for (const auto& b : bindings) {
    const auto sit = table.index.find(b.set_event.cut.get());
    const auto wit = table.index.find(b.wait_event.cut.get());
    CHECK(sit != table.index.end() && wit != table.index.end())
        << "SyncResourcePlan binding cut does not belong to owner";
    SyncResourcePlanEntry e;
    e.source_pipe = b.direction.first;
    e.target_pipe = b.direction.second;
    e.event_id = b.event_id;
    e.set_cut_index = sit->second;
    e.set_visits = encode_visits(b.set_event.visits);
    e.set_completion = b.set_event.completion;
    e.wait_cut_index = wit->second;
    e.wait_visits = encode_visits(b.wait_event.visits);
    e.wait_completion = b.wait_event.completion;
    e.role = b.role;
    e.is_child = b.is_child;
    e.is_rotating = b.is_rotating;
    e.in_loop_backedge = b.in_loop_backedge;
    plan.entries.push_back(std::move(e));
  }
  return plan;
}

std::string SerializeSyncResourcePlan(const SyncResourcePlan& plan) {
  std::ostringstream os;
  os << "SYNC_RESOURCE_PLAN_V1\n";
  os << "schema=" << plan.schema_version << "\n";
  os << "target=" << plan.target << "\n";
  os << "owner_digest=" << plan.owner_digest << "\n";
  os << "assumptions_digest=" << plan.assumptions_digest << "\n";
  os << "count=" << plan.entries.size() << "\n";
  auto write_visits = [&](const std::vector<std::pair<size_t, std::optional<int64_t>>>& visits) {
    os << visits.size();
    for (const auto& [idx, ord] : visits) {
      os << " " << idx << " " << (ord ? std::to_string(*ord) : std::string("*"));
    }
  };
  for (const auto& e : plan.entries) {
    os << "entry " << static_cast<int>(e.source_pipe) << " " << static_cast<int>(e.target_pipe) << " "
       << e.event_id << " " << e.set_cut_index << " " << (e.set_completion ? 1 : 0) << " " << e.wait_cut_index
       << " " << (e.wait_completion ? 1 : 0) << " " << (e.is_child ? 1 : 0) << " " << (e.is_rotating ? 1 : 0)
       << " " << (e.in_loop_backedge ? 1 : 0) << " " << e.role.size() << " " << e.role << " ";
    write_visits(e.set_visits);
    os << " ";
    write_visits(e.wait_visits);
    os << "\n";
  }
  for (const auto& [dir, ids] : plan.phase_groups) {
    os << "phase " << static_cast<int>(dir.first) << " " << static_cast<int>(dir.second);
    for (const int id : ids) os << " " << id;
    os << "\n";
  }
  for (const auto& [cut, step] : plan.composed_commands) {
    os << "command " << cut << " " << static_cast<int>(step.kind) << " "
       << static_cast<int>(step.direction.first) << " " << static_cast<int>(step.direction.second) << " "
       << step.id << "\n";
  }
  return os.str();
}

std::optional<SyncResourcePlan> DeserializeSyncResourcePlan(const std::string& wire) {
  std::istringstream is(wire);
  std::string line;
  if (!std::getline(is, line) || line != "SYNC_RESOURCE_PLAN_V1") return std::nullopt;

  auto read_kv = [&](const std::string& prefix, std::string& out) -> bool {
    if (!std::getline(is, line)) return false;
    if (line.rfind(prefix, 0) != 0) return false;
    out = line.substr(prefix.size());
    return true;
  };

  SyncResourcePlan plan;
  std::string val;
  if (!read_kv("schema=", val)) return std::nullopt;
  const auto decimal = [](const std::string& token, auto& number) {
    const auto end = token.data() + token.size();
    const auto result = std::from_chars(token.data(), end, number);
    return result.ec == std::errc{} && result.ptr == end;
  };
  if (!decimal(val, plan.schema_version)) return std::nullopt;
  if (!read_kv("target=", plan.target)) return std::nullopt;
  if (!read_kv("owner_digest=", plan.owner_digest)) return std::nullopt;
  if (!read_kv("assumptions_digest=", plan.assumptions_digest)) return std::nullopt;
  if (!read_kv("count=", val)) return std::nullopt;
  size_t count = 0;
  if (!decimal(val, count)) return std::nullopt;

  auto read_visits = [&](std::istringstream& ls,
                         std::vector<std::pair<size_t, std::optional<int64_t>>>& out) -> bool {
    size_t n = 0;
    if (!(ls >> n)) return false;
    out.clear();
    for (size_t i = 0; i < n; ++i) {
      size_t idx = 0;
      std::string tok;
      if (!(ls >> idx >> tok)) return false;
      if (tok == "*") {
        out.emplace_back(idx, std::nullopt);
      } else {
        int64_t ordinal;
        if (!decimal(tok, ordinal) || ordinal < 0) return false;
        out.emplace_back(idx, ordinal);
      }
    }
    return true;
  };

  for (size_t i = 0; i < count; ++i) {
    if (!std::getline(is, line)) return std::nullopt;
    std::istringstream ls(line);
    std::string tag;
    int sp = 0, tp = 0, eid = -1, sc = 0, wc = 0, ic = 0, ir = 0, ilb = 0;
    size_t set_idx = 0, wait_idx = 0, role_len = 0;
    if (!(ls >> tag >> sp >> tp >> eid >> set_idx >> sc >> wait_idx >> wc >> ic >> ir >> ilb >> role_len) ||
        tag != "entry") {
      return std::nullopt;
    }
    if (sp < 0 || sp >= static_cast<int>(kPipeCount) || tp < 0 || tp >= static_cast<int>(kPipeCount)) {
      return std::nullopt;
    }
    char space = 0;
    ls.get(space);
    if (space != ' ' || role_len > line.size()) return std::nullopt;
    std::string role(role_len, '\0');
    if (role_len > 0 && !ls.read(role.data(), static_cast<std::streamsize>(role_len))) return std::nullopt;

    SyncResourcePlanEntry e;
    e.source_pipe = static_cast<PipeType>(sp);
    e.target_pipe = static_cast<PipeType>(tp);
    e.event_id = eid;
    e.set_cut_index = set_idx;
    e.set_completion = (sc != 0);
    e.wait_cut_index = wait_idx;
    e.wait_completion = (wc != 0);
    e.is_child = (ic != 0);
    e.is_rotating = (ir != 0);
    e.in_loop_backedge = (ilb != 0);
    e.role = std::move(role);
    if (!read_visits(ls, e.set_visits) || !read_visits(ls, e.wait_visits)) return std::nullopt;
    plan.entries.push_back(std::move(e));
  }
  while (std::getline(is, line)) {
    std::istringstream ls(line);
    std::string tag;
    int src, dst;
    if (!(ls >> tag)) return std::nullopt;
    if (tag == "command") {
      size_t cut;
      int kind, id;
      if (!(ls >> cut >> kind >> src >> dst >> id) || src < 0 || dst < 0 || id < 0 ||
          src >= static_cast<int>(kPipeCount) || dst >= static_cast<int>(kPipeCount) ||
          (kind != static_cast<int>(replay::StepKind::Wait) &&
           kind != static_cast<int>(replay::StepKind::Set) &&
           kind != static_cast<int>(replay::StepKind::Barrier)))
        return std::nullopt;
      plan.composed_commands.emplace_back(
          cut, replay::Step{static_cast<replay::StepKind>(kind),
                            {static_cast<PipeType>(src), static_cast<PipeType>(dst)},
                            id});
      continue;
    }
    if (!(ls >> src >> dst) || tag != "phase" || src < 0 || dst < 0 || src >= static_cast<int>(kPipeCount) ||
        dst >= static_cast<int>(kPipeCount) || src == dst)
      return std::nullopt;
    std::vector<int> ids;
    int id;
    while (ls >> id) ids.push_back(id);
    if (ids.empty()) return std::nullopt;
    plan.phase_groups.emplace_back(SyncDirection{static_cast<PipeType>(src), static_cast<PipeType>(dst)},
                                   std::move(ids));
  }
  if (SerializeSyncResourcePlan(plan) != wire) return std::nullopt;
  return plan;
}

SyncBindingResult ValidateAndMaterializeSyncResourcePlan(
    const SyncResourcePlan& plan, const FunctionPtr& owner, const SyncPlanAssumptions& assumptions,
    const SyncEventPalette& palette, const SyncCommandOrderOracle& oracle,
    const std::vector<SyncEventBinding>& requests, std::vector<SyncEventBinding>& out_bindings) {
  out_bindings.clear();
  if (plan.schema_version != kSyncResourcePlanSchemaVersion) {
    return {SyncBindingStatus::InvalidSchema, -1,
            "Unsupported SyncResourcePlan schema version: " + std::to_string(plan.schema_version)};
  }
  if (plan.target != assumptions.target || plan.target != palette.Target()) {
    return {SyncBindingStatus::TargetMismatch, -1,
            "SyncResourcePlan target mismatch: plan=" + plan.target + ", expected=" + assumptions.target};
  }
  if (!owner || palette.Owner() != owner || plan.owner_digest != ComputeSyncOwnerDigest(owner)) {
    return {SyncBindingStatus::StaleOwnerOrCut, -1,
            "SyncResourcePlan owner IR digest mismatch (stale cuts or mutated function)"};
  }
  if (plan.assumptions_digest != assumptions.Digest()) {
    return {
        SyncBindingStatus::AssumptionsMismatch, -1,
        "SyncResourcePlan assumptions mismatch (bounds, GM policy, launch count, or reservations changed)"};
  }

  if (!plan.phase_groups.empty() || !plan.composed_commands.empty())
    return {SyncBindingStatus::InvalidSchema, -1, "Separate phase reservation protocol"};
  if (requests.size() != plan.entries.size()) {
    return {SyncBindingStatus::StaleOwnerOrCut, -1, "Changed binding count for original logical demands"};
  }
  const auto table = StatementTable::Build(owner);
  auto decode_visits = [&](const std::vector<std::pair<size_t, std::optional<int64_t>>>& encoded,
                           RegionVisitPath& out) -> bool {
    out.clear();
    out.reserve(encoded.size());
    for (const auto& [idx, ord] : encoded) {
      if (idx >= table.stmts.size()) return false;
      auto loop = As<ForStmt>(table.stmts[idx]);
      if (!loop) return false;
      out.emplace_back(std::move(loop), ord);
    }
    return true;
  };

  std::vector<SyncEventBinding> candidate;
  candidate.reserve(plan.entries.size());
  for (const auto& e : plan.entries) {
    if (e.set_cut_index >= table.stmts.size() || e.wait_cut_index >= table.stmts.size()) {
      return {SyncBindingStatus::StaleOwnerOrCut, e.event_id,
              "SyncResourcePlan cut index out of range for owner"};
    }
    SyncEventBinding b;
    b.direction = {e.source_pipe, e.target_pipe};
    b.event_id = e.event_id;
    b.set_event.cut = table.stmts[e.set_cut_index];
    b.set_event.completion = e.set_completion;
    b.wait_event.cut = table.stmts[e.wait_cut_index];
    b.wait_event.completion = e.wait_completion;
    if (!decode_visits(e.set_visits, b.set_event.visits) ||
        !decode_visits(e.wait_visits, b.wait_event.visits)) {
      return {SyncBindingStatus::StaleOwnerOrCut, e.event_id,
              "SyncResourcePlan visit frame index is stale or not a ForStmt"};
    }
    b.role = e.role;
    b.is_child = e.is_child;
    b.is_rotating = e.is_rotating;
    b.in_loop_backedge = e.in_loop_backedge;
    const auto& expected = requests[candidate.size()];
    const auto same_event = [](const RegionPayloadEvent& lhs, const RegionPayloadEvent& rhs) {
      return lhs.cut == rhs.cut && lhs.visits == rhs.visits && lhs.completion == rhs.completion;
    };
    if (b.direction != expected.direction || !same_event(b.set_event, expected.set_event) ||
        !same_event(b.wait_event, expected.wait_event) || b.is_child != expected.is_child ||
        b.in_loop_backedge != expected.in_loop_backedge || b.is_rotating != expected.is_rotating) {
      return {SyncBindingStatus::StaleOwnerOrCut, b.event_id,
              "Binding disagrees with original logical demands"};
    }
    if (expected.event_id >= 0 && expected.event_id != b.event_id) {
      return {SyncBindingStatus::InvalidId, b.event_id, "Binding changed a fixed event ID"};
    }
    candidate.push_back(std::move(b));
  }

  const auto check = SyncResourceContract::VerifyPlan(palette, candidate, oracle);
  if (!check.Ok()) return check;

  out_bindings = std::move(candidate);
  return {SyncBindingStatus::Ok, -1, ""};
}

}  // namespace pypto::ir::sync
