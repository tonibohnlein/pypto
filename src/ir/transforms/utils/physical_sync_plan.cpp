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

#include "src/ir/transforms/utils/physical_sync_plan.h"

#include <algorithm>
#include <charconv>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string_view>
#include <unordered_set>

#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/core/logging.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/serialization/deserializer.h"
#include "pypto/ir/serialization/serializer.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "src/ir/transforms/utils/closed_prefix_sync.h"

namespace pypto::ir::sync {
namespace {

constexpr char kSchema[] = "pypto.flat_sync_plan_schema";
constexpr char kTarget[] = "pypto.flat_sync_plan_target";
constexpr char kReservations[] = "pypto.flat_sync_plan_reservations";
constexpr char kHandoffs[] = "pypto.flat_sync_plan_handoffs";
constexpr char kBarriers[] = "pypto.flat_sync_plan_barriers";
constexpr char kPeriodicHandoffs[] = "pypto.periodic_sync_plan_handoffs_v1";
constexpr int kSchemaVersion = 1;
constexpr size_t kMaxPlanBytes = 16 * 1024 * 1024;
constexpr size_t kReservationFields = 3;
constexpr size_t kHandoffFields = 5;
constexpr size_t kBarrierFields = 2;

bool IsPlanAttribute(const std::string& key) {
  return key == kSchema || key == kTarget || key == kReservations || key == kHandoffs || key == kBarriers;
}

int32_t EncodeCut(size_t cut) {
  CHECK(cut <= static_cast<size_t>(std::numeric_limits<int32_t>::max()))
      << "Physical synchronization plan cut exceeds the wire format";
  return static_cast<int32_t>(cut);
}

PipeType DecodePipe(int32_t value) {
  CHECK(value >= static_cast<int32_t>(PipeType::MTE1) && value < static_cast<int32_t>(PipeType::ALL))
      << "Invalid physical synchronization plan pipeline";
  return static_cast<PipeType>(value);
}

size_t DecodeCut(int32_t value) {
  CHECK(value >= 0) << "Invalid physical synchronization plan cut";
  return static_cast<size_t>(value);
}

// Use the normal IR serialization and its reference table. The envelope
// carries the complete original owner so matching never depends on unstable
// pointer addresses, printed names or a non-portable hash.
std::shared_ptr<Function> Envelope(const FunctionPtr& original) {
  CHECK(original && std::none_of(original->attrs_.begin(), original->attrs_.end(),
                                 [](const auto& attr) { return IsPlanAttribute(attr.first); }))
      << "Physical plan requires an original function without plan attributes";
  return std::make_shared<Function>(*original);
}

// An event or barrier executes at a statement cut. A shared expression can
// occur both at such a cut and inside an operand, guard or control-flow yield.
// Check the nested occurrence even when the standalone occurrence was valid.
class PlacementCommandSites final : public IRVisitor {
 public:
  std::set<CallPtr> calls;
  bool misplaced = false;

  void VisitExpr(const ExprPtr& expr) override {
    if (!misplaced && expr && expressions_.insert(expr.get()).second) IRVisitor::VisitExpr(expr);
  }

 protected:
  void VisitStmt_(const EvalStmtPtr& eval) override {
    if (auto call = As<Call>(eval->expr_); IsCommand(call)) {
      calls.insert(call);  // Literal argument and kwarg validation follows.
    } else {
      VisitExpr(eval->expr_);
    }
  }

  void VisitExpr_(const CallPtr& call) override {
    if (IsCommand(call)) {
      misplaced = true;
      return;
    }
    IRVisitor::VisitExpr_(call);
    for (const auto& [key, value] : call->kwargs_) {
      ForEachAttrExpr(value, [this](const ExprPtr& expr) { VisitExpr(expr); });
    }
  }

 private:
  static bool IsCommand(const CallPtr& call) {
    return IsOp(call, "system.set_flag") || IsOp(call, "system.wait_flag") || core_affinity::IsPipeBarrier(call);
  }

  std::unordered_set<const Expr*> expressions_;
};

}  // namespace

bool PhysicalSyncResources::Allows(SyncDirection direction, int id, const std::vector<int>& eligible) const {
  const auto native = reservations.find(direction);
  return (native == reservations.end() || !native->second.count(id)) &&
         std::find(eligible.begin(), eligible.end(), id) != eligible.end();
}

bool SyncPlacementPalette::Allows(SyncDirection direction, int id) {
  auto [pool, inserted] = pools_.try_emplace(direction);
  if (inserted) {
    pool->second = SyncEligibleIds(owner_, resources_.target, direction, eligible_, resources_.reservations);
  }
  return resources_.Allows(direction, id, pool->second);
}

std::optional<replay::Step> ReadPhysicalSyncStep(const ExprPtr& expression, FunctionType core,
                                     const backend::LocalSyncExecutionContract& execution) {
  const auto call = As<Call>(expression);
  if (!call || !call->args_.empty() || !call->attrs_.empty()) return std::nullopt;
  if (core != FunctionType::AIC && core != FunctionType::AIV) return std::nullopt;
  if (call->GetKwarg<std::string>("core_type", "") != (core == FunctionType::AIC ? "aic" : "aiv"))
    return std::nullopt;
  if (IsOp(call, "system.set_flag") || IsOp(call, "system.wait_flag")) {
    const auto from = call->GetKwarg<int>("src_pipe", -1), to = call->GetKwarg<int>("dst_pipe", -1);
    if (call->kwargs_.size() != 4 || from < 0 || to < 0 || static_cast<size_t>(from) >= kPipeCount ||
        static_cast<size_t>(to) >= kPipeCount || from == to ||
        !execution.is_local_pipe(core, static_cast<PipeType>(from)) ||
        !execution.is_local_pipe(core, static_cast<PipeType>(to)))
      return std::nullopt;
    const auto id = call->GetKwarg<int>("event_id", -1);
    if (id < 0) return std::nullopt;
    const auto kind = IsOp(call, "system.set_flag") ? replay::StepKind::Set : replay::StepKind::Wait;
    return replay::Step{kind, {static_cast<PipeType>(from), static_cast<PipeType>(to)}, id};
  }
  if (call->kwargs_.size() != 1) return std::nullopt;
  for (size_t p = 0; p < kPipeCount; ++p) {
    const auto pipe = static_cast<PipeType>(p);
    if (!execution.is_local_pipe(core, pipe)) continue;
    const auto barrier = execution.local_barrier_op ? execution.local_barrier_op(core, pipe) : nullptr;
    if (barrier && IsOp(call, barrier)) {
      return replay::Step{replay::StepKind::Barrier, {pipe, pipe}};
    }
  }
  return std::nullopt;
}

CallPtr PhysicalSyncCommandCall(const replay::Step& command, FunctionType core, const Span& span,
                                const backend::LocalSyncExecutionContract& execution) {
  if (command.kind != replay::StepKind::Barrier) return PhysicalSyncFlagCall(command, core, span);
  const auto pipe = command.direction.first;
  CHECK(pipe == command.direction.second && execution.is_local_pipe && execution.is_local_pipe(core, pipe) &&
        execution.local_barrier_op)
      << "Physical barrier requires a qualified local pipe";
  const auto operation = execution.local_barrier_op(core, pipe);
  CHECK(operation) << "Physical barrier requires a qualified completion operation";
  return OpRegistry::GetInstance().Create(
      operation, {}, {{"core_type", std::string(core == FunctionType::AIC ? "aic" : "aiv")}}, span);
}

CallPtr PhysicalSyncFlagCall(const replay::Step& command, FunctionType core, const Span& span) {
  const auto name = std::string(core == FunctionType::AIC ? "aic" : "aiv");
  auto& registry = OpRegistry::GetInstance();
  INTERNAL_CHECK(command.kind == replay::StepKind::Set || command.kind == replay::StepKind::Wait)
      << "Physical synchronization script requires literal commands";
  return registry.Create(command.kind == replay::StepKind::Set ? "system.set_flag" : "system.wait_flag", {},
                         {{"src_pipe", static_cast<int>(command.direction.first)},
                          {"dst_pipe", static_cast<int>(command.direction.second)},
                          {"event_id", command.id},
                          {"core_type", name}},
                         span);
}

StmtPtr MaterializeSyncPlacementScript(const std::vector<replay::Step>& commands, FunctionType core,
                                       const Span& span,
                                       const backend::LocalSyncExecutionContract& execution) {
  std::vector<StmtPtr> script;
  script.reserve(commands.size());
  for (const auto& command : commands) {
    script.push_back(
        std::make_shared<EvalStmt>(PhysicalSyncCommandCall(command, core, span, execution), span));
  }
  return SeqStmts::Flatten(std::move(script), span);
}

StmtPtr PhysicalSyncCutMaterializer::VisitStmt(const StmtPtr& original) {
  if (original) {
    if (auto placement = PlacementAt(original)) return placement;
  }
  return SyncStatementMutator::VisitStmt(original);
}

FixedSyncCutMaterializer::FixedSyncCutMaterializer(const PhysicalSyncCutScripts& scripts,
                                                   const PhysicalSyncResources& resources)
    : scripts_(scripts),
      core_(resources.core),
      execution_(backend::RequireLocalSyncExecutionContract(resources.target)) {}

StmtPtr FixedSyncCutMaterializer::PlacementAt(const StmtPtr& original) {
  const auto cut = scripts_.find(original.get());
  return cut == scripts_.end()
             ? nullptr
             : MaterializeSyncPlacementScript(cut->second, core_, original->span_, execution_);
}

bool VerifySyncPlacementResources(const FunctionPtr& original, const FunctionPtr& candidate,
                                  const PhysicalSyncResources& resources,
                                  const std::optional<std::vector<int>>& eligible) {
  if (!original || !candidate || original->name_ != candidate->name_ ||
      original->params_ != candidate->params_ ||
      original->param_directions_ != candidate->param_directions_ ||
      original->return_types_ != candidate->return_types_ || original->func_type_ != resources.core ||
      candidate->func_type_ != resources.core || original->ir_stage_ != candidate->ir_stage_) {
    return false;
  }
  if (resources.core != FunctionType::AIV && resources.core != FunctionType::AIC) return false;
  const auto& execution = backend::RequireLocalSyncExecutionContract(resources.target);
  if (!execution.set_completes_source_prefix || !execution.wait_consumes_before_advance) return false;
  PlacementCommandSites placed;
  placed.VisitFunction(candidate);
  if (placed.misplaced) return false;
  SyncPlacementPalette palette(original, resources, eligible);
  const auto core = resources.core == FunctionType::AIC ? "aic" : "aiv";
  for (const auto& call : placed.calls) {
    if (!call->args_.empty() || !call->attrs_.empty() ||
        call->GetKwarg<std::string>("core_type", "") != core) {
      return false;
    }
    if (core_affinity::IsPipeBarrier(call)) {
      if (call->kwargs_.size() != 1) return false;
      const auto available_barrier = [&](PipeType pipe) {
        if (!execution.is_local_pipe(resources.core, pipe)) return false;
        const auto operation =
            execution.local_barrier_op ? execution.local_barrier_op(resources.core, pipe) : nullptr;
        return operation && IsOp(call, operation);
      };
      bool available = execution.terminal_completion_op && IsOp(call, execution.terminal_completion_op);
      for (size_t p = 0; p < kPipeCount && !available; ++p) {
        available = available_barrier(static_cast<PipeType>(p));
      }
      if (!available) {
        return false;
      }
      continue;
    }
    if (call->kwargs_.size() != 4) return false;
    const auto source = call->GetKwarg<int>("src_pipe", -1);
    const auto destination = call->GetKwarg<int>("dst_pipe", -1);
    if (source == destination || source < 0 || destination < 0 || source >= static_cast<int>(PipeType::ALL) ||
        destination >= static_cast<int>(PipeType::ALL)) {
      return false;
    }
    const auto direction = SyncDirection{static_cast<PipeType>(source), static_cast<PipeType>(destination)};
    if (!execution.is_local_pipe(resources.core, direction.first) ||
        !execution.is_local_pipe(resources.core, direction.second)) {
      return false;
    }
    if (!palette.Allows(direction, call->GetKwarg<int>("event_id", -1))) return false;
  }
  return true;
}

std::vector<std::vector<replay::Step>> FlatSyncPlacementScripts(const FlatPhysicalSyncPlan& plan,
                                                                size_t cut_count) {
  std::vector<std::vector<replay::Step>> scripts(cut_count);
  for (const auto& handoff : plan.handoffs) {
    const SyncDirection direction{handoff.source, handoff.destination};
    scripts.at(handoff.publication).push_back({replay::StepKind::Set, direction, handoff.id});
    scripts.at(handoff.consumption).push_back({replay::StepKind::Wait, direction, handoff.id});
  }
  for (const auto& [cut, pipe] : plan.barriers) {
    scripts.at(cut).push_back({replay::StepKind::Barrier, {pipe, pipe}, 0});
  }
  return scripts;
}

FunctionPtr FlatPhysicalSyncPlanEnvelope(const FunctionPtr& original, const FlatPhysicalSyncPlan& plan) {
  auto envelope = Envelope(original);
  CHECK(original->func_type_ == plan.resources.core)
      << "Physical synchronization plan core differs from original";
  std::vector<int32_t> reservations, handoffs, barriers;
  for (const auto& [direction, ids] : plan.resources.reservations) {
    for (const auto id : ids) {
      reservations.insert(reservations.end(), {static_cast<int32_t>(direction.first),
                                               static_cast<int32_t>(direction.second), id});
    }
  }
  for (const auto& handoff : plan.handoffs) {
    handoffs.insert(handoffs.end(), {EncodeCut(handoff.publication), EncodeCut(handoff.consumption),
                                     static_cast<int32_t>(handoff.source),
                                     static_cast<int32_t>(handoff.destination), handoff.id});
  }
  for (const auto& [cut, pipe] : plan.barriers) {
    barriers.insert(barriers.end(), {EncodeCut(cut), static_cast<int32_t>(pipe)});
  }
  envelope->attrs_.emplace_back(kSchema, kSchemaVersion);
  envelope->attrs_.emplace_back(kTarget, plan.resources.target);
  envelope->attrs_.emplace_back(kReservations, std::move(reservations));
  envelope->attrs_.emplace_back(kHandoffs, std::move(handoffs));
  envelope->attrs_.emplace_back(kBarriers, std::move(barriers));
  return envelope;
}

FunctionPtr StripFlatPhysicalSyncPlanEnvelope(const FunctionPtr& envelope) {
  CHECK(envelope && envelope->GetAttr<int>(kSchema, 0) == kSchemaVersion)
      << "Unsupported physical synchronization plan schema";
  auto decoded_owner = std::make_shared<Function>(*envelope);
  decoded_owner->attrs_.erase(std::remove_if(decoded_owner->attrs_.begin(), decoded_owner->attrs_.end(),
                                             [](const auto& attr) { return IsPlanAttribute(attr.first); }),
                              decoded_owner->attrs_.end());
  return decoded_owner;
}

std::vector<uint8_t> SerializeFlatPhysicalSyncPlan(const FunctionPtr& original,
                                                   const FlatPhysicalSyncPlan& plan) {
  auto data = serialization::Serialize(FlatPhysicalSyncPlanEnvelope(original, plan));
  CHECK(data.size() <= kMaxPlanBytes) << "Physical synchronization plan exceeds its serialization budget";
  return data;
}

FlatPhysicalSyncPlan RebindFlatPhysicalSyncPlan(const FunctionPtr& original, const std::string& target,
                                                const std::vector<uint8_t>& data) {
  CHECK(!data.empty() && data.size() <= kMaxPlanBytes) << "Invalid physical synchronization plan size";
  const auto envelope = As<Function>(serialization::Deserialize(data));
  const auto decoded_owner = StripFlatPhysicalSyncPlanEnvelope(envelope);
  CHECK(envelope->GetAttr<std::string>(kTarget) == target)
      << "Physical synchronization plan target differs from lowering";
  backend::RequireLocalSyncExecutionContract(target);
  CHECK(serialization::Serialize(decoded_owner) == serialization::Serialize(Envelope(original)))
      << "Physical synchronization plan belongs to a different original function";
  const auto reservations = envelope->GetAttr<std::vector<int32_t>>(kReservations);
  const auto handoffs = envelope->GetAttr<std::vector<int32_t>>(kHandoffs);
  const auto barriers = envelope->GetAttr<std::vector<int32_t>>(kBarriers);
  CHECK(envelope->HasAttr(kReservations) && envelope->HasAttr(kHandoffs) && envelope->HasAttr(kBarriers) &&
        reservations.size() % kReservationFields == 0 && handoffs.size() % kHandoffFields == 0 &&
        barriers.size() % kBarrierFields == 0)
      << "Invalid physical synchronization plan inventory";
  FlatPhysicalSyncPlan result{{target, decoded_owner->func_type_, {}}, {}, {}};
  for (size_t i = 0; i < reservations.size(); i += kReservationFields) {
    const auto direction = SyncDirection{DecodePipe(reservations[i]), DecodePipe(reservations[i + 1])};
    CHECK(reservations[i + 2] >= 0 &&
          result.resources.reservations[direction].insert(reservations[i + 2]).second)
        << "Invalid native reservation in physical synchronization plan";
  }
  for (size_t i = 0; i < handoffs.size(); i += kHandoffFields) {
    result.handoffs.push_back({DecodeCut(handoffs[i]), DecodeCut(handoffs[i + 1]),
                               DecodePipe(handoffs[i + 2]), DecodePipe(handoffs[i + 3]), handoffs[i + 4]});
  }
  for (size_t i = 0; i < barriers.size(); i += kBarrierFields) {
    result.barriers.emplace_back(DecodeCut(barriers[i]), DecodePipe(barriers[i + 1]));
  }
  return result;
}

std::vector<PeriodicPhysicalCut> PeriodicSyncPlacementCuts(
    const std::vector<PeriodicPhysicalHandoff>& handoffs) {
  std::map<std::pair<size_t, size_t>, PeriodicPhysicalCut> indexed;
  const auto cut = [&indexed](const Occurrence& occurrence) -> PeriodicPhysicalCut& {
    const auto key = std::make_pair(std::get<0>(occurrence), std::get<2>(occurrence));
    return indexed.try_emplace(key, PeriodicPhysicalCut{key, {}, {}}).first->second;
  };
  // Preserve the original direct plan's lexical cut order and its barriers
  // before WAITs. Equal-kind commands at each cut retain inventory order.
  for (size_t i = 0; i < handoffs.size(); ++i) {
    if (handoffs[i].ids.empty()) {
      cut(handoffs[i].consumption).before.push_back(i);
    }
  }
  for (size_t i = 0; i < handoffs.size(); ++i) {
    if (!handoffs[i].ids.empty()) {
      cut(handoffs[i].consumption).before.push_back(i);
      cut(handoffs[i].publication).after.push_back(i);
    }
  }
  std::vector<PeriodicPhysicalCut> cuts;
  cuts.reserve(indexed.size());
  for (auto& entry : indexed) {
    cuts.push_back(std::move(entry.second));
  }
  return cuts;
}

namespace {

// Keep the existing original-owner and resource envelope. A separate field
// preserves full INDEX values without changing the public flat schema.
std::string PeriodicHandoffFields(const std::vector<PeriodicPhysicalHandoff>& handoffs) {
  std::string fields;
  const auto append = [&fields](auto field) {
    fields += std::to_string(field);
    fields += ' ';
  };
  for (const auto& row : handoffs) {
    const auto append_cut = [&append](const Occurrence& occurrence) {
      const auto [region, visit, site] = occurrence;
      append(region);
      append(visit);
      append(site);
    };
    append_cut(row.publication);
    append_cut(row.consumption);
    append(row.count);
    append(static_cast<int>(row.direction.first));
    append(static_cast<int>(row.direction.second));
    append(row.ids.size());
    for (const auto id : row.ids) {
      append(id);
    }
  }
  return fields;
}

template <typename T>
T ReadPeriodicField(std::string_view& remaining) {
  CHECK(!remaining.empty()) << "Truncated periodic synchronization plan";
  T value{};
  const auto end = remaining.data() + remaining.size();
  const auto field = std::from_chars(remaining.data(), end, value);
  CHECK(field.ec == std::errc{} && field.ptr != end && *field.ptr == ' ')
      << "Invalid periodic synchronization plan field";
  remaining.remove_prefix(static_cast<size_t>(field.ptr - remaining.data()) + 1);
  return value;
}

Occurrence ReadPeriodicCut(std::string_view& remaining) {
  const auto region = ReadPeriodicField<size_t>(remaining);
  const auto visit = ReadPeriodicField<int64_t>(remaining);
  const auto site = ReadPeriodicField<size_t>(remaining);
  return {region, visit, site};
}

}  // namespace

std::vector<uint8_t> SerializePeriodicPhysicalSyncPlan(const FunctionPtr& original,
                                                        const PeriodicPhysicalSyncPlan& plan) {
  CHECK(original && !original->HasAttr(kPeriodicHandoffs)) << "Periodic plan has a conflicting owner attribute";
  auto envelope = std::make_shared<Function>(*FlatPhysicalSyncPlanEnvelope(original, {plan.resources, {}, {}}));
  envelope->attrs_.emplace_back(kPeriodicHandoffs, PeriodicHandoffFields(plan.handoffs));
  auto data = serialization::Serialize(envelope);
  CHECK(data.size() <= kMaxPlanBytes) << "Periodic synchronization plan exceeds its serialization budget";
  return data;
}

PeriodicPhysicalSyncPlan ReadPeriodicPhysicalSyncPlan(const FunctionPtr& original, const std::string& target,
                                                       const std::vector<uint8_t>& data) {
  CHECK(!data.empty() && data.size() <= kMaxPlanBytes) << "Invalid periodic synchronization plan size";
  const auto envelope = As<Function>(serialization::Deserialize(data));
  CHECK(envelope && envelope->HasAttr(kPeriodicHandoffs)) << "Unsupported periodic synchronization plan schema";
  const auto fields = envelope->GetAttr<std::string>(kPeriodicHandoffs);
  auto resources = std::make_shared<Function>(*envelope);
  resources->attrs_.erase(std::remove_if(resources->attrs_.begin(), resources->attrs_.end(),
                                        [](const auto& attr) { return attr.first == kPeriodicHandoffs; }),
                          resources->attrs_.end());
  auto flat = RebindFlatPhysicalSyncPlan(original, target, serialization::Serialize(resources));
  CHECK(flat.handoffs.empty() && flat.barriers.empty()) << "Unexpected flat commands in periodic plan";
  PeriodicPhysicalSyncPlan result{std::move(flat.resources), {}, {}};
  std::string_view remaining(fields);
  while (!remaining.empty()) {
    const auto publication = ReadPeriodicCut(remaining);
    const auto consumption = ReadPeriodicCut(remaining);
    const auto visits = ReadPeriodicField<int64_t>(remaining);
    const auto source = DecodePipe(ReadPeriodicField<int32_t>(remaining));
    const auto destination = DecodePipe(ReadPeriodicField<int32_t>(remaining));
    const auto count = ReadPeriodicField<size_t>(remaining);
    CHECK(count <= remaining.size() / 2) << "Invalid periodic synchronization ID count";
    PeriodicPhysicalHandoff row{publication, consumption, visits, {source, destination}, {}};
    for (size_t i = 0; i < count; ++i) {
      row.ids.push_back(ReadPeriodicField<int>(remaining));
    }
    result.handoffs.push_back(std::move(row));
  }
  return result;
}

}  // namespace pypto::ir::sync
