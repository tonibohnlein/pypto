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
#include <limits>
#include <memory>

#include "pypto/core/logging.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/serialization/deserializer.h"
#include "pypto/ir/serialization/serializer.h"

namespace pypto::ir::sync {
namespace {

constexpr char kSchema[] = "pypto.flat_sync_plan_schema";
constexpr char kTarget[] = "pypto.flat_sync_plan_target";
constexpr char kReservations[] = "pypto.flat_sync_plan_reservations";
constexpr char kHandoffs[] = "pypto.flat_sync_plan_handoffs";
constexpr char kBarriers[] = "pypto.flat_sync_plan_barriers";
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

}  // namespace

bool PhysicalSyncResources::Allows(SyncDirection direction, int id, const std::vector<int>& eligible) const {
  const auto native = reservations.find(direction);
  return (native == reservations.end() || !native->second.count(id)) &&
         std::find(eligible.begin(), eligible.end(), id) != eligible.end();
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

FlatPhysicalSyncPlan RebindFlatPhysicalSyncPlan(const FunctionPtr& original,
                                                const std::vector<uint8_t>& data) {
  CHECK(!data.empty() && data.size() <= kMaxPlanBytes) << "Invalid physical synchronization plan size";
  const auto envelope = As<Function>(serialization::Deserialize(data));
  const auto decoded_owner = StripFlatPhysicalSyncPlanEnvelope(envelope);
  CHECK(serialization::Serialize(decoded_owner) == serialization::Serialize(Envelope(original)))
      << "Physical synchronization plan belongs to a different original function";
  const auto reservations = envelope->GetAttr<std::vector<int32_t>>(kReservations);
  const auto handoffs = envelope->GetAttr<std::vector<int32_t>>(kHandoffs);
  const auto barriers = envelope->GetAttr<std::vector<int32_t>>(kBarriers);
  CHECK(envelope->HasAttr(kReservations) && envelope->HasAttr(kHandoffs) && envelope->HasAttr(kBarriers) &&
        reservations.size() % kReservationFields == 0 && handoffs.size() % kHandoffFields == 0 &&
        barriers.size() % kBarrierFields == 0)
      << "Invalid physical synchronization plan inventory";
  FlatPhysicalSyncPlan result{
      {envelope->GetAttr<std::string>(kTarget), decoded_owner->func_type_, {}}, {}, {}};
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

}  // namespace pypto::ir::sync
