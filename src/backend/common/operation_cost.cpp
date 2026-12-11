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

#include "pypto/backend/common/operation_cost.h"

#include <cmath>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"

namespace pypto::backend {
namespace {

OperationPriceAttempt ValidateAttempt(OperationPriceAttempt attempt, OperationCostRecipe recipe) {
  const auto& ranking = attempt.ranking;
  const bool invalid_ranking =
      ranking &&
      (!std::isfinite(ranking->difference) ||
       (ranking->uncertainty && (!std::isfinite(*ranking->uncertainty) || *ranking->uncertainty < 0.0)));
  if (invalid_ranking) attempt.ranking.reset();
  if (!attempt.estimate) {
    if (attempt.ranking) {
      attempt.miss = OperationCostMiss::None;
      return attempt;
    }
    if (invalid_ranking || attempt.miss == OperationCostMiss::None) {
      attempt.miss = OperationCostMiss::InvalidEstimate;
    }
    return attempt;
  }
  const auto& estimate = *attempt.estimate;
  if (!std::isfinite(estimate.cycles) || estimate.cycles < 0.0 ||
      (estimate.cycles == 0.0 && recipe != OperationCostRecipe::MetadataView) ||
      (estimate.issue_cycles && (!std::isfinite(*estimate.issue_cycles) || *estimate.issue_cycles < 0.0 ||
                                 *estimate.issue_cycles > estimate.cycles))) {
    return {OperationCostMiss::InvalidEstimate, std::nullopt, std::move(attempt.ranking)};
  }
  attempt.miss = OperationCostMiss::None;
  return attempt;
}

}  // namespace

OperationCostRegistry::OperationCostRegistry(std::vector<OpcodeRegistration> opcodes,
                                             std::vector<FamilyRegistration> families) {
  for (auto& entry : opcodes) {
    CHECK(!entry.opcode.empty() && entry.handler) << "Operation-cost opcode registration is incomplete";
    CHECK(opcodes_.emplace(entry.opcode, std::move(entry.handler)).second)
        << "Duplicate operation-cost opcode registration for " << entry.opcode;
  }
  for (auto& entry : families) {
    CHECK(entry.handler) << "Operation-cost family registration requires a handler";
    CHECK(families_.emplace(entry.family, std::move(entry.handler)).second)
        << "Duplicate operation-cost family registration for " << static_cast<int>(entry.family);
  }
}

OperationPriceAttempt OperationCostRegistry::TryPrice(const OperationCostQuery& query) const {
  if (!query.lowering_known) return {OperationCostMiss::UnknownLowering, std::nullopt};
  OperationPriceAttempt result;
  if (const auto opcode = opcodes_.find(query.opcode); opcode != opcodes_.end()) {
    result = ValidateAttempt(opcode->second(query), query.recipe);
    if (result.estimate) return result;
  }
  if (const auto family = families_.find(query.family); family != families_.end()) {
    auto attempt = ValidateAttempt(family->second(query), query.recipe);
    if (result.ranking) attempt.ranking = result.ranking;
    if (attempt.estimate || attempt.ranking || result.miss == OperationCostMiss::NoHandler) return attempt;
  }
  return result;
}

std::string_view OperationCostMissName(OperationCostMiss miss) {
  switch (miss) {
    case OperationCostMiss::None:
      return "matched";
    case OperationCostMiss::NoHandler:
      return "no-handler";
    case OperationCostMiss::UnknownLowering:
      return "unknown-lowering";
    case OperationCostMiss::ProfileMismatch:
      return "profile-mismatch";
    case OperationCostMiss::InvalidEstimate:
      return "invalid-estimate";
  }
  return "unknown";
}

std::string_view OperationCostOwnerName(OperationCostOwner owner) {
  switch (owner) {
    case OperationCostOwner::Core:
      return "core";
    case OperationCostOwner::PrivateInput:
      return "private-input";
    case OperationCostOwner::PrivateOutput:
      return "private-output";
    case OperationCostOwner::SharedConversion:
      return "shared-conversion";
    case OperationCostOwner::Handoff:
      return "handoff";
    case OperationCostOwner::RegisterProducer:
      return "register-producer";
  }
  return "unknown";
}

}  // namespace pypto::backend
