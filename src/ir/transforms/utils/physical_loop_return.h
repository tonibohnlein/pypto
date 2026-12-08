/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#ifndef SRC_IR_TRANSFORMS_UTILS_PHYSICAL_LOOP_RETURN_H_
#define SRC_IR_TRANSFORMS_UTILS_PHYSICAL_LOOP_RETURN_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "src/ir/transforms/utils/physical_sync_plan.h"

namespace pypto::ir::sync {

struct LoopReturnTrial {
  FunctionPtr function;
  ForStmtPtr loop;
  ForStmtPtr enclosing;
  StmtPtr wait_guard;
  StmtPtr set_guard;
  std::tuple<PipeType, PipeType, int> event;
  int external_id = -1;
  int64_t literal_visits = 0;
};

// Finite-Vec keeps its incumbent activation and payload-frontier proof. Share
// only nomination and emission with the experimental whole-owner proof.
std::optional<LoopReturnTrial> BuildFiniteLoopReturnTrial(
    const FunctionPtr& owner, const std::string& target, const std::optional<std::vector<int>>& eligible,
    const SyncNativeReservations& native);

struct LoopReturnQualification {
  FunctionPtr function;
  std::string reason;
  size_t empty = 0;
  size_t single = 0;
  size_t repeated = 0;
  bool selected = false;
  std::string scope;
  std::vector<std::pair<std::string, std::string>> candidates;
};

// Opt-in. Use exhaustive replay when the invocation domain fits its budget,
// and prove the runtime recurrence inductively otherwise. The invocation
// counters report exhaustive replay only. An unproved candidate is discarded.
LoopReturnQualification QualifyLoopReturn(
    const FunctionPtr& owner, const std::string& target, const SyncParameterBounds& parameters,
    const std::optional<std::vector<int>>& eligible = std::nullopt,
    const SyncNativeReservations& native = {},
    std::optional<std::pair<int64_t, int64_t>> blocks = std::nullopt,
    std::optional<int64_t> launch_count = std::nullopt);

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_PHYSICAL_LOOP_RETURN_H_
