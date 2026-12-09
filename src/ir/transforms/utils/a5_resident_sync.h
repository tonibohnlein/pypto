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

#pragma once

#include <array>
#include <map>

#include "pypto/backend/common/backend.h"
#include "pypto/ir/program.h"

namespace pypto::ir::sync {
// The two granted subblocks see the same code and can address different rows.
class ResidentCoordinates {
 public:
  void BindVisit(const VarPtr& iv, int64_t visit) { values_[iv.get()] = {visit, visit}; }
  // Finite resident loops use one coordinate environment per concrete visit.
  static std::vector<int64_t> LoopVisits(const ForStmtPtr& loop);
  bool Define(const AssignStmtPtr& assign);
  CallPtr AtLane(const CallPtr& call, int lane) const;

 private:
  std::optional<int64_t> Value(const ExprPtr& expr, int lane) const;
  std::map<const Var*, std::array<int64_t, 2>> values_;
};

std::vector<std::pair<FunctionPtr, FunctionPtr>> ResidentGroupEndpoints(const ProgramPtr& program);

// Qualify the pair together while the original Tile endpoints are available.
// RealizeSync rechecks its actual Buffer IR, including any intervening rewrites.
std::pair<FunctionPtr, FunctionPtr> PlanA5ResidentPair(const FunctionPtr& cube, const FunctionPtr& vec,
                                                       const backend::Backend& backend);

// Returns both locally qualified endpoints atomically. Inter-core commands are
// fixed external protocol cuts; only the issuing endpoint's payloads are planned.
std::map<std::string, FunctionPtr> PlanA5ResidentUnits(const ProgramPtr& program,
                                                       const backend::Backend& backend);
}  // namespace pypto::ir::sync
