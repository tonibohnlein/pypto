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

#ifndef SRC_IR_TRANSFORMS_AUTO_LAYOUT_NZ_REGISTER_PRODUCER_H_
#define SRC_IR_TRANSFORMS_AUTO_LAYOUT_NZ_REGISTER_PRODUCER_H_

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>

#include "pypto/backend/ascend/ascend_layout_spec.h"
#include "pypto/ir/program.h"

namespace pypto::ir::auto_layout {
struct NzRegisterProducerPlan {
  VarPtr allocation;
  TileTypePtr nz_type;
  FunctionPtr nz_producer;
  // Executed stores per producer call, grouped by register lanes.
  std::map<int64_t, double> stores;
  bool all_lanes_active;
  // For a full-write flat cast, these SSA results alias the selected 2-D backing.
  VarPtr returned = nullptr;
  VarPtr reshaped = nullptr;
  TileTypePtr padded_type = nullptr;
  // A tile.cast can synthesize its vector helper when a direct route is selected.
  bool synthesize_cast = false;
};

/// Materialize only the producer selected by the solver.
FunctionPtr MaterializeNzRegisterProducer(const NzRegisterProducerPlan& plan, bool padded);

/// Generate a full-window FP32-to-BF16 RINT cast into the selected NZ backing.
FunctionPtr BuildNzCastHelper(const std::string& name, const TileTypePtr& source, const TileTypePtr& dest,
                              const Span& span);

using NzRegisterProducerPlans =
    std::unordered_map<const Call*, std::shared_ptr<const NzRegisterProducerPlan>>;

/// Number of contiguous 64-lane stores in an outlined, fully active FP32-to-BF16
/// copy. This describes the existing producer; it grants no permission to rewrite it.
int64_t CountMeasuredRegisterCastStores(const FunctionPtr& vf);

/// Discover direct NZ alternatives on the original IR, before layout selection.
NzRegisterProducerPlans FindNzRegisterProducers(const ProgramPtr& program,
                                                const backend::AscendLayoutSpec& target);
}  // namespace pypto::ir::auto_layout

#endif  // SRC_IR_TRANSFORMS_AUTO_LAYOUT_NZ_REGISTER_PRODUCER_H_
