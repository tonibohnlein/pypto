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

#ifndef SRC_IR_TRANSFORMS_AUTO_LAYOUT_JOINT_MATMUL_H_
#define SRC_IR_TRANSFORMS_AUTO_LAYOUT_JOINT_MATMUL_H_

#include <map>
#include <string>
#include <unordered_map>

#include "pypto/ir/transforms/passes.h"
#include "src/ir/transforms/auto_tile_matmul_l0/internal.h"

namespace pypto::ir {

namespace auto_tile_matmul_l0 {
FunctionPtr TileOrdinaryFunction(const FunctionPtr& func, std::vector<Diagnostic>& hints);
FunctionPtr EmitDirectPlan(const FunctionPtr& func, const MatmulTiling& selected, TensorLayout output);
}  // namespace auto_tile_matmul_l0

// Shared implementation of the existing per-function memory-space inference.
FunctionPtr InferFunctionTileMemory(const FunctionPtr& func, const ProgramPtr& program);

namespace pass {
FunctionPtr CanonicalizeFunctionTileSlices(const FunctionPtr& func);
}

namespace auto_layout {

// Invocation-owned. Equivalent input GM layouts reuse a plan only for regions
// whose two private GM window loads establish the same physical Mat tiles.
class JointMatmulPlans {
 public:
  ProgramPtr Prepare(const ProgramPtr& program, const LayoutCostModel& model, bool plan_direct = true);
  void ConfigureSite(const FunctionPtr& func, const std::string& prefix, size_t begin,
                     LayoutProblemInstance& instance);
  FunctionPtr Emit(const FunctionPtr& func, const std::string& prefix,
                   const std::unordered_map<std::string, OperatorConfig>& choices,
                   const ProgramPtr& program) const;

 private:
  using Alternatives = std::map<TensorLayout, auto_tile_matmul_l0::MatmulTiling>;
  struct Site {
    const Alternatives* alternatives;
    std::string lhs_load;
    std::string rhs_load;
    std::string store;
    bool additional_store;
  };
  std::map<std::string, Alternatives> regions_;
  std::unordered_map<std::string, Site> sites_;
};
}  // namespace auto_layout
}  // namespace pypto::ir

#endif  // SRC_IR_TRANSFORMS_AUTO_LAYOUT_JOINT_MATMUL_H_
