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

#ifndef SRC_IR_TRANSFORMS_DSA_CALLER_GM_DISJOINTNESS_H_
#define SRC_IR_TRANSFORMS_DSA_CALLER_GM_DISJOINTNESS_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/program.h"

namespace pypto::ir::dsa_adapter {

// Program-scoped analysis. The first relevant query builds the reverse call
// index; subsequent queries reuse both the index and proven parameter pairs.
class CallerGmDisjointness {
 public:
  explicit CallerGmDisjointness(ProgramPtr program);
  ~CallerGmDisjointness();

  // Share the reverse call index with execution analysis. Every caller,
  // including calls without a launch specification, must be accounted for.
  std::optional<int64_t> MinimumLaunchWidth(const FunctionPtr& callee);

  std::vector<std::pair<size_t, size_t>> Prove(const FunctionPtr& callee, const Var* destination,
                                               const std::unordered_set<const Var*>& loads);

 private:
  class Index;
  ProgramPtr program_;
  std::unique_ptr<Index> index_;
};

}  // namespace pypto::ir::dsa_adapter
#endif  // SRC_IR_TRANSFORMS_DSA_CALLER_GM_DISJOINTNESS_H_
