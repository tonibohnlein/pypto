/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef PYPTO_IR_TRANSFORMS_DSA_CALLER_GM_DISJOINTNESS_H_
#define PYPTO_IR_TRANSFORMS_DSA_CALLER_GM_DISJOINTNESS_H_

#include <cstddef>
#include <memory>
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

  std::vector<std::pair<size_t, size_t>> Prove(const FunctionPtr& callee, const Var* destination,
                                               const std::unordered_set<const Var*>& loads);

 private:
  class Index;
  ProgramPtr program_;
  std::unique_ptr<Index> index_;
};

}  // namespace pypto::ir::dsa_adapter
#endif  // PYPTO_IR_TRANSFORMS_DSA_CALLER_GM_DISJOINTNESS_H_
