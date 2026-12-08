/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef PYPTO_IR_TRANSFORMS_DSA_CALLER_GM_DISJOINTNESS_H_
#define PYPTO_IR_TRANSFORMS_DSA_CALLER_GM_DISJOINTNESS_H_

#include <cstddef>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/program.h"

namespace pypto::ir::dsa_adapter {

// Returns (store, load) formal indices for the queried direct GM bases only.
// Evidence is scoped to calls in this Program; absent callers supply no facts.
std::vector<std::pair<size_t, size_t>> ProveCallerGmDisjointness(const ProgramPtr& program,
                                                                 const FunctionPtr& callee,
                                                                 const Var* destination,
                                                                 const std::unordered_set<const Var*>& loads);

}  // namespace pypto::ir::dsa_adapter
#endif  // PYPTO_IR_TRANSFORMS_DSA_CALLER_GM_DISJOINTNESS_H_
