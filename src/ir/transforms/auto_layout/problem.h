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

#ifndef PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_PROBLEM_H_
#define PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_PROBLEM_H_

#include <cstdint>
#include <vector>

namespace pypto::ir::auto_layout {

/// IDs are positions in the immutable input. Layouts are local to one value.
using ValueId = uint32_t;
using OpId = uint32_t;
using Assignment = std::vector<uint16_t>;

struct Value {
  // One count per local layout (1–64 layouts). Bit i in native_boundary
  // requires the producer or external source itself to supply layout i.
  std::vector<int> boundary_counts;
  uint16_t default_source = 0;
  uint64_t native_boundary = 0;
  bool single_representation = false;  // All readers must request the same layout.
  // Preweighted cost of one shared copy, indexed by source * count + target.
  // Only the default source or a producer's outputs can supply this value.
  std::vector<double> conversion_costs;
  // One forbidden destination mask per source, or empty if every pair is legal.
  std::vector<uint64_t> forbidden_targets;
};

struct Demand {
  ValueId value;
  uint16_t layout;
  bool native = false;  // A converted copy cannot satisfy this occurrence.
};

struct Choice {
  uint16_t output_layout;
  double cost;  // Weighted for all invocations, including any private copies.
  std::vector<Demand> inputs;
  bool incompatible = false;  // Selecting this choice incurs a violation.
};

struct Operation {
  ValueId output;
  // All choices refer to the same distinct inputs. Repeated demands are legal.
  std::vector<Choice> choices;
};

/// Acyclic, single-output operations. Each value represents one sharing
/// scope. Charge one conversion per distinct requested destination in it.
struct Problem {
  std::vector<Value> values;
  std::vector<Operation> operations;
  // Finite secondary cost for violations. Feasibility always takes precedence.
  double penalty = 1e12;
};

}  // namespace pypto::ir::auto_layout

#endif  // PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_PROBLEM_H_
