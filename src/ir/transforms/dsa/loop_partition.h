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

#ifndef PYPTO_SRC_IR_TRANSFORMS_DSA_LOOP_PARTITION_H_
#define PYPTO_SRC_IR_TRANSFORMS_DSA_LOOP_PARTITION_H_

#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <unordered_map>

#include "execution_native.h"
#include "pypto/ir/expr.h"

namespace pypto::ir::dsa_adapter {

struct ExecutionControl;

struct IndexRange {
  const Var* parameter;
  int64_t lo;
  int64_t hi;
};

/// Invert low <= value <= high through checked, monotone INDEX arithmetic.
/// A supported expression with no feasible input returns lo > hi.
/// An unsupported expression or a non-parameter leaf returns nullopt.
std::optional<IndexRange> ConstrainIndex(const ExprPtr& value, int64_t low, int64_t high,
                                         const NativeExecution& native);

// A repeated loop-header state may be reused only while the observed
// induction-variable uses repeat as well. The caller checks all other facts.
class LoopPartitions {
 public:
  LoopPartitions(const ExecutionControl& control, const NativeExecution& native);

  /// For a proposed cycle of signed length delta in IV units, return the
  /// first progression value strictly past current that may change the
  /// transfer, or INT64_MAX/MIN if none. nullopt forbids acceleration.
  std::optional<int64_t> Boundary(const Var* iv, int64_t current, int64_t step, int64_t delta) const;

  // Can control be proved to reach the continuation even if all
  // loop-carried facts are lost?
  bool HasContinuation(const Var* iv) const;

  // Effects in the entire possible body, independent of fallthrough.
  EffectFlags Effects(const Var* iv) const;

 private:
  struct Partition {
    bool continuation = false;
    EffectFlags effects;
    std::set<int64_t> cuts;  // First integer of each new guard region.
    int64_t period = 1;      // Zero for an unsupported use.
    int64_t low = std::numeric_limits<int64_t>::min();
    int64_t high = std::numeric_limits<int64_t>::max();
  };
  std::unordered_map<const Var*, Partition> partitions_;
  ExecutionDiagnostics& diagnostics_;
};

}  // namespace pypto::ir::dsa_adapter

#endif  // PYPTO_SRC_IR_TRANSFORMS_DSA_LOOP_PARTITION_H_
