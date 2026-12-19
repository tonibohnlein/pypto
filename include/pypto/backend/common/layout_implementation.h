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

#ifndef PYPTO_BACKEND_COMMON_LAYOUT_IMPLEMENTATION_H_
#define PYPTO_BACKEND_COMMON_LAYOUT_IMPLEMENTATION_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <tuple>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/layout_access.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/type.h"

namespace pypto::backend::layout {

struct Representation {
  ir::MemorySpace space;
  ir::TileLayout block;
  ir::TileLayout scatter;
  uint64_t fractal;
  // Distance between consecutive physical runs in bytes. Zero uses the
  // canonical pitch of the layout.
  uint64_t pitch_bytes = 0;
  ir::PadValue pad = ir::PadValue::null;
  ir::CompactMode compact = ir::CompactMode::null;

  [[nodiscard]] bool SameAddressing(const Representation& other) const {
    return std::tie(block, scatter, fractal, pitch_bytes, pad, compact) ==
           std::tie(other.block, other.scatter, other.fractal, other.pitch_bytes, other.pad, other.compact);
  }
  [[nodiscard]] bool operator==(const Representation& other) const {
    return space == other.space && SameAddressing(other);
  }
};

struct TensorFacts {
  Representation declared;
  DataType dtype;
  std::array<uint64_t, 2> shape;
  std::array<uint64_t, 2> valid;
  bool fresh;
};

struct InputPort {
  Representation layout;
  bool native = false;
  // Absent means any authorized source. Otherwise list every accepted
  // source, including identity if original backing is also accepted.
  std::optional<std::vector<Representation>> sources;
};

enum class WorkKind { Pointwise, Transfer, Repack, ByteCopy };

struct Estimate {
  double setup_once;
  double recurring_cycles;
};

enum class Lowering { Explicit, KeepOriginal };
struct Work {
  WorkKind kind;
  uint64_t elements;  ///< Logical elements processed.
  uint64_t runs;      ///< Contiguous physical runs, or zero if not estimated.
  uint64_t source_pitch_bytes = 0;
  uint64_t destination_pitch_bytes = 0;
  // A private adapter changes the execution layout of this original slot.
  // Shared copies and the main operation use the frozen bindings.
  std::optional<size_t> argument;
  std::optional<Representation> execution_layout;
  std::optional<ir::ObjectKind> scalar_op;
  // Explicit actions use the named work and frozen operand/output layouts.
  // KeepOriginal executes the existing call with any frozen adapted inputs.
  Lowering lowering = Lowering::Explicit;
  // Unweighted cycle estimate. An absent estimate makes the recipe unusable.
  std::optional<Estimate> estimate = std::nullopt;
};

struct Temporary {
  ir::MemorySpace space;
  uint64_t bytes;
  size_t first_action;
  size_t last_action;  ///< Inclusive offsets within this recipe.
  std::optional<size_t> adapted_argument;
};

struct ResultStorage {
  // The additional owned footprint in the result's memory space, if proved.
  std::optional<uint64_t> bytes;
  // A FIFO receipt or another borrowed tile establishes no local allocation
  // size. Capacity for this space still needs independent reservation evidence.
  bool borrowed = false;
};

struct Recipe {
  std::vector<Work> actions;
  ResultStorage output;
  // An empty vector proves zero scratch. An absent answer leaves scratch unknown.
  std::optional<std::vector<Temporary>> temporaries;
};

struct Offer {
  std::vector<InputPort> inputs;
  Representation output;
  Recipe recipe;
  bool declared = false;
  std::vector<size_t> disjoint_output_args;
};

struct ExecutionContext {
  ir::FunctionType function_type;
  std::optional<int> split_axis;
  bool has_split_aiv = false;
};

struct OperandFacts {
  std::optional<TensorFacts> tensor;
  ir::CallPtr definition;
  bool initialized = false;
};

struct OperationFacts {
  std::optional<ir::auto_layout::SiteAccess> access;
  std::optional<TensorFacts> output;
  // Indexed by original call argument. Missing facts leave that operand unknown.
  std::vector<OperandFacts> inputs;
  ExecutionContext context;
};

struct PlacementFacts {
  ir::VarPtr source;
  ExecutionContext context;
};

struct OrdinaryEvidence {
  ResultStorage output;
  bool zero_extra_scratch = false;
};

struct OperationDescription {
  OrdinaryEvidence ordinary;
  std::vector<Offer> offers;
};

}  // namespace pypto::backend::layout

namespace pypto::backend {

/// Optional backend extension. Descriptions are pure queries; all returned
/// evidence is owned by the instance builder after the query finishes.
struct LayoutImplementation {
  /// The result is null for a call whose value is discarded.
  std::function<layout::OperationDescription(const ir::CallPtr&, const ir::VarPtr&,
                                             const layout::OperationFacts&)>
      DescribeOperation;
  std::function<std::optional<layout::Recipe>(const layout::TensorFacts&, const layout::Representation&,
                                              const layout::Representation&, const layout::PlacementFacts&)>
      DescribeConversion;
};

}  // namespace pypto::backend

#endif  // PYPTO_BACKEND_COMMON_LAYOUT_IMPLEMENTATION_H_
