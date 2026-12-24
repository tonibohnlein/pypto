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

enum class WorkKind { Pointwise, Transfer, Repack, ByteCopy, View };

struct Estimate {
  double setup_once;
  double recurring_cycles;
};

enum class Lowering { Explicit, KeepOriginal };

// Reserved metadata on a checked retained-call template. The target owns
// the meaning. Keep the existing spelling for serialized pass snapshots.
inline constexpr const char* kAttrRetainedLayoutHint = "auto_layout_direct_flat_transfer";
struct Work {
  WorkKind kind;  ///< Label for pricing and diagnostics, independent of the binding.
  // A private adapter consumes the current binding of this original slot.
  // The next adapter for the slot, or the main action, consumes its result.
  std::optional<size_t> argument;
  std::optional<Representation> execution_layout;
  std::optional<ir::ObjectKind> scalar_op;
  // Explicit actions supply a checked binding or are modeled inside the retained
  // ordinary lowering. KeepOriginal executes the existing call with selected inputs.
  Lowering lowering = Lowering::Explicit;
  // Unweighted cycle estimate. An absent estimate makes the recipe unusable.
  std::optional<Estimate> estimate = std::nullopt;
  // An explicit writer writes its final InOut formal.
  // The binder allocates that destination, then aliases the result to it.
  ir::FunctionPtr vf = nullptr;
  // A checked conversion or retained operation can supply a call template
  // with one source operand. Binding preserves the frozen result and attrs.
  // A retained operation may add a backend marker to its original call.
  ir::CallPtr call_template = nullptr;
  // A transfer can land in a borrowed FIFO receipt before delivering its
  // owned final result. Its actual reservation belongs to the transport.
  std::optional<ir::MemorySpace> borrowed_receipt = std::nullopt;
  // An explicit writer without a scalar_op binds to the immutable invocation
  // for which the backend checked native arithmetic equivalence.
  ir::CallPtr original_call = nullptr;
};

struct Temporary {
  ir::MemorySpace space;
  uint64_t bytes;
  size_t first_action;
  size_t last_action;  ///< Inclusive offsets within this recipe.
  // For an adapter result, first_action writes it and last_action reads it.
  // Other temporaries are reserved workspace for the specified interval.
  std::optional<size_t> adapted_argument;
};

struct ResultStorage {
  // The additional owned footprint in the result's memory space, if proved.
  std::optional<uint64_t> bytes;
  // A FIFO receipt or another borrowed tile establishes no local allocation
  // size. Capacity for this space still needs independent reservation evidence.
  bool borrowed = false;
  // The result shares the backing of the Tile in this original argument slot.
  std::optional<size_t> alias_argument = std::nullopt;

  [[nodiscard]] bool operator==(const ResultStorage& other) const {
    return std::tie(bytes, borrowed, alias_argument) ==
           std::tie(other.bytes, other.borrowed, other.alias_argument);
  }
};

struct Recipe {
  std::vector<Work> actions;
  ResultStorage output;
  // An empty vector proves zero scratch. An absent answer leaves scratch unknown.
  std::optional<std::vector<Temporary>> temporaries;
  // The complete recipe reads only proved input data and defines the entire
  // valid destination domain. Allocation, scratch and pricing are separate.
  bool proves_valid_access = false;
  // The original SSA result when the target proves this recipe keeps its
  // external backing, descriptor, and protocol. The result's bytes alone
  // cannot establish that the backing or release point is unchanged.
  ir::VarPtr preserved_external_result = nullptr;
};

struct Offer {
  std::vector<InputPort> inputs;  ///< Projected Tile data in original argument order.
  Representation output;
  Recipe recipe;
  bool declared = false;
  std::vector<size_t> disjoint_output_args;
};

struct ExecutionContext {
  ir::FunctionType function_type;
  std::optional<int> split_axis;
  bool has_split_aiv = false;
  bool addressed_vf = false;
  bool buffer_may_select = false;  ///< The function policy permits prospective selection.
  bool buffer_selected = false;
  bool aligns_cast_vectors = false;  ///< Allocation can pad Vec pitches using other casts in the function.
};

enum class OperandInitialization { Unproved, Logical, Defined };

struct OperandFacts {
  std::optional<TensorFacts> tensor;
  ir::CallPtr definition;
  // Logical coverage can describe retained execution. A new read also needs
  // a defined producer result and its own physical access proof.
  OperandInitialization initialization = OperandInitialization::Unproved;
  bool full_padding = false;           ///< The unchanged view refers to the current full pad definition.
  bool aliases_owned_tile = false;     ///< An unbound non-window alias of a fresh allocation.
  bool independent_full_load = false;  ///< Current full coverage from the original GM window.
};

struct OperationFacts {
  std::optional<ir::SiteAccess> access;
  std::optional<TensorFacts> output;
  // Indexed by original call argument. Missing facts leave that operand unknown.
  std::vector<OperandFacts> inputs;
  ExecutionContext context;
  bool load_initialized = false;
  bool retained_load_initialized = false;  ///< Only the original GM read at its existing site is proved.
};

struct PlacementFacts {
  ir::VarPtr source;
  ExecutionContext context;
};

struct FixedWorkspace {
  std::optional<ir::MemorySpace> space;
  uint64_t bytes = 0;
};

struct FixedSiteMemory {
  // Absent means unknown. Zero bytes need no space; a positive bound is
  // valid only for nonoverlapping execution at the original site.
  std::optional<FixedWorkspace> workspace;
  std::optional<ir::MemorySpace> borrowed_receipt;
};

inline constexpr FixedSiteMemory kNoExtraWorkspace{FixedWorkspace{}, std::nullopt};

struct OrdinaryEvidence {
  ResultStorage output;
  FixedSiteMemory memory;
  // Given defined inputs, the actual unchanged binding defines the declared
  // valid elements. This guarantees neither padding nor a new read footprint.
  bool defines_valid_result = false;
  // The unchanged native binding only reads this original argument and
  // writes a distinct result. This is not permission to insert a read.
  std::optional<size_t> fixed_read_only_input = std::nullopt;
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
