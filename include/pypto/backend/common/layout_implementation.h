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
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/layout_access.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/program.h"
#include "pypto/ir/type.h"

namespace pypto::ir::layout_analysis {
struct LayoutAnalysis;
}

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
  // When set, this reader needs a distinct owned allocation with this physical
  // extent in the requested descriptor. A borrowed or alias result cannot supply it.
  std::optional<uint64_t> owned_bytes = std::nullopt;
};

enum class WorkKind { Pointwise, Transfer, Repack, ByteCopy, View };

struct Estimate {
  double setup_once;
  double recurring_cycles;
};

enum class Lowering { Explicit, KeepOriginal, Configured };

struct Work {
  WorkKind kind;  ///< Label for pricing and diagnostics, independent of the binding.
  // A private adapter consumes the current binding of this original slot.
  // The next adapter for the slot, or the main action, consumes its result.
  std::optional<size_t> argument;
  std::optional<Representation> execution_layout;
  // Explicit actions supply a checked binding or are modeled inside the retained
  // ordinary lowering. KeepOriginal executes the existing call with selected inputs.
  Lowering lowering = Lowering::Explicit;
  // Unweighted cycle estimate. An absent estimate prevents cost comparison.
  // A checked executable recipe may still be required by ordinary lowering.
  std::optional<Estimate> estimate = std::nullopt;
  // A checked conversion or retained operation can supply a call template
  // with one source operand. Binding preserves the frozen result and attrs.
  // A retained operation may add a backend marker to its original call.
  ir::CallPtr call_template = nullptr;
  // A transfer can land in a borrowed FIFO receipt before delivering its
  // owned final result. Its actual reservation belongs to the transport.
  std::optional<ir::MemorySpace> borrowed_receipt = std::nullopt;
  // Exact result descriptor of a checked ordinary backend configuration.
  ir::TileTypePtr configured_result = nullptr;
  // Destination fields the operator authorizes the binder to supply when
  // absent or the registry proves it was inferred by the compiler. An
  // authored field remains pinned. Other kwargs and attributes are carried
  // from the original invocation.
  std::vector<std::pair<std::string, ir::TileLayout>> layout_kwargs = {};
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

// A candidate changes the descriptor of an existing external result. The
// target checks the protocol and release anchor on both snapshots.
struct ExternalResultProof {
  ir::VarPtr backing;
  ir::FunctionPtr domain;
  ir::MemorySpace space;
  uint64_t reservation_bytes;  ///< Total reservation in this domain and space.
  uint64_t covered_bytes;      ///< Actual extent reserved for this backing.
  uint64_t readable_bytes;     ///< Initialized address extent in this backing.
  std::string protocol;
  ir::StmtPtr release_after;

  // Rebinding creates new SSA anchors. Their identities are checked
  // separately from the physical storage and transport contracts.
  [[nodiscard]] bool SameStorage(const ExternalResultProof& other) const {
    return std::tie(space, reservation_bytes, covered_bytes, readable_bytes, protocol) ==
           std::tie(other.space, other.reservation_bytes, other.covered_bytes, other.readable_bytes,
                    other.protocol);
  }
};

// A target-owned, fully typed expansion for one conversion action.
struct CopyExpansion {
  ir::VarPtr source;
  std::vector<ir::AssignStmtPtr> statements;
  ir::VarPtr backing;  ///< The final result may be a view of this owned allocation.
  std::vector<ir::VarPtr> scratch;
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
  std::optional<ExternalResultProof> changed_external_result = std::nullopt;
  std::optional<CopyExpansion> expanded_copy = std::nullopt;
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
  bool independent_device_entry = false;  ///< The program inventory proves an uncoupled device entry.
  bool uses_pypto_planner = false;        ///< An active pipeline uses PyPTO for this function.
  bool buffer_may_select = false;         ///< The function policy permits prospective selection.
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
  // The external proof grants this occurrence's ordinary read on the original
  // backing and release. It cannot establish a new configured reader.
  bool ordinary_external_read = false;
};

struct OperationFacts {
  std::optional<ir::SiteAccess> access;
  std::optional<TensorFacts> output;
  // Indexed by original call argument. Missing facts leave that operand unknown.
  std::vector<OperandFacts> inputs;
  ExecutionContext context;
  bool load_initialized = false;
  bool retained_load_initialized = false;  ///< Only the original GM read at its existing site is proved.
  bool ordinary_only = false;
  // A structural reader query cannot rely on speculative publication of
  // configured operands. Only the per-argument read contract is consumed.
  bool configured_reader_query = false;
  // The current ordinary invocation with its original ordered operands
  // produces this initialized external payload. This proof does not
  // authorize changing the operands or publishing them as initialized.
  const ExternalResultProof* ordinary_external = nullptr;
};

struct PlacementFacts {
  // Source describes the actual produced layout. The separate TensorFacts
  // argument to DescribeConversion still describes the authored result.
  ir::VarPtr source;
  ExecutionContext context;
  std::optional<ResultStorage> source_storage = std::nullopt;
  // Borrowed storage remains external even when its read extent is proved.
  const ExternalResultProof* external_source = nullptr;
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
  // Indexed by the call's original argument positions. An empty vector
  // makes no claims. Data initialization and use identity are separate.
  std::vector<bool> direct_configured_inputs;
};

struct ConfiguredOrdinaryEvidence {
  OrdinaryEvidence ordinary;
  // These bytes and workspace require the authored configured writer to
  // remain executable in the final program.
  bool configured_writer = false;
};

struct OperationDescription {
  OrdinaryEvidence ordinary;
  std::vector<Offer> offers;
};

struct ExternalStorageSite {
  ir::StmtPtr statement;
  ir::ExprPtr invocation;
  bool opaque_execution;
};

struct ExternalStorageReservation {
  // Total reservation for the requested domain and space, counted once.
  std::optional<uint64_t> bytes;
  // Keys are direct SSA results of sites in the supplied snapshot.
  std::vector<const ir::Var*> covered_backings;
  // True when any unproved portion is confined to the requested domain.
  bool domain_local = false;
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
  std::function<bool(const ir::CallPtr&, const layout::ExecutionContext&)> CanLowerConfiguredOperation = {};
  // One verdict per submitted result, in order. False identifies a reader
  // rejection. An invalid or unattributable invocation returns no verdicts.
  std::function<std::optional<std::vector<bool>>(const ir::ProgramPtr&, const std::vector<ir::VarPtr>&)>
      CheckConfiguredResults = {};
  // Optional overrides for authored configurations and their fallback, in
  // analysis site order. An empty vector means no sites need overrides.
  std::function<std::vector<std::optional<layout::ConfiguredOrdinaryEvidence>>(
      const ir::layout_analysis::LayoutAnalysis&)>
      AnalyzeConfiguredOrdinary = {};
  // A retained template may add one target-owned attribute. The generic
  // binder establishes the original call, operands, and result descriptor.
  // At revalidation facts come from the rebuilt graph without published
  // producer choices. A target must justify any padding reads using current
  // producers if these facts certify only the logical elements.
  std::function<bool(const ir::CallPtr&, const ir::CallPtr&, const ir::VarPtr&,
                     const layout::OperationFacts&)>
      ValidateRetainedConfiguration = {};
  std::function<layout::ExternalStorageReservation(
      const ir::Function&, const std::vector<layout::ExternalStorageSite>&, ir::MemorySpace)>
      DescribeExternalStorage = {};
  // At admission the requested call has the candidate descriptor and the
  // proof refers to the authored snapshot. After rewriting all identities
  // refer to the actual candidate. The target checks exact protocol,
  // release point and access bounds of the particular descriptor and uses.
  std::function<bool(const ir::layout_analysis::LayoutAnalysis&, const ir::CallPtr&,
                     const layout::ExternalResultProof&)>
      ValidateExternalResult = {};

  // A fixed effectful reader with invariant work once it has this input.
  std::function<std::optional<layout::InputPort>(const ir::CallPtr&, const layout::OperationFacts&)>
      DescribeFixedInput = {};

  // Evidence indexed by the original tensor IDs. The target checks the complete
  // domain inventory, current payload, and lifetime of each proved receipt.
  std::function<std::vector<std::optional<layout::ExternalResultProof>>(
      const ir::layout_analysis::LayoutAnalysis&)>
      DescribeOrdinaryExternalInputs = {};

  // Structural binding query for preserving an authored configured result
  // while rebuilding a call. Execution and storage checks happen later.
  std::function<bool(const ir::CallPtr&)> HasAuthoredResultBinding = {};

  [[nodiscard]] bool SupportsConfiguredLowering() const {
    return CanLowerConfiguredOperation && CheckConfiguredResults;
  }
};

}  // namespace pypto::backend

#endif  // PYPTO_BACKEND_COMMON_LAYOUT_IMPLEMENTATION_H_
