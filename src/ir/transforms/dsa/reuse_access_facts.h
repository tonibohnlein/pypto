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

#ifndef SRC_IR_TRANSFORMS_DSA_REUSE_ACCESS_FACTS_H_
#define SRC_IR_TRANSFORMS_DSA_REUSE_ACCESS_FACTS_H_

#include <cstddef>
#include <cstdint>
#include <optional>

#include "pypto/backend/ascend/ascend_tile_access.h"
#include "pypto/ir/transforms/utils/physical_access.h"

namespace pypto::ir::dsa_adapter::reuse_access {

using physical::AccessKind;
using physical::ByteSpan;
using physical::OperandPosition;

enum class IterationRelation { Forward, LaterVisit, NextIteration };

// The explicit ND store proof applies to a whole allocation. Unknown or failed
// proofs carry no byte range; the diagnostic label is rendered only at output.
enum class ExplicitStoreStatus : uint8_t {
  NotEvaluated,
  FixpipeControl,
  AtomicStore,
  UnsupportedStoreRoute,
  NonDenseNdDestination,
  PackedOrMismatchedDtype,
  UnsupportedPartitionSignature,
  PartialOrDynamicValidity,
  NonStaticPartition,
  PartitionOutOfBounds,
  PartitionShapeMismatch,
  UnprovedDenseVecProvenance,
  UnalignedDmaRows,
  ProvedWholeContiguousNdStore,
};

struct ExplicitStoreAccess {
  ExplicitStoreStatus status = ExplicitStoreStatus::NotEvaluated;
  uint64_t byte_size = 0;

  [[nodiscard]] bool proved() const { return status == ExplicitStoreStatus::ProvedWholeContiguousNdStore; }
};

enum class PayloadCoverage : uint8_t { Unknown, Bounded, Whole };

enum class VectorOperandRole : uint8_t { Descriptor, Payload, Result };

struct VectorOperandFact {
  VectorOperandRole role;
  PayloadCoverage coverage;

  [[nodiscard]] bool descriptor() const { return role == VectorOperandRole::Descriptor; }
  [[nodiscard]] bool whole() const { return coverage == PayloadCoverage::Whole; }
};

// A native writer with complete effects and full static geometry. Runtime
// descriptor validity and issue independence are checked at the actual site.
struct VectorOverwrite {
  bool reads_inputs;
  bool declares_descriptor;
  // Preserve earlier reservations and winners while admitting new evidence.
  bool extension;
};

// The statement node is stable for the duration of a function analysis; it is
// independent of the optional, pair-filtered diagnostic access vector.
struct Site {
  size_t statement;
  // Distinguishes multiple executable expressions hosted by one statement.
  size_t expression;
  OperandPosition position;
  size_t operand;
  AccessKind phase;
};

// Facts describe one operand occurrence, not a merged statement or a root.
// A missing range is unknown, not an empty access. Ranges are root-relative.
struct Occurrence {
  Site site;
  size_t interval;
  ExplicitStoreAccess store;
  std::optional<VectorOperandFact> vector_role;
  std::optional<ByteSpan> whole_bytes;
  std::optional<ByteSpan> directional_bytes;
  bool directional_dma = false;
  bool exact = false;
  bool metadata = false;
  bool supported = false;
  backend::TileAccessRule native{};
  std::optional<VectorOverwrite> overwrite = std::nullopt;
};

}  // namespace pypto::ir::dsa_adapter::reuse_access
#endif  // SRC_IR_TRANSFORMS_DSA_REUSE_ACCESS_FACTS_H_
