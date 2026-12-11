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

#ifndef PYPTO_BACKEND_COMMON_OPERATION_COST_H_
#define PYPTO_BACKEND_COMMON_OPERATION_COST_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/ir/cast_saturation.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/type.h"

namespace pypto::backend {

enum class OperationCostFamily { Pointwise, Broadcast, Cast, Transpose, View, Repack, Handoff };
enum class OperationCostRecipe { NativeTile, FlatTranspose, MetadataView, Repack, RegisterProducer, Handoff };
enum class OperationCostOwner {
  Core,
  PrivateInput,
  PrivateOutput,
  SharedConversion,
  Handoff,
  RegisterProducer
};
enum class OperationCostMiss { None, NoHandler, UnknownLowering, ProfileMismatch, InvalidEstimate };
enum class OperationCostSource { Analytical, UpstreamFit, Override };
enum class OperationCostScope { Component, WholeRoute, WholeLeaf };

/// Type and geometry at the priced instruction. Static logical axes may differ from the
/// two-dimensional PTO tile extents (for example, at the row view before a transpose).
struct OperationCostOperand {
  DataType dtype = DataType::FP16;
  std::optional<ir::MemorySpace> space;
  std::optional<std::vector<int64_t>> logical_extents;
  std::optional<std::vector<int64_t>> physical_extents;
  std::optional<std::vector<int64_t>> valid_extents;
  std::optional<std::vector<int64_t>> strides_in_elements;
  std::optional<int64_t> offset_in_elements;
  ir::TileLayout blayout = ir::TileLayout::row_major;
  ir::TileLayout slayout = ir::TileLayout::none_box;
  uint64_t fractal = 512;
  ir::CompactMode compact = ir::CompactMode::null;
  ir::PadValue pad = ir::PadValue::null;
};

enum class OperationCostBroadcastAxis { Rows, Columns };
// PTO tile.cast uses the same integer mode ordering.
enum class OperationCostRounding { None, Rint, Round, Floor, Ceil, Trunc, Odd, CastRint };

struct OperationCostQuery {
  std::string target_arch;
  std::string opcode;
  OperationCostFamily family = OperationCostFamily::Pointwise;
  OperationCostRecipe recipe = OperationCostRecipe::NativeTile;
  OperationCostOwner owner = OperationCostOwner::Core;
  std::vector<OperationCostOperand> inputs;
  std::vector<OperationCostOperand> outputs;
  std::optional<OperationCostBroadcastAxis> broadcast_axis;
  std::optional<OperationCostRounding> rounding;
  std::optional<ir::SaturationMode> saturation;
  // Whether the selected VF lowers with a row loop. A full runtime valid
  // window does not make the PTO type's valid columns compile-time constants.
  std::optional<bool> row_loop;
  std::optional<bool> split_fifo;
  std::optional<int64_t> invocations;
  std::optional<int64_t> producer_invocations;
  // False when later lowering can change the instruction or its operands.
  bool lowering_known = true;
};

struct OperationCostEvidence {
  OperationCostSource source = OperationCostSource::Analytical;
  OperationCostScope scope = OperationCostScope::Component;
  std::string profile;
  std::string revision;
  // A provider can qualify absolute comparisons between matched configurations
  // by giving them the same nonempty basis. Profiles can differ within a basis.
  std::string comparison_basis;
};

struct OperationCycleEstimate {
  double cycles = 0.0;
  // Absent leaves the current issue accounting in place.
  std::optional<double> issue_cycles;
  OperationCostEvidence evidence;
};

/// Route comparisons do not themselves price any instruction. They carry their
/// measured units and the matching protocol alongside the difference.
struct OperationRelativeRanking {
  enum class Units { Cycles, Nanoseconds, Ratio };
  Units units;
  double difference;
  std::optional<double> uncertainty;
  OperationCostEvidence evidence;
};

struct OperationPriceAttempt {
  OperationCostMiss miss = OperationCostMiss::NoHandler;
  std::optional<OperationCycleEstimate> estimate;
  std::optional<OperationRelativeRanking> ranking = std::nullopt;
};

/// Optional immutable Backend extension. Registration happens at construction,
/// and a miss on an exact opcode can proceed to the lowered family.
class OperationCostRegistry {
 public:
  using Handler = std::function<OperationPriceAttempt(const OperationCostQuery&)>;
  struct OpcodeRegistration {
    std::string opcode;
    Handler handler;
  };
  struct FamilyRegistration {
    OperationCostFamily family;
    Handler handler;
  };

  OperationCostRegistry(std::vector<OpcodeRegistration> opcodes, std::vector<FamilyRegistration> families);
  [[nodiscard]] OperationPriceAttempt TryPrice(const OperationCostQuery& query) const;

 private:
  std::unordered_map<std::string, Handler> opcodes_;
  std::unordered_map<OperationCostFamily, Handler> families_;
};

[[nodiscard]] std::string_view OperationCostMissName(OperationCostMiss miss);
[[nodiscard]] std::string_view OperationCostOwnerName(OperationCostOwner owner);

}  // namespace pypto::backend

#endif  // PYPTO_BACKEND_COMMON_OPERATION_COST_H_
