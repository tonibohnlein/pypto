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

#ifndef SRC_IR_TRANSFORMS_AUTO_LAYOUT_NZ_REGISTER_PRODUCER_H_
#define SRC_IR_TRANSFORMS_AUTO_LAYOUT_NZ_REGISTER_PRODUCER_H_

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "pypto/backend/ascend/ascend_layout_spec.h"
#include "pypto/ir/program.h"
#include "pypto/ir/transforms/auto_layout/model.h"
#include "src/ir/transforms/utils/split_fifo_slots.h"

namespace pypto::ir::auto_layout {
// One rectangular hardware-loop nest covering the entire private destination.
struct DenseRegisterStore {
  VarPtr formal;
  CallPtr call;
  VarPtr result;
  VarPtr row;
  VarPtr chunk;
  VarPtr mask;
  int64_t lanes = 0;
};

/// Native tile op (e.g. tile.cast or tile.col_expand_mul) replaced by a synthesized VF helper.
struct NativeTileRecipe {
  CallPtr tile_producer;
};

/// Existing 2-D VF with reg.store block-stride rewrite already applied for plain NZ.
struct Register2DVfRecipe {
  FunctionPtr nz_producer;
};

/// 1-D flat-cast VF returning a 1-D tile followed by a tile.reshape collapse.
struct FlatCastVfRecipe {
  FunctionPtr vf;
  VarPtr returned;
  VarPtr reshaped;
  int64_t cast_stores = 0;
};

/// Rectangular hardware-loop VF writing a flat alias of a 2-D tile.create.
struct DenseStoreVfRecipe {
  FunctionPtr vf;
  VarPtr flat_argument;
  DenseRegisterStore store;
};

using ProducerRecipe =
    std::variant<NativeTileRecipe, Register2DVfRecipe, FlatCastVfRecipe, DenseStoreVfRecipe>;

struct AivInsertEndpoint {};

struct UnsplitFifoEndpoint {};

struct SplitFifoEndpoint {
  TileTypePtr joined_slot;
};

using HandoffEndpoint = std::variant<AivInsertEndpoint, UnsplitFifoEndpoint, SplitFifoEndpoint>;

struct NzRegisterProducerPlan {
  VarPtr allocation;
  TileTypePtr nz_type;
  TileTypePtr padded_type;
  // Executed stores per producer call, grouped by register lanes.
  std::map<int64_t, double> stores;
  bool all_lanes_active = true;
  ProducerRecipe recipe;
  HandoffEndpoint endpoint;
};

/// One executable physical output representation advertised for a producer.
struct ProducerImplementation {
  LayoutSpec output_layout;
  TileTypePtr output_type;
  bool requires_row_major_producer = false;
  // True when all register lanes are active and executed store counts per lane width are known.
  bool has_store_evidence = false;
  std::map<int64_t, double> stores;
};

/// Advertised direct-write capabilities and writeback binding for a handoff producer.
struct ProducerCapabilities {
  std::shared_ptr<const NzRegisterProducerPlan> plan;
  std::vector<ProducerImplementation> implementations;
  // True when direct lowering replaces a modeled tile op whose solver output must stay RowMajorFlat.
  bool requires_row_major_producer = false;
  // True when direct lowering requires a single-use, whole-tile backing in the same execution domain.
  bool requires_single_use_whole_tile = false;
  // True when unpriced/forced selection uses the register-cast physical ranking.
  bool supports_register_cast_ranking = false;
  // Populated for native tile producers replaced by a synthesized VF.
  std::string native_op_name;

  [[nodiscard]] const ProducerImplementation* FindImplementation(const LayoutSpec& layout) const {
    for (const auto& impl : implementations) {
      if (impl.output_layout == layout) return &impl;
    }
    return nullptr;
  }
};

using NzRegisterProducerPlans =
    std::unordered_map<const Call*, std::shared_ptr<const NzRegisterProducerPlan>>;

/// Query the direct-write implementations advertised for a discovered producer plan.
ProducerCapabilities QueryProducerCapabilities(const std::shared_ptr<const NzRegisterProducerPlan>& plan);

/// Query the direct-write implementations advertised at a handoff call site, if any.
std::optional<ProducerCapabilities> QueryProducerCapabilities(const CallPtr& handoff,
                                                              const NzRegisterProducerPlans& plans);

/// Materialize only the producer selected by the solver.
FunctionPtr MaterializeNzRegisterProducer(const NzRegisterProducerPlan& plan, bool padded);

/// Generate the proven native operation with block-strided stores into the FIFO backing.
FunctionPtr BuildNzTileProducer(const std::string& name, const CallPtr& producer,
                                const std::vector<VarPtr>& inputs, const TileTypePtr& dest, const Span& span);

/// Number of contiguous 64-lane stores in an outlined, fully active FP32-to-BF16
/// copy. This describes the existing producer; it grants no permission to rewrite it.
int64_t CountMeasuredRegisterCastStores(const FunctionPtr& vf);

/// Discover direct NZ alternatives on the original IR, before layout selection.
/// When requested, also collect eligible native split repack sites independently of store recognition.
NzRegisterProducerPlans FindNzRegisterProducers(const ProgramPtr& program,
                                                const backend::AscendLayoutSpec& target,
                                                SplitFifoSlots* repack_sites = nullptr);
}  // namespace pypto::ir::auto_layout

#endif  // SRC_IR_TRANSFORMS_AUTO_LAYOUT_NZ_REGISTER_PRODUCER_H_
