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

#ifndef PYPTO_SRC_IR_TRANSFORMS_DSA_ACCESS_FOOTPRINT_H_
#define PYPTO_SRC_IR_TRANSFORMS_DSA_ACCESS_FOOTPRINT_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "operation_effects.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/utils/buffer_view_analysis.h"

namespace pypto::ir::dsa_adapter {

enum class Direction { Read, Write };
struct VisitFacts {
  // Values are scoped to one occurrence. Names do not establish SSA identity.
  std::unordered_map<const Expr*, int64_t> values;
};

struct StorageRef {
  std::optional<MemorySpace> space;
  VarPtr base;
};

// count half-open intervals of width bytes, spaced pitch bytes apart,
// starting at offset relative to the allocation base.
struct ByteRun {
  uint64_t offset;
  uint64_t count;
  uint64_t pitch;
  uint64_t width;
};

struct PhysicalAccess {
  StorageRef storage;
  // Unknown coverage is nullopt. An engaged empty vector proves no access.
  std::optional<std::vector<ByteRun>> bytes;
};

// Validate the complete union before returning any part of it.
std::optional<std::vector<ByteRun>> ExactRuns(uint64_t extent, std::vector<ByteRun> runs);

using AllocationExtents = std::unordered_map<const Var*, uint64_t>;
AllocationExtents IndexAllocationExtents(const AllocationPlan& plan);

struct VecWindow {
  // The emitter's origin for subviews. Validity belongs to a descriptor,
  // and physical storage belongs to the MemRef base.
  const Var* native_root;
  std::array<uint64_t, 2> shape;
  std::array<uint64_t, 2> valid;
  uint64_t offset;
  uint64_t pitch;
};

class FootprintAnalysis {
 public:
  // Use the same backend and function scope as CollectOperationSites.
  FootprintAnalysis(const backend::Backend& backend, const FunctionPtr& function,
                    const std::vector<OperationSite>& sites, AllocationExtents extents);

  // Same alias-checked storage as Describe, without evaluating byte geometry.
  StorageRef Storage(const OperationSite& site, const SlotEffects& slot) const;
  PhysicalAccess Describe(const OperationSite& site, const SlotEffects& slot, Direction direction,
                          const VisitFacts& visit) const;

  bool WholeLocal(const TileTypePtr& tile, const PhysicalAccess& access) const;
  std::optional<uint64_t> LocalExtent(const TileTypePtr& tile) const;
  bool LocalDeclaration(const TileTypePtr& tile) const;
  bool NativeDsaRP() const { return dsa_rp_; }

 private:
  struct WindowDefinition {
    CallPtr call;
    BufferViewAnalysis::View native;
    const Var* descriptor;
    std::optional<VecWindow> fixed;
    bool local_dense = false;
    bool vector_result = false;
  };

  std::optional<VecWindow> ResolveWindow(const VarPtr& value, const VisitFacts& visit, unsigned depth) const;
  std::optional<VecWindow> SpecialVecWindow(const OperationSite& site, const CallPtr& call,
                                            const BufferViewAnalysis::View& native) const;
  std::optional<std::vector<ByteRun>> SpecialVecAccess(const OperationSite& site, const CallPtr& call,
                                                       const SlotEffects& slot, Direction direction) const;
  bool LiveDescriptor(const WindowDefinition& handle) const;
  std::optional<std::vector<ByteRun>> RowReduction(const OperationSite& site, const CallPtr& call,
                                                   const SlotEffects& slot, Direction direction,
                                                   const VisitFacts& visit) const;
  std::optional<std::vector<ByteRun>> BoxedAccess(const OperationSite& site, const SlotEffects& slot,
                                                  Direction direction, const VisitFacts& visit) const;

  const backend::Backend& backend_;
  const AllocationExtents extents_;
  bool native_a2a3_;
  bool dsa_rp_;
  std::unordered_map<const Var*, MemorySpace> local_bases_;
  std::unordered_map<const Var*, ExprPtr> definitions_;
  std::unordered_set<const Var*> runtime_origins_;
  std::unordered_map<const Var*, WindowDefinition> windows_;
  std::unordered_set<MemorySpace> mutable_spaces_;
  std::unordered_map<const Var*, size_t> descriptor_updates_;
  std::unordered_set<const Var*> mutable_descriptors_;
  bool unresolved_vec_mutation_ = false;
  std::unordered_set<const Var*> uncertain_roots_;
};

}  // namespace pypto::ir::dsa_adapter

#endif  // PYPTO_SRC_IR_TRANSFORMS_DSA_ACCESS_FOOTPRINT_H_
