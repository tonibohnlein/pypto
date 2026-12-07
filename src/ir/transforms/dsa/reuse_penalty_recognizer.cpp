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

#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"

#include <algorithm>
#include <any>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/utils/buffer_view_analysis.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/lifetime_analysis.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/stmt_dependency_analysis.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto {
namespace ir {
namespace dsa_adapter {
namespace {

// Complexity. Let V be the statements of one InCore function, E its
// dependency edges, D its control nesting depth, A its recorded allocation
// accesses, a_i the accesses of allocation i, k the fixed number of abstract
// access resources (`kResourceCount`), and C the allocation pairs the sweep
// examines.
//
//   access collection + ordering index   O(D * (V + E) + k * (V + E))
//   completion frontiers                 O(sum_i a_i^2)
//   pair enumeration (indexed sweep)     O(B log B + k^2 * C)
//
// The D factor is the per-region dependency graph: one region's construction
// aggregates the uses and defs of each top-level statement's whole subtree, so
// a statement is walked once per enclosing region. The DSL caps nesting well
// below 20, so this is a small constant in practice.
//
// Ordering is answered in O(1) by a chain-cover reachability index rather than
// by per-statement transitive predecessor sets. The frontier scans are
// pairwise because a chain runs through both arms of a branch: reachability
// alone would order two accesses that never execute together, so each pair
// also needs its control paths compared. They run over one entry per
// (resource, control path, byte range), not over every access.
//
// C counts the pairs the sweep *examines*, which is not the number of
// relations it reports: a pair is examined once it shares a memory space, has
// compatible lifetimes, and offers two different resources, and it can still
// be rejected for a separation, a shared statement, or incompatible control
// paths. C is Theta(B^2) in the worst case for B reusable buffers, and so is
// the reported set, which no pair enumeration can beat. The sweep's value is
// that C collapses to near zero when the kernel has no cross-resource reuse,
// where an all-pairs scan would still pay Theta(B^2). Nothing here performs a
// nested scan over IR nodes.

enum class AccessKind : uint8_t {
  Read,
  Write,
};

/// Portable memory classes used to identify an access route. L0A/L0B/L0C stay
/// separate physical arenas; they are merged only in this taxonomy.
enum class MemoryClass : uint8_t {
  External,
  Ub,
  L1,
  L0,
  Scalar,
};

/// Abstract execution resource of one access. Two accesses on distinct
/// resources may execute asynchronously, so physical reuse across them needs a
/// completion handoff.
enum class AccessResource : uint8_t {
  InboundDma,
  OutboundDma,
  L0ToExternal,
  L1ToL0,
  L0ToL1,
  UbToL1,
  L1ToUb,
  UbToL0,
  L0ToUb,
  VectorCompute,
  MatrixCompute,
  ScalarAccess,
};

constexpr size_t kResourceCount = static_cast<size_t>(AccessResource::ScalarAccess) + 1;
constexpr size_t kNoAccessRecord = std::numeric_limits<size_t>::max();
constexpr int64_t kVecBlockBytes = 32;

size_t ResourceIndex(AccessResource resource) { return static_cast<size_t>(resource); }

const char* ResourceName(AccessResource resource) {
  constexpr std::array<const char*, kResourceCount> names = {
      "inbound_dma", "outbound_dma", "l0_to_external", "l1_to_l0",       "l0_to_l1",       "ub_to_l1",
      "l1_to_ub",    "ub_to_l0",     "l0_to_ub",       "vector_compute", "matrix_compute", "scalar_access"};
  return names[ResourceIndex(resource)];
}

struct AccessRoute {
  MemoryClass source = MemoryClass::Scalar;
  MemoryClass destination = MemoryClass::Scalar;
  AccessResource resource = AccessResource::ScalarAccess;
};

struct BranchChoice {
  size_t id = 0;
  bool alternative = false;
  size_t loop_depth = 0;

  bool operator<(const BranchChoice& other) const {
    return std::tie(id, alternative, loop_depth) < std::tie(other.id, other.alternative, other.loop_depth);
  }

  bool operator==(const BranchChoice& other) const {
    return id == other.id && alternative == other.alternative && loop_depth == other.loop_depth;
  }
};

struct AccessEndpoint {
  /// Ordering-index node of the hosting statement.
  size_t node = 0;
  const Stmt* statement = nullptr;
  size_t global_order = 0;
  AccessRoute route;
  MemorySpace memory_space = MemorySpace::ScalarLocal;
  AccessKind access_kind = AccessKind::Read;
  std::vector<BranchChoice> branch_path;
  std::vector<size_t> loop_stack;
  uint64_t byte_offset = 0;
  uint64_t byte_size = 0;
  bool range_known = false;
  bool full_allocation = false;
  size_t record = kNoAccessRecord;
  bool proved_explicit_store = false;
  bool proved_whole_load = false;
  bool exact_operand_role_access = false;
};

struct AllocationAccessSummary {
  std::vector<AccessEndpoint> accesses;
  /// Accesses whose range, evidence, or backend support is not established.
  /// A single one disqualifies the whole allocation from promotion.
  size_t unsupported_accesses = 0;
};

struct OperandRoleUpdate {
  // Legacy charges one unsupported access per touched interval and statement.
  // Replace it only if every role of the interval in that statement is proved.
  size_t resolved_statements = 0;
  std::vector<AccessEndpoint> accesses;
};

// ---------------------------------------------------------------------------
// Chain-cover reachability
// ---------------------------------------------------------------------------

/**
 * @brief O(1) happens-before queries over the statement dependency DAG.
 *
 * Every access-bearing statement carries exactly one abstract resource, and a
 * resource is modelled as one completion-ordered issue chain. Adding that
 * chain order to the dependency edges makes the resources a chain cover of the
 * happens-before order, so one vector clock per node decides an ordering query
 * by reading a single component. Building the index costs O(k * (V + E)).
 *
 * Nodes are created in traversal order and every edge runs from a lower node
 * id to a higher one, so node id order is a linear extension and one forward
 * relaxation pass suffices.
 */
class OrderIndex {
 public:
  static constexpr size_t kNoChain = std::numeric_limits<size_t>::max();

  size_t AddNode() {
    clocks_.emplace_back();
    clocks_.back().fill(0);
    successors_.emplace_back();
    chain_.push_back(kNoChain);
    chain_index_.push_back(0);
    return clocks_.size() - 1;
  }

  void AddEdge(size_t from, size_t to) {
    INTERNAL_CHECK(from < to && to < clocks_.size())
        << "Internal error: DSA ordering edge " << from << " -> " << to << " is not forward";
    successors_[from].push_back(to);
  }

  /// Place a statement on its resource chain. Returns false when the node is
  /// already on a different chain, which the caller must treat as unsupported.
  bool PlaceOnChain(size_t node, size_t chain, size_t index) {
    INTERNAL_CHECK(node < clocks_.size() && chain < kResourceCount)
        << "Internal error: invalid DSA chain placement";
    if (chain_[node] != kNoChain) return chain_[node] == chain;
    chain_[node] = chain;
    chain_index_[node] = index;
    return true;
  }

  void Finalize() {
    for (size_t node = 0; node < clocks_.size(); ++node) {
      if (chain_[node] != kNoChain) {
        auto& own = clocks_[node][chain_[node]];
        own = std::max<uint64_t>(own, chain_index_[node] + 1);
      }
      for (size_t successor : successors_[node]) {
        for (size_t component = 0; component < kResourceCount; ++component) {
          clocks_[successor][component] = std::max(clocks_[successor][component], clocks_[node][component]);
        }
      }
    }
  }

  /// True when the access at `earlier` is guaranteed to finish before the
  /// access at `later` begins. Accesses of one statement are never ordered.
  [[nodiscard]] bool HappensBefore(size_t earlier, size_t later) const {
    if (earlier == later) return false;
    const size_t chain = chain_[earlier];
    if (chain == kNoChain) return false;
    return clocks_[later][chain] > chain_index_[earlier];
  }

  [[nodiscard]] uint64_t ChainIndexOf(size_t node) const { return chain_index_[node]; }

  /// Insert newly proved nodes into the same abstract resource chains.
  /// Existing edges are retained and become redundant where a node is inserted.
  OrderIndex WithAdditionalAccesses(const std::map<size_t, AccessResource>& additions) const {
    OrderIndex augmented = *this;
    std::array<std::optional<size_t>, kResourceCount> last{};
    std::array<uint64_t, kResourceCount> next{};
    for (size_t node = 0; node < chain_.size(); ++node) {
      augmented.clocks_[node].fill(0);
      if (const auto found = additions.find(node); found != additions.end()) {
        INTERNAL_CHECK(chain_[node] == kNoChain || chain_[node] == ResourceIndex(found->second));
        augmented.chain_[node] = ResourceIndex(found->second);
      }
      const size_t resource = augmented.chain_[node];
      if (resource == kNoChain) continue;
      augmented.chain_index_[node] = next[resource]++;
      if (last[resource]) augmented.AddEdge(*last[resource], node);
      last[resource] = node;
    }
    augmented.Finalize();
    return augmented;
  }

 private:
  std::vector<std::array<uint64_t, kResourceCount>> clocks_;
  std::vector<std::vector<size_t>> successors_;
  std::vector<size_t> chain_;
  std::vector<uint64_t> chain_index_;
};

// ---------------------------------------------------------------------------
// Route classification
// ---------------------------------------------------------------------------

std::optional<MemorySpace> GetMemorySpace(const TypePtr& type) {
  if (!type) return std::nullopt;
  const auto shaped = As<ShapedType>(type);
  return shaped ? shaped->GetMemorySpace() : std::nullopt;
}

std::optional<MemorySpace> GetMemorySpace(const VarPtr& var) {
  return var ? GetMemorySpace(var->GetType()) : std::nullopt;
}

MemoryClass ClassifyMemory(MemorySpace space) {
  switch (space) {
    case MemorySpace::DDR:
      return MemoryClass::External;
    case MemorySpace::Vec:
      return MemoryClass::Ub;
    case MemorySpace::Mat:
      return MemoryClass::L1;
    case MemorySpace::Left:
    case MemorySpace::Right:
    case MemorySpace::Acc:
    case MemorySpace::Bias:
    case MemorySpace::LeftScale:
    case MemorySpace::RightScale:
      return MemoryClass::L0;
    case MemorySpace::ScalarLocal:
      return MemoryClass::Scalar;
  }
  throw pypto::ValueError("Unknown memory space in DSA route classifier");
}

std::optional<AccessRoute> LookupTransferRoute(MemoryClass source, MemoryClass destination) {
  using Memory = MemoryClass;
  using Resource = AccessResource;
  if (source == Memory::External && (destination == Memory::Ub || destination == Memory::L1)) {
    return AccessRoute{source, destination, Resource::InboundDma};
  }
  if ((source == Memory::Ub || source == Memory::L1) && destination == Memory::External) {
    return AccessRoute{source, destination, Resource::OutboundDma};
  }
  if (source == Memory::L0 && destination == Memory::External) {
    return AccessRoute{source, destination, Resource::L0ToExternal};
  }
  if (source == Memory::L1 && destination == Memory::L0) {
    return AccessRoute{source, destination, Resource::L1ToL0};
  }
  if (source == Memory::L0 && destination == Memory::L1) {
    return AccessRoute{source, destination, Resource::L0ToL1};
  }
  if (source == Memory::Ub && destination == Memory::L1) {
    return AccessRoute{source, destination, Resource::UbToL1};
  }
  if (source == Memory::L1 && destination == Memory::Ub) {
    return AccessRoute{source, destination, Resource::L1ToUb};
  }
  if (source == Memory::Ub && destination == Memory::L0) {
    return AccessRoute{source, destination, Resource::UbToL0};
  }
  if (source == Memory::L0 && destination == Memory::Ub) {
    return AccessRoute{source, destination, Resource::L0ToUb};
  }
  return std::nullopt;
}

bool SameAllocation(const VarPtr& first, const VarPtr& second) {
  const auto first_tile = first ? As<TileType>(first->GetType()) : nullptr;
  const auto second_tile = second ? As<TileType>(second->GetType()) : nullptr;
  if (!first_tile || !second_tile || !first_tile->memref_ || !second_tile->memref_) return false;
  return GetDefinedMemRef(first_tile)->base_.get() == GetDefinedMemRef(second_tile)->base_.get();
}

ArgEffect GetArgumentEffect(const CallPtr& call, size_t argument_index) {
  const auto& registry = OpRegistry::GetInstance();
  if (!call || !call->op_ || !registry.IsRegistered(call->op_->name_)) return ArgEffect::Read;
  return registry.GetEntry(call->op_->name_).GetArgEffect(argument_index, call->kwargs_);
}

bool ResultWriteIsRepresentedByArgument(const VarPtr& result, const std::vector<VarPtr>& arguments) {
  return result && std::any_of(arguments.begin(), arguments.end(),
                               [&](const VarPtr& argument) { return SameAllocation(result, argument); });
}

void CollectMemoryClasses(const TypePtr& type, std::set<MemoryClass>* classes) {
  if (!type || classes == nullptr) return;
  if (const auto space = GetMemorySpace(type)) {
    classes->insert(ClassifyMemory(*space));
    return;
  }
  if (const auto tuple = As<TupleType>(type)) {
    for (const TypePtr& element : tuple->types_) CollectMemoryClasses(element, classes);
  }
}

/// Identify the abstract source/destination route of one operation. The route
/// is target independent: it names which engine class must complete, not which
/// hardware pipe the selected SoC assigns.
std::optional<AccessRoute> ClassifyOperationRoute(const CallPtr& call, const std::vector<VarPtr>& results) {
  if (!call || !call->op_) return std::nullopt;
  using Memory = MemoryClass;
  using Resource = AccessResource;

  std::set<Memory> result_classes;
  for (const VarPtr& result : results) {
    CollectMemoryClasses(result ? result->GetType() : nullptr, &result_classes);
  }
  if (result_classes.empty()) CollectMemoryClasses(call->GetType(), &result_classes);
  std::vector<std::pair<VarPtr, Memory>> inputs;
  bool has_scalar_input = false;
  for (size_t argument_index = 0; argument_index < call->args_.size(); ++argument_index) {
    const VarPtr var = AsVarLike(call->args_[argument_index]);
    const auto space = GetMemorySpace(var);
    const ArgEffect effect = GetArgumentEffect(call, argument_index);
    if (space && ArgEffectWrites(effect)) result_classes.insert(ClassifyMemory(*space));
    if (space && ArgEffectReads(effect)) {
      inputs.emplace_back(var, ClassifyMemory(*space));
    } else if (ArgEffectReads(effect) && var && As<ScalarType>(var->GetType())) {
      has_scalar_input = true;
    }
  }
  const std::optional<Memory> result_class =
      result_classes.size() == 1 ? std::optional<Memory>(*result_classes.begin()) : std::nullopt;

  // A cube-to-vector push reads an accumulator but returns no local value, so
  // result-type inference alone cannot classify this real source access.
  if (IsOp(call, "tile.tpush_to_aiv") && results.empty() && inputs.size() == 1 &&
      inputs.front().second == Memory::L0) {
    return AccessRoute{Memory::L0, Memory::Ub, Resource::L0ToUb};
  }

  const auto scalar_result = std::find_if(results.begin(), results.end(), [](const VarPtr& result) {
    return result && As<ScalarType>(result->GetType());
  });
  if (scalar_result != results.end()) {
    const auto local = std::find_if(inputs.begin(), inputs.end(), [](const auto& input) {
      return input.second != Memory::External && input.second != Memory::Scalar;
    });
    if (local != inputs.end()) {
      return AccessRoute{local->second, Memory::Scalar, Resource::ScalarAccess};
    }
  }

  if (result_class && *result_class != Memory::External && has_scalar_input &&
      std::any_of(inputs.begin(), inputs.end(), [&](const auto& input) {
        return input.second == *result_class &&
               std::any_of(results.begin(), results.end(),
                           [&](const VarPtr& result) { return SameAllocation(input.first, result); });
      })) {
    return AccessRoute{Memory::Scalar, *result_class, Resource::ScalarAccess};
  }

  if (result_class && *result_class != Memory::External) {
    if (std::any_of(inputs.begin(), inputs.end(),
                    [](const auto& input) { return input.second == Memory::External; })) {
      return LookupTransferRoute(Memory::External, *result_class);
    }
    std::set<Memory> local_inputs;
    for (const auto& [var, memory] : inputs) {
      static_cast<void>(var);
      if (memory != Memory::External && memory != Memory::Scalar) local_inputs.insert(memory);
    }
    // A mutating operation such as tile.assemble reads its destination and
    // returns an updated value in that same memory class. The destination-side
    // read does not identify the transfer engine.
    std::set<Memory> transfer_sources = local_inputs;
    transfer_sources.erase(*result_class);
    if (transfer_sources.size() == 1) {
      if (const auto transfer = LookupTransferRoute(*transfer_sources.begin(), *result_class)) {
        return transfer;
      }
    }
    // A move within one memory class is a copy, not a compute operation: the
    // vector unit performs it even between two L0 buffers. Reading the class
    // alone would call it matrix compute and hide a real handoff.
    if (IsOp(call, "tile.move") && transfer_sources.empty() && !local_inputs.empty()) {
      return AccessRoute{*result_class, *result_class, Resource::VectorCompute};
    }
    const bool all_ub =
        *result_class == Memory::Ub && std::all_of(local_inputs.begin(), local_inputs.end(),
                                                   [](Memory memory) { return memory == Memory::Ub; });
    if (all_ub) return AccessRoute{Memory::Ub, Memory::Ub, Resource::VectorCompute};
    const bool all_l0 =
        *result_class == Memory::L0 && std::all_of(local_inputs.begin(), local_inputs.end(),
                                                   [](Memory memory) { return memory == Memory::L0; });
    if (all_l0) return AccessRoute{Memory::L0, Memory::L0, Resource::MatrixCompute};
  }

  if (result_class && *result_class == Memory::External) {
    std::set<Memory> local_inputs;
    for (const auto& [var, memory] : inputs) {
      static_cast<void>(var);
      if (memory != Memory::External && memory != Memory::Scalar) local_inputs.insert(memory);
    }
    if (local_inputs.size() == 1) return LookupTransferRoute(*local_inputs.begin(), Memory::External);
  }
  return std::nullopt;
}

// ---------------------------------------------------------------------------
// Control-flow compatibility
// ---------------------------------------------------------------------------

bool ControlPathsCompatible(const AccessEndpoint& first, const AccessEndpoint& second,
                            std::optional<size_t> crossed_loop_depth) {
  for (const BranchChoice& first_choice : first.branch_path) {
    for (const BranchChoice& second_choice : second.branch_path) {
      if (first_choice.id != second_choice.id || first_choice.alternative == second_choice.alternative) {
        continue;
      }
      // Branches inside a crossed loop may choose different arms in different
      // iterations. Branches outside that loop remain mutually exclusive.
      if (!crossed_loop_depth || first_choice.loop_depth < *crossed_loop_depth) return false;
    }
  }
  return true;
}

std::vector<std::pair<size_t, size_t>> SharedLoopContexts(const AccessEndpoint& first,
                                                          const AccessEndpoint& second) {
  std::vector<std::pair<size_t, size_t>> result;
  const size_t limit = std::min(first.loop_stack.size(), second.loop_stack.size());
  for (size_t index = 0; index < limit && first.loop_stack[index] == second.loop_stack[index]; ++index) {
    result.emplace_back(first.loop_stack[index], index + 1);
  }
  return result;
}

// ---------------------------------------------------------------------------
// Access collection
// ---------------------------------------------------------------------------

using TupleResultElements = std::unordered_map<const Var*, std::map<int, VarPtr>>;

std::optional<int64_t> ConstantValue(const ExprPtr& value) {
  const auto constant = As<ConstInt>(value);
  return constant ? std::optional<int64_t>(constant->value_) : std::nullopt;
}

std::vector<std::optional<int64_t>> ShapeEvidence(const std::vector<ExprPtr>& shape) {
  std::vector<std::optional<int64_t>> result;
  result.reserve(shape.size());
  for (const auto& dim : shape) result.push_back(ConstantValue(dim));
  return result;
}

bool IsOrdinaryNdTensor(const TensorTypePtr& tensor) {
  if (!tensor) return false;
  // Materialized ND strides can have a symbolic leading extent, but every
  // stride must still equal the row-major product of its trailing dimensions.
  if (!tensor->tensor_view_) return true;
  const auto& view = *tensor->tensor_view_;
  if (view.layout != TensorLayout::ND || view.pad != PadValue::null ||
      (!view.valid_shape.empty() && !AreExprVectorsEqual(view.valid_shape, tensor->shape_))) {
    return false;
  }
  if (view.stride.empty()) return true;
  if (view.stride.size() != tensor->shape_.size()) return false;
  int64_t expected_stride = 1;
  for (size_t axis = view.stride.size(); axis-- > 0;) {
    if (ConstantValue(view.stride[axis]) != expected_stride) return false;
    if (axis == 0) break;
    const auto extent = ConstantValue(tensor->shape_[axis]);
    if (!extent || *extent <= 0 || expected_stride > std::numeric_limits<int64_t>::max() / *extent) {
      return false;
    }
    expected_stride *= *extent;
  }
  return true;
}

bool IsByteAddressableUnpacked(DataType dtype) {
  return dtype.GetBit() >= 8 && dtype.GetBit() % 8 == 0 && !dtype.IsPackedFp4();
}

bool IsOrdinaryStoreControl(const CallPtr& call) {
  return !GetFixpipeScaleOperand(call) && !GetFixpipeScalarOperand(call) &&
         !GetOptionalDoubleKwarg(call->kwargs_, "pre_quant") && !call->GetKwarg<bool>("pre_relu", false) &&
         GetIntKwarg(call->kwargs_, "st_phase", 0) == 0;
}

bool MatchesFlattenedNdShape(const std::vector<ExprPtr>& extents, const std::vector<ExprPtr>& tile_shape) {
  if (extents.size() < 2 || tile_shape.size() != 2 || !AreExprsEqual(extents.back(), tile_shape.back())) {
    return false;
  }
  int64_t rows = 1;
  for (size_t axis = 0; axis + 1 < extents.size(); ++axis) {
    const auto size = ConstantValue(extents[axis]);
    if (!size || *size <= 0 || rows > std::numeric_limits<int64_t>::max() / *size) return false;
    rows *= *size;
  }
  return ConstantValue(tile_shape.front()) == rows;
}

bool IsExactOrdinaryDma(const CallPtr& call, const TileTypePtr& tile, AccessKind kind,
                        std::optional<PipeType> pipe) {
  if (!tile || !call || call->args_.size() < 3 || call->args_.size() > 4) return false;
  const auto offsets = As<MakeTuple>(call->args_[1]);
  if (!offsets) return false;
  if (kind == AccessKind::Write && pipe == PipeType::MTE2 && IsOp(call, "tile.load")) {
    const auto gm = AsTensorTypeLike(call->args_[0]->GetType());
    const auto shape = As<MakeTuple>(call->args_[2]);
    const auto valid = call->args_.size() == 4 ? As<MakeTuple>(call->args_[3]) : shape;
    return IsOrdinaryNdTensor(gm) && gm->dtype_ == tile->dtype_ &&
           offsets->elements_.size() == gm->shape_.size() && shape &&
           shape->elements_.size() == gm->shape_.size() && valid &&
           AreExprVectorsEqual(valid->elements_, shape->elements_) &&
           MatchesFlattenedNdShape(shape->elements_, tile->shape_);
  }
  if (kind == AccessKind::Read && pipe == PipeType::MTE3 && IsOp(call, "tile.store") &&
      call->args_.size() == 3) {
    const auto gm = AsTensorTypeLike(call->args_[2]->GetType());
    return IsOrdinaryNdTensor(gm) && gm->dtype_ == tile->dtype_ && gm->shape_.size() == 2 &&
           offsets->elements_.size() == 2 && IsOrdinaryStoreControl(call) &&
           GetIntKwarg(call->kwargs_, "atomic", 0) == 0;
  }
  return false;
}

bool IsExactVectorFill(const CallPtr& call, const TileTypePtr& tile, AccessKind kind,
                       std::optional<PipeType> pipe) {
  if (!tile || kind != AccessKind::Write || pipe != PipeType::V || !IsOp(call, "tile.full") ||
      call->args_.size() != 2) {
    return false;
  }
  // A2/A3 TEXPANDS writes the complete valid rectangle of these native
  // types. The caller still has to establish that it fills the allocation.
  if (tile->dtype_ != DataType::FP16 && tile->dtype_ != DataType::FP32 && tile->dtype_ != DataType::INT16 &&
      tile->dtype_ != DataType::INT32) {
    return false;
  }
  const auto shape = As<MakeTuple>(call->args_[0]);
  return shape && AreExprVectorsEqual(shape->elements_, tile->shape_) &&
         (As<ConstInt>(call->args_[1]) || As<ConstFloat>(call->args_[1])) &&
         call->GetKwarg<DataType>("dtype", DataType{}) == tile->dtype_;
}

/// Prove that one view covers a complete allocation in ordinary row-major
/// order. MemRef size alone cannot distinguish padding or inherited pitch.
bool IsWholeDenseVecView(const VarPtr& value, uint64_t allocation_bytes, const BufferViewAnalysis& views) {
  const auto tile = As<TileType>(value->GetType());
  if (!tile || !tile->memref_ || tile->shape_.size() != 2 || tile->memory_space_ != MemorySpace::Vec ||
      !IsByteAddressableUnpacked(tile->dtype_)) {
    return false;
  }
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  if (view.blayout != TileLayout::row_major || view.slayout != TileLayout::none_box ||
      view.pad != PadValue::null || view.compact != CompactMode::null ||
      (view.start_offset && ConstantValue(view.start_offset) != 0) ||
      !AreExprVectorsEqual(view.valid_shape, tile->shape_)) {
    return false;
  }
  if (!view.stride.empty() && (view.stride.size() != 2 || ConstantValue(view.stride[1]) != 1 ||
                               ConstantValue(view.stride[0]) != ConstantValue(tile->shape_[1]))) {
    return false;
  }
  const auto memref = GetDefinedMemRef(tile);
  return ConstantValue(memref->byte_offset_) == 0 && memref->size_ == allocation_bytes &&
         utils::StaticPhysicalAllocationBytes(tile, MemorySpace::Vec) == allocation_bytes &&
         !views.IsWindow(value) && views.HasDenseRowPitch(value);
}

class TransferViewAnalysis : public BufferViewAnalysis {
 public:
  explicit TransferViewAnalysis(const StmtPtr& body) { VisitStmt(body); }

  ExprPtr DefinitionOf(const VarPtr& value) const {
    const auto it = definitions_.find(value.get());
    return it == definitions_.end() ? nullptr : it->second;
  }

 protected:
  void VisitStmt_(const AssignStmtPtr& assign) override {
    if (As<TileType>(assign->var_->GetType()) || AsTensorTypeLike(assign->var_->GetType())) {
      definitions_.emplace(assign->var_.get(), assign->value_);
    }
    BufferViewAnalysis::VisitStmt_(assign);
  }

 private:
  std::unordered_map<const Var*, ExprPtr> definitions_;
};

struct RecordedOperation {
  CallPtr call;
  VarPtr result;
  AccessEndpoint endpoint;
};

std::pair<CallPtr, VarPtr> GetStatementCall(const Stmt* statement) {
  if (!statement) return {};
  if (statement->GetKind() == ObjectKind::AssignStmt) {
    const auto& assign = static_cast<const AssignStmt&>(*statement);
    return {As<Call>(assign.value_), assign.var_};
  }
  if (statement->GetKind() == ObjectKind::EvalStmt) {
    return {As<Call>(static_cast<const EvalStmt&>(*statement).expr_), nullptr};
  }
  return {};
}

struct PairRecorder {
  size_t first;
  size_t second;
  ReusePairExplanation& explanation;
  std::vector<RecordedOperation> operations;

  bool Includes(size_t interval) const { return interval == first || interval == second; }
  bool Matches(size_t lhs, size_t rhs) const { return lhs == first && rhs == second; }
};

class TupleResultCollector : public IRVisitor {
 public:
  const TupleResultElements& Elements() const { return elements_; }

 protected:
  void VisitStmt_(const AssignStmtPtr& op) override {
    if (const auto get_item = As<TupleGetItemExpr>(op->value_)) {
      if (const VarPtr tuple = AsVarLike(get_item->tuple_); tuple && get_item->index_ >= 0) {
        elements_[tuple.get()][get_item->index_] = op->var_;
      }
    }
    IRVisitor::VisitStmt_(op);
  }

 private:
  TupleResultElements elements_;
};

class AccessCollector : public IRVisitor {
 public:
  AccessCollector(const AllocationPlan& plan, std::unordered_map<const Var*, size_t> interval_by_base,
                  TupleResultElements tuple_results, const backend::Backend* backend, PairRecorder* recorder,
                  bool buffer_ir_selected)
      : plan_(plan),
        interval_by_base_(std::move(interval_by_base)),
        tuple_results_(std::move(tuple_results)),
        backend_(backend),
        recorder_(recorder),
        buffer_ir_selected_(buffer_ir_selected),
        summaries_(plan.intervals.size()) {}

  void Collect(const StmtPtr& body) {
    body_ = body;
    VisitRegion(body);
    order_.Finalize();
  }

  const std::vector<AllocationAccessSummary>& Summaries() const { return summaries_; }
  const OrderIndex& Order() const { return order_; }
  const std::map<size_t, AccessResource>& ProvedStoreNodes() const { return proved_store_nodes_; }
  const std::map<size_t, std::vector<AccessEndpoint>>& ProvedStores() const { return proved_stores_; }
  const std::map<size_t, AccessResource>& OperandRoleNodes() const { return operand_role_nodes_; }
  const std::map<size_t, OperandRoleUpdate>& OperandRoleUpdates() const { return operand_role_updates_; }

  bool IsExactOperandRoleEndpoint(const AccessEndpoint& access, size_t interval) const {
    if (access.exact_operand_role_access) return true;
    const auto [call, result] = GetStatementCall(access.statement);
    if (!call) return false;
    const auto value =
        access.access_kind == AccessKind::Read && IsOp(call, "tile.store") && !call->args_.empty()
            ? AsVarLike(call->args_[0])
            : result;
    return FindInterval(value) == interval &&
           HasExactVectorFootprint(call, value, access.access_kind, backend_->TryInferPipe(call), interval);
  }

  bool IsProvedWholeLoad(const AccessEndpoint& access, uint64_t bytes) const {
    if (access.access_kind != AccessKind::Write || access.route.resource != AccessResource::InboundDma) {
      return false;
    }
    const auto [call, result] = GetStatementCall(access.statement);
    return result && call && IsOp(call, "tile.load") &&
           IsExactOrdinaryDma(call, As<TileType>(result->GetType()), AccessKind::Write,
                              backend_->TryInferPipe(call)) &&
           IsWholeDenseVecView(result, bytes, *views_) && HasBlockAlignedRows(result);
  }

  const char* SharedGmBlocker(const AccessEndpoint& store, const AccessEndpoint& load) const {
    const auto [store_call, store_result] = GetStatementCall(store.statement);
    const auto load_call = GetStatementCall(load.statement).first;
    if (!store_call || store_call->args_.size() != 4 || !load_call || load_call->args_.size() < 3) {
      return "unknown_gm_binding";
    }
    const auto source = AsVarLike(load_call->args_[0]);
    if (store_result && source == store_result) return "placement_independent_store_reload";
    const auto destination = AsVarLike(store_call->args_[2]);
    if (!source || !destination) return "unknown_gm_binding";

    // SSA names of a GM tensor can change without changing its storage. A
    // shared base can impose a wait for every local placement even when the
    // matching GM byte window has yet to be proved.
    const auto source_type = AsTensorTypeLike(source->GetType());
    const auto dest_type = AsTensorTypeLike(destination->GetType());
    if (!source_type || !dest_type) return "unknown_gm_binding";
    if (source_type->memref_ && dest_type->memref_ &&
        (*source_type->memref_)->base_ == (*dest_type->memref_)->base_) {
      return "shared_gm_storage";
    }
    const Var* source_root = GmRoot(source);
    return source_root && source_root == GmRoot(destination) ? "shared_gm_storage" : nullptr;
  }

 protected:
  void VisitStmt_(const SeqStmtsPtr& op) override { VisitSequence(op); }

  void VisitStmt_(const AssignStmtPtr& op) override {
    RecordValue(op->value_, op->var_);
    ++global_order_;
  }

  void VisitStmt_(const EvalStmtPtr& op) override {
    RecordValue(op->expr_, nullptr);
    ++global_order_;
  }

  void VisitStmt_(const ReturnStmtPtr& op) override {
    for (const ExprPtr& value : op->value_) {
      RecordValue(value, nullptr);
      ++global_order_;
    }
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    const size_t branch_id = next_control_id_++;
    branch_path_.push_back({branch_id, false, loop_stack_.size()});
    VisitControlFlowBody(op->then_body_);
    branch_path_.pop_back();
    if (op->HasElse()) {
      branch_path_.push_back({branch_id, true, loop_stack_.size()});
      VisitControlFlowBody(op->else_body_);
      branch_path_.pop_back();
    }
  }

  void VisitStmt_(const ForStmtPtr& op) override { VisitLoop(op->body_); }

  void VisitStmt_(const WhileStmtPtr& op) override { VisitLoop(op->body_); }

 private:
  struct CompoundFrame {
    size_t entry = 0;
    std::vector<size_t> children;
  };

  void VisitLoop(const ControlFlowBodyPtr& body) {
    const size_t loop_id = next_control_id_++;
    loop_stack_.push_back(loop_id);
    VisitControlFlowBody(body);
    loop_stack_.pop_back();
  }

  void VisitRegion(const StmtPtr& region) {
    if (const auto seq = As<SeqStmts>(region)) {
      VisitSequence(seq);
      return;
    }
    VisitRegionStatement(region, nullptr);
  }

  void VisitSequence(const SeqStmtsPtr& op) {
    const stmt_dep::StmtDependencyGraph graph = stmt_dep::BuildStmtDependencyGraph(op);
    for (const StmtPtr& stmt : op->stmts_) {
      const auto found = graph.predecessors.find(stmt.get());
      VisitRegionStatement(stmt, found == graph.predecessors.end() ? nullptr : &found->second);
    }
  }

  size_t RepresentativeOf(const Stmt* statement) const {
    const auto found = representative_of_stmt_.find(statement);
    INTERNAL_CHECK(found != representative_of_stmt_.end())
        << "Internal error: DSA ordering node is missing for a visited statement";
    return found->second;
  }

  /// Give one statement an ordering node, wire the edges that place it in the
  /// happens-before order, and let its own body statements nest below it.
  void VisitRegionStatement(const StmtPtr& stmt, const std::unordered_set<const Stmt*>* predecessors) {
    const size_t node = order_.AddNode();
    node_statement_.resize(node + 1, nullptr);
    node_statement_[node] = stmt.get();
    if (predecessors != nullptr) {
      for (const Stmt* predecessor : *predecessors) {
        const auto found = representative_of_stmt_.find(predecessor);
        if (found == representative_of_stmt_.end()) continue;
        order_.AddEdge(found->second, node);
      }
    }
    // Anything ordered before the enclosing statement is ordered before every
    // statement of its body.
    if (!compound_stack_.empty()) order_.AddEdge(compound_stack_.back().entry, node);

    node_stack_.push_back(node);
    compound_stack_.push_back({node, {}});
    VisitStmt(stmt);
    const CompoundFrame frame = std::move(compound_stack_.back());
    compound_stack_.pop_back();
    node_stack_.pop_back();

    // Everything inside a compound statement completes before anything the
    // compound itself precedes, so its body feeds one exit node that later
    // dependants observe in place of the compound.
    size_t representative = node;
    if (!frame.children.empty()) {
      representative = order_.AddNode();
      node_statement_.resize(representative + 1, nullptr);
      node_statement_[representative] = stmt.get();
      order_.AddEdge(node, representative);
      for (size_t child : frame.children) order_.AddEdge(child, representative);
    }
    representative_of_stmt_[stmt.get()] = representative;
    if (!compound_stack_.empty()) compound_stack_.back().children.push_back(representative);
  }

  std::optional<size_t> FindInterval(const VarPtr& var) const {
    if (!var) return std::nullopt;
    const auto tile = As<TileType>(var->GetType());
    if (!tile || !tile->memref_) return std::nullopt;
    const MemRefPtr memref = GetDefinedMemRef(tile);
    const auto found = interval_by_base_.find(memref->base_.get());
    return found == interval_by_base_.end() ? std::nullopt : std::optional<size_t>(found->second);
  }

  std::vector<VarPtr> ResolveCallResults(const VarPtr& result) const {
    if (!result) return {};
    if (!As<TupleType>(result->GetType())) return {result};
    const auto found = tuple_results_.find(result.get());
    if (found == tuple_results_.end()) return {};
    std::vector<VarPtr> results;
    results.reserve(found->second.size());
    for (const auto& [index, element] : found->second) {
      static_cast<void>(index);
      results.push_back(element);
    }
    return results;
  }

  struct AccessRange {
    uint64_t offset = 0;
    uint64_t size = 0;
    bool known = false;
    bool full_allocation = false;
  };

  struct Operand {
    size_t interval;
    VarPtr value;
    const char* position;
    size_t index;
  };

  enum class PayloadCoverage : uint8_t { Unknown, Bounded, Whole };

  struct VectorOperandProof {
    size_t payload_index;
    PayloadCoverage payload_coverage = PayloadCoverage::Unknown;
    bool whole_result = false;
  };

  size_t GetResultIndex(const VarPtr& output, const VarPtr& binding) const {
    if (output == binding) return 0;
    for (const auto& [index, value] : tuple_results_.at(binding.get())) {
      if (value == output) return static_cast<size_t>(index);
    }
    INTERNAL_CHECK(false) << "Internal error: missing projected result index";
    return 0;
  }

  AccessRange GetAccessRange(const VarPtr& var, size_t interval) const {
    AccessRange range;
    const auto tile = As<TileType>(var->GetType());
    if (!tile || !tile->memref_) return range;
    const MemRefPtr memref = GetDefinedMemRef(tile);
    const auto offset = As<ConstInt>(memref->byte_offset_);
    if (!offset || offset->value_ < 0) return range;
    range.offset = static_cast<uint64_t>(offset->value_);
    range.size = memref->size_;
    range.known = true;
    // A view that covers the allocation's bytes but only part of its logical
    // window is still a partial access.
    range.full_allocation = range.offset == 0 &&
                            range.size == static_cast<uint64_t>(plan_.intervals[interval].size) &&
                            IsFullyValidTile(tile);
    return range;
  }

  static bool IsFullyValidTile(const TileTypePtr& tile) {
    return tile && AreExprVectorsEqual(GetValidShape(tile), tile->shape_);
  }

  static bool IsZeroOffsetTuple(const ExprPtr& expression, size_t expected_rank) {
    const auto offsets = As<MakeTuple>(expression);
    if (!offsets || offsets->elements_.size() != expected_rank) return false;
    return std::all_of(offsets->elements_.begin(), offsets->elements_.end(), [](const ExprPtr& offset) {
      const auto value = As<ConstInt>(offset);
      return value && value->value_ == 0;
    });
  }

  static bool IsProvablyWholeStore(const CallPtr& call) {
    if (!IsOp(call, "tile.store") || call->args_.size() != 3) return false;
    return IsFullyValidTile(As<TileType>(call->args_[0]->GetType()));
  }

  const TransferViewAnalysis& Views() {
    if (!views_) views_.emplace(body_);
    return *views_;
  }

  const Var* GmRoot(VarPtr value) const {
    std::vector<VarPtr> aliases;
    const Var* root = value.get();
    while (value) {
      if (const auto known = gm_roots_.find(value.get()); known != gm_roots_.end()) {
        root = known->second;
        break;
      }
      root = value.get();
      aliases.push_back(value);
      const auto definition = views_->DefinitionOf(value);
      const auto call = As<Call>(definition);
      if (call && call->args_.size() >= 3 && IsOp(call, "tile.store")) {
        value = AsVarLike(call->args_[2]);
      } else if (call && !call->args_.empty() &&
                 (IsOp(call, "tensor.view") || IsOp(call, "tensor.reshape"))) {
        value = AsVarLike(call->args_[0]);
      } else {
        value = AsVarLike(definition);
      }
    }
    for (const auto& alias : aliases) gm_roots_.emplace(alias.get(), root);
    return root;
  }

  bool HasBlockAlignedRows(const VarPtr& value) const {
    const auto pitch = views_->Get(value).row_bytes;
    return pitch && *pitch % kVecBlockBytes == 0;
  }

  bool IsFullVectorBlockView(const VarPtr& value) {
    const auto interval = FindInterval(value);
    if (!interval) return false;
    const auto bytes = plan_.intervals[*interval].size;
    const auto type = As<TileType>(value->GetType());
    const auto memref = GetDefinedMemRef(type);
    if (memref->slot_count_ != 1 || memref->slot_index_) return false;
    if (IsWholeDenseVecView(value, bytes, Views())) return HasBlockAlignedRows(value);

    // A packed rank-one load can be relabeled as the single row of
    // TCOLEXPAND. BufferViewAnalysis has no pitch for rank one, so prove this
    // specific relabel without assuming that arbitrary reshapes are dense.
    const auto reshape = As<Call>(Views().DefinitionOf(value));
    if (type->shape_.size() != 2 || ConstantValue(type->shape_[0]) != 1 || Views().IsWindow(value) ||
        bytes % kVecBlockBytes != 0 || !IsOp(reshape, "tile.reshape") || reshape->args_.size() != 2) {
      return false;
    }
    const auto parent = AsVarLike(reshape->args_[0]);
    if (!SameAllocation(value, parent)) return false;
    const auto parent_type = As<TileType>(parent->GetType());
    const auto load = As<Call>(Views().DefinitionOf(parent));
    if (!IsOp(load, "tile.load") || parent_type->shape_.size() != 1 ||
        !AreExprsEqual(type->shape_[1], parent_type->shape_[0]) || type->dtype_ != parent_type->dtype_) {
      return false;
    }
    for (const auto& tile : {type, parent_type}) {
      const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
      const auto reference = GetDefinedMemRef(tile);
      if (tile->memory_space_ != MemorySpace::Vec || view.blayout != TileLayout::row_major ||
          view.slayout != TileLayout::none_box || view.pad != PadValue::null ||
          view.compact != CompactMode::null || (view.start_offset && ConstantValue(view.start_offset) != 0) ||
          !view.stride.empty() || !IsFullyValidTile(tile) || ConstantValue(reference->byte_offset_) != 0 ||
          reference->slot_count_ != 1 || reference->slot_index_ || reference->size_ != bytes ||
          utils::StaticPhysicalAllocationBytes(tile, MemorySpace::Vec) != bytes) {
        return false;
      }
    }
    return true;
  }

  bool UsesDenseVectorOperandContract() const {
    const auto* target = backend_->GetExtension<backend::AscendTargetSpec>();
    return !buffer_ir_selected_ && target && target->toolchain.has_dense_tcolexpand_and_mask_tgather_contract;
  }

  bool HasExactVectorFootprint(const CallPtr& call, const VarPtr& value, AccessKind kind,
                               std::optional<PipeType> pipe, size_t interval) const {
    const auto tile = value ? As<TileType>(value->GetType()) : nullptr;
    return (IsExactOrdinaryDma(call, tile, kind, pipe) ||
            (UsesDenseVectorOperandContract() && IsExactVectorFill(call, tile, kind, pipe))) &&
           IsWholeDenseVecView(value, plan_.intervals[interval].size, *views_) && HasBlockAlignedRows(value);
  }

  std::optional<VectorOperandProof> ProveVectorOperandRoles(const CallPtr& call, const VarPtr& result,
                                                            std::optional<PipeType> pipe) {
    const bool broadcast = IsOp(call, "tile.col_expand");
    if (!broadcast && !IsOp(call, "tile.gather_mask")) return std::nullopt;
    // Neither unary form has a Buffer recipe. The similarly named binary
    // broadcast and indexed gather lower to different, multi-input ops.
    if (!UsesDenseVectorOperandContract() || pipe != PipeType::V ||
        call->args_.size() != (broadcast ? 2U : 1U) || !result) {
      return std::nullopt;
    }

    const size_t payload_index = broadcast ? 1 : 0;
    const auto source = AsVarLike(call->args_[payload_index]);
    const auto src = source ? As<TileType>(source->GetType()) : nullptr;
    const auto dst = As<TileType>(result->GetType());
    if (!src || !dst || src->memory_space_ != MemorySpace::Vec || dst->memory_space_ != MemorySpace::Vec ||
        src->shape_.size() != 2 || dst->shape_.size() != 2 || !IsByteAddressableUnpacked(src->dtype_)) {
      return std::nullopt;
    }
    if (broadcast) {
      // The Tile emitter passes only arg 1 to TCOLEXPAND. Arg 0 supplies
      // the shape and validity from which the result descriptor was inferred.
      const auto shape = As<TileType>(call->args_[0]->GetType());
      if (!call->kwargs_.empty() || !shape || shape->memory_space_ != MemorySpace::Vec) return std::nullopt;
      VectorOperandProof proof{payload_index};
      const auto valid = GetValidShape(dst);
      if (IsFullVectorBlockView(source) && src->dtype_ == dst->dtype_ && ConstantValue(src->shape_[0]) == 1 &&
          AreExprsEqual(src->shape_[1], dst->shape_[1]) && valid.size() == 2 &&
          ConstantValue(valid[0]).value_or(0) > 0 && AreExprsEqual(src->shape_[1], valid[1]) &&
          (src->dtype_.GetByte() == 1 || src->dtype_.GetByte() == 2 || src->dtype_.GetByte() == 4)) {
        proof.payload_coverage = PayloadCoverage::Whole;
        proof.whole_result = AreExprVectorsEqual(shape->shape_, dst->shape_) &&
                             AreExprVectorsEqual(GetValidShape(shape), GetValidShape(dst)) &&
                             !SameAllocation(source, result) && IsFullVectorBlockView(result);
      }
      return proof;
    }

    // Exactly the row-axis TGATHER mask overload: the pattern is an
    // instruction attribute. There are no index or scratch operands.
    int pattern = 0;
    DataType output_dtype = src->dtype_;
    for (const auto& [key, value] : call->kwargs_) {
      if (key == "mask_pattern") {
        const auto* mask = std::any_cast<int>(&value);
        if (!mask) return std::nullopt;
        pattern = *mask;
      } else if (key == "output_dtype") {
        const auto* dtype = std::any_cast<DataType>(&value);
        if (!dtype) return std::nullopt;
        output_dtype = *dtype;
      } else {
        return std::nullopt;
      }
    }
    if (pattern < 1 || pattern > 7 ||
        (src->dtype_ != DataType::FP16 && src->dtype_ != DataType::FP32 && src->dtype_ != DataType::INT16 &&
         src->dtype_ != DataType::INT32) ||
        dst->dtype_ != output_dtype || dst->dtype_.GetBit() != src->dtype_.GetBit()) {
      return std::nullopt;
    }
    VectorOperandProof proof{payload_index};
    if (!IsFullVectorBlockView(source)) return proof;

    // A2/A3 VREDUCEv2 consumes source rows in whole blocks and compacts
    // the selected lanes into a dense destination. Keep the source as an
    // upper bound because the selected lanes are not its physical access map.
    constexpr int64_t kMaxRepeatField = 255;
    const auto rows = ConstantValue(src->shape_[0]);
    const auto cols = ConstantValue(src->shape_[1]);
    const auto pitch = Views().Get(source).row_bytes;
    if (!rows || !cols || !pitch || *rows > kMaxRepeatField || *pitch / kVecBlockBytes > kMaxRepeatField) {
      return proof;
    }
    proof.payload_coverage = PayloadCoverage::Bounded;
    const int64_t stride = pattern == 7 ? 1 : (pattern <= 2 ? 2 : 4);
    proof.whole_result = *cols % stride == 0 && ConstantValue(dst->shape_[0]) == *rows &&
                         ConstantValue(dst->shape_[1]) == *cols / stride && !SameAllocation(source, result) &&
                         IsFullVectorBlockView(result);
    return proof;
  }

  void RecordVectorCall(const CallPtr& call, const VarPtr& result, const VectorOperandProof& proof,
                        const AccessRoute& route, const std::vector<Operand>& reads,
                        const std::vector<Operand>& writes) {
    const size_t node = node_stack_.back();
    // Compound headers can host multiple calls and resources. The augmented
    // ordering model can place only a single executable statement on V.
    const bool eligible = proof.whole_result && node_statement_[node]->GetKind() == ObjectKind::AssignStmt &&
                          route.resource == AccessResource::VectorCompute;
    std::map<size_t, OperandRoleUpdate> updates;
    std::unordered_set<size_t> unresolved;
    for (const auto* operands : {&reads, &writes}) {
      const bool write = operands == &writes;
      for (const auto& operand : *operands) {
        auto endpoint = MakeEndpoint(write ? AccessKind::Write : AccessKind::Read, route);
        endpoint.record =
            RecordOperand(operand, endpoint, call, result, call->span_, call->op_->name_.c_str(),
                          "unclassified_access", route, PipeType::V, "not_evaluated", &proof);
        if (!eligible) continue;
        const bool descriptor = !write && operand.index != proof.payload_index;
        const bool whole = write ? proof.whole_result : proof.payload_coverage == PayloadCoverage::Whole;
        if (!descriptor && !whole) {
          unresolved.insert(operand.interval);
          continue;
        }
        auto& update = updates[operand.interval];
        if (descriptor) continue;
        endpoint.memory_space = MemorySpace::Vec;
        endpoint.byte_size = plan_.intervals[operand.interval].size;
        endpoint.range_known = endpoint.full_allocation = endpoint.exact_operand_role_access = true;
        update.accesses.push_back(std::move(endpoint));
      }
    }
    for (auto& [interval, update] : updates) {
      if (unresolved.count(interval)) continue;
      auto& accumulated = operand_role_updates_[interval];
      ++accumulated.resolved_statements;
      accumulated.accesses.insert(accumulated.accesses.end(), update.accesses.begin(), update.accesses.end());
      if (!update.accesses.empty()) operand_role_nodes_.emplace(node, route.resource);
    }
  }

  bool HasDenseVecProvenance(VarPtr value, uint64_t bytes) {
    // Reshape and reinterpret are metadata-only relabels in Tile lowering.
    // Check both ends, the materialized identity and the byte order at each
    // step before treating a relabeled MemRef as a dense allocation.
    std::vector<const Var*> inspected;
    bool proved = false;
    while (value) {
      if (const auto known = dense_vec_provenance_.find(value.get()); known != dense_vec_provenance_.end()) {
        proved = known->second;
        break;
      }
      // Each link has the same allocation base, so the requested byte count
      // is fixed for a value. Cache the walk even if it reaches a bad view.
      inspected.push_back(value.get());
      if (!IsWholeDenseVecView(value, bytes, *views_)) break;
      const auto definition = views_->DefinitionOf(value);
      if (!definition) break;
      VarPtr parent = AsVarLike(definition);
      if (!parent) {
        const auto call = As<Call>(definition);
        if (!call || !call->op_) break;
        const bool reinterpret = IsOp(call, "tile.reinterpret_view");
        if (!IsOp(call, "tile.reshape") && !reinterpret && !IsOp(call, "tile.set_validshape")) {
          // Originating executable writes are validated independently by
          // the allocation frontier. Opaque aliases cannot establish pitch.
          proved = ResolveAccessEvidence(call, {value}) == ExecutionMemoryAccessEvidence::Functional &&
                   std::none_of(call->args_.begin(), call->args_.end(),
                                [&](const ExprPtr& arg) { return SameAllocation(value, AsVarLike(arg)); });
          break;
        }
        if (call->args_.empty()) break;
        parent = AsVarLike(call->args_[0]);
        const auto parent_tile = parent ? As<TileType>(parent->GetType()) : nullptr;
        if (!parent_tile || (!reinterpret && parent_tile->dtype_ != As<TileType>(value->GetType())->dtype_)) {
          break;
        }
      }
      if (!SameAllocation(value, parent)) break;
      value = std::move(parent);
    }
    for (const Var* item : inspected) dense_vec_provenance_.emplace(item, proved);
    return proved;
  }

  const char* DescribeExplicitStore(const CallPtr& call, const Operand& operand,
                                    std::optional<PipeType> pipe) {
    if (!IsOrdinaryStoreControl(call)) {
      return "fixpipe_control";
    }
    if (GetIntKwarg(call->kwargs_, "atomic", 0) != 0) return "atomic_store";
    if (buffer_ir_selected_ || pipe != PipeType::MTE3) return "unsupported_store_route";

    const auto source = As<TileType>(operand.value->GetType());
    const auto destination = AsTensorTypeLike(call->args_[2]->GetType());
    if (!AsVarLike(call->args_[2]) || !IsOrdinaryNdTensor(destination)) return "non_dense_nd_destination";
    if (source->dtype_ != destination->dtype_ || !IsByteAddressableUnpacked(source->dtype_)) {
      return "packed_or_mismatched_dtype";
    }
    const auto partition = As<MakeTuple>(call->args_[3]);
    const auto offsets = As<MakeTuple>(call->args_[1]);
    const size_t rank = destination->shape_.size();
    // The Tile emitter uses the explicit partition only for a rank-N GM
    // tensor. Its row order is the dense flattening of the leading axes.
    if (rank <= 2 || !partition || !offsets || partition->elements_.size() != rank ||
        offsets->elements_.size() != rank || source->shape_.size() != 2) {
      return "unsupported_partition_signature";
    }
    if (!IsFullyValidTile(source)) return "partial_or_dynamic_validity";
    for (size_t axis = 0; axis < rank; ++axis) {
      const auto size = ConstantValue(partition->elements_[axis]);
      if (!size || *size <= 0) return "non_static_partition";
      const auto parent = ConstantValue(destination->shape_[axis]);
      const auto offset = ConstantValue(offsets->elements_[axis]);
      if ((parent && *size > *parent) || (offset && (*offset < 0 || (parent && *offset > *parent - *size)))) {
        return "partition_out_of_bounds";
      }
    }
    if (!MatchesFlattenedNdShape(partition->elements_, source->shape_)) return "partition_shape_mismatch";
    Views();
    if (!HasDenseVecProvenance(operand.value, plan_.intervals[operand.interval].size)) {
      return "unproved_dense_vec_provenance";
    }
    if (!HasBlockAlignedRows(operand.value)) return "unaligned_dma_rows";
    return "proved_whole_contiguous_nd_store";
  }

  static bool IsProvablyWholeAssemble(const CallPtr& call, const std::vector<VarPtr>& results) {
    if (!IsOp(call, "tile.assemble") || call->args_.size() != 3 || results.size() != 1) return false;

    const VarPtr target_var = AsVarLike(call->args_[0]);
    const VarPtr source_var = AsVarLike(call->args_[1]);
    const VarPtr& result_var = results.front();
    const auto target = target_var ? As<TileType>(target_var->GetType()) : nullptr;
    const auto source = source_var ? As<TileType>(source_var->GetType()) : nullptr;
    const auto result = result_var ? As<TileType>(result_var->GetType()) : nullptr;
    if (!target || !source || !result || !target->memref_ || !source->memref_ || !result->memref_) {
      return false;
    }
    if (!AreExprVectorsEqual(target->shape_, source->shape_) ||
        !AreExprVectorsEqual(target->shape_, result->shape_)) {
      return false;
    }
    if (!IsFullyValidTile(target) || !IsFullyValidTile(source) || !IsFullyValidTile(result)) return false;
    if (!IsZeroOffsetTuple(call->args_[2], target->shape_.size())) return false;
    return SameAllocation(target_var, result_var);
  }

  static bool IsProvablyBoundScaleExtract(const CallPtr& call, const std::vector<VarPtr>& results) {
    if (!IsOp(call, "tile.extract_into") || call->args_.size() != 4 || results.size() != 1) {
      return false;
    }
    const auto dst_var = AsVarLike(call->args_[0]);
    const auto dst = dst_var ? As<TileType>(dst_var->GetType()) : nullptr;
    // The pre-existing MX path writes an address-bound scale handle and
    // returns that storage. A general caller-owned L0 window is not evidence
    // of a whole-allocation transfer, so do not promote it.
    return dst &&
           (dst->memory_space_ == MemorySpace::LeftScale || dst->memory_space_ == MemorySpace::RightScale) &&
           SameAllocation(dst_var, results.front());
  }

  static ExecutionMemoryAccessEvidence ResolveAccessEvidence(const CallPtr& call,
                                                             const std::vector<VarPtr>& results) {
    const auto& registry = OpRegistry::GetInstance();
    if (!registry.IsRegistered(call->op_->name_)) return ExecutionMemoryAccessEvidence::Unknown;

    const ExecutionMemoryAccessEvidence registered =
        registry.GetEntry(call->op_->name_).GetExecutionMemoryAccessEvidence();
    if (registered != ExecutionMemoryAccessEvidence::Unknown) return registered;

    // Destination-passing and subrange operations remain Unknown by default.
    // These cases are promoted locally only when their operands prove an
    // exact whole-window access.
    if (IsProvablyWholeStore(call) || IsProvablyWholeAssemble(call, results) ||
        IsProvablyBoundScaleExtract(call, results)) {
      return ExecutionMemoryAccessEvidence::Functional;
    }
    return ExecutionMemoryAccessEvidence::Unknown;
  }

  void Poison(const std::vector<Operand>& reads, const std::vector<Operand>& writes) {
    std::unordered_set<size_t> touched;
    for (const auto& read : reads) touched.insert(read.interval);
    for (const auto& write : writes) touched.insert(write.interval);
    for (size_t interval : touched) ++summaries_[interval].unsupported_accesses;
  }

  void RecordAccess(size_t interval, AccessEndpoint endpoint, const VarPtr& var) {
    const auto memory_space = GetMemorySpace(var);
    if (!memory_space) {
      ++summaries_[interval].unsupported_accesses;
      return;
    }
    const AccessRange range = GetAccessRange(var, interval);
    endpoint.memory_space = *memory_space;
    endpoint.byte_offset = range.offset;
    endpoint.byte_size = range.size;
    endpoint.range_known = range.known;
    endpoint.full_allocation = range.full_allocation;
    // A partial or symbolic access leaves the allocation-level completion
    // frontier incomplete: a different full-range access must not then promote
    // a whole-buffer penalty pair.
    if (!range.full_allocation) ++summaries_[interval].unsupported_accesses;
    summaries_[interval].accesses.push_back(std::move(endpoint));
  }

  AccessEndpoint MakeEndpoint(AccessKind kind, std::optional<AccessRoute> route) const {
    INTERNAL_CHECK(!node_stack_.empty()) << "Internal error: access statement has no ordering node";
    AccessEndpoint endpoint;
    endpoint.node = node_stack_.back();
    endpoint.statement = node_statement_[endpoint.node];
    endpoint.global_order = global_order_;
    if (route) endpoint.route = *route;
    endpoint.access_kind = kind;
    endpoint.branch_path = branch_path_;
    endpoint.loop_stack = loop_stack_;
    return endpoint;
  }

  size_t RecordOperand(const Operand& operand, AccessEndpoint endpoint, const CallPtr& call,
                       const VarPtr& result, const Span& span, const char* op, const char* reason,
                       std::optional<AccessRoute> route, std::optional<PipeType> pipe,
                       const char* store_proof = "not_evaluated",
                       const VectorOperandProof* vector_proof = nullptr) {
    if (!recorder_ || !recorder_->Includes(operand.interval)) return kNoAccessRecord;
    const auto tile = As<TileType>(operand.value->GetType());
    const auto range = GetAccessRange(operand.value, operand.interval);
    const bool metadata = std::string_view(reason) == "metadata_only";
    const bool supported = std::string_view(reason) == "classified";
    const bool write = endpoint.access_kind == AccessKind::Write;
    const auto allocation_bytes = plan_.intervals[operand.interval].size;
    endpoint.memory_space = plan_.intervals[operand.interval].memory_space;
    endpoint.byte_offset = range.offset;
    endpoint.byte_size = range.size;
    endpoint.range_known = range.known;
    endpoint.full_allocation = range.full_allocation;
    const auto record_index = recorder_->explanation.accesses.size();
    endpoint.record = record_index;
    ReuseOperandAccess record(operand.interval, endpoint.node, span);
    record.op = op;
    record.position = operand.position;
    record.index = operand.index;
    record.view = operand.value->name_hint_;
    record.base = GetDefinedMemRef(tile)->base_->name_hint_;
    record.effect = metadata ? "metadata" : supported ? (write ? "write" : "read") : "unknown";
    record.legacy_reason = supported && !range.full_allocation ? "partial_or_symbolic_access" : reason;
    record.issue_pipe = pipe ? PipeTypeToString(*pipe) : metadata ? "none" : "unknown";
    record.resource = route ? ResourceName(route->resource) : metadata ? "none" : "unknown";
    record.dtype = DataTypeToString(tile->dtype_);
    record.shape = ShapeEvidence(tile->shape_);
    record.valid_shape = ShapeEvidence(GetValidShape(tile));
    record.row_pitch_bytes = Views().Get(operand.value).row_bytes;
    record.memref_byte_size = GetDefinedMemRef(tile)->size_;
    if (range.known) record.memref_byte_offset = range.offset;
    bool proved_store = false;
    if (std::string_view(reason) == "unclassified_access" && call && IsOp(call, "tile.store") &&
        call->args_.size() == 4 && operand.index == 0 && !write) {
      if (const auto partition = As<MakeTuple>(call->args_[3])) {
        record.partition_shape = ShapeEvidence(partition->elements_);
      }
      record.store_proof = store_proof;
      proved_store = record.store_proof == "proved_whole_contiguous_nd_store";
      if (proved_store) {
        proved_stores_.at(operand.interval).back().record = record_index;
        record.effect = "read";
      }
    }

    // Legacy support classifies whole-root accesses. Exact contiguous bytes
    // require the stronger dense-view proof and a known transfer contract.
    const bool exact =
        proved_store || (supported && HasExactVectorFootprint(call, operand.value, endpoint.access_kind, pipe,
                                                              operand.interval));
    record.footprint = metadata ? "none" : exact ? "exact" : supported ? "upper_bound" : "unknown";
    if (exact || supported) {
      record.byte_offset = 0;
      record.byte_size = allocation_bytes;
    }
    record.first_write_coverage = !write || metadata ? "not_applicable" : exact ? "proved" : "unknown";
    if (vector_proof) {
      const bool descriptor = !write && operand.index != vector_proof->payload_index;
      const bool full =
          write ? vector_proof->whole_result : vector_proof->payload_coverage == PayloadCoverage::Whole;
      const bool bounded = !write && vector_proof->payload_coverage == PayloadCoverage::Bounded;
      record.operand_role = descriptor ? "shape_descriptor" : write ? "result" : "payload";
      record.effect = descriptor ? "metadata" : write ? "write" : "read";
      if (descriptor) {
        record.issue_pipe = "none";
        record.resource = "none";
        record.footprint = "none";
      } else {
        record.footprint = full ? "exact" : bounded ? "upper_bound" : "unknown";
        if (full || bounded) {
          record.byte_offset = 0;
          record.byte_size = allocation_bytes;
        }
      }
      record.first_write_coverage = write ? (full ? "proved" : "unknown") : "not_applicable";
    }
    for (const auto& branch : endpoint.branch_path)
      record.branches.emplace_back(branch.id, branch.alternative);
    record.loops = endpoint.loop_stack;
    recorder_->operations.push_back({call, result, std::move(endpoint)});
    recorder_->explanation.accesses.push_back(std::move(record));
    return record_index;
  }

  void RecordValue(const ExprPtr& value, const VarPtr& result) {
    if (const auto submit = As<Submit>(value)) {
      RecordSubmit(submit);
      return;
    }
    RecordCall(As<Call>(value), result);
  }

  /// A task launch is not modelled by the structural catalog. Its arguments
  /// and TaskId dependencies are real uses, so every allocation it touches is
  /// left unsupported rather than silently unconstrained.
  void RecordSubmit(const SubmitPtr& submit) {
    std::unordered_set<size_t> touched;
    const auto note = [&](const std::vector<ExprPtr>& operands, const char* position) {
      for (size_t index = 0; index < operands.size(); ++index) {
        const auto var = AsVarLike(operands[index]);
        const auto interval = FindInterval(var);
        if (!interval) continue;
        touched.insert(*interval);
        if (recorder_ && recorder_->Includes(*interval)) {
          RecordOperand({*interval, var, position, index}, MakeEndpoint(AccessKind::Read, std::nullopt),
                        nullptr, nullptr, submit->span_, submit->op_->name_.c_str(), "opaque_submit",
                        std::nullopt, std::nullopt);
        }
      }
    };
    note(submit->args_, "argument");
    note(submit->deps_, "dependency");
    for (size_t interval : touched) ++summaries_[interval].unsupported_accesses;
  }

  void RecordCall(const CallPtr& call, const VarPtr& result) {
    if (!call || !call->op_) return;

    const std::vector<VarPtr> results = ResolveCallResults(result);
    const bool whole_assemble = IsProvablyWholeAssemble(call, results);
    std::vector<Operand> reads;
    std::vector<Operand> writes;
    std::vector<VarPtr> write_arguments;
    for (size_t argument_index = 0; argument_index < call->args_.size(); ++argument_index) {
      const VarPtr var = AsVarLike(call->args_[argument_index]);
      const auto interval = FindInterval(var);
      if (!interval) continue;
      const ArgEffect effect = GetArgumentEffect(call, argument_index);
      // A whole-window assemble overwrites its target, so the target's old
      // contents are not an input access.
      if (ArgEffectReads(effect) && !(whole_assemble && argument_index == 0)) {
        reads.push_back({*interval, var, "argument", argument_index});
      }
      if (ArgEffectWrites(effect)) {
        writes.push_back({*interval, var, "argument", argument_index});
        write_arguments.push_back(var);
      }
    }
    for (const VarPtr& output : results) {
      if (ResultWriteIsRepresentedByArgument(output, write_arguments)) continue;
      if (const auto interval = FindInterval(output)) {
        writes.push_back({*interval, output, "result", recorder_ ? GetResultIndex(output, result) : 0});
      }
    }
    if (reads.empty() && writes.empty()) return;

    const ExecutionMemoryAccessEvidence evidence = ResolveAccessEvidence(call, results);
    const auto record = [&](const char* reason, std::optional<AccessRoute> route = std::nullopt,
                            std::optional<PipeType> pipe = std::nullopt,
                            const char* store_proof = "not_evaluated") {
      if (!recorder_) return;
      for (const auto* operands : {&reads, &writes}) {
        const auto kind = operands == &reads ? AccessKind::Read : AccessKind::Write;
        for (const auto& operand : *operands) {
          if (!recorder_->Includes(operand.interval)) continue;
          RecordOperand(operand, MakeEndpoint(kind, route), call, result, call->span_,
                        call->op_->name_.c_str(), reason, route, pipe, store_proof);
        }
      }
    };
    if (evidence == ExecutionMemoryAccessEvidence::NoAccess) {
      record("metadata_only");
      return;
    }
    if (evidence == ExecutionMemoryAccessEvidence::Unknown) {
      const bool explicit_store =
          IsOp(call, "tile.store") && call->args_.size() == 4 && !reads.empty() && reads.front().index == 0;
      const bool vector_form = IsOp(call, "tile.col_expand") || IsOp(call, "tile.gather_mask");
      if (explicit_store || recorder_ || vector_form) {
        const auto route = ClassifyOperationRoute(call, results);
        const auto pipe = backend_->TryInferPipe(call);
        const char* proof = "not_evaluated";
        if (explicit_store) {
          const auto& source = reads.front();
          proof = DescribeExplicitStore(call, source, pipe);
          const auto statement_kind = node_statement_[node_stack_.back()]->GetKind();
          if (std::string_view(proof) == "proved_whole_contiguous_nd_store" && route &&
              route->resource == AccessResource::OutboundDma &&
              (statement_kind == ObjectKind::AssignStmt || statement_kind == ObjectKind::EvalStmt)) {
            AccessEndpoint endpoint = MakeEndpoint(AccessKind::Read, route);
            endpoint.memory_space = MemorySpace::Vec;
            endpoint.byte_size = plan_.intervals[source.interval].size;
            endpoint.range_known = endpoint.full_allocation = endpoint.proved_explicit_store = true;
            proved_store_nodes_.emplace(endpoint.node, route->resource);
            proved_stores_[source.interval].push_back(std::move(endpoint));
          } else if (std::string_view(proof) == "proved_whole_contiguous_nd_store") {
            proof = "unsupported_store_route";
          }
        }
        const auto vector_proof = vector_form ? ProveVectorOperandRoles(call, result, pipe) : std::nullopt;
        if (vector_proof && route) {
          RecordVectorCall(call, result, *vector_proof, *route, reads, writes);
        } else {
          record("unclassified_access", route, pipe, proof);
        }
      }
      Poison(reads, writes);
      return;
    }

    const std::optional<AccessRoute> route = ClassifyOperationRoute(call, results);
    if (!route.has_value()) {
      if (recorder_) record("unknown_resource", route, backend_->TryInferPipe(call));
      Poison(reads, writes);
      return;
    }
    // The route names the abstract engine class; the backend decides whether
    // the selected SoC can actually perform this operation's transfer. An
    // operation it cannot classify stays unsupported.
    const auto pipe = backend_ ? backend_->TryInferPipe(call) : std::nullopt;
    if (backend_ && !pipe) {
      record("unknown_pipe", route);
      Poison(reads, writes);
      return;
    }

    INTERNAL_CHECK(!node_stack_.empty()) << "Internal error: access statement has no ordering node";
    const size_t node = node_stack_.back();
    const size_t resource = ResourceIndex(route->resource);
    if (!order_.PlaceOnChain(node, resource, next_resource_index_[resource])) {
      // One statement carrying two different resources would break the
      // single-chain model, so its allocations stay unsupported.
      record("multiple_resources", route, pipe);
      Poison(reads, writes);
      return;
    }
    if (order_.ChainIndexOf(node) == next_resource_index_[resource]) {
      auto& last = last_node_on_resource_[resource];
      if (last.has_value()) order_.AddEdge(*last, node);
      last = node;
      ++next_resource_index_[resource];
    }

    for (const auto* operands : {&reads, &writes}) {
      const auto kind = operands == &reads ? AccessKind::Read : AccessKind::Write;
      AccessEndpoint endpoint = MakeEndpoint(kind, route);
      for (const auto& operand : *operands) {
        endpoint.record = RecordOperand(operand, endpoint, call, result, call->span_,
                                        call->op_->name_.c_str(), "classified", route, pipe);
        RecordAccess(operand.interval, endpoint, operand.value);
      }
    }
  }

  const AllocationPlan& plan_;
  std::unordered_map<const Var*, size_t> interval_by_base_;
  TupleResultElements tuple_results_;
  const backend::Backend* backend_;
  PairRecorder* recorder_;
  bool buffer_ir_selected_;
  StmtPtr body_;
  std::optional<TransferViewAnalysis> views_;
  std::unordered_map<const Var*, bool> dense_vec_provenance_;
  mutable std::unordered_map<const Var*, const Var*> gm_roots_;
  std::map<size_t, AccessResource> proved_store_nodes_;
  std::map<size_t, std::vector<AccessEndpoint>> proved_stores_;
  std::map<size_t, AccessResource> operand_role_nodes_;
  std::map<size_t, OperandRoleUpdate> operand_role_updates_;
  std::vector<AllocationAccessSummary> summaries_;
  OrderIndex order_;
  /// Node a later dependant observes in place of a statement: its own node,
  /// or its exit node when it has a body.
  std::unordered_map<const Stmt*, size_t> representative_of_stmt_;
  std::vector<const Stmt*> node_statement_;
  std::vector<size_t> node_stack_;
  std::vector<CompoundFrame> compound_stack_;
  std::array<std::optional<size_t>, kResourceCount> last_node_on_resource_;
  std::array<size_t, kResourceCount> next_resource_index_{};
  std::vector<BranchChoice> branch_path_;
  std::vector<size_t> loop_stack_;
  size_t global_order_ = 0;
  size_t next_control_id_ = 0;
};

// ---------------------------------------------------------------------------
// Completion frontiers
// ---------------------------------------------------------------------------

struct AllocationFrontier {
  /// Every access of this allocation is classified, backend supported, and
  /// covers the full allocation.
  bool complete = false;
  /// A minimal access is not a write, so axiom A3's initialization guarantee
  /// is unproven and the allocation must not be reused as a penalty target.
  bool conservative_initial_anchor = false;
  /// At least one otherwise unsupported statement has been resolved for this allocation.
  bool used_operand_role_proof = false;
  std::vector<AccessEndpoint> terminal;
  std::vector<AccessEndpoint> initial_write;
  /// Resources appearing in `terminal` / `initial_write`, for the sweep index.
  std::vector<size_t> terminal_resources;
  std::vector<size_t> initial_resources;
};

bool CoversControlPath(const AccessEndpoint& dominating, const AccessEndpoint& guarded);

/// True when `earlier`'s access is guaranteed to finish before `later`'s
/// begins. Reachability alone is not enough: a resource's issue chain runs
/// through both arms of a branch, so it can connect two accesses that never
/// execute together. Mutually exclusive accesses order neither way.
bool CompletionOrdered(const OrderIndex& order, const AccessEndpoint& earlier, const AccessEndpoint& later) {
  if (!ControlPathsCompatible(earlier, later, std::nullopt)) return false;
  return order.HappensBefore(earlier.node, later.node);
}

/// Maximal accesses under happens-before: those no other access follows.
std::vector<AccessEndpoint> BuildTerminalFrontier(const std::vector<AccessEndpoint>& accesses,
                                                  const OrderIndex& order, bool require_path_coverage) {
  // One representative per (resource, control path, byte range): the latest on
  // its chain dominates the others by chain order.
  using FrontierKey = std::tuple<AccessResource, MemorySpace, std::vector<BranchChoice>, std::vector<size_t>,
                                 bool, uint64_t, uint64_t>;
  std::map<FrontierKey, AccessEndpoint> representatives;
  for (const AccessEndpoint& access : accesses) {
    const FrontierKey key{access.route.resource, access.memory_space, access.branch_path, access.loop_stack,
                          access.range_known,    access.byte_offset,  access.byte_size};
    const auto found = representatives.find(key);
    if (found == representatives.end() ||
        order.ChainIndexOf(found->second.node) <= order.ChainIndexOf(access.node)) {
      representatives[key] = access;
    }
  }

  std::vector<AccessEndpoint> candidates;
  candidates.reserve(representatives.size());
  for (auto& [key, access] : representatives) {
    static_cast<void>(key);
    candidates.push_back(std::move(access));
  }

  // A candidate is maximal when no other candidate follows it. The set is one
  // entry per (resource, control path, byte range), so it is far smaller than
  // the access list and this stays cheap even though it is pairwise.
  std::vector<AccessEndpoint> maximal;
  maximal.reserve(candidates.size());
  for (const AccessEndpoint& candidate : candidates) {
    const bool dominated =
        std::any_of(candidates.begin(), candidates.end(), [&](const AccessEndpoint& other) {
          // A later access in an optional arm cannot discharge a prior
          // access on executions that bypass the arm.
          return CompletionOrdered(order, candidate, other) &&
                 (!require_path_coverage || CoversControlPath(other, candidate));
        });
    if (!dominated) maximal.push_back(candidate);
  }
  return maximal;
}

/// Minimal accesses under happens-before. Axiom A3 requires each of them to
/// define the allocation; a minimal read leaves initialization unproven.
std::vector<AccessEndpoint> BuildInitialWriteFrontier(const std::vector<AccessEndpoint>& accesses,
                                                      const OrderIndex& order, bool* conservative_anchor,
                                                      bool require_path_coverage) {
  if (conservative_anchor != nullptr) *conservative_anchor = false;
  if (accesses.empty()) return {};

  // A source-order "first access" is not sufficient inside structured control:
  // two writes in opposite branches are both minimal. Keep the whole antichain.
  std::vector<AccessEndpoint> minimal;
  for (const AccessEndpoint& access : accesses) {
    const bool has_predecessor =
        std::any_of(accesses.begin(), accesses.end(), [&](const AccessEndpoint& other) {
          return CompletionOrdered(order, other, access) &&
                 (!require_path_coverage || CoversControlPath(other, access));
        });
    if (!has_predecessor) minimal.push_back(access);
  }

  INTERNAL_CHECK(!minimal.empty()) << "Internal error: a finite access order has no minimal access";
  // Axiom A3 requires every minimal access to define the allocation. A minimal
  // read leaves initialization unproven, so the allocation must not be reused
  // as a penalty target.
  if (conservative_anchor != nullptr) {
    *conservative_anchor = std::any_of(minimal.begin(), minimal.end(), [](const AccessEndpoint& access) {
      return access.access_kind != AccessKind::Write;
    });
  }
  return minimal;
}

std::vector<size_t> DistinctResources(const std::vector<AccessEndpoint>& accesses) {
  std::set<size_t> resources;
  for (const AccessEndpoint& access : accesses) resources.insert(ResourceIndex(access.route.resource));
  return {resources.begin(), resources.end()};
}

AllocationFrontier BuildFrontier(const AllocationAccessSummary& summary, const OrderIndex& order,
                                 bool require_path_coverage = false) {
  AllocationFrontier frontier;
  if (summary.unsupported_accesses != 0 || summary.accesses.empty()) return frontier;
  frontier.complete = true;
  frontier.terminal = BuildTerminalFrontier(summary.accesses, order, require_path_coverage);
  frontier.initial_write = BuildInitialWriteFrontier(
      summary.accesses, order, &frontier.conservative_initial_anchor, require_path_coverage);
  frontier.terminal_resources = DistinctResources(frontier.terminal);
  frontier.initial_resources = DistinctResources(frontier.initial_write);
  return frontier;
}

AllocationFrontier BuildExtendedFrontier(const AccessCollector& collector, const OrderIndex& order,
                                         const AllocationPlan& plan, size_t interval) {
  if (plan.intervals[interval].memory_space != MemorySpace::Vec) return {};
  const auto& original = collector.Summaries()[interval];
  const auto stores = collector.ProvedStores().find(interval);
  const size_t additions = stores == collector.ProvedStores().end() ? 0 : stores->second.size();
  INTERNAL_CHECK(original.unsupported_accesses >= additions);
  if (original.unsupported_accesses != additions) return {};

  AllocationFrontier frontier;
  if (additions == 0) {
    frontier = BuildFrontier(original, order, /*require_path_coverage=*/true);
  } else {
    auto summary = original;
    summary.unsupported_accesses = 0;
    summary.accesses.insert(summary.accesses.end(), stores->second.begin(), stores->second.end());
    frontier = BuildFrontier(summary, order, /*require_path_coverage=*/true);
  }
  for (auto& access : frontier.initial_write) {
    access.proved_whole_load = collector.IsProvedWholeLoad(access, plan.intervals[interval].size);
  }
  // The extra sweep buckets only need the two roles admitted by the new rule.
  // Keep the remaining frontier accesses for path coverage and diagnostics.
  frontier.terminal_resources.clear();
  if (std::any_of(frontier.terminal.begin(), frontier.terminal.end(),
                  [](const AccessEndpoint& access) { return access.proved_explicit_store; })) {
    frontier.terminal_resources.push_back(ResourceIndex(AccessResource::OutboundDma));
  }
  frontier.initial_resources.clear();
  if (std::any_of(frontier.initial_write.begin(), frontier.initial_write.end(),
                  [](const AccessEndpoint& access) { return access.proved_whole_load; })) {
    frontier.initial_resources.push_back(ResourceIndex(AccessResource::InboundDma));
  }
  return frontier;
}

AllocationFrontier BuildOperandRoleFrontier(const AccessCollector& collector, const OrderIndex& order,
                                            const AllocationPlan& plan, size_t interval) {
  if (plan.intervals[interval].memory_space != MemorySpace::Vec) return {};
  const auto& original = collector.Summaries()[interval];
  const auto found = collector.OperandRoleUpdates().find(interval);
  const bool updated = found != collector.OperandRoleUpdates().end();
  const size_t resolved = updated ? found->second.resolved_statements : 0;
  INTERNAL_CHECK(original.unsupported_accesses >= resolved);
  if (original.unsupported_accesses != resolved) return {};

  AllocationFrontier frontier;
  if (updated) {
    auto summary = original;
    summary.unsupported_accesses = 0;
    const auto& accesses = found->second.accesses;
    summary.accesses.insert(summary.accesses.end(), accesses.begin(), accesses.end());
    frontier = BuildFrontier(summary, order, /*require_path_coverage=*/true);
    frontier.used_operand_role_proof = true;
  } else {
    frontier = BuildFrontier(original, order, /*require_path_coverage=*/true);
  }
  // Check endpoint precision after computing the frontiers. A classified
  // access with unproved coverage still constrains which accesses are last
  // or first and may prevent an earlier exact witness from qualifying.
  const auto filter_exact = [&](std::vector<AccessEndpoint>& accesses) {
    accesses.erase(std::remove_if(accesses.begin(), accesses.end(),
                                  [&](const AccessEndpoint& access) {
                                    return !collector.IsExactOperandRoleEndpoint(access, interval);
                                  }),
                   accesses.end());
    return DistinctResources(accesses);
  };
  frontier.terminal_resources = filter_exact(frontier.terminal);
  const auto initial_count = frontier.initial_write.size();
  frontier.initial_resources = filter_exact(frontier.initial_write);
  frontier.conservative_initial_anchor |= frontier.initial_write.size() != initial_count;
  return frontier;
}

struct FrontierModels {
  std::vector<AllocationFrontier> legacy;
  std::vector<AllocationFrontier> explicit_store;
  std::vector<AllocationFrontier> operand_roles;
};

// ---------------------------------------------------------------------------
// Pair promotion
// ---------------------------------------------------------------------------

/// True when giving `next` the bytes of `prior` requires a completion handoff
/// between two different resources. `prior`'s maximal accesses must finish
/// before `next`'s first write begins, and the compiler cannot prove that
/// ordering across resources at this point in the pipeline.
const char* FrontierBlocker(const AllocationFrontier& prior, const AllocationFrontier& next) {
  if (!prior.complete) return "incomplete_old_accesses";
  if (!next.complete) return "incomplete_new_accesses";
  if (next.conservative_initial_anchor) return "unproved_initial_write";
  return nullptr;
}

const char* HandoffBlocker(const AccessEndpoint& terminal, const AccessEndpoint& initial, bool loop_carried,
                           std::optional<size_t>* crossed_loop = nullptr) {
  if (terminal.route.resource == initial.route.resource) return "same_resource";
  // Two endpoints of one operation are governed by its alias contract.
  if (terminal.statement == initial.statement) return "same_statement";
  if (!loop_carried) {
    if (terminal.global_order > initial.global_order) return "lexically_reversed";
    return ControlPathsCompatible(terminal, initial, std::nullopt) ? nullptr : "mutually_exclusive";
  }
  // The reversed handoff can occur only at a loop backedge.
  if (terminal.global_order <= initial.global_order) return "not_a_backedge";
  const auto loops = SharedLoopContexts(terminal, initial);
  for (const auto& [loop_id, depth] : loops) {
    if (!ControlPathsCompatible(terminal, initial, depth)) continue;
    if (crossed_loop) *crossed_loop = loop_id;
    return nullptr;
  }
  return loops.empty() ? "no_shared_loop" : "mutually_exclusive";
}

bool RequiresHandoff(const AllocationFrontier& prior, const AllocationFrontier& next, bool loop_carried) {
  if (FrontierBlocker(prior, next)) return false;
  for (const AccessEndpoint& terminal : prior.terminal) {
    for (const AccessEndpoint& initial : next.initial_write) {
      if (!HandoffBlocker(terminal, initial, loop_carried)) return true;
    }
  }
  return false;
}

const char* ExplicitStoreRuleBlocker(const AccessCollector& collector, const AccessEndpoint& terminal,
                                     const AccessEndpoint& initial, bool loop_carried) {
  if (!terminal.proved_explicit_store || !initial.proved_whole_load) return "requires_exact_store_and_load";
  if (loop_carried) return "unproved_next_iteration";
  if (terminal.branch_path != initial.branch_path || terminal.loop_stack != initial.loop_stack) {
    return "different_control_context";
  }
  return collector.SharedGmBlocker(terminal, initial);
}

bool RequiresExplicitStoreHandoff(const AccessCollector& collector, const AllocationFrontier& prior,
                                  const AllocationFrontier& next) {
  if (FrontierBlocker(prior, next)) return false;
  for (const auto& terminal : prior.terminal) {
    if (!terminal.proved_explicit_store) continue;
    for (const auto& initial : next.initial_write) {
      if (!HandoffBlocker(terminal, initial, false) &&
          !ExplicitStoreRuleBlocker(collector, terminal, initial, false)) {
        return true;
      }
    }
  }
  return false;
}

const char* OperandRoleRuleBlocker(const AllocationFrontier& prior, const AllocationFrontier& next,
                                   const AccessEndpoint& terminal, const AccessEndpoint& initial) {
  if (!prior.used_operand_role_proof && !next.used_operand_role_proof) return "requires_operand_role_proof";
  if (terminal.branch_path != initial.branch_path || terminal.loop_stack != initial.loop_stack) {
    return "different_control_context";
  }
  const auto old = terminal.route.resource;
  const auto later = initial.route.resource;
  const auto is_dma = [](AccessResource resource) {
    return resource == AccessResource::InboundDma || resource == AccessResource::OutboundDma;
  };
  return (old == AccessResource::VectorCompute && is_dma(later)) ||
                 (later == AccessResource::VectorCompute && is_dma(old))
             ? nullptr
             : "requires_vector_dma_handoff";
}

bool RequiresOperandRoleHandoff(const AllocationFrontier& prior, const AllocationFrontier& next) {
  if (FrontierBlocker(prior, next)) return false;
  return std::any_of(prior.terminal.begin(), prior.terminal.end(), [&](const AccessEndpoint& terminal) {
    return std::any_of(next.initial_write.begin(), next.initial_write.end(),
                       [&](const AccessEndpoint& initial) {
                         return !HandoffBlocker(terminal, initial, false) &&
                                !OperandRoleRuleBlocker(prior, next, terminal, initial);
                       });
  });
}

bool OperandRoleLifetimesPermitReuse(const AllocationPlan& plan, size_t earlier, size_t later) {
  // Equality admits a same-point read/write boundary in the coarse lifetime
  // test. The allocator may keep the old root live through that write.
  // Keep this forward rule off that boundary, including descriptor-only uses.
  return plan.intervals[earlier].last_use_point < plan.intervals[later].def_point;
}

bool LifetimesPermitReuse(const LifetimeInterval& first, const LifetimeInterval& second) {
  return first.last_use_point <= second.def_point || second.last_use_point <= first.def_point;
}

struct PairKey {
  size_t first = 0;
  size_t second = 0;

  bool operator==(const PairKey& other) const { return first == other.first && second == other.second; }
};

struct PairKeyHash {
  size_t operator()(const PairKey& pair) const {
    const size_t first_hash = std::hash<size_t>{}(pair.first);
    const size_t second_hash = std::hash<size_t>{}(pair.second);
    return first_hash ^ (second_hash + 0x9e3779b9U + (first_hash << 6U) + (first_hash >> 2U));
  }
};

PairKey NormalizePair(size_t first, size_t second) {
  return first < second ? PairKey{first, second} : PairKey{second, first};
}

const char* LifetimePairBlocker(const LifetimeInterval& first, const LifetimeInterval& second) {
  if (first.memory_space != second.memory_space) return "different_memory_spaces";
  if (!LifetimesPermitReuse(first, second)) return "overlapping_lifetimes";
  return nullptr;
}

PairKey LifetimeOrder(const AllocationPlan& plan, PairKey pair) {
  if (plan.intervals[pair.second].last_use_point <= plan.intervals[pair.first].def_point) {
    std::swap(pair.first, pair.second);
  }
  return pair;
}

/// Shared promotion decision for one ordered allocation pair.
class PairPromoter {
 public:
  PairPromoter(const AllocationPlan& plan, const FrontierModels& models, const AccessCollector& collector,
               PairRecorder* recorder)
      : plan_(plan), models_(models), collector_(collector), recorder_(recorder) {
    // A correctness separation removes the pair from the model entirely, and a
    // pipeline-only separation is performance intent owned by the no-fit
    // relaxation. Neither may also carry a hazard penalty.
    for (const AllocationSeparation& separation : plan.separations) {
      separated_.insert(NormalizePair(separation.first, separation.second));
    }
  }

  /// Evaluate one unordered allocation pair exactly once.
  void Consider(size_t first, size_t second, std::vector<RecognizedReusePenalty>* penalties) {
    if (first == second) return;
    const PairKey pair = NormalizePair(first, second);
    if (!evaluated_.insert(pair).second) return;
    const bool recording = recorder_ && recorder_->Matches(pair.first, pair.second);
    if (recording) recorder_->explanation.visited_by_enumerator = true;
    if (separated_.count(pair) != 0) return;

    const LifetimeInterval& first_lifetime = plan_.intervals[pair.first];
    const LifetimeInterval& second_lifetime = plan_.intervals[pair.second];
    if (LifetimePairBlocker(first_lifetime, second_lifetime)) return;
    const auto [earlier, later] = LifetimeOrder(plan_, pair);

    // Each additional proof uses its own augmented order. An inserted
    // resource-chain node cannot remove or reprice an established relation.
    const auto& [legacy, explicit_store, operand_roles] = models_;
    const char* origin = nullptr;
    if (RequiresHandoff(legacy[earlier], legacy[later], false) ||
        RequiresHandoff(legacy[later], legacy[earlier], true)) {
      origin = "legacy";
    } else if (!explicit_store.empty() &&
               RequiresExplicitStoreHandoff(collector_, explicit_store[earlier], explicit_store[later])) {
      origin = "explicit_nd_store";
    } else if (!operand_roles.empty() && OperandRoleLifetimesPermitReuse(plan_, earlier, later) &&
               RequiresOperandRoleHandoff(operand_roles[earlier], operand_roles[later])) {
      origin = "operand_roles";
    } else {
      return;
    }
    if (recording) recorder_->explanation.edge_origin = origin;
    penalties->push_back({pair.first, pair.second, 1});
  }

 private:
  const AllocationPlan& plan_;
  const FrontierModels& models_;
  const AccessCollector& collector_;
  PairRecorder* recorder_;
  std::unordered_set<PairKey, PairKeyHash> separated_;
  std::unordered_set<PairKey, PairKeyHash> evaluated_;
};

/// Readable specification of the pair universe: every allocation pair. Used by
/// tests to pin the indexed sweep below.
std::vector<RecognizedReusePenalty> EnumerateAllPairs(const AllocationPlan& plan,
                                                      const FrontierModels& models,
                                                      const AccessCollector& collector,
                                                      PairRecorder* recorder) {
  PairPromoter promoter(plan, models, collector, recorder);
  std::vector<RecognizedReusePenalty> penalties;
  for (size_t first = 0; first < models.legacy.size(); ++first) {
    for (size_t second = first + 1; second < models.legacy.size(); ++second) {
      promoter.Consider(first, second, &penalties);
    }
  }
  return penalties;
}

template <typename Visit>
void VisitIndexedResources(const FrontierModels& models, size_t interval, bool terminal, Visit visit) {
  std::array<bool, kResourceCount> visited{};
  for (const auto* model : {&models.legacy, &models.explicit_store, &models.operand_roles}) {
    if (model->empty()) continue;
    const auto& frontier = (*model)[interval];
    if (!terminal && frontier.conservative_initial_anchor) continue;
    for (size_t resource : terminal ? frontier.terminal_resources : frontier.initial_resources) {
      if (!std::exchange(visited[resource], true)) visit(resource);
    }
  }
}

/// Output-sensitive enumeration. Allocations are swept in lifetime order and
/// indexed by the resources on their frontiers, so a pair is examined only
/// when it already shares a memory space, has compatible lifetimes, and offers
/// two different resources.
std::vector<RecognizedReusePenalty> EnumerateIndexedSweep(const AllocationPlan& plan,
                                                          const FrontierModels& models,
                                                          const AccessCollector& collector,
                                                          PairRecorder* recorder) {
  PairPromoter promoter(plan, models, collector, recorder);
  std::vector<RecognizedReusePenalty> penalties;

  std::map<MemorySpace, std::vector<size_t>> active_by_space;
  for (size_t index = 0; index < models.legacy.size(); ++index) {
    if (!models.legacy[index].complete &&
        (models.explicit_store.empty() || !models.explicit_store[index].complete) &&
        (models.operand_roles.empty() || !models.operand_roles[index].complete)) {
      continue;
    }
    active_by_space[plan.intervals[index].memory_space].push_back(index);
  }

  for (auto& [space, active] : active_by_space) {
    static_cast<void>(space);
    std::vector<size_t> by_definition = active;
    std::vector<size_t> by_end = active;
    const auto definition_key = [&](size_t index) {
      return std::pair{plan.intervals[index].def_point, index};
    };
    const auto end_key = [&](size_t index) { return std::pair{plan.intervals[index].last_use_point, index}; };
    std::sort(by_definition.begin(), by_definition.end(),
              [&](size_t lhs, size_t rhs) { return definition_key(lhs) < definition_key(rhs); });
    std::sort(by_end.begin(), by_end.end(),
              [&](size_t lhs, size_t rhs) { return end_key(lhs) < end_key(rhs); });

    // Allocations whose lifetime has ended, bucketed by the resources they
    // expose on each side of a handoff.
    std::array<std::vector<size_t>, kResourceCount> terminal_bucket;
    std::array<std::vector<size_t>, kResourceCount> initial_bucket;
    size_t end_cursor = 0;
    for (size_t current : by_definition) {
      const int current_definition = plan.intervals[current].def_point;
      while (end_cursor < by_end.size() &&
             plan.intervals[by_end[end_cursor]].last_use_point <= current_definition) {
        const size_t closed = by_end[end_cursor++];
        VisitIndexedResources(models, closed, true,
                              [&](size_t resource) { terminal_bucket[resource].push_back(closed); });
        VisitIndexedResources(models, closed, false,
                              [&](size_t resource) { initial_bucket[resource].push_back(closed); });
      }

      // Forward handoff: a closed allocation hands its bytes to `current`.
      VisitIndexedResources(models, current, false, [&](size_t initial_resource) {
        for (size_t resource = 0; resource < kResourceCount; ++resource) {
          if (resource == initial_resource) continue;
          for (size_t prior : terminal_bucket[resource]) {
            promoter.Consider(prior, current, &penalties);
          }
        }
      });
      // Loop-carried handoff: `current` hands its bytes back to a closed
      // allocation's first write in the next iteration.
      VisitIndexedResources(models, current, true, [&](size_t terminal_resource) {
        for (size_t resource = 0; resource < kResourceCount; ++resource) {
          if (resource == terminal_resource) continue;
          for (size_t next : initial_bucket[resource]) {
            promoter.Consider(next, current, &penalties);
          }
        }
      });
    }
  }
  return penalties;
}

bool SameWindow(const std::vector<ExprPtr>& extents, const ExprPtr& tuple) {
  const auto dims = As<MakeTuple>(tuple);
  return dims && AreExprVectorsEqual(extents, dims->elements_);
}

/// Direct use of the returned tensor proves an SSA dependency. Equal offsets
/// and logical windows on the unchanged ND destination establish the GM RAW.
/// This alone supplies no hardware event for releasing the old local source.
const char* DescribeStoreReload(const RecordedOperation& old, const RecordedOperation& next) {
  const auto& store = old.call;
  const auto& load = next.call;
  if (!store || !load || !IsOp(store, "tile.store") || !IsOp(load, "tile.load") || !old.result ||
      store->args_.size() < 3 || load->args_.size() < 3) {
    return "unknown_value_dependency";
  }
  if (AsVarLike(load->args_[0]) != old.result) return "unknown_gm_alias";

  const auto stored = As<TileType>(store->args_[0]->GetType());
  const auto destination = AsTensorTypeLike(store->args_[2]->GetType());
  const auto version = AsTensorTypeLike(old.result->GetType());
  const auto reloaded = next.result ? As<TileType>(next.result->GetType()) : nullptr;
  const auto offsets = As<MakeTuple>(store->args_[1]);
  if (!stored || !reloaded || !IsOrdinaryNdTensor(destination) || !IsOrdinaryNdTensor(version) || !offsets ||
      stored->dtype_ != destination->dtype_ || reloaded->dtype_ != destination->dtype_ ||
      version->dtype_ != destination->dtype_ || !AreExprVectorsEqual(version->shape_, destination->shape_) ||
      !SameWindow(offsets->elements_, load->args_[1]) ||
      offsets->elements_.size() != destination->shape_.size()) {
    return "proved_ssa_unknown_gm_window";
  }
  if (destination->memref_ && version->memref_) {
    const auto& dest_memref = *destination->memref_;
    const auto& result_memref = *version->memref_;
    if (dest_memref->base_ != result_memref->base_ ||
        !AreExprsEqual(dest_memref->byte_offset_, result_memref->byte_offset_)) {
      return "proved_ssa_unknown_gm_window";
    }
  }
  const auto stored_shape = GetValidShape(stored);
  if (store->args_.size() == 4 && destination->shape_.size() > 2) {
    const auto partition = As<MakeTuple>(store->args_[3]);
    const auto& load_window = load->args_.size() == 4 ? load->args_[3] : load->args_[2];
    return partition && MatchesFlattenedNdShape(partition->elements_, stored_shape) &&
                   MatchesFlattenedNdShape(partition->elements_, GetValidShape(reloaded)) &&
                   SameWindow(partition->elements_, load_window)
               ? "proved_same_gm_raw"
               : "proved_ssa_unknown_gm_window";
  }
  return stored_shape.size() == destination->shape_.size() &&
                 AreExprVectorsEqual(stored_shape, GetValidShape(reloaded))
             ? "proved_same_gm_raw"
             : "proved_ssa_unknown_gm_window";
}

bool CoversControlPath(const AccessEndpoint& dominating, const AccessEndpoint& guarded) {
  return dominating.loop_stack == guarded.loop_stack &&
         std::all_of(dominating.branch_path.begin(), dominating.branch_path.end(),
                     [&](const BranchChoice& branch) {
                       return std::find(guarded.branch_path.begin(), guarded.branch_path.end(), branch) !=
                              guarded.branch_path.end();
                     });
}

ReuseHandoffWitness DescribeWitness(const PairRecorder& recorder, const OrderIndex& order,
                                    const AccessEndpoint& old, const AccessEndpoint& next, bool loop_carried,
                                    const char* blocker, std::optional<size_t> crossed_loop) {
  const auto& first = recorder.explanation.accesses[old.record];
  const auto& second = recorder.explanation.accesses[next.record];
  ReuseHandoffWitness witness{old.record,
                              next.record,
                              crossed_loop,
                              blocker ? blocker : "candidate",
                              "not_evaluated",
                              "not_evaluated",
                              "not_evaluated",
                              "not_evaluated",
                              {},
                              "not_evaluated"};
  if (blocker) return witness;

  // Compare spans at equal bases only. The planner still owns the relative
  // placement, and a diagnostic must not claim the allocations actually alias.
  witness.local_intersection =
      first.footprint == "exact" && second.footprint == "exact" ? "proved_at_equal_bases" : "unknown";
  if (loop_carried) {
    witness.indexed_order = "loop_backedge_not_in_index";
    witness.value_dependency = "unknown_value_dependency";
  } else {
    witness.indexed_order = order.HappensBefore(old.node, next.node) ? "ordered_in_index" : "not_in_index";
    witness.value_dependency =
        DescribeStoreReload(recorder.operations[old.record], recorder.operations[next.record]);
  }
  witness.completion =
      !loop_carried && !CoversControlPath(next, old) ? "unknown_bypass_path" : "unknown_async_release";
  return witness;
}

void RecordGmDependencies(PairRecorder& recorder, const OrderIndex& order) {
  std::unordered_map<const Var*, size_t> store_by_result;
  for (size_t index = 0; index < recorder.operations.size(); ++index) {
    const auto& op = recorder.operations[index];
    const auto& access = recorder.explanation.accesses[index];
    if (!op.call || !op.result) continue;
    if (op.endpoint.access_kind == AccessKind::Read && IsOp(op.call, "tile.store") && access.index == 0) {
      store_by_result.emplace(op.result.get(), index);
      continue;
    }
    if (op.endpoint.access_kind != AccessKind::Write || !IsOp(op.call, "tile.load") ||
        op.call->args_.empty()) {
      continue;
    }
    const auto store = store_by_result.find(AsVarLike(op.call->args_[0]).get());
    if (store == store_by_result.end()) continue;
    const auto& old = recorder.operations[store->second];
    if (recorder.explanation.accesses[store->second].interval == access.interval ||
        !CoversControlPath(old.endpoint, op.endpoint)) {
      continue;
    }
    auto witness = DescribeWitness(recorder, order, old.endpoint, op.endpoint, false, nullptr, std::nullopt);
    witness.reason = "store_to_reload_ssa";
    if (witness.value_dependency == "proved_same_gm_raw") {
      const auto tensor = AsTensorTypeLike(old.result->GetType());
      witness.gm_base = tensor->memref_ ? (*tensor->memref_)->base_->name_hint_ : old.result->name_hint_;
    }
    recorder.explanation.gm_dependencies.push_back(std::move(witness));
  }
}

enum class HandoffRule : uint8_t { Legacy, ExplicitStore, OperandRoles };

ReuseDirectionExplanation ExplainDirection(size_t old, size_t next, bool loop_carried,
                                           const AllocationFrontier& prior, const AllocationFrontier& later,
                                           const PairRecorder& recorder, const OrderIndex& order,
                                           const AccessCollector& collector, HandoffRule rule) {
  ReuseDirectionExplanation direction{old, next, loop_carried, "no_handoff", {}};
  if (const char* blocker = FrontierBlocker(prior, later)) {
    direction.reason = blocker;
    return direction;
  }
  constexpr size_t kWitnessLimit = 256;
  for (const auto& terminal : prior.terminal) {
    for (const auto& initial : later.initial_write) {
      std::optional<size_t> loop;
      const char* blocker = HandoffBlocker(terminal, initial, loop_carried, &loop);
      const char* extension_blocker = nullptr;
      if (rule == HandoffRule::ExplicitStore && !blocker) {
        extension_blocker = ExplicitStoreRuleBlocker(collector, terminal, initial, loop_carried);
      }
      if (rule == HandoffRule::OperandRoles && !blocker) {
        extension_blocker = OperandRoleRuleBlocker(prior, later, terminal, initial);
      }
      const bool eligible = !blocker && !extension_blocker;
      if (extension_blocker && direction.reason == "no_handoff") direction.reason = "no_qualified_handoff";
      if (direction.witnesses.size() == kWitnessLimit) {
        direction.witnesses_truncated = true;
        if (direction.reason == "candidate") return direction;
        if (!eligible) continue;
        // Preserve a qualifying endpoint pair even when the first one comes
        // after the diagnostics cap. Promotion itself never uses this cap.
        direction.witnesses.pop_back();
      }
      if (eligible) direction.reason = "candidate";
      const auto* witness_blocker =
          rule == HandoffRule::OperandRoles && !blocker ? extension_blocker : blocker;
      auto witness = DescribeWitness(recorder, order, terminal, initial, loop_carried, witness_blocker, loop);
      if (rule == HandoffRule::ExplicitStore && !blocker) {
        witness.explicit_store_rule = extension_blocker ? extension_blocker : "qualified";
        if (witness.explicit_store_rule == "shared_gm_storage") {
          witness.value_dependency = "proved_shared_gm_storage_unknown_window";
        }
      }
      direction.witnesses.push_back(std::move(witness));
      if (direction.witnesses_truncated && eligible) return direction;
    }
  }
  return direction;
}

void ExplainRequestedPair(const AllocationPlan& plan, const AccessCollector& collector,
                          const FrontierModels& models, const OrderIndex* extended_order,
                          const OrderIndex* operand_role_order, PairRecorder& recorder) {
  auto& explanation = recorder.explanation;
  RecordGmDependencies(recorder, collector.Order());
  const PairKey requested{recorder.first, recorder.second};
  for (const auto& separation : plan.separations) {
    if (NormalizePair(separation.first, separation.second) == requested) {
      explanation.separations.insert(explanation.separations.end(), separation.reasons.begin(),
                                     separation.reasons.end());
    }
  }
  explanation.pair_gate = "eligible";
  if (!explanation.separations.empty()) {
    explanation.pair_gate = "hard_separation";
  } else if (const char* blocker =
                 LifetimePairBlocker(plan.intervals[requested.first], plan.intervals[requested.second])) {
    explanation.pair_gate = blocker;
  }
  if (explanation.visited_by_enumerator) {
    explanation.enumeration_reason = "visited";
  } else if (explanation.pair_gate != "eligible" && explanation.pair_gate != "hard_separation") {
    explanation.enumeration_reason = explanation.pair_gate;
  } else if (!models.legacy[requested.first].complete || !models.legacy[requested.second].complete) {
    explanation.enumeration_reason = "incomplete_accesses";
  } else {
    explanation.enumeration_reason = "no_cross_resource_frontiers";
  }

  const auto ordered = LifetimeOrder(plan, requested);
  if (explanation.pair_gate != "eligible") return;
  const auto describe = [&](const std::vector<AllocationFrontier>& views, const OrderIndex& order,
                            HandoffRule rule) {
    return std::vector<ReuseDirectionExplanation>{
        ExplainDirection(ordered.first, ordered.second, false, views[ordered.first], views[ordered.second],
                         recorder, order, collector, rule),
        ExplainDirection(ordered.second, ordered.first, true, views[ordered.second], views[ordered.first],
                         recorder, order, collector, rule)};
  };
  explanation.legacy_directions = describe(models.legacy, collector.Order(), HandoffRule::Legacy);
  explanation.explicit_store_directions =
      extended_order ? describe(models.explicit_store, *extended_order, HandoffRule::ExplicitStore)
                     : describe(models.legacy, collector.Order(), HandoffRule::ExplicitStore);
  if (operand_role_order) {
    const auto& views = models.operand_roles;
    if (OperandRoleLifetimesPermitReuse(plan, ordered.first, ordered.second)) {
      explanation.operand_role_direction =
          ExplainDirection(ordered.first, ordered.second, false, views[ordered.first], views[ordered.second],
                           recorder, *operand_role_order, collector, HandoffRule::OperandRoles);
    } else {
      explanation.operand_role_direction =
          ReuseDirectionExplanation{ordered.first, ordered.second, false, "same_lifetime_point", {}};
    }
  }
}

std::vector<RecognizedReusePenalty> Recognize(const FunctionPtr& func, const AllocationPlan& allocation_plan,
                                              const backend::Backend& backend, ReuseEnumeration enumeration,
                                              PairRecorder* recorder) {
  if (!func || allocation_plan.intervals.empty()) return {};

  std::unordered_map<const Var*, size_t> interval_by_base;
  for (size_t index = 0; index < allocation_plan.intervals.size(); ++index) {
    const auto tile = As<TileType>(allocation_plan.intervals[index].variable->GetType());
    if (!tile || !tile->memref_) continue;
    interval_by_base.emplace(GetDefinedMemRef(tile)->base_.get(), index);
  }

  TupleResultCollector tuple_result_collector;
  tuple_result_collector.VisitStmt(func->body_);
  AccessCollector collector(allocation_plan, std::move(interval_by_base), tuple_result_collector.Elements(),
                            &backend, recorder, func->GetAttr<bool>(kAttrBufferIrSelected, false));
  collector.Collect(func->body_);

  FrontierModels models;
  const auto interval_count = collector.Summaries().size();
  models.legacy.reserve(interval_count);
  for (size_t index = 0; index < collector.Summaries().size(); ++index) {
    models.legacy.push_back(BuildFrontier(collector.Summaries()[index], collector.Order()));
  }
  std::optional<OrderIndex> extended_order;
  if (!collector.ProvedStores().empty()) {
    extended_order.emplace(collector.Order().WithAdditionalAccesses(collector.ProvedStoreNodes()));
    models.explicit_store.reserve(interval_count);
    for (size_t index = 0; index < interval_count; ++index) {
      models.explicit_store.push_back(
          BuildExtendedFrontier(collector, *extended_order, allocation_plan, index));
    }
  }
  std::optional<OrderIndex> operand_role_order;
  if (!collector.OperandRoleNodes().empty()) {
    operand_role_order.emplace(collector.Order().WithAdditionalAccesses(collector.OperandRoleNodes()));
    models.operand_roles.reserve(interval_count);
    for (size_t index = 0; index < interval_count; ++index) {
      models.operand_roles.push_back(
          BuildOperandRoleFrontier(collector, *operand_role_order, allocation_plan, index));
    }
  }

  std::vector<RecognizedReusePenalty> penalties =
      enumeration == ReuseEnumeration::ReferenceAllPairs
          ? EnumerateAllPairs(allocation_plan, models, collector, recorder)
          : EnumerateIndexedSweep(allocation_plan, models, collector, recorder);
  std::sort(penalties.begin(), penalties.end(),
            [](const RecognizedReusePenalty& lhs, const RecognizedReusePenalty& rhs) {
              return std::tie(lhs.first_interval, lhs.second_interval) <
                     std::tie(rhs.first_interval, rhs.second_interval);
            });
  if (recorder) {
    ExplainRequestedPair(allocation_plan, collector, models, extended_order ? &*extended_order : nullptr,
                         operand_role_order ? &*operand_role_order : nullptr, *recorder);
  }
  return penalties;
}

}  // namespace

std::vector<RecognizedReusePenalty> RecognizeReusePenalties(const FunctionPtr& func,
                                                            const AllocationPlan& allocation_plan,
                                                            const backend::Backend& backend,
                                                            ReuseEnumeration enumeration) {
  return Recognize(func, allocation_plan, backend, enumeration, nullptr);
}

ReusePairExplanation ExplainReusePenalties(const FunctionPtr& func, const AllocationPlan& allocation_plan,
                                           const backend::Backend& backend, size_t first_interval,
                                           size_t second_interval, ReuseEnumeration enumeration) {
  CHECK(func && first_interval != second_interval && first_interval < allocation_plan.intervals.size() &&
        second_interval < allocation_plan.intervals.size())
      << "ExplainReusePenalties requires two distinct interval IDs in the supplied allocation plan";
  ReusePairExplanation result;
  result.target = backend.GetTargetName();
  result.buffer_ir_selected = func->GetAttr<bool>(kAttrBufferIrSelected, false);
  const auto pair = NormalizePair(first_interval, second_interval);
  PairRecorder recorder{pair.first, pair.second, result, {}};
  result.production_edges = Recognize(func, allocation_plan, backend, enumeration, &recorder);
  return result;
}

}  // namespace dsa_adapter
}  // namespace ir
}  // namespace pypto
