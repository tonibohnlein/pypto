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
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "caller_gm_disjointness.h"
#include "dynamic_store_reuse.h"
#include "loop_placement_ranges.h"
#include "pipeline_reuse.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_allocator_policy.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"
#include "pypto/ir/transforms/dsa/memref_dsa_adapter.h"
#include "pypto/ir/transforms/printer.h"
#include "pypto/ir/transforms/utils/buffer_ir_selection.h"
#include "pypto/ir/transforms/utils/buffer_view_analysis.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/lifetime_analysis.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/reserve_buffer_utils.h"
#include "pypto/ir/transforms/utils/stmt_dependency_analysis.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "reuse_access_facts.h"
#include "reuse_guarded_transfer.h"
#include "reuse_index_dependency.h"
#include "reuse_issue_dependency.h"

namespace pypto {
namespace ir {
namespace dsa_adapter {
namespace {

using reuse_access::AccessKind;
using reuse_access::ByteSpan;
using reuse_access::ExplicitStoreAccess;
using reuse_access::ExplicitStoreStatus;
using reuse_access::Occurrence;
using reuse_access::OperandPosition;
using reuse_access::PayloadCoverage;
using reuse_access::Site;
using reuse_access::VectorOperandFact;
using reuse_access::VectorOperandRole;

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
constexpr size_t kDirectionalAccessLimit = 32;
constexpr size_t kDirectionalControlDepthLimit = 16;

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
  // Node, expression and phase are already stored above; retain just the
  // operand coordinates here so frontiers do not duplicate the full site.
  size_t operand_index = 0;
  OperandPosition operand_position = OperandPosition::Argument;
  [[nodiscard]] Site GetSite() const {
    return {node, global_order, operand_position, operand_index, access_kind};
  }
  void SetSite(const Site& site) {
    operand_position = site.position;
    operand_index = site.operand;
  }
  bool proved_explicit_store = false;
  bool proved_whole_load = false;
  bool exact_operand_role_access = false;
};

const char* ExplicitStoreStatusName(ExplicitStoreStatus status) {
  switch (status) {
    case ExplicitStoreStatus::NotEvaluated:
      return "not_evaluated";
    case ExplicitStoreStatus::FixpipeControl:
      return "fixpipe_control";
    case ExplicitStoreStatus::AtomicStore:
      return "atomic_store";
    case ExplicitStoreStatus::UnsupportedStoreRoute:
      return "unsupported_store_route";
    case ExplicitStoreStatus::NonDenseNdDestination:
      return "non_dense_nd_destination";
    case ExplicitStoreStatus::PackedOrMismatchedDtype:
      return "packed_or_mismatched_dtype";
    case ExplicitStoreStatus::UnsupportedPartitionSignature:
      return "unsupported_partition_signature";
    case ExplicitStoreStatus::PartialOrDynamicValidity:
      return "partial_or_dynamic_validity";
    case ExplicitStoreStatus::NonStaticPartition:
      return "non_static_partition";
    case ExplicitStoreStatus::PartitionOutOfBounds:
      return "partition_out_of_bounds";
    case ExplicitStoreStatus::PartitionShapeMismatch:
      return "partition_shape_mismatch";
    case ExplicitStoreStatus::UnprovedDenseVecProvenance:
      return "unproved_dense_vec_provenance";
    case ExplicitStoreStatus::UnalignedDmaRows:
      return "unaligned_dma_rows";
    case ExplicitStoreStatus::ProvedWholeContiguousNdStore:
      return "proved_whole_contiguous_nd_store";
  }
  INTERNAL_UNREACHABLE << "Internal error: unknown explicit store status";
}

// Convert a row/column in a proven view to an allocation-relative address.
// The callers establish geometry and ownership independently; this helper only
// checks the arithmetic and does not imply that any resulting bytes are touched.
std::optional<uint64_t> RootRelativeOffset(uint64_t origin, uint64_t row, uint64_t pitch, uint64_t col,
                                           uint64_t element_bytes) {
  constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
  if ((row && pitch > kMax / row) || (col && element_bytes > kMax / col)) return std::nullopt;
  const uint64_t row_offset = row * pitch;
  const uint64_t col_offset = col * element_bytes;
  if (row_offset > kMax - origin || col_offset > kMax - origin - row_offset) return std::nullopt;
  return origin + row_offset + col_offset;
}

/// An unknown effect can both observe and retain data until completion.
struct DirectionalAccess {
  AccessEndpoint endpoint;
  std::optional<PipeType> pipe;
  std::optional<ByteSpan> bytes;
  bool pure_write = false;
  bool initial_only = false;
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
  [[nodiscard]] OrderIndex WithAdditionalAccesses(const std::map<size_t, AccessResource>& additions) const {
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
      if (const auto prior = last[resource]) augmented.AddEdge(*prior, node);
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
    case MemorySpace::Scaling:
      break;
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
  // Enclosing branches are recorded in increasing lexical ID order.
  auto second_choice = second.branch_path.begin();
  for (const auto& choice : first.branch_path) {
    while (second_choice != second.branch_path.end() && second_choice->id < choice.id) ++second_choice;
    if (second_choice == second.branch_path.end()) break;
    // Only branches within a crossed loop may choose different arms.
    if (second_choice->id == choice.id && second_choice->alternative != choice.alternative &&
        (!crossed_loop_depth || choice.loop_depth < *crossed_loop_depth)) {
      return false;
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

using StaticRectangle = std::array<int64_t, 2>;

std::optional<StaticRectangle> GetStaticRectangle(const std::vector<ExprPtr>& shape) {
  if (shape.size() != 2) return std::nullopt;
  const auto rows = ConstantValue(shape[0]);
  const auto cols = ConstantValue(shape[1]);
  if (!rows || !cols) return std::nullopt;
  return StaticRectangle{*rows, *cols};
}

bool FitsRectangle(StaticRectangle shape, StaticRectangle offset, StaticRectangle parent) {
  for (size_t axis = 0; axis < shape.size(); ++axis) {
    if (shape[axis] <= 0 || offset[axis] < 0 || offset[axis] > parent[axis] ||
        shape[axis] > parent[axis] - offset[axis]) {
      return false;
    }
  }
  return true;
}

// A full-height prefix of complete NZ box columns is contiguous. Callers
// supply the extents of the instruction that touches the bytes, independently
// of the reservation size. Partial boxes need a different padding contract.
std::optional<ReuseByteRows> BoxedAccumulatorPrefix(const TileType& tile, StaticRectangle touched,
                                                    uint64_t capacity) {
  const auto geometry = tile_view_semantics::GetAccumulatorTileGeometry(tile);
  const auto [rows, cols] = touched;
  const auto shape = GetStaticRectangle(tile.shape_);
  if (!geometry || !shape || !FitsRectangle(touched, {0, 0}, *shape) || rows != geometry->col_stride ||
      cols % geometry->box.cols != 0 || rows > 4095 || cols > 4095) {
    return std::nullopt;
  }
  const auto bytes = static_cast<uint64_t>(rows * cols) * tile.dtype_.GetByte();
  if (bytes > capacity) return std::nullopt;
  return ReuseByteRows{0, 1, 0, bytes};
}

bool IsOrdinaryVecFootprintLayout(const TileTypePtr& tile) {
  if (!tile || !tile->memref_ || tile->memory_space_ != MemorySpace::Vec || tile->shape_.size() != 2) {
    return false;
  }
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  return view.blayout == TileLayout::row_major && view.slayout == TileLayout::none_box &&
         view.pad == PadValue::null && view.compact == CompactMode::null && view.stride.empty() &&
         (!view.start_offset || ConstantValue(view.start_offset) == 0);
}

bool IsA2A3VecStoreDtype(DataType dtype) {
  return dtype == DataType::FP16 || dtype == DataType::BF16 || dtype == DataType::FP32 ||
         dtype == DataType::INT8 || dtype == DataType::UINT8 || dtype == DataType::INT16 ||
         dtype == DataType::UINT16 || dtype == DataType::INT32 || dtype == DataType::UINT32 ||
         dtype == DataType::INT64 || dtype == DataType::UINT64;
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
                       std::optional<PipeType> pipe, bool allow_bf16 = false) {
  if (!tile || kind != AccessKind::Write || pipe != PipeType::V || !IsOp(call, "tile.full") ||
      call->args_.size() != 2) {
    return false;
  }
  // A2/A3 TEXPANDS writes the complete valid rectangle of these native
  // types. The caller still has to establish that it fills the allocation.
  if (tile->dtype_ != DataType::FP16 && tile->dtype_ != DataType::FP32 && tile->dtype_ != DataType::INT16 &&
      tile->dtype_ != DataType::INT32 && !(allow_bf16 && tile->dtype_ == DataType::BF16)) {
    return false;
  }
  const auto shape = As<MakeTuple>(call->args_[0]);
  return shape && AreExprVectorsEqual(shape->elements_, tile->shape_) &&
         (As<ConstInt>(call->args_[1]) || As<ConstFloat>(call->args_[1])) &&
         call->GetKwarg<DataType>("dtype", DataType{}) == tile->dtype_;
}

bool IsDenseScalarElementwise(const CallPtr& call) {
  if (!IsOp(call, "tile.adds") && !IsOp(call, "tile.muls")) return false;
  if (call->args_.size() != 2 || !call->kwargs_.empty()) return false;
  const auto input = As<TileType>(call->args_[0]->GetType());
  const auto scalar = As<ScalarType>(call->args_[1]->GetType());
  const auto output = As<TileType>(call->GetType());
  // The A2/A3 Tile emitter lowers these FP32 signatures to one TADDS/TMULS
  // with matching source and destination geometry and no scratch operand.
  return input && scalar && output && input->dtype_ == DataType::FP32 && scalar->dtype_ == input->dtype_ &&
         output->dtype_ == input->dtype_ && AreExprVectorsEqual(input->shape_, output->shape_) &&
         AreExprVectorsEqual(GetValidShape(input), input->shape_) &&
         AreExprVectorsEqual(GetValidShape(output), output->shape_);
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
  explicit TransferViewAnalysis(const StmtPtr& body, bool collect_footprints)
      : collect_footprints_(collect_footprints) {
    VisitStmt(body);
  }

  ExprPtr DefinitionOf(const VarPtr& value) const {
    const auto it = definitions_.find(value.get());
    return it == definitions_.end() ? nullptr : it->second;
  }

  bool AllowsStaticValidity(const Var* base, StaticRectangle valid, bool is_window) const {
    const auto it = valid_shape_updates_.find(base);
    return it == valid_shape_updates_.end() || (!is_window && it->second == valid);
  }

 protected:
  void VisitStmt_(const AssignStmtPtr& assign) override {
    definitions_.emplace(assign->var_.get(), assign->value_);
    if (collect_footprints_) RecordValidShapeUpdate(assign->value_);
    BufferViewAnalysis::VisitStmt_(assign);
  }

  void VisitStmt_(const EvalStmtPtr& eval) override {
    if (collect_footprints_) RecordValidShapeUpdate(eval->expr_);
    IRVisitor::VisitStmt_(eval);
  }

 private:
  void RecordValidShapeUpdate(const ExprPtr& expression) {
    const auto call = As<Call>(expression);
    if (!IsOp(call, "tile.set_validshape") || call->args_.size() != 3) return;
    const auto tile = As<TileType>(call->args_[0]->GetType());
    if (!tile || !tile->memref_) return;
    const Var* base = GetDefinedMemRef(tile)->base_.get();
    const auto valid = GetStaticRectangle({call->args_[1], call->args_[2]});
    const auto [it, inserted] = valid_shape_updates_.try_emplace(base, valid);
    if (!inserted && it->second != valid) it->second = std::nullopt;
  }

  bool collect_footprints_;
  std::unordered_map<const Var*, ExprPtr> definitions_;
  // A Tile relabel mutates the native descriptor shared by its SSA aliases.
  // Conflicting or symbolic updates make its static validity unprovable here.
  std::unordered_map<const Var*, std::optional<StaticRectangle>> valid_shape_updates_;
};

// Logical MAD mode is separate from physical accumulator coverage.
enum class AccumulatorMode { Initialize, Accumulate, Conditional, Mixed, Unknown, None };

const char* AccumulatorModeName(AccumulatorMode mode) {
  switch (mode) {
    case AccumulatorMode::Initialize:
      return "initialize";
    case AccumulatorMode::Accumulate:
      return "accumulate";
    case AccumulatorMode::Conditional:
      return "conditional";
    case AccumulatorMode::Mixed:
      return "mixed";
    case AccumulatorMode::Unknown:
      return "unknown";
    case AccumulatorMode::None:
      return "none";
  }
  INTERNAL_UNREACHABLE << "Internal error: unknown accumulator mode";
}

std::optional<AccumulatorMode> GetAccumulatorMode(const CallPtr& call, const char* position, size_t index,
                                                  bool write) {
  if (!call) {
    return std::nullopt;
  }
  if (IsOp(call, "tile.matmul") && write && std::string_view(position) == "result") {
    return AccumulatorMode::Initialize;
  }
  if (!IsOp(call, "tile.matmul_acc") || index != 0 || std::string_view(position) != "argument") {
    return std::nullopt;
  }
  if (call->args_.size() == 3) {
    return AccumulatorMode::Accumulate;
  }
  if (call->args_.size() != 4) {
    return std::nullopt;
  }
  if (const auto init = As<ConstBool>(call->args_[3])) {
    return init->value_ ? AccumulatorMode::Initialize : AccumulatorMode::Accumulate;
  }
  if (const auto init = As<ConstInt>(call->args_[3])) {
    return init->value_ != 0 ? AccumulatorMode::Initialize : AccumulatorMode::Accumulate;
  }
  return AccumulatorMode::Conditional;
}

struct RecordedOperation {
  CallPtr call;
  VarPtr result;
  AccessEndpoint endpoint;
  std::optional<AccumulatorMode> accumulator_mode;
  AccumulatorMode first_generation = AccumulatorMode::Unknown;
  bool metadata = false;
  bool supported = false;
};

struct IndexReadSite {
  size_t interval;
  CallPtr call;
  VarPtr result;
  AccessEndpoint endpoint;
};

struct CountedLoop {
  const ForStmt* statement;
  std::optional<uint64_t> trip_count;
  size_t node;
};

std::optional<uint64_t> GetTripCount(const ForStmtPtr& loop) {
  if (loop->kind_ != ForKind::Sequential) return std::nullopt;
  if (AreExprsEqual(loop->start_, loop->stop_)) return 0;
  const auto start = ConstantValue(loop->start_);
  const auto stop = ConstantValue(loop->stop_);
  const auto step = ConstantValue(loop->step_);
  if (!start || !stop || !step || *step <= 0) return std::nullopt;
  if (*start >= *stop) return 0;
  // The signed distance can exceed INT64_MAX even for valid bounds.
  const uint64_t distance = static_cast<uint64_t>(*stop) - static_cast<uint64_t>(*start);
  return 1 + (distance - 1) / static_cast<uint64_t>(*step);
}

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

using loop_placement::ClassifyOverlap;
using loop_placement::IntersectLoopRanges;
using loop_placement::IsEmpty;
using loop_placement::LoopPlacementBudget;
using loop_placement::SubtractLoopRanges;
using loop_placement::TranslateRows;

constexpr size_t kLoopPlacementAccessLimit = 64;
constexpr size_t kLoopPlacementWitnessLimit = 256;

struct AccessRecorder {
  explicit AccessRecorder(std::vector<ReuseOperandAccess>& accesses) : accesses(accesses) {}

  std::vector<ReuseOperandAccess>& accesses;
  std::vector<RecordedOperation> operations;
  const ForStmt* loop = nullptr;
  std::optional<size_t> loop_id;
  std::optional<std::pair<size_t, size_t>> pair;
  bool overflow = false;

  bool Includes(size_t interval, const std::vector<size_t>& loop_stack) {
    if (pair) return interval == pair->first || interval == pair->second;
    if (!loop_id || loop_stack.empty() || loop_stack.back() != *loop_id) return false;
    if (accesses.size() == kLoopPlacementAccessLimit) {
      overflow = true;
      return false;
    }
    return true;
  }
};

struct PairRecorder {
  PairRecorder(size_t first, size_t second, ReusePairExplanation& explanation, const FunctionPtr& callee,
               const ProgramPtr& program)
      : first(first),
        second(second),
        explanation(explanation),
        inventory(explanation.accesses),
        callee(callee),
        caller_storage(program) {
    inventory.pair.emplace(first, second);
  }

  size_t first;
  size_t second;
  ReusePairExplanation& explanation;
  AccessRecorder inventory;
  const FunctionPtr& callee;
  CallerGmDisjointness caller_storage;

  [[nodiscard]] bool Matches(size_t lhs, size_t rhs) const { return lhs == first && rhs == second; }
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

bool IsAllPipeBarrier(const CallPtr& call) {
  return IsOp(call, "system.bar_all") && call->args_.empty() && call->kwargs_.empty();
}

bool IsManualSync(const CallPtr& call) {
  return core_affinity::IsPipeBarrier(call) || core_affinity::IsBufferToken(call) ||
         IsOp(call, "system.set_flag") || IsOp(call, "system.wait_flag") || IsOp(call, "system.fence") ||
         IsOp(call, "system.sync_src") || IsOp(call, "system.sync_dst") || IsOp(call, "system.syncall") ||
         IsOp(call, "system.sync_set") || IsOp(call, "system.sync_wait") ||
         IsOp(call, "system.set_intra_block") || IsOp(call, "system.wait_intra_block");
}

class AccessCollector : public IRVisitor {
 public:
  AccessCollector(const AllocationPlan& plan, std::unordered_map<const Var*, size_t> interval_by_base,
                  TupleResultElements tuple_results, const backend::Backend* backend,
                  AccessRecorder* recorder, bool buffer_ir_selected, const std::vector<VarPtr>& params)
      : plan_(plan),
        interval_by_base_(std::move(interval_by_base)),
        tuple_results_(std::move(tuple_results)),
        backend_(backend),
        recorder_(recorder),
        track_issue_dependencies_(recorder && recorder->pair &&
                                  plan.intervals[recorder->pair->first].memory_space == MemorySpace::Acc &&
                                  plan.intervals[recorder->pair->second].memory_space == MemorySpace::Acc),
        track_index_dependencies_(recorder && recorder->pair &&
                                  plan.intervals[recorder->pair->first].memory_space == MemorySpace::Vec &&
                                  plan.intervals[recorder->pair->second].memory_space == MemorySpace::Vec),
        buffer_ir_selected_(buffer_ir_selected),
        use_directional_policy_(
            !buffer_ir_selected && backend->GetExtension<backend::AscendTargetSpec>() &&
            std::any_of(plan.intervals.begin(), plan.intervals.end(),
                        [](const auto& interval) { return interval.memory_space == MemorySpace::Vec; })),
        summaries_(plan.intervals.size()) {
    if (TracksDirection()) {
      for (const auto& param : params) {
        if (track_issue_dependencies_ || track_index_dependencies_) parameters_.insert(param.get());
        const auto scalar = As<ScalarType>(param->GetType());
        if (scalar && scalar->dtype_ == DataType::BOOL) boolean_parameters_.push_back(param.get());
        if (scalar) scalar_parameters_.insert(param.get());
        if (const auto interval = FindInterval(param)) parameter_intervals_.insert(*interval);
      }
    }
  }

  void Collect(const StmtPtr& body) {
    body_ = body;
    VisitRegion(body);
    if (TracksDirection()) Views();
    order_.Finalize();
  }

  const std::vector<AllocationAccessSummary>& Summaries() const { return summaries_; }
  const OrderIndex& Order() const { return order_; }
  const std::map<size_t, AccessResource>& ProvedStoreNodes() const { return proved_store_nodes_; }
  const std::map<size_t, std::vector<AccessEndpoint>>& ProvedStores() const { return proved_stores_; }
  const std::map<size_t, AccessResource>& OperandRoleNodes() const { return operand_role_nodes_; }
  const std::map<size_t, OperandRoleUpdate>& OperandRoleUpdates() const { return operand_role_updates_; }
  const std::vector<DirectionalAccess>& DirectionalAccesses(size_t interval) const {
    static const std::vector<DirectionalAccess> empty;
    const auto found = directional_accesses_.find(interval);
    return found == directional_accesses_.end() ? empty : found->second;
  }
  const std::map<size_t, CountedLoop>& Loops() const { return loops_; }
  const std::map<size_t, ExprPtr>& Guards() const { return guards_; }
  const std::vector<AccessEndpoint>& AllPipeFences() const { return all_pipe_fences_; }
  const TransferViewAnalysis& Definitions() const { return Views(); }
  const std::vector<const Var*>& BooleanParameters() const { return boolean_parameters_; }
  const auto& IntervalsByBase() const { return interval_by_base_; }
  bool HasRepeatingLoop() const { return has_repeating_loop_; }
  bool HasEarlyExit() const { return has_early_exit_; }
  bool HasUnmodelledSync() const { return unmodelled_sync_; }
  bool IsInvariantLoopScalar(const Var* var, const CountedLoop& loop) const {
    const auto definition = definition_nodes_.find(var);
    return scalar_parameters_.count(var) != 0 ||
           (definition != definition_nodes_.end() && definition->second < loop.node);
  }
  bool ExceedsDirectionalControlDepth() const { return exceeds_directional_control_depth_; }
  bool IsParameterInterval(size_t interval) const { return parameter_intervals_.count(interval) != 0; }
  bool IsParameter(const Var* var) const { return parameters_.count(var) != 0; }
  bool IsLoopInduction(const Var* var, const AccessEndpoint& endpoint) const {
    return std::any_of(endpoint.loop_stack.begin(), endpoint.loop_stack.end(), [&](size_t id) {
      const auto found = loops_.find(id);
      return found != loops_.end() && found->second.statement && found->second.trip_count &&
             found->second.statement->loop_var_.get() == var;
    });
  }
  const std::vector<IndexReadSite>& IndexReadSites() const { return index_read_sites_; }
  bool IndexReadSitesOverflow() const { return index_read_sites_.size() > kIndexReadSiteLimit; }
  std::optional<size_t> DefinitionOrder(const Var* var) const {
    const auto found = definition_orders_.find(var);
    return found == definition_orders_.end() ? std::nullopt : std::optional{found->second};
  }
  std::optional<size_t> DefinitionNode(const Var* var) const {
    const auto found = definition_nodes_.find(var);
    return found == definition_nodes_.end() ? std::nullopt : std::optional{found->second};
  }
  std::optional<size_t> IntervalOf(const VarPtr& value) const { return FindInterval(value); }
  bool DiagnosticWritesOverflow() const { return diagnostic_writes_.size() > kDiagnosticWriteLimit; }
  std::optional<bool> MayWriteBetween(size_t interval, std::optional<size_t> begin, size_t end,
                                      size_t& budget, std::optional<size_t>& blocking_node,
                                      std::optional<size_t>& blocking_interval) const {
    for (const auto& entry : diagnostic_writes_) {
      if (budget == 0) return std::nullopt;
      --budget;
      if ((!begin || entry.first > *begin) && entry.first < end &&
          (entry.second == interval || entry.second == kNoAccessRecord)) {
        blocking_node = entry.first;
        if (entry.second != kNoAccessRecord) blocking_interval = entry.second;
        return true;
      }
    }
    return false;
  }
  bool IsConditionalDefinition(const Var* var, const AccessEndpoint& issue) const {
    const auto found = definition_scopes_.find(var);
    if (found == definition_scopes_.end()) return false;
    const auto& [branches, loops] = found->second;
    if (!branches.empty() || loops.size() > issue.loop_stack.size() ||
        !std::equal(loops.begin(), loops.end(), issue.loop_stack.begin())) {
      return true;
    }
    for (size_t id : loops) {
      const auto loop = loops_.find(id);
      if (loop == loops_.end() || !loop->second.statement ||
          loop->second.statement->kind_ != ForKind::Sequential || !loop->second.trip_count ||
          *loop->second.trip_count == 0) {
        return true;
      }
    }
    return false;
  }

  const char* DirectionalPolicyBlocker() const {
    if (!use_directional_policy_) return "unsupported_lowering";
    if (exceeds_directional_control_depth_) return "control_depth_limit";
    if (unmodelled_sync_) return "unmodelled_sync";
    if (has_early_exit_) return "unknown_early_exit";
    if (has_repeating_loop_) return "potentially_repeating_loop";
    if (all_pipe_fences_.size() > kDirectionalAccessLimit) return "fence_analysis_limit";
    return nullptr;
  }

  bool OperandsPredateStore(const CallPtr& call, const AccessEndpoint& store,
                            const AccessEndpoint& writer) const {
    const bool definitions_predate =
        std::all_of(call->args_.begin(), call->args_.end(), [&](const ExprPtr& value) {
          if (As<ConstInt>(value) || As<ConstFloat>(value)) return true;
          const auto variable = AsVarLike(value);
          if (!variable) return false;
          if (scalar_parameters_.count(variable.get())) return true;
          const auto it = definition_nodes_.find(variable.get());
          // Lexical SSA definitions precede their dominating uses. A definition
          // before the store cannot consume its GM result or data read after it.
          return it != definition_nodes_.end() && it->second < store.node;
        });
    if (!definitions_predate) return false;
    const auto interval = FindInterval(AsVarLike(call->args_[0]));
    if (!interval) return false;
    const auto& source_accesses = DirectionalAccesses(*interval);
    if (source_accesses.empty() || source_accesses.size() > kDirectionalAccessLimit) return false;
    // Destination-passing writes can mutate the tile used by an earlier SSA
    // value. Inspect the physical root, including its other aliases.
    return std::none_of(source_accesses.begin(), source_accesses.end(), [&](const auto& access) {
      return store.node < access.endpoint.node && access.endpoint.node < writer.node &&
             (!access.bytes || access.endpoint.access_kind == AccessKind::Write) &&
             ControlPathsCompatible(access.endpoint, writer, std::nullopt);
    });
  }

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

  bool HasBlockAlignedRows(const VarPtr& value) const {
    const auto pitch = Views().Get(value).row_bytes;
    return pitch && *pitch % kVecBlockBytes == 0;
  }

  // Reconstruct a DMA window before flattening. The generic view analysis
  // intentionally forgets the root at reshape (a slice may have row gaps).
  std::optional<ByteSpan> FlattenedStore(const VarPtr& flat, size_t interval) const {
    const auto reshape = As<Call>(Views().DefinitionOf(flat));
    if (!IsOp(reshape, "tile.reshape") || reshape->args_.size() != 2) return {};
    const auto slice = AsVarLike(reshape->args_[0]);
    if (!slice || !SameAllocation(flat, slice)) return {};
    const auto window = As<Call>(Views().DefinitionOf(slice));
    if (!IsOp(window, "tile.slice") || window->args_.size() != 3 ||
        AsVarLike(window->args_[0]) != plan_.intervals[interval].variable ||
        !IsOp(As<Call>(Views().DefinitionOf(plan_.intervals[interval].variable)), "tile.cast")) return {};
    const auto bytes = ContiguousSlice(slice, interval);
    const auto tile = As<TileType>(flat->GetType());
    if (!bytes || tile->dtype_ != As<TileType>(slice->GetType())->dtype_ || tile->shape_.size() != 2 ||
        !IsFullyValidTile(tile) || ConstantValue(tile->shape_[0]) != 1) return {};
    const auto layout = tile_view_semantics::GetEffectiveTileView(*tile);
    const auto ref = GetDefinedMemRef(tile);
    const auto cols = ConstantValue(tile->shape_[1]);
    if (layout.blayout != TileLayout::row_major || layout.slayout != TileLayout::none_box ||
        layout.pad != PadValue::null || layout.compact != CompactMode::null || !layout.stride.empty() ||
        (layout.start_offset && ConstantValue(layout.start_offset) != 0) || ref->slot_index_ ||
        ref->slot_count_ != 1 || ref->is_pinned_ || ConstantValue(ref->byte_offset_) != 0 ||
        bytes->begin != 0 || !cols || *cols <= 0 ||
        static_cast<uint64_t>(*cols) != bytes->end / tile->dtype_.GetByte()) return {};
    return bytes;
  }

  bool IsProvedWholeLoad(const AccessEndpoint& access, uint64_t bytes) const {
    if (access.access_kind != AccessKind::Write || access.route.resource != AccessResource::InboundDma) {
      return false;
    }
    const auto [call, result] = GetStatementCall(access.statement);
    return result && call && IsOp(call, "tile.load") &&
           IsExactOrdinaryDma(call, As<TileType>(result->GetType()), AccessKind::Write,
                              backend_->TryInferPipe(call)) &&
           IsWholeDenseVecView(result, bytes, Views()) && HasBlockAlignedRows(result);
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

  const auto& RightRefills() const { return right_refills_; }
  const auto& AccHandoffs() const { return acc_handoffs_; }
  bool IsRefillProduct(size_t id) const { return refill_products_.count(id) != 0; }

 protected:
  void VisitStmt_(const SeqStmtsPtr& op) override { VisitSequence(op); }

  void VisitStmt_(const AssignStmtPtr& op) override {
    if (TracksDirection()) definition_nodes_.emplace(op->var_.get(), node_stack_.back());
    if (track_index_dependencies_) definition_orders_.emplace(op->var_.get(), global_order_);
    if (track_issue_dependencies_ && (!branch_path_.empty() || !loop_stack_.empty())) {
      definition_scopes_.emplace(op->var_.get(), std::make_pair(branch_path_, loop_stack_));
    }
    RecordValue(op->value_, op->var_);
    ++global_order_;
  }

  void VisitStmt_(const EvalStmtPtr& op) override {
    RecordValue(op->expr_, nullptr);
    ++global_order_;
  }

  void VisitStmt_(const ReturnStmtPtr& op) override {
    if (TracksDirection() && (!loop_stack_.empty() || !branch_path_.empty())) has_early_exit_ = true;
    for (const ExprPtr& value : op->value_) {
      RecordValue(value, nullptr);
      ++global_order_;
    }
  }

  void VisitStmt_(const BreakStmtPtr&) override { has_early_exit_ = true; }
  void VisitStmt_(const ContinueStmtPtr&) override { has_early_exit_ = true; }

  void VisitStmt_(const IfStmtPtr& op) override {
    const size_t branch_id = next_control_id_++;
    if (TracksDirection()) guards_.emplace(branch_id, op->condition_);
    branch_path_.push_back({branch_id, false, loop_stack_.size()});
    CheckDirectionalControlDepth();
    VisitControlFlowBody(op->then_body_);
    branch_path_.pop_back();
    if (op->HasElse()) {
      branch_path_.push_back({branch_id, true, loop_stack_.size()});
      VisitControlFlowBody(op->else_body_);
      branch_path_.pop_back();
    }
  }

  void VisitStmt_(const ForStmtPtr& op) override {
    if (recorder_ && recorder_->loop == op.get()) recorder_->loop_id = next_control_id_;
    if (TracksDirection()) {
      const auto count = GetTripCount(op);
      loops_.emplace(next_control_id_, CountedLoop{op.get(), count, node_stack_.back()});
      has_repeating_loop_ |= !count || *count > 1;
    }
    VisitLoop(op->body_);
  }

  void VisitStmt_(const WhileStmtPtr& op) override {
    if (TracksDirection()) {
      loops_.emplace(next_control_id_, CountedLoop{nullptr, std::nullopt, node_stack_.back()});
      has_repeating_loop_ = true;
    }
    VisitLoop(op->body_);
  }

 private:
  bool TracksDirection() const { return recorder_ || use_directional_policy_; }

  // Match a fresh, pipelined accumulator reduced by pairs of MADs. Never
  // treat an update of a live accumulator as an independent first write.
  std::optional<size_t> FreshReduction(const ForStmtPtr& loop, const VarPtr& initial,
                                       const std::string& stage) const {
    if (!loop || !initial || loop->iter_args_.size() != 1 || loop->return_vars_.size() != 1 ||
        loop->iter_args_[0]->initValue_ != initial || ConstantValue(loop->start_) != 0 ||
        !GetTripCount(loop).value_or(0)) return {};
    const auto id = FindInterval(initial);
    const auto tile = As<TileType>(initial->GetType());
    if (!id || !IsFullyValidTile(tile) || tile->dtype_ != DataType::FP32 ||
        tile->memory_space_ != MemorySpace::Acc || plan_.intervals[*id].variable != initial ||
        FindInterval(loop->return_vars_[0]) != id ||
        utils::StaticPhysicalAllocationBytes(tile, MemorySpace::Acc) != plan_.intervals[*id].size) return {};
    const auto ref = GetDefinedMemRef(tile);
    if (ref->slot_index_ || ref->slot_count_ != 1 || ref->is_pinned_ ||
        ConstantValue(ref->byte_offset_) != 0 || plan_.declared_allocation_sizes.count(ref->base_.get()))
      return {};
    const auto& ops = loop->body_->stmts_->stmts_;
    if (ops.size() != 6) return {};
    VarPtr acc = loop->iter_args_[0];
    for (size_t i = 0; i < 2; ++i) {
      const auto [left, a] = GetStatementCall(ops[2 * i].get());
      const auto [right, b] = GetStatementCall(ops[2 * i + 1].get());
      const auto [mad, result] = GetStatementCall(ops[4 + i].get());
      if (!IsOp(left, "tile.extract") || !IsOp(right, "tile.extract") ||
          !IsOp(mad, "tile.matmul_acc") || mad->args_.size() != 4 ||
          mad->args_[0] != acc || mad->args_[1] != a || mad->args_[2] != b ||
          mad->GetAttr<std::string>("pipeline_membership", "") != stage || FindInterval(result) != id)
        return {};
      if (!i) {
        const auto init = As<Eq>(mad->args_[3]);
        if (!init || init->left_ != loop->loop_var_ || ConstantValue(init->right_) != 0) return {};
      }
      acc = result;
    }
    if (loop->body_->yield_values_[0] != acc) return {};
    return id;
  }

  // A peeled pipeline has two FIX pushes followed by two results drained
  // through pairs of row views. A one-trip steady state executes exactly
  // once, so its first/last handoffs are adjacent to the prologue/epilogue.
  // Charge only neighbours. Older generations can reuse the same storage.
  void FindAccHandoffs(const std::vector<StmtPtr>& outer, size_t middle) {
    const auto bridge = As<ForStmt>(outer[middle]);
    if (!bridge || GetTripCount(bridge) != 1 || middle < 3) return;
    const auto& inner = bridge->body_->stmts_->stmts_;
    size_t cursor = 0;
    while (cursor < inner.size()) {
      const auto [call, var] = GetStatementCall(inner[cursor].get());
      if (!IsOp(call, "tile.load") && !IsOp(call, "tile.transpose_view") &&
          (call || !var || !As<ScalarType>(var->GetType()))) break;
      ++cursor;
    }
    std::array<size_t, 4> ids{};
    std::string stage;
    size_t pos = middle - 3;
    for (size_t i = 0; i < ids.size(); ++i) {
      if (i == 1) pos = cursor;
      if (i == 3) pos = middle + 1;
      const auto& body = i == 1 || i == 2 ? inner : outer;
      auto next = [&]() { return GetStatementCall(pos < body.size() ? body[pos++].get() : nullptr); };
      const auto [create, initial] = next();
      if (!IsOp(create, "tile.create")) return;
      const auto tag = create->GetAttr<std::string>("pipeline_membership", "");
      if (!i) stage = tag;
      if (stage.empty() || tag != stage) return;
      VarPtr popped;
      if (i >= 2) {
        const auto [pop, operand] = next();
        if (!IsOp(pop, "tile.tpop_from_aiv") || !operand || pop->GetKwarg<int>("split", 0) != 0) return;
        popped = operand;
      }
      if (pos == body.size()) return;
      const auto loop = As<ForStmt>(body[pos++]);
      const auto id = FreshReduction(loop, initial, stage);
      if (!id || (i && plan_.intervals[ids[i - 1]].last_use_point >= plan_.intervals[*id].def_point)) return;
      ids[i] = *id;
      const auto& output = loop->return_vars_[0];
      const auto release = next().first;
      if (!release || release->GetKwarg<int>("split", 0) != 0) return;
      if (i < 2) {
        if (!IsOp(release, "tile.tpush_to_aiv") || release->args_.size() != 1 ||
            release->args_[0] != output) return;
        continue;
      }
      if (!IsOp(release, "system.tfree_to_aiv") || release->args_.size() != 1 ||
          release->args_[0] != popped) return;
      const auto bytes = plan_.intervals[*id].size;
      for (size_t half = 0; half < 2; ++half) {
        while (pos < body.size()) {
          const auto [call, var] = GetStatementCall(body[pos].get());
          if (call || !var || !As<ScalarType>(var->GetType())) break;
          ++pos;
        }
        const auto [slice, view] = next();
        const auto store = next().first;
        if (!IsOp(slice, "tile.slice") || slice->args_.size() != 3 || slice->args_[0] != output ||
            !IsOp(store, "tile.store") || store->args_.size() != 3 || store->args_[0] != view ||
            FindInterval(view) != id) return;
        const auto part = As<TileType>(view->GetType());
        if (!IsFullyValidTile(part) || part->dtype_ != DataType::FP32 ||
            utils::StaticPhysicalAllocationBytes(part, MemorySpace::Acc) != bytes / 2 ||
            ConstantValue(GetDefinedMemRef(part)->byte_offset_) != static_cast<int64_t>(half * (bytes / 2)))
          return;
      }
      if (i == 2 && pos != inner.size()) return;
    }
    if (plan_.intervals[ids[0]].size != plan_.intervals[ids[1]].size ||
        plan_.intervals[ids[2]].size != plan_.intervals[ids[3]].size) return;
    for (size_t i = 1; i < ids.size(); ++i) acc_handoffs_.emplace_back(ids[i - 1], ids[i]);
  }

  std::vector<std::pair<size_t, size_t>> acc_handoffs_;

  // Match successive fresh MADs that reuse the same left operand. Each
  // extract must feed its immediate consumer. A FIX store between products
  // does not release the Right operand of the most recent MAD.
  void FindMatrixHandoffs(const SeqStmtsPtr& seq) {
    struct Product {
      VarPtr left;
      VarPtr source;
      size_t right;
      size_t acc;
    };
    std::optional<Product> previous;
    const auto& stmts = seq->stmts_;
    for (size_t i = 0; i + 1 < stmts.size(); ++i) {
      const auto [extract, rhs] = GetStatementCall(stmts[i].get());
      if (IsOp(extract, "tile.tpush_to_aiv")) FindAccHandoffs(stmts, i + 1);
      if (IsOp(extract, "tile.store") && extract->args_.size() == 3 && extract->kwargs_.empty() &&
          !extract->HasAttr("pipeline_membership")) continue;
      if (auto a = As<AssignStmt>(stmts[i]); a && AsVarLike(a->value_)) continue;
      const auto prior = std::exchange(previous, std::nullopt);
      if (!IsOp(extract, "tile.extract") || !rhs || extract->args_.size() != 4 ||
          extract->HasAttr("pipeline_membership")) continue;
      const auto [mad, result] = GetStatementCall(stmts[i + 1].get());
      if (!IsOp(mad, "tile.matmul") || mad->args_.size() != 2 || mad->args_[1] != rhs ||
          mad->HasAttr("pipeline_membership")) continue;
      const auto id = FindInterval(rhs);
      const auto acc = FindInterval(result);
      const auto tile = As<TileType>(rhs->GetType());
      const auto left = AsVarLike(mad->args_[0]);
      const auto source = AsVarLike(extract->args_[0]);
      const auto mat = source ? As<TileType>(source->GetType()) : nullptr;
      if (!id || !acc || !left || !mat || mat->memory_space_ != MemorySpace::Mat ||
          !tile || tile->memory_space_ != MemorySpace::Right ||
          tile->dtype_ != DataType::BF16 || !IsFullyValidTile(tile) ||
          plan_.intervals[*id].variable != rhs || plan_.intervals[*acc].memory_space != MemorySpace::Acc ||
          plan_.intervals[*acc].variable != result ||
          utils::StaticPhysicalAllocationBytes(tile, MemorySpace::Right) != plan_.intervals[*id].size)
        continue;
      const auto ref = GetDefinedMemRef(tile);
      if (ref->slot_index_ || ref->slot_count_ != 1 || ref->is_pinned_ ||
          ConstantValue(ref->byte_offset_) != 0 || plan_.declared_allocation_sizes.count(ref->base_.get()))
        continue;
      if (prior && prior->left == left && prior->source == source && prior->right != *id &&
          prior->acc != *acc && plan_.intervals[prior->right].size == plan_.intervals[*id].size &&
          plan_.intervals[prior->right].last_use_point < plan_.intervals[*id].def_point) {
        right_refills_.emplace_back(prior->right, *id);
        refill_products_.insert(prior->acc);
        refill_products_.insert(*acc);
      }
      previous = Product{left, source, *id, *acc};
      ++i;
    }
  }

  std::vector<std::pair<size_t, size_t>> right_refills_;
  std::unordered_set<size_t> refill_products_;
  void CheckDirectionalControlDepth() {
    exceeds_directional_control_depth_ |=
        branch_path_.size() + loop_stack_.size() > kDirectionalControlDepthLimit;
  }

  struct CompoundFrame {
    size_t entry = 0;
    std::vector<size_t> children;
  };

  void VisitLoop(const ControlFlowBodyPtr& body) {
    const size_t loop_id = next_control_id_++;
    loop_stack_.push_back(loop_id);
    CheckDirectionalControlDepth();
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
    if (!buffer_ir_selected_ && backend_->GetTargetName() == "a2a3") FindMatrixHandoffs(op);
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

  struct VectorOperandProof {
    size_t payload_index;
    PayloadCoverage payload_coverage = PayloadCoverage::Unknown;
    bool whole_result = false;

    // Coverage describes the allocation-level operand proof. In particular,
    // bounded gather payload is not an exact physical lane map.
    [[nodiscard]] VectorOperandFact ForOperand(const Operand& operand, bool write) const {
      if (write) {
        return {VectorOperandRole::Result, whole_result ? PayloadCoverage::Whole : PayloadCoverage::Unknown};
      }
      if (operand.index != payload_index) return {VectorOperandRole::Descriptor, PayloadCoverage::Unknown};
      return {VectorOperandRole::Payload, payload_coverage};
    }
  };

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

  const TransferViewAnalysis& Views() const {
    if (!views_) views_.emplace(body_, recorder_ != nullptr);
    return *views_;
  }

  const char* CheckStoreViewChain(const Operand& operand, const VarPtr& root, uint64_t root_origin,
                                  StaticRectangle root_shape, uint64_t pitch, uint64_t element_bytes) const {
    constexpr size_t kViewDepthLimit = 16;
    const uint64_t allocation = plan_.intervals[operand.interval].size;
    VarPtr value = operand.value;
    for (size_t depth = 0; value != root; ++depth) {
      if (depth == kViewDepthLimit) return "view_depth_limit";
      const auto definition = Views().DefinitionOf(value);
      const auto call = As<Call>(definition);
      const bool slice = IsOp(call, "tile.slice");
      const bool relabel = IsOp(call, "tile.set_validshape");
      VarPtr parent = AsVarLike(definition);
      if ((slice || relabel) && !call->args_.empty()) parent = AsVarLike(call->args_[0]);
      if (!SameAllocation(value, parent)) return "unproved_view_provenance";

      const auto type = As<TileType>(value->GetType());
      const auto parent_type = As<TileType>(parent->GetType());
      if (!IsOrdinaryVecFootprintLayout(type) || !IsOrdinaryVecFootprintLayout(parent_type) ||
          type->dtype_ != parent_type->dtype_) {
        return "unsupported_tile_layout";
      }
      const auto memory = GetDefinedMemRef(type);
      const auto parent_memory = GetDefinedMemRef(parent_type);
      const auto stored = ConstantValue(memory->byte_offset_);
      const auto parent_stored = ConstantValue(parent_memory->byte_offset_);
      if (memory->slot_count_ != 1 || memory->slot_index_ || !stored || *stored < 0 || !parent_stored ||
          *parent_stored < 0 || static_cast<uint64_t>(*parent_stored) > allocation ||
          static_cast<uint64_t>(*stored) > allocation || memory->size_ > allocation - *stored) {
        return "unproved_memref_bounds";
      }

      const auto shape = GetStaticRectangle(type->shape_);
      const auto parent_shape = GetStaticRectangle(parent_type->shape_);
      if (slice) {
        if (call->args_.size() != 3 && call->args_.size() != 4) return "unsupported_subview_signature";
        const auto shape_tuple = As<MakeTuple>(call->args_[1]);
        const auto offset_tuple = As<MakeTuple>(call->args_[2]);
        const auto offsets = offset_tuple ? GetStaticRectangle(offset_tuple->elements_) : std::nullopt;
        const auto native_offsets = Views().Get(value).offsets;
        if (!shape || !parent_shape || !offsets || !native_offsets) return "non_static_slice";
        if (!shape_tuple || GetStaticRectangle(shape_tuple->elements_) != shape) {
          return "inconsistent_subview_shape";
        }
        if (!FitsRectangle(*parent_shape, {0, 0}, root_shape) ||
            !FitsRectangle(*shape, *offsets, *parent_shape) ||
            !FitsRectangle(*shape, *native_offsets, root_shape)) {
          return "slice_out_of_bounds";
        }

        // An explicit validity tuple is passed directly to pto.subview. For
        // the implicit form prove the whole window valid, so differing parent
        // descriptor conventions cannot change the native valid extents.
        const auto valid_tuple = call->args_.size() == 4 ? As<MakeTuple>(call->args_[3]) : nullptr;
        if (call->args_.size() == 4 && !valid_tuple) return "unsupported_subview_signature";
        const auto requested = valid_tuple && !valid_tuple->elements_.empty()
                                   ? GetStaticRectangle(valid_tuple->elements_)
                                   : shape;
        const auto valid = GetStaticRectangle(GetValidShape(type));
        const auto parent_valid = GetStaticRectangle(GetValidShape(parent_type));
        if (!valid || !parent_valid || valid != requested || !FitsRectangle(*valid, {0, 0}, *shape) ||
            !FitsRectangle(*parent_valid, {0, 0}, *parent_shape) ||
            !FitsRectangle(*valid, *offsets, *parent_valid)) {
          return "unproved_subview_validity";
        }

        // InitMemRef can annotate a nested slice using each parent's logical
        // width. The Tile emitter consumes the subview itself, whose native
        // address uses the inherited physical pitch at every step.
        const uint64_t native =
            root_origin + (*native_offsets)[0] * pitch + (*native_offsets)[1] * element_bytes;
        const uint64_t delta = ((*offsets)[0] * (*parent_shape)[1] + (*offsets)[1]) * element_bytes;
        if (*stored != *parent_stored && static_cast<uint64_t>(*stored) != native &&
            (delta > allocation - *parent_stored ||
             static_cast<uint64_t>(*stored) != *parent_stored + delta)) {
          return "inconsistent_memref_offset";
        }
      } else if ((relabel && Views().IsWindow(parent)) || shape != parent_shape || stored != parent_stored) {
        return "unproved_view_provenance";
      } else if (!relabel && !AreExprVectorsEqual(GetValidShape(type), GetValidShape(parent_type))) {
        return "ambiguous_validshape_update";
      }
      value = std::move(parent);
    }
    return nullptr;
  }

  static const char* CheckStorePartition(const CallPtr& call, const TileTypePtr& tile,
                                         const std::optional<StaticRectangle>& valid) {
    const auto destination = AsTensorTypeLike(call->args_[2]->GetType());
    const auto offsets = As<MakeTuple>(call->args_[1]);
    if (!AsVarLike(call->args_[2]) || !IsOrdinaryNdTensor(destination) ||
        destination->dtype_ != tile->dtype_ || destination->shape_.size() != 2 || !offsets ||
        offsets->elements_.size() != 2) {
      return "unsupported_nd_partition";
    }
    const auto gm = GetStaticRectangle(destination->shape_);
    if (!gm) return "non_static_gm_shape";
    // The Tile emitter maps a singleton trailing GM dimension to DN.
    if ((*gm)[1] == 1) return "unsupported_nd_partition";
    if ((*gm)[0] <= 0 || (*gm)[1] <= 0) return "partition_out_of_bounds";
    if (!valid) return nullptr;
    if (!FitsRectangle(*valid, {0, 0}, *gm)) return "partition_out_of_bounds";
    const uint64_t element_bytes = tile->dtype_.GetByte();
    if (static_cast<uint64_t>((*gm)[1]) > std::numeric_limits<int32_t>::max() / element_bytes) {
      return "store_descriptor_limit";
    }
    for (size_t axis = 0; axis < valid->size(); ++axis) {
      const auto offset = ConstantValue(offsets->elements_[axis]);
      if (offset && (*offset < 0 || *offset > (*gm)[axis] - (*valid)[axis])) return "partition_out_of_bounds";
    }
    return nullptr;
  }

  const char* DescribeStoreFootprint(const Operand& operand, const CallPtr& call, const TileTypePtr& tile,
                                     std::optional<PipeType> pipe, ReusePhysicalFootprint& result) const {
    if (call->args_.size() != 3 || pipe != PipeType::MTE3 || !IsOrdinaryStoreControl(call) ||
        GetIntKwarg(call->kwargs_, "atomic", 0) != 0) {
      return "unsupported_store_signature";
    }
    if (!IsOrdinaryVecFootprintLayout(tile)) return "unsupported_tile_layout";
    if (!IsA2A3VecStoreDtype(tile->dtype_)) return "unsupported_store_dtype";
    const auto valid_shape = tile_view_semantics::GetEffectiveTileView(*tile).valid_shape;
    // The Tile emitter elides this ordinary store before creating its partition.
    if (valid_shape.size() == 2 && tile_view_semantics::HasZeroValidExtent(valid_shape)) {
      if (const char* reason = CheckStorePartition(call, tile, std::nullopt)) return reason;
      result.logical_valid_rows = result.must = result.may = ReuseByteRows{};
      return "statically_elided_store";
    }
    const auto valid = GetStaticRectangle(valid_shape);
    const auto shape = GetStaticRectangle(tile->shape_);
    if (!valid || !shape) return "non_static_tile_extents";
    if (!FitsRectangle(*valid, {0, 0}, *shape)) return "invalid_tile_extents";
    // TStoreUb2gmNd2nd uses the penultimate GM dimension as the burst count.
    if ((*valid)[0] >= 4096) return "store_descriptor_limit";

    const auto view = Views().Get(operand.value);
    if (!view.root || !view.offsets || !view.row_bytes || !SameAllocation(operand.value, view.root)) {
      return "unproved_view_provenance";
    }
    const auto root_type = As<TileType>(view.root->GetType());
    if (!IsOrdinaryVecFootprintLayout(root_type) || root_type->dtype_ != tile->dtype_) {
      return "unsupported_tile_layout";
    }
    const auto definition = As<Call>(Views().DefinitionOf(view.root));
    if (!IsOp(definition, "tile.full") && !IsOp(definition, "tile.load") &&
        !IsOp(definition, "tile.create")) {
      return "unproved_storage_owner";
    }
    const auto memory = GetDefinedMemRef(root_type);
    const auto root_origin = ConstantValue(memory->byte_offset_);
    const uint64_t allocation = plan_.intervals[operand.interval].size;
    const uint64_t capacity = backend_->GetMemSize(MemorySpace::Vec);
    if (!root_origin || *root_origin < 0 || memory->slot_count_ != 1 || memory->slot_index_ ||
        static_cast<uint64_t>(*root_origin) > allocation || memory->size_ > allocation - *root_origin ||
        allocation > capacity) {
      return "unproved_memref_bounds";
    }
    const auto root_shape = GetStaticRectangle(root_type->shape_);
    if (!root_shape || !FitsRectangle(*shape, *view.offsets, *root_shape)) return "slice_out_of_bounds";
    const uint64_t pitch = *view.row_bytes;
    const uint64_t element_bytes = tile->dtype_.GetByte();
    if (pitch == 0 || pitch % element_bytes != 0 ||
        pitch / element_bytes != static_cast<uint64_t>((*root_shape)[1]) ||
        static_cast<uint64_t>((*root_shape)[0]) > memory->size_ / pitch) {
      return "unproved_storage_bounds";
    }
    // The root geometry bounds all products below by the checked Vec capacity.
    if (const char* reason =
            CheckStoreViewChain(operand, view.root, *root_origin, *root_shape, pitch, element_bytes)) {
      return reason;
    }
    if (!Views().AllowsStaticValidity(memory->base_.get(), *valid, view.window)) {
      return "ambiguous_validshape_update";
    }
    const auto [row, col] = *view.offsets;
    const auto root_offset = RootRelativeOffset(*root_origin, row, pitch, col, element_bytes);
    if (!root_offset) return "unproved_storage_bounds";
    const uint64_t offset = *root_offset;
    const uint64_t width = (*valid)[1] * element_bytes;
    const uint64_t rows = (*valid)[0];
    result.logical_valid_rows = ReuseByteRows{offset, rows, pitch, width};
    if (const char* reason = CheckStorePartition(call, tile, valid)) return reason;

    // PTO-ISA 01439aa7 TStoreUb2gmNd2nd passes a byte burst length and a UB
    // gap in whole 32-byte blocks to the A2/A3 aligned-copy instruction. For
    // an aligned origin and pitch the programmed UB stride is the inherited
    // pitch. The valid bytes are required; the descriptors leave any padding
    // reads unresolved. The aligned burst must also fit in the owning row.
    const uint64_t rounded_width = (width + kVecBlockBytes - 1) / kVecBlockBytes * kVecBlockBytes;
    if (pitch % kVecBlockBytes != 0 || offset % kVecBlockBytes != 0) return "unaligned_store_geometry";
    if (rounded_width > pitch - col * element_bytes) return "unproved_storage_bounds";
    result.must = result.logical_valid_rows;
    result.may = ReuseByteRows{static_cast<uint64_t>(*root_origin), 1, 0, (*root_shape)[0] * pitch};
    return offset == static_cast<uint64_t>(*root_origin) && rows == static_cast<uint64_t>((*root_shape)[0]) &&
                   width == pitch
               ? "proved_dense_store"
               : "conservative_storage_envelope";
  }

  std::optional<StaticRectangle> StaticOperandDescriptor(const VarPtr& value, MemorySpace space) const {
    const auto type = value ? As<TileType>(value->GetType()) : nullptr;
    if (!type || !type->memref_ || type->memory_space_ != space || Views().IsWindow(value)) {
      return std::nullopt;
    }
    const auto mem = GetDefinedMemRef(type);
    const auto view = tile_view_semantics::GetEffectiveTileView(*type);
    const auto shape = GetStaticRectangle(type->shape_);
    const auto valid = GetStaticRectangle(view.valid_shape);
    if (!shape || !valid || !FitsRectangle(*valid, {0, 0}, *shape) || mem->slot_count_ != 1 ||
        mem->slot_index_ || ConstantValue(mem->byte_offset_) != 0 || !view.stride.empty() ||
        view.start_offset || view.compact != CompactMode::null ||
        !Views().AllowsStaticValidity(mem->base_.get(), *valid, false)) {
      return std::nullopt;
    }
    return valid;
  }

  std::optional<ReuseByteRows> AccStoreReadBytes(const Operand& operand, const CallPtr& call,
                                                 const TileTypePtr& tile) const {
    const auto valid = StaticOperandDescriptor(operand.value, MemorySpace::Acc);
    // A2/A3 TStoreAccNz2nd programs m/n from the source valid extents and
    // source stride from the physical height. Limit this to the ordinary
    // unquantized full-shape ND store whose partition agrees with that view.
    if ((tile->dtype_ != DataType::FP32 && tile->dtype_ != DataType::INT32) || !valid ||
        valid != GetStaticRectangle(tile->shape_) || call->args_.size() != 3 ||
        !IsOrdinaryStoreControl(call) || GetIntKwarg(call->kwargs_, "atomic", 0) != 0 ||
        CheckStorePartition(call, tile, valid)) {
      return std::nullopt;
    }
    return BoxedAccumulatorPrefix(
        *tile, *valid,
        std::min<uint64_t>(GetDefinedMemRef(tile)->size_, plan_.intervals[operand.interval].size));
  }

  // A2/A3 TMATMUL uses Left.ValidRow and Right.ValidCol. In ordinary boxed
  // Acc storage, complete block columns are contiguous when MAD covers all
  // physical rows. An INT32 allocation may reserve more rows than MAD writes.
  std::optional<ReuseByteRows> MadWriteBytes(const Operand& operand, const CallPtr& call,
                                             const VarPtr& result) const {
    const auto* target = backend_->GetExtension<backend::AscendTargetSpec>();
    if (buffer_ir_selected_ || !target || target->toolchain.pto_target_arch != "a2a3" ||
        !SameAllocation(operand.value, result)) {
      return std::nullopt;
    }
    const size_t lhs_index = IsOp(call, "tile.matmul") ? 0 : 1;
    if (call->args_.size() < lhs_index + 2) return std::nullopt;
    // Use the result handle, as PTO codegen does for both forms of MAD. Each
    // operand must have an independently known descriptor. Windows, slots and
    // conflicting descriptor updates need their actual lowering semantics.
    const auto left = AsVarLike(call->args_[lhs_index]);
    const auto right = AsVarLike(call->args_[lhs_index + 1]);
    const auto materialized = [&](const VarPtr& value) {
      if (!value) return false;
      auto definition = As<Call>(Views().DefinitionOf(value));
      if (IsOp(definition, "tile.set_validshape") && !definition->args_.empty()) {
        const auto parent = AsVarLike(definition->args_[0]);
        if (!SameAllocation(parent, value)) return false;
        definition = As<Call>(Views().DefinitionOf(parent));
      }
      return IsOp(definition, "tile.create") || IsOp(definition, "tile.extract") ||
             IsOp(definition, "tile.move");
    };
    if (!materialized(left) || !materialized(right)) return std::nullopt;
    const auto lhs = StaticOperandDescriptor(left, MemorySpace::Left);
    const auto rhs = StaticOperandDescriptor(right, MemorySpace::Right);
    const auto dst = StaticOperandDescriptor(result, MemorySpace::Acc);
    if (!lhs || !rhs || !dst || StaticOperandDescriptor(operand.value, MemorySpace::Acc) != dst) {
      return std::nullopt;
    }
    const auto acc = As<TileType>(result->GetType());
    const auto source = As<TileType>(operand.value->GetType());
    if (source->dtype_ != acc->dtype_ ||
        GetStaticRectangle(source->shape_) != GetStaticRectangle(acc->shape_) ||
        !tile_view_semantics::GetAccumulatorTileGeometry(*source)) {
      return std::nullopt;
    }
    const auto m = (*lhs)[0];
    const auto k = (*lhs)[1];
    const auto n = (*rhs)[1];
    // Restrict the proof to complete boxes. Partial-box writes (including
    // the hardware m==1 promotion) and their padding are not proved here.
    if ((*rhs)[0] != k || (*dst)[0] != m || n > (*dst)[1] || k > 4095) {
      return std::nullopt;
    }
    const auto input_dtype = As<TileType>(left->GetType())->dtype_;
    if (input_dtype != As<TileType>(right->GetType())->dtype_ ||
        !((input_dtype == DataType::INT8 && acc->dtype_ == DataType::INT32) ||
          ((input_dtype == DataType::BF16 || input_dtype == DataType::FP16) &&
           acc->dtype_ == DataType::FP32))) {
      return std::nullopt;
    }
    return BoxedAccumulatorPrefix(
        *acc, {m, n},
        std::min<uint64_t>(GetDefinedMemRef(acc)->size_, plan_.intervals[operand.interval].size));
  }

  std::optional<ReusePhysicalFootprint> DescribePhysicalFootprint(
      const Operand& operand, const AccessEndpoint& endpoint, const CallPtr& call, const TileTypePtr& tile,
      std::optional<PipeType> pipe, bool exact) const {
    if (endpoint.memory_space == MemorySpace::Acc && operand.index == 0 &&
        endpoint.access_kind == AccessKind::Read && pipe == PipeType::FIX && IsOp(call, "tile.store")) {
      const auto* spec = backend_->GetExtension<backend::AscendTargetSpec>();
      if (!buffer_ir_selected_ && spec && spec->toolchain.pto_target_arch == "a2a3") {
        if (const auto bytes = AccStoreReadBytes(operand, call, tile)) {
          return ReusePhysicalFootprint{std::nullopt, bytes, bytes, "proved_boxed_fix_read"};
        }
      }
      return std::nullopt;
    }
    if (endpoint.memory_space != MemorySpace::Vec || operand.index != 0) return std::nullopt;
    const bool store = endpoint.access_kind == AccessKind::Read && IsOp(call, "tile.store");
    const bool fill = endpoint.access_kind == AccessKind::Write && IsOp(call, "tile.full");
    if (!store && !fill) return std::nullopt;
    ReusePhysicalFootprint result;
    const auto* target = backend_->GetExtension<backend::AscendTargetSpec>();
    if (buffer_ir_selected_) {
      result.reason = "buffer_ir_selected";
    } else if (!target || target->toolchain.pto_target_arch != "a2a3") {
      result.reason = "unsupported_target";
    } else if (endpoint.branch_path.size() + endpoint.loop_stack.size() > kDirectionalControlDepthLimit) {
      result.reason = "control_depth_limit";
    } else if (store) {
      result.reason = DescribeStoreFootprint(operand, call, tile, pipe, result);
    } else {
      result.reason = "unproved_dense_fill";
      const auto memory = GetDefinedMemRef(tile);
      if (!exact || memory->slot_count_ != 1 || memory->slot_index_ || memory->size_ == 0 ||
          memory->size_ > backend_->GetMemSize(MemorySpace::Vec)) {
        return result;
      }
      const auto shape = GetStaticRectangle(tile->shape_);
      const auto row_bytes = Views().Get(operand.value).row_bytes;
      if (!shape || !row_bytes) return result;
      const auto pitch = static_cast<uint64_t>(*row_bytes);
      result.logical_valid_rows = result.must = result.may =
          ReuseByteRows{0, static_cast<uint64_t>((*shape)[0]), pitch, pitch};
      result.reason = "proved_dense_fill";
    }
    return result;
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
      const auto definition = Views().DefinitionOf(value);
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
                               std::optional<PipeType> pipe, size_t interval, bool allow_bf16 = false) const {
    const auto tile = value ? As<TileType>(value->GetType()) : nullptr;
    return (IsExactOrdinaryDma(call, tile, kind, pipe) ||
            (UsesDenseVectorOperandContract() && IsExactVectorFill(call, tile, kind, pipe, allow_bf16))) &&
           IsWholeDenseVecView(value, plan_.intervals[interval].size, Views()) && HasBlockAlignedRows(value);
  }

  bool HasExactScalarElementwiseFootprint(const CallPtr& call, const Operand& operand, const VarPtr& result,
                                          AccessKind kind, std::optional<PipeType> pipe) {
    if (pipe != PipeType::V || !UsesDenseVectorOperandContract() || !IsDenseScalarElementwise(call) ||
        !result || operand.index != 0) {
      return false;
    }
    const auto source = AsVarLike(call->args_[0]);
    const auto source_interval = FindInterval(source);
    const auto dest_interval = FindInterval(result);
    if (!source_interval || !dest_interval || *source_interval == *dest_interval ||
        operand.value != (kind == AccessKind::Read ? source : result)) {
      return false;
    }
    for (const auto& value : {source, result}) {
      const auto reference = GetDefinedMemRef(As<TileType>(value->GetType()));
      if (reference->slot_count_ != 1 || reference->slot_index_) return false;
    }
    return IsWholeDenseVecView(source, plan_.intervals[*source_interval].size, Views()) &&
           HasBlockAlignedRows(source) &&
           IsWholeDenseVecView(result, plan_.intervals[*dest_interval].size, Views()) &&
           HasBlockAlignedRows(result);
  }

  bool HasDenseAbsFootprint(const CallPtr& call, const Operand& operand, const VarPtr& result,
                            AccessKind kind, std::optional<PipeType> pipe) {
    // A2/A3 TABS uses TUNARY with matching full valid FP32 rectangles. Its
    // vector mask covers exactly the dense rectangle; partial valid shapes,
    // aliases and other target implementations need independent proof.
    const auto* target = backend_->GetExtension<backend::AscendTargetSpec>();
    if (buffer_ir_selected_ || !target || target->toolchain.pto_target_arch != "a2a3" ||
        pipe != PipeType::V || !IsOp(call, "tile.abs") || call->args_.size() != 1 || !call->kwargs_.empty() ||
        operand.index != 0 || !result) {
      return false;
    }
    const auto source = AsVarLike(call->args_[0]);
    const auto source_interval = FindInterval(source);
    const auto dest_interval = FindInterval(result);
    if (!source_interval || !dest_interval || *source_interval == *dest_interval ||
        operand.value != (kind == AccessKind::Read ? source : result)) {
      return false;
    }
    const auto src = As<TileType>(source->GetType());
    const auto dst = As<TileType>(result->GetType());
    if (!src || !dst || !src->memref_ || !dst->memref_ || src->dtype_ != DataType::FP32 ||
        dst->dtype_ != src->dtype_ || !AreExprVectorsEqual(src->shape_, dst->shape_)) {
      return false;
    }
    for (const auto& value : {source, result}) {
      const auto ref = GetDefinedMemRef(As<TileType>(value->GetType()));
      const auto interval = FindInterval(value);
      const auto shape = GetStaticRectangle(As<TileType>(value->GetType())->shape_);
      if (ref->slot_count_ != 1 || ref->slot_index_ || !interval || !shape ||
          !IsWholeDenseVecView(value, plan_.intervals[*interval].size, Views()) ||
          !Views().AllowsStaticValidity(ref->base_.get(), *shape, Views().IsWindow(value)) ||
          !HasBlockAlignedRows(value)) {
        return false;
      }
    }
    return true;
  }

  // Bounds only constants and monotone min/max, with bounded SSA following.
  // Unknown arithmetic stays unknown; this avoids overflow-prone evaluation.
  std::pair<std::optional<int64_t>, std::optional<int64_t>> ScalarBounds(const ExprPtr& expr,
                                                                         size_t& budget) {
    if (!expr || budget == 0) {
      return {};
    }
    --budget;
    if (const auto value = ConstantValue(expr)) {
      return {*value, *value};
    }
    if (const auto var = AsVarLike(expr)) {
      return ScalarBounds(Views().DefinitionOf(var), budget);
    }
    const auto minimum = As<Min>(expr);
    const auto maximum = As<Max>(expr);
    if (!minimum && !maximum) {
      return {};
    }
    const auto binary = std::dynamic_pointer_cast<const BinaryExpr>(expr);
    const auto [left_lo, left_hi] = ScalarBounds(binary->left_, budget);
    const auto [right_lo, right_hi] = ScalarBounds(binary->right_, budget);
    if (minimum) {
      const auto lo = left_lo && right_lo ? std::optional{std::min(*left_lo, *right_lo)} : std::nullopt;
      const auto hi = left_hi && right_hi ? std::optional{std::min(*left_hi, *right_hi)}
                      : left_hi           ? left_hi
                                          : right_hi;
      return {lo, hi};
    }
    const auto lo = left_lo && right_lo ? std::optional{std::max(*left_lo, *right_lo)}
                    : left_lo           ? left_lo
                                        : right_lo;
    const auto hi = left_hi && right_hi ? std::optional{std::max(*left_hi, *right_hi)} : std::nullopt;
    return {lo, hi};
  }

  std::optional<ReusePhysicalFootprint> DescribeFillpadSource(const CallPtr& call, const Operand& operand,
                                                              const VarPtr& result) {
    ReusePhysicalFootprint unknown{std::nullopt, std::nullopt, std::nullopt,
                                   "fillpad_source_footprint_unproved"};
    if (call->args_.size() != 1 || !result || FindInterval(result) == operand.interval ||
        !FindInterval(result)) {
      return unknown;
    }
    const auto source = AsVarLike(call->args_[0]);
    const auto tile = source ? As<TileType>(source->GetType()) : nullptr;
    const auto output = As<TileType>(call->GetType());
    const auto src_ref = tile && tile->memref_ ? GetDefinedMemRef(tile) : nullptr;
    if (!tile || !output || !src_ref || tile->dtype_ != DataType::FP32 || output->dtype_ != tile->dtype_ ||
        !AreExprVectorsEqual(tile->shape_, output->shape_) || Views().IsWindow(source) ||
        !IsOp(As<Call>(Views().DefinitionOf(source)), "tile.load") || src_ref->slot_count_ != 1 ||
        src_ref->slot_index_ || ConstantValue(src_ref->byte_offset_) != 0) {
      return unknown;
    }
    const auto shape = GetStaticRectangle(tile->shape_);
    const auto valid = GetValidShape(tile);
    const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
    const auto pitch = Views().Get(source).row_bytes;
    if (!shape || (*shape)[0] <= 0 || (*shape)[1] <= 0 ||
        static_cast<uint64_t>((*shape)[1]) > std::numeric_limits<uint64_t>::max() / 4 || valid.size() != 2 ||
        !AreExprsEqual(valid[1], tile->shape_[1]) || !pitch || *pitch <= 0 ||
        static_cast<uint64_t>(*pitch) != static_cast<uint64_t>((*shape)[1]) * 4 ||
        static_cast<uint64_t>((*shape)[0]) >
            std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(*pitch) ||
        *pitch % kVecBlockBytes != 0 || view.blayout != TileLayout::row_major ||
        view.slayout != TileLayout::none_box || view.pad != PadValue::null ||
        view.compact != CompactMode::null || !view.stride.empty() ||
        (view.start_offset && ConstantValue(view.start_offset) != 0) ||
        !Views().AllowsStaticValidity(src_ref->base_.get(), *shape, false) ||
        src_ref->size_ != plan_.intervals[operand.interval].size ||
        src_ref->size_ != static_cast<uint64_t>((*shape)[0]) * static_cast<uint64_t>(*pitch)) {
      return unknown;
    }
    size_t bounds_budget = 64;
    const auto [lower_rows, upper_rows] = ScalarBounds(valid[0], bounds_budget);
    if (!lower_rows || !upper_rows || *lower_rows < 0 || *upper_rows > (*shape)[0]) {
      return unknown;
    }
    const ReuseByteRows may{0, static_cast<uint64_t>((*shape)[0]), static_cast<uint64_t>(*pitch),
                            static_cast<uint64_t>(*pitch)};
    // Even a static source descriptor does not prove a read: TFILLPAD can
    // return when its destination descriptor is empty or was narrowed.
    return ReusePhysicalFootprint{std::nullopt, std::nullopt, may, "proved_fillpad_source_rows"};
  }

  static std::optional<int> GatherMaskPattern(const CallPtr& call, const TileTypePtr& src,
                                              const TileTypePtr& dst) {
    int pattern = 0;
    DataType output_dtype = src->dtype_;
    for (const auto& [key, value] : call->kwargs_) {
      if (key == "mask_pattern") {
        const auto* mask = std::any_cast<int>(&value);
        if (!mask) {
          return std::nullopt;
        }
        pattern = *mask;
      } else if (key == "output_dtype") {
        const auto* dtype = std::any_cast<DataType>(&value);
        if (!dtype) {
          return std::nullopt;
        }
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
    return pattern;
  }

  std::optional<ReusePhysicalFootprint> DescribeAlternatingGatherResult(const CallPtr& call,
                                                                        const Operand& operand,
                                                                        const VarPtr& result) {
    if (call->args_.size() != 1 || !result || result != operand.value) {
      return std::nullopt;
    }
    // This diagnostic accepts the two alternating-lane patterns only. The
    // input may be a checked contiguous slice of a larger dense root, as in
    // top-k; no source-range fact is inferred from the compacted result.
    const auto source = AsVarLike(call->args_[0]);
    const auto src = source ? As<TileType>(source->GetType()) : nullptr;
    const auto dst = As<TileType>(result->GetType());
    const auto source_interval = FindInterval(source);
    if (!src || !dst || !src->memref_ || !dst->memref_ || !source_interval ||
        *source_interval == operand.interval || src->dtype_ != DataType::FP32 ||
        (dst->dtype_ != DataType::FP32 && dst->dtype_ != DataType::INT32) ||
        GetDefinedMemRef(src)->slot_count_ != 1 || GetDefinedMemRef(src)->slot_index_ ||
        GetDefinedMemRef(dst)->slot_count_ != 1 || GetDefinedMemRef(dst)->slot_index_) {
      return std::nullopt;
    }
    const auto pattern = GatherMaskPattern(call, src, dst);
    if (!pattern || (*pattern != 1 && *pattern != 2)) {
      return std::nullopt;
    }
    const auto src_shape = GetStaticRectangle(src->shape_);
    const auto dst_shape = GetStaticRectangle(dst->shape_);
    const auto root = Views().Get(source).root;
    const auto root_type = root ? As<TileType>(root->GetType()) : nullptr;
    const auto root_shape = root_type ? GetStaticRectangle(root_type->shape_) : std::nullopt;
    if (!src_shape || !dst_shape || !root_type || !root_type->memref_ || !root_shape ||
        (*src_shape)[0] != 1 || (*dst_shape)[0] != 1 || (*src_shape)[1] <= 0 || (*src_shape)[1] > 2040 ||
        (*src_shape)[1] % 16 != 0 || (*dst_shape)[1] != (*src_shape)[1] / 2 || !IsFullyValidTile(src) ||
        !IsWholeDenseVecView(result, plan_.intervals[operand.interval].size, Views()) ||
        !Views().AllowsStaticValidity(GetDefinedMemRef(root_type)->base_.get(), *root_shape, false) ||
        !Views().AllowsStaticValidity(GetDefinedMemRef(dst)->base_.get(), *dst_shape, false) ||
        !(IsFullVectorBlockView(source) || ContiguousSlice(source, *source_interval))) {
      return std::nullopt;
    }
    const auto bytes = plan_.intervals[operand.interval].size;
    return ReusePhysicalFootprint{std::nullopt, ReuseByteRows{0, 1, 0, bytes}, ReuseByteRows{0, 1, 0, bytes},
                                  "proved_alternating_gather_result"};
  }

  std::optional<ReusePhysicalFootprint> DescribeRowMaxScratch(const CallPtr& call, const Operand& operand,
                                                              const VarPtr& result) {
    if (call->args_.size() != 2) {
      return std::nullopt;
    }
    ReusePhysicalFootprint unknown{std::nullopt, std::nullopt, std::nullopt,
                                   "row_max_scratch_geometry_unproved"};
    const auto source = AsVarLike(call->args_[0]);
    const auto source_interval = FindInterval(source);
    const auto tile = As<TileType>(operand.value->GetType());
    const auto src = source ? As<TileType>(source->GetType()) : nullptr;
    const auto result_interval = FindInterval(result);
    if (!source_interval || !result_interval || *result_interval == *source_interval ||
        *result_interval == operand.interval || *source_interval == operand.interval || !tile || !src ||
        !tile->memref_ || !src->memref_ || tile->dtype_ != DataType::FP32 || src->dtype_ != DataType::FP32 ||
        !IsWholeDenseVecView(source, plan_.intervals[*source_interval].size, Views()) ||
        !IsWholeDenseVecView(operand.value, plan_.intervals[operand.interval].size, Views()) ||
        GetDefinedMemRef(tile)->slot_count_ != 1 || GetDefinedMemRef(tile)->slot_index_ ||
        GetDefinedMemRef(src)->slot_count_ != 1 || GetDefinedMemRef(src)->slot_index_) {
      return unknown;
    }
    const auto source_shape = GetStaticRectangle(src->shape_);
    const auto scratch_shape = GetStaticRectangle(tile->shape_);
    if (!source_shape || source_shape != scratch_shape ||
        !Views().AllowsStaticValidity(GetDefinedMemRef(src)->base_.get(), *source_shape,
                                      Views().IsWindow(source))) {
      return unknown;
    }
    const auto [rows, cols] = *source_shape;
    // The optimized specializations use a different scratch layout. The
    // generic FillTmp writes one repeat per row when there are at least two
    // complete repeats, then TmpProc and the reduction reread only that repeat.
    // Bound strides and row count so no alternate wide-stride or split path is
    // needed, and exclude a trailing partial repeat.
    const bool optimized = (rows == 64 && cols == 128) || (rows == 32 && cols == 256) ||
                           (rows == 16 && cols == 512) || (rows == 8 && cols == 1024);
    if (optimized || rows <= 0 || rows >= 255 || cols < 128 || cols % 64 != 0 || cols / 8 > 255) {
      return unknown;
    }
    const ReuseByteRows bytes{0, static_cast<uint64_t>(rows), static_cast<uint64_t>(cols) * 4, 256};
    return ReusePhysicalFootprint{std::nullopt, bytes, bytes, "proved_row_max_scratch_rows"};
  }

  std::optional<ReusePhysicalFootprint> DescribeSpecialOperandFootprint(const CallPtr& call,
                                                                        const Operand& operand,
                                                                        const VarPtr& result,
                                                                        std::optional<PipeType> pipe) {
    const auto* target = backend_->GetExtension<backend::AscendTargetSpec>();
    if (buffer_ir_selected_ || !target || target->toolchain.pto_target_arch != "a2a3" ||
        pipe != PipeType::V || !call) {
      return std::nullopt;
    }
    if (IsOp(call, "tile.fillpad") && operand.index == 0 &&
        std::string_view(operand.position) == "argument") {
      return DescribeFillpadSource(call, operand, result);
    }
    if (IsOp(call, "tile.gather_mask") && operand.index == 0 &&
        std::string_view(operand.position) == "result") {
      return DescribeAlternatingGatherResult(call, operand, result);
    }
    if (IsOp(call, "tile.row_max") && operand.index == 1 &&
        std::string_view(operand.position) == "argument") {
      return DescribeRowMaxScratch(call, operand, result);
    }
    return std::nullopt;
  }

  std::optional<ByteSpan> ContiguousSlice(const VarPtr& value, size_t interval) const {
    const auto view = Views().Get(value);
    const auto tile = As<TileType>(value->GetType());
    const uint64_t bytes = plan_.intervals[interval].size;
    if (!view.window || !view.root || !view.offsets || !view.row_bytes || *view.row_bytes <= 0 ||
        !SameAllocation(value, view.root) || !IsWholeDenseVecView(view.root, bytes, Views()) ||
        tile->shape_.size() != 2 || !IsFullyValidTile(tile)) {
      return std::nullopt;
    }
    const auto layout = tile_view_semantics::GetEffectiveTileView(*tile);
    const auto root = As<TileType>(view.root->GetType());
    const auto rows = ConstantValue(tile->shape_[0]);
    const auto cols = ConstantValue(tile->shape_[1]);
    const auto root_rows = ConstantValue(root->shape_[0]);
    const auto root_cols = ConstantValue(root->shape_[1]);
    const auto [row, col] = *view.offsets;
    if (tile->dtype_ != root->dtype_ || layout.blayout != TileLayout::row_major ||
        layout.slayout != TileLayout::none_box || layout.pad != PadValue::null ||
        layout.compact != CompactMode::null ||
        (layout.start_offset && ConstantValue(layout.start_offset) != 0) || !layout.stride.empty() || !rows ||
        !cols || !root_rows || !root_cols || *rows <= 0 || *cols <= 0 || row > *root_rows ||
        *rows > *root_rows - row || col > *root_cols || *cols > *root_cols - col ||
        (*rows > 1 && *cols != *root_cols)) {
      return std::nullopt;
    }
    // The bounds above and the root's checked physical size bound the products.
    const uint64_t row_bytes = *view.row_bytes;
    const uint64_t width = static_cast<uint64_t>(*cols) * tile->dtype_.GetByte();
    const auto root_offset = RootRelativeOffset(0, row, row_bytes, col, tile->dtype_.GetByte());
    if (!root_offset) return std::nullopt;
    const uint64_t offset = *root_offset;
    const uint64_t size = static_cast<uint64_t>(*rows) * width;
    const auto reference = GetDefinedMemRef(tile);
    const auto stored_offset = ConstantValue(reference->byte_offset_);
    // A logical slice can carry the allocation MemRef unchanged. If the
    // MemRef already carries the slice offset, use the root-relative value once.
    if (offset > bytes || size > bytes - offset || offset % kVecBlockBytes != 0 ||
        width % kVecBlockBytes != 0 || !stored_offset || *stored_offset < 0 ||
        (*stored_offset != 0 && static_cast<uint64_t>(*stored_offset) != offset) ||
        reference->slot_count_ != 1 || reference->slot_index_) {
      return std::nullopt;
    }
    return ByteSpan{offset, offset + size};
  }

  std::optional<ByteSpan> ScalarLane(const CallPtr& call, const Operand& operand) {
    if (buffer_ir_selected_ || !call || !backend_->GetExtension<backend::AscendTargetSpec>() ||
        operand.index != 0 || (!IsOp(call, "tile.read") && !IsOp(call, "tile.write")) ||
        call->args_.size() != (IsOp(call, "tile.read") ? 2U : 3U) ||
        !IsWholeDenseVecView(operand.value, plan_.intervals[operand.interval].size, Views())) {
      return std::nullopt;
    }
    const auto indices = As<MakeTuple>(call->args_[1]);
    if (!indices || indices->elements_.size() != 2) return std::nullopt;
    const auto tile = As<TileType>(operand.value->GetType());
    const auto row = ConstantValue(indices->elements_[0]);
    const auto col = ConstantValue(indices->elements_[1]);
    const auto rows = ConstantValue(tile->shape_[0]);
    const auto cols = ConstantValue(tile->shape_[1]);
    if (!row || !col || !rows || !cols || *row < 0 || *row >= *rows || *col < 0 || *col >= *cols) {
      return std::nullopt;
    }
    const uint64_t width = tile->dtype_.GetByte();
    const uint64_t offset = (static_cast<uint64_t>(*row) * *cols + *col) * width;
    return ByteSpan{offset, offset + width};
  }

  void RecordDirectional(const Operand& operand, AccessEndpoint endpoint, const CallPtr& call,
                         std::optional<PipeType> pipe, const Occurrence& fact, bool metadata) {
    const auto& interval = plan_.intervals[operand.interval];
    if (exceeds_directional_control_depth_ || metadata || interval.memory_space != MemorySpace::Vec) return;
    auto& accesses = directional_accesses_[operand.interval];
    // Keep one extra entry to report overflow and disable the analysis for the root.
    if (accesses.size() > kDirectionalAccessLimit) return;
    const auto tile = As<TileType>(operand.value->GetType());
    const auto reference = GetDefinedMemRef(tile);
    endpoint.memory_space = MemorySpace::Vec;
    std::optional<ByteSpan> bytes;
    bool initial_only = false;
    if (reference->slot_count_ == 1 && !reference->slot_index_) {
      if (fact.whole_bytes) {
        bytes = fact.whole_bytes;
      } else if (fact.contiguous_dma) {
        bytes = fact.directional_bytes;
      } else if (const auto lane = ScalarLane(call, operand)) {
        if (IsOp(call, "tile.write") && endpoint.access_kind == AccessKind::Read) {
          // tsetval only accesses one physical lane. Its returned value still
          // imports the incoming contents of every other lane.
          initial_only = true;
          if (lane->begin > 0) accesses.push_back({endpoint, pipe, ByteSpan{0, lane->begin}, false, true});
          if (lane->end < interval.size) {
            bytes = ByteSpan{lane->end, interval.size};
          } else {
            return;
          }
        } else {
          bytes = lane;
        }
      }
    }
    const bool pure_write = bytes && endpoint.access_kind == AccessKind::Write && call &&
                            ((!call->args_.empty() && AsVarLike(call->args_[0]) != operand.value) ||
                             (IsOp(call, "tile.write") && operand.index == 0));
    accesses.push_back({std::move(endpoint), pipe, bytes, pure_write, initial_only});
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
    const auto pattern = GatherMaskPattern(call, src, dst);
    if (!pattern) return std::nullopt;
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
    const int64_t stride = *pattern == 7 ? 1 : (*pattern <= 2 ? 2 : 4);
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
        const auto role = proof.ForOperand(operand, write);
        const auto fact =
            MakeOccurrence(operand, endpoint, call, result, "unclassified_access", PipeType::V, {}, role);
        endpoint.SetSite(fact.site);
        endpoint.record =
            RecordOperand(operand, endpoint, call, result, call->span_, call->op_->name_.c_str(),
                          "unclassified_access", route, PipeType::V, fact);
        if (!eligible) continue;
        if (!role.descriptor() && !role.whole()) {
          unresolved.insert(operand.interval);
          continue;
        }
        auto& update = updates[operand.interval];
        if (role.descriptor()) continue;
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
      if (!IsWholeDenseVecView(value, bytes, Views())) break;
      const auto definition = Views().DefinitionOf(value);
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

  ExplicitStoreAccess DescribeExplicitStore(const CallPtr& call, const Operand& operand,
                                            std::optional<PipeType> pipe) {
    if (!IsOrdinaryStoreControl(call)) {
      return {ExplicitStoreStatus::FixpipeControl};
    }
    if (GetIntKwarg(call->kwargs_, "atomic", 0) != 0) return {ExplicitStoreStatus::AtomicStore};
    if (buffer_ir_selected_ || pipe != PipeType::MTE3) return {ExplicitStoreStatus::UnsupportedStoreRoute};

    const auto source = As<TileType>(operand.value->GetType());
    const auto destination = AsTensorTypeLike(call->args_[2]->GetType());
    if (!AsVarLike(call->args_[2]) || !IsOrdinaryNdTensor(destination)) {
      return {ExplicitStoreStatus::NonDenseNdDestination};
    }
    if (source->dtype_ != destination->dtype_ || !IsByteAddressableUnpacked(source->dtype_)) {
      return {ExplicitStoreStatus::PackedOrMismatchedDtype};
    }
    const auto partition = As<MakeTuple>(call->args_[3]);
    const auto offsets = As<MakeTuple>(call->args_[1]);
    const size_t rank = destination->shape_.size();
    // The Tile emitter uses the explicit partition only for a rank-N GM
    // tensor. Its row order is the dense flattening of the leading axes.
    if (rank <= 2 || !partition || !offsets || partition->elements_.size() != rank ||
        offsets->elements_.size() != rank || source->shape_.size() != 2) {
      return {ExplicitStoreStatus::UnsupportedPartitionSignature};
    }
    if (!IsFullyValidTile(source)) return {ExplicitStoreStatus::PartialOrDynamicValidity};
    for (size_t axis = 0; axis < rank; ++axis) {
      const auto size = ConstantValue(partition->elements_[axis]);
      if (!size || *size <= 0) return {ExplicitStoreStatus::NonStaticPartition};
      const auto parent = ConstantValue(destination->shape_[axis]);
      const auto offset = ConstantValue(offsets->elements_[axis]);
      if ((parent && *size > *parent) || (offset && (*offset < 0 || (parent && *offset > *parent - *size)))) {
        return {ExplicitStoreStatus::PartitionOutOfBounds};
      }
    }
    if (!MatchesFlattenedNdShape(partition->elements_, source->shape_)) {
      return {ExplicitStoreStatus::PartitionShapeMismatch};
    }
    Views();
    if (!HasDenseVecProvenance(operand.value, plan_.intervals[operand.interval].size)) {
      return {ExplicitStoreStatus::UnprovedDenseVecProvenance};
    }
    if (!HasBlockAlignedRows(operand.value)) return {ExplicitStoreStatus::UnalignedDmaRows};
    return {ExplicitStoreStatus::ProvedWholeContiguousNdStore, plan_.intervals[operand.interval].size};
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

  bool IncludesRecordedAccess(size_t interval) const {
    return recorder_ && (recorder_->pair || plan_.intervals[interval].memory_space == MemorySpace::Vec) &&
           recorder_->Includes(interval, loop_stack_);
  }

  Occurrence MakeOccurrence(const Operand& operand, const AccessEndpoint& endpoint, const CallPtr& call,
                            const VarPtr& result, const char* reason, std::optional<PipeType> pipe,
                            ExplicitStoreAccess store = {},
                            std::optional<VectorOperandFact> vector_role = std::nullopt) {
    const auto position = std::string_view(operand.position) == "argument" ? OperandPosition::Argument
                          : std::string_view(operand.position) == "result" ? OperandPosition::Result
                                                                           : OperandPosition::Dependency;
    Occurrence fact{{endpoint.node, endpoint.global_order, position, operand.index, endpoint.access_kind},
                    operand.interval,
                    store,
                    vector_role,
                    std::nullopt,
                    std::nullopt,
                    false,
                    false,
                    false,
                    false};
    if (!IncludesRecordedAccess(operand.interval) &&
        (!use_directional_policy_ || plan_.intervals[operand.interval].memory_space != MemorySpace::Vec)) {
      return fact;
    }
    fact.metadata = std::string_view(reason) == "metadata_only";
    fact.supported = std::string_view(reason) == "classified";
    const bool write = fact.site.phase == AccessKind::Write;
    fact.exact = operand.index == 0 && !write && fact.store.proved();
    // Whole-root evidence and directional windows have different contracts:
    // a pitched physical footprint must not become one contiguous span.
    if (!fact.exact && fact.supported &&
        (IsOp(call, "tile.load") || IsOp(call, "tile.store") || IsOp(call, "tile.full"))) {
      Views();
      fact.exact = HasExactVectorFootprint(call, operand.value, fact.site.phase, pipe, operand.interval,
                                           /*allow_bf16=*/true);
    }
    if (!fact.exact && fact.supported) {
      fact.exact = HasExactScalarElementwiseFootprint(call, operand, result, fact.site.phase, pipe);
    }
    if (fact.exact || (fact.vector_role && fact.vector_role->whole())) {
      fact.whole_bytes = ByteSpan{0, plan_.intervals[operand.interval].size};
    }
    const auto& interval = plan_.intervals[operand.interval];
    const auto accesses = directional_accesses_.find(operand.interval);
    const bool within_limit =
        accesses == directional_accesses_.end() || accesses->second.size() <= kDirectionalAccessLimit;
    if (!fact.whole_bytes && !exceeds_directional_control_depth_ && within_limit && !fact.metadata &&
        !(fact.vector_role && fact.vector_role->descriptor()) && interval.memory_space == MemorySpace::Vec) {
      const auto tile = As<TileType>(operand.value->GetType());
      const auto reference = GetDefinedMemRef(tile);
      if (reference->slot_count_ == 1 && !reference->slot_index_ && !buffer_ir_selected_ &&
          IsExactOrdinaryDma(call, tile, fact.site.phase, pipe)) {
        fact.contiguous_dma = true;
        fact.directional_bytes = ContiguousSlice(operand.value, operand.interval);
      }
    }
    return fact;
  }

  size_t RecordOperand(const Operand& operand, AccessEndpoint endpoint, const CallPtr& call,
                       const VarPtr& result, const Span& span, const char* op, const char* reason,
                       std::optional<AccessRoute> route, std::optional<PipeType> pipe,
                       const Occurrence& fact) {
    endpoint.SetSite(fact.site);
    const bool record_access = IncludesRecordedAccess(fact.interval);
    if (!record_access &&
        (!use_directional_policy_ || plan_.intervals[fact.interval].memory_space != MemorySpace::Vec)) {
      return kNoAccessRecord;
    }
    const bool metadata = fact.metadata;
    const bool supported = fact.supported;
    const bool write = fact.site.phase == AccessKind::Write;
    const bool proved_store = fact.site.operand == 0 && !write && fact.store.proved();
    const bool exact = fact.exact;
    const auto& vector_fact = fact.vector_role;
    const bool descriptor = vector_fact && vector_fact->descriptor();
    const bool full_vector_role = vector_fact && vector_fact->whole();
    const auto allocation_bytes = plan_.intervals[fact.interval].size;
    const auto& store_access = fact.store;
    if (!record_access) {
      RecordDirectional(operand, std::move(endpoint), call, pipe, fact, metadata || descriptor);
      return kNoAccessRecord;
    }

    const auto tile = As<TileType>(operand.value->GetType());
    const auto range = GetAccessRange(operand.value, operand.interval);
    endpoint.memory_space = plan_.intervals[operand.interval].memory_space;
    endpoint.byte_offset = range.offset;
    endpoint.byte_size = range.size;
    endpoint.range_known = range.known;
    endpoint.full_allocation = range.full_allocation;
    const auto record_index = recorder_->accesses.size();
    endpoint.record = record_index;
    ReuseOperandAccess record(operand.interval, endpoint.node, span);
    record.op = op;
    record.position = operand.position;
    const Site site = endpoint.GetSite();
    record.index = site.operand;
    record.expression = site.expression;
    record.phase = write ? "write" : "read";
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
    if (std::string_view(reason) == "unclassified_access" && call && IsOp(call, "tile.store") &&
        call->args_.size() == 4 && operand.index == 0 && !write) {
      if (const auto partition = As<MakeTuple>(call->args_[3])) {
        record.partition_shape = ShapeEvidence(partition->elements_);
      }
      record.store_proof = ExplicitStoreStatusName(store_access.status);
      if (proved_store) {
        proved_stores_.at(operand.interval).back().record = record_index;
        record.effect = "read";
      }
    }

    record.footprint = metadata ? "none" : exact ? "exact" : supported ? "upper_bound" : "unknown";
    if (exact || supported) {
      record.byte_offset = 0;
      record.byte_size = proved_store ? store_access.byte_size : allocation_bytes;
    }
    record.first_write_coverage = !write || metadata ? "not_applicable" : exact ? "proved" : "unknown";
    if (!write && operand.index == 0 && IsOp(call, "pld.tile.remote_store")) {
      record.local_source_completion = "unknown_remote_release";
    }
    const auto accumulator_mode = GetAccumulatorMode(call, operand.position, operand.index, write);
    if (accumulator_mode) {
      record.accumulator_mode = AccumulatorModeName(*accumulator_mode);
    }
    if (!metadata && !descriptor) {
      record.physical_footprint = DescribePhysicalFootprint(operand, endpoint, call, tile, pipe, exact);
      if (const auto special = DescribeSpecialOperandFootprint(call, operand, result, pipe)) {
        record.physical_footprint = special;
      }
      if (supported && HasDenseAbsFootprint(call, operand, result, endpoint.access_kind, pipe)) {
        const auto shape = GetStaticRectangle(tile->shape_);
        const auto pitch = Views().Get(operand.value).row_bytes;
        if (shape && pitch) {
          const ReuseByteRows bytes{0, static_cast<uint64_t>((*shape)[0]), static_cast<uint64_t>(*pitch),
                                    static_cast<uint64_t>(*pitch)};
          record.physical_footprint = ReusePhysicalFootprint{bytes, bytes, bytes, "proved_dense_abs"};
        }
      }
      if (write && accumulator_mode && pipe == PipeType::M) {
        if (const auto bytes = MadWriteBytes(operand, call, result)) {
          record.physical_footprint =
              ReusePhysicalFootprint{std::nullopt, bytes, bytes, "proved_boxed_mad_write"};
          if (*accumulator_mode == AccumulatorMode::Initialize && bytes->width == allocation_bytes) {
            record.first_write_coverage = "proved";
          }
        }
      }
      if (recorder_->loop && pipe && IsOp(call, "tile.write") &&
          std::string_view(operand.position) == "argument") {
        const auto lane = ScalarLane(call, operand);
        const auto reference = GetDefinedMemRef(tile);
        if (lane && reference->slot_count_ == 1 && !reference->slot_index_) {
          // TSETVAL writes one lane. The incoming SSA value supplies all
          // other lanes of the result without a physical read at this op.
          const auto bytes =
              write ? ReuseByteRows{lane->begin, 1, 0, lane->end - lane->begin} : ReuseByteRows{};
          record.physical_footprint = ReusePhysicalFootprint{bytes, bytes, bytes, "proved_scalar_lane"};
        }
      }
    }
    if (vector_fact) {
      const bool bounded = vector_fact->coverage == PayloadCoverage::Bounded;
      record.operand_role = descriptor                                       ? "shape_descriptor"
                            : vector_fact->role == VectorOperandRole::Result ? "result"
                                                                             : "payload";
      record.effect = descriptor ? "metadata" : write ? "write" : "read";
      if (descriptor) {
        record.issue_pipe = "none";
        record.resource = "none";
        record.footprint = "none";
      } else {
        record.footprint = full_vector_role ? "exact" : bounded ? "upper_bound" : "unknown";
        if (full_vector_role || bounded) {
          record.byte_offset = 0;
          record.byte_size = allocation_bytes;
        }
      }
      record.first_write_coverage = write ? (full_vector_role ? "proved" : "unknown") : "not_applicable";
    }
    for (const auto& branch : endpoint.branch_path) {
      record.branches.emplace_back(branch.id, branch.alternative);
    }
    record.loops = endpoint.loop_stack;
    auto directional_fact = fact;
    // Pair explanations may use the compact-gather footprint in the existing
    // first/terminal query. Production recognition retains its frozen facts.
    if (recorder_->pair && write && record.physical_footprint &&
        record.physical_footprint->reason == "proved_alternating_gather_result") {
      directional_fact.whole_bytes = ByteSpan{0, allocation_bytes};
    }
    RecordDirectional(operand, endpoint, call, pipe, directional_fact, metadata || descriptor);
    recorder_->operations.push_back({call, result, std::move(endpoint), accumulator_mode,
                                     accumulator_mode.value_or(AccumulatorMode::Unknown), metadata,
                                     supported});
    recorder_->accesses.push_back(std::move(record));
    return record_index;
  }

  size_t RecordOperand(const Operand& operand, AccessEndpoint endpoint, const CallPtr& call,
                       const VarPtr& result, const Span& span, const char* op, const char* reason,
                       std::optional<AccessRoute> route, std::optional<PipeType> pipe,
                       ExplicitStoreAccess store = {}) {
    const auto fact = MakeOccurrence(operand, endpoint, call, result, reason, pipe, store);
    return RecordOperand(operand, std::move(endpoint), call, result, span, op, reason, route, pipe, fact);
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
    // An opaque launch may mutate an indirect local pointer that does not map
    // to an operand interval. Do not certify stability across the launch.
    if (track_issue_dependencies_ && diagnostic_writes_.size() <= kDiagnosticWriteLimit) {
      diagnostic_writes_.emplace_back(node_stack_.back(), kNoAccessRecord);
    }
    std::unordered_set<size_t> touched;
    const auto note = [&](const std::vector<ExprPtr>& operands, const char* position) {
      for (size_t index = 0; index < operands.size(); ++index) {
        const auto var = AsVarLike(operands[index]);
        const auto interval = FindInterval(var);
        if (!interval) continue;
        touched.insert(*interval);
        if (TracksDirection()) {
          RecordOperand({*interval, var, position, index}, MakeEndpoint(AccessKind::Read, std::nullopt),
                        nullptr, nullptr, submit->span_, submit->op_->name_.c_str(), "opaque_submit",
                        std::nullopt, std::nullopt);
        }
      }
    };
    note(submit->args_, "argument");
    note(submit->deps_, "dependency");
    for (size_t interval : touched) {
      if (track_issue_dependencies_ && diagnostic_writes_.size() <= kDiagnosticWriteLimit) {
        diagnostic_writes_.emplace_back(node_stack_.back(), interval);
      }
      ++summaries_[interval].unsupported_accesses;
    }
  }

  void RecordCall(const CallPtr& call, const VarPtr& result) {
    if (!call || !call->op_) return;
    if (TracksDirection() && !buffer_ir_selected_ && IsAllPipeBarrier(call)) {
      // Keep one overflow sentinel so diagnostics can distinguish too many fences.
      if (!exceeds_directional_control_depth_ && all_pipe_fences_.size() <= kDirectionalAccessLimit) {
        all_pipe_fences_.push_back(MakeEndpoint(AccessKind::Read, std::nullopt));
      }
    } else if (TracksDirection() && IsManualSync(call)) {
      unmodelled_sync_ = true;
    }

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
    // Resolve each tuple projection once. Repeated aliases retain the first
    // projection, matching the previous diagnostic lookup without a scan per result.
    std::unordered_map<const Var*, size_t> result_indices;
    if (result && As<TupleType>(result->GetType())) {
      const auto found = tuple_results_.find(result.get());
      if (found != tuple_results_.end()) {
        for (const auto& [index, value] : found->second) {
          result_indices.emplace(value.get(), static_cast<size_t>(index));
        }
      }
    }
    for (const VarPtr& output : results) {
      if (ResultWriteIsRepresentedByArgument(output, write_arguments)) continue;
      if (const auto interval = FindInterval(output)) {
        const size_t result_index = output == result ? 0 : result_indices.at(output.get());
        writes.push_back({*interval, output, "result", result_index});
      }
    }
    if (track_index_dependencies_ && IsOp(call, "tile.read") && result && call->args_.size() == 2 &&
        !reads.empty() && reads.front().index == 0 && index_read_sites_.size() <= kIndexReadSiteLimit) {
      auto endpoint = MakeEndpoint(AccessKind::Read, std::nullopt);
      endpoint.operand_position = OperandPosition::Argument;
      endpoint.operand_index = 0;
      index_read_sites_.push_back({reads.front().interval, call, result, std::move(endpoint)});
    }
    if (track_issue_dependencies_ &&
        std::any_of(call->args_.begin(), call->args_.end(),
                    [](const ExprPtr& argument) { return argument && As<PtrType>(argument->GetType()); }) &&
        diagnostic_writes_.size() <= kDiagnosticWriteLimit) {
      // Pointer-based effects cannot be matched to a root by operand identity.
      diagnostic_writes_.emplace_back(node_stack_.back(), kNoAccessRecord);
    }
    if (reads.empty() && writes.empty()) return;

    const ExecutionMemoryAccessEvidence evidence = ResolveAccessEvidence(call, results);
    if (track_issue_dependencies_ && evidence != ExecutionMemoryAccessEvidence::NoAccess) {
      // The pair-filtered recorder omits Left/Right operands. Keep a bounded
      // function-wide write index for the diagnostic issue-dependency query.
      // Unknown operations may write any allocation they touch.
      const auto note = [&](const std::vector<Operand>& operands) {
        for (const auto& operand : operands) {
          if (diagnostic_writes_.size() <= kDiagnosticWriteLimit) {
            diagnostic_writes_.emplace_back(node_stack_.back(), operand.interval);
          }
        }
      };
      note(writes);
      // TEXTRACT has a read-only source and a separately written result.
      // Count the result above even when a hand-written IR aliases it to the
      // source; if its storage is unresolved, keep the unknown-input fallback.
      const bool extract_with_known_result =
          IsOp(call, "tile.extract") && results.size() == 1 && FindInterval(results.front()) &&
          std::any_of(writes.begin(), writes.end(),
                      [&](const Operand& operand) { return operand.value == results.front(); });
      if (evidence == ExecutionMemoryAccessEvidence::Unknown && !extract_with_known_result) note(reads);
    }
    std::optional<Occurrence> store_fact;
    const auto record = [&](const char* reason, std::optional<AccessRoute> route = std::nullopt,
                            std::optional<PipeType> pipe = std::nullopt,
                            ExplicitStoreAccess store_access = {}) {
      if (!TracksDirection()) return;
      for (const auto* operands : {&reads, &writes}) {
        const auto kind = operands == &reads ? AccessKind::Read : AccessKind::Write;
        for (const auto& operand : *operands) {
          auto endpoint = MakeEndpoint(kind, route);
          if (store_fact && kind == AccessKind::Read && operand.index == 0) {
            RecordOperand(operand, std::move(endpoint), call, result, call->span_, call->op_->name_.c_str(),
                          reason, route, pipe, *store_fact);
          } else {
            RecordOperand(operand, std::move(endpoint), call, result, call->span_, call->op_->name_.c_str(),
                          reason, route, pipe, store_access);
          }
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
      if (explicit_store || TracksDirection() || vector_form) {
        const auto route = ClassifyOperationRoute(call, results);
        const auto pipe = backend_->TryInferPipe(call);
        ExplicitStoreAccess proof;
        if (explicit_store) {
          const auto& source = reads.front();
          proof = DescribeExplicitStore(call, source, pipe);
          const auto statement_kind = node_statement_[node_stack_.back()]->GetKind();
          const bool eligible =
              route && route->resource == AccessResource::OutboundDma &&
              (statement_kind == ObjectKind::AssignStmt || statement_kind == ObjectKind::EvalStmt);
          if (proof.proved() && !eligible) proof = {ExplicitStoreStatus::UnsupportedStoreRoute};
          AccessEndpoint endpoint = MakeEndpoint(AccessKind::Read, route);
          store_fact = MakeOccurrence(source, endpoint, call, result, "unclassified_access", pipe, proof);
          if (store_fact->store.proved()) {
            endpoint.SetSite(store_fact->site);
            endpoint.memory_space = MemorySpace::Vec;
            endpoint.byte_size = store_fact->store.byte_size;
            endpoint.range_known = endpoint.full_allocation = endpoint.proved_explicit_store = true;
            proved_store_nodes_.emplace(endpoint.node, route->resource);
            proved_stores_[store_fact->interval].push_back(std::move(endpoint));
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
      if (TracksDirection()) record("unknown_resource", route, backend_->TryInferPipe(call));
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
      const AccessEndpoint endpoint = MakeEndpoint(kind, route);
      for (const auto& operand : *operands) {
        auto access = endpoint;
        const auto fact = MakeOccurrence(operand, access, call, result, "classified", pipe);
        access.SetSite(fact.site);
        access.record = RecordOperand(operand, access, call, result, call->span_, call->op_->name_.c_str(),
                                      "classified", route, pipe, fact);
        RecordAccess(operand.interval, std::move(access), operand.value);
      }
    }
  }

  const AllocationPlan& plan_;
  std::unordered_map<const Var*, size_t> interval_by_base_;
  TupleResultElements tuple_results_;
  const backend::Backend* backend_;
  AccessRecorder* recorder_;
  bool track_issue_dependencies_ = false;
  bool track_index_dependencies_ = false;
  bool buffer_ir_selected_;
  bool use_directional_policy_;
  StmtPtr body_;
  mutable std::optional<TransferViewAnalysis> views_;
  std::unordered_map<const Var*, bool> dense_vec_provenance_;
  mutable std::unordered_map<const Var*, const Var*> gm_roots_;
  std::map<size_t, AccessResource> proved_store_nodes_;
  std::map<size_t, std::vector<AccessEndpoint>> proved_stores_;
  std::map<size_t, AccessResource> operand_role_nodes_;
  std::map<size_t, OperandRoleUpdate> operand_role_updates_;
  std::vector<AllocationAccessSummary> summaries_;
  std::map<size_t, std::vector<DirectionalAccess>> directional_accesses_;
  std::map<size_t, CountedLoop> loops_;
  std::map<size_t, ExprPtr> guards_;
  std::vector<AccessEndpoint> all_pipe_fences_;
  std::vector<const Var*> boolean_parameters_;
  std::unordered_set<const Var*> scalar_parameters_;
  std::unordered_set<const Var*> parameters_;
  std::unordered_map<const Var*, std::pair<std::vector<BranchChoice>, std::vector<size_t>>>
      definition_scopes_;
  static constexpr size_t kDiagnosticWriteLimit = 256;
  static constexpr size_t kIndexReadSiteLimit = 64;
  std::vector<IndexReadSite> index_read_sites_;
  std::unordered_map<const Var*, size_t> definition_orders_;
  std::vector<std::pair<size_t, size_t>> diagnostic_writes_;
  std::unordered_set<size_t> parameter_intervals_;
  std::unordered_map<const Var*, size_t> definition_nodes_;
  bool has_early_exit_ = false;
  bool exceeds_directional_control_depth_ = false;
  // Moving one root can alter reuse with other roots in the same function.
  // In a repeating loop that includes carried hazards beyond this pair.
  bool has_repeating_loop_ = false;
  bool unmodelled_sync_ = false;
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

// This bounded whole-root transfer walks guarded occurrences in statement
// order in the frozen explicit-store projection. A site keeps its branch tags:
// an access in an optional arm cannot retire an earlier site on the bypass,
// and an initial access can be suppressed only by a predecessor covering its
// path. Opposite arms therefore remain separate at the implicit join. The
// resource index supplies the historical completion relation; this is not a
// general region summary or a new completion proof. Loop joins are deferred.
constexpr size_t kProjectedSummaryAccessLimit = 32;
constexpr size_t kProjectedSummaryDepthLimit = 16;

auto ProjectedEndpointKey(const AccessEndpoint& access) {
  return std::tie(access.route.resource, access.memory_space, access.branch_path, access.loop_stack,
                  access.range_known, access.byte_offset, access.byte_size);
}

const char* ProjectedSummaryFallback(const AllocationAccessSummary& summary) {
  if (summary.unsupported_accesses || summary.accesses.empty()) return "incomplete";
  if (summary.accesses.size() > kProjectedSummaryAccessLimit) return "access_limit";
  for (const auto& access : summary.accesses) {
    if (!access.loop_stack.empty()) return "loop";
    if (access.branch_path.size() > kProjectedSummaryDepthLimit) return "control_depth";
  }
  return nullptr;
}

AllocationFrontier BuildBoundedGuardedTransfer(const AllocationAccessSummary& summary,
                                               const OrderIndex& order) {
  AllocationFrontier frontier;
  if (summary.unsupported_accesses || summary.accesses.empty()) return frontier;
  frontier.complete = true;
  std::vector<size_t> sequence;
  sequence.reserve(summary.accesses.size());
  for (size_t i = 0; i < summary.accesses.size(); ++i) sequence.push_back(i);
  std::stable_sort(sequence.begin(), sequence.end(), [&](size_t lhs, size_t rhs) {
    return summary.accesses[lhs].node < summary.accesses[rhs].node;
  });
  const auto compose = [&](const auto& self, size_t begin, size_t end) -> reuse_access::GuardedTransferState {
    if (end - begin == 1) return {{sequence[begin]}, {sequence[begin]}};
    const size_t middle = begin + (end - begin) / 2;
    auto left = self(self, begin, middle);
    auto right = self(self, middle, end);
    return reuse_access::ComposeGuarded(std::move(left), right, summary.accesses, order, ProjectedEndpointKey,
                                        CompletionOrdered, CoversControlPath);
  };
  auto state = compose(compose, 0, sequence.size());
  std::sort(state.first.begin(), state.first.end());
  std::sort(state.terminal.begin(), state.terminal.end(), [&](size_t lhs, size_t rhs) {
    return ProjectedEndpointKey(summary.accesses[lhs]) < ProjectedEndpointKey(summary.accesses[rhs]);
  });
  for (size_t index : state.first) {
    frontier.initial_write.push_back(summary.accesses[index]);
    frontier.conservative_initial_anchor |= summary.accesses[index].access_kind != AccessKind::Write;
  }
  for (size_t index : state.terminal) frontier.terminal.push_back(summary.accesses[index]);
  frontier.terminal_resources = DistinctResources(frontier.terminal);
  frontier.initial_resources = DistinctResources(frontier.initial_write);
  return frontier;
}

// Both projections resolve an existing unsupported-statement count with
// independently proved occurrences. Never allow either projection to repair
// evidence from the other interpretation.
class ProjectedInput {
 public:
  ProjectedInput(const AllocationAccessSummary& original, size_t resolved,
                 const std::vector<AccessEndpoint>* additions)
      : original_(original), valid_(original.unsupported_accesses == resolved) {
    INTERNAL_CHECK(original.unsupported_accesses >= resolved);
    if (valid_ && (resolved != 0 || (additions && !additions->empty()))) {
      merged_ = original;
      merged_->unsupported_accesses = 0;
      if (additions) merged_->accesses.insert(merged_->accesses.end(), additions->begin(), additions->end());
    }
  }
  [[nodiscard]] bool valid() const { return valid_; }
  [[nodiscard]] const AllocationAccessSummary& summary() const { return merged_ ? *merged_ : original_; }

 private:
  const AllocationAccessSummary& original_;
  bool valid_;
  std::optional<AllocationAccessSummary> merged_;
};

AllocationFrontier BuildExtendedFrontier(const AccessCollector& collector, const OrderIndex& order,
                                         const AllocationPlan& plan, size_t interval, bool reference = false,
                                         std::string* implementation = nullptr) {
  if (implementation) *implementation = "ineligible_pool";
  if (plan.intervals[interval].memory_space != MemorySpace::Vec) return {};
  const auto& original = collector.Summaries()[interval];
  const auto stores = collector.ProvedStores().find(interval);
  const size_t additions = stores == collector.ProvedStores().end() ? 0 : stores->second.size();
  const ProjectedInput input(original, additions, additions ? &stores->second : nullptr);
  if (!input.valid()) {
    if (implementation) *implementation = "incomplete";
    return {};
  }
  const auto& summary = input.summary();
  const char* fallback = ProjectedSummaryFallback(summary);
  if (implementation) *implementation = fallback ? fallback : "composed";
  AllocationFrontier frontier = reference || fallback
                                    ? BuildFrontier(summary, order, /*require_path_coverage=*/true)
                                    : BuildBoundedGuardedTransfer(summary, order);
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
  const ProjectedInput input(original, resolved, updated ? &found->second.accesses : nullptr);
  if (!input.valid()) return {};
  AllocationFrontier frontier = BuildFrontier(input.summary(), order, /*require_path_coverage=*/true);
  frontier.used_operand_role_proof = updated;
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

// Testing-only differential includes the selected representative, not just
// the eventual pair edges. These fields are consumed by promotion and by the
// explanation interface; equal resources alone are insufficient.
bool SameProjectedEndpoint(const AccessEndpoint& lhs, const AccessEndpoint& rhs) {
  return std::tie(lhs.node, lhs.statement, lhs.global_order, lhs.operand_position, lhs.operand_index,
                  lhs.access_kind, lhs.route.source, lhs.route.destination, lhs.route.resource,
                  lhs.memory_space, lhs.branch_path, lhs.loop_stack, lhs.byte_offset, lhs.byte_size,
                  lhs.range_known, lhs.full_allocation, lhs.record, lhs.proved_explicit_store,
                  lhs.proved_whole_load, lhs.exact_operand_role_access) ==
         std::tie(rhs.node, rhs.statement, rhs.global_order, rhs.operand_position, rhs.operand_index,
                  rhs.access_kind, rhs.route.source, rhs.route.destination, rhs.route.resource,
                  rhs.memory_space, rhs.branch_path, rhs.loop_stack, rhs.byte_offset, rhs.byte_size,
                  rhs.range_known, rhs.full_allocation, rhs.record, rhs.proved_explicit_store,
                  rhs.proved_whole_load, rhs.exact_operand_role_access);
}

bool SameProjectedFrontier(const AllocationFrontier& lhs, const AllocationFrontier& rhs) {
  const auto same = [](const std::vector<AccessEndpoint>& a, const std::vector<AccessEndpoint>& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), SameProjectedEndpoint);
  };
  return lhs.complete == rhs.complete && lhs.conservative_initial_anchor == rhs.conservative_initial_anchor &&
         lhs.used_operand_role_proof == rhs.used_operand_role_proof &&
         lhs.terminal_resources == rhs.terminal_resources && lhs.initial_resources == rhs.initial_resources &&
         same(lhs.terminal, rhs.terminal) && same(lhs.initial_write, rhs.initial_write);
}

struct FrontierModels {
  struct DirectionalRoles {
    std::vector<const DirectionalAccess*> stores;
    std::vector<const DirectionalAccess*> initial_writes;
  };

  std::vector<AllocationFrontier> legacy;
  std::vector<AllocationFrontier> explicit_store;
  std::vector<AllocationFrontier> operand_roles;
  std::vector<DirectionalRoles> directional;
};

std::optional<std::vector<dsa::PairedReuseWindow>> DirectionalPenalty(
    const AccessCollector& collector, const FrontierModels::DirectionalRoles& old,
    const FrontierModels::DirectionalRoles& next, size_t old_interval, uint64_t old_bytes, bool swap_windows);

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
    const auto& [legacy, explicit_store, operand_roles, directional] = models_;
    const char* origin = nullptr;
    std::vector<dsa::PairedReuseWindow> windows;
    if (RequiresHandoff(legacy[earlier], legacy[later], false) ||
        RequiresHandoff(legacy[later], legacy[earlier], true)) {
      origin = "legacy";
    } else if (!explicit_store.empty() &&
               RequiresExplicitStoreHandoff(collector_, explicit_store[earlier], explicit_store[later])) {
      origin = "explicit_nd_store";
    } else if (!operand_roles.empty() && OperandRoleLifetimesPermitReuse(plan_, earlier, later) &&
               RequiresOperandRoleHandoff(operand_roles[earlier], operand_roles[later])) {
      origin = "operand_roles";
    } else if (!directional.empty() && OperandRoleLifetimesPermitReuse(plan_, earlier, later)) {
      auto bounds = DirectionalPenalty(collector_, directional[earlier], directional[later], earlier,
                                       plan_.intervals[earlier].size, earlier != pair.first);
      if (!bounds) return;
      windows = std::move(*bounds);
      origin = windows.empty() ? "directional_whole" : "directional_windows";
    } else {
      return;
    }
    if (recording) recorder_->explanation.edge_origin = origin;
    penalties->push_back({pair.first, pair.second, 1, std::move(windows)});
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
  if (!models.directional.empty()) {
    const auto& role = models.directional[interval];
    const size_t resource =
        ResourceIndex(terminal ? AccessResource::OutboundDma : AccessResource::VectorCompute);
    if (!(terminal ? role.stores : role.initial_writes).empty() && !std::exchange(visited[resource], true)) {
      visit(resource);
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
        (models.operand_roles.empty() || !models.operand_roles[index].complete) &&
        (models.directional.empty() ||
         (models.directional[index].stores.empty() && models.directional[index].initial_writes.empty()))) {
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
         std::includes(guarded.branch_path.begin(), guarded.branch_path.end(), dominating.branch_path.begin(),
                       dominating.branch_path.end());
}

// Qualify a handoff using concrete choices for a bounded set of Boolean
// parameters and constant induction values. A forward witness in one
// unguarded counted-loop body is conditional on entering that body. A reverse
// witness needs an actual next iteration.
struct ExecutionChoice {
  std::vector<std::pair<const Var*, bool>> booleans;
  const Var* induction = nullptr;
  std::optional<int64_t> index;
  // Only the diagnostic MAD analysis supplies a second induction variable
  // and enables arithmetic; production handoff evaluation stays unchanged.
  const Var* second_induction = nullptr;
  std::optional<int64_t> second_index;
  bool diagnostic_arithmetic = false;
};

constexpr size_t kGuardExpressionLimit = 24;
constexpr size_t kBooleanParameterLimit = 4;
constexpr uint64_t kLoopIterationLimit = 8;

std::optional<int64_t> EvaluateGuard(const ExprPtr& expression, const ExecutionChoice& choice,
                                     const AccessCollector& collector, size_t& budget) {
  if (!expression || budget == 0) return std::nullopt;
  --budget;
  if (const auto constant = As<ConstInt>(expression)) return constant->value_;
  if (const auto constant = As<ConstBool>(expression)) return constant->value_;
  if (const auto var = AsVarLike(expression)) {
    if (var.get() == choice.induction) return choice.index;
    if (var.get() == choice.second_induction) return choice.second_index;
    for (const auto& [parameter, value] : choice.booleans) {
      if (var.get() == parameter) return value;
    }
    return EvaluateGuard(collector.Definitions().DefinitionOf(var), choice, collector, budget);
  }
  if (const auto logical_not = As<Not>(expression)) {
    const auto value = EvaluateGuard(logical_not->operand_, choice, collector, budget);
    if (value) return !*value;
    return std::nullopt;
  }
  const auto binary = std::dynamic_pointer_cast<const BinaryExpr>(expression);
  if (!binary) return std::nullopt;
  const auto lhs = EvaluateGuard(binary->left_, choice, collector, budget);
  const auto rhs = EvaluateGuard(binary->right_, choice, collector, budget);
  if (!lhs || !rhs) return std::nullopt;
  switch (expression->GetKind()) {
    case ObjectKind::Add: {
      if (!choice.diagnostic_arithmetic) return std::nullopt;
      const auto type = As<ScalarType>(expression->GetType());
      const auto left_type = As<ScalarType>(binary->left_->GetType());
      const auto right_type = As<ScalarType>(binary->right_->GetType());
      if (!type || !left_type || !right_type ||
          (type->dtype_ != DataType::INDEX && type->dtype_ != DataType::INT64) ||
          left_type->dtype_ != type->dtype_ || right_type->dtype_ != type->dtype_) {
        return std::nullopt;
      }
      int64_t result;
      if (__builtin_add_overflow(*lhs, *rhs, &result)) {
        return std::nullopt;
      }
      return result;
    }
    case ObjectKind::Eq:
      return *lhs == *rhs;
    case ObjectKind::Ne:
      return *lhs != *rhs;
    case ObjectKind::Lt:
      return *lhs < *rhs;
    case ObjectKind::Le:
      return *lhs <= *rhs;
    case ObjectKind::Gt:
      return *lhs > *rhs;
    case ObjectKind::Ge:
      return *lhs >= *rhs;
    case ObjectKind::And:
      return *lhs && *rhs;
    case ObjectKind::Or:
      return *lhs || *rhs;
    default:
      return std::nullopt;
  }
}

std::optional<bool> Executes(const AccessEndpoint& access, const ExecutionChoice& choice,
                             const AccessCollector& collector) {
  bool unknown = false;
  for (const auto& branch : access.branch_path) {
    size_t budget = kGuardExpressionLimit;
    const auto value = EvaluateGuard(collector.Guards().at(branch.id), choice, collector, budget);
    if (!value) {
      unknown = true;
    } else if (static_cast<bool>(*value) == branch.alternative) {
      return false;
    }
  }
  if (unknown) return std::nullopt;
  return true;
}

/// Follow expressions for index, scalar and predicate dependencies. Treat
/// call results as versioned values, including the initial and yielded
/// versions of IterArgs. Reaching a definition does not prove pipe completion.
bool UsesValue(const ExprPtr& expression, const Var* source, const AccessCollector& collector,
               const CountedLoop* carried, size_t& budget) {
  if (!expression || budget == 0) return false;
  --budget;
  if (const auto ref = AsVarLike(expression); ref && ref.get() == source) return true;
  if (const auto arg = As<IterArg>(expression)) {
    // Same-iteration SSA flow through the incoming carry depends on the
    // iteration number. Its initializer can only identify the first iteration.
    if (!carried) return false;
    if (!carried->statement) return false;
    const auto& args = carried->statement->iter_args_;
    const auto it = std::find(args.begin(), args.end(), arg);
    if (it == args.end()) return false;
    const size_t index = static_cast<size_t>(it - args.begin());
    const auto& yielded = carried->statement->body_->yield_values_;
    return index < yielded.size() && UsesValue(yielded[index], source, collector, nullptr, budget);
  }
  if (const auto ref = AsVarLike(expression)) {
    return UsesValue(collector.Definitions().DefinitionOf(ref), source, collector, carried, budget);
  }
  if (const auto call = As<Call>(expression)) {
    // Only byte-order-preserving identity views can preserve the direct
    // provenance of a local payload. An arbitrary call is a different result.
    if (!call->args_.empty() &&
        (IsOp(call, "tile.reshape") || IsOp(call, "tile.slice") || IsOp(call, "tile.reinterpret_view") ||
         IsOp(call, "tile.set_validshape") || IsOp(call, "tensor.view") || IsOp(call, "tensor.reshape"))) {
      return UsesValue(call->args_[0], source, collector, carried, budget);
    }
    return false;
  }
  // Scalar expressions and index tuples can contain nontrivial chains of
  // arithmetic definitions. Walk their immediate operands, preserving the
  // same work budget across fan-out.
  if (const auto binary = std::dynamic_pointer_cast<const BinaryExpr>(expression)) {
    return UsesValue(binary->left_, source, collector, carried, budget) ||
           UsesValue(binary->right_, source, collector, carried, budget);
  }
  if (const auto unary = std::dynamic_pointer_cast<const UnaryExpr>(expression)) {
    return UsesValue(unary->operand_, source, collector, carried, budget);
  }
  if (const auto tuple = As<MakeTuple>(expression)) {
    for (const auto& item : tuple->elements_) {
      if (budget == 0) break;
      if (UsesValue(item, source, collector, carried, budget)) return true;
    }
  }
  return false;
}

const char* DirectionalValueDependency(const AccessEndpoint& old, const AccessEndpoint& next,
                                       const AccessCollector& collector, const CountedLoop* carried) {
  const auto [old_call, result] = GetStatementCall(old.statement);
  const auto [next_call, next_result] = GetStatementCall(next.statement);
  if (!old_call || !result || !next_call) return "unknown_value_dependency";
  if (!carried) {
    const auto* raw = DescribeStoreReload({old_call, result, old}, {next_call, next_result, next});
    if (std::string_view(raw) == "proved_same_gm_raw" ||
        std::string_view(raw) == "proved_ssa_unknown_gm_window") {
      return raw;
    }
  }
  if (IsOp(next_call, "tile.load") && next_call->args_.size() >= 2) {
    size_t budget = kGuardExpressionLimit;
    if (UsesValue(next_call->args_[1], result.get(), collector, carried, budget)) return "proved_index_ssa";
    budget = kGuardExpressionLimit;
    if (UsesValue(next_call->args_[0], result.get(), collector, carried, budget)) {
      return carried ? "proved_yielded_ssa_unknown_gm_window" : "proved_view_ssa_unknown_gm_window";
    }
  }
  for (const auto& branch : next.branch_path) {
    size_t budget = kGuardExpressionLimit;
    if (UsesValue(collector.Guards().at(branch.id), result.get(), collector, carried, budget)) {
      return "proved_predicate_ssa";
    }
  }
  return "unknown_value_dependency";
}

const char* CoversCompletion(const DirectionalAccess& old, const DirectionalAccess& next,
                             const AccessCollector& collector, const ExecutionChoice& before,
                             const ExecutionChoice& after, bool carried) {
  if (old.pipe && old.pipe == next.pipe) return "proved_same_pipe";
  const auto& fences = collector.AllPipeFences();
  if (fences.size() > kDirectionalAccessLimit) return nullptr;
  for (const auto& fence : fences) {
    if (fence.loop_stack != old.endpoint.loop_stack) continue;
    const bool follows_old = old.endpoint.node < fence.node;
    const bool precedes_next = fence.node < next.endpoint.node;
    if ((!carried && follows_old && precedes_next && Executes(fence, before, collector) == true) ||
        (carried && ((follows_old && Executes(fence, before, collector) == true) ||
                     (precedes_next && Executes(fence, after, collector) == true)))) {
      return "proved_all_pipe_fence";
    }
  }
  return nullptr;
}

bool ConsumesLocalWrite(const DirectionalAccess& old, const DirectionalAccess& next,
                        const AccessCollector& collector) {
  if (old.endpoint.access_kind != AccessKind::Write || next.endpoint.access_kind != AccessKind::Read) {
    return false;
  }
  const auto [old_call, result] = GetStatementCall(old.endpoint.statement);
  const auto next_call = GetStatementCall(next.endpoint.statement).first;
  if (!old_call || !result || !next_call || next_call->args_.empty()) return false;
  // The current exact read contracts use the first operand, or the second
  // operand for col_expand. That SSA payload establishes a read-after-write.
  const size_t payload = IsOp(next_call, "tile.col_expand") ? 1 : 0;
  if (payload >= next_call->args_.size()) return false;
  size_t budget = kGuardExpressionLimit;
  return UsesValue(next_call->args_[payload], result.get(), collector, nullptr, budget);
}

std::vector<ByteSpan> SubtractBytes(const std::vector<ByteSpan>& ranges, ByteSpan covered) {
  std::vector<ByteSpan> uncovered;
  for (const auto& span : ranges) {
    if (!span.Overlaps(covered)) {
      uncovered.push_back(span);
    } else {
      if (span.begin < covered.begin) uncovered.push_back({span.begin, covered.begin});
      if (covered.end < span.end) uncovered.push_back({covered.end, span.end});
    }
  }
  return uncovered;
}

std::vector<ByteSpan> QualifiedBytes(const DirectionalAccess& anchor,
                                     const std::vector<DirectionalAccess>& accesses,
                                     const ExecutionChoice& choice, const AccessCollector& collector,
                                     bool initial, const char** reason) {
  if (!anchor.bytes || (initial && !anchor.pure_write)) {
    *reason = initial ? "unknown_first_write_coverage" : "unknown_last_access_coverage";
    return {};
  }
  std::vector<ByteSpan> remaining{*anchor.bytes};
  bool concurrent_later_access = false;
  for (const auto& other : accesses) {
    if (&other == &anchor || (!initial && other.initial_only) ||
        (other.bytes && !anchor.bytes->Overlaps(*other.bytes))) {
      continue;
    }
    if (initial ? other.endpoint.node > anchor.endpoint.node : other.endpoint.node <= anchor.endpoint.node) {
      continue;
    }
    if (!ControlPathsCompatible(anchor.endpoint, other.endpoint, std::nullopt)) continue;
    if (other.endpoint.loop_stack != anchor.endpoint.loop_stack) {
      *reason = "unknown_other_iteration_access";
      return {};
    }
    const auto active = Executes(other.endpoint, choice, collector);
    if (active == false) continue;
    if (!other.bytes || !active) {
      *reason = initial ? "unknown_prior_access" : "unknown_later_access";
      return {};
    }
    if (!initial && !CoversCompletion(anchor, other, collector, choice, choice, false) &&
        !ConsumesLocalWrite(anchor, other, collector)) {
      concurrent_later_access = true;
      continue;
    }
    // Subtract only bytes covered by the other access on this execution.
    // Endpoints come from at most 32 accesses, with no per-byte work.
    remaining = SubtractBytes(remaining, *other.bytes);
    if (remaining.empty()) {
      *reason = initial ? "prior_access_touches_bytes" : "later_completion_covers_bytes";
      return {};
    }
  }
  *reason = initial                   ? "proved_first_definition"
            : concurrent_later_access ? "possibly_outstanding_terminal"
                                      : "proved_last_access";
  return remaining;
}

struct HandoffScenario {
  ExecutionChoice before;
  ExecutionChoice after;
};

using IterationPair = std::pair<std::optional<int64_t>, std::optional<int64_t>>;

// Enumerate only bounded, constant loop values. The null pair preserves the
// handoff analysis fallback for an unenumerated loop or no enclosing loop.
std::vector<IterationPair> EnumerateIterations(const CountedLoop* loop, bool carried) {
  std::vector<IterationPair> iterations;
  if (loop && loop->trip_count && *loop->trip_count <= kLoopIterationLimit) {
    const auto step = ConstantValue(loop->statement->step_);
    const auto start = ConstantValue(loop->statement->start_);
    if (!step || !start) return {};
    int64_t current = *start;
    for (uint64_t iteration = 0; iteration < *loop->trip_count; ++iteration) {
      if (!carried) iterations.emplace_back(current, current);
      if (iteration + 1 == *loop->trip_count) break;
      // A successor still below the signed loop stop is representable.
      const int64_t following = current + *step;
      if (carried) iterations.emplace_back(current, following);
      current = following;
    }
  } else {
    // Without enumerated IV values, an independent or unconditional guard
    // can still witness a handoff if the loop executes. An IV-dependent guard
    // remains unknown. The reverse case above requires two actual trips.
    iterations.emplace_back(std::nullopt, std::nullopt);
  }
  return iterations;
}

std::vector<HandoffScenario> HandoffScenarios(const DirectionalAccess& old, const DirectionalAccess& next,
                                              bool carried, const AccessCollector& collector,
                                              const CountedLoop** crossed, const char** reason,
                                              bool include_bypass = false) {
  *reason = "unknown_loop_scope";
  const auto& loops = old.endpoint.loop_stack;
  if (loops != next.endpoint.loop_stack || (carried && loops.size() != 1)) return {};
  if (collector.HasEarlyExit()) {
    *reason = "unknown_early_exit";
    return {};
  }
  if (!carried && !ControlPathsCompatible(old.endpoint, next.endpoint, std::nullopt)) {
    *reason = "mutually_exclusive";
    return {};
  }
  for (const auto id : loops) {
    const auto& loop = collector.Loops().at(id);
    if (!loop.statement || loop.statement->kind_ != ForKind::Sequential) return {};
    if (loop.trip_count == 0) {
      *reason = "zero_trip";
      return {};
    }
  }
  const CountedLoop* loop = loops.size() == 1 ? &collector.Loops().at(loops.front()) : nullptr;
  const auto count = loop ? loop->trip_count : std::nullopt;
  if (carried) {
    *crossed = loop;
    if (!count) {
      *reason = "unknown_trip_count";
      return {};
    }
    if (*count < 2) {
      *reason = "single_trip";
      return {};
    }
  }
  const auto iterations = EnumerateIterations(loop, carried);

  const auto& parameters = collector.BooleanParameters();
  if (parameters.size() > kBooleanParameterLimit) {
    *reason = "guard_analysis_limit";
    return {};
  }
  std::vector<HandoffScenario> scenarios;
  bool unknown_guard = false;
  const auto* induction = loop ? loop->statement->loop_var_.get() : nullptr;
  for (const auto& [before, after] : iterations) {
    for (size_t assignment = 0; assignment < (size_t{1} << parameters.size()); ++assignment) {
      HandoffScenario scenario{{{}, induction, before}, {{}, induction, after}};
      for (size_t i = 0; i < parameters.size(); ++i) {
        scenario.before.booleans.emplace_back(parameters[i], (assignment & (size_t{1} << i)) != 0);
      }
      scenario.after.booleans = scenario.before.booleans;
      if (include_bypass) {
        scenarios.push_back(std::move(scenario));
        continue;
      }
      const auto old_executes = Executes(old.endpoint, scenario.before, collector);
      const auto new_executes = Executes(next.endpoint, scenario.after, collector);
      if (old_executes == false || new_executes == false) continue;
      if (!old_executes || !new_executes) {
        unknown_guard = true;
      } else {
        scenarios.push_back(std::move(scenario));
      }
    }
  }
  if (scenarios.empty()) {
    *reason = unknown_guard ? "unknown_predicate" : "incompatible_predicates";
  } else {
    *reason = carried                    ? "proved_next_iteration"
              : !loops.empty() && !count ? "same_iteration_if_entered"
                                         : "proved_same_iteration";
  }
  return scenarios;
}

using AccumulatorGenerations = std::pair<AccumulatorMode, AccumulatorMode>;

// A skipped or unresolved operation cannot prove its generation's mode.
// Both joins use bounded choices; disagreement across Boolean assignments is
// unknown, while different concrete iterations may prove mixed later modes.
AccumulatorGenerations ClassifyAccumulatorGenerations(const RecordedOperation& operation,
                                                      AccumulatorMode mode,
                                                      const AccessCollector& collector) {
  constexpr AccumulatorGenerations unknown{AccumulatorMode::Unknown, AccumulatorMode::Unknown};
  const auto& loop_stack = operation.endpoint.loop_stack;
  if (loop_stack.empty() || loop_stack.size() > 2 || collector.HasEarlyExit()) {
    return unknown;
  }
  std::vector<const CountedLoop*> loops;
  uint64_t total = 1;
  for (const auto id : loop_stack) {
    const auto& loop = collector.Loops().at(id);
    if (!loop.statement || loop.statement->kind_ != ForKind::Sequential || !loop.trip_count) {
      return unknown;
    }
    if (*loop.trip_count == 0) {
      return {AccumulatorMode::None, AccumulatorMode::None};
    }
    if (*loop.trip_count > kLoopIterationLimit / total) {
      return unknown;
    }
    total *= *loop.trip_count;
    loops.push_back(&loop);
  }
  const auto& parameters = collector.BooleanParameters();
  if (parameters.size() > kBooleanParameterLimit) {
    return unknown;
  }
  const auto outer = EnumerateIterations(loops[0], false);
  const auto inner = loops.size() == 2 ? EnumerateIterations(loops[1], false)
                                       : std::vector<IterationPair>{{std::nullopt, std::nullopt}};
  if (loops[0]->trip_count != outer.size() || (loops.size() == 2 && loops[1]->trip_count != inner.size())) {
    return unknown;
  }
  std::vector<ExecutionChoice> choices;
  for (const auto& outer_iteration : outer) {
    if (!outer_iteration.second) {
      return unknown;
    }
    for (const auto& inner_iteration : inner) {
      if (loops.size() == 2 && !inner_iteration.second) {
        return unknown;
      }
      ExecutionChoice choice{{}, loops[0]->statement->loop_var_.get(), outer_iteration.second};
      if (loops.size() == 2) {
        choice.second_induction = loops[1]->statement->loop_var_.get();
        choice.second_index = inner_iteration.second;
      }
      choice.diagnostic_arithmetic = true;
      choices.push_back(std::move(choice));
    }
  }
  std::optional<AccumulatorMode> first;
  std::optional<AccumulatorMode> later;
  for (size_t tuple_index = 0; tuple_index < choices.size(); ++tuple_index) {
    std::optional<AccumulatorMode> iteration_mode;
    for (size_t assignment = 0; assignment < (size_t{1} << parameters.size()); ++assignment) {
      auto choice = choices[tuple_index];
      for (size_t j = 0; j < parameters.size(); ++j) {
        choice.booleans.emplace_back(parameters[j], (assignment & (size_t{1} << j)) != 0);
      }
      auto observed = AccumulatorMode::Unknown;
      if (Executes(operation.endpoint, choice, collector) == true) {
        observed = mode;
        if (observed == AccumulatorMode::Conditional) {
          size_t budget = kGuardExpressionLimit;
          const auto init = EvaluateGuard(operation.call->args_[3], choice, collector, budget);
          observed = !init   ? AccumulatorMode::Unknown
                     : *init ? AccumulatorMode::Initialize
                             : AccumulatorMode::Accumulate;
        }
      }
      if (!iteration_mode) {
        iteration_mode = observed;
      } else if (*iteration_mode != observed) {
        iteration_mode = AccumulatorMode::Unknown;
      }
    }
    auto& generation = tuple_index == 0 ? first : later;
    const auto observed = iteration_mode.value_or(AccumulatorMode::Unknown);
    if (!generation) {
      generation = observed;
    } else if (*generation == AccumulatorMode::Unknown || observed == AccumulatorMode::Unknown) {
      generation = AccumulatorMode::Unknown;
    } else if (*generation != observed) {
      generation = AccumulatorMode::Mixed;
    }
  }
  return {first.value_or(AccumulatorMode::Unknown),
          later.value_or(total == 1 ? AccumulatorMode::None : AccumulatorMode::Unknown)};
}

void RecordAccumulatorGenerations(AccessRecorder& recorder, const AccessCollector& collector) {
  // Pair filtering can omit intervening operands. Key by static call and
  // expression site rather than relying on diagnostic-record adjacency.
  using Key = std::tuple<const Call*, size_t, size_t>;
  std::map<Key, AccumulatorGenerations> cache;
  for (size_t i = 0; i < recorder.operations.size(); ++i) {
    auto& access = recorder.accesses[i];
    auto& operation = recorder.operations[i];
    if (!operation.accumulator_mode || operation.endpoint.loop_stack.empty()) continue;
    const Key key{operation.call.get(), operation.endpoint.node, operation.endpoint.global_order};
    auto found = cache.find(key);
    if (found == cache.end()) {
      found =
          cache
              .emplace(key, ClassifyAccumulatorGenerations(operation, *operation.accumulator_mode, collector))
              .first;
    }
    operation.first_generation = found->second.first;
    access.accumulator_first_generation = AccumulatorModeName(operation.first_generation);
    access.accumulator_later_generations = AccumulatorModeName(found->second.second);
  }
}

const char* CheckFirstDefinitions(std::vector<ByteSpan> undefined,
                                  const std::vector<DirectionalAccess>& accesses,
                                  const AccessEndpoint& context, const ExecutionChoice& choice,
                                  const AccessCollector& collector) {
  for (const auto& access : accesses) {
    if (undefined.empty()) return nullptr;
    if (access.bytes && std::none_of(undefined.begin(), undefined.end(),
                                     [&](ByteSpan span) { return span.Overlaps(*access.bytes); })) {
      continue;
    }
    if (access.endpoint.loop_stack != context.loop_stack) return "unknown_other_iteration_access";
    const auto active = Executes(access.endpoint, choice, collector);
    if (active == false) continue;
    if (!active || !access.bytes) return "unknown_first_use_on_incoming_path";
    if (!access.pure_write) return "read_before_first_write";
    undefined = SubtractBytes(undefined, *access.bytes);
  }
  // An execution that never touches these bytes need not initialize them.
  return nullptr;
}

std::vector<ByteSpan> UniversallyFirstBytes(const DirectionalAccess& next,
                                            const std::vector<DirectionalAccess>& accesses,
                                            const AccessCollector& collector, const char** reason) {
  const CountedLoop* unused = nullptr;
  // Use only the writer's guard. An old access's guard must not hide an
  // incoming path on which the write is preceded by a read or another write.
  const auto scenarios = HandoffScenarios(next, next, false, collector, &unused, reason, true);
  if (scenarios.empty() || !next.bytes) return {};
  std::vector<ByteSpan> common{*next.bytes};
  for (const auto& scenario : scenarios) {
    const auto active = Executes(next.endpoint, scenario.after, collector);
    if (active == false) continue;
    if (!active) {
      *reason = "unknown_initial_predicate";
      return {};
    }
    const auto first = QualifiedBytes(next, accesses, scenario.after, collector, true, reason);
    std::vector<ByteSpan> intersection;
    for (const auto& a : common) {
      for (const auto& b : first) {
        if (a.Overlaps(b)) intersection.push_back({std::max(a.begin, b.begin), std::min(a.end, b.end)});
      }
    }
    if (intersection.empty()) return {};
    common = std::move(intersection);
  }
  for (const auto& scenario : scenarios) {
    if (const char* blocker =
            CheckFirstDefinitions(common, accesses, next.endpoint, scenario.after, collector)) {
      *reason = blocker;
      return {};
    }
  }
  *reason = "proved_first_definition";
  return common;
}

bool IsExternalRoot(const AllocationPlan& plan, size_t interval, const AccessCollector& collector) {
  if (collector.IsParameterInterval(interval)) return true;
  const auto value = plan.intervals[interval].variable;
  if (!collector.Definitions().DefinitionOf(value)) return true;
  const auto base = GetDefinedMemRef(As<TileType>(value->GetType()))->base_.get();
  return plan.declared_allocation_sizes.count(base) != 0;
}

FrontierModels::DirectionalRoles BuildDirectionalRoles(const AllocationPlan& plan, size_t interval,
                                                       const AccessCollector& collector) {
  FrontierModels::DirectionalRoles roles;
  const auto& accesses = collector.DirectionalAccesses(interval);
  if (accesses.empty() || accesses.size() > kDirectionalAccessLimit ||
      IsExternalRoot(plan, interval, collector)) {
    return roles;
  }
  const ByteSpan whole{0, plan.intervals[interval].size};
  const bool old_is_complete = std::all_of(accesses.begin(), accesses.end(), [](const auto& access) {
    return access.bytes.has_value() && access.pipe.has_value();
  });
  for (const auto& access : accesses) {
    if (!access.bytes || !whole.Contains(*access.bytes)) continue;
    const auto call = GetStatementCall(access.endpoint.statement).first;
    if (old_is_complete && access.pipe == PipeType::MTE3 && access.endpoint.access_kind == AccessKind::Read &&
        IsOp(call, "tile.store")) {
      roles.stores.push_back(&access);
    }
    if (access.pure_write && access.pipe == PipeType::V &&
        (IsOp(call, "tile.full") || IsOp(call, "tile.muls"))) {
      const char* reason = nullptr;
      const auto initial = UniversallyFirstBytes(access, accesses, collector, &reason);
      if (initial.size() == 1 && initial.front().Contains(whole)) roles.initial_writes.push_back(&access);
    }
  }
  return roles;
}

bool HasUnresolvedFence(const DirectionalAccess& old, const DirectionalAccess& next,
                        const HandoffScenario& scenario, bool carried, const AccessCollector& collector) {
  for (const auto& fence : collector.AllPipeFences()) {
    const bool follows_old = old.endpoint.node < fence.node;
    const bool precedes_next = fence.node < next.endpoint.node;
    if (carried ? !follows_old && !precedes_next : !follows_old || !precedes_next) continue;
    // An intervening barrier in a different loop may also complete the old
    // local access. Nested-loop fencing needs a separate execution model.
    if (fence.loop_stack != old.endpoint.loop_stack) return true;
    if ((follows_old && !Executes(fence, scenario.before, collector)) ||
        (precedes_next && !Executes(fence, scenario.after, collector))) {
      return true;
    }
  }
  return false;
}

std::optional<std::vector<dsa::PairedReuseWindow>> DirectionalPenalty(
    const AccessCollector& collector, const FrontierModels::DirectionalRoles& old,
    const FrontierModels::DirectionalRoles& next, size_t old_interval, uint64_t old_bytes,
    bool swap_windows) {
  // A fill has no GM, index or value dependency on the store. A multiply
  // needs both its operands from before the store for the same guarantee.
  constexpr size_t kEndpointPairLimit = 16;
  if (old.stores.size() * next.initial_writes.size() > kEndpointPairLimit) return std::nullopt;
  std::set<std::array<uint64_t, 4>> window_keys;
  bool exceeded = false;
  const auto& accesses = collector.DirectionalAccesses(old_interval);
  for (const auto* store : old.stores) {
    for (const auto* write : next.initial_writes) {
      if (!write->bytes || store->endpoint.node >= write->endpoint.node) continue;
      const ByteSpan new_span = *write->bytes;
      const auto writer = GetStatementCall(write->endpoint.statement).first;
      if (IsOp(writer, "tile.muls") &&
          !collector.OperandsPredateStore(writer, store->endpoint, write->endpoint)) {
        continue;
      }
      const CountedLoop* crossed = nullptr;
      const char* reason = nullptr;
      for (const auto& scenario : HandoffScenarios(*store, *write, false, collector, &crossed, &reason)) {
        if (CoversCompletion(*store, *write, collector, scenario.before, scenario.after, false) ||
            HasUnresolvedFence(*store, *write, scenario, false, collector)) {
          continue;
        }
        const auto terminal = QualifiedBytes(*store, accesses, scenario.before, collector, false, &reason);
        if (terminal.size() != 1) continue;
        const auto& old_span = terminal.front();
        if (old_span.Contains({0, old_bytes})) return std::vector<dsa::PairedReuseWindow>{};

        // The allocation pair is the unit of cost. Equivalent paths and
        // aliased views provide alternative windows for that same charge.
        const auto first = swap_windows ? new_span : old_span;
        const auto second = swap_windows ? old_span : new_span;
        if (!exceeded) {
          window_keys.insert({first.begin, first.end, second.begin, second.end});
          exceeded = window_keys.size() > kDirectionalAccessLimit;
        }
      }
    }
  }
  if (exceeded || window_keys.empty()) return std::nullopt;
  std::vector<dsa::PairedReuseWindow> windows;
  windows.reserve(window_keys.size());
  for (const auto& key : window_keys) {
    windows.push_back({{key[0], key[1]}, {key[2], key[3]}});
  }
  return windows;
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
    witness.value_dependency = DescribeStoreReload(recorder.inventory.operations[old.record],
                                                   recorder.inventory.operations[next.record]);
  }
  witness.completion =
      !loop_carried && !CoversControlPath(next, old) ? "unknown_bypass_path" : "unknown_async_release";
  return witness;
}

enum class CompletionState { Complete, PotentiallyOutstanding, Unknown, NotApplicable };

struct ReadCompletion {
  const char* reason;
  CompletionState state;
};

// Both accumulator and Vec stores read asynchronously. Evaluate the actual
// issuing pipes and intervening fences independently of the bytes they touch.
ReadCompletion StoreReadCompletion(const DirectionalAccess& old, const DirectionalAccess& next,
                                   const AccessCollector& collector, bool carried) {
  const HandoffScenario scenario{};
  if (const auto* reason = CoversCompletion(old, next, collector, scenario.before, scenario.after, carried)) {
    return {reason, CompletionState::Complete};
  }
  if (collector.HasUnmodelledSync()) return {"unmodelled_sync", CompletionState::Unknown};
  if (collector.AllPipeFences().size() > kDirectionalAccessLimit)
    return {"fence_analysis_limit", CompletionState::Unknown};
  if (HasUnresolvedFence(old, next, scenario, carried, collector))
    return {"unknown_fence_guard", CompletionState::Unknown};
  return {"potentially_outstanding", CompletionState::PotentiallyOutstanding};
}

enum class GmDependency { NotExamined, NoLoads, Disjoint, Unknown };

struct MadIssueEvidence {
  bool reaches_store_result = false;
  const char* blocker = nullptr;
  GmDependency gm = GmDependency::NotExamined;
  std::vector<std::pair<size_t, size_t>> disjoint_parameters;
  std::optional<size_t> blocking_node;
  std::optional<size_t> blocking_interval;
};

MadIssueEvidence AnalyzeMadIssue(const RecordedOperation& store, const RecordedOperation& first,
                                 const AccessCollector& collector, const FunctionPtr& callee,
                                 CallerGmDisjointness& caller_storage) {
  const auto& mad = first.endpoint;
  struct IssueContext {
    const AccessCollector& collector;
    const Var* store_result;
    size_t store_node;
    size_t mad_node;
    const AccessEndpoint& mad;
    mutable std::optional<size_t> blocking_node;
    mutable std::optional<size_t> blocking_interval;
    mutable const char* stability_blocker = "unknown_issue_budget";
    ExprPtr Definition(const VarPtr& var) const { return collector.Definitions().DefinitionOf(var); }
    std::optional<size_t> DefinitionNode(const Var* var) const { return collector.DefinitionNode(var); }
    bool IsParameter(const Var* var) const { return collector.IsParameter(var); }
    bool IsLoopInduction(const Var* var) const {
      return std::any_of(mad.loop_stack.begin(), mad.loop_stack.end(), [&](size_t id) {
        const auto found = collector.Loops().find(id);
        return found != collector.Loops().end() && found->second.statement &&
               found->second.statement->loop_var_.get() == var;
      });
    }
    bool IsConditionalDefinition(const Var* var) const { return collector.IsConditionalDefinition(var, mad); }
    bool PreStoreLoadFinished(size_t load_node) const {
      const auto& fences = collector.AllPipeFences();
      if (fences.size() > kDirectionalAccessLimit) return false;
      return std::any_of(fences.begin(), fences.end(), [&](const auto& fence) {
        return load_node < fence.node && fence.node < store_node && fence.branch_path.empty() &&
               fence.loop_stack.empty();
      });
    }
    std::optional<bool> Stable(const VarPtr& var, size_t& budget) const {
      if (collector.DiagnosticWritesOverflow()) {
        stability_blocker = "unknown_write_index_limit";
        return std::nullopt;
      }
      const auto interval = collector.IntervalOf(var);
      if (!interval) {
        stability_blocker = "unknown_untracked_local_storage";
        return false;
      }
      const auto definition = collector.DefinitionNode(var.get());
      const auto written = collector.MayWriteBetween(*interval, definition, mad_node, budget, blocking_node,
                                                     blocking_interval);
      stability_blocker = written ? "unknown_intervening_write" : "unknown_issue_budget";
      return written ? std::optional{!*written} : std::nullopt;
    }
    const char* StabilityBlocker() const { return stability_blocker; }
  } context{collector, store.result.get(), store.endpoint.node, mad.node,
            mad,       std::nullopt,       std::nullopt,        "unknown_issue_budget"};
  reuse_access::IssueDependency issue;
  if (collector.DiagnosticWritesOverflow()) issue.Block("unknown_write_index_limit");
  const auto& call = first.call;
  const size_t first_input = IsOp(call, "tile.matmul_acc") ? 1 : 0;
  if (!call || call->args_.size() < first_input + 2) {
    issue.Block("unknown_mad_operands");
  } else {
    // The old accumulator argument is intentionally excluded only after the
    // first-generation initializer has been proved above.
    for (size_t i = first_input; i < call->args_.size(); ++i) {
      if (issue.budget == 0) {
        issue.Block("unknown_issue_budget");
        break;
      }
      issue.Visit(call->args_[i], context);
    }
  }
  for (const auto id : mad.loop_stack) {
    const auto found = collector.Loops().find(id);
    if (found == collector.Loops().end() || !found->second.statement) {
      issue.Block("unknown_loop_control");
      continue;
    }
    const auto* loop = found->second.statement;
    if (issue.budget == 0) {
      issue.Block("unknown_issue_budget");
      break;
    }
    issue.Visit(loop->start_, context);
    issue.Visit(loop->stop_, context);
    issue.Visit(loop->step_, context);
  }
  for (const auto& branch : mad.branch_path) {
    issue.Visit(collector.Guards().at(branch.id), context);
  }
  MadIssueEvidence result{issue.reaches_store_result, issue.blocker,
                          GmDependency::NotExamined,  {},
                          context.blocking_node,      context.blocking_interval};
  if (issue.blocker) return result;
  if (issue.gm_load_bases.empty()) {
    result.gm = GmDependency::NoLoads;
  } else {
    if (store.call->args_.size() > 2) {
      result.disjoint_parameters =
          caller_storage.Prove(callee, AsVarLike(store.call->args_[2]).get(), issue.gm_load_bases);
    }
    result.gm = result.disjoint_parameters.size() == issue.gm_load_bases.size() ? GmDependency::Disjoint
                                                                                : GmDependency::Unknown;
  }
  return result;
}

std::optional<ByteSpan> ExactContiguousSpan(const std::optional<ReusePhysicalFootprint>& range) {
  if (!range || !range->must || !range->may) return std::nullopt;
  const auto& a = *range->must;
  const auto& b = *range->may;
  if (a.rows != 1 || b.rows != 1 || a.offset != b.offset || a.width != b.width || a.width == 0 ||
      a.width > std::numeric_limits<uint64_t>::max() - a.offset)
    return std::nullopt;
  return ByteSpan{a.offset, a.offset + a.width};
}

// Both endpoints execute in forward order on the first visit. The dependency
// index separately records whether it already orders those two instructions.
struct AccumulatorHandoff {
  size_t old_access;
  size_t new_access;
  bool ordered_in_index;
  AccumulatorMode first_generation;
  ByteSpan old_read;
  ByteSpan new_write;
  uint64_t new_allocation_size;
  ReadCompletion completion;
  MadIssueEvidence issue;

  std::optional<dsa::PairedReuseWindow> Window() const {
    if (first_generation != AccumulatorMode::Initialize ||
        completion.state != CompletionState::PotentiallyOutstanding || issue.blocker ||
        issue.reaches_store_result ||
        (issue.gm != GmDependency::Disjoint && issue.gm != GmDependency::NoLoads) || new_write.begin != 0 ||
        new_write.end != new_allocation_size) {
      return std::nullopt;
    }
    return dsa::PairedReuseWindow{{old_read.begin, old_read.end}, {new_write.begin, new_write.end}};
  }
};

std::optional<AccumulatorHandoff> AnalyzeAccumulatorHandoff(
    size_t prior, size_t following, const AllocationPlan& plan, const AccessCollector& collector,
    const AccessRecorder& inventory, const FunctionPtr& callee, CallerGmDisjointness& caller_storage) {
  if (plan.intervals[prior].memory_space != MemorySpace::Acc ||
      plan.intervals[following].memory_space != MemorySpace::Acc || collector.HasEarlyExit() ||
      collector.ExceedsDirectionalControlDepth() || IsExternalRoot(plan, prior, collector) ||
      IsExternalRoot(plan, following, collector)) {
    return std::nullopt;
  }

  const auto& accesses = inventory.accesses;
  const auto& operations = inventory.operations;
  std::optional<size_t> terminal;
  std::optional<size_t> initial;
  for (size_t i = 0; i < accesses.size(); ++i) {
    const auto& access = accesses[i];
    if (operations[i].metadata) continue;
    if (access.interval == prior) {
      terminal = i;
    } else if (access.interval == following && !initial) {
      initial = i;
    }
  }
  if (!terminal || !initial) return std::nullopt;
  const auto& store = operations[*terminal];
  const auto& first = operations[*initial];
  // Find the write phase by stable occurrence coordinates. Pair-filtered
  // records can omit any number of other operands between the two phases.
  size_t write = *initial;
  if (first.endpoint.access_kind == AccessKind::Read && first.accumulator_mode) {
    const Site site = first.endpoint.GetSite();
    const auto found = std::find_if(operations.begin(), operations.end(), [&](const auto& operation) {
      const Site candidate = operation.endpoint.GetSite();
      return operation.call == first.call && candidate.statement == site.statement &&
             candidate.expression == site.expression && candidate.position == site.position &&
             candidate.operand == site.operand && candidate.phase == AccessKind::Write;
    });
    if (found == operations.end()) return std::nullopt;
    write = static_cast<size_t>(found - operations.begin());
  }
  if (write >= accesses.size() || accesses[write].interval != following ||
      operations[write].call != first.call || operations[write].endpoint.node != first.endpoint.node ||
      !first.endpoint.branch_path.empty() || !store.endpoint.branch_path.empty() ||
      !store.endpoint.loop_stack.empty() || store.endpoint.node >= first.endpoint.node ||
      (store.endpoint.statement->GetKind() != ObjectKind::AssignStmt &&
       store.endpoint.statement->GetKind() != ObjectKind::EvalStmt) ||
      (first.endpoint.statement->GetKind() != ObjectKind::AssignStmt &&
       first.endpoint.statement->GetKind() != ObjectKind::EvalStmt)) {
    return std::nullopt;
  }
  const auto old_range = ExactContiguousSpan(accesses[*terminal].physical_footprint);
  const auto new_range = ExactContiguousSpan(accesses[write].physical_footprint);
  const auto mode = operations[write].first_generation;
  if ((mode != AccumulatorMode::Initialize && mode != AccumulatorMode::Accumulate) ||
      !operations[write].supported || operations[write].endpoint.access_kind != AccessKind::Write ||
      store.endpoint.access_kind != AccessKind::Read || store.endpoint.operand_index != 0 ||
      !IsOp(store.call, "tile.store") || !old_range || !new_range) {
    return std::nullopt;
  }
  const DirectionalAccess old{store.endpoint, PipeType::FIX, std::nullopt};
  const DirectionalAccess next{operations[write].endpoint, PipeType::M, std::nullopt};
  MadIssueEvidence issue;
  if (mode == AccumulatorMode::Initialize) {
    issue = AnalyzeMadIssue(store, operations[write], collector, callee, caller_storage);
  }
  return AccumulatorHandoff{*terminal,
                            write,
                            collector.Order().HappensBefore(old.endpoint.node, next.endpoint.node),
                            mode,
                            *old_range,
                            *new_range,
                            plan.intervals[following].size,
                            StoreReadCompletion(old, next, collector, false),
                            std::move(issue)};
}

ReuseHandoffWitness DescribeAccumulatorHandoff(const AccumulatorHandoff& handoff) {
  const auto& issue = handoff.issue;
  ReuseHandoffWitness witness{};
  witness.old_access = handoff.old_access;
  witness.new_access = handoff.new_access;
  witness.reason = "boxed_accumulator_handoff";
  witness.last_access = "terminal_fix_read";
  const bool fresh = handoff.first_generation == AccumulatorMode::Initialize;
  witness.first_definition = fresh ? "initializing_mad_on_first_iteration" : "accumulates_live_value";
  witness.execution_path = "proved_forward";
  witness.indexed_order = handoff.ordered_in_index ? "ordered_in_index" : "not_in_index";
  witness.local_intersection =
      handoff.old_read.Overlaps(handoff.new_write) ? "proved_at_equal_bases" : "disjoint_at_equal_bases";
  witness.explicit_store_rule = "not_evaluated";
  witness.old_byte_offset = handoff.old_read.begin;
  witness.old_byte_size = handoff.old_read.end - handoff.old_read.begin;
  witness.new_byte_offset = handoff.new_write.begin;
  witness.new_byte_size = handoff.new_write.end - handoff.new_write.begin;
  witness.completion = handoff.completion.reason;
  witness.issue_blocking_node = issue.blocking_node;
  witness.issue_blocking_interval = issue.blocking_interval;
  witness.value_dependency = !fresh                       ? "requires_live_accumulator"
                             : issue.reaches_store_result ? "proved_store_result_ssa_path"
                             : issue.blocker              ? issue.blocker
                                                          : "proved_no_store_result_ssa_path";
  switch (issue.gm) {
    case GmDependency::NoLoads:
      witness.gm_alias = "not_applicable";
      break;
    case GmDependency::Disjoint:
      witness.gm_alias = "proved_caller_disjoint";
      break;
    case GmDependency::Unknown:
      witness.gm_alias = "unknown_gm_alias";
      break;
    case GmDependency::NotExamined:
      witness.gm_alias = "unknown_not_examined";
      break;
  }
  witness.gm_disjoint_parameters = issue.disjoint_parameters;
  if (auto window = handoff.Window()) witness.shadow_windows.push_back(*window);
  return witness;
}

ReuseDirectionExplanation ExplainDirectionalProof(size_t old_interval, size_t new_interval, bool carried,
                                                  const AllocationPlan& plan,
                                                  const AccessCollector& collector,
                                                  const PairRecorder& recorder) {
  ReuseDirectionExplanation result{old_interval, new_interval, carried, "no_exact_handoff", {}};
  if (collector.ExceedsDirectionalControlDepth()) {
    result.reason = "control_depth_limit";
    return result;
  }
  const auto& old_accesses = collector.DirectionalAccesses(old_interval);
  const auto& new_accesses = collector.DirectionalAccesses(new_interval);
  if (old_accesses.size() > kDirectionalAccessLimit || new_accesses.size() > kDirectionalAccessLimit) {
    result.reason = "access_analysis_limit";
    return result;
  }
  if (old_accesses.empty() || new_accesses.empty()) return result;
  if (IsExternalRoot(plan, old_interval, collector) || IsExternalRoot(plan, new_interval, collector)) {
    result.reason = "external_or_declared_root";
    return result;
  }
  constexpr size_t kWitnessLimit = 256;
  for (const auto& old : old_accesses) {
    if (!old.bytes || old.initial_only) continue;
    for (const auto& next : new_accesses) {
      if (!next.bytes || !next.pure_write || old.endpoint.node == next.endpoint.node ||
          (old.endpoint.node > next.endpoint.node) != carried) {
        continue;
      }
      const CountedLoop* crossed = nullptr;
      const char* execution = nullptr;
      const auto scenarios = HandoffScenarios(old, next, carried, collector, &crossed, &execution);
      const auto crossed_id = crossed ? std::optional<size_t>(old.endpoint.loop_stack.back()) : std::nullopt;
      auto witness = DescribeWitness(recorder, collector.Order(), old.endpoint, next.endpoint, carried,
                                     "unqualified", crossed_id);
      witness.execution_path = execution;
      witness.value_dependency = DirectionalValueDependency(old.endpoint, next.endpoint, collector, crossed);
      const auto writer = GetStatementCall(next.endpoint.statement).first;
      if (const char* blocker = collector.DirectionalPolicyBlocker()) {
        witness.directional_policy = blocker;
      } else if (IsOp(writer, "tile.muls") &&
                 !collector.OperandsPredateStore(writer, old.endpoint, next.endpoint)) {
        witness.directional_policy = "unproved_pre_store_operand_version";
      }
      witness.completion = "not_evaluated";
      witness.local_intersection =
          old.bytes->Overlaps(*next.bytes) ? "proved_at_equal_bases" : "disjoint_at_equal_bases";
      witness.old_byte_offset = old.bytes->begin;
      witness.old_byte_size = old.bytes->end - old.bytes->begin;
      witness.new_byte_offset = next.bytes->begin;
      witness.new_byte_size = next.bytes->end - next.bytes->begin;
      if (scenarios.empty()) witness.reason = execution;
      const char* first_definition = "not_evaluated";
      const auto initial = scenarios.empty()
                               ? std::vector<ByteSpan>{}
                               : UniversallyFirstBytes(next, new_accesses, collector, &first_definition);
      for (const auto& scenario : scenarios) {
        const char* last_access = nullptr;
        const auto terminal =
            QualifiedBytes(old, old_accesses, scenario.before, collector, false, &last_access);
        witness.last_access = last_access;
        witness.first_definition = first_definition;
        if (terminal.empty() || initial.empty()) {
          witness.reason = terminal.empty() ? last_access : first_definition;
          continue;
        }
        if (const char* completion =
                CoversCompletion(old, next, collector, scenario.before, scenario.after, carried)) {
          witness.completion = completion;
          witness.reason = "ordered_completion";
          continue;
        }
        witness.completion = "unknown_async_release";
        if (!collector.DirectionalPolicyBlocker() &&
            HasUnresolvedFence(old, next, scenario, carried, collector)) {
          witness.directional_policy = "unresolved_fence";
        }
        if (terminal.size() != 1 || initial.size() != 1) {
          witness.reason = "multiple_exact_segments";
          continue;
        }
        witness.old_byte_offset = terminal.front().begin;
        witness.old_byte_size = terminal.front().end - terminal.front().begin;
        witness.new_byte_offset = initial.front().begin;
        witness.new_byte_size = initial.front().end - initial.front().begin;
        witness.local_intersection =
            terminal.front().Overlaps(initial.front()) ? "proved_at_equal_bases" : "disjoint_at_equal_bases";
        witness.reason = "candidate";
        result.reason = "candidate";
        const auto old_call = GetStatementCall(old.endpoint.statement).first;
        const auto source = writer && !writer->args_.empty() ? AsVarLike(writer->args_[0]) : nullptr;
        const auto source_interval = collector.IntervalOf(source);
        // A shadow window requires issue independence in addition to the
        // first/terminal byte query. In particular, the gather must not read
        // the reused old root, and its already-defined input must be stable.
        // Identical scope and no unresolved fence keep both endpoints on the
        // same visit; later consumers of the gathered value are unaffected.
        const auto& records = recorder.explanation.accesses;
        const auto& result_footprint = next.endpoint.record < records.size()
                                           ? records[next.endpoint.record].physical_footprint
                                           : std::optional<ReusePhysicalFootprint>{};
        if (!carried && IsOp(old_call, "tile.store") && old.pipe == PipeType::MTE3 &&
            old.endpoint.access_kind == AccessKind::Read && old.endpoint.operand_index == 0 &&
            IsOp(writer, "tile.gather_mask") && next.pipe == PipeType::V &&
            next.endpoint.access_kind == AccessKind::Write &&
            next.endpoint.operand_position == OperandPosition::Result && result_footprint &&
            result_footprint->reason == "proved_alternating_gather_result" && source_interval &&
            *source_interval != old_interval && *source_interval != new_interval &&
            old.endpoint.branch_path == next.endpoint.branch_path &&
            old.endpoint.loop_stack == next.endpoint.loop_stack && !collector.HasEarlyExit() &&
            !collector.HasUnmodelledSync() &&
            collector.OperandsPredateStore(writer, old.endpoint, next.endpoint) &&
            !HasUnresolvedFence(old, next, scenario, false, collector)) {
          witness.shadow_windows.push_back(
              {{terminal.front().begin, terminal.front().end}, {initial.front().begin, initial.front().end}});
        }
        break;
      }
      if (result.witnesses.size() == kWitnessLimit) {
        result.witnesses_truncated = true;
        if (witness.reason == "candidate") {
          result.witnesses.back() = std::move(witness);
          return result;
        }
      } else {
        result.witnesses.push_back(std::move(witness));
      }
    }
  }
  return result;
}

void RecordGmDependencies(PairRecorder& recorder, const OrderIndex& order) {
  std::unordered_map<const Var*, size_t> store_by_result;
  for (size_t index = 0; index < recorder.inventory.operations.size(); ++index) {
    const auto& op = recorder.inventory.operations[index];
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
    const auto& old = recorder.inventory.operations[store->second];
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

// Explain a bounded SSA path from the later root's writer through a scalar
// tile.read into a different tile.read's index. This does not establish that
// aliases have not overwritten the producer's storage, nor any FIX/DMA wait.
void RecordIndexDependency(size_t incoming, const AccessCollector& collector, PairRecorder& recorder) {
  auto& report = recorder.explanation;
  report.index_dependency_status = "no_matching_tile_read_index";
  if (collector.IndexReadSitesOverflow()) {
    report.index_dependency_status = "read_site_limit";
    return;
  }
  if (collector.ExceedsDirectionalControlDepth()) {
    report.index_dependency_status = "control_depth_limit";
    return;
  }
  if (recorder.inventory.operations.size() > 256) {
    report.index_dependency_status = "pair_access_limit";
    return;
  }
  const auto& reads = collector.IndexReadSites();
  const auto& operations = recorder.inventory.operations;
  const auto& accesses = recorder.inventory.accesses;
  size_t remaining = 4096;
  for (const auto& source : reads) {
    if (remaining == 0) {
      report.index_dependency_status = "index_trace_budget";
      return;
    }
    --remaining;
    if (source.interval != incoming) continue;
    const VarPtr payload = AsVarLike(source.call->args_[0]);
    const auto producer = payload ? As<Call>(collector.Definitions().DefinitionOf(payload)) : nullptr;
    std::optional<size_t> writer_index;
    std::optional<size_t> read_index;
    for (size_t i = 0; i < operations.size(); ++i) {
      if (remaining == 0) {
        report.index_dependency_status = "index_trace_budget";
        return;
      }
      --remaining;
      if (accesses[i].interval != incoming) continue;
      if (operations[i].call == producer && operations[i].result == payload &&
          operations[i].endpoint.access_kind == AccessKind::Write &&
          operations[i].endpoint.operand_position == OperandPosition::Result) {
        writer_index = i;
      }
      if (operations[i].call == source.call && operations[i].endpoint.node == source.endpoint.node &&
          operations[i].endpoint.global_order == source.endpoint.global_order &&
          operations[i].endpoint.access_kind == AccessKind::Read) {
        read_index = i;
      }
    }
    if (!writer_index || !read_index) {
      report.index_dependency_status = "unknown_writer_or_read";
      continue;
    }
    const auto& writer = operations[*writer_index].endpoint;
    for (const auto& consumer : reads) {
      if (remaining == 0) {
        report.index_dependency_status = "index_trace_budget";
        return;
      }
      --remaining;
      if (consumer.interval == incoming || consumer.endpoint.node <= source.endpoint.node ||
          consumer.endpoint.global_order <= source.endpoint.global_order) {
        continue;
      }
      struct TraceContext {
        const AccessCollector& collector;
        const AccessEndpoint& endpoint;
        [[nodiscard]] ExprPtr Definition(const VarPtr& value) const {
          return collector.Definitions().DefinitionOf(value);
        }
        std::optional<std::pair<size_t, size_t>> SiteOf(const Var* var) const {
          const auto node = collector.DefinitionNode(var);
          const auto order = collector.DefinitionOrder(var);
          return node && order ? std::optional{std::make_pair(*node, *order)} : std::nullopt;
        }
        bool IsParameter(const Var* var) const { return collector.IsParameter(var); }
        bool IsLoopInduction(const Var* var) const { return collector.IsLoopInduction(var, endpoint); }
      } context{collector, consumer.endpoint};
      reuse_access::IndexTrace trace;
      trace.budget = std::min<size_t>(remaining, 128);
      const size_t initial_budget = trace.budget;
      const auto path = trace.Visit(consumer.call->args_[1], source.result.get(), context,
                                    consumer.endpoint.node, consumer.endpoint.global_order);
      remaining -= initial_budget - trace.budget;
      if (trace.exhausted) {
        report.index_dependency_status = "index_trace_budget";
        return;
      }
      if (path == reuse_access::IndexTraceResult::Unknown) {
        report.index_dependency_status = "unknown_index_expression";
        continue;
      }
      if (path != reuse_access::IndexTraceResult::Found) continue;
      // A direct SSA use is not an execution witness across different arms,
      // unrelated loops or a carried generation. A producer outside a loop is
      // valid for its first visit only when every intervening loop is nonempty.
      bool scope = writer.node < source.endpoint.node && writer.global_order < source.endpoint.global_order &&
                   source.endpoint.branch_path == consumer.endpoint.branch_path &&
                   source.endpoint.loop_stack == consumer.endpoint.loop_stack &&
                   writer.loop_stack.size() <= source.endpoint.loop_stack.size() &&
                   std::equal(writer.loop_stack.begin(), writer.loop_stack.end(),
                              source.endpoint.loop_stack.begin()) &&
                   std::includes(source.endpoint.branch_path.begin(), source.endpoint.branch_path.end(),
                                 writer.branch_path.begin(), writer.branch_path.end());
      for (size_t i = 0; scope && i < source.endpoint.loop_stack.size(); ++i) {
        const auto found = collector.Loops().find(source.endpoint.loop_stack[i]);
        scope = found != collector.Loops().end() && found->second.statement &&
                found->second.statement->kind_ == ForKind::Sequential && found->second.trip_count &&
                *found->second.trip_count > 0;
      }
      if (!scope) {
        report.index_dependency_status = "unknown_scope_or_generation";
        continue;
      }
      ReuseIndexDependency dependency{*writer_index,
                                      *read_index,
                                      consumer.interval,
                                      consumer.endpoint.node,
                                      consumer.endpoint.global_order,
                                      std::nullopt,
                                      std::nullopt,
                                      "same_iteration_if_executed",
                                      "not_proved"};
      if (trace.cast_site) {
        dependency.cast_container_statement = trace.cast_site->first;
        dependency.cast_container_expression = trace.cast_site->second;
      }
      report.index_dependencies.push_back(std::move(dependency));
      report.index_dependency_status = "proved_ssa_index_path";
      return;
    }
  }
}

void ExplainRequestedPair(const AllocationPlan& plan, const AccessCollector& collector,
                          const FrontierModels& models, const OrderIndex* extended_order,
                          const OrderIndex* operand_role_order, PairRecorder& recorder) {
  auto& explanation = recorder.explanation;
  RecordAccumulatorGenerations(recorder.inventory, collector);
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
  if (plan.intervals[ordered.first].memory_space == MemorySpace::Vec &&
      plan.intervals[ordered.second].memory_space == MemorySpace::Vec) {
    RecordIndexDependency(ordered.second, collector, recorder);
  }
  if (explanation.pair_gate != "eligible") return;
  if (auto handoff =
          AnalyzeAccumulatorHandoff(ordered.first, ordered.second, plan, collector, recorder.inventory,
                                    recorder.callee, recorder.caller_storage)) {
    explanation.accumulator_handoffs.push_back(DescribeAccumulatorHandoff(*handoff));
  }
  const auto describe = [&](const std::vector<AllocationFrontier>& views, const OrderIndex& order,
                            HandoffRule rule) {
    return std::vector<ReuseDirectionExplanation>{
        ExplainDirection(ordered.first, ordered.second, false, views[ordered.first], views[ordered.second],
                         recorder, order, collector, rule),
        ExplainDirection(ordered.second, ordered.first, true, views[ordered.second], views[ordered.first],
                         recorder, order, collector, rule)};
  };
  explanation.legacy_directions = describe(models.legacy, collector.Order(), HandoffRule::Legacy);
  explanation.directional_proofs = {
      ExplainDirectionalProof(ordered.first, ordered.second, false, plan, collector, recorder),
      ExplainDirectionalProof(ordered.second, ordered.first, true, plan, collector, recorder)};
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

AccessCollector CollectAccesses(const FunctionPtr& func, const AllocationPlan& allocation_plan,
                                const backend::Backend& backend, AccessRecorder* recorder) {
  std::unordered_map<const Var*, size_t> interval_by_base;
  for (size_t index = 0; index < allocation_plan.intervals.size(); ++index) {
    const auto tile = As<TileType>(allocation_plan.intervals[index].variable->GetType());
    if (!tile || !tile->memref_) continue;
    interval_by_base.emplace(GetDefinedMemRef(tile)->base_.get(), index);
  }

  TupleResultCollector tuple_result_collector;
  tuple_result_collector.VisitStmt(func->body_);
  AccessCollector collector(allocation_plan, std::move(interval_by_base), tuple_result_collector.Elements(),
                            &backend, recorder, func->GetAttr<bool>(kAttrBufferIrSelected, false),
                            func->params_);
  collector.Collect(func->body_);
  return collector;
}

// A loop result and its iter_arg can name the same GM parameter. Require
// unique whole-parameter storage here, then prove separation at every caller.
const Var* WholeParameter(const FunctionPtr& func, const ExprPtr& value) {
  const auto gm = AsTensorTypeLike(value->GetType());
  if (!gm || !gm->memref_ || gm->tensor_view_ || ConstantValue((*gm->memref_)->byte_offset_) != 0)
    return nullptr;
  const Var* match = nullptr;
  for (const auto& param : func->params_) {
    const auto t = AsTensorTypeLike(param->GetType());
    if (!t || !t->memref_ || (*t->memref_)->base_ != (*gm->memref_)->base_) continue;
    if (match || t->dtype_ != gm->dtype_ || !AreExprVectorsEqual(t->shape_, gm->shape_) ||
        t->tensor_view_ || ConstantValue((*t->memref_)->byte_offset_) != 0) return nullptr;
    match = param.get();
  }
  return match;
}

bool WholeAlignedLoad(const VarPtr& tile, uint64_t size, const AccessCollector& collector) {
  const auto t = As<TileType>(tile->GetType());
  if (!t || !t->memref_ || t->shape_.size() != 2 || t->memory_space_ != MemorySpace::Vec) return false;
  const auto ref = GetDefinedMemRef(t);
  if (ref->slot_index_ || ref->slot_count_ != 1 || ref->is_pinned_) return false;
  if (IsWholeDenseVecView(tile, size, collector.Definitions())) return collector.HasBlockAlignedRows(tile);
  // A column vector has one contiguous physical column, not N short rows.
  const auto layout = tile_view_semantics::GetEffectiveTileView(*t);
  const auto rows = ConstantValue(t->shape_[0]);
  return layout.blayout == TileLayout::col_major && layout.slayout == TileLayout::none_box &&
         layout.pad == PadValue::null && layout.compact == CompactMode::null && layout.stride.empty() &&
         (!layout.start_offset || ConstantValue(layout.start_offset) == 0) &&
         !collector.Definitions().IsWindow(tile) && AreExprVectorsEqual(GetValidShape(t), t->shape_) &&
         ConstantValue(t->shape_[1]) == 1 && rows && *rows > 0 && t->dtype_ == DataType::FP32 &&
         size % kVecBlockBytes == 0 && size / 4 == static_cast<uint64_t>(*rows) && ref->size_ == size &&
         ConstantValue(ref->byte_offset_) == 0;
}

// Only pure scalar arithmetic is allowed to feed a DMA address on this path.
bool IsIndexArithmetic(const ExprPtr& value, size_t depth = 0) {
  if (!value || depth > 16 || !As<ScalarType>(value->GetType())) return false;
  if (AsVarLike(value) || As<ConstInt>(value)) return true;
  if (const auto op = As<UnaryExpr>(value)) return IsIndexArithmetic(op->operand_, depth + 1);
  if (const auto op = As<BinaryExpr>(value))
    return IsIndexArithmetic(op->left_, depth + 1) && IsIndexArithmetic(op->right_, depth + 1);
  return false;
}

// A conditional cost for a possible backedge, never a trip-count guarantee.
// No loop-carried scalar may delay the first issue. Restrict variable strides
// to block-distributed loops whose start and stride are external to the body.
std::vector<RecognizedReusePenalty> FlattenedBackedge(
    const CountedLoop& info, const FunctionPtr& func, const AllocationPlan& plan,
    const AccessCollector& collector, CallerGmDisjointness& caller, DynamicStoreDecisions* decisions) {
  const auto* loop = info.statement;
  if (!loop || loop->kind_ != ForKind::Sequential || !loop->attrs_.empty()) return {};
  const auto& body = loop->body_->stmts_->stmts_;
  if (body.size() < 5 || body.size() > 128) return {};
  const auto store = GetStatementCall(body.back().get()).first;
  if (!IsOp(store, "tile.store") || store->args_.size() != 3 || !store->kwargs_.empty()) return {};
  const auto flat = AsVarLike(store->args_[0]);
  if (!flat || !IsExactOrdinaryDma(store, As<TileType>(flat->GetType()), AccessKind::Read, PipeType::MTE3))
    return {};
  const auto& defs = collector.Definitions();
  if (info.trip_count) {
    if (*info.trip_count < 2) return {};
  } else {
    const auto start = AsVarLike(loop->start_);
    const auto stride = AsVarLike(loop->step_);
    if (!start || !IsOp(As<Call>(defs.DefinitionOf(start)), "tile.get_block_idx") ||
        !stride || std::find(func->params_.begin(), func->params_.end(), stride) == func->params_.end() ||
        ConstantValue(loop->stop_).value_or(0) < 2) return {};
  }
  for (const auto& arg : loop->iter_args_) {
    if (!AsTensorTypeLike(arg->GetType())) return {};
  }
  // Only consecutive input DMAs can issue before the first computation.
  std::vector<std::pair<CallPtr, VarPtr>> loads;
  bool computing = false;
  for (const auto& stmt : body) {
    const auto a = As<AssignStmt>(stmt);
    if (!a) return {};
    const auto c = As<Call>(a->value_);
    if (!c) {
      if (!IsIndexArithmetic(a->value_)) return {};
      continue;
    }
    if (c->HasAttr("pipeline_membership")) return {};
    if (IsOp(c, "tile.load") || c == store) {
      if (c->args_.size() < 2) return {};
      const auto offset = As<MakeTuple>(c->args_[1]);
      if (!offset) return {};
      for (const auto& index : offset->elements_)
        if (!IsIndexArithmetic(index)) return {};
    }
    if (c == store) break;
    if (IsOp(c, "tile.load")) {
      if (computing || loads.size() >= 8) return {};
      loads.emplace_back(c, a->var_);
    } else {
      if (loads.empty() || !(IsOp(c, "tile.cast") || IsOp(c, "tile.row_expand_div") ||
                             IsOp(c, "tile.slice") || IsOp(c, "tile.reshape"))) return {};
      computing = true;
    }
  }
  const auto& ids = collector.IntervalsByBase();
  const auto ft = As<TileType>(flat->GetType());
  if (!ft || !ft->memref_ || ft->memory_space_ != MemorySpace::Vec) return {};
  const auto src = ids.find(GetDefinedMemRef(ft)->base_.get());
  if (src == ids.end() || IsExternalRoot(plan, src->second, collector)) return {};
  const auto old = src->second;
  const auto& a = plan.intervals[old];
  const auto bytes = collector.FlattenedStore(flat, old);
  if (!bytes) return {};
  const auto output = WholeParameter(func, store->args_[2]);
  std::vector<RecognizedReusePenalty> edges;
  for (const auto& [load, value] : loads) {
    const auto tile = As<TileType>(value->GetType());
    if (!tile || !tile->memref_ || !IsExactOrdinaryDma(load, tile, AccessKind::Write, PipeType::MTE2)) break;
    const auto dst = ids.find(GetDefinedMemRef(tile)->base_.get());
    if (dst == ids.end() || dst->second == old) break;
    const auto next = dst->second;
    const auto& b = plan.intervals[next];
    if (value != b.variable || IsExternalRoot(plan, next, collector) ||
        !WholeAlignedLoad(value, b.size, collector)) break;
    const auto input = WholeParameter(func, load->args_[0]);
    if (!output || !input || caller.Prove(func, output, {input}).empty()) {
      if (decisions) ++(*decisions)["flattened_store_gm_unknown"];
      break;
    }
    if (LifetimePairBlocker(a, b) || b.last_use_point >= a.def_point) continue;
    const auto pair = NormalizePair(old, next);
    const uint64_t x = old == pair.first ? bytes->end : b.size;
    const uint64_t y = old == pair.first ? b.size : bytes->end;
    edges.push_back({pair.first, pair.second, 1, {{{0, x}, {0, y}}}});
  }
  return edges;
}

std::vector<RecognizedReusePenalty> RecognizeCollected(const FunctionPtr& func, const backend::Backend& backend,
                                                       const AllocationPlan& allocation_plan,
                                                       const AccessCollector& collector,
                                                       ReuseEnumeration enumeration, PairRecorder* recorder,
                                                       CallerGmDisjointness& caller) {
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
      std::string implementation;
      auto frontier = BuildExtendedFrontier(collector, *extended_order, allocation_plan, index, false,
                                            recorder ? &implementation : nullptr);
      // The exhaustive enumeration testing entry point also checks roots that
      // cannot form any pair; ordinary compilation executes one engine only.
      if (enumeration == ReuseEnumeration::ReferenceAllPairs || recorder) {
        const auto reference =
            BuildExtendedFrontier(collector, *extended_order, allocation_plan, index, true);
        const bool equal = SameProjectedFrontier(frontier, reference);
        INTERNAL_CHECK(equal) << "Explicit-store projected frontier mismatch at allocation " << index << " ("
                              << (implementation.empty() ? "comparison" : implementation) << ")";
        if (recorder && (index == recorder->first || index == recorder->second)) {
          recorder->explanation.explicit_frontier_comparisons.push_back({index, implementation, equal});
        }
      }
      models.explicit_store.push_back(std::move(frontier));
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
  if (!collector.DirectionalPolicyBlocker()) {
    models.directional.reserve(interval_count);
    for (size_t index = 0; index < interval_count; ++index) {
      models.directional.push_back(BuildDirectionalRoles(allocation_plan, index, collector));
    }
  }

  std::vector<RecognizedReusePenalty> penalties =
      enumeration == ReuseEnumeration::ReferenceAllPairs
          ? EnumerateAllPairs(allocation_plan, models, collector, recorder)
          : EnumerateIndexedSweep(allocation_plan, models, collector, recorder);
  if (backend.GetTargetName() == "a2a3" && !func->GetAttr<bool>(kAttrBufferIrSelected, false) &&
      !collector.HasEarlyExit() && !collector.HasUnmodelledSync() && collector.AllPipeFences().empty()) {
    const auto candidates = FindSplitStoreHandoffs(func);
    if (!candidates.empty()) {
      std::unordered_set<PairKey, PairKeyHash> excluded;
      for (const auto& edge : penalties) excluded.insert({edge.first_interval, edge.second_interval});
      for (const auto& sep : allocation_plan.separations) excluded.insert(NormalizePair(sep.first, sep.second));
      const auto& ids = collector.IntervalsByBase();
      for (const auto& [load, store] : candidates) {
        const auto a = ids.find(load), b = ids.find(store);
        if (a == ids.end() || b == ids.end() || a->second == b->second) continue;
        const auto pair = NormalizePair(a->second, b->second);
        if (LifetimePairBlocker(allocation_plan.intervals[pair.first], allocation_plan.intervals[pair.second]) ||
            !excluded.insert(pair).second) continue;
        penalties.push_back({pair.first, pair.second, 1, {}});
        if (recorder && recorder->Matches(pair.first, pair.second)) {
          recorder->explanation.visited_by_enumerator = true;
          recorder->explanation.edge_origin = "pipeline_split_store";
        }
      }
    }
    if (collector.HasRepeatingLoop() && !collector.ExceedsDirectionalControlDepth()) {
      auto* decisions = recorder ? &recorder->explanation.dynamic_store_decisions : nullptr;
      for (auto& edge : RecognizeDynamicStores(func, caller, allocation_plan, penalties, decisions)) {
        if (recorder && recorder->Matches(edge.first_interval, edge.second_interval)) {
          recorder->explanation.visited_by_enumerator = true;
          recorder->explanation.edge_origin = "dynamic_store";
        }
        penalties.push_back(std::move(edge));
      }
    }
  }
  if (!collector.RightRefills().empty() || !collector.AccHandoffs().empty()) {
    std::unordered_set<PairKey, PairKeyHash> excluded;
    for (const auto& sep : allocation_plan.separations) excluded.insert(NormalizePair(sep.first, sep.second));
    for (auto& edge : penalties) {
      const auto a = edge.first_interval, b = edge.second_interval;
      excluded.insert({a, b});
      // Reusing an accumulator between distinct guarded phases can require
      // an unconditional loop-level credit. Prefer a local reuse within the
      // refill chain when there is already a proved store handoff.
      if (collector.IsRefillProduct(a) == collector.IsRefillProduct(b) ||
          allocation_plan.intervals[a].memory_space != MemorySpace::Acc) continue;
      const auto& x = models.legacy[a].terminal;
      const auto& y = models.legacy[b].terminal;
      if (x.size() != 1 || y.size() != 1 || x[0].loop_stack.empty() || x[0].loop_stack != y[0].loop_stack ||
          x[0].branch_path.empty() || y[0].branch_path.empty() || x[0].branch_path == y[0].branch_path ||
          x[0].branch_path.back().loop_depth != x[0].loop_stack.size() ||
          y[0].branch_path.back().loop_depth != y[0].loop_stack.size() ||
          !ControlPathsCompatible(x[0], y[0], std::nullopt) ||
          !IsOp(GetStatementCall(x[0].statement).first, "tile.store") ||
          !IsOp(GetStatementCall(y[0].statement).first, "tile.store")) continue;
      ++edge.cost;
      if (recorder && recorder->Matches(a, b)) recorder->explanation.edge_origin = "guarded_acc_store";
    }
    auto add_handoff = [&](size_t old, size_t next, const char* origin) {
      const auto pair = NormalizePair(old, next);
      if (LifetimePairBlocker(allocation_plan.intervals[old], allocation_plan.intervals[next]) ||
          !excluded.insert(pair).second) return;
      if (recorder && recorder->Matches(pair.first, pair.second)) {
        recorder->explanation.visited_by_enumerator = true;
        recorder->explanation.edge_origin = origin;
      }
      penalties.push_back({pair.first, pair.second, 1, {}});
    };
    for (auto [old, next] : collector.RightRefills()) add_handoff(old, next, "right_refill");
    for (auto [old, next] : collector.AccHandoffs()) {
      add_handoff(old, next, "pipelined_acc_handoff");
    }
  }
  // A sync before the loop or an exit after it cannot order two adjacent
  // iterations. The local proof rejects any fence or exit inside the body.
  if (backend.GetTargetName() == "a2a3" && !func->GetAttr<bool>(kAttrBufferIrSelected, false) &&
      !collector.ExceedsDirectionalControlDepth() && collector.HasRepeatingLoop()) {
    std::unordered_set<PairKey, PairKeyHash> excluded;
    for (const auto& [id, loop] : collector.Loops()) {
      auto edges = FlattenedBackedge(loop, func, allocation_plan, collector, caller,
                                     recorder ? &recorder->explanation.dynamic_store_decisions : nullptr);
      if (edges.empty()) continue;
      if (excluded.empty()) {
        for (const auto& e : penalties) excluded.insert({e.first_interval, e.second_interval});
        for (const auto& s : allocation_plan.separations) excluded.insert(NormalizePair(s.first, s.second));
      }
      for (auto& edge : edges) {
        if (!excluded.insert({edge.first_interval, edge.second_interval}).second) continue;
        if (recorder && recorder->Matches(edge.first_interval, edge.second_interval)) {
          recorder->explanation.visited_by_enumerator = true;
          recorder->explanation.edge_origin = "flattened_store_backedge";
        }
        penalties.push_back(std::move(edge));
      }
    }
  }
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

// The full allocation plan can materialize pairwise constraints. Check the
// number of physical roots with a linear walk before asking for that plan.
class LoopPlacementPreflight : public IRVisitor {
 public:
  explicit LoopPlacementPreflight(const MemoryAllocatorPolicy& policy) : policy_(policy) {}

  const ForStmt* loop = nullptr;
  size_t loop_count = 0;
  const char* reason = nullptr;

 protected:
  void VisitVarLike_(const VarPtr& var) override {
    const auto tile = As<TileType>(var->GetType());
    if (reason || !tile || !tile->memory_space_ || *tile->memory_space_ == MemorySpace::DDR ||
        !policy_.ShouldAllocate(*tile->memory_space_)) {
      return;
    }
    if (*tile->memory_space_ != MemorySpace::Vec) {
      reason = "unsupported_allocated_pool";
    } else if (!tile->memref_) {
      reason = "missing_preallocation_memref";
    } else {
      roots_.insert(GetDefinedMemRef(tile)->base_.get());
      if (roots_.size() > kLoopPlacementRootLimit) reason = "vec_root_limit";
    }
  }

  void VisitStmt_(const ForStmtPtr& op) override {
    ++loop_count;
    loop = op.get();
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const WhileStmtPtr& op) override {
    ++loop_count;
    IRVisitor::VisitStmt_(op);
  }

 private:
  const MemoryAllocatorPolicy& policy_;
  std::unordered_set<const Var*> roots_;
};

bool IsTopLevelLoop(const StmtPtr& statement, const ForStmt* loop) {
  if (statement.get() == loop) return true;
  const auto seq = As<SeqStmts>(statement);
  return seq && std::any_of(seq->stmts_.begin(), seq->stmts_.end(),
                            [&](const StmtPtr& child) { return IsTopLevelLoop(child, loop); });
}

// Expressions inside a qualifying statement can name or calculate operands,
// but they cannot launch an operation hidden from the statement inventory.
class NestedLoopEffect : public IRVisitor {
 public:
  bool found = false;

 protected:
  void VisitExpr_(const CallPtr&) override { found = true; }
  void VisitExpr_(const SubmitPtr&) override { found = true; }
};

bool ContainsOnlyBarriers(const ControlFlowBodyPtr& body) {
  return body->yield_values_.empty() &&
         std::all_of(body->stmts_->stmts_.begin(), body->stmts_->stmts_.end(),
                     [](const auto& stmt) { return IsAllPipeBarrier(GetStatementCall(stmt.get()).first); });
}

const char* CheckLoopBody(const ForStmt& loop) {
  NestedLoopEffect nested;
  for (const auto& yielded : loop.body_->yield_values_) nested.VisitExpr(yielded);
  for (const auto& stmt : loop.body_->stmts_->stmts_) {
    if (const auto branch = As<IfStmt>(stmt)) {
      // Conditional fences may occur between straight-line accesses, but
      // require their own completion proof. Branch-local local-memory effects
      // would require separate paths for every byte, so leave those unresolved.
      if (!ContainsOnlyBarriers(branch->then_body_) ||
          (branch->HasElse() && !ContainsOnlyBarriers(branch->else_body_))) {
        return "non_straight_line_loop";
      }
      nested.VisitExpr(branch->condition_);
      continue;
    }
    const auto assign = As<AssignStmt>(stmt);
    const auto eval = As<EvalStmt>(stmt);
    if (!assign && !eval) return "non_straight_line_loop";
    const auto value = assign ? assign->value_ : eval->expr_;
    const auto call = As<Call>(value);
    if (!call) {
      nested.VisitExpr(value);
      continue;
    }
    // Limit positive claims to the operations for which we have a local
    // footprint or metadata contract. An opaque operation may touch memory
    // even when it has no explicit Vec operand in the IR.
    if (!IsOp(call, "tile.full") && !IsOp(call, "tile.store") && !IsOp(call, "tile.set_validshape") &&
        !IsOp(call, "tile.slice") && !IsOp(call, "tile.reshape") && !IsOp(call, "tile.reinterpret_view") &&
        !IsOp(call, "tile.write") && !IsManualSync(call)) {
      return "unmodelled_loop_effect";
    }
    if (IsOp(call, "tile.write") && assign &&
        (call->args_.empty() || !SameAllocation(assign->var_, AsVarLike(call->args_[0])))) {
      return "unproved_scalar_write_alias";
    }
    for (const auto& arg : call->args_) nested.VisitExpr(arg);
  }
  return nested.found ? "unmodelled_loop_effect" : nullptr;
}

bool ExceedsLoopAccessLimit(const ForStmt& loop) {
  size_t count = 0;
  const auto uses_vec = [](const VarPtr& var) {
    const auto tile = var ? As<TileType>(var->GetType()) : nullptr;
    return tile && tile->memory_space_ == MemorySpace::Vec;
  };
  for (const auto& stmt : loop.body_->stmts_->stmts_) {
    const auto [call, result] = GetStatementCall(stmt.get());
    if (!call) continue;
    bool result_is_write_argument = false;
    for (size_t arg = 0; arg < call->args_.size(); ++arg) {
      const auto var = AsVarLike(call->args_[arg]);
      if (!uses_vec(var)) continue;
      const auto effect = GetArgumentEffect(call, arg);
      count += ArgEffectReads(effect);
      count += ArgEffectWrites(effect);
      if (ArgEffectWrites(effect) && SameAllocation(result, var)) result_is_write_argument = true;
      if (count > kLoopPlacementAccessLimit) return true;
    }
    if (uses_vec(result) && !result_is_write_argument && ++count > kLoopPlacementAccessLimit) return true;
  }
  return false;
}

bool IsInvariantLoopBound(const ExprPtr& expr, const CountedLoop& loop, const AccessCollector& collector,
                          size_t& budget) {
  if (!expr || budget == 0) return false;
  --budget;
  if (As<ConstInt>(expr)) return true;
  if (As<IterArg>(expr)) return false;
  if (const auto var = AsVarLike(expr)) {
    return As<ScalarType>(var->GetType()) && collector.IsInvariantLoopScalar(var.get(), loop);
  }
  if (const auto binary = std::dynamic_pointer_cast<const BinaryExpr>(expr)) {
    return IsInvariantLoopBound(binary->left_, loop, collector, budget) &&
           IsInvariantLoopBound(binary->right_, loop, collector, budget);
  }
  return false;
}

LoopPlacementLoop DescribeLoop(size_t id, const CountedLoop& facts, const AccessCollector& collector) {
  const ForStmt& loop = *facts.statement;
  LoopPlacementLoop result{id,
                           loop.span_.to_string(),
                           loop.loop_var_->name_hint_,
                           PythonPrint(loop.start_),
                           PythonPrint(loop.stop_),
                           PythonPrint(loop.step_),
                           facts.trip_count,
                           {},
                           {},
                           {}};
  size_t budget = kGuardExpressionLimit;
  if (!IsInvariantLoopBound(loop.start_, facts, collector, budget) ||
      !IsInvariantLoopBound(loop.stop_, facts, collector, budget) ||
      !IsInvariantLoopBound(loop.step_, facts, collector, budget) ||
      ConstantValue(loop.step_).value_or(1) <= 0) {
    result.carried_status = "unresolved_successor";
    return result;
  }
  if (facts.trip_count == 0) {
    result.carried_status = "zero_trip";
    return result;
  }
  result.forward_condition = "i is a reachable iteration of this worker";
  if (facts.trip_count == 1) {
    result.carried_status = "single_trip";
    return result;
  }
  // Under i < stop, unsigned subtraction gives the mathematical distance
  // even across INT64_MIN..INT64_MAX. Checking the step against that distance
  // avoids evaluating i + step until a representable successor is known.
  result.carried_condition =
      result.forward_condition + " and i < stop and step > 0 and uint64(step) < uint64(stop) - uint64(i)";
  result.carried_status =
      facts.trip_count ? "proved_same_worker_successor" : "conditional_same_worker_successor";
  return result;
}

void MarkIncomplete(LoopPlacementExplanation& report, const char* reason) {
  report.complete = false;
  if (report.reason.empty()) report.reason = reason;
}

bool ValidateLoopPlacement(const AllocationPlan& plan, const PreparedProblem& prepared,
                           const std::map<size_t, uint64_t>& offsets, LoopPlacementExplanation& report) {
  const auto& problem = prepared.strict_problem;
  if (problem.pools.size() != 1 || problem.pools.front().id != static_cast<dsa::PoolId>(MemorySpace::Vec)) {
    report.reason = "unsupported_allocated_pool";
    return false;
  }
  dsa::DsaSolution solution;
  for (const auto& [interval, base] : offsets) {
    if (interval >= plan.intervals.size()) {
      report.validation_errors.push_back("unknown interval " + std::to_string(interval));
      continue;
    }
    const auto ref = GetTypeMemRef(plan.intervals[interval].variable->GetType());
    if (!ref || !*ref) {
      report.validation_errors.push_back("interval has no allocated base " + std::to_string(interval));
      continue;
    }
    const auto id = prepared.buffer_id_by_base.find((*ref)->base_.get());
    if (id == prepared.buffer_id_by_base.end()) {
      report.validation_errors.push_back("interval has no allocated base " + std::to_string(interval));
      continue;
    }
    if (!solution.offsets.emplace(id->second, base).second) {
      report.validation_errors.push_back("multiple placements name allocated buffer " +
                                         std::to_string(id->second));
    }
  }
  // The validator owns alignment, capacity, reserve, lifetime, hard
  // separations, operation alias constraints and complete solution coverage.
  const auto errors = dsa::ValidateSolution(problem, solution);
  report.validation_errors.insert(report.validation_errors.end(), errors.begin(), errors.end());
  if (!report.validation_errors.empty()) {
    report.validation = "invalid";
    report.reason = "invalid_strict_placement";
    return false;
  }
  report.validation = "valid";
  report.peak_vec_bytes = dsa::EvaluateObjective(problem, solution).peak_by_pool.at(problem.pools.front().id);
  return true;
}

bool CollectPlacementSpans(const AllocationPlan& plan, const std::map<size_t, uint64_t>& offsets,
                           std::vector<ReuseOperandAccess>& records, LoopPlacementBudget& budget,
                           LoopPlacementExplanation& report) {
  for (auto& access : records) {
    const auto found = offsets.find(access.interval);
    if (found == offsets.end()) {
      MarkIncomplete(report, "unplaced_access_root");
      return false;
    }
    const auto base = found->second;
    const auto size = plan.intervals[access.interval].size;
    LoopByteSpans must;
    LoopByteSpans may;
    if (access.physical_footprint) {
      const auto& footprint = *access.physical_footprint;
      const char* reason = footprint.reason.c_str();
      must = TranslateRows(footprint.must, base, size, budget, &reason);
      may = TranslateRows(footprint.may, base, size, budget, &reason);
      if (!must || !may) MarkIncomplete(report, reason);
    } else if (access.effect != "metadata") {
      // An operation with an unproved contract might touch padding or an
      // aliased view. Its allocation size alone cannot provide an upper bound.
      MarkIncomplete(report, "unproved_loop_access_effect");
    }
    if (budget.exhausted) return false;
    report.accesses.push_back({std::move(access), base, std::move(must), std::move(may)});
  }
  return true;
}

void RecordLoopDataFlow(size_t store, const std::vector<size_t>& writes, const AccessRecorder& recorder,
                        const AccessCollector& collector, LoopPlacementBudget& budget,
                        LoopPlacementExplanation& report) {
  const auto& old = recorder.operations[store];
  for (const auto write : writes) {
    if (!budget.Charge()) return;
    const auto& definition = recorder.operations[write];
    if (definition.endpoint.node >= old.endpoint.node ||
        report.accesses[write].operand.interval != report.accesses[store].operand.interval ||
        !IsOp(definition.call, "tile.full") || !report.accesses[write].translated_must ||
        !report.accesses[store].translated_must) {
      continue;
    }
    const DirectionalAccess fill{definition.endpoint, PipeType::V, std::nullopt};
    const DirectionalAccess read{old.endpoint, PipeType::MTE3, std::nullopt};
    if (ConsumesLocalWrite(fill, read, collector)) report.local_data_flow.emplace_back(write, store);
  }
}

bool RecordOverwrites(size_t store, const std::vector<size_t>& writes, const AccessRecorder& recorder,
                      const AccessCollector& collector, LoopPlacementBudget& budget,
                      LoopPlacementExplanation& report) {
  if (!report.loop) return false;
  const auto& loop = *report.loop;
  const auto& read = report.accesses[store];
  const auto& source = recorder.operations[store];
  auto remaining_must = read.translated_must;
  auto remaining_may = read.translated_may;
  for (bool carried : {false, true}) {
    const auto& guard = carried ? loop.carried_condition : loop.forward_condition;
    if (guard.empty()) continue;
    for (const size_t write : writes) {
      const auto& destination = recorder.operations[write];
      if (!carried && destination.endpoint.node <= source.endpoint.node) continue;
      const auto& written = report.accesses[write];
      // Unknown geometry still participates as an intervening may-write.
      // A carried witness itself needs stable geometry at both endpoints.
      if (!carried || (read.translated_must && read.translated_may && written.translated_must &&
                       written.translated_may)) {
        if (report.witnesses.size() == kLoopPlacementWitnessLimit) {
          report.reason = "witness_limit";
          return false;
        }
        if (!budget.Charge()) return false;
        auto raw_must = IntersectLoopRanges(read.translated_must, written.translated_must, budget);
        auto raw_may = IntersectLoopRanges(read.translated_may, written.translated_may, budget);
        auto first_must = IntersectLoopRanges(remaining_must, written.translated_must, budget);
        auto first_may = IntersectLoopRanges(remaining_may, written.translated_may, budget);
        if (budget.exhausted) return false;
        const std::string_view overlap = ClassifyOverlap(raw_must, raw_may);
        const std::string_view first = ClassifyOverlap(first_must, first_may);
        const bool interposed = first == "disjoint" && overlap != "disjoint";
        const DirectionalAccess old{source.endpoint, PipeType::MTE3, std::nullopt};
        const DirectionalAccess next{destination.endpoint, std::nullopt, std::nullopt};
        const auto release = overlap == "disjoint"
                                 ? ReadCompletion{"not_applicable", CompletionState::NotApplicable}
                             : read.operand.issue_pipe != "MTE3"
                                 ? ReadCompletion{"unknown_issuing_pipe", CompletionState::Unknown}
                                 : StoreReadCompletion(old, next, collector, carried);
        const auto* completion = release.reason;
        const bool uncertain = release.state == CompletionState::Unknown;
        const char* reason = interposed ? "earlier_definite_overwrite" : "";
        if (uncertain) MarkIncomplete(report, completion);
        if (overlap == "unresolved" || first == "unresolved") {
          reason = "unknown_byte_bound";
        } else if (uncertain) {
          reason = completion;
        }
        report.witnesses.push_back({store, write, carried ? "carried" : "forward", guard,
                                    std::string(overlap), std::move(raw_must), std::move(raw_may),
                                    std::move(first_must), std::move(first_may),
                                    interposed ? "excluded" : std::string(first), completion, reason});
      }
      // A possible earlier write defeats a guarantee of being first. A
      // definite earlier write removes its own bytes from the possible first
      // set. Neither operation is evidence that the MTE3 read completed.
      remaining_must = SubtractLoopRanges(remaining_must, written.translated_may, true, budget);
      remaining_may = SubtractLoopRanges(remaining_may, written.translated_must, false, budget);
      if (budget.exhausted) return false;
    }
  }
  return true;
}

}  // namespace

std::vector<RecognizedReusePenalty> RecognizeReusePenalties(const FunctionPtr& func,
                                                            const AllocationPlan& allocation_plan,
                                                            const backend::Backend& backend,
                                                            ReuseEnumeration enumeration,
                                                            const ProgramPtr& program) {
  CHECK(!program || (func && program->GetFunction(func->name_) == func))
      << "Caller evidence requires the exact function from the supplied program";
  CallerGmDisjointness caller(program);
  return RecognizeWithCaller(func, allocation_plan, backend, enumeration, caller);
}

std::vector<RecognizedReusePenalty> RecognizeWithCaller(const FunctionPtr& func, const AllocationPlan& allocation_plan,
    const backend::Backend& backend, ReuseEnumeration enumeration, CallerGmDisjointness& caller) {
  if (!func || allocation_plan.intervals.empty()) return {};
  const auto collector = CollectAccesses(func, allocation_plan, backend, nullptr);
  return RecognizeCollected(func, backend, allocation_plan, collector, enumeration, nullptr, caller);
}

ReusePairExplanation ExplainReusePenalties(const FunctionPtr& func, const AllocationPlan& allocation_plan,
                                           const backend::Backend& backend, size_t first_interval,
                                           size_t second_interval, ReuseEnumeration enumeration,
                                           const ProgramPtr& program) {
  CHECK(func && first_interval != second_interval && first_interval < allocation_plan.intervals.size() &&
        second_interval < allocation_plan.intervals.size())
      << "ExplainReusePenalties requires two distinct interval IDs in the supplied allocation plan";
  CHECK(!program || program->GetFunction(func->name_) == func)
      << "Caller evidence requires the exact function from the supplied program";
  ReusePairExplanation result;
  result.target = backend.GetTargetName();
  result.buffer_ir_selected = func->GetAttr<bool>(kAttrBufferIrSelected, false);
  const auto pair = NormalizePair(first_interval, second_interval);
  PairRecorder recorder{pair.first, pair.second, result, func, program};
  const auto collector = CollectAccesses(func, allocation_plan, backend, &recorder.inventory);
  result.production_edges = RecognizeCollected(func, backend, allocation_plan, collector, enumeration, &recorder, recorder.caller_storage);
  return result;
}

LoopPlacementExplanation ExplainLoopPlacement(const FunctionPtr& func,
                                              const std::map<size_t, uint64_t>& offsets,
                                              const backend::Backend& backend) {
  LoopPlacementExplanation report;
  if (!func || !IsInCoreType(func->func_type_)) {
    report.reason = "unsupported_function";
    return report;
  }
  if (offsets.size() > kLoopPlacementRootLimit) {
    report.reason = "vec_root_limit";
    return report;
  }
  BufferIRFunctionScope buffer_scope(func);
  const auto policy = backend.CreateMemoryAllocatorPolicy();
  INTERNAL_CHECK(policy) << "Backend::CreateMemoryAllocatorPolicy() returned null";
  LoopPlacementPreflight preflight(*policy);
  preflight.VisitFunction(func);
  if (preflight.loop_count == 0) {
    report.reason = "no_loop";
  } else if (preflight.loop_count > 1) {
    report.reason = "multiple_loops";
  } else if (preflight.reason) {
    report.reason = preflight.reason;
  } else if (!preflight.loop || preflight.loop->kind_ != ForKind::Sequential ||
             !IsTopLevelLoop(func->body_, preflight.loop)) {
    report.reason = "unknown_loop_scope";
  }
  if (!report.reason.empty()) return report;
  const auto* target = backend.GetExtension<backend::AscendTargetSpec>();
  if (func->GetAttr<bool>(kAttrBufferIrSelected, false) || !target ||
      target->toolchain.pto_target_arch != "a2a3") {
    report.reason = "unsupported_lowering";
    return report;
  }
  const char* body_reason = CheckLoopBody(*preflight.loop);
  if (ExceedsLoopAccessLimit(*preflight.loop)) {
    report.reason = "loop_access_limit";
    return report;
  }

  const auto plan = BuildDsaAllocationPlan(func);
  if (plan.intervals.size() > kLoopPlacementRootLimit) {
    report.reason = "allocation_interval_limit";
    return report;
  }
  std::vector<ReuseOperandAccess> records;
  AccessRecorder recorder(records);
  recorder.loop = preflight.loop;
  const auto collector = CollectAccesses(func, plan, backend, &recorder);
  if (recorder.overflow) {
    report.reason = "loop_access_limit";
  } else if (collector.ExceedsDirectionalControlDepth()) {
    report.reason = "control_depth_limit";
  } else if (collector.HasEarlyExit()) {
    report.reason = "unknown_early_exit";
  }
  if (!report.reason.empty()) return report;
  const auto loop_id = recorder.loop_id;
  if (!loop_id) {
    report.reason = "unknown_loop_scope";
    return report;
  }
  if (collector.BooleanParameters().size() > kBooleanParameterLimit) {
    report.reason = "guard_analysis_limit";
    return report;
  }
  const auto& loop = report.loop.emplace(DescribeLoop(*loop_id, collector.Loops().at(*loop_id), collector));

  const auto reserve = ResolveReserveBufferBases(func, *policy);
  CallerGmDisjointness caller(nullptr);
  const auto penalties = RecognizeCollected(func, backend, plan, collector, ReuseEnumeration::IndexedSweep, nullptr, caller);
  const auto prepared =
      BuildProblem(func, plan, *policy, reserve.reserved_end_by_space, &backend, &penalties);
  if (!ValidateLoopPlacement(plan, prepared, offsets, report)) return report;
  if (body_reason) {
    report.reason = body_reason;
    return report;
  }
  if (loop.carried_status == "unresolved_successor") {
    report.reason = "unresolved_loop_bounds";
    return report;
  }
  report.complete = true;
  if (loop.trip_count == 0) return report;
  LoopPlacementBudget budget;
  if (!CollectPlacementSpans(plan, offsets, records, budget, report)) {
    if (budget.exhausted) report.reason = "segment_comparison_limit";
    report.complete = false;
    return report;
  }
  if (collector.HasUnmodelledSync()) MarkIncomplete(report, "unmodelled_sync");
  if (collector.AllPipeFences().size() > kDirectionalAccessLimit) {
    MarkIncomplete(report, "fence_analysis_limit");
    return report;
  }
  std::vector<size_t> writes;
  for (size_t index = 0; index < report.accesses.size(); ++index) {
    if (recorder.operations[index].endpoint.access_kind == AccessKind::Write &&
        report.accesses[index].operand.effect != "metadata") {
      writes.push_back(index);
    }
  }
  for (size_t index = 0; index < report.accesses.size(); ++index) {
    const auto& operation = recorder.operations[index];
    const auto& access = report.accesses[index];
    if (!IsOp(operation.call, "tile.store") || access.operand.index != 0 ||
        access.operand.position != "argument" || IsEmpty(access.translated_may)) {
      continue;
    }
    RecordLoopDataFlow(index, writes, recorder, collector, budget, report);
    if (budget.exhausted || !RecordOverwrites(index, writes, recorder, collector, budget, report)) {
      report.complete = false;
      if (budget.exhausted) report.reason = "segment_comparison_limit";
      break;
    }
  }
  return report;
}

}  // namespace dsa_adapter
}  // namespace ir
}  // namespace pypto
