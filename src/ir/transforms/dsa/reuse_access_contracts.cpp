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

#include "reuse_access_contracts.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <set>
#include <string_view>
#include <utility>
#include <vector>

#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/type.h"
#include "reuse_access_facts.h"
#include "reuse_execution_order.h"

namespace pypto::ir::dsa_adapter::reuse_access {

const char* ResourceName(AccessResource resource) {
  constexpr std::array<const char*, kResourceCount> names = {
      "inbound_dma", "outbound_dma", "l0_to_external", "l1_to_l0",       "l0_to_l1",       "ub_to_l1",
      "l1_to_ub",    "ub_to_l0",     "l0_to_ub",       "vector_compute", "matrix_compute", "scalar_access"};
  return names[ResourceIndex(resource)];
}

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

namespace {
std::optional<MemorySpace> GetMemorySpace(const TypePtr& type) {
  if (!type) return std::nullopt;
  const auto shaped = As<ShapedType>(type);
  return shaped ? shaped->GetMemorySpace() : std::nullopt;
}

}  // namespace

std::optional<MemorySpace> GetMemorySpace(const VarPtr& var) {
  return var ? GetMemorySpace(var->GetType()) : std::nullopt;
}

namespace {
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

}  // namespace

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

namespace {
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

}  // namespace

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

}  // namespace pypto::ir::dsa_adapter::reuse_access
