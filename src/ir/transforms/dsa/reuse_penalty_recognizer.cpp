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
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/ir/transforms/dsa/operation_effects.h"

namespace pypto {
namespace ir {
namespace dsa_adapter {
namespace {

// Complexity is O(N log N + E), where N is IR/allocation input size and E is
// the number of cross-pipe candidate relations examined. Access collection
// and summary construction are linear. Structured control paths receive
// constant-size IDs during traversal, so sorting lifetimes and path-bucket
// maintenance cost O(N log N). Candidate enumeration visits only
// lifetime-compatible allocations in a different backend pipe bucket. E can be
// quadratic in the number of reusable allocations. This output-sensitive
// exception is inherent in the opt-in explicit pairwise DSA-RP model: a kernel
// can genuinely produce Theta(B^2) penalty edges for B buffers. No access-pair
// antichain or per-pair dependency walk is performed beyond materializing those
// relations.

enum class AccessKind : uint8_t {
  Read,
  Write,
};

constexpr size_t kResourceCount = static_cast<size_t>(PipeType::ALL) + 1;

size_t ResourceIndex(PipeType resource) { return static_cast<size_t>(resource); }

struct AccessEndpoint {
  size_t global_order = 0;
  PipeType resource = PipeType::S;
  AccessKind access_kind = AccessKind::Read;
  StructuredPath path;
  bool full_allocation = false;
};

struct AllocationAccessSummary {
  std::vector<AccessEndpoint> accesses;
  bool has_unknown_access = false;
};

struct CompactAccessSummary {
  StructuredPath path;
  AccessEndpoint initial_write;
  std::array<std::optional<AccessEndpoint>, kResourceCount> terminal_by_resource;
};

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

std::optional<MemorySpace> GetMemorySpace(const TypePtr& type) {
  if (!type) return std::nullopt;
  const auto shaped = As<ShapedType>(type);
  return shaped ? shaped->GetMemorySpace() : std::nullopt;
}

std::optional<MemorySpace> GetMemorySpace(const VarPtr& var) {
  return var ? GetMemorySpace(var->GetType()) : std::nullopt;
}

bool SameAllocation(const VarPtr& first, const VarPtr& second) {
  const auto first_tile = first ? As<TileType>(first->GetType()) : nullptr;
  const auto second_tile = second ? As<TileType>(second->GetType()) : nullptr;
  if (!first_tile || !second_tile || !first_tile->memref_ || !second_tile->memref_) return false;
  return GetDefinedMemRef(first_tile)->base_.get() == GetDefinedMemRef(second_tile)->base_.get();
}

class AccessCollector {
 public:
  AccessCollector(const AllocationPlan& plan, std::unordered_map<const Var*, size_t> interval_by_base)
      : plan_(plan), interval_by_base_(std::move(interval_by_base)), summaries_(plan.intervals.size()) {}

  const std::vector<AllocationAccessSummary>& Summaries() const { return summaries_; }

  void Collect(const std::vector<OperationSite>& sites) {
    for (const auto& site : sites) RecordCall(site);
  }

 private:
  std::optional<size_t> FindInterval(const VarPtr& var) const {
    if (!var) return std::nullopt;
    const auto tile = As<TileType>(var->GetType());
    if (!tile || !tile->memref_) return std::nullopt;
    const MemRefPtr memref = GetDefinedMemRef(tile);
    const auto found = interval_by_base_.find(memref->base_.get());
    return found == interval_by_base_.end() ? std::nullopt : std::optional<size_t>(found->second);
  }

  bool IsFullAllocationAccess(const VarPtr& var, size_t interval) const {
    const auto tile = As<TileType>(var->GetType());
    if (!tile || !tile->memref_) return false;
    const MemRefPtr memref = GetDefinedMemRef(tile);
    const auto offset = As<ConstInt>(memref->byte_offset_);
    return offset && offset->value_ == 0 &&
           memref->size_ == static_cast<uint64_t>(plan_.intervals[interval].size) &&
           AreExprVectorsEqual(GetValidShape(tile), tile->shape_);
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

  static bool IsProvablyWholeAssemble(const CallPtr& call, const VarPtr& result_var) {
    if (!IsOp(call, "tile.assemble") || call->args_.size() != 3 || !result_var) return false;

    const VarPtr target_var = AsVarLike(call->args_[0]);
    const VarPtr source_var = AsVarLike(call->args_[1]);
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

  static bool IsProvablyBoundScaleExtract(const CallPtr& call, const VarPtr& result) {
    if (!IsOp(call, "tile.extract_into") || call->args_.size() != 4 || !result) {
      return false;
    }
    const auto dst_var = AsVarLike(call->args_[0]);
    const auto dst = dst_var ? As<TileType>(dst_var->GetType()) : nullptr;
    // The pre-existing MX path writes an address-bound scale handle and
    // returns that storage. A general caller-owned L0 window is not evidence
    // of a whole-allocation transfer, so do not promote it.
    return dst &&
           (dst->memory_space_ == MemorySpace::LeftScale || dst->memory_space_ == MemorySpace::RightScale) &&
           SameAllocation(dst_var, result);
  }

  void RecordAccess(size_t interval, AccessEndpoint endpoint, const VarPtr& var) {
    const auto memory_space = GetMemorySpace(var);
    if (!memory_space) {
      summaries_[interval].has_unknown_access = true;
      return;
    }
    endpoint.full_allocation = IsFullAllocationAccess(var, interval);
    summaries_[interval].accesses.push_back(endpoint);
  }

  void RecordCall(const OperationSite& site) {
    const auto& effects = site.effects;
    if (effects.evidence == ExecutionMemoryAccessEvidence::NoAccess) return;
    const auto call = As<Call>(site.operation);

    // These are whole-window proofs for the existing pair model. They do
    // not change the operation's data effects or establish a general
    // transfer contract for a partial view.
    const auto* entry = call ? LookupOpEntry(call->op_) : nullptr;
    const bool whole_assemble = entry && IsProvablyWholeAssemble(call, site.result);
    const bool known = effects.evidence == ExecutionMemoryAccessEvidence::Functional ||
                       (entry && (whole_assemble || IsProvablyWholeStore(call) ||
                                  IsProvablyBoundScaleExtract(call, site.result)));
    for (const auto& slot : effects.slots) {
      const auto interval = FindInterval(slot.binding);
      if (!interval) continue;
      if (!known || !effects.pipe) {
        summaries_[*interval].has_unknown_access = true;
        continue;
      }

      // The argument owns the update. A mismatched allocation cannot
      // safely inherit the argument's access summary.
      if (slot.aliased_argument) {
        const auto operand = AsVarLike(call->args_[*slot.aliased_argument]);
        if (!SameAllocation(operand, slot.binding)) summaries_[*interval].has_unknown_access = true;
        continue;
      }
      const bool overwrite = whole_assemble && slot.index == 0;
      if ((!overwrite && slot.read.kind == Effect::Unknown) || slot.write.kind == Effect::Unknown) {
        summaries_[*interval].has_unknown_access = true;
        continue;
      }
      // The whole-pair sweep cannot evaluate runtime conditions. Keep a
      // guarded direction as a possible access on every visit.
      const bool write = slot.write.kind != Effect::Never;
      // An initializing MAD can omit the accumulator read while writing
      // only the product-shaped view of a wider accumulator. Preserve the
      // declared ReadWrite update in this sweep so the full accumulator
      // descriptor alone cannot establish a fresh whole-allocation write.
      const bool declared_update = !slot.is_result && write && slot.read.kind == Effect::Never &&
                                   entry->GetOutputReusesInputArg() == slot.index &&
                                   entry->GetArgEffect(slot.index, call->kwargs_) == ArgEffect::ReadWrite;
      const bool read = !overwrite && (slot.read.kind != Effect::Never || declared_update);
      if (read) {
        RecordAccess(*interval, {site.global_order, *effects.pipe, AccessKind::Read, site.path},
                     slot.binding);
      }
      if (write) {
        RecordAccess(*interval, {site.global_order, *effects.pipe, AccessKind::Write, site.path},
                     slot.binding);
      }
    }
  }

  const AllocationPlan& plan_;
  std::unordered_map<const Var*, size_t> interval_by_base_;
  std::vector<AllocationAccessSummary> summaries_;
};

std::optional<CompactAccessSummary> CompactSummary(const AllocationAccessSummary& summary) {
  if (summary.has_unknown_access || summary.accesses.empty()) return std::nullopt;

  const StructuredPath& path = summary.accesses.front().path;
  if (std::any_of(summary.accesses.begin(), summary.accesses.end(), [&](const AccessEndpoint& endpoint) {
        return endpoint.path != path || !endpoint.full_allocation;
      })) {
    return std::nullopt;
  }

  const auto earliest = std::min_element(summary.accesses.begin(), summary.accesses.end(),
                                         [](const AccessEndpoint& lhs, const AccessEndpoint& rhs) {
                                           return lhs.global_order < rhs.global_order;
                                         });
  INTERNAL_CHECK(earliest != summary.accesses.end()) << "Non-empty access summary has no first access";
  const size_t earliest_order = earliest->global_order;
  std::optional<AccessEndpoint> initial_write;
  for (const AccessEndpoint& endpoint : summary.accesses) {
    if (endpoint.global_order != earliest_order) continue;
    if (endpoint.access_kind != AccessKind::Write) return std::nullopt;
    if (initial_write && initial_write->resource != endpoint.resource) return std::nullopt;
    initial_write = endpoint;
  }
  if (!initial_write) return std::nullopt;

  CompactAccessSummary compact;
  compact.path = path;
  compact.initial_write = *initial_write;
  for (const AccessEndpoint& endpoint : summary.accesses) {
    std::optional<AccessEndpoint>& terminal = compact.terminal_by_resource[ResourceIndex(endpoint.resource)];
    if (!terminal || terminal->global_order < endpoint.global_order ||
        (terminal->global_order == endpoint.global_order && terminal->access_kind == AccessKind::Read &&
         endpoint.access_kind == AccessKind::Write)) {
      terminal = endpoint;
    }
  }
  return compact;
}

struct ResourceBuckets {
  std::array<std::vector<size_t>, kResourceCount> terminal;
  std::array<std::vector<size_t>, kResourceCount> initial;
};

}  // namespace

std::vector<RecognizedReusePenalty> RecognizeReusePenalties(
    const FunctionPtr& func, const AllocationPlan& allocation_plan, const backend::Backend& backend,
    std::vector<std::pair<size_t, size_t>>* pipeline_hazards) {
  if (pipeline_hazards) pipeline_hazards->clear();
  if (!func || allocation_plan.intervals.empty()) return {};

  const auto sites = CollectOperationSites(func, backend);
  std::unordered_map<const Var*, size_t> interval_by_base;
  for (size_t index = 0; index < allocation_plan.intervals.size(); ++index) {
    const auto tile = As<TileType>(allocation_plan.intervals[index].variable->GetType());
    if (!tile || !tile->memref_) continue;
    interval_by_base.emplace(GetDefinedMemRef(tile)->base_.get(), index);
  }

  AccessCollector collector(allocation_plan, std::move(interval_by_base));
  collector.Collect(sites);

  std::vector<std::optional<CompactAccessSummary>> compact_summaries;
  compact_summaries.reserve(collector.Summaries().size());
  for (const AllocationAccessSummary& summary : collector.Summaries()) {
    compact_summaries.push_back(CompactSummary(summary));
  }

  std::unordered_map<PairKey, bool, PairKeyHash> separated;
  separated.reserve(allocation_plan.separations.size());
  for (const AllocationSeparation& separation : allocation_plan.separations) {
    separated.emplace(NormalizePair(separation.first, separation.second), separation.IsPipelineOnly());
  }

  std::vector<RecognizedReusePenalty> penalties;
  std::unordered_set<PairKey, PairKeyHash> recognized;
  auto emit = [&](size_t first, size_t second) {
    if (first == second) return;
    const PairKey pair = NormalizePair(first, second);
    const auto hard = separated.find(pair);
    if (hard != separated.end()) {
      if (pipeline_hazards && hard->second && recognized.insert(pair).second) {
        pipeline_hazards->emplace_back(pair.first, pair.second);
      }
      return;
    }
    if (!recognized.insert(pair).second) return;
    penalties.push_back({pair.first, pair.second, 1});
  };

  std::map<MemorySpace, std::vector<size_t>> intervals_by_space;
  for (size_t index = 0; index < allocation_plan.intervals.size(); ++index) {
    intervals_by_space[allocation_plan.intervals[index].memory_space].push_back(index);
  }

  for (auto& [space, indices] : intervals_by_space) {
    static_cast<void>(space);
    std::vector<size_t> by_definition = indices;
    std::vector<size_t> by_end = std::move(indices);
    const auto def_key = [&](size_t index) {
      return std::pair{allocation_plan.intervals[index].def_point, index};
    };
    const auto end_key = [&](size_t index) {
      return std::pair{allocation_plan.intervals[index].last_use_point, index};
    };
    std::sort(by_definition.begin(), by_definition.end(),
              [&](size_t lhs, size_t rhs) { return def_key(lhs) < def_key(rhs); });
    std::sort(by_end.begin(), by_end.end(),
              [&](size_t lhs, size_t rhs) { return end_key(lhs) < end_key(rhs); });

    size_t end_cursor = 0;
    std::map<StructuredPath, ResourceBuckets> buckets_by_path;
    for (size_t current : by_definition) {
      const int current_definition = allocation_plan.intervals[current].def_point;
      while (end_cursor < by_end.size() &&
             allocation_plan.intervals[by_end[end_cursor]].last_use_point <= current_definition) {
        const size_t reusable = by_end[end_cursor++];
        if (!compact_summaries[reusable]) continue;
        const CompactAccessSummary& summary = *compact_summaries[reusable];
        ResourceBuckets& buckets = buckets_by_path[summary.path];
        buckets.initial[ResourceIndex(summary.initial_write.resource)].push_back(reusable);
        for (size_t resource = 0; resource < kResourceCount; ++resource) {
          if (summary.terminal_by_resource[resource]) buckets.terminal[resource].push_back(reusable);
        }
      }

      if (!compact_summaries[current]) continue;
      const CompactAccessSummary& current_summary = *compact_summaries[current];
      const auto path_buckets = buckets_by_path.find(current_summary.path);
      if (path_buckets == buckets_by_path.end()) continue;
      const ResourceBuckets& buckets = path_buckets->second;

      const size_t initial_resource = ResourceIndex(current_summary.initial_write.resource);
      for (size_t terminal_resource = 0; terminal_resource < kResourceCount; ++terminal_resource) {
        if (terminal_resource == initial_resource) continue;
        for (size_t prior : buckets.terminal[terminal_resource]) {
          if (prior == current || !compact_summaries[prior]) continue;
          const AccessEndpoint& terminal = *compact_summaries[prior]->terminal_by_resource[terminal_resource];
          if (terminal.global_order <= current_summary.initial_write.global_order) emit(prior, current);
        }
      }

      // A later value in iteration k can hand storage back to an earlier value
      // in iteration k+1. Exact structured-path equality is a conservative,
      // deterministic proof that both endpoints cross the same loop backedge.
      if (!current_summary.path.in_loop) continue;
      for (size_t terminal_resource = 0; terminal_resource < kResourceCount; ++terminal_resource) {
        const std::optional<AccessEndpoint>& terminal =
            current_summary.terminal_by_resource[terminal_resource];
        if (!terminal) continue;
        for (size_t prior_initial_resource = 0; prior_initial_resource < kResourceCount;
             ++prior_initial_resource) {
          if (terminal_resource == prior_initial_resource) continue;
          for (size_t prior : buckets.initial[prior_initial_resource]) {
            if (prior == current || !compact_summaries[prior]) continue;
            const AccessEndpoint& initial = compact_summaries[prior]->initial_write;
            if (terminal->global_order > initial.global_order) emit(prior, current);
          }
        }
      }
    }
  }
  return penalties;
}

}  // namespace dsa_adapter
}  // namespace ir
}  // namespace pypto
