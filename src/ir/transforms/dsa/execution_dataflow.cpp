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

#include "execution_dataflow.h"

#include <algorithm>
#include <deque>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"

namespace pypto::ir::dsa_adapter {

ExecutionInput IndexExecution(const FunctionPtr& function, const backend::Backend& backend,
                              const AllocationPlan& plan) {
  ExecutionInput input;
  input.worker = function->func_type_;
  const auto* target = backend.GetExtension<backend::AscendTargetSpec>();
  input.a2a3 = target && target->toolchain.pto_target_arch == "a2a3";
  input.sites = CollectOperationSites(function, backend, &input.control);
  const FootprintAnalysis footprints(backend, function, input.sites, IndexAllocationExtents(plan));
  for (const auto& point : input.control.points) {
    for (const auto& edge : point.successors) input.opaque_edges += edge.kind == ControlEdge::Kind::Opaque;
  }
  for (size_t i = 0; i < input.sites.size(); ++i) {
    const auto& site = input.sites[i];
    input.first.push_back(input.accesses.size());
    input.unlisted_sites += site.effects.may_have_unlisted_effects;
    if (As<Submit>(site.operation)) ++input.submits;
    for (size_t j = 0; j < site.effects.slots.size(); ++j) {
      const auto& slot = site.effects.slots[j];
      for (auto direction : {Direction::Read, Direction::Write}) {
        // With no visit-specific facts a conditional effect can remain unknown.
        // Only a proven empty footprint excludes it from the MAY universe.
        auto access = footprints.Describe(site, slot, direction, {});
        if (access.bytes && access.bytes->empty()) continue;
        input.accesses.push_back({i, j, direction, std::move(access)});
      }
    }
  }
  input.first.push_back(input.accesses.size());
  return input;
}

namespace {
constexpr size_t kPipes = static_cast<size_t>(PipeType::ALL);
constexpr size_t kWordBits = 64;

uint64_t Bit(size_t id) { return uint64_t{1} << (id % kWordBits); }

// Fixed before solving, so a growing input can never enable an extra kill.
struct Handoff {
  std::vector<size_t> released_loads;
  std::optional<PipeType> barrier;
  size_t event = 0;  // Event rows follow the receiver rows. Zero means absent.
  PipeType pipe = PipeType::ALL;
  bool signal = false;
};

bool SameRange(const PhysicalAccess& write, const PhysicalAccess& read) {
  if (!write.bytes || !read.bytes || write.bytes->size() != 1 || read.bytes->size() != 1) return false;
  const auto& a = write.bytes->front();
  const auto& b = read.bytes->front();
  return a.offset == b.offset && a.count == b.count && a.pitch == b.pitch && a.width == b.width;
}

// In automatic mode an A2A3 MTE2 load must finish writing the Vec payload
// before V consumes it. Same SSA value, exact coverage and an unambiguous
// reaching write are all required. No credit for the load's GM read.
void IndexDirect(const ExecutionInput& input, std::vector<Handoff>& actions) {
  std::unordered_map<const Var*, size_t> loads;
  for (size_t i = 0; i < input.sites.size(); ++i) {
    const auto& site = input.sites[i];
    const auto& effects = site.effects;
    // The root sequence is outside cycles and dominates any later root site.
    const bool root = site.path.id == 0 && !effects.may_have_unlisted_effects;
    if (root && effects.pipe == PipeType::V) {
      for (size_t a = input.first[i]; a < input.first[i + 1]; ++a) {
        const auto& access = input.accesses[a];
        const auto& slot = effects.slots[access.slot];
        if (access.direction != Direction::Read || slot.read.kind != Effect::Always ||
            slot.role != Role::Payload || !slot.binding)
          continue;
        const auto found = loads.find(access.physical.storage.base.get());
        if (found == loads.end()) continue;
        const auto& load = input.accesses[found->second];
        if (input.sites[load.site].result == slot.binding && SameRange(load.physical, access.physical)) {
          actions[i].released_loads.push_back(found->second);
        }
      }
    }
    // Even possible writes on a branch invalidate the earlier proof.
    if (effects.may_have_unlisted_effects) loads.clear();
    for (size_t a = input.first[i]; a < input.first[i + 1]; ++a) {
      const auto& access = input.accesses[a];
      const auto& storage = access.physical.storage;
      if (access.direction != Direction::Write || (storage.space && storage.space != MemorySpace::Vec))
        continue;
      if (!storage.base) {
        loads.clear();
        continue;
      }
      loads.erase(storage.base.get());
      if (root && storage.space == MemorySpace::Vec && effects.pipe == PipeType::MTE2 &&
          effects.slots[access.slot].is_result && IsOp(As<Call>(site.operation), "tile.load")) {
        loads.emplace(storage.base.get(), a);
      }
    }
  }
}

std::optional<PipeType> Barrier(const CallPtr& call, bool a2a3) {
  if (IsOp(call, "system.bar_all")) return PipeType::ALL;
  if (IsOp(call, "system.bar_mte1")) return PipeType::MTE1;
  if (IsOp(call, "system.bar_mte2")) return PipeType::MTE2;
  if (IsOp(call, "system.bar_mte3")) return PipeType::MTE3;
  if (IsOp(call, "system.bar_m")) return PipeType::M;
  if (IsOp(call, "system.bar_fix")) return PipeType::FIX;
  // PTOAS can erase A5 vector barriers. Scalar barriers give no credit.
  if (a2a3 && IsOp(call, "system.bar_v")) return PipeType::V;
  return std::nullopt;
}

size_t IndexHandoffs(const ExecutionInput& input, Baseline baseline, std::vector<Handoff>& actions) {
  if (baseline == Baseline::Issues || input.opaque_edges || input.submits) return kPipes;
  using Key = std::tuple<int, int, int>;
  std::map<Key, std::vector<size_t>> flags;
  std::set<std::pair<int, int>> ambiguous;
  bool legacy_flags = false;
  const bool single = input.worker == FunctionType::AIV || input.worker == FunctionType::AIC;
  for (size_t i = 0; i < input.sites.size(); ++i) {
    const auto& site = input.sites[i];
    if (site.effects.ordering != Ordering::Explicit) continue;
    const auto call = As<Call>(site.operation);
    const bool scoped =
        single && (!call->HasKwarg("core_type") || call->GetKwarg<std::string>("core_type") ==
                                                       (input.worker == FunctionType::AIV ? "aiv" : "aic"));
    if (!IsOp(call, "system.set_flag") && !IsOp(call, "system.wait_flag")) {
      legacy_flags |= IsOp(call, "system.sync_src") || IsOp(call, "system.sync_dst");
      if (scoped && baseline == Baseline::Synchronized) actions[i].barrier = Barrier(call, input.a2a3);
      continue;
    }
    const int src = call->GetKwarg<int>("src_pipe");
    const int dst = call->GetKwarg<int>("dst_pipe");
    if (!scoped || !call->args_.empty() || site.path.in_loop) {
      ambiguous.emplace(src, dst);
      continue;
    }
    flags[{src, dst, call->GetKwarg<int>("event_id")}].push_back(i);
  }
  // Explicit flags can switch off PTOAS automatic synchronization.
  if (legacy_flags) return kPipes;
  if (flags.empty() && ambiguous.empty() && input.a2a3) IndexDirect(input, actions);
  size_t rows = kPipes;
  // Unlisted operations can consume or overwrite a hardware event slot.
  // Without an alias proof no saved signal in the function is trustworthy.
  if (baseline != Baseline::Synchronized || input.unlisted_sites) return rows;
  for (const auto& [key, sites] : flags) {
    const auto [src, dst, id] = key;
    // One static signal and one consuming wait per key. A bypass carries
    // universe into the join, cancelling any credit on the missing path.
    if (ambiguous.count({src, dst}) || sites.size() != 2 ||
        !IsOp(As<Call>(input.sites[sites[0]].operation), "system.set_flag") ||
        !IsOp(As<Call>(input.sites[sites[1]].operation), "system.wait_flag"))
      continue;
    auto& set = actions[sites[0]];
    auto& wait = actions[sites[1]];
    set.event = wait.event = rows++;
    set.pipe = static_cast<PipeType>(src);
    set.signal = true;
    wait.pipe = static_cast<PipeType>(dst);
  }
  return rows;
}

// Reachability is separate from pending work. In particular a zero-effect
// prefix must still propagate to the first real operation.
struct PointState {
  bool reached = false;
  bool queued = false;
  std::vector<uint64_t> rows;

  bool Join(const std::vector<uint64_t>& incoming) {
    if (!reached) {
      rows = incoming;
      reached = true;
      return true;
    }
    bool changed = false;
    for (size_t i = 0; i < rows.size(); ++i) {
      const auto merged = rows[i] | incoming[i];
      changed |= merged != rows[i];
      rows[i] = merged;
    }
    return changed;
  }
};
}  // namespace

bool PendingView::Contains(std::optional<PipeType> receiver, size_t access) const {
  auto pending = [&](size_t pipe) { return rows[pipe * words + access / kWordBits] & Bit(access); };
  if (receiver && *receiver != PipeType::ALL) return pending(*receiver);
  for (size_t pipe = 0; pipe < kPipes; ++pipe) {
    if (pending(pipe)) return true;
  }
  return false;
}

// Dense state costs O(points * rows * words). Each point gains at most
// rows * accesses bits after first arrival. This intentionally bounded
// experiment runs only on demand, outside the compilation pipeline.
AnalysisStats AnalyzeExecution(const ExecutionInput& input, const Observe& observe, Baseline baseline,
                               size_t budget_bytes) {
  AnalysisStats stats;
  const auto& points = input.control.points;
  const size_t words = (input.accesses.size() + kWordBits - 1) / kWordBits;
  std::vector<Handoff> actions(input.sites.size());
  const size_t rows = IndexHandoffs(input, baseline, actions);
  // Check before multiplying. Reserve one scratch state for transfer/replay.
  if (words > budget_bytes / sizeof(uint64_t) / (points.size() + 2) / rows) {
    stats.over_budget = true;
    return stats;
  }
  std::vector<PointState> states(points.size());
  std::vector<uint64_t> out(rows * words);
  const size_t state_bytes = out.size() * sizeof(uint64_t);
  std::vector<uint64_t> owned(kPipes * words);
  stats.state_bytes = state_bytes + owned.size() * sizeof(uint64_t);
  for (size_t a = 0; a < input.accesses.size(); ++a) {
    const auto& effects = input.sites[input.accesses[a].site].effects;
    if (effects.pipe && *effects.pipe != PipeType::ALL && !effects.may_have_unlisted_effects) {
      owned[*effects.pipe * words + a / kWordBits] |= Bit(a);
    }
  }

  auto apply = [&](size_t site) {
    const auto& action = actions[site];
    for (size_t a : action.released_loads) out[PipeType::V * words + a / kWordBits] &= ~Bit(a);
    if (action.barrier == PipeType::ALL) {
      // Unlisted, asynchronous and unknown-pipe work has no drain proof.
      for (size_t w = 0; w < words; ++w) {
        uint64_t covered = 0;
        for (size_t p = 0; p < kPipes; ++p) covered |= owned[p * words + w];
        for (size_t p = 0; p < kPipes; ++p) out[p * words + w] &= ~covered;
      }
    } else if (action.barrier) {
      const size_t offset = *action.barrier * words;
      for (size_t w = offset; w < offset + words; ++w) out[w] &= ~owned[w];
    } else if (action.event) {
      // Event rows hold possible survivors. A signal transports prior
      // waits as well as draining the source. GEN updates every snapshot,
      // so later work (even another visit to the same ID) survives.
      for (size_t w = 0; w < words; ++w) {
        auto& saved = out[action.event * words + w];
        const size_t index = action.pipe * words + w;
        if (action.signal) {
          saved = out[index] & ~owned[index];
        } else {
          out[index] &= saved;
          saved = ~uint64_t{0};
        }
      }
    }
  };
  std::deque<size_t> work;
  auto propagate = [&](size_t target) {
    auto& state = states[target];
    if (!state.reached) stats.state_bytes += state_bytes;
    if (!state.Join(out)) return;
    ++stats.updates;
    if (!state.queued) {
      state.queued = true;
      work.push_back(target);
    }
  };

  std::fill(out.begin() + kPipes * words, out.end(), ~uint64_t{0});
  propagate(0);
  while (!work.empty()) {
    const size_t id = work.front();
    work.pop_front();
    states[id].queued = false;
    out = states[id].rows;
    const auto& point = points[id];
    if (point.site) {
      const size_t site = *point.site;
      apply(site);
      for (size_t a = input.first[site]; a < input.first[site + 1]; ++a) {
        for (size_t r = 0; r < rows; ++r) out[r * words + a / kWordBits] |= Bit(a);
      }
    }
    for (const auto& edge : point.successors) {
      ++stats.merges;
      propagate(edge.target);
    }
  }

  // Observation never changes the lattice or counts intermediate visits.
  for (size_t i = 0; i < points.size(); ++i) {
    if (!states[i].reached || !points[i].site) continue;
    ++stats.reachable_sites;
    const size_t site = *points[i].site;
    const auto& action = actions[site];
    stats.direct += !action.released_loads.empty();
    stats.barriers += action.barrier.has_value();
    stats.waits += action.event && !action.signal;
    stats.unsupported_ordering +=
        input.sites[site].effects.ordering == Ordering::Explicit && !action.event && !action.barrier;
    out = states[i].rows;
    apply(site);
    observe(site, {out.data(), words});
  }
  return stats;
}

}  // namespace pypto::ir::dsa_adapter
