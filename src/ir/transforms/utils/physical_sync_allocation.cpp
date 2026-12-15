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

#include "src/ir/transforms/utils/physical_sync_allocation.h"

#include <algorithm>
#include <array>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/core/logging.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/sync/isa_macro_resources.h"
#include "pypto/sync/resource_catalog.h"
#include "src/ir/transforms/utils/closed_prefix_sync.h"
#include "src/ir/transforms/utils/physical_sync_plan.h"
#include "src/ir/transforms/utils/scoped_sync_palette.h"
#include "src/ir/transforms/utils/scoped_token_families.h"
#include "src/ir/transforms/utils/sync_family_matching.h"
#include "src/ir/transforms/utils/sync_footprint_resolver.h"
#include "src/ir/transforms/utils/sync_gm_invocation.h"
#include "src/ir/transforms/utils/sync_placement.h"

namespace pypto::ir::sync {
namespace {
using Direction = SyncDirection;
using Family = PhysicalSyncFamily;
Occurrence Endpoint(const Family& family, int64_t ordinal, SyncEndpointKind endpoint) {
  const auto occurrence =
      DecodeSyncFamilyEndpoint(family, ordinal, endpoint, SyncEmptyAxes::ContiguousVisits);
  CHECK(occurrence) << "Direct family record has incompatible coordinates";
  return *occurrence;
}
Occurrence Source(const Family& f, int64_t ordinal) { return Endpoint(f, ordinal, SyncEndpointKind::Source); }
Occurrence Target(const Family& f, int64_t ordinal) { return Endpoint(f, ordinal, SyncEndpointKind::Target); }

// Resource binding uses the same selected implementation as access import.
// Each distinct immutable call is resolved once, including continuation arms;
// do not deduplicate by macro alone because overload/core claims can differ.
void ReserveNativeClaims(const backend::BufferSyncImplementation& implementation,
                         SyncNativeReservations& claimed) {
  for (const auto& claim : implementation.Claims())
    for (auto id : claim.ids) claimed[{claim.pool.src, claim.pool.dst}].insert(static_cast<int>(id));
}
const backend::Backend& AllocationBackend(const std::string& target) {
  const auto* selected = backend::FindBackendForPtoTarget(target);
  CHECK(selected) << "Unavailable synchronization resource catalog: " << target;
  return *selected;
}

const backend::Backend& AllocationBackend(const CompactSyncInput& input, const std::string& target) {
  CHECK(input.hardware_target == target) << "Synchronization hardware contract differs from lowering target";
  return AllocationBackend(target);
}

std::map<Direction, std::set<int>> NativeClaims(const CompactSyncInput& a, const std::string& target) {
  const auto& selected = AllocationBackend(a, target);
  backend::RequireLocalSyncExecutionContract(selected);
  std::map<Direction, std::set<int>> claimed;
  std::set<const Call*> checked;
  for (const auto& segment : a.segments) {
    if (!segment.count) continue;
    for (const auto& site : segment.sites) {
      for (const auto& call : {site.original, site.continuation}) {
        if (!call || !checked.insert(call.get()).second) continue;
        const auto implementation =
            backend::SelectBufferSyncImplementation(call, a.owner->func_type_, selected);
        CHECK_SPAN(!implementation.RequiresReadOnlyGM(), call->span_)
            << "Cached Buffer GM scalar read requires invocation-wide read-only alias evidence";
        INTERNAL_CHECK(implementation.Pipe() == site.pipe) << "Native binding differs from imported pipe";
        ReserveNativeClaims(implementation, claimed);
      }
    }
  }
  return claimed;
}

struct LaneColorAttempt {
  bool accepted;
  std::vector<int> colors;
  size_t at = 0, required = 0;
  std::vector<size_t> release{};
};
using PhaseNeighbors = std::vector<std::vector<size_t>>;

LaneColorAttempt TryColorOrderedSyncLanes(size_t count,
                                          const std::function<bool(size_t, size_t)>& wait_before,
                                          const std::function<bool(size_t, size_t)>& reusable,
                                          const std::vector<int>& eligible);

// Optimize only within the incumbent directional palette. Each lane represents
// a matched publication/consumption family residue, so changing its color never
// changes one endpoint without the other. The release index is the first later
// publication proved to follow consumption of the entire lane.
class StableLaneColors {
 public:
  StableLaneColors(const PhaseNeighbors& neighbors, const std::vector<size_t>& release,
                   std::vector<int> incumbent)
      : neighbors_(neighbors), release_(release), colors_(std::move(incumbent)) {
    for (size_t lane = 0; lane < colors_.size(); ++lane) {
      banks_[colors_[lane]].insert(lane);
    }
  }

  std::vector<int> Prefer(const std::vector<size_t>& preference_order, const std::vector<int>& incumbent,
                          const std::function<bool(size_t, size_t)>& reusable) {
    for (size_t lane : preference_order) {
      for (size_t neighbor : neighbors_[lane]) {
        const int desired = colors_[neighbor];
        if (desired != colors_[lane] && TryPrefer(lane, desired)) {
          break;
        }
      }
    }
    LOG_DEBUG << "Stable directional event colors: single moves=" << moves_ << ", swaps=" << swaps_
              << ", lifetime conflicts=" << conflicts_;
    // Replay each bank chain with the owner's actual order query after any
    // change. Adjacent lanes suffice by transitivity, and each lane's internal
    // reuse proof continues to apply because its occurrence map is fixed.
    if (moves_ || swaps_) {
      for (const auto& bank : banks_) {
        const auto& lanes = bank.second;
        for (auto prev = lanes.begin(), lane = std::next(prev); lane != lanes.end(); ++prev, ++lane) {
          if (!reusable(*prev, *lane)) {
            LOG_DEBUG << "Stable directional event colors declined during reuse replay";
            return incumbent;
          }
        }
      }
    }
    return std::move(colors_);
  }

 private:
  const PhaseNeighbors& neighbors_;
  const std::vector<size_t>& release_;
  std::vector<int> colors_;
  std::map<int, std::set<size_t>> banks_;
  size_t moves_ = 0, swaps_ = 0, conflicts_ = 0;

  // At most one predecessor can overlap. Check at most two successors to
  // distinguish a single removable blocker from a wider interference set.
  std::array<size_t, 2> Conflicts(const std::set<size_t>& bank, size_t lane) const {
    const size_t none = colors_.size();
    std::array<size_t, 2> result{none, none};
    size_t count = 0;
    auto next = bank.lower_bound(lane);
    if (next != bank.begin() && release_[*std::prev(next)] > lane) {
      result[count++] = *std::prev(next);
    }
    while (next != bank.end() && *next < release_[lane] && count < result.size()) {
      result[count++] = *next++;
    }
    return result;
  }

  int Gain(size_t lane, int color, size_t other) const {
    int gain = 0;
    for (size_t neighbor : neighbors_[lane]) {
      // Swapping the two ends of the same edge leaves that edge unequal.
      if (neighbor != other) {
        gain += (colors_[neighbor] == color) - (colors_[neighbor] == colors_[lane]);
      }
    }
    return gain;
  }

  bool TryPrefer(size_t lane, int desired) {
    const int old = colors_[lane];
    const size_t none = colors_.size();
    auto& from = banks_.at(old);
    auto& to = banks_.at(desired);
    const auto [blocker, second] = Conflicts(to, lane);
    if (blocker == none) {
      // Keep the same externally visible set of directional bank claims.
      if (from.size() == 1 || Gain(lane, desired, none) <= 0) {
        return false;
      }
      from.erase(lane);
      to.insert(lane);
      colors_[lane] = desired;
      ++moves_;
      return true;
    }
    ++conflicts_;
    if (second != none || Gain(lane, desired, blocker) + Gain(blocker, old, lane) <= 0) {
      return false;
    }
    from.erase(lane);
    if (Conflicts(from, blocker)[0] != none) {
      from.insert(lane);
      return false;
    }
    to.erase(blocker);
    to.insert(lane);
    from.insert(blocker);
    colors_[lane] = desired;
    colors_[blocker] = old;
    ++swaps_;
    return true;
  }
};

std::string ColorRefusal(SyncDirection direction, const LaneColorAttempt& attempt, size_t eligible,
                         bool finite_minimum) {
  std::ostringstream out;
  out << (finite_minimum ? "Fixed-plan scarcity" : "Allocation unproved by whole-span reservation")
      << ": direction=" << PipeTypeToString(direction.first) << "->" << PipeTypeToString(direction.second)
      << " overlap_at_publication=" << attempt.at << " required_at_least=" << attempt.required
      << " eligible=" << eligible;
  return out.str();
}

int64_t RequiredFlatLaneWidth(const Family& family, const DirectSyncOrder& order) {
  if (family.count == 1) {
    return 1;
  }
  CHECK(family.source_region == family.target_region && family.target_first >= family.source_first)
      << "Invalid repeated direct synchronization family";
  const auto threshold = order.threshold(family.source_region, family.target_site, family.source_site);
  const auto displacement = family.target_first - family.source_first;
  if (!threshold || *threshold >= family.count || displacement >= family.count) {
    return family.count;
  }
  const auto period = static_cast<__int128>(displacement) + *threshold;
  return static_cast<int64_t>(std::min<__int128>(family.count, std::max<__int128>(1, period)));
}

struct PeriodicLifetime {
  Occurrence publication;
  Occurrence consumption;
};

// Each residue is a whole lane once its uniform recurrence is proved. Sorting
// those lifetimes by first publication needs one consumption query per adjacent
// pair on each bank, independent of the dynamic visit count.
void VerifyPeriodicBankLifetimes(std::vector<PeriodicLifetime>& bank, const DirectSyncOrder& order) {
  std::stable_sort(bank.begin(), bank.end(), [&order](const auto& a, const auto& b) {
    return a.publication != b.publication && order.reference_before(a.publication, b.publication);
  });
  for (size_t i = 1; i < bank.size(); ++i) {
    CHECK(bank[i - 1].publication != bank[i].publication &&
          order.precedes(bank[i - 1].consumption, bank[i].publication))
        << "Periodic synchronization event is republished before its consuming wait";
  }
}

class Allocator {
 public:
  Allocator(const CompactSyncInput& input, std::vector<Family> families, const DirectSyncOrder& order,
            const std::string& target, const std::optional<std::vector<int>>& restricted,
            const SyncNativeReservations& extra_reservations = {})
      : input_(input),
        order_(order),
        execution_(backend::RequireLocalSyncExecutionContract(AllocationBackend(input, target))),
        restricted_(restricted),
        claimed_(order.imported_native_claims ? *order.imported_native_claims
                                              : SyncNativeClaims(input, target)) {
    for (const auto& [direction, ids] : extra_reservations)
      claimed_[direction].insert(ids.begin(), ids.end());
    families_ = std::move(families);
    result_.finite_minimum = order_.finite_minimum && !input_.region_tree;
    CHECK(order_.precedes && order_.reference_before && order_.threshold)
        << "Missing direct synchronization order proof";
    for (const auto& f : families_) {
      CHECK(f.source_region < input_.segments.size() && f.target_region < input_.segments.size())
          << "Invalid direct family region";
      const auto& source = input_.segments[f.source_region];
      const auto& target_segment = input_.segments[f.target_region];
      CHECK(f.source_site < source.sites.size() && f.target_site < target_segment.sites.size() &&
            f.source_first >= 0 && f.target_first >= 0 && f.count > 0 && f.ids.empty())
          << "Invalid direct family endpoint or preassigned IDs";
      __int128 last_source = f.source_first, last_target = f.target_first, volume = 1;
      if (f.axes.empty()) {
        last_source += f.count - 1;
        last_target += f.count - 1;
      } else {
        CHECK(f.axes.size() <= source.nested_frames.size() &&
              f.axes.size() <= target_segment.nested_frames.size())
            << "Invalid direct family arity";
        for (size_t i = 0; i < f.axes.size(); ++i) {
          const auto& axis = f.axes[i];
          CHECK(axis.frame == source.nested_frames[i].loop &&
                axis.frame == target_segment.nested_frames[i].loop && axis.count > 0 &&
                axis.count <= source.nested_frames[i].count &&
                axis.count <= target_segment.nested_frames[i].count && axis.source_stride >= 0 &&
                axis.target_stride >= 0)
              << "Invalid direct family scope";
          volume *= axis.count;
          CHECK(volume <= std::numeric_limits<int64_t>::max()) << "Direct family volume overflow";
          last_source += __int128(axis.count - 1) * axis.source_stride;
          last_target += __int128(axis.count - 1) * axis.target_stride;
          CHECK(last_source < source.count && last_target < target_segment.count)
              << "Direct family axis exceeds occurrence domain";
        }
        CHECK(volume == f.count) << "Inconsistent direct family volume";
      }
      CHECK(last_source < source.count && last_target < target_segment.count)
          << "Direct family endpoint exceeds occurrence domain";
    }
    if (restricted_) {
      std::set<int> unique;
      for (int id : *restricted_)
        CHECK(id >= 0 && unique.insert(id).second) << "Invalid/duplicate eligible ID";
    }
  }
  PhysicalSyncRealization Run() {
    QualifyPlacementResources();
    if (std::any_of(families_.begin(), families_.end(), [&](const auto& f) {
          const auto d = SyncFamilyPipes(input_, f);
          return f.count > 1 && d.first != d.second;
        }))
      result_.finite_minimum = false;
    std::map<Direction, std::vector<size_t>> directions;
    for (size_t i = 0; i < families_.size(); ++i) {
      const auto direction = SyncFamilyPipes(input_, families_[i]);
      if (direction.first != direction.second) directions[direction].push_back(i);
    }
    for (const auto& [direction, indices] : directions) {
      const auto before_queries = result_.reuse_queries;
      auto legacy = TryDirection(direction, indices);
      result_.allocation_attempts.push_back({direction.first, direction.second,
                                             legacy.status == LegacyStatus::Accepted        ? "accepted"
                                             : legacy.status == LegacyStatus::NoEligible    ? "no-eligible"
                                             : legacy.status == LegacyStatus::ExactScarcity ? "exact-scarcity"
                                                                                            : "unproved",
                                             legacy.reason, result_.reuse_queries - before_queries});
      if (legacy.status == LegacyStatus::Accepted) {
        for (const auto& [index, width] : legacy.widths) families_[index].ids.resize(width, -1);
        for (size_t i = 0; i < legacy.lanes.size(); ++i)
          families_[legacy.lanes[i].family].ids[legacy.lanes[i].residue] = legacy.colors[i];
        ProveScopedBankMerges(direction, legacy);
        result_.reserved_lanes += legacy.lanes.size();
        result_.finite_minimum &= legacy.minimum;
        continue;
      }
      std::string palette_refusal;
      if (legacy.status == LegacyStatus::Unproved && order_.protocol && order_.scoped_palette) {
        const auto& ids = Eligible(direction);
        auto attempt = std::make_shared<const ScopedPaletteResult>(
            order_.scoped_palette(direction.first, direction.second, ids.size()));
        result_.palette_attempts.push_back(attempt);
        auto certificate = attempt->certificate;
        if (!certificate) {
          palette_refusal = "; palette status=" + std::string(ScopedPaletteStatusName(attempt->status)) +
                            ": " + attempt->reason;
        }
        if (certificate) {
          INTERNAL_CHECK(certificate->Schedule()->Protocol() == order_.protocol &&
                         certificate->Schedule()->SourcePipe() == direction.first &&
                         certificate->Schedule()->TargetPipe() == direction.second &&
                         certificate->Budget() > 0 &&
                         certificate->Budget() <= static_cast<int64_t>(ids.size()))
              << "Invalid complete-direction palette certificate";
          const auto width = static_cast<size_t>(certificate->Budget());
          palettes_.push_back({std::move(certificate), std::vector<int>(ids.begin(), ids.begin() + width)});
          result_.reserved_lanes += width;
          result_.finite_minimum = false;
          continue;
        }
      }
      CHECK(false) << legacy.reason << palette_refusal;
    }
    return std::move(result_);
  }

  bool UsesPeriodicPlacement() const {
    return !order_.protocol && !input_.region_tree &&
           std::all_of(families_.begin(), families_.end(), [](const auto& family) {
             return family.axes.empty() && !family.source_domain && !family.target_domain;
           });
  }

  std::shared_ptr<const PeriodicPhysicalSyncPlan> FreezePeriodicPlacement() {
    if (order_.protocol) {
      return nullptr;
    }
    INTERNAL_CHECK(UsesPeriodicPlacement()) << "Direct synchronization needs flat occurrences or a protocol";
    PeriodicPhysicalSyncPlan placement{Resources(), {}, {}};
    placement.handoffs.reserve(families_.size());
    for (const auto& family : families_) {
      placement.handoffs.push_back({Source(family, 0), Target(family, 0), family.count,
                                    SyncFamilyPipes(input_, family), family.ids});
    }
    VerifyPeriodicPlacement(placement);
    return std::make_shared<const PeriodicPhysicalSyncPlan>(std::move(placement));
  }

  PhysicalSyncRealization RebindPeriodicPlacement(PeriodicPhysicalSyncPlan& placement) {
    CHECK(UsesPeriodicPlacement()) << "Original synchronization input has no flat periodic placement";
    QualifyPlacementResources();
    VerifyPeriodicPlacement(placement);
    for (size_t i = 0; i < families_.size(); ++i) {
      families_[i].ids = placement.handoffs[i].ids;
      result_.reserved_lanes += families_[i].ids.size();
      result_.finite_minimum &= families_[i].ids.empty() || families_[i].count == 1;
    }
    return std::move(result_);
  }

 private:
  PhysicalSyncResources Resources() const {
    SyncNativeReservations reservations;
    for (const auto& [direction, ids] : claimed_) {
      if (!ids.empty()) {
        reservations.emplace(direction, ids);
      }
    }
    return {input_.hardware_target, input_.owner->func_type_, std::move(reservations)};
  }

  void QualifyPlacementResources() {
    CheckSyncNativeReservations(input_.owner, input_.hardware_target, claimed_);
    for (const auto& [direction, ids] : claimed_) {
      for (int id : ids) {
        result_.native_reserved_ids.emplace_back(direction.first, direction.second, id);
      }
    }
    QualifyBarriers();
  }

  void VerifyPeriodicPlacement(PeriodicPhysicalSyncPlan& placement) {
    const auto resources = Resources();
    CHECK(placement.resources.target == resources.target && placement.resources.core == resources.core &&
          placement.resources.reservations == resources.reservations)
        << "Periodic synchronization plan changes qualified native or boundary reservations";
    CHECK(placement.handoffs.size() == families_.size()) << "Periodic synchronization plan changes inventory";
    std::map<std::pair<SyncDirection, int>, std::vector<PeriodicLifetime>> banks;
    for (size_t i = 0; i < families_.size(); ++i) {
      VerifyPeriodicHandoff(families_[i], placement.handoffs[i], resources, banks);
    }
    for (auto& bank : banks) {
      VerifyPeriodicBankLifetimes(bank.second, order_);
    }
    placement.cuts = PeriodicSyncPlacementCuts(placement.handoffs);
  }

  void VerifyPeriodicHandoff(const Family& family, const PeriodicPhysicalHandoff& row,
                             const PhysicalSyncResources& resources,
                             std::map<std::pair<SyncDirection, int>, std::vector<PeriodicLifetime>>& banks) {
    const auto direction = SyncFamilyPipes(input_, family);
    CHECK(row.publication == Source(family, 0) && row.consumption == Target(family, 0) &&
          row.count == family.count && row.direction == direction)
        << "Periodic synchronization plan changes an original capture, wait or visit range";
    if (direction.first == direction.second) {
      CHECK(row.ids.empty()) << "Periodic barrier has an event ID";
      return;
    }
    const auto& eligible = Eligible(direction);
    CHECK(row.ids.size() <= eligible.size() && row.ids.size() <= static_cast<uint64_t>(family.count) &&
          row.ids.size() >= static_cast<uint64_t>(RequiredFlatLaneWidth(family, order_)))
        << "Periodic synchronization plan has no qualified recurrence width";
    const auto width = static_cast<int64_t>(row.ids.size());
    for (int64_t residue = 0; residue < width; ++residue) {
      const auto id = row.ids[static_cast<size_t>(residue)];
      CHECK(resources.Allows(direction, id, eligible)) << "Periodic synchronization event is ineligible or reserved";
      const auto last = residue + ((family.count - 1 - residue) / width) * width;
      banks[{direction, id}].push_back({Source(family, residue), Target(family, last)});
    }
  }

  struct Lane {
    size_t family, residue;
    int64_t last_ordinal, records;
    Occurrence first, last;
  };
  enum class LegacyStatus { Accepted, Unproved, NoEligible, ExactScarcity };
  struct LegacyChoice {
    LegacyStatus status = LegacyStatus::Accepted;
    std::string reason;
    bool minimum = false;
    std::vector<Lane> lanes;
    std::vector<std::pair<size_t, int64_t>> widths;
    std::vector<int> colors;
  };
  const CompactSyncInput& input_;
  const DirectSyncOrder& order_;
  const backend::LocalSyncExecutionContract& execution_;
  const std::optional<std::vector<int>>& restricted_;
  std::map<Direction, std::set<int>> claimed_;
  std::map<Direction, std::vector<int>> eligible_;
  PhysicalSyncRealization result_;

  std::vector<Family> families_;
  std::vector<AssignedScopedPalette> palettes_;
  std::set<SyncEventMerge> bank_merges_;
  size_t recolor_work_ = 32768;

 public:
  std::vector<AssignedScopedPalette> TakePalettes() { return std::move(palettes_); }
  std::set<SyncEventMerge> TakeMerges() { return std::move(bank_merges_); }
  std::vector<Family> TakeFamilies() { return std::move(families_); }
  std::map<Direction, std::vector<int>> TakeEligible() { return std::move(eligible_); }

 private:
  bool Reaches(const Occurrence& a, const Occurrence& b) {
    ++result_.reuse_queries;
    return order_.precedes(a, b);
  }
  const std::vector<int>& Eligible(Direction d) {
    auto [it, fresh] = eligible_.try_emplace(d);
    if (!fresh) return it->second;
    it->second = SyncEligibleIds(input_, input_.hardware_target, d, restricted_, claimed_);
    return it->second;
  }
  void QualifyBarriers() {
    for (const auto& f : families_) {
      const auto [src, dst] = SyncFamilyPipes(input_, f);
      if (src != dst) continue;
      CHECK(dst != PipeType::S) << "Scalar barriers are forbidden; require qualified native scalar order";
      const bool retained_mte2 = dst == PipeType::MTE2 && order_.retained_mte2_barrier;
      CHECK(execution_.is_local_pipe(input_.owner->func_type_, dst) &&
            (dst == PipeType::M || dst == PipeType::V || order_.allow_transfer_barriers || retained_mte2) &&
            execution_.local_barrier_op && execution_.local_barrier_op(input_.owner->func_type_, dst))
          << "Unavailable same-pipe barrier mechanism";
      if (retained_mte2) {
        CHECK(order_.retained_mte2_barrier(f))
            << "Retained MTE2 barrier would complete a later issue than the recorded prefix";
      }
      // The barrier at the consumer completes the pipe through the producer.
      // A scoped protocol checked every translated pair in its original frames.
      if (input_.region_tree) {
        CHECK(order_.protocol) << "Missing reference-forward scoped protocol";
      } else {
        // Flat families advance both endpoints by one visit per occurrence.
        for (int64_t offset : {int64_t{0}, f.count - 1}) {
          CHECK(order_.reference_before(Source(f, offset), Target(f, offset)))
              << "Same-pipe barrier requires the producer to precede its consumer";
        }
      }
    }
  }
  // Static cut identity includes endpoint polarity. Only adjacent disjoint
  // visit spans can offer a color preference. Whole-span overlap is
  // conservative for strided and scoped families. Each endpoint has at most
  // two neighbors, so the preference work stays O(L log L) in lane count.
  PhaseNeighbors PhaseNeighborsFor(const std::vector<Lane>& lanes) const {
    struct Phase {
      int64_t first, last;
      size_t lane;
    };
    std::map<std::tuple<bool, size_t, size_t>, std::vector<Phase>> cuts;
    for (size_t i = 0; i < lanes.size(); ++i) {
      const auto& lane = lanes[i];
      const auto& family = families_[lane.family];
      for (bool publish : {true, false}) {
        const auto& [region, visit, site] = publish ? lane.first : lane.last;
        if (input_.segments[region].count <= 1) {
          continue;
        }
        const auto first = publish ? lane.first : Target(family, lane.residue);
        const auto last = publish ? Source(family, lane.last_ordinal) : lane.last;
        cuts[{publish, region, site}].push_back({std::get<1>(first), std::get<1>(last), i});
      }
    }
    PhaseNeighbors neighbors(lanes.size());
    for (auto& cut : cuts) {
      auto& phases = cut.second;
      std::sort(phases.begin(), phases.end(), [](const Phase& a, const Phase& b) {
        return std::tie(a.first, a.last, a.lane) < std::tie(b.first, b.last, b.lane);
      });
      for (size_t i = 1; i < phases.size(); ++i) {
        const auto& a = phases[i - 1];
        const auto& b = phases[i];
        if (a.last < b.first) {
          neighbors[a.lane].push_back(b.lane);
          neighbors[b.lane].push_back(a.lane);
        }
      }
    }
    return neighbors;
  }
  LegacyChoice TryDirection(Direction direction, const std::vector<size_t>& indices) {
    LegacyChoice choice;
    choice.minimum = result_.finite_minimum;
    const auto& ids = Eligible(direction);
    if (ids.empty()) {
      choice.status = LegacyStatus::NoEligible;
      choice.reason =
          "Fixed-plan scarcity: direction has no eligible ID direction=" + PipeTypeToString(direction.first) +
          "->" + PipeTypeToString(direction.second);
      return choice;
    }
    for (auto index : indices) {
      const auto& f = families_[index];
      int64_t width = f.count;
      if (f.count > 1 && input_.region_tree) {
        choice.minimum = false;
        if (!order_.scoped_reuse || !order_.scoped_reuse(index)) {
          choice.status = LegacyStatus::Unproved;
          choice.reason = "Scoped period-one physical reuse is unproved; no capacity obstruction established";
          return choice;
        }
        width = 1;
      } else if (f.count > 1) {
        choice.minimum = false;
        width = RequiredFlatLaneWidth(f, order_);
      }
      if (width > static_cast<int64_t>(ids.size())) {
        choice.status = LegacyStatus::Unproved;
        std::ostringstream out;
        out << "Allocation unproved: family lane bound exceeds eligible capacity direction="
            << PipeTypeToString(direction.first) << "->" << PipeTypeToString(direction.second)
            << " lanes=" << width << " eligible=" << ids.size();
        choice.reason = out.str();
        return choice;
      }
      choice.widths.emplace_back(index, width);
      for (int64_t residue = 0; residue < width; ++residue) {
        const int64_t last = residue + ((f.count - 1 - residue) / width) * width;
        choice.lanes.push_back({index, static_cast<size_t>(residue), last, (last - residue) / width + 1,
                                Source(f, residue), Target(f, last)});
      }
    }
    auto& lanes = choice.lanes;
    std::sort(lanes.begin(), lanes.end(), [&](const Lane& x, const Lane& y) {
      if (x.first != y.first) return order_.reference_before(x.first, y.first);
      return std::tie(x.family, x.residue) < std::tie(y.family, y.residue);
    });
    const auto reusable = [&](size_t x, size_t y) { return Reaches(lanes[x].last, lanes[y].first); };
    auto colored = TryColorOrderedSyncLanes(
        lanes.size(),
        [&](size_t x, size_t y) {
          if (lanes[x].last != lanes[y].last) return order_.reference_before(lanes[x].last, lanes[y].last);
          return std::tie(lanes[x].family, lanes[x].residue) < std::tie(lanes[y].family, lanes[y].residue);
        },
        reusable, ids);
    if (!colored.accepted) {
      choice.status = choice.minimum ? LegacyStatus::ExactScarcity : LegacyStatus::Unproved;
      choice.reason = ColorRefusal(direction, colored, ids.size(), choice.minimum);
      return choice;
    }
    choice.colors = std::move(colored.colors);
    if (std::adjacent_find(choice.colors.begin(), choice.colors.end(), std::not_equal_to<int>()) !=
        choice.colors.end()) {
      PreferStableColors(lanes, colored.release, reusable, choice.colors);
    }
    return choice;
  }
  void ProveScopedBankMerges(SyncDirection direction, const LegacyChoice& incumbent) {
    if (!order_.scoped_bank_reuse || !recolor_work_ || incumbent.lanes.size() > 128 ||
        incumbent.lanes.size() <= 1) return;
    std::map<int, std::vector<size_t>> raw_by_id;
    std::map<std::tuple<bool, size_t, size_t>, std::set<int>> cut_colors;
    for (size_t i = 0; i < incumbent.lanes.size(); ++i) {
      const auto& lane = incumbent.lanes[i];
      const auto& family = families_[lane.family];
      if (lane.residue != 0 || lane.records != family.count || family.protocol_uses.empty()) return;
      const auto id = incumbent.colors[i];
      auto& raw = raw_by_id[id];
      raw.insert(raw.end(), family.protocol_uses.begin(), family.protocol_uses.end());
      cut_colors[{true, family.source_region, family.source_site}].insert(id);
      cut_colors[{false, family.target_region, family.target_site}].insert(id);
    }
    std::map<std::pair<int, int>, size_t> strengths;
    for (const auto& [cut, colors] : cut_colors) {
      for (auto a = colors.begin(); a != colors.end(); ++a)
        for (auto b = std::next(a); b != colors.end(); ++b) ++strengths[{*a, *b}];
    }
    std::vector<std::pair<std::pair<int, int>, size_t>> preferences(strengths.begin(), strengths.end());
    std::sort(preferences.begin(), preferences.end(), [](const auto& a, const auto& b) {
      return a.second != b.second ? a.second > b.second : a.first < b.first;
    });
    for (const auto& [pair, strength] : preferences) {
      if (!recolor_work_ || result_.fixed_recolor_proposals >= 24) break;
      auto raw = raw_by_id.at(pair.first);
      const auto& other = raw_by_id.at(pair.second);
      raw.insert(raw.end(), other.begin(), other.end());
      const size_t before = recolor_work_;
      ++result_.fixed_recolor_proposals;
      try {
        if (order_.scoped_bank_reuse(raw, recolor_work_)) {
          bank_merges_.emplace(direction.first, direction.second, pair.first, pair.second);
        }
      } catch (const ValueError&) {
        // The original allocation already proved reuse without this merge.
      }
      result_.fixed_recolor_proof_work += before - recolor_work_;
    }
  }

  void PreferStableColors(const std::vector<Lane>& lanes, const std::vector<size_t>& release,
                          const std::function<bool(size_t, size_t)>& reusable,
                          std::vector<int>& colors) const {
    const auto neighbors = PhaseNeighborsFor(lanes);
    std::vector<size_t> preference_order;
    for (size_t i = 0; i < neighbors.size(); ++i) {
      if (!neighbors[i].empty()) {
        preference_order.push_back(i);
      }
    }
    if (!preference_order.empty()) {
      // Let a shorter entry or exit phase first try the longer phase's color.
      std::sort(preference_order.begin(), preference_order.end(), [&](size_t a, size_t b) {
        return std::tie(lanes[a].records, a) < std::tie(lanes[b].records, b);
      });
      colors = StableLaneColors(neighbors, release, colors).Prefer(preference_order, colors, reusable);
    }
  }
};

}  // namespace
SyncDirection SyncFamilyPipes(const CompactSyncInput& a, const Family& f) {
  CHECK(f.source_region < a.segments.size() && f.target_region < a.segments.size())
      << "Synchronization family region is unavailable";
  CHECK(f.source_site < a.segments[f.source_region].sites.size() &&
        f.target_site < a.segments[f.target_region].sites.size())
      << "Synchronization family site is unavailable";
  return {a.segments[f.source_region].sites[f.source_site].pipe,
          a.segments[f.target_region].sites[f.target_site].pipe};
}
SyncNativeReservations SyncNativeClaims(const CompactSyncInput& input, const std::string& target) {
  return NativeClaims(input, target);
}
bool CheckCachedGmRead(const CallPtr& call, const GmAliasPartition* gm) {
  if (!backend::CachedBufferGmReadOperand(call)) return false;
  CHECK_SPAN(gm && gm->CertifiesCachedRead(call), call->span_)
      << "Cached Buffer GM scalar read requires invocation-wide read-only alias evidence";
  return true;
}
SyncNativeReservations SyncNativeClaims(const FunctionPtr& owner, const std::vector<CallPtr>& calls,
                                        const std::string& target, const GmAliasPartition* gm) {
  backend::RequireLocalSyncExecutionContract(target);
  SyncNativeReservations claimed;
  SyncFootprintResolver resolver(owner, nullptr, /*run_scalar_layout_check=*/true, target);
  std::set<const Call*> checked;
  for (const auto& call : calls) {
    if (!checked.insert(call.get()).second) continue;
    const auto operation = resolver.QualifyPayload(call, owner->func_type_, CheckCachedGmRead(call, gm));
    ReserveNativeClaims(operation.Implementation(), claimed);
  }
  return claimed;
}
std::vector<int> SyncEligibleIds(const CompactSyncInput& input, const std::string& target,
                                 SyncDirection direction, const std::optional<std::vector<int>>& restricted,
                                 const SyncNativeReservations& claimed) {
  CHECK(input.hardware_target == target) << "Synchronization hardware contract differs from lowering target";
  return SyncEligibleIds(input.owner, target, direction, restricted, claimed);
}
std::vector<int> SyncEligibleIds(const FunctionPtr& owner, const std::string& target, SyncDirection direction,
                                 const std::optional<std::vector<int>>& restricted,
                                 const SyncNativeReservations& claimed) {
  using pypto::sync::CoreScope;
  using pypto::sync::ResourceKind;
  const auto& selected = AllocationBackend(target);
  const auto& execution = backend::RequireLocalSyncExecutionContract(selected);
  const auto& catalog = selected.RequireExtension<pypto::sync::ResourceCatalog>();
  CHECK(owner && (owner->func_type_ == FunctionType::AIV || owner->func_type_ == FunctionType::AIC))
      << "Directional resources require a qualified AIC/AIV owner";
  CHECK(direction.first != direction.second && execution.is_local_pipe(owner->func_type_, direction.first) &&
        execution.is_local_pipe(owner->func_type_, direction.second))
      << "Directional event pipe is unavailable on the owning synchronization core";
  const auto core = owner->func_type_ == FunctionType::AIV ? CoreScope::AIV : CoreScope::AIC;
  auto spec = catalog.FindPool({ResourceKind::PipelineEvent, core, direction.first, direction.second});
  CHECK(spec) << "Unavailable directional event pool";
  auto legal = spec->legal_ids;
  if (legal.empty()) {
    legal.resize(spec->capacity);
    std::iota(legal.begin(), legal.end(), 0);
  }
  std::set<int> available;
  const auto owners = claimed.find(direction);
  for (auto id : legal)
    if (std::find(spec->reserved_ids.begin(), spec->reserved_ids.end(), id) == spec->reserved_ids.end() &&
        (owners == claimed.end() || !owners->second.count(static_cast<int>(id))))
      available.insert(static_cast<int>(id));
  std::vector<int> result;
  if (restricted) {
    std::set<int> unique;
    for (int id : *restricted) {
      CHECK(id >= 0 && unique.insert(id).second) << "Invalid/duplicate eligible ID";
      CHECK(id < static_cast<int>(spec->capacity) && std::find(legal.begin(), legal.end(), id) != legal.end())
          << "Requested ID is outside the legal target pool";
      if (available.count(id)) result.push_back(id);
    }
  } else {
    result.assign(available.begin(), available.end());
  }
  return result;
}

void CheckSyncNativeReservations(const FunctionPtr& owner, const std::string& target,
                                 const SyncNativeReservations& reservations) {
  for (const auto& [direction, ids] : reservations) {
    // Native use may own a permanently reserved catalog ID, but still
    // has to name a real pipe pair and an ID of that target's bank.
    (void)SyncEligibleIds(owner, target, direction, std::vector<int>(ids.begin(), ids.end()), {});
  }
}
namespace {
LaneColorAttempt TryColorOrderedSyncLanes(size_t count,
                                          const std::function<bool(size_t, size_t)>& wait_before,
                                          const std::function<bool(size_t, size_t)>& reusable,
                                          const std::vector<int>& eligible) {
  std::vector<size_t> waits(count), release(count);
  std::iota(waits.begin(), waits.end(), 0);
  std::sort(waits.begin(), waits.end(), wait_before);
  size_t next = 0;
  for (auto i : waits) {
    while (next < count && !reusable(i, next)) ++next;
    release[i] = next;
    INTERNAL_CHECK(next > i) << "Internal error: cyclic physical lane span";
  }
  std::vector<std::vector<size_t>> buckets(count + 1);
  std::priority_queue<size_t, std::vector<size_t>, std::greater<size_t>> free_idx;
  std::vector<int> result(count);
  size_t colors = 0;
  for (size_t i = 0; i < count; ++i) {
    for (size_t idx : buckets[i]) free_idx.push(idx);
    if (free_idx.empty()) {
      if (colors >= eligible.size()) return {false, {}, i, colors + 1};
      free_idx.push(colors++);
    }
    const size_t idx = free_idx.top();
    free_idx.pop();
    result[i] = eligible[idx];
    buckets[release[i]].push_back(idx);
  }
  return {true, std::move(result), 0, 0, std::move(release)};
}
}  // namespace
std::vector<int> ColorOrderedSyncLanes(size_t count, SyncDirection direction,
                                       const std::function<bool(size_t, size_t)>& wait_before,
                                       const std::function<bool(size_t, size_t)>& reusable,
                                       const std::vector<int>& eligible, bool finite_minimum) {
  auto result = TryColorOrderedSyncLanes(count, wait_before, reusable, eligible);
  CHECK(result.accepted) << ColorRefusal(direction, result, eligible.size(), finite_minimum);
  return std::move(result.colors);
}

namespace {
using FrameKey = std::tuple<ForStmtPtr, int64_t, int64_t, int64_t, ExprPtr>;
FrameKey AssignmentFrame(const SyncLoopFrame& frame) {
  return {frame.loop, frame.count, frame.start, frame.step, frame.start_expression};
}
using SiteKey = std::tuple<CallPtr, CallPtr, PipeType, ForStmtPtr>;
using SegmentKey =
    std::tuple<ForStmtPtr, int64_t, int64_t, int64_t, int64_t, std::vector<FrameKey>, std::vector<SiteKey>>;
std::vector<SegmentKey> AssignmentSegments(const CompactSyncInput& input) {
  std::vector<SegmentKey> result;
  for (const auto& segment : input.segments) {
    std::vector<FrameKey> frames;
    for (const auto& frame : segment.nested_frames) frames.push_back(AssignmentFrame(frame));
    std::vector<SiteKey> sites;
    for (const auto& site : segment.sites)
      sites.emplace_back(site.original, site.continuation, site.pipe, site.initialization_scope);
    result.emplace_back(segment.original_loop, segment.count, segment.start, segment.step,
                        segment.reset_period, std::move(frames), std::move(sites));
  }
  return result;
}
using RegionKey = std::tuple<std::optional<size_t>, size_t, std::optional<FrameKey>,
                             std::optional<std::pair<size_t, size_t>>>;
std::vector<RegionKey> AssignmentRegions(const CompactSyncInput& input) {
  std::vector<RegionKey> result;
  auto visit = [&](auto&& self, const SyncRegion& region) -> void {
    result.emplace_back(
        region.leaf, region.children.size(),
        region.repetition ? std::make_optional(AssignmentFrame(*region.repetition)) : std::nullopt,
        region.startup);
    for (const auto& child : region.children) self(self, child);
  };
  if (input.region_tree) visit(visit, *input.region_tree);
  return result;
}
}  // namespace

struct AssignedSyncPlan::State {
  const CompactSyncInput* input;
  FunctionPtr owner;
  PhysicalSyncResources resources;
  SyncParameterBounds parameters;
  std::optional<std::pair<int64_t, int64_t>> blocks;
  std::vector<SegmentKey> segments;
  std::vector<RegionKey> regions;
  std::vector<PhysicalSyncFamily> families;
  std::map<SyncDirection, std::vector<int>> eligible;
  std::shared_ptr<const ScopedSyncProtocol> protocol;
  std::vector<size_t> protocol_assignments;
  std::vector<AssignedScopedPalette> palettes;
  std::vector<AssignedRawPalette> raw_palettes;
  std::set<SyncEventMerge> merges;
  std::shared_ptr<const PeriodicPhysicalSyncPlan> periodic;
};
AssignedSyncPlan::AssignedSyncPlan(const CompactSyncInput& input, std::vector<PhysicalSyncFamily> families,
                                   std::map<SyncDirection, std::vector<int>> eligible,
                                   std::vector<std::tuple<PipeType, PipeType, int>> reservations,
                                   std::shared_ptr<const ScopedSyncProtocol> protocol,
                                   std::vector<AssignedScopedPalette> palettes,
                                   std::set<SyncEventMerge> merges,
                                   std::shared_ptr<const PeriodicPhysicalSyncPlan> periodic) {
  PhysicalSyncResources resources{input.hardware_target, input.owner->func_type_, {}};
  for (const auto& [source, destination, id] : reservations) {
    resources.reservations[{source, destination}].insert(id);
  }
  auto state = std::make_shared<State>(State{&input,
                                             input.owner,
                                             std::move(resources),
                                             input.parameter_bounds,
                                             input.block_bounds,
                                             AssignmentSegments(input),
                                             AssignmentRegions(input),
                                             std::move(families),
                                             std::move(eligible),
                                             std::move(protocol),
                                             {},
                                             std::move(palettes),
                                             {},
                                             std::move(merges),
                                             std::move(periodic)});
  if (state->protocol) {
    state->protocol->ValidateFor(input);
    state->protocol_assignments.assign(state->protocol->Families().size(), state->families.size());
    for (size_t f = 0; f < state->families.size(); ++f) {
      const auto& assigned = state->families[f];
      CHECK(!assigned.protocol_uses.empty()) << "Assigned family lost its raw token uses";
      for (auto raw : assigned.protocol_uses) {
        CHECK(raw < state->protocol_assignments.size() &&
              state->protocol_assignments[raw] == state->families.size())
            << "Assigned protocol duplicates or invents a token use";
        const auto& use = state->protocol->Families()[raw];
        CHECK(CoversSyncFamilyMatching(assigned, use))
            << "Assigned protocol changes an original publication/consumption match";
        state->protocol_assignments[raw] = f;
      }
    }
    CHECK(std::none_of(state->protocol_assignments.begin(), state->protocol_assignments.end(), [&](size_t f) {
      return f == state->families.size();
    })) << "Assigned protocol omits a token use";
  }
  if (!state->palettes.empty()) {
    INTERNAL_CHECK(state->protocol) << "Palette has no raw protocol";
    state->raw_palettes.resize(state->protocol->Families().size());
    std::set<SyncDirection> owned;
    for (size_t p = 0; p < state->palettes.size(); ++p) {
      const auto& palette = state->palettes[p];
      INTERNAL_CHECK(palette.certificate && palette.certificate->Schedule()->Protocol() == state->protocol)
          << "Foreign palette certificate";
      const auto& schedule = *palette.certificate->Schedule();
      const SyncDirection direction{schedule.SourcePipe(), schedule.TargetPipe()};
      INTERNAL_CHECK(owned.insert(direction).second &&
                     palette.ids.size() == static_cast<size_t>(palette.certificate->Budget()))
          << "Duplicate or malformed directional palette";
      std::set<int> unique;
      const auto& eligible = state->eligible.at(direction);
      for (int id : palette.ids)
        INTERNAL_CHECK(unique.insert(id).second && state->resources.Allows(direction, id, eligible))
            << "Palette ID collision or ineligible resource";
      for (size_t i = 0; i < schedule.Pieces().size(); ++i) {
        const auto raw = schedule.Pieces()[i].raw_use;
        INTERNAL_CHECK(raw < state->raw_palettes.size() &&
                       SyncFamilyPipes(input, state->protocol->Families()[raw]) == direction)
            << "Palette rank piece has foreign raw use";
        auto& mapping = state->raw_palettes[raw];
        INTERNAL_CHECK(!mapping.palette || *mapping.palette == p) << "Raw use has multiple physical owners";
        mapping.palette = p;
        mapping.pieces.push_back(i);
      }
      for (size_t raw = 0; raw < state->raw_palettes.size(); ++raw)
        if (SyncFamilyPipes(input, state->protocol->Families()[raw]) == direction) {
          INTERNAL_CHECK(state->raw_palettes[raw].palette == p && !state->raw_palettes[raw].pieces.empty())
              << "Directional palette omits raw token use";
          INTERNAL_CHECK(state->families[state->protocol_assignments[raw]].ids.empty())
              << "Palette direction also has a legacy physical owner";
        }
    }
  }
  state_ = std::move(state);
  // Allocation established matching/lifetime proofs. Freezing checks the assigned
  // resource inventory, not a second coloring or reconstructed order analysis.
  for (const auto& family : state_->families) {
    const auto direction = SyncFamilyPipes(input, family);
    if (direction.first == direction.second) {
      INTERNAL_CHECK(family.ids.empty()) << "Same-pipe family has physical flag IDs";
      continue;
    }
    if (!family.protocol_uses.empty() && !state_->raw_palettes.empty() &&
        state_->raw_palettes[family.protocol_uses.front()].palette)
      continue;
    const auto found = state_->eligible.find(direction);
    INTERNAL_CHECK(found != state_->eligible.end() && !family.ids.empty()) << "Missing assigned palette";
    for (int id : family.ids) {
      INTERNAL_CHECK(state_->resources.Allows(direction, id, found->second))
          << "Assigned flag is outside the qualified directional pool or collides with a native owner";
    }
  }
}
const std::vector<PhysicalSyncFamily>& AssignedSyncPlan::Families() const { return state_->families; }
const std::map<SyncDirection, std::vector<int>>& AssignedSyncPlan::EligibleIds() const {
  return state_->eligible;
}
const std::shared_ptr<const ScopedSyncProtocol>& AssignedSyncPlan::Protocol() const {
  return state_->protocol;
}
const std::vector<size_t>& AssignedSyncPlan::ProtocolAssignments() const {
  return state_->protocol_assignments;
}
const std::vector<AssignedScopedPalette>& AssignedSyncPlan::Palettes() const { return state_->palettes; }
const std::vector<AssignedRawPalette>& AssignedSyncPlan::RawPalettes() const { return state_->raw_palettes; }
const std::shared_ptr<const PeriodicPhysicalSyncPlan>& AssignedSyncPlan::PeriodicPlacement() const {
  return state_->periodic;
}
void AssignedSyncPlan::ValidateFor(const CompactSyncInput& input, const std::string& target) const {
  CHECK(state_->input == &input) << "Assigned synchronization plan belongs to a different input case";
  CHECK(state_->owner == input.owner) << "Assigned synchronization plan has a foreign original owner";
  CHECK(state_->resources.target == target && input.hardware_target == target &&
        state_->resources.core == input.owner->func_type_)
      << "Assigned synchronization target differs from its certificate";
  CHECK(state_->parameters == input.parameter_bounds && state_->blocks == input.block_bounds)
      << "Assigned synchronization invocation domain changed";
  CHECK(state_->segments == AssignmentSegments(input) && state_->regions == AssignmentRegions(input))
      << "Assigned synchronization occurrence frame changed";
}

bool AssignedSyncPlan::CanMergeEvents(const SyncEventMerge& merge) const {
  const auto [source, target, keep, replace] = merge;
  const SyncDirection direction{source, target};
  if (!state_->protocol || keep >= replace || source == target) return false;
  const auto& input = state_->protocol->Input();
  const auto eligible = state_->eligible.find(direction);
  if (eligible == state_->eligible.end()) {
    // A different invocation case may omit the direction entirely.
    const auto reserved = state_->resources.reservations.find(direction);
    return (reserved == state_->resources.reservations.end() ||
            (!reserved->second.count(keep) && !reserved->second.count(replace))) &&
           std::none_of(state_->families.begin(), state_->families.end(), [&](const auto& family) {
             return SyncFamilyPipes(input, family) == direction;
           });
  }
  if (!state_->resources.Allows(direction, keep, eligible->second) ||
      !state_->resources.Allows(direction, replace, eligible->second)) return false;
  if (std::any_of(state_->palettes.begin(), state_->palettes.end(), [&](const auto& palette) {
        const auto& schedule = *palette.certificate->Schedule();
        return schedule.SourcePipe() == source && schedule.TargetPipe() == target;
      })) return false;
  if (state_->merges.count(merge)) return true;
  bool uses_keep = false, uses_replace = false;
  for (const auto& family : state_->families) {
    if (SyncFamilyPipes(input, family) != direction) continue;
    uses_keep |= std::find(family.ids.begin(), family.ids.end(), keep) != family.ids.end();
    uses_replace |= std::find(family.ids.begin(), family.ids.end(), replace) != family.ids.end();
  }
  return !uses_keep || !uses_replace;
}

std::shared_ptr<const AssignedSyncPlan> AssignedSyncPlan::MergeEvents(
    const std::vector<SyncEventMerge>& merges) const {
  auto next = std::make_shared<State>(*state_);
  std::map<SyncDirection, std::map<int, int>> mapped;
  for (const auto& merge : merges) {
    const auto [source, target, keep, replace] = merge;
    auto& direction = mapped[{source, target}];
    INTERNAL_CHECK(CanMergeEvents(merge) && direction.emplace(keep, keep).second &&
                   direction.emplace(replace, keep).second)
        << "Event recoloring needs disjoint, certified lane pairs";
  }
  for (auto& family : next->families) {
    const auto found = mapped.find(SyncFamilyPipes(state_->protocol->Input(), family));
    if (found == mapped.end()) continue;
    for (auto& id : family.ids) {
      const auto color = found->second.find(id);
      if (color != found->second.end()) id = color->second;
    }
  }
  next->merges.clear();
  return std::shared_ptr<const AssignedSyncPlan>(new AssignedSyncPlan(std::move(next)));
}

PhysicalSyncRealization AllocateDirectSync(const CompactSyncInput& input, std::vector<Family> families,
                                           const DirectSyncOrder& order, const std::string& target,
                                           const std::optional<std::vector<int>>& restricted,
                                           const SyncNativeReservations& extra_reservations) {
  if (order.protocol) {
    CHECK(order.validate_families) << "Missing retained protocol inventory validation";
    order.protocol->ValidateFor(input);
    order.validate_families(families);
  }
  Allocator allocator(input, std::move(families), order, target, restricted, extra_reservations);
  auto result = allocator.Run();
  auto periodic = allocator.FreezePeriodicPlacement();
  result.assignment = std::shared_ptr<const AssignedSyncPlan>(
      new AssignedSyncPlan(input, allocator.TakeFamilies(), allocator.TakeEligible(),
                           result.native_reserved_ids, order.protocol, allocator.TakePalettes(),
                           allocator.TakeMerges(), std::move(periodic)));
  return result;
}

PhysicalSyncRealization RebindDirectSyncPlacement(const CompactSyncInput& input,
                                                  std::vector<PhysicalSyncFamily> families,
                                                  const DirectSyncOrder& order, const std::string& target,
                                                  const std::optional<std::vector<int>>& restricted,
                                                  const SyncNativeReservations& extra_reservations,
                                                  const std::vector<uint8_t>& archive) {
  auto plan = ReadPeriodicPhysicalSyncPlan(input.owner, target, archive);
  Allocator allocator(input, std::move(families), order, target, restricted, extra_reservations);
  auto result = allocator.RebindPeriodicPlacement(plan);
  auto periodic = std::make_shared<const PeriodicPhysicalSyncPlan>(std::move(plan));
  result.assignment = std::shared_ptr<const AssignedSyncPlan>(
      new AssignedSyncPlan(input, allocator.TakeFamilies(), allocator.TakeEligible(),
                           result.native_reserved_ids, nullptr, {}, {}, std::move(periodic)));
  return result;
}

}  // namespace pypto::ir::sync
