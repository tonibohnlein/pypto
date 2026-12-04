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

#include "src/ir/transforms/utils/sync_region_boundary.h"

#include <algorithm>
#include <map>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/ir/transforms/utils/transform_utils.h"
#include "src/ir/transforms/utils/conservative_sync_dataflow.h"
#include "src/ir/transforms/utils/rotating_sync_analysis.h"

namespace pypto::ir::sync {
namespace {
struct BytePort {
  RegionByteFact fact;
  bool write;
  PipeMask acquired = 0;
};

struct ByteBoundaryProvider {
  std::vector<BytePort> entry, exit;
  RegionBoundaryQuality quality;

  template <class Visit>
  bool VisitEntry(Visit&& visit) const {
    return std::all_of(entry.begin(), entry.end(), visit);
  }

  template <class Visit>
  bool VisitExit(Visit&& visit) const {
    return std::all_of(exit.begin(), exit.end(), visit);
  }

  RegionOverlap Overlap(const RegionByteAccess& access, const BytePort& port) const {
    return CompareRegionBytes(access, port.fact.access);
  }

  bool ProvesCompletionBefore(const RegionEntryPrefix& prefix, const BytePort& issue) const {
    return ProvesEntryPrefixBefore(prefix, issue.fact.pipe, issue.acquired);
  }
};

RegionByteBoundary Query(const ByteBoundaryProvider& provider, const RegionByteAccess& incoming,
                         const RegionEntryPrefix& prefix) {
  RegionByteBoundary answer;
  answer.quality = provider.quality;
  FirstRegionConflicts(provider, incoming, [&](const auto& issue, RegionOverlap overlap) {
    auto fact = issue.fact;
    fact.overlap = overlap;
    if (incoming.owner == fact.access.owner && static_cast<size_t>(prefix.source) < kPhysicalPipeCount &&
        !(prefix.pending & ~kAllPhysicalPipesMask) && overlap != RegionOverlap::Unknown) {
      fact.completion = CompletionBeforeRegionIssue(provider, prefix, issue);
    }
    answer.first_conflicts.push_back(std::move(fact));
    return true;
  });
  OutstandingAtRegionExit(provider, incoming, [&](const auto& port, RegionOverlap overlap) {
    auto fact = port.fact;
    fact.overlap = overlap;
    answer.outstanding.push_back(std::move(fact));
    return true;
  });
  return answer;
}

struct BytePosition {
  size_t storage;
  int64_t slot, row, column;
};

bool HasStaticByteBasis(const SyncStorage& storage) {
  return storage.HasPhysicalBoundary() && storage.address >= 0 && storage.bytes > 0 && !storage.row_block &&
         !storage.column_block && storage.row_parameters.empty() && storage.column_parameters.empty() &&
         !storage.row_extent_parameter && !storage.invocation_translation;
}

std::optional<BytePosition> DecodePlacedByte(const SyncStorage& location, size_t index, int64_t byte) {
  const auto offset = byte - location.address;
  const auto stride = location.slot_count == 1 ? location.bytes : location.slot_bytes;
  if (stride <= 0 || location.rows <= 0 || location.columns <= 0) return std::nullopt;
  BytePosition point{index, offset / stride, 0, offset % stride};
  if (point.slot >= location.slot_count) return std::nullopt;
  if (location.byte_coordinates) {
    return location.rows == 1 && point.column < location.columns ? std::make_optional(point) : std::nullopt;
  }
  // Decode the same contiguous ND geometry accepted by the placed importer.
  // A boxed layout requires an independently qualified inverse byte map.
  const auto& layout = location.layout;
  const auto elements = __int128(location.rows) * location.columns;
  if (!layout || layout->slayout_ != TileLayout::none_box || elements * layout->dtype_.GetByte() != stride) {
    return std::nullopt;
  }
  const auto element = point.column / layout->dtype_.GetByte();
  if (layout->blayout_ == TileLayout::row_major) {
    point.row = element / location.columns;
    point.column = element % location.columns;
  } else if (layout->blayout_ == TileLayout::col_major) {
    point.row = element % location.rows;
    point.column = element / location.rows;
  } else {
    return std::nullopt;
  }
  return point;
}

// A dense invariant interval may reuse a cell's boundary only after
// proving that every site treats the whole interval uniformly. The enclosing
// rectangle can overapproximate a nonrectangular interval; a partially
// intersecting footprint then yields unknown.
bool HasUniformInterval(const CompactSyncState& state, const SyncStorage& storage, const BytePosition& first,
                        const BytePosition& last) {
  if (first.slot != last.slot) return false;
  if (first.row == last.row && first.column == last.column) return true;
  if (first.slot || storage.slot_count != 1 || state.input.region_tree) return false;
  auto row_begin = first.row, row_end = last.row + 1;
  auto column_begin = first.column, column_end = last.column + 1;
  if (!storage.byte_coordinates && storage.layout->blayout_ == TileLayout::col_major) {
    if (first.column != last.column) {
      row_begin = 0;
      row_end = storage.rows;
    }
  } else if (first.row != last.row) {
    column_begin = 0;
    column_end = storage.columns;
  }
  for (const auto& segment : state.input.segments) {
    for (const auto& site : segment.sites) {
      for (const auto& access : site.accesses) {
        if (access.storage != first.storage) continue;
        if (access.external || access.row_step || access.column_step || access.after_first ||
            !access.exact_footprint)
          return false;
        const auto end_row = __int128(access.row) + access.rows;
        const auto end_column = __int128(access.column) + access.columns;
        const bool disjoint = row_end <= access.row || end_row <= row_begin || column_end <= access.column ||
                              end_column <= column_begin;
        const bool covers = access.row <= row_begin && row_end <= end_row && access.column <= column_begin &&
                            column_end <= end_column;
        if (!disjoint && !covers) return false;
      }
    }
  }
  return true;
}

std::optional<StorageBoundary> InvariantPoint(const SyncSegment& segment, const BytePosition& point) {
  StorageBoundary boundary;
  for (size_t i = 0; i < segment.sites.size(); ++i) {
    const auto& site = segment.sites[i];
    bool read = false, write = false;
    for (const auto& access : site.accesses) {
      if (access.storage != point.storage) continue;
      if (access.external || access.row_step || access.column_step || access.after_first) {
        return std::nullopt;
      }
      if (point.row >= access.row && point.column >= access.column && point.row - access.row < access.rows &&
          point.column - access.column < access.columns) {
        write |= access.write;
        read |= !access.write;
      }
    }
    if (read || write) boundary.Observe(i, site.pipe, write);
  }
  return boundary;
}

std::optional<PointBoundary> OriginalPoint(const CompactSyncState& state, const BytePosition& point) {
  if (state.input.region_tree) return std::nullopt;
  PointBoundary result;
  for (size_t r = 0; r < state.segments.size(); ++r) {
    const auto& segment = state.segments[r];
    if (!segment.count || segment.pipes.empty()) continue;
    PointBoundary local;
    if (segment.rotating) {
      if (!state.input.segments[r].nested_frames.empty()) return std::nullopt;
      local = RotatingBoundary(state.input, segment, point.storage, point.slot, point.row, point.column, r);
      const auto rebase = [&](auto& position) {
        if (position) std::get<0>(*position) = r;
      };
      rebase(local.first_writer);
      rebase(local.last_writer);
      for (size_t pipe = 0; pipe < kPipeCount; ++pipe) {
        rebase(local.first_readers[pipe]);
        rebase(local.last_readers[pipe]);
      }
    } else {
      if (point.slot || state.input.storage[point.storage].slot_count != 1) return std::nullopt;
      const auto selected = InvariantPoint(state.input.segments[r], point);
      if (!selected) return std::nullopt;
      const auto lift = [&](const auto& site, int64_t visit) -> std::optional<Occurrence> {
        return site ? std::make_optional(Occurrence{r, visit, *site}) : std::nullopt;
      };
      local.first_writer = lift(selected->first_writer, 0);
      local.last_writer = lift(selected->last_writer, segment.count - 1);
      for (size_t pipe = 0; pipe < kPipeCount; ++pipe) {
        local.first_readers[pipe] = lift(selected->first_readers[pipe], 0);
        local.last_readers[pipe] = lift(selected->last_readers[pipe], segment.count - 1);
      }
    }
    if (!result.first_writer) {
      for (size_t p = 0; p < kPipeCount; ++p) {
        if (!result.first_readers[p]) result.first_readers[p] = local.first_readers[p];
      }
      result.first_writer = local.first_writer;
    }
    if (local.last_writer) {
      result.last_writer = local.last_writer;
      result.last_readers.fill(std::nullopt);
    }
    for (size_t p = 0; p < kPipeCount; ++p) {
      if (local.last_readers[p]) result.last_readers[p] = local.last_readers[p];
    }
  }
  return result;
}
}  // namespace

RegionBoundaryQuality CompactLocalRegionPrecision(const CompactSyncView& view) {
  const auto& input = view.State().input;
  for (const auto space : input.unavailable_storage_spaces) {
    if (space != MemorySpace::DDR) return RegionBoundaryQuality::Unknown;
  }
  for (const auto& segment : input.segments) {
    for (const auto& site : segment.sites) {
      for (const auto& access : site.accesses) {
        if (input.storage.at(access.storage).space != MemorySpace::DDR && !access.exact_footprint) {
          return RegionBoundaryQuality::Enclosure;
        }
      }
    }
  }
  return RegionBoundaryQuality::Exact;
}

RegionByteBoundary QueryExactRegionBytes(const EventfulSyncChild& child, const RegionByteAccess& incoming,
                                         const RegionEntryPrefix& prefix) {
  if (!incoming.bytes || incoming.bytes->begin < 0 || incoming.bytes->end < incoming.bytes->begin) return {};
  const auto address = incoming.bytes->begin;
  if (address == incoming.bytes->end) return {RegionBoundaryQuality::Exact, {}, {}};
  const auto& state = child.ExactAnalysis().State();
  const auto* placed_owner = child.Owner().get();
  if (placed_owner != incoming.owner || incoming.space == MemorySpace::DDR ||
      state.input.unavailable_storage_spaces.count(incoming.space)) {
    return {};
  }
  std::optional<BytePosition> point;
  for (size_t i = 0; i < state.input.storage.size(); ++i) {
    const auto& storage = state.input.storage[i];
    if (storage.space != incoming.space) continue;
    // An unavailable extent cannot establish that this root misses the byte.
    if (!HasStaticByteBasis(storage)) return {};
    const auto end = __int128(storage.address) + storage.bytes;
    if (incoming.bytes->end <= storage.address || end <= address) continue;
    // Different overlapping descriptions have no shared cell clock.
    if (point || address < storage.address || incoming.bytes->end > end) return {};
    point = DecodePlacedByte(storage, i, address);
    const auto last = DecodePlacedByte(storage, i, incoming.bytes->end - 1);
    if (!point || !last || !HasUniformInterval(state, storage, *point, *last)) return {};
  }
  if (!point) return {RegionBoundaryQuality::Exact, {}, {}};
  bool enclosing = false;
  for (const auto& segment : state.input.segments) {
    for (const auto& site : segment.sites) {
      for (const auto& access : site.accesses) {
        if (access.storage != point->storage || access.exact_footprint) continue;
        // An enclosed write cannot kill a concrete preceding reader or
        // mask the next actual writer at this byte.
        if (access.write) return {};
        enclosing = true;
      }
    }
  }
  const auto selected = OriginalPoint(state, *point);
  if (!selected) return {};
  const auto quality = enclosing ? RegionBoundaryQuality::Enclosure : RegionBoundaryQuality::Exact;
  ByteBoundaryProvider provider{{}, {}, quality};
  const auto add = [&](auto& ports, const RegionBoundaryPort<Occurrence>& port) {
    const auto [r, visit, index] = port.position;
    const auto& region = state.input.segments[r];
    const auto& site = region.sites[index];
    // An initializer with an enclosing activation has a distinct original
    // site for each path. The coordinate remains available when the raw
    // call cannot be spelled without its activation proof.
    const auto call = !site.continuation          ? site.original
                      : site.initialization_scope ? nullptr
                      : visit == 0                ? site.original
                                                  : site.continuation;
    RegionByteAccess access{placed_owner, incoming.space, incoming.bytes, port.write, quality};
    ports.push_back(
        {{access, site.pipe, call, nullptr, port.position, nullptr, static_cast<bool>(region.original_loop),
          RegionOverlap::Unknown, RegionCompletion::Unknown},
         port.write});
    return true;
  };
  const SelectedBoundaryCell q(*selected);
  q.VisitEntry([&](const auto& port) { return add(provider.entry, port); });
  q.VisitExit([&](const auto& port) { return add(provider.exit, port); });
  return Query(provider, incoming, prefix);
}

RegionStorageDomains IndexRegionStorageDomains(const std::vector<ConservativeStorageDomain>& catalog) {
  RegionStorageDomains domains;
  for (const auto& domain : catalog) {
    domains.emplace(std::make_pair(domain.space, domain.id), &domain);
  }
  return domains;
}

namespace {
RegionByteAccess ConservativeByteAccess(const Function* owner, const ConservativeAccessFact& fact,
                                        const RegionStorageDomains& domains) {
  const auto [space, pipe, write, id] = fact;
  const auto found = domains.find({space, id});
  const auto extent = found == domains.end() ? std::nullopt : found->second->enclosure;
  return {owner, space, extent, write, RegionBoundaryQuality::Enclosure};
}
}  // namespace

RegionByteBoundary QueryConservativeSiteBytes(const ConservativeSyncSite& site,
                                              const RegionStorageDomains& domains,
                                              const RegionByteAccess& incoming) {
  ByteBoundaryProvider provider{{}, {}, RegionBoundaryQuality::Enclosure};
  for (const auto& effect : site.effects) {
    const auto access = ConservativeByteAccess(incoming.owner, effect, domains);
    const BytePort port{{access, std::get<1>(effect), site.operation, site.cut, std::nullopt, nullptr, false,
                         RegionOverlap::Unknown, RegionCompletion::Unknown},
                        access.write};
    provider.entry.push_back(port);
    provider.exit.push_back(port);
  }
  return Query(provider, incoming, {PipeType::ALL, 0});
}

RegionByteBoundary QueryConservativeChildBytes(const Function* owner, const ConservativeSyncChildEntry& child,
                                               const RegionStorageDomains& domains,
                                               const RegionByteAccess& incoming,
                                               const RegionEntryPrefix& prefix) {
  if (!child.boundary.qualified ||
      (incoming.bytes && (incoming.bytes->begin < 0 || incoming.bytes->end < incoming.bytes->begin))) {
    return {};
  }
  ByteBoundaryProvider provider{{}, {}, RegionBoundaryQuality::Enclosure};
  const auto bytes = [&](const ConservativeAccessFact& fact) {
    return ConservativeByteAccess(owner, fact, domains);
  };
  for (const auto& use : child.boundary.uses) {
    for (const auto& effect : use.effects) {
      const auto operation = transform_utils::GetCallFromStmt(use.cut);
      const auto storage = bytes(effect);
      provider.entry.push_back({{storage, use.destination, operation, use.cut, std::nullopt, use.guard,
                                 use.frame != nullptr, RegionOverlap::Unknown, RegionCompletion::Unknown},
                                storage.write,
                                use.acquired});
    }
  }
  for (const auto& effect : child.boundary.exit_effects) {
    const auto storage = bytes(effect);
    provider.exit.push_back({{storage, std::get<1>(effect), nullptr, nullptr, std::nullopt, nullptr, false,
                              RegionOverlap::Unknown, RegionCompletion::Unknown},
                             storage.write});
  }
  return Query(provider, incoming, prefix);
}
RegionByteBoundary QueryConservativeRegionBytes(const ConservativeSyncAnalysis& analysis, size_t child_index,
                                                const RegionByteAccess& incoming,
                                                const RegionEntryPrefix& prefix) {
  if (child_index >= analysis.ChildEntries().size()) return {};
  return QueryConservativeChildBytes(analysis.Function().get(), analysis.ChildEntries()[child_index],
                                     IndexRegionStorageDomains(analysis.StorageDomains()), incoming, prefix);
}
}  // namespace pypto::ir::sync
