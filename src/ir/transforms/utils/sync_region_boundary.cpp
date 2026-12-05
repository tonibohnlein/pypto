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
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "src/ir/transforms/utils/conservative_sync_dataflow.h"
#include "src/ir/transforms/utils/exact_finite_vec_sync.h"
#include "src/ir/transforms/utils/finite_vec_scalar_flow.h"
#include "src/ir/transforms/utils/region_crossing_query.h"
#include "src/ir/transforms/utils/rotating_sync_analysis.h"
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"
#include "src/ir/transforms/utils/sync_transform_common.h"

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

using ByteWindow = backend::BufferSyncByteWindow;
constexpr size_t kMaxCrossingFacts = 1024;

void CheckCrossingBudget(const RegionByteBoundary& answer) {
  CHECK(answer.uses.size() + answer.first_conflicts.size() + answer.outstanding.size() +
            answer.native_completions.size() <=
        kMaxCrossingFacts)
      << "Byte boundary exceeded its crossing fact budget";
}

// A possible touch never supplies a kill. A proved write removes only
// covered bytes, retaining the original cut on each surviving fragment.
void SubtractWindow(std::vector<RegionByteFact>& facts, const ByteWindow& window,
                    std::optional<PipeType> pipe = std::nullopt, bool readers_only = false) {
  std::vector<RegionByteFact> survivors;
  for (auto& fact : facts) {
    const auto range = fact.access.bytes;
    if (!range || fact.overlap == RegionOverlap::Unknown || (pipe && fact.pipe != *pipe) ||
        (readers_only && fact.access.write) || range->end <= window.begin || window.end <= range->begin) {
      survivors.push_back(std::move(fact));
      continue;
    }
    if (range->begin < window.begin) {
      auto left = fact;
      left.access.bytes->end = window.begin;
      survivors.push_back(std::move(left));
    }
    if (window.end < range->end) {
      fact.access.bytes->begin = window.end;
      survivors.push_back(std::move(fact));
    }
  }
  CHECK(survivors.size() <= kMaxCrossingFacts) << "Byte boundary exceeded its fragment budget";
  facts = std::move(survivors);
}

struct CrossingState {
  RegionByteBoundary answer{RegionBoundaryQuality::Exact, {}, {}};
  std::vector<ByteWindow> preceding_writes;
  std::map<PipeType, std::vector<ByteWindow>> preceding_reads;

  using Effect = std::pair<RegionByteFact, std::optional<ByteWindow>>;

  void Observe(std::vector<Effect> effects, const RegionByteAccess& incoming, const RegionEntryPrefix& prefix,
               bool select_same_issue = false) {
    const auto begin = answer.uses.size();
    for (auto& [fact, written] : effects) {
      fact.overlap = CompareRegionBytes(fact.access, incoming);
      if (fact.overlap == RegionOverlap::Disjoint || fact.overlap == RegionOverlap::Unknown) {
        written.reset();
      }
      if (fact.overlap == RegionOverlap::Disjoint) {
        continue;
      }
      if (written && incoming.bytes && fact.access.bytes) {
        written->begin = std::max({written->begin, incoming.bytes->begin, fact.access.bytes->begin});
        written->end = std::min({written->end, incoming.bytes->end, fact.access.bytes->end});
        if (written->begin >= written->end) {
          written.reset();
        }
      }
      if (fact.access.bytes && incoming.bytes && fact.overlap != RegionOverlap::Unknown) {
        fact.access.bytes->begin = std::max(fact.access.bytes->begin, incoming.bytes->begin);
        fact.access.bytes->end = std::min(fact.access.bytes->end, incoming.bytes->end);
      }
      if (fact.overlap == RegionOverlap::Unknown || fact.access.quality != RegionBoundaryQuality::Exact) {
        answer.quality = RegionBoundaryQuality::Enclosure;
      }
      if (fact.overlap != RegionOverlap::Unknown && static_cast<size_t>(prefix.source) < kPhysicalPipeCount &&
          !(prefix.pending & ~kAllPhysicalPipesMask) &&
          ((answer.completed_pipes & PipeToMask(prefix.source)) ||
           ProvesEntryPrefixBefore(prefix, fact.pipe, 0))) {
        fact.completion = RegionCompletion::Proved;
      }
      answer.uses.push_back(fact);
      if (!fact.access.write && fact.overlap != RegionOverlap::Unknown) {
        answer.must_issue_possible_reader |= PipeToMask(fact.pipe);
      }
    }
    std::vector<RegionByteFact> visible(answer.uses.begin() + begin, answer.uses.end());
    if (select_same_issue) {
      // A definite write at the same native issue represents the conflicts
      // of a read on those bytes, without obscuring its original use.
      for (const auto& [fact, written] : effects) {
        if (written) {
          SubtractWindow(visible, *written, fact.pipe, true);
        }
      }
    }
    for (const auto& fact : visible) {
      if (incoming.write || fact.access.write) {
        std::vector<RegionByteFact> entry{fact};
        for (const auto& window : preceding_writes) {
          SubtractWindow(entry, window);
        }
        if (!fact.access.write) {
          if (const auto reads = preceding_reads.find(fact.pipe); reads != preceding_reads.end()) {
            for (const auto& window : reads->second) {
              SubtractWindow(entry, window);
            }
          }
        }
        answer.first_conflicts.insert(answer.first_conflicts.end(), entry.begin(), entry.end());
      }
    }
    // All effects of one native issue see the same incoming state. A write
    // may mask earlier cuts, never a read of the same instruction.
    for (const auto& [fact, written] : effects) {
      if (written) {
        preceding_writes.push_back(*written);
        SubtractWindow(answer.outstanding, *written);
      } else if (!fact.access.write && fact.access.quality == RegionBoundaryQuality::Exact &&
                 fact.access.bytes && fact.overlap == RegionOverlap::Intersects) {
        preceding_reads[fact.pipe].push_back(*fact.access.bytes);
        SubtractWindow(answer.outstanding, *fact.access.bytes, fact.pipe, true);
      }
    }
    answer.outstanding.insert(answer.outstanding.end(), std::make_move_iterator(visible.begin()),
                              std::make_move_iterator(visible.end()));
    CheckCrossingBudget(answer);
  }

  void Drain(RegionNativeCompletion completion) {
    answer.completed_pipes |= completion.pipes;
    answer.outstanding.erase(
        std::remove_if(answer.outstanding.begin(), answer.outstanding.end(),
                       [&](const auto& fact) { return completion.pipes & PipeToMask(fact.pipe); }),
        answer.outstanding.end());
    answer.native_completions.push_back(std::move(completion));
    CheckCrossingBudget(answer);
  }

  // Every alternative starts at the same state. Preserve the common prefix
  // once, and keep both alternatives' outstanding effects at the join.
  bool AddsCrossingFacts(const CrossingState& entry) const {
    return answer.uses.size() != entry.answer.uses.size() ||
           answer.native_completions.size() != entry.answer.native_completions.size();
  }

  void Join(CrossingState other, const CrossingState& entry) {
    if (AddsCrossingFacts(entry) || other.AddsCrossingFacts(entry)) {
      answer.quality = RegionBoundaryQuality::Enclosure;
    }
    answer.must_issue_possible_reader &= other.answer.must_issue_possible_reader;
    answer.completed_pipes &= other.answer.completed_pipes;
    answer.may_execute_opaque |= other.answer.may_execute_opaque;
    preceding_writes = entry.preceding_writes;
    preceding_reads = entry.preceding_reads;
    const auto merge = [](auto& into, auto& from, size_t begin) {
      into.insert(into.end(), std::make_move_iterator(from.begin() + begin),
                  std::make_move_iterator(from.end()));
    };
    merge(answer.first_conflicts, other.answer.first_conflicts, entry.answer.first_conflicts.size());
    merge(answer.uses, other.answer.uses, entry.answer.uses.size());
    merge(answer.native_completions, other.answer.native_completions, entry.answer.native_completions.size());
    // The unchanged prefix can appear on both arms. Pointer identities
    // distinguish cuts/guards and ordinal digits distinguish original visits.
    using Visit = std::pair<const ForStmt*, std::optional<int64_t>>;
    using Identity = std::tuple<const Stmt*, const RegionGuard*, PipeType, bool, int64_t, int64_t,
                                const Function*, MemorySpace, size_t, const void*, RegionBoundaryQuality,
                                RegionOverlap, RegionCompletion, std::vector<Visit>>;
    const auto identity = [](const RegionByteFact& fact) -> Identity {
      std::vector<Visit> visits;
      for (const auto& visit : fact.visits) {
        visits.emplace_back(visit.frame, visit.ordinal);
      }
      const auto& access = fact.access;
      const auto range = access.bytes.value_or(ByteWindow{-1, -1});
      return {fact.cut.get(), fact.guard.get(), fact.pipe,       access.write,     range.begin,
              range.end,      access.owner,     access.space,    access.gm_domain, access.gm_partition,
              access.quality, fact.overlap,     fact.completion, std::move(visits)};
    };
    std::set<Identity> seen;
    for (const auto& fact : answer.outstanding) {
      seen.insert(identity(fact));
    }
    for (auto& fact : other.answer.outstanding) {
      if (seen.insert(identity(fact)).second) {
        answer.outstanding.push_back(std::move(fact));
      }
    }
    CheckCrossingBudget(answer);
  }
};

}  // namespace

class RegionOriginalCuts final : public IRVisitor {
 public:
  explicit RegionOriginalCuts(const StmtPtr& body) { VisitStmt(body); }
  explicit RegionOriginalCuts(const EventfulSyncChild& child) {
    if (child.Scope()) {
      VisitStmt(child.Scope());
      return;
    }
    const auto& window = child.WindowSeq();
    if (!window || child.WindowBegin() > child.WindowEnd() || child.WindowEnd() > window->stmts_.size()) {
      qualified = false;
      return;
    }
    for (size_t i = child.WindowBegin(); i < child.WindowEnd(); ++i) {
      VisitStmt(window->stmts_[i]);
    }
  }

  struct Position {
    StmtPtr cut;
    std::shared_ptr<const RegionGuard> guard;
  };

  std::unordered_map<const Call*, Position> calls;
  std::unordered_map<const Stmt*, std::shared_ptr<const RegionGuard>> guards;
  std::unordered_map<const ForStmt*, const ForStmt*> parents;
  bool qualified = true;

  void VisitStmt(const StmtPtr& statement) override {
    if (const auto call = transform_utils::GetCallFromStmt(statement)) {
      qualified &= calls.emplace(call.get(), Position{statement, guard_}).second;
      guards.emplace(statement.get(), guard_);
      return;
    }
    IRVisitor::VisitStmt(statement);
  }
  void VisitExpr(const ExprPtr&) override {}

 protected:
  void VisitStmt_(const ForStmtPtr& loop) override {
    qualified &= parents.emplace(loop.get(), parent_).second;
    const auto saved = parent_;
    parent_ = loop.get();
    VisitControlFlowBody(loop->body_);
    parent_ = saved;
  }

  void VisitStmt_(const IfStmtPtr& branch) override {
    const auto parent = guard_;
    guard_ = std::make_shared<RegionGuard>(RegionGuard{parent, branch->condition_, true});
    VisitControlFlowBody(branch->then_body_);
    if (branch->HasElse()) {
      guard_ = std::make_shared<RegionGuard>(RegionGuard{parent, branch->condition_, false});
      VisitControlFlowBody(branch->else_body_);
    }
    guard_ = parent;
  }

 private:
  std::shared_ptr<const RegionGuard> guard_;
  const ForStmt* parent_ = nullptr;
};

std::vector<StmtPtr> CompactOriginalCuts(const EventfulSyncChild& child, const SyncSegment& segment) {
  const RegionOriginalCuts index(child);
  CHECK(index.qualified) << "Compact region has ambiguous original cuts";
  std::vector<StmtPtr> cuts;
  for (const auto& site : segment.sites) {
    const auto it = index.calls.find(site.original.get());
    CHECK(it != index.calls.end() && !site.continuation) << "Compact region cannot export this original site";
    cuts.push_back(it->second.cut);
  }
  return cuts;
}

namespace {
bool ConcreteContext(const RegionOriginalCuts& cuts, const RegionVisitContext& context) {
  const auto* frame = context.scope.get();
  for (auto it = context.enclosing.rbegin(); it != context.enclosing.rend(); ++it) {
    const auto found = cuts.parents.find(frame);
    if (!it->first || !it->second || *it->second < 0 || found == cuts.parents.end() ||
        found->second != it->first.get())
      return false;
    frame = found->second;
  }
  const auto root = cuts.parents.find(frame);
  return cuts.qualified && (!frame || (root != cuts.parents.end() && !root->second));
}

template <class Frames>
bool InRegion(const Frames& frames, const RegionVisitContext& context) {
  if (!context.scope) return context.enclosing.empty();
  const size_t n = context.enclosing.size();
  if (frames.size() <= n || frames[n].first != context.scope) return false;
  for (size_t i = 0; i < n; ++i) {
    if (frames[i].first != context.enclosing[i].first || frames[i].second != context.enclosing[i].second)
      return false;
  }
  return true;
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
  const RegionOriginalCuts originals(child);
  if (!originals.qualified) {
    return {};
  }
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
    const auto original = call ? originals.calls.find(call.get()) : originals.calls.end();
    if (original == originals.calls.end()) {
      return false;
    }
    RegionByteAccess access{placed_owner, incoming.space, incoming.bytes, port.write, quality};
    std::vector<RegionByteFact::Visit> visits;
    if (region.original_loop) {
      visits.push_back({region.original_loop.get(), visit});
    }
    ports.push_back({{access, site.pipe, call, original->second.cut, port.position, original->second.guard,
                      !visits.empty(), RegionOverlap::Unknown, RegionCompletion::Unknown, std::move(visits)},
                     port.write});
    return true;
  };
  const SelectedBoundaryCell q(*selected);
  if (!q.VisitEntry([&](const auto& port) { return add(provider.entry, port); }) ||
      !q.VisitExit([&](const auto& port) { return add(provider.exit, port); })) {
    return {};
  }
  auto answer = Query(provider, incoming, prefix);
  answer.event_directions = child.ResourceDirections();
  return answer;
}

static RegionByteBoundary FiniteCrossing(const ExactFiniteVecSync& analysis, const RegionByteAccess& incoming,
                                         const RegionEntryPrefix& prefix, const RegionVisitContext& context,
                                         const RegionOriginalCuts& originals, size_t& visits_scanned,
                                         std::string& limitation) {
  if (!analysis.owner || incoming.owner != analysis.owner.get() || incoming.space == MemorySpace::DDR ||
      !incoming.bytes || incoming.bytes->begin < 0 || incoming.bytes->end < incoming.bytes->begin ||
      !analysis.has_crossing_effects || analysis.cases.empty() || analysis.active_visit_prefix ||
      analysis.nested_active_rows || analysis.masked_repeated_region) {
    limitation = "Finite trace lacks original-visit byte selectors for this scope";
    return {};
  }
  if (context.activation && *context.activation >= analysis.cases.size()) {
    limitation = "Activation is outside the finite proof";
    return {};
  }
  if (incoming.bytes->begin == incoming.bytes->end) {
    return {RegionBoundaryQuality::Exact, {}, {}};
  }

  RegionByteBoundary result{RegionBoundaryQuality::Exact, {}, {}};
  // Exactness here describes the requested interval's own boundary,
  // including when the parent selected a window enclosing its access.
  auto requested_window = incoming;
  requested_window.quality = RegionBoundaryQuality::Exact;
  try {
    for (size_t c = 0; c < analysis.cases.size(); ++c) {
      if (context.activation && c != *context.activation) continue;
      const auto& activation = analysis.cases[c];
      CrossingState path;
      for (const auto& occurrence : activation.occurrences) {
        ++visits_scanned;
        if (!InRegion(occurrence.frames, context)) {
          continue;
        }
        const auto original = originals.guards.find(occurrence.cut.get());
        if (original == originals.guards.end()) {
          return {};
        }
        std::vector<RegionByteFact::Visit> visits;
        for (const auto& frame : occurrence.frames) {
          visits.push_back({frame.first.get(), frame.second});
        }
        std::vector<CrossingState::Effect> effects;
        for (const auto& effect : occurrence.local_effects) {
          if (effect.space != incoming.space) {
            continue;
          }
          const bool exact = effect.definite && effect.possible &&
                             effect.definite->begin == effect.possible->begin &&
                             effect.definite->end == effect.possible->end;
          RegionByteAccess access{incoming.owner, effect.space, effect.possible, effect.write,
                                  exact ? RegionBoundaryQuality::Exact : RegionBoundaryQuality::Enclosure};
          RegionByteFact fact{access,
                              occurrence.pipe,
                              transform_utils::GetCallFromStmt(occurrence.cut),
                              occurrence.cut,
                              std::nullopt,
                              original->second,
                              !visits.empty(),
                              RegionOverlap::Unknown,
                              RegionCompletion::Unknown,
                              visits,
                              c};
          effects.emplace_back(std::move(fact), effect.write ? effect.definite : std::nullopt);
        }
        path.Observe(std::move(effects), requested_window, prefix, true);
      }
      if (path.answer.quality != RegionBoundaryQuality::Exact ||
          (!context.activation && analysis.cases.size() > 1)) {
        result.quality = RegionBoundaryQuality::Enclosure;
      }
      result.must_issue_possible_reader =
          (context.activation || c == 0)
              ? path.answer.must_issue_possible_reader
              : result.must_issue_possible_reader & path.answer.must_issue_possible_reader;
      const auto append = [](auto& into, auto& from) {
        into.insert(into.end(), std::make_move_iterator(from.begin()), std::make_move_iterator(from.end()));
      };
      append(result.first_conflicts, path.answer.first_conflicts);
      append(result.outstanding, path.answer.outstanding);
      append(result.uses, path.answer.uses);
      CheckCrossingBudget(result);
    }
  } catch (const pypto::ValueError& error) {
    limitation = error.what();
    return {};
  }
  return result;
}

// Build the occurrence index only if a parent asks about order. Byte-only
// consumers do not pay this cost. All selections on a trace share the index.
class FiniteRegionOrder {
 public:
  explicit FiniteRegionOrder(std::shared_ptr<const ExactFiniteVecSync> proof) : proof_(std::move(proof)) {}

  RegionReachability Query(std::optional<size_t> activation, const RegionPayloadEvent& from,
                           const RegionPayloadEvent& to) const {
    if (!activation && proof_->cases.size() != 1) return RegionReachability::Unavailable;
    const size_t c = activation.value_or(0);
    if (c >= proof_->cases.size()) return RegionReachability::Unavailable;
    std::call_once(once_, [&] {
      cases_.resize(proof_->cases.size());
      for (size_t n = 0; n < cases_.size(); ++n) {
        const auto& trace = proof_->cases[n].occurrences;
        for (size_t i = 0; i < trace.size(); ++i) {
          const auto& occurrence = trace[i];
          RegionVisitPath visits(occurrence.frames.begin(), occurrence.frames.end());
          const bool inserted = cases_[n].emplace(Key{occurrence.cut, std::move(visits)}, i).second;
          INTERNAL_CHECK(inserted) << "Finite region repeats an original cut at the same visit";
          if (!frames_.count(occurrence.cut.get())) {
            auto& path = frames_[occurrence.cut.get()];
            for (const auto& frame : occurrence.frames) path.push_back(frame.first.get());
          }
        }
      }
    });
    const auto known = [&](const RegionPayloadEvent& event) {
      const auto path = frames_.find(event.cut.get());
      return path != frames_.end() && path->second.size() == event.visits.size() &&
             std::equal(path->second.begin(), path->second.end(), event.visits.begin(),
                        [](const ForStmt* frame, const auto& visit) { return frame == visit.first.get(); });
    };
    if (!known(from) || !known(to)) return RegionReachability::Unavailable;
    const auto& index = cases_[c];
    const auto a = index.find({from.cut, from.visits}), b = index.find({to.cut, to.visits});
    if (a == index.end() || b == index.end()) return RegionReachability::Absent;
    const bool ordered =
        (a == b && from.completion == to.completion) ||
        proof_->cases[c].order.Precedes(a->second, from.completion, b->second, to.completion);
    return ordered ? RegionReachability::Ordered : RegionReachability::Unordered;
  }

 private:
  using Key = std::pair<StmtPtr, RegionVisitPath>;
  const std::shared_ptr<const ExactFiniteVecSync> proof_;
  mutable std::once_flag once_;
  mutable std::vector<std::map<Key, size_t>> cases_;
  mutable std::map<const Stmt*, std::vector<const ForStmt*>> frames_;
};

struct RegionCrossingQueries::State {
  FunctionPtr owner;
  std::string target;
  std::optional<std::pair<int64_t, int64_t>> blocks;
  SyncParameterBounds parameters;
  std::set<size_t> isolated;
  size_t sites;
  RegionCrossingCost cost{};
  std::shared_ptr<const RegionOriginalCuts> originals{};
  bool finite_attempted = false;
  std::shared_ptr<const ExactFiniteVecSync> finite{};
  std::shared_ptr<const FiniteRegionOrder> order{};
  std::string finite_refusal{};
  using Key =
      std::tuple<std::shared_ptr<const EventfulSyncChild>, ForStmtPtr, RegionVisitPath, std::optional<size_t>,
                 MemorySpace, int64_t, int64_t, bool, RegionBoundaryQuality, PipeType, PipeMask>;
  std::map<Key, std::shared_ptr<const RegionSelection>> cache{};
};

RegionCrossingQueries::RegionCrossingQueries(FunctionPtr owner, std::string target,
                                             std::optional<std::pair<int64_t, int64_t>> blocks,
                                             SyncParameterBounds parameters, std::set<size_t> isolated,
                                             size_t site_count)
    : state_(new State{std::move(owner), std::move(target), blocks, std::move(parameters),
                       std::move(isolated), site_count}) {}
RegionCrossingQueries::RegionCrossingQueries(std::shared_ptr<const ExactFiniteVecSync> certified)
    : RegionCrossingQueries(certified->owner, {}, {}, {}, {}, 0) {
  state_->finite_attempted = true;
  state_->finite = std::move(certified);
  state_->order = std::make_shared<FiniteRegionOrder>(state_->finite);
}
RegionCrossingQueries::~RegionCrossingQueries() = default;
RegionCrossingCost RegionCrossingQueries::Cost() const { return state_->cost; }

std::shared_ptr<const RegionSelection> RegionCrossingQueries::Select(
    const RegionVisitContext& context, const RegionByteAccess& access, const RegionEntryPrefix& prefix,
    const std::shared_ptr<const EventfulSyncChild>& compact) {
  auto& s = *state_;
  ++s.cost.queries;
  if (!access.bytes || access.owner != s.owner.get() || access.space == MemorySpace::DDR ||
      access.bytes->begin < 0 || access.bytes->end < access.bytes->begin ||
      (compact &&
       (compact->Owner() != s.owner || compact->Scope() != context.scope || compact->IsSubblock()))) {
    auto refused = std::make_shared<RegionSelection>();
    refused->limitation_ = "Missing common placed local byte coordinates or mismatched child";
    return refused;
  }
  const State::Key key{compact,        context.scope,       context.enclosing, context.activation,
                       access.space,   access.bytes->begin, access.bytes->end, access.write,
                       access.quality, prefix.source,       prefix.pending};
  const auto hit = s.cache.find(key);
  if (hit != s.cache.end()) {
    ++s.cost.cache_hits;
    return hit->second;
  }
  auto answer = std::make_shared<RegionSelection>();
  answer->context_ = context;
  if (!s.originals) s.originals = std::make_shared<RegionOriginalCuts>(s.owner->body_);
  if (!ConcreteContext(*s.originals, context)) {
    answer->limitation_ = "Expected the complete concrete enclosing visit path of the original scope";
    return answer;
  }
  if (compact && context.enclosing.empty() && !context.activation) {
    answer->boundary_ = QueryExactRegionBytes(*compact, access, prefix);
    if (answer->boundary_.quality != RegionBoundaryQuality::Unknown) {
      answer->coordinates_ = s.originals;
      answer->compact_ = compact;
      answer->provider_ = RegionSelectorProvider::Compact;
    }
  }
  if (answer->boundary_.quality != RegionBoundaryQuality::Exact && s.owner->func_type_ == FunctionType::AIV) {
    if (s.sites > 256) {
      answer->limitation_ = "Finite region query exceeds the retained-reader 256-site budget";
      ++s.cost.site_budget_refusals;
      return answer;
    }
    if (!s.finite_attempted) {
      s.finite_attempted = true;
      ++s.cost.finite_builds;
      try {
        s.finite = std::make_shared<ExactFiniteVecSync>(
            AnalyzeExactFiniteVecSync(s.owner, s.target, s.blocks, s.parameters, s.isolated, true));
        s.order = std::make_shared<FiniteRegionOrder>(s.finite);
      } catch (const ValueError& error) {
        s.finite_refusal = error.what();
      }
    }
    if (s.finite) {
      auto finite = FiniteCrossing(*s.finite, access, prefix, context, *s.originals, s.cost.trace_visits,
                                   answer->limitation_);
      if (finite.quality != RegionBoundaryQuality::Unknown) {
        answer->boundary_ = std::move(finite);
        answer->provider_ = RegionSelectorProvider::FiniteVec;
        answer->finite_order_ = s.order;
        answer->compact_.reset();
      }
    }
  }
  if (answer->boundary_.quality != RegionBoundaryQuality::Exact && answer->limitation_.empty()) {
    answer->limitation_ = s.finite_refusal.empty()
                              ? "Requested exact storage selectors unavailable in this context"
                              : s.finite_refusal;
  }
  // Bound retained fact storage independently of query eligibility.
  if (s.cache.size() < 32 && answer->provider_ != RegionSelectorProvider::Unavailable)
    s.cache.emplace(key, answer);
  return answer;
}

RetainedRegionSelection RegionCrossingQueries::Retained(const ConservativeSyncChildEntry& child,
                                                        const RegionStorageDomains& domains,
                                                        const RegionByteAccess& access,
                                                        const RegionEntryPrefix& prefix,
                                                        bool request_exact_exit) {
  RetainedRegionSelection result{
      QueryConservativeChildBytes(state_->owner.get(), child, domains, access, prefix), {}};
  if (request_exact_exit && result.closed.quality != RegionBoundaryQuality::Unknown && child.scope) {
    result.exit = Select({child.scope, {}}, access, prefix, child.eventful);
  }
  return result;
}

namespace {
bool ConcreteEvent(const RegionPayloadEvent& e, const RegionVisitContext& context) {
  return e.cut && InRegion(e.visits, context) &&
         std::all_of(e.visits.begin(), e.visits.end(),
                     [](const auto& f) { return f.first && f.second && *f.second >= 0; });
}

std::optional<Occurrence> FindCompactEvent(const CompactSyncView& view, const RegionPayloadEvent& event,
                                           bool& known) {
  const auto& input = view.State().input;
  if (input.region_tree) return {};
  const auto call = transform_utils::GetCallFromStmt(event.cut);
  for (size_t r = 0; r < input.segments.size(); ++r) {
    const auto& seg = input.segments[r];
    if (!seg.nested_frames.empty() || event.visits.size() != size_t(bool(seg.original_loop)) ||
        (seg.original_loop && event.visits.front().first != seg.original_loop))
      continue;
    const auto visit = seg.original_loop ? *event.visits.front().second : 0;
    for (size_t i = 0; i < seg.sites.size(); ++i) {
      const auto& site = seg.sites[i];
      if (!call || site.initialization_scope || (call != site.original && call != site.continuation))
        continue;
      known = true;
      if (visit < seg.count && call == (visit && site.continuation ? site.continuation : site.original))
        return Occurrence{r, visit, i};
    }
  }
  return {};
}
}  // namespace

RegionReachability RegionSelection::Ordered(const RegionPayloadEvent& from,
                                            const RegionPayloadEvent& to) const {
  if (!ConcreteEvent(from, context_) || !ConcreteEvent(to, context_)) return RegionReachability::Unavailable;
  if (finite_order_) return finite_order_->Query(context_.activation, from, to);
  if (compact_) {
    if (!coordinates_->guards.count(from.cut.get()) || !coordinates_->guards.count(to.cut.get()))
      return RegionReachability::Unavailable;
    const auto& view = compact_->ExactAnalysis();
    bool known_a = false, known_b = false;
    const auto a = FindCompactEvent(view, from, known_a), b = FindCompactEvent(view, to, known_b);
    if (!known_a || !known_b) return RegionReachability::Unavailable;
    if (!a || !b) return RegionReachability::Absent;
    const bool ordered =
        (a == b && from.completion == to.completion) || view.Precedes(*a, from.completion, *b, to.completion);
    return ordered ? RegionReachability::Ordered : RegionReachability::Unordered;
  }
  return RegionReachability::Unavailable;
}

RegionStorageDomains IndexRegionStorageDomains(const std::vector<ConservativeStorageDomain>& catalog) {
  RegionStorageDomains domains;
  for (const auto& domain : catalog) {
    domains.emplace(std::make_pair(domain.space, domain.id), &domain);
  }
  return domains;
}

RegionByteAccess ConservativeRegionAccess(const Function* owner, const ConservativeAccessFact& fact,
                                          const RegionStorageDomains& domains) {
  const auto [space, pipe, write, id] = fact;
  const auto found = domains.find({space, id});
  const auto extent = found == domains.end() ? std::nullopt : found->second->enclosure;
  const auto partition = domains.lower_bound({MemorySpace::DDR, 0});
  const auto* basis =
      space == MemorySpace::DDR && partition != domains.end() && partition->first.first == MemorySpace::DDR
          ? partition->second
          : nullptr;
  const auto alias_class = basis && found != domains.end() ? id : 0;
  return {owner, space, extent, write, RegionBoundaryQuality::Enclosure, alias_class, basis};
}

PipeMask AuthorizesLocalRegionCompletion(const StmtPtr& cut, const CallPtr& operation, FunctionType core,
                                         const backend::LocalSyncExecutionContract& execution) {
  if (!As<EvalStmt>(cut) || transform_utils::GetCallFromStmt(cut) != operation || !operation) {
    return 0;
  }
  if (!(cross_core_pipe::IsHardMixedSyncAll(operation) && execution.hard_mix_completes_local_pipes) &&
      !(IsOp(operation, "system.fence") && operation->args_.empty() && operation->kwargs_.empty() &&
        operation->attrs_.empty() && core == FunctionType::AIV &&
        execution.vector_gm_fence_completes_local_pipes)) {
    return 0;
  }
  PipeMask local = 0;
  for (size_t i = 0; i < kPhysicalPipeCount; ++i) {
    const auto pipe = static_cast<PipeType>(i);
    if (execution.is_local_pipe(core, pipe)) {
      local |= PipeToMask(pipe);
    }
  }
  return local;
}

RegionByteBoundary QueryConservativeSiteBytes(const ConservativeSyncSite& site,
                                              const RegionStorageDomains& domains,
                                              const RegionByteAccess& incoming) {
  ByteBoundaryProvider provider{{}, {}, RegionBoundaryQuality::Enclosure};
  const auto add = [&](const RegionByteAccess& access, PipeType pipe) {
    const BytePort port{{access, pipe, site.operation, site.cut, std::nullopt, nullptr, false,
                         RegionOverlap::Unknown, RegionCompletion::Unknown},
                        access.write};
    provider.entry.push_back(port);
    provider.exit.push_back(port);
  };
  if (incoming.space != MemorySpace::DDR && !site.local_crossing_effects.empty()) {
    for (const auto& effect : site.local_crossing_effects) {
      if (effect.space != incoming.space) {
        continue;
      }
      if (effect.read) {
        add({incoming.owner, effect.space, effect.possible, false, RegionBoundaryQuality::Enclosure},
            effect.pipe);
      }
      if (effect.write) {
        add({incoming.owner, effect.space, effect.possible, true, RegionBoundaryQuality::Enclosure},
            effect.pipe);
      }
    }
  } else {
    for (const auto& effect : site.effects) {
      add(ConservativeRegionAccess(incoming.owner, effect, domains), std::get<1>(effect));
    }
  }
  return Query(provider, incoming, {PipeType::ALL, 0});
}

namespace {

bool IsEmptyLiteralLoop(const ForStmtPtr& loop) {
  const auto start = As<ConstInt>(loop->start_), stop = As<ConstInt>(loop->stop_),
             step = As<ConstInt>(loop->step_);
  const auto iv_type = As<ScalarType>(loop->loop_var_->GetType());
  if (!iv_type || iv_type->dtype_ != DataType::INDEX) {
    return false;
  }
  return start && stop && step && start->dtype() == DataType::INDEX && stop->dtype() == DataType::INDEX &&
         step->dtype() == DataType::INDEX && step->value_ > 0 && start->value_ >= stop->value_;
}

// A cut's byte hull encloses every visit. Narrowing a modular slot is legal
// only using the resolver's absolute partition and the matching frame digit.
std::optional<ByteWindow> PlacedSlotWindow(const ConservativeLocalByteEffect& footprint,
                                           const std::vector<RegionByteFact::Visit>& visits,
                                           const ForStmt* phase_frame, std::optional<RegionReadPhase> phase) {
  if (!footprint.slot) {
    return std::nullopt;
  }
  const auto& fiber = *footprint.slot;
  const auto& basis = fiber.basis;
  if (fiber.kind != IterationFiber::Kind::ModularSlot || fiber.symbolic_base || fiber.modulus <= 0 ||
      basis.space != footprint.space || basis.kind != IterationFiberBasis::Kind::SlotPartition ||
      basis.slot_stride <= 0 || !footprint.possible) {
    return std::nullopt;
  }
  const auto digit = std::find_if(visits.begin(), visits.end(), [&](const auto& visit) {
    return visit.frame == fiber.frame && visit.ordinal;
  });
  std::optional<int64_t> ordinal;
  if (digit != visits.end()) {
    ordinal = digit->ordinal;
  } else if (phase && fiber.frame == phase_frame && phase->period % fiber.modulus == 0) {
    // The original frame ordinal belongs to this residue class. Because
    // the phase period is divisible by the slot modulus, every occurrence
    // in the class maps to the same placed byte window.
    ordinal = phase->residue;
  }
  if (!ordinal) {
    return std::nullopt;
  }
  const auto residue = (__int128(fiber.coeff) * *ordinal + fiber.offset) % fiber.modulus;
  const auto start =
      __int128(basis.byte_origin) + (residue < 0 ? residue + fiber.modulus : residue) * basis.slot_stride;
  const auto end = start + basis.slot_stride;
  if (start < 0 || end > std::numeric_limits<int64_t>::max()) {
    return std::nullopt;
  }
  const auto lower = std::max(static_cast<int64_t>(start), footprint.possible->begin);
  const auto upper = std::min(static_cast<int64_t>(end), footprint.possible->end);
  return lower < upper ? std::make_optional(ByteWindow{lower, upper}) : std::nullopt;
}

class StructuredCrossing {
 public:
  StructuredCrossing(const FunctionPtr& owner, const RegionSiteIndex& sites,
                     const RegionStorageDomains& domains, const RegionByteAccess& incoming,
                     const std::string& target, const ImportedLocalSync* imported, const ForStmt* phase_frame,
                     std::optional<RegionReadPhase> phase)
      : owner_(owner),
        sites_(sites),
        domains_(domains),
        incoming_(incoming),
        target_(target),
        imported_(imported),
        phase_frame_(phase_frame),
        phase_(phase) {}

  RegionByteBoundary Run(const StmtPtr& scope) {
    CrossingState state;
    if (phase_) {
      visits_.push_back({phase_frame_, std::nullopt});
    }
    if (incoming_.owner != owner_.get() || !Visit(scope, state, nullptr, 0)) {
      return {};
    }
    return std::move(state.answer);
  }

 private:
  static constexpr int64_t kMaxFiniteVisits = 32;

  bool Visit(const ControlFlowBodyPtr& body, CrossingState& state, std::shared_ptr<const RegionGuard> guard,
             size_t depth) {
    if (std::any_of(body->yield_values_.begin(), body->yield_values_.end(),
                    transform_utils::ExprContainsCallLike)) {
      return false;
    }
    // Every region owns a flat sequence. Charge its statements at the depth of
    // the arm or loop body, so this mandatory container adds no nesting level.
    for (const auto& statement : body->stmts_->stmts_) {
      if (!Visit(statement, state, guard, depth)) return false;
    }
    return true;
  }

  bool Visit(const StmtPtr& cut, CrossingState& state, std::shared_ptr<const RegionGuard> guard,
             size_t depth) {
    if (!cut) {
      return true;
    }
    if (depth >= 32 || work_ == 0) {
      return false;
    }
    --work_;
    if (const auto sequence = As<SeqStmts>(cut)) {
      for (const auto& statement : sequence->stmts_) {
        if (!Visit(statement, state, guard, depth + 1)) {
          return false;
        }
      }
      return true;
    }
    if (const auto branch = As<IfStmt>(cut)) {
      return Branch(branch, state, std::move(guard), depth + 1);
    }
    if (const auto loop = As<ForStmt>(cut)) {
      return Loop(loop, state, std::move(guard), depth + 1);
    }
    if (const auto found = sites_.find(cut.get()); found != sites_.end()) {
      Site(*found->second, state, std::move(guard));
      return true;
    }
    const auto call = transform_utils::GetCallFromStmt(cut);
    if (call) {
      return NonPayload(cut, call, state, std::move(guard));
    }
    using transform_utils::ExprContainsCallLike;
    const auto pure = [](const auto& values) {
      return std::none_of(values.begin(), values.end(), ExprContainsCallLike);
    };
    if (const auto assignment = As<AssignStmt>(cut)) {
      return !ExprContainsCallLike(assignment->value_);
    }
    if (const auto terminal = As<ReturnStmt>(cut)) {
      return pure(terminal->value_);
    }
    return false;
  }

  bool Branch(const IfStmtPtr& branch, CrossingState& state, std::shared_ptr<const RegionGuard> guard,
              size_t depth) {
    if (transform_utils::ExprContainsCallLike(branch->condition_)) {
      return false;
    }
    const auto taken = std::make_shared<RegionGuard>(RegionGuard{guard, branch->condition_, true});
    const auto bypass = std::make_shared<RegionGuard>(RegionGuard{guard, branch->condition_, false});
    if (const auto condition = As<ConstBool>(FiniteScalarValue(branch->condition_, scalars_))) {
      return condition->value_ ? Visit(branch->then_body_, state, taken, depth)
                               : Visit(branch->else_body_, state, bypass, depth);
    }
    auto alternative = state;
    const auto entry = state;
    if (!Visit(branch->then_body_, state, taken, depth) ||
        !Visit(branch->else_body_, alternative, bypass, depth)) {
      return false;
    }
    state.Join(std::move(alternative), entry);
    return true;
  }

  bool Loop(const ForStmtPtr& loop, CrossingState& state, std::shared_ptr<const RegionGuard> guard,
            size_t depth) {
    if (loop->kind_ != ForKind::Sequential || transform_utils::ExprContainsCallLike(loop->start_) ||
        transform_utils::ExprContainsCallLike(loop->stop_) ||
        transform_utils::ExprContainsCallLike(loop->step_) ||
        std::any_of(loop->iter_args_.begin(), loop->iter_args_.end(), [](const IterArgPtr& iter) {
          return transform_utils::ExprContainsCallLike(iter->initValue_);
        })) {
      return false;
    }
    if (IsEmptyLiteralLoop(loop)) {
      return true;
    }
    if (const auto frame = LiteralIndexLoop::From(loop.get(), kMaxFiniteVisits)) {
      for (int64_t i = 0; i < frame->count; ++i) {
        visits_.push_back({loop.get(), i});
        scalars_.emplace(loop->loop_var_.get(), frame->At(i, loop->span_));
        const bool covered = Visit(loop->body_, state, guard, depth);
        scalars_.erase(loop->loop_var_.get());
        visits_.pop_back();
        if (!covered) {
          return false;
        }
      }
      return true;
    }
    // No following visit may retire debt from this union: the exact phase
    // and the trip count are not known at this boundary.
    const auto entry = state;
    auto visit = state;
    visits_.push_back({loop.get(), std::nullopt});
    const bool covered = Visit(loop->body_, visit, std::move(guard), depth);
    visits_.pop_back();
    if (!covered) {
      return false;
    }
    for (size_t i = entry.answer.uses.size(); i < visit.answer.uses.size(); ++i) {
      const auto& use = visit.answer.uses[i];
      if (incoming_.write || use.access.write) {
        state.answer.first_conflicts.push_back(use);
      }
      state.answer.outstanding.push_back(use);
    }
    if (visit.AddsCrossingFacts(entry)) {
      state.answer.quality = RegionBoundaryQuality::Enclosure;
    }
    state.answer.uses = std::move(visit.answer.uses);
    state.answer.native_completions = std::move(visit.answer.native_completions);
    state.answer.may_execute_opaque |= visit.answer.may_execute_opaque;
    CheckCrossingBudget(state.answer);
    return true;
  }

  void Site(const ConservativeSyncSite& site, CrossingState& state,
            std::shared_ptr<const RegionGuard> guard) {
    if (imported_) {
      const auto found = imported_->calls.find(site.operation.get());
      if (found != imported_->calls.end() && found->second.statement == site.cut.get()) {
        state.answer.may_execute_opaque |= found->second.HasOpaqueProtocol() ||
                                           found->second.has_implicit_effects ||
                                           found->second.authored_prefix_delivery.has_value();
      }
    }
    if (site.buffer_operation) {
      const auto& implementation = site.buffer_operation->Implementation();
      state.answer.may_execute_opaque |=
          !implementation.Claims().empty() || !implementation.ImplicitEffects().empty();
    }
    std::vector<CrossingState::Effect> effects;
    const auto add = [&](const RegionByteAccess& access, PipeType pipe, std::optional<ByteWindow> written) {
      effects.push_back({{access, pipe, site.operation, site.cut, std::nullopt, guard, !visits_.empty(),
                          RegionOverlap::Unknown, RegionCompletion::Unknown, visits_},
                         written});
    };
    for (const auto& effect : site.local_crossing_effects) {
      if (effect.space != incoming_.space) {
        continue;
      }
      const auto slot = PlacedSlotWindow(effect, visits_, phase_frame_, phase_);
      const auto window = slot ? slot : effect.possible;
      // A slot hull can include padding and a narrow or boxed view. Use
      // it for separation, but credit only the resolver's definite bytes.
      if (effect.read) {
        add({owner_.get(), effect.space, window, false, RegionBoundaryQuality::Enclosure}, effect.pipe,
            std::nullopt);
      }
      if (effect.write) {
        add({owner_.get(), effect.space, window, true, RegionBoundaryQuality::Enclosure}, effect.pipe,
            effect.definite_write);
      }
    }
    for (const auto& effect : site.effects) {
      const auto [space, pipe, write, domain] = effect;
      if (space != incoming_.space || (space != MemorySpace::DDR && !site.local_crossing_effects.empty())) {
        continue;
      }
      add(ConservativeRegionAccess(owner_.get(), effect, domains_), pipe, std::nullopt);
    }
    state.Observe(std::move(effects), incoming_, {PipeType::ALL, 0});
  }

  bool NonPayload(const StmtPtr& cut, const CallPtr& call, CrossingState& state,
                  std::shared_ptr<const RegionGuard> guard) const {
    const auto found = imported_ ? imported_->calls.find(call.get()) : ImportedLocalCuts::const_iterator{};
    if (imported_ && found != imported_->calls.end() && found->second.statement == cut.get() &&
        !found->second.pipe && found->second.effects.empty() && !found->second.has_implicit_effects) {
      state.answer.may_execute_opaque |=
          found->second.HasOpaqueProtocol() || found->second.authored_prefix_delivery.has_value();
      if (found->second.local_completion == ImportedLocalCut::LocalCompletion::Drain) {
        const auto pipes = AuthorizesLocalRegionCompletion(
            cut, call, owner_->func_type_, backend::RequireLocalSyncExecutionContract(target_));
        if (!pipes) {
          return false;
        }
        state.Drain({cut, pipes, std::move(guard), visits_});
      }
      return true;
    }
    return backend::QualifyBufferSyncNonPayload(call, target_).has_value();
  }

  const FunctionPtr& owner_;
  const RegionSiteIndex& sites_;
  const RegionStorageDomains& domains_;
  const RegionByteAccess& incoming_;
  const std::string& target_;
  const ImportedLocalSync* imported_;
  const ForStmt* phase_frame_;
  std::optional<RegionReadPhase> phase_;
  size_t work_ = 4096;
  FiniteScalarFacts scalars_;
  std::vector<RegionByteFact::Visit> visits_;
};

}  // namespace

RegionByteBoundary QueryStructuredRegionBytes(const FunctionPtr& owner, const StmtPtr& scope,
                                              const RegionSiteIndex& sites,
                                              const RegionStorageDomains& domains,
                                              const RegionByteAccess& incoming, const std::string& target,
                                              const ImportedLocalSync* imported, const ForStmt* phase_frame,
                                              std::optional<RegionReadPhase> phase) {
  if (!owner || incoming.owner != owner.get() || (imported && imported->owner != owner) ||
      (incoming.bytes && (incoming.bytes->begin < 0 || incoming.bytes->end < incoming.bytes->begin)) ||
      (phase &&
       (!phase_frame || phase->period <= 0 || phase->residue < 0 || phase->residue >= phase->period))) {
    return {};
  }
  try {
    return StructuredCrossing(owner, sites, domains, incoming, target, imported, phase_frame, phase)
        .Run(scope);
  } catch (const pypto::ValueError&) {
    return {};
  }
}

namespace {

bool IsReaderFormal(const FunctionPtr& owner, const ExprPtr& value) {
  return std::find(owner->params_.begin(), owner->params_.end(), value) != owner->params_.end();
}

bool ReadyReaderGate(const FunctionPtr& owner, const ExprPtr& value) {
  return As<ConstBool>(value) || (GetScalarDtype(value) == DataType::BOOL && IsReaderFormal(owner, value));
}

std::optional<RegionReaderRepeat> PeriodicReaderRepeat(const FunctionPtr& owner, const ForStmtPtr& loop,
                                                       const ExprPtr& condition, bool bypassed = false) {
  ExprPtr gate, recurrence = condition;
  if (const auto conjunction = As<And>(condition)) {
    if (ReadyReaderGate(owner, conjunction->left_)) {
      gate = conjunction->left_;
      recurrence = conjunction->right_;
    } else if (ReadyReaderGate(owner, conjunction->right_)) {
      gate = conjunction->right_;
      recurrence = conjunction->left_;
    }
  }
  if (!ReadRegionPhase(loop, recurrence)) {
    return std::nullopt;
  }
  const auto equality = As<Eq>(recurrence);
  const auto residue = equality->right_;
  const auto period = As<FloorMod>(equality->left_)->right_;
  const auto& span = loop->span_;
  if (bypassed) {
    const auto zero = loop->start_, one = loop->step_;
    const auto two = std::make_shared<ConstInt>(2, DataType::INDEX, span);
    const auto every_visit = MakeLt(zero, loop->stop_, span);
    ExprPtr periodic_present = std::make_shared<ConstBool>(false, span);
    if (As<ConstInt>(period)->value_ > 1) {
      periodic_present = MakeLt(As<ConstInt>(residue)->value_ == 0 ? one : zero, loop->stop_, span);
    }
    // At a bypassed visit, either it is the final visit or the final visit
    // is taken. A nontrivial period cannot take two adjacent visits.
    const auto next = MakeAdd(loop->loop_var_, one, span);
    auto next_taken = MakeEq(MakeFloorMod(next, period, span), residue, span);
    if (gate) {
      next_taken = MakeAnd(gate, next_taken, span);
      periodic_present = MakeOr(MakeAnd(MakeNot(gate, span), every_visit, span), periodic_present, span);
    }
    const auto penultimate = MakeEq(loop->loop_var_, MakeSub(loop->stop_, two, span), span);
    const auto final = MakeGe(loop->loop_var_, MakeSub(loop->stop_, one, span), span);
    return RegionReaderRepeat{MakeOr(final, MakeAnd(penultimate, next_taken, span), span), periodic_present};
  }
  auto present = MakeLt(residue, loop->stop_, span);
  if (gate) {
    present = MakeAnd(gate, present, span);
  }
  // A taken capture has a positive stop, so subtracting one positive
  // period is defined at this cut even for the maximum INDEX stop.
  return RegionReaderRepeat{MakeGe(loop->loop_var_, MakeSub(loop->stop_, period, span), span), present};
}

std::optional<RegionReaderRepeat> FiniteReaderRepeat(const ForStmtPtr& loop, const ExprPtr& condition) {
  constexpr int64_t kMaxReaderVisits = 32;
  const auto frame = LiteralIndexLoop::From(loop.get(), kMaxReaderVisits);
  auto absent = std::make_shared<ConstBool>(false, loop->span_);
  if (!frame) {
    return IsEmptyLiteralLoop(loop) ? std::make_optional(RegionReaderRepeat{absent, absent}) : std::nullopt;
  }
  const auto& span = loop->span_;
  for (int64_t ordinal = frame->count; ordinal > 0; --ordinal) {
    const auto visit = frame->At(ordinal - 1, span);
    const auto active = As<ConstBool>(FiniteScalarValue(condition, {{loop->loop_var_.get(), visit}}));
    if (!active) {
      return std::nullopt;
    }
    if (active->value_) {
      return RegionReaderRepeat{MakeEq(loop->loop_var_, visit, span),
                                std::make_shared<ConstBool>(true, span)};
    }
  }
  return RegionReaderRepeat{absent, absent};
}

}  // namespace

std::optional<RegionReadPhase> ReadRegionPhase(const ForStmtPtr& loop, const ExprPtr& condition) {
  const auto equality = As<Eq>(condition);
  const auto remainder = equality ? As<FloorMod>(equality->left_) : nullptr;
  const auto residue = equality ? As<ConstInt>(equality->right_) : nullptr;
  const auto period = remainder ? As<ConstInt>(remainder->right_) : nullptr;
  if (!remainder || remainder->left_ != loop->loop_var_ || !period || !residue || period->value_ <= 0 ||
      residue->value_ < 0 || residue->value_ >= period->value_ || period->dtype() != DataType::INDEX ||
      residue->dtype() != DataType::INDEX) {
    return std::nullopt;
  }
  return RegionReadPhase{period->value_, residue->value_};
}

ExprPtr RegionPhaseCondition(const ForStmtPtr& loop, const RegionReadPhase& phase) {
  const auto& span = loop->span_;
  const auto period = std::make_shared<ConstInt>(phase.period, DataType::INDEX, span);
  const auto residue = std::make_shared<ConstInt>(phase.residue, DataType::INDEX, span);
  return MakeEq(MakeFloorMod(loop->loop_var_, period, span), residue, span);
}

std::optional<RegionReaderRepeat> ProveRegionReaderRepeat(const FunctionPtr& owner, const ForStmtPtr& parent,
                                                          const ForStmtPtr& loop, const ExprPtr& condition,
                                                          RegionReaderArms arms,
                                                          std::optional<RegionReadPhase> slot_phase) {
  const auto start = As<ConstInt>(loop->start_), step = As<ConstInt>(loop->step_);
  if (loop->kind_ != ForKind::Sequential || !start || !step || start->dtype() != DataType::INDEX ||
      step->dtype() != DataType::INDEX || GetScalarDtype(loop->loop_var_) != DataType::INDEX ||
      GetScalarDtype(loop->stop_) != DataType::INDEX || transform_utils::ExprContainsCallLike(condition)) {
    return std::nullopt;
  }
  const bool compact_coordinates =
      start->value_ == 0 && step->value_ == 1 &&
      (As<ConstInt>(loop->stop_) || loop->stop_ == parent->loop_var_ || IsReaderFormal(owner, loop->stop_));
  const auto& span = loop->span_;
  const bool both_arms = arms == RegionReaderArms::Both;
  if (!compact_coordinates) {
    if (slot_phase) {
      return std::nullopt;
    }
    try {
      auto active = both_arms ? std::make_shared<ConstBool>(true, span) : condition;
      if (arms == RegionReaderArms::Bypassed) {
        active = MakeNot(condition, span);
      }
      return FiniteReaderRepeat(loop, active);
    } catch (const pypto::ValueError&) {
      return std::nullopt;
    }
  }
  if (slot_phase) {
    const auto phase = RegionPhaseCondition(loop, *slot_phase);
    auto repeat = PeriodicReaderRepeat(owner, loop, phase);
    if (!repeat || (!both_arms && !ReadyReaderGate(owner, condition))) {
      return std::nullopt;
    }
    // Logical capture is under the placed phase. The physical binder
    // strips that token-only branch, so publication must carry the phase
    // along with the final-period bound.
    repeat->last_visit = MakeAnd(phase, repeat->last_visit, span);
    if (!both_arms) {
      const auto active = arms == RegionReaderArms::Bypassed ? MakeNot(condition, span) : condition;
      repeat->present = MakeAnd(active, repeat->present, span);
    }
    return repeat;
  }
  if (both_arms || ReadyReaderGate(owner, condition)) {
    auto present = MakeLt(start, loop->stop_, span);
    if (!both_arms) {
      const auto active = arms == RegionReaderArms::Bypassed ? MakeNot(condition, span) : condition;
      present = MakeAnd(active, present, span);
    }
    return RegionReaderRepeat{MakeGe(loop->loop_var_, MakeSub(loop->stop_, step, span), span), present};
  }
  if (const auto periodic =
          PeriodicReaderRepeat(owner, loop, condition, arms == RegionReaderArms::Bypassed)) {
    return periodic;
  }
  try {
    const auto active = arms == RegionReaderArms::Bypassed ? MakeNot(condition, span) : condition;
    return FiniteReaderRepeat(loop, active);
  } catch (const pypto::ValueError&) {
    return std::nullopt;
  }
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
    return ConservativeRegionAccess(owner, fact, domains);
  };
  for (const auto& use : child.boundary.uses) {
    for (const auto& effect : use.effects) {
      const auto operation = transform_utils::GetCallFromStmt(use.cut);
      const auto storage = bytes(effect);
      std::vector<RegionByteFact::Visit> visits;
      if (use.frame) {
        visits.push_back({use.frame, std::nullopt});
      }
      const RegionByteFact fact{storage,
                                use.destination,
                                operation,
                                use.cut,
                                std::nullopt,
                                use.guard,
                                use.frame != nullptr,
                                RegionOverlap::Unknown,
                                RegionCompletion::Unknown,
                                std::move(visits)};
      provider.entry.push_back({fact, storage.write, use.acquired});
      if (child.boundary.exit_effects.count(effect)) {
        // A retained effect can be issued at any of these original cuts
        // or visits. The enclosing projection cannot select just one.
        provider.exit.push_back({fact, storage.write});
      }
    }
  }
  auto answer = Query(provider, incoming, prefix);
  if (child.eventful) {
    answer.event_directions = child.eventful->ResourceDirections();
  }
  return answer;
}
RegionByteBoundary QueryConservativeRegionBytes(const ConservativeSyncAnalysis& analysis, size_t child_index,
                                                const RegionByteAccess& incoming,
                                                const RegionEntryPrefix& prefix) {
  if (child_index >= analysis.ChildEntries().size()) return {};
  return QueryConservativeChildBytes(analysis.Function().get(), analysis.ChildEntries()[child_index],
                                     IndexRegionStorageDomains(analysis.StorageDomains()), incoming, prefix);
}
}  // namespace pypto::ir::sync
