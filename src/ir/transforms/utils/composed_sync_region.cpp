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

#include "src/ir/transforms/utils/composed_sync_region.h"

#include <algorithm>
#include <atomic>
#include <limits>
#include <map>
#include <set>
#include <tuple>
#include <utility>

#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/core/logging.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/transforms/base/visitor.h"

namespace pypto::ir::sync {
namespace {

using Ord = NumericalOrdinal;

constexpr size_t kMaxComposedPartitionCuts = 512;

size_t AllocateLeafId() {
  static std::atomic<size_t> next_id{1};
  return next_id.fetch_add(1, std::memory_order_relaxed);
}

void ObservePipe(NumericalNode& node, PipeType pipe, Ord first, Ord last) {
  const auto p = static_cast<size_t>(pipe);
  CHECK(p < kPipeCount) << "Unknown pipe at composed region boundary";
  if (!node.first[p]) node.first[p] = first;
  node.last[p] = last;
}

bool SiteWaitsOnPipe(const ConservativeSyncSite& site, PipeType pipe) {
  return std::find(site.source_pipes.begin(), site.source_pipes.end(), pipe) != site.source_pipes.end() ||
         std::find(site.required_source_pipes.begin(), site.required_source_pipes.end(), pipe) !=
             site.required_source_pipes.end();
}

bool SitesConflict(const ConservativeSyncSite& a, const ConservativeSyncSite& b) {
  for (const auto& [space_a, pipe_a, write_a, dom_a] : a.effects) {
    for (const auto& [space_b, pipe_b, write_b, dom_b] : b.effects) {
      if (space_a != space_b) continue;
      if (!write_a && !write_b) continue;
      if (dom_a == 0 || dom_b == 0 || dom_a == dom_b) return true;
    }
  }
  return false;
}

size_t FindCompactSegmentIndex(const EventfulSyncChild& child) {
  const auto& input = child.ExactAnalysis().State().input;
  CHECK(!input.region_tree &&
        CompactLocalRegionPrecision(child.ExactAnalysis()) == RegionBoundaryQuality::Exact)
      << "Compact child lacks exact exported local geometry";
  std::optional<size_t> frame;
  for (size_t i = 0; i < input.segments.size(); ++i) {
    const auto& s = input.segments[i];
    if (s.sites.empty()) continue;
    CHECK(!frame && s.original_loop == child.Scope() && s.count > 0 && s.nested_frames.empty())
        << "Composed compact child requires one nonempty compact visit frame";
    frame = i;
  }
  CHECK(frame) << "No compact original issues in composed child";
  return *frame;
}

// Retained payloads live in ChildEntries(), outside the ordinary site index. A
// whole eventful loop has an original-cut provider. A slice or enclosing scope
// needs a composite provider before it can be represented as a single leaf.
std::shared_ptr<const EventfulSyncChild> SelectRetainedRegion(const ConservativeSyncAnalysis& analysis,
                                                             const StmtPtr& scope) {
  if (analysis.ChildEntries().empty()) return nullptr;
  class Statements : public IRVisitor {
   public:
    std::set<const Stmt*> cuts;
    void VisitStmt(const StmtPtr& stmt) override {
      if (stmt && cuts.insert(stmt.get()).second) IRVisitor::VisitStmt(stmt);
    }
    void VisitExpr(const ExprPtr&) override {}
  };
  Statements retained;
  for (const auto& child : analysis.ChildEntries()) {
    if (child.eventful && !child.IsSubblockSlice() && child.scope == scope) return child.eventful;
    if (child.IsSubblockSlice()) {
      for (size_t i = child.window_begin; i < child.window_end; ++i) {
        retained.VisitStmt(child.window_seq->stmts_.at(i));
      }
    } else {
      retained.VisitStmt(child.scope);
    }
  }
  Statements requested;
  requested.VisitStmt(scope);
  for (const auto* cut : requested.cuts) {
    CHECK(!retained.cuts.count(cut))
        << "Conservative region intersects a retained child without a complete original-cut provider";
  }
  return nullptr;
}

struct ConservativeSiteRecord {
  const ConservativeSyncSite* site;
  std::vector<ForStmtPtr> frames;
  const ControlFlowBody* enclosing_body = nullptr;
};

void CollectConservativeSitesInScope(const StmtPtr& stmt, const RegionSiteIndex& site_index,
                                     std::vector<ForStmtPtr>& frames, const ControlFlowBody* enclosing_body,
                                     std::vector<ConservativeSiteRecord>& out) {
  if (!stmt) return;
  if (const auto seq = As<SeqStmts>(stmt)) {
    for (const auto& s : seq->stmts_) {
      CollectConservativeSitesInScope(s, site_index, frames, enclosing_body, out);
    }
    return;
  }
  if (const auto loop = As<ForStmt>(stmt)) {
    frames.push_back(loop);
    if (loop->body_ && loop->body_->stmts_) {
      CollectConservativeSitesInScope(loop->body_->stmts_, site_index, frames, loop->body_.get(), out);
    }
    frames.pop_back();
    return;
  }
  if (const auto branch = As<IfStmt>(stmt)) {
    if (branch->then_body_ && branch->then_body_->stmts_) {
      CollectConservativeSitesInScope(branch->then_body_->stmts_, site_index, frames,
                                      branch->then_body_.get(), out);
    }
    if (branch->HasElse() && branch->else_body_ && branch->else_body_->stmts_) {
      CollectConservativeSitesInScope(branch->else_body_->stmts_, site_index, frames,
                                      branch->else_body_.get(), out);
    }
    return;
  }
  if (const auto it = site_index.find(stmt.get()); it != site_index.end()) {
    // DDR alias classes come from site.effects. A local byte hull cannot
    // substitute for them in either partition discovery or boundary queries.
    for (const auto& effect : it->second->local_crossing_effects) {
      CHECK(effect.space != MemorySpace::DDR) << "Conservative local byte effect cannot describe DDR";
    }
    out.push_back({it->second, frames, enclosing_body});
  }
}

void RetainPortEvent(NumericalNode& node, Ord ord) {
  node.retained_ports.emplace(ord, false);
  node.retained_ports.emplace(ord, true);
}

void RecordConservativePort(ConservativeCellPorts& ports, PipeType pipe, Ord ord, bool write,
                            bool is_entry, bool is_exit, bool unconditional) {
  auto add_entry = [&](std::vector<ConservativePortEntry>& list) {
    if (!list.empty() && list.back().unconditional) return;
    if (!list.empty() && list.back().ord == ord) {
      list.back().unconditional = list.back().unconditional || unconditional;
      return;
    }
    list.push_back({ord, unconditional});
  };
  auto add_exit = [&](std::vector<ConservativePortEntry>& list) {
    if (unconditional) {
      list.clear();
      list.push_back({ord, true});
      return;
    }
    if (!list.empty() && list.back().ord == ord) return;
    list.push_back({ord, false});
  };
  if (write) {
    if (is_entry) add_entry(ports.entry_writes[pipe]);
    if (is_exit) add_exit(ports.exit_writes[pipe]);
  } else {
    if (is_entry) add_entry(ports.entry_readers[pipe]);
    if (is_exit) add_exit(ports.exit_readers[pipe]);
  }
}

bool PartitionHasDdrCell(const RegionBytePartition& partition) {
  for (const auto& cell : partition.cells) {
    if (cell.space == MemorySpace::DDR) return true;
  }
  return false;
}

RegionOverlap CombineRegionOverlap(RegionOverlap a, RegionOverlap b) {
  if (a == RegionOverlap::Unknown || b == RegionOverlap::Unknown) return RegionOverlap::Unknown;
  if (a == RegionOverlap::Intersects && b == RegionOverlap::Intersects) return RegionOverlap::Intersects;
  return RegionOverlap::Possible;
}

bool IsFullCellExactWrite(const RegionByteFact& fact, const RegionByteAccess& cell) {
  if (!fact.access.write || fact.overlap != RegionOverlap::Intersects || !fact.access.bytes || !cell.bytes) {
    return false;
  }
  return fact.access.bytes->begin <= cell.bytes->begin && fact.access.bytes->end >= cell.bytes->end;
}

}  // namespace

struct ComposedSyncRegion::LeafState {
  enum class Kind { Compact, Finite, Conservative };
  enum class ResolveStatus { NotOwned, Present, Absent, Unavailable };

  Kind kind = Kind::Conservative;
  size_t leaf_id = 0;
  std::shared_ptr<const NumericalNode> leaf_node;

  // Compact leaf state
  std::shared_ptr<const EventfulSyncChild> compact_child;
  size_t compact_segment = 0;
  std::map<const Stmt*, size_t> compact_cut_to_site;
  std::vector<StmtPtr> compact_site_cuts;

  // Finite leaf state
  std::shared_ptr<const ExactFiniteVecSync> finite_sync;
  size_t finite_activation = 0;
  std::map<const Stmt*, std::vector<ForStmtPtr>> finite_original_frames;
  std::map<const Stmt*, std::map<std::vector<int64_t>, size_t>> finite_positions;

  // Conservative leaf state
  struct ConservativeSiteEntry {
    ConservativeSyncSite site;
    std::vector<ForStmtPtr> frames;
    const ControlFlowBody* enclosing_body = nullptr;
  };
  std::vector<ConservativeSiteEntry> conservative_sites;
  std::map<const Stmt*, size_t> conservative_cut_to_site;
  bool conservative_scalar_serial = true;

  bool Ordered(Ord a, bool ac, Ord b, bool bc) const {
    if (kind == Kind::Compact) {
      if (a == b && ac == bc) return true;
      const auto& seg = compact_child->ExactAnalysis().State().input.segments.at(compact_segment);
      const size_t n = seg.sites.size();
      const Occurrence oa{compact_segment, static_cast<int64_t>(a / n), static_cast<size_t>(a % n)};
      const Occurrence ob{compact_segment, static_cast<int64_t>(b / n), static_cast<size_t>(b % n)};
      return compact_child->ExactAnalysis().Precedes(oa, ac, ob, bc);
    }
    if (kind == Kind::Finite) {
      if (a == b && ac == bc) return true;
      return finite_sync->cases.at(finite_activation).order.Precedes(static_cast<size_t>(a), ac,
                                                                     static_cast<size_t>(b), bc);
    }
    // Conservative leaf: all sites are indexed ports in leaf_node.
    return NumericalPortPrecedes(*leaf_node, a, ac, b, bc);
  }

  ResolveStatus Resolve(const RegionPayloadEvent& event, Ord& local_ord) const {
    if (!event.cut) return ResolveStatus::NotOwned;
    if (kind == Kind::Compact) {
      const auto it = compact_cut_to_site.find(event.cut.get());
      if (it == compact_cut_to_site.end()) return ResolveStatus::NotOwned;
      if (event.visits.size() != 1 || event.visits[0].first != compact_child->Scope() ||
          !event.visits[0].second || *event.visits[0].second < 0) {
        return ResolveStatus::Unavailable;
      }
      const auto& seg = compact_child->ExactAnalysis().State().input.segments.at(compact_segment);
      if (*event.visits[0].second >= seg.count) {
        return ResolveStatus::Absent;
      }
      local_ord = static_cast<Ord>(*event.visits[0].second) * seg.sites.size() + it->second;
      return ResolveStatus::Present;
    }
    if (kind == Kind::Finite) {
      const auto fit = finite_original_frames.find(event.cut.get());
      if (fit == finite_original_frames.end()) return ResolveStatus::NotOwned;
      const auto& frames = fit->second;
      if (event.visits.size() != frames.size()) return ResolveStatus::Unavailable;
      std::vector<int64_t> coords;
      coords.reserve(frames.size());
      for (size_t i = 0; i < frames.size(); ++i) {
        if (event.visits[i].first != frames[i] || !event.visits[i].second || *event.visits[i].second < 0) {
          return ResolveStatus::Unavailable;
        }
        coords.push_back(*event.visits[i].second);
      }
      const auto pit = finite_positions.find(event.cut.get());
      if (pit == finite_positions.end()) return ResolveStatus::Absent;
      const auto cit = pit->second.find(coords);
      if (cit == pit->second.end()) return ResolveStatus::Absent;
      local_ord = static_cast<Ord>(cit->second);
      return ResolveStatus::Present;
    }
    // Conservative leaf
    const auto cit = conservative_cut_to_site.find(event.cut.get());
    if (cit == conservative_cut_to_site.end()) return ResolveStatus::NotOwned;
    const auto& entry = conservative_sites[cit->second];
    if (event.visits.size() != entry.frames.size()) return ResolveStatus::Unavailable;
    for (size_t i = 0; i < entry.frames.size(); ++i) {
      if (event.visits[i].first != entry.frames[i]) return ResolveStatus::Unavailable;
      if (event.visits[i].second && *event.visits[i].second < 0) return ResolveStatus::Unavailable;
    }
    local_ord = static_cast<Ord>(cit->second);
    return ResolveStatus::Present;
  }

  RegionReachability ConservativeLoopCarriedOrder(Ord from_ord, bool from_c, Ord to_ord, bool to_c) const {
    const auto& from_site = conservative_sites.at(static_cast<size_t>(from_ord)).site;
    const auto& to_site = conservative_sites.at(static_cast<size_t>(to_ord)).site;
    const PipeType p = from_site.pipe;
    const PipeType q = to_site.pipe;
    if (p == q) {
      if (!from_c || to_c) return RegionReachability::Ordered;
      if (p == PipeType::S && conservative_scalar_serial) return RegionReachability::Ordered;
    }
    if (SitesConflict(from_site, to_site) && SiteWaitsOnPipe(to_site, p)) return RegionReachability::Ordered;
    bool optional_relay = false;
    for (size_t mid = 0; mid < conservative_sites.size(); ++mid) {
      const auto& mid_site = conservative_sites[mid].site;
      if (SitesConflict(from_site, mid_site) && SiteWaitsOnPipe(mid_site, p) &&
          NumericalPortPrecedes(*leaf_node, static_cast<Ord>(mid), false, to_ord, to_c)) {
        // Both sites must execute in the same destination visit. A lexical
        // predecessor in another arm or loop cannot supply this relay.
        if (conservative_sites[mid].enclosing_body == conservative_sites[to_ord].enclosing_body) {
          return RegionReachability::Ordered;
        }
        optional_relay = true;
      }
    }
    return optional_relay ? RegionReachability::Unavailable : RegionReachability::Unordered;
  }

  RegionByteFact DescribePort(Ord local_ord, const RegionByteAccess& cell, bool write, RegionOverlap overlap,
                              const RegionEntryPrefix& prefix) const {
    RegionByteAccess access = cell;
    access.write = write;
    RegionByteFact fact{};
    fact.access = access;
    fact.overlap = overlap;
    fact.completion = RegionCompletion::Unknown;

    if (kind == Kind::Compact) {
      const auto& seg = compact_child->ExactAnalysis().State().input.segments.at(compact_segment);
      const size_t n = seg.sites.size();
      const int64_t visit = static_cast<int64_t>(local_ord / n);
      const size_t site = static_cast<size_t>(local_ord % n);
      fact.pipe = seg.sites[site].pipe;
      fact.cut = compact_site_cuts.at(site);
      fact.original = Occurrence{compact_segment, visit, site};
      fact.in_repeated_frame = seg.count > 1;
      fact.visits.push_back({compact_child->Scope().get(), visit});
    } else if (kind == Kind::Finite) {
      const auto& occ = finite_sync->cases.at(finite_activation).occurrences.at(static_cast<size_t>(local_ord));
      fact.pipe = occ.pipe;
      fact.cut = occ.cut;
      fact.in_repeated_frame = !occ.frames.empty();
      for (const auto& [frame, ord] : occ.frames) {
        fact.visits.push_back({frame.get(), ord});
      }
    } else {
      const auto& entry = conservative_sites.at(static_cast<size_t>(local_ord));
      fact.pipe = entry.site.pipe;
      fact.operation = entry.site.operation;
      fact.cut = entry.site.cut;
      fact.in_repeated_frame = !entry.frames.empty();
      for (const auto& frame : entry.frames) {
        fact.visits.push_back({frame.get(), std::nullopt});
      }
    }
    if (prefix.source != PipeType::ALL && ProvesEntryPrefixBefore(prefix, fact.pipe, 0)) {
      fact.completion = RegionCompletion::Proved;
    }
    return fact;
  }
};

std::vector<size_t> RegionBytePartition::OverlappingCells(const RegionByteAccess& incoming) const {
  std::vector<size_t> result;
  for (size_t i = 0; i < cells.size(); ++i) {
    if (CompareRegionBytes(incoming, cells[i]) != RegionOverlap::Disjoint) {
      result.push_back(i);
    }
  }
  return result;
}

std::pair<bool, bool> CompactProjectedGmEffects(const CompactSyncInput& input) {
  bool reads = !input.projected_readonly_external_roots.empty();
  bool writes = false;
  if (const auto omitted = input.unavailable_storage_spaces.find(MemorySpace::DDR);
      omitted != input.unavailable_storage_spaces.end()) {
    reads = true;
    writes = (omitted->second == OmittedStorageAccess::Unknown);
  }
  return {reads, writes};
}

void CollectCompactRegionAccesses(const EventfulSyncChild& child, std::vector<RegionByteAccess>& out,
                                  bool include_ddr) {
  const auto seg_idx = FindCompactSegmentIndex(child);
  const auto& input = child.ExactAnalysis().State().input;
  const auto& seg = input.segments.at(seg_idx);
  const Function* owner = child.Owner().get();
  if (include_ddr) {
    const auto [proj_reads, proj_writes] = CompactProjectedGmEffects(input);
    if (proj_reads || proj_writes) {
      out.push_back(
          {owner, MemorySpace::DDR, std::nullopt, proj_writes, RegionBoundaryQuality::Enclosure});
    }
  }
  for (const auto& site : seg.sites) {
    for (const auto& a : site.accesses) {
      const auto& s = input.storage.at(a.storage);
      if (s.space == MemorySpace::DDR) {
        if (include_ddr) {
          out.push_back({owner, MemorySpace::DDR, std::nullopt, a.write, RegionBoundaryQuality::Enclosure});
        }
        continue;
      }
      for (const auto& window : ProjectCompactAccessWindows(s, a, seg, kMaxComposedPartitionCuts / 2)) {
        out.push_back({owner, s.space, window, a.write, RegionBoundaryQuality::Exact});
      }
    }
  }
}

void CollectFiniteRegionAccesses(const ExactFiniteVecSync& finite_sync, std::vector<RegionByteAccess>& out,
                                 bool include_ddr) {
  const Function* owner = finite_sync.owner.get();
  for (const auto& activation : finite_sync.cases) {
    for (const auto& occ : activation.occurrences) {
      if (include_ddr && (occ.reads_gm || occ.writes_gm)) {
        out.push_back({owner, MemorySpace::DDR, std::nullopt, occ.writes_gm, RegionBoundaryQuality::Enclosure});
      }
      for (const auto& eff : occ.local_effects) {
        if (const auto window = eff.possible ? eff.possible : eff.definite) {
          out.push_back({owner, eff.space, window, eff.write, RegionBoundaryQuality::Exact});
        }
      }
    }
  }
}

void CollectConservativeRegionAccesses(const ConservativeSyncAnalysis& analysis, const StmtPtr& scope,
                                       std::vector<RegionByteAccess>& out, bool include_ddr) {
  if (auto child = SelectRetainedRegion(analysis, scope)) {
    CollectCompactRegionAccesses(*child, out, include_ddr);
    return;
  }
  RegionSiteIndex site_index;
  for (const auto& site : analysis.Sites()) {
    site_index.emplace(site.cut.get(), &site);
  }
  const auto domains = IndexRegionStorageDomains(analysis.StorageDomains());
  std::vector<ForStmtPtr> frames;
  std::vector<ConservativeSiteRecord> records;
  CollectConservativeSitesInScope(scope, site_index, frames, nullptr, records);
  const Function* owner = analysis.Function().get();
  for (const auto& rec : records) {
    for (const auto& eff : rec.site->local_crossing_effects) {
      if (eff.possible) {
        out.push_back({owner, eff.space, eff.possible, eff.write, RegionBoundaryQuality::Enclosure});
      }
    }
    for (const auto& fact : rec.site->effects) {
      const auto acc = ConservativeRegionAccess(owner, fact, domains);
      if (acc.space == MemorySpace::DDR) {
        if (include_ddr) out.push_back(acc);
        continue;
      }
      if (acc.bytes) out.push_back(acc);
    }
  }
}

std::shared_ptr<const RegionBytePartition> BuildRegionBytePartition(
    const Function* owner, const std::vector<RegionByteAccess>& accesses) {
  CHECK(owner != nullptr) << "RegionBytePartition requires a non-null owner";
  auto partition = std::make_shared<RegionBytePartition>();
  partition->owner = owner;

  std::map<MemorySpace, std::set<int64_t>> cuts;
  std::map<MemorySpace, std::map<int64_t, int64_t>> coverage;
  std::set<std::pair<const void*, size_t>> ddr_domains;
  for (const auto& acc : accesses) {
    if (acc.space == MemorySpace::DDR) {
      ddr_domains.emplace(acc.gm_partition, acc.gm_domain);
      continue;
    }
    if (!acc.bytes || acc.bytes->begin == acc.bytes->end) continue;
    CHECK(acc.bytes->begin >= 0 && acc.bytes->begin <= acc.bytes->end)
        << "Invalid byte window in composed region partition";
    auto& pts = cuts[acc.space];
    pts.insert(acc.bytes->begin);
    pts.insert(acc.bytes->end);
    ++coverage[acc.space][acc.bytes->begin];
    --coverage[acc.space][acc.bytes->end];
    CHECK(pts.size() <= kMaxComposedPartitionCuts) << "Composed region byte partition exceeds cut budget";
  }

  for (const auto& [space, pts] : cuts) {
    int64_t active = 0;
    for (auto it = pts.begin(); it != pts.end() && std::next(it) != pts.end(); ++it) {
      active += coverage.at(space).at(*it);
      // Cuts alone also describe holes between participants. Such holes have
      // no effects and can span slot boundaries, so they are not cells.
      if (!active) continue;
      partition->cells.push_back(
          {owner, space, backend::BufferSyncByteWindow{*it, *std::next(it)}, true,
           RegionBoundaryQuality::Exact});
    }
  }
  for (const auto& [gm_part, gm_dom] : ddr_domains) {
    partition->cells.push_back({owner, MemorySpace::DDR, std::nullopt, true,
                                RegionBoundaryQuality::Enclosure, gm_dom, gm_part});
  }
  return partition;
}

std::shared_ptr<const ComposedSyncRegion> MakeCompactSyncRegion(
    const FunctionPtr& owner, const std::shared_ptr<const EventfulSyncChild>& child,
    const std::shared_ptr<const RegionBytePartition>& partition, bool ddr_conflict_free) {
  CHECK(owner && child && partition) << "MakeCompactSyncRegion requires owner, child, and partition";
  CHECK(child->Owner() == owner && partition->owner == owner.get())
      << "MakeCompactSyncRegion owner mismatch";

  const size_t seg_idx = FindCompactSegmentIndex(*child);
  const auto& input = child->ExactAnalysis().State().input;
  const auto& seg = input.segments.at(seg_idx);
  const auto originals = CompactOriginalCuts(*child, seg);
  CHECK(originals.size() == seg.sites.size()) << "Compact original cuts mismatch";

  auto leaf = std::make_shared<ComposedSyncRegion::LeafState>();
  leaf->kind = ComposedSyncRegion::LeafState::Kind::Compact;
  leaf->leaf_id = AllocateLeafId();
  leaf->compact_child = child;
  leaf->compact_segment = seg_idx;
  leaf->compact_site_cuts = originals;
  for (size_t s = 0; s < originals.size(); ++s) {
    CHECK(leaf->compact_cut_to_site.emplace(originals[s].get(), s).second)
        << "Duplicate compact original cut";
  }

  auto node = std::make_shared<NumericalNode>();
  node->leaf = leaf->leaf_id;
  node->length = static_cast<Ord>(seg.count) * seg.sites.size();
  for (size_t i = 0; i < seg.sites.size(); ++i) {
    ObservePipe(*node, seg.sites[i].pipe, i, node->length - seg.sites.size() + i);
  }

  std::vector<ConservativeCellPorts> cports(partition->cells.size());
  node->storage.resize(partition->cells.size());
  RegionBoundaryQuality quality = RegionBoundaryQuality::Exact;

  const auto [proj_gm_reads, proj_gm_writes] = CompactProjectedGmEffects(input);
  bool compact_ddr_reads = proj_gm_reads;
  bool compact_ddr_writes = proj_gm_writes;
  for (const auto& site : seg.sites) {
    for (const auto& a : site.accesses) {
      if (input.storage.at(a.storage).space == MemorySpace::DDR) {
        compact_ddr_reads |= !a.write;
        compact_ddr_writes |= a.write;
      }
    }
  }
  const bool compact_has_ddr = compact_ddr_reads || compact_ddr_writes;
  CHECK(ddr_conflict_free || !compact_has_ddr || PartitionHasDdrCell(*partition))
      << "Composed compact region accesses GM/DDR without a DDR cell in its shared partition";

  // A cell covered by another participant can straddle unused slots of this
  // child. Refuse to decode such a cell only if this child can actually touch
  // it; the shared projection proves the absence without unfolding visits.
  std::vector<RegionByteAccess> compact_accesses;
  CollectCompactRegionAccesses(*child, compact_accesses, /*include_ddr=*/false);
  std::map<MemorySpace, std::vector<backend::BufferSyncByteWindow>> coverage;
  for (const auto& access : compact_accesses) {
    if (access.bytes && access.bytes->begin < access.bytes->end) coverage[access.space].push_back(*access.bytes);
  }
  for (auto& entry : coverage) {
    auto& windows = entry.second;
    std::sort(windows.begin(), windows.end(), [](const auto& a, const auto& b) { return a.begin < b.begin; });
    size_t merged = 0;
    for (const auto& window : windows) {
      if (merged && window.begin <= windows[merged - 1].end) {
        windows[merged - 1].end = std::max(windows[merged - 1].end, window.end);
      } else {
        windows[merged++] = window;
      }
    }
    windows.resize(merged);
  }

  for (size_t c = 0; c < partition->cells.size(); ++c) {
    const auto& cell = partition->cells[c];
    if (cell.space == MemorySpace::DDR) {
      quality = RegionBoundaryQuality::Enclosure;
      for (size_t s = 0; s < seg.sites.size(); ++s) {
        const auto& site = seg.sites[s];
        const Ord first_ord = static_cast<Ord>(s);
        const Ord last_ord = node->length - seg.sites.size() + static_cast<Ord>(s);
        auto record_gm = [&](bool write) {
          RecordConservativePort(cports[c], site.pipe, first_ord, write, true, false,
                                 /*unconditional=*/true);
          RecordConservativePort(cports[c], site.pipe, last_ord, write, false, true,
                                 /*unconditional=*/true);
          RetainPortEvent(*node, first_ord);
          RetainPortEvent(*node, last_ord);
        };
        for (const auto& access : site.accesses) {
          if (input.storage.at(access.storage).space == MemorySpace::DDR) record_gm(access.write);
        }
        // An unknown omission may read and write at any cut. For read-only
        // projection the importer identifies both explicit and implicit reads.
        if (proj_gm_reads && (proj_gm_writes || site.projected_gm_read.value_or(true))) record_gm(false);
        if (proj_gm_writes) record_gm(true);
      }
      continue;
    }

    const auto found = coverage.find(cell.space);
    if (found == coverage.end() || !cell.bytes) continue;
    const auto& windows = found->second;
    const auto candidate = std::lower_bound(windows.begin(), windows.end(), cell.bytes->begin,
                                            [](const auto& window, int64_t begin) { return window.end <= begin; });
    if (candidate == windows.end() || candidate->begin >= cell.bytes->end) continue;

    const auto facts = QueryExactRegionBytes(
        *child, {owner.get(), cell.space, cell.bytes, true}, {PipeType::ALL, 0});
    CHECK(facts.quality == RegionBoundaryQuality::Exact)
        << "Compact region selector cannot refine local partition cell";
    auto encode = [&](const RegionByteFact& f) -> Ord {
      CHECK(f.original && std::get<0>(*f.original) == seg_idx)
          << "Missing original compact endpoint";
      const auto [r, v, s] = *f.original;
      return static_cast<Ord>(v) * seg.sites.size() + s;
    };
    auto copy = [&](const std::vector<RegionByteFact>& ports, bool first) {
      for (const auto& port : ports) {
        auto& slot = port.access.write
                         ? (first ? node->storage[c].first_writer : node->storage[c].last_writer)
                         : (first ? node->storage[c].first_readers
                                  : node->storage[c].last_readers)[static_cast<size_t>(port.pipe)];
        const Ord pos = encode(port);
        CHECK(!slot || *slot == pos) << "Ambiguous compact occurrence in partition cell";
        slot = pos;
      }
    };
    copy(facts.first_conflicts, true);
    copy(facts.outstanding, false);
  }

  size_t port_visits = 0;
  size_t queries = 0;
  BuildNumericalLeafOrder(
      *node, [&](Ord i) { return seg.sites[static_cast<size_t>(i % seg.sites.size())].pipe; },
      [&](Ord a, bool ac, Ord b, bool bc) { return leaf->Ordered(a, ac, b, bc); }, port_visits, queries,
      /*exact=*/true);
  leaf->leaf_node = node;

  auto region = std::make_shared<ComposedSyncRegion>();
  region->owner = owner;
  region->partition = partition;
  region->node = node;
  region->quality = quality;
  const bool compact_omits_ddr = !PartitionHasDdrCell(*partition);
  region->omitted_ddr_reads = compact_omits_ddr && compact_ddr_reads;
  region->omitted_ddr_writes = compact_omits_ddr && compact_ddr_writes;
  region->conservative_ports = std::move(cports);
  region->leaf = leaf;
  region->leaves.emplace(leaf->leaf_id, leaf);
  return region;
}

std::shared_ptr<const ComposedSyncRegion> MakeFiniteSyncRegion(
    const FunctionPtr& owner, const std::shared_ptr<const ExactFiniteVecSync>& finite_sync,
    size_t activation, const std::shared_ptr<const RegionBytePartition>& partition,
    bool ddr_conflict_free) {
  CHECK(owner && finite_sync && finite_sync->owner && partition)
      << "MakeFiniteSyncRegion requires owner, finite_sync, and partition";
  CHECK(finite_sync->has_crossing_effects)
      << "MakeFiniteSyncRegion requires an ExactFiniteVecSync analyzed with retain_crossing_effects=true";
  CHECK(partition->owner == owner.get()) << "MakeFiniteSyncRegion partition owner mismatch";
  CHECK(activation < finite_sync->cases.size()) << "Finite activation out of range";

  const auto& t = finite_sync->cases[activation];

  auto leaf = std::make_shared<ComposedSyncRegion::LeafState>();
  leaf->kind = ComposedSyncRegion::LeafState::Kind::Finite;
  leaf->leaf_id = AllocateLeafId();
  leaf->finite_sync = finite_sync;
  leaf->finite_activation = activation;
  leaf->finite_original_frames = finite_sync->original_frames;

  for (size_t i = 0; i < t.occurrences.size(); ++i) {
    const auto& occ = t.occurrences[i];
    const auto& frames = leaf->finite_original_frames.at(occ.cut.get());
    CHECK(frames.size() == occ.frames.size()) << "Finite trace frame depth mismatch";
    std::vector<int64_t> coords;
    coords.reserve(frames.size());
    for (size_t k = 0; k < frames.size(); ++k) {
      CHECK(frames[k] == occ.frames[k].first) << "Finite trace frame mismatch";
      coords.push_back(occ.frames[k].second);
    }
    CHECK(leaf->finite_positions[occ.cut.get()].emplace(std::move(coords), i).second)
        << "Duplicate finite occurrence at same visit";
  }

  auto node = std::make_shared<NumericalNode>();
  node->leaf = leaf->leaf_id;
  node->length = static_cast<Ord>(t.occurrences.size());
  node->storage.resize(partition->cells.size());
  std::vector<ConservativeCellPorts> cports(partition->cells.size());

  RegionBoundaryQuality quality =
      finite_sync->has_imprecise_operands ? RegionBoundaryQuality::Enclosure : RegionBoundaryQuality::Exact;

  bool finite_ddr_reads = false;
  bool finite_ddr_writes = false;
  if (!t.occurrences.empty()) {
    for (size_t i = 0; i < t.occurrences.size(); ++i) {
      ObservePipe(*node, t.occurrences[i].pipe, static_cast<Ord>(i), static_cast<Ord>(i));
    }

    RegionCrossingQueries selections(finite_sync);
    auto fact_position = [&](const RegionByteFact& fact) -> Ord {
      const auto& frames = leaf->finite_original_frames.at(fact.cut.get());
      CHECK(frames.size() == fact.visits.size()) << "Finite selector frame depth mismatch";
      std::vector<int64_t> coords;
      coords.reserve(frames.size());
      for (size_t k = 0; k < frames.size(); ++k) {
        CHECK(fact.visits[k].frame == frames[k].get() && fact.visits[k].ordinal)
            << "Finite selector lost concrete original visit";
        coords.push_back(*fact.visits[k].ordinal);
      }
      return static_cast<Ord>(leaf->finite_positions.at(fact.cut.get()).at(coords));
    };

    for (const auto& occ : t.occurrences) {
      finite_ddr_reads |= occ.reads_gm;
      finite_ddr_writes |= occ.writes_gm;
    }
    const bool finite_has_ddr = finite_ddr_reads || finite_ddr_writes;
    CHECK(ddr_conflict_free || !finite_has_ddr || PartitionHasDdrCell(*partition))
        << "Composed finite region accesses GM/DDR without a DDR cell in its shared partition";

    for (size_t c = 0; c < partition->cells.size(); ++c) {
      const auto& cell = partition->cells[c];
      if (cell.space == MemorySpace::DDR) {
        quality = RegionBoundaryQuality::Enclosure;
        for (size_t i = 0; i < t.occurrences.size(); ++i) {
          const auto& occ = t.occurrences[i];
          if (occ.reads_gm) {
            RecordConservativePort(cports[c], occ.pipe, static_cast<Ord>(i), false, true, true,
                                   /*unconditional=*/true);
            RetainPortEvent(*node, static_cast<Ord>(i));
          }
          if (occ.writes_gm) {
            RecordConservativePort(cports[c], occ.pipe, static_cast<Ord>(i), true, true, true,
                                   /*unconditional=*/true);
            RetainPortEvent(*node, static_cast<Ord>(i));
          }
        }
        continue;
      }

      const auto sel = selections.Select({nullptr, {}, activation},
                                         {finite_sync->owner.get(), cell.space, cell.bytes, true},
                                         {PipeType::ALL, 0});
      const auto& facts = sel->Boundary();
      if (facts.quality == RegionBoundaryQuality::Exact) {
        auto copy = [&](const std::vector<RegionByteFact>& ports, bool first) {
          for (const auto& port : ports) {
            auto& slot = port.access.write
                             ? (first ? node->storage[c].first_writer : node->storage[c].last_writer)
                             : (first ? node->storage[c].first_readers
                                      : node->storage[c].last_readers)[static_cast<size_t>(port.pipe)];
            const Ord pos = fact_position(port);
            CHECK(!slot || *slot == pos) << "Ambiguous finite occurrence in partition cell";
            slot = pos;
          }
        };
        copy(facts.first_conflicts, true);
        copy(facts.outstanding, false);
      } else {
        quality = RegionBoundaryQuality::Enclosure;
        for (size_t i = 0; i < t.occurrences.size(); ++i) {
          const auto& occ = t.occurrences[i];
          for (const auto& eff : occ.local_effects) {
            if (eff.space != cell.space || !eff.possible) continue;
            const RegionByteAccess acc{owner.get(), eff.space, eff.possible, eff.write,
                                       RegionBoundaryQuality::Enclosure};
            if (CompareRegionBytes(acc, cell) == RegionOverlap::Disjoint) continue;
            RecordConservativePort(cports[c], occ.pipe, static_cast<Ord>(i), eff.write, true, true,
                                   /*unconditional=*/true);
            RetainPortEvent(*node, static_cast<Ord>(i));
          }
        }
      }
    }

    size_t port_visits = 0;
    size_t queries = 0;
    BuildNumericalLeafOrder(
        *node, [&](Ord i) { return t.occurrences[static_cast<size_t>(i)].pipe; },
        [&](Ord a, bool ac, Ord b, bool bc) { return leaf->Ordered(a, ac, b, bc); }, port_visits, queries,
        /*exact=*/true);
  }
  leaf->leaf_node = node;

  auto region = std::make_shared<ComposedSyncRegion>();
  region->owner = owner;
  region->partition = partition;
  region->node = node;
  region->quality = quality;
  const bool finite_omits_ddr = !PartitionHasDdrCell(*partition);
  region->omitted_ddr_reads = finite_omits_ddr && finite_ddr_reads;
  region->omitted_ddr_writes = finite_omits_ddr && finite_ddr_writes;
  region->conservative_ports = std::move(cports);
  region->leaf = leaf;
  region->leaves.emplace(leaf->leaf_id, leaf);
  return region;
}

std::shared_ptr<const ComposedSyncRegion> MakeConservativeSyncRegion(
    const FunctionPtr& owner, const ConservativeSyncAnalysis& analysis, const StmtPtr& scope,
    const std::shared_ptr<const RegionBytePartition>& partition, const std::string& target) {
  CHECK(owner && analysis.Function() && scope && partition)
      << "MakeConservativeSyncRegion requires owner, analysis, scope, and partition";
  CHECK(partition->owner == owner.get()) << "MakeConservativeSyncRegion partition owner mismatch";

  if (auto child = SelectRetainedRegion(analysis, scope)) {
    child->ValidateFor(owner, target);
    return MakeCompactSyncRegion(owner, child, partition);
  }

  RegionSiteIndex site_index;
  for (const auto& site : analysis.Sites()) {
    site_index.emplace(site.cut.get(), &site);
  }
  const auto domains = IndexRegionStorageDomains(analysis.StorageDomains());

  std::vector<ForStmtPtr> frame_stack;
  std::vector<ConservativeSiteRecord> records;
  CollectConservativeSitesInScope(scope, site_index, frame_stack, nullptr, records);

  const bool scalar_serial = backend::RequireLocalSyncExecutionContract(target).scalar_prefix_serialized;

  auto leaf = std::make_shared<ComposedSyncRegion::LeafState>();
  leaf->kind = ComposedSyncRegion::LeafState::Kind::Conservative;
  leaf->leaf_id = AllocateLeafId();
  leaf->conservative_scalar_serial = scalar_serial;
  leaf->conservative_sites.reserve(records.size());
  for (size_t i = 0; i < records.size(); ++i) {
    leaf->conservative_sites.push_back({*records[i].site, std::move(records[i].frames),
                                        records[i].enclosing_body});
    CHECK(leaf->conservative_cut_to_site.emplace(records[i].site->cut.get(), i).second)
        << "Duplicate conservative site cut in scope";
  }

  auto node = std::make_shared<NumericalNode>();
  node->leaf = leaf->leaf_id;
  node->length = static_cast<Ord>(leaf->conservative_sites.size());
  node->storage.resize(partition->cells.size());
  std::vector<ConservativeCellPorts> cports(partition->cells.size());

  std::vector<ComposedCrossing> conditional_services;
  if (!leaf->conservative_sites.empty()) {
    for (size_t i = 0; i < leaf->conservative_sites.size(); ++i) {
      const auto ord = static_cast<Ord>(i);
      ObservePipe(*node, leaf->conservative_sites[i].site.pipe, ord, ord);
      // Retain every conservative site as an indexed port so BuildSparseLeafRows
      // computes the full positive closure and prerequisites always find indexed ports.
      RetainPortEvent(*node, ord);
    }

    bool cons_has_ddr = false;
    for (const auto& entry : leaf->conservative_sites) {
      for (const auto& fact : entry.site.effects) {
        if (std::get<0>(fact) == MemorySpace::DDR) cons_has_ddr = true;
      }
    }
    CHECK(!cons_has_ddr || PartitionHasDdrCell(*partition))
        << "Composed conservative region accesses GM/DDR without a DDR cell in its shared partition";

    for (size_t c = 0; c < partition->cells.size(); ++c) {
      const auto& cell = partition->cells[c];
      for (size_t i = 0; i < leaf->conservative_sites.size(); ++i) {
        const auto& entry = leaf->conservative_sites[i];
        const auto ord = static_cast<Ord>(i);
        RegionByteAccess query_cell = cell;
        query_cell.owner = analysis.Function().get();
        const auto facts = QueryConservativeSiteBytes(entry.site, domains, query_cell);
        for (const auto& fact : facts.first_conflicts) {
          // Only a must-execute, full-cell exact write may populate NumericalBoundary::first/last_writer.
          // Conservative enclosure writes and writes/reads inside conditional/runtime loops stay
          // non-killing in ConservativeCellPorts, preserving conditional alternatives up through the
          // first unconditional site on each pipe.
          if (!entry.enclosing_body && IsFullCellExactWrite(fact, cell)) {
            if (!node->storage[c].first_writer) node->storage[c].first_writer = ord;
            node->storage[c].last_writer = ord;
          } else {
            const bool visible_entry = !node->storage[c].first_writer.has_value();
            RecordConservativePort(cports[c], fact.pipe, ord, fact.access.write, visible_entry, true,
                                   /*unconditional=*/!entry.enclosing_body);
          }
        }
      }
      // If a definite last_writer occurred later in this conservative leaf, clear any
      // conservative exit ports that strictly precede it (same kill rule as NumericalBoundary).
      if (node->storage[c].last_writer) {
        const Ord lw = *node->storage[c].last_writer;
        auto prune_before = [lw](std::map<PipeType, std::vector<ConservativePortEntry>>& m) {
          for (auto it = m.begin(); it != m.end();) {
            auto& vec = it->second;
            vec.erase(std::remove_if(vec.begin(), vec.end(),
                                     [lw](const ConservativePortEntry& e) { return e.ord < lw; }),
                      vec.end());
            if (vec.empty()) {
              it = m.erase(it);
            } else {
              ++it;
            }
          }
        };
        prune_before(cports[c].exit_writes);
        prune_before(cports[c].exit_readers);
      }
    }

    size_t port_visits = 0;
    size_t queries = 0;
    BuildNumericalLeafOrder(
        *node,
        [&](Ord i) { return leaf->conservative_sites[static_cast<size_t>(i)].site.pipe; },
        [&](Ord a, bool ac, Ord b, bool bc) {
          if (a == b) return ac == bc || (!ac && bc);
          if (a > b) return false;
          const auto& source = leaf->conservative_sites[static_cast<size_t>(a)];
          const auto& target = leaf->conservative_sites[static_cast<size_t>(b)];
          const auto& sa = source.site;
          const auto& sb = target.site;
          if (sa.pipe == sb.pipe && (!ac || bc || (scalar_serial && sa.pipe == PipeType::S))) return true;
          // Only the completion-to-issue edge represents the service. The
          // sparse builder derives its other event relations by closure.
          if (!ac || bc || !SitesConflict(sa, sb) || !SiteWaitsOnPipe(sb, sa.pipe)) return false;
          const bool source_always = !source.enclosing_body;
          const bool target_always = !target.enclosing_body;
          if (source_always && target_always) return true;
          conditional_services.push_back({{a, true}, {b, false}, true, source_always, target_always});
          return false;
        },
        port_visits, queries, /*exact=*/false);
  }
  leaf->leaf_node = node;

  auto region = std::make_shared<ComposedSyncRegion>();
  region->owner = owner;
  region->partition = partition;
  region->node = node;
  // The child already supplies these services. Export their reachability
  // conditions to parents without asking the parent to emit new commands.
  region->conditional_crossings = std::move(conditional_services);
  region->quality = RegionBoundaryQuality::Enclosure;
  region->conservative_ports = std::move(cports);
  region->leaf = leaf;
  region->leaves.emplace(leaf->leaf_id, leaf);
  return region;
}

std::shared_ptr<const ComposedSyncRegion> ComposeSyncRegions(
    const std::shared_ptr<const ComposedSyncRegion>& left,
    const std::shared_ptr<const ComposedSyncRegion>& right, bool scalar_serial) {
  CHECK(left && right) << "ComposeSyncRegions requires two non-null regions";
  CHECK(left->owner == right->owner && left->partition == right->partition)
      << "ComposeSyncRegions requires matching owner and shared byte partition";
  CHECK(left->conservative_ports.size() == left->partition->cells.size() &&
        right->conservative_ports.size() == right->partition->cells.size())
      << "Composed region conservative port size mismatch";

  auto out = std::make_shared<ComposedSyncRegion>();
  out->owner = left->owner;
  out->partition = left->partition;
  out->left = left;
  out->right = right;
  out->right_offset = left->node->length;
  const bool omitted_gm_conflict =
      (left->omitted_ddr_writes && (right->omitted_ddr_reads || right->omitted_ddr_writes)) ||
      (left->omitted_ddr_reads && right->omitted_ddr_writes);
  CHECK(!omitted_gm_conflict)
      << "Cannot compose regions with conflicting omitted GM/DDR accesses on a local-only partition";

  out->quality = (left->quality == RegionBoundaryQuality::Exact &&
                  right->quality == RegionBoundaryQuality::Exact)
                     ? RegionBoundaryQuality::Exact
                     : RegionBoundaryQuality::Enclosure;
  out->omitted_ddr_reads = left->omitted_ddr_reads || right->omitted_ddr_reads;
  out->omitted_ddr_writes = left->omitted_ddr_writes || right->omitted_ddr_writes;
  out->leaves = left->leaves;
  for (const auto& [id, leaf_state] : right->leaves) {
    CHECK(out->leaves.emplace(id, leaf_state).second)
        << "Composed regions cannot share the same leaf instance";
  }

  if (left->node->length == 0) {
    out->node = right->node;
    out->conservative_ports = right->conservative_ports;
    out->conditional_crossings = right->conditional_crossings;
    out->all_crossings = right->all_crossings;
    return out;
  }
  if (right->node->length == 0) {
    out->node = left->node;
    out->conservative_ports = left->conservative_ports;
    out->conditional_crossings = left->conditional_crossings;
    out->all_crossings = left->all_crossings;
    return out;
  }

  const size_t num_cells = left->partition->cells.size();
  const Ord offset = left->node->length;
  struct ConditionalCandidate {
    Ord src = 0;
    Ord dst = 0;
    bool src_uncond = false;
    bool dst_uncond = false;
  };
  std::vector<NumericalPrerequisite> unconditional_prereqs;
  std::vector<ConditionalCandidate> conditional_candidates;
  auto add_edge = [&](Ord src, bool src_uncond, Ord dst, bool dst_uncond) {
    if (src_uncond && dst_uncond) {
      unconditional_prereqs.push_back({{src, true}, {dst, false}});
    } else {
      conditional_candidates.push_back({src, dst, src_uncond, dst_uncond});
    }
  };

  for (size_t c = 0; c < num_cells; ++c) {
    const auto& lb = left->node->storage[c];
    const auto& rb = right->node->storage[c];
    const auto& lc = left->conservative_ports[c];
    const auto& rc = right->conservative_ports[c];

    // Definite exit writer in left -> conservative entry writers & readers in right
    if (lb.last_writer) {
      for (const auto& [p, vec] : rc.entry_writes)
        for (const auto& ew : vec) add_edge(*lb.last_writer, true, ew.ord, ew.unconditional);
      for (const auto& [p, vec] : rc.entry_readers)
        for (const auto& er : vec) add_edge(*lb.last_writer, true, er.ord, er.unconditional);
    }

    // Conservative exit writers in left -> definite & conservative entry writers & readers in right
    for (const auto& [p, xvec] : lc.exit_writes) {
      for (const auto& xw : xvec) {
        if (rb.first_writer) add_edge(xw.ord, xw.unconditional, *rb.first_writer, true);
        for (const auto& fr : rb.first_readers) {
          if (fr) add_edge(xw.ord, xw.unconditional, *fr, true);
        }
        for (const auto& [q, evec] : rc.entry_writes)
          for (const auto& ew : evec) add_edge(xw.ord, xw.unconditional, ew.ord, ew.unconditional);
        for (const auto& [q, evec] : rc.entry_readers)
          for (const auto& er : evec) add_edge(xw.ord, xw.unconditional, er.ord, er.unconditional);
      }
    }

    // Definite exit readers in left -> conservative entry writers in right
    for (const auto& lr : lb.last_readers) {
      if (!lr) continue;
      for (const auto& [q, evec] : rc.entry_writes)
        for (const auto& ew : evec) add_edge(*lr, true, ew.ord, ew.unconditional);
    }

    // Conservative exit readers in left -> definite & conservative entry writers in right
    for (const auto& [p, xvec] : lc.exit_readers) {
      for (const auto& xr : xvec) {
        if (rb.first_writer) add_edge(xr.ord, xr.unconditional, *rb.first_writer, true);
        for (const auto& [q, evec] : rc.entry_writes)
          for (const auto& ew : evec) add_edge(xr.ord, xr.unconditional, ew.ord, ew.unconditional);
      }
    }
  }

  // Preserve MergeNumericalNodes / ReduceCrossings verbatim for unconditional crossings.
  // Conditional crossings are kept separately so a skipped branch can never suppress a
  // required unconditional crossing in ReduceCrossings.
  out->node = MergeNumericalNodes(left->node, right->node, unconditional_prereqs, scalar_serial);

  // Collect surviving crossings from both children (shifted on right) and this merge.
  out->conditional_crossings = left->conditional_crossings;
  for (const auto& cc : right->conditional_crossings) {
    out->conditional_crossings.push_back(
        {{NumericalAdd(offset, cc.source.first), cc.source.second},
         {NumericalAdd(offset, cc.target.first), cc.target.second},
         true,
         cc.source_unconditional,
         cc.target_unconditional});
  }
  out->all_crossings = left->all_crossings;
  for (const auto& cc : right->all_crossings) {
    out->all_crossings.push_back(
        {{NumericalAdd(offset, cc.source.first), cc.source.second},
         {NumericalAdd(offset, cc.target.first), cc.target.second},
         cc.conditional,
         cc.source_unconditional,
         cc.target_unconditional});
  }
  for (const auto& edge : out->node->crossings) {
    if (edge.native) continue;
    const Ord src_ord = left->node->chains[edge.source.first][edge.source.second];
    const bool src_c = (edge.source.first % 2) != 0;
    const Ord dst_ord = NumericalAdd(offset, right->node->chains[edge.target.first][edge.target.second]);
    const bool dst_c = (edge.target.first % 2) != 0;
    out->all_crossings.push_back({{src_ord, src_c}, {dst_ord, dst_c}, false, true, true});
  }

  // Deduplicate and retain conditional crossings not already covered by unconditional crossings.
  std::map<std::pair<Ord, Ord>, std::pair<bool, bool>> merged_cond;
  for (const auto& cand : conditional_candidates) {
    const Ord dst_global = NumericalAdd(offset, cand.dst);
    auto& flags = merged_cond[{cand.src, dst_global}];
    flags.first = flags.first || cand.src_uncond;
    flags.second = flags.second || cand.dst_uncond;
  }
  size_t steps = 0;
  NumericalOrderQuery uncond_query{
      [&](size_t leaf_id, Ord x, bool xc, Ord y, bool yc) {
        return out->leaves.at(leaf_id)->Ordered(x, xc, y, yc);
      },
      steps};
  for (const auto& [endpoints, flags] : merged_cond) {
    const auto [src, dst_global] = endpoints;
    if (QueryNumericalOrder(uncond_query, out->node, src, true, dst_global, false)) continue;
    ComposedCrossing cc{{src, true}, {dst_global, false}, true, flags.first, flags.second};
    out->conditional_crossings.push_back(cc);
    out->all_crossings.push_back(cc);
  }

  // Merge non-killing conservative ports associatively.
  auto merge_entry = [&](const std::map<PipeType, std::vector<ConservativePortEntry>>& lmap,
                         const std::map<PipeType, std::vector<ConservativePortEntry>>& rmap,
                         bool left_has_def_first_writer) {
    auto merged = lmap;
    if (!left_has_def_first_writer) {
      for (const auto& [p, rvec] : rmap) {
        auto& dst = merged[p];
        if (!dst.empty() && dst.back().unconditional) continue;
        for (const auto& e : rvec) {
          dst.push_back({NumericalAdd(offset, e.ord), e.unconditional});
          if (e.unconditional) break;
        }
      }
    }
    return merged;
  };
  auto merge_exit = [&](const std::map<PipeType, std::vector<ConservativePortEntry>>& lmap,
                        const std::map<PipeType, std::vector<ConservativePortEntry>>& rmap,
                        bool right_has_def_last_writer) {
    std::map<PipeType, std::vector<ConservativePortEntry>> merged;
    for (const auto& [p, rvec] : rmap) {
      auto& dst = merged[p];
      for (const auto& e : rvec) dst.push_back({NumericalAdd(offset, e.ord), e.unconditional});
    }
    if (!right_has_def_last_writer) {
      for (const auto& [p, lvec] : lmap) {
        auto& dst = merged[p];
        if (!dst.empty() && dst.front().unconditional) continue;
        dst.insert(dst.begin(), lvec.begin(), lvec.end());
      }
    }
    return merged;
  };

  out->conservative_ports.resize(num_cells);
  for (size_t c = 0; c < num_cells; ++c) {
    const auto& lb = left->node->storage[c];
    const auto& rb = right->node->storage[c];
    const auto& lc = left->conservative_ports[c];
    const auto& rc = right->conservative_ports[c];
    auto& mc = out->conservative_ports[c];
    mc.entry_writes = merge_entry(lc.entry_writes, rc.entry_writes, lb.first_writer.has_value());
    mc.entry_readers = merge_entry(lc.entry_readers, rc.entry_readers, lb.first_writer.has_value());
    mc.exit_writes = merge_exit(lc.exit_writes, rc.exit_writes, rb.last_writer.has_value());
    mc.exit_readers = merge_exit(lc.exit_readers, rc.exit_readers, rb.last_writer.has_value());
  }
  return out;
}

namespace {

struct ResolvedRegionEvent {
  ComposedSyncRegion::LeafState::ResolveStatus status =
      ComposedSyncRegion::LeafState::ResolveStatus::NotOwned;
  Ord global_ord = 0;
  Ord local_ord = 0;
  const ComposedSyncRegion::LeafState* leaf = nullptr;
};

ResolvedRegionEvent ResolveInTree(const ComposedSyncRegion& region, const RegionPayloadEvent& event) {
  if (region.leaf) {
    Ord local = 0;
    const auto st = region.leaf->Resolve(event, local);
    return {st, local, local, st == ComposedSyncRegion::LeafState::ResolveStatus::NotOwned ? nullptr
                                                                                           : region.leaf.get()};
  }
  if (region.left) {
    auto res = ResolveInTree(*region.left, event);
    if (res.status != ComposedSyncRegion::LeafState::ResolveStatus::NotOwned) {
      return res;
    }
  }
  if (region.right) {
    auto res = ResolveInTree(*region.right, event);
    if (res.status != ComposedSyncRegion::LeafState::ResolveStatus::NotOwned) {
      if (res.status == ComposedSyncRegion::LeafState::ResolveStatus::Present) {
        res.global_ord = NumericalAdd(region.right_offset, res.global_ord);
      }
      return res;
    }
  }
  return {};
}

std::pair<const ComposedSyncRegion::LeafState*, Ord> LocateGlobalOrdinal(const ComposedSyncRegion& region,
                                                                         Ord global_ord) {
  if (region.leaf) {
    return {region.leaf.get(), global_ord};
  }
  if (region.left && region.left->node->length == 0) {
    return LocateGlobalOrdinal(*region.right, global_ord);
  }
  if (region.right && region.right->node->length == 0) {
    return LocateGlobalOrdinal(*region.left, global_ord);
  }
  if (global_ord < region.right_offset) {
    return LocateGlobalOrdinal(*region.left, global_ord);
  }
  return LocateGlobalOrdinal(*region.right, global_ord - region.right_offset);
}

RegionReachability QueryComposedReachability(const ComposedSyncRegion& region, NumericalEvent from,
                                             NumericalEvent to) {
  if (!region.node || from.first < 0 || to.first < 0 || from.first >= region.node->length ||
      to.first >= region.node->length) {
    return RegionReachability::Unavailable;
  }
  size_t steps = 0;
  NumericalOrderQuery query{
      [&](size_t leaf_id, Ord x, bool xc, Ord y, bool yc) {
        return region.OrderedLeaf(leaf_id, x, xc, y, yc);
      },
      steps};
  if (QueryNumericalOrder(query, region.node, from.first, from.second, to.first, to.second)) {
    return RegionReachability::Ordered;
  }
  // Check whether any surviving conditional crossing connects from -> to.
  // A conditional crossing proves Ordered only when both its source and target are
  // guaranteed to execute whenever from and to execute (unconditional, or equal to the
  // queried endpoint itself). An unproved intermediate conditional crossing returns
  // Unavailable rather than falsely certifying Ordered on paths that skip it.
  bool saw_unproved_conditional = false;
  std::optional<Ord> earliest_target;
  std::optional<Ord> latest_source;
  for (const auto& cc : region.conditional_crossings) {
    const bool reaches_service =
        QueryNumericalOrder(query, region.node, from.first, from.second, cc.source.first, cc.source.second);
    const bool reaches_endpoint =
        QueryNumericalOrder(query, region.node, cc.target.first, cc.target.second, to.first, to.second);
    if (reaches_service && reaches_endpoint) {
      const bool src_guaranteed = cc.source_unconditional || (from.first == cc.source.first);
      const bool dst_guaranteed = cc.target_unconditional || (to.first == cc.target.first);
      if (src_guaranteed && dst_guaranteed) return RegionReachability::Ordered;
      saw_unproved_conditional = true;
    }
    if (reaches_service && (!earliest_target || cc.target.first < *earliest_target)) {
      earliest_target = cc.target.first;
    }
    if (reaches_endpoint && (!latest_source || cc.source.first > *latest_source)) {
      latest_source = cc.source.first;
    }
  }
  // A path using several optional services can start and end at different
  // services. Their original ordinals can rule it out, but cannot prove it.
  if (earliest_target && latest_source && *earliest_target <= *latest_source) {
    return RegionReachability::Unavailable;
  }
  return saw_unproved_conditional ? RegionReachability::Unavailable : RegionReachability::Unordered;
}

}  // namespace

RegionReachability ComposedSyncRegion::Ordered(const RegionPayloadEvent& from,
                                               const RegionPayloadEvent& to) const {
  if (!node) return RegionReachability::Unavailable;
  const auto a = ResolveInTree(*this, from);
  const auto b = ResolveInTree(*this, to);

  using RS = LeafState::ResolveStatus;
  if (a.status == RS::NotOwned || b.status == RS::NotOwned || a.status == RS::Unavailable ||
      b.status == RS::Unavailable) {
    return RegionReachability::Unavailable;
  }
  if (a.status == RS::Absent || b.status == RS::Absent) {
    return RegionReachability::Absent;
  }

  // Lexical order applies within one visit. Two unspecified ordinals do not
  // establish that the events belong to the same visit.
  if (a.leaf == b.leaf && a.leaf && a.leaf->kind == LeafState::Kind::Conservative) {
    const size_t common = std::min(from.visits.size(), to.visits.size());
    std::optional<bool> source_precedes_visit;
    for (size_t k = 0; k < common; ++k) {
      const auto& [from_frame, from_visit] = from.visits[k];
      const auto& [to_frame, to_visit] = to.visits[k];
      if (from_frame != to_frame) break;
      if (!from_visit || !to_visit) return RegionReachability::Unavailable;
      if (!source_precedes_visit.has_value() && *from_visit != *to_visit) {
        source_precedes_visit = *from_visit < *to_visit;
      }
    }
    if (source_precedes_visit.has_value()) {
      if (!*source_precedes_visit) return RegionReachability::Unordered;
      return a.leaf->ConservativeLoopCarriedOrder(a.local_ord, from.completion, b.local_ord, to.completion);
    }
  }

  return QueryComposedReachability(*this, {a.global_ord, from.completion}, {b.global_ord, to.completion});
}

RegionReachability ComposedSyncRegion::OrderedNumerical(NumericalEvent from, NumericalEvent to) const {
  if (!node) return RegionReachability::Unavailable;
  // Numerical ordinals are only valid on trees with a concrete occurrence clock
  // (compact/finite leaves). Conservative leaves index static sites and lose
  // loop-visit identity without RegionPayloadEvent visit paths.
  for (const auto& [id, leaf_state] : leaves) {
    if (leaf_state->kind == LeafState::Kind::Conservative) {
      return RegionReachability::Unavailable;
    }
  }
  return QueryComposedReachability(*this, from, to);
}

bool ComposedSyncRegion::OrderedLeaf(size_t leaf_id, NumericalOrdinal a, bool ac, NumericalOrdinal b,
                                     bool bc) const {
  return leaves.at(leaf_id)->Ordered(a, ac, b, bc);
}

std::optional<NumericalOrdinal> ComposedSyncRegion::ResolveOrdinal(const RegionPayloadEvent& event) const {
  const auto res = ResolveInTree(*this, event);
  if (res.status != LeafState::ResolveStatus::Present) return std::nullopt;
  return res.global_ord;
}

const NumericalBoundary* ComposedSyncRegion::Boundary(size_t cell) const {
  if (!node || cell >= node->storage.size()) return nullptr;
  return &node->storage[cell];
}

RegionByteBoundary ComposedSyncRegion::QueryBytes(const RegionByteAccess& incoming,
                                                  const RegionEntryPrefix& prefix) const {
  if (!owner || !partition || !node || incoming.owner != owner.get()) {
    return {};
  }
  if (incoming.space == MemorySpace::DDR && (omitted_ddr_reads || omitted_ddr_writes)) {
    return {};
  }
  RegionByteBoundary result;
  result.quality = quality;
  const auto matching = partition->OverlappingCells(incoming);

  std::map<std::pair<Ord, bool>, std::vector<RegionByteFact>> entry_map;
  std::map<std::pair<Ord, bool>, std::vector<RegionByteFact>> exit_map;

  auto record = [&](std::map<std::pair<Ord, bool>, std::vector<RegionByteFact>>& target, Ord global_ord,
                    bool write, const RegionByteAccess& cell, RegionOverlap overlap) {
    const auto key = std::make_pair(global_ord, write);
    auto& vec = target[key];
    if (!vec.empty() && cell.space == MemorySpace::DDR) {
      // A wildcard covers every named domain for this event and access mode.
      // Keep separate named domains when there is no covering wildcard.
      auto& last = vec.back();
      if (last.access.gm_domain == 0 ||
          (last.access.gm_domain == cell.gm_domain && last.access.gm_partition == cell.gm_partition)) {
        last.overlap = CombineRegionOverlap(last.overlap, overlap);
        return;
      }
      if (cell.gm_domain == 0) {
        for (const auto& fact : vec) overlap = CombineRegionOverlap(overlap, fact.overlap);
        vec.clear();
      }
    }
    if (!vec.empty() && vec.back().access.space == cell.space && vec.back().access.bytes && cell.bytes &&
        vec.back().access.bytes->end >= cell.bytes->begin) {
      vec.back().access.bytes->end = std::max(vec.back().access.bytes->end, cell.bytes->end);
      vec.back().overlap = CombineRegionOverlap(vec.back().overlap, overlap);
      return;
    }
    const auto [leaf_ptr, local_ord] = LocateGlobalOrdinal(*this, global_ord);
    vec.push_back(leaf_ptr->DescribePort(local_ord, cell, write, overlap, prefix));
  };

  for (const size_t c : matching) {
    const auto& cell = partition->cells[c];
    const auto overlap = CompareRegionBytes(incoming, cell);
    const auto& b = node->storage[c];
    const auto& cp = conservative_ports[c];

    // Entry conflicts: writes always conflict; readers conflict only when incoming is a write.
    if (b.first_writer) record(entry_map, *b.first_writer, true, cell, overlap);
    for (const auto& [p, vec] : cp.entry_writes) {
      for (const auto& ew : vec) {
        record(entry_map, ew.ord, true, cell,
               overlap == RegionOverlap::Intersects ? RegionOverlap::Possible : overlap);
      }
    }
    if (incoming.write) {
      for (const auto& fr : b.first_readers) {
        if (fr) record(entry_map, *fr, false, cell, overlap);
      }
      for (const auto& [p, vec] : cp.entry_readers) {
        for (const auto& er : vec) {
          record(entry_map, er.ord, false, cell,
                 overlap == RegionOverlap::Intersects ? RegionOverlap::Possible : overlap);
        }
      }
    }

    // Exit outstanding: all surviving writers and readers.
    if (b.last_writer) record(exit_map, *b.last_writer, true, cell, overlap);
    for (const auto& [p, vec] : cp.exit_writes) {
      for (const auto& xw : vec) {
        record(exit_map, xw.ord, true, cell,
               overlap == RegionOverlap::Intersects ? RegionOverlap::Possible : overlap);
      }
    }
    for (const auto& lr : b.last_readers) {
      if (lr) record(exit_map, *lr, false, cell, overlap);
    }
    for (const auto& [p, vec] : cp.exit_readers) {
      for (const auto& xr : vec) {
        record(exit_map, xr.ord, false, cell,
               overlap == RegionOverlap::Intersects ? RegionOverlap::Possible : overlap);
      }
    }
  }

  for (auto& [k, vec] : entry_map) {
    for (auto& fact : vec) result.first_conflicts.push_back(std::move(fact));
  }
  for (auto& [k, vec] : exit_map) {
    for (auto& fact : vec) result.outstanding.push_back(std::move(fact));
  }
  return result;
}

const std::vector<NumericalCrossing>& ComposedSyncRegion::Crossings() const {
  static const std::vector<NumericalCrossing> kEmpty;
  return node ? node->crossings : kEmpty;
}

}  // namespace pypto::ir::sync
