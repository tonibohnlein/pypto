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

#include "src/ir/transforms/utils/conservative_sync_dataflow.h"

#include <algorithm>
#include <array>
#include <deque>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <queue>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/buffer_conversion_recipes.h"
#include "pypto/backend/common/buffer_elementwise_recipes.h"
#include "pypto/core/any_cast.h"
#include "pypto/core/logging.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/sync.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/buffer_runtime_valid_analysis.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/utils/region_crossing_query.h"
#include "src/ir/transforms/utils/sync_footprint_resolver.h"
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"
#include "src/ir/transforms/utils/sync_matrix_byte_geometry.h"
#include "src/ir/transforms/utils/sync_region_boundary.h"
#include "src/ir/transforms/utils/sync_region_import.h"
#include "src/ir/transforms/utils/sync_scalar_readiness.h"
#include "src/ir/transforms/utils/sync_transform_common.h"

namespace pypto::ir::sync {
namespace {
void Union(ConservativeAccessSet& into, const ConservativeAccessSet& from) {
  into.insert(from.begin(), from.end());
}

MemorySpace Space(const ExprPtr& operand) {
  if (As<TensorType>(operand->GetType())) return MemorySpace::DDR;
  if (const auto buffer = As<BufferType>(operand->GetType())) return buffer->memory_space_;
  CHECK_SPAN(false, operand->span_)
      << "Conservative synchronization: data operand has no qualified storage space";
  return MemorySpace::DDR;
}

// Effects start with possible enclosing storage and optional finer geometry.
// The catalog refines that geometry into domains. Unknown effects are wildcards.
struct RawEffect {
  MemorySpace space;
  PipeType pipe;
  bool write;
  std::optional<backend::BufferSyncByteWindow> enclosure;
  ExprPtr original_root;
  bool candidate_full_overwrite = false;
  std::optional<StridedByteFootprint> vec_lattice;
  std::optional<MatrixBoxFootprint> matrix_box;
  IterationFiber fiber;
  std::shared_ptr<const MatrixSubtileFootprint> matrix_subtile;
  std::shared_ptr<const GmTransferFootprint> gm_transfer;
};

class StorageClasses {
  using Member = std::pair<size_t, size_t>;
  const backend::Backend* target_;

  struct DomainAccess {
    size_t domain = 0;
    const ForStmt* frame = nullptr;
    MatrixVisitFootprint::Mask visits = 0;
  };

  struct EffectDomains {
    DomainAccess single;
    std::vector<DomainAccess> atoms;

    const DomainAccess* begin() const { return atoms.empty() ? &single : atoms.data(); }
    const DomainAccess* end() const { return begin() + (atoms.empty() ? 1 : atoms.size()); }
  };

  // Bound both geometry and emitted access facts for an entire byte cluster,
  // including repeated accesses to one shared matrix view.
  static constexpr size_t kMaxMatrixClusterRuns = 128;
  static constexpr size_t kMaxMatrixClusterMemberships = 4096;

  bool TryEmitMatrixAtoms(const std::vector<Member>& members, const std::vector<size_t>& member_gid,
                          const std::vector<MatrixBoxFootprint>& boxes,
                          const std::vector<std::vector<RawEffect>>& sites,
                          const std::vector<SyncCanonicalRoot>& roots) {
    INTERNAL_CHECK(target_) << "Qualified matrix synchronization target lacks a backend";
    std::vector<std::vector<Window>> windows;
    std::vector<int64_t> boundaries;
    for (const auto& box : boxes) {
      if (box.root_id == 0 || box.root_id > roots.size()) {
        return false;
      }
      auto runs = TryMatrixByteWindows(roots[box.root_id - 1], box, *target_);
      if (!runs || runs->size() > kMaxMatrixClusterRuns - boundaries.size() / 2) {
        return false;
      }
      for (const auto& run : *runs) {
        boundaries.push_back(run.begin);
        boundaries.push_back(run.end);
      }
      windows.push_back(std::move(*runs));
    }
    // Keep the static catalog as a fallback if extra visit boundaries exceed
    // either budget. AssignMatrixAtoms publishes only after every check passes.
    std::vector<int64_t> visit_boundaries;
    auto visits = CollectVisitFootprints(members, sites, roots, *target_, visit_boundaries);
    if (!visits.empty()) {
      visit_boundaries.insert(visit_boundaries.end(), boundaries.begin(), boundaries.end());
      if (AssignMatrixAtoms(members, member_gid, sites, windows, visit_boundaries, visits)) return true;
    }
    return AssignMatrixAtoms(members, member_gid, sites, windows, boundaries, {});
  }

  using Window = backend::BufferSyncByteWindow;
  using VisitFootprints = std::map<size_t, MatrixVisitFootprint>;

  static VisitFootprints CollectVisitFootprints(const std::vector<Member>& members,
                                                const std::vector<std::vector<RawEffect>>& sites,
                                                const std::vector<SyncCanonicalRoot>& roots,
                                                const backend::Backend& target,
                                                std::vector<int64_t>& boundaries) {
    VisitFootprints visits;
    if (members.size() > kMaxMatrixClusterMemberships) return visits;
    for (size_t i = 0; i < members.size(); ++i) {
      const auto [site, operand] = members[i];
      const auto& effect = sites[site][operand];
      if (!effect.matrix_subtile) continue;
      const auto& box = *effect.matrix_box;
      auto projection = TryMatrixVisitFootprint(roots[box.root_id - 1], box, *effect.matrix_subtile, target);
      if (!projection) continue;
      for (const auto& runs : projection->visits) {
        if (runs.size() > kMaxMatrixClusterRuns - boundaries.size() / 2) return {};
        for (const auto& run : runs) {
          boundaries.push_back(run.begin);
          boundaries.push_back(run.end);
        }
      }
      visits.emplace(i, std::move(*projection));
    }
    return visits;
  }

  bool AssignMatrixAtoms(const std::vector<Member>& members, const std::vector<size_t>& member_gid,
                         const std::vector<std::vector<RawEffect>>& sites,
                         const std::vector<std::vector<Window>>& windows, std::vector<int64_t>& boundaries,
                         const VisitFootprints& visits) {
    std::sort(boundaries.begin(), boundaries.end());
    boundaries.erase(std::unique(boundaries.begin(), boundaries.end()), boundaries.end());

    // Adjacent endpoints bound atoms that are covered by precisely the same
    // may effects. A full-tile access joins every atom it covers without
    // merging otherwise disjoint partial accesses into one history.
    std::vector<std::vector<size_t>> atom_indices(windows.size());
    std::vector<bool> occupied(boundaries.size() - 1, false);
    for (size_t box = 0; box < windows.size(); ++box) {
      for (const auto& run : windows[box]) {
        auto boundary = std::lower_bound(boundaries.begin(), boundaries.end(), run.begin);
        const auto end = std::lower_bound(boundary, boundaries.end(), run.end);
        for (; boundary != end; ++boundary) {
          const auto atom = static_cast<size_t>(boundary - boundaries.begin());
          atom_indices[box].push_back(atom);
          occupied[atom] = true;
        }
      }
    }
    if (visits.empty() && std::all_of(atom_indices.begin(), atom_indices.end(),
                                      [&](const auto& atoms) { return atoms == atom_indices.front(); })) {
      // Identical coverage offers no separation. Preserve the original
      // catalog and its possible loop refinements in this case.
      return false;
    }

    size_t memberships = 0;
    for (size_t i = 0; i < members.size(); ++i) {
      const auto [si, ei] = members[i];
      const auto gid = member_gid[i];
      const auto& hull = *sites[si][ei].enclosure;
      if (windows[gid].front().begin < hull.begin || windows[gid].back().end > hull.end ||
          atom_indices[gid].size() > kMaxMatrixClusterMemberships - memberships) {
        return false;
      }
      memberships += atom_indices[gid].size();
    }

    std::vector<size_t> ids(occupied.size(), 0);
    for (size_t atom = 0; atom < occupied.size(); ++atom) {
      if (occupied[atom]) {
        ids[atom] = domains.size() + 1;
        domains.push_back(
            {ids[atom], MemorySpace::Mat, Window{boundaries[atom], boundaries[atom + 1]}, nullptr});
        // The atom partition describes possible touches across all visits.
        // It does not establish a per-visit write or compatible loop basis.
        domain_uniform_geom.push_back(false);
      }
    }
    for (size_t i = 0; i < members.size(); ++i) {
      const auto [si, ei] = members[i];
      auto& assigned = effect_domains_[si][ei].atoms;
      const auto projection = visits.find(i);
      for (auto atom : atom_indices[member_gid[i]]) {
        if (projection != visits.end()) {
          const auto& footprint = projection->second;
          const auto mask = footprint.VisitsOverlapping({boundaries[atom], boundaries[atom + 1]});
          if (mask) assigned.push_back({ids[atom], footprint.frame, mask});
        } else {
          assigned.push_back({ids[atom]});
        }
      }
    }
    return true;
  }

 public:
  explicit StorageClasses(const std::string& target) : target_(backend::FindBackendForPtoTarget(target)) {}

  static constexpr size_t kMaxFineClusterDescriptors = 32;

  void Build(const std::vector<std::vector<RawEffect>>& sites, const std::vector<SyncCanonicalRoot>& roots) {
    effect_domains_.assign(sites.size(), {});
    for (size_t s = 0; s < sites.size(); ++s) {
      effect_domains_[s].resize(sites[s].size());
    }

    struct IndexedEffect {
      backend::BufferSyncByteWindow hull;
      size_t site_idx;
      size_t effect_idx;
    };
    std::map<MemorySpace, std::vector<IndexedEffect>> by_space;
    for (size_t s = 0; s < sites.size(); ++s) {
      for (size_t e = 0; e < sites[s].size(); ++e) {
        if (sites[s][e].enclosure) {
          by_space[sites[s][e].space].push_back({*sites[s][e].enclosure, s, e});
        }
      }
    }

    for (auto& [space, entries] : by_space) {
      // Stage 1: O(E log E) 1D byte-hull sweep.
      std::sort(entries.begin(), entries.end(), [](const IndexedEffect& a, const IndexedEffect& b) {
        return std::tie(a.hull.begin, a.hull.end, a.site_idx, a.effect_idx) <
               std::tie(b.hull.begin, b.hull.end, b.site_idx, b.effect_idx);
      });

      struct Cluster {
        backend::BufferSyncByteWindow hull;
        std::vector<std::pair<size_t, size_t>> members;
      };
      std::vector<Cluster> clusters;
      for (const auto& entry : entries) {
        if (!clusters.empty() && entry.hull.begin < clusters.back().hull.end) {
          clusters.back().hull.end = std::max(clusters.back().hull.end, entry.hull.end);
          clusters.back().members.emplace_back(entry.site_idx, entry.effect_idx);
        } else {
          clusters.push_back({entry.hull, {{entry.site_idx, entry.effect_idx}}});
        }
      }

      // Stage 2: refine overlap within each cluster using byte atoms, 2D boxes, or strided lattices.
      for (const auto& cluster : clusters) {
        auto emit_single = [&](const backend::BufferSyncByteWindow& hull, bool uniform_geom,
                               const std::vector<std::pair<size_t, size_t>>& members) {
          const size_t id = domains.size() + 1;
          domains.push_back({id, space, hull, nullptr});
          domain_uniform_geom.push_back(uniform_geom);
          for (const auto& [si, ei] : members) effect_domains_[si][ei].single.domain = id;
        };

        if (cluster.members.size() == 1) {
          emit_single(cluster.hull, true, cluster.members);
          continue;
        }

        auto partition_and_emit = [&](size_t uniq_count, const std::vector<size_t>& member_gid,
                                      const auto& may_overlap) {
          std::vector<size_t> parent(uniq_count);
          std::iota(parent.begin(), parent.end(), 0);
          auto find_root = [&](size_t x) {
            while (parent[x] != x) {
              parent[x] = parent[parent[x]];
              x = parent[x];
            }
            return x;
          };
          for (size_t i = 0; i < uniq_count; ++i) {
            for (size_t j = i + 1; j < uniq_count; ++j) {
              const size_t ri = find_root(i), rj = find_root(j);
              if (ri != rj && may_overlap(i, j)) {
                parent[rj] = ri;
              }
            }
          }
          std::map<size_t, std::vector<std::pair<size_t, size_t>>> comp_members;
          std::map<size_t, size_t> comp_uniq_count;
          std::map<size_t, backend::BufferSyncByteWindow> comp_hull;
          for (size_t i = 0; i < uniq_count; ++i) {
            ++comp_uniq_count[find_root(i)];
          }
          for (size_t idx = 0; idx < cluster.members.size(); ++idx) {
            const size_t root = find_root(member_gid[idx]);
            const auto [si, ei] = cluster.members[idx];
            comp_members[root].push_back({si, ei});
            const auto& enc = *sites[si][ei].enclosure;
            auto it = comp_hull.find(root);
            if (it == comp_hull.end()) {
              comp_hull.emplace(root, enc);
            } else {
              it->second.begin = std::min(it->second.begin, enc.begin);
              it->second.end = std::max(it->second.end, enc.end);
            }
          }
          // Deterministic order by component hull (begin, end, root).
          std::vector<size_t> comp_order;
          comp_order.reserve(comp_members.size());
          for (const auto& [root, _] : comp_members) comp_order.push_back(root);
          std::sort(comp_order.begin(), comp_order.end(), [&](size_t a, size_t b) {
            const auto& ha = comp_hull.at(a);
            const auto& hb = comp_hull.at(b);
            return std::tie(ha.begin, ha.end, a) < std::tie(hb.begin, hb.end, b);
          });
          for (const size_t root : comp_order) {
            emit_single(comp_hull.at(root), comp_uniq_count.at(root) == 1, comp_members.at(root));
          }
        };

        if (space == MemorySpace::Vec) {
          bool all_have = true;
          std::vector<StridedByteFootprint> uniq;
          std::map<std::tuple<int64_t, int64_t, int64_t, int64_t>, size_t> geom_to_id;
          std::vector<size_t> member_gid;
          member_gid.reserve(cluster.members.size());
          for (const auto& [si, ei] : cluster.members) {
            const auto& lat = sites[si][ei].vec_lattice;
            if (!lat) {
              all_have = false;
              break;
            }
            const auto key = std::make_tuple(lat->base, lat->pitch, lat->rows, lat->width);
            auto [it, ins] = geom_to_id.emplace(key, uniq.size());
            if (ins) {
              if (uniq.size() >= kMaxFineClusterDescriptors) {
                all_have = false;
                break;
              }
              uniq.push_back(*lat);
            }
            member_gid.push_back(it->second);
          }
          if (!all_have || uniq.size() == 1) {
            emit_single(cluster.hull, all_have && uniq.size() == 1, cluster.members);
            continue;
          }
          partition_and_emit(uniq.size(), member_gid, [&](size_t i, size_t j) {
            return StridedByteFootprint::MayOverlap(uniq[i], uniq[j]);
          });
        } else {
          // Mat / Left / Right / Acc: 2D MatrixBoxFootprint partitioning.
          bool all_have = true;
          std::vector<MatrixBoxFootprint> uniq;
          std::map<std::tuple<size_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>, size_t>
              box_to_id;
          std::vector<size_t> member_gid;
          member_gid.reserve(cluster.members.size());
          for (const auto& [si, ei] : cluster.members) {
            const auto& box = sites[si][ei].matrix_box;
            if (!box) {
              all_have = false;
              break;
            }
            const auto key = std::make_tuple(box->root_id, box->slot_lo, box->slot_hi, box->row_begin,
                                             box->row_end, box->col_begin, box->col_end);
            auto [it, ins] = box_to_id.emplace(key, uniq.size());
            if (ins) {
              if (uniq.size() >= kMaxFineClusterDescriptors) {
                all_have = false;
                break;
              }
              uniq.push_back(*box);
            }
            member_gid.push_back(it->second);
          }
          if (!all_have || uniq.size() == 1) {
            emit_single(cluster.hull, all_have && uniq.size() == 1, cluster.members);
            continue;
          }
          const bool mixed_roots = std::any_of(
              uniq.begin(), uniq.end(), [&](const auto& box) { return box.root_id != uniq[0].root_id; });
          if (space == MemorySpace::Mat && mixed_roots &&
              TryEmitMatrixAtoms(cluster.members, member_gid, uniq, sites, roots)) {
            continue;
          }
          partition_and_emit(uniq.size(), member_gid, [&](size_t i, size_t j) {
            return MatrixBoxFootprint::MayOverlap(uniq[i], uniq[j], roots);
          });
        }
      }
    }

    // Original lexical effect order gives deterministic IDs, independent of
    // pointer ordering and hash iteration. Roots are retained by the catalog.
    for (size_t s = 0; s < sites.size(); ++s) {
      for (size_t e = 0; e < sites[s].size(); ++e) {
        const auto& effect = sites[s][e];
        if (effect.original_root) {
          auto it = roots_.find(effect.original_root.get());
          if (it == roots_.end()) {
            const auto id = domains.size() + 1;
            it = roots_.emplace(effect.original_root.get(), id).first;
            domains.push_back({id, effect.space, {}, effect.original_root});
            domain_uniform_geom.push_back(false);
          }
          effect_domains_[s][e].single.domain = it->second;
        }
      }
    }
  }

  size_t SingleDomain(size_t site_idx, size_t effect_idx) const {
    return effect_domains_[site_idx][effect_idx].single.domain;
  }
  const EffectDomains& Domains(size_t site_idx, size_t effect_idx) const {
    return effect_domains_[site_idx][effect_idx];
  }
  bool HasUniformGeometry(size_t domain_id) const {
    return domain_id > 0 && domain_id <= domain_uniform_geom.size() && domain_uniform_geom[domain_id - 1];
  }

  std::vector<ConservativeStorageDomain> domains;
  std::vector<bool> domain_uniform_geom;

 private:
  std::vector<std::vector<EffectDomains>> effect_domains_;
  std::unordered_map<const Expr*, size_t> roots_;
};

constexpr size_t kAllPipeLaneCount = kPhysicalPipeCount + 1;  // MTE1..FIX + ALL.
constexpr int64_t kMaxAffineFiberSpan = 8;
constexpr int64_t kMaxModularFiberModulus = 16;

struct FiberKey {
  IterationFiber::Kind kind = IterationFiber::Kind::Wildcard;
  const ForStmt* frame = nullptr;
  int64_t modulus = 0;
  int64_t offset = 0;
  int64_t extent = 0;
  int64_t coeff = 0;
  uint8_t slice_axis = 0;
  IterationFiberBasis basis;

  // For a bounded visit history, the key describes the visits on which this
  // physical atom may be pending at the current CFG cut. An engaged zero
  // mask can still reach a consumer outside this loop after exit widening.
  std::optional<MatrixVisitFootprint::Mask> visits = std::nullopt;
  // The enclosure survives all boundaries. A row stripe additionally
  // distinguishes a current affine visit from earlier visits of that frame.
  std::shared_ptr<const GmTransferFootprint> gm_transfer = nullptr;
  bool earlier_gm_stripe = false;
  bool earlier_gm_row = false;

  static FiberKey Wildcard() { return {}; }
  static FiberKey OnVisits(const ForStmt* loop, MatrixVisitFootprint::Mask mask) {
    FiberKey key;
    key.frame = loop;
    key.visits = mask;
    return key;
  }
  static FiberKey From(const IterationFiber& f) {
    if (f.kind == IterationFiber::Kind::Wildcard || !f.frame) return {};
    return {f.kind, f.frame, f.modulus, f.offset, f.extent, f.coeff, f.slice_axis, f.basis};
  }

  bool operator==(const FiberKey& o) const {
    return kind == o.kind && frame == o.frame && modulus == o.modulus && offset == o.offset &&
           extent == o.extent && coeff == o.coeff && slice_axis == o.slice_axis && basis == o.basis &&
           visits == o.visits && gm_transfer == o.gm_transfer &&
           earlier_gm_stripe == o.earlier_gm_stripe && earlier_gm_row == o.earlier_gm_row;
  }
  bool operator<(const FiberKey& o) const {
    return std::tie(kind, frame, modulus, offset, extent, coeff, slice_axis, basis, visits, gm_transfer,
                    earlier_gm_stripe, earlier_gm_row) <
           std::tie(o.kind, o.frame, o.modulus, o.offset, o.extent, o.coeff, o.slice_axis, o.basis, o.visits,
                    o.gm_transfer, o.earlier_gm_stripe, o.earlier_gm_row);
  }
};

struct SiteEffectFiber {
  MemorySpace space = MemorySpace::DDR;
  PipeType pipe = PipeType::S;
  bool write = false;
  size_t domain = 0;
  FiberKey fiber;
};

struct OriginalChildSite {
  size_t index;
  std::shared_ptr<const RegionGuard> guard;
  const ForStmt* frame;
};

using AffineDomainFrameKey = std::tuple<MemorySpace, size_t, const ForStmt*>;
using AffineDomainBoundsMap = std::map<AffineDomainFrameKey, std::pair<int64_t, int64_t>>;

bool FibersConflict(const FiberKey& a, const FiberKey& b) {
  if (a.visits || b.visits) {
    return !a.visits || !b.visits || a.frame != b.frame || (*a.visits & *b.visits) != 0;
  }
  // Wildcard conflicts with ALL fibers including CompletedPast(L).
  if (a.kind == IterationFiber::Kind::Wildcard || b.kind == IterationFiber::Kind::Wildcard) {
    return true;
  }
  if (a.frame != b.frame || !(a.basis == b.basis)) return true;
  if (a.kind == IterationFiber::Kind::CompletedPast || b.kind == IterationFiber::Kind::CompletedPast) {
    return false;
  }
  if (a.kind == IterationFiber::Kind::ModularSlot && b.kind == IterationFiber::Kind::ModularSlot) {
    return a.modulus != b.modulus || a.offset == b.offset;
  }
  if (a.kind == IterationFiber::Kind::AffineSlice && b.kind == IterationFiber::Kind::AffineSlice) {
    if (a.slice_axis != b.slice_axis || a.coeff != b.coeff) return true;
    return std::max<__int128>(a.offset, b.offset) <
           std::min<__int128>(__int128(a.offset) + a.extent, __int128(b.offset) + b.extent);
  }
  return true;
}

bool GmHistoriesMayOverlap(const FiberKey& a, const FiberKey& b) {
  if (!a.gm_transfer || !b.gm_transfer) return true;
  const auto& lhs = *a.gm_transfer;
  const auto& rhs = *b.gm_transfer;
  if (!lhs.MayOverlap(rhs)) return false;
  if (lhs.descriptor != rhs.descriptor || !lhs.row_stripe || !rhs.row_stripe) return true;
  const auto& left = *lhs.row_stripe;
  const auto& right = *rhs.row_stripe;
  if (left.outer != right.outer || left.pitch != right.pitch) return true;
  if (a.earlier_gm_stripe != b.earlier_gm_stripe) return false;
  if (a.earlier_gm_stripe || !left.inner || left.inner != right.inner || left.step != right.step) return true;
  if (a.earlier_gm_row == b.earlier_gm_row) return true;
  if (a.earlier_gm_row) {
    return __int128(left.first) - left.step + lhs.rows.width > right.first;
  }
  return __int128(right.first) - right.step + rhs.rows.width > left.first;
}

bool StorageMayOverlap(size_t a_domain, const FiberKey& a, size_t b_domain, const FiberKey& b) {
  if (a_domain && b_domain && a_domain != b_domain) return false;
  if (!GmHistoriesMayOverlap(a, b)) return false;
  return !a_domain || !b_domain || FibersConflict(a, b);
}

bool MustCoverFiber(const FiberKey& kill_fiber, const FiberKey& target_fiber) {
  // A possible GM transfer and a bounded may-touch visit mask supply no
  // overwrite certificate, including when their generic fiber is wildcard.
  if (kill_fiber.visits || kill_fiber.gm_transfer) return false;
  if (kill_fiber.kind == IterationFiber::Kind::Wildcard) return true;
  if (target_fiber.kind == IterationFiber::Kind::Wildcard) return false;
  if (kill_fiber.frame != target_fiber.frame || !(kill_fiber.basis == target_fiber.basis)) return false;
  if (kill_fiber.kind == IterationFiber::Kind::ModularSlot &&
      target_fiber.kind == IterationFiber::Kind::ModularSlot) {
    return kill_fiber.modulus == target_fiber.modulus && kill_fiber.offset == target_fiber.offset;
  }
  if (kill_fiber.kind == IterationFiber::Kind::AffineSlice &&
      target_fiber.kind == IterationFiber::Kind::AffineSlice) {
    return kill_fiber.slice_axis == target_fiber.slice_axis && kill_fiber.coeff == target_fiber.coeff &&
           kill_fiber.offset <= target_fiber.offset &&
           __int128(target_fiber.offset) + target_fiber.extent <=
               __int128(kill_fiber.offset) + kill_fiber.extent;
  }
  return false;
}

FiberKey TransformFiberOnBackedge(MemorySpace space, size_t domain, const FiberKey& f, const ForStmt* loop,
                                  const AffineDomainBoundsMap& bounds) {
  if (f.gm_transfer && f.gm_transfer->row_stripe) {
    auto next = f;
    const auto& stripe = *f.gm_transfer->row_stripe;
    next.earlier_gm_stripe |= stripe.outer == loop;
    next.earlier_gm_row |= stripe.inner == loop;
    return next;
  }
  if (f.frame != loop) return f;
  if (f.visits) {
    auto next = f;
    next.visits = static_cast<MatrixVisitFootprint::Mask>(*f.visits << 1);
    return next;
  }
  if (f.kind == IterationFiber::Kind::Wildcard) return f;
  if (f.kind == IterationFiber::Kind::CompletedPast) return f;
  if (f.kind == IterationFiber::Kind::ModularSlot && f.modulus > 0) {
    FiberKey next = f;
    next.offset = PositiveMod128(__int128(f.offset) - f.coeff, f.modulus);
    return next;
  }
  if (f.kind == IterationFiber::Kind::AffineSlice && f.coeff != 0) {
    const auto bit = bounds.find({space, domain, loop});
    if (bit == bounds.end()) return FiberKey::Wildcard();
    const __int128 next_off = __int128(f.offset) - f.coeff;
    if (f.coeff > 0) {
      if (next_off + f.extent <= bit->second.first) {
        return {IterationFiber::Kind::CompletedPast, loop, 0, 0, 0, 0, 0, f.basis};
      }
    } else {
      if (next_off >= bit->second.second) {
        return {IterationFiber::Kind::CompletedPast, loop, 0, 0, 0, 0, 0, f.basis};
      }
    }
    if (next_off < std::numeric_limits<int64_t>::min() || next_off > std::numeric_limits<int64_t>::max() ||
        next_off + f.extent > std::numeric_limits<int64_t>::max()) {
      return FiberKey::Wildcard();
    }
    FiberKey next = f;
    next.offset = static_cast<int64_t>(next_off);
    return next;
  }
  return FiberKey::Wildcard();
}

FiberKey TransformFiberOnExit(const FiberKey& f, const ForStmt* loop) {
  if (f.gm_transfer && f.gm_transfer->row_stripe) {
    auto next = f;
    const auto& stripe = *f.gm_transfer->row_stripe;
    if (stripe.outer == loop) next.earlier_gm_stripe = false;
    if (stripe.inner == loop) next.earlier_gm_row = false;
    return next;
  }
  if (f.frame == loop && (f.visits || f.kind != IterationFiber::Kind::Wildcard)) {
    return FiberKey::Wildcard();
  }
  return f;
}

PipeMask LaneToMask(PipeType pipe) {
  const auto index = static_cast<size_t>(pipe);
  INTERNAL_CHECK(index < kAllPipeLaneCount) << "Internal error: invalid pipeline lane";
  return PipeMask{1} << index;
}

PipeMask NativeSelfCompletion(PipeType pipe, bool scalar_serial) {
  return scalar_serial && pipe == PipeType::S ? LaneToMask(pipe) : 0;
}

void AppendPipeMaskToSet(PipeMask mask, std::set<PipeType>& out) {
  for (size_t index = 0; index < kAllPipeLaneCount; ++index) {
    if ((mask & (PipeMask{1} << index)) != 0) out.insert(static_cast<PipeType>(index));
  }
}

size_t PopCount(PipeMask mask) {
  size_t count = 0;
  for (; mask != 0; mask &= (mask - 1)) ++count;
  return count;
}

// Pass 1 monotone state: tracks live (not cleanly overwritten) read/write pipes per
// (MemorySpace, domain, FiberKey). Domain 0 represents unknown/wildcard storage within `space`.
class LiveStorageState {
 public:
  struct DomainLanes {
    PipeMask reads = 0;
    PipeMask writes = 0;
    bool operator==(const DomainLanes& other) const { return reads == other.reads && writes == other.writes; }
    bool operator!=(const DomainLanes& other) const { return !(*this == other); }
  };

  using Key = std::tuple<MemorySpace, size_t, FiberKey>;

  bool MergeFrom(const LiveStorageState& other) {
    bool changed = false;
    for (const auto& [key, lanes] : other.entries_) {
      auto& dst = entries_[key];
      const DomainLanes before = dst;
      dst.reads |= lanes.reads;
      dst.writes |= lanes.writes;
      if (dst != before) changed = true;
    }
    return changed;
  }

  size_t KillDomain(MemorySpace space, size_t domain, const FiberKey& kill_fiber = FiberKey::Wildcard()) {
    if (domain == 0) return 0;  // Wildcard domain 0 cannot be safely killed.
    size_t killed = 0;
    for (auto it = entries_.lower_bound({space, domain, FiberKey{}});
         it != entries_.end() && std::get<0>(it->first) == space && std::get<1>(it->first) == domain;) {
      if (MustCoverFiber(kill_fiber, std::get<2>(it->first))) {
        killed += PopCount(it->second.reads) + PopCount(it->second.writes);
        it = entries_.erase(it);
      } else {
        ++it;
      }
    }
    return killed;
  }

  size_t CountDomain(MemorySpace space, size_t domain,
                     const FiberKey& kill_fiber = FiberKey::Wildcard()) const {
    if (domain == 0) return 0;
    size_t count = 0;
    for (auto it = entries_.lower_bound({space, domain, FiberKey{}});
         it != entries_.end() && std::get<0>(it->first) == space && std::get<1>(it->first) == domain; ++it) {
      if (MustCoverFiber(kill_fiber, std::get<2>(it->first))) {
        count += PopCount(it->second.reads) + PopCount(it->second.writes);
      }
    }
    return count;
  }

  void AddEffects(const ConservativeAccessSet& added) {
    for (const auto& fact : added) {
      const auto& [space, pipe, write, domain] = fact;
      auto& dst = entries_[{space, domain, FiberKey::Wildcard()}];
      const PipeMask bit = LaneToMask(pipe);
      if (write) {
        dst.writes |= bit;
      } else {
        dst.reads |= bit;
      }
    }
  }

  void AddEffect(const SiteEffectFiber& eff) {
    auto& dst = entries_[{eff.space, eff.domain, eff.fiber}];
    const PipeMask bit = LaneToMask(eff.pipe);
    if (eff.write) {
      dst.writes |= bit;
    } else {
      dst.reads |= bit;
    }
  }

  void AddEffects(const std::vector<SiteEffectFiber>& added) {
    for (const auto& eff : added) AddEffect(eff);
  }

  void ApplyLoopBackedge(const ForStmt* loop, const AffineDomainBoundsMap& bounds) {
    std::map<Key, DomainLanes> next;
    for (const auto& [key, lanes] : entries_) {
      const auto& [space, domain, fiber] = key;
      const FiberKey nf = TransformFiberOnBackedge(space, domain, fiber, loop, bounds);
      auto& dst = next[{space, domain, nf}];
      dst.reads |= lanes.reads;
      dst.writes |= lanes.writes;
    }
    entries_ = std::move(next);
  }

  void ApplyLoopExit(const ForStmt* loop) {
    std::map<Key, DomainLanes> next;
    for (const auto& [key, lanes] : entries_) {
      const auto& [space, domain, fiber] = key;
      const FiberKey nf = TransformFiberOnExit(fiber, loop);
      auto& dst = next[{space, domain, nf}];
      dst.reads |= lanes.reads;
      dst.writes |= lanes.writes;
    }
    entries_ = std::move(next);
  }

  std::set<PipeType> QueryConflicts(const ConservativeAccessFact& consumer,
                                    ConservativeSyncCost& cost) const {
    const auto& [space, pipe, write, domain] = consumer;
    return QueryConflicts(SiteEffectFiber{space, pipe, write, domain, FiberKey::Wildcard()}, cost);
  }

  std::set<PipeType> QueryConflicts(const SiteEffectFiber& consumer, ConservativeSyncCost& cost,
                                    bool readers_only = false, PipeMask exclude = 0) const {
    ++cost.conflict_queries;
    std::set<PipeType> result;
    const auto collect = [&](const DomainLanes& lanes) {
      if (!readers_only) {
        AppendPipeMaskToSet(lanes.writes & ~exclude, result);
      }
      if (consumer.write) {
        AppendPipeMaskToSet(lanes.reads & ~exclude, result);
      }
    };
    if (consumer.domain == 0) {
      for (auto it = entries_.lower_bound({consumer.space, 0, FiberKey{}});
           it != entries_.end() && std::get<0>(it->first) == consumer.space; ++it) {
        if (StorageMayOverlap(std::get<1>(it->first), std::get<2>(it->first), consumer.domain,
                              consumer.fiber)) {
          collect(it->second);
        }
      }
    } else {
      for (const size_t candidate : {size_t{0}, consumer.domain}) {
        for (auto it = entries_.lower_bound({consumer.space, candidate, FiberKey{}});
             it != entries_.end() && std::get<0>(it->first) == consumer.space &&
             std::get<1>(it->first) == candidate;
             ++it) {
          if (StorageMayOverlap(candidate, std::get<2>(it->first), consumer.domain, consumer.fiber)) {
            collect(it->second);
          }
        }
      }
    }
    return result;
  }

  ConservativeAccessSet ToAccessSet() const {
    ConservativeAccessSet result;
    for (const auto& [key, lanes] : entries_) {
      const auto& [space, domain, fiber] = key;
      (void)fiber;
      for (size_t index = 0; index < kAllPipeLaneCount; ++index) {
        const PipeMask bit = PipeMask{1} << index;
        const auto pipe = static_cast<PipeType>(index);
        if ((lanes.reads & bit) != 0) result.emplace(space, pipe, false, domain);
        if ((lanes.writes & bit) != 0) result.emplace(space, pipe, true, domain);
      }
    }
    return result;
  }

  std::vector<SiteEffectFiber> Fibers() const {
    std::vector<SiteEffectFiber> result;
    for (const auto& [key, lanes] : entries_) {
      const auto& [space, domain, fiber] = key;
      for (size_t pipe = 0; pipe < kPhysicalPipeCount; ++pipe) {
        const auto bit = PipeMask{1} << pipe;
        if (lanes.reads & bit) {
          result.push_back({space, static_cast<PipeType>(pipe), false, domain, fiber});
        }
        if (lanes.writes & bit) {
          result.push_back({space, static_cast<PipeType>(pipe), true, domain, fiber});
        }
      }
    }
    return result;
  }

  size_t FactCount() const {
    size_t total = 0;
    for (const auto& [key, lanes] : entries_) {
      (void)key;
      total += PopCount(lanes.reads) + PopCount(lanes.writes);
    }
    return total;
  }

  bool operator!=(const LiveStorageState& other) const { return entries_ != other.entries_; }

 private:
  std::map<Key, DomainLanes> entries_;
};

// Pass 2 sparse delivery-debt lattice (Draft Section 6.4.2-6.4.3).
// Tracks pending completion masks per (space, domain, write, origin_pipe, fiber). A set bit `d`
// indicates that the event on `origin_pipe` is not yet guaranteed ordered before pipe `d`.
// Absent entries carry zero pending debts.
struct DebtKey {
  MemorySpace space;
  size_t domain;
  bool write;
  PipeType src;
  FiberKey fiber;

  bool operator<(const DebtKey& other) const {
    return std::tie(space, domain, write, src, fiber) <
           std::tie(other.space, other.domain, other.write, other.src, other.fiber);
  }
  bool operator==(const DebtKey& other) const {
    return space == other.space && domain == other.domain && write == other.write && src == other.src &&
           fiber == other.fiber;
  }
};

// Adapter for the same sparse domain/fiber representation used by parent
// debt replay. No numeric domain or loop residue leaves this provider.
class ConservativeEffectBoundary {
 public:
  explicit ConservativeEffectBoundary(const std::vector<SiteEffectFiber>& effects) : effects_(effects) {}

  template <class Visit>
  bool VisitEntry(Visit&& visit) const {
    return std::all_of(effects_.begin(), effects_.end(), visit);
  }

  template <class Visit>
  bool VisitExit(Visit&& visit) const {
    return std::all_of(effects_.begin(), effects_.end(), visit);
  }

  RegionOverlap Overlap(const DebtKey& incoming, const SiteEffectFiber& effect) const {
    if (incoming.space != effect.space ||
        !StorageMayOverlap(incoming.domain, incoming.fiber, effect.domain, effect.fiber)) {
      return RegionOverlap::Disjoint;
    }
    // Wildcards and incomparable clocks remain possible conflicts.
    return RegionOverlap::Unknown;
  }

  RegionOverlap Overlap(AllRegionStorage, const SiteEffectFiber&) const { return RegionOverlap::Intersects; }

 private:
  const std::vector<SiteEffectFiber>& effects_;
};

struct IncomingCompletionBoundary {
  bool ProvesCompletionBefore(const RegionEntryPrefix& prefix, const ConservativeChildUse& issue) const {
    return ProvesEntryPrefixBefore(prefix, issue.destination, issue.acquired);
  }
};

class DebtState {
 public:
  bool MergeFrom(const DebtState& other) {
    bool changed = false;
    for (const auto& [key, mask] : other.pending_) {
      auto& dst = pending_[key];
      const PipeMask merged = dst | mask;
      if (merged != dst) {
        dst = merged;
        changed = true;
      }
    }
    return changed;
  }

  // Batched 1-way relay from all sources in `sources_mask` to `dst` in one pass.
  void DeliverSources(PipeMask sources_mask, PipeType dst, const DebtState* excluded = nullptr,
                      const DebtState* capture = nullptr, bool own_effects_only = false) {
    const PipeMask dst_mask = PipeToMask(dst);
    if (sources_mask == 0 || dst_mask == 0) return;
    for (auto it = pending_.begin(); it != pending_.end();) {
      auto pending = it->second;
      if (capture) {
        const auto recorded = capture->pending_.find(it->first);
        // An absent key had no outstanding obligations at the record.
        // Any new issue of the key since the record is in excluded.
        pending = recorded == capture->pending_.end() ? 0 : recorded->second;
      }
      const PipeMask origin = PipeToMask(it->first.src);
      const PipeMask ready = own_effects_only ? origin : (~pending & kAllPhysicalPipesMask) | origin;
      if ((ready & sources_mask) != 0 && (!excluded || !excluded->pending_.count(it->first))) {
        it->second &= ~dst_mask;
      }
      if (it->second == 0) {
        it = pending_.erase(it);
      } else {
        ++it;
      }
    }
  }

  // Only these origin reads are covered on all paths by the selected
  // last-reader transfer. Incidental relay state and every other byte stay
  // pending, including effects issued after the selected source prefix.
  void DeliverBoundaryReader(const RegionalReaderBoundary& boundary) {
    const auto bit = PipeToMask(boundary.destination);
    for (auto it = pending_.begin(); it != pending_.end();) {
      const auto& key = it->first;
      if (key.space == boundary.space && !key.write && key.src == boundary.source &&
          std::binary_search(boundary.domains.begin(), boundary.domains.end(), key.domain)) {
        it->second &= ~bit;
      }
      if (it->second == 0) {
        it = pending_.erase(it);
      } else {
        ++it;
      }
    }
  }

  // The source FIFO covers the conflicting origin reads. The actual child
  // acquire may also prove completion of earlier conflicting destination
  // accesses, e.g. the fill whose bytes the selected store reads.
  void DeliverRetainedReader(const ConservativeRetainedReaderExit& exit, PipeType destination,
                             const std::vector<SiteEffectFiber>& overwrite) {
    for (auto it = pending_.begin(); it != pending_.end();) {
      const auto& key = it->first;
      const bool covered =
          (key.src == exit.source && !key.write) || (exit.acquires_destination && key.src == destination);
      if (covered && ConflictsAny(key, overwrite)) {
        it->second &= ~PipeToMask(destination);
      }
      if (it->second == 0) {
        it = pending_.erase(it);
      } else {
        ++it;
      }
    }
  }

  // Apply a precomputed sequential relay matrix in one pass over `pending_`.
  void ApplyServiceMatrix(const std::array<PipeMask, kPhysicalPipeCount>& matrix) {
    for (auto it = pending_.begin(); it != pending_.end();) {
      const PipeMask ready = (~it->second & kAllPhysicalPipesMask) | PipeToMask(it->first.src);
      PipeMask cleared = 0;
      for (size_t p = 0; p < kPhysicalPipeCount; ++p) {
        if ((ready & (PipeMask{1} << p)) != 0) cleared |= matrix[p];
      }
      it->second &= ~cleared;
      if (it->second == 0) {
        it = pending_.erase(it);
      } else {
        ++it;
      }
    }
  }

  void ApplySummary(const CompletionSummary& summary) {
    for (auto it = pending_.begin(); it != pending_.end();) {
      PipeMask next = it->second;
      for (size_t mid = 0; mid < kPhysicalPipeCount; ++mid) {
        const auto mid_pipe = static_cast<PipeType>(mid);
        const PipeMask mid_bit = PipeMask{1} << mid;
        const bool mid_ready = (it->first.src == mid_pipe) || ((it->second & mid_bit) == 0);
        if (mid_ready) {
          // Strict cross-pipe relays (`q != mid`) propagate already-established readiness.
          const PipeMask strict_relay = summary.relay[mid] & ~mid_bit;
          next &= ~strict_relay;
        }
      }
      if (next == 0) {
        it = pending_.erase(it);
      } else {
        it->second = next;
        ++it;
      }
    }
  }

  void KillDomain(MemorySpace space, size_t domain, const FiberKey& kill_fiber = FiberKey::Wildcard()) {
    if (domain == 0) return;
    for (auto it = pending_.lower_bound({space, domain, false, PipeType::MTE1, FiberKey{}});
         it != pending_.end() && it->first.space == space && it->first.domain == domain;) {
      if (MustCoverFiber(kill_fiber, it->first.fiber)) {
        it = pending_.erase(it);
      } else {
        ++it;
      }
    }
  }

  void AddEffects(const ConservativeAccessSet& added, bool scalar_serial,
                  const CompletionSummary* summary = nullptr) {
    for (const auto& fact : added) {
      const auto& [space, pipe, write, domain] = fact;
      AddOneEffect(space, pipe, write, domain, FiberKey::Wildcard(), scalar_serial, summary);
    }
  }

  void AddEffect(const SiteEffectFiber& eff, bool scalar_serial, const CompletionSummary* summary = nullptr) {
    AddOneEffect(eff.space, eff.pipe, eff.write, eff.domain, eff.fiber, scalar_serial, summary);
  }

  void AddEffects(const std::vector<SiteEffectFiber>& added, bool scalar_serial,
                  const CompletionSummary* summary = nullptr) {
    for (const auto& eff : added) AddEffect(eff, scalar_serial, summary);
  }

  void ApplyLoopBackedge(const ForStmt* loop, const AffineDomainBoundsMap& bounds) {
    std::map<DebtKey, PipeMask> next;
    for (const auto& [key, mask] : pending_) {
      DebtKey nk = key;
      nk.fiber = TransformFiberOnBackedge(key.space, key.domain, key.fiber, loop, bounds);
      next[nk] |= mask;
    }
    pending_ = std::move(next);
  }

  void ApplyLoopExit(const ForStmt* loop) {
    std::map<DebtKey, PipeMask> next;
    for (const auto& [key, mask] : pending_) {
      DebtKey nk = key;
      nk.fiber = TransformFiberOnExit(key.fiber, loop);
      next[nk] |= mask;
    }
    pending_ = std::move(next);
  }

  // Returns true iff every pending debt from `source` that conflicts with `site_effects`
  // is already guaranteed complete at `probe`.
  bool CoversConflicts(PipeType source, PipeType probe,
                       const std::vector<SiteEffectFiber>& site_effects) const {
    const PipeMask probe_mask = PipeToMask(probe);
    if (probe_mask == 0) return false;
    for (const auto& [key, mask] : pending_) {
      if (key.src != source) continue;
      if (!ConflictsAny(key, site_effects)) continue;
      if ((mask & probe_mask) != 0) return false;
    }
    return true;
  }

  // Only debts that predate the inline recipe enter this query. A record
  // inside the recipe captures all such work issued on its source, plus
  // whichever other entry prefixes that source had acquired at record time.
  bool CoversInlineUse(const ConservativeChildUse& issue, const std::vector<SiteEffectFiber>& effects) const {
    const IncomingCompletionBoundary boundary;
    for (const auto& [key, pending] : pending_) {
      const RegionEntryPrefix prefix{key.src, pending};
      if (CompletionBeforeRegionIssue(boundary, prefix, issue) == RegionCompletion::Proved) continue;
      if (ConflictsAny(key, effects)) return false;
    }
    return true;
  }

  std::vector<PipeType> Select(const std::vector<PipeType>& required, PipeType destination,
                               const std::vector<SiteEffectFiber>& site_effects) const {
    const size_t count = required.size();
    std::vector<bool> base(count);
    std::vector<std::vector<bool>> coverage(count, std::vector<bool>(count));
    for (size_t requirement = 0; requirement < count; ++requirement) {
      base[requirement] = CoversConflicts(required[requirement], destination, site_effects);
      for (size_t candidate = 0; candidate < count; ++candidate) {
        coverage[candidate][requirement] =
            required[candidate] == required[requirement] ||
            CoversConflicts(required[requirement], required[candidate], site_effects);
      }
    }
    std::vector<PipeType> selected;
    for (const auto candidate : SelectConservativeCompletionCover(base, coverage)) {
      selected.push_back(required[candidate]);
    }
    return selected;
  }

  size_t FactCount() const { return pending_.size(); }

  bool operator==(const DebtState& other) const { return pending_ == other.pending_; }
  bool operator!=(const DebtState& other) const { return !(*this == other); }

 private:
  void AddOneEffect(MemorySpace space, PipeType pipe, bool write, size_t domain, const FiberKey& fiber,
                    bool scalar_serial, const CompletionSummary* summary) {
    if (pipe == PipeType::ALL) return;
    const PipeMask pipe_bit = PipeToMask(pipe);
    PipeMask initial = kAllPhysicalPipesMask & ~NativeSelfCompletion(pipe, scalar_serial);
    if (summary != nullptr) {
      const size_t idx = static_cast<size_t>(pipe);
      if (idx < kPhysicalPipeCount) {
        // Keep self-pipe bit unless intra-pipe ordering is guaranteed; clear strict safe destinations.
        initial &= ~(summary->post_write_safe[idx] & ~pipe_bit);
      }
    }
    if (initial != 0) {
      pending_[{space, domain, write, pipe, fiber}] |= initial;
    }
  }

  static bool ConflictsAny(const DebtKey& key, const std::vector<SiteEffectFiber>& site_effects) {
    return !FirstRegionConflicts(ConservativeEffectBoundary(site_effects), key,
                                 [](const auto&, RegionOverlap) { return false; });
  }

  std::map<DebtKey, PipeMask> pending_;
};

struct CfgVertex {
  enum class Kind { Nop, Site, Child, BranchMerge, LoopBackedge, LoopExit, NativeCompletion };
  Kind kind = Kind::Nop;
  size_t index = 0;
  std::vector<size_t> preds;
  std::vector<size_t> succs;
  const ForStmt* loop = nullptr;
  PipeMask withheld_services = 0;
  // The two predecessor entries of a predicate run precede its merge in
  // taken/skipped order. They remain separate for a guarded child certificate.
  ExprPtr branch_condition{};
  size_t branch_entry = 0;
  std::optional<std::pair<PipeType, PipeType>> withheld_child_service{};
  const ImportedLocalCut* native_completion = nullptr;
};

struct End {
  bool returned = false;
};

class Builder {
 public:
  Builder(const FunctionPtr& function, std::string target,
          const std::vector<std::shared_ptr<const NativeSyncChild>>& retained,
          const std::vector<std::shared_ptr<const EventfulSyncChild>>& eventful,
          bool retain_incoming_diagnostics, bool enable_refresh_kill, const SyncParameterBounds& parameters,
          const std::optional<std::pair<int64_t, int64_t>>& blocks, bool enable_loop_prefixes,
          const ImportedLocalSync* imported, bool enable_precise_captures,
          const GmAliasPartition& gm_partition = {}, const OffsetAlignmentQuery& aligned_offset = {},
          const SyncRegionImport* shared_import = nullptr)
      : function_(function),
        target_(std::move(target)),
        gm_partition_(gm_partition),
        aligned_offset_(aligned_offset),
        parameters_(parameters),
        blocks_(blocks),
        scalar_serial_(backend::RequireLocalSyncExecutionContract(target_).scalar_prefix_serialized),
        owned_import_(shared_import && shared_import->MatchesBounds(function, target_, parameters, blocks)
                          ? nullptr
                          : std::make_unique<SyncRegionImport>(function, target_, parameters, blocks)),
        import_(owned_import_ ? *owned_import_ : *shared_import),
        trip_prover_(import_.Prover()),
        resolver_(import_.Resolver(/*resolve_peer_slots=*/false)),
        retain_incoming_diagnostics_(retain_incoming_diagnostics),
        enable_refresh_kill_(enable_refresh_kill),
        enable_loop_prefixes_(enable_loop_prefixes),
        imported_(imported),
        enable_precise_captures_(enable_precise_captures) {
    import_.RequireScalarLayout();
    const auto* context = PassContext::Current();
    disjoint_gm_ = gm_partition.ValidatedDisjointGM().value_or(context && context->GetAutoSyncDisjointGM());
    scopes_.emplace_back();
    for (size_t i = 0; i < function->params_.size(); ++i) {
      const auto& parameter = function->params_[i];
      const auto& type = parameter->GetType();
      CHECK_SPAN(
          As<ScalarType>(type) || As<TensorType>(type) || As<BufferType>(type) || As<MultiBufferType>(type),
          parameter->span_)
          << "Conservative synchronization: parameter requires an invocation ownership/readiness contract";
      Bind(parameter);
    }
    for (const auto& formal : import_.GmFormals()) {
      gm_roots_.emplace(formal.param.get(), formal.gm_root);
      if (formal.gm_root && !gm_partition.IsolatedFormals().empty()) {
        const auto representative = gm_partition.Representative(formal.param_index);
        auto [entry, inserted] = caller_gm_domains_.emplace(formal.gm_root.get(), representative);
        // Conflicting identities for one placed base make it a wildcard.
        // Once set, the wildcard stays even if another formal agrees.
        if (!inserted && entry->second != representative) {
          entry->second = nullptr;
        }
      }
    }
    for (const auto& child : retained) {
      CHECK(child) << "Conservative synchronization: missing retained child certificate";
      child->ValidateFor(function, target_);
      CHECK(child_index_.emplace(child->Scope().get(), children.size()).second)
          << "Conservative synchronization: duplicate retained child scope";
      children.push_back({child->Scope(), {}, {}, {}, {}, {}, CompletionSummary::Identity()});
    }
    for (const auto& child : eventful) {
      CHECK(child) << "Conservative synchronization: missing eventful child certificate";
      child->ValidateFor(function, target_);
      CHECK(!child->RequiresDisjointGM() || disjoint_gm_)
          << "Eventful child requires its original disjoint GM contract";
      const size_t child_idx = children.size();
      if (child->IsSubblock()) {
        window_slices_by_seq_[child->WindowSeq().get()].push_back(
            {child->WindowBegin(), child->WindowEnd(), child_idx});
        children.push_back({child->Scope(),
                            {},
                            {},
                            {},
                            child,
                            {},
                            CompletionSummary::Identity(),
                            false,
                            child->WindowSeq(),
                            child->WindowBegin(),
                            child->WindowEnd(),
                            std::nullopt});
      } else {
        CHECK(child_index_.emplace(child->Scope().get(), child_idx).second)
            << "Conservative synchronization: duplicate retained child scope";
        children.push_back({child->Scope(), {}, {}, {}, child, {}, CompletionSummary::Identity()});
      }
    }
  }

  void RegisterInlineSubblocks(const std::vector<InlineExactSubBlock>& inline_subblocks) {
    for (const auto& block : inline_subblocks) {
      const size_t child_idx = children.size();
      window_slices_by_seq_[block.window_seq.get()].push_back(
          {block.window_begin, block.window_end, child_idx});
      children.push_back({nullptr,
                          {},
                          {},
                          {},
                          nullptr,
                          {},
                          block.completion,
                          false,
                          block.window_seq,
                          block.window_begin,
                          block.window_end,
                          block});
    }
    for (auto& [seq, slices] : window_slices_by_seq_) {
      std::sort(slices.begin(), slices.end(),
                [](const SliceWindow& a, const SliceWindow& b) { return a.begin < b.begin; });
      for (size_t i = 1; i < slices.size(); ++i) {
        CHECK(slices[i - 1].end <= slices[i].begin)
            << "Conservative synchronization: overlapping sub-block slices";
      }
    }
  }

  static CompletionSummary ComputeRecipeCompletionSummary(const StmtPtr& recipe, FunctionType func_type,
                                                          const std::string& target,
                                                          const PipeMask base_active,
                                                          const ForStmt* child_scope,
                                                          const SyncControlRangeProver* trip_prover) {
    CompletionSummary base = CompletionSummary::Identity();
    base.has_bypass_path = true;
    base.active = base_active;
    if (!recipe) return base;

    std::vector<CompletionVertex> vertices;
    std::vector<std::pair<size_t, size_t>> edges;
    const size_t entry_v = vertices.size();
    vertices.push_back(CompletionVertex{});
    std::unordered_map<const Expr*, PipeMask> local_tokens;
    PipeMask written_pipes = 0;

    auto find_pipe_arg = [](const CallPtr& call, const char* key) -> std::optional<PipeType> {
      for (const auto& [name, val] : call->kwargs_) {
        if (name != key) continue;
        return static_cast<PipeType>(AnyCast<int>(val, name));
      }
      for (const auto& [name, val] : call->attrs_) {
        if (name != key) continue;
        return static_cast<PipeType>(AnyCast<int>(val, name));
      }
      return std::nullopt;
    };

    auto new_vertex = [&](CompletionVertex vertex) {
      const size_t id = vertices.size();
      vertices.push_back(std::move(vertex));
      return id;
    };

    auto emit_payload = [&](const CallPtr& call, size_t cur) -> size_t {
      if (!call || GetLogicalSyncKind(call->op_) != LogicalSyncKind::None ||
          backend::QualifyBufferSyncNonPayload(call, target))
        return cur;
      const auto op = backend::QualifyBufferSyncOperation(call, func_type, target);
      const PipeMask mask = PipeToMask(op.Implementation().Pipe());
      if (mask == 0) return cur;
      written_pipes |= mask;
      for (auto& [tok, tok_mask] : local_tokens) tok_mask &= ~mask;
      CompletionVertex op_v;
      op_v.write_pipes = mask;
      const size_t v = new_vertex(std::move(op_v));
      edges.emplace_back(cur, v);
      return v;
    };

    auto is_const_unit_trip = [](const ForStmt* loop) -> bool {
      if (!loop || loop->kind_ != ForKind::Sequential) return false;
      const auto start = As<ConstInt>(loop->start_);
      const auto stop = As<ConstInt>(loop->stop_);
      const auto step = As<ConstInt>(loop->step_);
      return start && stop && step && step->value_ > 0 && stop->value_ > start->value_ &&
             (__int128(stop->value_) - start->value_) <= step->value_;
    };

    std::function<size_t(const StmtPtr&, size_t)> build = [&](const StmtPtr& stmt, size_t cur) -> size_t {
      if (!stmt) return cur;
      if (const auto seq = As<SeqStmts>(stmt)) {
        for (const auto& child : seq->stmts_) cur = build(child, cur);
        return cur;
      }
      if (const auto branch = As<IfStmt>(stmt)) {
        const auto saved_tokens = local_tokens;
        const PipeMask saved_written = written_pipes;
        written_pipes = 0;
        const size_t then_exit = build(branch->then_body_->stmts_, cur);
        const auto then_tokens = local_tokens;
        const PipeMask then_written = written_pipes;
        local_tokens = saved_tokens;
        written_pipes = 0;
        const size_t else_exit = branch->HasElse() ? build(branch->else_body_->stmts_, cur) : cur;
        const PipeMask else_written = written_pipes;
        written_pipes = saved_written | then_written | else_written;
        for (auto it = local_tokens.begin(); it != local_tokens.end();) {
          const auto found = then_tokens.find(it->first);
          if (found == then_tokens.end()) {
            it = local_tokens.erase(it);
          } else {
            it->second &= found->second;
            ++it;
          }
        }
        const size_t merge = new_vertex(CompletionVertex{});
        edges.emplace_back(then_exit, merge);
        edges.emplace_back(else_exit, merge);
        return merge;
      }
      if (const auto loop = As<ForStmt>(stmt)) {
        const bool is_child_root = loop->HasAttr(kClosedSyncChildAttr);
        const bool unit_const = is_const_unit_trip(loop.get());
        const bool positive_trip =
            unit_const ||
            (trip_prover && (is_child_root ? (child_scope && trip_prover->IsPositiveTrip(child_scope))
                                           : trip_prover->IsPositiveTripCompatible(loop.get())));
        const bool exact_one_trip =
            is_child_root &&
            (unit_const || (trip_prover && child_scope && trip_prover->IsPositiveTrip(child_scope) &&
                            trip_prover->IsAtMostOneTrip(child_scope)));
        if (exact_one_trip) {
          return build(loop->body_->stmts_, cur);
        }
        const auto saved_tokens = local_tokens;
        const PipeMask outer_written = written_pipes;
        written_pipes = 0;
        const size_t hdr = new_vertex(CompletionVertex{});
        edges.emplace_back(cur, hdr);
        local_tokens.clear();
        const size_t body_exit = build(loop->body_->stmts_, hdr);
        edges.emplace_back(body_exit, hdr);
        const PipeMask loop_written = written_pipes;
        local_tokens = saved_tokens;
        for (auto& [tok, tok_mask] : local_tokens) tok_mask &= ~loop_written;
        written_pipes = outer_written | loop_written;
        return positive_trip ? body_exit : hdr;
      }
      if (const auto loop = As<WhileStmt>(stmt)) {
        const auto saved_tokens = local_tokens;
        const PipeMask outer_written = written_pipes;
        written_pipes = 0;
        const size_t hdr = new_vertex(CompletionVertex{});
        edges.emplace_back(cur, hdr);
        local_tokens.clear();
        const size_t body_exit = build(loop->body_->stmts_, hdr);
        edges.emplace_back(body_exit, hdr);
        const PipeMask loop_written = written_pipes;
        local_tokens = saved_tokens;
        for (auto& [tok, tok_mask] : local_tokens) tok_mask &= ~loop_written;
        written_pipes = outer_written | loop_written;
        return hdr;
      }
      if (const auto assign = As<AssignStmt>(stmt)) {
        if (As<SyncTokenType>(assign->var_->GetType())) {
          if (const auto rhs = AsVarLike(assign->value_)) {
            const auto found = local_tokens.find(rhs.get());
            local_tokens[assign->var_.get()] = found == local_tokens.end() ? 0 : found->second;
          } else if (const auto call = As<Call>(assign->value_)) {
            if (IsOp(call, "sync.record")) {
              if (const auto pipe = find_pipe_arg(call, "pipe")) {
                local_tokens[assign->var_.get()] = PipeToMask(*pipe);
              }
            } else if (IsOp(call, "sync.completed")) {
              local_tokens[assign->var_.get()] = 0;
            } else if (IsOp(call, "sync.join")) {
              PipeMask mask = 0;
              bool all_known = !call->args_.empty();
              for (const auto& arg : call->args_) {
                const auto v = AsVarLike(arg);
                const auto found = v ? local_tokens.find(v.get()) : local_tokens.end();
                if (found == local_tokens.end()) {
                  all_known = false;
                  break;
                }
                mask |= found->second;
              }
              local_tokens[assign->var_.get()] = all_known ? mask : 0;
            } else {
              local_tokens.erase(assign->var_.get());
            }
          } else {
            local_tokens.erase(assign->var_.get());
          }
          return cur;
        }
        return emit_payload(As<Call>(assign->value_), cur);
      }
      if (const auto eval = As<EvalStmt>(stmt)) {
        if (const auto call = As<Call>(eval->expr_)) {
          if (IsOp(call, "sync.wait") && !call->args_.empty()) {
            const auto v = AsVarLike(call->args_[0]);
            if (const auto found = v ? local_tokens.find(v.get()) : local_tokens.end();
                found != local_tokens.end() && found->second != 0) {
              if (const auto dst = find_pipe_arg(call, "dst_pipe")) {
                CompletionVertex sync_v;
                for (size_t p = 0; p < kPhysicalPipeCount; ++p) {
                  if ((found->second & (PipeMask{1} << p)) != 0) {
                    sync_v.pre_syncs.push_back(
                        CompletionSyncEdge{static_cast<PipeType>(p), *dst, /*bidirectional=*/false});
                  }
                }
                const size_t node = new_vertex(std::move(sync_v));
                edges.emplace_back(cur, node);
                return node;
              }
            }
            return cur;
          }
          return emit_payload(call, cur);
        }
      }
      return cur;
    };

    const size_t tail = build(recipe, entry_v);
    const size_t exit_v = new_vertex(CompletionVertex{});
    edges.emplace_back(tail, exit_v);
    auto summary = SolveCompletionTransfer(vertices, edges, entry_v, exit_v).summary;
    const PipeMask added_active = base.active & ~summary.active;
    for (size_t p = 0; p < kPhysicalPipeCount; ++p) {
      if ((added_active & (PipeMask{1} << p)) != 0) {
        summary.post_write_safe[p] = PipeMask{1} << p;
      }
    }
    summary.active |= base.active;
    return summary;
  }

  CompletionSummary ComputeEventfulCompletionSummary(const ConservativeSyncChildEntry& entry) const {
    PipeMask base_active = 0;
    for (const auto& fact : entry.effects) {
      const PipeType pipe = std::get<1>(fact);
      if (pipe != PipeType::ALL) base_active |= PipeToMask(pipe);
    }
    const StmtPtr recipe = entry.inline_subblock
                               ? entry.inline_subblock->spliced_seq
                               : (entry.eventful ? entry.eventful->LogicalRecipe() : StmtPtr{});
    return ComputeRecipeCompletionSummary(recipe, function_->func_type_, target_, base_active,
                                          entry.scope.get(), &trip_prover_);
  }

  void Build() {
    Read(function_->body_);
    RefineStorage();
    child_exit_fibers_.resize(children.size());
    const auto range_work = trip_prover_.Work();
    cost.range_indexed_definitions = range_work.indexed_definitions;
    cost.range_footprint_queries = range_work.footprint_queries;
    cost.range_fallback_definitions = range_work.fallback_definitions;
    for (size_t idx = 0; idx < children.size(); ++idx) {
      auto& child = children[idx];
      std::vector<OriginalChildSite> child_sites;
      if (child.IsSubblockSlice()) {
        CHECK(seen_slice_children_.count(idx) != 0)
            << "Retained sub-block child is outside the original semantic input";
        for (size_t k = child.window_begin; k < child.window_end; ++k) {
          CollectChildEffects(child.window_seq->stmts_[k], child.effects, child_sites);
        }
      } else {
        CHECK(seen_children_.count(child.scope.get()) != 0)
            << "Retained child is outside the original semantic input";
        CollectChildEffects(child.scope, child.effects, child_sites);
      }
      child.completion = ComputeEventfulCompletionSummary(child);
      IndexChildBoundary(child, child_sites, child_exit_fibers_[idx]);
    }
  }

  std::optional<RotatingPrefixCapturePlan> PlanCaptures() const {
    if (imported_ || !enable_loop_prefixes_ || !disjoint_gm_) {
      return std::nullopt;
    }
    try {
      auto plan = PlanRotatingPrefixes(function_, sites, resolver_);
      if (!plan || children.empty()) return plan;
      // The seed, prefetch, and consumer are ordinary cuts. A retained sibling
      // following the visit loop cannot replace any of those cuts during export.
      class Siblings : public IRVisitor {
       public:
        const ForStmt* visits = nullptr;
        std::set<const Stmt*> following;
        bool found = false;
        void VisitStmt_(const SeqStmtsPtr& seq) override {
          for (const auto& stmt : seq->stmts_) {
            if (found) {
              following.insert(stmt.get());
            } else if (stmt.get() == visits) {
              found = true;
            } else if (As<ForStmt>(stmt) || As<SeqStmts>(stmt)) {
              VisitStmt(stmt);
            }
          }
        }
        void VisitExpr(const ExprPtr&) override {}
      } siblings;
      siblings.visits = plan->visits.get();
      siblings.VisitFunction(function_);
      ConservativeAccessSet parent_effects;
      for (size_t i = 0; i < sites.size(); ++i) {
        if (!inside_child_[i]) parent_effects.insert(sites[i].effects.begin(), sites[i].effects.end());
      }
      for (const auto& child : children) {
        if (child.IsSubblockSlice() || !siblings.following.count(child.scope.get())) return std::nullopt;
        // Frame-independent domain separation holds across the enclosing backedge.
        // A shared read is harmless. Keep the incumbent for a possible crossing write.
        for (const auto& [cs, cp, cw, cd] : child.effects) {
          for (const auto& [ps, pp, pw, pd] : parent_effects) {
            if (ps == cs && (cw || pw) && (!cd || !pd || cd == pd)) return std::nullopt;
          }
        }
      }
      return plan;
    } catch (const pypto::ValueError&) {
      return std::nullopt;
    }
  }

  std::vector<ConservativeSyncSite> PrimitiveSites() {
    std::vector<ConservativeSyncSite> result;
    for (size_t index = 0; index < sites.size(); ++index)
      if (!inside_child_[index]) result.push_back(std::move(sites[index]));
    return result;
  }

  ConservativeAccessSet Solve(bool choose_consumer_prefixes) {
    std::vector<CfgVertex> cfg;
    const size_t cfg_entry = 0;
    cfg.push_back({CfgVertex::Kind::Nop, 0, {}, {}});
    const size_t body_exit = BuildSubCfg(function_->body_, cfg_entry, cfg);
    const size_t cfg_exit = cfg.size();
    cfg.push_back({CfgVertex::Kind::Nop, 0, {}, {}});
    AddCfgEdge(cfg, body_exit, cfg_exit);

    std::vector<size_t> rpo;
    std::vector<size_t> rpo_pos;
    ComputeRpo(cfg, cfg_entry, rpo, rpo_pos);

    bool has_backedge = false;
    for (const size_t u : rpo) {
      for (const size_t v : cfg[u].succs) {
        if (rpo_pos[v] <= rpo_pos[u]) {
          has_backedge = true;
          break;
        }
      }
      if (has_backedge) break;
    }

    if (!has_backedge) {
      auto exit = SolveAcyclic(cfg, rpo, cfg_exit);
      TryPreciseCaptures(cfg, rpo, rpo_pos, cfg_entry);
      CheckCaptureObservers();
      CertifyChildEntryOmissions(cfg, rpo, rpo_pos);
      if (choose_consumer_prefixes) {
        TryRetainedReaderExits(cfg, rpo, rpo_pos);
        TryConsumerPrefixes(cfg, rpo, rpo_pos);
      }
      return exit;
    }

    std::vector<LiveStorageState> live_in, live_out;
    SolveLiveStorage(cfg, rpo, rpo_pos, cfg_entry, live_in, live_out);
    ExtractSourcePipeServices(cfg, rpo, live_in, live_out);
    const auto before_selection = cost;
    SelectAndCertifyDebts(cfg, rpo, rpo_pos, cfg_entry);
    if (imported_ && enable_precise_captures_) {
      // Nominate the regional crossing before a speculative prefix can claim
      // the same source-to-overwrite service. All debt is replayed below.
      reader_boundary = QueryRegionalReaderBoundary(function_, sites, domains, target_, imported_);
    }
    TryPreciseCaptures(cfg, rpo, rpo_pos, cfg_entry);
    if (enable_loop_prefixes_) {
      TryProducerPrefix(cfg, rpo, rpo_pos, cfg_entry, before_selection);
      TryLoopEntrySplit();
      TryScopedReaderRelease();
      TryFirstOverwriteRelease(cfg, live_in);
      TryAlternatingSlotRelease(cfg, live_in);
    }
    if (enable_precise_captures_ && !loop_capture_sources_.empty()) {
      TryLoopEntrySplit(/*precise_captures=*/true);
    }

    CheckCaptureObservers();
    TryBorrowReleases(cfg, rpo, rpo_pos);
    CertifyChildEntryOmissions(cfg, rpo, rpo_pos);
    if (choose_consumer_prefixes || imported_) TryRegionalReaderBoundary(cfg, rpo, rpo_pos);
    if (choose_consumer_prefixes) {
      TryConsumerPrefixes(cfg, rpo, rpo_pos);
      TryEarlierEntryCaptures();
      TryFanoutReaderReleases();
      TryRetainedReaderExits(cfg, rpo, rpo_pos);
    }
    return retain_incoming_diagnostics_ ? live_out[cfg_exit].ToAccessSet() : ConservativeAccessSet{};
  }

  bool CertifyEarlierPrefixes(const ConservativeSyncAnalysis& baseline,
                              const std::vector<EarlierPeerPrefix>& moves) {
    if (sites.size() != baseline.Sites().size()) {
      return false;
    }
    for (size_t i = 0; i < sites.size(); ++i) {
      if (sites[i].cut != baseline.Sites()[i].cut) {
        return false;
      }
    }
    // Recover the bounded first-visit CFG used by the original proof. Only
    // phases that actually survived into the fixed schedule are relevant.
    NominatePreciseCaptures(function_->body_);
    sites = baseline.Sites();
    rechecking_prefixes_ = true;
    LoopEntryPhases phases{{}, std::vector<std::optional<size_t>>(sites.size()), {}};
    VisitLeafLoops(function_->body_,
                   [&](const ForStmtPtr& loop) { AddLoopEntryPhase(loop, nullptr, phases); });
    const auto guarded = [](const auto& site) { return site.guarded_capture.has_value(); };
    if (static_cast<size_t>(std::count_if(sites.begin(), sites.end(), guarded)) != phases.heads.size()) {
      return false;
    }
    for (const auto& [loop, head] : phases.heads) {
      prefix_phase_loops_.emplace(loop->loop_var_.get(), std::make_pair(loop.get(), head.site));
    }
    AppendFirstVisitSites(phases);
    for (const auto& [index, capture] : first_prefix_deliveries_) {
      auto& pipes = sites[index].source_pipes;
      const auto source = std::find(pipes.begin(), pipes.end(), sites[capture.record_site].pipe);
      if (source == pipes.end()) {
        return false;
      }
      pipes.erase(source);
    }
    for (const auto& move : moves) {
      if (!InstallEarlierPrefixProof(move, phases)) {
        return false;
      }
    }
    return CheckFixedPrefixDebts(phases);
  }

  std::vector<ConservativeSyncSite> sites;
  std::optional<std::vector<ConservativeSyncSite>> consumer_prefix_sites;
  std::vector<ConservativeSyncChildEntry> children;
  ConservativeSyncCost cost;
  std::vector<ConservativeStorageDomain> domains;
  RegionalReaderBoundary reader_boundary;
  bool disjoint_gm_ = false;

 private:
  static void AddCfgEdge(std::vector<CfgVertex>& cfg, size_t from, size_t to) {
    auto& succs = cfg[from].succs;
    if (std::find(succs.begin(), succs.end(), to) == succs.end()) {
      succs.push_back(to);
      cfg[to].preds.push_back(from);
    }
  }

  struct LoopEntryPhases {
    struct Head {
      size_t site;
      PipeMask body_pipes;
    };
    std::map<ForStmtPtr, Head> heads;
    std::vector<std::optional<size_t>> first_sites;  // Original site index to first-visit analysis site.
    std::vector<size_t> first_visit_copies;          // Original indices in the order they will be copied.
  };

  struct OverwritePhases {
    // An alternating split follows the same original CFG twice. Each
    // backedge advances the physical fibers by exactly one original visit.
    const ForStmt* alternating_loop = nullptr;
    bool odd_visit = false;
    std::vector<std::vector<size_t>> odd_vertices;
    using Visit = std::pair<const ForStmt*, bool>;  // true on entry, false on a backedge
    // Governed by both a CFG-vertex cap during BuildSubCfg (kMaxSplitCfgVertices)
    // and DebtReplayBudget::kMaxWork during fixed-point replay.
    static constexpr size_t kMaxNestedSplits = 6;
    static constexpr size_t kMaxSplitCfgVertices = 4096;
    struct Occurrence {
      size_t vertex;
      std::vector<Visit> visits;
    };

    // The mask for each split loop names candidate reader pipes originating
    // outside the loop. An enclosing split can have an empty candidate mask.
    std::unordered_map<const ForStmt*, PipeMask> loops;
    std::vector<Visit> active;
    std::vector<std::vector<Occurrence>> occurrences;
  };

  // Charge every merge and transfer before copying its debt map. The phase
  // refinement is optional and must fall back before its replay can grow
  // with an unusually large number of independent storage facts.
  struct DebtReplayBudget {
    static constexpr size_t kMaxWork = 500000;
    size_t remaining = kMaxWork;
    size_t visits = 0;

    bool Charge(size_t facts) {
      if (facts >= remaining) {
        remaining = 0;
        return false;
      }
      remaining -= facts + 1;
      return true;
    }
  };

  struct FirstPrefixCapture {
    size_t record_site;
    size_t wait_site;
    ExprPtr condition;
    DebtState displaced_effects;
  };

  struct EarlierPrefixDelivery {
    PipeType source;
    DebtState excluded;
    std::vector<size_t> capture_path;  // Empty for legacy sibling and latch moves.
  };

  struct ConsumerPrefixDelivery {
    PipeMask sources;
    DebtState excluded;
    // The flat retained recipe owns its internal acquires. The mask lists
    // the origin queues whose prefixes the recipe has proved at this cut.
    bool inside_inline_child;
  };

  bool InstallEarlierPrefixProof(const EarlierPeerPrefix& move, const LoopEntryPhases& phases) {
    const auto found = site_index_.find(move.consumer);
    if (found == site_index_.end()) {
      return false;
    }
    const auto consumer = found->second;
    if (!std::binary_search(sites[consumer].source_pipes.begin(), sites[consumer].source_pipes.end(),
                            move.source)) {
      return false;
    }
    DebtState displaced;
    std::vector<size_t> path;
    const auto record = site_index_.find(move.reader_record);
    if (move.reader_record &&
        (record == site_index_.end() || sites[record->second].pipe != move.source || move.backedge_iv)) {
      return false;
    }
    for (const auto* statement : move.displaced) {
      const auto site = site_index_.find(statement);
      if (site == site_index_.end() || (!move.reader_record && sites[site->second].pipe != move.source)) {
        return false;
      }
      displaced.AddEffects(site_effect_fibers_[site->second], scalar_serial_);
      if (move.reader_record) {
        path.push_back(site->second);
      }
    }
    if (move.reader_record) {
      path.push_back(record->second);
    }
    const auto first = phases.first_sites[consumer];
    if (move.backedge_iv) {
      const auto loop = prefix_phase_loops_.find(move.backedge_iv);
      if (loop == prefix_phase_loops_.end() || loop->second.second != consumer) {
        return false;
      }
      displaced.ApplyLoopBackedge(loop->second.first, affine_domain_bounds_);
    } else if (first) {
      std::vector<size_t> first_path;
      for (const auto index : path) {
        if (!phases.first_sites[index]) {
          return false;
        }
        first_path.push_back(*phases.first_sites[index]);
      }
      earlier_deliveries_.emplace(*first,
                                  EarlierPrefixDelivery{move.source, displaced, std::move(first_path)});
    }
    return earlier_deliveries_
        .emplace(consumer, EarlierPrefixDelivery{move.source, std::move(displaced), std::move(path)})
        .second;
  }

  bool MapReaderRecordVertices(const std::vector<CfgVertex>& cfg, const std::vector<size_t>& rpo) {
    for (const auto vertex : rpo) {
      if (cfg[vertex].kind != CfgVertex::Kind::Site) {
        continue;
      }
      const auto index = cfg[vertex].index;
      const auto delivery = earlier_deliveries_.find(index);
      if (delivery == earlier_deliveries_.end() || delivery->second.capture_path.empty()) {
        continue;
      }
      // Each wait is paired with its matching CFG occurrence of the record.
      // Follow the exact same-sequence payload cuts, with no intervening merge,
      // loop edge or opaque child changing the lifetime of the snapshot.
      auto record = vertex;
      for (const auto previous : delivery->second.capture_path) {
        const auto& predecessors = cfg[record].preds;
        if (predecessors.size() != 1) {
          return false;
        }
        record = predecessors.front();
        if (cfg[record].kind != CfgVertex::Kind::Site || cfg[record].index != previous) {
          return false;
        }
      }
      if (!reader_record_vertices_.emplace(index, record).second) {
        return false;
      }
      reader_record_dependents_[record].push_back(vertex);
    }
    return true;
  }

  bool CheckFixedPrefixDebts(const LoopEntryPhases& phases) {
    std::vector<CfgVertex> cfg{{CfgVertex::Kind::Nop, 0, {}, {}}};
    BuildSubCfg(function_->body_, 0, cfg, &phases);
    std::vector<size_t> rpo, rpo_pos;
    ComputeRpo(cfg, 0, rpo, rpo_pos);
    if (!MapReaderRecordVertices(cfg, rpo)) {
      return false;
    }
    return CoversFixedDebts(cfg, rpo, rpo_pos);
  }

  bool RequiresPhasedDebtReplay() const {
    // The original CFG cannot grant a delivery whose activation or capture
    // cut exists only in a separate phase-expanded proof.
    return std::any_of(sites.begin(), sites.end(), [](const auto& site) {
      return site.loop_entry || site.precise_capture || site.guarded_capture || !site.guarded_services.empty();
    });
  }

  void TryRegionalReaderBoundary(const std::vector<CfgVertex>& cfg, const std::vector<size_t>& rpo,
                                 const std::vector<size_t>& rpo_pos) {
    if ((!imported_ && !enable_loop_prefixes_) || RequiresPhasedDebtReplay() ||
        std::any_of(sites.begin(), sites.end(), [](const auto& site) { return site.post_destination; })) {
      reader_boundary.status = RegionalReaderBoundary::Status::Unknown;
      return;
    }
    if (!imported_ || !enable_precise_captures_) {
      reader_boundary = QueryRegionalReaderBoundary(function_, sites, domains, target_, imported_);
    }
    if (reader_boundary.status != RegionalReaderBoundary::Status::LastReader) return;
    // On every path reaching the overwrite the selected record covers all
    // current reads of its slot. Earlier visits have already closed their own
    // obligation. Replay still checks every other byte and relay.
    replay_reader_boundary_ = site_index_.at(reader_boundary.overwrite.get());
    DebtReplayBudget budget;
    std::set<size_t> missing_local;
    bool covered = CoversFixedDebts(cfg, rpo, rpo_pos, &budget, &missing_local);
    if (!covered && budget.remaining && !missing_local.empty()) {
      ConservativeAccessSet seam_effects;
      std::vector<OriginalChildSite> seam_sites;
      CollectChildEffects(reader_boundary.parent, seam_effects, seam_sites);
      std::unordered_set<size_t> seam_indices;
      for (const auto& site : seam_sites) seam_indices.insert(site.index);
      const auto source = reader_boundary.source;
      // Restore only named, unresolved original requirements inside the seam.
      // An uncovered relay, child entry or sibling requirement refuses.
      const bool eligible = std::all_of(missing_local.begin(), missing_local.end(), [&](size_t i) {
        return !inside_child_[i] && !sites[i].post_destination &&
               seam_indices.count(i);
      });
      if (eligible) {
        for (const auto i : missing_local) {
          SetEntryService(sites[i].source_pipes, source, true);
        }
        covered = CoversFixedDebts(cfg, rpo, rpo_pos, &budget);
        for (const auto i : missing_local) {
          SetEntryService(sites[i].source_pipes, source, false);
          if (covered) {
            reader_boundary.restore_local_services.push_back(sites[i].cut);
          }
        }
      }
    }
    replay_reader_boundary_.reset();
    cost.certificate_visits += budget.visits;
    if (!covered) {
      reader_boundary.status = RegionalReaderBoundary::Status::Unknown;
      if (reader_boundary.limitation.empty()) {
        reader_boundary.limitation = "reader crossing leaves an uncovered parent dependence";
      }
    }
  }

  std::optional<ConservativeRetainedReaderExit> FindRetainedReaderExit(
      const ConservativeSyncChildEntry& child, size_t consumer, const RegionStorageDomains& storage,
      RegionCrossingQueries& crossings) {
    // Guarded and repeated reader results take the regional reader path.
    // This transport retains the legacy single root publication already
    // present in a closed child's recipe.
    if (!child.eventful || child.IsSubblockSlice() || !child.boundary.qualified || child.boundary.may_skip) {
      return std::nullopt;
    }
    auto recipe = child.eventful->LogicalRecipe();
    if (const auto sequence = As<SeqStmts>(recipe); sequence && !sequence->stmts_.empty()) {
      recipe = sequence->stmts_.back();
    }
    const auto loop = As<ForStmt>(recipe);
    if (!LiteralIndexLoop::From(loop.get(), std::numeric_limits<int64_t>::max())) {
      return std::nullopt;
    }
    const auto captures = FindRetainedReaderCaptures(loop);
    if (captures.empty()) {
      return std::nullopt;
    }
    const auto& site = sites[consumer];
    const auto& overwrite = site_effect_fibers_[consumer];
    std::unordered_map<const Stmt*, bool> hits;
    std::vector<RegionByteFact> exact_exit;
    bool exact = true;
    for (const auto& target : overwrite) {
      if (target.space == MemorySpace::DDR) {
        // GM uses caller-proved alias classes and has no endpoint byte basis.
        for (const auto& use : child.boundary.uses) {
          for (const auto& access : site_effect_fibers_[use.site]) {
            if (access.space == target.space && (access.write || target.write) &&
                (access.domain == target.domain || access.domain == 0 || target.domain == 0)) {
              hits[use.cut.get()] |= !access.write && access.domain && target.domain;
              exact = false;
            }
          }
        }
        continue;
      }
      const auto found = storage.find({target.space, target.domain});
      const auto extent = found == storage.end() ? std::nullopt : found->second->enclosure;
      const RegionByteAccess request{function_.get(), target.space, extent, target.write,
                                     RegionBoundaryQuality::Enclosure};
      const auto boundary = crossings.Retained(child, storage, request, {PipeType::ALL, 0}, exact);
      if (boundary.closed.quality == RegionBoundaryQuality::Unknown) return std::nullopt;
      for (const auto& fact : boundary.closed.first_conflicts) {
        hits[fact.cut.get()] |= !fact.access.write && fact.overlap != RegionOverlap::Unknown;
      }
      exact = boundary.exit && boundary.exit->Boundary().quality == RegionBoundaryQuality::Exact;
      if (exact) {
        const auto& outstanding = boundary.exit->Boundary().outstanding;
        std::copy_if(outstanding.begin(), outstanding.end(), std::back_inserter(exact_exit),
                     [&](const auto& fact) { return target.write || fact.access.write; });
      }
    }
    CallPtr last_destination_conflict;
    for (const auto& use : child.boundary.uses) {
      if (use.destination == site.pipe && hits.count(use.cut.get())) {
        last_destination_conflict = sites[use.site].operation;
      }
    }
    for (const auto source : site.source_pipes) {
      if (source == site.pipe || source == PipeType::S || site.pipe == PipeType::S) {
        continue;
      }
      const ConservativeSyncSite* last_conflict = nullptr;
      bool read = false, disjoint_tail = false;
      for (const auto& use : child.boundary.uses) {
        if (use.destination != source) {
          continue;
        }
        const auto hit = hits.find(use.cut.get());
        if (hit != hits.end()) {
          last_conflict = &sites[use.site];
          read = hit->second;
          disjoint_tail = false;
        } else {
          disjoint_tail = true;
        }
      }
      if (!last_conflict || !read || !disjoint_tail) {
        continue;
      }
      if (exact && std::any_of(exact_exit.begin(), exact_exit.end(), [&](const auto& fact) {
            return fact.pipe == source &&
                   (fact.access.write || !fact.operation || fact.operation != last_conflict->operation);
          }))
        continue;
      for (size_t result = 0; result < captures.size(); ++result) {
        const auto& capture = captures[result];
        if (capture && capture->source == source &&
            transform_utils::GetCallFromStmt(capture->reader) == last_conflict->operation) {
          return ConservativeRetainedReaderExit{
              child.scope, result, source,
              RetainedReaderAcquires(loop, *capture, site.pipe, last_destination_conflict)};
        }
      }
    }
    return std::nullopt;
  }

  void TryRetainedReaderExits(const std::vector<CfgVertex>& cfg, const std::vector<size_t>& rpo,
                              const std::vector<size_t>& rpo_pos) {
    const auto root = As<SeqStmts>(function_->body_);
    if (imported_ || !enable_loop_prefixes_ || children.empty() || !root || RequiresPhasedDebtReplay()) {
      return;
    }
    // Each transport has one publication and one consumption per invocation.
    // Keep both in the root sequence until repeated region lifetimes can be
    // proved. An immediate CFG predecessor excludes intervening payload work.
    std::unordered_set<const Stmt*> root_cuts;
    for (const auto& statement : root->stmts_) {
      root_cuts.insert(statement.get());
    }
    const auto storage = IndexRegionStorageDomains(domains);
    RegionCrossingQueries crossings(function_, target_, blocks_, parameters_, gm_partition_.IsolatedFormals(),
                                    sites.size());
    std::vector<size_t> candidates;
    for (const size_t vertex : rpo) {
      const auto& node = cfg[vertex];
      if (node.kind != CfgVertex::Kind::Site || node.preds.size() != 1) {
        continue;
      }
      const auto& predecessor = cfg[node.preds.front()];
      auto& site = sites[node.index];
      if (predecessor.kind != CfgVertex::Kind::Child || !root_cuts.count(site.cut.get())) {
        continue;
      }
      const auto& child = children[predecessor.index];
      if (!root_cuts.count(child.scope.get())) {
        continue;
      }
      if (auto candidate = FindRetainedReaderExit(child, node.index, storage, crossings)) {
        site.retained_reader_exit = std::move(candidate);
        candidates.push_back(node.index);
      }
    }
    const auto query_cost = crossings.Cost();
    cost.region_queries += query_cost.queries;
    cost.region_cache_hits += query_cost.cache_hits;
    cost.region_finite_builds += query_cost.finite_builds;
    cost.region_trace_visits += query_cost.trace_visits;
    cost.region_budget_refusals += query_cost.site_budget_refusals;
    if (candidates.empty()) {
      return;
    }
    // Replay jointly so subsequent relays and child entry removals are checked
    // against the early snapshots. A rejected seam does not invalidate an
    // independently certifiable sibling.
    replay_retained_reader_exits_ = true;
    DebtReplayBudget budget;
    if (!CoversFixedDebts(cfg, rpo, rpo_pos, &budget)) {
      std::vector<ConservativeRetainedReaderExit> proposals;
      for (const auto candidate : candidates) {
        proposals.push_back(*sites[candidate].retained_reader_exit);
        sites[candidate].retained_reader_exit.reset();
      }
      for (size_t i = 0; i < candidates.size() && budget.remaining; ++i) {
        auto& proposal = sites[candidates[i]].retained_reader_exit;
        proposal = std::move(proposals[i]);
        if (!CoversFixedDebts(cfg, rpo, rpo_pos, &budget)) {
          proposal.reset();
        }
      }
    }
    replay_retained_reader_exits_ = false;
    cost.certificate_visits += budget.visits;
  }

  bool CoversFixedDebts(const std::vector<CfgVertex>& cfg, const std::vector<size_t>& rpo,
                        const std::vector<size_t>& rpo_pos, DebtReplayBudget* budget = nullptr,
                        std::set<size_t>* missing_same_pipe = nullptr) {
    std::vector<DebtState> in, out;
    std::vector<bool> visited;
    if (!SolveDebtFixedPoint(/*use_selected=*/true, cfg, rpo, rpo_pos, in, out, visited, budget)) {
      return false;
    }
    for (const size_t vertex : rpo) {
      if (cfg[vertex].kind == CfgVertex::Kind::Child) {
        const size_t index = cfg[vertex].index;
        ApplyChildEntry(in[vertex], cfg[vertex]);
        if (!CoversChildEntry(index, in[vertex])) {
          if (missing_same_pipe) {
            missing_same_pipe->clear();
          }
          return false;
        }
        continue;
      }
      if (cfg[vertex].kind != CfgVertex::Kind::Site) {
        continue;
      }
      const auto index = cfg[vertex].index;
      const auto& site = sites[index];
      auto known = std::move(in[vertex]);
      ApplySelectedDeliveries(known, index, site.source_pipes, &out, cfg[vertex].withheld_services,
                              /*checking_site=*/true);
      for (const auto required : site.required_source_pipes) {
        if (known.CoversConflicts(required, site.pipe, site_effect_fibers_[index])) {
          continue;
        }
        if (!missing_same_pipe) {
          return false;
        }
        if (required != reader_boundary.source || required != site.pipe ||
            std::binary_search(site.source_pipes.begin(), site.source_pipes.end(), required)) {
          missing_same_pipe->clear();
          return false;
        }
        missing_same_pipe->insert(index);
      }
    }
    return !missing_same_pipe || missing_same_pipe->empty();
  }

  std::optional<bool> EvaluateVisitCondition(const ExprPtr& condition,
                                             const std::vector<OverwritePhases::Visit>& visits,
                                             size_t& budget) const {
    if (budget == 0) {
      return std::nullopt;
    }
    --budget;
    if (const auto literal = As<ConstBool>(condition)) {
      return literal->value_;
    }
    if (const auto var = As<Var>(condition)) {
      const auto definition = ssa_defs_.find(var.get());
      if (definition != ssa_defs_.end()) {
        return EvaluateVisitCondition(definition->second, visits, budget);
      }
    }
    if (const auto negate = As<Not>(condition)) {
      const auto value = EvaluateVisitCondition(negate->operand_, visits, budget);
      return value ? std::make_optional(!*value) : std::nullopt;
    }
    const auto comparison = As<BinaryExpr>(condition);
    if (!comparison) {
      return std::nullopt;
    }
    const bool is_and = static_cast<bool>(As<And>(condition));
    if (is_and || As<Or>(condition)) {
      const auto left = EvaluateVisitCondition(comparison->left_, visits, budget);
      const auto right = EvaluateVisitCondition(comparison->right_, visits, budget);
      if (left == !is_and || right == !is_and) {
        return !is_and;
      }
      return left && right ? std::make_optional(is_and) : std::nullopt;
    }
    const bool is_equal = static_cast<bool>(As<Eq>(condition));
    if (is_equal || As<Ne>(condition)) {
      for (const auto& [loop, first] : visits) {
        const auto matches = [&](const ExprPtr& iv, const ExprPtr& start) {
          if (iv != loop->loop_var_) {
            return false;
          }
          const auto lhs = As<ConstInt>(start), rhs = As<ConstInt>(loop->start_);
          return start == loop->start_ ||
                 (lhs && rhs && lhs->dtype() == rhs->dtype() && lhs->value_ == rhs->value_);
        };
        const bool iv_on_left = matches(comparison->left_, comparison->right_);
        if (iv_on_left || matches(comparison->right_, comparison->left_)) {
          return first == is_equal;
        }
      }
    }
    return std::nullopt;
  }

  size_t BuildSequenceRange(const std::vector<StmtPtr>& stmts, size_t begin, size_t end, size_t entry,
                            std::vector<CfgVertex>& cfg, const LoopEntryPhases* phases, bool first_visit,
                            OverwritePhases* overwrite) const {
    for (auto i = begin; i < end;) {
      auto branch = As<IfStmt>(stmts[i]);
      if (overwrite || !branch || child_index_.count(stmts[i].get())) {
        entry = BuildSubCfg(stmts[i++], entry, cfg, phases, first_visit, overwrite);
        continue;
      }
      // Read() qualified a pure condition over immutable SSA values. Repeated
      // tests in this visit take the same arm, including across descriptor
      // updates. Join once, before a different decision or an ordinary issue.
      const auto condition = branch->condition_;
      const size_t branch_entry = entry;
      size_t taken = entry, skipped = entry;
      do {
        taken = BuildSubCfg(branch->then_body_->stmts_, taken, cfg, phases, first_visit);
        if (branch->HasElse())
          skipped = BuildSubCfg(branch->else_body_->stmts_, skipped, cfg, phases, first_visit);
        ++i;
        while (i < end && !site_index_.count(stmts[i].get()) && !child_index_.count(stmts[i].get()) &&
               PrefixMetadata(stmts[i]))
          ++i;
        branch = i < end && !child_index_.count(stmts[i].get()) ? As<IfStmt>(stmts[i]) : nullptr;
      } while (branch && structural_equal(condition, branch->condition_));
      entry = cfg.size();
      cfg.push_back({CfgVertex::Kind::BranchMerge, 0, {}, {}});
      cfg.back().branch_condition = condition;
      cfg.back().branch_entry = branch_entry;
      AddCfgEdge(cfg, taken, entry);
      AddCfgEdge(cfg, skipped, entry);
    }
    return entry;
  }

  size_t BuildSubCfg(const StmtPtr& statement, size_t entry, std::vector<CfgVertex>& cfg,
                     const LoopEntryPhases* phases = nullptr, bool first_visit = false,
                     OverwritePhases* overwrite = nullptr) const {
    if (const auto child = child_index_.find(statement.get()); child != child_index_.end()) {
      const size_t node = cfg.size();
      cfg.push_back({CfgVertex::Kind::Child, child->second, {}, {}});
      AddCfgEdge(cfg, entry, node);
      return node;
    }
    if (const auto site = site_index_.find(statement.get()); site != site_index_.end()) {
      const size_t node = cfg.size();
      const auto index = first_visit ? phases->first_sites[site->second].value() : site->second;
      cfg.push_back({CfgVertex::Kind::Site, index, {}, {}});
      AddCfgEdge(cfg, entry, node);
      if (overwrite) {
        overwrite->occurrences[index].push_back({node, overwrite->active});
        if (overwrite->odd_visit) overwrite->odd_vertices[index].push_back(node);
      }
      return node;
    }
    if (const auto native = native_completions_.find(statement.get()); native != native_completions_.end()) {
      const size_t node = cfg.size();
      cfg.push_back({CfgVertex::Kind::NativeCompletion, 0, {}, {}});
      cfg.back().native_completion = native->second;
      AddCfgEdge(cfg, entry, node);
      return node;
    }
    if (const auto seq = As<SeqStmts>(statement)) {
      size_t cur = entry;
      const auto wit = window_slices_by_seq_.find(seq.get());
      size_t begin = 0;
      if (wit != window_slices_by_seq_.end()) {
        for (const auto& slice : wit->second) {
          cur = BuildSequenceRange(seq->stmts_, begin, slice.begin, cur, cfg, phases, first_visit, overwrite);
          const size_t node = cfg.size();
          cfg.push_back({CfgVertex::Kind::Child, slice.child_idx, {}, {}});
          AddCfgEdge(cfg, cur, node);
          cur = node;
          begin = slice.end;
        }
      }
      return BuildSequenceRange(seq->stmts_, begin, seq->stmts_.size(), cur, cfg, phases, first_visit,
                                overwrite);
    }
    if (const auto branch = As<IfStmt>(statement)) {
      if (overwrite && !overwrite->active.empty()) {
        size_t budget = 16;
        if (const auto value = EvaluateVisitCondition(branch->condition_, overwrite->active, budget)) {
          if (*value) {
            return BuildSubCfg(branch->then_body_->stmts_, entry, cfg, phases, first_visit, overwrite);
          }
          return branch->HasElse()
                     ? BuildSubCfg(branch->else_body_->stmts_, entry, cfg, phases, first_visit, overwrite)
                     : entry;
        }
      }
      const size_t then_exit =
          BuildSubCfg(branch->then_body_->stmts_, entry, cfg, phases, first_visit, overwrite);
      const size_t else_exit = branch->HasElse() ? BuildSubCfg(branch->else_body_->stmts_, entry, cfg, phases,
                                                               first_visit, overwrite)
                                                 : entry;
      const size_t merge = cfg.size();
      cfg.push_back({CfgVertex::Kind::BranchMerge, 0, {}, {}});
      AddCfgEdge(cfg, then_exit, merge);
      AddCfgEdge(cfg, else_exit, merge);
      return merge;
    }
    if (const auto loop = As<ForStmt>(statement)) {
      const bool positive = trip_prover_.IsPositiveTrip(loop.get());
      const bool at_most_one = trip_prover_.IsAtMostOneTrip(loop.get());
      const bool has_fibers = loops_with_fibers_.count(loop.get()) != 0;
      auto wrap_exit = [&](size_t exit_node) -> size_t {
        if (!has_fibers) return exit_node;
        const size_t exit_v = cfg.size();
        cfg.push_back({CfgVertex::Kind::LoopExit, 0, {}, {}, loop.get()});
        AddCfgEdge(cfg, exit_node, exit_v);
        return exit_v;
      };
      if (overwrite && overwrite->alternating_loop == loop.get()) {
        overwrite->active.emplace_back(loop.get(), true);
        auto first_exit = BuildSubCfg(loop->body_->stmts_, entry, cfg, nullptr, false, overwrite);
        overwrite->active.back().second = false;
        const size_t odd = cfg.size();
        cfg.push_back({CfgVertex::Kind::LoopBackedge, 0, {}, {}, loop.get()});
        AddCfgEdge(cfg, first_exit, odd);
        overwrite->odd_visit = true;
        const size_t odd_exit = BuildSubCfg(loop->body_->stmts_, odd, cfg, nullptr, false, overwrite);
        overwrite->odd_visit = false;
        const size_t even = cfg.size();
        cfg.push_back({CfgVertex::Kind::LoopBackedge, 0, {}, {}, loop.get()});
        AddCfgEdge(cfg, odd_exit, even);
        const size_t even_exit = BuildSubCfg(loop->body_->stmts_, even, cfg, nullptr, false, overwrite);
        AddCfgEdge(cfg, even_exit, odd);
        overwrite->active.pop_back();
        const size_t merge = cfg.size();
        cfg.push_back({CfgVertex::Kind::BranchMerge, 0, {}, {}});
        for (auto end : {first_exit, odd_exit, even_exit}) AddCfgEdge(cfg, end, merge);
        return wrap_exit(merge);
      }
      const bool split_legacy = phases && phases->heads.count(loop) != 0;
      const bool split_overwrite = overwrite && overwrite->loops.count(loop.get()) != 0 &&
                                   overwrite->active.size() < OverwritePhases::kMaxNestedSplits &&
                                   cfg.size() < OverwritePhases::kMaxSplitCfgVertices;
      if (split_legacy || split_overwrite) {
        // The first body receives entry debt only. Both backedges enter the
        // steady header, and an unproved trip count retains the skipped path.
        if (split_overwrite) {
          overwrite->active.emplace_back(loop.get(), true);
        }
        const size_t first_exit =
            BuildSubCfg(loop->body_->stmts_, entry, cfg, phases, split_legacy, overwrite);
        const size_t steady_header = cfg.size();
        cfg.push_back({CfgVertex::Kind::Nop, 0, {}, {}});
        if (split_overwrite) {
          overwrite->active.back().second = false;
        }
        const size_t steady_exit =
            BuildSubCfg(loop->body_->stmts_, steady_header, cfg, nullptr, false, overwrite);
        if (split_overwrite) {
          overwrite->active.pop_back();
        }
        for (const size_t body_exit : {first_exit, steady_exit}) {
          const size_t backedge = cfg.size();
          cfg.push_back({CfgVertex::Kind::LoopBackedge, 0, {}, {}, loop.get()});
          AddCfgEdge(cfg, body_exit, backedge);
          AddCfgEdge(cfg, backedge, steady_header);
        }
        const size_t merge = cfg.size();
        cfg.push_back({CfgVertex::Kind::BranchMerge, 0, {}, {}});
        if (!positive) AddCfgEdge(cfg, entry, merge);
        AddCfgEdge(cfg, first_exit, merge);
        AddCfgEdge(cfg, steady_exit, merge);
        return wrap_exit(merge);
      }
      if (!As<ConstInt>(loop->start_) && at_most_one) {
        if (positive) {
          return wrap_exit(BuildSubCfg(loop->body_->stmts_, entry, cfg, phases, false, overwrite));
        }
        const size_t body_exit = BuildSubCfg(loop->body_->stmts_, entry, cfg, phases, false, overwrite);
        const size_t merge = cfg.size();
        cfg.push_back({CfgVertex::Kind::BranchMerge, 0, {}, {}});
        AddCfgEdge(cfg, entry, merge);
        AddCfgEdge(cfg, body_exit, merge);
        return wrap_exit(merge);
      }
      if (IsSpmdAtMostOneTripFor(loop, ssa_defs_)) {
        const size_t body_exit = BuildSubCfg(loop->body_->stmts_, entry, cfg, phases, false, overwrite);
        const size_t merge = cfg.size();
        cfg.push_back({CfgVertex::Kind::BranchMerge, 0, {}, {}});
        AddCfgEdge(cfg, entry, merge);
        AddCfgEdge(cfg, body_exit, merge);
        return wrap_exit(merge);
      }
      const size_t header = cfg.size();
      cfg.push_back({CfgVertex::Kind::Nop, 0, {}, {}});
      AddCfgEdge(cfg, entry, header);
      const size_t body_exit = BuildSubCfg(loop->body_->stmts_, header, cfg, phases, false, overwrite);
      if (has_fibers) {
        const size_t backedge = cfg.size();
        cfg.push_back({CfgVertex::Kind::LoopBackedge, 0, {}, {}, loop.get()});
        AddCfgEdge(cfg, body_exit, backedge);
        AddCfgEdge(cfg, backedge, header);
      } else {
        AddCfgEdge(cfg, body_exit, header);
      }
      return wrap_exit(positive ? body_exit : header);
    }
    if (const auto loop = As<WhileStmt>(statement)) {
      const size_t header = cfg.size();
      cfg.push_back({CfgVertex::Kind::Nop, 0, {}, {}});
      AddCfgEdge(cfg, entry, header);
      const size_t body_exit = BuildSubCfg(loop->body_->stmts_, header, cfg, phases, false, overwrite);
      AddCfgEdge(cfg, body_exit, header);
      return header;
    }
    return entry;
  }

  static void ComputeRpo(const std::vector<CfgVertex>& cfg, size_t entry, std::vector<size_t>& rpo,
                         std::vector<size_t>& rpo_pos) {
    const size_t n = cfg.size();
    std::vector<bool> seen(n, false);
    std::vector<size_t> post_order;
    post_order.reserve(n);
    std::vector<std::pair<size_t, size_t>> stack;
    seen[entry] = true;
    stack.emplace_back(entry, 0);
    while (!stack.empty()) {
      auto& [u, idx] = stack.back();
      if (idx < cfg[u].succs.size()) {
        const size_t v = cfg[u].succs[idx++];
        if (!seen[v]) {
          seen[v] = true;
          stack.emplace_back(v, 0);
        }
      } else {
        post_order.push_back(u);
        stack.pop_back();
      }
    }
    rpo.assign(post_order.rbegin(), post_order.rend());
    rpo_pos.assign(n, n);
    for (size_t i = 0; i < rpo.size(); ++i) rpo_pos[rpo[i]] = i;
  }

  LiveStorageState TransferLiveStorage(const CfgVertex& vertex, LiveStorageState state) const {
    if (vertex.native_completion &&
        vertex.native_completion->local_completion == ImportedLocalCut::LocalCompletion::Drain) {
      return {};
    }
    if (vertex.kind == CfgVertex::Kind::Site) {
      if (enable_refresh_kill_) {
        for (const auto& [space, domain, kill_fiber] : site_refresh_fibers_[vertex.index]) {
          state.KillDomain(space, domain, kill_fiber);
        }
      }
      state.AddEffects(site_effect_fibers_[vertex.index]);
    } else if (vertex.kind == CfgVertex::Kind::Child) {
      const auto& child = children[vertex.index];
      if (child.boundary.qualified) {
        OutstandingAtRegionExit(ConservativeEffectBoundary(child_exit_fibers_[vertex.index]), AllRegionStorage{},
                                [&](const auto& effect, RegionOverlap) {
                                  state.AddEffect(effect);
                                  return true;
                                });
      } else {
        state.AddEffects(child.effects);
      }
    } else if (vertex.kind == CfgVertex::Kind::LoopBackedge && vertex.loop) {
      state.ApplyLoopBackedge(vertex.loop, affine_domain_bounds_);
    } else if (vertex.kind == CfgVertex::Kind::LoopExit && vertex.loop) {
      state.ApplyLoopExit(vertex.loop);
    }
    return state;
  }

  std::vector<uint64_t> ComputeReachingChildDirs(const std::vector<CfgVertex>& cfg) const {
    const size_t n = cfg.size();
    std::vector<uint64_t> reaching_child_dirs(n, 0);
    std::queue<size_t> q;
    for (size_t w = 0; w < n; ++w) {
      if (cfg[w].kind != CfgVertex::Kind::Child) continue;
      const auto& w_entry = children[cfg[w].index];
      // InlineExactSubBlock (`eventful == nullptr`) uses parent IDs, never a private child palette.
      if (!w_entry.eventful) continue;
      uint64_t mask = 0;
      for (const auto& [producer, consumer] : w_entry.eventful->ResourceDirections()) {
        mask |= SyncDirectionBit(producer, consumer);
      }
      if (mask == 0) continue;
      for (const size_t nxt : cfg[w].succs) {
        const uint64_t before = reaching_child_dirs[nxt];
        reaching_child_dirs[nxt] |= mask;
        if (reaching_child_dirs[nxt] != before) q.push(nxt);
      }
    }
    while (!q.empty()) {
      const size_t x = q.front();
      q.pop();
      const uint64_t mask = reaching_child_dirs[x];
      for (const size_t nxt : cfg[x].succs) {
        const uint64_t before = reaching_child_dirs[nxt];
        reaching_child_dirs[nxt] |= mask;
        if (reaching_child_dirs[nxt] != before) q.push(nxt);
      }
    }
    return reaching_child_dirs;
  }

  // Conflict queries used for motion and liveness still see every access.
  // Only the conversion of a storage conflict into a service uses native order.
  std::set<PipeType> RequiredSources(const LiveStorageState& incoming, const SiteEffectFiber& effect) {
    const auto native = NativeSelfCompletion(effect.pipe, scalar_serial_);
    return incoming.QueryConflicts(effect, cost, /*readers_only=*/false, native);
  }

  std::set<PipeType> RequiredSources(const LiveStorageState& incoming, const ConservativeAccessFact& effect) {
    const auto& [space, pipe, write, domain] = effect;
    return RequiredSources(incoming, SiteEffectFiber{space, pipe, write, domain, FiberKey::Wildcard()});
  }

  static bool CfgNodeReachesSelf(const std::vector<CfgVertex>& cfg, size_t target) {
    std::vector<bool> visited(cfg.size(), false);
    std::queue<size_t> q;
    for (const size_t nxt : cfg[target].succs) {
      if (nxt == target) return true;
      if (!visited[nxt]) {
        visited[nxt] = true;
        q.push(nxt);
      }
    }
    while (!q.empty()) {
      const size_t u = q.front();
      q.pop();
      for (const size_t nxt : cfg[u].succs) {
        if (nxt == target) return true;
        if (!visited[nxt]) {
          visited[nxt] = true;
          q.push(nxt);
        }
      }
    }
    return false;
  }

  static uint64_t CollectRearmServices(ConservativeSyncChildEntry& entry, uint64_t reaching_mask,
                                       std::set<std::pair<PipeType, PipeType>>& services) {
    if (!entry.eventful) return 0;
    uint64_t conflict = 0;
    entry.rearm_services.clear();
    for (const auto& [producer, consumer] : entry.eventful->ResourceDirections()) {
      const uint64_t bit = SyncDirectionBit(producer, consumer);
      if ((reaching_mask & bit) != 0) {
        // The previous child's consuming wait must complete before this
        // child can publish into the same directional palette.
        services.emplace(consumer, producer);
        entry.rearm_services.emplace_back(consumer, producer);
        conflict |= bit;
      }
    }
    std::sort(entry.rearm_services.begin(), entry.rearm_services.end());
    return conflict;
  }

  ConservativeAccessSet SolveAcyclic(const std::vector<CfgVertex>& cfg, const std::vector<size_t>& rpo,
                                     size_t cfg_exit) {
    const size_t n = cfg.size();
    const std::vector<uint64_t> reaching_child_dirs = ComputeReachingChildDirs(cfg);

    // Pass 1: Fused live-storage transfer and conflict extraction with immediate
    // predecessor state release so straight-line sequences hold O(1) active maps.
    std::vector<LiveStorageState> live_out(n);
    std::vector<size_t> rem_succs(n);
    for (size_t u = 0; u < n; ++u) rem_succs[u] = cfg[u].succs.size();
    ConservativeAccessSet tracked_facts;
    for (const size_t u : rpo) {
      const auto& v = cfg[u];
      if (v.kind == CfgVertex::Kind::BranchMerge && !v.preds.empty()) {
        cost.control_snapshot_facts += live_out[v.preds[0]].FactCount();
        for (size_t i = 1; i < v.preds.size(); ++i) {
          cost.control_merge_facts += live_out[v.preds[i]].FactCount();
        }
      }
      LiveStorageState in_u;
      if (v.preds.size() == 1) {
        const size_t p = v.preds[0];
        if (--rem_succs[p] == 0) {
          in_u = std::move(live_out[p]);
        } else {
          in_u = live_out[p];
        }
      } else {
        for (const size_t p : v.preds) {
          in_u.MergeFrom(live_out[p]);
          if (--rem_succs[p] == 0) live_out[p] = LiveStorageState{};
        }
      }
      if (v.kind == CfgVertex::Kind::Child) {
        auto& entry = children[v.index];
        for (const auto& fact : entry.effects) {
          if (tracked_facts.insert(fact).second) ++cost.conflict_summary_facts;
        }
        if (retain_incoming_diagnostics_) {
          entry.incoming = in_u.ToAccessSet();
          cost.incoming_diagnostic_facts += entry.incoming.size();
        }
        std::set<std::pair<PipeType, PipeType>> services;
        for (const auto& effect : entry.effects) {
          for (const auto source : RequiredSources(in_u, effect)) {
            services.emplace(source, std::get<1>(effect));
          }
        }
        const uint64_t rearm_conflicts = CollectRearmServices(entry, reaching_child_dirs[u], services);
        entry.first_visit = (rearm_conflicts == 0);
        entry.services.assign(services.begin(), services.end());
        entry.required_services = entry.services;
        cost.baseline_services += services.size();
        cost.services += services.size();
        if (child_service_matrices_.size() <= v.index) child_service_matrices_.resize(v.index + 1);
        child_service_matrices_[v.index] = ServiceMatrix(entry.services);
      } else if (v.kind == CfgVertex::Kind::Site) {
        auto& site = sites[v.index];
        for (const auto& fact : site.effects) {
          if (tracked_facts.insert(fact).second) ++cost.conflict_summary_facts;
        }
        if (retain_incoming_diagnostics_) {
          site.incoming = in_u.ToAccessSet();
          cost.incoming_diagnostic_facts += site.incoming.size();
        }
        if (enable_refresh_kill_) {
          for (const auto& [space, domain, kill_fiber] : site_refresh_fibers_[v.index]) {
            cost.killed_facts += in_u.CountDomain(space, domain, kill_fiber);
          }
        }
        std::set<PipeType> sources;
        for (const auto& eff : site_effect_fibers_[v.index]) {
          const auto conflicting = RequiredSources(in_u, eff);
          sources.insert(conflicting.begin(), conflicting.end());
        }
        site.required_source_pipes.assign(sources.begin(), sources.end());
        cost.baseline_services += sources.size();
      }
      ++cost.dataflow_visits;
      live_out[u] = TransferLiveStorage(v, std::move(in_u));
      if (u != cfg_exit && rem_succs[u] == 0) live_out[u] = LiveStorageState{};
    }
    ConservativeAccessSet exit_set =
        retain_incoming_diagnostics_ ? live_out[cfg_exit].ToAccessSet() : ConservativeAccessSet{};
    live_out.clear();
    live_out.shrink_to_fit();

    // Pass 2: Fused debt selection and certification on the DAG with immediate
    // predecessor state release.
    std::vector<DebtState> debt_out(n);
    for (size_t u = 0; u < n; ++u) rem_succs[u] = cfg[u].succs.size();
    for (const size_t u : rpo) {
      const auto& v = cfg[u];
      DebtState cur_in;
      if (v.preds.size() == 1) {
        const size_t p = v.preds[0];
        if (--rem_succs[p] == 0) {
          cur_in = std::move(debt_out[p]);
        } else {
          cur_in = debt_out[p];
        }
      } else {
        for (const size_t p : v.preds) {
          cur_in.MergeFrom(debt_out[p]);
          if (--rem_succs[p] == 0) debt_out[p] = DebtState{};
        }
      }
      ++cost.certificate_visits;
      if (v.kind == CfgVertex::Kind::Child) {
        ReduceChildEntry(v.index, cur_in);
        debt_out[u] = TransferDebt(v, std::move(cur_in), /*use_selected=*/true);
      } else if (v.kind == CfgVertex::Kind::Site) {
        auto& site = sites[v.index];
        const auto destination = site.pipe;
        const auto& effs = site_effect_fibers_[v.index];
        site.source_pipes = cur_in.Select(site.required_source_pipes, destination, effs);
        PipeMask sources_mask = 0;
        for (const auto source : site.source_pipes) sources_mask |= PipeToMask(source);
        cur_in.DeliverSources(sources_mask, destination);
        std::vector<PipeType> missing;
        for (const auto req : site.required_source_pipes) {
          if (!cur_in.CoversConflicts(req, destination, effs)) missing.push_back(req);
        }
        if (!missing.empty()) {
          std::set<PipeType> unioned(site.source_pipes.begin(), site.source_pipes.end());
          unioned.insert(missing.begin(), missing.end());
          site.source_pipes.clear();
          PipeMask extra_mask = 0;
          for (const auto req : site.required_source_pipes) {
            if (unioned.count(req)) {
              site.source_pipes.push_back(req);
              extra_mask |= PipeToMask(req);
            }
          }
          cur_in.DeliverSources(extra_mask, destination);
        }
        size_t next = 0;
        for (const auto source : site.required_source_pipes) {
          if (next < site.source_pipes.size() && site.source_pipes[next] == source) ++next;
        }
        INTERNAL_CHECK(next == site.source_pipes.size())
            << "Internal error: conservative service selection added or reordered a service";
        for (const auto source : site.required_source_pipes) {
          INTERNAL_CHECK(cur_in.CoversConflicts(source, destination, effs))
              << "Internal error: conservative service selection omits a payload prerequisite";
        }
        const size_t omitted = site.required_source_pipes.size() - site.source_pipes.size();
        cost.certificate_omissions += omitted;
        cost.suppressed_services += omitted;
        cost.services += site.source_pipes.size();
        if (enable_refresh_kill_) {
          for (const auto& [space, domain, kill_fiber] : site_refresh_fibers_[v.index]) {
            cur_in.KillDomain(space, domain, kill_fiber);
          }
        }
        cur_in.AddEffects(effs, scalar_serial_);
        debt_out[u] = std::move(cur_in);
      } else {
        debt_out[u] = TransferDebt(v, std::move(cur_in), /*use_selected=*/true);
      }
      if (rem_succs[u] == 0) debt_out[u] = DebtState{};
    }
    INTERNAL_CHECK(cost.certificate_omissions == cost.suppressed_services)
        << "Internal error: conservative service certificate omitted a proposed deletion";
    return exit_set;
  }

  void SolveLiveStorage(const std::vector<CfgVertex>& cfg, const std::vector<size_t>& rpo,
                        const std::vector<size_t>& rpo_pos, size_t entry,
                        std::vector<LiveStorageState>& live_in, std::vector<LiveStorageState>& live_out) {
    const size_t n = cfg.size();
    live_in.assign(n, LiveStorageState{});
    live_out.assign(n, LiveStorageState{});
    std::vector<bool> visited(n, false);
    std::priority_queue<std::pair<size_t, size_t>, std::vector<std::pair<size_t, size_t>>,
                        std::greater<std::pair<size_t, size_t>>>
        worklist;
    std::vector<bool> in_queue(n, false);
    auto push_vertex = [&](size_t v) {
      if (!in_queue[v]) {
        worklist.emplace(rpo_pos[v], v);
        in_queue[v] = true;
      }
    };

    auto eval = [&](size_t u) {
      LiveStorageState in_u;
      for (const size_t p : cfg[u].preds) {
        if (visited[p]) in_u.MergeFrom(live_out[p]);
      }
      if (visited[u] && !(in_u != live_in[u])) return;
      live_in[u] = in_u;
      const LiveStorageState out_u = TransferLiveStorage(cfg[u], in_u);
      ++cost.dataflow_visits;
      const bool out_changed = !visited[u] || (out_u != live_out[u]);
      visited[u] = true;
      live_out[u] = out_u;
      if (out_changed) {
        for (const size_t v : cfg[u].succs) push_vertex(v);
      }
    };

    for (const size_t u : rpo) {
      (void)entry;
      eval(u);
    }
    for (const size_t u : rpo) {
      for (const size_t v : cfg[u].succs) {
        if (rpo_pos[v] <= rpo_pos[u]) push_vertex(v);
      }
    }
    while (!worklist.empty()) {
      const size_t u = worklist.top().second;
      worklist.pop();
      in_queue[u] = false;
      eval(u);
    }
  }

  void ExtractSourcePipeServices(const std::vector<CfgVertex>& cfg, const std::vector<size_t>& rpo,
                                 const std::vector<LiveStorageState>& live_in,
                                 const std::vector<LiveStorageState>& live_out) {
    const std::vector<uint64_t> reaching_child_dirs = ComputeReachingChildDirs(cfg);
    ConservativeAccessSet tracked_facts;
    for (const size_t u : rpo) {
      const auto& v = cfg[u];
      if (v.kind == CfgVertex::Kind::BranchMerge && !v.preds.empty()) {
        cost.control_snapshot_facts += live_out[v.preds[0]].FactCount();
        for (size_t i = 1; i < v.preds.size(); ++i) {
          cost.control_merge_facts += live_out[v.preds[i]].FactCount();
        }
        continue;
      }
      if (v.kind == CfgVertex::Kind::Child) {
        auto& entry = children[v.index];
        for (const auto& fact : entry.effects) {
          if (tracked_facts.insert(fact).second) ++cost.conflict_summary_facts;
        }
        if (retain_incoming_diagnostics_) {
          entry.incoming = live_in[u].ToAccessSet();
          cost.incoming_diagnostic_facts += entry.incoming.size();
        }
        std::set<std::pair<PipeType, PipeType>> services;
        for (const auto& effect : entry.effects) {
          for (const auto source : RequiredSources(live_in[u], effect)) {
            services.emplace(source, std::get<1>(effect));
          }
        }
        const uint64_t rearm_conflicts = CollectRearmServices(entry, reaching_child_dirs[u], services);
        entry.first_visit = (rearm_conflicts == 0) && !CfgNodeReachesSelf(cfg, u);
        entry.services.assign(services.begin(), services.end());
        entry.required_services = entry.services;
        cost.baseline_services += services.size();
        cost.services += services.size();
        if (child_service_matrices_.size() <= v.index) child_service_matrices_.resize(v.index + 1);
        child_service_matrices_[v.index] = ServiceMatrix(entry.services);
        continue;
      }
      if (v.kind == CfgVertex::Kind::Site) {
        auto& site = sites[v.index];
        for (const auto& fact : site.effects) {
          if (tracked_facts.insert(fact).second) ++cost.conflict_summary_facts;
        }
        if (retain_incoming_diagnostics_) {
          site.incoming = live_in[u].ToAccessSet();
          cost.incoming_diagnostic_facts += site.incoming.size();
        }
        if (enable_refresh_kill_) {
          for (const auto& [space, domain, kill_fiber] : site_refresh_fibers_[v.index]) {
            cost.killed_facts += live_in[u].CountDomain(space, domain, kill_fiber);
          }
        }
        std::set<PipeType> sources;
        for (const auto& eff : site_effect_fibers_[v.index]) {
          const auto conflicting = RequiredSources(live_in[u], eff);
          sources.insert(conflicting.begin(), conflicting.end());
        }
        site.required_source_pipes.assign(sources.begin(), sources.end());
        cost.baseline_services += sources.size();
      }
    }
  }

  using ServiceList = std::vector<std::pair<PipeType, PipeType>>;

  static std::array<PipeMask, kPhysicalPipeCount> ServiceMatrix(
      const ServiceList& services, std::optional<std::pair<PipeType, PipeType>> withheld = std::nullopt) {
    std::array<PipeMask, kPhysicalPipeCount> matrix{};
    for (const auto& [source, destination] : services) {
      if (withheld == std::make_pair(source, destination)) {
        continue;
      }
      const auto from = PipeToMask(source);
      const auto to = PipeToMask(destination);
      for (size_t p = 0; p < matrix.size(); ++p) {
        const auto origin = PipeMask{1} << p;
        if ((origin | matrix[p]) & from) matrix[p] |= to;
      }
    }
    return matrix;
  }

  struct IncomingPrefixes {
    std::array<PipeMask, kPhysicalPipeCount> acquired{};
    std::unordered_map<const Var*, PipeMask> tokens;
    LiveStorageState live;

    void Intersect(const IncomingPrefixes& other) {
      live.MergeFrom(other.live);
      for (size_t i = 0; i < acquired.size(); ++i) {
        acquired[i] &= other.acquired[i];
      }
      for (auto it = tokens.begin(); it != tokens.end();) {
        const auto partner = other.tokens.find(it->first);
        if (partner == other.tokens.end()) {
          it = tokens.erase(it);
        } else {
          it->second &= partner->second;
          ++it;
        }
      }
    }

    PipeMask Token(const ExprPtr& expr) const {
      const auto var = AsVarLike(expr);
      const auto found = var ? tokens.find(var.get()) : tokens.end();
      return found == tokens.end() ? 0 : found->second;
    }
  };

  // Only work already issued before entry is tracked here. A payload in the
  // child cannot revoke such completion. Therefore the first visit gives a
  // lower bound on all visits, and zero-trip exits intersect with entry.
  // A record snapshots the prefix at its own cut, before any later relays.
  void IndexChildBoundary(ConservativeSyncChildEntry& child, const std::vector<OriginalChildSite>& original_sites,
                          std::vector<SiteEffectFiber>& exit_fibers) const {
    const auto recipe = child.inline_subblock ? child.inline_subblock->spliced_seq
                                             : child.eventful ? child.eventful->LogicalRecipe() : nullptr;
    if (!recipe) {
      return;
    }
    std::unordered_map<const Call*, const OriginalChildSite*> payloads;
    for (const auto& site : original_sites) {
      if (!payloads.emplace(sites[site.index].operation.get(), &site).second) {
        return;
      }
    }
    ConservativeChildBoundary result;
    result.may_skip = !child.inline_subblock &&
                      (!child.scope || !trip_prover_.IsPositiveTrip(child.scope.get()));
    std::unordered_set<const Var*> internal_coordinates;
    size_t remaining = 4096;
    const auto scan = [&](const auto& visit, const StmtPtr& stmt, IncomingPrefixes& state) -> bool {
      if (remaining == 0) {
        return false;
      }
      --remaining;
      if (const auto seq = As<SeqStmts>(stmt)) {
        for (const auto& item : seq->stmts_) {
          if (!visit(visit, item, state)) {
            return false;
          }
        }
        return true;
      }
      if (const auto branch = As<IfStmt>(stmt)) {
        auto alternative = state;
        if (!visit(visit, branch->then_body_->stmts_, state)) return false;
        if (branch->HasElse() && !visit(visit, branch->else_body_->stmts_, alternative)) return false;
        state.Intersect(alternative);
        return true;
      }
      if (const auto loop = As<ForStmt>(stmt)) {
        if (loop->kind_ != ForKind::Sequential) {
          return false;
        }
        internal_coordinates.insert(loop->loop_var_.get());
        auto body = state;
        if (!visit(visit, loop->body_->stmts_, body)) {
          return false;
        }
        const auto literal = LiteralIndexLoop::From(loop.get(), std::numeric_limits<int64_t>::max());
        const bool executes = literal || trip_prover_.IsPositiveTripCompatible(loop.get()) ||
                              (loop->HasAttr(kClosedSyncChildAttr) && !result.may_skip);
        if (executes) {
          state.acquired = body.acquired;
          state.live = std::move(body.live);
        } else {
          state.live.MergeFrom(body.live);
        }
        // The invariant storage transfer is a GEN/KILL composition. Keeping
        // the may paths once covers subsequent visits. Moving writes do not
        // kill storage here and their loop-relative identities widen at exit.
        // Token loop arguments/results stay unknown. Definitions inside
        // the loop cannot become visible in the enclosing lexical frame.
        return true;
      }
      const auto call = transform_utils::GetCallFromStmt(stmt);
      if (const auto found = call ? payloads.find(call.get()) : payloads.end(); found != payloads.end()) {
        const auto& original = *found->second;
        const auto& site = sites[original.index];
        const auto destination = static_cast<size_t>(site.pipe);
        if (destination >= kPhysicalPipeCount) {
          return false;
        }
        // A compact recipe can fold original predicates. Keep the lexical
        // proof context of the payload itself even when its recipe omits it.
        result.uses.push_back({original.index, site.cut, site.pipe, site.effects, state.acquired[destination],
                               0, original.guard, original.frame});
        for (const auto& [space, domain, fiber] : site_refresh_fibers_[original.index]) {
          if (!fiber.frame) {
            state.live.KillDomain(space, domain, fiber);
          }
        }
        state.live.AddEffects(site_effect_fibers_[original.index]);
        payloads.erase(found);
        return true;
      }
      return ApplyChildPrefixCommand(stmt, call, state);
    };
    IncomingPrefixes state;
    if (!scan(scan, recipe, state) || !payloads.empty() || result.uses.empty()) {
      return;
    }
    for (size_t dest = 0; dest < kPhysicalPipeCount; ++dest) {
      for (size_t source = 0; source < kPhysicalPipeCount; ++source) {
        if (state.acquired[dest] & (PipeMask{1} << source)) {
          result.entry_delivered[source] |= PipeMask{1} << dest;
        }
      }
    }
    exit_fibers = state.live.Fibers();
    for (auto& effect : exit_fibers) {
      const auto frame = effect.fiber.frame;
      if (frame && internal_coordinates.count(frame->loop_var_.get())) {
        effect.fiber = FiberKey::Wildcard();
      }
    }
    result.exit_effects = state.live.ToAccessSet();
    result.qualified = true;
    child.boundary = std::move(result);
  }

  bool ApplyChildPrefixCommand(const StmtPtr& stmt, const CallPtr& call, IncomingPrefixes& state) const {
    if (const auto assign = As<AssignStmt>(stmt); assign && As<SyncTokenType>(assign->var_->GetType())) {
      PipeMask captured = state.Token(assign->value_);
      if (IsOp(call, "sync.record")) {
        const auto pipe = RequireSyncPipeKwarg(call, "pipe");
        const auto index = static_cast<size_t>(pipe);
        if (index >= kPhysicalPipeCount) {
          return false;
        }
        captured = PipeToMask(pipe) | state.acquired[index];
      }
      state.tokens.emplace(assign->var_.get(), captured);
      return true;
    }
    if (IsOp(call, "sync.wait")) {
      const auto index = static_cast<size_t>(RequireSyncPipeKwarg(call, "dst_pipe"));
      if (index >= kPhysicalPipeCount || call->args_.size() != 1) {
        return false;
      }
      state.acquired[index] |= state.Token(call->args_.front());
      return true;
    }
    if (call) {
      return import_.IsNonPayload(call);
    }
    return As<AssignStmt>(stmt) || As<EvalStmt>(stmt);
  }

  bool CoversChildEntry(size_t index, const DebtState& after) const {
    const auto& child = children[index];
    if (child.boundary.qualified) {
      for (const auto& use : child.boundary.uses) {
        if (!after.CoversInlineUse(use, site_effect_fibers_[use.site])) {
          return false;
        }
      }
      return true;
    }
    // An unknown child remains a consumer of its full conservative effects.
    for (const auto& [space, destination, write, domain] : child.effects) {
      const std::vector<SiteEffectFiber> effects{{space, destination, write, domain, FiberKey::Wildcard()}};
      if (!after.CoversInlineUse({0, nullptr, destination, {}, 0, 0, nullptr, nullptr}, effects)) {
        return false;
      }
    }
    return true;
  }

  void ReduceChildEntry(size_t index, const DebtState& incoming) {
    auto& child = children[index];
    if (retain_incoming_diagnostics_) {
      for (auto& use : child.boundary.uses) {
        use.incoming_pending = 0;
        for (size_t source = 0; source < kPhysicalPipeCount; ++source) {
          if (!incoming.CoversConflicts(static_cast<PipeType>(source), use.destination,
                                        site_effect_fibers_[use.site])) {
            use.incoming_pending |= PipeMask{1} << source;
          }
        }
      }
    }
    if (!child.boundary.qualified || child.services.empty()) {
      return;
    }
    auto delivered = incoming;
    delivered.ApplyServiceMatrix(child_service_matrices_[index]);

    // First remove services whose deletion preserves the complete entry
    // state. This certificate also preserves the parent fixed point.
    auto reduce = [&](ServiceList services, const auto& covered) {
      for (size_t i = services.size(); i-- > 0;) {
        if (std::binary_search(child.rearm_services.begin(), child.rearm_services.end(), services[i])) {
          continue;
        }
        auto candidate = services;
        candidate.erase(candidate.begin() + i);
        auto after = incoming;
        after.ApplyServiceMatrix(ServiceMatrix(candidate));
        if (covered(after)) {
          services = std::move(candidate);
        }
      }
      return services;
    };
    child.services = reduce(child.services, [&](const DebtState& after) { return after == delivered; });
    child_service_matrices_[index] = ServiceMatrix(child.services);
    const auto omitted = child.required_services.size() - child.services.size();
    cost.services -= omitted;
    cost.certificate_omissions += omitted;
    cost.suppressed_services += omitted;

    // Internal waits may also cover incoming conflicts at their first use.
    // Removing these services can change the exit state. Keep the proposal
    // out of the baseline until all subsequent consumers have been selected.
    auto candidate =
        reduce(child.services, [&](const DebtState& after) { return CoversChildEntry(index, after); });
    if (candidate.size() != child.services.size()) {
      child_entry_candidates_.emplace(index, std::move(candidate));
    }
  }

  void CertifyChildEntryOmissions(const std::vector<CfgVertex>& cfg, const std::vector<size_t>& rpo,
                                  const std::vector<size_t>& rpo_pos) {
    if (child_entry_candidates_.empty()) {
      return;
    }
    const auto swap_schedule = [&](size_t index, ServiceList& proposal) {
      auto& child = children[index];
      child.services.swap(proposal);
      child_service_matrices_[index] = ServiceMatrix(child.services);
    };
    const auto record = [&](size_t omitted) {
      cost.services -= omitted;
      cost.certificate_omissions += omitted;
      cost.suppressed_services += omitted;
    };
    size_t total = 0;
    for (auto& [index, proposal] : child_entry_candidates_) {
      total += children[index].services.size() - proposal.size();
      swap_schedule(index, proposal);
    }
    DebtReplayBudget budget;
    if (CoversFixedDebts(cfg, rpo, rpo_pos, &budget)) {
      record(total);
    } else {
      for (auto& [index, original] : child_entry_candidates_) {
        swap_schedule(index, original);
      }
      // A refused boundary or a joint removal must not discard an
      // independently certifiable sibling. All retries share one work cap.
      for (auto& [index, proposal] : child_entry_candidates_) {
        if (!budget.remaining) {
          break;
        }
        const auto omitted = children[index].services.size() - proposal.size();
        swap_schedule(index, proposal);
        if (CoversFixedDebts(cfg, rpo, rpo_pos, &budget)) {
          record(omitted);
        } else {
          swap_schedule(index, proposal);
        }
      }
    }
    cost.certificate_visits += budget.visits;
  }

  DebtState TransferDebt(const CfgVertex& vertex, DebtState state, bool use_selected,
                         const std::vector<DebtState>* debt_out = nullptr) const {
    if (vertex.native_completion) {
      const auto& local = *vertex.native_completion;
      if (local.local_completion == ImportedLocalCut::LocalCompletion::Drain) return {};
      if (const auto& delivery = local.authored_prefix_delivery) {
        state.DeliverSources(PipeToMask(delivery->first), delivery->second, nullptr, nullptr,
                             /*own_effects_only=*/true);
      }
    } else if (vertex.kind == CfgVertex::Kind::Child) {
      const auto& entry = children[vertex.index];
      ApplyChildEntry(state, vertex);
      if (entry.boundary.qualified) {
        state.ApplyServiceMatrix(entry.boundary.entry_delivered);
      } else {
        state.ApplySummary(entry.completion);
      }
      if (entry.boundary.qualified) {
        OutstandingAtRegionExit(ConservativeEffectBoundary(child_exit_fibers_[vertex.index]), AllRegionStorage{},
                                [&](const auto& effect, RegionOverlap) {
                                  state.AddEffect(effect, scalar_serial_, &entry.completion);
                                  return true;
                                });
      } else {
        state.AddEffects(entry.effects, scalar_serial_, &entry.completion);
      }
    } else if (vertex.kind == CfgVertex::Kind::Site) {
      const auto& site = sites[vertex.index];
      const auto destination = site.pipe;
      ApplySelectedDeliveries(state, vertex.index,
                              use_selected ? site.source_pipes : site.required_source_pipes, debt_out,
                              vertex.withheld_services);
      if (imported_ && site.precise_capture) {
        state.DeliverSources(PipeToMask(destination), site.precise_capture->destination);
      }
      if (enable_refresh_kill_) {
        for (const auto& [space, domain, kill_fiber] : site_refresh_fibers_[vertex.index]) {
          state.KillDomain(space, domain, kill_fiber);
        }
      }
      state.AddEffects(site_effect_fibers_[vertex.index], scalar_serial_);
      if (site.post_destination) {
        state.DeliverSources(PipeToMask(destination), *site.post_destination);
      }
    } else if (vertex.kind == CfgVertex::Kind::LoopBackedge && vertex.loop) {
      state.ApplyLoopBackedge(vertex.loop, affine_domain_bounds_);
    } else if (vertex.kind == CfgVertex::Kind::LoopExit && vertex.loop) {
      state.ApplyLoopExit(vertex.loop);
    }
    return state;
  }

  bool MergeDebtPredecessors(const CfgVertex& vertex, const std::vector<DebtState>& outgoing,
                             const std::vector<bool>& visited, DebtState& incoming,
                             DebtReplayBudget* budget) const {
    for (const size_t pred : vertex.preds) {
      if (!visited[pred]) {
        continue;
      }
      if (budget && !budget->Charge(outgoing[pred].FactCount())) {
        return false;
      }
      incoming.MergeFrom(outgoing[pred]);
    }
    if (budget) {
      ++budget->visits;
      return budget->Charge(incoming.FactCount());
    }
    return true;
  }

  bool RunDebtWorklist(bool use_selected, const std::vector<CfgVertex>& cfg,
                       const std::vector<size_t>& rpo_pos, std::vector<size_t> initial_dirty,
                       std::vector<DebtState>& debt_in, std::vector<DebtState>& debt_out,
                       std::vector<bool>& visited, DebtReplayBudget* budget = nullptr) const {
    const size_t n = cfg.size();
    std::priority_queue<std::pair<size_t, size_t>, std::vector<std::pair<size_t, size_t>>,
                        std::greater<std::pair<size_t, size_t>>>
        worklist;
    std::vector<bool> in_queue(n, false);
    const auto enqueue = [&](size_t u) {
      if (!in_queue[u]) {
        worklist.emplace(rpo_pos[u], u);
        in_queue[u] = true;
      }
    };
    for (const size_t u : initial_dirty) {
      enqueue(u);
    }
    while (!worklist.empty()) {
      const size_t u = worklist.top().second;
      worklist.pop();
      in_queue[u] = false;
      DebtState in_u;
      if (!MergeDebtPredecessors(cfg[u], debt_out, visited, in_u, budget)) {
        return false;
      }
      const DebtState out_u = TransferDebt(cfg[u], in_u, use_selected, &debt_out);
      const bool in_changed = !visited[u] || (in_u != debt_in[u]);
      const bool out_changed = !visited[u] || (out_u != debt_out[u]);
      if (!in_changed && !out_changed) continue;
      visited[u] = true;
      debt_in[u] = std::move(in_u);
      debt_out[u] = std::move(out_u);
      if (out_changed) {
        for (const size_t v : cfg[u].succs) {
          enqueue(v);
        }
        // Intervening transfers can absorb a change at the record without
        // changing the consumer's ordinary predecessor. Refresh its separate
        // snapshot dependency as well.
        if (const auto captures = reader_record_dependents_.find(u);
            captures != reader_record_dependents_.end()) {
          for (const auto v : captures->second) {
            enqueue(v);
          }
        }
      }
    }
    return true;
  }

  bool SolveDebtFixedPoint(bool use_selected, const std::vector<CfgVertex>& cfg,
                           const std::vector<size_t>& rpo, const std::vector<size_t>& rpo_pos,
                           std::vector<DebtState>& debt_in, std::vector<DebtState>& debt_out,
                           std::vector<bool>& visited, DebtReplayBudget* budget = nullptr) const {
    const size_t n = cfg.size();
    debt_in.assign(n, DebtState{});
    debt_out.assign(n, DebtState{});
    visited.assign(n, false);

    std::vector<size_t> back_targets;
    for (const size_t u : rpo) {
      DebtState in_u;
      if (!MergeDebtPredecessors(cfg[u], debt_out, visited, in_u, budget)) {
        return false;
      }
      debt_in[u] = in_u;
      const DebtState out_u = TransferDebt(cfg[u], std::move(in_u), use_selected, &debt_out);
      visited[u] = true;
      debt_out[u] = out_u;
      for (const size_t v : cfg[u].succs) {
        if (rpo_pos[v] <= rpo_pos[u]) back_targets.push_back(v);
      }
    }
    return RunDebtWorklist(use_selected, cfg, rpo_pos, std::move(back_targets), debt_in, debt_out, visited,
                           budget);
  }

  void SelectAndCertifyDebts(const std::vector<CfgVertex>& cfg, const std::vector<size_t>& rpo,
                             const std::vector<size_t>& rpo_pos, size_t entry) {
    (void)entry;
    std::vector<DebtState> base_in, base_out;
    std::vector<bool> base_visited;
    SolveDebtFixedPoint(/*use_selected=*/false, cfg, rpo, rpo_pos, base_in, base_out, base_visited);

    // Greedy forward RPO selection, pulling back-edge baselines so loop-carried
    // demands are visible at loop headers prior to certification.
    std::vector<DebtState> rpo_out(cfg.size());
    std::vector<bool> rpo_done(cfg.size(), false);
    for (const size_t u : rpo) {
      DebtState cur_in;
      for (const size_t p : cfg[u].preds) {
        cur_in.MergeFrom(rpo_done[p] ? rpo_out[p] : base_out[p]);
      }
      if (cfg[u].kind == CfgVertex::Kind::Site) {
        auto& site = sites[cfg[u].index];
        const auto destination = site.pipe;
        ApplyFirstPrefixCapture(cur_in, cfg[u].index);
        site.source_pipes =
            cur_in.Select(site.required_source_pipes, destination, site_effect_fibers_[cfg[u].index]);
      }
      rpo_out[u] = TransferDebt(cfg[u], std::move(cur_in), /*use_selected=*/true);
      rpo_done[u] = true;
    }

    // Closed-loop certification + incremental monotone restoration until full CFG fixed point holds.
    std::vector<DebtState> sel_in, sel_out;
    std::vector<bool> sel_visited;
    SolveDebtFixedPoint(/*use_selected=*/true, cfg, rpo, rpo_pos, sel_in, sel_out, sel_visited);
    std::vector<size_t> dirty = rpo;
    for (;;) {
      std::vector<size_t> changed_vertices;
      for (const size_t u : dirty) {
        if (cfg[u].kind != CfgVertex::Kind::Site) continue;
        auto& site = sites[cfg[u].index];
        const auto destination = site.pipe;
        DebtState after_services = sel_in[u];
        ApplyFirstPrefixCapture(after_services, cfg[u].index);
        PipeMask sources_mask = 0;
        for (const auto source : site.source_pipes) sources_mask |= PipeToMask(source);
        after_services.DeliverSources(sources_mask, destination);
        std::vector<PipeType> missing;
        for (const auto req : site.required_source_pipes) {
          if (!after_services.CoversConflicts(req, destination, site_effect_fibers_[cfg[u].index]))
            missing.push_back(req);
        }
        if (!missing.empty()) {
          std::set<PipeType> unioned(site.source_pipes.begin(), site.source_pipes.end());
          unioned.insert(missing.begin(), missing.end());
          site.source_pipes.clear();
          for (const auto req : site.required_source_pipes) {
            if (unioned.count(req)) site.source_pipes.push_back(req);
          }
          changed_vertices.push_back(u);
        }
      }
      if (!changed_vertices.empty()) {
        RunDebtWorklist(/*use_selected=*/true, cfg, rpo_pos, changed_vertices, sel_in, sel_out, sel_visited);
        dirty = rpo;
        continue;
      }
      for (const size_t u : rpo) {
        ++cost.certificate_visits;
        if (cfg[u].kind == CfgVertex::Kind::Child) {
          ReduceChildEntry(cfg[u].index, sel_in[u]);
        } else if (cfg[u].kind == CfgVertex::Kind::Site) {
          const auto& selected = sites[cfg[u].index];
          size_t next = 0;
          const auto destination = selected.pipe;
          DebtState known = sel_in[u];
          ApplyFirstPrefixCapture(known, cfg[u].index);
          PipeMask sources_mask = 0;
          for (const auto source : selected.required_source_pipes) {
            if (next < selected.source_pipes.size() && selected.source_pipes[next] == source) {
              sources_mask |= PipeToMask(source);
              ++next;
            }
          }
          known.DeliverSources(sources_mask, destination);
          INTERNAL_CHECK(next == selected.source_pipes.size())
              << "Internal error: conservative service selection added or reordered a service";
          for (const auto source : selected.required_source_pipes) {
            INTERNAL_CHECK(known.CoversConflicts(source, destination, site_effect_fibers_[cfg[u].index]))
                << "Internal error: conservative service selection omits a payload prerequisite";
          }
          const size_t omitted = selected.required_source_pipes.size() - selected.source_pipes.size();
          cost.certificate_omissions += omitted;
          cost.suppressed_services += omitted;
          cost.services += selected.source_pipes.size();
        }
      }
      INTERNAL_CHECK(cost.certificate_omissions == cost.suppressed_services)
          << "Internal error: conservative service certificate omitted a proposed deletion";
      break;
    }
  }

  struct ProducerPrefix {
    size_t producer, consumer;
    std::vector<bool> can_relay_destination;
  };

  void ApplyFirstPrefixCapture(DebtState& incoming, size_t site) const {
    const auto found = first_prefix_deliveries_.find(site);
    if (found == first_prefix_deliveries_.end()) return;
    const auto& capture = found->second;
    incoming.DeliverSources(PipeToMask(sites[capture.record_site].pipe), sites[site].pipe,
                            &capture.displaced_effects);
  }

  void ApplySelectedDeliveries(DebtState& state, size_t index, const std::vector<PipeType>& pipes,
                               const std::vector<DebtState>* debt_out = nullptr,
                               PipeMask withheld_services = 0, bool checking_site = false) const {
    ApplyFirstPrefixCapture(state, index);
    const auto destination = sites[index].pipe;
    if (const auto delivery = consumer_prefix_deliveries_.find(index);
        delivery != consumer_prefix_deliveries_.end()) {
      const auto& prefix = delivery->second;
      state.DeliverSources(prefix.sources, destination, &prefix.excluded, nullptr,
                           prefix.inside_inline_child);
    }
    PipeMask mask = 0;
    for (const auto source : pipes) {
      mask |= PipeToMask(source);
    }
    mask &= ~withheld_services;
    if (const auto move = earlier_deliveries_.find(index); move != earlier_deliveries_.end()) {
      const auto early = PipeToMask(move->second.source);
      const auto record = reader_record_vertices_.find(index);
      const DebtState* snapshot = nullptr;
      if (record != reader_record_vertices_.end()) {
        INTERNAL_CHECK(debt_out && record->second < debt_out->size())
            << "Internal error: reader release has no record debt";
        snapshot = &(*debt_out)[record->second];
      }
      state.DeliverSources(mask & early, destination, &move->second.excluded, snapshot);
      mask &= ~early;
    }
    if (const auto& exit = sites[index].retained_reader_exit; replay_retained_reader_exits_ && exit) {
      state.DeliverRetainedReader(*exit, destination, site_effect_fibers_[index]);
      mask &= ~PipeToMask(exit->source);
    }
    if (replay_reader_boundary_ == index) {
      // A placed phase can select only part of a conservative domain. It
      // proves this overwrite, but cannot grant that delivery to later
      // consumers that may also touch the uncaptured bytes of the domain.
      if (!reader_boundary.phase || checking_site) {
        state.DeliverBoundaryReader(reader_boundary);
      }
      mask &= ~PipeToMask(reader_boundary.source);
    }
    state.DeliverSources(mask, destination);
  }

  // This bounded suffix scan only considers payloads in the same lexical
  // sequence. The record is after any prerequisite of its first displaced
  // payload. No subsequent acquire on the source may change what it relays.
  static constexpr size_t kMaxDisplacedPayloads = 32;

  size_t FindConsumerPrefix(const std::vector<size_t>& sources, size_t consumer, size_t delivered) {
    LiveStorageState accesses;
    accesses.AddEffects(site_effect_fibers_[consumer]);
    size_t rank = sources.size();
    while (rank > delivered && sources.size() - rank < kMaxDisplacedPayloads) {
      const auto producer = sources[rank - 1];
      const auto& effects = site_effect_fibers_[producer];
      if (std::any_of(effects.begin(), effects.end(), [&](const SiteEffectFiber& effect) {
            return !accesses.QueryConflicts(effect, cost).empty();
          })) {
        break;
      }
      --rank;
      const auto source = sites[producer].pipe;
      const auto& incoming = sites[producer].source_pipes;
      if (consumer_prefix_deliveries_.count(producer) ||
          std::any_of(incoming.begin(), incoming.end(), [source](PipeType pipe) { return pipe != source; })) {
        break;
      }
    }
    return rank;
  }

  PipeMask InlinePrefixSources(const InlineExactSubBlock& child, const ConservativeSyncSite& record) const {
    const auto recipe = As<SeqStmts>(child.spliced_seq);
    INTERNAL_CHECK(recipe) << "Internal error: inline child requires a straight-line producer recipe";
    const auto cut = std::find(recipe->stmts_.begin(), recipe->stmts_.end(), record.cut);
    INTERNAL_CHECK(cut != recipe->stmts_.end()) << "Internal error: missing inline producer cut";
    const auto prefix =
        std::make_shared<SeqStmts>(std::vector<StmtPtr>(recipe->stmts_.begin(), cut), recipe->span_);
    const auto summary =
        ComputeRecipeCompletionSummary(prefix, function_->func_type_, target_, 0, nullptr, nullptr);
    PipeMask origins = PipeToMask(record.pipe);
    for (size_t lane = 0; lane < kPhysicalPipeCount; ++lane) {
      const auto origin = static_cast<PipeType>(lane);
      const auto bit = PipeToMask(origin);
      // A trailing run on the source pipe contains every payload after the
      // cut. A complete other pipe in the prefix therefore covers every
      // payload of that origin in this child, as well as earlier work.
      if ((summary.active & bit) && summary.IsPostWriteSafe(origin, record.pipe)) {
        origins |= bit;
      }
    }
    return origins;
  }

  void SelectConsumerPrefixes(const std::vector<size_t>& sources, const std::vector<size_t>& consumers,
                              const InlineExactSubBlock* inline_child = nullptr) {
    if (sources.empty() || consumers.empty() ||
        sites[sources.front()].pipe == sites[consumers.front()].pipe) {
      return;
    }
    const auto source = sites[sources.front()].pipe;
    size_t delivered = 0;
    bool split = false;
    for (const auto consumer : consumers) {
      auto& site = sites[consumer];
      auto& pipes = site.source_pipes;
      const auto selected = std::lower_bound(pipes.begin(), pipes.end(), source);
      const bool has_selected = selected != pipes.end() && *selected == source;
      if (!has_selected && (!split || !std::binary_search(site.required_source_pipes.begin(),
                                                          site.required_source_pipes.end(), source))) {
        continue;
      }
      // The initial explicit demand may need a nonempty older prefix even
      // when this run is independent. Later payloads share the delivery
      // already received on their queue whenever its rank suffices.
      const auto rank = FindConsumerPrefix(sources, consumer, delivered);
      // After the first cut, the scan can move later only for a local
      // source-payload conflict. It has already cleared the suffix length
      // and source-acquire checks. Other destination services cannot relay
      // that displaced payload: their pipes have no intervening issue or
      // acquire in these adjacent runs.
      if (split && rank == delivered) {
        if (has_selected) {
          pipes.erase(selected);
        }
        continue;
      }
      if (rank == sources.size()) {
        if (!has_selected) {
          pipes.insert(selected, source);
        }
        return;
      }
      DebtState excluded;
      for (size_t index = rank; index < sources.size(); ++index) {
        excluded.AddEffects(site_effect_fibers_[sources[index]], scalar_serial_);
      }
      auto& record = sites[sources[rank]];
      // Earlier consumers in this destination run may issue after the
      // record. Its own pipe still needs independent self-completion.
      const auto offered = inline_child ? InlinePrefixSources(*inline_child, record) & ~PipeToMask(site.pipe)
                                        : PipeToMask(source);
      record.precise_capture = ConservativePrefixCapture{site.cut, site.pipe, inline_child != nullptr};
      consumer_prefix_deliveries_.emplace(
          consumer, ConsumerPrefixDelivery{offered, std::move(excluded), inline_child != nullptr});
      if (has_selected) {
        pipes.erase(selected);
      }
      delivered = rank;
      split = true;
    }
  }

  bool CanCaptureAcross(size_t index) const {
    const auto& site = sites[index];
    return site.buffer_operation && site.pipe != PipeType::S && !site.post_destination &&
           site.buffer_operation->Implementation().Claims().empty();
  }

  void NominateConsumerPrefixes(const StmtPtr& statement) {
    if (const auto seq = As<SeqStmts>(statement)) {
      std::vector<size_t> sources, consumers;
      const auto finish = [&]() { SelectConsumerPrefixes(sources, consumers); };
      for (const auto& child : seq->stmts_) {
        const auto found = site_index_.find(child.get());
        if (found != site_index_.end()) {
          const auto current = found->second;
          const auto& site = sites[current];
          if (!inside_child_[current] && CanCaptureAcross(current)) {
            if (!consumers.empty() && sites[consumers.back()].pipe != site.pipe) {
              finish();
              sources.clear();
              sources.swap(consumers);
            }
            consumers.push_back(current);
            continue;
          }
        } else if (PrefixMetadata(child)) {
          continue;
        }
        finish();
        sources.clear();
        consumers.clear();
        NominateConsumerPrefixes(child);
      }
      finish();
    } else if (const auto branch = As<IfStmt>(statement)) {
      NominateConsumerPrefixes(branch->then_body_->stmts_);
      if (branch->HasElse()) {
        NominateConsumerPrefixes(branch->else_body_->stmts_);
      }
    } else if (const auto loop = As<ForStmt>(statement)) {
      NominateConsumerPrefixes(loop->body_->stmts_);
    } else if (const auto loop = As<WhileStmt>(statement)) {
      NominateConsumerPrefixes(loop->body_->stmts_);
    }
  }

  // Reuse the retained child's original internal recipe. The exported
  // completion is at an original straight-line payload cut, and the parent
  // selects a wait only in its following run outside the child.
  void NominateInlineConsumerPrefixes(const ConservativeSyncChildEntry& child) {
    if (!child.inline_subblock || !child.boundary.qualified || child.boundary.may_skip) {
      return;
    }
    const auto& block = *child.inline_subblock;
    const auto& statements = block.window_seq->stmts_;
    std::vector<size_t> sources, consumers;
    for (size_t cut = block.window_end; cut > block.window_begin && sources.size() < kMaxDisplacedPayloads;
         --cut) {
      const auto& statement = statements[cut - 1];
      const auto found = site_index_.find(statement.get());
      if (found == site_index_.end() && PrefixMetadata(statement)) {
        continue;
      }
      if (found == site_index_.end() || !CanCaptureAcross(found->second) ||
          (!sources.empty() && sites[found->second].pipe != sites[sources.back()].pipe)) {
        break;
      }
      sources.push_back(found->second);
    }
    if (sources.empty()) {
      return;
    }
    std::reverse(sources.begin(), sources.end());
    for (size_t cut = block.window_end; cut < statements.size(); ++cut) {
      const auto& statement = statements[cut];
      const auto found = site_index_.find(statement.get());
      if (found == site_index_.end() && PrefixMetadata(statement)) {
        continue;
      }
      if (found == site_index_.end() || inside_child_[found->second] || !CanCaptureAcross(found->second) ||
          (!consumers.empty() && sites[found->second].pipe != sites[consumers.back()].pipe)) {
        break;
      }
      consumers.push_back(found->second);
    }
    SelectConsumerPrefixes(sources, consumers, &block);
  }

  // A transparent child's first acquire can use a record in the parent.
  // Displace one adjacent producer at a time. It may issue after the record,
  // so none of its effects can contribute to the child's incoming completion.
  bool TryChildEntryCaptures(const std::vector<CfgVertex>& cfg, const std::vector<size_t>& rpo,
                             const std::vector<size_t>& positions, DebtReplayBudget& budget) {
    bool changed = false;
    for (size_t i = 0; i < children.size() && budget.remaining; ++i) {
      const auto& child = children[i];
      if (!child.inline_subblock || !child.boundary.qualified || child.services.size() != 1 ||
          !child.rearm_services.empty())
        continue;
      const auto [source, destination] = child.services.front();
      if (source == destination) continue;
      const auto& stmts = child.window_seq->stmts_;
      auto pos = child.window_begin;
      while (pos && PrefixMetadata(stmts[pos - 1])) --pos;
      if (!pos) continue;
      const auto prev = site_index_.find(stmts[pos - 1].get());
      if (prev == site_index_.end() || inside_child_[prev->second] || !CanCaptureAcross(prev->second))
        continue;
      auto& producer = sites[prev->second];
      if (producer.pipe != source || producer.precise_capture ||
          !producer.buffer_operation->Implementation().ImplicitEffects().empty())
        continue;
      auto& excluded = displaced_child_inputs_[i];
      excluded.AddEffects(site_effect_fibers_[prev->second], scalar_serial_);
      if (CoversFixedDebts(cfg, rpo, positions, &budget)) {
        producer.precise_capture = ConservativePrefixCapture{stmts[child.window_begin], destination, false};
        changed = true;
      } else {
        displaced_child_inputs_.erase(i);
      }
    }
    return changed;
  }

  void ApplyChildEntry(DebtState& state, const CfgVertex& vertex) const {
    const auto index = vertex.index;
    if (vertex.withheld_child_service) {
      state.ApplyServiceMatrix(ServiceMatrix(children[index].services, vertex.withheld_child_service));
    } else if (const auto early = displaced_child_inputs_.find(index); early != displaced_child_inputs_.end()) {
      const auto [source, destination] = children[index].services.front();
      state.DeliverSources(PipeToMask(source), destination, &early->second);
    } else {
      state.ApplyServiceMatrix(child_service_matrices_[index]);
    }
  }

  bool HasBranchHandoff(const std::vector<CfgVertex>& cfg, size_t vertex, size_t entry,
                        const std::pair<PipeType, PipeType>& service) const {
    // Limit the nomination walk to the selected arm of the adjacent branch
    // run. Coverage itself uses all CFG edges and checks the entire function.
    for (size_t cuts = 0; vertex != entry && cuts < kMaxDisplacedPayloads; ++cuts) {
      const auto& node = cfg[vertex];
      if (node.kind == CfgVertex::Kind::Site) {
        const auto& site = sites[node.index];
        if ((site.pipe == service.second &&
             std::binary_search(site.source_pipes.begin(), site.source_pipes.end(), service.first)) ||
            (site.pipe == service.first && site.post_destination == service.second)) {
          return true;
        }
      }
      if (node.preds.size() != 1) {
        break;
      }
      vertex = node.preds.front();
    }
    return false;
  }

  static void SplitGuardedChild(std::vector<CfgVertex>& cfg, size_t child, size_t merge, size_t arm,
                                const std::pair<PipeType, PipeType>& service) {
    const auto replace_edge = [](std::vector<size_t>& edges, size_t old_end, size_t new_end) {
      const auto edge = std::find(edges.begin(), edges.end(), old_end);
      INTERNAL_CHECK(edge != edges.end()) << "Internal error: missing guarded child CFG edge";
      *edge = new_end;
    };
    const auto arm_exits = cfg[merge].preds;
    const size_t alternate = cfg.size();
    cfg.push_back({CfgVertex::Kind::Child, cfg[child].index, {}, {}});
    cfg[alternate].withheld_child_service = service;
    for (const auto successor : cfg[child].succs) {
      replace_edge(cfg[successor].preds, child, merge);
    }
    // Move the join past the child. The backedge and every later consumer
    // now see both entry transfers, with the old pair on the fallback arm.
    cfg[merge] = {CfgVertex::Kind::BranchMerge, 0, {}, std::move(cfg[child].succs)};
    cfg[child].preds.clear();
    cfg[child].succs.clear();
    for (size_t i = 0; i < arm_exits.size(); ++i) {
      const auto predecessor = arm_exits[i];
      const auto invocation = i == arm ? alternate : child;
      replace_edge(cfg[predecessor].succs, merge, invocation);
      cfg[invocation].preds.push_back(predecessor);
      AddCfgEdge(cfg, invocation, merge);
    }
  }

  bool TryGuardedChildEntryReuse(const std::vector<CfgVertex>& cfg, const std::vector<size_t>& rpo,
                                 DebtReplayBudget& budget) {
    std::optional<std::vector<CfgVertex>> selected;
    for (const auto vertex : rpo) {
      if (!budget.remaining) {
        break;
      }
      const auto& graph = selected ? *selected : cfg;
      const auto& node = graph[vertex];
      if (node.kind != CfgVertex::Kind::Child || node.preds.size() != 1) {
        continue;
      }
      auto& child = children[node.index];
      if (!child.inline_subblock || !child.boundary.qualified || !child.rearm_services.empty() ||
          displaced_child_inputs_.count(node.index)) {
        continue;
      }
      const auto merge = node.preds.front();
      const auto& branch = graph[merge];
      if (!branch.branch_condition || branch.preds.size() != 2 || branch.succs.size() != 1) {
        continue;
      }
      // A service to the first issuing pipe can unnecessarily serialize the
      // entire leading run. Reuse a handoff from the immediately preceding
      // branch arm when it covers that run and all downstream obligations.
      const auto first_pipe = child.boundary.uses.front().destination;
      for (const auto& service : child.services) {
        if (service.first == service.second || service.second != first_pipe) {
          continue;
        }
        const auto trial = [&](size_t arm) {
          if (!HasBranchHandoff(graph, branch.preds[arm], branch.branch_entry, service) ||
              !budget.Charge(graph.size())) {
            return false;
          }
          auto proposal = graph;
          SplitGuardedChild(proposal, vertex, merge, arm, service);
          std::vector<size_t> visits, positions;
          ComputeRpo(proposal, 0, visits, positions);
          if (!CoversFixedDebts(proposal, visits, positions, &budget)) {
            return false;
          }
          // Both flag commands stay together in the fallback arm. No token
          // needs to cross a control join or be carried into the next visit.
          child.guarded_entry_service = ConservativeGuardedChildService{
              service, arm == 0 ? MakeNot(branch.branch_condition, branch.branch_condition->span_)
                                : branch.branch_condition};
          selected = std::move(proposal);
          return true;
        };
        if (trial(0) || trial(1)) {
          break;
        }
      }
    }
    return selected.has_value();
  }

  // Rebuild the branch-specific child inputs already selected on the unsplit
  // CFG. Loop expansion can duplicate the child, so restore each occurrence.
  bool RestoreGuardedChildInputs(std::vector<CfgVertex>& cfg) const {
    const auto size = cfg.size();
    for (size_t i = 0; i < size; ++i) {
      if (cfg[i].kind != CfgVertex::Kind::Child) continue;
      const auto& service = children[cfg[i].index].guarded_entry_service;
      if (!service) continue;
      if (cfg[i].preds.size() != 1) return false;
      const auto merge = cfg[i].preds.front();
      const auto& branch = cfg[merge];
      if (!branch.branch_condition || branch.preds.size() != 2 || branch.succs.size() != 1) return false;
      const auto inverse = As<Not>(service->condition);
      if (service->condition == branch.branch_condition) {
        SplitGuardedChild(cfg, i, merge, 1, service->direction);
      } else if (inverse && inverse->operand_ == branch.branch_condition) {
        SplitGuardedChild(cfg, i, merge, 0, service->direction);
      } else {
        return false;
      }
    }
    return true;
  }

  // Move a first-visit transfer into the preceding retained region. Subsequent
  // visits still acquire the ordinary prefix at the original consumer.
  bool TryInlineLoopEntry(const ConservativeSyncChildEntry& child, DebtReplayBudget& budget) {
    if (!child.inline_subblock || !child.boundary.qualified || child.boundary.may_skip) return false;
    const auto& block = *child.inline_subblock;
    const auto& seq = block.window_seq->stmts_;
    if (block.window_end == seq.size()) return false;
    const auto loop = As<ForStmt>(seq[block.window_end]);
    if (!CanDistinguishLoopEntry(loop) || !IsPrefixBoundValue(loop->stop_) || !loop->iter_args_.empty() ||
        VisitLeafLoops(loop->body_->stmts_, [](const ForStmtPtr&) {}))
      return false;
    const auto first = FirstLoopConsumer(loop, false);
    if (!first || inside_child_[first->first] || consumer_prefix_deliveries_.count(first->first))
      return false;
    const auto& [head, guard] = *first;
    const auto dst = sites[head].pipe;
    // Evaluate the entry guard only from immutable scalars already defined
    // before the retained block. A later or conditional definition cannot
    // be speculated at the publish site.
    bool ready = true;
    CheckSyncScalarReadiness(guard, [&](const VarPtr& var) {
      ready &=
          std::find(function_->params_.begin(), function_->params_.end(), var) != function_->params_.end() ||
          std::any_of(seq.begin(), seq.begin() + block.window_begin, [&](const auto& stmt) {
            const auto assign = As<AssignStmt>(stmt);
            return assign && assign->var_ == var;
          });
      return true;
    });
    if (!ready) return false;

    // Between the new transfer and the first consumer only this one source
    // queue may issue or receive a service. Its same-pipe barriers preserve
    // the native payload order. Other queues could observe an early wait.
    const auto recipe = As<SeqStmts>(block.spliced_seq);
    if (!recipe) return false;
    std::vector<size_t> suffix;
    for (auto it = recipe->stmts_.rbegin();
         it != recipe->stmts_.rend() && suffix.size() < kMaxDisplacedPayloads; ++it) {
      const auto found = site_index_.find(it->get());
      if (found != site_index_.end()) {
        const auto i = found->second;
        if (!CanCaptureAcross(i) || sites[i].precise_capture ||
            (!suffix.empty() && sites[i].pipe != sites[suffix.back()].pipe))
          break;
        suffix.push_back(i);
      } else {
        if (suffix.empty()) return false;
        const auto call = transform_utils::GetCallFromStmt(*it);
        const auto src = sites[suffix.back()].pipe;
        if (call && IsOp(call, "sync.record") && RequireSyncPipeKwarg(call, "pipe") == src) continue;
        if (call && IsOp(call, "sync.wait") && call->args_.size() == 1 &&
            RequireSyncPipeKwarg(call, "dst_pipe") == src) {
          const auto token = As<SyncTokenType>(call->args_.front()->GetType());
          if (token && token->pipe_ == src) continue;
        }
        break;
      }
    }
    if (suffix.empty()) return false;
    std::reverse(suffix.begin(), suffix.end());
    const auto src = sites[suffix.back()].pipe;
    const auto& selected = sites[head].source_pipes;
    if (src == dst || src == PipeType::S || dst == PipeType::S ||
        !std::binary_search(selected.begin(), selected.end(), src))
      return false;
    const auto rank = FindConsumerPrefix(suffix, head, 0);
    if (rank == suffix.size() || !budget.Charge(sites.size())) return false;
    const size_t record = suffix[rank];
    DebtState excluded;
    for (size_t i = rank; i < suffix.size(); ++i)
      excluded.AddEffects(site_effect_fibers_[suffix[i]], scalar_serial_);

    // Split this loop in the analysis CFG. A skip delivers nothing. On the
    // first taken head credit only the child prefix, excluding displaced
    // effects. Every later head executes its incumbent transfer.
    const auto original_size = sites.size();
    LoopEntryPhases phases{{}, std::vector<std::optional<size_t>>(original_size), {}};
    std::vector<std::pair<size_t, bool>> body;
    CollectLoopEntrySites(loop->body_->stmts_, false, body);
    phases.heads.emplace(loop, LoopEntryPhases::Head{head, 0});
    SaveLoopEntryPhase(body, phases);
    AppendFirstVisitSites(phases);
    const auto first_head = *phases.first_sites[head];
    SetEntryService(sites[first_head].source_pipes, src, false);
    const auto offered = InlinePrefixSources(block, sites[record]) & ~PipeToMask(dst);
    consumer_prefix_deliveries_.emplace(first_head,
                                        ConsumerPrefixDelivery{offered, std::move(excluded), true});
    std::vector<CfgVertex> cfg{{CfgVertex::Kind::Nop, 0, {}, {}}};
    BuildSubCfg(function_->body_, 0, cfg, &phases);
    std::vector<size_t> visits, positions;
    bool certified = false;
    if (RestoreGuardedChildInputs(cfg)) {
      ComputeRpo(cfg, 0, visits, positions);
      certified = CoversFixedDebts(cfg, visits, positions, &budget);
    }
    consumer_prefix_deliveries_.erase(first_head);
    sites.resize(original_size);
    site_effect_fibers_.resize(original_size);
    site_refresh_fibers_.resize(original_size);
    if (!certified) return false;
    sites[record].guarded_capture = ConservativeGuardedCapture{guard, dst, true};
    sites[head].loop_entry = ConservativeLoopEntryServices{loop, false, {}, {src}, {}};
    return true;
  }

  void TryConsumerPrefixes(const std::vector<CfgVertex>& cfg, const std::vector<size_t>& rpo,
                           const std::vector<size_t>& rpo_pos) {
    // Replay the same CFG as the emitted plan. Phase-dependent services
    // keep their existing realization.
    if (imported_ || std::any_of(sites.begin(), sites.end(), [](const auto& site) {
          return site.loop_entry || site.guarded_capture || !site.guarded_services.empty();
        })) {
      return;
    }
    const bool try_guarded_entry_reuse = !children.empty() && !RequiresPhasedDebtReplay();
    auto baseline = sites;
    for (const auto& child : children) {
      NominateInlineConsumerPrefixes(child);
    }
    const auto inline_count = consumer_prefix_deliveries_.size();
    NominateConsumerPrefixes(function_->body_);
    DebtReplayBudget budget;
    bool accepted = !consumer_prefix_deliveries_.empty() && CoversFixedDebts(cfg, rpo, rpo_pos, &budget);
    // An ordinary proposal may rely on the full prefix the inline proposal
    // replaces, or vice versa. Keep a separately certifiable inline choice.
    if (!accepted && budget.remaining && inline_count && inline_count != consumer_prefix_deliveries_.size()) {
      sites = baseline;
      consumer_prefix_deliveries_.clear();
      for (const auto& child : children) {
        NominateInlineConsumerPrefixes(child);
      }
      accepted = CoversFixedDebts(cfg, rpo, rpo_pos, &budget);
    }
    if (!accepted && !children.empty() && budget.remaining) {
      sites = baseline;
      consumer_prefix_deliveries_.clear();
      accepted = !RequiresPhasedDebtReplay() && TryChildEntryCaptures(cfg, rpo, rpo_pos, budget);
    }
    if (!accepted) {
      sites = baseline;
      consumer_prefix_deliveries_.clear();
    }
    if (try_guarded_entry_reuse && budget.remaining &&
        TryGuardedChildEntryReuse(cfg, rpo, budget)) {
      accepted = true;
    }
    if (budget.remaining) {
      for (const auto& child : children) {
        if (!budget.remaining) break;
        if (TryInlineLoopEntry(child, budget)) {
          accepted = true;
          break;
        }
      }
    }
    if (accepted) {
      auto& candidate = consumer_prefix_sites.emplace();
      for (size_t i = 0; i < sites.size(); ++i) {
        if (!inside_child_[i] || sites[i].precise_capture || sites[i].guarded_capture) {
          candidate.push_back(std::move(sites[i]));
        }
      }
    }
    cost.certificate_visits += budget.visits;
    consumer_prefix_deliveries_.clear();
    displaced_child_inputs_.clear();
    sites = std::move(baseline);
  }

  bool NominateCapture(const std::vector<size_t>& source_run, const std::vector<size_t>& target_run) {
    const auto consumer = target_run.front();
    const auto src = sites[source_run.back()].pipe;
    const auto dst = sites[consumer].pipe;
    if (src == dst || src == PipeType::S || dst == PipeType::S ||
        !std::binary_search(sites[consumer].source_pipes.begin(), sites[consumer].source_pipes.end(), src)) {
      return false;
    }
    if (reader_boundary.status == RegionalReaderBoundary::Status::LastReader &&
        reader_boundary.overwrite == sites[consumer].cut && reader_boundary.source == src) {
      return false;
    }
    // Find the earliest record before a producer that can remain in flight.
    // A producer may acquire from the deferred destination. Place the record
    // after that service so it cannot observe a delivery before its actual wait.
    const auto find_record = [&](const LiveStorageState& accesses) -> std::optional<size_t> {
      std::optional<size_t> record;
      for (auto it = source_run.rbegin(); it != source_run.rend(); ++it) {
        const auto producer = *it;
        const auto& effects = site_effect_fibers_[producer];
        if (std::any_of(effects.begin(), effects.end(), [&](const SiteEffectFiber& effect) {
              return !accesses.QueryConflicts(effect, cost).empty();
            })) {
          break;
        }
        record = producer;
        const auto& incoming = sites[producer].source_pipes;
        if (std::binary_search(incoming.begin(), incoming.end(), dst)) break;
      }
      return record;
    };
    LiveStorageState target_accesses;
    for (const auto target : target_run) target_accesses.AddEffects(site_effect_fibers_[target]);
    auto record = find_record(target_accesses);
    // Prefer a single capture for the entire destination run. When the tail
    // needs the full source prefix, a second service costs at least a SET and
    // WAIT. Consider that trade only when more destination payloads than
    // those two commands can issue before a late producer completes.
    constexpr size_t kSplitPrefixPayloads = 3;
    if (!record && target_run.size() > kSplitPrefixPayloads) {
      LiveStorageState early_accesses;
      for (size_t i = 0; i < kSplitPrefixPayloads; ++i) {
        early_accesses.AddEffects(site_effect_fibers_[target_run[i]]);
      }
      record = find_record(early_accesses);
    }
    if (!record) return false;
    // Before WAIT, the destination cannot relay the captured completion back
    // into this run. Reselection may restore a reverse service absent today.
    // Recheck those potential observers once the final schedule is known.
    for (auto it = source_run.rbegin(); *it != *record; ++it) {
      const auto& required = sites[*it].required_source_pipes;
      if (std::binary_search(required.begin(), required.end(), dst)) {
        capture_observers_.emplace_back(*it, dst);
      }
    }
    sites[*record].precise_capture = ConservativePrefixCapture{sites[consumer].cut, dst};
    return true;
  }

  // Find a reader-pipe payload that the receive's original WAIT needlessly
  // completes. The backwards walk only nominates a change. The full CFG
  // certificate below includes uses beyond this borrow and on skipped visits.
  bool CapturesIndependentReader(const std::vector<CfgVertex>& cfg, size_t vertex, PipeType reader) {
    const auto receive = cfg[vertex].index;
    LiveStorageState overwrite;
    overwrite.AddEffects(site_effect_fibers_[receive]);
    while (cfg[vertex].preds.size() == 1) {
      vertex = cfg[vertex].preds.front();
      if (cfg[vertex].kind != CfgVertex::Kind::Site) break;
      const auto index = cfg[vertex].index;
      const auto& site = sites[index];
      if (site.pipe == sites[receive].pipe) break;
      if (site.pipe != reader) continue;
      const auto& effects = site_effect_fibers_[index];
      return std::none_of(effects.begin(), effects.end(), [&](const auto& effect) {
        return !overwrite.QueryConflicts(effect, cost).empty();
      });
    }
    return false;
  }

  void TryBorrowReleases(const std::vector<CfgVertex>& cfg, const std::vector<size_t>& rpo,
                         const std::vector<size_t>& rpo_pos) {
    // First-visit services need phase-specific replay. This proof uses the original CFG.
    const auto phase_specific = [](const auto& site) { return site.loop_entry || site.guarded_capture; };
    if (!enable_precise_captures_ || std::any_of(sites.begin(), sites.end(), phase_specific)) return;
    std::vector<std::pair<size_t, size_t>> moves;
    for (const size_t vertex : rpo) {
      if (cfg[vertex].kind != CfgVertex::Kind::Site) continue;
      const size_t receive = cfg[vertex].index;
      auto& pop = sites[receive];
      const auto& cut = imported_->calls.at(pop.operation.get());
      for (const auto& [pipe, statement] : cut.last_borrow_readers) {
        const auto reader = site_index_.at(statement);
        const auto service = std::find(pop.source_pipes.begin(), pop.source_pipes.end(), pipe);
        if (pipe == PipeType::S || pipe == pop.pipe || sites[reader].post_destination ||
            service == pop.source_pipes.end() ||
            imported_->calls.at(sites[reader].operation.get()).HasOpaqueProtocol() ||
            !CapturesIndependentReader(cfg, vertex, pipe))
          continue;
        // Each pop and its matching last reader execute in the same control
        // arm. Replace one service per visit; no cursor test or extra event
        // operation is needed. Native free/credit carries no local completion.
        pop.source_pipes.erase(service);
        sites[reader].post_destination = pop.pipe;
        moves.emplace_back(receive, reader);
      }
    }
    if (moves.empty() || CoversFixedDebts(cfg, rpo, rpo_pos)) return;
    for (const auto& [receive, reader] : moves) {
      sites[reader].post_destination.reset();
      auto& services = sites[receive].source_pipes;
      services.insert(std::lower_bound(services.begin(), services.end(), sites[reader].pipe),
                      sites[reader].pipe);
    }
  }

  bool PrefixMetadata(const StmtPtr& statement, bool allow_peer_wait = false) const {
    if (const auto call = transform_utils::GetCallFromStmt(statement)) {
      // On this imported path an authored wait is wait_flag_dev, which
      // blocks S and leaves both asynchronous queues untouched.
      return (allow_peer_wait && IsOp(call, "system.sync_wait")) || import_.IsNonPayload(call);
    }
    return static_cast<bool>(As<AssignStmt>(statement));
  }

  // Advance a record over an independently placed source-pipe suffix. Descriptors
  // can stay between that payload and the consumer. Other native calls,
  // especially authored peer commands, and changes of control scope end the
  // straight-line window.
  size_t NominatePreciseCaptures(const StmtPtr& statement) {
    if (const auto seq = As<SeqStmts>(statement)) {
      size_t count = 0;
      std::vector<size_t> source_run, target_run;
      const auto flush = [&]() {
        if (!source_run.empty() && !target_run.empty()) count += NominateCapture(source_run, target_run);
      };
      for (const auto& child : seq->stmts_) {
        if (const auto found = site_index_.find(child.get()); found != site_index_.end()) {
          const auto current = found->second;
          const auto& cut = imported_->calls.at(sites[current].operation.get());
          if (cut.HasOpaqueProtocol()) {
            flush();
            // The transport's local operand has a qualified footprint. It can
            // consume an earlier producer prefix at its original issue cut.
            // End the window here: ready/credit and native commands inside the
            // transfer cannot be crossed or used to relay local completion.
            if (cut.is_transport && !cut.effects.empty() && !target_run.empty()) {
              count += NominateCapture(target_run, {current});
            }
            source_run.clear();
            target_run.clear();
            continue;
          }
          if (!target_run.empty() && sites[target_run.back()].pipe != sites[current].pipe) {
            flush();
            source_run.clear();
            source_run.swap(target_run);
          }
          target_run.push_back(current);
        } else if (PrefixMetadata(child)) {
          continue;
        } else {
          flush();
          if (const auto loop = As<ForStmt>(child); loop && !target_run.empty()) {
            loop_capture_sources_.emplace(loop.get(), target_run);
          }
          source_run.clear();
          target_run.clear();
          count += NominatePreciseCaptures(child);
        }
      }
      flush();
      return count;
    }
    if (const auto branch = As<IfStmt>(statement)) {
      return NominatePreciseCaptures(branch->then_body_->stmts_) +
             (branch->HasElse() ? NominatePreciseCaptures(branch->else_body_->stmts_) : 0);
    }
    if (const auto loop = As<ForStmt>(statement)) return NominatePreciseCaptures(loop->body_->stmts_);
    if (const auto loop = As<WhileStmt>(statement)) return NominatePreciseCaptures(loop->body_->stmts_);
    return 0;
  }

  void CheckCaptureObservers() const {
    for (const auto& [producer, destination] : capture_observers_) {
      const auto& selected = sites[producer].source_pipes;
      CHECK(!std::binary_search(selected.begin(), selected.end(), destination))
          << "Earlier completion record crosses a reselected reverse wait";
    }
  }

  void TryPreciseCaptures(const std::vector<CfgVertex>& cfg, const std::vector<size_t>& rpo,
                          const std::vector<size_t>& rpo_pos, size_t entry) {
    if (!enable_precise_captures_) return;
    const size_t captures = NominatePreciseCaptures(function_->body_);
    if (captures == 0) return;
    cost.services = 0;
    cost.certificate_omissions = 0;
    cost.suppressed_services = 0;
    // Between the record and wait no commands read or issue on the destination
    // pipe. Credit delivery before the displaced suffix so its newly issued
    // effects keep their debts.
    // Rerunning the fixed point restores required later services that had
    // relied on the incidental completion of the displaced payload.
    SelectAndCertifyDebts(cfg, rpo, rpo_pos, entry);
    cost.services += captures;
  }

  StmtPtr FirstPrefixOperation(const StmtPtr& body, bool allow_peer_wait) const {
    if (const auto seq = As<SeqStmts>(body)) {
      for (const auto& statement : seq->stmts_) {
        if (!PrefixMetadata(statement, allow_peer_wait)) return statement;
      }
      return nullptr;
    }
    return PrefixMetadata(body, allow_peer_wait) ? nullptr : body;
  }

  size_t GuardAvailableAfter(const ExprPtr& guard) const {
    size_t latest = 0;
    CheckSyncScalarReadiness(guard, [&](const VarPtr& var) {
      const auto found = definition_order_.find(var.get());
      latest = std::max(
          latest, found == definition_order_.end() ? std::numeric_limits<size_t>::max() : found->second);
      return true;
    });
    return latest;
  }

  static bool IsPrefixBoundValue(const ExprPtr& expression) {
    if (AsVarLike(expression) || As<ConstInt>(expression)) return true;
    // An affine bound over already evaluated scalars may stay inline.
    // Never duplicate division, a memory read, or any other operation
    // originally evaluated only on a nonempty loop path.
    const auto add = As<Add>(expression);
    return add && (AsVarLike(add->left_) || As<ConstInt>(add->left_)) &&
           (AsVarLike(add->right_) || As<ConstInt>(add->right_));
  }

  std::optional<std::pair<size_t, ExprPtr>> FirstLoopConsumer(const ForStmtPtr& loop,
                                                              bool allow_peer_wait) const {
    auto head = FirstPrefixOperation(loop->body_->stmts_, allow_peer_wait);
    auto guard = MakeLt(loop->start_, loop->stop_, loop->span_);
    if (const auto branch = As<IfStmt>(head)) {
      const auto test = As<Lt>(branch->condition_);
      if (!test || test->left_ != loop->loop_var_ ||
          (!AsVarLike(test->right_) && !As<ConstInt>(test->right_))) {
        return std::nullopt;
      }
      auto active = MakeLt(loop->start_, test->right_, test->span_);
      guard = trip_prover_.IsPositiveTrip(loop.get()) ? active : MakeAnd(guard, active, loop->span_);
      head = FirstPrefixOperation(branch->then_body_->stmts_, allow_peer_wait);
    }
    const auto consumer = site_index_.find(head.get());
    if (consumer == site_index_.end()) return std::nullopt;
    return std::make_pair(consumer->second, guard);
  }

  // Recognize a preheader source suffix and the first operation in an
  // innermost loop. A one-sided leading IV test can only suppress the first
  // consumer. Its exact first-visit predicate guards the early pair.
  std::optional<FirstPrefixCapture> FindFirstPrefixCapture(const ForStmtPtr& loop) {
    const auto source = loop_capture_sources_.find(loop.get());
    if (source == loop_capture_sources_.end() || !CanDistinguishLoopEntry(loop) ||
        !IsPrefixBoundValue(loop->stop_)) {
      return std::nullopt;
    }
    const auto first = FirstLoopConsumer(loop, true);
    if (!first || imported_->calls.at(sites[first->first].operation.get()).HasOpaqueProtocol()) {
      return std::nullopt;
    }
    const auto& [consumer, guard] = *first;
    const auto src = sites[source->second.back()].pipe;
    const auto dst = sites[consumer].pipe;
    const auto& services = sites[consumer].source_pipes;
    if (src == dst || src == PipeType::S || dst == PipeType::S ||
        !std::binary_search(services.begin(), services.end(), src)) {
      return std::nullopt;
    }
    const auto guard_ready = GuardAvailableAfter(guard);
    auto record = source->second.rend();
    for (auto it = source->second.rbegin(); it != source->second.rend(); ++it) {
      const auto producer = *it;
      if (issue_order_.at(producer) <= guard_ready) break;
      DebtState added;
      added.AddEffects(site_effect_fibers_[producer], scalar_serial_);
      if (!added.CoversConflicts(src, dst, site_effect_fibers_[consumer])) break;
      record = it;
      // Effects from another origin can become ready on the source pipe
      // through a new wait. The record can follow that wait at this cut.
      const auto& incoming = sites[producer].required_source_pipes;
      const bool has_cross_pipe_wait =
          std::any_of(incoming.begin(), incoming.end(), [src](PipeType pipe) { return pipe != src; });
      if (has_cross_pipe_wait) {
        break;
      }
    }
    if (record == source->second.rend()) return std::nullopt;
    DebtState displaced;
    for (auto it = source->second.rbegin(); it != std::next(record); ++it) {
      displaced.AddEffects(site_effect_fibers_[*it], scalar_serial_);
    }
    return FirstPrefixCapture{*record, consumer, guard, std::move(displaced)};
  }

  struct PathGuard {
    ExprPtr condition;
    bool positive = true;

    bool operator==(const PathGuard& other) const {
      if (positive != other.positive) return false;
      if (condition == other.condition) return true;
      if (!condition || !other.condition) return false;
      try {
        return structural_equal(condition, other.condition, false);
      } catch (const StructuralComparisonUnsupported&) {
        return false;
      }
    }
  };

  // Keep one common loop occurrence frame and one layer of mutually
  // exclusive paths. The fixed-point proof itself still includes every path
  // and every entry/backedge. This path index only qualifies where placing a
  // WAIT on an otherwise idle destination could allow more overlap.
  bool CollectProducerPaths(const StmtPtr& statement, const PathGuard& guard,
                            std::vector<std::optional<PathGuard>>& paths, size_t first) const {
    if (const auto seq = As<SeqStmts>(statement)) {
      for (const auto& child : seq->stmts_) {
        if (!CollectProducerPaths(child, guard, paths, first)) return false;
      }
      return true;
    }
    if (const auto branch = As<IfStmt>(statement)) {
      return !guard.condition && branch->return_vars_.empty() &&
             CollectProducerPaths(branch->then_body_->stmts_, {branch->condition_, true}, paths, first) &&
             (!branch->HasElse() ||
              CollectProducerPaths(branch->else_body_->stmts_, {branch->condition_, false}, paths, first));
    }
    if (As<ForStmt>(statement) || As<WhileStmt>(statement)) return false;
    if (const auto found = site_index_.find(statement.get()); found != site_index_.end()) {
      paths.at(found->second - first) = guard;
    }
    return true;
  }

  ForStmtPtr FindSingleTopLevelLoop() const {
    // Nominate one direct, lexically ordered loop seam. Each caller
    // separately qualifies the loop body and any surrounding effects.
    const auto seq = As<SeqStmts>(function_->body_);
    if (!seq) return As<ForStmt>(function_->body_);
    ForStmtPtr loop;
    for (const auto& statement : seq->stmts_) {
      if (const auto candidate = As<ForStmt>(statement)) {
        if (loop) return nullptr;
        loop = candidate;
      } else if (As<IfStmt>(statement) || As<WhileStmt>(statement)) {
        return nullptr;
      }
    }
    return loop;
  }

  std::optional<ProducerPrefix> NominateProducerPrefix(const ForStmtPtr& loop, size_t first, size_t end,
                                                       bool head_only = false, bool fanout = false) {
    if (!loop || loop->kind_ != ForKind::Sequential) return std::nullopt;
    std::vector<std::optional<PathGuard>> paths(end - first);
    if (!CollectProducerPaths(loop->body_->stmts_, {}, paths, first)) return std::nullopt;
    std::array<std::vector<size_t>, kPhysicalPipeCount> sites_by_pipe;
    for (size_t i = first; i < end; ++i) {
      const auto pipe = static_cast<size_t>(sites[i].pipe);
      // Each indexed payload must belong to this loop occurrence frame.
      if (!paths[i - first] || pipe >= kPhysicalPipeCount) return std::nullopt;
      sites_by_pipe[pipe].push_back(i);
    }
    for (const auto& targets : sites_by_pipe) {
      if (fanout ? targets.size() < 2 : targets.size() != 1) continue;
      const auto consumer = targets.front();
      if (head_only && consumer != first) continue;
      const auto destination = sites[consumer].pipe;
      // Descriptor evaluation and scalar control may issue on S without a
      // Buffer payload site. It cannot be shown idle from this inventory.
      if (destination == PipeType::S) continue;
      // Reuse the same conservative wildcard/domain conflict index. The
      // target inventory includes every original destination access; a later
      // load can overwrite bytes read after the first load's last reader.
      LiveStorageState target_accesses, placed_target_accesses;
      ConservativeAccessSet placed;
      for (const auto target : targets) {
        target_accesses.AddEffects(sites[target].effects);
        for (const auto& effect : sites[target].effects) {
          const auto& [space, pipe, write, domain] = effect;
          if (domain != 0 && space != MemorySpace::DDR) placed.insert(effect);
        }
      }
      placed_target_accesses.AddEffects(placed);
      auto conflict = [&](const ConservativeSyncSite& site, bool require_placed) {
        const auto& accesses = require_placed ? placed_target_accesses : target_accesses;
        for (const auto& effect : site.effects) {
          const auto& [space, pipe, write, domain] = effect;
          if (require_placed && (domain == 0 || space == MemorySpace::DDR)) continue;
          if (!accesses.QueryConflicts(effect, cost).empty()) return true;
        }
        return false;
      };
      std::map<std::pair<const Expr*, bool>, bool> matching_guards;
      const auto matches_consumer = [&](const PathGuard& producer_guard) {
        const auto key = std::make_pair(producer_guard.condition.get(), producer_guard.positive);
        const auto [found, inserted] = matching_guards.try_emplace(key, false);
        if (inserted) found->second = producer_guard == *paths[consumer - first];
        return found->second;
      };
      for (const auto source : sites[consumer].source_pipes) {
        if (head_only && sites[consumer].loop_entry) {
          const auto& phase = *sites[consumer].loop_entry;
          if (std::binary_search(phase.entry_only.begin(), phase.entry_only.end(), source) ||
              std::binary_search(phase.backedge_only.begin(), phase.backedge_only.end(), source) ||
              std::binary_search(phase.empty_entry_sources.begin(), phase.empty_entry_sources.end(), source))
            continue;
        }
        const auto pipe = static_cast<size_t>(source);
        if (pipe >= kPhysicalPipeCount || source == destination) continue;
        const auto& producers = sites_by_pipe[pipe];
        bool later_compatible = false;
        for (auto it = producers.rbegin(); it != producers.rend() && *it > consumer; ++it) {
          const auto i = *it;
          // No later conflicting producer may be skipped, even with a
          // different guard or an alias that has no matching SSA handle.
          if (conflict(sites[i], false)) {
            if ((later_compatible || fanout) && matches_consumer(*paths[i - first]) &&
                conflict(sites[i], true)) {
              ProducerPrefix result{i, consumer, std::vector<bool>(sites.size())};
              result.can_relay_destination[consumer] = true;
              for (size_t j = consumer + 1; j <= i; ++j) {
                result.can_relay_destination[j] =
                    !paths[consumer - first]->condition || matches_consumer(*paths[j - first]);
              }
              return result;
            }
            break;
          }
          if (!paths[i - first]->condition || matches_consumer(*paths[i - first])) later_compatible = true;
        }
      }
    }
    return std::nullopt;
  }

  void TryProducerPrefix(const std::vector<CfgVertex>& cfg, const std::vector<size_t>& rpo,
                         const std::vector<size_t>& rpo_pos, size_t entry,
                         const ConservativeSyncCost& before_selection) {
    if (!children.empty()) return;
    const auto candidate = NominateProducerPrefix(FindSingleTopLevelLoop(), 0, sites.size());
    if (!candidate || !NativeQueuesAreIndependent()) return;

    const auto& [producer, consumer, can_relay_destination] = *candidate;
    const auto source = sites[producer].pipe;
    const auto destination = sites[consumer].pipe;
    const auto baseline_cost = cost;
    std::vector<std::vector<PipeType>> baseline;
    baseline.reserve(sites.size());
    for (const auto& site : sites) baseline.push_back(site.source_pipes);
    sites[producer].post_destination = destination;
    cost = before_selection;
    cost.conflict_queries = baseline_cost.conflict_queries;
    SelectAndCertifyDebts(cfg, rpo, rpo_pos, entry);
    const auto replay_visits = cost.certificate_visits - before_selection.certificate_visits;

    // A relay reading the destination pipe can pick up the eager WAIT. This
    // is covered by the original reuser's dependency only after the reuser
    // executes and before the new publication, under a path that executes
    // the reuser. In particular, a relay at the next visit's prefix or in
    // a mismatched branch must not see the eager edge.
    const auto has_source = [](const std::vector<PipeType>& pipes, PipeType pipe) {
      return std::find(pipes.begin(), pipes.end(), pipe) != pipes.end();
    };
    // The original acquire at the reuser and the return transfer into the
    // first source-pipe issue already ordered that entire source prefix.
    // Replacing this relay with a local barrier preserves its payload order.
    const bool local_return = can_relay_destination[producer] && has_source(baseline[producer], destination) &&
        std::none_of(sites.begin() + consumer + 1, sites.begin() + producer,
                     [&](const auto& site) { return site.pipe == source; });
    bool accepted = !has_source(sites[consumer].source_pipes, source);
    for (size_t i = 0; accepted && i < sites.size(); ++i) {
      for (const auto pipe : sites[i].source_pipes) {
        if (i == producer && pipe == source && local_return) continue;
        if (!has_source(baseline[i], pipe) || (pipe == destination && !can_relay_destination[i])) {
          accepted = false;
          break;
        }
      }
    }
    if (accepted) {
      ++cost.services;
      --cost.suppressed_services;
      --cost.certificate_omissions;
      cost.certificate_visits += baseline_cost.certificate_visits - before_selection.certificate_visits;
    } else {
      sites[producer].post_destination.reset();
      cost = baseline_cost;
      cost.certificate_visits += replay_visits;
      for (size_t i = 0; i < sites.size(); ++i) sites[i].source_pipes = std::move(baseline[i]);
    }
  }

  bool NativeQueuesAreIndependent(std::optional<PipeType> destination = std::nullopt) const {
    // A native event involving the destination may observe eager delivery.
    // The sealed-loop refinement conservatively excludes all native claims.
    try {
      for (const auto& site : sites) {
        for (const auto& claim : site.buffer_operation->Implementation().Claims()) {
          if (!destination || claim.pool.kind != pypto::sync::ResourceKind::PipelineEvent ||
              claim.pool.src == *destination || claim.pool.dst == *destination)
            return false;
        }
      }
    } catch (const pypto::ValueError&) {
      return false;
    }
    return true;
  }

  bool CanDistinguishLoopEntry(const ForStmtPtr& loop) const {
    if (!loop || loop->kind_ != ForKind::Sequential ||
        loop->hardware_loop_policy_ != HardwareLoopPolicy::Auto || trip_prover_.IsAtMostOneTrip(loop.get()) ||
        GetScalarDtype(loop->loop_var_) != DataType::INDEX ||
        GetScalarDtype(loop->start_) != DataType::INDEX || GetScalarDtype(loop->stop_) != DataType::INDEX ||
        (!As<ConstInt>(loop->start_) && !AsVarLike(loop->start_)))
      return false;
    const auto step = As<ConstInt>(loop->step_);
    if (!step || step->value_ <= 0) return false;
    if (step->value_ == 1) return true;
    const auto stop = trip_prover_.LookupAtCut(loop.get(), loop->stop_);
    // Each executing IV is at most stop - 1; its increment must be representable.
    // Therefore the original start is visited at most once, even for zero trips.
    return stop && __int128(stop->hi) - 1 + step->value_ <= std::numeric_limits<int64_t>::max();
  }

  static PipeMask EntryPrefixPipes(const std::vector<ConservativeSyncSite>& original, size_t head,
                                   const std::vector<PipeType>& entry) {
    // S also executes the original scalar/metadata/loop control, which does
    // not have payload sites. The head's incoming services occupy its
    // destination and their recorded sources before its first payload.
    PipeMask occupied = PipeToMask(PipeType::S) | PipeToMask(original[head].pipe);
    for (const auto source : entry) occupied |= PipeToMask(source);
    try {
      for (size_t i = 0; i < head; ++i) {
        const auto& site = original[i];
        const auto& native = site.buffer_operation->Implementation();
        occupied |= PipeToMask(native.Pipe());
        for (const auto source : site.source_pipes) occupied |= PipeToMask(source);
        // The resource catalog enumerates secondary event queues. Leave
        // opaque implicit effects or unqualified secondary ownership guarded.
        if (!native.ImplicitEffects().empty()) return kAllPhysicalPipesMask;
        for (const auto& claim : native.Claims()) {
          if (claim.pool.kind != pypto::sync::ResourceKind::PipelineEvent) return kAllPhysicalPipesMask;
          occupied |= PipeToMask(claim.pool.src) | PipeToMask(claim.pool.dst);
        }
      }
    } catch (const pypto::ValueError&) {
      return kAllPhysicalPipesMask;
    }
    return occupied;
  }

  void CollectLoopEntrySites(const StmtPtr& statement, bool conditional,
                             std::vector<std::pair<size_t, bool>>& body_sites) const {
    if (const auto seq = As<SeqStmts>(statement)) {
      for (const auto& child : seq->stmts_) {
        CollectLoopEntrySites(child, conditional, body_sites);
      }
    } else if (const auto branch = As<IfStmt>(statement)) {
      CollectLoopEntrySites(branch->then_body_->stmts_, true, body_sites);
      if (branch->HasElse()) {
        CollectLoopEntrySites(branch->else_body_->stmts_, true, body_sites);
      }
    } else if (const auto found = site_index_.find(statement.get()); found != site_index_.end()) {
      body_sites.emplace_back(found->second, conditional);
    }
  }

  static bool IsBlockingScalarReader(const ConservativeSyncSite& site) {
    if (site.pipe != PipeType::S || !site.buffer_operation) {
      return false;
    }
    const auto& operation = *site.buffer_operation;
    const auto& native = operation.Implementation();
    return native.ProducesReadyScalar() && native.ImplicitEffects().empty() && native.Claims().empty() &&
           std::all_of(operation.ArgumentEffects().begin(), operation.ArgumentEffects().end(),
                       [](const auto& effect) {
                         return effect.data == BufferAccess::None || effect.data == BufferAccess::Read;
                       });
  }

  void AddLoopEntryPhase(const ForStmtPtr& loop, const ForStmtPtr& top_level, LoopEntryPhases& phases) {
    if (!CanDistinguishLoopEntry(loop)) {
      return;
    }
    std::vector<std::pair<size_t, bool>> body_sites;
    CollectLoopEntrySites(loop->body_->stmts_, false, body_sites);
    // The first payload must issue on every nonempty invocation. Moving its
    // wait to the entry then crosses only scalar and metadata operations.
    if (body_sites.empty()) {
      return;
    }
    if (enable_precise_captures_) {
      if (auto capture = FindFirstPrefixCapture(loop)) {
        if (rechecking_prefixes_) {
          const auto& guarded = sites[capture->record_site].guarded_capture;
          const auto& entry = sites[capture->wait_site].loop_entry;
          if (!guarded || !entry || entry->loop != loop ||
              guarded->destination != sites[capture->wait_site].pipe ||
              !structural_equal(guarded->condition, capture->condition)) {
            return;
          }
        }
        SaveLoopEntryPhase(body_sites, phases);
        phases.heads.emplace(loop, LoopEntryPhases::Head{capture->wait_site, 0});
        first_prefix_deliveries_.emplace(phases.first_sites[capture->wait_site].value(), std::move(*capture));
      }
      return;
    }
    if (body_sites.front().second) return;
    const size_t head = body_sites.front().first;
    const auto& site = sites[head];
    if (site.source_pipes.empty()) {
      return;
    }
    // A blocking read needs producer readiness, but its result and the
    // subsequent scalar control complete on S. Admit only read-only scalar
    // bodies here. A write through any alias keeps the original per-visit
    // services. The phase replay still has to prove every read and later cut.
    if (site.pipe == PipeType::S && !std::all_of(body_sites.begin(), body_sites.end(), [&](const auto& cut) {
          return IsBlockingScalarReader(sites[cut.first]);
        })) {
      return;
    }
    PipeMask body_pipes = 0;
    for (const auto& [index, conditional] : body_sites) {
      body_pipes |= PipeToMask(sites[index].pipe);
    }
    // A source that issues no payload in the loop may still relay another
    // pipe's completion. The phase dataflow below certifies the full relay.
    if (loop != top_level &&
        std::all_of(site.source_pipes.begin(), site.source_pipes.end(),
                    [&](PipeType source) { return (body_pipes & PipeToMask(source)) != 0; })) {
      return;
    }
    phases.heads.emplace(loop, LoopEntryPhases::Head{head, body_pipes});
    SaveLoopEntryPhase(body_sites, phases);
  }

  void SaveLoopEntryPhase(const std::vector<std::pair<size_t, bool>>& body_sites,
                          LoopEntryPhases& phases) const {
    for (const auto& [index, conditional] : body_sites) {
      phases.first_sites[index] = sites.size() + phases.first_visit_copies.size();
      phases.first_visit_copies.push_back(index);
    }
  }

  // Split only loops with no loop in their body. Each original site then
  // has at most two CFG occurrences, even under enclosing loops and branches.
  static bool VisitLeafLoops(const StmtPtr& statement, const std::function<void(const ForStmtPtr&)>& visit) {
    if (const auto seq = As<SeqStmts>(statement)) {
      bool contains_loop = false;
      for (const auto& child : seq->stmts_) {
        contains_loop |= VisitLeafLoops(child, visit);
      }
      return contains_loop;
    }
    if (const auto branch = As<IfStmt>(statement)) {
      const bool then_has_loop = VisitLeafLoops(branch->then_body_->stmts_, visit);
      const bool else_has_loop = branch->HasElse() && VisitLeafLoops(branch->else_body_->stmts_, visit);
      return then_has_loop || else_has_loop;
    }
    if (const auto loop = As<ForStmt>(statement)) {
      if (!VisitLeafLoops(loop->body_->stmts_, visit)) {
        visit(loop);
      }
      return true;
    }
    if (const auto loop = As<WhileStmt>(statement)) {
      VisitLeafLoops(loop->body_->stmts_, visit);
      return true;
    }
    return false;
  }

  void AppendFirstVisitSites(const LoopEntryPhases& phases) {
    for (const size_t index : phases.first_visit_copies) {
      auto copy = sites[index];
      sites.push_back(std::move(copy));
      const auto effects = site_effect_fibers_[index];
      const auto refreshed = site_refresh_fibers_[index];
      site_effect_fibers_.push_back(effects);
      site_refresh_fibers_.push_back(refreshed);
    }
  }

  // Eager delivery also runs on the last visit. Follow both continuations
  // (backedge and region exit) until the baseline would deliver the same
  // source prefix. Any earlier payload or relay observing the destination
  // could acquire additional ordering. Each CFG vertex is visited once.
  bool DestinationIdleUntilDelivery(const std::vector<CfgVertex>& cfg, size_t producer, size_t first_producer,
                                    PipeType source, PipeType destination) const {
    std::vector<size_t> work;
    std::vector<bool> seen(cfg.size());
    for (size_t v = 0; v < cfg.size(); ++v) {
      if (cfg[v].kind == CfgVertex::Kind::Site &&
          (cfg[v].index == producer || cfg[v].index == first_producer)) {
        work.insert(work.end(), cfg[v].succs.begin(), cfg[v].succs.end());
      }
    }
    while (!work.empty()) {
      const auto vertex = work.back();
      work.pop_back();
      if (seen[vertex]) continue;
      seen[vertex] = true;
      const auto& node = cfg[vertex];
      if (node.kind == CfgVertex::Kind::Site) {
        const auto& site = sites[node.index];
        const auto receives = [&](PipeType pipe) {
          return std::binary_search(site.source_pipes.begin(), site.source_pipes.end(), pipe);
        };
        if (site.pipe == destination && receives(source)) continue;
        if (site.pipe == destination || receives(destination)) return false;
        if (site.post_destination == destination) {
          if (site.pipe != source) return false;
          continue;
        }
      }
      work.insert(work.end(), node.succs.begin(), node.succs.end());
    }
    return true;
  }

  // Refine one recurring overwrite per function. Compare a fixed schedule
  // on the full CFG, with separate first and steady visits to leaf loops.
  // Existing handoffs elsewhere remain fixed during the proof and emission.
  void TryScopedReaderRelease() {
    if (!children.empty() || sites.empty() || enable_precise_captures_) return;
    for (const auto& site : sites) {
      if (site.post_destination || site.precise_capture || site.guarded_capture) return;
    }
    LoopEntryPhases phases{{}, std::vector<std::optional<size_t>>(sites.size()), {}};
    std::optional<ProducerPrefix> candidate;
    ForStmtPtr selected_loop;
    VisitLeafLoops(function_->body_, [&](const ForStmtPtr& loop) {
      std::vector<std::pair<size_t, bool>> body;
      CollectLoopEntrySites(loop->body_->stmts_, false, body);
      if (body.empty() || body.front().second) return;
      const auto head = body.front().first;
      if (!candidate && body.size() < sites.size() && CanDistinguishLoopEntry(loop)) {
        candidate = NominateProducerPrefix(loop, head, body.back().first + 1, /*head_only=*/true);
        if (candidate) selected_loop = loop;
      }
      if (loop == selected_loop || sites[head].loop_entry) {
        phases.heads.emplace(loop, LoopEntryPhases::Head{head, 0});
        SaveLoopEntryPhase(body, phases);
      }
    });
    if (!candidate || !NativeQueuesAreIndependent(sites[candidate->consumer].pipe)) return;
    const auto producer = candidate->producer, consumer = candidate->consumer;
    const auto source = sites[producer].pipe, destination = sites[consumer].pipe;
    const auto original_count = sites.size();
    auto baseline = sites;
    AppendFirstVisitSites(phases);
    // Materialize the baseline exactly as emitted on each visit, including
    // previously hoisted services belonging to other inner loops.
    const auto erase_pipe = [](std::vector<PipeType>& pipes, PipeType pipe) {
      pipes.erase(std::remove(pipes.begin(), pipes.end(), pipe), pipes.end());
    };
    for (const auto& [loop, head] : phases.heads) {
      const auto& phase = baseline[head.site].loop_entry;
      if (!phase) continue;
      for (const auto pipe : phase->entry_only) erase_pipe(sites[head.site].source_pipes, pipe);
      auto& first = sites[*phases.first_sites[head.site]].source_pipes;
      for (const auto pipe : phase->backedge_only) erase_pipe(first, pipe);
    }
    std::vector<CfgVertex> cfg{{CfgVertex::Kind::Nop, 0, {}, {}}};
    BuildSubCfg(function_->body_, 0, cfg, &phases);
    const auto first_producer = *phases.first_sites[producer];
    const auto first_consumer = *phases.first_sites[consumer];
    bool accepted = DestinationIdleUntilDelivery(cfg, producer, first_producer, source, destination);
    // Prefer removing the old service on both paths. If the enclosing
    // region still owes a completion, retry with the first visit unchanged.
    bool needs_entry = false;
    if (accepted) {
      sites[producer].post_destination = sites[first_producer].post_destination = destination;
      erase_pipe(sites[consumer].source_pipes, source);
      auto& first = sites[first_consumer].source_pipes;
      const auto original_first = first;
      erase_pipe(first, source);
      std::vector<size_t> rpo, positions;
      ComputeRpo(cfg, 0, rpo, positions);
      if (!CoversFixedDebts(cfg, rpo, positions)) {
        first = original_first;
        needs_entry = std::binary_search(first.begin(), first.end(), source);
        accepted = needs_entry && CoversFixedDebts(cfg, rpo, positions);
      }
    }
    sites = std::move(baseline);
    site_effect_fibers_.resize(original_count);
    site_refresh_fibers_.resize(original_count);
    if (!accepted) return;
    sites[producer].post_destination = destination;
    auto& head = sites[consumer];
    if (needs_entry) {
      if (!head.loop_entry) {
        head.loop_entry = ConservativeLoopEntryServices{
            selected_loop, !trip_prover_.IsPositiveTrip(selected_loop.get()), {}, {}, {}};
      }
      auto& entry = head.loop_entry->entry_only;
      entry.insert(std::lower_bound(entry.begin(), entry.end(), source), source);
      ++cost.services;
      ++cost.additional_phase_services;
    } else {
      erase_pipe(head.source_pipes, source);
    }
  }

  void CollectReaderReleasePreheaders(const StmtPtr& statement,
                                      std::map<const ForStmt*, size_t>& preheaders) const {
    if (const auto seq = As<SeqStmts>(statement)) {
      std::optional<size_t> previous;
      for (const auto& child : transform_utils::FlattenToStmts(seq)) {
        if (const auto site = site_index_.find(child.get()); site != site_index_.end()) {
          previous = site->second;
        } else if (!PrefixMetadata(child)) {
          if (const auto loop = As<ForStmt>(child); loop && previous) {
            preheaders.emplace(loop.get(), *previous);
          }
          previous.reset();
          CollectReaderReleasePreheaders(child, preheaders);
        }
      }
    } else if (const auto branch = As<IfStmt>(statement)) {
      CollectReaderReleasePreheaders(branch->then_body_->stmts_, preheaders);
      if (branch->HasElse()) CollectReaderReleasePreheaders(branch->else_body_->stmts_, preheaders);
    } else if (const auto loop = As<ForStmt>(statement)) {
      CollectReaderReleasePreheaders(loop->body_->stmts_, preheaders);
    } else if (const auto loop = As<WhileStmt>(statement)) {
      CollectReaderReleasePreheaders(loop->body_->stmts_, preheaders);
    }
  }

  std::optional<size_t> LocalReleaseRepair(const ForStmtPtr& loop, size_t preheader, size_t head,
                                           PipeType source, PipeType destination,
                                           const std::vector<std::pair<size_t, bool>>& body) const {
    const auto eligible_cut = [&](const ConservativeSyncSite& site) {
      if (!site.buffer_operation || site.post_destination) return false;
      const auto& native = site.buffer_operation->Implementation();
      return native.Claims().empty() && native.ImplicitEffects().empty();
    };
    const auto& incoming = sites[preheader];
    if (!trip_prover_.IsPositiveTrip(loop.get()) || incoming.pipe != source || !incoming.buffer_operation ||
        incoming.post_destination)
      return std::nullopt;
    // The local repair is after the macro. An already issued source/S
    // protocol keeps its literal commands and reserved IDs; the new same-pipe
    // barrier cannot consume or republish any of them.
    for (const auto& claim : incoming.buffer_operation->Implementation().Claims()) {
      const auto& pool = claim.pool;
      if (pool.kind != pypto::sync::ResourceKind::PipelineEvent ||
          (pool.src != source && pool.src != PipeType::S) || (pool.dst != source && pool.dst != PipeType::S))
        return std::nullopt;
    }
    // The old head sent this source prefix to the initial destination
    // payloads and their first acquire relayed it back. A preheader barrier
    // can preserve the second leg when there are no other source observers
    // between it and that original consumer.
    for (const auto& [index, guarded] : body) {
      if (guarded) return std::nullopt;
      const auto& site = sites[index];
      if (site.pipe == source) {
        return std::binary_search(site.source_pipes.begin(), site.source_pipes.end(), destination)
                   ? std::make_optional(preheader)
                   : std::nullopt;
      }
      if (site.pipe != destination || !eligible_cut(site) ||
          (index != head && std::binary_search(site.source_pipes.begin(), site.source_pipes.end(), source))) {
        return std::nullopt;
      }
    }
    return std::nullopt;
  }

  void TryFanoutReaderReleases() {
    constexpr size_t kMaxLeafLoopReplaySites = 512;
    if (imported_ || !enable_loop_prefixes_ || !children.empty() ||
        std::any_of(sites.begin(), sites.end(), [](const auto& site) {
          return !site.buffer_operation || site.precise_capture || site.guarded_capture ||
                 !site.guarded_services.empty();
        }))
      return;
    const auto has_capture = [](const auto& site) {
      return site.loop_entry && !site.loop_entry->captures.empty();
    };
    // The only earlier alternate admitted is the existing parent capture.
    // It must be eliminated by a proved entry omission before publication.
    if (consumer_prefix_sites &&
        std::none_of(consumer_prefix_sites->begin(), consumer_prefix_sites->end(), has_capture))
      return;

    struct Release {
      size_t producer, consumer;
      std::optional<size_t> local_repair;
    };
    LoopEntryPhases phases{{}, std::vector<std::optional<size_t>>(sites.size()), {}};
    std::vector<Release> releases;
    std::map<const ForStmt*, size_t> preheaders;
    CollectReaderReleasePreheaders(function_->body_, preheaders);
    size_t replayed_entries = 0;
    VisitLeafLoops(function_->body_, [&](const ForStmtPtr& loop) {
      std::vector<std::pair<size_t, bool>> body;
      CollectLoopEntrySites(loop->body_->stmts_, false, body);
      if (body.size() > kMaxLeafLoopReplaySites) return;
      if (body.empty() || body.front().second) return;
      const auto head = body.front().first;
      auto release = CanDistinguishLoopEntry(loop)
                         ? NominateProducerPrefix(loop, head, body.back().first + 1, true, true)
                         : std::nullopt;
      if (release &&
          (sites[release->producer].post_destination || !NativeQueuesAreIndependent(sites[head].pipe))) {
        release.reset();
      }
      if (release) {
        const auto preheader = preheaders.find(loop.get());
        const auto repair = preheader == preheaders.end()
                                ? std::nullopt
                                : LocalReleaseRepair(loop, preheader->second, head,
                                                     sites[release->producer].pipe, sites[head].pipe, body);
        releases.push_back({release->producer, head, repair});
      }
      const auto& entry = sites[head].loop_entry;
      const bool selected_entry = entry && entry->loop == loop;
      if (selected_entry) ++replayed_entries;
      if (selected_entry || release) {
        phases.heads.emplace(loop, LoopEntryPhases::Head{head, 0});
        SaveLoopEntryPhase(body, phases);
      }
    });
    if (releases.empty() || replayed_entries != static_cast<size_t>(std::count_if(
                                                    sites.begin(), sites.end(), [](const auto& site) {
                                                      return site.loop_entry.has_value();
                                                    }))) {
      return;
    }
    auto baseline = sites;
    auto proposed = baseline;
    AppendFirstVisitSites(phases);
    ApplyReplayLoopEntries(phases);
    std::vector<CfgVertex> cfg{{CfgVertex::Kind::Nop, 0, {}, {}}};
    BuildSubCfg(function_->body_, 0, cfg, &phases);
    std::vector<size_t> rpo, positions;
    ComputeRpo(cfg, 0, rpo, positions);
    DebtReplayBudget budget;
    std::set<std::pair<PipeType, PipeType>> delivered;
    for (const auto& release : releases) {
      if (!budget.remaining) break;
      const auto producer = release.producer, consumer = release.consumer;
      const auto first_producer = *phases.first_sites[producer],
                 first_consumer = *phases.first_sites[consumer];
      const auto source = sites[producer].pipe, destination = sites[consumer].pipe;
      if (!DestinationIdleUntilDelivery(cfg, producer, first_producer, source, destination)) continue;
      const auto steady_services = sites[consumer].source_pipes;
      const auto first_services = sites[first_consumer].source_pipes;
      sites[producer].post_destination = sites[first_producer].post_destination = destination;
      SetEntryService(sites[consumer].source_pipes, source, false);
      SetEntryService(sites[first_consumer].source_pipes, source, false);
      bool proven = CoversFixedDebts(cfg, rpo, positions, &budget);
      if (!proven && release.local_repair && budget.remaining &&
          !sites[*release.local_repair].post_destination) {
        sites[*release.local_repair].post_destination = source;
        proven = CoversFixedDebts(cfg, rpo, positions, &budget);
        if (proven) {
          proposed[*release.local_repair].post_destination = source;
        } else {
          sites[*release.local_repair].post_destination.reset();
        }
      }
      if (!proven) {
        sites[producer].post_destination.reset();
        sites[first_producer].post_destination.reset();
        sites[consumer].source_pipes = steady_services;
        sites[first_consumer].source_pipes = first_services;
        continue;
      }
      proposed[producer].post_destination = destination;
      SetEntryService(proposed[consumer].source_pipes, source, false);
      delivered.emplace(source, destination);
    }
    // A sibling loop's entry-only pair may now be redundant. Check the exact
    // first visit, including bypasses of other loops and earlier chosen posts.
    for (const auto& [loop, head] : phases.heads) {
      auto& entry = proposed[head.site].loop_entry;
      if (!entry) continue;
      const auto sources = entry->entry_only;
      const auto first = *phases.first_sites[head.site];
      for (const auto source : sources) {
        if (!budget.remaining || !delivered.count({source, sites[head.site].pipe})) continue;
        const auto initial = sites[first].source_pipes;
        SetEntryService(sites[first].source_pipes, source, false);
        if (CoversFixedDebts(cfg, rpo, positions, &budget)) {
          SetEntryService(proposed[head.site].source_pipes, source, false);
          SetEntryService(entry->entry_only, source, false);
          entry->captures.erase(source);
        } else {
          sites[first].source_pipes = initial;
        }
      }
      if (entry->entry_only.empty() && entry->backedge_only.empty() && entry->empty_entry_sources.empty()) {
        entry.reset();
      }
    }
    const bool covers_existing_captures = !consumer_prefix_sites || [&]() {
      for (size_t index = 0; index < proposed.size(); ++index) {
        const auto& existing = (*consumer_prefix_sites)[index].loop_entry;
        if (!existing) continue;
        for (const auto& [source, cut] : existing->captures) {
          if (std::binary_search(proposed[index].source_pipes.begin(), proposed[index].source_pipes.end(),
                                 source))
            return false;
        }
      }
      return true;
    }();
    const bool matches_replay = std::all_of(proposed.begin(), proposed.end(), [&](const auto& site) {
      const size_t index = &site - proposed.data();
      auto steady = site.source_pipes;
      auto first = steady;
      if (site.loop_entry) {
        for (const auto source : site.loop_entry->entry_only) SetEntryService(steady, source, false);
        for (const auto source : site.loop_entry->backedge_only) SetEntryService(first, source, false);
      }
      if (sites[index].source_pipes != steady || sites[index].post_destination != site.post_destination) {
        return false;
      }
      const auto copy = phases.first_sites[index];
      return !copy ||
             (sites[*copy].source_pipes == first && sites[*copy].post_destination == site.post_destination);
    });
    sites = std::move(baseline);
    site_effect_fibers_.resize(sites.size());
    site_refresh_fibers_.resize(sites.size());
    cost.certificate_visits += budget.visits;
    if (!delivered.empty() && covers_existing_captures && matches_replay) {
      consumer_prefix_sites = std::move(proposed);
    }
  }

  struct OverwriteLoopPipes {
    PipeMask issued = 0;
    PipeMask reader_services = 0;
    bool has_split = false;

    void Include(const OverwriteLoopPipes& other) {
      issued |= other.issued;
      reader_services |= other.reader_services;
      has_split |= other.has_split;
    }
  };

  OverwriteLoopPipes CollectOverwriteLoops(const StmtPtr& stmt, const std::vector<PipeMask>& readers,
                                           OverwritePhases& phases) const {
    if (const auto site = site_index_.find(stmt.get()); site != site_index_.end()) {
      return {PipeToMask(sites[site->second].pipe), readers[site->second]};
    }
    OverwriteLoopPipes result;
    if (const auto seq = As<SeqStmts>(stmt)) {
      for (const auto& child : seq->stmts_) {
        result.Include(CollectOverwriteLoops(child, readers, phases));
      }
    } else if (const auto branch = As<IfStmt>(stmt)) {
      result.Include(CollectOverwriteLoops(branch->then_body_->stmts_, readers, phases));
      if (branch->HasElse()) {
        result.Include(CollectOverwriteLoops(branch->else_body_->stmts_, readers, phases));
      }
    } else if (const auto loop = As<ForStmt>(stmt)) {
      result = CollectOverwriteLoops(loop->body_->stmts_, readers, phases);
      // Enclosing loops can supply the reader for a nested overwrite.
      // Distinguish their entry too, before the reader has ever executed.
      const auto incoming = result.reader_services & ~result.issued;
      const bool benefits_from_split = incoming != 0 || result.has_split;
      if (benefits_from_split && CanDistinguishLoopEntry(loop)) {
        phases.loops.emplace(loop.get(), incoming);
        result.has_split = true;
      }
    } else if (const auto loop = As<WhileStmt>(stmt)) {
      result = CollectOverwriteLoops(loop->body_->stmts_, readers, phases);
    }
    return result;
  }

  std::vector<PipeMask> FindIncomingReaderServices(const std::vector<CfgVertex>& cfg,
                                                   const std::vector<LiveStorageState>& live_in) {
    std::vector<PipeMask> readers(sites.size());
    for (size_t v = 0; v < cfg.size(); ++v) {
      if (cfg[v].kind != CfgVertex::Kind::Site) {
        continue;
      }
      const auto index = cfg[v].index;
      const auto& site = sites[index];
      if (site.pipe == PipeType::S || site.source_pipes.empty()) {
        continue;
      }
      PipeMask eligible = 0;
      for (const auto source : site.source_pipes) {
        eligible |= PipeToMask(source);
      }
      eligible &= ~(PipeToMask(site.pipe) | PipeToMask(PipeType::S));
      for (const auto& effect : site_effect_fibers_[index]) {
        if (!effect.write) {
          continue;
        }
        for (const auto reader : live_in[v].QueryConflicts(effect, cost, /*readers_only=*/true)) {
          readers[index] |= eligible & PipeToMask(reader);
        }
      }
    }
    return readers;
  }

  // The phase CFG describes the original primitive occurrences. Existing
  // entry services are guaranteed only in the represented phase; in an
  // unsplit loop we omit them from the proof and keep their emitted form.
  void ApplyExistingEntryServices(const OverwritePhases& phases, std::vector<CfgVertex>& cfg) const {
    for (size_t i = 0; i < sites.size(); ++i) {
      const auto& entry = sites[i].loop_entry;
      if (!entry) {
        continue;
      }
      for (const auto& [vertex, visits] : phases.occurrences[i]) {
        const auto visit = std::find_if(visits.begin(), visits.end(),
                                        [&](const auto& v) { return v.first == entry->loop.get(); });
        const bool has_phase = visit != visits.end();
        if (!has_phase || !visit->second) {
          for (const auto source : entry->entry_only) {
            cfg[vertex].withheld_services |= PipeToMask(source);
          }
        }
        if (!has_phase || visit->second) {
          for (const auto source : entry->backedge_only) {
            cfg[vertex].withheld_services |= PipeToMask(source);
          }
        }
      }
    }
  }

  struct OverwriteRelease {
    size_t site;
    PipeType source;
    ExprPtr guard;  // Null if every represented occurrence can omit the pair.
  };

  std::optional<OverwriteRelease> PlanOverwriteRelease(size_t index, PipeType source,
                                                       const OverwritePhases& phases,
                                                       const std::vector<DebtState>& incoming,
                                                       std::vector<CfgVertex>& cfg) const {
    const auto& site = sites[index];
    const auto& occurrences = phases.occurrences[index];
    if (occurrences.empty()) {
      return std::nullopt;
    }
    const auto& visits = occurrences.front().visits;
    const auto source_mask = PipeToMask(source);
    const bool incoming_source = std::any_of(visits.begin(), visits.end(), [&](const auto& visit) {
      return (phases.loops.at(visit.first) & source_mask) != 0;
    });
    if (!incoming_source) {
      return std::nullopt;
    }
    const auto needs_service = [&](size_t vertex) {
      return !incoming[vertex].CoversConflicts(source, site.pipe, site_effect_fibers_[index]);
    };
    // Retain only phase tests shared by every occurrence with pending debt.
    // The conservative merge within an occurrence keeps any debt that reaches
    // it through a skipped overwrite or from a newly issued reader.
    std::vector<OverwritePhases::Visit> guard_visits;
    bool needed = false;
    for (const auto& occurrence : occurrences) {
      const auto& visits = occurrence.visits;
      if (!needs_service(occurrence.vertex)) {
        continue;
      }
      if (!needed) {
        guard_visits = visits;
        needed = true;
        continue;
      }
      guard_visits.erase(std::remove_if(guard_visits.begin(), guard_visits.end(),
                                        [&](const auto& visit) {
                                          return std::find(visits.begin(), visits.end(), visit) ==
                                                 visits.end();
                                        }),
                         guard_visits.end());
    }
    // A visit shared by every occurrence is already enforced by the
    // surrounding control, so it need not appear in the emitted predicate.
    guard_visits.erase(std::remove_if(guard_visits.begin(), guard_visits.end(),
                                      [&](const auto& guard) {
                                        return std::all_of(occurrences.begin(), occurrences.end(),
                                                           [&](const auto& occurrence) {
                                                             const auto& visits = occurrence.visits;
                                                             return std::find(visits.begin(), visits.end(),
                                                                              guard) != visits.end();
                                                           });
                                      }),
                       guard_visits.end());
    const auto enabled = [&](const auto& visits) {
      return needed && std::all_of(guard_visits.begin(), guard_visits.end(), [&](const auto& guard) {
               return std::find(visits.begin(), visits.end(), guard) != visits.end();
             });
    };
    bool changed = false;
    for (const auto& [vertex, visits] : occurrences) {
      if (!enabled(visits)) {
        cfg[vertex].withheld_services |= PipeToMask(source);
        changed = true;
      }
    }
    if (!changed) {
      return std::nullopt;
    }
    ExprPtr guard;
    if (needed) {
      for (const auto& [loop, first] : guard_visits) {
        auto test = first ? MakeEq(loop->loop_var_, loop->start_, site.cut->span_)
                          : MakeNe(loop->loop_var_, loop->start_, site.cut->span_);
        guard = guard ? MakeAnd(guard, std::move(test), site.cut->span_) : std::move(test);
      }
    }
    return OverwriteRelease{index, source, guard};
  }

  void TryFirstOverwriteRelease(const std::vector<CfgVertex>& original,
                                const std::vector<LiveStorageState>& live_in) {
    // Producer-side moves and retained children require their own occurrence
    // contracts. This refinement deletes only adjacent primitive services.
    constexpr size_t kMaxOriginalVertices = 1024;
    const bool has_external_captures = !children.empty() || !earlier_deliveries_.empty();
    const bool exceeds_graph_budget = original.size() > kMaxOriginalVertices;
    if (has_external_captures || exceeds_graph_budget) {
      return;
    }
    const bool has_moved_capture = std::any_of(sites.begin(), sites.end(), [](const auto& site) {
      return site.post_destination || site.precise_capture || site.guarded_capture;
    });
    if (has_moved_capture) {
      return;
    }
    auto readers = FindIncomingReaderServices(original, live_in);
    OverwritePhases phases;
    CollectOverwriteLoops(function_->body_, readers, phases);
    const bool can_replay = !phases.loops.empty() && NativeQueuesAreIndependent();
    if (!can_replay) {
      return;
    }

    // At most eight occurrences per static site, irrespective of trip count.
    // Fibers keep their original loop identities and advance on both backedges.
    phases.occurrences.resize(sites.size());
    std::vector<CfgVertex> cfg{{CfgVertex::Kind::Nop, 0, {}, {}}};
    BuildSubCfg(function_->body_, 0, cfg, nullptr, false, &phases);
    ApplyExistingEntryServices(phases, cfg);
    std::vector<size_t> rpo, positions;
    ComputeRpo(cfg, 0, rpo, positions);
    std::vector<DebtState> incoming, outgoing;
    std::vector<bool> visited;
    DebtReplayBudget budget;
    if (!SolveDebtFixedPoint(/*use_selected=*/true, cfg, rpo, positions, incoming, outgoing, visited,
                             &budget)) {
      cost.certificate_visits += budget.visits;
      return;
    }
    // The candidate scan reads only incoming debt. Release the baseline
    // output maps before allocating the certification replay.
    outgoing.clear();

    std::vector<OverwriteRelease> releases;
    for (size_t i = 0; i < sites.size(); ++i) {
      const auto& site = sites[i];
      for (const auto source : site.source_pipes) {
        const auto source_mask = PipeToMask(source);
        const auto reader = readers[i] & source_mask;
        if (reader == 0) {
          continue;
        }
        if (site.loop_entry) {
          const auto& phase = *site.loop_entry;
          const bool entry_only =
              std::binary_search(phase.entry_only.begin(), phase.entry_only.end(), source);
          if (entry_only ||
              std::binary_search(phase.backedge_only.begin(), phase.backedge_only.end(), source)) {
            continue;
          }
        }
        if (auto release = PlanOverwriteRelease(i, source, phases, incoming, cfg)) {
          releases.push_back(std::move(*release));
        }
      }
    }
    // Several pairs can each look redundant under the original schedule and
    // jointly carry a later relay. Certify the exact emitted subset together.
    incoming.clear();
    const bool covered = !releases.empty() && CoversFixedDebts(cfg, rpo, positions, &budget);
    cost.certificate_visits += budget.visits;
    if (!covered) {
      return;
    }
    for (auto& release : releases) {
      auto& site = sites[release.site];
      if (release.guard) {
        site.guarded_services.push_back({release.source, std::move(release.guard)});
      } else {
        const auto removed =
            std::lower_bound(site.source_pipes.begin(), site.source_pipes.end(), release.source);
        site.source_pipes.erase(removed);
        --cost.services;
        ++cost.suppressed_services;
        ++cost.certificate_omissions;
      }
    }
  }

  // A service on one visit can cover readers of both physical slots.
  // Nominate from placed byte evidence, then prove the weaker deliveries
  // at every original issue, including joins, loop entry and exit relays.
  void TryAlternatingSlotRelease(const std::vector<CfgVertex>& original,
                                 const std::vector<LiveStorageState>& live_in) {
    if (imported_ || !children.empty() || !earlier_deliveries_.empty() || original.size() > 1024) return;
    std::map<const ForStmt*, std::vector<size_t>> candidates;
    std::vector<const ForStmt*> frames;
    for (size_t i = 0; i < sites.size(); ++i) {
      const auto& site = sites[i];
      if (site.post_destination || site.precise_capture || site.guarded_capture) return;
      if (site.loop_entry || !site.guarded_services.empty()) continue;
      for (const auto& effect : site.local_crossing_effects) {
        if (!effect.write || !effect.slot || effect.slot->modulus != 2 || effect.slot->coeff % 2 == 0)
          continue;
        auto frame = effect.slot->frame;
        const auto loop = LiteralIndexLoop::From(frame, std::numeric_limits<int64_t>::max());
        if (!loop || loop->step != 1 || loop->count < 2 || loop->start < 0 ||
            frame->hardware_loop_policy_ != HardwareLoopPolicy::Auto)
          continue;
        auto [it, added] = candidates.try_emplace(frame);
        if (added) frames.push_back(frame);
        if (it->second.empty() || it->second.back() != i) it->second.push_back(i);
      }
    }
    if (frames.empty() || !NativeQueuesAreIndependent()) return;
    const auto readers = FindIncomingReaderServices(original, live_in);
    DebtReplayBudget budget;
    for (auto frame : frames) {
      if (!budget.remaining) break;
      const auto& writers = candidates.at(frame);
      if (std::none_of(writers.begin(), writers.end(), [&](size_t i) { return readers[i]; })) continue;
      OverwritePhases phases;
      CollectOverwriteLoops(function_->body_, readers, phases);
      phases.alternating_loop = frame;
      phases.occurrences.resize(sites.size());
      phases.odd_vertices.resize(sites.size());
      std::vector<CfgVertex> cfg{{CfgVertex::Kind::Nop, 0, {}, {}}};
      BuildSubCfg(function_->body_, 0, cfg, nullptr, false, &phases);
      ApplyExistingEntryServices(phases, cfg);
      // Earlier conditional services are not guaranteed on this partition.
      for (size_t i = 0; i < sites.size(); ++i)
        for (const auto& service : sites[i].guarded_services)
          for (const auto& occurrence : phases.occurrences[i])
            cfg[occurrence.vertex].withheld_services |= PipeToMask(service.source);
      std::vector<size_t> rpo, positions;
      ComputeRpo(cfg, 0, rpo, positions);
      for (auto i : writers) {
        auto& site = sites[i];
        if (!site.guarded_services.empty() || phases.odd_vertices[i].empty() ||
            !std::all_of(phases.occurrences[i].begin(), phases.occurrences[i].end(),
                         [&](const auto& occurrence) {
                           return std::any_of(occurrence.visits.begin(), occurrence.visits.end(),
                                              [&](const auto& visit) { return visit.first == frame; });
                         }))
          continue;
        for (auto source : site.source_pipes) {
          if (!(readers[i] & PipeToMask(source)) || !budget.remaining) continue;
          auto bit = PipeToMask(source);
          for (auto vertex : phases.odd_vertices[i]) cfg[vertex].withheld_services |= bit;
          if (CoversFixedDebts(cfg, rpo, positions, &budget)) {
            const auto& span = site.cut->span_;
            auto parity = std::make_shared<FloorMod>(frame->loop_var_,
                                                     std::make_shared<ConstInt>(2, DataType::INDEX, span),
                                                     DataType::INDEX, span);
            site.guarded_services.push_back(
                {source, MakeEq(parity,
                                std::make_shared<ConstInt>(As<ConstInt>(frame->start_)->value_ % 2,
                                                           DataType::INDEX, span),
                                span)});
          } else {
            for (auto vertex : phases.odd_vertices[i]) cfg[vertex].withheld_services &= ~bit;
          }
        }
      }
    }
    cost.certificate_visits += budget.visits;
  }

  void TryLoopEntrySplit(bool precise_captures = false) {
    if (!children.empty() || sites.empty()) {
      return;
    }
    // Producer-side captures have an independent proof and are never replayed
    // here. In particular the phase split does not delay a previously moved edge.
    const auto has_capture = [](const auto& site) { return site.post_destination.has_value(); };
    if (std::any_of(sites.begin(), sites.end(), has_capture)) {
      return;
    }

    const auto top_level = FindSingleTopLevelLoop();
    const size_t original_count = sites.size();
    LoopEntryPhases phases{{}, std::vector<std::optional<size_t>>(original_count), {}};
    VisitLeafLoops(function_->body_,
                   [&](const ForStmtPtr& loop) { AddLoopEntryPhase(loop, top_level, phases); });
    if (phases.heads.empty()) {
      return;
    }

    auto baseline_sites = sites;
    const auto baseline_cost = cost;
    AppendFirstVisitSites(phases);
    cost = {};
    std::vector<CfgVertex> cfg{{CfgVertex::Kind::Nop, 0, {}, {}}};
    BuildSubCfg(function_->body_, 0, cfg, &phases);
    std::vector<size_t> rpo, rpo_pos;
    ComputeRpo(cfg, 0, rpo, rpo_pos);
    std::vector<LiveStorageState> live_in, live_out;
    SolveLiveStorage(cfg, rpo, rpo_pos, 0, live_in, live_out);
    ExtractSourcePipeServices(cfg, rpo, live_in, live_out);
    SelectAndCertifyDebts(cfg, rpo, rpo_pos, 0);

    const auto subset = [](const auto& a, const auto& b) {
      return std::includes(b.begin(), b.end(), a.begin(), a.end());
    };
    // The replay certifies all phases together. Retaining original services
    // at any unmodified cut must cover the replay on every visit to that cut.
    bool accepted = true;
    for (size_t i = 0; accepted && i < original_count; ++i) {
      const auto& original = baseline_sites[i].source_pipes;
      accepted =
          subset(sites[i].source_pipes, original) &&
          (!phases.first_sites[i] || subset(sites[phases.first_sites[i].value()].source_pipes, original));
    }
    if (precise_captures) {
      for (const auto& [entry, capture] : first_prefix_deliveries_) {
        const auto& incoming = sites[entry].source_pipes;
        accepted &= !std::binary_search(incoming.begin(), incoming.end(), sites[capture.record_site].pipe);
      }
    }
    const auto replay_cost = cost;
    cost = baseline_cost;
    cost.dataflow_visits += replay_cost.dataflow_visits;
    cost.certificate_visits += replay_cost.certificate_visits;
    cost.conflict_queries += replay_cost.conflict_queries;
    cost.control_snapshot_facts += replay_cost.control_snapshot_facts;
    cost.control_merge_facts += replay_cost.control_merge_facts;
    if (accepted) {
      for (const auto& [loop, head] : phases.heads) {
        if (precise_captures) {
          const auto& capture = first_prefix_deliveries_.at(phases.first_sites[head.site].value());
          InstallFirstPrefixCapture(loop, capture, baseline_sites);
        } else {
          InstallLoopEntrySplit(loop, head, loop == top_level, phases, baseline_sites);
        }
      }
    }
    first_prefix_deliveries_.clear();
    sites = std::move(baseline_sites);
    site_effect_fibers_.resize(original_count);
    site_refresh_fibers_.resize(original_count);
  }

  void InstallFirstPrefixCapture(const ForStmtPtr& loop, const FirstPrefixCapture& capture,
                                 std::vector<ConservativeSyncSite>& original) {
    auto& record = original[capture.record_site];
    auto& receiver = original[capture.wait_site];
    record.guarded_capture = ConservativeGuardedCapture{capture.condition, receiver.pipe};
    // Retain the original service on all later trips, even when the current
    // analysis finds that only some of those trips require fresh completion.
    receiver.loop_entry = ConservativeLoopEntryServices{loop, false, {}, {record.pipe}, {}};
    ++cost.services;
    ++cost.additional_phase_services;
  }

  void InstallLoopEntrySplit(const ForStmtPtr& loop, const LoopEntryPhases::Head& head, bool top_level,
                             const LoopEntryPhases& phases,
                             std::vector<ConservativeSyncSite>& baseline_sites) {
    const auto& entry = sites[phases.first_sites[head.site].value()].source_pipes;
    const auto& backedge = sites[head.site].source_pipes;
    auto& baseline = baseline_sites[head.site];
    const bool guard_nonempty = !trip_prover_.IsPositiveTrip(loop.get());
    std::vector<PipeType> entry_only;
    std::set_difference(entry.begin(), entry.end(), backedge.begin(), backedge.end(),
                        std::back_inserter(entry_only));
    if (!top_level) {
      // Preserve the regular services at their unconditional cuts. A
      // first-visit guard can hide a relay that closes physical event reuse.
      entry_only.erase(
          std::remove_if(entry_only.begin(), entry_only.end(),
                         [&](PipeType pipe) { return (head.body_pipes & PipeToMask(pipe)) != 0; }),
          entry_only.end());
      if (!entry_only.empty()) {
        baseline.loop_entry =
            ConservativeLoopEntryServices{loop, guard_nonempty, std::move(entry_only), {}, {}};
      }
      return;
    }
    if (entry_only.empty() || backedge.size() >= baseline.source_pipes.size()) {
      return;
    }

    std::vector<PipeType> selected, backedge_only;
    std::set_union(entry.begin(), entry.end(), backedge.begin(), backedge.end(),
                   std::back_inserter(selected));
    std::set_difference(backedge.begin(), backedge.end(), entry.begin(), entry.end(),
                        std::back_inserter(backedge_only));

    const auto occupied_entry = EntryPrefixPipes(baseline_sites, head.site, entry);
    std::vector<PipeType> empty_entry;
    const auto captures_empty_prefix = [&](PipeType source) {
      return (occupied_entry & PipeToMask(source)) == 0;
    };
    std::copy_if(backedge_only.begin(), backedge_only.end(), std::back_inserter(empty_entry),
                 captures_empty_prefix);
    // This initial consuming pair cannot order any earlier payload. Keeping
    // its original static cut on all visits can close the loop's ID reuse
    // proof without synthesizing a reverse acknowledgment.
    backedge_only.erase(std::remove_if(backedge_only.begin(), backedge_only.end(), captures_empty_prefix),
                        backedge_only.end());

    const auto removed = baseline.source_pipes.size() - selected.size();
    cost.services -= removed;
    cost.suppressed_services += removed;
    cost.certificate_omissions += removed;
    baseline.source_pipes = std::move(selected);
    baseline.loop_entry = ConservativeLoopEntryServices{loop, guard_nonempty, std::move(entry_only),
                                                        std::move(backedge_only), std::move(empty_entry)};
  }

  struct EntryCaptureCandidate {
    size_t head;
    PipeType source;
    std::vector<size_t> suffix;
  };

  bool CanCrossForEntryCapture(const ConservativeSyncSite& site) const {
    if (!site.buffer_operation || site.pipe == PipeType::S || site.loop_entry || site.post_destination ||
        !site.source_pipes.empty()) {
      return false;
    }
    const auto& native = site.buffer_operation->Implementation();
    return native.ImplicitEffects().empty() && native.Claims().empty();
  }

  // Nominate a bounded straight-line suffix in the immediate parent sequence.
  // A branch or another loop ends the suffix even when a control-flow edge
  // could join it to the next payload. Both legs must execute together.
  void CollectEntryCaptures(const StmtPtr& statement, const std::map<const ForStmt*, size_t>& entries,
                            std::vector<EntryCaptureCandidate>& candidates) const {
    if (const auto seq = As<SeqStmts>(statement)) {
      constexpr size_t kMaxDisplaced = 8;
      std::vector<size_t> suffix;
      for (const auto& child : transform_utils::FlattenToStmts(seq)) {
        if (const auto found = site_index_.find(child.get()); found != site_index_.end()) {
          const auto& site = sites[found->second];
          if (!CanCrossForEntryCapture(site)) {
            suffix.clear();
            continue;
          }
          if (!suffix.empty() && sites[suffix.back()].pipe != site.pipe) {
            suffix.clear();
          }
          if (suffix.size() == kMaxDisplaced) {
            suffix.erase(suffix.begin());
          }
          suffix.push_back(found->second);
          continue;
        }
        if (const auto loop = As<ForStmt>(child); loop && !suffix.empty()) {
          const auto entry = entries.find(loop.get());
          const auto source = sites[suffix.back()].pipe;
          if (entry != entries.end()) {
            const auto& phase = *sites[entry->second].loop_entry;
            if (!phase.guard_nonempty && source != sites[entry->second].pipe &&
                std::binary_search(phase.entry_only.begin(), phase.entry_only.end(), source)) {
              candidates.push_back({entry->second, source, suffix});
            }
          }
        }
        if (!PrefixMetadata(child)) {
          suffix.clear();
          CollectEntryCaptures(child, entries, candidates);
        }
      }
    } else if (const auto branch = As<IfStmt>(statement)) {
      CollectEntryCaptures(branch->then_body_->stmts_, entries, candidates);
      if (branch->HasElse()) {
        CollectEntryCaptures(branch->else_body_->stmts_, entries, candidates);
      }
    } else if (const auto loop = As<ForStmt>(statement)) {
      CollectEntryCaptures(loop->body_->stmts_, entries, candidates);
    } else if (const auto loop = As<WhileStmt>(statement)) {
      CollectEntryCaptures(loop->body_->stmts_, entries, candidates);
    }
  }

  LoopEntryPhases ReplaySelectedLoopEntries() {
    LoopEntryPhases phases{{}, std::vector<std::optional<size_t>>(sites.size()), {}};
    VisitLeafLoops(function_->body_, [&](const ForStmtPtr& loop) {
      std::vector<std::pair<size_t, bool>> body;
      CollectLoopEntrySites(loop->body_->stmts_, false, body);
      if (body.empty() || body.front().second) {
        return;
      }
      const auto head = body.front().first;
      const auto& phase = sites[head].loop_entry;
      if (phase && phase->loop == loop) {
        phases.heads.emplace(loop, LoopEntryPhases::Head{head, 0});
        SaveLoopEntryPhase(body, phases);
      }
    });
    return phases;
  }

  static void SetEntryService(std::vector<PipeType>& pipes, PipeType pipe, bool enabled) {
    const auto at = std::lower_bound(pipes.begin(), pipes.end(), pipe);
    if (enabled && (at == pipes.end() || *at != pipe)) {
      pipes.insert(at, pipe);
    } else if (!enabled && at != pipes.end() && *at == pipe) {
      pipes.erase(at);
    }
  }

  void ApplyReplayLoopEntries(const LoopEntryPhases& phases) {
    for (const auto& [loop, head] : phases.heads) {
      const auto& phase = sites[head.site].loop_entry;
      if (!phase) continue;
      auto& first = sites[*phases.first_sites[head.site]].source_pipes;
      auto& steady = sites[head.site].source_pipes;
      for (const auto source : phase->entry_only) {
        SetEntryService(first, source, true);
        SetEntryService(steady, source, false);
      }
      for (const auto source : phase->backedge_only) {
        SetEntryService(first, source, false);
        SetEntryService(steady, source, true);
      }
    }
  }

  bool TryEntryCaptureAt(const EntryCaptureCandidate& candidate, size_t first, size_t receiver,
                         const std::vector<CfgVertex>& cfg, const std::vector<size_t>& rpo,
                         const std::vector<size_t>& positions, DebtReplayBudget& budget,
                         std::vector<ConservativeSyncSite>& proposed) {
    // The first-visit node's predecessors must be exactly the nominated
    // parent suffix. This binds the capture to a particular loop occurrence,
    // not any earlier visit with the same static payload identity.
    auto vertex = receiver;
    std::vector<size_t> records;
    for (auto site = candidate.suffix.rbegin(); site != candidate.suffix.rend(); ++site) {
      const auto& preds = cfg[vertex].preds;
      if (preds.size() != 1 || cfg[preds.front()].kind != CfgVertex::Kind::Site ||
          cfg[preds.front()].index != *site || cfg[preds.front()].preds.size() != 1) {
        break;
      }
      vertex = preds.front();
      records.push_back(vertex);
    }
    while (!records.empty() && budget.remaining) {
      const auto record = cfg[records.back()].preds.front();
      DebtState excluded;
      for (const auto displaced : records) {
        excluded.AddEffects(site_effect_fibers_[cfg[displaced].index], scalar_serial_);
      }
      earlier_deliveries_.emplace(first, EarlierPrefixDelivery{candidate.source, std::move(excluded), {}});
      reader_record_vertices_.emplace(first, record);
      auto& affected = reader_record_dependents_[record];
      affected.push_back(receiver);
      if (CoversFixedDebts(cfg, rpo, positions, &budget)) {
        proposed[candidate.head].loop_entry->captures.emplace(candidate.source,
                                                              sites[cfg[records.back()].index].cut);
        return true;
      }
      affected.pop_back();
      reader_record_vertices_.erase(first);
      earlier_deliveries_.erase(first);
      records.pop_back();
    }
    return false;
  }

  void TryEarlierEntryCaptures() {
    // This alternate preserves all preselected services, including eager
    // completions. Imported captures and guarded overwrites need separate
    // occurrence bindings and do not enter this proof.
    constexpr size_t kMaxCaptureSites = 512;
    if (imported_ || consumer_prefix_sites || !children.empty() || sites.size() > kMaxCaptureSites ||
        std::any_of(sites.begin(), sites.end(), [](const auto& site) {
          return site.precise_capture || site.guarded_capture || !site.guarded_services.empty();
        })) {
      return;
    }
    const auto phase_count = std::count_if(sites.begin(), sites.end(),
                                           [](const auto& site) { return site.loop_entry.has_value(); });
    if (phase_count == 0) {
      return;
    }
    const auto phases = ReplaySelectedLoopEntries();
    if (phases.heads.size() != static_cast<size_t>(phase_count)) {
      return;
    }
    std::map<const ForStmt*, size_t> entries;
    for (const auto& [loop, head] : phases.heads) {
      entries.emplace(loop.get(), head.site);
    }
    std::vector<EntryCaptureCandidate> candidates;
    CollectEntryCaptures(function_->body_, entries, candidates);
    if (candidates.empty()) {
      return;
    }
    auto proposed = sites;
    const auto original_size = sites.size();
    AppendFirstVisitSites(phases);
    ApplyReplayLoopEntries(phases);
    std::vector<CfgVertex> cfg{{CfgVertex::Kind::Nop, 0, {}, {}}};
    BuildSubCfg(function_->body_, 0, cfg, &phases);
    std::vector<size_t> rpo, positions;
    ComputeRpo(cfg, 0, rpo, positions);
    std::map<size_t, size_t> first_vertices;
    std::set<size_t> ambiguous;
    for (const auto vertex : rpo) {
      const auto& node = cfg[vertex];
      if (node.kind == CfgVertex::Kind::Site && node.index >= original_size &&
          !first_vertices.emplace(node.index, vertex).second) {
        ambiguous.insert(node.index);
      }
    }
    DebtReplayBudget budget;
    bool changed = false;
    for (const auto& candidate : candidates) {
      if (!budget.remaining) {
        break;
      }
      const auto first = *phases.first_sites[candidate.head];
      const auto vertex = first_vertices.find(first);
      if (vertex != first_vertices.end() && !ambiguous.count(first)) {
        changed |= TryEntryCaptureAt(candidate, first, vertex->second, cfg, rpo, positions, budget, proposed);
      }
    }
    earlier_deliveries_.clear();
    reader_record_vertices_.clear();
    reader_record_dependents_.clear();
    sites.resize(original_size);
    site_effect_fibers_.resize(original_size);
    site_refresh_fibers_.resize(original_size);
    // Restore the unchanged baseline for the allocator's fallback.
    for (const auto& [loop, head] : phases.heads) {
      sites[head.site].source_pipes = proposed[head.site].source_pipes;
    }
    cost.certificate_visits += budget.visits;
    if (changed) {
      consumer_prefix_sites = std::move(proposed);
    }
  }

  void RefineStorage() {
    std::vector<std::vector<RawEffect>> raw(sites.size());
    // Bound the additional history keys and comparison work independently
    // of the number of distinct external transfers in the function.
    constexpr size_t kMaxGmFootprints = 32;
    std::map<GmTransferFootprint, std::shared_ptr<const GmTransferFootprint>> gm_footprints;
    bool refine_gm = true;
    const bool use_gm_roots = disjoint_gm_ || !caller_gm_domains_.empty();
    for (size_t site = 0; site < sites.size(); ++site) {
      auto& crossing = sites[site].local_crossing_effects;
      crossing.clear();
      const auto append = [&](PipeType pipe, const ResolvedOperandFootprint& resolved) {
        if (resolved.space != MemorySpace::DDR) {
          const auto& slot = resolved.slot_fiber;
          crossing.push_back(
              {resolved.space, pipe, resolved.read, resolved.write, resolved.byte_hull,
               resolved.definite_overwrite,
               slot.kind == IterationFiber::Kind::ModularSlot ? std::make_optional(slot) : std::nullopt});
        }
        const auto subtile = resolved.matrix_subtile
                                 ? std::make_shared<const MatrixSubtileFootprint>(*resolved.matrix_subtile)
                                 : nullptr;
        std::shared_ptr<const GmTransferFootprint> gm_transfer;
        if (refine_gm && resolved.gm_transfer) {
          auto [entry, inserted] = gm_footprints.try_emplace(*resolved.gm_transfer);
          refine_gm = gm_footprints.size() <= kMaxGmFootprints;
          if (refine_gm) {
            if (inserted) entry->second = std::make_shared<const GmTransferFootprint>(entry->first);
            gm_transfer = entry->second;
          }
        }
        if (resolved.read) {
          raw[site].push_back({resolved.space, pipe, false, resolved.byte_hull, resolved.gm_root, false,
                               resolved.vec_lattice, resolved.matrix_box, resolved.HistoryFiber(), subtile,
                               gm_transfer});
        }
        if (resolved.write) {
          const bool refresh =
              enable_refresh_kill_ && resolved.DefinitelyOverwritesWindow(resolved.byte_hull);
          raw[site].push_back({resolved.space, pipe, true, resolved.byte_hull, resolved.gm_root, refresh,
                               resolved.vec_lattice, resolved.matrix_box, resolved.HistoryFiber(), subtile,
                               gm_transfer});
        }
      };
      if (imported_) {
        const auto& cut = imported_->calls.at(sites[site].operation.get());
        for (const auto& effect : cut.effects) {
          auto resolved = effect.footprint;
          if (effect.gm_formal && !imported_->gm_domains.empty()) {
            resolved.gm_root = imported_->gm_domains.at(*effect.gm_formal);
          }
          append(*cut.pipe, resolved);
        }
        continue;
      }
      const auto& operation = *sites[site].buffer_operation;
      const auto& call = operation.Operation();
      const auto pipe = operation.Implementation().Pipe();
      for (auto& access :
           resolver_.ResolvePayload(sites[site].cut.get(), operation, use_gm_roots, aligned_offset_)) {
        auto& resolved = access.footprint;
        if (access.argument && resolved.space != MemorySpace::DDR) ++cost.enclosure_lookups;
        if (access.argument && resolved.space == MemorySpace::DDR && use_gm_roots && !resolved.gm_root) {
          const auto& operand = call->args_[*access.argument];
          if (const auto found = gm_roots_.find(operand.get()); found != gm_roots_.end()) {
            resolved.gm_root = found->second;
          }
        }
        if (resolved.space == MemorySpace::DDR && !caller_gm_domains_.empty()) {
          const auto group = caller_gm_domains_.find(resolved.gm_root.get());
          resolved.gm_root = group == caller_gm_domains_.end() ? nullptr : group->second;
        }
        append(pipe, resolved);
      }
    }
    StorageClasses classes(target_);
    classes.Build(raw, imported_ ? imported_->local_roots : resolver_.Roots());

    // A history group can expire old affine offsets only if all of its moving
    // accesses share an origin, unit, and coordinate mapping. The physical
    // overlap classes can merge incompatible matrix layouts or slot partitions.
    // Such a group uses wildcards, so an offset from one view cannot expire
    // accesses that still overlap bytes touched by another view.
    struct FiberGroup {
      bool valid = true;
      IterationFiber coordinates;
      int64_t min_b = std::numeric_limits<int64_t>::max();
      int64_t max_e = std::numeric_limits<int64_t>::min();
    };
    std::map<AffineDomainFrameKey, FiberGroup> groups;
    for (size_t site = 0; site < sites.size(); ++site) {
      for (size_t ei = 0; ei < raw[site].size(); ++ei) {
        const auto& effect = raw[site][ei];
        const size_t domain = classes.SingleDomain(site, ei);
        if (domain == 0 || effect.fiber.kind == IterationFiber::Kind::Wildcard || !effect.fiber.frame) {
          continue;
        }
        auto& g = groups[{effect.space, domain, effect.fiber.frame}];
        if (!g.valid) continue;
        if (g.coordinates.kind == IterationFiber::Kind::Wildcard) {
          g.coordinates = effect.fiber;
          g.valid = g.coordinates.coeff != 0 && g.coordinates.modulus <= kMaxModularFiberModulus;
        }
        g.valid = g.valid && g.coordinates.HasComparableCoordinates(effect.fiber);
        if (g.valid && g.coordinates.kind == IterationFiber::Kind::AffineSlice) {
          const __int128 end = __int128(effect.fiber.offset) + effect.fiber.extent;
          if (end > std::numeric_limits<int64_t>::max()) {
            g.valid = false;
          } else {
            g.min_b = std::min(g.min_b, effect.fiber.offset);
            g.max_e = std::max(g.max_e, static_cast<int64_t>(end));
          }
        }
      }
    }
    affine_domain_bounds_.clear();
    loops_with_fibers_.clear();
    for (auto& [key, g] : groups) {
      if (!g.valid) continue;
      if (g.coordinates.kind == IterationFiber::Kind::AffineSlice) {
        const auto coeff = g.coordinates.coeff;
        const __int128 abs_c = coeff > 0 ? coeff : -__int128(coeff);
        const __int128 span_elems = __int128(g.max_e) - 1 - g.min_b;
        const __int128 s_trips = span_elems < 0 ? 1 : (span_elems / abs_c + 1);
        if (s_trips > kMaxAffineFiberSpan) {
          g.valid = false;
          continue;
        }
        affine_domain_bounds_[key] = {g.min_b, g.max_e};
      }
      loops_with_fibers_.insert(std::get<2>(key));
    }

    site_effect_fibers_.assign(sites.size(), {});
    site_refresh_fibers_.assign(sites.size(), {});
    for (size_t site = 0; site < sites.size(); ++site) {
      auto& effects = sites[site].effects;
      effects.clear();
      std::set<std::pair<MemorySpace, size_t>> refreshed;
      std::set<std::tuple<MemorySpace, size_t, FiberKey>> refreshed_fibers;
      for (size_t ei = 0; ei < raw[site].size(); ++ei) {
        const auto& effect = raw[site][ei];
        const size_t single = classes.SingleDomain(site, ei);
        FiberKey fkey = FiberKey::Wildcard();
        if (refine_gm) {
          fkey.gm_transfer = effect.gm_transfer;
          if (fkey.gm_transfer && fkey.gm_transfer->row_stripe) {
            const auto& stripe = *fkey.gm_transfer->row_stripe;
            loops_with_fibers_.insert(stripe.outer);
            if (stripe.inner) loops_with_fibers_.insert(stripe.inner);
          }
        }
        if (single > 0 && effect.fiber.kind != IterationFiber::Kind::Wildcard && effect.fiber.frame) {
          const auto git = groups.find({effect.space, single, effect.fiber.frame});
          if (git != groups.end() && git->second.valid) {
            fkey = FiberKey::From(effect.fiber);
          }
        }
        for (const auto& access : classes.Domains(site, ei)) {
          const auto history = access.frame ? FiberKey::OnVisits(access.frame, access.visits) : fkey;
          if (access.frame) loops_with_fibers_.insert(access.frame);
          effects.emplace(effect.space, effect.pipe, effect.write, access.domain);
          site_effect_fibers_[site].push_back(
              {effect.space, effect.pipe, effect.write, access.domain, history});
        }
        if (effect.candidate_full_overwrite && classes.HasUniformGeometry(single)) {
          refreshed.emplace(effect.space, single);
          refreshed_fibers.emplace(effect.space, single, fkey);
        }
      }
      sites[site].refreshed_domains.assign(refreshed.begin(), refreshed.end());
      site_refresh_fibers_[site].assign(refreshed_fibers.begin(), refreshed_fibers.end());
    }
    domains = std::move(classes.domains);
    cost.storage_domains = domains.size();
  }

  void CollectChildEffects(const StmtPtr& statement, ConservativeAccessSet& out,
                           std::vector<OriginalChildSite>& child_sites,
                           const std::shared_ptr<const RegionGuard>& guard = {},
                           const ForStmt* frame = nullptr) const {
    if (!statement) return;
    if (const auto site = site_index_.find(statement.get()); site != site_index_.end()) {
      Union(out, sites[site->second].effects);
      child_sites.push_back({site->second, guard, frame});
    } else if (const auto sequence = As<SeqStmts>(statement)) {
      for (const auto& child : sequence->stmts_) CollectChildEffects(child, out, child_sites, guard, frame);
    } else if (const auto branch = As<IfStmt>(statement)) {
      const auto taken = std::make_shared<const RegionGuard>(RegionGuard{guard, branch->condition_, true});
      CollectChildEffects(branch->then_body_->stmts_, out, child_sites, taken, frame);
      if (branch->HasElse()) {
        const auto skipped = std::make_shared<const RegionGuard>(RegionGuard{guard, branch->condition_, false});
        CollectChildEffects(branch->else_body_->stmts_, out, child_sites, skipped, frame);
      }
    } else if (const auto loop = As<ForStmt>(statement)) {
      CollectChildEffects(loop->body_->stmts_, out, child_sites, guard, loop.get());
    } else if (const auto loop = As<WhileStmt>(statement)) {
      CollectChildEffects(loop->body_->stmts_, out, child_sites, guard, frame);
    }
  }

  void Bind(const VarPtr& variable) {
    CHECK_SPAN(ready_.insert(variable.get()).second, variable->span_)
        << "Conservative synchronization: a ready SSA definition is redefined";
    scopes_.back().push_back(variable.get());
    if (enable_precise_captures_) definition_order_.insert_or_assign(variable.get(), cost.statements);
  }
  void PopScope() {
    for (const auto* variable : scopes_.back()) ready_.erase(variable);
    scopes_.pop_back();
  }

  void Ready(const ExprPtr& expression) {
    cost.expression_visits += CheckSyncScalarReadiness(
        expression, [this](const VarPtr& variable) { return ready_.count(variable.get()) != 0; });
  }

  void Payload(const StmtPtr& cut, const CallPtr& call, const VarPtr& result) {
    CHECK_SPAN(call->attrs_.empty(), call->span_)
        << "Conservative synchronization: operation attributes require an execution contract";
    for (const auto& argument : call->args_) Ready(argument);
    if (imported_) {
      const auto found = imported_->calls.find(call.get());
      CHECK_SPAN(found != imported_->calls.end() && found->second.statement == cut.get(), call->span_)
          << "Conservative synchronization: missing original imported local cut";
      const auto& local = found->second;
      if (local.local_completion == ImportedLocalCut::LocalCompletion::Drain ||
          local.authored_prefix_delivery) {
        INTERNAL_CHECK(!local.pipe) << "Native completion must have a separate original command cut";
        native_completions_.emplace(cut.get(), &local);
      }
      if (local.pipe) {
        const auto inserted = site_index_.emplace(cut.get(), sites.size()).second;
        CHECK_SPAN(inserted, cut->span_)
            << "Conservative synchronization: shared statement identity has ambiguous insertion cuts";
        sites.push_back({cut,
                         call,
                         *local.pipe,
                         std::nullopt,
                         {},
                         {},
                         {},
                         {},
                         {},
                         std::nullopt,
                         std::nullopt,
                         std::nullopt,
                         std::nullopt});
        issue_order_.push_back(cost.statements);
        inside_child_.push_back(false);
      }
      if (result) Bind(result);
      return;
    }
    if (const auto& descriptor = import_.NonPayload(call)) {
      const auto behavior = descriptor->Result().behavior;
      CHECK_SPAN(static_cast<bool>(result) == (behavior != BufferResultBehavior::None), call->span_)
          << "Conservative synchronization: descriptor result must have an original SSA binding";
      if (result) {
        Bind(result);
        const auto& ownership = descriptor->Result();
        if (ownership.behavior == BufferResultBehavior::Alias && ownership.alias_arg) {
          const auto found = gm_roots_.find(call->args_[*ownership.alias_arg].get());
          if (found != gm_roots_.end()) gm_roots_.emplace(result.get(), found->second);
        }
      }
      return;
    }
    auto operation = import_.QualifyPayload(call, gm_partition_.CertifiesCachedRead(call));
    const bool ready_result = operation.Implementation().ProducesReadyScalar();
    CHECK_SPAN((!result && operation.Result().behavior == BufferResultBehavior::None) ||
                   (result && ready_result && operation.Result().behavior == BufferResultBehavior::Value),
               call->span_)
        << "Conservative synchronization: payload-produced scalar/handle readiness is unavailable";
    ConservativeAccessSet effects;
    for (size_t index = 0; index < operation.ArgumentEffects().size(); ++index) {
      const auto effect = operation.ArgumentEffects()[index].data;
      if (effect == BufferAccess::None) continue;
      const auto space = Space(call->args_[index]);
      const auto pipe = operation.Implementation().Pipe();
      if (effect == BufferAccess::Read || effect == BufferAccess::ReadWrite)
        effects.emplace(space, pipe, false, 0);
      if (effect == BufferAccess::Write || effect == BufferAccess::ReadWrite)
        effects.emplace(space, pipe, true, 0);
    }
    for (const auto& effect : operation.Implementation().ImplicitEffects()) {
      const auto pipe = operation.Implementation().Pipe();
      if (effect.data == BufferAccess::Read || effect.data == BufferAccess::ReadWrite)
        effects.emplace(effect.space, pipe, false, 0);
      if (effect.data == BufferAccess::Write || effect.data == BufferAccess::ReadWrite)
        effects.emplace(effect.space, pipe, true, 0);
    }
    CHECK_SPAN(!effects.empty(), call->span_)
        << "Conservative synchronization: command-only payload requires a protocol contract";
    const auto inserted = site_index_.emplace(cut.get(), sites.size()).second;
    CHECK_SPAN(inserted, cut->span_)
        << "Conservative synchronization: shared statement identity has ambiguous insertion cuts";
    sites.push_back({cut,
                     call,
                     operation.Implementation().Pipe(),
                     std::move(operation),
                     std::move(effects),
                     {},
                     {},
                     {},
                     {},
                     std::nullopt,
                     std::nullopt,
                     std::nullopt,
                     std::nullopt});
    inside_child_.push_back(native_child_depth_ != 0);
    // The ordinary service protects the scalar instruction's storage read.
    // Only its selected blocking native return then makes the original SSA
    // available to following addresses/control; it is never a pure query.
    if (ready_result) Bind(result);
  }

  End ReadRegion(const ControlFlowBodyPtr& body) {
    const auto end = Read(body->stmts_);
    for (const auto& value : body->yield_values_) Ready(value);
    return end;
  }

  End Read(const StmtPtr& statement) {
    if (child_index_.count(statement.get())) seen_children_.insert(statement.get());
    ++cost.statements;
    if (const auto seq = As<SeqStmts>(statement)) {
      End end;
      const auto wit = window_slices_by_seq_.find(seq.get());
      if (wit == window_slices_by_seq_.end() || wit->second.empty()) {
        for (const auto& child : seq->stmts_) {
          CHECK_SPAN(!end.returned, child->span_)
              << "Conservative synchronization: statements after a terminal cut are unavailable";
          end = Read(child);
        }
        return end;
      }
      const auto& slices = wit->second;
      size_t slice_idx = 0;
      for (size_t i = 0; i < seq->stmts_.size(); ++i) {
        CHECK_SPAN(!end.returned, seq->stmts_[i]->span_)
            << "Conservative synchronization: statements after a terminal cut are unavailable";
        const bool entering_slice = slice_idx < slices.size() && i == slices[slice_idx].begin;
        if (entering_slice) {
          CHECK(native_child_depth_ == 0)
              << "Conservative synchronization: retained child scopes must not overlap";
          seen_slice_children_.insert(slices[slice_idx].child_idx);
          ++native_child_depth_;
        }
        end = Read(seq->stmts_[i]);
        if (slice_idx < slices.size() && i + 1 == slices[slice_idx].end) {
          --native_child_depth_;
          ++slice_idx;
        }
      }
      return end;
    }
    if (const auto assignment = As<AssignStmt>(statement)) {
      ssa_defs_[assignment->var_.get()] = assignment->value_;
      if (const auto call = As<Call>(assignment->value_)) {
        Payload(statement, call, assignment->var_);
      } else {
        Ready(assignment->value_);
        Bind(assignment->var_);
        if (const auto found = gm_roots_.find(assignment->value_.get()); found != gm_roots_.end())
          gm_roots_.emplace(assignment->var_.get(), found->second);
      }
      return {};
    }
    if (const auto eval = As<EvalStmt>(statement)) {
      if (const auto call = As<Call>(eval->expr_))
        Payload(statement, call, nullptr);
      else
        Ready(eval->expr_);
      return {};
    }
    if (const auto branch = As<IfStmt>(statement)) {
      Ready(branch->condition_);
      ++control_depth_;
      scopes_.emplace_back();
      const auto then_end = ReadRegion(branch->then_body_);
      PopScope();
      End else_end;
      if (branch->HasElse()) {
        scopes_.emplace_back();
        else_end = ReadRegion(branch->else_body_);
        PopScope();
      }
      --control_depth_;
      CHECK_SPAN((!then_end.returned && !else_end.returned) ||
                     (imported_ && imported_->terminal_branch == branch.get()),
                 statement->span_)
          << "Conservative synchronization: nested invocation exits are unavailable";
      const auto count = branch->return_vars_.size();
      CHECK_SPAN(branch->then_body_->yield_values_.size() == count &&
                     branch->else_body_->yield_values_.size() == count,
                 statement->span_)
          << "Conservative synchronization: branch result/yield arity mismatch";
      for (const auto& variable : branch->return_vars_) Bind(variable);
      return {};
    }
    if (const auto loop = As<ForStmt>(statement)) {
      CHECK_SPAN(loop->kind_ != ForKind::Parallel, statement->span_)
          << "Conservative synchronization: concurrent loop execution requires another domain contract";
      Ready(loop->start_);
      Ready(loop->stop_);
      Ready(loop->step_);
      ReadLoop(statement, loop->body_, loop->iter_args_, loop->return_vars_, loop->loop_var_, nullptr);
      return {};
    }
    if (const auto loop = As<WhileStmt>(statement)) {
      ReadLoop(statement, loop->body_, loop->iter_args_, loop->return_vars_, nullptr, loop->condition_);
      return {};
    }
    if (const auto ret = As<ReturnStmt>(statement)) {
      CHECK_SPAN(control_depth_ == 0 || (control_depth_ == 1 && imported_ && imported_->terminal_branch),
                 statement->span_)
          << "Conservative synchronization: nested invocation exits are unavailable";
      for (const auto& value : ret->value_) Ready(value);
      return {true};
    }
    CHECK_SPAN(false, statement->span_)
        << "Conservative synchronization: unsupported structured control or command statement: "
        << statement->TypeName();
    return {};
  }

  void ReadLoop(const StmtPtr& loop, const ControlFlowBodyPtr& body, const std::vector<IterArgPtr>& arguments,
                const std::vector<VarPtr>& results, const VarPtr& index, const ExprPtr& condition) {
    CHECK_SPAN(arguments.size() == results.size(), loop->span_)
        << "Conservative synchronization: loop result/initializer arity mismatch";
    for (const auto& argument : arguments) Ready(argument->initValue_);
    scopes_.emplace_back();
    if (index) Bind(index);
    for (const auto& argument : arguments) Bind(argument);
    if (condition) Ready(condition);
    const bool child = child_index_.count(loop.get()) != 0;
    CHECK(!child || native_child_depth_ == 0)
        << "Conservative synchronization: retained child scopes must not overlap";
    if (child) ++native_child_depth_;
    ++control_depth_;
    const auto end = ReadRegion(body);
    --control_depth_;
    if (child) --native_child_depth_;
    CHECK_SPAN(!end.returned && body->yield_values_.size() == arguments.size(), body->span_)
        << "Conservative synchronization: loop backedge lacks matching ready yields";
    PopScope();
    for (const auto& result : results) Bind(result);
  }

  FunctionPtr function_;
  std::string target_;
  const GmAliasPartition gm_partition_;
  OffsetAlignmentQuery aligned_offset_;
  const SyncParameterBounds& parameters_;
  const std::optional<std::pair<int64_t, int64_t>>& blocks_;
  bool scalar_serial_;
  std::unique_ptr<SyncRegionImport> owned_import_;
  const SyncRegionImport& import_;
  const SyncControlRangeProver& trip_prover_;
  const SyncFootprintResolver& resolver_;
  bool retain_incoming_diagnostics_;
  bool enable_refresh_kill_;
  bool enable_loop_prefixes_;
  const ImportedLocalSync* imported_;
  std::unordered_map<const Stmt*, const ImportedLocalCut*> native_completions_;
  bool enable_precise_captures_;
  std::vector<std::pair<size_t, PipeType>> capture_observers_;
  std::vector<size_t> issue_order_;
  std::unordered_map<const Var*, size_t> definition_order_;
  std::unordered_map<const ForStmt*, std::vector<size_t>> loop_capture_sources_;
  std::unordered_map<size_t, FirstPrefixCapture> first_prefix_deliveries_;
  bool rechecking_prefixes_ = false;
  std::unordered_map<const Var*, std::pair<const ForStmt*, size_t>> prefix_phase_loops_;
  std::unordered_map<size_t, EarlierPrefixDelivery> earlier_deliveries_;
  std::unordered_map<size_t, ConsumerPrefixDelivery> consumer_prefix_deliveries_;
  std::unordered_map<size_t, DebtState> displaced_child_inputs_;
  std::optional<size_t> replay_reader_boundary_;
  bool replay_retained_reader_exits_ = false;
  std::unordered_map<size_t, size_t> reader_record_vertices_;
  std::unordered_map<size_t, std::vector<size_t>> reader_record_dependents_;
  std::unordered_map<const Expr*, ExprPtr> gm_roots_;
  std::unordered_map<const Expr*, ExprPtr> caller_gm_domains_;
  std::unordered_map<const Var*, ExprPtr> ssa_defs_;
  std::vector<std::vector<const Var*>> scopes_;
  std::unordered_set<const Var*> ready_;
  size_t control_depth_ = 0;
  size_t native_child_depth_ = 0;
  std::vector<bool> inside_child_;
  std::unordered_map<const Stmt*, size_t> child_index_;
  std::unordered_set<const Stmt*> seen_children_;
  std::map<size_t, ServiceList> child_entry_candidates_;
  std::vector<std::vector<SiteEffectFiber>> child_exit_fibers_;
  std::vector<std::array<PipeMask, kPhysicalPipeCount>> child_service_matrices_;
  struct SliceWindow {
    size_t begin = 0;
    size_t end = 0;
    size_t child_idx = 0;
  };
  std::unordered_map<const SeqStmts*, std::vector<SliceWindow>> window_slices_by_seq_;
  std::unordered_set<size_t> seen_slice_children_;
  std::unordered_map<const Stmt*, size_t> site_index_;
  std::vector<std::vector<SiteEffectFiber>> site_effect_fibers_;
  std::vector<std::vector<std::tuple<MemorySpace, size_t, FiberKey>>> site_refresh_fibers_;
  AffineDomainBoundsMap affine_domain_bounds_;
  std::unordered_set<const ForStmt*> loops_with_fibers_;
};
}  // namespace

CompletionSummary SummarizeStraightLineLogicalCompletion(const StmtPtr& body, FunctionType func_type,
                                                         const std::string& target) {
  return Builder::ComputeRecipeCompletionSummary(body, func_type, target, 0, nullptr, nullptr);
}

bool CertifyEarlierPeerPrefixes(const ConservativeSyncAnalysis& baseline, const ImportedLocalSync& imported,
                                const std::string& target, const SyncParameterBounds& parameters,
                                const std::vector<EarlierPeerPrefix>& moves) {
  Builder builder(baseline.Function(), target, {}, {}, /*retain_incoming_diagnostics=*/false,
                  /*enable_refresh_kill=*/false, parameters, std::nullopt, /*enable_loop_prefixes=*/false,
                  &imported, /*enable_precise_captures=*/true);
  builder.Build();
  return builder.CertifyEarlierPrefixes(baseline, moves);
}

ConservativeSyncAnalysis AnalyzeConservativeSync(
    const FunctionPtr& function, const std::string& target,
    const std::vector<std::shared_ptr<const NativeSyncChild>>& children,
    const std::vector<std::shared_ptr<const EventfulSyncChild>>& eventful_children,
    bool retain_incoming_diagnostics, bool automatic_children, bool enable_refresh_kill,
    const SyncParameterBounds& parameters, const std::optional<std::pair<int64_t, int64_t>>& blocks,
    bool enable_loop_prefixes, const ImportedLocalSync* imported, bool enable_precise_captures,
    bool choose_consumer_prefixes, const GmAliasPartition& gm_partition,
    const OffsetAlignmentQuery& aligned_offset, const SyncRegionImport* shared_import) {
  CHECK(function && function->ir_stage_ == FunctionIRStage::Buffer)
      << "Conservative synchronization requires Buffer IR";
  CHECK(function->func_type_ == FunctionType::AIC || function->func_type_ == FunctionType::AIV)
      << "Conservative synchronization requires an owned local AIC/AIV domain";
  backend::RequireLocalSyncExecutionContract(target);
  std::unique_ptr<SyncRegionImport> local_import;
  const SyncRegionImport* active_import = nullptr;
  if (shared_import && shared_import->MatchesBounds(function, target, parameters, blocks)) {
    active_import = shared_import;
  } else {
    local_import = std::make_unique<SyncRegionImport>(function, target, parameters, blocks);
    active_import = local_import.get();
  }
  active_import->RequireRuntimeValid();
  CHECK(!automatic_children || (children.empty() && eventful_children.empty()))
      << "Automatic child selection cannot replace explicitly supplied child capabilities";
  CHECK(!imported || (imported->owner == function && !automatic_children && children.empty() &&
                      eventful_children.empty() && !enable_refresh_kill && !enable_loop_prefixes))
      << "Imported local synchronization requires its original owner without derived child or overwrite "
         "proofs";
  INTERNAL_CHECK(!enable_precise_captures || imported)
      << "Internal error: precise prefix captures require qualified imported effects";
  AutomaticSyncChildren selection;
  std::vector<std::shared_ptr<const EventfulSyncChild>> selected = eventful_children;
  if (automatic_children) {
    selection = PrepareAutomaticSyncChildren(function, target, parameters, blocks,
                                             gm_partition.ValidatedDisjointGM());
    for (const auto& attempt : selection.attempts)
      if (attempt.child) selected.push_back(attempt.child);
  }
  Builder builder(function, target, children, selected, retain_incoming_diagnostics, enable_refresh_kill,
                  parameters, blocks, enable_loop_prefixes, imported, enable_precise_captures, gm_partition,
                  aligned_offset, active_import);
  if (automatic_children && !selection.inline_subblocks.empty()) {
    builder.RegisterInlineSubblocks(selection.inline_subblocks);
  }
  builder.Build();
  auto exit = builder.Solve(choose_consumer_prefixes);
  builder.cost.retained_facts = exit.size();
  for (const auto& site : builder.sites)
    builder.cost.retained_facts += site.effects.size() + site.incoming.size();
  for (const auto& child : builder.children)
    builder.cost.retained_facts += child.effects.size() + child.incoming.size();
  builder.cost.parent_links = builder.cost.statements ? builder.cost.statements - 1 : 0;
  auto captures = builder.PlanCaptures();
  return ConservativeSyncAnalysis(
      function, builder.PrimitiveSites(), std::move(exit), builder.cost, std::move(builder.children),
      std::move(builder.domains), retain_incoming_diagnostics, builder.disjoint_gm_, enable_refresh_kill,
      std::move(selection), std::move(captures), std::move(builder.consumer_prefix_sites),
      std::move(builder.reader_boundary));
}

ConservativeSyncAnalysis AnalyzeLocalRegionPrefixes(
    const FunctionPtr& function, const std::string& target, const SyncParameterBounds& parameters,
    const std::optional<std::pair<int64_t, int64_t>>& blocks, const GmAliasPartition& gm_partition,
    const OffsetAlignmentQuery& aligned_offset, const ImportedLocalSync* imported,
    bool precise_imported_captures, const SyncRegionImport* shared_import) {
  // Ordinary children and overwrite refinements can derive new cuts. Adapter
  // effects are certified against the original cuts and must stay there.
  const bool derive_regions = !imported;
  return AnalyzeConservativeSync(
      function, target, {}, {}, /*retain_incoming_diagnostics=*/false, /*automatic_children=*/derive_regions,
      /*enable_refresh_kill=*/derive_regions, parameters, blocks, /*enable_loop_prefixes=*/derive_regions,
      imported, precise_imported_captures, /*choose_consumer_prefixes=*/derive_regions, gm_partition,
      aligned_offset, shared_import);
}
}  // namespace pypto::ir::sync
