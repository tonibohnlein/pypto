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

#ifndef SRC_IR_TRANSFORMS_UTILS_SYNC_REGION_BOUNDARY_H_
#define SRC_IR_TRANSFORMS_UTILS_SYNC_REGION_BOUNDARY_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/ir/function.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/utils/compact_sync_analysis.h"
#include "src/ir/transforms/utils/conservative_sync_completion.h"

namespace pypto::ir::sync {

enum class RegionBoundaryQuality { Exact, Enclosure, Unknown };
enum class RegionOverlap { Disjoint, Intersects, Possible, Unknown };
enum class RegionCompletion { Proved, Unknown };

// Absolute local bytes share an address space only within one placed owner.
// Matrix axes, slot residues, GM offsets, or provider-local cell numbers
// must first be translated by their original storage provider.
struct RegionByteAccess {
  const Function* owner;
  MemorySpace space;
  std::optional<backend::BufferSyncByteWindow> bytes;
  bool write;
  RegionBoundaryQuality quality = RegionBoundaryQuality::Exact;
  // A caller-qualified GM alias class. Zero means any external storage.
  size_t gm_domain = 0;
  const void* gm_partition = nullptr;
};

// Project a qualified access's within-slot interval onto every physical slot
// that its original frame can visit. The result is bounded by slot geometry,
// never by the enclosing loop's trip count. Refuse unproved or excessive
// selectors rather than treating their effects as absent.
std::vector<backend::BufferSyncByteWindow> ProjectCompactAccessWindows(
    const SyncStorage& storage, const SyncAccess& access, const SyncSegment& segment, size_t max_windows);

inline RegionOverlap CompareRegionBytes(const RegionByteAccess& a, const RegionByteAccess& b) {
  const auto malformed = [](const auto& range) {
    return range && (range->begin < 0 || range->end < range->begin);
  };
  if (malformed(a.bytes) || malformed(b.bytes)) return RegionOverlap::Unknown;
  if (a.space != b.space || (a.bytes && a.bytes->begin == a.bytes->end) ||
      (b.bytes && b.bytes->begin == b.bytes->end)) {
    return RegionOverlap::Disjoint;
  }
  if (!a.owner || a.owner != b.owner) {
    return RegionOverlap::Unknown;
  }
  if (a.space == MemorySpace::DDR) {
    if (a.gm_domain && b.gm_domain && a.gm_partition && a.gm_partition == b.gm_partition) {
      return a.gm_domain == b.gm_domain ? RegionOverlap::Possible : RegionOverlap::Disjoint;
    }
    return RegionOverlap::Unknown;
  }
  if (!a.bytes || !b.bytes) {
    return RegionOverlap::Unknown;
  }
  if (a.bytes->begin >= b.bytes->end || b.bytes->begin >= a.bytes->end) return RegionOverlap::Disjoint;
  return a.quality == RegionBoundaryQuality::Exact && b.quality == RegionBoundaryQuality::Exact
             ? RegionOverlap::Intersects
             : RegionOverlap::Possible;
}

// Saved lexical predicates qualify a candidate at its original issue cut.
// The chain carries no claim that its branch or enclosing loop executes.
struct RegionGuard {
  std::shared_ptr<const RegionGuard> enclosing;
  ExprPtr condition;
  bool taken;
};

struct RegionEntryPrefix {
  PipeType source;
  // Outstanding destinations for a prefix proved to precede region entry.
  PipeMask pending;
};

inline bool ProvesEntryPrefixBefore(const RegionEntryPrefix& prefix, PipeType issue, PipeMask acquired) {
  if (static_cast<size_t>(prefix.source) >= kPhysicalPipeCount ||
      static_cast<size_t>(issue) >= kPhysicalPipeCount ||
      ((prefix.pending | acquired) & ~kAllPhysicalPipesMask)) {
    return false;
  }
  return !(prefix.pending & PipeToMask(issue)) ||
         (acquired & ((kAllPhysicalPipesMask & ~prefix.pending) | PipeToMask(prefix.source))) != 0;
}

struct AllRegionStorage {};

// A provider emits its first possible conflicting issues in its original
// clock. Exact providers may suppress readers behind the first covering
// write. Enclosing providers can emit more cuts. An unknown overlap never
// removes a conflict or supplies a completion certificate.
template <class Provider, class Access, class Visitor>
bool FirstRegionConflicts(const Provider& provider, const Access& access, Visitor&& visit) {
  return provider.VisitEntry([&](const auto& port) {
    if (!access.write && !port.write) return true;
    const auto overlap = provider.Overlap(access, port);
    return overlap == RegionOverlap::Disjoint || visit(port, overlap);
  });
}

template <class Provider, class Access, class Visitor>
bool OutstandingAtRegionExit(const Provider& provider, const Access& access, Visitor&& visit) {
  return provider.VisitExit([&](const auto& port) {
    const auto overlap = provider.Overlap(access, port);
    return overlap == RegionOverlap::Disjoint || visit(port, overlap);
  });
}

// Produce only a positive guarantee. Unsupported identities, paths and
// relations are indistinguishable from an unproven order for the caller.
template <class Provider, class Producer, class Issue>
RegionCompletion CompletionBeforeRegionIssue(const Provider& provider, const Producer& producer,
                                             const Issue& issue) {
  return provider.ProvesCompletionBefore(producer, issue) ? RegionCompletion::Proved
                                                          : RegionCompletion::Unknown;
}

template <class Position>
struct RegionBoundaryPort {
  Position position;
  bool write;
};

// Readers and writers of one already selected exact-model cell. Position
// retains the provider's original occurrence or its checked local ordinal;
// composition must use the same clock when interpreting the answer.
struct SelectedCellAccess {
  bool write = false;
};

template <class Boundary>
class SelectedBoundaryCell {
 public:
  explicit SelectedBoundaryCell(const Boundary& boundary) : boundary_(boundary) {}

  template <class Visit>
  bool VisitEntry(Visit&& visit) const {
    return VisitPorts(boundary_.first_writer, boundary_.first_readers, visit);
  }

  template <class Visit>
  bool VisitExit(Visit&& visit) const {
    return VisitPorts(boundary_.last_writer, boundary_.last_readers, visit);
  }

  template <class Position>
  RegionOverlap Overlap(SelectedCellAccess, const RegionBoundaryPort<Position>&) const {
    // The caller selected the same certified cell for both sides.
    return RegionOverlap::Intersects;
  }

 private:
  const Boundary& boundary_;

  template <class Position, class Readers, class Visit>
  static bool VisitPorts(const std::optional<Position>& writer, const Readers& readers, Visit& visit) {
    if (writer && !visit(RegionBoundaryPort<Position>{*writer, true})) return false;
    for (const auto& reader : readers)
      if (reader && !visit(RegionBoundaryPort<Position>{*reader, false})) return false;
    return true;
  }
};

struct RegionByteFact {
  RegionByteAccess access;
  PipeType pipe;
  CallPtr operation;
  StmtPtr cut;
  std::optional<Occurrence> original;
  std::shared_ptr<const RegionGuard> guard;
  bool in_repeated_frame;
  RegionOverlap overlap;
  RegionCompletion completion;
  // Original lexical frames, outermost first. An absent ordinal denotes
  // the union of visits of that frame (including a symbolic recurrence).
  struct Visit {
    const ForStmt* frame;
    std::optional<int64_t> ordinal;
  };
  std::vector<Visit> visits{};
  std::optional<size_t> alternative = std::nullopt;
};

struct RegionNativeCompletion {
  StmtPtr cut;
  PipeMask pipes;
  std::shared_ptr<const RegionGuard> guard;
  std::vector<RegionByteFact::Visit> visits;
};

struct RegionByteBoundary {
  RegionBoundaryQuality quality = RegionBoundaryQuality::Unknown;
  std::vector<RegionByteFact> first_conflicts, outstanding;
  // Some consumers must identify all original cuts even if a later
  // payload supersedes a boundary access.
  std::vector<RegionByteFact> uses{};
  // A matching cut issues on every path. Its byte relation may still
  // be an enclosure. A prefix at that cut covers earlier reads on its pipe.
  PipeMask must_issue_possible_reader = 0;
  PipeMask completed_pipes = 0;
  std::vector<RegionNativeCompletion> native_completions{};
  bool may_execute_opaque = false;
  // Reserved/used directions and consuming lifetimes have separate proofs;
  // a memory answer alone cannot authorize event reuse.
  std::vector<std::pair<PipeType, PipeType>> event_directions{};
};

// A capture script for a sequential loop whose original branch always
// records, or records only on the taken arm. Both expressions retain the
// original parameter/frame coordinates and do not evaluate payloads.
struct RegionReaderRepeat {
  ExprPtr last_visit;  // Evaluated at an active capture in the loop body.
  ExprPtr present;     // Evaluated in the parent, including on a skipped loop.
};
struct RegionReadPhase {
  int64_t period, residue;
  bool operator==(const RegionReadPhase& other) const {
    return period == other.period && residue == other.residue;
  }
};
enum class RegionReaderArms { Taken, Bypassed, Both };
std::optional<RegionReadPhase> ReadRegionPhase(const ForStmtPtr& loop, const ExprPtr& condition);
ExprPtr RegionPhaseCondition(const ForStmtPtr& loop, const RegionReadPhase& phase);
std::optional<RegionReaderRepeat> ProveRegionReaderRepeat(const FunctionPtr& owner, const ForStmtPtr& parent,
                                                          const ForStmtPtr& loop, const ExprPtr& condition,
                                                          RegionReaderArms arms,
                                                          std::optional<RegionReadPhase> slot_phase = {});

// The compact provider can plan on enclosures. An exact parent requires
// every local effect to retain its original physical footprint.
RegionBoundaryQuality CompactLocalRegionPrecision(const CompactSyncView& view);

class EventfulSyncChild;
class ConservativeSyncAnalysis;
struct ConservativeSyncSite;
struct ConservativeSyncChildEntry;
struct ConservativeStorageDomain;
struct ImportedLocalSync;
struct ExactFiniteVecSync;

using RegionStorageDomains = std::map<std::pair<MemorySpace, size_t>, const ConservativeStorageDomain*>;
using RegionSiteIndex = std::map<const Stmt*, const ConservativeSyncSite*>;
RegionStorageDomains IndexRegionStorageDomains(const std::vector<ConservativeStorageDomain>& catalog);

// The selected implementation may complete earlier issues at this original
// cut. This guarantee neither consumes an event nor releases a native claim.
PipeMask AuthorizesLocalRegionCompletion(const StmtPtr& cut, const CallPtr& operation, FunctionType core,
                                         const backend::LocalSyncExecutionContract& execution);

RegionByteAccess ConservativeRegionAccess(const Function* owner,
                                          const std::tuple<MemorySpace, PipeType, bool, size_t>& fact,
                                          const RegionStorageDomains& domains);

// An atomic site has the same entry and exit access set. The conservative
// provider answers the entire requested byte interval even when an operand
// is represented by an enclosure.
RegionByteBoundary QueryConservativeSiteBytes(const ConservativeSyncSite& site,
                                              const RegionStorageDomains& domains,
                                              const RegionByteAccess& incoming);

// Compose original placed cuts. Unsupported cuts make the requested
// crossing unknown. Literal nests replay finite visits; remaining
// sequential loops conservatively retain their skipped and repeated paths.
// Retiring a previous access after a proved covering write describes the
// obligations of a valid internal schedule. Physical callers must still
// prove that schedule and its consuming lifetimes.
RegionByteBoundary QueryStructuredRegionBytes(const FunctionPtr& owner, const StmtPtr& scope,
                                              const RegionSiteIndex& sites,
                                              const RegionStorageDomains& domains,
                                              const RegionByteAccess& incoming, const std::string& target,
                                              const ImportedLocalSync* imported = nullptr,
                                              const ForStmt* phase_frame = nullptr,
                                              std::optional<RegionReadPhase> phase = {});

RegionByteBoundary QueryConservativeChildBytes(const Function* owner, const ConservativeSyncChildEntry& child,
                                               const RegionStorageDomains& domains,
                                               const RegionByteAccess& incoming,
                                               const RegionEntryPrefix& prefix);

// The same absolute local byte request can be sent to either proof. Compact
// phased children expose their original nested entry and exit ports for one
// physical slot. A whole-slot request can enclose boxed cells whose physical
// offsets are unavailable. Other compact proofs need uniform interval coverage.
RegionByteBoundary QueryExactRegionBytes(const EventfulSyncChild& child, const RegionByteAccess& incoming,
                                         const RegionEntryPrefix& prefix);
RegionByteBoundary QueryConservativeRegionBytes(const ConservativeSyncAnalysis& analysis, size_t child_index,
                                                const RegionByteAccess& incoming,
                                                const RegionEntryPrefix& prefix);

}  // namespace pypto::ir::sync
#endif  // SRC_IR_TRANSFORMS_UTILS_SYNC_REGION_BOUNDARY_H_
