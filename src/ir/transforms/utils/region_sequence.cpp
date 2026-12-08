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

#include "src/ir/transforms/utils/region_sequence.h"
#include "src/ir/transforms/utils/sync_region_import.h"

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <set>

#include "pypto/core/logging.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "src/ir/transforms/utils/exact_finite_vec_sync.h"
#include "src/ir/transforms/utils/numerical_sync_merge.h"
#include "src/ir/transforms/utils/region_crossing_query.h"
#include "src/ir/transforms/utils/region_sequence_export.h"
#include "src/ir/transforms/utils/retained_sync_child.h"

namespace pypto::ir::sync {
namespace {
using Ord = NumericalOrdinal;
using Cuts = std::map<MemorySpace, std::set<int64_t>>;
constexpr size_t kMaxPartitionCuts = 256;
constexpr size_t kMaxCaseCellWork = 65536;
constexpr size_t kMaxCompactSiblings = 8;

struct CompactBody {
  const EventfulSyncChild& child;
  size_t region;
  const SyncSegment& segment;
};

CompactBody QualifyCompact(const EventfulSyncChild& child) {
  const auto& input = child.ExactAnalysis().State().input;
  CHECK(!input.region_tree &&
        CompactLocalRegionPrecision(child.ExactAnalysis()) == RegionBoundaryQuality::Exact)
      << "Compact child lacks exact exported local geometry";
  for (const auto& storage : input.storage) {
    CHECK(storage.space != MemorySpace::DDR ||
          (storage.gm_coordinates == SyncStorage::GmCoordinates::Independent && !storage.conflict_only))
        << "Compact child has unresolved GM ordering within the selected body";
  }
  std::optional<size_t> frame;
  for (size_t i = 0; i < input.segments.size(); ++i) {
    const auto& s = input.segments[i];
    if (s.sites.empty()) continue;
    CHECK(!frame && s.original_loop == child.Scope() && s.count > 0 && s.nested_frames.empty())
        << "Sequence needs one nonempty compact visit frame";
    for (const auto& site : s.sites)
      CHECK(!site.continuation && !site.initialization_scope) << "Compact issue has conditional identity";
    frame = i;
  }
  CHECK(frame) << "No compact original issues in sequence";
  return {child, *frame, input.segments[*frame]};
}

CompactBody BodyOf(const RegionSequenceCompactRegion& region) {
  const auto& child = *region.child;
  return {child, region.segment, child.ExactAnalysis().State().input.segments.at(region.segment)};
}

void AddWindow(Cuts& cuts, MemorySpace space, int64_t begin, int64_t end) {
  CHECK(begin >= 0 && begin <= end) << "Invalid placed interval in region sequence";
  if (begin == end) return;
  auto& points = cuts[space];
  points.insert(begin);
  points.insert(end);
  CHECK(points.size() <= kMaxPartitionCuts) << "Regional common byte partition exceeds cut budget";
}

struct GmEffects {
  bool reads = false, writes = false;
};

bool HasGmConflict(GmEffects earlier, GmEffects later) {
  return (earlier.writes && (later.reads || later.writes)) || (earlier.reads && later.writes);
}

GmEffects AddCompactPartition(Cuts& cuts, const CompactBody& body) {
  const auto& input = body.child.ExactAnalysis().State().input;
  GmEffects effects{!input.projected_readonly_external_roots.empty(), false};
  if (const auto omitted = input.unavailable_storage_spaces.find(MemorySpace::DDR);
      omitted != input.unavailable_storage_spaces.end()) {
    effects.reads = true;
    effects.writes = omitted->second == OmittedStorageAccess::Unknown;
  }
  for (const auto& site : body.segment.sites) {
    for (const auto& a : site.accesses) {
      const auto& s = input.storage.at(a.storage);
      if (s.space == MemorySpace::DDR) {
        effects.reads |= !a.write;
        effects.writes |= a.write;
        continue;
      }
      CHECK(a.physical_interval && s.address >= 0 && s.slot_count == 1 && a.physical_interval->first >= 0 &&
            a.physical_interval->second >= a.physical_interval->first &&
            a.physical_interval->second <= std::numeric_limits<int64_t>::max() - s.address)
          << "Compact access has no fixed physical interval for the common partition";
      AddWindow(cuts, s.space, s.address + a.physical_interval->first,
                s.address + a.physical_interval->second);
    }
  }
  return effects;
}

Cuts Partition(const std::vector<RegionSequenceCompactRegion>& regions, const ExactFiniteVecSync& tail) {
  Cuts result;
  GmEffects prefix;
  for (const auto& region : regions) {
    const auto effects = AddCompactPartition(result, BodyOf(region));
    CHECK(!HasGmConflict(prefix, effects))
        << "Region sequence needs a common GM partition for a possible cross-region write";
    prefix.reads |= effects.reads;
    prefix.writes |= effects.writes;
  }
  // These partitions cover local bytes. GM crossings need their own common provenance.
  // The finite byte proof does not export SSA-use or guard dependencies
  // of a payload-produced scalar. Keep those owners on their existing route.
  var_collectors::VarDefUseCollector variables;
  variables.VisitFunction(tail.owner);
  for (const auto& activation : tail.cases) {
    for (const auto& op : activation.occurrences) {
      if (const auto def = As<AssignStmt>(op.cut)) {
        CHECK(!variables.var_uses.count(def->var_.get()))
            << "Finite sequence needs scalar-use prerequisite evidence";
      }
      CHECK(!HasGmConflict(prefix, {op.reads_gm, op.writes_gm}))
          << "Region sequence needs a common GM partition for a possible cross-region write";
      for (const auto& a : op.local_effects) {
        CHECK(a.definite && a.possible && a.definite->begin == a.possible->begin &&
              a.definite->end == a.possible->end)
            << "Finite epilogue exposes an enclosed physical effect";
        AddWindow(result, a.space, a.definite->begin, a.definite->end);
      }
    }
  }
  return result;
}

void AddService(RegionSequenceServices& services, const ExactFiniteVecOccurrence& op,
                const RegionSequenceFiniteCut& original, FiniteVecActivation activation,
                const std::set<PipeType>& sources) {
  auto& cut = services.try_emplace(op.cut.get(), RegionSequenceCutServices{op.pipe, original.frames, {}})
                  .first->second;
  std::vector<int64_t> enclosing;
  for (size_t i = 1; i < op.frames.size(); ++i) {
    enclosing.push_back(op.frames[i - 1].second);
  }
  auto& group = cut.visits[std::move(enclosing)];
  group.active[activation].insert(op.visit);
  for (const auto source : sources) {
    group.sources[source][activation].insert(op.visit);
  }
}

using CompletionPrefixes = decltype(NumericalNode::last);

void ImportCompletion(CompletionPrefixes& target, const CompletionPrefixes& source,
                      const CompletionPrefixes& latest, size_t pipe) {
  for (size_t p = 0; p < target.size(); ++p) {
    target[p] = std::max(target[p], source[p]);
  }
  target[pipe] = std::max(target[pipe], latest[pipe]);
}

void VerifyCompactEntry(const RegionSequenceProof& proof, const NumericalNode& seam,
                        RegionSequenceCompactRegion& region) {
  const auto& left = *seam.left;
  const auto& right = *seam.right;
  std::set<std::pair<PipeType, PipeType>> pairs;
  for (const auto& edge : seam.crossings) {
    if (edge.native) {
      continue;
    }
    INTERNAL_CHECK(edge.source.first % 2 && edge.target.first % 2 == 0)
        << "Non-demand compact sequence crossing";
    pairs.emplace(static_cast<PipeType>(edge.source.first / 2), static_cast<PipeType>(edge.target.first / 2));
  }

  // All commands execute at the same root cut, in this order. A preceding
  // wait at the cut can extend a later record's source prefix. Across cuts
  // the target's first payload absorbs these imports before its completion.
  // The full prefix must reach the destination's first issue in the reduced
  // order before it can replace any original source/target pair on that pipe.
  std::array<CompletionPrefixes, kPipeCount> imported{};
  for (const auto& [source, destination] : pairs) {
    const auto p = static_cast<size_t>(source), q = static_cast<size_t>(destination);
    INTERNAL_CHECK(left.last[p] && right.first[q]) << "Compact crossing lost an original pipe endpoint";
    ImportCompletion(imported[q], imported[p], left.last, p);
    for (const auto required : imported[q]) {
      CHECK(!required || proof.Ordered(0, {*required, true}, {left.length + *right.first[q], false}) ==
                             RegionReachability::Ordered)
          << "Compact sibling's entry prefix adds ordering beyond the composed demand";
    }
    region.entry_services.emplace_back(source, destination);
  }
}

// The closed-prefix binder can append a reverse set/wait to a one-way
// transaction inside a loop. Bound that repair's order before publishing
// the logical recipe. The ACK publishes the destination's current prefix
// after its forward wait, so this replay includes both native completions
// and accumulated imports. Any subset of such ACKs yields a subset of
// these relations, including when a cut executes once despite being nested.
void VerifyServices(const RegionSequenceProof& proof, size_t activation,
                    const std::vector<std::set<PipeType>>& sources) {
  const auto& trace = proof.epilogue->cases[activation].occurrences;
  const auto& prefix = *proof.prefix;
  auto latest = prefix.last;
  std::array<CompletionPrefixes, kPipeCount> imported{};
  for (size_t i = 0; i < trace.size(); ++i) {
    const auto& op = trace[i];
    const size_t destination = static_cast<size_t>(op.pipe);
    const auto record_wait = [&](PipeType pipe) {
      const size_t source = static_cast<size_t>(pipe);
      ImportCompletion(imported[destination], imported[source], latest, source);
      if (source != destination && !op.frames.empty()) {
        ImportCompletion(imported[source], imported[destination], latest, destination);
      }
    };
    if (sources[i].count(op.pipe)) {
      record_wait(op.pipe);
    }
    for (const auto source : sources[i]) {
      if (source != op.pipe) {
        record_wait(source);
      }
    }
    for (const auto required : imported[destination]) {
      CHECK_SPAN(!required || proof.Ordered(activation, {*required, true}, {prefix.length + i, false}) ==
                                  RegionReachability::Ordered,
                 op.cut->span_)
          << "Region sequence consuming reuse could add ordering beyond the composed demand";
    }
    latest[destination] = prefix.length + i;
  }
}

// A current-prefix implementation is legal only when its latest original
// source completion is itself required by this issue in the composed order.
// Record its service domain after checking every concrete execution.
void SelectServices(const RegionSequenceProof& proof, size_t activation, RegionSequenceServices& services) {
  const auto& t = proof.epilogue->cases[activation];
  const auto& parent = proof.cases[activation];
  if (t.occurrences.empty()) return;
  const auto& left = *parent->left;
  const auto& right = *parent->right;
  std::vector<std::set<PipeType>> sources(t.occurrences.size());
  for (const auto& pair : t.order.demands) sources[pair.second].insert(t.occurrences[pair.first].pipe);
  for (const auto& edge : parent->crossings) {
    if (edge.native) continue;
    const auto c = edge.source.first;
    const auto [d, j] = edge.target;
    INTERNAL_CHECK(c % 2 && d % 2 == 0) << "Non-demand sequence crossing";
    sources[right.chains[d][j]].insert(static_cast<PipeType>(c / 2));
  }
  auto latest = left.last;
  for (size_t i = 0; i < t.occurrences.size(); ++i) {
    const auto& op = t.occurrences[i];
    for (const auto p : sources[i]) {
      const auto& src = latest[static_cast<size_t>(p)];
      CHECK(src &&
            proof.Ordered(activation, {*src, true}, {left.length + i, false}) == RegionReachability::Ordered)
          << "Latest source prefix adds ordering beyond the composed demand";
    }
    AddService(services, op, proof.finite_cuts.at(op.cut.get()), {t.block.value_or(0), t.predicate_mask},
               sources[i]);
    latest[static_cast<size_t>(op.pipe)] = left.length + i;
  }
  VerifyServices(proof, activation, sources);
}
}  // namespace

RegionReachability RegionSequenceProof::OrderedOriginal(size_t activation, const RegionPayloadEvent& from,
                                                        const RegionPayloadEvent& to) const {
  if (activation >= composed_cases.size()) return RegionReachability::Unavailable;
  return composed_cases[activation]->Ordered(from, to);
}

RegionReachability RegionSequenceProof::Ordered(size_t activation, NumericalEvent from,
                                                NumericalEvent to) const {
  if (activation >= composed_cases.size()) return RegionReachability::Unavailable;
  return composed_cases[activation]->OrderedNumerical(from, to);
}

const NumericalBoundary* RegionSequenceProof::Boundary(size_t activation, size_t cell) const {
  if (activation >= composed_cases.size() || cell >= cells.size()) return nullptr;
  return composed_cases[activation]->Boundary(cell);
}

namespace {
std::shared_ptr<const RegionSequenceProof> BuildSequence(
    const FunctionPtr& owner, const SeqStmtsPtr& seq, size_t first,
    std::vector<RegionSequenceCompactRegion> regions, const std::string& target,
    const SyncParameterBounds& parameters, const std::optional<std::pair<int64_t, int64_t>>& blocks,
    const std::set<size_t>& isolated) {
  const auto last = seq->stmts_.begin() + first + regions.size();
  if (regions.size() == 1 && std::none_of(last, seq->stmts_.end(), [](const auto& stmt) {
        return As<IfStmt>(stmt) || As<ForStmt>(stmt);
      })) {
    return nullptr;
  }
  std::vector<StmtPtr> suffix(seq->stmts_.begin(), seq->stmts_.begin() + first);
  suffix.insert(suffix.end(), last, seq->stmts_.end());
  auto epilogue = MutableCopy(owner);
  epilogue->body_ = std::make_shared<SeqStmts>(std::move(suffix), seq->span_);
  const auto tail = std::make_shared<ExactFiniteVecSync>(
      AnalyzeExactFiniteVecSync(epilogue, target, blocks, parameters, isolated, true));
  CHECK(!tail->active_visit_prefix && !tail->masked_repeated_region && !tail->nested_active_rows)
      << "Finite epilogue lacks a complete activation inventory";
  const auto cuts = Partition(regions, *tail);
  size_t cells = 0;
  for (const auto& entry : cuts) {
    cells += entry.second.size();
  }
  size_t remaining = kMaxCaseCellWork / std::max<size_t>(1, cells);
  const auto charge = [&](size_t work) {
    CHECK(work <= remaining) << "Regional case/partition work budget exceeded";
    remaining -= work;
  };
  for (const auto& region : regions) {
    charge(BodyOf(region).segment.sites.size());
  }
  for (const auto& activation : tail->cases) {
    charge(regions.size());
    charge(activation.occurrences.size());
  }
  auto proof = std::make_shared<RegionSequenceProof>();
  proof->compact = std::move(regions);
  proof->epilogue = tail;
  for (const auto& [cut, frames] : tail->original_frames) {
    proof->finite_cuts.emplace(cut, RegionSequenceFiniteCut{frames, {}});
  }
  std::vector<RegionByteAccess> accesses;
  for (const auto& region : proof->compact) {
    CollectCompactRegionAccesses(*region.child, accesses, /*include_ddr=*/false);
  }
  CollectFiniteRegionAccesses(*tail, accesses, /*include_ddr=*/false);
  const auto partition = BuildRegionBytePartition(owner.get(), accesses);
  proof->cells = partition->cells;
  const bool scalar_serial = backend::RequireLocalSyncExecutionContract(target).scalar_prefix_serialized;
  for (size_t i = 0; i < proof->compact.size(); ++i) {
    auto& region = proof->compact[i];
    const auto body = BodyOf(region);
    const auto originals = CompactOriginalCuts(body.child, body.segment);
    for (size_t s = 0; s < originals.size(); ++s) {
      CHECK(!proof->finite_cuts.count(originals[s].get()) &&
            proof->compact_sites.emplace(originals[s].get(), std::make_pair(i, s)).second)
          << "Sequence regions share an original payload cut";
    }
    const auto next = MakeCompactSyncRegion(owner, region.child, partition, /*ddr_conflict_free=*/true);
    if (!proof->composed_prefix) {
      proof->composed_prefix = next;
      continue;
    }
    region.offset = proof->composed_prefix->node->length;
    proof->composed_prefix = ComposeSyncRegions(proof->composed_prefix, next, scalar_serial);
  }
  proof->prefix = proof->composed_prefix->node;
  for (size_t i = 0; i < tail->cases.size(); ++i) {
    const auto right = MakeFiniteSyncRegion(owner, tail, i, partition, /*ddr_conflict_free=*/true);
    const auto composed = ComposeSyncRegions(proof->composed_prefix, right, scalar_serial);
    proof->composed_cases.push_back(composed);
    proof->cases.push_back(composed->node);
  }
  return proof;
}

std::vector<RegionSequenceCompactRegion> PlaceCompactEntries(const RegionSequenceProof& proof) {
  auto regions = proof.compact;
  if (regions.size() < 2) {
    return regions;
  }
  std::set<std::pair<PipeType, PipeType>> child_directions;
  for (const auto& region : regions) {
    for (const auto& direction : region.child->ResourceDirections()) {
      CHECK(child_directions.insert(direction).second)
          << "Compact sequence siblings require a shared-direction rearm proof";
    }
  }
  // Each append merged the previous prefix with one compact leaf. Recover
  // those lexical seams from the left spine without reopening the proof.
  INTERNAL_CHECK(!proof.cases.empty()) << "Missing finite sequence activations";
  const auto* seam = proof.composed_prefix.get();
  for (size_t i = regions.size() - 1; i > 0; --i) {
    INTERNAL_CHECK(seam && seam->left && seam->right && seam->right->leaf && seam->node)
        << "Compact sequence lost its original sibling seam";
    auto& region = regions[i];
    VerifyCompactEntry(proof, *seam->node, region);
    // The frontier proof accounts for payloads. A flag placed before the
    // first or after the last payload on a pipe needs a separate cut proof.
    CHECK(region.entry_services.empty() || child_directions.empty())
        << "Compact sequence entry crosses a retained directional protocol";
    seam = seam->left.get();
  }
  return regions;
}
}  // namespace

std::shared_ptr<const RegionSequenceProof> AnalyzeRegionSequence(
    const FunctionPtr& owner, const std::string& target, const SyncParameterBounds& parameters,
    const std::optional<std::pair<int64_t, int64_t>>& blocks, const std::set<size_t>& isolated,
    const SyncRegionImport* shared_import) {
  const auto seq = As<SeqStmts>(owner->body_);
  if (!seq || owner->func_type_ != FunctionType::AIV) {
    return nullptr;
  }
  const bool use_shared = shared_import && shared_import->Matches(owner, target);
  size_t first = 0;
  while (first < seq->stmts_.size() && !As<ForStmt>(seq->stmts_[first])) {
    const auto def = As<AssignStmt>(seq->stmts_[first]);
    const auto call = def ? As<Call>(def->value_) : nullptr;
    if (!call || !(use_shared ? shared_import->IsNonPayload(call)
                              : backend::QualifyBufferSyncNonPayload(call, target).has_value())) {
      return nullptr;
    }
    ++first;
  }
  if (first == seq->stmts_.size() ||
      std::none_of(seq->stmts_.begin() + first + 1, seq->stmts_.end(),
                   [](const auto& stmt) { return As<IfStmt>(stmt) || As<ForStmt>(stmt); })) {
    return nullptr;
  }
  const SyncRegionBindings bindings(owner, target, parameters, blocks);
  std::vector<RegionSequenceCompactRegion> regions;
  for (size_t i = first; i < seq->stmts_.size() && regions.size() < kMaxCompactSiblings; ++i) {
    const auto loop = As<ForStmt>(seq->stmts_[i]);
    if (!loop || !loop->return_vars_.empty() || !loop->iter_args_.empty()) {
      break;
    }
    try {
      const auto candidate =
          TryPrepareEventfulSyncChild(owner, loop, target, bindings, false, parameters, blocks);
      CHECK(candidate.child) << "Compact sequence child: " << candidate.reason;
      const auto body = QualifyCompact(*candidate.child);
      regions.push_back({candidate.child, body.region, 0, {}});
    } catch (const pypto::ValueError&) {
      if (regions.empty()) {
        throw;
      }
      break;
    }
  }
  if (regions.empty()) {
    return nullptr;
  }
  if (regions.size() > 1) {
    try {
      if (auto result = BuildSequence(owner, seq, first, regions, target, parameters, blocks, isolated)) {
        return result;
      }
    } catch (const pypto::ValueError&) {
      // A different partition of providers can still prove exact demands.
      // Placement checks happen only after a proof has been selected.
    }
    regions.resize(1);
  }
  return BuildSequence(owner, seq, first, std::move(regions), target, parameters, blocks, isolated);
}

FunctionPtr RealizeRegionSequence(const RegionSequenceProof& proof) {
  const auto placed = PlaceCompactEntries(proof);
  RegionSequenceServices services;
  for (size_t i = 0; i < proof.cases.size(); ++i) SelectServices(proof, i, services);
  return ExportRegionSequence(placed, *proof.epilogue, services);
}
}  // namespace pypto::ir::sync
