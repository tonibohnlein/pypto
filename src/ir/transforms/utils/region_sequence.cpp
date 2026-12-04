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
using Node = std::shared_ptr<NumericalNode>;
using Cuts = std::map<MemorySpace, std::set<int64_t>>;
constexpr size_t kMaxPartitionCuts = 256;
constexpr size_t kMaxCaseCellWork = 65536;

struct CompactBody {
  const EventfulSyncChild& child;
  size_t region;
  const SyncSegment& segment;
  Ord Length() const { return static_cast<Ord>(segment.count) * segment.sites.size(); }
  Occurrence Decode(Ord n) const {
    return {region, static_cast<int64_t>(n / segment.sites.size()),
            static_cast<size_t>(n % segment.sites.size())};
  }
  Ord Encode(const RegionByteFact& f) const {
    CHECK(f.original && std::get<0>(*f.original) == region) << "Missing original compact endpoint";
    const auto [r, v, s] = *f.original;
    return static_cast<Ord>(v) * segment.sites.size() + s;
  }
  PipeType Pipe(Ord n) const { return segment.sites[n % segment.sites.size()].pipe; }
  bool Ordered(Ord a, bool ac, Ord b, bool bc) const {
    return (a == b && ac == bc) || child.ExactAnalysis().Precedes(Decode(a), ac, Decode(b), bc);
  }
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

void AddWindow(Cuts& cuts, MemorySpace space, int64_t begin, int64_t end) {
  CHECK(begin >= 0 && begin <= end) << "Invalid placed interval in region sequence";
  if (begin == end) return;
  auto& points = cuts[space];
  points.insert(begin);
  points.insert(end);
  CHECK(points.size() <= kMaxPartitionCuts) << "Regional common byte partition exceeds cut budget";
}

Cuts Partition(const CompactBody& body, const ExactFiniteVecSync& tail) {
  Cuts result;
  const auto& input = body.child.ExactAnalysis().State().input;
  bool reads_gm = !input.projected_readonly_external_roots.empty() ||
                  input.unavailable_storage_spaces.count(MemorySpace::DDR);
  bool writes_gm = false;
  for (const auto& site : body.segment.sites) {
    for (const auto& a : site.accesses) {
      const auto& s = input.storage.at(a.storage);
      if (s.space == MemorySpace::DDR) {
        reads_gm |= !a.write;
        writes_gm |= a.write;
        continue;
      }
      CHECK(a.physical_interval && s.address >= 0 && s.slot_count == 1 &&
            a.physical_interval->second <= std::numeric_limits<int64_t>::max() - s.address)
          << "Compact access has no fixed physical interval for the common partition";
      AddWindow(result, s.space, s.address + a.physical_interval->first,
                s.address + a.physical_interval->second);
    }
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
      CHECK(!(writes_gm && (op.reads_gm || op.writes_gm)) && !(reads_gm && op.writes_gm))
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

template <class Query, class Position>
void PopulateStorage(NumericalNode& node, const Cuts& cuts, Query query, Position position) {
  for (const auto& [space, points] : cuts) {
    for (auto it = points.begin(); it != points.end() && std::next(it) != points.end(); ++it) {
      const auto facts = query(space, *it, *std::next(it));
      CHECK(facts.quality == RegionBoundaryQuality::Exact)
          << "Region selectors cannot refine this physical interval";
      auto& cell = node.storage.emplace_back();
      auto copy = [&](const auto& ports, bool first) {
        for (const auto& port : ports) {
          auto& p = port.access.write
                        ? (first ? cell.first_writer : cell.last_writer)
                        : (first ? cell.first_readers : cell.last_readers)[static_cast<size_t>(port.pipe)];
          const auto n = position(port);
          CHECK(!p || *p == n) << "Region selector has ambiguous original occurrence in one cell";
          p = n;
        }
      };
      copy(facts.first_conflicts, true);
      copy(facts.outstanding, false);
    }
  }
}

void ObservePipe(NumericalNode& node, PipeType pipe, Ord first, Ord last) {
  const auto p = static_cast<size_t>(pipe);
  CHECK(p < kPipeCount) << "Unknown pipe at sequence boundary";
  if (!node.first[p]) node.first[p] = first;
  node.last[p] = last;
}

Node CompactNode(const CompactBody& body, const Cuts& cuts) {
  auto n = std::make_shared<NumericalNode>();
  n->length = body.Length();
  for (size_t i = 0; i < body.segment.sites.size(); ++i)
    ObservePipe(*n, body.segment.sites[i].pipe, i, n->length - body.segment.sites.size() + i);
  PopulateStorage(
      *n, cuts,
      [&](MemorySpace space, int64_t a, int64_t b) {
        return QueryExactRegionBytes(
            body.child, {body.child.Owner().get(), space, backend::BufferSyncByteWindow{a, b}, true},
            {PipeType::ALL, 0});
      },
      [&](const auto& fact) { return body.Encode(fact); });
  size_t ports = 0, queries = 0;
  BuildNumericalLeafOrder(
      *n, [&](Ord i) { return body.Pipe(i); },
      [&](Ord a, bool ac, Ord b, bool bc) { return body.Ordered(a, ac, b, bc); }, ports, queries);
  return n;
}

void IndexFinitePositions(RegionSequenceProof& proof, size_t activation) {
  const auto& trace = proof.epilogue->cases[activation].occurrences;
  for (size_t i = 0; i < trace.size(); ++i) {
    const auto& occurrence = trace[i];
    auto& cut = proof.finite_cuts.at(occurrence.cut.get());
    std::vector<int64_t> coordinates;
    INTERNAL_CHECK(cut.frames.size() == occurrence.frames.size()) << "Finite trace lost a lexical frame";
    for (size_t k = 0; k < cut.frames.size(); ++k) {
      INTERNAL_CHECK(cut.frames[k] == occurrence.frames[k].first) << "Finite trace changed lexical frames";
      coordinates.push_back(occurrence.frames[k].second);
    }
    const bool unique = cut.positions[activation].emplace(std::move(coordinates), i).second;
    INTERNAL_CHECK(unique) << "Finite trace repeats an original cut at the same visit";
  }
}

size_t FiniteBoundaryPosition(const RegionSequenceFiniteCut& cut, size_t activation,
                              const RegionByteFact& fact) {
  INTERNAL_CHECK(cut.frames.size() == fact.visits.size()) << "Finite selector has a different frame depth";
  std::vector<int64_t> coordinates;
  for (size_t i = 0; i < fact.visits.size(); ++i) {
    const auto& visit = fact.visits[i];
    INTERNAL_CHECK(visit.frame == cut.frames[i].get() && visit.ordinal)
        << "Finite selector lost its concrete original visit";
    coordinates.push_back(*visit.ordinal);
  }
  return cut.positions.at(activation).at(coordinates);
}

Node FiniteNode(const RegionSequenceProof& proof, RegionCrossingQueries& selections, size_t activation,
                const Cuts& cuts) {
  const auto& tail = *proof.epilogue;
  const auto& t = tail.cases[activation];
  auto n = std::make_shared<NumericalNode>();
  n->leaf = 1;
  n->length = t.occurrences.size();
  for (size_t i = 0; i < t.occurrences.size(); ++i) {
    ObservePipe(*n, t.occurrences[i].pipe, i, i);
  }
  PopulateStorage(
      *n, cuts,
      [&](MemorySpace space, int64_t a, int64_t b) {
        return selections
            .Select({nullptr, {}, activation},
                    {tail.owner.get(), space, backend::BufferSyncByteWindow{a, b}, true}, {PipeType::ALL, 0})
            ->Boundary();
      },
      [&](const auto& fact) {
        return FiniteBoundaryPosition(proof.finite_cuts.at(fact.cut.get()), activation, fact);
      });
  size_t ports = 0, queries = 0;
  BuildNumericalLeafOrder(
      *n, [&](Ord i) { return t.occurrences[i].pipe; },
      [&](Ord a, bool ac, Ord b, bool bc) { return (a == b && ac == bc) || t.order.Precedes(a, ac, b, bc); },
      ports, queries);
  return n;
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

// The closed-prefix binder can append a reverse set/wait to a one-way
// transaction inside a loop. Bound that repair's order before publishing
// the logical recipe. The ACK publishes the destination's current prefix
// after its forward wait, so this replay includes both native completions
// and accumulated imports. Any subset of such ACKs yields a subset of
// these relations, including when a cut executes once despite being nested.
void VerifyServices(const RegionSequenceProof& proof, size_t activation,
                    const std::vector<std::set<PipeType>>& sources) {
  const auto& trace = proof.epilogue->cases[activation].occurrences;
  const auto& prefix = *proof.cases[activation]->left;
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
void SelectServices(const RegionSequenceProof& proof, size_t activation, const CompactBody& body,
                    RegionSequenceServices& services) {
  const auto& t = proof.epilogue->cases[activation];
  const auto& parent = proof.cases[activation];
  if (t.occurrences.empty()) return;
  const auto& left = *parent->left;
  const auto& right = *parent->right;
  std::vector<std::set<PipeType>> sources(t.occurrences.size());
  for (const auto& pair : t.order.demands) sources[pair.second].insert(t.occurrences[pair.first].pipe);
  for (const auto& edge : parent->crossings) {
    if (edge.native) continue;
    const auto [c, i] = edge.source;
    const auto [d, j] = edge.target;
    INTERNAL_CHECK(c % 2 && d % 2 == 0) << "Non-demand sequence crossing";
    sources[right.chains[d][j]].insert(body.Pipe(left.chains[c][i]));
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
RegionReachability FinitePosition(const RegionSequenceFiniteCut& cut, size_t activation,
                                  const RegionPayloadEvent& event, Ord prefix, NumericalEvent& result) {
  if (event.visits.size() != cut.frames.size()) {
    return RegionReachability::Unavailable;
  }
  std::vector<int64_t> coordinates;
  for (size_t i = 0; i < event.visits.size(); ++i) {
    const auto& [frame, ordinal] = event.visits[i];
    if (frame != cut.frames[i] || !ordinal || *ordinal < 0) {
      return RegionReachability::Unavailable;
    }
    coordinates.push_back(*ordinal);
  }
  const auto visits = cut.positions.find(activation);
  if (visits == cut.positions.end()) {
    return RegionReachability::Absent;
  }
  const auto position = visits->second.find(coordinates);
  if (position == visits->second.end()) {
    return RegionReachability::Absent;
  }
  result = {prefix + position->second, event.completion};
  return RegionReachability::Ordered;
}
}  // namespace

RegionReachability RegionSequenceProof::OrderedOriginal(size_t activation, const RegionPayloadEvent& from,
                                                        const RegionPayloadEvent& to) const {
  if (activation >= cases.size()) return RegionReachability::Unavailable;
  const auto& loop = compact->ExactAnalysis().State().input.segments[segment];
  const auto lookup = [&](const RegionPayloadEvent& e, NumericalEvent& result) {
    if (const auto cut = finite_cuts.find(e.cut.get()); cut != finite_cuts.end()) {
      return FinitePosition(cut->second, activation, e, static_cast<Ord>(loop.count) * loop.sites.size(),
                            result);
    }
    const auto cut = compact_sites.find(e.cut.get());
    if (e.visits.size() != 1 || e.visits[0].first != compact->Scope() || !e.visits[0].second ||
        *e.visits[0].second < 0 || cut == compact_sites.end()) {
      return RegionReachability::Unavailable;
    }
    if (*e.visits[0].second >= loop.count) {
      return RegionReachability::Absent;
    }
    result = {static_cast<Ord>(*e.visits[0].second) * loop.sites.size() + cut->second, e.completion};
    return RegionReachability::Ordered;  // Reflexive presence of this event.
  };
  NumericalEvent a, b;
  const auto x = lookup(from, a), y = lookup(to, b);
  if (x == RegionReachability::Unavailable || y == RegionReachability::Unavailable)
    return RegionReachability::Unavailable;
  if (x == RegionReachability::Absent || y == RegionReachability::Absent) return RegionReachability::Absent;
  return Ordered(activation, a, b);
}

RegionReachability RegionSequenceProof::Ordered(size_t activation, NumericalEvent from,
                                                NumericalEvent to) const {
  if (activation >= cases.size()) return RegionReachability::Unavailable;
  const auto& parent = cases[activation];
  if (from.first < 0 || to.first < 0 || from.first >= parent->length || to.first >= parent->length)
    return RegionReachability::Unavailable;
  const auto& t = epilogue->cases[activation];
  const CompactBody body{*compact, segment, compact->ExactAnalysis().State().input.segments[segment]};
  size_t steps = 0;
  NumericalOrderQuery query{[&](size_t leaf, Ord a, bool ac, Ord b, bool bc) {
                              if (!leaf) return body.Ordered(a, ac, b, bc);
                              return (a == b && ac == bc) || t.order.Precedes(a, ac, b, bc);
                            },
                            steps};
  return QueryNumericalOrder(query, parent, from.first, from.second, to.first, to.second)
             ? RegionReachability::Ordered
             : RegionReachability::Unordered;
}

const NumericalBoundary* RegionSequenceProof::Boundary(size_t activation, size_t cell) const {
  if (activation >= cases.size() || cell >= cells.size()) return nullptr;
  return &cases[activation]->storage.at(cell);
}

std::shared_ptr<const RegionSequenceProof> AnalyzeRegionSequence(
    const FunctionPtr& owner, const std::string& target, const SyncParameterBounds& parameters,
    const std::optional<std::pair<int64_t, int64_t>>& blocks, const std::set<size_t>& isolated) {
  const auto seq = As<SeqStmts>(owner->body_);
  if (!seq || owner->func_type_ != FunctionType::AIV) return nullptr;
  ForStmtPtr loop;
  bool structured_suffix = false;
  std::vector<StmtPtr> suffix;
  for (const auto& stmt : seq->stmts_) {
    if (!loop) {
      if (const auto candidate = As<ForStmt>(stmt)) {
        if (!candidate->return_vars_.empty() || !candidate->iter_args_.empty()) {
          return nullptr;
        }
        loop = candidate;
        continue;
      }
      const auto def = As<AssignStmt>(stmt);
      if (!def) return nullptr;
      const auto call = As<Call>(def->value_);
      if (!call || !backend::QualifyBufferSyncNonPayload(call, target)) return nullptr;
    } else {
      structured_suffix |= As<IfStmt>(stmt) || As<ForStmt>(stmt);
    }
    suffix.push_back(stmt);
  }
  if (!loop || !structured_suffix) return nullptr;
  auto epilogue = MutableCopy(owner);
  epilogue->body_ = std::make_shared<SeqStmts>(std::move(suffix), seq->span_);
  const auto tail = std::make_shared<ExactFiniteVecSync>(
      AnalyzeExactFiniteVecSync(epilogue, target, blocks, parameters, isolated, true));
  CHECK(!tail->active_visit_prefix && !tail->masked_repeated_region && !tail->nested_active_rows)
      << "Finite epilogue lacks a complete activation inventory";
  const SyncRegionBindings bindings(owner, target, parameters, blocks);
  const auto compact = TryPrepareEventfulSyncChild(owner, loop, target, bindings, false, parameters, blocks);
  CHECK(compact.child) << "Compact sequence child: " << compact.reason;
  const auto body = QualifyCompact(*compact.child);
  const auto cuts = Partition(body, *tail);
  size_t cells = 0, occurrences = 0;
  for (const auto& [space, points] : cuts) cells += points.size();
  for (const auto& t : tail->cases) occurrences += 1 + t.occurrences.size();
  CHECK(occurrences <= kMaxCaseCellWork / std::max<size_t>(1, cells))
      << "Regional case/partition work budget exceeded";
  RegionCrossingQueries selections(tail);
  const auto left = CompactNode(body, cuts);
  auto proof = std::make_shared<RegionSequenceProof>();
  proof->compact = compact.child;
  proof->segment = body.region;
  proof->epilogue = tail;
  for (const auto& [cut, frames] : tail->original_frames) {
    proof->finite_cuts.emplace(cut, RegionSequenceFiniteCut{frames, {}});
  }
  const auto originals = CompactOriginalCuts(*compact.child, body.segment);
  for (size_t i = 0; i < originals.size(); ++i) proof->compact_sites.emplace(originals[i].get(), i);
  for (const auto& [space, points] : cuts) {
    for (auto it = points.begin(); it != points.end() && std::next(it) != points.end(); ++it) {
      proof->cells.push_back({owner.get(), space, backend::BufferSyncByteWindow{*it, *std::next(it)}, true});
    }
  }
  const bool scalar_serial = backend::RequireLocalSyncExecutionContract(target).scalar_prefix_serialized;
  for (size_t i = 0; i < tail->cases.size(); ++i) {
    IndexFinitePositions(*proof, i);
    const auto right = FiniteNode(*proof, selections, i, cuts);
    proof->cases.push_back(MergeNumericalNodes(left, right, {}, scalar_serial));
  }
  return proof;
}

FunctionPtr RealizeRegionSequence(const RegionSequenceProof& proof) {
  RegionSequenceServices services;
  const CompactBody body{*proof.compact, proof.segment,
                         proof.compact->ExactAnalysis().State().input.segments[proof.segment]};
  for (size_t i = 0; i < proof.cases.size(); ++i) SelectServices(proof, i, body, services);
  return ExportRegionSequence(proof.compact->Owner(), proof.compact, *proof.epilogue, services);
}
}  // namespace pypto::ir::sync
