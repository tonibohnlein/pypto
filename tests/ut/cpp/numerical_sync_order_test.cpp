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

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <type_traits>
#include <utility>
#include <vector>

#include "pypto/core/error.h"
#include "src/ir/transforms/utils/conservative_sync_dataflow.h"
#include "src/ir/transforms/utils/numerical_sync_merge.h"
#include "src/ir/transforms/utils/physical_sync_allocation.h"
#include "src/ir/transforms/utils/physical_sync_replay.h"
#include "src/ir/transforms/utils/sync_family_matching.h"

namespace {
using pypto::ir::sync::CompactSyncBuilder;
using pypto::ir::sync::CompactSyncResult;
using pypto::ir::sync::CompactSyncView;
static_assert(!std::is_default_constructible_v<CompactSyncResult>);
static_assert(!std::is_copy_constructible_v<CompactSyncView>);
static_assert(!std::is_copy_assignable_v<CompactSyncView>);
static_assert(!std::is_move_assignable_v<CompactSyncView>);
static_assert(std::is_copy_constructible_v<CompactSyncResult>);
static_assert(std::is_const_v<std::remove_reference_t<decltype(std::declval<CompactSyncResult&>().State())>>);

void CheckCompletionCover() {
  using pypto::ir::sync::SelectConservativeCompletionCover;
  const std::vector<bool> no_base{false, false};
  const std::vector<std::vector<bool>> mutual{{true, true}, {true, true}};
  // Either descriptor alone suffices. Independent deletion of both loses both
  // requirements; the actual production kernel must retain exactly one.
  assert(SelectConservativeCompletionCover(no_base, mutual) == std::vector<size_t>{1});
  assert(SelectConservativeCompletionCover(no_base, {{true, false}, {false, true}, {true, true}}) ==
         std::vector<size_t>{2});
  bool malformed = false;
  try {
    (void)SelectConservativeCompletionCover(no_base, {{true}});
  } catch (const pypto::InternalError&) {
    malformed = true;
  }
  assert(malformed);
  bool uncovered = false;
  try {
    (void)SelectConservativeCompletionCover(no_base, {{true, false}});
  } catch (const pypto::InternalError&) {
    uncovered = true;
  }
  assert(uncovered);
  // Independently enumerate every 3x3 advertisement and base mask. Compare
  // coverage and individual necessity, not the implementation's count state.
  for (unsigned base_bits = 0; base_bits < 8; ++base_bits) {
    for (unsigned bits = 0; bits < 512; ++bits) {
      std::vector<bool> base(3);
      std::vector<std::vector<bool>> matrix(3, std::vector<bool>(3));
      bool admissible = true;
      for (size_t column = 0; column < 3; ++column) {
        base[column] = (base_bits & (1U << column)) != 0;
        bool covered = base[column];
        for (size_t row = 0; row < 3; ++row) {
          matrix[row][column] = (bits & (1U << (row * 3 + column))) != 0;
          covered = covered || matrix[row][column];
        }
        admissible = admissible && covered;
      }
      if (!admissible) continue;
      const auto selected = SelectConservativeCompletionCover(base, matrix);
      const auto complete = [&](std::optional<size_t> omitted) {
        for (size_t column = 0; column < 3; ++column) {
          bool covered = base[column];
          for (const auto row : selected)
            if (!omitted || row != *omitted) covered = covered || matrix[row][column];
          if (!covered) return false;
        }
        return true;
      };
      assert(complete(std::nullopt));
      for (const auto row : selected) assert(!complete(row));
    }
  }
}

void CheckPublishedLifetime() {
  // Returning a copy destroys both the builder and the first published owner.
  // The copy must retain the exact moved inventory, not borrowed member refs.
  auto retained = [] {
    CompactSyncBuilder builder;
    builder.State().input.hardware_target = "a2a3";
    builder.State().crossing_demands.push_back({{0, 2, 1}, {1, 0, 0}});
    const auto* inventory = builder.State().crossing_demands.data();
    auto published = std::move(builder).Publish();
    auto copy = published;
    assert(copy.State().crossing_demands.data() == inventory);
    assert(&copy.State() == &published.State());
    assert(&copy.Diagnostics() == &published.Diagnostics());
    return copy;
  }();
  assert(retained.State().input.hardware_target == "a2a3");
  assert(std::get<1>(retained.State().crossing_demands.front().first) == 2);
  CompactSyncBuilder another;
  another.State().input.hardware_target = "different construction";
  auto distinct = std::move(another).Publish();
  assert(&distinct.State() != &retained.State());
  assert(retained.State().input.hardware_target == "a2a3");
}

void CheckCanonicalizedConsumingQueues() {
  using pypto::ir::PipeType;
  using pypto::ir::sync::replay::QueryQueues;
  using pypto::ir::sync::replay::Step;
  using pypto::ir::sync::replay::StepKind;
  const Step set_a{StepKind::Set, {PipeType::MTE2, PipeType::MTE1}, 1};
  const Step set_b{StepKind::Set, {PipeType::FIX, PipeType::M}, 2};
  const Step wait_a{StepKind::Wait, set_a.direction, set_a.id};
  const Step wait_b{StepKind::Wait, set_b.direction, set_b.id};
  QueryQueues first(false), second(false);
  assert(first.Apply(set_a) && first.Apply(set_b));
  assert(second.Apply(set_b) && second.Apply(set_a));
  auto first_copy = first;
  auto second_copy = second;
  const auto canonical = QueryQueues::Canonicalize(first, first_copy);
  assert(canonical == QueryQueues::Canonicalize(second, second_copy));
  assert(canonical == QueryQueues::Canonicalize(first, first_copy));
  assert(first.SameState(second));
  assert(!first.AllConsumed() && !second.AllConsumed());
  assert(first.Apply(wait_a) && first.Apply(wait_b) && first.AllConsumed());
  assert(second.Apply(wait_b) && second.Apply(wait_a) && second.AllConsumed());

  // Tracked publications include their actual dynamic SET even when the
  // captured payload prefix is empty. Normalization must preserve that rank.
  QueryQueues baseline(false, true), candidate(false, true);
  baseline.Skip();
  candidate.Skip();
  assert(baseline.Apply(set_a) && baseline.Apply(set_b));
  assert(candidate.Apply(set_b) && candidate.Apply(set_a));
  const auto staged = QueryQueues::Canonicalize(baseline, candidate);
  assert(staged == QueryQueues::Canonicalize(baseline, candidate));
  assert(baseline.PublicationCut(wait_a) < baseline.PublicationCut(wait_b));
  assert(candidate.PublicationCut(wait_a) > candidate.PublicationCut(wait_b));
  assert(!baseline.SameState(candidate));
  assert(baseline.Apply(wait_a) && baseline.PublicationCut(wait_a) == 0);
  // Consumption alone is not a return witness at the publisher.
  assert(!baseline.Apply(set_a));
  assert(baseline.Apply(wait_b) && baseline.AllConsumed());
}
void CheckFamilyEndpointCoordinates() {
  using pypto::ir::sync::DecodeSyncFamilyEndpoint;
  using pypto::ir::sync::Occurrence;
  using pypto::ir::sync::PhysicalSyncFamily;
  using pypto::ir::sync::SyncEmptyAxes;
  using pypto::ir::sync::SyncEndpointKind;
  constexpr auto source = SyncEndpointKind::Source;
  constexpr auto target = SyncEndpointKind::Target;
  constexpr auto flat = SyncEmptyAxes::ContiguousVisits;
  constexpr auto scoped = SyncEmptyAxes::Singleton;
  PhysicalSyncFamily family{3, 7, 5, 11, 10, 20, 1, {}};
  assert(DecodeSyncFamilyEndpoint(family, 0, source, flat) == Occurrence(3, 10, 7));
  assert(DecodeSyncFamilyEndpoint(family, 0, target, scoped) == Occurrence(5, 20, 11));
  family.count = 3;
  assert(DecodeSyncFamilyEndpoint(family, 2, source, flat) == Occurrence(3, 12, 7));
  // Empty Cartesian axes mean singleton even at ordinal zero. The flat
  // convention must never silently make a missing scoped map executable.
  assert(!DecodeSyncFamilyEndpoint(family, 0, source, scoped));
  assert(!DecodeSyncFamilyEndpoint(family, -1, source, flat));
  assert(!DecodeSyncFamilyEndpoint(family, 3, source, flat));
  family.count = 0;
  assert(!DecodeSyncFamilyEndpoint(family, 0, source, flat));
  family.count = -1;
  assert(!DecodeSyncFamilyEndpoint(family, 0, source, flat));

  // Independent nested enumeration: nonunit and unequal endpoint strides leave
  // holes and model reset-local coordinates. Frame legality is checked by the
  // production callers, not by this arithmetic-only decoder.
  for (int64_t outer = 1; outer <= 4; ++outer) {
    for (int64_t inner = 1; inner <= 5; ++inner) {
      family.count = outer * inner;
      family.axes = {{nullptr, outer, 12, 20}, {nullptr, inner, 2, 3}};
      int64_t ordinal = 0;
      for (int64_t i = 0; i < outer; ++i) {
        for (int64_t j = 0; j < inner; ++j, ++ordinal) {
          assert(DecodeSyncFamilyEndpoint(family, ordinal, source, scoped) ==
                 Occurrence(3, 10 + 12 * i + 2 * j, 7));
          assert(DecodeSyncFamilyEndpoint(family, ordinal, target, scoped) ==
                 Occurrence(5, 20 + 20 * i + 3 * j, 11));
          assert(DecodeSyncFamilyEndpoint(family, ordinal, source, flat) ==
                 DecodeSyncFamilyEndpoint(family, ordinal, source, scoped));
        }
      }
    }
  }
  family.count = 2;
  family.axes = {{nullptr, 2, 0, 3}};
  assert(DecodeSyncFamilyEndpoint(family, 1, source, scoped) == Occurrence(3, 10, 7));
  assert(DecodeSyncFamilyEndpoint(family, 1, target, scoped) == Occurrence(5, 23, 11));
  family.axes.front().count = 3;
  assert(!DecodeSyncFamilyEndpoint(family, 0, source, scoped));
  family.axes.front().count = 0;
  assert(!DecodeSyncFamilyEndpoint(family, 0, source, scoped));
  family.axes.front().count = -1;
  assert(!DecodeSyncFamilyEndpoint(family, 0, source, scoped));
  family.axes.front().count = 2;
  family.axes.front().source_stride = -1;
  assert(!DecodeSyncFamilyEndpoint(family, 0, source, scoped));
  family.axes.front().source_stride = 1;
  family.source_first = -1;
  assert(!DecodeSyncFamilyEndpoint(family, 0, source, scoped));
  family.source_first = std::numeric_limits<int64_t>::max();
  assert(!DecodeSyncFamilyEndpoint(family, 1, source, scoped));
  family.axes.clear();
  assert(!DecodeSyncFamilyEndpoint(family, 1, source, flat));
  family.source_first = 10;
  family.count = std::numeric_limits<int64_t>::max();
  family.axes = {{nullptr, family.count, 1, 1}, {nullptr, family.count, 1, 1}, {nullptr, family.count, 1, 1}};
  assert(!DecodeSyncFamilyEndpoint(family, 0, source, scoped));
}

void CheckPeriodicFamilyMatching() {
  using pypto::ir::sync::CoversSyncFamilyMatching;
  using pypto::ir::sync::PhysicalSyncFamily;
  using pypto::ir::sync::SyncEndpointDomain;
  using pypto::ir::sync::SyncEndpointFrame;
  const auto source_frame = std::make_shared<SyncEndpointFrame>();
  const auto wait_frame = std::make_shared<SyncEndpointFrame>();
  source_frame->region = 0;
  wait_frame->region = 2;
  source_frame->loops.push_back({nullptr, 8, 0, 1, nullptr});
  wait_frame->loops.push_back({nullptr, 8, 0, 1, nullptr});
  const auto domain = [](const auto& frame, int64_t first, int64_t end, int64_t step) {
    return std::make_shared<const SyncEndpointDomain>(SyncEndpointDomain{frame, {{first, end}}, {step}});
  };
  PhysicalSyncFamily combined{0, 1, 2, 3, 0, 1, 4, {1, 2}};
  combined.source_domain = domain(source_frame, 0, 7, 2);
  combined.target_domain = domain(wait_frame, 1, 8, 2);
  combined.axes = {{nullptr, 4, 2, 2, 2, 2}};
  PhysicalSyncFamily odd{0, 1, 2, 3, 2, 3, 2, {}};
  odd.source_domain = domain(source_frame, 2, 8, 4);
  odd.target_domain = domain(wait_frame, 3, 9, 4);
  odd.axes = {{nullptr, 2, 4, 4, 4, 4}};
  // Half-open bounds differ while the last actual visits still match.
  assert(CoversSyncFamilyMatching(combined, odd));
  ++odd.count;
  assert(!CoversSyncFamilyMatching(combined, odd));
  --odd.count;

  PhysicalSyncFamily single{0, 1, 2, 3, 2, 3, 1, {}};
  single.source_domain = domain(source_frame, 2, 3, 1);
  single.target_domain = domain(wait_frame, 3, 4, 1);
  assert(CoversSyncFamilyMatching(combined, single));
  // Both cuts and the ID are still legal after the shift. The WAIT for
  // record one has moved to record three, the next publication on ID two.
  single.target_first = 7;
  single.target_domain = domain(wait_frame, 7, 8, 1);
  assert(!CoversSyncFamilyMatching(combined, single));
  // A stride outside the published progression is also invalid.
  odd.target_domain = domain(wait_frame, 3, 8, 3);
  assert(!CoversSyncFamilyMatching(combined, odd));

  const auto nested_source = std::make_shared<SyncEndpointFrame>(*source_frame);
  const auto nested_wait = std::make_shared<SyncEndpointFrame>(*wait_frame);
  nested_source->loops.push_back({nullptr, 3, 0, 1, nullptr});
  nested_wait->loops.push_back({nullptr, 5, 0, 1, nullptr});
  const auto nested = [](const auto& frame, int64_t begin, int64_t end, int64_t stride, int64_t inner) {
    return std::make_shared<const SyncEndpointDomain>(
        SyncEndpointDomain{frame, {{begin, end}, {inner, inner + 1}}, {stride, 1}});
  };
  combined.source_domain = nested(nested_source, 0, 7, 2, 2);
  combined.target_domain = nested(nested_wait, 1, 8, 2, 4);
  combined.source_first = 2;
  combined.target_first = 9;
  combined.axes = {{nullptr, 4, 6, 10, 2, 2}};
  odd.source_domain = nested(nested_source, 2, 7, 4, 2);
  odd.target_domain = nested(nested_wait, 3, 8, 4, 4);
  odd.source_first = 8;
  odd.target_first = 19;
  odd.axes = {{nullptr, 2, 12, 20, 4, 4}};
  // Same logical record indices through different original mixed radices.
  assert(CoversSyncFamilyMatching(combined, odd));
  odd.axes.front().target_stride = odd.axes.front().source_stride;
  assert(!CoversSyncFamilyMatching(combined, odd));
}

using pypto::ir::PipeType;
using pypto::ir::sync::AnalyzeFiniteSync;
using pypto::ir::sync::BuildNumericalLeafOrder;
using pypto::ir::sync::BuildNumericalMergeOrder;
using pypto::ir::sync::FiniteOccurrence;
using pypto::ir::sync::FiniteSyncInput;
using pypto::ir::sync::FiniteSyncResult;
using pypto::ir::sync::IndexNumericalPositions;
using pypto::ir::sync::InvertNumericalRows;
using pypto::ir::sync::kNumericalChains;
using pypto::ir::sync::kPipeCount;
using pypto::ir::sync::MergeNumericalNodes;
using pypto::ir::sync::NumericalCrossing;
using pypto::ir::sync::NumericalEvent;
using pypto::ir::sync::NumericalNode;
using pypto::ir::sync::NumericalOrderQuery;
using pypto::ir::sync::NumericalOrdinal;
using pypto::ir::sync::NumericalPortPrecedes;
using pypto::ir::sync::NumericalPositiveOrder;
using pypto::ir::sync::NumericalRow;
using pypto::ir::sync::QueryNumericalOrder;
using Graph = std::vector<std::vector<bool>>;
using Node = std::shared_ptr<const NumericalNode>;

Graph Closure(Graph graph) {
  for (size_t i = 0; i < graph.size(); ++i) graph[i][i] = true;
  for (size_t k = 0; k < graph.size(); ++k)
    for (size_t i = 0; i < graph.size(); ++i)
      for (size_t j = 0; j < graph.size(); ++j) graph[i][j] = graph[i][j] || (graph[i][k] && graph[k][j]);
  return graph;
}

FiniteSyncResult ScanPartition(std::vector<FiniteOccurrence> occurrences,
                               const std::vector<pypto::ir::sync::Demand>& prerequisites = {}) {
  FiniteSyncInput input;
  input.occurrences = std::move(occurrences);
  input.covered_cells = {0, 1, 2};
  input.exact_accesses = true;
  input.prerequisites = prerequisites;
  return AnalyzeFiniteSync(input);
}

Node PartitionedLeaf(size_t id, const FiniteSyncResult& finite, const NumericalPositiveOrder& positive = {}) {
  auto node = std::make_shared<NumericalNode>();
  node->leaf = id;
  node->length = finite.pipes.size();
  for (size_t c = 0; c < 3; ++c) {
    const auto boundary = finite.Boundary(c);
    assert(boundary);
    auto& out = node->storage.emplace_back();
    out.first_writer = boundary->first_writer;
    out.last_writer = boundary->last_writer;
    for (size_t p = 0; p < kPipeCount; ++p) {
      out.first_readers[p] = boundary->first_readers[p];
      out.last_readers[p] = boundary->last_readers[p];
    }
  }
  for (size_t i = 0; i < finite.pipes.size(); ++i) {
    const auto p = finite.pipes[i];
    if (!node->first[p]) {
      node->first[p] = i;
    }
    node->last[p] = i;
  }
  const auto pipe = [&](NumericalOrdinal i) { return finite.pipes.at(static_cast<size_t>(i)); };
  const NumericalPositiveOrder exact = [&](NumericalOrdinal a, bool ac, NumericalOrdinal b, bool bc) {
    return (a == b && ac == bc) || finite.Precedes(static_cast<size_t>(a), ac, static_cast<size_t>(b), bc);
  };
  size_t ports = 0, queries = 0;
  BuildNumericalLeafOrder(*node, pipe, positive ? positive : exact, ports, queries, !positive);
  return node;
}

std::vector<NumericalCrossing> WithoutCrossing(const NumericalNode& node, NumericalEvent source,
                                              NumericalEvent target) {
  const auto a = node.left->positions.at(source);
  const auto b = node.right->positions.at(target);
  auto edges = node.crossings;
  edges.erase(std::remove_if(edges.begin(), edges.end(),
                            [&](const auto& edge) { return edge.source == a && edge.target == b; }),
              edges.end());
  return edges;
}

void CheckPartitionedComposition(bool mixed) {
  // A writes two adjacent byte cells. B reads the second cell and writes a
  // third. C reads the third cell and independently reads the first cell.
  // Only A's direct crossing protects that independent read. Assuming order
  // between C's two reads would allow the route through B to replace it.
  const FiniteOccurrence a0{PipeType::V, true, {}, {0, 1}}, b0{PipeType::MTE2, true, {1}, {2}},
      c0{PipeType::MTE3, true, {2}, {}}, c1{PipeType::V, true, {0}, {}},
      c2{PipeType::MTE3, true, {}, {}}, c3{PipeType::S, true, {}, {}};
  const auto oracle = ScanPartition({a0, b0, c0, c1, c2, c3}, {{1, 4}});
  const NumericalPositiveOrder extra = [](NumericalOrdinal a, bool ac, NumericalOrdinal b, bool bc) {
    return a == 2 && ac && b == 3 && !bc;
  };
  const auto a = PartitionedLeaf(0, ScanPartition({a0}));
  const auto b = PartitionedLeaf(1, ScanPartition({b0}));
  const auto c = PartitionedLeaf(2, ScanPartition({c0, c1, c2, c3}),
                                 mixed ? extra : NumericalPositiveOrder{});
  assert(!NumericalPortPrecedes(*c, 0, false, 1, false));
  // Closing one sparse positive proof over the native completion chain
  // orders the earlier MTE3 completion as well.
  assert(NumericalPortPrecedes(*c, 0, true, 3, false) == mixed);
  const auto ab = MergeNumericalNodes(a, b, {}, true);
  const auto bc = MergeNumericalNodes(b, c, {{{0, true}, {2, false}}}, true);
  const auto abc_left = MergeNumericalNodes(ab, c, {{{1, true}, {2, false}}}, true);
  const auto abc_right = MergeNumericalNodes(a, bc, {}, true);
  // The explicit B-to-C2 prerequisite is already supplied by the storage
  // crossing to C0 followed by the native issue chain to C2.
  assert(WithoutCrossing(*bc, {0, true}, {2, false}).size() == bc->crossings.size());
  assert(WithoutCrossing(*abc_left, {1, true}, {2, false}).size() == abc_left->crossings.size());
  assert(MergeNumericalNodes(abc_left, std::make_shared<NumericalNode>(), {}, true) == abc_left);
  const std::array<Node, 3> leaves{a, b, c};
  size_t steps = 0;
  const NumericalOrderQuery query{
      [&](size_t id, NumericalOrdinal from, bool sc, NumericalOrdinal to, bool tc) {
        return NumericalPortPrecedes(*leaves.at(id), from, sc, to, tc);
      },
      steps};
  for (const auto& root : {abc_left, abc_right}) {
    size_t excess = 0;
    for (size_t i = 0; i < 2 * oracle.ranks.size(); ++i) {
      for (size_t j = 0; j < 2 * oracle.ranks.size(); ++j) {
        const bool required = i == j || oracle.Precedes(i / 2, i % 2, j / 2, j % 2);
        const bool present = QueryNumericalOrder(query, root, i / 2, i % 2, j / 2, j % 2);
        assert(!required || present);
        excess += present && !required;
      }
    }
    assert(mixed ? excess > 0 : excess == 0);
    if (mixed) {
      std::cout << "mixed partition " << (root == abc_left ? "(A;B);C" : "A;(B;C)") << " has " << excess
                << " excess event relations\n";
    }
    auto broken = std::make_shared<NumericalNode>();
    broken->left = root->left;
    broken->right = root->right;
    broken->length = root->length;
    std::set<NumericalEvent> ports;
    for (const auto& port : root->positions) {
      ports.insert(port.first);
    }
    auto edges = WithoutCrossing(*root, {0, true}, {3 - root->left->length, false});
    assert(edges.size() + 1 == root->crossings.size());
    BuildNumericalMergeOrder(broken, ports, std::move(edges));
    assert(oracle.Precedes(0, true, 3, false));
    assert(!QueryNumericalOrder(query, broken, 0, true, 3, false));
  }
}

void CheckQualifiedScalarCrossing() {
  const auto finite = ScanPartition({{PipeType::S, true, {}, {}}});
  const auto a = PartitionedLeaf(0, finite);
  const auto b = PartitionedLeaf(1, finite);
  const auto qualified = MergeNumericalNodes(a, b, {}, true);
  const auto unqualified = MergeNumericalNodes(a, b, {}, false);
  assert(NumericalPortPrecedes(*qualified, 0, true, 1, false));
  assert(!NumericalPortPrecedes(*unqualified, 0, true, 1, false));
}

void CheckSparseLeafInterface() {
  const auto pipe = [](NumericalOrdinal) { return PipeType::V; };
  const auto unknown = [](NumericalOrdinal, bool, NumericalOrdinal, bool) { return false; };
  const auto b = PartitionedLeaf(1, ScanPartition({{PipeType::V, true, {}, {}}}));
  auto a = std::make_shared<NumericalNode>();
  a->length = 3;
  a->storage.resize(b->storage.size());
  a->first[PipeType::V] = 0;
  a->last[PipeType::V] = 2;
  a->retained_ports.emplace(1, false);
  size_t ports = 0, queries = 0;
  BuildNumericalLeafOrder(*a, pipe, unknown, ports, queries, false);
  assert(a->positions.count({1, false}) && !a->positions.count({1, true}));
  assert(NumericalPortPrecedes(*a, 1, false, 2, true));
  assert(!NumericalPortPrecedes(*a, 1, false, 0, true));

  // Projection keeps the specifically requested issue without inventing a
  // completion port, even after the child's last native port is discarded.
  const auto parent = MergeNumericalNodes(a, b, {}, false);
  assert(parent->positions.count({1, false}) && !parent->positions.count({1, true}));
  assert(NumericalPortPrecedes(*parent, 1, false, 3, true));

  NumericalNode oversized;
  constexpr size_t oversized_ports = 2048;
  oversized.length = oversized_ports;
  for (size_t i = 0; i < oversized_ports; ++i) {
    oversized.retained_ports.emplace(i, false);
  }
  const auto queries_before = queries;
  bool refused = false;
  try {
    BuildNumericalLeafOrder(oversized, pipe, unknown, ports, queries, false);
  } catch (const pypto::ValueError&) {
    refused = true;
  }
  assert(refused && queries == queries_before && oversized.positions.empty());
}

struct Fixture {
  std::mt19937 random;
  std::vector<Graph> leaf_graphs;
  size_t comparisons = 0, query_steps = 0;
  explicit Fixture(uint32_t seed) : random(seed) {}

  std::pair<Node, Graph> Leaf(size_t count) {
    Graph graph(2 * count, std::vector<bool>(2 * count));
    auto node = std::make_shared<NumericalNode>();
    node->length = count;
    node->leaf = leaf_graphs.size();
    std::vector<size_t> pipes;
    for (size_t i = 0; i < count; ++i) {
      const auto pipe = random() % 3;
      pipes.push_back(pipe);
      graph[2 * i][2 * i + 1] = true;
      for (size_t j = 0; j < i; ++j) {
        if (pipe == pipes[j]) {
          graph[2 * j][2 * i] = true;
          graph[2 * j + 1][2 * i + 1] = true;
        }
        if (random() % 3 == 0) graph[2 * j + 1][2 * i] = true;
      }
      node->chains[2 * pipe].push_back(i);
      node->chains[2 * pipe + 1].push_back(i);
    }
    auto closure = Closure(graph);
    leaf_graphs.push_back(closure);
    IndexNumericalPositions(*node);
    for (size_t c = 0; c < kNumericalChains; ++c) {
      for (auto source : node->chains[c]) {
        NumericalRow row;
        for (size_t d = 0; d < kNumericalChains; ++d) {
          row[d] = node->chains[d].size();
          for (size_t j = 0; j < node->chains[d].size(); ++j)
            if (closure[2 * source + c % 2][2 * node->chains[d][j] + d % 2]) {
              row[d] = j;
              break;
            }
        }
        node->forward[c].push_back(row);
      }
    }
    InvertNumericalRows(*node);
    return {node, graph};
  }

  std::pair<Node, Graph> Merge(const std::pair<Node, Graph>& a, const std::pair<Node, Graph>& b,
                               bool select_ports) {
    auto parent = std::make_shared<NumericalNode>();
    parent->left = a.first;
    parent->right = b.first;
    parent->length = a.first->length + b.first->length;
    const size_t offset = a.second.size();
    Graph graph(offset + b.second.size(), std::vector<bool>(offset + b.second.size()));
    for (size_t i = 0; i < offset; ++i)
      for (size_t j = 0; j < offset; ++j) graph[i][j] = a.second[i][j];
    for (size_t i = 0; i < b.second.size(); ++i)
      for (size_t j = 0; j < b.second.size(); ++j) graph[offset + i][offset + j] = b.second[i][j];
    std::vector<NumericalCrossing> edges;
    std::set<NumericalEvent> ports;
    for (const auto& [event, position] : a.first->positions) {
      if (!select_ports || !position.second ||
          position.second + 1 == a.first->chains[position.first].size() || random() % 2)
        ports.insert(event);
      for (const auto& [target, other] : b.first->positions) {
        if (random() % 7) continue;
        edges.push_back({position, other, false});
        graph[2 * event.first + event.second][offset + 2 * target.first + target.second] = true;
      }
    }
    for (const auto& [event, position] : b.first->positions)
      if (!select_ports || !position.second ||
          position.second + 1 == b.first->chains[position.first].size() || random() % 2)
        ports.emplace(a.first->length + event.first, event.second);
    // Concatenated chain rows require the native links between both children.
    // The order service consumes these links; it must not invent them.
    for (size_t chain = 0; chain < kNumericalChains; ++chain) {
      const auto& left = a.first->chains[chain];
      const auto& right = b.first->chains[chain];
      if (left.empty() || right.empty()) continue;
      edges.push_back({{chain, left.size() - 1}, {chain, 0}, true});
      graph[2 * left.back() + chain % 2][offset + 2 * right.front() + chain % 2] = true;
    }
    BuildNumericalMergeOrder(parent, ports, edges);
    // The order service does not generate, remove, or reinterpret handoffs.
    assert(parent->crossings.size() == edges.size());
    assert(parent->storage.empty());
    return {parent, graph};
  }

  void Check(const std::pair<Node, Graph>& composed) {
    const auto closure = Closure(composed.second);
    const NumericalOrderQuery query{
        [&](size_t leaf, NumericalOrdinal a, bool ac, NumericalOrdinal b, bool bc) {
          return leaf_graphs.at(leaf).at(2 * a + ac).at(2 * b + bc);
        },
        query_steps};
    for (size_t a = 0; a < closure.size(); ++a)
      for (size_t b = 0; b < closure.size(); ++b) {
        assert(QueryNumericalOrder(query, composed.first, a / 2, a % 2, b / 2, b % 2) == closure[a][b]);
        ++comparisons;
      }
    // All exported rows must agree with the independent flattened graph.
    for (const auto& [a, pa] : composed.first->positions)
      for (const auto& [b, pb] : composed.first->positions)
        assert((composed.first->forward[pa.first][pa.second][pb.first] <= static_cast<int64_t>(pb.second)) ==
               closure[2 * a.first + a.second][2 * b.first + b.second]);
  }
};
}  // namespace

int main() {
  CheckCompletionCover();
  CheckPublishedLifetime();
  CheckCanonicalizedConsumingQueues();
  CheckFamilyEndpointCoordinates();
  CheckPeriodicFamilyMatching();
  CheckPartitionedComposition(false);
  CheckPartitionedComposition(true);
  CheckQualifiedScalarCrossing();
  CheckSparseLeafInterface();
  size_t comparisons = 0;
  for (uint32_t seed = 0; seed < 2000; ++seed) {
    Fixture fixture(seed);
    const auto a = fixture.Leaf(1 + seed % 4);
    const auto b = fixture.Leaf(1 + (seed / 4) % 4);
    const auto c = fixture.Leaf(1 + (seed / 16) % 4);
    const auto ab = fixture.Merge(a, b, true);
    fixture.Check(ab);
    fixture.Check(fixture.Merge(ab, c, true));
    const auto bc = fixture.Merge(b, c, true);
    fixture.Check(bc);
    fixture.Check(fixture.Merge(a, bc, false));
    comparisons += fixture.comparisons;
  }
  std::cout << "2000 supplied-order graphs, " << comparisons << " event-query comparisons passed\n";
}
