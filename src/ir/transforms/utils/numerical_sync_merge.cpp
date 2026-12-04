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

#include "src/ir/transforms/utils/numerical_sync_merge.h"

#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "src/ir/transforms/utils/sync_region_boundary.h"

namespace pypto::ir::sync {
NumericalOrdinal NumericalAdd(NumericalOrdinal a, NumericalOrdinal b) {
  NumericalOrdinal value;
  CHECK(!__builtin_add_overflow(a, b, &value)) << "Numerical composition identity exceeds wide range";
  return value;
}
NumericalBoundary MergeNumericalBoundary(const NumericalBoundary& a, const NumericalBoundary& b,
                                         NumericalOrdinal offset) {
  auto shifted = [&](const std::optional<NumericalOrdinal>& value) -> std::optional<NumericalOrdinal> {
    return value ? std::optional<NumericalOrdinal>(NumericalAdd(offset, *value)) : std::nullopt;
  };
  NumericalBoundary out;
  out.first_writer = a.first_writer ? a.first_writer : shifted(b.first_writer);
  out.last_writer = b.last_writer ? shifted(b.last_writer) : a.last_writer;
  for (size_t p = 0; p < kPipeCount; ++p) {
    out.first_readers[p] = a.first_readers[p]
                               ? a.first_readers[p]
                               : (!a.first_writer ? shifted(b.first_readers[p]) : std::nullopt);
    out.last_readers[p] =
        b.last_readers[p] ? shifted(b.last_readers[p]) : (!b.last_writer ? a.last_readers[p] : std::nullopt);
  }
  return out;
}
std::set<NumericalEvent> NumericalPorts(const NumericalNode& node, size_t& visits) {
  auto ports = node.retained_ports;
  visits += ports.size();
  auto add = [&](const std::optional<NumericalOrdinal>& position) {
    ++visits;
    if (position) {
      ports.emplace(*position, false);
      ports.emplace(*position, true);
    }
  };
  for (const auto& boundary : node.storage) {
    add(boundary.first_writer);
    add(boundary.last_writer);
    for (size_t p = 0; p < kPipeCount; ++p) {
      add(boundary.first_readers[p]);
      add(boundary.last_readers[p]);
    }
  }
  for (size_t p = 0; p < kPipeCount; ++p) {
    add(node.first[p]);
    add(node.last[p]);
  }
  return ports;
}
void IndexNumericalPositions(NumericalNode& node) {
  for (size_t c = 0; c < kNumericalChains; ++c) {
    CHECK(node.chains[c].size() <= static_cast<size_t>(std::numeric_limits<int64_t>::max()))
        << "Numerical port chain exceeds signed rank range";
    for (size_t i = 0; i < node.chains[c].size(); ++i)
      node.positions.emplace(NumericalEvent{node.chains[c][i], c % 2 != 0}, NumericalPosition{c, i});
  }
}
void InvertNumericalRows(NumericalNode& node) {
  for (size_t d = 0; d < kNumericalChains; ++d) {
    node.reverse[d].resize(node.chains[d].size());
    for (auto& row : node.reverse[d]) row.fill(-1);
    for (size_t c = 0; c < kNumericalChains; ++c) {
      size_t source = 0;
      for (size_t target = 0; target < node.chains[d].size(); ++target) {
        while (source < node.chains[c].size() && node.forward[c][source][d] <= static_cast<int64_t>(target))
          ++source;
        node.reverse[d][target][c] = static_cast<int64_t>(source) - 1;
      }
    }
  }
}
namespace {
// An arbitrary sparse callback can force inspection of every forward pair.
// Bound that work independently of the number of original payload visits.
constexpr size_t kSparseLeafPortLimit = 1024;

void CountInterface(const NumericalNode& node, CompactSyncDiagnostics& work) {
  for (const auto& chain : node.chains) {
    work.interface_ports += chain.size();
    work.interface_entries += 2 * kNumericalChains * chain.size();
  }
}
NumericalRow EmptyRow(const NumericalNode& node) {
  NumericalRow result;
  for (size_t c = 0; c < kNumericalChains; ++c) result[c] = static_cast<int64_t>(node.chains[c].size());
  return result;
}
void BuildExactLeafRows(NumericalNode& node, const NumericalPositiveOrder& precedes, size_t& queries) {
  for (size_t c = 0; c < kNumericalChains; ++c) {
    node.forward[c].resize(node.chains[c].size());
    for (size_t d = 0; d < kNumericalChains; ++d) {
      size_t target = 0;
      for (size_t source = 0; source < node.chains[c].size(); ++source) {
        while (target < node.chains[d].size()) {
          ++queries;
          if (precedes(node.chains[c][source], c % 2, node.chains[d][target], d % 2)) {
            break;
          }
          ++target;
        }
        node.forward[c][source][d] = static_cast<int64_t>(target);
      }
    }
  }
}
void BuildSparseLeafRows(NumericalNode& node, const NumericalPositiveOrder& precedes, size_t& queries) {
  const auto empty = EmptyRow(node);
  for (size_t c = 0; c < kNumericalChains; ++c) {
    node.forward[c].resize(node.chains[c].size(), empty);
  }
  // Original event order is topological, with issue immediately before its
  // completion. Each successor's finished row proves a chain suffix.
  for (auto it = node.positions.rbegin(); it != node.positions.rend(); ++it) {
    const auto& [event, position] = *it;
    const auto [chain, rank] = position;
    auto& row = node.forward[chain][rank];
    row[chain] = static_cast<int64_t>(rank);
    const auto join = [&](const NumericalPosition& successor) {
      const auto& reachable = node.forward[successor.first][successor.second];
      for (size_t d = 0; d < kNumericalChains; ++d) {
        row[d] = std::min(row[d], reachable[d]);
      }
    };
    if (rank + 1 < node.chains[chain].size()) {
      join({chain, rank + 1});
    }
    if (!event.second) {
      // An extra issue port may have no matching completion port. Its own
      // unindexed completion still precedes the next indexed completion.
      const auto& completions = node.chains[chain + 1];
      const auto first = std::lower_bound(completions.begin(), completions.end(), event.first);
      if (first != completions.end()) {
        join({chain + 1, static_cast<size_t>(first - completions.begin())});
      }
    }
    for (auto target = it.base(); target != node.positions.end(); ++target) {
      const auto& [next_event, next_position] = *target;
      if (row[next_position.first] <= static_cast<int64_t>(next_position.second)) {
        continue;
      }
      ++queries;
      if (precedes(event.first, event.second, next_event.first, next_event.second)) {
        join(next_position);
      }
    }
  }
}
struct Projection {
  std::array<std::vector<int64_t>, kNumericalChains> next, previous;
};
Projection Project(const NumericalNode& child, const NumericalNode& parent,
                   const std::array<std::vector<int64_t>, kNumericalChains>& selected, bool right) {
  Projection result;
  for (size_t c = 0; c < kNumericalChains; ++c) {
    const auto& keep = selected[c];
    const int64_t offset = right ? parent.left_projection[c].size() : 0;
    result.next[c].resize(child.chains[c].size() + 1, parent.chains[c].size());
    result.previous[c].resize(child.chains[c].size(), -1);
    size_t at = 0;
    for (size_t i = 0; i < child.chains[c].size(); ++i) {
      while (at < keep.size() && keep[at] < static_cast<int64_t>(i)) ++at;
      if (at < keep.size()) result.next[c][i] = offset + at;
      const auto preceding = at < keep.size() && keep[at] == static_cast<int64_t>(i) ? at + 1 : at;
      if (preceding) result.previous[c][i] = offset + preceding - 1;
    }
  }
  return result;
}
struct TwoMinimum {
  std::optional<std::pair<int64_t, size_t>> first, second;
  void Insert(int64_t value, size_t identity) {
    if (!first || value < first->first) {
      second = first;
      first = {{value, identity}};
    } else if (!second || value < second->first) {
      second = {{value, identity}};
    }
  }
  bool OtherAtMost(size_t identity, int64_t limit) const {
    const auto& chosen = first && first->second != identity ? first : second;
    return chosen && chosen->first <= limit;
  }
};
std::vector<NumericalCrossing> ReduceCrossings(const NumericalNode& a, const NumericalNode& b,
                                               const std::vector<NumericalCrossing>& all,
                                               CompactSyncDiagnostics& work) {
  std::vector<bool> redundant(all.size());
  for (size_t c = 0; c < kNumericalChains; ++c) {
    if (a.chains[c].empty()) continue;
    for (size_t d = 0; d < kNumericalChains; ++d) {
      if (b.chains[d].empty()) continue;
      std::vector<std::vector<size_t>> points(a.chains[c].size()), queries(a.chains[c].size());
      for (size_t i = 0; i < all.size(); ++i) {
        const auto& edge = all[i];
        if (edge.source.first == c && edge.target.first == d) points[edge.source.second].push_back(i);
        const auto threshold = a.forward[edge.source.first][edge.source.second][c];
        if (!edge.native && threshold < static_cast<int64_t>(a.chains[c].size()))
          queries[threshold].push_back(i);
      }
      TwoMinimum best;
      for (size_t rank = a.chains[c].size(); rank-- > 0;) {
        // Inclusive activation: ties enter before queries at this rank.
        for (size_t i : points[rank]) best.Insert(all[i].target.second, i);
        for (size_t i : queries[rank]) {
          ++work.crossing_tests;
          const auto& target = all[i].target;
          if (best.OtherAtMost(i, b.reverse[target.first][target.second][d])) redundant[i] = true;
        }
      }
    }
  }
  std::vector<NumericalCrossing> result;
  for (size_t i = 0; i < all.size(); ++i)
    if (!redundant[i]) result.push_back(all[i]);
  return result;
}
void BuildCrossIndex(NumericalNode& node) {
  const auto& a = *node.left;
  const auto& b = *node.right;
  // Rank buckets, not comparison sorting or an expanded relation table.
  for (size_t c = 0; c < kNumericalChains; ++c) {
    for (size_t d = 0; d < kNumericalChains; ++d) {
      auto& index = node.crossing_index[c][d];
      std::vector<std::optional<int64_t>> destinations(a.chains[c].size()), sources(b.chains[d].size());
      for (const auto& edge : node.crossings) {
        if (edge.source.first != c || edge.target.first != d) continue;
        auto& target = destinations[edge.source.second];
        if (!target || static_cast<int64_t>(edge.target.second) < *target) target = edge.target.second;
        auto& source = sources[edge.target.second];
        if (!source || static_cast<int64_t>(edge.source.second) > *source) source = edge.source.second;
      }
      for (size_t i = 0; i < destinations.size(); ++i)
        if (destinations[i]) index.forward.emplace_back(i, *destinations[i]);
      for (size_t i = index.forward.size(); i-- > 1;)
        index.forward[i - 1].second = std::min(index.forward[i - 1].second, index.forward[i].second);
      for (size_t i = 0; i < sources.size(); ++i)
        if (sources[i]) index.reverse.emplace_back(i, *sources[i]);
      for (size_t i = 1; i < index.reverse.size(); ++i)
        index.reverse[i].second = std::max(index.reverse[i - 1].second, index.reverse[i].second);
    }
  }
}
}  // namespace
void CountNumericalInterface(const NumericalNode& node, CompactSyncBuilder& result) {
  CountInterface(node, result.Diagnostics());
}
void BuildNumericalLeafOrder(NumericalNode& node, const std::function<PipeType(NumericalOrdinal)>& pipe,
                             const NumericalPositiveOrder& precedes, size_t& port_visits, size_t& queries,
                             bool exact) {
  INTERNAL_CHECK(!node.left && !node.right && node.positions.empty() && pipe && precedes)
      << "Numerical leaf order requires a fresh leaf, pipe mapping and order evidence";
  const auto ports = NumericalPorts(node, port_visits);
  if (!exact) {
    CHECK(ports.size() <= kSparseLeafPortLimit) << "Sparse numerical leaf exceeds interface port budget";
  }
  for (const auto& [ordinal, completion] : ports) {
    INTERNAL_CHECK(ordinal >= 0 && ordinal < node.length) << "Numerical leaf port is outside its domain";
    const size_t p = static_cast<size_t>(pipe(ordinal));
    INTERNAL_CHECK(p < kPipeCount) << "Numerical leaf port has an invalid pipe";
    node.chains[2 * p + completion].push_back(ordinal);
  }
  IndexNumericalPositions(node);
  if (exact) {
    BuildExactLeafRows(node, precedes, queries);
  } else {
    BuildSparseLeafRows(node, precedes, queries);
  }
  InvertNumericalRows(node);
}
bool NumericalPortPrecedes(const NumericalNode& node, NumericalOrdinal source, bool source_completion,
                           NumericalOrdinal target, bool target_completion) {
  const auto a = node.positions.find({source, source_completion});
  const auto b = node.positions.find({target, target_completion});
  INTERNAL_CHECK(a != node.positions.end() && b != node.positions.end())
      << "Numerical port order requires indexed endpoints";
  const auto [c, i] = a->second;
  const auto [d, j] = b->second;
  return node.forward[c][i][d] <= static_cast<int64_t>(j);
}
void BuildNumericalMergeOrder(const std::shared_ptr<NumericalNode>& node,
                              const std::set<NumericalEvent>& ports,
                              std::vector<NumericalCrossing> crossings) {
  CHECK(node && node->left && node->right && node->positions.empty())
      << "Numerical order merge requires a fresh parent and supplied children";
  const auto& a = node->left;
  const auto& b = node->right;
  CHECK(node->length == NumericalAdd(a->length, b->length)) << "Numerical order merge length mismatch";
  for (const auto& edge : crossings) {
    CHECK(edge.source.first < kNumericalChains && edge.target.first < kNumericalChains &&
          edge.source.second < a->chains[edge.source.first].size() &&
          edge.target.second < b->chains[edge.target.first].size())
        << "Numerical order crossing is outside supplied child ports";
  }
  node->crossings = std::move(crossings);
  const auto& all = node->crossings;
  for (size_t c = 0; c < kNumericalChains; ++c) {
    for (size_t i = 0; i < a->chains[c].size(); ++i)
      if (ports.count({a->chains[c][i], c % 2 != 0})) {
        node->chains[c].push_back(a->chains[c][i]);
        node->left_projection[c].push_back(i);
      }
    for (size_t i = 0; i < b->chains[c].size(); ++i) {
      const auto ordinal = NumericalAdd(a->length, b->chains[c][i]);
      if (ports.count({ordinal, c % 2 != 0})) {
        node->chains[c].push_back(ordinal);
        node->right_projection[c].push_back(i);
      }
    }
  }
  IndexNumericalPositions(*node);
  CHECK(node->positions.size() == ports.size()) << "Numerical order projection omitted a supplied port";
  const auto left = Project(*a, *node, node->left_projection, false);
  const auto right = Project(*b, *node, node->right_projection, true);
  for (size_t c = 0; c < kNumericalChains; ++c) {
    node->forward[c].resize(node->chains[c].size(), EmptyRow(*node));
    for (size_t i = 0; i < node->left_projection[c].size(); ++i)
      for (size_t d = 0; d < kNumericalChains; ++d)
        node->forward[c][i][d] = left.next[d][a->forward[c][node->left_projection[c][i]][d]];
    for (size_t i = 0; i < node->right_projection[c].size(); ++i)
      for (size_t d = 0; d < kNumericalChains; ++d)
        node->forward[c][i + node->left_projection[c].size()][d] =
            right.next[d][b->forward[c][node->right_projection[c][i]][d]];
    std::vector<std::vector<size_t>> activation(node->left_projection[c].size());
    for (size_t i = 0; i < all.size(); ++i) {
      const auto& source = all[i].source;
      const auto ancestor = a->reverse[source.first][source.second][c];
      if (ancestor < 0) continue;
      const auto last_source = left.previous[c][ancestor];
      if (last_source >= 0) activation[last_source].push_back(i);
    }
    auto active = EmptyRow(*node);
    for (size_t i = activation.size(); i-- > 0;) {
      for (size_t edge : activation[i]) {
        const auto& target = all[edge].target;
        for (size_t d = 0; d < kNumericalChains; ++d)
          active[d] = std::min(active[d], right.next[d][b->forward[target.first][target.second][d]]);
      }
      for (size_t d = 0; d < kNumericalChains; ++d)
        node->forward[c][i][d] = std::min(node->forward[c][i][d], active[d]);
    }
  }
  InvertNumericalRows(*node);
  BuildCrossIndex(*node);
}
namespace {
struct CrossingCandidates {
  CompactSyncDiagnostics& work;
  std::map<NumericalPrerequisite, bool> edges;

  void Add(NumericalOrdinal source, bool sc, NumericalOrdinal target, bool tc, bool native = false) {
    ++work.bridge_candidates;
    edges[{{source, sc}, {target, tc}}] |= native;
  }

  std::vector<NumericalCrossing> Resolve(const NumericalNode& a, const NumericalNode& b) const {
    std::vector<NumericalCrossing> crossings;
    crossings.reserve(edges.size());
    for (const auto& [edge, native] : edges) {
      const auto source = a.positions.find(edge.first);
      const auto target = b.positions.find(edge.second);
      INTERNAL_CHECK(source != a.positions.end() && target != b.positions.end())
          << "Numerical crossing requires indexed child endpoints";
      crossings.push_back({source->second, target->second, native});
    }
    return crossings;
  }
};
void MergeStorage(NumericalNode& node, CrossingCandidates& candidates,
                  const std::function<bool(size_t)>& skip_write_bridge) {
  const auto& a = *node.left;
  const auto& b = *node.right;
  CHECK(a.storage.size() == b.storage.size()) << "Numerical children have incompatible storage frames";
  for (size_t cell = 0; cell < a.storage.size(); ++cell) {
    const auto& left = a.storage[cell];
    const auto& right = b.storage[cell];
    node.storage.push_back(MergeNumericalBoundary(left, right, a.length));
    if (left.last_writer) {
      if (right.first_writer && !(skip_write_bridge && skip_write_bridge(cell))) {
        candidates.Add(*left.last_writer, true, *right.first_writer, false);
      }
      const SelectedBoundaryCell entry(right);
      FirstRegionConflicts(entry, SelectedCellAccess{true}, [&](const auto& issue, RegionOverlap) {
        if (!issue.write) {
          candidates.Add(*left.last_writer, true, issue.position, false);
        }
        return true;
      });
    }
    if (right.first_writer) {
      const SelectedBoundaryCell exit(left);
      OutstandingAtRegionExit(exit, SelectedCellAccess{}, [&](const auto& access, RegionOverlap) {
        if (!access.write) {
          candidates.Add(access.position, true, *right.first_writer, false);
        }
        return true;
      });
    }
  }
}
void MergeNative(NumericalNode& node, CrossingCandidates& candidates, bool scalar_serial) {
  const auto& a = *node.left;
  const auto& b = *node.right;
  for (size_t p = 0; p < kPipeCount; ++p) {
    node.first[p] = a.first[p];
    if (!node.first[p] && b.first[p]) {
      node.first[p] = NumericalAdd(a.length, *b.first[p]);
    }
    node.last[p] = a.last[p];
    if (b.last[p]) {
      node.last[p] = NumericalAdd(a.length, *b.last[p]);
    }
    if (a.last[p] && b.first[p]) {
      candidates.Add(*a.last[p], false, *b.first[p], false, true);
      candidates.Add(*a.last[p], true, *b.first[p], true, true);
      if (scalar_serial && p == static_cast<size_t>(PipeType::S)) {
        candidates.Add(*a.last[p], true, *b.first[p], false, true);
      }
    }
  }
  const auto matrix = static_cast<size_t>(PipeType::M);
  node.first_m_continuation = a.first[matrix] ? a.first_m_continuation : b.first_m_continuation;
  node.last_m_qualified = b.last[matrix] ? b.last_m_qualified : a.last_m_qualified;
}
std::shared_ptr<const NumericalNode> MergeOrderAndStorage(
    const std::shared_ptr<const NumericalNode>& a, const std::shared_ptr<const NumericalNode>& b,
    const std::vector<NumericalPrerequisite>& prerequisites, bool scalar_serial,
    const std::function<bool(size_t)>& skip_write_bridge, CompactSyncDiagnostics& work) {
  INTERNAL_CHECK(a && b) << "Numerical composition requires two supplied children";
  if (!a->length || !b->length) {
    INTERNAL_CHECK(prerequisites.empty()) << "Empty numerical child cannot have prerequisites";
    return a->length ? a : b;
  }
  auto node = std::make_shared<NumericalNode>();
  node->left = a;
  node->right = b;
  node->length = NumericalAdd(a->length, b->length);
  CrossingCandidates candidates{work, {}};
  MergeStorage(*node, candidates, skip_write_bridge);
  MergeNative(*node, candidates, scalar_serial);
  for (const auto& [source, target] : prerequisites) {
    candidates.Add(source.first, source.second, target.first, target.second);
  }
  node->retained_ports = a->retained_ports;
  for (const auto& [ordinal, completion] : b->retained_ports) {
    node->retained_ports.emplace(NumericalAdd(a->length, ordinal), completion);
  }
  const auto ports = NumericalPorts(*node, work.port_normalization_visits);
  // Reduce against the same positive child order across cells and prerequisites.
  const auto all = candidates.Resolve(*a, *b);
  BuildNumericalMergeOrder(node, ports, ReduceCrossings(*a, *b, all, work));
  CountInterface(*node, work);
  ++work.merge_nodes;
  return node;
}
bool CompactWriteBridgeExempt(const NumericalNode& a, const NumericalNode& b, size_t cell,
                              const CompactSyncBuilder& result) {
  const auto& state = result.State();
  if (cell < state.storage_classes.size() &&
      state.input.storage[state.storage_classes[cell].storage].disjoint_alias_writes) {
    return true;
  }
  // Matrix footprint protection requires adjacent qualified native M sites
  // with no intervening read. It creates no completion-to-issue order.
  const auto matrix = static_cast<size_t>(PipeType::M);
  const auto& left = a.storage[cell];
  const auto& right = b.storage[cell];
  const auto has_reader = [](const auto& value) { return value.has_value(); };
  return state.input.region_tree && a.last_m_qualified && a.last_m_qualified == b.first_m_continuation &&
         a.last_m_qualified->storage == state.storage_classes.at(cell).storage &&
         left.last_writer == a.last[matrix] && right.first_writer == b.first[matrix] &&
         std::none_of(left.last_readers.begin(), left.last_readers.end(), has_reader) &&
         std::none_of(right.first_readers.begin(), right.first_readers.end(), has_reader);
}
}  // namespace
std::shared_ptr<const NumericalNode> MergeNumericalNodes(std::shared_ptr<const NumericalNode> a,
                                                         std::shared_ptr<const NumericalNode> b,
                                                         CompactSyncBuilder& result) {
  const auto exempt = [&](size_t cell) { return CompactWriteBridgeExempt(*a, *b, cell, result); };
  return MergeOrderAndStorage(a, b, {}, false, exempt, result.Diagnostics());
}
std::shared_ptr<const NumericalNode> MergeNumericalNodes(
    std::shared_ptr<const NumericalNode> a, std::shared_ptr<const NumericalNode> b,
    const std::vector<NumericalPrerequisite>& prerequisites, bool scalar_serial) {
  CompactSyncDiagnostics work;
  return MergeOrderAndStorage(a, b, prerequisites, scalar_serial, {}, work);
}
}  // namespace pypto::ir::sync
