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

#ifndef PYPTO_IR_TRANSFORMS_DSA_REUSE_EXECUTION_ORDER_H_
#define PYPTO_IR_TRANSFORMS_DSA_REUSE_EXECUTION_ORDER_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"

namespace pypto::ir::dsa_adapter::reuse_access {

/// Abstract execution resource of one access. Two accesses on distinct
/// resources may execute asynchronously, so physical reuse across them needs a
/// completion handoff.
enum class AccessResource : uint8_t {
  InboundDma,
  OutboundDma,
  L0ToExternal,
  L1ToL0,
  L0ToL1,
  UbToL1,
  L1ToUb,
  UbToL0,
  L0ToUb,
  VectorCompute,
  MatrixCompute,
  ScalarAccess,
};

constexpr size_t kResourceCount = static_cast<size_t>(AccessResource::ScalarAccess) + 1;
constexpr size_t ResourceIndex(AccessResource resource) { return static_cast<size_t>(resource); }

/**
 * @brief O(1) happens-before queries over the statement dependency DAG.
 *
 * Every access-bearing statement carries exactly one abstract resource, and a
 * resource is modelled as one completion-ordered issue chain. Adding that
 * chain order to the dependency edges makes the resources a chain cover of the
 * happens-before order, so one vector clock per node decides an ordering query
 * by reading a single component. Building the index costs O(k * (V + E)).
 *
 * Nodes are created in traversal order and every edge runs from a lower node
 * id to a higher one, so node id order is a linear extension and one forward
 * relaxation pass suffices.
 */
class OrderIndex {
 public:
  static constexpr size_t kNoChain = std::numeric_limits<size_t>::max();

  size_t AddNode(size_t region) {
    regions_.push_back(region);
    clocks_.emplace_back();
    clocks_.back().fill(0);
    successors_.emplace_back();
    chain_.push_back(kNoChain);
    chain_index_.push_back(0);
    return clocks_.size() - 1;
  }

  void AddEdge(size_t from, size_t to) {
    INTERNAL_CHECK(from < to && to < clocks_.size())
        << "Internal error: DSA ordering edge " << from << " -> " << to << " is not forward";
    successors_[from].push_back(to);
  }

  /// Place a statement on its resource chain. Returns false when the node is
  /// already on a different chain, which the caller must treat as unsupported.
  bool PlaceOnChain(size_t node, size_t chain, size_t index) {
    INTERNAL_CHECK(node < clocks_.size() && chain < kResourceCount)
        << "Internal error: invalid DSA chain placement";
    if (chain_[node] != kNoChain) return chain_[node] == chain;
    chain_[node] = chain;
    chain_index_[node] = index;
    return true;
  }

  // Compound dependencies summarize all subtree uses, including optional
  // operands. Keep them in the reachability graph only.
  void MarkCompound(size_t node) { regions_[node] = 0; }

  // A matched GM version and byte window can enter a child region.
  // Never import the aggregate predecessors of its enclosing If.
  void AddReloadDependency(size_t store, size_t load) {
    if (regions_[store] == regions_[load]) return;
    AddEdge(store, load);
    reloads_.emplace(load, store);
  }

  // The exit node is appended immediately after the two arms. A missing
  // arm or early exit provides no new must-completion information.
  void RecordJoin(size_t parent, size_t yes, size_t no) {
    joins_.emplace(clocks_.size(), Join{parent, yes, no});
  }

  void Finalize() {
    // A second clock is needed only for structured control flow. Within
    // each straight-line region, chain the actual unconditional operations
    // even if an intervening branch also issued work on that resource.
    std::vector<std::array<size_t, kResourceCount>> last;
    if (std::find(regions_.begin(), regions_.end(), 0) != regions_.end()) {
      must_.assign(clocks_.size(), {});
      last.resize(*std::max_element(regions_.begin(), regions_.end()) + 1);
    }
    // Pending meets are consumed by the next issue on that resource.
    // Separate destination clocks prevent an unrelated operation at the
    // end of an arm from proving completion on another pipe.
    std::map<std::pair<size_t, size_t>, Clock> pending;
    const auto arm_exit = [&](size_t region, size_t resource) {
      Clock result{};
      const size_t issue = last[region][resource];
      if (issue) result = must_[issue - 1];
      // A nested join can itself end the arm without another issue.
      if (const auto it = pending.find({region, resource}); it != pending.end()) {
        Merge(result, it->second);
        pending.erase(it);
      }
      return result;
    };
    auto join = joins_.begin();
    auto reload = reloads_.begin();
    for (size_t node = 0; node < clocks_.size(); ++node) {
      if (join != joins_.end() && join->first == node) {
        const auto [parent, yes, no] = join->second;
        ++join;
        if (yes < last.size() && no < last.size()) {
          for (size_t r = 0; r < kResourceCount; ++r) {
            auto common = arm_exit(yes, r);
            const auto other = arm_exit(no, r);
            bool any = false;
            for (size_t k = 0; k < kResourceCount; ++k) {
              common[k] = std::min(common[k], other[k]);
              any |= common[k] != 0;
            }
            if (any) Merge(pending[{parent, r}], common);
          }
        }
      }
      if (reload != reloads_.end() && reload->first == node) {
        if (!must_.empty()) Merge(must_[node], must_[reload->second]);
        ++reload;
      }
      if (chain_[node] != kNoChain) {
        if (!must_.empty() && regions_[node] != 0) {
          if (!pending.empty()) {
            const auto it = pending.find({regions_[node], chain_[node]});
            if (it != pending.end()) {
              Merge(must_[node], it->second);
              pending.erase(it);
            }
          }
          auto& prior = last[regions_[node]][chain_[node]];
          if (prior != 0) Merge(must_[node], must_[prior - 1]);
          prior = node + 1;
          must_[node][chain_[node]] = chain_index_[node] + 1;
        }
        auto& own = clocks_[node][chain_[node]];
        own = std::max<uint64_t>(own, chain_index_[node] + 1);
      }
      for (size_t successor : successors_[node]) {
        Merge(clocks_[successor], clocks_[node]);
        if (!must_.empty() && regions_[node] != 0 && regions_[successor] == regions_[node]) {
          Merge(must_[successor], must_[node]);
        }
      }
    }
  }

  /// Reachability in the modeled statement/resource order. Callers must
  /// separately establish control feasibility and asynchronous release.
  [[nodiscard]] bool HappensBefore(size_t earlier, size_t later) const {
    if (earlier == later) return false;
    const size_t chain = chain_[earlier];
    if (chain == kNoChain) return false;
    return clocks_[later][chain] > chain_index_[earlier];
  }

  // The caller checks that both endpoints execute. Only same-resource
  // order is implicit across regions. A dependency chain may retire an
  // access only if all its intermediate operations are guaranteed to run.
  [[nodiscard]] bool MustPrecede(size_t earlier, size_t later) const {
    if (!HappensBefore(earlier, later)) return false;
    if (must_.empty() || chain_[earlier] == chain_[later]) return true;
    return regions_[earlier] == regions_[later] && must_[later][chain_[earlier]] > chain_index_[earlier];
  }

  [[nodiscard]] bool SameRegion(size_t a, size_t b) const {
    return regions_[a] != 0 && regions_[a] == regions_[b];
  }

  [[nodiscard]] uint64_t ChainIndexOf(size_t node) const { return chain_index_[node]; }

  /// Insert newly proved nodes into the same abstract resource chains.
  /// Existing edges are retained and become redundant where a node is inserted.
  [[nodiscard]] OrderIndex WithAdditionalAccesses(const std::map<size_t, AccessResource>& additions) const {
    OrderIndex augmented = *this;
    std::array<std::optional<size_t>, kResourceCount> last{};
    std::array<uint64_t, kResourceCount> next{};
    for (size_t node = 0; node < chain_.size(); ++node) {
      augmented.clocks_[node].fill(0);
      if (const auto found = additions.find(node); found != additions.end()) {
        INTERNAL_CHECK(chain_[node] == kNoChain || chain_[node] == ResourceIndex(found->second));
        augmented.chain_[node] = ResourceIndex(found->second);
      }
      const size_t resource = augmented.chain_[node];
      if (resource == kNoChain) continue;
      augmented.chain_index_[node] = next[resource]++;
      if (const auto prior = last[resource]) augmented.AddEdge(*prior, node);
      last[resource] = node;
    }
    augmented.Finalize();
    return augmented;
  }

 private:
  using Clock = std::array<uint64_t, kResourceCount>;
  static void Merge(Clock& target, const Clock& source) {
    for (size_t i = 0; i < kResourceCount; ++i) target[i] = std::max(target[i], source[i]);
  }
  struct Join {
    size_t parent, yes, no;
  };
  std::map<size_t, Join> joins_;
  std::map<size_t, size_t> reloads_;
  std::vector<Clock> clocks_;
  std::vector<Clock> must_;
  std::vector<size_t> regions_;
  std::vector<std::vector<size_t>> successors_;
  std::vector<size_t> chain_;
  std::vector<uint64_t> chain_index_;
};

}  // namespace pypto::ir::dsa_adapter::reuse_access

#endif  // PYPTO_IR_TRANSFORMS_DSA_REUSE_EXECUTION_ORDER_H_
