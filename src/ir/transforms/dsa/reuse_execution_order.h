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

  size_t AddNode() {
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

  void Finalize() {
    for (size_t node = 0; node < clocks_.size(); ++node) {
      if (chain_[node] != kNoChain) {
        auto& own = clocks_[node][chain_[node]];
        own = std::max<uint64_t>(own, chain_index_[node] + 1);
      }
      for (size_t successor : successors_[node]) {
        for (size_t component = 0; component < kResourceCount; ++component) {
          clocks_[successor][component] = std::max(clocks_[successor][component], clocks_[node][component]);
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
  std::vector<std::array<uint64_t, kResourceCount>> clocks_;
  std::vector<std::vector<size_t>> successors_;
  std::vector<size_t> chain_;
  std::vector<uint64_t> chain_index_;
};

}  // namespace pypto::ir::dsa_adapter::reuse_access

#endif  // PYPTO_IR_TRANSFORMS_DSA_REUSE_EXECUTION_ORDER_H_
