/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef PYPTO_IR_TRANSFORMS_DSA_REUSE_GUARDED_TRANSFER_H_
#define PYPTO_IR_TRANSFORMS_DSA_REUSE_GUARDED_TRANSFER_H_

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace pypto::ir::dsa_adapter::reuse_access {

struct GuardedTransferState {
  // Indices into the original projected input retain its representative order.
  std::vector<size_t> first;
  std::vector<size_t> terminal;
};

// Compose two ordered regions. Their path-tagged endpoints preserve both
// branch alternatives and bypasses: only a right endpoint covering the left
// path can retire it, and only a left endpoint covering the right path can
// suppress its initial access. The supplied order is the frozen historical
// projection, not an independent proof of asynchronous completion.
template <typename Endpoint, typename Order, typename Key, typename Ordered, typename Covers,
          typename CountComparison>
GuardedTransferState ComposeGuarded(GuardedTransferState left, const GuardedTransferState& right,
                                    const std::vector<Endpoint>& accesses, const Order& order, Key key,
                                    Ordered ordered, Covers covers, CountComparison count_comparison) {
  std::vector<size_t> first = left.first;
  for (size_t index : right.first) {
    const auto& next = accesses[index];
    const bool preceded = std::any_of(left.first.begin(), left.first.end(), [&](size_t previous) {
      count_comparison();
      return ordered(order, accesses[previous], next) && covers(accesses[previous], next);
    });
    if (!preceded) first.push_back(index);
  }
  left.terminal.erase(
      std::remove_if(left.terminal.begin(), left.terminal.end(),
                     [&](size_t previous) {
                       const auto& old = accesses[previous];
                       return std::any_of(right.terminal.begin(), right.terminal.end(), [&](size_t index) {
                         count_comparison();
                         const auto& next = accesses[index];
                         if (key(old) == key(next) &&
                             order.ChainIndexOf(old.node) <= order.ChainIndexOf(next.node)) {
                           return true;
                         }
                         return ordered(order, old, next) && covers(next, old);
                       });
                     }),
      left.terminal.end());
  left.terminal.insert(left.terminal.end(), right.terminal.begin(), right.terminal.end());
  left.first = std::move(first);
  return left;
}

}  // namespace pypto::ir::dsa_adapter::reuse_access
#endif  // PYPTO_IR_TRANSFORMS_DSA_REUSE_GUARDED_TRANSFER_H_
