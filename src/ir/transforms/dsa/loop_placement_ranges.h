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

#ifndef PYPTO_IR_TRANSFORMS_DSA_LOOP_PLACEMENT_RANGES_H_
#define PYPTO_IR_TRANSFORMS_DSA_LOOP_PLACEMENT_RANGES_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"

namespace pypto::ir::dsa_adapter::loop_placement {

constexpr size_t kLoopPlacementSpanLimit = 32;
constexpr size_t kLoopPlacementSegmentLimit = 4096;

using LoopRanges = std::vector<std::pair<uint64_t, uint64_t>>;

class LoopPlacementBudget {
 public:
  bool Charge(size_t work = 1) {
    if (work > remaining_) {
      exhausted = true;
      return false;
    }
    remaining_ -= work;
    return true;
  }

  bool exhausted = false;

 private:
  size_t remaining_ = kLoopPlacementSegmentLimit;
};

inline LoopByteSpans TranslateRows(const std::optional<ReuseByteRows>& rows, uint64_t base,
                                   uint64_t allocation, LoopPlacementBudget& budget, const char** reason) {
  if (!rows) return std::nullopt;
  if (rows->rows == 0 || rows->width == 0) return LoopRanges{};
  if (rows->offset > allocation || rows->width > allocation - rows->offset ||
      (rows->rows > 1 &&
       (rows->pitch == 0 || rows->rows - 1 > (allocation - rows->offset - rows->width) / rows->pitch))) {
    *reason = "unproved_storage_bounds";
    return std::nullopt;
  }
  // Validation already checked base + allocation. The quotient above checks
  // all root-relative ends before expansion or arithmetic with the row count.
  const uint64_t begin = base + rows->offset;
  if (rows->pitch <= rows->width) {
    if (!budget.Charge()) return std::nullopt;
    return LoopRanges{{begin, begin + (rows->rows - 1) * rows->pitch + rows->width}};
  }
  if (rows->rows > kLoopPlacementSpanLimit) {
    *reason = "spans_per_access_limit";
    return std::nullopt;
  }
  if (!budget.Charge(static_cast<size_t>(rows->rows))) return std::nullopt;
  LoopRanges spans;
  for (uint64_t row = 0; row < rows->rows; ++row) {
    const uint64_t start = begin + row * rows->pitch;
    spans.emplace_back(start, start + rows->width);
  }
  return spans;
}

inline bool IsEmpty(const LoopByteSpans& bytes) { return bytes && bytes->empty(); }

// Sorted, disjoint input ranges allow a linear sweep. Account for each
// comparison before it can add a segment to the output.
inline LoopByteSpans IntersectLoopRanges(const LoopByteSpans& lhs, const LoopByteSpans& rhs,
                                         LoopPlacementBudget& budget) {
  if (IsEmpty(lhs) || IsEmpty(rhs)) return LoopRanges{};
  if (!lhs || !rhs) return std::nullopt;
  LoopRanges result;
  auto a = lhs->begin();
  auto b = rhs->begin();
  while (a != lhs->end() && b != rhs->end()) {
    if (!budget.Charge()) return std::nullopt;
    const auto begin = std::max(a->first, b->first);
    const auto end = std::min(a->second, b->second);
    if (begin < end) result.emplace_back(begin, end);
    if (a->second < b->second) {
      ++a;
    } else {
      ++b;
    }
  }
  return result;
}

inline LoopByteSpans SubtractLoopRanges(const LoopByteSpans& from, const LoopByteSpans& remove,
                                        bool remove_upper_bound, LoopPlacementBudget& budget) {
  if (remove_upper_bound && !remove) return LoopRanges{};
  if (!from || !remove || remove->empty()) return from;
  LoopRanges result;
  auto cut = remove->begin();
  for (const auto& [begin, end] : *from) {
    if (!budget.Charge()) return std::nullopt;
    auto cursor = begin;
    while (cut != remove->end()) {
      if (!budget.Charge()) return std::nullopt;
      if (cut->first >= end) break;
      if (cursor < cut->first) result.emplace_back(cursor, cut->first);
      cursor = std::max(cursor, cut->second);
      if (cursor >= end) break;
      ++cut;
    }
    if (cursor < end) result.emplace_back(cursor, end);
  }
  return result;
}

inline const char* ClassifyOverlap(const LoopByteSpans& must, const LoopByteSpans& may) {
  if (must && !must->empty()) return "guaranteed";
  if (!may) return "unresolved";
  return may->empty() ? "disjoint" : "possible";
}

}  // namespace pypto::ir::dsa_adapter::loop_placement

#endif  // PYPTO_IR_TRANSFORMS_DSA_LOOP_PLACEMENT_RANGES_H_
