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

#ifndef SRC_IR_TRANSFORMS_UTILS_SYNC_FAMILY_MATCHING_H_
#define SRC_IR_TRANSFORMS_UTILS_SYNC_FAMILY_MATCHING_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>

#include "pypto/ir/transforms/utils/compact_sync_analysis.h"

namespace pypto::ir::sync {

// The event-order proof uses flattened visits while the emitter uses original
// loop digits. Both must describe the same active progression at each cut.
inline bool CheckSyncFamilyEndpoint(const PhysicalSyncFamily& family, bool publication) {
  const auto& domain = publication ? family.source_domain : family.target_domain;
  const auto region = publication ? family.source_region : family.target_region;
  if (!domain || !domain->frame || domain->frame->region != region ||
      domain->ranges.size() != domain->frame->loops.size() ||
      (!domain->steps.empty() && domain->steps.size() != domain->ranges.size()) ||
      family.axes.size() > domain->ranges.size()) {
    return false;
  }
  constexpr auto max = std::numeric_limits<int64_t>::max();
  __int128 radix = 1, first_visit = 0, cardinality = 1;
  for (size_t i = domain->ranges.size(); i-- > 0;) {
    const auto [first, end] = domain->ranges[i];
    const auto step = domain->steps.empty() ? 1 : domain->steps[i];
    const auto& frame = domain->frame->loops[i];
    if (first < 0 || end <= first || step <= 0) {
      return false;
    }
    const auto count = 1 + (end - first - 1) / step;
    if (first + (count - 1) * step >= frame.count) {
      return false;
    }
    if (i < family.axes.size()) {
      const auto& axis = family.axes[i];
      const auto stride = publication ? axis.source_stride : axis.target_stride;
      if (axis.frame != frame.loop || axis.count != count || (count > 1 && stride != radix * step)) {
        return false;
      }
    } else if (count != 1) {
      return false;
    }
    cardinality *= count;
    first_visit += radix * first;
    radix *= frame.count;
    if (radix > max) {
      return false;
    }
  }
  return cardinality == family.count &&
         first_visit == (publication ? family.source_first : family.target_first);
}

// Verify that each member SET and WAIT still denotes the same record after
// scoped families are combined. Checking the endpoint sets separately would
// allow a WAIT to be shifted to another publication in the same active domain.
// Domains use corresponding original prefix digits; trailing digits in a
// deeper endpoint are fixed at the only visit in that dimension.
inline bool CoversSyncFamilyMatching(const PhysicalSyncFamily& cover, const PhysicalSyncFamily& members) {
  if (cover.source_region != members.source_region || cover.source_site != members.source_site ||
      cover.target_region != members.target_region || cover.target_site != members.target_site) {
    return false;
  }
  if (!CheckSyncFamilyEndpoint(cover, true) || !CheckSyncFamilyEndpoint(cover, false) ||
      !CheckSyncFamilyEndpoint(members, true) || !CheckSyncFamilyEndpoint(members, false) ||
      cover.source_domain->frame != members.source_domain->frame ||
      cover.target_domain->frame != members.target_domain->frame) {
    return false;
  }
  // Express the smaller progression in record indices of the covering
  // endpoint. Equal indices at both ends preserve the original pairing.
  using Progression = std::tuple<int64_t, int64_t, int64_t>;
  const auto project = [](const auto& whole, const auto& part, size_t axis) -> std::optional<Progression> {
    if (axis >= whole.ranges.size()) {
      return Progression{0, 0, 1};
    }
    const auto [first, end] = whole.ranges[axis];
    const auto [begin, stop] = part.ranges[axis];
    const auto step = whole.steps.empty() ? 1 : whole.steps[axis];
    const auto stride = part.steps.empty() ? 1 : part.steps[axis];
    if (begin < first || (begin - first) % step != 0) {
      return std::nullopt;
    }
    const auto count = 1 + (stop - begin - 1) / stride;
    const auto last = begin + (count - 1) * stride;
    if (last >= end || (count > 1 && stride % step != 0)) {
      return std::nullopt;
    }
    return Progression{(begin - first) / step, count == 1 ? 0 : stride / step, count};
  };
  const auto axes = std::max(cover.source_domain->ranges.size(), cover.target_domain->ranges.size());
  for (size_t axis = 0; axis < axes; ++axis) {
    const auto publication = project(*cover.source_domain, *members.source_domain, axis);
    const auto consumption = project(*cover.target_domain, *members.target_domain, axis);
    if (!publication || publication != consumption) {
      return false;
    }
  }
  return true;
}

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_SYNC_FAMILY_MATCHING_H_
