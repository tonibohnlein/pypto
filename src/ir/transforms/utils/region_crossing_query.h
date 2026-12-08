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

#ifndef SRC_IR_TRANSFORMS_UTILS_REGION_CROSSING_QUERY_H_
#define SRC_IR_TRANSFORMS_UTILS_REGION_CROSSING_QUERY_H_

#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "src/ir/transforms/utils/sync_region_boundary.h"

namespace pypto::ir::sync {

// Original lexical loop identities, outermost first. A symbolic ordinal requests
// a uniform answer over the frame under the owner's parameter assumptions.
using RegionVisitPath = std::vector<std::pair<ForStmtPtr, std::optional<int64_t>>>;

struct RegionVisitContext {
  ForStmtPtr scope;
  RegionVisitPath enclosing;
  std::optional<size_t> activation{};
};

std::vector<StmtPtr> CompactOriginalCuts(const EventfulSyncChild& child, const SyncSegment& segment);

struct RegionPayloadEvent {
  StmtPtr cut;
  RegionVisitPath visits;
  bool completion;
};

enum class RegionReachability { Ordered, Unordered, Absent, Unavailable };
enum class RegionSelectorProvider { Compact, FiniteVec, Unavailable };

struct RegionCrossingCost {
  size_t queries = 0;
  size_t cache_hits = 0;
  size_t finite_builds = 0;
  size_t trace_visits = 0;
  size_t site_budget_refusals = 0;
};

class FiniteRegionOrder;
class CompactRegionOrder;

// An immutable selector result and its selected order have the same owner,
// original visit context and activation. Retained facts can outlive the cache.
class RegionSelection {
 public:
  const std::string& Limitation() const { return limitation_; }
  RegionSelectorProvider Provider() const { return provider_; }
  const RegionByteBoundary& Boundary() const { return boundary_; }
  bool HasImpreciseOperands() const { return has_imprecise_operands_; }
  RegionReachability Ordered(const RegionPayloadEvent& from, const RegionPayloadEvent& to) const;

 private:
  friend class RegionCrossingQueries;
  std::string limitation_;
  RegionByteBoundary boundary_;
  RegionVisitContext context_;
  RegionSelectorProvider provider_ = RegionSelectorProvider::Unavailable;
  bool has_imprecise_operands_ = false;
  std::shared_ptr<const CompactRegionOrder> compact_order_;
  std::shared_ptr<const FiniteRegionOrder> finite_order_;
};

// The parent keeps all possibly conflicting original cuts from a closed
// prefix. It may additionally request exact exit selectors for its proof.
struct RetainedRegionSelection {
  RegionByteBoundary closed;
  std::shared_ptr<const RegionSelection> exit;
};

// One session per immutable placed owner and caller contract. The byte query
// and its region/activation distinguish entries within the session.
class RegionCrossingQueries {
 public:
  RegionCrossingQueries(FunctionPtr owner, std::string target,
                        std::optional<std::pair<int64_t, int64_t>> blocks, SyncParameterBounds parameters,
                        std::set<size_t> isolated, size_t site_count);
  // Answer case-specific queries on an already certified region without reimporting its owner.
  explicit RegionCrossingQueries(std::shared_ptr<const ExactFiniteVecSync> certified);
  ~RegionCrossingQueries();
  std::shared_ptr<const RegionSelection> Select(const RegionVisitContext& context,
                                                const RegionByteAccess& access,
                                                const RegionEntryPrefix& prefix,
                                                const std::shared_ptr<const EventfulSyncChild>& compact = {});
  RetainedRegionSelection Retained(const ConservativeSyncChildEntry& child,
                                   const RegionStorageDomains& domains, const RegionByteAccess& access,
                                   const RegionEntryPrefix& prefix, bool request_exact_exit);
  RegionCrossingCost Cost() const;

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace pypto::ir::sync
#endif  // SRC_IR_TRANSFORMS_UTILS_REGION_CROSSING_QUERY_H_
