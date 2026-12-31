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

#ifndef PYPTO_SRC_IR_TRANSFORMS_DSA_EXECUTION_ANALYSIS_H_
#define PYPTO_SRC_IR_TRANSFORMS_DSA_EXECUTION_ANALYSIS_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "access_footprint.h"
#include "operation_effects.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"

namespace pypto::ir::dsa_adapter {

struct ExecutionDiagnostics;
struct IndexRange;

namespace execution_detail {

constexpr size_t kMaxBindings = 16;

// A scalar domain is the closed interval intersected with a repeating
// band of width consecutive values starting at origin modulo period.
struct Bound {
  const Var* var;
  int64_t lo;
  int64_t hi;
  int64_t period = 1;
  int64_t origin = 0;
  int64_t width = 1;

  enum class Match { Equal, Disjoint, Unsupported };

  bool Valid() const;
  int64_t Phase(int64_t n) const;
  Match ComparePhase(const Bound& other) const;
  bool SubsetOf(const Bound& prior) const;
  // true commits a nonempty restriction, false proves emptiness, and
  // nullopt leaves feasibility unresolved. Both failures preserve the input.
  std::optional<bool> Clip(int64_t low, int64_t high);
  bool operator==(const Bound& rhs) const;
};

std::optional<bool> RestrictBounds(std::vector<Bound>& bounds, const IndexRange& allowed, bool exclude,
                                   ExecutionDiagnostics* diagnostics, size_t& cost);

}  // namespace execution_detail

// First-use facts track whole roots or bounded exact byte ranges. An issue supplies the accesses known to
// share its start, and the waits proved to complete before that start.
// The input owns the IR variables for the duration of the analysis.
using ByteRanges = std::vector<dsa::AddressRange>;
constexpr size_t kMaxRanges = 16;

struct ExecutionAccess {
  size_t slot;
  Direction direction;
  const Var* root;
  std::optional<MemorySpace> space = std::nullopt;
  bool whole = true;
  bool active = true;
  uint64_t extent = 0;
  // Whole accesses need no range list. Neither whole nor partial means unknown.
  std::shared_ptr<const ByteRanges> partial{};
};

struct Completion {
  PipeType producer;
  PipeType receiver;
  // An exact issue, all preceding issues through a signal, or a full
  // producer wait. A possible dependency invalidates only this delivery.
  std::optional<size_t> site = std::nullopt;
  bool prefix = false;
  bool uncertain = false;
  size_t occurrence = 0;
};

// Retain the failing check independently of the opaque transfer. Only
// statically certified omissions can retain bounded first-use evidence.
enum class IssueFailure : uint8_t {
  None,
  OmittedLocalData,
  Unsupported,
  OmittedOrdering,
  Event,
  Effects,
  Alias,
  Footprint,
  Dependency,
  Dma
};

struct ExecutionIssue {
  PipeType pipe = PipeType::ALL;  // A wait-only issue has no producer pipe.
  std::vector<ExecutionAccess> accesses;
  std::vector<Completion> waits;
  // Only an established new generation permits resetting first use.
  std::vector<const Var*> fresh;
  bool opaque = false;
  size_t occurrence = 0;
  IssueFailure failure = IssueFailure::None;
};

struct AccessId {
  size_t site;
  size_t access;  // Index into this site's accesses, identifying its slot and direction.
};

struct ReuseEndpoint {
  AccessId id;
  const Var* root;
  MemorySpace space;
  PipeType pipe;
  bool incoming;  // At least one feasible visit can overwrite untouched bytes.
};

enum class Order : uint8_t {
  Excluded,   // No reachable alternative has both a pending old access and a fresh write.
  Candidate,  // May overlap. Feasibility and target handoff still require separate evidence.
  Exposed,    // A compatible visit has both a pending access and a first overwrite.
  Unknown,    // Incomplete ordering, first use, or analysis budget.
};

// Keep paired witnesses until the final maximal set is known.
class PartialWindows {
 public:
  void Add(dsa::PairedReuseWindow candidate);
  void Add(const ByteRanges& old, const ByteRanges& incoming);
  void CoverWhole();
  bool Whole() const { return whole_; }
  Order Finish(Order fallback, std::vector<dsa::PairedReuseWindow>* windows, const char** reason = nullptr);

 private:
  std::vector<dsa::PairedReuseWindow> partial_;
  bool invalid_ = false;
  bool whole_ = false;
};

// Collect exposures for one normalized interval pair across both directions.
class ReuseWindows {
 public:
  void Add(size_t old_interval, size_t incoming_interval, std::vector<dsa::PairedReuseWindow> windows);
  bool Whole() const { return partial_.Whole(); }
  bool Finish(std::vector<dsa::PairedReuseWindow>& windows);

 private:
  PartialWindows partial_;
};

class ExecutionAnalysis {
 public:
  // Site ordinals index issues. Work is capped by a linear function of
  // graph and issue size, optionally reduced for testing.
  ExecutionAnalysis(const ExecutionControl& control, const std::vector<ExecutionIssue>& issues,
                    std::optional<size_t> work_limit = std::nullopt);
  ExecutionAnalysis(const backend::Backend& backend, const FunctionPtr& function,
                    const ExecutionControl& control, const std::vector<OperationSite>& sites,
                    const FootprintAnalysis& footprints, std::optional<size_t> work_limit = std::nullopt);
  AccessId AccessFor(size_t site, size_t slot, Direction direction) const;
  std::vector<ReuseEndpoint> Endpoints() const;
  // Only an exposed result may populate windows. Empty on exposure denotes
  // a proved whole-pair condition.
  Order Compare(AccessId old, AccessId incoming,
                std::vector<dsa::PairedReuseWindow>* windows = nullptr) const;
  bool Complete() const;
  size_t Work() const;

 private:
  friend struct ExecutionAnalysisTest;
  enum class SummaryStatus { Incomplete, Unmapped, Disabled, Unreachable, Overflow, Finite };
  struct Decision {
    Order correlated;
    SummaryStatus summary;
    bool absent;
    Order result;
  };
  Decision Decide(AccessId old, AccessId incoming, std::vector<dsa::PairedReuseWindow>* windows) const;
  Order CompareCorrelated(AccessId old, AccessId incoming, std::vector<dsa::PairedReuseWindow>* windows,
                          const char** reason = nullptr) const;
  struct Index;
  std::shared_ptr<const Index> index_;
};

}  // namespace pypto::ir::dsa_adapter

#endif  // PYPTO_SRC_IR_TRANSFORMS_DSA_EXECUTION_ANALYSIS_H_
