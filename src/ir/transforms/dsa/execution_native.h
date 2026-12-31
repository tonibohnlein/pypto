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

#ifndef PYPTO_SRC_IR_TRANSFORMS_DSA_EXECUTION_NATIVE_H_
#define PYPTO_SRC_IR_TRANSFORMS_DSA_EXECUTION_NATIVE_H_

#include <cstddef>
#include <memory>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "execution_analysis.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"

namespace pypto::ir::dsa_adapter {

struct NativeHistory;

// Fixed-size summary for a region that may have been skipped. A named
// local touch is tracked in the function-wide index, never copied up the tree.
struct EffectFlags {
  bool unbounded_local = false;
  bool gm = false;
  bool ordering = false;
  // A skipped data issue can lose producer provenance even on a known
  // base. Incomplete declarations or unsupported lowering additionally
  // prevent treating the gap as a bounded data transfer.
  bool local = false;
  bool unsupported = false;
  bool omitted = false;
  bool events = false;

  static EffectFlags Unknown() {
    EffectFlags loss;
    loss.unbounded_local = loss.gm = loss.ordering = loss.local = loss.unsupported = loss.events = true;
    return loss;
  }

  void Merge(const EffectFlags& other) {
    unbounded_local |= other.unbounded_local;
    gm |= other.gm;
    ordering |= other.ordering;
    local |= other.local;
    unsupported |= other.unsupported;
    omitted |= other.omitted;
    events |= other.events;
  }
};

struct StaticCoverage {
  EffectFlags flags;
  // Possible touches, including unknown bytes on a known base. These
  // are not execution endpoints and never imply execution or freshness.
  std::vector<std::pair<const Var*, Direction>> touches;
  IssueFailure failure = IssueFailure::None;

  // Only a matching, certified static omission can bound a failed visit.
  EffectFlags Loss(IssueFailure reason) const {
    return flags.omitted && reason == failure ? flags : EffectFlags::Unknown();
  }
};

// Per-solve observations only. Keys are a fixed set of event literals,
// independent of function size and trip count. A first occurrence is
// evidence about the function, not an attribution to a particular query.
struct ExecutionDiagnostics {
  bool enabled = false;
  size_t point = 0;
  size_t visit_class = 0;
  const char* stage = "prepare";
  size_t peak = 0;        // Maximum retained facts at one point, including superseded facts.
  size_t peak_class = 0;  // Maximum class height, including the saturated top at 17.
  size_t repeated_projections = 0;
  size_t repeated_equal = 0;
  size_t repeated_disjoint = 0;
  size_t repeated_unsupported = 0;
  std::unordered_set<std::string_view> reported;

  void Record(std::string_view event, size_t count = 1);
};

bool SameHistory(const std::shared_ptr<const NativeHistory>& a,
                 const std::shared_ptr<const NativeHistory>& b);

// Pending occurrences have been discarded. Preserve losses from the incoming
// history and account for all possible effects of the omitted region.
std::shared_ptr<const NativeHistory> RecoverHistory(const std::shared_ptr<const NativeHistory>& incoming,
                                                    const EffectFlags& effects);

// Rebase the history on the sorted, unique dynamic occurrences still
// pending at a backedge. Static sites retain occurrence zero.
void NormalizeHistory(std::shared_ptr<const NativeHistory>& history, const std::vector<size_t>& live);

// Static facts are shared by all visits. A history belongs to one
// incoming alternative, including its writer, GM and signal provenance.
struct NativeExecution {
  NativeExecution(const backend::Backend& backend, const FunctionPtr& function,
                  const ExecutionControl& control, const std::vector<OperationSite>& sites,
                  const FootprintAnalysis& footprints);

  std::vector<ExecutionIssue> Layout() const;
  bool SupportedWorker() const;
  ExecutionIssue Visit(size_t site, const VisitFacts& visit,
                       std::shared_ptr<const NativeHistory>& history) const;

  const backend::Backend& backend;
  const FunctionPtr& function;
  const std::vector<OperationSite>& sites;
  const FootprintAnalysis& footprints;
  mutable ExecutionDiagnostics diagnostics;
  // Certified once per site. This proof depends only on the instruction
  // and its worker, including when a widened visit skips materialization.
  std::vector<bool> full_wait;
  std::vector<StaticCoverage> coverage;
  std::unordered_map<const Var*, ExprPtr> definitions;
  std::unordered_set<const Var*> scalar_inputs;
  std::unordered_set<const Var*> loop_indices;
  std::unordered_map<const Var*, const Var*> origins;
  std::unordered_set<const Var*> carried;
  std::unordered_set<const Var*> multiple_writers;
};

}  // namespace pypto::ir::dsa_adapter

#endif  // PYPTO_SRC_IR_TRANSFORMS_DSA_EXECUTION_NATIVE_H_
