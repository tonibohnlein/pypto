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

#ifndef SRC_IR_TRANSFORMS_UTILS_EXACT_SYNC_CHAIN_H_
#define SRC_IR_TRANSFORMS_UTILS_EXACT_SYNC_CHAIN_H_

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "pypto/ir/transforms/utils/compact_sync_analysis.h"

namespace pypto::ir::sync {

class SyncRegionImport;

struct ExactSyncChainDemand {
  EvalStmtPtr source, target;
  PipeType source_pipe, target_pipe;
  int64_t distance;
  // Nonempty half-open interval in the placed Vec byte domain, touched by
  // both endpoints with at least one write. Every adjacent pair has one.
  std::pair<int64_t, int64_t> conflicting_bytes;
};

// An exact payload order for a single repeated body with one (possibly empty)
// active suffix. The minimal demand families are independent of the binding
// strategy and the unknown GM coordinates. No GM point selectors are implied.
class ExactSyncChain {
 public:
  const FunctionPtr& Owner() const { return owner_; }
  const ForStmtPtr& Loop() const { return loop_; }
  const IfStmtPtr& Activation() const { return activation_; }
  const std::vector<ExactSyncChainDemand>& Demands() const { return demands_; }

 private:
  friend ExactSyncChain AnalyzeExactSyncChain(const FunctionPtr&, const std::string&,
                                              const SyncRegionImport*);
  friend FunctionPtr RealizeExactSyncChain(const ExactSyncChain&);
  ExactSyncChain() = default;

  FunctionPtr owner_;
  ForStmtPtr loop_;
  IfStmtPtr activation_;
  ExprPtr threshold_;
  bool strict_ = false;
  std::vector<ExactSyncChainDemand> demands_;
};

ExactSyncChain AnalyzeExactSyncChain(const FunctionPtr& function, const std::string& target,
                                     const SyncRegionImport* shared_import = nullptr);
FunctionPtr RealizeExactSyncChain(const ExactSyncChain& analysis);

// One extremal byte witness at an original payload cut. Each source pipe and
// read/write mode needs at most two witnesses to prove overlap with all
// admitted predecessors. The dynamic source is the last executed payload.
struct ExactStructuredChainAdjacency {
  StmtPtr target;
  PipeType source_pipe, target_pipe;
  std::pair<int64_t, int64_t> source_bytes, conflicting_bytes;
  bool source_writes;
};

struct ExactStructuredChainCut {
  PipeType target_pipe;
  std::set<PipeType> source_pipes;
  bool can_start;
};

class ExactStructuredSyncChain {
 public:
  const std::vector<ExactStructuredChainAdjacency>& Adjacencies() const { return adjacencies_; }

 private:
  friend ExactStructuredSyncChain AnalyzeExactStructuredSyncChain(const FunctionPtr&, const std::string&,
                                                                  const SyncRegionImport*);
  friend FunctionPtr RealizeExactStructuredSyncChain(const ExactStructuredSyncChain&);
  ExactStructuredSyncChain() = default;

  FunctionPtr owner_;
  std::vector<ExactStructuredChainAdjacency> adjacencies_;
  std::map<const Stmt*, ExactStructuredChainCut> cuts_;
  std::set<const ForStmt*> payload_loops_;
};

ExactStructuredSyncChain AnalyzeExactStructuredSyncChain(const FunctionPtr& function, const std::string& target,
                                                         const SyncRegionImport* shared_import = nullptr);
FunctionPtr RealizeExactStructuredSyncChain(const ExactStructuredSyncChain& analysis);

// Optional guarded encoding after existing physical allocation. Every moved
// pair is drawn from the actual, already-validated bound command recipe.
FunctionPtr CompactBoundStructuredChain(const FunctionPtr& owner, const std::string& target,
                                        const SyncParameterBounds& parameters,
                                        const std::optional<std::pair<int64_t, int64_t>>& blocks,
                                        const SyncSchedulePolicy& policy, PhysicalSyncRealization& work);

// The binder supplies its actual matched pairs. This independent check uses
// control and token directions only, including after a standalone round trip.
// It proves safe recurrence of each pair on its own directional event bank.
struct ExactSyncChainTokenPair {
  const Stmt* record;
  const Stmt* wait;
  PipeType source, destination;
};
bool ProveExactSyncChainTokenRecurrence(const FunctionPtr& owner,
                                        const std::vector<ExactSyncChainTokenPair>& pairs);

// Proves that each adjacent transaction begins on the preceding consuming
// wait's pipe across structured scalar control, including zero loop visits.
bool ProveStructuredSyncChainRecurrence(const FunctionPtr& owner,
                                        const std::vector<ExactSyncChainTokenPair>& pairs);

// Internal input to the proof above. Callers supply a checked source shape;
// omitting external footprints here is not by itself an order proof.
CompactSyncInput ImportExactSyncChainLocalEffects(const FunctionPtr& function, const std::string& target,
                                                  const ForStmtPtr& loop, const StmtPtr& active_body,
                                                  const SyncRegionImport* shared_import = nullptr);

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_EXACT_SYNC_CHAIN_H_
