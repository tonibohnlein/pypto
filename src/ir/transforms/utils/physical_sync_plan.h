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

#ifndef SRC_IR_TRANSFORMS_UTILS_PHYSICAL_SYNC_PLAN_H_
#define SRC_IR_TRANSFORMS_UTILS_PHYSICAL_SYNC_PLAN_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/ir/function.h"
#include "src/ir/transforms/utils/physical_sync_allocation.h"
#include "src/ir/transforms/utils/physical_sync_replay.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"

namespace pypto::backend {
struct LocalSyncExecutionContract;
}  // namespace pypto::backend

namespace pypto::ir::sync {

// Resource qualification is shared by finite token plans and the assigned
// family plans consumed by the structured materializer. Eligibility comes
// from the original target and the caller-supplied palette.
struct PhysicalSyncResources {
  std::string target;
  FunctionType core;
  SyncNativeReservations reservations;

  bool Allows(SyncDirection direction, int id, const std::vector<int>& eligible) const;
};

// Cache target legality once per direction while checking a bound
// representation. The caller's qualified palette and native claims remain
// attached to the original owner across allocation, loading and emission.
class SyncPlacementPalette {
 public:
  SyncPlacementPalette(const FunctionPtr& owner, const PhysicalSyncResources& resources,
                       const std::optional<std::vector<int>>& eligible)
      : owner_(owner), resources_(resources), eligible_(eligible) {}

  bool Allows(SyncDirection direction, int id);

 private:
  const FunctionPtr& owner_;
  const PhysicalSyncResources& resources_;
  const std::optional<std::vector<int>>& eligible_;
  std::map<SyncDirection, std::vector<int>> pools_;
};

// A literal command belongs to an already matched placement. These helpers
// emit that command at its original cut without choosing a lane or a guard.
std::optional<replay::Step> ReadPhysicalSyncStep(
    const ExprPtr& expression, FunctionType core, const backend::LocalSyncExecutionContract& execution);
CallPtr PhysicalSyncFlagCall(const replay::Step& command, FunctionType core, const Span& span);
CallPtr PhysicalSyncCommandCall(const replay::Step& command, FunctionType core, const Span& span,
                                const backend::LocalSyncExecutionContract& execution);
StmtPtr MaterializeSyncPlacementScript(const std::vector<replay::Step>& commands, FunctionType core,
                                       const Span& span,
                                       const backend::LocalSyncExecutionContract& execution);

// Providers select a fixed or visit-dependent script against an original
// statement. This common walk preserves every unedited payload and control cut.
class PhysicalSyncCutMaterializer : public SyncStatementMutator {
 public:
  StmtPtr VisitStmt(const StmtPtr& original) final;

 protected:
  virtual StmtPtr PlacementAt(const StmtPtr& original) = 0;
};

using PhysicalSyncCutScripts = std::map<const Stmt*, std::vector<replay::Step>>;

class FixedSyncCutMaterializer : public PhysicalSyncCutMaterializer {
 public:
  FixedSyncCutMaterializer(const PhysicalSyncCutScripts& scripts, const PhysicalSyncResources& resources);

 protected:
  StmtPtr PlacementAt(const StmtPtr& original) override;

 private:
  const PhysicalSyncCutScripts& scripts_;
  FunctionType core_;

 protected:
  const backend::LocalSyncExecutionContract& execution_;
};

// Validate literal local flags and pipeline barriers against the owning
// target and its native reservations. The caller separately checks that the
// candidate retains the original payloads, authored cuts and event lifetimes.
bool VerifySyncPlacementResources(const FunctionPtr& original, const FunctionPtr& candidate,
                                  const PhysicalSyncResources& resources,
                                  const std::optional<std::vector<int>>& eligible = std::nullopt);

// The finite route numbers original logical cuts in lexical order. A given
// function and target own the inventory, and reloading requires independent
// validation of the original use and consuming-event proofs before emission.
struct FlatPhysicalHandoff {
  size_t publication;
  size_t consumption;
  PipeType source;
  PipeType destination;
  int id;
};
struct FlatPhysicalSyncPlan {
  using Barrier = std::pair<size_t, PipeType>;
  PhysicalSyncResources resources;
  std::vector<FlatPhysicalHandoff> handoffs;
  std::vector<Barrier> barriers;
};

// A matched range of original flat occurrences. Cut identity includes region,
// visit and site. A literal bank is selected by the relative visit at both
// endpoints. Empty IDs describe only a completion barrier at consumption.
struct PeriodicPhysicalHandoff {
  Occurrence publication;
  Occurrence consumption;
  int64_t count;
  SyncDirection direction;
  std::vector<int> ids;
};
struct PeriodicPhysicalCut {
  std::pair<size_t, size_t> site;  // Original region and site.
  std::vector<size_t> before;
  std::vector<size_t> after;
};
struct PeriodicPhysicalSyncPlan {
  PhysicalSyncResources resources;
  std::vector<PeriodicPhysicalHandoff> handoffs;
  // Derived from handoffs after verifying the original inventory. The
  // serialized form never supplies an independent command order or a guard.
  std::vector<PeriodicPhysicalCut> cuts;
};

std::vector<PeriodicPhysicalCut> PeriodicSyncPlacementCuts(
    const std::vector<PeriodicPhysicalHandoff>& handoffs);
std::vector<uint8_t> SerializePeriodicPhysicalSyncPlan(const FunctionPtr& original,
                                                        const PeriodicPhysicalSyncPlan& plan);
PeriodicPhysicalSyncPlan ReadPeriodicPhysicalSyncPlan(const FunctionPtr& original, const std::string& target,
                                                       const std::vector<uint8_t>& data);

// Translate the allocated flat table once into literal scripts. The bounded
// provider may then attach each visit's script to a shared original cut.
std::vector<std::vector<replay::Step>> FlatSyncPlacementScripts(const FlatPhysicalSyncPlan& plan,
                                                                size_t cut_count);

FunctionPtr FlatPhysicalSyncPlanEnvelope(const FunctionPtr& original, const FlatPhysicalSyncPlan& plan);
FunctionPtr StripFlatPhysicalSyncPlanEnvelope(const FunctionPtr& envelope);
std::vector<uint8_t> SerializeFlatPhysicalSyncPlan(const FunctionPtr& original,
                                                   const FlatPhysicalSyncPlan& plan);
FlatPhysicalSyncPlan RebindFlatPhysicalSyncPlan(const FunctionPtr& original, const std::string& target,
                                                const std::vector<uint8_t>& data);

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_PHYSICAL_SYNC_PLAN_H_
