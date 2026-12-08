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

#ifndef SRC_IR_TRANSFORMS_UTILS_SYNC_RESOURCE_CONTRACT_H_
#define SRC_IR_TRANSFORMS_UTILS_SYNC_RESOURCE_CONTRACT_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "pypto/ir/function.h"
#include "src/ir/transforms/utils/composed_sync_region.h"
#include "src/ir/transforms/utils/physical_sync_allocation.h"
#include "src/ir/transforms/utils/physical_sync_replay.h"

namespace pypto::ir::sync {

struct PhysicalSyncResources;
class SyncControlRangeProver;

inline constexpr int kSyncResourcePlanSchemaVersion = 1;

enum class SyncBindingStatus {
  Ok,
  InvalidId,
  PaletteExhausted,
  UnsafeReuse,
  UnsafeBackedgeReuse,
  InvalidSchema,
  TargetMismatch,
  StaleOwnerOrCut,
  AssumptionsMismatch,
};

struct SyncBindingResult {
  SyncBindingStatus status = SyncBindingStatus::Ok;
  int event_id = -1;
  std::string message;

  bool Ok() const { return status == SyncBindingStatus::Ok; }
};

// Shared per-direction event-ID palette backed by the hardware resource catalog,
// native macro claims, and parent/peer reservations.
class SyncEventPalette {
 public:
  SyncEventPalette(FunctionPtr owner, std::string target,
                   const std::optional<std::vector<int>>& eligible_ids = std::nullopt,
                   const SyncNativeReservations& native_claims = {},
                   const SyncNativeReservations& extra_reservations = {});

  std::vector<int> AvailableIds(SyncDirection direction) const;

  // Transactionally reserve `phases` distinct IDs for `direction` (e.g. rotating
  // prefix streams/releases/rearms). On PaletteExhausted, leaves reservations
  // unchanged and writes nothing to `out_ids`.
  SyncBindingStatus ReservePhaseGroup(SyncDirection direction, size_t phases, std::vector<int>& out_ids,
                                      std::string* reason = nullptr);

  // Combined reservations (native + extra + dynamic phase-group reservations).
  const SyncNativeReservations& AllReservations() const { return reservations_; }
  // Only the IDs dynamically reserved via ReservePhaseGroup (plus extra_reservations).
  const SyncNativeReservations& DynamicReservations() const { return dynamic_reservations_; }

  const FunctionPtr& Owner() const { return owner_; }
  const std::string& Target() const { return target_; }

 private:
  FunctionPtr owner_;
  std::string target_;
  std::optional<std::vector<int>> eligible_ids_;
  SyncNativeReservations reservations_;
  SyncNativeReservations dynamic_reservations_;
};

// One logical-to-physical event binding on the combined parent-child command graph.
struct SyncEventBinding {
  SyncDirection direction{PipeType::V, PipeType::MTE3};
  int event_id = -1;
  RegionPayloadEvent set_event;
  RegionPayloadEvent wait_event;
  std::string role;
  bool is_child = false;
  bool is_rotating = false;
  bool in_loop_backedge = false;
};

// Combined parent-child command-order oracle returning four-valued reachability.
// `forward_order(a, b)` answers whether event `a` precedes event `b` within a visit.
// `backedge_order(a, b)` answers whether event `a` in iteration k precedes event `b`
// at the next activation of this literal ID, including a phase wrap on a rotating bank.
// Returning Ordered requires the relation on every participating recurrence.
struct SyncCommandOrderOracle {
  std::function<RegionReachability(const RegionPayloadEvent&, const RegionPayloadEvent&)> forward_order;
  std::function<RegionReachability(const RegionPayloadEvent&, const RegionPayloadEvent&)> backedge_order;
};

// Build a command-order oracle backed directly by Gate 4's ComposedSyncRegion.
SyncCommandOrderOracle MakeComposedOrderOracle(
    const std::shared_ptr<const ComposedSyncRegion>& region,
    std::function<RegionReachability(const RegionPayloadEvent&, const RegionPayloadEvent&)> backedge_order =
        nullptr);

// Unified event allocator and verifier across parent and child regions.
// Proves `wait(prev) -> set(next)` on the combined command graph before allowing
// any event ID reuse, including loop-carried backedge checks for rotating prefixes
// and children on a backedge.
class SyncResourceContract {
 public:
  // Prove eligibility and consuming reuse for the actual interleaving after child
  // binding, recoloring and folding. Refuse opaque control or an unconsumed exit.
  static bool VerifyPlacement(const FunctionPtr& owner, const FunctionPtr& materialized,
                              const PhysicalSyncResources& resources,
                              const std::optional<std::vector<int>>& eligible,
                              const SyncControlRangeProver& prover);

  // Check whether `prev` and `next` on the same direction may legally share an ID
  // in chronological order `prev` then `next`.
  static SyncBindingResult CheckOrderedReuse(const SyncEventBinding& prev, const SyncEventBinding& next,
                                             const SyncCommandOrderOracle& oracle);

  // Independently verify a complete set of bindings against `palette` and `oracle`.
  static SyncBindingResult VerifyPlan(const SyncEventPalette& palette,
                                      const std::vector<SyncEventBinding>& bindings,
                                      const SyncCommandOrderOracle& oracle);

  // Transactionally allocate an event ID for `request` against `existing` bindings.
  // On success, appends the bound copy to `existing` and returns {Ok, chosen_id}.
  // On failure (e.g. PaletteExhausted), leaves `existing` unchanged.
  static SyncBindingResult Allocate(const SyncEventPalette& palette, const SyncEventBinding& request,
                                    const SyncCommandOrderOracle& oracle,
                                    std::vector<SyncEventBinding>& existing);
};

// Invocation assumptions bound to a versioned SyncResourcePlan.
struct SyncPlanAssumptions {
  std::string target;
  bool disjoint_gm = false;
  std::optional<int64_t> launch_count;
  std::map<size_t, std::pair<int64_t, int64_t>> param_bounds;
  SyncNativeReservations extra_reservations;

  std::string Digest() const;
};

// Serialized/staged entry referencing cuts by stable DFS statement ordinal in `owner`.
struct SyncResourcePlanEntry {
  PipeType source_pipe = PipeType::V;
  PipeType target_pipe = PipeType::MTE3;
  int event_id = -1;
  size_t set_cut_index = 0;
  std::vector<std::pair<size_t, std::optional<int64_t>>> set_visits;
  bool set_completion = true;
  size_t wait_cut_index = 0;
  std::vector<std::pair<size_t, std::optional<int64_t>>> wait_visits;
  bool wait_completion = false;
  std::string role;
  bool is_child = false;
  bool is_rotating = false;
  bool in_loop_backedge = false;
};

// Physical DFS cut and literal command in the fully composed owner, after all
// child bindings and final guard folds. DFS counts occurrences of shared nodes.
using SyncPlacedCommands = std::vector<std::pair<size_t, replay::Step>>;
SyncPlacedCommands CollectSyncPlacedCommands(const FunctionPtr& function, const std::string& target);

// Versioned, validated transport for physical sync resource bindings.
// Passed directly as a typed object on the fused path, and round-tripped via
// SerializeSyncResourcePlan / DeserializeSyncResourcePlan on the staged path.
struct SyncResourcePlan {
  int schema_version = kSyncResourcePlanSchemaVersion;
  std::string target;
  std::string owner_digest;
  std::string assumptions_digest;
  std::vector<SyncResourcePlanEntry> entries;
  // One ordered literal bank group per rotating protocol transaction.
  std::vector<std::pair<SyncDirection, std::vector<int>>> phase_groups;
  SyncPlacedCommands composed_commands;
};

// Stable owner fingerprint used to detect mutated IR or stale cuts.
std::string ComputeSyncOwnerDigest(const FunctionPtr& owner);

// Build a typed SyncResourcePlan from verified bindings on `owner`.
SyncResourcePlan BuildSyncResourcePlan(const FunctionPtr& owner, const SyncPlanAssumptions& assumptions,
                                       const std::vector<SyncEventBinding>& bindings);

// Deterministic versioned wire serialization & deserialization.
std::string SerializeSyncResourcePlan(const SyncResourcePlan& plan);
std::optional<SyncResourcePlan> DeserializeSyncResourcePlan(const std::string& wire);

// Validate a typed or reloaded SyncResourcePlan against current `owner`, `assumptions`,
// `palette`, and combined `oracle`, materializing verified `SyncEventBinding`s.
SyncBindingResult ValidateAndMaterializeSyncResourcePlan(
    const SyncResourcePlan& plan, const FunctionPtr& owner, const SyncPlanAssumptions& assumptions,
    const SyncEventPalette& palette, const SyncCommandOrderOracle& oracle,
    const std::vector<SyncEventBinding>& requests, std::vector<SyncEventBinding>& out_bindings);

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_SYNC_RESOURCE_CONTRACT_H_
