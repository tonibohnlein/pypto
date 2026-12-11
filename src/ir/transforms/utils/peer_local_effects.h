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

#ifndef SRC_IR_TRANSFORMS_UTILS_PEER_LOCAL_EFFECTS_H_
#define SRC_IR_TRANSFORMS_UTILS_PEER_LOCAL_EFFECTS_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "pypto/ir/transforms/utils/compact_sync_analysis.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "src/ir/transforms/utils/conservative_sync_dataflow.h"
#include "src/ir/transforms/utils/physical_sync_allocation.h"
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"

namespace pypto::backend {
class Backend;
}

namespace pypto::ir::sync {

// A publication fence inserted by InsertCommFence at a hard MIX rendezvous.
bool IsPeerPublicationFence(const std::vector<StmtPtr>& body, size_t position);

struct GmTransferFootprint;

struct PeerLocalWorkLoop {
  ForStmtPtr original;
  // Half-open segment range comprising one execution of the original body.
  size_t first, end;
  // Each receive domain advances by this many pops per work item, modulo its depth.
  std::map<size_t, int64_t> ring_advance;
  // Every effect in these domains stays within this original item's stripe.
  std::set<size_t> disjoint_gm_stripes;
};

// One lexical region delimited by an authored hard MIX SYNCALL, which
// completes every local pipe. FIFO storage and counters span regions.
struct PeerLocalRegion {
  size_t first, end;
  std::optional<PeerLocalWorkLoop> work_loop;
};

// Sparse bindings into the immutable finite lane's segment/site/access lists.
struct PeerGmAccess {
  size_t segment, site, access, formal;
  std::shared_ptr<const GmTransferFootprint> footprint;
};

struct PeerLocalLane {
  CompactSyncInput input;
  SyncNativeReservations reservations;
  std::vector<PeerLocalRegion> regions;
  std::vector<PeerGmAccess> ordinary_gm;
  void BindGmPartition(const std::map<size_t, ExprPtr>& domains);
};


struct PeerLocalEffects {
  // One common path, or the then and else paths of the original AIV subblock branch.
  std::vector<PeerLocalLane> lanes;
  std::optional<ImportedLocalSync> structured;
  SyncParameterBounds parameters;
  InvocationGmEffects gm;
  // An authored publication seam separates independently checked cached GM
  // reads. Local storage dependencies still span the original seam.
  std::vector<InvocationGmEffects> gm_phases;
};

// Split only a qualified terminal AIV lane predicate, preserving the common prefix.
std::vector<std::vector<StmtPtr>> PeerLaneStatements(const FunctionPtr& function);

// A paired FFTS endpoint may use direct DMA exclusively. Cached scalar reads
// additionally require a qualified publication seam on both endpoints.
struct AuthoredGmCuts {
  const Stmt* cache_acquire = nullptr;
};

// Recover the native physical effects at their original statement cuts. Throws
// ValueError if any effective path, operation or placement is unqualified.
PeerLocalEffects ImportPeerLocalEffects(const FunctionPtr& function,
                                        const cross_core_pipe::PeerTransportEffects& transport,
                                        const backend::Backend& target, const SyncParameterBounds& parameters,
                                        const std::optional<SyncDispatchCoordinates>& dispatch,
                                        const AuthoredGmCuts* authored_gm = nullptr);

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_PEER_LOCAL_EFFECTS_H_
