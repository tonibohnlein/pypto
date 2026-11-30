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
#ifndef SRC_IR_TRANSFORMS_UTILS_ROTATING_PREFIX_SYNC_H_
#define SRC_IR_TRANSFORMS_UTILS_ROTATING_PREFIX_SYNC_H_

#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/ir/function.h"
#include "pypto/ir/memory_space.h"
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"

namespace pypto::ir::sync {

struct RotatingPrefixStream {
  PipeType source;
  PipeType destination;
  StmtPtr initial_producer;
  StmtPtr next_producer;
  StmtPtr consumer;
  std::array<int, 2> ids{};
};

struct RotatingPrefixRearm {
  StmtPtr record;
  StmtPtr wait;
  PipeType source;
  PipeType destination;
  std::array<int, 2> ids{};
};

struct ClosedReaderRelease {
  PipeType source;
  PipeType destination;
  ExprPtr publish;
  ExprPtr consume;
  StmtPtr overwrite;
  int64_t reader_phase;
  int64_t overwrite_phase;
  bool crosses_visit;
  size_t lane = 0;
  std::array<int, 1> ids{};
};

// One positive sequential loop with lag-one completion bindings. Each
// destination wait executes exactly once before the loop proceeds. The
// next-visit record executes only when there will be a consuming visit.
struct ClosedRotatingPrefixes {
  FunctionPtr stripped;
  ForStmtPtr visits;
  ForStmtPtr first_use;
  std::vector<RotatingPrefixStream> streams;
  std::array<RotatingPrefixRearm, 2> rearms;
  std::vector<ClosedReaderRelease> releases;
  StmtPtr reader_latch;
  std::vector<RotatingPrefixRearm> reader_readiness;
};

struct ConservativeSyncSite;
class SyncFootprintResolver;

struct FixedTripReaderRelease {
  int64_t reader_phase;
  int64_t overwrite_phase;
  bool crosses_visit;
  StmtPtr overwrite;
};

struct RotatingPrefixCapturePlan {
  ForStmtPtr visits;
  ForStmtPtr uses;
  IfStmtPtr next_guard;
  std::vector<RotatingPrefixStream> streams;
  std::optional<PipeType> wrap_reader;
  int64_t first_wrap = 0;
  bool source_at_entry = false;
  std::vector<StmtPtr> local_completion_cuts;
  std::vector<FixedTripReaderRelease> reader_releases;
  StmtPtr redundant_next_load_barrier_cut;
};

std::optional<RotatingPrefixCapturePlan> PlanRotatingPrefixes(const FunctionPtr& owner,
                                                              const std::vector<ConservativeSyncSite>& sites,
                                                              const SyncFootprintResolver& resolver);
FunctionPtr CaptureRotatingPrefixes(const FunctionPtr& logical, const RotatingPrefixCapturePlan& plan,
                                    bool enable_reader_releases = true);
std::optional<ClosedRotatingPrefixes> ParseClosedRotatingPrefixes(const FunctionPtr& function);
struct EmittedRotatingPrefixes {
  FunctionPtr function;
  size_t sets = 0;
  size_t waits = 0;
};
EmittedRotatingPrefixes EmitClosedRotatingPrefixes(const FunctionPtr& physical,
                                                   const ClosedRotatingPrefixes& prefixes);

}  // namespace pypto::ir::sync
#endif  // SRC_IR_TRANSFORMS_UTILS_ROTATING_PREFIX_SYNC_H_
