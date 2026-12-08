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

#include "pypto/backend/ascend/ascend_sync_resources.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/core/logging.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/sync/resource_catalog.h"

namespace pypto::backend {

namespace {

// PTOAS include/PTO/Transforms/InsertSync/SyncEventIdAllocation.h defines
// kTotalEventIdNum=8 and kBlockSyncSetWaitEventIdNum=16. Signals count logical
// bases, not A5's base+16 physical companion: pto-isa include/pto/npu/a5/TPush.hpp
// uses VEC_CORE_ID_OFFSET for that subblock mapping during lowering.
constexpr uint32_t kEventIdCount = 8;
constexpr uint32_t kIntraBlockSignalBaseCount = 16;

// PTOAS lib/PTO/Transforms/InsertSync/SyncEventIdAllocation.cpp uses
// reservedEventIdNum to withhold the last event in each V<->S pool from automatic
// allocation. This is compiler policy; ID7 remains in the hardware range for
// explicitly authored synchronization.
constexpr uint32_t kScalarVectorReservedEventId = kEventIdCount - 1;

}  // namespace

using sync::CoreScope;
using sync::PoolSpec;
using sync::ResourceKind;

/// Build one target's resource model without inferring executor instruction legality.
sync::ResourceCatalog MakeAscendSyncResourceCatalog(std::string target, uint32_t buffer_credit_count) {
  constexpr std::array cores{CoreScope::AIC, CoreScope::AIV};
  constexpr std::array pipes{ir::PipeType::MTE1, ir::PipeType::MTE2, ir::PipeType::MTE3, ir::PipeType::M,
                             ir::PipeType::V,    ir::PipeType::S,    ir::PipeType::FIX};
  std::vector<PoolSpec> pools;
  pools.reserve(cores.size() * pipes.size() * (pipes.size() - 1) + 1 + cores.size());

  // PTOAS SyncEventIdAllocation::ScopePair keys events by ordered pipe pair.
  // Both executors receive the same capability prototype; backend validation,
  // not the existence of this entry, decides which instructions each can run.
  for (const auto core : cores) {
    for (const auto src : pipes) {
      for (const auto dst : pipes) {
        if (src == dst) continue;
        std::vector<uint32_t> reserved;
        if ((src == ir::PipeType::V && dst == ir::PipeType::S) ||
            (src == ir::PipeType::S && dst == ir::PipeType::V)) {
          reserved.push_back(kScalarVectorReservedEventId);
        }
        pools.push_back(
            {{ResourceKind::PipelineEvent, core, src, dst}, kEventIdCount, {}, std::move(reserved), false});
      }
    }
  }

  // Block set/wait uses one shared ScopePair in PTOAS, independent of pipe.
  // Block-all's conditional use of IDs14/15 belongs to per-compilation policy,
  // so the catalog reports the full sixteen-base domain without reserving them.
  pools.push_back(
      {{ResourceKind::IntraBlockSignal, CoreScope::CoreGroup}, kIntraBlockSignalBaseCount, {}, {}, false});
  // Mode-0 locks synchronize pipes of one executing core. The pipe selects
  // where to acquire or release; all pipes on that core share the ID bank.
  for (const auto core : cores) {
    pools.push_back({{ResourceKind::BufferCredit, core}, buffer_credit_count, {}, {}, false});
  }
  return sync::ResourceCatalog(std::move(target), std::move(pools));
}

std::optional<AuthoredBufferCredit> DescribeAuthoredBufferCredit(const ir::CallPtr& call,
                                                                 ir::FunctionType endpoint,
                                                                 const Backend& selected,
                                                                 std::string* refusal) {
  const auto reject = [&](std::string_view reason) -> std::optional<AuthoredBufferCredit> {
    if (refusal) *refusal = reason;
    return std::nullopt;
  };
  if (!ir::core_affinity::IsBufferToken(call) || ir::As<ir::GlobalVar>(call->op_)) {
    return reject("Expected an authored buffer credit");
  }
  const auto& name = call->op_->name_;
  const auto* implementation = selected.GetOpInfo(name);
  if (!implementation || !implementation->check_support_func) {
    return reject(name + " has no registered buffer credit contract");
  }
  const auto support = selected.CheckOpSupport(call);
  if (support.status != OpSupportStatus::Supported) return reject(support.reason);
  if (endpoint != ir::FunctionType::AIC && endpoint != ir::FunctionType::AIV) {
    return reject(name + " requires A5 and an AIC or AIV function");
  }
  const auto pipe = static_cast<ir::PipeType>(call->GetKwarg<int>("pipe"));
  const auto affinity = ir::core_affinity::ClassifyCallAffinity(call);
  using ir::core_affinity::CoreAffinity;
  if (affinity == CoreAffinity::CUBE && endpoint != ir::FunctionType::AIC) {
    return reject(name + " on PIPE_" + ir::PipeTypeToString(pipe) + " requires an AIC function");
  }
  if (affinity == CoreAffinity::VECTOR && endpoint != ir::FunctionType::AIV) {
    return reject(name + " on PIPE_" + ir::PipeTypeToString(pipe) + " requires an AIV function");
  }
  const auto core = endpoint == ir::FunctionType::AIC ? CoreScope::AIC : CoreScope::AIV;
  const auto* catalog = selected.GetExtension<sync::ResourceCatalog>();
  const auto pool = catalog ? catalog->FindPool({ResourceKind::BufferCredit, core}) : std::nullopt;
  if (!pool || !pool->capacity) return reject(name + " has no available buffer credit pool");
  std::optional<uint32_t> id;
  if (const auto literal = ir::As<ir::ConstInt>(call->args_.front())) {
    if (literal->value_ < 0 || static_cast<uint64_t>(literal->value_) >= pool->capacity) {
      return reject(name + " buffer ID exceeds the endpoint's credit capacity");
    }
    id = static_cast<uint32_t>(literal->value_);
    if (!pool->legal_ids.empty() &&
        std::find(pool->legal_ids.begin(), pool->legal_ids.end(), *id) == pool->legal_ids.end()) {
      return reject(name + " buffer ID is unavailable in the endpoint's credit pool");
    }
  }
  const auto action =
      ir::IsOp(call, "system.get_buf") ? BufferCreditAction::Acquire : BufferCreditAction::Release;
  return AuthoredBufferCredit{action, pool->key, pipe, id};
}

const LocalSyncExecutionContract& GetAscend910LocalSyncExecutionContract() {
  // Existing local-pipeline contract: scalar prefixes execute serially. ALL
  // completes asynchronous payloads at invocation exit; it does not consume flags.
  // A2/A3 local event semantics: publication observes completion of the issued
  // source prefix; acquisition consumes the matching flag before its queue can
  // advance. This is the backend semantic binding used by direct handoffs and
  // ordered acknowledgment protocols, not a device/wrapper qualification result.
  // CANN SetFlag/WaitFlag contract (including consuming flag clear):
  // https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0181.html
  // On AIV, PTO's GM fence lowers to PIPE_ALL followed by DSB. The
  // manual A2/A3 hard MIX SYNCALL also executes pipe_barrier(PIPE_ALL) on
  // both endpoints before the cross-core rendezvous (a2a3/SyncAll.hpp).
  // Neither barrier consumes an outstanding flag or advances FIFO cursors.
  static const LocalSyncExecutionContract contract{/*scalar_prefix_serialized=*/true,
                                                   /*terminal_completion_op=*/"system.bar_all",
                                                   /*set_completes_source_prefix=*/true,
                                                   /*wait_consumes_before_advance=*/true,
                                                   /*vector_gm_fence_completes_local_pipes=*/true,
                                                   /*hard_mix_completes_local_pipes=*/true,
                                                   IsA2A3LocalSyncPipe,
                                                   LocalSyncNativeRecipes::AscendA2A3,
                                                   A2A3LocalSyncBarrierOp,
                                                   /*row_broadcast_scratch=*/{184 * 1024, 192 * 1024}};
  return contract;
}

const LocalSyncExecutionContract& GetAscend950DmaLocalSyncExecutionContract() {
  // CANN 9.1 Basic Architecture specifies source-prefix completion and
  // consuming waits on 950. PTO-ISA a5/TSync.hpp admits MTE2/MTE3/ALL
  // barriers. Other endpoint-local pipes use directional event handoffs.
  static const LocalSyncExecutionContract contract{
      false,
      "system.bar_all",
      true,
      true,
      false,
      false,
      [](ir::FunctionType core, ir::PipeType pipe) {
        if (core == ir::FunctionType::AIV)
          return pipe == ir::PipeType::MTE2 || pipe == ir::PipeType::V || pipe == ir::PipeType::MTE3;
        return core == ir::FunctionType::AIC && (pipe == ir::PipeType::MTE1 || pipe == ir::PipeType::MTE2 ||
                                                 pipe == ir::PipeType::M || pipe == ir::PipeType::FIX);
      },
      LocalSyncNativeRecipes::Ascend950Dma,
      [](ir::FunctionType core, ir::PipeType pipe) -> const char* {
        if (core != ir::FunctionType::AIV && core != ir::FunctionType::AIC) return nullptr;
        switch (pipe) {
          case ir::PipeType::MTE2:
            return "system.bar_mte2";
          case ir::PipeType::MTE3:
            return core == ir::FunctionType::AIV ? "system.bar_mte3" : nullptr;
          default:
            return nullptr;
        }
        return nullptr;
      },
      {0, 0}};
  return contract;
}

const sync::ResourceCatalog& GetAscend910SyncResourceCatalog() {
  // PTOAS UnifiedSyncModel::ResourceModel uses K=0 for A3. Preserve that
  // unavailable buffer-credit pool for PyPTO's combined a2a3 target.
  static const auto catalog =
      MakeAscendSyncResourceCatalog(GetAscend910TargetSpec().toolchain.pto_target_arch, 0);
  return catalog;
}

const sync::ResourceCatalog& GetAscend950SyncResourceCatalog() {
  // Both A5 endpoints accept authored IDs 0 through 31.
  static const auto catalog =
      MakeAscendSyncResourceCatalog(GetAscend950TargetSpec().toolchain.pto_target_arch, 32);
  return catalog;
}

}  // namespace pypto::backend
