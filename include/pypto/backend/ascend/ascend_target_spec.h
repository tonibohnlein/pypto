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

#ifndef PYPTO_BACKEND_ASCEND_ASCEND_TARGET_SPEC_H_
#define PYPTO_BACKEND_ASCEND_ASCEND_TARGET_SPEC_H_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "pypto/backend/common/op_rules.h"
#include "pypto/core/dtype.h"

namespace pypto::backend {

struct AscendToolchainSpec {
  /// Target attribute written into the PTO module.
  std::string pto_target_arch;
  /// Additional arguments passed to PTOAS for this target.
  std::vector<std::string> extra_ptoas_flags;
  /// Simulator platform used when no override is supplied.
  std::string default_sim_platform;
  /// Runtime launch-spec setter for the logical block count.
  std::string launch_spec_core_count_method;
  /// PTO-ISA level-3 operations need an explicit temporary tile.
  bool requires_level3_tmp_scratch = false;
  /// PTO-ISA selects the requested algorithm using the precisionType attribute.
  bool honors_high_precision_algorithm = false;
  bool supports_packed_fp4_incore = false;
};

struct AscendKernelAbiSpec {
  /// Consumed by `AnalyzeAscendKernelAbi` / `PTOCodegen` / `pto_backend.py`:
  /// Ascend 910 reaches uncached GM through a runtime-supplied address alias
  /// offset; Ascend 950 encodes cache bypass on the load instruction instead.
  bool uses_l2_bypass_alias_offset = false;
  /// Consumed by `AnalyzeAscendKernelAbi` and `pto_backend.py` wrapper
  /// generation: Ascend 910 split AIV FIFO endpoints must receive the runtime
  /// lane id explicitly because hardware `get_subblockid()` can stay zero.
  bool requires_runtime_subblock_bridge = false;
  /// ExpandMixedKernel and SplitVectorKernel dispatch both AIV lanes on Ascend 910,
  /// including for no-split mixed kernels, to complete AIC cross-core handshakes.
  bool requires_no_split_dual_aiv_dispatch = false;
  /// Consumed by `AnalyzeAscendKernelAbi` and `pto_backend.py` wrapper
  /// post-processing: Ascend 950 no-split AIV kernels with explicit runtime
  /// lane parameters strip the extra PTOAS `get_subblockid() == 0` guard.
  bool strips_no_split_single_lane_prologue_guard = false;
  /// HBG kernels own D-cache maintenance before their first cached GM access.
  bool requires_hbg_entry_dcache_invalidation = false;
};

struct AscendMemorySpec {
  /// Smallest GM fetch in bytes.
  uint32_t gm_access_granularity_bytes = 0;
  /// Physical L2 cache line size in bytes.
  uint32_t l2_cache_line_bytes = 0;
  /// Tile innermost dimension threshold for the GM performance hint.
  uint32_t recommended_innermost_dim_bytes = 0;
  /// A5 also transfers boxed 64-bit integers and byte floats from Vec to NZ GM.
  bool supports_extended_nz_dma_types = false;
  [[nodiscard]] bool SupportsNzDmaDataType(DataType dtype) const;
};

/// Recurring GM-to-Mat load costs; bandwidth is bytes per core cycle.
struct GmToMatCostModel {
  double nz_bytes_per_cycle = 123.0;
  double nd_bytes_per_cycle = 77.0;
  double nd_contiguous_bytes_per_cycle = 102.0;
  double nd_row_penalty_cycles = 0.0;
  double nd_short_row_penalty_cycles = 2.5;
  // No calibrated incremental issue charge for split NZ loads yet.
  double nz_extra_burst_cycles = 0.0;
};

/// Dense NZ stores one 32-byte C0 block per row in each column block. Offsets
/// change the base pointer, not the distance between successive column blocks.
struct NzMatLoadWindow {
  int64_t parent_rows;
  int64_t valid_rows;  // Zero gives the worst-case gap for a symbolic row count.
  int64_t column_blocks;
};

/// Encoding used by the pinned PTO-ISA GM-to-Mat NZ load.
enum class NzMatLoadEncoding { Gap16, Gap16WithSplit, BytePitch40WithSplit };

/// Number of DMA instructions per matrix (upper bound for symbolic valid rows).
/// An empty result means the selected encoding cannot represent the window.
std::optional<int64_t> NzMatLoadInstructions(NzMatLoadEncoding encoding, const NzMatLoadWindow& window);

struct AscendLayoutSpec {
  NzMatLoadEncoding nz_mat_load_encoding = NzMatLoadEncoding::Gap16;
  GmToMatCostModel gm_to_mat_costs;
};

struct AscendTargetSpec {
  AscendToolchainSpec toolchain;
  AscendKernelAbiSpec kernel_abi;
  AscendMemorySpec memory;
  AscendLayoutSpec layout;
};

[[nodiscard]] OpSupportResult CheckAscendIncoreDataTypeSupport(const AscendTargetSpec& spec,
                                                               const DataType& dtype);

const AscendTargetSpec& GetAscend910TargetSpec();
const AscendTargetSpec& GetAscend950TargetSpec();

}  // namespace pypto::backend

#endif  // PYPTO_BACKEND_ASCEND_ASCEND_TARGET_SPEC_H_
