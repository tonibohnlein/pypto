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

#include <any>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/910/backend_910.h"
#include "pypto/backend/ascend/950/backend_950.h"
#include "pypto/backend/ascend/ascend_buffer_ir_spec.h"
#include "pypto/backend/ascend/ascend_cast_spec.h"
#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/ascend_fixpipe_spec.h"
#include "pypto/backend/ascend/ascend_flat_gather_spec.h"
#include "pypto/backend/ascend/ascend_l0_spec.h"
#include "pypto/backend/ascend/ascend_local_software_pipeline_spec.h"
#include "pypto/backend/ascend/ascend_mx_spec.h"
#include "pypto/backend/ascend/ascend_reg_spec.h"
#include "pypto/backend/ascend/ascend_simt_spec.h"
#include "pypto/backend/ascend/ascend_sync_resources.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/ascend/ascend_urma_spec.h"
#include "pypto/backend/ascend/ccu_collective_support.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_registry.h"
#include "pypto/backend/common/backend_type.h"
#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/backend/common/capability.h"
#include "pypto/backend/common/hardware_loop_capability.h"
#include "pypto/backend/common/lowering_options.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/blocked_store_descriptor.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/type.h"
#include "pypto/ir/verifier/backend_capabilities.h"
#include "pypto/ir/verifier/verifier.h"
#include "pypto/sync/resource_catalog.h"
#include "src/backend/ascend/a5_nz_insert.h"
#include "src/backend/common/blocked_store_support.h"
#include "src/ir/transforms/utils/peer_local_work_loop.h"
#include "src/ir/transforms/utils/physical_sync_plan.h"

namespace {

struct TestExtension {
  int value;
};

struct MissingExtension {};

class TestBackend : public pypto::backend::Backend {
 public:
  using Backend::RegisterExtension;

  std::string GetTypeName() const override { return "test-target"; }
  std::string GetArchFamily() const override { return "test-family"; }
};

template <typename Func>
std::string ExpectValueError(Func func) {
  try {
    func();
  } catch (const pypto::ValueError& error) {
    return error.what();
  }
  assert(false && "Expected pypto::ValueError");
  return {};
}

void TestExtensionRegistration() {
  const TestExtension first{17};
  const TestExtension duplicate{42};
  pypto::backend::HardwareLoopCapability loop{};
  loop.profile.supported = true;
  loop.profile.counter_bits = 24;
  TestBackend backend;
  pypto::ir::PassPipeline frontend_only;
  backend.PopulateLoweringPasses(frontend_only, {});
  assert(frontend_only.GetPassNames().empty());
  assert(backend.GetTargetName() == backend.GetTypeName());
  assert(backend.GetDefaultSimPlatform().empty());
  assert(backend.GetIsaMacroNames().empty());
  assert(!backend.FindIsaMacroResources("pto::comm::TPUT"));
  assert(!backend.GetSyncResourceCatalog());
  backend.RegisterExtension(&loop);
  assert(backend.GetCapabilities().empty() && !backend.HasCapability("other.extension"));
  const auto composite = [](const auto&) {
    return pypto::backend::OpSupportResult{pypto::backend::OpSupportStatus::Supported, ""};
  };
  backend.RegisterOpSupportRule("test.composite", composite);
  assert(ExpectValueError([&] {
           backend.RegisterOpSupportRule("test.composite", composite);
         }).find("test.composite") != std::string::npos);
  const auto unknown_op = backend.CheckOpSupport("test.absent");
  assert(unknown_op.status == pypto::backend::OpSupportStatus::Unsupported);
  assert(unknown_op.reason == "test.absent is not supported on backend 'test-target'");
  assert(backend.CheckOpSupport("test.composite").status == pypto::backend::OpSupportStatus::Supported);
  const auto* cap = backend.GetExtension<pypto::backend::HardwareLoopCapability>();
  assert(cap == &loop);
  assert(cap->profile.supported && cap->profile.counter_bits == 24);

  assert(backend.GetExtension<TestExtension>() == nullptr);
  const auto missing = ExpectValueError([&] { (void)backend.RequireExtension<MissingExtension>(); });
  assert(missing.find("test-target") != std::string::npos);
  assert(missing.find("test-family") != std::string::npos);
  assert(missing.find("MissingExtension") != std::string::npos);

  const auto null_error = ExpectValueError([&] { backend.RegisterExtension<TestExtension>(nullptr); });
  assert(null_error.find("null") != std::string::npos);
  assert(null_error.find("TestExtension") != std::string::npos);
  assert(backend.GetExtension<TestExtension>() == nullptr);

  backend.RegisterExtension(&first);
  assert(backend.GetExtension<TestExtension>() == &first);
  assert(&backend.RequireExtension<TestExtension>() == &first);
  const auto duplicate_error = ExpectValueError([&] { backend.RegisterExtension(&duplicate); });
  assert(duplicate_error.find("already registered") != std::string::npos);
  assert(duplicate_error.find("TestExtension") != std::string::npos);
  assert(backend.RequireExtension<TestExtension>().value == 17);
}

void TestTargetSpec(const pypto::backend::Backend& backend, const pypto::backend::AscendTargetSpec& expected,
                    const std::string& type_name, const std::string& target_arch,
                    const std::string& ptoas_arch, const std::string& sim_platform, bool is_910) {
  using pypto::backend::AscendTargetSpec;
  assert(backend.GetExtension<pypto::backend::HardwareLoopCapability>() == nullptr);
  assert(backend.GetArchFamily() == "ascend");
  assert(backend.GetTypeName() == type_name);
  const auto& spec = backend.RequireExtension<AscendTargetSpec>();
  assert(&spec == &expected);
  assert(backend.GetTargetName() == target_arch);
  assert(backend.GetDefaultSimPlatform() == sim_platform);
  const std::vector<std::string> flags{"--pto-arch", ptoas_arch};
  assert(spec.toolchain.pto_target_arch == target_arch);
  assert(spec.toolchain.extra_ptoas_flags == flags);
  assert(spec.toolchain.default_sim_platform == sim_platform);
  assert(spec.toolchain.launch_spec_core_count_method == "set_block_num");
  assert(spec.kernel_abi.uses_l2_bypass_alias_offset == is_910);
  assert(spec.kernel_abi.requires_runtime_subblock_bridge == is_910);
  assert(spec.kernel_abi.requires_no_split_dual_aiv_dispatch == is_910);
  assert(spec.kernel_abi.strips_no_split_single_lane_prologue_guard == !is_910);

  assert(spec.toolchain.requires_level3_tmp_scratch == is_910);
  assert(spec.toolchain.honors_high_precision_algorithm == !is_910);
  assert(spec.memory.gm_access_granularity_bytes == (is_910 ? 512U : 128U));
  assert(spec.memory.l2_cache_line_bytes == 512U);
  assert(spec.memory.recommended_innermost_dim_bytes == (is_910 ? 512U : 128U));
}

void TestL0Spec(const pypto::backend::Backend& backend, bool is_910) {
  using pypto::DataType;
  const auto& l0 = backend.RequireExtension<pypto::backend::AscendL0Spec>();
  assert(l0.fractal_alignment == 16 && l0.min_l0_tile_dim == 16);
  assert(l0.GetL0cMAlignment(DataType::INT32) == (is_910 ? 32 : 16));
  assert(l0.GetL0cMAlignment(DataType::FP32) == 16);
  assert(l0.requires_low_precision_mat_scratch == is_910);
  const auto tile = std::make_shared<pypto::ir::TileType>(std::vector<int64_t>{16, 16}, DataType::INT32);
  using pypto::ir::MemorySpace;
  using pypto::ir::utils::StaticPhysicalAllocationBytes;
  assert(StaticPhysicalAllocationBytes(tile, MemorySpace::Acc, backend) == (is_910 ? 2048U : 1024U));
  assert(StaticPhysicalAllocationBytes(tile, MemorySpace::Acc, &backend) ==
         StaticPhysicalAllocationBytes(tile, MemorySpace::Acc, backend));
  assert(StaticPhysicalAllocationBytes(tile, MemorySpace::Acc, nullptr) == 2048U);
  const auto& model = l0.cost_model;
  assert(model.bw_l0a == (is_910 ? 129.7 : 206.3));
  assert(model.bw_l0b == (is_910 ? 85.4 : 223.8));
  assert(model.bw_drain == (is_910 ? 118.0 : 30.0));
  assert(model.drain_fixed_cycles == (is_910 ? 164.0 : 343.4));
  assert(model.drain_row_cycles == (is_910 ? 4.45 : 4.59));
  assert(model.drain_penalty_cycles == (is_910 ? 2.6 : 0.26));
  assert(model.drain_c0_bytes == 32);
  assert(model.mad_head_cycles == (is_910 ? 21 : 25));
  assert(model.mad_k_fractal_bytes == 32);
  assert(model.mad_fp32_passes == (is_910 ? 2 : 8));
}

void TestCrossCore(const pypto::backend::Backend& backend, bool is_910) {
  using pypto::ir::MemorySpace;
  using pypto::ir::TileLayout;
  using pypto::ir::TileView;
  const auto& cc = backend.RequireExtension<pypto::backend::AscendCrossCoreSpec>();
  assert(cc.requires_gm_pipe_buffer == is_910);
  assert(cc.requires_vto_c_fractal_adapt == !is_910);
  assert(cc.splits_cube_to_vector_transport_in_hardware == !is_910);
  assert(cc.supports_c2v_fixpipe_epilogue == !is_910);
  assert(cc.supports_local_pipe_depth == is_910);
  assert(cc.requires_split_load_tpop_workaround == is_910);
  assert(cc.rejects_mixed_bf16_nz_vec_to_mat_assemble == !is_910);
  assert(cc.supports_fp32_nz_vec_to_mat_insert == !is_910);
  assert(cc.c2v_consumer_ring_uses_transport_slots == !is_910);

  const int slots = pypto::backend::GetAscendC2VConsumerRingSlotCount(cc, 7, 3);
  assert(slots == (is_910 ? 3 : 7));
  TileView original;
  original.fractal = 1024;
  for (const auto space : {MemorySpace::Vec, MemorySpace::Mat, MemorySpace::Left, MemorySpace::Right}) {
    const auto view = pypto::backend::BuildAscendCrossCoreTransferView(cc, space, original);
    assert(view.blayout == (space == MemorySpace::Vec ? original.blayout : TileLayout::col_major));
    assert(view.slayout == (space == MemorySpace::Vec ? original.slayout : TileLayout::row_major));
    assert(view.fractal == original.fractal);
  }
}

void TestOptionalExtensions(const pypto::backend::Backend& backend, bool is_910) {
  namespace b = pypto::backend;
  const auto* buffer = backend.GetExtension<b::AscendBufferIrSpec>();
  const auto* pipeline = backend.GetExtension<b::AscendLocalSoftwarePipelineSpec>();
  const auto* simt = backend.GetExtension<b::AscendSimtSpec>();
  const auto* reg = backend.GetExtension<b::AscendRegSpec>();
  const auto* urma = backend.GetExtension<b::AscendUrmaSpec>();
  const auto* mx = backend.GetExtension<b::AscendMxSpec>();
  assert(buffer == (is_910 ? &b::GetAscend910BufferIrSpec() : &b::GetAscend950DmaBufferIrSpec()));
  assert((pipeline != nullptr) == is_910);
  assert((simt != nullptr) == !is_910);
  assert((reg != nullptr) == !is_910);
  assert((urma != nullptr) == !is_910);
  assert((mx != nullptr) == !is_910);

  assert((backend.GetExtension<b::CcuCollectiveSupport>() != nullptr) == !is_910);
  using pypto::DataType;
  using pypto::ir::RegKind;
  using pypto::ir::RegType;
  const RegType fp32(64, DataType::FP32, RegKind::VecReg);
  if (is_910) {
    assert(buffer->supports_selection && buffer->supports_conversion_and_indexed_ops);
    assert(pipeline->supports_runtime_bound);
    return;
  }
  assert(mx->scale_addr_shift == 4);
  assert(urma->scatter_scratch_bytes == 4608);
  assert(simt->max_threads == 2048 && (simt->max_block_dims == std::array<int, 3>{2048, 2048, 2048}));
  assert((simt->register_tiers ==
          std::vector<std::pair<int, int>>{{256, 128}, {512, 64}, {1024, 32}, {2048, 16}}));
  assert(reg->SupportsRegType(fp32));
  assert(reg->SupportsRegType(RegType(64, DataType::BOOL, RegKind::MaskReg)));
  assert(reg->SupportsRegType(*RegType::GetUReg()));
  const RegType i64(32, DataType::INT64, RegKind::VecReg);
  assert(!reg->SupportsRegType(i64));
}

using pypto::DataType;
namespace ir = pypto::ir;
namespace b = pypto::backend;
using Kwargs = std::vector<std::pair<std::string, std::any>>;

ir::VarPtr Tile(DataType dtype, ir::MemorySpace space) {
  auto type =
      std::make_shared<ir::TileType>(std::vector<int64_t>{16, 32}, dtype, std::nullopt, std::nullopt, space);
  return std::make_shared<ir::Var>("tile", type, ir::Span::unknown());
}

ir::CallPtr Call(const std::string& op, std::vector<ir::ExprPtr> args, Kwargs kwargs = {},
                 ir::TypePtr result = ir::GetUnknownType()) {
  return std::make_shared<ir::Call>(ir::OpRegistry::GetInstance().GetOp(op), std::move(args),
                                    std::move(kwargs), std::move(result), ir::Span::unknown());
}

void ExpectSupport(const b::Backend& backend, const ir::CallPtr& call, bool supported) {
  const auto result = backend.CheckOpSupport(call);
  assert(result.status == (supported ? b::OpSupportStatus::Supported : b::OpSupportStatus::Unsupported));
  assert(result.reason.empty() == supported);
}

void TestStorageRules(const b::Backend& backend, bool is_910) {
  using ir::MemorySpace;
  const auto& l0 = backend.RequireExtension<b::AscendL0Spec>();
  assert(l0.acc_to_nz_gm_store_max_cols == 4095);
  const Kwargs atomic{{"atomic", static_cast<int>(ir::AtomicType::kAdd)}};
  const Kwargs scaled{{"pre_quant", 0.5}};
  const auto offsets = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{}, ir::Span::unknown());
  auto store = [&](DataType src, MemorySpace space, DataType dst, const Kwargs& kwargs, bool nz = false) {
    ir::TensorView view;
    if (nz) view.layout = ir::TensorLayout::NZ;
    auto type = std::make_shared<ir::TensorType>(std::vector<int64_t>{16, 32}, dst, std::nullopt, view);
    auto out = std::make_shared<ir::Var>("out", type, ir::Span::unknown());
    return Call("tile.store", {Tile(src, space), offsets, out}, kwargs);
  };
  auto atomic_store = store(DataType::BF16, MemorySpace::Vec, DataType::BF16, atomic);
  ExpectSupport(backend, atomic_store, true);
  ExpectSupport(backend,
                Call("pld.tile.remote_store", {atomic_store->args_[0], atomic_store->args_[2]}, atomic),
                is_910);

  for (DataType dst : {DataType::INT8, DataType::INT32, DataType::FP32, DataType::FP16, DataType::BF16}) {
    // Pick a reachable source to isolate the destination whitelist.
    const bool allowed = dst != DataType::INT8;
    const auto src = dst == DataType::INT32 ? DataType::INT32 : DataType::FP32;
    ExpectSupport(backend, store(src, MemorySpace::Acc, dst, {}), allowed);
  }
  ExpectSupport(backend, store(DataType::INT32, MemorySpace::Acc, DataType::FP16, {}), false);
  ExpectSupport(backend, store(DataType::INT32, MemorySpace::Acc, DataType::FP16, scaled), true);
  ExpectSupport(backend, store(DataType::FP32, MemorySpace::Acc, DataType::FP16, scaled), !is_910);
  const auto& fixpipe = backend.RequireExtension<b::AscendFixpipeSpec>();
  using Dest = b::FixpipeDest;
  assert(fixpipe.SupportsFixpipePreQuant(DataType::FP32, DataType::FP16, Dest::kGm, false) == !is_910);
  ExpectSupport(backend, store(DataType::FP32, MemorySpace::Acc, DataType::FP32, scaled), !is_910);
  assert(fixpipe.SupportsFixpipePreQuant(DataType::FP32, DataType::FP32, Dest::kGm, false) == !is_910);
  assert(!fixpipe.SupportsFixpipePreQuant(DataType::FP32, DataType::FP32, Dest::kMat, false));
  assert(!fixpipe.SupportsFixpipePreQuant(DataType::FP32, DataType::FP32, Dest::kExtractMat, false));
  ExpectSupport(backend, store(DataType::FP8E4M3FN, MemorySpace::Vec, DataType::FP8E4M3FN, {}, true),
                !is_910);
  ExpectSupport(backend, store(DataType::FP32, MemorySpace::Acc, DataType::FP32, {}, true), true);

  for (DataType src : {DataType::INT32, DataType::FP32}) {
    auto mat = Tile(DataType::FP16, MemorySpace::Mat);
    // Both targets dequantize INT32 to FP16, and A5 also scales FP32 to FP16.
    const bool supported = src == DataType::INT32 || !is_910;
    ExpectSupport(backend, Call("tile.assemble", {mat, Tile(src, MemorySpace::Acc), offsets}, scaled),
                  supported);
    assert(fixpipe.SupportsFixpipePreQuant(src, DataType::FP16, Dest::kMat, false) == supported);
  }
  for (DataType src : {DataType::FP16, DataType::BF16, DataType::INT32}) {
    const bool allowed = src == DataType::FP16 || (src == DataType::BF16 && !is_910);
    const auto bias = Tile(DataType::FP32, MemorySpace::Bias);
    ExpectSupport(backend, Call("tile.move", {Tile(src, MemorySpace::Mat)}, {}, bias->GetType()), allowed);
    assert(l0.SupportsMatToBiasMove(src, DataType::FP32) == allowed);
  }
  const auto unresolved_src = std::make_shared<ir::Var>(
      "src", std::make_shared<ir::TileType>(std::vector<int64_t>{16, 32}, DataType::BF16),
      ir::Span::unknown());
  const auto unresolved_dst = std::make_shared<ir::TileType>(std::vector<int64_t>{16, 32}, DataType::FP32);
  const auto unresolved_move =
      backend.CheckOpSupport(Call("tile.move", {unresolved_src}, {}, unresolved_dst));
  assert(unresolved_move.status == b::OpSupportStatus::Unknown && !unresolved_move.reason.empty());
  const auto unresolved_src_only = backend.CheckOpSupport(
      Call("tile.move", {unresolved_src}, {}, Tile(DataType::FP32, MemorySpace::Bias)->GetType()));
  assert(unresolved_src_only.status == b::OpSupportStatus::Unknown && !unresolved_src_only.reason.empty());
}

void TestSupportAndAliasRules(const b::Backend& backend, bool is_910) {
  const auto supported = b::OpSupportStatus::Supported;
  const auto unsupported = b::OpSupportStatus::Unsupported;
  auto unknown = backend.CheckOpSupport(ir::CallPtr{});
  assert(unknown.status == b::OpSupportStatus::Unknown && unknown.reason == "call has no operator");
  assert(!backend.GetOpAliasRule(nullptr));
  const auto no_op = std::make_shared<ir::Call>(nullptr, std::vector<ir::ExprPtr>{}, ir::Span::unknown());
  assert(backend.CheckOpSupport(no_op).status == b::OpSupportStatus::Unknown);
  assert(!backend.GetOpAliasRule(no_op));
  const std::string missing = "unregistered.op";
  const auto missing_call = std::make_shared<ir::Call>(std::make_shared<ir::Op>(missing),
                                                       std::vector<ir::ExprPtr>{}, ir::Span::unknown());
  assert(backend.CheckOpSupport(missing).reason ==
         missing + " is not supported on backend '" + backend.GetTypeName() + "'");
  assert(backend.CheckOpSupport(missing_call).status == unsupported);
  assert(backend.CheckOpSupport(missing_call).reason == backend.CheckOpSupport(missing).reason);
  assert(!backend.GetOpAliasRule(missing_call));
  assert(backend.CheckOpSupport("tile.matmul_mx").status == (is_910 ? unsupported : supported));
  ExpectSupport(backend, Call("tile.matmul_mx", {}), !is_910);
  assert(backend.CheckOpSupport("tile.cmp").status == supported);
  for (const auto* op : {"buffer.cast", "buffer.gather"}) {
    assert(backend.CheckOpSupport(op).status == (is_910 ? supported : unsupported));
  }
  assert(backend.CheckOpSupport("buffer.copy").status == supported);

  const auto src = Tile(DataType::INT32, ir::MemorySpace::Vec);
  const auto scalar = std::make_shared<ir::ConstInt>(0, DataType::INT32, ir::Span::unknown());
  for (int mode = 0; mode < 6; ++mode) {
    ExpectSupport(backend, Call("tile.cmp", {src, src}, {{"cmp_type", mode}}), mode < 2 || !is_910);
    ExpectSupport(backend, Call("tile.cmps", {src, scalar}, {{"cmp_type", mode}}), mode < 2 || !is_910);
  }
  const auto missing_cmp_type = backend.CheckOpSupport(Call("tile.cmp", {src, src}));
  assert(missing_cmp_type.status == b::OpSupportStatus::Unknown && !missing_cmp_type.reason.empty());
  const auto missing_cmps_type = backend.CheckOpSupport(Call("tile.cmps", {src, scalar}));
  assert(missing_cmps_type.status == b::OpSupportStatus::Unknown && !missing_cmps_type.reason.empty());
  auto prelu = backend.GetOpAliasRule(Call("tile.prelu", {src, src, src}));
  if (is_910) {
    assert(!prelu);
  } else {
    assert(prelu && prelu->forbidden_output_alias_args == std::vector<size_t>({0, 1}));
  }
  auto cast_aliases = [&](DataType from, DataType to) {
    auto call =
        Call("tile.cast", {Tile(from, ir::MemorySpace::Vec)}, {}, Tile(to, ir::MemorySpace::Vec)->GetType());
    return backend.GetOpAliasRule(call).value().forbidden_output_alias_args.value();
  };
  assert(cast_aliases(DataType::FP32, DataType::FP16) ==
         (is_910 ? std::vector<size_t>{0} : std::vector<size_t>{}));
  assert(cast_aliases(DataType::FP16, DataType::FP32) == std::vector<size_t>{0});
  assert(cast_aliases(DataType::FP32, DataType::INT32).empty());
  const auto incomplete = backend.GetOpAliasRule(Call("tile.cast", {nullptr}));
  assert(incomplete && incomplete->forbidden_output_alias_args &&
         incomplete->forbidden_output_alias_args->empty());

  const auto& casts = backend.RequireExtension<b::AscendCastSpec>();
  assert(&casts == (is_910 ? &b::GetAscend910CastSpec() : &b::GetAscend950CastSpec()));
  assert(!casts.edges.empty());
  assert(backend.GetExtension<b::AscendFlatGatherSpec>() ==
         (is_910 ? nullptr : &b::GetAscend950FlatGatherSpec()));
  const auto& spec = backend.RequireExtension<b::AscendTargetSpec>();
  for (DataType dtype : {DataType::FP32, DataType::FP4E2M1X2, DataType::FP4E1M2X2, DataType::INT4,
                         DataType::UINT4, DataType::HF4}) {
    const bool allowed = dtype == DataType::FP32 || (!is_910 && dtype.IsPackedFp4());
    const auto result = b::CheckAscendIncoreDataTypeSupport(spec, dtype);
    assert(result.status == (allowed ? supported : unsupported));
    assert(result.reason.empty() == allowed);
  }
}

void TestAuthoredBufferCredits() {
  using ir::FunctionType;
  using ir::PipeType;
  using pypto::sync::CoreScope;
  const auto& a5 = b::Backend950::Instance();
  const auto& a2a3 = b::Backend910::Instance();
  const auto slot = std::make_shared<ir::Var>("slot", std::make_shared<ir::ScalarType>(DataType::INDEX),
                                              ir::Span::unknown());
  const auto credit = [&](const char* op, PipeType pipe, const ir::ExprPtr& id) {
    return Call(op, {id}, {{"pipe", static_cast<int>(pipe)}});
  };
  for (auto core : {FunctionType::AIC, FunctionType::AIV}) {
    const auto pool_core = core == FunctionType::AIC ? CoreScope::AIC : CoreScope::AIV;
    for (auto pipe : {PipeType::M, PipeType::FIX, PipeType::MTE1, PipeType::MTE2, PipeType::V, PipeType::MTE3,
                      PipeType::S}) {
      const bool supported =
          pipe == PipeType::MTE2 ||
          (core == FunctionType::AIC ? pipe == PipeType::M || pipe == PipeType::FIX || pipe == PipeType::MTE1
                                     : pipe == PipeType::V || pipe == PipeType::MTE3);
      for (int id : {0, 31}) {
        const auto literal = std::make_shared<ir::ConstInt>(id, DataType::INDEX, ir::Span::unknown());
        const auto acquire = credit("system.get_buf", pipe, literal);
        const auto release = credit("system.rls_buf", pipe, slot);
        const auto get = b::DescribeAuthoredBufferCredit(acquire, core, a5);
        const auto put = b::DescribeAuthoredBufferCredit(release, core, a5);
        assert(get.has_value() == supported && put.has_value() == supported);
        assert(!b::DescribeAuthoredBufferCredit(acquire, core, a2a3));
        if (!supported) continue;
        const pypto::sync::PoolKey bank{pypto::sync::ResourceKind::BufferCredit, pool_core};
        assert(get->pool == bank && put->pool == bank && get->pipe == pipe && put->pipe == pipe);
        assert(get->action == b::BufferCreditAction::Acquire && get->static_id == id);
        assert(put->action == b::BufferCreditAction::Release && !put->static_id);
      }
    }
  }
  const auto mte2 = credit("system.get_buf", PipeType::MTE2, slot);
  assert(!b::DescribeAuthoredBufferCredit(mte2, FunctionType::InCore, a5));
  TestBackend other;
  other.RegisterExtension(a5.GetExtension<pypto::sync::ResourceCatalog>());
  assert(!b::DescribeAuthoredBufferCredit(mte2, FunctionType::AIC, other));
  for (int id : {-1, 32}) {
    const auto operand = std::make_shared<ir::ConstInt>(id, DataType::INDEX, ir::Span::unknown());
    assert(!b::DescribeAuthoredBufferCredit(credit("system.get_buf", PipeType::MTE2, operand),
                                            FunctionType::AIC, a5));
  }
}

void TestLocalSyncExecutionContract() {
  namespace b = pypto::backend;
  using pypto::ir::FunctionType;
  using pypto::ir::PipeType;
  const auto& a2a3 = b::Backend910::Instance();
  const auto& a5 = b::Backend950::Instance();
  const auto& execution = b::RequireLocalSyncExecutionContract(a2a3);
  assert(&execution == &b::RequireLocalSyncExecutionContract("a2a3"));
  assert(execution.is_local_pipe(FunctionType::AIC, PipeType::FIX));
  assert(!execution.is_local_pipe(FunctionType::AIV, PipeType::FIX));
  assert(b::HasA2A3LocalSyncRecipes(&a2a3));

  assert(a5.GetExtension<pypto::sync::ResourceCatalog>());
  assert(!b::HasA2A3LocalSyncRecipes(&a5));
  assert(&b::RequireLocalSyncExecutionContract(a5) == &b::GetAscend950DmaLocalSyncExecutionContract());

  // A compatible bank inventory and even the same wire identity cannot
  // supply the selected backend's execution guarantees or native effects.
  TestBackend other;
  other.RegisterExtension(a2a3.GetExtension<pypto::sync::ResourceCatalog>());
  assert(!b::HasA2A3LocalSyncRecipes(&other));
  assert(ExpectValueError([&] { b::RequireLocalSyncExecutionContract(other); }).find("completion") !=
         std::string::npos);
  assert(&b::RequireLocalSyncExecutionContract(a2a3) == &execution);

  // Step decoding must use the passed target contract, not the built-in
  // A2/A3 barrier table. These synthetic names are deliberately different.
  auto alternate = execution;
  alternate.local_barrier_op = +[](FunctionType, PipeType pipe) -> const char* {
    return pipe == PipeType::V ? "system.bar_m" : nullptr;
  };
  const auto barrier = Call("system.bar_v", {}, {{"core_type", std::string("aiv")}},
                            std::make_shared<ir::VoidType>());
  assert(pypto::ir::sync::ReadPhysicalSyncStep(barrier, FunctionType::AIV, execution));
  assert(!pypto::ir::sync::ReadPhysicalSyncStep(barrier, FunctionType::AIV, alternate));
  const auto other_barrier = Call("system.bar_m", {}, {{"core_type", std::string("aiv")}},
                                  std::make_shared<ir::VoidType>());
  assert(pypto::ir::sync::ReadPhysicalSyncStep(other_barrier, FunctionType::AIV, alternate));
  const auto command = *pypto::ir::sync::ReadPhysicalSyncStep(other_barrier, FunctionType::AIV, alternate);
  const auto emitted =
      pypto::ir::sync::PhysicalSyncCommandCall(command, FunctionType::AIV, ir::Span::unknown(), alternate);
  assert(ir::IsOp(emitted, "system.bar_m"));
  assert(pypto::ir::sync::ReadPhysicalSyncStep(emitted, FunctionType::AIV, alternate));

  // Exercise the actual peer seam emitter at both the entry and the backedge.
  const auto span = ir::Span::unknown();
  const auto iv = std::make_shared<ir::Var>("i", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
  const auto bound = [&](int i) { return std::make_shared<ir::ConstInt>(i, DataType::INDEX, span); };
  const auto loop = std::make_shared<ir::ForStmt>(
      iv, bound(0), bound(2), bound(1), std::vector<ir::IterArgPtr>{},
      std::make_shared<ir::ControlFlowBody>(span), std::vector<ir::VarPtr>{}, span);
  const auto fn =
      std::make_shared<ir::Function>("peer", std::vector<ir::VarPtr>{}, std::vector<ir::ParamDirection>{},
                                     std::vector<ir::TypePtr>{}, loop, span, FunctionType::AIV);
  const ir::sync::PeerLocalWorkLoop work{loop, 0, 1, {}, {}};
  const auto result =
      ir::sync::AddPeerWorkSeams(fn, {{&work, {command.direction}, {command.direction}}}, {}, alternate);
  const auto body = ir::As<ir::SeqStmts>(result->body_);
  assert(body && body->stmts_.size() == 2);
  const auto repeated = ir::As<ir::ForStmt>(body->stmts_.back());
  assert(repeated && repeated->body_->stmts_->stmts_.size() == 1);
  for (const auto& cut : {body->stmts_.front(), repeated->body_->stmts_->stmts_.front()}) {
    const auto eval = ir::As<ir::EvalStmt>(cut);
    assert(eval && ir::sync::ReadPhysicalSyncStep(eval->expr_, FunctionType::AIV, alternate) == command);
  }
}

void TestBlockedStoreAdmission() {
  const auto& backend = b::Backend910::Instance();
  ir::BlockedStoreDescriptor store{};
  store.layout = ir::BlockedStoreLayout::NC1HWC0;
  store.source_rows = store.source_columns = 32;
  auto accepts = [&](ir::FunctionType core) {
    return b::SupportsBlockedAccStore(&backend, core, store, DataType::INT32, DataType::FP16, true);
  };
  assert(accepts(ir::FunctionType::AIC));
  assert(!accepts(ir::FunctionType::AIV));
  store.source_rows = backend.GetMemSize(ir::MemorySpace::Acc) / (32 * sizeof(int32_t)) + 1;
  assert(!accepts(ir::FunctionType::AIC));
}

void TestResidentInsertWindows() {
  using namespace ir;
  for (const auto dtype : {DataType::BF16, DataType::FP32}) {
    for (const auto compact : {CompactMode::null, CompactMode::row_plus_one}) {
      auto type = [&](MemorySpace space, int rows, int cols, int valid_rows) {
        return std::make_shared<BufferType>(std::vector<int64_t>{rows, cols}, dtype, space,
                                            std::vector<int64_t>{valid_rows, cols}, TileLayout::col_major,
                                            TileLayout::row_major, 512, PadValue::null,
                                            space == MemorySpace::Vec ? compact : CompactMode::null);
      };
      const auto src = type(MemorySpace::Vec, 16, 32, 16), dst = type(MemorySpace::Mat, 64, 64, 64);
      const int c0 = 32 / dtype.GetByte();
      std::vector<int> expected(64 * 64, -1), actual(expected);
      const int pitch = 16 + (compact == CompactMode::row_plus_one);
      std::vector<int> source(pitch * 32, -2);
      for (const auto [row, col] : {std::pair{16, c0}, std::pair{32, c0}, std::pair{24, 2 * c0}}) {
        const auto window = b::DescribeA5NZInsert(src, dst, row, col);
        assert(window);
        for (int i = 0; i < 16; ++i) {
          for (int j = 0; j < 32; ++j) {
            const int value = (row * 64 + col) * 512 + i * 32 + j;
            source[(j / c0 * pitch + i) * c0 + j % c0] = value;
            const int y = j + col;
            expected[(y / c0 * 64 + row + i) * c0 + y % c0] = value;
          }
        }
        for (int k = 0; k < window->panels; ++k) {
          std::copy_n(source.begin() + k * window->source_pitch / dtype.GetByte(),
                      window->bytes_per_panel / dtype.GetByte(),
                      actual.begin() +
                          (window->destination_offset + k * window->destination_pitch) / dtype.GetByte());
        }
        assert(expected == actual);
      }
      assert(!b::DescribeA5NZInsert(src, dst, 0, 1));
      assert(!b::DescribeA5NZInsert(src, dst, 49, 0));
      if (compact == CompactMode::null) {
        const auto empty = b::DescribeA5NZInsert(type(MemorySpace::Vec, 16, 32, 0), dst, 0, 0);
        assert(empty && empty->panels == 0);
      }
    }
  }
}

void TestA5DmaContract() {
  using ir::FunctionType;
  using ir::MemorySpace;
  using ir::PipeType;
  const auto& contract = b::GetAscend950DmaLocalSyncExecutionContract();
  assert(!contract.scalar_prefix_serialized);
  assert(contract.native_recipes == b::LocalSyncNativeRecipes::Ascend950Dma);
  assert(contract.is_local_pipe(FunctionType::AIV, PipeType::MTE2));
  assert(contract.is_local_pipe(FunctionType::AIV, PipeType::MTE3));
  assert(contract.is_local_pipe(FunctionType::AIV, PipeType::V));
  assert(!contract.local_barrier_op(FunctionType::AIV, PipeType::V));
  assert(contract.is_local_pipe(FunctionType::AIC, PipeType::MTE2));
  assert(std::string(contract.local_barrier_op(FunctionType::AIV, PipeType::MTE3)) == "system.bar_mte3");
  TestBackend target;
  target.RegisterExtension(&contract);
  const auto span = ir::Span::unknown();
  auto scalar = [&](int64_t n) -> ir::ExprPtr {
    return std::make_shared<ir::ConstInt>(n, DataType::INDEX, span);
  };
  auto tuple = [&](int64_t a, int64_t c) -> ir::ExprPtr {
    return std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{scalar(a), scalar(c)}, span);
  };
  const auto tensor_type =
      std::make_shared<ir::TensorType>(std::vector<int64_t>{32, 32}, DataType::FP32, std::nullopt);
  const auto buffer_type =
      std::make_shared<ir::BufferType>(std::vector<int64_t>{32, 32}, DataType::FP32, MemorySpace::Vec);
  const auto tensor = std::make_shared<ir::Var>("gm", tensor_type, span);
  const auto buffer = std::make_shared<ir::Var>("ub", buffer_type, span);
  const auto offsets = tuple(0, 0);
  const auto extents = tuple(32, 32);
  const auto load = Call("buffer.load", {tensor, offsets, extents, buffer}, {}, ir::GetVoidType());
  const auto store = Call("buffer.store", {buffer, offsets, extents, tensor}, {}, ir::GetVoidType());
  for (const auto& op : {load, store}) {
    const auto impl = b::SelectBufferSyncImplementation(op, FunctionType::AIV, target);
    assert(impl.SignalFreeCertified());
    assert(impl.Pipe() == (op == load ? PipeType::MTE2 : PipeType::MTE3));
    assert(impl.ResolveClaims().kind == b::IsaClaimResolutionKind::SignalFree);
    assert(ExpectValueError([&] {
             b::SelectBufferSyncImplementation(op, FunctionType::AIC, target);
           }).find("A5 synchronization") != std::string::npos);
  }
  const auto partial = Call("buffer.load", {tensor, offsets, tuple(16, 32), buffer}, {}, ir::GetVoidType());
  assert(!b::SelectBufferNativeVariant(partial, FunctionType::AIV, target).sync_qualified);
  const auto out_of_bounds =
      Call("buffer.load", {tensor, tuple(1, 0), extents, buffer}, {}, ir::GetVoidType());
  assert(!b::SelectBufferNativeVariant(out_of_bounds, FunctionType::AIV, target).sync_qualified);
  const auto huge_type = std::make_shared<ir::TensorType>(std::vector<int64_t>{32, int64_t{1} << 32},
                                                          DataType::FP32, std::nullopt);
  const auto huge = std::make_shared<ir::Var>("huge", huge_type, span);
  const auto huge_pitch = Call("buffer.load", {huge, offsets, extents, buffer}, {}, ir::GetVoidType());
  assert(!b::SelectBufferNativeVariant(huge_pitch, FunctionType::AIV, target).sync_qualified);
  const auto odd_pitch_type =
      std::make_shared<ir::TensorType>(std::vector<int64_t>{32, 33}, DataType::FP32, std::nullopt);
  const auto odd_pitch = std::make_shared<ir::Var>("odd_pitch", odd_pitch_type, span);
  const auto odd = Call("buffer.load", {odd_pitch, offsets, extents, buffer}, {}, ir::GetVoidType());
  assert(!b::SelectBufferNativeVariant(odd, FunctionType::AIV, target).sync_qualified);
  const auto wider_type =
      std::make_shared<ir::TensorType>(std::vector<int64_t>{32, 40}, DataType::FP32, std::nullopt);
  const auto wider = std::make_shared<ir::Var>("wider", wider_type, span);
  const auto adjacent = Call("buffer.load", {wider, tuple(0, 1), extents, buffer}, {}, ir::GetVoidType());
  assert(!b::SelectBufferNativeVariant(adjacent, FunctionType::AIV, target).sync_qualified);
  const auto aligned = Call("buffer.load", {wider, tuple(0, 8), extents, buffer}, {}, ir::GetVoidType());
  assert(b::SelectBufferNativeVariant(aligned, FunctionType::AIV, target).sync_qualified);
  const auto odd_store = Call("buffer.store", {buffer, offsets, extents, odd_pitch}, {}, ir::GetVoidType());
  const auto adjacent_store =
      Call("buffer.store", {buffer, tuple(0, 1), extents, wider}, {}, ir::GetVoidType());
  const auto aligned_store =
      Call("buffer.store", {buffer, tuple(0, 8), extents, wider}, {}, ir::GetVoidType());
  assert(!b::SelectBufferNativeVariant(odd_store, FunctionType::AIV, target).sync_qualified);
  assert(!b::SelectBufferNativeVariant(adjacent_store, FunctionType::AIV, target).sync_qualified);
  assert(b::SelectBufferNativeVariant(aligned_store, FunctionType::AIV, target).sync_qualified);
  const auto arithmetic = Call("buffer.add", {buffer, buffer, buffer}, {}, ir::GetVoidType());
  assert(!b::SelectBufferNativeVariant(arithmetic, FunctionType::AIV, target).sync_qualified);
  const auto empty = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{}, span);
  const auto alloc = Call("buffer.alloc", {empty, scalar(0)}, {}, buffer_type);
  assert(b::QualifyBufferSyncNonPayload(alloc, target).has_value());
  const auto overflowing_alloc = Call("buffer.alloc", {empty, scalar(65536)}, {}, buffer_type);
  assert(ExpectValueError([&] {
           b::QualifyBufferSyncNonPayload(overflowing_alloc, target);
         }).find("placed full-valid") != std::string::npos);
}

void TestSelectedRowBroadcastScratch() {
  using ir::FunctionType;
  using ir::MemorySpace;
  using ir::TileLayout;
  auto wide_contract = b::RequireLocalSyncExecutionContract(b::Backend910::Instance());
  auto narrow_contract = wide_contract;
  wide_contract.row_broadcast_scratch = {1024, 9216};
  narrow_contract.row_broadcast_scratch = {640, 8832};
  TestBackend wide, narrow;
  wide.RegisterExtension(&wide_contract);
  narrow.RegisterExtension(&narrow_contract);

  const auto span = ir::Span::unknown();
  auto var = [&](const char* name, std::vector<int64_t> shape, TileLayout layout) {
    auto type = std::make_shared<ir::BufferType>(std::move(shape), DataType::FP32, MemorySpace::Vec,
                                                 std::vector<int64_t>{}, layout);
    return std::make_shared<ir::Var>(name, type, span);
  };
  const auto matrix = var("matrix", {8, 8}, TileLayout::row_major);
  const auto column = var("column", {8, 1}, TileLayout::col_major);
  const auto workspace = var("workspace", {1, 64}, TileLayout::row_major);
  const auto operation = Call("buffer.row_expand_mul_workspace", {matrix, column, workspace, matrix}, {},
                              std::make_shared<ir::VoidType>());
  const auto wide_op = b::DescribeBufferSyncOperation(operation, FunctionType::AIV, wide);
  const auto narrow_op = b::DescribeBufferSyncOperation(operation, FunctionType::AIV, narrow);
  const auto window = [&](const ir::ExprPtr& arg) -> std::optional<b::BufferSyncByteWindow> {
    if (arg == matrix) return b::BufferSyncByteWindow{0, 256};
    if (arg == column) return b::BufferSyncByteWindow{256, 288};
    if (arg == workspace) return b::BufferSyncByteWindow{512, 768};
    return std::nullopt;
  };
  // The identical workspace is below one backend's reservation but crosses
  // the other's. Resolving the built-in A2/A3 contract here would accept both.
  b::RequireBufferSyncWorkspaceSeparation(wide_op, window);
  assert(ExpectValueError([&] { b::RequireBufferSyncWorkspaceSeparation(narrow_op, window); })
             .find("placed ordinary Vec window") != std::string::npos);

  const auto implicit = Call("buffer.row_expand_mul", {matrix, column, matrix}, {},
                             std::make_shared<ir::VoidType>());
  const auto wide_implicit = b::DescribeBufferSyncOperation(implicit, FunctionType::AIV, wide);
  const auto narrow_implicit = b::DescribeBufferSyncOperation(implicit, FunctionType::AIV, narrow);
  assert(wide_implicit.Implementation().ImplicitEffects().at(0).begin == 1024);
  assert(narrow_implicit.Implementation().ImplicitEffects().at(0).begin == 640);
}

void TestBuiltInBackends() {
  namespace b = pypto::backend;
  const auto& backends = b::GetBuiltInBackends();
  assert(backends.size() == 2);
  // This negative test needs an unregistered value of the scoped enum's underlying int type.
  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  constexpr b::BackendType unknown{-1};
  assert(b::BackendTypeToString(unknown) == "Unknown");
  assert(ExpectValueError([] { (void)b::GetBackendInstance(unknown); }).find("unexpected BackendType") !=
         std::string::npos);
  assert(backends[0] == &b::Backend910::Instance());
  assert(backends[1] == &b::Backend950::Instance());
  for (const auto* backend : backends) {
    const bool is_910 = backend == &b::Backend910::Instance();
    const auto type = is_910 ? b::BackendType::Ascend910 : b::BackendType::Ascend950;
    assert(b::BackendRegistry::Instance().IsRegistered(backend->GetTypeName()));
    assert(b::GetBackendInstance(type) == backend);
    assert(b::BackendTypeToString(type) == (is_910 ? "Ascend910" : "Ascend950"));
    ir::PassPipeline pipeline;
    backend->PopulateLoweringPasses(pipeline, b::BackendLoweringOptions{});
    const auto names = pipeline.GetPassNames();
    assert(!names.empty() && names.front() == "LowerCompositeOps" && names.back() == "LowerTileToBuffer");
    assert(!backend->GetIsaMacroNames().empty());
    assert(backend->FindIsaMacroResources("pto::comm::TPUT"));
    const auto source = Tile(DataType::FP32, ir::MemorySpace::Vec);
    auto extract = Call("tile.extract", {source}, {}, source->GetType());
    assert(ir::GetFixpipeExtractError(*backend, extract).empty());
    extract = Call("tile.extract", {source}, {{"pre_relu", true}}, source->GetType());
    assert(ir::GetFixpipeExtractError(*backend, extract) ==
           "tile.extract FIXPIPE requires an Acc source and Mat destination");
    TestSupportAndAliasRules(*backend, is_910);
    assert(backend->HasCapability(b::ir_capabilities::kHardwareLoop) == !is_910);
    assert(!backend->HasCapability("unknown.feature"));
    for (const auto& cap : backend->GetCapabilities()) {
      assert(!cap.summary.empty() && backend->HasCapability(cap.id));
    }
    for (const char* name : {"reg.add", "simt.thread_idx", "tensor.quant", "tile.tquant_mx"}) {
      assert((backend->CheckOpSupport(name).status == b::OpSupportStatus::Supported) != is_910);
    }
    auto span = ir::Span::unknown();
    auto empty = std::make_shared<ir::SeqStmts>(std::vector<ir::StmtPtr>{}, span);
    auto region = std::make_shared<ir::RegScopeStmt>("regs", empty, span);
    auto vf =
        std::make_shared<ir::Function>("vf", std::vector<ir::VarPtr>{}, std::vector<ir::ParamDirection>{},
                                       std::vector<ir::TypePtr>{}, region, span, ir::FunctionType::VF);
    auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{vf}, "P", span);
    assert((backend->CheckStmtSupport(region, false).status == b::OpSupportStatus::Unsupported) == is_910);
    auto iv = std::make_shared<ir::Var>("i", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
    auto zero = std::make_shared<ir::ConstInt>(0, DataType::INDEX, span);
    auto two = std::make_shared<ir::ConstInt>(2, DataType::INDEX, span);
    auto one = std::make_shared<ir::ConstInt>(1, DataType::INDEX, span);
    auto loop_body = std::make_shared<ir::ControlFlowBody>(empty, std::vector<ir::ExprPtr>{}, span);
    auto hw_loop = std::make_shared<ir::ForStmt>(iv, zero, two, one, std::vector<ir::IterArgPtr>{}, loop_body,
                                                 std::vector<ir::VarPtr>{}, span, ir::ForKind::Sequential,
                                                 std::vector<std::pair<std::string, std::any>>{},
                                                 std::vector<std::string>{}, ir::HardwareLoopPolicy::Require);
    assert(backend->CheckStmtSupport(hw_loop, /*in_reg_scope=*/false).status ==
           b::OpSupportStatus::Unsupported);
    assert((backend->CheckStmtSupport(hw_loop, /*in_reg_scope=*/true).status ==
            b::OpSupportStatus::Unsupported) == is_910);
    assert((backend->CheckFunctionSupport(vf).status == b::OpSupportStatus::Unsupported) == is_910);
    assert((backend->CheckTypeSupport(ir::RegType::GetUReg(), true).status ==
            b::OpSupportStatus::Unsupported) == is_910);
    assert(ir::VerifyBackendCapabilities(program, *backend).size() == (is_910 ? 2 : 0));
    TestStorageRules(*backend, is_910);
    TestL0Spec(*backend, is_910);
    TestCrossCore(*backend, is_910);
    TestOptionalExtensions(*backend, is_910);
    const auto* catalog = backend->GetExtension<pypto::sync::ResourceCatalog>();
    assert(catalog && catalog == backend->GetSyncResourceCatalog());
    assert(catalog == pypto::sync::FindResourceCatalog(is_910 ? "a2a3" : "a5"));
  }
  assert(pypto::sync::FindResourceCatalog("unknown") == nullptr);
}

}  // namespace

int main() {
  try {
    TestBuiltInBackends();
    TestExtensionRegistration();
    TestLocalSyncExecutionContract();
    TestBlockedStoreAdmission();
    TestA5DmaContract();
    TestResidentInsertWindows();
    TestSelectedRowBroadcastScratch();
    TestAuthoredBufferCredits();
    using pypto::backend::Backend910;
    using pypto::backend::Backend950;
    using pypto::backend::GetAscend910TargetSpec;
    using pypto::backend::GetAscend950TargetSpec;
    TestTargetSpec(Backend910::Instance(), GetAscend910TargetSpec(), "910", "a2a3", "a3", "a2a3sim", true);
    TestTargetSpec(Backend950::Instance(), GetAscend950TargetSpec(), "950", "a5", "a5", "a5sim", false);
  } catch (const std::exception& error) {
    std::cerr << "Backend extension test failed: " << error.what() << '\n';
    return 1;
  }
}
