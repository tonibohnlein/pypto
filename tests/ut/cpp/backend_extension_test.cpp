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

#include <algorithm>
#include <any>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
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
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/ascend/ascend_urma_spec.h"
#include "pypto/backend/ascend/ccu_collective_support.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_registry.h"
#include "pypto/backend/common/backend_type.h"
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
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/printer.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/type.h"
#include "pypto/ir/verifier/backend_capabilities.h"
#include "pypto/ir/verifier/verifier.h"
#include "pypto/sync/resource_catalog.h"
#include "src/backend/ascend/ascend_layout_implementation.h"
#include "src/backend/ascend/layout_pointwise.h"
#include "src/backend/ascend/layout_pricing.h"
#include "src/backend/ascend/ordinary_pointwise.h"
#include "src/backend/ascend/pto_ops_internal.h"
#include "src/backend/ascend/vec_nz_geometry.h"
#include "src/ir/transforms/auto_layout/bind.h"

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
  assert((buffer != nullptr) == is_910);
  assert(b::SupportsAscendBufferIRSelection(&backend) == is_910);
  assert(!b::SupportsAscendBufferIRSelection(nullptr));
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

ir::TileTypePtr NzModel(int64_t rows, int64_t cols, DataType dtype,
                        ir::MemorySpace space = ir::MemorySpace::Mat,
                        std::optional<ir::TileView> view = std::nullopt,
                        std::optional<ir::MemRefPtr> memory = std::nullopt) {
  return std::make_shared<ir::TileType>(std::vector<int64_t>{rows, cols}, dtype, std::move(memory),
                                        std::move(view), space);
}

ir::VarPtr NzOperand(const ir::TileTypePtr& type) {
  return std::make_shared<ir::Var>("operand", type, ir::Span::unknown());
}

ir::CallPtr NzPack(const ir::TileTypePtr& source, const ir::TileTypePtr& destination) {
  return Call("tile.move", {NzOperand(source)},
              {{"target_memory", ir::MemorySpace::Vec},
               {"blayout", ir::TileLayout::col_major},
               {"slayout", ir::TileLayout::row_major}},
              destination);
}

ir::CallPtr NzPush(const ir::TileTypePtr& source, int split = 0) {
  return Call("tile.tpush_to_aic", {NzOperand(source)}, {{"split", split}});
}

void TestVecNzGeometry() {
  const auto& a5 = b::Backend950::Instance();
  const auto& a2 = b::Backend910::Instance();
  using ir::CompactMode;
  using ir::MemorySpace;
  const std::array dtypes{std::pair{DataType::BF16, int64_t{16}}, std::pair{DataType::FP32, int64_t{8}},
                          std::pair{DataType::FP8E4M3FN, int64_t{32}}};
  for (const auto& [dtype, panel_columns] : dtypes) {
    for (const int64_t panel_count : {1, 2, 8, 9}) {
      for (const auto compact : {CompactMode::null, CompactMode::row_plus_one}) {
        const int64_t rows = 32;
        const int64_t columns = panel_count * panel_columns;
        const bool padded = compact == CompactMode::row_plus_one;
        const auto matrix = NzModel(rows, columns, dtype);
        const auto packed = b::MakeVecNzTile(matrix, compact);
        const auto geometry = b::GetVecNzGeometry(packed);
        assert(geometry);
        assert(geometry->representation.space == MemorySpace::Vec &&
               geometry->representation.block == ir::TileLayout::col_major &&
               geometry->representation.scatter == ir::TileLayout::row_major &&
               geometry->representation.fractal == 512 && geometry->representation.pitch_bytes == 0 &&
               geometry->representation.compact == compact);
        const uint64_t byte_width = 32 / panel_columns;
        const uint64_t payload = rows * panel_count * 32;
        const uint64_t footprint = payload + (padded ? panel_count * 32 : 0);
        assert(geometry->rows == rows && geometry->columns == static_cast<uint64_t>(columns));
        assert(geometry->panel_columns == static_cast<uint64_t>(panel_columns));
        assert(geometry->panels == static_cast<uint64_t>(panel_count));
        assert(geometry->register_chunks == (panel_count == 9 ? 2 : 1));
        assert(geometry->logical_bytes == payload && geometry->storage_bytes == footprint);
        assert(geometry->panel_step_bytes == (rows + int64_t{padded}) * 32);
        assert(geometry->FitsRegisterBlockAccessFields());

        // Simulate a physical panel walk. Advance an independent cursor
        // through each live row and every padding row, including the final one.
        std::vector<int64_t> backing(footprint / byte_width, -1);
        uint64_t slot = 0;
        for (int64_t panel = 0; panel < panel_count; ++panel) {
          for (int64_t row = 0; row < rows; ++row) {
            for (int64_t col = 0; col < panel_columns; ++col) {
              const auto logical_col = panel * panel_columns + col;
              const auto offset = geometry->ElementOffset(row, logical_col);
              assert(offset && *offset == slot && backing[slot] == -1);
              backing[slot++] = row * columns + logical_col;
            }
          }
          if (padded) slot += panel_columns;
        }
        assert(slot == backing.size());
        assert(!geometry->ElementOffset(rows, 0) && !geometry->ElementOffset(0, columns));
        size_t unmodified = 0;
        std::vector<bool> seen(rows * columns);
        for (const auto value : backing) {
          if (value < 0) {
            ++unmodified;
          } else {
            assert(!seen[value]);
            seen[value] = true;
          }
        }
        assert(unmodified == (footprint - payload) / byte_width);
        assert(std::all_of(seen.begin(), seen.end(), [](bool present) { return present; }));

        const auto flat = NzModel(rows, columns, dtype, MemorySpace::Vec);
        const auto pack_call = NzPack(flat, packed);
        const auto pack = b::DescribeA5VecNzPack(a5, pack_call);
        assert(pack && pack->reads_within_tile == (panel_count == 8));
        assert(!b::DescribeA5VecNzPack(a2, pack_call));
        const auto push_call = NzPush(packed);
        const auto transfer = b::DescribeA5VecNzTransfer(a5, push_call, matrix);
        assert(transfer && transfer->source_gap_blocks == uint64_t{padded} &&
               transfer->destination_gap_blocks == 0);
        assert(transfer->source.logical_bytes == payload && transfer->source.storage_bytes == footprint);
        assert(!b::DescribeA5VecNzTransfer(a2, push_call, matrix));
      }
    }
  }
}

void TestVecNzCapabilityGuards() {
  const auto& a5 = b::Backend950::Instance();
  using ir::CompactMode;
  using ir::MemorySpace;
  using ir::TileLayout;
  const auto bf16 = DataType::BF16;
  const auto mat = NzModel(16, 128, bf16);
  const auto nz = b::MakeVecNzTile(mat, CompactMode::null);
  const auto flat = NzModel(16, 128, bf16, MemorySpace::Vec);
  assert(nz);
  auto view = ir::tile_view_semantics::GetEffectiveTileView(*nz);
  assert(!b::GetVecNzGeometry(NzModel(17, 128, bf16, MemorySpace::Vec, view)));
  assert(!b::GetVecNzGeometry(NzModel(16, 129, bf16, MemorySpace::Vec, view)));
  auto constant = [](int64_t value) { return ir::MakeIndexConst(value, ir::Span::unknown()); };
  view.valid_shape = {constant(15), constant(128)};
  assert(!b::GetVecNzGeometry(NzModel(16, 128, bf16, MemorySpace::Vec, view)));
  view.valid_shape = {};
  view.start_offset = constant(32);
  assert(!b::GetVecNzGeometry(NzModel(16, 128, bf16, MemorySpace::Vec, view)));
  view.start_offset = nullptr;
  view.stride = {constant(128), constant(1)};
  assert(!b::GetVecNzGeometry(NzModel(16, 128, bf16, MemorySpace::Vec, view)));
  view.stride.clear();

  auto memory_base = std::make_shared<ir::Var>("allocation", ir::GetUnknownType(), ir::Span::unknown());
  auto backing = std::make_shared<ir::MemRef>(memory_base, constant(2), 4096);
  assert(!b::GetVecNzGeometry(NzModel(16, 128, bf16, MemorySpace::Vec, view, backing)));
  backing = std::make_shared<ir::MemRef>(memory_base, constant(32), 4095);
  assert(!b::GetVecNzGeometry(NzModel(16, 128, bf16, MemorySpace::Vec, view, backing)));
  backing = std::make_shared<ir::MemRef>(memory_base, constant(32), 4096);
  const auto nz_bound = NzModel(16, 128, bf16, MemorySpace::Vec, view, backing);
  assert(b::GetVecNzGeometry(nz_bound));
  assert(
      !b::DescribeA5VecNzPack(a5, NzPack(NzModel(16, 128, bf16, MemorySpace::Vec, {}, backing), nz_bound)));

  view.pad = ir::PadValue::zero;
  assert(!b::GetVecNzGeometry(NzModel(16, 128, bf16, MemorySpace::Vec, view)));
  assert(!b::DescribeA5VecNzTransfer(a5, NzPush(nz), NzModel(16, 128, bf16, MemorySpace::Mat, view)));
  assert(!b::DescribeA5VecNzTransfer(a5, NzPush(nz), NzModel(32, 128, bf16)));
  assert(!b::DescribeA5VecNzTransfer(a5, NzPush(nz), NzModel(16, 128, DataType::FP16)));
  assert(!b::DescribeA5VecNzTransfer(a5, NzPush(nz, 1), mat));
  assert(!b::DescribeA5VecNzPack(a5, Call("tile.move", {NzOperand(flat)},
                                          {{"target_memory", MemorySpace::Vec}, {"pre_relu", true}}, nz)));
  assert(!b::DescribeA5VecNzPack(
      a5, Call("tile.move", {NzOperand(flat)},
               {{"target_memory", MemorySpace::Vec}, {"blayout", TileLayout::row_major}}, nz)));

  const auto fp16 = NzModel(16, 128, DataType::FP16);
  assert(b::MakeVecNzTile(fp16, CompactMode::null));
  assert(b::MakeVecNzTile(fp16, CompactMode::row_plus_one));
  assert(!b::MakeVecNzTile(NzModel(16, 128, DataType::FP4E2M1X2), CompactMode::null));
  const auto u8 = NzModel(16, 256, DataType::UINT8);
  const auto packed_u8 = b::MakeVecNzTile(u8, CompactMode::null);
  assert(packed_u8);
  assert(b::DescribeA5VecNzPack(a5, NzPack(NzModel(16, 256, DataType::UINT8, MemorySpace::Vec), packed_u8)));
  assert(!b::DescribeA5VecNzTransfer(a5, NzPush(packed_u8), u8));
  const auto e8m0 = NzModel(16, 256, DataType::FP8E8M0);
  const auto packed_e8m0 = b::MakeVecNzTile(e8m0, CompactMode::null);
  assert(packed_e8m0);
  assert(!b::DescribeA5VecNzPack(a5,
                                 NzPack(NzModel(16, 256, DataType::FP8E8M0, MemorySpace::Vec), packed_e8m0)));
  assert(b::DescribeA5VecNzTransfer(a5, NzPush(packed_e8m0), e8m0));

  // Exercise each field independently of hardware memory capacity.
  const auto large_mat = NzModel(32768, 128, bf16);
  const auto large_nz = b::MakeVecNzTile(large_mat, CompactMode::row_plus_one);
  assert(large_nz && !b::GetVecNzGeometry(large_nz)->FitsRegisterBlockAccessFields());
  assert(b::DescribeA5VecNzPack(a5, NzPack(NzModel(32768, 128, bf16, MemorySpace::Vec), large_nz)));
  assert(b::DescribeA5VecNzTransfer(a5, NzPush(large_nz), large_mat));
  const auto wide_mat = NzModel(16, 4096 * 8, DataType::FP32);
  const auto wide_nz = b::MakeVecNzTile(wide_mat, CompactMode::null);
  assert(wide_nz && !b::DescribeA5VecNzTransfer(a5, NzPush(wide_nz), wide_mat));
  const auto tall_mat = NzModel(65536, 128, bf16);
  const auto tall_nz = b::MakeVecNzTile(tall_mat, CompactMode::null);
  assert(tall_nz && !b::DescribeA5VecNzTransfer(a5, NzPush(tall_nz), tall_mat));
  assert(!b::DescribeA5VecNzPack(a5, NzPack(NzModel(65536, 128, bf16, MemorySpace::Vec), tall_nz)));
  const auto giant = std::numeric_limits<int64_t>::max() / 16 * 16;
  assert(!b::MakeVecNzTile(NzModel(giant, giant, bf16), CompactMode::null));
}

void TestA5LayoutPricing() {
  const auto& a5 = b::Backend950::Instance();
  constexpr uint64_t rows = 32;
  const auto vec = ir::MemorySpace::Vec;
  const b::layout::ExecutionContext execution{ir::FunctionType::InCore, {}, false, true, true};
  const auto checked_work = [&](const ir::CallPtr& call) {
    const auto match = b::MatchConfiguredPointwise(a5, call, execution);
    if (!match) throw pypto::ValueError("Expected checked pointwise writer for " + ir::PythonPrint(call));
    return match->work;
  };
  const auto padded_input =
      b::MakeVecNzTile(NzModel(rows, 128, DataType::FP16), ir::CompactMode::row_plus_one);
  const auto plain_result = b::MakeVecNzTile(NzModel(rows, 128, DataType::FP16), ir::CompactMode::null);
  const auto nz_abs = b::MatchConfiguredPointwise(
      a5, Call("tile.abs", {NzOperand(padded_input)}, {}, plain_result), execution);
  assert(nz_abs && nz_abs->nz_inputs.front() && nz_abs->nz_inputs.front()->panel_rows == rows + 1 &&
         nz_abs->geometry.panel_rows == rows);
  assert(nz_abs->work.block_loads == rows && nz_abs->work.matrix_loads == 0 &&
         nz_abs->work.block_stores == rows);
  b::A5VectorRates strided_rates;
  const auto unit_load = b::PriceA5Vector(nz_abs->work, strided_rates);
  strided_rates.block_load = 7;
  const auto expensive_load = b::PriceA5Vector(nz_abs->work, strided_rates);
  assert(unit_load && expensive_load &&
         expensive_load->recurring_cycles == unit_load->recurring_cycles + 6 * rows);
  strided_rates.block_load.reset();
  assert(!b::PriceA5Vector(nz_abs->work, strided_rates));
  // Per-invocation coefficient injection: no term shares a value with
  // another term, so replacing one instruction kind with another is visible.
  const b::A5VectorRates rates{2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31};
  auto transpose_rates = rates;
  transpose_rates.scatter = 37;
  transpose_rates.chunk_loop = std::nullopt;
  const auto scatter = b::PriceA5Transpose(32, 64, 2, transpose_rates);
  const auto gather = b::PriceA5Transpose(64, 32, 2, transpose_rates);
  assert(scatter && scatter->recurring_cycles == 2 + 32 * (3 + 29 + 3 * 17 + 11 + 37) + 2 * 7);
  assert(gather && gather->recurring_cycles == 2 + 32 * (3 + 29 + 3 * 17 + 13 + 19) + 2 * 7);
  // TTransTile in A5 TTrans.hpp uses scatter for wide rows and gather
  // for tall columns. Its last wide load reads the entire register.
  const auto wide_work = b::DescribeA5TransposeWork(32, 160, 2);
  assert(wide_work.counts.scatters == 64 && wide_work.accesses && wide_work.accesses->size == 4);
  const auto& final_wide_load = wide_work.accesses->groups[2];
  const auto& final_wide_store = wide_work.accesses->groups[3];
  assert(final_wide_load.active_lanes == 128 && final_wide_store.active_lanes == 32 &&
         final_wide_store.mode == b::A5AccessMode::Scatter && final_wide_store.stride_bytes == 64);
  const auto tall_work = b::DescribeA5TransposeWork(160, 32, 2);
  assert(tall_work.counts.gathers == 64 && tall_work.accesses && tall_work.accesses->size == 4);
  assert(tall_work.accesses->groups[2].active_lanes == 32 &&
         tall_work.accesses->groups[2].mode == b::A5AccessMode::Gather);
  assert(!b::PriceA5Transpose(64, 256, 2, transpose_rates));
  transpose_rates.chunk_loop = 5;
  const auto wide = b::PriceA5Transpose(64, 256, 2, transpose_rates);
  assert(wide && wide->recurring_cycles == 2 + 64 * (3 + 5) + 128 * (29 + 3 * 17 + 11 + 37) + 2 * 7);
  b::A5FifoRates fifo_rates{2, 3, 5, std::nullopt, std::nullopt};
  const auto acc_delivery = b::PriceA5AccFifo(32 * 64 * 4, fifo_rates);
  assert(acc_delivery && acc_delivery->setup_once == 0 && acc_delivery->recurring_cycles == 2 + 3 + 256 * 5);
  const auto contiguous = b::CountA5AccFifo(32 * 64 * 4);
  assert(contiguous && contiguous->bursts == 1 && contiguous->blocks == 256 &&
         contiguous->source_gap_blocks == 0 && contiguous->destination_gap_blocks == 0);
  assert(!b::CountA5AccFifo(31));
  assert(!b::PriceA5AccFifo(31, fifo_rates));
  fifo_rates.block.reset();
  assert(!b::PriceA5AccFifo(32 * 64 * 4, fifo_rates));
  const auto single_row = b::CountA5UnaryArithmetic({1, 1, 16});
  assert(single_row.row_iterations == 0 && single_row.chunk_iterations == 2 && single_row.predicates == 2 &&
         single_row.matrix_loads == 2 && single_row.arithmetic == 2 && single_row.flat_stores == 2);
  const auto narrowed = b::MakeVecNzTile(NzModel(rows, 96, DataType::FP16), ir::CompactMode::null);
  const auto narrowing = b::GetVecNzGeometry(narrowed);
  assert(narrowing);
  const auto cast_chunks = b::MakeA5PointwiseTraversal(*narrowing, 64);
  assert(cast_chunks.chunk_columns == 64 && cast_chunks.full_chunks == 1 && cast_chunks.tail_columns == 32);
  const auto widen_native = b::CountA5CastArithmetic(cast_chunks, true);
  const auto narrow_native = b::CountA5CastArithmetic(cast_chunks, false);
  assert(widen_native.matrix_loads == 2 * rows && widen_native.flat_stores == 2 * rows &&
         widen_native.arithmetic == 2 * rows && widen_native.predicates == 2 * rows + 1 &&
         widen_native.lane_rearrangements == 0);
  assert(narrow_native.matrix_loads == rows && narrow_native.flat_stores == rows &&
         narrow_native.arithmetic == 2 * rows && narrow_native.predicates == rows + 1 &&
         narrow_native.lane_rearrangements == rows);
  const auto narrow_call =
      Call("tile.cast", {NzOperand(NzModel(rows, 96, DataType::FP32, vec))},
           {{"target_type", DataType::FP16}, {"mode", 5}, {"saturation_mode", 0}}, narrowed);
  b::A5MemoryIssues narrow_accesses;
  const auto match = b::MatchConfiguredPointwise(a5, narrow_call, execution, nullptr, &narrow_accesses);
  assert(match && narrow_accesses.size == 4);
  const auto& cast_direct = match->work;
  assert(cast_direct.matrix_loads == rows && cast_direct.gathers == rows &&
         cast_direct.block_stores == 2 * rows && cast_direct.unstaggered_panel_addresses == 4 * rows);
  // A narrow FP16 block store addresses a 128-lane register. Only 64
  // results from the full FP32 source issue are written, or 32 at the tail.
  assert(narrow_accesses.groups[1].mode == b::A5AccessMode::Block &&
         narrow_accesses.groups[1].issue_lanes == 128 && narrow_accesses.groups[1].active_lanes == 64 &&
         narrow_accesses.groups[1].panels == 4);
  assert(narrow_accesses.groups[2].mode == b::A5AccessMode::Gather &&
         narrow_accesses.groups[3].active_lanes == 32 && narrow_accesses.groups[3].panels == 2);

  const auto widened = b::MakeVecNzTile(NzModel(rows, 80, DataType::FP32), ir::CompactMode::null);
  const auto widen_call = Call("tile.cast", {NzOperand(NzModel(rows, 80, DataType::FP16, vec))},
                               {{"target_type", DataType::FP32}, {"mode", 5}}, widened);
  b::A5MemoryIssues widen_accesses;
  assert(b::MatchConfiguredPointwise(a5, widen_call, execution, nullptr, &widen_accesses));
  assert(widen_accesses.groups[0].mode == b::A5AccessMode::PackedHalf &&
         widen_accesses.groups[2].mode == b::A5AccessMode::Gather &&
         widen_accesses.groups[2].active_lanes == 16);
  for (const uint64_t panels : {1, 8, 9, 16, 24}) {
    const auto mat = NzModel(rows, panels * 16, DataType::BF16);
    const auto flat = NzModel(rows, panels * 16, DataType::BF16, ir::MemorySpace::Vec);
    const auto packed = b::MakeVecNzTile(mat, ir::CompactMode::null);
    const auto pack = b::DescribeA5VecNzPack(a5, NzPack(flat, packed));
    assert(pack);
    const uint64_t chunks = (panels + 7) / 8;
    const uint64_t full = panels / 8;
    const uint64_t tail = panels % 8 != 0;
    const uint64_t row_chunks = rows * chunks;
    const uint64_t unstaggered = rows * (panels - chunks);
    const auto traversal = b::MakeA5PointwiseTraversal(pack->geometry);
    assert(traversal.full_chunks == full && traversal.tail_columns == (panels % 8) * 16);
    const auto native = b::CountA5ColumnArithmetic(traversal);
    assert(native.matrix_loads == row_chunks && native.row_loads == row_chunks && native.gathers == 0);
    assert(native.arithmetic == row_chunks && native.flat_stores == row_chunks &&
           native.predicates == row_chunks && native.unstaggered_panel_addresses == 0);
    assert(native.row_iterations == rows && native.chunk_iterations == row_chunks);
    const auto native_price = b::PriceA5Vector(native, rates);
    assert(native_price && native_price->setup_once == 0 &&
           native_price->recurring_cycles == 2 + 3 * rows + row_chunks * (5 + 7 + 2 * 11 + 17 + 19));
    const auto binary = b::CountA5BinaryArithmetic(traversal);
    assert(binary.matrix_loads == 2 * row_chunks && binary.row_loads == 0 && binary.gathers == 0);
    const auto binary_price = b::PriceA5Vector(binary, rates);
    assert(binary_price && binary_price->recurring_cycles == native_price->recurring_cycles);

    const auto pack_counts = b::CountA5VecNzPack(*pack);
    assert(pack_counts.matrix_loads == row_chunks && pack_counts.block_stores == row_chunks &&
           pack_counts.predicates == chunks && pack_counts.row_loads == 0 && pack_counts.gathers == 0 &&
           pack_counts.flat_stores == 0 && pack_counts.arithmetic == 0 &&
           pack_counts.unstaggered_panel_addresses == unstaggered);
    assert(pack_counts.row_iterations == row_chunks && pack_counts.chunk_iterations == chunks);
    const auto pack_price = b::PriceA5VecNzPack(*pack, rates);
    assert(pack_price && pack_price->setup_once == 0 &&
           pack_price->recurring_cycles ==
               2 + chunks * (5 + 7) + row_chunks * (3 + 11 + 23) + unstaggered * 31);

    const auto row = NzModel(1, panels * 16, DataType::BF16, vec);
    const auto broadcast = [&](const ir::TileTypePtr& result) {
      return Call("tile.col_expand_mul", {NzOperand(flat), NzOperand(row)}, {}, result);
    };
    const auto direct = checked_work(broadcast(packed));
    const uint64_t masks = (full != 0) + tail;
    assert(direct.predicates == masks && direct.matrix_loads == rows * full && direct.row_loads == full &&
           direct.gathers == tail * (rows + 1) && direct.index_generations == tail);
    assert(direct.arithmetic == row_chunks && direct.block_stores == row_chunks && direct.flat_stores == 0);
    assert(direct.row_iterations == row_chunks && direct.chunk_iterations == full &&
           direct.unstaggered_panel_addresses == unstaggered);
    const auto direct_price = b::PriceA5Vector(direct, rates);
    assert(direct_price && direct_price->setup_once == 0 &&
           direct_price->recurring_cycles == 2 + full * 5 + masks * 7 + row_chunks * (3 + 17 + 23) +
                                                 (rows + 1) * (full * 11 + tail * 13) + tail * 29 +
                                                 unstaggered * 31);

    const auto lhs = NzOperand(flat);
    const auto two_matrices = checked_work(Call("tile.mul", {lhs, lhs}, {}, packed));
    assert(two_matrices.matrix_loads == 2 * rows * full && two_matrices.row_loads == 0 &&
           two_matrices.gathers == 2 * tail * rows);
    const auto two_matrix_price = b::PriceA5Vector(two_matrices, rates);
    assert(two_matrix_price && two_matrix_price->recurring_cycles ==
                                   direct_price->recurring_cycles + (rows - 1) * (full * 11 + tail * 13));

    if (!pack->reads_within_tile) {
      const auto bounded_copy = checked_work(NzPack(flat, packed));
      assert(bounded_copy.matrix_loads == rows * full && bounded_copy.row_loads == 0 &&
             bounded_copy.gathers == rows * tail && bounded_copy.arithmetic == 0 &&
             bounded_copy.block_stores == row_chunks);
      const auto copy_price = b::PriceA5Vector(bounded_copy, rates);
      assert(copy_price && copy_price->recurring_cycles ==
                               direct_price->recurring_cycles - row_chunks * 17 - full * 11 - tail * 13);
    }
    const auto unary = b::CountA5UnaryArithmetic(traversal);
    const auto unary_price = b::PriceA5Vector(unary, rates);
    assert(unary_price && unary_price->recurring_cycles == binary_price->recurring_cycles - row_chunks * 11);
    // The BF16 multiply uses the two-matrix register instruction. The
    // unary and scalar register forms use a verified FP16 scalar signature
    // with the same lane count, shape and destination pitch.
    const auto fp16 = NzModel(rows, panels * 16, DataType::FP16, vec);
    const auto fp16_input = NzOperand(fp16);
    const auto fp16_packed = b::MakeVecNzTile(fp16, ir::CompactMode::null);
    const auto unary_direct = checked_work(Call("tile.neg", {fp16_input}, {}, fp16_packed));
    assert(unary_direct.matrix_loads == rows * full && unary_direct.gathers == rows * tail &&
           unary_direct.row_loads == 0 && unary_direct.arithmetic == row_chunks &&
           unary_direct.block_stores == row_chunks && unary_direct.predicates == masks);
    const auto literal = std::make_shared<ir::ConstFloat>(2.0, DataType::FP16, ir::Span::unknown());
    auto scalar_direct = checked_work(Call("tile.muls", {fp16_input, literal}, {}, fp16_packed));
    assert(scalar_direct.matrix_loads == unary_direct.matrix_loads &&
           scalar_direct.row_loads == unary_direct.row_loads &&
           scalar_direct.gathers == unary_direct.gathers &&
           scalar_direct.arithmetic == unary_direct.arithmetic);
    scalar_direct.scalar_operations = 1;
    auto scalar_rates = rates;
    scalar_rates.scalar_arithmetic.reset();
    assert(!b::PriceA5Vector(scalar_direct, scalar_rates));
    const auto unary_direct_price = b::PriceA5Vector(unary_direct, rates);
    assert(unary_direct_price &&
           unary_direct_price->recurring_cycles == direct_price->recurring_cycles - full * 11 - tail * 13);
    const auto coefficient = b::CountA5RowArithmetic(traversal, pack->geometry);
    assert(coefficient.coefficient_loads == rows);
    if (panels == 1) {
      const uint64_t groups = rows / 8;
      assert(coefficient.matrix_loads == groups && coefficient.flat_stores == groups &&
             coefficient.arithmetic == groups && coefficient.chunk_iterations == groups &&
             coefficient.selects == rows - groups && coefficient.predicates == 1 + rows - groups);
    } else {
      assert(coefficient.matrix_loads == row_chunks && coefficient.flat_stores == row_chunks &&
             coefficient.arithmetic == row_chunks && coefficient.selects == 0);
    }
    const auto coefficient_type = NzModel(rows, 1, DataType::BF16, vec);
    const auto coefficient_direct =
        checked_work(Call("tile.row_expand_mul", {lhs, NzOperand(coefficient_type)}, {}, packed));
    assert(coefficient_direct.matrix_loads == unary_direct.matrix_loads &&
           coefficient_direct.gathers == unary_direct.gathers &&
           coefficient_direct.coefficient_loads == row_chunks && coefficient_direct.selects == 0);
    const auto ordered = b::PriceA5OrderedColumn(b::CountA5OrderedColumnExpansion(traversal), binary, rates);
    assert(ordered && ordered->recurring_cycles ==
                          binary_price->recurring_cycles + 2 + chunks * (5 + 7 + 11) + row_chunks * (3 + 19));

    for (const bool padded : {false, true}) {
      const auto pitch =
          b::MakeVecNzTile(mat, padded ? ir::CompactMode::row_plus_one : ir::CompactMode::null);
      const auto transfer = b::DescribeA5VecNzTransfer(a5, NzPush(pitch), mat);
      assert(transfer);
      const auto fifo = b::CountA5VecNzTransfer(*transfer);
      assert(fifo.payload_bytes == rows * panels * 32 && fifo.bursts == panels &&
             fifo.blocks == rows * panels && fifo.source_gap_blocks == uint64_t{padded} &&
             fifo.destination_gap_blocks == 0);
      const auto default_price = b::PriceA5VecNzTransfer(*transfer, {});
      assert(default_price && default_price->recurring_cycles == 1 + panels + rows * panels);
      auto no_gap_price = b::A5FifoRates{};
      no_gap_price.source_gap.reset();
      assert(b::PriceA5VecNzTransfer(*transfer, no_gap_price).has_value() == (!padded || panels == 1));

      const auto priced_pack = b::DescribeA5VecNzPack(a5, NzPack(flat, pitch));
      assert(priced_pack);
      // TMovNd2NzLoop in A5 TMov.hpp masks the block store, but its
      // contiguous tail load still issues all 128 BF16 lanes.
      const auto description = b::DescribeA5VecNzPackWork(*priced_pack);
      const auto& accesses = *description.accesses;
      assert(accesses.size == 2 * (static_cast<size_t>(full != 0) + tail));
      const auto& final_read = accesses.groups[accesses.size - 2];
      const auto& final_store = accesses.groups[accesses.size - 1];
      assert(final_read.active_lanes == 128 && final_read.repetitions == rows * (tail ? 1 : full));
      assert(final_store.active_lanes == (tail ? (panels % 8) * 16 : 128) &&
             final_store.panels == final_store.active_lanes / 16 &&
             final_store.stride_bytes == (rows + padded) * 32);
      assert(description.counts.unstaggered_panel_addresses == (padded ? 0 : unstaggered));
      const auto packed_work = b::CountA5VecNzPack(*priced_pack);
      const auto direct_work = checked_work(broadcast(pitch));
      assert(packed_work.block_stores == pack_counts.block_stores &&
             direct_work.block_stores == direct.block_stores);
      const auto pack_with_pitch = b::PriceA5Vector(packed_work, rates);
      const auto direct_with_pitch = b::PriceA5Vector(direct_work, rates);
      const auto displacement = padded ? unstaggered * 31 : 0;
      assert(pack_with_pitch &&
             pack_with_pitch->recurring_cycles + displacement == pack_price->recurring_cycles);
      assert(direct_with_pitch &&
             direct_with_pitch->recurring_cycles + displacement == direct_price->recurring_cycles);
      const auto price = b::PriceA5VecNzTransfer(*transfer, b::A5FifoRates{3, 5, 7, 11, 13});
      assert(price && price->setup_once == 0 &&
             price->recurring_cycles ==
                 3 + 5 * panels + 7 * rows * panels + (padded ? 11 * (panels - 1) : 0));
    }

    for (const auto& coefficient : std::array<std::optional<double>, 5>{
             std::nullopt, -1.0, std::numeric_limits<double>::infinity(),
             std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::max()}) {
      auto invalid = rates;
      invalid.load = coefficient;
      assert(!b::PriceA5VecNzPack(*pack, invalid));
    }
  }
}

void TestConfiguredHelperEligibility() {
  class BackendWithBothExtensions final : public b::Backend {
   public:
    BackendWithBothExtensions() {
      RegisterExtension(&b::GetAscend950RegSpec());
      RegisterExtension(&b::GetAscend910BufferIrSpec());
    }
    std::string GetTypeName() const override { return "test-eligibility"; }
    std::string GetArchFamily() const override { return "test-family"; }
  };

  const BackendWithBothExtensions target;
  auto implementation = b::Backend950::Instance().RequireExtension<b::LayoutImplementation>();
  assert(implementation.SupportsConfiguredLowering());
  assert(!implementation.CheckConfiguredResults(nullptr, {}));
  implementation.CheckConfiguredResults = {};
  assert(!implementation.SupportsConfiguredLowering());
  b::layout::ExecutionContext context{ir::FunctionType::InCore, std::nullopt, false, true, true, true};
  assert(b::CanEmitConfiguredPointwise(b::Backend950::Instance(), context));
  assert(!b::CanEmitConfiguredPointwise(b::Backend910::Instance(), context));
  assert(!b::CanEmitConfiguredPointwise(target, context));
  context.buffer_may_select = false;
  assert(b::CanEmitConfiguredPointwise(target, context));
  context.buffer_selected = true;
  assert(!b::CanEmitConfiguredPointwise(target, context));
  context.buffer_selected = false;
  context.split_axis = 0;
  assert(!b::CanEmitConfiguredPointwise(target, context));
  context.split_axis.reset();
  context.has_split_aiv = true;
  assert(!b::CanEmitConfiguredPointwise(target, context));
  context.has_split_aiv = false;
  context.independent_device_entry = false;
  assert(!b::CanEmitConfiguredPointwise(target, context));
  context.independent_device_entry = true;
  context.uses_pypto_planner = false;
  assert(!b::CanEmitConfiguredPointwise(target, context));
  context.uses_pypto_planner = true;
  context.function_type = ir::FunctionType::AIC;
  assert(!b::CanEmitConfiguredPointwise(target, context));
  context.function_type = ir::FunctionType::AIV;
  assert(b::CanEmitConfiguredPointwise(target, context));
}

void TestA5EqualShapeWriterTypeSupport() {
  const auto& backend = b::Backend950::Instance();
  const auto& layout = backend.RequireExtension<b::LayoutImplementation>();
  for (const auto dtype : {DataType::BF16, DataType::INT8}) {
    // Keep the 256-byte register width complete in both cases. A5 TMUL
    // has no ordinary INT8 binary binding to compare with the writer.
    const int64_t columns = 256 / dtype.GetByte();
    const auto type = NzModel(16, columns, dtype, ir::MemorySpace::Vec);
    const auto call = Call("tile.mul", {NzOperand(type), NzOperand(type)}, {}, type);
    const auto shape = std::array{uint64_t{16}, static_cast<uint64_t>(columns)};
    const b::layout::Representation flat{ir::MemorySpace::Vec, ir::TileLayout::row_major,
                                         ir::TileLayout::none_box, 512};
    const b::layout::TensorFacts tensor{flat, dtype, shape, shape, true};
    const ir::Projection indexed{ir::Index::Row, ir::Index::Column};
    const ir::PointwiseSiteAccess access{ir::ObjectKind::Mul, {indexed, indexed}};
    const b::layout::OperationFacts facts{access,
                                          tensor,
                                          {{tensor, nullptr, b::layout::OperandInitialization::Defined},
                                           {tensor, nullptr, b::layout::OperandInitialization::Defined}},
                                          {ir::FunctionType::InCore, std::nullopt, false, true, true}};
    const auto offers = layout.DescribeOperation(call, NzOperand(type), facts).offers;
    const auto configured = std::count_if(offers.begin(), offers.end(), [](const auto& offer) {
      const auto& action = offer.recipe.actions.back();
      return action.lowering == b::layout::Lowering::Configured && action.configured_result;
    });
    assert(configured == (dtype == DataType::BF16 ? 18 : 0));
    const auto unchanged_inputs = std::count_if(offers.begin(), offers.end(), [&](const auto& offer) {
      return std::all_of(offer.inputs.begin(), offer.inputs.end(), [&](const auto& port) {
        return port.layout == flat;
      });
    });
    assert(unchanged_inputs == (dtype == DataType::BF16 ? 3 : 0));
    if (dtype == DataType::INT8) {
      assert(backend.CheckOpSupport(call).status == b::OpSupportStatus::Unsupported);
      continue;
    }
    const auto result = b::MakeVecNzTile(type, ir::CompactMode::row_plus_one);
    const auto configured_call = Call("tile.mul", call->args_, {}, result);
    assert(layout.CanLowerConfiguredOperation(configured_call, facts.context));
    for (const auto& use_context :
         {b::layout::ExecutionContext{ir::FunctionType::AIV, 0, false, true, true},
          b::layout::ExecutionContext{ir::FunctionType::InCore, {}, true, true, true},
          b::layout::ExecutionContext{ir::FunctionType::InCore, {}, false, true, false}}) {
      auto blocked = facts;
      blocked.context = use_context;
      auto description = layout.DescribeOperation(call, NzOperand(type), blocked);
      assert(description.offers.empty() && !layout.CanLowerConfiguredOperation(configured_call, use_context));
    }

    auto partial_view = ir::tile_view_semantics::GetEffectiveTileView(*type);
    partial_view.valid_shape[1] = ir::MakeIndexConst(columns - 16, ir::Span::unknown());
    const auto partial = NzModel(16, columns, dtype, ir::MemorySpace::Vec, partial_view);
    assert(!layout.CanLowerConfiguredOperation(
        Call("tile.mul", {NzOperand(partial), call->args_[1]}, {}, result), facts.context));

    const auto misaligned = NzModel(16, columns + 1, dtype, ir::MemorySpace::Vec);
    auto misaligned_view = ir::tile_view_semantics::GetEffectiveTileView(*result);
    misaligned_view.compact = ir::CompactMode::null;
    misaligned_view.valid_shape = misaligned->shape_;
    const auto misaligned_result = NzModel(16, columns + 1, dtype, ir::MemorySpace::Vec, misaligned_view);
    assert(!layout.CanLowerConfiguredOperation(
        Call("tile.mul", {NzOperand(misaligned), NzOperand(misaligned)}, {}, misaligned_result),
        facts.context));
  }
}

void TestA5MatrixExtremaRegistration() {
  namespace bl = b::layout;
  const auto& backend = b::Backend950::Instance();
  const auto& layout = backend.RequireExtension<b::LayoutImplementation>();
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto vec = ir::MemorySpace::Vec;
  const auto span = ir::Span::unknown();
  const bl::ExecutionContext execution{ir::FunctionType::InCore, {}, false, true, true};
  enum class Case { Full, Broadcast, Partial };
  for (const auto& [op, arithmetic, scalar] :
       {std::tuple{"tile.maximum", "reg.maximum", ir::ObjectKind::Max},
        std::tuple{"tile.minimum", "reg.minimum", ir::ObjectKind::Min}}) {
    const auto& entry = registry.GetEntry(op);
    for (const auto dtype : {DataType::FP16, DataType::FP32, DataType::BF16}) {
      for (const auto test : {Case::Full, Case::Broadcast, Case::Partial}) {
        const auto matrix = NzModel(16, 128, dtype, vec);
        const auto lhs = NzOperand(matrix);
        const auto rhs = test == Case::Broadcast ? NzOperand(NzModel(1, 128, dtype, vec)) : lhs;
        auto call = registry.Create(op, {lhs, rhs}, span);
        if (test == Case::Partial) {
          auto view = ir::tile_view_semantics::GetEffectiveTileView(*matrix);
          view.valid_shape[1] = ir::MakeIndexConst(112, span);
          const auto partial = NzOperand(NzModel(16, 128, dtype, vec, view));
          call = registry.Create(op, {partial, partial}, span);
        }
        const auto result = ir::As<ir::TileType>(call->GetType());
        ir::AccessFailure failure;
        const auto access = ir::ResolveSiteAccess(entry, *call, result, failure);
        assert(access && std::get<ir::PointwiseSiteAccess>(*access).scalar_op == scalar);
        assert(backend.CheckOpSupport(call).status != b::OpSupportStatus::Unsupported);
        const bl::Representation flat{vec, ir::TileLayout::row_major, ir::TileLayout::none_box, 512};
        const std::array<uint64_t, 2> shape{16, 128};
        const std::array<uint64_t, 2> valid{16, test == Case::Partial ? 112u : 128u};
        const bl::TensorFacts model{flat, dtype, shape, valid, true};
        const bl::TensorFacts row{flat, dtype, {1, 128}, {1, 128}, true};
        const bl::OperandFacts left{model, {}, bl::OperandInitialization::Defined};
        const bl::OperandFacts right{
            test == Case::Broadcast ? row : model, {}, bl::OperandInitialization::Defined};
        const auto description =
            layout.DescribeOperation(call, NzOperand(result), {access, model, {left, right}, execution});
        if (test != Case::Full || dtype == DataType::BF16) {
          assert(description.offers.empty());
          continue;
        }
        assert(description.offers.size() == 7 && description.offers.front().declared);
        const auto& a2a3 = b::Backend910::Instance();
        const auto* other = b::FindPointwiseRegisterBinding(a2a3, call->op_);
        assert(other && !b::ProvesNativeMatrixBinary(a2a3, call, result, *other));
        assert(a2a3.CheckOpSupport(call).status == b::OpSupportStatus::Unknown);
        for (const auto& offer : description.offers) {
          const auto& action = offer.recipe.actions.back();
          assert(action.estimate && action.estimate->recurring_cycles > 0);
          if (offer.declared) continue;
          assert(offer.inputs[0].layout == offer.inputs[1].layout);
          const bool blocked = !(offer.inputs[0].layout == flat);
          std::vector<std::pair<size_t, bl::Representation>> inputs;
          if (blocked) inputs = {{0, offer.inputs[0].layout}, {1, offer.inputs[1].layout}};
          const auto configured = b::BindA5PointwiseLayouts(call, action.configured_result, inputs);
          const auto writer = b::MatchConfiguredPointwise(backend, configured, execution);
          assert(writer && std::string_view(writer->arithmetic) == arithmetic &&
                 writer->work.block_loads == (blocked ? 2 * shape[0] * (128 * dtype.GetByte() / 256) : 0));
          assert(!b::MatchConfiguredPointwise(a2a3, configured, execution));
        }
      }
    }
  }
}

void TestMatrixArithmeticWithoutColumnFusion() {
  constexpr auto name = "test.matrix_only_arithmetic";
  auto& registry = ir::OpRegistry::GetInstance();
  registry.Register(name)
      .set_op_category("Test")
      .set_description("Synthetic matrix arithmetic with no column fusion")
      .set_tile_result_coverage(ir::TileResultCoverage::CheckedDomain)
      .functional_execution_memory_access()
      .add_argument("lhs", "Tile")
      .add_argument("rhs", "Tile")
      .f_deduce_type([](const auto& args, const auto&) { return args[0]->GetType(); })
      .set_logical_access(ir::PointwiseAccess{ir::ObjectKind::Max, ir::PointwiseIndexing::Broadcast});

  class Target final : public b::Backend {
   public:
    Target() : Backend(b::Backend950::Instance().GetSoC()) {
      RegisterExtension(&b::GetAscend950RegSpec());
      RegisterExtension(&b::GetAscend950TargetSpec());
      RegisterExtension(b::Backend950::Instance().GetExtension<b::AscendCrossCoreSpec>());
    }
    using Backend::RegisterExtension;

    std::string GetTypeName() const override { return "matrix-capability-test"; }
    std::string GetArchFamily() const override { return "ascend"; }

   protected:
    b::OpSupportResult CheckLoweredOpSupport(const std::string& op, const ir::CallPtr& call) const override {
      if (op.rfind("reg.", 0) == 0) return b::Backend950::Instance().CheckOpSupport(call);
      return Backend::CheckLoweredOpSupport(op, call);
    }
  };
  Target target;
  const auto* load_info = b::Backend950::Instance().GetOpInfo("tile.load");
  target.FinalizeOpRegistration("tile.load", load_info->codegen_func, load_info->infer_pipe_func,
                                load_info->tile_layout_spec, load_info->validate_func,
                                load_info->scratch_plan_func, load_info->check_support_func,
                                load_info->alias_rule_func, load_info->lowering_spec);
  const auto layout = b::MakeAscendLayoutImplementation(target);
  target.RegisterExtension(&layout);
  const b::PointwiseRegisterBinding binding{
      2, "reg.maximum", b::PointwiseInstruction::kMatrixBinary, {DataType::FP16}};
  b::RegisterSimplePtoOp(target, b::AscendPtoTarget::kA5, name, "pto.tmax", binding, true, true);
  Target native_only;
  auto native_binding = binding;
  native_binding.instruction.clear();
  b::RegisterSimplePtoOp(native_only, b::AscendPtoTarget::kA5, name, "pto.tmax", native_binding, true,
                               true);
  const auto native_layout = b::MakeAscendLayoutImplementation(native_only);
  const auto emit = [](const auto&, auto&) { return std::string{}; };
  Target metadata_only;
  metadata_only.RegisterOp(name).set_lowering_spec(binding).f_codegen(emit);
  const auto metadata_layout = b::MakeAscendLayoutImplementation(metadata_only);
  Target permissive_checker;
  permissive_checker.RegisterOp(name).set_lowering_spec(binding).f_codegen(emit).f_check_support(
      [](const auto&) { return b::OpSupportResult{b::OpSupportStatus::Supported, ""}; });
  TestBackend overridden;
  overridden.RegisterOp(name).set_lowering_spec(42).f_codegen(
      [](const auto&, auto&) { return std::string{}; });
  TestBackend a2;
  b::RegisterSimplePtoOp(a2, b::AscendPtoTarget::kA2A3, name, "pto.tmax", binding, true, true);
  const auto vec = ir::MemorySpace::Vec;
  const auto span = ir::Span::unknown();
  const b::layout::ExecutionContext execution{ir::FunctionType::InCore, {}, false, true, true};
  const auto accepted = [&](const b::Backend& backend, const ir::CallPtr& call, const ir::TileTypePtr& type) {
    const auto model = b::AnalyzePointwise(backend, call, type);
    return model && model->ordinary_legal;
  };
  for (const auto& [rows, columns] : {std::pair{16, 128}, std::pair{32, 144}}) {
    const auto matrix = NzModel(rows, columns, DataType::FP16, vec);
    const auto lhs = NzOperand(matrix);
    const auto equal = Call(name, {lhs, lhs}, {}, matrix);
    assert(accepted(target, equal, matrix) && !accepted(overridden, equal, matrix) &&
           !accepted(a2, equal, matrix));
    assert(metadata_only.CheckOpSupport(equal).status == b::OpSupportStatus::Supported);
    assert(!accepted(metadata_only, equal, matrix) && !b::AnalyzePointwise(native_only, equal, matrix));
    const std::array shape{static_cast<uint64_t>(rows), static_cast<uint64_t>(columns)};
    const b::layout::Representation flat{vec, ir::TileLayout::row_major, ir::TileLayout::none_box, 512};
    const b::layout::TensorFacts tensor{flat, DataType::FP16, shape, shape, true};
    const ir::Projection indexed{ir::Index::Row, ir::Index::Column};
    const ir::PointwiseSiteAccess access{ir::ObjectKind::Max, {indexed, indexed}};
    const b::layout::OperandFacts initialized{tensor, {}, b::layout::OperandInitialization::Defined};
    const b::layout::OperationFacts facts{access, tensor, {initialized, initialized}, execution};
    const auto result = NzOperand(matrix);
    const auto native = native_layout.DescribeOperation(equal, result, facts);
    assert(native.offers.empty() && native.ordinary.defines_valid_result && native.ordinary.output.bytes &&
           native.ordinary.memory.workspace && native.ordinary.memory.workspace->bytes == 0);
    const auto unproved = metadata_layout.DescribeOperation(equal, result, facts);
    assert(unproved.offers.empty() && !unproved.ordinary.defines_valid_result);
    const auto offers = layout.DescribeOperation(equal, result, facts).offers;
    assert(offers.size() == (columns == 128 ? 7 : 3) && offers[0].declared && offers[0].recipe.actions.back().estimate);
    size_t unchanged = 0;
    for (const auto& offer : offers) {
      if (offer.declared || !(offer.inputs.front().layout == flat)) continue;
      ++unchanged;
      const auto& action = offer.recipe.actions.back();
      assert(!offer.declared && action.estimate && offer.inputs.size() == 2);
      const auto call = Call(name, equal->args_, {}, action.configured_result);
      assert(!b::MatchConfiguredPointwise(metadata_only, call, execution));
      assert(!b::MatchConfiguredPointwise(native_only, call, execution));
      const auto match = b::MatchConfiguredPointwise(target, call, execution);
      assert(match && binding.instruction == match->arithmetic && match->work.matrix_loads == 2 * shape[0] &&
             match->work.gathers == (columns > 128 ? 2 * shape[0] : 0));
      const auto price = b::PriceA5Vector(match->work, {});
      assert(price && price->recurring_cycles == action.estimate->recurring_cycles);
    }
    assert(unchanged == 2);
    const auto row = NzOperand(NzModel(1, columns, DataType::FP16, vec));
    auto partial_view = ir::tile_view_semantics::GetEffectiveTileView(*matrix);
    partial_view.valid_shape[1] = ir::MakeIndexConst(columns - 16, span);
    const auto partial = NzOperand(NzModel(rows, columns, DataType::FP16, vec, partial_view));
    for (const auto& inputs : {std::vector<ir::ExprPtr>{lhs, row}, std::vector<ir::ExprPtr>{row, lhs},
                               std::vector<ir::ExprPtr>{lhs, partial}}) {
      assert(!accepted(target, Call(name, inputs, {}, matrix), matrix));
    }
    const auto fp32 = NzModel(rows, columns, DataType::FP32, vec);
    const auto unproved_type = Call(name, {NzOperand(fp32), NzOperand(fp32)}, {}, fp32);
    assert(!accepted(target, unproved_type, fp32) && !accepted(metadata_only, unproved_type, fp32) &&
           !accepted(permissive_checker, unproved_type, fp32));
    const auto authored_fp32 =
        Call(name, unproved_type->args_, {}, b::MakeVecNzTile(fp32, ir::CompactMode::null));
    assert(!b::MatchConfiguredPointwise(metadata_only, authored_fp32, execution));
    assert(!b::MatchConfiguredPointwise(permissive_checker, authored_fp32, execution));
    assert(!accepted(target, Call(name, equal->args_, {{"high_precision", true}}, matrix), matrix));
  }

  // Both programs use ordinary lowering. The authored layout alone selects
  // the configured writer, and its repeated input keeps both arithmetic slots.
  const auto dims = [&](int64_t rows, int64_t cols) {
    return std::make_shared<ir::MakeTuple>(
        std::vector<ir::ExprPtr>{ir::MakeIndexConst(rows, span), ir::MakeIndexConst(cols, span)}, span);
  };
  const auto gm = std::make_shared<ir::Var>(
      "gm", std::make_shared<ir::TensorType>(std::vector<int64_t>{16, 128}, DataType::FP16, std::nullopt),
      span);
  const auto load = registry.Create("tile.load", {gm, dims(0, 0), dims(16, 128), dims(16, 128)},
                                    {{"target_memory", vec}}, span);
  const auto input = std::make_shared<ir::Var>("input", load->GetType(), span);
  const auto native = ir::As<ir::TileType>(load->GetType());
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO, false, ir::kDefaultRuntimeKind, false);
  context.EnterContext();
  for (const auto compact : {std::optional<ir::CompactMode>{}, std::optional{ir::CompactMode::null},
                             std::optional{ir::CompactMode::row_plus_one}}) {
    const auto type = compact ? b::MakeVecNzTile(native, *compact) : native;
    const auto call = Call(name, {input, input}, {}, type);
    const auto result = std::make_shared<ir::Var>("out", type, span);
    const std::vector<ir::StmtPtr> body{std::make_shared<ir::AssignStmt>(input, load, span),
                                        std::make_shared<ir::AssignStmt>(result, call, span),
                                        std::make_shared<ir::ReturnStmt>(std::vector<ir::ExprPtr>{}, span)};
    const auto function = std::make_shared<ir::Function>(
        "matrix", std::vector<ir::VarPtr>{gm}, std::vector{ir::ParamDirection::In},
        std::vector<ir::TypePtr>{}, std::make_shared<ir::SeqStmts>(body, span), span,
        ir::FunctionType::InCore);
    const auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{function}, "", span);
    const auto lowered = b::LowerConfiguredPointwise(target)(program);
    if (!compact) {
      assert(lowered == program);
    } else {
      assert(lowered->functions_.size() == 2);
      const auto text = ir::PythonPrint(lowered);
      assert(text.find("reg.maximum(lhs_value, rhs_value") != std::string::npos);
      assert(text.find("block_stride=" + std::to_string(16 + (*compact == ir::CompactMode::row_plus_one))) !=
             std::string::npos);
    }
  }
  // The native evidence query uses the installed lowering, including at
  // widths where the NZ register writer cannot lay out complete blocks.
  const auto type = NzModel(16, 7, DataType::FP16, vec);
  const auto operand = NzOperand(type);
  const auto logarithm = Call("tile.log", {operand}, {}, type);
  const auto& ascend = b::Backend950::Instance();
  const auto implementation = b::MakeAscendLayoutImplementation(ascend);
  const auto span_type = NzOperand(type);
  ir::AccessFailure failure;
  const auto access = ir::ResolveSiteAccess(registry.GetEntry("tile.log"), *logarithm, type, failure);
  assert(access && !b::GetVecNzGeometry(b::MakeVecNzTile(type, ir::CompactMode::null)));
  const std::array<uint64_t, 2> shape{16, 7};
  namespace bl = b::layout;
  const bl::TensorFacts tensor{
      {vec, ir::TileLayout::row_major, ir::TileLayout::none_box, 512},
      DataType::FP16, shape, shape, true};
  const bl::OperationFacts native_facts{access, tensor,
                                      {{tensor, {}, bl::OperandInitialization::Defined}}, execution};
  const auto proof = implementation.DescribeOperation(logarithm, span_type, native_facts);
  assert(proof.ordinary.defines_valid_result && proof.ordinary.output.bytes && proof.offers.empty());
  assert(!b::AnalyzePointwise(ascend, logarithm, type));

  const auto authored_type = b::MakeVecNzTile(native, ir::CompactMode::null);
  const auto base = std::make_shared<ir::Var>("named", ir::GetPtrType(), span);
  const auto backing = std::make_shared<ir::MemRef>(base, 0, 0, span, true);
  const auto named_type = std::make_shared<ir::TileType>(authored_type->shape_, authored_type->dtype_,
                                                        backing, authored_type->tile_view_, vec);
  const auto authored = Call("tile.log", {input}, {}, named_type);
  const auto binding_result = std::make_shared<ir::Var>("named_log", named_type, span);
  const auto kernel = std::make_shared<ir::Function>(
      "named_native", std::vector<ir::VarPtr>{gm}, std::vector{ir::ParamDirection::In},
      std::vector<ir::TypePtr>{},
      std::make_shared<ir::SeqStmts>(std::vector<ir::StmtPtr>{
          std::make_shared<ir::AssignStmt>(input, load, span),
          std::make_shared<ir::AssignStmt>(binding_result, authored, span),
          std::make_shared<ir::ReturnStmt>(std::vector<ir::ExprPtr>{}, span)}, span),
      span, ir::FunctionType::InCore);
  const auto untouched = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "", span);
  assert(!implementation.HasAuthoredResultBinding(authored));
  assert(b::LowerConfiguredPointwise(ascend)(untouched) == untouched);
  context.ExitContext();
}

void TestPointwiseOffersPriceOrderedInputs() {
  namespace bl = b::layout;
  const auto& backend = b::Backend950::Instance();
  const auto vec = ir::MemorySpace::Vec;
  const auto regular = b::MakeAscendLayoutImplementation(backend);
  b::A5LayoutPricing gather_rates;
  gather_rates.vector.gather = 9;
  const auto gather_priced = b::MakeAscendLayoutImplementation(backend, gather_rates);
  const bl::ExecutionContext execution{ir::FunctionType::InCore, {}, false, true, true};
  enum class Inputs { Matrices, RowFirst, RowLast };
  struct Test {
    int rows;
    int columns;
    Inputs inputs;
    const char* op;
  };
  for (const auto& test :
       {Test{16, 128, Inputs::Matrices, "tile.mul"}, Test{16, 128, Inputs::RowLast, "tile.mul"},
        Test{16, 128, Inputs::RowFirst, "tile.sub"}, Test{32, 144, Inputs::RowLast, "tile.mul"}}) {
    const auto [rows, columns, inputs, op] = test;
    const auto matrix = NzModel(rows, columns, DataType::FP16, vec);
    const auto row = NzModel(1, columns, DataType::FP16, vec);
    const auto call = Call(op,
                           {NzOperand(inputs == Inputs::RowFirst ? row : matrix),
                            NzOperand(inputs == Inputs::RowLast ? row : matrix)},
                           {}, matrix);
    const auto result = NzOperand(matrix);
    const auto* entry = ir::LookupOpEntry(call->op_);
    ir::AccessFailure failure;
    const auto access = ir::ResolveSiteAccess(*entry, *call, matrix, failure);
    assert(access);
    const auto make_facts = [vec, width = columns](uint64_t height) {
      const std::array shape{height, static_cast<uint64_t>(width)};
      const bl::Representation layout{vec, ir::TileLayout::row_major, ir::TileLayout::none_box, 512};
      return bl::TensorFacts{layout, DataType::FP16, shape, shape, true};
    };
    const auto matrix_facts = make_facts(rows);
    const auto operand = [](const auto& tensor) {
      return bl::OperandFacts{tensor, nullptr, bl::OperandInitialization::Defined};
    };
    const bl::OperationFacts facts{access,
                                   matrix_facts,
                                   {operand(make_facts(inputs == Inputs::RowFirst ? 1 : rows)),
                                    operand(make_facts(inputs == Inputs::RowLast ? 1 : rows))},
                                   execution};
    const auto native = b::AnalyzePointwise(backend, call, matrix);
    assert(native && native->ordinary_legal && native->native_work);
    assert(native->native_work->expansion.has_value() == (inputs == Inputs::RowFirst));
    const auto offers = regular.DescribeOperation(call, result, facts).offers;
    const auto repriced = gather_priced.DescribeOperation(call, result, facts).offers;
    assert(offers.size() == (inputs == Inputs::Matrices ? 19 : 3) && repriced.size() == offers.size());
    const auto pitch = [](const bl::Representation& rep) {
      if (rep.scatter == ir::TileLayout::none_box) return 0;
      return rep.compact == ir::CompactMode::null ? 1 : 2;
    };
    std::set<std::array<int, 3>> actual;
    for (size_t i = 0; i < offers.size(); ++i) {
      const auto& action = offers[i].recipe.actions.back();
      const auto& changed = repriced[i].recipe.actions.back();
      assert(offers[i].declared == (i == 0) && action.estimate && changed.estimate);
      uint64_t gathers = 0;
      if (i != 0) {
        const auto& offer = offers[i];
        const auto& repriced_offer = repriced[i];
        assert(offer.output == repriced_offer.output);
        assert(offer.inputs.size() == 2 && repriced_offer.inputs.size() == 2);
        assert(
            actual.insert({pitch(offer.inputs[0].layout), pitch(offer.inputs[1].layout), pitch(offer.output)})
                .second);
        std::vector<std::pair<size_t, bl::Representation>> inputs_by_layout;
        for (size_t slot = 0; slot < offers[i].inputs.size(); ++slot) {
          const auto& port = offers[i].inputs[slot];
          const auto& changed_port = repriced_offer.inputs[slot];
          assert(port.layout == changed_port.layout && port.native == changed_port.native &&
                 port.owned_bytes == changed_port.owned_bytes && port.sources == changed_port.sources);
          if (pitch(port.layout) != 0) {
            const auto physical_rows = rows + (port.layout.compact == ir::CompactMode::row_plus_one);
            assert(port.owned_bytes == static_cast<uint64_t>(physical_rows * columns * 2));
            inputs_by_layout.emplace_back(slot, port.layout);
          }
        }
        const auto rebound = b::BindA5PointwiseLayouts(call, action.configured_result, inputs_by_layout);
        const auto match = b::MatchConfiguredPointwise(backend, rebound, execution);
        assert(match && match->projections == std::get<ir::PointwiseSiteAccess>(*access).inputs);
        gathers = columns > 128 ? rows + 1 : 0;
        assert(match->work.gathers == gathers);
        if (inputs == Inputs::Matrices) {
          assert(match->work.matrix_loads + match->work.block_loads == 2 * static_cast<uint64_t>(rows) &&
                 match->work.block_loads == inputs_by_layout.size() * static_cast<uint64_t>(rows) &&
                 match->work.row_loads == 0);
        } else {
          assert(match->work.matrix_loads == static_cast<uint64_t>(rows) && match->work.row_loads == 1);
        }
      }
      assert(changed.estimate->recurring_cycles == action.estimate->recurring_cycles + 8 * gathers);
    }
    for (int output : {1, 2}) {
      if (inputs == Inputs::Matrices) {
        for (int lhs : {0, 1, 2})
          for (int rhs : {0, 1, 2}) assert(actual.count({lhs, rhs, output}) == 1);
      } else {
        assert(actual.count({0, 0, output}) == 1);
      }
    }
    for (const auto rate : {std::optional<double>{}, std::optional{-1.0},
                            std::optional{std::numeric_limits<double>::infinity()},
                            std::optional{std::numeric_limits<double>::quiet_NaN()}}) {
      b::A5LayoutPricing invalid;
      invalid.vector.arithmetic = rate;
      const auto missing =
          b::MakeAscendLayoutImplementation(backend, invalid).DescribeOperation(call, result, facts).offers;
      assert(missing.size() == 1 && missing[0].declared && !missing[0].recipe.actions.back().estimate);
    }
    b::A5LayoutPricing zero;
    zero.vector.arithmetic = 0;
    const auto zero_arithmetic =
        b::MakeAscendLayoutImplementation(backend, zero).DescribeOperation(call, result, facts).offers;
    assert(zero_arithmetic.size() == offers.size() && zero_arithmetic[0].recipe.actions.back().estimate &&
           zero_arithmetic[0].recipe.actions.back().estimate->recurring_cycles ==
               offers[0].recipe.actions.back().estimate->recurring_cycles -
                   native->native_work->arithmetic.arithmetic);
  }
}

void TestCheckedOperationFields() {
  namespace al = ir::auto_layout;
  namespace bl = b::layout;
  const auto span = ir::Span::unknown();
  const auto vec = ir::MemorySpace::Vec;
  const auto col = ir::TileLayout::col_major;
  const auto row = ir::TileLayout::row_major;
  auto& registry = ir::OpRegistry::GetInstance();
  const auto resolve = [](const ir::CallPtr& call, const ir::TileTypePtr& type) {
    ir::AccessFailure failure;
    const auto access = ir::ResolveSiteAccess(*ir::LookupOpEntry(call->op_), *call, type, failure);
    assert(access);
    return *access;
  };
  const auto src = NzOperand(NzModel(16, 128, DataType::FP32, vec));
  const auto cast = registry.Create(
      "tile.cast", {src}, {{"target_type", DataType::FP16}, {"mode", 5}, {"saturation_mode", 0}}, span);
  const auto type = ir::As<ir::TileType>(cast->GetType());
  const auto access = resolve(cast, type);
  bl::Work configured{bl::WorkKind::Pointwise, {}, {}, bl::Lowering::Configured};
  configured.configured_result = b::MakeVecNzTile(type, ir::CompactMode::null);
  const auto rebound = al::BindConfiguredCall(cast, NzOperand(type), configured, access, cast->args_);
  assert(rebound && rebound->GetKwarg<int>("mode") == 5 && rebound->HasKwarg("saturation_mode") &&
         rebound->GetKwarg<int>("saturation_mode") == 0);
  for (const auto* key : {"mode", "saturation_mode"}) {
    configured.layout_kwargs = {{key, row}};
    assert(!al::BindConfiguredCall(cast, NzOperand(type), configured, access, cast->args_));
  }
  const auto broadcast =
      registry.Create("tile.sub", {NzOperand(type), NzOperand(NzModel(1, 128, DataType::FP16, vec))}, span);
  const auto broadcast_type = ir::As<ir::TileType>(broadcast->GetType());
  configured.layout_kwargs.clear();
  configured.configured_result = b::MakeVecNzTile(broadcast_type, ir::CompactMode::null);
  const auto broadcast_access = resolve(broadcast, broadcast_type);
  assert(al::BindConfiguredCall(broadcast, NzOperand(broadcast_type), configured, broadcast_access,
                                broadcast->args_));
  assert(!al::BindConfiguredCall(broadcast, NzOperand(broadcast_type), configured, broadcast_access,
                                 {broadcast->args_[1], broadcast->args_[0]}));
  const auto equal = registry.Create("tile.sub", {NzOperand(type), NzOperand(type)}, span);
  const auto equal_type = ir::As<ir::TileType>(equal->GetType());
  assert(!al::BindConfiguredCall(equal, NzOperand(equal_type), configured, resolve(equal, equal_type),
                                 {equal->args_[1], equal->args_[0]}));

  // This registration deliberately makes an otherwise physical field
  // change the source's effects. Equal shapes and the deduced result alone
  // would accept the candidate.
  constexpr auto effectful = "test.move_with_layout_effect";
  registry.Register(effectful)
      .set_op_category("Test")
      .set_description("Synthetic transfer whose destination layout changes a source effect")
      .add_argument("input", "Tile")
      .set_attr<ir::MemorySpace>("target_memory")
      .set_attr<ir::TileLayout>("blayout")
      .functional_execution_memory_access()
      .set_logical_access(ir::TransferAccess{[](const ir::Call&) { return true; }, {"blayout"}})
      .set_arg_effect(0,
                      [](const Kwargs& kwargs) {
                        const auto it = std::find_if(kwargs.begin(), kwargs.end(), [](const auto& field) {
                          return field.first == "blayout";
                        });
                        return it == kwargs.end() ? ir::ArgEffect::Read : ir::ArgEffect::Write;
                      })
      .f_deduce_type([&registry, span](const auto& args, const auto& kwargs) {
        return registry.Create("tile.move", args, kwargs, span)->GetType();
      });
  configured.kind = bl::WorkKind::Transfer;
  const Kwargs destination{{"target_memory", vec}, {"blayout", col}};
  const auto moved = registry.Create("tile.move", {src}, destination, span);
  configured.configured_result = ir::As<ir::TileType>(moved->GetType());
  configured.layout_kwargs = {{"blayout", col}};
  const auto move = registry.Create("tile.move", {src}, {{"target_memory", vec}}, span);
  const auto move_type = ir::As<ir::TileType>(move->GetType());
  const auto move_access = resolve(move, move_type);
  const auto move_result = NzOperand(move_type);
  bl::Recipe recipe{{configured}, {16 * 128 * 4}, std::vector<bl::Temporary>{}, true};
  const auto bound = al::CheckOperationBinding(recipe, move, move_result, move_access);
  assert(bound && bound->configured_call &&
         bound->configured_call->GetKwarg<ir::TileLayout>("blayout") == col);
  for (const auto storage :
       {bl::ResultStorage{std::nullopt, true}, bl::ResultStorage{std::nullopt, false, 0}}) {
    auto forbidden = recipe;
    forbidden.output = storage;
    assert(!al::CheckOperationBinding(forbidden, move, move_result, move_access));
  }
  for (const auto& fields : {std::vector<std::pair<std::string, ir::TileLayout>>{{"target_memory", row}},
                             {{"blayout", col}, {"blayout", col}},
                             {{"blayout", static_cast<ir::TileLayout>(-1)}},
                             {{"blayout", row}}}) {
    auto forbidden = configured;
    forbidden.layout_kwargs = fields;
    assert(!al::BindConfiguredCall(move, move_result, forbidden, move_access, move->args_));
  }
  const auto pinned = registry.Create("tile.move", {src}, {{"target_memory", vec}, {"blayout", row}}, span);
  const auto forbidden = registry.Create(effectful, {src}, {{"target_memory", vec}}, span);
  for (const auto& original : {pinned, forbidden}) {
    const auto original_type = ir::As<ir::TileType>(original->GetType());
    assert(!al::BindConfiguredCall(original, NzOperand(original_type), configured,
                                   resolve(original, original_type), original->args_));
  }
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

void TestAuditedPointwiseSupport(const b::Backend& backend, bool is_910) {
  using Status = b::OpSupportStatus;
  const auto scalar_binary = [&](const char* name, DataType tile_dtype, DataType scalar_dtype) {
    const auto input = Tile(tile_dtype, ir::MemorySpace::Vec);
    const auto scalar = std::make_shared<ir::Var>("scalar", std::make_shared<ir::ScalarType>(scalar_dtype),
                                                  ir::Span::unknown());
    return Call(name, {input, scalar}, {}, input->GetType());
  };
  for (const auto* name : {"tile.adds", "tile.subs"}) {
    assert(backend.CheckOpSupport(scalar_binary(name, DataType::FP32, DataType::FP32)).status ==
           Status::Supported);
    assert(backend.CheckOpSupport(scalar_binary(name, DataType::FP16, DataType::FP32)).status ==
           Status::Supported);
    const auto unsupported_scalar = scalar_binary(name, DataType::FP32, DataType::INDEX);
    assert(backend.CheckOpSupport(unsupported_scalar).status == Status::Unknown);
    assert(backend.CheckOpSupport(scalar_binary(name, DataType::BF16, DataType::FP32)).status ==
           (is_910 ? Status::Unknown : Status::Supported));
  }
  const auto unsigned_add = scalar_binary("tile.adds", DataType::UINT32, DataType::UINT32);
  assert(backend.CheckOpSupport(unsigned_add).status == (is_910 ? Status::Unknown : Status::Supported));
  assert(backend.CheckOpSupport(scalar_binary("tile.subs", DataType::UINT32, DataType::UINT32)).status ==
         Status::Unknown);
  for (const auto dtype : {DataType::FP16, DataType::FP32, DataType::BF16}) {
    const auto input = Tile(dtype, ir::MemorySpace::Vec);
    const auto exponential = Call("tile.exp", {input}, {}, input->GetType());
    assert(backend.CheckOpSupport(exponential).status ==
           (dtype == DataType::BF16 ? Status::Unknown : Status::Supported));
  }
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

  const auto span = ir::Span::unknown();
  const auto matrix_type = std::make_shared<ir::TileType>(std::vector<int64_t>{32, 128}, DataType::FP32);
  const auto matrix = std::make_shared<ir::Var>("matrix", matrix_type, span);
  const auto row_type = std::make_shared<ir::TileType>(std::vector<int64_t>{1, 128}, DataType::FP32);
  const auto row = std::make_shared<ir::Var>("row", row_type, span);
  const auto column = Call("tile.col_expand_add", {matrix, row}, {}, matrix_type);
  assert(backend.CheckOpSupport(column).status == supported);
  const auto narrowed =
      std::make_shared<ir::TileType>(std::vector<int64_t>{32, 128}, DataType::FP32, std::nullopt,
                                     ir::TileView(std::vector<int64_t>{31, 128}, {}, nullptr));
  const auto* column_info = backend.GetOpInfo("tile.col_expand_add");
  assert(column_info && column_info->validate_func);
  const auto message = ExpectValueError([&] { (*column_info->validate_func)(column, narrowed); });
  assert(message.find("requires matching valid shapes") != std::string::npos);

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
  // The packed FP4 encoder clears its output before loading the BF16 input.
  assert(cast_aliases(DataType::BF16, DataType::FP4E1M2X2) == std::vector<size_t>{0});
  assert(cast_aliases(DataType::BF16, DataType::FP4E2M1X2) == std::vector<size_t>{0});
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
    TestAuditedPointwiseSupport(*backend, is_910);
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

const char* SupportName(b::OpSupportStatus status) {
  switch (status) {
    case b::OpSupportStatus::Supported:
      return "supported";
    case b::OpSupportStatus::Unsupported:
      return "unsupported";
    case b::OpSupportStatus::Unknown:
      return "unknown";
  }
  assert(false);
}

void AuditTileRegistrations(bool report) {
  using Status = b::OpSupportStatus;
  // Test current exceptions to direct Tile emission. A removed registration
  // must be reviewed with the pass or target restriction that explains it.
  const std::set<std::string> earlier{"tile.aic_gather",       "tile.aiv_shard", "tile.batch_matmul",
                                      "tile.batch_matmul_acc", "tile.cos",       "tile.scatter_update",
                                      "tile.select",           "tile.sin"};
  const std::set<std::string> a5_only{"tile.bind_reserved_mat",
                                      "tile.bind_scale_addr",
                                      "tile.extract_into",
                                      "tile.gemv_mx",
                                      "tile.gemv_mx_acc",
                                      "tile.gemv_mx_bias",
                                      "tile.mark_remote_written",
                                      "tile.matmul_mx",
                                      "tile.matmul_mx_acc",
                                      "tile.matmul_mx_bias",
                                      "tile.quant",
                                      "tile.tget_scale_addr",
                                      "tile.tmov_x2zz",
                                      "tile.tpush_to_aiv_direct",
                                      "tile.tquant_mx_raw"};
  const std::set<std::string> internal{"tile.assign",  "tile.move_fp", "tile.partadd", "tile.partmax",
                                       "tile.partmin", "tile.print",   "tile.selc",    "tile.store_fp"};
  const auto names = ir::OpRegistry::GetInstance().GetPublicOpNames();
  if (report) std::cout << "target,op,visibility,registered,name_support,disposition\n";
  for (const auto* backend : b::GetBuiltInBackends()) {
    const bool a5 = backend == &b::Backend950::Instance();
    const auto backend_names = backend->GetRegisteredOpNames();
    std::set<std::string> members(backend_names.begin(), backend_names.end());
    auto pending = earlier;
    pending.insert(a5_only.begin(), a5_only.end());
    pending.insert({"tile.expands", "tile.tquant_mx"});
    const auto write = [&](const auto& name, const char* visibility, bool registered, Status status,
                           const char* reason) {
      if (report) {
        std::cout << backend->GetTypeName() << ',' << name << ',' << visibility << ',' << registered << ','
                  << SupportName(status) << ',' << reason << '\n';
      }
    };
    for (const auto& name : names) {
      if (name.rfind("tile.", 0) != 0) continue;
      const bool registered = members.erase(name) != 0;
      pending.erase(name);
      const bool mx = name == ir::OpRegistry::GetInstance().GetOp("tile.tquant_mx")->name_;
      const bool expands = name == ir::OpRegistry::GetInstance().GetOp("tile.expands")->name_;
      const bool lowered = earlier.count(name) != 0;
      const bool a5_op = a5_only.count(name) != 0;
      const bool expected = !lowered && !mx && !expands && (a5 || !a5_op);
      const auto support = backend->CheckOpSupport(name).status;
      const auto expected_support =
          expected || lowered || (mx && a5) ? Status::Supported : Status::Unsupported;
      if (registered != expected || support != expected_support) {
        std::cerr << "Review Tile registration/support change on " << backend->GetTypeName() << " for "
                  << name << '\n';
        assert(false);
      }
      const char* reason = registered ? "direct registration"
                           : lowered  ? "lowered before emission"
                           : mx       ? "MX legalization requires Ascend950"
                           : expands  ? "no target implementation"
                                      : "Ascend950-only implementation";
      write(name, "public", registered, support, reason);
    }
    assert(pending.empty() && "Stale public Tile registration exception");
    std::set<std::string> actual_internal;
    for (const auto& name : members) {
      if (name.rfind("tile.", 0) != 0) continue;
      actual_internal.insert(name);
      write(name, "backend-only", true, backend->CheckOpSupport(name).status, "internal emitter");
    }
    assert(actual_internal == internal && "Review changes to backend-only Tile registrations");
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--coverage") {
      AuditTileRegistrations(true);
      return 0;
    }
    AuditTileRegistrations(false);
    TestBuiltInBackends();
    TestExtensionRegistration();
    TestVecNzGeometry();
    TestVecNzCapabilityGuards();
    TestA5LayoutPricing();
    TestConfiguredHelperEligibility();
    TestA5EqualShapeWriterTypeSupport();
    TestA5MatrixExtremaRegistration();
    TestMatrixArithmeticWithoutColumnFusion();
    TestPointwiseOffersPriceOrderedInputs();
    TestCheckedOperationFields();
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
