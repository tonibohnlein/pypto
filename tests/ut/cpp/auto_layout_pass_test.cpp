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
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "pypto/backend/ascend/ascend_layout_spec.h"
#include "pypto/backend/ascend/vec_to_mat_boundary.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/backend/common/operation_cost.h"
#include "pypto/backend/common/vec_to_mat_handoff.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/auto_layout/extractor.h"
#include "pypto/ir/transforms/auto_layout/solver.h"
#include "pypto/ir/transforms/auto_layout/writer.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/reserve_buffer_utils.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/auto_layout/input_use.h"
#include "src/ir/transforms/auto_layout/nz_register_producer.h"
#include "src/ir/transforms/auto_layout/operation_prices.h"
#include "src/ir/transforms/auto_layout/vec_to_mat_cost.h"
#include "src/ir/transforms/utils/vec_fifo_source_facts.h"

namespace ir = pypto::ir;
namespace al = ir::auto_layout;
namespace backend = pypto::backend;
using pypto::DataType;

namespace {

backend::OperationPriceAttempt SyntheticOperationPrice(double cycles, std::optional<double> issue = {}) {
  return {backend::OperationCostMiss::None,
          backend::OperationCycleEstimate{cycles,
                                          issue,
                                          {backend::OperationCostSource::Override,
                                           backend::OperationCostScope::Component, "test", "1", "test"}}};
}

void TestOperationCostRegistry() {
  using Family = backend::OperationCostFamily;
  using Miss = backend::OperationCostMiss;
  using Recipe = backend::OperationCostRecipe;
  using Registry = backend::OperationCostRegistry;
  int exact_calls = 0;
  int family_calls = 0;
  const auto exact = [&](const backend::OperationCostQuery& query) -> backend::OperationPriceAttempt {
    ++exact_calls;
    if (query.opcode == "pto.tadd") return SyntheticOperationPrice(137);
    return {Miss::ProfileMismatch, std::nullopt};
  };
  const auto family = [&](const backend::OperationCostQuery&) {
    ++family_calls;
    return SyntheticOperationPrice(150);
  };
  const auto free = [](const backend::OperationCostQuery&) { return SyntheticOperationPrice(0); };
  const Registry registry({{"pto.tadd", exact}, {"pto.texp", exact}, {"pto.tcvt", free}},
                          {{Family::Pointwise, family}, {Family::View, free}});
  backend::OperationCostQuery query;
  query.opcode = "pto.tadd";
  assert(registry.TryPrice(query).estimate->cycles == 137);
  query.opcode = "pto.texp";
  assert(registry.TryPrice(query).estimate->cycles == 150);
  assert(exact_calls == 2 && family_calls == 1);
  query.family = Family::Cast;
  query.opcode = "pto.tcvt";
  assert(registry.TryPrice(query).miss == Miss::InvalidEstimate);
  query.lowering_known = false;
  assert(registry.TryPrice(query).miss == Miss::UnknownLowering);
  query.lowering_known = true;
  query.opcode = "tile.transpose_view";
  query.family = Family::View;
  query.recipe = Recipe::MetadataView;
  assert(registry.TryPrice(query).estimate->cycles == 0.0);
  try {
    const Registry duplicate({{"pto.tadd", exact}, {"pto.tadd", exact}}, {});
    assert(false && "duplicate opcode registration accepted");
  } catch (const pypto::Error&) {
  }
}

void TestPtoIsaOperationCostControls() {
  using Family = backend::OperationCostFamily;
  using Miss = backend::OperationCostMiss;
  const auto* a5 = backend::GetBackendInstance(backend::BackendType::Ascend950);
  const auto* a2a3 = backend::GetBackendInstance(backend::BackendType::Ascend910);
  const auto& a5_costs = a5->RequireExtension<backend::OperationCostRegistry>();
  const auto& a2a3_costs = a2a3->RequireExtension<backend::OperationCostRegistry>();
  const auto dense = [](DataType dtype, int64_t rows, int64_t cols) {
    backend::OperationCostOperand operand;
    operand.dtype = dtype;
    operand.space = ir::MemorySpace::Vec;
    operand.physical_extents = std::vector<int64_t>{rows, cols};
    operand.valid_extents = operand.physical_extents;
    operand.strides_in_elements = std::vector<int64_t>{cols, 1};
    operand.offset_in_elements = 0;
    return operand;
  };
  backend::OperationCostQuery query;
  query.target_arch = a5->GetTargetName();
  query.family = Family::Broadcast;
  query.opcode = "pto.tcolexpandmul";
  query.row_loop = true;
  query.broadcast_axis = backend::OperationCostBroadcastAxis::Rows;
  // Equal element counts reach different numbers of physical row-loop iterations.
  for (const auto& [rows, cols, expected] : {std::tuple{16, 64, 114.0}, std::tuple{32, 32, 210.0}}) {
    query.inputs = {dense(DataType::FP32, rows, cols), dense(DataType::FP32, 1, cols)};
    query.outputs = {query.inputs.front()};
    assert(a5_costs.TryPrice(query).estimate->cycles == expected);
  }
  query.inputs = {dense(DataType::FP16, 128, 128), dense(DataType::FP16, 1, 128)};
  query.outputs = {query.inputs.front()};
  assert(a5_costs.TryPrice(query).miss == Miss::ProfileMismatch);  // The wy_fast native VF is 2-D.

  query.family = Family::Cast;
  query.opcode = "pto.tcvt";
  query.rounding = backend::OperationCostRounding::Rint;
  query.saturation = ir::SaturationMode::kOn;
  query.inputs = {dense(DataType::FP32, 32, 128)};
  query.outputs = {dense(DataType::BF16, 32, 128)};
  assert(a5_costs.TryPrice(query).estimate->cycles == 161.0);
  query.saturation = ir::SaturationMode::kOff;
  assert(a5_costs.TryPrice(query).miss == Miss::ProfileMismatch);  // MTP uses this mode.
  query.saturation = ir::SaturationMode::kOn;
  query.rounding = backend::OperationCostRounding::None;
  assert(a5_costs.TryPrice(query).miss == Miss::ProfileMismatch);
  query.inputs = {dense(DataType::FP16, 8, 64)};
  query.outputs = {dense(DataType::FP32, 8, 64)};
  assert(a5_costs.TryPrice(query).estimate.has_value());
  query.inputs = {dense(DataType::FP16, 7, 64)};
  query.outputs = {dense(DataType::FP32, 7, 64)};
  assert(a5_costs.TryPrice(query).miss == Miss::ProfileMismatch);
  query.inputs = {dense(DataType::BF16, 1, 3008)};
  query.outputs = {dense(DataType::FP32, 1, 3008)};
  query.row_loop = false;
  query.rounding = backend::OperationCostRounding::Rint;
  assert(a5_costs.TryPrice(query).miss == Miss::InvalidEstimate);

  query.family = Family::Transpose;
  query.opcode = "pto.ttrans";
  query.inputs = {dense(DataType::FP32, 16, 64)};
  query.outputs = {dense(DataType::FP32, 64, 16)};
  assert(a5_costs.TryPrice(query).estimate->cycles == 576.0);
  std::swap(query.inputs, query.outputs);
  assert(a5_costs.TryPrice(query).miss == Miss::ProfileMismatch);
  std::swap(query.inputs, query.outputs);
  query.inputs.front().strides_in_elements = std::vector<int64_t>{72, 1};
  assert(a5_costs.TryPrice(query).miss == Miss::ProfileMismatch);

  query.family = Family::Pointwise;
  query.opcode = "pto.tadd";
  query.row_loop = true;
  query.inputs = {dense(DataType::FP32, 16, 64), dense(DataType::FP32, 16, 64)};
  query.outputs = {query.inputs.front()};
  assert(a5_costs.TryPrice(query).estimate->cycles == 120.0);
  query.opcode = "pto.texp";
  query.inputs.pop_back();
  assert(a5_costs.TryPrice(query).estimate->cycles == 131.0);
  query.target_arch = a2a3->GetTargetName();
  assert(a2a3_costs.TryPrice(query).estimate->cycles == 62.0);
  query.inputs.push_back(query.inputs.front());
  query.opcode = "pto.tmul";
  assert(a2a3_costs.TryPrice(query).estimate->cycles == 58.0);
  query.opcode = "pto.tadd";
  assert(a2a3_costs.TryPrice(query).miss == Miss::ProfileMismatch);
}

void TestInputUseConstraints() {
  const auto row = al::LayoutSpec::RowMajorFlat();
  const auto col = al::LayoutSpec::ColMajorFlat();
  const auto nz = al::LayoutSpec::FractalNZ();
  al::OperatorConfig config;
  config.input_layouts = {row, row};
  config.local_vec_load_layout = col;
  config.required_source_input = 1;
  al::detail::InputUseSetter uses(config);

  const auto must_reject = [&](size_t slot, const al::detail::InputUse& use, std::string_view diagnostic) {
    const auto original = config;
    try {
      uses.Set(slot, use);
      assert(false && "invalid input use accepted");
    } catch (const pypto::InternalError& error) {
      assert(std::string_view(error.what()).find(diagnostic) != std::string_view::npos);
      assert(config == original);
    }
  };

  uses.Set(1, {row, config.RequiredSourceLayout(), std::nullopt});
  assert(config.required_source_input == 1 && !config.required_source_layout);
  must_reject(0, {row, col, std::nullopt}, "second source slot");
  must_reject(0, {row, std::nullopt, row}, "Invalid private adapter layout");
  must_reject(2, {row, std::nullopt, std::nullopt}, "Invalid input layout slot");

  // Once the demand changes, retain the original implicit source explicitly.
  uses.Set(1, {col, config.RequiredSourceLayout(), row});
  uses.Set(0, {row, std::nullopt, nz});
  assert(config.required_source_input == 1 && config.required_source_layout == row);
  assert(config.local_vec_load_layout == col);
  const std::vector<std::pair<size_t, al::LayoutSpec>> adapters{{1, row}, {0, nz}};
  assert(config.local_vec_conversions == adapters);
  must_reject(0, {row, std::nullopt, col}, "already has a private adapter");

  // An explicitly constrained use keeps its raw field even when demand equals it.
  al::OperatorConfig explicit_source;
  explicit_source.input_layouts = {row};
  explicit_source.required_source_input = 0;
  explicit_source.required_source_layout = row;
  al::detail::InputUseSetter(explicit_source)
      .Set(0, {row, explicit_source.RequiredSourceLayout(), std::nullopt});
  assert(explicit_source.required_source_layout == row);
}

void TestPricedCoreWithPrivateAdapters() {
  const auto span = ir::Span::unknown();
  const std::vector<int64_t> dims{16, 64};
  ir::TileView column;
  column.blayout = ir::TileLayout::col_major;
  const auto type =
      std::make_shared<ir::TileType>(dims, DataType::FP32, std::nullopt, column, ir::MemorySpace::Vec);
  const auto lhs = std::make_shared<ir::Var>("lhs", type, span);
  const auto rhs = std::make_shared<ir::Var>("rhs", type, span);
  const auto patch = std::make_shared<ir::Var>("patch", type, span);
  const auto zero = ir::MakeIndexConst(0, span);
  const auto offsets = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{zero, zero}, span);
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto write = [&](const ir::VarPtr& dst) {
    return std::make_shared<ir::EvalStmt>(registry.Create("tile.assemble", {dst, patch, offsets}, {}, span),
                                          span);
  };
  const auto add = registry.Create("tile.add", {lhs, rhs}, {}, span);
  const auto output = std::make_shared<ir::Var>("sum", add->GetType(), span);
  const auto kernel = std::make_shared<ir::Function>(
      "price", std::vector<ir::VarPtr>{lhs, rhs, patch},
      std::vector<ir::ParamDirection>{ir::ParamDirection::InOut, ir::ParamDirection::InOut,
                                      ir::ParamDirection::In},
      std::vector<ir::TypePtr>{},
      std::make_shared<ir::SeqStmts>(
          std::vector<ir::StmtPtr>{write(lhs), write(rhs),
                                   std::make_shared<ir::AssignStmt>(output, add, span)},
          span),
      span, ir::FunctionType::InCore);
  const auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "price", span);
  al::LayoutCostModel model;
  model.SetBackend(*backend::GetBackendInstance(backend::BackendType::Ascend950));
  model.expected_uses = 3;
  auto baseline = al::ExtractLayoutInstance(program, model);
  int calls = 0;
  model.operation_cost_override = std::make_shared<const backend::OperationCostRegistry>(
      std::vector<backend::OperationCostRegistry::OpcodeRegistration>{
          {"pto.tadd",
           [&](const backend::OperationCostQuery& query) {
             ++calls;
             assert(query.target_arch == "a5" && query.invocations == 3);
             assert(query.inputs.size() == 2 && query.outputs.size() == 1);
             for (const auto& input : query.inputs) assert(input.blayout == ir::TileLayout::row_major);
             return SyntheticOperationPrice(25.0, 4.0);
           }}},
      std::vector<backend::OperationCostRegistry::FamilyRegistration>{});
  model.use_comparable_operation_costs = true;
  const auto priced = al::ExtractLayoutInstance(program, model);
  const auto& legacy = baseline.operations.back().configs.front();
  const auto& active = priced.operations.back().configs.front();
  assert(calls == 1);
  assert(active.local_vec_conversions.size() == 2);
  assert(active == legacy);
  const auto& diagnostics = priced.operation_cost_diagnostics;
  const auto core = std::find_if(diagnostics.begin(), diagnostics.end(), [&](const auto& record) {
    return record.key == active.op_id && record.query.owner == backend::OperationCostOwner::Core;
  });
  assert(core != diagnostics.end() && core->attempt.estimate->cycles == 25.0);
  assert(core->legacy_cycles == 8.0 && core->active_cycles == 8.0);
  assert(std::count_if(priced.operation_cost_diagnostics.begin(), priced.operation_cost_diagnostics.end(),
                       [&](const auto& record) {
                         return record.key == active.op_id &&
                                record.query.owner == backend::OperationCostOwner::PrivateInput;
                       }) == 2);
}

void TestUncertainNativeGeometry(bool software_pipeline) {
  const auto span = ir::Span::unknown();
  const auto type = std::make_shared<ir::TileType>(std::vector<int64_t>{16, 64}, DataType::FP32, std::nullopt,
                                                   std::nullopt, ir::MemorySpace::Vec);
  const auto input = std::make_shared<ir::Var>("input", type, span);
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto exp = registry.Create("tile.exp", {input}, {}, span);
  const auto output = std::make_shared<ir::Var>("result", exp->GetType(), span);
  const auto run_exp = std::make_shared<ir::AssignStmt>(output, exp, span);
  std::vector<ir::StmtPtr> stmts;
  const auto idx = [&](int64_t n) { return ir::MakeIndexConst(n, span); };
  if (software_pipeline) {
    const auto induction = std::make_shared<ir::Var>("i", idx(0)->GetType(), span);
    const auto body = std::make_shared<ir::ControlFlowBody>(std::vector<ir::StmtPtr>{run_exp},
                                                            std::vector<ir::ExprPtr>{}, span);
    stmts.push_back(std::make_shared<ir::ForStmt>(
        induction, idx(0), idx(4), idx(1), std::vector<ir::IterArgPtr>{}, body, std::vector<ir::VarPtr>{},
        span, ir::ForKind::Pipeline,
        std::vector<std::pair<std::string, std::any>>{{ir::kPipelineStagesAttr, 2}}));
  } else {
    // Narrow the live descriptor through an SSA alias. Reading the original
    // variable still prints a full TileType before PTO lowering.
    const auto alias = std::make_shared<ir::Var>("alias", type, span);
    const auto narrow = registry.Create("tile.set_validshape", {alias, idx(16), idx(32)}, {}, span);
    const auto narrowed = std::make_shared<ir::Var>("narrowed", narrow->GetType(), span);
    stmts = {std::make_shared<ir::AssignStmt>(alias, input, span),
             std::make_shared<ir::AssignStmt>(narrowed, narrow, span), run_exp};
  }
  const auto kernel = std::make_shared<ir::Function>(
      "proof", std::vector<ir::VarPtr>{input}, std::vector<ir::ParamDirection>{ir::ParamDirection::In},
      std::vector<ir::TypePtr>{}, std::make_shared<ir::SeqStmts>(stmts, span), span,
      ir::FunctionType::InCore);
  const auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "proof", span);
  al::LayoutCostModel model;
  model.SetBackend(*backend::GetBackendInstance(backend::BackendType::Ascend950));
  model.record_operation_costs = true;
  const auto priced = al::ExtractLayoutInstance(program, model);
  const auto exp_cost =
      std::find_if(priced.operation_cost_diagnostics.begin(), priced.operation_cost_diagnostics.end(),
                   [](const auto& record) { return record.query.opcode == "pto.texp"; });
  assert(exp_cost != priced.operation_cost_diagnostics.end());
  assert(exp_cost->attempt.miss == backend::OperationCostMiss::UnknownLowering);
  assert(!exp_cost->query.row_loop && exp_cost->legacy_cycles == exp_cost->active_cycles);
  assert(priced.values.at("input").has_mutated_vec_validity != software_pipeline);
  if (!software_pipeline) assert(!exp_cost->query.inputs.front().valid_extents);
}

void TestShadowOperationCosts() {
  enum class Evidence {
    Comparable,
    Partial,
    DifferentBasis,
    DifferentScope,
    InvalidIssue,
    InheritedIssue,
    Fused
  };
  const auto span = ir::Span::unknown();
  const auto row = al::LayoutSpec::RowMajorFlat();
  const auto nz = al::LayoutSpec::FractalNZ();
  const std::vector<int64_t> dims{32, 64};
  const auto type =
      std::make_shared<ir::TileType>(dims, DataType::FP32, std::nullopt, std::nullopt, ir::MemorySpace::Vec);
  const auto src = std::make_shared<ir::Var>("src", type, span);
  const auto exp = ir::OpRegistry::GetInstance().Create("tile.exp", {src}, {}, span);
  al::LayoutProblemInstance instance;
  instance.cost_model.use_comparable_operation_costs = true;
  size_t calls = 0;
  Evidence evidence = Evidence::Comparable;
  instance.cost_model.operation_cost_override = std::make_shared<const backend::OperationCostRegistry>(
      std::vector<backend::OperationCostRegistry::OpcodeRegistration>{
          {"pto.texp",
           [&](const backend::OperationCostQuery& query) -> backend::OperationPriceAttempt {
             ++calls;
             if (query.outputs.front().slayout == ir::TileLayout::none_box)
               return SyntheticOperationPrice(100.0, 4.0);
             auto peer = SyntheticOperationPrice(90.0, 4.0);
             switch (evidence) {
               case Evidence::Partial:
                 return {backend::OperationCostMiss::ProfileMismatch, std::nullopt};
               case Evidence::DifferentBasis:
                 peer.estimate->evidence.comparison_basis = "other";
                 break;
               case Evidence::DifferentScope:
                 peer.estimate->evidence.scope = backend::OperationCostScope::WholeRoute;
                 break;
               case Evidence::InvalidIssue:
                 peer.estimate->issue_cycles = 91.0;
                 break;
               case Evidence::InheritedIssue:
                 return SyntheticOperationPrice(7.0);  // The unmeasured issue inherits 8 cycles.
               default:
                 break;
             }
             return peer;
           }}},
      std::vector<backend::OperationCostRegistry::FamilyRegistration>{});
  al::detail::OperationPriceExtraction facts;
  for (const auto* key : {"src", "exp"}) {
    instance.AddValue(al::ValueNode{key, dims, DataType::FP32, ir::MemorySpace::Vec, row, {row, nz}});
    facts.RecordTile(key, type);
  }
  instance.values.at("exp").producer_op_id = "exp";
  instance.operations.push_back(
      {"exp",
       "tile.exp",
       {"src"},
       "exp",
       1,
       {{"exp", "tile.exp", {row}, row, 16.0, ""}, {"exp", "tile.exp", {nz}, nz, 16.0, ""}}});
  facts.RecordCore("exp", exp, {0});
  for (auto& cfg : instance.operations.front().configs) {
    cfg.issue_cycles = 8.0;
  }
  for (const auto test :
       {Evidence::Comparable, Evidence::Partial, Evidence::DifferentBasis, Evidence::DifferentScope,
        Evidence::InvalidIssue, Evidence::InheritedIssue, Evidence::Fused}) {
    evidence = test;
    calls = 0;
    auto priced = instance;
    if (test == Evidence::Fused) {
      // A direct-register consumer executes the producer as part of its
      // route. Matched standalone evidence cannot replace one side of it.
      priced.AddValue({"mat", dims, DataType::FP32, ir::MemorySpace::Mat, nz, {nz}});
      al::OperatorConfig handoff{"handoff", "tile.move", {nz}, nz, 20.0, ""};
      handoff.vec_to_mat_source = 0;
      handoff.direct_nz_write = al::NzWritePitch::Plain;
      priced.operations.push_back({"handoff", "tile.move", {"exp"}, "mat", 1, {handoff}});
    }
    facts.Freeze(priced);
    assert(calls == 2);
    const auto& configs = priced.operations.front().configs;
    assert(configs == instance.operations.front().configs);
    assert(priced.operation_cost_diagnostics[0].attempt.estimate->cycles == 100.0);
    const auto miss = test == Evidence::Partial        ? backend::OperationCostMiss::ProfileMismatch
                      : test == Evidence::InvalidIssue ? backend::OperationCostMiss::InvalidEstimate
                                                       : backend::OperationCostMiss::None;
    assert(priced.operation_cost_diagnostics[1].attempt.miss == miss);
  }
}

void TestDistinctRowExpandAddBases() {
  const auto span = ir::Span::unknown();
  const auto row = al::LayoutSpec::RowMajorFlat();
  const auto col = al::LayoutSpec::ColMajorFlat();
  const auto expanded = al::LayoutSpec::RowBcastFlat();
  const std::vector<int64_t> matrix_dims{64, 128};
  const std::vector<int64_t> carrier_dims{64, 1};
  ir::TileView column_view;
  column_view.blayout = ir::TileLayout::col_major;
  const auto matrix_type = std::make_shared<ir::TileType>(matrix_dims, DataType::FP32, std::nullopt,
                                                          std::nullopt, ir::MemorySpace::Vec);
  const auto carrier_type = std::make_shared<ir::TileType>(carrier_dims, DataType::FP32, std::nullopt,
                                                           column_view, ir::MemorySpace::Vec);
  const auto matrix = std::make_shared<ir::Var>("matrix", matrix_type, span);
  const auto carrier = std::make_shared<ir::Var>("carrier", carrier_type, span);
  const auto call = ir::OpRegistry::GetInstance().Create("tile.row_expand_add", {matrix, carrier}, {}, span);
  al::LayoutProblemInstance instance;
  instance.cost_model.use_comparable_operation_costs = true;
  instance.cost_model.vec_row_expand_issue_cycles = 0;
  instance.cost_model.vec_vbrcb_fixed_cycles = 3;
  instance.cost_model.vec_vbrcb_cycles_per_row = 0;
  instance.cost_model.vec_elements_per_cycle = 128;
  instance.AddValue({"matrix", matrix_dims, DataType::FP32, ir::MemorySpace::Vec, row, {row}});
  instance.AddValue({"carrier", carrier_dims, DataType::FP32, ir::MemorySpace::Vec, col, {col, expanded}});
  instance.AddValue({"add", matrix_dims, DataType::FP32, ir::MemorySpace::Vec, row, {row}});
  al::detail::OperationPriceExtraction facts;
  facts.RecordTile("matrix", matrix_type);
  facts.RecordTile("carrier", carrier_type);
  facts.RecordTile("add", matrix_type);
  facts.RecordCore("add", call, {0, 1});

  // The reported core excludes the seven-cycle private adapter.
  al::OperatorConfig compact{"add", "tile.row_expand_add", {row, col}, row, 64.0, ""};
  auto preexpanded = compact;
  preexpanded.op_cost_cycles = 55.0;
  preexpanded.local_vec_conversions.emplace_back(1, expanded);
  instance.operations.push_back(
      {"add", "tile.row_expand_add", {"matrix", "carrier"}, "add", 1, {compact, preexpanded}});

  bool miss_expanded = false;
  instance.cost_model.operation_cost_override = std::make_shared<const backend::OperationCostRegistry>(
      std::vector<backend::OperationCostRegistry::OpcodeRegistration>{
          {"pto.trowexpandadd",
           [&](const backend::OperationCostQuery& query) -> backend::OperationPriceAttempt {
             const bool uses_expanded = query.inputs.at(1).blayout == ir::TileLayout::row_major;
             if (uses_expanded && miss_expanded) return {backend::OperationCostMiss::ProfileMismatch, {}};
             return SyntheticOperationPrice(uses_expanded ? 40.0 : 64.0);
           }}},
      std::vector<backend::OperationCostRegistry::FamilyRegistration>{});
  const auto check = [&](std::vector<al::OperatorConfig> configs) {
    auto priced = instance;
    priced.operations.front().configs = std::move(configs);
    facts.Freeze(priced);
    for (const auto& cfg : priced.operations.front().configs) {
      const bool uses_expanded = cfg.ExecutionInputLayout(1) == expanded;
      assert(cfg.op_cost_cycles == (uses_expanded ? 55.0 : 64.0));
    }
    for (const auto& diagnostic : priced.operation_cost_diagnostics) {
      if (diagnostic.query.owner != backend::OperationCostOwner::Core) continue;
      const auto& cfg = priced.operations.front().configs.at(*diagnostic.config_index);
      assert(diagnostic.legacy_cycles == (cfg.ExecutionInputLayout(1) == expanded ? 48.0 : 64.0));
    }
  };
  check({compact, preexpanded});
  check({preexpanded, compact});
  check({preexpanded});
  miss_expanded = true;
  check({compact, preexpanded});
}

void TestSanitizedRowExpandAddPrice() {
  const auto span = ir::Span::unknown();
  const auto make_tile = [&](const std::string& name, int64_t columns) {
    const auto type = std::make_shared<ir::TileType>(std::vector<int64_t>{4, columns}, DataType::FP32,
                                                     std::nullopt, std::nullopt, ir::MemorySpace::Vec);
    return std::make_shared<ir::Var>(name, type, span);
  };
  const auto matrix = make_tile("matrix", 128);
  // An authored packed carrier is legal for the native instruction. It is
  // only four rows tall, so its Vec descriptor cannot become column-major.
  const auto carrier = make_tile("carrier", 8);
  const auto call = ir::OpRegistry::GetInstance().Create("tile.row_expand_add", {matrix, carrier}, {}, span);
  const auto result = std::make_shared<ir::Var>("sum", call->GetType(), span);
  const auto kernel = std::make_shared<ir::Function>(
      "sanitized_add", std::vector<ir::VarPtr>{matrix, carrier},
      std::vector<ir::ParamDirection>{ir::ParamDirection::In, ir::ParamDirection::In},
      std::vector<ir::TypePtr>{result->GetType()},
      std::make_shared<ir::SeqStmts>(
          std::vector<ir::StmtPtr>{std::make_shared<ir::AssignStmt>(result, call, span),
                                   std::make_shared<ir::ReturnStmt>(std::vector<ir::ExprPtr>{result}, span)},
          span),
      span, ir::FunctionType::AIV);
  const auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "sanitized_add", span);
  al::LayoutCostModel model;
  model.SetBackend(*backend::GetBackendInstance(backend::BackendType::Ascend950));
  model.vec_elements_per_cycle = 128;
  model.use_comparable_operation_costs = true;
  model.operation_cost_override = std::make_shared<const backend::OperationCostRegistry>(
      std::vector<backend::OperationCostRegistry::OpcodeRegistration>{
          {"pto.trowexpandadd",
           [](const backend::OperationCostQuery&) { return SyntheticOperationPrice(1.0); }}},
      std::vector<backend::OperationCostRegistry::FamilyRegistration>{});
  const auto instance = al::ExtractLayoutInstance(program, model);
  assert(instance.operations.size() == 1);
  const auto& configs = instance.operations.front().configs;
  assert(configs.size() == 1);
  assert(configs.front().notes == "Sanitized baseline (tile.row_expand_add)");
  assert(configs.front().ExecutionInputLayout(1) == al::LayoutSpec::RowMajorFlat());
  assert(configs.front().op_cost_cycles == 4.0);
  assert(std::none_of(
      instance.operation_cost_diagnostics.begin(), instance.operation_cost_diagnostics.end(),
      [](const auto& record) { return record.query.owner == backend::OperationCostOwner::Core; }));
}

void TestRowExpandAddSharedCrossover(size_t readers) {
  const auto span = ir::Span::unknown();
  const std::vector<int64_t> dims{64, 128};
  const auto type =
      std::make_shared<ir::TileType>(dims, DataType::FP32, std::nullopt, std::nullopt, ir::MemorySpace::Vec);
  const auto matrix = std::make_shared<ir::Var>("matrix", type, span);
  const auto scratch = std::make_shared<ir::Var>("scratch", type, span);
  const auto& registry = ir::OpRegistry::GetInstance();
  std::vector<ir::StmtPtr> body;
  const auto bind = [&](const std::string& name, const ir::CallPtr& call) {
    const auto var = std::make_shared<ir::Var>(name, call->GetType(), span);
    body.push_back(std::make_shared<ir::AssignStmt>(var, call, span));
    return var;
  };
  const auto carrier = bind("row_max", registry.Create("tile.row_max", {matrix, scratch}, {}, span));
  std::vector<ir::ExprPtr> results;
  std::vector<ir::TypePtr> result_types;
  for (size_t i = 0; i < readers; ++i) {
    const auto result = bind("add" + std::to_string(i),
                             registry.Create("tile.row_expand_add", {matrix, carrier, scratch}, {}, span));
    results.push_back(result);
    result_types.push_back(result->GetType());
  }
  body.push_back(std::make_shared<ir::ReturnStmt>(std::move(results), span));
  const auto function = std::make_shared<ir::Function>(
      "row_expand", std::vector<ir::VarPtr>{matrix, scratch},
      std::vector<ir::ParamDirection>{ir::ParamDirection::In, ir::ParamDirection::In}, result_types,
      std::make_shared<ir::SeqStmts>(body, span), span, ir::FunctionType::AIV);
  const auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{function}, "row_expand", span);
  al::LayoutCostModel model;
  model.SetBackend(*backend::GetBackendInstance(backend::BackendType::Ascend950));
  model.vec_elements_per_cycle = 128;
  model.vec_row_expand_issue_cycles = 8;
  const auto base = al::ExtractLayoutInstance(program, model);
  for (const auto& op : base.operations) {
    if (op.op_name != registry.GetOp("tile.row_expand_add")->name_) continue;
    assert(op.configs.size() == 2);
    for (const auto& cfg : op.configs) assert(cfg.op_cost_cycles == 64.0);
  }
  model.operation_cost_override = std::make_shared<const backend::OperationCostRegistry>(
      std::vector<backend::OperationCostRegistry::OpcodeRegistration>{
          {"pto.trowexpandadd",
           [](const backend::OperationCostQuery& query) {
             assert(query.inputs.size() == 2);  // Workspace is not a runtime operand of the priced core.
             return SyntheticOperationPrice(query.inputs.at(1).blayout == ir::TileLayout::col_major ? 20.0
                                                                                                    : 12.0);
           }}},
      std::vector<backend::OperationCostRegistry::FamilyRegistration>{});
  model.use_comparable_operation_costs = true;
  al::LayoutWritebackBindings bindings;
  auto problem = al::ExtractLayoutInstance(program, model, {}, {}, &bindings);
  for (size_t i = 0; i < problem.operations.size(); ++i) {
    auto& op = problem.operations[i];
    assert(op.configs == base.operations[i].configs);
    if (op.op_name != "tile.row_expand_add") continue;
    for (auto& config : op.configs) {
      config.op_cost_cycles = config.ExecutionInputLayout(1) == al::LayoutSpec::ColMajorFlat() ? 20.0 : 12.0;
    }
  }
  const auto& carrier_value = problem.values.at(problem.operations.back().inputs[1]);
  problem.custom_conversion_costs[carrier_value.name]
                                 [{al::LayoutSpec::ColMajorFlat(), al::LayoutSpec::RowBcastFlat()}] = 12;
  const auto solved = al::SolveTreewidthDP(problem);
  const auto wanted = readers == 1 ? al::LayoutSpec::ColMajorFlat() : al::LayoutSpec::RowBcastFlat();
  assert(std::count_if(problem.operations.begin(), problem.operations.end(), [&](const auto& op) {
           return op.op_name == registry.GetOp("tile.row_expand_add")->name_ &&
                  solved.Assignment().op_configs.at(op.op_id).ExecutionInputLayout(1) == wanted;
         }) == static_cast<ptrdiff_t>(readers));
  assert(solved.conversions.size() == readers - 1);
  if (readers == 2) {
    assert(solved.conversions.front().consumer_op_ids.size() == 2);
    assert(solved.conversions.front().cost_cycles == 12.0);
  }
  const auto rewritten =
      al::detail::ApplySolvedLayout(problem, std::move(bindings), solved.WritebackAssignment());
  struct ExpansionSites : ir::IRVisitor {
    ir::VarPtr expanded;
    std::vector<ir::ExprPtr> carriers;
    void VisitStmt_(const ir::AssignStmtPtr& stmt) override {
      const auto call = ir::As<ir::Call>(stmt->value_);
      if (ir::IsOp(call, "tile.row_expand")) {
        assert(!expanded);
        expanded = stmt->var_;
      }
      if (ir::IsOp(call, "tile.row_expand_add")) carriers.push_back(call->args_.at(1));
      IRVisitor::VisitStmt_(stmt);
    }
  } sites;
  sites.VisitProgram(rewritten);
  assert(sites.carriers.size() == readers);
  assert(static_cast<bool>(sites.expanded) == (readers == 2));
  if (sites.expanded) {
    for (const auto& source : sites.carriers) assert(source == sites.expanded);
  }
}

void TestAnalyticalVectorSpecialCases() {
  const auto span = ir::Span::unknown();
  const auto type = std::make_shared<ir::TileType>(std::vector<int64_t>{64, 128}, DataType::FP32,
                                                   std::nullopt, std::nullopt, ir::MemorySpace::Vec);
  const auto matrix = std::make_shared<ir::Var>("matrix", type, span);
  const auto scratch = std::make_shared<ir::Var>("scratch", type, span);
  const auto& registry = ir::OpRegistry::GetInstance();
  std::vector<ir::StmtPtr> body;
  const auto bind = [&](const std::string& name, const ir::CallPtr& call) {
    auto var = std::make_shared<ir::Var>(name, call->GetType(), span);
    body.push_back(std::make_shared<ir::AssignStmt>(var, call, span));
    return var;
  };
  const auto carrier = bind("maximum", registry.Create("tile.row_max", {matrix, scratch}, {}, span));
  const auto product = bind("scaled", registry.Create("tile.row_expand_mul", {matrix, carrier}, {}, span));
  const auto shape = std::make_shared<ir::MakeTuple>(
      std::vector<ir::ExprPtr>{ir::MakeIndexConst(32, span), ir::MakeIndexConst(256, span)}, span);
  const auto view = bind("view", registry.Create("tile.reshape", {product, shape}, {}, span));
  body.push_back(std::make_shared<ir::ReturnStmt>(std::vector<ir::ExprPtr>{view}, span));
  const auto kernel = std::make_shared<ir::Function>(
      "vector_analytical", std::vector<ir::VarPtr>{matrix, scratch},
      std::vector<ir::ParamDirection>{ir::ParamDirection::In, ir::ParamDirection::In},
      std::vector<ir::TypePtr>{view->GetType()}, std::make_shared<ir::SeqStmts>(body, span), span,
      ir::FunctionType::AIV);
  const auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "vector_analytical", span);
  for (const auto target : {backend::BackendType::Ascend910, backend::BackendType::Ascend950}) {
    al::LayoutCostModel model;
    model.SetBackend(*backend::GetBackendInstance(target));
    model.vec_elements_per_cycle = 128;
    const auto instance = al::ExtractLayoutInstance(program, model);
    assert(instance.operations.size() == 3);
    assert(instance.operations[0].configs.front().op_cost_cycles == 64.0);
    // The multiply retains its private VBRcB on A2/A3. As a metadata
    // operation, reshape has zero core cycles on either backend.
    const double mul_cycles = target == backend::BackendType::Ascend910 ? 100.0 : 64.0;
    assert(instance.operations[1].configs.front().op_cost_cycles == mul_cycles);
    assert(instance.operations[2].configs.front().op_cost_cycles == 0.0);
  }
}

void TestFactoredVecToMatCosts(size_t readers, double register_cycles, bool tight_capacity = false) {
  constexpr double native_cycles = 32;
  constexpr double copy_cycles = 48;
  constexpr double transfer_cycles = 32;
  constexpr int64_t flat_bytes = 8192;
  constexpr int64_t padding_bytes = 4 * 32;  // One row per FP16 panel.
  const auto flat = al::LayoutSpec::RowMajorFlat();
  const auto mat = al::LayoutSpec::FractalNZ();
  const auto packed = al::LayoutSpec::FractalNZRowPlusOne();
  const std::vector<int64_t> dims{64, 64};
  al::LayoutProblemInstance instance;
  instance.cost_model.SetBackend(*backend::GetBackendInstance(backend::BackendType::Ascend950));
  instance.AddValue({"input", dims, DataType::FP16, ir::MemorySpace::Vec, flat, {flat}});
  instance.AddValue({"scale", {1, 64}, DataType::FP16, ir::MemorySpace::Vec, flat, {flat}});
  instance.AddValue({"product", dims, DataType::FP16, ir::MemorySpace::Vec, flat, {flat, packed}, "mul"});
  auto& product = instance.values.at("product");
  product.vec_to_mat_repack_pitches.Add(ir::CompactMode::row_plus_one);
  product.shared_vec_to_mat_readers = readers > 1 ? readers : 0;
  instance.custom_conversion_costs["product"][{flat, packed}] = copy_cycles;
  instance.operations.push_back(
      {"mul",
       "tile.col_expand_mul",
       {"input", "scale"},
       "product",
       1,
       {{"mul", "tile.col_expand_mul", {flat, flat}, flat, native_cycles, ""},
        {"mul", "tile.col_expand_mul", {flat, flat}, packed, register_cycles, ""}}});

  al::VecMemoryRegion region{};
  region.operation_positions = {0};
  region.copy_positions.emplace("product", 1);
  region.allocation_definitions.emplace("product", 0);
  // Other live tiles die between the producer and the copy site. A later
  // shared copy can fit even if padding the original backing does not.
  region.original_bytes.assign(readers + 2, flat_bytes);
  region.original_bytes[0] = 2 * flat_bytes + padding_bytes;
  const uint64_t direct_peak = region.original_bytes[0] + padding_bytes;
  region.capacity = direct_peak - static_cast<uint64_t>(tight_capacity);
  region.last_uses.emplace("product", readers + 1);
  for (size_t i = 0; i < readers; ++i) {
    const auto id = "move" + std::to_string(i);
    instance.AddValue({id, dims, DataType::FP16, ir::MemorySpace::Mat, mat, {mat}, id});
    al::OperatorConfig shared{id, "tile.move", {packed}, mat, transfer_cycles, ""};
    shared.vec_to_mat_source = 0;
    shared.required_source_input = 0;
    shared.required_source_layout = flat;
    auto private_copy = shared;
    private_copy.input_layouts = {flat};
    private_copy.local_vec_conversions.emplace_back(0, packed);
    private_copy.op_cost_cycles += copy_cycles;
    auto direct = shared;
    direct.required_source_layout = packed;
    direct.direct_nz_write = al::NzWritePitch::RowPlusOne;
    direct.register_padding_begin = 0;
    instance.operations.push_back({id, "tile.move", {"product"}, id, 1, {shared, private_copy, direct}});
    region.operation_positions.push_back(i + 2);
  }
  instance.vec_memory_regions.push_back(std::move(region));

  // Each entry is a complete implementation. On a flat result any subset
  // of readers can copy privately, and the remaining readers share one copy.
  // A packed result requires the direct variant at every reader.
  struct Alternative {
    std::vector<uint16_t> choices;
    double operator_cycles;
    double conversion_cycles;
    bool fits;
  };
  const auto transfers = readers * transfer_cycles;
  std::vector<Alternative> table;
  for (size_t private_readers = 0; private_readers <= readers; ++private_readers) {
    // Let the shared copy die before the private copies execute.
    std::vector<uint16_t> choices(readers + 1, 0);
    std::fill_n(choices.rbegin(), private_readers, 1);
    table.push_back({std::move(choices), native_cycles + transfers + private_readers * copy_cycles,
                     private_readers < readers ? copy_cycles : 0, true});
  }
  std::vector<uint16_t> direct_choices(readers + 1, 2);
  direct_choices.front() = 1;
  table.push_back({std::move(direct_choices), register_cycles + transfers, 0, !tight_capacity});
  const al::IndexedProblem indexed(instance);
  double best_legal = std::numeric_limits<double>::infinity();
  for (const auto& alternative : table) {
    const auto assignment = al::IncrementalState(indexed, alternative.choices).ToAssignment();
    const auto cost = al::EvaluateAssignment(instance, assignment);
    assert(cost.operator_cost_cycles == alternative.operator_cycles);
    assert(cost.conversion_cost_cycles == alternative.conversion_cycles);
    assert(al::CheckVecConversionCapacity(instance, assignment).empty() == alternative.fits);
    if (alternative.choices.front() == 1) {
      // Both readers refer to one padded allocation from the producer onward.
      assert(al::EstimateVecPeaks(instance, assignment) == std::vector<std::optional<uint64_t>>{direct_peak});
    }
    if (alternative.fits) best_legal = std::min(best_legal, cost.total_cost_cycles);
  }

  const auto exact = al::SolveTreewidthDP(instance);
  assert(exact.TotalCostCycles() == best_legal);
  for (const auto& result :
       {exact, al::SolveGreedy(instance), al::SolveGreedyFM(instance), al::SolveAutoLayout(instance)}) {
    const auto& assignment = result.WritebackAssignment();
    assert(al::CheckVecConversionCapacity(instance, assignment).empty());
    const auto& writer = assignment.op_configs.at("mul");
    size_t shared_readers = 0;
    size_t private_readers = 0;
    for (size_t i = 1; i < instance.operations.size(); ++i) {
      const auto& cfg = assignment.op_configs.at(instance.operations[i].op_id);
      assert(cfg.RequiredSourceLayout() == writer.output_layout);
      assert(cfg.ExecutionInputLayout(0) == packed);
      assert(cfg.direct_nz_write.has_value() == (writer.output_layout == packed));
      if (!cfg.local_vec_conversions.empty()) {
        ++private_readers;
      } else if (!cfg.direct_nz_write) {
        ++shared_readers;
      }
    }
    const auto& expected = writer.output_layout == packed ? table.back() : table[private_readers];
    assert(expected.fits && result.breakdown.operator_cost_cycles == expected.operator_cycles);
    assert(result.breakdown.conversion_cost_cycles == expected.conversion_cycles);
    assert(result.TotalCostCycles() == expected.operator_cycles + expected.conversion_cycles);
    assert(result.conversions.size() == static_cast<size_t>(shared_readers != 0));
    if (shared_readers) {
      const auto& copy = result.conversions.front();
      assert(copy.value_name == "product" && copy.source_layout == flat && copy.target_layout == packed);
      assert(copy.consumer_op_ids.size() == shared_readers && copy.cost_cycles == copy_cycles);
    }
  }

  // A materializable flat-to-NZ copy cannot satisfy the direct variant's
  // hard NZ producer requirement. Conversely, the shared variant requires flat.
  for (size_t producer_config : {0, 1}) {
    auto invalid = instance;
    auto& configs = invalid.operations.front().configs;
    configs = {configs.at(producer_config)};
    auto& consumer = invalid.operations[1].configs;
    consumer = {consumer.at(producer_config == 0 ? 2 : 0)};
    assert(!al::SolveTreewidthDP(invalid).writeback_issues.empty());
  }
}

void TestContextBoundLayoutBackend() {
  using pypto::backend::BackendConfig;
  using pypto::backend::BackendType;
  const auto* target = pypto::backend::GetBackendInstance(BackendType::Ascend950);
  assert(!BackendConfig::IsConfigured());
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO, false, ir::kDefaultRuntimeKind, true, false, false,
                          ir::AutoSyncStrategy::Event, target);
  const auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{}, "bound_target", ir::Span::unknown());
  al::LayoutWritebackBindings bindings;
  context.EnterContext();
  const auto instance = al::ExtractLayoutInstance(program, {}, {}, {}, &bindings);
  context.ExitContext();
  assert(instance.cost_model.GetBackend() == target);
  assert(instance.cost_model.GmAccessGranularityBytes() == 128);
  assert(bindings.backend == target);
}

void TestAccNzStoreWindow(int64_t columns, int64_t column_offset, bool expect_nz) {
  const auto span = ir::Span::unknown();
  const auto source_type = std::make_shared<ir::TileType>(std::vector<int64_t>{16, columns}, DataType::FP32,
                                                          std::nullopt, std::nullopt, ir::MemorySpace::Acc);
  const auto output_type =
      std::make_shared<ir::TensorType>(std::vector<int64_t>{16, 8192}, DataType::FP32, std::nullopt);
  const auto source = std::make_shared<ir::Var>("acc", source_type, span);
  const auto output = std::make_shared<ir::Var>("out", output_type, span);
  const auto offsets = std::make_shared<ir::MakeTuple>(
      std::vector<ir::ExprPtr>{ir::MakeIndexConst(0, span), ir::MakeIndexConst(column_offset, span)}, span);
  const auto store = ir::OpRegistry::GetInstance().Create("tile.store", {source, offsets, output}, {}, span);
  const auto kernel = std::make_shared<ir::Function>(
      "kernel", std::vector<ir::VarPtr>{source, output},
      std::vector<ir::ParamDirection>{ir::ParamDirection::In, ir::ParamDirection::Out},
      std::vector<ir::TypePtr>{}, std::make_shared<ir::EvalStmt>(store, span), span,
      ir::FunctionType::InCore);
  const auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "acc_store_window", span);
  al::LayoutCostModel model;
  model.allow_external_output_relayout = true;
  const auto instance = al::ExtractLayoutInstance(program, model);
  assert(instance.operations.size() == 1);
  const auto& configs = instance.operations.front().configs;
  const auto has_nz = std::any_of(configs.begin(), configs.end(),
                                  [](const auto& cfg) { return cfg.output_layout == al::LayoutSpec::NZ(); });
  assert(has_nz == expect_nz);
}

std::string SignatureString(const std::unordered_map<std::string, al::LayoutSpec>& value_layouts) {
  std::vector<std::string> keys;
  keys.reserve(value_layouts.size());
  for (const auto& [k, _] : value_layouts) {
    keys.push_back(k);
  }
  std::sort(keys.begin(), keys.end());
  std::ostringstream oss;
  for (const auto& k : keys) {
    const auto& v = value_layouts.at(k);
    oss << k << '=' << v.ShortName() << ';';
  }
  return oss.str();
}

// Exhaustive reference for small extracted problems, independent of solver search.
std::vector<al::CostBreakdown> EnumerateAssignments(const al::LayoutProblemInstance& instance) {
  if (instance.operations.empty()) {
    return {al::EvaluateAssignment(instance, al::LayoutAssignment{})};
  }

  std::vector<al::CostBreakdown> results;
  std::unordered_map<std::string, al::LayoutSpec> val_map;
  for (const auto& [name, node] : instance.values) {
    if (!node.producer_op_id.has_value() && node.memory_space != ir::MemorySpace::DDR) {
      val_map.emplace(name, node.current_layout);
    }
  }
  std::unordered_map<std::string, al::OperatorConfig> op_map;

  const auto& ops = instance.operations;
  auto search = [&](auto& self, size_t idx) -> void {
    if (idx == ops.size()) {
      results.push_back(al::EvaluateAssignment(instance, al::LayoutAssignment{val_map, op_map}));
      return;
    }
    const auto& op = ops[idx];
    for (const auto& cfg : op.configs) {
      bool consistent = true;
      std::vector<std::pair<std::string, al::LayoutSpec>> newly_bound;
      for (size_t i = 0; i < op.inputs.size(); ++i) {
        const std::string& inp_name = op.inputs[i];
        const al::LayoutSpec& req_lay = cfg.input_layouts[i];
        const al::ValueNode* inp_node = instance.FindValue(inp_name);
        if (inp_node == nullptr) {
          consistent = false;
          break;
        }
        auto existing_it = val_map.find(inp_name);
        if (existing_it != val_map.end()) {
          const al::LayoutSpec& existing = existing_it->second;
          const bool can_relayout =
              inp_node->memory_space == ir::MemorySpace::Vec &&
              (op.op_name == "tile.move" ||
               (op.op_name.rfind("tile.", 0) == 0 &&
                instance.cost_model.SupportsVecTileConversion(*inp_node, existing, req_lay)));
          if (!can_relayout && existing != req_lay) {
            consistent = false;
            break;
          }
        } else {
          // Only bind if not already added earlier in this same op's input loop
          auto dup_it = std::find_if(newly_bound.begin(), newly_bound.end(),
                                     [&](const auto& p) { return p.first == inp_name; });
          if (dup_it != newly_bound.end()) {
            const al::LayoutSpec& existing = dup_it->second;
            const bool can_relayout =
                inp_node->memory_space == ir::MemorySpace::Vec &&
                (op.op_name == "tile.move" ||
                 (op.op_name.rfind("tile.", 0) == 0 &&
                  instance.cost_model.SupportsVecTileConversion(*inp_node, existing, req_lay)));
            if (!can_relayout && existing != req_lay) {
              consistent = false;
              break;
            }
          } else {
            newly_bound.emplace_back(inp_name, req_lay);
          }
        }
      }
      if (!consistent) {
        continue;
      }

      auto out_it = val_map.find(op.output);
      if (out_it != val_map.end() && out_it->second != cfg.output_layout) {
        continue;
      }
      bool out_dup_conflict = false;
      for (const auto& [k, v] : newly_bound) {
        if (k == op.output && v != cfg.output_layout) {
          out_dup_conflict = true;
          break;
        }
      }
      if (out_dup_conflict) {
        continue;
      }

      std::vector<std::string> inserted_keys;
      for (const auto& [k, v] : newly_bound) {
        if (val_map.emplace(k, v).second) {
          inserted_keys.push_back(k);
        }
      }
      if (val_map.emplace(op.output, cfg.output_layout).second) {
        inserted_keys.push_back(op.output);
      }
      op_map[op.op_id] = cfg;

      self(self, idx + 1);

      op_map.erase(op.op_id);
      for (const auto& k : inserted_keys) {
        val_map.erase(k);
      }
    }
  };
  search(search, 0);

  std::unordered_map<std::string, size_t> best_idx_by_sig;
  std::vector<al::CostBreakdown> deduped;
  for (auto& bd : results) {
    std::string sig = SignatureString(bd.assignment.value_layouts);
    auto it = best_idx_by_sig.find(sig);
    if (it == best_idx_by_sig.end()) {
      best_idx_by_sig.emplace(std::move(sig), deduped.size());
      deduped.push_back(std::move(bd));
    } else if (bd.total_cost_cycles < deduped[it->second].total_cost_cycles) {
      deduped[it->second] = std::move(bd);
    }
  }
  results = std::move(deduped);

  std::stable_sort(results.begin(), results.end(),
                   [](const al::CostBreakdown& a, const al::CostBreakdown& b) {
                     return a.total_cost_cycles < b.total_cost_cycles;
                   });
  return results;
}

enum class HostMatrixDispatch { Implicit, RankZero, UnknownRank, PartialSlice, FullSlice, Mutable };

void TestHostMatrixLayout(HostMatrixDispatch dispatch, std::optional<int64_t> world_size,
                          bool expect_selectable, bool wide = false,
                          pypto::backend::BackendType backend = pypto::backend::BackendType::Ascend910) {
  const auto span = ir::Span::unknown();
  using Exprs = std::vector<ir::ExprPtr>;
  using Stmts = std::vector<ir::StmtPtr>;
  using Attrs = std::vector<std::pair<std::string, std::any>>;
  const auto index = [&](int64_t n) { return std::make_shared<ir::ConstInt>(n, DataType::INDEX, span); };
  const auto tuple = [&](Exprs values) { return std::make_shared<ir::MakeTuple>(std::move(values), span); };
  const auto tensor = [](std::vector<int64_t> dims) {
    return std::make_shared<ir::TensorType>(std::move(dims), DataType::BF16, std::nullopt);
  };
  const int64_t rows = wide ? 152064 : 64;
  const int64_t cols = wide ? 5120 : 32;
  const auto matrix = tensor({rows, cols});
  const auto weight = std::make_shared<ir::Var>("weight", matrix, span);
  const auto device_type = dispatch == HostMatrixDispatch::PartialSlice ? tensor({rows / 2, cols}) : matrix;
  const auto chip_param = std::make_shared<ir::Var>("chip_weight", device_type, span);
  const auto kernel_param = std::make_shared<ir::Var>("kernel_weight", device_type, span);
  const auto load_shape = wide ? tuple({index(192), index(512)}) : tuple(device_type->shape_);
  const auto offsets = wide ? tuple({index(192), index(512)}) : tuple({index(0), index(0)});
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto valid = wide ? tuple({index(176), index(512)}) : load_shape;
  const auto load = registry.Create("tile.load", {kernel_param, offsets, load_shape, valid},
                                    {{"target_memory", ir::MemorySpace::Mat}}, span);
  const auto loaded = std::make_shared<ir::Var>("loaded", load->GetType(), span);
  const auto function = [&](const char* name, std::vector<ir::VarPtr> params,
                            std::vector<ir::ParamDirection> directions, Stmts body, ir::FunctionType type,
                            ir::Level level, ir::Role role) {
    return std::make_shared<ir::Function>(
        name, std::move(params), std::move(directions), std::vector<ir::TypePtr>{},
        std::make_shared<ir::SeqStmts>(std::move(body), span), span, type, level, role);
  };
  const auto in = ir::ParamDirection::In;
  const auto kernel =
      function("load_weight", {kernel_param}, {in}, {std::make_shared<ir::AssignStmt>(loaded, load, span)},
               ir::FunctionType::InCore, ir::Level::CHIP_DIE, ir::Role::SubWorker);
  const auto kernel_call =
      std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>(kernel->name_), Exprs{chip_param}, span);
  const auto chip = function("chip", {chip_param},
                             {dispatch == HostMatrixDispatch::Mutable ? ir::ParamDirection::InOut : in},
                             {std::make_shared<ir::EvalStmt>(kernel_call, span)},
                             ir::FunctionType::Orchestration, ir::Level::CHIP, ir::Role::Orchestrator);
  Stmts host_body;
  ir::VarPtr argument = weight;
  if (dispatch == HostMatrixDispatch::PartialSlice || dispatch == HostMatrixDispatch::FullSlice) {
    const auto slice = registry.Create(
        "tensor.slice", {weight, tuple(device_type->shape_), tuple({index(0), index(0)})}, {}, span);
    argument = std::make_shared<ir::Var>("view", slice->GetType(), span);
    host_body.push_back(std::make_shared<ir::AssignStmt>(argument, slice, span));
  }
  std::vector<ir::VarPtr> params{weight};
  std::vector<ir::ParamDirection> directions{in};
  Attrs attrs;
  if (dispatch == HostMatrixDispatch::UnknownRank) {
    const auto rank =
        std::make_shared<ir::Var>("rank", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
    params.push_back(rank);
    directions.push_back(in);
    attrs.emplace_back(ir::kAttrDevice, ir::ExprPtr{rank});
  } else if (dispatch == HostMatrixDispatch::RankZero) {
    attrs.emplace_back(ir::kAttrDevice, ir::ExprPtr{index(0)});
  }
  const auto forward = std::make_shared<ir::Var>("forwarded", argument->GetType(), span);
  host_body.push_back(std::make_shared<ir::AssignStmt>(forward, argument, span));
  const auto chip_call =
      std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>(chip->name_), Exprs{forward}, Attrs{},
                                 std::move(attrs), ir::GetUnknownType(), span);
  host_body.push_back(std::make_shared<ir::EvalStmt>(chip_call, span));
  const auto host = function("host", std::move(params), std::move(directions), std::move(host_body),
                             ir::FunctionType::Opaque, ir::Level::HOST, ir::Role::Orchestrator);
  const auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel, chip, host}, "test", span);
  ir::pass::AutoLayoutOptions options;
  options.nz_inputs = {"weight"};
  options.reusable_tensors = {"weight"};
  options.cost_model.host_world_size = world_size;
  options.cost_model.SetBackend(*pypto::backend::GetBackendInstance(backend));
  // Force NZ where legal so this checks writeback as well as extraction.
  options.cost_model.gm_pack_fixed_cycles = 0;
  options.cost_model.gm_pack_bytes_per_cycle = 1e12;
  if (wide) {
    auto pricing = options.cost_model;
    pricing.gm_to_mat_override = pricing.GmToMatCosts();
    pricing.gm_to_mat_override->nz_extra_burst_cycles = 3;
    auto instance = al::ExtractLayoutInstance(program, pricing, {"weight"}, {"weight"});
    assert(instance.operations.size() == 1);
    const auto& configs = instance.operations.front().configs;
    al::LayoutWritebackBindings bindings;
    pricing.record_operation_costs = true;
    const auto observed = al::ExtractLayoutInstance(program, pricing, {"weight"}, {"weight"}, &bindings);
    assert(observed.operations.size() == 1 && observed.operations.front().configs == configs);
    const auto nz = std::find_if(configs.begin(), configs.end(), [](const al::OperatorConfig& cfg) {
      return cfg.input_layouts == std::vector{al::LayoutSpec::NZ()};
    });
    assert(nz != configs.end());
    const double transfer_cycles = 176 * 512 * 2 / pricing.GmToMatCosts().nz_bytes_per_cycle;
    const bool splits = backend == pypto::backend::BackendType::Ascend910;
    const double issue_cycles = splits ? 31 * 3.0 : 0.0;
    assert(nz->op_cost_cycles == transfer_cycles + issue_cycles);
    assert(nz->issue_cycles == issue_cycles);
    // Two transferred partitions exactly cover the source bytes. Counting the
    // larger allocation as traffic would incorrectly apply a reread discount.
    auto& op = instance.operations.front();
    assert(op.mte2_partition_bytes == 176 * 512 * 2);
    op.invocations = 2;
    op.projected_mte2_source_bytes = 2.0 * 176 * 512 * 2;
    assert(al::OperatorCostMultiplier(instance, op) == 2.0);
    assert((nz->notes.find("split bursts") != std::string::npos) == splits);
    // A reread discounts the transfer while still paying issue cycles for
    // every instruction in the split load.
    op.invocations = 8;
    const double effective = al::OperatorCostMultiplier(instance, op);
    assert(effective < 8.0);
    assert(std::abs(nz->RepeatedCost(8, effective) - (effective * transfer_cycles + 8 * issue_cycles)) <
           1e-9);
  }
  const auto rewritten = ir::pass::AutoLayout(options)(program);
  const auto host_out = rewritten->GetFunction("host");
  assert(al::detail::TensorTypeLayout(ir::As<ir::TensorType>(host_out->params_[0]->GetType())) ==
         ir::TensorLayout::ND);
  assert(host_out->GetAttr<std::string>(ir::kAttrAutoLayoutHostInputs) ==
         (expect_selectable ? "v1;0=NZ" : "v1;0=UNSUPPORTED"));
  const auto host_statements = ir::As<ir::SeqStmts>(host_out->body_);
  const auto emitted_call = ir::As<ir::Call>(ir::As<ir::EvalStmt>(host_statements->stmts_.back())->expr_);
  const auto rank = emitted_call->GetAttr<ir::ExprPtr>(ir::kAttrDevice, nullptr);
  if (expect_selectable) {
    assert(ir::IsConstValue(rank, 0));
  } else {
    assert(rank.get() == chip_call->GetAttr<ir::ExprPtr>(ir::kAttrDevice, nullptr).get());
  }
  const auto chip_out = rewritten->GetFunction("chip");
  const auto chip_type = ir::As<ir::TensorType>(chip_out->params_[0]->GetType());
  assert(al::detail::TensorTypeLayout(chip_type) ==
         (expect_selectable ? ir::TensorLayout::NZ : ir::TensorLayout::ND));
}

void TestHostInputProjectionCost(bool same_rank, int64_t layers, int64_t configured_ranks = 0,
                                 int64_t bank_ranks = 4) {
  const auto span = ir::Span::unknown();
  using Exprs = std::vector<ir::ExprPtr>;
  using Stmts = std::vector<ir::StmtPtr>;
  using Attrs = std::vector<std::pair<std::string, std::any>>;
  auto index = [&](int64_t n) -> ir::ExprPtr {
    return std::make_shared<ir::ConstInt>(n, DataType::INDEX, span);
  };
  auto tuple = [&](Exprs values) { return std::make_shared<ir::MakeTuple>(std::move(values), span); };
  auto tensor = [&](std::vector<int64_t> dims) {
    return std::make_shared<ir::TensorType>(std::move(dims), DataType::FP16, std::nullopt);
  };
  const auto matrix_type = tensor({64, 32});
  const auto formal = std::make_shared<ir::Var>("matrix", matrix_type, span);
  const auto shard_type = layers > 1 ? tensor({layers, 64, 32}) : matrix_type;
  const auto chip_param = std::make_shared<ir::Var>("shard", shard_type, span);
  const auto bank_type = layers > 1 ? tensor({bank_ranks, layers, 64, 32}) : tensor({bank_ranks, 64, 32});
  const auto bank = std::make_shared<ir::Var>("weight", bank_type, span);
  const auto& registry = ir::OpRegistry::GetInstance();
  auto select = [&](const ir::VarPtr& source, Exprs shape, Exprs offsets) {
    return registry.Create(
        "tensor.slice",
        {source, tuple(std::move(shape)), tuple(std::move(offsets)), tuple({}), tuple({index(0)})}, {}, span);
  };
  auto load = registry.Create(
      "tile.load",
      {formal, tuple({index(0), index(0)}), tuple(matrix_type->shape_), tuple(matrix_type->shape_)},
      {{"target_memory", ir::MemorySpace::Mat}}, span);
  auto loaded = std::make_shared<ir::Var>("loaded", load->GetType(), span);
  using FuncType = ir::FunctionType;
  auto function = [&](const char* name, const ir::VarPtr& param, Stmts body, FuncType type, ir::Level level,
                      ir::Role role) {
    return std::make_shared<ir::Function>(
        name, std::vector<ir::VarPtr>{param}, std::vector<ir::ParamDirection>{ir::ParamDirection::In},
        std::vector<ir::TypePtr>{}, std::make_shared<ir::SeqStmts>(std::move(body), span), span, type, level,
        role);
  };
  auto kernel = function("load_matrix", formal, {std::make_shared<ir::AssignStmt>(loaded, load, span)},
                         FuncType::InCore, ir::Level::CHIP_DIE, ir::Role::SubWorker);
  Stmts chip_body;
  for (int64_t layer = 0; layer < layers; ++layer) {
    auto matrix = chip_param;
    if (layers > 1) {
      const auto slice =
          select(chip_param, {index(1), index(64), index(32)}, {index(layer), index(0), index(0)});
      matrix = std::make_shared<ir::Var>("plane_" + std::to_string(layer), slice->GetType(), span);
      chip_body.push_back(std::make_shared<ir::AssignStmt>(matrix, slice, span));
    }
    auto call =
        std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>(kernel->name_), Exprs{matrix}, span);
    chip_body.push_back(std::make_shared<ir::EvalStmt>(call, span));
  }
  auto chip = function("chip", chip_param, std::move(chip_body), FuncType::Orchestration, ir::Level::CHIP,
                       ir::Role::Orchestrator);
  Stmts dispatches;
  auto dispatch = [&](const ir::ExprPtr& rank, int64_t i) {
    Exprs extents{index(1)};
    extents.insert(extents.end(), shard_type->shape_.begin(), shard_type->shape_.end());
    Exprs offsets(extents.size(), index(0));
    offsets[0] = rank;
    auto slice = select(bank, std::move(extents), std::move(offsets));
    auto shard = std::make_shared<ir::Var>("shard_" + std::to_string(i), slice->GetType(), span);
    dispatches.push_back(std::make_shared<ir::AssignStmt>(shard, slice, span));
    auto call =
        std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>(chip->name_), Exprs{shard}, Attrs{},
                                   Attrs{{ir::kAttrDevice, rank}}, ir::GetUnknownType(), span);
    dispatches.push_back(std::make_shared<ir::EvalStmt>(call, span));
  };
  if (configured_ranks > 0) {
    const auto world_size = registry.Create("pld.system.world_size", {}, {}, span);
    const auto stop = std::make_shared<ir::Var>("world_size", world_size->GetType(), span);
    const auto rank = std::make_shared<ir::Var>("rank", world_size->GetType(), span);
    dispatch(rank, 0);
    auto loop = std::make_shared<ir::ForStmt>(
        rank, index(0), stop, index(1), std::vector<ir::IterArgPtr>{},
        std::make_shared<ir::ControlFlowBody>(std::move(dispatches), std::vector<ir::ExprPtr>{}, span),
        std::vector<ir::VarPtr>{}, span);
    dispatches = {std::make_shared<ir::AssignStmt>(stop, world_size, span), loop};
  } else {
    for (int64_t i = 0; i < 2; ++i) dispatch(index(same_rank ? 0 : i), i);
  }
  auto host = function("host", bank, std::move(dispatches), FuncType::Opaque, ir::Level::HOST,
                       ir::Role::Orchestrator);
  auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel, chip, host}, "test", span);
  al::LayoutCostModel model;
  model.expected_uses = 8;
  if (configured_ranks > 0) model.host_world_size = configured_ranks;
  auto instance = al::ExtractLayoutInstance(program, model, {"weight"}, {"weight"});
  const auto nd = al::LayoutSpec::ND();
  const auto nz = al::LayoutSpec::NZ();
  if (configured_ranks > 0 && configured_ranks != bank_ranks) {
    assert(instance.values.at("weight").admissible_layouts == std::vector<al::LayoutSpec>{nd});
    return;
  }
  constexpr double matrix_bytes = 64 * 32 * 2;
  assert(instance.values.at("weight").ByteSize() == bank_ranks * layers * matrix_bytes);
  assert(instance.operations.size() == 1);
  const auto& op = instance.operations.front();
  const int64_t launches = configured_ranks > 0 ? configured_ranks : 2;
  assert(op.invocations == launches * layers * model.expected_uses);
  assert(op.projected_mte2_source_bytes == (same_rank ? 1 : launches) * layers * matrix_bytes);
  const auto solutions = EnumerateAssignments(instance);
  assert(solutions.size() == 2);
  for (const auto& solution : solutions) {
    const auto selected = solution.assignment.value_layouts.at("weight");
    const double pack = selected == nz ? model.gm_pack_fixed_cycles + bank_ranks * layers * matrix_bytes /
                                                                          model.gm_pack_bytes_per_cycle
                                       : 0;
    assert(std::abs(solution.conversion_cost_cycles - pack) < 1e-9);
    const double loads =
        layers * model.expected_uses * (same_rank ? 1 + model.mte2_l2_reread_discount : launches);
    const double bandwidth = selected == nd ? model.GmToMatCosts().nd_contiguous_bytes_per_cycle
                                            : model.GmToMatCosts().nz_bytes_per_cycle;
    assert(std::abs(solution.operator_cost_cycles - loads * matrix_bytes / bandwidth) < 1e-9);
  }
  assert(solutions[0].assignment.value_layouts.at("weight") !=
         solutions[1].assignment.value_layouts.at("weight"));
}

void TestDistinctTileDefinitionsWithRepeatedHints() {
  const auto span = ir::Span::unknown();
  const auto width = std::make_shared<ir::ConstInt>(16, DataType::INDEX, span);
  const auto shape = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{width, width}, span);
  const auto& registry = ir::OpRegistry::GetInstance();
  std::vector<ir::StmtPtr> stmts;
  auto bind = [&](const std::string& hint, const ir::CallPtr& call) {
    auto var = std::make_shared<ir::Var>(hint, call->GetType(), span);
    stmts.push_back(std::make_shared<ir::AssignStmt>(var, call, span));
    return var;
  };
  auto full = [&]() {
    auto fill = std::make_shared<ir::ConstInt>(1, DataType::INT32, span);
    return registry.Create("tile.full", {shape, fill}, {{"dtype", DataType::INT32}}, span);
  };
  bind("t_3", full());  // User-provided hints can also look like generated names.
  auto first = bind("t", full());
  auto second = bind("t", full());
  for (int i = 0; i < 2; ++i) {
    bind("t", registry.Create("tile.create", {shape},
                              {{"dtype", DataType::INT32}, {"target_memory", ir::MemorySpace::Vec}}, span));
  }
  bind("sum", registry.Create("tile.add", {first, second}, {}, span));
  stmts.push_back(std::make_shared<ir::ReturnStmt>(span));
  auto func = std::make_shared<ir::Function>("repeated_hints", std::vector<ir::VarPtr>{},
                                             std::vector<ir::ParamDirection>{}, std::vector<ir::TypePtr>{},
                                             std::make_shared<ir::SeqStmts>(stmts, span), span,
                                             ir::FunctionType::InCore);
  auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{func}, "test", span);
  const auto instance = al::ExtractLayoutInstance(program);
  assert(instance.values.size() == 6);
  assert(instance.operations.size() == 4);
  for (const auto& op : instance.operations) {
    assert(instance.values.at(op.output).producer_op_id == op.op_id);
  }
  const auto& inputs = instance.operations.back().inputs;
  assert((inputs == std::vector<std::string>{instance.operations[1].output, instance.operations[2].output}));
  assert(instance.operations[1].output != instance.operations[2].output);
}

void TestValueOnlyWritebackWithRepeatedHints(const std::string& first_hint, const std::string& second_hint) {
  const auto span = ir::Span::unknown();
  const std::vector<int64_t> dims{32, 32};
  const auto dn = std::make_shared<ir::TensorType>(
      dims, DataType::FP32, std::nullopt, ir::TensorView(std::vector<int64_t>{1, 32}, ir::TensorLayout::DN));
  const auto nd = std::make_shared<ir::TensorType>(dims, DataType::FP32, std::nullopt);
  const auto shape = std::make_shared<ir::MakeTuple>(nd->shape_, span);
  const auto zero = std::make_shared<ir::ConstInt>(0, DataType::INDEX, span);
  const auto offsets = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{zero, zero}, span);
  auto first = std::make_shared<ir::Var>("first", dn, span);
  auto second = std::make_shared<ir::Var>("second", nd, span);
  auto load = [&](const ir::VarPtr& input, const std::string& hint) {
    auto call = ir::OpRegistry::GetInstance().Create("tile.load", {input, offsets, shape, shape},
                                                     {{"target_memory", ir::MemorySpace::Vec}}, span);
    return std::make_shared<ir::AssignStmt>(std::make_shared<ir::Var>(hint, call->GetType(), span), call,
                                            span);
  };
  auto body = std::make_shared<ir::SeqStmts>(
      std::vector<ir::StmtPtr>{load(first, first_hint), load(second, second_hint),
                               std::make_shared<ir::ReturnStmt>(span)},
      span);
  auto kernel =
      std::make_shared<ir::Function>("kernel", std::vector<ir::VarPtr>{first, second},
                                     std::vector<ir::ParamDirection>(2, ir::ParamDirection::In),
                                     std::vector<ir::TypePtr>{}, body, span, ir::FunctionType::InCore);
  auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "probe", span);
  auto assignment = al::SolveAutoLayout(al::ExtractLayoutInstance(program)).WritebackAssignment();
  for (bool values_only : {false, true}) {
    if (values_only) assignment.op_configs.clear();
    const auto result = al::ApplyLayoutAssignment(program, assignment);
    auto loads = ir::As<ir::SeqStmts>(result->GetFunction("kernel")->body_);
    auto layout = [&](size_t i) {
      auto tile = ir::As<ir::AssignStmt>(loads->stmts_.at(i))->var_;
      return al::EffectiveTileLayout(ir::As<ir::TileType>(tile->GetType()));
    };
    assert(layout(0) == al::LayoutSpec::ColMajorFlat());
    assert(layout(1) == al::LayoutSpec::RowMajorFlat());
  }
}

void TestGenericVecOutputLayoutAssignment() {
  const auto span = ir::Span::unknown();
  const std::vector<int64_t> dims{32, 64};
  ir::TileView column;
  column.blayout = ir::TileLayout::col_major;
  const auto col = al::LayoutSpec::ColMajorFlat();
  for (const auto& [op_name, column_input, accepts_column] :
       std::array<std::tuple<std::string, bool, bool>, 3>{
           {{"tile.fillpad", true, true}, {"tile.fillpad", false, false}, {"tile.abs", true, false}}}) {
    const auto input_type = std::make_shared<ir::TileType>(
        dims, DataType::FP32, std::nullopt, column_input ? column : ir::TileView{}, ir::MemorySpace::Vec);
    const auto input = std::make_shared<ir::Var>("input", input_type, span);
    const auto call = ir::OpRegistry::GetInstance().Create(op_name, {input}, {}, span);
    const auto result = std::make_shared<ir::Var>("result", call->GetType(), span);
    const auto body = std::make_shared<ir::AssignStmt>(result, call, span);
    const auto kernel = std::make_shared<ir::Function>(
        "kernel", std::vector<ir::VarPtr>{input}, std::vector<ir::ParamDirection>{ir::ParamDirection::In},
        std::vector<ir::TypePtr>{}, body, span, ir::FunctionType::InCore);
    const auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "generic", span);
    const auto instance = al::ExtractLayoutInstance(program);
    assert(instance.operations.size() == 1);
    const auto& op = instance.operations.front();
    assert(std::any_of(op.configs.begin(), op.configs.end(),
                       [&](const auto& cfg) { return cfg.output_layout == col; }) == accepts_column);
    al::LayoutAssignment assignment;
    assignment.value_layouts.emplace(op.output, col);
    for (bool supply_config : {false, true}) {
      if (supply_config) {
        auto cfg = op.configs.front();
        cfg.output_layout = col;
        assignment.op_configs.emplace(op.op_id, cfg);
      }
      try {
        const auto written = al::ApplyLayoutAssignment(program, assignment);
        assert(accepts_column && "unsupported output layout silently accepted");
        const auto stmt = ir::As<ir::AssignStmt>(written->GetFunction("kernel")->body_);
        const auto emitted = ir::As<ir::Call>(stmt->value_);
        assert(emitted->args_.front() == input);
        assert(al::EffectiveTileLayout(ir::As<ir::TileType>(emitted->GetType())) == col);
        assert(al::EffectiveTileLayout(ir::As<ir::TileType>(stmt->var_->GetType())) == col);
      } catch (const pypto::ValueError& error) {
        assert(!accepts_column);
        assert(std::string(error.what()).find("for 'result' at " + op_name) != std::string::npos);
      }
    }

    if (op_name == "tile.abs") {
      const auto row = al::LayoutSpec::RowMajorFlat();
      al::LayoutAssignment compatible;
      compatible.value_layouts.emplace(op.output, row);
      const auto written = al::ApplyLayoutAssignment(program, compatible);
      const auto seq = ir::As<ir::SeqStmts>(written->GetFunction("kernel")->body_);
      assert(seq && seq->stmts_.size() > 1);
      const auto stmt = ir::As<ir::AssignStmt>(seq->stmts_.back());
      const auto emitted = ir::As<ir::Call>(stmt->value_);
      assert(emitted->op_ == call->op_ && emitted->args_.front() != input);
      assert(al::EffectiveTileLayout(ir::As<ir::TileType>(emitted->args_.front()->GetType())) == row);
      assert(al::EffectiveTileLayout(ir::As<ir::TileType>(stmt->var_->GetType())) == row);
    }

    const auto& producer = op.configs.front();
    assignment.op_configs.at(op.op_id) = producer;
    assignment.value_layouts.at(op.output) =
        producer.output_layout == col ? al::LayoutSpec::RowMajorFlat() : col;
    try {
      al::ApplyLayoutAssignment(program, assignment);
      assert(false && "conflicting value and producer layouts silently accepted");
    } catch (const pypto::ValueError& error) {
      assert(std::string(error.what()).find("contradicts its producer configuration") != std::string::npos);
    }
  }
}

void TestStoreBindingAcrossUnmodeledStore(bool return_store) {
  const auto span = ir::Span::unknown();
  const std::vector<int64_t> dims{32, 32};
  const auto nd = std::make_shared<ir::TensorType>(dims, DataType::FP32, std::nullopt);
  const auto dn = std::make_shared<ir::TensorType>(
      dims, DataType::FP32, std::nullopt, ir::TensorView(std::vector<int64_t>{1, 32}, ir::TensorLayout::DN));
  const auto input = std::make_shared<ir::Var>("input", nd, span);
  const auto mask_output = std::make_shared<ir::Var>("mask_output", nd, span);
  const auto data_output = std::make_shared<ir::Var>("data_output", dn, span);
  const auto shape = std::make_shared<ir::MakeTuple>(nd->shape_, span);
  const auto zero = std::make_shared<ir::ConstInt>(0, DataType::INDEX, span);
  const auto offsets = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{zero, zero}, span);
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto load = registry.Create("tile.load", {input, offsets, shape, shape},
                                    {{"target_memory", ir::MemorySpace::Vec}}, span);
  const auto data = std::make_shared<ir::Var>("data", load->GetType(), span);
  const auto diagonal = std::make_shared<ir::ConstInt>(0, DataType::INT32, span);
  const auto tri = registry.Create("tile.tri", {diagonal, shape}, {{"dtype", DataType::FP32}}, span);
  const auto mask = std::make_shared<ir::Var>("mask", tri->GetType(), span);
  const auto mask_store = registry.Create("tile.store", {mask, offsets, mask_output}, {}, span);
  const auto data_store = registry.Create("tile.store", {data, offsets, data_output}, {}, span);
  std::vector<ir::StmtPtr> stmts{std::make_shared<ir::AssignStmt>(data, load, span),
                                 std::make_shared<ir::AssignStmt>(mask, tri, span),
                                 std::make_shared<ir::EvalStmt>(mask_store, span)};
  if (!return_store) stmts.push_back(std::make_shared<ir::EvalStmt>(data_store, span));
  stmts.push_back(std::make_shared<ir::ReturnStmt>(
      std::vector<ir::ExprPtr>{return_store ? ir::ExprPtr(data_store) : data_output}, span));
  const auto kernel = std::make_shared<ir::Function>(
      "kernel", std::vector<ir::VarPtr>{input, mask_output, data_output},
      std::vector<ir::ParamDirection>{ir::ParamDirection::In, ir::ParamDirection::Out,
                                      ir::ParamDirection::Out},
      std::vector<ir::TypePtr>{dn}, std::make_shared<ir::SeqStmts>(stmts, span), span,
      ir::FunctionType::InCore);
  const auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "stores", span);
  // The extractor models the ND load and its DN store. The intervening ND
  // mask store must receive the mask itself, even when it precedes a returned store.
  const auto instance = al::ExtractLayoutInstance(program);
  assert(instance.operations.size() == 2);
  const auto& load_op = instance.operations.front();
  assert(load_op.op_name == "tile.load");
  auto contradictory = al::SolveAutoLayout(instance).WritebackAssignment();
  const auto selected = contradictory.op_configs.at(load_op.op_id).output_layout;
  contradictory.value_layouts.insert_or_assign(load_op.output, selected == al::LayoutSpec::RowMajorFlat()
                                                                   ? al::LayoutSpec::ColMajorFlat()
                                                                   : al::LayoutSpec::RowMajorFlat());
  try {
    al::ApplyLayoutAssignment(program, contradictory);
    assert(false && "conflicting Vec load layouts silently accepted");
  } catch (const pypto::ValueError& error) {
    assert(std::string(error.what()).find("contradicts its producer configuration") != std::string::npos);
  }
  for (bool values_only : {false, true}) {
    auto assignment = al::SolveAutoLayout(instance).WritebackAssignment();
    if (values_only) assignment.op_configs.clear();
    auto rewritten = al::ApplyLayoutAssignment(program, assignment);
    const auto body = ir::As<ir::SeqStmts>(rewritten->GetFunction("kernel")->body_);
    size_t stores = 0;
    for (const auto& stmt : body->stmts_) {
      ir::CallPtr store;
      if (const auto eval = ir::As<ir::EvalStmt>(stmt)) store = ir::As<ir::Call>(eval->expr_);
      if (const auto ret = ir::As<ir::ReturnStmt>(stmt)) store = ir::As<ir::Call>(ret->value_.front());
      if (!ir::IsOp(store, "tile.store")) continue;
      if (stores++ == 0) {
        assert(store->args_[0] == mask);
        assert(store->args_[2] == mask_output);
      } else {
        assert(al::EffectiveTileLayout(ir::As<ir::TileType>(store->args_[0]->GetType())) ==
               al::LayoutSpec::ColMajorFlat());
        assert(store->args_[2] == data_output);
      }
    }
    assert(stores == 2);
  }
}

void TestCallSiteAndFunctionNamesKeepTheirOwnLayouts(bool values_only) {
  const auto span = ir::Span::unknown();
  const auto tensor =
      std::make_shared<ir::TensorType>(std::vector<int64_t>{32, 32}, DataType::FP32, std::nullopt);
  const auto shape = std::make_shared<ir::MakeTuple>(tensor->shape_, span);
  const auto zero = std::make_shared<ir::ConstInt>(0, DataType::INDEX, span);
  const auto offsets = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{zero, zero}, span);
  const auto& registry = ir::OpRegistry::GetInstance();
  auto make_kernel = [&](const std::string& name) {
    auto input = std::make_shared<ir::Var>("input", tensor, span);
    auto load = registry.Create("tile.load", {input, offsets, shape, shape},
                                {{"target_memory", ir::MemorySpace::Vec}}, span);
    auto loaded = std::make_shared<ir::Var>("loaded", load->GetType(), span);
    auto create = registry.Create("tensor.create", {shape}, {{"dtype", DataType::FP32}}, span);
    auto scratch = std::make_shared<ir::Var>("scratch", create->GetType(), span);
    auto scratch_load = registry.Create("tile.load", {scratch, offsets, shape, shape},
                                        {{"target_memory", ir::MemorySpace::Vec}}, span);
    auto second = std::make_shared<ir::Var>("loaded", scratch_load->GetType(), span);
    auto move = registry.Create("tile.move", {second}, {{"target_memory", ir::MemorySpace::Vec}}, span);
    auto moved = std::make_shared<ir::Var>("moved", move->GetType(), span);
    auto body = std::make_shared<ir::SeqStmts>(
        std::vector<ir::StmtPtr>{std::make_shared<ir::AssignStmt>(loaded, load, span),
                                 std::make_shared<ir::AssignStmt>(scratch, create, span),
                                 std::make_shared<ir::AssignStmt>(second, scratch_load, span),
                                 std::make_shared<ir::AssignStmt>(moved, move, span),
                                 std::make_shared<ir::ReturnStmt>(span)},
        span);
    return std::make_shared<ir::Function>(name, std::vector<ir::VarPtr>{input},
                                          std::vector<ir::ParamDirection>{ir::ParamDirection::In},
                                          std::vector<ir::TypePtr>{}, body, span, ir::FunctionType::InCore);
  };
  const auto kernel = make_kernel("kernel");
  const auto other_kernel = make_kernel("kernel_2");
  const auto reserved_symbol = make_kernel("kernel_site2");
  std::vector<ir::StmtPtr> stmts;
  auto add_site = [&](const std::string& callee, const std::string& allocation) {
    auto create = registry.Create("tensor.create", {shape}, {{"dtype", DataType::FP32}}, span);
    auto buffer = std::make_shared<ir::Var>(allocation, create->GetType(), span);
    stmts.push_back(std::make_shared<ir::AssignStmt>(buffer, create, span));
    auto call = std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>(callee),
                                           std::vector<ir::ExprPtr>{buffer}, span);
    stmts.push_back(std::make_shared<ir::EvalStmt>(call, span));
  };
  add_site("kernel", "first");
  add_site("kernel", "second");
  add_site("kernel", "column_source");
  add_site("kernel_2", "independent");
  add_site("kernel_site2", "reserved");
  add_site("kernel", "tile_variant");
  stmts.push_back(std::make_shared<ir::ReturnStmt>(span));
  const auto entry = std::make_shared<ir::Function>(
      "entry", std::vector<ir::VarPtr>{}, std::vector<ir::ParamDirection>{}, std::vector<ir::TypePtr>{},
      std::make_shared<ir::SeqStmts>(stmts, span), span, ir::FunctionType::Orchestration);
  const auto program = std::make_shared<ir::Program>(
      std::vector<ir::FunctionPtr>{kernel, other_kernel, reserved_symbol, entry}, "call_sites", span);
  const auto instance = al::ExtractLayoutInstance(program);

  // Select different legal configurations with the same assignment hint at
  // site 2 of "kernel" and in the separately declared "kernel_2".
  assert(instance.operations.size() == 18);
  al::LayoutAssignment assignment;
  const auto row = al::LayoutSpec::RowMajorFlat();
  const auto col = al::LayoutSpec::ColMajorFlat();
  // The fourth site uses the same ND parameter and scratch layouts as the
  // first, but selects a column-major representation for its private move.
  const auto tile_variant = al::detail::TileLayoutPrefix(program, "kernel", true, 3) + "moved";
  for (const auto& op : instance.operations) {
    const bool move = op.op_name == "tile.move";
    assert((move || op.op_name == "tile.load") && op.inputs.size() == 1);
    const auto& source = op.inputs.front();
    const bool column = source == "column_source" || op.output == tile_variant;
    const auto output = column ? col : row;
    const auto input = move ? output : (column ? al::LayoutSpec::DN() : al::LayoutSpec::ND());
    const auto config = std::find_if(op.configs.begin(), op.configs.end(), [&](const auto& cfg) {
      return cfg.input_layouts.front() == input && cfg.output_layout == output;
    });
    assert(config != op.configs.end());
    assignment.op_configs.emplace(op.op_id, *config);
    assignment.value_layouts.emplace(source, input);
    assignment.value_layouts.emplace(op.output, output);
  }
  if (values_only) assignment.op_configs.clear();
  const auto rewritten = al::ApplyLayoutAssignment(program, assignment);
  const auto body = ir::As<ir::SeqStmts>(rewritten->GetFunction("entry")->body_);
  std::vector<std::string> callees;
  callees.reserve(6);
  for (const auto& stmt : body->stmts_) {
    if (auto eval = ir::As<ir::EvalStmt>(stmt)) {
      auto call = ir::As<ir::Call>(eval->expr_);
      callees.push_back(ir::As<ir::GlobalVar>(call->op_)->name_);
    }
  }
  assert(callees.size() == 6);
  assert(callees[0] == "kernel" && callees[1] == "kernel");
  assert(callees[2] != "kernel" && callees[2] != "kernel_2" && callees[2] != "kernel_site2");
  assert(callees[3] == "kernel_2" && callees[4] == "kernel_site2");
  assert(callees[5] != callees[0] && callees[5] != callees[2]);

  auto load_layout = [&](const std::string& callee) {
    const auto seq = ir::As<ir::SeqStmts>(rewritten->GetFunction(callee)->body_);
    // Even when the private move materializes a transpose, the scratch load
    // itself retains the row-major layout of its ND source.
    const auto moved = ir::As<ir::AssignStmt>(seq->stmts_[seq->stmts_.size() - 2]);
    assert(moved->var_->name_hint_ == "moved");
    assert(al::EffectiveTileLayout(ir::As<ir::TileType>(moved->var_->GetType())) ==
           (callee == callees[5] ? col : row));
    const auto second = ir::As<ir::AssignStmt>(seq->stmts_.at(2));
    assert(al::EffectiveTileLayout(ir::As<ir::TileType>(second->var_->GetType())) == row);
    const auto load = ir::As<ir::AssignStmt>(seq->stmts_.front());
    assert(ir::IsOp(ir::As<ir::Call>(load->value_), "tile.load"));
    return al::EffectiveTileLayout(ir::As<ir::TileType>(load->var_->GetType()));
  };
  assert(load_layout(callees[0]) == row);
  assert(load_layout(callees[2]) == col);
  assert(load_layout(callees[3]) == row);
  assert(load_layout(callees[4]) == row);
  assert(load_layout(callees[5]) == row);
}

void TestValueOnlyJoinCapacity(int64_t columns, bool matching_branches,
                               std::optional<size_t> expected_transposes) {
  const auto span = ir::Span::unknown();
  const auto tensor =
      std::make_shared<ir::TensorType>(std::vector<int64_t>{32, columns}, DataType::FP32, std::nullopt);
  const auto shape = std::make_shared<ir::MakeTuple>(tensor->shape_, span);
  const auto zero = std::make_shared<ir::ConstInt>(0, DataType::INDEX, span);
  const auto offsets = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{zero, zero}, span);
  std::vector<ir::VarPtr> params;
  std::vector<ir::StmtPtr> stmts;
  auto load = [&](const std::string& name) {
    auto input = std::make_shared<ir::Var>(name, tensor, span);
    params.push_back(input);
    auto call = ir::OpRegistry::GetInstance().Create("tile.load", {input, offsets, shape, shape},
                                                     {{"target_memory", ir::MemorySpace::Vec}}, span);
    auto tile = std::make_shared<ir::Var>(name + "_tile", call->GetType(), span);
    stmts.push_back(std::make_shared<ir::AssignStmt>(tile, call, span));
    return tile;
  };
  const auto a = load("a");
  const auto b = load("b");
  const auto result = std::make_shared<ir::Var>("result", a->GetType(), span);
  const auto condition =
      std::make_shared<ir::Var>("condition", std::make_shared<ir::ScalarType>(DataType::BOOL), span);
  params.push_back(condition);
  stmts.push_back(std::make_shared<ir::IfStmt>(
      condition,
      std::make_shared<ir::ControlFlowBody>(std::vector<ir::StmtPtr>{}, std::vector<ir::ExprPtr>{a}, span),
      std::make_shared<ir::ControlFlowBody>(std::vector<ir::StmtPtr>{}, std::vector<ir::ExprPtr>{b}, span),
      std::vector<ir::VarPtr>{result}, span));
  stmts.push_back(std::make_shared<ir::ReturnStmt>(span));
  const auto kernel = std::make_shared<ir::Function>(
      "kernel", params, std::vector<ir::ParamDirection>(params.size(), ir::ParamDirection::In),
      std::vector<ir::TypePtr>{}, std::make_shared<ir::SeqStmts>(stmts, span), span,
      ir::FunctionType::InCore);
  const auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "join", span);

  // Omit the result layout. Different branches fall back to the row-major
  // result. Two column-major branches can carry their common layout directly.
  al::LayoutAssignment assignment;
  assignment.value_layouts.emplace("a", al::LayoutSpec::DN());
  if (matching_branches) assignment.value_layouts.emplace("b", al::LayoutSpec::DN());
  ir::ProgramPtr rewritten;
  try {
    rewritten = al::ApplyLayoutAssignment(program, assignment);
  } catch (const pypto::ValueError& e) {
    assert(!expected_transposes && std::string(e.what()).find("Vec capacity") != std::string::npos);
    return;
  }
  assert(expected_transposes);
  const auto body = ir::As<ir::SeqStmts>(rewritten->GetFunction("kernel")->body_);
  size_t transposes = 0;
  for (const auto& stmt : body->stmts_) {
    if (const auto assign = ir::As<ir::AssignStmt>(stmt);
        assign && ir::IsOp(ir::As<ir::Call>(assign->value_), "tile.transpose")) {
      ++transposes;
    }
  }
  assert(transposes == *expected_transposes);
  const auto join = ir::As<ir::IfStmt>(body->stmts_[body->stmts_.size() - 2]);
  assert(al::EffectiveTileLayout(ir::As<ir::TileType>(join->return_vars_.front()->GetType())) ==
         (matching_branches ? al::LayoutSpec::ColMajorFlat() : al::LayoutSpec::RowMajorFlat()));
}

enum class VecPressureScope { StraightLine, ForLoop, WhileLoop, Reserved, UnmodeledGenerator };

void TestVecCopyLifetime(int64_t a_columns, int64_t b_columns, bool overlap, bool convert_b,
                         size_t expected_copies, VecPressureScope scope = VecPressureScope::StraightLine) {
  const auto span = ir::Span::unknown();
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto zero = std::make_shared<ir::ConstInt>(0, DataType::INDEX, span);
  const auto offsets = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{zero, zero}, span);
  std::vector<ir::VarPtr> params;
  std::vector<ir::ParamDirection> directions;
  std::vector<ir::StmtPtr> allocations;
  std::vector<ir::ExprPtr> arguments;
  auto make_tile = [&](const std::string& name, int64_t columns) {
    const auto type =
        std::make_shared<ir::TensorType>(std::vector<int64_t>{32, columns}, DataType::FP32, std::nullopt);
    const auto shape = std::make_shared<ir::MakeTuple>(type->shape_, span);
    auto input = std::make_shared<ir::Var>(name + "_input", type, span);
    auto output = std::make_shared<ir::Var>(name + "_output", type, span);
    params.insert(params.end(), {input, output});
    directions.insert(directions.end(), {ir::ParamDirection::InOut, ir::ParamDirection::Out});
    auto load = registry.Create("tile.load", {input, offsets, shape, shape},
                                {{"target_memory", ir::MemorySpace::Vec}}, span);
    if (scope == VecPressureScope::UnmodeledGenerator && name == "b") {
      auto diagonal = std::make_shared<ir::ConstInt>(0, DataType::INT32, span);
      load = registry.Create("tile.tri", {diagonal, shape}, {{"dtype", DataType::FP32}}, span);
    }
    auto tile = std::make_shared<ir::Var>(name, load->GetType(), span);
    auto store = registry.Create("tile.store", {tile, offsets, output}, {}, span);
    auto store_original = registry.Create("tile.store", {tile, offsets, input}, {}, span);
    for (const auto& suffix : {"_source", "_buffer"}) {
      auto alloc = registry.Create("tensor.create", {shape}, {{"dtype", DataType::FP32}}, span);
      auto gm = std::make_shared<ir::Var>(name + suffix, alloc->GetType(), span);
      allocations.push_back(std::make_shared<ir::AssignStmt>(gm, alloc, span));
      arguments.push_back(gm);
    }
    return std::array<ir::StmtPtr, 3>{std::make_shared<ir::AssignStmt>(tile, load, span),
                                      std::make_shared<ir::EvalStmt>(store, span),
                                      std::make_shared<ir::EvalStmt>(store_original, span)};
  };
  const auto [load_a, store_a, store_original_a] = make_tile("a", a_columns);
  const auto [load_b, store_b, store_original_b] = make_tile("b", b_columns);
  std::vector<ir::StmtPtr> stmts;
  if (scope == VecPressureScope::Reserved) {
    // Tile storage starts after the end of the reservation, including its explicit base.
    auto reserve =
        registry.Create("system.reserve_buffer", {},
                        {{"name", std::string("pipe")}, {"size", 8 * 1024}, {"base", 16 * 1024}}, span);
    stmts.push_back(std::make_shared<ir::EvalStmt>(reserve, span));
  }
  stmts.push_back(load_a);
  std::vector<ir::StmtPtr> uses;
  if (overlap) uses.push_back(load_b);
  uses.insert(uses.end(), {store_a, store_original_a});
  if (!overlap) uses.push_back(load_b);
  uses.insert(uses.end(), {store_b, store_original_b});
  if (scope == VecPressureScope::ForLoop || scope == VecPressureScope::WhileLoop) {
    auto body = std::make_shared<ir::ControlFlowBody>(uses, std::vector<ir::ExprPtr>{}, span);
    if (scope == VecPressureScope::ForLoop) {
      auto one = std::make_shared<ir::ConstInt>(1, DataType::INDEX, span);
      auto two = std::make_shared<ir::ConstInt>(2, DataType::INDEX, span);
      auto induction = std::make_shared<ir::Var>("i", zero->GetType(), span);
      stmts.push_back(std::make_shared<ir::ForStmt>(induction, zero, two, one, std::vector<ir::IterArgPtr>{},
                                                    body, std::vector<ir::VarPtr>{}, span));
    } else {
      auto condition = std::make_shared<ir::ConstBool>(true, span);
      stmts.push_back(std::make_shared<ir::WhileStmt>(condition, std::vector<ir::IterArgPtr>{}, body,
                                                      std::vector<ir::VarPtr>{}, span));
    }
  } else {
    stmts.insert(stmts.end(), uses.begin(), uses.end());
  }
  stmts.push_back(std::make_shared<ir::ReturnStmt>(span));
  const auto kernel = std::make_shared<ir::Function>("kernel", params, directions, std::vector<ir::TypePtr>{},
                                                     std::make_shared<ir::SeqStmts>(stmts, span), span,
                                                     ir::FunctionType::InCore);
  auto call = std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>("kernel"), arguments, span);
  allocations.push_back(std::make_shared<ir::EvalStmt>(call, span));
  allocations.push_back(std::make_shared<ir::ReturnStmt>(span));
  const auto entry = std::make_shared<ir::Function>(
      "entry", std::vector<ir::VarPtr>{}, std::vector<ir::ParamDirection>{}, std::vector<ir::TypePtr>{},
      std::make_shared<ir::SeqStmts>(allocations, span), span, ir::FunctionType::Orchestration);
  const auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel, entry}, "pressure", span);
  al::LayoutCostModel price_model;
  price_model.use_comparable_operation_costs = true;
  size_t provider_calls = 0;
  price_model.operation_cost_override = std::make_shared<const backend::OperationCostRegistry>(
      std::vector<backend::OperationCostRegistry::OpcodeRegistration>{},
      std::vector<backend::OperationCostRegistry::FamilyRegistration>{
          {backend::OperationCostFamily::Transpose, [&](const backend::OperationCostQuery& query) {
             ++provider_calls;
             const auto& src = query.inputs.front();
             const auto& dst = query.outputs.front();
             assert(src.physical_extents && dst.physical_extents);
             assert(src.physical_extents->front() == dst.physical_extents->back());
             assert(src.physical_extents->back() == dst.physical_extents->front());
             assert(src.strides_in_elements->front() == src.physical_extents->back());
             assert(dst.strides_in_elements->front() == dst.physical_extents->back());
             return SyntheticOperationPrice(12.0);
           }}});
  auto instance = al::ExtractLayoutInstance(program, price_model);
  if (scope == VecPressureScope::Reserved) {
    const auto& pipe = instance.vec_memory_regions.at(0).pipe_storage;
    assert(pipe.kind == al::VecMemoryRegion::PipeStorageKind::Authored && pipe.vec_bytes == 24 * 1024);
    assert(pipe.mat_bytes == 0);
  }
  const auto extraction_calls = provider_calls;
  assert(extraction_calls >= 2);
  if (scope == VecPressureScope::UnmodeledGenerator) {
    // B is only used by skipped stores. It still owns storage at the last modeled store of A.
    assert(!instance.FindValue("b"));
    const auto& region = instance.vec_memory_regions.at(0);
    assert(region.original_bytes.at(region.operation_positions.back()) == 32 * 4 * (a_columns + b_columns));
  }
  const auto row = al::LayoutSpec::RowMajorFlat();
  const auto col = al::LayoutSpec::ColMajorFlat();
  const auto& a_value = instance.values.at("a");
  assert(instance.cost_model.SupportsVecTileConversion(a_value, row, col));
  assert(instance.EstimateConversionCost(a_value, row, col) ==
         price_model.EstimateVecAdapterCost(a_value, col));
  assert(instance.EstimateConversionCost(a_value, col, row) ==
         price_model.EstimateVecAdapterCost(a_value, row));
  if (convert_b) {
    assert(instance.cost_model.SupportsVecTileConversion(instance.values.at("b"), row, col));
  }
  // Make the transpose free and make the store prefer it when capacity allows.
  al::LayoutAssignment preferred;
  for (auto& op : instance.operations) {
    if (op.op_name == "tile.load") {
      for (auto& cfg : op.configs) cfg.op_cost_cycles = cfg.output_layout == row ? 0 : 10000;
    }
    if (op.op_name != "tile.store") continue;
    const auto& tile = op.inputs.front();
    const auto target = op.inputs.size() == 1 && (tile == "a" || convert_b) ? col : row;
    instance.custom_conversion_costs[tile][{row, col}] = 0;
    if (instance.cost_model.SupportsVecTileConversion(instance.values.at(tile), row, col)) {
      assert(instance.EstimateConversionCost(instance.values.at(tile), row, col) == 0.0);
    }
    for (auto& cfg : op.configs) cfg.op_cost_cycles = cfg.input_layouts.front() == target ? 0 : 1000;
    const auto selected = std::find_if(op.configs.begin(), op.configs.end(),
                                       [&](const auto& cfg) { return cfg.input_layouts.front() == target; });
    assert(selected != op.configs.end());
    preferred.op_configs.emplace(op.op_id, *selected);
  }
  const auto conflicts = al::CheckVecConversionCapacity(instance, preferred);
  const size_t requested_copies = convert_b ? 2 : 1;
  assert(conflicts.size() == requested_copies - expected_copies);
  // A values-only caller can request the same copies by choosing DN for the
  // destination buffers. Check the inferred store demands before returning IR.
  al::LayoutAssignment only_buffers;
  only_buffers.value_layouts.emplace("a_buffer", al::LayoutSpec::DN());
  if (convert_b) only_buffers.value_layouts.emplace("b_buffer", al::LayoutSpec::DN());
  bool rejected = false;
  try {
    al::ApplyLayoutAssignment(program, only_buffers);
  } catch (const pypto::ValueError& e) {
    assert(std::string(e.what()).find("Vec capacity") != std::string::npos);
    rejected = true;
  }
  assert(rejected == !conflicts.empty());
  for (const auto& result : {al::SolveAutoLayout(instance), al::SolveTreewidthDP(instance),
                             al::SolveGreedy(instance), al::SolveGreedyFM(instance)}) {
    assert(result.writeback_issues.empty());
    assert(result.conversions.size() == expected_copies);
    assert(al::CheckVecConversionCapacity(instance, result.Assignment()).empty());
  }
  const auto result = al::SolveAutoLayout(instance);
  assert(al::EvaluateAssignment(instance, result.Assignment()).conversion_cost_cycles == 0.0);
  assert(provider_calls == extraction_calls);
  const auto rewritten = al::ApplyLayoutAssignment(program, result.WritebackAssignment());
  size_t transposes = 0;
  auto count = [&](auto& self, const ir::StmtPtr& stmt) -> void {
    if (const auto assign = ir::As<ir::AssignStmt>(stmt);
        assign && ir::IsOp(ir::As<ir::Call>(assign->value_), "tile.transpose")) {
      ++transposes;
    }
    for (const auto& child : al::detail::IterChildStmts(stmt)) self(self, child);
  };
  count(count, rewritten->GetFunction("kernel")->body_);
  assert(transposes == expected_copies);
}

void TestMutableVecPartialAssignment(bool project_tuple) {
  const auto span = ir::Span::unknown();
  const auto tensor =
      std::make_shared<ir::TensorType>(std::vector<int64_t>{32, 64}, DataType::FP32, std::nullopt);
  const auto zero = std::make_shared<ir::ConstInt>(0, DataType::INDEX, span);
  const auto one = std::make_shared<ir::ConstInt>(1, DataType::INDEX, span);
  ir::TensorView dn;
  dn.layout = ir::TensorLayout::DN;
  dn.stride = {one, tensor->shape_[0]};
  const auto dn_tensor = std::make_shared<ir::TensorType>(tensor->shape_, DataType::FP32, std::nullopt, dn);
  const auto input = std::make_shared<ir::Var>("input", tensor, span);
  const auto before = std::make_shared<ir::Var>("before", dn_tensor, span);
  const auto after = std::make_shared<ir::Var>("after", dn_tensor, span);
  const auto shape = std::make_shared<ir::MakeTuple>(tensor->shape_, span);
  const auto offsets = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{zero, zero}, span);
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto load = registry.Create("tile.load", {input, offsets, shape, shape},
                                    {{"target_memory", ir::MemorySpace::Vec}}, span);
  const auto tile = std::make_shared<ir::Var>("tile", load->GetType(), span);
  const auto patch = std::make_shared<ir::Var>("patch", load->GetType(), span);
  auto store = [&](const ir::VarPtr& dst) {
    return std::make_shared<ir::EvalStmt>(registry.Create("tile.store", {tile, offsets, dst}, {}, span),
                                          span);
  };
  std::vector<ir::StmtPtr> statements{std::make_shared<ir::AssignStmt>(tile, load, span),
                                      std::make_shared<ir::AssignStmt>(patch, load, span), store(before)};
  ir::VarPtr target = tile;
  if (project_tuple) {
    // A nested projection aliases only its selected tile, including through
    // a separate SSA binding of the outer tuple.
    auto pair = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{patch, tile}, span);
    auto outer = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{patch, pair}, span);
    auto tuple = std::make_shared<ir::Var>("tuple", outer->GetType(), span);
    auto tuple_alias = std::make_shared<ir::Var>("tuple_alias", outer->GetType(), span);
    auto nested = std::make_shared<ir::TupleGetItemExpr>(tuple_alias, 1, span);
    auto projection = std::make_shared<ir::TupleGetItemExpr>(nested, 1, span);
    target = std::make_shared<ir::Var>("target", projection->GetType(), span);
    statements.insert(statements.end(), {std::make_shared<ir::AssignStmt>(tuple, outer, span),
                                         std::make_shared<ir::AssignStmt>(tuple_alias, tuple, span),
                                         std::make_shared<ir::AssignStmt>(target, projection, span)});
  }
  const auto update = registry.Create("tile.assemble", {target, patch, offsets}, {}, span);
  statements.insert(statements.end(), {std::make_shared<ir::EvalStmt>(update, span), store(after),
                                       std::make_shared<ir::ReturnStmt>(span)});
  auto body = std::make_shared<ir::SeqStmts>(std::move(statements), span);
  auto kernel = std::make_shared<ir::Function>(
      "kernel", std::vector<ir::VarPtr>{input, before, after},
      std::vector<ir::ParamDirection>{ir::ParamDirection::In, ir::ParamDirection::Out,
                                      ir::ParamDirection::Out},
      std::vector<ir::TypePtr>{}, body, span, ir::FunctionType::InCore);
  auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "mutable_vec", span);
  const auto instance = al::ExtractLayoutInstance(program);
  assert(instance.values.at("tile").has_mutable_vec_backing);
  assert(!instance.values.at("patch").has_mutable_vec_backing);
  if (project_tuple) assert(instance.values.at("target").has_mutable_vec_backing);
  const auto& load_op = instance.operations.front();
  for (bool partial : {false, true}) {
    al::LayoutAssignment assignment;
    if (partial) assignment.op_configs.emplace(load_op.op_id, load_op.configs.front());
    const auto written = al::ApplyLayoutAssignment(program, assignment);
    std::vector<std::string> order;
    auto collect = [&](auto& self, const ir::StmtPtr& stmt) -> void {
      if (auto assign = ir::As<ir::AssignStmt>(stmt);
          assign && ir::IsOp(ir::As<ir::Call>(assign->value_), "tile.transpose")) {
        order.push_back("transpose");
      }
      if (auto eval = ir::As<ir::EvalStmt>(stmt)) {
        auto call = ir::As<ir::Call>(eval->expr_);
        if (ir::IsOp(call, "tile.store")) order.push_back("store");
        if (ir::IsOp(call, "tile.assemble")) order.push_back("write");
      }
      for (const auto& child : al::detail::IterChildStmts(stmt)) self(self, child);
    };
    collect(collect, written->GetFunction("kernel")->body_);
    assert((order == std::vector<std::string>{"transpose", "store", "write", "transpose", "store"}));
  }
}

void TestVecConversionPressure(bool two_slots) {
  const auto span = ir::Span::unknown();
  const auto tensor =
      std::make_shared<ir::TensorType>(std::vector<int64_t>{32, 384}, DataType::FP32, std::nullopt);
  const auto input = std::make_shared<ir::Var>("input", tensor, span);
  const auto zero = std::make_shared<ir::ConstInt>(0, DataType::INDEX, span);
  const auto offsets = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{zero, zero}, span);
  const auto dims = std::make_shared<ir::MakeTuple>(tensor->shape_, span);
  const auto& registry = ir::OpRegistry::GetInstance();
  auto load = [&]() {
    return registry.Create("tile.load", {input, offsets, dims, dims},
                           {{"target_memory", ir::MemorySpace::Vec}}, span);
  };
  auto load_a = load();
  auto load_b = load();
  auto first_type = load_a->GetType();
  if (two_slots) {
    auto base = std::make_shared<ir::Var>("pingpong", ir::GetPtrType(), span);
    auto slot = std::make_shared<ir::ConstInt>(1, DataType::INDEX, span);
    auto binding = std::make_shared<ir::MemRef>("pingpong", base, zero, 0, span, true, 2, slot);
    first_type = ir::CloneTypeWithMemRef(first_type, binding);
  }
  auto a = std::make_shared<ir::Var>("a", first_type, span);
  auto b = std::make_shared<ir::Var>("b", load_b->GetType(), span);
  auto add = registry.Create("tile.add", {a, b}, {}, span);
  auto sum = std::make_shared<ir::Var>("sum", add->GetType(), span);
  auto body = std::make_shared<ir::SeqStmts>(
      std::vector<ir::StmtPtr>{std::make_shared<ir::AssignStmt>(a, load_a, span),
                               std::make_shared<ir::AssignStmt>(b, load_b, span),
                               std::make_shared<ir::AssignStmt>(sum, add, span),
                               std::make_shared<ir::ReturnStmt>(span)},
      span);
  auto kernel = std::make_shared<ir::Function>(
      "pressure", std::vector<ir::VarPtr>{input}, std::vector<ir::ParamDirection>{ir::ParamDirection::In},
      std::vector<ir::TypePtr>{}, body, span, ir::FunctionType::InCore);
  const auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "pressure", span);
  const auto instance = al::ExtractLayoutInstance(program);
  const auto& first = instance.values.at("a");
  const auto& second = instance.values.at("b");
  const auto rm = al::LayoutSpec::RowMajorFlat();
  const auto cm = al::LayoutSpec::ColMajorFlat();
  // Each 48 KiB conversion needs both a destination and scratch. It fits
  // with one live original tile, but exceeds Vec capacity with two.
  assert(instance.cost_model.SupportsVecTileConversion(first, rm, cm) == !two_slots);
  assert(!instance.cost_model.SupportsVecTileConversion(second, rm, cm));
}

void TestSubviewStore(bool narrowed_pitch, bool project_tuple = false, bool inline_store = false) {
  const auto span = ir::Span::unknown();
  const auto source_dims = narrowed_pitch ? std::vector<int64_t>{16, 64} : std::vector<int64_t>{32, 32};
  const auto source_type = std::make_shared<ir::TensorType>(source_dims, DataType::INT32, std::nullopt);
  const auto dest_type =
      std::make_shared<ir::TensorType>(std::vector<int64_t>{16, 64}, DataType::INT32, std::nullopt);
  const auto source = std::make_shared<ir::Var>("source", source_type, span);
  const auto dest = std::make_shared<ir::Var>("dest", dest_type, span);
  auto tuple = [&](int64_t first, int64_t second) {
    return std::make_shared<ir::MakeTuple>(
        std::vector<ir::ExprPtr>{std::make_shared<ir::ConstInt>(first, DataType::INDEX, span),
                                 std::make_shared<ir::ConstInt>(second, DataType::INDEX, span)},
        span);
  };
  const auto offsets = tuple(0, 0);
  const auto source_shape = tuple(source_dims[0], source_dims[1]);
  const auto slice_shape = tuple(16, 32);
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto load = registry.Create("tile.load", {source, offsets, source_shape, source_shape},
                                    {{"target_memory", ir::MemorySpace::Vec}}, span);
  const auto tile = std::make_shared<ir::Var>("backing_tile", load->GetType(), span);
  const auto slice = registry.Create("tile.slice", {tile, slice_shape, offsets}, {}, span);
  const auto slice_var = std::make_shared<ir::Var>("first_view", slice->GetType(), span);
  const auto nested = registry.Create("tile.slice", {slice_var, slice_shape, offsets}, {}, span);
  const auto nested_var = std::make_shared<ir::Var>("nested_view", nested->GetType(), span);
  std::vector<ir::StmtPtr> stmts{std::make_shared<ir::AssignStmt>(tile, load, span),
                                 std::make_shared<ir::AssignStmt>(slice_var, slice, span),
                                 std::make_shared<ir::AssignStmt>(nested_var, nested, span)};
  ir::VarPtr source_view = nested_var;
  ir::ExprPtr inline_view;
  if (project_tuple) {
    auto pair = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{tile, nested_var}, span);
    auto pair_var = std::make_shared<ir::Var>("pair", pair->GetType(), span);
    stmts.push_back(std::make_shared<ir::AssignStmt>(pair_var, pair, span));
    auto projection = std::make_shared<ir::TupleGetItemExpr>(pair_var, 1, span);
    inline_view = projection;
    source_view = std::make_shared<ir::Var>("projected_view", projection->GetType(), span);
    stmts.push_back(std::make_shared<ir::AssignStmt>(source_view, projection, span));
  }
  const auto store = registry.Create("tile.store", {source_view, offsets, dest}, {}, span);
  stmts.push_back(std::make_shared<ir::EvalStmt>(store, span));
  if (project_tuple) {
    auto move = registry.Create(
        "tile.move", {source_view},
        {{"target_memory", ir::MemorySpace::Vec}, {"blayout", ir::TileLayout::col_major}}, span);
    stmts.push_back(std::make_shared<ir::AssignStmt>(
        std::make_shared<ir::Var>("moved", move->GetType(), span), move, span));
    // A later read through an inline projection keeps the entire backing live.
    // An inline store also observes its destination's declared format.
    auto inline_read = inline_store ? registry.Create("tile.store", {inline_view, offsets, dest}, {}, span)
                                    : registry.Create("tile.read", {inline_view, offsets}, {}, span);
    stmts.push_back(std::make_shared<ir::EvalStmt>(inline_read, span));
  }
  stmts.push_back(std::make_shared<ir::ReturnStmt>(span));
  const auto kernel_body = std::make_shared<ir::SeqStmts>(std::move(stmts), span);
  const auto kernel = std::make_shared<ir::Function>(
      "store_view", std::vector<ir::VarPtr>{source, dest},
      std::vector<ir::ParamDirection>{ir::ParamDirection::In, ir::ParamDirection::Out},
      std::vector<ir::TypePtr>{}, kernel_body, span, ir::FunctionType::InCore);
  const auto create = registry.Create("tensor.create", {tuple(16, 64)}, {{"dtype", DataType::INT32}}, span);
  const auto buffer = std::make_shared<ir::Var>("buffer", create->GetType(), span);
  const auto input = std::make_shared<ir::Var>("input", source_type, span);
  const auto call = std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>("store_view"),
                                               std::vector<ir::ExprPtr>{input, buffer}, span);
  const auto entry_body = std::make_shared<ir::SeqStmts>(
      std::vector<ir::StmtPtr>{std::make_shared<ir::AssignStmt>(buffer, create, span),
                               std::make_shared<ir::EvalStmt>(call, span),
                               std::make_shared<ir::ReturnStmt>(span)},
      span);
  const auto entry = std::make_shared<ir::Function>(
      "entry", std::vector<ir::VarPtr>{input}, std::vector<ir::ParamDirection>{ir::ParamDirection::In},
      std::vector<ir::TypePtr>{}, entry_body, span, ir::FunctionType::Orchestration);
  const auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel, entry}, "subview_store", span);

  const auto instance = al::ExtractLayoutInstance(program, {}, {});
  assert(instance.values.at("first_view").is_strided_subview == narrowed_pitch);
  assert(instance.values.at("nested_view").is_strided_subview == narrowed_pitch);
  // Neither slice releases its backing or allocates a second tile. The
  // conversion after each named view sees the same remaining Vec storage.
  const auto& backing_headroom = instance.values.at("backing_tile").vec_conversion_headroom;
  assert(backing_headroom.has_value());
  assert(instance.values.at("first_view").vec_conversion_headroom == backing_headroom);
  assert(instance.values.at("nested_view").vec_conversion_headroom == backing_headroom);
  if (project_tuple) {
    const auto& view = instance.values.at("projected_view");
    assert(view.is_vec_slice && view.is_strided_subview == narrowed_pitch);
    assert(view.vec_conversion_headroom == backing_headroom);
    assert(!instance.values.at("backing_tile").is_strided_subview);
    assert(instance.vec_memory_regions.front().original_bytes.back() ==
           instance.values.at("backing_tile").ByteSize());
    const auto& move = instance.operations.back();
    assert(move.op_name == "tile.move");
    const bool offers_transpose = std::any_of(move.configs.begin(), move.configs.end(), [](const auto& cfg) {
      return cfg.input_layouts.front() == al::LayoutSpec::RowMajorFlat() &&
             cfg.output_layout == al::LayoutSpec::ColMajorFlat();
    });
    assert(offers_transpose == !narrowed_pitch);
  }
  const auto result = al::SolveAutoLayout(instance);
  // DN makes the write contiguous, but requires a compact column-major tile.
  // An equal-pitch window can convert as before. A nested view of a narrowed
  // pitch inherits the original stride even with the same shape as its parent.
  const bool choose_dn = !narrowed_pitch && !inline_store;
  const auto expected_layout = choose_dn ? al::LayoutSpec::DN() : al::LayoutSpec::ND();
  assert(result.Assignment().value_layouts.at("buffer") == expected_layout);
  assert(result.conversions.size() == (choose_dn ? 1 : 0));
}

void TestVecLoopConversions(bool column_carry, int64_t trip_count, bool while_loop = false,
                            bool column_input = false) {
  const auto span = ir::Span::unknown();
  auto index = [&](int64_t value) { return std::make_shared<ir::ConstInt>(value, DataType::INDEX, span); };
  const auto shape = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{index(32), index(32)}, span);
  const auto offsets = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{index(0), index(0)}, span);
  const std::vector<int64_t> dims{32, 32};
  const auto input_type = std::make_shared<ir::TensorType>(
      dims, DataType::FP32, std::nullopt,
      column_input
          ? std::optional<ir::TensorView>(ir::TensorView(std::vector<int64_t>{1, 32}, ir::TensorLayout::DN))
          : std::nullopt);
  const auto input = std::make_shared<ir::Var>("input", input_type, span);
  const auto& registry = ir::OpRegistry::GetInstance();
  auto bind = [&](const std::string& name, const ir::CallPtr& call) {
    auto var = std::make_shared<ir::Var>(name, call->GetType(), span);
    return std::make_shared<ir::AssignStmt>(var, call, span);
  };
  const auto seed = bind("seed", registry.Create("tile.load", {input, offsets, shape, shape},
                                                 {{"target_memory", ir::MemorySpace::Vec}}, span));
  const auto initializer =
      column_carry ? bind("column", registry.Create("tile.transpose_view", {seed->var_}, {}, span)) : seed;
  const auto carried_type = initializer->var_->GetType();
  const auto iter = std::make_shared<ir::IterArg>("carry", carried_type, initializer->var_, span);
  const auto result = std::make_shared<ir::Var>("exit", carried_type, span);
  const auto scale = std::make_shared<ir::ConstFloat>(2.0, DataType::FP32, span);
  auto mul = [&](const ir::VarPtr& tile, const std::string& name) {
    return bind(name, registry.Create("tile.muls", {tile, scale}, {}, span));
  };
  const auto next = mul(iter, "next");
  const auto result_use = mul(result, "result_use");
  std::vector<ir::IterArgPtr> iter_args{iter};
  std::vector<ir::VarPtr> results{result};
  std::vector<ir::ExprPtr> yielded{next->var_};
  ir::ExprPtr condition;
  if (while_loop) {
    const auto start = std::make_shared<ir::ConstBool>(trip_count != 0, span);
    auto flag = std::make_shared<ir::IterArg>("flag", start->GetType(), start, span);
    iter_args.push_back(flag);
    results.push_back(std::make_shared<ir::Var>("flag_exit", start->GetType(), span));
    yielded.push_back(std::make_shared<ir::ConstBool>(false, span));
    condition = trip_count == 0 ? ir::ExprPtr(start) : ir::ExprPtr(flag);
  }
  const auto loop_body = std::make_shared<ir::ControlFlowBody>(std::vector<ir::StmtPtr>{next}, yielded, span);
  ir::StmtPtr loop;
  if (while_loop) {
    loop = std::make_shared<ir::WhileStmt>(condition, iter_args, loop_body, results, span);
  } else {
    auto induction = std::make_shared<ir::Var>("i", index(0)->GetType(), span);
    loop = std::make_shared<ir::ForStmt>(induction, index(0), index(trip_count), index(1), iter_args,
                                         loop_body, results, span);
  }
  std::vector<ir::StmtPtr> stmts{seed};
  if (column_carry) stmts.push_back(initializer);
  stmts.insert(stmts.end(), {loop, result_use, std::make_shared<ir::ReturnStmt>(span)});
  auto kernel = std::make_shared<ir::Function>(
      "vec_loop", std::vector<ir::VarPtr>{input}, std::vector<ir::ParamDirection>{ir::ParamDirection::In},
      std::vector<ir::TypePtr>{}, std::make_shared<ir::SeqStmts>(stmts, span), span,
      ir::FunctionType::InCore);
  const auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "vec_loop", span);
  const auto instance = al::ExtractLayoutInstance(program);
  const auto row = al::LayoutSpec::RowMajorFlat();
  const auto col = al::LayoutSpec::ColMajorFlat();
  const auto carried_layout = column_carry ? col : row;
  const auto& entry = instance.values.at("carry");
  const auto& exit = instance.values.at("exit");
  assert(entry.conversion_invocations == trip_count);
  assert(exit.conversion_invocations == 1);
  const auto solution = al::SolveAutoLayout(instance);
  assert(solution.writeback_issues.empty());
  assert(solution.Assignment().value_layouts.at("carry") == carried_layout);
  assert(solution.Assignment().value_layouts.at("exit") == carried_layout);

  const auto rewritten = al::ApplyLayoutAssignment(program, solution.WritebackAssignment());
  int64_t emitted_inside = 0;
  int64_t emitted_outside = 0;
  auto layout_of = [](const ir::ExprPtr& expr) {
    return al::EffectiveTileLayout(ir::As<ir::TileType>(expr->GetType()));
  };
  auto count_transposes = [&](auto& self, const ir::StmtPtr& stmt, bool inside) -> void {
    auto check_loop = [&](const auto& rewritten_loop) {
      assert(layout_of(rewritten_loop->iter_args_[0]->initValue_) == carried_layout);
      assert(layout_of(rewritten_loop->iter_args_[0]) == carried_layout);
      assert(layout_of(rewritten_loop->return_vars_[0]) == carried_layout);
      assert(layout_of(rewritten_loop->body_->yield_values_[0]) == carried_layout);
      self(self, rewritten_loop->body_->stmts_, true);
    };
    if (const auto fs = ir::As<ir::ForStmt>(stmt)) return check_loop(fs);
    if (const auto ws = ir::As<ir::WhileStmt>(stmt)) return check_loop(ws);
    if (const auto assign = ir::As<ir::AssignStmt>(stmt)) {
      if (ir::IsOp(ir::As<ir::Call>(assign->value_), "tile.transpose")) {
        ++(inside ? emitted_inside : emitted_outside);
      }
    }
    for (const auto& child : al::detail::IterChildStmts(stmt)) self(self, child, inside);
  };
  count_transposes(count_transposes, rewritten->GetFunction("vec_loop")->body_, false);
  assert(emitted_inside == (column_carry ? 2 : 0));
  assert(emitted_outside == (column_carry || column_input ? 1 : 0));
  const auto one_transpose = instance.EstimateConversionCost(instance.values.at("seed"), row, col);
  const auto expected = one_transpose * (emitted_inside * trip_count + emitted_outside);
  assert(solution.breakdown.conversion_cost_cycles == expected);
  assert(al::EvaluateAssignment(instance, solution.Assignment()).conversion_cost_cycles == expected);
}

void TestUnmodeledVecLoopConversion(bool peel_first_iteration) {
  const auto span = ir::Span::unknown();
  const auto index = [&](int64_t value) {
    return std::make_shared<ir::ConstInt>(value, DataType::INDEX, span);
  };
  const auto shape = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{index(32), index(32)}, span);
  const auto offsets = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{index(0), index(0)}, span);
  const auto dn =
      std::make_shared<ir::TensorType>(std::vector<int64_t>{32, 32}, DataType::FP32, std::nullopt,
                                       ir::TensorView(std::vector<int64_t>{1, 32}, ir::TensorLayout::DN));
  const auto output = std::make_shared<ir::Var>("output", dn, span);
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto diagonal = std::make_shared<ir::ConstInt>(0, DataType::INT32, span);
  const auto tri = registry.Create("tile.tri", {diagonal, shape}, {{"dtype", DataType::FP32}}, span);
  const auto mask = std::make_shared<ir::Var>("mask", tri->GetType(), span);
  // The generic operation first introduces the unmodeled mask to the solver.
  // The DN store requests its column-major representation.
  const auto scale = std::make_shared<ir::ConstFloat>(2.0, DataType::FP32, span);
  const auto use_mask = [&](const char* name) {
    const auto mul = registry.Create("tile.muls", {mask, scale}, {}, span);
    const auto store = registry.Create("tile.store", {mask, offsets, output}, {}, span);
    const auto scaled = std::make_shared<ir::Var>(name, mul->GetType(), span);
    return std::vector<ir::StmtPtr>{std::make_shared<ir::AssignStmt>(scaled, mul, span),
                                    std::make_shared<ir::EvalStmt>(store, span)};
  };
  std::vector<ir::StmtPtr> stmts{std::make_shared<ir::AssignStmt>(mask, tri, span)};
  if (peel_first_iteration) {
    auto first_iteration = use_mask("first_scaled");
    stmts.insert(stmts.end(), first_iteration.begin(), first_iteration.end());
  }
  constexpr int64_t trip_count = 4;
  const auto induction = std::make_shared<ir::Var>("i", index(0)->GetType(), span);
  const auto loop_body =
      std::make_shared<ir::ControlFlowBody>(use_mask("scaled"), std::vector<ir::ExprPtr>{}, span);
  stmts.push_back(std::make_shared<ir::ForStmt>(induction, index(peel_first_iteration ? 1 : 0),
                                                index(trip_count), index(1), std::vector<ir::IterArgPtr>{},
                                                loop_body, std::vector<ir::VarPtr>{}, span));
  stmts.push_back(std::make_shared<ir::ReturnStmt>(span));
  const auto kernel = std::make_shared<ir::Function>(
      "kernel", std::vector<ir::VarPtr>{output}, std::vector<ir::ParamDirection>{ir::ParamDirection::Out},
      std::vector<ir::TypePtr>{}, std::make_shared<ir::SeqStmts>(stmts, span), span,
      ir::FunctionType::InCore);
  const auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "tri_loop", span);
  const auto instance = al::ExtractLayoutInstance(program);
  const auto& value = instance.values.at("mask");
  const auto row = al::LayoutSpec::RowMajorFlat();
  const auto col = al::LayoutSpec::ColMajorFlat();
  const auto one_transpose = instance.EstimateConversionCost(value, row, col);
  const auto solution = al::SolveAutoLayout(instance);
  // Peeling changes where the mask is first registered. Both programs define
  // the mask just once and reuse its converted copy for every store.
  assert(value.conversion_invocations == 1);
  assert(solution.conversions.size() == 1);
  assert(solution.breakdown.conversion_cost_cycles == one_transpose);
  assert(al::EvaluateAssignment(instance, solution.Assignment()).conversion_cost_cycles == one_transpose);
}

void TestTransitiveParameterAlignment(bool direct_first, bool all_aligned) {
  const auto span = ir::Span::unknown();
  const auto offset_type = ir::MakeIndexConst(0)->GetType();
  const auto entry_offset = std::make_shared<ir::Var>("entry_offset", offset_type, span);
  const auto a_offset = std::make_shared<ir::Var>("a_offset", offset_type, span);
  const auto b_offset = std::make_shared<ir::Var>("b_offset", offset_type, span);
  const auto kernel_offset = std::make_shared<ir::Var>("kernel_offset", offset_type, span);

  const auto dispatch = [&](const char* callee, ir::ExprPtr offset) {
    auto call = std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>(callee),
                                           std::vector<ir::ExprPtr>{std::move(offset)}, span);
    return std::make_shared<ir::EvalStmt>(std::move(call), span);
  };
  const auto function = [&](const char* name, ir::VarPtr offset, std::vector<ir::StmtPtr> stmts,
                            ir::FunctionType type) {
    return std::make_shared<ir::Function>(name, std::vector<ir::VarPtr>{std::move(offset)},
                                          std::vector<ir::ParamDirection>{ir::ParamDirection::In},
                                          std::vector<ir::TypePtr>{},
                                          std::make_shared<ir::SeqStmts>(std::move(stmts), span), span, type);
  };
  const auto kernel =
      function("kernel", kernel_offset, {std::make_shared<ir::ReturnStmt>(span)}, ir::FunctionType::InCore);
  const auto b = function("B", b_offset, {dispatch("kernel", b_offset)}, ir::FunctionType::Opaque);
  const auto a = function("A", a_offset, {dispatch("B", a_offset)}, ir::FunctionType::Opaque);
  const auto call_b = dispatch("B", ir::MakeIndexConst(32));
  const auto call_a = dispatch("A", all_aligned ? ir::MakeIndexConst(16) : entry_offset);
  const auto entry = function(
      "entry", entry_offset,
      direct_first ? std::vector<ir::StmtPtr>{call_b, call_a} : std::vector<ir::StmtPtr>{call_a, call_b},
      ir::FunctionType::Orchestration);
  const auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{entry, a, b, kernel}, "alignment", span);
  const auto analysis = al::AnalyzeOrchestration(program);
  if (all_aligned) {
    assert(analysis.param_steps.at({"B", 0}) == 16);
    assert(analysis.param_steps.at({"kernel", 0}) == 16);
  } else {
    assert(analysis.param_steps.count({"B", 0}) == 0);
    assert(analysis.param_steps.count({"kernel", 0}) == 0);
  }
  assert(analysis.call_counts.at("kernel") == 2);
}

void TestDispatchCounts(int64_t repetitions, int64_t core_count, size_t calls_per_iteration,
                        int64_t expected) {
  const auto span = ir::Span::unknown();
  const auto start = ir::MakeIndexConst(0, span);
  const auto induction = std::make_shared<ir::Var>("i", start->GetType(), span);
  const auto kernel = std::make_shared<ir::GlobalVar>("kernel");
  std::vector<ir::StmtPtr> calls;
  for (size_t i = 0; i < calls_per_iteration; ++i) {
    auto call = std::make_shared<ir::Call>(
        kernel, std::vector<ir::ExprPtr>{}, std::vector<std::pair<std::string, std::any>>{},
        std::vector<std::pair<std::string, std::any>>{{ir::kAttrCoreNum, ir::MakeIndexConst(core_count)}},
        ir::GetUnknownType(), span);
    calls.push_back(std::make_shared<ir::EvalStmt>(std::move(call), span));
  }
  const auto loop = std::make_shared<ir::ForStmt>(
      induction, start, ir::MakeIndexConst(repetitions), ir::MakeIndexConst(1), std::vector<ir::IterArgPtr>{},
      std::make_shared<ir::ControlFlowBody>(std::move(calls), std::vector<ir::ExprPtr>{}, span),
      std::vector<ir::VarPtr>{}, span);
  const auto entry =
      std::make_shared<ir::Function>("entry", std::vector<ir::VarPtr>{}, std::vector<ir::ParamDirection>{},
                                     std::vector<ir::TypePtr>{}, loop, span, ir::FunctionType::Orchestration);
  const auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{entry}, "counts", span);
  const auto analysis = al::AnalyzeOrchestration(program);
  assert(analysis.call_counts.at("kernel") == expected);
  assert(analysis.call_sites.at("kernel").size() == 1);
  assert(analysis.call_sites.at("kernel").front().multiplicity == expected);
}

enum class VecToMatFixture {
  Unpriced,
  Mutable,
  BranchLocal,
  DynamicWindow,
  DynamicRow,
  ManualSync,
  ForcePlain,
  SingleConsumer,
  ExplicitZeroOffset,
  ExplicitDenseStride,
  ExplicitNonzeroOffset,
  ExplicitPaddedStride
};

enum class PartialInsertSource { Load, Formal, Alias, ValidityEdit };

struct PartialInsertLoop {
  ir::VarPtr induction;
  ir::ExprPtr start;
  ir::ExprPtr stop;
  ir::ExprPtr step;
};

void TestPartialInsertWindow(const ir::ExprPtr& valid_rows, int64_t cols, DataType dtype, int64_t col_offset,
                             PartialInsertSource source_kind, bool expected, int64_t rows = 64,
                             const std::optional<PartialInsertLoop>& loop = std::nullopt) {
  const auto span = ir::Span::unknown();
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto k = [](int64_t n) { return ir::MakeIndexConst(n); };
  const auto tuple = [&](int64_t a, int64_t b) {
    return std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{k(a), k(b)}, span);
  };
  const auto tensor = std::make_shared<ir::TensorType>(std::vector<int64_t>{rows, 64}, dtype, std::nullopt);
  const auto input = std::make_shared<ir::Var>("input", tensor, span);
  const int64_t parent_cols = col_offset == 16 ? 80 : 64;
  const auto target = std::make_shared<ir::Var>(
      "target",
      std::make_shared<ir::TileType>(std::vector<int64_t>{rows, parent_cols}, dtype, std::nullopt,
                                     std::nullopt, ir::MemorySpace::Mat),
      span);
  const auto validity = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{valid_rows, k(cols)}, span);
  const auto load = registry.Create("tile.load", {input, tuple(0, 0), tuple(rows, 64), validity},
                                    {{"target_memory", ir::MemorySpace::Vec}}, span);
  const auto source = std::make_shared<ir::Var>("source", load->GetType(), span);
  std::vector<ir::StmtPtr> body;
  std::vector<ir::VarPtr> params{target, source_kind == PartialInsertSource::Formal ? source : input};
  if (source_kind != PartialInsertSource::Formal)
    body.push_back(std::make_shared<ir::AssignStmt>(source, load, span));
  const auto insert = [&](const ir::VarPtr& dst) -> ir::CallPtr {
    std::vector<ir::ExprPtr> args{dst, source, tuple(0, col_offset)};
    if (col_offset + 64 > parent_cols) {
      // Exercise the route gate on pretyped IR as well as the ordinary
      // frontend, which rejects this window before extraction.
      return std::make_shared<ir::Call>(registry.GetOp("tile.assemble"), std::move(args), dst->GetType(),
                                        span);
    }
    return registry.Create("tile.assemble", args, span);
  };
  const auto first = insert(target);
  const auto next = std::make_shared<ir::Var>("next", first->GetType(), span);
  body.push_back(std::make_shared<ir::AssignStmt>(next, first, span));
  if (source_kind == PartialInsertSource::Alias) {
    const auto alias = std::make_shared<ir::Var>("alias", source->GetType(), span);
    body.push_back(std::make_shared<ir::AssignStmt>(alias, source, span));
  } else if (source_kind == PartialInsertSource::ValidityEdit) {
    body.push_back(std::make_shared<ir::EvalStmt>(
        registry.Create("tile.set_validshape", {source, valid_rows, k(cols)}, span), span));
  }
  body.push_back(std::make_shared<ir::EvalStmt>(insert(next), span));
  std::vector directions{ir::ParamDirection::InOut, ir::ParamDirection::In};
  ir::StmtPtr func_body;
  if (loop) {
    if (auto unknown_stop = ir::As<ir::Var>(loop->stop)) {
      params.push_back(unknown_stop);
      directions.push_back(ir::ParamDirection::In);
    }
    const auto loop_body =
        std::make_shared<ir::ControlFlowBody>(std::move(body), std::vector<ir::ExprPtr>{}, span);
    func_body = std::make_shared<ir::ForStmt>(loop->induction, loop->start, loop->stop, loop->step,
                                              std::vector<ir::IterArgPtr>{}, loop_body,
                                              std::vector<ir::VarPtr>{}, span);
  } else {
    func_body = std::make_shared<ir::SeqStmts>(std::move(body), span);
  }
  const auto func =
      std::make_shared<ir::Function>("insert", std::move(params), std::move(directions),
                                     std::vector<ir::TypePtr>{}, func_body, span, ir::FunctionType::AIV);
  const auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{func}, "short_insert", span);
  al::LayoutCostModel model;
  model.SetBackend(*backend::GetBackendInstance(backend::BackendType::Ascend950));
  al::LayoutWritebackBindings bindings;
  const auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings);
  size_t modeled = 0;
  size_t private_copies = 0;
  for (const auto& op : instance.operations) {
    for (const auto& cfg : op.configs) {
      if (!cfg.vec_to_mat_source) continue;
      ++modeled;
      assert(*cfg.vec_to_mat_source == 1 && !cfg.direct_nz_write);
      assert(cfg.HasSharedVecToMatPack() == cfg.local_vec_conversions.empty());
      if (cfg.HasSharedVecToMatPack()) {
        assert(cfg.required_source_input == 1);
        assert(cfg.RequiredSourceLayout() == al::LayoutSpec::RowMajorFlat());
      } else {
        assert(!cfg.required_source_input && cfg.input_layouts[1] == al::LayoutSpec::RowMajorFlat());
      }
      private_copies += cfg.local_vec_conversions.size();
      assert(cfg.ExecutionInputLayout(*cfg.vec_to_mat_source) == al::LayoutSpec::FractalNZ());
    }
  }
  assert(modeled == (expected ? 4U : 0U));
  assert(private_copies == (expected ? 2U : 0U));
  if (!expected) return;
  auto forced = model;
  forced.vec_to_mat_force = {backend::VecToMatProtocol::AivInsert, al::LayoutSpec::FractalNZRowPlusOne()};
  try {
    al::ExtractLayoutInstance(program, forced);
    assert(false && "partial padded repack must be rejected");
  } catch (const pypto::Error& error) {
    assert(std::string_view(error.what()).find("Forced Vec-to-Mat layout is unavailable") !=
           std::string_view::npos);
  }
  const auto solved = al::SolveAutoLayout(instance);
  assert(solved.conversions.size() == 1 && solved.conversions.front().consumer_op_ids.size() == 2);
  assert(al::EstimateVecPeaks(instance, solved.Assignment()).front() == 2 * rows * 64 * sizeof(uint16_t));
  const auto rewritten =
      al::detail::ApplySolvedLayout(instance, std::move(bindings), solved.WritebackAssignment());
  const auto written_body = rewritten->GetFunction("insert")->body_;
  const auto& stmts = loop ? ir::As<ir::ForStmt>(written_body)->body_->stmts_->stmts_
                           : ir::As<ir::SeqStmts>(written_body)->stmts_;
  ir::VarPtr packed;
  size_t handoffs = 0;
  for (const auto& stmt : stmts) {
    const auto assign = ir::As<ir::AssignStmt>(stmt);
    const auto eval = ir::As<ir::EvalStmt>(stmt);
    const auto call = assign ? ir::As<ir::Call>(assign->value_)
                      : eval ? ir::As<ir::Call>(eval->expr_)
                             : nullptr;
    if (call && call->HasAttr(backend::kVecToMatRepackAttr)) {
      assert(assign && !packed);
      packed = assign->var_;
      const auto type = ir::As<ir::TileType>(packed->GetType());
      const auto view = ir::tile_view_semantics::GetEffectiveTileView(*type);
      assert(al::EffectiveTileLayout(type) == al::LayoutSpec::FractalNZ());
      assert(ir::IsConstValue(type->shape_[0], rows) && ir::IsConstValue(type->shape_[1], 64));
      const auto move_input = ir::As<ir::TileType>(call->args_[0]->GetType());
      assert(ir::tile_view_semantics::ShapeExprListsEquivalent(
          view.valid_shape, ir::tile_view_semantics::GetEffectiveTileView(*move_input).valid_shape));
      assert(ir::IsConstValue(view.valid_shape[1], cols));
    }
    if (ir::IsOp(call, "tile.assemble")) {
      assert(packed && call->args_.at(1) == packed);
      ++handoffs;
    }
  }
  assert(handoffs == 2);
}

void TestPartialColumnInsert(int64_t rows, int64_t cols, DataType dtype, int64_t col_offset,
                             PartialInsertSource source_kind, bool expected) {
  TestPartialInsertWindow(ir::MakeIndexConst(rows), cols, dtype, col_offset, source_kind, expected);
}

void TestBoundedRowInserts() {
  using Source = PartialInsertSource;
  const auto span = ir::Span::unknown();
  const auto k = [](int64_t value) { return ir::MakeIndexConst(value); };
  const auto epoch = std::make_shared<ir::Var>("epoch", k(0)->GetType(), span);
  const auto q = std::make_shared<ir::Var>("q", k(0)->GetType(), span);
  const PartialInsertLoop known{epoch, k(0), k(64), k(1)};
  const auto mod = ir::MakeFloorMod(epoch, k(4), span);
  const auto phase = ir::MakeAdd(mod, k(1), span);
  const auto extent = [&](const ir::ExprPtr& count, int64_t block) {
    return ir::MakeMul(count, k(block), span);
  };
  const auto check = [&](const ir::ExprPtr& window, int64_t cols, int64_t rows, const PartialInsertLoop& loop,
                         bool expected, Source source = Source::Load) {
    TestPartialInsertWindow(window, cols, DataType::BF16, 0, source, expected, rows, loop);
  };

  TestPartialColumnInsert(32, 16, DataType::BF16, 0, Source::Load, true);
  const auto valid = extent(phase, 16);
  check(valid, 16, 64, known, true);
  check(extent(phase, 32), 16, 128, known, true);
  check(valid, 32, 64, known, false);
  check(valid, 17, 64, known, false);
  check(valid, 16, 64, {epoch, k(0), q, k(1)}, false);
  check(extent(ir::MakeAdd(ir::MakeFloorMod(q, k(4), span), k(1), span), 16), 16, 64, {epoch, k(0), q, k(1)},
        false);
  check(valid, 16, 64, {epoch, k(-2), k(64), k(1)}, false);
  check(extent(mod, 16), 16, 64, known, false);
  check(extent(phase, 8), 16, 64, known, false);
  check(ir::MakeAdd(valid, k(16), span), 16, 64, known, false);
  const auto overflow = ir::MakeAdd(epoch, k(std::numeric_limits<int64_t>::max() - 1), span);
  check(extent(ir::MakeAdd(ir::MakeFloorMod(overflow, k(4), span), k(1), span), 16), 16, 64, known, false);
  check(valid, 16, 64, known, false, Source::ValidityEdit);
}

void TestVecToMatRoutes(int64_t width, int64_t parent_width, VecToMatFixture fixture,
                        int64_t source_rows = 32) {
  const bool single = fixture == VecToMatFixture::SingleConsumer;
  const size_t destinations = single ? 1 : 2;
  const bool mutable_source = fixture == VecToMatFixture::Mutable;
  const bool branch_local = fixture == VecToMatFixture::BranchLocal;
  const bool dynamic_window = fixture == VecToMatFixture::DynamicWindow;
  const bool dynamic_row = fixture == VecToMatFixture::DynamicRow;
  const bool manual_sync = fixture == VecToMatFixture::ManualSync;
  const bool force_plain = fixture == VecToMatFixture::ForcePlain;
  const auto span = ir::Span::unknown();
  const auto& registry = ir::OpRegistry::GetInstance();
  const bool nonzero_offset = fixture == VecToMatFixture::ExplicitNonzeroOffset;
  const bool padded_stride = fixture == VecToMatFixture::ExplicitPaddedStride;
  std::optional<ir::TileView> source_view;
  if (nonzero_offset || fixture == VecToMatFixture::ExplicitZeroOffset) {
    source_view.emplace(std::vector<int64_t>{source_rows, width}, std::vector<int64_t>{},
                        ir::MakeIndexConst(nonzero_offset ? 1 : 0, span));
  } else if (padded_stride || fixture == VecToMatFixture::ExplicitDenseStride) {
    source_view.emplace(std::vector<int64_t>{source_rows, width},
                        std::vector<int64_t>{width + (padded_stride ? 16 : 0), 1}, nullptr);
  }
  const auto source_type =
      std::make_shared<ir::TileType>(std::vector<int64_t>{source_rows, width}, DataType::BF16, std::nullopt,
                                     source_view, ir::MemorySpace::Vec);
  const auto target_type = std::make_shared<ir::TileType>(
      std::vector<int64_t>{32, parent_width}, DataType::BF16, std::nullopt,
      ir::TileView({32, parent_width}, {}, nullptr, ir::TileLayout::col_major, ir::TileLayout::row_major),
      ir::MemorySpace::Mat);
  const auto source = std::make_shared<ir::Var>("source", source_type, span);
  const auto target = std::make_shared<ir::Var>("target", target_type, span);
  const auto dynamic_offset =
      std::make_shared<ir::Var>("offset", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
  const ir::ExprPtr row = dynamic_row ? ir::ExprPtr(dynamic_offset) : ir::MakeIndexConst(0, span);
  const ir::ExprPtr column =
      dynamic_window ? ir::ExprPtr(dynamic_offset) : ir::MakeIndexConst(parent_width - width, span);
  const auto offsets = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{row, column}, span);
  const auto insert = registry.Create("tile.assemble", {target, source, offsets}, span);
  const auto result = std::make_shared<ir::Var>("result", insert->GetType(), span);
  std::vector<ir::StmtPtr> body{std::make_shared<ir::AssignStmt>(result, insert, span)};
  if (manual_sync) {
    auto flag =
        registry.Create("system.set_flag", {}, {{"src_pipe", 2}, {"dst_pipe", 3}, {"event_id", 0}}, span);
    body.insert(body.begin(), std::make_shared<ir::EvalStmt>(flag, span));
  }
  if (mutable_source) {
    const auto alias = std::make_shared<ir::Var>("alias", source_type, span);
    body.push_back(std::make_shared<ir::AssignStmt>(alias, source, span));
    const auto write = registry.Create(
        "tile.write", {alias, offsets, std::make_shared<ir::ConstFloat>(1.0, DataType::BF16, span)}, span);
    body.push_back(std::make_shared<ir::EvalStmt>(write, span));
  }
  // Separate Call identities mirror the two ordinary uses of the same source.
  if (!single) {
    body.push_back(std::make_shared<ir::EvalStmt>(
        registry.Create("tile.assemble", {result, source, offsets}, span), span));
  }
  ir::StmtPtr statements = std::make_shared<ir::SeqStmts>(std::move(body), span);
  if (branch_local) {
    auto condition = std::make_shared<ir::ConstBool>(true, span);
    auto then_body = std::make_shared<ir::ControlFlowBody>(ir::As<ir::SeqStmts>(statements),
                                                           std::vector<ir::ExprPtr>{}, span);
    statements = std::make_shared<ir::IfStmt>(
        condition, then_body, std::make_shared<ir::ControlFlowBody>(span), std::vector<ir::VarPtr>{}, span);
  }
  std::vector<ir::VarPtr> formals{source, target};
  std::vector<ir::ParamDirection> directions{ir::ParamDirection::In, ir::ParamDirection::InOut};
  if (dynamic_window || dynamic_row) {
    formals.push_back(dynamic_offset);
    directions.push_back(ir::ParamDirection::In);
  }
  const auto kernel =
      std::make_shared<ir::Function>("handoff", std::move(formals), std::move(directions),
                                     std::vector<ir::TypePtr>{}, statements, span, ir::FunctionType::AIV);
  const auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "handoff_test", span);

  al::LayoutCostModel model;
  model.SetBackend(*pypto::backend::GetBackendInstance(pypto::backend::BackendType::Ascend950));
  model.record_operation_costs = true;
  if (force_plain) {
    model.vec_to_mat_force = {pypto::backend::VecToMatProtocol::AivInsert, al::LayoutSpec::FractalNZ()};
  }
  al::LayoutWritebackBindings bindings;
  const auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings);
  if (dynamic_row) {
    size_t handoffs = 0;
    for (const auto& op : instance.operations) {
      if (op.op_name != "tile.assemble") continue;
      ++handoffs;
      std::set<ir::CompactMode> pitches;
      for (const auto& cfg : op.configs) {
        assert(cfg.vec_to_mat_source == 1);
        assert(cfg.ExecutionInputLayout(1).IsVecToMatNz());
        pitches.insert(cfg.ExecutionInputLayout(1).compact);
      }
      assert(pitches == (std::set<ir::CompactMode>{ir::CompactMode::null, ir::CompactMode::row_plus_one}));
    }
    assert(handoffs == destinations);
    return;
  }
  if (dynamic_window || manual_sync || nonzero_offset || padded_stride) {
    for (const auto& op : instance.operations) {
      for (const auto& config : op.configs) assert(!config.vec_to_mat_source);
    }
    return;
  }
  const bool can_direct = width == 16 && parent_width == 16 && !force_plain;
  const auto solution = al::SolveTreewidthDP(instance);
  auto unobserved = model;
  unobserved.record_operation_costs = false;
  const auto baseline = al::ExtractLayoutInstance(program, unobserved);
  assert(baseline.operations.size() == instance.operations.size());
  for (size_t i = 0; i < baseline.operations.size(); ++i) {
    assert(baseline.operations[i].configs == instance.operations[i].configs);
  }
  const auto flat = al::LayoutSpec::RowMajorFlat();
  const auto plain = al::LayoutSpec::FractalNZ();
  std::vector<al::LayoutSpec> chosen;
  size_t private_copies = 0;
  for (const auto& op : instance.operations) {
    if (op.op_name != "tile.assemble") continue;
    const auto& selected = solution.WritebackAssignment().op_configs.at(op.op_id);
    assert(selected.vec_to_mat_source == 1);
    if (selected.HasSharedVecToMatPack()) {
      assert(selected.required_source_input == 1 && selected.RequiredSourceLayout() == flat);
    } else {
      assert(!selected.required_source_input && selected.input_layouts[1] == flat);
    }
    chosen.push_back(selected.ExecutionInputLayout(1));
    if (can_direct)
      assert(chosen.back() == flat);
    else if (force_plain)
      assert(chosen.back() == plain);
    else
      assert(chosen.back().IsVecToMatNz());
    if ((mutable_source || branch_local) && chosen.back().IsVecToMatNz()) {
      assert(selected.local_vec_conversions.size() == 1);
    }
    private_copies += selected.local_vec_conversions.size();
    using Repack = al::VecToMatCost::Repack;
    size_t receipts = 0;
    for (const auto& r : instance.operation_cost_diagnostics) {
      if (r.key != op.op_id || !r.vec_to_mat_cost) continue;
      ++receipts;
      const auto& cfg = op.configs.at(*r.config_index);
      const auto& cost = *r.vec_to_mat_cost;
      const auto placement = !cfg.ExecutionInputLayout(1).IsVecToMatNz() ? Repack::None
                             : cfg.local_vec_conversions.empty()         ? Repack::Shared
                                                                         : Repack::Private;
      assert(cost.repack == placement);
      assert(std::abs(cost.TotalCycles() - cfg.op_cost_cycles) < 1e-9);
      if (placement == Repack::Shared) assert(cost.repack_cycles == 0);
    }
    assert(receipts == op.configs.size());
  }
  assert(chosen.size() == destinations);
  const size_t shared_copies = solution.conversions.size();
  if (mutable_source || branch_local || can_direct) assert(shared_copies == 0);
  const auto rewritten =
      al::detail::ApplySolvedLayout(instance, std::move(bindings), solution.WritebackAssignment());
  // Writeback must feed the exact converted tile into both the assignment and
  // the effect statement. Check the typed operands and number of repack moves.
  auto rewritten_body = rewritten->GetFunction("handoff")->body_;
  if (const auto branch = ir::As<ir::IfStmt>(rewritten_body)) rewritten_body = branch->then_body_->stmts_;
  // A single direct insert canonicalizes to one statement.
  assert(single || ir::As<ir::SeqStmts>(rewritten_body));
  size_t repacks = 0;
  size_t rewritten_handoffs = 0;
  const auto scan = [&](auto& self, const ir::StmtPtr& stmt) -> void {
    if (auto seq = ir::As<ir::SeqStmts>(stmt)) {
      for (const auto& child : seq->stmts_) self(self, child);
      return;
    }
    auto assign = ir::As<ir::AssignStmt>(stmt);
    auto eval = ir::As<ir::EvalStmt>(stmt);
    const auto call = ir::As<ir::Call>(assign ? assign->value_ : eval ? eval->expr_ : nullptr);
    if (ir::IsOp(call, "tile.move")) ++repacks;
    if (!ir::IsOp(call, "tile.assemble")) return;
    assert(al::EffectiveTileLayout(ir::As<ir::TileType>(call->args_[1]->GetType())) ==
           chosen.at(rewritten_handoffs++));
  };
  scan(scan, rewritten_body);
  assert(rewritten_handoffs == destinations);
  assert(repacks == private_copies + shared_copies);
}

void TestProjectedVecToMatSource(bool insert, bool slice) {
  const auto span = ir::Span::unknown();
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto shape = [&](int64_t rows, int64_t cols) {
    return std::make_shared<ir::MakeTuple>(
        std::vector<ir::ExprPtr>{ir::MakeIndexConst(rows, span), ir::MakeIndexConst(cols, span)}, span);
  };
  const auto zero = shape(0, 0);
  const auto tensor =
      std::make_shared<ir::Var>("input",
                                std::make_shared<ir::TensorType>(std::vector<int64_t>{32, slice ? 64 : 32},
                                                                 DataType::BF16, std::nullopt),
                                span);
  const auto target = std::make_shared<ir::Var>(
      "target",
      std::make_shared<ir::TileType>(std::vector<int64_t>{32, 32}, DataType::BF16, std::nullopt, std::nullopt,
                                     ir::MemorySpace::Mat),
      span);
  std::vector<ir::StmtPtr> body;
  const auto bind = [&](const std::string& name, const ir::ExprPtr& expr) {
    auto var = std::make_shared<ir::Var>(name, expr->GetType(), span);
    body.push_back(std::make_shared<ir::AssignStmt>(var, expr, span));
    return var;
  };
  const auto dims = shape(32, slice ? 64 : 32);
  auto source = bind("loaded", registry.Create("tile.load", {tensor, zero, dims, dims},
                                               {{"target_memory", ir::MemorySpace::Vec}}, span));
  if (slice) source = bind("slice", registry.Create("tile.slice", {source, shape(32, 32), zero}, {}, span));
  const auto tuple = bind("tuple", std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{source}, span));
  const auto projected = bind("projected", std::make_shared<ir::TupleGetItemExpr>(tuple, 0, span));
  const auto handoff =
      insert ? registry.Create("tile.assemble", {target, projected, zero}, span)
             : registry.Create("tile.move", {projected}, {{"target_memory", ir::MemorySpace::Mat}}, span);
  bind("mat", handoff);
  const auto kernel = std::make_shared<ir::Function>(
      "kernel", std::vector<ir::VarPtr>{tensor, target},
      std::vector<ir::ParamDirection>{ir::ParamDirection::In, ir::ParamDirection::InOut},
      std::vector<ir::TypePtr>{}, std::make_shared<ir::SeqStmts>(std::move(body), span), span,
      insert ? ir::FunctionType::AIV : ir::FunctionType::InCore);
  const auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "projected", span);
  al::LayoutCostModel model;
  model.SetBackend(*pypto::backend::GetBackendInstance(pypto::backend::BackendType::Ascend950));
  al::LayoutWritebackBindings bindings;
  const auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings);
  const auto& op = instance.operations.back();
  assert(op.op_name == handoff->op_->name_ && !op.configs.empty());
  for (const auto& cfg : op.configs) assert(cfg.vec_to_mat_source.has_value() == !slice);
  if (slice) {
    // Both pitches passed local enumeration for the projected descriptor,
    // but the resolved backing cannot supply the cheaper padded pack.
    assert(op.configs.size() == 1 && op.configs.front().notes == "Backend Vec-to-Mat transfer");
    const auto& input = instance.values.at(op.inputs[insert ? 1 : 0]);
    const auto& output = instance.values.at(op.output);
    const auto transfer = al::detail::EstimateVecToMatTransfer(model, input, output, false).TotalCycles();
    const auto plain = model.EstimateVecToMatPackCost(input, al::LayoutSpec::FractalNZ());
    const auto padded = model.EstimateVecToMatPackCost(input, al::LayoutSpec::FractalNZRowPlusOne());
    assert(padded < plain && op.configs.front().op_cost_cycles == transfer + plain);
  }
  const auto solution = al::SolveAutoLayout(instance);
  const auto written =
      al::detail::ApplySolvedLayout(instance, std::move(bindings), solution.WritebackAssignment());
  const auto seq = ir::As<ir::SeqStmts>(written->GetFunction("kernel")->body_);
  const auto result = ir::As<ir::Call>(ir::As<ir::AssignStmt>(seq->stmts_.back())->value_);
  assert(result->HasAttr(pypto::backend::kVecToMatSourceSelectedAttr) == !slice);
}

void TestAuthoredFp8RowPlusOnePressure() {
  const auto span = ir::Span::unknown();
  const auto fp8_type = std::make_shared<ir::TileType>(
      std::vector<int64_t>{32, 32}, DataType::FP8E4M3FN, std::nullopt,
      ir::TileView(std::vector<int64_t>{}, {}, nullptr, ir::TileLayout::col_major, ir::TileLayout::row_major,
                   512, ir::PadValue::null, ir::CompactMode::row_plus_one),
      ir::MemorySpace::Vec);
  const auto fp8 = std::make_shared<ir::Var>("fp8", fp8_type, span);
  const auto fp8_move = ir::OpRegistry::GetInstance().Create("tile.move", {fp8},
                                                             {{"target_memory", ir::MemorySpace::Vec}}, span);
  const auto result = std::make_shared<ir::Var>("result", fp8_move->GetType(), span);
  const auto body = std::make_shared<ir::AssignStmt>(result, fp8_move, span);
  const auto kernel = std::make_shared<ir::Function>(
      "authored_fp8", std::vector<ir::VarPtr>{fp8}, std::vector<ir::ParamDirection>{ir::ParamDirection::In},
      std::vector<ir::TypePtr>{}, body, span, ir::FunctionType::AIV);
  const auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "authored_fp8_test", span);
  al::LayoutCostModel model;
  model.SetBackend(*pypto::backend::GetBackendInstance(pypto::backend::BackendType::Ascend950));
  const auto instance = al::ExtractLayoutInstance(program, model);
  const auto& source = instance.values.at(instance.operations.front().inputs.front());
  assert(source.PhysicalVecByteSize(source.current_layout) == 1056);
  assert(!source.vec_to_mat_repack_pitches.plain && !source.vec_to_mat_repack_pitches.row_plus_one);
  assert(!instance.vec_memory_regions.empty());
}

void TestIndependentVecToMatCapabilities() {
  using Memory = ir::MemorySpace;
  using Transfer = backend::VecToMatTransfer;
  using Handoff = backend::VecToMatHandoff;
  auto spec = backend::GetAscend950LayoutSpec();
  spec.vec_to_mat = {};
  spec.vec_to_mat.unsplit_fifo.nz.plain = true;

  ir::TileView nz = backend::MatFifoView(ir::TileView{});
  auto padded = nz;
  padded.compact = ir::CompactMode::row_plus_one;
  const std::vector<int64_t> shape{32, 64};
  const ir::TileType vec(shape, DataType::BF16, std::nullopt, nz, Memory::Vec);
  const ir::TileType vec_padded(shape, DataType::BF16, std::nullopt, padded, Memory::Vec);
  const ir::TileType mat(shape, DataType::BF16, std::nullopt, nz, Memory::Mat);
  const ir::TileType joined(std::vector<int64_t>{64, 64}, DataType::BF16, std::nullopt, nz, Memory::Mat);
  const ir::TileType fp8_vec(shape, DataType::FP8E4M3FN, std::nullopt, nz, Memory::Vec);
  const ir::TileType fp8_mat(shape, DataType::FP8E4M3FN, std::nullopt, nz, Memory::Mat);
  const auto zero = ir::MakeIndexConst(0);
  const ir::MakeTuple offsets({zero, zero}, ir::Span::unknown());

  assert(backend::ClassifyVecToMatFifoHandoff(spec, vec, mat) == Handoff::DirectNZ);
  assert(backend::ClassifyVecToMatFifoHandoff(spec, vec_padded, mat) == Handoff::Unsupported);
  assert(backend::ClassifyVecToMatFifoHandoff(spec, fp8_vec, fp8_mat) == Handoff::Unsupported);
  assert(backend::ClassifyVecToMatHandoff(spec, vec, mat, offsets) == Handoff::Unsupported);
  spec.vec_to_mat.aiv_insert.nz.row_plus_one = true;
  assert(backend::ClassifyVecToMatHandoff(spec, vec_padded, mat, offsets) == Handoff::DirectNZ);
  assert(backend::ClassifyVecToMatHandoff(spec, vec, mat, offsets) == Handoff::Unsupported);
  assert(!backend::SupportsVecToMatRegisterProducer(spec, DataType::BF16));
  spec.vec_to_mat.register_producer = true;
  assert(backend::SupportsVecToMatRegisterProducer(spec, DataType::BF16));
  assert(!backend::SupportsVecToMatRegisterProducer(spec, DataType::FP8E4M3FN));

  const auto accepts = [&](Transfer transfer, const ir::TileType& src) {
    return backend::AcceptsSplitFifoSource(spec, transfer, src, joined);
  };
  spec.vec_to_mat.split_gather.nz.row_plus_one = true;
  spec.vec_to_mat.split_fifo.nz.plain = true;
  assert(accepts(Transfer::SplitFifo, vec));
  assert(!accepts(Transfer::SplitGather, vec));
  assert(!accepts(Transfer::SplitGather, vec_padded));
  spec.vec_to_mat.split_fifo.nz.row_plus_one = true;
  assert(accepts(Transfer::SplitFifo, vec_padded));
  assert(accepts(Transfer::SplitGather, vec_padded));

  al::LayoutCostModel model;
  model.SetBackend(*backend::GetBackendInstance(backend::BackendType::Ascend950));
  const auto flat = al::LayoutSpec::RowMajorFlat();
  al::ValueNode value{"a", shape, DataType::BF16, Memory::Vec, flat, {flat}};
  value.vec_to_mat_repack_pitches.plain = true;
  assert(model.SupportsVecTileConversion(value, flat, al::LayoutSpec::FractalNZ()));
  assert(!model.SupportsVecTileConversion(value, flat, al::LayoutSpec::FractalNZRowPlusOne()));
}

// A pad value is immaterial only when every lane in a single flat FIFO panel is valid.
void TestFullPanelFifoPadding() {
  namespace backend = pypto::backend;
  const auto tile = [](ir::MemorySpace space, int64_t valid_rows) {
    ir::TileView view;
    view.valid_shape = {ir::MakeIndexConst(valid_rows), ir::MakeIndexConst(16)};
    view.pad = ir::PadValue::min;
    if (space == ir::MemorySpace::Mat) view = backend::MatFifoView(view);
    return std::make_shared<ir::TileType>(std::vector<int64_t>{16, 16}, DataType::BF16, std::nullopt, view,
                                          space);
  };
  const auto src = tile(ir::MemorySpace::Vec, 16);
  const auto left = tile(ir::MemorySpace::Left, 16);
  const auto fifo = backend::ResolveVecToMatBoundary(backend::GetAscend950LayoutSpec(), src, left);
  assert(fifo && fifo->Classify(*src) == backend::VecToMatHandoff::DirectND);
  assert(fifo->CanTransferWithoutRepack(fifo->Classify(*src), true));
  assert(!fifo->CanTransferWithoutRepack(fifo->Classify(*src), false));
  assert(fifo->Classify(*tile(ir::MemorySpace::Vec, 8)) == backend::VecToMatHandoff::Unsupported);
  assert(!backend::ResolveVecToMatBoundary(backend::GetAscend910LayoutSpec(), src, left));
  const auto zero = ir::MakeIndexConst(0);
  const auto offsets =
      std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{zero, zero}, ir::Span::unknown());
  const auto insert = backend::ResolveVecToMatBoundary(backend::GetAscend950LayoutSpec(), src,
                                                       tile(ir::MemorySpace::Mat, 16), offsets);
  assert(insert && insert->Classify(*src) == backend::VecToMatHandoff::Unsupported);
  assert(!backend::ResolveVecToMatBoundary(backend::GetAscend950LayoutSpec(), src, left, offsets));

  // A full multi-panel handoff may repack even when a prior fillpad
  // propagated a padding value. Both boxed pitches read all logical lanes.
  const auto& spec = backend::GetAscend950LayoutSpec();
  ir::TileView view;
  view.pad = ir::PadValue::min;
  const std::vector<int64_t> shape{32, 128};
  const ir::TileType mat(shape, DataType::BF16, std::nullopt, std::nullopt, ir::MemorySpace::Mat);
  const ir::TileType flat(shape, DataType::BF16, std::nullopt, view, ir::MemorySpace::Vec);
  assert(backend::ClassifyVecToMatFifoHandoff(spec, flat, mat) == backend::VecToMatHandoff::RepackNZ);
  assert(backend::ClassifyVecToMatHandoff(spec, flat, mat, *offsets) ==
         backend::VecToMatHandoff::Unsupported);
  view.blayout = ir::TileLayout::col_major;
  view.slayout = ir::TileLayout::row_major;
  for (const auto compact : {ir::CompactMode::null, ir::CompactMode::row_plus_one}) {
    view.compact = compact;
    const ir::TileType boxed(shape, DataType::BF16, std::nullopt, view, ir::MemorySpace::Vec);
    assert(backend::ClassifyVecToMatFifoHandoff(spec, boxed, mat) == backend::VecToMatHandoff::DirectNZ);
    // RowPlusOne rejects a partial valid shape in the TileType constructor.
    if (compact == ir::CompactMode::null) {
      auto partial_view = view;
      partial_view.valid_shape = {ir::MakeIndexConst(32), ir::MakeIndexConst(112)};
      const ir::TileType partial(shape, DataType::BF16, std::nullopt, partial_view, ir::MemorySpace::Vec);
      assert(backend::ClassifyVecToMatFifoHandoff(spec, partial, mat) ==
             backend::VecToMatHandoff::Unsupported);
    }
  }
}

enum class FifoSourceUse { SingleReader, SharedFlat, SharedNZ };
enum class FifoFlags { None, IsolatedCube, IsolatedVector, InlineCube, UnbalancedCube };

double TestMixedVecToMatRoute(int64_t width, bool forced, ir::MemorySpace operand, bool explicit_mat,
                              FifoSourceUse use = FifoSourceUse::SingleReader,
                              FifoFlags flags = FifoFlags::None) {
  const bool local_reader = use != FifoSourceUse::SingleReader;
  const auto span = ir::Span::unknown();
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto* backend = pypto::backend::GetBackendInstance(pypto::backend::BackendType::Ascend950);
  const auto tensor = [&](const std::string& name, int64_t rows, int64_t cols, DataType dtype) {
    auto type = std::make_shared<ir::TensorType>(std::vector<int64_t>{rows, cols}, dtype, std::nullopt);
    return std::make_shared<ir::Var>(name, type, span);
  };
  const bool left = operand == ir::MemorySpace::Left;
  const auto a = tensor("a", 32, width, DataType::BF16);
  const auto b = tensor("b", width, 32, DataType::BF16);
  const auto side = tensor("side", 32, width, DataType::BF16);
  const auto dim = left ? 32 : width;
  const auto out = tensor("out", dim, dim, DataType::FP32);
  auto zero = ir::MakeIndexConst(0, span);
  const auto offsets = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{zero, zero}, span);
  std::vector<ir::StmtPtr> body;
  const auto bind = [&](const std::string& name, const ir::CallPtr& call) {
    auto var = std::make_shared<ir::Var>(name, call->GetType(), span);
    body.push_back(std::make_shared<ir::AssignStmt>(var, call, span));
    return var;
  };
  const auto load = [&](const ir::VarPtr& input, ir::MemorySpace space) {
    auto type = ir::As<ir::TensorType>(input->GetType());
    const auto shape = std::make_shared<ir::MakeTuple>(type->shape_, span);
    return registry.Create("tile.load", {input, offsets, shape, shape}, {{"target_memory", space}}, span);
  };
  const auto move = [&](const ir::VarPtr& tile, ir::MemorySpace space) {
    if (flags == FifoFlags::IsolatedCube && explicit_mat && space == ir::MemorySpace::Left) {
      return registry.Create("tile.move", {tile},
                             {{"target_memory", space},
                              {"blayout", ir::TileLayout::col_major},
                              {"slayout", ir::TileLayout::row_major}},
                             span);
    }
    return registry.Create("tile.move", {tile}, {{"target_memory", space}}, span);
  };
  const auto flag_pair = [&]() {
    std::vector<ir::StmtPtr> stmts;
    for (const auto* name : {"system.set_flag", "system.wait_flag"}) {
      const auto core = flags == FifoFlags::IsolatedVector ? "aiv" : "aic";
      const int dst_pipe = flags == FifoFlags::IsolatedVector ? ir::PipeType::V : ir::PipeType::MTE1;
      const bool mismatch =
          flags == FifoFlags::UnbalancedCube && std::string_view(name) == "system.wait_flag";
      const auto call = registry.Create(name, {},
                                        {{"src_pipe", static_cast<int>(ir::PipeType::MTE2)},
                                         {"dst_pipe", dst_pipe},
                                         {"event_id", mismatch ? 1 : 0},
                                         {"core_type", std::string(core)}},
                                        span);
      stmts.push_back(std::make_shared<ir::EvalStmt>(call, span));
    }
    return stmts;
  };
  if (flags != FifoFlags::None && flags != FifoFlags::InlineCube) {
    const auto loop_body = std::make_shared<ir::ControlFlowBody>(
        std::make_shared<ir::SeqStmts>(flag_pair(), span), std::vector<ir::ExprPtr>{}, span);
    const auto i = std::make_shared<ir::Var>("i", zero->GetType(), span);
    body.push_back(std::make_shared<ir::ForStmt>(i, zero, ir::MakeIndexConst(2, span),
                                                 ir::MakeIndexConst(1, span), std::vector<ir::IterArgPtr>{},
                                                 loop_body, std::vector<ir::VarPtr>{}, span));
  }
  auto a_vec = bind("a_vec", load(a, ir::MemorySpace::Vec));
  if (use == FifoSourceUse::SharedFlat) {
    a_vec =
        bind("filled", registry.Create("tile.fillpad", {a_vec}, {{"pad_value", ir::PadValue::min}}, span));
  }
  if (use == FifoSourceUse::SharedNZ) {
    a_vec = bind("boxed", pypto::backend::BuildVecToMatRepack(a_vec, ir::CompactMode::null, span));
  }
  if (local_reader) bind("side_store", registry.Create("tile.store", {a_vec, offsets, side}, span));
  if (flags == FifoFlags::InlineCube) {
    const auto stmts = flag_pair();
    body.insert(body.end(), stmts.begin(), stmts.end());
  }
  auto a_source = explicit_mat ? bind("a_mat", move(a_vec, ir::MemorySpace::Mat)) : a_vec;
  auto a_operand = bind("a_operand", move(a_source, operand));
  auto b_mat = bind("b_mat", load(b, ir::MemorySpace::Mat));
  auto b_operand = bind("b_operand", move(b_mat, left ? ir::MemorySpace::Right : ir::MemorySpace::Left));
  auto acc = bind("acc", registry.Create("tile.matmul",
                                         {left ? a_operand : b_operand, left ? b_operand : a_operand}, span));
  auto stored = bind("stored", registry.Create("tile.store", {acc, offsets, out}, span));
  body.push_back(std::make_shared<ir::ReturnStmt>(std::vector<ir::ExprPtr>{stored}, span));
  const auto kernel = std::make_shared<ir::Function>(
      "mixed", std::vector<ir::VarPtr>{a, b, out, side},
      std::vector<ir::ParamDirection>{ir::ParamDirection::In, ir::ParamDirection::In, ir::ParamDirection::Out,
                                      ir::ParamDirection::Out},
      std::vector<ir::TypePtr>{out->GetType()}, std::make_shared<ir::SeqStmts>(std::move(body), span), span,
      ir::FunctionType::InCore);
  const auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "mixed_test", span);

  struct PipeShape : ir::IRVisitor {
    std::vector<int> slot_sizes;
    ir::CallPtr push;
    ir::CallPtr pop;
    ir::FunctionPtr cube;
    void VisitExpr_(const ir::CallPtr& call) override {
      if (ir::IsOp(call, "system.aiv_initialize_pipe") || ir::IsOp(call, "system.aic_initialize_pipe")) {
        slot_sizes.push_back(call->GetKwarg<int>("slot_size", -1));
      } else if (ir::IsOp(call, "tile.tpush_to_aic")) {
        push = call;
      } else if (ir::IsOp(call, "tile.tpop_from_aiv")) {
        pop = call;
      }
      IRVisitor::VisitExpr_(call);
    }
  };
  const auto inspect = [&](const ir::ProgramPtr& candidate) {
    PipeShape transport;
    const auto split = ir::pass::ExpandMixedKernel()(candidate);
    for (const auto& [_, function] : split->functions_) {
      if (function->func_type_ == ir::FunctionType::AIC) transport.cube = function;
      transport.VisitStmt(function->body_);
    }
    assert(transport.push && transport.pop && transport.cube && !transport.slot_sizes.empty());
    std::sort(transport.slot_sizes.begin(), transport.slot_sizes.end());
    return transport;
  };

  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO, false, ir::kDefaultRuntimeKind, true, false, false,
                          ir::AutoSyncStrategy::Event, backend);
  context.EnterContext();
  const auto baseline = inspect(program);
  al::LayoutCostModel model;
  model.SetBackend(*backend);
  // Exercise the compiler probe without timing data. Unsplit one-panel ND
  // and RowPlusOne NZ must both survive mixed expansion.
  const auto force_pitch =
      width == 16 ? al::LayoutSpec::RowMajorFlat() : al::LayoutSpec::FractalNZRowPlusOne();
  if (forced) model.vec_to_mat_force = {pypto::backend::VecToMatProtocol::MixedFifo, force_pitch};
  al::LayoutWritebackBindings bindings;
  std::unordered_map<std::string, al::VecToMatWrittenSite> written;
  bindings.collect_vec_to_mat_diagnostics = flags != FifoFlags::None;
  if (bindings.collect_vec_to_mat_diagnostics) bindings.written_vec_to_mat_sites = &written;
  const auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings);
  const auto& pipe = instance.vec_memory_regions.front().pipe_storage;
  assert(pipe.kind == al::VecMemoryRegion::PipeStorageKind::Automatic);
  assert(pipe.direction_mask == ir::core_affinity::kDirMaskV2C && pipe.vec_bytes == 0);
  assert(pipe.slot_size_bytes == baseline.slot_sizes.front());
  assert(pipe.mat_bytes == static_cast<uint64_t>(pipe.slot_size_bytes * pipe.local_depth));
  if (flags != FifoFlags::None && !(flags == FifoFlags::IsolatedCube && explicit_mat && !local_reader)) {
    assert(bindings.vec_to_mat_diagnostics.size() == 1);
    assert(bindings.vec_to_mat_diagnostics.front().reason == al::VecToMatRejection::ManualFlags);
    for (const auto& op : instance.operations) {
      for (const auto& config : op.configs) assert(!config.vec_to_mat_source);
    }
    context.ExitContext();
    return 0.0;
  }
  if (!forced && use == FifoSourceUse::SharedFlat) {
    size_t handoffs = 0;
    for (const auto& op : instance.operations) {
      if (op.configs.empty() || !op.configs.front().vec_to_mat_source) continue;
      ++handoffs;
      // The side reader keeps its flat allocation. The FIFO can use it
      // directly or repack it to either plain or padded NZ.
      std::set<al::LayoutSpec> pitches;
      for (const auto& cfg : op.configs) {
        assert(!cfg.direct_nz_write);
        const auto input = cfg.input_layouts.at(*cfg.vec_to_mat_source);
        assert(cfg.RequiredSourceLayout().value_or(input) == al::LayoutSpec::RowMajorFlat());
        pitches.insert(cfg.ExecutionInputLayout(*cfg.vec_to_mat_source));
      }
      assert(pitches.size() == 3);
    }
    assert(handoffs == 1);
  }
  if (local_reader) {
    // The unmarked backend push first repacks a flat source. A direct push
    // and an already-boxed source both use only the source allocation.
    const auto& region = instance.vec_memory_regions.at(0);
    const auto& name = bindings.sites.begin()->second.value_names.at(a_vec.get());
    const auto at_push = region.last_uses.at(name);
    const auto tile_bytes = instance.values.at(name).ByteSize();
    assert(region.original_bytes.at(at_push) == tile_bytes);
    assert(region.original_bytes.at(at_push + 1) == 0);
  }
  const auto selected = al::SolveTreewidthDP(instance);
  std::optional<al::LayoutSpec> execution;
  for (const auto& [_, cfg] : selected.Assignment().op_configs) {
    if (!cfg.vec_to_mat_source) continue;
    assert(!execution);
    execution = cfg.ExecutionInputLayout(*cfg.vec_to_mat_source);
  }
  assert(execution);
  if (forced) assert(execution == force_pitch);
  if (use == FifoSourceUse::SharedNZ) assert(execution == al::LayoutSpec::FractalNZ());
  if (width == 16 && use != FifoSourceUse::SharedNZ) assert(execution == al::LayoutSpec::RowMajorFlat());
  const auto diagnostic_id =
      bindings.collect_vec_to_mat_diagnostics ? bindings.vec_to_mat_diagnostics.at(0).operation : "";
  const auto rewritten =
      al::detail::ApplySolvedLayout(instance, std::move(bindings), selected.WritebackAssignment());
  const auto planned = inspect(rewritten);
  context.ExitContext();
  assert(planned.push->HasAttr(pypto::backend::kVecToMatFifoHandoffAttr));
  const auto source = ir::As<ir::TileType>(planned.push->args_[0]->GetType());
  assert(al::EffectiveTileLayout(source) == execution);
  const auto pop_type = ir::As<ir::TileType>(planned.pop->GetType());
  assert(al::EffectiveTileLayout(pop_type) == al::LayoutSpec::FractalNZ());
  assert(planned.slot_sizes == baseline.slot_sizes);
  if (flags == FifoFlags::IsolatedCube) {
    // The flag executes on Cube. The entire expanded Cube function includes
    // the same pop, descriptor, credits and pipe reservation as the baseline.
    ir::assert_structural_equal(baseline.cube, planned.cube, true);
    assert(written.size() == 1);
    const auto& record = written.at(diagnostic_id);
    assert(record.handoff->HasAttr(backend::kVecToMatSourceSelectedAttr));
    assert(al::EffectiveTileLayout(ir::As<ir::TileType>(
               record.handoff->args_.at(record.source_argument)->GetType())) == execution);
  }
  return selected.TotalCostCycles();
}

void TestC2VVecStorage(int64_t n, int depth, bool with_load = false) {
  const auto span = ir::Span::unknown();
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto* target = backend::GetBackendInstance(backend::BackendType::Ascend950);
  const auto out_type =
      std::make_shared<ir::TensorType>(std::vector<int64_t>{128, n}, DataType::FP32, std::nullopt);
  const auto out = std::make_shared<ir::Var>("out", out_type, span);
  const auto shape = std::make_shared<ir::MakeTuple>(out_type->shape_, span);
  const auto zero = ir::MakeIndexConst(0, span);
  const auto offsets = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{zero, zero}, span);
  std::vector<ir::StmtPtr> body;
  const auto bind = [&](const char* name, const ir::CallPtr& call) {
    const auto var = std::make_shared<ir::Var>(name, call->GetType(), span);
    body.push_back(std::make_shared<ir::AssignStmt>(var, call, span));
    return var;
  };
  const auto acc = bind(
      "acc", registry.Create("tile.create", {shape},
                             {{"target_memory", ir::MemorySpace::Acc}, {"dtype", DataType::FP32}}, span));
  const auto pop =
      bind("received", registry.Create("tile.move", {acc}, {{"target_memory", ir::MemorySpace::Vec}}, span));
  const auto produce = [&]() {
    if (with_load) {
      const auto loaded = bind("loaded", registry.Create("tile.load", {out, offsets, shape, shape},
                                                         {{"target_memory", ir::MemorySpace::Vec}}, span));
      return bind("sum", registry.Create("tile.add", {pop, loaded}, {}, span));
    }
    const auto half = bind(
        "bf16", registry.Create("tile.cast", {pop}, {{"target_type", DataType::BF16}, {"mode", 1}}, span));
    return bind("fp32",
                registry.Create("tile.cast", {half}, {{"target_type", DataType::FP32}, {"mode", 2}}, span));
  };
  const auto stored = bind("stored", registry.Create("tile.store", {produce(), offsets, out}, {}, span));
  body.push_back(std::make_shared<ir::ReturnStmt>(std::vector<ir::ExprPtr>{stored}, span));
  const auto function = std::make_shared<ir::Function>(
      "mixed", std::vector<ir::VarPtr>{out}, std::vector<ir::ParamDirection>{ir::ParamDirection::InOut},
      std::vector<ir::TypePtr>{out->GetType()}, std::make_shared<ir::SeqStmts>(std::move(body), span), span,
      ir::FunctionType::InCore, std::nullopt, std::nullopt,
      std::vector<std::pair<std::string, std::any>>{{"slot_num", depth}});
  const auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{function}, "pipe_test", span);
  al::LayoutCostModel model;
  model.SetBackend(*target);
  auto instance = al::ExtractLayoutInstance(program, model);
  const auto& region = instance.vec_memory_regions.front();
  const auto& pipe = region.pipe_storage;
  const auto box = static_cast<uint64_t>(128 * n * sizeof(float));
  assert(pipe.kind == al::VecMemoryRegion::PipeStorageKind::Automatic && pipe.mat_bytes == 0);
  assert(pipe.vec_bytes == box * depth && pipe.depth == depth);
  assert(pipe.mandatory_vec_bytes == pipe.vec_bytes + box + (with_load ? 0 : box / 2));
  const auto result = al::SolveAutoLayout(instance);
  assert(result.writeback_issues.empty() == (pipe.mandatory_vec_bytes <= region.capacity));
  if (with_load) {
    instance.vec_memory_regions.front().capacity = pipe.mandatory_vec_bytes - 1;
    assert(al::SolveAutoLayout(instance).stats.termination_reason == "vec_pipe_capacity");
  } else {
    assert(al::EstimateVecPeaks(instance, result.Assignment()).front() == pipe.mandatory_vec_bytes);
  }

  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                          ir::MemoryPlanner::PyPTO, false, ir::kDefaultRuntimeKind, true, false, false,
                          ir::AutoSyncStrategy::Event, target);
  context.EnterContext();
  const auto split = ir::pass::ExpandMixedKernel()(program);
  context.ExitContext();
  const auto aiv = split->GetFunction("mixed_aiv");
  ir::ReserveBufferCollector collector;
  collector.VisitStmt(aiv->body_);
  assert(collector.GetReserveBuffers().size() == 1);
  assert(collector.GetReserveBuffers().front().size == static_cast<int64_t>(pipe.vec_bytes));
}

void TestPhysicalFifoCopies(int64_t epochs, size_t fanout, bool use_fm = false,
                            bool computed_source = false) {
  const auto span = ir::Span::unknown();
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto type =
      std::make_shared<ir::TensorType>(std::vector<int64_t>{32, 64}, DataType::BF16, std::nullopt);
  const auto gm = std::make_shared<ir::Var>("input", type, span);
  const auto zero = ir::MakeIndexConst(0);
  const auto offsets = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{zero, zero}, span);
  const auto shape = std::make_shared<ir::MakeTuple>(type->shape_, span);
  const auto load = registry.Create("tile.load", {gm, offsets, shape, shape},
                                    {{"target_memory", ir::MemorySpace::Vec}}, span);
  auto source = std::make_shared<ir::Var>("source", load->GetType(), span);
  std::vector<ir::StmtPtr> body{std::make_shared<ir::AssignStmt>(source, load, span)};
  if (computed_source) {
    const auto add = registry.Create("tile.add", {source, source}, span);
    source = std::make_shared<ir::Var>("sum", add->GetType(), span);
    body.push_back(std::make_shared<ir::AssignStmt>(source, add, span));
  }
  for (size_t i = 0; i < fanout; ++i) {
    const auto move = registry.Create("tile.move", {source}, {{"target_memory", ir::MemorySpace::Mat}}, span);
    const auto target = std::make_shared<ir::Var>("mat" + std::to_string(i), move->GetType(), span);
    body.push_back(std::make_shared<ir::AssignStmt>(target, move, span));
  }
  ir::StmtPtr stmts = std::make_shared<ir::SeqStmts>(std::move(body), span);
  if (epochs > 1) {
    const auto i = std::make_shared<ir::Var>("i", zero->GetType(), span);
    const auto loop_body =
        std::make_shared<ir::ControlFlowBody>(ir::As<ir::SeqStmts>(stmts), std::vector<ir::ExprPtr>{}, span);
    stmts = std::make_shared<ir::ForStmt>(i, zero, ir::MakeIndexConst(epochs), ir::MakeIndexConst(1),
                                          std::vector<ir::IterArgPtr>{}, loop_body, std::vector<ir::VarPtr>{},
                                          span);
  }
  const auto kernel = std::make_shared<ir::Function>(
      "mixed", std::vector<ir::VarPtr>{gm}, std::vector<ir::ParamDirection>{ir::ParamDirection::In},
      std::vector<ir::TypePtr>{}, stmts, span, ir::FunctionType::InCore);
  const auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "fifo_copies", span);
  al::LayoutCostModel model;
  model.SetBackend(*pypto::backend::GetBackendInstance(pypto::backend::BackendType::Ascend950));
  model.expected_uses = 100;  // Dispatch count is independent of iterations inside a kernel.
  al::LayoutWritebackBindings bindings;
  auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings);
  al::LayoutAssignment seed;
  const auto plain = al::LayoutSpec::FractalNZ();
  const auto padded = al::LayoutSpec::FractalNZRowPlusOne();
  size_t handoffs = 0;
  for (auto& op : instance.operations) {
    if (op.op_name != "tile.move") {
      seed.op_configs.emplace(op.op_id, op.configs.front());
      continue;
    }
    ++handoffs;
    for (const auto& pitch : {plain, padded}) {
      for (const bool local : {false, true}) {
        const auto cfg = std::find_if(op.configs.begin(), op.configs.end(), [&](const auto& candidate) {
          return candidate.ExecutionInputLayout(0) == pitch &&
                 !candidate.local_vec_conversions.empty() == local;
        });
        assert(cfg != op.configs.end() && cfg->vec_to_mat_source == 0);
        assert(cfg->HasSharedVecToMatPack() == !local);
        assert(cfg->RequiredSourceLayout().value_or(cfg->input_layouts[0]) == al::LayoutSpec::RowMajorFlat());
        if (pitch == padded && !local) seed.op_configs.emplace(op.op_id, *cfg);
      }
    }
    assert(op.configs.size() == 4);
    if (handoffs % 2 == 0) std::reverse(op.configs.begin(), op.configs.end());
  }
  assert(handoffs == fanout);

  // The packed copy is allocated for the source and every reader of that pitch.
  const auto seeded = al::SolveGreedy(instance, seed);
  if (fanout > 1) {
    assert(seeded.conversions.size() == 1 && seeded.conversions.front().target_layout == padded);
    assert(seeded.conversions.front().consumer_op_ids.size() == fanout);
    const auto peak = 2 * 32 * 64 * sizeof(uint16_t) + 4 * 32;
    assert(al::EstimateVecPeaks(instance, seeded.Assignment()).front() == peak);
    auto tight = instance;
    assert(tight.vec_memory_regions.size() == 1);
    tight.vec_memory_regions.front().capacity = peak;
    assert(al::CheckVecConversionCapacity(tight, seeded.Assignment()).empty());
    --tight.vec_memory_regions.front().capacity;
    assert(!al::CheckVecConversionCapacity(tight, seeded.Assignment()).empty());
    const auto repaired = al::SolveGreedy(tight, seed);
    assert(al::CheckVecConversionCapacity(tight, repaired.WritebackAssignment()).empty());
    assert(repaired.conversions.size() == 1 && repaired.conversions.front().target_layout == plain);
    assert(repaired.conversions.front().consumer_op_ids.size() == fanout);
  }

  const auto solution = use_fm ? al::SolveGreedyFM(instance) : al::SolveTreewidthDP(instance);
  size_t private_copies = 0;
  for (const auto& op : instance.operations) {
    if (op.op_name != "tile.move") continue;
    const auto& cfg = solution.Assignment().op_configs.at(op.op_id);
    assert(cfg.ExecutionInputLayout(0) == padded);
    private_copies += cfg.local_vec_conversions.size();
  }
  assert(solution.conversions.size() + private_copies == 1);
  struct CountRepacks : ir::IRVisitor {
    size_t repacks = 0;
    void VisitExpr_(const ir::CallPtr& call) override {
      if (ir::IsOp(call, "tile.move")) {
        const auto tile = ir::As<ir::TileType>(call->GetType());
        if (tile && tile->GetMemorySpace() == ir::MemorySpace::Vec) ++repacks;
      }
      IRVisitor::VisitExpr_(call);
    }
  } count;
  const auto rewritten =
      al::detail::ApplySolvedLayout(instance, std::move(bindings), solution.WritebackAssignment());
  count.VisitStmt(rewritten->GetFunction("mixed")->body_);
  assert(count.repacks == 1);
}

void TestNzRegisterProducerScoring(bool tight_ub, bool expect_direct, bool specialized = false) {
  using Memory = ir::MemorySpace;
  const auto span = ir::Span::unknown();
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto index = [&](int64_t value) { return ir::MakeIndexConst(value, span); };
  const auto tuple = [&](int64_t x, int64_t y) {
    return std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{index(x), index(y)}, span);
  };
  const auto vec_type =
      std::make_shared<ir::TileType>(std::vector<int64_t>{32, 128}, DataType::BF16, std::nullopt,
                                     ir::TileView({32, 128}, {128, 1}, nullptr), Memory::Vec);
  const auto mat_type = std::make_shared<ir::TileType>(std::vector<int64_t>{32, 128}, DataType::BF16,
                                                       std::nullopt, std::nullopt, Memory::Mat);
  const auto seed_type = std::make_shared<ir::TileType>(std::vector<int64_t>{64}, DataType::FP32,
                                                        std::nullopt, std::nullopt, Memory::Vec);
  const auto src = std::make_shared<ir::Var>("src", vec_type, span);
  const auto vf_seed = std::make_shared<ir::Var>("vf_seed", seed_type, span);
  const auto seed = std::make_shared<ir::Var>("seed", seed_type, span);
  const auto row = std::make_shared<ir::Var>("row", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
  const auto reg_load = registry.Create("reg.load", {vf_seed, index(0)}, {{"lanes", 64}}, span);
  const auto loaded = std::make_shared<ir::Var>("loaded", reg_load->GetType(), span);
  const auto cast =
      registry.Create("reg.convert", {loaded},
                      {{"dtype", DataType::BF16}, {"rounding", std::string("R")}, {"saturate", false}}, span);
  const auto converted = std::make_shared<ir::Var>("converted", cast->GetType(), span);
  const auto base = ir::MakeMul(row, index(128), span);
  const auto write_first = registry.Create("reg.store", {src, base, converted}, span);
  const auto first = std::make_shared<ir::Var>("first", vec_type, span);
  const auto write_second =
      registry.Create("reg.store", {first, ir::MakeAdd(base, index(64), span), converted}, span);
  const auto second = std::make_shared<ir::Var>("second", vec_type, span);
  const auto writes = std::make_shared<ir::SeqStmts>(
      std::vector<ir::StmtPtr>{std::make_shared<ir::AssignStmt>(first, write_first, span),
                               std::make_shared<ir::AssignStmt>(second, write_second, span)},
      span);
  const auto loop = std::make_shared<ir::ForStmt>(
      row, index(0), index(32), index(1), std::vector<ir::IterArgPtr>{},
      std::make_shared<ir::ControlFlowBody>(writes, std::vector<ir::ExprPtr>{}, span),
      std::vector<ir::VarPtr>{}, span, ir::ForKind::Sequential,
      std::vector<std::pair<std::string, std::any>>{}, std::vector<std::string>{},
      ir::HardwareLoopPolicy::Require);
  const auto vf = std::make_shared<ir::Function>(
      "vf", std::vector<ir::VarPtr>{src, vf_seed},
      std::vector<ir::ParamDirection>{ir::ParamDirection::InOut, ir::ParamDirection::In},
      std::vector<ir::TypePtr>{},
      std::make_shared<ir::RegScopeStmt>(
          "producer",
          std::make_shared<ir::SeqStmts>(
              std::vector<ir::StmtPtr>{std::make_shared<ir::AssignStmt>(loaded, reg_load, span),
                                       std::make_shared<ir::AssignStmt>(converted, cast, span), loop},
              span),
          span),
      span, ir::FunctionType::VF);
  const auto alloc = registry.Create("tile.create", {tuple(32, 128)},
                                     {{"dtype", DataType::BF16}, {"target_memory", Memory::Vec}}, span);
  const auto created =
      std::make_shared<ir::Call>(alloc->op_, alloc->args_, alloc->kwargs_, alloc->attrs_, vec_type, span);
  const auto actual = std::make_shared<ir::Var>("actual", vec_type, span);
  const auto mat = std::make_shared<ir::Var>("mat", mat_type, span);
  const auto helper_call = std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>("vf"),
                                                      std::vector<ir::ExprPtr>{actual, seed}, span);
  const auto insert = registry.Create("tile.assemble", {mat, actual, tuple(0, 0)}, span);
  const auto kernel = std::make_shared<ir::Function>(
      "kernel", std::vector<ir::VarPtr>{seed, mat},
      std::vector<ir::ParamDirection>{ir::ParamDirection::In, ir::ParamDirection::InOut},
      std::vector<ir::TypePtr>{},
      std::make_shared<ir::SeqStmts>(
          std::vector<ir::StmtPtr>{std::make_shared<ir::AssignStmt>(actual, created, span),
                                   std::make_shared<ir::EvalStmt>(helper_call, span),
                                   std::make_shared<ir::EvalStmt>(insert, span)},
          span),
      span, ir::FunctionType::AIV);
  const auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel, vf}, "test", span);
  ir::pass::AutoLayoutOptions options;
  auto& model = options.cost_model;
  model.SetBackend(*pypto::backend::GetBackendInstance(pypto::backend::BackendType::Ascend950));
  model.record_operation_costs = true;
  al::LayoutWritebackBindings bindings;
  if (specialized) {
    const auto bank =
        std::make_shared<ir::TensorType>(std::vector<int64_t>{32, 128}, DataType::BF16, std::nullopt);
    const auto formal = std::make_shared<ir::Var>("bank", bank, span);
    const auto typed_create = [&](const ir::TileTypePtr& type, Memory space) {
      const auto shape = std::make_shared<ir::MakeTuple>(type->shape_, span);
      const auto call =
          registry.Create("tile.create", {shape}, {{"dtype", type->dtype_}, {"target_memory", space}}, span);
      return std::make_shared<ir::Call>(call->op_, call->args_, call->kwargs_, call->attrs_, type, span);
    };
    auto body = ir::As<ir::SeqStmts>(kernel->body_)->stmts_;
    body.insert(body.begin(),
                {std::make_shared<ir::AssignStmt>(seed, typed_create(seed_type, Memory::Vec), span),
                 std::make_shared<ir::AssignStmt>(mat, typed_create(mat_type, Memory::Mat), span)});
    const auto callee = std::make_shared<ir::Function>(
        "kernel", std::vector<ir::VarPtr>{formal}, std::vector<ir::ParamDirection>{ir::ParamDirection::In},
        std::vector<ir::TypePtr>{}, std::make_shared<ir::SeqStmts>(body, span), span, ir::FunctionType::AIV);
    const auto first_bank = std::make_shared<ir::Var>("first_bank", bank, span);
    const auto second_bank = std::make_shared<ir::Var>("second_bank", bank, span);
    std::vector<ir::StmtPtr> calls;
    for (const auto& input : {first_bank, second_bank}) {
      calls.push_back(
          std::make_shared<ir::EvalStmt>(std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>("kernel"),
                                                                    std::vector<ir::ExprPtr>{input}, span),
                                         span));
    }
    const auto entry = std::make_shared<ir::Function>(
        "entry", std::vector<ir::VarPtr>{first_bank, second_bank},
        std::vector<ir::ParamDirection>{ir::ParamDirection::In, ir::ParamDirection::In},
        std::vector<ir::TypePtr>{}, std::make_shared<ir::SeqStmts>(calls, span), span,
        ir::FunctionType::Orchestration);
    const auto multi =
        std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{entry, callee, vf}, "multi", span);
    const auto problem = al::ExtractLayoutInstance(multi, model, {}, {}, &bindings);
    assert(bindings.orch.call_sites.at("kernel").size() == 2);
    assert(bindings.nz_register_producers.empty());
    for (const auto& operation : problem.operations) {
      for (const auto& cfg : operation.configs) assert(!cfg.direct_nz_write);
    }
    return;
  }
  auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings);
  assert(instance.operations.size() == 1);
  if (tight_ub) {
    auto& region = instance.vec_memory_regions.at(0);
    region.capacity = *std::max_element(region.original_bytes.begin(), region.original_bytes.end());
  }
  const auto& op = instance.operations.front();
  const auto& source = instance.values.at(op.inputs.at(1));
  auto unobserved = model;
  unobserved.record_operation_costs = false;
  assert(al::ExtractLayoutInstance(program, unobserved).operations.front().configs == op.configs);
  auto trial = instance;
  if (expect_direct && !tight_ub) {
    auto& configs = trial.operations.front().configs;
    configs.erase(
        std::remove_if(configs.begin(), configs.end(), [](const auto& cfg) { return !cfg.direct_nz_write; }),
        configs.end());
  }
  const auto solution = al::SolveAutoLayout(trial);
  const auto& selected = solution.WritebackAssignment().op_configs.at(op.op_id);
  assert(selected.direct_nz_write.has_value() == expect_direct);
  assert(solution.conversions.empty());
  assert(selected.local_vec_conversions.size() == (expect_direct ? 0 : 1));
  const auto& records = instance.operation_cost_diagnostics;
  const auto chosen = std::find_if(records.begin(), records.end(), [&](const auto& r) {
    return r.vec_to_mat_cost && r.key == selected.op_id && r.config_index &&
           op.configs.at(*r.config_index) == selected;
  });
  assert(chosen != records.end());
  const auto& cost = *chosen->vec_to_mat_cost;
  assert(std::abs(cost.TotalCycles() - selected.op_cost_cycles) < 1e-9);
  assert(std::abs(cost.store_cycles - (expect_direct ? 256 : 64)) < 1e-9);
  assert(cost.repack_cycles ==
         (expect_direct ? 0 : model.EstimateVecToMatPackCost(source, selected.ExecutionInputLayout(1))));
  const auto rewritten =
      al::detail::ApplySolvedLayout(trial, std::move(bindings), solution.WritebackAssignment());
  const auto vf_param = ir::As<ir::TileType>(rewritten->GetFunction("vf")->params_.front()->GetType());
  assert(al::EffectiveTileLayout(vf_param) ==
         (expect_direct ? al::LayoutSpec::FractalNZ() : al::LayoutSpec::RowMajorFlat()));
}

enum class MxRightTransposeCase {
  Supported,
  SharedData,
  Split,
  OtherFp8,
  PartialSource,
  InvalidGeometry,
  RightLoadFieldOverflow,
  OtherTarget,
  IndependentWorkBeforeTranspose,
  IndependentWorkAfterTranspose,
  SourceAliasWrite,
  PriorAliasValidity,
  ScratchEscape,
  OpaqueCall,
  NestedOpaqueCall,
  Barrier,
};

void TestMxRightTranspose(int64_t n, int64_t k, MxRightTransposeCase testcase) {
  using Memory = ir::MemorySpace;
  using Route = al::RhsTransposeRoute;
  const auto span = ir::Span::unknown();
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto tile = [&](const char* name, int64_t rows, int64_t cols, DataType dtype, Memory space,
                        std::optional<ir::TileView> view = std::nullopt) {
    const auto type =
        std::make_shared<ir::TileType>(std::vector<int64_t>{rows, cols}, dtype, std::nullopt, view, space);
    return std::make_shared<ir::Var>(name, type, span);
  };
  using Case = MxRightTransposeCase;
  const auto dtype = DataType::FP8E4M3FN;
  std::optional<ir::TileView> source_view;
  if (testcase == Case::PartialSource) {
    source_view.emplace();
    source_view->valid_shape = {ir::MakeIndexConst(n - 1, span), ir::MakeIndexConst(k, span)};
  }
  const auto payload = tile("payload", n, k, dtype, Memory::Vec, source_view);
  const auto left = tile("left", 32, k, DataType::FP8E4M3FN, Memory::Left);
  const auto sa = tile("sa", 32, k / 32, DataType::FP8E8M0, Memory::LeftScale);
  const auto sb = tile("sb", k / 32, n, DataType::FP8E8M0, Memory::RightScale);
  std::vector<ir::StmtPtr> body;
  auto bind = [&](const char* name, const ir::CallPtr& call) {
    const auto var = std::make_shared<ir::Var>(name, call->GetType(), span);
    body.push_back(std::make_shared<ir::AssignStmt>(var, call, span));
    return var;
  };
  const auto shape = std::make_shared<ir::MakeTuple>(
      std::vector<ir::ExprPtr>{ir::MakeIndexConst(n, span), ir::MakeIndexConst(k, span)}, span);
  const auto create = [&](const char* name, DataType type) {
    return bind(name, registry.Create("tile.create", {shape},
                                      {{"dtype", type}, {"target_memory", Memory::Vec}}, span));
  };
  const auto alias_needed = testcase == Case::SourceAliasWrite || testcase == Case::PriorAliasValidity;
  const auto alias = alias_needed ? bind("alias", registry.Create("tile.reinterpret_view", {payload},
                                                                  {{"dtype", DataType::INT8}}, span))
                                  : nullptr;
  if (testcase == Case::PriorAliasValidity) {
    bind("narrowed",
         registry.Create("tile.set_validshape",
                         {alias, ir::MakeIndexConst(n - 1, span), ir::MakeIndexConst(k, span)}, {}, span));
  }
  const auto bytes =
      bind("bytes", registry.Create("tile.reinterpret_view", {payload}, {{"dtype", DataType::INT8}}, span));
  const auto tmp = create("tmp", DataType::INT8);
  std::vector<ir::StmtPtr> preserved_work;
  const auto add_independent_work = [&]() {
    const auto independent = create("independent", DataType::INT8);
    preserved_work.push_back(body.back());
    bind("independent_add", registry.Create("tile.add", {independent, independent}, span));
    preserved_work.push_back(body.back());
  };
  if (testcase == Case::IndependentWorkBeforeTranspose) add_independent_work();
  const auto transposed =
      bind("transposed",
           registry.Create("tile.transpose",
                           {bytes, ir::MakeIndexConst(0, span), ir::MakeIndexConst(1, span), tmp}, {}, span));
  const auto data =
      bind("data", registry.Create("tile.reinterpret_view", {transposed}, {{"dtype", dtype}}, span));
  if (testcase == Case::IndependentWorkAfterTranspose) add_independent_work();
  if (testcase == Case::SourceAliasWrite) {
    const auto patch = create("patch", DataType::INT8);
    const auto zero = ir::MakeIndexConst(0, span);
    const auto offsets = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{zero, zero}, span);
    bind("write", registry.Create("tile.assemble", {alias, patch, offsets}, span));
  }
  if (testcase == Case::ScratchEscape) {
    bind("scratch_user", registry.Create("tile.add", {tmp, tmp}, span));
  }
  if (testcase == Case::OpaqueCall || testcase == Case::NestedOpaqueCall) {
    const auto call = std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>("opaque"),
                                                 std::vector<ir::ExprPtr>{}, span);
    const auto eval = std::make_shared<ir::EvalStmt>(call, span);
    if (testcase == Case::NestedOpaqueCall) {
      const auto nested = std::make_shared<ir::ControlFlowBody>(std::vector<ir::StmtPtr>{eval},
                                                                std::vector<ir::ExprPtr>{}, span);
      const auto empty =
          std::make_shared<ir::ControlFlowBody>(std::vector<ir::StmtPtr>{}, std::vector<ir::ExprPtr>{}, span);
      const auto condition = std::make_shared<ir::ConstBool>(true, span);
      body.push_back(std::make_shared<ir::IfStmt>(condition, nested, empty, std::vector<ir::VarPtr>{}, span));
    } else {
      body.push_back(eval);
    }
  }
  if (testcase == Case::Barrier) {
    body.push_back(std::make_shared<ir::EvalStmt>(registry.Create("system.syncall", {}, span), span));
  }
  const auto right =
      bind("right", registry.Create("tile.move", {data}, {{"target_memory", Memory::Right}}, span));
  if (testcase == Case::InvalidGeometry) {
    try {
      (void)registry.Create("tile.matmul_mx", {left, sa, right, sb}, span);
      assert(false && "Invalid FP8 MX matrix extent must fail type deduction");
    } catch (const pypto::ValueError& error) {
      const std::string expected = n % 32 ? "physical N divisible by 32" : "physical K divisible by 64";
      assert(std::string(error.what()).find(expected) != std::string::npos);
    }
    return;
  }
  const auto mx = registry.Create("tile.matmul_mx", {left, sa, right, sb}, span);
  bind("acc", mx);
  if (testcase == Case::OtherFp8) {
    // The INT8 bit view does not support FP8E5M2. Test that the route
    // independently rejects this type using a regular MX consumer.
    const auto other_source = tile("other", n, k, DataType::FP8E5M2, Memory::Vec);
    const auto other_right = tile("other_right", k, n, DataType::FP8E5M2, Memory::Right);
    const auto other_mx = registry.Create("tile.matmul_mx", {left, sa, other_right, sb}, span);
    assert(backend::CheckMxRightTransposeView(backend::GetAscend950LayoutSpec(),
                                              *ir::As<ir::TileType>(other_source->GetType()),
                                              *ir::As<ir::TileType>(other_right->GetType()), *other_mx) ==
           backend::RhsTransposeSupport::UnsupportedPayloadOrLayout);
    return;
  }
  const auto query = backend::CheckMxRightTransposeView(backend::GetAscend950LayoutSpec(),
                                                        *ir::As<ir::TileType>(payload->GetType()),
                                                        *ir::As<ir::TileType>(right->GetType()), *mx);
  if (testcase == Case::RightLoadFieldOverflow) {
    assert(query == backend::RhsTransposeSupport::UnsupportedGeometry);
  } else if (testcase == Case::PartialSource) {
    assert(query == backend::RhsTransposeSupport::UnsupportedPayloadOrLayout);
  } else {
    assert(query == backend::RhsTransposeSupport::Supported);
  }
  if (testcase == Case::SharedData) {
    bind("other", registry.Create("tile.move", {data}, {{"target_memory", Memory::Right}}, span));
  }
  std::vector<std::pair<std::string, std::any>> attrs;
  if (testcase == Case::Split) attrs.emplace_back(ir::kAttrSplitAiv, true);
  const auto kernel = std::make_shared<ir::Function>(
      "kernel", std::vector<ir::VarPtr>{payload, left, sa, sb},
      std::vector<ir::ParamDirection>(4, ir::ParamDirection::In), std::vector<ir::TypePtr>{},
      std::make_shared<ir::SeqStmts>(body, span), span, ir::FunctionType::InCore, std::nullopt, std::nullopt,
      std::move(attrs));
  const auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "mx", span);
  al::LayoutCostModel model;
  const auto target =
      testcase == Case::OtherTarget ? backend::BackendType::Ascend910 : backend::BackendType::Ascend950;
  model.SetBackend(*backend::GetBackendInstance(target));
  al::LayoutWritebackBindings bindings;
  auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings);
  const auto rhs_op =
      std::find_if(instance.operations.begin(), instance.operations.end(), [](const auto& op) {
        return std::any_of(op.configs.begin(), op.configs.end(),
                           [](const auto& cfg) { return cfg.rhs_transpose == Route::VecTranspose; });
      });
  const bool eligible = testcase == Case::Supported || testcase == Case::IndependentWorkBeforeTranspose ||
                        testcase == Case::IndependentWorkAfterTranspose;
  if (!eligible) {
    for (const auto& op : instance.operations)
      for (const auto& cfg : op.configs) assert(cfg.rhs_transpose != Route::MatView);
    if (rhs_op != instance.operations.end()) {
      assert(rhs_op->configs.size() == 1 && rhs_op->configs.front().rhs_transpose == Route::VecTranspose);
    }
    return;
  }
  assert(rhs_op != instance.operations.end() && bindings.rhs_transposes.size() == 1);
  auto& op = *rhs_op;
  assert(op.configs.size() == 2);
  const auto payload_bytes = static_cast<uint64_t>(n * k);
  assert(op.configs[0].rhs_transpose == Route::VecTranspose &&
         op.configs[0].private_vec_bytes == 2 * payload_bytes);
  assert(op.configs[1].rhs_transpose == Route::MatView && op.configs[1].private_vec_bytes == payload_bytes);
  assert(op.configs[0].input_layouts == op.configs[1].input_layouts);
  assert(op.configs[0].output_layout == op.configs[1].output_layout);
  const auto& rhs_source = instance.values.at(op.inputs.front());
  const auto& rhs_output = instance.values.at(op.output);
  for (const auto& cfg : op.configs) {
    assert(cfg.required_source_input == 0 && cfg.RequiredSourceLayout() == rhs_source.current_layout);
    // Identical boundary layouts still have independently priced routes.
    assert(cfg.op_cost_cycles ==
           al::detail::PriceRhsTranspose(model, rhs_source, rhs_output, cfg.rhs_transpose).cycles);
  }
  assert(op.configs[0].op_cost_cycles > op.configs[1].op_cost_cycles);
  const auto assignment = al::SolveAutoLayout(instance).WritebackAssignment();
  assert(assignment.op_configs.at(op.op_id).rhs_transpose == Route::MatView);
  const auto written = al::detail::ApplySolvedLayout(instance, bindings, assignment);
  const auto seq = ir::As<ir::SeqStmts>(written->GetFunction("kernel")->body_);
  assert(seq && seq->stmts_.size() == 4 + preserved_work.size());
  for (size_t i = 0; i < preserved_work.size(); ++i) {
    const auto old = ir::As<ir::AssignStmt>(preserved_work[i]);
    const auto keep = ir::As<ir::AssignStmt>(seq->stmts_[i]);
    assert(old && keep && old->var_->name_hint_ == keep->var_->name_hint_);
  }
  const auto call = [&](size_t i) {
    return ir::As<ir::Call>(ir::As<ir::AssignStmt>(seq->stmts_[i + preserved_work.size()])->value_);
  };
  assert(ir::IsOp(call(0), "tile.move") && call(0)->args_[0] == payload);
  assert(ir::As<ir::TileType>(call(0)->GetType())->GetMemorySpace() == Memory::Mat);
  assert(ir::IsOp(call(1), "tile.transpose_view"));
  const auto view_type = ir::As<ir::TileType>(call(1)->GetType());
  assert(ir::IsConstValue(view_type->shape_.at(0), k) && ir::IsConstValue(view_type->shape_.at(1), n));
  assert(al::EffectiveTileLayout(view_type) == al::LayoutSpec::FractalZN());
  assert(ir::IsOp(call(2), "tile.move") &&
         ir::As<ir::TileType>(call(2)->GetType())->GetMemorySpace() == Memory::Right);
  assert(call(3)->args_ == mx->args_);
  assert(call(3)->args_[1] == sa && call(3)->args_[2] == right && call(3)->args_[3] == sb);

  // Changing only the price must restore the original instructions.
  op.configs[0].op_cost_cycles = 0;
  const auto original = al::SolveAutoLayout(instance).WritebackAssignment();
  assert(original.op_configs.at(op.op_id).rhs_transpose == Route::VecTranspose);
  const auto fallback = al::detail::ApplySolvedLayout(instance, std::move(bindings), original);
  const auto preserved = ir::As<ir::SeqStmts>(fallback->GetFunction("kernel")->body_);
  assert(preserved && preserved->stmts_.size() == body.size());
  assert(std::any_of(preserved->stmts_.begin(), preserved->stmts_.end(), [](const auto& stmt) {
    const auto assign = ir::As<ir::AssignStmt>(stmt);
    return assign && ir::IsOp(ir::As<ir::Call>(assign->value_), "tile.transpose");
  }));
  auto& region = instance.vec_memory_regions.front();
  const size_t relative_rhs =
      static_cast<size_t>(rhs_op - instance.operations.begin()) - region.first_operation;
  const auto [first, transpose] = region.rhs_transpose_lifetimes.at(relative_rhs);
  const auto pack = region.operation_positions.at(relative_rhs);
  assert(first < transpose && transpose < pack);
  if (testcase == Case::IndependentWorkBeforeTranspose) {
    // The unrelated tile's last use is before TTRANS. The physical route
    // keeps its scratch live during that work. An estimate at pack alone
    // would miss the overcommit.
    region.capacity = *std::max_element(region.original_bytes.begin(), region.original_bytes.end());
    assert(region.capacity >= region.original_bytes.at(pack) + 2 * payload_bytes);
    assert(!al::CheckVecConversionCapacity(instance, original).empty());
    assert(al::CheckVecConversionCapacity(instance, assignment).empty());
  } else if (testcase == Case::IndependentWorkAfterTranspose) {
    // The private destination replaces the source backing across the gap.
    // Charging both through the pack would make this legal assignment fail.
    region.capacity = *std::max_element(region.original_bytes.begin(), region.original_bytes.end());
    assert(al::CheckVecConversionCapacity(instance, original).empty());
    assert(al::CheckVecConversionCapacity(instance, assignment).empty());
  } else if (testcase == Case::Supported) {
    region.capacity = region.original_bytes.at(pack) + payload_bytes;
    assert(!al::CheckVecConversionCapacity(instance, original).empty());
    assert(al::CheckVecConversionCapacity(instance, assignment).empty());
  }
}

void TestFp8MxLeftMoveLayouts() {
  const auto span = ir::Span::unknown();
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto tile = [&](const char* name, int64_t rows, int64_t cols, DataType dtype, ir::MemorySpace space) {
    const auto type = std::make_shared<ir::TileType>(std::vector<int64_t>{rows, cols}, dtype, std::nullopt,
                                                     std::nullopt, space);
    return std::make_shared<ir::Var>(name, type, span);
  };
  const auto payload = tile("payload", 64, 256, DataType::FP8E4M3FN, ir::MemorySpace::Vec);
  const auto scales = tile("scales", 64, 8, DataType::FP8E8M0, ir::MemorySpace::LeftScale);
  const auto rhs = tile("rhs", 256, 64, DataType::FP8E4M3FN, ir::MemorySpace::Right);
  const auto rhs_scales = tile("rhs_scales", 8, 64, DataType::FP8E8M0, ir::MemorySpace::RightScale);
  const auto move = registry.Create("tile.move", {payload}, {{"target_memory", ir::MemorySpace::Left}}, span);
  const auto lhs = std::make_shared<ir::Var>("lhs", move->GetType(), span);
  const auto mad = registry.Create("tile.matmul_mx", {lhs, scales, rhs, rhs_scales}, span);
  const auto acc = std::make_shared<ir::Var>("acc", mad->GetType(), span);
  const auto body = std::make_shared<ir::SeqStmts>(
      std::vector<ir::StmtPtr>{std::make_shared<ir::AssignStmt>(lhs, move, span),
                               std::make_shared<ir::AssignStmt>(acc, mad, span)},
      span);
  const auto kernel =
      std::make_shared<ir::Function>("kernel", std::vector<ir::VarPtr>{payload, scales, rhs, rhs_scales},
                                     std::vector<ir::ParamDirection>(4, ir::ParamDirection::In),
                                     std::vector<ir::TypePtr>{}, body, span, ir::FunctionType::InCore);
  const auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "mx", span);
  al::LayoutCostModel model;
  model.SetBackend(*pypto::backend::GetBackendInstance(pypto::backend::BackendType::Ascend950));
  const auto instance = al::ExtractLayoutInstance(program, model);
  assert(instance.operations.size() == 2);
  const auto& handoff = instance.operations.front();
  const auto& cube = instance.operations.back();
  const auto nz = al::LayoutSpec::FractalNZ();
  assert(cube.inputs.front() == handoff.output && cube.configs.front().input_layouts.front() == nz);
  assert(instance.values.at(handoff.output).admissible_layouts == std::vector<al::LayoutSpec>{nz});
  assert(handoff.configs.size() == 1 && handoff.configs.front().output_layout == nz);
}

void TestGmMxScaleViewRetainsFlatBacking() {
  const auto span = ir::Span::unknown();
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto tuple = [&](int64_t x, int64_t y) {
    return std::make_shared<ir::MakeTuple>(
        std::vector<ir::ExprPtr>{ir::MakeIndexConst(x, span), ir::MakeIndexConst(y, span)}, span);
  };
  const auto backing_type =
      std::make_shared<ir::TensorType>(std::vector<int64_t>{1, 64}, DataType::FP8E8M0, std::nullopt);
  const auto backing = std::make_shared<ir::Var>("flat_scales", backing_type, span);
  const auto source_type = std::make_shared<ir::TileType>(std::vector<int64_t>{1, 64}, DataType::FP8E8M0,
                                                          std::nullopt, std::nullopt, ir::MemorySpace::Vec);
  const auto source = std::make_shared<ir::Var>("scales", source_type, span);
  const auto offsets = tuple(0, 0);
  const auto flat_shape = tuple(1, 64);
  const auto cube_shape = tuple(32, 2);
  const auto store = registry.Create("tile.store", {source, offsets, backing}, span);
  const auto view =
      registry.Create("tensor.view", {backing, cube_shape}, {{"layout", ir::TensorLayout::MX_A_ZZ}}, span);
  const auto mx = std::make_shared<ir::Var>("cube_scales", view->GetType(), span);
  const auto flat_load = registry.Create("tile.load", {backing, offsets, flat_shape, flat_shape},
                                         {{"target_memory", ir::MemorySpace::Vec}}, span);
  const auto mx_load = registry.Create("tile.load", {mx, offsets, cube_shape, cube_shape},
                                       {{"target_memory", ir::MemorySpace::Mat}}, span);
  const auto flat_read = std::make_shared<ir::Var>("flat_read", flat_load->GetType(), span);
  const auto mx_read = std::make_shared<ir::Var>("mx_read", mx_load->GetType(), span);
  const auto kernel = std::make_shared<ir::Function>(
      "scales", std::vector<ir::VarPtr>{source, backing},
      std::vector<ir::ParamDirection>{ir::ParamDirection::In, ir::ParamDirection::InOut},
      std::vector<ir::TypePtr>{},
      std::make_shared<ir::SeqStmts>(
          std::vector<ir::StmtPtr>{std::make_shared<ir::EvalStmt>(store, span),
                                   std::make_shared<ir::AssignStmt>(mx, view, span),
                                   std::make_shared<ir::AssignStmt>(flat_read, flat_load, span),
                                   std::make_shared<ir::AssignStmt>(mx_read, mx_load, span)},
          span),
      span, ir::FunctionType::InCore);
  const auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "scales", span);
  al::LayoutCostModel model;
  model.SetBackend(*pypto::backend::GetBackendInstance(pypto::backend::BackendType::Ascend950));
  model.allow_external_input_relayout = true;
  model.allow_external_output_relayout = true;
  model.reselect_internal_layouts = true;
  const auto instance = al::ExtractLayoutInstance(program, model);
  assert(instance.operations.size() == 4);
  const auto& output = instance.values.at(instance.operations[0].output);
  const auto& alias = instance.operations[1];
  assert(alias.op_name == "tensor.view" && alias.configs.size() == 1 && alias.configs[0].op_cost_cycles == 0);
  assert(alias.inputs[0] == output.name && instance.operations[2].inputs[0] == output.name);
  assert(instance.operations[3].inputs[0] == alias.output);
  assert(output.admissible_layouts == std::vector<al::LayoutSpec>{al::LayoutSpec::ND()});
  const auto packed = al::LayoutSpec::Tensor(ir::TensorLayout::MX_A_ZZ);
  assert(instance.values.at(alias.output).admissible_layouts == std::vector<al::LayoutSpec>{packed});
}

void TestFloorDivisionAlignment() {
  const auto span = ir::Span::unknown();
  const auto c0 = ir::MakeIndexConst(16, span);
  const auto offset = ir::MakeAdd(c0, ir::MakeFloorDiv(ir::MakeIndexConst(-1, span), c0, span), span);
  const auto call = std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>("kernel"),
                                               std::vector<ir::ExprPtr>{offset}, span);
  const auto entry = std::make_shared<ir::Function>(
      "entry", std::vector<ir::VarPtr>{}, std::vector<ir::ParamDirection>{}, std::vector<ir::TypePtr>{},
      std::make_shared<ir::EvalStmt>(call, span), span, ir::FunctionType::Orchestration);
  const auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{entry}, "floor_div_offset", span);
  assert(al::AnalyzeOrchestration(program).param_steps.count({"kernel", 0}) == 0);
}

// GDN chunk_h publishes two FP16 casts. One also feeds a GM store, so
// the gather can privately repack that value but cannot replace its producer.
void TestSplitGatherWithSharedCast(bool manual_sync = false, bool narrow_lane = false,
                                   std::optional<int> capacity_delta_panels = std::nullopt) {
  const auto span = ir::Span::unknown();
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto* backend = pypto::backend::GetBackendInstance(pypto::backend::BackendType::Ascend950);
  std::vector<int64_t> dims = narrow_lane ? std::vector<int64_t>{8, 16} : std::vector<int64_t>{64, 128};
  if (capacity_delta_panels) {
    const int64_t capacity = static_cast<int64_t>(backend->GetMemSize(ir::MemorySpace::Vec));
    dims = {16, capacity / 32 + *capacity_delta_panels * 16};
  }
  const auto input = std::make_shared<ir::Var>(
      "input", std::make_shared<ir::TensorType>(dims, DataType::FP32, std::nullopt), span);
  const auto output_view =
      manual_sync ? std::optional<ir::TensorView>(ir::TensorView({1, dims[0]}, ir::TensorLayout::DN))
                  : std::nullopt;
  const auto output = std::make_shared<ir::Var>(
      "output", std::make_shared<ir::TensorType>(dims, DataType::FP16, std::nullopt, output_view), span);
  const auto zero = ir::MakeIndexConst(0, span);
  const auto offsets = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{zero, zero}, span);
  const auto shape = std::make_shared<ir::MakeTuple>(ir::As<ir::TensorType>(input->GetType())->shape_, span);
  std::vector<ir::StmtPtr> body;
  const auto bind = [&](const std::string& name, const ir::ExprPtr& expr) {
    auto var = std::make_shared<ir::Var>(name, expr->GetType(), span);
    body.push_back(std::make_shared<ir::AssignStmt>(var, expr, span));
    return var;
  };
  const auto src = bind("src", registry.Create("tile.load", {input, offsets, shape, shape},
                                               {{"target_memory", ir::MemorySpace::Vec}}, span));
  const auto make_cast = [&] {
    return registry.Create("tile.cast", {src},
                           {{"target_type", DataType::FP16}, {"mode", 1}, {"saturation_mode", 0}}, span);
  };
  const auto shared = bind("shared", make_cast());
  const auto pressure = manual_sync ? bind("pressure", make_cast()) : nullptr;
  // A NONE gather and two UP_DOWN gathers have distinct split attributes
  // and share the function marker split_aiv without a common split mode.
  bind("gather_none", registry.Create("tile.aic_gather", {shared}, {{"split", ir::kSplitNone}}, span));
  const auto store = registry.Create("tile.store", {shared, offsets, output}, {}, span);
  body.push_back(std::make_shared<ir::EvalStmt>(store, span));
  if (pressure) {
    body.push_back(std::make_shared<ir::EvalStmt>(
        registry.Create("tile.store", {pressure, offsets, output}, {}, span), span));
  }
  const auto gather = [&](const ir::VarPtr& lane) {
    return registry.Create("tile.aic_gather", {lane}, {{"split", ir::kSplitUpDown}}, span);
  };
  bind("joined_shared", gather(shared));
  const auto exclusive = bind("exclusive", make_cast());
  bind("joined_exclusive", gather(exclusive));
  if (!manual_sync && !narrow_lane) {
    // The projected descriptor looks dense until its wider backing is resolved.
    const auto slice_shape = std::make_shared<ir::MakeTuple>(
        std::vector<ir::ExprPtr>{ir::MakeIndexConst(64, span), ir::MakeIndexConst(64, span)}, span);
    const auto view = bind("slice", registry.Create("tile.slice", {shared, slice_shape, offsets}, {}, span));
    const auto tuple = bind("views", std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{view}, span));
    const auto projection = bind("projected", std::make_shared<ir::TupleGetItemExpr>(tuple, 0, span));
    bind("joined_projection", gather(projection));
  }
  if (manual_sync) {
    for (const auto* name : {"system.set_flag", "system.wait_flag"}) {
      auto flag = registry.Create(name, {}, {{"src_pipe", 2}, {"dst_pipe", 3}, {"event_id", 0}}, span);
      body.push_back(std::make_shared<ir::EvalStmt>(flag, span));
    }
  }
  const auto kernel = std::make_shared<ir::Function>(
      "gdn", std::vector<ir::VarPtr>{input, output},
      std::vector<ir::ParamDirection>{ir::ParamDirection::In, ir::ParamDirection::Out},
      std::vector<ir::TypePtr>{}, std::make_shared<ir::SeqStmts>(std::move(body), span), span,
      ir::FunctionType::InCore, std::nullopt, std::nullopt,
      std::vector<std::pair<std::string, std::any>>{{ir::kAttrSplitAiv, true}});
  const auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "gdn", span);
  al::LayoutCostModel model;
  model.SetBackend(*backend);
  const auto check_fallback_adapter = [&](const al::LayoutProblemInstance& instance, int64_t lane_bytes) {
    const auto& region = instance.vec_memory_regions.at(0);
    const size_t position = region.operation_positions.back();
    assert(instance.operations.back().op_name == "tile.aic_gather");
    // The last gather keeps one cast backing live and allocates its own NZ
    // lane for precisely that operation.
    assert(region.original_bytes.at(position) == dims[0] * dims[1] * 2 + lane_bytes);
    assert(region.original_bytes.at(position + 1) == 0);
  };
  if (capacity_delta_panels) {
    // Isolate the mandatory adapter check during extraction. The whole
    // function also has live sources and can exceed UB independently.
    try {
      auto instance = al::ExtractLayoutInstance(program, model);
      assert(*capacity_delta_panels <= 0);
      check_fallback_adapter(instance, dims[0] * dims[1] * 2);
    } catch (const pypto::Error& err) {
      assert(*capacity_delta_panels > 0);
      assert(std::string(err.what()).find("gather NZ adapter exceeds Vec capacity") != std::string::npos);
    }
    return;
  }
  if (manual_sync || narrow_lane) {
    // Manual flags cannot order a new V->MTE3 dependency, and eight rows
    // cannot form an NZ panel. Both cases retain the ordinary gather.
    auto instance = al::ExtractLayoutInstance(program, model);
    for (const auto& op : instance.operations) {
      if (op.op_name != "tile.aic_gather") continue;
      for (const auto& cfg : op.configs) assert(!cfg.vec_to_mat_source);
    }
    check_fallback_adapter(instance, dims[0] * dims[1] * 2);
    if (manual_sync) {
      const auto first_store = std::find_if(instance.operations.begin(), instance.operations.end(),
                                            [](const auto& op) { return op.op_name == "tile.store"; });
      assert(first_store != instance.operations.end());
      const auto col = al::LayoutSpec::ColMajorFlat();
      const auto cfg = std::find_if(first_store->configs.begin(), first_store->configs.end(),
                                    [&](const auto& config) { return config.input_layouts.front() == col; });
      assert(cfg != first_store->configs.end());
      al::LayoutAssignment assignment;
      assignment.op_configs.emplace(first_store->op_id, *cfg);
      auto& region = instance.vec_memory_regions.front();
      const size_t gather_index = static_cast<size_t>(first_store - instance.operations.begin() - 1);
      assert(instance.operations[gather_index].op_name == "tile.aic_gather");
      const size_t position = region.operation_positions.at(gather_index);
      const int64_t lane_bytes = dims[0] * dims[1] * 2;
      region.capacity = region.original_bytes.at(position) + lane_bytes;
      assert(al::CheckVecConversionCapacity(instance, assignment).empty());
      --region.capacity;
      assert(al::CheckVecConversionCapacity(instance, assignment).size() == 1);
      region.original_bytes.at(position) -= lane_bytes;
      assert(al::CheckVecConversionCapacity(instance, assignment).empty());
    }
    return;
  }
  const auto baseline = al::ExtractLayoutInstance(program, model);
  for (bool direct : {false, true}) {
    al::LayoutWritebackBindings bindings;
    model.record_operation_costs = true;
    auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings);
    // Split discovery replaces the provisional generic candidate. Each
    // surviving gather configuration owns a receipt for its actual transfer.
    for (const auto& op : instance.operations) {
      if (op.output != "joined_exclusive") continue;
      const auto ordinary = std::find_if(baseline.operations.begin(), baseline.operations.end(),
                                         [&](const auto& peer) { return peer.op_id == op.op_id; });
      assert(ordinary != baseline.operations.end());
      assert(ordinary->configs == op.configs);
      const auto receipts = std::count_if(
          instance.operation_cost_diagnostics.begin(), instance.operation_cost_diagnostics.end(),
          [&](const auto& record) {
            return record.key == op.op_id && record.query.owner == backend::OperationCostOwner::Handoff &&
                   record.query.split_fifo == true && record.config_index < op.configs.size();
          });
      assert(static_cast<size_t>(receipts) == op.configs.size());
      for (const auto& record : instance.operation_cost_diagnostics) {
        if (record.key != op.op_id || !record.vec_to_mat_cost) continue;
        const auto& cfg = op.configs.at(*record.config_index);
        const auto& cost = *record.vec_to_mat_cost;
        assert(record.legacy_cycles == cost.transfer_cycles);
        assert(cost.TotalCycles() == cfg.op_cost_cycles);
        if (cfg.direct_nz_write) {
          assert(cost.repack == al::VecToMatCost::Repack::None && cost.repack_cycles == 0);
          assert(cost.store_cycles == 0);
          assert(cfg.RequiredSourceLayout() == cfg.ExecutionInputLayout(0));
        } else {
          assert(cost.repack == al::VecToMatCost::Repack::Private && cost.repack_cycles > 0);
          assert(cost.store_cycles == 0);
        }
      }
    }
    check_fallback_adapter(instance, 64 * 64 * 2);
    if (!direct) {
      const auto find_shared = [](const al::LayoutProblemInstance& problem) {
        return std::find_if(problem.operations.begin(), problem.operations.end(),
                            [](const auto& op) { return op.output == "joined_shared"; });
      };
      const auto shared = find_shared(instance);
      assert(shared != instance.operations.end() && shared->configs.size() == 2);
      const auto plain = al::LayoutSpec::FractalNZ();
      const auto padded = al::LayoutSpec::FractalNZRowPlusOne();
      for (const auto& cfg : shared->configs) {
        assert(cfg.local_vec_conversions.size() == 1);
      }
      const auto ordinary = al::SolveAutoLayout(instance);
      assert(ordinary.WritebackAssignment().op_configs.at(shared->op_id).ExecutionInputLayout(0) == padded);
      auto repeated = model;
      repeated.expected_uses = 7;
      const auto repeated_instance = al::ExtractLayoutInstance(program, repeated);
      assert(find_shared(repeated_instance)->configs == shared->configs);
      auto forced = model;
      forced.vec_to_mat_force = {backend::VecToMatProtocol::MixedFifo, plain, false};
      const auto forced_instance = al::ExtractLayoutInstance(program, forced);
      assert(find_shared(forced_instance)->configs.size() == 1);
      assert(find_shared(forced_instance)->configs.front().ExecutionInputLayout(0) == plain);
      auto overridden = model;
      overridden.use_comparable_operation_costs = true;
      const auto overridden_instance = al::ExtractLayoutInstance(program, overridden);
      assert(find_shared(overridden_instance)->configs == shared->configs);

      // Model co-resident usage at the first gather with room for one plain
      // copy. Only the extra row of the padded allocation exceeds capacity.
      auto tight = instance;
      auto& region = tight.vec_memory_regions.front();
      const auto index = static_cast<size_t>(shared - instance.operations.begin());
      const auto position = region.operation_positions.at(index - region.first_operation);
      const auto plain_bytes = tight.values.at(shared->inputs.front()).PhysicalVecByteSize(plain);
      region.original_bytes.at(position) = static_cast<int64_t>(region.capacity) - plain_bytes;
      assert(al::CheckVecConversionCapacity(tight, ordinary.Assignment()).size() == 1);
      const auto repaired = al::SolveAutoLayout(tight);
      assert(repaired.WritebackAssignment().op_configs.at(shared->op_id).ExecutionInputLayout(0) == plain);
    }
    size_t gathers = 0;
    for (auto& op : instance.operations) {
      if (op.op_name != "tile.aic_gather") continue;
      assert(!op.configs.empty());
      if (!op.configs.front().vec_to_mat_source) continue;
      const bool sole = gathers++ == 1;
      assert(op.configs.size() == (sole ? 4U : 2U));
      for (auto& cfg : op.configs) {
        const bool padded = cfg.PhysicalHandoffLayout() == al::LayoutSpec::FractalNZRowPlusOne();
        if (!padded || cfg.direct_nz_write.has_value() != (sole && direct)) cfg.op_cost_cycles += 1e5;
      }
    }
    assert(gathers == 2);
    const auto solution = al::SolveAutoLayout(instance);
    const auto& assignment = solution.WritebackAssignment();
    const auto written = al::detail::ApplySolvedLayout(instance, std::move(bindings), assignment);
    struct CheckConsumers : ir::IRVisitor {
      int gathers = 0;
      int stores = 0;
      int projected_gathers = 0;
      void VisitExpr_(const ir::CallPtr& call) override {
        if (ir::IsOp(call, "tile.aic_gather") && call->GetKwarg<int>("split", 0) == ir::kSplitUpDown) {
          const auto lane = ir::As<ir::TileType>(call->args_.front()->GetType());
          if (ir::IsConstValue(lane->shape_[1], 64)) {
            assert(!call->HasAttr(pypto::backend::kVecToMatSourceSelectedAttr));
            assert(al::EffectiveTileLayout(lane) == al::LayoutSpec::RowMajorFlat());
            ++projected_gathers;
          } else {
            assert(call->HasAttr(pypto::backend::kVecToMatSourceSelectedAttr));
            assert(al::EffectiveTileLayout(lane) == al::LayoutSpec::FractalNZRowPlusOne());
            ++gathers;
          }
        } else if (ir::IsOp(call, "tile.store")) {
          assert(al::EffectiveTileLayout(ir::As<ir::TileType>(call->args_.front()->GetType())) ==
                 al::LayoutSpec::RowMajorFlat());
          ++stores;
        }
        IRVisitor::VisitExpr_(call);
      }
    } observed;
    observed.VisitStmt(written->GetFunction("gdn")->body_);
    assert(observed.gathers == 2 && observed.projected_gathers == 1 && observed.stores == 1);
    assert(written->functions_.size() == (direct ? 2U : 1U));
  }
}

enum class SharedNativeCase { Shared, FlatReader, AliasValidity, SeparateBlock, Split };

void TestFixedHandoffGraphUnderRepricing(const ir::ProgramPtr& program, const backend::Backend& target) {
  constexpr double fast_rate = 192;
  constexpr double slow_rate = 96;
  al::LayoutCostModel model;
  model.SetBackend(target);
  model.mte2_vec_bytes_per_cycle = fast_rate;
  const auto baseline = al::ExtractLayoutInstance(program, model);
  al::LayoutWritebackBindings baseline_bindings;
  model.record_operation_costs = true;
  const auto observed = al::ExtractLayoutInstance(program, model, {}, {}, &baseline_bindings);
  al::LayoutWritebackBindings slow_bindings;
  model.mte2_vec_bytes_per_cycle = slow_rate;
  const auto slow = al::ExtractLayoutInstance(program, model, {}, {}, &slow_bindings);
  const al::IndexedProblem baseline_index(baseline), observed_index(observed), slow_index(slow);

  // The two dense GM-to-Vec loads are common to the native and register writers.
  // Their changed rate leaves producer implementations, transfers and storage fixed.
  const auto check_projection = [&](const al::LayoutProblemInstance& candidate,
                                    const al::IndexedProblem& candidate_index, double cycles_per_byte_delta) {
    assert(candidate.value_order == baseline.value_order);
    for (size_t i = 0; i < baseline_index.Values().size(); ++i) {
      const auto& base = baseline_index.Values()[i];
      const auto& peer = candidate_index.Values()[i];
      const auto& value = baseline.values.at(base.name);
      const auto& other = candidate.values.at(base.name);
      assert(other.admissible_layouts == value.admissible_layouts);
      assert(peer.layouts == base.layouts && peer.conv_costs == base.conv_costs);
      assert(peer.unsupported_target_masks == base.unsupported_target_masks);
      if (value.memory_space != ir::MemorySpace::Vec) continue;
      for (const auto& layout : base.layouts) {
        assert(other.PhysicalVecByteSize(layout) == value.PhysicalVecByteSize(layout));
      }
    }
    assert(candidate.vec_memory_regions.size() == baseline.vec_memory_regions.size());
    for (size_t i = 0; i < baseline.vec_memory_regions.size(); ++i) {
      const auto& base = baseline.vec_memory_regions[i];
      const auto& peer = candidate.vec_memory_regions[i];
      assert(peer.capacity == base.capacity && peer.original_bytes == base.original_bytes);
      assert(peer.operation_positions == base.operation_positions &&
             peer.copy_positions == base.copy_positions);
      assert(peer.last_uses == base.last_uses && peer.backings == base.backings);
    }
    assert(candidate.operations.size() == baseline.operations.size());
    size_t vec_loads = 0;
    for (size_t i = 0; i < baseline.operations.size(); ++i) {
      const auto& base = baseline.operations[i];
      const auto& peer = candidate.operations[i];
      assert(peer.op_id == base.op_id && peer.inputs == base.inputs && peer.output == base.output);
      assert(peer.invocations == base.invocations && peer.configs.size() == base.configs.size());
      const auto& output = baseline.values.at(base.output);
      const bool is_vec_load = base.op_name == "tile.load" && output.memory_space == ir::MemorySpace::Vec;
      vec_loads += is_vec_load;
      const double delta = is_vec_load ? output.ByteSize() * cycles_per_byte_delta : 0;
      for (size_t j = 0; j < base.configs.size(); ++j) {
        auto config = peer.configs[j];
        assert(std::abs(config.op_cost_cycles - (base.configs[j].op_cost_cycles + delta)) < 1e-9);
        assert(std::abs(candidate_index.Ops()[i].costs[j] -
                        (baseline_index.Ops()[i].costs[j] + base.invocations * delta)) < 1e-9);
        config.op_cost_cycles = base.configs[j].op_cost_cycles;
        assert(config == base.configs[j]);  // Includes source requirements, padding and private copies.
      }
    }
    assert(vec_loads == 2);
  };
  constexpr double cycles_per_byte_delta = 1.0 / slow_rate - 1.0 / fast_rate;
  constexpr double extra_load_cycles = (64 + 1) * 144 * 2 * cycles_per_byte_delta;
  check_projection(observed, observed_index, 0);
  check_projection(slow, slow_index, cycles_per_byte_delta);

  const auto baseline_result = al::SolveTreewidthDP(baseline);
  const auto observed_result = al::SolveTreewidthDP(observed);
  const auto slow_result = al::SolveTreewidthDP(slow);
  const auto& assignment = baseline_result.WritebackAssignment();
  const auto& observed_assignment = observed_result.WritebackAssignment();
  const auto& slow_assignment = slow_result.WritebackAssignment();
  const auto choices = baseline_index.InitialChoices(assignment);
  assert(observed_index.InitialChoices(observed_assignment) == choices);
  assert(slow_index.InitialChoices(slow_assignment) == choices);
  assert(assignment.value_layouts == slow_assignment.value_layouts);
  assert(al::EstimateVecPeaks(baseline, assignment) == al::EstimateVecPeaks(slow, slow_assignment));
  assert(observed_result.TotalCostCycles() == baseline_result.TotalCostCycles());
  assert(std::abs(slow_result.TotalCostCycles() - baseline_result.TotalCostCycles() - extra_load_cycles) <
         1e-9);
  const auto observed_ir =
      al::detail::ApplySolvedLayout(observed, std::move(baseline_bindings), observed_assignment);
  const auto slow_ir = al::detail::ApplySolvedLayout(slow, std::move(slow_bindings), slow_assignment);
  ir::assert_structural_equal(observed_ir, slow_ir);
}

void TestSharedNativeProducer(SharedNativeCase testcase) {
  const auto span = ir::Span::unknown();
  const auto& ops = ir::OpRegistry::GetInstance();
  const auto* target = backend::GetBackendInstance(backend::BackendType::Ascend950);
  const auto tensor = [&](const char* name, int64_t rows) {
    auto type =
        std::make_shared<ir::TensorType>(std::vector<int64_t>{rows, 144}, DataType::FP16, std::nullopt);
    return std::make_shared<ir::Var>(name, type, span);
  };
  const auto x = tensor("x", 64);
  const auto scale = tensor("scale", 1);
  const auto k = [](int64_t n) { return ir::MakeIndexConst(n); };
  const auto offsets = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{k(0), k(0)}, span);
  std::vector<ir::StmtPtr> body;
  const auto assign = [&](const char* name, const ir::CallPtr& call) {
    const auto v = std::make_shared<ir::Var>(name, call->GetType(), span);
    return std::make_shared<ir::AssignStmt>(v, call, span);
  };
  const auto load = [&](const char* name, const ir::VarPtr& arg) {
    const auto shape = std::make_shared<ir::MakeTuple>(ir::As<ir::TensorType>(arg->GetType())->shape_, span);
    const auto stmt = assign(name, ops.Create("tile.load", {arg, offsets, shape, shape},
                                              {{"target_memory", ir::MemorySpace::Vec}}, span));
    body.push_back(stmt);
    return stmt->var_;
  };
  const auto lhs = load("lhs", x);
  const auto rhs = load("rhs", scale);
  const auto producer = assign("product", ops.Create("tile.col_expand_mul", {lhs, rhs}, span));
  body.push_back(producer);
  const auto to_mat =
      ops.Create("tile.move", {producer->var_}, {{"target_memory", ir::MemorySpace::Mat}}, span);
  body.push_back(assign("first", to_mat));
  if (testcase == SharedNativeCase::FlatReader) {
    body.push_back(assign("flat_reader", ops.Create("tile.col_sum", {producer->var_}, span)));
  } else if (testcase == SharedNativeCase::AliasValidity) {
    const auto alias = std::make_shared<ir::Var>("alias", producer->var_->GetType(), span);
    body.push_back(std::make_shared<ir::AssignStmt>(alias, producer->var_, span));
    body.push_back(assign("narrowed", ops.Create("tile.set_validshape", {alias, k(64), k(128)}, span)));
  }
  const auto second = assign(
      "second", ops.Create("tile.move", {producer->var_}, {{"target_memory", ir::MemorySpace::Mat}}, span));
  if (testcase == SharedNativeCase::SeparateBlock) {
    const auto i = std::make_shared<ir::Var>("i", k(0)->GetType(), span);
    const auto loop_body = std::make_shared<ir::ControlFlowBody>(std::vector<ir::StmtPtr>{second},
                                                                 std::vector<ir::ExprPtr>{}, span);
    body.push_back(std::make_shared<ir::ForStmt>(i, k(0), k(2), k(1), std::vector<ir::IterArgPtr>{},
                                                 loop_body, std::vector<ir::VarPtr>{}, span));
  } else {
    body.push_back(second);
  }
  body.push_back(std::make_shared<ir::ReturnStmt>(span));
  std::vector<std::pair<std::string, std::any>> attrs;
  if (testcase == SharedNativeCase::Split)
    attrs.emplace_back("split", static_cast<int>(ir::SplitMode::UpDown));
  const auto func = std::make_shared<ir::Function>(
      "producer", std::vector<ir::VarPtr>{x, scale},
      std::vector<ir::ParamDirection>{ir::ParamDirection::In, ir::ParamDirection::In},
      std::vector<ir::TypePtr>{}, std::make_shared<ir::SeqStmts>(std::move(body), span), span,
      ir::FunctionType::InCore, std::nullopt, std::nullopt, std::move(attrs));
  const auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{func}, "shared_producer", span);
  al::LayoutCostModel model;
  model.SetBackend(*target);
  al::LayoutWritebackBindings bindings;
  const auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings);
  // A flat reader rules out direct NZ stores. The flat column arithmetic
  // still runs the same row loop, regardless of who consumes the result.
  if (testcase == SharedNativeCase::Shared || testcase == SharedNativeCase::FlatReader) {
    const auto flat_cost = [](const al::LayoutProblemInstance& problem) {
      for (const auto& op : problem.operations) {
        if (op.op_name != "tile.col_expand_mul") continue;
        for (const auto& config : op.configs) {
          if (config.output_layout == al::LayoutSpec::RowMajorFlat()) return config.op_cost_cycles;
        }
      }
      return -1.0;
    };
    assert(std::abs(flat_cost(instance) - (19 + 64 * (6.3 + 1.05))) < 1e-9);
    al::LayoutCostModel a2;
    a2.SetBackend(*backend::GetBackendInstance(backend::BackendType::Ascend910));
    assert(flat_cost(al::ExtractLayoutInstance(program, a2)) == a2.EstimateVecWorkCost(64 * 144));
  }
  if (testcase != SharedNativeCase::Shared) {
    assert(bindings.nz_register_producers.empty());
    return;
  }
  TestFixedHandoffGraphUnderRepricing(program, *target);
  TestFixedHandoffGraphUnderRepricing(program, *backend::GetBackendInstance(backend::BackendType::Ascend910));
  assert(bindings.nz_register_producers.size() == 2);
  const auto& group = bindings.nz_register_producers.begin()->second;
  for (const auto& [_, plan] : bindings.nz_register_producers) assert(plan == group);
  assert(group->shared_readers == 2);
  const auto flat = al::LayoutSpec::RowMajorFlat();
  const auto plain = al::LayoutSpec::FractalNZ();
  const auto padded = al::LayoutSpec::FractalNZRowPlusOne();
  const auto source = bindings.sites.begin()->second.value_names.at(producer->var_.get());
  const auto producer_id = *instance.values.at(source).producer_op_id;
  const auto producer_op = std::find_if(instance.operations.begin(), instance.operations.end(),
                                        [&](const auto& op) { return op.op_id == producer_id; });
  assert(producer_op != instance.operations.end());
  const auto base = std::find_if(producer_op->configs.begin(), producer_op->configs.end(),
                                 [&](const auto& cfg) { return cfg.output_layout == flat; });
  assert(base != producer_op->configs.end());
  const auto force = [&](al::LayoutProblemInstance& problem, bool direct, const al::LayoutSpec& pitch,
                         bool second_direct, const al::LayoutSpec& second_pitch) {
    int readers = 0;
    for (auto& op : problem.operations) {
      if (!bindings.nz_register_producers.count(op.op_id)) continue;
      const bool is_direct = readers == 0 ? direct : second_direct;
      const auto& requested = readers++ == 0 ? pitch : second_pitch;
      auto& configs = op.configs;
      configs.erase(std::remove_if(configs.begin(), configs.end(),
                                   [&](const auto& cfg) {
                                     return cfg.direct_nz_write.has_value() != is_direct ||
                                            !cfg.local_vec_conversions.empty() ||
                                            cfg.ExecutionInputLayout(*cfg.vec_to_mat_source) != requested;
                                   }),
                    configs.end());
      assert(configs.size() == 1);
    }
    assert(readers == 2);
  };
  for (const auto& pitch : {plain, padded}) {
    std::array<double, 2> totals{};
    for (const bool direct : {false, true}) {
      auto trial = instance;
      force(trial, direct, pitch, direct, pitch);
      const auto solved = al::SolveAutoLayout(trial);
      const auto& assignment = solved.WritebackAssignment();
      const auto& written_producer = assignment.op_configs.at(producer_id);
      assert(written_producer.output_layout == (direct ? pitch : flat));
      const double copy_cycles = instance.EstimateConversionCost(instance.values.at(source), flat, pitch);
      const auto& tile = pitch == padded ? group->padded_type : group->nz_type;
      const double writer_cycles =
          direct ? al::EstimateNzTileProducerCost(
                       model, std::get<al::NativeTileRecipe>(group->recipe).tile_producer, *tile)
                 : base->op_cost_cycles;
      assert(written_producer.op_cost_cycles == writer_cycles);
      assert(solved.breakdown.per_op_costs.at(producer_id) == writer_cycles);
      double other_cycles = 0;
      double transfer_cycles = 0;
      for (const auto& op : trial.operations) {
        if (op.op_id == producer_id) continue;
        const auto charged = solved.breakdown.per_op_costs.at(op.op_id);
        if (bindings.nz_register_producers.count(op.op_id)) {
          const auto transfer = al::detail::EstimateVecToMatTransfer(model, instance.values.at(source),
                                                                     instance.values.at(op.output), false);
          assert(charged == transfer.TotalCycles());
          transfer_cycles += transfer.TotalCycles();
        } else {
          other_cycles += charged;
        }
      }
      const auto expected_total = writer_cycles + transfer_cycles + other_cycles + (direct ? 0 : copy_cycles);
      assert(std::abs(solved.TotalCostCycles() - expected_total) < 1e-9);
      const auto copies =
          std::count_if(solved.conversions.begin(), solved.conversions.end(),
                        [&](const auto& conversion) { return conversion.value_name == source; });
      assert(copies == (direct ? 0 : 1));
      if (!direct) {
        const auto copy =
            std::find_if(solved.conversions.begin(), solved.conversions.end(),
                         [&](const auto& conversion) { return conversion.value_name == source; });
        assert(copy->consumer_op_ids.size() == 2 && copy->cost_cycles == copy_cycles);
      }
      totals[direct] = solved.TotalCostCycles();
      const auto written = al::detail::ApplySolvedLayout(trial, bindings, assignment);
      assert(written->functions_.size() == (direct ? 2U : 1U));
      std::vector<ir::ExprPtr> forwarded;
      const auto seq = ir::As<ir::SeqStmts>(written->GetFunction("producer")->body_);
      for (const auto& stmt : seq->stmts_) {
        const auto assign = ir::As<ir::AssignStmt>(stmt);
        const auto call = assign ? ir::As<ir::Call>(assign->value_) : nullptr;
        if (call && call->HasAttr(backend::kVecToMatFifoHandoffAttr))
          forwarded.push_back(call->args_.front());
      }
      assert(forwarded.size() == 2 && forwarded[0] == forwarded[1]);
      assert(al::EffectiveTileLayout(ir::As<ir::TileType>(forwarded[0]->GetType())) == pitch);
      if (direct && pitch == padded) {
        const auto& reader_id = bindings.nz_register_producers.begin()->first;
        const auto must_reject = [&](const al::LayoutAssignment& invalid, al::LayoutWritebackBindings plans,
                                     std::string_view diagnostic) {
          try {
            al::detail::ApplySolvedLayout(trial, std::move(plans), invalid);
            assert(false && "malformed direct write accepted");
          } catch (const pypto::Error& error) {
            assert(std::string_view(error.what()).find(diagnostic) != std::string_view::npos);
          }
        };
        auto missing_plan = bindings;
        missing_plan.nz_register_producers.erase(reader_id);
        must_reject(assignment, std::move(missing_plan), "no writeback plan");

        auto invalid = assignment;
        auto& reader = invalid.op_configs.at(reader_id);
        reader.required_source_layout = plain;
        must_reject(invalid, bindings, "must use the same NZ pitch");

        reader.input_layouts.at(*reader.vec_to_mat_source) = plain;
        reader.direct_nz_write = al::NzWritePitch::Plain;
        reader.register_padding_begin.reset();
        must_reject(invalid, bindings, "readers require a common producer pitch");
      }
    }
    assert(totals[0] != totals[1]);
  }
  for (const bool second_direct : {false, true}) {
    auto trial = instance;
    force(trial, true, plain, second_direct, padded);
    const auto result = al::SolveAutoLayout(trial);
    assert(!result.writeback_issues.empty());
  }

  auto plain_only = instance;
  force(plain_only, true, plain, true, plain);
  auto padded_only = instance;
  force(padded_only, true, padded, true, padded);
  const auto plain_peak =
      al::EstimateVecPeaks(plain_only, al::SolveAutoLayout(plain_only).Assignment()).front();
  const auto padded_result = al::SolveAutoLayout(padded_only);
  const auto padded_peak = al::EstimateVecPeaks(padded_only, padded_result.Assignment()).front();
  assert(plain_peak && padded_peak && *padded_peak - *plain_peak == 9 * 32);
  padded_only.vec_memory_regions.front().capacity = *padded_peak - 1;
  assert(!al::CheckVecConversionCapacity(padded_only, padded_result.Assignment()).empty());
}

enum class NativeTileCase {
  Cast,
  Multiply,
  MultiplySinglePanel,
  Add,
  AddBF16,
  AddPartialPanel,
  AddPartialValidity
};

struct NativeTilePricingCase {
  int64_t width;
  double padded_cycles;
  bool register_selected;
};

void AssertColExpandAddHelper(const ir::ProgramPtr& program, DataType dtype, bool padded) {
  ir::FunctionPtr helper;
  for (const auto& [_, func] : program->functions_) {
    if (func->func_type_ != ir::FunctionType::VF) continue;
    assert(!helper);
    helper = func;
  }
  assert(helper && helper->params_.size() == 3 && helper->return_types_.size() == 1);
  const auto& dest = helper->params_.back();
  assert(helper->param_directions_.back() == ir::ParamDirection::InOut);
  const auto expected = padded ? al::LayoutSpec::FractalNZRowPlusOne() : al::LayoutSpec::FractalNZ();
  assert(al::EffectiveTileLayout(ir::As<ir::TileType>(dest->GetType())) == expected);
  assert(al::EffectiveTileLayout(ir::As<ir::TileType>(helper->return_types_.front())) == expected);

  const auto body = ir::As<ir::SeqStmts>(helper->body_);
  const auto scope = ir::As<ir::RegScopeStmt>(body->stmts_.front());
  const auto reg_body = ir::As<ir::SeqStmts>(scope->body_);
  const auto loop = ir::As<ir::ForStmt>(reg_body->stmts_.back());
  assert(loop && ir::IsConstValue(loop->start_, 0) && ir::IsConstValue(loop->stop_, 32) &&
         ir::IsConstValue(loop->step_, 1));
  const auto span = loop->span_;
  const auto offset = [&](int64_t row_stride, int64_t chunk) {
    return ir::MakeAdd(ir::MakeMul(loop->loop_var_, ir::MakeIndexConst(row_stride), span),
                       ir::MakeIndexConst(chunk), span);
  };
  const auto k = [](int64_t number) { return ir::MakeIndexConst(number); };
  std::unordered_map<const ir::Var*, ir::CallPtr> defs;
  const auto remember = [&](const ir::StmtPtr& stmt) {
    if (const auto assign = ir::As<ir::AssignStmt>(stmt)) {
      if (const auto call = ir::As<ir::Call>(assign->value_)) defs.emplace(assign->var_.get(), call);
    }
  };
  for (const auto& stmt : reg_body->stmts_) remember(stmt);
  for (const auto& stmt : loop->body_->stmts_->stmts_) remember(stmt);
  const auto operand = [&](const ir::ExprPtr& expr) { return defs.at(ir::AsVarLike(expr).get()); };
  int stores = 0;
  const int pitch = padded ? 33 : 32;
  for (const auto& stmt : loop->body_->stmts_->stmts_) {
    const auto call = ir::As<ir::Call>(ir::As<ir::AssignStmt>(stmt)->value_);
    if (!ir::IsOp(call, "reg.store")) continue;
    const bool tail = stores != 0;
    const int chunk = 128 * stores++;
    const auto add = operand(call->args_.at(2));
    const auto& mask = call->args_.at(3);
    assert(ir::IsOp(add, "reg.add") && add->args_.at(2) == mask);
    assert(add->GetKwarg<std::string>("pmode") == "zero");
    assert(ir::As<ir::RegType>(add->GetType())->GetDType() == dtype);
    assert(ir::As<ir::RegType>(mask->GetType())->GetShape() == (tail ? 16 : 128));
    assert(call->args_.at(0) == dest && call->GetKwarg<int>("block_stride") == pitch);
    ir::assert_structural_equal(call->args_.at(1), offset(16, chunk * pitch));
    const auto lhs = operand(add->args_.at(0));
    const auto rhs = operand(add->args_.at(1));
    assert(ir::IsOp(lhs, tail ? "reg.gather" : "reg.load"));
    assert(ir::IsOp(rhs, tail ? "reg.gather" : "reg.load"));
    assert(lhs->args_.front() == helper->params_[0] && rhs->args_.front() == helper->params_[1]);
    ir::assert_structural_equal(lhs->args_.back(), offset(144, chunk));
    ir::assert_structural_equal(rhs->args_.back(), k(chunk));
    if (tail) assert(lhs->args_.at(2) == mask && rhs->args_.at(2) == mask);
  }
  assert(stores == 2);

  struct Copies : ir::IRVisitor {
    size_t creates = 0;
    void VisitExpr_(const ir::CallPtr& op) override {
      assert(!op->HasAttr(backend::kVecToMatRepackAttr));
      assert(!ir::IsOp(op, "tile.col_expand_add"));
      if (ir::IsOp(op, "tile.create")) ++creates;
      IRVisitor::VisitExpr_(op);
    }
  } copies;
  copies.VisitStmt(program->GetFunction("native_tile_fifo")->body_);
  assert(copies.creates == 1);
}

void TestNativeTileRecipeRoutes(NativeTileCase testcase,
                                std::optional<NativeTilePricingCase> pricing = std::nullopt) {
  const bool cast = testcase == NativeTileCase::Cast;
  const bool single_panel = testcase == NativeTileCase::MultiplySinglePanel;
  const bool add = !cast && !single_panel && testcase != NativeTileCase::Multiply;
  const bool supported =
      testcase != NativeTileCase::AddPartialPanel && testcase != NativeTileCase::AddPartialValidity;
  const int64_t width = pricing                                       ? pricing->width
                        : testcase == NativeTileCase::AddPartialPanel ? 136
                        : add                                         ? 144
                        : single_panel                                ? 16
                                                                      : 64;
  const auto dtype = add && testcase != NativeTileCase::AddBF16 ? DataType::FP16 : DataType::BF16;
  const auto span = ir::Span::unknown();
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto* backend = pypto::backend::GetBackendInstance(pypto::backend::BackendType::Ascend950);
  const auto& spec = backend->RequireExtension<pypto::backend::AscendLayoutSpec>();
  const auto zero = ir::MakeIndexConst(0, span);
  const auto offsets = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{zero, zero}, span);
  const auto make_tensor = [&](const char* name, int64_t rows, int64_t cols, DataType dtype) {
    return std::make_shared<ir::Var>(
        name, std::make_shared<ir::TensorType>(std::vector<int64_t>{rows, cols}, dtype, std::nullopt), span);
  };
  const auto a = make_tensor("a", 32, width, cast ? DataType::FP32 : dtype);
  const auto scale = make_tensor("scale", 1, width, dtype);
  const auto b = make_tensor("b", width, 32, dtype);
  const auto out = make_tensor("out", 32, 32, DataType::FP32);
  std::vector<ir::StmtPtr> body;
  const auto bind = [&](const std::string& name, const ir::CallPtr& call) {
    auto var = std::make_shared<ir::Var>(name, call->GetType(), span);
    body.push_back(std::make_shared<ir::AssignStmt>(var, call, span));
    return var;
  };
  const auto load = [&](const ir::VarPtr& input, ir::MemorySpace space) {
    const auto type = ir::As<ir::TensorType>(input->GetType());
    const auto shape = std::make_shared<ir::MakeTuple>(type->shape_, span);
    const auto valid =
        input == a && testcase == NativeTileCase::AddPartialValidity
            ? std::make_shared<ir::MakeTuple>(
                  std::vector<ir::ExprPtr>{ir::MakeIndexConst(32), ir::MakeIndexConst(width - 16)}, span)
            : shape;
    return registry.Create("tile.load", {input, offsets, shape, valid}, {{"target_memory", space}}, span);
  };
  const auto move = [&](const ir::VarPtr& tile, ir::MemorySpace space) {
    return registry.Create("tile.move", {tile}, {{"target_memory", space}}, span);
  };
  const auto a_vec = bind("a_vec", load(a, ir::MemorySpace::Vec));
  ir::VarPtr produced;
  if (!cast) {
    const auto scale_vec = bind("scale_vec", load(scale, ir::MemorySpace::Vec));
    produced = bind("scaled", registry.Create(add ? "tile.col_expand_add" : "tile.col_expand_mul",
                                              {a_vec, scale_vec}, span));
  } else {
    produced =
        bind("casted",
             registry.Create("tile.cast", {a_vec},
                             {{"target_type", DataType::BF16}, {"mode", 1}, {"saturation_mode", 0}}, span));
  }
  const auto handoff_call = move(produced, ir::MemorySpace::Mat);
  const auto a_mat = bind("a_mat", handoff_call);
  std::vector<ir::TypePtr> return_types;
  if (supported) {
    const auto a_left = bind("a_left", move(a_mat, ir::MemorySpace::Left));
    const auto b_mat = bind("b_mat", load(b, ir::MemorySpace::Mat));
    const auto b_right = bind("b_right", move(b_mat, ir::MemorySpace::Right));
    const auto acc = bind("acc", registry.Create("tile.matmul", {a_left, b_right}, span));
    const auto stored = bind("stored", registry.Create("tile.store", {acc, offsets, out}, span));
    body.push_back(std::make_shared<ir::ReturnStmt>(std::vector<ir::ExprPtr>{stored}, span));
    return_types.push_back(out->GetType());
  } else {
    body.push_back(std::make_shared<ir::ReturnStmt>(span));
  }
  std::vector<ir::VarPtr> params{a, b, out};
  std::vector<ir::ParamDirection> dirs{ir::ParamDirection::In, ir::ParamDirection::In,
                                       ir::ParamDirection::Out};
  if (!cast) {
    params.insert(params.begin() + 1, scale);
    dirs.insert(dirs.begin() + 1, ir::ParamDirection::In);
  }
  const auto kernel = std::make_shared<ir::Function>(
      "native_tile_fifo", std::move(params), std::move(dirs), std::move(return_types),
      std::make_shared<ir::SeqStmts>(std::move(body), span), span, ir::FunctionType::InCore);
  const auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "native_tile_fifo", span);

  const auto plans = al::FindNzRegisterProducers(program, spec, ir::FindSplitFifoSlots(program));
  if (!supported) {
    assert(plans.size() == 0);
    return;
  }
  assert(plans.size() == 1U);
  const auto caps = plans.CapabilitiesFor(handoff_call);
  assert(caps.has_value());
  assert(caps->requires_single_use_whole_tile);
  const auto& recipe = std::get<al::NativeTileRecipe>(caps->plan->recipe);
  assert(recipe.tile_producer->op_->name_ == (cast  ? "tile.cast"
                                              : add ? "tile.col_expand_add"
                                                    : "tile.col_expand_mul"));
  assert(caps->implementations.size() == 2U);
  assert(caps->FindImplementation(al::LayoutSpec::FractalNZ()) != nullptr);
  assert(caps->FindImplementation(al::LayoutSpec::FractalNZRowPlusOne()) != nullptr);

  const auto flat = al::LayoutSpec::RowMajorFlat();
  const auto plain = al::LayoutSpec::FractalNZ();
  const auto padded = al::LayoutSpec::FractalNZRowPlusOne();
  al::LayoutCostModel model;
  model.SetBackend(*backend);
  al::LayoutWritebackBindings bindings;
  const auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings);
  assert(bindings.nz_register_producers.size() == 1);
  const auto& handoff_id = bindings.nz_register_producers.begin()->first;
  const auto handoff = std::find_if(instance.operations.begin(), instance.operations.end(),
                                    [&](const auto& op) { return op.op_id == handoff_id; });
  assert(handoff != instance.operations.end());
  assert(std::count_if(handoff->configs.begin(), handoff->configs.end(),
                       [](const auto& cfg) { return cfg.ExecutionInputLayout(0).IsVecToMatNz(); }) == 6);
  const auto& source = instance.values.at(handoff->inputs.front());
  assert(source.has_native_fifo_writer && !source.preferred_shared_repack);
  assert(caps->HasModeledProducer(source));
  assert(!caps->HasModeledProducer(al::ValueNode{}));
  const auto producer = std::find_if(instance.operations.begin(), instance.operations.end(),
                                     [&](const auto& op) { return source.producer_op_id == op.op_id; });
  assert(producer != instance.operations.end() && producer->configs.size() == 3);
  if (pricing) {
    const auto writer = std::find_if(producer->configs.begin(), producer->configs.end(),
                                     [&](const auto& cfg) { return cfg.output_layout == padded; });
    assert(writer != producer->configs.end());
    assert(std::abs(writer->op_cost_cycles - pricing->padded_cycles) < 1e-9);
    const auto solved = al::SolveAutoLayout(instance);
    assert(solved.WritebackAssignment().op_configs.at(handoff_id).direct_nz_write.has_value() ==
           pricing->register_selected);
  }
  if (single_panel) {
    // The panel pitch has no effect when only the first panel is addressed.
    assert(instance.EstimateConversionCost(source, flat, plain) ==
           instance.EstimateConversionCost(source, flat, padded));
    assert(producer->configs[1].op_cost_cycles == producer->configs[2].op_cost_cycles);
  }

  // Profile diagnostics preserve candidates with and without writeback bindings.
  model.record_operation_costs = true;
  const auto observed = al::ExtractLayoutInstance(program, model);
  assert(observed.operations.size() == instance.operations.size());
  for (size_t i = 0; i < observed.operations.size(); ++i) {
    assert(observed.operations[i].configs == instance.operations[i].configs);
  }
  assert(observed.EstimateConversionCost(source, flat, plain) ==
         instance.EstimateConversionCost(source, flat, plain));
  assert(observed.EstimateConversionCost(source, flat, padded) ==
         instance.EstimateConversionCost(source, flat, padded));

  for (const auto& pitch : {plain, padded}) {
    const double pack = instance.EstimateConversionCost(source, flat, pitch);
    std::array<double, 3> costs{};
    size_t count = 0;
    double transfer = -1;
    for (const auto& cfg : handoff->configs) {
      if (cfg.ExecutionInputLayout(0) != pitch) continue;
      const bool direct = cfg.direct_nz_write.has_value();
      const bool private_pack = !cfg.local_vec_conversions.empty();
      assert(cfg.required_source_input == 0 && cfg.vec_to_mat_source == 0);
      assert(cfg.RequiredSourceLayout() == (direct ? pitch : flat));
      assert(cfg.input_layouts.front() == (private_pack ? flat : pitch));
      const double core = cfg.op_cost_cycles - (private_pack ? pack : 0);
      if (transfer < 0) transfer = core;
      assert(std::abs(core - transfer) < 1e-9);
      auto forced = instance;
      forced.operations[handoff - instance.operations.begin()].configs = {cfg};
      if (direct) {
        // The NZ output remains valid when this value cannot materialize a copy.
        forced.values.at(source.name).vec_to_mat_repack_pitches = {};
      }
      const auto solved = al::SolveTreewidthDP(forced);
      const auto& assignment = solved.WritebackAssignment();
      const auto& selected = assignment.op_configs.at(producer->op_id);
      assert(selected.output_layout == (direct ? pitch : flat));
      assert(solved.conversions.size() == (!direct && !private_pack ? 1U : 0U));
      assert(solved.breakdown.conversion_cost_cycles == (!direct && !private_pack ? pack : 0));
      costs.at(count++) = solved.TotalCostCycles();
      const auto rewritten = al::detail::ApplySolvedLayout(forced, bindings, assignment);
      assert(rewritten->functions_.size() == (direct ? 2U : 1U));
      if (add && direct && !pricing) AssertColExpandAddHelper(rewritten, dtype, pitch == padded);
    }
    assert(count == costs.size());
    assert(std::abs(costs[0] - costs[1]) < 1e-9);  // Shared and private TMOV charge the same work once.
    assert(costs[1] != costs[2]);                  // The register writer owns its own instructions.
  }
}

enum class SplitFifoIntervening {
  IndependentScalarAndTile,
  ReadFlatAlias,
  ReadAlloc,
  ControlFlowBoundary,
  SyncEffectBoundary,
};

enum class SplitStoreForm { ExplicitChunk, FoldedOffset, FoldedLoop, OpaqueOffset };

void TestSplitFifoDiscoveryAcrossStatements(SplitFifoIntervening kind,
                                            SplitStoreForm form = SplitStoreForm::ExplicitChunk) {
  const int lanes = form == SplitStoreForm::ExplicitChunk ? 64 : 128;
  using Memory = ir::MemorySpace;
  const auto span = ir::Span::unknown();
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto* backend = pypto::backend::GetBackendInstance(pypto::backend::BackendType::Ascend950);
  const auto& spec = backend->RequireExtension<pypto::backend::AscendLayoutSpec>();
  const auto index = [&](int64_t value) { return ir::MakeIndexConst(value, span); };
  const auto tuple = [&](std::vector<ir::ExprPtr> elems) {
    return std::make_shared<ir::MakeTuple>(std::move(elems), span);
  };

  const auto flat_type = std::make_shared<ir::TileType>(std::vector<int64_t>{16 * lanes}, DataType::BF16,
                                                        std::nullopt, std::nullopt, Memory::Vec);
  const auto alloc_type = std::make_shared<ir::TileType>(std::vector<int64_t>{16, lanes}, DataType::BF16,
                                                         std::nullopt, std::nullopt, Memory::Vec);
  const auto slot_type = std::make_shared<ir::TileType>(std::vector<int64_t>{32, lanes}, DataType::BF16,
                                                        std::nullopt, std::nullopt, Memory::Mat);
  const auto seed_type = std::make_shared<ir::TileType>(std::vector<int64_t>{lanes}, DataType::BF16,
                                                        std::nullopt, std::nullopt, Memory::Vec);

  const auto formal = std::make_shared<ir::Var>("dst", flat_type, span);
  const auto vf_seed = std::make_shared<ir::Var>("vf_seed", seed_type, span);
  const auto row = std::make_shared<ir::Var>("row", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
  const auto chunk =
      std::make_shared<ir::Var>("chunk", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
  const auto mask_call = registry.Create("reg.full_mask", {}, {{"lanes", lanes}}, span);
  const auto mask = std::make_shared<ir::Var>("mask", mask_call->GetType(), span);
  const auto reg_load = registry.Create("reg.load", {vf_seed, index(0)}, {{"lanes", lanes}}, span);
  const auto loaded = std::make_shared<ir::Var>("loaded", reg_load->GetType(), span);
  ir::ExprPtr offset = std::make_shared<ir::Mul>(row, index(lanes), DataType::INDEX, span);
  if (form == SplitStoreForm::ExplicitChunk) {
    offset = std::make_shared<ir::Add>(
        offset, std::make_shared<ir::Mul>(chunk, index(lanes), DataType::INDEX, span), DataType::INDEX, span);
  } else if (form == SplitStoreForm::OpaqueOffset) {
    // Equivalent contiguous producer, outside the direct store address recognizer.
    offset = std::make_shared<ir::Add>(offset, index(0), DataType::INDEX, span);
  }
  const auto reg_store = registry.Create("reg.store", {formal, offset, loaded, mask}, span);
  const auto stored = std::make_shared<ir::Var>("stored", reg_store->GetType(), span);
  const auto inner_loop = std::make_shared<ir::ForStmt>(
      chunk, index(0), index(1), index(1), std::vector<ir::IterArgPtr>{},
      std::make_shared<ir::ControlFlowBody>(
          std::make_shared<ir::SeqStmts>(
              std::vector<ir::StmtPtr>{std::make_shared<ir::AssignStmt>(stored, reg_store, span)}, span),
          std::vector<ir::ExprPtr>{}, span),
      std::vector<ir::VarPtr>{}, span, ir::ForKind::Sequential,
      std::vector<std::pair<std::string, std::any>>{}, std::vector<std::string>{},
      ir::HardwareLoopPolicy::Require);
  const auto outer_loop = std::make_shared<ir::ForStmt>(
      row, index(0), index(16), index(1), std::vector<ir::IterArgPtr>{},
      std::make_shared<ir::ControlFlowBody>(
          std::make_shared<ir::SeqStmts>(
              std::vector<ir::StmtPtr>{
                  form == SplitStoreForm::FoldedLoop
                      ? ir::StmtPtr(std::make_shared<ir::AssignStmt>(stored, reg_store, span))
                      : ir::StmtPtr(inner_loop)},
              span),
          std::vector<ir::ExprPtr>{}, span),
      std::vector<ir::VarPtr>{}, span, ir::ForKind::Sequential,
      std::vector<std::pair<std::string, std::any>>{}, std::vector<std::string>{},
      ir::HardwareLoopPolicy::Require);
  const auto vf = std::make_shared<ir::Function>(
      "split_vf", std::vector<ir::VarPtr>{formal, vf_seed},
      std::vector<ir::ParamDirection>{ir::ParamDirection::InOut, ir::ParamDirection::In},
      std::vector<ir::TypePtr>{},
      std::make_shared<ir::RegScopeStmt>(
          "split_producer",
          std::make_shared<ir::SeqStmts>(
              std::vector<ir::StmtPtr>{std::make_shared<ir::AssignStmt>(mask, mask_call, span),
                                       std::make_shared<ir::AssignStmt>(loaded, reg_load, span), outer_loop},
              span),
          span),
      span, ir::FunctionType::VF);

  const auto zero_i32 = std::make_shared<ir::ConstInt>(0, DataType::INT32, span);
  const auto reserve_call =
      registry.Create("system.reserve_buffer", {},
                      {{"name", std::string("v2c_buf")}, {"size", 128 * lanes}, {"base", 0}}, span);
  const auto reserved = std::make_shared<ir::Var>("v2c_buf", reserve_call->GetType(), span);
  const auto aic_init = registry.Create("system.aic_initialize_pipe", {zero_i32, reserved},
                                        {{"dir_mask", ir::core_affinity::kDirMaskV2C},
                                         {"slot_size", 64 * lanes},
                                         {"slot_num", 2},
                                         {"local_slot_num", 1},
                                         {"id", 0}},
                                        span);
  const auto raw_pop =
      registry.Create("tile.tpop_from_aiv", {}, {{"split", ir::kSplitUpDown}, {"id", 0}}, span);
  const auto typed_pop = std::make_shared<ir::Call>(raw_pop->op_, raw_pop->args_, raw_pop->kwargs_,
                                                    raw_pop->attrs_, slot_type, span);
  const auto popped = std::make_shared<ir::Var>("popped", slot_type, span);
  const auto aic_free =
      registry.Create("system.tfree_to_aiv", {popped}, {{"split", ir::kSplitUpDown}, {"id", 0}}, span);
  const auto cube = std::make_shared<ir::Function>(
      "cube", std::vector<ir::VarPtr>{}, std::vector<ir::ParamDirection>{}, std::vector<ir::TypePtr>{},
      std::make_shared<ir::SeqStmts>(
          std::vector<ir::StmtPtr>{std::make_shared<ir::AssignStmt>(reserved, reserve_call, span),
                                   std::make_shared<ir::EvalStmt>(aic_init, span),
                                   std::make_shared<ir::AssignStmt>(popped, typed_pop, span),
                                   std::make_shared<ir::EvalStmt>(aic_free, span)},
          span),
      span, ir::FunctionType::AIC);

  const auto import_call =
      registry.Create("system.import_peer_buffer", {},
                      {{"name", std::string("v2c_buf")}, {"peer_func", std::string("cube")}}, span);
  const auto imported = std::make_shared<ir::Var>("v2c_peer", import_call->GetType(), span);
  const auto aiv_init = registry.Create("system.aiv_initialize_pipe", {zero_i32, imported},
                                        {{"dir_mask", ir::core_affinity::kDirMaskV2C},
                                         {"slot_size", 64 * lanes},
                                         {"slot_num", 2},
                                         {"local_slot_num", 1},
                                         {"id", 0}},
                                        span);
  const auto seed = std::make_shared<ir::Var>("seed", seed_type, span);
  const auto cond = std::make_shared<ir::Var>("cond", std::make_shared<ir::ScalarType>(DataType::BOOL), span);
  const auto idx_in =
      std::make_shared<ir::Var>("idx_in", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
  const auto create_call = registry.Create("tile.create", {tuple({index(16), index(lanes)})},
                                           {{"dtype", DataType::BF16}, {"target_memory", Memory::Vec}}, span);
  const auto alloc = std::make_shared<ir::Var>("alloc", alloc_type, span);
  const auto reshape_call = registry.Create("tile.reshape", {alloc, tuple({index(16 * lanes)})}, span);
  const auto flat = std::make_shared<ir::Var>("flat", flat_type, span);
  const auto vf_call = std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>("split_vf"),
                                                  std::vector<ir::ExprPtr>{flat, seed}, span);
  const auto push_call =
      registry.Create("tile.tpush_to_aic", {alloc}, {{"split", ir::kSplitUpDown}, {"id", 0}}, span);

  std::vector<ir::StmtPtr> aiv_stmts{
      std::make_shared<ir::AssignStmt>(imported, import_call, span),
      std::make_shared<ir::EvalStmt>(aiv_init, span),
      std::make_shared<ir::AssignStmt>(alloc, create_call, span),
      std::make_shared<ir::AssignStmt>(flat, reshape_call, span),
      std::make_shared<ir::EvalStmt>(vf_call, span),
  };
  switch (kind) {
    case SplitFifoIntervening::IndependentScalarAndTile: {
      const auto scalar_next =
          std::make_shared<ir::Var>("idx_next", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
      const auto other_create =
          registry.Create("tile.create", {tuple({index(16), index(lanes)})},
                          {{"dtype", DataType::BF16}, {"target_memory", Memory::Vec}}, span);
      const auto other_var = std::make_shared<ir::Var>("unrelated", alloc_type, span);
      aiv_stmts.push_back(
          std::make_shared<ir::AssignStmt>(scalar_next, ir::MakeAdd(idx_in, index(1), span), span));
      aiv_stmts.push_back(std::make_shared<ir::AssignStmt>(other_var, other_create, span));
      break;
    }
    case SplitFifoIntervening::ReadFlatAlias: {
      const auto peek_call = registry.Create("tile.read", {flat, tuple({index(0)})}, span);
      const auto peek = std::make_shared<ir::Var>("peek", peek_call->GetType(), span);
      aiv_stmts.push_back(std::make_shared<ir::AssignStmt>(peek, peek_call, span));
      break;
    }
    case SplitFifoIntervening::ReadAlloc: {
      const auto peek_call = registry.Create("tile.read", {alloc, tuple({index(0), index(0)})}, span);
      const auto peek = std::make_shared<ir::Var>("peek", peek_call->GetType(), span);
      aiv_stmts.push_back(std::make_shared<ir::AssignStmt>(peek, peek_call, span));
      break;
    }
    case SplitFifoIntervening::ControlFlowBoundary: {
      const auto empty_body = std::make_shared<ir::ControlFlowBody>(
          std::make_shared<ir::SeqStmts>(std::vector<ir::StmtPtr>{}, span), std::vector<ir::ExprPtr>{}, span);
      aiv_stmts.push_back(
          std::make_shared<ir::IfStmt>(cond, empty_body, empty_body, std::vector<ir::VarPtr>{}, span));
      break;
    }
    case SplitFifoIntervening::SyncEffectBoundary: {
      const auto bar = registry.Create("system.bar_v", {}, {{"core_type", std::string("aiv")}}, span);
      aiv_stmts.push_back(std::make_shared<ir::EvalStmt>(bar, span));
      break;
    }
  }
  aiv_stmts.push_back(std::make_shared<ir::EvalStmt>(push_call, span));

  const auto aiv = std::make_shared<ir::Function>(
      "vec", std::vector<ir::VarPtr>{seed, cond, idx_in},
      std::vector<ir::ParamDirection>{ir::ParamDirection::In, ir::ParamDirection::In, ir::ParamDirection::In},
      std::vector<ir::TypePtr>{}, std::make_shared<ir::SeqStmts>(std::move(aiv_stmts), span), span,
      ir::FunctionType::AIV, std::nullopt, std::nullopt,
      std::vector<std::pair<std::string, std::any>>{{ir::kAttrDualAivDispatch, true}});
  const auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{aiv, cube, vf}, "split_fifo_test", span);

  const auto plans = al::FindNzRegisterProducers(program, spec, ir::FindSplitFifoSlots(program));
  const bool expect_found =
      kind == SplitFifoIntervening::IndependentScalarAndTile && form != SplitStoreForm::OpaqueOffset;
  assert(plans.size() == (expect_found ? 1U : 0U));

  al::LayoutCostModel model;
  model.SetBackend(*backend);
  if (kind == SplitFifoIntervening::IndependentScalarAndTile) {
    for (const auto& layout : {al::LayoutSpec::FractalNZ(), al::LayoutSpec::FractalNZRowPlusOne()}) {
      model.vec_to_mat_force = {pypto::backend::VecToMatProtocol::MixedFifo, layout, false};
      al::LayoutWritebackBindings bindings;
      const auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings);
      const auto assignment = al::SolveAutoLayout(instance).WritebackAssignment();
      const auto rewritten = al::detail::ApplySolvedLayout(instance, std::move(bindings), assignment);
      const auto push =
          ir::As<ir::EvalStmt>(ir::As<ir::SeqStmts>(rewritten->GetFunction("vec")->body_)->stmts_.back());
      assert(al::EffectiveTileLayout(
                 ir::As<ir::TileType>(ir::As<ir::Call>(push->expr_)->args_[0]->GetType())) == layout);
      assert(al::EffectiveTileLayout(
                 ir::As<ir::TileType>(rewritten->GetFunction("split_vf")->params_[0]->GetType())) ==
             al::LayoutSpec::RowMajorFlat());
    }
    model.vec_to_mat_force.reset();
  }
  if (expect_found) {
    const auto caps = plans.CapabilitiesFor(push_call);
    assert(caps.has_value());
    assert(!caps->requires_single_use_whole_tile);
    assert(caps->implementations.size() == 2U);
    assert(caps->FindImplementation(al::LayoutSpec::FractalNZ()) != nullptr);
    assert(caps->FindImplementation(al::LayoutSpec::FractalNZRowPlusOne()) != nullptr);
    assert(caps->plan->store_count == 16.0);
    {
      auto observed = model;
      observed.record_operation_costs = true;
      al::LayoutWritebackBindings bindings;
      const auto instance = al::ExtractLayoutInstance(program, observed, {}, {}, &bindings);
      assert(bindings.nz_register_producers.size() == 1U);
      const auto handoff_id = bindings.nz_register_producers.begin()->first;
      const auto handoff = std::find_if(instance.operations.begin(), instance.operations.end(),
                                        [&](const auto& op) { return op.op_id == handoff_id; });
      assert(handoff != instance.operations.end() && handoff->configs.size() == 4);
      const auto& input = instance.values.at(handoff->inputs.front());
      const auto& output = instance.values.at(handoff->output);
      const auto transfer = al::detail::EstimateVecToMatTransfer(model, input, output, true).TotalCycles();
      size_t handoff_records = 0;
      for (const auto& record : instance.operation_cost_diagnostics) {
        if (record.key != handoff_id || !record.vec_to_mat_cost) continue;
        ++handoff_records;
        const auto& cfg = handoff->configs.at(*record.config_index);
        const auto physical = cfg.PhysicalHandoffLayout();
        const bool direct = cfg.direct_nz_write.has_value();
        const bool plain = physical == al::LayoutSpec::FractalNZ();
        const double pack_cycles = direct ? 0 : model.EstimateVecToMatPackCost(input, physical);
        // Each row performs one store. A direct plain write addresses the
        // remaining BF16 panels separately, with 16 elements per panel.
        const int extra_panel_steps = 16 * (lanes / 16 - 1);
        const double stores =
            16 + (direct && plain
                      ? extra_panel_steps * model.VecToMatAnalyticalCosts().unstaggered_panel_cycles
                      : 0);
        const auto& cost = *record.vec_to_mat_cost;
        assert(record.query.inputs.at(0).compact == physical.compact);
        assert(cfg.RequiredSourceLayout() == al::LayoutSpec::RowMajorFlat());
        assert(cost.repack == (direct ? al::VecToMatCost::Repack::None : al::VecToMatCost::Repack::Private));
        assert(cost.repack_cycles == pack_cycles);
        assert(std::abs(cost.store_cycles - stores) < 1e-9);
        assert(std::abs(cfg.op_cost_cycles - (transfer + stores + pack_cycles)) < 1e-9);
      }
      assert(handoff_records == handoff->configs.size());
      const auto solution = al::SolveAutoLayout(instance);
      assert(solution.writeback_issues.empty());
      const auto assignment = solution.WritebackAssignment();
      assert(assignment.op_configs.at(handoff_id).direct_nz_write);
      const auto rewritten = al::detail::ApplySolvedLayout(instance, std::move(bindings), assignment);
      const auto vf_param = ir::As<ir::TileType>(rewritten->GetFunction("split_vf")->params_[0]->GetType());
      assert(al::EffectiveTileLayout(vf_param).IsVecToMatNz());
    }
    const auto& plan = *caps->plan;
    assert(std::holds_alternative<al::DenseStoreVfRecipe>(plan.recipe));
    assert(ir::FindSplitFifoSlots(program).count(push_call.get()) == 1);
    for (const auto& forced_layout : {al::LayoutSpec::FractalNZ(), al::LayoutSpec::FractalNZRowPlusOne()}) {
      model.vec_to_mat_force = {pypto::backend::VecToMatProtocol::MixedFifo, forced_layout, true};
      al::LayoutWritebackBindings bindings;
      const auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings);
      assert(bindings.nz_register_producers.size() == 1U);
      const auto solution = al::SolveAutoLayout(instance);
      const auto assignment = solution.WritebackAssignment();
      const auto& cfg = assignment.op_configs.at(bindings.nz_register_producers.begin()->first);
      assert(cfg.direct_nz_write);
      assert(cfg.PhysicalHandoffLayout() == forced_layout);
      assert(cfg.register_padding_begin.has_value() ==
             (forced_layout == al::LayoutSpec::FractalNZRowPlusOne()));
      const auto rewritten = al::detail::ApplySolvedLayout(instance, std::move(bindings), assignment);
      const auto pushed_src = ir::As<ir::TileType>(
          ir::As<ir::Call>(
              ir::As<ir::EvalStmt>(ir::As<ir::SeqStmts>(rewritten->GetFunction("vec")->body_)->stmts_.back())
                  ->expr_)
              ->args_[0]
              ->GetType());
      assert(al::EffectiveTileLayout(pushed_src) == forced_layout);
      const auto vf_param = ir::As<ir::TileType>(rewritten->GetFunction("split_vf")->params_[0]->GetType());
      assert(al::EffectiveTileLayout(vf_param) == forced_layout);
      if (form == SplitStoreForm::FoldedOffset || form == SplitStoreForm::FoldedLoop) {
        struct FindStore : ir::IRVisitor {
          std::vector<ir::CallPtr> stores;
          void VisitExpr_(const ir::CallPtr& call) override {
            if (ir::IsOp(call, "reg.store")) stores.push_back(call);
            IRVisitor::VisitExpr_(call);
          }
        } visitor;
        visitor.VisitStmt(rewritten->GetFunction("split_vf")->body_);
        assert(visitor.stores.size() == 1);
        const auto& store = visitor.stores.front();
        const auto base = ir::As<ir::Mul>(store->args_[1]);
        assert(base && base->left_ == row && ir::IsConstValue(base->right_, 16));
        assert(store->GetKwarg<int>("block_stride", 1) ==
               16 + static_cast<int>(forced_layout == al::LayoutSpec::FractalNZRowPlusOne()));
      }
    }
    return;
  }
  al::LayoutWritebackBindings bindings;
  const auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings);
  assert(bindings.nz_register_producers.empty());
  for (const auto& op : instance.operations) {
    for (const auto& cfg : op.configs) assert(!cfg.direct_nz_write);
  }
}

void TestSplitFifoMultiplePendingProducers() {
  using Memory = ir::MemorySpace;
  const auto span = ir::Span::unknown();
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto* backend = pypto::backend::GetBackendInstance(pypto::backend::BackendType::Ascend950);
  const auto& spec = backend->RequireExtension<pypto::backend::AscendLayoutSpec>();
  const auto index = [&](int64_t value) { return ir::MakeIndexConst(value, span); };
  const auto tuple = [&](std::vector<ir::ExprPtr> elems) {
    return std::make_shared<ir::MakeTuple>(std::move(elems), span);
  };

  const auto flat_type = std::make_shared<ir::TileType>(std::vector<int64_t>{1024}, DataType::BF16,
                                                        std::nullopt, std::nullopt, Memory::Vec);
  const auto alloc_type = std::make_shared<ir::TileType>(std::vector<int64_t>{16, 64}, DataType::BF16,
                                                         std::nullopt, std::nullopt, Memory::Vec);
  const auto slot_type = std::make_shared<ir::TileType>(std::vector<int64_t>{32, 64}, DataType::BF16,
                                                        std::nullopt, std::nullopt, Memory::Mat);
  const auto seed_type = std::make_shared<ir::TileType>(std::vector<int64_t>{64}, DataType::FP32,
                                                        std::nullopt, std::nullopt, Memory::Vec);

  const auto make_split_vf = [&](const std::string& name) {
    const auto formal = std::make_shared<ir::Var>("dst", flat_type, span);
    const auto vf_seed = std::make_shared<ir::Var>("vf_seed", seed_type, span);
    const auto row =
        std::make_shared<ir::Var>("row", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
    const auto chunk =
        std::make_shared<ir::Var>("chunk", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
    const auto mask_call = registry.Create("reg.full_mask", {}, {{"lanes", 64}}, span);
    const auto mask = std::make_shared<ir::Var>("mask", mask_call->GetType(), span);
    const auto reg_load = registry.Create("reg.load", {vf_seed, index(0)}, {{"lanes", 64}}, span);
    const auto loaded = std::make_shared<ir::Var>("loaded", reg_load->GetType(), span);
    const auto reg_cast = registry.Create(
        "reg.convert", {loaded},
        {{"dtype", DataType::BF16}, {"rounding", std::string("R")}, {"saturate", false}}, span);
    const auto converted = std::make_shared<ir::Var>("converted", reg_cast->GetType(), span);
    const auto offset = std::make_shared<ir::Add>(
        std::make_shared<ir::Mul>(row, index(64), DataType::INDEX, span),
        std::make_shared<ir::Mul>(chunk, index(64), DataType::INDEX, span), DataType::INDEX, span);
    const auto reg_store = registry.Create("reg.store", {formal, offset, converted, mask}, span);
    const auto stored = std::make_shared<ir::Var>("stored", reg_store->GetType(), span);
    const auto inner_loop = std::make_shared<ir::ForStmt>(
        chunk, index(0), index(1), index(1), std::vector<ir::IterArgPtr>{},
        std::make_shared<ir::ControlFlowBody>(
            std::make_shared<ir::SeqStmts>(
                std::vector<ir::StmtPtr>{std::make_shared<ir::AssignStmt>(stored, reg_store, span)}, span),
            std::vector<ir::ExprPtr>{}, span),
        std::vector<ir::VarPtr>{}, span, ir::ForKind::Sequential,
        std::vector<std::pair<std::string, std::any>>{}, std::vector<std::string>{},
        ir::HardwareLoopPolicy::Require);
    const auto outer_loop = std::make_shared<ir::ForStmt>(
        row, index(0), index(16), index(1), std::vector<ir::IterArgPtr>{},
        std::make_shared<ir::ControlFlowBody>(
            std::make_shared<ir::SeqStmts>(std::vector<ir::StmtPtr>{inner_loop}, span),
            std::vector<ir::ExprPtr>{}, span),
        std::vector<ir::VarPtr>{}, span, ir::ForKind::Sequential,
        std::vector<std::pair<std::string, std::any>>{}, std::vector<std::string>{},
        ir::HardwareLoopPolicy::Require);
    return std::make_shared<ir::Function>(
        name, std::vector<ir::VarPtr>{formal, vf_seed},
        std::vector<ir::ParamDirection>{ir::ParamDirection::InOut, ir::ParamDirection::In},
        std::vector<ir::TypePtr>{},
        std::make_shared<ir::RegScopeStmt>(
            "split_producer",
            std::make_shared<ir::SeqStmts>(
                std::vector<ir::StmtPtr>{std::make_shared<ir::AssignStmt>(mask, mask_call, span),
                                         std::make_shared<ir::AssignStmt>(loaded, reg_load, span),
                                         std::make_shared<ir::AssignStmt>(converted, reg_cast, span),
                                         outer_loop},
                span),
            span),
        span, ir::FunctionType::VF);
  };

  const auto zero_i32 = std::make_shared<ir::ConstInt>(0, DataType::INT32, span);
  const auto reserve_call = registry.Create(
      "system.reserve_buffer", {}, {{"name", std::string("v2c_buf")}, {"size", 16384}, {"base", 0}}, span);
  const auto reserved = std::make_shared<ir::Var>("v2c_buf", reserve_call->GetType(), span);
  const auto aic_init = registry.Create("system.aic_initialize_pipe", {zero_i32, reserved},
                                        {{"dir_mask", ir::core_affinity::kDirMaskV2C},
                                         {"slot_size", 4096},
                                         {"slot_num", 4},
                                         {"local_slot_num", 1},
                                         {"id", 0}},
                                        span);
  const auto raw_pop =
      registry.Create("tile.tpop_from_aiv", {}, {{"split", ir::kSplitUpDown}, {"id", 0}}, span);
  const auto typed_pop = std::make_shared<ir::Call>(raw_pop->op_, raw_pop->args_, raw_pop->kwargs_,
                                                    raw_pop->attrs_, slot_type, span);
  const auto popped = std::make_shared<ir::Var>("popped", slot_type, span);
  const auto aic_free =
      registry.Create("system.tfree_to_aiv", {popped}, {{"split", ir::kSplitUpDown}, {"id", 0}}, span);
  const auto cube = std::make_shared<ir::Function>(
      "cube", std::vector<ir::VarPtr>{}, std::vector<ir::ParamDirection>{}, std::vector<ir::TypePtr>{},
      std::make_shared<ir::SeqStmts>(
          std::vector<ir::StmtPtr>{std::make_shared<ir::AssignStmt>(reserved, reserve_call, span),
                                   std::make_shared<ir::EvalStmt>(aic_init, span),
                                   std::make_shared<ir::AssignStmt>(popped, typed_pop, span),
                                   std::make_shared<ir::EvalStmt>(aic_free, span)},
          span),
      span, ir::FunctionType::AIC);

  const auto import_call =
      registry.Create("system.import_peer_buffer", {},
                      {{"name", std::string("v2c_buf")}, {"peer_func", std::string("cube")}}, span);
  const auto imported = std::make_shared<ir::Var>("v2c_peer", import_call->GetType(), span);
  const auto aiv_init = registry.Create("system.aiv_initialize_pipe", {zero_i32, imported},
                                        {{"dir_mask", ir::core_affinity::kDirMaskV2C},
                                         {"slot_size", 4096},
                                         {"slot_num", 4},
                                         {"local_slot_num", 1},
                                         {"id", 0}},
                                        span);
  const auto seed = std::make_shared<ir::Var>("seed", seed_type, span);
  const auto idx_in =
      std::make_shared<ir::Var>("idx_in", std::make_shared<ir::ScalarType>(DataType::INDEX), span);

  std::vector<ir::StmtPtr> aiv_stmts{
      std::make_shared<ir::AssignStmt>(imported, import_call, span),
      std::make_shared<ir::EvalStmt>(aiv_init, span),
  };
  std::vector<ir::FunctionPtr> funcs{cube};
  std::vector<ir::VarPtr> allocs;
  std::vector<ir::VarPtr> flats;
  for (int i = 0; i < 4; ++i) {
    const std::string vf_name = "split_vf_" + std::to_string(i);
    funcs.push_back(make_split_vf(vf_name));
    const auto create_call =
        registry.Create("tile.create", {tuple({index(16), index(64)})},
                        {{"dtype", DataType::BF16}, {"target_memory", Memory::Vec}}, span);
    const auto alloc = std::make_shared<ir::Var>("alloc_" + std::to_string(i), alloc_type, span);
    const auto reshape_call = registry.Create("tile.reshape", {alloc, tuple({index(1024)})}, span);
    const auto flat = std::make_shared<ir::Var>("flat_" + std::to_string(i), flat_type, span);
    const auto vf_call = std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>(vf_name),
                                                    std::vector<ir::ExprPtr>{flat, seed}, span);
    aiv_stmts.push_back(std::make_shared<ir::AssignStmt>(alloc, create_call, span));
    aiv_stmts.push_back(std::make_shared<ir::AssignStmt>(flat, reshape_call, span));
    aiv_stmts.push_back(std::make_shared<ir::EvalStmt>(vf_call, span));
    allocs.push_back(alloc);
    flats.push_back(flat);
  }

  // Interleave independent work and invalidate candidate 1 (via alloc) and 2 (via flat alias) mid-way.
  const auto scalar_next =
      std::make_shared<ir::Var>("idx_next", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
  aiv_stmts.push_back(
      std::make_shared<ir::AssignStmt>(scalar_next, ir::MakeAdd(idx_in, index(1), span), span));
  const auto peek1_call = registry.Create("tile.read", {allocs[1], tuple({index(0), index(0)})}, span);
  const auto peek1 = std::make_shared<ir::Var>("peek1", peek1_call->GetType(), span);
  aiv_stmts.push_back(std::make_shared<ir::AssignStmt>(peek1, peek1_call, span));
  const auto peek2_call = registry.Create("tile.read", {flats[2], tuple({index(0)})}, span);
  const auto peek2 = std::make_shared<ir::Var>("peek2", peek2_call->GetType(), span);
  aiv_stmts.push_back(std::make_shared<ir::AssignStmt>(peek2, peek2_call, span));

  const auto push0 =
      registry.Create("tile.tpush_to_aic", {allocs[0]}, {{"split", ir::kSplitUpDown}, {"id", 0}}, span);
  const auto push2 =
      registry.Create("tile.tpush_to_aic", {allocs[2]}, {{"split", ir::kSplitUpDown}, {"id", 0}}, span);
  const auto push3 =
      registry.Create("tile.tpush_to_aic", {allocs[3]}, {{"split", ir::kSplitUpDown}, {"id", 0}}, span);
  aiv_stmts.push_back(std::make_shared<ir::EvalStmt>(push0, span));
  aiv_stmts.push_back(std::make_shared<ir::EvalStmt>(push2, span));
  aiv_stmts.push_back(std::make_shared<ir::EvalStmt>(push3, span));

  const auto aiv = std::make_shared<ir::Function>(
      "vec", std::vector<ir::VarPtr>{seed, idx_in},
      std::vector<ir::ParamDirection>{ir::ParamDirection::In, ir::ParamDirection::In},
      std::vector<ir::TypePtr>{}, std::make_shared<ir::SeqStmts>(std::move(aiv_stmts), span), span,
      ir::FunctionType::AIV, std::nullopt, std::nullopt,
      std::vector<std::pair<std::string, std::any>>{{ir::kAttrDualAivDispatch, true}});
  funcs.push_back(aiv);
  const auto program = std::make_shared<ir::Program>(std::move(funcs), "split_fifo_multi_pending", span);

  const auto plans = al::FindNzRegisterProducers(program, spec, ir::FindSplitFifoSlots(program));
  assert(plans.size() == 2U);
  assert(plans.CapabilitiesFor(push0).has_value() == true);
  assert(plans.CapabilitiesFor(push2).has_value() == false);
  assert(plans.CapabilitiesFor(push3).has_value() == true);

  al::LayoutCostModel model;
  model.SetBackend(*backend);
  model.vec_to_mat_force = {pypto::backend::VecToMatProtocol::MixedFifo,
                            al::LayoutSpec::FractalNZRowPlusOne(), true};
  al::LayoutWritebackBindings bindings;
  const auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings);
  assert(bindings.nz_register_producers.size() == 2U);
  const auto solution = al::SolveAutoLayout(instance);
  const auto assignment = solution.WritebackAssignment();
  const auto rewritten = al::detail::ApplySolvedLayout(instance, std::move(bindings), assignment);
  assert(al::EffectiveTileLayout(
             ir::As<ir::TileType>(rewritten->GetFunction("split_vf_0")->params_[0]->GetType())) ==
         al::LayoutSpec::FractalNZRowPlusOne());
  assert(al::EffectiveTileLayout(ir::As<ir::TileType>(
             rewritten->GetFunction("split_vf_1")->params_[0]->GetType())) == al::LayoutSpec::RowMajorFlat());
  assert(al::EffectiveTileLayout(ir::As<ir::TileType>(
             rewritten->GetFunction("split_vf_2")->params_[0]->GetType())) == al::LayoutSpec::RowMajorFlat());
  assert(al::EffectiveTileLayout(
             ir::As<ir::TileType>(rewritten->GetFunction("split_vf_3")->params_[0]->GetType())) ==
         al::LayoutSpec::FractalNZRowPlusOne());
  const auto& rewritten_stmts = ir::As<ir::SeqStmts>(rewritten->GetFunction("vec")->body_)->stmts_;
  const auto check_pushed_layout = [&](size_t stmt_idx, const al::LayoutSpec& expected) {
    const auto pushed = ir::As<ir::TileType>(
        ir::As<ir::Call>(ir::As<ir::EvalStmt>(rewritten_stmts.at(stmt_idx))->expr_)->args_[0]->GetType());
    assert(al::EffectiveTileLayout(pushed) == expected);
  };
  const size_t n = rewritten_stmts.size();
  check_pushed_layout(n - 3, al::LayoutSpec::FractalNZRowPlusOne());
  check_pushed_layout(n - 2, al::LayoutSpec::RowMajorFlat());
  check_pushed_layout(n - 1, al::LayoutSpec::FractalNZRowPlusOne());
}

void TestSingleDirectLayoutKeepsBothRepacks(bool aiv_insert, bool nested = false) {
  using Memory = ir::MemorySpace;
  const auto span = ir::Span::unknown();
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto* backend = pypto::backend::GetBackendInstance(pypto::backend::BackendType::Ascend950);
  const auto& spec = backend->RequireExtension<pypto::backend::AscendLayoutSpec>();
  const auto index = [&](int64_t value) { return ir::MakeIndexConst(value, span); };
  const auto tuple = [&](int64_t x, int64_t y) {
    return std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{index(x), index(y)}, span);
  };
  const auto vec_type =
      std::make_shared<ir::TileType>(std::vector<int64_t>{32, 128}, DataType::BF16, std::nullopt,
                                     ir::TileView({32, 128}, {128, 1}, nullptr), Memory::Vec);
  const auto mat_type = std::make_shared<ir::TileType>(std::vector<int64_t>{32, 128}, DataType::BF16,
                                                       std::nullopt, std::nullopt, Memory::Mat);
  const auto seed_type = std::make_shared<ir::TileType>(std::vector<int64_t>{64}, DataType::FP32,
                                                        std::nullopt, std::nullopt, Memory::Vec);

  const auto src = std::make_shared<ir::Var>("src", vec_type, span);
  const auto vf_seed = std::make_shared<ir::Var>("vf_seed", seed_type, span);
  const auto row = std::make_shared<ir::Var>("row", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
  const auto reg_load = registry.Create("reg.load", {vf_seed, index(0)}, {{"lanes", 64}}, span);
  const auto loaded = std::make_shared<ir::Var>("loaded", reg_load->GetType(), span);
  const auto cast =
      registry.Create("reg.convert", {loaded},
                      {{"dtype", DataType::BF16}, {"rounding", std::string("R")}, {"saturate", false}}, span);
  const auto converted = std::make_shared<ir::Var>("converted", cast->GetType(), span);
  const auto base = ir::MakeMul(row, index(128), span);
  const auto write_first = registry.Create("reg.store", {src, base, converted}, span);
  const auto first = std::make_shared<ir::Var>("first", vec_type, span);
  const auto write_second =
      registry.Create("reg.store", {first, ir::MakeAdd(base, index(64), span), converted}, span);
  const auto second = std::make_shared<ir::Var>("second", vec_type, span);
  const auto writes = std::make_shared<ir::SeqStmts>(
      std::vector<ir::StmtPtr>{std::make_shared<ir::AssignStmt>(first, write_first, span),
                               std::make_shared<ir::AssignStmt>(second, write_second, span)},
      span);
  const auto loop = std::make_shared<ir::ForStmt>(
      row, index(0), index(32), index(1), std::vector<ir::IterArgPtr>{},
      std::make_shared<ir::ControlFlowBody>(writes, std::vector<ir::ExprPtr>{}, span),
      std::vector<ir::VarPtr>{}, span, ir::ForKind::Sequential,
      std::vector<std::pair<std::string, std::any>>{}, std::vector<std::string>{},
      ir::HardwareLoopPolicy::Require);
  const auto vf = std::make_shared<ir::Function>(
      "vf", std::vector<ir::VarPtr>{src, vf_seed},
      std::vector<ir::ParamDirection>{ir::ParamDirection::InOut, ir::ParamDirection::In},
      std::vector<ir::TypePtr>{},
      std::make_shared<ir::RegScopeStmt>(
          "producer",
          std::make_shared<ir::SeqStmts>(
              std::vector<ir::StmtPtr>{std::make_shared<ir::AssignStmt>(loaded, reg_load, span),
                                       std::make_shared<ir::AssignStmt>(converted, cast, span), loop},
              span),
          span),
      span, ir::FunctionType::VF);

  const auto seed = std::make_shared<ir::Var>("seed", seed_type, span);
  const auto alloc = registry.Create("tile.create", {tuple(32, 128)},
                                     {{"dtype", DataType::BF16}, {"target_memory", Memory::Vec}}, span);
  const auto created =
      std::make_shared<ir::Call>(alloc->op_, alloc->args_, alloc->kwargs_, alloc->attrs_, vec_type, span);
  const auto actual = std::make_shared<ir::Var>("actual", vec_type, span);
  const auto helper_call = std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>("vf"),
                                                      std::vector<ir::ExprPtr>{actual, seed}, span);

  ir::CallPtr handoff_call;
  ir::FunctionPtr kernel;
  if (aiv_insert) {
    const auto mat = std::make_shared<ir::Var>("mat", mat_type, span);
    handoff_call = registry.Create("tile.assemble", {mat, actual, tuple(0, 0)}, span);
    kernel = std::make_shared<ir::Function>(
        "kernel", std::vector<ir::VarPtr>{seed, mat},
        std::vector<ir::ParamDirection>{ir::ParamDirection::In, ir::ParamDirection::InOut},
        std::vector<ir::TypePtr>{},
        std::make_shared<ir::SeqStmts>(
            std::vector<ir::StmtPtr>{std::make_shared<ir::AssignStmt>(actual, created, span),
                                     std::make_shared<ir::EvalStmt>(helper_call, span),
                                     std::make_shared<ir::EvalStmt>(handoff_call, span)},
            span),
        span, ir::FunctionType::AIV);
  } else {
    const auto b_tensor = std::make_shared<ir::Var>(
        "b", std::make_shared<ir::TensorType>(std::vector<int64_t>{128, 32}, DataType::BF16, std::nullopt),
        span);
    const auto out_tensor = std::make_shared<ir::Var>(
        "out", std::make_shared<ir::TensorType>(std::vector<int64_t>{32, 32}, DataType::FP32, std::nullopt),
        span);
    const auto move = [&](const ir::VarPtr& tile, Memory space) {
      return registry.Create("tile.move", {tile}, {{"target_memory", space}}, span);
    };
    handoff_call = move(actual, Memory::Mat);
    const auto a_mat = std::make_shared<ir::Var>("a_mat", handoff_call->GetType(), span);
    const auto a_left_call = move(a_mat, Memory::Left);
    const auto a_left = std::make_shared<ir::Var>("a_left", a_left_call->GetType(), span);
    const auto b_load = registry.Create("tile.load", {b_tensor, tuple(0, 0), tuple(128, 32), tuple(128, 32)},
                                        {{"target_memory", Memory::Mat}}, span);
    const auto b_mat = std::make_shared<ir::Var>("b_mat", b_load->GetType(), span);
    const auto b_right_call = move(b_mat, Memory::Right);
    const auto b_right = std::make_shared<ir::Var>("b_right", b_right_call->GetType(), span);
    const auto acc_call = registry.Create("tile.matmul", {a_left, b_right}, span);
    const auto acc = std::make_shared<ir::Var>("acc", acc_call->GetType(), span);
    const auto store_call = registry.Create("tile.store", {acc, tuple(0, 0), out_tensor}, span);
    const auto stored = std::make_shared<ir::Var>("stored", store_call->GetType(), span);
    kernel = std::make_shared<ir::Function>(
        "kernel", std::vector<ir::VarPtr>{seed, b_tensor, out_tensor},
        std::vector<ir::ParamDirection>{ir::ParamDirection::In, ir::ParamDirection::In,
                                        ir::ParamDirection::Out},
        std::vector<ir::TypePtr>{out_tensor->GetType()},
        std::make_shared<ir::SeqStmts>(
            std::vector<ir::StmtPtr>{
                std::make_shared<ir::AssignStmt>(actual, created, span),
                std::make_shared<ir::EvalStmt>(helper_call, span),
                std::make_shared<ir::AssignStmt>(b_mat, b_load, span),
                std::make_shared<ir::AssignStmt>(a_mat, handoff_call, span),
                std::make_shared<ir::AssignStmt>(a_left, a_left_call, span),
                std::make_shared<ir::AssignStmt>(b_right, b_right_call, span),
                std::make_shared<ir::AssignStmt>(acc, acc_call, span),
                std::make_shared<ir::AssignStmt>(stored, store_call, span),
                std::make_shared<ir::ReturnStmt>(std::vector<ir::ExprPtr>{stored}, span)},
            span),
        span, ir::FunctionType::InCore);
  }
  if (nested) {
    const auto plain = ir::As<ir::SeqStmts>(kernel->body_);
    auto inner = plain->stmts_;
    std::vector<ir::StmtPtr> statements;
    if (!aiv_insert) inner.pop_back();
    const auto counter =
        std::make_shared<ir::Var>("trip", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
    statements.push_back(std::make_shared<ir::ForStmt>(
        counter, index(0), index(1), index(1), std::vector<ir::IterArgPtr>{},
        std::make_shared<ir::ControlFlowBody>(std::make_shared<ir::SeqStmts>(std::move(inner), span),
                                              std::vector<ir::ExprPtr>{}, span),
        std::vector<ir::VarPtr>{}, span));
    if (!aiv_insert) {
      statements.push_back(
          std::make_shared<ir::ReturnStmt>(std::vector<ir::ExprPtr>{kernel->params_.back()}, span));
    }
    auto replacement = ir::MutableCopy(kernel);
    replacement->body_ = std::make_shared<ir::SeqStmts>(std::move(statements), span);
    kernel = replacement;
  }
  const auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel, vf}, "single_direct", span);
  const auto plans = al::FindNzRegisterProducers(program, spec, ir::FindSplitFifoSlots(program));
  assert(plans.size() == 1U);
  const auto caps = plans.CapabilitiesFor(handoff_call);
  assert(caps.has_value());
  assert(caps->defining_write == helper_call);
  assert(std::holds_alternative<al::Register2DVfRecipe>(caps->plan->recipe));
  assert(caps->plan->nz_type != nullptr && caps->plan->padded_type == nullptr);
  assert(caps->implementations.size() == 1U);
  assert(caps->FindImplementation(al::LayoutSpec::FractalNZ()) != nullptr);
  assert(caps->FindImplementation(al::LayoutSpec::FractalNZRowPlusOne()) == nullptr);

  const auto protocol =
      aiv_insert ? pypto::backend::VecToMatProtocol::AivInsert : pypto::backend::VecToMatProtocol::MixedFifo;
  for (const bool observe : {false, true}) {
    al::LayoutCostModel model;
    model.SetBackend(*backend);
    model.record_operation_costs = observe;
    al::LayoutWritebackBindings bindings;
    const auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings);
    const al::OperationNode* handoff_op = nullptr;
    for (const auto& op : instance.operations) {
      if (!op.configs.empty() && op.configs.front().vec_to_mat_source.has_value()) {
        handoff_op = &op;
        break;
      }
    }
    assert(handoff_op != nullptr);
    size_t direct_count = 0;
    bool has_plain_repack = false;
    bool has_padded_repack = false;
    for (const auto& cfg : handoff_op->configs) {
      if (cfg.direct_nz_write) {
        ++direct_count;
        assert(!cfg.register_padding_begin.has_value());
      } else if (cfg.local_vec_conversions.size() == 1) {
        const auto& target = cfg.local_vec_conversions.front().second;
        if (target == al::LayoutSpec::FractalNZ()) has_plain_repack = true;
        if (target == al::LayoutSpec::FractalNZRowPlusOne()) has_padded_repack = true;
      }
    }
    assert(direct_count == 1U);
    assert(has_plain_repack);
    assert(has_padded_repack);
  }

  for (const auto& [layout, register_producer] :
       {std::pair{al::LayoutSpec::FractalNZRowPlusOne(), false},
        std::pair{al::LayoutSpec::FractalNZ(), false}, std::pair{al::LayoutSpec::FractalNZ(), true}}) {
    al::LayoutCostModel model;
    model.SetBackend(*backend);
    model.vec_to_mat_force = {protocol, layout, register_producer};
    al::LayoutWritebackBindings bindings;
    const auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings);
    const auto solution = al::SolveAutoLayout(instance);
    const auto assignment = solution.WritebackAssignment();
    const al::OperatorConfig* selected = nullptr;
    for (const auto& op : instance.operations) {
      const auto& cfg = assignment.op_configs.at(op.op_id);
      if (cfg.vec_to_mat_source.has_value()) {
        selected = &cfg;
        if (register_producer) {
          const auto& input = instance.values.at(op.inputs.at(*cfg.vec_to_mat_source));
          // A force selects among eligible uses without changing the value's accepted copy targets.
          assert(input.vec_to_mat_repack_pitches.plain && input.vec_to_mat_repack_pitches.row_plus_one);
          auto graph_value = input;
          graph_value.producer_op_id = op.op_id;
          assert(!caps->HasModeledProducer(graph_value));
        }
        break;
      }
    }
    assert(selected != nullptr);
    assert(selected->direct_nz_write.has_value() == register_producer);
    if (!register_producer) {
      assert(selected->local_vec_conversions.size() == 1U);
      assert(selected->local_vec_conversions.front().second == layout);
    } else {
      const auto rewritten = al::detail::ApplySolvedLayout(instance, std::move(bindings), assignment);
      assert(al::EffectiveTileLayout(ir::As<ir::TileType>(
                 rewritten->GetFunction("vf")->params_.front()->GetType())) == al::LayoutSpec::FractalNZ());
    }
  }
}

void TestMultiFormalProducerDiscovery() {
  const auto span = ir::Span::unknown();
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto* backend = pypto::backend::GetBackendInstance(pypto::backend::BackendType::Ascend950);
  const auto& spec = backend->RequireExtension<pypto::backend::AscendLayoutSpec>();
  const auto index = [&](int64_t value) { return ir::MakeIndexConst(value, span); };
  const auto tuple = [&](int64_t x, int64_t y) {
    return std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{index(x), index(y)}, span);
  };
  const auto tile =
      std::make_shared<ir::TileType>(std::vector<int64_t>{32, 128}, DataType::BF16, std::nullopt,
                                     ir::TileView({32, 128}, {128, 1}, nullptr), ir::MemorySpace::Vec);
  const auto mat = std::make_shared<ir::TileType>(std::vector<int64_t>{32, 128}, DataType::BF16, std::nullopt,
                                                  std::nullopt, ir::MemorySpace::Mat);
  const auto seed_type = std::make_shared<ir::TileType>(std::vector<int64_t>{64}, DataType::BF16,
                                                        std::nullopt, std::nullopt, ir::MemorySpace::Vec);
  const auto measure = [&](size_t destinations) {
    std::vector<ir::VarPtr> formals, parameters;
    std::vector<ir::ExprPtr> arguments;
    std::vector<ir::ParamDirection> directions, caller_directions;
    std::vector<ir::StmtPtr> writes, body, handoffs;
    const auto seed = std::make_shared<ir::Var>("seed", seed_type, span);
    const auto load = registry.Create("reg.load", {seed, index(0)}, {{"lanes", 64}}, span);
    const auto reg = std::make_shared<ir::Var>("reg", load->GetType(), span);
    writes.push_back(std::make_shared<ir::AssignStmt>(reg, load, span));
    ir::CallPtr eligible;
    for (size_t i = 0; i < destinations; ++i) {
      auto formal = std::make_shared<ir::Var>("formal", tile, span);
      auto actual = std::make_shared<ir::Var>("actual", tile, span);
      auto target = std::make_shared<ir::Var>("target", mat, span);
      auto stored = std::make_shared<ir::Var>("stored", tile, span);
      // The other stores cross a logical row boundary. All call arguments
      // are plausible destinations until the single indexed store walk.
      auto write = registry.Create("reg.store", {formal, index(i == 0 ? 0 : 112), reg}, span);
      auto alloc =
          registry.Create("tile.create", {tuple(32, 128)},
                          {{"dtype", DataType::BF16}, {"target_memory", ir::MemorySpace::Vec}}, span);
      auto move = registry.Create("tile.assemble", {target, actual, tuple(0, 0)}, span);
      if (i == 0) eligible = move;
      formals.push_back(formal);
      directions.push_back(ir::ParamDirection::InOut);
      arguments.push_back(actual);
      parameters.push_back(target);
      caller_directions.push_back(ir::ParamDirection::InOut);
      writes.push_back(std::make_shared<ir::AssignStmt>(stored, write, span));
      body.push_back(std::make_shared<ir::AssignStmt>(actual, alloc, span));
      handoffs.push_back(std::make_shared<ir::EvalStmt>(move, span));
    }
    formals.push_back(seed);
    directions.push_back(ir::ParamDirection::In);
    const auto caller_seed = std::make_shared<ir::Var>("caller_seed", seed_type, span);
    parameters.push_back(caller_seed);
    caller_directions.push_back(ir::ParamDirection::In);
    arguments.push_back(caller_seed);
    const auto writer =
        std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>("vf"), std::move(arguments), span);
    body.push_back(std::make_shared<ir::EvalStmt>(writer, span));
    body.insert(body.end(), handoffs.begin(), handoffs.end());
    const auto vf = std::make_shared<ir::Function>(
        "vf", std::move(formals), std::move(directions), std::vector<ir::TypePtr>{},
        std::make_shared<ir::RegScopeStmt>("", std::make_shared<ir::SeqStmts>(std::move(writes), span), span),
        span, ir::FunctionType::VF);
    const auto kernel = std::make_shared<ir::Function>(
        "kernel", std::move(parameters), std::move(caller_directions), std::vector<ir::TypePtr>{},
        std::make_shared<ir::SeqStmts>(std::move(body), span), span, ir::FunctionType::AIV);
    const auto program =
        std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel, vf}, "many_formals", span);
    al::ProducerDiscoveryCounts counts;
    const auto plans = al::FindNzRegisterProducers(program, spec, {}, nullptr, &counts);
    assert(plans.size() == 1 && plans.CapabilitiesFor(eligible)->defining_write == writer);
    assert(counts.formal_candidates == destinations + 1);
    assert(counts.vf_assignments == destinations + 1);
    assert(counts.store_visits == destinations);
    return counts;
  };
  const auto n = measure(32);
  const auto twice = measure(64);
  assert(twice.caller_statements - 1 == 2 * (n.caller_statements - 1));
  assert(twice.formal_candidates - 1 == 2 * (n.formal_candidates - 1));
  assert(twice.vf_assignments - 1 == 2 * (n.vf_assignments - 1));
  assert(twice.store_visits == 2 * n.store_visits);
}

void TestVecFifoUseFacts() {
  const auto span = ir::Span::unknown();
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto index = [&](int64_t value) { return ir::MakeIndexConst(value, span); };
  const auto tuple = [&](int64_t x, int64_t y) {
    return std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{index(x), index(y)}, span);
  };
  const auto tensor = std::make_shared<ir::Var>(
      "x", std::make_shared<ir::TensorType>(std::vector<int64_t>{16, 32}, DataType::BF16, std::nullopt),
      span);
  const auto seq = [&](std::vector<ir::StmtPtr> statements) {
    return std::make_shared<ir::SeqStmts>(std::move(statements), span);
  };
  const auto body = [&](std::vector<ir::StmtPtr> statements) {
    return std::make_shared<ir::ControlFlowBody>(seq(std::move(statements)), std::vector<ir::ExprPtr>{},
                                                 span);
  };
  // A full transpose recovers the initialized DN tile. Shrinking the
  // backing after making the view must invalidate that proof at the read.
  for (bool shrink : {false, true}) {
    std::vector<ir::StmtPtr> statements;
    const auto bind = [&](const char* name, const ir::CallPtr& call) {
      const auto result = std::make_shared<ir::Var>(name, call->GetType(), span);
      statements.push_back(std::make_shared<ir::AssignStmt>(result, call, span));
      return result;
    };
    const auto load = registry.Create("tile.load", {tensor, tuple(0, 0), tuple(16, 32), tuple(16, 32)},
                                      {{"target_memory", ir::MemorySpace::Vec}}, span);
    const auto dense = bind("dense", load);
    const auto column = bind("column", registry.Create("tile.move", {dense},
                                                       {{"target_memory", ir::MemorySpace::Vec},
                                                        {"blayout", ir::TileLayout::col_major}},
                                                       span));
    const auto view = bind("view", registry.Create("tile.transpose_view", {column}, span));
    if (shrink) bind("narrow", registry.Create("tile.set_validshape", {column, index(8), index(32)}, span));
    const auto restored =
        bind("restored", registry.Create("tile.transpose", {view, index(0), index(1)}, span));
    const auto move =
        registry.Create("tile.move", {restored}, {{"target_memory", ir::MemorySpace::Mat}}, span);
    statements.push_back(std::make_shared<ir::EvalStmt>(move, span));
    ir::VecFifoSourceFacts facts;
    facts.Analyze(seq(std::move(statements)));
    assert(facts.HasFullDenseSource(move) == !shrink);
  }
  const auto build = [&](size_t destinations) {
    ir::VecFifoSourceFacts facts;
    ir::VecFifoSourceFacts::Counts counts;
    std::vector<ir::StmtPtr> statements;
    for (size_t i = 0; i < destinations; ++i) {
      const auto load = registry.Create("tile.load", {tensor, tuple(0, 0), tuple(16, 16), tuple(16, 16)},
                                        {{"target_memory", ir::MemorySpace::Vec}}, span);
      const auto fresh = std::make_shared<ir::Var>("fresh", load->GetType(), span);
      const auto alias = std::make_shared<ir::Var>("alias", fresh->GetType(), span);
      const auto second = std::make_shared<ir::Var>("second", alias->GetType(), span);
      const auto move = [&]() {
        return registry.Create("tile.move", {second}, {{"target_memory", ir::MemorySpace::Mat}}, span);
      };
      const auto eval = [&](const ir::CallPtr& call) { return std::make_shared<ir::EvalStmt>(call, span); };
      const auto narrow = registry.Create("tile.set_validshape", {alias, index(16), index(1)}, span);
      statements.push_back(std::make_shared<ir::AssignStmt>(fresh, load, span));
      statements.push_back(std::make_shared<ir::AssignStmt>(alias, fresh, span));
      statements.push_back(std::make_shared<ir::AssignStmt>(second, alias, span));
      if (i != 0) {
        statements.push_back(eval(move()));
        continue;
      }
      const auto initial = move();
      const auto shared = move();
      const auto shared_reverse = move();
      const auto after_branch = move();
      const auto after_loop = move();
      const auto widened = registry.Create("tile.set_validshape", {alias, index(16), index(16)}, span);
      const auto after_update = move();
      const auto condition =
          std::make_shared<ir::Var>("condition", std::make_shared<ir::ScalarType>(DataType::BOOL), span);
      const auto counter =
          std::make_shared<ir::Var>("i", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
      statements.push_back(eval(initial));
      statements.push_back(eval(shared));
      statements.push_back(std::make_shared<ir::IfStmt>(condition, body({eval(narrow)}), body({}),
                                                        std::vector<ir::VarPtr>{}, span));
      statements.push_back(eval(after_branch));
      statements.push_back(eval(shared));
      statements.push_back(eval(shared_reverse));
      statements.push_back(eval(widened));
      statements.push_back(eval(after_update));
      statements.push_back(eval(shared_reverse));
      statements.push_back(std::make_shared<ir::ForStmt>(counter, index(0), index(3), index(1),
                                                         std::vector<ir::IterArgPtr>{}, body({eval(narrow)}),
                                                         std::vector<ir::VarPtr>{}, span));
      statements.push_back(eval(after_loop));
      const auto opaque = std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>("opaque"),
                                                     std::vector<ir::ExprPtr>{alias}, span);
      const auto after_clobber = move();
      statements.push_back(eval(opaque));
      statements.push_back(eval(widened));
      statements.push_back(eval(after_clobber));
      facts.Analyze(seq(statements));
      assert(facts.HasFullDenseSource(initial));
      assert(!facts.HasFullDenseSource(shared));
      assert(!facts.HasFullDenseSource(shared_reverse));
      assert(!facts.HasFullDenseSource(after_branch));
      assert(facts.HasFullDenseSource(after_update));
      assert(!facts.HasFullDenseSource(after_loop));
      assert(!facts.HasFullDenseSource(after_clobber));
    }
    facts.Analyze(seq(std::move(statements)), &counts);
    return counts;
  };
  const auto one = build(1);
  const auto n = build(33);
  const auto twice = build(65);
  assert(twice.definitions - one.definitions == 2 * (n.definitions - one.definitions));
  assert(twice.use_edges - one.use_edges == 2 * (n.use_edges - one.use_edges));
  assert(twice.full_dense_uses - one.full_dense_uses == 2 * (n.full_dense_uses - one.full_dense_uses));
  // Both arms restoring the same full descriptor preserve the proof;
  // writes through rank-changing views clobber the same backing.
  for (const bool clobber : {false, true}) {
    for (const bool bare_alias : {false, true}) {
      ir::VecFifoSourceFacts facts;
      const auto load = registry.Create("tile.load", {tensor, tuple(0, 0), tuple(16, 16), tuple(16, 16)},
                                        {{"target_memory", ir::MemorySpace::Vec}}, span);
      const auto fresh = std::make_shared<ir::Var>("fresh", load->GetType(), span);
      const auto narrow = registry.Create("tile.set_validshape", {fresh, index(16), index(1)}, span);
      const auto full = registry.Create("tile.set_validshape", {fresh, index(16), index(16)}, span);
      const auto flat_dim = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{index(256)}, span);
      const auto reshape = registry.Create("tile.reshape", {fresh, flat_dim}, span);
      const auto flat = std::make_shared<ir::Var>("flat", reshape->GetType(), span);
      const auto alias = std::make_shared<ir::Var>("alias", reshape->GetType(), span);
      const auto mutating_vf =
          std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>("mutating_vf"),
                                     std::vector<ir::ExprPtr>{bare_alias ? alias : flat}, span);
      const auto condition =
          std::make_shared<ir::Var>("branch", std::make_shared<ir::ScalarType>(DataType::BOOL), span);
      const auto eval = [&](const ir::CallPtr& call) { return std::make_shared<ir::EvalStmt>(call, span); };
      const auto readonly =
          registry.Create("reg.load", {bare_alias ? alias : flat, index(0)}, {{"lanes", 64}}, span);
      auto then_body = body({eval(full), eval(clobber ? mutating_vf : readonly)});
      const auto branch = std::make_shared<ir::IfStmt>(condition, then_body, body({eval(full)}),
                                                       std::vector<ir::VarPtr>{}, span);
      const auto handoff =
          registry.Create("tile.move", {fresh}, {{"target_memory", ir::MemorySpace::Mat}}, span);
      facts.Analyze(
          seq({std::make_shared<ir::AssignStmt>(fresh, load, span),
               std::make_shared<ir::AssignStmt>(flat, reshape, span),
               std::make_shared<ir::AssignStmt>(alias, flat, span), eval(narrow), branch, eval(handoff)}));
      assert(facts.HasFullDenseSource(handoff) == !clobber);
    }
  }
  {
    ir::VecFifoSourceFacts facts;
    const auto load_a = registry.Create("tile.load", {tensor, tuple(0, 0), tuple(16, 16), tuple(16, 16)},
                                        {{"target_memory", ir::MemorySpace::Vec}}, span);
    const auto load_b = registry.Create("tile.load", {tensor, tuple(0, 16), tuple(16, 16), tuple(16, 16)},
                                        {{"target_memory", ir::MemorySpace::Vec}}, span);
    const auto a = std::make_shared<ir::Var>("a", load_a->GetType(), span);
    const auto b = std::make_shared<ir::Var>("b", load_b->GetType(), span);
    const auto moved_before =
        registry.Create("tile.move", {a}, {{"target_memory", ir::MemorySpace::Mat}}, span);
    const auto moved_after =
        registry.Create("tile.move", {a}, {{"target_memory", ir::MemorySpace::Mat}}, span);
    const auto counter =
        std::make_shared<ir::Var>("i", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
    const auto carried = std::make_shared<ir::IterArg>("carried", b->GetType(), b, span);
    const auto result = std::make_shared<ir::Var>("result", b->GetType(), span);
    const auto write = std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>("opaque_write"),
                                                  std::vector<ir::ExprPtr>{carried}, span);
    const auto loop = std::make_shared<ir::ForStmt>(
        counter, index(0), index(2), index(1), std::vector<ir::IterArgPtr>{carried},
        std::make_shared<ir::ControlFlowBody>(seq({std::make_shared<ir::EvalStmt>(write, span)}),
                                              std::vector<ir::ExprPtr>{a}, span),
        std::vector<ir::VarPtr>{result}, span);
    facts.Analyze(seq({std::make_shared<ir::AssignStmt>(a, load_a, span),
                       std::make_shared<ir::AssignStmt>(b, load_b, span),
                       std::make_shared<ir::EvalStmt>(moved_before, span), loop,
                       std::make_shared<ir::EvalStmt>(moved_after, span)}));
    assert(facts.HasFullDenseSource(moved_before));
    assert(!facts.HasFullDenseSource(moved_after));
  }
  for (bool stop : {false, true}) {
    ir::VecFifoSourceFacts facts;
    const auto load = registry.Create("tile.load", {tensor, tuple(0, 0), tuple(16, 16), tuple(16, 16)},
                                      {{"target_memory", ir::MemorySpace::Vec}}, span);
    const auto fresh = std::make_shared<ir::Var>("fresh", load->GetType(), span);
    const auto narrow = registry.Create("tile.set_validshape", {fresh, index(16), index(1)}, span);
    const auto full = registry.Create("tile.set_validshape", {fresh, index(16), index(16)}, span);
    const auto counter =
        std::make_shared<ir::Var>("iter", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
    const auto condition =
        std::make_shared<ir::Var>("condition", std::make_shared<ir::ScalarType>(DataType::BOOL), span);
    const ir::StmtPtr early = stop ? ir::StmtPtr(std::make_shared<ir::BreakStmt>(span))
                                   : ir::StmtPtr(std::make_shared<ir::ContinueStmt>(span));
    const auto branch =
        std::make_shared<ir::IfStmt>(condition, body({std::make_shared<ir::EvalStmt>(narrow, span), early}),
                                     body({}), std::vector<ir::VarPtr>{}, span);
    const auto loop = std::make_shared<ir::ForStmt>(
        counter, index(0), index(2), index(1), std::vector<ir::IterArgPtr>{},
        body({branch, std::make_shared<ir::EvalStmt>(full, span)}), std::vector<ir::VarPtr>{}, span);
    const auto handoff =
        registry.Create("tile.move", {fresh}, {{"target_memory", ir::MemorySpace::Mat}}, span);
    facts.Analyze(seq({std::make_shared<ir::AssignStmt>(fresh, load, span), loop,
                       std::make_shared<ir::EvalStmt>(handoff, span)}));
    assert(!facts.HasFullDenseSource(handoff));
  }
  const auto nested = [&](size_t destinations, size_t depth) {
    ir::VecFifoSourceFacts facts;
    ir::VecFifoSourceFacts::Counts counts;
    std::vector<ir::StmtPtr> definitions, mutations;
    std::vector<ir::CallPtr> handoffs;
    const auto condition =
        std::make_shared<ir::Var>("branch", std::make_shared<ir::ScalarType>(DataType::BOOL), span);
    for (size_t i = 0; i < destinations; ++i) {
      const auto load = registry.Create("tile.load", {tensor, tuple(0, 0), tuple(16, 16), tuple(16, 16)},
                                        {{"target_memory", ir::MemorySpace::Vec}}, span);
      const auto fresh = std::make_shared<ir::Var>("fresh", load->GetType(), span);
      definitions.push_back(std::make_shared<ir::AssignStmt>(fresh, load, span));
      const auto narrow = registry.Create("tile.set_validshape", {fresh, index(16), index(1)}, span);
      mutations.push_back(std::make_shared<ir::EvalStmt>(narrow, span));
      handoffs.push_back(
          registry.Create("tile.move", {fresh}, {{"target_memory", ir::MemorySpace::Mat}}, span));
    }
    auto block = body(std::move(mutations));
    for (size_t d = 0; d < depth; ++d) {
      block =
          body({std::make_shared<ir::IfStmt>(condition, block, body({}), std::vector<ir::VarPtr>{}, span)});
    }
    definitions.push_back(block->stmts_);
    for (const auto& handoff : handoffs) definitions.push_back(std::make_shared<ir::EvalStmt>(handoff, span));
    facts.Analyze(seq(std::move(definitions)), &counts);
    assert(counts.full_dense_uses == 0);
    return counts;
  };
  const auto shallow = nested(32, 16);
  const auto deep = nested(32, 32);
  const auto dense = nested(64, 32);
  assert(deep.state_updates == shallow.state_updates);
  assert(deep.join_nodes == shallow.join_nodes);
  assert(deep.state_path_nodes == shallow.state_path_nodes);
  assert(deep.control_scopes == 2 * shallow.control_scopes);
  assert(dense.state_updates == 2 * deep.state_updates);
  assert(dense.use_edges == 2 * deep.use_edges);
}

}  // namespace

int main() {
  TestOperationCostRegistry();
  TestPtoIsaOperationCostControls();
  TestInputUseConstraints();
  TestPricedCoreWithPrivateAdapters();
  TestUncertainNativeGeometry(false);
  TestUncertainNativeGeometry(true);
  TestShadowOperationCosts();
  TestDistinctRowExpandAddBases();
  TestSanitizedRowExpandAddPrice();
  TestRowExpandAddSharedCrossover(1);
  TestRowExpandAddSharedCrossover(2);
  TestAnalyticalVectorSpecialCases();
  for (size_t readers : {1, 2}) {
    for (double register_cycles : {50, 80, 90}) TestFactoredVecToMatCosts(readers, register_cycles);
    TestFactoredVecToMatCosts(readers, 50, true);
  }
  TestVecFifoUseFacts();
  TestMultiFormalProducerDiscovery();
  TestContextBoundLayoutBackend();
  TestNzRegisterProducerScoring(false, true);
  TestNzRegisterProducerScoring(false, false);
  TestNzRegisterProducerScoring(true, true);
  TestNzRegisterProducerScoring(false, false, true);
  for (bool insert : {false, true}) {
    for (bool slice : {false, true}) TestProjectedVecToMatSource(insert, slice);
  }
  TestSplitGatherWithSharedCast();
  TestSplitGatherWithSharedCast(true);
  for (int delta : {-1, 0, 1}) TestSplitGatherWithSharedCast(true, false, delta);
  TestSplitGatherWithSharedCast(false, true);
  for (const auto testcase :
       {NativeTileCase::Cast, NativeTileCase::Multiply, NativeTileCase::MultiplySinglePanel,
        NativeTileCase::Add, NativeTileCase::AddBF16, NativeTileCase::AddPartialPanel,
        NativeTileCase::AddPartialValidity}) {
    TestNativeTileRecipeRoutes(testcase);
  }
  // The 48-column masked broadcast gather can reach the destination. At
  // 64 columns the input tail and scale occupy exactly one 256-byte span.
  const std::array<NativeTilePricingCase, 3> broadcast_prices{
      {{48, 1404.2, false}, {64, 156.2, true}, {80, 156.2, true}}};
  for (const auto& pricing : broadcast_prices) {
    TestNativeTileRecipeRoutes(NativeTileCase::Multiply, pricing);
    TestNativeTileRecipeRoutes(NativeTileCase::Add, pricing);
  }
  // FP32 input fills one register at 64 columns. Both adjacent panel widths
  // use a masked gather, whereas two full chunks only need extra cast work.
  const std::array<NativeTilePricingCase, 4> cast_prices{
      {{48, 1513.0, false}, {64, 105.0, true}, {80, 1897.0, false}, {128, 489.0, false}}};
  for (const auto& pricing : cast_prices) TestNativeTileRecipeRoutes(NativeTileCase::Cast, pricing);
  for (const auto testcase :
       {SharedNativeCase::Shared, SharedNativeCase::FlatReader, SharedNativeCase::AliasValidity,
        SharedNativeCase::SeparateBlock, SharedNativeCase::Split}) {
    TestSharedNativeProducer(testcase);
  }
  TestSplitFifoDiscoveryAcrossStatements(SplitFifoIntervening::IndependentScalarAndTile);
  for (const auto form :
       {SplitStoreForm::FoldedOffset, SplitStoreForm::FoldedLoop, SplitStoreForm::OpaqueOffset})
    TestSplitFifoDiscoveryAcrossStatements(SplitFifoIntervening::IndependentScalarAndTile, form);
  TestSplitFifoDiscoveryAcrossStatements(SplitFifoIntervening::ReadFlatAlias);
  TestSplitFifoDiscoveryAcrossStatements(SplitFifoIntervening::ReadAlloc);
  TestSplitFifoDiscoveryAcrossStatements(SplitFifoIntervening::ControlFlowBoundary);
  TestSplitFifoDiscoveryAcrossStatements(SplitFifoIntervening::SyncEffectBoundary);
  TestSplitFifoMultiplePendingProducers();
  TestSingleDirectLayoutKeepsBothRepacks(true);
  TestSingleDirectLayoutKeepsBothRepacks(false);
  TestSingleDirectLayoutKeepsBothRepacks(true, true);
  TestSingleDirectLayoutKeepsBothRepacks(false, true);
  TestFp8MxLeftMoveLayouts();
  for (int64_t n : {32, 64, 96, 128, 160}) TestMxRightTranspose(n, 128, MxRightTransposeCase::Supported);
  TestMxRightTranspose(64, 64, MxRightTransposeCase::Supported);
  TestMxRightTranspose(64, 256, MxRightTransposeCase::Supported);
  TestMxRightTranspose(48, 128, MxRightTransposeCase::InvalidGeometry);
  TestMxRightTranspose(64, 96, MxRightTransposeCase::InvalidGeometry);
  TestMxRightTranspose(4096, 64, MxRightTransposeCase::RightLoadFieldOverflow);
  TestMxRightTranspose(128, 128, MxRightTransposeCase::SharedData);
  TestMxRightTranspose(128, 128, MxRightTransposeCase::Split);
  TestMxRightTranspose(128, 128, MxRightTransposeCase::OtherFp8);
  TestMxRightTranspose(128, 128, MxRightTransposeCase::PartialSource);
  TestMxRightTranspose(128, 128, MxRightTransposeCase::OtherTarget);
  TestMxRightTranspose(128, 128, MxRightTransposeCase::IndependentWorkBeforeTranspose);
  TestMxRightTranspose(128, 128, MxRightTransposeCase::IndependentWorkAfterTranspose);
  TestMxRightTranspose(128, 128, MxRightTransposeCase::SourceAliasWrite);
  TestMxRightTranspose(128, 128, MxRightTransposeCase::PriorAliasValidity);
  TestMxRightTranspose(128, 128, MxRightTransposeCase::ScratchEscape);
  TestMxRightTranspose(128, 128, MxRightTransposeCase::OpaqueCall);
  TestMxRightTranspose(128, 128, MxRightTransposeCase::NestedOpaqueCall);
  TestMxRightTranspose(128, 128, MxRightTransposeCase::Barrier);
  TestGmMxScaleViewRetainsFlatBacking();
  TestVecToMatRoutes(16, 16, VecToMatFixture::Unpriced);
  TestVecToMatRoutes(16, 16, VecToMatFixture::Unpriced, 8);
  TestVecToMatRoutes(16, 32, VecToMatFixture::Unpriced);
  TestVecToMatRoutes(32, 32, VecToMatFixture::Unpriced);
  TestVecToMatRoutes(32, 32, VecToMatFixture::ForcePlain);
  TestVecToMatRoutes(32, 32, VecToMatFixture::Mutable);
  TestVecToMatRoutes(32, 32, VecToMatFixture::BranchLocal);
  TestVecToMatRoutes(16, 32, VecToMatFixture::DynamicWindow);
  TestVecToMatRoutes(32, 32, VecToMatFixture::DynamicRow, 16);
  TestVecToMatRoutes(32, 32, VecToMatFixture::ManualSync);
  TestVecToMatRoutes(32, 32, VecToMatFixture::ExplicitZeroOffset);
  TestVecToMatRoutes(32, 32, VecToMatFixture::ExplicitDenseStride);
  TestVecToMatRoutes(32, 32, VecToMatFixture::ExplicitNonzeroOffset);
  TestVecToMatRoutes(32, 32, VecToMatFixture::ExplicitPaddedStride);
  for (int cols : {16, 32, 48})
    TestPartialColumnInsert(64, cols, DataType::BF16, 0, PartialInsertSource::Load, true);
  TestPartialColumnInsert(64, 48, DataType::BF16, 16, PartialInsertSource::Load, true);
  TestPartialColumnInsert(64, 48, DataType::BF16, 32, PartialInsertSource::Load, false);
  TestPartialColumnInsert(64, 49, DataType::BF16, 0, PartialInsertSource::Load, false);
  TestPartialColumnInsert(32, 48, DataType::BF16, 0, PartialInsertSource::Load, false);
  TestPartialColumnInsert(64, 48, DataType::FP16, 0, PartialInsertSource::Load, false);
  for (const auto source :
       {PartialInsertSource::Formal, PartialInsertSource::Alias, PartialInsertSource::ValidityEdit})
    TestPartialColumnInsert(64, 48, DataType::BF16, 0, source, false);
  TestBoundedRowInserts();
  TestAuthoredFp8RowPlusOnePressure();
  TestVecToMatRoutes(16, 16, VecToMatFixture::SingleConsumer);
  TestVecToMatRoutes(32, 32, VecToMatFixture::SingleConsumer);
  TestVecToMatRoutes(144, 144, VecToMatFixture::SingleConsumer);
  TestPhysicalFifoCopies(1, 1);
  TestPhysicalFifoCopies(15, 2, true);
  TestPhysicalFifoCopies(63, 3);
  TestPhysicalFifoCopies(15, 3, true, true);
  TestPhysicalFifoCopies(1, 4);
  TestPhysicalFifoCopies(1, 4, true);
  TestFullPanelFifoPadding();
  TestIndependentVecToMatCapabilities();
  TestC2VVecStorage(128, 2);
  TestC2VVecStorage(160, 2);
  TestC2VVecStorage(160, 1);
  TestC2VVecStorage(64, 2, true);
  for (const auto flags : {FifoFlags::IsolatedCube, FifoFlags::IsolatedVector, FifoFlags::InlineCube,
                           FifoFlags::UnbalancedCube}) {
    TestMixedVecToMatRoute(32, false, ir::MemorySpace::Left, true, FifoSourceUse::SingleReader, flags);
  }
  TestMixedVecToMatRoute(32, false, ir::MemorySpace::Left, false, FifoSourceUse::SingleReader,
                         FifoFlags::IsolatedCube);
  // A second flat reader preserves the backing; both FIFO spellings can read it directly.
  for (const bool forced : {false, true}) {
    const auto explicit_cost =
        TestMixedVecToMatRoute(16, forced, ir::MemorySpace::Left, true, FifoSourceUse::SharedFlat);
    const auto implicit_cost =
        TestMixedVecToMatRoute(16, forced, ir::MemorySpace::Left, false, FifoSourceUse::SharedFlat);
    assert(std::abs(explicit_cost - implicit_cost) < 1e-9);
  }
  for (const bool explicit_mat : {false, true}) {
    TestMixedVecToMatRoute(16, false, ir::MemorySpace::Left, explicit_mat, FifoSourceUse::SharedNZ);
  }
  for (const auto operand : {ir::MemorySpace::Left, ir::MemorySpace::Right}) {
    for (const auto width : {16, 32}) {
      for (const bool forced : {false, true}) {
        const auto explicit_cost = TestMixedVecToMatRoute(width, forced, operand, true);
        const auto implicit_cost = TestMixedVecToMatRoute(width, forced, operand, false);
        assert(std::abs(explicit_cost - implicit_cost) < 1e-9);
      }
    }
  }
  pypto::backend::BackendConfig::SetBackendType(pypto::backend::BackendType::Ascend910);
  // The GM parent is wider than either source tile. Only the emitted tile's
  // column count is limited by the hardware's 12-bit FIXPIPE width field.
  TestAccNzStoreWindow(4080, 4096, true);
  TestAccNzStoreWindow(4096, 4096, false);
  TestAccNzStoreWindow(64, 8128, true);
  TestTransitiveParameterAlignment(true, false);
  TestTransitiveParameterAlignment(false, false);
  TestTransitiveParameterAlignment(true, true);
  TestTransitiveParameterAlignment(false, true);
  TestDispatchCounts(3, 2, 2, 12);
  TestDispatchCounts(int64_t{1} << 62, 2, 1, std::numeric_limits<int64_t>::max());
  TestDispatchCounts(int64_t{1} << 62, 1, 2, std::numeric_limits<int64_t>::max());
  TestFloorDivisionAlignment();
  TestHostMatrixLayout(HostMatrixDispatch::Implicit, 1, true);
  TestHostMatrixLayout(HostMatrixDispatch::RankZero, 1, true);
  TestHostMatrixLayout(HostMatrixDispatch::Implicit, std::nullopt, false);
  TestHostMatrixLayout(HostMatrixDispatch::RankZero, 2, false);
  TestHostMatrixLayout(HostMatrixDispatch::UnknownRank, 1, false);
  TestHostMatrixLayout(HostMatrixDispatch::PartialSlice, 1, false);
  TestHostMatrixLayout(HostMatrixDispatch::FullSlice, 1, false);
  TestHostMatrixLayout(HostMatrixDispatch::Mutable, 1, false);
  // A Qwen-size NZ source needs multiple bursts with a gap over 16 bits.
  TestHostMatrixLayout(HostMatrixDispatch::Implicit, 1, true, true);
  TestHostMatrixLayout(HostMatrixDispatch::Implicit, 1, true, true, pypto::backend::BackendType::Ascend950);
  TestHostInputProjectionCost(false, 1);
  TestHostInputProjectionCost(true, 1);
  TestHostInputProjectionCost(false, 3);
  TestHostInputProjectionCost(true, 3);
  TestHostInputProjectionCost(false, 3, 1, 1);
  TestHostInputProjectionCost(false, 3, 2, 2);
  TestHostInputProjectionCost(false, 3, 2);
  TestHostInputProjectionCost(false, 3, 5);
  const auto span = ir::Span::unknown();
  const std::vector<int64_t> dims{64, 64};
  const auto tensor = std::make_shared<ir::TensorType>(dims, DataType::FP16, std::nullopt);
  const auto weight = std::make_shared<ir::Var>("weight", tensor, span);
  const auto activation = std::make_shared<ir::Var>("activation", tensor, span);
  const auto zero = std::make_shared<ir::ConstInt>(0, DataType::INDEX, span);
  const auto offsets = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{zero, zero}, span);
  const auto shape = std::make_shared<ir::MakeTuple>(tensor->shape_, span);
  auto load = [&](const ir::VarPtr& input, ir::MemorySpace memory, const char* name) {
    auto call = ir::OpRegistry::GetInstance().Create("tile.load", {input, offsets, shape, shape},
                                                     {{"target_memory", memory}}, span);
    auto tile = std::make_shared<ir::Var>(name, call->GetType(), span);
    return std::make_shared<ir::AssignStmt>(tile, call, span);
  };
  auto body = std::make_shared<ir::SeqStmts>(
      std::vector<ir::StmtPtr>{load(weight, ir::MemorySpace::Mat, "w_tile"),
                               load(activation, ir::MemorySpace::Vec, "a_tile"),
                               std::make_shared<ir::ReturnStmt>(span)},
      span);
  auto kernel = std::make_shared<ir::Function>(
      "kernel", std::vector<ir::VarPtr>{weight, activation},
      std::vector<ir::ParamDirection>{ir::ParamDirection::In, ir::ParamDirection::In},
      std::vector<ir::TypePtr>{}, body, span, ir::FunctionType::InCore);
  auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "loads", span);

  ir::pass::AutoLayoutOptions opts;
  opts.reusable_tensors.insert("weight");
  auto baseline = al::ExtractLayoutInstance(program, opts.cost_model, opts.reusable_tensors);
  assert(baseline.operations.size() == 2);
  assert(baseline.values.at("weight").admissible_layouts ==
         std::vector<al::LayoutSpec>{al::LayoutSpec::ND()});

  // The caller can supply prepacked NZ weights. DN still requires an internally
  // owned buffer, even for the aligned external Vec input.
  opts.cost_model.allow_external_input_relayout = true;
  auto choices = al::ExtractLayoutInstance(program, opts.cost_model, opts.reusable_tensors);
  const auto& activation_layouts = choices.values.at("activation").admissible_layouts;
  assert(std::find(activation_layouts.begin(), activation_layouts.end(), al::LayoutSpec::DN()) ==
         activation_layouts.end());
  auto weight_type = [](const ir::ProgramPtr& prog) {
    return ir::AsTensorTypeLike(prog->GetFunction("kernel")->params_.front()->GetType());
  };
  opts.custom_conversion_costs["weight"][{al::LayoutSpec::ND(), al::LayoutSpec::NZ()}] = 1e6;
  assert(al::detail::TensorTypeLayout(weight_type(ir::pass::AutoLayout(opts)(program))) ==
         ir::TensorLayout::ND);
  opts.custom_conversion_costs["weight"][{al::LayoutSpec::ND(), al::LayoutSpec::NZ()}] = 0.0;
  const auto rewritten = ir::pass::AutoLayout(opts)(program);
  assert(al::detail::TensorTypeLayout(weight_type(rewritten)) == ir::TensorLayout::NZ);
  const auto blocked = ir::pass::BlockNzTensorViews()(rewritten);
  assert(weight_type(blocked)->shape_.size() == 5);
  TestDistinctTileDefinitionsWithRepeatedHints();
  TestGenericVecOutputLayoutAssignment();
  TestValueOnlyWritebackWithRepeatedHints("t", "t");
  TestValueOnlyWritebackWithRepeatedHints("t__ssa_v0", "t__ssa_v1");
  TestValueOnlyWritebackWithRepeatedHints("t_1", "t_2");
  TestStoreBindingAcrossUnmodeledStore(false);
  TestStoreBindingAcrossUnmodeledStore(true);
  TestCallSiteAndFunctionNamesKeepTheirOwnLayouts(false);
  TestCallSiteAndFunctionNamesKeepTheirOwnLayouts(true);
  TestValueOnlyJoinCapacity(256, false, 1);
  TestValueOnlyJoinCapacity(512, false, std::nullopt);  // Three 64 KiB tiles exceed Vec capacity.
  TestValueOnlyJoinCapacity(512, true, 0);
  TestVecCopyLifetime(384, 768, true, false, 0);  // A later allocation exceeds 184 KiB with the copy.
  TestVecCopyLifetime(384, 576, true, false, 1);  // Transpose scratch is free by the later allocation.
  TestVecCopyLifetime(320, 320, true, true, 1);   // A second transpose exceeds capacity with the first copy.
  TestVecCopyLifetime(320, 320, false, true, 2);  // The same copies fit if their lifetimes are disjoint.
  // Both representations of A must survive B for the next iteration.
  TestVecCopyLifetime(384, 768, false, false, 0, VecPressureScope::ForLoop);
  TestVecCopyLifetime(384, 768, false, false, 0, VecPressureScope::WhileLoop);
  TestVecCopyLifetime(384, 576, true, false, 0, VecPressureScope::Reserved);
  TestVecCopyLifetime(384, 768, true, false, 0, VecPressureScope::UnmodeledGenerator);
  TestVecConversionPressure(false);
  TestVecConversionPressure(true);
  TestMutableVecPartialAssignment(false);
  TestMutableVecPartialAssignment(true);
  TestSubviewStore(true);
  TestSubviewStore(false);
  TestSubviewStore(true, true);
  TestSubviewStore(false, true);
  TestSubviewStore(false, true, /*inline_store=*/true);
  TestVecLoopConversions(true, 2);
  TestVecLoopConversions(true, 0);
  TestVecLoopConversions(false, 2);
  TestVecLoopConversions(true, 1, /*while_loop=*/true);
  TestVecLoopConversions(true, 0, /*while_loop=*/true);
  TestVecLoopConversions(false, 2, /*while_loop=*/false, /*column_input=*/true);
  TestUnmodeledVecLoopConversion(false);
  TestUnmodeledVecLoopConversion(true);
}
