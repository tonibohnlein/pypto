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
#include <iterator>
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

#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/ascend_l0_spec.h"
#include "pypto/backend/ascend/ascend_layout_spec.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/ascend/vec_to_mat_boundary.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/backend/common/vec_to_mat_handoff.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/auto_layout/options.h"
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
#include "src/ir/transforms/auto_layout/extraction_internal.h"
#include "src/ir/transforms/auto_layout/input_use.h"
#include "src/ir/transforms/auto_layout/nz_register_producer.h"
#include "src/ir/transforms/auto_layout/vec_to_mat_cost.h"
#include "src/ir/transforms/utils/split_fifo_slots.h"
#include "src/ir/transforms/utils/vec_fifo_source_facts.h"

namespace ir = pypto::ir;
namespace al = ir::auto_layout;
namespace backend = pypto::backend;
using pypto::DataType;

namespace {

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
  al::LayoutExtractionPolicy forced;
  forced.forced_vec_to_mat = {al::VecToMatProtocol::AivInsert, al::LayoutSpec::FractalNZRowPlusOne()};
  try {
    al::ExtractLayoutInstance(program, model, {}, {}, forced);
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
  al::LayoutExtractionPolicy policy;
  if (force_plain) {
    policy.forced_vec_to_mat = {al::VecToMatProtocol::AivInsert, al::LayoutSpec::FractalNZ()};
  }
  al::LayoutWritebackBindings bindings;
  const auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings, policy);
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
    const auto& src = instance.values.at(op.inputs[1]);
    const auto& dst = instance.values.at(op.output);
    const auto transfer = al::detail::EstimateVecToMatTransfer(model, src, dst, false);
    for (const auto& cfg : op.configs) {
      const auto layout = cfg.ExecutionInputLayout(1);
      const bool private_repack = !cfg.local_vec_conversions.empty();
      assert(cfg.HasSharedVecToMatPack() == (layout.IsVecToMatNz() && !private_repack));
      const double pack = private_repack ? model.EstimateVecToMatPackCost(src, layout) : 0.0;
      assert(std::abs(cfg.op_cost_cycles - transfer - pack) < 1e-9);
    }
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
    const auto transfer = al::detail::EstimateVecToMatTransfer(model, input, output, false);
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
  al::LayoutExtractionPolicy policy;
  if (forced) policy.forced_vec_to_mat = {al::VecToMatProtocol::MixedFifo, force_pitch};
  al::LayoutWritebackBindings bindings;
  std::unordered_map<std::string, al::VecToMatWrittenSite> written;
  bindings.collect_vec_to_mat_diagnostics = flags != FifoFlags::None;
  if (bindings.collect_vec_to_mat_diagnostics) bindings.written_vec_to_mat_sites = &written;
  const auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings, policy);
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
    const auto& spec = model.GetBackend()->RequireExtension<backend::AscendLayoutSpec>();
    const auto discovered = al::FindNzRegisterProducers(multi, spec, {});
    const auto outlined = discovered.CapabilitiesFor(insert);
    assert(outlined && std::holds_alternative<al::Register2DVfRecipe>(outlined->plan->recipe));
    bindings.collect_vec_to_mat_diagnostics = true;
    const auto problem = al::ExtractLayoutInstance(multi, model, {}, {}, &bindings);
    assert(bindings.orch.call_sites.at("kernel").size() == 2);
    assert(bindings.nz_register_producers.empty());
    assert(bindings.vec_to_mat_diagnostics.size() == 2);
    for (const auto& site : bindings.vec_to_mat_diagnostics) {
      assert(site.route_rejections.at("register-nz") == al::VecToMatRejection::UnprovenVariantOwnership);
    }
    for (const auto& operation : problem.operations) {
      for (const auto& cfg : operation.configs) assert(!cfg.direct_nz_write);
    }
    const auto result = al::SolveAutoLayout(problem);
    const auto rewritten =
        al::detail::ApplySolvedLayout(problem, std::move(bindings), result.WritebackAssignment());
    const auto helper_type = ir::As<ir::TileType>(rewritten->GetFunction("vf")->params_.front()->GetType());
    assert(al::EffectiveTileLayout(helper_type) == al::LayoutSpec::RowMajorFlat());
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
  const auto& output = instance.values.at(op.output);
  const double transfer = al::detail::EstimateVecToMatTransfer(model, source, output, false);
  const double pack =
      expect_direct ? 0.0 : model.EstimateVecToMatPackCost(source, selected.ExecutionInputLayout(1));
  assert(std::abs(selected.op_cost_cycles - transfer - (expect_direct ? 256.0 : 64.0) - pack) < 1e-9);
  const auto rewritten =
      al::detail::ApplySolvedLayout(trial, std::move(bindings), solution.WritebackAssignment());
  const auto vf_param = ir::As<ir::TileType>(rewritten->GetFunction("vf")->params_.front()->GetType());
  assert(al::EffectiveTileLayout(vf_param) ==
         (expect_direct ? al::LayoutSpec::FractalNZ() : al::LayoutSpec::RowMajorFlat()));
}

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
  for (bool direct : {false, true}) {
    al::LayoutWritebackBindings bindings;
    auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings);
    for (const auto& op : instance.operations) {
      if (op.output != "joined_exclusive") continue;
      assert(op.configs.size() == 4);
      const auto& source = instance.values.at(op.inputs.front());
      const auto& target = instance.values.at(op.output);
      const double transfer = al::detail::EstimateVecToMatTransfer(model, source, target, true);
      for (const auto& cfg : op.configs) {
        const auto layout = cfg.ExecutionInputLayout(0);
        const bool direct_write = cfg.direct_nz_write.has_value();
        assert(cfg.local_vec_conversions.size() == (direct_write ? 0 : 1));
        if (direct_write) assert(cfg.RequiredSourceLayout() == layout);
        const auto pack = direct_write ? 0.0 : model.EstimateVecToMatPackCost(source, layout);
        assert(std::abs(cfg.op_cost_cycles - transfer - pack) < 1e-9);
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
      al::LayoutExtractionPolicy forced;
      forced.forced_vec_to_mat = {al::VecToMatProtocol::MixedFifo, plain, false};
      const auto forced_instance = al::ExtractLayoutInstance(program, model, {}, {}, forced);
      assert(find_shared(forced_instance)->configs.size() == 1);
      assert(find_shared(forced_instance)->configs.front().ExecutionInputLayout(0) == plain);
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

enum class SharedNativeCase { Shared, FlatReader, AliasValidity, SeparateBlock, EffectBoundary, Split };

void TestHandoffTransferPricing() {
  using Memory = ir::MemorySpace;
  al::LayoutCostModel model;
  model.SetBackend(*backend::GetBackendInstance(backend::BackendType::Ascend950));
  const auto nz = al::LayoutSpec::FractalNZ();
  const auto zn = al::LayoutSpec::FractalZN();
  al::ValueNode source{"source", {32, 64}, DataType::BF16, Memory::Vec, al::LayoutSpec::RowMajorFlat()};
  al::ValueNode mat{"mat", source.shape, source.dtype, Memory::Mat, nz};
  al::ValueNode right{"right", source.shape, source.dtype, Memory::Right, zn};
  auto joined = mat;
  joined.shape[0] *= 2;
  const auto cost = [&](const al::ValueNode& target, bool split = false) {
    return al::detail::EstimateVecToMatTransfer(model, source, target, split);
  };
  const auto fallback = [&] { return al::detail::EstimateFallbackHandoffCost(model, source, right, true); };
  const auto transfer = source.ByteSize() / 129.7;
  assert(cost(mat) == transfer && cost(joined, true) == transfer);
  assert(cost(right) == transfer + model.EstimateMoveCost(mat, right, nz, zn));
  const auto original = cost(right);
  const auto original_fallback = fallback();
  al::ValueNode rhs_source{
      "rhs", {64, 128}, DataType::FP8E4M3FN, Memory::Vec, al::LayoutSpec::RowMajorFlat()};
  al::ValueNode rhs_target{"right", {128, 64}, rhs_source.dtype, Memory::Right, zn};
  const auto rhs_price = [&](al::RhsTransposeRoute route) {
    return al::detail::PriceRhsTranspose(model, rhs_source, rhs_target, route);
  };
  const auto view = rhs_price(al::RhsTransposeRoute::MatView);
  const auto physical = rhs_price(al::RhsTransposeRoute::VecTranspose);
  model.mte1_l1_to_l0_bytes_per_cycle = 1.0;
  assert(cost(right) == original && cost(joined, true) == transfer);
  model.vec_to_mat_bytes_per_cycle *= 2;
  assert(cost(mat) == transfer / 2 && cost(joined, true) == transfer / 2);
  assert(std::abs(cost(right) - original + transfer / 2) < 1e-9);
  assert(std::abs(fallback() - original_fallback + transfer / 2) < 1e-9);
  const auto repriced_view = rhs_price(al::RhsTransposeRoute::MatView);
  const auto repriced_physical = rhs_price(al::RhsTransposeRoute::VecTranspose);
  const double rhs_delta = rhs_source.ByteSize() / 129.7 / 2;
  assert(repriced_view.private_vec_bytes == view.private_vec_bytes);
  assert(repriced_physical.private_vec_bytes == physical.private_vec_bytes);
  assert(std::abs(repriced_view.cycles - view.cycles + rhs_delta) < 1e-9);
  assert(std::abs(repriced_physical.cycles - physical.cycles + rhs_delta) < 1e-9);
  model.mte1_l0b_bytes_per_cycle = 1.0;
  assert(cost(right) > original && cost(joined, true) == transfer / 2);
}

void TestNativeFifoDomainUnderRepricing(const ir::ProgramPtr& program, const backend::Backend& target,
                                        bool allows_direct_producer) {
  class RepricedA5 : public backend::Backend {
   public:
    RepricedA5(const backend::Backend& target, double extra_setup_cycles)
        : Backend(target.GetSoC()), layout_(target.RequireExtension<backend::AscendLayoutSpec>()) {
      layout_.pricing.vec_to_mat_analytical.register_setup_cycles += extra_setup_cycles;
      RegisterExtension(&layout_);
      RegisterExtension(&target.RequireExtension<backend::AscendTargetSpec>());
      RegisterExtension(&target.RequireExtension<backend::AscendL0Spec>());
      RegisterExtension(&target.RequireExtension<backend::AscendCrossCoreSpec>());
    }
    std::string GetTypeName() const override { return "ascend950"; }
    std::string GetArchFamily() const override { return "ascend"; }

   private:
    backend::AscendLayoutSpec layout_;
  };
  constexpr double extra_setup = 5000;
  const RepricedA5 normal(target, 0.0), slow(target, extra_setup);
  al::LayoutCostModel model;
  model.SetBackend(normal);
  const auto baseline = al::ExtractLayoutInstance(program, model);
  model.SetBackend(slow);
  const auto repriced = al::ExtractLayoutInstance(program, model);

  assert(baseline.value_order == repriced.value_order);
  for (const auto& name : baseline.value_order) {
    assert(baseline.values.at(name).admissible_layouts == repriced.values.at(name).admissible_layouts);
  }
  assert(baseline.operations.size() == repriced.operations.size());
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto& producer = registry.GetOp("tile.col_expand_mul")->name_;
  size_t direct_candidates = 0;
  for (size_t i = 0; i < baseline.operations.size(); ++i) {
    const auto& base = baseline.operations[i];
    const auto& updated = repriced.operations[i];
    assert(base.op_id == updated.op_id && base.inputs == updated.inputs && base.output == updated.output);
    assert(base.configs.size() == updated.configs.size());
    for (size_t j = 0; j < base.configs.size(); ++j) {
      auto config = updated.configs[j];
      const bool direct = base.op_name == producer && config.output_layout.IsVecToMatNz();
      direct_candidates += direct;
      assert(std::abs(config.op_cost_cycles - base.configs[j].op_cost_cycles - (direct ? extra_setup : 0.0)) <
             1e-9);
      config.op_cost_cycles = base.configs[j].op_cost_cycles;
      assert(config == base.configs[j]);
    }
  }
  // Ordinary support pruning runs first. The all-reader proof then admits
  // both writer pitches, or leaves the domain flat if a reader needs it.
  assert(direct_candidates == (allows_direct_producer ? 2U : 0U));
}

void TestFixedHandoffGraphUnderRepricing(const ir::ProgramPtr& program, const backend::Backend& target) {
  constexpr double fast_rate = 192;
  constexpr double slow_rate = 96;
  al::LayoutCostModel model;
  model.SetBackend(target);
  model.mte2_vec_bytes_per_cycle = fast_rate;
  const auto baseline = al::ExtractLayoutInstance(program, model);
  al::LayoutWritebackBindings baseline_bindings;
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
  } else if (testcase == SharedNativeCase::EffectBoundary) {
    // Both moves still consume the same whole tile, but they straddle an
    // authored effect outside the direct writer's shared execution region.
    body.push_back(std::make_shared<ir::EvalStmt>(ops.Create("system.syncall", {}, span), span));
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
    TestNativeFifoDomainUnderRepricing(program, *target, testcase == SharedNativeCase::Shared);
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
    if (testcase == SharedNativeCase::EffectBoundary) {
      size_t transfers = 0;
      for (const auto& op : instance.operations) {
        if (op.op_name != ops.GetOp("tile.move")->name_) continue;
        ++transfers;
        assert(std::none_of(op.configs.begin(), op.configs.end(),
                            [](const auto& cfg) { return cfg.direct_nz_write.has_value(); }));
        for (const auto& pitch : {al::LayoutSpec::FractalNZ(), al::LayoutSpec::FractalNZRowPlusOne()}) {
          assert(std::any_of(op.configs.begin(), op.configs.end(), [&](const auto& cfg) {
            return cfg.vec_to_mat_source && cfg.PhysicalHandoffLayout() == pitch;
          }));
        }
      }
      assert(transfers == 2);
    }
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
  {
    // Each specialization must satisfy both readers, even though the proof
    // refers to the same producer in the original callee.
    std::vector<ir::VarPtr> params;
    std::vector<ir::StmtPtr> calls;
    for (size_t i = 0; i < 2; ++i) {
      const auto data = std::make_shared<ir::Var>("x" + std::to_string(i), x->GetType(), span);
      const auto row = std::make_shared<ir::Var>("s" + std::to_string(i), scale->GetType(), span);
      params.insert(params.end(), {data, row});
      const auto call = std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>(func->name_),
                                                   std::vector<ir::ExprPtr>{data, row}, span);
      calls.push_back(std::make_shared<ir::EvalStmt>(call, span));
    }
    const auto entry = std::make_shared<ir::Function>(
        "entry", params, std::vector<ir::ParamDirection>(params.size(), ir::ParamDirection::In),
        std::vector<ir::TypePtr>{}, std::make_shared<ir::SeqStmts>(calls, span), span,
        ir::FunctionType::Orchestration);
    const auto multi =
        std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{entry, func}, "multi", span);
    al::LayoutWritebackBindings sites;
    auto forced = al::ExtractLayoutInstance(multi, model, {}, {}, &sites);
    assert(sites.nz_register_producers.size() == 4);
    std::array<std::vector<std::string>, 2> readers;
    const std::array pitches{plain, padded};
    for (size_t i = 0; i < pitches.size(); ++i) {
      const auto& site = sites.sites.at(al::detail::TileLayoutPrefix(multi, func->name_, true, i));
      for (size_t index = site.begin; index < site.end; ++index) {
        auto& op = forced.operations[index];
        if (!sites.nz_register_producers.count(op.op_id)) continue;
        const auto selected = std::find_if(op.configs.begin(), op.configs.end(), [&](const auto& cfg) {
          return cfg.direct_nz_write && cfg.PhysicalHandoffLayout() == pitches[i];
        });
        assert(selected != op.configs.end());
        op.configs = {*selected};
        readers[i].push_back(op.op_id);
      }
      assert(readers[i].size() == 2);
    }
    const auto result = al::SolveAutoLayout(forced);
    std::unordered_map<std::string, al::VecToMatWrittenSite> written_sites;
    sites.written_vec_to_mat_sites = &written_sites;
    const auto rewritten =
        al::detail::ApplySolvedLayout(forced, std::move(sites), result.WritebackAssignment());
    assert(rewritten->functions_.size() == 5);  // Entry, two variants and two private helpers.
    std::array<ir::ExprPtr, 2> backing;
    for (size_t i = 0; i < pitches.size(); ++i) {
      for (const auto& id : readers[i]) {
        const auto& site = written_sites.at(id);
        const auto& input = site.handoff->args_.at(site.source_argument);
        assert(al::EffectiveTileLayout(ir::As<ir::TileType>(input->GetType())) == pitches[i]);
        assert(!backing[i] || backing[i] == input);
        backing[i] = input;
      }
    }
    assert(backing[0] != backing[1]);
  }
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
          direct ? al::EstimateNzTileProducerCost(model, std::get<al::NativeTileRecipe>(group->recipe), *tile)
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
          assert(charged == transfer);
          transfer_cycles += transfer;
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
        // A partial reader choice also constrains its missing producer and the other reader.
        al::LayoutAssignment partial;
        partial.op_configs.emplace(reader_id, assignment.op_configs.at(reader_id));
        ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {},
                                ir::MemoryPlanner::PyPTO, false, ir::kDefaultRuntimeKind, true, false, false,
                                ir::AutoSyncStrategy::Event, target);
        context.EnterContext();
        const auto completed = al::ApplyLayoutAssignment(program, partial);
        context.ExitContext();
        ir::assert_structural_equal(completed, written);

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
  for (auto [trial, capacity] :
       {std::pair{&plain_only, int64_t{37152}}, std::pair{&padded_only, int64_t{37440}}}) {
    const auto result = al::SolveAutoLayout(*trial);
    assert(al::EstimateVecPeaks(*trial, result.Assignment()).front() == capacity);
    trial->vec_memory_regions.front().capacity = capacity;
    assert(al::CheckVecConversionCapacity(*trial, result.Assignment()).empty());
    trial->vec_memory_regions.front().capacity = capacity - 1;
    assert(al::EstimateVecPeaks(*trial, result.Assignment()).front() == capacity);
    // The plain direct writer retains the declared footprint. Capacity
    // repair here checks extra layout storage, including the padded panels.
    const auto issues = al::CheckVecConversionCapacity(*trial, result.Assignment());
    assert(!issues.empty() == (trial == &padded_only));
  }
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

struct NativeTileCastCase {
  DataType dtype = DataType::BF16;
  int mode = 1;
  int saturation_mode = 0;
  const char* rounding = "R";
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
                                std::optional<NativeTilePricingCase> pricing = std::nullopt,
                                NativeTileCastCase cast_case = {}) {
  const bool cast = testcase == NativeTileCase::Cast;
  const bool single_panel = testcase == NativeTileCase::MultiplySinglePanel;
  const bool add = !cast && !single_panel && testcase != NativeTileCase::Multiply;
  const bool supported = testcase != NativeTileCase::AddPartialPanel &&
                         testcase != NativeTileCase::AddPartialValidity && (!cast || cast_case.rounding);
  const int64_t width = pricing                                       ? pricing->width
                        : testcase == NativeTileCase::AddPartialPanel ? 136
                        : add                                         ? 144
                        : single_panel                                ? 16
                                                                      : 64;
  const auto dtype = cast                                         ? cast_case.dtype
                     : add && testcase != NativeTileCase::AddBF16 ? DataType::FP16
                                                                  : DataType::BF16;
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
    produced = bind("casted", registry.Create("tile.cast", {a_vec},
                                              {{"target_type", dtype},
                                               {"mode", cast_case.mode},
                                               {"saturation_mode", cast_case.saturation_mode}},
                                              span));
  }
  const auto handoff_call = move(produced, ir::MemorySpace::Mat);
  const auto a_mat = bind("a_mat", handoff_call);
  std::vector<ir::TypePtr> return_types;
  if (supported || cast) {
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
  assert(caps->requires_whole_tile_read_coverage);
  const auto& recipe = std::get<al::NativeTileRecipe>(caps->plan->recipe);
  using Operation = al::NativeTileRecipe::Operation;
  const auto expected = cast
                            ? (cast_case.mode == 1 ? Operation::CastNearestEven : Operation::CastAwayFromZero)
                            : (add ? Operation::AddZero : Operation::Multiply);
  assert(recipe.operation == expected && recipe.input_dtype == (cast ? DataType::FP32 : dtype));
  assert(ir::IsOp(recipe.tile_producer, cast  ? "tile.cast"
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
      if (cast && direct) {
        struct Conversions : ir::IRVisitor {
          std::vector<ir::CallPtr> calls;
          void VisitExpr_(const ir::CallPtr& call) override {
            if (ir::IsOp(call, "reg.convert")) calls.push_back(call);
            IRVisitor::VisitExpr_(call);
          }
        } conversions;
        for (const auto& [_, func] : rewritten->functions_) {
          if (func->func_type_ == ir::FunctionType::VF) conversions.VisitStmt(func->body_);
        }
        assert(!conversions.calls.empty());
        for (const auto& call : conversions.calls) {
          assert(call->GetKwarg<DataType>("dtype") == dtype);
          assert(call->GetKwarg<std::string>("rounding") == cast_case.rounding);
          assert(!call->GetKwarg<bool>("saturate"));
        }
      }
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

enum class SplitStoreForm { ExplicitChunk, FoldedOffset, FoldedLoop, OpaqueOffset, ShortWrite };

void TestSplitFifoDiscoveryAcrossStatements(SplitFifoIntervening kind,
                                            SplitStoreForm form = SplitStoreForm::ExplicitChunk,
                                            bool manual_flags = false) {
  const int lanes = form == SplitStoreForm::ExplicitChunk || form == SplitStoreForm::ShortWrite ? 64 : 128;
  const int columns = form == SplitStoreForm::ShortWrite ? 128 : lanes;
  using Memory = ir::MemorySpace;
  const auto span = ir::Span::unknown();
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto* backend = pypto::backend::GetBackendInstance(pypto::backend::BackendType::Ascend950);
  const auto& spec = backend->RequireExtension<pypto::backend::AscendLayoutSpec>();
  const auto index = [&](int64_t value) { return ir::MakeIndexConst(value, span); };
  const auto tuple = [&](std::vector<ir::ExprPtr> elems) {
    return std::make_shared<ir::MakeTuple>(std::move(elems), span);
  };

  const auto flat_type = std::make_shared<ir::TileType>(std::vector<int64_t>{16 * columns}, DataType::BF16,
                                                        std::nullopt, std::nullopt, Memory::Vec);
  const auto alloc_type = std::make_shared<ir::TileType>(std::vector<int64_t>{16, columns}, DataType::BF16,
                                                         std::nullopt, std::nullopt, Memory::Vec);
  const auto slot_type = std::make_shared<ir::TileType>(std::vector<int64_t>{32, columns}, DataType::BF16,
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
  ir::ExprPtr offset = std::make_shared<ir::Mul>(row, index(columns), DataType::INDEX, span);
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
                      {{"name", std::string("v2c_buf")}, {"size", 128 * columns}, {"base", 0}}, span);
  const auto reserved = std::make_shared<ir::Var>("v2c_buf", reserve_call->GetType(), span);
  const auto aic_init = registry.Create("system.aic_initialize_pipe", {zero_i32, reserved},
                                        {{"dir_mask", ir::core_affinity::kDirMaskV2C},
                                         {"slot_size", 64 * columns},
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
                                         {"slot_size", 64 * columns},
                                         {"slot_num", 2},
                                         {"local_slot_num", 1},
                                         {"id", 0}},
                                        span);
  const auto seed = std::make_shared<ir::Var>("seed", seed_type, span);
  const auto cond = std::make_shared<ir::Var>("cond", std::make_shared<ir::ScalarType>(DataType::BOOL), span);
  const auto idx_in =
      std::make_shared<ir::Var>("idx_in", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
  const auto create_call = registry.Create("tile.create", {tuple({index(16), index(columns)})},
                                           {{"dtype", DataType::BF16}, {"target_memory", Memory::Vec}}, span);
  const auto alloc = std::make_shared<ir::Var>("alloc", alloc_type, span);
  const auto reshape_call = registry.Create("tile.reshape", {alloc, tuple({index(16 * columns)})}, span);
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
  if (manual_flags) {
    for (const auto* op : {"system.set_flag", "system.wait_flag"}) {
      const auto flag = registry.Create(op, {}, {{"src_pipe", 2}, {"dst_pipe", 3}, {"event_id", 0}}, span);
      aiv_stmts.insert(aiv_stmts.end() - 1, std::make_shared<ir::EvalStmt>(flag, span));
    }
  }
  switch (kind) {
    case SplitFifoIntervening::IndependentScalarAndTile: {
      const auto scalar_next =
          std::make_shared<ir::Var>("idx_next", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
      const auto other_create =
          registry.Create("tile.create", {tuple({index(16), index(columns)})},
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

  const auto slots = ir::FindSplitFifoSlots(program);
  assert(slots.count(push_call.get()) == 1);
  const bool expect_repack = !manual_flags && kind == SplitFifoIntervening::IndependentScalarAndTile &&
                             form != SplitStoreForm::ShortWrite;
  const bool expect_found = expect_repack && form != SplitStoreForm::OpaqueOffset;
  ir::SplitFifoSlots repack_sites;
  const auto plans = al::FindNzRegisterProducers(program, spec, slots, &repack_sites);
  assert(plans.size() == (expect_found ? 1U : 0U));
  assert(repack_sites.count(push_call.get()) == expect_repack);
  auto without_register = spec;
  without_register.vec_to_mat.register_producer = false;
  ir::SplitFifoSlots ordinary_sites;
  const auto ordinary = al::FindNzRegisterProducers(program, without_register, slots, &ordinary_sites);
  assert(ordinary.empty() && ordinary_sites == repack_sites);
  if (expect_repack && form == SplitStoreForm::OpaqueOffset) {
    const auto normalized = ir::pass::Simplify()(program);
    const auto normalized_slots = ir::FindSplitFifoSlots(normalized);
    assert(normalized_slots.size() == 1);
    const auto recipes = al::FindNzRegisterProducers(normalized, spec, normalized_slots);
    assert(recipes.size() == 1);
    const auto body = ir::As<ir::SeqStmts>(normalized->GetFunction("vec")->body_);
    assert(body && !body->stmts_.empty());
    const auto push = ir::As<ir::EvalStmt>(body->stmts_.back());
    assert(push);
    const auto cap = recipes.CapabilitiesFor(ir::As<ir::Call>(push->expr_));
    assert(cap && cap->implementations.size() == 2);
  }

  al::LayoutCostModel model;
  model.SetBackend(*backend);
  al::LayoutExtractionPolicy policy;
  if (expect_repack) {
    for (const auto& layout : {al::LayoutSpec::FractalNZ(), al::LayoutSpec::FractalNZRowPlusOne()}) {
      policy.forced_vec_to_mat = {al::VecToMatProtocol::MixedFifo, layout, false};
      al::LayoutWritebackBindings bindings;
      const auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings, policy);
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
    policy.forced_vec_to_mat.reset();
  } else if (manual_flags || form == SplitStoreForm::ShortWrite) {
    al::LayoutWritebackBindings diagnostic;
    diagnostic.collect_vec_to_mat_diagnostics = true;
    const auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &diagnostic);
    for (const auto& op : instance.operations) {
      if (op.op_name != "tile.tpush_to_aic") continue;
      for (const auto& cfg : op.configs) assert(!cfg.vec_to_mat_source);
    }
    const auto expected =
        manual_flags ? al::VecToMatRejection::ManualFlags : al::VecToMatRejection::UnprovedSource;
    assert(std::any_of(
        diagnostic.vec_to_mat_diagnostics.begin(), diagnostic.vec_to_mat_diagnostics.end(),
        [&](const auto& site) { return site.op_name == "tile.tpush_to_aic" && site.reason == expected; }));
  }
  if (expect_found) {
    const auto caps = plans.CapabilitiesFor(push_call);
    assert(caps.has_value());
    assert(!caps->requires_whole_tile_read_coverage);
    assert(caps->implementations.size() == 2U);
    assert(caps->FindImplementation(al::LayoutSpec::FractalNZ()) != nullptr);
    assert(caps->FindImplementation(al::LayoutSpec::FractalNZRowPlusOne()) != nullptr);
    assert(caps->plan->store_count == 16.0);
    {
      al::LayoutWritebackBindings bindings;
      const auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings);
      assert(bindings.nz_register_producers.size() == 1U);
      const auto handoff_id = bindings.nz_register_producers.begin()->first;
      const auto handoff = std::find_if(instance.operations.begin(), instance.operations.end(),
                                        [&](const auto& op) { return op.op_id == handoff_id; });
      assert(handoff != instance.operations.end() && handoff->configs.size() == 4);
      const auto& input = instance.values.at(handoff->inputs.front());
      const auto& output = instance.values.at(handoff->output);
      const auto transfer = al::detail::EstimateVecToMatTransfer(model, input, output, true);
      for (const auto& cfg : handoff->configs) {
        const auto physical = cfg.PhysicalHandoffLayout();
        const bool direct = cfg.direct_nz_write.has_value();
        const bool plain = physical == al::LayoutSpec::FractalNZ();
        const double pack = direct ? 0 : model.EstimateVecToMatPackCost(input, physical);
        const int extra_panel_steps = 16 * (lanes / 16 - 1);
        const double stores =
            16 + (direct && plain
                      ? extra_panel_steps * model.VecToMatAnalyticalCosts().unstaggered_panel_cycles
                      : 0);
        assert(cfg.RequiredSourceLayout() == al::LayoutSpec::RowMajorFlat());
        assert(cfg.local_vec_conversions.size() == (direct ? 0 : 1));
        assert(std::abs(cfg.op_cost_cycles - (transfer + stores + pack)) < 1e-9);
      }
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
      policy.forced_vec_to_mat = {al::VecToMatProtocol::MixedFifo, forced_layout, true};
      al::LayoutWritebackBindings bindings;
      const auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings, policy);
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
  const auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings, policy);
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
  al::LayoutExtractionPolicy policy;
  policy.forced_vec_to_mat = {al::VecToMatProtocol::MixedFifo, al::LayoutSpec::FractalNZRowPlusOne(), true};
  al::LayoutWritebackBindings bindings;
  const auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings, policy);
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

  const auto protocol = aiv_insert ? al::VecToMatProtocol::AivInsert : al::VecToMatProtocol::MixedFifo;
  {
    al::LayoutCostModel model;
    model.SetBackend(*backend);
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
    al::LayoutExtractionPolicy policy;
    policy.forced_vec_to_mat = {protocol, layout, register_producer};
    al::LayoutWritebackBindings bindings;
    const auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings, policy);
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

enum class MxRightTransposeCase {
  Supported,
  TwoReaders,
  ThreeReaders,
  IncompatibleFirstReader,
  IncompatibleLastReader,
  RepeatedWrongArgument,
  EscapingRight,
  NestedRightEscape,
  SubmitRightEscape,
  SharedData,
  Split,
  OtherFp8,
  PartialSource,
  InvalidK,
  ViewGeometryOnly,
  RightLoadFieldBoundary,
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

enum class MxRightMatStage { None, Plain, Pinned, PartiallyPinned, Shared, Interrupted };

// Distinct GM inputs create two sites with identical layout signatures. Force
// the RHS routes independently to test both specialization and deduplication.
void TestMxRightSpecialization(const ir::FunctionPtr& kernel, const al::LayoutCostModel& model) {
  using Route = al::RhsTransposeRoute;
  const auto span = ir::Span::unknown();
  auto body_stmts = ir::As<ir::SeqStmts>(kernel->body_)->stmts_;
  const auto result = ir::As<ir::AssignStmt>(body_stmts.back())->var_;
  const auto result_type = ir::As<ir::TileType>(result->GetType());
  const auto bank = std::make_shared<ir::TensorType>(result_type->shape_, result_type->dtype_, std::nullopt);
  const auto output = std::make_shared<ir::Var>("bank", bank, span);
  auto callee = ir::MutableCopy(kernel);
  callee->params_.push_back(output);
  callee->param_directions_.push_back(ir::ParamDirection::Out);
  const auto zero = ir::MakeIndexConst(0, span);
  const auto offsets = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{zero, zero}, span);
  const auto store = ir::OpRegistry::GetInstance().Create("tile.store", {result, offsets, output}, {}, span);
  // Reuse the same expression at two locations; the second modeled store has a synthetic result.
  body_stmts.push_back(std::make_shared<ir::EvalStmt>(store, span));
  body_stmts.push_back(std::make_shared<ir::EvalStmt>(store, span));
  callee->body_ = std::make_shared<ir::SeqStmts>(std::move(body_stmts), span);
  std::vector<ir::VarPtr> params;
  for (const auto& param : kernel->params_) {
    params.push_back(std::make_shared<ir::Var>(param->name_hint_, param->GetType(), span));
  }
  std::vector<ir::StmtPtr> calls;
  for (const auto* name : {"first", "second"}) {
    std::vector<ir::ExprPtr> args(params.begin(), params.begin() + kernel->params_.size());
    args.push_back(params.emplace_back(std::make_shared<ir::Var>(name, bank, span)));
    auto call = std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>(kernel->name_), args, span);
    calls.push_back(std::make_shared<ir::EvalStmt>(call, span));
  }
  auto directions = kernel->param_directions_;
  directions.insert(directions.end(), 2, ir::ParamDirection::Out);
  const auto entry = std::make_shared<ir::Function>("entry", params, directions, std::vector<ir::TypePtr>{},
                                                    std::make_shared<ir::SeqStmts>(calls, span), span,
                                                    ir::FunctionType::Orchestration);
  const auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{entry, callee}, "mx", span);
  al::LayoutWritebackBindings bindings;
  std::unordered_map<std::string, al::VecToMatWrittenSite> emissions;
  bindings.written_vec_to_mat_sites = &emissions;
  const auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings);
  assert(bindings.rhs_transposes.size() == 2);
  for (auto first : {Route::VecTranspose, Route::MatView}) {
    for (auto second : {Route::VecTranspose, Route::MatView}) {
      auto forced = instance;
      const std::array routes{first, second};
      std::array<std::string, 2> op_ids;
      size_t site = 0;
      for (auto& op : forced.operations) {
        if (!bindings.rhs_transposes.count(op.op_id)) continue;
        op_ids.at(site) = op.op_id;
        const auto route = routes.at(site++);
        const auto match = std::find_if(op.configs.begin(), op.configs.end(),
                                        [&](const auto& cfg) { return cfg.rhs_transpose == route; });
        assert(match != op.configs.end());
        op.configs = {*match};
      }
      assert(site == 2);
      const auto assignment = al::SolveAutoLayout(forced).WritebackAssignment();
      emissions.clear();
      const auto written = al::detail::ApplySolvedLayout(forced, bindings, assignment);
      assert(written->functions_.size() == (first == second ? 2U : 3U));
      const auto body = ir::As<ir::SeqStmts>(written->GetFunction("entry")->body_);
      for (size_t i = 0; i < routes.size(); ++i) {
        const auto invoke = ir::As<ir::Call>(ir::As<ir::EvalStmt>(body->stmts_.at(i))->expr_);
        const auto fn = written->GetFunction(invoke->op_->name_);
        const auto seq = ir::As<ir::SeqStmts>(fn->body_);
        const auto pack = ir::As<ir::Call>(ir::As<ir::AssignStmt>(seq->stmts_.front())->value_);
        assert(pack->args_.front() == fn->params_.front());
        assert(ir::IsOp(pack, routes[i] == Route::MatView ? "tile.move" : "tile.reinterpret_view"));
        size_t stores = 0;
        for (const auto& stmt : seq->stmts_) {
          if (const auto effect = ir::As<ir::EvalStmt>(stmt)) {
            const auto call = ir::As<ir::Call>(effect->expr_);
            assert(ir::IsOp(call, "tile.store") && call->args_[2] == fn->params_.back());
            ++stores;
          }
        }
        assert(stores == 2);
        if (routes[i] == Route::MatView) {
          const auto& emitted = emissions.at(op_ids[i]);
          assert(emitted.mat_move == pack);
          const auto view = ir::As<ir::AssignStmt>(seq->stmts_[1]);
          const auto handoff = ir::As<ir::AssignStmt>(seq->stmts_[2]);
          assert(emitted.transpose_view == view->value_ && emitted.handoff == handoff->value_);
        } else {
          assert(emissions.count(op_ids[i]) == 0);
        }
      }
    }
  }
}

void TestMxRightTranspose(int64_t n, int64_t k, MxRightTransposeCase testcase,
                          MxRightMatStage staging = MxRightMatStage::None) {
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
  const auto dtype = testcase == Case::OtherFp8 ? DataType::FP8E5M2 : DataType::FP8E4M3FN;
  std::optional<ir::TileView> source_view;
  if (testcase == Case::PartialSource) {
    source_view.emplace();
    source_view->valid_shape = {ir::MakeIndexConst(n - 1, span), ir::MakeIndexConst(k, span)};
  }
  const auto payload = tile("payload", n, k, dtype, Memory::Vec, source_view);
  const auto left = tile("left", 32, k, DataType::FP8E4M3FN, Memory::Left);
  const auto sa = tile("sa", 32, k / 32, DataType::FP8E8M0, Memory::LeftScale);
  const auto scale = tile("sb", k / 32, n, DataType::FP8E8M0, Memory::RightScale);
  auto sb = scale;
  if (testcase == Case::PartialSource) {
    auto view = ir::tile_view_semantics::GetEffectiveTileView(*ir::As<ir::TileType>(scale->GetType()));
    view.valid_shape.at(1) = ir::MakeIndexConst(n - 1, span);
    sb = tile("sb", k / 32, n, DataType::FP8E8M0, Memory::RightScale, view);
  }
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
  const auto add_nested = [&](const ir::StmtPtr& stmt) {
    const auto nested = std::make_shared<ir::ControlFlowBody>(std::vector<ir::StmtPtr>{stmt},
                                                              std::vector<ir::ExprPtr>{}, span);
    const auto empty =
        std::make_shared<ir::ControlFlowBody>(std::vector<ir::StmtPtr>{}, std::vector<ir::ExprPtr>{}, span);
    const auto condition = std::make_shared<ir::ConstBool>(true, span);
    body.push_back(std::make_shared<ir::IfStmt>(condition, nested, empty, std::vector<ir::VarPtr>{}, span));
  };
  if (testcase == Case::OpaqueCall || testcase == Case::NestedOpaqueCall) {
    const auto call = std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>("opaque"),
                                                 std::vector<ir::ExprPtr>{}, span);
    const auto eval = std::make_shared<ir::EvalStmt>(call, span);
    if (testcase == Case::NestedOpaqueCall) {
      add_nested(eval);
    } else {
      body.push_back(eval);
    }
  }
  if (testcase == Case::Barrier) {
    body.push_back(std::make_shared<ir::EvalStmt>(registry.Create("system.syncall", {}, span), span));
  }
  using Stage = MxRightMatStage;
  ir::VarPtr mat;
  if (staging != Stage::None) {
    std::vector<std::pair<std::string, std::any>> kwargs{{"target_memory", Memory::Mat}};
    if (staging == Stage::Pinned || staging == Stage::PartiallyPinned) {
      kwargs.emplace_back("blayout", ir::TileLayout::col_major);
    }
    if (staging == Stage::Pinned) kwargs.emplace_back("slayout", ir::TileLayout::row_major);
    mat = bind("explicit_mat", registry.Create("tile.move", {data}, kwargs, span));
    if (staging == Stage::Interrupted) add_independent_work();
  }
  const auto right = bind(
      "right", registry.Create("tile.move", {mat ? mat : data}, {{"target_memory", Memory::Right}}, span));
  if (testcase == Case::InvalidK) {
    try {
      (void)registry.Create("tile.matmul_mx", {left, sa, right, sb}, span);
      assert(false && "Invalid FP8 MX matrix extent must fail type deduction");
    } catch (const pypto::ValueError& error) {
      assert(std::string(error.what()).find("physical K divisible by 64") != std::string::npos);
    }
    return;
  }
  if (testcase == Case::RightLoadFieldOverflow) {
    const auto candidate = std::make_shared<ir::Call>(registry.GetOp("tile.matmul_mx"),
                                                      std::vector<ir::ExprPtr>{left, sa, right, sb}, span);
    assert(backend::CheckMxRightTransposeView(backend::GetAscend950LayoutSpec(),
                                              *ir::As<ir::TileType>(payload->GetType()), DataType::INT8,
                                              *ir::As<ir::TileType>(right->GetType()), *candidate) ==
           backend::RhsTransposeSupport::UnsupportedGeometry);
    try {
      (void)registry.Create("tile.matmul_mx", {left, sa, right, sb}, span);
      assert(false && "The full MX extent must also exceed the valid N limit");
    } catch (const pypto::ValueError& error) {
      assert(std::string(error.what()).find("valid M and N between 1 and 4095") != std::string::npos);
    }
    return;
  }
  const auto mx = registry.Create("tile.matmul_mx", {left, sa, right, sb}, span);
  const auto incompatible_reader = [&]() {
    // Bypass deduction to exercise target rejection of one otherwise indexed RHS use.
    auto other = ir::MutableCopy(mx);
    other->args_[3] = tile("short_scale", k / 32, n - 16, DataType::FP8E8M0, Memory::RightScale);
    return ir::CallPtr(other);
  };
  const bool two_readers = testcase == Case::TwoReaders;
  const bool three_readers = testcase == Case::ThreeReaders;
  const auto other_scale =
      three_readers ? tile("other_scale", k / 32, n, DataType::FP8E8M0, Memory::RightScale) : sb;
  std::vector<ir::CallPtr> readers{mx};
  if (two_readers || three_readers)
    readers.push_back(registry.Create("tile.matmul_mx", {left, sa, right, sb}, span));
  if (three_readers)
    readers.push_back(registry.Create("tile.matmul_mx", {left, sa, right, other_scale}, span));
  if (testcase == Case::IncompatibleFirstReader) bind("bad_first", incompatible_reader());
  for (size_t i = 0; i < readers.size(); ++i) {
    const auto name = "acc" + std::to_string(i);
    bind(name.c_str(), readers[i]);
  }
  if (testcase == Case::IncompatibleLastReader) bind("bad_last", incompatible_reader());
  if (testcase == Case::RepeatedWrongArgument) {
    // The RHS slot is valid, but the same value occurs again in a scale slot.
    auto repeated = ir::MutableCopy(mx);
    repeated->args_[3] = right;
    bind("wrong_argument", repeated);
  }
  if (testcase == Case::EscapingRight) body.push_back(std::make_shared<ir::EvalStmt>(right, span));
  if (testcase == Case::NestedRightEscape) add_nested(std::make_shared<ir::EvalStmt>(right, span));
  if (testcase == Case::SubmitRightEscape) {
    // The placement visitor must count a launch argument without treating it as an MX reader.
    const auto result_type = std::make_shared<ir::TupleType>(
        std::vector<ir::TypePtr>{std::make_shared<ir::ScalarType>(DataType::TASK_ID)});
    const auto submit = std::make_shared<ir::Submit>(std::make_shared<ir::GlobalVar>("escape"),
                                                     std::vector<ir::ExprPtr>{right},
                                                     std::vector<ir::ExprPtr>{}, result_type, span);
    body.push_back(std::make_shared<ir::EvalStmt>(submit, span));
  }
  const auto query = backend::CheckMxRightTransposeView(
      backend::GetAscend950LayoutSpec(), *ir::As<ir::TileType>(payload->GetType()), DataType::INT8,
      *ir::As<ir::TileType>(right->GetType()), *mx);
  if (testcase == Case::ViewGeometryOnly) {
    assert(query == backend::RhsTransposeSupport::UnsupportedGeometry);
  } else if (testcase == Case::PartialSource || testcase == Case::OtherFp8) {
    assert(query == backend::RhsTransposeSupport::UnsupportedPayloadOrLayout);
  } else {
    assert(query == backend::RhsTransposeSupport::Supported);
  }
  if (testcase == Case::RightLoadFieldBoundary) return;
  if (testcase == Case::Supported) {
    assert(backend::CheckMxRightTransposeView(backend::GetAscend950LayoutSpec(),
                                              *ir::As<ir::TileType>(payload->GetType()), DataType::UINT8,
                                              *ir::As<ir::TileType>(right->GetType()), *mx) ==
           backend::RhsTransposeSupport::UnsupportedPayloadOrLayout);
    const auto wrong_scale = tile("short_scale", k / 32, n - 16, DataType::FP8E8M0, Memory::RightScale);
    auto mispaired = ir::MutableCopy(mx);
    mispaired->args_[3] = wrong_scale;
    assert(backend::CheckMxRightTransposeView(backend::GetAscend950LayoutSpec(),
                                              *ir::As<ir::TileType>(payload->GetType()), DataType::INT8,
                                              *ir::As<ir::TileType>(right->GetType()), *mispaired) ==
           backend::RhsTransposeSupport::IncompatibleMxConsumer);
    auto accumulating = ir::MutableCopy(mx);
    accumulating->op_ = registry.GetOp("tile.matmul_mx_acc");
    accumulating->args_.insert(accumulating->args_.begin(),
                               std::make_shared<ir::Var>("previous_acc", mx->GetType(), span));
    assert(backend::CheckMxRightTransposeView(backend::GetAscend950LayoutSpec(),
                                              *ir::As<ir::TileType>(payload->GetType()), DataType::INT8,
                                              *ir::As<ir::TileType>(right->GetType()), *accumulating) ==
           backend::RhsTransposeSupport::IncompatibleMxConsumer);
  }
  if (testcase == Case::SharedData || staging == Stage::Shared) {
    bind("other", registry.Create("tile.move", {staging == Stage::Shared ? mat : data},
                                  {{"target_memory", Memory::Right}}, span));
  }
  std::vector<std::pair<std::string, std::any>> attrs;
  if (testcase == Case::Split) attrs.emplace_back(ir::kAttrSplitAiv, true);
  std::vector<ir::VarPtr> params{payload, left, sa, sb};
  if (three_readers) params.push_back(other_scale);
  const auto kernel = std::make_shared<ir::Function>(
      "kernel", params, std::vector<ir::ParamDirection>(params.size(), ir::ParamDirection::In),
      std::vector<ir::TypePtr>{}, std::make_shared<ir::SeqStmts>(body, span), span, ir::FunctionType::InCore,
      std::nullopt, std::nullopt, std::move(attrs));
  const auto program = std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{kernel}, "mx", span);
  al::LayoutCostModel model;
  const auto target =
      testcase == Case::OtherTarget ? backend::BackendType::Ascend910 : backend::BackendType::Ascend950;
  model.SetBackend(*backend::GetBackendInstance(target));
  al::LayoutWritebackBindings bindings;
  bindings.collect_vec_to_mat_diagnostics = true;
  std::unordered_map<std::string, al::VecToMatWrittenSite> written_sites;
  bindings.written_vec_to_mat_sites = &written_sites;
  auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings);
  const auto rhs_op =
      std::find_if(instance.operations.begin(), instance.operations.end(), [](const auto& op) {
        return std::any_of(op.configs.begin(), op.configs.end(),
                           [](const auto& cfg) { return cfg.rhs_transpose == Route::VecTranspose; });
      });
  const bool eligible =
      (staging == Stage::None || staging == Stage::Plain) &&
      (testcase == Case::Supported || two_readers || three_readers ||
       testcase == Case::IndependentWorkBeforeTranspose || testcase == Case::IndependentWorkAfterTranspose);
  if (!eligible) {
    for (const auto& op : instance.operations)
      for (const auto& cfg : op.configs) assert(cfg.rhs_transpose != Route::MatView);
    if (rhs_op != instance.operations.end()) {
      assert(rhs_op->configs.size() == 1 && rhs_op->configs.front().rhs_transpose == Route::VecTranspose);
    }
    if (testcase == Case::IncompatibleFirstReader || testcase == Case::IncompatibleLastReader) {
      assert(bindings.vec_to_mat_diagnostics.size() == 1);
      assert(bindings.vec_to_mat_diagnostics.front().reason == al::VecToMatRejection::IncompatibleMxConsumer);
    }
    if (testcase == Case::OtherFp8 || testcase == Case::ViewGeometryOnly || testcase == Case::EscapingRight) {
      const auto assignment = al::SolveAutoLayout(instance).WritebackAssignment();
      const auto fallback = al::detail::ApplySolvedLayout(instance, std::move(bindings), assignment);
      const auto seq = ir::As<ir::SeqStmts>(fallback->GetFunction("kernel")->body_);
      assert(seq && std::any_of(seq->stmts_.begin(), seq->stmts_.end(), [](const auto& stmt) {
               const auto assign = ir::As<ir::AssignStmt>(stmt);
               return assign && ir::IsOp(ir::As<ir::Call>(assign->value_), "tile.transpose");
             }));
    }
    return;
  }
  if (two_readers) TestMxRightSpecialization(kernel, model);
  assert(rhs_op != instance.operations.end() && bindings.rhs_transposes.size() == 1);
  auto& op = *rhs_op;
  assert(bindings.rhs_transposes.at(op.op_id).mat == mat);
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
  assert(seq && seq->stmts_.size() == 3 + readers.size() + preserved_work.size());
  for (size_t i = 0; i < preserved_work.size(); ++i) {
    const auto old = ir::As<ir::AssignStmt>(preserved_work[i]);
    const auto keep = ir::As<ir::AssignStmt>(seq->stmts_[i]);
    assert(old && keep && old->var_->name_hint_ == keep->var_->name_hint_);
  }
  const auto call = [&](size_t i) {
    return ir::As<ir::Call>(ir::As<ir::AssignStmt>(seq->stmts_[i + preserved_work.size()])->value_);
  };
  if (mat) {
    const auto mat_assign = ir::As<ir::AssignStmt>(seq->stmts_[preserved_work.size()]);
    assert(mat_assign->var_->name_hint_ == mat->name_hint_);
  }
  const auto& site = written_sites.at(op.op_id);
  assert(site.mat_move == call(0) && site.transpose_view == call(1) && site.handoff == call(2));
  assert(ir::IsOp(call(0), "tile.move") && call(0)->args_[0] == payload);
  assert(ir::As<ir::TileType>(call(0)->GetType())->GetMemorySpace() == Memory::Mat);
  assert(ir::IsOp(call(1), "tile.transpose_view"));
  const auto view_type = ir::As<ir::TileType>(call(1)->GetType());
  assert(ir::IsConstValue(view_type->shape_.at(0), k) && ir::IsConstValue(view_type->shape_.at(1), n));
  assert(al::EffectiveTileLayout(view_type) == al::LayoutSpec::FractalZN());
  assert(ir::IsOp(call(2), "tile.move") &&
         ir::As<ir::TileType>(call(2)->GetType())->GetMemorySpace() == Memory::Right);
  size_t product_count = 0;
  for (const auto& operation : instance.operations) {
    if (operation.op_name != registry.GetOp("tile.matmul_mx")->name_) continue;
    assert(operation.inputs.at(2) == op.output && operation.configs.size() == 1);
    const auto& lhs = instance.values.at(operation.inputs.at(0));
    const auto& output = instance.values.at(operation.output);
    assert(operation.configs.front().op_cost_cycles == model.EstimateMatmulCost(lhs, rhs_output, output));
    ++product_count;
  }
  assert(product_count == readers.size());
  const auto loaded_right = ir::As<ir::AssignStmt>(seq->stmts_[2 + preserved_work.size()])->var_;
  for (size_t i = 0; i < readers.size(); ++i) {
    assert(ir::IsOp(call(3 + i), "tile.matmul_mx"));
    assert(call(3 + i)->args_ == readers[i]->args_ && call(3 + i)->args_.at(2) == loaded_right);
  }

  // Changing only the price must restore the original instructions.
  op.configs[0].op_cost_cycles = 0;
  const auto original = al::SolveAutoLayout(instance).WritebackAssignment();
  assert(original.op_configs.at(op.op_id).rhs_transpose == Route::VecTranspose);
  for (const auto& operation : instance.operations) {
    if (operation.op_name != registry.GetOp("tile.matmul_mx")->name_) continue;
    assert(original.op_configs.at(operation.op_id).op_cost_cycles ==
           assignment.op_configs.at(operation.op_id).op_cost_cycles);
  }
  const auto fallback = al::detail::ApplySolvedLayout(instance, std::move(bindings), original);
  const auto preserved = ir::As<ir::SeqStmts>(fallback->GetFunction("kernel")->body_);
  assert(preserved && preserved->stmts_.size() == body.size());
  if (mat) {
    const auto mat_site =
        std::find_if(preserved->stmts_.begin(), preserved->stmts_.end(), [&](const auto& stmt) {
          const auto assign = ir::As<ir::AssignStmt>(stmt);
          return assign && assign->var_ == mat;
        });
    assert(mat_site != preserved->stmts_.end() && std::next(mat_site) != preserved->stmts_.end());
    const auto mat_assign = ir::As<ir::AssignStmt>(*mat_site);
    const auto right_assign = ir::As<ir::AssignStmt>(*std::next(mat_site));
    assert(ir::As<ir::Call>(mat_assign->value_)->args_ == std::vector<ir::ExprPtr>{data});
    assert(right_assign->var_ == right &&
           ir::As<ir::Call>(right_assign->value_)->args_ == std::vector<ir::ExprPtr>{mat});
  }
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
  } else if (testcase == Case::Supported || two_readers || three_readers) {
    // Additional Cube readers extend the Right lifetime without adding Vec copies.
    const auto original_peak = al::EstimateVecPeaks(instance, original).front();
    const auto view_peak = al::EstimateVecPeaks(instance, assignment).front();
    assert(original_peak == 3 * payload_bytes && view_peak == 2 * payload_bytes);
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
  model.allow_external_output_relayout = true;
  al::LayoutExtractionPolicy policy;
  policy.allow_external_input_relayout = true;
  policy.reselect_internal_layouts = true;
  const auto instance = al::ExtractLayoutInstance(program, model, {}, {}, policy);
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

void TestStandaloneMixedExpansion() {
  assert(ir::PassContext::Current() == nullptr);
  backend::BackendConfig::ResetForTesting();
  const auto program =
      std::make_shared<ir::Program>(std::vector<ir::FunctionPtr>{}, "empty", ir::Span::unknown());
  assert(ir::pass::ExpandMixedKernel()(program));
  backend::BackendConfig::SetBackendType(backend::BackendType::Ascend950);
  assert(ir::pass::ExpandMixedKernel()(program));
  backend::BackendConfig::ResetForTesting();
}

}  // namespace

int main() {
  TestStandaloneMixedExpansion();
  TestHandoffTransferPricing();
  TestFp8MxLeftMoveLayouts();
  for (int64_t n : {32, 64, 96, 128, 160}) TestMxRightTranspose(n, 128, MxRightTransposeCase::Supported);
  TestMxRightTranspose(64, 64, MxRightTransposeCase::Supported);
  TestMxRightTranspose(64, 256, MxRightTransposeCase::Supported);
  TestMxRightTranspose(48, 128, MxRightTransposeCase::ViewGeometryOnly);
  TestMxRightTranspose(64, 96, MxRightTransposeCase::InvalidK);
  TestMxRightTranspose(4064, 64, MxRightTransposeCase::RightLoadFieldBoundary);
  TestMxRightTranspose(4096, 64, MxRightTransposeCase::RightLoadFieldOverflow);
  TestMxRightTranspose(64, 64, MxRightTransposeCase::TwoReaders);
  TestMxRightTranspose(256, 128, MxRightTransposeCase::ThreeReaders);
  TestMxRightTranspose(128, 128, MxRightTransposeCase::IncompatibleFirstReader);
  TestMxRightTranspose(128, 128, MxRightTransposeCase::IncompatibleLastReader);
  TestMxRightTranspose(128, 128, MxRightTransposeCase::RepeatedWrongArgument);
  TestMxRightTranspose(128, 128, MxRightTransposeCase::EscapingRight);
  TestMxRightTranspose(128, 128, MxRightTransposeCase::NestedRightEscape);
  TestMxRightTranspose(128, 128, MxRightTransposeCase::SubmitRightEscape);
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
  using MxCase = MxRightTransposeCase;
  using MatStage = MxRightMatStage;
  TestMxRightTranspose(256, 128, MxCase::ThreeReaders, MatStage::Plain);
  TestMxRightTranspose(128, 128, MxCase::IndependentWorkAfterTranspose, MatStage::Plain);
  TestMxRightTranspose(128, 128, MxCase::OtherTarget, MatStage::Plain);
  TestMxRightTranspose(128, 128, MxCase::PartialSource, MatStage::Plain);
  TestMxRightTranspose(128, 128, MxCase::SourceAliasWrite, MatStage::Plain);
  TestMxRightTranspose(128, 128, MxCase::Barrier, MatStage::Plain);
  for (const auto stage :
       {MatStage::Pinned, MatStage::PartiallyPinned, MatStage::Shared, MatStage::Interrupted}) {
    TestMxRightTranspose(128, 128, MxCase::TwoReaders, stage);
  }
  TestGmMxScaleViewRetainsFlatBacking();
  TestVecFifoUseFacts();
  TestMultiFormalProducerDiscovery();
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
  // ROUND uses the same direct writer price. Its ordinary cast has a separate
  // traversal estimate and wins this unforced configuration.
  const NativeTilePricingCase round_price{64, 105.0, false};
  for (const auto dtype : {DataType::BF16, DataType::FP16}) {
    TestNativeTileRecipeRoutes(NativeTileCase::Cast, round_price, {dtype, 2, 0, "A"});
    TestNativeTileRecipeRoutes(NativeTileCase::Cast, std::nullopt, {dtype, 2, 1, nullptr});
  }
  TestNativeTileRecipeRoutes(NativeTileCase::Cast, std::nullopt, {DataType::BF16, 5, 0, nullptr});
  for (const auto testcase :
       {SharedNativeCase::Shared, SharedNativeCase::FlatReader, SharedNativeCase::AliasValidity,
        SharedNativeCase::SeparateBlock, SharedNativeCase::EffectBoundary, SharedNativeCase::Split}) {
    TestSharedNativeProducer(testcase);
  }
  TestSplitFifoDiscoveryAcrossStatements(SplitFifoIntervening::IndependentScalarAndTile);
  for (const auto form :
       {SplitStoreForm::FoldedOffset, SplitStoreForm::FoldedLoop, SplitStoreForm::OpaqueOffset})
    TestSplitFifoDiscoveryAcrossStatements(SplitFifoIntervening::IndependentScalarAndTile, form);
  TestSplitFifoDiscoveryAcrossStatements(SplitFifoIntervening::IndependentScalarAndTile,
                                         SplitStoreForm::ShortWrite);
  TestSplitFifoDiscoveryAcrossStatements(SplitFifoIntervening::IndependentScalarAndTile,
                                         SplitStoreForm::ExplicitChunk, true);
  TestSplitFifoDiscoveryAcrossStatements(SplitFifoIntervening::ReadFlatAlias);
  TestSplitFifoDiscoveryAcrossStatements(SplitFifoIntervening::ReadAlloc);
  TestSplitFifoDiscoveryAcrossStatements(SplitFifoIntervening::ControlFlowBoundary);
  TestSplitFifoDiscoveryAcrossStatements(SplitFifoIntervening::SyncEffectBoundary);
  TestSplitFifoMultiplePendingProducers();
  TestSingleDirectLayoutKeepsBothRepacks(true);
  TestSingleDirectLayoutKeepsBothRepacks(false);
  TestSingleDirectLayoutKeepsBothRepacks(true, true);
  TestSingleDirectLayoutKeepsBothRepacks(false, true);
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
  for (const auto flags : {FifoFlags::IsolatedCube, FifoFlags::IsolatedVector, FifoFlags::InlineCube,
                           FifoFlags::UnbalancedCube}) {
    TestMixedVecToMatRoute(32, false, ir::MemorySpace::Left, true, FifoSourceUse::SingleReader, flags);
  }
  TestMixedVecToMatRoute(32, false, ir::MemorySpace::Left, false, FifoSourceUse::SingleReader,
                         FifoFlags::IsolatedCube);
  TestMixedVecToMatRoute(32, false, ir::MemorySpace::Left, true, FifoSourceUse::SharedFlat,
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
  return 0;
}
