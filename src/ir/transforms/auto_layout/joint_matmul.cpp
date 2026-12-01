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

#include "src/ir/transforms/auto_layout/joint_matmul.h"

#include <algorithm>
#include <optional>
#include <sstream>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_handler.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/auto_layout/extractor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "src/ir/transforms/loop_invariant_mat_residency.h"

namespace pypto::ir::auto_layout {
namespace {
namespace tile = auto_tile_matmul_l0;

// Diagnostic controls on a single fixed-layout direct region. Discovery and
// replay use the same chooser and emitter as ordinary joint optimization.
constexpr char kCatalog[] = "joint_l0_catalog";
constexpr char kScheduleIndex[] = "joint_l0_schedule_index";

bool IsScheduleSweep(const FunctionPtr& func) {
  return func->GetAttr<bool>(kCatalog, false) || func->HasAttr(kScheduleIndex);
}

// Static in-bounds windows preserve the Mat representation and the GM load
// count for every tiling. The layout extractor owns stride and NZ eligibility.
bool IsMatrixWindow(const VarPtr& tensor, const TileTypePtr& tile_type, const ExprPtr& offsets) {
  const auto type = tensor ? As<TensorType>(tensor->GetType()) : nullptr;
  const auto tuple = As<MakeTuple>(offsets);
  if (!type || !tile_type || !tuple || type->dtype_ != tile_type->dtype_) return false;
  const auto parent = detail::StaticShape(type->shape_);
  const auto dims = detail::StaticShape(tile_type->shape_);
  const auto offset = detail::StaticShape(tuple->elements_);
  if (!parent || !dims || !offset || parent->size() != 2 || dims->size() != 2 || offset->size() != 2 ||
      dims != detail::StaticShape(tile_view_semantics::GetEffectiveTileView(*tile_type).valid_shape))
    return false;
  for (size_t axis = 0; axis < 2; ++axis) {
    if ((*dims)[axis] <= 0 || (*offset)[axis] < 0 || (*parent)[axis] < (*dims)[axis] ||
        (*offset)[axis] > (*parent)[axis] - (*dims)[axis])
      return false;
  }
  return true;
}

bool IsPrivateLoad(const AssignStmtPtr& stmt, const FunctionPtr& func) {
  const auto call = stmt ? As<Call>(stmt->value_) : nullptr;
  if (!call || !IsOp(call, "tile.load") || call->args_.size() != 4) return false;
  const auto src = AsVarLike(call->args_[0]);
  const auto tt = As<TileType>(stmt->var_->GetType());
  if (!IsMatrixWindow(src, tt, call->args_[1]) || tt->GetMemorySpace() != MemorySpace::Mat ||
      EffectiveTileLayout(tt) != LayoutSpec::FractalNZ() || GetTypeMemRef(tt) ||
      std::find(func->params_.begin(), func->params_.end(), src) == func->params_.end())
    return false;
  const auto dims = *detail::StaticShape(tt->shape_);
  return tile::IsStatic2DTuple(call->args_[2], dims[0], dims[1]) &&
         tile::IsStatic2DTuple(call->args_[3], dims[0], dims[1]);
}

// Prove the output has just one direct consumer and both full Mat loads have
// already executed. Other shapes of IR retain AutoTile's ordinary rewrite.
std::map<TensorLayout, tile::MatmulTiling> PlanRegion(const FunctionPtr& f, const LayoutCostModel& model) {
  if (!IsInCoreType(f->func_type_) || f->ir_stage_ == FunctionIRStage::Buffer ||
      f->requires_runtime_binding_ || f->HasAttr(kAttrExternalSource))
    return {};
  const auto seq = As<SeqStmts>(f->body_);
  if (!seq || seq->stmts_.size() != 5) return {};
  const auto first = As<AssignStmt>(seq->stmts_[0]);
  const auto second = As<AssignStmt>(seq->stmts_[1]);
  const auto mm = As<AssignStmt>(seq->stmts_[2]);
  const auto store = As<AssignStmt>(seq->stmts_[3]);
  const auto ret = As<ReturnStmt>(seq->stmts_[4]);
  if (!IsPrivateLoad(first, f) || !IsPrivateLoad(second, f) || !mm || !store || !ret ||
      ret->value_.size() != 1 || ret->value_[0] != store->var_)
    return {};
  const auto call = As<Call>(mm->value_);
  const auto write = As<Call>(store->value_);
  if (!call || !IsOp(call, "tile.matmul") || call->args_.size() != 2 ||
      !((call->args_[0] == first->var_ && call->args_[1] == second->var_) ||
        (call->args_[0] == second->var_ && call->args_[1] == first->var_)) ||
      !write || !IsOp(write, "tile.store") || (write->args_.size() != 3 && write->args_.size() != 4) ||
      write->args_[0] != mm->var_)
    return {};
  const auto target = AsVarLike(write->args_[2]);
  const auto acc = As<TileType>(mm->var_->GetType());
  if (!IsMatrixWindow(target, acc, write->args_[1]) || acc->GetMemorySpace() != MemorySpace::Acc ||
      GetTypeMemRef(acc) || std::find(f->params_.begin(), f->params_.end(), target) == f->params_.end())
    return {};
  const auto dims = *detail::StaticShape(acc->shape_);
  if (write->args_.size() == 4 && !tile::IsStatic2DTuple(write->args_[3], dims[0], dims[1])) return {};
  const auto output_type = As<TensorType>(target->GetType());
  const auto declared = detail::TensorTypeLayout(output_type);
  const auto parent = *detail::StaticShape(output_type->shape_);
  const auto offsets = *detail::StaticShape(As<MakeTuple>(write->args_[1])->elements_);

  std::map<TensorLayout, tile::MatmulTiling> plans;
  for (auto layout : {TensorLayout::ND, TensorLayout::NZ}) {
    const bool nz = layout == TensorLayout::NZ;
    if (nz && (acc->dtype_ != DataType::FP32 || dims[0] % 16 || dims[1] % 16 || dims[0] != parent[0] ||
               offsets[1] % 8))
      continue;
    std::vector<Diagnostic> hints;
    utils::L0ScheduleExploration exploration;
    const bool sweep = IsScheduleSweep(f);
    if (sweep && layout != declared) continue;
    if (f->HasAttr(kScheduleIndex)) {
      exploration.index = f->GetAttr<int>(kScheduleIndex);
      CHECK(exploration.index >= 0) << "Invalid joint L0 schedule index";
    }
    auto candidate = tile::AnalyzeMatmul(
        mm, hints, false, std::nullopt, nullptr, true, false, nullptr, nz ? dims[0] : 0, nullptr,
        tile::MatmulPlanQuery::kCandidate,
        nz ? model.fixpipe_acc_to_nz_bytes_per_cycle : model.fixpipe_acc_to_nd_bytes_per_cycle,
        sweep ? &exploration : nullptr);
    if (sweep && exploration.index == -1 && candidate) {
      std::ostringstream catalog;
      catalog << "Direct L0 candidates for " << f->name_ << ":";
      for (const auto& s : exploration.catalog) {
        catalog << " " << s.m << "," << s.n << "," << s.k << "," << static_cast<int>(s.stationarity) << ","
                << s.double_buffer_c << "," << s.cycles;
      }
      EmitDiagnostics({Diagnostic(DiagnosticSeverity::PerfHint, "JointAutoLayout", 0, "PH-AL-004",
                                  catalog.str(), f->span_)},
                      "JointAutoLayout");
    }
    if (candidate) plans.emplace(layout, std::move(*candidate));
  }
  if (!plans.count(declared)) plans.clear();
  return plans;
}
}  // namespace

ProgramPtr JointMatmulPlans::Prepare(const ProgramPtr& program, const LayoutCostModel& model,
                                     bool plan_direct) {
  auto prepared = MutableCopy(program);
  std::vector<Diagnostic> hints;
  // The joint catalog currently compares direct ND and NZ accumulator stores.
  const auto* target = model.GetBackend();
  const bool supported = plan_direct && target && target->GetHandler()->GetAccToNzGmStoreMaxCols() > 0;
  for (auto& [_, func] : prepared->functions_) {
    if (supported) {
      auto alternatives = PlanRegion(func, model);
      if (!alternatives.empty()) {
        regions_.emplace(func->name_, std::move(alternatives));
        continue;
      }
    }
    CHECK(!IsScheduleSweep(func)) << "L0 schedule sweep requires a supported direct matmul region in "
                                  << func->name_;
    func = pass::CanonicalizeFunctionTileSlices(tile::TileOrdinaryFunction(func, hints));
  }
  if (!hints.empty()) EmitDiagnostics(hints, "AutoTileMatmulL0");
  auto placed = MutableCopy<Program>(prepared);
  for (auto& [_, func] : placed->functions_) {
    if ((IsInCoreType(func->func_type_) || func->func_type_ == FunctionType::VF) &&
        !regions_.count(func->name_)) {
      func = InferFunctionTileMemory(func, prepared);
    }
  }
  return loop_invariant_mat_residency::Apply(placed);
}

void JointMatmulPlans::ConfigureSite(const FunctionPtr& func, const std::string& prefix, size_t begin,
                                     LayoutProblemInstance& instance) {
  const auto region = regions_.find(func->name_);
  if (region == regions_.end()) return;
  auto& ops = instance.operations;
  INTERNAL_CHECK(ops.size() == begin + 4) << "Incomplete direct matmul region in " << func->name_;
  auto& mm = ops[begin + 2];
  auto& store = ops[begin + 3];
  INTERNAL_CHECK(mm.configs.size() == 1 && mm.inputs.size() == 2 && store.inputs.at(0) == mm.output)
      << "Inconsistent direct matmul inputs in " << func->name_;
  // GM load factors retain their invocation counts and cache/reuse accounting.
  // The store's destination selects the entire local schedule; charging another
  // MAD or FIXPIPE factor here would count the same work twice.
  mm.configs[0].input_layouts = {instance.FindValue(mm.inputs[0])->current_layout,
                                 instance.FindValue(mm.inputs[1])->current_layout};
  mm.configs[0].op_cost_cycles = 0;
  const bool additional = store.inputs.size() == 2;
  auto& configs = store.configs;
  configs.erase(std::remove_if(configs.begin(), configs.end(),
                               [&](OperatorConfig& cfg) {
                                 const auto layout = additional ? cfg.input_layouts[1] : cfg.output_layout;
                                 const auto plan = region->second.find(layout.tensor_layout);
                                 if (plan == region->second.end()) return true;
                                 cfg.op_cost_cycles = static_cast<double>(plan->second.estimated_cost_cycles);
                                 return false;
                               }),
                configs.end());
  INTERNAL_CHECK(!configs.empty()) << "No declared direct store plan in " << func->name_;
  const bool lhs_first = ops[begin].output == mm.inputs[0];
  sites_.emplace(prefix, Site{&region->second, ops[begin + (lhs_first ? 0 : 1)].op_id,
                              ops[begin + (lhs_first ? 1 : 0)].op_id, store.op_id, additional});
}

FunctionPtr JointMatmulPlans::Emit(const FunctionPtr& func, const std::string& prefix,
                                   const std::unordered_map<std::string, OperatorConfig>& choices,
                                   const ProgramPtr& program) const {
  const auto it = sites_.find(prefix);
  if (it == sites_.end()) return func;
  const auto& site = it->second;
  const auto& cfg = choices.at(site.store);
  const auto output = (site.additional_store ? cfg.input_layouts[1] : cfg.output_layout).tensor_layout;
  const auto& plan = site.alternatives->at(output);
  const auto& lhs = choices.at(site.lhs_load);
  const auto& rhs = choices.at(site.rhs_load);
  // Report the same three factors that the solver scored, per invocation before
  // reuse discounts. This also handles a kernel that loads B before A.
  std::ostringstream schedule;
  schedule.precision(12);
  schedule << "Selected direct matmul in " << func->name_ << " with " << TensorLayoutToString(output)
           << " output, L0 (m,n,k)=(" << plan.m << "," << plan.n << "," << plan.k << "), "
           << plan.estimated_cost_cycles << " modeled local cycles"
           << " A=" << lhs.input_layouts.at(0).ShortName() << " B=" << rhs.input_layouts.at(0).ShortName()
           << " load_a_cycles=" << lhs.op_cost_cycles << " load_b_cycles=" << rhs.op_cost_cycles
           << " stationarity=" << static_cast<int>(plan.stationarity) << " dbC=" << plan.double_buffer_c
           << " holds_a=" << plan.os_holds_a << " mat_to_l0_cycles=" << plan.phases.mat_to_l0
           << " cube_cycles=" << plan.phases.cube << " drain_cycles=" << plan.phases.drain;
  EmitDiagnostics({Diagnostic(DiagnosticSeverity::PerfHint, "JointAutoLayout", 0, "PH-AL-003", schedule.str(),
                              func->span_)},
                  "JointAutoLayout");
  auto emitted = tile::EmitDirectPlan(func, plan, output);
  return InferFunctionTileMemory(emitted, program);
}
}  // namespace pypto::ir::auto_layout
