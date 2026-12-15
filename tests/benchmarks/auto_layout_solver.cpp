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

// Benchmark the native solvers on a pre-layout Program exported by export_auto_layout_input.py.
// The extraction, IR writeback, warmup and serialization are outside the timed region.
// Standalone CMake builds configured with BUILD_TESTING=ON expose this target.
// source .claude/skills/testing/load-env.sh
// cmake --build build --target auto_layout_solver --parallel "$PYPTO_BUILD_JOBS"
// build/tests/ut/cpp/auto_layout_solver <pre-layout-program.msgpack>
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "pypto/backend/ascend/ascend_layout_spec.h"
#include "pypto/backend/ascend/vec_to_mat_boundary.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/backend/common/vec_to_mat_handoff.h"
#include "pypto/core/error.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/serialization/deserializer.h"
#include "pypto/ir/serialization/serializer.h"
#include "pypto/ir/transforms/auto_layout/extractor.h"
#include "pypto/ir/transforms/auto_layout/solver.h"
#include "pypto/ir/transforms/auto_layout/writer.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "src/ir/transforms/auto_layout/nz_register_producer.h"
#include "src/ir/transforms/utils/vec_fifo_source_facts.h"

namespace al = pypto::ir::auto_layout;

namespace {

namespace ir = pypto::ir;
using pypto::backend::VecToMatProtocol;

struct OperationCostProbeOptions {
  al::LayoutCostModel model;
  std::string output;
  bool dump = false;

  bool Consume(int argc, char** argv, int& index) {
    const std::string_view flag(argv[index]);
    if (flag == "--shadow-operation-costs" || flag == "--dump-operation-costs") {
      model.record_operation_costs = true;
      dump |= flag == "--dump-operation-costs";
    } else if (flag == "--apply-comparable-operation-costs") {
      model.record_operation_costs = true;
    } else if (flag == "--write-priced-ir") {
      if (++index == argc) throw pypto::ValueError("--write-priced-ir requires an output path");
      output = argv[index];
    } else {
      return false;
    }
    return true;
  }
};

void PrintOperationCostOperands(const std::vector<pypto::backend::OperationCostOperand>& operands) {
  auto print_dims = [](const std::optional<std::vector<int64_t>>& dims) {
    if (!dims) {
      std::cout << '?';
      return;
    }
    for (size_t i = 0; i < dims->size(); ++i) {
      if (i) std::cout << 'x';
      std::cout << (*dims)[i];
    }
  };
  for (size_t i = 0; i < operands.size(); ++i) {
    if (i) std::cout << ';';
    const auto& operand = operands[i];
    std::cout << operand.dtype.ToString() << '/';
    if (operand.space) std::cout << static_cast<int>(*operand.space);
    std::cout << '/' << static_cast<int>(operand.blayout) << '/' << static_cast<int>(operand.slayout) << '/'
              << operand.fractal << '/' << static_cast<int>(operand.compact) << '/'
              << static_cast<int>(operand.pad) << '/';
    print_dims(operand.logical_extents);
    std::cout << '/';
    print_dims(operand.physical_extents);
    std::cout << '/';
    print_dims(operand.valid_extents);
    std::cout << '/';
    print_dims(operand.strides_in_elements);
    std::cout << '/';
    if (operand.offset_in_elements) std::cout << *operand.offset_in_elements;
  }
}

void PrintOperationCostDiagnostics(const al::LayoutProblemInstance& instance) {
  std::cout
      << "arch\tkey\tconfig\tsource_layout\tdestination_layout\toperand\towner\topcode\trecipe"
         "\tinputs\toutputs\tbroadcast_axis\trounding\tsaturation\trow_loop\tsplit_fifo\tinvocations"
         "\tproducer_invocations\tlegacy_scope\tlegacy_cycles\tlegacy_issue_cycles"
         "\tattempt\tsource\tscope\tprofile\trevision\tcomparison_basis"
         "\tshadow_cycles\tshadow_issue_cycles\tactive_cycles"
         "\trepack_scope\tstore_cycles\ttransfer_cycles\trepack_cycles\tbaseline_cycles\tpost_move_cycles"
         "\tproducer_cycles\n";
  auto print_optional = [](const auto& value) {
    if (value) std::cout << *value;
    std::cout << '\t';
  };
  auto print_enum = [&](const auto& value) {
    if (value) std::cout << static_cast<int>(*value);
    std::cout << '\t';
  };
  for (const auto& record : instance.operation_cost_diagnostics) {
    const auto& query = record.query;
    std::cout << query.target_arch << '\t' << record.key << '\t';
    print_optional(record.config_index);
    if (record.conversion) {
      std::cout << record.conversion->first.ShortName() << '\t' << record.conversion->second.ShortName();
    } else {
      std::cout << '\t';
    }
    std::cout << '\t';
    print_optional(record.operand);
    std::cout << pypto::backend::OperationCostOwnerName(query.owner) << '\t' << query.opcode << '\t'
              << static_cast<int>(query.recipe) << '\t';
    PrintOperationCostOperands(query.inputs);
    std::cout << '\t';
    PrintOperationCostOperands(query.outputs);
    std::cout << '\t';
    print_enum(query.broadcast_axis);
    print_enum(query.rounding);
    print_enum(query.saturation);
    print_optional(query.row_loop);
    print_optional(query.split_fifo);
    print_optional(query.invocations);
    print_optional(query.producer_invocations);
    std::cout << std::setprecision(17) << static_cast<int>(record.legacy_scope) << '\t'
              << record.legacy_cycles << '\t' << record.legacy_issue_cycles << '\t'
              << pypto::backend::OperationCostMissName(record.attempt.miss) << '\t';
    const auto& estimate = record.attempt.estimate;
    if (estimate) {
      std::cout << static_cast<int>(estimate->evidence.source) << '\t'
                << static_cast<int>(estimate->evidence.scope) << '\t' << estimate->evidence.profile << '\t'
                << estimate->evidence.revision << '\t' << estimate->evidence.comparison_basis << '\t'
                << estimate->cycles << '\t';
      print_optional(estimate->issue_cycles);
    } else {
      std::cout << "\t\t\t\t\t\t\t";
    }
    std::cout << record.active_cycles;
    if (record.vec_to_mat_cost) {
      const auto& cost = *record.vec_to_mat_cost;
      using Repack = al::VecToMatCost::Repack;
      const auto scope = cost.repack == Repack::Shared    ? "shared"
                         : cost.repack == Repack::Private ? "private"
                                                          : "none";
      std::cout << '\t' << scope << '\t' << cost.store_cycles << '\t' << cost.transfer_cycles << '\t'
                << cost.repack_cycles << "\t0\t" << cost.post_move_cycles << "\t0";
    } else {
      std::cout << "\t\t\t\t\t\t\t";
    }
    std::cout << '\n';
  }
}

class CheckForcedHandoffs : public ir::IRVisitor {
 public:
  CheckForcedHandoffs(VecToMatProtocol protocol, const al::LayoutSpec& source_layout)
      : insert_(protocol == VecToMatProtocol::AivInsert), source_layout_(source_layout) {}

  void Check(const ir::ProgramPtr& program, bool before_writeback = false) {
    count_ = 0;
    observed_split_sites_ = 0;
    before_writeback_ = before_writeback;
    if (!insert_ && before_writeback_) {
      const auto slots = ir::FindSplitFifoSlots(program);
      al::FindNzRegisterProducers(program, pypto::backend::GetAscend950LayoutSpec(), slots, &split_sites_);
      for (const auto& [_, function] : program->functions_) {
        if (function->func_type_ != ir::FunctionType::AIV) continue;
        ir::VecFifoSourceFacts facts;
        facts.Analyze(function->body_);
        for (const auto* push : facts.FullDenseSources()) {
          const auto slot = slots.find(push);
          if (slot != slots.end()) split_sites_.emplace(*slot);
        }
      }
    }
    for (const auto& [_, function] : program->functions_) {
      authored_only_ = !insert_ && function->func_type_ == ir::FunctionType::AIV;
      if (authored_only_ ||
          function->func_type_ == (insert_ ? ir::FunctionType::AIV : ir::FunctionType::InCore)) {
        VisitStmt(function->body_);
      }
    }
    if (!before_writeback_ && observed_split_sites_ != split_sites_.size())
      throw pypto::ValueError("A forced authored FIFO site was lost during writeback");
    if (count_ == 0)
      throw pypto::ValueError("Input contains no Vec-to-Mat handoff for the requested protocol");
  }

 private:
  void VisitExpr_(const ir::CallPtr& call) override {
    if (!insert_ && ir::IsOp(call, "tile.tpush_to_aic") &&
        (before_writeback_ ? split_sites_.count(call.get()) != 0
                           : call->GetAttr<bool>(pypto::backend::kVecToMatSourceSelectedAttr))) {
      ++count_;
      ++observed_split_sites_;
      if (!before_writeback_ &&
          al::EffectiveTileLayout(ir::As<ir::TileType>(call->args_[0]->GetType())) != source_layout_)
        throw pypto::ValueError("Forced layout did not reach the authored FIFO");
    }
    if (!insert_ && !authored_only_ && ir::IsOp(call, "tile.aic_gather")) {
      ++count_;
      if (!before_writeback_ &&
          (!call->GetAttr<bool>(pypto::backend::kVecToMatSourceSelectedAttr) ||
           al::EffectiveTileLayout(ir::As<ir::TileType>(call->args_.at(0)->GetType())) != source_layout_)) {
        throw pypto::ValueError("Forced Vec-to-Mat layout is unavailable for a split gather");
      }
    }
    if (!authored_only_ && ir::IsOp(call, insert_ ? "tile.assemble" : "tile.move")) {
      const auto source = ir::As<ir::TileType>(call->args_.at(insert_ ? 1 : 0)->GetType());
      const auto target = ir::As<ir::TileType>(call->GetType());
      const auto offsets = insert_ ? ir::As<ir::MakeTuple>(call->args_.at(2)) : nullptr;
      if ((!insert_ || offsets) && pypto::backend::ResolveVecToMatBoundary(
                                       pypto::backend::GetAscend950LayoutSpec(), source, target, offsets)) {
        ++count_;
        const bool marked = call->GetAttr<bool>(pypto::backend::kVecToMatSourceSelectedAttr);
        if (before_writeback_ && marked) {
          throw pypto::ValueError("Input must precede AutoLayout Vec-to-Mat route selection");
        }
        if (!before_writeback_ && (!marked || al::EffectiveTileLayout(source) != source_layout_)) {
          throw pypto::ValueError("Forced Vec-to-Mat layout is unavailable for a handoff in this program");
        }
      }
    }
    IRVisitor::VisitExpr_(call);
  }

  ir::SplitFifoSlots split_sites_;
  size_t observed_split_sites_ = 0;
  bool authored_only_ = false;
  bool insert_;
  bool before_writeback_ = false;
  al::LayoutSpec source_layout_;
  size_t count_ = 0;
};

int ForceVecToMat(int argc, char** argv) {
  if (argc != 6) {
    std::cerr << "Usage: auto_layout_solver force-vec-to-mat <input.msgpack> <output.msgpack> "
                 "<aiv-insert|mixed-fifo> <direct|plain|row-plus-one|register-nz|register-row-plus-one>\n";
    return 2;
  }
  try {
    const std::string protocol_name = argv[4];
    if (protocol_name != "aiv-insert" && protocol_name != "mixed-fifo") {
      throw pypto::ValueError("Unknown Vec-to-Mat protocol: " + protocol_name);
    }
    const auto protocol =
        protocol_name == "aiv-insert" ? VecToMatProtocol::AivInsert : VecToMatProtocol::MixedFifo;
    const std::string route = argv[5];
    al::LayoutSpec layout;
    if (route == "direct") {
      layout = al::LayoutSpec::RowMajorFlat();
    } else if (route == "plain" || route == "register-nz") {
      layout = al::LayoutSpec::FractalNZ();
    } else if (route == "row-plus-one" || route == "register-row-plus-one") {
      layout = al::LayoutSpec::FractalNZRowPlusOne();
    } else {
      throw pypto::ValueError("Unknown Vec-to-Mat route: " + route);
    }
    const auto program =
        std::dynamic_pointer_cast<const ir::Program>(ir::serialization::DeserializeFromFile(argv[2]));
    if (!program) throw pypto::ValueError("Expected serialized Program");
    CheckForcedHandoffs checks(protocol, layout);
    checks.Check(program, /*before_writeback=*/true);
    pypto::backend::BackendConfig::SetBackendType(pypto::backend::BackendType::Ascend950);
    al::LayoutCostModel model;
    model.vec_to_mat_force = {protocol, layout, route == "register-nz" || route == "register-row-plus-one"};
    al::LayoutWritebackBindings bindings;
    const auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings);
    const auto result = al::SolveAutoLayout(instance);
    const auto rewritten =
        al::detail::ApplySolvedLayout(instance, std::move(bindings), result.WritebackAssignment());
    checks.Check(rewritten);
    ir::serialization::SerializeToFile(rewritten, argv[3]);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 2;
  }
}

constexpr std::array<std::string_view, 5> kVecToMatRoutes = {"direct", "plain", "row-plus-one", "register-nz",
                                                             "register-row-plus-one"};

std::string_view VecToMatRoute(const al::OperatorConfig& config) {
  if (config.rhs_transpose == al::RhsTransposeRoute::VecTranspose) return "vec-transpose";
  if (config.rhs_transpose == al::RhsTransposeRoute::MatView) return "mat-view";
  if (!config.vec_to_mat_source) return "backend";
  if (config.vec_to_mat_register_producer)
    return config.register_padding_begin ? "register-row-plus-one" : "register-nz";
  const auto physical = config.ExecutionInputLayout(*config.vec_to_mat_source);
  const bool private_copy = physical != config.input_layouts[*config.vec_to_mat_source];
  if (physical == al::LayoutSpec::RowMajorFlat()) return "direct";
  if (physical == al::LayoutSpec::FractalNZ()) return private_copy ? "plain-private" : "plain";
  if (physical == al::LayoutSpec::FractalNZRowPlusOne())
    return private_copy ? "row-plus-one-private" : "row-plus-one";
  throw pypto::ValueError("Unknown physical Vec-to-Mat layout at '" + config.op_id + "'");
}

bool MatchesVecToMatRoute(std::string_view requested, const al::OperatorConfig& config) {
  const auto route = VecToMatRoute(config);
  return requested == route || (requested == "plain" && route == "plain-private") ||
         (requested == "row-plus-one" && route == "row-plus-one-private");
}

const al::ValueNode* FindVecToMatSource(const al::LayoutProblemInstance& instance,
                                        const al::OperationNode& op) {
  if (op.inputs.empty()) return nullptr;
  const auto config = std::find_if(op.configs.begin(), op.configs.end(),
                                   [](const auto& candidate) { return candidate.vec_to_mat_source; });
  if (config != op.configs.end()) return instance.FindValue(op.inputs.at(*config->vec_to_mat_source));
  const bool insert = op.op_name == "tile.assemble";
  if ((insert && op.inputs.size() < 2) ||
      !(insert || op.op_name == "tile.move" || op.op_name == "tile.aic_gather"))
    return nullptr;
  const auto* source = instance.FindValue(op.inputs[insert ? 1 : 0]);
  const auto* target = instance.FindValue(op.output);
  using ir::MemorySpace;
  return source && target && source->memory_space == MemorySpace::Vec &&
                 (target->memory_space == MemorySpace::Mat || target->memory_space == MemorySpace::Left ||
                  target->memory_space == MemorySpace::Right)
             ? source
             : nullptr;
}

using SiteConfigs = std::unordered_map<std::string, std::vector<al::OperatorConfig>>;

al::LayoutSolverResult SolveHandoffAlternative(const al::LayoutProblemInstance& instance,
                                               const al::OperationNode& op,
                                               const al::OperatorConfig& config) {
  auto trial = instance;
  trial.operations.at(&op - instance.operations.data()).configs = {config};
  al::LayoutSolverConfig options;
  options.collect_treewidth_stats = false;
  return al::SolveAutoLayout(trial, std::nullopt, options);
}

bool HasPrivateFifoPack(const al::OperatorConfig& config) {
  return config.vec_to_mat_source && config.ExecutionInputLayout(*config.vec_to_mat_source) !=
                                         config.input_layouts[*config.vec_to_mat_source];
}

al::LayoutSpec FifoExecutionLayout(const al::OperatorConfig& config) {
  if (!config.vec_to_mat_register_producer) return config.ExecutionInputLayout(*config.vec_to_mat_source);
  return config.register_padding_begin ? al::LayoutSpec::FractalNZRowPlusOne() : al::LayoutSpec::FractalNZ();
}

double OwnedHandoffStores(const al::LayoutProblemInstance& instance,
                          const al::LayoutWritebackBindings& bindings, const al::ValueNode& source,
                          const al::OperatorConfig& config) {
  const auto plan = bindings.nz_register_producers.find(config.op_id);
  if (source.has_native_fifo_writer || plan == bindings.nz_register_producers.end()) return 0;
  const auto layout =
      config.vec_to_mat_register_producer ? FifoExecutionLayout(config) : source.current_layout;
  return al::EstimateOutlinedVecToMatStores(instance.cost_model, *plan->second, source, layout);
}

constexpr std::string_view kFifoComponentColumns =
    "\tproducer_config\tproducer_cycles\tcopy_ownership\tcopy_cycles\ttransfer_cycles\tassignment_cycles"
    "\tlocal_store_cycles";
constexpr std::string_view kEmptyFifoComponentFields = "\t\t\t\t\t\t\t";

void PrintFifoComponents(const al::LayoutProblemInstance& instance, const al::ValueNode& source,
                         const al::OperationNode& op, const al::OperatorConfig& config,
                         const al::LayoutSolverResult& solved, const al::LayoutWritebackBindings& bindings,
                         const al::CustomConversionCostMap* pack_prices = nullptr) {
  if (!config.vec_to_mat_source || !solved.writeback_issues.empty()) {
    std::cout << kEmptyFifoComponentFields;
    return;
  }
  const auto& assignment = solved.Assignment();
  const auto writer = source.producer_op_id ? assignment.op_configs.find(*source.producer_op_id)
                                            : assignment.op_configs.end();
  const auto physical = FifoExecutionLayout(config);
  const bool private_copy = HasPrivateFifoPack(config);
  const bool shared_copy = config.HasSharedVecToMatPack();
  double copy_cycles = 0;
  if (private_copy) {
    copy_cycles = instance.cost_model.EstimateVecAdapterCost(source, physical);
    if (pack_prices) {
      if (const auto value = pack_prices->find(source.name); value != pack_prices->end()) {
        const auto backing = config.input_layouts.at(*config.vec_to_mat_source);
        if (const auto price = value->second.find({backing, physical}); price != value->second.end()) {
          copy_cycles = price->second;
        }
      }
    }
  } else if (shared_copy) {
    copy_cycles = instance.EstimateConversionCost(source, *config.RequiredSourceLayout(), physical);
  }
  const double stores = OwnedHandoffStores(instance, bindings, source, config);
  const double transfer = config.op_cost_cycles - (private_copy ? copy_cycles : 0) - stores;
  std::cout << '\t';
  if (writer != assignment.op_configs.end())
    std::cout << writer->second.output_layout.ShortName() << '\t' << writer->second.op_cost_cycles;
  else
    std::cout << "local\t";
  std::cout << '\t'
            << (private_copy  ? "private"
                : shared_copy ? "shared"
                              : "none")
            << '\t' << copy_cycles << '\t' << transfer << '\t';
  if (assignment.op_configs.at(op.op_id) == config) std::cout << solved.TotalCostCycles();
  std::cout << '\t' << stores;
}

void PrintVecToMatSites(const al::LayoutProblemInstance& instance, const al::LayoutSolverResult& solved,
                        const al::LayoutAssignment& ordinary, const SiteConfigs& before_filter,
                        const al::LayoutWritebackBindings& bindings,
                        const al::CustomConversionCostMap& pack_prices) {
  const auto& assignment = solved.Assignment();
  std::cout << "op_id\top_name\tsource\ttarget\troute\tselected\tordinary_selected\tproducer\tpitch\tcycles_"
               "per_invocation"
               "\tpricing\tdetail\tprice_basis\ttie_preference"
            << kFifoComponentColumns << '\n';
  for (const auto& op : instance.operations) {
    const auto* source = FindVecToMatSource(instance, op);
    if (!source) continue;
    const auto& selected = assignment.op_configs.at(op.op_id);
    const auto& original = ordinary.op_configs.at(op.op_id);
    const auto unfiltered = before_filter.find(op.op_id);
    const auto& configs = unfiltered == before_filter.end() ? op.configs : unfiltered->second;
    const auto& target = instance.values.at(op.output);
    const bool unsplit_gather = op.op_name == "tile.aic_gather" && source->shape == target.shape;
    const auto describe = [](const al::ValueNode& value) {
      std::string shape;
      for (const auto dim : value.shape) {
        if (!shape.empty()) shape += 'x';
        shape += std::to_string(dim);
      }
      return shape;
    };
    const auto print_site = [&]() {
      std::cout << op.op_id << '\t' << op.op_name << '\t' << describe(*source) << '\t' << describe(target)
                << '\t';
    };
    for (const auto& config : configs) {
      const auto route = VecToMatRoute(config);
      // The fallback can have generic layout alternatives. Report only the
      // active fallback, alongside the native routes that can be requested.
      if (route == "backend" && config != selected && config != original) continue;
      const bool padded =
          route == "row-plus-one" || route == "register-row-plus-one" || route == "row-plus-one-private";
      const bool nz = config.vec_to_mat_source && route != "direct";
      std::string_view producer = "existing";
      if (config.vec_to_mat_register_producer) {
        producer = "register";
      } else if (!config.vec_to_mat_source) {
        producer = "backend";
      } else if (nz && config.ExecutionInputLayout(*config.vec_to_mat_source) != source->current_layout) {
        producer = "repack";
      }
      const bool filtered = unfiltered != before_filter.end() &&
                            std::find(op.configs.begin(), op.configs.end(), config) == op.configs.end();
      print_site();
      std::cout << route << '\t' << (config == selected ? "yes" : "no") << '\t'
                << (route == VecToMatRoute(original) ? "yes" : "no") << '\t' << producer << '\t';
      if (nz) std::cout << source->shape.front() + static_cast<int>(padded);
      std::cout << '\t' << std::setprecision(10) << config.op_cost_cycles << "\tbackend-estimate\t"
                << config.notes;
      if (filtered) std::cout << " (excluded by probe request)";
      std::cout << "\tbackend-estimate\t";
      if (config != selected && config.vec_to_mat_source) {
        const auto forced = SolveHandoffAlternative(instance, op, config);
        PrintFifoComponents(instance, *source, op, config, forced, bindings, &pack_prices);
      } else {
        PrintFifoComponents(instance, *source, op, config, solved, bindings, &pack_prices);
      }
      std::cout << '\n';
    }
    for (const auto route : kVecToMatRoutes) {
      if (std::any_of(configs.begin(), configs.end(),
                      [&](const auto& config) { return MatchesVecToMatRoute(route, config); }))
        continue;
      print_site();
      std::cout << route << "\tno\tno\t\t\t\tunavailable\t"
                << (unsplit_gather ? "Unsplit gather uses the backend transport"
                                   : "No solver configuration for this route at the site")
                << "\t\t" << kEmptyFifoComponentFields << '\n';
    }
  }
}

std::string_view RejectionName(al::VecToMatRejection reason) {
  using Reason = al::VecToMatRejection;
  switch (reason) {
    case Reason::None:
      return "no-configuration";
    case Reason::UnsupportedTarget:
      return "unsupported-target";
    case Reason::UnsupportedPayloadOrLayout:
      return "unsupported-payload-or-layout";
    case Reason::UnsupportedGeometry:
      return "unsupported-geometry";
    case Reason::IncompatibleMxConsumer:
      return "incompatible-mx-consumer";
    case Reason::ManualFlags:
      return "manual-sync-on-affected-core";
    case Reason::ExplicitPipeOrSplit:
      return "explicit-pipe-or-split";
    case Reason::OutsideSupportedRegion:
      return "outside-supported-region";
    case Reason::UntrackedOperand:
      return "untracked-operand";
    case Reason::UnprovedSource:
      return "unproved-source-window";
    case Reason::NoProducerImplementation:
      return "no-producer-implementation";
    case Reason::PitchRejected:
      return "no-legal-candidate-for-pitch";
    case Reason::SourceValidityChanged:
      return "source-validity-changed";
    case Reason::SourceMayAlias:
      return "source-alias-or-write";
    case Reason::EffectBoundary:
      return "effect-boundary";
    case Reason::MissingPrivateChain:
      return "missing-private-transpose-chain";
  }
  throw pypto::ValueError("Unknown Vec-to-Mat rejection");
}

class WrittenHandoffIR : public ir::IRVisitor {
 public:
  bool Verifies(const al::VecToMatWrittenSite& site, const al::OperatorConfig& config,
                bool factored = false) const {
    const auto& call = site.handoff;
    if (!call || !calls_.count(call.get()) || site.source_argument >= call->args_.size()) return false;
    const auto& source = call->args_[site.source_argument];
    if (config.rhs_transpose == al::RhsTransposeRoute::MatView) {
      const auto& mat = site.mat_move;
      const auto& view = site.transpose_view;
      const auto from = mat ? ir::As<ir::TileType>(mat->GetType()) : nullptr;
      const auto to = ir::As<ir::TileType>(call->GetType());
      return from && from->GetMemorySpace() == ir::MemorySpace::Mat && to &&
             to->GetMemorySpace() == ir::MemorySpace::Right && ir::IsOp(mat, "tile.move") &&
             ir::IsOp(view, "tile.transpose_view") && ir::IsOp(call, "tile.move") &&
             ReadDefinition(source) == view.get() && !view->args_.empty() &&
             ReadDefinition(view->args_.front()) == mat.get() &&
             al::EffectiveTileLayout(ir::As<ir::TileType>(source->GetType())) == al::LayoutSpec::FractalZN();
    }
    if (!config.vec_to_mat_source || !call->GetAttr<bool>(pypto::backend::kVecToMatSourceSelectedAttr, false))
      return false;
    const auto tile = ir::As<ir::TileType>(source->GetType());
    if (!tile) return false;
    const auto pitch = config.vec_to_mat_register_producer
                           ? (config.register_padding_begin ? al::LayoutSpec::FractalNZRowPlusOne()
                                                            : al::LayoutSpec::FractalNZ())
                           : config.ExecutionInputLayout(*config.vec_to_mat_source);
    if (al::EffectiveTileLayout(tile) != pitch) return false;
    if (!factored || !pitch.IsVecToMatNz()) return true;
    const auto required = config.RequiredSourceLayout();
    if (!config.vec_to_mat_register_producer && required == pitch) return true;
    if (config.vec_to_mat_register_producer && required != pitch)
      return true;  // Outlined writer retains the backing.
    const auto* definition = ReadDefinition(source);
    if (!definition) return false;
    return config.vec_to_mat_register_producer ? ir::As<ir::GlobalVar>(definition->op_) != nullptr
                                               : definition->HasAttr(pypto::backend::kVecToMatRepackAttr);
  }

 private:
  void VisitStmt_(const ir::AssignStmtPtr& stmt) override {
    if (const auto call = ir::As<ir::Call>(stmt->value_)) definitions_.emplace(stmt->var_.get(), call.get());
    IRVisitor::VisitStmt_(stmt);
  }

  void VisitExpr_(const ir::CallPtr& call) override {
    calls_.insert(call.get());
    IRVisitor::VisitExpr_(call);
  }

  const ir::Call* ReadDefinition(const ir::ExprPtr& expr) const {
    const auto var = ir::AsVarLike(expr);
    const auto it = definitions_.find(var.get());
    return it != definitions_.end() ? it->second : nullptr;
  }

  std::unordered_set<const ir::Call*> calls_;
  std::unordered_map<const ir::Var*, const ir::Call*> definitions_;
};

std::string_view CompareHandoffWithPeers(const al::LayoutProblemInstance& instance,
                                         const al::LayoutSolverResult& solved, const al::OperationNode& op,
                                         const al::OperatorConfig& candidate) {
  auto trial = solved.Assignment();
  trial.op_configs.at(op.op_id) = candidate;
  trial.value_layouts.at(op.output) = candidate.output_layout;
  try {
    if (!al::CheckVecConversionCapacity(instance, trial).empty()) return "capacity-with-current-peers";
    const auto difference =
        al::EvaluateAssignment(instance, trial).total_cost_cycles - solved.breakdown.total_cost_cycles;
    const auto tolerance = al::LayoutSolverConfig{}.tolerance;
    if (difference > tolerance) return "higher-cost-with-current-peers";
    if (difference >= -tolerance) return "cost-tie-with-current-peers";
    return "lower-cost-with-current-peers";
  } catch (const pypto::ValueError&) {
    return "incompatible-with-current-peers";
  }
}

int ExplainVecToMat(const al::LayoutProblemInstance& instance, al::LayoutWritebackBindings bindings,
                    const al::LayoutSolverResult& solved, const std::string& output) {
  std::unordered_map<std::string, const al::OperationNode*> operations;
  for (const auto& op : instance.operations) operations.emplace(op.op_id, &op);
  const auto& assignment = solved.Assignment();
  std::unordered_map<std::string, al::VecToMatWrittenSite> written;
  WrittenHandoffIR observed;
  std::string_view writeback_issue;
  ir::ProgramPtr program;
  if (!solved.writeback_issues.empty() || !al::CheckVecConversionCapacity(instance, assignment).empty()) {
    writeback_issue = "blocked";
  } else {
    bindings.written_vec_to_mat_sites = &written;
    // Preserve the diagnostic identities while inspecting the rewritten program.
    program = al::detail::ApplySolvedLayout(instance, bindings, assignment);
    observed.VisitProgram(program);
  }
  if (program && !output.empty()) ir::serialization::SerializeToFile(program, output);

  std::cout << "site\top_id\top_name\troute\tavailability\tselection\treason\tprice_source"
               "\tobjective_tiebreak\twriteback"
            << kFifoComponentColumns << '\n';
  for (const auto& diag : bindings.vec_to_mat_diagnostics) {
    const auto op_it = operations.find(diag.operation);
    const auto* op = op_it == operations.end() ? nullptr : op_it->second;
    const auto print_site = [&]() {
      std::cout << diag.site << '\t' << diag.operation << '\t' << diag.op_name << '\t';
    };
    std::unordered_set<std::string_view> available_routes;
    if (op) {
      const auto* source = FindVecToMatSource(instance, *op);
      const auto& selected = assignment.op_configs.at(op->op_id);
      for (const auto& config : op->configs) {
        const bool factored = source && config.vec_to_mat_source;
        const auto route = VecToMatRoute(config);
        if (route == "backend" && config != selected) continue;
        available_routes.insert(route);
        const bool chosen = config == selected;
        const auto result = written.find(op->op_id);
        std::string_view emission;
        if (chosen) {
          if (!writeback_issue.empty()) {
            emission = writeback_issue;
          } else if (config.vec_to_mat_source || config.rhs_transpose == al::RhsTransposeRoute::MatView) {
            emission = result != written.end() && observed.Verifies(result->second, config, factored)
                           ? "verified-ir"
                           : "unverified-ir";
          } else {
            emission = "backend-or-baseline";
          }
        }
        std::optional<al::LayoutSolverResult> alternative;
        std::string_view reason;
        if (!chosen && factored) {
          alternative = SolveHandoffAlternative(instance, *op, config);
          if (alternative->writeback_issues.empty()) {
            const auto difference = alternative->TotalCostCycles() - solved.TotalCostCycles();
            const auto tolerance = al::LayoutSolverConfig{}.tolerance;
            reason = difference > tolerance    ? "higher-cost-complete-assignment"
                     : difference < -tolerance ? "lower-cost-complete-assignment"
                                               : "cost-tie-complete-assignment";
            std::unordered_map<std::string, al::VecToMatWrittenSite> alternative_sites;
            auto alternative_bindings = bindings;
            alternative_bindings.written_vec_to_mat_sites = &alternative_sites;
            const auto alternate_program = al::detail::ApplySolvedLayout(
                instance, std::move(alternative_bindings), alternative->WritebackAssignment());
            WrittenHandoffIR alternate_observed;
            alternate_observed.VisitProgram(alternate_program);
            const auto site = alternative_sites.find(op->op_id);
            emission =
                site != alternative_sites.end() && alternate_observed.Verifies(site->second, config, true)
                    ? "verified-ir"
                    : "unverified-ir";
          } else {
            reason = "blocked-complete-assignment";
          }
        } else if (!chosen) {
          reason = CompareHandoffWithPeers(instance, solved, *op, config);
        }
        print_site();
        std::cout << route << "\tlegal-estimate\t" << (chosen ? "selected" : "alternative") << '\t' << reason
                  << "\tbackend-estimate\t\t" << emission;
        if (source)
          PrintFifoComponents(instance, *source, *op, config, alternative ? *alternative : solved, bindings);
        else
          std::cout << kEmptyFifoComponentFields;
        std::cout << '\n';
      }
    }
    const auto print_missing = [&](std::string_view route) {
      if (available_routes.count(route)) return;
      const auto override = diag.route_rejections.find(std::string(route));
      const auto reason = override == diag.route_rejections.end() ? diag.reason : override->second;
      print_site();
      std::cout << route << "\tmissing\t\t" << RejectionName(reason) << "\t\t\t" << kEmptyFifoComponentFields
                << '\n';
    };
    if (diag.mx_right) {
      print_missing("mat-view");
    } else {
      for (const auto route : kVecToMatRoutes) print_missing(route);
    }
  }
  return !output.empty() && !program ? 2 : 0;
}

void ExplainVecPipe(const al::LayoutProblemInstance& instance, const al::LayoutSolverResult& solved) {
  const auto peaks = al::EstimateVecPeaks(instance, solved.Assignment());
  using Kind = al::VecMemoryRegion::PipeStorageKind;
  std::cout << "region\tfunction\tstorage\tdir_mask\tslot_bytes\tdepth\tlocal_depth\tvec_reserved_bytes"
               "\tmat_reserved_bytes\tvec_capacity_bytes\tvec_peak_bytes\tvec_min_bytes\tdecision\n";
  for (size_t i = 0; i < instance.vec_memory_regions.size(); ++i) {
    const auto& region = instance.vec_memory_regions[i];
    const auto& pipe = region.pipe_storage;
    std::cout << i << '\t' << pipe.function << '\t';
    if (pipe.kind == Kind::Unknown) {
      std::cout << "unknown\t?\t?\t?\t?\t?\t?\t" << region.capacity << "\t?\t?\tunknown\n";
      continue;
    }
    const auto label = pipe.kind == Kind::Automatic  ? "automatic"
                       : pipe.kind == Kind::Authored ? "authored"
                                                     : "none";
    std::cout << label << '\t' << pipe.direction_mask << '\t' << pipe.slot_size_bytes << '\t' << pipe.depth
              << '\t' << pipe.local_depth << '\t' << pipe.vec_bytes << '\t' << pipe.mat_bytes << '\t'
              << region.capacity << '\t';
    if (peaks[i])
      std::cout << *peaks[i];
    else
      std::cout << '?';
    std::cout << '\t' << pipe.mandatory_vec_bytes << '\t'
              << (pipe.mandatory_vec_bytes > region.capacity ? "proven-overflow"
                  : !peaks[i]                                ? "unknown"
                  : *peaks[i] > region.capacity              ? "modeled-overflow"
                                                             : "modeled-fit")
              << '\n';
  }
}

constexpr std::array<std::string_view, 4> kSolverModes = {"dp", "greedy", "greedy_fm", "auto"};

struct SolverRun {
  al::LayoutSolverResult result;
  std::string rejection;
};

SolverRun RunSolver(const al::LayoutProblemInstance& problem, std::string_view mode,
                    const al::LayoutSolverConfig& cfg) {
  try {
    if (mode == "dp") return {al::SolveTreewidthDP(problem, cfg), {}};
    if (mode == "greedy") return {al::SolveGreedy(problem, std::nullopt, cfg), {}};
    if (mode == "greedy_fm") return {al::SolveGreedyFM(problem, cfg), {}};
    return {al::SolveAutoLayout(problem, std::nullopt, cfg), {}};
  } catch (const pypto::ValueError& e) {
    const std::string reason(e.what());
    const bool dp_limit = reason.find("exceeds max_") != std::string::npos ||
                          reason.find("exceeded max_evaluations=") != std::string::npos ||
                          reason.find("exceeding the min-fill decomposition limit of ") != std::string::npos;
    if (mode != "dp" || !dp_limit) throw;
    return {{}, reason.substr(0, reason.find('\n'))};
  }
}

// Escape delimiters in names and diagnostics so each record fits on one TSV row.
std::string ParityField(std::string_view value) {
  std::string escaped;
  for (const char ch : value) {
    switch (ch) {
      case '\\':
        escaped += "\\\\";
        break;
      case '\t':
        escaped += "\\t";
        break;
      case '\r':
        escaped += "\\r";
        break;
      case '\n':
        escaped += "\\n";
        break;
      case ',':
        escaped += "\\x2c";
        break;
      default:
        escaped += ch;
        break;
    }
  }
  return escaped;
}

std::string ParityLayout(const al::LayoutSpec& layout) {
  if (layout.IsTensor()) return layout.ShortName();
  // ShortName omits fields on several common tile layouts.
  return ParityField(layout.ShortName() + "/" + std::to_string(static_cast<int>(layout.blayout)) + "/" +
                     std::to_string(static_cast<int>(layout.slayout)) + "/" + std::to_string(layout.fractal) +
                     "/" + std::to_string(static_cast<int>(layout.compact)) + "/" + layout.tag);
}

template <typename T, typename Format>
void PrintParityList(const std::vector<T>& values, Format format) {
  for (size_t i = 0; i < values.size(); ++i) {
    if (i) std::cout << ',';
    std::cout << format(values[i]);
  }
}

void PrintParityCandidates(const al::LayoutProblemInstance& instance, const al::IndexedProblem& indexed,
                           pypto::backend::BackendType target) {
  std::cout
      << "#auto-layout-parity\t1\n"
         "#problem\tbackend\n"
         "#candidate\top_id\top_name\tconfig\tinputs\toutput\tinput_layouts\toutput_layout"
         "\tinvocations\tcycles_per_invocation\tincluded_issue_cycles\teffective_cycles\troute"
         "\trequired_source_slot\trequired_source_layout\tvec_to_mat_source_slot\tregister_padding_begin"
         "\tprivate_vec_bytes\tvec_to_mat_price_source\tvec_to_mat_tie_break\tnotes\n"
         "#private_conversion\top_id\tconfig\tvalue\tslot\tsource_layout\ttarget_layout\n"
         "#result\tmode\tstatus\ttermination\ttotal_cycles\toperator_cycles\tconversion_cycles\n"
         "#selection\tmode\top_id\tconfig\teffective_cycles\n"
         "#value\tmode\tvalue\tlayout\teffective_conversion_cycles\n"
         "#conversion\tmode\tvalue\tsource_layout\ttarget_layout\townership\tproducer_op"
         "\tconsumer_ops\teffective_cycles\n"
         "#vec\tmode\tregion\tfunction\tcapacity_bytes\tpeak_bytes\tmandatory_bytes\n"
         "#issue\tmode\tdetail\n"
      << "problem\t" << pypto::backend::BackendTypeToString(target) << '\n'
      << std::setprecision(std::numeric_limits<double>::max_digits10);
  for (size_t i = 0; i < instance.operations.size(); ++i) {
    const auto& op = instance.operations[i];
    for (size_t j = 0; j < op.configs.size(); ++j) {
      const auto& cfg = op.configs[j];
      const auto prefix = ParityField(op.op_id) + '\t' + std::to_string(j);
      std::cout << "candidate\t" << ParityField(op.op_id) << '\t' << ParityField(op.op_name) << '\t' << j
                << '\t';
      PrintParityList(op.inputs, ParityField);
      std::cout << '\t' << ParityField(op.output) << '\t';
      PrintParityList(cfg.input_layouts, ParityLayout);
      std::cout << '\t' << ParityLayout(cfg.output_layout) << '\t' << op.invocations << '\t'
                << cfg.op_cost_cycles << '\t' << cfg.issue_cycles << '\t' << indexed.Ops()[i].costs[j] << '\t'
                << VecToMatRoute(cfg) << '\t';
      if (cfg.required_source_input) {
        std::cout << *cfg.required_source_input << '\t' << ParityLayout(*cfg.RequiredSourceLayout());
      } else {
        std::cout << '\t';
      }
      std::cout << '\t';
      if (cfg.vec_to_mat_source) std::cout << *cfg.vec_to_mat_source;
      std::cout << '\t';
      if (cfg.register_padding_begin) std::cout << *cfg.register_padding_begin;
      std::cout << '\t' << cfg.private_vec_bytes << "\tbackend-estimate\t0\t" << ParityField(cfg.notes)
                << '\n';
      // Private adapters are charged to this candidate. Shared copies are
      // reported after solving, when the complete reader set is known.
      for (const auto& [slot, target_layout] : cfg.local_vec_conversions) {
        std::cout << "private_conversion\t" << prefix << '\t' << ParityField(op.inputs[slot]) << '\t' << slot
                  << '\t' << ParityLayout(cfg.input_layouts[slot]) << '\t' << ParityLayout(target_layout)
                  << '\n';
      }
      if (cfg.local_vec_load_layout) {
        std::cout << "private_conversion\t" << prefix << '\t' << ParityField(op.output) << "\t\t"
                  << ParityLayout(*cfg.local_vec_load_layout) << '\t' << ParityLayout(cfg.output_layout)
                  << '\n';
      }
    }
  }
}

void PrintParitySolution(const al::LayoutProblemInstance& instance, const al::IndexedProblem& indexed,
                         std::string_view mode, const SolverRun& run) {
  if (!run.rejection.empty()) {
    std::cout << "result\t" << mode << "\trejected\t" << ParityField(run.rejection) << "\t\t\t\n";
    return;
  }
  const auto& solved = run.result;
  const auto& breakdown = solved.breakdown;
  const auto& assignment = solved.Assignment();
  std::cout << "result\t" << mode << '\t' << (solved.writeback_issues.empty() ? "feasible" : "blocked")
            << '\t' << ParityField(solved.stats.termination_reason) << '\t' << solved.TotalCostCycles()
            << '\t' << breakdown.operator_cost_cycles << '\t' << breakdown.conversion_cost_cycles << '\n';
  // Re-resolve the solver's copied configs in the original candidate order,
  // including assignments restored after a capacity-repair solve.
  const auto choices = indexed.InitialChoices(assignment);
  for (size_t i = 0; i < instance.operations.size(); ++i) {
    const auto& op = instance.operations[i];
    std::cout << "selection\t" << mode << '\t' << ParityField(op.op_id) << '\t' << choices[i] << '\t'
              << breakdown.per_op_costs.at(op.op_id) << '\n';
  }
  for (const auto& value : indexed.Values()) {
    std::cout << "value\t" << mode << '\t' << ParityField(value.name) << '\t'
              << ParityLayout(assignment.value_layouts.at(value.name)) << '\t';
    if (const auto cost = breakdown.per_value_conversion_costs.find(value.name);
        cost != breakdown.per_value_conversion_costs.end()) {
      std::cout << cost->second;
    }
    std::cout << '\n';
  }
  for (const auto& copy : solved.conversions) {
    const auto& value = instance.values.at(copy.value_name);
    std::cout << "conversion\t" << mode << '\t' << ParityField(copy.value_name) << '\t'
              << ParityLayout(copy.source_layout) << '\t' << ParityLayout(copy.target_layout) << '\t'
              << (copy.is_boundary ? "boundary" : "shared") << '\t'
              << ParityField(value.producer_op_id.value_or("")) << '\t';
    PrintParityList(copy.consumer_op_ids, ParityField);
    std::cout << '\t' << copy.cost_cycles << '\n';
  }
  // Even a blocked assignment has useful peak data. A blank peak denotes an
  // unknown model, with the mandatory bytes still reported as a lower bound.
  const auto peaks = al::EstimateVecPeaks(instance, assignment);
  for (size_t i = 0; i < instance.vec_memory_regions.size(); ++i) {
    const auto& region = instance.vec_memory_regions[i];
    std::cout << "vec\t" << mode << '\t' << i << '\t' << ParityField(region.pipe_storage.function) << '\t'
              << region.capacity << '\t';
    if (peaks[i]) std::cout << *peaks[i];
    std::cout << '\t' << region.pipe_storage.mandatory_vec_bytes << '\n';
  }
  for (const auto& issue : solved.writeback_issues) {
    std::cout << "issue\t" << mode << '\t' << ParityField(issue) << '\n';
  }
}

double ElapsedMilliseconds(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

uint64_t ParseVecCapacity(std::string_view value) {
  uint64_t capacity = 0;
  const auto result = std::from_chars(value.data(), value.data() + value.size(), capacity);
  if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || capacity == 0) {
    throw pypto::ValueError("Expected a positive Vec capacity in bytes");
  }
  return capacity;
}

std::string_view FifoLayoutKey(const al::LayoutSpec& layout) {
  if (layout == al::LayoutSpec::RowMajorFlat()) return "flat";
  if (layout == al::LayoutSpec::FractalNZ()) return "plain";
  if (layout == al::LayoutSpec::FractalNZRowPlusOne()) return "row-plus-one";
  return "";
}

using ComponentPrices = std::unordered_map<std::string, double>;

bool HasHandoffComponents(const al::OperationNode& op) {
  return std::any_of(op.configs.begin(), op.configs.end(),
                     [](const auto& cfg) { return cfg.vec_to_mat_source.has_value(); });
}

void ApplyFifoComponentPrices(al::LayoutProblemInstance& instance, al::OperationNode& reader,
                              const al::ValueNode& source, const ComponentPrices& local,
                              const ComponentPrices& group, const al::LayoutWritebackBindings& bindings,
                              al::CustomConversionCostMap& packs) {
  const auto flat = al::LayoutSpec::RowMajorFlat();
  std::unordered_set<std::string> applied;
  const auto replacement = [&](const ComponentPrices& prices, std::string_view component,
                               const al::LayoutSpec& layout) {
    const auto key = std::string(component) + ":" + std::string(FifoLayoutKey(layout));
    const auto found = prices.find(key);
    if (found == prices.end()) return std::optional<double>{};
    applied.insert(found->first);
    return std::optional{found->second};
  };
  if (source.has_native_fifo_writer) {
    auto writer = std::find_if(instance.operations.begin(), instance.operations.end(),
                               [&](const auto& op) { return source.producer_op_id == op.op_id; });
    for (auto& config : writer->configs) {
      if (const auto cycles = replacement(group, "producer", config.output_layout))
        config.op_cost_cycles = *cycles;
    }
  }
  for (auto& config : reader.configs) {
    if (!config.vec_to_mat_source) continue;
    const auto pitch = FifoExecutionLayout(config);
    const bool private_pack = HasPrivateFifoPack(config);
    const bool shared_pack = config.HasSharedVecToMatPack();
    const auto old_pack = private_pack ? instance.cost_model.EstimateVecAdapterCost(source, pitch) : 0;
    const auto transfer = replacement(local, "transfer", pitch);
    const auto pack = private_pack || shared_pack ? replacement(group, "pack", pitch) : std::nullopt;
    if (transfer || (pack && private_pack)) {
      const double stores = OwnedHandoffStores(instance, bindings, source, config);
      config.op_cost_cycles = transfer.value_or(config.op_cost_cycles - old_pack - stores) + stores +
                              (private_pack ? pack.value_or(old_pack) : 0);
    }
    if (pack) packs[source.name][{flat, pitch}] = *pack;
  }
  for (const auto& [key, _] : local) {
    if (!applied.count(key))
      throw pypto::ValueError("Vec-to-Mat component '" + key + "' unavailable at '" + reader.op_id + "'");
  }
}

int VecToMatSites(std::string_view command, int argc, char** argv) {
  const bool explain_pipe = command == "explain-vec-pipe";
  const bool explain = command == "explain-vec-to-mat" || explain_pipe;
  const bool list = command == "list-vec-to-mat" || explain;
  const bool price = command == "price-vec-to-mat-sites";
  if (list ? argc < 3 : argc < 5) {
    std::cerr
        << "Usage: auto_layout_solver list-vec-to-mat INPUT [--apply-comparable-operation-costs]"
           " [--dump-operation-costs] [--write-priced-ir OUTPUT]\n"
           "       auto_layout_solver explain-vec-to-mat INPUT [--apply-comparable-operation-costs]"
           " [--write-priced-ir OUTPUT] [--vec-capacity-bytes BYTES]\n"
           "       auto_layout_solver explain-vec-pipe INPUT [--apply-comparable-operation-costs]"
           " [--vec-capacity-bytes BYTES]\n"
           "       auto_layout_solver force-vec-to-mat-sites INPUT OUTPUT OP_ID=ROUTE [...]\n"
           "       auto_layout_solver price-vec-to-mat-sites INPUT OUTPUT OP_ID=COMPONENT:LAYOUT=CYCLES\n"
           "         COMPONENT is producer, pack, or transfer; LAYOUT is flat, plain, or row-plus-one.\n"
           "         Unmigrated routes accept OP_ID=ROUTE=CYCLES.\n";
    return 2;
  }
  try {
    const auto program =
        std::dynamic_pointer_cast<const ir::Program>(ir::serialization::DeserializeFromFile(argv[2]));
    if (!program) throw pypto::ValueError("Expected serialized Program");
    pypto::backend::BackendConfig::SetBackendType(pypto::backend::BackendType::Ascend950);
    OperationCostProbeOptions probe;
    uint64_t capacity = 0;
    if (list) {
      for (int i = 3; i < argc; ++i) {
        if (explain && std::string_view(argv[i]) == "--vec-capacity-bytes") {
          if (++i == argc) throw pypto::ValueError("--vec-capacity-bytes requires a positive byte count");
          capacity = ParseVecCapacity(argv[i]);
        } else if (!probe.Consume(argc, argv, i) || (explain && probe.dump)) {
          throw pypto::ValueError("Unknown option " + std::string(argv[i]));
        }
      }
    }
    al::LayoutWritebackBindings bindings;
    bindings.collect_vec_to_mat_diagnostics = explain && !explain_pipe;
    auto instance = al::ExtractLayoutInstance(program, probe.model, {}, {}, &bindings);
    if (explain) {
      if (capacity > 0) {
        for (auto& region : instance.vec_memory_regions)
          region.capacity = std::min(region.capacity, capacity);
      }
      const auto solved = al::SolveAutoLayout(instance);
      if (explain_pipe) {
        if (!probe.output.empty()) throw pypto::ValueError("explain-vec-pipe emits a TSV report");
        ExplainVecPipe(instance, solved);
        return 0;
      }
      return ExplainVecToMat(instance, std::move(bindings), solved, probe.output);
    }
    std::unordered_map<std::string, al::OperationNode*> sites;
    for (auto& op : instance.operations) {
      if (FindVecToMatSource(instance, op)) sites.emplace(op.op_id, &op);
    }

    std::unordered_map<std::string, std::string> forced;
    std::unordered_map<std::string, std::unordered_map<std::string, double>> prices;
    for (int i = 4; !list && i < argc; ++i) {
      const std::string argument = argv[i];
      const size_t separator = argument.find('=');
      const size_t price_separator = argument.rfind('=');
      if (separator == std::string::npos ||
          (price ? price_separator == separator : price_separator != separator)) {
        throw pypto::ValueError("Invalid Vec-to-Mat site assignment: " + argument);
      }
      const auto id = argument.substr(0, separator);
      const auto route =
          argument.substr(separator + 1, price ? price_separator - separator - 1 : std::string::npos);
      const auto site = sites.find(id);
      if (site == sites.end()) throw pypto::ValueError("Unknown Vec-to-Mat site: " + id);
      const bool component = price && HasHandoffComponents(*site->second);
      if (component && route.find(':') == std::string::npos) {
        throw pypto::ValueError("Vec-to-Mat price override requires COMPONENT:LAYOUT at '" + id + "'");
      }
      if (price) {
        const auto value = argument.substr(price_separator + 1);
        size_t parsed = 0;
        const double cycles = std::stod(value, &parsed);
        if (parsed != value.size() || !std::isfinite(cycles) || cycles < 0.0) {
          throw pypto::ValueError("Expected finite nonnegative cycle count: " + value);
        }
        if (!prices[id].emplace(route, cycles).second) {
          throw pypto::ValueError("Duplicate Vec-to-Mat price for '" + id + "' and '" + route + "'");
        }
      } else if (!forced.emplace(id, route).second) {
        throw pypto::ValueError("Duplicate Vec-to-Mat site: " + id);
      }
      if (!component &&
          std::none_of(site->second->configs.begin(), site->second->configs.end(),
                       [&](const auto& config) { return MatchesVecToMatRoute(route, config); })) {
        throw pypto::ValueError("Vec-to-Mat route '" + route + "' unavailable at '" + id + "'");
      }
    }
    const auto ordinary = al::SolveAutoLayout(instance);
    SiteConfigs before_filter;
    for (const auto& [id, route] : forced) {
      auto& op = *sites.at(id);
      auto& configs = op.configs;
      before_filter.emplace(id, configs);
      configs.erase(std::remove_if(configs.begin(), configs.end(),
                                   [&](const auto& config) { return !MatchesVecToMatRoute(route, config); }),
                    configs.end());
    }
    std::unordered_map<std::string, ComponentPrices> group_prices;
    for (const auto& [id, requested] : prices) {
      auto& op = *sites.at(id);
      if (!HasHandoffComponents(op)) continue;
      const auto& source = *FindVecToMatSource(instance, op);
      for (const auto& [component, cycles] : requested) {
        if (component.rfind("pack:", 0) != 0 && component.rfind("producer:", 0) != 0) continue;
        const auto [it, added] = group_prices[source.name].emplace(component, cycles);
        if (!added && it->second != cycles) {
          throw pypto::ValueError("Conflicting Vec-to-Mat prices for '" + source.name + "' and '" +
                                  component + "'");
        }
      }
    }
    al::CustomConversionCostMap pack_prices;
    const ComponentPrices empty_prices;
    for (const auto& [id, op] : sites) {
      const auto request = prices.find(id);
      const auto& local = request == prices.end() ? empty_prices : request->second;
      if (HasHandoffComponents(*op)) {
        const auto& source = *FindVecToMatSource(instance, *op);
        const auto group = group_prices.find(source.name);
        if (!local.empty() || group != group_prices.end()) {
          ApplyFifoComponentPrices(instance, *op, source, local,
                                   group == group_prices.end() ? empty_prices : group->second, bindings,
                                   pack_prices);
        }
        continue;
      }
      for (auto& config : op->configs) {
        const auto it = local.find(std::string(VecToMatRoute(config)));
        if (it == local.end()) continue;
        config.op_cost_cycles = it->second;
      }
    }
    for (const auto& [value, overrides] : pack_prices) {
      for (const auto& [pair, cycles] : overrides) instance.custom_conversion_costs[value][pair] = cycles;
    }
    const auto solved = forced.empty() && prices.empty() ? ordinary : al::SolveAutoLayout(instance);
    const bool inspect_blocked =
        list && probe.output.empty() && solved.stats.termination_reason == "vec_pipe_capacity";
    const auto& assignment = inspect_blocked ? solved.Assignment() : solved.WritebackAssignment();
    for (const auto& [id, route] : forced) {
      if (!MatchesVecToMatRoute(route, assignment.op_configs.at(id))) {
        throw pypto::ValueError("Solver did not select '" + route + "' at '" + id + "'");
      }
    }
    if (!list || !probe.output.empty()) {
      const auto conflicts = al::CheckVecConversionCapacity(instance, assignment);
      if (!conflicts.empty()) throw pypto::ValueError(conflicts.front());
      std::unordered_map<std::string, al::VecToMatWrittenSite> written;
      bindings.written_vec_to_mat_sites = &written;
      const auto rewritten = al::detail::ApplySolvedLayout(instance, bindings, assignment);
      WrittenHandoffIR observed;
      observed.VisitProgram(rewritten);
      for (const auto& [id, op] : sites) {
        const auto& config = assignment.op_configs.at(id);
        if (!config.vec_to_mat_source) continue;
        const auto site = written.find(id);
        if (site == written.end() || !observed.Verifies(site->second, config, true)) {
          throw pypto::ValueError("Native FIFO writeback differs from the selected configuration at '" + id +
                                  "'");
        }
      }
      ir::serialization::SerializeToFile(rewritten, list ? probe.output : argv[3]);
    }
    if (probe.dump) {
      PrintOperationCostDiagnostics(instance);
    } else {
      PrintVecToMatSites(instance, solved, ordinary.Assignment(), before_filter, bindings, pack_prices);
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 2;
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && std::string(argv[1]) == "force-vec-to-mat") return ForceVecToMat(argc, argv);
  if (argc >= 2) {
    const std::string_view command(argv[1]);
    if (command == "list-vec-to-mat" || command == "explain-vec-to-mat" || command == "explain-vec-pipe" ||
        command == "force-vec-to-mat-sites" || command == "price-vec-to-mat-sites")
      return VecToMatSites(command, argc, argv);
  }
  using pypto::backend::BackendType;
  BackendType target = BackendType::Ascend910;
  bool dump_costs = false;
  bool dump_parity = false;
  bool time_parity = false;
  std::string_view solver_mode;
  uint64_t vec_capacity = 0;
  OperationCostProbeOptions probe;
  for (int i = 2; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--dump-costs") {
      dump_costs = true;
    } else if (flag == "--dump-parity") {
      dump_parity = true;
    } else if (flag == "--time-parity") {
      time_parity = true;
    } else if (flag == "--solver-mode" && i + 1 < argc) {
      solver_mode = argv[++i];
      if (std::find(kSolverModes.begin(), kSolverModes.end(), solver_mode) == kSolverModes.end()) {
        std::cerr << "Unknown solver mode: " << solver_mode << '\n';
        return 2;
      }
    } else if (flag == "--vec-capacity-bytes" && i + 1 < argc) {
      try {
        vec_capacity = ParseVecCapacity(argv[++i]);
      } catch (const pypto::ValueError& e) {
        std::cerr << e.what() << '\n';
        return 2;
      }
    } else if (flag == "--backend" && i + 1 < argc) {
      const std::string arch = argv[++i];
      if (arch != "a2a3" && arch != "a5") {
        std::cerr << "Unknown backend: " << arch << '\n';
        return 2;
      }
      target = arch == "a5" ? BackendType::Ascend950 : BackendType::Ascend910;
    } else if (!probe.Consume(argc, argv, i)) {
      std::cerr << "Unknown or incomplete argument: " << flag << '\n';
      return 2;
    }
  }
  if (argc < 2) {
    std::cerr << "Usage: auto_layout_solver <pre-layout-program.msgpack> [--backend a2a3|a5]"
                 " [--dump-costs|--dump-operation-costs|--dump-parity] [--apply-comparable-operation-costs]"
                 " [--write-priced-ir OUTPUT]\n"
                 "       Parity options: [--solver-mode dp|greedy|greedy_fm|auto] [--time-parity]"
                 " [--vec-capacity-bytes BYTES]\n";
    return 2;
  }
  if (dump_parity && (dump_costs || probe.dump)) {
    std::cerr << "--dump-parity cannot be combined with another dump option\n";
    return 2;
  }
  if (!dump_parity && (time_parity || !solver_mode.empty() || vec_capacity > 0)) {
    std::cerr << "--time-parity, --solver-mode and --vec-capacity-bytes require --dump-parity\n";
    return 2;
  }
  const auto program = std::dynamic_pointer_cast<const pypto::ir::Program>(
      pypto::ir::serialization::DeserializeFromFile(argv[1]));
  if (!program) throw pypto::ValueError("Expected serialized Program");
  pypto::backend::BackendConfig::SetBackendType(target);
  al::LayoutWritebackBindings bindings;
  const auto extract_start =
      time_parity ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  auto problem =
      al::ExtractLayoutInstance(program, probe.model, {}, {}, probe.output.empty() ? nullptr : &bindings);
  if (time_parity) {
    std::cerr << "phase\tmode\tms\nextract\t\t" << ElapsedMilliseconds(extract_start) << '\n';
  }
  al::LayoutSolverConfig cfg;
  cfg.collect_treewidth_stats = false;
  if (dump_parity) {
    if (vec_capacity > 0) {
      for (auto& region : problem.vec_memory_regions)
        region.capacity = std::min(region.capacity, vec_capacity);
    }
    const al::IndexedProblem indexed(problem);
    PrintParityCandidates(problem, indexed, target);
    for (const auto mode : kSolverModes) {
      if (!solver_mode.empty() && mode != solver_mode) continue;
      const auto solve_start =
          time_parity ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      const auto run = RunSolver(problem, mode, cfg);
      if (time_parity) std::cerr << "solve\t" << mode << '\t' << ElapsedMilliseconds(solve_start) << '\n';
      PrintParitySolution(problem, indexed, mode, run);
      const auto writeback_mode = solver_mode.empty() ? "auto" : solver_mode;
      if (!probe.output.empty() && mode == writeback_mode && run.rejection.empty() &&
          run.result.writeback_issues.empty()) {
        const auto rewritten =
            al::detail::ApplySolvedLayout(problem, std::move(bindings), run.result.WritebackAssignment());
        pypto::ir::serialization::SerializeToFile(rewritten, probe.output);
      }
    }
    return 0;
  }
  if (!probe.output.empty()) {
    const auto solved = al::SolveAutoLayout(problem);
    const auto rewritten =
        al::detail::ApplySolvedLayout(problem, std::move(bindings), solved.WritebackAssignment());
    pypto::ir::serialization::SerializeToFile(rewritten, probe.output);
  }
  if (probe.dump) {
    PrintOperationCostDiagnostics(problem);
    return 0;
  }
  if (!probe.output.empty() && !dump_costs) return 0;
  if (dump_costs) {
    std::cout << "backend\top_id\top_name\tinputs\toutput\tinvocations\tcycles_per_invocation\tnotes"
                 "\tinput_values\toutput_value\trequired_source_value\n";
    for (const auto& op : problem.operations) {
      for (const auto& config : op.configs) {
        std::cout << pypto::backend::BackendTypeToString(target) << '\t' << op.op_id << '\t' << op.op_name
                  << '\t';
        for (size_t i = 0; i < config.input_layouts.size(); ++i) {
          if (i > 0) std::cout << ',';
          std::cout << config.input_layouts[i].ShortName();
        }
        std::cout << '\t' << config.output_layout.ShortName() << '\t' << op.invocations << '\t'
                  << std::setprecision(10) << config.op_cost_cycles << '\t' << config.notes << '\t';
        for (size_t i = 0; i < op.inputs.size(); ++i) {
          if (i > 0) std::cout << ',';
          std::cout << op.inputs[i];
        }
        std::cout << '\t' << op.output << '\t'
                  << (config.required_source_input ? op.inputs.at(*config.required_source_input) : "")
                  << '\n';
      }
    }
    return 0;
  }
  const al::IndexedProblem indexed(problem);
  const auto movable = std::count_if(indexed.Ops().begin(), indexed.Ops().end(),
                                     [](const auto& op) { return op.costs.size() > 1; });
  size_t max_scope = 0;
  for (const auto& value : indexed.Values()) {
    size_t active = 0;
    for (auto u : value.participants) {
      if (indexed.Ops()[u].costs.size() > 1) ++active;
    }
    max_scope = std::max(max_scope, active);
  }

  const std::string path = argv[1];
  const std::string filename = path.substr(path.find_last_of('/') + 1);
  const auto extension = filename.find_last_of('.');
  const std::string name = extension == 0 ? filename : filename.substr(0, extension);
  std::cout << "case\tops\tmovable\tmax_factor_scope\tmode\trepeat\tms\tmodeled_"
               "cycles\tevaluations\ttermination\twriteback\n";
  for (int round = 0; round <= 5; ++round) {
    for (size_t i = 0; i < kSolverModes.size(); ++i) {
      const auto mode = kSolverModes[(i + round) % kSolverModes.size()];
      const auto start = std::chrono::steady_clock::now();
      const auto [result, rejected] = RunSolver(problem, mode, cfg);
      const double ms = ElapsedMilliseconds(start);
      if (!round) continue;
      std::cout << name << '\t' << indexed.NumOps() << '\t' << movable << '\t' << max_scope << '\t' << mode
                << '\t' << round << '\t' << std::setprecision(10) << ms << '\t';
      if (rejected.empty()) {
        if (round == 1 && result.writeback_issues.empty()) {
          al::ApplyLayoutAssignment(program, result.WritebackAssignment());
        }
        std::cout << std::setprecision(17) << result.TotalCostCycles() << '\t' << result.stats.evaluated_moves
                  << '\t' << result.stats.termination_reason << '\t'
                  << (result.writeback_issues.empty() ? "ok" : result.writeback_issues.front()) << '\n';
      } else {
        std::cout << "NA\tNA\t" << rejected << "\tNA\n";
      }
    }
  }
}
