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
#include <array>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/backend/common/backend_type.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/serialization/deserializer.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/printer.h"
#include "src/ir/transforms/auto_layout/instance.h"

namespace {

namespace b = pypto::backend;
namespace ir = pypto::ir;
namespace al = ir::auto_layout;

template <typename Enum, size_t N>
const char* Name(Enum value, const char* const (&names)[N]) {
  return std::size_t(value) < N ? names[std::size_t(value)] : "unrecognized";
}

const char* Error(al::SolveError error) {
  return Name(error, {"ok", "invalid_limits", "invalid_cost", "invalid_layout", "invalid_operation",
                      "invalid_assignment", "layout_limit", "choice_limit", "cycle", "component_limit",
                      "treewidth_limit", "state_limit", "evaluation_limit", "capacity", "fixed_capacity",
                      "unknown_lifetime"});
}

template <typename T>
std::string Number(const std::optional<T>& value) {
  return value ? std::to_string(*value) : "";
}

void Field(std::string_view value) {
  std::cout << ",\"";
  for (const auto ch : value) {
    if (ch == '"') std::cout << '"';
    std::cout << ch;
  }
  std::cout << '"';
}

template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
void Field(T value) {
  std::cout << ',' << value;
}

template <typename... Values>
void Record(std::string_view kind, const Values&... fields) {
  std::cout << kind;
  (Field(fields), ...);
  std::cout << '\n';
}

std::string Shape(const std::vector<ir::ExprPtr>& extents) {
  std::string result;
  for (const auto& extent : extents) {
    if (!result.empty()) result += " x ";
    result += ir::PythonPrint(extent, "pl", true);
  }
  return result;
}

std::string Access(const al::LayoutSite& site) {
  if (!site.access) return "";
  if (std::holds_alternative<ir::TransferSiteAccess>(*site.access)) return "transfer";
  const auto* pointwise = std::get_if<ir::PointwiseSiteAccess>(&*site.access);
  if (!pointwise) throw std::logic_error("Unreported site access variant");
  std::string result = "pointwise";
  for (const auto& projection : pointwise->inputs) {
    result += " ";
    if (!projection) {
      result += "-";
      continue;
    }
    for (auto index : *projection) result += Name(index, {"i", "j", "0"});
  }
  return result;
}

void ReportDiagnostic(const al::BuildDiagnostic& diagnostic) {
  const auto issue = Name(diagnostic.issue, {"fixed", "offer", "price", "placement", "conversion",
                                             "selective_sharing", "baseline", "limit", "physical_access"});
  const auto fixed =
      diagnostic.fixed_reason
          ? Name(*diagnostic.fixed_reason,
                 {"opaque_execution", "unregistered_call", "access", "boundary", "result", "result_facts",
                  "execution_count", "operand_facts", "missing_ordinary_offer", "lost_ordinary_choice"})
          : "";
  const auto placement =
      Name(diagnostic.placement_failure, {"", "boundary", "order", "unknown_storage", "uninitialized",
                                          "data_version", "descriptor_version", "opaque_version"});
  const auto& copy = diagnostic.conversion;
  const auto& use = diagnostic.use;
  Record("diagnostic", diagnostic.site, issue, fixed, placement, copy ? std::to_string(copy->value) : "",
         copy ? std::to_string(copy->source) : "", copy ? std::to_string(copy->target) : "",
         use ? std::to_string(use->site) : "", use ? std::to_string(use->occurrence) : "");
}

void ReportSites(const al::LayoutInstance& instance, const b::Backend& target) {
  const auto& graph = instance.Analysis();
  std::vector<size_t> choices(graph.sites.size());
  for (const auto& binding : instance.Sites()) choices[binding.site] = binding.choices.size();
  for (al::SiteId id = 0; id < graph.sites.size(); ++id) {
    const auto& site = graph.sites[id];
    const auto& region = graph.regions[site.region];
    const auto& evidence = instance.SiteEvidence()[id];
    const auto call = ir::As<ir::Call>(site.invocation);
    const auto submit = ir::As<ir::Submit>(site.invocation);
    const auto* op = call ? call->op_.get() : submit ? submit->op_.get() : nullptr;
    const auto* entry = call ? ir::LookupOpEntry(call->op_) : nullptr;
    const auto* info = op ? target.GetOpInfo(op->name_) : nullptr;
    const bool builtin = call && call->op_ && !ir::As<ir::GlobalVar>(call->op_);
    // A frontend support rule can handle a builtin without a direct emitter.
    // The checker flag describes the typed hook on a registered emitter only.
    const auto support =
        builtin ? target.CheckOpSupport(call) : b::OpSupportResult{b::OpSupportStatus::Unknown, ""};
    const auto boundary = Name(
        site.boundary, {"", "entry", "return", "control_flow", "scope", "call", "submit", "tuple", "opaque"});
    const auto failure =
        Name(site.access_failure, {"", "undeclared", "non_element_result", "effects", "incompatible_call"});
    const auto& ordinary = evidence.ordinary;
    const auto& context = evidence.context;
    std::string binding = "unqueried";
    if (ordinary) {
      binding = ordinary->output.borrowed         ? "borrowed"
                : ordinary->output.alias_argument ? "alias"
                : ordinary->output.bytes          ? "owned"
                                                  : "unknown";
    }
    Record("site", id, site.region, region.function->name_,
           ir::FunctionTypeToString(region.function->func_type_), op ? op->name_ : "", boundary,
           Number(region.enclosing_site), Number(region.executions),
           Number(context ? context->split_axis : region.split_axis),
           context ? std::to_string(context->has_split_aiv) : "",
           context ? std::to_string(context->addressed_vf) : "",
           context ? std::to_string(context->buffer_may_select) : "",
           entry && entry->GetLogicalAccess().has_value(), Access(site), failure, info != nullptr,
           info && info->check_support_func.has_value(),
           Name(support.status, {"supported", "unsupported", "unknown"}), support.reason, binding,
           ordinary ? Number(ordinary->output.bytes) : "",
           ordinary ? Number(ordinary->output.alias_argument) : "", evidence.scratch_unknown,
           ordinary ? std::to_string(evidence.offered) : "", ordinary ? std::to_string(evidence.priced) : "",
           choices[id], evidence.readable_result);
    for (size_t i = 0; i < site.uses.size(); ++i) {
      const auto& use = site.uses[i];
      Record("use", id, i, Name(use.kind, {"argument", "dependency", "value", "yield", "metadata"}), use.slot,
             Number(use.tensor), use.initialized, use.fixed, use.workspace);
    }
  }
  for (al::TensorId id = 0; id < graph.tensors.size(); ++id) {
    const auto& tensor = graph.tensors[id];
    const auto& type = tensor.descriptor;
    const auto view = ir::tile_view_semantics::GetEffectiveTileView(*type);
    Record("tensor", id, tensor.defined_at, tensor.result_slot, tensor.definition->name_hint_,
           pypto::DataTypeToString(type->dtype_), Shape(type->shape_), Shape(view.valid_shape),
           type->memory_space_ ? ir::MemorySpaceToString(*type->memory_space_) : "",
           ir::TileLayoutToString(view.blayout), ir::TileLayoutToString(view.slayout), view.fractal,
           ir::CompactModeToString(view.compact), Shape(tensor.storage.initialized), tensor.storage.fresh);
  }
  for (const auto& diagnostic : instance.Diagnostics()) ReportDiagnostic(diagnostic);
}

std::vector<al::MemoryLimit> MemoryLimits(const al::LayoutInstance& instance, const b::Backend& target) {
  std::vector<al::MemoryLimit> limits;
  for (al::RegionId region = 0; region < instance.Analysis().regions.size(); ++region) {
    const auto& entry = instance.Analysis().regions[region];
    if (entry.enclosing_site || !ir::IsInCoreType(entry.function->func_type_)) continue;
    for (const auto space :
         {ir::MemorySpace::Vec, ir::MemorySpace::Mat, ir::MemorySpace::Left, ir::MemorySpace::Right,
          ir::MemorySpace::Acc, ir::MemorySpace::Bias, ir::MemorySpace::LeftScale,
          ir::MemorySpace::RightScale, ir::MemorySpace::Scaling}) {
      const auto bytes = target.GetMemSize(space);
      if (bytes != 0) limits.push_back({region, space, bytes});
    }
  }
  return limits;
}

void ReportCapacity(std::string_view label, const al::SelectedPlan& plan,
                    const std::vector<al::MemoryLimit>& limits) {
  Record("plan", label, Error(plan.error), plan.copies.size(), plan.unknown_scratch.size());
  if (plan.error != al::SolveError::None) return;
  // MemoryRegions returns a sentinel for missing evidence. A single limit
  // per query keeps a failure local and never assigns the sentinel's peak.
  for (const auto& limit : limits) {
    const auto memory = plan.MemoryRegions({limit});
    const auto result = al::CheckCapacity(memory.front());
    Record("capacity", label, limit.region, ir::MemorySpaceToString(limit.space), limit.bytes,
           result.error == al::SolveError::InvalidLifetime ? "" : std::to_string(result.peak),
           Error(result.error));
  }
}

void ReportPlans(const al::LayoutInstance& instance, const b::Backend& target) {
  if (!instance.Baseline()) return;
  const auto& baseline = *instance.Baseline();
  const auto limits = MemoryLimits(instance, target);
  const auto declared = instance.Resolve(baseline);
  ReportCapacity("declared", declared, limits);

  const auto winner = al::Solve(instance.Numeric(), al::Algorithm::Auto, {}, baseline);
  Record("solve", Error(winner.error), winner.Feasible(), winner.score.violations,
         winner.stats.initial_cost_cycles, winner.score.cycles, winner.stats.termination_reason);
  if (winner.Feasible()) ReportCapacity("probe_selected", instance.Resolve(winner.choices), limits);
  for (size_t i = 0; i < instance.Sites().size(); ++i) {
    const auto& site = instance.Sites()[i];
    for (size_t j = 0; j < site.choices.size(); ++j) {
      const auto& recipe = site.choices[j].recipe;
      const auto& numeric = instance.Numeric().operations[i].choices[j];
      Record("choice", site.site, j, baseline[i] == j, winner.Feasible() && winner.choices[i] == j,
             numeric.output_layout, numeric.cost, Number(recipe.output.bytes),
             Number(recipe.output.alias_argument), recipe.output.borrowed,
             recipe.temporaries ? std::to_string(recipe.temporaries->size()) : "");
      for (size_t step = 0; step < recipe.actions.size(); ++step) {
        const auto& action = recipe.actions[step];
        Record("action", site.site, j, step,
               Name(action.kind, {"pointwise", "transfer", "repack", "copy", "view"}),
               Name(action.lowering, {"explicit", "keep_original"}), Number(action.argument),
               action.vf != nullptr, site.choices[j].weighted_cycles[step]);
      }
    }
  }
  for (const auto& copy : instance.Copies()) {
    Record("copy", copy.conversion.value, copy.conversion.source, copy.conversion.target,
           copy.placement.after, copy.placement.executions, Number(copy.recipe.recipe.output.bytes));
  }
}

}  // namespace

int RunAutoLayoutCoverage(int argc, char** argv) {
  try {
    if (argc < 4 || argc > 6 || std::string_view(argv[1]) != "--coverage") {
      throw std::invalid_argument(
          "Usage: pypto_auto_layout_instance_test --coverage Ascend910|Ascend950 INPUT.msgpack "
          "[PyPTO|PtoAS|DsaRP] [buffer|tile]");
    }
    const std::string_view target_name = argv[2];
    const std::string_view planner_name = argc >= 5 ? argv[4] : "PyPTO";
    const std::string_view mode = argc == 6 ? argv[5] : "buffer";
    if (target_name != "Ascend910" && target_name != "Ascend950")
      throw std::invalid_argument("Invalid target");
    if (planner_name != "PyPTO" && planner_name != "PtoAS" && planner_name != "DsaRP") {
      throw std::invalid_argument("Invalid memory planner");
    }
    if (mode != "buffer" && mode != "tile") throw std::invalid_argument("Invalid pipeline mode");
    const auto arch = target_name == "Ascend910" ? b::BackendType::Ascend910 : b::BackendType::Ascend950;
    const auto planner = planner_name == "PyPTO"   ? ir::MemoryPlanner::PyPTO
                         : planner_name == "PtoAS" ? ir::MemoryPlanner::PtoAS
                                                   : ir::MemoryPlanner::DsaRP;
    b::BackendConfig::SetBackendType(arch);
    const auto& target = *b::GetBackendInstance(arch);
    const auto program = ir::As<ir::Program>(ir::serialization::DeserializeFromFile(argv[3]));
    if (!program) throw std::invalid_argument("Expected a post-InferTileMemorySpace Program");
    ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {}, planner,
                            false, ir::kDefaultRuntimeKind, mode == "buffer");
    context.EnterContext();
    const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(program), target, true);
    context.ExitContext();

    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
    Record("program", target_name, target.GetTargetName(), planner_name, mode,
           instance.Analysis().sites.size(), instance.Baseline().has_value(), instance.Sites().size(),
           instance.Copies().size());
    ReportSites(instance, target);
    ReportPlans(instance, target);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "AutoLayout coverage probe failed: " << error.what() << '\n';
    return 1;
  }
}
