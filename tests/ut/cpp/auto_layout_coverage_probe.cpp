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
#include <charconv>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <variant>
#include <vector>

#include "pypto/backend/ascend/ascend_buffer_ir_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/backend/common/backend_type.h"
#include "pypto/backend/common/lowering_options.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/serialization/deserializer.h"
#include "pypto/ir/serialization/serializer.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/printer.h"
#include "pypto/ir/transforms/utils/per_kernel_memory_planner.h"
#include "pypto/ir/type_inference.h"
#include "src/backend/ascend/ascend_layout_implementation.h"
#include "src/backend/ascend/layout_pointwise.h"
#include "src/backend/ascend/ordinary_pointwise.h"
#include "src/ir/transforms/auto_layout/auto_layout_pass.h"
#include "src/ir/transforms/auto_layout/instance.h"
#include "src/ir/transforms/auto_layout/materialize.h"
#include "src/ir/transforms/auto_layout/search.h"
#include "src/ir/transforms/resolve_backend_op_layouts.h"
#include "src/ir/transforms/scoped_silent_pass_context.h"

namespace {

namespace b = pypto::backend;
namespace ir = pypto::ir;
namespace al = ir::auto_layout;

class ActiveContext {
 public:
  explicit ActiveContext(ir::PassContext& context) : context_(context) { context_.EnterContext(); }
  ~ActiveContext() { context_.ExitContext(); }
  ActiveContext(const ActiveContext&) = delete;
  ActiveContext& operator=(const ActiveContext&) = delete;

 private:
  ir::PassContext& context_;
};

// Leave the TTRANS estimate missing only on expanded store copies. The
// backend still supplies the executable recipe and real storage proof.
class UnpricedStoreBackend final : public b::Backend {
 public:
  explicit UnpricedStoreBackend(const b::Backend& target)
      : Backend(target.GetSoC()),
        target_(target),
        implementation_(target.RequireExtension<b::LayoutImplementation>()) {
    b::A5LayoutPricing rates;
    rates.vector.index_generation.reset();
    const auto unpriced = b::MakeAscendLayoutImplementation(target, rates).DescribeConversion;
    implementation_.DescribeConversion = [priced = implementation_.DescribeConversion, unpriced](
                                             const auto& facts, const auto& from, const auto& to,
                                             const auto& placement) {
      auto recipe = priced(facts, from, to, placement);
      return recipe && recipe->expanded_copy ? unpriced(facts, from, to, placement) : recipe;
    };
    RegisterExtension(&implementation_);
  }

  std::string GetTypeName() const override { return target_.GetTypeName(); }
  std::string GetArchFamily() const override { return target_.GetArchFamily(); }

 private:
  const b::Backend& target_;
  b::LayoutImplementation implementation_;
};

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
  if (std::holds_alternative<ir::AxisSwapSiteAccess>(*site.access)) return "axis_swap";
  if (std::holds_alternative<ir::StoreSiteAccess>(*site.access)) return "store_window";
  if (std::holds_alternative<ir::LoadSiteAccess>(*site.access)) return "load_window";
  if (std::holds_alternative<ir::ReductionSiteAccess>(*site.access)) return "reduction";
  if (std::holds_alternative<ir::ContractionSiteAccess>(*site.access)) return "contraction";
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

void ReportFixedAccess(al::SiteId id, const ir::SiteAccess& access) {
  if (const auto* load = std::get_if<ir::LoadSiteAccess>(&access)) {
    Record("load_window", id, load->source_slot, load->source->name_hint_,
           ir::TensorLayoutToString(load->layout), Shape(load->source_shape), Shape(load->strides),
           Shape(load->offsets), Shape(load->shape), Shape(load->valid), Number(load->cache), load->clamp,
           load->independently_bounded);
  } else if (const auto* reduction = std::get_if<ir::ReductionSiteAccess>(&access)) {
    Record("reduction", id, reduction->input, reduction->axis, Number(reduction->scratch));
  } else if (const auto* contraction = std::get_if<ir::ContractionSiteAccess>(&access)) {
    Record("contraction", id, contraction->left, contraction->right, contraction->axes[0],
           contraction->axes[1], ir::PythonPrint(contraction->extent, "pl", true),
           Number(contraction->accumulator), Number(contraction->bias),
           contraction->scales ? std::to_string((*contraction->scales)[0]) : "",
           contraction->scales ? std::to_string((*contraction->scales)[1]) : "",
           Number(contraction->init_condition), contraction->batched);
  }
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
  for (al::RegionId id = 0; id < graph.regions.size(); ++id) {
    const auto& region = graph.regions[id];
    const auto& function = region.function;
    if (region.enclosing_site || !ir::IsInCoreType(function->func_type_)) continue;
    const auto planner = Name(ir::GetFunctionMemoryPlanner(function), {"PyPTO", "PtoAS", "DsaRP"});
    const bool can_select =
        ir::PassContext::Current()->GetEnableBufferIR() && b::SupportsAscendBufferIRSelection(&target);
    // At the capture point, per-kernel selection generally has yet to run.
    const char* lowering = "tile";
    if (function->ir_stage_ == ir::FunctionIRStage::Buffer ||
        function->GetAttr<bool>(ir::kAttrBufferIrSelected, false)) {
      lowering = "buffer";
    } else if (can_select && !function->HasAttr(ir::kAttrBufferIrSelected)) {
      lowering = "pending";
    }
    Record("function", id, function->name_, planner, lowering);
  }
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
    const auto boundary =
        Name(site.boundary, {"", "entry", "loop_entry", "branch_entry", "return", "control_flow",
                             "control_exit", "scope", "call", "submit", "tuple", "opaque"});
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
           context ? std::to_string(context->independent_device_entry) : "",
           context ? std::to_string(context->uses_pypto_planner) : "",
           context ? std::to_string(context->buffer_may_select) : "",
           entry && entry->GetLogicalAccess().has_value(), Access(site), failure, info != nullptr,
           info && info->check_support_func.has_value(),
           Name(support.status, {"supported", "unsupported", "unknown"}), support.reason, binding,
           ordinary ? Number(ordinary->output.bytes) : "",
           ordinary ? Number(ordinary->output.alias_argument) : "", evidence.scratch_unknown,
           ordinary ? std::to_string(evidence.offered) : "", ordinary ? std::to_string(evidence.priced) : "",
           choices[id], evidence.readable_result);
    if (site.access) ReportFixedAccess(id, *site.access);
    if (ordinary && ordinary->memory.workspace) {
      const auto& workspace = *ordinary->memory.workspace;
      Record("ordinary_workspace", id, workspace.space ? ir::MemorySpaceToString(*workspace.space) : "",
             workspace.bytes);
    }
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

using DomainSpace = std::pair<al::RegionId, std::optional<ir::MemorySpace>>;

std::vector<al::MemoryLimit> CoverageMemoryLimits(const al::LayoutInstance& instance,
                                                  const b::Backend& target,
                                                  const std::vector<al::MemoryLimit>& raw_limits) {
  // Keep the wider diagnostic inventory, including domains the pass would
  // leave alone, and use the production reservation for affected spaces.
  std::map<std::pair<al::RegionId, ir::MemorySpace>, al::MemoryLimit> affected;
  for (const auto& limit : raw_limits) {
    affected.emplace(std::pair{limit.region, limit.space}, limit);
  }
  std::vector<al::MemoryLimit> limits;
  for (al::RegionId region = 0; region < instance.Analysis().regions.size(); ++region) {
    const auto& entry = instance.Analysis().regions[region];
    if (entry.enclosing_site || !ir::IsInCoreType(entry.function->func_type_)) continue;
    for (const auto space :
         {ir::MemorySpace::Vec, ir::MemorySpace::Mat, ir::MemorySpace::Left, ir::MemorySpace::Right,
          ir::MemorySpace::Acc, ir::MemorySpace::Bias, ir::MemorySpace::LeftScale,
          ir::MemorySpace::RightScale, ir::MemorySpace::Scaling}) {
      const auto bytes = target.GetMemSize(space);
      if (const auto exact = affected.find({region, space}); exact != affected.end()) {
        limits.push_back(exact->second);
        affected.erase(exact);
      } else if (bytes != 0) {
        limits.push_back({region, space, bytes});
      }
    }
  }
  for (const auto& entry : affected) limits.push_back(entry.second);
  return limits;
}

void ReportCapacity(std::string_view label, const al::SelectedPlan& plan,
                    const std::vector<al::MemoryLimit>& limits) {
  Record("plan", label, Error(plan.error), plan.copies.size(), plan.unknown_scratch.size());
  if (plan.error != al::SolveError::None) return;
  for (const auto region : plan.unknown_scratch) Record("memory_unknown", label, region, "", "scratch", 1);
  std::map<DomainSpace, size_t> unknown_storage;
  std::map<DomainSpace, size_t> stage_storage;
  for (const auto& allocation : plan.storage) {
    if (allocation.external_backing && std::any_of(limits.begin(), limits.end(), [&](const auto& limit) {
          return limit.CoversExternalBacking(allocation);
        })) {
      continue;
    }
    if (!allocation.space || !allocation.bytes) ++unknown_storage[{allocation.region, allocation.space}];
    if (allocation.unbounded_stage_storage) ++stage_storage[{allocation.region, allocation.space}];
  }
  const auto report_storage = [&](const auto& storage, std::string_view evidence) {
    for (const auto& [key, count] : storage) {
      const auto& [region, space] = key;
      Record("memory_unknown", label, region, space ? ir::MemorySpaceToString(*space) : "", evidence, count);
    }
  };
  report_storage(unknown_storage, "storage");
  report_storage(stage_storage, "stage_storage");
  // MemoryRegions returns a sentinel for missing evidence. A single limit
  // per query keeps a failure local and never assigns the sentinel's peak.
  for (const auto& limit : limits) {
    if (!limit.fixed_reservation) {
      Record("memory_unknown", label, limit.region, ir::MemorySpaceToString(limit.space), "c2v_ring", 1);
    }
    const auto memory = plan.MemoryRegions({limit});
    const auto result = al::CheckCapacity(memory.front());
    Record("capacity", label, limit.region, ir::MemorySpaceToString(limit.space), limit.bytes,
           result.error == al::SolveError::InvalidLifetime ? "" : std::to_string(result.peak),
           Error(result.error));
  }
}

void ReportLimitScopes(const al::LayoutInstance& instance, const al::LayoutMemoryConstraints& constraints,
                       const std::vector<al::MemoryLimit>& raw,
                       const std::vector<al::MemoryLimit>& inventory) {
  std::set<DomainSpace> affected;
  std::set<DomainSpace> effective;
  for (const auto& limit : raw) affected.emplace(limit.region, limit.space);
  for (const auto& limit : constraints.limits) effective.emplace(limit.region, limit.space);
  const auto& graph = instance.Analysis();
  for (al::SiteId id = 0; id < constraints.pinned_sites.size(); ++id) {
    const auto region = graph.sites[id].region;
    if (constraints.pinned_sites[id] && graph.sites[id].boundary == al::Boundary::Entry) {
      Record("pinned_domain", region, graph.regions[region].function->name_);
    }
  }
  for (const auto& limit : inventory) {
    const DomainSpace key{limit.region, limit.space};
    const auto scope = effective.count(key) ? "effective" : affected.count(key) ? "pinned" : "inventory";
    Record("limit", limit.region, ir::MemorySpaceToString(limit.space), scope, limit.bytes,
           Number(limit.fixed_reservation));
  }
}

void ReportMemoryBlockers(std::string_view label, const al::LayoutInstance& instance,
                          const al::SelectedPlan& plan, const std::vector<al::MemoryLimit>& limits) {
  if (plan.error != al::SolveError::None) return;
  const auto& graph = instance.Analysis();
  std::vector<al::RegionId> roots;
  for (al::RegionId region = 0; region < graph.regions.size(); ++region) {
    const auto parent = graph.regions[region].enclosing_site;
    roots.push_back(parent ? roots[graph.sites[*parent].region] : region);
  }
  std::vector<bool> modeled(graph.sites.size());
  for (const auto& binding : instance.Sites()) modeled[binding.site] = true;
  std::vector<std::optional<al::SiteId>> scratch(roots.size());
  for (al::SiteId site = 0; site < graph.sites.size(); ++site) {
    const auto region = roots[graph.sites[site].region];
    if (!scratch[region] && !modeled[site] && instance.SiteEvidence()[site].scratch_unknown) {
      scratch[region] = site;
    }
  }
  for (const auto region : plan.unknown_scratch) {
    Record("memory_blocker", label, region, "", "scratch", Number(scratch[region]));
  }

  std::vector<std::optional<al::SiteId>> definitions(plan.storage.size());
  for (al::TensorId tensor = 0; tensor < plan.tensor_backings.size(); ++tensor) {
    const auto backing = plan.tensor_backings[tensor];
    if (backing && !definitions[*backing]) definitions[*backing] = graph.tensors[tensor].defined_at;
  }
  // A recipe-local allocation without an SSA result still has a defining event.
  std::vector<std::vector<al::SiteId>> anchors(plan.region_events.size());
  for (const auto& event : plan.events) anchors[event.region].push_back(event.anchor);
  std::map<DomainSpace, const al::MemoryLimit*> by_domain;
  for (const auto& limit : limits) {
    by_domain.emplace(DomainSpace{limit.region, limit.space}, &limit);
    if (!limit.fixed_reservation) {
      Record("memory_blocker", label, limit.region, ir::MemorySpaceToString(limit.space), "c2v_ring", "");
    }
  }
  std::set<std::pair<DomainSpace, std::string_view>> reported;
  for (al::BufferId id = 0; id < plan.storage.size(); ++id) {
    const auto& storage = plan.storage[id];
    const DomainSpace key{storage.region, storage.space};
    const auto limit = by_domain.find(key);
    if (limit != by_domain.end() && limit->second->CoversExternalBacking(storage)) continue;
    auto site = definitions[id];
    if (!site && storage.first < anchors[storage.region].size())
      site = anchors[storage.region][storage.first];
    const auto report = [&](std::string_view evidence) {
      if (!reported.emplace(key, evidence).second) return;
      Record("memory_blocker", label, storage.region,
             storage.space ? ir::MemorySpaceToString(*storage.space) : "", evidence, Number(site));
    };
    if (!storage.space || !storage.bytes) report("storage");
    if (storage.unbounded_stage_storage) report("stage_storage");
    if (storage.first > storage.last || storage.last >= plan.region_events[storage.region])
      report("lifetime");
  }
}

std::string Precise(const std::optional<double>& value) {
  if (!value) return {};
  std::ostringstream text;
  text << std::setprecision(std::numeric_limits<double>::max_digits10) << *value;
  return text.str();
}

void DescribeLayoutIdentity(std::ostream& key, const b::layout::Representation& rep) {
  key << static_cast<int>(rep.space) << ':' << static_cast<int>(rep.block) << ':'
      << static_cast<int>(rep.scatter) << ':' << rep.fractal << ':' << rep.pitch_bytes << ':'
      << static_cast<int>(rep.pad) << ':' << static_cast<int>(rep.compact);
}

void DescribeRecipeIdentity(std::ostream& key, const b::layout::Recipe& recipe) {
  key << '$' << Number(recipe.output.bytes) << ':' << recipe.output.borrowed << ':'
      << Number(recipe.output.alias_argument) << ':' << recipe.proves_valid_access;
  for (const auto& action : recipe.actions) {
    key << '@' << static_cast<int>(action.kind) << ':' << static_cast<int>(action.lowering) << ':'
        << Number(action.argument) << ':' << static_cast<bool>(action.configured_result) << ':'
        << (action.borrowed_receipt ? ir::MemorySpaceToString(*action.borrowed_receipt) : "");
    if (action.execution_layout) DescribeLayoutIdentity(key, *action.execution_layout);
    if (action.call_template) {
      key << '!' << action.call_template->op_->name_;
      for (const auto& attr : action.call_template->attrs_) key << ':' << attr.first;
    }
    for (const auto& [name, value] : action.layout_kwargs) key << name << '=' << static_cast<int>(value);
  }
  if (recipe.temporaries) {
    key << '%';
    for (const auto& temporary : *recipe.temporaries) {
      key << static_cast<int>(temporary.space) << ':' << temporary.bytes << ':' << temporary.first_action
          << ':' << temporary.last_action << ':' << Number(temporary.adapted_argument) << ';';
    }
  }
  if (const auto& proof = recipe.changed_external_result) {
    key << '!' << proof->protocol << ':' << proof->reservation_bytes << ':' << proof->covered_bytes << ':'
        << proof->readable_bytes;
  }
  key << '!' << static_cast<bool>(recipe.preserved_external_result) << ':'
      << recipe.expanded_copy.has_value();
}

std::string ChoiceIdentity(const al::LayoutInstance& instance, size_t op, size_t choice) {
  const auto& binding = instance.Sites()[op];
  const auto& operation = instance.Numeric().operations[op];
  const auto& numeric = operation.choices[choice];
  const auto& site = instance.Analysis().sites[binding.site];
  std::ostringstream key;
  key << binding.site << '/' << operation.output << '/';
  DescribeLayoutIdentity(key, *instance.Layouts(operation.output)[numeric.output_layout]);
  for (size_t i = 0; i < numeric.inputs.size(); ++i) {
    const auto& port = numeric.inputs[i];
    const auto occurrence = binding.ports[i].occurrence;
    key << '/' << occurrence << ':' << site.uses[occurrence].slot << ':' << port.value << ':' << port.native
        << ':';
    DescribeLayoutIdentity(key, *instance.Layouts(port.value)[port.layout]);
  }
  DescribeRecipeIdentity(key, binding.choices[choice].recipe);
  return key.str();
}

using CapturedWork = std::vector<b::A5ActionWork>;

const void* CopyRecipeKey(const b::layout::Recipe& recipe) {
  if (recipe.expanded_copy) return recipe.expanded_copy->backing.get();
  return recipe.actions.empty() ? nullptr : recipe.actions.front().call_template.get();
}

// Capture checked backend work before candidate pruning. Matching within this
// build uses actual typed templates and ordered representations. A separate
// structural identity is used to compare independent builds for replay.
class A5WorkLedger {
 public:
  A5WorkLedger(std::string snapshot, b::A5LayoutPricing rates)
      : snapshot_(std::move(snapshot)), rates_(std::move(rates)) {}

  b::A5WorkCapture Recorder() {
    return {[this](const auto&, const auto& result, const auto& offer,
                   std::initializer_list<b::A5ActionWork> work) {
              offers_[result.get()].push_back({offer, work});
            },
            [this](const auto& recipe, std::initializer_list<b::A5ActionWork> work) {
              const auto key = CopyRecipeKey(recipe);
              if (!key) throw std::runtime_error("Captured copy has no typed recipe identity");
              // Keep templates alive even when the instance discards a candidate.
              copies_.emplace(key, RecordedCopy{recipe, work});
            }};
  }

  const CapturedWork* Offer(const al::LayoutInstance& instance, size_t op, size_t choice) const {
    const auto& binding = instance.Sites()[op].choices[choice].recipe;
    const auto& operation = instance.Numeric().operations[op];
    const auto& numeric = operation.choices[choice];
    const auto* result = instance.Analysis().tensors[operation.output].definition.get();
    const auto known = offers_.find(result);
    if (known == offers_.end()) return nullptr;
    for (const auto& entry : known->second) {
      const auto& candidate = entry.offer;
      if (!(candidate.output == *instance.Layouts(operation.output)[numeric.output_layout]) ||
          candidate.inputs.size() != numeric.inputs.size() ||
          candidate.recipe.actions.size() != binding.actions.size())
        continue;
      bool match = true;
      for (size_t i = 0; i < candidate.inputs.size(); ++i) {
        const auto& port = numeric.inputs[i];
        match &= candidate.inputs[i].layout == *instance.Layouts(port.value)[port.layout];
      }
      for (size_t i = 0; i < binding.actions.size(); ++i) {
        const auto& expected = candidate.recipe.actions[i];
        const auto& actual = binding.actions[i];
        match &= expected.kind == actual.kind && expected.lowering == actual.lowering &&
                 expected.argument == actual.argument && expected.call_template == actual.call_template &&
                 expected.configured_result == actual.configured_result;
      }
      if (match) return &entry.work;
    }
    return nullptr;
  }

  const CapturedWork* Copy(const b::layout::Recipe& recipe) const {
    const auto known = copies_.find(CopyRecipeKey(recipe));
    return known == copies_.end() ? nullptr : &known->second.work;
  }

  const std::string& Snapshot() const { return snapshot_; }

  void Report(std::string_view key, const CapturedWork* work, size_t step,
              const std::optional<b::layout::Estimate>& estimate, const al::LayoutRegion& region,
              std::optional<double> weighted) const {
    const auto* action = work && step < work->size() ? &work->at(step) : nullptr;
    const auto executions = region.PricingExecutions();
    Record("work_price", snapshot_, key, estimate ? Precise(estimate->setup_once) : "",
           estimate ? Precise(estimate->recurring_cycles) : "", Number(region.executions), Number(executions),
           Precise(weighted));
    if (!action) {
      Record("work_description", snapshot_, key, "unavailable");
      return;
    }
    const auto reconstructed = b::PriceA5ActionWork(*action, rates_);
    if (reconstructed.has_value() != estimate.has_value() ||
        (estimate &&
         (reconstructed->setup_once != estimate->setup_once ||
          reconstructed->recurring_cycles != estimate->recurring_cycles ||
          (weighted &&
           (!executions || *weighted != estimate->setup_once + *executions * estimate->recurring_cycles))))) {
      throw std::runtime_error("Captured A5 work does not recover the original price: " + std::string(key));
    }
    if (const auto* vector = std::get_if<b::A5VectorWork>(action)) {
      Record("work_description", snapshot_, key, vector->accesses ? "vector" : "vector_counts_only");
      ReportVector(key, "main", *vector);
    } else if (const auto* ordered = std::get_if<b::A5OrderedWork>(action)) {
      Record("work_description", snapshot_, key, "ordered_vector");
      ReportVector(key, "expansion", ordered->expansion);
      ReportVector(key, "arithmetic", ordered->arithmetic);
    } else if (const auto* fifo = std::get_if<b::A5FifoWork>(action)) {
      const auto& c = fifo->counts;
      Record("work_description", snapshot_, key, "fifo");
      Record("work_fifo", snapshot_, key, ir::MemorySpaceToString(fifo->source),
             ir::MemorySpaceToString(fifo->destination), ir::TileLayoutToString(fifo->source_block),
             ir::TileLayoutToString(fifo->destination_block), fifo->element_bytes, c.payload_bytes, c.bursts,
             c.blocks, c.source_gap_blocks, c.destination_gap_blocks, fifo->source_stride_bytes,
             fifo->destination_stride_bytes);
    } else {
      Record("work_description", snapshot_, key, "zero");
    }
  }

 private:
  void ReportVector(std::string_view key, std::string_view phase, const b::A5VectorWork& work) const {
    const auto& c = work.counts;
    Record("work_vector", snapshot_, key, phase, c.row_iterations, c.chunk_iterations, c.predicates,
           c.matrix_loads, c.row_loads, c.coefficient_loads, c.block_loads, c.gathers, c.scatters,
           c.arithmetic, c.scalar_operations, c.flat_stores, c.block_stores, c.index_generations,
           c.unstaggered_panel_addresses, c.selects, c.lane_rearrangements);
    if (!work.accesses) return;
    for (size_t i = 0; i < work.accesses->size; ++i) {
      const auto& a = work.accesses->groups[i];
      Record("work_issue", snapshot_, key, phase, i, Number(a.slot), a.slot ? "read" : "write",
             Name(a.mode,
                  {"contiguous", "gather", "scatter", "block", "broadcast", "deinterleave", "packed_half"}),
             a.element_bytes, a.issue_lanes, a.active_lanes, a.panels, a.stride_bytes, a.repetitions);
    }
  }

  struct RecordedOffer {
    b::layout::Offer offer;
    CapturedWork work;
  };
  struct RecordedCopy {
    b::layout::Recipe recipe;
    CapturedWork work;
  };
  std::string snapshot_;
  b::A5LayoutPricing rates_;
  std::unordered_map<const ir::Var*, std::vector<RecordedOffer>> offers_;
  std::unordered_map<const void*, RecordedCopy> copies_;
};

void ReportCapturedCopy(const al::LayoutInstance& instance, const A5WorkLedger& ledger,
                        const al::CopyPlacement& copy, const b::layout::Recipe& recipe, bool retained,
                        const std::vector<double>* weighted = nullptr) {
  const auto& [value, source, destination] = copy.conversion;
  const auto after = copy.placement.after;
  const auto& graph = instance.Analysis();
  const auto& tensor = graph.tensors[value];
  const auto& region = graph.regions[graph.sites[after].region];
  const auto* work = ledger.Copy(recipe);
  std::ostringstream identity;
  identity << value << '/' << tensor.defined_at << '/' << tensor.result_slot << '/' << after << '/'
           << retained << '/';
  DescribeLayoutIdentity(identity, *instance.Layouts(value)[source]);
  identity << '/';
  DescribeLayoutIdentity(identity, *instance.Layouts(value)[destination]);
  if (const auto& proof = copy.external_source) {
    identity << '!' << proof->protocol << ':' << proof->reservation_bytes << ':' << proof->covered_bytes
             << ':' << proof->readable_bytes;
  }
  DescribeRecipeIdentity(identity, recipe);
  const auto prefix = (retained ? "retained/" : "copy/") + std::to_string(value) + "/" +
                      std::to_string(source) + "/" + std::to_string(destination) + "/" +
                      std::to_string(after);
  for (size_t step = 0; step < recipe.actions.size(); ++step) {
    const auto key = prefix + "/" + std::to_string(step);
    Record("work_conversion", ledger.Snapshot(), key, value, tensor.defined_at, tensor.result_slot, source,
           destination, after, retained, step, identity.str());
    ledger.Report(key, work, step, recipe.actions[step].estimate, region,
                  weighted ? std::optional{weighted->at(step)} : std::nullopt);
  }
}

void ReportVectorWork(al::SiteId site, size_t choice, std::string_view step, const b::A5VectorCounts& work) {
  Record("pointwise_work", site, choice, step, work.row_iterations, work.chunk_iterations, work.predicates,
         work.matrix_loads, work.row_loads, work.coefficient_loads, work.gathers, work.arithmetic,
         work.scalar_operations, work.flat_stores, work.block_stores, work.index_generations,
         work.unstaggered_panel_addresses, work.selects, work.lane_rearrangements, work.block_loads);
}

void ReportPointwiseChoice(const al::LayoutInstance& instance, const b::Backend& target, al::OpId op,
                           size_t choice) {
  const auto& binding = instance.Sites()[op];
  const auto& operation = instance.Numeric().operations[op];
  const auto& selected = operation.choices[choice];
  const auto& action = binding.choices[choice].recipe.actions.back();
  const auto& graph = instance.Analysis();
  const auto& site = graph.sites[binding.site];
  const auto call = ir::As<ir::Call>(site.invocation);
  if (!call || !binding.execution || !site.access ||
      !std::holds_alternative<ir::PointwiseSiteAccess>(*site.access) ||
      action.kind != b::layout::WorkKind::Pointwise) {
    return;
  }
  const auto report_layout = [&](std::string_view tag, size_t slot, al::ValueId value, size_t layout) {
    const auto& shape = graph.tensors[value].descriptor;
    const auto& representation = *instance.Layouts(value)[layout];
    Record(tag, binding.site, choice, slot, value, pypto::DataTypeToString(shape->dtype_),
           Shape(shape->shape_), Shape(ir::GetValidShape(shape)),
           ir::MemorySpaceToString(representation.space), ir::TileLayoutToString(representation.block),
           ir::TileLayoutToString(representation.scatter), representation.fractal, representation.pitch_bytes,
           ir::CompactModeToString(representation.compact));
  };
  report_layout("pointwise_output", 0, operation.output, selected.output_layout);
  for (size_t i = 0; i < selected.inputs.size(); ++i) {
    const auto slot = site.uses[binding.ports[i].occurrence].slot;
    report_layout("pointwise_input", slot, selected.inputs[i].value, selected.inputs[i].layout);
  }
  if (action.configured_result) {
    std::vector<std::pair<size_t, b::layout::Representation>> nz_inputs;
    for (size_t i = 0; i < selected.inputs.size(); ++i) {
      const auto& input = selected.inputs[i];
      if (input.layout == 0) continue;
      const auto slot = site.uses[binding.ports[i].occurrence].slot;
      nz_inputs.emplace_back(slot, *instance.Layouts(input.value)[input.layout]);
    }
    const auto typed = b::BindA5PointwiseLayouts(call, action.configured_result, nz_inputs);
    if (typed) {
      if (const auto match = b::MatchConfiguredPointwise(target, typed, *binding.execution)) {
        ReportVectorWork(binding.site, choice, "configured", match->work);
      }
    }
  } else if (const auto model = b::AnalyzePointwise(target, call, ir::As<ir::TileType>(call->GetType()));
             model && model->ordinary_legal && model->native_work) {
    if (const auto& expansion = model->native_work->expansion) {
      ReportVectorWork(binding.site, choice, "expansion", *expansion);
    }
    ReportVectorWork(binding.site, choice, "arithmetic", model->native_work->arithmetic);
  }
}

void ReportChoices(const al::LayoutInstance& instance, const b::Backend& target,
                   const al::Assignment* selected, bool include_demands = false,
                   const A5WorkLedger* ledger = nullptr) {
  const auto& baseline = *instance.Baseline();
  for (size_t i = 0; i < instance.Sites().size(); ++i) {
    const auto& site = instance.Sites()[i];
    for (size_t j = 0; j < site.choices.size(); ++j) {
      const auto& recipe = site.choices[j].recipe;
      const auto& numeric = instance.Numeric().operations[i].choices[j];
      Record("choice", site.site, j, baseline[i] == j, selected && (*selected)[i] == j, numeric.output_layout,
             numeric.cost, Number(recipe.output.bytes), Number(recipe.output.alias_argument),
             recipe.output.borrowed, recipe.temporaries ? std::to_string(recipe.temporaries->size()) : "");
      if (ledger) Record("binding_identity", site.site, j, ChoiceIdentity(instance, i, j));
      if (include_demands) {
        for (const auto& input : numeric.inputs) {
          Record("demand", site.site, j, input.value, input.layout, input.native);
        }
      }
      const auto* captured = ledger ? ledger->Offer(instance, i, j) : nullptr;
      for (size_t step = 0; step < recipe.actions.size(); ++step) {
        const auto& action = recipe.actions[step];
        Record("action", site.site, j, step,
               Name(action.kind, {"pointwise", "transfer", "repack", "copy", "view"}),
               action.call_template && action.lowering != b::layout::Lowering::Configured
                   ? "typed_call"
                   : Name(action.lowering, {"explicit", "keep_original", "configured"}),
               Number(action.argument), action.lowering == b::layout::Lowering::Configured,
               site.choices[j].weighted_cycles[step]);
        if (ledger) {
          const auto key =
              "action/" + std::to_string(site.site) + "/" + std::to_string(j) + "/" + std::to_string(step);
          const auto& analysis = instance.Analysis();
          Record("work_action", ledger->Snapshot(), key, site.site, j, step);
          ledger->Report(key, captured, step, action.estimate,
                         analysis.regions[analysis.sites[site.site].region],
                         site.choices[j].weighted_cycles[step]);
        }
        if (action.estimate) {
          Record("action_estimate", site.site, j, step, action.estimate->setup_once,
                 action.estimate->recurring_cycles);
        }
      }
      ReportPointwiseChoice(instance, target, i, j);
    }
  }
  for (const auto& copy : instance.Copies()) {
    if (ledger)
      ReportCapturedCopy(instance, *ledger, copy, copy.recipe.recipe, false, &copy.recipe.weighted_cycles);
    Record("copy", copy.conversion.value, copy.conversion.source, copy.conversion.target,
           copy.placement.after, Number(copy.placement.executions), Number(copy.recipe.recipe.output.bytes),
           copy.recipe.recipe.actions.front().lowering == b::layout::Lowering::Configured);
    if (include_demands) {
      double cycles = 0;
      for (const auto cost : copy.recipe.weighted_cycles) cycles += cost;
      Record("copy_cost", copy.conversion.value, copy.conversion.source, copy.conversion.target, cycles);
    }
    if (const auto& proof = copy.external_source) {
      const auto& temporaries = copy.recipe.recipe.temporaries;
      std::optional<uint64_t> scratch;
      if (temporaries) {
        scratch = 0;
        for (const auto& temporary : *temporaries) *scratch += temporary.bytes;
      }
      Record("borrowed_copy", copy.conversion.value, copy.conversion.source, copy.conversion.target,
             proof->protocol, proof->reservation_bytes, proof->covered_bytes, proof->readable_bytes,
             copy.recipe.weighted_cycles.front(), Number(scratch));
    }
  }
  for (const auto& copy : instance.RetainedCopies()) {
    if (ledger) ReportCapturedCopy(instance, *ledger, copy, *copy.recipe, true);
    const auto& [value, source, target_layout] = copy.conversion;
    const auto anchor = copy.placement.after;
    const std::optional<double> absent_cost;
    Record("retained_copy", value, source, target_layout, anchor, copy.readers.size(),
           Number(copy.recipe->output.bytes), Number(absent_cost));
    for (const auto& action : copy.recipe->actions) {
      Record("retained_copy_work", value, source, target_layout,
             Name(action.kind, {"pointwise", "transfer", "repack", "copy", "view"}), Number(absent_cost));
    }
    for (const auto& temporary : *copy.recipe->temporaries) {
      Record("retained_copy_scratch", value, source, target_layout, temporary.bytes, temporary.first_action,
             temporary.last_action);
    }
    if (const auto& proof = copy.external_source) {
      // The physical copy is now the release. Report the original release
      // occurrence as well so the retained proof can be audited.
      const auto original = copy.readers.front();
      Record("retained_copy_external", value, source, target_layout, proof->protocol,
             proof->reservation_bytes, proof->covered_bytes, proof->readable_bytes, original.site,
             original.occurrence, anchor, Number(absent_cost));
    }
  }
}

void ReportPlans(const al::LayoutInstance& instance, const b::Backend& target, const A5WorkLedger* ledger) {
  if (!instance.Baseline()) return;
  const auto& baseline = *instance.Baseline();
  const auto raw_limits = al::LayoutMemoryLimits(instance, target);
  const auto limits = CoverageMemoryLimits(instance, target, raw_limits);
  const auto constraints = al::BuildLayoutMemoryConstraints(instance, target);
  ReportLimitScopes(instance, constraints, raw_limits, limits);
  const auto& declared = instance.OrdinaryPlan();
  ReportCapacity("declared", declared, limits);
  ReportMemoryBlockers("declared", instance, declared, limits);
  const auto winner = al::Solve(constraints.Numeric(instance), al::Algorithm::Auto, {}, baseline);
  Record("solve", Error(winner.error), winner.Feasible(), winner.score.violations,
         winner.stats.initial_cost_cycles, winner.score.cycles, winner.stats.termination_reason);
  if (winner.Feasible()) {
    const auto selected = instance.Resolve(winner.choices);
    ReportCapacity("probe_selected", selected, limits);
    ReportMemoryBlockers("probe_selected", instance, selected, limits);
  }
  ReportChoices(instance, target, winner.Feasible() ? &winner.choices : nullptr, false, ledger);

  const auto checked = al::SolveLayout(instance, constraints.Numeric(instance), constraints);
  Record("capacity_solve", Error(checked.error), checked.Feasible(), checked.score.violations,
         checked.stats.initial_cost_cycles, checked.score.cycles, checked.stats.termination_reason);
  if (checked.Feasible()) {
    for (al::OpId op = 0; op < checked.choices.size(); ++op) {
      Record("capacity_choice", instance.Sites()[op].site, checked.choices[op]);
    }
  }
}

size_t ParseIndex(std::string_view text) {
  size_t value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size()) {
    throw std::invalid_argument("Invalid site or choice index: " + std::string(text));
  }
  return value;
}

// Give selected source definitions asymmetric NZ availability while keeping
// their flat path. Both executable offers and copy targets obey the same
// restriction, so the ordinary solver can compare the remaining assignments.
b::A5LayoutPricing ParseRateProfile(std::string_view text) {
  b::A5LayoutPricing result;
  if (text == "default") return result;
  const std::map<std::string_view, std::optional<double>*> fields = {
      {"vector.invocation", &result.vector.invocation},
      {"vector.row_loop", &result.vector.row_loop},
      {"vector.chunk_loop", &result.vector.chunk_loop},
      {"vector.predicate", &result.vector.predicate},
      {"vector.load", &result.vector.load},
      {"vector.gather", &result.vector.gather},
      {"vector.arithmetic", &result.vector.arithmetic},
      {"vector.flat_store", &result.vector.flat_store},
      {"vector.block_store", &result.vector.block_store},
      {"vector.index_generation", &result.vector.index_generation},
      {"vector.unstaggered_panel_address", &result.vector.unstaggered_panel_address},
      {"vector.scatter", &result.vector.scatter},
      {"vector.scalar_arithmetic", &result.vector.scalar_arithmetic},
      {"vector.select", &result.vector.select},
      {"vector.lane_rearrangement", &result.vector.lane_rearrangement},
      {"vector.block_load", &result.vector.block_load},
      {"fifo.invocation", &result.fifo.invocation},
      {"fifo.burst", &result.fifo.burst},
      {"fifo.block", &result.fifo.block},
      {"fifo.source_gap", &result.fifo.source_gap},
      {"fifo.destination_gap", &result.fifo.destination_gap}};
  std::set<std::string_view> seen;
  while (true) {
    const auto comma = text.find(',');
    const auto entry = text.substr(0, comma);
    const auto equals = entry.find('=');
    const auto name = entry.substr(0, equals);
    auto field = fields.find(name);
    if (equals == entry.npos || field == fields.end() || !seen.insert(name).second) {
      throw std::invalid_argument("Unknown, malformed or duplicate A5 rate: " + std::string(entry));
    }
    const auto value = entry.substr(equals + 1);
    if (value == "none") {
      field->second->reset();
    } else {
      double rate = 0;
      const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), rate);
      if (error != std::errc{} || end != value.data() + value.size() || !std::isfinite(rate) || rate < 0) {
        throw std::invalid_argument("Invalid A5 rate: " + std::string(entry));
      }
      *field->second = rate;
    }
    if (comma == text.npos) break;
    text.remove_prefix(comma + 1);
  }
  return result;
}

void RestrictPointwiseSourcePitches(b::LayoutImplementation& implementation, int count, char** overrides) {
  if (count == 0) return;
  std::map<std::string, ir::CompactMode> pitches;
  for (int i = 0; i < count; ++i) {
    const std::string_view item = overrides[i];
    const auto separator = item.find('=');
    if (separator == 0 || separator == item.npos) throw std::invalid_argument("Expected SOURCE=plain|padded");
    const auto pitch = item.substr(separator + 1);
    if ((pitch != "plain" && pitch != "padded") ||
        !pitches
             .emplace(item.substr(0, separator),
                      pitch == "plain" ? ir::CompactMode::null : ir::CompactMode::row_plus_one)
             .second) {
      throw std::invalid_argument("Invalid or duplicate source pitch restriction");
    }
  }
  const auto permits = [pitches = std::move(pitches)](const ir::VarPtr& source,
                                                      const b::layout::Representation& result) {
    if (!source || result.scatter != ir::TileLayout::row_major) return true;
    const auto pitch = pitches.find(source->name_hint_);
    return pitch == pitches.end() || pitch->second == result.compact;
  };
  implementation.DescribeOperation = [describe = implementation.DescribeOperation, permits](
                                         const auto& call, const auto& result, const auto& facts) {
    auto description = describe(call, result, facts);
    auto& offers = description.offers;
    offers.erase(
        std::remove_if(offers.begin(), offers.end(),
                       [&](const auto& offer) { return !offer.declared && !permits(result, offer.output); }),
        offers.end());
    return description;
  };
  implementation.DescribeConversion = [describe = implementation.DescribeConversion, permits](
                                          const auto& facts, const auto& from, const auto& to,
                                          const auto& placement) {
    return permits(placement.source, to) ? describe(facts, from, to, placement) : std::nullopt;
  };
}

al::Assignment ForceChoices(const al::LayoutInstance& instance, int count, char** overrides) {
  auto choices = *instance.Baseline();
  std::vector<std::optional<size_t>> ops(instance.Analysis().sites.size());
  for (size_t op = 0; op < instance.Sites().size(); ++op) ops[instance.Sites()[op].site] = op;
  std::vector<bool> seen(choices.size());
  for (int i = 0; i < count; ++i) {
    const std::string_view item = overrides[i];
    const auto separator = item.find('=');
    if (separator == item.npos) throw std::invalid_argument("Expected SITE=CHOICE");
    const auto site = ParseIndex(item.substr(0, separator));
    const auto choice = ParseIndex(item.substr(separator + 1));
    if (site >= ops.size() || !ops[site]) {
      throw std::invalid_argument("Site has no selectable binding: " + std::to_string(site));
    }
    const auto op = *ops[site];
    if (seen[op] || choice >= instance.Sites()[op].choices.size() ||
        choice > std::numeric_limits<uint16_t>::max()) {
      throw std::invalid_argument("Duplicate site or out-of-range choice: " + std::string(item));
    }
    seen[op] = true;
    choices[op] = static_cast<uint16_t>(choice);
  }
  return choices;
}

al::LayoutSearchScore ScoreAssignment(const al::Problem& problem, const al::Assignment& choices) {
  al::detail::IndexedProblem indexed;
  const auto error = indexed.Build(problem);
  if (error != al::SolveError::None || !indexed.Contains(choices)) {
    throw std::runtime_error("Invalid numeric problem or assignment");
  }
  const auto score = al::detail::IncrementalState(indexed, choices).SearchCost();
  if (score.violations != 0 || !std::isfinite(score.cycles)) {
    throw std::runtime_error("Assignment violates numeric layout constraints");
  }
  return score;
}

// Use the real executable recipes and edge bindings. Change only test
// coefficients and the Vec budget in the numeric problem sent to search.
al::Problem RepriceCubeDelivery(const al::LayoutInstance& instance, al::LayoutMemoryConstraints& constraints,
                                char** options) {
  if (instance.Sites().size() != 1 || instance.Copies().size() != 1) {
    throw std::invalid_argument("Expected one selectable receipt and one ordinary repair");
  }
  auto problem = constraints.Numeric(instance);
  auto& operation = problem.operations.front();
  const auto ordinary = instance.Baseline()->front();
  const auto& binding = instance.Sites().front();
  const auto& copy = instance.Copies().front();
  if (operation.choices.size() != 2 || !copy.external_source || !instance.HasOrdinaryCopy(0) ||
      copy.conversion.value != operation.output ||
      copy.conversion.source != operation.choices[ordinary].output_layout ||
      !binding.choices[1 - ordinary].recipe.changed_external_result ||
      copy.conversion.target != operation.choices[1 - ordinary].output_layout) {
    throw std::invalid_argument("Expected the two checked endpoints of an ordinary borrowed repair");
  }
  operation.choices[ordinary].cost = static_cast<double>(ParseIndex(options[0]));
  operation.choices[1 - ordinary].cost = static_cast<double>(ParseIndex(options[1]));
  auto& value = problem.values[operation.output];
  const auto source = copy.conversion.source;
  const auto destination = copy.conversion.target;
  value.conversion_costs.at(source * value.boundary_counts.size() + destination) =
      static_cast<double>(ParseIndex(options[2]));

  const auto budget = ParseIndex(options[3]);
  const auto region = instance.Analysis().sites[binding.site].region;
  const auto limit =
      std::find_if(constraints.limits.begin(), constraints.limits.end(), [&](const auto& known) {
        return known.region == constraints.roots[region] && known.space == ir::MemorySpace::Vec;
      });
  if (limit == constraints.limits.end()) throw std::invalid_argument("Missing receipt Vec capacity");
  if (budget != 0) limit->bytes = budget;
  return problem;
}

void RetryCubeDelivery(const ir::ProgramPtr& program, const b::Backend& target, bool buffer,
                       const std::string& output, const std::string& function) {
  b::BackendLoweringOptions options;
  options.enable_buffer_ir = buffer;
  options.enable_auto_layout = true;
  ir::PassPipeline backend_pipeline;
  target.PopulateLoweringPasses(backend_pipeline, options);
  ir::PassPipeline prefix;
  std::optional<ir::Pass> allocate;
  bool after_selection = false;
  for (const auto& pass : backend_pipeline.GetPasses()) {
    if (pass.GetName() == "AutoLayout") {
      after_selection = true;
      continue;
    }
    if (!after_selection) continue;
    if (pass.GetName() == "AllocateMemoryAddr") {
      allocate = pass;
      break;
    }
    prefix.AddPass(pass);
  }
  if (!allocate) throw std::runtime_error("Missing Ascend allocation preflight");

  size_t checks = 0;
  const auto select = ir::pass::AutoLayoutWithPreflight(
      &target, [&](const ir::ProgramPtr& candidate) -> std::optional<ir::pass::LayoutPreflightFailure> {
        const ir::ScopedSilentPassContext context(ir::PassContext::Current());
        const auto lowered = prefix.Run(candidate);
        // Run the actual allocation on both paths. Simulate an allocator
        // rejection on the first valid result to exercise Group-to-AIV
        // attribution and local recovery without a target-capacity override.
        (void)(*allocate)(lowered);
        ++checks;
        if (checks != 1) return std::nullopt;
        const auto aiv = lowered->GetFunction(function + "_aiv");
        if (!aiv || aiv->func_type_ != ir::FunctionType::AIV) {
          throw std::runtime_error("Missing expanded C2V consumer");
        }
        return ir::pass::LayoutPreflightFailure{{ir::MemorySpace::Vec, aiv->name_}, lowered};
      });
  const auto selected = select(program);
  ir::serialization::SerializeToFile(selected, output);
  Record("preflight", checks, selected == program,
         selected->GetFunction(function) == program->GetFunction(function));
}

void Materialize(const al::LayoutInstance& instance, const b::Backend& target, const std::string& output,
                 std::string_view selection, int override_count, char** overrides,
                 const A5WorkLedger* ledger = nullptr) {
  if (!instance.Baseline()) throw std::runtime_error("Missing declared assignment");
  const auto& baseline = *instance.Baseline();
  auto constraints = al::BuildLayoutMemoryConstraints(instance, target);
  const auto& limits = constraints.limits;
  if (ledger) {
    for (const auto& limit : limits) {
      Record("replay_limit", limit.region, ir::MemorySpaceToString(limit.space), limit.bytes,
             Number(limit.fixed_reservation), limit.external_storage_is_local);
      for (const auto* backing : limit.covered_external_backings) {
        Record("replay_reservation_member", limit.region, ir::MemorySpaceToString(limit.space),
               backing->name_hint_);
      }
    }
    for (size_t site = 0; site < constraints.pinned_sites.size(); ++site) {
      if (constraints.pinned_sites[site]) Record("replay_pin", site);
    }
    for (const auto& boundary : instance.Boundaries()) {
      std::ostringstream repr;
      const auto& input = boundary.demand;
      DescribeLayoutIdentity(repr, *instance.Layouts(input.value)[input.layout]);
      Record("replay_boundary", boundary.use.site, boundary.use.occurrence, input.value, repr.str(),
             input.native, boundary.rebind);
    }
  }
  if (selection == "unpriced-fallback") {
    const auto& graph = instance.Analysis();
    std::vector<bool> restore(graph.regions.size());
    for (al::RegionId id = 0; id < graph.regions.size(); ++id) {
      if (!graph.regions[id].enclosing_site && graph.regions[id].function->name_ == overrides[0])
        restore[id] = true;
    }
    if (std::none_of(restore.begin(), restore.end(), [](bool root) { return root; })) {
      throw std::invalid_argument("Unknown function for ordinary fallback");
    }
    constraints.RestrictToOrdinaryRoots(instance, restore);
  }
  const auto problem = selection == "delivery" ? RepriceCubeDelivery(instance, constraints, overrides)
                                               : constraints.Numeric(instance);
  auto choices = baseline;
  if (selection == "solver" || selection == "delivery" || selection == "unpriced" ||
      selection == "unpriced-fallback" || selection == "pointwise") {
    const auto winner = al::SolveLayout(instance, problem, constraints);
    if (!winner.Feasible()) {
      throw std::runtime_error("No feasible solver assignment: " + std::string(Error(winner.error)));
    }
    choices = winner.choices;
  } else if (selection == "forced") {
    choices = ForceChoices(instance, override_count, overrides);
  }

  // Resolve proves each read, copy placement and lifetime. Check the numeric
  // assignment separately because forcing choices bypasses the solver.
  const auto score = ScoreAssignment(problem, choices);
  const auto plan = instance.Resolve(choices);
  if (plan.error != al::SolveError::None) {
    throw std::runtime_error("Cannot resolve selected assignment: " + std::string(Error(plan.error)));
  }
  if (!constraints.RespectsPinnedDomains(instance, plan)) {
    throw std::runtime_error("Selected assignment changes a pinned allocation domain");
  }
  for (const auto& region : plan.MemoryRegions(limits)) {
    const auto capacity = al::CheckCapacity(region);
    if (capacity.error != al::SolveError::None) {
      throw std::runtime_error("Cannot prove selected assignment capacity: " +
                               std::string(Error(capacity.error)));
    }
  }
  const auto result = al::MaterializeLayout(instance, plan, target, nullptr, &limits);
  if (!result || !*result) throw std::runtime_error("Materializer rejected the selected assignment");
  ir::serialization::SerializeToFile(*result, output);

  Record("selection", selection, score.violations, score.cycles);
  ReportCapacity(selection, plan, limits);
  for (const auto& limit : limits) {
    if (limit.space == ir::MemorySpace::Vec) {
      Record("reserve_c2v", selection, limit.region, Number(limit.fixed_reservation));
    }
  }
  ReportChoices(instance, target, &choices, true, ledger);
  std::vector<std::optional<size_t>> copy_bindings(plan.storage.size());
  for (const auto& copy : plan.copies) {
    const auto& storage = plan.storage[copy.backing];
    copy_bindings[copy.backing] = copy.binding;
    Record("selected_copy", copy.binding, copy.backing, copy.users.size());
    Record("selected_copy_storage", copy.binding, storage.first, storage.last);
  }
  for (const auto& read : plan.reads) {
    if (const auto binding = copy_bindings[read.backing]) {
      Record("selected_copy_read", *binding, read.use.site, read.use.occurrence,
             plan.events[read.event].time);
    }
  }
}

}  // namespace

int RunAutoLayoutCoverage(int argc, char** argv) {
  try {
    const std::string_view command = argc > 1 ? argv[1] : "";
    const bool materialize = command == "--materialize";
    const bool coverage = command == "--coverage";
    if (!(materialize && argc >= 8) && !(coverage && argc >= 4 && argc <= 6)) {
      throw std::invalid_argument(
          "Usage: pypto_auto_layout_instance_test --coverage Ascend910|Ascend950 INPUT.msgpack "
          "[PyPTO|PtoAS|DsaRP] [buffer|tile]\n"
          "       pypto_auto_layout_instance_test --materialize Ascend910|Ascend950 INPUT.msgpack "
          "PyPTO|PtoAS|DsaRP buffer|tile OUTPUT.msgpack declared|solver|forced [SITE=CHOICE ...]\n"
          "       Test selections: delivery ND_CYCLES DN_CYCLES COPY_CYCLES VEC_BYTES (0 uses target "
          "capacity), "
          "retry FUNCTION, unpriced, unpriced-ordinary, unpriced-fallback FUNCTION, or "
          "pointwise LOAD BLOCK_LOAD [SOURCE=plain|padded ...] (use 'none' for a missing BLOCK_LOAD "
          "estimate)");
    }
    const std::string_view target_name = argv[2];
    const std::string_view planner_name = argc >= 5 ? argv[4] : "PyPTO";
    const std::string_view mode = argc >= 6 ? argv[5] : "buffer";
    const std::string_view selection = materialize ? argv[7] : "";
    const bool forced = selection == "forced" && argc > 8;
    const bool unforced = (selection == "declared" || selection == "solver") && argc == 8;
    const bool delivery = selection == "delivery" && argc == 12;
    const bool retry = selection == "retry" && argc == 9 && planner_name == "PyPTO";
    const bool unpriced = target_name == "Ascend950" &&
                          (((selection == "unpriced" || selection == "unpriced-ordinary") && argc == 8) ||
                           (selection == "unpriced-fallback" && argc == 9));
    const bool pointwise = target_name == "Ascend950" && selection == "pointwise" && argc >= 10;
    const bool profile = target_name == "Ascend950" && selection == "profile" && argc >= 10;
    if (materialize && !forced && !unforced && !delivery && !retry && !unpriced && !pointwise && !profile) {
      throw std::invalid_argument("Invalid materialization selection or arguments");
    }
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
    if (!program) throw std::invalid_argument("Expected a post-NormalizeCubeToVecReceipts Program");
    ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::PrePipeline, {}, planner,
                            false, ir::kDefaultRuntimeKind, mode == "buffer");
    const ActiveContext active(context);
    if (retry) {
      RetryCubeDelivery(program, target, mode == "buffer", argv[6], argv[8]);
      return 0;
    }
    if (unpriced) {
      const UnpricedStoreBackend without_estimate(target);
      if (selection == "unpriced-ordinary") {
        auto functions = program->functions_;
        for (auto& [symbol, function] : functions) {
          if (ir::IsInCoreType(function->func_type_)) {
            function = ir::ResolveFunctionBackendLayouts(function, without_estimate);
          }
        }
        ir::serialization::SerializeToFile(
            std::make_shared<ir::Program>(std::move(functions), program->name_, program->span_), argv[6]);
        return 0;
      }
      const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(program), without_estimate, true);
      ReportSites(instance, target);
      Materialize(instance, without_estimate, argv[6], selection, argc - 8, argv + 8);
      return 0;
    }
    if (profile) {
      const auto rates = ParseRateProfile(argv[8]);
      const std::string_view strategy = argv[9];
      if (((strategy == "declared" || strategy == "solver") && argc != 10) ||
          (strategy == "forced" && argc == 10) ||
          (strategy != "declared" && strategy != "solver" && strategy != "forced")) {
        throw std::invalid_argument("Invalid profile materialization strategy");
      }
      A5WorkLedger ledger(argv[3], rates);
      const auto capture = ledger.Recorder();
      const auto implementation = b::MakeAscendLayoutImplementation(target, rates, &capture);
      const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(program), implementation, true);
      std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
      Record("rate_profile", argv[3], argv[8]);
      ReportSites(instance, target);
      Materialize(instance, target, argv[6], strategy, argc - 10, argv + 10, &ledger);
      return 0;
    }
    if (pointwise) {
      b::A5LayoutPricing rates;
      rates.vector.load = std::stod(argv[8]);
      if (std::string_view(argv[9]) == "none") {
        rates.vector.block_load.reset();
      } else {
        rates.vector.block_load = std::stod(argv[9]);
      }
      A5WorkLedger ledger(argv[3], rates);
      const auto capture = ledger.Recorder();
      auto implementation = b::MakeAscendLayoutImplementation(target, rates, &capture);
      RestrictPointwiseSourcePitches(implementation, argc - 10, argv + 10);
      const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(program), implementation, true);
      std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
      ReportSites(instance, target);
      Materialize(instance, target, argv[6], selection, argc - 8, argv + 8, &ledger);
      return 0;
    }
    A5WorkLedger ledger(argv[3], {});
    const auto capture = ledger.Recorder();
    const auto implementation = b::MakeAscendLayoutImplementation(target, {}, &capture);
    const auto instance = al::BuildLayoutInstance(al::AnalyzeLayout(program), implementation, true);

    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
    Record("program", target_name, target.GetTargetName(), planner_name, mode,
           instance.Analysis().sites.size(), instance.Baseline().has_value(), instance.Sites().size(),
           instance.PhysicalCopyCount());
    ReportSites(instance, target);
    if (materialize) {
      Materialize(instance, target, argv[6], selection, argc - 8, argv + 8, &ledger);
    } else {
      ReportPlans(instance, target, &ledger);
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "AutoLayout coverage probe failed: " << error.what() << '\n';
    return 1;
  }
}
