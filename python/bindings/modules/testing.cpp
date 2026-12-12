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

/**
 * @file testing.cpp
 * @brief Implementation of Python bindings for testing utilities
 *
 * This module provides internal testing utilities that should not be used
 * in production code. It is exposed as pypto.testing in Python.
 */

#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>    // IWYU pragma: keep (nanobind type caster)
#include <nanobind/stl/pair.h>        // IWYU pragma: keep (nanobind type caster)
#include <nanobind/stl/shared_ptr.h>  // NOLINT(misc-include-cleaner) -- registers shared_ptr casters
#include <nanobind/stl/string.h>      // NOLINT(misc-include-cleaner) -- registers std::string casters
#include <nanobind/stl/tuple.h>       // IWYU pragma: keep (nanobind type caster)
#include <nanobind/stl/vector.h>      // IWYU pragma: keep (nanobind type caster)

#include <any>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "../module.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/core_affinity_kind.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/span.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/dynamic_store_prototype.h"
#include "pypto/ir/transforms/dsa/memref_dsa_adapter.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/lifetime_analysis.h"
#include "pypto/ir/type.h"

namespace nb = nanobind;

namespace pypto {
namespace python {

/// Validate malformed registrations without installing them in the singleton.
/// This exercises the exact checks used by registry creation and import.
void ValidateBufferOpContractForTesting(
    ir::OpIRStage stage, std::optional<size_t> arity, const std::vector<ir::ExprPtr>& args,
    const ir::TypePtr& result_type,
    const std::vector<std::tuple<size_t, bool, ir::BufferAccess, ir::BufferAccess>>& effects,
    const std::vector<std::tuple<size_t, ir::BufferResultBehavior, std::optional<size_t>>>& results,
    bool internal_only) {
  ir::OpRegistryEntry entry;
  entry.set_ir_stage(stage).set_internal_only(internal_only).no_argument();
  if (arity.has_value()) entry.set_output_arity(*arity);
  for (size_t i = 0; i < args.size(); ++i) entry.add_argument(std::to_string(i), "Test argument");
  for (const auto& [index, non_memory, data, metadata] : effects) {
    if (non_memory) {
      CHECK(data == ir::BufferAccess::None && metadata == ir::BufferAccess::None)
          << "A non-memory operand cannot declare memory effects";
      entry.set_buffer_non_memory_arg(index);
    } else {
      entry.set_buffer_arg_effect(index, data, metadata);
    }
  }
  for (const auto& [index, behavior, alias_arg] : results) {
    entry.set_buffer_result_behavior(index, behavior, alias_arg);
  }
  entry.ValidateIRStage();
  entry.ValidateCall(args, result_type, ir::Span::unknown());
}

/// Exercise typing-mode registration failures without modifying the singleton.
void ValidateOpTypeRegistrationForTesting(ir::OpIRStage stage, bool internal_only,
                                          const std::vector<std::string>& typing_modes) {
  ir::OpRegistryEntry entry;
  entry.set_ir_stage(stage).set_internal_only(internal_only).no_argument();
  if (stage == ir::OpIRStage::Buffer) {
    entry.set_output_arity(0).set_buffer_result_behavior(ir::BufferResultBehavior::None);
  }
  for (const auto& mode : typing_modes) {
    if (mode == "deduced") {
      entry.f_deduce_type(
          [](const std::vector<ir::ExprPtr>&, const std::vector<std::pair<std::string, std::any>>&) {
            return ir::GetVoidType();
          });
    } else if (mode == "explicit") {
      entry.f_validate_explicit_type([](const std::vector<ir::ExprPtr>&,
                                        const std::vector<std::pair<std::string, std::any>>&,
                                        const ir::TypePtr&) {});
    } else {
      CHECK(false) << "Unknown test typing mode '" << mode << "'";
    }
  }
  entry.ValidateIRStage();
}

// ============================================================================
// Helper functions to demonstrate error raising from C++
// ============================================================================

/**
 * @brief Raise a ValueError from C++ for testing purposes
 * @param message Error message to include in the exception
 */
[[noreturn]] void raise_value_error(const std::string& message) { throw pypto::ValueError(message); }

/**
 * @brief Raise a TypeError from C++ for testing purposes
 * @param message Error message to include in the exception
 */
[[noreturn]] void raise_type_error(const std::string& message) { throw pypto::TypeError(message); }

/**
 * @brief Raise a RuntimeError from C++ for testing purposes
 * @param message Error message to include in the exception
 */
[[noreturn]] void raise_runtime_error(const std::string& message) { throw pypto::RuntimeError(message); }

/**
 * @brief Raise a NotImplementedError from C++ for testing purposes
 * @param message Error message to include in the exception
 */
[[noreturn]] void raise_not_implemented_error(const std::string& message) {
  throw pypto::NotImplementedError(message);
}

/**
 * @brief Raise an IndexError from C++ for testing purposes
 * @param message Error message to include in the exception
 */
[[noreturn]] void raise_index_error(const std::string& message) { throw pypto::IndexError(message); }

/**
 * @brief Raise a generic Error from C++ for testing purposes
 * @param message Error message to include in the exception
 */
[[noreturn]] void raise_generic_error(const std::string& message) { throw pypto::Error(message); }

/**
 * @brief Raise an AssertionError from C++ for testing purposes
 * @param message Error message to include in the exception
 */
[[noreturn]] void raise_assertion_error(const std::string& message) { throw pypto::AssertionError(message); }

/**
 * @brief Raise an InternalError from C++ for testing purposes
 * @param message Error message to include in the exception
 */
[[noreturn]] void raise_internal_error(const std::string& message) { throw pypto::InternalError(message); }

[[noreturn]] void raise_internal_error_with_span(const std::string& message, const std::string& filename,
                                                 int line, int col) {
  ir::Span span(filename, line, col);
  INTERNAL_CHECK_SPAN(false, span) << message;
}

/**
 * @brief Throw the PyPTO exception named by `kind`
 *
 * Sole throw site for `rethrow_with_message` below, so tests can assert that the
 * reported stack trace still names this function after the rethrow.
 *
 * @param kind Exception class name, e.g. "InternalError"
 * @param message Error message to include in the exception
 */
[[noreturn]] void RaiseByKind(const std::string& kind, const std::string& message) {
  if (kind == "ValueError") throw pypto::ValueError(message);
  if (kind == "TypeError") throw pypto::TypeError(message);
  if (kind == "RuntimeError") throw pypto::RuntimeError(message);
  if (kind == "NotImplementedError") throw pypto::NotImplementedError(message);
  if (kind == "IndexError") throw pypto::IndexError(message);
  if (kind == "AssertionError") throw pypto::AssertionError(message);
  if (kind == "InternalError") throw pypto::InternalError(message);
  if (kind == "Error") throw pypto::Error(message);
  throw pypto::ValueError("Unknown exception kind for testing: " + kind);
}

/**
 * @brief Raise `kind`, then route it through Error::RethrowWithMessage
 *
 * Exercises the trace-preserving typed rethrow that OpRegistry::CreateImpl depends on:
 * the exception reaching Python must keep the concrete type and the frames captured at
 * the original throw inside RaiseByKind, while carrying the replacement message.
 *
 * @param kind Exception class name to raise
 * @param original Message given to the original exception
 * @param replacement Message the rethrown exception should carry instead
 */
[[noreturn]] void rethrow_with_message(const std::string& kind, const std::string& original,
                                       const std::string& replacement) {
  try {
    RaiseByKind(kind, original);
  } catch (const pypto::Error& e) {
    e.RethrowWithMessage(replacement);
  }
  // `RethrowWithMessage` is `[[noreturn]]`, but the call above is virtual and an override
  // is not required to carry the attribute, so the compiler still treats this point as
  // reachable. Mark it explicitly instead of letting a `[[noreturn]]` function fall off
  // its end.
  INTERNAL_UNREACHABLE << "Error::RethrowWithMessage returned for kind '" << kind << "'";
}

// Inspect target correctness constraints directly. The reuse recognizer can
// legitimately omit an operation-boundary pair even on an unaffected target,
// so absence of a soft edge is not a test for a hard hazard separation.
std::vector<std::tuple<std::string, std::string>> GetDsaTargetHazardPairsForTesting(
    const ir::FunctionPtr& func) {
  const auto plan = ir::dsa_adapter::BuildDsaAllocationPlan(func);
  std::vector<std::tuple<std::string, std::string>> result;
  for (const auto& separation : plan.separations) {
    for (const auto reason : separation.reasons) {
      if (reason == ir::dsa_adapter::AllocationSeparationReason::TargetHazard) {
        result.emplace_back(plan.intervals.at(separation.first).variable->name_hint_,
                            plan.intervals.at(separation.second).variable->name_hint_);
        break;
      }
    }
  }
  return result;
}

/**
 * @brief Return DSA-RP recognizer output without running placement.
 *
 * This intentionally lives in the internal testing module: production callers
 * consume the same recognizer through MemRefDsaAdapter, while unit tests need
 * to distinguish edge construction from solver tie-breaking.
 */
nb::list ReusePenaltyEdges(const ir::dsa_adapter::AllocationPlan& plan,
                           const std::vector<ir::dsa_adapter::RecognizedReusePenalty>& penalties) {
  nb::list result;
  for (const auto& penalty : penalties) {
    INTERNAL_CHECK(penalty.first_interval < plan.intervals.size());
    INTERNAL_CHECK(penalty.second_interval < plan.intervals.size());
    nb::dict edge;
    edge["first_interval"] = penalty.first_interval;
    edge["second_interval"] = penalty.second_interval;
    edge["first_name"] = plan.intervals[penalty.first_interval].variable->name_hint_;
    edge["second_name"] = plan.intervals[penalty.second_interval].variable->name_hint_;
    edge["cost"] = penalty.cost;
    if (!penalty.windows.empty()) {
      nb::list windows;
      for (const auto& window : penalty.windows) {
        windows.append(
            nb::make_tuple(window.first.begin, window.first.end, window.second.begin, window.second.end));
      }
      edge["windows"] = std::move(windows);
    }
    result.append(std::move(edge));
  }
  return result;
}

ir::dsa_adapter::ReuseEnumeration ReuseEnumerationForTesting(bool reference) {
  return reference ? ir::dsa_adapter::ReuseEnumeration::ReferenceAllPairs
                   : ir::dsa_adapter::ReuseEnumeration::IndexedSweep;
}

nb::list RecognizeDsaReusePenaltiesForTesting(const ir::FunctionPtr& func, bool reference_enumeration) {
  const auto plan = ir::dsa_adapter::BuildDsaAllocationPlan(func);
  return ReusePenaltyEdges(
      plan, ir::dsa_adapter::RecognizeReusePenalties(func, plan, *backend::BackendConfig::GetBackend(),
                                                     ReuseEnumerationForTesting(reference_enumeration)));
}

nb::list ReuseWitnesses(const std::vector<ir::dsa_adapter::ReuseHandoffWitness>& witnesses) {
  nb::list records;
  for (const auto& witness : witnesses) {
    nb::dict item;
    item["old_access"] = witness.old_access;
    item["new_access"] = witness.new_access;
    item["crossed_loop"] = witness.crossed_loop;
    item["reason"] = witness.reason;
    item["local_intersection"] = witness.local_intersection;
    item["indexed_order"] = witness.indexed_order;
    item["value_dependency"] = witness.value_dependency;
    item["gm_alias"] = witness.gm_alias;
    item["gm_disjoint_parameters"] = witness.gm_disjoint_parameters;
    nb::list shadow_windows;
    for (const auto& window : witness.shadow_windows) {
      shadow_windows.append(
          nb::make_tuple(window.first.begin, window.first.end, window.second.begin, window.second.end));
    }
    item["shadow_windows"] = std::move(shadow_windows);
    item["issue_blocking_node"] = witness.issue_blocking_node;
    item["issue_blocking_interval"] = witness.issue_blocking_interval;
    item["completion"] = witness.completion;
    item["gm_base"] = witness.gm_base;
    item["explicit_store_rule"] = witness.explicit_store_rule;
    item["execution_path"] = witness.execution_path;
    item["first_definition"] = witness.first_definition;
    item["last_access"] = witness.last_access;
    item["directional_policy"] = witness.directional_policy;
    item["old_byte_offset"] = witness.old_byte_offset;
    item["old_byte_size"] = witness.old_byte_size;
    item["new_byte_offset"] = witness.new_byte_offset;
    item["new_byte_size"] = witness.new_byte_size;
    records.append(std::move(item));
  }
  return records;
}

nb::dict ReuseDirection(const ir::dsa_adapter::ReuseDirectionExplanation& direction) {
  nb::dict item;
  item["old_interval"] = direction.old_interval;
  item["new_interval"] = direction.new_interval;
  item["loop_carried"] = direction.loop_carried;
  item["reason"] = direction.reason;
  item["witnesses"] = ReuseWitnesses(direction.witnesses);
  item["witnesses_truncated"] = direction.witnesses_truncated;
  return item;
}

nb::list ReuseDirections(const std::vector<ir::dsa_adapter::ReuseDirectionExplanation>& directions) {
  nb::list records;
  for (const auto& direction : directions) records.append(ReuseDirection(direction));
  return records;
}

nb::list AllocationSeparationReasons(const std::vector<ir::dsa_adapter::AllocationSeparationReason>& values) {
  nb::list reasons;
  for (const auto reason : values) {
    switch (reason) {
      case ir::dsa_adapter::AllocationSeparationReason::PipelineStage:
        reasons.append("pipeline_stage");
        break;
      case ir::dsa_adapter::AllocationSeparationReason::TargetHazard:
        reasons.append("target_hazard");
        break;
      case ir::dsa_adapter::AllocationSeparationReason::SemanticNoAlias:
        reasons.append("semantic_no_alias");
        break;
      case ir::dsa_adapter::AllocationSeparationReason::DeclaredAllocation:
        reasons.append("declared_allocation");
        break;
    }
  }
  return reasons;
}

nb::object ReuseByteRowsForTesting(const std::optional<ir::dsa_adapter::ReuseByteRows>& rows) {
  if (!rows) return nb::none();
  nb::dict result;
  result["offset"] = rows->offset;
  result["rows"] = rows->rows;
  result["pitch"] = rows->pitch;
  result["width"] = rows->width;
  return result;
}

nb::object ReusePhysicalFootprintForTesting(
    const std::optional<ir::dsa_adapter::ReusePhysicalFootprint>& footprint) {
  if (!footprint) return nb::none();
  nb::dict result;
  result["logical_valid_rows"] = ReuseByteRowsForTesting(footprint->logical_valid_rows);
  result["must"] = ReuseByteRowsForTesting(footprint->must);
  result["may"] = ReuseByteRowsForTesting(footprint->may);
  result["reason"] = footprint->reason;
  return result;
}

nb::dict ReuseOperandForTesting(const ir::dsa_adapter::ReuseOperandAccess& access) {
  nb::dict item;
  item["interval"] = access.interval;
  item["statement"] = access.statement;
  item["span"] = access.span.to_string();
  item["op"] = access.op;
  item["position"] = access.position;
  item["index"] = access.index;
  item["expression"] = access.expression;
  item["phase"] = access.phase;
  item["view"] = access.view;
  item["base"] = access.base;
  item["effect"] = access.effect;
  item["operand_role"] = access.operand_role;
  item["legacy_reason"] = access.legacy_reason;
  item["issue_pipe"] = access.issue_pipe;
  item["resource"] = access.resource;
  item["footprint"] = access.footprint;
  item["byte_offset"] = access.byte_offset;
  item["byte_size"] = access.byte_size;
  item["memref_byte_offset"] = access.memref_byte_offset;
  item["memref_byte_size"] = access.memref_byte_size;
  item["first_write_coverage"] = access.first_write_coverage;
  item["accumulator_mode"] = access.accumulator_mode;
  item["accumulator_first_generation"] = access.accumulator_first_generation;
  item["accumulator_later_generations"] = access.accumulator_later_generations;
  item["local_source_completion"] = access.local_source_completion;
  item["dtype"] = access.dtype;
  item["shape"] = access.shape;
  item["valid_shape"] = access.valid_shape;
  nb::list branches;
  for (const auto& [id, alternative] : access.branches) branches.append(nb::make_tuple(id, alternative));
  item["branches"] = std::move(branches);
  item["loops"] = access.loops;
  item["store_proof"] = access.store_proof;
  item["row_pitch_bytes"] = access.row_pitch_bytes;
  item["partition_shape"] = access.partition_shape;
  item["physical_footprint"] = ReusePhysicalFootprintForTesting(access.physical_footprint);
  return item;
}

nb::dict ExplainDsaReusePenaltiesForTesting(const ir::FunctionPtr& func, size_t first_interval,
                                            size_t second_interval, bool reference_enumeration,
                                            const ir::ProgramPtr& program) {
  const auto plan = ir::dsa_adapter::BuildDsaAllocationPlan(func);
  const auto explanation = ir::dsa_adapter::ExplainReusePenalties(
      func, plan, *backend::BackendConfig::GetBackend(), first_interval, second_interval,
      ReuseEnumerationForTesting(reference_enumeration), program);
  nb::list accesses;
  for (const auto& access : explanation.accesses) {
    accesses.append(ReuseOperandForTesting(access));
  }
  nb::dict result;
  result["target"] = explanation.target;
  result["buffer_ir_selected"] = explanation.buffer_ir_selected;
  result["visited_by_enumerator"] = explanation.visited_by_enumerator;
  result["enumeration_reason"] = explanation.enumeration_reason;
  result["pair_gate"] = explanation.pair_gate;
  result["edge_origin"] = explanation.edge_origin;
  result["separations"] = AllocationSeparationReasons(explanation.separations);
  result["production_edges"] = ReusePenaltyEdges(plan, explanation.production_edges);
  result["accesses"] = std::move(accesses);
  result["legacy_directions"] = ReuseDirections(explanation.legacy_directions);
  result["explicit_store_directions"] = ReuseDirections(explanation.explicit_store_directions);
  nb::list frontier_comparisons;
  for (const auto& comparison : explanation.explicit_frontier_comparisons) {
    nb::dict entry;
    entry["interval"] = comparison.interval;
    entry["implementation"] = comparison.implementation;
    entry["equal"] = comparison.equal;
    frontier_comparisons.append(std::move(entry));
  }
  result["explicit_frontier_comparisons"] = std::move(frontier_comparisons);
  if (explanation.operand_role_direction) {
    result["operand_role_direction"] = ReuseDirection(*explanation.operand_role_direction);
  } else {
    result["operand_role_direction"] = nb::none();
  }
  result["gm_dependencies"] = ReuseWitnesses(explanation.gm_dependencies);
  result["accumulator_handoffs"] = ReuseWitnesses(explanation.accumulator_handoffs);
  result["index_dependency_status"] = explanation.index_dependency_status;
  nb::list index_dependencies;
  for (const auto& dependency : explanation.index_dependencies) {
    nb::dict item;
    item["writer_access"] = dependency.writer_access;
    item["source_read_access"] = dependency.source_read_access;
    item["consumer_interval"] = dependency.consumer_interval;
    item["consumer_statement"] = dependency.consumer_statement;
    item["consumer_expression"] = dependency.consumer_expression;
    item["consumer_operand"] = 1;
    item["cast_container_statement"] = dependency.cast_container_statement;
    item["cast_container_expression"] = dependency.cast_container_expression;
    item["scope"] = dependency.scope;
    item["payload_freshness"] = dependency.payload_freshness;
    index_dependencies.append(std::move(item));
  }
  result["index_dependencies"] = std::move(index_dependencies);
  result["directional_proofs"] = ReuseDirections(explanation.directional_proofs);
  return result;
}

nb::dict LoopPlacementForTesting(const ir::FunctionPtr& func, const nb::dict& supplied_offsets) {
  ir::dsa_adapter::LoopPlacementExplanation explanation;
  if (supplied_offsets.size() > ir::dsa_adapter::kLoopPlacementRootLimit) {
    explanation.reason = "vec_root_limit";
  } else {
    std::map<size_t, uint64_t> offsets;
    for (const auto& [key, value] : supplied_offsets) {
      size_t id;
      uint64_t offset;
      if (!nb::try_cast(key, id, false) || !nb::try_cast(value, offset, false)) {
        explanation.validation = "invalid";
        explanation.reason = "invalid_placement_input";
        explanation.validation_errors.emplace_back(
            "interval IDs and byte bases must be nonnegative integers");
        break;
      }
      offsets.emplace(id, offset);
    }
    if (explanation.reason.empty()) {
      explanation =
          ir::dsa_adapter::ExplainLoopPlacement(func, offsets, *backend::BackendConfig::GetBackend());
    }
  }
  nb::dict result;
  result["validation"] = explanation.validation;
  result["validation_errors"] = explanation.validation_errors;
  result["peak_vec_bytes"] = explanation.peak_vec_bytes;
  result["complete"] = explanation.complete;
  result["reason"] = explanation.reason;
  result["loop"] = nb::none();
  if (explanation.loop) {
    const auto& loop = *explanation.loop;
    nb::dict item;
    item["id"] = loop.id;
    item["span"] = loop.span;
    item["induction"] = loop.induction;
    item["start"] = loop.start;
    item["stop"] = loop.stop;
    item["step"] = loop.step;
    item["trip_count"] = loop.trip_count;
    item["forward_condition"] = loop.forward_condition;
    item["carried_condition"] = loop.carried_condition;
    item["carried_status"] = loop.carried_status;
    result["loop"] = std::move(item);
  }
  nb::list accesses;
  for (const auto& access : explanation.accesses) {
    nb::dict item = ReuseOperandForTesting(access.operand);
    item["root_base"] = access.root_base;
    item["translated_must"] = access.translated_must;
    item["translated_may"] = access.translated_may;
    accesses.append(std::move(item));
  }
  nb::list witnesses;
  for (const auto& witness : explanation.witnesses) {
    nb::dict item;
    item["store_access"] = witness.store_access;
    item["write_access"] = witness.write_access;
    item["phase"] = witness.phase;
    item["execution_condition"] = witness.execution_condition;
    item["overlap"] = witness.overlap;
    item["raw_must"] = witness.raw_must;
    item["raw_may"] = witness.raw_may;
    item["first_must"] = witness.first_must;
    item["first_may"] = witness.first_may;
    item["first_overwrite"] = witness.first_overwrite;
    item["completion"] = witness.completion;
    item["reason"] = witness.reason;
    witnesses.append(std::move(item));
  }
  result["accesses"] = std::move(accesses);
  result["witnesses"] = std::move(witnesses);
  result["local_data_flow"] = explanation.local_data_flow;
  return result;
}

/**
 * @brief Return the DSA allocation plan's lifetimes and hard relations.
 *
 * Placement tests can otherwise only observe final addresses, which cannot
 * distinguish "the model forbade this overlap" from "the search happened to
 * avoid it".
 */
nb::dict GetDsaAllocationPlanForTesting(const ir::FunctionPtr& func) {
  const ir::dsa_adapter::AllocationPlan plan = ir::dsa_adapter::BuildDsaAllocationPlan(func);

  const auto name_of = [&](size_t index) {
    INTERNAL_CHECK(index < plan.intervals.size()) << "Internal error: allocation index out of range";
    return plan.intervals[index].variable->name_hint_;
  };

  nb::list intervals;
  for (size_t index = 0; index < plan.intervals.size(); ++index) {
    const ir::LifetimeInterval& interval = plan.intervals[index];
    nb::dict record;
    record["name"] = interval.variable->name_hint_;
    record["size"] = interval.size;
    record["def_point"] = interval.def_point;
    record["last_use_point"] = interval.last_use_point;
    record["read_before_write_input"] = plan.read_before_write_inputs.count(index) != 0;
    intervals.append(std::move(record));
  }

  nb::list separations;
  for (const ir::dsa_adapter::AllocationSeparation& separation : plan.separations) {
    separations.append(nb::make_tuple(name_of(separation.first), name_of(separation.second),
                                      AllocationSeparationReasons(separation.reasons)));
  }

  nb::list same_base_or_disjoint;
  for (const ir::dsa_adapter::AllocationSameBaseOrDisjoint& relation : plan.same_base_or_disjoint) {
    same_base_or_disjoint.append(nb::make_tuple(name_of(relation.first), name_of(relation.second)));
  }

  nb::dict result;
  result["intervals"] = std::move(intervals);
  result["separations"] = std::move(separations);
  result["same_base_or_disjoint"] = std::move(same_base_or_disjoint);
  return result;
}

/**
 * @brief Return exact backend pipe inference for a Call, or None.
 */
nb::object TryInferPipeForTesting(const ir::CallPtr& call) {
  const auto pipe = backend::BackendConfig::GetBackend()->TryInferPipe(call);
  if (!pipe) return nb::none();
  return nb::int_(static_cast<int>(*pipe));
}

/**
 * @brief Return an operation's registered execution-memory-access evidence.
 */
std::string GetExecutionMemoryAccessEvidenceForTesting(const std::string& op_name) {
  const auto& registry = ir::OpRegistry::GetInstance();
  CHECK(registry.IsRegistered(op_name)) << "Unknown operation '" << op_name << "'";
  switch (registry.GetEntry(op_name).GetExecutionMemoryAccessEvidence()) {
    case ir::ExecutionMemoryAccessEvidence::Unknown:
      return "unknown";
    case ir::ExecutionMemoryAccessEvidence::Functional:
      return "functional";
    case ir::ExecutionMemoryAccessEvidence::NoAccess:
      return "no_access";
  }
  INTERNAL_UNREACHABLE << "Unknown execution-memory-access evidence";
}

/**
 * @brief Spell a CoreAffinity as the lowercase string the Python tests assert on.
 */
const char* CoreAffinityToString(ir::core_affinity::CoreAffinity affinity) {
  switch (affinity) {
    case ir::core_affinity::CoreAffinity::CUBE:
      return "cube";
    case ir::core_affinity::CoreAffinity::VECTOR:
      return "vector";
    case ir::core_affinity::CoreAffinity::SHARED:
      return "shared";
    case ir::core_affinity::CoreAffinity::MIXED:
      return "mixed";
  }
  INTERNAL_UNREACHABLE << "Unknown core affinity";
}

/**
 * @brief Return an operation's explicitly declared core affinity, or None.
 *
 * None means the op declares no affinity and ClassifyCallAffinity derives it
 * from the call (memory spec, operand tiles, result tile).
 */
nb::object GetDeclaredCoreAffinityForTesting(const std::string& op_name) {
  const auto& registry = ir::OpRegistry::GetInstance();
  CHECK(registry.IsRegistered(op_name)) << "Unknown operation '" << op_name << "'";
  const auto affinity = registry.GetEntry(op_name).GetCoreAffinity();
  if (!affinity) return nb::none();
  return nb::str(CoreAffinityToString(*affinity));
}

/**
 * @brief Return the core affinity ClassifyCallAffinity derives for a Call.
 *
 * Unlike get_declared_core_affinity this is the *effective* placement: it runs
 * the full classification chain (declared affinity, then the dynamic special
 * cases, then output memory spec, first tile argument, and result tile memory),
 * so it depends on how far the call has been lowered.
 */
std::string ClassifyCallAffinityForTesting(const ir::CallPtr& call) {
  return CoreAffinityToString(ir::core_affinity::ClassifyCallAffinity(call));
}

/**
 * @brief Return whether an operation must not run on a second core.
 *
 * The set_no_duplicate() axis: replicating such an op onto the other lane of a
 * mixed kernel changes what the program means. Read by LowerAutoVectorSplit's
 * pl.split_aiv region placement stamp.
 */
bool IsNoDuplicateOpForTesting(const std::string& op_name) {
  const auto& registry = ir::OpRegistry::GetInstance();
  CHECK(registry.IsRegistered(op_name)) << "Unknown operation '" << op_name << "'";
  return registry.GetEntry(op_name).IsNoDuplicate();
}

// ============================================================================
// Module binding
// ============================================================================

void BindTesting(nb::module_& m) {
  // Create a protected submodule for testing utilities
  // This will be accessible as pypto.testing in Python
  nb::module_ testing = m.def_submodule("testing", "Internal testing utilities (do not use in production)");

  testing.def("validate_buffer_op_contract", &ValidateBufferOpContractForTesting, nb::arg("stage"),
              nb::arg("arity").none(), nb::arg("args"), nb::arg("result_type"), nb::arg("effects"),
              nb::arg("results"), nb::arg("internal_only") = true,
              "Validate a local operator contract without changing the global registry");
  testing.def("validate_op_type_registration", &ValidateOpTypeRegistrationForTesting, nb::arg("stage"),
              nb::arg("internal_only"), nb::arg("typing_modes"),
              "Validate local operator typing modes without changing the global registry");
  testing.def(
      "validate_buffer_call",
      [](const ir::CallPtr& call) { ir::OpRegistry::GetInstance().ValidateBufferCall(call); },
      nb::arg("call"), "Validate a stored Buffer call against its registered schema");

  // Register error-raising helper functions
  testing.def("raise_value_error", &raise_value_error, nb::arg("message"),
              "Raise a ValueError from C++ for testing error handling");

  testing.def("raise_type_error", &raise_type_error, nb::arg("message"),
              "Raise a TypeError from C++ for testing error handling");

  testing.def("raise_runtime_error", &raise_runtime_error, nb::arg("message"),
              "Raise a RuntimeError from C++ for testing error handling");

  testing.def("raise_not_implemented_error", &raise_not_implemented_error, nb::arg("message"),
              "Raise a NotImplementedError from C++ for testing error handling");

  testing.def("raise_index_error", &raise_index_error, nb::arg("message"),
              "Raise an IndexError from C++ for testing error handling");

  testing.def("raise_generic_error", &raise_generic_error, nb::arg("message"),
              "Raise a generic Error from C++ for testing error handling");

  testing.def("raise_assertion_error", &raise_assertion_error, nb::arg("message"),
              "Raise an AssertionError from C++ for testing error handling");

  testing.def("raise_internal_error", &raise_internal_error, nb::arg("message"),
              "Raise an InternalError from C++ for testing error handling");

  testing.def("raise_internal_error_with_span", &raise_internal_error_with_span, nb::arg("message"),
              nb::arg("filename"), nb::arg("line"), nb::arg("col"),
              "Raise an InternalError with IR source span for testing");

  testing.def("rethrow_with_message", &rethrow_with_message, nb::arg("kind"), nb::arg("original"),
              nb::arg("replacement"),
              "Raise `kind` and rethrow it via Error::RethrowWithMessage for testing");

  testing.def(
      "recognize_dynamic_store",
      [](const ir::ProgramPtr& program, const std::string& name, const ir::dsa_adapter::GmRanges& gm_ranges) {
        const auto func = program->GetFunction(name);
        CHECK(func) << "Unknown function " << name;
        const auto plan = ir::dsa_adapter::BuildDsaAllocationPlan(func);
        const auto& backend = *backend::BackendConfig::GetBackend();
        const auto existing = ir::dsa_adapter::RecognizeReusePenalties(func, plan, backend);
        const auto report =
            ir::dsa_adapter::AnalyzeDynamicStores(program, func, plan, backend, gm_ranges, existing);
        nb::dict out;
        out["added"] = ReusePenaltyEdges(plan, report.added);
        out["decisions"] = nb::cast(report.decisions);
        return out;
      },
      nb::arg("program"), nb::arg("function_name"), nb::arg("gm_ranges") = ir::dsa_adapter::GmRanges{});
  testing.def("allocate_memory_addr_with_search", &ir::dsa_adapter::AllocateWithSearchForTesting,
              nb::arg("program"), nb::arg("function_name"), nb::arg("random_restarts"),
              nb::arg("local_search_sweeps"), nb::arg("skipped_random_restarts") = 0,
              "Apply alternative DSA search settings to the named function for controlled comparisons.");
  testing.def("allocate_memory_addr_dynamic_store", &ir::dsa_adapter::AllocateDynamicStoreForTesting,
              nb::arg("program"), nb::arg("function_name"),
              nb::arg("gm_ranges") = ir::dsa_adapter::GmRanges{});
  testing.def("get_dsa_target_hazard_pairs", &GetDsaTargetHazardPairsForTesting, nb::arg("function"),
              "Return hard target-hazard allocation pairs without running placement");
  testing.def("recognize_dsa_reuse_penalties", &RecognizeDsaReusePenaltiesForTesting, nb::arg("function"),
              nb::arg("reference_enumeration") = false,
              "Return recognized DSA-RP edges without running placement. Set "
              "reference_enumeration to compare the compiler's indexed sweep against the "
              "all-pairs specification of the same promotion policy.");

  testing.def(
      "explain_dsa_reuse_penalties", &ExplainDsaReusePenaltiesForTesting, nb::arg("function"),
      nb::arg("first_interval"), nb::arg("second_interval"), nb::arg("reference_enumeration") = false,
      nb::arg("program") = nb::none(),
      "Explain one pair using the same pre-allocation recognizer and interval IDs as the allocation plan.");

  testing.def("explain_dsa_loop_placement", &LoopPlacementForTesting, nb::arg("function"), nb::arg("offsets"),
              "Validate strict Vec bases and explain potential store overwrites over one loop boundary.");

  testing.def("get_dsa_allocation_plan", &GetDsaAllocationPlanForTesting, nb::arg("function"),
              "Return DSA allocation lifetimes, hard separations, and in-place relations");

  testing.def("try_infer_pipe", &TryInferPipeForTesting, nb::arg("call"),
              "Return the exact backend pipe for a Call, or None");

  testing.def("get_execution_memory_access_evidence", &GetExecutionMemoryAccessEvidenceForTesting,
              nb::arg("op_name"), "Return an operation's execution-memory-access evidence");

  testing.def("get_declared_core_affinity", &GetDeclaredCoreAffinityForTesting, nb::arg("op_name"),
              "Return an operation's explicitly declared core affinity, or None");

  testing.def("is_no_duplicate_op", &IsNoDuplicateOpForTesting, nb::arg("op_name"),
              "Return whether an operation must not run on a second core");

  testing.def("classify_call_affinity", &ClassifyCallAffinityForTesting, nb::arg("call"),
              "Return the core affinity ClassifyCallAffinity derives for a Call");
}

}  // namespace python
}  // namespace pypto
