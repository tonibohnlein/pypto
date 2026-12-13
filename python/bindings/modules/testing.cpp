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
#include <nanobind/stl/array.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/set.h>
#include <nanobind/stl/shared_ptr.h>  // NOLINT(misc-include-cleaner) -- registers shared_ptr casters
#include <nanobind/stl/string.h>      // NOLINT(misc-include-cleaner) -- registers std::string casters
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <any>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "../module.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/core_affinity_kind.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/serialization/deserializer.h"
#include "pypto/ir/serialization/serializer.h"
#include "pypto/ir/span.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "pypto/ir/transforms/utils/buffer_active_domain_analysis.h"
#include "pypto/ir/transforms/utils/compact_sync_analysis.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/finite_sync_analysis.h"
#include "pypto/ir/transforms/utils/parent_stmt_analysis.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/type.h"
#include "pypto/ir/verifier/sync.h"
#include "python/bindings/modules/testing_sync_support.h"
#include "src/ir/transforms/utils/closed_prefix_sync.h"
#include "src/ir/transforms/utils/compact_sync_builder.h"
#include "src/ir/transforms/utils/conservative_sync_dataflow.h"
#include "src/ir/transforms/utils/exact_finite_vec_sync.h"
#include "src/ir/transforms/utils/fold_uniform_sync_branches.h"
#include "src/ir/transforms/utils/ordinary_sync.h"
#include "src/ir/transforms/utils/peer_fifo_pair.h"
#include "src/ir/transforms/utils/peer_local_plan.h"
#include "src/ir/transforms/utils/physical_loop_return.h"
#include "src/ir/transforms/utils/physical_sync_allocation.h"
#include "src/ir/transforms/utils/physical_sync_commands.h"
#include "src/ir/transforms/utils/physical_sync_plan.h"
#include "src/ir/transforms/utils/physical_sync_replay.h"
#include "src/ir/transforms/utils/physical_sync_schedule.h"
#include "src/ir/transforms/utils/physical_sync_tape.h"
#include "src/ir/transforms/utils/region_crossing_query.h"
#include "src/ir/transforms/utils/region_sequence.h"
#include "src/ir/transforms/utils/retained_sync_child.h"
#include "src/ir/transforms/utils/scoped_sync_palette.h"
#include "src/ir/transforms/utils/scoped_token_families.h"
#include "src/ir/transforms/utils/scoped_token_order.h"
#include "src/ir/transforms/utils/sync_gm_invocation.h"
#include "src/ir/transforms/utils/sync_region_boundary.h"
#include "src/ir/transforms/utils/token_sync_lowering.h"

namespace nb = nanobind;

namespace pypto::ir::sync {
// Diagnostic access returns the existing immutable shared result; it never
// rebuilds mathematics or transfers its owner to another region context.
struct RetainedSyncChildDiagnostics {
  static CompactSyncResult Mathematics(const EventfulSyncChild& child) { return child.mathematics_; }
};
}  // namespace pypto::ir::sync

namespace pypto {
namespace python {

static nb::dict DescribeExactSyncChain(const ir::sync::ExactSyncChain& analysis) {
  nb::dict result;
  result["loop"] = analysis.Loop();
  result["activation"] = analysis.Activation();
  nb::list demands;
  for (const auto& demand : analysis.Demands()) {
    nb::dict row;
    row["source"] = demand.source;
    row["target"] = demand.target;
    row["source_pipe"] = demand.source_pipe;
    row["target_pipe"] = demand.target_pipe;
    row["distance"] = demand.distance;
    row["conflicting_bytes"] = demand.conflicting_bytes;
    demands.append(row);
  }
  result["demands"] = demands;
  return result;
}

using RegionEventInput = std::tuple<ir::StmtPtr, ir::sync::RegionVisitPath, bool>;
static const char* RegionOrderName(ir::sync::RegionReachability relation) {
  using R = ir::sync::RegionReachability;
  switch (relation) {
    case R::Ordered:
      return "ordered";
    case R::Absent:
      return "absent";
    case R::Unordered:
      return "unordered";
    case R::Unavailable:
      return "unavailable";
  }
  INTERNAL_UNREACHABLE << "Unknown regional order proof";
}
static nb::dict DescribeRegionSequence(const std::shared_ptr<const ir::sync::RegionSequenceProof>& result,
                                       const std::vector<RegionEventInput>& events) {
  nb::dict item;
  item["providers"] = nb::make_tuple("compact", "finite_vec");
  item["compact_regions"] = result->compact.size();
  item["partition_cells"] = result->cells.size();
  nb::list activations;
  for (size_t c = 0; c < result->cases.size(); ++c) {
    nb::dict activation;
    activation["finite_occurrences"] = result->epilogue->cases[c].occurrences.size();
    activation["predicate_mask"] = result->epilogue->cases[c].predicate_mask;
    nb::list windows;
    for (size_t i = 0; i < result->cells.size(); ++i) {
      const auto& window = *result->cells[i].bytes;
      const auto* bounds = result->Boundary(c, i);
      nb::dict cell;
      cell["interval"] = nb::make_tuple(result->cells[i].space, window.begin, window.end);
      // Python integers retain the full compact ordinal.
      const auto ordinal = [](const std::optional<ir::sync::NumericalOrdinal>& o) -> nb::object {
        if (!o) return nb::none();
        if (*o <= INT64_MAX) return nb::cast(static_cast<int64_t>(*o));
        // A positive compact ordinal may need two uint64 words.
        auto high = nb::int_(static_cast<uint64_t>(*o >> 64));
        auto low = nb::int_(static_cast<uint64_t>(*o));
        return high.attr("__lshift__")(64).attr("__or__")(low);
      };
      cell["first_writer"] = ordinal(bounds->first_writer);
      cell["last_writer"] = ordinal(bounds->last_writer);
      windows.append(cell);
    }
    nb::list order;
    for (const auto& [a, av, ac] : events)
      for (const auto& [b, bv, bc] : events)
        order.append(RegionOrderName(result->OrderedOriginal(c, {a, av, ac}, {b, bv, bc})));
    activation["order"] = order;
    activation["cells"] = windows;
    activations.append(activation);
  }
  item["cases"] = activations;
  return item;
}

// Re-associate a real two-provider production proof with a sampled third
// provider. The caller supplies first/last selectors in the exported physical
// partition and only positive internal order facts for the third child.
static nb::tuple CheckRegionalGroupings(
    const ir::ProgramPtr& program, const std::string& name, size_t activation,
    const std::vector<ir::PipeType>& pipes,
    const std::vector<std::vector<std::tuple<size_t, bool, bool>>>& selectors,
    const std::set<std::tuple<size_t, bool, size_t, bool>>& positives) {
  using namespace ir::sync;
  const auto report = ir::pass::AuditOrdinarySync(program, name, false, {}, {}, nullptr);
  std::shared_ptr<const RegionSequenceProof> proof;
  for (const auto& attempt : report.attempts) {
    if (const auto* selected = std::get_if<std::shared_ptr<const RegionSequenceProof>>(&attempt.mathematics))
      proof = *selected;
  }
  CHECK(proof && activation < proof->cases.size()) << "No such regional sequence activation";
  const auto ab = proof->cases[activation];
  CHECK(ab->left && ab->right && selectors.size() == proof->cells.size() && ab->length + pipes.size() <= 64)
      << "Grouping audit needs two nonempty children and a small domain";
  auto c = std::make_shared<NumericalNode>();
  c->leaf = 0;
  c->length = pipes.size();
  for (size_t i = 0; i < pipes.size(); ++i) {
    const auto pipe = static_cast<size_t>(pipes[i]);
    CHECK(pipe < kPipeCount) << "Invalid third-child pipe";
    if (!c->first[pipe]) c->first[pipe] = i;
    c->last[pipe] = i;
    c->retained_ports.emplace(i, false);
    c->retained_ports.emplace(i, true);
  }
  for (const auto& ports : selectors) {
    auto& cell = c->storage.emplace_back();
    for (const auto& [i, write, first] : ports) {
      CHECK(i < pipes.size()) << "Invalid third-child selector";
      const auto p = static_cast<size_t>(pipes[i]);
      auto& ref = write ? (first ? cell.first_writer : cell.last_writer)
                        : (first ? cell.first_readers : cell.last_readers)[p];
      CHECK(!ref || *ref == i) << "Third-child selector needs a finer partition";
      ref = i;
    }
  }
  size_t ports = 0, queries = 0;
  BuildNumericalLeafOrder(
      *c, [&](NumericalOrdinal i) { return pipes[i]; },
      [&](NumericalOrdinal a, bool ac, NumericalOrdinal b, bool bc) {
        return positives.count({a, ac, b, bc}) != 0;
      },
      ports, queries, false);
  const auto scalar = backend::RequireLocalSyncExecutionContract("a2a3").scalar_prefix_serialized;
  const auto left = MergeNumericalNodes(ab, c, {}, scalar);
  const auto right = MergeNumericalNodes(ab->left, MergeNumericalNodes(ab->right, c, {}, scalar), {}, scalar);
  NumericalOrderQuery source{[&](size_t leaf, NumericalOrdinal a, bool ac, NumericalOrdinal b, bool bc) {
                               if (leaf == c->leaf) return NumericalPortPrecedes(*c, a, ac, b, bc);
                               return proof->composed_cases[activation]->OrderedLeaf(leaf, a, ac, b, bc);
                             },
                             queries};
  const auto matrix = [&](const std::shared_ptr<const NumericalNode>& root) {
    std::vector<bool> result;
    for (int i = 0; i < 2 * root->length; ++i)
      for (int j = 0; j < 2 * root->length; ++j)
        result.push_back(QueryNumericalOrder(source, root, i / 2, i % 2, j / 2, j % 2));
    return result;
  };
  return nb::make_tuple(matrix(left), matrix(right));
}

static nb::dict DescribeExactStructuredSyncChain(const ir::sync::ExactStructuredSyncChain& analysis) {
  nb::dict result;
  nb::list adjacencies;
  nb::list demands;
  for (const auto& adjacency : analysis.Adjacencies()) {
    nb::dict row;
    row["target"] = adjacency.target;
    row["source_pipe"] = adjacency.source_pipe;
    row["target_pipe"] = adjacency.target_pipe;
    row["source_bytes"] = adjacency.source_bytes;
    row["source_writes"] = adjacency.source_writes;
    row["conflicting_bytes"] = adjacency.conflicting_bytes;
    adjacencies.append(row);
    if (adjacency.source_pipe != adjacency.target_pipe) {
      demands.append(row);
    }
  }
  result["adjacencies"] = adjacencies;
  result["demands"] = demands;
  return result;
}

nb::dict DescribeCompactSync(const ir::sync::CompactSyncView& result) {
  nb::dict out;
  nb::list unavailable_spaces;
  for (const auto& [space, access] : result.State().input.unavailable_storage_spaces) {
    unavailable_spaces.append(space);
  }
  out["unavailable_storage_spaces"] = unavailable_spaces;
  out["interval_access_visits"] = result.State().input.interval_access_visits;
  out["collective_domains"] = result.Diagnostics().collective_domains;
  out["collective_witnesses"] = result.Diagnostics().collective_witnesses;
  out["collective_access_visits"] = result.Diagnostics().collective_access_visits;
  out["qualified_intervals"] = result.State().input.qualified_intervals;
  out["guarantee"] = "minimum demands for declared footprints and core native chains";
  out["realization"] = "not requested";
  out["analysis_available"] = result.State().segments.size() == result.State().input.segments.size();
  out["parameter_bounds"] = result.State().input.parameter_bounds;
  out["coordinate_nodes"] = result.State().input.coordinate_nodes;
  out["coordinate_flatten_visits"] = result.State().input.coordinate_flatten_visits;
  out["coordinate_coefficient_entries"] = result.State().input.coordinate_coefficient_entries;
  nb::list storage, regions, coordinate_programs;
  std::map<const ir::sync::SyncCoordinateProgram*, size_t> coordinate_program_ids;
  auto coordinate_program = [&](const ir::sync::SyncCoordinateProgram& program) {
    auto [entry, fresh] = coordinate_program_ids.emplace(&program, coordinate_program_ids.size());
    if (fresh) {
      nb::list nodes;
      for (const auto& node : program.nodes) {
        using Kind = ir::sync::SyncCoordinateNode::Kind;
        const char* kind = nullptr;
        switch (node.kind) {
          case Kind::Constant:
            kind = "constant";
            break;
          case Kind::Parameter:
            kind = "parameter";
            break;
          case Kind::Block:
            kind = "block";
            break;
          case Kind::Loop:
            kind = "loop";
            break;
          case Kind::Add:
            kind = "add";
            break;
          case Kind::Sub:
            kind = "sub";
            break;
          case Kind::Scale:
            kind = "scale";
            break;
          case Kind::ModularShift:
            kind = "modular_shift";
            break;
          case Kind::Minimum:
            kind = "minimum";
            break;
          case Kind::FloorDivide:
            kind = "divide";
            break;
          case Kind::Remainder:
            kind = "remainder";
            break;
          case Kind::Equal:
            kind = "equal";
            break;
          case Kind::NotEqual:
            kind = "not_equal";
            break;
          case Kind::LessThan:
            kind = "less_than";
            break;
          case Kind::LessEqual:
            kind = "less_equal";
            break;
          case Kind::GreaterThan:
            kind = "greater_than";
            break;
          case Kind::GreaterEqual:
            kind = "greater_equal";
            break;
          case Kind::And:
            kind = "and";
            break;
          case Kind::Or:
            kind = "or";
            break;
          case Kind::Not:
            kind = "not";
            break;
          case Kind::Select:
            kind = "select";
            break;
        }
        INTERNAL_CHECK(kind) << "Unknown retained coordinate node";
        nb::dict value;
        value["kind"] = kind;
        value["lower"] = node.lower;
        value["upper"] = node.upper;
        value["factor"] = node.factor;
        value["start"] = node.start;
        value["step"] = node.step;
        value["left"] = node.left;
        value["right"] = node.right;
        value["condition"] = node.condition;
        value["parameter"] = node.parameter;
        value["frame"] = node.frame;
        value["constant"] = node.constant;
        value["dynamic_start"] = node.dynamic_start;
        nodes.append(value);
      }
      coordinate_programs.append(nodes);
    }
    return entry->second;
  };
  auto external_geometry = [&](const ir::sync::SyncAccess& access) -> nb::object {
    if (!access.external) return nb::none();
    const auto& footprint = *access.external;
    nb::dict value;
    value["program"] = coordinate_program(*footprint.program);
    value["row"] = footprint.row;
    value["column"] = footprint.column;
    value["row_major_tiles"] = nb::none();
    if (footprint.row_major_tiles) {
      const auto& proof = *footprint.row_major_tiles;
      nb::dict row_major;
      row_major["frame"] = proof.frame;
      row_major["tile_coordinate"] = proof.tile_coordinate;
      row_major["frame_start_root"] = proof.frame_start_root;
      row_major["row_tiles"] = proof.row_tiles;
      row_major["column_tiles"] = proof.column_tiles;
      row_major["row_scale"] = proof.row_scale;
      row_major["column_scale"] = proof.column_scale;
      value["row_major_tiles"] = row_major;
    }
    value["swizzled_tiles"] = nb::none();
    if (footprint.swizzled_tiles) {
      const auto& proof = *footprint.swizzled_tiles;
      nb::dict swizzled;
      swizzled["frame"] = proof.frame;
      swizzled["tile_coordinate"] = proof.tile_coordinate;
      swizzled["frame_start_root"] = proof.frame_start_root;
      swizzled["row_tiles"] = proof.row_tiles;
      swizzled["column_tiles"] = proof.column_tiles;
      swizzled["row_scale"] = proof.row_scale;
      swizzled["column_scale"] = proof.column_scale;
      swizzled["group_tiles"] = proof.group_tiles;
      swizzled["group_size"] = proof.group_size;
      swizzled["col_major_groups"] = proof.col_major_groups;
      swizzled["snake"] = proof.snake;
      value["swizzled_tiles"] = swizzled;
    }
    return value;
  };
  for (const auto& s : result.State().input.storage) {
    nb::dict item;
    item["name"] = s.name;
    item["boundary_available"] = s.HasPhysicalBoundary();
    item["gm_alias_domain"] = s.gm_coordinates == ir::sync::SyncStorage::GmCoordinates::WriterDomain;
    item["space"] = s.space;
    item["address"] = s.address;
    item["rows"] = s.rows;
    item["row_extent_parameter"] = s.row_extent_parameter;
    item["columns"] = s.columns;
    item["bytes"] = s.bytes;
    item["slot_count"] = s.slot_count;
    item["slot_bytes"] = s.slot_bytes;
    item["byte_coordinates"] = s.byte_coordinates;
    item["row_parameters"] = s.row_parameters;
    item["column_parameters"] = s.column_parameters;
    item["row_block"] = s.row_block;
    item["column_block"] = s.column_block;
    item["block_origin"] = result.State().input.block_bounds ? result.State().input.block_bounds->first : 0;
    item["invocation_translation"] = nb::none();
    if (const auto& translation = s.invocation_translation) {
      nb::dict value;
      value["program"] = coordinate_program(*translation->program);
      value["row_terms"] = translation->row_terms;
      value["column_terms"] = translation->column_terms;
      item["invocation_translation"] = value;
    }

    storage.append(item);
  }
  for (size_t r = 0; r < result.State().input.segments.size(); ++r) {
    const auto& source = result.State().input.segments[r];
    const auto* analysis = r < result.State().segments.size() ? &result.State().segments[r] : nullptr;
    nb::dict region;
    nb::list sites, families, generators;
    region["count"] = source.count;
    region["start"] = source.start;
    region["step"] = source.step;
    region["reset_period"] = source.reset_period;
    region["loop"] = source.original_loop;
    nb::list frames;
    for (const auto& frame : source.nested_frames)
      frames.append(nb::make_tuple(frame.loop, frame.count, frame.start, frame.step));
    region["nested_frames"] = frames;
    nb::list start_expressions;
    for (const auto& frame : source.nested_frames) start_expressions.append(frame.start_expression);
    region["frame_start_expressions"] = start_expressions;
    for (const auto& s : source.sites) {
      nb::dict site;
      nb::list accesses, precision, slots, slot_frames, access_frames, intervals, external;
      site["original"] = s.original;
      site["continuation"] = s.continuation;
      site["initialization_scope"] = s.initialization_scope;
      site["pipe"] = s.pipe;
      for (const auto& a : s.accesses) {
        external.append(external_geometry(a));
        access_frames.append(a.coordinate_frame);
        intervals.append(nb::cast(a.physical_interval));
        slots.append(nb::make_tuple(a.slot_first, a.slot_step));
        slot_frames.append(a.slot_coordinate_frame);
        precision.append(a.exact_footprint ? "exact" : "enclosure");
        accesses.append(nb::make_tuple(a.storage, a.write, a.row, a.column, a.row_step, a.column_step, a.rows,
                                       a.columns, a.after_first));
      }
      site["external_geometry"] = external;
      site["physical_intervals"] = intervals;
      site["slot_selections"] = slots;
      site["slot_frames"] = slot_frames;
      site["access_precision"] = precision;
      site["accesses"] = accesses;
      site["access_frames"] = access_frames;
      sites.append(site);
    }
    if (analysis) {
      for (auto f : analysis->demands) families.append(nb::make_tuple(f.source, f.target, f.distance));
      for (auto f : analysis->generators) generators.append(nb::make_tuple(f.source, f.target, f.distance));
    }
    region["sites"] = sites;
    region["demands"] = analysis ? nb::object(families) : nb::object(nb::none());
    region["generators"] = analysis ? nb::object(generators) : nb::object(nb::none());
    region["distance_entries"] = 0;
    if (analysis) {
      region["rotating"] = analysis->rotating;
      region["core_frontiers"] = analysis->core_frontiers;
      region["internal_scope_count"] = analysis->internal_scope_count;
      region["repetitions"] = analysis->repetitions;
      nb::dict ownership;
      for (const auto& [storage, proof] : analysis->visit_owned) {
        ownership[nb::int_(storage)] = nb::make_tuple(proof.row_step, proof.column_step, proof.row_begin,
                                                      proof.row_end, proof.column_begin, proof.column_end);
      }
      region["visit_owned"] = ownership;
      region["rotating_fragments"] = analysis->rotating_fragments;
      region["atom_tests"] = analysis->atom_tests;
      region["interval_domains"] = analysis->interval_domains;
      region["interval_fragments"] = analysis->interval_fragments;
      region["interval_endpoints"] = analysis->interval_endpoints;
      region["interval_queries"] = analysis->interval_queries;
      region["interval_updates"] = analysis->interval_updates;
      region["interval_node_visits"] = analysis->interval_node_visits;
      region["interval_tree_entries"] = analysis->interval_tree_entries;
      region["quotient_edges"] = analysis->quotient_edges;
      region["modular_groups"] = analysis->modular_groups;
      region["sort_comparisons"] = analysis->sort_comparisons;
      region["sweep_visits"] = analysis->sweep_visits;
      region["shortest_path_runs"] = analysis->shortest_path_runs;
      region["shortest_path_edge_visits"] = analysis->shortest_path_edge_visits;
      region["retained_frontier_entries"] = analysis->retained_frontier_entries;
    }
    regions.append(region);
  }
  out["coordinate_programs"] = coordinate_programs;
  out["storage"] = storage;
  out["regions"] = regions;
  out["crossing_demands"] =
      result.HasHierarchy() ? nb::object(nb::none()) : nb::cast(result.State().crossing_demands);
  out["crossing_generators"] =
      result.HasHierarchy() ? nb::object(nb::none()) : nb::cast(result.State().crossing_generators);
  out["analyzed_occurrences"] = result.Diagnostics().analyzed_occurrences;
  out["phase_variants"] = result.Diagnostics().phase_variants;
  out["finite_microbody_occurrences"] = result.Diagnostics().finite_microbody_occurrences;
  out["hardware_target"] = result.State().input.hardware_target;
  out["cells"] = result.Diagnostics().cells;
  out["boundary_graph_edges"] = result.Diagnostics().graph_edges;
  out["class_tests"] = result.Diagnostics().class_tests;
  out["class_lookup_tests"] = result.Diagnostics().class_lookup_tests;
  out["port_pair_tests"] = result.Diagnostics().port_pair_tests;
  out["crossing_path_searches"] = result.Diagnostics().crossing_path_searches;
  out["import_seconds"] = result.Diagnostics().import_seconds;
  out["partition_seconds"] = result.Diagnostics().partition_seconds;
  out["reduction_seconds"] = result.Diagnostics().reduction_seconds;
  out["composition_seconds"] = result.Diagnostics().composition_seconds;
  out["hierarchical"] = result.HasHierarchy();
  out["source_region_nodes"] = result.Diagnostics().source_region_nodes;
  out["source_coordinate_entries"] = result.Diagnostics().source_coordinate_entries;
  out["scoped_export_builds"] = result.Diagnostics().scoped_export_builds;
  out["scoped_export_attempts"] = result.Diagnostics().scoped_export_attempts;
  out["point_selector_access_visits"] = result.Diagnostics().point_selector_access_visits;
  out["interface_cells"] = result.Diagnostics().interface_cells;
  out["omitted_bridge_domains"] = result.Diagnostics().omitted_bridge_domains;
  out["interface_slot_visits"] = result.Diagnostics().interface_slot_visits;
  out["interface_ports"] = result.Diagnostics().interface_ports;
  out["interface_entries"] = result.Diagnostics().interface_entries;
  out["interface_queries"] = result.Diagnostics().interface_queries;
  out["merge_nodes"] = result.Diagnostics().merge_nodes;
  out["crossing_tests"] = result.Diagnostics().crossing_tests;
  out["hierarchy_query_steps"] = result.Diagnostics().hierarchy_query_steps;
  out["interface_access_visits"] = result.Diagnostics().interface_access_visits;
  out["bridge_candidates"] = result.Diagnostics().bridge_candidates;
  out["port_normalization_visits"] = result.Diagnostics().port_normalization_visits;
  return out;
}
nb::object CompactBoundary(const ir::sync::CompactSyncResult& result, size_t storage, int64_t row,
                           int64_t col, const std::map<size_t, int64_t>& parameters,
                           std::optional<int64_t> block_index) {
  auto b = sync_testing::BoundaryAt(result, storage, row, col, parameters, block_index);
  if (!b) return nb::none();
  nb::dict out;
  out["first_writer"] = b->first_writer;
  out["last_writer"] = b->last_writer;
  out["first_readers"] = b->first_readers;
  out["last_readers"] = b->last_readers;
  return out;
}
nb::object CompactSlotBoundary(const ir::sync::CompactSyncResult& result, size_t storage, int64_t slot,
                               int64_t row, int64_t col, const std::map<size_t, int64_t>& parameters,
                               std::optional<int64_t> block_index) {
  auto boundary = sync_testing::BoundarySlot(result, storage, slot, row, col, parameters, block_index);
  if (!boundary) return nb::none();
  nb::dict out;
  out["first_writer"] = boundary->first_writer;
  out["last_writer"] = boundary->last_writer;
  out["first_readers"] = boundary->first_readers;
  out["last_readers"] = boundary->last_readers;
  return out;
}

nb::dict DescribeRegionByteBoundary(const ir::sync::RegionByteBoundary& boundary) {
  using namespace ir::sync;
  const auto ports = [](const auto& input) {
    nb::list rows;
    for (const auto& fact : input) {
      nb::dict row;
      row["possible_overlap"] = fact.overlap != RegionOverlap::Intersects;
      row["write"] = fact.access.write;
      row["pipe"] = fact.pipe;
      row["operation"] = fact.operation;
      row["cut"] = fact.cut;
      row["original_occurrence"] = fact.original;
      row["in_repeated_frame"] = fact.in_repeated_frame;
      row["completed"] = fact.completion == RegionCompletion::Proved;
      row["byte_range"] =
          fact.access.bytes ? nb::cast(std::make_pair(fact.access.bytes->begin, fact.access.bytes->end))
                            : nb::none();
      nb::list guards;
      for (const auto* guard = fact.guard.get(); guard; guard = guard->enclosing.get()) {
        guards.append(nb::make_tuple(guard->condition, guard->taken));
      }
      row["guards_inner_first"] = guards;
      nb::list visits;
      for (const auto& visit : fact.visits) {
        visits.append(nb::make_tuple(visit.frame->loop_var_, visit.ordinal));
      }
      row["visits_outer_first"] = visits;
      row["alternative"] = fact.alternative;
      rows.append(row);
    }
    return rows;
  };
  nb::dict result;
  const auto quality = boundary.quality;
  result["quality"] = quality == RegionBoundaryQuality::Exact       ? "exact"
                      : quality == RegionBoundaryQuality::Enclosure ? "enclosure"
                                                                    : "unknown";
  result["first_conflicts"] =
      quality == RegionBoundaryQuality::Unknown ? nb::none() : nb::object(ports(boundary.first_conflicts));
  result["outstanding"] =
      quality == RegionBoundaryQuality::Unknown ? nb::none() : nb::object(ports(boundary.outstanding));
  result["uses"] = quality == RegionBoundaryQuality::Unknown ? nb::none() : nb::object(ports(boundary.uses));
  result["completed_pipes"] = boundary.completed_pipes;
  result["event_directions"] = boundary.event_directions;
  return result;
}

/// Numerical provider seam: tests supply qualified occurrences and compare
/// against independently constructed event graphs, not compiler generators.
nb::dict AnalyzeFiniteSyncForTesting(
    const std::vector<std::tuple<ir::PipeType, bool, std::vector<uint64_t>, std::vector<uint64_t>>>&
        occurrences,
    const std::vector<uint64_t>& covered_cells, bool exact_accesses,
    const std::vector<std::pair<size_t, size_t>>& prerequisites,
    const std::vector<std::pair<size_t, size_t>>& native_order,
    const std::vector<std::tuple<size_t, bool, size_t, bool>>& queries,
    const std::vector<uint64_t>& boundary_cells) {
  ir::sync::FiniteSyncInput input;
  input.covered_cells = covered_cells;
  input.exact_accesses = exact_accesses;
  input.prerequisites = prerequisites;
  input.native_order = native_order;
  for (const auto& [pipe, present, reads, writes] : occurrences) {
    input.occurrences.push_back({pipe, present, reads, writes});
  }
  const auto result = ir::sync::AnalyzeFiniteSync(input);
  nb::dict output;
  output["exact_accesses"] = result.exact_accesses;
  output["generators"] = nb::cast(result.generators);
  output["demands"] = nb::cast(result.demands);
  output["starts"] = nb::cast(result.starts);
  output["completions"] = nb::cast(result.completions);
  nb::list answers;
  for (const auto& [a, ac, b, bc] : queries) answers.append(result.Precedes(a, ac, b, bc));
  output["queries"] = answers;
  nb::list boundaries;
  for (uint64_t cell : boundary_cells) {
    const auto boundary = result.Boundary(cell);
    if (!boundary) {
      boundaries.append(nb::none());
      continue;
    }
    nb::dict entry;
    entry["first_writer"] = nb::cast(boundary->first_writer);
    entry["last_writer"] = nb::cast(boundary->last_writer);
    entry["first_readers"] = nb::cast(boundary->first_readers);
    entry["last_readers"] = nb::cast(boundary->last_readers);
    boundaries.append(entry);
  }
  output["boundaries"] = boundaries;
  nb::dict work;
  work["access_entries"] = result.work.access_entries;
  work["cell_visits"] = result.work.cell_visits;
  work["reader_visits"] = result.work.reader_visits;
  work["witnesses"] = result.work.witnesses;
  work["candidate_tests"] = result.work.candidate_tests;
  work["demand_joins"] = result.work.demand_joins;
  output["work"] = work;
  return output;
}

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
  entry.ValidateCall(args, result_type, ir::Span::unknown(), {});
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

/**
 * @brief Return DSA-RP recognizer output without running placement.
 *
 * This intentionally lives in the internal testing module: production callers
 * consume the same recognizer through MemRefDsaAdapter, while unit tests need
 * to distinguish edge construction from solver tie-breaking.
 */
nb::list RecognizeDsaReusePenaltiesForTesting(const ir::FunctionPtr& func) {
  const ir::dsa_adapter::AllocationPlan plan = ir::dsa_adapter::BuildDsaAllocationPlan(func);
  const auto penalties =
      ir::dsa_adapter::RecognizeReusePenalties(func, plan, *backend::BackendConfig::GetBackend());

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
    result.append(std::move(edge));
  }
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

// Diagnostics count final emitted sites separately from per-case construction.
// if_sites includes original payload guards. The invocation result also
// compares this count with the original owner to report its added guards.
class PhysicalControlCensus : public ir::IRVisitor {
 public:
  size_t sets = 0, waits = 0, barriers = 0, branches = 0;
  void VisitStmt_(const ir::IfStmtPtr& statement) override {
    ++branches;
    ir::IRVisitor::VisitStmt_(statement);
  }
  void VisitStmt_(const ir::EvalStmtPtr& statement) override {
    const auto call = ir::As<ir::Call>(statement->expr_);
    if (ir::IsOp(call, "system.set_flag")) ++sets;
    if (ir::IsOp(call, "system.wait_flag")) ++waits;
    if (ir::core_affinity::IsPipeBarrier(call)) ++barriers;
  }
  void VisitExpr(const ir::ExprPtr&) override {}
};

size_t DescribeEmittedPhysicalControl(nb::dict& out, const ir::FunctionPtr& function) {
  PhysicalControlCensus emitted;
  emitted.VisitFunction(function);
  out["set_sites"] = emitted.sets;
  out["wait_sites"] = emitted.waits;
  out["barrier_sites"] = emitted.barriers;
  out["if_sites"] = emitted.branches;
  return emitted.branches;
}

nb::dict DescribeLoopReturn(const ir::sync::LoopReturnQualification& result) {
  nb::dict record;
  record["function"] = result.function;
  record["selected"] = result.selected;
  record["reason"] = result.reason;
  record["scope"] = result.scope;
  record["invocations"] = nb::make_tuple(result.empty, result.single, result.repeated);
  record["candidates"] = result.candidates;
  return record;
}

ir::sync::LoopReturnQualification TrialBoundLoopReturn(
    const ir::FunctionPtr& function, const std::string& target, const ir::sync::SyncParameterBounds& parameters,
    std::optional<std::pair<int64_t, int64_t>> blocks, std::optional<int64_t> launch_count,
    const std::optional<std::vector<int>>& eligible, ir::sync::SyncNativeReservations reservations,
    const ir::sync::SyncSchedulePolicy& policy, ir::sync::PhysicalSyncRealization& work) {
  for (const auto& [source, destination, id] : work.native_reserved_ids) {
    reservations[{source, destination}].insert(id);
  }
  auto result = ir::sync::QualifyLoopReturn(function, target, parameters, eligible, reservations, blocks,
                                            launch_count);
  ir::sync::SyncScheduleCandidateReceipt receipt{
      result.scope, "experimental_loop_return", result.selected ? "selected_forced" : "fallback", result.reason};
  if (result.selected) {
    if (!ir::sync::physical::TryCommitSyncControlGrowth(function, result.function, policy, work, receipt)) {
      result.function = function;
      result.selected = false;
      result.reason = receipt.reason;
    }
  }
  receipt.selected = result.selected;
  work.schedule_choices.push_back(std::move(receipt));
  if (result.selected) {
    work.function = result.function;
    ir::sync::FinishSyncScheduleReceipt(result.function, work, policy);
  }
  return result;
}

nb::dict DescribeSchedulePolicy(const ir::sync::SyncSchedulePolicy& policy) {
  nb::dict out;
  out["mode"] = policy.mode;
  out["max_extra_payload_sites"] = policy.max_extra_payload_sites;
  out["max_extra_control_nodes"] = policy.max_extra_control_nodes;
  out["no_clone"] = policy.no_clone;
  out["boundary_motion"] = policy.boundary_motion;
  out["max_loop_extra_payload_sites"] = policy.max_loop_extra_payload_sites;
  out["max_loop_extra_control_nodes"] = policy.max_loop_extra_control_nodes;
  return out;
}
nb::list DescribeSyncAllocationAttempts(const ir::sync::PhysicalSyncRealization& result) {
  nb::list attempts;
  for (const auto& attempt : result.allocation_attempts) {
    nb::dict row;
    row["direction"] = nb::make_tuple(attempt.source, attempt.target);
    row["status"] = attempt.status;
    row["reason"] = attempt.reason;
    row["reuse_queries"] = attempt.reuse_queries;
    attempts.append(row);
  }
  return attempts;
}

nb::dict DescribeSchedule(const ir::sync::PhysicalSyncRealization& result) {
  nb::dict out;
  nb::list choices;
  for (const auto& choice : result.schedule_choices) {
    nb::dict row;
    row["loop"] = choice.loop;
    row["mode"] = choice.mode;
    row["status"] = choice.status;
    row["reason"] = choice.reason;
    row["payload_sites"] = choice.payload_sites;
    row["control_node_bound"] = choice.control_node_bound;
    row["command_sites"] = choice.command_sites;
    nb::list costs;
    for (const auto& cost : choice.model_cost)
      costs.append(nb::make_tuple(cost[0], cost[1], cost[2], cost[3], cost[4], cost[5]));
    row["model_cost"] = costs;
    row["model_scope"] = "standalone_candidate_before_parent_gap_composition";
    row["model_comparable"] = choice.model_comparable;
    row["model_exact"] = choice.model_exact;
    row["selected"] = choice.selected;
    if (choice.loop_allowance) row["loop_allowance"] = nb::cast(*choice.loop_allowance);
    if (choice.leaf_before) row["leaf_before"] = nb::cast(*choice.leaf_before);
    if (choice.leaf_after) row["leaf_after"] = nb::cast(*choice.leaf_after);
    choices.append(row);
  }
  out["choices"] = choices;
  nb::list gaps;
  for (const auto& gap : result.schedule_parent_gaps) {
    nb::dict row;
    row["loop"] = gap.loop;
    row["command_sites"] = gap.command_sites;
    row["before"] = nb::cast(gap.before);
    row["after"] = nb::cast(gap.after);
    row["count_order"] = nb::make_tuple("guards", "expressions", "statements");
    row["scope"] = "parent_gap_after_candidate_selection";
    gaps.append(row);
  }
  out["parent_gaps"] = gaps;
  out["inspected_descriptors"] = result.schedule_inspected_descriptors;
  out["inspected_expressions"] = result.schedule_inspected_expressions;
  out["emitted_payload_sites"] = result.schedule_emitted_payload_sites;
  out["emitted_control_nodes"] = result.schedule_emitted_control_nodes;
  out["emitted_if_sites"] = result.schedule_emitted_if_sites;
  out["emitted_set_sites"] = result.schedule_emitted_set_sites;
  out["emitted_wait_sites"] = result.schedule_emitted_wait_sites;
  out["emitted_barrier_sites"] = result.schedule_emitted_barrier_sites;
  out["payload_growth_debit"] = result.schedule_payload_growth_debit;
  out["control_growth_debit"] = result.schedule_control_growth_debit;
  out["allocation_attempts"] = DescribeSyncAllocationAttempts(result);
  return out;
}
nb::dict DescribeScopedPalette(const ir::sync::ScopedPaletteResult& result);

nb::dict DescribeRegionResources(const ir::sync::SyncRegionResourceSummary& summary) {
  const auto bank_list = [](const ir::sync::SyncEventBankMap& claims) {
    nb::list banks;
    for (const auto& [direction, ids] : claims) {
      for (const auto id : ids) {
        banks.append(nb::make_tuple(direction.first, direction.second, id));
      }
    }
    return banks;
  };
  nb::dict out;
  out["target"] = summary.target;
  out["core"] = summary.core;
  out["native"] = bank_list(summary.native);
  out["consuming"] = bank_list(summary.consuming);
  nb::list dynamic;
  for (const auto& direction : summary.dynamic_consuming) {
    dynamic.append(nb::make_tuple(direction.first, direction.second));
  }
  out["dynamic_consuming"] = dynamic;
  out["terminal_completion_op"] = summary.terminal_completion_op;
  const auto endpoint = [](const ir::sync::SyncRetainedEventEndpoint& item) {
    nb::dict row;
    row["operation"] = item.operation;
    row["visits_outer_first"] = nb::cast(item.visits);
    return row;
  };
  nb::list recurring;
  for (const auto& bank : summary.recurring_banks) {
    nb::dict row;
    row["bank"] = nb::make_tuple(bank.direction.first, bank.direction.second, bank.id);
    row["publish_after"] = endpoint(bank.publish_after);
    row["consume_before"] = endpoint(bank.consume_before);
    recurring.append(row);
  }
  out["recurring_banks"] = recurring;
  return out;
}

nb::dict DescribePhysicalSync(const ir::sync::PhysicalSyncRealization& result) {
  nb::dict out;
  out["function"] = result.function;
  out["schedule"] = DescribeSchedule(result);
  // A standalone realization owns its emitted body. In a shared invocation
  // the individual case receipts describe allocation and the caller reports
  // the shared function's static sites once.
  const bool owns_body = result.function && result.schedule_emitted_control_nodes != 0;
  out["site_counts_scope"] = owns_body ? "emitted_body" : "allocation_case";
  out["set_sites"] = owns_body ? result.schedule_emitted_set_sites : result.set_sites;
  out["wait_sites"] = owns_body ? result.schedule_emitted_wait_sites : result.wait_sites;
  out["barrier_sites"] = owns_body ? result.schedule_emitted_barrier_sites : result.barrier_sites;
  out["guard_sites"] = result.guard_sites;
  out["constructed_guard_sites"] =
      result.guard_sites + result.shared_guard_sites + result.simplified_guard_sites;
  out["shared_guard_sites"] = result.shared_guard_sites;
  out["shared_composed_guard_sites"] = result.shared_composed_guard_sites;
  out["control_statement_visits"] = result.control_statement_visits;
  out["closed_prefix_suffix_visits"] = result.closed_prefix_suffix_visits;
  out["closed_prefix_removed_ack_pairs"] = result.closed_prefix_removed_ack_pairs;
  out["simplified_guard_sites"] = result.simplified_guard_sites;
  out["shared_control_values"] = result.shared_control_values;
  out["cut_domain_interval_visits"] = result.cut_domain_interval_visits;
  out["cut_case_comparisons"] = result.cut_case_comparisons;
  out["coalesced_cut_cases"] = result.coalesced_cut_cases;
  out["case_sequence_visits"] = result.case_sequence_visits;
  out["case_sequence_comparisons"] = result.case_sequence_comparisons;
  out["factored_case_cuts"] = result.factored_case_cuts;
  out["shared_disjoint_case_cuts"] = result.shared_disjoint_case_cuts;
  out["endpoint_domain_entries"] = result.endpoint_domain_entries;
  out["normalized_endpoint_bounds"] = result.normalized_endpoint_bounds;
  out["endpoint_predicates_constructed"] = result.endpoint_predicates_constructed;
  out["control_descriptors"] = result.control_descriptors;
  out["invocation_scheduled_loops"] = result.invocation_scheduled_loops;
  out["invocation_schedule_groups"] = result.invocation_schedule_groups;
  out["invocation_schedule_visits"] = result.invocation_schedule_visits;
  out["invocation_schedule_comparisons"] = result.invocation_schedule_comparisons;
  out["invocation_schedule_model_saving"] = result.invocation_schedule_model_saving;
  out["schedule_name_scans"] = result.schedule_name_scans;
  out["schedule_name_visits"] = result.schedule_name_visits;
  out["regular_schedule_candidates"] = result.regular_schedule_candidates;
  out["regular_schedule_loops"] = result.regular_schedule_loops;
  out["regular_schedule_boundaries"] = result.regular_schedule_boundaries;
  out["regular_schedule_body_copies"] = result.regular_schedule_body_copies;
  out["regular_schedule_payload_copies"] = result.regular_schedule_payload_copies;
  out["regular_schedule_model_saving"] = result.regular_schedule_model_saving;
  out["assigned_schedule_endpoints"] = result.assigned_schedule_endpoints;
  out["schedule_candidates"] = result.schedule_candidates;
  out["scheduled_loops"] = result.scheduled_loops;
  out["schedule_boundary_commands"] = result.schedule_boundary_commands;
  out["schedule_size_refusals"] = result.schedule_size_refusals;
  out["schedule_body_visits"] = result.schedule_body_visits;
  out["schedule_descriptor_visits"] = result.schedule_descriptor_visits;
  out["schedule_original_nodes"] = result.schedule_original_nodes;
  out["schedule_candidate_nodes"] = result.schedule_candidate_nodes;

  out["materialized_control_statements"] = result.materialized_control_statements;
  out["control_expression_visits"] = result.control_expression_visits;
  out["reuse_queries"] = result.reuse_queries;
  out["reserved_lanes"] = result.reserved_lanes;
  out["native_reserved_ids"] = result.native_reserved_ids;
  out["fixed_recolor_proposals"] = result.fixed_recolor_proposals;
  out["fixed_recolor_proof_work"] = result.fixed_recolor_proof_work;
  out["fixed_recolor_merges"] = result.fixed_recolor_merges;
  out["fixed_recolor_guards_removed"] = result.fixed_recolor_guards_removed;
  out["terminal_completion_op"] = result.terminal_completion_op;
  if (result.region_resources) {
    out["region_resources"] = DescribeRegionResources(*result.region_resources);
  }
  nb::list retained;
  for (const auto& child : result.retained_region_resources) {
    retained.append(DescribeRegionResources(child));
  }
  out["retained_region_resources"] = retained;
  out["finite_minimum"] = result.finite_minimum;
  nb::list families;
  static const std::vector<ir::sync::PhysicalSyncFamily> empty_families;
  const auto& family_list = result.assignment ? result.assignment->Families() : empty_families;
  for (const auto& f : family_list) {
    nb::dict row;
    row["source"] = nb::make_tuple(f.source_region, f.source_first, f.source_site);
    row["target"] = nb::make_tuple(f.target_region, f.target_first, f.target_site);
    row["count"] = f.count;
    row["ids"] = nb::cast(f.ids);
    row["protocol_uses"] = nb::cast(f.protocol_uses);
    row["mapping_kind"] = "family-record";
    if (result.assignment && !result.assignment->RawPalettes().empty() && !f.protocol_uses.empty()) {
      const auto& raw = result.assignment->RawPalettes().at(f.protocol_uses.front());
      if (raw.palette) {
        row["mapping_kind"] = "publication-rank";
        row["palette"] = *raw.palette;
      }
    }
    nb::list axes;
    for (const auto& axis : f.axes)
      axes.append(nb::make_tuple(axis.frame, axis.count, axis.source_stride, axis.target_stride));
    row["axes"] = axes;
    families.append(row);
  }
  out["families"] = families;
  nb::list palettes;
  if (result.assignment) {
    for (const auto& palette : result.assignment->Palettes()) {
      nb::dict row;
      const auto& schedule = *palette.certificate->Schedule();
      row["direction"] = nb::make_tuple(schedule.SourcePipe(), schedule.TargetPipe());
      row["ids"] = palette.ids;
      row["publications"] = schedule.Publications();
      row["rank_pieces"] = schedule.Pieces().size();
      palettes.append(row);
    }
  }
  out["palettes"] = palettes;
  nb::list attempts;
  for (const auto& attempt : result.palette_attempts) attempts.append(DescribeScopedPalette(*attempt));
  out["palette_attempts"] = attempts;
  out["allocation_attempts"] = DescribeSyncAllocationAttempts(result);
  out["guarantee"] = "equal selected order under qualified direct-command model";
  out["native_mode"] = "manual a2a3; fresh flags at entry; closed notifications at exit";
  return out;
}

nb::dict DescribeScopedPalette(const ir::sync::ScopedPaletteResult& result) {
  nb::dict out;
  out["status"] = ir::sync::ScopedPaletteStatusName(result.status);
  out["reason"] = result.reason;
  out["attempted_budgets"] = result.attempted_budgets;
  out["publications"] = result.schedule ? result.schedule->Publications() : 0;
  out["grammar_nodes"] = result.work.grammar_nodes;
  out["phase_visits"] = result.work.phase_visits;
  out["domain_visits"] = result.work.domain_visits;
  out["transition_queries"] = result.work.transition_queries;
  out["routing_entries"] = result.work.routing_entries;
  out["boundary_node_visits"] = result.work.boundary_node_visits;
  out["proof_axis_entries"] = result.work.proof_axis_entries;
  nb::list pieces;
  auto digits = [](const std::vector<ir::sync::ScopedPublicationDigit>& input) {
    std::vector<std::tuple<int64_t, int64_t, int64_t>> values;
    for (const auto& d : input) values.emplace_back(d.first, d.step, d.count);
    return values;
  };
  if (result.schedule) {
    for (const auto& piece : result.schedule->Pieces()) {
      nb::dict entry;
      entry["raw_use"] = piece.raw_use;
      entry["rank_base"] = piece.rank_base;
      entry["source"] = digits(piece.source);
      entry["target"] = digits(piece.target);
      entry["coefficients"] = piece.rank_coefficients;
      pieces.append(entry);
    }
  }
  out["pieces"] = pieces;
  return out;
}

void BindTesting(nb::module_& m) {
  // Create a protected submodule for testing utilities
  // This will be accessible as pypto.testing in Python
  nb::module_ testing = m.def_submodule("testing", "Internal testing utilities (do not use in production)");
  testing.def(
      "normalize_buffer_active_domains",
      [](const ir::FunctionPtr& function) {
        ir::BufferActiveDomainWork work;
        const auto result = ir::NormalizeBufferActiveDomains(function, &work);
        nb::dict counts;
        counts["definition_statements"] = work.definition_statements;
        counts["domain_statements"] = work.domain_statements;
        counts["metadata_statements"] = work.metadata_statements;
        counts["metadata_expression_states"] = work.metadata_expression_states;
        counts["metadata_types"] = work.metadata_types;
        counts["scalar_stability_nodes"] = work.scalar_stability_nodes;
        counts["rewritten_statements"] = work.rewritten_statements;
        counts["rewrite_expression_dispatches"] = work.rewrite_expression_dispatches;
        nb::dict output;
        output["candidate"] = result.Candidate();
        output["changed"] = result.Candidate() != result.Original();
        output["work"] = counts;
        return output;
      },
      nb::arg("function"),
      "Inspect the existing prefix normalization candidate and work; this is not whole Buffer admission");
  testing.def("inspect_peer_fifo_protocols", &ir::sync::InspectPeerFifoProtocols, nb::arg("program"),
              "Inspect authored FIFO protocols independently of single-core AutoSync");
  testing.def("test_authored_round_trip_plan", &ir::sync::TestAuthoredRoundTripPlan, nb::arg("program"),
              nb::arg("empty_exclusive_banks"),
              "Replay the paired endpoint planner under hypothetical clean, exclusive FFTS banks");
  testing.def(
      "analyze_peer_transport_effects",
      [](const ir::FunctionPtr& function) {
        namespace peer = ir::cross_core_pipe;
        const auto effects = peer::AnalyzePeerTransportEffects(function);
        nb::dict result, pipes;
        nb::list sites;
        for (const auto& [id, pipe] : effects.pipes) {
          pipes[nb::int_(id)] =
              nb::make_tuple(pipe.direction_mask, pipe.transport_slots, pipe.slot_bytes, pipe.CreditPeriod(),
                             pipe.receive ? pipe.receive->local_slots : 0);
        }
        for (const auto& site : effects.sites) {
          const char* kind = site.kind == peer::PeerTransportKind::Push  ? "push"
                             : site.kind == peer::PeerTransportKind::Pop ? "pop"
                                                                         : "free";
          sites.append(nb::make_tuple(kind, site.pipe_id, ir::MemorySpaceToString(site.memory_space),
                                      ir::PipeTypeToString(site.data_pipe), site.capacity_bytes,
                                      site.ready_offset, site.credit_offset));
        }
        result["unavailable"] = effects.unavailable;
        result["pipes"] = pipes;
        result["sites"] = sites;
        const auto local = peer::AnalyzePeerBorrowUses(function, effects);
        result["borrow_unavailable"] = local.unavailable;
        nb::list borrows;
        for (const auto& borrow : local.borrows) {
          nb::dict readers;
          for (const auto& [pipe, cuts] : borrow.readers) {
            readers[nb::str(ir::PipeTypeToString(pipe).c_str())] = nb::make_tuple(cuts.first, cuts.last);
          }
          borrows.append(nb::make_tuple(borrow.pipe_id, borrow.reuse_distance, borrow.empty, readers));
        }
        result["borrows"] = borrows;
        return result;
      },
      nb::arg("function"), "Inspect per-statement native A2/A3 tile FIFO effects");
  nb::class_<ir::sync::SyncSchedulePolicy>(testing, "SyncSchedulePolicy")
      .def(
          "__init__",
          [](ir::sync::SyncSchedulePolicy* self, std::string mode, size_t payloads, size_t controls,
             bool no_clone, bool boundary_motion, bool keep_allocated_events, size_t loop_payloads,
             size_t loop_controls) {
            new (self) ir::sync::SyncSchedulePolicy{std::move(mode),
                                                    payloads,
                                                    controls,
                                                    no_clone,
                                                    boundary_motion,
                                                    /*defer_payload_flag_folds=*/false,
                                                    keep_allocated_events,
                                                    loop_payloads,
                                                    loop_controls};
          },
          nb::arg("mode") = "auto", nb::arg("max_extra_payload_sites") = 4096,
          nb::arg("max_extra_control_nodes") = 65536, nb::arg("no_clone") = true,
          nb::arg("boundary_motion") = true, nb::kw_only(), nb::arg("keep_allocated_events") = false,
          nb::arg("max_loop_extra_payload_sites") = 28, nb::arg("max_loop_extra_control_nodes") = 2048);

  testing.def(
      "share_sync_command_guards",
      [](const ir::StmtPtr& commands) {
        PhysicalControlCensus census;
        census.VisitStmt(commands);
        ir::sync::PhysicalSyncRealization counters;
        counters.guard_sites = census.branches;
        const auto output = sync_testing::ShareGuards({commands}, counters);
        return std::make_shared<ir::SeqStmts>(output, commands->span_);
      },
      nb::arg("commands"),
      "Test the emitter helper on pure coordinate-guarded physical commands; not arbitrary IR");
  testing.def(
      "encode_bound_sync_guards",
      [](const ir::FunctionPtr& function, bool coalesce_disjoint_flags,
         const ir::sync::SyncParameterBounds& parameters) {
        if (coalesce_disjoint_flags) {
          return ir::sync::physical::FoldFixedScheduleBranches(function, "a2a3", {}, nullptr, parameters);
        }
        return ir::sync::FoldVerifiedSyncBranches(function, "a2a3", nullptr, parameters);
      },
      nb::arg("function"), nb::kw_only(), nb::arg("coalesce_disjoint_flags") = false,
      nb::arg("parameter_bounds") = ir::sync::SyncParameterBounds{},
      "Test the final guard encoding for already bound, literal physical commands");
  testing.def(
      "verify_fixed_sync_encoding",
      [](const ir::FunctionPtr& incumbent, const ir::FunctionPtr& candidate,
         const ir::sync::SyncParameterBounds& parameters, bool allow_loop_phases) {
        return ir::sync::physical::VerifyFixedScheduleEncoding(incumbent, candidate, "a2a3", parameters, {},
                                                               {}, std::nullopt, allow_loop_phases);
      },
      nb::arg("incumbent"), nb::arg("candidate"), nb::kw_only(),
      nb::arg("parameter_bounds") = ir::sync::SyncParameterBounds{}, nb::arg("allow_loop_phases") = false,
      "Check the candidate's literal command stream against the certified original cuts");
  testing.def(
      "qualify_loop_return_schedule",
      [](const ir::FunctionPtr& owner, const ir::sync::SyncParameterBounds& parameters,
         const std::optional<std::vector<int>>& eligible,
         const std::vector<std::tuple<ir::PipeType, ir::PipeType, int>>& reservations,
         std::optional<std::pair<int64_t, int64_t>> blocks, std::optional<int64_t> launch_count) {
        ir::sync::SyncNativeReservations native;
        for (const auto& [source, destination, id] : reservations) {
          native[{source, destination}].insert(id);
        }
        return DescribeLoopReturn(ir::sync::QualifyLoopReturn(owner, "a2a3", parameters, eligible, native,
                                                             blocks, launch_count));
      },
      nb::arg("owner"), nb::kw_only(), nb::arg("parameter_bounds") = ir::sync::SyncParameterBounds{},
      nb::arg("eligible_ids") = std::nullopt,
      nb::arg("reserved") = std::vector<std::tuple<ir::PipeType, ir::PipeType, int>>{},
      nb::arg("block_bounds") = nb::none(), nb::arg("launch_count") = nb::none(),
      "Check a loop-return trial by finite replay or induction over qualified runtime visits");
  testing.def("retains_authored_peer_prefix", &ir::sync::RetainsAuthoredPeerPrefix, nb::arg("prefix"),
              nb::arg("body"), nb::arg("entry"), "Check SSA definitions at an original authored entry cut");
  testing.def(
      "proves_region_prefix_completion",
      [](ir::PipeType source, ir::sync::PipeMask pending, ir::PipeType issue, ir::sync::PipeMask acquired) {
        return ir::sync::ProvesEntryPrefixBefore({source, pending}, issue, acquired);
      },
      nb::arg("source"), nb::arg("pending"), nb::arg("issue"), nb::arg("acquired"),
      "Test the physical pipe mask boundary of a region entry prefix");
  testing.def(
      "inspect_sync_scalar_plan",
      [](const ir::StmtPtr& commands) {
        using ir::sync::physical::ControlForest;
        using ir::sync::physical::ControlSequence;
        using ir::sync::physical::FreezeCommandForest;
        using ir::sync::physical::FrozenCommandForest;
        ir::sync::PhysicalSyncRealization work;
        ControlForest forest{sync_testing::ImportCommands(commands, work)};
        const auto plan = FreezeCommandForest(forest, work);
        std::map<std::string, size_t> result;
        const auto expressions = work.control_expression_visits;
        result["same_instance"] = FreezeCommandForest(forest, work) == plan;
        auto copy = forest;
        result["copy_reuses"] = FreezeCommandForest(copy, work) == plan;
        result["reuse_expression_visits"] = work.control_expression_visits - expressions;
        auto moved = std::move(copy);
        result["move_reuses"] = FreezeCommandForest(moved, work) == plan;
        moved.push_back(ControlSequence({}, commands->span_, work));
        const auto extended = FreezeCommandForest(moved, work);
        result["append_invalidates"] = extended != plan;
        std::swap(moved.front(), moved.back());
        result["reorder_invalidates"] = FreezeCommandForest(moved, work) != extended;
        moved.clear();
        result["clear_invalidates"] = FreezeCommandForest(moved, work)->commands.empty();
        auto count = [&](auto&& self, const FrozenCommandForest& scope) -> void {
          for (const auto& command : scope.commands) {
            for (size_t i = 0; i < command.scalar_cost.size(); ++i)
              result["cost_" + std::to_string(i)] += command.scalar_cost[i];
            if (command.body) self(self, *command.body);
            if (command.alternative) self(self, *command.alternative);
          }
        };
        count(count, *plan);
        return result;
      },
      nb::arg("commands"));
  testing.def("materialize_sync_command_values", &sync_testing::MaterializeValues, nb::arg("owner"),
              nb::arg("commands"), "Emitter-only pure command value sharing");
  testing.def(
      "emit_sync_command_cases",
      [](const ir::ExprPtr& block, const std::vector<std::pair<int64_t, int64_t>>& possible,
         const std::vector<std::tuple<int64_t, int64_t, ir::StmtPtr>>& supplied) {
        std::vector<sync_testing::CommandCase> cases;
        for (const auto& [lo, hi, body] : supplied) cases.push_back({{lo, hi}, body});
        ir::sync::PhysicalSyncRealization work;
        return std::make_shared<ir::SeqStmts>(
            sync_testing::EmitCases(block, possible, cases, work, ir::Span::unknown()), ir::Span::unknown());
      },
      nb::arg("block"), nb::arg("possible"), nb::arg("cases"),
      "Emitter-only case aggregation under a supplied possible cut domain; unknown means full domain");

  testing.def(
      "inspect_sync_invocation_groups",
      [](const ir::FunctionPtr& owner,
         const std::vector<std::tuple<int64_t, int64_t, ir::StmtPtr>>& supplied) {
        std::vector<sync_testing::CommandCase> cases;
        for (const auto& [lo, hi, body] : supplied) cases.push_back({{lo, hi}, body});
        auto [groups, work] = sync_testing::InspectGroups(owner, cases);
        nb::dict out;
        out["descriptor_nodes"] = work.control_descriptors;
        out["comparisons"] = work.invocation_schedule_comparisons;
        out["groups"] = nb::cast(groups);
        return out;
      },
      nb::arg("owner"), nb::arg("cases"),
      "Inspect structural complete-schedule groups only; no profitability or protocol certification");

  testing.def(
      "emit_sync_boundary_commands",
      [](const ir::FunctionPtr& owner,
         const std::vector<std::tuple<ir::CallPtr, ir::StmtPtr, ir::StmtPtr>>& cuts, bool enabled,
         bool validate_scope, std::optional<size_t> phase_growth_limit,
         std::optional<size_t> payload_growth_limit) {
        return DescribePhysicalSync(sync_testing::EmitBoundaries(owner, cuts, enabled, validate_scope,
                                                                 phase_growth_limit, payload_growth_limit));
      },
      nb::arg("owner"), nb::arg("cuts"), nb::arg("enabled") = true, nb::arg("validate_scope") = false,
      nb::arg("phase_growth_limit") = nb::none(), nb::arg("payload_growth_limit") = nb::none(),
      "Emitter-only boundary schedule and optional guard factoring for original cuts");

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

  testing.def("recognize_dsa_reuse_penalties", &RecognizeDsaReusePenaltiesForTesting, nb::arg("function"),
              "Return recognized DSA-RP edges without running placement");

  testing.def(
      "check_sync_assignment_contract",
      [](const ir::FunctionPtr& function, const std::string& change) {
        auto analysis = ir::sync::AnalyzeCompactSync(ir::sync::ImportPlacedSync(function, true));
        auto logical = ir::sync::RealizeCompactSync(analysis).function;
        auto stripped = ir::sync::StripStructuredLogicalSync(logical, true);
        auto input = ir::sync::ImportSyncPayloads(stripped.function, "a2a3");
        auto protocol = ir::sync::ParseScopedTokenProtocol(logical, std::move(input), stripped.loops);
        auto order = ir::sync::PrepareScopedTokenOrder(protocol);
        const auto& context = order->Input();
        const auto result =
            ir::sync::AllocateDirectSync(context, order->Families(), order->View(), "a2a3", std::nullopt);
        const auto& assignment = result.assignment;
        INTERNAL_CHECK(assignment) << "Missing completed assignment";
        const auto copy = result;
        nb::dict out;
        out["shared_family_storage"] = &result.assignment->Families() == &copy.assignment->Families();
        out["families"] = result.assignment->Families().size();
        if (change == "preassigned_ids") {
          auto families = order->Families();  // Deliberately invalid diagnostic input.
          CHECK(!families.empty()) << "Expected a nonempty diagnostic plan";
          families.front().ids = {99};
          ir::sync::AllocateDirectSync(context, std::move(families), order->View(), "a2a3", std::nullopt);
        } else if (change == "none" || change == "target") {
          assignment->ValidateFor(context, change == "target" ? "a5" : "a2a3");
        } else {
          // Production input is immutable and privately owned by the protocol.
          // Copies, including edited copies, cannot borrow its assignment.
          auto foreign = context;
          if (change == "owner")
            foreign.owner = nullptr;
          else if (change == "domain")
            foreign.block_bounds = std::make_pair(123, 456);
          else if (change == "frame")
            ++foreign.segments.front().count;
          else
            CHECK(change == "foreign_input") << "Unknown assignment diagnostic mutation";
          assignment->ValidateFor(foreign, "a2a3");
        }
        return out;
      },
      nb::arg("function"), nb::arg("change") = "none",
      "Test immutable assignment storage and rejection of foreign or changed synchronous contexts");

  nb::class_<ir::sync::CompactSyncResult>(testing, "CompactSyncAnalysis")
      .def(
          "realize",
          [](const ir::sync::CompactSyncResult& analysis) {
            const auto result = ir::sync::RealizeCompactSync(analysis);
            nb::dict out;
            out["function"] = result.function;
            out["record_sites"] = result.record_sites;
            out["wait_sites"] = result.wait_sites;
            out["guarded_wait_sites"] = result.guarded_wait_sites;
            out["carried_tokens"] = result.carried_tokens;
            out["name_scan_visits"] = result.name_scan_visits;
            out["name_scan_nodes"] = result.name_scan_nodes;
            out["guarantee"] = "equal selected order under the admitted logical-token model";
            return out;
          },
          "Realize retained demands with logical completion tokens; no physical allocation")
      .def(
          "realize_physical",
          [](const ir::sync::CompactSyncResult& analysis, const std::string& target,
             const std::optional<std::vector<int>>& eligible_ids,
             const ir::sync::SyncSchedulePolicy& policy) {
            const auto result = sync_testing::RealizeDemandPlan(analysis, target, eligible_ids, policy);
            auto out = DescribePhysicalSync(result);
            out["schedule_policy"] = DescribeSchedulePolicy(policy);
            nb::dict case_sites;
            case_sites["set_sites"] = result.set_sites;
            case_sites["wait_sites"] = result.wait_sites;
            case_sites["barrier_sites"] = result.barrier_sites;
            case_sites["guard_sites"] = result.guard_sites;
            out["case_sites"] = case_sites;
            DescribeEmittedPhysicalControl(out, result.function);
            return out;
          },
          nb::arg("target"), nb::arg("eligible_ids") = nb::none(), nb::kw_only(),
          nb::arg("schedule_policy") = ir::sync::SyncSchedulePolicy{},
          "Test retained-demand insertion through the production token lowering pipeline")
      .def(
          "describe", [](const ir::sync::CompactSyncResult& result) { return DescribeCompactSync(result); },
          "Inspect retained analysis without additional construction")
      .def(
          "expand_retained_demands",
          [](const ir::sync::CompactSyncResult& result, size_t maximum) {
            return sync_testing::ExpandRetainedDemands(result, maximum);
          },
          nb::arg("max_payloads"), "Bounded audit expansion of retained records; never reruns analysis")
      .def(
          "export_scoped_demands",
          [](const ir::sync::CompactSyncResult& result) -> nb::object {
            const auto owned = result.ExportScopedDemands();
            if (!owned) return nb::none();
            nb::dict out;
            nb::list families;
            for (const auto& family : owned->families) {
              nb::dict item;
              item["source"] = family.source;
              item["target"] = family.target;
              nb::list axes;
              for (const auto& axis : family.axes)
                axes.append(nb::make_tuple(axis.frame, axis.count, axis.source_stride, axis.target_stride));
              item["axes"] = axes;
              families.append(item);
            }
            out["families"] = families;
            out["visited_source_nodes"] = owned->visited_source_nodes;
            out["visited_merge_nodes"] = owned->visited_merge_nodes;
            out["coordinate_entries"] = owned->coordinate_entries;
            return out;
          },
          "Export cached compact demand families in original source frames; not a physical certificate")
      .def(
          "precedes",
          [](const ir::sync::CompactSyncResult& result, const ir::sync::Occurrence& a, bool sc,
             const ir::sync::Occurrence& b, bool tc) { return result.Precedes(a, sc, b, tc); },
          nb::arg("source"), nb::arg("source_completion"), nb::arg("target"), nb::arg("target_completion"),
          "Query original segment/visit/site events")
      .def("boundary", &CompactBoundary, nb::arg("storage"), nb::arg("row"), nb::arg("column"),
           nb::arg("parameters") = std::map<size_t, int64_t>{}, nb::arg("block_index") = nb::none(),
           "Exact modeled point selector, or None for unavailable domain")
      .def("boundary_slot", &CompactSlotBoundary, nb::arg("storage"), nb::arg("slot"), nb::arg("row"),
           nb::arg("column"), nb::arg("parameters") = std::map<size_t, int64_t>{},
           nb::arg("block_index") = nb::none(),
           "Exact modeled point selector with explicit physical slot identity");
  nb::class_<ir::sync::ScopedPublicationSchedule>(testing, "ScopedPublicationSchedule")
      .def_prop_ro("publications", &ir::sync::ScopedPublicationSchedule::Publications)
      .def("certify", [](std::shared_ptr<const ir::sync::ScopedPublicationSchedule> schedule,
                         const ir::sync::ScopedTokenOrder& order, int64_t budget) {
        return DescribeScopedPalette(ir::sync::CertifyScopedPalette(order, std::move(schedule), budget));
      });
  nb::class_<ir::sync::ScopedTokenOrder>(testing, "ScopedTokenOrder")
      .def("precedes", &ir::sync::ScopedTokenOrder::Precedes)
      .def("uniform", &ir::sync::ScopedTokenOrder::Uniform)
      .def("verify_fixed_bank",
           [](const ir::sync::ScopedTokenOrder& order, const std::vector<size_t>& raw_uses, size_t maximum) {
             size_t remaining = maximum;
             const bool proved = ir::sync::VerifyScopedBankReuse(order, raw_uses, remaining);
             return nb::make_tuple(proved, maximum - remaining);
           },
           nb::arg("raw_uses"), nb::arg("work") = 32768)
      .def("publication_schedule",
           [](const ir::sync::ScopedTokenOrder& order, ir::PipeType source, ir::PipeType target) {
             const auto result = ir::sync::BuildScopedPublicationSchedule(order, source, target);
             CHECK(result.schedule) << result.reason;
             return result.schedule;
           })
      .def("palette",
           [](const ir::sync::ScopedTokenOrder& order, ir::PipeType source, ir::PipeType target,
              int64_t budget) {
             // Diagnostic one-shot composition of the actual retained services.
             auto built = ir::sync::BuildScopedPublicationSchedule(order, source, target);
             if (!built.schedule) return DescribeScopedPalette(built);
             auto result = ir::sync::CertifyScopedPalette(order, built.schedule, budget);
             result.work.grammar_nodes += built.work.grammar_nodes;
             result.work.phase_visits += built.work.phase_visits;
             result.work.domain_visits += built.work.domain_visits;
             result.work.rank_pieces += built.work.rank_pieces;
             result.work.routing_entries += built.work.routing_entries;
             return DescribeScopedPalette(result);
           })
      .def_prop_ro("region_frames",
                   [](const ir::sync::ScopedTokenOrder& order) {
                     std::vector<std::vector<ir::ForStmtPtr>> result;
                     for (const auto& segment : order.Input().segments) {
                       std::vector<ir::ForStmtPtr> frames;
                       for (const auto& frame : segment.nested_frames) frames.push_back(frame.loop);
                       result.push_back(std::move(frames));
                     }
                     return result;
                   })
      .def("prove_transition",
           [](const ir::sync::ScopedTokenOrder& order, const ir::sync::Occurrence& consumer,
              const ir::sync::Occurrence& producer,
              const std::vector<std::tuple<ir::ForStmtPtr, int64_t, int64_t, int64_t, int64_t, int64_t>>&
                  axes) {
             ir::sync::ScopedEventTransition query{consumer, producer, {}};
             for (const auto& [frame, count, source, target, source_step, target_step] : axes)
               query.axes.push_back({frame, count, source, target, source_step, target_step});
             return order.ProveTransition(query);
           })
      .def("validate_token_owner",
           [](const ir::sync::ScopedTokenOrder& order, const ir::FunctionPtr& function) {
             CHECK(order.Protocol()->Tokens() == function)
                 << "Unassigned synchronization protocol belongs to different token IR";
           })
      .def_prop_ro("summary_nodes", &ir::sync::ScopedTokenOrder::SummaryNodes)
      .def_prop_ro("interface_entries", &ir::sync::ScopedTokenOrder::InterfaceEntries)
      .def_prop_ro("witness_attempts", &ir::sync::ScopedTokenOrder::WitnessAttempts)
      .def_prop_ro("candidate_visits", &ir::sync::ScopedTokenOrder::CandidateVisits)
      .def_prop_ro("binary_probes", &ir::sync::ScopedTokenOrder::BinaryProbes)
      .def("reuse",
           [](const ir::sync::ScopedTokenOrder& order, size_t i) { return order.View().scoped_reuse(i); })
      .def("barrier", &ir::sync::ScopedTokenOrder::HasAdjacentBarrierSource)
      .def(
          "realize_legacy",
          [](const ir::sync::ScopedTokenOrder& order, const std::optional<std::vector<int>>& eligible_ids,
             bool recolor, const std::vector<std::tuple<ir::PipeType, ir::PipeType, int>>& native_reserved_ids) {
            const auto prepared = ir::sync::PrepareScopedTokenOrder(order.Protocol());
            auto view = prepared->View();
            view.scoped_palette = {};
            if (!recolor) view.scoped_bank_reuse = {};
            ir::sync::SyncNativeReservations reservations;
            for (const auto& [src, dst, id] : native_reserved_ids) reservations[{src, dst}].insert(id);
            return DescribePhysicalSync(ir::sync::RealizeDirectSync(prepared->Input(), prepared->Families(),
                                                                    view, prepared->Input().hardware_target,
                                                                    eligible_ids, {}, reservations));
          },
          nb::arg("eligible_ids") = nb::none(), nb::arg("recolor") = true,
          nb::arg("native_reserved_ids") = std::vector<std::tuple<ir::PipeType, ir::PipeType, int>>{})
      .def(
          "realize",
          [](const ir::sync::ScopedTokenOrder& order, const std::string& target,
             const std::optional<std::vector<int>>& eligible_ids) {
            const auto prepared = ir::sync::PrepareScopedTokenOrder(order.Protocol());
            return ir::sync::RealizeDirectSync(prepared->Input(), prepared->Families(), prepared->View(),
                                               target, eligible_ids)
                .function;
          },
          nb::arg("target") = "a2a3", nb::arg("eligible_ids") = nb::none());
  testing.def("check_generated_logical_sync", &ir::sync::CheckGeneratedLogicalSync, nb::arg("function"),
              "Check insertion-owned logical IR using the production internal-error boundary");
  testing.def(
      "freeze_finite_sync_plan",
      [](const ir::FunctionPtr& owner, const std::string& target,
         const std::optional<std::vector<int>>& eligible) {
        const auto data = ir::sync::FreezeFiniteLogicalSyncPlan(owner, target, eligible);
        return nb::bytes(reinterpret_cast<const char*>(data.data()), data.size());
      },
      nb::arg("function"), nb::arg("target") = "a2a3", nb::kw_only(), nb::arg("eligible_ids") = nb::none(),
      "Serialize a verified finite physical plan before emission");
  testing.def(
      "emit_finite_sync_plan",
      [](const ir::FunctionPtr& owner, const nb::bytes& plan, const std::string& target,
         const std::optional<std::vector<int>>& eligible) {
        const auto* bytes = static_cast<const uint8_t*>(plan.data());
        const std::vector<uint8_t> data(bytes, bytes + plan.size());
        return ir::sync::EmitFiniteLogicalSyncPlan(owner, target, eligible, data).function;
      },
      nb::arg("function"), nb::arg("plan"), nb::arg("target") = "a2a3", nb::kw_only(),
      nb::arg("eligible_ids") = nb::none(), "Verify and emit a portable finite plan without reallocating");
  testing.def(
      "corrupt_finite_sync_plan",
      [](const ir::FunctionPtr& owner, const nb::bytes& plan, const std::string& mutation,
         const std::string& target) {
        const auto* bytes = static_cast<const uint8_t*>(plan.data());
        const std::vector<uint8_t> saved(bytes, bytes + plan.size());
        auto parsed = ir::sync::RebindFlatPhysicalSyncPlan(owner, target, saved);
        if (mutation == "remove_barrier") {
          CHECK(!parsed.barriers.empty()) << "Expected an original barrier";
          parsed.barriers.pop_back();
        } else if (mutation == "reuse_unconsumed") {
          CHECK(parsed.handoffs.size() == 2) << "Expected two original uses";
          parsed.handoffs[1].id = parsed.handoffs[0].id;
        } else {
          CHECK(mutation == "native_id" && parsed.handoffs.size() == 1)
              << "Unknown physical plan test mutation";
          auto& handoff = parsed.handoffs.front();
          const auto reserved = parsed.resources.reservations.find({handoff.source, handoff.destination});
          CHECK(reserved != parsed.resources.reservations.end() && !reserved->second.empty())
              << "Expected a native reservation";
          handoff.id = *reserved->second.begin();
        }
        const auto data = ir::sync::SerializeFlatPhysicalSyncPlan(owner, parsed);
        return nb::bytes(reinterpret_cast<const char*>(data.data()), data.size());
      },
      nb::arg("function"), nb::arg("plan"), nb::arg("mutation"), nb::arg("target") = "a2a3",
      "Create a malformed serialized plan for verifier regression tests");
  testing.def(
      "freeze_closed_prefix_sync_plan",
      [](const ir::FunctionPtr& owner, const std::string& target,
         const std::optional<std::vector<int>>& eligible, const ir::sync::SyncParameterBounds& parameters,
         const std::optional<std::pair<int64_t, int64_t>>& blocks, bool complete_invocation) {
        auto data = ir::sync::FreezeClosedPrefixSyncPlan(owner, target, eligible, parameters, blocks,
                                                         complete_invocation);
        return nb::bytes(reinterpret_cast<const char*>(data.data()), data.size());
      },
      nb::arg("function"), nb::arg("target") = "a2a3", nb::kw_only(), nb::arg("eligible_ids") = nb::none(),
      nb::arg("parameter_bounds") = ir::sync::SyncParameterBounds{}, nb::arg("block_bounds") = nb::none(),
      nb::arg("complete_invocation") = false,
      "Freeze a qualified original-cut overlay before any physical command emission");
  testing.def(
      "emit_closed_prefix_sync_plan",
      [](const ir::FunctionPtr& owner, const nb::bytes& plan, const std::string& target,
         const std::optional<std::vector<int>>& eligible, const ir::sync::SyncParameterBounds& parameters,
         const std::optional<std::pair<int64_t, int64_t>>& blocks, bool complete_invocation) {
        const auto* bytes = static_cast<const uint8_t*>(plan.data());
        const std::vector<uint8_t> data(bytes, bytes + plan.size());
        return ir::sync::RebindClosedPrefixSyncPlan(owner, target, eligible, parameters, blocks,
                                                    complete_invocation, data)
            .function;
      },
      nb::arg("function"), nb::arg("plan"), nb::arg("target") = "a2a3", nb::kw_only(),
      nb::arg("eligible_ids") = nb::none(), nb::arg("parameter_bounds") = ir::sync::SyncParameterBounds{},
      nb::arg("block_bounds") = nb::none(), nb::arg("complete_invocation") = false,
      "Rebind an original-cut overlay and emit the verified commands");
  testing.def(
      "check_retained_recipe_banks",
      [](const ir::StmtPtr& recipe, const std::vector<std::tuple<ir::PipeType, ir::PipeType, int>>& claims) {
        ir::sync::SyncEventBankMap banks;
        for (const auto& [source, destination, id] : claims) {
          banks[{source, destination}].insert(id);
        }
        ir::sync::CheckRetainedRecipeBanks(recipe, banks);
      },
      nb::arg("recipe"), nb::arg("claims"), "Check a bound child recipe's literal directional bank claims");
  testing.def(
      "edit_closed_prefix_sync_plan",
      [](const nb::bytes& plan, ir::PipeType source, ir::PipeType target, int old_id,
         const std::optional<int>& new_id) {
        const auto* bytes = static_cast<const uint8_t*>(plan.data());
        const auto envelope = ir::As<ir::Function>(
            ir::serialization::Deserialize(std::vector<uint8_t>(bytes, bytes + plan.size())));
        constexpr char commands_key[] = "pypto.closed_prefix_plan.commands";
        CHECK(envelope && envelope->HasAttr(commands_key)) << "Expected a closed-prefix plan";
        auto commands = envelope->GetAttr<std::vector<int32_t>>(commands_key);
        bool changed = false;
        for (size_t i = 0; i < commands.size();) {
          CHECK(commands.size() - i >= 2) << "Invalid test plan cut";
          const auto count_index = i + 1;
          const auto count = commands[count_index];
          i += 2;
          CHECK(count >= 0 && static_cast<size_t>(count) <= (commands.size() - i) / 4)
              << "Invalid test plan command count";
          for (int slot = 0; slot < count; ++slot) {
            const auto kind = static_cast<ir::sync::replay::StepKind>(commands[i]);
            if (commands[i + 1] == static_cast<int32_t>(source) &&
                commands[i + 2] == static_cast<int32_t>(target) && commands[i + 3] == old_id) {
              if (new_id) {
                commands[i + 3] = *new_id;
                changed = true;
              } else if (!changed && kind == ir::sync::replay::StepKind::Wait) {
                auto first = commands.begin() + static_cast<std::ptrdiff_t>(i);
                commands.erase(first, first + 4);
                --commands[count_index];
                changed = true;
                continue;
              }
            }
            i += 4;
          }
        }
        CHECK(changed) << "Expected a matching directional command";
        auto edited = std::make_shared<ir::Function>(*envelope);
        for (auto& [key, value] : edited->attrs_) {
          if (key == commands_key) {
            value = std::move(commands);
            break;
          }
        }
        const auto data = ir::serialization::Serialize(edited);
        return nb::bytes(reinterpret_cast<const char*>(data.data()), data.size());
      },
      nb::arg("plan"), nb::arg("source"), nb::arg("target"), nb::arg("old_id"),
      nb::arg("new_id") = nb::none(), "Change a directional ID or drop the matching WAIT in a test archive");
  testing.def(
      "edit_reader_sync_plan",
      [](const nb::bytes& plan, const std::string& field, size_t index, const std::optional<int32_t>& replacement) {
        CHECK(field == "reader_cuts" || field == "reader_ids") << "Unknown reader placement field";
        const auto key = "pypto.closed_prefix_plan." + field;
        const auto* bytes = static_cast<const uint8_t*>(plan.data());
        const auto envelope = ir::As<ir::Function>(
            ir::serialization::Deserialize(std::vector<uint8_t>(bytes, bytes + plan.size())));
        CHECK(envelope && envelope->HasAttr(key)) << "Expected a reader placement archive";
        auto values = envelope->GetAttr<std::vector<int32_t>>(key);
        CHECK(index < values.size()) << "Reader placement field index is out of range";
        if (replacement) {
          values[index] = *replacement;
        } else {
          values.erase(values.begin() + static_cast<std::ptrdiff_t>(index));
        }
        auto edited = std::make_shared<ir::Function>(*envelope);
        for (auto& [name, value] : edited->attrs_) {
          if (name == key) {
            value = std::move(values);
            break;
          }
        }
        const auto data = ir::serialization::Serialize(edited);
        return nb::bytes(reinterpret_cast<const char*>(data.data()), data.size());
      },
      nb::arg("plan"), nb::arg("field"), nb::arg("index"), nb::arg("replacement") = nb::none(),
      "Modify a serialized reader placement for verifier regression tests");
  const auto guarded_protocol = [](const ir::FunctionPtr& owner, const std::string& target) {
    ir::CheckLogicalSync(owner);
    const auto stripped = ir::sync::StripStructuredLogicalSync(owner, true);
    auto input = ir::sync::ImportSyncPayloads(stripped.function, target);
    return ir::sync::ParseScopedTokenProtocol(owner, std::move(input), stripped.loops);
  };
  testing.def(
      "freeze_guarded_sync_plan",
      [guarded_protocol](const ir::FunctionPtr& owner, const std::string& target) {
        const auto order = ir::sync::PrepareScopedTokenOrder(guarded_protocol(owner, target));
        const auto& input = order->Input();
        auto work =
            ir::sync::AllocateDirectSync(input, order->Families(), order->View(), target, std::nullopt);
        const ir::sync::SyncSchedulePolicy policy{"guarded", 0, 0, true, false};
        std::vector<uint8_t> archive;
        const auto function = ir::sync::physical::CompileAssignedSyncSchedule(
            input.owner, {{&input, work.assignment, &work}}, {0, 0}, policy, &archive);
        return nb::make_tuple(nb::bytes(reinterpret_cast<const char*>(archive.data()), archive.size()),
                              function);
      },
      nb::arg("function"), nb::arg("target") = "a2a3",
      "Freeze a bounded verified guarded schedule at its original payload cuts");
  testing.def(
      "emit_guarded_sync_plan",
      [guarded_protocol](const ir::FunctionPtr& owner, const nb::bytes& plan, const std::string& target,
                         const std::optional<std::vector<int>>& eligible) {
        const auto* bytes = static_cast<const uint8_t*>(plan.data());
        return ir::sync::RebindGuardedSyncPlan(*guarded_protocol(owner, target), target, eligible,
                                               std::vector<uint8_t>(bytes, bytes + plan.size()));
      },
      nb::arg("function"), nb::arg("plan"), nb::arg("target") = "a2a3", nb::kw_only(),
      nb::arg("eligible_ids") = nb::none(),
      "Rebind a guarded plan to the supplied original and verify without scheduling or allocating");
  testing.def(
      "lower_sync_schedule",
      [](const ir::FunctionPtr& function, const std::string& target,
         const ir::sync::SyncParameterBounds& parameters, std::optional<std::pair<int64_t, int64_t>> blocks,
         const ir::sync::SyncSchedulePolicy& policy, const std::optional<std::vector<int>>& eligible_ids,
         std::optional<int64_t> launch_count, bool complete_invocation,
         const std::vector<std::tuple<ir::PipeType, ir::PipeType, int>>& native_reserved_ids, bool loop_return_trial) {
        ir::sync::SyncNativeReservations reservations;
        for (const auto& [source, destination, id] : native_reserved_ids) reservations[{source, destination}].insert(id);
        auto result =
            ir::sync::LowerLogicalSync(function, target, eligible_ids, parameters, blocks, policy,
                                       ir::sync::SyncExternalPolicy::Geometry, launch_count, reservations,
                                       /*dry_run_only=*/false, complete_invocation);
        nb::dict out;
        INTERNAL_CHECK(!result.physical_cases.empty());
        auto& receipt = result.physical_cases.front();
        if (loop_return_trial) {
          const auto trial = TrialBoundLoopReturn(result.function, target, parameters, blocks, launch_count,
                                                  eligible_ids, reservations, policy, receipt);
          out["loop_return"] = DescribeLoopReturn(trial);
          if (trial.selected) {
            result.function = trial.function;
            result.set_sites = receipt.schedule_emitted_set_sites;
            result.wait_sites = receipt.schedule_emitted_wait_sites;
          }
        }
        out["function"] = result.function;
        const bool has_tokens = ir::sync::HasLogicalSync(function);
        out["set_sites"] = has_tokens ? result.set_sites : receipt.schedule_emitted_set_sites;
        out["wait_sites"] = has_tokens ? result.wait_sites : receipt.schedule_emitted_wait_sites;
        out["barrier_sites"] = receipt.schedule_emitted_barrier_sites;
        out["if_sites"] = receipt.schedule_emitted_if_sites;
        nb::list cases;
        for (const auto& item : result.physical_cases) cases.append(DescribePhysicalSync(item));
        out["physical_cases"] = cases;
        out["schedule"] = DescribeSchedule(receipt);
        out["schedule_policy"] = DescribeSchedulePolicy(policy);
        return out;
      },
      nb::arg("function"), nb::arg("target") = "a2a3",
      nb::arg("parameter_bounds") = ir::sync::SyncParameterBounds{}, nb::arg("block_bounds") = nb::none(),
      nb::kw_only(), nb::arg("schedule_policy") = ir::sync::SyncSchedulePolicy{},
      nb::arg("eligible_ids") = nb::none(), nb::arg("launch_count") = nb::none(),
      nb::arg("complete_invocation") = false,
      nb::arg("native_reserved_ids") = std::vector<std::tuple<ir::PipeType, ir::PipeType, int>>{},
      nb::arg("loop_return_trial") = false,
      "Run production token lowering with supplied invocation evidence and imported native reservations");
  testing.def(
      "analyze_scoped_token_order",
      [](const ir::FunctionPtr& function, const std::string& target,
         const ir::sync::SyncParameterBounds& parameters, std::optional<std::pair<int64_t, int64_t>> blocks) {
        ir::CheckLogicalSync(function);
        auto stripped = ir::sync::StripStructuredLogicalSync(function, true);
        auto input = ir::sync::ImportSyncPayloads(stripped.function, target, parameters, blocks);
        auto families = ir::sync::ParseScopedTokenProtocol(function, input, stripped.loops);
        return std::make_shared<ir::sync::ScopedTokenOrder>(std::move(families));
      },
      nb::arg("function"), nb::arg("target") = "a2a3",
      nb::arg("parameter_bounds") = ir::sync::SyncParameterBounds{}, nb::arg("block_bounds") = nb::none());
  testing.def(
      "inspect_scoped_token_families",
      [](const ir::FunctionPtr& function, const std::string& target,
         const ir::sync::SyncParameterBounds& parameters, std::optional<std::pair<int64_t, int64_t>> blocks,
         bool prepare) {
        ir::CheckLogicalSync(function);
        auto stripped = ir::sync::StripStructuredLogicalSync(function, true);
        const auto input = ir::sync::ImportSyncPayloads(stripped.function, target, parameters, blocks);
        ir::sync::ScopedTokenWork work;
        auto protocol = ir::sync::ParseScopedTokenProtocol(function, input, stripped.loops, &work);
        auto families = protocol->Families();
        const auto raw_count = families.size();
        if (prepare) families = ir::sync::PrepareScopedTokenOrder(protocol, &work)->Families();
        nb::dict out;
        nb::list cuts;
        for (const auto& cut : protocol->Cuts())
          cuts.append(nb::make_tuple(cut.region, cut.site, cut.before, cut.after));
        out["protocol_cuts"] = cuts;
        out["raw_family_count"] = raw_count;
        out["prepared"] = prepare;
        out["function"] = stripped.function;
        nb::dict counts;
        counts["read_statement_visits"] = work.statements;
        counts["waits_inspected"] = work.waits_inspected;
        counts["inactive_waits"] = work.inactive_waits;
        counts["families"] = work.families;
        counts["equation_visits"] = work.equation_visits;
        counts["capture_specializations"] = work.capture_specializations;
        counts["union_candidates"] = work.union_candidates;
        counts["union_merges"] = work.union_merges;
        counts["union_passes"] = work.union_passes;
        counts["union_reuse_checks"] = work.union_reuse_checks;
        counts["union_reuse_refusals"] = work.union_reuse_refusals;
        out["work"] = counts;
        nb::list rows, regions;
        for (const auto& family : families) {
          nb::dict row;
          row["source"] = nb::make_tuple(family.source_region, family.source_first, family.source_site);
          row["target"] = nb::make_tuple(family.target_region, family.target_first, family.target_site);
          row["count"] = family.count;
          row["protocol_uses"] = nb::cast(family.protocol_uses);
          row["source_domain"] = nb::cast(family.source_domain->ranges);
          row["target_domain"] = nb::cast(family.target_domain->ranges);
          row["source_steps"] = nb::cast(family.source_domain->steps);
          row["target_steps"] = nb::cast(family.target_domain->steps);
          nb::list axes;
          for (const auto& axis : family.axes)
            axes.append(nb::make_tuple(axis.frame, axis.count, axis.source_stride, axis.target_stride));
          row["axes"] = axes;
          rows.append(row);
        }
        for (const auto& segment : input.segments) {
          nb::dict region;
          nb::list sites, frames;
          for (const auto& site : segment.sites)
            sites.append(nb::make_tuple(site.original, site.continuation));
          for (const auto& frame : segment.nested_frames)
            frames.append(nb::make_tuple(frame.loop, frame.count, frame.start, frame.step));
          region["sites"] = sites;
          region["frames"] = frames;
          regions.append(region);
        }
        out["families"] = rows;
        out["regions"] = regions;
        return out;
      },
      nb::arg("function"), nb::arg("target") = "a2a3",
      nb::arg("parameter_bounds") = ir::sync::SyncParameterBounds{}, nb::arg("block_bounds") = nb::none(),
      nb::kw_only(), nb::arg("prepare") = false,
      "Inspect actual scoped token handoffs under the explicit disjoint-GM test contract; no allocation");
  nb::class_<ir::sync::SyncInvocationAnalysis>(testing, "SyncInvocationAnalysis")
      .def(
          "realize_physical",
          [](const ir::sync::SyncInvocationAnalysis& analysis, const std::string& target,
             const std::optional<std::vector<int>>& eligible_ids,
             const ir::sync::SyncSchedulePolicy& policy) {
            const auto result = sync_testing::RealizeDemandInvocation(analysis, target, eligible_ids, policy);
            nb::dict out;
            out["function"] = result.function;
            nb::list cases;
            size_t sets = 0, waits = 0, barriers = 0, guards = 0;
            for (size_t i = 0; i < result.cases.size(); ++i) {
              auto row = DescribePhysicalSync(result.cases[i]);
              row["block_bounds"] =
                  nb::make_tuple(analysis.cases[i].block_first, analysis.cases[i].block_last);
              cases.append(row);
              sets += result.cases[i].set_sites;
              waits += result.cases[i].wait_sites;
              barriers += result.cases[i].barrier_sites;
              guards += result.cases[i].guard_sites;
            }
            out["cases"] = cases;
            out["schedule"] = DescribeSchedule(result.cases.front());
            out["schedule_policy"] = DescribeSchedulePolicy(policy);
            nb::dict case_sites;
            case_sites["set_sites"] = sets;
            case_sites["wait_sites"] = waits;
            case_sites["barrier_sites"] = barriers;
            case_sites["guard_sites"] = guards;
            out["case_sites"] = case_sites;
            const size_t emitted_branches = DescribeEmittedPhysicalControl(out, result.function);
            PhysicalControlCensus original;
            original.VisitFunction(analysis.owner);
            INTERNAL_CHECK(emitted_branches >= original.branches)
                << "Internal error: invocation payload guards changed";
            out["guard_sites"] = emitted_branches - original.branches;
            return out;
          },
          nb::arg("target"), nb::arg("eligible_ids") = nb::none(), nb::kw_only(),
          nb::arg("schedule_policy") = ir::sync::SyncSchedulePolicy{},
          "Test supplied-demand case adapter; does not exercise actual-token interpretation")
      .def("select_case", &sync_testing::SelectInvocationCase, nb::arg("block_index"), nb::arg("parameters"),
           "Retained case for a fully bound admitted invocation, or None")
      .def(
          "describe",
          [](const ir::sync::SyncInvocationAnalysis& result) {
            nb::dict out;
            out["block_bounds"] = result.block_bounds;
            out["parameter_bounds"] = result.parameter_bounds;
            out["effective_coordinate"] =
                result.coordinate ? nb::cast(result.coordinate->Expression()) : nb::none();
            out["coordinate_nodes"] = result.coordinate_nodes;
            out["coordinate_pieces"] = result.coordinate_pieces;
            out["nonzero_parameter"] = result.nonzero_parameter;
            nb::list cases;
            for (const auto& item : result.cases) {
              nb::dict row;
              row["block_bounds"] = nb::make_tuple(item.block_first, item.block_last);
              row["parameter_bounds"] = item.mathematics->State().input.parameter_bounds;
              row["analysis"] = DescribeCompactSync(*item.mathematics);
              cases.append(row);
            }
            out["cases"] = cases;
            return out;
          },
          "Inspect exhaustive invocation partition without constructing exports");
  testing.def(
      "audit_ordinary_sync",
      [](const ir::ProgramPtr& program, const std::string& function_name, bool bind_physical,
         const std::optional<std::vector<int>>& eligible_ids,
         std::optional<bool> regional_prefixes_with_workspace, const ir::sync::SyncSchedulePolicy* policy,
         const std::vector<RegionEventInput>& events, bool loop_return_trial) {
        CHECK(!loop_return_trial || bind_physical) << "Loop return trial requires an emitted physical schedule";
        auto report = ir::pass::AuditOrdinarySync(program, function_name, bind_physical, eligible_ids,
                                                        regional_prefixes_with_workspace, policy);
        nb::list attempts;
        for (const auto& attempt : report.attempts) {
          nb::dict row;
          row["candidate"] = attempt.candidate;
          row["stage"] = ir::pass::OrdinarySyncStageName(attempt.stage);
          row["reason"] = attempt.reason;
          row["logical"] = attempt.logical;
          row["mathematics"] = std::visit(
              [&](const auto& result) -> nb::object {
                using Result = std::decay_t<decltype(result)>;
                if constexpr (std::is_same_v<Result, std::monostate>) {
                  return nb::none();
                } else if constexpr (std::is_same_v<Result, ir::sync::ExactSyncChain>) {
                  return DescribeExactSyncChain(result);
                } else if constexpr (std::is_same_v<Result, ir::sync::ExactStructuredSyncChain>) {
                  return DescribeExactStructuredSyncChain(result);
                } else if constexpr (std::is_same_v<Result,
                                                    std::shared_ptr<const ir::sync::RegionSequenceProof>>) {
                  return DescribeRegionSequence(result, events);
                } else if constexpr (std::is_same_v<Result, ir::sync::ExactFiniteVecSync>) {
                  nb::list cases;
                  for (const auto& activation : result.cases) {
                    nb::dict item;
                    item["payloads"] = activation.occurrences.size();
                    item["demands"] = activation.order.demands;
                    item["possible_conflicts"] = activation.possible_conflicts;
                    cases.append(item);
                  }
                  nb::dict item;
                  item["cases"] = cases;
                  item["exact_order"] = true;
                  item["active_visit_prefix"] = result.active_visit_prefix;
                  item["block_bounds"] = result.block_bounds;
                  return item;
                } else {
                  return nb::cast(result);
                }
              },
              attempt.mathematics);
          attempts.append(row);
        }
        nb::dict result;
        if (loop_return_trial && report.function && report.schedule_receipt) {
          const auto evidence = ir::sync::CollectSyncInvocationEvidence(program);
          const auto bounds = evidence.parameters.find(function_name);
          const auto indices = evidence.block_indices.find(function_name);
          const auto widths = evidence.block_counts.find(function_name);
          const auto blocks = indices == evidence.block_indices.end()
                                  ? std::nullopt : std::make_optional(indices->second);
          const auto launch_count = widths == evidence.block_counts.end() || widths->second.first != widths->second.second
                                        ? std::nullopt : std::make_optional(widths->second.first);
          const auto trial = TrialBoundLoopReturn(
              report.function, "a2a3", bounds == evidence.parameters.end() ? ir::sync::SyncParameterBounds{} : bounds->second,
              blocks, launch_count, eligible_ids, {}, policy ? *policy : ir::sync::physical::LocalSyncSchedulePolicy(),
              *report.schedule_receipt);
          result["loop_return"] = DescribeLoopReturn(trial);
          report.function = trial.function;
        }
        result["function"] = report.function;
        result["attempts"] = attempts;
        if (!report.regional_reader_limitation.empty()) {
          result["regional_reader_limitation"] = report.regional_reader_limitation;
        }
        if (report.schedule_receipt) result["schedule"] = DescribeSchedule(*report.schedule_receipt);
        return result;
      },
      nb::arg("program"), nb::arg("function_name"), nb::kw_only(), nb::arg("bind_physical") = false,
      nb::arg("eligible_ids") = nb::none(), nb::arg("regional_prefixes_with_workspace") = nb::none(),
      nb::arg("schedule_policy") = nb::none(), nb::arg("region_events") = std::vector<RegionEventInput>{},
      nb::arg("loop_return_trial") = false,
      "Run the ordinary Buffer leaf driver with the current caller facts and optional physical policy");
  testing.def(
      "analyze_sync_invocation",
      [](const ir::FunctionPtr& function, bool disjoint_gm, const std::string& target,
         const ir::sync::SyncParameterBounds& parameters, std::pair<int64_t, int64_t> blocks,
         std::optional<int64_t> launch_count) {
        return ir::sync::AnalyzeSyncInvocation(function, disjoint_gm, target, parameters, blocks,
                                               launch_count);
      },
      nb::arg("function"), nb::arg("disjoint_gm"), nb::arg("target"), nb::arg("parameter_bounds"),
      nb::arg("block_bounds"), nb::kw_only(), nb::arg("launch_count") = nb::none(),
      "Analyze an exhaustive analytic partition of a proved launch domain");
  testing.def(
      "describe_buffer_sync_operation",
      [](const ir::CallPtr& call, ir::FunctionType core, const std::string& target) {
        const auto qualified = backend::QualifyBufferSyncOperation(call, core, target);
        auto name = [](ir::BufferAccess access) {
          switch (access) {
            case ir::BufferAccess::None:
              return "none";
            case ir::BufferAccess::Read:
              return "read";
            case ir::BufferAccess::Write:
              return "write";
            case ir::BufferAccess::ReadWrite:
              return "read_write";
          }
          INTERNAL_CHECK(false) << "Internal error: invalid Buffer access mode";
          return "";
        };
        nb::list arguments;
        for (size_t i = 0; i < qualified.ArgumentEffects().size(); ++i) {
          const auto& effect = qualified.ArgumentEffects()[i];
          nb::dict argument;
          argument["operand"] = qualified.Operation()->args_[i];
          argument["data"] = name(effect.data);
          argument["metadata"] = name(effect.metadata);
          argument["non_memory"] = effect.non_memory;
          arguments.append(argument);
        }
        nb::dict result;
        result["operation"] = qualified.Operation();
        result["pipe"] = qualified.Implementation().Pipe();
        result["arguments"] = arguments;
        nb::list implicit;
        for (const auto& effect : qualified.Implementation().ImplicitEffects()) {
          nb::dict item;
          item["space"] = effect.space;
          item["begin"] = effect.begin;
          item["end"] = effect.end;
          item["data"] = name(effect.data);
          item["provenance"] = effect.provenance;
          item["exact_footprint"] = effect.exact_footprint;
          implicit.append(item);
        }
        result["implicit_effects"] = implicit;
        result["footprint_available"] = false;
        result["readiness_available"] = false;
        result["resource_assignment_available"] = false;
        return result;
      },
      nb::arg("call"), nb::arg("core"), nb::arg("target") = "a2a3",
      "Inspect static payload effects without loop, coordinate, geometry or readiness analysis");
  testing.def(
      "query_child_region_byte",
      [](const ir::FunctionPtr& function, size_t child_index, ir::MemorySpace space, int64_t address,
         bool write, ir::PipeType source, ir::sync::PipeMask pending, const ir::FunctionPtr& storage_owner,
         int64_t length) {
        CHECK(address >= 0 && length >= 0 && length <= std::numeric_limits<int64_t>::max() - address)
            << "The region byte query needs an absolute placed byte";
        const auto analysis = ir::sync::AnalyzeConservativeSync(function, "a2a3", {}, {}, false, true);
        CHECK(child_index < analysis.ChildEntries().size()) << "No retained child at this index";
        const auto& child = analysis.ChildEntries()[child_index];
        const ir::sync::RegionByteAccess access{storage_owner ? storage_owner.get() : function.get(), space,
                                                backend::BufferSyncByteWindow{address, address + length}, write};
        const ir::sync::RegionEntryPrefix prefix{source, pending};
        nb::dict result;
        result["exact"] = DescribeRegionByteBoundary(
            child.eventful ? ir::sync::QueryExactRegionBytes(*child.eventful, access, prefix)
                           : ir::sync::RegionByteBoundary{});
        result["conservative"] = DescribeRegionByteBoundary(
            ir::sync::QueryConservativeChildBytes(function.get(), child,
                                                  ir::sync::IndexRegionStorageDomains(analysis.StorageDomains()),
                                                  access, prefix));
        result["may_skip"] = child.boundary.may_skip;
        return result;
      },
      nb::arg("function"), nb::arg("child_index"), nb::arg("space"), nb::arg("address"), nb::arg("write"),
      nb::arg("source"), nb::arg("pending"), nb::arg("storage_owner") = nb::none(),
      nb::arg("length") = 1,
      "Compare exact and enclosing boundary queries on the same retained child and absolute placed byte");

  testing.def(
      "query_placed_region_bytes",
      [](const ir::FunctionPtr& function, const ir::ForStmtPtr& scope, ir::MemorySpace space, int64_t address,
         int64_t length, bool write, const std::set<size_t>& isolated,
         const std::vector<std::pair<ir::sync::RegionVisitPath, std::optional<size_t>>>& contexts,
         const std::vector<std::tuple<ir::StmtPtr, ir::sync::RegionVisitPath, bool>>& events,
         std::optional<size_t> child_index, std::shared_ptr<const ir::sync::EventfulSyncChild> child) {
        using namespace ir::sync;
        CHECK(address >= 0 && length >= 0 && length <= std::numeric_limits<int64_t>::max() - address)
            << "The region byte query needs an absolute placed byte";
        CHECK(!child_index || !child) << "Select one retained child source";
        const RegionByteAccess access{function.get(), space,
                                      backend::BufferSyncByteWindow{address, address + length}, write};
        const auto analysis =
            AnalyzeConservativeSync(function, "a2a3", {}, {}, false, child_index.has_value());
        RegionSiteIndex sites;
        for (const auto& site : analysis.Sites()) {
          sites.emplace(site.cut.get(), &site);
        }
        const auto domains = IndexRegionStorageDomains(analysis.StorageDomains());
        nb::dict result;
        result["structured"] = DescribeRegionByteBoundary(QueryStructuredRegionBytes(
            function, scope ? ir::StmtPtr(scope) : function->body_, sites, domains, access, "a2a3"));
        RegionCrossingQueries queries(function, "a2a3", {}, {}, isolated, sites.size());
        if (child_index) {
          CHECK(*child_index < analysis.ChildEntries().size()) << "No retained child at this index";
          child = analysis.ChildEntries()[*child_index].eventful;
          CHECK(child) << "Expected an eventful child";
        }
        nb::list rows;
        for (const auto& [enclosing, activation] : contexts) {
          const auto selected =
              queries.Select({scope, enclosing, activation}, access, {ir::PipeType::ALL, 0}, child);
          auto row = DescribeRegionByteBoundary(selected->Boundary());
          row["limitation"] = selected->Limitation();
          row["provider"] = selected->Provider() == RegionSelectorProvider::Compact     ? "compact"
                            : selected->Provider() == RegionSelectorProvider::FiniteVec ? "finite_vec"
                                                                                        : "unavailable";
          nb::list order;
          for (const auto& [a, av, ac] : events) {
            for (const auto& [b, bv, bc] : events) {
              const auto relation = selected->Ordered({a, av, ac}, {b, bv, bc});
              order.append(RegionOrderName(relation));
            }
          }
          row["order"] = order;
          rows.append(row);
        }
        if (contexts.empty()) {
          result["finite_vec"] = DescribeRegionByteBoundary(
              queries.Select({scope, {}}, access, {ir::PipeType::ALL, 0})->Boundary());
        } else {
          result["selections"] = rows;
        }
        const auto cost = queries.Cost();
        result["queries"] = cost.queries;
        result["cache_hits"] = cost.cache_hits;
        result["finite_builds"] = cost.finite_builds;
        result["trace_visits"] = cost.trace_visits;
        return result;
      },
      nb::arg("function"), nb::arg("scope").none(), nb::arg("space"), nb::arg("address"), nb::arg("length"),
      nb::arg("write"), nb::arg("isolated") = std::set<size_t>{},
      nb::arg("contexts") = std::vector<std::pair<ir::sync::RegionVisitPath, std::optional<size_t>>>{},
      nb::arg("events") = std::vector<std::tuple<ir::StmtPtr, ir::sync::RegionVisitPath, bool>>{},
      nb::arg("child_index") = nb::none(), nb::arg("child") = nb::none(),
      "Inspect original-cut crossing facts independently of standalone schedule acceptance");

  testing.def(
      "analyze_conservative_sync",
      [](const ir::FunctionPtr& function, const std::string& target,
         const std::vector<std::shared_ptr<const ir::sync::NativeSyncChild>>& children,
         bool retain_incoming_diagnostics, bool automatic_children, bool enable_refresh_kill) {
        const auto analysis =
            ir::sync::AnalyzeConservativeSync(function, target, children, {}, retain_incoming_diagnostics,
                                              automatic_children, enable_refresh_kill);
        auto facts = [](const ir::sync::ConservativeAccessSet& accesses) {
          nb::list result;
          for (const auto& [space, pipe, write, domain] : accesses) {
            nb::dict fact;
            fact["space"] = ir::MemorySpaceToString(space);
            fact["pipe"] = pipe;
            fact["write"] = write;
            fact["domain"] = domain;
            result.append(fact);
          }
          return result;
        };
        class StatementParents : public ir::ParentStmtAnalysis {
         public:
          void VisitExpr(const ir::ExprPtr&) override {}
        };
        StatementParents parents;
        parents.BuildMap(analysis.Function());
        nb::list sites;
        size_t control_output_nodes = 0;
        for (size_t index = 0; index < analysis.Sites().size(); ++index) {
          const auto& site = analysis.Sites()[index];
          nb::dict record;
          record["cut"] = site.cut;
          record["operation"] = site.operation;
          record["pipe"] = site.pipe;
          std::vector<ir::StmtPtr> control;
          for (auto parent = parents.GetParent(site.cut); parent; parent = parents.GetParent(parent)) {
            if (ir::As<ir::IfStmt>(parent) || ir::As<ir::ForStmt>(parent) || ir::As<ir::WhileStmt>(parent))
              control.push_back(parent);
          }
          std::reverse(control.begin(), control.end());
          control_output_nodes += control.size();
          record["control"] = control;
          record["effects"] = facts(site.effects);
          if (analysis.HasIncomingDiagnostics())
            record["incoming"] = facts(site.incoming);
          else
            record["incoming"] = nb::none();
          record["source_pipes"] = site.source_pipes;
          record["required_source_pipes"] = site.required_source_pipes;
          record["post_destination"] = site.post_destination ? nb::cast(*site.post_destination) : nb::none();
          record["entry_only_source_pipes"] =
              site.loop_entry ? site.loop_entry->entry_only : std::vector<ir::PipeType>{};
          record["backedge_only_source_pipes"] =
              site.loop_entry ? site.loop_entry->backedge_only : std::vector<ir::PipeType>{};
          record["empty_entry_source_pipes"] =
              site.loop_entry ? site.loop_entry->empty_entry_sources : std::vector<ir::PipeType>{};
          nb::list refreshed;
          for (const auto& [space, domain] : site.refreshed_domains) {
            nb::dict entry;
            entry["space"] = ir::MemorySpaceToString(space);
            entry["domain"] = domain;
            refreshed.append(entry);
          }
          record["refreshed_domains"] = refreshed;
          sites.append(record);
        }
        const auto& cost = analysis.Cost();
        nb::dict counters;
        counters["statements"] = cost.statements;
        counters["expression_visits"] = cost.expression_visits;
        counters["dataflow_visits"] = cost.dataflow_visits;
        counters["retained_facts"] = cost.retained_facts;
        counters["services"] = cost.services;
        counters["baseline_services"] = cost.baseline_services;
        counters["additional_phase_services"] = cost.additional_phase_services;
        counters["suppressed_services"] = cost.suppressed_services;
        counters["region_queries"] = cost.region_queries;
        counters["region_cache_hits"] = cost.region_cache_hits;
        counters["region_finite_builds"] = cost.region_finite_builds;
        counters["region_trace_visits"] = cost.region_trace_visits;
        counters["region_budget_refusals"] = cost.region_budget_refusals;
        counters["certificate_visits"] = cost.certificate_visits;
        counters["certificate_omissions"] = cost.certificate_omissions;
        counters["killed_facts"] = cost.killed_facts;
        counters["parent_links"] = cost.parent_links;
        counters["enclosure_lookups"] = cost.enclosure_lookups;
        counters["storage_domains"] = cost.storage_domains;
        counters["conflict_summary_facts"] = cost.conflict_summary_facts;
        counters["conflict_queries"] = cost.conflict_queries;
        counters["incoming_diagnostic_facts"] = cost.incoming_diagnostic_facts;
        counters["control_snapshot_facts"] = cost.control_snapshot_facts;
        counters["control_merge_facts"] = cost.control_merge_facts;
        counters["diagnostic_control_output_nodes"] = control_output_nodes;
        counters["range_indexed_definitions"] = cost.range_indexed_definitions;
        counters["range_footprint_queries"] = cost.range_footprint_queries;
        counters["range_fallback_definitions"] = cost.range_fallback_definitions;
        nb::dict result;
        result["function"] = analysis.Function();
        result["sites"] = sites;
        nb::list child_entries;
        for (const auto& child : analysis.ChildEntries()) {
          nb::dict entry;
          entry["scope"] = child.scope;
          if (analysis.HasIncomingDiagnostics())
            entry["incoming"] = facts(child.incoming);
          else
            entry["incoming"] = nb::none();
          entry["effects"] = facts(child.effects);
          entry["services"] = child.services;
          entry["required_services"] = child.required_services;
          entry["entry_qualified"] = child.boundary.qualified;
          entry["may_skip"] = child.boundary.may_skip;
          entry["rearm_services"] = child.rearm_services;
          entry["exit_effects"] =
              facts(child.boundary.qualified ? child.boundary.exit_effects : child.effects);
          entry["exit_delivered"] = child.boundary.entry_delivered;
          entry["exit_post_write_safe"] = child.completion.post_write_safe;
          nb::list uses;
          for (const auto& use : child.boundary.uses) {
            nb::dict row;
            row["cut"] = use.cut;
            row["pipe"] = use.destination;
            row["effects"] = facts(use.effects);
            row["acquired_mask"] = use.acquired;
            row["pending_mask"] = use.incoming_pending;
            uses.append(row);
          }
          entry["entry_uses"] = uses;
          child_entries.append(entry);
        }
        result["children"] = child_entries;
        const auto& selection = analysis.ChildSelection();
        nb::list attempts;
        for (const auto& attempt : selection.attempts) {
          nb::dict record;
          record["scope"] = attempt.scope;
          record["stage"] = ir::sync::EventfulSyncChildStageName(attempt.stage);
          record["reason"] = attempt.reason;
          record["mathematics"] = attempt.mathematics ? nb::cast(*attempt.mathematics) : nb::none();
          record["child"] = attempt.child ? nb::cast(attempt.child) : nb::none();
          record["scope_nodes"] = attempt.binding_work.scope_nodes;
          record["expression_nodes"] = attempt.binding_work.expression_nodes;
          record["binding_definitions"] = attempt.binding_work.binding_definitions;
          record["ancestor_links"] = attempt.binding_work.ancestor_links;
          record["logical_index_nodes"] = attempt.binding_work.logical_index_nodes;
          record["effect_statements"] = attempt.effect_work.statements;
          record["effect_expressions"] = attempt.effect_work.expressions;
          record["native_qualifications"] = attempt.effect_work.native_qualifications;
          record["logical_record_sites"] = attempt.logical_record_sites;
          record["logical_wait_sites"] = attempt.logical_wait_sites;
          record["physical_qualification"] = "pending_whole_plan";
          nb::dict seconds;
          for (const auto& [phase, elapsed] : attempt.seconds)
            seconds[ir::sync::EventfulSyncChildStageName(phase)] = elapsed;
          record["seconds"] = seconds;
          attempts.append(record);
        }
        result["child_attempts"] = attempts;
        counters["child_discovery_nodes"] = selection.discovery_nodes;
        counters["child_index_nodes"] = selection.index_nodes;
        counters["child_parameter_nodes"] = selection.parameter_nodes;
        counters["child_prescreen_statements"] = selection.prescreen_statements;
        counters["child_eligibility_checks"] = selection.eligibility_checks;
        counters["child_slice_statement_visits"] = selection.slice_statement_visits;
        counters["child_slice_splits"] = selection.slice_splits;
        counters["child_use_index_builds"] = selection.use_index_builds;
        counters["child_use_index_statements"] = selection.use_index_statements;
        counters["child_use_index_expressions"] = selection.use_index_expressions;
        counters["child_use_index_occurrences"] = selection.use_index_occurrences;
        counters["child_use_index_boundaries"] = selection.use_index_boundaries;
        counters["child_use_queries"] = selection.use_queries;
        counters["child_use_search_steps"] = selection.use_search_steps;
        counters["child_preparation_attempts"] = selection.preparation_attempts;
        counters["child_owner_binding_builds"] = selection.owner_binding_builds;
        counters["child_owner_footprint_builds"] = selection.owner_footprint_builds;
        counters["child_imports"] = selection.analysis_work.imports;
        counters["child_compact_analyses"] = selection.analysis_work.compact_analyses;
        counters["child_recipe_binding_builds"] = selection.analysis_work.recipe_binding_builds;
        result["exit_effects"] =
            analysis.HasIncomingDiagnostics() ? facts(analysis.ExitEffects()) : nb::none();
        result["cost"] = counters;
        nb::list domains;
        for (const auto& domain : analysis.StorageDomains()) {
          nb::dict record;
          record["id"] = domain.id;
          record["space"] = ir::MemorySpaceToString(domain.space);
          record["enclosure"] = domain.enclosure
                                    ? nb::cast(std::make_pair(domain.enclosure->begin, domain.enclosure->end))
                                    : nb::none();
          record["original_root"] = domain.original_root ? nb::cast(domain.original_root) : nb::none();
          record["exact_selector"] = false;
          domains.append(record);
        }
        result["storage_domains"] = domains;
        result["incoming_diagnostics_available"] = analysis.HasIncomingDiagnostics();
        result["disjoint_gm"] = analysis.SuppliedDisjointGM();
        result["gm_alias_contract"] = analysis.SuppliedDisjointGM() ? "supplied_disjoint_roots" : "may_alias";
        result["precision"] =
            analysis.HasRefreshKill() ? "storage_domain_refresh_kill" : "storage_domain_no_kill";
        result["exact_storage_selectors"] = false;
        result["executable_protocol"] = false;
        return result;
      },
      nb::arg("function"), nb::arg("target") = "a2a3", nb::kw_only(),
      nb::arg("children") = std::vector<std::shared_ptr<const ir::sync::NativeSyncChild>>{},
      nb::arg("retain_incoming_diagnostics") = true, nb::arg("automatic_children") = false,
      nb::arg("enable_refresh_kill") = true,
      "Qualify conservative effects/readiness; incoming history is an optional diagnostic export");
  testing.def(
      "compare_retained_sync_child_slices",
      [](const ir::FunctionPtr& owner, const ir::SeqStmtsPtr& sequence, size_t begin, size_t end,
         const std::vector<size_t>& pure_definitions) {
        const auto indexed = ir::sync::TestIndexedSyncChildSlices(owner, sequence, begin, end, pure_definitions);
        const std::set<size_t> pure(pure_definitions.begin(), pure_definitions.end());
        std::vector<std::pair<size_t, size_t>> legacy;
        size_t suffix_statements = 0;
        std::function<void(size_t, size_t)> scan = [&](size_t a, size_t b) {
          while (a < b && pure.count(a)) {
            ++a;
          }
          while (b > a && pure.count(b - 1)) {
            --b;
          }
          if (a == b) {
            return;
          }
          for (size_t pos = a; pos < b; ++pos) {
            const auto assign = ir::As<ir::AssignStmt>(sequence->stmts_[pos]);
            if (!assign) {
              continue;
            }
            ir::var_collectors::VarDefUseCollector uses;
            for (size_t sibling = b; sibling < sequence->stmts_.size(); ++sibling) {
              ++suffix_statements;
              uses.VisitStmt(sequence->stmts_[sibling]);
            }
            if (uses.var_uses.count(assign->var_.get())) {
              scan(a, pos);
              scan(pos + 1, b);
              return;
            }
          }
          legacy.emplace_back(a, b);
        };
        scan(begin, end);
        nb::dict result;
        result["indexed"] = indexed;
        result["legacy"] = legacy;
        result["legacy_suffix_statements"] = suffix_statements;
        return result;
      },
      nb::arg("owner"), nb::arg("sequence"), nb::arg("begin"), nb::arg("end"), nb::arg("pure_definitions"),
      "Compare indexed child slices with the previous recursive suffix scan");
  testing.def(
      "insert_conservative_prefixes",
      [](const ir::FunctionPtr& function, const std::string& target,
         const std::vector<std::shared_ptr<const ir::sync::NativeSyncChild>>& children, bool refine) {
        auto analysis = ir::sync::AnalyzeConservativeSync(
            function, target, children, {}, /*retain_incoming_diagnostics=*/false,
            /*automatic_children=*/false, /*enable_refresh_kill=*/true, {}, std::nullopt,
            /*enable_loop_prefixes=*/true, nullptr, /*enable_precise_captures=*/false, refine);
        return ir::sync::InsertConservativePrefixes(analysis, {}, refine);
      },
      nb::arg("function"), nb::arg("target") = "a2a3", nb::kw_only(),
      nb::arg("children") = std::vector<std::shared_ptr<const ir::sync::NativeSyncChild>>{},
      nb::arg("refine") = false,
      "Explicit research request for conservative logical prefix protocols; production dispatch unchanged");
  testing.def("inspect_eventful_sync_child", &ir::sync::RetainedSyncChildDiagnostics::Mathematics,
              nb::arg("child"), "Inspect the child's actual retained immutable mathematics without analysis");
  testing.def(
      "export_native_sync_child",
      [](const ir::sync::CompactSyncResult& mathematics, const ir::ForStmtPtr& scope,
         const std::string& target) {
        const auto result = ir::sync::ExportNativeSyncChild(mathematics, scope, target);
        nb::dict out;
        out["status"] = ir::sync::NativeSyncChildStatusName(result.status);
        out["reason"] = result.reason;
        out["child"] = result.child;
        out["source_nodes"] = result.source_nodes;
        out["summary_nodes"] = result.summary_nodes;
        out["demands"] = result.demands;
        out["operations"] = result.operations;
        return out;
      },
      nb::arg("mathematics"), nb::arg("scope"), nb::arg("target") = "a2a3",
      "Request a context-bound native-only child from existing retained numerical mathematics");
  testing.def(
      "describe_placed_sync_input",
      [](const ir::FunctionPtr& function, bool disjoint_gm, const std::string& target,
         const ir::sync::SyncParameterBounds& bounds,
         const std::optional<std::pair<int64_t, int64_t>>& block_bounds) {
        ir::sync::CompactSyncBuilder imported;
        imported.State().input =
            ir::sync::ImportPlacedSync(function, disjoint_gm, target, bounds, block_bounds);
        auto description = DescribeCompactSync(imported);
        description["guarantee"] = "qualified access description; demand analysis not requested";
        description["analysis_available"] = false;
        return description;
      },
      nb::arg("function"), nb::arg("disjoint_gm"), nb::arg("target") = "a2a3",
      nb::arg("parameter_bounds") = ir::sync::SyncParameterBounds{}, nb::arg("block_bounds") = nb::none(),
      "Inspect normalized physical access and slot certificates without constructing demands");
  testing.def(
      "analyze_placed_sync",
      [](const ir::FunctionPtr& function, bool disjoint_gm, const std::string& target,
         const ir::sync::SyncParameterBounds& bounds, const std::string& composition_order,
         const std::optional<std::pair<int64_t, int64_t>>& block_bounds) {
        auto start = std::chrono::steady_clock::now();
        auto input = ir::sync::ImportPlacedSync(function, disjoint_gm, target, bounds, block_bounds);
        double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        auto result = ir::sync::AnalyzeCompactSync(std::move(input), composition_order);
        result.Diagnostics().import_seconds = seconds;
        return result;
      },
      nb::arg("function"), nb::arg("disjoint_gm"), nb::arg("target") = "a2a3",
      nb::arg("parameter_bounds") = ir::sync::SyncParameterBounds{},
      nb::arg("composition_order") = "balanced", nb::arg("block_bounds") = nb::none(),
      "Read-only research analysis of qualified placed Buffer IR under a named hardware contract");

  testing.def(
      "sync_parameter_bounds",
      [](const ir::ProgramPtr& program) {
        return ir::sync::CollectSyncInvocationEvidence(program).parameters;
      },
      nb::arg("program"), "Inspect proved caller coordinate ranges without analysis or realization");
  testing.def(
      "sync_invocation_evidence",
      [](const ir::ProgramPtr& program) {
        ir::sync::SyncParameterWork work;
        const auto evidence = ir::sync::CollectSyncInvocationEvidence(program, &work);
        nb::dict out;
        out["parameters"] = evidence.parameters;
        out["gm_row_coverage"] = evidence.gm_row_coverage;
        out["block_indices"] = evidence.block_indices;
        out["block_counts"] = evidence.block_counts;
        out["call_graph_expression_visits"] = work.call_graph_expression_visits;
        out["call_graph_nodes"] = work.call_graph_nodes;
        out["call_graph_edges"] = work.call_graph_edges;
        out["processed_functions"] = work.processed_functions;
        out["expression_visits"] = work.expression_visits;
        out["range_visits"] = work.range_visits;
        return out;
      },
      nb::arg("program"), "Read-only scalar and launch evidence; missing facts remain unavailable");
  testing.def(
      "sync_parameter_bounds_profile",
      [](const ir::ProgramPtr& program) {
        ir::sync::SyncParameterWork work;
        auto bounds = ir::sync::CollectSyncInvocationEvidence(program, &work).parameters;
        nb::dict out;
        out["bounds"] = bounds;
        out["expression_visits"] = work.expression_visits;
        out["range_visits"] = work.range_visits;
        return out;
      },
      nb::arg("program"), "Inspect caller proof traversal work in each bound environment");
  testing.def("audit_cached_gm_reads", &ir::sync::InvocationGmEvidence::AuditCachedReads, nb::arg("program"),
              nb::arg("readers"));
  testing.def("check_regional_groupings", &CheckRegionalGroupings, nb::arg("program"), nb::arg("name"),
              nb::arg("activation"), nb::arg("pipes"), nb::arg("selectors"), nb::arg("positive_order"),
              "Compare both groupings with a third provider on the production sequence partition.");
  testing.def("analyze_finite_sync", &AnalyzeFiniteSyncForTesting, nb::arg("occurrences"),
              nb::arg("covered_cells"), nb::arg("exact_accesses"), nb::arg("prerequisites"),
              nb::arg("native_order"), nb::arg("queries"), nb::arg("boundary_cells"),
              "Analyze supplied finite physical classes without command insertion");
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
