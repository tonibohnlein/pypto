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
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/dsa/caller_gm_disjointness.h"
#include "src/ir/transforms/dsa/reuse_access_analysis.h"
#include "src/ir/transforms/dsa/reuse_access_contracts.h"
#include "src/ir/transforms/dsa/reuse_access_facts.h"
#include "src/ir/transforms/dsa/reuse_accumulator.h"
#include "src/ir/transforms/dsa/reuse_directional.h"
#include "src/ir/transforms/dsa/reuse_execution_order.h"
#include "src/ir/transforms/dsa/reuse_execution_paths.h"
#include "src/ir/transforms/dsa/reuse_footprint.h"
#include "src/ir/transforms/dsa/reuse_frontier.h"
#include "src/ir/transforms/dsa/reuse_handoff.h"
#include "src/ir/transforms/dsa/reuse_index_dependency.h"
#include "src/ir/transforms/dsa/reuse_issue_dependency.h"
#include "src/ir/transforms/dsa/reuse_mat_transfers.h"
#include "src/ir/transforms/dsa/reuse_recognition.h"
#include "src/ir/transforms/dsa/reuse_witness.h"

namespace pypto::ir::dsa_adapter {

namespace reuse_access {
namespace {
struct PairRecorder {
  PairRecorder(PairKey pair, ReusePairDetails& output, const FunctionPtr& function,
               CallerGmDisjointness& caller, const AccessRecorder& batch,
               const std::vector<std::vector<size_t>>& by_root)
      : first(pair.first),
        second(pair.second),
        explanation(output),
        inventory(output.accesses),
        callee(function),
        caller_storage(caller) {
    // Keep global record IDs on frozen endpoints. Only the rendered
    // witnesses and the per-pair operation inventory use local numbering.
    std::vector<size_t> records;
    std::merge(by_root[first].begin(), by_root[first].end(), by_root[second].begin(), by_root[second].end(),
               std::back_inserter(records));
    for (auto index : records) {
      local.emplace(index, output.accesses.size());
      output.accesses.push_back(batch.accesses[index]);
      inventory.operations.push_back(batch.operations[index]);
    }
  }

  bool IsAlternatingGatherResult(size_t record) const {
    return record != kNoAccessRecord &&
           inventory.operations.at(local.at(record)).proof == OperandProof::AlternatingGatherResult;
  }

  std::unordered_map<size_t, size_t> local;
  size_t first;
  size_t second;
  ReusePairDetails& explanation;
  AccessRecorder inventory;
  const FunctionPtr& callee;
  CallerGmDisjointness& caller_storage;
};

void RecordAccumulatorGenerations(AccessRecorder& recorder, const AccessAnalysis& analysis) {
  // Pair filtering can omit intervening operands. Key by static call and
  // expression site rather than relying on diagnostic-record adjacency.
  using Key = std::tuple<const Call*, size_t, size_t>;
  std::map<Key, AccumulatorGenerations> cache;
  for (size_t i = 0; i < recorder.operations.size(); ++i) {
    auto& access = recorder.accesses[i];
    auto& operation = recorder.operations[i];
    if (!operation.accumulator_mode || operation.endpoint.loop_stack.empty()) continue;
    const Key key{operation.call.get(), operation.endpoint.node, operation.endpoint.global_order};
    auto found = cache.find(key);
    if (found == cache.end()) {
      found = cache
                  .emplace(key, ClassifyAccumulatorGenerations(operation.call, operation.endpoint,
                                                               *operation.accumulator_mode, analysis))
                  .first;
    }
    access.accumulator_first_generation = AccumulatorModeName(found->second.first);
    access.accumulator_later_generations = AccumulatorModeName(found->second.second);
  }
}

ReuseHandoffWitness DescribeWitness(const PairRecorder& recorder, const OrderIndex& order,
                                    const AccessEndpoint& old, const AccessEndpoint& next, bool loop_carried,
                                    const char* blocker, std::optional<size_t> crossed_loop) {
  const auto left = recorder.local.at(old.record);
  const auto right = recorder.local.at(next.record);
  const auto& first = recorder.explanation.accesses[left];
  const auto& second = recorder.explanation.accesses[right];
  ReuseHandoffWitness witness{left,
                              right,
                              crossed_loop,
                              blocker ? blocker : "candidate",
                              "not_evaluated",
                              "not_evaluated",
                              "not_evaluated",
                              "not_evaluated",
                              {},
                              "not_evaluated"};
  if (blocker) return witness;

  // Compare spans at equal bases only. The planner still owns the relative
  // placement, and a diagnostic must not claim the allocations actually alias.
  witness.local_intersection =
      first.footprint == "exact" && second.footprint == "exact" ? "proved_at_equal_bases" : "unknown";
  if (loop_carried) {
    witness.indexed_order = "loop_backedge_not_in_index";
    witness.value_dependency = "unknown_value_dependency";
  } else {
    witness.indexed_order = order.HappensBefore(old.node, next.node) ? "ordered_in_index" : "not_in_index";
    witness.value_dependency =
        DescribeStoreReload(recorder.inventory.operations[left], recorder.inventory.operations[right]);
  }
  witness.completion =
      !loop_carried && !CoversControlPath(next, old) ? "unknown_bypass_path" : "unknown_async_release";
  return witness;
}

size_t FindOperandBySite(const std::vector<ReuseOperandAccess>& accesses, const Site& site) {
  const auto position = site.position == OperandPosition::Result ? "result" : "argument";
  const auto phase = site.phase == AccessKind::Read ? "read" : "write";
  const auto found = std::find_if(accesses.begin(), accesses.end(), [&](const auto& access) {
    return access.statement == site.statement && access.expression == site.expression &&
           access.position == position && access.index == site.operand && access.phase == phase;
  });
  INTERNAL_CHECK(found != accesses.end()) << "Missing DSA handoff operand";
  return static_cast<size_t>(found - accesses.begin());
}

ReuseHandoffWitness DescribeAccumulatorHandoff(const AccumulatorHandoff& handoff,
                                               const std::vector<ReuseOperandAccess>& accesses) {
  const auto& issue = handoff.issue;
  ReuseHandoffWitness witness{};
  witness.old_access = FindOperandBySite(accesses, handoff.store);
  witness.new_access = FindOperandBySite(accesses, handoff.mad);
  witness.reason = "boxed_accumulator_handoff";
  witness.last_access = "terminal_fix_read";
  const bool fresh = handoff.first_generation == AccumulatorMode::Initialize;
  witness.first_definition = fresh ? "initializing_mad_on_first_iteration" : "accumulates_live_value";
  witness.execution_path = "proved_forward";
  witness.indexed_order = handoff.ordered_in_index ? "ordered_in_index" : "not_in_index";
  witness.local_intersection =
      handoff.old_read.Overlaps(handoff.new_write) ? "proved_at_equal_bases" : "disjoint_at_equal_bases";
  witness.explicit_store_rule = "not_evaluated";
  witness.old_byte_offset = handoff.old_read.begin;
  witness.old_byte_size = handoff.old_read.end - handoff.old_read.begin;
  witness.new_byte_offset = handoff.new_write.begin;
  witness.new_byte_size = handoff.new_write.end - handoff.new_write.begin;
  witness.completion = handoff.completion.reason;
  witness.issue_blocking_node = issue.blocking_node;
  witness.issue_blocking_interval = issue.blocking_interval;
  witness.value_dependency = !fresh                       ? "requires_live_accumulator"
                             : issue.reaches_store_result ? "proved_store_result_ssa_path"
                             : issue.blocker              ? issue.blocker
                                                          : "proved_no_store_result_ssa_path";
  switch (issue.gm) {
    case GmDependency::NoLoads:
      witness.gm_alias = "not_applicable";
      break;
    case GmDependency::Disjoint:
      witness.gm_alias = "proved_caller_disjoint";
      break;
    case GmDependency::Unknown:
      witness.gm_alias = "unknown_gm_alias";
      break;
    case GmDependency::NotExamined:
      witness.gm_alias = "unknown_not_examined";
      break;
  }
  witness.gm_disjoint_parameters = issue.disjoint_parameters;
  if (auto window = handoff.Window()) witness.shadow_windows.push_back(*window);
  return witness;
}

// Enrich a bounded copy for the requested pair only. A diagnostic proof about
// a sliced gather must never alter the frontiers used to price allocation.
std::vector<DirectionalAccess> DirectionalAccessesForExplanation(size_t interval, const AllocationPlan& plan,
                                                                 const AccessAnalysis& analysis,
                                                                 const PairRecorder& recorder) {
  auto accesses = analysis.DirectionalAccesses(interval);
  for (auto& access : accesses) {
    if (access.endpoint.access_kind == AccessKind::Write &&
        recorder.IsAlternatingGatherResult(access.endpoint.record)) {
      // The proof requires a fresh output distinct from the source allocation.
      access.bytes = ByteSpan{0, plan.intervals[interval].size};
      access.pure_write = true;
    }
  }
  return accesses;
}

ReuseDirectionExplanation ExplainDirectionalProof(size_t old_interval, size_t new_interval, bool carried,
                                                  const AllocationPlan& plan, const AccessAnalysis& analysis,
                                                  const PairRecorder& recorder,
                                                  bool forward_carried = false) {
  ReuseDirectionExplanation result{old_interval, new_interval, carried, "no_exact_handoff", {}};
  if (analysis.ExceedsDirectionalControlDepth()) {
    result.reason = "control_depth_limit";
    return result;
  }
  const auto old_accesses = DirectionalAccessesForExplanation(old_interval, plan, analysis, recorder);
  const auto new_accesses = DirectionalAccessesForExplanation(new_interval, plan, analysis, recorder);
  if (old_accesses.size() > kDirectionalAccessLimit || new_accesses.size() > kDirectionalAccessLimit) {
    result.reason = "access_analysis_limit";
    return result;
  }
  if (old_accesses.empty() || new_accesses.empty()) return result;
  if (IsExternalRoot(plan, old_interval, analysis) || IsExternalRoot(plan, new_interval, analysis)) {
    result.reason = "external_or_declared_root";
    return result;
  }
  const auto old_domain = DirectionalDomain(analysis, old_interval);
  const auto new_domain = DirectionalDomain(analysis, new_interval);
  const auto append = [&](ReuseHandoffWitness witness) {
    constexpr size_t kWitnessLimit = 256;
    if (result.witnesses.size() < kWitnessLimit) {
      result.witnesses.push_back(std::move(witness));
      return true;
    }
    result.witnesses_truncated = true;
    if (witness.reason != "candidate") return true;
    result.witnesses.back() = std::move(witness);
    return false;
  };
  for (const auto& old : old_accesses) {
    if (!old.bytes || old.initial_only) continue;
    for (const auto& next : new_accesses) {
      if (!next.bytes || !next.pure_write || old.endpoint.node == next.endpoint.node ||
          (old.endpoint.node > next.endpoint.node) != (carried && !forward_carried)) {
        continue;
      }
      const CountedLoop* crossed = nullptr;
      const char* execution = nullptr;
      const auto scenarios = HandoffScenarios(old, next, carried, analysis, &crossed, &execution);
      const auto crossed_id = crossed ? std::optional<size_t>(old.endpoint.loop_stack.back()) : std::nullopt;
      auto witness = DescribeWitness(recorder, analysis.Order(), old.endpoint, next.endpoint, carried,
                                     "unqualified", crossed_id);
      witness.execution_path = execution;
      witness.value_dependency = DirectionalValueDependency(old.endpoint, next.endpoint, analysis, crossed);
      const auto writer = GetStatementCall(next.endpoint.statement).first;
      const bool store_to_vector = IsDirectionalStore(old) && next.pipe == PipeType::V;
      const bool carried_store_fill =
          carried && store_to_vector && next.overwrite && !next.overwrite->reads_inputs;
      if (forward_carried && !carried_store_fill) continue;
      if (const char* blocker = analysis.DirectionalPolicyBlocker()) {
        witness.directional_policy = blocker;
      } else if (carried_store_fill && crossed && crossed->has_pipeline_membership) {
        witness.directional_policy = "software_pipeline_membership";
      } else if (carried_store_fill &&
                 (old_domain != VisitDomain::Adjacent || new_domain != VisitDomain::Adjacent)) {
        witness.directional_policy = "unproved_adjacent_visits";
      } else if (!carried_store_fill &&
                 (old_domain != VisitDomain::Single || new_domain != VisitDomain::Single)) {
        witness.directional_policy = "potentially_repeating_loop";
      } else if (store_to_vector || next.overwrite) {
        if (const char* blocker = InitialOverwriteBlocker(next, new_domain, analysis)) {
          witness.directional_policy = blocker;
        } else if (const char* issue = OverwriteIssueBlocker(old_interval, old, next, analysis)) {
          witness.directional_policy = issue;
        }
      }
      witness.completion = "not_evaluated";
      witness.local_intersection =
          old.bytes->Overlaps(*next.bytes) ? "proved_at_equal_bases" : "disjoint_at_equal_bases";
      witness.old_byte_offset = old.bytes->begin;
      witness.old_byte_size = old.bytes->end - old.bytes->begin;
      witness.new_byte_offset = next.bytes->begin;
      witness.new_byte_size = next.bytes->end - next.bytes->begin;
      if (scenarios.empty()) witness.reason = execution;
      const char* first_definition = "not_evaluated";
      const auto initial = scenarios.empty()
                               ? std::vector<ByteSpan>{}
                               : UniversallyFirstBytes(next, new_accesses, analysis, &first_definition);
      for (const auto& scenario : scenarios) {
        const char* last_access = nullptr;
        const auto terminal =
            QualifiedBytes(old, old_accesses, scenario.before, analysis, false, &last_access);
        witness.last_access = last_access;
        witness.first_definition = first_definition;
        if (terminal.empty() || initial.empty()) {
          witness.reason = terminal.empty() ? last_access : first_definition;
          continue;
        }
        if (const char* completion =
                CoversCompletion(old, next, analysis, scenario.before, scenario.after, carried)) {
          witness.completion = completion;
          witness.reason = "ordered_completion";
          continue;
        }
        witness.completion = "unknown_async_release";
        if (witness.directional_policy == "not_evaluated" &&
            HasUnresolvedFence(old, next, scenario, carried, analysis)) {
          witness.directional_policy = "unresolved_fence";
        }
        if (initial.size() != 1) {
          witness.reason = "multiple_exact_segments";
          continue;
        }
        const ByteSpan incoming = initial.front();
        if (carried_store_fill && HasInterveningLoopAccess(incoming, new_accesses, old.endpoint,
                                                           scenario.before, analysis, false)) {
          witness.reason = "intervening_new_root_access";
          continue;
        }
        const auto source = writer && !writer->args_.empty() ? AsVarLike(writer->args_[0]) : nullptr;
        const auto source_interval = analysis.IntervalOf(source);
        // A shadow window requires issue independence in addition to the
        // first/terminal byte query. In particular, the gather must not read
        // the reused old root, and its already-defined input must be stable.
        // Identical scope and no unresolved fence keep both endpoints on the
        // same visit; later consumers of the gathered value are unaffected.
        const bool shadow = !carried && store_to_vector && IsOp(writer, "tile.gather_mask") &&
                            next.endpoint.access_kind == AccessKind::Write &&
                            next.endpoint.operand_position == OperandPosition::Result &&
                            recorder.IsAlternatingGatherResult(next.endpoint.record) && source_interval &&
                            *source_interval != old_interval && *source_interval != new_interval &&
                            old.endpoint.branch_path == next.endpoint.branch_path &&
                            old.endpoint.loop_stack == next.endpoint.loop_stack && !analysis.HasEarlyExit() &&
                            !analysis.HasUnmodelledSync() &&
                            analysis.OperandsPredateStore(writer, old.endpoint, next.endpoint) &&
                            !HasUnresolvedFence(old, next, scenario, false, analysis);
        witness.new_byte_offset = incoming.begin;
        witness.new_byte_size = incoming.end - incoming.begin;
        // A later completed access can split a single store. Report each
        // surviving span under the original site, just like production.
        bool qualified = false;
        for (const auto span : terminal) {
          if (carried_store_fill &&
              HasInterveningLoopAccess(span, old_accesses, next.endpoint, scenario.after, analysis, true)) {
            continue;
          }
          qualified = true;
          witness.reason = "candidate";
          result.reason = "candidate";
          witness.old_byte_offset = span.begin;
          witness.old_byte_size = span.end - span.begin;
          witness.local_intersection =
              span.Overlaps(incoming) ? "proved_at_equal_bases" : "disjoint_at_equal_bases";
          if (shadow) {
            witness.shadow_windows = {{{span.begin, span.end}, {incoming.begin, incoming.end}}};
          }
          if (!append(witness)) return result;
        }
        if (qualified) break;
        witness.reason = "intervening_old_root_access";
      }
      if (witness.reason != "candidate" && !append(std::move(witness))) return result;
    }
  }
  return result;
}

void RecordGmDependencies(PairRecorder& recorder, const OrderIndex& order) {
  std::unordered_map<const Var*, size_t> store_by_result;
  for (size_t index = 0; index < recorder.inventory.operations.size(); ++index) {
    const auto& op = recorder.inventory.operations[index];
    const auto& access = recorder.explanation.accesses[index];
    if (!op.call || !op.result) continue;
    if (op.endpoint.access_kind == AccessKind::Read && IsOp(op.call, "tile.store") && access.index == 0) {
      store_by_result.emplace(op.result.get(), index);
      continue;
    }
    if (op.endpoint.access_kind != AccessKind::Write || !IsOp(op.call, "tile.load") ||
        op.call->args_.empty()) {
      continue;
    }
    const auto store = store_by_result.find(AsVarLike(op.call->args_[0]).get());
    if (store == store_by_result.end()) continue;
    const auto& old = recorder.inventory.operations[store->second];
    if (recorder.explanation.accesses[store->second].interval == access.interval ||
        !CoversControlPath(old.endpoint, op.endpoint)) {
      continue;
    }
    auto witness = DescribeWitness(recorder, order, old.endpoint, op.endpoint, false, nullptr, std::nullopt);
    witness.reason = "store_to_reload_ssa";
    if (witness.value_dependency == "proved_same_gm_raw") {
      const auto tensor = AsTensorTypeLike(old.result->GetType());
      witness.gm_base = tensor->memref_ ? (*tensor->memref_)->base_->name_hint_ : old.result->name_hint_;
    }
    recorder.explanation.gm_dependencies.push_back(std::move(witness));
  }
}

enum class HandoffRule : uint8_t { Legacy, ExplicitStore, OperandRoles };

ReuseDirectionExplanation ExplainDirection(size_t old, size_t next, bool loop_carried,
                                           const AllocationFrontier& prior, const AllocationFrontier& later,
                                           const PairRecorder& recorder, const OrderIndex& order,
                                           const AccessAnalysis& analysis, HandoffRule rule) {
  ReuseDirectionExplanation direction{old, next, loop_carried, "no_handoff", {}};
  if (rule == HandoffRule::Legacy &&
      (!prior.capabilities.general_handoff || !later.capabilities.general_handoff)) {
    direction.reason =
        !prior.capabilities.general_handoff ? "incomplete_old_accesses" : "incomplete_new_accesses";
    return direction;
  }
  if (const char* blocker = FrontierBlocker(prior, later)) {
    direction.reason = blocker;
    return direction;
  }
  constexpr size_t kWitnessLimit = 256;
  for (const auto& terminal : prior.terminal) {
    for (const auto& initial : later.initial_write) {
      std::optional<size_t> loop;
      const char* blocker = HandoffBlocker(analysis, prior, terminal, initial, loop_carried, &loop);
      const char* extension_blocker = nullptr;
      if (rule == HandoffRule::ExplicitStore && !blocker) {
        extension_blocker = ExplicitStoreRuleBlocker(analysis, terminal, initial, loop_carried);
      }
      if (rule == HandoffRule::OperandRoles && !blocker) {
        extension_blocker = OperandRoleRuleBlocker(prior, later, terminal, initial);
      }
      const bool eligible = !blocker && !extension_blocker;
      if (extension_blocker && direction.reason == "no_handoff") direction.reason = "no_qualified_handoff";
      if (direction.witnesses.size() == kWitnessLimit) {
        direction.witnesses_truncated = true;
        if (direction.reason == "candidate") return direction;
        if (!eligible) continue;
        // Preserve a qualifying endpoint pair even when the first one comes
        // after the diagnostics cap. Promotion itself never uses this cap.
        direction.witnesses.pop_back();
      }
      if (eligible) direction.reason = "candidate";
      const auto* witness_blocker =
          rule == HandoffRule::OperandRoles && !blocker ? extension_blocker : blocker;
      auto witness = DescribeWitness(recorder, order, terminal, initial, loop_carried, witness_blocker, loop);
      if (rule == HandoffRule::ExplicitStore && !blocker) {
        witness.explicit_store_rule = extension_blocker ? extension_blocker : "qualified";
        if (witness.explicit_store_rule == "shared_gm_storage") {
          witness.value_dependency = "proved_shared_gm_storage_unknown_window";
        }
      }
      direction.witnesses.push_back(std::move(witness));
      if (direction.witnesses_truncated && eligible) return direction;
    }
  }
  return direction;
}

// Explain a bounded SSA path from the later root's writer through a scalar
// tile.read into a different tile.read's index. This does not establish that
// aliases have not overwritten the producer's storage, nor any FIX/DMA wait.
void RecordIndexDependency(size_t incoming, const AccessAnalysis& analysis, PairRecorder& recorder) {
  auto& report = recorder.explanation;
  report.index_dependency_status = "no_matching_tile_read_index";
  if (analysis.IndexReadSitesOverflow()) {
    report.index_dependency_status = "read_site_limit";
    return;
  }
  if (analysis.ExceedsDirectionalControlDepth()) {
    report.index_dependency_status = "control_depth_limit";
    return;
  }
  if (recorder.inventory.operations.size() > 256) {
    report.index_dependency_status = "pair_access_limit";
    return;
  }
  const auto& reads = analysis.IndexReadSites();
  const auto& operations = recorder.inventory.operations;
  const auto& accesses = recorder.inventory.accesses;
  size_t remaining = 4096;
  for (const auto& source : reads) {
    if (remaining == 0) {
      report.index_dependency_status = "index_trace_budget";
      return;
    }
    --remaining;
    if (source.interval != incoming) continue;
    const VarPtr payload = AsVarLike(source.call->args_[0]);
    const auto producer = payload ? As<Call>(analysis.DefinitionOf(payload)) : nullptr;
    std::optional<size_t> writer_index;
    std::optional<size_t> read_index;
    for (size_t i = 0; i < operations.size(); ++i) {
      if (remaining == 0) {
        report.index_dependency_status = "index_trace_budget";
        return;
      }
      --remaining;
      if (accesses[i].interval != incoming) continue;
      if (operations[i].call == producer && operations[i].result == payload &&
          operations[i].endpoint.access_kind == AccessKind::Write &&
          operations[i].endpoint.operand_position == OperandPosition::Result) {
        writer_index = i;
      }
      if (operations[i].call == source.call && operations[i].endpoint.node == source.endpoint.node &&
          operations[i].endpoint.global_order == source.endpoint.global_order &&
          operations[i].endpoint.access_kind == AccessKind::Read) {
        read_index = i;
      }
    }
    if (!writer_index || !read_index) {
      report.index_dependency_status = "unknown_writer_or_read";
      continue;
    }
    const auto& writer = operations[*writer_index].endpoint;
    for (const auto& consumer : reads) {
      if (remaining == 0) {
        report.index_dependency_status = "index_trace_budget";
        return;
      }
      --remaining;
      if (consumer.interval == incoming || consumer.endpoint.node <= source.endpoint.node ||
          consumer.endpoint.global_order <= source.endpoint.global_order) {
        continue;
      }
      struct TraceContext {
        const AccessAnalysis& analysis;
        const AccessEndpoint& endpoint;
        [[nodiscard]] ExprPtr Definition(const VarPtr& value) const { return analysis.DefinitionOf(value); }
        std::optional<std::pair<size_t, size_t>> SiteOf(const Var* var) const {
          const auto node = analysis.DefinitionNode(var);
          const auto order = analysis.DefinitionOrder(var);
          return node && order ? std::optional{std::make_pair(*node, *order)} : std::nullopt;
        }
        bool IsParameter(const Var* var) const { return analysis.IsParameter(var); }
        bool IsLoopInduction(const Var* var) const { return analysis.IsLoopInduction(var, endpoint); }
      } context{analysis, consumer.endpoint};
      IndexTrace trace;
      trace.budget = std::min<size_t>(remaining, 128);
      const size_t initial_budget = trace.budget;
      const auto path = trace.Visit(consumer.call->args_[1], source.result.get(), context,
                                    consumer.endpoint.node, consumer.endpoint.global_order);
      remaining -= initial_budget - trace.budget;
      if (trace.exhausted) {
        report.index_dependency_status = "index_trace_budget";
        return;
      }
      if (path == IndexTraceResult::Unknown) {
        report.index_dependency_status = "unknown_index_expression";
        continue;
      }
      if (path != IndexTraceResult::Found) continue;
      // A direct SSA use is not an execution witness across different arms,
      // unrelated loops or a carried generation. A producer outside a loop is
      // valid for its first visit only when every intervening loop is nonempty.
      bool scope = writer.node < source.endpoint.node && writer.global_order < source.endpoint.global_order &&
                   source.endpoint.branch_path == consumer.endpoint.branch_path &&
                   source.endpoint.loop_stack == consumer.endpoint.loop_stack &&
                   writer.loop_stack.size() <= source.endpoint.loop_stack.size() &&
                   std::equal(writer.loop_stack.begin(), writer.loop_stack.end(),
                              source.endpoint.loop_stack.begin()) &&
                   std::includes(source.endpoint.branch_path.begin(), source.endpoint.branch_path.end(),
                                 writer.branch_path.begin(), writer.branch_path.end());
      for (size_t i = 0; scope && i < source.endpoint.loop_stack.size(); ++i) {
        const auto found = analysis.Loops().find(source.endpoint.loop_stack[i]);
        scope = found != analysis.Loops().end() && found->second.statement &&
                found->second.statement->kind_ == ForKind::Sequential && found->second.trip_count &&
                *found->second.trip_count > 0;
      }
      if (!scope) {
        report.index_dependency_status = "unknown_scope_or_generation";
        continue;
      }
      ReuseIndexDependency dependency{*writer_index,
                                      *read_index,
                                      consumer.interval,
                                      consumer.endpoint.node,
                                      consumer.endpoint.global_order,
                                      std::nullopt,
                                      std::nullopt,
                                      "same_iteration_if_executed",
                                      "not_proved"};
      if (trace.cast_site) {
        dependency.cast_container_statement = trace.cast_site->first;
        dependency.cast_container_expression = trace.cast_site->second;
      }
      report.index_dependencies.push_back(std::move(dependency));
      report.index_dependency_status = "proved_ssa_index_path";
      return;
    }
  }
}

struct MatTransferOverlap {
  size_t reader_interval;
  size_t load_interval;
  Site read;
  Site load;
  ByteSpan read_bytes;
  ByteSpan load_bytes;
};

bool HasIndependentMatDiagnosticGm(const AccessRecorder& batch, const AccessEndpoint& incoming,
                                   const AccessEndpoint& outgoing) {
  // Earlier compatible GM writes can delay a load even when the source
  // is a different formal. A shared loop may also carry an earlier write.
  const auto& writes = batch.mat_gm_writes;
  return writes.size() <= kDirectionalAccessLimit &&
         std::none_of(writes.begin(), writes.end(), [&](const auto& write) {
           const bool carried = !incoming.loop_stack.empty() && !write.loop_stack.empty() &&
                                incoming.loop_stack.front() == write.loop_stack.front();
           const auto depth = carried ? std::optional<size_t>(1) : std::nullopt;
           return (carried || write.global_order < outgoing.global_order) &&
                  ControlPathsCompatible(incoming.branch_path, write.branch_path, depth) &&
                  ControlPathsCompatible(outgoing.branch_path, write.branch_path, depth);
         });
}

bool HasReachingL0Consumers(const AccessAnalysis& analysis, const MatTransferRead& read,
                            const AccessEndpoint& production) {
  const auto& summary = analysis.Summaries()[read.consumer];
  if (summary.unsupported_accesses || summary.accesses.size() > kDirectionalAccessLimit) return false;
  bool producer = false;
  bool consumer = false;
  for (const auto& access : summary.accesses) {
    if (access.global_order < read.site.expression) continue;
    if (access.global_order == read.site.expression) {
      if (producer || access.access_kind != AccessKind::Write || !access.whole_matrix_operand) return false;
      producer = true;
      continue;
    }
    if (access.access_kind == AccessKind::Write) break;
    if (!access.whole_matrix_operand || access.route.resource != AccessResource::MatrixCompute ||
        !CoversControlPath(production, access)) {
      return false;
    }
    consumer |= analysis.HasStructuralExecution(access);
  }
  return producer && consumer;
}

std::optional<MatTransferOverlap> ExplainMatTransferOverlap(const AllocationPlan& plan,
                                                            const AccessAnalysis& analysis,
                                                            const AccessRecorder& batch, PairKey pair) {
  if (plan.intervals[pair.first].memory_space != MemorySpace::Mat ||
      plan.intervals[pair.second].memory_space != MemorySpace::Mat || analysis.HasEarlyExit() ||
      analysis.HasUnmodelledSync() || analysis.ExceedsDirectionalControlDepth()) {
    return std::nullopt;
  }
  const auto& transfers = analysis.StagedTransfers();
  const auto a = transfers.find(pair.first), b = transfers.find(pair.second);
  if (a == transfers.end() || b == transfers.end() || !a->second.source || !b->second.source) return {};
  if (a->second.load.expression > b->second.load.expression) std::swap(pair.first, pair.second);
  const auto& prior = transfers.at(pair.first);
  const auto& next = transfers.at(pair.second);
  const auto* load = analysis.OperationAt(prior.load);
  const auto* incoming = analysis.OperationAt(next.load);
  if (!load || !incoming || load->loop_stack != incoming->loop_stack ||
      !analysis.HasStructuralExecution(*load) || !analysis.HasStructuralExecution(*incoming)) {
    return {};
  }
  for (size_t id : load->loop_stack) {
    const auto& enclosing = analysis.Loops().at(id);
    if (!enclosing.statement || enclosing.statement->kind_ != ForKind::Sequential ||
        !enclosing.trip_count.value_or(0)) {
      return {};
    }
  }
  const auto* loop = load->loop_stack.empty() ? nullptr : &analysis.Loops().at(load->loop_stack.back());
  const auto& details = batch.mat_transfers;
  const auto old_reads = details.find(pair.first), new_reads = details.find(pair.second);
  if (old_reads == details.end() || new_reads == details.end()) return {};
  const auto complete = [&](size_t id, const MatTransferDetails& stream, const AccessEndpoint& producer) {
    return !analysis.TileEscapes(id) && stream.load_bytes && !stream.incomplete && !stream.reads.empty() &&
           std::all_of(stream.reads.begin(), stream.reads.end(), [&](const auto& read) {
             const auto* op = analysis.OperationAt(read.site);
             return read.bytes && op && producer.global_order < op->global_order &&
                    CoversControlPath(producer, *op) && HasReachingL0Consumers(analysis, read, *op);
           });
  };
  if (!complete(pair.first, old_reads->second, *load) ||
      !complete(pair.second, new_reads->second, *incoming)) {
    return {};
  }
  // The actual read sequence is collected in issue order. Only sites after
  // the incoming load in this scope can be exposed. A shared consumer root
  // anywhere in either stream makes the independent correspondence ambiguous.
  const auto& previous = old_reads->second.reads;
  const auto& following = new_reads->second.reads;
  for (const auto& read : previous) {
    if (std::any_of(following.begin(), following.end(),
                    [&](const auto& peer) { return read.consumer == peer.consumer; })) {
      return {};
    }
  }
  const auto start =
      std::upper_bound(previous.begin(), previous.end(), next.load.expression,
                       [](size_t order, const auto& read) { return order < read.site.expression; });
  const auto call = GetStatementCall(incoming->statement).first;
  if (!call) return {};
  // The source is shared by the read alternatives. Qualify it lazily,
  // after a read supplies a concrete issue opportunity.
  std::optional<PrefetchSource> source;
  for (auto it = start; it != previous.end(); ++it) {
    const auto* read = analysis.OperationAt(it->site);
    if (!HasMatIssueOpportunity(plan, analysis, pair.first, pair.second, it->site) ||
        !HasUnfencedCommonVisit(analysis, *incoming, *read))
      continue;
    if (!source) source = ResolvePrefetchSource(analysis, loop, call);
    if (!source->storage) return {};
    if (HasIndependentMatDiagnosticGm(batch, *incoming, *read) &&
        HasIndependentPrefetchAddress(analysis, loop, call, *incoming, *read, source->value)) {
      auto load_site = next.load;
      load_site.position = OperandPosition::Result;
      return MatTransferOverlap{pair.first, pair.second, it->site,
                                load_site,  *it->bytes,  *new_reads->second.load_bytes};
    }
  }
  return {};
}

// These probes describe operand pairs, not complete root frontiers. In
// particular they cannot establish global memory disjointness, or that a
// new placement avoids a competing handoff. Keep them out of pricing.
bool IndependentVectorInputs(const AccessAnalysis& analysis, const AccessEndpoint& read,
                             const AccessEndpoint& write, const CallPtr& call) {
  // Resource order already models completion on this pipe. Ask the separate
  // question whether the writer's inputs were defined before the reader.
  if (!analysis.HasStructuralExecution(read) || !analysis.HasStructuralExecution(write) ||
      !HasUnfencedCommonVisit(analysis, read, write) ||
      analysis.HasSyncBetween(read.global_order, write.global_order) ||
      !analysis.Order().SameRegion(read.node, write.node) ||
      analysis.Order().ChainIndexOf(write.node) != analysis.Order().ChainIndexOf(read.node) + 1)
    return false;
  for (const auto& arg : call->args_) {
    if (As<ConstInt>(arg) || As<ConstFloat>(arg)) continue;
    const auto value = AsVarLike(arg);
    if (!value) return false;
    if (analysis.IsParameter(value.get())) continue;
    const auto definition = analysis.DefinitionNode(value.get());
    if (!definition || *definition >= read.node || analysis.IsConditionalDefinition(value.get(), write))
      return false;
  }
  return true;
}

bool WholeVectorDestination(const AccessAnalysis& analysis, const AllocationPlan& plan, size_t id,
                            const DirectionalAccess& access, const CallPtr& call, const VarPtr& result) {
  const auto& write = access.endpoint;
  const auto bytes = plan.intervals[id].size;
  if (!analysis.Footprints().IsWholeAlignedVecView(result, bytes) ||
      !analysis.HasWholeValidityAt(result, write, true))
    return false;
  for (const auto& arg : call->args_) {
    if (const auto value = AsVarLike(arg);
        value && As<TileType>(value->GetType()) && analysis.IntervalOf(value) == id)
      return false;
  }
  if (access.pure_write && access.bytes && access.bytes->begin == 0 && access.bytes->end == bytes)
    return true;
  const auto contract = analysis.Footprints().QualifyAccess(call, As<TileType>(result->GetType()),
                                                            write.GetSite(), access.pipe);
  if (!contract.packed_row_result) return false;
  const auto input = AsVarLike(call->args_.front());
  return input && analysis.HasWholeValidityAt(input, write);
}

void RecordVectorExposure(const AllocationPlan& plan, const AccessAnalysis& analysis, size_t prior,
                          size_t incoming, bool carried, ReusePairDetails& details) {
  const auto& a = analysis.DirectionalAccesses(prior);
  const auto& b = analysis.DirectionalAccesses(incoming);
  if (a.empty() || b.empty() || a.size() > kDirectionalAccessLimit || b.size() > kDirectionalAccessLimit ||
      analysis.HasEarlyExit() || analysis.TileEscapes(prior) || analysis.TileEscapes(incoming) ||
      IsExternalRoot(plan, prior, analysis) || IsExternalRoot(plan, incoming, analysis))
    return;
  const auto& last = a.back();
  const auto& first = b.front();
  const auto& read = last.endpoint;
  const auto& write = first.endpoint;
  if (read.access_kind != AccessKind::Read || write.access_kind != AccessKind::Write ||
      write.operand_position != OperandPosition::Result || read.loop_stack != write.loop_stack ||
      read.branch_path != write.branch_path || read.node == write.node || (read.node > write.node) != carried)
    return;
  const auto [call, result] = GetStatementCall(write.statement);
  if (!call || !result || result != plan.intervals[incoming].variable) return;
  const auto* loop = read.loop_stack.empty() ? nullptr : &analysis.Loops().at(read.loop_stack.back());
  if (loop && !loop->statement) return;
  if (loop && loop->has_pipeline_membership) {
    // Diagnostic only. Distinct pipeline slots cannot establish a common issue region.
    const auto reader = GetStatementCall(read.statement).first;
    const auto tag = call->GetAttr<std::string>(kPipelineMembershipAttr, "");
    if (carried || first.pipe != PipeType::V || !reader || tag.empty() ||
        reader->GetAttr<std::string>(kPipelineMembershipAttr, "") != tag)
      return;
  }
  ReuseHandoffWitness witness{};
  if (carried) {
    if (!loop || analysis.HasUnmodelledSync() || last.pipe != PipeType::MTE3 || first.pipe != PipeType::V ||
        !last.bytes || last.bytes->begin != 0 || last.bytes->end != plan.intervals[prior].size ||
        !WholeVectorDestination(analysis, plan, incoming, first, call, result))
      return;
    const size_t id = read.loop_stack.back();
    const auto visit =
        FindVisit(analysis, read.GetSite(), write.GetSite(), IterationRelation::NextIteration, id);
    if (!HasVisitEvidence(visit) || loop->trip_count == 1 || loop->trip_count == 0) return;
    witness.crossed_loop = id;
    witness.reason = "store_vector_overwrite";
    witness.execution_path = visit == VisitStatus::Witnessed ? "next_iteration" : "conditional_on_repeat";
  } else {
    if (last.pipe != PipeType::V || !analysis.IsWholeVectorRead(plan, prior, read)) return;
    if (first.pipe == PipeType::MTE2) {
      if (!analysis.IsProvedWholeLoad(write, plan.intervals[incoming].size) ||
          !analysis.Footprints().IsWholeAlignedVecView(result, plan.intervals[incoming].size))
        return;
      const auto visit = FindVisit(analysis, read.GetSite(), write.GetSite(), IterationRelation::Forward);
      if (!HasVisitEvidence(visit)) return;
      const auto source = ResolvePrefetchSource(analysis, loop, call);
      if (!source.storage || !HasIndependentPrefetchAddress(analysis, loop, call, write, read, source.value))
        return;
      witness.reason = "vector_read_refill";
      witness.execution_path = visit == VisitStatus::Witnessed ? "same_visit" : "conditional_on_entry";
    } else {
      if (first.pipe != PipeType::V ||
          !WholeVectorDestination(analysis, plan, incoming, first, call, result) ||
          !IndependentVectorInputs(analysis, read, write, call))
        return;
      witness.reason = "same_pipe_vector_reuse";
      witness.execution_path = "common_visit";
      witness.completion = "ordered_same_pipe";
      witness.value_dependency = "inputs_defined_before_reader";
    }
  }
  witness.old_access = FindOperandBySite(details.accesses, read.GetSite());
  witness.new_access = FindOperandBySite(details.accesses, write.GetSite());
  witness.old_byte_offset = witness.new_byte_offset = 0;
  witness.old_byte_size = plan.intervals[prior].size;
  witness.new_byte_size = plan.intervals[incoming].size;
  details.vector_exposures.push_back(std::move(witness));
}

void ExplainRequestedPair(const AllocationPlan& plan, const AccessAnalysis& analysis,
                          const AccessFrontiers& models, const AccessRecorder& batch,
                          PairRecorder& recorder) {
  const auto& augmented = models.augmented_order ? *models.augmented_order : analysis.Order();
  auto& explanation = recorder.explanation;
  RecordAccumulatorGenerations(recorder.inventory, analysis);
  RecordGmDependencies(recorder, analysis.Order());
  const PairKey requested{recorder.first, recorder.second};
  explanation.pair_gate = "eligible";
  if (!explanation.separations.empty()) {
    explanation.pair_gate = "hard_separation";
  } else if (const char* blocker = LifetimePairBlocker(plan, requested)) {
    explanation.pair_gate = blocker;
  }
  const auto& first = models.roots[requested.first];
  const auto& second = models.roots[requested.second];
  if (explanation.visited_by_enumerator) {
    explanation.enumeration_reason = "visited";
  } else if (explanation.pair_gate != "eligible" && explanation.pair_gate != "hard_separation") {
    explanation.enumeration_reason = explanation.pair_gate;
  } else if (first.has_region && second.has_region &&
             (first.last_region < second.first_region || second.last_region < first.first_region)) {
    explanation.enumeration_reason = "ordered_completion";
  } else if (!first.complete || !second.complete) {
    explanation.enumeration_reason = "incomplete_accesses";
  } else {
    explanation.enumeration_reason = "no_cross_resource_frontiers";
  }

  const auto ordered = LifetimeOrder(plan, requested);
  if (plan.intervals[ordered.first].memory_space == MemorySpace::Vec &&
      plan.intervals[ordered.second].memory_space == MemorySpace::Vec) {
    RecordIndexDependency(ordered.second, analysis, recorder);
    if (explanation.pair_gate == "eligible" && HasStrictForwardGap(plan, ordered.first, ordered.second)) {
      RecordVectorExposure(plan, analysis, ordered.first, ordered.second, false, explanation);
      RecordVectorExposure(plan, analysis, ordered.second, ordered.first, true, explanation);
    }
  }
  if (const auto overlap = ExplainMatTransferOverlap(plan, analysis, batch, requested)) {
    ReuseHandoffWitness witness{};
    witness.old_access = FindOperandBySite(explanation.accesses, overlap->read);
    witness.new_access = FindOperandBySite(explanation.accesses, overlap->load);
    witness.reason = "mat_transfer_overlap";
    witness.execution_path = "proved_same_iteration";
    witness.last_access = "mat_read_with_proved_l0_consumer";
    witness.completion = "unknown_async_release";
    witness.old_byte_offset = overlap->read_bytes.begin;
    witness.old_byte_size = overlap->read_bytes.end - overlap->read_bytes.begin;
    witness.new_byte_offset = overlap->load_bytes.begin;
    witness.new_byte_size = overlap->load_bytes.end - overlap->load_bytes.begin;
    explanation.directional_proofs.push_back({overlap->reader_interval,
                                              overlap->load_interval,
                                              false,
                                              "mat_transfer_overlap",
                                              {std::move(witness)}});
  }
  if (explanation.pair_gate != "eligible") return;
  if (auto handoff = AnalyzeAccumulatorHandoff(ordered.first, ordered.second, plan, analysis, recorder.callee,
                                               recorder.caller_storage, AccumulatorQuery::Explanation)) {
    explanation.accumulator_handoffs.push_back(DescribeAccumulatorHandoff(*handoff, explanation.accesses));
  }
  if (auto exposure = FindDrainRefillExposure(ordered.first, ordered.second, plan, analysis, models,
                                              recorder.callee, recorder.caller_storage)) {
    auto witness = DescribeAccumulatorHandoff(*exposure, explanation.accesses);
    witness.reason = "accumulator_drain_refill_exposure";
    witness.execution_path = "proved_joint_refill_visit";
    explanation.accumulator_handoffs.push_back(std::move(witness));
  }
  const auto describe = [&](const std::vector<AllocationFrontier>& views, const OrderIndex& order,
                            HandoffRule rule) {
    return std::vector<ReuseDirectionExplanation>{
        ExplainDirection(ordered.first, ordered.second, false, views[ordered.first], views[ordered.second],
                         recorder, order, analysis, rule),
        ExplainDirection(ordered.second, ordered.first, true, views[ordered.second], views[ordered.first],
                         recorder, order, analysis, rule)};
  };
  explanation.legacy_directions = describe(models.roots, analysis.Order(), HandoffRule::Legacy);
  explanation.directional_proofs = {
      ExplainDirectionalProof(ordered.first, ordered.second, false, plan, analysis, recorder),
      ExplainDirectionalProof(ordered.second, ordered.first, true, plan, analysis, recorder)};
  if (models.roots[ordered.first].directional.domain == VisitDomain::Adjacent &&
      !models.roots[ordered.first].directional.stores.empty() &&
      !models.roots[ordered.second].directional.initial_writes.empty()) {
    explanation.directional_proofs.push_back(
        ExplainDirectionalProof(ordered.first, ordered.second, true, plan, analysis, recorder, true));
  }
  explanation.explicit_store_directions = describe(models.roots, augmented, HandoffRule::ExplicitStore);
  if (models.roots[ordered.first].capabilities.exact_vector_dma ||
      models.roots[ordered.second].capabilities.exact_vector_dma) {
    const auto& views = models.roots;
    if (HasStrictForwardGap(plan, ordered.first, ordered.second)) {
      explanation.operand_role_direction =
          ExplainDirection(ordered.first, ordered.second, false, views[ordered.first], views[ordered.second],
                           recorder, augmented, analysis, HandoffRule::OperandRoles);
    } else {
      explanation.operand_role_direction =
          ReuseDirectionExplanation{ordered.first, ordered.second, false, "same_lifetime_point", {}};
    }
  }
}

}  // namespace
}  // namespace reuse_access

ReuseExplanationBatch ExplainReusePenaltiesBatch(const FunctionPtr& func,
                                                 const AllocationPlan& allocation_plan,
                                                 const backend::Backend& backend,
                                                 const std::vector<std::pair<size_t, size_t>>& pairs,
                                                 ReuseEnumeration enumeration, const ProgramPtr& program) {
  CHECK(func && (!program || program->GetFunction(func->name_) == func))
      << "Caller evidence requires the exact function from the supplied program";
  ReuseExplanationBatch batch;
  if (pairs.empty()) return batch;
  reuse_access::RecognitionTrace trace;
  std::vector<ReuseOperandAccess> accesses;
  reuse_access::AccessRecorder inventory(accesses);
  const auto& roots = allocation_plan.intervals;
  for (const auto& [a, b] : pairs) {
    CHECK(a != b && a < roots.size() && b < roots.size())
        << "ExplainReusePenalties requires two distinct interval IDs in the supplied allocation plan";
    inventory.selected.insert(a);
    inventory.selected.insert(b);
    inventory.track_indices |=
        roots[a].memory_space == MemorySpace::Vec && roots[b].memory_space == MemorySpace::Vec;
    trace.pairs.try_emplace(reuse_access::NormalizePair(a, b));
  }

  for (const auto& separation : allocation_plan.separations) {
    const auto pair = reuse_access::NormalizePair(separation.first, separation.second);
    if (auto it = trace.pairs.find(pair); it != trace.pairs.end()) {
      auto& reasons = it->second.separations;
      reasons.insert(reasons.end(), separation.reasons.begin(), separation.reasons.end());
    }
  }
  CallerGmDisjointness caller(program);
  const reuse_access::AccessAnalysis analysis(func, allocation_plan, backend, &inventory, nullptr, &caller);
  batch.production_edges = reuse_access::RecognizeFromAccesses(func, backend, allocation_plan, analysis,
                                                               enumeration, caller, nullptr, &trace)
                               .penalties;
  std::vector<std::vector<size_t>> by_root(roots.size());
  for (size_t i = 0; i < accesses.size(); ++i) by_root[accesses[i].interval].push_back(i);
  batch.details.reserve(pairs.size());
  for (const auto& [a, b] : pairs) {
    const auto pair = reuse_access::NormalizePair(a, b);
    auto& result = batch.details.emplace_back();
    result.target = backend.GetTargetName();
    result.buffer_ir_selected = func->GetAttr<bool>(kAttrBufferIrSelected, false);
    result.dynamic_store_decisions = trace.dynamic_stores;
    reuse_access::PairRecorder recorder(pair, result, func, caller, inventory, by_root);
    const auto& observed = trace.pairs.at(pair);
    result.visited_by_enumerator = observed.visited;
    result.separations = observed.separations;
    if (const auto& accepted = observed.evidence) {
      // Includes structural witnesses outside the indexed sweep.
      result.visited_by_enumerator = true;
      result.edge_origin = ReusePenaltyOriginName(accepted->origin);
      for (const auto& event : accepted->alternatives) {
        using Relation = reuse_access::IterationRelation;
        const auto iteration = event.relation == Relation::Forward      ? "forward"
                               : event.relation == Relation::LaterVisit ? "later_visit"
                                                                        : "next_iteration";
        result.activations.push_back({reuse_access::FindOperandBySite(result.accesses, event.terminal),
                                      reuse_access::FindOperandBySite(result.accesses, event.initial),
                                      iteration, event.crossed_loop, event.window, event.window_group});
      }
    }
    reuse_access::ExplainRequestedPair(allocation_plan, analysis, trace.models, inventory, recorder);
  }
  return batch;
}

ReusePairExplanation ExplainReusePenalties(const FunctionPtr& func, const AllocationPlan& allocation_plan,
                                           const backend::Backend& backend, size_t first_interval,
                                           size_t second_interval, ReuseEnumeration enumeration,
                                           const ProgramPtr& program) {
  auto batch = ExplainReusePenaltiesBatch(func, allocation_plan, backend, {{first_interval, second_interval}},
                                          enumeration, program);
  return {std::move(batch.details.front()), std::move(batch.production_edges)};
}

}  // namespace pypto::ir::dsa_adapter
