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

#include "src/ir/transforms/dsa/reuse_mat_transfers.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/dsa/caller_gm_disjointness.h"
#include "src/ir/transforms/dsa/reuse_access_analysis.h"
#include "src/ir/transforms/dsa/reuse_access_contracts.h"
#include "src/ir/transforms/dsa/reuse_execution_paths.h"
#include "src/ir/transforms/dsa/reuse_handoff.h"
#include "src/ir/transforms/dsa/reuse_issue_dependency.h"
#include "src/ir/transforms/dsa/reuse_penalty_policy.h"
#include "src/ir/transforms/dsa/reuse_witness.h"

namespace pypto::ir::dsa_adapter::reuse_access {

namespace {
struct MatIssueContext {
  CallerGmDisjointness& caller;
  const FunctionPtr& function;
  const CountedLoop* loop = nullptr;
};

bool IndependentMatRefill(const AccessAnalysis& analysis, const AccessEndpoint& old,
                          const AccessEndpoint& next, const MatIssueContext& scope) {
  const auto* loop = scope.loop;
  const auto [load, result] = GetStatementCall(next.statement);
  const auto old_result = GetStatementCall(old.statement).second;
  if (!load || !result || !old_result) return false;
  const auto source = AsVarLike(load->args_.front());
  if (!source) return false;
  // Scalar address producers already defined on this path cannot depend on
  // the MTE1 issue. Later definitions must be transparent to the SSA walk.
  struct Context {
    const AccessAnalysis& analysis;
    const AccessEndpoint& incoming;
    size_t earlier_node;
    size_t issue_node;
    const Var* earlier_result;
    bool IsParameter(const Var* var) const {
      const auto definition = analysis.DefinitionNode(var);
      return analysis.IsParameter(var) ||
             (As<ScalarType>(var->GetType()) && definition && *definition < earlier_node &&
              analysis.DefinitionCoversPath(var, incoming));
    }
    bool IsLoopInduction(const Var* var) const {
      // All of these loops were qualified on the same concrete visit, even
      // if their trip counts are dynamic.
      return std::any_of(incoming.loop_stack.begin(), incoming.loop_stack.end(), [&](size_t id) {
        return analysis.Loops().at(id).statement->loop_var_.get() == var;
      });
    }
    ExprPtr Definition(const VarPtr& var) const { return analysis.DefinitionOf(var); }
    std::optional<size_t> DefinitionNode(const Var* var) const { return analysis.DefinitionNode(var); }
    bool IsConditionalDefinition(const Var* var) const {
      return !analysis.DefinitionCoversPath(var, incoming);
    }
    std::optional<bool> Stable(const VarPtr&, size_t&) const { return false; }
    const char* StabilityBlocker() const { return "unknown_mat_refill_address"; }
    bool PredecessorLoadCompleted(size_t) const { return false; }
  } context{analysis, next, loop ? loop->node : old.node, next.node, old_result.get()};
  IssueDependency issue;
  issue.track_tensor_indices = loop != nullptr;
  issue.Visit(load, context);
  if (issue.blocker || issue.reaches_earlier_result || !issue.gm_load_bases.count(source.get())) return false;
  if (!loop) {
    if (issue.gm_load_bases.size() != 1) return false;
    if (!analysis.HasMatGmWriteBetween(old.global_order, next.global_order)) return true;
    if (analysis.MatIssueEffects().size() > kMatDiscoveryLimit) return false;
  }
  for (const auto* base : issue.gm_load_bases) {
    if (!base || (base != source.get() && !analysis.IsReadOnlyTensorParameter(base))) return false;
  }
  // Inspect the suffix of this iteration and prefix of its successor under
  // their respective paths. An outbound FIX notification does not consume
  // an MTE1 credit. Inbound waits, barriers and unknown effects block.
  for (const auto& [effect, destination] : analysis.MatIssueEffects()) {
    if (loop) {
      if (effect.node <= loop->node || effect.node >= loop->end_node) continue;
      const bool suffix =
          effect.node > old.node && ControlPathsCompatible(effect.branch_path, old.branch_path, {});
      const bool prefix =
          effect.node < next.node && ControlPathsCompatible(effect.branch_path, next.branch_path, {});
      if (!suffix && !prefix) continue;
    } else if (effect.global_order <= old.global_order || effect.global_order >= next.global_order) {
      continue;
    }
    const auto call = GetStatementCall(effect.statement).first;
    if (!destination) {
      // FindSampledNextVisit checks ALL fences at the exact induction
      // value on each side of the loop boundary.
      if (IsAllPipeBarrier(call)) continue;
      if (IsOp(call, "system.sync_set") &&
          (call->args_.empty() || (call->args_.size() == 1 && As<ConstInt>(call->args_.front()))) &&
          call->GetKwarg<int>("pipe", -1) == static_cast<int>(PipeType::FIX))
        continue;
      return false;
    }
    if (!IsOp(call, "tile.store") ||
        scope.caller.Prove(scope.function, destination, issue.gm_load_bases).size() !=
            issue.gm_load_bases.size())
      return false;
  }
  return true;
}

std::vector<HandoffEvent> MatRefillWindows(size_t interval, const MatRefillTransfer& old,
                                           const MatRefillTransfer& next, uint64_t next_size) {
  const auto& read = *old.read_bytes;
  std::vector<HandoffEvent> events;
  // Both accesses supply lower bounds. Enumerate their actual runs, keeping
  // their relative offsets distinct. The cap bounds solver and trace work.
  for (const auto& range : *next.payload) {
    if (!range.rows || !range.width) continue;
    const auto write = range.CoalesceAdjacent(next_size);
    if (!write || read.rows > (kDirectionalAccessLimit - events.size()) / write->rows) return {};
    for (uint64_t row = 0; row < read.rows; ++row) {
      const auto from = read.offset + row * read.pitch;
      for (uint64_t group = 0; group < write->rows; ++group) {
        const auto to = write->offset + group * write->pitch;
        const dsa::PairedReuseWindow window{{from, from + read.width}, {to, to + write->width}};
        events.push_back({*old.read, *next.load, interval, IterationRelation::Forward, std::nullopt, window});
      }
    }
  }
  return events;
}

// A refill can switch matrix operands. The incoming MTE2 footprint is
// independent of the layout of its later MTE1 read (e.g. a transpose view).
// Use the last read on each outgoing path and the first load per incoming
// path. The path sample is one positive witness, never an exclusion proof.
void RecognizeCarriedMatRefills(const FunctionPtr& func, CallerGmDisjointness& caller,
                                const AllocationPlan& plan, const AccessAnalysis& analysis,
                                ReusePenaltyPolicy& policy, std::vector<PairKey>& stream_pairs,
                                ReuseRecognitionWork* work) {
  const auto& transfers = analysis.MatRefillTransfers();
  if (analysis.HasEarlyExit() || analysis.ExceedsDirectionalControlDepth() || !analysis.HasRepeatingLoop() ||
      transfers.size() > kMatDiscoveryLimit || analysis.MatIssueEffects().size() > kMatDiscoveryLimit)
    return;

  struct Member {
    size_t id;
    size_t stream;
    MemorySpace side;
    const AccessEndpoint* load;
    const AccessEndpoint* read;
  };
  using Path = std::tuple<size_t, std::vector<size_t>, std::vector<BranchChoice>>;
  std::map<Path, size_t> first_load, last_read;
  std::map<std::pair<const Var*, MemorySpace>, size_t> streams;
  std::vector<Member> members;
  for (const auto& [id, t] : transfers) {
    if (!t.load || !t.payload || !t.side || !t.read || analysis.TileEscapes(id)) continue;
    const auto* load = analysis.OperationAt(*t.load);
    const auto* read = analysis.OperationAt(*t.read);
    if (!load || !read || load->loop_stack.empty()) continue;
    const auto call = GetStatementCall(load->statement).first;
    const auto source = call ? AsVarLike(call->args_.front()) : nullptr;
    if (!source || !analysis.IsParameter(source.get())) continue;
    const size_t stream = streams.try_emplace({source.get(), *t.side}, id).first->second;
    members.push_back({id, stream, *t.side, load, read});
    const Path path{stream, load->loop_stack, load->branch_path};
    auto& first = first_load.try_emplace(path, load->node).first->second;
    first = std::min(first, load->node);
    auto& last = last_read[path];
    last = std::max(last, read->node);
  }

  // At most 64 roots and 64 indexed effects. Keep one stream relation
  // per carrying loop, independent of how many paths supply witnesses.
  std::set<std::tuple<size_t, size_t, size_t>> carried;
  size_t budget = 262'144;
  for (const auto& out : members) {
    const auto& prior = transfers.at(out.id);
    if (prior.incomplete || !prior.read_bytes ||
        last_read.at({out.stream, out.load->loop_stack, out.load->branch_path}) != out.read->node)
      continue;
    // Carry across panel visits while retaining the terminal reduction's
    // own loop scope and operand identity.
    const auto owner = out.load->loop_stack.back();
    const auto& loop = analysis.Loops().at(owner);
    if (loop.trip_count && *loop.trip_count < 2) continue;
    for (const auto& in : members) {
      if (!budget || in.side == out.side || in.load->node <= loop.node ||
          first_load.at({in.stream, in.load->loop_stack, in.load->branch_path}) != in.load->node ||
          !HasStrictForwardGap(plan, in.id, out.id) || !policy.Eligible({out.id, in.id}))
        continue;
      if (work) ++work->candidate_pairs;
      const auto& next = transfers.at(in.id);
      if (!IndependentMatRefill(analysis, *out.read, *in.load, {caller, func, &loop})) continue;
      const auto allowance = std::min<size_t>(budget, 32768);
      size_t remaining = allowance;
      const auto visit = FindSampledNextVisit(analysis, *out.read, *in.load, owner, remaining);
      budget -= allowance - remaining;
      if (work) {
        ++work->endpoint_tests;
        work->guard_nodes += allowance - remaining;
        if (!remaining && visit != VisitStatus::Witnessed) ++work->bounded_analysis_fallbacks;
      }
      if (visit != VisitStatus::Witnessed) continue;
      auto windows = MatRefillWindows(out.id, prior, next, plan.intervals[in.id].size);
      for (auto& event : windows) {
        event.relation = IterationRelation::NextIteration;
        event.crossed_loop = owner;
      }
      if (policy.Submit({out.id, in.id}, {ReusePenaltyOrigin::MatTransferRefill, std::move(windows)}))
        carried.emplace(owner, out.stream, in.stream);
    }
  }

  // Alternative transfers can keep a shared loop wait live even when
  // the witnessed byte windows are disjoint. Collect only eligible pairs
  // in those streams. A shared wait does not imply a joint execution.
  if (carried.empty()) return;
  for (const auto& a : members) {
    const auto owner = a.load->loop_stack.back();
    const auto& loop = analysis.Loops().at(owner);
    for (const auto& b : members) {
      if (b.load->node > loop.node && b.load->node < loop.end_node &&
          carried.count({owner, a.stream, b.stream}) && HasStrictForwardGap(plan, b.id, a.id) &&
          policy.Eligible({a.id, b.id}))
        stream_pairs.push_back(NormalizePair(a.id, b.id));
    }
  }
}

void RecognizeMatRefills(const MatIssueContext& context, const AllocationPlan& plan,
                         const AccessAnalysis& analysis, ReusePenaltyPolicy& policy,
                         ReuseRecognitionWork* work) {
  if (analysis.HasEarlyExit() || analysis.ExceedsDirectionalControlDepth()) return;
  // Partial loads can also follow their own operand stream across
  // unrelated transfers. Keep that search and its sample budget separate
  // from adjacent runs, which can refill either side.
  using Scope = std::tuple<std::vector<size_t>, std::vector<BranchChoice>, MemorySpace>;
  struct Event {
    size_t order;
    size_t interval;
    bool read;
  };
  const auto& transfers = analysis.MatRefillTransfers();
  std::map<Scope, std::vector<Event>> scopes;
  for (const auto& [id, transfer] : transfers) {
    if (!transfer.load) continue;
    const auto* load = analysis.OperationAt(*transfer.load);
    if (!load) continue;
    const auto record = [&](MemorySpace side) {
      auto& stream = scopes[{load->loop_stack, load->branch_path, side}];
      stream.push_back({load->global_order, id, false});
      if (transfer.read && !transfer.incomplete && !analysis.TileEscapes(id)) {
        stream.push_back({transfer.read->expression, id, true});
      }
    };
    if (transfer.side && !transfer.incomplete) {
      record(*transfer.side);
      record(MemorySpace::Mat);
    } else {
      // An unclassified refill may belong to either operand stream. It
      // delimits the conservative search even without a byte proof.
      record(MemorySpace::Mat);
      record(MemorySpace::Left);
      record(MemorySpace::Right);
    }
  }
  // Sort each common scope once. For the per-operand streams a
  // refill ends this search opportunity, without proving any read completed.
  size_t same_budget = 262'144;
  size_t combined_budget = 262'144;
  constexpr size_t kScopeSampleBudget = 32'768;
  for (auto& [scope, events] : scopes) {
    const bool combined = std::get<2>(scope) == MemorySpace::Mat;
    auto& function_sample_budget = combined ? combined_budget : same_budget;
    const auto allowance = std::min(kScopeSampleBudget, function_sample_budget);
    size_t sample_budget = allowance;
    std::sort(events.begin(), events.end(), [](const auto& a, const auto& b) { return a.order < b.order; });
    std::optional<size_t> terminal;
    std::optional<VisitStatus> visit_sample;
    const auto offer = [&](size_t prior, size_t incoming) {
      const auto& old = transfers.at(prior);
      const auto& next = transfers.at(incoming);
      if (!next.payload || !next.read || next.incomplete || analysis.TileEscapes(incoming) ||
          !HasStrictForwardGap(plan, prior, incoming) || !policy.Eligible({prior, incoming}))
        return;
      if (work) {
        ++work->candidate_pairs;
        ++work->endpoint_tests;
      }
      const auto* read = analysis.OperationAt(*old.read);
      const auto* load = analysis.OperationAt(*next.load);
      if (!read || !load ||
          !HasVisitEvidence(
              FindSampledForwardVisit(analysis, *old.read, *next.load, visit_sample, sample_budget)) ||
          !IndependentMatRefill(analysis, *read, *load, context))
        return;
      auto windows = MatRefillWindows(prior, old, next, plan.intervals[incoming].size);
      if (windows.empty() && work) ++work->bounded_analysis_fallbacks;
      policy.Submit({prior, incoming}, {ReusePenaltyOrigin::MatTransferRefill, std::move(windows)});
    };
    struct Transition {
      std::vector<size_t> reads;
      std::vector<size_t> fills;
    };
    std::map<size_t, Transition> transitions;
    for (const auto& event : events) {
      const auto& transfer = transfers.at(event.interval);
      if (combined) {
        if (event.read) {
          transitions[transfer.read_epoch].reads.push_back(event.interval);
        } else {
          transitions[transfer.fill_epoch].fills.push_back(event.interval);
        }
      } else if (event.read) {
        terminal = event.interval;
      } else if (const auto prior = std::exchange(terminal, std::nullopt)) {
        const auto& old = transfers.at(*prior);
        if (old.partial || transfer.partial) offer(*prior, event.interval);
      }
    }
    // A read run followed by a fill run can expose more than just the
    // adjacent pair. Never filter on the current solution's collisions.
    // Epochs include accesses in other scopes, so a hidden intermediate
    // fill cannot make two peeled panels look adjacent.
    for (const auto& [epoch, run] : transitions) {
      if (run.reads.empty() || run.fills.empty()) continue;
      if (run.reads.size() > kMatDiscoveryLimit / run.fills.size()) {
        if (work) ++work->bounded_analysis_fallbacks;
        continue;
      }
      for (const auto prior : run.reads) {
        for (const auto incoming : run.fills) offer(prior, incoming);
      }
    }
    function_sample_budget -= allowance - sample_budget;
    if (work) {
      work->guard_nodes += allowance - sample_budget;
      if (!sample_budget && visit_sample == VisitStatus::Unknown) ++work->bounded_analysis_fallbacks;
    }
  }
}

}  // namespace

bool HasMatIssueOpportunity(const AllocationPlan& plan, const AccessAnalysis& analysis, size_t a, size_t b,
                            const Site& older_read) {
  const auto& transfers = analysis.StagedTransfers();
  const auto& first = transfers.at(a);
  const auto& next = transfers.at(b);
  return a != b && first.load.expression < next.load.expression &&
         plan.effective_lifetimes[a].Overlaps(plan.effective_lifetimes[b]) &&
         HasVisitEvidence(FindVisit(analysis, next.load, older_read, IterationRelation::Forward));
}

// An MTE2 prefetch for a later stage can overlap an MTE1 read of
// the previous stage. Pair by producer stream, independently of MAD
// structure, tile type, loop stride or the number of consumers.
// The index has one entry per (loop, pipeline, GM source, stage).
void RecognizeConcurrentTransfers(const AllocationPlan& plan, const AccessAnalysis& analysis,
                                  ReuseRecognition& result) {
  using Stream = std::tuple<size_t, int32_t, const Var*>;
  std::map<Stream, std::map<int32_t, std::optional<size_t>>> streams;
  const auto& transfers = analysis.StagedTransfers();
  std::map<size_t, size_t> loads;
  std::map<size_t, std::set<size_t>> groups;
  for (const auto& [id, transfer] : transfers) {
    loads.emplace(transfer.load.expression, id);
    if (!transfer.source || !transfer.read || !transfer.last_read) continue;
    const auto* load = analysis.OperationAt(transfer.load);
    const auto* read = analysis.OperationAt(*transfer.read);
    if (!load || !read || load->loop_stack.empty() || load->branch_path != read->branch_path ||
        !analysis.HasStructuralExecution(*load) || !analysis.HasStructuralExecution(*read))
      continue;
    const auto loop = load->loop_stack.back();
    const auto& facts = analysis.Loops().at(loop);
    if (facts.trip_count.value_or(0) < 2 || facts.has_all_pipe_fence) continue;
    for (const auto& [pipeline, stage] : transfer.stages) {
      auto& stream = streams[{loop, pipeline, transfer.source}];
      auto [it, unique] = stream.try_emplace(stage, id);
      if (!unique) it->second.reset();
    }
  }
  for (const auto& [key, stages] : streams) {
    auto previous = stages.end();
    for (auto it = stages.begin(); it != stages.end(); ++it) {
      auto prior = previous;
      previous = it;
      if (prior == stages.end() || !prior->second || !it->second ||
          static_cast<int64_t>(prior->first) + 1 != it->first)
        continue;
      const auto a = *prior->second, b = *it->second;
      const auto& first = transfers.at(a);
      const auto& next = transfers.at(b);
      if (plan.intervals[a].size != plan.intervals[b].size ||
          !HasMatIssueOpportunity(plan, analysis, a, b, *first.read))
        continue;
      const auto last = first.last_consumer, consumer = next.first_consumer;
      if (last == consumer || plan.intervals[last].memory_space != plan.intervals[consumer].memory_space)
        continue;
      result.concurrent_transfers.push_back({a, b, last, consumer});
      auto& members = groups[std::get<0>(key)];
      members.insert(a);
      members.insert(b);
    }
  }
  // Source identity indexes the streams but must never decide search order.
  auto& pairs = result.concurrent_transfers;
  const auto ids = [](const auto& pair) { return std::tie(pair.first, pair.second); };
  std::sort(pairs.begin(), pairs.end(), [&](const auto& a, const auto& b) { return ids(a) < ids(b); });
  pairs.erase(
      std::unique(pairs.begin(), pairs.end(), [&](const auto& a, const auto& b) { return ids(a) == ids(b); }),
      pairs.end());

  // A shorter final visit may be peeled into the enclosing region.
  // Price the first continuing DMA against still-outstanding MTE1 reads.
  // The lexical successor index excludes a different intervening load.
  for (const auto& [loop, members] : groups) {
    size_t end = 0;
    for (auto id : members) end = std::max(end, transfers.at(id).last_read->expression);
    const auto successor = loads.upper_bound(end);
    if (successor == loads.end()) continue;
    const auto to = successor->second;
    const auto& refill = transfers.at(to);
    const auto* incoming = analysis.OperationAt(refill.load);
    if (!incoming || !refill.source || !refill.read) continue;
    const auto continues = [&](size_t id) {
      const auto& source = transfers.at(id);
      const auto* op = analysis.OperationAt(source.load);
      return source.source == refill.source && op->loop_stack.back() == loop &&
             op->loop_stack.size() == incoming->loop_stack.size() + 1 &&
             std::equal(incoming->loop_stack.begin(), incoming->loop_stack.end(), op->loop_stack.begin()) &&
             op->branch_path == incoming->branch_path;
    };
    if (!std::any_of(members.begin(), members.end(), continues)) continue;
    for (auto id : members) {
      if (HasStrictForwardGap(plan, id, to) &&
          HasVisitEvidence(
              FindVisit(analysis, *transfers.at(id).last_read, refill.load, IterationRelation::Forward)))
        result.drain_refills.emplace_back(id, to);
    }
  }
}

void RecognizeMatTransfers(const FunctionPtr& func, CallerGmDisjointness& caller, const AllocationPlan& plan,
                           const AccessAnalysis& analysis, ReusePenaltyPolicy& policy,
                           std::vector<PairKey>& stream_pairs, ReuseRecognitionWork* work) {
  // Admit direct refills as they are discovered, with forward probes first.
  // Leave inferred stream pairs to the coordinator after deferred windows.
  RecognizeMatRefills({caller, func}, plan, analysis, policy, work);
  RecognizeCarriedMatRefills(func, caller, plan, analysis, policy, stream_pairs, work);
}

}  // namespace pypto::ir::dsa_adapter::reuse_access
