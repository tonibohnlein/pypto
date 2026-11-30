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
// Refine adjacent conservative services using the access sites and slot
// coordinates of the original placed function. Physical ID allocation is
// independently qualified from the emitted token protocol in LowerSync.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/ir/op_registry.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/finite_sync_analysis.h"
#include "src/ir/transforms/utils/conservative_sync_dataflow.h"
#include "src/ir/transforms/utils/rotating_prefix_sync.h"
#include "src/ir/transforms/utils/rotating_prefix_syntax.h"
#include "src/ir/transforms/utils/sync_footprint_resolver.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"
#include "src/ir/transforms/utils/sync_token_names.h"

namespace pypto::ir::sync {
namespace {
using rotating_prefix::kMaxFixedReaderPhases;
using rotating_prefix::kRecord;
using rotating_prefix::kWait;
using rotating_prefix::NextVisit;
using rotating_prefix::ReaderPhaseGuard;
using rotating_prefix::Statements;
using rotating_prefix::SyncCall;
using rotating_prefix::SyncPipe;
using rotating_prefix::UnitSequentialLoop;

// Event storage grows with the number of distinct completion frontiers,
// irrespective of trip count. Admission also checks the actual target bank.
constexpr size_t kMaxStreams = 4;
constexpr size_t kMaxSitesForCapture = 1024;
constexpr size_t kMaxReadersPerPhase = 8;

std::optional<size_t> AdjacentPair(const std::vector<StmtPtr>& body, PipeType source, PipeType destination) {
  std::optional<size_t> pair;
  for (size_t i = 1; i < body.size(); ++i) {
    const auto record = SyncCall(body[i - 1], kRecord);
    const auto wait = SyncCall(body[i], kWait);
    if (record && wait && wait->args_.size() == 1 &&
        wait->args_.front() == As<AssignStmt>(body[i - 1])->var_ && SyncPipe(record, "pipe") == source &&
        SyncPipe(wait, "dst_pipe") == destination) {
      if (pair) {
        return std::nullopt;
      }
      pair = i - 1;
    }
  }
  return pair;
}

using Sites = std::vector<const ConservativeSyncSite*>;

struct TailIssues {
  size_t min = 0;
  size_t max = 0;
  void Append(TailIssues nested) {
    min += nested.min;
    max += nested.max;
  }
};

// Each static reader can have a different occurrence rank on alternative
// paths. Phase-latch release accepts a shared rank only where it is proved.
using ReaderPositions = std::map<const ConservativeSyncSite*, TailIssues>;

struct Operand {
  ResolvedOperandFootprint footprint;
  const SyncResolvedView* view;
  const SyncCanonicalRoot* root;
};

bool OverlapRoots(const SyncCanonicalRoot& a, const SyncCanonicalRoot& b) {
  return a.space == b.space && __int128(a.address) < __int128(b.address) + b.bytes &&
         __int128(b.address) < __int128(a.address) + a.bytes;
}

bool HasOnlyGroupServices(const ConservativeSyncSite& site, PipeType destination) {
  if (site.post_destination || site.precise_capture || site.guarded_capture || site.loop_entry ||
      !site.guarded_services.empty()) {
    return false;
  }
  return std::all_of(site.source_pipes.begin(), site.source_pipes.end(),
                     [&](PipeType pipe) { return pipe == site.pipe || pipe == destination; });
}

bool HasService(const ConservativeSyncSite& site, PipeType source) {
  const auto entry = site.loop_entry;
  const bool phase_only =
      entry && (std::binary_search(entry->entry_only.begin(), entry->entry_only.end(), source) ||
                std::binary_search(entry->backedge_only.begin(), entry->backedge_only.end(), source));
  return !phase_only && !site.precise_capture && !site.guarded_capture &&
         std::binary_search(site.source_pipes.begin(), site.source_pipes.end(), source) &&
         std::none_of(site.guarded_services.begin(), site.guarded_services.end(),
                      [&](const auto& service) { return service.source == source; });
}

class Candidate : public IRVisitor {
 public:
  Candidate(const std::vector<ConservativeSyncSite>& sites, const SyncFootprintResolver& resolver)
      : sites_(sites), resolver_(resolver) {
    for (const auto& site : sites) {
      indexed_.emplace(site.cut.get(), &site);
    }
  }

  std::optional<RotatingPrefixCapturePlan> plan;

 protected:
  void VisitExpr(const ExprPtr&) override {}
  void VisitStmt_(const SeqStmtsPtr& sequence) override {
    const auto& statements = sequence->stmts_;
    for (size_t i = 0; i < statements.size() && !plan; ++i) {
      const auto loop = As<ForStmt>(statements[i]);
      if (loop) {
        plan = Match(loop, statements, i);
      }
      if (!plan) {
        VisitStmt(statements[i]);
      }
    }
  }

 private:
  const ConservativeSyncSite* Site(const StmtPtr& statement) const {
    const auto found = indexed_.find(statement.get());
    return found == indexed_.end() ? nullptr : found->second;
  }

  bool Metadata(const StmtPtr& statement) const {
    // The conservative importer has already qualified non-payload
    // assignments, scalar expressions and metadata. Any other container is
    // an independent control path and is not transparent to this proof.
    return !Site(statement) &&
           (As<AssignStmt>(statement) || As<EvalStmt>(statement) || As<YieldStmt>(statement));
  }

  std::optional<TailIssues> GatherTail(const StmtPtr& statement, Sites& tail, ReaderPositions& positions,
                                       TailIssues preceding) const {
    if (const auto site = Site(statement)) {
      tail.push_back(site);
      positions.emplace(site, preceding);
      return TailIssues{1, 1};
    }
    if (const auto branch = As<IfStmt>(statement)) {
      if (!branch->return_vars_.empty()) {
        return std::nullopt;
      }
      const auto yes = GatherTail(branch->then_body_, tail, positions, preceding);
      const auto no = branch->else_body_ ? GatherTail(*branch->else_body_, tail, positions, preceding)
                                         : std::optional<TailIssues>(TailIssues{});
      return yes && no ? std::optional<TailIssues>(
                             TailIssues{std::min(yes->min, no->min), std::max(yes->max, no->max)})
                       : std::nullopt;
    }
    if (const auto seq = As<SeqStmts>(statement)) {
      TailIssues issues;
      for (const auto& child : seq->stmts_) {
        const auto nested = GatherTail(child, tail, positions, preceding);
        if (!nested) {
          return std::nullopt;
        }
        issues.Append(*nested);
        preceding.Append(*nested);
      }
      return issues;
    }
    return Metadata(statement) ? std::optional<TailIssues>(TailIssues{}) : std::nullopt;
  }

  std::optional<std::vector<Operand>> Resolve(const ConservativeSyncSite& site) const {
    if (!site.buffer_operation) {
      return std::nullopt;
    }
    const auto& implementation = site.buffer_operation->Implementation();
    if (!implementation.Claims().empty() || !implementation.ImplicitEffects().empty()) {
      return std::nullopt;
    }
    std::vector<Operand> result;
    const auto& effects = site.buffer_operation->ArgumentEffects();
    for (size_t i = 0; i < effects.size(); ++i) {
      if (effects[i].data == BufferAccess::None) {
        continue;
      }
      const auto& argument = site.operation->args_[i];
      const auto type = As<BufferType>(argument->GetType());
      const auto space = type ? type->memory_space_ : MemorySpace::DDR;
      const auto view = resolver_.ViewOf(argument);
      const auto root = view ? resolver_.Root(view->root_id) : nullptr;
      auto access = resolver_.ResolveOperand(site.cut.get(), site.operation, i, effects[i].data, space,
                                             /*disjoint_gm=*/true);
      if (space != MemorySpace::DDR && (!root || !root->placed || !access.byte_hull)) {
        return std::nullopt;
      }
      result.push_back({std::move(access), view, root});
    }
    return result;
  }

  std::optional<Operand> StreamWrite(const ConservativeSyncSite& site) const {
    const auto effects = Resolve(site);
    if (!effects) {
      return std::nullopt;
    }
    std::optional<Operand> write;
    for (const auto& effect : *effects) {
      if (effect.footprint.space == MemorySpace::DDR && !effect.footprint.write) {
        continue;
      }
      if (write || !effect.footprint.writes_full_view || effect.footprint.read || !effect.root ||
          effect.view->kind != SyncViewKind::Slot || effect.root->touched_by_set_validshape) {
        return std::nullopt;
      }
      write = effect;
    }
    return write;
  }

  struct LoadPair {
    size_t seed_position, next_position;
    Operand seed, next;
  };

  std::optional<std::vector<LoadPair>> Correspondence(const Sites& seeds, const Sites& upcoming) const {
    std::map<size_t, std::pair<size_t, Operand>> seed_by_root;
    for (size_t i = 0; i < seeds.size(); ++i) {
      const auto seed = StreamWrite(*seeds[i]);
      if (!seed || !seed_by_root.emplace(seed->root->id, std::make_pair(i, *seed)).second) {
        return std::nullopt;
      }
    }
    std::vector<LoadPair> matches;
    for (size_t i = 0; i < upcoming.size(); ++i) {
      const auto next = StreamWrite(*upcoming[i]);
      if (!next) {
        return std::nullopt;
      }
      const auto seed = seed_by_root.find(next->root->id);
      if (seed == seed_by_root.end() || seed->second.first != i) {
        return std::nullopt;
      }
      for (const auto& earlier : matches) {
        if (OverlapRoots(*earlier.next.root, *next->root)) {
          return std::nullopt;
        }
      }
      matches.push_back({seed->second.first, i, seed->second.second, *next});
      seed_by_root.erase(seed);
    }
    return matches;
  }

  static bool AdvancesProducerSlot(const LoadPair& producer, const ForStmtPtr& loop) {
    const auto& next = producer.next.footprint.slot_fiber;
    const auto& initial = producer.seed.view->slot_selector;
    return initial && initial->is_const() && next.frame == loop.get() &&
           next.kind == IterationFiber::Kind::ModularSlot && next.coeff == 1 && next.modulus >= 2 &&
           next.modulus == producer.seed.root->slot_count && initial->lo >= 0 && initial->lo < next.modulus &&
           next.offset == (initial->lo + 1) % next.modulus;
  }

  static bool MatchesVisit(const Operand& use, const LoadPair& producer, const ForStmtPtr& loop) {
    const auto& current = use.footprint.slot_fiber;
    const auto& next = producer.next.footprint.slot_fiber;
    return use.footprint.read && !use.footprint.write && use.root == producer.seed.root &&
           AdvancesProducerSlot(producer, loop) && current.HasComparableCoordinates(next) &&
           current.offset == producer.seed.view->slot_selector->lo;
  }

  std::optional<RotatingPrefixCapturePlan> CertifyUses(const ForStmtPtr& loop, const ForStmtPtr& read_loop,
                                                       const IfStmtPtr& next_guard, const Sites& seed,
                                                       const Sites& next, const Sites& uses,
                                                       const Sites& tail, const std::vector<LoadPair>& loads,
                                                       const ReaderPositions& reader_positions,
                                                       TailIssues tail_issues, bool source_at_entry) const {
    RotatingPrefixCapturePlan result{loop, read_loop,       next_guard, {}, std::nullopt,
                                     0,    source_at_entry, {},         {}, nullptr};
    const auto source = next.front()->pipe;
    const auto destination = uses.front()->pipe;
    std::optional<size_t> acquired;
    for (const auto* use : uses) {
      const auto operands = Resolve(*use);
      if (!operands) {
        return std::nullopt;
      }
      std::optional<size_t> needed;
      for (const auto& operand : *operands) {
        if (!operand.root) {
          // A destination issue observing external storage may alias the
          // source reads. Keep its old prefix unless local placement proves
          // the displacement independently of GM argument assumptions.
          return std::nullopt;
        }
        for (size_t i = 0; i < loads.size(); ++i) {
          if (!OverlapRoots(*operand.root, *loads[i].next.root)) {
            continue;
          }
          if (!MatchesVisit(operand, loads[i], loop)) {
            return std::nullopt;
          }
          needed = needed ? std::max(*needed, i) : i;
        }
      }
      if (!needed) {
        continue;
      }
      if (acquired && *acquired >= *needed) {
        continue;
      }
      const auto& producer = loads[*needed];
      result.streams.push_back({source, destination, seed[producer.seed_position]->cut,
                                next[producer.next_position]->cut, use->cut});
      acquired = needed;
    }

    // Both reaching publication orders must be completely acquired before
    // the loop exits; the last visit executes no prefetch. No other issue in
    // this frame may require a displaced younger producer.
    if (!acquired || *acquired != loads.size() - 1) {
      return std::nullopt;
    }
    if (result.streams.size() > kMaxStreams || !TailIndependent(tail, loads, source, destination)) {
      return std::nullopt;
    }
    if (source == PipeType::MTE2 && destination == PipeType::MTE1 && HasService(*next.front(), source) &&
        std::all_of(loads.begin(), loads.end(),
                    [&](const LoadPair& producer) {
                      // A stream with no in-loop reader still has a WAW obligation.
                      // Its next slot must be checked independently of MatchesVisit.
                      return AdvancesProducerSlot(producer, loop);
                    }) &&
        std::all_of(sites_.begin(), sites_.end(), [&](const ConservativeSyncSite& site) {
          return site.pipe != source || std::find(seed.begin(), seed.end(), &site) != seed.end() ||
                 std::find(next.begin(), next.end(), &site) != next.end();
        })) {
      // The pending current loads write different slots from the next loads.
      // Every older load in a reused slot reached a consumer in an earlier
      // visit. The retained destination->source service before the next
      // loads carries those acquisitions back to the source. The matched
      // streams are the entire source pipe, with GM reads and disjoint roots.
      result.redundant_next_load_barrier_cut = next.front()->cut;
    }
    SelectSlotWrap(uses, tail, source, reader_positions, tail_issues, result);
    return result;
  }

  bool TailIndependent(const Sites& tail, const std::vector<LoadPair>& loads, PipeType source,
                       PipeType destination) const {
    for (const auto* site : tail) {
      if (site->pipe == source || site->pipe == destination) {
        return false;
      }
      const auto effects = Resolve(*site);
      if (!effects) {
        return false;
      }
      for (const auto& access : *effects) {
        if (!access.root) {
          return false;
        }
        for (const auto& load : loads) {
          if (OverlapRoots(*access.root, *load.next.root)) {
            return false;
          }
        }
      }
    }
    return true;
  }

  static bool SharesNativeAccumulator(const Sites& tail, const std::vector<std::vector<Operand>>& effects) {
    const MatrixBoxFootprint* binding = nullptr;
    for (size_t i = 0; i < tail.size(); ++i) {
      if (tail[i]->pipe != PipeType::M ||
          !tail[i]->buffer_operation->Implementation().AccumulatorSizeEligible()) {
        return false;
      }
      const MatrixBoxFootprint* accumulator = nullptr;
      for (const auto& operand : effects[i]) {
        if (operand.footprint.space != MemorySpace::Acc) continue;
        const auto& box = operand.footprint.matrix_box;
        if (accumulator || !box || !box->exact || operand.root->slot_count != 1 ||
            operand.root->touched_by_set_validshape || operand.view->kind != SyncViewKind::PlacedLocal ||
            !operand.footprint.write) {
          return false;
        }
        accumulator = &*box;
      }
      if (!accumulator || (binding && !binding->SameGeometry(*accumulator))) return false;
      binding = accumulator;
    }
    return binding != nullptr;
  }

  std::optional<RotatingPrefixCapturePlan> Match(const ForStmtPtr& loop, const std::vector<StmtPtr>& outer,
                                                 size_t position) const {
    if (!UnitSequentialLoop(loop) || !loop->iter_args_.empty()) {
      return std::nullopt;
    }
    ForStmtPtr inner;
    IfStmtPtr carry;
    const auto statements = Statements(loop->body_);
    for (const auto& statement : statements) {
      const auto branch = As<IfStmt>(statement);
      const auto child = As<ForStmt>(statement);
      if (branch && !inner && !carry && NextVisit(branch, loop, statements)) {
        carry = branch;
      } else if (child && carry && !inner) {
        inner = child;
      } else if (!Metadata(statement)) {
        return std::nullopt;
      }
    }
    if (!inner || !carry || carry->else_body_ || !UnitSequentialLoop(inner) || !carry->return_vars_.empty() ||
        !inner->iter_args_.empty()) {
      return std::nullopt;
    }
    Sites next;
    for (const auto& statement : Statements(carry->then_body_)) {
      if (const auto site = Site(statement)) {
        next.push_back(site);
      } else if (!Metadata(statement)) {
        return std::nullopt;
      }
    }
    if (next.empty() || next.size() > kMaxStreams) {
      return std::nullopt;
    }
    const auto source = next.front()->pipe;
    if (std::any_of(next.begin(), next.end(), [source](const auto* site) { return site->pipe != source; })) {
      return std::nullopt;
    }
    Sites seed;
    for (size_t i = position; i > 0 && seed.size() < next.size(); --i) {
      const auto& statement = outer[i - 1];
      if (const auto site = Site(statement); site && site->pipe == source) {
        seed.push_back(site);
      } else if (!Metadata(statement)) {
        return std::nullopt;
      }
    }
    if (seed.size() != next.size()) {
      return std::nullopt;
    }
    std::reverse(seed.begin(), seed.end());

    Sites uses, tail;
    ReaderPositions reader_positions;
    TailIssues tail_issues;
    bool in_tail = false;
    for (const auto& statement : Statements(inner->body_)) {
      const auto site = Site(statement);
      if (!in_tail && site && (uses.empty() || site->pipe == uses.front()->pipe)) {
        uses.push_back(site);
      } else if (!in_tail && Metadata(statement)) {
        continue;
      } else {
        in_tail = true;
        const auto issues = GatherTail(statement, tail, reader_positions, tail_issues);
        if (!issues) {
          return std::nullopt;
        }
        tail_issues.Append(*issues);
      }
    }
    if (uses.empty() || uses.front()->pipe == source) {
      return std::nullopt;
    }
    const auto entry = uses.front()->loop_entry;
    const bool source_at_entry =
        entry && entry->loop == inner &&
        std::binary_search(entry->entry_only.begin(), entry->entry_only.end(), source);
    if (!source_at_entry && !HasService(*uses.front(), source)) {
      return std::nullopt;
    }
    const auto destination = uses.front()->pipe;
    if (!HasService(*seed.front(), destination) || !HasService(*next.front(), destination)) {
      return std::nullopt;
    }
    for (const auto& producers : {&seed, &next}) {
      if (std::any_of(producers->begin(), producers->end(),
                      [&](const auto* producer) { return !HasOnlyGroupServices(*producer, destination); })) {
        return std::nullopt;
      }
    }
    for (size_t i = 1; i < uses.size(); ++i) {
      if (std::binary_search(uses[i]->source_pipes.begin(), uses[i]->source_pipes.end(), source)) {
        return std::nullopt;
      }
    }
    const auto loads = Correspondence(seed, next);
    return loads ? CertifyUses(loop, inner, carry, seed, next, uses, tail, *loads, reader_positions,
                               tail_issues, source_at_entry)
                 : std::nullopt;
  }

  void SelectSlotWrap(const Sites& uses, const Sites& tail, PipeType source,
                      const ReaderPositions& reader_positions, TailIssues tail_issues,
                      RotatingPrefixCapturePlan& plan) const {
    if (tail.empty()) {
      return;
    }
    const auto reader = tail.front()->pipe;
    const auto destination = uses.front()->pipe;
    if (!HasService(*uses.front(), reader)) {
      return;
    }
    // All other destination issues must be reached through a new entry
    // wait. A same-pipe relay goes to the reader's own stream; the source
    // rearm protects only the rotating input roots proved above.
    for (const auto& site : sites_) {
      const bool inside = std::find(uses.begin(), uses.end(), &site) != uses.end();
      if (site.pipe == destination && !inside) {
        return;
      }
      const bool acquires_destination =
          std::binary_search(site.source_pipes.begin(), site.source_pipes.end(), destination);
      if (site.pipe != reader && site.pipe != source && acquires_destination) {
        return;
      }
    }
    std::vector<Operand> writes;
    std::vector<std::vector<Operand>> use_effects, tail_effects;
    int64_t wrap = As<ConstInt>(plan.uses->stop_)->value_;
    for (const auto* use : uses) {
      auto effects = Resolve(*use);
      if (!effects) {
        return;
      }
      for (const auto& access : *effects) {
        if (!access.footprint.write) {
          continue;
        }
        const auto& fiber = access.footprint.slot_fiber;
        if (!access.root || fiber.kind != IterationFiber::Kind::ModularSlot ||
            fiber.frame != plan.uses.get() || fiber.coeff != 1 || fiber.modulus != access.root->slot_count) {
          return;
        }
        wrap = std::min(wrap, fiber.modulus);
        writes.push_back(access);
      }
      use_effects.push_back(std::move(*effects));
    }
    if (writes.empty() || wrap < 2) {
      return;
    }
    for (size_t i = 0; i < writes.size(); ++i) {
      for (size_t j = i + 1; j < writes.size(); ++j) {
        if (OverlapRoots(*writes[i].root, *writes[j].root)) {
          return;
        }
      }
    }
    Sites local_completions;
    for (const auto* site : tail) {
      if (site->pipe != reader) {
        return;
      }
      const bool needs_local_completion =
          std::binary_search(site->required_source_pipes.begin(), site->required_source_pipes.end(), reader);
      if (needs_local_completion && !HasService(*site, reader)) {
        // The original reader->destination->reader path completed the
        // previous reader at this issue. Restore that completion directly
        // at this cut, after the storage-independent fill has issued.
        if (reader_positions.at(site).max != 0 || !HasService(*site, destination)) {
          return;
        }
        local_completions.push_back(site);
      }
      auto effects = Resolve(*site);
      if (!effects) {
        return;
      }
      for (const auto& access : *effects) {
        if (!access.root) {
          return;
        }
        for (const auto& write : writes) {
          if (!OverlapRoots(*access.root, *write.root)) {
            continue;
          }
          const auto& a = access.footprint.slot_fiber;
          const auto& w = write.footprint.slot_fiber;
          if (access.root != write.root || !access.footprint.read || access.footprint.write ||
              !a.HasComparableCoordinates(w) || a.offset != w.offset) {
            return;
          }
        }
      }
      tail_effects.push_back(std::move(*effects));
    }
    // Any relayed reader completion needed by a source-pipe issue must
    // reach it independently of the omitted intermediate destination wait.
    for (const auto& site : sites_) {
      if (site.pipe != source) {
        continue;
      }
      if (std::binary_search(site.required_source_pipes.begin(), site.required_source_pipes.end(), reader)) {
        return;
      }
    }
    plan.wrap_reader = reader;
    plan.first_wrap = wrap;
    const bool native_continuation =
        source == PipeType::MTE2 && destination == PipeType::MTE1 && tail_issues.min != 0 &&
        SharesNativeAccumulator(tail, tail_effects) &&
        std::all_of(use_effects.begin(), use_effects.end(), [](const auto& operands) {
          return std::none_of(operands.begin(), operands.end(), [](const auto& operand) {
            return operand.footprint.space == MemorySpace::Acc;
          });
        });
    for (const auto* site : local_completions) {
      // A later fragment has an intervening native matrix issue on every
      // path. The matched source loads and operand extracts cannot touch
      // Acc. Only a continuation on that identical binding is protected.
      if (!native_continuation || !IsOp(site->operation, "buffer.matmul_acc")) {
        plan.local_completion_cuts.push_back(site->cut);
      }
    }
    if (tail_issues.min == tail_issues.max && tail_issues.max > 0 && tail_issues.max <= kMaxReadersPerPhase) {
      SelectReaderReleases(uses, tail, writes, use_effects, tail_effects, reader_positions, tail_issues.max,
                           plan);
    }
  }

  void SelectReaderReleases(const Sites& uses, const Sites& tail, const std::vector<Operand>& writes,
                            const std::vector<std::vector<Operand>>& use_effects,
                            const std::vector<std::vector<Operand>>& tail_effects,
                            const ReaderPositions& reader_positions, size_t readers_per_phase,
                            RotatingPrefixCapturePlan& plan) const {
    const auto phases = LiteralIndexLoop::From(plan.uses.get(), kMaxFixedReaderPhases);
    const auto visits = LiteralIndexLoop::From(plan.visits.get(), std::numeric_limits<int64_t>::max());
    if (!phases || !visits || visits->count < 2) {
      return;
    }

    // Use one finite storage class per physical slot. SelectSlotWrap proves
    // that competing roots are disjoint and that each reader uses the same
    // physical slot partition as the writer. Only full writes can replace
    // all earlier accesses to the class.
    std::set<const SyncCanonicalRoot*> write_roots;
    for (const auto& write : writes) {
      if (!write.footprint.writes_full_view || write.footprint.read ||
          write.view->kind != SyncViewKind::Slot) {
        return;
      }
      write_roots.insert(write.root);
    }
    FiniteSyncInput input;
    std::map<std::pair<size_t, int64_t>, Cell> cells;
    const auto cell = [&](const Operand& operand, int64_t phase) {
      const auto& fiber = operand.footprint.slot_fiber;
      const auto offset = (__int128(fiber.coeff) * phase + fiber.offset) % fiber.modulus;
      const auto slot = static_cast<int64_t>(offset < 0 ? offset + fiber.modulus : offset);
      const auto [at, inserted] = cells.try_emplace({operand.root->id, slot}, cells.size());
      if (inserted) {
        input.covered_cells.push_back(at->second);
      }
      return at->second;
    };
    std::vector<std::vector<Operand>> write_operands;
    for (auto operands : use_effects) {
      for (const auto& operand : operands) {
        if (operand.footprint.read && operand.root &&
            std::any_of(writes.begin(), writes.end(),
                        [&](const auto& writer) { return OverlapRoots(*writer.root, *operand.root); })) {
          return;
        }
      }
      operands.erase(std::remove_if(operands.begin(), operands.end(),
                                    [](const auto& operand) { return !operand.footprint.write; }),
                     operands.end());
      write_operands.push_back(std::move(operands));
    }

    // The first reader on every path acquires this phase's writes.
    // Include every alternative reader footprint at its matching issue
    // ordinal. Joining alternatives can only add accesses to the proof.
    std::vector<std::vector<Operand>> readers(readers_per_phase);
    for (size_t i = 0; i < tail.size(); ++i) {
      const auto* site = tail[i];
      const auto position = reader_positions.at(site);
      if (position.min != position.max || position.min >= readers.size()) {
        return;
      }
      std::set<const SyncCanonicalRoot*> read_roots;
      auto& at = readers[position.min];
      for (const auto& operand : tail_effects[i]) {
        if (write_roots.count(operand.root)) {
          at.push_back(operand);
          read_roots.insert(operand.root);
        }
      }
      if (position.min == 0 && (read_roots != write_roots || !HasService(*site, uses.front()->pipe))) {
        return;
      }
    }

    // Expand only the previous/current enclosing visits and the literal
    // fragment phases inside each. The resulting reader occurrences track
    // physical slots in order; the runtime loops and payloads stay intact.
    const auto width = uses.size() + readers_per_phase;
    const auto group = static_cast<size_t>(phases->count) * width;
    for (size_t i = 0; i < 2 * group; ++i) {
      const auto phase = static_cast<int64_t>((i % group) / width);
      const auto cut = i % width;
      const bool read = cut >= uses.size();
      FiniteOccurrence occurrence{read ? *plan.wrap_reader : uses[cut]->pipe, true, {}, {}};
      for (const auto& operand : read ? readers[cut - uses.size()] : write_operands[cut]) {
        (read ? occurrence.reads : occurrence.writes).push_back(cell(operand, phase));
      }
      input.occurrences.push_back(std::move(occurrence));
    }
    const auto finite = AnalyzeFiniteSync(input);
    std::vector<std::optional<size_t>> last_reader(group);
    for (const auto& [reader, overwrite] : finite.generators) {
      if (overwrite >= group && reader % width >= uses.size()) {
        auto& last = last_reader[overwrite - group];
        last = last ? std::max(*last, reader) : reader;
      }
    }
    std::vector<FixedTripReaderRelease> releases;
    std::set<int64_t> distinct_producers;
    std::optional<size_t> acquired;
    bool advances = false;
    for (size_t at = 0; at < group; ++at) {
      const auto reader = last_reader[at];
      if (!reader || (acquired && *reader <= *acquired)) {
        continue;
      }
      // The current transport publishes at the phase latch. A required
      // earlier reader in the same phase needs a distinct producer cut.
      if (*reader % width != width - 1) {
        return;
      }
      const auto reader_phase = static_cast<int64_t>((*reader % group) / width);
      const auto overwrite_phase = static_cast<int64_t>(at / width);
      if (!distinct_producers.insert(reader_phase).second) {
        // One static publication can be consumed once per visit.
        return;
      }
      releases.push_back({reader_phase, overwrite_phase, *reader < group, uses[at % width]->cut});
      acquired = reader;
      advances |= *reader / width + 1 < (group + at) / width;
    }
    if (advances) {
      plan.reader_releases = std::move(releases);
    }
  }

  const std::vector<ConservativeSyncSite>& sites_;
  const SyncFootprintResolver& resolver_;
  std::unordered_map<const Stmt*, const ConservativeSyncSite*> indexed_;
};

class FindUseFrame : public IRVisitor {
 public:
  explicit FindUseFrame(const VarPtr& iv) : iv_(iv) {}
  ForStmtPtr result;

 protected:
  void VisitExpr(const ExprPtr&) override {}
  void VisitStmt_(const ForStmtPtr& frame) override {
    if (frame->loop_var_ == iv_) {
      result = frame;
      return;
    }
    IRVisitor::VisitStmt_(frame);
  }

 private:
  VarPtr iv_;
};

class BindCapturedPrefixes : public SyncStatementMutator {
 public:
  BindCapturedPrefixes(const FunctionPtr& owner, const RotatingPrefixCapturePlan& plan,
                       const ForStmtPtr& loop, const ForStmtPtr& inner, const IfStmtPtr& next_guard,
                       std::vector<StmtPtr> old_source, std::vector<StmtPtr> old_reader,
                       std::vector<StmtPtr> redundant_barrier, bool enable_reader_releases)
      : plan_(plan),
        logical_loop_(loop),
        logical_inner_(inner),
        logical_next_guard_(next_guard),
        old_source_(std::move(old_source)),
        old_reader_(std::move(old_reader)),
        redundant_barrier_(std::move(redundant_barrier)),
        precise_releases_(enable_reader_releases && !old_reader_.empty() && !plan.reader_releases.empty()),
        names_(owner) {
    for (const auto& stream : plan.streams) {
      const auto& span = stream.consumer->span_;
      auto seed = Bind(stream.initial_producer, stream.source);
      auto upcoming = Bind(stream.next_producer, stream.source);
      auto carried = std::make_shared<IterArg>(names_.Next("sync_capture_"), seed->GetType(), seed, span);
      arguments_.push_back(carried);
      results_.push_back(NewToken(stream.source, span));
      selected_.push_back(NewToken(stream.source, span));
      next_tokens_.push_back(upcoming);
      const auto completed = NewToken(stream.source, span);
      last_tokens_.push_back(completed);
      last_body_.push_back(Define(completed, stream.source, "sync.completed"));
      const auto wait = std::make_shared<EvalStmt>(
          OpRegistry::GetInstance().Create("sync.wait", {carried},
                                           {{"dst_pipe", static_cast<int>(stream.destination)}}, span),
          span);
      const auto first = MakeEq(plan.uses->loop_var_, plan.uses->start_, span);
      const auto guard = std::make_shared<IfStmt>(first, wait, std::nullopt, std::vector<VarPtr>{}, span);
      before_.emplace(stream.consumer.get(), guard);
    }
    if (precise_releases_) {
      BindReaderReleases();
    }
  }

  void RestoreLocalCompletion() {
    if (old_reader_.empty()) {
      return;
    }
    for (const auto& cut : plan_.local_completion_cuts) {
      const auto& span = cut->span_;
      const auto pipe = *plan_.wrap_reader;
      const auto token = NewToken(pipe, span);
      const auto wait =
          std::make_shared<EvalStmt>(OpRegistry::GetInstance().Create(
                                         "sync.wait", {token}, {{"dst_pipe", static_cast<int>(pipe)}}, span),
                                     span);
      const auto pair = SeqStmts::Flatten({Define(token, pipe, "sync.record"), wait}, span);
      const auto& frame = plan_.uses;
      const auto wrap = std::make_shared<ConstInt>(plan_.first_wrap, DataType::INDEX, span);
      // The earlier cross-pipe prefix no longer completes all preceding
      // reader issues. Preserve that originally relayed local completion.
      const auto earlier = precise_releases_
                               ? MakeOr(MakeNe(frame->loop_var_, frame->start_, span),
                                        MakeNe(plan_.visits->loop_var_, plan_.visits->start_, span), span)
                               : MakeAnd(MakeNe(frame->loop_var_, frame->start_, span),
                                         MakeLt(frame->loop_var_, wrap, span), span);
      before_.emplace(cut.get(),
                      std::make_shared<IfStmt>(earlier, pair, std::nullopt, std::vector<VarPtr>{}, span));
    }
  }

  StmtPtr VisitStmt(const StmtPtr& statement) override {
    const auto& span = statement->span_;
    if (statement == old_source_.front() || statement == old_source_.back()) {
      return SeqStmts::Flatten({}, span);
    }
    if (std::find(redundant_barrier_.begin(), redundant_barrier_.end(), statement) !=
        redundant_barrier_.end()) {
      return SeqStmts::Flatten({}, span);
    }
    if (!old_reader_.empty()) {
      if (statement == old_reader_.back()) {
        return SeqStmts::Flatten({}, span);
      }
      if (statement == old_reader_.front()) {
        return std::make_shared<IfStmt>(WrapGuard(span), SeqStmts::Flatten(old_reader_, span), std::nullopt,
                                        std::vector<VarPtr>{}, span);
      }
    }
    auto result = SyncStatementMutator::VisitStmt(statement);
    if (precise_releases_ && statement == logical_loop_) {
      return Prepend(outer_seeds_, result);
    }
    if (precise_releases_ && statement == logical_inner_) {
      return Prepend(inner_seeds_, result);
    }
    const auto after = after_.find(statement.get());
    if (after != after_.end()) {
      return SeqStmts::Flatten({result, after->second}, span);
    }
    const auto before = before_.find(statement.get());
    if (before != before_.end()) {
      result = SeqStmts::Flatten({before->second, result}, span);
    }
    if (const auto waits = release_waits_.find(statement.get()); waits != release_waits_.end()) {
      result = Prepend(waits->second, result);
    }
    return result;
  }

 protected:
  StmtPtr VisitStmt_(const ForStmtPtr& loop) override {
    if (loop == logical_inner_ && precise_releases_) {
      auto result = std::make_shared<ForStmt>(*loop);
      result->iter_args_ = inner_args_;
      result->return_vars_ = inner_results_;
      auto statements = Statements(VisitStmt(loop->body_));
      if (!statements.empty() && As<YieldStmt>(statements.back())) {
        statements.pop_back();
      }
      statements.insert(statements.end(), release_updates_.begin(), release_updates_.end());
      result->body_ = WithYield(SeqStmts::Flatten(std::move(statements), loop->span_), updates_, loop->span_);
      return result;
    }
    if (loop != logical_loop_) {
      return SyncStatementMutator::VisitStmt_(loop);
    }
    auto result = std::make_shared<ForStmt>(*loop);
    result->iter_args_ = arguments_;
    result->return_vars_ = results_;
    auto next = selected_;
    next.insert(next.end(), cross_visit_results_.begin(), cross_visit_results_.end());
    result->body_ = WithYield(VisitStmt(loop->body_), next, loop->span_);
    return result;
  }

  StmtPtr VisitStmt_(const IfStmtPtr& branch) override {
    if (branch != logical_next_guard_) {
      return SyncStatementMutator::VisitStmt_(branch);
    }
    auto result = std::make_shared<IfStmt>(*branch);
    result->return_vars_ = selected_;
    result->then_body_ = WithYield(VisitStmt(branch->then_body_), next_tokens_, branch->span_);
    result->else_body_ = WithYield(SeqStmts::Flatten(last_body_, branch->span_), last_tokens_, branch->span_);
    return result;
  }

 private:
  ExprPtr WrapGuard(const Span& span) const {
    const auto& frame = plan_.uses;
    if (precise_releases_) {
      return MakeAnd(MakeEq(plan_.visits->loop_var_, plan_.visits->start_, span),
                     MakeEq(frame->loop_var_, frame->start_, span), span);
    }
    const auto wrap = std::make_shared<ConstInt>(plan_.first_wrap, DataType::INDEX, span);
    return MakeOr(MakeEq(frame->loop_var_, frame->start_, span), MakeGe(frame->loop_var_, wrap, span), span);
  }

  StmtPtr Prepend(std::vector<StmtPtr> prefix, const StmtPtr& body) const {
    prefix.push_back(body);
    return SeqStmts::Flatten(std::move(prefix), body->span_);
  }

  void BindReaderReleases() {
    const auto source = *plan_.wrap_reader;
    const auto destination = plan_.streams.front().destination;
    for (const auto& release : plan_.reader_releases) {
      const auto& span = release.overwrite->span_;
      const auto entry = NewToken(source, span);
      const auto result = NewToken(source, span);
      VarPtr incoming = entry;
      if (release.crosses_visit) {
        outer_seeds_.push_back(Define(entry, source, "sync.completed"));
        incoming = std::make_shared<IterArg>(names_.Next("sync_capture_"), entry->GetType(), entry, span);
        arguments_.push_back(As<IterArg>(incoming));
        results_.push_back(NewToken(source, span));
        cross_visit_results_.push_back(result);
      } else {
        inner_seeds_.push_back(Define(entry, source, "sync.completed"));
      }
      const auto carry =
          std::make_shared<IterArg>(names_.Next("sync_capture_"), entry->GetType(), incoming, span);
      inner_args_.push_back(carry);
      inner_results_.push_back(result);
      const auto wait = std::make_shared<EvalStmt>(
          OpRegistry::GetInstance().Create("sync.wait", {carry},
                                           {{"dst_pipe", static_cast<int>(destination)}}, span),
          span);
      const auto consumes = ReaderPhaseGuard(plan_.visits, plan_.uses, release.overwrite_phase,
                                             release.crosses_visit, /*publish=*/false, span);
      release_waits_[release.overwrite.get()].push_back(
          std::make_shared<IfStmt>(consumes, wait, std::nullopt, std::vector<VarPtr>{}, span));

      const auto record = NewToken(source, span);
      const auto selected = NewToken(source, span);
      const auto publishes = ReaderPhaseGuard(plan_.visits, plan_.uses, release.reader_phase,
                                              release.crosses_visit, /*publish=*/true, span);
      auto ready = WithYield(Define(record, source, "sync.record"), {record}, span);
      auto saved = std::make_shared<YieldStmt>(std::vector<ExprPtr>{carry}, span);
      release_updates_.push_back(
          std::make_shared<IfStmt>(publishes, ready, saved, std::vector<VarPtr>{selected}, span));
      updates_.push_back(selected);
    }
  }

  StmtPtr WithYield(const StmtPtr& body, const std::vector<VarPtr>& values, const Span& span) const {
    auto statements = Statements(body);
    if (!statements.empty() && As<YieldStmt>(statements.back())) {
      statements.pop_back();
    }
    statements.push_back(
        std::make_shared<YieldStmt>(std::vector<ExprPtr>(values.begin(), values.end()), span));
    return SeqStmts::Flatten(std::move(statements), span);
  }

  VarPtr NewToken(PipeType pipe, const Span& span) {
    return std::make_shared<Var>(names_.Next("sync_capture_"), std::make_shared<SyncTokenType>(pipe), span);
  }

  StmtPtr Define(const VarPtr& token, PipeType pipe, const char* name) const {
    const auto value =
        OpRegistry::GetInstance().Create(name, {}, {{"pipe", static_cast<int>(pipe)}}, token->span_);
    return std::make_shared<AssignStmt>(token, value, token->span_);
  }

  VarPtr Bind(const StmtPtr& site, PipeType pipe) {
    const auto token = NewToken(pipe, site->span_);
    after_.emplace(site.get(), Define(token, pipe, "sync.record"));
    return token;
  }

  const RotatingPrefixCapturePlan& plan_;
  ForStmtPtr logical_loop_;
  ForStmtPtr logical_inner_;
  IfStmtPtr logical_next_guard_;
  std::vector<StmtPtr> old_source_, old_reader_, redundant_barrier_;
  bool precise_releases_;
  SyncTokenNames names_;
  std::vector<IterArgPtr> arguments_;
  std::vector<VarPtr> results_, selected_, next_tokens_, last_tokens_;
  std::vector<StmtPtr> last_body_;
  std::map<const Stmt*, StmtPtr> before_, after_;
  std::vector<IterArgPtr> inner_args_;
  std::vector<VarPtr> inner_results_, updates_, cross_visit_results_;
  std::vector<StmtPtr> outer_seeds_, inner_seeds_, release_updates_;
  std::map<const Stmt*, std::vector<StmtPtr>> release_waits_;
};

}  // namespace

std::optional<RotatingPrefixCapturePlan> PlanRotatingPrefixes(const FunctionPtr& owner,
                                                              const std::vector<ConservativeSyncSite>& sites,
                                                              const SyncFootprintResolver& resolver) {
  if (sites.size() > kMaxSitesForCapture) {
    return std::nullopt;
  }
  Candidate candidate(sites, resolver);
  candidate.VisitFunction(owner);
  return std::move(candidate.plan);
}

FunctionPtr CaptureRotatingPrefixes(const FunctionPtr& logical, const RotatingPrefixCapturePlan& plan,
                                    bool enable_reader_releases) {
  FindUseFrame source_loop(plan.visits->loop_var_);
  source_loop.VisitFunction(logical);
  if (!source_loop.result) {
    return logical;
  }
  const auto outer = Statements(source_loop.result->body_);
  FindUseFrame use_loop(plan.uses->loop_var_);
  use_loop.VisitStmt(source_loop.result->body_);
  if (!use_loop.result) {
    return logical;
  }
  IfStmtPtr next_guard;
  for (const auto& statement : outer) {
    const auto branch = As<IfStmt>(statement);
    if (branch && branch->condition_ == plan.next_guard->condition_) {
      if (next_guard) {
        return logical;
      }
      next_guard = branch;
    }
  }
  if (!next_guard) {
    return logical;
  }
  const auto body = Statements(use_loop.result->body_);
  const auto& stream = plan.streams.front();
  const auto& service_scope = plan.source_at_entry ? outer : body;
  const auto source = AdjacentPair(service_scope, stream.source, stream.destination);
  if (!source) {
    return logical;
  }
  std::vector<StmtPtr> reader_pair;
  if (plan.wrap_reader) {
    if (const auto reader = AdjacentPair(body, *plan.wrap_reader, stream.destination)) {
      reader_pair = {body[*reader], body[*reader + 1]};
    }
  }
  const std::vector<StmtPtr> source_pair{service_scope[*source], service_scope[*source + 1]};
  std::vector<StmtPtr> redundant_barrier;
  if (plan.redundant_next_load_barrier_cut) {
    const auto next = Statements(next_guard->then_body_);
    const auto barrier = AdjacentPair(next, stream.source, stream.source);
    const auto rearm = AdjacentPair(next, stream.destination, stream.source);
    if (barrier && rearm && *rearm < *barrier && *barrier + 2 < next.size() &&
        next[*barrier + 2] == plan.redundant_next_load_barrier_cut) {
      redundant_barrier = {next[*barrier], next[*barrier + 1]};
    }
  }
  auto result = std::make_shared<Function>(*logical);
  BindCapturedPrefixes bind(logical, plan, source_loop.result, use_loop.result, next_guard, source_pair,
                            std::move(reader_pair), std::move(redundant_barrier), enable_reader_releases);
  bind.RestoreLocalCompletion();
  result->body_ = bind.VisitStmt(logical->body_);
  return result;
}

}  // namespace pypto::ir::sync
