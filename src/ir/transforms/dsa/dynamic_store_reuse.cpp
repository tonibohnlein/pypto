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

#include "src/ir/transforms/dsa/dynamic_store_reuse.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/ir/transforms/dsa/caller_gm_disjointness.h"
#include "src/ir/transforms/dsa/reuse_access_analysis.h"
#include "src/ir/transforms/dsa/reuse_access_facts.h"
#include "src/ir/transforms/dsa/reuse_directional.h"
#include "src/ir/transforms/dsa/reuse_execution_paths.h"
#include "src/ir/transforms/dsa/reuse_footprint.h"
#include "src/ir/transforms/dsa/reuse_handoff.h"
#include "src/ir/transforms/dsa/reuse_penalty_policy.h"
#include "src/ir/transforms/dsa/reuse_witness.h"

namespace pypto::ir::dsa_adapter {
namespace {
using reuse_access::AccessKind;
using reuse_access::ByteSpan;
using reuse_access::FindFixedStoreVisit;
using reuse_access::FixedVecInputs;
using reuse_access::FixedVecValues;
using reuse_access::FootprintAnalysis;
using reuse_access::HandoffEvent;
using reuse_access::HasStrictForwardGap;
using reuse_access::HasVisitEvidence;
using reuse_access::IsExternalRoot;
using reuse_access::IterationRelation;
using reuse_access::Site;
const Var* Local(const ExprPtr& e) {
  auto t = e ? As<TileType>(e->GetType()) : nullptr;
  return t && t->memory_space_ == MemorySpace::Vec && t->memref_ ? GetDefinedMemRef(t)->base_.get() : nullptr;
}

using Dims = std::vector<int64_t>;
std::optional<Dims> Dimensions(const std::vector<ExprPtr>& exprs, const FixedVecValues& env) {
  Dims dims;
  if (exprs.empty() || exprs.size() > 2) return {};
  for (auto& e : exprs) {
    auto v = env.Evaluate(e);
    if (!v || *v < 0 || *v > (1 << 26)) return {};
    dims.push_back(*v);
  }
  return dims;
}

struct Rect {
  Dims shape;
  uint64_t bytes;
};
std::optional<Rect> FullRect(const ExprPtr& e, const FixedVecValues& env, bool vector_source = false) {
  const auto ref = reuse_access::SingleVecStorage(e);
  if (!ref) return {};
  const auto t = As<TileType>(e->GetType());
  const auto v = tile_view_semantics::GetEffectiveTileView(*t);
  if (!reuse_access::HasPlainVecLayout(t, vector_source) ||
      (v.start_offset && env.Evaluate(v.start_offset) != 0) || env.Evaluate(ref->byte_offset_) != 0) {
    return {};
  }
  auto shape = Dimensions(t->shape_, env), valid = Dimensions(GetValidShape(t), env);
  if (!shape || !valid || *shape != *valid || t->dtype_.GetBit() < 8 || t->dtype_.GetBit() % 8 ||
      t->dtype_.IsPackedFp4()) {
    return {};
  }
  uint64_t bytes = t->dtype_.GetBit() / 8;
  if ((bytes * shape->back()) % 32) return {};
  for (auto n : *shape) {
    if (n <= 0) return {};
    bytes *= n;
  }
  if (bytes != ref->size_) return {};
  return Rect{*shape, bytes};
}

// Evaluate a slice with the inherited row pitch of its allocation. A
// dynamic offset changes the addressed bytes without changing that pitch.
std::optional<ByteSpan> VisitSlice(const VarPtr& value, const VarPtr& root, const FixedVecValues& env,
                                   const FootprintAnalysis& footprints) {
  const auto view = footprints.Views().Get(value);
  if (!view.window || view.offsets || view.root != root || !view.slice || view.slice->args_.size() != 3 ||
      AsVarLike(view.slice->args_[0]) != root) {
    return {};
  }
  const auto shape = FullRect(root, env);
  const auto tile = As<TileType>(value->GetType());
  const auto base = reuse_access::SingleVecStorage(value);
  const auto offset = As<MakeTuple>(view.slice->args_[2]);
  const auto indices = offset ? Dimensions(offset->elements_, env) : std::nullopt;
  const auto dims = Dimensions(tile->shape_, env);
  const auto layout = tile_view_semantics::GetEffectiveTileView(*tile);
  const auto root_shape = reuse_access::GetStaticRectangle(As<TileType>(root->GetType())->shape_);
  if (!shape || shape->shape.size() != 2 || !base || !reuse_access::HasPlainVecLayout(tile) ||
      (layout.start_offset && env.Evaluate(layout.start_offset) != 0) ||
      tile->dtype_ != As<TileType>(root->GetType())->dtype_ || !indices || indices->size() != 2 || !dims ||
      dims->size() != 2 || Dimensions(GetValidShape(tile), env) != dims || !root_shape ||
      !footprints.Views().AllowsStaticValidity(base->base_.get(), *root_shape, /*is_window=*/true)) {
    return {};
  }
  const auto [row, col] = std::pair{(*indices)[0], (*indices)[1]};
  const auto [rows, cols] = std::pair{(*dims)[0], (*dims)[1]};
  const auto [root_rows, root_cols] = std::pair{shape->shape[0], shape->shape[1]};
  if (rows <= 0 || cols <= 0 || row > root_rows - rows || col > root_cols - cols ||
      (rows > 1 && cols != root_cols)) {
    return {};
  }
  const uint64_t pitch = root_cols * tile->dtype_.GetByte();
  const uint64_t begin = row * pitch + col * tile->dtype_.GetByte();
  const uint64_t width = cols * tile->dtype_.GetByte();
  const auto stored = env.Evaluate(base->byte_offset_);
  if (!view.row_bytes || *view.row_bytes <= 0 || static_cast<uint64_t>(*view.row_bytes) != pitch ||
      begin % 32 || width % 32 || !stored || *stored < 0 ||
      (*stored != 0 && static_cast<uint64_t>(*stored) != begin)) {
    return {};
  }
  return ByteSpan{begin, begin + width * rows};
}

using Pair = std::pair<size_t, size_t>;
struct DynamicEvidence {
  std::vector<HandoffEvent> events;
  const char* decision = nullptr;
  ReusePenaltyOrigin origin = ReusePenaltyOrigin::DynamicStore;
};
using Candidates = std::map<Pair, DynamicEvidence>;

auto EventKey(const HandoffEvent& event) {
  const auto [old, next] = event.window.value_or(dsa::PairedReuseWindow{});
  return std::tuple{event.terminal.statement,
                    event.terminal.expression,
                    event.terminal.operand,
                    event.initial.statement,
                    event.initial.expression,
                    event.initial.operand,
                    event.terminal_interval,
                    old.begin,
                    old.end,
                    next.begin,
                    next.end};
}

class DynamicStoreRecognizer {
 public:
  DynamicStoreRecognizer(FunctionPtr f, CallerGmDisjointness& caller, const AllocationPlan& plan,
                         const reuse_access::AccessAnalysis& analysis,
                         reuse_access::ReusePenaltyPolicy& policy, const WorkspaceReads& workspace,
                         DynamicStoreDecisions* decisions, ReuseRecognitionWork* work)
      : workspace_(workspace),
        decisions_(decisions),
        work_(work),
        func_(std::move(f)),
        plan_(plan),
        analysis_(analysis),
        caller_(caller),
        policy_(policy) {}

  void Run() {
    // Use the common loop index. The witness is conditional on reaching
    // adjacent visits, and is never used to prove an exclusion.
    for (const auto& [id, info] : analysis_.Loops()) {
      const auto* loop = info.statement;
      if (!loop || loop->kind_ != ForKind::Sequential || !loop->attrs_.empty() ||
          info.has_pipeline_membership || info.has_all_pipe_fence)
        continue;
      const auto& body = loop->body_->stmts_->stmts_;
      // Cap the per-loop product of terminal stores and initial writes.
      if (body.size() > 128) {
        if (work_) ++work_->bounded_analysis_fallbacks;
        Decline("bounded_region_limit");
        continue;
      }
      FixedVecValues env{analysis_};
      auto start = env.Evaluate(loop->start_);
      auto step = env.Evaluate(loop->step_);
      const auto stop = env.Evaluate(loop->stop_);
      const auto worker = AsVarLike(loop->start_);
      if (!start && worker) start = env.Evaluate(analysis_.DefinitionOf(worker));
      // A positive scalar stride can admit a second visit at step one.
      // It is a witness for an optional cost, never a launch guarantee.
      const auto stride = AsVarLike(loop->step_);
      FixedVecInputs inputs;
      if (!step && stride && analysis_.IsParameter(stride.get())) {
        inputs.unit_stride = stride.get();
        step = inputs.ParameterValue(stride.get());
      }
      if (!start || !step || !stop || *start < 0 || *step <= 0 ||
          *stop > FixedVecValues::kIndexOperandLimit || *step > FixedVecValues::kIndexOperandLimit) {
        Decline("no_inner_successor");
        continue;
      }
      const auto visits = reuse_access::EnumerateAdjacentVisits(*start, *stop, *step);
      if (visits.empty()) {
        Decline("no_inner_successor");
        continue;
      }
      // A zero scalar origin is a possible GM address witness. Keep
      // the same assignment across visits and preserve the chosen stride.
      // Loop bounds above never depend on an invented parameter value.
      // Resolve defaults through the function index on demand. Per-loop
      // state contains only the bounded local definitions and stride.
      env.inputs = &inputs;
      if (!BindEnclosingVisits(body, id, env)) {
        Decline("unproved_outer_entry");
        continue;
      }
      Candidates accepted;
      for (const auto& [from, to] : visits) {
        FixedVecValues first = env, next = env;
        first.locals[loop->loop_var_.get()] = from;
        next.locals[loop->loop_var_.get()] = to;
        Candidates wave;
        Inspect(id, body, std::move(first), std::move(next), inputs, &wave);
        MergeVisit(accepted, std::move(wave));
      }
      for (auto& [pair, evidence] : accepted) {
        if (policy_.Submit({pair.first, pair.second}, {evidence.origin, std::move(evidence.events)})) {
          RecordDecision(evidence.decision);
        }
      }
    }
  }

 private:
  // Materialize the first visit of each enclosing sequential loop, using
  // one scalar/worker assignment throughout. A conditional entry under a
  // different assignment cannot justify windows computed with this one.
  bool BindEnclosingVisits(const std::vector<StmtPtr>& body, size_t loop, FixedVecValues& env) const {
    for (const auto& stmt : body) {
      const auto assign = As<AssignStmt>(stmt);
      if (!assign) return false;
      const auto site = analysis_.AssignmentSite(assign->var_.get(), AccessKind::Write);
      const auto* op = site ? analysis_.OperationAt(*site) : nullptr;
      if (!op) continue;
      for (auto id : op->loop_stack) {
        if (id == loop) return true;
        const auto& info = analysis_.Loops().at(id);
        const auto* parent = info.statement;
        if (!parent || parent->kind_ != ForKind::Sequential || info.has_pipeline_membership) return false;
        const auto start = env.Evaluate(parent->start_);
        const auto step = env.Evaluate(parent->step_);
        const auto stop = env.Evaluate(parent->stop_);
        if (!start || !step || !stop || *start < 0 || *step <= 0 || *start >= *stop) return false;
        env.locals[parent->loop_var_.get()] = *start;
      }
      return false;
    }
    return false;
  }

  bool IsPlannable(const Var* root) const {
    return root && analysis_.IntervalsByBase().count(root) && !plan_.declared_allocation_sizes.count(root);
  }

  void RecordDecision(const char* reason) {
    if (decisions_) ++(*decisions_)[reason];
  }

  void Decline(const char* reason) { RecordDecision(reason); }

  void MergeVisit(Candidates& accepted, Candidates incoming) {
    for (auto& [pair, evidence] : incoming) {
      auto& prior = accepted[pair];
      auto& events = evidence.events;
      events.erase(std::remove_if(events.begin(), events.end(),
                                  [&](const auto& event) {
                                    return std::any_of(prior.events.begin(), prior.events.end(),
                                                       [&](const auto& previous) {
                                                         return EventKey(previous) == EventKey(event);
                                                       });
                                  }),
                   events.end());
      if (prior.events.size() + events.size() > reuse_access::kDirectionalAccessLimit) {
        if (work_) ++work_->bounded_analysis_fallbacks;
        Decline("bounded_alternative_limit");
        continue;
      }
      if (events.empty()) continue;
      if (prior.events.empty()) {
        prior.decision = evidence.decision;
        prior.origin = evidence.origin;
      }
      const size_t group = prior.events.size();
      for (auto& event : events) {
        event.window_group = group;
        prior.events.push_back(std::move(event));
      }
    }
  }
  [[nodiscard]] std::optional<size_t> Binding(const ExprPtr& gm, const ExprPtr& offset, const Dims& extent,
                                              const ExprPtr& local, const FixedVecValues& env) const {
    auto t = AsTensorTypeLike(gm->GetType());
    if (!t || !t->memref_) return {};
    const auto& storage = *t->memref_;
    if (t->dtype_ != As<TileType>(local->GetType())->dtype_ || env.Evaluate(storage->byte_offset_) != 0 ||
        t->tensor_view_) {
      return {};
    }
    auto shape = Dimensions(t->shape_, env);
    auto off = As<MakeTuple>(offset);
    auto os = off ? Dimensions(off->elements_, env) : std::nullopt;
    if (!shape || !os || shape->size() != os->size() || extent.size() != shape->size()) return {};
    uint64_t bytes = t->dtype_.GetBit() / 8;
    for (size_t i = 0; i < shape->size(); i++) {
      if ((*os)[i] + extent[i] > (*shape)[i]) return {};
      bytes *= (*shape)[i];
    }
    if (bytes > storage->size_) return {};
    const auto index = analysis_.UniqueTensorParameter(storage->base_.get());
    if (!index) return {};
    const auto pt = AsTensorTypeLike(func_->params_[*index]->GetType());
    if (pt->tensor_view_ || pt->dtype_ != t->dtype_ || Dimensions(pt->shape_, env) != shape ||
        env.Evaluate((*pt->memref_)->byte_offset_) != 0)
      return {};
    return index;
  }
  bool Disjoint(size_t a, size_t b) {
    if (a == b) return false;
    return !caller_.Prove(func_, func_->params_[a].get(), {func_->params_[b].get()}).empty();
  }
  // The next issue must be independent of loop-carried payloads. Loads
  // have concrete addresses and bounds in the witness, fills are literal.
  // Local computation is admitted by its execution effects, irrespective
  // of the producer of a stored value.
  void Inspect(size_t loop, const std::vector<StmtPtr>& body, FixedVecValues first, FixedVecValues next,
               const FixedVecInputs& inputs, Candidates* candidates) {
    struct Access {
      size_t id;
      Site site;
      ByteSpan bytes;
      std::optional<size_t> gm;
      bool workspace = false;
    };
    std::vector<Access> writes, terminals;
    std::map<const Var*, size_t> last;
    const auto& footprints = analysis_.Footprints();
    for (const auto& stmt : body) {
      auto a = As<AssignStmt>(stmt);
      if (!a) return Decline("guard_or_unmodelled_control");
      if (auto v = first.Evaluate(a->value_)) first.locals[a->var_.get()] = *v;
      if (auto v = next.Evaluate(a->value_)) next.locals[a->var_.get()] = *v;
      const auto c = As<Call>(a->value_);
      if (!c) {
        if (!As<ScalarType>(a->var_->GetType()) || !first.locals.count(a->var_.get()) ||
            !next.locals.count(a->var_.get()))
          return Decline("unproved_scalar");
        continue;
      }
      if (c->HasAttr(kPipelineMembershipAttr)) return Decline("software_pipeline_membership");
      const auto assignment = analysis_.AssignmentSite(
          a->var_.get(), IsOp(c, "tile.store") ? AccessKind::Read : AccessKind::Write);
      if (!assignment) return Decline("unknown_assignment_site");
      const auto& site = *assignment;
      const bool load = IsOp(c, "tile.load");
      if (load || IsOp(c, "tile.full")) {
        const auto value = a->var_;
        const auto root = Local(value);
        if (!IsPlannable(root)) return Decline("unknown_writer");
        const auto id = analysis_.IntervalsByBase().at(root);
        const auto& interval = plan_.intervals.at(id);
        const auto tile = As<TileType>(value->GetType());
        const auto rect = FullRect(value, next);
        if (value != interval.variable || IsExternalRoot(plan_, id, analysis_) ||
            ((!rect || rect->bytes != interval.size) &&
             !footprints.IsWholeAlignedVecView(value, interval.size)))
          return Decline("load_extent_unknown_or_partial");
        std::optional<size_t> gm;
        if (load) {
          if (c->args_.size() < 3 || c->args_.size() > 4) return Decline("unknown_load");
          const auto shape = As<MakeTuple>(c->args_[2]);
          const auto valid = c->args_.size() == 4 ? As<MakeTuple>(c->args_[3]) : shape;
          const auto dims = Dimensions(tile->shape_, next);
          if (!shape || !valid || !dims || Dimensions(shape->elements_, next) != dims ||
              Dimensions(valid->elements_, next) != dims ||
              (!rect && !footprints.QualifyAccess(c, tile, site, PipeType::MTE2).ordinary_dma))
            return Decline("load_extent_unknown_or_partial");
          gm = Binding(c->args_[0], c->args_[1], *dims, value, next);
          if (!gm) return Decline("unproved_load_binding_or_bounds");
        } else if (!footprints.QualifyAccess(c, tile, site, PipeType::V).literal_fill) {
          return Decline("unproved_vector_definition");
        }
        // Earlier loads constrain later MTE2 issues even if their roots
        // are ineligible for a cost.
        if (last.count(root)) return Decline("not_first_write");
        writes.push_back({id, site, {0, interval.size}, gm});
      } else if (IsOp(c, "tile.store")) {
        if (c->args_.size() != 3) return Decline("unknown_store");
        const auto value = AsVarLike(c->args_[0]);
        if (!value || !IsPlannable(Local(value))) return Decline("unknown_store_root");
        const auto id = analysis_.IntervalsByBase().at(Local(value));
        const auto tile = As<TileType>(value->GetType());
        const auto rule = footprints.QualifyAccess(c, tile, site, PipeType::MTE3);
        if (!rule.ordinary_dma || rule.rows != backend::TileRowSupport::Eligible ||
            IsExternalRoot(plan_, id, analysis_))
          return Decline("unsupported_store");
        auto bytes = footprints.ContiguousStoreWindow(value, id);
        const auto root = plan_.intervals.at(id).variable;
        if (!bytes) bytes = VisitSlice(value, root, first, footprints);
        // Dynamic validity can prove a dense whole root at this visit.
        // Metadata may relabel that root, but cannot repair a pitched view.
        if (!bytes) {
          const auto rect = FullRect(value, first);
          if (!rect || rect->bytes != plan_.intervals.at(id).size) return Decline("unproved_store_rectangle");
          if (value != root) {
            const auto view = As<Call>(analysis_.DefinitionOf(value));
            if (!IsOp(view, "tile.set_validshape") || view->args_.empty() ||
                AsVarLike(view->args_[0]) != root || !FullRect(root, first) ||
                Dimensions(std::vector<ExprPtr>(view->args_.begin() + 1, view->args_.end()), first) !=
                    rect->shape)
              return Decline("unproved_validshape_provenance");
          }
          bytes = ByteSpan{0, rect->bytes};
        }
        const auto dims = Dimensions(tile->shape_, first);
        if (!dims) return Decline("unproved_store_rectangle");
        const auto gm = Binding(c->args_[2], c->args_[1], *dims, value, first);
        if (!gm) return Decline("unproved_store_binding_or_bounds");
        terminals.push_back({id, site, *bytes, gm});
      } else {
        const auto evidence = FootprintAnalysis::ResolveAccessEvidence(c, {a->var_});
        // An operation with local workspace may lack a whole-operation
        // functional contract. Qualify its source independently. Never infer
        // that scratch is read, written or unused from the payload alone.
        const auto [reads, limit] = analysis_.DenseVectorReads(site.expression);
        if (reads == limit && evidence == ExecutionMemoryAccessEvidence::Unknown)
          return Decline("unknown_effect");
        if (evidence == ExecutionMemoryAccessEvidence::NoAccess) continue;
        if (!Local(a->var_)) return Decline("nonlocal_effect");
        std::map<const Var*, size_t> multiplicity;
        for (const auto& arg : c->args_) {
          if (const auto root = Local(arg)) {
            ++multiplicity[root];
          } else if (!As<ScalarType>(arg->GetType())) {
            return Decline("nonlocal_operand");
          }
        }
        for (auto it = reads; it != limit; ++it) {
          const auto& read = it->second;
          const auto* op = analysis_.OperationAt(read);
          const auto source = AsVarLike(c->args_.at(read.operand));
          if (!op || !IsPlannable(Local(source)) || Local(a->var_) == Local(source)) continue;
          const auto id = analysis_.IntervalsByBase().at(Local(source));
          const auto& interval = plan_.intervals.at(id);
          if (IsExternalRoot(plan_, id, analysis_) || analysis_.TileEscapes(id) ||
              !analysis_.HasWholeValidityAt(source, *op) || multiplicity.at(Local(source)) != 1)
            continue;
          // Physical views carry their original pitch. A moving slice must
          // be evaluated on the read visit, never on the incoming visit.
          auto bytes = footprints.ContiguousSlice(source, id);
          if (!bytes) bytes = VisitSlice(source, interval.variable, first, footprints);
          if (!bytes) {
            // Padding adds no bytes when every source element is valid.
            const auto rect = FullRect(source, first, /*vector_source=*/true);
            if (!rect || rect->bytes != interval.size ||
                (source != interval.variable &&
                 !reuse_access::IsWholeDenseVecView(source, interval.size, footprints.Views())))
              continue;
            bytes = ByteSpan{0, interval.size};
          }
          terminals.push_back({id, read, *bytes, std::nullopt});
        }
        // Workspace use is established independently of the payload by
        // TerminalWorkspaceUses. Never infer an exact scratch footprint.
        const auto [begin, end] = workspace_.equal_range(site.expression);
        for (auto use = begin; use != end; ++use) {
          const auto& [scratch, access] = use->second;
          const auto base = Local(plan_.intervals[scratch].variable);
          if (base && multiplicity[base] == 1 && base != Local(a->var_))
            terminals.push_back({scratch, access, {}, std::nullopt, true});
        }
      }
      for (const auto& arg : c->args_)
        if (const auto root = Local(arg)) last[root] = site.expression;
      if (const auto root = Local(a->var_)) last[root] = site.expression;
    }
    if (terminals.empty() || writes.empty()) return;
    // All admitted statements are in one straight-line body. Check its
    // shared arm under the very same assignment that produced both windows.
    if (!HasVisitEvidence(FindFixedStoreVisit(analysis_, terminals.front().site, loop, inputs)))
      return Decline("incompatible_store_guard");
    // Consider each terminal store independently. A later payload on
    // that root invalidates this terminal. A possible GM dependence on
    // any preceding store blocks this load and all subsequent DMA issues.
    bool dma_blocked = false;
    for (const auto& incoming : writes) {
      if (incoming.gm) {
        if (dma_blocked) continue;
        for (const auto& store : terminals) {
          if (store.gm && !Disjoint(*store.gm, *incoming.gm)) {
            dma_blocked = true;
            Decline("gm_disjointness_unproved");
            break;
          }
        }
        if (dma_blocked) continue;
      }
      for (const auto& terminal : terminals) {
        if (!terminal.gm && !incoming.gm) continue;
        if (work_) ++work_->endpoint_tests;
        const auto* outgoing_site = analysis_.OperationAt(terminal.site);
        const auto* incoming_site = analysis_.OperationAt(incoming.site);
        // Inspect only admits straight-line statements in this loop body.
        // Their shared enclosing arm is chosen once for both concrete visits.
        if (!outgoing_site || !incoming_site || outgoing_site->loop_stack.empty() ||
            outgoing_site->loop_stack.back() != loop ||
            outgoing_site->loop_stack != incoming_site->loop_stack ||
            outgoing_site->branch_path != incoming_site->branch_path) {
          continue;
        }
        if (terminal.site.expression <= incoming.site.expression ||
            last.at(Local(plan_.intervals[terminal.id].variable)) != terminal.site.expression ||
            !HasStrictForwardGap(plan_, incoming.id, terminal.id))
          continue;
        if (work_) ++work_->candidate_pairs;
        const auto pair = reuse_access::NormalizePair(terminal.id, incoming.id);
        if (!policy_.Eligible(pair)) continue;
        auto& evidence = (*candidates)[{pair.first, pair.second}];
        evidence.decision = incoming.gm ? "added_store_to_load" : "added_store_to_vector_fill";
        if (!terminal.gm) {
          evidence.origin = ReusePenaltyOrigin::VectorReadRefill;
          evidence.decision = terminal.workspace ? "added_workspace_to_load" : "added_vector_read_to_load";
        }
        std::optional<dsa::PairedReuseWindow> window;
        if (!terminal.workspace) {
          window = dsa::PairedReuseWindow{{terminal.bytes.begin, terminal.bytes.end},
                                          {incoming.bytes.begin, incoming.bytes.end}};
        }
        evidence.events.push_back(
            {terminal.site, incoming.site, terminal.id, IterationRelation::NextIteration, loop, window});
      }
    }
  }
  const WorkspaceReads& workspace_;
  DynamicStoreDecisions* decisions_;
  ReuseRecognitionWork* work_;
  FunctionPtr func_;
  const AllocationPlan& plan_;
  const reuse_access::AccessAnalysis& analysis_;
  CallerGmDisjointness& caller_;
  reuse_access::ReusePenaltyPolicy& policy_;
};
}  // namespace

void RecognizeDynamicStores(const FunctionPtr& func, CallerGmDisjointness& caller, const AllocationPlan& plan,
                            const reuse_access::AccessAnalysis& analysis,
                            reuse_access::ReusePenaltyPolicy& policy, const WorkspaceReads& workspace,
                            DynamicStoreDecisions* decisions, ReuseRecognitionWork* work) {
  // A repeating loop alone does not imply Vec traffic. In particular a Mat-only
  // function may have no definition index unless diagnostic recording is on.
  if (!analysis.TracksVecAccesses()) return;
  DynamicStoreRecognizer(func, caller, plan, analysis, policy, workspace, decisions, work).Run();
}

}  // namespace pypto::ir::dsa_adapter
