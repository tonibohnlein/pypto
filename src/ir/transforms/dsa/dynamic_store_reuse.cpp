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
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/ir/transforms/dsa/caller_gm_disjointness.h"
#include "src/ir/transforms/dsa/reuse_access_analysis.h"
#include "src/ir/transforms/dsa/reuse_access_facts.h"
#include "src/ir/transforms/dsa/reuse_footprint.h"
#include "src/ir/transforms/dsa/reuse_handoff.h"
#include "src/ir/transforms/dsa/reuse_penalty_policy.h"
#include "src/ir/transforms/dsa/reuse_witness.h"

namespace pypto::ir::dsa_adapter {
namespace {
using Values = std::map<const Var*, int64_t>;
using Integer = std::optional<int64_t>;

// A bounded concrete witness in index arithmetic. In particular a kernel's block 0
// is a real worker and outer induction values stay fixed across the inner successor.
Integer Value(const ExprPtr& e, const Values& env, size_t depth = 0) {
  if (!e || depth > 16) return {};
  if (auto c = As<ConstInt>(e)) return c->value_;
  if (auto v = AsVarLike(e)) {
    auto it = env.find(v.get());
    return it == env.end() ? Integer{} : Integer(it->second);
  }
  if (auto c = As<Call>(e); c && IsOp(c, "tile.get_block_idx") && c->args_.empty()) {
    return 0;
  }
  auto b = As<BinaryExpr>(e);
  if (!b || !As<ScalarType>(e->GetType()) || As<ScalarType>(e->GetType())->dtype_ != DataType::INDEX) {
    return {};
  }
  auto x = Value(b->left_, env, depth + 1), y = Value(b->right_, env, depth + 1);
  if (!x || !y) return {};
  // Keep the witness in an intentionally small nonoverflowing domain.
  constexpr int64_t limit = 1 << 27;
  if (*x < 0 || *x > limit || *y < 0 || *y > limit) return {};
  switch (e->GetKind()) {
    case ObjectKind::Add:
      return *x + *y;
    case ObjectKind::Sub:
      return *x - *y;
    case ObjectKind::Mul:
      return *x * *y;
    case ObjectKind::Min:
      return std::min(*x, *y);
    case ObjectKind::Max:
      return std::max(*x, *y);
    case ObjectKind::FloorDiv:
      if (*y) return *x / *y;
      break;
    case ObjectKind::FloorMod:
      if (*y) return *x % *y;
      break;
    default:
      break;
  }
  return {};
}

const Var* Local(const ExprPtr& e) {
  auto t = e ? As<TileType>(e->GetType()) : nullptr;
  return t && t->memory_space_ == MemorySpace::Vec && t->memref_ ? GetDefinedMemRef(t)->base_.get() : nullptr;
}

using Dims = std::vector<int64_t>;
std::optional<Dims> Dimensions(const std::vector<ExprPtr>& exprs, const Values& env) {
  Dims dims;
  if (exprs.empty() || exprs.size() > 2) return {};
  for (auto& e : exprs) {
    auto v = Value(e, env);
    if (!v || *v < 0 || *v > (1 << 26)) return {};
    dims.push_back(*v);
  }
  return dims;
}

struct Rect {
  Dims shape;
  uint64_t bytes;
};
std::optional<Rect> FullRect(const ExprPtr& e, const Values& env) {
  const auto ref = reuse_access::SingleVecStorage(e);
  if (!ref) return {};
  const auto t = As<TileType>(e->GetType());
  const auto v = tile_view_semantics::GetEffectiveTileView(*t);
  if (!reuse_access::HasPlainVecLayout(t) || (v.start_offset && Value(v.start_offset, env) != 0) ||
      Value(ref->byte_offset_, env) != 0) {
    return {};
  }
  auto shape = Dimensions(t->shape_, env), valid = Dimensions(GetValidShape(t), env);
  if (!shape || !valid || *shape != *valid || (t->dtype_ != DataType::BF16 && t->dtype_ != DataType::FP32)) {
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

class DynamicStoreRecognizer {
 public:
  DynamicStoreRecognizer(FunctionPtr f, CallerGmDisjointness& caller, const AllocationPlan& plan,
                         const reuse_access::AccessAnalysis& analysis,
                         reuse_access::ReusePenaltyPolicy& policy, DynamicStoreDecisions* decisions,
                         ReuseRecognitionWork* work)
      : decisions_(decisions),
        work_(work),
        func_(std::move(f)),
        plan_(plan),
        analysis_(analysis),
        caller_(caller),
        policy_(policy) {}

  bool IsPlannable(const Var* root) const {
    return root && analysis_.IntervalsByBase().count(root) && !plan_.declared_allocation_sizes.count(root);
  }

  void Run() { Walk(As<SeqStmts>(func_->body_), {}, 0); }

 private:
  void Decline(const char* reason) {
    if (decisions_) ++(*decisions_)[reason];
  }
  [[nodiscard]] std::optional<size_t> Binding(const ExprPtr& gm, const ExprPtr& offset, const Rect& rect,
                                              const ExprPtr& local, const Values& env) const {
    auto t = AsTensorTypeLike(gm->GetType());
    if (!t || !t->memref_) return {};
    const auto& storage = *t->memref_;
    if (t->dtype_ != As<TileType>(local->GetType())->dtype_ || Value(storage->byte_offset_, env) != 0 ||
        t->tensor_view_) {
      return {};
    }
    auto shape = Dimensions(t->shape_, env);
    auto off = As<MakeTuple>(offset);
    auto os = off ? Dimensions(off->elements_, env) : std::nullopt;
    if (!shape || !os || shape->size() != os->size() || rect.shape.size() != shape->size()) return {};
    uint64_t bytes = t->dtype_.GetBit() / 8;
    for (size_t i = 0; i < shape->size(); i++) {
      if ((*os)[i] + rect.shape[i] > (*shape)[i]) return {};
      bytes *= (*shape)[i];
    }
    if (bytes > storage->size_) return {};
    for (size_t i = 0; i < func_->params_.size(); i++) {
      auto pt = AsTensorTypeLike(func_->params_[i]->GetType());
      if (pt && pt->memref_ && (*pt->memref_)->base_ == storage->base_ && pt->dtype_ == t->dtype_ &&
          Dimensions(pt->shape_, env) == shape && Value((*pt->memref_)->byte_offset_, env) == 0) {
        return i;
      }
    }
    return {};
  }
  bool Disjoint(size_t a, size_t b) {
    if (a == b) return false;
    return !caller_.Prove(func_, func_->params_[a].get(), {func_->params_[b].get()}).empty();
  }
  void Walk(const SeqStmtsPtr& seq, Values env, size_t depth) {
    if (!seq || depth > 2 || seq->stmts_.size() > 256) {
      if (work_ && seq) ++work_->bounded_analysis_fallbacks;
      Decline("bounded_region_limit");
      return;
    }
    for (auto& s : seq->stmts_) {
      if (auto a = As<AssignStmt>(s)) {
        if (auto v = Value(a->value_, env)) env[a->var_.get()] = *v;
      } else if (auto loop = As<ForStmt>(s)) {
        if (!loop->attrs_.empty()) {
          Decline("scheduled_loop");
          continue;
        }
        auto start = Value(loop->start_, env), stop = Value(loop->stop_, env), step = Value(loop->step_, env);
        if (loop->kind_ != ForKind::Sequential || !start || !stop || !step || *start < 0 || *start >= *stop ||
            *stop > (1 << 27) || *step <= 0 || *step > (1 << 27)) {
          Decline("unknown_or_empty_loop");
          continue;
        }
        // Only inspect straight-line innermost loops. Descend into containers
        // using the first feasible outer iteration, never an outer backedge.
        const auto& body = loop->body_->stmts_;
        Values first = env;
        first[loop->loop_var_.get()] = *start;
        if (std::any_of(body->stmts_.begin(), body->stmts_.end(),
                        [](const StmtPtr& n) { return static_cast<bool>(As<ForStmt>(n)); })) {
          Walk(body, first, depth + 1);
          continue;
        }
        if (*start + *step >= *stop) {
          Decline("no_inner_successor");
          continue;
        }
        if ((*stop - *start) % *step) {
          Decline("partial_iteration");
          continue;
        }
        Values next = env;
        next[loop->loop_var_.get()] = *start + *step;
        Inspect(body, std::move(first), std::move(next));
      } else if (As<ReturnStmt>(s)) {
        return;
      } else {
        Decline("unsupported_enclosing_control");
        return;
      }
    }
  }

  void Inspect(const SeqStmtsPtr& body, Values first, Values next) {
    if (body->stmts_.empty() || body->stmts_.size() > 128) return;
    const auto end = As<AssignStmt>(body->stmts_.back());
    const auto store = end ? As<Call>(end->value_) : nullptr;
    if (!store || !IsOp(store, "tile.store") || store->args_.size() != 3 || !store->kwargs_.empty()) return;
    if (store->HasAttr("pipeline_membership")) {
      Decline("software_pipeline_membership");
      return;
    }
    auto source = AsVarLike(store->args_[0]);
    if (!source || !IsPlannable(Local(source))) return;
    struct Writer {
      size_t id;
      Rect rect;
      std::optional<size_t> gm;
      bool old_root_touched;
      const Var* result;
    };
    std::vector<Writer> writers;
    std::set<const Var*> touched;
    for (auto& s : body->stmts_) {
      auto a = As<AssignStmt>(s);
      if (!a) {
        Decline("guard_or_unmodelled_control");
        return;
      }
      if (auto v = Value(a->value_, first)) first[a->var_.get()] = *v;
      if (auto v = Value(a->value_, next)) next[a->var_.get()] = *v;
      auto c = As<Call>(a->value_);
      if (!c) {
        if (!As<ScalarType>(a->var_->GetType()) || !Value(a->value_, next)) {
          Decline("unproved_scalar");
          return;
        }
        continue;
      }
      if (c == store) break;
      // Software-pipeline membership can change overlap between iterations.
      // Only the sequential schedule has a proved successor here.
      if (c->HasAttr("pipeline_membership")) {
        Decline("software_pipeline_membership");
        return;
      }
      if (IsOp(c, "tile.load")) {
        const auto root = Local(a->var_);
        if (c->args_.size() != 4 || !IsPlannable(root)) {
          Decline("unknown_load");
          return;
        }
        auto rect = FullRect(a->var_, next);
        auto shape = As<MakeTuple>(c->args_[2]), valid = As<MakeTuple>(c->args_[3]);
        if (!rect || !shape || !valid || Dimensions(shape->elements_, next) != rect->shape ||
            Dimensions(valid->elements_, next) != rect->shape) {
          Decline("load_extent_unknown_or_partial");
          return;
        }
        auto gm = Binding(c->args_[0], c->args_[1], *rect, a->var_, next);
        if (!gm) {
          Decline("unproved_load_binding_or_bounds");
          return;
        }
        // No read or definition of the new root may precede the proposed load.
        if (touched.count(root)) {
          Decline("not_first_load");
          return;
        }
        writers.push_back({analysis_.IntervalsByBase().at(root), *rect, gm, touched.count(Local(source)) != 0,
                           a->var_.get()});
      } else if (IsOp(c, "tile.full")) {
        // Only a constant full-tile vector fill is admitted: no predecessor
        // scalar, tile value, address dependency or inherited payload.
        auto root = Local(a->var_);
        auto rect = FullRect(a->var_, next);
        if (!root || !IsPlannable(root) || !rect || c->args_.size() != 2 ||
            !(As<ConstInt>(c->args_[1]) || As<ConstFloat>(c->args_[1])) || !As<MakeTuple>(c->args_[0]) ||
            Dimensions(As<MakeTuple>(c->args_[0])->elements_, next) != rect->shape ||
            c->GetKwarg<DataType>("dtype", DataType{}) != As<TileType>(a->var_->GetType())->dtype_) {
          Decline("unproved_vector_definition");
          return;
        }
        if (!touched.count(root)) {
          writers.push_back({analysis_.IntervalsByBase().at(root),
                             *rect,
                             {},
                             touched.count(Local(source)) != 0,
                             a->var_.get()});
        }
      } else if (!IsOp(c, "tile.cast") && !IsOp(c, "tile.reshape") && !IsOp(c, "tile.row_expand_mul") &&
                 !IsOp(c, "tile.col_expand_mul") && !IsOp(c, "tile.set_validshape")) {
        Decline("unsupported_intervening_operation");
        return;
      }
      for (auto& arg : c->args_) {
        if (auto r = Local(arg)) touched.insert(r);
      }
      if (auto r = Local(a->var_)) touched.insert(r);
    }
    auto rect = FullRect(source, first);
    auto view = analysis_.StoredCastView(end->var_.get(), source);
    if (!rect || !view) {
      Decline("unproved_validshape_provenance");
      return;
    }
    const auto& args = view->shape->args_;
    const auto parent = args.empty() ? std::nullopt : FullRect(args.front(), first);
    if (args.size() != rect->shape.size() + 1 || Local(args.front()) != Local(source) || !parent ||
        parent->shape != rect->shape || parent->bytes != rect->bytes ||
        Dimensions(std::vector<ExprPtr>(args.begin() + 1, args.end()), first) != rect->shape) {
      Decline("unproved_store_rectangle");
      return;
    }
    auto destination = Binding(store->args_[2], store->args_[1], *rect, source, first);
    if (!destination) {
      Decline("unproved_store_binding_or_bounds");
      return;
    }
    size_t output = analysis_.IntervalsByBase().at(Local(source));
    for (auto& load : writers) {
      if (work_) ++work_->endpoint_tests;
      // A dependence through an earlier load also prevents independence of
      // the following input issues on the same MTE2 resource.
      if (load.gm && !Disjoint(*destination, *load.gm)) {
        Decline("gm_disjointness_unproved");
        break;
      }
      if (output == load.id) {
        Decline("same_root");
        continue;
      }
      if (load.old_root_touched) {
        Decline("earlier_access_to_store_root");
        continue;
      }
      if (work_) ++work_->candidate_pairs;
      const auto& old = plan_.intervals.at(output);
      const auto& next = plan_.intervals.at(load.id);
      // The loop witness additionally needs a strict gap at the statement
      // boundary, even for intervals allowing an in-place last read.
      if (!reuse_access::HasStrictForwardGap(plan_, output, load.id) &&
          !reuse_access::HasStrictForwardGap(plan_, load.id, output)) {
        Decline("live_overlap");
        continue;
      }
      if (rect->bytes > old.size || load.rect.bytes > next.size) {
        Decline("root_extent");
        continue;
      }
      const reuse_access::HandoffEvent event{
          analysis_.AssignmentSite(end->var_.get(), reuse_access::AccessKind::Read),
          analysis_.AssignmentSite(load.result, reuse_access::AccessKind::Write),
          output,
          reuse_access::IterationRelation::NextIteration,
          std::nullopt,
          dsa::PairedReuseWindow{{0, rect->bytes}, {0, load.rect.bytes}}};
      if (!policy_.Submit({output, load.id}, {ReusePenaltyOrigin::DynamicStore, {event}})) {
        Decline("existing_or_hard_relation");
        continue;
      }
      if (decisions_) ++(*decisions_)[load.gm ? "added_store_to_load" : "added_store_to_vector_fill"];
    }
  }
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
                            reuse_access::ReusePenaltyPolicy& policy, DynamicStoreDecisions* decisions,
                            ReuseRecognitionWork* work) {
  DynamicStoreRecognizer(func, caller, plan, analysis, policy, decisions, work).Run();
}
}  // namespace pypto::ir::dsa_adapter
