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
#include <cassert>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "src/ir/transforms/utils/finite_vec_activation_guard.h"
#include "src/ir/transforms/utils/physical_sync_commands.h"
#include "src/ir/transforms/utils/physical_sync_schedule.h"
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"

namespace {
using pypto::DataType;
using pypto::ir::Add;
using pypto::ir::And;
using pypto::ir::As;
using pypto::ir::CallPtr;
using pypto::ir::ConstBool;
using pypto::ir::ConstInt;
using pypto::ir::Eq;
using pypto::ir::EvalStmt;
using pypto::ir::ExprPtr;
using pypto::ir::FloorDiv;
using pypto::ir::FloorMod;
using pypto::ir::ForKind;
using pypto::ir::ForStmt;
using pypto::ir::ForStmtPtr;
using pypto::ir::Ge;
using pypto::ir::Gt;
using pypto::ir::Le;
using pypto::ir::Lt;
using pypto::ir::Mul;
using pypto::ir::Ne;
using pypto::ir::OpRegistry;
using pypto::ir::Or;
using pypto::ir::PipeType;
using pypto::ir::ScalarType;
using pypto::ir::Span;
using pypto::ir::Sub;
using pypto::ir::Var;
using pypto::ir::VarPtr;
using pypto::ir::sync::PhysicalSyncRealization;
using pypto::ir::sync::SyncLoopFrame;
using pypto::ir::sync::physical::AreComplementaryGuardsInScope;
using pypto::ir::sync::physical::AreDisjointGuardsInScope;
using pypto::ir::sync::physical::AxisAP;
using pypto::ir::sync::physical::AxisConstraint;
using pypto::ir::sync::physical::AxisId;
using pypto::ir::sync::physical::BoxCardinality;
using pypto::ir::sync::physical::CaseCodeSize;
using pypto::ir::sync::physical::CoalesceBoxes;
using pypto::ir::sync::physical::ControlBranch;
using pypto::ir::sync::physical::ControlCommand;
using pypto::ir::sync::physical::ControlForest;
using pypto::ir::sync::physical::ControlPtr;
using pypto::ir::sync::physical::CRTIntersect;
using pypto::ir::sync::physical::EquivalentGuardsInScope;
using pypto::ir::sync::physical::FreezeCommandForest;
using pypto::ir::sync::physical::GuardCardinality;
using pypto::ir::sync::physical::GuardDomainArena;
using pypto::ir::sync::physical::IntersectBox;
using pypto::ir::sync::physical::IntersectGuards;
using pypto::ir::sync::physical::LowerBoxToSplitPredicates;
using pypto::ir::sync::physical::LowerRadixGuardToExpr;
using pypto::ir::sync::physical::RadixBox;
using pypto::ir::sync::physical::RadixBoxGuard;
using pypto::ir::sync::physical::RankCongruence;
using pypto::ir::sync::physical::RankTerm;
using pypto::ir::sync::physical::ResidueMask;
using pypto::ir::sync::physical::SameGuard;
using pypto::ir::sync::physical::ShareCommandGuards;
using pypto::ir::sync::physical::SimplifyGuardGiven;
using pypto::ir::sync::physical::SubtractBox;
using pypto::ir::sync::physical::SubtractGuards;
using pypto::ir::sync::physical::UnionGuards;

int64_t FloorDivI(int64_t a, int64_t b) {
  int64_t q = a / b;
  int64_t r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) --q;
  return q;
}

int64_t FloorModI(int64_t a, int64_t b) {
  int64_t r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) r += b;
  return r;
}

int64_t EvalIntExpr(const ExprPtr& expr, const std::map<const Var*, int64_t>& env) {
  if (auto ci = As<ConstInt>(expr)) return ci->value_;
  if (auto v = As<Var>(expr)) return env.at(v.get());
  if (auto a = As<Add>(expr)) return EvalIntExpr(a->left_, env) + EvalIntExpr(a->right_, env);
  if (auto s = As<Sub>(expr)) return EvalIntExpr(s->left_, env) - EvalIntExpr(s->right_, env);
  if (auto m = As<Mul>(expr)) return EvalIntExpr(m->left_, env) * EvalIntExpr(m->right_, env);
  if (auto fd = As<FloorDiv>(expr)) {
    return FloorDivI(EvalIntExpr(fd->left_, env), EvalIntExpr(fd->right_, env));
  }
  if (auto fm = As<FloorMod>(expr)) {
    return FloorModI(EvalIntExpr(fm->left_, env), EvalIntExpr(fm->right_, env));
  }
  assert(false && "Unsupported integer expr in test evaluator");
  return 0;
}

bool EvalBoolExpr(const ExprPtr& expr, const std::map<const Var*, int64_t>& env) {
  if (auto cb = As<ConstBool>(expr)) return cb->value_;
  if (auto v = As<Var>(expr)) return env.at(v.get()) != 0;
  if (auto n = As<pypto::ir::Not>(expr)) return !EvalBoolExpr(n->operand_, env);
  if (auto eq = As<Eq>(expr)) return EvalIntExpr(eq->left_, env) == EvalIntExpr(eq->right_, env);
  if (auto ne = As<Ne>(expr)) return EvalIntExpr(ne->left_, env) != EvalIntExpr(ne->right_, env);
  if (auto lt = As<Lt>(expr)) return EvalIntExpr(lt->left_, env) < EvalIntExpr(lt->right_, env);
  if (auto le = As<Le>(expr)) return EvalIntExpr(le->left_, env) <= EvalIntExpr(le->right_, env);
  if (auto gt = As<Gt>(expr)) return EvalIntExpr(gt->left_, env) > EvalIntExpr(gt->right_, env);
  if (auto ge = As<Ge>(expr)) return EvalIntExpr(ge->left_, env) >= EvalIntExpr(ge->right_, env);
  if (auto a = As<And>(expr)) return EvalBoolExpr(a->left_, env) && EvalBoolExpr(a->right_, env);
  if (auto o = As<Or>(expr)) return EvalBoolExpr(o->left_, env) || EvalBoolExpr(o->right_, env);
  assert(false && "Unsupported bool expr in test evaluator");
  return false;
}

ForStmtPtr MakeTestLoop(const std::string& name, int64_t start, int64_t count, int64_t step) {
  auto idx_type = std::make_shared<ScalarType>(DataType::INDEX);
  auto var = std::make_shared<Var>(name, idx_type, Span::unknown());
  auto s_expr = std::make_shared<ConstInt>(start, DataType::INDEX, Span::unknown());
  auto stop_expr = std::make_shared<ConstInt>(start + count * step, DataType::INDEX, Span::unknown());
  auto step_expr = std::make_shared<ConstInt>(step, DataType::INDEX, Span::unknown());
  auto body = std::make_shared<pypto::ir::ControlFlowBody>(Span::unknown());
  return std::make_shared<ForStmt>(var, s_expr, stop_expr, step_expr, std::vector<pypto::ir::IterArgPtr>{},
                                   body, std::vector<VarPtr>{}, Span::unknown(), ForKind::Sequential);
}

bool BoxContains(const RadixBox& box, AxisId a0, int64_t d0, AxisId a1, int64_t d1,
                 const GuardDomainArena& arena) {
  auto ap0 = box.AxisRange(a0, arena);
  if (d0 < ap0.first || d0 >= ap0.end || (d0 - ap0.first) % ap0.stride != 0) return false;
  auto ap1 = box.AxisRange(a1, arena);
  if (d1 < ap1.first || d1 >= ap1.end || (d1 - ap1.first) % ap1.stride != 0) return false;
  for (const auto& rc : box.ranks) {
    int64_t val = rc.base;
    for (const auto& t : rc.terms) {
      int64_t d = (t.axis == a0) ? d0 : d1;
      int64_t p = (d - t.first) / t.step;
      val += t.coeff * p;
    }
    int64_t r = ((val % rc.modulus) + rc.modulus) % rc.modulus;
    if (!rc.residues.Test(r)) return false;
  }
  return true;
}

bool GuardContains(const RadixBoxGuard& g, AxisId a0, int64_t d0, AxisId a1, int64_t d1,
                   const GuardDomainArena& arena) {
  if (g.IsEmpty()) return false;
  if (g.IsTautology()) return true;
  for (const auto& box : g.Boxes()) {
    if (BoxContains(box, a0, d0, a1, d1, arena)) return true;
  }
  return false;
}

ExprPtr MakeFlag(const char* op_name, PipeType src, PipeType dst, int id) {
  return OpRegistry::GetInstance().Create(op_name, {},
                                          {{"src_pipe", static_cast<int>(src)},
                                           {"dst_pipe", static_cast<int>(dst)},
                                           {"event_id", id},
                                           {"core_type", std::string("aic")}},
                                          Span::unknown());
}

void TestCRTIntersectExhaustive() {
  for (int64_t N : {1, 2, 3, 5, 8, 12}) {
    for (int64_t f1 = 0; f1 < N; ++f1) {
      for (int64_t s1 = 1; s1 <= 6; ++s1) {
        for (int64_t e1 = f1 + 1; e1 <= N; ++e1) {
          auto ap1 = AxisAP::MakeCanonical(f1, e1, s1, N);
          if (!ap1) continue;
          for (int64_t f2 = 0; f2 < N; ++f2) {
            for (int64_t s2 = 1; s2 <= 6; ++s2) {
              for (int64_t e2 = f2 + 1; e2 <= N; ++e2) {
                auto ap2 = AxisAP::MakeCanonical(f2, e2, s2, N);
                if (!ap2) continue;
                std::vector<int64_t> expected;
                for (int64_t d = 0; d < N; ++d) {
                  bool in1 = d >= ap1->first && d < ap1->end && (d - ap1->first) % ap1->stride == 0;
                  bool in2 = d >= ap2->first && d < ap2->end && (d - ap2->first) % ap2->stride == 0;
                  if (in1 && in2) expected.push_back(d);
                }
                auto got = CRTIntersect(*ap1, *ap2, N);
                if (expected.empty()) {
                  assert(!got.has_value());
                } else {
                  assert(got.has_value());
                  assert(static_cast<size_t>(got->Count()) == expected.size());
                  std::vector<int64_t> actual;
                  for (int64_t d = got->first; d < got->end; d += got->stride) actual.push_back(d);
                  assert(actual == expected);
                  if (got->IsSingleton()) assert(got->stride == 1);
                }
              }
            }
          }
        }
      }
    }
  }
}

void TestBoxAlgebraAndTruthTables() {
  for (int64_t N0 : {3, 6, 10}) {
    for (int64_t N1 : {3, 7, 11}) {
      auto arena = std::make_shared<GuardDomainArena>();
      auto l0 = MakeTestLoop("i", 5, N0, 2);
      auto l1 = MakeTestLoop("j", 1, N1, 3);
      AxisId a0 = arena->RegisterLoopFrame(SyncLoopFrame{l0, N0, 5, 2, nullptr});
      AxisId a1 = arena->RegisterLoopFrame(SyncLoopFrame{l1, N1, 1, 3, nullptr});
      std::vector<AxisId> universe{a0, a1};

      // RankCongruence 1-rank & 2-rank DP vs brute force over moduli 2..6.
      for (int64_t M : {2, 3, 4, 5, 6}) {
        ResidueMask m0(M);
        m0.Set(0);
        if (M >= 3) m0.Set(M - 1);
        RankCongruence rc0{M, 1, {RankTerm{a0, 0, 1, 1}, RankTerm{a1, 0, 1, 2 % M}}, m0};

        int64_t M2 = (M <= 4) ? 2 : 3;
        ResidueMask m1(M2);
        m1.Set(0);
        RankCongruence rc1{M2, 0, {RankTerm{a0, 0, 1, 1}, RankTerm{a1, 0, 1, 1}}, m1};

        RadixBox b1;
        b1.constraints.push_back(AxisConstraint{a0, *AxisAP::MakeCanonical(1, N0, 2, N0)});
        b1.ranks.push_back(rc0);

        RadixBox b2;
        b2.constraints.push_back(AxisConstraint{a1, *AxisAP::MakeCanonical(0, N1 - 1, 1, N1)});
        b2.ranks.push_back(rc1);

        // BoxCardinality 1-rank
        unsigned __int128 bf1 = 0;
        for (int64_t d0 = 0; d0 < N0; ++d0)
          for (int64_t d1 = 0; d1 < N1; ++d1)
            if (BoxContains(b1, a0, d0, a1, d1, *arena)) ++bf1;
        auto card1 = BoxCardinality(b1, universe, *arena);
        assert(card1.has_value() && *card1 == bf1);

        // IntersectBox producing 2 ranks (when M * M2 <= 64)
        auto inter = IntersectBox(b1, b2, *arena);
        unsigned __int128 bf_inter = 0;
        for (int64_t d0 = 0; d0 < N0; ++d0)
          for (int64_t d1 = 0; d1 < N1; ++d1)
            if (BoxContains(b1, a0, d0, a1, d1, *arena) && BoxContains(b2, a0, d0, a1, d1, *arena))
              ++bf_inter;
        if (bf_inter == 0) {
          assert(!inter.has_value());
        } else {
          assert(inter.has_value());
          if (M * M2 <= 64) {
            auto ci = BoxCardinality(*inter, universe, *arena);
            assert(ci.has_value() && *ci == bf_inter);
          }
          // Lowering & truth-table verification across original loop vars.
          auto g_inter = RadixBoxGuard::FromBox(arena, *inter);
          ExprPtr lowered = LowerRadixGuardToExpr(g_inter, RadixBoxGuard::True(), Span::unknown());
          for (int64_t d0 = 0; d0 < N0; ++d0) {
            for (int64_t d1 = 0; d1 < N1; ++d1) {
              std::map<const Var*, int64_t> env{{l0->loop_var_.get(), 5 + d0 * 2},
                                                {l1->loop_var_.get(), 1 + d1 * 3}};
              bool expected = BoxContains(*inter, a0, d0, a1, d1, *arena);
              assert(EvalBoolExpr(lowered, env) == expected);
            }
          }
        }

        // SubtractBox verification on 1-rank boxes
        auto g1 = RadixBoxGuard::FromBox(arena, b1);
        auto g2 = RadixBoxGuard::FromBox(arena, b2);
        auto diff = SubtractGuards(g1, g2);
        if (diff.has_value()) {
          for (int64_t d0 = 0; d0 < N0; ++d0) {
            for (int64_t d1 = 0; d1 < N1; ++d1) {
              bool expected =
                  BoxContains(b1, a0, d0, a1, d1, *arena) && !BoxContains(b2, a0, d0, a1, d1, *arena);
              assert(GuardContains(*diff, a0, d0, a1, d1, *arena) == expected);
            }
          }
        }
      }
    }
  }
}

void TestSimplifyGivenAndLoweringShortcuts() {
  // #85 §1 multi-box S_else trace: [0, 4) x [0, 4), parent = {i == 0 && j == 0}.
  auto arena = std::make_shared<GuardDomainArena>();
  auto li = MakeTestLoop("i", 0, 4, 1);
  auto lj = MakeTestLoop("j", 0, 4, 1);
  AxisId ai = arena->RegisterLoopFrame(SyncLoopFrame{li, 4, 0, 1, nullptr});
  AxisId aj = arena->RegisterLoopFrame(SyncLoopFrame{lj, 4, 0, 1, nullptr});

  RadixBox parent_box;
  parent_box.constraints.push_back(AxisConstraint{ai, AxisAP{0, 1, 1}});
  parent_box.constraints.push_back(AxisConstraint{aj, AxisAP{0, 1, 1}});
  auto g_parent = RadixBoxGuard::FromBox(arena, parent_box);
  auto s_else = SubtractGuards(RadixBoxGuard::True(), g_parent);
  assert(s_else.has_value() && s_else->Boxes().size() == 2);

  // G_child = {i == 0, j >= 1} -> Phase 1 drops j >= 1 leaving {i == 0}!
  RadixBox child1;
  child1.constraints.push_back(AxisConstraint{ai, AxisAP{0, 1, 1}});
  child1.constraints.push_back(AxisConstraint{aj, AxisAP{1, 4, 1}});
  auto simp1 = SimplifyGuardGiven(RadixBoxGuard::FromBox(arena, child1), *s_else);
  assert(simp1.Boxes().size() == 1 && simp1.Boxes()[0].constraints.size() == 1);
  assert(simp1.Boxes()[0].constraints[0].axis == ai &&
         simp1.Boxes()[0].constraints[0].ap == (AxisAP{0, 1, 1}));

  // G_child = {i == 0, j in [1, 3)} -> Phase 2 omits redundant j >= 1, emits i == 0 && j < 3!
  RadixBox child2;
  child2.constraints.push_back(AxisConstraint{ai, AxisAP{0, 1, 1}});
  child2.constraints.push_back(AxisConstraint{aj, AxisAP{1, 3, 1}});
  auto preds2 = LowerBoxToSplitPredicates(child2, *s_else, *arena, Span::unknown());
  assert(preds2.size() == 2);
  assert(As<Eq>(preds2[0]) != nullptr);
  assert(As<Lt>(preds2[1]) != nullptr);

  // Overlapping prime-implicant relaxation regression (startup-2-2-1):
  // [0, 2) x [0, 2), G = {[i == 1]} U {[i == 0, j == 1]} (size 3 != 4).
  auto arena2 = std::make_shared<GuardDomainArena>();
  auto lk = MakeTestLoop("k_pair", 3, 2, 2);
  auto lk0 = MakeTestLoop("k0", 0, 2, 1);
  AxisId ak = arena2->RegisterLoopFrame(SyncLoopFrame{lk, 2, 3, 2, nullptr});
  AxisId ak0 = arena2->RegisterLoopFrame(SyncLoopFrame{lk0, 2, 0, 1, nullptr});
  RadixBox b_k1;
  b_k1.constraints.push_back(AxisConstraint{ak, AxisAP{1, 2, 1}});
  RadixBox b_k0_1;
  b_k0_1.constraints.push_back(AxisConstraint{ak, AxisAP{0, 1, 1}});
  b_k0_1.constraints.push_back(AxisConstraint{ak0, AxisAP{1, 2, 1}});
  auto g3 = RadixBoxGuard::FromBoxes(arena2, {b_k1, b_k0_1});
  assert(!g3.IsTautology());
  auto card3 = GuardCardinality(g3, {ak, ak0}, g3.Arena().get());
  assert(card3.has_value() && *card3 == 3);
  auto g3_simp = SimplifyGuardGiven(g3, RadixBoxGuard::True());
  assert(!g3_simp.IsTautology());
  auto card3s = GuardCardinality(g3_simp, {ak, ak0}, g3_simp.Arena().get());
  assert(card3s.has_value() && *card3s == 3);
  // Relaxed ExprPtr drops k_pair == 0 inside the Or: (k_pair == 5 || k0 == 1).
  ExprPtr expr3 = LowerRadixGuardToExpr(g3_simp, RadixBoxGuard::True(), Span::unknown());
  assert(As<Or>(expr3) != nullptr);
  for (int64_t d0 = 0; d0 < 2; ++d0) {
    for (int64_t d1 = 0; d1 < 2; ++d1) {
      std::map<const Var*, int64_t> env{{lk->loop_var_.get(), 3 + d0 * 2}, {lk0->loop_var_.get(), d1}};
      assert(EvalBoolExpr(expr3, env) == !(d0 == 0 && d1 == 0));
    }
  }

  // Ne complement shortcut & duplicate-box deduplication + multi-way periodic collapse.
  auto arena3 = std::make_shared<GuardDomainArena>();
  auto lx = MakeTestLoop("x", 0, 6, 1);
  AxisId ax = arena3->RegisterLoopFrame(SyncLoopFrame{lx, 6, 0, 1, nullptr});
  RadixBox r0, r1, r2;
  r0.constraints.push_back(AxisConstraint{ax, *AxisAP::MakeCanonical(0, 6, 3, 6)});
  r1.constraints.push_back(AxisConstraint{ax, *AxisAP::MakeCanonical(1, 6, 3, 6)});
  r2.constraints.push_back(AxisConstraint{ax, *AxisAP::MakeCanonical(2, 6, 3, 6)});
  auto g01 = UnionGuards(RadixBoxGuard::FromBox(arena3, r0), RadixBoxGuard::FromBox(arena3, r1));
  assert(g01.has_value());
  ExprPtr ne_expr = LowerRadixGuardToExpr(*g01, RadixBoxGuard::True(), Span::unknown());
  assert(As<Ne>(ne_expr) != nullptr);
  for (int64_t d = 0; d < 6; ++d) {
    std::map<const Var*, int64_t> env{{lx->loop_var_.get(), d}};
    assert(EvalBoolExpr(ne_expr, env) == (d % 3 != 2));
  }
  // Multi-way periodic hull collapse of all 3 residue classes -> True!
  auto g_all = RadixBoxGuard::FromBoxes(arena3, {r0, r1, r2, r0});
  assert(g_all.IsTautology());
  // Duplicate boxes alone deduplicate to 1 box.
  auto g_dup = RadixBoxGuard::FromBoxes(arena3, {r0, r0});
  assert(g_dup.Boxes().size() == 1);

  // Redundant Ge/Lt omission on periodic AxisAP (start=5, step=2, count=4 -> d in {1, 3} emits only
  // FloorMod).
  auto arena4 = std::make_shared<GuardDomainArena>();
  auto lp = MakeTestLoop("p", 5, 4, 2);
  AxisId ap_ax = arena4->RegisterLoopFrame(SyncLoopFrame{lp, 4, 5, 2, nullptr});
  RadixBox odd_b;
  odd_b.constraints.push_back(AxisConstraint{ap_ax, *AxisAP::MakeCanonical(1, 4, 2, 4)});
  auto odd_preds = LowerBoxToSplitPredicates(odd_b, RadixBoxGuard::True(), *arena4, Span::unknown());
  assert(odd_preds.size() == 1);
  assert(As<Eq>(odd_preds[0]) != nullptr && As<FloorMod>(As<Eq>(odd_preds[0])->left_) != nullptr);
}

void TestLargeTripScalingAndIsFirstIteration() {
  auto arena = std::make_shared<GuardDomainArena>();
  constexpr int64_t kLarge = 4000000;
  auto blk_var =
      std::make_shared<Var>("block", std::make_shared<ScalarType>(DataType::INDEX), Span::unknown());
  auto l0 = MakeTestLoop("outer", 4, kLarge, 3);
  auto l1 = MakeTestLoop("inner", 0, kLarge, 1);
  AxisId ab = arena->RegisterLaunchBlock(blk_var, {0, kLarge - 1});
  AxisId a0 = arena->RegisterLoopFrame(SyncLoopFrame{l0, kLarge, 4, 3, nullptr});
  AxisId a1 = arena->RegisterLoopFrame(SyncLoopFrame{l1, kLarge, 0, 1, nullptr});

  RadixBox b;
  b.constraints.push_back(AxisConstraint{ab, *AxisAP::MakeCanonical(100, kLarge - 100, 1, kLarge)});
  b.constraints.push_back(AxisConstraint{a0, *AxisAP::MakeCanonical(0, kLarge, 2, kLarge)});
  b.constraints.push_back(AxisConstraint{a1, *AxisAP::MakeCanonical(1, kLarge, 3, kLarge)});
  ResidueMask mask(6);
  mask.Set(0);
  mask.Set(2);
  b.ranks.push_back(RankCongruence{6, 0, {RankTerm{a0, 0, 1, 1}, RankTerm{a1, 0, 1, 1}}, mask});
  auto g = RadixBoxGuard::FromBox(arena, b);
  auto card = GuardCardinality(g, {ab, a0, a1}, g.Arena().get());
  assert(card.has_value() && *card > 0);
  auto simp = SimplifyGuardGiven(g, RadixBoxGuard::True());
  assert(!simp.IsEmpty() && !simp.IsTautology());

  // Phase-relative IsFirstIterationOf (#86 Finding A5).
  RadixBox first_phase;
  first_phase.constraints.push_back(AxisConstraint{a0, AxisAP{2, 3, 1}});
  auto g_first = RadixBoxGuard::FromBox(arena, first_phase);
  assert(g_first.IsFirstIterationOf(l0->loop_var_, 4 + 2 * 3, 3));
  assert(!g_first.IsFirstIterationOf(l0->loop_var_, 4, 3));
}

void TestNormalizeNodesLatentBugAndNonAdjacent() {
  auto arena = std::make_shared<GuardDomainArena>();
  auto li = MakeTestLoop("i", 0, 4, 1);
  auto lj = MakeTestLoop("j", 0, 4, 1);
  AxisId ai = arena->RegisterLoopFrame(SyncLoopFrame{li, 4, 0, 1, nullptr});
  AxisId aj = arena->RegisterLoopFrame(SyncLoopFrame{lj, 4, 0, 1, nullptr});
  PhysicalSyncRealization work;

  auto g_i0 = [&]() {
    RadixBox b;
    b.constraints.push_back(AxisConstraint{ai, AxisAP{0, 1, 1}});
    return RadixBoxGuard::FromBox(arena, b);
  }();
  auto g_ige1 = [&]() {
    RadixBox b;
    b.constraints.push_back(AxisConstraint{ai, AxisAP{1, 4, 1}});
    return RadixBoxGuard::FromBox(arena, b);
  }();
  auto g_i2 = [&]() {
    RadixBox b;
    b.constraints.push_back(AxisConstraint{ai, AxisAP{2, 3, 1}});
    return RadixBoxGuard::FromBox(arena, b);
  }();

  // 1. Latent Bug L1 (#85 §2.1): [if (i==0) set(0), set(1), if (i==0) wait(0)] MUST NOT
  // hoist wait(0) backward before set(1); instead, only set(0) may slide forward past set(1),
  // and [if (i==0) wait(2), set(1), if (i==0) wait(0)] must stay unmerged (size 3).
  {
    auto n0 = ControlBranch(
        g_i0,
        ControlCommand(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::M, 0), Span::unknown(), work),
        std::nullopt, Span::unknown(), work);
    auto n1 =
        ControlCommand(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::M, 1), Span::unknown(), work);
    auto n2 = ControlBranch(
        g_i0,
        ControlCommand(MakeFlag("system.wait_flag", PipeType::MTE2, PipeType::M, 0), Span::unknown(), work),
        std::nullopt, Span::unknown(), work);
    auto out = ShareCommandGuards({n0, n1, n2}, work, false, true);
    assert(out.size() == 2);
    assert(out[0]->command != nullptr);
    assert(out[1]->guard.Boxes().size() == 1 && out[1]->body.size() == 1);
    assert(out[1]->body[0]->body.size() == 2);
    assert(CaseCodeSize(out).commands == 3);
  }
  {
    auto n0 = ControlBranch(
        g_i0,
        ControlCommand(MakeFlag("system.wait_flag", PipeType::MTE2, PipeType::M, 2), Span::unknown(), work),
        std::nullopt, Span::unknown(), work);
    auto n1 =
        ControlCommand(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::M, 1), Span::unknown(), work);
    auto n2 = ControlBranch(
        g_i0,
        ControlCommand(MakeFlag("system.wait_flag", PipeType::MTE2, PipeType::M, 0), Span::unknown(), work),
        std::nullopt, Span::unknown(), work);
    auto out = ShareCommandGuards({n0, n1, n2}, work, false, true);
    assert(out.size() == 3);
  }

  // 2. NA-1: [if (i==0) set(0), set(1), if (i==0) set(2)] merges cleanly across set(1).
  {
    auto n0 = ControlBranch(
        g_i0,
        ControlCommand(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::M, 0), Span::unknown(), work),
        std::nullopt, Span::unknown(), work);
    auto n1 =
        ControlCommand(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::M, 1), Span::unknown(), work);
    auto n2 = ControlBranch(
        g_i0,
        ControlCommand(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::M, 2), Span::unknown(), work),
        std::nullopt, Span::unknown(), work);
    auto out = ShareCommandGuards({n0, n1, n2}, work, false, true);
    assert(out.size() == 2);
  }

  // 3. NA-2: [if (i==0) set(0), set(1), if (i==2) set(0)] merges to single-box {0, 2}.
  // On count=4, last+stride == 4 >= count so only i % 2 == 0 is needed (1 guard).
  {
    auto n0 = ControlBranch(
        g_i0,
        ControlCommand(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::M, 0), Span::unknown(), work),
        std::nullopt, Span::unknown(), work);
    auto n1 =
        ControlCommand(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::M, 1), Span::unknown(), work);
    auto n2 = ControlBranch(
        g_i2,
        ControlCommand(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::M, 0), Span::unknown(), work),
        std::nullopt, Span::unknown(), work);
    auto out = ShareCommandGuards({n0, n1, n2}, work, false, true);
    assert(out.size() == 2);
    assert(CaseCodeSize(out).guards == 1);  // i % 2 == 0 over [0, 4)
  }

  // 4. Two-stage pair_else_branches: false preserves separate arms; true pairs into if/else.
  {
    auto n0 = ControlBranch(
        g_i0,
        ControlCommand(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::M, 0), Span::unknown(), work),
        std::nullopt, Span::unknown(), work);
    auto n1 = ControlBranch(
        g_ige1,
        ControlCommand(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::M, 2), Span::unknown(), work),
        std::nullopt, Span::unknown(), work);
    auto pre = ShareCommandGuards({n0, n1}, work, false, false);
    assert(pre.size() == 2);
    auto post = ShareCommandGuards(pre, work, false, true);
    assert(post.size() == 1 && !post[0]->alternative.empty());
  }

  // 5. NA-4: outer-axis factoring across gap + non-null Span preservation.
  {
    const Span custom_span("test.py", 42, 1);
    RadixBox b_00, b_0g;
    b_00.constraints.push_back(AxisConstraint{ai, AxisAP{0, 1, 1}});
    b_00.constraints.push_back(AxisConstraint{aj, AxisAP{0, 1, 1}});
    b_0g.constraints.push_back(AxisConstraint{ai, AxisAP{0, 1, 1}});
    b_0g.constraints.push_back(AxisConstraint{aj, AxisAP{1, 4, 1}});
    auto n0 = ControlBranch(
        RadixBoxGuard::FromBox(arena, b_00),
        ControlCommand(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::M, 0), custom_span, work),
        std::nullopt, custom_span, work);
    auto mid = ControlCommand(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::M, 2), custom_span, work);
    auto n2 = ControlBranch(
        RadixBoxGuard::FromBox(arena, b_0g),
        ControlCommand(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::M, 1), custom_span, work),
        std::nullopt, custom_span, work);
    auto out = ShareCommandGuards({n0, mid, n2}, work, false, true);
    assert(out.size() == 2);
    assert(CaseCodeSize(out).guards == 2);  // if (i == 0) { if (j == 0) set(0) else set(1) }
    assert(out[1]->span.begin_line_ == 42);
  }

  // 6. !IsDisjoint() when >16 overlapping boxes + NA-4 refusal preserves commands without move-corruption.
  {
    auto arena_nd = std::make_shared<GuardDomainArena>();
    auto blk_v = std::make_shared<Var>("blk", std::make_shared<ScalarType>(DataType::INDEX), Span::unknown());
    auto la0 = MakeTestLoop("a0", 0, 40, 1);
    auto la1 = MakeTestLoop("a1", 0, 40, 1);
    auto la2 = MakeTestLoop("a2", 0, 40, 1);
    AxisId ab = arena_nd->RegisterLaunchBlock(blk_v, {0, 39});
    AxisId ax0 = arena_nd->RegisterLoopFrame(SyncLoopFrame{la0, 40, 0, 1, nullptr});
    AxisId ax1 = arena_nd->RegisterLoopFrame(SyncLoopFrame{la1, 40, 0, 1, nullptr});
    AxisId ax2 = arena_nd->RegisterLoopFrame(SyncLoopFrame{la2, 40, 0, 1, nullptr});
    std::vector<RadixBox> overlap_boxes;
    for (int64_t k = 0; k < 17; ++k) {
      RadixBox bx;
      bx.constraints.push_back(AxisConstraint{ax0, AxisAP{k, k + 10, 1}});
      bx.constraints.push_back(AxisConstraint{ax1, AxisAP{k, k + 10, 1}});
      overlap_boxes.push_back(std::move(bx));
    }
    auto g_nd = RadixBoxGuard::FromBoxes(arena_nd, std::move(overlap_boxes));
    assert(!g_nd.IsDisjoint() && !g_nd.IsTautology() && !g_nd.IsEmpty());
    assert(!GuardCardinality(g_nd, {ax0, ax1}, g_nd.Arena().get()).has_value());
    auto g_nd_simp = SimplifyGuardGiven(g_nd, RadixBoxGuard::True());
    assert(!g_nd_simp.IsTautology() && !g_nd_simp.IsEmpty());

    // Build NA-4 sibling nodes sharing outer_c = (ab == 0) under !IsDisjoint() scope g_nd.
    // Both nodes hit only box k=0 (a0==0, a1==0), so each stays 1-box; inner_scope = g_nd & (ab==0)
    // stays !IsDisjoint(), so SimplifyGuardGiven refuses to drop (ab==0) and NA-4 refuses (after >= before).
    RadixBox b_n0, b_n1;
    b_n0.constraints.push_back(AxisConstraint{ab, AxisAP{0, 1, 1}});
    b_n0.constraints.push_back(AxisConstraint{ax0, AxisAP{0, 1, 1}});
    b_n0.constraints.push_back(AxisConstraint{ax1, AxisAP{0, 1, 1}});
    b_n1.constraints.push_back(AxisConstraint{ab, AxisAP{0, 1, 1}});
    b_n1.constraints.push_back(AxisConstraint{ax0, AxisAP{0, 1, 1}});
    b_n1.constraints.push_back(AxisConstraint{ax1, AxisAP{0, 1, 1}});
    b_n1.constraints.push_back(AxisConstraint{ax2, AxisAP{0, 1, 1}});
    auto nn0 = ControlBranch(
        RadixBoxGuard::FromBox(arena_nd, b_n0),
        ControlCommand(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::M, 0), Span::unknown(), work),
        std::nullopt, Span::unknown(), work);
    auto nn1 = ControlBranch(
        RadixBoxGuard::FromBox(arena_nd, b_n1),
        ControlCommand(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::M, 1), Span::unknown(), work),
        std::nullopt, Span::unknown(), work);
    auto out_refused = ShareCommandGuards({nn0, nn1}, work, false, true, g_nd);
    assert(out_refused.size() == 2);
    assert(CaseCodeSize(out_refused, g_nd).commands == 2);
    assert(!out_refused[0]->body.empty() && !out_refused[1]->body.empty());
  }
}

void TestScheduleCasesAndHashing() {
  using pypto::ir::sync::physical::CaseCommands;
  using pypto::ir::sync::physical::ControlSequence;
  using pypto::ir::sync::physical::HashRadixBoxGuard;
  using pypto::ir::sync::physical::Intervals;
  using pypto::ir::sync::physical::ScheduleCommandCases;

  PhysicalSyncRealization work;
  auto blk = std::make_shared<Var>("block", std::make_shared<ScalarType>(DataType::INDEX), Span::unknown());
  auto cmdA = ControlSequence(
      {ControlCommand(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::M, 0), Span::unknown(), work)},
      Span::unknown(), work);
  const Intervals possible{{0, 1}, {5, 7}};

  // 1. possible=[(0,1),(5,7)], cases=[(0,1,cmdA),(5,6,cmdA)] -> block < 7 (1 comparison under True).
  {
    std::vector<CaseCommands> cases{{{0, 1}, cmdA}, {{5, 6}, cmdA}};
    auto forest = ScheduleCommandCases(blk, possible, cases, work, Span::unknown(), {});
    assert(forest.size() == 1);
    auto frozen = FreezeCommandForest(forest, work);
    assert(frozen->commands.size() == 1);
    auto lt = As<Lt>(frozen->commands[0].condition_expr);
    assert(lt != nullptr && lt->left_ == blk);
    assert(As<ConstInt>(lt->right_) && As<ConstInt>(lt->right_)->value_ == 7);
  }

  // 2. possible=[(0,1),(5,7)], cases=[(0,0,cmdA),(5,7,cmdA)] -> block != 1 (1 comparison under True).
  {
    std::vector<CaseCommands> cases{{{0, 0}, cmdA}, {{5, 7}, cmdA}};
    auto forest = ScheduleCommandCases(blk, possible, cases, work, Span::unknown(), {});
    assert(forest.size() == 1);
    auto frozen = FreezeCommandForest(forest, work);
    assert(frozen->commands.size() == 1);
    auto ne = As<Ne>(frozen->commands[0].condition_expr);
    assert(ne != nullptr && ne->left_ == blk);
    assert(As<ConstInt>(ne->right_) && As<ConstInt>(ne->right_)->value_ == 1);
  }

  // 3. HashRadixBoxGuard distinguishes single-residue masks r==0 vs r==1.
  {
    auto arena = std::make_shared<GuardDomainArena>();
    auto li = MakeTestLoop("i", 0, 6, 1);
    auto lj = MakeTestLoop("j", 0, 6, 1);
    AxisId ai = arena->RegisterLoopFrame(SyncLoopFrame{li, 6, 0, 1, nullptr});
    AxisId aj = arena->RegisterLoopFrame(SyncLoopFrame{lj, 6, 0, 1, nullptr});
    ResidueMask m0(3), m1(3);
    m0.Set(0);
    m1.Set(1);
    RadixBox b0, b1;
    b0.ranks.push_back(RankCongruence{3, 0, {RankTerm{ai, 0, 1, 1}, RankTerm{aj, 0, 1, 1}}, m0});
    b1.ranks.push_back(RankCongruence{3, 0, {RankTerm{ai, 0, 1, 1}, RankTerm{aj, 0, 1, 1}}, m1});
    auto g0 = RadixBoxGuard::FromBox(arena, b0);
    auto g1 = RadixBoxGuard::FromBox(arena, b1);
    assert(HashRadixBoxGuard(g0) != HashRadixBoxGuard(g1));
  }
}

void TestRepeatedGapDecision() {
  using pypto::ir::sync::physical::FactorCommandGap;
  PhysicalSyncRealization work;
  const auto span = Span::unknown();
  auto loop = MakeTestLoop("i", 0, 8, 1);
  auto arena = std::make_shared<GuardDomainArena>();
  const auto axis = arena->RegisterLoopFrame({loop, 8, 0, 1, nullptr});
  const auto guard = [&](AxisAP range) {
    RadixBox box;
    box.constraints.push_back({axis, range});
    return RadixBoxGuard::FromBox(arena, box);
  };
  const auto even = guard(*AxisAP::MakeCanonical(0, 8, 2, 8));
  const auto after_first = guard(*AxisAP::MakeCanonical(1, 8, 1, 8));
  const auto flag = [&](const char* op, int id) {
    return ControlCommand(MakeFlag(op, PipeType::MTE2, PipeType::M, id), span, work);
  };
  const auto set = ControlBranch(even, flag("system.set_flag", 0), flag("system.set_flag", 1), span, work);
  const auto wait = ControlBranch(even, flag("system.wait_flag", 0), flag("system.wait_flag", 1), span, work);
  const auto extra = flag("system.set_flag", 2);
  const auto middle = ControlBranch(after_first, extra, std::nullopt, span, work);
  auto original = ControlForest{extra, set, middle, wait, extra}, reduced = original;
  assert(FactorCommandGap(reduced, work));
  assert(reduced.front() == extra && reduced.back() == extra);
  const auto trace = [&](const ControlForest& forest, int visit) {
    std::pair<int, std::vector<ExprPtr>> result;
    const auto walk = [&](const auto& self, const auto& commands) -> void {
      for (const auto& node : commands) {
        if (node.original->command) {
          result.second.push_back(node.original->command);
        } else if (node.condition_expr) {
          ++result.first;
          const bool taken = EvalBoolExpr(node.condition_expr, {{loop->loop_var_.get(), visit}});
          self(self, (taken ? node.body : node.alternative)->commands);
        } else {
          self(self, node.body->commands);
        }
      }
    };
    walk(walk, FreezeCommandForest(forest, work)->commands);
    return result;
  };
  const auto odd = guard(*AxisAP::MakeCanonical(1, 8, 2, 8));
  ControlForest complement{
      extra, set, middle,
      ControlBranch(odd, flag("system.wait_flag", 1), flag("system.wait_flag", 0), span, work), extra};
  assert(FactorCommandGap(complement, work));
  for (int i = 0; i < 8; ++i) {
    const auto before = trace(original, i), after = trace(reduced, i);
    assert(before.second == after.second && after.first < before.first);
    const auto inverted = trace(complement, i);
    assert(inverted.second.size() == before.second.size() && inverted.first == after.first);
    for (size_t j = 0; j < before.second.size(); ++j) {
      assert(pypto::ir::sync::physical::SameControl(before.second[j], inverted.second[j]));
    }
  }
  ControlForest over_budget{set, pypto::ir::sync::physical::ControlSequence({extra, extra}, span, work),
                            wait};
  assert(!FactorCommandGap(over_budget, work));
  ControlForest different{set, middle, ControlBranch(after_first, extra, extra, span, work)};
  assert(!FactorCommandGap(different, work));
}

void TestExhaustiveCommandGuardsPreserveTheOrderedBody() {
  using pypto::ir::sync::physical::ControlSequence;
  using pypto::ir::sync::physical::FoldExhaustiveCommandGuards;
  PhysicalSyncRealization work;
  const auto span = Span::unknown();
  const auto loop = MakeTestLoop("i", 5, 20, 3);
  const auto arena = std::make_shared<GuardDomainArena>();
  const auto axis = arena->RegisterLoopFrame({loop, 5, 5, 3, nullptr});
  const auto guard = [&](int64_t first, int64_t end) {
    return RadixBoxGuard::FromBox(arena, RadixBox{{AxisConstraint{axis, {first, end, 1}}}, {}});
  };
  const auto flag = [&](int id) {
    return ControlCommand(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::M, id), span, work);
  };
  const auto a = flag(0), b = flag(1), fence = flag(2);
  const auto body = ControlSequence({a, b, a}, span, work);
  const auto arm = [&](int64_t first, int64_t end, const ControlPtr& commands) {
    return ControlBranch(guard(first, end), commands, std::nullopt, span, work);
  };
  const auto early = arm(1, 3, body), late = arm(3, 5, body);
  const auto phase = guard(1, 5);
  ControlForest exhaustive{early, late, fence};
  FoldExhaustiveCommandGuards(exhaustive, phase, work);
  assert((exhaustive == ControlForest{body, fence}));
  ControlForest three_arms{early, arm(3, 4, body), arm(4, 5, body)};
  FoldExhaustiveCommandGuards(three_arms, phase, work);
  assert((three_arms == ControlForest{body}));
  ControlForest missing_first{early, late};
  FoldExhaustiveCommandGuards(missing_first, RadixBoxGuard::True(), work);
  assert((missing_first == ControlForest{early, late}));

  for (const auto& control :
       {ControlForest{early, arm(2, 5, body)},                                        // Overlap.
        ControlForest{early, arm(3, 5, ControlSequence({a, fence, a}, span, work))},  // Different ID.
        ControlForest{early, arm(3, 5, ControlSequence({a, a, b}, span, work))},      // Different order.
        ControlForest{early, fence, late}}) {                                         // Intervening command.
    auto unchanged = control;
    FoldExhaustiveCommandGuards(unchanged, phase, work);
    assert(unchanged == control);
  }
}

void TestLaunchBlockCommutationFence() {
  using pypto::ir::sync::physical::ControlSequence;
  PhysicalSyncRealization work;
  auto blk = std::make_shared<Var>("block", std::make_shared<ScalarType>(DataType::INDEX), Span::unknown());
  auto arena = std::make_shared<GuardDomainArena>();
  const AxisId block_axis = arena->RegisterLaunchBlock(blk, {0, 1});
  RadixBox b0, b1;
  b0.constraints.push_back(AxisConstraint{block_axis, *AxisAP::MakeCanonical(0, 1, 1, 2)});
  b1.constraints.push_back(AxisConstraint{block_axis, *AxisAP::MakeCanonical(1, 2, 1, 2)});
  const auto g_b0 = RadixBoxGuard::FromBox(arena, b0);
  const auto g_b1 = RadixBoxGuard::FromBox(arena, b1);

  auto set0 =
      ControlCommand(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::V, 0), Span::unknown(), work);
  auto set1 =
      ControlCommand(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::V, 1), Span::unknown(), work);
  auto wait0 =
      ControlCommand(MakeFlag("system.wait_flag", PipeType::MTE2, PipeType::V, 0), Span::unknown(), work);
  auto wait1 =
      ControlCommand(MakeFlag("system.wait_flag", PipeType::MTE2, PipeType::V, 1), Span::unknown(), work);
  auto wait2 =
      ControlCommand(MakeFlag("system.wait_flag", PipeType::MTE2, PipeType::V, 2), Span::unknown(), work);

  // 1. case_only_fixture seam: [set(0), if (block == 0) set(1), wait(0), if (block == 0) wait(1)]
  // wait(1) must NOT slide backward across non-disjoint wait(0) to merge with set(1).
  {
    auto br_set1 = ControlBranch(g_b0, ControlSequence(ControlForest{set1}, Span::unknown(), work),
                                 std::nullopt, Span::unknown(), work);
    auto br_wait1 = ControlBranch(g_b0, ControlSequence(ControlForest{wait1}, Span::unknown(), work),
                                  std::nullopt, Span::unknown(), work);
    ControlForest out = ShareCommandGuards(ControlForest{set0, br_set1, wait0, br_wait1}, work, false, true);
    assert(out.size() == 4);
    assert(out[0]->command != nullptr && out[1]->command == nullptr && out[1]->body.size() == 1);
    assert(out[2]->command != nullptr && out[3]->command == nullptr && out[3]->body.size() == 1);
  }

  // 2. Same-kind LaunchBlock branches separated by unguarded wait(0): order on block==0 is preserved.
  {
    auto br_w1 = ControlBranch(g_b0, ControlSequence(ControlForest{wait1}, Span::unknown(), work),
                               std::nullopt, Span::unknown(), work);
    auto br_w2 = ControlBranch(g_b0, ControlSequence(ControlForest{wait2}, Span::unknown(), work),
                               std::nullopt, Span::unknown(), work);
    ControlForest out = ShareCommandGuards(ControlForest{br_w1, wait0, br_w2}, work, false, true);
    assert(out.size() == 3);
  }

  // 3. Disjoint LaunchBlock intervening branch allows NA-1 coalescing without altering any case trace.
  {
    auto br_w1 = ControlBranch(g_b0, ControlSequence(ControlForest{wait1}, Span::unknown(), work),
                               std::nullopt, Span::unknown(), work);
    auto br_w0_other = ControlBranch(g_b1, ControlSequence(ControlForest{wait0}, Span::unknown(), work),
                                     std::nullopt, Span::unknown(), work);
    auto br_w2 = ControlBranch(g_b0, ControlSequence(ControlForest{wait2}, Span::unknown(), work),
                               std::nullopt, Span::unknown(), work);
    ControlForest out_no_else =
        ShareCommandGuards(ControlForest{br_w1, br_w0_other, br_w2}, work, false, false);
    assert(out_no_else.size() == 2);
    ControlForest out = ShareCommandGuards(ControlForest{br_w1, br_w0_other, br_w2}, work, false, true);
    assert(out.size() == 1 && !out[0]->alternative.empty());
  }

  // 4. Exhaustive LaunchBlock branches [if (block==0) set(1), wait(0), if (block==1) set(1)]
  // must NOT lift set(1) past wait(0) (non-disjoint).
  {
    auto br_s1_b0 = ControlBranch(g_b0, ControlSequence(ControlForest{set1}, Span::unknown(), work),
                                  std::nullopt, Span::unknown(), work);
    auto br_s1_b1 = ControlBranch(g_b1, ControlSequence(ControlForest{set1}, Span::unknown(), work),
                                  std::nullopt, Span::unknown(), work);
    ControlForest out = ShareCommandGuards(ControlForest{br_s1_b0, wait0, br_s1_b1}, work, false, true);
    assert(out.size() == 3);
  }
}

void TestRefactorAAuditFixes() {
  PhysicalSyncRealization work;
  auto set0 =
      ControlCommand(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::V, 0), Span::unknown(), work);
  auto set1 =
      ControlCommand(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::M, 1), Span::unknown(), work);
  auto wait0 =
      ControlCommand(MakeFlag("system.wait_flag", PipeType::MTE2, PipeType::V, 0), Span::unknown(), work);

  // [A-P1.1] NormalizeNodes Step 7A: 3-way partition where prefix stripping empties 1 arm
  // must NOT turn the remaining 2nd non-empty arm into an unconditional else.
  {
    auto arena = std::make_shared<GuardDomainArena>();
    auto li = MakeTestLoop("i", 0, 3, 1);
    AxisId ai = arena->RegisterLoopFrame(SyncLoopFrame{li, 3, 0, 1, nullptr});
    auto mk_arm = [&](int64_t val, std::vector<ControlPtr> cmds) {
      RadixBox bx;
      bx.constraints.push_back(AxisConstraint{ai, AxisAP{val, val + 1, 1}});
      ControlForest cf(cmds.begin(), cmds.end());
      return ControlBranch(RadixBoxGuard::FromBox(arena, bx),
                           ControlSequence(std::move(cf), Span::unknown(), work), std::nullopt,
                           Span::unknown(), work);
    };
    ControlForest out = ShareCommandGuards(
        ControlForest{mk_arm(0, {set0, set1}), mk_arm(1, {set0}), mk_arm(2, {set0, wait0})}, work, false,
        true);
    auto frozen = FreezeCommandForest(out, work);
    assert(frozen != nullptr);
    size_t branch_count = 0;
    for (const auto& cmd : frozen->commands) {
      if (cmd.body && !cmd.body->commands.empty()) {
        ++branch_count;
        assert(cmd.condition_expr != nullptr);
        assert(!cmd.alternative || cmd.alternative->commands.empty());
      }
    }
    assert(branch_count == 2);
  }

  // [A-P1.2] CoalesceBoxes with ranks preserves exact union truth table.
  {
    auto arena = std::make_shared<GuardDomainArena>();
    auto li = MakeTestLoop("i", 0, 8, 1);
    AxisId ai = arena->RegisterLoopFrame(SyncLoopFrame{li, 8, 0, 1, nullptr});
    ResidueMask mask(2);
    mask.Set(0);
    RankCongruence rc{2, 0, {RankTerm{ai, 0, 1, 1}}, mask};
    RadixBox b_even;
    b_even.constraints.push_back(AxisConstraint{ai, *AxisAP::MakeCanonical(0, 5, 2, 8)});
    b_even.ranks.push_back(rc);
    RadixBox b_odd;
    b_odd.constraints.push_back(AxisConstraint{ai, *AxisAP::MakeCanonical(1, 6, 2, 8)});
    b_odd.ranks.push_back(rc);
    std::vector<RadixBox> boxes{b_even, b_odd};
    CoalesceBoxes(boxes, *arena);
    auto g = RadixBoxGuard::FromBoxes(arena, std::move(boxes));
    for (int64_t d = 0; d < 8; ++d) {
      bool expected = (d <= 5) && ((d % 2) == 0);
      assert(GuardContains(g, ai, d, ai, d, *arena) == expected);
    }
  }

  // [A-P1.3] SubtractBox uses eff_ap = CRTIntersect(s_ap, g_ap) and avoids int64 overflow at INT64_MAX.
  {
    auto arena = std::make_shared<GuardDomainArena>();
    auto li = MakeTestLoop("i", 0, 8, 1);
    AxisId ai = arena->RegisterLoopFrame(SyncLoopFrame{li, 8, 0, 1, nullptr});
    RadixBox s_box, g_box;
    s_box.constraints.push_back(AxisConstraint{ai, *AxisAP::MakeCanonical(0, 5, 2, 8)});  // {0, 2, 4}
    g_box.constraints.push_back(AxisConstraint{ai, *AxisAP::MakeCanonical(2, 6, 3, 8)});  // {2, 5} -> eff={2}
    auto diff = SubtractBox(s_box, g_box, *arena);
    assert(diff.has_value());
    for (int64_t d = 0; d < 8; ++d) {
      bool in_diff = false;
      for (const auto& bx : *diff) {
        if (BoxContains(bx, ai, d, ai, d, *arena)) in_diff = true;
      }
      assert(in_diff == (d == 0 || d == 4));
    }

    auto arena_max = std::make_shared<GuardDomainArena>();
    auto l_max = MakeTestLoop("imax", 0, INT64_MAX, 1);
    AxisId am = arena_max->RegisterLoopFrame(SyncLoopFrame{l_max, INT64_MAX, 0, 1, nullptr});
    RadixBox s_max, g_max;
    s_max.constraints.push_back(
        AxisConstraint{am, *AxisAP::MakeCanonical(INT64_MAX - 5, INT64_MAX, 2, INT64_MAX)});
    g_max.constraints.push_back(
        AxisConstraint{am, *AxisAP::MakeCanonical(INT64_MAX - 3, INT64_MAX, 2, INT64_MAX)});
    auto diff_max = SubtractBox(s_max, g_max, *arena_max);
    assert(diff_max.has_value() && diff_max->size() == 1);
    assert(BoxContains((*diff_max)[0], am, INT64_MAX - 5, am, INT64_MAX - 5, *arena_max));
    assert(!BoxContains((*diff_max)[0], am, INT64_MAX - 3, am, INT64_MAX - 3, *arena_max));
  }

  // [A-P2.5] RadixBoxGuard::FromBox canonicalizes dead rank arms to False(), tightens 1-term rank hull,
  // and BoxCardinality normalizes negative rc.base.
  {
    auto arena = std::make_shared<GuardDomainArena>();
    auto li = MakeTestLoop("i", 0, 8, 1);
    AxisId ai = arena->RegisterLoopFrame(SyncLoopFrame{li, 8, 0, 1, nullptr});

    ResidueMask m23(4);
    m23.Set(2);
    m23.Set(3);
    RadixBox dead_box;
    dead_box.constraints.push_back(AxisConstraint{ai, *AxisAP::MakeCanonical(0, 2, 1, 8)});  // d in {0, 1}
    dead_box.ranks.push_back(RankCongruence{4, 0, {RankTerm{ai, 0, 1, 1}}, m23});
    assert(RadixBoxGuard::FromBox(arena, dead_box).IsEmpty());

    ResidueMask m01(4);
    m01.Set(0);
    m01.Set(1);
    RadixBox hull_box;
    hull_box.ranks.push_back(RankCongruence{4, 0, {RankTerm{ai, 0, 1, 1}}, m01});  // active: {0, 1, 4, 5}
    auto g_hull = RadixBoxGuard::FromBox(arena, hull_box);
    assert(g_hull.Boxes().size() == 1);
    assert(g_hull.Boxes()[0].AxisRange(ai, *arena).Last() == 5);

    auto lj = MakeTestLoop("j", 0, 4, 1);
    AxisId aj = arena->RegisterLoopFrame(SyncLoopFrame{lj, 4, 0, 1, nullptr});
    ResidueMask m_zero(3);
    m_zero.Set(0);
    RadixBox neg_base_box;
    neg_base_box.ranks.push_back(
        RankCongruence{3, -1, {RankTerm{ai, 0, 1, 1}, RankTerm{aj, 0, 1, 1}}, m_zero});
    auto card = BoxCardinality(neg_base_box, {ai, aj}, *arena);
    unsigned __int128 bf = 0;
    for (int64_t d0 = 0; d0 < 8; ++d0) {
      for (int64_t d1 = 0; d1 < 4; ++d1) {
        if (FloorModI(-1 + d0 + d1, 3) == 0) ++bf;
      }
    }
    assert(card.has_value() && *card == bf);
  }

  // [A-P2.6] LowerBoxToSplitPredicates returns {} on singleton axis matching outer scope.
  {
    auto arena = std::make_shared<GuardDomainArena>();
    auto li = MakeTestLoop("i", 0, 6, 1);
    AxisId ai = arena->RegisterLoopFrame(SyncLoopFrame{li, 6, 0, 1, nullptr});
    RadixBox b_single;
    b_single.constraints.push_back(AxisConstraint{ai, AxisAP{2, 3, 1}});
    auto g_single = RadixBoxGuard::FromBox(arena, b_single);
    assert(LowerBoxToSplitPredicates(b_single, g_single, *arena, Span::unknown()).empty());
  }

  // [A-P2.8] OriginalBoundary handles negative-start loop directly without subtracting negative start.
  {
    auto arena = std::make_shared<GuardDomainArena>();
    auto lneg = MakeTestLoop("neg", -4, 4, 2);  // values: -4, -2, 0, 2 (digits 0..3)
    AxisId an = arena->RegisterLoopFrame(SyncLoopFrame{lneg, 4, -4, 2, nullptr});
    RadixBox bx;
    bx.constraints.push_back(AxisConstraint{an, *AxisAP::MakeCanonical(1, 4, 1, 4)});  // d >= 1 <=> neg >= -2
    auto g = RadixBoxGuard::FromBox(arena, bx);
    ExprPtr lowered = LowerRadixGuardToExpr(g, RadixBoxGuard::True(), Span::unknown());
    assert(lowered != nullptr);
    for (int64_t d = 0; d < 4; ++d) {
      std::map<const Var*, int64_t> env{{lneg->loop_var_.get(), -4 + d * 2}};
      assert(EvalBoolExpr(lowered, env) == (d >= 1));
    }
  }
}


void TestUnevenWorkerVisitPhases() {
  using pypto::ir::sync::FiniteVecVisitContext;
  using pypto::ir::sync::MatchOriginalVisitInterval;
  using pypto::ir::sync::OriginalVisitPhase;
  using pypto::ir::sync::SelectOriginalVisitPhase;
  using pypto::ir::sync::physical::AllocatedVisitScript;
  using pypto::ir::sync::physical::CaseCommands;
  using pypto::ir::sync::physical::ControlSequence;
  using pypto::ir::sync::physical::LoopBoundaryDomain;
  using pypto::ir::sync::physical::LoopBoundaryDomains;
  using pypto::ir::sync::physical::PrepareAllocatedVisitScripts;
  using pypto::ir::sync::physical::ScheduleCommandCases;
  const auto span = Span::unknown();
  const auto index = std::make_shared<ScalarType>(DataType::INDEX);
  const auto block = std::make_shared<Var>("worker", index, span);
  const auto iv = std::make_shared<Var>("visit", index, span);
  const auto loop = std::make_shared<ForStmt>(
      iv, block, std::make_shared<ConstInt>(8, DataType::INDEX, span),
      std::make_shared<ConstInt>(3, DataType::INDEX, span), std::vector<pypto::ir::IterArgPtr>{},
      std::make_shared<pypto::ir::ControlFlowBody>(span), std::vector<VarPtr>{}, span, ForKind::Sequential);

  // The two-trip last visit initially matches both Later and Last.
  const auto two_trip_tail = MatchOriginalVisitInterval(1, 2, 2);
  assert(SelectOriginalVisitPhase(two_trip_tail, true) == OriginalVisitPhase::Later);
  assert(SelectOriginalVisitPhase(two_trip_tail & MatchOriginalVisitInterval(2, 3, 3), true) ==
         OriginalVisitPhase::Last);
  assert(SelectOriginalVisitPhase(two_trip_tail & MatchOriginalVisitInterval(1, 3, 3), true) ==
         OriginalVisitPhase::Later);

  PhysicalSyncRealization work;
  const auto last = As<pypto::ir::Call>(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::M, 0));
  const auto before = As<pypto::ir::Call>(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::M, 1));
  bool used_relative = false;
  FiniteVecVisitContext context(used_relative);
  context.trip_counts = {{0, 3}, {1, 3}, {2, 2}};
  const std::vector<AllocatedVisitScript> scripts{
      {{last}, {{{0, 0}, {2}}, {{1, 0}, {2}}, {{2, 0}, {1}}}},
      {{before}, {{{0, 0}, {0, 1}}, {{1, 0}, {0, 1}}, {{2, 0}, {0}}}},
  };
  size_t incumbent_budget = 64, trial_budget = 64;
  const auto incumbent_forest =
      PrepareAllocatedVisitScripts(scripts, block, {0, 2}, {}, loop, span, incumbent_budget, work);
  const auto trial_forest = PrepareAllocatedVisitScripts(scripts, block, {0, 2}, {}, loop, span,
                                                         trial_budget, work, std::nullopt, &context);
  assert(CaseCodeSize(trial_forest).expressions < CaseCodeSize(incumbent_forest).expressions);
  const auto incumbent = FreezeCommandForest(incumbent_forest, work);
  const auto trial = FreezeCommandForest(trial_forest, work);
  assert(used_relative);

  const auto outer = MakeTestLoop("outer", 0, 4, 1);

  // The command tape must match exactly while the two complementary cuts
  // become a single dynamic branch on each active visit.
  const auto trace = [&](const auto& forest, int64_t worker, int64_t visit, int64_t outer_visit = 0) {
    std::pair<size_t, std::vector<ExprPtr>> result;
    const std::map<const Var*, int64_t> env{
        {block.get(), worker}, {iv.get(), worker + 3 * visit}, {outer->loop_var_.get(), outer_visit}};
    const auto walk = [&](const auto& self, const auto& commands) -> void {
      for (const auto& node : commands) {
        if (node.original->command) {
          result.second.push_back(node.original->command);
        } else if (node.condition_expr) {
          ++result.first;
          const auto& arm = EvalBoolExpr(node.condition_expr, env) ? node.body : node.alternative;
          if (arm) {
            self(self, arm->commands);
          }
        } else {
          self(self, node.body->commands);
        }
      }
    };
    walk(walk, forest->commands);
    return result;
  };
  const auto arena = std::make_shared<GuardDomainArena>();
  const auto case_body = [&](int64_t count, const ExprPtr& final_command) {
    const auto axis = arena->RegisterLoopFrame(SyncLoopFrame{loop, count, 0, 3, block});
    const auto branch = [&](int64_t first, int64_t end, const ExprPtr& command) {
      RadixBox box;
      box.constraints.push_back(AxisConstraint{axis, AxisAP{first, end, 1}});
      return ControlBranch(RadixBoxGuard::FromBox(arena, std::move(box)), ControlCommand(command, span, work),
                           std::nullopt, span, work);
    };
    return ControlSequence({branch(count - 1, count, final_command), branch(0, count - 1, before)}, span, work);
  };
  const std::vector<CaseCommands> cases{{{0, 1}, case_body(3, last)}, {{2, 2}, case_body(2, last)}};
  const LoopBoundaryDomain domain{loop, {{{0, 1}, 3}, {{2, 2}, 2}}};
  const auto general_incumbent =
      FreezeCommandForest(ScheduleCommandCases(block, {{0, 2}}, cases, work, span, {}, arena), work);
  const auto general_trial = FreezeCommandForest(
      ScheduleCommandCases(block, {{0, 2}}, cases, work, span, {}, arena, &domain), work);

  // A different outer loop encloses the boundary commands. The normalizer
  // must align the inner conditions across the launch cases before one arm
  // commits to Later where the other can only use Last.
  const auto outer_axis = arena->RegisterLoopFrame(SyncLoopFrame{outer, 4, 0, 1, nullptr});
  RadixBox outer_box;
  outer_box.constraints.push_back(AxisConstraint{outer_axis, AxisAP{0, 3, 2}});
  const auto outer_guard = RadixBoxGuard::FromBox(arena, std::move(outer_box));
  auto nested_cases = cases;
  for (auto& item : nested_cases) {
    item.body = ControlBranch(outer_guard, item.body, std::nullopt, span, work);
  }
  const auto local_body = [&](int64_t count) {
    // The prior normalizer committed to first/later on a two-visit arm
    // and before-last/last on a three-visit arm.
    const bool uses_first = count == 2;
    const auto kind = uses_first ? pypto::ir::sync::physical::AxisKind::LoopFirst
                                 : pypto::ir::sync::physical::AxisKind::LoopLast;
    const auto axis = arena->RegisterLoopBoundary(loop, kind, 5);  // stop - step
    const auto branch = [&](int64_t digit, const ExprPtr& command) {
      RadixBox box;
      box.constraints.push_back(AxisConstraint{axis, AxisAP{digit, digit + 1, 1}});
      return ControlBranch(RadixBoxGuard::FromBox(arena, std::move(box)), ControlCommand(command, span, work),
                           std::nullopt, span, work);
    };
    return ControlBranch(outer_guard,
                         ControlSequence({branch(uses_first ? 0 : 1, last), branch(uses_first ? 1 : 0, before)},
                                         span, work),
                         std::nullopt, span, work);
  };
  const std::vector<CaseCommands> local_cases{{{0, 1}, local_body(3)}, {{2, 2}, local_body(2)}};
  const auto local_trial =
      FreezeCommandForest(ScheduleCommandCases(block, {{0, 2}}, local_cases, work, span, {}, arena), work);
  const LoopBoundaryDomains domains{{loop.get(), domain}};
  bool selected_nested = false;
  const auto nested_incumbent =
      FreezeCommandForest(ScheduleCommandCases(block, {{0, 2}}, nested_cases, work, span, {}, arena), work);
  const auto nested_trial = FreezeCommandForest(
      ScheduleCommandCases(block, {{0, 2}}, nested_cases, work, span, {}, arena, nullptr, &domains,
                           &selected_nested),
      work);
  assert(selected_nested);

  // A different last command on the two-trip worker must remain in its own
  // launch arm even though the predicates have the same visit shapes.
  const auto different_last = MakeFlag("system.set_flag", PipeType::MTE2, PipeType::M, 2);
  auto mismatched_cases = nested_cases;
  mismatched_cases.back().body =
      ControlBranch(outer_guard, case_body(2, different_last), std::nullopt, span, work);
  const auto mismatched_trial = FreezeCommandForest(
      ScheduleCommandCases(block, {{0, 2}}, mismatched_cases, work, span, {}, arena, nullptr, &domains), work);
  assert(trace(mismatched_trial, 0, 2).second == std::vector<ExprPtr>{last});
  assert(trace(mismatched_trial, 2, 1).second == std::vector<ExprPtr>{different_last});

  for (const auto& [worker, count] : context.trip_counts) {
    for (int64_t visit = 0; visit < count; ++visit) {
      const auto old_trace = trace(incumbent, worker, visit);
      const auto new_trace = trace(trial, worker, visit);
      const auto old_general_trace = trace(general_incumbent, worker, visit);
      const auto new_general_trace = trace(general_trial, worker, visit);
      assert(old_general_trace.second == new_general_trace.second);
      assert(new_general_trace.second == new_trace.second);
      assert(new_general_trace.first < old_general_trace.first);
      assert(old_trace.second == new_trace.second);
      assert(new_trace.second == std::vector<ExprPtr>{visit + 1 == count ? last : before});
      assert(new_trace.first == 1 && new_trace.first <= old_trace.first);
      for (int64_t outer_visit = 0; outer_visit < 4; ++outer_visit) {
        const auto old_nested_trace = trace(nested_incumbent, worker, visit, outer_visit);
        const auto new_nested_trace = trace(nested_trial, worker, visit, outer_visit);
        assert(old_nested_trace.second == new_nested_trace.second);
        const auto local_trace = trace(local_trial, worker, visit, outer_visit);
        assert(local_trace.second == new_nested_trace.second);
        if (outer_visit % 2 == 0) {
          assert(new_nested_trace.second == new_trace.second);
          // Coalescing removes launch dispatch. The outer and both visit
          // decisions remain on the active path.
          assert(local_trace.first == 4 && new_nested_trace.first == 3);
        } else {
          assert(new_nested_trace.second.empty());
          assert(local_trace.first == 2 && new_nested_trace.first == 1);
        }
      }
    }
  }
}


void CheckOriginalVisitFrameWidth() {
  using pypto::ir::sync::BuildOriginalVisitPredicate;
  using pypto::ir::sync::ComplementaryIntegerVisitCuts;
  using pypto::ir::sync::OriginalVisitFrame;
  using pypto::ir::sync::OriginalVisitPhase;
  const auto low = std::numeric_limits<int64_t>::min();
  const auto high = std::numeric_limits<int64_t>::max();

  // The source trips are valid even though stop - first cannot fit in INDEX.
  const OriginalVisitFrame wide{high - 10, high};
  assert(wide.Count(low, 8) == 2);
  assert(wide.LastThreshold() == -10);

  // A valid first visit near the bottom of the type cannot materialize
  // stop - step. Keep the original guard whenever that threshold is needed.
  const OriginalVisitFrame low_edge{low + 1, 3};
  assert(low_edge.Count(low, 8) == 1);
  assert(!low_edge.LastThreshold());

  const OriginalVisitFrame upper{high, 3};
  assert(!upper.Count(high - 2, 8));
  assert(upper.Count(high - 3, 8) == 1);
  assert(upper.Count(high, 8) == 0);

  const auto span = Span::unknown();
  for (int64_t start : {low, high - 6}) {
    const auto loop = MakeTestLoop("edge", start, 2, 3);
    const auto last = BuildOriginalVisitPredicate(loop, OriginalVisitPhase::Last, span);
    const auto before_last = BuildOriginalVisitPredicate(loop, OriginalVisitPhase::BeforeLast, span);
    assert(ComplementaryIntegerVisitCuts(last, before_last));
    assert(ComplementaryIntegerVisitCuts(before_last, last));
    const auto other_bound = std::make_shared<ConstInt>(start + 4, DataType::INDEX, span);
    assert(!ComplementaryIntegerVisitCuts(
        last, std::make_shared<Lt>(loop->loop_var_, other_bound, DataType::BOOL, span)));
    const auto low_env = std::map<const Var*, int64_t>{{loop->loop_var_.get(), start}};
    const auto high_env = std::map<const Var*, int64_t>{{loop->loop_var_.get(), start + 3}};
    assert(!EvalBoolExpr(last, low_env) && EvalBoolExpr(before_last, low_env));
    assert(EvalBoolExpr(last, high_env) && !EvalBoolExpr(before_last, high_env));
  }
}

void TestOriginalVisitComplementsRequireMatchingIntegerOperands() {
  using pypto::ir::sync::ComplementaryIntegerVisitCuts;
  const auto span = Span::unknown();
  const auto scalar = [&](const char* name, DataType type) {
    return std::make_shared<Var>(name, std::make_shared<ScalarType>(type), span);
  };
  const auto left = scalar("left", DataType::INT32);
  const auto right = scalar("right", DataType::INT32);
  const auto ge = std::make_shared<Ge>(left, right, DataType::BOOL, span);
  assert(!ComplementaryIntegerVisitCuts(ge, std::make_shared<Lt>(right, left, DataType::BOOL, span)));
  for (const auto type : {DataType::INT64, DataType::UINT32}) {
    const auto mixed = scalar("mixed", type);
    assert(!ComplementaryIntegerVisitCuts(std::make_shared<Ge>(left, mixed, DataType::BOOL, span),
                                          std::make_shared<Lt>(left, mixed, DataType::BOOL, span)));
  }
  const auto float_left = scalar("float_left", DataType::FP32);
  const auto float_right = scalar("float_right", DataType::FP32);
  assert(!ComplementaryIntegerVisitCuts(std::make_shared<Ge>(float_left, float_right, DataType::BOOL, span),
                                        std::make_shared<Lt>(float_left, float_right, DataType::BOOL, span)));
}

void TestSingletonVisitKeepsOnlyItsMask() {
  using pypto::ir::sync::FiniteVecActivationGuard;
  using pypto::ir::sync::FiniteVecActivationVisits;
  using pypto::ir::sync::FiniteVecVisitContext;
  const auto span = Span::unknown();
  const auto loop = MakeTestLoop("singleton", 4, 1, 3);
  const auto enabled = std::make_shared<Var>("enabled", std::make_shared<ScalarType>(DataType::BOOL), span);
  const FiniteVecActivationVisits selected{{{0, 1}, {0}}};
  const FiniteVecActivationVisits active{{{0, 0}, {0}}, {{0, 1}, {0}}};
  bool used_relative = false;
  FiniteVecVisitContext context(used_relative);
  context.trip_counts.emplace(0, 1);
  size_t budget = 64;
  const auto guard =
      FiniteVecActivationGuard(nullptr, {0, 0}, {enabled}, loop, selected, active, span, budget, &context);
  assert(guard == enabled);
  assert(!used_relative);
}

void TestStackedControlGrowthBudget() {
  using pypto::ir::Function;
  using pypto::ir::ParamDirection;
  using pypto::ir::SeqStmts;
  using pypto::ir::StmtPtr;
  using pypto::ir::TypePtr;
  using pypto::ir::sync::SyncScheduleCandidateReceipt;
  using pypto::ir::sync::SyncSchedulePolicy;
  using pypto::ir::sync::physical::TryCommitSyncControlGrowth;

  const auto span = Span::unknown();
  const StmtPtr extra = MakeTestLoop("extra", 0, 2, 1);
  const auto make_owner = [&](std::vector<StmtPtr> statements) {
    return std::make_shared<Function>("owner", std::vector<VarPtr>{}, std::vector<ParamDirection>{},
                                      std::vector<TypePtr>{},
                                      std::make_shared<SeqStmts>(std::move(statements), span), span);
  };
  const auto incumbent = make_owner({});
  const auto selected = make_owner({extra});
  const auto stacked = make_owner({extra, extra});

  PhysicalSyncRealization work;
  work.schedule_payload_growth_debit = 3;
  SyncSchedulePolicy policy{"experimental_worker_visit", 10, 64, false};
  SyncScheduleCandidateReceipt first{"owner", policy.mode, "selected_forced", ""};
  assert(TryCommitSyncControlGrowth(incumbent, selected, policy, work, first));
  assert(work.schedule_control_growth_debit > 0);
  assert(first.leaf_before.value()[1] - first.leaf_after.value()[1] == work.schedule_control_growth_debit);

  const auto limit = work.schedule_control_growth_debit;
  policy.max_extra_control_nodes = limit;
  SyncScheduleCandidateReceipt second{"owner", "experimental_loop_return", "selected_forced", ""};
  assert(!TryCommitSyncControlGrowth(selected, stacked, policy, work, second));
  assert(second.status == "over_budget" && second.reason == "expanded control-node remaining leaf limit");
  assert(second.leaf_before == second.leaf_after && second.leaf_before.value()[1] == 0);
  assert(second.leaf_before.value()[0] == 7);
  assert(work.schedule_control_growth_debit == limit && work.schedule_size_refusals == 1);

  SyncScheduleCandidateReceipt unchanged{"owner", "experimental_loop_return", "selected_forced", ""};
  assert(TryCommitSyncControlGrowth(selected, selected, policy, work, unchanged));
  assert(work.schedule_control_growth_debit == limit && work.schedule_size_refusals == 1);
}

void TestBoolPredicateAndLoopParityAxes() {
  using pypto::ir::sync::physical::AxisKind;
  using pypto::ir::sync::physical::AxisMotionPolicy;
  using pypto::ir::sync::physical::FoldExhaustiveCommandGuards;
  const auto span = Span::unknown();
  const auto bool_type = std::make_shared<ScalarType>(DataType::BOOL);
  const auto idx_type = std::make_shared<ScalarType>(DataType::INDEX);
  const auto p_var = std::make_shared<Var>("p", bool_type, span);
  const auto q_var = std::make_shared<Var>("q", bool_type, span);
  const auto loop = MakeTestLoop("i", 0, 4, 1);

  auto arena = std::make_shared<GuardDomainArena>();
  const AxisId ap = arena->RegisterBoolPredicate(p_var, AxisMotionPolicy::CoordinateMovable);
  const AxisId aq = arena->RegisterBoolPredicate(q_var, AxisMotionPolicy::CoordinateMovable);
  const AxisId ai = arena->RegisterLoopFrame(SyncLoopFrame{loop, 4, 0, 1, nullptr});
  // Structural deduplication returns same AxisId.
  assert(arena->RegisterBoolPredicate(p_var, AxisMotionPolicy::CoordinateMovable) == ap);

  // 1. (P && i < 2) || (!P && i < 2) -> (i < 2)
  RadixBox b_pos;
  b_pos.constraints.push_back(AxisConstraint{ap, AxisAP{1, 2, 1}});
  b_pos.constraints.push_back(AxisConstraint{ai, AxisAP{0, 2, 1}});
  RadixBox b_neg;
  b_neg.constraints.push_back(AxisConstraint{ap, AxisAP{0, 1, 1}});
  b_neg.constraints.push_back(AxisConstraint{ai, AxisAP{0, 2, 1}});
  const auto coalesced = RadixBoxGuard::FromBoxes(arena, {b_pos, b_neg});
  assert(coalesced.Boxes().size() == 1);
  assert(coalesced.Boxes()[0].constraints.size() == 1);
  assert(coalesced.Boxes()[0].constraints[0].axis == ai);

  // 2. P && !P -> empty
  RadixBox only_p, only_not_p;
  only_p.constraints.push_back(AxisConstraint{ap, AxisAP{1, 2, 1}});
  only_not_p.constraints.push_back(AxisConstraint{ap, AxisAP{0, 1, 1}});
  const auto gp = RadixBoxGuard::FromBox(arena, only_p);
  const auto gnp = RadixBoxGuard::FromBox(arena, only_not_p);
  assert(IntersectGuards(gp, gnp).IsEmpty());
  assert(AreComplementaryGuardsInScope(gp, gnp, RadixBoxGuard::True()));

  // 3. SimplifyGuardGiven: (P && Q) given P -> Q; !P given P -> False
  RadixBox pq;
  pq.constraints.push_back(AxisConstraint{ap, AxisAP{1, 2, 1}});
  pq.constraints.push_back(AxisConstraint{aq, AxisAP{1, 2, 1}});
  const auto gpq = RadixBoxGuard::FromBox(arena, pq);
  const auto simplified = SimplifyGuardGiven(gpq, gp);
  assert(simplified.Boxes().size() == 1 && simplified.Boxes()[0].constraints.size() == 1 &&
         simplified.Boxes()[0].constraints[0].axis == aq);
  assert(SimplifyGuardGiven(gnp, gp).IsEmpty());

  // Truth-table check on LowerRadixGuardToExpr for (P && !Q) || (!P && i == 3)
  RadixBox c1, c2;
  c1.constraints.push_back(AxisConstraint{ap, AxisAP{1, 2, 1}});
  c1.constraints.push_back(AxisConstraint{aq, AxisAP{0, 1, 1}});
  c2.constraints.push_back(AxisConstraint{ap, AxisAP{0, 1, 1}});
  c2.constraints.push_back(AxisConstraint{ai, AxisAP{3, 4, 1}});
  const auto g_mix = RadixBoxGuard::FromBoxes(arena, {c1, c2});
  const ExprPtr lowered_mix = LowerRadixGuardToExpr(g_mix, RadixBoxGuard::True(), span);
  for (int p = 0; p <= 1; ++p) {
    for (int q = 0; q <= 1; ++q) {
      for (int i = 0; i < 4; ++i) {
        std::map<const Var*, int64_t> env{{p_var.get(), p}, {q_var.get(), q}, {loop->loop_var_.get(), i}};
        const bool expected = (p && !q) || (!p && i == 3);
        assert(EvalBoolExpr(lowered_mix, env) == expected);
      }
    }
  }

  // 4. LoopParity CRT intersection and lowering on a symbolic-start loop.
  const auto start_var = std::make_shared<Var>("start", idx_type, span);
  const auto stop_var = std::make_shared<Var>("stop", idx_type, span);
  const auto iv_var = std::make_shared<Var>("k", idx_type, span);
  const auto sym_loop = std::make_shared<ForStmt>(
      iv_var, start_var, stop_var, std::make_shared<ConstInt>(2, DataType::INDEX, span),
      std::vector<pypto::ir::IterArgPtr>{}, std::make_shared<pypto::ir::ControlFlowBody>(span),
      std::vector<VarPtr>{}, span, ForKind::Sequential);
  const AxisId par6 = arena->RegisterLoopParity(sym_loop, 6);
  RadixBox mod2_box, mod3_box;
  mod2_box.constraints.push_back(AxisConstraint{par6, *AxisAP::MakeCanonical(0, 6, 2, 6)});  // {0, 2, 4}
  mod3_box.constraints.push_back(AxisConstraint{par6, *AxisAP::MakeCanonical(1, 6, 3, 6)});  // {1, 4}
  const auto g_crt = IntersectGuards(RadixBoxGuard::FromBox(arena, mod2_box),
                                     RadixBoxGuard::FromBox(arena, mod3_box));
  assert(g_crt.Boxes().size() == 1 && g_crt.Boxes()[0].constraints.size() == 1);
  assert(g_crt.Boxes()[0].constraints[0].ap == (AxisAP{4, 5, 1}));
  const ExprPtr lowered_par = LowerRadixGuardToExpr(g_crt, RadixBoxGuard::True(), span);
  for (int64_t s : {0, 3, 7}) {
    for (int64_t d = 0; d < 18; ++d) {
      std::map<const Var*, int64_t> env{{start_var.get(), s}, {iv_var.get(), s + d * 2}};
      assert(EvalBoolExpr(lowered_par, env) == (d % 6 == 4));
    }
  }
}

void TestPinnedToCutOptimizationAndMotionRefusal() {
  using pypto::ir::sync::physical::AxisMotionPolicy;
  using pypto::ir::sync::physical::ControlSequence;
  using pypto::ir::sync::physical::FoldExhaustiveCommandGuards;
  const auto span = Span::unknown();
  const auto bool_type = std::make_shared<ScalarType>(DataType::BOOL);
  const auto local_p = std::make_shared<Var>("local_p", bool_type, span);
  const auto loop = MakeTestLoop("i", 0, 4, 1);

  auto arena = std::make_shared<GuardDomainArena>();
  const AxisId ap = arena->RegisterBoolPredicate(local_p, AxisMotionPolicy::PinnedToCut);
  const AxisId ai = arena->RegisterLoopFrame(SyncLoopFrame{loop, 4, 0, 1, nullptr},
                                             AxisMotionPolicy::CoordinateMovable);

  RadixBox b_pos, b_neg, b_first_movable;
  b_pos.constraints.push_back(AxisConstraint{ap, AxisAP{1, 2, 1}});
  b_neg.constraints.push_back(AxisConstraint{ap, AxisAP{0, 1, 1}});
  b_first_movable.constraints.push_back(AxisConstraint{ai, AxisAP{0, 1, 1}});
  const auto g_pos = RadixBoxGuard::FromBox(arena, b_pos);
  const auto g_neg = RadixBoxGuard::FromBox(arena, b_neg);
  const auto g_mov = RadixBoxGuard::FromBox(arena, b_first_movable);

  // Motion policy check.
  assert(!g_pos.AllAxesMovable());
  assert(!g_neg.AllAxesMovable());
  assert(g_mov.AllAxesMovable());
  assert(!IntersectGuards(g_pos, g_mov).AllAxesMovable());

  // Local ShareCommandGuards pairs P / !P into if/else.
  PhysicalSyncRealization work;
  const auto c1 = MakeFlag("system.set_flag", PipeType::MTE2, PipeType::M, 0);
  const auto c2 = MakeFlag("system.set_flag", PipeType::MTE2, PipeType::M, 1);
  ControlForest forest{
      ControlBranch(g_pos, ControlCommand(c1, span, work), std::nullopt, span, work),
      ControlBranch(g_neg, ControlCommand(c2, span, work), std::nullopt, span, work),
  };
  const auto shared = ShareCommandGuards(forest, work, /*endpoint=*/false, /*pair_else_branches=*/true);
  assert(shared.size() == 1 && !shared[0]->alternative.empty());

  // FoldExhaustiveCommandGuards folds P / !P with identical body.
  ControlForest exhaustive{
      ControlBranch(g_pos, ControlCommand(c1, span, work), std::nullopt, span, work),
      ControlBranch(g_neg, ControlCommand(c1, span, work), std::nullopt, span, work),
  };
  FoldExhaustiveCommandGuards(exhaustive, RadixBoxGuard::True(), work);
  assert(exhaustive.size() == 1 && exhaustive[0]->command != nullptr);
}

void TestExactFallbackWhenExceedingMaxGuardBoxes() {
  const auto span = Span::unknown();
  const auto l0 = MakeTestLoop("i", 0, 70, 1);
  const auto l1 = MakeTestLoop("j", 0, 70, 1);
  auto arena = std::make_shared<GuardDomainArena>();
  const AxisId a0 = arena->RegisterLoopFrame(SyncLoopFrame{l0, 70, 0, 1, nullptr});
  const AxisId a1 = arena->RegisterLoopFrame(SyncLoopFrame{l1, 70, 0, 1, nullptr});

  // Build 70 diagonal points {(i, i) : 0 <= i < 70} (> kMaxGuardBoxes = 64) that cannot coalesce.
  std::vector<RadixBox> boxes;
  for (int64_t i = 0; i < 70; ++i) {
    RadixBox b;
    b.constraints.push_back(AxisConstraint{a0, AxisAP{i, i + 1, 1}});
    b.constraints.push_back(AxisConstraint{a1, AxisAP{i, i + 1, 1}});
    boxes.push_back(std::move(b));
  }
  assert(boxes.size() == 70);
  const auto fallback = RadixBoxGuard::FromBoxesOrFallback(arena, boxes, span);
  assert(fallback.IsOpaque());
  assert(fallback.PredicateQualified());
  assert(!fallback.AllAxesMovable());
  const ExprPtr expr = LowerRadixGuardToExpr(fallback, RadixBoxGuard::True(), span);
  for (int64_t i = 0; i < 70; ++i) {
    for (int64_t j : {i, (i + 1) % 70, (i + 17) % 70}) {
      std::map<const Var*, int64_t> env{{l0->loop_var_.get(), i}, {l1->loop_var_.get(), j}};
      assert(EvalBoolExpr(expr, env) == (i == j));
    }
  }

  // Two representable guards (9 boxes each) whose intersection overflows kMaxGuardBoxes (81 > 64):
  // scope = (i == j), guard_a = (k == l), guard_b = (k == (l + 1) % 9), each coordinate in [0, 8].
  const auto li = MakeTestLoop("oi", 0, 9, 1);
  const auto lj = MakeTestLoop("oj", 0, 9, 1);
  const auto lk = MakeTestLoop("ok", 0, 9, 1);
  const auto ll = MakeTestLoop("ol", 0, 9, 1);
  auto arena2 = std::make_shared<GuardDomainArena>();
  const AxisId ai = arena2->RegisterLoopFrame(SyncLoopFrame{li, 9, 0, 1, nullptr});
  const AxisId aj = arena2->RegisterLoopFrame(SyncLoopFrame{lj, 9, 0, 1, nullptr});
  const AxisId ak = arena2->RegisterLoopFrame(SyncLoopFrame{lk, 9, 0, 1, nullptr});
  const AxisId al = arena2->RegisterLoopFrame(SyncLoopFrame{ll, 9, 0, 1, nullptr});
  std::vector<RadixBox> scope_boxes, guard_a_boxes, guard_b_boxes;
  for (int64_t v = 0; v < 9; ++v) {
    RadixBox bs, ba, bb;
    bs.constraints.push_back(AxisConstraint{ai, AxisAP{v, v + 1, 1}});
    bs.constraints.push_back(AxisConstraint{aj, AxisAP{v, v + 1, 1}});
    scope_boxes.push_back(std::move(bs));
    ba.constraints.push_back(AxisConstraint{ak, AxisAP{v, v + 1, 1}});
    ba.constraints.push_back(AxisConstraint{al, AxisAP{v, v + 1, 1}});
    guard_a_boxes.push_back(std::move(ba));
    bb.constraints.push_back(AxisConstraint{ak, AxisAP{v, v + 1, 1}});
    bb.constraints.push_back(AxisConstraint{al, AxisAP{(v + 1) % 9, (v + 1) % 9 + 1, 1}});
    guard_b_boxes.push_back(std::move(bb));
  }
  const auto scope_eq = RadixBoxGuard::FromBoxes(arena2, std::move(scope_boxes));
  const auto guard_a = RadixBoxGuard::FromBoxes(arena2, std::move(guard_a_boxes));
  const auto guard_b = RadixBoxGuard::FromBoxes(arena2, std::move(guard_b_boxes));
  assert(!scope_eq.IsOpaque() && scope_eq.Boxes().size() == 9);
  assert(!guard_a.IsOpaque() && guard_a.Boxes().size() == 9);
  assert(!guard_b.IsOpaque() && guard_b.Boxes().size() == 9);
  const auto inter_a = IntersectGuards(scope_eq, guard_a);
  assert(inter_a.IsOpaque());

  // LowerRadixGuardToExpr must preserve the opaque expression rather than lowering empty boxes to true.
  const ExprPtr lowered_overflow = LowerRadixGuardToExpr(guard_a, scope_eq, span);
  assert(!EvalBoolExpr(lowered_overflow, {{li->loop_var_.get(), 0},
                                          {lj->loop_var_.get(), 0},
                                          {lk->loop_var_.get(), 0},
                                          {ll->loop_var_.get(), 1}}));
  assert(EvalBoolExpr(lowered_overflow, {{li->loop_var_.get(), 0},
                                         {lj->loop_var_.get(), 0},
                                         {lk->loop_var_.get(), 0},
                                         {ll->loop_var_.get(), 0}}));
  assert(EvalBoolExpr(lowered_overflow, {{li->loop_var_.get(), 4},
                                         {lj->loop_var_.get(), 4},
                                         {lk->loop_var_.get(), 7},
                                         {ll->loop_var_.get(), 7}}));
  assert(!EvalBoolExpr(lowered_overflow, {{li->loop_var_.get(), 4},
                                          {lj->loop_var_.get(), 4},
                                          {lk->loop_var_.get(), 7},
                                          {ll->loop_var_.get(), 2}}));

  // Scoped equivalence and disjointness must not treat overflowing opaque intersections as empty/equal.
  assert(!EquivalentGuardsInScope(guard_a, guard_b, scope_eq));
  assert(EquivalentGuardsInScope(guard_a, guard_a, scope_eq));
  assert(!AreDisjointGuardsInScope(guard_a, guard_a, scope_eq));
  assert(!AreDisjointGuardsInScope(guard_a, guard_b, scope_eq));

  // Second intersection with the same scope must preserve the exact conjunction, never return False.
  const auto inter_again = IntersectGuards(inter_a, scope_eq);
  assert(!inter_again.IsEmpty() && inter_again.IsOpaque() && !inter_again.AllAxesMovable());
  const ExprPtr lowered_again = LowerRadixGuardToExpr(inter_again, RadixBoxGuard::True(), span);
  assert(EvalBoolExpr(lowered_again, {{li->loop_var_.get(), 0},
                                      {lj->loop_var_.get(), 0},
                                      {lk->loop_var_.get(), 0},
                                      {ll->loop_var_.get(), 0}}));
  assert(!EvalBoolExpr(lowered_again, {{li->loop_var_.get(), 0},
                                       {lj->loop_var_.get(), 0},
                                       {lk->loop_var_.get(), 0},
                                       {ll->loop_var_.get(), 1}}));
  assert(!EvalBoolExpr(lowered_again, {{li->loop_var_.get(), 0},
                                       {lj->loop_var_.get(), 1},
                                       {lk->loop_var_.get(), 0},
                                       {ll->loop_var_.get(), 0}}));
  const auto inter_sym = IntersectGuards(scope_eq, inter_a);
  assert(!inter_sym.IsEmpty() && inter_sym.IsOpaque());
  const ExprPtr lowered_sym = LowerRadixGuardToExpr(inter_sym, RadixBoxGuard::True(), span);
  assert(EvalBoolExpr(lowered_sym, {{li->loop_var_.get(), 0},
                                    {lj->loop_var_.get(), 0},
                                    {lk->loop_var_.get(), 0},
                                    {ll->loop_var_.get(), 0}}));
  assert(!EvalBoolExpr(lowered_sym, {{li->loop_var_.get(), 0},
                                     {lj->loop_var_.get(), 0},
                                     {lk->loop_var_.get(), 0},
                                     {ll->loop_var_.get(), 1}}));

  // Freezing a ControlBranch under scope_eq must also preserve the false evaluation.
  PhysicalSyncRealization work;
  const auto cmd = MakeFlag("system.set_flag", PipeType::MTE2, PipeType::M, 0);
  const ControlForest branch_forest{
      ControlBranch(guard_a, ControlCommand(cmd, span, work), std::nullopt, span, work)};
  const auto frozen = FreezeCommandForest(branch_forest, work, scope_eq);
  assert(frozen->commands.size() == 1 && frozen->commands[0].condition_expr != nullptr);
  assert(!EvalBoolExpr(frozen->commands[0].condition_expr, {{li->loop_var_.get(), 0},
                                                            {lj->loop_var_.get(), 0},
                                                            {lk->loop_var_.get(), 0},
                                                            {ll->loop_var_.get(), 1}}));
  assert(EvalBoolExpr(frozen->commands[0].condition_expr, {{li->loop_var_.get(), 0},
                                                           {lj->loop_var_.get(), 0},
                                                           {lk->loop_var_.get(), 0},
                                                           {ll->loop_var_.get(), 0}}));
}

void TestPrepareAllocatedVisitScriptsPrefixSuffixFactoring() {
  using pypto::ir::sync::physical::AllocatedVisitScript;
  using pypto::ir::sync::physical::PrepareAllocatedVisitScripts;
  const auto span = Span::unknown();
  const auto bool_type = std::make_shared<ScalarType>(DataType::BOOL);
  const auto pred = std::make_shared<Var>("cond", bool_type, span);
  const auto pre = As<pypto::ir::Call>(MakeFlag("system.wait_flag", PipeType::MTE2, PipeType::V, 0));
  const auto mid_a = As<pypto::ir::Call>(MakeFlag("system.set_flag", PipeType::V, PipeType::MTE3, 1));
  const auto mid_b = As<pypto::ir::Call>(MakeFlag("system.set_flag", PipeType::V, PipeType::MTE3, 2));
  const auto post = As<pypto::ir::Call>(MakeFlag("system.wait_flag", PipeType::V, PipeType::MTE3, 3));

  const std::vector<AllocatedVisitScript> scripts{
      {{pre, mid_a, post}, {{{0, 0}, {0}}}},
      {{pre, mid_b, post}, {{{0, 1}, {0}}}},
  };
  PhysicalSyncRealization work;
  size_t budget = 64;
  const auto forest =
      PrepareAllocatedVisitScripts(scripts, nullptr, {0, 0}, {pred}, nullptr, span, budget, work);
  const CaseCodeSize size(forest);
  // Factored form: pre; if (!cond) mid_a else mid_b; post -> 4 commands total (vs 6 unfactored), 1 guard.
  assert(size.commands == 4);
  assert(size.guards == 1);
  const auto frozen = FreezeCommandForest(forest, work);
  for (int p : {0, 1}) {
    std::map<const Var*, int64_t> env{{pred.get(), p}};
    std::vector<ExprPtr> tape;
    const auto walk = [&](const auto& self, const auto& cmds) -> void {
      for (const auto& n : cmds) {
        if (n.original->command) {
          tape.push_back(n.original->command);
        } else if (n.condition_expr) {
          const auto& arm = EvalBoolExpr(n.condition_expr, env) ? n.body : n.alternative;
          if (arm) self(self, arm->commands);
        } else {
          self(self, n.body->commands);
        }
      }
    };
    walk(walk, frozen->commands);
    const std::vector<ExprPtr> expected =
        p == 0 ? std::vector<ExprPtr>{pre, mid_a, post} : std::vector<ExprPtr>{pre, mid_b, post};
    assert(tape == expected);
  }
}

void TestPrepareAllocatedVisitScriptsLoopLocalPredicate() {
  using pypto::ir::sync::physical::AllocatedVisitScript;
  using pypto::ir::sync::physical::PrepareAllocatedVisitScripts;
  const auto span = Span::unknown();
  const auto bool_type = std::make_shared<ScalarType>(DataType::BOOL);
  const auto local_p = std::make_shared<Var>("local_p", bool_type, span);
  const auto loop = MakeTestLoop("v", 0, 4, 1);
  const auto cmd_a = As<pypto::ir::Call>(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::V, 0));
  const auto cmd_b = As<pypto::ir::Call>(MakeFlag("system.wait_flag", PipeType::V, PipeType::MTE3, 1));
  const auto cmd_c = As<pypto::ir::Call>(MakeFlag("system.set_flag", PipeType::MTE3, PipeType::MTE2, 2));

  // Varying loop-local predicate across 4 visits, including both taken and skipped visits:
  //   v=0: p=1 -> [cmd_a],        p=0 -> [] (skipped)
  //   v=1: p=1 -> [cmd_a, cmd_b], p=0 -> [cmd_c]
  //   v=2: p=1 -> [cmd_b],        p=0 -> [] (skipped)
  //   v=3: p=1 -> [] (skipped),   p=0 -> [cmd_c]
  const std::vector<AllocatedVisitScript> scripts{
      {{cmd_a}, {{{0, 1}, {0}}}},
      {{cmd_a, cmd_b}, {{{0, 1}, {1}}}},
      {{cmd_b}, {{{0, 1}, {2}}}},
      {{cmd_c}, {{{0, 0}, {1, 3}}}},
      {{}, {{{0, 0}, {0, 2}}, {{0, 1}, {3}}}},
  };
  PhysicalSyncRealization work;
  size_t budget = 128;
  const auto forest =
      PrepareAllocatedVisitScripts(scripts, nullptr, {0, 0}, {local_p}, loop, span, budget, work);
  assert(!forest.empty());

  // The emitted forest must contain at least one PinnedToCut guard (non-movable out of the loop).
  bool saw_pinned = false;
  const auto check_pinned = [&](const auto& self, const ControlForest& nodes) -> void {
    for (const auto& n : nodes) {
      if (!n->guard.AllAxesMovable()) saw_pinned = true;
      self(self, n->body);
      self(self, n->alternative);
    }
  };
  check_pinned(check_pinned, forest);
  assert(saw_pinned);

  // Replay every (visit, local_p) point and verify exact command tapes on taken and skipped visits.
  const auto frozen = FreezeCommandForest(forest, work);
  for (int64_t v = 0; v < 4; ++v) {
    for (int p : {0, 1}) {
      std::map<const Var*, int64_t> env{{loop->loop_var_.get(), v}, {local_p.get(), p}};
      std::vector<ExprPtr> tape;
      const auto walk = [&](const auto& self, const auto& cmds) -> void {
        for (const auto& n : cmds) {
          if (n.original->command) {
            tape.push_back(n.original->command);
          } else if (n.condition_expr) {
            const auto& arm = EvalBoolExpr(n.condition_expr, env) ? n.body : n.alternative;
            if (arm) self(self, arm->commands);
          } else {
            self(self, n.body->commands);
          }
        }
      };
      walk(walk, frozen->commands);
      std::vector<ExprPtr> expected;
      if (v == 0 && p == 1) expected = {cmd_a};
      if (v == 1 && p == 1) expected = {cmd_a, cmd_b};
      if (v == 1 && p == 0) expected = {cmd_c};
      if (v == 2 && p == 1) expected = {cmd_b};
      if (v == 3 && p == 0) expected = {cmd_c};
      assert(tape == expected);
    }
  }
}

void TestIntersectGuardsPreservesUnqualifiedAndPinned() {
  using pypto::ir::sync::physical::AxisMotionPolicy;
  using pypto::ir::sync::physical::CommandPredicateScope;
  using pypto::ir::sync::physical::RequireCommandScope;
  const auto span = Span::unknown();
  const auto idx_type = std::make_shared<ScalarType>(DataType::INDEX);
  const auto bool_type = std::make_shared<ScalarType>(DataType::BOOL);
  const auto x = std::make_shared<Var>("x", idx_type, span);
  const auto d = std::make_shared<Var>("d", idx_type, span);
  const auto local_p = std::make_shared<Var>("local_p", bool_type, span);
  const auto unproved_expr = std::make_shared<pypto::ir::Gt>(
      std::make_shared<pypto::ir::FloorDiv>(x, d, DataType::INDEX, span),
      std::make_shared<ConstInt>(0, DataType::INDEX, span), DataType::BOOL, span);

  auto arena = std::make_shared<GuardDomainArena>();
  const AxisId ap = arena->RegisterBoolPredicate(local_p, AxisMotionPolicy::PinnedToCut);
  RadixBox pin_box;
  pin_box.constraints.push_back(AxisConstraint{ap, AxisAP{1, 2, 1}});
  const auto pinned_box = RadixBoxGuard::FromBox(arena, pin_box);
  const auto pinned_opaque = RadixBoxGuard::ExactCutFallback(local_p, {local_p.get()}, /*qualified=*/true);
  const auto unproved = RadixBoxGuard::OpaqueDiagnostic(unproved_expr, {x.get(), d.get()}, /*qualified=*/false);

  // Build a valid CommandPredicateScope where all variables are ready so only qualification fails.
  const auto dummy_fn = std::make_shared<pypto::ir::Function>(
      "scope_owner", std::vector<VarPtr>{}, std::vector<pypto::ir::ParamDirection>{},
      std::vector<pypto::ir::TypePtr>{},
      std::make_shared<pypto::ir::SeqStmts>(std::vector<pypto::ir::StmtPtr>{}, span), span);
  auto entry_ready = std::make_shared<std::set<const Var*>>(
      std::set<const Var*>{x.get(), d.get(), local_p.get()});
  CommandPredicateScope pred_scope{dummy_fn, entry_ready, {}};

  PhysicalSyncRealization work;
  const auto cmd = ControlCommand(MakeFlag("system.set_flag", PipeType::MTE2, PipeType::V, 0), span, work);
  auto expect_rejected = [&](const RadixBoxGuard& g) {
    assert(!g.PredicateQualified());
    assert(!g.AllAxesMovable());
    const ControlForest f{ControlBranch(g, cmd, std::nullopt, span, work)};
    bool threw = false;
    try {
      RequireCommandScope(f, pred_scope, work);
    } catch (const pypto::ValueError&) {
      threw = true;
    }
    assert(threw);
  };

  // Unproved divisor intersected with a pinned box or pinned opaque guard in both operand orders.
  expect_rejected(IntersectGuards(unproved, pinned_box));
  expect_rejected(IntersectGuards(pinned_box, unproved));
  expect_rejected(IntersectGuards(unproved, pinned_opaque));
  expect_rejected(IntersectGuards(pinned_opaque, unproved));

  // Identical-expression shortcut must also preserve pinning and reject unqualified arithmetic in both orders.
  const auto pinned_same =
      RadixBoxGuard::ExactCutFallback(unproved_expr, {x.get(), d.get()}, /*qualified=*/true);
  expect_rejected(IntersectGuards(unproved, pinned_same));
  expect_rejected(IntersectGuards(pinned_same, unproved));
}

}  // namespace

int main() {
  CheckOriginalVisitFrameWidth();
  TestOriginalVisitComplementsRequireMatchingIntegerOperands();
  TestSingletonVisitKeepsOnlyItsMask();
  TestStackedControlGrowthBudget();
  TestUnevenWorkerVisitPhases();
  TestBoolPredicateAndLoopParityAxes();
  TestPinnedToCutOptimizationAndMotionRefusal();
  TestExactFallbackWhenExceedingMaxGuardBoxes();
  TestPrepareAllocatedVisitScriptsPrefixSuffixFactoring();
  TestPrepareAllocatedVisitScriptsLoopLocalPredicate();
  TestIntersectGuardsPreservesUnqualifiedAndPinned();
  TestCRTIntersectExhaustive();
  TestBoxAlgebraAndTruthTables();
  TestSimplifyGivenAndLoweringShortcuts();
  TestLargeTripScalingAndIsFirstIteration();
  TestNormalizeNodesLatentBugAndNonAdjacent();
  TestScheduleCasesAndHashing();
  TestRepeatedGapDecision();
  TestExhaustiveCommandGuardsPreserveTheOrderedBody();
  TestLaunchBlockCommutationFence();
  TestRefactorAAuditFixes();
  return 0;
}
