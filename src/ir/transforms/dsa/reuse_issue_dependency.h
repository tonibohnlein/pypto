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

#ifndef SRC_IR_TRANSFORMS_DSA_REUSE_ISSUE_DEPENDENCY_H_
#define SRC_IR_TRANSFORMS_DSA_REUSE_ISSUE_DEPENDENCY_H_

#include <any>
#include <cstddef>
#include <memory>
#include <unordered_set>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/type.h"

namespace pypto::ir::dsa_adapter::reuse_access {

class AccessAnalysis;
struct AccessEndpoint;
struct CountedLoop;

struct PrefetchSource {
  const Var* value = nullptr;
  const Var* storage = nullptr;
};

// Qualify the source before applying the caller's GM interference rule and
// walking its address definitions. Both phases use the same execution scope.
PrefetchSource ResolvePrefetchSource(const AccessAnalysis& analysis, const CountedLoop* loop,
                                     const CallPtr& load);
bool HasIndependentPrefetchAddress(const AccessAnalysis& analysis, const CountedLoop* loop,
                                   const CallPtr& load, const AccessEndpoint& incoming,
                                   const AccessEndpoint& outgoing, const Var* source);

// One budget is shared across operands, indices, guards and write-index scans.
// The caller supplies the visit domain and the available definitions. This
// walk proves SSA issue dependence; GM aliasing and asynchronous completion
// require separate evidence.
struct IssueDependency {
  size_t budget = 512;
  // Opt in only when the caller checks each scalar source against GM effects.
  bool track_tensor_indices = false;
  bool reaches_earlier_result = false;
  // Every unfenced pre-store load and every post-store load must be accounted
  // for. A null entry keeps an unrecognised base unresolved.
  std::unordered_set<const Var*> gm_load_bases;
  void RecordGmLoad(const CallPtr& load) {
    gm_load_bases.insert(load->args_.empty() ? nullptr : AsVarLike(load->args_[0]).get());
  }
  const char* blocker = nullptr;
  std::unordered_set<const Var*> active;

  void Block(const char* reason) {
    if (!blocker) blocker = reason;
  }

  template <typename Context>
  void Visit(const ExprPtr& expression, const Context& context) {
    if (!expression) {
      Block("unknown_missing_definition");
      return;
    }
    if (budget == 0) {
      Block("unknown_issue_budget");
      return;
    }
    --budget;
    if (const auto ref = AsVarLike(expression)) {
      if (ref.get() == context.earlier_result) {
        reaches_earlier_result = true;
        return;
      }
      if (As<IterArg>(expression)) {
        Block("unknown_loop_carried_value");
        return;
      }
      if (context.IsLoopInduction(ref.get())) return;
      if (context.IsParameter(ref.get())) {
        if (As<TileType>(ref->GetType())) {
          const auto stable = context.Stable(ref, budget);
          if (!stable || !*stable) Block(context.StabilityBlocker());
        }
        return;
      }
      if (!active.insert(ref.get()).second) {
        Block("unknown_ssa_cycle");
        return;
      }
      const auto definition = context.Definition(ref);
      const auto node = context.DefinitionNode(ref.get());
      if (!definition || !node) {
        Block("unknown_missing_definition");
      } else if (*node >= context.issue_node) {
        Block("unknown_non_dominating_definition");
      } else if (context.IsConditionalDefinition(ref.get())) {
        Block("unknown_conditional_definition");
      } else {
        if (As<TileType>(ref->GetType())) {
          const auto stable = context.Stable(ref, budget);
          if (!stable || !*stable) Block(context.StabilityBlocker());
        }
        const auto call = As<Call>(definition);
        if (IsOp(call, "tile.load") && *node < context.earlier_node) {
          // Issue order does not complete a load. Without an all-path fence,
          // a load from potentially aliased GM remains an independent unknown.
          if (!context.PredecessorLoadCompleted(*node)) RecordGmLoad(call);
        } else {
          Visit(definition, context);
        }
      }
      active.erase(ref.get());
      return;
    }
    if (As<ConstBool>(expression) || As<ConstInt>(expression) || As<ConstFloat>(expression)) return;
    if (const auto tuple = As<MakeTuple>(expression)) {
      for (const auto& item : tuple->elements_) {
        if (budget == 0) {
          Block("unknown_issue_budget");
          break;
        }
        Visit(item, context);
      }
      return;
    }
    if (track_tensor_indices) {
      if (const auto cast = As<Cast>(expression)) {
        Visit(cast->operand_, context);
        return;
      }
    }
    if (const auto binary = std::dynamic_pointer_cast<const BinaryExpr>(expression)) {
      Visit(binary->left_, context);
      Visit(binary->right_, context);
      return;
    }
    if (const auto unary = std::dynamic_pointer_cast<const UnaryExpr>(expression)) {
      Visit(unary->operand_, context);
      return;
    }
    if (const auto call = As<Call>(expression); call && call->op_) {
      // The current worker ID is a source scalar, not a GM load or a claim
      // that two different iterations execute on the same worker.
      if (IsOp(call, "tile.get_block_idx") && call->args_.empty() && call->kwargs_.empty() &&
          As<ScalarType>(call->GetType())) {
        return;
      }
      const bool load = IsOp(call, "tile.load") ||
                        (track_tensor_indices && IsOp(call, "tensor.read") && call->args_.size() == 2);
      const bool transparent = IsOp(call, "tile.move") || IsOp(call, "tile.extract") ||
                               IsOp(call, "tile.slice") || IsOp(call, "tile.reshape") ||
                               IsOp(call, "tile.reinterpret_view") || IsOp(call, "tile.transpose_view") ||
                               IsOp(call, "tile.set_validshape") || IsOp(call, "tensor.view") ||
                               IsOp(call, "tensor.reshape") || IsOp(call, "tensor.reinterpret_view");
      if (!load && !transparent) {
        Block(IsOp(call, "tile.create") ? "unknown_uninitialized_input" : "unknown_opaque_producer");
        // An opaque operation cannot prove independence, but its explicit
        // arguments can still prove a store-result dependency.
        for (const auto& argument : call->args_) {
          if (budget == 0) {
            Block("unknown_issue_budget");
            break;
          }
          Visit(argument, context);
        }
        return;
      }
      if (load) RecordGmLoad(call);
      // Expression-bearing attributes are not covered by the argument walk.
      for (const auto& [key, value] : call->kwargs_) {
        if (budget == 0) {
          Block("unknown_issue_budget");
          break;
        }
        --budget;
        static_cast<void>(key);
        if (std::any_cast<ExprPtr>(&value) || std::any_cast<std::vector<ExprPtr>>(&value)) {
          Block("unknown_expression_attribute");
        }
      }
      for (const auto& argument : call->args_) {
        if (budget == 0) {
          Block("unknown_issue_budget");
          break;
        }
        Visit(argument, context);
      }
      return;
    }
    Block("unknown_opaque_expression");
  }
};

}  // namespace pypto::ir::dsa_adapter::reuse_access
#endif  // SRC_IR_TRANSFORMS_DSA_REUSE_ISSUE_DEPENDENCY_H_
