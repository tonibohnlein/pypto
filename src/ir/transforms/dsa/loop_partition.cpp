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

#include "src/ir/transforms/dsa/loop_partition.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <unordered_set>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/ir/transforms/dsa/execution_native.h"
#include "src/ir/transforms/dsa/operation_effects.h"

namespace pypto::ir::dsa_adapter {
namespace {

using transform_utils::EvalConstInt;
constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
constexpr int64_t kMax = std::numeric_limits<int64_t>::max();

// Follow scalar copies without recursively expanding the SSA expression DAG.
ExprPtr Resolve(ExprPtr expr, const NativeExecution& native) {
  for (unsigned i = 0; i < 32; ++i) {
    const auto var = AsVarLike(expr);
    if (!var) break;
    const auto def = native.definitions.find(var.get());
    if (def == native.definitions.end()) break;
    expr = def->second;
  }
  return expr;
}

// Invert the required range through one-variable index arithmetic. Clamp
// every intermediate so a skipped visit cannot overflow a checked operation.
// For a modulo use, also pull the period back through any scale or division.
struct Domain {
  int64_t low;
  int64_t high;
  int64_t period = 1;
};

const Var* Trace(ExprPtr expr, const NativeExecution& native, Domain& domain, bool parameter = false) {
  for (unsigned i = 0; i < 32; ++i) {
    expr = Resolve(expr, native);
    if (const auto var = AsVarLike(expr)) {
      if (!parameter) return native.loop_indices.count(var.get()) ? var.get() : nullptr;
      if (!native.scalar_inputs.count(var.get()) || native.loop_indices.count(var.get())) return nullptr;
      const auto type = As<ScalarType>(var->GetType());
      return type && type->dtype_ == DataType::INDEX ? var.get() : nullptr;
    }
    const auto binary = As<BinaryExpr>(expr);
    if (!binary || GetScalarDtype(expr) != DataType::INDEX) return nullptr;
    auto constant = EvalConstInt(Resolve(binary->right_, native));
    expr = binary->left_;
    if (!constant && (As<Add>(binary) || As<Mul>(binary))) {
      constant = EvalConstInt(Resolve(binary->left_, native));
      expr = binary->right_;
    }
    if (!constant) return nullptr;
    const __int128 c = *constant;
    __int128 lo = domain.low;
    __int128 hi = domain.high;
    if (As<Add>(binary) || As<Sub>(binary)) {
      lo -= As<Add>(binary) ? c : -c;
      hi -= As<Add>(binary) ? c : -c;
    } else if (As<Mul>(binary) && c > 0) {
      lo = lo / c + (lo % c > 0);
      hi = hi / c - (hi % c < 0);
      domain.period /= std::gcd(domain.period, *constant);
    } else if (As<FloorDiv>(binary) && c > 0) {
      // Floor division by c maps [q*c, (q+1)*c) to q, including q < 0.
      // Cycle reuse additionally needs the footprint evaluator's
      // nonnegative dividend and a representable repetition period.
      lo *= c;
      hi = (hi + 1) * c - 1;
      if (!parameter) {
        lo = std::max<__int128>(0, lo);
        if (__builtin_mul_overflow(domain.period, *constant, &domain.period)) return nullptr;
      }
    } else {
      return nullptr;
    }
    lo = std::max<__int128>(kMin, lo);
    hi = std::min<__int128>(kMax, hi);
    // Keep tracing an empty preimage to verify the remaining expression
    // and identify the parameter whose domain is empty.
    domain.low = lo > hi ? 1 : static_cast<int64_t>(lo);
    domain.high = lo > hi ? 0 : static_cast<int64_t>(hi);
  }
  return nullptr;
}

// For ordinary ND DMA only the external address changes. Native GM alias
// analysis keeps a dynamic origin unknown, and the local footprint stays
// identical while the valid partition fits. Other uses require equality.
std::optional<int64_t> MaxOrigin(const CallPtr& call, size_t axis) {
  const bool store = IsOp(call, "tile.store");
  if (!(store || IsOp(call, "tile.load")) || call->args_.size() < 3 ||
      call->args_.size() > (store ? 3U : 4U) || call->GetKwarg<bool>("transpose", false))
    return std::nullopt;
  const auto gm = AsTensorTypeLike(call->args_[store ? 2 : 0]->GetType());
  if (!gm || gm->shape_.size() != 2 || !tensor_view_semantics::IsStaticContiguousTensor(*gm))
    return std::nullopt;
  const auto src = As<TileType>(call->args_[0]->GetType());
  const auto sizes = As<MakeTuple>(call->args_.back());
  const auto valid = store && src      ? GetValidShape(src)
                     : !store && sizes ? sizes->elements_
                                       : std::vector<ExprPtr>{};
  if (valid.size() != 2) return std::nullopt;
  const auto shape = EvalConstInt(gm->shape_[axis]);
  const auto count = EvalConstInt(valid[axis]);
  if (!shape || !count || *count <= 0 || *shape < *count) return std::nullopt;
  return *shape - *count;
}

}  // namespace

std::optional<IndexRange> ConstrainIndex(const ExprPtr& value, int64_t low, int64_t high,
                                         const NativeExecution& native) {
  Domain domain{low, high};
  const auto* parameter = Trace(value, native, domain, true);
  if (!parameter) return std::nullopt;
  return IndexRange{parameter, domain.low, domain.high};
}

LoopPartitions::LoopPartitions(const ExecutionControl& control, const NativeExecution& native)
    : diagnostics_(native.diagnostics) {
  for (const auto* iv : native.loop_indices) partitions_.try_emplace(iv);
  if (partitions_.empty()) return;

  const auto constrain = [&](const ExprPtr& value, Domain domain) {
    const auto* iv = Trace(value, native, domain);
    if (!iv) return false;
    auto& p = partitions_.at(iv);
    p.low = std::max(p.low, domain.low);
    p.high = std::min(p.high, domain.high);
    const auto factor = domain.period / std::gcd(p.period, domain.period);
    if (__builtin_mul_overflow(p.period, factor, &p.period)) p.period = 0;
    return true;
  };

  // A finite counted region can lose precision without making
  // subsequent independent instructions unreachable. Never assume
  // fallthrough across early returns, unproved schedules, a while loop
  // or DMA whose validity still depends on the path through the loop.
  std::vector<bool> falls_through(control.regions.size(), true);
  std::vector<EffectFlags> effects(control.regions.size());
  for (const auto& point : control.points) {
    if (As<ReturnStmt>(point.statement) || As<WhileStmt>(point.statement))
      falls_through[point.region] = false;
    for (const auto& edge : point.successors) {
      if (edge.kind == ControlEdge::Kind::Opaque) {
        falls_through[point.region] = false;
        effects[point.region].Merge(EffectFlags::Unknown());
      }
    }
    if (const auto loop = As<ForStmt>(point.statement)) {
      if (!EvalConstInt(loop->step_).value_or(0)) falls_through[point.region] = false;
    }
    if (!point.site) continue;
    const auto& coverage = native.coverage[*point.site];
    auto skipped = coverage.flags;
    // A modeled issue still needs dynamic alias, dependency and footprint
    // proofs. Skipping those checks cannot certify a bounded omission.
    const bool may_fail = skipped.events || skipped.gm || (skipped.local && !skipped.omitted);
    skipped.unsupported |= may_fail;
    effects[point.region].Merge(skipped);
    const auto call = As<Call>(native.sites[*point.site].operation);
    if (!call) {
      falls_through[point.region] = false;
    } else if (IsOp(call, "tile.load") || IsOp(call, "tile.store")) {
      auto offsets = call->args_.size() > 1 ? As<MakeTuple>(call->args_[1]) : nullptr;
      if (!offsets || offsets->elements_.size() != 2) {
        falls_through[point.region] = false;
        continue;
      }
      for (size_t axis = 0; axis < 2; ++axis) {
        const auto limit = MaxOrigin(call, axis);
        const auto origin = EvalConstInt(offsets->elements_[axis]);
        if (!limit || !origin || *origin < 0 || *origin > *limit) falls_through[point.region] = false;
      }
    }
  }
  for (size_t i = control.regions.size(); i-- > 1;) {
    const auto& region = control.regions[i];
    if (!falls_through[i]) falls_through[region.parent] = false;
    effects[region.parent].Merge(effects[i]);
    if (const auto loop = As<ForStmt>(region.owner)) {
      auto it = partitions_.find(loop->loop_var_.get());
      if (it != partitions_.end()) {
        it->second.effects = effects[i];
        it->second.continuation = falls_through[i] && EvalConstInt(loop->step_).value_or(0) != 0;
      }
    }
  }

  // Collect just the observable uses. An assignment of i*4 to a scalar
  // alias is harmless by itself. Each consumer decides which proof it needs.
  std::vector<ExprPtr> uses;
  const auto add = [&](const std::vector<ExprPtr>& args) {
    uses.insert(uses.end(), args.begin(), args.end());
  };
  for (const auto& point : control.points) {
    if (const auto branch = As<IfStmt>(point.statement)) {
      uses.push_back(branch->condition_);
    } else if (const auto loop = As<WhileStmt>(point.statement)) {
      uses.push_back(loop->condition_);
    } else if (const auto loop = As<ForStmt>(point.statement)) {
      uses.insert(uses.end(), {loop->start_, loop->stop_, loop->step_});
    }
    for (const auto& edge : point.successors) {
      for (const auto& binding : edge.bindings) uses.push_back(binding.second);
    }
  }
  for (const auto& site : native.sites) {
    for (const auto& slot : site.effects.slots) {
      uses.insert(uses.end(), {slot.binding, slot.read.condition, slot.write.condition});
    }
    const auto call = As<Call>(site.operation);
    if (!call) {
      // A Submit is opaque. Still account for its SSA dependencies.
      uses.push_back(site.operation);
      continue;
    }
    for (size_t i = 0; i < call->args_.size(); ++i) {
      const auto& arg = call->args_[i];
      const auto offsets = i == 1 ? As<MakeTuple>(arg) : nullptr;
      if (!offsets || offsets->elements_.size() != 2) {
        uses.push_back(arg);
        continue;
      }
      for (size_t axis = 0; axis < 2; ++axis) {
        const auto& origin = offsets->elements_[axis];
        const auto limit = MaxOrigin(call, axis);
        if (!limit || !constrain(origin, {0, *limit})) uses.push_back(origin);
      }
    }
  }

  // Visit each exact-use expression once. Descend through unsupported
  // expressions so they invalidate only the IVs that actually reach them.
  std::unordered_set<const Expr*> seen;
  while (!uses.empty()) {
    const auto expr = uses.back();
    uses.pop_back();
    if (!expr || !seen.insert(expr.get()).second) continue;
    if (const auto var = AsVarLike(expr)) {
      if (auto it = partitions_.find(var.get()); it != partitions_.end()) {
        it->second.period = 0;
      } else if (const auto type = As<ShapedType>(var->GetType())) {
        add(type->shape_);
        if (const auto tile = As<TileType>(type); tile && tile->tile_view_) {
          add(tile->tile_view_->valid_shape);
          add(tile->tile_view_->stride);
          uses.push_back(tile->tile_view_->start_offset);
        }
        if (const auto tensor = AsTensorTypeLike(type); tensor && tensor->tensor_view_) {
          add(tensor->tensor_view_->valid_shape);
          add(tensor->tensor_view_->stride);
        }
        if (type->memref_ && *type->memref_) {
          uses.push_back((*type->memref_)->byte_offset_);
          uses.push_back((*type->memref_)->slot_index_.value_or(nullptr));
        }
      } else if (const auto def = native.definitions.find(var.get()); def != native.definitions.end()) {
        uses.push_back(def->second);
      }
    } else if (const auto binary = As<BinaryExpr>(expr)) {
      const auto lhs = Resolve(binary->left_, native);
      const auto rhs = Resolve(binary->right_, native);
      if (As<FloorMod>(binary)) {
        const auto divisor = EvalConstInt(rhs);
        if (divisor && *divisor > 0 && constrain(lhs, {kMin, kMax, *divisor})) continue;
      }
      const bool equality = As<Eq>(binary) || As<Ne>(binary);
      const bool lower = As<Lt>(binary) || As<Ge>(binary);
      if (equality || lower || As<Le>(binary) || As<Gt>(binary)) {
        // i < c and i >= c change at c. The other inequalities change
        // at c + 1. Equality and inequality require both boundaries.
        const bool reversed = !EvalConstInt(rhs);
        const auto var = AsVarLike(reversed ? rhs : lhs);
        const auto value = EvalConstInt(reversed ? lhs : rhs);
        if (value && var && partitions_.count(var.get())) {
          auto& cuts = partitions_.at(var.get()).cuts;
          if (equality || lower != reversed) cuts.insert(*value);
          if ((equality || lower == reversed) && *value < kMax) cuts.insert(*value + 1);
          continue;
        }
      }
      uses.insert(uses.end(), {binary->left_, binary->right_});
    } else if (const auto unary = As<UnaryExpr>(expr)) {
      uses.push_back(unary->operand_);
    } else if (const auto tuple = As<MakeTuple>(expr)) {
      add(tuple->elements_);
    } else if (const auto item = As<TupleGetItemExpr>(expr)) {
      uses.push_back(item->tuple_);
    } else if (const auto call = As<Call>(expr)) {
      add(call->args_);
    } else if (const auto submit = As<Submit>(expr)) {
      add(submit->args_);
      add(submit->deps_);
      add(submit->resource_deps_);
      uses.insert(uses.end(), {submit->core_num_.value_or(nullptr), submit->predicate_.value_or(nullptr)});
    }
  }
}

bool LoopPartitions::HasContinuation(const Var* iv) const {
  auto it = partitions_.find(iv);
  return it != partitions_.end() && it->second.continuation;
}

EffectFlags LoopPartitions::Effects(const Var* iv) const {
  const auto it = partitions_.find(iv);
  return it == partitions_.end() ? EffectFlags::Unknown() : it->second.effects;
}

std::optional<int64_t> LoopPartitions::Boundary(const Var* iv, int64_t current, int64_t step,
                                                int64_t delta) const {
  const auto it = partitions_.find(iv);
  if (it == partitions_.end() || !step || !delta || (step > 0) != (delta > 0)) return std::nullopt;
  const auto& p = it->second;
  if (!p.period || delta % p.period || static_cast<__int128>(delta) % step || current < p.low ||
      current > p.high) {
    diagnostics_.Record(!p.period          ? "unsupported_partition"
                        : delta % p.period ? "incompatible_residue"
                                           : "partition_bounds");
    return std::nullopt;
  }

  // Cuts are inclusive on their upper side. With descending steps, the
  // transition occurs strictly below the cut. Use wide arithmetic even
  // for INT64_MIN and for strides which jump across several cut points.
  const auto next = p.cuts.upper_bound(current);
  if ((step > 0 && next != p.cuts.end()) || (step < 0 && next != p.cuts.begin())) {
    diagnostics_.Record("guard_cut", p.cuts.size());
  }
  const __int128 stride = step;
  __int128 last = step > 0 ? p.high : p.low;
  if (step > 0 && next != p.cuts.end()) last = std::min(last, static_cast<__int128>(*next) - 1);
  if (step < 0 && next != p.cuts.begin()) last = std::max(last, static_cast<__int128>(*std::prev(next)));
  const __int128 boundary = current + ((last - current) / stride + 1) * stride;
  return static_cast<int64_t>(std::clamp<__int128>(boundary, kMin, kMax));
}

}  // namespace pypto::ir::dsa_adapter
