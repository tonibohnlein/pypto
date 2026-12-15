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
#include "mat_pipeline_recognizer.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/type_inference.h"

namespace pypto::ir::dsa_adapter {
namespace {

// A2/A3 measurements cover two 128 KiB operands in a 512 KiB MAT.
// The half boundary is an empirical address feature, not a physical bank ID.
constexpr uint64_t kStageBytes = 128 * 1024;
constexpr uint64_t kHalf = 2 * kStageBytes;
constexpr auto kMatPool = static_cast<dsa::PoolId>(MemorySpace::Mat);
using Stage = std::pair<int32_t, int32_t>;

struct Slice {
  dsa::BufferId activation;
  std::vector<dsa::BufferId> weights;
  uint64_t activation_bytes;
};
using Pair = std::array<Slice, 2>;

struct Definition {
  VarPtr result;
  CallPtr call;
};

Definition Def(const StmtPtr& stmt) {
  auto assign = As<AssignStmt>(stmt);
  if (!assign) return {};
  return {assign->var_, As<Call>(assign->value_)};
}

int64_t Static(const ExprPtr& value) {
  auto c = As<ConstInt>(value);
  return c ? c->value_ : -1;
}

bool FullTile(const VarPtr& var, MemorySpace space, int64_t rows, int64_t cols,
              DataType dtype = DataType::INT8) {
  auto tile = var ? As<TileType>(var->GetType()) : nullptr;
  return tile && tile->memory_space_ == space && tile->dtype_ == dtype && tile->shape_.size() == 2 &&
         Static(tile->shape_[0]) == rows && Static(tile->shape_[1]) == cols &&
         AreExprVectorsEqual(GetValidShape(tile), tile->shape_);
}

const Var* AllocationRoot(const VarPtr& var) {
  auto tile = As<TileType>(var->GetType());
  if (!tile || !tile->memref_) return nullptr;
  auto ref = GetDefinedMemRef(tile);
  if (ref->slot_count_ != 1 || ref->slot_index_ || ref->is_pinned_ || Static(ref->byte_offset_) != 0) {
    return nullptr;
  }
  return ref->base_.get();
}

std::optional<Stage> SingleStage(const CallPtr& call) {
  const auto tags = ParsePipelineMembership(call->GetAttr<std::string>(kPipelineMembershipAttr, ""));
  if (tags.size() != 1) return {};
  return tags.front();
}

// Only match a straight-line pair of L0 extractions followed by both MADs.
// An intervening fence, different consumer or nested branch invalidates this
// evidence of concurrent refill. The weight may be a validated transpose view.
bool ConsumesSlice(const ForStmtPtr& loop, const VarPtr& x, const VarPtr& weight, int64_t rows,
                   int64_t columns, DataType dtype = DataType::INT8) {
  const bool bf16 = dtype == DataType::BF16;
  const int64_t depth = bf16 ? 8192 / columns : 32768 / columns;
  if (!loop || loop->kind_ != ForKind::Sequential || Static(loop->start_) != 0 ||
      Static(loop->stop_) != (bf16 ? 256 : 512) || Static(loop->step_) != 2 * depth)
    return false;
  const auto& body = loop->body_->stmts_->stmts_;
  if (body.size() != 6 || loop->iter_args_.size() != 1 || loop->return_vars_.size() != 1 ||
      loop->body_->yield_values_.size() != 1)
    return false;
  VarPtr acc = loop->iter_args_[0];
  const auto acc_dtype = bf16 ? DataType::FP32 : DataType::INT32;
  for (size_t i = 0; i < 2; ++i) {
    auto lhs = Def(body[2 * i]);
    auto rhs = Def(body[2 * i + 1]);
    auto mad = Def(body[4 + i]);
    if (!IsOp(lhs.call, "tile.extract") || !IsOp(rhs.call, "tile.extract") || lhs.call->args_.size() != 4 ||
        rhs.call->args_.size() != 4 || lhs.call->args_[0] != x || rhs.call->args_[0] != weight ||
        !FullTile(lhs.result, MemorySpace::Left, rows, depth, dtype) ||
        !FullTile(rhs.result, MemorySpace::Right, depth, columns, dtype) ||
        !IsOp(mad.call, "tile.matmul_acc") || mad.call->args_.size() < 3 || mad.call->args_[0] != acc ||
        mad.call->args_[1] != lhs.result || mad.call->args_[2] != rhs.result ||
        !FullTile(mad.result, MemorySpace::Acc, rows, columns, acc_dtype))
      return false;
    acc = mad.result;
  }
  return loop->body_->yield_values_[0] == acc;
}

class MatPipelines final : public IRVisitor {
 public:
  MatPipelines(const AllocationPlan& plan, const PreparedProblem& prepared, size_t mat_count)
      : plan_(plan), prepared_(prepared), mat_count_(mat_count) {}
  std::vector<Pair> pairs;
  std::optional<Slice> tail;
  std::vector<dsa::AddressPreference::Slot> slots;

 private:
  std::optional<dsa::BufferId> Buffer(const VarPtr& var, uint64_t bytes) const {
    const auto* root = AllocationRoot(var);
    if (!root || plan_.declared_allocation_sizes.count(root)) return {};
    const auto it = prepared_.buffer_id_by_base.find(root);
    if (it == prepared_.buffer_id_by_base.end()) return {};
    const auto& buffer = prepared_.strict_problem.buffers[it->second];
    if (buffer.pool != kMatPool || buffer.size != bytes) return {};
    return buffer.id;
  }

  // The 256-row projection fills Left with two 32 KiB extracts per stage.
  // Its two Left slots are reused in order. Right still has four distinct slots.
  bool MatchExtractSlots(const std::array<ForStmtPtr, 2>& loops, bool wide) {
    std::vector<dsa::AddressPreference::Slot> expected;
    for (size_t i = 0; i < loops.size(); ++i) {
      for (size_t j = 0; j < 4; ++j) {
        const auto* root = AllocationRoot(Def(loops[i]->body_->stmts_->stmts_[j]).result);
        const auto it = prepared_.buffer_id_by_base.find(root);
        if (!root || it == prepared_.buffer_id_by_base.end()) return false;
        const auto& buffer = prepared_.strict_problem.buffers[it->second];
        const uint64_t bytes = (j % 2 == 0 ? (wide ? 32 : 8) : 16) * 1024;
        const auto space = j % 2 == 0 ? MemorySpace::Left : MemorySpace::Right;
        if (buffer.size != bytes || buffer.pool != static_cast<dsa::PoolId>(space)) return false;
        const bool shared = wide && j % 2 == 0;
        expected.push_back({buffer.id, (shared ? 0 : 2 * i) + j / 2});
      }
    }
    slots = std::move(expected);
    return true;
  }

  struct Bf16Stage {
    Slice slice;
    Stage tag;
    ExprPtr activation;
    ExprPtr weight;
  };

  std::optional<Bf16Stage> ReadBf16Stage(const Definition& x, const Definition& w, const ForStmtPtr& inner,
                                         const ExprPtr& acc, const Definition* view = nullptr) const {
    const int64_t rows = view ? 256 : 128;
    const int64_t columns = view ? 128 : 256;
    if (!IsOp(x.call, "tile.load") || !IsOp(w.call, "tile.load") || x.call->args_.empty() ||
        w.call->args_.empty() || !FullTile(x.result, MemorySpace::Mat, rows, 256, DataType::BF16) ||
        !FullTile(w.result, MemorySpace::Mat, columns, 256, DataType::BF16))
      return {};
    auto stage = SingleStage(x.call);
    if (view && (!IsOp(view->call, "tile.transpose_view") || view->call->args_.size() != 1 ||
                 view->call->args_[0] != w.result || SingleStage(view->call) != stage ||
                 !FullTile(view->result, MemorySpace::Mat, 256, columns, DataType::BF16) ||
                 AllocationRoot(view->result) != AllocationRoot(w.result)))
      return {};
    if (!ConsumesSlice(inner, x.result, view ? view->result : w.result, rows, columns, DataType::BF16) ||
        inner->iter_args_[0]->initValue_ != acc)
      return {};
    const uint64_t activation_bytes = rows * 512;
    auto a = Buffer(x.result, activation_bytes);
    auto b = Buffer(w.result, columns * 512);
    if (!stage || SingleStage(w.call) != stage || !a || !b) return {};
    return Bf16Stage{{*a, {*b}, activation_bytes}, *stage, x.call->args_[0], w.call->args_[0]};
  }

  // Only accept a single full BF16 projection. With two separate projections sharing
  // L0 storage, the backend can drain completion credits after each K stage.
  void MatchBf16(const std::vector<StmtPtr>& siblings, size_t index, const ForStmtPtr& loop) {
    const auto& body = loop->body_->stmts_->stmts_;
    const auto step = Static(loop->step_);
    if (loop->kind_ != ForKind::Sequential || Static(loop->start_) != 0 || (step != 2 && step != 512) ||
        Static(loop->stop_) < 2 * step || Static(loop->stop_) % step || loop->iter_args_.size() != 1 ||
        loop->return_vars_.size() != 1 || loop->body_->yield_values_.size() != 1)
      return;
    const bool wide = body.size() == 10;
    if (wide ? mat_count_ != 4 : (step != 2 || body.size() != 8)) return;
    for (size_t i = 0; i < 2; ++i) {
      auto scalar = Def(body[i]);
      if (!scalar.result || scalar.call || !As<ScalarType>(scalar.result->GetType())) return;
    }
    // Two index computations and four loads, then two chained reductions.
    // The wider activation requires a transposed weight in each reduction.
    auto left = As<ForStmt>(body[wide ? 7 : 6]);
    auto right = As<ForStmt>(body.back());
    const auto view0 = wide ? Def(body[6]) : Definition{};
    const auto view1 = wide ? Def(body[8]) : Definition{};
    auto first =
        ReadBf16Stage(Def(body[2]), Def(body[3]), left, loop->iter_args_[0], wide ? &view0 : nullptr);
    if (!first || first->tag.second != 0) return;
    auto second =
        ReadBf16Stage(Def(body[4]), Def(body[5]), right, left->return_vars_[0], wide ? &view1 : nullptr);
    if (!second || second->tag != Stage{first->tag.first, 1} || first->activation != second->activation ||
        first->weight != second->weight || loop->body_->yield_values_[0] != right->return_vars_[0] ||
        !MatchExtractSlots({left, right}, wide))
      return;

    // An unpaired final K slice must immediately follow the paired loop,
    // consume its result and load from the same two input tensors.
    if (mat_count_ == 6) {
      if (siblings.size() - index < 4) return;
      auto last = ReadBf16Stage(Def(siblings[index + 1]), Def(siblings[index + 2]),
                                As<ForStmt>(siblings[index + 3]), loop->return_vars_[0]);
      if (!last || last->tag.second != 0 || last->tag.first == first->tag.first ||
          last->activation != first->activation || last->weight != first->weight)
        return;
      tail = last->slice;
    }
    pairs.push_back({first->slice, second->slice});
  }

  void VisitStmt_(const SeqStmtsPtr& seq) override {
    if (mat_count_ == 4 || mat_count_ == 6) {
      for (size_t i = 0; i < seq->stmts_.size(); ++i) {
        if (auto loop = As<ForStmt>(seq->stmts_[i])) MatchBf16(seq->stmts_, i, loop);
      }
    }
    IRVisitor::VisitStmt_(seq);
  }

  void VisitStmt_(const ForStmtPtr& loop) override {
    // Match within one actual loop, never across distinct guards or pipelines.
    const auto& body = loop->body_->stmts_->stmts_;
    const auto step = Static(loop->step_);
    if (loop->kind_ == ForKind::Sequential && Static(loop->start_) == 0 && (step == 1024 || step == 2) &&
        Static(loop->stop_) >= 2 * step) {
      // Index-based pipelines may compute two scalar K offsets before the DMAs.
      size_t start = 0;
      while (start < body.size() && start < 2) {
        const auto def = Def(body[start]);
        if (!def.result || def.call || !As<ScalarType>(def.result->GetType())) break;
        ++start;
      }
      const auto count = body.size() - start;
      if (count == 8 && start == 0 && step == 1024) Match(body, start, 1);
      if (count == 14) Match(body, start, 2);
    }
    IRVisitor::VisitStmt_(loop);
  }

  // Each stage loads X and either one 128 KiB weight or two 64 KiB weights.
  // Both loads of a projection must feed their own transposed MAD chains.
  void Match(const std::vector<StmtPtr>& body, size_t start, size_t projections) {
    Pair pair{};
    std::optional<Stage> first;
    ExprPtr activation;
    std::array<ExprPtr, 2> sources;
    const int64_t columns = 256 / projections;
    const size_t views = start + 2 * (1 + projections);
    for (size_t i = 0; i < 2; ++i) {
      const auto base = start + i * (1 + projections);
      const auto x = Def(body[base]);
      if (!IsOp(x.call, "tile.load") || x.call->args_.empty()) return;
      const auto stage = SingleStage(x.call);
      if (!stage || stage->second != static_cast<int32_t>(i)) return;
      if (i == 0) {
        first = stage;
        activation = x.call->args_[0];
      } else if (stage->first != first->first || activation != x.call->args_[0]) {
        return;
      }
      const auto tile = As<TileType>(x.result->GetType());
      if (!tile || tile->shape_.size() != 2) return;
      const auto rows = Static(tile->shape_[0]);
      if ((rows != 16 && rows != 32 && rows != 64) || (projections == 2 && rows != 16) ||
          !FullTile(x.result, MemorySpace::Mat, rows, 512))
        return;
      const auto bytes = static_cast<uint64_t>(rows) * 512;
      const auto x_id = Buffer(x.result, bytes);
      if (!x_id) return;
      pair[i] = {*x_id, {}, bytes};
      for (size_t j = 0; j < projections; ++j) {
        const auto w = Def(body[base + 1 + j]);
        const auto pos = views + 2 * (i * projections + j);
        const auto view = Def(body[pos]);
        if (!IsOp(w.call, "tile.load") || w.call->args_.empty() || !IsOp(view.call, "tile.transpose_view") ||
            view.call->args_.size() != 1 || view.call->args_[0] != w.result || SingleStage(w.call) != stage ||
            SingleStage(view.call) != stage || !FullTile(w.result, MemorySpace::Mat, columns, 512) ||
            !FullTile(view.result, MemorySpace::Mat, 512, columns) ||
            AllocationRoot(view.result) != AllocationRoot(w.result) ||
            !ConsumesSlice(As<ForStmt>(body[pos + 1]), x.result, view.result, rows, columns))
          return;
        if (i == 0) sources[j] = w.call->args_[0];
        if (sources[j] != w.call->args_[0] || (j && sources[0] == sources[j])) return;
        const auto weight = Buffer(w.result, kStageBytes / projections);
        if (!weight) return;
        pair[i].weights.push_back(*weight);
      }
    }
    if (pair[0].activation_bytes == pair[1].activation_bytes) pairs.push_back(pair);
  }

  const AllocationPlan& plan_;
  const PreparedProblem& prepared_;

  size_t mat_count_;
};

}  // namespace

void RecognizeMatPipeline(const FunctionPtr& func, const AllocationPlan& plan, PreparedProblem& prepared) {
  auto& problem = prepared.strict_problem;
  const auto mat_count = std::count_if(problem.buffers.begin(), problem.buffers.end(),
                                       [](const auto& b) { return b.pool == kMatPool; });
  if (mat_count != 4 && mat_count != 6 && mat_count != 8) return;
  for (const auto& pool : problem.pools) {
    if (pool.id == kMatPool && (pool.capacity != 2 * kHalf || !pool.reserved_ranges.empty())) return;
  }
  MatPipelines matched(plan, prepared, mat_count);
  matched.VisitStmt(func->body_);
  // Require exact coverage of the pool. Two independent INT8 projections
  // may share space when allowed by their lifetimes and hard constraints.
  std::set<dsa::BufferId> roots;
  for (const auto& pair : matched.pairs) {
    for (const auto& slice : pair) {
      if (!roots.insert(slice.activation).second) return;
      for (auto weight : slice.weights) {
        if (!roots.insert(weight).second) return;
      }
    }
  }
  if (matched.tail) {
    if (matched.pairs.size() != 1 || !roots.insert(matched.tail->activation).second ||
        !roots.insert(matched.tail->weights.front()).second)
      return;
  }
  if (roots.size() != static_cast<size_t>(mat_count)) return;

  dsa::AddressPreference preference;
  preference.boundary = kHalf;
  preference.slots = std::move(matched.slots);
  // If another pool requires relaxation, only give credit to layouts
  // that retain the original MAT stage separations.
  for (const auto& pair : prepared.pipeline_pairs) {
    if (roots.count(pair.first)) preference.required_disjoint.push_back(pair);
  }
  for (const auto& [first, second] : matched.pairs) {
    for (size_t i = 0; i < first.weights.size(); ++i) {
      preference.opposite_sides.push_back({first.weights[i], second.weights[i]});
    }
    if (first.activation_bytes == kStageBytes) {
      preference.opposite_sides.push_back({first.activation, second.activation});
    }
    if (matched.tail) {
      for (const auto* slice : {&first, &second}) {
        preference.avoid_overlap.push_back({matched.tail->activation, slice->activation});
        preference.avoid_overlap.push_back({matched.tail->activation, slice->weights.front()});
      }
    }
  }
  problem.address_preference = std::move(preference);
}
}  // namespace pypto::ir::dsa_adapter
