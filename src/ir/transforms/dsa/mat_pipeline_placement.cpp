// Copyright (c) PyPTO Contributors. Licensed under CANN Open Software License Agreement Version 2.0.
#include "mat_pipeline_placement.h"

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
  return tile && tile->memory_space_ == space && tile->dtype_ == dtype &&
         tile->shape_.size() == 2 && Static(tile->shape_[0]) == rows && Static(tile->shape_[1]) == cols &&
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
      Static(loop->stop_) != (bf16 ? 256 : 512) || Static(loop->step_) != 2 * depth) return false;
  const auto& body = loop->body_->stmts_->stmts_;
  if (body.size() != 6 || (bf16 && loop->iter_args_.size() != 1)) return false;
  for (size_t i = 0; i < 2; ++i) {
    auto lhs = Def(body[2 * i]);
    auto rhs = Def(body[2 * i + 1]);
    auto mad = Def(body[4 + i]);
    if (!IsOp(lhs.call, "tile.extract") || !IsOp(rhs.call, "tile.extract") ||
        lhs.call->args_.size() != 4 || rhs.call->args_.size() != 4 ||
        lhs.call->args_[0] != x || rhs.call->args_[0] != weight ||
        !FullTile(lhs.result, MemorySpace::Left, rows, depth, dtype) ||
        !FullTile(rhs.result, MemorySpace::Right, depth, columns, dtype) ||
        !IsOp(mad.call, "tile.matmul_acc") || mad.call->args_.size() < 3 ||
        mad.call->args_[1] != lhs.result || mad.call->args_[2] != rhs.result) return false;
    if (bf16) {
      const auto input = i == 0 ? VarPtr(loop->iter_args_[0]) : Def(body[4]).result;
      if (mad.call->args_[0] != input ||
          !FullTile(mad.result, MemorySpace::Acc, rows, columns, DataType::FP32)) return false;
    }
  }
  return !bf16 || loop->body_->yield_values_[0] == Def(body[5]).result;
}

class MatPipelines final : public IRVisitor {
 public:
  MatPipelines(const AllocationPlan& plan, const PreparedProblem& prepared,
               const dsa::DsaSolution& solution, size_t mat_count)
      : plan_(plan), prepared_(prepared), solution_(solution), mat_count_(mat_count) {}
  std::vector<Pair> pairs;
  std::optional<Slice> tail;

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
  bool MatchExtractSlots(const std::array<ForStmtPtr, 2>& loops, bool wide) const {
    std::array<std::set<uint64_t>, 2> slots;
    std::array<uint64_t, 2> left{};
    for (const auto& loop : loops) {
      for (size_t j = 0; j < 4; ++j) {
        const auto* root = AllocationRoot(Def(loop->body_->stmts_->stmts_[j]).result);
        auto it = prepared_.buffer_id_by_base.find(root);
        if (!root || it == prepared_.buffer_id_by_base.end()) return false;
        const auto* offset = solution_.Find(it->second);
        const uint64_t bytes = (j % 2 == 0 ? (wide ? 32 : 8) : 16) * 1024;
        if (!offset || *offset % bytes || prepared_.strict_problem.buffers[it->second].size != bytes) {
          return false;
        }
        if (wide && j % 2 == 0) {
          if (loop == loops[1]) {
            if (*offset != left[j / 2]) return false;
            continue;
          }
          left[j / 2] = *offset;
        }
        if (!slots[j % 2].insert(*offset).second) return false;
      }
    }
    return true;
  }

  struct Bf16Stage {
    Slice slice;
    Stage tag;
    ExprPtr activation;
    ExprPtr weight;
  };

  std::optional<Bf16Stage> ReadBf16Stage(const Definition& x, const Definition& w,
                                         const ForStmtPtr& inner, const ExprPtr& acc,
                                         const Definition* view = nullptr) const {
    const int64_t rows = view ? 256 : 128;
    const int64_t columns = view ? 128 : 256;
    if (!IsOp(x.call, "tile.load") || !IsOp(w.call, "tile.load") ||
        x.call->args_.empty() || w.call->args_.empty() ||
        !FullTile(x.result, MemorySpace::Mat, rows, 256, DataType::BF16) ||
        !FullTile(w.result, MemorySpace::Mat, columns, 256, DataType::BF16)) return {};
    auto stage = SingleStage(x.call);
    if (view && (!IsOp(view->call, "tile.transpose_view") || view->call->args_.size() != 1 ||
                 view->call->args_[0] != w.result || SingleStage(view->call) != stage ||
                 !FullTile(view->result, MemorySpace::Mat, 256, columns, DataType::BF16) ||
                 AllocationRoot(view->result) != AllocationRoot(w.result))) return {};
    if (!ConsumesSlice(inner, x.result, view ? view->result : w.result, rows, columns, DataType::BF16) ||
        inner->iter_args_[0]->initValue_ != acc) return {};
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
    if (loop->kind_ != ForKind::Sequential || Static(loop->start_) != 0 ||
        (step != 2 && step != 512) || Static(loop->stop_) < 2 * step || Static(loop->stop_) % step ||
        loop->iter_args_.size() != 1) return;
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
    auto first = ReadBf16Stage(Def(body[2]), Def(body[3]), left, loop->iter_args_[0], wide ? &view0 : nullptr);
    if (!first || first->tag.second != 0) return;
    auto second = ReadBf16Stage(Def(body[4]), Def(body[5]), right, left->return_vars_[0],
                                wide ? &view1 : nullptr);
    if (!second || second->tag != Stage{first->tag.first, 1} ||
        first->activation != second->activation || first->weight != second->weight ||
        loop->body_->yield_values_[0] != right->return_vars_[0] ||
        !MatchExtractSlots({left, right}, wide)) return;

    // An unpaired final K slice must immediately follow the paired loop,
    // consume its result and load from the same two input tensors.
    if (mat_count_ == 6) {
      if (siblings.size() - index < 4) return;
      auto last = ReadBf16Stage(Def(siblings[index + 1]), Def(siblings[index + 2]),
                                As<ForStmt>(siblings[index + 3]), loop->return_vars_[0]);
      if (!last || last->tag.second != 0 || last->tag.first == first->tag.first ||
          last->activation != first->activation || last->weight != first->weight) return;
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
    if (loop->kind_ == ForKind::Sequential && Static(loop->start_) == 0 &&
        (step == 1024 || step == 2) && Static(loop->stop_) >= 2 * step) {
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
          !FullTile(x.result, MemorySpace::Mat, rows, 512)) return;
      const auto bytes = static_cast<uint64_t>(rows) * 512;
      const auto x_id = Buffer(x.result, bytes);
      if (!x_id) return;
      pair[i] = {*x_id, {}, bytes};
      for (size_t j = 0; j < projections; ++j) {
        const auto w = Def(body[base + 1 + j]);
        const auto pos = views + 2 * (i * projections + j);
        const auto view = Def(body[pos]);
        if (!IsOp(w.call, "tile.load") || w.call->args_.empty() ||
            !IsOp(view.call, "tile.transpose_view") || view.call->args_.size() != 1 ||
            view.call->args_[0] != w.result || SingleStage(w.call) != stage ||
            SingleStage(view.call) != stage || !FullTile(w.result, MemorySpace::Mat, columns, 512) ||
            !FullTile(view.result, MemorySpace::Mat, 512, columns) ||
            AllocationRoot(view.result) != AllocationRoot(w.result) ||
            !ConsumesSlice(As<ForStmt>(body[pos + 1]), x.result, view.result, rows, columns)) return;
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
  const dsa::DsaSolution& solution_;
  size_t mat_count_;
};

// Count coincident bytes of corresponding operands, including tiles that
// straddle the half boundary. Wide BF16 projections benefit from separating
// both operands and keeping each activation with its own transposed weight.
uint64_t SameHalfBytes(const Pair& pair, const dsa::DsaSolution& solution) {
  const bool wide = pair[0].activation_bytes == kStageBytes;
  auto lower = [&](dsa::BufferId id, uint64_t bytes) {
    const auto start = solution.offsets.at(id);
    return start >= kHalf ? uint64_t{0} : std::min(bytes, kHalf - start);
  };
  auto shared_bytes = [&](dsa::BufferId a, dsa::BufferId b, uint64_t size) {
    const auto x = lower(a, size), y = lower(b, size);
    return size - (std::max(x, y) - std::min(x, y));
  };
  uint64_t shared = wide ? shared_bytes(pair[0].activation, pair[1].activation, kStageBytes) : 0;
  const auto bytes = wide ? kStageBytes / 2 : kStageBytes / pair[0].weights.size();
  for (size_t j = 0; j < pair[0].weights.size(); ++j) {
    shared += shared_bytes(pair[0].weights[j], pair[1].weights[j], bytes);
  }
  return shared;
}

}  // namespace

void RefineMatPipelinePlacement(const FunctionPtr& func, const AllocationPlan& plan,
                                const PreparedProblem& prepared, const dsa::DsaProblem& problem,
                                dsa::DsaResult& result) {
  const auto mat_count = std::count_if(problem.buffers.begin(), problem.buffers.end(),
                                       [](const auto& b) { return b.pool == kMatPool; });
  if (mat_count != 4 && mat_count != 6 && mat_count != 8) return;
  for (const auto& pool : problem.pools) {
    if (pool.id == kMatPool && (pool.capacity != 2 * kHalf || !pool.reserved_ranges.empty())) return;
  }
  MatPipelines matched(plan, prepared, *result.solution, mat_count);
  matched.VisitStmt(func->body_);
  // One pipeline or two mutually exclusive projections. Reject untracked
  // occupants, repeated roots and mixed already-split/unsplit layouts.
  std::set<dsa::BufferId> roots;
  for (const auto& pair : matched.pairs) {
    if (!SameHalfBytes(pair, *result.solution)) return;
    for (const auto& slice : pair) {
      if (!roots.insert(slice.activation).second) return;
      for (auto weight : slice.weights) {
        if (!roots.insert(weight).second) return;
      }
    }
  }
  if (matched.tail) {
    if (matched.pairs.size() != 1 || !roots.insert(matched.tail->activation).second ||
        !roots.insert(matched.tail->weights.front()).second) return;
  }
  if (roots.size() != static_cast<size_t>(mat_count)) return;

  // Two 32 KiB Right operands per stage can force relaxation in L0B.
  // Only MAT separation matters here. Keep every such separation intact
  // even when an independent pool exhausted its strict capacity.
  std::vector<dsa::Separation> stages;
  for (const auto& pair : prepared.pipeline_pairs) {
    if (roots.count(pair.first)) stages.push_back(pair);
  }
  if (dsa::CountOverlappingPairs(problem, *result.solution, stages)) return;

  // A local move of W1 alone would collide with X0. Offer coordinated
  // proposals for every branch, then validate the whole solution. Rank
  // ordinary reuse cost first, coincident weight bytes next, and peak last.
  auto score = [&](const dsa::DsaSolution& solution, const dsa::ObjectiveValue& objective) {
    uint64_t shared = 0;
    for (const auto& pair : matched.pairs) shared += SameHalfBytes(pair, solution);
    // Let the first tail DMA start while paired MAT reads can still be active.
    // Its weight DMA may still wait for the old weight storage to be released.
    bool tail_overlap = false;
    if (matched.tail) {
      const auto begin = solution.offsets.at(matched.tail->activation);
      const auto end = begin + matched.tail->activation_bytes;
      for (const auto& stage : matched.pairs.front()) {
        const auto a = solution.offsets.at(stage.activation);
        const auto b = solution.offsets.at(stage.weights.front());
        tail_overlap |= (begin < a + stage.activation_bytes && a < end) ||
                        (begin < b + kStageBytes && b < end);
      }
    }
    return std::make_tuple(objective.reuse_cost, shared, tail_overlap, objective.total_peak);
  };
  for (uint64_t first : {uint64_t{0}, kHalf}) {
    for (uint64_t x : {kStageBytes, kHalf + kStageBytes}) {
      const bool wide = matched.pairs.front()[0].activation_bytes == kStageBytes;
      if (wide && x != first + kStageBytes) continue;
      auto candidate = *result.solution;
      for (const auto& pair : matched.pairs) {
        if (wide) {
          // One complete stage per half. Never cross the two weights.
          for (size_t i = 0; i < 2; ++i) {
            const auto base = i == 0 ? first : kHalf - first;
            candidate.offsets.at(pair[i].activation) = base;
            candidate.offsets.at(pair[i].weights.front()) = base + kStageBytes;
          }
          continue;
        }
        const auto bytes = kStageBytes / pair[0].weights.size();
        for (size_t j = 0; j < pair[0].weights.size(); ++j) {
          candidate.offsets.at(pair[0].weights[j]) = first + j * bytes;
          candidate.offsets.at(pair[1].weights[j]) = kHalf - first + j * bytes;
        }
        candidate.offsets.at(pair[0].activation) = x;
        candidate.offsets.at(pair[1].activation) = x + pair[0].activation_bytes;
      }
      if (matched.tail) {
        // The compact pair fills 384 KiB. Use the other 64 KiB activation
        // interval above it, keeping the final weight at its original address.
        candidate.offsets.at(matched.tail->activation) = 3 * kStageBytes;
      }
      if (!dsa::ValidateSolution(problem, candidate).empty()) continue;
      if (dsa::CountOverlappingPairs(problem, candidate, stages)) continue;
      auto objective = dsa::EvaluateObjective(problem, candidate);
      if (score(candidate, objective) < score(*result.solution, result.objective)) {
        result.solution = std::move(candidate);
        result.objective = std::move(objective);
      }
    }
  }
}

}  // namespace pypto::ir::dsa_adapter
