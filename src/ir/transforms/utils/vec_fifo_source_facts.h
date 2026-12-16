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

#ifndef SRC_IR_TRANSFORMS_UTILS_VEC_FIFO_SOURCE_FACTS_H_
#define SRC_IR_TRANSFORMS_UTILS_VEC_FIFO_SOURCE_FACTS_H_

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/result_alias_utils.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/type.h"

namespace pypto::ir {

/// Rectangular Vec storage facts for the first operand of a move or FIFO push.
/// The index belongs to a single IR version. Neither a full TileType nor an
/// allocation on its own proves that the instruction may read every byte.
class VecFifoSourceFacts {
 public:
  struct Counts {
    size_t definitions = 0;
    size_t use_edges = 0;
    size_t full_dense_uses = 0;
    size_t state_updates = 0;
    size_t control_scopes = 0;
    size_t state_path_nodes = 0;
    size_t join_nodes = 0;
  };

  void Analyze(const StmtPtr& body, Counts* counts = nullptr, bool track_insert_windows = false) {
    VecFifoSourceFacts analysis;
    if (counts) *counts = {};
    analysis.counts_ = counts;
    analysis.track_insert_windows_ = track_insert_windows;
    BackingCount bound;
    bound.VisitStmt(body);
    if (bound.has_control_flow) {
      for (size_t remaining = bound.definitions; remaining != 0; remaining >>= 1) {
        ++analysis.storage_bits_;
      }
    }
    analysis.Walk(body);
    analysis.RemoveCarriedProofs();
    full_dense_sources_ = std::move(analysis.full_dense_sources_);
    for (const auto* call : analysis.unproven_uses_) full_dense_sources_.erase(call);
    initialized_insert_sources_.clear();
    for (const auto& [call, owner] : analysis.insert_uses_) {
      if (!analysis.unproven_uses_.count(call) && !analysis.unstable_insert_owners_.count(owner))
        initialized_insert_sources_.insert(call);
    }
    if (counts) counts->full_dense_uses = full_dense_sources_.size();
  }

  [[nodiscard]] bool HasFullDenseSource(const CallPtr& use) const {
    return full_dense_sources_.count(use.get()) != 0;
  }

  [[nodiscard]] bool HasStableInitializedInsertSource(const CallPtr& use) const {
    return initialized_insert_sources_.count(use.get()) != 0;
  }

  [[nodiscard]] const std::unordered_set<const Call*>& FullDenseSources() const {
    return full_dense_sources_;
  }

 private:
  using Window = std::vector<ExprPtr>;

  struct Handle {
    const Var* storage;
    const Var* owner;
    // Non-identity views still alias the storage for effects. Their address
    // map and independent descriptor are outside this rectangular proof.
    bool identity;
    // Only a direct transpose view can recover the owner's axes via TTRANS.
    bool transposed = false;
  };

  struct Storage {
    const Var* owner = nullptr;
    const Stmt* loop = nullptr;
    Window valid;
    Window initialized;
    bool full = false;
    bool owns_backing = true;
  };

  class BackingCount : public IRVisitor {
   public:
    size_t definitions = 0;
    bool has_control_flow = false;

   private:
    void VisitStmt_(const IfStmtPtr& stmt) override {
      has_control_flow = true;
      IRVisitor::VisitStmt_(stmt);
    }
    void VisitStmt_(const ForStmtPtr& stmt) override {
      has_control_flow = true;
      IRVisitor::VisitStmt_(stmt);
    }
    void VisitStmt_(const WhileStmtPtr& stmt) override {
      has_control_flow = true;
      IRVisitor::VisitStmt_(stmt);
    }
    void VisitStmt_(const AssignStmtPtr& assign) override {
      if (As<TileType>(assign->var_->GetType())) ++definitions;
    }
  };

  // Persistent sparse binary tree over the dense IDs of touched backings.
  // A branch reuses its entry root. Only changed paths are copied, and a meet
  // skips identical subtrees and remembers already-merged subtree pairs.
  struct TreeNode {
    size_t left = 0;
    size_t right = 0;
    size_t value = 0;
  };

  struct MeetKey {
    size_t first;
    size_t second;
    bool operator==(const MeetKey& other) const { return first == other.first && second == other.second; }
  };

  struct MeetHash {
    size_t operator()(const MeetKey& pair) const {
      return std::hash<size_t>{}(pair.first) ^ (std::hash<size_t>{}(pair.second) << 1);
    }
  };

  static bool Equivalent(const Window& lhs, const Window& rhs) {
    return tile_view_semantics::ShapeExprListsEquivalent(lhs, rhs);
  }

  const Handle* FindHandle(const ExprPtr& expr) const {
    const auto var = AsVarLike(expr);
    if (counts_ && var) ++counts_->use_edges;
    const auto it = handles_.find(var.get());
    return it == handles_.end() ? nullptr : &it->second;
  }

  const Storage* Lookup(const Var* key) const {
    if (storage_bits_ == 0) {
      const auto found = flat_states_.find(key);
      return found == flat_states_.end() ? nullptr : &found->second;
    }
    const auto id = storage_ids_.find(key);
    if (id == storage_ids_.end()) return nullptr;
    size_t node = state_;
    for (size_t bits = storage_bits_; node != 0 && bits != 0; --bits) {
      node = (id->second >> (bits - 1)) & 1 ? nodes_[node].right : nodes_[node].left;
    }
    return node != 0 ? &storage_[nodes_[node].value] : nullptr;
  }

  const Storage* FindStorage(const ExprPtr& expr, bool allow_outer_loop = false) const {
    const auto handle = FindHandle(expr);
    if (!handle || !handle->identity) return nullptr;
    const auto* storage = Lookup(handle->storage);
    return storage && storage->owner == handle->owner && (allow_outer_loop || storage->loop == loop_)
               ? storage
               : nullptr;
  }

  static const Var* StorageKey(const VarPtr& var, const TileType& type) {
    return type.memref_ && *type.memref_ ? (*type.memref_)->base_.get() : var.get();
  }

  static bool HasDenseAddresses(const TileType& type, TileLayout layout = TileLayout::row_major) {
    if (type.shape_.size() != 2) return false;
    const auto rows = As<ConstInt>(type.shape_[0]);
    const auto cols = As<ConstInt>(type.shape_[1]);
    if (!rows || rows->value_ <= 0 || !cols || cols->value_ <= 0) return false;
    const auto view = tile_view_semantics::GetEffectiveTileView(type);
    const bool row_major = layout == TileLayout::row_major;
    if (view.blayout != layout || view.slayout != TileLayout::none_box || view.compact != CompactMode::null ||
        (view.start_offset && !IsConstValue(view.start_offset, 0)) ||
        (!view.stride.empty() &&
         (view.stride.size() != 2 || !IsConstValue(view.stride[0], row_major ? cols->value_ : 1) ||
          !IsConstValue(view.stride[1], row_major ? 1 : rows->value_)))) {
      return false;
    }
    if (!type.memref_ || !*type.memref_) return true;
    const auto& ref = *type.memref_;
    const auto offset = As<ConstInt>(ref->byte_offset_);
    // A slot's pitch and base alignment have not been established here.
    return !ref->slot_index_ && offset && offset->value_ >= 0 && offset->value_ % 32 == 0;
  }

  size_t AddNode(TreeNode node) {
    nodes_.push_back(node);
    return nodes_.size() - 1;
  }

  size_t Update(size_t node, size_t key, size_t bits, size_t value) {
    if (counts_) ++counts_->state_path_nodes;
    if (bits == 0) return value == 0 ? 0 : AddNode({0, 0, value});
    auto children = nodes_[node];
    if ((key >> (bits - 1)) & 1) {
      children.right = Update(children.right, key, bits - 1, value);
    } else {
      children.left = Update(children.left, key, bits - 1, value);
    }
    if (!children.left && !children.right) return 0;
    return children.left == nodes_[node].left && children.right == nodes_[node].right ? node
                                                                                      : AddNode(children);
  }

  void SetStorage(const Var* key, Storage state) {
    if (counts_) ++counts_->state_updates;
    if (storage_bits_ == 0) {
      if (state.owner) {
        flat_states_.insert_or_assign(key, std::move(state));
      } else {
        flat_states_.erase(key);
      }
      return;
    }
    if (!state.owner) {
      if (const auto id = storage_ids_.find(key); id != storage_ids_.end()) {
        state_ = Update(state_, id->second, storage_bits_, 0);
      }
      return;
    }
    const auto id = storage_ids_.try_emplace(key, storage_ids_.size()).first->second;
    storage_.push_back(std::move(state));
    state_ = Update(state_, id, storage_bits_, storage_.size() - 1);
  }

  static Window Intersect(const Window& lhs, const Window& rhs) {
    if (Equivalent(lhs, rhs)) return lhs;
    if (lhs.size() != rhs.size()) return {};
    Window result;
    for (size_t i = 0; i < lhs.size(); ++i) {
      if (AreExprsEqual(lhs[i], rhs[i])) {
        result.push_back(lhs[i]);
        continue;
      }
      const auto a = As<ConstInt>(lhs[i]);
      const auto b = As<ConstInt>(rhs[i]);
      if (!a || !b) return {};
      result.push_back(a->value_ <= b->value_ ? lhs[i] : rhs[i]);
    }
    return result;
  }

  size_t MeetLeaf(size_t left, size_t right) {
    const auto& lhs = storage_[nodes_[left].value];
    const auto& rhs = storage_[nodes_[right].value];
    if (lhs.owner != rhs.owner || lhs.loop != rhs.loop) return 0;
    Storage common = lhs;
    if (!Equivalent(lhs.valid, rhs.valid)) common.valid.clear();
    if (!lhs.full) {
      if (!rhs.full) common.initialized = Intersect(lhs.initialized, rhs.initialized);
    } else if (!rhs.full) {
      common.initialized = rhs.initialized;
    }
    common.full = lhs.full && rhs.full;
    const auto equal = [&](const Storage& state) {
      return common.full == state.full && Equivalent(common.valid, state.valid) &&
             (common.full || Equivalent(common.initialized, state.initialized));
    };
    if (equal(lhs)) return left;
    if (equal(rhs)) return right;
    storage_.push_back(std::move(common));
    return AddNode({0, 0, storage_.size() - 1});
  }

  size_t Meet(size_t left, size_t right) {
    if (left == right) return left;
    if (!left || !right) return 0;
    const MeetKey key{std::min(left, right), std::max(left, right)};
    if (const auto found = meets_.find(key); found != meets_.end()) {
      return found->second;
    }
    if (counts_) ++counts_->join_nodes;
    const auto lhs = nodes_[left];
    const auto rhs = nodes_[right];
    size_t result;
    if (lhs.value) {
      result = MeetLeaf(left, right);
    } else {
      const auto a = Meet(lhs.left, rhs.left);
      const auto b = Meet(lhs.right, rhs.right);
      if (!a && !b) {
        result = 0;
      } else if (a == lhs.left && b == lhs.right) {
        result = left;
      } else if (a == rhs.left && b == rhs.right) {
        result = right;
      } else {
        result = AddNode({a, b, 0});
      }
    }
    meets_.emplace(key, result);
    if (result && result != left && result != right) {
      // Intersection is idempotent. A single-arm effect nested in many
      // branches must not re-walk the same changed subtrees at each join.
      meets_.emplace(MeetKey{std::min(left, result), std::max(left, result)}, result);
      meets_.emplace(MeetKey{std::min(right, result), std::max(right, result)}, result);
    }
    return result;
  }

  void Forget(const ExprPtr& expr) {
    if (const auto handle = FindHandle(expr)) {
      MarkInsertBackingUnstable(*handle);
      SetStorage(handle->storage, {});
    } else if (const auto tuple = As<MakeTuple>(expr)) {
      for (const auto& element : tuple->elements_) Forget(element);
    } else if (const auto item = As<TupleGetItemExpr>(expr)) {
      Forget(item->tuple_);
    }
  }

  void MarkInsertBackingUnstable(const Handle& handle) {
    if (track_insert_windows_) unstable_insert_owners_.insert(handle.owner);
  }

  static bool Contains(const Window& outer, const Window& inner) {
    if (outer.empty() || outer.size() != inner.size()) return false;
    for (size_t axis = 0; axis < inner.size(); ++axis) {
      if (AreExprsEqual(outer[axis], inner[axis])) continue;
      const auto bound = As<ConstInt>(outer[axis]);
      const auto extent = As<ConstInt>(inner[axis]);
      if (!bound || !extent || extent->value_ < 0 || extent->value_ > bound->value_) return false;
    }
    return true;
  }

  bool HasInitializedWindow(const ExprPtr& value) const {
    const auto type = As<TileType>(value->GetType());
    if (!type) return false;
    const auto window = tile_view_semantics::GetEffectiveTileView(*type).valid_shape;
    const auto state = FindStorage(value);
    return state && Equivalent(state->valid, window) && (state->full || Contains(state->initialized, window));
  }

  bool InitializesResult(const CallPtr& call, const OpRegistryEntry& entry, const Window& output) const {
    // Transfers from GM and FIFO slots establish the incoming data window.
    // MAD establishes its Acc result before a later cross-core transfer.
    if (IsOp(call, "tile.load") || op_predicates::IsTPop(call) || IsOp(call, "tile.matmul")) {
      return true;
    }
    if (IsOp(call, "tile.row_max") || IsOp(call, "tile.row_sum")) {
      if (call->args_.empty() || !HasInitializedWindow(call->args_[0])) return false;
      const auto type = As<TileType>(call->args_[0]->GetType());
      if (!type || type->shape_.size() != 2 || output.size() != 2) return false;
      const auto view = tile_view_semantics::GetEffectiveTileView(*type);
      return view.valid_shape.size() == 2 && AreExprsEqual(view.valid_shape[0], output[0]) &&
             AreExprsEqual(view.valid_shape[1], type->shape_[1]) && IsConstValue(output[1], 1);
    }
    auto data = entry.GetPointwiseValidityArgs();
    if (IsOp(call, "tile.move")) data.insert(0);
    if (data.empty() || output.size() != 2 ||
        entry.GetExecutionMemoryAccessEvidence() != ExecutionMemoryAccessEvidence::Functional) {
      return false;
    }
    for (size_t index : data) {
      if (index >= call->args_.size()) return false;
      const auto& operand = call->args_[index];
      const auto tile = As<TileType>(operand->GetType());
      if (!tile) continue;  // Scalar argument.
      const auto valid = tile_view_semantics::GetEffectiveTileView(*tile).valid_shape;
      if (tile->shape_.size() != 2 || valid.size() != 2 || !HasInitializedWindow(operand)) return false;
      for (size_t d = 0; d < 2; ++d) {
        if (!AreExprsEqual(valid[d], output[d]) &&
            !(IsConstValue(tile->shape_[d], 1) && IsConstValue(valid[d], 1) && !IsOp(call, "tile.cast") &&
              !IsOp(call, "tile.move"))) {
          return false;
        }
      }
    }
    return true;
  }

  void RecordUse(const CallPtr& call) {
    if (call->args_.empty() || (!IsOp(call, "tile.move") && !op_predicates::IsTPush(call))) return;
    const auto& source = call->args_[0];
    const auto type = As<TileType>(source->GetType());
    const auto state = FindStorage(source);
    const auto backing = state ? As<TileType>(state->owner->GetType()) : nullptr;
    if (type && type->memory_space_ == MemorySpace::Vec && backing && state->owns_backing && state->full &&
        type->dtype_ == backing->dtype_ && Equivalent(type->shape_, backing->shape_) &&
        HasDenseAddresses(*backing) && Equivalent(type->shape_, state->valid) &&
        Equivalent(type->shape_, tile_view_semantics::GetEffectiveTileView(*type).valid_shape) &&
        HasDenseAddresses(*type)) {
      full_dense_sources_.insert(call.get());
      if (loop_) loop_uses_.push_back({call.get(), state->owner, position_});
    } else if (type && type->memory_space_ == MemorySpace::Vec) {
      // A Call node may be shared by statements with different reaching
      // facts. A pointer alone can only carry a proof common to all uses.
      unproven_uses_.insert(call.get());
    }
  }

  void RecordInsertUse(const CallPtr& call) {
    if (!track_insert_windows_ || !IsOp(call, "tile.assemble") || call->args_.size() != 3) return;
    const auto& source = call->args_[1];
    const auto var = AsVarLike(source);
    const auto type = As<TileType>(source->GetType());
    const auto state = FindStorage(source);
    if (!type || type->memory_space_ != MemorySpace::Vec) return;
    if (!state || !state->owns_backing || state->owner != var.get() || type->memref_ ||
        !HasDenseAddresses(*type) || !HasInitializedWindow(source)) {
      unproven_uses_.insert(call.get());
      return;
    }
    insert_uses_.emplace(call.get(), state->owner);
    if (loop_) loop_uses_.push_back({call.get(), state->owner, position_});
  }

  void RecordEffects(const CallPtr& call) {
    const auto& registry = OpRegistry::GetInstance();
    const auto* entry =
        registry.IsRegistered(call->op_->name_) ? &registry.GetEntry(call->op_->name_) : nullptr;
    for (size_t arg = 0; arg < call->args_.size(); ++arg) {
      const auto& operand = call->args_[arg];
      // The insert reads its Vec source. Only destination argument zero
      // changes. The general op registry records the destination effect.
      if (track_insert_windows_ && arg == 1 && IsOp(call, "tile.assemble")) continue;
      if (entry && entry->GetIRStage() == OpIRStage::Functional && entry->HasDeclaredArgEffect(arg)) {
        if (ArgEffectWrites(entry->GetArgEffect(arg, call->kwargs_))) Forget(operand);
      } else if (!entry ||
                 (entry->GetExecutionMemoryAccessEvidence() != ExecutionMemoryAccessEvidence::Functional &&
                  entry->GetExecutionMemoryAccessEvidence() != ExecutionMemoryAccessEvidence::NoAccess &&
                  !IsOp(call, "tile.fillpad") && !IsOp(call, "tile.store") &&
                  !(arg == 0 && (IsOp(call, "tile.row_max") || IsOp(call, "tile.row_sum"))) &&
                  !op_predicates::IsTPush(call))) {
        Forget(operand);
      }
    }
  }

  // A DN load followed by a row-major view and TTRANS produces a fresh
  // dense tile. Check the reaching storage before processing scratch effects.
  // A view alone never certifies a full write, even on a square tile.
  bool TransposesFullView(const CallPtr& call, const TileType& result) const {
    if (!IsOp(call, "tile.transpose") || call->args_.size() < 3 || !IsConstValue(call->args_[1], 0) ||
        !IsConstValue(call->args_[2], 1) || !HasDenseAddresses(result)) {
      return false;
    }
    const auto& input = call->args_[0];
    const auto handle = FindHandle(input);
    if (!handle || !handle->transposed) return false;
    const auto state = Lookup(handle->storage);
    if (!state || state->owner != handle->owner || state->loop != loop_ || !state->full) return false;
    const auto tile = As<TileType>(input->GetType());
    const auto owner = As<TileType>(state->owner->GetType());
    return owner && tile && HasDenseAddresses(*owner, TileLayout::col_major) &&
           owner->dtype_ == result.dtype_ && Equivalent(owner->shape_, result.shape_) &&
           Equivalent(state->valid, owner->shape_) && HasDenseAddresses(*tile) &&
           Equivalent(tile_view_semantics::GetEffectiveTileView(*tile).valid_shape, tile->shape_) &&
           Equivalent(tile_view_semantics::GetEffectiveTileView(result).valid_shape, result.shape_);
  }

  void RecordCall(const CallPtr& call, const VarPtr& result = nullptr) {
    RecordUse(call);
    RecordInsertUse(call);
    const auto type = result ? As<TileType>(result->GetType()) : nullptr;
    const auto alias_index = ResultAliasedArgIndex(call);
    const bool view = op_predicates::IsBufferAliasingViewOp(call->op_->name_);
    const bool update = IsOp(call, "tile.set_validshape");
    const bool full_transpose = type && TransposesFullView(call, *type);
    const bool fill_has_data =
        IsOp(call, "tile.fillpad") && !call->args_.empty() && HasInitializedWindow(call->args_[0]);
    if (update && call->args_.size() == 3) {
      const auto handle = FindHandle(call->args_[0]);
      if (handle) MarkInsertBackingUnstable(*handle);
      if (const auto old = FindStorage(call->args_[0], /*allow_outer_loop=*/true)) {
        auto state = *old;
        state.valid = {call->args_[1], call->args_[2]};
        SetStorage(handle->storage, std::move(state));
      } else if (handle) {
        Forget(call->args_[0]);
      }
    } else if (!(view && !alias_index)) {
      RecordEffects(call);
    }
    if (!type) return;
    if (alias_index || view || IsOp(call, "tile.write")) {
      const auto index = alias_index.value_or(0);
      if (index >= call->args_.size()) return;
      if (const auto alias = FindHandle(call->args_[index])) {
        const auto previous = *alias;
        MarkInsertBackingUnstable(previous);
        // An in-place fill may present the result through a distinct live
        // descriptor. Keep its alias effects, without giving the old
        // descriptor the result's updated extents.
        handles_.emplace(result.get(), Handle{previous.storage, previous.owner, previous.identity && update,
                                              previous.identity && IsOp(call, "tile.transpose_view")});
      }
      return;
    }
    const auto& registry = OpRegistry::GetInstance();
    if (type->shape_.size() != 2 || !registry.IsRegistered(call->op_->name_)) return;
    const auto key = StorageKey(result, *type);
    handles_.emplace(result.get(), Handle{key, result.get(), true});
    auto valid = tile_view_semantics::GetEffectiveTileView(*type).valid_shape;
    Storage state{result.get(), loop_, valid, {}, false, !op_predicates::IsTPop(call)};
    if (full_transpose || fill_has_data || (IsOp(call, "tile.full") && Equivalent(valid, type->shape_))) {
      state.full = true;
    } else if (InitializesResult(call, registry.GetEntry(call->op_->name_), valid)) {
      state.initialized = std::move(valid);
      state.full = Equivalent(state.initialized, type->shape_);
    }
    SetStorage(key, std::move(state));
  }

  struct LoopUse {
    const Call* call;
    const Var* owner;
    size_t position;
  };

  // A carried alias may denote a yielded backing on the next iteration,
  // even if its initial handle refers to another allocation. Walk first to
  // resolve body-local aliases, then exclude proofs for those carry roots
  // within the loop and drop their exit facts.
  template <typename Loop>
  void WalkLoop(const Loop& loop) {
    const auto begin = position_;
    const auto outer = loop_;
    auto outer_exits = std::exchange(loop_exits_, std::nullopt);
    loop_ = &loop;
    if (counts_) ++counts_->control_scopes;
    for (const auto& iter : loop.iter_args_) Forget(iter->initValue_);
    const auto entry = state_;
    Walk(loop.body_->stmts_);
    if (loop_exits_) state_ = Meet(state_, *loop_exits_);
    loop_exits_ = outer_exits;
    for (const auto& yielded : loop.body_->yield_values_) {
      if (const auto handle = FindHandle(yielded)) {
        carry_ranges_[handle->owner].emplace_back(begin, position_);
      }
      Forget(yielded);
    }
    state_ = Meet(entry, state_);
    loop_ = outer;
  }

  void RemoveCarriedProofs() {
    for (auto& [_, ranges] : carry_ranges_) {
      std::sort(ranges.begin(), ranges.end());
      size_t kept = 0;
      for (const auto& range : ranges) {
        if (kept && range.first <= ranges[kept - 1].second) {
          ranges[kept - 1].second = std::max(ranges[kept - 1].second, range.second);
        } else {
          ranges[kept++] = range;
        }
      }
      ranges.resize(kept);
    }
    for (const auto& use : loop_uses_) {
      const auto found = carry_ranges_.find(use.owner);
      if (found == carry_ranges_.end()) continue;
      const auto& ranges = found->second;
      const auto after = std::upper_bound(ranges.begin(), ranges.end(), use.position,
                                          [](size_t pos, const auto& range) { return pos < range.first; });
      if (after != ranges.begin() && use.position <= std::prev(after)->second) {
        unproven_uses_.insert(use.call);
      }
    }
  }

  void Walk(const StmtPtr& stmt) {
    ++position_;
    if (const auto seq = As<SeqStmts>(stmt)) {
      for (const auto& child : seq->stmts_) Walk(child);
    } else if (const auto assign = As<AssignStmt>(stmt)) {
      if (counts_) ++counts_->definitions;
      if (const auto call = As<Call>(assign->value_)) {
        RecordCall(call, assign->var_);
      } else if (const auto alias = FindHandle(assign->value_)) {
        const auto handle = *alias;
        MarkInsertBackingUnstable(handle);
        handles_.emplace(assign->var_.get(), handle);
      } else {
        Forget(assign->value_);
      }
    } else if (const auto launch = As<SimtLaunchStmt>(stmt)) {
      for (const auto& arg : launch->args_) Forget(arg);
    } else if (As<InlineStmt>(stmt) || As<SimtScopeStmt>(stmt)) {
      if (counts_) ++counts_->state_updates;
      state_ = 0;
      flat_states_.clear();
    } else if (const auto eval = As<EvalStmt>(stmt)) {
      if (const auto call = As<Call>(eval->expr_)) RecordCall(call);
    } else if (const auto branch = As<IfStmt>(stmt)) {
      const auto entry = state_;
      if (counts_) counts_->control_scopes += 2;
      Walk(branch->then_body_->stmts_);
      const auto then_state = state_;
      state_ = entry;
      Walk(branch->else_body_->stmts_);
      state_ = Meet(then_state, state_);
      for (size_t i = 0; i < branch->return_vars_.size(); ++i) {
        const auto a = FindHandle(branch->then_body_->yield_values_[i]);
        const auto b = FindHandle(branch->else_body_->yield_values_[i]);
        if (a && b && a->storage == b->storage && a->owner == b->owner) {
          MarkInsertBackingUnstable(*a);
          handles_.emplace(branch->return_vars_[i].get(),
                           Handle{a->storage, a->owner, a->identity && b->identity});
        } else {
          Forget(branch->then_body_->yield_values_[i]);
          Forget(branch->else_body_->yield_values_[i]);
        }
      }
    } else if (As<BreakStmt>(stmt) || As<ContinueStmt>(stmt)) {
      if (loop_) loop_exits_ = loop_exits_ ? Meet(*loop_exits_, state_) : state_;
    } else if (const auto loop = As<ForStmt>(stmt)) {
      WalkLoop(*loop);
    } else if (const auto loop = As<WhileStmt>(stmt)) {
      WalkLoop(*loop);
    } else if (const auto scope = std::dynamic_pointer_cast<const ScopeStmt>(stmt)) {
      Walk(scope->body_);
    }
  }

  Counts* counts_ = nullptr;
  bool track_insert_windows_ = false;
  const Stmt* loop_ = nullptr;
  std::optional<size_t> loop_exits_;
  size_t state_ = 0;
  size_t storage_bits_ = 0;
  size_t position_ = 0;
  std::vector<LoopUse> loop_uses_;
  std::unordered_map<const Var*, std::vector<std::pair<size_t, size_t>>> carry_ranges_;
  std::unordered_map<const Var*, Storage> flat_states_;
  std::unordered_map<const Var*, Handle> handles_;
  std::unordered_map<const Var*, size_t> storage_ids_;
  std::vector<TreeNode> nodes_{{}};
  std::vector<Storage> storage_{{}};
  std::unordered_map<MeetKey, size_t, MeetHash> meets_;
  std::unordered_set<const Call*> full_dense_sources_;
  std::unordered_set<const Call*> initialized_insert_sources_;
  std::unordered_map<const Call*, const Var*> insert_uses_;
  std::unordered_set<const Var*> unstable_insert_owners_;
  std::unordered_set<const Call*> unproven_uses_;
};

}  // namespace pypto::ir

#endif  // SRC_IR_TRANSFORMS_UTILS_VEC_FIFO_SOURCE_FACTS_H_
