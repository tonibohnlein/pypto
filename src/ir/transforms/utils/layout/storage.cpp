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
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/utils/buffer_view_analysis.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type_inference.h"
#include "src/ir/transforms/utils/layout/analysis.h"

namespace pypto::ir::layout_analysis {
namespace {

template <class T>
using Range = std::pair<T, T>;  // Half-open.

struct Changes {
  std::optional<SiteId> data;
  std::optional<SiteId> descriptor;
};

Changes Latest(Changes a, Changes b) {
  return {std::max(a.data, b.data), std::max(a.descriptor, b.descriptor)};
}

// Each root is indexed in either byte offsets or unresolved declared slots.
// Store the newest data and descriptor effects over each range. Coordinates
// come from this function's windows, so query/update work is logarithmic in
// the number of distinct endpoints, including with many readers of one Tile.
class RootEffects {
 public:
  void NoteRef(const MemRefPtr& ref) {
    if (!ref || !ref->is_pinned_ || ref->slot_count_ <= 1) return;
    conflicting_slots_ |= slots_ != 0 && slots_ != ref->slot_count_;
    slots_ = ref->slot_count_;
  }

  void Index(const MemRefPtr& ref) {
    if (const auto range = Window(ref)) {
      coordinates_.push_back(range->first);
      coordinates_.push_back(range->second);
    }
  }

  void Freeze() {
    std::sort(coordinates_.begin(), coordinates_.end());
    coordinates_.erase(std::unique(coordinates_.begin(), coordinates_.end()), coordinates_.end());
    if (coordinates_.size() > 1) size_ = coordinates_.size() - 1;
    ranges_.resize(4 * size_);
  }

  void Add(const MemRefPtr& ref, Changes value) { Add(1, {0, size_}, Indices(ref), value); }

  [[nodiscard]] Changes Get(const MemRefPtr& ref) const { return Get(1, {0, size_}, Indices(ref)); }

 private:
  struct Node {
    Changes whole;
    Changes latest;
  };

  std::optional<Range<uint64_t>> Window(const MemRefPtr& ref) const {
    if (!ref || conflicting_slots_) return std::nullopt;
    if (slots_) {
      // InitMemRef sizes and lays out these slots together. Before that
      // phase, the declared constant slot, not byte_offset_, proves disjointness.
      if (!ref->is_pinned_ || ref->slot_count_ != slots_ || !ref->slot_index_) return std::nullopt;
      const auto slot = transform_utils::EvalConstInt(*ref->slot_index_);
      if (!slot || *slot < 0 || static_cast<uint64_t>(*slot) >= slots_) return std::nullopt;
      const auto begin = static_cast<uint64_t>(*slot);
      return Range<uint64_t>{begin, begin + 1};
    }
    if (ref->is_pinned_ || ref->size_ == 0) return std::nullopt;
    const auto offset = transform_utils::EvalConstInt(ref->byte_offset_);
    if (!offset || *offset < 0 || ref->size_ > UINT64_MAX - static_cast<uint64_t>(*offset))
      return std::nullopt;
    return Range<uint64_t>{*offset, static_cast<uint64_t>(*offset) + ref->size_};
  }

  Range<size_t> Indices(const MemRefPtr& ref) const {
    const auto window = Window(ref);
    // Unknown offsets or extents overlap every candidate window on this root.
    if (!window) return {0, size_};
    const auto index = [this](uint64_t coordinate) {
      return static_cast<size_t>(std::lower_bound(coordinates_.begin(), coordinates_.end(), coordinate) -
                                 coordinates_.begin());
    };
    return {index(window->first), index(window->second)};
  }

  void Add(size_t node, Range<size_t> span, Range<size_t> range, Changes value) {
    if (span.second <= range.first || range.second <= span.first) return;
    auto& current = ranges_[node];
    current.latest = Latest(current.latest, value);
    if (range.first <= span.first && span.second <= range.second) {
      current.whole = Latest(current.whole, value);
      return;
    }
    const auto mid = span.first + (span.second - span.first) / 2;
    Add(2 * node, {span.first, mid}, range, value);
    Add(2 * node + 1, {mid, span.second}, range, value);
  }

  Changes Get(size_t node, Range<size_t> span, Range<size_t> range) const {
    if (span.second <= range.first || range.second <= span.first) return {};
    const auto& current = ranges_[node];
    if (range.first <= span.first && span.second <= range.second) return current.latest;
    const auto mid = span.first + (span.second - span.first) / 2;
    return Latest(current.whole, Latest(Get(2 * node, {span.first, mid}, range),
                                        Get(2 * node + 1, {mid, span.second}, range)));
  }

  uint64_t slots_ = 0;
  bool conflicting_slots_ = false;
  size_t size_ = 1;
  std::vector<uint64_t> coordinates_;
  std::vector<Node> ranges_;
};

bool Covers(const std::vector<ExprPtr>& initialized, const std::vector<ExprPtr>& requested) {
  if (initialized.empty() || initialized.size() != requested.size()) return false;
  for (size_t axis = 0; axis < requested.size(); ++axis) {
    if (ProveValidExtentLessEqual(requested[axis], initialized[axis]) != ProofResult::kTrue) return false;
  }
  return true;
}

std::vector<ExprPtr> ValidShape(const TileType& type) {
  return tile_view_semantics::GetEffectiveTileView(type).valid_shape;
}

bool NoDataAccess(const OpRegistryEntry* entry) {
  return entry && entry->GetExecutionMemoryAccessEvidence() == ExecutionMemoryAccessEvidence::NoAccess;
}

bool HasOpaqueEffects(const LayoutSite& site, const CallPtr& call, const OpRegistryEntry* entry) {
  return site.boundary == Boundary::Call || site.boundary == Boundary::Submit ||
         site.boundary == Boundary::Scope || site.opaque_execution || (call && !entry) ||
         As<InlineStmt>(site.statement) ||
         (entry && (entry->GetIRStage() != OpIRStage::Functional || entry->GetCrossCoreRole()));
}

bool IsFlatVecView(const TileType& type) {
  const auto view = tile_view_semantics::GetEffectiveTileView(type);
  return type.memory_space_ == MemorySpace::Vec && view.blayout == TileLayout::row_major &&
         view.slayout == TileLayout::none_box && view.compact == CompactMode::null && view.stride.empty() &&
         (!view.start_offset || IsConstValue(view.start_offset, 0));
}

std::optional<uint64_t> FlatPayloadBytes(const TileType& type) {
  if (!IsFlatVecView(type) || type.dtype_.IsPackedFp4() || type.dtype_.GetBit() % 8 != 0) {
    return std::nullopt;
  }
  uint64_t bytes = type.dtype_.GetByte();
  if (bytes == 0) return std::nullopt;
  for (const auto& dim : type.shape_) {
    const auto extent = transform_utils::EvalConstInt(dim);
    if (!extent || *extent <= 0 || static_cast<uint64_t>(*extent) > UINT64_MAX / bytes) {
      return std::nullopt;
    }
    bytes *= static_cast<uint64_t>(*extent);
  }
  return bytes;
}

bool DefinesFullPadding(const CallPtr& call, const TileType& result) {
  if (!IsOp(call, "tile.fillpad") || call->args_.size() != 1 || !IsFlatVecView(result)) return false;
  const auto source = As<TileType>(call->args_[0]->GetType());
  const auto declared = As<TileType>(call->GetType());
  if (!source || !declared || !IsFlatVecView(*source) || source->dtype_ != result.dtype_ ||
      declared->dtype_ != result.dtype_ || !ValidExtentsEqual(source->shape_, result.shape_) ||
      !ValidExtentsEqual(declared->shape_, result.shape_)) {
    return false;
  }
  const auto view = tile_view_semantics::GetEffectiveTileView(result);
  return view == tile_view_semantics::GetEffectiveTileView(*declared) &&
         view.pad == call->GetKwarg<PadValue>("pad_value", PadValue::zero) && view.pad != PadValue::null &&
         ValidExtentsEqual(view.valid_shape, result.shape_);
}

bool SameBinding(const MemRefPtr& requested, const MemRefPtr& inherited) {
  if (!inherited || CompareBaseAddress(requested, inherited) != AddressRelation::kSame) return false;
  if (!requested->is_pinned_ && !inherited->is_pinned_) return true;
  if (requested->slot_count_ != inherited->slot_count_) return false;
  return AreExprsEqual(requested->slot_index_.value_or(nullptr), inherited->slot_index_.value_or(nullptr));
}

// The storage summary represents only rectangles at the view origin.
std::vector<ExprPtr> InitializedOriginPatch(const LayoutAnalysis& graph, const LayoutSite& site,
                                            TensorId destination, const TileType& result) {
  if (!site.origin_write || !IsFlatVecView(result)) return {};
  const auto [target_slot, source_slot] = *site.origin_write;
  const auto target = std::find_if(site.uses.begin(), site.uses.end(), [&](const auto& use) {
    return use.slot == target_slot && use.MayWriteData() && use.tensor == destination;
  });
  const auto source = std::find_if(site.uses.begin(), site.uses.end(), [&](const auto& use) {
    return use.slot == source_slot && use.ReadsData() && use.tensor && use.initialized;
  });
  if (target == site.uses.end() || source == site.uses.end()) return {};
  const auto& input = graph.tensors[*source->tensor];
  const auto& output = graph.tensors[destination];
  if (!IsFlatVecView(*input.descriptor) || input.descriptor->dtype_ != result.dtype_ ||
      !output.storage.fresh || input.storage.root == output.storage.root || input.storage.window) {
    return {};
  }
  const auto valid = ValidShape(*input.descriptor);
  return Covers(result.shape_, valid) ? valid : std::vector<ExprPtr>{};
}

bool SliceIsInitialized(const TileStorage& window, const TileStorage& parent,
                        const std::vector<ExprPtr>& requested) {
  if (!window.window || !window.offsets || !parent.offsets || !window.row_bytes ||
      window.row_bytes != parent.row_bytes || parent.initialized.size() != 2 || requested.size() != 2) {
    return false;
  }
  for (size_t axis = 0; axis < requested.size(); ++axis) {
    const auto offset = (*window.offsets)[axis] - (*parent.offsets)[axis];
    const auto extent = transform_utils::EvalConstInt(requested[axis]);
    const auto limit = transform_utils::EvalConstInt(parent.initialized[axis]);
    if (!extent || !limit || offset < 0 || *extent < 0 || offset > *limit || *extent > *limit - offset) {
      return false;
    }
  }
  return true;
}

class StorageAnalysis {
 public:
  explicit StorageAnalysis(LayoutAnalysis& graph)
      : graph_(graph),
        aliases_(graph.tensors.size()),
        root_ids_(graph.tensors.size()),
        current_at_(graph.tensors.size()),
        exposed_unknown_(graph.sites.size()),
        opaque_(graph.regions.size()),
        unknown_writes_(graph.regions.size()),
        gm_current_(graph.regions.size()),
        gm_changes_(graph.regions.size()),
        structured_headers_(graph.sites.size()),
        structured_exits_(graph.sites.size()),
        gm_changed_at_exit_(graph.sites.size()) {}

  void Run() {
    IndexRoots();
    IndexUnknownExposures();
    IndexGmChanges();
    for (TensorId tensor = 0; tensor < root_ids_.size(); ++tensor) {
      if (root_ids_[tensor]) roots_[*root_ids_[tensor]].Index(graph_.tensors[tensor].storage.memref);
    }
    for (auto& root : roots_) root.Freeze();
    for (SiteId id = 0; id < graph_.sites.size(); ++id) Observe(id);
    for (TensorId id = 0; id < graph_.tensors.size(); ++id) {
      graph_.tensors[id].storage.immutable_local = ImmutableLocal(id);
    }
  }

 private:
  bool ImmutableLocal(TensorId id) const {
    const auto& tensor = graph_.tensors[id];
    const auto& storage = tensor.storage;
    const auto region = graph_.sites[tensor.defined_at].region;
    if (!storage.fresh || !storage.root || storage.memref || storage.alias_of || storage.window ||
        storage.initialized.empty() || !graph_.regions[region].allows_local_choices ||
        graph_.regions[region].split_axis) {
      return false;
    }
    const auto latest = Versions(id, region);
    if (!storage.versions.Covers(latest)) {
      return false;
    }
    return std::all_of(tensor.users.begin(), tensor.users.end(), [&](UseId user) {
      const auto& site = graph_.sites[user.site];
      const auto& use = site.uses[user.occurrence];
      const auto call = As<Call>(site.invocation);
      const auto* entry = call ? LookupOpEntry(call->op_) : nullptr;
      return entry && use.effect == OperandEffect::Read && entry->GetIRStage() == OpIRStage::Functional &&
             !entry->GetCrossCoreRole() && !site.opaque_execution && site.region == region &&
             use.kind == UseKind::Argument && use.initialized && use.operand == call->args_[use.slot] &&
             !op_predicates::IsBufferAliasingViewOp(call->op_->name_) &&
             entry->GetOutputReusesInputArg() != use.slot;
    });
  }

  void IndexUnknownExposures() {
    // A nested fixed region may expose storage through uses absent from its
    // statement header. Fold that evidence towards the enclosing site once.
    for (SiteId id = graph_.sites.size(); id-- > 0;) {
      const auto& site = graph_.sites[id];
      exposed_unknown_[id] =
          exposed_unknown_[id] || std::any_of(site.uses.begin(), site.uses.end(), [&](const LayoutUse& use) {
            return use.tensor ? !root_ids_[*use.tensor] : As<TileType>(use.operand->GetType()) != nullptr;
          });
      if (const auto parent = graph_.regions[site.region].enclosing_site) {
        exposed_unknown_[*parent] = exposed_unknown_[*parent] || exposed_unknown_[id];
      }
    }
  }

  void IndexGmChanges() {
    for (RegionId id = 0; id < graph_.regions.size(); ++id) {
      const auto& region = graph_.regions[id];
      if (!region.enclosing_site || !region.allows_local_choices) continue;
      structured_headers_[*region.enclosing_site] = true;
      structured_exits_[*region.exit_site] = *region.enclosing_site;
    }
    std::unordered_map<const Var*, const Var*> outputs;
    const auto lookup_output = [&](const ExprPtr& expr) -> const Var* {
      const auto var = AsVarLike(expr);
      const auto found = outputs.find(var.get());
      return found == outputs.end() ? nullptr : found->second;
    };
    for (SiteId id = 0; id < graph_.sites.size(); ++id) {
      const auto& site = graph_.sites[id];
      const auto& region = graph_.regions[site.region];
      const auto& fn = region.function;
      if (site.boundary == Boundary::Entry && !region.enclosing_site) {
        outputs.clear();
        for (size_t i = 0; i < fn->params_.size(); ++i) {
          if (fn->param_directions_[i] == ParamDirection::Out && As<TensorType>(fn->params_[i]->GetType())) {
            outputs.emplace(fn->params_[i].get(), fn->params_[i].get());
          }
        }
      } else if (site.boundary == Boundary::LoopEntry) {
        const auto loop = As<LoopStmt>(graph_.sites[*region.enclosing_site].statement);
        for (const auto& arg : loop->iter_args_) {
          if (const auto root = lookup_output(arg->initValue_)) outputs.emplace(arg.get(), root);
        }
      } else if (const auto header = structured_exits_[id]) {
        if (const auto loop = As<LoopStmt>(graph_.sites[*header].statement)) {
          for (size_t i = 0; i < loop->iter_args_.size(); ++i) {
            const auto root = lookup_output(loop->iter_args_[i]);
            if (!root) continue;
            // The init supplies the first handle. The original yield must
            // forward the same output parameter on every following trip.
            if (lookup_output(loop->body_->yield_values_[i]) != root) {
              retained_gm_hazards_.insert(fn.get());
            } else {
              outputs.emplace(loop->return_vars_[i].get(), root);
            }
          }
        }
      }

      const auto call = As<Call>(site.invocation);
      const auto* entry = call ? LookupOpEntry(call->op_) : nullptr;
      const auto assign = As<AssignStmt>(site.statement);
      const bool opaque_control = site.boundary == Boundary::ControlFlow && !structured_headers_[id] &&
                                  (As<LoopStmt>(site.statement) || As<IfStmt>(site.statement));
      if (opaque_control || HasOpaqueEffects(site, call, entry) ||
          site.unknown_effects) {
        gm_changes_[site.region] = true;
        retained_gm_hazards_.insert(fn.get());
      }
      if (!entry) {
        if (assign) {
          if (const auto root = lookup_output(assign->value_)) outputs.emplace(assign->var_.get(), root);
        }
        continue;
      }
      for (const auto& use : site.uses) {
        if (use.kind != UseKind::Argument || !AsTensorTypeLike(use.operand->GetType()) ||
            !use.MayWriteData()) {
          continue;
        }
        gm_changes_[site.region] = true;
        // A plain output store can alias an input, but an unchanged load
        // still observes the bytes at its original read point. Require a
        // known output handle so mutation of an imported handle or an
        // unsupported GM effect does not become a new proof.
        const auto root = lookup_output(use.operand);
        const auto& store = site.store_operands;
        if (!root || !store || use.slot != store->destination_slot || use.operand != store->destination ||
            use.effect != OperandEffect::Write || call->args_.size() != 3) {
          retained_gm_hazards_.insert(fn.get());
        } else if (assign) {
          outputs.emplace(assign->var_.get(), root);
        }
      }
    }
    // A later write in any child may execute before the next iteration's
    // first load. The stronger import proof includes those effects too.
    for (RegionId id = graph_.regions.size(); id-- > 0;) {
      const auto& region = graph_.regions[id];
      const auto parent = region.enclosing_site;
      if (!parent || !gm_changes_[id] || region.executions == 0) continue;
      gm_changes_[graph_.sites[*parent].region] = true;
      if (region.exit_site) gm_changed_at_exit_[*region.exit_site] = true;
    }
  }

  void IndexRoots() {
    std::unique_ptr<BufferViewAnalysis> views;
    std::unordered_map<const Var*, size_t> ids;
    for (auto& site : graph_.sites) {
      const auto& region = graph_.regions[site.region];
      if (!region.enclosing_site && site.boundary == Boundary::Entry) {
        views = std::make_unique<BufferViewAnalysis>(region.function->body_);
        ids.clear();
      }
      if (site.results.empty()) continue;
      // A tuple can contribute multiple fields to one argument occurrence.
      // Only an unambiguous Tile operand identifies an alias source here.
      std::unordered_map<const Expr*, std::optional<TensorId>> operands;
      for (const auto& use : site.uses) {
        if (!use.tensor) continue;
        auto [it, inserted] = operands.emplace(use.operand.get(), use.tensor);
        if (!inserted && it->second != use.tensor) it->second.reset();
      }
      const auto assign = As<AssignStmt>(site.statement);
      const auto call = As<Call>(site.invocation);
      const auto* entry = call ? LookupOpEntry(call->op_) : nullptr;
      for (TensorId id : site.results) {
        auto& tensor = graph_.tensors[id];
        auto& storage = tensor.storage;
        storage.memref = tensor.descriptor->memref_.value_or(nullptr);
        const auto view = views->Get(tensor.definition);
        storage.window = view.window;
        storage.offsets = view.offsets;
        // BufferViewAnalysis's byte pitch describes row-major Vec payload.
        // Otherwise this field cannot describe a feature such as blocked NZ.
        const auto layout = tile_view_semantics::GetEffectiveTileView(*tensor.descriptor);
        if (tensor.descriptor->memory_space_ == MemorySpace::Vec && layout.blayout == TileLayout::row_major &&
            layout.slayout == TileLayout::none_box && layout.stride.empty()) {
          storage.row_bytes = view.row_bytes;
        }

        auto alias = tensor.declared_alias;
        if (!alias && assign && (!call || entry)) alias = op_predicates::GetBufferAliasSource(assign->value_);
        const auto source = operands.find(alias.get());
        if (source != operands.end()) aliases_[id] = source->second;
        if (storage.memref) {
          storage.root = storage.memref->base_;
          // Conflicting alias pins are fixed, even when both individual bases
          // would otherwise be known.
          if (alias &&
              (!aliases_[id] || !SameBinding(storage.memref, graph_.tensors[*aliases_[id]].storage.memref))) {
            storage.root.reset();
            aliases_[id].reset();
          }
        } else if (aliases_[id]) {
          const auto& original = graph_.tensors[*aliases_[id]].storage;
          storage.root = original.root;
          storage.memref = original.memref;
          // Without an explicit sub-window MemRef the enclosing byte range
          // remains the conservative interference window.
        } else if (!alias && tensor.field.empty() && site.results.size() == 1 && site.result_allocation &&
                   entry && !entry->GetCrossCoreRole() &&
                   !op_predicates::OutputInheritsSourceBuffer(call->op_->name_)) {
          // The registration grants a new Tile allocation and no storage
          // constraint binds it to an input allocation.
          storage.root = tensor.definition;
          storage.fresh = true;
        }
        storage.alias_of = aliases_[id];
        if (!storage.root) continue;
        auto [it, inserted] = ids.emplace(storage.root.get(), roots_.size());
        if (inserted) roots_.emplace_back();
        root_ids_[id] = it->second;
        roots_[it->second].NoteRef(storage.memref);
      }
    }
  }

  void Write(TensorId tensor, SiteId site, bool descriptor) {
    const auto root = root_ids_[tensor];
    if (!root) {
      const auto region = graph_.sites[site].region;
      opaque_[region] = site;
      unknown_writes_[region] = site;
      return;
    }
    roots_[*root].Add(graph_.tensors[tensor].storage.memref,
                      descriptor ? Changes{std::nullopt, site} : Changes{site, std::nullopt});
  }

  void Opaque(SiteId site, RegionId region, bool may_write_gm = true) {
    opaque_[region] = site;
    if (may_write_gm) gm_current_[region] = false;
    // An ordinary unbound input starts initialized. Its backing remains
    // unproved, so an effect that can see any unknown Tile can invalidate it.
    if (exposed_unknown_[site]) unknown_writes_[region] = site;
  }

  void ApplyEffects(SiteId id, const LayoutSite& site, const CallPtr& call, const OpRegistryEntry* entry) {
    if (structured_headers_[id] && !HasOpaqueEffects(site, call, entry)) return;
    if (const auto header = structured_exits_[id]) {
      exposed_unknown_[id] = exposed_unknown_[*header];
      Opaque(id, site.region, gm_changed_at_exit_[id]);
      return;
    }
    if (HasOpaqueEffects(site, call, entry) || site.boundary == Boundary::ControlFlow) {
      Opaque(id, site.region);
      return;
    }
    if (!entry) return;
    if (site.unknown_effects) Opaque(id, site.region);
    for (const auto& use : site.uses) {
      if (use.kind != UseKind::Argument) continue;
      if (use.effect == OperandEffect::DescriptorWrite) {
        // A discarded result can still change the input descriptor.
        if (use.tensor) {
          Write(*use.tensor, id, true);
        } else {
          Opaque(id, site.region);
        }
      }
      if (use.MayWriteData()) {
        if (use.tensor) {
          Write(*use.tensor, id, false);
        } else if (As<TileType>(use.operand->GetType())) {
          Opaque(id, site.region);
        } else if (AsTensorTypeLike(use.operand->GetType())) {
          // A GM write can overlap an entry tensor, including through a view.
          // The Tile storage model does not prove disjoint GM windows.
          gm_current_[site.region] = false;
        }
      }
    }
    for (auto tensor : site.results) {
      // Classified operand effects say nothing about a result's coverage.
      // Account for the possible write to a result's declared backing even
      // when the execution contract cannot prove any initialized bytes.
      const auto& result = graph_.tensors[tensor];
      const bool unbound_tuple_allocation =
          site.result_allocation && !root_ids_[tensor] && !result.field.empty() && !result.declared_alias;
      if (site.result_may_write && !unbound_tuple_allocation) Write(tensor, id, false);
    }
  }

  StorageVersions Versions(TensorId id, RegionId region) const {
    const auto root = root_ids_[id];
    if (!root) return {std::nullopt, std::nullopt, unknown_writes_[region]};
    const auto changes = roots_[*root].Get(graph_.tensors[id].storage.memref);
    return {changes.data, changes.descriptor, opaque_[region]};
  }

  void Observe(SiteId id) {
    auto& site = graph_.sites[id];
    const auto& region = graph_.regions[site.region];
    if (region.enclosing_site && !region.allows_local_choices) return;
    if (site.boundary == Boundary::Entry && !region.enclosing_site) {
      readable_gm_inputs_.clear();
      read_only_gm_inputs_.clear();
      gm_current_[site.region] = true;
      for (size_t i = 0; i < region.function->params_.size(); ++i) {
        const auto& parameter = region.function->params_[i];
        const auto direction = region.function->param_directions_[i];
        if (As<TensorType>(parameter->GetType()) && direction != ParamDirection::Out) {
          readable_gm_inputs_.insert(parameter.get());
          if (direction == ParamDirection::In) read_only_gm_inputs_.insert(parameter.get());
        }
      }
    } else if (site.boundary == Boundary::LoopEntry || site.boundary == Boundary::BranchEntry) {
      const auto parent = graph_.sites[*region.enclosing_site].region;
      // Both arms start from the same incoming state. A loop's later write
      // must also be considered at its entry on subsequent iterations.
      gm_current_[site.region] =
          gm_current_[parent] && (region.role != RegionRole::Loop || !gm_changes_[site.region]);
    }
    const auto call = As<Call>(site.invocation);
    const auto* entry = call ? LookupOpEntry(call->op_) : nullptr;
    // Check incoming payload and descriptor versions before propagating
    // initialization. A write at this site can forbid a cached copy, but
    // the original operation reads its own inputs before that write.
    const auto& load = site.load;
    bool reads_initialized = true;
    bool effects_and_scratch_proved = !site.opaque_execution && !site.unknown_effects;
    std::unordered_set<const Var*> workspace_roots;
    for (auto& use : site.uses) {
      if (use.workspace) {
        // A result is proved across a scratch write only for a distinct local
        // allocation with an alias guard. Ordinary lowering checks required extents.
        if (!use.tensor) {
          effects_and_scratch_proved = false;
          continue;
        }
        const auto& workspace = graph_.tensors[*use.tensor];
        const auto& definition = graph_.sites[workspace.defined_at];
        const auto& storage = workspace.storage;
        effects_and_scratch_proved &= storage.fresh && storage.root && use.forbids_output_alias &&
                                      definition.region == site.region && workspace.defined_at < id;
        if (storage.root) effects_and_scratch_proved &= workspace_roots.insert(storage.root.get()).second;
        continue;
      }
      effects_and_scratch_proved &=
          use.effect != OperandEffect::Unknown && use.effect != OperandEffect::ReadOnly;
      if (!use.tensor) {
        if (use.ReadsData() && As<TileType>(use.operand->GetType())) reads_initialized = false;
        if (use.ReadsData() && AsTensorTypeLike(use.operand->GetType()) && !load) reads_initialized = false;
        continue;
      }
      const auto& source = graph_.tensors[*use.tensor];
      const auto before = Versions(*use.tensor, site.region);
      const bool current =
          graph_.sites[source.defined_at].region == site.region && source.storage.versions.Covers(before);
      if (current) current_at_[*use.tensor] = id;
      use.initialized = current && Covers(source.storage.initialized, ValidShape(*source.descriptor));
      if (use.ReadsData()) reads_initialized &= use.initialized;
    }
    for (const auto& use : site.uses) {
      if (workspace_roots.empty()) break;
      if (use.tensor && !use.workspace && (use.ReadsData() || use.MayWriteData())) {
        effects_and_scratch_proved &= !workspace_roots.count(graph_.tensors[*use.tensor].storage.root.get());
      }
    }
    site.effects_and_scratch_proved = effects_and_scratch_proved;
    const bool inputs_initialized = reads_initialized && effects_and_scratch_proved;
    ApplyEffects(id, site, call, entry);
    for (auto& use : site.uses) {
      if (use.tensor) use.observed = Versions(*use.tensor, site.region);
    }

    for (auto tensor : site.results) {
      auto& result = graph_.tensors[tensor];
      auto& storage = result.storage;
      storage.versions.descriptor = id;
      const auto root = root_ids_[tensor];
      storage.versions.opaque = root ? opaque_[site.region] : unknown_writes_[site.region];
      const bool writeback = root && roots_[*root].Get(storage.memref).data == id;
      // A write establishes a new storage version even if some of its bytes
      // have no initialization proof.
      if (writeback) storage.versions.data = id;
      if (aliases_[tensor]) {
        const auto& alias_of = graph_.tensors[*aliases_[tensor]];
        const auto& original = alias_of.storage;
        if (!writeback) storage.versions.data = original.versions.data;
        const bool writes_alias = site.result_may_write;
        if (!writes_alias) storage.versions.opaque = original.versions.opaque;
        if (!result.declared_alias || !NoDataAccess(entry)) {
          storage.versions.descriptor = original.versions.descriptor;
        }
        // An in-place partial write preserves known initialized bytes. It
        // cannot promote an uninitialized window to a fully defined one.
        if (writeback && inputs_initialized && site.result_defines_valid) {
          storage.initialized = ValidShape(*result.descriptor);
        } else if (current_at_[*aliases_[tensor]] == id &&
                   result.descriptor->dtype_ == alias_of.descriptor->dtype_) {
          auto original_view = tile_view_semantics::GetEffectiveTileView(*alias_of.descriptor);
          const auto result_view = tile_view_semantics::GetEffectiveTileView(*result.descriptor);
          original_view.valid_shape = result_view.valid_shape;
          if (writeback && site.result_defines_valid) original_view.pad = result_view.pad;
          if (storage.offsets == original.offsets && storage.row_bytes == original.row_bytes &&
              original_view == result_view &&
              ValidExtentsEqual(result.descriptor->shape_, alias_of.descriptor->shape_) &&
              (result.declared_alias || !site.invocation || writeback) &&
              (!writes_alias || (writeback && inputs_initialized))) {
            storage.initialized = original.initialized;
            if (original.full_padding && IsOp(call, "tile.set_validshape") && !writeback) {
              auto before = tile_view_semantics::GetEffectiveTileView(*alias_of.descriptor);
              const auto after = tile_view_semantics::GetEffectiveTileView(*result.descriptor);
              before.valid_shape = after.valid_shape;
              storage.full_padding = before == after && IsFlatVecView(*result.descriptor) &&
                                     ValidExtentsEqual(after.valid_shape, result.descriptor->shape_);
            }
          } else if (!writes_alias) {
            const auto valid = ValidShape(*result.descriptor);
            // A flat transpose dual permutes indices over the same storage.
            // Carry the initialized rectangle through this checked view.
            const SiteAccess swap = AxisSwapSiteAccess{std::nullopt, true, {0, 1}};
            if (SliceIsInitialized(storage, original, valid) ||
                (IsOp(call, "tile.transpose_view") &&
                 ValidExtentsEqual(original.initialized, ValidShape(*alias_of.descriptor)) &&
                 ProvesTypedView(swap, alias_of.descriptor, result.descriptor))) {
              storage.initialized = valid;
            }
          }
        }
        if (!writes_alias && storage.initialized.empty() && current_at_[*aliases_[tensor]] == id &&
            !storage.window && !original.window && Covers(original.initialized, alias_of.descriptor->shape_) &&
            NoDataAccess(entry)) {
          const auto bytes = FlatPayloadBytes(*alias_of.descriptor);
          if (bytes && bytes == FlatPayloadBytes(*result.descriptor)) {
            storage.initialized = result.descriptor->shape_;
          }
        }
        if (writeback && storage.initialized.empty() && effects_and_scratch_proved &&
            current_at_[*aliases_[tensor]] == id && !storage.window) {
          storage.initialized = InitializedOriginPatch(graph_, site, *aliases_[tensor], *result.descriptor);
        }
      } else if ((site.boundary == Boundary::Entry && !region.enclosing_site &&
                  region.function->param_directions_[result.result_slot] != ParamDirection::Out) ||
                 (site.result_defines_valid && inputs_initialized && root)) {
        storage.initialized = ValidShape(*result.descriptor);
        storage.versions.data = id;
      } else if (storage.fresh && inputs_initialized && DefinesFullPadding(call, *result.descriptor)) {
        storage.initialized = result.descriptor->shape_;
        storage.full_padding = true;
      } else if (load && storage.fresh) {
        const auto source = load->source.get();
        const auto& readable = region.enclosing_site ? read_only_gm_inputs_ : readable_gm_inputs_;
        const bool independent =
            load->independently_bounded && gm_current_[site.region] && readable.count(source);
        site.retained_load = !independent && read_only_gm_inputs_.count(source) &&
                             !retained_gm_hazards_.count(region.function.get()) &&
                             (ValidExtentsEqual(load->valid, result.descriptor->shape_) ||
                              IsFlatVecView(*result.descriptor)) &&
                             !load->clamp;
        if (independent || site.retained_load) {
          // The loaded Tile owns the bytes at the original read point. This
          // does not preserve a prior GM value or authorize another GM read.
          storage.initialized = load->valid;
          storage.versions.data = id;
        }
      }
    }
  }

  LayoutAnalysis& graph_;
  std::vector<std::optional<TensorId>> aliases_;
  std::vector<std::optional<size_t>> root_ids_;
  std::vector<std::optional<SiteId>> current_at_;
  std::vector<bool> exposed_unknown_;
  std::vector<RootEffects> roots_;
  std::vector<std::optional<SiteId>> opaque_;
  std::vector<std::optional<SiteId>> unknown_writes_;
  std::unordered_set<const Var*> readable_gm_inputs_;
  std::unordered_set<const Var*> read_only_gm_inputs_;
  std::unordered_set<const Function*> retained_gm_hazards_;
  std::vector<bool> gm_current_;
  std::vector<bool> gm_changes_;
  std::vector<bool> structured_headers_;
  std::vector<std::optional<SiteId>> structured_exits_;
  std::vector<bool> gm_changed_at_exit_;
};

}  // namespace

PlacementFailure LayoutAnalysis::CheckPlacement(TensorId tensor, SiteId after, UseId reader,
                                                bool separately_initialized) const {
  const auto& value = tensors.at(tensor);
  const auto& use_site = sites.at(reader.site);
  const auto& use = use_site.uses.at(reader.occurrence);
  const auto& definition = sites[value.defined_at];
  const auto executions = regions[definition.region].PricingExecutions();
  if (use.tensor != tensor || use.fixed || use_site.region != definition.region ||
      sites.at(after).region != definition.region || !executions || *executions == 0) {
    return PlacementFailure::Boundary;
  }
  // In one straight-line region the ordered definition dominates all later
  // occurrences. This argument does not generalize to child regions or joins.
  if (after < value.defined_at || after >= reader.site) return PlacementFailure::Order;
  if (!value.storage.root) return PlacementFailure::UnknownStorage;
  // A later write can already be visible at the reader. Even a new copy
  // after that write cannot represent the pre-write SSA value.
  if (use.observed.opaque > value.storage.versions.opaque) return PlacementFailure::Opaque;
  if (use.observed.descriptor > value.storage.versions.descriptor) return PlacementFailure::Descriptor;
  if (use.observed.data > value.storage.versions.data) return PlacementFailure::Data;
  if (!use.initialized && !separately_initialized) return PlacementFailure::Uninitialized;
  if (sites[after].interval_start != use_site.interval_start) return PlacementFailure::Boundary;
  return PlacementFailure::None;
}

bool HasCurrentFullPadding(const LayoutAnalysis& analysis, UseId reader) {
  const auto& use = analysis.sites.at(reader.site).uses.at(reader.occurrence);
  if (!use.tensor) return false;
  const auto& storage = analysis.tensors[*use.tensor].storage;
  return storage.full_padding && use.HasCurrentInitialization(storage.versions);
}

CallPtr CurrentIndependentFullLoad(const LayoutAnalysis& analysis, UseId reader) {
  const auto& site = analysis.sites.at(reader.site);
  const auto& use = site.uses.at(reader.occurrence);
  if (!use.tensor || use.kind != UseKind::Argument || use.workspace) return nullptr;
  const auto& tensor = analysis.tensors[*use.tensor];
  const auto& storage = tensor.storage;
  const auto& producer = analysis.sites[tensor.defined_at];
  const auto* load = producer.access ? std::get_if<LoadSiteAccess>(&*producer.access) : nullptr;
  if (!load || !load->independently_bounded || producer.retained_load || producer.region != site.region ||
      use.operand != tensor.definition || !storage.fresh || storage.root != tensor.definition ||
      storage.memref || storage.window || !use.HasCurrentInitialization(storage.versions) ||
      !ValidExtentsEqual(storage.initialized, tensor.descriptor->shape_)) {
    return nullptr;
  }
  return As<Call>(producer.invocation);
}

namespace detail {

void AnalyzeStorage(LayoutAnalysis& analysis) { StorageAnalysis(analysis).Run(); }

}  // namespace detail
}  // namespace pypto::ir::layout_analysis
