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

#include "src/ir/transforms/dsa/execution_native.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_tile_access.h"
#include "pypto/backend/common/backend.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto::ir::dsa_adapter {

void ExecutionDiagnostics::Record(std::string_view event, size_t count) {
  if (!enabled || !reported.insert(event).second) return;
  LOG_DEBUG << "DSA-RP event=" << event << " point=" << point << " class=" << visit_class
            << " count=" << count << " stage=" << stage;
}

namespace {

using Definitions = std::unordered_map<const Var*, ExprPtr>;
using Rectangle = std::array<int64_t, 2>;

// An event on a supported native instruction denotes completion of its
// local operands together. The A2/A3 common/event.hpp map identifies
// these pipelines. Footprints must independently certify the concrete
// lowering, including the absence of implicit conversion scratch.
bool NativeIssue(const CallPtr& call, PipeType pipe) {
  if (!call) return false;
  const auto arity = call->args_.size();
  switch (pipe) {
    case PipeType::MTE2:
      return IsOp(call, "tile.load") && (arity == 3 || arity == 4);
    case PipeType::MTE3:
    case PipeType::FIX:
      return IsOp(call, "tile.store") && arity == 3;
    case PipeType::MTE1:
      return (IsOp(call, "tile.extract") && (arity == 4 || arity == 5)) ||
             (IsOp(call, "tile.move") && arity == 1);
    case PipeType::M:
      return (IsOp(call, "tile.matmul") && arity == 2) ||
             (IsOp(call, "tile.matmul_acc") && (arity == 3 || arity == 4));
    case PipeType::S:
      return IsOp(call, "tile.read") && arity == 2;
    case PipeType::V:
      if (arity == 1) return IsOp(call, "tile.cast") || IsOp(call, "tile.abs");
      return arity == 2 &&
             (IsOp(call, "tile.add") || IsOp(call, "tile.sub") || IsOp(call, "tile.mul") ||
              IsOp(call, "tile.minimum") || IsOp(call, "tile.maximum") || IsOp(call, "tile.full") ||
              IsOp(call, "tile.row_sum") || IsOp(call, "tile.row_max") || IsOp(call, "tile.row_min") ||
              IsOp(call, "tile.col_expand"));
    default:
      return false;
  }
}

std::optional<Rectangle> StaticShape(const std::vector<ExprPtr>& values) {
  if (values.size() != 2) return std::nullopt;
  const auto rows = transform_utils::EvalConstInt(values[0]);
  const auto cols = transform_utils::EvalConstInt(values[1]);
  if (!rows || !cols || *rows < 0 || *cols < 0) return std::nullopt;
  return Rectangle{*rows, *cols};
}

struct Window {
  const Var* origin;
  Rectangle shape;
  Rectangle start;
  Rectangle valid;
  DataType dtype;

  bool operator==(const Window& rhs) const {
    return origin == rhs.origin && shape == rhs.shape && start == rhs.start && valid == rhs.valid &&
           dtype == rhs.dtype;
  }
};

using Origins = std::unordered_map<const Var*, const Var*>;

// A store result forwards a GM descriptor. A data handoff additionally
// needs a nonempty in-bounds window on that same underlying tensor.
std::optional<Window> GmWindow(const CallPtr& call, const TileTypePtr& tile, const Origins& origins) {
  const bool store = IsOp(call, "tile.store");
  const auto gm = AsVarLike(call->args_[store ? 2 : 0]);
  const auto type = gm ? As<TensorType>(gm->GetType()) : nullptr;
  const auto offsets = As<MakeTuple>(call->args_[1]);
  if (!type || !tile || type->dtype_ != tile->dtype_ || !offsets ||
      !tensor_view_semantics::IsStaticContiguousTensor(*type) ||
      GetIntKwarg(call->kwargs_, "cache", 0) != 0 || GetIntKwarg(call->kwargs_, "atomic", 0) != 0) {
    return std::nullopt;
  }
  const auto origin = origins.find(gm.get());
  const auto shape = StaticShape(type->shape_);
  const auto start = StaticShape(offsets->elements_);
  const auto valid = StaticShape(GetValidShape(tile));
  if (origin == origins.end() || !shape || !start || !valid || !(*valid)[0] || !(*valid)[1] ||
      (*shape)[1] <= 1 ||
      (*shape)[0] > std::numeric_limits<int64_t>::max() / (*shape)[1] / type->dtype_.GetByte()) {
    return std::nullopt;
  }
  for (size_t i = 0; i < 2; ++i) {
    if ((*start)[i] > (*shape)[i] || (*valid)[i] > (*shape)[i] - (*start)[i]) return std::nullopt;
  }
  if (type->tensor_view_ &&
      (type->tensor_view_->pad != PadValue::null ||
       (!type->tensor_view_->valid_shape.empty() && StaticShape(type->tensor_view_->valid_shape) != shape))) {
    return std::nullopt;
  }
  return Window{origin->second, *shape, *start, *valid, type->dtype_};
}

enum class Alias { Same, Disjoint, Unknown };

Alias CompareWindows(const std::optional<Window>& a, const std::optional<Window>& b) {
  if (!a || !b || a->origin != b->origin || a->shape != b->shape || a->dtype != b->dtype) {
    return Alias::Unknown;
  }
  for (size_t i = 0; i < 2; ++i) {
    if (a->start[i] + a->valid[i] <= b->start[i] || b->start[i] + b->valid[i] <= a->start[i]) {
      return Alias::Disjoint;
    }
  }
  // PTOAS A2/A3 emits MTE3→MTE2 for both matching and intersecting
  // ND windows, even with separate local allocations.
  return Alias::Same;
}

// The scalar emitter widens a Boolean to index. Prove identical local
// DMA geometry for both possible origins without inventing a predicate.
PhysicalAccess DescribeSlot(const FootprintAnalysis& footprints, const OperationSite& site,
                            const SlotEffects& slot, Direction direction, const Definitions& definitions,
                            const VisitFacts& visit) {
  auto access = footprints.Describe(site, slot, direction, visit);
  const auto call = As<Call>(site.operation);
  if (access.bytes || !slot.is_result || direction != Direction::Write || !IsOp(call, "tile.load")) {
    return access;
  }
  const auto offsets = As<MakeTuple>(call->args_[1]);
  if (!offsets || offsets->elements_.size() != 2) return access;
  for (const auto& value : offsets->elements_) {
    const auto def = definitions.find(AsVarLike(value).get());
    const auto cast = As<Cast>(def == definitions.end() ? value : def->second);
    if (!cast || GetScalarDtype(cast) != DataType::INDEX ||
        GetScalarDtype(cast->operand_) != DataType::BOOL) {
      continue;
    }
    if (visit.values.count(value.get())) continue;
    auto bounds = visit;
    bounds.values[value.get()] = 0;
    const auto low = footprints.Describe(site, slot, direction, bounds);
    bounds.values[value.get()] = 1;
    const auto high = footprints.Describe(site, slot, direction, bounds);
    const auto tile = As<TileType>(slot.binding->GetType());
    if (footprints.WholeLocal(tile, low) && footprints.WholeLocal(tile, high)) return low;
  }
  return access;
}

// Expand only a complete, checked footprint. Pitched rows must retain
// their gaps, and an over-budget access must never leave a usable prefix.
std::shared_ptr<const ByteRanges> PartialBytes(const PhysicalAccess& access, uint64_t extent) {
  if (!extent || !access.bytes) return {};
  const auto runs = ExactRuns(extent, *access.bytes);
  if (!runs || runs->empty()) return {};
  ByteRanges ranges;
  for (const auto& run : *runs) {
    if (run.count > kMaxRanges - ranges.size() || (run.count > 1 && run.pitch < run.width)) return {};
    for (uint64_t i = 0; i < run.count; ++i) {
      const auto begin = run.offset + i * run.pitch;
      ranges.push_back({begin, begin + run.width});
    }
  }
  std::sort(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) { return a.begin < b.begin; });
  return std::make_shared<const ByteRanges>(std::move(ranges));
}

bool SameDependency(const Completion& a, const Completion& b) {
  return a.producer == b.producer && a.receiver == b.receiver && a.site == b.site && a.prefix == b.prefix &&
         a.occurrence == b.occurrence;
}

bool SameWait(const Completion& a, const Completion& b) {
  return SameDependency(a, b) && a.uncertain == b.uncertain;
}

bool SameWaits(const std::vector<Completion>& a, const std::vector<Completion>& b) {
  return std::equal(a.begin(), a.end(), b.begin(), b.end(), SameWait);
}

struct Producer {
  size_t site;
  const Var* binding;
  bool whole;
  const Var* root;
  std::vector<Completion> waits;
  std::shared_ptr<const Producer> previous;
  size_t occurrence = 0;
  bool read = false;
  // A retired dynamic issue can still carry dependencies. Its old ID
  // must never be treated as a static issue or assigned to a later visit.
  bool retired = false;

  bool SameIssue(const Producer& rhs) const {
    return site == rhs.site && binding == rhs.binding && whole == rhs.whole && root == rhs.root &&
           occurrence == rhs.occurrence && read == rhs.read && retired == rhs.retired &&
           SameWaits(waits, rhs.waits);
  }
};

struct Store {
  std::shared_ptr<const Producer> producer;
  std::optional<Window> window;
  // Only prerequisites of the issue precede every byte written. A
  // dependency on one overlapping write is a completion fact only.
  std::vector<Completion> starts;

  bool operator==(const Store& rhs) const {
    return window == rhs.window && producer->SameIssue(*rhs.producer) && SameWaits(starts, rhs.starts);
  }
};

// A static signal snapshots the last producer before the set. Later
// operations on that pipe are outside the corresponding wait.
struct Signal {
  PipeType producer;
  PipeType receiver;
  size_t region;
  std::vector<Completion> waits;

  bool operator==(const Signal& rhs) const {
    return producer == rhs.producer && receiver == rhs.receiver && region == rhs.region &&
           SameWaits(waits, rhs.waits);
  }
};

struct Deliveries {
  // Keep the receiver's prior requirements, including those from
  // earlier issues on that pipe. Snapshot at set, never at wait.
  struct Entry {
    size_t region;
    Completion wait;
    bool explicit_wait;

    bool operator==(const Entry& rhs) const {
      return region == rhs.region && explicit_wait == rhs.explicit_wait && SameWait(wait, rhs.wait);
    }
  };
  std::vector<Entry> entries;
  bool overflow = false;

  bool operator==(const Deliveries& rhs) const { return overflow == rhs.overflow && entries == rhs.entries; }

  void Record(size_t region, const Completion& wait, bool explicit_wait) {
    for (auto& entry : entries) {
      if (entry.region == region && SameWait(entry.wait, wait)) {
        entry.explicit_wait |= explicit_wait;
        return;
      }
      if (entry.region == region && entry.explicit_wait == explicit_wait &&
          SameDependency(entry.wait, wait)) {
        entry.wait.uncertain &= wait.uncertain;
        return;
      }
    }
    if (entries.size() == 32) {
      overflow = true;
      return;
    }
    entries.push_back({region, wait, explicit_wait});
  }
};

}  // namespace

struct NativeHistory {
  std::shared_ptr<const Producer> writers;
  size_t depth = 0;
  bool truncated = false;
  size_t clock = 0;
  std::vector<Store> stores;
  bool gm_unknown = false;
  bool delivery_unknown = false;
  bool signals_unknown = false;
  std::array<std::optional<Signal>, 8> signals{};
  std::array<Deliveries, PipeType::ALL> delivered{};
  std::array<std::optional<size_t>, PipeType::ALL> last{};
};

bool SameHistory(const std::shared_ptr<const NativeHistory>& lhs,
                 const std::shared_ptr<const NativeHistory>& rhs) {
  if (lhs == rhs) return true;
  // An empty history can be materialized on just one arm of a branch.
  static const auto empty = std::make_shared<const NativeHistory>();
  const auto& a = lhs ? lhs : empty;
  const auto& b = rhs ? rhs : empty;
  if (a->depth != b->depth || a->truncated != b->truncated || a->clock != b->clock ||
      a->stores != b->stores || a->gm_unknown != b->gm_unknown || a->signals != b->signals ||
      a->delivery_unknown != b->delivery_unknown || a->signals_unknown != b->signals_unknown ||
      a->delivered != b->delivered || a->last != b->last) {
    return false;
  }
  auto x = a->writers.get();
  auto y = b->writers.get();
  while (x != y) {
    if (!x || !y || !x->SameIssue(*y)) return false;
    x = x->previous.get();
    y = y->previous.get();
  }
  return true;
}

std::shared_ptr<const NativeHistory> RecoverHistory(const std::shared_ptr<const NativeHistory>& incoming,
                                                    const EffectFlags& effects) {
  // A dropped occurrence cannot be interpreted as retired or reused as a
  // later signal cutoff. Keep the loss even if the skipped body is empty.
  auto next = std::make_shared<NativeHistory>();
  const bool global = effects.unsupported || effects.unbounded_local;
  next->truncated = global || effects.local || (incoming && (incoming->truncated || incoming->writers));
  next->gm_unknown =
      global || effects.gm || (incoming && (incoming->gm_unknown || !incoming->stores.empty()));
  next->delivery_unknown =
      global || effects.local || effects.gm || effects.events || effects.omitted ||
      (incoming &&
       (incoming->delivery_unknown ||
        std::any_of(incoming->last.begin(), incoming->last.end(),
                    [](const auto& issue) { return issue.has_value(); }) ||
        std::any_of(incoming->delivered.begin(), incoming->delivered.end(),
                    [](const auto& delivery) { return delivery.overflow || !delivery.entries.empty(); })));
  next->signals_unknown = global || effects.events ||
                          (incoming && (incoming->signals_unknown ||
                                        std::any_of(incoming->signals.begin(), incoming->signals.end(),
                                                    [](const auto& token) { return token.has_value(); })));
  return next;
}

void NormalizeHistory(std::shared_ptr<const NativeHistory>& history, const std::vector<size_t>& live) {
  if (!history) return;
  auto next = std::make_shared<NativeHistory>(*history);
  next->clock = live.size();
  // An exact wait needs the same issue. A signal prefix instead retains
  // every surviving issue up to its original cutoff, even if the cutoff
  // itself has retired. Zero denotes the empty dynamic prefix.
  const auto rank = [&](size_t occurrence) -> size_t {
    const auto it = std::lower_bound(live.begin(), live.end(), occurrence);
    return it != live.end() && *it == occurrence ? static_cast<size_t>(it - live.begin()) + 1 : 0;
  };
  const auto rebase = [&](Completion& wait) {
    if (!wait.occurrence) return true;
    if (wait.prefix) {
      wait.occurrence = std::upper_bound(live.begin(), live.end(), wait.occurrence) - live.begin();
      return true;
    }
    wait.occurrence = rank(wait.occurrence);
    return wait.occurrence != 0;
  };
  const auto normalize_waits = [&](std::vector<Completion>& waits) {
    std::vector<Completion> retained;
    for (auto wait : waits) {
      if (!rebase(wait)) continue;
      if (std::none_of(retained.begin(), retained.end(),
                       [&](const auto& known) { return SameWait(known, wait); })) {
        retained.push_back(wait);
      }
    }
    waits = std::move(retained);
  };
  const auto normalize_producer = [&](const Producer& old) {
    auto producer = old;
    producer.previous.reset();
    if (producer.occurrence) {
      producer.occurrence = rank(producer.occurrence);
      producer.retired = !producer.occurrence;
    }
    normalize_waits(producer.waits);
    return producer;
  };
  // Only a full write supersedes earlier uses of this root. Keep a
  // retired writer for value provenance, but a retired reader with no
  // live dependencies cannot affect any later overwrite.
  std::unordered_set<const Var*> overwritten;
  std::vector<Producer> producers;
  for (auto old = history->writers.get(); old; old = old->previous.get()) {
    if (overwritten.count(old->root)) continue;
    auto producer = normalize_producer(*old);
    if (producer.retired && producer.waits.empty() && producer.read) continue;
    if (producer.whole && !producer.read) overwritten.insert(producer.root);
    if (producer.retired && std::any_of(producers.begin(), producers.end(),
                                        [&](const auto& known) { return known.SameIssue(producer); }))
      continue;
    producers.push_back(std::move(producer));
  }
  next->depth = producers.size();
  next->writers.reset();
  for (auto it = producers.rbegin(); it != producers.rend(); ++it) {
    it->previous = std::move(next->writers);
    next->writers = std::make_shared<Producer>(std::move(*it));
  }
  next->stores.clear();
  for (const auto& old : history->stores) {
    auto producer = normalize_producer(*old.producer);
    if (producer.retired && producer.waits.empty()) continue;
    Store store{std::make_shared<Producer>(std::move(producer)), old.window, old.starts};
    normalize_waits(store.starts);
    if (std::find(next->stores.begin(), next->stores.end(), store) == next->stores.end()) {
      next->stores.push_back(std::move(store));
    }
  }
  for (auto& signal : next->signals) {
    if (signal) normalize_waits(signal->waits);
  }
  for (auto& delivery : next->delivered) {
    auto entries = std::move(delivery.entries);
    delivery.entries.clear();
    for (auto& entry : entries) {
      if (rebase(entry.wait)) delivery.Record(entry.region, entry.wait, entry.explicit_wait);
    }
  }
  history = std::move(next);
}

namespace {

bool SupportedLowering(const NativeExecution& context, const CallPtr& call) {
  return call && context.SupportedWorker() && (!IsOp(call, "tile.create") || call->args_.size() == 1) &&
         (!IsOp(call, "tile.alloc") || call->args_.size() == 2) &&
         context.backend.GetOpInfo(call->op_->name_) &&
         context.backend.CheckOpSupport(call).status == backend::OpSupportStatus::Supported;
}

bool SupportedOrdering(const NativeExecution& context, const CallPtr& call);
bool FullWait(const NativeExecution& context, const OperationSite& site, const CallPtr& call);

StaticCoverage Cover(const NativeExecution& context, const OperationSite& site, const CallPtr& call) {
  const auto& effects = site.effects;
  StaticCoverage coverage;
  auto& flags = coverage.flags;
  flags.ordering = effects.ordering != Ordering::None;
  flags.events = IsOp(call, "system.set_flag") || IsOp(call, "system.wait_flag");
  flags.gm = flags.unbounded_local = effects.may_have_unlisted_effects;
  bool declared = !effects.may_have_unlisted_effects;
  for (const auto& slot : effects.slots) {
    // Ties have no separate data access. Check their storage anyway:
    // a conflicting declaration cannot certify the operand's physical base.
    if (!slot.aliased_argument && slot.read.kind == Effect::Never && slot.write.kind == Effect::Never)
      continue;
    const auto storage = context.footprints.Storage(site, slot);
    if (storage.space == MemorySpace::DDR) {
      flags.gm |= slot.read.kind != Effect::Never || slot.write.kind != Effect::Never;
      continue;
    }
    if (!slot.binding || !storage.space || !storage.base) {
      flags.unbounded_local = true;
      flags.gm |= !storage.space;
      continue;
    }
    const auto* root = storage.base.get();
    declared &= slot.role != Role::Unknown && slot.read.kind != Effect::Unknown &&
                slot.write.kind != Effect::Unknown && !context.carried.count(root) &&
                context.footprints.LocalExtent(As<TileType>(slot.binding->GetType())).has_value();
    if (slot.read.kind != Effect::Never) coverage.touches.emplace_back(root, Direction::Read);
    if (slot.write.kind != Effect::Never) coverage.touches.emplace_back(root, Direction::Write);
  }

  // Distinguish an operation outside the modeled issue set from a
  // failure to materialize a supported issue on a particular visit.
  const bool modeled = effects.evidence == ExecutionMemoryAccessEvidence::NoAccess ||
                       (effects.pipe && NativeIssue(call, *effects.pipe));
  flags.local = !coverage.touches.empty();
  const bool local_data = declared && !flags.unbounded_local && !flags.gm && !flags.ordering && flags.local &&
                          effects.pipe && *effects.pipe != PipeType::ALL &&
                          effects.evidence == ExecutionMemoryAccessEvidence::Functional;
  if (!SupportedLowering(context, call)) {
    coverage.failure = IssueFailure::Unsupported;
  } else if (effects.ordering == Ordering::Explicit) {
    // A modeled barrier or event needs the worker-specific ordering
    // contract. Other supported zero-slot operations can lose completion
    // without concealing a local access. Never infer a wait from them.
    if (!declared || !effects.slots.empty() || !call->args_.empty() ||
        ((flags.events || core_affinity::IsPipeBarrier(call)) && !SupportedOrdering(context, call))) {
      coverage.failure = IssueFailure::Unsupported;
    } else if (!flags.events && !FullWait(context, site, call)) {
      coverage.failure = IssueFailure::OmittedOrdering;
    }
  } else if (!modeled) {
    coverage.failure = local_data ? IssueFailure::OmittedLocalData : IssueFailure::Unsupported;
  }
  flags.unsupported = !declared || flags.unbounded_local || coverage.failure == IssueFailure::Unsupported;
  flags.omitted =
      coverage.failure == IssueFailure::OmittedLocalData || coverage.failure == IssueFailure::OmittedOrdering;
  return coverage;
}

bool SupportedOrdering(const NativeExecution& context, const CallPtr& call) {
  if (!call->args_.empty()) return false;
  const auto core = call->GetKwarg<std::string>("core_type", "");
  return core.empty() || (core == "aiv" && context.function->func_type_ == FunctionType::AIV) ||
         (core == "aic" && context.function->func_type_ == FunctionType::AIC);
}

bool FullWait(const NativeExecution& context, const OperationSite& site, const CallPtr& call) {
  return site.effects.ordering == Ordering::Explicit && IsOp(call, "system.bar_all") &&
         SupportedOrdering(context, call);
}

class NativeBuilder {
 public:
  NativeBuilder(const NativeExecution& context, const VisitFacts& visit, NativeHistory& history)
      : context_(context),
        visit_(visit),
        history_(history),
        sites_(context.sites),
        backend_(context.backend) {}

  IssueFailure Build(size_t id, ExecutionIssue& issue) {
    const auto& site = sites_[id];
    const auto call = As<Call>(site.operation);
    const auto failure = context_.coverage[id].failure;
    if (failure != IssueFailure::None) return failure;
    if (site.effects.ordering == Ordering::Explicit) {
      if (context_.full_wait[id]) {
        issue.waits.push_back({PipeType::ALL, PipeType::ALL});
        if (site.path.id == 0) {
          history_.stores.clear();
          history_.delivered = {};
          history_.last = {};
          history_.gm_unknown = false;
          history_.delivery_unknown = false;
        }
      } else {
        const auto ordering_failure = OrderingIssue(id, call, issue);
        if (ordering_failure != IssueFailure::None) return ordering_failure;
      }
    } else if (IsOp(call, "tile.create") && site.result) {
      // A new local declaration starts an untouched generation. It
      // issues no write, including when a later MAD consumes old Acc.
      const auto tile = As<TileType>(site.result->GetType());
      if (context_.footprints.LocalDeclaration(tile)) {
        const auto* root = GetDefinedMemRef(tile)->base_.get();
        if (!context_.carried.count(root) && (!site.path.in_loop || !context_.multiple_writers.count(root))) {
          issue.fresh.push_back(root);
        }
      }
    } else if (site.effects.evidence != ExecutionMemoryAccessEvidence::NoAccess) {
      const auto data_failure = DataIssue(id, call, issue);
      if (data_failure != IssueFailure::None) return data_failure;
    }
    for (const auto& wait : issue.waits) {
      if (wait.receiver != PipeType::ALL) {
        history_.delivered[wait.receiver].Record(site.path.id, wait,
                                                 site.effects.ordering == Ordering::Explicit);
      }
    }
    return IssueFailure::None;
  }

 private:
  const Producer* Find(const Var* root) const {
    auto producer = history_.writers.get();
    for (size_t i = 0; producer && i < 64; ++i) {
      if (producer->root == root && !producer->read) return producer;
      producer = producer->previous.get();
    }
    return nullptr;
  }

  void Publish(size_t id, const Var* binding, const Var* root, bool whole,
               const std::vector<Completion>& waits, size_t occurrence, bool read = false) {
    if (history_.depth == 64) {
      context_.diagnostics.Record("writer_history_truncated", history_.depth);
      history_.writers.reset();
      history_.truncated = true;
      history_.depth = 0;
    }
    history_.writers = std::make_shared<Producer>(
        Producer{id, binding, whole, root, waits, history_.writers, occurrence, read});
    ++history_.depth;
  }

  IssueFailure OrderingIssue(size_t id, const CallPtr& call, ExecutionIssue& issue) {
    const auto& path = sites_[id].path;
    if (path.in_loop || history_.signals_unknown || history_.delivery_unknown) return IssueFailure::Event;
    const auto src = GetIntKwarg(call->kwargs_, "src_pipe", -1);
    const auto dst = GetIntKwarg(call->kwargs_, "dst_pipe", -1);
    const auto event = GetIntKwarg(call->kwargs_, "event_id", -1);
    if (src < 0 || dst < 0 || src >= PipeType::ALL || dst >= PipeType::ALL || src == dst || event < 0 ||
        event >= static_cast<int>(history_.signals.size())) {
      return IssueFailure::Event;
    }
    auto& token = history_.signals[event];
    if (IsOp(call, "system.set_flag")) {
      if (token || history_.delivered[src].overflow) return IssueFailure::Event;
      token = Signal{static_cast<PipeType>(src), static_cast<PipeType>(dst), path.id, {}};
      if (history_.last[src])
        token->waits.push_back(
            {token->producer, token->receiver, history_.last[src], true, false, history_.clock});
      for (const auto& entry : history_.delivered[src].entries) {
        auto wait = entry.wait;
        wait.receiver = token->receiver;
        token->waits.push_back(wait);
      }
      return IssueFailure::None;
    }
    if (!token || token->producer != src || token->receiver != dst || token->region != path.id)
      return IssueFailure::Event;
    issue.waits = std::move(token->waits);
    token.reset();
    return IssueFailure::None;
  }

  static bool Deliver(std::vector<Completion>& waits, Completion wait, PipeType receiver, bool uncertain) {
    wait.receiver = receiver;
    wait.uncertain |= uncertain;
    for (auto& known : waits) {
      if (!SameDependency(known, wait)) continue;
      // An independent proof takes precedence over a possible dependency.
      known.uncertain &= wait.uncertain;
      return true;
    }
    if (waits.size() >= 32) return false;
    waits.push_back(wait);
    return true;
  }

  // Forward a producer's own required waits only via a verified release
  // of that issue. A chain of unrelated pipe names supplies no dependency.
  bool Require(const Producer& predecessor, ExecutionIssue& issue, bool uncertain = false) {
    const auto pipe = *sites_[predecessor.site].effects.pipe;
    if (!predecessor.retired &&
        !Deliver(issue.waits, {pipe, issue.pipe, predecessor.site, false, false, predecessor.occurrence},
                 issue.pipe, uncertain))
      return false;
    for (const auto& wait : predecessor.waits) {
      if ((wait.receiver == pipe || wait.receiver == PipeType::ALL) &&
          !Deliver(issue.waits, wait, issue.pipe, uncertain))
        return false;
    }
    return true;
  }

  bool ScalarInputs(size_t id, const ExprPtr& value, ExecutionIssue& issue, unsigned& budget) {
    if (!value || !budget) return false;
    --budget;
    if (As<ConstInt>(value) || As<ConstBool>(value) || As<ConstFloat>(value)) return true;
    if (const auto var = AsVarLike(value)) {
      if (context_.scalar_inputs.count(var.get()) || context_.loop_indices.count(var.get()) ||
          visit_.values.count(var.get()))
        return true;
      if (const auto* source = Find(var.get())) return Require(*source, issue);
      const auto def = context_.definitions.find(var.get());
      if (def == context_.definitions.end()) return false;
      return ScalarInputs(id, def->second, issue, budget);
    }
    if (const auto unary = As<UnaryExpr>(value)) return ScalarInputs(id, unary->operand_, issue, budget);
    if (const auto binary = As<BinaryExpr>(value)) {
      return ScalarInputs(id, binary->left_, issue, budget) &&
             ScalarInputs(id, binary->right_, issue, budget);
    }
    if (const auto tuple = As<MakeTuple>(value)) {
      for (const auto& element : tuple->elements_) {
        if (!ScalarInputs(id, element, issue, budget)) return false;
      }
      return true;
    }
    return false;
  }

  bool Dma(size_t id, const CallPtr& call, ExecutionIssue& issue, bool nonempty) {
    const bool store = IsOp(call, "tile.store");
    if (call->args_.size() != 3 && (store || call->args_.size() != 4)) return false;
    const auto tile = As<TileType>((store ? call->args_[0] : sites_[id].result)->GetType());
    // A changed live descriptor can invalidate a static GM window.
    // Require independently proved local activity on the same transfer.
    const auto window = nonempty ? GmWindow(call, tile, context_.origins) : std::nullopt;
    if (history_.gm_unknown || (store && history_.stores.size() == 8)) {
      context_.diagnostics.Record("store_history_unavailable", history_.stores.size());
      return false;
    }
    std::vector<Completion> finished;
    if (store) finished = issue.waits;
    for (const auto& prior : history_.stores) {
      const auto alias = CompareWindows(prior.window, window);
      if (alias == Alias::Disjoint) continue;
      if (alias != Alias::Same) context_.diagnostics.Record("unresolved_alias");
      if (!store) {
        if (!Require(*prior.producer, issue, alias != Alias::Same)) return false;
        continue;
      }
      // An ordered overlapping write carries the prior issue's prerequisites
      // to completion. The first store can still be active at the second
      // issue, and an earlier overlap might have involved different bytes.
      for (const auto& wait : prior.starts) {
        if (!Deliver(finished, wait, issue.pipe, alias != Alias::Same)) return false;
      }
    }
    if (store) {
      // A signal on this pipe observes completion, including the write
      // dependencies that do not order starts of later issues.
      for (const auto& wait : finished) {
        history_.delivered[issue.pipe].Record(sites_[id].path.id, wait, false);
      }
      history_.stores.push_back(
          {std::make_shared<Producer>(
               Producer{id, nullptr, nonempty, nullptr, std::move(finished), nullptr, issue.occurrence}),
           window, issue.waits});
    }
    return true;
  }

  IssueFailure DataIssue(size_t id, const CallPtr& call, ExecutionIssue& issue) {
    const auto& site = sites_[id];
    const auto& effects = site.effects;
    if (!effects.pipe || effects.may_have_unlisted_effects) return IssueFailure::Effects;
    issue.pipe = *effects.pipe;
    if (site.path.in_loop) issue.occurrence = ++history_.clock;
    const bool dma = IsOp(call, "tile.load") || IsOp(call, "tile.store");
    if (dma && !site.result) return IssueFailure::Dma;
    bool nonempty = false;
    unsigned budget = 32;
    for (const auto& arg : call->args_) {
      if ((As<ScalarType>(arg->GetType()) || As<MakeTuple>(arg)) && !ScalarInputs(id, arg, issue, budget)) {
        return IssueFailure::Dependency;
      }
    }
    for (size_t i = 0; i < effects.slots.size(); ++i) {
      const auto& slot = effects.slots[i];
      if (!slot.binding || slot.role == Role::Unknown) return IssueFailure::Effects;
      const auto tile = As<TileType>(slot.binding->GetType());
      if (!tile) {
        if (!dma || !As<TensorType>(slot.binding->GetType())) return IssueFailure::Effects;
        continue;
      }
      for (const auto direction : {Direction::Read, Direction::Write}) {
        const auto& effect = direction == Direction::Read ? slot.read : slot.write;
        if (effect.kind == Effect::Never) continue;
        const auto physical =
            DescribeSlot(context_.footprints, site, slot, direction, context_.definitions, visit_);
        const bool active = !physical.bytes || !physical.bytes->empty();
        if (!physical.storage.base || !physical.storage.space) return IssueFailure::Alias;
        if (!physical.bytes && effect.kind != Effect::Always) return IssueFailure::Footprint;
        const auto* root = physical.storage.base.get();
        const bool whole = context_.footprints.WholeLocal(tile, physical);
        if (!physical.bytes) context_.diagnostics.Record("unresolved_footprint");
        const auto extent = context_.footprints.LocalExtent(tile).value_or(0);
        issue.accesses.push_back({i, direction, root, physical.storage.space, whole, active, extent,
                                  whole ? nullptr : PartialBytes(physical, extent)});
        if (!active) continue;
        nonempty |= physical.bytes.has_value();
        if (direction == Direction::Read) {
          const auto* producer = Find(root);
          if (!producer && history_.truncated) return IssueFailure::Dependency;
          if (producer) {
            // TGETVAL consumes one scalar lane even when the legacy
            // footprint only recognizes direct loads and literal fills.
            // A full direct writer and a static in-bounds lane suffice
            // for readiness, without asserting a new physical footprint.
            bool reads = physical.bytes.has_value();
            if (!reads && IsOp(call, "tile.read") && backend::SupportsTileScalarAccess(backend_, call)) {
              const auto indices = As<MakeTuple>(call->args_[1]);
              const auto lane = StaticShape(indices->elements_);
              const auto valid = StaticShape(GetValidShape(tile));
              reads = lane && valid && (*lane)[0] < (*valid)[0] && (*lane)[1] < (*valid)[1];
            }
            const bool direct = reads && producer->binding == slot.binding.get() && producer->whole;
            if (!Require(*producer, issue, !direct)) return IssueFailure::Dependency;
          }
        } else {
          // A new logical generation can still overwrite the same
          // physical buffer. The last writer and every reader since
          // that write need their own completion on the receiver.
          auto prior = history_.writers.get();
          for (; prior; prior = prior->previous.get()) {
            if (prior->root != root) continue;
            if (!Require(*prior, issue, !whole || !prior->whole)) return IssueFailure::Dependency;
            if (!prior->read && prior->whole) break;
          }
          if (!prior && history_.truncated &&
              (site.path.in_loop || context_.multiple_writers.count(root) || context_.carried.count(root))) {
            return IssueFailure::Dependency;
          }
        }
      }
    }
    // Explicit waits cover subsequent issues on the named receiver.
    // An earlier data issue may have ordered this issue's start, but
    // a shared pipe alone does not establish that order.
    const auto& delivered = history_.delivered[issue.pipe];
    if (delivered.overflow) {
      context_.diagnostics.Record("delivery_overflow");
      return IssueFailure::Dependency;
    }
    for (const auto& entry : delivered.entries) {
      const bool uncertain = !entry.explicit_wait || (entry.region != site.path.id && site.path.in_loop);
      if (!Deliver(issue.waits, entry.wait, issue.pipe, uncertain)) return IssueFailure::Dependency;
    }
    if (dma && !Dma(id, call, issue, nonempty)) return IssueFailure::Dma;
    const auto& finished = IsOp(call, "tile.store") ? history_.stores.back().producer->waits : issue.waits;
    // Publish only after every read has observed the incoming writers.
    for (const auto& access : issue.accesses) {
      if (access.active) {
        const auto& slot = effects.slots[access.slot];
        Publish(id, slot.binding.get(), access.root, access.whole, finished, issue.occurrence,
                access.direction == Direction::Read);
        if (access.direction == Direction::Write && site.path.in_loop && slot.is_result && access.whole &&
            !context_.carried.count(access.root) && !context_.multiple_writers.count(access.root)) {
          issue.fresh.push_back(access.root);
        }
      }
    }
    if (IsOp(call, "tile.read") && site.result) {
      Publish(id, site.result.get(), site.result.get(), true, finished, issue.occurrence);
    }
    history_.last[issue.pipe] = id;
    return IssueFailure::None;
  }

  const NativeExecution& context_;
  const VisitFacts& visit_;
  NativeHistory& history_;
  const std::vector<OperationSite>& sites_;
  const backend::Backend& backend_;
};

}  // namespace

NativeExecution::NativeExecution(const backend::Backend& backend, const FunctionPtr& function,
                                 const ExecutionControl& control, const std::vector<OperationSite>& sites,
                                 const FootprintAnalysis& footprints)
    : backend(backend), function(function), sites(sites), footprints(footprints) {
  diagnostics.enabled = LoggerManager::GetLevel() <= LogLevel::DEBUG;
  for (const auto& param : function->params_) {
    if (As<TensorType>(param->GetType())) origins.emplace(param.get(), param.get());
    if (As<ScalarType>(param->GetType())) scalar_inputs.insert(param.get());
  }
  for (const auto& point : control.points) {
    if (const auto assign = As<AssignStmt>(point.statement)) {
      definitions.emplace(assign->var_.get(), assign->value_);
    }
    if (const auto loop = As<LoopStmt>(point.statement)) {
      if (const auto counted = As<ForStmt>(loop); counted && counted->kind_ == ForKind::Sequential) {
        loop_indices.insert(counted->loop_var_.get());
      }
      for (const auto& arg : loop->iter_args_) {
        if (const auto ref = GetTypeMemRef(arg->GetType())) carried.insert((*ref)->base_.get());
      }
    }
  }
  std::unordered_set<const Var*> seen;
  full_wait.reserve(sites.size());
  coverage.reserve(sites.size());
  for (const auto& site : sites) {
    const auto call = As<Call>(site.operation);
    coverage.push_back(Cover(*this, site, call));
    full_wait.push_back(coverage.back().failure == IssueFailure::None && FullWait(*this, site, call));
    if (site.result && IsOp(call, "tile.store") && call->args_.size() == 3) {
      const auto origin = origins.find(AsVarLike(call->args_[2]).get());
      if (origin != origins.end()) origins.emplace(site.result.get(), origin->second);
    }
    for (const auto& slot : site.effects.slots) {
      if (!slot.binding || slot.write.kind == Effect::Never) continue;
      const auto tile = As<TileType>(slot.binding->GetType());
      if (!tile || !tile->memref_) continue;
      const auto* root = GetDefinedMemRef(tile)->base_.get();
      if (!seen.insert(root).second) multiple_writers.insert(root);
    }
  }
}

bool NativeExecution::SupportedWorker() const {
  return footprints.NativeDsaRP() && IsInCoreType(function->func_type_);
}

std::vector<ExecutionIssue> NativeExecution::Layout() const {
  std::vector<ExecutionIssue> issues;
  for (const auto& site : sites) {
    auto& issue = issues.emplace_back();
    if (!site.effects.pipe || !NativeIssue(As<Call>(site.operation), *site.effects.pipe)) continue;
    issue.pipe = *site.effects.pipe;
    for (size_t i = 0; i < site.effects.slots.size(); ++i) {
      const auto& slot = site.effects.slots[i];
      const auto tile = slot.binding ? As<TileType>(slot.binding->GetType()) : nullptr;
      if (!tile || !tile->memref_) continue;
      const auto* root = GetDefinedMemRef(tile)->base_.get();
      for (const auto direction : {Direction::Read, Direction::Write}) {
        const auto& effect = direction == Direction::Read ? slot.read : slot.write;
        if (effect.kind != Effect::Never) {
          issue.accesses.push_back({i, direction, root, tile->memory_space_, true, true,
                                    footprints.LocalExtent(tile).value_or(0)});
        }
      }
    }
  }
  return issues;
}

ExecutionIssue NativeExecution::Visit(size_t id, const VisitFacts& visit,
                                      std::shared_ptr<const NativeHistory>& history) const {
  auto updated = history ? std::make_shared<NativeHistory>(*history) : std::make_shared<NativeHistory>();
  ExecutionIssue issue;
  const auto failure = NativeBuilder(*this, visit, *updated).Build(id, issue);
  if (failure == IssueFailure::None) {
    if (diagnostics.enabled && std::any_of(issue.waits.begin(), issue.waits.end(),
                                           [](const auto& wait) { return wait.uncertain; })) {
      diagnostics.Record("uncertain_delivery");
    }
    if (issue.pipe != PipeType::ALL || sites[id].effects.ordering == Ordering::Explicit) {
      history = std::move(updated);
    }
    return issue;
  }
  // Discard the partially built issue. Only a certified static omission
  // can confine loss to known effects. A failed dynamic check cannot.
  const auto flags = coverage[id].Loss(failure);
  diagnostics.Record(flags.unsupported ? "unsupported_issue" : "omitted_issue");
  if (failure == IssueFailure::OmittedOrdering) {
    // No local or GM access is possible. Keep existing writer provenance
    // and occurrence numbers, but do not forward a stale delivery or signal.
    updated->delivery_unknown = true;
    updated->delivered = {};
    updated->last = {};
    updated->signals_unknown |= std::any_of(updated->signals.begin(), updated->signals.end(),
                                            [](const auto& token) { return token.has_value(); });
    updated->signals = {};
    history = std::move(updated);
  } else {
    history = RecoverHistory(history, flags);
  }
  issue = {};
  issue.opaque = true;
  issue.failure = failure;
  return issue;
}

}  // namespace pypto::ir::dsa_adapter
