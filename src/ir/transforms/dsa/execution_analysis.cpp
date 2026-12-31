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

#include "src/ir/transforms/dsa/execution_analysis.h"

#include <algorithm>
#include <any>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <queue>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/ir/transforms/dsa/execution_native.h"
#include "src/ir/transforms/dsa/loop_partition.h"

namespace pypto::ir::dsa_adapter {
namespace execution_detail {

bool Bound::Valid() const {
  return var && lo <= hi && period > 0 && width > 0 && (period == 1 ? width == 1 : width < period);
}

int64_t Bound::Phase(int64_t n) const {
  const auto offset = (static_cast<__int128>(n) - origin) % period;
  return static_cast<int64_t>(offset < 0 ? offset + period : offset);
}

Bound::Match Bound::ComparePhase(const Bound& other) const {
  if (!Valid() || !other.Valid() || var != other.var || period != other.period || period == 1)
    return Match::Unsupported;
  // Measure both arcs from the existing origin. The new arc can wrap
  // into the old one even when it starts beyond the old width.
  const auto offset = Phase(other.origin);
  if (offset == 0 && width == other.width) return Match::Equal;
  if (offset >= width && other.width <= period - offset) return Match::Disjoint;
  return Match::Unsupported;
}

bool Bound::SubsetOf(const Bound& prior) const {
  if (!Valid() || !prior.Valid() || var != prior.var || lo < prior.lo || hi > prior.hi) return false;
  if (prior.period == 1) return true;
  if (lo == hi) return prior.Phase(lo) < prior.width;
  // Containment of the entire repeating band suffices even for a
  // clipped interval. Different periods need a separate proof.
  return period == prior.period && prior.Phase(origin) <= prior.width - width;
}

std::optional<bool> Bound::Clip(int64_t low, int64_t high) {
  if (!Valid()) return std::nullopt;
  low = std::max(lo, low);
  high = std::min(hi, high);
  if (low > high) return false;
  // Snap inward in a wider type. Even at INT64_MAX a next residue
  // outside the interval proves emptiness without wrapping an endpoint.
  __int128 first = low;
  __int128 last = high;
  if (period != 1) {
    const auto start = Phase(low);
    const auto end = Phase(high);
    if (start >= width) first += period - start;
    if (end >= width) last -= end - width + 1;
  }
  if (first > last) return false;
  // Both endpoints now lie inside [low, high].
  lo = static_cast<int64_t>(first);
  hi = static_cast<int64_t>(last);
  return true;
}

bool Bound::operator==(const Bound& rhs) const {
  return var == rhs.var && lo == rhs.lo && hi == rhs.hi && period == rhs.period && origin == rhs.origin &&
         width == rhs.width;
}

std::optional<bool> RestrictBounds(std::vector<Bound>& bounds, const IndexRange& allowed, bool exclude,
                                   ExecutionDiagnostics* diagnostics, size_t& cost) {
  // Charge the copy and lookup even if the insertion or restriction fails.
  cost += 1 + 2 * bounds.size();
  auto trial = bounds;
  auto it = std::find_if(trial.begin(), trial.end(),
                         [&](const auto& bound) { return bound.var == allowed.parameter; });
  if (it == trial.end()) {
    if (trial.size() == kMaxBindings) {
      if (diagnostics) diagnostics->Record("scalar_bounds", trial.size() + 1);
      return std::nullopt;
    }
    trial.push_back(
        {allowed.parameter, std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max()});
    it = std::prev(trial.end());
  }
  const auto original = *it;
  auto feasible = it->Clip(allowed.lo, allowed.hi);
  if (exclude && feasible) {
    if (!*feasible) return true;
    const auto low = it->lo;
    const auto high = it->hi;
    *it = original;
    if (low == original.lo && high == original.hi) return false;
    // The opposite endpoint proves that stepping past the removed
    // interval is representable, including at the signed extrema.
    if (low == original.lo)
      feasible = it->Clip(high + 1, original.hi);
    else if (high == original.hi)
      feasible = it->Clip(original.lo, low - 1);
    else
      return std::nullopt;  // A hole requires a disjunction.
  }
  if (feasible && *feasible) bounds = std::move(trial);
  return feasible;
}

}  // namespace execution_detail
namespace {

using Kind = ControlEdge::Kind;
constexpr size_t kPipes = PipeType::ALL;
static_assert(kPipes <= std::numeric_limits<uint8_t>::digits);
constexpr uint8_t kAllReceivers = (1U << kPipes) - 1;
constexpr size_t kMaxAlternatives = 16;
constexpr unsigned kExpressionNodes = 32;
constexpr size_t kMaxSpans = 32;
constexpr size_t kMaxRoots = 64;
using execution_detail::Bound;
using execution_detail::kMaxBindings;

uint8_t Receivers(PipeType pipe) {
  return pipe == PipeType::ALL ? kAllReceivers : static_cast<uint8_t>(1U << pipe);
}

// Only issues with partial accesses need visit-specific byte lists.
// Whole accesses retain the existing compact ordinal representation.
using PartialRanges = std::vector<std::shared_ptr<const ByteRanges>>;
using Details = std::shared_ptr<const PartialRanges>;

bool SameRanges(const std::shared_ptr<const ByteRanges>& a, const std::shared_ptr<const ByteRanges>& b) {
  return a == b ||
         (a && b && std::equal(a->begin(), a->end(), b->begin(), b->end(), [](const auto& x, const auto& y) {
            return x.begin == y.begin && x.end == y.end;
          }));
}

bool SameDetails(const Details& a, const Details& b) {
  return a == b || (a && b && std::equal(a->begin(), a->end(), b->begin(), b->end(), SameRanges));
}

struct Coverage {
  bool whole = false;
  std::shared_ptr<const ByteRanges> partial{};
  bool Known() const { return whole || partial; }
};

Coverage Bytes(size_t access, uint64_t whole, const Details& details) {
  if (whole & (uint64_t{1} << access)) return {true};
  return {false, details && access < details->size() ? (*details)[access] : nullptr};
}

std::shared_ptr<const ByteRanges> Union(const ByteRanges& a, const ByteRanges& b) {
  ByteRanges ranges = a;
  ranges.insert(ranges.end(), b.begin(), b.end());
  std::sort(ranges.begin(), ranges.end(), [](const auto& x, const auto& y) { return x.begin < y.begin; });
  ByteRanges merged;
  for (const auto& range : ranges) {
    if (!merged.empty() && merged.back().end >= range.begin) {
      merged.back().end = std::max(merged.back().end, range.end);
    } else {
      if (merged.size() == kMaxRanges) return {};
      merged.push_back(range);
    }
  }
  return std::make_shared<const ByteRanges>(std::move(merged));
}

// A span represents every issued ordinal in a consecutive run on one
// producer, with identical pending receivers. No release order is assumed.
// Skipped ordinals leave gaps, and an independent wait clears only the
// receivers it covers.
struct Span {
  PipeType producer;
  size_t first;
  size_t last;
  uint8_t receivers;
  uint8_t uncertain = 0;
  uint64_t active = ~uint64_t{0};
  uint64_t whole = ~uint64_t{0};
  size_t occurrence = 0;
  Details details{};

  bool operator==(const Span& rhs) const {
    return producer == rhs.producer && first == rhs.first && last == rhs.last && receivers == rhs.receivers &&
           uncertain == rhs.uncertain && active == rhs.active && whole == rhs.whole &&
           occurrence == rhs.occurrence && SameDetails(details, rhs.details);
  }
};

enum class First : uint8_t { Untouched, Consumed, Unknown };

// Shared, bounded root changes. An opaque gap invalidates prior first-use
// evidence, even if a subsequent fence settles every pending access.
struct Touch {
  const Var* root;
  First use;
  std::shared_ptr<const Touch> previous;
  std::shared_ptr<const ByteRanges> consumed{};
};

// Parent links are proof bookkeeping only. The worklist arena owns them,
// so nested transfers share their enclosing context in constant space.
struct Frame {
  const Var* iv;
  const Frame* outer;
  size_t predecessor = std::numeric_limits<size_t>::max();

  bool SameEvidence(const Frame& rhs) const {
    return iv == rhs.iv && outer == rhs.outer && predecessor == rhs.predecessor;
  }
};

// Partition loop visits by whether they need no backedge, one backedge,
// or repeated backedges. This finite distinction protects entry and
// adjacent-visit proofs if the recurrent part loses correlation. It
// never limits how often a loop may run.
enum class Path : uint8_t { Entry, Successor, Recurrent };

// An unresolved branch may discharge only its own uncertainty. The
// point and alternative identify the same entry, even for equal facts
// arriving from different predecessors.
struct Guard {
  size_t point;
  size_t alternative;
  bool truth;
  bool joined = false;

  bool operator==(const Guard& rhs) const {
    return point == rhs.point && alternative == rhs.alternative && truth == rhs.truth && joined == rhs.joined;
  }
};

struct State {
  Path source = Path::Entry;
  Path path = Path::Entry;

  void EnterLoop() {
    source = path;
    path = Path::Entry;
  }

  size_t Class() const { return static_cast<size_t>(source) * 3 + static_cast<size_t>(path); }

  std::vector<Span> pending;
  std::array<uint8_t, kPipes> uncertain{};
  std::shared_ptr<const Touch> touches;
  size_t depth = 0;
  bool unknown_first = false;
  bool opaque_first = false;
  // An omitted transfer needs a covering wait before a static first-use
  // proof. Global loss is sticky even after the completion gap closes.
  bool needs_wait = false;
  // Backlinks into the corresponding header's reaching alternatives.
  // Used only to prove a recurrence. They are not lattice facts.
  Frame frame{};
  std::shared_ptr<const NativeHistory> history;
  std::vector<std::pair<const Var*, int64_t>> values;
  std::vector<Bound> bounds;
  bool ambiguous = false;
  std::optional<Guard> guard;
  uint64_t active = 0;
  uint64_t whole = 0;
  Details details;
  bool widened = false;
  bool saturated = false;
  // The solve owns this optional observer. It is never a lattice fact.
  ExecutionDiagnostics* diagnostics = nullptr;
  bool after_loop = false;

  bool operator==(const State& rhs) const { return guard == rhs.guard && SameFacts(rhs); }

  bool SameFacts(const State& rhs) const {
    if (source != rhs.source || path != rhs.path || widened != rhs.widened || pending != rhs.pending ||
        uncertain != rhs.uncertain || unknown_first != rhs.unknown_first ||
        opaque_first != rhs.opaque_first || needs_wait != rhs.needs_wait || depth != rhs.depth ||
        !SameHistory(history, rhs.history) || values != rhs.values || bounds != rhs.bounds ||
        ambiguous != rhs.ambiguous) {
      return false;
    }
    // Equal root changes can be produced independently at a diamond.
    // Shared tails stop the comparison early, even after a replay.
    auto lhs = touches;
    auto other = rhs.touches;
    while (lhs != other) {
      if (lhs->root != other->root || lhs->use != other->use || !SameRanges(lhs->consumed, other->consumed))
        return false;
      lhs = lhs->previous;
      other = other->previous;
    }
    return true;
  }

  // Quotient the loop-carried facts by their static issue, exact bytes and
  // pending receivers. Keep the newest representative of an identical
  // obligation. An older copy might outlive it, so losing the copy may
  // only weaken an exclusion, never establish one. Rank all surviving
  // issue identities and waits together in their original issue order.
  void Normalize() {
    std::vector<Span> live;
    for (auto it = pending.rbegin(); it != pending.rend(); ++it) {
      if (it->occurrence && std::any_of(live.begin(), live.end(), [&](const Span& newer) {
            if (!newer.occurrence) return false;
            auto same = *it;
            same.occurrence = newer.occurrence;
            return same == newer;
          })) {
        uncertain[it->producer] |= it->receivers;
      } else {
        live.push_back(*it);
      }
    }
    std::reverse(live.begin(), live.end());
    std::vector<size_t> ids;
    for (auto& span : live) {
      if (span.occurrence) {
        ids.push_back(span.occurrence);
        span.occurrence = ids.size();
      }
    }
    pending = std::move(live);
    NormalizeHistory(history, ids);
  }

  // An unmatched contribution from a joined arm cannot independently
  // certify fallthrough. Normalize the local copy, keeping the stored
  // alternative available for a complementary arm at the join.
  void NormalizeJoinedGuard() {
    if (guard && guard->joined) {
      guard.reset();
      ambiguous = true;
    }
  }

  void Opaque(const EffectFlags& loss) {
    if (guard) {
      guard.reset();
      ambiguous = true;
    }
    pending.clear();
    uncertain.fill(kAllReceivers);
    const bool global = loss.unbounded_local || loss.unsupported;
    if (global || loss.local) {
      touches.reset();
      depth = 0;
      unknown_first = true;
    }
    opaque_first |= global;
    needs_wait |= loss.omitted;
  }

  void Widen() {
    const auto loss = EffectFlags::Unknown();
    Opaque(loss);
    frame = {};
    values.clear();
    bounds.clear();
    if (history) history = RecoverHistory(history, loss);
    ambiguous = true;
    widened = true;
  }

  void Wait(Completion wait, std::optional<size_t> ordinal) {
    const auto mask = Receivers(wait.receiver);
    if (!ordinal && !wait.uncertain) {
      for (size_t pipe = 0; pipe < kPipes; ++pipe) {
        if (wait.producer == PipeType::ALL || pipe == static_cast<size_t>(wait.producer)) {
          uncertain[pipe] &= ~mask;
        }
      }
    }
    std::vector<Span> next;
    const auto first = ordinal && !wait.prefix ? *ordinal : 0;
    const auto last = ordinal.value_or(std::numeric_limits<size_t>::max());
    for (auto span : pending) {
      // Repeated native issues retain distinct IDs. A signal captures
      // the dynamic prefix at set, irrespective of lexical loop order.
      if (span.occurrence && ordinal) {
        const bool covered =
            wait.prefix ? span.occurrence <= wait.occurrence : span.occurrence == wait.occurrence;
        if (span.producer == wait.producer && covered) {
          if (wait.uncertain) {
            span.uncertain |= span.receivers & mask;
          } else {
            span.receivers &= ~mask;
            span.uncertain &= ~mask;
          }
        }
        if (span.receivers) next.push_back(span);
        continue;
      }
      if (wait.occurrence && !wait.prefix) {
        next.push_back(span);
        continue;
      }
      if ((wait.producer != PipeType::ALL && span.producer != wait.producer) || span.last < first ||
          span.first > last) {
        next.push_back(span);
        continue;
      }
      // Partial spans always represent a single ordinal and cannot split.
      if (span.first < first) {
        next.push_back(
            {span.producer, span.first, first - 1, span.receivers, span.uncertain, span.active, span.whole});
      }
      const auto end = span.last;
      span.first = std::max(span.first, first);
      span.last = std::min(end, last);
      const auto original = span;
      if (wait.uncertain) {
        span.uncertain |= span.receivers & mask;
      } else {
        span.receivers &= ~mask;
        span.uncertain &= ~mask;
      }
      if (span.receivers) next.push_back(span);
      if (end > last) {
        next.push_back({original.producer, last + 1, end, original.receivers, original.uncertain,
                        original.active, original.whole});
      }
    }
    ReplaceSpans(std::move(next), wait.producer);
  }

  void Publish(PipeType producer, size_t ordinal, size_t occurrence) {
    if (occurrence || details) {
      pending.push_back({producer, ordinal, ordinal, kAllReceivers, 0, active, whole, occurrence, details});
      if (pending.size() > kMaxSpans) ReplaceSpans(std::move(pending), producer);
      return;
    }
    // Reissuing restores every receiver for this ordinal alone. Keep
    // the masked neighbors on either side, then coalesce adjacent runs.
    std::vector<Span> next;
    const auto append = [&](const Span& span) {
      if (!next.empty() && !next.back().occurrence && !span.occurrence && !next.back().details &&
          !span.details && next.back().producer == span.producer && next.back().receivers == span.receivers &&
          next.back().uncertain == span.uncertain && next.back().active == span.active &&
          next.back().whole == span.whole && next.back().last + 1 == span.first) {
        next.back().last = span.last;
      } else {
        next.push_back(span);
      }
    };
    bool inserted = false;
    for (const auto& span : pending) {
      if (inserted || span.occurrence || span.details || span.producer < producer ||
          (span.producer == producer && span.last < ordinal)) {
        append(span);
        continue;
      }
      if (span.producer == producer && span.first < ordinal) {
        append({producer, span.first, ordinal - 1, span.receivers, span.uncertain, span.active, span.whole});
      }
      const bool previous = span.producer == producer && span.first <= ordinal;
      append({producer, ordinal, ordinal, kAllReceivers, 0, previous ? active | span.active : active,
              previous ? whole | span.whole : whole});
      inserted = true;
      if (span.producer != producer || span.first > ordinal) {
        append(span);
      } else if (span.last > ordinal) {
        append({producer, ordinal + 1, span.last, span.receivers, span.uncertain, span.active, span.whole});
      }
    }
    if (!inserted) append({producer, ordinal, ordinal, kAllReceivers, 0, active, whole});
    ReplaceSpans(std::move(next), producer);
  }

  void ReplaceSpans(std::vector<Span> next, PipeType producer) {
    if (next.size() > kMaxSpans) {
      if (diagnostics) diagnostics->Record("pending_overflow", next.size());
      // Preserve unrelated producers and their independent waits.
      uncertain[producer] = kAllReceivers;
      next.erase(std::remove_if(next.begin(), next.end(),
                                [producer](const Span& span) { return span.producer == producer; }),
                 next.end());
    }
    pending = std::move(next);
  }

  const Touch* Prior(const Var* root) const {
    for (auto touch = touches.get(); touch; touch = touch->previous.get()) {
      if (touch->root == root) return touch;
    }
    return nullptr;
  }

  void Mark(const Var* root, First use, std::shared_ptr<const ByteRanges> consumed = {}) {
    // Keep only the effective use per root. Accumulate exact partial
    // touches, losing first-use evidence if the union exceeds its bound.
    std::array<const Touch*, kMaxRoots> prefix;
    size_t count = 0;
    auto current = touches;
    while (current && current->root != root) {
      prefix[count++] = current.get();
      current = current->previous;
    }
    if (current) {
      if (use == First::Unknown && current->use == First::Consumed && !current->consumed) return;
      if (consumed && current->use == First::Consumed) {
        if (!current->consumed) return;
        consumed = Union(*current->consumed, *consumed);
        if (!consumed) {
          if (diagnostics) diagnostics->Record("first_use_ranges", kMaxRanges + 1);
          use = First::Unknown;
        }
      } else if (consumed && current->use == First::Unknown) {
        return;
      }
      if (current->use == use && current->consumed == consumed) return;
      auto changed = std::make_shared<Touch>(Touch{root, use, current->previous, std::move(consumed)});
      while (count) {
        const auto* old = prefix[--count];
        changed = std::make_shared<Touch>(Touch{old->root, old->use, changed, old->consumed});
      }
      touches = std::move(changed);
      return;
    }
    if (consumed && unknown_first) return;
    if (use == (unknown_first ? First::Unknown : First::Untouched)) return;
    if (depth == kMaxRoots) {
      if (diagnostics) diagnostics->Record("first_use_roots", depth + 1);
      touches.reset();
      depth = 0;
      unknown_first = true;
      if (consumed) return;
    }
    touches = std::make_shared<Touch>(Touch{root, use, touches, std::move(consumed)});
    ++depth;
  }

  void Consume(const ExecutionAccess& access) {
    const auto use = access.whole || access.partial ? First::Consumed : First::Unknown;
    Mark(access.root, use, access.partial);
  }

  std::optional<int64_t> Lookup(const Var* var) const {
    for (const auto& [key, number] : values) {
      if (var == key) return number;
    }
    return std::nullopt;
  }

  void Bind(const Var* var, std::optional<int64_t> value) {
    for (auto it = values.begin(); it != values.end(); ++it) {
      if (it->first != var) continue;
      if (value)
        it->second = *value;
      else
        values.erase(it);
      return;
    }
    if (!value) return;
    if (values.size() == kMaxBindings) {
      if (diagnostics) diagnostics->Record("scalar_bindings", values.size() + 1);
      Widen();
      return;
    }
    values.emplace_back(var, *value);
  }

  VisitFacts Visit() const {
    VisitFacts result;
    for (const auto& [var, value] : values) result.values.emplace(var, value);
    return result;
  }
};

using Alternatives = std::vector<State>;

// Per path class the order is inclusion of reachable alternatives,
// with a single greatest element for sets larger than the cap. A
// widened individual path still coexists with other witnesses. Saturation
// supersedes the entire class, including already propagated deltas.
// Keep indices stable for the header backlinks until the queue drains.
struct Reaching {
  Alternatives facts;
  size_t processed = 0;
  std::array<size_t, 9> sizes{};

  bool Superseded(const State& state) const {
    return !state.saturated && sizes[state.Class()] > kMaxAlternatives;
  }

  bool Join(State state, size_t& cost) {
    auto& size = sizes[state.Class()];
    if (size > kMaxAlternatives) return false;
    if (!state.saturated) {
      bool paired = false;
      bool precise = false;
      for (const auto& fact : facts) {
        ++cost;
        if (fact.Class() != state.Class()) continue;
        cost += fact.pending.size() + fact.values.size() + fact.bounds.size() + fact.depth;
        if (!fact.SameFacts(state)) continue;
        // Distinct live backlinks may support different cycles. Retain
        // them under the same cap as other alternatives. A path that
        // has already lost feasibility cannot use either proof.
        if (!state.ambiguous && !fact.frame.SameEvidence(state.frame)) continue;
        if (fact.guard == state.guard) return false;
        // An unmatched arm remains uncertain. A complementary normal
        // exit can add a precise alternative without retracting it.
        precise |= !fact.guard;
        paired |= state.guard && state.guard->joined && fact.guard && fact.guard->joined &&
                  state.guard->point == fact.guard->point &&
                  state.guard->alternative == fact.guard->alternative &&
                  state.guard->truth != fact.guard->truth;
      }
      if (paired) {
        if (precise) return false;
        state.guard.reset();
      }
    }
    if (state.saturated || size == kMaxAlternatives) {
      state.Widen();
      state.saturated = true;
      size = kMaxAlternatives + 1;
    } else {
      ++size;
    }
    facts.push_back(std::move(state));
    return true;
  }
};

// Evaluate only checked integer operations and independent input bindings.
// In particular a derived SSA predicate never gets a free truth value.
std::optional<int64_t> Evaluate(const ExprPtr& value, const NativeExecution& native, const State& state,
                                unsigned& budget) {
  if (!value || !budget) return std::nullopt;
  --budget;
  const auto type = As<ScalarType>(value->GetType());
  if (!type || !(type->dtype_.IsIndexLike() || type->dtype_ == DataType::BOOL)) return std::nullopt;
  if (const auto literal = As<ConstBool>(value)) return literal->value_;
  if (const auto literal = As<ConstInt>(value)) return literal->value_;
  if (const auto var = AsVarLike(value)) {
    if (const auto number = state.Lookup(var.get())) return number;
    for (const auto& bound : state.bounds) {
      if (bound.var == var.get() && bound.lo == bound.hi) return bound.lo;
    }
    const auto def = native.definitions.find(var.get());
    if (def == native.definitions.end()) return std::nullopt;
    return Evaluate(def->second, native, state, budget);
  }
  if (const auto unary = As<UnaryExpr>(value)) {
    const auto operand = Evaluate(unary->operand_, native, state, budget);
    if (!operand) return std::nullopt;
    if (As<Not>(unary)) return !*operand;
    if (As<Cast>(unary) && type->dtype_ == DataType::INDEX &&
        GetScalarDtype(unary->operand_) == DataType::BOOL)
      return *operand;
    if (As<Neg>(unary) && *operand != std::numeric_limits<int64_t>::min()) return -*operand;
    return std::nullopt;
  }
  const auto binary = As<BinaryExpr>(value);
  if (!binary) return std::nullopt;
  const auto lhs = Evaluate(binary->left_, native, state, budget);
  const auto rhs = Evaluate(binary->right_, native, state, budget);
  if (!lhs || !rhs) return std::nullopt;
  if (As<Eq>(binary)) return *lhs == *rhs;
  if (As<Ne>(binary)) return *lhs != *rhs;
  if (As<Le>(binary)) return *lhs <= *rhs;
  if (As<Lt>(binary)) return *lhs < *rhs;
  if (As<Ge>(binary)) return *lhs >= *rhs;
  if (As<Gt>(binary)) return *lhs > *rhs;
  if (As<And>(binary)) return *lhs && *rhs;
  if (As<Or>(binary)) return *lhs || *rhs;
  if (type->dtype_ != DataType::INDEX) return std::nullopt;
  int64_t result;
  if (As<Add>(binary) && !__builtin_add_overflow(*lhs, *rhs, &result)) return result;
  if (As<Sub>(binary) && !__builtin_sub_overflow(*lhs, *rhs, &result)) return result;
  if (As<Mul>(binary) && !__builtin_mul_overflow(*lhs, *rhs, &result)) return result;
  if (As<FloorDiv>(binary) && *lhs >= 0 && *rhs > 0) return *lhs / *rhs;
  if (As<FloorMod>(binary) && *rhs > 0) {
    result = *lhs % *rhs;
    return result < 0 ? result + *rhs : result;
  }
  return std::nullopt;
}

std::optional<int64_t> Evaluate(const ExprPtr& value, const NativeExecution& native, const State& state) {
  unsigned budget = kExpressionNodes;
  return Evaluate(value, native, state, budget);
}

constexpr int64_t kLow = std::numeric_limits<int64_t>::min();
constexpr int64_t kHigh = std::numeric_limits<int64_t>::max();

// Intersect all tests on one path in the original parameter domain.
// This includes the loop test, its guards and any later DMA constraint.
std::optional<bool> Refine(const ExprPtr& value, int64_t lo, int64_t hi, const NativeExecution* native,
                           State& state, size_t& cost, bool exclude = false) {
  std::optional<IndexRange> allowed;
  if (native) {
    allowed = ConstrainIndex(value, lo, hi, *native);
  } else if (const auto param = As<Var>(value)) {
    allowed = IndexRange{param.get(), lo, hi};
  }
  if (!allowed) {
    ++cost;
    return std::nullopt;
  }
  return execution_detail::RestrictBounds(state.bounds, *allowed, exclude, state.diagnostics, cost);
}

std::optional<bool> Restrict(const BinaryExprPtr& expr, bool truth, const NativeExecution& native,
                             State& state, size_t& cost) {
  auto value = Evaluate(expr->right_, native, state);
  const bool reversed = !value;
  if (reversed) value = Evaluate(expr->left_, native, state);
  if (!value) return std::nullopt;
  const auto& variable = reversed ? expr->right_ : expr->left_;
  if (As<Eq>(expr) || As<Ne>(expr)) {
    return Refine(variable, *value, *value, &native, state, cost, truth != static_cast<bool>(As<Eq>(expr)));
  }
  if (!As<Lt>(expr) && !As<Le>(expr) && !As<Gt>(expr) && !As<Ge>(expr)) return std::nullopt;
  const bool upper = ((As<Lt>(expr) || As<Le>(expr)) != reversed) == truth;
  const bool strict = (As<Lt>(expr) || As<Gt>(expr)) == truth;
  int64_t limit = *value;
  if (strict && __builtin_add_overflow(limit, upper ? -1 : 1, &limit)) return false;
  return Refine(variable, upper ? kLow : limit, upper ? limit : kHigh, &native, state, cost);
}

// The only counter in a loop state is the IR induction value. Control
// edges refine its exit predicate, including the zero-iteration bypass.
// A direct runtime parameter is constrained on this path, never guessed.
std::optional<int64_t> Scalar(const ExprPtr& value, const NativeExecution* native, const State& state) {
  if (native) return Evaluate(value, *native, state);
  if (auto var = AsVarLike(value)) return state.Lookup(var.get());
  return transform_utils::EvalConstInt(value);
}

std::optional<bool> LoopTest(const ForStmtPtr& loop, bool body, const NativeExecution* native, State& state,
                             size_t& cost) {
  const auto step = Scalar(loop->step_, native, state);
  const auto iv = state.Lookup(loop->loop_var_.get());
  if (step && *step && iv) {
    const bool up = *step > 0;
    if (const auto stop = Scalar(loop->stop_, native, state)) {
      return body == (up ? *iv < *stop : *iv > *stop);
    }
    int64_t limit = *iv;
    if (body && __builtin_add_overflow(limit, up ? 1 : -1, &limit)) return false;
    return Refine(loop->stop_, body == up ? limit : kLow, body == up ? kHigh : limit, native, state, cost);
  }
  return std::nullopt;
}

// The worklist joins sets of reaching facts. A stationary backedge can
// stand for any number of repetitions of that transfer. Check recurrence
// on this path only. Equal states from sibling branches do not form a cycle.
// For a periodic transfer advance by whole periods, preserving the phase
// at the next guard boundary and at a statically known normal exit.
// A successful proof covers every skipped exit and either advances to
// a new header or consumes the rest of the cycle. Failed proofs leave
// the ordinary backedge intact.
struct Cycle {
  std::optional<State> next;
  Alternatives exits;
};

std::optional<Cycle> CloseHeader(const ForStmtPtr& loop, const NativeExecution* native,
                                 const LoopPartitions* partitions, const Reaching& header, State state,
                                 size_t& cost) {
  if (state.ambiguous || !state.frame.outer) return std::nullopt;
  const auto* key = loop->loop_var_.get();
  const auto value = state.Lookup(key);
  const auto step = Scalar(loop->step_, native, state);
  if (!value || !step || !*step) return std::nullopt;
  const auto stop = Scalar(loop->stop_, native, state);
  const auto param = As<Var>(loop->stop_);
  const bool up = *step > 0;
  auto parent = state.frame.predecessor;
  auto origin = *value;
  for (size_t count = 0; parent < header.facts.size() && count < header.facts.size(); ++count) {
    const auto& prior = header.facts[parent];
    ++cost;
    if (header.Superseded(prior) || prior.ambiguous || prior.guard || prior.frame.iv != key ||
        prior.frame.outer != state.frame.outer || Scalar(loop->step_, native, prior) != step ||
        __builtin_sub_overflow(origin, *step, &origin) || prior.Lookup(key) != origin)
      return std::nullopt;
    parent = prior.frame.predecessor;
    int64_t delta;
    if (__builtin_sub_overflow(*value, origin, &delta)) return std::nullopt;
    // Check each actual predecessor before substituting tighter facts.
    // A missing binding would silently restore values excluded earlier.
    for (const auto& bound : prior.bounds) {
      cost += 1 + state.bounds.size();
      const auto current = std::find_if(state.bounds.begin(), state.bounds.end(),
                                        [&](const auto& b) { return b.var == bound.var; });
      if (current == state.bounds.end() || !current->SubsetOf(bound)) return std::nullopt;
    }
    cost += 1 + prior.pending.size() + prior.values.size() + prior.bounds.size() + state.bounds.size();
    auto projected = prior;
    projected.Bind(key, value);
    projected.bounds = state.bounds;
    if (!(projected == state)) continue;
    const auto end = up ? std::numeric_limits<int64_t>::max() : std::numeric_limits<int64_t>::min();
    const auto cut =
        partitions ? partitions->Boundary(key, origin, *step, delta) : std::optional<int64_t>(end);
    if (!cut) continue;
    auto last = stop.value_or(end);
    if (!stop && param) {
      cost += state.bounds.size();
      for (const auto& bound : state.bounds) {
        if (bound.var == param.get()) last = up ? bound.hi : bound.lo;
      }
    }
    const int64_t limit = up ? std::min(*cut, last) : std::max(*cut, last);
    if (up ? limit <= *value : limit >= *value) return std::nullopt;
    if (delta == std::numeric_limits<int64_t>::min() || *step == std::numeric_limits<int64_t>::min())
      return std::nullopt;
    const auto period = delta / *step;
    if (period <= 0 || delta % *step) return std::nullopt;
    Cycle cycle;
    if (period == 1 && limit == last) {
      // Only the exit edge is reachable here. For a runtime bound it
      // represents all feasible exits with this invariant state.
      state.Bind(key, last);
      state.frame.predecessor = std::numeric_limits<size_t>::max();
      cycle.next = std::move(state);
      return cycle;
    }
    // A terminal cycle can describe all remaining runtime exits by
    // residue. Rounding the largest stop to a multiple of the stride
    // would otherwise require an unrepresentable induction value.
    const bool terminal = !stop && period > 1 && limit == last;
    int64_t next = 0;
    if (!terminal) {
      const auto visits = transform_utils::ComputeStaticTripCount(*value, limit, *step);
      int64_t amount;
      if (__builtin_mul_overflow(visits / period, delta, &amount) || !amount ||
          __builtin_add_overflow(*value, amount, &next))
        return std::nullopt;
    }
    if (!stop && period > 1) {
      // Preserve the exits between this header and the next cut. A
      // later test of the runtime bound must see only matching phases.
      if (!param || (native && !native->scalar_inputs.count(param.get()))) return std::nullopt;
      // A precise runtime body edge already established this binding.
      cost += state.bounds.size();
      auto range = std::find_if(state.bounds.begin(), state.bounds.end(),
                                [&](const auto& b) { return b.var == param.get(); });
      if (range == state.bounds.end() || !range->Valid()) return std::nullopt;
      const auto slot = range - state.bounds.begin();
      const bool repeated = range->period != 1;
      if (repeated && state.diagnostics) {
        ++state.diagnostics->repeated_projections;
        state.diagnostics->Record("repeated_projection", range->period);
      }
      int64_t previous = last;
      int64_t first = 0;
      int64_t last_skipped;
      if (__builtin_sub_overflow(*value, *step, &last_skipped) ||
          __builtin_add_overflow(last_skipped, up ? 1 : -1, &last_skipped))
        return std::nullopt;
      if (!terminal && (__builtin_sub_overflow(next, *step, &previous) ||
                        __builtin_add_overflow(previous, up ? 1 : -1, &first)))
        return std::nullopt;
      // The induction phases are the header states on the cycle, in
      // reverse execution order. Each carries its own completion facts.
      size_t index = state.frame.predecessor;
      for (int64_t i = 0; i < period; ++i) {
        // Every link in this period was already checked above.
        const auto& prior = header.facts[index];
        cost += 1 + prior.pending.size() + prior.values.size() + prior.bounds.size() + state.bounds.size();
        auto phase = prior;
        index = phase.frame.predecessor;
        const auto iv = phase.Lookup(key);
        phase.bounds = state.bounds;
        if (!iv) return std::nullopt;
        auto& bound = phase.bounds[slot];
        auto residue = bound;
        residue.period = up ? delta : -delta;
        residue.width = up ? *step : -*step;
        // A positive step exits for iv-step < n <= iv, a negative
        // step for iv <= n < iv-step. Only the residue matters here.
        if (!residue.Valid()) return std::nullopt;
        residue.origin = *iv % residue.period;
        if (up) {
          if (residue.origin < 0) residue.origin += residue.period;
          residue.origin -= residue.width - 1;
        }
        if (repeated) {
          // Keep the original constraint, including its origin. All
          // exits remain local until every phase has passed this check.
          const auto match = bound.ComparePhase(residue);
          if (match == Bound::Match::Unsupported) {
            if (state.diagnostics) {
              ++state.diagnostics->repeated_unsupported;
              state.diagnostics->Record("repeated_unsupported");
            }
            return std::nullopt;
          }
          if (match == Bound::Match::Disjoint) {
            if (state.diagnostics) {
              ++state.diagnostics->repeated_disjoint;
              state.diagnostics->Record("repeated_disjoint");
            }
            continue;
          }
          if (state.diagnostics) {
            ++state.diagnostics->repeated_equal;
            state.diagnostics->Record("repeated_equal");
          }
        } else {
          bound = residue;
        }
        const auto feasible = bound.Clip(up ? last_skipped : previous, up ? previous : last_skipped);
        if (!feasible) return std::nullopt;
        if (!*feasible) continue;
        phase.Bind(key, std::nullopt);
        phase.frame = *phase.frame.outer;
        cycle.exits.push_back(std::move(phase));
      }
      if (terminal) return cycle;
      const auto remaining = range->Clip(up ? first : kLow, up ? kHigh : first);
      if (!remaining) return std::nullopt;
      if (!*remaining) return cycle;
    }
    state.Bind(key, next);
    state.frame.predecessor = std::numeric_limits<size_t>::max();
    cycle.next = std::move(state);
    return cycle;
  }
  return std::nullopt;
}

bool Follow(const ControlPoint& point, const ControlEdge& edge, State& state, const NativeExecution* native,
            size_t id, size_t alternative, std::deque<Frame>& frames, size_t& cost) {
  if (state.guard && (edge.kind == Kind::Enter || edge.kind == Kind::Backedge || edge.kind == Kind::Exit ||
                      edge.kind == Kind::Break || edge.kind == Kind::Continue || edge.kind == Kind::Return)) {
    state.guard.reset();
    state.ambiguous = true;
  }
  if (edge.kind == Kind::Enter) state.EnterLoop();
  if (edge.kind == Kind::Backedge) {
    state.path = state.path == Path::Entry ? Path::Successor : Path::Recurrent;
    // Once feasibility is unresolved, carrying different IV values
    // around the same cycle cannot establish a witness.
    if (state.ambiguous) state.Widen();
  }
  if (edge.kind == Kind::Opaque) state.Widen();
  if (state.widened) return true;
  if (edge.kind == Kind::Then || edge.kind == Kind::Else) {
    const auto branch = As<IfStmt>(point.statement);
    const bool truth = edge.kind == Kind::Then;
    if (!native) {
      const auto literal = branch ? As<ConstBool>(branch->condition_) : nullptr;
      return !literal || literal->value_ == truth;
    }
    if (const auto result = Evaluate(branch->condition_, *native, state)) return (*result != 0) == truth;
    if (const auto expr = As<BinaryExpr>(branch->condition_)) {
      if (const auto possible = Restrict(expr, truth, *native, state, cost)) return *possible;
    }
    if (!state.ambiguous && !state.guard && branch->return_vars_.empty()) {
      state.guard = Guard{id, alternative, truth};
    } else {
      state.ambiguous = true;
    }
    return true;
  }
  if (const auto loop = As<ForStmt>(point.statement)) {
    const auto* key = loop->loop_var_.get();
    if (edge.kind == Kind::Enter) {
      state.frame = {key, &frames.emplace_back(state.frame)};
    } else if (edge.kind == Kind::Body || edge.kind == Kind::Exit) {
      const auto possible = LoopTest(loop, edge.kind == Kind::Body, native, state, cost);
      if (possible && !*possible) return false;
      if (!possible) state.ambiguous = true;
      if (edge.kind == Kind::Body && state.frame.outer) state.frame.predecessor = alternative;
    } else if (edge.kind == Kind::Backedge) {
      const auto prior = state.Lookup(key);
      const auto step = Scalar(loop->step_, native, state);
      int64_t next;
      if (!prior || !step || __builtin_add_overflow(*prior, *step, &next)) {
        state.Bind(key, std::nullopt);
      } else {
        state.Bind(key, next);
      }
    }
  } else if (const auto loop = As<WhileStmt>(point.statement);
             loop && (edge.kind == Kind::Body || edge.kind == Kind::Exit)) {
    const auto condition = Scalar(loop->condition_, native, state);
    const bool body = edge.kind == Kind::Body;
    if (condition) {
      if ((*condition != 0) != body) return false;
    } else {
      const auto expr = As<BinaryExpr>(loop->condition_);
      const auto possible = native && expr ? Restrict(expr, body, *native, state, cost) : std::nullopt;
      if (possible && !*possible) return false;
      if (!possible) state.ambiguous = true;
    }
  }
  if (edge.kind == Kind::Enter && As<WhileStmt>(point.statement))
    state.frame = {nullptr, &frames.emplace_back(state.frame)};
  if (edge.kind == Kind::Backedge) state.Normalize();
  if (edge.kind == Kind::Exit || edge.kind == Kind::Break) {
    if (state.frame.outer) {
      state.Bind(state.frame.iv, std::nullopt);
      state.frame = *state.frame.outer;
    }
  }
  if (!edge.bindings.empty()) {
    std::vector<std::pair<const Var*, std::optional<int64_t>>> updates;
    for (const auto& [var, value] : edge.bindings) {
      if (As<ScalarType>(var->GetType())) updates.emplace_back(var.get(), Scalar(value, native, state));
    }
    for (const auto& [var, value] : updates) state.Bind(var, value);
  }
  return true;
}

// Every independent input doubles the alternatives. Stop collecting
// as soon as the product cannot be represented by one path class.
bool FitsChoices(size_t variables) {
  return variables < std::numeric_limits<size_t>::digits && (size_t{1} << variables) <= kMaxAlternatives;
}

// Split only on independent Boolean inputs referenced by the guard or
// loop bounds. Reuse an existing choice across separate ifs and visits.
void Inputs(const ExprPtr& value, const NativeExecution& native, const State& state,
            std::vector<const Var*>& missing, unsigned& budget) {
  if (!value || !budget || !FitsChoices(missing.size())) return;
  --budget;
  if (const auto var = AsVarLike(value)) {
    if (native.scalar_inputs.count(var.get())) {
      if (GetScalarDtype(var) == DataType::BOOL && !Evaluate(var, native, state) &&
          std::find(missing.begin(), missing.end(), var.get()) == missing.end()) {
        missing.push_back(var.get());
      }
    } else if (const auto def = native.definitions.find(var.get()); def != native.definitions.end()) {
      Inputs(def->second, native, state, missing, budget);
    }
  } else if (const auto unary = As<UnaryExpr>(value)) {
    Inputs(unary->operand_, native, state, missing, budget);
  } else if (const auto binary = As<BinaryExpr>(value)) {
    Inputs(binary->left_, native, state, missing, budget);
    Inputs(binary->right_, native, state, missing, budget);
  }
}

Alternatives Choices(const ControlPoint& point, const NativeExecution* native, State state, size_t& cost) {
  Alternatives result;
  if (!native || state.widened) {
    result.push_back(std::move(state));
    return result;
  }
  unsigned budget = kExpressionNodes;
  std::vector<const Var*> missing;
  if (const auto branch = As<IfStmt>(point.statement)) {
    Inputs(branch->condition_, *native, state, missing, budget);
  } else if (const auto loop = As<ForStmt>(point.statement)) {
    Inputs(loop->stop_, *native, state, missing, budget);
  } else if (const auto loop = As<WhileStmt>(point.statement)) {
    Inputs(loop->condition_, *native, state, missing, budget);
  }
  if (!FitsChoices(missing.size())) {
    // Let Follow attribute an unresolved branch to its own arms.
    // A loop bound has no corresponding pair of normal exits.
    if (!As<IfStmt>(point.statement)) state.ambiguous = true;
    missing.clear();
  }
  if (missing.empty()) {
    result.push_back(std::move(state));
    return result;
  }
  const size_t count = size_t{1} << missing.size();
  cost += count * (1 + state.pending.size() + state.values.size() + state.bounds.size());
  result.reserve(count);
  for (size_t mask = 0; mask < count; ++mask) {
    auto alternative = state;
    for (size_t i = 0; i < missing.size(); ++i) alternative.Bind(missing[i], (mask >> i) & 1);
    result.push_back(std::move(alternative));
  }
  return result;
}

// One converged visit. The pending producers and the bytes still fresh
// at this write must always come from the same execution alternative.
struct Observation {
  std::vector<Span> pending;
  uint8_t uncertain = 0;
  // Empty coverage excludes a write. A missing value leaves it unresolved.
  std::vector<std::optional<Coverage>> fresh;
};

// A may-set shared by all receivers. Each point can change at most
// kCapacity + 2 times: first reachability, distinct additions, then top.
// Only a certified full wait can clear top on the outgoing path.
struct PendingSites {
  static constexpr size_t kCapacity = 32;
  static constexpr size_t kAll = kCapacity + 1;
  std::array<size_t, kCapacity> ids{};
  std::optional<size_t> count;  // Unreachable, finite (including zero), or kAll.

  bool MayContain(size_t id) const {
    return !count || *count == kAll || std::binary_search(ids.begin(), ids.begin() + *count, id);
  }

  void Add(size_t id) {
    if (MayContain(id)) return;
    if (*count == kCapacity) {
      count = kAll;
      return;
    }
    const auto end = ids.begin() + *count;
    const auto pos = std::lower_bound(ids.begin(), end, id);
    std::move_backward(pos, end, end + 1);
    *pos = id;
    ++*count;
  }

  bool Join(const PendingSites& other) {
    if (!other.count || count == kAll) return false;
    if (!count || other.count == kAll) {
      *this = other;
      return true;
    }
    std::array<size_t, 2 * kCapacity> merged;
    const auto end = std::set_union(ids.begin(), ids.begin() + *count, other.ids.begin(),
                                    other.ids.begin() + *other.count, merged.begin());
    const size_t size = end - merged.begin();
    if (size == *count) return false;
    count = std::min(size, kAll);
    if (size <= kCapacity) std::copy(merged.begin(), end, ids.begin());
    return true;
  }
};

struct Site {
  PipeType pipe;
  size_t ordinal;
  std::vector<ExecutionAccess> accesses;
  std::vector<bool> first_lexical;
  std::vector<Observation> before;
  uint64_t eligible = 0;
  uint64_t incoming = 0;
  PendingSites pending_before{};
  bool full_wait = false;
  bool root_wait = false;

  void Observe(State& state) {
    Observation visit;
    bool possible = false;
    for (size_t i = 0; i < accesses.size(); ++i) {
      const auto bit = uint64_t{1} << i;
      if (!(state.active & bit)) continue;
      if (!state.ambiguous && !state.guard && Bytes(i, state.whole, state.details).Known()) eligible |= bit;
      if (accesses[i].direction != Direction::Write) continue;
      auto bytes = FirstWrite(state, i);
      if (bytes && !bytes->Known()) continue;
      if (state.ambiguous || state.guard) bytes.reset();
      if (bytes) incoming |= bit;
      if (!possible) visit.fresh.resize(accesses.size(), Coverage{});
      visit.fresh[i] = std::move(bytes);
      possible = true;
    }
    if (!possible) return;
    const auto mask = Receivers(pipe);
    for (size_t i = 0; i < kPipes; ++i) {
      if (state.uncertain[i] & mask) visit.uncertain |= uint8_t{1} << i;
    }
    for (auto& span : state.pending) {
      if (span.receivers & mask) visit.pending.push_back(std::move(span));
    }
    if (visit.uncertain || !visit.pending.empty()) before.push_back(std::move(visit));
  }

  // Return the subset still untouched after earlier and simultaneous
  // reads. Empty is a definite exclusion, nullopt is unresolved.
  std::optional<Coverage> FirstWrite(const State& state, size_t access) const {
    const auto* touch = state.Prior(accesses[access].root);
    const auto first = touch ? touch->use : state.unknown_first ? First::Unknown : First::Untouched;
    if (state.needs_wait ||
        (first == First::Unknown && (touch || state.opaque_first || !first_lexical[access]))) {
      return std::nullopt;
    }
    if (first == First::Consumed && !touch->consumed) return Coverage{};
    auto bytes = Bytes(access, state.whole, state.details);
    if (!bytes.Known()) return std::nullopt;
    if (first != First::Consumed) return bytes;
    const auto extent = accesses[access].extent;
    if (bytes.whole && !extent) return std::nullopt;
    ByteRanges remaining;
    const ByteRanges full{{0, extent}};
    for (auto range : bytes.whole ? full : *bytes.partial) {
      for (const auto& used : *touch->consumed) {
        if (range.begin >= used.end || range.end <= used.begin) continue;
        if (range.begin < used.begin) remaining.push_back({range.begin, used.begin});
        range.begin = std::max(range.begin, used.end);
      }
      if (range.begin < range.end) remaining.push_back(range);
      if (remaining.size() > kMaxRanges) return std::nullopt;
    }
    if (remaining.empty()) return Coverage{};
    return Coverage{false, std::make_shared<const ByteRanges>(std::move(remaining))};
  }
};

// The common event map assigns these direct operations to independent
// engines. Their shared tile space needs a handoff on a conflicting
// reuse, even though no such handoff is needed for independent roots.
bool CompatiblePipes(const ExecutionAccess& old, const ExecutionAccess& next, PipeType from, PipeType to) {
  if (!old.space && !next.space) return true;  // Synthetic issues supply the resource contract.
  if (!old.space || old.space != next.space) return false;
  const auto pair = [&](PipeType a, PipeType b) { return (from == a && to == b) || (from == b && to == a); };
  switch (*old.space) {
    case MemorySpace::Vec:
      return pair(PipeType::V, PipeType::MTE2) || pair(PipeType::MTE3, PipeType::MTE2) ||
             pair(PipeType::V, PipeType::MTE3);
    case MemorySpace::Mat:
      return pair(PipeType::MTE1, PipeType::MTE2);
    case MemorySpace::Left:
    case MemorySpace::Right:
      return pair(PipeType::M, PipeType::MTE1);
    case MemorySpace::Acc:
      return pair(PipeType::M, PipeType::FIX);
    default:
      return false;
  }
}

bool SyntheticFullWait(const ExecutionIssue& issue) {
  if (issue.opaque || issue.pipe != PipeType::ALL || !issue.accesses.empty() || !issue.fresh.empty() ||
      issue.waits.size() != 1)
    return false;
  const auto& wait = issue.waits.front();
  return wait.producer == PipeType::ALL && wait.receiver == PipeType::ALL && !wait.site && !wait.uncertain &&
         !wait.prefix && !wait.occurrence;
}

struct Worklist {
  const ExecutionControl& control;
  const std::vector<ExecutionIssue>& issues;
  const NativeExecution* context;
  ExecutionDiagnostics* diagnostics;
  std::vector<bool> loop_exits;
  std::vector<Site> sites;
  size_t work = 0;
  size_t limit = 0;
  std::vector<bool> cyclic;
  // Only immutable inputs with complete use coverage have a last rank.
  std::vector<size_t> ranks;
  std::unordered_map<const Var*, size_t> last_use;
  std::optional<LoopPartitions> partitions;
  std::vector<Reaching> inputs;
  enum class Component { Correlated, Summary };
  struct Task {
    size_t point;
    Component component;
  };
  std::vector<std::array<bool, 2>> queued;
  std::vector<PendingSites> summaries;
  std::deque<Frame> frames;
  std::deque<Task> pending;

  // A finite loop's continuation depends on both preheader arrivals
  // and loss of precision at its test, in either order.
  struct Continuation {
    size_t source;
    std::optional<size_t> exit;
  };
  std::unordered_map<size_t, Continuation> continuations;

  Worklist(const ExecutionControl& graph, const std::vector<ExecutionIssue>& layout,
           const NativeExecution* native)
      : control(graph),
        issues(layout),
        context(native),
        diagnostics(native && native->diagnostics.enabled ? &native->diagnostics : nullptr),
        cyclic(graph.regions.size()),
        inputs(graph.points.size()),
        queued(graph.points.size()) {}

  void ObservePoint(size_t id, size_t visit_class, const char* stage) {
    if (!diagnostics) return;
    diagnostics->point = id;
    diagnostics->visit_class = visit_class;
    diagnostics->stage = stage;
  }

  bool Charge(size_t amount = 1) {
    if (amount > limit - work) {
      if (diagnostics) diagnostics->Record("work_limit", work);
      return false;
    }
    work += amount;
    return true;
  }

  // Iterative Kosaraju over the original graph, including unreachable
  // points and all backedges. A use anywhere in a loop stays live across
  // the entire SCC. Kahn's order uses the smallest point of each ready
  // component, so successor scheduling cannot affect the rank.
  bool RankControl() {
    const size_t count = control.points.size();
    // Bound the two traversals, condensation and rank assignment by
    // the original point and edge counts before allocating scratch space.
    for (const auto& point : control.points) {
      if (!Charge(6) || !Charge(point.successors.size() * 4)) return false;
    }
    std::vector<std::vector<size_t>> incoming(count);
    std::vector<bool> seen(count);
    std::vector<size_t> order;
    std::vector<std::pair<size_t, size_t>> stack;
    for (size_t start = 0; start < count; ++start) {
      if (seen[start]) continue;
      seen[start] = true;
      stack.emplace_back(start, 0);
      while (!stack.empty()) {
        auto& [id, next] = stack.back();
        const auto& edges = control.points[id].successors;
        if (next == edges.size()) {
          order.push_back(id);
          stack.pop_back();
          continue;
        }
        const auto target = edges[next++].target;
        incoming[target].push_back(id);
        if (!seen[target]) {
          seen[target] = true;
          stack.emplace_back(target, 0);
        }
      }
    }
    std::vector<size_t> component(count, count);
    std::vector<size_t> frontier;
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
      if (component[*it] != count) continue;
      const auto root = *it;
      component[root] = root;
      frontier.push_back(root);
      while (!frontier.empty()) {
        const auto id = frontier.back();
        frontier.pop_back();
        for (auto prior : incoming[id]) {
          if (component[prior] != count) continue;
          component[prior] = root;
          frontier.push_back(prior);
        }
      }
    }
    std::vector<size_t> minimum(count, count), degree(count);
    std::vector<std::vector<size_t>> successors(count);
    for (size_t id = 0; id < count; ++id) {
      const auto from = component[id];
      minimum[from] = std::min(minimum[from], id);
      for (const auto& edge : control.points[id].successors) {
        const auto to = component[edge.target];
        if (from != to) {
          successors[from].push_back(to);
          ++degree[to];
        }
      }
    }
    using Ready = std::pair<size_t, size_t>;
    std::priority_queue<Ready, std::vector<Ready>, std::greater<Ready>> ready;
    for (size_t id = 0; id < count; ++id) {
      if (minimum[id] != count && !degree[id]) ready.emplace(minimum[id], id);
    }
    ranks.resize(count);
    size_t rank = 0;
    while (!ready.empty()) {
      const auto id = ready.top().second;
      ready.pop();
      ranks[id] = rank++;
      for (auto target : successors[id]) {
        if (!--degree[target]) ready.emplace(minimum[target], target);
      }
    }
    for (size_t id = 0; id < count; ++id) ranks[id] = ranks[component[id]];
    return true;
  }

  // Build one consumer-to-operand graph per solve. Both expressions and
  // descriptors can be shared by many sites, including across loop visits.
  // Seed the actual uses first, then propagate maxima once in dependency
  // order. A cycle prevents its entire downstream cone from being proved
  // dead, even if a separate acyclic use of the same input was seen.
  struct Uses {
    struct Node {
      ExprPtr expr;
      TypePtr type;
      std::vector<size_t> operands{};
      size_t incoming = 0;
      size_t rank = 0;
    };

    Worklist& solve;
    std::vector<Node> nodes;
    std::unordered_map<const Expr*, size_t> expressions;
    std::unordered_map<const Type*, size_t> types;
    std::optional<size_t> parent;
    size_t rank = 0;
    bool complete = true;
    bool charged = true;

    explicit Uses(Worklist& worklist) : solve(worklist) {}

    bool Charge() {
      if (charged) charged = solve.Charge();
      return charged;
    }

    void Link(size_t id) {
      if (parent) {
        nodes[*parent].operands.push_back(id);
        ++nodes[id].incoming;
      } else {
        nodes[id].rank = std::max(nodes[id].rank, rank);
      }
    }

    void Add(const ExprPtr& value) {
      if (!value || !Charge()) return;
      auto [it, fresh] = expressions.emplace(value.get(), nodes.size());
      if (fresh) nodes.push_back({value, nullptr});
      Link(it->second);
    }

    void Add(const TypePtr& type) {
      if (!type || !Charge()) return;
      auto [it, fresh] = types.emplace(type.get(), nodes.size());
      if (fresh) nodes.push_back({nullptr, type});
      Link(it->second);
    }

    template <typename T>
    void AddAll(const std::vector<T>& values) {
      for (const auto& value : values) Add(value);
    }

    void Attributes(const std::vector<std::pair<std::string, std::any>>& attrs) {
      for (const auto& [key, value] : attrs) {
        if (!Charge()) return;
        ForEachAttrExpr(value, [&](const ExprPtr& expr) { Add(expr); });
        if (const auto* exprs = std::any_cast<std::vector<ExprPtr>>(&value)) AddAll(*exprs);
        if (const auto* type = std::any_cast<TypePtr>(&value)) Add(*type);
      }
    }

    void Seed(const ControlPoint& point) {
      const auto& stmt = point.statement;
      if (const auto assign = As<AssignStmt>(stmt)) {
        Add(assign->var_);
        Add(assign->value_);
      } else if (const auto eval = As<EvalStmt>(stmt)) {
        Add(eval->expr_);
      } else if (const auto ret = As<ReturnStmt>(stmt)) {
        // A multi-call return has one point per operation. The site
        // below covers each call, and only the last point returns.
        if (std::any_of(point.successors.begin(), point.successors.end(),
                        [](const auto& edge) { return edge.kind == Kind::Return; })) {
          AddAll(ret->value_);
        }
      } else if (const auto branch = As<IfStmt>(stmt)) {
        Add(branch->condition_);
      } else if (const auto loop = As<ForStmt>(stmt)) {
        Add(loop->loop_var_);
        Add(loop->start_);
        Add(loop->stop_);
        Add(loop->step_);
        Attributes(loop->attrs_);
      } else if (const auto loop = As<WhileStmt>(stmt)) {
        Add(loop->condition_);
      } else if (const auto scope = As<ScopeStmt>(stmt)) {
        Attributes(scope->attrs_);
        if (const auto spmd = As<SpmdScopeStmt>(scope)) Add(spmd->core_num_);
      } else if (stmt) {
        complete &= As<BreakStmt>(stmt) || As<ContinueStmt>(stmt);
      }
      if (point.site) {
        const auto& site = solve.context->sites[*point.site];
        Add(site.operation);
        Add(site.result);
        for (const auto& slot : site.effects.slots) {
          Add(slot.binding);
          Add(slot.read.condition);
          Add(slot.write.condition);
        }
      }
      for (const auto& edge : point.successors) {
        for (const auto& [var, value] : edge.bindings) {
          // A binding is evaluated at the source. Its result can also
          // feed a later use through a yield, carry or return variable.
          Add(var);
          Add(value);
          solve.last_use.erase(var.get());
          if (!charged || !var) return;
          parent = expressions.at(var.get());
          Add(value);
          parent.reset();
        }
      }
    }

    void Expand(const ExprPtr& expr) {
      Add(expr->GetType());
      if (const auto var = AsVarLike(expr)) {
        const auto def = solve.context->definitions.find(var.get());
        if (def != solve.context->definitions.end()) Add(def->second);
        if (const auto arg = As<IterArg>(expr)) Add(arg->initValue_);
      } else if (const auto binary = As<BinaryExpr>(expr)) {
        Add(binary->left_);
        Add(binary->right_);
      } else if (const auto unary = As<UnaryExpr>(expr)) {
        Add(unary->operand_);
      } else if (const auto tuple = As<MakeTuple>(expr)) {
        AddAll(tuple->elements_);
      } else if (const auto item = As<TupleGetItemExpr>(expr)) {
        Add(item->tuple_);
      } else if (const auto call = As<Call>(expr)) {
        AddAll(call->args_);
        Attributes(call->attrs_);
        Attributes(call->kwargs_);
      } else if (const auto submit = As<Submit>(expr)) {
        AddAll(submit->args_);
        AddAll(submit->deps_);
        AddAll(submit->resource_deps_);
        Add(submit->core_num_.value_or(nullptr));
        Add(submit->predicate_.value_or(nullptr));
        Attributes(submit->attrs_);
        Attributes(submit->kwargs_);
      } else if (const auto ref = As<MemRef>(expr)) {
        Add(ref->base_);
        Add(ref->byte_offset_);
        Add(ref->slot_index_.value_or(nullptr));
      } else if (const auto window = As<WindowBuffer>(expr)) {
        Add(window->base_);
        Add(window->size_);
      } else {
        complete &= As<ConstInt>(expr) || As<ConstBool>(expr) || As<ConstFloat>(expr);
      }
    }

    void Expand(const TypePtr& type) {
      if (const auto shaped = As<ShapedType>(type)) {
        AddAll(shaped->shape_);
        Add(shaped->memref_.value_or(nullptr));
        if (const auto tile = As<TileType>(type); tile && tile->tile_view_) {
          AddAll(tile->tile_view_->valid_shape);
          AddAll(tile->tile_view_->stride);
          Add(tile->tile_view_->start_offset);
        }
        if (const auto tensor = AsTensorTypeLike(type); tensor && tensor->tensor_view_) {
          AddAll(tensor->tensor_view_->valid_shape);
          AddAll(tensor->tensor_view_->stride);
        }
        if (const auto dist = As<DistributedTensorType>(type)) Add(dist->window_buffer_.value_or(nullptr));
      } else if (const auto array = As<TensorArrayType>(type)) {
        Add(array->element_type_);
      } else if (const auto tuple = As<TupleType>(type)) {
        AddAll(tuple->types_);
      }
    }

    bool Build() {
      const auto& function = solve.context->function;
      rank = solve.ranks[1];
      AddAll(function->return_types_);
      Attributes(function->attrs_);
      for (size_t id = 0; id < solve.control.points.size() && charged; ++id) {
        rank = solve.ranks[id];
        Seed(solve.control.points[id]);
      }
      for (size_t id = 0; id < nodes.size() && charged; ++id) {
        parent = id;
        // Adding children can reallocate nodes. Keep the owner alive
        // independently of the graph storage during expansion.
        const auto expr = nodes[id].expr;
        const auto type = nodes[id].type;
        if (expr)
          Expand(expr);
        else
          Expand(type);
      }
      if (!charged) return false;
      if (!complete) {
        solve.last_use.clear();
        return true;
      }
      std::vector<size_t> ready;
      if (!solve.Charge(nodes.size()) || !solve.Charge(solve.last_use.size())) return false;
      for (size_t id = 0; id < nodes.size(); ++id) {
        if (!nodes[id].incoming) ready.push_back(id);
      }
      while (!ready.empty()) {
        const auto id = ready.back();
        ready.pop_back();
        const auto& node = nodes[id];
        if (!solve.Charge(1 + node.operands.size())) return false;
        for (auto operand : node.operands) {
          auto& child = nodes[operand];
          child.rank = std::max(child.rank, node.rank);
          if (!--child.incoming) ready.push_back(operand);
        }
      }
      for (auto it = solve.last_use.begin(); it != solve.last_use.end();) {
        const auto found = expressions.find(it->first);
        if (found == expressions.end() || nodes[found->second].incoming) {
          it = solve.last_use.erase(it);
        } else {
          it->second = nodes[found->second].rank;
          ++it;
        }
      }
      return true;
    }
  };

  bool IndexInputs() {
    if (control.points.size() < 2) return true;
    const auto& function = context->function;
    for (size_t i = 0; i < function->params_.size(); ++i) {
      if (!Charge()) return false;
      const auto& param = function->params_[i];
      if (function->param_directions_[i] == ParamDirection::In && context->scalar_inputs.count(param.get()) &&
          GetScalarDtype(param) == DataType::BOOL && !context->definitions.count(param.get()) &&
          !context->loop_indices.count(param.get())) {
        last_use.emplace(param.get(), 0);
      }
    }
    return last_use.empty() || (RankControl() && Uses(*this).Build());
  }

  bool ProjectDeadInputs(size_t target, State& state) {
    if (last_use.empty() || state.values.empty()) return true;
    if (!Charge(state.values.size())) return false;
    auto& values = state.values;
    values.erase(std::remove_if(values.begin(), values.end(),
                                [&](const auto& binding) {
                                  const auto it = last_use.find(binding.first);
                                  return it != last_use.end() && it->second < ranks[target];
                                }),
                 values.end());
    return true;
  }

  ExecutionIssue Materialize(size_t id, const NativeExecution& context, State& state, size_t& cost) {
    // Intersect runtime GM origins with the legal partition. Keep this
    // constraint for guards and other transfers on later visits as well.
    const auto call = As<Call>(context.sites[id].operation);
    const bool store = IsOp(call, "tile.store");
    if ((store || IsOp(call, "tile.load")) && call->args_.size() >= 3) {
      const auto offsets = As<MakeTuple>(call->args_[1]);
      const auto tensor = As<TensorType>(call->args_[store ? 2 : 0]->GetType());
      const auto tile = As<TileType>(call->args_[0]->GetType());
      const auto partition = As<MakeTuple>(call->args_.back());
      // The emitter elides an empty transfer. For nonempty DMA the GM
      // window is the valid partition, even if the local allocation is larger.
      const auto valid = store && tile         ? GetValidShape(tile)
                         : !store && partition ? partition->elements_
                                               : std::vector<ExprPtr>{};
      if (offsets && offsets->elements_.size() == 2) {
        std::array<std::optional<int64_t>, 2> sizes;
        if (valid.size() == 2) {
          for (size_t i = 0; i < 2; ++i) sizes[i] = transform_utils::EvalConstInt(valid[i]);
        }
        const bool empty = sizes[0] == 0 || sizes[1] == 0;
        const bool supported = tensor && tensor->shape_.size() == 2 &&
                               tensor_view_semantics::IsStaticContiguousTensor(*tensor) &&
                               !call->GetKwarg<bool>("transpose", false) &&
                               (store ? call->args_.size() == 3 : call->args_.size() <= 4) && sizes[0] &&
                               sizes[1] && *sizes[0] > 0 && *sizes[1] > 0;
        // Both DMA axes must be legal together. A failed second axis
        // cannot leave a restriction from the first on the fallback path.
        cost += state.bounds.size();
        auto original = state.bounds;
        bool valid_dma = true;
        for (size_t i = 0; i < 2; ++i) {
          const auto& offset = offsets->elements_[i];
          const auto var = AsVarLike(offset);
          if (empty) continue;
          if (!supported) {
            if (var && context.scalar_inputs.count(var.get())) valid_dma = false;
            continue;
          }
          const auto dim = transform_utils::EvalConstInt(tensor->shape_[i]);
          const auto size = sizes[i];
          if (!dim || *dim < *size) {
            valid_dma = false;
            continue;
          }
          if (const auto concrete = Evaluate(offset, context, state)) {
            if (*concrete < 0 || *concrete > *dim - *size) valid_dma = false;
          } else if (const auto feasible = Refine(offset, 0, *dim - *size, &context, state, cost)) {
            if (!*feasible) valid_dma = false;
          } else {
            // An unmodelled offset cannot certify a later witness unless
            // every possible origin fits the valid GM partition.
            const auto def = context.definitions.find(var.get());
            const auto expr = def == context.definitions.end() ? offset : def->second;
            const auto cast = As<Cast>(expr);
            const auto mod = As<FloorMod>(expr);
            const auto divisor = mod ? Evaluate(mod->right_, context, state) : std::nullopt;
            const bool boolean = cast && GetScalarDtype(cast->operand_) == DataType::BOOL && *dim > *size;
            const bool bounded = divisor && *divisor > 0 && *divisor - 1 <= *dim - *size;
            if (!boolean && !bounded) valid_dma = false;
          }
        }
        if (!valid_dma) {
          state.bounds = std::move(original);
          state.ambiguous = true;
        }
      }
    }
    auto visit = state.Visit();
    cost += state.bounds.size();
    for (const auto& bound : state.bounds) {
      if (bound.lo == bound.hi) visit.values[bound.var] = bound.lo;
    }
    for (const auto& slot : context.sites[id].effects.slots) {
      for (const auto* effect : {&slot.read, &slot.write}) {
        if (effect->kind != Effect::If) continue;
        if (const auto predicate = Evaluate(effect->condition, context, state)) {
          visit.values[effect->condition.get()] = *predicate;
        }
      }
    }
    return context.Visit(id, visit, state.history);
  }

  bool Transfer(const ExecutionIssue& issue, size_t id, State& state, bool publish) {
    if (!Charge()) return false;
    const auto& site = sites[id];
    state.active = state.whole = 0;
    state.details.reset();
    if (std::any_of(issue.accesses.begin(), issue.accesses.end(),
                    [](const auto& access) { return access.partial != nullptr; })) {
      auto ranges = std::make_shared<PartialRanges>();
      ranges->reserve(issue.accesses.size());
      for (const auto& access : issue.accesses) ranges->push_back(access.partial);
      state.details = std::move(ranges);
    }
    if (state.widened || issue.opaque) state.active = ~uint64_t{0};
    if (state.widened) return true;
    if (issue.opaque) {
      state.Opaque(context ? context->coverage[id].Loss(issue.failure) : EffectFlags::Unknown());
    }
    if (site.root_wait && !issue.opaque) state.needs_wait = false;
    // A data dependency orders this issue only. Apply it when sampling
    // the incoming accesses, keeping the pending producer available to
    // independent successors. Wait-only operations update the path.
    if (!publish || issue.pipe == PipeType::ALL) {
      for (const auto wait : issue.waits) {
        if (!Charge(1 + state.pending.size())) return false;
        state.Wait(wait, wait.site ? std::optional<size_t>(sites[*wait.site].ordinal) : std::nullopt);
      }
    }
    for (const auto* root : issue.fresh) {
      if (!Charge(1 + state.depth)) return false;
      // An explicit declaration cannot erase a possibly hidden use of
      // the same base. After a gap only the static proof can start it.
      if (!context || !state.unknown_first) state.Mark(root, First::Untouched);
    }
    // A simultaneous read of the same root prevents a first overwrite.
    // Apply all reads before sampling the issue and publish all writes last.
    for (size_t i = 0; i < issue.accesses.size(); ++i) {
      const auto& access = issue.accesses[i];
      if (!Charge(1 + state.depth)) return false;
      if (!access.active) continue;
      state.active |= uint64_t{1} << i;
      if (access.whole) state.whole |= uint64_t{1} << i;
      if (access.direction == Direction::Read) state.Consume(access);
    }
    if (publish && state.active && !issue.opaque) {
      for (const auto& access : issue.accesses) {
        if (!Charge(1 + state.depth)) return false;
        if (access.active && access.direction == Direction::Write) state.Consume(access);
      }
      if (!Charge(1 + state.pending.size())) return false;
      state.Publish(site.pipe, site.ordinal, issue.occurrence);
    }
    return true;
  }

  bool Prepare(std::optional<size_t> work_limit) {
    if (control.points.empty()) return false;
    size_t records = control.points.size() + issues.size();
    for (const auto& point : control.points) records += point.successors.size();
    for (const auto& issue : issues)
      records += issue.accesses.size() + issue.waits.size() + issue.fresh.size();
    // Count retained alternatives and their bounded structural comparisons.
    // The limit scales with graph records, independently of runtime trip counts.
    constexpr size_t factor = 256 * kMaxAlternatives;
    limit = std::min(records, std::numeric_limits<size_t>::max() / factor) * factor;
    if (work_limit) limit = std::min(limit, *work_limit);
    std::array<size_t, kPipes> ordinals{};
    for (size_t i = 1; i < control.regions.size(); ++i) {
      const auto& region = control.regions[i];
      if (!Charge() || region.parent >= i) return false;
      cyclic[i] = cyclic[region.parent] || As<LoopStmt>(region.owner) != nullptr;
    }
    std::vector<bool> acyclic(issues.size(), true);
    std::vector<bool> represented(issues.size());
    bool covered = !context || context->SupportedWorker();
    bool may_choose = false;
    std::vector<bool> entries(control.points.size());
    std::vector<bool> loop_tests(control.points.size());
    std::vector<bool> backedges(control.points.size());
    if (diagnostics) loop_exits.resize(control.points.size());
    for (size_t id = 0; id < control.points.size(); ++id) {
      const auto& point = control.points[id];
      if (!Charge(1 + point.successors.size()) || point.region >= cyclic.size()) return false;
      // PushLoop omits the recurrence of a nonserial schedule and marks
      // its edges opaque. No later local fence can repair missing paths.
      if (id != 1 && point.successors.empty()) covered = false;
      bool then_arm = false, else_arm = false, body = false, exit = false;
      for (const auto& edge : point.successors) {
        if (edge.target >= control.points.size()) return false;
        if (edge.kind == Kind::Opaque) covered = false;
        then_arm |= edge.kind == Kind::Then;
        else_arm |= edge.kind == Kind::Else;
        body |= edge.kind == Kind::Body;
        exit |= edge.kind == Kind::Exit;
        if (edge.kind == Kind::Backedge) backedges[edge.target] = true;
        if (edge.kind == Kind::Enter) entries[edge.target] = true;
        if (diagnostics && edge.kind == Kind::Exit) loop_exits[edge.target] = true;
      }
      if (As<IfStmt>(point.statement) && !(then_arm && else_arm)) covered = false;
      // Only a branch or loop test can introduce an input choice.
      may_choose |= then_arm || body;
      if (body != exit) covered = false;
      loop_tests[id] = body && exit;
      if (point.site) {
        if (*point.site >= issues.size()) return false;
        represented[*point.site] = true;
        if (cyclic[point.region]) acyclic[*point.site] = false;
      }
    }
    // A native layout can omit operations. Index the original slots as
    // well, keeping the layout's existing vetoes even if a declaration
    // and its resolved physical storage disagree.
    std::unordered_map<const Var*, size_t> first;
    bool unbounded = context && !covered;
    for (const auto& issue : issues) {
      if (!Charge(1 + issue.accesses.size())) return false;
      const auto pipe = issue.pipe;
      if (issue.accesses.size() > 64) return false;
      if (pipe < 0 || pipe > PipeType::ALL || (pipe == PipeType::ALL && !issue.accesses.empty()))
        return false;
      const size_t ordinal = pipe == PipeType::ALL ? 0 : ordinals[pipe]++;
      const auto id = sites.size();
      if (!represented[id] && !issue.accesses.empty()) covered = false;
      auto& site = sites.emplace_back(Site{pipe, ordinal, issue.accesses, {}, {}});
      site.full_wait = context ? context->full_wait[id] : SyntheticFullWait(issue);
      site.root_wait = context && site.full_wait && context->sites[id].path.id == 0;
      for (const auto& wait : issue.waits) {
        if (!Charge() || wait.producer < 0 || wait.producer > PipeType::ALL || wait.receiver < 0 ||
            wait.receiver > PipeType::ALL ||
            (wait.site && (*wait.site >= id || sites[*wait.site].pipe != wait.producer))) {
          return false;
        }
      }
      for (const auto* root : issue.fresh) {
        if (!Charge() || !root) return false;
      }
      if (context) {
        const auto& coverage = context->coverage[id];
        // Static coverage was computed before the queue budget was known.
        // Charge its site and slot scan, then each possible local touch.
        if (!Charge() || !Charge(context->sites[id].effects.slots.size()) || !Charge(coverage.touches.size()))
          return false;
        unbounded |= coverage.flags.unbounded_local;
        for (const auto& [root, direction] : coverage.touches) {
          if (direction == Direction::Read) first.emplace(root, issues.size());
        }
      }
      // Record all reads first, independent of slot order. A simultaneous
      // read defeats the lexical shortcut even if many other roots spill it.
      for (const auto& access : issue.accesses) {
        if (!Charge() || !access.root) return false;
        if (access.direction == Direction::Read) first.emplace(access.root, issues.size());
      }
      if (context) {
        unbounded |= !covered;
        for (const auto& [root, direction] : context->coverage[id].touches) {
          if (direction == Direction::Write) first.emplace(root, id);
        }
      }
      for (const auto& access : issue.accesses) {
        const auto earliest = first.emplace(access.root, id).first->second;
        site.first_lexical.push_back(!unbounded && represented[id] && acyclic[id] && earliest == id &&
                                     (!context || (!context->carried.count(access.root) &&
                                                   !context->multiple_writers.count(access.root))));
      }
    }
    if (covered && entries == loop_tests && loop_tests == backedges) {
      summaries.resize(control.points.size());
      if (context && may_choose && !IndexInputs()) return false;
    }
    if (context) {
      // The region scan adds a fixed-size merge per point and parent.
      if (!context->loop_indices.empty() &&
          (!Charge(control.points.size()) || !Charge(control.regions.size())))
        return false;
      partitions.emplace(control, *context);
    }
    return true;
  }

  bool ApplyIssue(size_t site, State& state, bool publish) {
    if (context && !state.widened) {
      size_t cost = 0;
      const auto issue = Materialize(site, *context, state, cost);
      if (!Charge(cost)) return false;
      return Transfer(issue, site, state, publish);
    }
    return Transfer(issues[site], site, state, publish);
  }

  // A summary update cannot reserve an earlier FIFO position for a
  // correlated delta. Projecting the queue onto correlated tasks gives
  // the original schedule, even when both components revisit a point.
  void Enqueue(size_t target, Component component) {
    auto& flag = queued[target][static_cast<size_t>(component)];
    if (flag) return;
    flag = true;
    pending.push_back({target, component});
  }

  bool Propagate(size_t target, State state) {
    size_t cost = 1;
    auto& input = inputs[target];
    const auto visit_class = state.Class();
    const bool inherited = state.saturated;
    ObservePoint(target, visit_class, "join");
    // All arrivals follow structural edges. A cycle exit follows the
    // header's normal exit and a recovered continuation follows Enter
    // then Exit. Keep every choice while either arm is outstanding, even
    // if the choice was first bound inside the arm. Join can discharge a
    // complementary pair only with the full, unprojected facts.
    if (!state.guard && !state.ambiguous && !ProjectDeadInputs(target, state)) return false;
    if (input.Join(std::move(state), cost)) {
      Enqueue(target, Component::Correlated);
      if (diagnostics) {
        const auto count = input.sizes[visit_class];
        diagnostics->peak = std::max(diagnostics->peak, input.facts.size());
        diagnostics->peak_class = std::max(diagnostics->peak_class, count);
        if (count > kMaxAlternatives && !inherited) {
          const auto& point = control.points[target];
          const bool header = std::any_of(point.successors.begin(), point.successors.end(),
                                          [](const auto& edge) { return edge.kind == Kind::Body; });
          const char* event = "other_saturation";
          if (header)
            event = "header_saturation";
          else if (loop_exits[target])
            event = "exit_saturation";
          else if (std::any_of(point.successors.begin(), point.successors.end(),
                               [](const auto& edge) { return edge.kind == Kind::Enter; }))
            event = "preheader_saturation";
          else if (cyclic[point.region])
            event = "body_saturation";
          else if (input.facts.back().after_loop)
            event = "suffix_saturation";
          diagnostics->Record(event, count);
        }
      }
    }
    return Charge(cost);
  }

  bool Summarize(size_t id) {
    ObservePoint(id, 0, "summary");
    const auto& point = control.points[id];
    auto out = summaries[id];  // Snapshot before self-edges or a fence.
    if (!Charge(1 + *out.count)) return false;
    if (point.site) {
      const auto& site = sites[*point.site];
      if (site.full_wait)
        out.count = 0;
      else if (!site.accesses.empty())
        out.Add(*point.site);
    }
    // Follow the original graph even when the correlated solver skips
    // visits or synthesizes exits. Layout includes ambiguous accesses.
    for (const auto& edge : point.successors) {
      auto& target = summaries[edge.target];
      if (!Charge(1 + *out.count + target.count.value_or(0))) return false;
      if (target.Join(out)) Enqueue(edge.target, Component::Summary);
    }
    return true;
  }

  // The exit point lives in the enclosing region. Apply this mapping
  // to ordinary, break, accelerated and recovered exits, including top.
  void Leave(size_t target, State& state) const {
    if (diagnostics) state.after_loop = true;
    const auto region = control.points[target].region;
    if (region < cyclic.size() && cyclic[region]) std::swap(state.source, state.path);
  }

  bool Recover(const ForStmtPtr& loop, size_t target, State entry) {
    // Both replay and late arrivals scan the same bounded input facts,
    // check the first trip, drop history and forget all loop bindings.
    if (!Charge(1 + entry.values.size() + entry.bounds.size() + entry.depth + entry.pending.size()) ||
        !Charge(loop->iter_args_.size()) || !Charge(loop->return_vars_.size()))
      return false;
    // Replay reads the immutable preheader facts directly. Late arrivals
    // have already passed Process. Both must apply the same guard rule
    // before deciding whether the continuation is available.
    entry.NormalizeJoinedGuard();
    if (entry.ambiguous || entry.guard || entry.widened) return true;
    // Retain the exact bypass on the ordinary edge. A recovered body
    // needs its own feasible first visit, including any bound refinement.
    const auto* iv = loop->loop_var_.get();
    entry.Bind(iv, Scalar(loop->start_, context, entry));
    size_t cost = 0;
    const auto possible = LoopTest(loop, true, context, entry, cost);
    if (!Charge(cost)) return false;
    if (!possible || !*possible) return true;
    entry.EnterLoop();
    Leave(target, entry);
    entry.Bind(loop->loop_var_.get(), std::nullopt);
    for (const auto& arg : loop->iter_args_) entry.Bind(arg.get(), std::nullopt);
    for (const auto& result : loop->return_vars_) entry.Bind(result.get(), std::nullopt);
    const auto effects = partitions->Effects(iv);
    entry.Opaque(effects);
    entry.history = RecoverHistory(entry.history, effects);
    if (diagnostics) diagnostics->Record("recovered_continuation");
    return Propagate(target, std::move(entry));
  }

  bool ActivateContinuation(size_t id, size_t target) {
    auto it = continuations.find(id);
    if (it == continuations.end() || it->second.exit) return true;
    it->second.exit = target;
    const auto& source = inputs[it->second.source];
    const auto loop = As<ForStmt>(control.points[id].statement);
    for (const auto& entry : source.facts) {
      if (!Charge(1 + entry.values.size() + entry.bounds.size())) return false;
      if (!source.Superseded(entry) && !Recover(loop, target, entry)) return false;
    }
    return true;
  }

  bool Advance(size_t id, size_t alternative, const ControlEdge& edge, State next) {
    ObservePoint(id, next.Class(), "edge");
    if (edge.target >= inputs.size() ||
        !Charge(1 + next.pending.size() + next.values.size() + next.bounds.size() + edge.bindings.size()))
      return false;
    const auto& point = control.points[id];
    size_t cost = 0;
    const bool possible = Follow(point, edge, next, context, id, alternative, frames, cost);
    if (!Charge(cost)) return false;
    if (!possible) return true;
    if (next.ambiguous) next.guard.reset();
    if (next.guard) {
      const auto& owner = control.points[next.guard->point].statement;
      const bool bypass = edge.kind == Kind::Else && id == next.guard->point && !As<IfStmt>(owner)->HasElse();
      const bool normal = edge.kind == Kind::Yield && point.region < control.regions.size() &&
                          control.regions[point.region].owner == owner && edge.bindings.empty();
      next.guard->joined = bypass || normal;
    }
    if (edge.kind == Kind::Exit || edge.kind == Kind::Break) Leave(edge.target, next);
    if (next.ambiguous && edge.kind == Kind::Exit && !ActivateContinuation(id, edge.target)) return false;
    const auto& header = inputs[edge.target];
    if (header.Superseded(next)) return true;
    if (edge.kind == Kind::Backedge) {
      if (const auto loop = As<ForStmt>(point.statement)) {
        const auto& successors = control.points[edge.target].successors;
        const auto normal = std::find_if(successors.begin(), successors.end(),
                                         [](const auto& edge) { return edge.kind == Kind::Exit; });
        if (normal != successors.end() && normal->target < inputs.size()) {
          ObservePoint(edge.target, next.Class(), "cycle");
          cost = 1 + next.pending.size() + next.values.size() + next.bounds.size();
          auto cycle = CloseHeader(loop, context, partitions ? &*partitions : nullptr, header, next, cost);
          if (!Charge(cost)) return false;
          if (!cycle && diagnostics) diagnostics->Record("cycle_declined");
          if (cycle) {
            for (auto& exit : cycle->exits) {
              Leave(normal->target, exit);
              if (!Propagate(normal->target, std::move(exit))) return false;
            }
            if (!cycle->next) return true;
            next = std::move(*cycle->next);
          }
        }
      }
    }
    return Propagate(edge.target, std::move(next));
  }

  bool Process(size_t id) {
    ObservePoint(id, 0, "dequeue");
    if (!Charge()) return false;
    const auto& point = control.points[id];
    auto& reaching = inputs[id];
    // Snapshot the end index. A self-edge can append and reallocate
    // the vector, so copy only the current fact before propagation.
    const size_t end = reaching.facts.size();
    while (reaching.processed < end) {
      const size_t alternative = reaching.processed++;
      if (reaching.Superseded(reaching.facts[alternative])) continue;
      auto state = reaching.facts[alternative];
      ObservePoint(id, state.Class(), "transfer");
      state.NormalizeJoinedGuard();
      if (!Charge(1 + state.pending.size() + state.values.size() + state.bounds.size())) return false;
      if (point.site && !ApplyIssue(*point.site, state, true)) return false;
      if (partitions && point.successors.size() == 1 && point.successors.front().kind == Kind::Enter) {
        const auto loop = As<ForStmt>(point.statement);
        if (loop && partitions->HasContinuation(loop->loop_var_.get())) {
          auto& link = continuations[point.successors.front().target];
          link.source = id;
          if (link.exit && !Recover(loop, *link.exit, state)) return false;
        }
      }
      size_t cost = 0;
      const auto choices = Choices(point, context, std::move(state), cost);
      if (!Charge(cost)) return false;
      for (const auto& choice : choices) {
        for (const auto& edge : point.successors) {
          if (!Advance(id, alternative, edge, choice)) return false;
        }
      }
    }
    return true;
  }

  bool Solve(std::optional<size_t> work_limit) {
    State initial;
    initial.diagnostics = diagnostics;
    if (!Prepare(work_limit) || !Propagate(0, std::move(initial))) return false;
    if (!summaries.empty()) {
      summaries[0].count = 0;
      Enqueue(0, Component::Summary);
    }
    while (!pending.empty()) {
      const auto [id, component] = pending.front();
      pending.pop_front();
      queued[id][static_cast<size_t>(component)] = false;
      if (!(component == Component::Correlated ? Process(id) : Summarize(id))) return false;
    }
    // Never expose observations from a provisional visit. Recompute the
    // pre-publication state only from the converged inputs.
    for (size_t id = 0; id < control.points.size(); ++id) {
      const auto& point = control.points[id];
      ObservePoint(id, 0, "index");
      if (!Charge()) return false;
      if (!point.site) continue;
      auto& site = sites[*point.site];
      if (!summaries.empty()) {
        if (!Charge(1 + site.pending_before.count.value_or(0) + summaries[id].count.value_or(0)))
          return false;
        site.pending_before.Join(summaries[id]);
      }
      for (auto& state : inputs[id].facts) {
        if (inputs[id].Superseded(state)) continue;
        ObservePoint(id, state.Class(), "observation");
        if (!ApplyIssue(*point.site, state, false) ||
            !Charge(1 + state.pending.size() + site.accesses.size() * (1 + state.depth)))
          return false;
        site.Observe(state);
      }
    }
    return true;
  }
};
}  // namespace

struct ExecutionAnalysis::Index {
  std::vector<Site> sites;
  size_t work;
  bool complete;
  bool summary_enabled;
  bool native;
  bool debug;

  Index(const ExecutionControl& control, const std::vector<ExecutionIssue>& issues,
        std::optional<size_t> work_limit, const NativeExecution* context = nullptr)
      : native(context != nullptr), debug(context && context->diagnostics.enabled) {
    Worklist analysis(control, issues, context);
    complete = analysis.Solve(work_limit);
    work = analysis.work;
    summary_enabled = !analysis.summaries.empty();
    if (analysis.diagnostics) {
      LOG_DEBUG << "DSA-RP solve function=" << context->function->name_ << " complete=" << complete
                << " work=" << work << " limit=" << analysis.limit << " peak=" << analysis.diagnostics->peak
                << " peak_class=" << analysis.diagnostics->peak_class
                << " repeated_projections=" << analysis.diagnostics->repeated_projections
                << " repeated_equal=" << analysis.diagnostics->repeated_equal
                << " repeated_disjoint=" << analysis.diagnostics->repeated_disjoint
                << " repeated_unsupported=" << analysis.diagnostics->repeated_unsupported;
    }
    if (complete) sites = std::move(analysis.sites);
  }
};

ExecutionAnalysis::ExecutionAnalysis(const ExecutionControl& control,
                                     const std::vector<ExecutionIssue>& issues,
                                     std::optional<size_t> work_limit) {
  index_ = std::make_shared<Index>(control, issues, work_limit);
}

ExecutionAnalysis::ExecutionAnalysis(const backend::Backend& backend, const FunctionPtr& function,
                                     const ExecutionControl& control, const std::vector<OperationSite>& sites,
                                     const FootprintAnalysis& footprints, std::optional<size_t> work_limit) {
  const NativeExecution context(backend, function, control, sites, footprints);
  index_ = std::make_shared<Index>(control, context.Layout(), work_limit, &context);
}

AccessId ExecutionAnalysis::AccessFor(size_t site, size_t slot, Direction direction) const {
  if (site >= index_->sites.size()) return {site, 0};
  const auto& entries = index_->sites[site].accesses;
  for (size_t i = 0; i < entries.size(); ++i) {
    if (entries[i].slot == slot && entries[i].direction == direction) return {site, i};
  }
  return {site, entries.size()};
}

namespace {
using Window = dsa::PairedReuseWindow;

bool Covers(const Window& a, const Window& b) {
  return a.first.begin <= b.first.begin && a.first.end >= b.first.end && a.second.begin <= b.second.begin &&
         a.second.end >= b.second.end;
}

bool Covered(const std::vector<Window>& maxima, const Window& candidate) {
  return std::any_of(maxima.begin(), maxima.end(),
                     [&](const auto& known) { return Covers(known, candidate); });
}

// A strict superset always precedes the pair it covers. The first uncovered
// pair is therefore maximal. A covering pair outside the residual set would
// already have covered it by transitivity.
bool CoveringFirst(const Window& a, const Window& b) {
  if (a.first.begin != b.first.begin) return a.first.begin < b.first.begin;
  if (a.first.end != b.first.end) return a.first.end > b.first.end;
  if (a.second.begin != b.second.begin) return a.second.begin < b.second.begin;
  return a.second.end > b.second.end;
}

bool ReduceWindows(std::vector<Window>& candidates) {
  // At most kMaxRanges + 1 scans, each checking at most kMaxRanges maxima
  // per actual witness. A seventeenth maximum proves final overflow.
  std::vector<Window> maxima;
  while (true) {
    const Window* best = nullptr;
    for (const auto& candidate : candidates) {
      if ((!best || CoveringFirst(candidate, *best)) && !Covered(maxima, candidate)) best = &candidate;
    }
    if (!best) break;
    if (maxima.size() == kMaxRanges) return false;
    maxima.push_back(*best);
  }
  candidates = std::move(maxima);
  return true;
}
}  // namespace

void PartialWindows::Add(Window candidate) {
  if (whole_) return;
  if (candidate.first.begin >= candidate.first.end || candidate.second.begin >= candidate.second.end) {
    invalid_ = true;
    return;
  }
  // Keep the common case small. Once the provisional set exceeds the cap,
  // retain subsequent witnesses until a later superset can be considered.
  if (partial_.size() <= kMaxRanges) {
    if (Covered(partial_, candidate)) return;
    partial_.erase(std::remove_if(partial_.begin(), partial_.end(),
                                  [&](const auto& known) { return Covers(candidate, known); }),
                   partial_.end());
  }
  partial_.push_back(candidate);
}

void PartialWindows::Add(const ByteRanges& old, const ByteRanges& incoming) {
  for (const auto& a : old) {
    for (const auto& b : incoming) {
      Add({a, b});
    }
  }
}

void PartialWindows::CoverWhole() {
  whole_ = true;
  partial_ = {};
}

Order PartialWindows::Finish(Order fallback, std::vector<dsa::PairedReuseWindow>* windows,
                             const char** reason) {
  if (windows) windows->clear();
  if (whole_) return Order::Exposed;
  if (invalid_ || (partial_.size() > kMaxRanges && !ReduceWindows(partial_))) {
    if (reason) *reason = "window_overflow";
    return Order::Unknown;
  }
  if (partial_.empty()) return fallback;
  if (windows) {
    const auto key = [](const Window& w) {
      return std::tie(w.first.begin, w.first.end, w.second.begin, w.second.end);
    };
    std::sort(partial_.begin(), partial_.end(),
              [&](const auto& a, const auto& b) { return key(a) < key(b); });
    *windows = std::move(partial_);
  }
  return Order::Exposed;
}

std::vector<ReuseEndpoint> ExecutionAnalysis::Endpoints() const {
  std::vector<ReuseEndpoint> endpoints;
  if (!index_->complete || !index_->native) return endpoints;
  for (size_t id = 0; id < index_->sites.size(); ++id) {
    const auto& site = index_->sites[id];
    for (size_t i = 0; i < site.accesses.size(); ++i) {
      const auto& access = site.accesses[i];
      const auto bit = uint64_t{1} << i;
      if (!access.space || !(site.eligible & bit)) continue;
      endpoints.push_back({{id, i}, access.root, *access.space, site.pipe, (site.incoming & bit) != 0});
    }
  }
  return endpoints;
}

namespace {
const char* OrderName(Order order) {
  switch (order) {
    case Order::Excluded:
      return "excluded";
    case Order::Candidate:
      return "candidate";
    case Order::Exposed:
      return "exposed";
    case Order::Unknown:
      return "unknown";
  }
  return "unknown";
}
}  // namespace

Order ExecutionAnalysis::Compare(AccessId old, AccessId incoming,
                                 std::vector<dsa::PairedReuseWindow>* windows) const {
  return Decide(old, incoming, windows).result;
}

ExecutionAnalysis::Decision ExecutionAnalysis::Decide(AccessId old, AccessId incoming,
                                                      std::vector<dsa::PairedReuseWindow>* windows) const {
  if (windows) windows->clear();
  const auto mapped = [&](AccessId id) {
    return id.site < index_->sites.size() && id.access < index_->sites[id.site].accesses.size();
  };
  if (!index_->complete || !mapped(old) || !mapped(incoming)) {
    if (index_->debug) {
      LOG_DEBUG << "DSA-RP query old=" << old.site << " incoming=" << incoming.site
                << " mapped=" << mapped(old) << "," << mapped(incoming)
                << " reason=" << (index_->complete ? "unmapped" : "incomplete") << " result=unknown";
    }
    const auto status = index_->complete ? SummaryStatus::Unmapped : SummaryStatus::Incomplete;
    return {Order::Unknown, status, false, Order::Unknown};
  }
  const auto& prior = index_->sites[old.site];
  const auto& next = index_->sites[incoming.site];
  const char* reason = "none";
  std::vector<dsa::PairedReuseWindow> scratch;
  if (index_->debug && !windows) windows = &scratch;
  const auto order = CompareCorrelated(old, incoming, windows, index_->debug ? &reason : nullptr);
  if (order != Order::Unknown) reason = "none";
  // Only a reachable, finite set from a covered graph can prove absence.
  const auto& pending = next.pending_before;
  auto status = SummaryStatus::Finite;
  if (!index_->summary_enabled) {
    status = SummaryStatus::Disabled;
  } else if (!pending.count) {
    status = SummaryStatus::Unreachable;
  } else if (*pending.count == PendingSites::kAll) {
    status = SummaryStatus::Overflow;
  }
  const bool absent = status == SummaryStatus::Finite && !pending.MayContain(old.site);
  auto result = order;
  if (absent) {
    if (order == Order::Unknown || order == Order::Excluded) {
      result = Order::Excluded;
    } else {
      // Conflicting proofs must never publish an exposure or its windows.
      if (windows) windows->clear();
      result = Order::Unknown;
      reason = "conflict";
    }
  }
  if (index_->debug) {
    const auto& src = prior.accesses[old.access];
    const auto& dst = next.accesses[incoming.access];
    const bool old_endpoint = src.space && (prior.eligible & (uint64_t{1} << old.access));
    const bool new_endpoint = dst.space && (next.eligible & next.incoming & (uint64_t{1} << incoming.access));
    LOG_DEBUG << "DSA-RP query old=" << old.site << "," << src.slot << ","
              << (src.direction == Direction::Read ? "read" : "write") << " incoming=" << incoming.site << ","
              << dst.slot << "," << (dst.direction == Direction::Read ? "read" : "write")
              << " accesses=" << old.access << "," << incoming.access
              << " mapped=1,1 endpoints=" << old_endpoint << "," << new_endpoint
              << " correlated=" << OrderName(order) << " absent=" << absent << " result=" << OrderName(result)
              << " reason=" << reason << " windows=" << windows->size();
    for (const auto& pair : *windows) {
      LOG_DEBUG << "DSA-RP window first=" << pair.first.begin << "," << pair.first.end
                << " second=" << pair.second.begin << "," << pair.second.end;
    }
  }
  return {order, status, absent, result};
}

Order ExecutionAnalysis::CompareCorrelated(AccessId old, AccessId incoming,
                                           std::vector<dsa::PairedReuseWindow>* windows,
                                           const char** reason) const {
  const auto& prior = index_->sites[old.site];
  const auto& next = index_->sites[incoming.site];
  const auto& src = prior.accesses[old.access];
  const auto& dst = next.accesses[incoming.access];
  if (src.root == dst.root || dst.direction != Direction::Write || prior.pipe == next.pipe) {
    return Order::Excluded;
  }
  const auto mask = Receivers(next.pipe);
  const auto compatible = CompatiblePipes(src, dst, prior.pipe, next.pipe);
  Order order = Order::Excluded;
  PartialWindows partial;
  for (const auto& visit : next.before) {
    const auto& fresh = visit.fresh[incoming.access];
    if (fresh && !fresh->Known()) continue;
    if (visit.uncertain & Receivers(prior.pipe)) {
      if (reason && order != Order::Unknown) *reason = "uncertain_completion";
      order = Order::Unknown;
    }
    for (const auto& span : visit.pending) {
      if (span.producer != prior.pipe || span.first > prior.ordinal || span.last < prior.ordinal ||
          !(span.active & (uint64_t{1} << old.access)))
        continue;
      const auto bytes = Bytes(old.access, span.whole, span.details);
      if (!fresh || !bytes.Known() || (span.uncertain & mask) || !compatible) {
        if (reason && order != Order::Unknown) {
          if (!fresh)
            *reason = "uncertain_first_use";
          else if (!bytes.Known())
            *reason = "unknown_bytes";
          else if (span.uncertain & mask)
            *reason = "uncertain_delivery";
          else
            *reason = "unsupported_pipe_pair";
        }
        order = Order::Unknown;
        continue;
      }
      if (!index_->native) return Order::Candidate;
      if (bytes.whole && fresh->whole) {
        partial.CoverWhole();
        return partial.Finish(order, windows, reason);
      }
      // Preserve pairing on this exact path and visit. Do not mix byte
      // ranges from different pending issues or different first writes.
      const ByteRanges full_old{{0, src.extent}};
      const ByteRanges full_new{{0, dst.extent}};
      partial.Add(bytes.whole ? full_old : *bytes.partial, fresh->whole ? full_new : *fresh->partial);
    }
  }
  return partial.Finish(order, windows, reason);
}

bool ExecutionAnalysis::Complete() const { return index_->complete; }
size_t ExecutionAnalysis::Work() const { return index_->work; }

}  // namespace pypto::ir::dsa_adapter
