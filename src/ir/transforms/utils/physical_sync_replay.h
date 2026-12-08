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

#ifndef SRC_IR_TRANSFORMS_UTILS_PHYSICAL_SYNC_REPLAY_H_
#define SRC_IR_TRANSFORMS_UTILS_PHYSICAL_SYNC_REPLAY_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <map>
#include <optional>
#include <tuple>
#include <vector>

#include "pypto/ir/transforms/utils/compact_sync_analysis.h"

namespace pypto::ir::sync::replay {

using Ranks = std::array<size_t, kPipeCount>;
enum class StepKind { Barrier, Wait, Payload, Set };

struct Step {
  StepKind kind;
  SyncDirection direction;
  int id = 0;

  bool operator==(const Step& other) const {
    return kind == other.kind && direction == other.direction && id == other.id;
  }
  bool operator!=(const Step& other) const { return !(*this == other); }
};

inline void IncludeRanks(Ranks& dst, const Ranks& src) {
  for (size_t p = 0; p < kPipeCount; ++p) {
    dst[p] = std::max(dst[p], src[p]);
  }
}

struct Prefix {
  Ranks payload{};
  Ranks wait{};

  void Include(const Prefix& other) {
    IncludeRanks(payload, other.payload);
    IncludeRanks(wait, other.wait);
  }
};

struct Bank {
  std::optional<Prefix> published;
  size_t last_wait = 0;
  size_t published_at = 0;
  size_t publication_owner = 0;
};

// SET snapshots completion, WAIT gates future issue, and a previous WAIT is
// a separate fact from completion of any payload. Emitting a SET does not
// gate the following payload on its source.
class QueryQueues {
 public:
  explicit QueryQueues(bool scalar_serial, bool track_publications = false)
      : scalar_serial_(scalar_serial), track_publications_(track_publications) {}

  size_t Cut() const { return cut_; }
  // A deletion proof keeps original tape positions so ranks remain comparable.
  void Skip() { ++cut_; }
  const Ranks& IssuePrefix(PipeType pipe) const { return gates_[pipe].payload; }

  // Optional rank of the issuing SET, even for an empty captured prefix.
  size_t PublicationCut(const Step& wait) const {
    const auto& [source, target] = wait.direction;
    const auto bank = banks_.find({source, target, wait.id});
    return bank == banks_.end() ? 0 : bank->second.published_at;
  }

  bool Apply(const Step& step, const Ranks* required = nullptr, size_t base = 0, const Ranks* older = nullptr,
             size_t older_base = 0, size_t owner = 0) {
    ++cut_;
    const auto [source, target] = step.direction;
    if (step.kind == StepKind::Payload) {
      auto seen = gates_[target];
      if ((required && !Covers(seen.payload, *required, base)) ||
          (older && !Covers(seen.payload, *older, older_base))) {
        return false;
      }
      outstanding_[target] = cut_;
      if (target == PipeType::S && scalar_serial_) {
        seen.payload[target] = cut_;
        gates_[target] = seen;
      }
      return true;
    }
    if (step.kind == StepKind::Barrier) {
      gates_[target] = commands_[target] = Capture(target);
      return true;
    }
    auto& bank = banks_[{source, target, step.id}];
    if (step.kind == StepKind::Set) {
      auto captured = Capture(source);
      if (bank.published || captured.wait[target] < bank.last_wait) {
        return false;
      }
      bank.published = commands_[source] = captured;
      if (track_publications_) bank.published_at = cut_;
      bank.publication_owner = owner;
      return true;
    }
    if (!bank.published || (owner && bank.publication_owner != owner)) {
      return false;
    }
    auto consumed = gates_[target];
    consumed.Include(*bank.published);
    bank.published.reset();
    bank.published_at = 0;
    bank.publication_owner = 0;
    consumed.wait[target] = bank.last_wait = cut_;
    gates_[target] = consumed;
    commands_[target].Include(consumed);
    return true;
  }

  bool AllConsumed() const {
    return std::all_of(banks_.begin(), banks_.end(), [](const auto& bank) { return !bank.second.published; });
  }

  bool SameState(const QueryQueues& other) const {
    const auto same_prefix = [](const Prefix& a, const Prefix& b) {
      return a.payload == b.payload && a.wait == b.wait;
    };
    if (outstanding_ != other.outstanding_ || banks_.size() != other.banks_.size() ||
        !std::equal(gates_.begin(), gates_.end(), other.gates_.begin(), same_prefix) ||
        !std::equal(commands_.begin(), commands_.end(), other.commands_.begin(), same_prefix)) {
      return false;
    }
    auto right = other.banks_.begin();
    for (const auto& [key, bank] : banks_) {
      const auto& [other_key, other_bank] = *right++;
      if (key != other_key || bank.last_wait != other_bank.last_wait ||
          bank.published_at != other_bank.published_at ||
          bank.publication_owner != other_bank.publication_owner ||
          bank.published.has_value() != other_bank.published.has_value()) {
        return false;
      }
      if (bank.published && !same_prefix(*bank.published, *other_bank.published)) {
        return false;
      }
    }
    return true;
  }

  // A regional transfer only compares ranks or introduces a fresh rank. At
  // the same control cut, normalize both plans together to preserve the order
  // and equality of the incoming occurrences, independent of visit count.
  static std::vector<size_t> Canonicalize(QueryQueues& baseline, QueryQueues& candidate) {
    std::vector<size_t*> ranks;
    std::vector<size_t> key;
    baseline.CollectLiveRanks(ranks, key);
    candidate.CollectLiveRanks(ranks, key);
    std::vector<size_t> values{0};
    for (const auto rank : ranks) values.push_back(*rank);
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
    key.reserve(key.size() + ranks.size());
    for (const auto rank : ranks) {
      *rank = static_cast<size_t>(std::lower_bound(values.begin(), values.end(), *rank) - values.begin());
      key.push_back(*rank);
    }
    baseline.cut_ = candidate.cut_ = values.size() - 1;
    return key;
  }

 private:
  void CollectLiveRanks(std::vector<size_t*>& ranks, std::vector<size_t>& key) {
    const auto collect = [&](Ranks& values) {
      for (auto& value : values) ranks.push_back(&value);
    };
    const auto collect_prefix = [&](Prefix& prefix) {
      collect(prefix.payload);
      collect(prefix.wait);
    };
    collect(outstanding_);
    for (auto& prefix : gates_) collect_prefix(prefix);
    for (auto& prefix : commands_) collect_prefix(prefix);
    key.push_back(banks_.size());
    for (auto& [bank_key, bank] : banks_) {
      const auto [source, target, id] = bank_key;
      key.insert(key.end(), {static_cast<size_t>(source), static_cast<size_t>(target),
                             static_cast<size_t>(id), bank.published.has_value()});
      ranks.push_back(&bank.last_wait);
      if (bank.published) {
        key.push_back(bank.publication_owner);
        if (track_publications_) ranks.push_back(&bank.published_at);
        collect_prefix(*bank.published);
      }
    }
  }

  static bool Covers(const Ranks& actual, const Ranks& required, size_t base) {
    for (size_t p = 0; p < kPipeCount; ++p) {
      if (required[p] && actual[p] < base + required[p]) {
        return false;
      }
    }
    return true;
  }

  Prefix Capture(PipeType pipe) const {
    auto prefix = gates_[pipe];
    prefix.Include(commands_[pipe]);
    prefix.payload[pipe] = std::max(prefix.payload[pipe], outstanding_[pipe]);
    return prefix;
  }

  bool scalar_serial_;
  bool track_publications_;
  size_t cut_ = 0;
  Ranks outstanding_{};
  std::array<Prefix, kPipeCount> gates_{}, commands_{};
  std::map<std::tuple<PipeType, PipeType, int>, Bank> banks_;
};

}  // namespace pypto::ir::sync::replay

#endif  // SRC_IR_TRANSFORMS_UTILS_PHYSICAL_SYNC_REPLAY_H_
