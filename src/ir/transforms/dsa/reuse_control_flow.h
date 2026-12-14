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

#ifndef PYPTO_IR_TRANSFORMS_DSA_REUSE_CONTROL_FLOW_H_
#define PYPTO_IR_TRANSFORMS_DSA_REUSE_CONTROL_FLOW_H_

#include <algorithm>
#include <cstddef>
#include <optional>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

namespace pypto::ir::dsa_adapter::reuse_access {

struct BranchChoice {
  size_t id = 0;
  bool alternative = false;
  size_t loop_depth = 0;

  bool operator<(const BranchChoice& other) const {
    return std::tie(id, alternative, loop_depth) < std::tie(other.id, other.alternative, other.loop_depth);
  }

  bool operator==(const BranchChoice& other) const {
    return id == other.id && alternative == other.alternative && loop_depth == other.loop_depth;
  }
};

inline bool ControlPathsCompatible(const std::vector<BranchChoice>& first,
                                   const std::vector<BranchChoice>& second,
                                   std::optional<size_t> crossed_loop_depth) {
  // Enclosing branches are recorded in increasing lexical ID order.
  auto second_choice = second.begin();
  for (const auto& choice : first) {
    while (second_choice != second.end() && second_choice->id < choice.id) ++second_choice;
    if (second_choice == second.end()) break;
    // Only branches within a crossed loop may choose different arms.
    if (second_choice->id == choice.id && second_choice->alternative != choice.alternative &&
        (!crossed_loop_depth || choice.loop_depth < *crossed_loop_depth)) {
      return false;
    }
  }
  return true;
}

// Each lexical branch ID has a unique ancestry. Covering both arms covers
// their parent path. Queries need only inspect the ancestors of one endpoint.
class CoveredBranchPaths {
 public:
  bool operator==(const CoveredBranchPaths& other) const {
    return all_ == other.all_ && covered_ == other.covered_;
  }

  void Add(const std::vector<BranchChoice>& path) {
    for (auto choice = path.rbegin(); choice != path.rend(); ++choice) {
      if (!covered_.insert({choice->id, choice->alternative}).second) return;
      if (!covered_.count({choice->id, !choice->alternative})) return;
    }
    all_ = true;
  }

  bool Covers(const std::vector<BranchChoice>& path, std::optional<size_t> crossed_depth = {}) const {
    return all_ || std::any_of(path.begin(), path.end(), [&](const BranchChoice& choice) {
             // Branches inside the crossed loop take a fresh value next iteration.
             return (!crossed_depth || choice.loop_depth < *crossed_depth) &&
                    covered_.count({choice.id, choice.alternative});
           });
  }

 private:
  std::set<std::pair<size_t, bool>> covered_;
  bool all_ = false;
};

}  // namespace pypto::ir::dsa_adapter::reuse_access

#endif  // PYPTO_IR_TRANSFORMS_DSA_REUSE_CONTROL_FLOW_H_
