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

#ifndef SRC_IR_TRANSFORMS_DSA_REUSE_INDEX_DEPENDENCY_H_
#define SRC_IR_TRANSFORMS_DSA_REUSE_INDEX_DEPENDENCY_H_

#include <cstddef>
#include <optional>
#include <unordered_set>
#include <utility>

#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/scalar_expr.h"

namespace pypto::ir::dsa_adapter::reuse_access {

enum class IndexTraceResult { Absent, Found, Unknown };

// A deliberately narrow scalar SSA walk: copies, tuples and casts. Other
// producers remain unknown; finding a path is provenance, not a proof that an
// aliased local buffer still holds the producer's physical bytes.
struct IndexTrace {
  size_t budget = 128;
  bool exhausted = false;
  std::optional<std::pair<size_t, size_t>> cast_site;
  std::unordered_set<const Var*> active;

  template <typename Context>
  IndexTraceResult Visit(const ExprPtr& expression, const Var* source, const Context& context, size_t node,
                         size_t order) {
    if (!expression || budget == 0) {
      exhausted |= budget == 0;
      return IndexTraceResult::Unknown;
    }
    --budget;
    if (const auto ref = AsVarLike(expression)) {
      if (ref.get() == source) return IndexTraceResult::Found;
      if (As<IterArg>(expression)) return IndexTraceResult::Unknown;
      if (context.IsParameter(ref.get()) || context.IsLoopInduction(ref.get())) {
        return IndexTraceResult::Absent;
      }
      if (!active.insert(ref.get()).second) return IndexTraceResult::Unknown;
      const auto def = context.Definition(ref);
      const auto site = context.SiteOf(ref.get());
      const auto result =
          def && site ? Visit(def, source, context, site->first, site->second) : IndexTraceResult::Unknown;
      active.erase(ref.get());
      return result;
    }
    if (As<ConstInt>(expression) || As<ConstBool>(expression)) return IndexTraceResult::Absent;
    if (const auto cast = As<Cast>(expression)) {
      const auto result = Visit(cast->operand_, source, context, node, order);
      if (result == IndexTraceResult::Found) cast_site = std::make_pair(node, order);
      return result;
    }
    if (const auto tuple = As<MakeTuple>(expression)) {
      auto result = IndexTraceResult::Absent;
      for (const auto& item : tuple->elements_) {
        if (budget == 0) {
          exhausted = true;
          return IndexTraceResult::Unknown;
        }
        const auto child = Visit(item, source, context, node, order);
        if (child == IndexTraceResult::Found) return child;
        if (child == IndexTraceResult::Unknown) result = child;
      }
      return result;
    }
    return IndexTraceResult::Unknown;
  }
};

}  // namespace pypto::ir::dsa_adapter::reuse_access
#endif  // SRC_IR_TRANSFORMS_DSA_REUSE_INDEX_DEPENDENCY_H_
