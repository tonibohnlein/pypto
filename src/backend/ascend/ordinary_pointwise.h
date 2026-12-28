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

#ifndef PYPTO_SRC_BACKEND_ASCEND_ORDINARY_POINTWISE_H_
#define PYPTO_SRC_BACKEND_ASCEND_ORDINARY_POINTWISE_H_

#include <any>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/common/layout_implementation.h"
#include "pypto/ir/transforms/passes.h"
#include "src/backend/ascend/layout_pricing.h"

namespace pypto::backend {

using RegisterAttributes = std::vector<std::pair<std::string, std::any>>;

struct MatchedPointwiseWriter {
  VecNzGeometry geometry;
  A5PointwiseTraversal traversal;
  std::vector<std::optional<ir::Projection>> projections;
  const char* arithmetic;
  ir::ExprPtr scalar;
  RegisterAttributes arithmetic_attributes;
  bool negate_operand;
  bool runtime_scalar;
  bool cast;
  bool widening;
  A5VectorCounts work = {};
  // Full NZ matrix addressing indexed by the original argument position.
  // An empty entry keeps that occurrence on the ordinary dense addressing.
  std::vector<std::optional<VecNzGeometry>> nz_inputs = {};
  // When present, the source is a dense transpose view whose gather
  // offsets were proved in the original load's initialized storage.
  std::optional<DataType> transpose_index_dtype = std::nullopt;
};

struct NativePointwiseWork {
  A5VectorCounts arithmetic;
  std::optional<A5VectorCounts> expansion;
  bool bounded_loads;
};

// Priced arithmetic and configured writer model. Native correctness for an
// unchanged, potentially unpriced call uses CheckNativePointwiseBinding.
struct PointwiseModel {
  MatchedPointwiseWriter writer;
  std::optional<NativePointwiseWork> native_work;
  bool ordinary_legal;
  bool ordered_broadcast;
};

std::optional<PointwiseModel> AnalyzePointwise(const Backend& backend, const ir::CallPtr& call,
                                               const ir::TileTypePtr& flat_result,
                                               bool allow_nz_inputs = false);
// Materialize the access groups only for the test ledger.
A5MemoryIssues DescribeA5NativeArithmeticAccesses(const MatchedPointwiseWriter& writer);
A5MemoryIssues DescribeA5NativeExpansionAccesses(const MatchedPointwiseWriter& writer);

std::optional<MatchedPointwiseWriter> MatchConfiguredPointwise(const Backend& backend,
                                                               const ir::CallPtr& call,
                                                               const layout::ExecutionContext& execution,
                                                               const PointwiseModel* analyzed = nullptr,
                                                               A5MemoryIssues* accesses = nullptr);
/// The target can prove ordinary addressed helper execution for this site.
bool CanEmitConfiguredPointwise(const Backend& backend, const layout::ExecutionContext& execution);
bool HasAuthoredPointwiseBinding(const Backend& backend, const ir::CallPtr& call);
bool MayHaveConfiguredPointwise(const Backend& backend, const ir::CallPtr& call);
std::optional<std::vector<bool>> CheckConfiguredPointwiseResults(const Backend& backend,
                                                                 const ir::ProgramPtr& program,
                                                                 const std::vector<ir::VarPtr>& results);
std::vector<std::optional<layout::ConfiguredOrdinaryEvidence>> AnalyzeConfiguredPointwiseOrdinary(
    const Backend& backend, const ir::layout_analysis::LayoutAnalysis& graph);
ir::Pass LowerConfiguredPointwise(const Backend& backend);

}  // namespace pypto::backend

#endif  // PYPTO_SRC_BACKEND_ASCEND_ORDINARY_POINTWISE_H_
