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

// The formula evaluation and matching predicates are adapted from
// PTO-ISA at the revision recorded in pto_operation_cost_snapshot.inc.
// Copyright (c) 2026 Huawei Technologies Co., Ltd.

#include "src/backend/ascend/pto_operation_cost.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace pypto::backend {
namespace {

enum class Formula {
  Linear,
  LinearSmallLoop,
  ContinuousPiecewiseLinear,
  NestedLoop,
  DualLoopMax,
  DualLoopMaxScaled,
  LinearRows,
};

struct A5Curve {
  std::string_view opcode;
  std::string_view src_type;
  std::string_view dst_type;
  bool row_loop;
  bool post_update;
  bool tail;
  std::string_view profile;
  Formula formula;
  std::array<double, 4> coefficients;
};

struct A2A3Curve {
  std::string_view opcode;
  std::string_view dtype;
  int64_t columns;  // Zero encodes the upstream wildcard shape.
  double slope;
  double bias;
};

#include "src/backend/ascend/pto_operation_cost_snapshot.inc"

OperationPriceAttempt ProfileMiss() { return {OperationCostMiss::ProfileMismatch, std::nullopt}; }

OperationPriceAttempt MeasuredCycles(double cycles, std::string profile, std::string basis) {
  // The upstream evaluator can successfully select a curve and still return
  // zero after clamping. The registry rejects that for positive-work recipes.
  return {OperationCostMiss::None,
          OperationCycleEstimate{cycles <= 0.0 ? 0.0 : static_cast<double>(std::llround(cycles)),
                                 std::nullopt,
                                 {OperationCostSource::UpstreamFit, OperationCostScope::Component,
                                  std::move(profile), kPtoIsaRevision, std::move(basis)}}};
}

std::string_view DTypeKey(DataType dtype) {
  if (dtype == DataType::FP32) return "fp32";
  if (dtype == DataType::FP16) return "fp16";
  if (dtype == DataType::BF16) return "bf16";
  return {};
}

struct TileGeometry {
  int64_t rows;
  int64_t cols;
};

std::optional<TileGeometry> DenseWindow(const OperationCostOperand& operand) {
  if (operand.space != ir::MemorySpace::Vec || operand.blayout != ir::TileLayout::row_major ||
      operand.slayout != ir::TileLayout::none_box || operand.compact != ir::CompactMode::null ||
      operand.pad != ir::PadValue::null || operand.offset_in_elements != 0 || !operand.physical_extents ||
      operand.physical_extents->size() != 2 || operand.valid_extents != operand.physical_extents ||
      !operand.strides_in_elements || operand.strides_in_elements->size() != 2) {
    return std::nullopt;
  }
  const TileGeometry geometry{operand.physical_extents->front(), operand.physical_extents->back()};
  if (geometry.rows <= 0 || geometry.cols <= 0 || geometry.rows > std::numeric_limits<uint16_t>::max() ||
      geometry.cols > std::numeric_limits<uint16_t>::max() ||
      operand.strides_in_elements->front() != geometry.cols || operand.strides_in_elements->back() != 1) {
    return std::nullopt;
  }
  return geometry;
}

bool MatchesWindow(const OperationCostOperand& operand, const TileGeometry& geometry, DataType dtype) {
  const auto window = DenseWindow(operand);
  return window && window->rows == geometry.rows && window->cols == geometry.cols && operand.dtype == dtype;
}

const A5Curve* FindA5Curve(std::string_view opcode, std::string_view src, std::string_view dst, bool row_loop,
                           bool post_update, bool tail, std::string_view profile) {
  const auto curve = std::find_if(std::begin(kA5Curves), std::end(kA5Curves), [&](const auto& entry) {
    return entry.opcode == opcode && entry.src_type == src && entry.dst_type == dst &&
           entry.row_loop == row_loop && entry.post_update == post_update && entry.tail == tail &&
           entry.profile == profile;
  });
  return curve != std::end(kA5Curves) ? curve : nullptr;
}

double EvaluateA5(const A5Curve& curve, double repeats, double rows, double inner, double row_inner) {
  // The subset retains the evaluator's loop variables and rounding order.
  const auto [a, b, c, d] = curve.coefficients;
  switch (curve.formula) {
    case Formula::Linear:
      return a * repeats + b;
    case Formula::LinearSmallLoop:
      return repeats <= static_cast<uint64_t>(d) ? c : a * repeats + b;
    case Formula::ContinuousPiecewiseLinear:
      return a * std::min(repeats, d) + b + c * std::max(repeats - d, 0.0);
    case Formula::NestedLoop:
      return (a * inner + b + d * inner * inner) * rows + c;
    case Formula::DualLoopMax:
      return std::max(a * repeats + b, (c + row_inner) * rows + d);
    case Formula::DualLoopMaxScaled:
      return std::max(a * repeats + b, (c + d * row_inner) * rows + 18.0);
    case Formula::LinearRows:
      return a * repeats + b * rows + c;
  }
  return 0.0;
}

OperationPriceAttempt PriceA5Transpose(const OperationCostQuery& query) {
  if (query.target_arch != "a5" || query.opcode != "pto.ttrans" || query.inputs.size() != 1 ||
      query.outputs.size() != 1) {
    return ProfileMiss();
  }
  const auto& input = query.inputs.front();
  const auto src = DenseWindow(input);
  const auto dst = DenseWindow(query.outputs.front());
  if (!src || !dst || query.outputs.front().dtype != input.dtype ||
      (input.dtype != DataType::FP16 && input.dtype != DataType::FP32) || src->rows != dst->cols ||
      src->cols != dst->rows || src->rows >= src->cols) {
    return ProfileMiss();
  }
  // The pinned scatter fit only covers these dense panels at their original pitches.
  const bool small = src->rows == 16;
  const int64_t bytes = input.dtype.GetBit() / 8;
  if ((!small && src->rows != 32) || src->cols < (small ? 32 : 64) || src->cols > (small ? 128 : 192) ||
      src->cols % (32 / bytes) != 0 || dst->cols % (32 / bytes) != 0) {
    return ProfileMiss();
  }
  const std::string profile = "scatter_stride_bytes_" + std::to_string(dst->cols * bytes);
  const auto* curve = FindA5Curve(query.opcode, DTypeKey(input.dtype), "none", false, false, false, profile);
  return curve ? MeasuredCycles(EvaluateA5(*curve, src->cols, 1.0, 1.0, 1.0), profile, "a5-transpose-fit")
               : ProfileMiss();
}

bool MatchesA2A3Pointwise(const A2A3Curve& row, const OperationCostQuery& query, std::string_view dtype,
                          int64_t cols) {
  return row.opcode == query.opcode && row.dtype == dtype && row.columns == cols;
}

OperationPriceAttempt PriceA2A3Pointwise(const OperationCostQuery& query) {
  if (query.target_arch != "a2a3" || query.outputs.size() != 1) return ProfileMiss();
  const auto& output = query.outputs.front();
  const auto geometry = DenseWindow(output);
  const auto dtype = DTypeKey(output.dtype);
  const bool exp = query.opcode == "pto.texp";
  if (!geometry || (dtype != "fp16" && dtype != "fp32") || (query.opcode != "pto.tmul" && !exp) ||
      query.inputs.size() != (exp ? 1U : 2U) ||
      !std::all_of(query.inputs.begin(), query.inputs.end(),
                   [&](const auto& input) { return MatchesWindow(input, *geometry, output.dtype); })) {
    return ProfileMiss();
  }
  // TMUL requires an exact width and dtype. For TEXP the pinned API looks
  // for an exact dtype first and then searches its wildcard coefficients.
  const auto lookup = [&](std::string_view type, int64_t cols) {
    return std::find_if(std::begin(kA2A3Curves), std::end(kA2A3Curves),
                        [&](const auto& row) { return MatchesA2A3Pointwise(row, query, type, cols); });
  };
  const auto end = std::end(kA2A3Curves);
  auto curve = lookup(dtype, geometry->cols);
  if (exp && curve == end) curve = lookup(dtype, 0);
  if (exp && curve == end) curve = lookup("any", geometry->cols);
  if (exp && curve == end) curve = lookup("any", 0);
  if (curve == end) return ProfileMiss();
  return MeasuredCycles(
      curve->slope * static_cast<double>(geometry->rows) * static_cast<double>(geometry->cols) + curve->bias,
      std::string(curve->opcode) + "/" + std::string(curve->dtype) + "/" + std::to_string(curve->columns),
      "a2a3-elementwise-fit");
}

std::optional<std::string_view> CastProfile(const OperationCostQuery& query, DataType src, DataType dst,
                                            const TileGeometry& geometry) {
  if (query.saturation != ir::SaturationMode::kOn || !query.rounding) return std::nullopt;
  if (query.rounding == OperationCostRounding::Rint || query.rounding == OperationCostRounding::CastRint) {
    return "CAST_RINT_SAT_ON_normal";
  }
  if (query.rounding != OperationCostRounding::None) return std::nullopt;
  if (src == DataType::FP16 && dst == DataType::FP32 && query.row_loop == true && geometry.rows >= 8 &&
      geometry.rows <= 128 && geometry.rows % 8 == 0 && geometry.cols >= 32 && geometry.cols <= 256 &&
      geometry.cols % 16 == 0) {
    return "CAST_NONE_dense_fp16_fp32";
  }
  return std::nullopt;
}

bool MatchesA5Inputs(const OperationCostQuery& query, const TileGeometry& geometry, DataType dst) {
  const bool cast = query.family == OperationCostFamily::Cast;
  const bool broadcast = query.family == OperationCostFamily::Broadcast;
  const auto src = cast ? query.inputs.front().dtype : dst;
  if (!MatchesWindow(query.inputs.front(), geometry, src)) return false;
  if (broadcast) {
    return query.broadcast_axis == OperationCostBroadcastAxis::Rows &&
           MatchesWindow(query.inputs.back(), {1, geometry.cols}, dst);
  }
  return query.inputs.size() == 1 || MatchesWindow(query.inputs.back(), geometry, dst);
}

OperationPriceAttempt PriceA5Vector(const OperationCostQuery& query) {
  if (query.target_arch != "a5" || query.outputs.size() != 1) return ProfileMiss();
  const bool cast = query.family == OperationCostFamily::Cast && query.opcode == "pto.tcvt";
  const bool broadcast =
      query.family == OperationCostFamily::Broadcast && query.opcode == "pto.tcolexpandmul";
  const bool exp = query.family == OperationCostFamily::Pointwise && query.opcode == "pto.texp";
  const bool binary = query.family == OperationCostFamily::Pointwise &&
                      (query.opcode == "pto.tadd" || query.opcode == "pto.tmul");
  if ((!cast && !broadcast && !exp && !binary) || query.inputs.size() != (exp || cast ? 1U : 2U)) {
    return ProfileMiss();
  }
  if (!query.row_loop) return {OperationCostMiss::UnknownLowering, std::nullopt};
  const auto& output = query.outputs.front();
  const auto geometry = DenseWindow(output);
  const auto src_dtype = query.inputs.front().dtype;
  const auto src = DTypeKey(src_dtype);
  const auto dst = cast ? DTypeKey(output.dtype) : "none";
  if (!geometry || src.empty() || dst.empty() || !MatchesA5Inputs(query, *geometry, output.dtype)) {
    return ProfileMiss();
  }
  const bool row_loop = *query.row_loop;
  const int64_t bits = cast && (row_loop || output.dtype == DataType::FP32)
                           ? (output.dtype == DataType::FP32 ? 32 : 16)
                           : src_dtype.GetBit();
  const int64_t width = 2048 / bits;
  const int64_t elements = row_loop ? geometry->cols : geometry->rows * geometry->cols;
  const auto inner = (elements + width - 1) / width;
  const auto repeats = row_loop ? geometry->rows * inner : inner;
  const auto row_inner = (geometry->cols + width - 1) / width;
  const bool tail = elements % width != 0;
  const bool post_update = cast ? row_loop : !row_loop;
  std::string_view profile;
  if (cast) {
    const auto match = CastProfile(query, src_dtype, output.dtype, *geometry);
    if (!match) return ProfileMiss();
    profile = *match;
  } else if (!row_loop && geometry->rows == 1 && src == "fp16" &&
             (query.opcode == "pto.tadd" || query.opcode == "pto.tmul")) {
    profile = "row1";
  }
  const A5Curve* curve = nullptr;
  // The optional dense single-row override is restricted to eight repeats.
  if (!row_loop && geometry->rows == 1 && repeats <= 8 && profile.empty()) {
    curve = FindA5Curve(query.opcode, src, dst, row_loop, post_update, tail, "dense_row1");
  }
  if (!curve) curve = FindA5Curve(query.opcode, src, dst, row_loop, post_update, tail, profile);
  if (!curve) return ProfileMiss();
  return MeasuredCycles(
      EvaluateA5(*curve, repeats, geometry->rows, inner, row_inner),
      std::string(curve->opcode) + "/" + (row_loop ? "2d/" : "1d/") + std::string(curve->profile),
      "a5-vector-fit");
}

}  // namespace

const OperationCostRegistry& GetAscend910OperationCosts() {
  static const OperationCostRegistry registry({}, {{OperationCostFamily::Pointwise, PriceA2A3Pointwise}});
  return registry;
}

const OperationCostRegistry& GetAscend950OperationCosts() {
  static const OperationCostRegistry registry({}, {{OperationCostFamily::Pointwise, PriceA5Vector},
                                                   {OperationCostFamily::Broadcast, PriceA5Vector},
                                                   {OperationCostFamily::Cast, PriceA5Vector},
                                                   {OperationCostFamily::Transpose, PriceA5Transpose}});
  return registry;
}

}  // namespace pypto::backend
