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

#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// The pinned lightweight evaluator refers to this frequency conversion
// constant without defining it in its standalone header.
namespace pto::mocker::evaluator {
inline constexpr long double kMicrosPerSecond = 1000000.L;
}

#include <pto/costmodel/lightweight_costmodel.hpp>

#include "pypto/backend/common/backend_registry.h"
#include "pypto/backend/common/operation_cost.h"

namespace {

namespace pto_cost = pto::mocker::lightweight;
namespace backend = pypto::backend;
namespace ir = pypto::ir;
using pto_cost::PtoOpcode;
using pypto::DataType;

struct TypePair {
  DataType compiler;
  pto_cost::DType reference;
};

struct Operation {
  PtoOpcode reference;
  const char* compiler;
  backend::OperationCostFamily family;
};

backend::OperationCostOperand DenseOperand(DataType dtype, int64_t rows, int64_t cols) {
  backend::OperationCostOperand operand;
  operand.dtype = dtype;
  operand.space = ir::MemorySpace::Vec;
  operand.logical_extents = std::vector<int64_t>{rows, cols};
  operand.physical_extents = operand.logical_extents;
  operand.valid_extents = operand.logical_extents;
  operand.strides_in_elements = std::vector<int64_t>{cols, 1};
  operand.offset_in_elements = 0;
  return operand;
}

backend::OperationCostQuery BuildCompilerQuery(const std::string& arch, const Operation& op, TypePair source,
                                               TypePair destination, int64_t rows, int64_t cols,
                                               bool row_loop) {
  backend::OperationCostQuery query;
  query.target_arch = arch;
  query.opcode = op.compiler;
  query.family = op.family;
  query.row_loop = row_loop;
  const auto src = DenseOperand(source.compiler, rows, cols);
  query.inputs.push_back(src);
  if (op.reference == PtoOpcode::TCOLEXPANDMUL) {
    query.broadcast_axis = backend::OperationCostBroadcastAxis::Rows;
    query.inputs.push_back(DenseOperand(source.compiler, 1, cols));
  } else if (op.reference == PtoOpcode::TADD || op.reference == PtoOpcode::TMUL) {
    query.inputs.push_back(src);
  } else if (op.reference == PtoOpcode::TCVT) {
    query.rounding = backend::OperationCostRounding::Rint;
    query.saturation = ir::SaturationMode::kOn;
  }
  if (op.reference == PtoOpcode::TTRANS) {
    query.recipe = backend::OperationCostRecipe::FlatTranspose;
    query.outputs.push_back(DenseOperand(destination.compiler, cols, rows));
  } else {
    query.outputs.push_back(DenseOperand(destination.compiler, rows, cols));
  }
  return query;
}

pto_cost::CostModelInput BuildReferenceQuery(bool a5, const Operation& op, TypePair source,
                                             TypePair destination, int64_t rows, int64_t cols,
                                             bool row_loop) {
  pto_cost::CostModelInput input{};
  input.arch = a5 ? pto_cost::CostModelArch::A5 : pto_cost::CostModelArch::A2A3;
  input.op = op.reference;
  input.dtype = source.reference;
  input.dst_dtype = destination.reference;
  input.round_mode = pto::RoundMode::CAST_RINT;
  input.rows = input.valid_rows = rows;
  input.cols = input.valid_cols = cols;
  input.dst_rows = input.dst_valid_rows = rows;
  input.dst_cols = input.dst_valid_cols = cols;
  input.a5_shape_path = row_loop ? pto_cost::A5ShapePathHint::Path2D : pto_cost::A5ShapePathHint::Path1D;
  if (op.reference == PtoOpcode::TTRANS)
    input.transpose = {true, rows, cols, rows, cols, cols, cols, rows, cols, rows, rows};
  return input;
}

void CheckReferenceGrid(bool a5) {
  using Family = backend::OperationCostFamily;
  const auto* target =
      backend::GetBackendInstance(a5 ? backend::BackendType::Ascend950 : backend::BackendType::Ascend910);
  const auto& provider = target->RequireExtension<backend::OperationCostRegistry>();
  constexpr std::array operations{Operation{PtoOpcode::TADD, "pto.tadd", Family::Pointwise},
                                  Operation{PtoOpcode::TMUL, "pto.tmul", Family::Pointwise},
                                  Operation{PtoOpcode::TEXP, "pto.texp", Family::Pointwise},
                                  Operation{PtoOpcode::TCVT, "pto.tcvt", Family::Cast},
                                  Operation{PtoOpcode::TCOLEXPANDMUL, "pto.tcolexpandmul", Family::Broadcast},
                                  Operation{PtoOpcode::TTRANS, "pto.ttrans", Family::Transpose}};
  const TypePair fp32{DataType::FP32, pto_cost::DType::Float};
  const TypePair bf16{DataType::BF16, pto_cost::DType::BFloat16};
  const std::array types{fp32, bf16, TypePair{DataType::FP16, pto_cost::DType::Half}};
  bool saw_clamped_positive_work = false;
  size_t count = 0;
  // The bool overload logs its unsupported combinations. Retain the
  // geometry in the mismatch output below instead of replaying those logs.
  std::ostringstream misses;
  auto* old_buffer = std::cerr.rdbuf(misses.rdbuf());
  for (const auto& op : operations) {
    for (const auto source : types) {
      const auto destination =
          op.reference == PtoOpcode::TCVT ? (source.compiler == DataType::FP32 ? bf16 : fp32) : source;
      for (const int64_t rows : {1, 8, 16, 32, 64, 128}) {
        for (const int64_t cols : {16, 32, 48, 64, 80, 96, 128, 192, 256, 3008}) {
          const auto row_loop = rows != 1;
          const auto query =
              BuildCompilerQuery(target->GetTargetName(), op, source, destination, rows, cols, row_loop);
          const auto result = provider.TryPrice(query);
          const auto upstream = BuildReferenceQuery(a5, op, source, destination, rows, cols, row_loop);
          pto_cost::CostModelResult expected{};
          const bool supported = pto_cost::EstimateCycles(upstream, expected);
          if (supported && expected.cycles == 0.0) {
            saw_clamped_positive_work = true;
            assert(result.miss == backend::OperationCostMiss::InvalidEstimate);
          }
          if (result.estimate.has_value() != (supported && expected.cycles > 0.0) ||
              (result.estimate && result.estimate->cycles != expected.cycles)) {
            std::cout << query.target_arch << ' ' << op.compiler << ' ' << source.compiler.ToString() << ' '
                      << rows << 'x' << cols << " expected " << expected.cycles << " cycles, got "
                      << (result.estimate ? result.estimate->cycles : -1.0) << '\n';
            assert(false && "offline PTO-ISA profile parity failed");
          }
          ++count;
        }
      }
    }
  }
  std::cerr.rdbuf(old_buffer);
  assert(count == 1080);
  if (a5) assert(saw_clamped_positive_work);
}

}  // namespace

int main() {
  CheckReferenceGrid(false);
  CheckReferenceGrid(true);
}
