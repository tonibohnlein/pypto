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

// Conditional planning experiment for the two direct-store kernels in joint_matmul.py.
#include <algorithm>
#include <cmath>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend_config.h"
#include "pypto/core/error.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/serialization/deserializer.h"
#include "pypto/ir/transforms/auto_layout/solver.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "src/ir/transforms/auto_tile_matmul_l0/internal.h"

namespace ir = pypto::ir;
namespace al = ir::auto_layout;
namespace tile = ir::auto_tile_matmul_l0;
using pypto::DataType;
const auto nd = al::LayoutSpec::ND();
const auto nz = al::LayoutSpec::NZ();

const char* Name(al::LayoutSpec layout) { return layout == nd ? "ND" : "NZ"; }

void Check(bool ok, const std::string& message) {
  if (!ok) throw pypto::RuntimeError(message);
}

// A cache belongs to one intact, static matmul. Across the offered input layouts
// the full Mat operand contracts are identical (checked by the Python driver).
// Only the direct output store changes the chooser constraints in this fixture.
class Region {
 public:
  Region(const std::filesystem::path& path, int rows)
      : assign_(ir::As<ir::AssignStmt>(ir::serialization::DeserializeFromFile(path.string()))), rows_(rows) {
    Check(assign_ != nullptr, "expected serialized matmul assignment");
  }
  const tile::MatmulTiling& Plan(al::LayoutSpec output) {
    const int full_rows = output == nz ? rows_ : 0;
    if (auto it = plans_.find(full_rows); it != plans_.end()) return it->second;
    std::vector<pypto::Diagnostic> hints;
    auto plan = tile::AnalyzeMatmul(assign_, hints, false, std::nullopt, nullptr, true, false, nullptr,
                                    full_rows, nullptr, tile::MatmulPlanQuery::kCandidate);
    Check(plan.has_value(), "expected an emitter-supported tiled matmul");
    return plans_.emplace(full_rows, std::move(*plan)).first->second;
  }
  size_t Size() const { return plans_.size(); }

 private:
  ir::AssignStmtPtr assign_;
  int rows_;
  std::map<int, tile::MatmulTiling> plans_;
};

al::ValueNode Matrix(std::string name, int rows, int cols, DataType dtype, bool selectable,
                     std::optional<std::string> producer = std::nullopt) {
  al::ValueNode value;
  value.name = std::move(name);
  value.shape = {rows, cols};
  value.dtype = dtype;
  value.memory_space = ir::MemorySpace::DDR;
  value.current_layout = nd;
  value.admissible_layouts = {nd};
  if (selectable) value.admissible_layouts.push_back(nz);
  value.producer_op_id = std::move(producer);
  return value;
}

double Load(const al::LayoutCostModel& model, const al::ValueNode& gm, al::LayoutSpec layout) {
  auto mat = gm;
  mat.memory_space = ir::MemorySpace::Mat;
  mat.current_layout = al::LayoutSpec::FractalNZ();
  mat.admissible_layouts = {mat.current_layout};
  const auto c0 = ir::tensor_view_semantics::NzC0Elems(gm.dtype);
  const pypto::backend::NzMatLoadWindow window{gm.shape[0], gm.shape[0], gm.shape[1] / c0};
  const auto load = model.PlanLoad(gm, mat, layout, mat.current_layout, window);
  Check(load.has_value(), "benchmark operand has no legal GM-to-Mat load");
  return load->cycles;
}

void PrintPlan(const char* name, al::LayoutSpec contract, const tile::MatmulTiling& p) {
  std::cout << "plan\t" << name << '\t' << Name(contract) << '\t' << p.m << '\t' << p.n << '\t' << p.k << '\t'
            << static_cast<int>(p.stationarity) << '\t' << p.double_buffer_c << '\t' << p.os_holds_a << '\t'
            << p.estimated_cost_cycles << '\n';
}

int Run(const std::filesystem::path& dir) {
  pypto::backend::BackendConfig::SetBackendType(pypto::backend::BackendType::Ascend910);
  Region producer(dir / "producer.msgpack", 192), consumer(dir / "consumer.msgpack", 192);
  al::LayoutProblemInstance instance;
  instance.forbid_unmaterializable_gm_conversions = true;
  auto a = Matrix("a", 192, 64, DataType::BF16, false);
  auto w = Matrix("w", 64, 512, DataType::BF16, true);
  w.is_named_nz_input = w.is_reusable_weight = true;
  auto c = Matrix("c", 192, 512, DataType::FP32, true, "produce");
  auto b = Matrix("b", 512, 32, DataType::FP32, false);
  auto d = Matrix("d", 192, 32, DataType::FP32, false, "consume");
  d.is_external_output = true;
  for (const auto& value : {a, w, c, b, d}) instance.AddValue(value);
  al::OperationNode make{"produce", "matmul-region", {"a", "w"}, "c", 1, {}};
  al::OperationNode use{"consume", "matmul-region", {"c", "b"}, "d", 1, {}};
  auto& model = instance.cost_model;
  model.SetBackend(*pypto::backend::BackendConfig::GetBackend());
  for (auto weight : {nd, nz}) {
    for (auto middle : {nd, nz}) {
      double cost = producer.Plan(middle).estimated_cost_cycles + Load(model, a, nd) + Load(model, w, weight);
      make.configs.push_back({"produce", make.op_name, {nd, weight}, middle, cost, ""});
    }
  }
  for (auto middle : {nd, nz}) {
    double cost = consumer.Plan(nd).estimated_cost_cycles + Load(model, c, middle) + Load(model, b, nd);
    use.configs.push_back({"consume", use.op_name, {middle, nd}, nd, cost, ""});
  }
  instance.operations = {make, use};
  Check(producer.Size() == 2 && consumer.Size() == 1, "unexpected number of L0 searches");
  std::cout << std::setprecision(15);
  std::cout << "searches\t" << producer.Size() << '\t' << consumer.Size() << '\n';
  PrintPlan("producer", nd, producer.Plan(nd));
  PrintPlan("producer", nz, producer.Plan(nz));
  PrintPlan("consumer", nd, consumer.Plan(nd));
  // Zero denotes the steady-state run. All reported costs are per forward.
  for (const int horizon : {1, 1000, 0}) {
    const bool resident = horizon == 0;
    model.steady_state = resident;
    model.expected_uses = std::max(horizon, 1);
    for (auto& op : instance.operations) op.invocations = model.expected_uses;
    const auto preparation = [&](al::LayoutSpec weight) {
      return resident || weight == nd ? 0.0 : model.EstimateConversionCost(w, nd, nz) / model.expected_uses;
    };
    double best = std::numeric_limits<double>::infinity();
    for (const auto& p : make.configs) {
      for (const auto& q : use.configs) {
        if (p.output_layout != q.input_layouts[0]) continue;
        const auto weight = p.input_layouts[1];
        // Independent total for each realizable pair. The chooser already owns
        // the drain; adding AutoLayout's store here would charge it twice.
        const double total = p.op_cost_cycles + q.op_cost_cycles + preparation(weight);
        best = std::min(best, total);
        std::cout << "candidate\t" << horizon << '\t' << Name(weight) << '\t' << Name(p.output_layout) << '\t'
                  << total << '\n';
      }
    }
    for (const auto& method : {std::string("DP"), std::string("FM")}) {
      auto result = method == "DP" ? al::SolveTreewidthDP(instance) : al::SolveGreedyFM(instance);
      const double per_forward = result.TotalCostCycles() / model.expected_uses;
      if (method == "DP") Check(std::abs(per_forward - best) < 1e-6, "DP differs from enumeration");
      auto pick = result.Assignment().op_configs.at("produce");
      Check(result.Assignment().op_configs.at("consume").input_layouts[0] == pick.output_layout,
            "unmaterializable split across the private buffer");
      const double independent = pick.op_cost_cycles +
                                 result.Assignment().op_configs.at("consume").op_cost_cycles +
                                 preparation(pick.input_layouts[1]);
      Check(std::abs(per_forward - independent) < 1e-6, "selected assignment cost differs from oracle");
      std::cout << "winner\t" << horizon << '\t' << method << '\t' << Name(pick.input_layouts[1]) << '\t'
                << Name(pick.output_layout) << '\t' << per_forward << '\n';
    }
  }
  return 0;
}

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Usage: joint_matmul <directory with producer.msgpack and consumer.msgpack>\n";
    return 2;
  }
  try {
    return Run(argv[1]);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
