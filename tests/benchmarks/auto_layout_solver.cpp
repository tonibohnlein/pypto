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

// Benchmark the native solvers on a pre-layout Program exported by export_auto_layout_input.py.
// The extraction, IR writeback, warmup and serialization are outside the timed region.
// Standalone CMake builds configured with BUILD_TESTING=ON expose this target.
// source .claude/skills/testing/load-env.sh
// cmake --build build --target auto_layout_solver --parallel "$PYPTO_BUILD_JOBS"
// build/tests/ut/cpp/auto_layout_solver <pre-layout-program.msgpack>
#include <algorithm>
#include <array>
#include <chrono>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <variant>

#include "pypto/backend/ascend/ascend_layout_spec.h"
#include "pypto/backend/ascend/vec_to_mat_boundary.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/backend/common/vec_to_mat_handoff.h"
#include "pypto/core/error.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/serialization/deserializer.h"
#include "pypto/ir/serialization/serializer.h"
#include "pypto/ir/transforms/auto_layout/extractor.h"
#include "pypto/ir/transforms/auto_layout/solver.h"
#include "pypto/ir/transforms/auto_layout/writer.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "src/ir/transforms/auto_layout/nz_register_producer.h"

namespace al = pypto::ir::auto_layout;

namespace {

namespace ir = pypto::ir;
using pypto::backend::VecToMatProtocol;

class CheckForcedHandoffs : public ir::IRVisitor {
 public:
  CheckForcedHandoffs(VecToMatProtocol protocol, const al::LayoutSpec& source_layout)
      : insert_(protocol == VecToMatProtocol::AivInsert), source_layout_(source_layout) {}

  void Check(const ir::ProgramPtr& program, bool before_writeback = false) {
    count_ = 0;
    observed_split_sites_ = 0;
    before_writeback_ = before_writeback;
    if (!insert_ && before_writeback_) {
      al::FindNzRegisterProducers(program, pypto::backend::GetAscend950LayoutSpec(), &split_sites_);
    }
    for (const auto& [_, function] : program->functions_) {
      authored_only_ = !insert_ && function->func_type_ == ir::FunctionType::AIV;
      if (authored_only_ ||
          function->func_type_ == (insert_ ? ir::FunctionType::AIV : ir::FunctionType::InCore)) {
        VisitStmt(function->body_);
      }
    }
    if (!before_writeback_ && observed_split_sites_ != split_sites_.size())
      throw pypto::ValueError("A forced authored FIFO site was lost during writeback");
    if (count_ == 0)
      throw pypto::ValueError("Input contains no Vec-to-Mat handoff for the requested protocol");
  }

 private:
  void VisitExpr_(const ir::CallPtr& call) override {
    if (!insert_ && ir::IsOp(call, "tile.tpush_to_aic") &&
        (before_writeback_ ? split_sites_.count(call.get()) != 0
                           : call->GetAttr<bool>(pypto::backend::kVecToMatSourceSelectedAttr))) {
      ++count_;
      ++observed_split_sites_;
      if (!before_writeback_ &&
          al::EffectiveTileLayout(ir::As<ir::TileType>(call->args_[0]->GetType())) != source_layout_)
        throw pypto::ValueError("Forced layout did not reach the authored FIFO");
    }
    if (!insert_ && !authored_only_ && ir::IsOp(call, "tile.aic_gather")) {
      ++count_;
      if (!before_writeback_ &&
          (!call->GetAttr<bool>(pypto::backend::kVecToMatSourceSelectedAttr) ||
           al::EffectiveTileLayout(ir::As<ir::TileType>(call->args_.at(0)->GetType())) != source_layout_)) {
        throw pypto::ValueError("Forced Vec-to-Mat layout is unavailable for a split gather");
      }
    }
    if (!authored_only_ && ir::IsOp(call, insert_ ? "tile.assemble" : "tile.move")) {
      const auto source = ir::As<ir::TileType>(call->args_.at(insert_ ? 1 : 0)->GetType());
      const auto target = ir::As<ir::TileType>(call->GetType());
      const auto offsets = insert_ ? ir::As<ir::MakeTuple>(call->args_.at(2)) : nullptr;
      if ((!insert_ || offsets) && pypto::backend::ResolveVecToMatBoundary(
                                       pypto::backend::GetAscend950LayoutSpec(), source, target, offsets)) {
        ++count_;
        const bool marked = call->GetAttr<bool>(pypto::backend::kVecToMatSourceSelectedAttr);
        if (before_writeback_ && marked) {
          throw pypto::ValueError("Input must precede AutoLayout Vec-to-Mat route selection");
        }
        if (!before_writeback_ && (!marked || al::EffectiveTileLayout(source) != source_layout_)) {
          throw pypto::ValueError("Forced Vec-to-Mat layout is unavailable for a handoff in this program");
        }
      }
    }
    IRVisitor::VisitExpr_(call);
  }

  ir::SplitFifoSlots split_sites_;
  size_t observed_split_sites_ = 0;
  bool authored_only_ = false;
  bool insert_;
  bool before_writeback_ = false;
  al::LayoutSpec source_layout_;
  size_t count_ = 0;
};

int ForceVecToMat(int argc, char** argv) {
  if (argc != 6) {
    std::cerr << "Usage: auto_layout_solver force-vec-to-mat <input.msgpack> <output.msgpack> "
                 "<aiv-insert|mixed-fifo> <direct|plain|row-plus-one|register-nz|register-row-plus-one>\n";
    return 2;
  }
  try {
    const std::string protocol_name = argv[4];
    if (protocol_name != "aiv-insert" && protocol_name != "mixed-fifo") {
      throw pypto::ValueError("Unknown Vec-to-Mat protocol: " + protocol_name);
    }
    const auto protocol =
        protocol_name == "aiv-insert" ? VecToMatProtocol::AivInsert : VecToMatProtocol::MixedFifo;
    const std::string route = argv[5];
    al::LayoutSpec layout;
    if (route == "direct") {
      layout = al::LayoutSpec::RowMajorFlat();
    } else if (route == "plain" || route == "register-nz") {
      layout = al::LayoutSpec::FractalNZ();
    } else if (route == "row-plus-one" || route == "register-row-plus-one") {
      layout = al::LayoutSpec::FractalNZRowPlusOne();
    } else {
      throw pypto::ValueError("Unknown Vec-to-Mat route: " + route);
    }
    const auto program =
        std::dynamic_pointer_cast<const ir::Program>(ir::serialization::DeserializeFromFile(argv[2]));
    if (!program) throw pypto::ValueError("Expected serialized Program");
    CheckForcedHandoffs checks(protocol, layout);
    checks.Check(program, /*before_writeback=*/true);
    pypto::backend::BackendConfig::SetBackendType(pypto::backend::BackendType::Ascend950);
    al::LayoutCostModel model;
    model.vec_to_mat_force = {protocol, layout, route == "register-nz" || route == "register-row-plus-one"};
    al::LayoutWritebackBindings bindings;
    const auto instance = al::ExtractLayoutInstance(program, model, {}, {}, &bindings);
    const auto result = al::SolveAutoLayout(instance);
    const auto rewritten =
        al::detail::ApplySolvedLayout(instance, std::move(bindings), result.WritebackAssignment());
    checks.Check(rewritten);
    ir::serialization::SerializeToFile(rewritten, argv[3]);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 2;
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && std::string(argv[1]) == "force-vec-to-mat") return ForceVecToMat(argc, argv);
  using pypto::backend::BackendType;
  BackendType target = BackendType::Ascend910;
  bool dump_costs = false;
  for (int i = 2; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--dump-costs") {
      dump_costs = true;
    } else if (flag == "--backend" && i + 1 < argc) {
      const std::string arch = argv[++i];
      if (arch != "a2a3" && arch != "a5") {
        std::cerr << "Unknown backend: " << arch << '\n';
        return 2;
      }
      target = arch == "a5" ? BackendType::Ascend950 : BackendType::Ascend910;
    } else {
      std::cerr << "Unknown or incomplete argument: " << flag << '\n';
      return 2;
    }
  }
  if (argc < 2) {
    std::cerr
        << "Usage: auto_layout_solver <pre-layout-program.msgpack> [--backend a2a3|a5] [--dump-costs]\n";
    return 2;
  }
  const auto program = std::dynamic_pointer_cast<const pypto::ir::Program>(
      pypto::ir::serialization::DeserializeFromFile(argv[1]));
  if (!program) throw pypto::ValueError("Expected serialized Program");
  pypto::backend::BackendConfig::SetBackendType(target);
  const auto problem = al::ExtractLayoutInstance(program);
  if (dump_costs) {
    std::cout << "backend\top_id\top_name\tinputs\toutput\tinvocations\tcycles_per_invocation\tnotes"
                 "\tinput_values\toutput_value\trequired_source_value\n";
    for (const auto& op : problem.operations) {
      for (const auto& config : op.configs) {
        std::cout << pypto::backend::BackendTypeToString(target) << '\t' << op.op_id << '\t' << op.op_name
                  << '\t';
        for (size_t i = 0; i < config.input_layouts.size(); ++i) {
          if (i > 0) std::cout << ',';
          std::cout << config.input_layouts[i].ShortName();
        }
        std::cout << '\t' << config.output_layout.ShortName() << '\t' << op.invocations << '\t'
                  << std::setprecision(10) << config.op_cost_cycles << '\t' << config.notes << '\t';
        for (size_t i = 0; i < op.inputs.size(); ++i) {
          if (i > 0) std::cout << ',';
          std::cout << op.inputs[i];
        }
        std::cout << '\t' << op.output << '\t'
                  << (config.required_source_input ? op.inputs.at(*config.required_source_input) : "")
                  << '\n';
      }
    }
    return 0;
  }
  const al::IndexedProblem indexed(problem);
  const auto movable = std::count_if(indexed.Ops().begin(), indexed.Ops().end(),
                                     [](const auto& op) { return op.costs.size() > 1; });
  size_t max_scope = 0;
  for (const auto& value : indexed.Values()) {
    size_t active = 0;
    for (auto u : value.participants) {
      if (indexed.Ops()[u].costs.size() > 1) ++active;
    }
    max_scope = std::max(max_scope, active);
  }

  al::LayoutSolverConfig cfg;
  cfg.collect_treewidth_stats = false;
  const std::string path = argv[1];
  const std::string filename = path.substr(path.find_last_of('/') + 1);
  const auto extension = filename.find_last_of('.');
  const std::string name = extension == 0 ? filename : filename.substr(0, extension);
  const std::array<std::string, 4> modes = {"dp", "greedy", "greedy_fm", "auto"};
  std::cout << "case\tops\tmovable\tmax_factor_scope\tmode\trepeat\tms\tmodeled_"
               "cycles\tevaluations\ttermination\twriteback\n";
  for (int round = 0; round <= 5; ++round) {
    for (size_t i = 0; i < modes.size(); ++i) {
      const auto& mode = modes[(i + round) % modes.size()];
      al::LayoutSolverResult result;
      std::string rejected;
      const auto start = std::chrono::steady_clock::now();
      try {
        if (mode == "dp") {
          result = al::SolveTreewidthDP(problem, cfg);
        } else if (mode == "greedy") {
          result = al::SolveGreedy(problem, std::nullopt, cfg);
        } else if (mode == "greedy_fm") {
          result = al::SolveGreedyFM(problem, cfg);
        } else {
          result = al::SolveAutoLayout(problem, std::nullopt, cfg);
        }
      } catch (const pypto::ValueError& e) {
        const std::string reason(e.what());
        const bool dp_limit =
            reason.find("exceeds max_") != std::string::npos ||
            reason.find("exceeded max_evaluations=") != std::string::npos ||
            reason.find("exceeding the min-fill decomposition limit of ") != std::string::npos;
        if (mode != "dp" || !dp_limit) throw;
        rejected = reason.substr(0, reason.find('\n'));
      }
      const double ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      if (!round) continue;
      std::cout << name << '\t' << indexed.NumOps() << '\t' << movable << '\t' << max_scope << '\t' << mode
                << '\t' << round << '\t' << std::setprecision(10) << ms << '\t';
      if (rejected.empty()) {
        if (round == 1 && result.writeback_issues.empty()) {
          al::ApplyLayoutAssignment(program, result.WritebackAssignment());
        }
        std::cout << std::setprecision(17) << result.TotalCostCycles() << '\t' << result.stats.evaluated_moves
                  << '\t' << result.stats.termination_reason << '\t'
                  << (result.writeback_issues.empty() ? "ok" : result.writeback_issues.front()) << '\n';
      } else {
        std::cout << "NA\tNA\t" << rejected << "\tNA\n";
      }
    }
  }
}
