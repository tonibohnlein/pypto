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

#include "src/ir/transforms/dsa/execution_control.h"

#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/kind_traits.h"

namespace pypto::ir::dsa_adapter {
namespace {

class ControlBuilder {
 public:
  ControlBuilder(ExecutionControl* control, const OccurrenceVisitor& visit)
      : control_(control), visit_(visit) {}

  void Build(const StmtPtr& body) {
    if (control_) {
      *control_ = {};
      control_->regions.push_back({0, nullptr});
      Point(0);
      Point(0);
    }
    // Assign region IDs when entering each arm, so nested then regions
    // precede the outer else. Record unreachable lexical sites as well.
    pending_.push_back({body, {}, 0, kExit});
    while (!pending_.empty()) {
      auto frame = std::move(pending_.back());
      pending_.pop_back();
      if (frame.owner) {
        const auto parent = frame.path.id;
        frame.path.id = next_path_id_++;
        if (control_) {
          INTERNAL_CHECK_SPAN(parent < control_->regions.size() && frame.path.id == control_->regions.size(),
                              frame.owner->span_)
              << "Invalid lexical region " << frame.path.id << " under parent " << parent;
          control_->regions.push_back({parent, frame.owner});
          control_->points[frame.tail].region = frame.path.id;
        }
      }
      Visit(frame);
    }
  }

 private:
  using Kind = ControlEdge::Kind;
  static constexpr size_t kExit = 1;

  struct LoopTargets {
    bool active;
    size_t latch;
    size_t exit;
  };

  struct Frame {
    StmtPtr stmt;
    StructuredPath path;
    size_t begin;
    size_t next;
    LoopTargets targets{};
    StmtPtr owner{};  // A branch or loop body starts a new lexical path.
    size_t tail = 0;
  };

  size_t Point(size_t region, const StmtPtr& stmt = nullptr) {
    if (!control_) return 0;
    control_->points.push_back({region, stmt, std::nullopt, {}});
    return control_->points.size() - 1;
  }

  void Connect(size_t from, size_t to, Kind kind = Kind::Next) {
    if (!control_) return;
    INTERNAL_CHECK(from < control_->points.size() && to < control_->points.size())
        << "Invalid control edge " << from << " -> " << to;
    control_->points[from].successors.push_back({to, kind, {}});
  }

  // Every frame owns the interval from begin to its normal successor.
  // Abrupt exits use the nearest loop targets or the function exit,
  // leaving the lexical suffix disconnected on that path.
  void Visit(const Frame& frame) {
    const auto& stmt = frame.stmt;
    const auto region = frame.path.id;
    if (control_) control_->points[frame.begin].region = region;
    if (const auto seq = As<SeqStmts>(stmt)) {
      if (seq->stmts_.empty()) {
        Connect(frame.begin, frame.next);
        return;
      }
      size_t next = frame.next;
      for (size_t i = seq->stmts_.size(); i > 0; --i) {
        const auto start = i == 1 ? frame.begin : Point(region);
        pending_.push_back({seq->stmts_[i - 1], frame.path, start, next, frame.targets});
        next = start;
      }
      return;
    }
    if (control_) control_->points[frame.begin].statement = stmt;
    if (const auto branch = As<IfStmt>(stmt)) {
      if (branch->HasElse()) {
        PushArm(frame, branch, branch->else_body_, Kind::Else);
      } else {
        Connect(frame.begin, frame.next, Kind::Else);
      }
      PushArm(frame, branch, branch->then_body_, Kind::Then);
    } else if (const auto loop = As<LoopStmt>(stmt)) {
      PushLoop(frame, loop);
    } else if (const auto scope = As<ScopeStmt>(stmt)) {
      PushScope(frame, scope->body_, As<RuntimeScopeStmt>(stmt) ? Kind::Next : Kind::Opaque);
    } else if (const auto simt = As<SimtScopeStmt>(stmt)) {
      PushScope(frame, simt->body_, Kind::Opaque);
    } else {
      VisitLeaf(frame);
    }
  }

  void PushScope(const Frame& frame, const StmtPtr& body, Kind kind) {
    const auto begin = Point(frame.path.id);
    Connect(frame.begin, begin, kind);
    pending_.push_back({body, frame.path, begin, frame.next, frame.targets});
  }

  void PushArm(const Frame& frame, const IfStmtPtr& branch, const ControlFlowBodyPtr& body, Kind kind) {
    const auto begin = Point(frame.path.id);
    const auto tail = Point(frame.path.id);
    Connect(frame.begin, begin, kind);
    Connect(tail, frame.next, Kind::Yield);
    if (control_) {
      auto& edge = control_->points[tail].successors.back();
      if (branch->return_vars_.size() != body->yield_values_.size()) {
        edge.kind = Kind::Opaque;
      } else {
        for (size_t i = 0; i < branch->return_vars_.size(); ++i) {
          edge.bindings.emplace_back(branch->return_vars_[i], body->yield_values_[i]);
        }
      }
    }
    pending_.push_back({body->stmts_, frame.path, begin, tail, frame.targets, branch, tail});
  }

  void PushLoop(const Frame& frame, const LoopStmtPtr& loop) {
    const auto region = frame.path.id;
    const auto test = Point(region, loop);
    const auto body = Point(region);
    const auto tail = Point(region);
    const auto latch = Point(region, loop);
    const auto exit = Point(region);
    const auto counted = As<ForStmt>(loop);
    const bool serial = (!counted || counted->kind_ == ForKind::Sequential) &&
                        loop->iter_args_.size() == loop->return_vars_.size() &&
                        loop->iter_args_.size() == loop->body_->yield_values_.size();
    Connect(frame.begin, test, serial ? Kind::Enter : Kind::Opaque);
    Connect(test, body, Kind::Body);
    Connect(test, exit, Kind::Exit);
    // Break and a false test publish the current carries exactly once.
    Connect(exit, frame.next);
    Connect(tail, latch, Kind::Yield);
    // An unsupported schedule cannot establish a same-worker successor.
    Connect(latch, serial ? test : frame.next, serial ? Kind::Backedge : Kind::Opaque);
    if (control_ && serial) {
      auto& init = control_->points[frame.begin].successors.back().bindings;
      auto& yield = control_->points[tail].successors.back().bindings;
      auto& results = control_->points[exit].successors.back().bindings;
      if (counted) init.emplace_back(counted->loop_var_, counted->start_);
      for (size_t i = 0; i < loop->iter_args_.size(); ++i) {
        const auto& arg = loop->iter_args_[i];
        init.emplace_back(arg, arg->initValue_);
        yield.emplace_back(arg, loop->body_->yield_values_[i]);
        results.emplace_back(loop->return_vars_[i], arg);
      }
    }
    pending_.push_back({loop->body_->stmts_, {region, true}, body, tail, {true, latch, exit}, loop, tail});
  }

  void VisitLeaf(const Frame& frame) {
    const auto& stmt = frame.stmt;
    if (const auto assignment = As<AssignStmt>(stmt)) {
      RecordOccurrence(frame, frame.begin, assignment->value_, assignment->var_);
    } else if (const auto eval = As<EvalStmt>(stmt)) {
      RecordOccurrence(frame, frame.begin, eval->expr_, nullptr);
    } else if (const auto ret = As<ReturnStmt>(stmt)) {
      size_t point = frame.begin;
      for (const auto& value : ret->value_) {
        if (!As<Call>(value) && !As<Submit>(value)) continue;
        if (control_ && control_->points[point].site) {
          const auto next = Point(frame.path.id, ret);
          Connect(point, next);
          point = next;
        }
        RecordOccurrence(frame, point, value, nullptr);
      }
      Connect(point, kExit, Kind::Return);
      ++global_order_;
      return;
    } else if (frame.targets.active && As<BreakStmt>(stmt)) {
      Connect(frame.begin, frame.targets.exit, Kind::Break);
      return;
    } else if (frame.targets.active && As<ContinueStmt>(stmt)) {
      // Continue advances the induction variable without executing the
      // skipped body yield or replacing the current iteration arguments.
      Connect(frame.begin, frame.targets.latch, Kind::Continue);
      return;
    } else {
      Connect(frame.begin, frame.next, Kind::Opaque);
      return;
    }
    Connect(frame.begin, frame.next);
    ++global_order_;
  }

  void RecordOccurrence(const Frame& frame, size_t point, const ExprPtr& value, const VarPtr& result) {
    // Allocate IDs in lexical order, independently of point allocation and
    // of which outputs were requested. A return may repeat the same call.
    std::optional<size_t> site;
    if (As<Call>(value) || As<Submit>(value)) {
      site = next_site_++;
      if (control_) {
        INTERNAL_CHECK_SPAN(!control_->points[point].site, frame.stmt->span_)
            << "Two operation occurrences share control point " << point;
        control_->points[point].site = site;
      }
    }
    if (visit_) visit_(value, result, global_order_, frame.path, site);
  }

  ExecutionControl* control_;
  const OccurrenceVisitor& visit_;
  std::vector<Frame> pending_;
  size_t global_order_ = 0;
  size_t next_path_id_ = 1;
  size_t next_site_ = 0;
};

}  // namespace

void WalkExecutionControl(const FunctionPtr& func, ExecutionControl* control,
                          const OccurrenceVisitor& visit) {
  ControlBuilder(control, visit).Build(func->body_);
}

ExecutionControl BuildExecutionControl(const FunctionPtr& func) {
  ExecutionControl control;
  WalkExecutionControl(func, &control, {});
  return control;
}

}  // namespace pypto::ir::dsa_adapter
