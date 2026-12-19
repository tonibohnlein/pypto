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

#include "src/ir/transforms/dsa/reuse_access_analysis.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/stmt_dependency_analysis.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/ir/transforms/dsa/reuse_access_contracts.h"
#include "src/ir/transforms/dsa/reuse_access_facts.h"
#include "src/ir/transforms/dsa/reuse_control_flow.h"
#include "src/ir/transforms/dsa/reuse_execution_order.h"
#include "src/ir/transforms/dsa/reuse_execution_paths.h"
#include "src/ir/transforms/dsa/reuse_footprint.h"

namespace pypto::ir::dsa_adapter::reuse_access {

namespace {
std::optional<uint64_t> GetTripCount(const ForStmtPtr& loop) {
  if (AreExprsEqual(loop->start_, loop->stop_)) return 0;
  const auto start = transform_utils::EvalConstInt(loop->start_);
  const auto stop = transform_utils::EvalConstInt(loop->stop_);
  const auto step = transform_utils::EvalConstInt(loop->step_);
  if (!start || !stop || !step || *step == 0) return std::nullopt;
  return transform_utils::ComputeUnsignedTripCount(*start, *stop, *step);
}

using TupleResultElements = std::unordered_map<const Var*, std::map<int, VarPtr>>;

// Collect these references in one walk before indexing the access sites.
class AccessInputCollector : public IRVisitor {
 public:
  bool UsesBoolean(const Var* var) const { return boolean_uses_.count(var); }
  const TupleResultElements& Elements() const { return elements_; }

 protected:
  void VisitExpr_(const VarPtr& op) override {
    const auto type = As<ScalarType>(op->GetType());
    if (type && type->dtype_ == DataType::BOOL) boolean_uses_.insert(op.get());
    IRVisitor::VisitExpr_(op);
  }

  void VisitStmt_(const AssignStmtPtr& op) override {
    if (const auto get_item = As<TupleGetItemExpr>(op->value_)) {
      if (const VarPtr tuple = AsVarLike(get_item->tuple_); tuple && get_item->index_ >= 0) {
        elements_[tuple.get()][get_item->index_] = op->var_;
      }
    }
    IRVisitor::VisitStmt_(op);
  }

 private:
  TupleResultElements elements_;
  std::unordered_set<const Var*> boolean_uses_;
};

bool UsesAccumulatorPolicy(const FunctionPtr& function, const AllocationPlan& plan,
                           const backend::Backend& backend) {
  const auto* target = backend.GetExtension<backend::AscendTargetSpec>();
  if (!target || target->toolchain.pto_target_arch != "a2a3" ||
      function->GetAttr<bool>(kAttrBufferIrSelected, false)) {
    return false;
  }
  const uint64_t capacity = backend.GetMemSize(MemorySpace::Acc);
  std::unordered_set<const Var*> parameter_bases;
  for (const auto& parameter : function->params_) {
    const auto tile = As<TileType>(parameter->GetType());
    if (tile && tile->memory_space_ == MemorySpace::Acc && tile->memref_) {
      parameter_bases.insert(GetDefinedMemRef(tile)->base_.get());
    }
  }
  size_t roots = 0;
  for (const auto& interval : plan.intervals) {
    if (interval.memory_space != MemorySpace::Acc || interval.size == 0 || interval.size > capacity) continue;
    const auto tile = interval.variable ? As<TileType>(interval.variable->GetType()) : nullptr;
    const auto memref = tile ? GetDefinedMemRef(tile) : nullptr;
    if (memref && !parameter_bases.count(memref->base_.get()) &&
        !plan.declared_allocation_sizes.count(memref->base_.get()) && ++roots == 2) {
      return true;
    }
  }
  return false;
}

}  // namespace

class AccessAnalysis::Builder final : public IRVisitor {
 public:
  Builder(AccessAnalysis& facts, const AllocationPlan& plan, const AccessInputCollector& inputs,
          AccessRecorder* recorder, bool buffer_ir_selected, bool blocked_nz,
          const std::vector<VarPtr>& params, ReuseRecognitionWork* work)
      : facts_(facts),
        plan_(plan),
        tuple_results_(inputs.Elements()),
        recorder_(recorder),
        work_(work),
        track_issue_dependencies_(facts.use_accumulator_policy_),
        track_index_dependencies_(recorder && recorder->track_indices),
        buffer_ir_selected_(buffer_ir_selected),
        blocked_nz_(blocked_nz) {
    for (size_t i = 0; i < params.size(); ++i) {
      const auto& param = params[i];
      const auto scalar = As<ScalarType>(param->GetType());
      // Count only referenced Booleans against the assignment limit.
      if (inputs.UsesBoolean(param.get())) facts_.boolean_parameters_.push_back(param.get());
      if (TracksAccessFacts()) {
        facts_.parameters_.insert(param.get());
        if (scalar) facts_.scalar_parameters_.insert(param.get());
        if (const auto tensor = AsTensorTypeLike(param->GetType()); tensor && tensor->memref_) {
          auto [it, unique] = facts_.tensor_parameters_.try_emplace((*tensor->memref_)->base_.get(), i);
          if (!unique) it->second.reset();
        }
        if (const auto interval = facts_.footprints_.FindInterval(param)) {
          facts_.parameter_intervals_.insert(*interval);
        }
      }
    }
  }

  void Collect(const StmtPtr& body) {
    VisitRegion(body);
    if (TracksAccessFacts()) facts_.footprints_.Views();
    facts_.order_.Finalize();
  }

 protected:
  void VisitStmt_(const SeqStmtsPtr& op) override { VisitSequence(op); }

  void VisitStmt_(const AssignStmtPtr& op) override {
    if (TracksAccessFacts()) {
      facts_.definition_nodes_.emplace(op->var_.get(), DefinitionSite{node_stack_.back(), global_order_});
    }
    // Scope-dependent queries decline the function on depth overflow. Stop
    // copying paths here so deeply nested scalar definitions stay bounded.
    if (!facts_.exceeds_directional_control_depth_ &&
        (track_issue_dependencies_ || facts_.track_matrix_operands_) &&
        (!branch_path_.empty() || !loop_stack_.empty())) {
      facts_.definition_scopes_.emplace(op->var_.get(), std::make_pair(branch_path_, loop_stack_));
    }
    RecordValue(op->value_, op->var_);
    if (const auto input = AsVarLike(op->value_)) RecordLocalAlias(op->var_, input);
    ++global_order_;
  }

  void VisitStmt_(const EvalStmtPtr& op) override {
    RecordValue(op->expr_, nullptr);
    ++global_order_;
  }

  void VisitStmt_(const ReturnStmtPtr& op) override {
    for (const ExprPtr& value : op->value_) {
      RecordEscapingTiles(value);
      RecordValue(value, nullptr);
      ++global_order_;
    }
    // A return at the end of a terminal branch cannot skip any later
    // statement. Returns inside loops can still skip the next visit.
    if (!loop_stack_.empty() || !tail_position_) ++facts_.early_exit_count_;
  }

  void VisitStmt_(const BreakStmtPtr&) override { ++facts_.early_exit_count_; }
  void VisitStmt_(const ContinueStmtPtr&) override { ++facts_.early_exit_count_; }

  void VisitStmt_(const IfStmtPtr& op) override {
    const size_t branch_id = next_control_id_++;
    facts_.guards_.emplace(branch_id, op->condition_);
    branch_path_.push_back({branch_id, false, loop_stack_.size()});
    CheckDirectionalControlDepth();
    const auto exits = facts_.early_exit_count_;
    const auto yes = next_region_ + 1;
    VisitControlFlowBody(op->then_body_);
    branch_path_.pop_back();
    if (op->HasElse()) {
      branch_path_.push_back({branch_id, true, loop_stack_.size()});
      const auto no = next_region_ + 1;
      VisitControlFlowBody(op->else_body_);
      branch_path_.pop_back();
      if (exits == facts_.early_exit_count_ && !op->then_body_->stmts_->stmts_.empty() &&
          !op->else_body_->stmts_->stmts_.empty()) {
        facts_.order_.RecordJoin(region_, yes, no);
      }
      if (facts_.track_matrix_operands_) {
        for (size_t i = 0; i < op->return_vars_.size(); ++i) {
          const auto& result = op->return_vars_[i];
          if (As<ScalarType>(result->GetType())) {
            facts_.scalar_joins_.emplace(result.get(),
                                         ScalarJoin{op->condition_, op->then_body_->yield_values_[i],
                                                    op->else_body_->yield_values_[i]});
          }
        }
      }
    }
  }

  void VisitStmt_(const ForStmtPtr& op) override {
    if (recorder_ && recorder_->loop == op.get()) recorder_->loop_id = next_control_id_;
    const auto count = GetTripCount(op);
    const auto id = next_control_id_;
    facts_.loops_.emplace(id, CountedLoop{op.get(), count, node_stack_.back()});
    // Nonsequential scheduling still blocks the directional policy even if
    // its range has just one element.
    facts_.has_repeating_loop_ |= op->kind_ != ForKind::Sequential || !count || *count > 1;
    VisitLoop(op->body_);
    facts_.loops_.at(id).end_node = facts_.order_.NodeCount();
  }

  void VisitStmt_(const WhileStmtPtr& op) override {
    facts_.loops_.emplace(next_control_id_, CountedLoop{nullptr, std::nullopt, node_stack_.back()});
    facts_.has_repeating_loop_ = true;
    VisitLoop(op->body_);
  }

 private:
  bool TracksAccessFacts() const {
    return recorder_ || facts_.use_directional_policy_ || facts_.track_matrix_operands_ ||
           track_issue_dependencies_;
  }
  bool TracksMatExplanation() const {
    return recorder_ && !recorder_->selected.empty() && facts_.track_matrix_operands_;
  }
  MatTransferDetails* RecordedMatTransfer(size_t interval) const {
    if (!recorder_) return nullptr;
    const auto found = recorder_->mat_transfers.find(interval);
    return found == recorder_->mat_transfers.end() ? nullptr : &found->second;
  }
  void CheckDirectionalControlDepth() {
    facts_.exceeds_directional_control_depth_ |=
        branch_path_.size() + loop_stack_.size() > kDirectionalControlDepthLimit;
  }

  struct CompoundFrame {
    size_t entry = 0;
    std::vector<size_t> children;
  };

  void VisitLoop(const ControlFlowBodyPtr& body) {
    const size_t loop_id = next_control_id_++;
    loop_stack_.push_back(loop_id);
    CheckDirectionalControlDepth();
    VisitControlFlowBody(body);
    loop_stack_.pop_back();
  }

  void VisitControlFlowBody(const ControlFlowBodyPtr& body) {
    IRVisitor::VisitControlFlowBody(body);
    for (const auto& value : body->yield_values_) RecordEscapingTiles(value);
  }

  void RecordEscapingTiles(const ExprPtr& value) {
    if (!facts_.use_directional_policy_ && !facts_.track_matrix_operands_) return;
    if (const auto interval = facts_.footprints_.FindInterval(AsVarLike(value))) {
      facts_.escaping_tiles_.insert(*interval);
    } else if (const auto tuple = As<MakeTuple>(value)) {
      for (const auto& element : tuple->elements_) RecordEscapingTiles(element);
    }
  }

  void VisitRegion(const StmtPtr& region) {
    if (const auto seq = As<SeqStmts>(region)) {
      VisitSequence(seq);
      return;
    }
    VisitRegionStatement(region, nullptr);
  }

  void VisitSequence(const SeqStmtsPtr& op) {
    const size_t parent = region_;
    region_ = ++next_region_;
    const stmt_dep::StmtDependencyGraph graph = stmt_dep::BuildStmtDependencyGraph(op);
    const bool outer_tail = tail_position_;
    for (const StmtPtr& stmt : op->stmts_) {
      tail_position_ = outer_tail && &stmt == &op->stmts_.back();
      const auto found = graph.predecessors.find(stmt.get());
      VisitRegionStatement(stmt, found == graph.predecessors.end() ? nullptr : &found->second);
    }
    tail_position_ = outer_tail;
    region_ = parent;
  }

  size_t RepresentativeOf(const Stmt* statement) const {
    const auto found = representative_of_stmt_.find(statement);
    INTERNAL_CHECK(found != representative_of_stmt_.end())
        << "Internal error: DSA ordering node is missing for a visited statement";
    return found->second;
  }

  /// Give one statement an ordering node, wire the edges that place it in the
  /// happens-before order, and let its own body statements nest below it.
  void VisitRegionStatement(const StmtPtr& stmt, const std::unordered_set<const Stmt*>* predecessors) {
    const size_t node = facts_.order_.AddNode(region_);
    node_statement_.resize(node + 1, nullptr);
    node_statement_[node] = stmt.get();
    if (predecessors != nullptr) {
      for (const Stmt* predecessor : *predecessors) {
        const auto found = representative_of_stmt_.find(predecessor);
        if (found == representative_of_stmt_.end()) continue;
        facts_.order_.AddValueEdge(found->second, node);
      }
    }
    // Anything ordered before the enclosing statement is ordered before every
    // statement of its body.
    if (!compound_stack_.empty()) facts_.order_.AddValueEdge(compound_stack_.back().entry, node);

    node_stack_.push_back(node);
    compound_stack_.push_back({node, {}});
    VisitStmt(stmt);
    const CompoundFrame frame = std::move(compound_stack_.back());
    compound_stack_.pop_back();
    node_stack_.pop_back();

    // The exit node summarizes body dependencies for later users. A body
    // operation can be bypassed, so these edges only establish reachability.
    size_t representative = node;
    if (!frame.children.empty()) {
      facts_.order_.MarkCompound(node);
      representative = facts_.order_.AddNode(0);
      node_statement_.resize(representative + 1, nullptr);
      node_statement_[representative] = stmt.get();
      facts_.order_.AddValueEdge(node, representative);
      for (size_t child : frame.children) facts_.order_.AddValueEdge(child, representative);
    }
    representative_of_stmt_[stmt.get()] = representative;
    if (!compound_stack_.empty()) compound_stack_.back().children.push_back(representative);
  }

  void AddCompletionDependency(const AccessEndpoint& source, const AccessEndpoint& consumer,
                               CompletionProof proof) {
    if (source.node < consumer.node && source.preceding_early_exits == consumer.preceding_early_exits &&
        source.loop_stack == consumer.loop_stack &&
        std::includes(consumer.branch_path.begin(), consumer.branch_path.end(), source.branch_path.begin(),
                      source.branch_path.end())) {
      facts_.order_.AddCompletionEdge(source.node, consumer.node, proof);
    }
  }

  void RecordGmCompletion(const CallPtr& call, const VarPtr& result, PipeType pipe) {
    if (buffer_ir_selected_ || GetStatementCall(node_statement_[node_stack_.back()]).first != call) return;
    if (pipe == PipeType::MTE3 && IsOp(call, "tile.store") && call->args_.size() >= 3) {
      auto issue = MakeEndpoint(AccessKind::Read, std::nullopt);
      if (result) gm_store_versions_.insert_or_assign(result.get(), issue);
      if (const auto storage = GmStorageKey(call->args_[2])) {
        gm_store_storage_.insert_or_assign(storage, std::move(issue));
      }
    } else if (pipe == PipeType::MTE2 && IsOp(call, "tile.load") && !call->args_.empty()) {
      const auto version = gm_store_versions_.find(AsVarLike(call->args_[0]).get());
      const auto storage = gm_store_storage_.find(GmStorageKey(call->args_[0]));
      const AccessEndpoint* source = version != gm_store_versions_.end()  ? &version->second
                                     : storage != gm_store_storage_.end() ? &storage->second
                                                                          : nullptr;
      if (!source) return;
      const auto [store, stored] = GetStatementCall(source->statement);
      AddCompletionDependency(*source, MakeEndpoint(AccessKind::Write, std::nullopt),
                              ProveStoreReloadCompletion(store, stored, call, result));
    }
  }

  struct LocalWrite {
    AccessEndpoint endpoint;
    bool full_allocation;
  };

  void RecordLocalAlias(const VarPtr& alias, const VarPtr& source) {
    if (!SameAllocation(alias, source)) return;
    const auto writer = local_writes_.find(source.get());
    // A view of a partial writer could describe different bytes of the same
    // allocation. Only forward across metadata from a writer of the full root.
    if (writer != local_writes_.end() && writer->second.full_allocation) {
      local_writes_.emplace(alias.get(), writer->second);
    }
  }

  void RecordLocalCompletion(const Operand& operand, const AccessEndpoint& access, const CallPtr& call) {
    if (GetStatementCall(access.statement).first != call) return;
    const auto tile = As<TileType>(operand.value->GetType());
    if (!tile) return;
    const auto valid = GetValidShape(tile);
    if (valid.empty() || !std::all_of(valid.begin(), valid.end(), [](const ExprPtr& extent) {
          return transform_utils::EvalConstInt(extent).value_or(0) > 0;
        })) {
      return;
    }
    if (access.access_kind == AccessKind::Write) {
      if (access.operand_position == OperandPosition::Result) {
        const bool full = facts_.footprints_.GetAccessRange(operand.value, operand.interval).full_allocation;
        local_writes_.insert_or_assign(operand.value.get(), LocalWrite{access, full});
      }
      return;
    }
    // The incoming SSA tile to TSETVAL describes preserved lanes, which
    // the native scalar write does not read.
    if (IsOp(call, "tile.write")) return;
    if (const auto producer = local_writes_.find(operand.value.get()); producer != local_writes_.end()) {
      AddCompletionDependency(producer->second.endpoint, access, CompletionProof::LocalPayloadRaw);
    }
  }

  std::vector<VarPtr> ResolveCallResults(const VarPtr& result) const {
    if (!result) return {};
    if (!As<TupleType>(result->GetType())) return {result};
    const auto found = tuple_results_.find(result.get());
    if (found == tuple_results_.end()) return {};
    std::vector<VarPtr> results;
    results.reserve(found->second.size());
    for (const auto& [index, element] : found->second) {
      static_cast<void>(index);
      results.push_back(element);
    }
    return results;
  }

  void RecordDirectional(const Operand& operand, AccessEndpoint endpoint, const CallPtr& call,
                         std::optional<PipeType> pipe, const Occurrence& fact, bool metadata,
                         const std::optional<ReuseByteRows>& store_rows) {
    const auto& interval = plan_.intervals[operand.interval];
    if (facts_.exceeds_directional_control_depth_ || metadata || interval.memory_space != MemorySpace::Vec) {
      return;
    }
    auto& accesses = facts_.directional_accesses_[operand.interval];
    // Keep one extra entry to report overflow and disable the analysis for the root.
    if (accesses.size() > kDirectionalAccessLimit) return;
    const auto tile = As<TileType>(operand.value->GetType());
    const auto reference = GetDefinedMemRef(tile);
    endpoint.memory_space = MemorySpace::Vec;
    std::optional<ByteSpan> bytes;
    bool initial_only = false;
    if (reference->slot_count_ == 1 && !reference->slot_index_) {
      if (fact.whole_bytes) {
        bytes = fact.whole_bytes;
      } else if (store_rows) {
        // Fragments share an occurrence identity and count against the
        // existing analysis limit. An overflow invalidates the entire root.
        for (uint64_t i = 0; i < store_rows->rows && accesses.size() <= kDirectionalAccessLimit; ++i) {
          const uint64_t start = store_rows->offset + i * store_rows->pitch;
          accesses.push_back({endpoint, pipe, ByteSpan{start, start + store_rows->width}});
        }
        return;
      } else if (fact.directional_dma) {
        bytes = fact.directional_bytes;
      } else if (const auto lane = facts_.footprints_.ScalarLane(call, operand)) {
        if (IsOp(call, "tile.write") && endpoint.access_kind == AccessKind::Read) {
          // tsetval only accesses one physical lane. Its returned value still
          // imports the incoming contents of every other lane.
          initial_only = true;
          if (lane->begin > 0) accesses.push_back({endpoint, pipe, ByteSpan{0, lane->begin}, false, true});
          if (lane->end < interval.size) {
            bytes = ByteSpan{lane->end, interval.size};
          } else {
            return;
          }
        } else {
          bytes = lane;
        }
      }
    }
    const bool pure_write = bytes && endpoint.access_kind == AccessKind::Write && call &&
                            ((!call->args_.empty() && AsVarLike(call->args_[0]) != operand.value) ||
                             (IsOp(call, "tile.write") && operand.index == 0));
    accesses.push_back({std::move(endpoint), pipe, bytes, pure_write, initial_only, fact.overwrite});
  }

  void RecordVectorCall(const CallPtr& call, const VarPtr& result, const VectorOperandProof& proof,
                        const AccessRoute& route, const std::vector<Operand>& reads,
                        const std::vector<Operand>& writes) {
    const size_t node = node_stack_.back();
    // Compound headers can host multiple calls and resources. The augmented
    // ordering model can place only a single executable statement on V.
    const bool eligible = proof.whole_result && node_statement_[node]->GetKind() == ObjectKind::AssignStmt &&
                          route.resource == AccessResource::VectorCompute;
    std::map<size_t, std::vector<std::pair<AccessEndpoint, const Operand*>>> updates;
    std::unordered_set<size_t> unresolved;
    for (const auto* operands : {&reads, &writes}) {
      const bool write = operands == &writes;
      for (const auto& operand : *operands) {
        auto endpoint = MakeEndpoint(write ? AccessKind::Write : AccessKind::Read, route);
        const auto role = proof.ForOperand(operand, write);
        const auto fact =
            MakeOccurrence(operand, endpoint, call, result, "unclassified_access", PipeType::V, {}, role);
        endpoint.SetSite(fact.site);
        endpoint.record =
            RecordOperand(operand, endpoint, call, result, call->span_, call->op_->name_.c_str(),
                          "unclassified_access", route, PipeType::V, fact);
        if (!eligible) continue;
        if (!role.descriptor() && !role.whole()) {
          unresolved.insert(operand.interval);
          continue;
        }
        auto& update = updates[operand.interval];
        if (role.descriptor()) continue;
        endpoint.memory_space = MemorySpace::Vec;
        endpoint.byte_size = plan_.intervals[operand.interval].size;
        endpoint.range_known = endpoint.full_allocation = endpoint.exact_operand_role_access = true;
        update.emplace_back(std::move(endpoint), &operand);
      }
    }
    if (!eligible) return Poison(reads, writes);

    // Resolve a statement atomically per root. A descriptor adds no read,
    // but cannot mask an unproved payload aliasing the same allocation.
    for (size_t interval : unresolved) ++facts_.summaries_[interval].unsupported_accesses;
    for (auto& [interval, accesses] : updates) {
      if (unresolved.count(interval)) continue;
      auto& summary = facts_.summaries_[interval];
      summary.capabilities.IncludeLoweredAccess(route.resource);
      for (auto& [access, operand] : accesses) {
        RecordLocalCompletion(*operand, access, call);
        summary.accesses.push_back(std::move(access));
      }
      facts_.additional_nodes_.emplace(node, route.resource);
    }
  }

  void Poison(const std::vector<Operand>& reads, const std::vector<Operand>& writes,
              std::optional<size_t> unused_argument = std::nullopt) {
    std::unordered_set<size_t> touched;
    for (const auto* operands : {&reads, &writes}) {
      for (const auto& operand : *operands) {
        // Exclude only the descriptor. A payload alias of the same root
        // still invalidates its whole-allocation summary.
        if (unused_argument == operand.index && std::string_view(operand.position) == "argument") continue;
        touched.insert(operand.interval);
      }
    }
    for (size_t interval : touched) ++facts_.summaries_[interval].unsupported_accesses;
  }

  void RecordAccess(size_t interval, AccessEndpoint endpoint, const VarPtr& var) {
    const auto memory_space = GetMemorySpace(var);
    if (!memory_space) {
      ++facts_.summaries_[interval].unsupported_accesses;
      return;
    }
    const AccessRange range = facts_.footprints_.GetAccessRange(var, interval);
    endpoint.memory_space = *memory_space;
    endpoint.byte_offset = range.offset;
    endpoint.byte_size = range.size;
    endpoint.range_known = range.known;
    endpoint.full_allocation = range.full_allocation;
    // Only whole, unslotted L0 operands have a qualified byte extent.
    // The actual pipe, operand role and control path travel with the site.
    if (facts_.track_matrix_operands_ &&
        (*memory_space == MemorySpace::Left || *memory_space == MemorySpace::Right) &&
        !facts_.exceeds_directional_control_depth_ && range.full_allocation) {
      const auto tile = As<TileType>(var->GetType());
      const auto ref = GetDefinedMemRef(tile);
      const auto call = GetStatementCall(endpoint.statement).first;
      const auto pipe = call ? facts_.backend_.TryInferPipe(call) : std::nullopt;
      if (call && !ref->slot_index_ && ref->slot_count_ == 1 && !ref->is_pinned_ &&
          !call->HasAttr(kPipelineMembershipAttr) && !facts_.IsParameterInterval(interval) &&
          !plan_.declared_allocation_sizes.count(ref->base_.get()) &&
          utils::StaticPhysicalAllocationBytes(tile, *memory_space) == range.size &&
          ((endpoint.route.resource == AccessResource::MatrixCompute && pipe == PipeType::M) ||
           (endpoint.route.resource == AccessResource::L1ToL0 && pipe == PipeType::MTE1))) {
        endpoint.whole_matrix_operand = true;
        facts_.operations_.try_emplace(endpoint.node, endpoint);
      }
    }
    // A partial or symbolic access leaves the allocation-level completion
    // frontier incomplete: a different full-range access must not then promote
    // a whole-buffer penalty pair.
    if (!range.full_allocation) ++facts_.summaries_[interval].unsupported_accesses;
    facts_.summaries_[interval].accesses.push_back(std::move(endpoint));
  }

  AccessEndpoint MakeEndpoint(AccessKind kind, std::optional<AccessRoute> route) const {
    INTERNAL_CHECK(!node_stack_.empty()) << "Internal error: access statement has no ordering node";
    AccessEndpoint endpoint;
    endpoint.node = node_stack_.back();
    endpoint.statement = node_statement_[endpoint.node];
    endpoint.global_order = global_order_;
    if (route) endpoint.route = *route;
    endpoint.access_kind = kind;
    endpoint.branch_path = branch_path_;
    endpoint.preceding_early_exits = facts_.early_exit_count_;
    endpoint.loop_stack = loop_stack_;
    return endpoint;
  }

  bool IncludesRecordedAccess(size_t interval) const {
    return recorder_ &&
           (!recorder_->selected.empty() || plan_.intervals[interval].memory_space == MemorySpace::Vec) &&
           recorder_->Includes(interval, loop_stack_);
  }

  Occurrence MakeOccurrence(const Operand& operand, const AccessEndpoint& endpoint, const CallPtr& call,
                            const VarPtr& result, const char* reason, std::optional<PipeType> pipe,
                            ExplicitStoreAccess store = {},
                            std::optional<VectorOperandFact> vector_role = std::nullopt) {
    const auto position = std::string_view(operand.position) == "argument" ? OperandPosition::Argument
                          : std::string_view(operand.position) == "result" ? OperandPosition::Result
                                                                           : OperandPosition::Dependency;
    Occurrence fact{{endpoint.node, endpoint.global_order, position, operand.index, endpoint.access_kind},
                    operand.interval,
                    store,
                    vector_role,
                    std::nullopt,
                    std::nullopt,
                    false,
                    false,
                    false,
                    false};
    fact.metadata = std::string_view(reason) == "metadata_only";
    fact.supported = std::string_view(reason) == "classified";
    if (!IncludesRecordedAccess(operand.interval) &&
        (!facts_.use_directional_policy_ ||
         plan_.intervals[operand.interval].memory_space != MemorySpace::Vec)) {
      return fact;
    }
    const bool write = fact.site.phase == AccessKind::Write;
    fact.exact = operand.index == 0 && !write && fact.store.proved();
    // Whole-root evidence and directional windows have different contracts:
    // a pitched physical footprint must not become one contiguous span.
    if (!fact.metadata && (pipe == PipeType::V || IsOp(call, "tile.load") || IsOp(call, "tile.store"))) {
      const auto tile = As<TileType>(operand.value->GetType());
      fact.native = facts_.footprints_.QualifyAccess(call, tile, fact.site, pipe);
      // Index the payload site even when an independent workspace makes the
      // whole operation opaque. Never upgrade the root completion frontier.
      if (fact.native.dense_vector_read && facts_.use_directional_policy_ &&
          !facts_.exceeds_directional_control_depth_) {
        auto access = endpoint;
        access.SetSite(fact.site);
        if (recorder_ || !loop_stack_.empty()) {
          facts_.dense_vector_reads_.emplace(fact.site.expression, fact.site);
        }
        facts_.operations_.try_emplace(access.node, std::move(access));
      }
      if (!fact.exact && fact.supported) {
        fact.exact = facts_.footprints_.HasExactVectorFootprint(fact.native, operand.value, operand.interval,
                                                                /*allow_bf16=*/true);
      }
    }
    if (!fact.exact && fact.supported) {
      fact.exact = facts_.footprints_.HasExactVectorTransform(call, operand, result, fact, pipe);
    }
    if (fact.exact || (fact.vector_role && fact.vector_role->whole())) {
      fact.whole_bytes = ByteSpan{0, plan_.intervals[operand.interval].size};
    }
    if (facts_.use_directional_policy_ && pipe == PipeType::V && write && !fact.metadata &&
        GetStatementCall(endpoint.statement).first == call) {
      fact.overwrite = facts_.footprints_.DescribeVectorOverwrite(call, operand, result, fact);
    }
    const auto& interval = plan_.intervals[operand.interval];
    const auto accesses = facts_.directional_accesses_.find(operand.interval);
    const bool within_limit =
        accesses == facts_.directional_accesses_.end() || accesses->second.size() <= kDirectionalAccessLimit;
    if (!fact.whole_bytes && !facts_.exceeds_directional_control_depth_ && within_limit && !fact.metadata &&
        !(fact.vector_role && fact.vector_role->descriptor()) && interval.memory_space == MemorySpace::Vec) {
      const auto tile = As<TileType>(operand.value->GetType());
      const auto reference = GetDefinedMemRef(tile);
      if (reference->slot_count_ == 1 && !reference->slot_index_ && !buffer_ir_selected_ &&
          fact.native.ordinary_dma) {
        fact.directional_dma = true;
        fact.directional_bytes = facts_.footprints_.ContiguousSlice(operand.value, operand.interval);
      }
    }
    return fact;
  }

  void RecordAccumulatorAccess(const Operand& operand, const AccessEndpoint& endpoint, const CallPtr& call,
                               const VarPtr& result, std::optional<PipeType> pipe, const Occurrence& fact) {
    const auto& interval = plan_.intervals[operand.interval];
    if (!track_issue_dependencies_ || fact.metadata || interval.memory_space != MemorySpace::Acc ||
        interval.size == 0 || interval.size > facts_.backend_.GetMemSize(MemorySpace::Acc) ||
        facts_.parameter_intervals_.count(operand.interval)) {
      return;
    }
    auto& root = facts_.accumulator_accesses_[operand.interval];
    root.terminal_fix.reset();
    // A drain can be a FIFO export or several FIX views of one allocation.
    // Keep only fully materialized, statically bounded source descriptors.
    // Unknown accesses end the run even when a later read is well formed.
    const auto drain = fact.site.phase == AccessKind::Read && fact.site.operand == 0
                           ? facts_.footprints_.AccumulatorDrain(operand, call, pipe)
                           : std::nullopt;
    if (drain) {
      facts_.operations_.try_emplace(endpoint.node, endpoint);
      root.drains.emplace_back(fact.site, *drain);
    } else {
      root.drains.clear();
    }
    if (!root.first_payload) root.first_payload = fact.site;
    if (!fact.supported) {
      root.unsupported = true;
      return;
    }
    const auto& first = *root.first_payload;
    const auto& site = fact.site;
    // An accumulating MAD records the accumulator argument's read before
    // its write. The two phases of that one operand share an issue site.
    if (site.phase == AccessKind::Write && pipe == PipeType::M && site.statement == first.statement &&
        site.expression == first.expression && site.position == first.position &&
        site.operand == first.operand) {
      const auto mode = GetAccumulatorMode(call, operand.position, operand.index, true);
      if (mode) {
        if (const auto rows = facts_.footprints_.MadWriteBytes(operand, call, result)) {
          if (const auto bytes = rows->SingleSpan(interval.size)) {
            facts_.operations_.try_emplace(endpoint.node, endpoint);
            root.first_mad.emplace(AccumulatorAccess{call, result, endpoint, *bytes, *mode});
          }
        }
      }
    }
    if (site.phase != AccessKind::Read || pipe != PipeType::FIX || site.operand != 0 ||
        !IsOp(call, "tile.store")) {
      return;
    }
    auto fix = endpoint;
    fix.memory_space = MemorySpace::Acc;
    const auto footprint = facts_.footprints_.DescribePhysicalFootprint(
        operand, fix, call, As<TileType>(operand.value->GetType()), pipe, fact);
    const auto rows = footprint ? footprint->bounds.ExactRows(interval.size) : std::nullopt;
    if (const auto bytes = rows ? rows->SingleSpan(interval.size) : std::nullopt) {
      root.terminal_fix.emplace(AccumulatorAccess{call, result, std::move(fix), *bytes});
    }
  }

  size_t RecordOperand(const Operand& operand, AccessEndpoint endpoint, const CallPtr& call,
                       const VarPtr& result, const Span& span, const char* op, const char* reason,
                       std::optional<AccessRoute> route, std::optional<PipeType> pipe,
                       const Occurrence& fact) {
    endpoint.SetSite(fact.site);
    if (track_issue_dependencies_) RecordAccumulatorAccess(operand, endpoint, call, result, pipe, fact);
    const bool record_access = IncludesRecordedAccess(fact.interval);
    if (!record_access && (!facts_.use_directional_policy_ ||
                           plan_.intervals[fact.interval].memory_space != MemorySpace::Vec)) {
      return kNoAccessRecord;
    }
    // Keep the logical operand and its allocation, but do not let an unused
    // descriptor displace the true last payload access in the directional index.
    const bool metadata = fact.metadata || fact.native.unused_scratch;
    const bool supported = fact.supported;
    const bool write = fact.site.phase == AccessKind::Write;
    const bool proved_store = fact.site.operand == 0 && !write && fact.store.proved();
    const bool exact = fact.exact;
    const auto& vector_fact = fact.vector_role;
    const bool descriptor = vector_fact && vector_fact->descriptor();
    const bool full_vector_role = vector_fact && vector_fact->whole();
    const auto allocation_bytes = plan_.intervals[fact.interval].size;
    const auto& store_access = fact.store;
    const auto tile = As<TileType>(operand.value->GetType());
    endpoint.memory_space = plan_.intervals[fact.interval].memory_space;
    std::optional<OperandFootprint> footprint;
    if (record_access && fact.native.unused_scratch) {
      const ReuseByteRows empty{};
      footprint = OperandFootprint{{empty, empty, empty}, "proved_unused_row_scratch"};
    }
    const bool needs_rows = fact.directional_dma && !fact.directional_bytes && !write;
    if (!metadata && !descriptor && (record_access || needs_rows)) {
      footprint = facts_.footprints_.DescribePhysicalFootprint(operand, endpoint, call, tile, pipe, fact);
    }
    const auto rows = needs_rows && footprint ? footprint->bounds.ExactRows(allocation_bytes) : std::nullopt;
    const auto store_rows = rows ? rows->CoalesceAdjacent(allocation_bytes) : std::nullopt;
    if (!record_access) {
      RecordDirectional(operand, std::move(endpoint), call, pipe, fact, metadata || descriptor, store_rows);
      return kNoAccessRecord;
    }

    const auto range = facts_.footprints_.GetAccessRange(operand.value, operand.interval);
    endpoint.byte_offset = range.offset;
    endpoint.byte_size = range.size;
    endpoint.range_known = range.known;
    endpoint.full_allocation = range.full_allocation;
    const auto record_index = recorder_->accesses.size();
    endpoint.record = record_index;
    ReuseOperandAccess record(operand.interval, endpoint.node, span);
    record.op = op;
    record.position = operand.position;
    const Site site = endpoint.GetSite();
    record.index = site.operand;
    record.expression = site.expression;
    record.phase = write ? "write" : "read";
    record.view = operand.value->name_hint_;
    record.base = GetDefinedMemRef(tile)->base_->name_hint_;
    record.effect = metadata ? "metadata" : supported ? (write ? "write" : "read") : "unknown";
    record.legacy_reason = supported && !range.full_allocation ? "partial_or_symbolic_access" : reason;
    record.issue_pipe = pipe ? PipeTypeToString(*pipe) : metadata ? "none" : "unknown";
    record.resource = route ? ResourceName(route->resource) : metadata ? "none" : "unknown";
    record.dtype = DataTypeToString(tile->dtype_);
    record.shape = ShapeEvidence(tile->shape_);
    record.valid_shape = ShapeEvidence(GetValidShape(tile));
    record.row_pitch_bytes = facts_.footprints_.Views().Get(operand.value).row_bytes;
    record.memref_byte_size = GetDefinedMemRef(tile)->size_;
    if (range.known) record.memref_byte_offset = range.offset;
    if (std::string_view(reason) == "unclassified_access" && call && IsOp(call, "tile.store") &&
        call->args_.size() == 4 && operand.index == 0 && !write) {
      if (const auto partition = As<MakeTuple>(call->args_[3])) {
        record.partition_shape = ShapeEvidence(partition->elements_);
      }
      record.store_proof = ExplicitStoreStatusName(store_access.status);
      if (proved_store) {
        facts_.summaries_[operand.interval].accesses.back().record = record_index;
        record.effect = "read";
      }
    }

    record.footprint = metadata ? "none" : exact ? "exact" : supported ? "upper_bound" : "unknown";
    if (exact || supported) {
      record.byte_offset = 0;
      record.byte_size = proved_store ? store_access.byte_size : allocation_bytes;
    }
    record.first_write_coverage = !write || metadata ? "not_applicable" : exact ? "proved" : "unknown";
    if (!write && operand.index == 0 && IsOp(call, "pld.tile.remote_store")) {
      record.local_source_completion = "unknown_remote_release";
    }
    const auto accumulator_mode = GetAccumulatorMode(call, operand.position, operand.index, write);
    if (accumulator_mode) {
      record.accumulator_mode = AccumulatorModeName(*accumulator_mode);
    }
    RecordDirectional(operand, endpoint, call, pipe, fact, metadata || descriptor, store_rows);
    if (!metadata && !descriptor) {
      // Additional recorder proofs never feed production directional accesses.
      if (const auto special =
              facts_.footprints_.DescribeSpecialOperandFootprint(call, operand, result, pipe)) {
        footprint = special;
      }
      if (supported &&
          facts_.footprints_.HasDenseAbsFootprint(call, operand, result, endpoint.access_kind, pipe)) {
        const auto shape = GetStaticRectangle(tile->shape_);
        const auto pitch = facts_.footprints_.Views().Get(operand.value).row_bytes;
        if (shape && pitch) {
          const ReuseByteRows bytes{0, static_cast<uint64_t>((*shape)[0]), static_cast<uint64_t>(*pitch),
                                    static_cast<uint64_t>(*pitch)};
          footprint = OperandFootprint{{bytes, bytes, bytes}, "proved_dense_abs"};
        }
      }
      if (write && accumulator_mode && pipe == PipeType::M) {
        if (const auto bytes = facts_.footprints_.MadWriteBytes(operand, call, result)) {
          footprint = OperandFootprint{{std::nullopt, bytes, bytes}, "proved_boxed_mad_write"};
          if (*accumulator_mode == AccumulatorMode::Initialize && bytes->width == allocation_bytes) {
            record.first_write_coverage = "proved";
          }
        }
      }
      if (recorder_->loop && pipe && IsOp(call, "tile.write") &&
          std::string_view(operand.position) == "argument") {
        const auto lane = facts_.footprints_.ScalarLane(call, operand);
        const auto reference = GetDefinedMemRef(tile);
        if (lane && reference->slot_count_ == 1 && !reference->slot_index_) {
          // TSETVAL writes one lane. The incoming SSA value supplies all
          // other lanes of the result without a physical read at this op.
          const auto bytes =
              write ? ReuseByteRows{lane->begin, 1, 0, lane->end - lane->begin} : ReuseByteRows{};
          footprint = OperandFootprint{{bytes, bytes, bytes}, "proved_scalar_lane"};
        }
      }
    }
    if (vector_fact) {
      const bool bounded = vector_fact->coverage == PayloadCoverage::Bounded;
      record.operand_role = descriptor                                       ? "shape_descriptor"
                            : vector_fact->role == VectorOperandRole::Result ? "result"
                                                                             : "payload";
      record.effect = descriptor ? "metadata" : write ? "write" : "read";
      if (descriptor) {
        record.issue_pipe = "none";
        record.resource = "none";
        record.footprint = "none";
      } else {
        record.footprint = full_vector_role ? "exact" : bounded ? "upper_bound" : "unknown";
        if (full_vector_role || bounded) {
          record.byte_offset = 0;
          record.byte_size = allocation_bytes;
        }
      }
      record.first_write_coverage = write ? (full_vector_role ? "proved" : "unknown") : "not_applicable";
    }
    for (const auto& branch : endpoint.branch_path) {
      record.branches.emplace_back(branch.id, branch.alternative);
    }
    record.loops = endpoint.loop_stack;
    if (footprint) record.physical_footprint = footprint->Describe();
    recorder_->operations.push_back({call, result, std::move(endpoint), accumulator_mode,
                                     footprint ? footprint->proof : OperandProof::None});
    recorder_->accesses.push_back(std::move(record));
    return record_index;
  }

  size_t RecordOperand(const Operand& operand, AccessEndpoint endpoint, const CallPtr& call,
                       const VarPtr& result, const Span& span, const char* op, const char* reason,
                       std::optional<AccessRoute> route, std::optional<PipeType> pipe,
                       ExplicitStoreAccess store = {}) {
    const auto fact = MakeOccurrence(operand, endpoint, call, result, reason, pipe, store);
    return RecordOperand(operand, std::move(endpoint), call, result, span, op, reason, route, pipe, fact);
  }

  void RecordMatIssueEffect(const Var* destination) {
    if (facts_.track_matrix_operands_ && !facts_.exceeds_directional_control_depth_ &&
        facts_.mat_issue_effects_.size() <= kMatDiscoveryLimit && !node_stack_.empty()) {
      facts_.mat_issue_effects_.emplace_back(MakeEndpoint(AccessKind::Write, std::nullopt), destination);
    }
  }

  void RecordGmWrite(const Var* storage, bool include_production = true, const Var* destination = nullptr) {
    RecordMatIssueEffect(destination);
    if ((!facts_.use_directional_policy_ && !facts_.track_matrix_operands_) ||
        facts_.exceeds_directional_control_depth_) {
      return;
    }
    if (facts_.track_matrix_operands_) {
      facts_.mat_gm_write_orders_.push_back(global_order_);
      if (storage) facts_.mat_gm_written_roots_.insert(storage);
    }
    if (TracksMatExplanation() && !node_stack_.empty() &&
        recorder_->mat_gm_writes.size() <= kDirectionalAccessLimit) {
      recorder_->mat_gm_writes.push_back(MakeEndpoint(AccessKind::Write, std::nullopt));
    }
    if (!include_production || !facts_.use_directional_policy_) return;
    for (auto id : loop_stack_) {
      auto& writes = facts_.loops_.at(id).gm_writes;
      if (writes.size() <= kDirectionalAccessLimit) writes.emplace_back(storage, branch_path_);
    }
  }

  // The statement inventory prices top-level calls only. A nested call
  // has no independent site, so retain an unknown effect on its path.
  void VisitExpr_(const CallPtr&) override { RecordGmWrite(nullptr); }
  void VisitExpr_(const SubmitPtr&) override { RecordGmWrite(nullptr); }

  void RecordValue(const ExprPtr& value, const VarPtr& result) {
    // A tile packed into a tuple may later cross a region or function
    // boundary through the tuple SSA value rather than as a direct use.
    if (As<MakeTuple>(value)) RecordEscapingTiles(value);
    if (const auto submit = As<Submit>(value)) {
      RecordGmWrite(nullptr);
      RecordSubmit(submit);
      return;
    }
    const auto call = As<Call>(value);
    if (facts_.track_matrix_operands_ && call) {
      const auto* entry = LookupOpEntry(call->op_);
      if (!entry || entry->GetCrossCoreRole()) RecordGmWrite(nullptr, false);
      if (!entry) {
        for (const auto& operand : call->args_) {
          if (const auto* root = GmStorageKey(operand)) facts_.mat_gm_written_roots_.insert(root);
        }
      }
    }
    if ((!loop_stack_.empty() && facts_.use_directional_policy_) || facts_.track_matrix_operands_) {
      if (call) {
        for (const auto& operand : call->args_) VisitExpr(operand);
      } else {
        VisitExpr(value);
      }
    }
    RecordCall(call, result);
  }

  /// A task launch is not modelled by the structural catalog. Its arguments
  /// and TaskId dependencies are real uses, so every allocation it touches is
  /// left unsupported rather than silently unconstrained.
  void RecordSubmit(const SubmitPtr& submit) {
    // An opaque launch may mutate an indirect local pointer that does not map
    // to an operand interval. Do not certify stability across the launch.
    if (track_issue_dependencies_ && facts_.issue_writes_.size() <= kIssueWriteLimit) {
      facts_.issue_writes_.emplace_back(node_stack_.back(), kNoAccessRecord);
    }
    std::unordered_set<size_t> touched;
    const auto note = [&](const std::vector<ExprPtr>& operands, const char* position) {
      for (size_t index = 0; index < operands.size(); ++index) {
        const auto var = AsVarLike(operands[index]);
        const auto interval = facts_.footprints_.FindInterval(var);
        if (!interval) continue;
        touched.insert(*interval);
        if (facts_.track_matrix_operands_ && plan_.intervals[*interval].memory_space == MemorySpace::Mat) {
          facts_.mat_refill_transfers_[*interval].incomplete = true;
        }
        if (auto* details = RecordedMatTransfer(*interval)) details->incomplete = true;
        if (work_) ++work_->access_occurrences;
        if (TracksAccessFacts()) {
          RecordOperand({*interval, var, position, index}, MakeEndpoint(AccessKind::Read, std::nullopt),
                        nullptr, nullptr, submit->span_, submit->op_->name_.c_str(), "opaque_submit",
                        std::nullopt, std::nullopt);
        }
      }
    };
    note(submit->args_, "argument");
    note(submit->deps_, "dependency");
    for (size_t interval : touched) {
      if (track_issue_dependencies_ && facts_.issue_writes_.size() <= kIssueWriteLimit) {
        facts_.issue_writes_.emplace_back(node_stack_.back(), interval);
      }
      ++facts_.summaries_[interval].unsupported_accesses;
    }
  }

  std::optional<ByteSpan> WholeMatBytes(const Operand& operand) {
    const auto tile = As<TileType>(operand.value->GetType());
    const auto root_size = plan_.intervals[operand.interval].size;
    if (!tile || !tile->memref_ || tile->dtype_.GetBit() < 8 || tile->dtype_.GetBit() % 8 ||
        tile->dtype_.IsPackedFp4()) {
      return {};
    }
    const auto shape = GetStaticRectangle(tile->shape_);
    const auto ref = GetDefinedMemRef(tile);
    const auto layout = tile_view_semantics::GetEffectiveTileView(*tile);
    if (!shape || (*shape)[0] <= 0 || (*shape)[1] <= 0 || !FootprintAnalysis::IsFullyValidTile(tile) ||
        ref->slot_index_ || ref->slot_count_ != 1 || ref->is_pinned_ || ref->size_ != root_size ||
        ConstantValue(ref->byte_offset_) != 0 ||
        (layout.start_offset && ConstantValue(layout.start_offset) != 0) || layout.pad != PadValue::null ||
        layout.compact != CompactMode::null || !layout.stride.empty() ||
        utils::StaticPhysicalAllocationBytes(tile, MemorySpace::Mat) != root_size ||
        facts_.footprints_.Views().IsWindow(operand.value) ||
        !facts_.footprints_.Views().AllowsStaticValidity(ref->base_.get(), *shape, false)) {
      return {};
    }
    // At PTO-ISA 01439aa71 TLOAD_IMPL and the MAT-to-Left/Right paths in
    // TMOV_TILE_IMPL and TEXTRACT_TILE_IMPL transfer the full physical
    // rectangle for these signatures. A packed lane or padding needs its
    // own proof before equating the logical rectangle with the allocation.
    const auto rows = static_cast<uint64_t>((*shape)[0]);
    const auto columns = static_cast<uint64_t>((*shape)[1]);
    const auto elements = root_size / tile->dtype_.GetByte();
    if (root_size % tile->dtype_.GetByte() || elements % rows || elements / rows != columns) return {};
    return ByteSpan{0, root_size};
  }

  std::optional<ByteSpan> MatReadBytes(const CallPtr& call, const Operand& read, const Operand& write) {
    const auto source = As<TileType>(read.value->GetType());
    const auto result = As<TileType>(write.value->GetType());
    if (read.index != 0 || !source || !result || source->dtype_ != result->dtype_ ||
        !FootprintAnalysis::IsFullyValidTile(result) ||
        GetStaticRectangle(source->shape_) != GetStaticRectangle(result->shape_)) {
      return {};
    }
    const bool whole_move = IsOp(call, "tile.move") && call->args_.size() == 1;
    const bool whole_extract = IsOp(call, "tile.extract") && call->args_.size() == 4 &&
                               ConstantValue(call->args_[1]) == 0 && ConstantValue(call->args_[2]) == 0;
    return whole_move || whole_extract ? WholeMatBytes(read) : std::nullopt;
  }

  // The lexical last use is terminal only if every additional loop runs.
  // Evaluate the physical slice at its last visit without sampling any
  // parameter, worker id, or loop-carried scalar.
  std::optional<ReuseByteRows> TerminalMatRead(const AccessEndpoint& load, const AccessEndpoint& use,
                                               const CallPtr& call, const Operand& read,
                                               const Operand& write) {
    if (load.branch_path != use.branch_path) return std::nullopt;
    LoopBindings indices;
    ExecutionChoice choice;
    choice.allow_checked_addition = true;
    choice.allow_checked_multiplication = true;
    size_t budget = kGuardExpressionLimit;
    if (!BindLoopSuffix(facts_, load.loop_stack, use.loop_stack, LoopBoundary::Last, choice, indices, budget))
      return std::nullopt;
    std::optional<StaticRectangle> origin;
    if (IsOp(call, "tile.extract") && call->args_.size() == 4) {
      const auto row = EvaluateGuard(call->args_[1], choice, facts_, budget);
      const auto col = EvaluateGuard(call->args_[2], choice, facts_, budget);
      if (row && col) origin = StaticRectangle{*row, *col};
    }
    return facts_.footprints_.MatReadFootprint(call, read, origin, write);
  }

  void RecordMatRefillTransfer(const CallPtr& call, const std::vector<Operand>& reads,
                               const std::vector<Operand>& writes, std::optional<PipeType> pipe,
                               std::optional<AccessRoute> route) {
    auto& transfers = facts_.mat_refill_transfers_;
    for (const auto& write : writes) {
      const auto& allocation = plan_.intervals[write.interval];
      if (allocation.memory_space != MemorySpace::Mat) continue;
      auto& transfer = transfers[write.interval];
      filling_mat_ = true;
      transfer.fill_epoch = mat_epoch_;
      if (transfer.load || pipe != PipeType::MTE2 || !IsOp(call, "tile.load")) {
        transfer.payload.reset();
        transfer.incomplete = true;
        continue;
      }
      auto load = MakeEndpoint(AccessKind::Write, std::nullopt);
      load.operand_position = OperandPosition::Result;
      load.operand_index = write.index;
      facts_.operations_.try_emplace(load.node, load);
      transfer.load = load.GetSite();
      const auto tile = As<TileType>(write.value->GetType());
      const auto ref = GetDefinedMemRef(tile);
      if (write.value != allocation.variable || !ref || ref->is_pinned_ ||
          plan_.declared_allocation_sizes.count(ref->base_.get())) {
        transfer.incomplete = true;
        continue;
      }
      transfer.partial = !FootprintAnalysis::IsFullyValidTile(tile);
      transfer.payload = facts_.footprints_.MatLoadPayload(call, write, blocked_nz_);
    }
    for (const auto& read : reads) {
      if (plan_.intervals[read.interval].memory_space != MemorySpace::Mat) continue;
      auto& transfer = transfers[read.interval];
      if (std::exchange(filling_mat_, false)) ++mat_epoch_;
      transfer.read_epoch = mat_epoch_;
      if (!transfer.load || !route || route->resource != AccessResource::L1ToL0 || writes.size() != 1) {
        transfer.incomplete = true;
        continue;
      }
      const auto space = plan_.intervals[writes.front().interval].memory_space;
      if ((space != MemorySpace::Left && space != MemorySpace::Right) ||
          (transfer.side && transfer.side != space)) {
        transfer.payload.reset();
        transfer.incomplete = true;
        continue;
      }
      auto use = MakeEndpoint(AccessKind::Read, route);
      use.operand_index = read.index;
      facts_.operations_.try_emplace(use.node, use);
      const auto* load = facts_.OperationAt(*transfer.load);
      if (!load) {
        transfer.incomplete = true;
        continue;
      }
      transfer.side = space;
      transfer.read = use.GetSite();
      transfer.read_bytes = TerminalMatRead(*load, use, call, read, writes.front());
      transfer.incomplete |= !transfer.read_bytes.has_value();
    }
  }

  void RecordMatTransfer(const CallPtr& call, const std::vector<Operand>& reads,
                         const std::vector<Operand>& writes) {
    if (!facts_.track_matrix_operands_ || facts_.exceeds_directional_control_depth_ || call->args_.empty())
      return;
    const auto pipe = facts_.backend_.TryInferPipe(call);
    const auto route = !writes.empty() && pipe == PipeType::MTE1
                           ? ClassifyOperationRoute(call, {writes.front().value})
                           : std::nullopt;
    RecordMatRefillTransfer(call, reads, writes, pipe, route);
    auto& transfers = facts_.staged_transfers_;
    for (const auto& write : writes) {
      const auto& allocation = plan_.intervals[write.interval];
      if (allocation.memory_space != MemorySpace::Mat) continue;
      // Refuse ambiguous definitions, including writes through an alias.
      if (auto it = transfers.find(write.interval); it != transfers.end()) {
        it->second.source = nullptr;
        continue;
      }
      if (!IsOp(call, "tile.load") || write.value != allocation.variable || pipe != PipeType::MTE2) continue;
      const auto tile = As<TileType>(write.value->GetType());
      const auto ref = GetDefinedMemRef(tile);
      if (!FootprintAnalysis::IsFullyValidTile(tile) || ref->slot_index_ || ref->slot_count_ != 1 ||
          ref->is_pinned_ || plan_.declared_allocation_sizes.count(ref->base_.get()) ||
          utils::StaticPhysicalAllocationBytes(tile, MemorySpace::Mat) != allocation.size)
        continue;
      auto tags = ParsePipelineMembership(call->GetAttr<std::string>(kPipelineMembershipAttr, ""));
      const auto source = AsVarLike(call->args_.front());
      if (!source) continue;
      auto load = MakeEndpoint(AccessKind::Write, std::nullopt);
      facts_.operations_.try_emplace(load.node, load);
      transfers.emplace(write.interval,
                        StagedTransfer{source.get(), load.GetSite(), std::nullopt, std::move(tags)});
      if (recorder_ && recorder_->selected.count(write.interval)) {
        recorder_->mat_transfers[write.interval].load_bytes = WholeMatBytes(write);
      }
    }
    if (transfers.empty() || reads.empty()) return;
    const bool to_l0 = route && route->resource == AccessResource::L1ToL0;
    if (!to_l0 && (!recorder_ || recorder_->mat_transfers.empty())) return;
    for (const auto& read : reads) {
      auto it = transfers.find(read.interval);
      if (it == transfers.end()) continue;
      auto* details = RecordedMatTransfer(read.interval);
      if (!to_l0) {
        if (details) details->incomplete = true;
        continue;
      }
      const auto destination = writes.front().interval;
      const auto space = plan_.intervals[destination].memory_space;
      if (writes.size() != 1 || (space != MemorySpace::Left && space != MemorySpace::Right)) {
        it->second.source = nullptr;
        continue;
      }
      auto use = MakeEndpoint(AccessKind::Read, route);
      facts_.operations_.try_emplace(use.node, use);
      auto& transfer = it->second;
      if (details) {
        auto& inventory = *details;
        if (inventory.reads.size() >= kDirectionalAccessLimit) {
          inventory.incomplete = true;
        } else {
          auto site = use.GetSite();
          site.operand = read.index;
          inventory.reads.push_back({site, destination, MatReadBytes(call, read, writes.front())});
        }
      }
      if (!transfer.read) {
        transfer.read = use.GetSite();
        transfer.first_consumer = destination;
      }
      transfer.last_read = use.GetSite();
      transfer.last_consumer = destination;
    }
  }

  void RecordCall(const CallPtr& call, const VarPtr& result) {
    if (!call || !call->op_) return;
    if (facts_.use_directional_policy_ && !facts_.exceeds_directional_control_depth_ &&
        IsOp(call, "tile.set_validshape") && call->args_.size() == 3) {
      const auto target = AsVarLike(call->args_[0]);
      if (const auto interval = facts_.footprints_.FindInterval(target)) {
        auto& updates = facts_.descriptor_updates_[*interval];
        if (updates.size() <= kDirectionalAccessLimit) {
          updates.push_back({MakeEndpoint(AccessKind::Write, std::nullopt), target,
                             GetStaticRectangle({call->args_[1], call->args_[2]})});
        }
      }
    }
    if (facts_.use_directional_policy_ && !facts_.exceeds_directional_control_depth_ &&
        (IsOp(call, "tile.load") || IsOp(call, "tile.store") || IsOp(call, "tile.full"))) {
      facts_.operations_.try_emplace(node_stack_.back(), MakeEndpoint(AccessKind::Read, std::nullopt));
    }
    // The loop proofs use sequential execution. Mark the outermost
    // loop when any descendant operation belongs to a software pipeline.
    if (TracksAccessFacts() && !loop_stack_.empty() && call->HasAttr(kPipelineMembershipAttr)) {
      facts_.loops_.at(loop_stack_.front()).has_pipeline_membership = true;
    }
    if (facts_.track_matrix_operands_ && IsManualSync(call)) RecordMatIssueEffect(nullptr);
    if (!buffer_ir_selected_ && IsAllPipeBarrier(call)) {
      // Forward sampling also checks Vec loop exits. A fence after the
      // last read must block that witness even in a Vec-only function.
      facts_.all_pipe_fence_orders_.push_back(global_order_);
      // Keep loop membership even when the bounded fence index overflows.
      // The control-depth limit bounds the work for each barrier.
      if (!facts_.exceeds_directional_control_depth_) {
        for (auto id : loop_stack_) facts_.loops_.at(id).has_all_pipe_fence = true;
      }
      // Only fences whose execution depends on a path or visit need masks.
      // Keep one overflow sentinel for that bounded index.
      if (loop_stack_.empty() && branch_path_.empty() && !call->HasAttr(kPipelineMembershipAttr)) {
        facts_.unconditional_fences_.push_back(node_stack_.back());
      } else if (!facts_.exceeds_directional_control_depth_ &&
                 facts_.scoped_fences_.size() <= kDirectionalAccessLimit) {
        facts_.scoped_fences_.push_back(MakeEndpoint(AccessKind::Read, std::nullopt));
      }
    } else if (TracksAccessFacts() && IsManualSync(call)) {
      facts_.manual_sync_.push_back(global_order_);
    }

    const std::vector<VarPtr> results = ResolveCallResults(result);
    const bool whole_assemble = FootprintAnalysis::IsProvablyWholeAssemble(call, results);
    std::vector<Operand> reads;
    std::vector<Operand> writes;
    std::vector<VarPtr> write_arguments;
    for (size_t argument_index = 0; argument_index < call->args_.size(); ++argument_index) {
      const VarPtr var = AsVarLike(call->args_[argument_index]);
      if ((facts_.use_directional_policy_ || facts_.track_matrix_operands_) &&
          !facts_.exceeds_directional_control_depth_ && var && AsTensorTypeLike(var->GetType()) &&
          ((IsOp(call, "tile.store") && argument_index == 2) ||
           ArgEffectWrites(GetArgumentEffect(call, argument_index)))) {
        RecordGmWrite(GmStorageKey(var), true, var.get());
      }
      const auto interval = facts_.footprints_.FindInterval(var);
      if (!interval) continue;
      const ArgEffect effect = GetArgumentEffect(call, argument_index);
      // A whole-window assemble overwrites its target, so the target's old
      // contents are not an input access.
      if (ArgEffectReads(effect) && !(whole_assemble && argument_index == 0)) {
        reads.push_back({*interval, var, "argument", argument_index});
      }
      if (ArgEffectWrites(effect)) {
        writes.push_back({*interval, var, "argument", argument_index});
        write_arguments.push_back(var);
      }
    }
    // Resolve each tuple projection once. Repeated aliases retain the first
    // projection, matching the previous diagnostic lookup without a scan per result.
    std::unordered_map<const Var*, size_t> result_indices;
    if (result && As<TupleType>(result->GetType())) {
      const auto found = tuple_results_.find(result.get());
      if (found != tuple_results_.end()) {
        for (const auto& [index, value] : found->second) {
          result_indices.emplace(value.get(), static_cast<size_t>(index));
        }
      }
    }
    for (const VarPtr& output : results) {
      if (ResultWriteIsRepresentedByArgument(output, write_arguments)) continue;
      if (const auto interval = facts_.footprints_.FindInterval(output)) {
        const size_t result_index = output == result ? 0 : result_indices.at(output.get());
        writes.push_back({*interval, output, "result", result_index});
      }
    }
    if (track_index_dependencies_ && IsOp(call, "tile.read") && result && call->args_.size() == 2 &&
        !reads.empty() && reads.front().index == 0 &&
        facts_.index_read_sites_.size() <= kIndexReadSiteLimit) {
      auto endpoint = MakeEndpoint(AccessKind::Read, std::nullopt);
      endpoint.operand_position = OperandPosition::Argument;
      endpoint.operand_index = 0;
      facts_.index_read_sites_.push_back({reads.front().interval, call, result, std::move(endpoint)});
    }
    if (track_issue_dependencies_ &&
        std::any_of(call->args_.begin(), call->args_.end(),
                    [](const ExprPtr& argument) { return argument && As<PtrType>(argument->GetType()); }) &&
        facts_.issue_writes_.size() <= kIssueWriteLimit) {
      // Pointer-based effects cannot be matched to a root by operand identity.
      facts_.issue_writes_.emplace_back(node_stack_.back(), kNoAccessRecord);
    }
    if (reads.empty() && writes.empty()) return;
    if (work_) work_->access_occurrences += reads.size() + writes.size();

    const ExecutionMemoryAccessEvidence evidence = FootprintAnalysis::ResolveAccessEvidence(call, results);
    // A transpose view changes the descriptor without refilling MAT.
    if (facts_.track_matrix_operands_ && evidence != ExecutionMemoryAccessEvidence::NoAccess &&
        !IsOp(call, "tile.transpose_view")) {
      RecordMatTransfer(call, reads, writes);
    }
    if (track_issue_dependencies_ && evidence != ExecutionMemoryAccessEvidence::NoAccess) {
      // MAD issue dependencies include Left/Right and their producers.
      // Unknown operations may write any allocation they touch.
      const auto note = [&](const std::vector<Operand>& operands) {
        for (const auto& operand : operands) {
          if (facts_.issue_writes_.size() <= kIssueWriteLimit) {
            facts_.issue_writes_.emplace_back(node_stack_.back(), operand.interval);
          }
        }
      };
      note(writes);
      // TEXTRACT has a read-only source and a separately written result.
      // Count the result above even when a hand-written IR aliases it to the
      // source; if its storage is unresolved, keep the unknown-input fallback.
      const bool extract_with_known_result =
          IsOp(call, "tile.extract") && results.size() == 1 &&
          facts_.footprints_.FindInterval(results.front()) &&
          std::any_of(writes.begin(), writes.end(),
                      [&](const Operand& operand) { return operand.value == results.front(); });
      if (evidence == ExecutionMemoryAccessEvidence::Unknown && !extract_with_known_result) note(reads);
    }
    std::optional<Occurrence> store_fact;
    std::optional<size_t> unused_argument;
    const auto record = [&](const char* reason, std::optional<AccessRoute> route = std::nullopt,
                            std::optional<PipeType> pipe = std::nullopt,
                            ExplicitStoreAccess store_access = {}) {
      if (!TracksAccessFacts()) return;
      for (const auto* operands : {&reads, &writes}) {
        const auto kind = operands == &reads ? AccessKind::Read : AccessKind::Write;
        for (const auto& operand : *operands) {
          auto endpoint = MakeEndpoint(kind, route);
          if (store_fact && kind == AccessKind::Read && operand.index == 0) {
            RecordOperand(operand, std::move(endpoint), call, result, call->span_, call->op_->name_.c_str(),
                          reason, route, pipe, *store_fact);
          } else {
            const auto fact = MakeOccurrence(operand, endpoint, call, result, reason, pipe, store_access);
            if (fact.native.unused_scratch) unused_argument = operand.index;
            RecordOperand(operand, std::move(endpoint), call, result, call->span_, call->op_->name_.c_str(),
                          reason, route, pipe, fact);
          }
        }
      }
    };
    if (evidence == ExecutionMemoryAccessEvidence::NoAccess) {
      record("metadata_only");
      if (result && !call->args_.empty() &&
          (IsOp(call, "tile.slice") || IsOp(call, "tile.reshape") || IsOp(call, "tile.reinterpret_view") ||
           IsOp(call, "tile.set_validshape"))) {
        RecordLocalAlias(result, AsVarLike(call->args_[0]));
      }
      return;
    }
    // TEXTRACT reads a subregion of L1, but defines an independent L0
    // result. Preserve the unknown source footprint while admitting the
    // destination to the same completion frontier as a whole tile move.
    // The exact-only flag prevents this local proof enabling legacy edges.
    if (facts_.track_matrix_operands_ && evidence == ExecutionMemoryAccessEvidence::Unknown &&
        IsOp(call, "tile.extract") && result && writes.size() == 1 && writes.front().value == result &&
        GetStatementCall(node_statement_[node_stack_.back()]).first == call &&
        facts_.backend_.TryInferPipe(call) == PipeType::MTE1) {
      const auto route = ClassifyOperationRoute(call, results);
      const auto& output = writes.front();
      const auto& interval = plan_.intervals[output.interval];
      if (route && route->resource == AccessResource::L1ToL0 &&
          (interval.memory_space == MemorySpace::Left || interval.memory_space == MemorySpace::Right)) {
        auto access = MakeEndpoint(AccessKind::Write, route);
        const auto fact = MakeOccurrence(output, access, call, result, "classified", PipeType::MTE1);
        access.SetSite(fact.site);
        access.record = RecordOperand(output, access, call, result, call->span_, call->op_->name_.c_str(),
                                      "classified", route, PipeType::MTE1, fact);
        facts_.summaries_[output.interval].capabilities.IncludeLoweredAccess(route->resource);
        facts_.additional_nodes_.emplace(access.node, route->resource);
        RecordLocalCompletion(output, access, call);
        RecordAccess(output.interval, std::move(access), result);
        writes.clear();
        record("unclassified_access", route, PipeType::MTE1);
        return Poison(reads, writes);
      }
    }
    if (evidence == ExecutionMemoryAccessEvidence::Unknown) {
      const bool explicit_store =
          IsOp(call, "tile.store") && call->args_.size() == 4 && !reads.empty() && reads.front().index == 0;
      const bool vector_form = IsOp(call, "tile.col_expand") || IsOp(call, "tile.gather_mask");
      if (explicit_store || TracksAccessFacts() || vector_form) {
        const auto route = ClassifyOperationRoute(call, results);
        const auto pipe = facts_.backend_.TryInferPipe(call);
        ExplicitStoreAccess proof;
        if (explicit_store) {
          const auto& source = reads.front();
          proof = facts_.footprints_.DescribeExplicitStore(call, source, pipe);
          const auto statement_kind = node_statement_[node_stack_.back()]->GetKind();
          const bool eligible =
              reads.size() == 1 && writes.empty() && route && pipe == PipeType::MTE3 &&
              route->resource == AccessResource::OutboundDma &&
              (statement_kind == ObjectKind::AssignStmt || statement_kind == ObjectKind::EvalStmt);
          if (proof.proved() && !eligible) proof = {ExplicitStoreStatus::UnsupportedStoreRoute};
          AccessEndpoint endpoint = MakeEndpoint(AccessKind::Read, route);
          store_fact = MakeOccurrence(source, endpoint, call, result, "unclassified_access", pipe, proof);
          if (eligible && store_fact->store.proved()) {
            endpoint.SetSite(store_fact->site);
            endpoint.memory_space = MemorySpace::Vec;
            endpoint.byte_size = store_fact->store.byte_size;
            endpoint.range_known = endpoint.full_allocation = endpoint.proved_explicit_store = true;
            facts_.additional_nodes_.emplace(endpoint.node, route->resource);
            RecordLocalCompletion(source, endpoint, call);
            RecordGmCompletion(call, result, *pipe);
            auto& summary = facts_.summaries_[store_fact->interval];
            summary.capabilities.IncludeLoweredAccess(route->resource);
            summary.accesses.push_back(std::move(endpoint));
          }
        }
        const auto vector_proof =
            vector_form ? facts_.footprints_.ProveVectorOperandRoles(call, result, pipe) : std::nullopt;
        if (vector_proof && route) {
          return RecordVectorCall(call, result, *vector_proof, *route, reads, writes);
        }
        record("unclassified_access", route, pipe, proof);
        if (store_fact && store_fact->store.proved()) return;
      }
      Poison(reads, writes, unused_argument);
      return;
    }

    const std::optional<AccessRoute> route = ClassifyOperationRoute(call, results);
    if (!route.has_value()) {
      if (TracksAccessFacts()) record("unknown_resource", route, facts_.backend_.TryInferPipe(call));
      Poison(reads, writes);
      return;
    }
    // The route names the abstract engine class; the backend decides whether
    // the selected SoC can actually perform this operation's transfer. An
    // operation it cannot classify stays unsupported.
    const auto pipe = facts_.backend_.TryInferPipe(call);
    if (!pipe) {
      record("unknown_pipe", route);
      Poison(reads, writes);
      return;
    }

    INTERNAL_CHECK(!node_stack_.empty()) << "Internal error: access statement has no ordering node";
    const size_t node = node_stack_.back();
    const size_t resource = ResourceIndex(route->resource);
    if (!facts_.order_.PlaceOnChain(node, resource, next_resource_index_[resource])) {
      // One statement carrying two different resources would break the
      // single-chain model, so its allocations stay unsupported.
      record("multiple_resources", route, pipe);
      Poison(reads, writes);
      return;
    }
    RecordGmCompletion(call, result, *pipe);
    if (facts_.order_.ChainIndexOf(node) == next_resource_index_[resource]) {
      auto& last = last_node_on_resource_[resource];
      if (last.has_value()) facts_.order_.AddValueEdge(*last, node);
      last = node;
      ++next_resource_index_[resource];
    }

    for (const auto* operands : {&reads, &writes}) {
      const auto kind = operands == &reads ? AccessKind::Read : AccessKind::Write;
      const AccessEndpoint endpoint = MakeEndpoint(kind, route);
      for (const auto& operand : *operands) {
        auto access = endpoint;
        const auto fact = MakeOccurrence(operand, access, call, result, "classified", pipe);
        access.SetSite(fact.site);
        RecordLocalCompletion(operand, access, call);
        access.record = RecordOperand(operand, access, call, result, call->span_, call->op_->name_.c_str(),
                                      "classified", route, pipe, fact);
        RecordAccess(operand.interval, std::move(access), operand.value);
      }
    }
  }

  AccessAnalysis& facts_;
  const AllocationPlan& plan_;
  const TupleResultElements& tuple_results_;
  AccessRecorder* recorder_;
  ReuseRecognitionWork* work_;
  bool track_issue_dependencies_ = false;
  bool track_index_dependencies_ = false;
  bool buffer_ir_selected_;
  bool blocked_nz_;
  size_t mat_epoch_ = 0;
  bool filling_mat_ = true;

  /// Node a later dependant observes in place of a statement: its own node,
  /// or its exit node when it has a body.
  std::unordered_map<const Stmt*, size_t> representative_of_stmt_;
  std::vector<const Stmt*> node_statement_;
  std::unordered_map<const Var*, LocalWrite> local_writes_;
  std::unordered_map<const Var*, AccessEndpoint> gm_store_versions_;
  std::unordered_map<const Var*, AccessEndpoint> gm_store_storage_;
  std::vector<size_t> node_stack_;
  std::vector<CompoundFrame> compound_stack_;
  std::array<std::optional<size_t>, kResourceCount> last_node_on_resource_;
  std::array<size_t, kResourceCount> next_resource_index_{};
  std::vector<BranchChoice> branch_path_;
  std::vector<size_t> loop_stack_;
  size_t global_order_ = 0;
  size_t next_control_id_ = 0;
  bool tail_position_ = true;
  size_t region_ = 1;
  size_t next_region_ = 1;
};

AccessAnalysis::AccessAnalysis(const FunctionPtr& function, const AllocationPlan& plan,
                               const backend::Backend& backend, AccessRecorder* recorder,
                               ReuseRecognitionWork* work, CallerGmDisjointness* caller)
    : footprints_(plan, backend, function->body_, function->GetAttr<bool>(kAttrBufferIrSelected, false)),
      backend_(backend),
      use_directional_policy_(
          !function->GetAttr<bool>(kAttrBufferIrSelected, false) &&
          backend.GetExtension<backend::AscendTargetSpec>() &&
          std::any_of(plan.intervals.begin(), plan.intervals.end(),
                      [](const auto& interval) { return interval.memory_space == MemorySpace::Vec; })),
      use_accumulator_policy_(UsesAccumulatorPolicy(function, plan, backend)),
      summaries_(plan.intervals.size()) {
  const auto* target = backend.GetExtension<backend::AscendTargetSpec>();
  // Operand handoffs need guard and completion facts even in a function
  // with only one Acc allocation. The physical transfer contract is A2/A3.
  track_matrix_operands_ =
      target && target->toolchain.pto_target_arch == "a2a3" &&
      !function->GetAttr<bool>(kAttrBufferIrSelected, false) &&
      std::any_of(plan.intervals.begin(), plan.intervals.end(), [](const auto& interval) {
        return interval.memory_space == MemorySpace::Left || interval.memory_space == MemorySpace::Right;
      });
  if (track_matrix_operands_) {
    for (size_t i = 0; i < function->params_.size(); ++i) {
      if (function->param_directions_[i] == ParamDirection::In &&
          As<TensorType>(function->params_[i]->GetType())) {
        read_only_tensor_parameters_.emplace(function->params_[i].get(), GmStorageKey(function->params_[i]));
      }
    }
    structural_block_count_ = backend_.GetCoreCount(CoreType::CUBE);
  } else if (use_directional_policy_) {
    structural_block_count_ = backend_.GetCoreCount(CoreType::VECTOR);
  }
  AccessInputCollector inputs;
  inputs.VisitStmt(function->body_);
  Builder builder(*this, plan, inputs, recorder, function->GetAttr<bool>(kAttrBufferIrSelected, false),
                  function->GetAttr<bool>(tensor_view_semantics::kNzBlockedAttr, false), function->params_,
                  work);
  builder.Collect(function->body_);
  if (caller && use_directional_policy_ && has_repeating_loop_) RefineDistributedVisits(function, *caller);
  BuildExecutionMasks(work);
}

bool AccessAnalysis::IsWholeVectorRead(const AllocationPlan& plan, size_t prior, const AccessEndpoint& read,
                                       bool workspace) const {
  if (read.access_kind != AccessKind::Read || read.operand_position != OperandPosition::Argument ||
      TileEscapes(prior))
    return false;
  const auto [begin, end] = DenseVectorReads(read.global_order);
  if (!workspace && std::none_of(begin, end, [&](const auto& entry) {
        return entry.second.statement == read.node && entry.second.operand == read.operand_index;
      }))
    return false;
  const auto [op, result] = GetStatementCall(read.statement);
  if (!op || !result || read.operand_index >= op->args_.size() || IntervalOf(result) == prior) return false;
  const auto source = AsVarLike(op->args_[read.operand_index]);
  if (!source || IntervalOf(source) != prior ||
      !IsWholeDenseVecView(source, plan.intervals[prior].size, Footprints().Views()) ||
      !HasWholeValidityAt(source, read) ||
      std::count_if(op->args_.begin(), op->args_.end(), [&](const auto& arg) {
        const auto v = AsVarLike(arg);
        return v && IntervalOf(v) == prior;
      }) != 1)
    return false;
  return true;
}

const std::vector<DirectionalAccess>& AccessAnalysis::DirectionalAccesses(size_t interval) const {
  static const std::vector<DirectionalAccess> empty;
  const auto found = directional_accesses_.find(interval);
  return found == directional_accesses_.end() ? empty : found->second;
}

bool AccessAnalysis::IsLoopInvariantValue(const Var* var, const CountedLoop& loop) const {
  const auto definition = definition_nodes_.find(var);
  return IsParameter(var) || (definition != definition_nodes_.end() && definition->second.node < loop.node);
}

bool AccessAnalysis::IsLoopInduction(const Var* var, const AccessEndpoint& endpoint) const {
  return std::any_of(endpoint.loop_stack.begin(), endpoint.loop_stack.end(), [&](size_t id) {
    const auto found = loops_.find(id);
    return found != loops_.end() && found->second.statement &&
           found->second.statement->kind_ == ForKind::Sequential && found->second.trip_count &&
           found->second.statement->loop_var_.get() == var;
  });
}

bool AccessAnalysis::HasSyncBetween(size_t earlier, size_t later) const {
  const auto it = std::upper_bound(manual_sync_.begin(), manual_sync_.end(), earlier);
  return it != manual_sync_.end() && *it < later;
}

size_t AccessAnalysis::CompletionRegion(size_t node) const {
  return std::lower_bound(unconditional_fences_.begin(), unconditional_fences_.end(), node) -
         unconditional_fences_.begin();
}

bool AccessAnalysis::HasUnconditionalFenceBetween(size_t earlier_node, size_t later_node) const {
  const auto it = std::upper_bound(unconditional_fences_.begin(), unconditional_fences_.end(), earlier_node);
  return it != unconditional_fences_.end() && *it < later_node;
}

bool AccessAnalysis::HasAllPipeFenceBetween(size_t earlier, size_t later) const {
  const auto it = std::upper_bound(all_pipe_fence_orders_.begin(), all_pipe_fence_orders_.end(), earlier);
  return it != all_pipe_fence_orders_.end() && *it < later;
}

bool AccessAnalysis::HasMatGmWriteBetween(size_t earlier, size_t later) const {
  const auto it = std::upper_bound(mat_gm_write_orders_.begin(), mat_gm_write_orders_.end(), earlier);
  return it != mat_gm_write_orders_.end() && *it < later;
}

std::optional<Site> AccessAnalysis::AssignmentSite(const Var* result, AccessKind phase) const {
  const auto it = definition_nodes_.find(result);
  if (it == definition_nodes_.end()) return std::nullopt;
  const auto& definition = it->second;
  return Site{definition.node, definition.expression,
              phase == AccessKind::Read ? OperandPosition::Argument : OperandPosition::Result, 0, phase};
}

std::optional<size_t> AccessAnalysis::DefinitionOrder(const Var* var) const {
  const auto found = definition_nodes_.find(var);
  return found == definition_nodes_.end() ? std::nullopt : std::optional{found->second.expression};
}

std::optional<size_t> AccessAnalysis::DefinitionNode(const Var* var) const {
  const auto found = definition_nodes_.find(var);
  return found == definition_nodes_.end() ? std::nullopt : std::optional{found->second.node};
}

std::optional<bool> AccessAnalysis::MayWriteBetween(size_t interval, std::optional<size_t> begin, size_t end,
                                                    size_t& budget, std::optional<size_t>& blocking_node,
                                                    std::optional<size_t>& blocking_interval) const {
  for (const auto& entry : issue_writes_) {
    if (budget == 0) return std::nullopt;
    --budget;
    if ((!begin || entry.first > *begin) && entry.first < end &&
        (entry.second == interval || entry.second == kNoAccessRecord)) {
      blocking_node = entry.first;
      if (entry.second != kNoAccessRecord) blocking_interval = entry.second;
      return true;
    }
  }
  return false;
}

bool AccessAnalysis::IsConditionalDefinition(const Var* var, const AccessEndpoint& issue) const {
  const auto found = definition_scopes_.find(var);
  if (found == definition_scopes_.end()) return false;
  const auto& [branches, loops] = found->second;
  if (!branches.empty() || loops.size() > issue.loop_stack.size() ||
      !std::equal(loops.begin(), loops.end(), issue.loop_stack.begin())) {
    return true;
  }
  for (size_t id : loops) {
    const auto loop = loops_.find(id);
    if (loop == loops_.end() || !loop->second.statement ||
        loop->second.statement->kind_ != ForKind::Sequential || !loop->second.trip_count ||
        *loop->second.trip_count == 0) {
      return true;
    }
  }
  return false;
}

bool AccessAnalysis::DefinitionCoversPath(const Var* var, const AccessEndpoint& issue) const {
  const auto found = definition_scopes_.find(var);
  if (found == definition_scopes_.end()) return definition_nodes_.count(var) != 0;
  const auto& [branches, loops] = found->second;
  return loops.size() <= issue.loop_stack.size() &&
         std::equal(loops.begin(), loops.end(), issue.loop_stack.begin()) &&
         std::includes(issue.branch_path.begin(), issue.branch_path.end(), branches.begin(), branches.end());
}

const char* AccessAnalysis::DirectionalPolicyBlocker() const {
  if (!use_directional_policy_) return "unsupported_lowering";
  if (execution_budget_exhausted_) return "execution_budget_exhausted";
  if (exceeds_directional_control_depth_) return "control_depth_limit";
  if (HasUnmodelledSync()) return "unmodelled_sync";
  if (HasEarlyExit()) return "unknown_early_exit";
  if (scoped_fences_.size() > kDirectionalAccessLimit) return "fence_analysis_limit";
  return nullptr;
}

bool AccessAnalysis::OperandsPredateStore(const CallPtr& call, const AccessEndpoint& store,
                                          const AccessEndpoint& writer,
                                          std::optional<size_t> excluded_interval) const {
  const auto scalar_predates = [&](const auto& self, const ExprPtr& value, size_t& budget) -> bool {
    if (!value || budget == 0) return false;
    --budget;
    if (As<ConstInt>(value) || As<ConstFloat>(value) || As<ConstBool>(value)) return true;
    if (const auto variable = AsVarLike(value)) {
      const auto node = DefinitionNode(variable.get());
      return scalar_parameters_.count(variable.get()) || (node && *node < store.node);
    }
    if (const auto binary = std::dynamic_pointer_cast<const BinaryExpr>(value)) {
      return self(self, binary->left_, budget) && self(self, binary->right_, budget);
    }
    if (const auto unary = std::dynamic_pointer_cast<const UnaryExpr>(value)) {
      return self(self, unary->operand_, budget);
    }
    return false;
  };
  const auto controls_predate = [&](const AccessEndpoint& endpoint) {
    return std::all_of(endpoint.branch_path.begin(), endpoint.branch_path.end(), [&](const auto& branch) {
      if (std::find(store.branch_path.begin(), store.branch_path.end(), branch) != store.branch_path.end()) {
        return true;
      }
      size_t budget = kGuardExpressionLimit;
      return scalar_predates(scalar_predates, guards_.at(branch.id), budget);
    });
  };
  if (!controls_predate(writer)) return false;
  for (const auto& value : call->args_) {
    if (As<ConstInt>(value) || As<ConstFloat>(value)) continue;
    const auto variable = AsVarLike(value);
    if (!variable) return false;
    if (scalar_parameters_.count(variable.get())) continue;
    const auto definition = definition_nodes_.find(variable.get());
    // Lexical SSA definitions precede their dominating uses. A definition
    // before the store cannot consume its GM result or data read after it.
    if (definition == definition_nodes_.end() || definition->second.node >= store.node) return false;
    if (As<ScalarType>(variable->GetType())) continue;
    const auto interval = footprints_.FindInterval(variable);
    if (!interval || interval == excluded_interval) return false;
    const auto& accesses = DirectionalAccesses(*interval);
    if (accesses.empty() || accesses.size() > kDirectionalAccessLimit) return false;
    // A destination-passing operation can overwrite an earlier SSA value.
    // Examine every input root, including writes through its other aliases.
    if (std::any_of(accesses.begin(), accesses.end(), [&](const auto& access) {
          return store.node < access.endpoint.node && access.endpoint.node < writer.node &&
                 (!access.bytes || access.endpoint.access_kind == AccessKind::Write) &&
                 ControlPathsCompatible(access.endpoint.branch_path, writer.branch_path, std::nullopt);
        })) {
      return false;
    }
    const auto descriptor_updates = descriptor_updates_.find(*interval);
    if (descriptor_updates == descriptor_updates_.end()) continue;
    if (descriptor_updates->second.size() > kDirectionalAccessLimit) return false;
    for (const auto& update : descriptor_updates->second) {
      const auto& endpoint = update.endpoint;
      if (endpoint.node <= store.node || endpoint.node >= writer.node ||
          !ControlPathsCompatible(endpoint.branch_path, store.branch_path, std::nullopt) ||
          !ControlPathsCompatible(endpoint.branch_path, writer.branch_path, std::nullopt)) {
        continue;
      }
      // A literal restoration proves the final extent but still follows
      // preceding updates of that handle. Check their dimensions and guards
      // for dependence on the pending store.
      const auto relabel = GetStatementCall(endpoint.statement).first;
      size_t budget = kGuardExpressionLimit;
      if (!relabel || relabel->args_.size() != 3 || endpoint.loop_stack != writer.loop_stack ||
          !controls_predate(endpoint) || !scalar_predates(scalar_predates, relabel->args_[1], budget) ||
          !scalar_predates(scalar_predates, relabel->args_[2], budget)) {
        return false;
      }
    }
  }
  return true;
}

bool AccessAnalysis::HasWholeValidityAt(const VarPtr& value, const AccessEndpoint& site,
                                        bool declares_descriptor) const {
  const auto tile = As<TileType>(value->GetType());
  const auto full = GetStaticRectangle(tile->shape_);
  if (!full || (*full)[0] <= 0 || (*full)[1] <= 0 || !FootprintAnalysis::IsFullyValidTile(tile)) {
    return false;
  }
  const auto interval = IntervalOf(value);
  if (!interval) return false;
  const auto found = descriptor_updates_.find(*interval);
  if (found == descriptor_updates_.end()) return true;
  const auto& updates = found->second;
  if (updates.size() > kDirectionalAccessLimit) return false;

  // Only SSA aliases and set_validshape results are known to share a native
  // descriptor. Other views may share bytes without sharing validity state.
  const auto handle = [&](VarPtr current) -> VarPtr {
    for (size_t depth = 0; depth < kDirectionalAccessLimit; ++depth) {
      const auto definition = DefinitionOf(current);
      auto input = AsVarLike(definition);
      if (const auto relabel = As<Call>(definition); IsOp(relabel, "tile.set_validshape")) {
        input = AsVarLike(relabel->args_[0]);
      }
      if (!input || !SameAllocation(current, input)) return current;
      current = input;
    }
    return nullptr;
  };
  const auto native_handle = handle(value);
  if (!native_handle) return false;
  const auto can_reach_on_backedge = [&](const AccessEndpoint& update) {
    // A fresh allocation declaration initializes the native descriptor on
    // each visit even when its physical address is reused.
    if (declares_descriptor) return false;
    for (size_t depth = 0; depth < std::min(update.loop_stack.size(), site.loop_stack.size()); ++depth) {
      if (update.loop_stack[depth] != site.loop_stack[depth]) break;
      const auto count = loops_.at(site.loop_stack[depth]).trip_count;
      if ((!count || *count > 1) && ControlPathsCompatible(update.branch_path, site.branch_path, depth + 1)) {
        return true;
      }
    }
    return false;
  };
  bool backedge = false;
  for (auto it = updates.rbegin(); it != updates.rend(); ++it) {
    const auto& update = it->endpoint;
    const bool restores = it->valid == full && handle(it->handle) == native_handle;
    if (update.node >= site.node ||
        !ControlPathsCompatible(update.branch_path, site.branch_path, std::nullopt)) {
      // Branches that are incompatible on this visit may run on different
      // visits. A later update can reach through the same backedge.
      backedge |= !restores && can_reach_on_backedge(update);
      continue;
    }
    if (!restores) return false;
    // This restoration kills all earlier conflicting definitions only if it
    // executes on every path reaching the access, on that same visit.
    if (CoversControlPath(update, site)) return true;
  }
  return !backedge;
}

bool AccessAnalysis::IsExactOperandRoleEndpoint(const AccessEndpoint& access, size_t interval) const {
  if (access.exact_operand_role_access) return true;
  const auto [call, result] = GetStatementCall(access.statement);
  if (!call) return false;
  const auto value =
      access.access_kind == AccessKind::Read && IsOp(call, "tile.store") && !call->args_.empty()
          ? AsVarLike(call->args_[0])
          : result;
  if (footprints_.FindInterval(value) != interval) return false;
  const auto rule = footprints_.QualifyAccess(call, As<TileType>(value->GetType()), access.GetSite(),
                                              backend_.TryInferPipe(call));
  return footprints_.HasExactVectorFootprint(rule, value, interval);
}

bool AccessAnalysis::IsProvedWholeLoad(const AccessEndpoint& access, uint64_t bytes) const {
  if (access.access_kind != AccessKind::Write || access.route.resource != AccessResource::InboundDma) {
    return false;
  }
  const auto [call, result] = GetStatementCall(access.statement);
  if (!result || !IsOp(call, "tile.load")) return false;
  const auto rule = footprints_.QualifyAccess(call, As<TileType>(result->GetType()), access.GetSite(),
                                              backend_.TryInferPipe(call));
  return rule.ordinary_dma && IsWholeDenseVecView(result, bytes, footprints_.Views()) &&
         footprints_.HasBlockAlignedRows(result);
}

const char* AccessAnalysis::SharedGmBlocker(const AccessEndpoint& store, const AccessEndpoint& load) const {
  const auto [store_call, store_result] = GetStatementCall(store.statement);
  const auto load_call = GetStatementCall(load.statement).first;
  if (!store_call || store_call->args_.size() != 4 || !load_call || load_call->args_.size() < 3) {
    return "unknown_gm_binding";
  }
  const auto source = AsVarLike(load_call->args_[0]);
  if (store_result && source == store_result) return "placement_independent_store_reload";
  const auto destination = AsVarLike(store_call->args_[2]);
  if (!source || !destination) return "unknown_gm_binding";

  // SSA names of a GM tensor can change without changing its storage. A
  // shared base can impose a wait for every local placement even when the
  // matching GM byte window has yet to be proved.
  const auto source_type = AsTensorTypeLike(source->GetType());
  const auto dest_type = AsTensorTypeLike(destination->GetType());
  if (!source_type || !dest_type) return "unknown_gm_binding";
  if (source_type->memref_ && dest_type->memref_ &&
      (*source_type->memref_)->base_ == (*dest_type->memref_)->base_) {
    return "shared_gm_storage";
  }
  const Var* source_root = footprints_.GmRoot(source);
  return source_root && source_root == footprints_.GmRoot(destination) ? "shared_gm_storage" : nullptr;
}

}  // namespace pypto::ir::dsa_adapter::reuse_access
