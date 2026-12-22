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

#include "src/ir/transforms/auto_layout/materialize.h"

#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/type_inference.h"
#include "src/ir/transforms/auto_layout/bind.h"

namespace pypto::ir::auto_layout {
namespace {

using backend::layout::Lowering;

bool HasLayout(const TypePtr& type, const Representation& layout) {
  const auto tile = As<TileType>(type);
  if (!tile || tile->memory_space_ != layout.space) return false;
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  return view.blayout == layout.block && view.slayout == layout.scatter && view.fractal == layout.fractal &&
         view.pad == layout.pad && view.compact == layout.compact && layout.pitch_bytes == 0;
}

struct PipeEvidence {
  cross_core_pipe::CrossCorePipeMetadata metadata;
  bool known = true;
  bool cube_work = false;
};

bool RecordPipeSite(const LayoutSite& site, PipeEvidence& evidence) {
  if (As<SplitAivScopeStmt>(site.statement) || As<InlineStmt>(site.statement) ||
      site.boundary == Boundary::Submit || site.opaque_execution) {
    return false;
  }
  const auto call = As<Call>(site.invocation);
  if (!call) return true;
  if (As<GlobalVar>(call->op_) || op_predicates::IsTPush(call) || op_predicates::IsTPop(call) ||
      op_predicates::IsTFree(call) || op_predicates::IsGmFifoEntryOp(call) ||
      cross_core_pipe::IsNativePeerSetup(call) || cross_core_pipe::IsBufferPeerOperation(call) ||
      IsOp(call, "tile.aiv_shard") || IsOp(call, "tile.aic_gather")) {
    return false;
  }
  const auto direction = core_affinity::ClassifyMoveDirection(call);
  if (direction == core_affinity::CVDirection::NONE) {
    const auto affinity = core_affinity::ClassifyCallAffinity(call);
    evidence.cube_work |=
        affinity == core_affinity::CoreAffinity::CUBE || affinity == core_affinity::CoreAffinity::MIXED;
    return true;
  }
  // A plain unsplit move supplies the actual payload dimensions on both
  // sides. Mixed expansion may change its layout or add a post-move, but
  // its push and receive retain those dimensions and dtype.
  const auto assignment = As<AssignStmt>(site.statement);
  if (!assignment || call->args_.size() != 1 || call->GetKwarg<int>("split", 0) != 0 ||
      call->GetKwarg<int>("lane_stride", 0) != 0) {
    return false;
  }
  const auto input = As<TileType>(call->args_.front()->GetType());
  const auto output = As<TileType>(assignment->var_->GetType());
  if (!input || !output || input->dtype_ != output->dtype_ ||
      !ValidExtentsEqual(input->shape_, output->shape_)) {
    return false;
  }
  const bool c2v = direction == core_affinity::CVDirection::CUBE_TO_VECTOR;
  if (c2v && !cross_core_pipe::IsFullFlatAccToVec(*input, *output)) return false;
  const auto bytes = cross_core_pipe::TryGetTileSlotSizeBytes(input);
  if (!bytes || *bytes <= 0) return false;
  cross_core_pipe::RecordObservedSlotSize(c2v ? evidence.metadata.c2v : evidence.metadata.v2c, *bytes);
  return true;
}

// The selection remains immutable. The mutator builds a private replacement
// and publishes it only after every selected insertion and substitution binds.
class Materializer final : public IRMutator {
 public:
  Materializer(const LayoutInstance& instance, const SelectedPlan& plan, const backend::Backend& backend)
      : instance_(instance),
        graph_(instance.Analysis()),
        plan_(plan),
        backend_(backend),
        copy_vars_(plan.copies.size()),
        copy_uses_(graph_.sites.size()),
        writes_(plan.storage.size(), nullptr) {}

  std::optional<ProgramPtr> Run() {
    if (!Index()) return std::nullopt;
    if (changed_functions_.empty()) return graph_.program;
    auto program = VisitProgram(graph_.program);
    if (!valid_ || !operations_.empty() || !copies_at_.empty()) return std::nullopt;
    if (helpers_.empty()) return program;
    auto result = MutableCopy(program);
    for (const auto& helper : helpers_) {
      result->functions_.emplace(std::make_shared<GlobalVar>(helper->name_), helper);
    }
    return result;
  }

 private:
  static bool CopyOwner(const PlanEvent& event, const Conversion& expected) {
    const auto* owner = event.owner ? std::get_if<Conversion>(&*event.owner) : nullptr;
    return owner && owner->value == expected.value && owner->source == expected.source &&
           owner->target == expected.target;
  }

  bool Index() {
    if (!graph_.program || !instance_.Baseline() || plan_.error != SolveError::None ||
        plan_.choices.size() != instance_.Sites().size() ||
        plan_.tensor_backings.size() != graph_.tensors.size()) {
      return false;
    }
    for (const auto& event : plan_.events) {
      if (!event.write) continue;
      if (*event.write >= writes_.size() || event.anchor >= graph_.sites.size()) return false;
      // A new destination must be defined by its own recipe's last event.
      writes_[*event.write] = &event;
    }
    std::vector<std::unordered_map<size_t, const PlanRead*>> reads(graph_.sites.size());
    for (const auto& read : plan_.reads) {
      if (read.use.site >= reads.size() || read.event >= plan_.events.size() ||
          read.backing >= plan_.storage.size() ||
          !reads[read.use.site].emplace(read.use.occurrence, &read).second) {
        return false;
      }
    }
    for (OpId op = 0; op < plan_.choices.size(); ++op) {
      const auto& binding = instance_.Sites()[op];
      if (plan_.choices[op] >= binding.choices.size()) return false;
      if (plan_.choices[op] == (*instance_.Baseline())[op]) continue;
      const auto assign = As<AssignStmt>(graph_.sites[binding.site].statement);
      if (!assign || !operations_.emplace(assign.get(), op).second) return false;
      changed_functions_.insert(graph_.regions[graph_.sites[binding.site].region].function.get());
      if (binding.preserves_captured_receipt && !CheckCapturedReceipt(op, reads)) return false;
    }
    std::unordered_set<size_t> seen_copies;
    for (size_t i = 0; i < plan_.copies.size(); ++i) {
      const auto& copy = plan_.copies[i];
      if (copy.binding >= instance_.Copies().size() || copy.backing >= writes_.size() || copy.users.empty() ||
          !seen_copies.insert(copy.binding).second) {
        return false;
      }
      const auto& binding = instance_.Copies()[copy.binding];
      const auto anchor = binding.placement.after;
      const auto& site = graph_.sites[anchor];
      if (!As<AssignStmt>(site.statement) || graph_.tensors[binding.conversion.value].defined_at != anchor ||
          !writes_[copy.backing] || writes_[copy.backing]->anchor != anchor ||
          !CopyOwner(*writes_[copy.backing], binding.conversion)) {
        return false;
      }
      const auto source = plan_.tensor_backings[binding.conversion.value];
      const auto& pack = *writes_[copy.backing];
      if (!source || pack.reads.size() != 1 || pack.reads.front() != *source || copy.backing == *source) {
        return false;
      }
      copies_at_[site.statement.get()].push_back(i);
      for (const auto use : copy.users) {
        if (use.site >= graph_.sites.size() || use.occurrence >= graph_.sites[use.site].uses.size()) {
          return false;
        }
        const auto& reader = graph_.sites[use.site];
        const auto& occurrence = reader.uses[use.occurrence];
        const auto assign = As<AssignStmt>(reader.statement);
        const auto read = reads[use.site].find(use.occurrence);
        if (!assign || !operations_.count(assign.get()) || occurrence.kind != UseKind::Argument ||
            occurrence.tensor != binding.conversion.value || read == reads[use.site].end() ||
            read->second->backing != copy.backing ||
            graph_.CheckPlacement(binding.conversion.value, anchor, use) != PlacementFailure::None ||
            !copy_uses_[use.site].emplace(use.occurrence, i).second) {
          return false;
        }
      }
    }
    return true;
  }

  bool CheckCapturedReceipt(OpId op,
                            const std::vector<std::unordered_map<size_t, const PlanRead*>>& reads) const {
    const auto& binding = instance_.Sites()[op];
    const auto& operation = instance_.Numeric().operations[op];
    const auto& selected = binding.choices[plan_.choices[op]].recipe;
    const auto& ordinary = binding.choices[(*instance_.Baseline())[op]].recipe;
    const auto backing = plan_.tensor_backings[operation.output];
    if (operation.choices[plan_.choices[op]].output_layout != 0 ||
        !SameOriginalMatReceipt(ordinary, selected) || !backing || *backing >= plan_.storage.size() ||
        !plan_.storage[*backing].IsBorrowedMatReceipt()) {
      return false;
    }
    const auto& users = graph_.tensors[operation.output].users;
    return std::all_of(users.begin(), users.end(), [&](UseId user) {
      const auto read = reads[user.site].find(user.occurrence);
      if (read == reads[user.site].end() || read->second->backing != *backing || !graph_.IsFixed(user.site)) {
        return false;
      }
      const auto anchor = plan_.events[read->second->event].anchor;
      return anchor == user.site || anchor == graph_.regions[graph_.sites[user.site].region].enclosing_site;
    });
  }

  FunctionPtr VisitFunction(const FunctionPtr& function) override {
    if (!changed_functions_.count(function.get())) return function;
    var_remap_.clear();
    rebuilt_vars_.clear();
    next_local_ = 0;
    local_names_.clear();
    var_collectors::VarDefUseCollector collector;
    collector.VisitStmt(function->body_);
    for (const auto* var : collector.var_defs) local_names_.insert(var->name_hint_);
    for (const auto& param : function->params_) local_names_.insert(param->name_hint_);
    auto rebuilt = IRMutator::VisitFunction(function);
    // The base normalization may unwrap a singleton. Preserve the
    // function's original statement container when it used a sequence.
    if (As<SeqStmts>(function->body_) && !As<SeqStmts>(rebuilt->body_)) {
      auto wrapped = MutableCopy(rebuilt);
      wrapped->body_ = EnsureFlatSeqStmts(rebuilt->body_);
      return wrapped;
    }
    return rebuilt;
  }

  std::string FreshLocal(const std::string& prefix) {
    std::string name;
    do {
      name = prefix + std::to_string(next_local_++);
    } while (!local_names_.insert(name).second);
    return name;
  }

  std::string FreshHelper() {
    std::string name;
    do {
      name = "__auto_layout_vf_" + std::to_string(next_helper_++);
    } while (graph_.program->GetFunction(name));
    return name;
  }

  // Using statement dispatch puts a replacement at the original assignment
  // even when it is the sole statement in a scope. Control nodes use the
  // mutator's ordinary metadata handling for conditions, carries and attrs.
  StmtPtr VisitStmt_(const AssignStmtPtr& statement) override {
    if (!valid_) return statement;
    std::vector<StmtPtr> replacement;
    if (const auto found = operations_.find(statement.get()); found != operations_.end()) {
      valid_ = BindOperation(found->second, statement, replacement);
      operations_.erase(found);
    } else {
      replacement.push_back(IRMutator::VisitStmt_(statement));
    }
    if (const auto found = copies_at_.find(statement.get()); valid_ && found != copies_at_.end()) {
      for (const auto copy : found->second) {
        if (!BindCopy(copy, replacement)) {
          valid_ = false;
          return statement;
        }
      }
      copies_at_.erase(found);
    }
    if (!valid_) return statement;
    return replacement.size() == 1 ? replacement.front()
                                   : std::make_shared<SeqStmts>(std::move(replacement), statement->span_);
  }

  ControlFlowBodyPtr VisitControlFlowBody(const ControlFlowBodyPtr& body) override {
    const auto stmts = EnsureFlatSeqStmts(VisitStmt(body->stmts_), body->stmts_);
    std::vector<ExprPtr> values;
    values.reserve(body->yield_values_.size());
    for (const auto& value : body->yield_values_) values.push_back(VisitExpr(value));
    auto result = stmts == body->stmts_ ? body : body->WithStmts(stmts);
    return values == body->yield_values_ ? result : result->WithYieldValues(std::move(values));
  }

  bool OwnsAllocation(BufferId buffer, const Representation& layout, const Recipe& recipe,
                      const TileTypePtr& tile) const {
    if (buffer >= plan_.storage.size() || !tile || tile->memref_ || !HasLayout(tile, layout)) return false;
    const auto& storage = plan_.storage[buffer];
    return !storage.borrowed && !recipe.output.borrowed && !recipe.output.alias_argument &&
           storage.space == layout.space && storage.bytes && storage.bytes == recipe.output.bytes &&
           storage.bytes == utils::StaticPhysicalAllocationBytes(tile, layout.space, backend_);
  }

  bool BindCopy(size_t id, std::vector<StmtPtr>& statements) {
    const auto& copy = plan_.copies[id];
    const auto& binding = instance_.Copies()[copy.binding];
    const auto& recipe = binding.recipe.recipe;
    const auto [value, from, to] = binding.conversion;
    const auto source = VisitExpr(graph_.tensors[value].definition);
    const auto& from_layout = *instance_.Layouts(value)[from];
    const auto& to_layout = *instance_.Layouts(value)[to];
    if (recipe.actions.size() != 1 || recipe.actions.front().kind != WorkKind::Repack ||
        recipe.actions.front().lowering != Lowering::Explicit || !recipe.proves_valid_access ||
        !recipe.temporaries || !recipe.temporaries->empty() || !HasLayout(source->GetType(), from_layout)) {
      return false;
    }
    const auto& prototype = recipe.actions.front().repack;
    if (!prototype || prototype->args_.size() != 1 ||
        !structural_equal(source->GetType(), prototype->args_.front()->GetType())) {
      return false;
    }
    const auto target = As<TileType>(prototype->GetType());
    if (!OwnsAllocation(copy.backing, to_layout, recipe, target)) return false;

    const auto span = graph_.sites[binding.placement.after].statement->span_;
    const auto move = std::make_shared<Call>(prototype->op_, std::vector<ExprPtr>{source}, prototype->kwargs_,
                                             prototype->attrs_, target, span);
    copy_vars_[id] = std::make_shared<Var>(FreshLocal("auto_layout_copy_"), target, span);
    statements.push_back(std::make_shared<AssignStmt>(copy_vars_[id], move, span));
    return true;
  }

  bool BindOperation(OpId op, const AssignStmtPtr& statement, std::vector<StmtPtr>& statements) {
    const auto& binding = instance_.Sites()[op];
    const auto& site = graph_.sites[binding.site];
    const auto selected = plan_.choices[op];
    const auto& recipe = binding.choices[selected].recipe;
    const auto& operation = instance_.Numeric().operations[op];
    const auto& choice = operation.choices[selected];
    const auto& output = *instance_.Layouts(operation.output)[choice.output_layout];
    const auto backing = plan_.tensor_backings[operation.output];
    const auto original = As<Call>(statement->value_);
    if (!original || original != site.invocation || choice.incompatible || recipe.actions.size() != 1 ||
        !backing || *backing >= plan_.storage.size() || binding.ports.size() != choice.inputs.size()) {
      return false;
    }
    const auto& action = recipe.actions.front();
    auto call = MutableCopy(As<Call>(VisitExpr(original)));
    // Substitute by occurrence and original slot. A value may appear in
    // multiple ports with distinct physical demands.
    for (size_t i = 0; i < binding.ports.size(); ++i) {
      const auto use = binding.ports[i];
      const auto& occurrence = site.uses[use.occurrence];
      const auto& demand = choice.inputs[i];
      if (use.site != binding.site || occurrence.kind != UseKind::Argument ||
          occurrence.tensor != demand.value || occurrence.slot >= call->args_.size() ||
          occurrence.operand != original->args_[occurrence.slot]) {
        return false;
      }
      const auto copy = copy_uses_[use.site].find(use.occurrence);
      if (copy != copy_uses_[use.site].end()) {
        const auto& conversion = instance_.Copies()[plan_.copies[copy->second].binding].conversion;
        const auto& copied = copy_vars_[copy->second];
        if (!copied || demand.native || conversion.target != demand.layout) return false;
        call->args_[occurrence.slot] = copied;
      }
      const auto& representation = *instance_.Layouts(demand.value)[demand.layout];
      if (!HasLayout(call->args_[occurrence.slot]->GetType(), representation)) return false;
    }
    if (action.vf) {
      const auto bound = BindDirectPointwise(action, call, statement->var_, FreshHelper(),
                                             FreshLocal("auto_layout_destination_"));
      if (!bound || !OwnsAllocation(*backing, output, recipe, As<TileType>(bound->result->GetType())) ||
          !writes_[*backing] || writes_[*backing]->anchor != binding.site || !writes_[*backing]->owner ||
          !std::holds_alternative<OpId>(*writes_[*backing]->owner) ||
          std::get<OpId>(*writes_[*backing]->owner) != op) {
        return false;
      }
      var_remap_[statement->var_.get()] = bound->result;
      helpers_.push_back(bound->helper);
      statements = bound->statements;
      const auto assigned = As<AssignStmt>(statements.back());
      auto replacement = MutableCopy(statement);
      replacement->var_ = assigned->var_;
      replacement->value_ = assigned->value_;
      statements.back() = std::move(replacement);
      return true;
    }
    if (!HasLayout(statement->var_->GetType(), output)) return false;
    if (action.kind == WorkKind::View && recipe.output.alias_argument) {
      const auto slot = *recipe.output.alias_argument;
      if (slot >= call->args_.size() || binding.ports.size() != 1 ||
          plan_.tensor_backings[choice.inputs.front().value] != backing || plan_.storage[*backing].borrowed) {
        return false;
      }
      const auto& source = call->args_[slot];
      if (!structural_equal(statement->var_->GetType(), source->GetType())) return false;
      auto replacement = MutableCopy(statement);
      replacement->value_ = source;
      statements.push_back(std::move(replacement));
      return true;
    }
    const bool direct_flat = action.lowering == Lowering::DirectFlatTransfer;
    if (action.lowering != Lowering::KeepOriginal && !direct_flat) return false;
    const auto& ordinary = binding.choices[(*instance_.Baseline())[op]].recipe;
    if (action.borrowed_receipt != ordinary.actions.back().borrowed_receipt) return false;
    if (recipe.output.borrowed) {
      if (!plan_.storage[*backing].borrowed || !(recipe.output == ordinary.output)) {
        return false;
      }
    } else if (!OwnsAllocation(*backing, output, recipe, As<TileType>(statement->var_->GetType()))) {
      return false;
    }
    if (direct_flat) {
      // The exact selected port remains the source of the full payload.
      // Mixed expansion checks the resulting marker against its final IR.
      if (action.kind != WorkKind::Transfer || !IsOp(call, "tile.move") || call->args_.size() != 1 ||
          call->args_ != original->args_ || !recipe.temporaries || !recipe.temporaries->empty() ||
          call->HasAttr(backend::layout::kAttrDirectFlatTransfer)) {
        return false;
      }
      call->attrs_.emplace_back(backend::layout::kAttrDirectFlatTransfer, true);
    }
    auto updated = MutableCopy(statement);
    updated->value_ = std::move(call);
    statements.push_back(std::move(updated));
    return true;
  }

  const LayoutInstance& instance_;
  const LayoutAnalysis& graph_;
  const SelectedPlan& plan_;
  const backend::Backend& backend_;
  std::unordered_set<const Function*> changed_functions_;
  std::unordered_map<const Stmt*, OpId> operations_;
  std::unordered_map<const Stmt*, std::vector<size_t>> copies_at_;
  std::vector<VarPtr> copy_vars_;
  std::vector<std::unordered_map<size_t, size_t>> copy_uses_;
  std::vector<const PlanEvent*> writes_;
  std::vector<FunctionPtr> helpers_;
  std::unordered_set<std::string> local_names_;
  size_t next_local_ = 0;
  size_t next_helper_ = 0;
  bool valid_ = true;
};

}  // namespace

std::optional<ProgramPtr> MaterializeLayout(const LayoutInstance& instance, const SelectedPlan& plan,
                                            const backend::Backend& backend) {
  return Materializer(instance, plan, backend).Run();
}

std::vector<MemoryLimit> LayoutMemoryLimits(const LayoutInstance& instance, const backend::Backend& backend) {
  if (!instance.Baseline()) return {};
  const auto& graph = instance.Analysis();
  const auto& numeric = instance.Numeric();
  // Ordinary resolution supplies the physical region at each insertion
  // site. Missing anchors use an invalid region so capacity cannot pass.
  std::vector<RegionId> domains(graph.sites.size(), graph.regions.size());
  const auto baseline = instance.Resolve(*instance.Baseline());
  for (const auto& event : baseline.events) domains[event.anchor] = event.region;

  // Compare every available binding against the ordinary one. Count the
  // automatic C2V reserve once for each affected Vec domain.
  std::set<std::pair<RegionId, MemorySpace>> affected;
  for (OpId op = 0; op < instance.Sites().size(); ++op) {
    const auto& site = instance.Sites()[op];
    const auto& numeric_op = numeric.operations[op];
    const auto domain = domains[site.site];
    const auto ordinary = (*instance.Baseline())[op];
    const auto& original = site.choices[ordinary].recipe;
    const auto& original_choice = numeric_op.choices[ordinary];
    for (size_t i = 0; i < site.choices.size(); ++i) {
      if (i == ordinary || numeric_op.choices[i].incompatible) continue;
      const auto& choice = numeric_op.choices[i];
      const auto& recipe = site.choices[i].recipe;
      if (choice.output_layout != original_choice.output_layout || !(recipe.output == original.output)) {
        for (const auto layout : {choice.output_layout, original_choice.output_layout}) {
          affected.emplace(domain, instance.Layouts(numeric_op.output)[layout]->space);
        }
      }
      const auto original_receipt = original.actions.back().borrowed_receipt;
      const auto receipt = recipe.actions.back().borrowed_receipt;
      if (receipt != original_receipt) {
        for (const auto space : {original_receipt, receipt}) {
          if (space) affected.emplace(domain, *space);
        }
      }
      for (const auto* binding : {&original, &recipe}) {
        if (binding->temporaries) {
          for (const auto& temporary : *binding->temporaries) affected.emplace(domain, temporary.space);
        }
      }
      for (const auto* binding : {&original_choice, &choice}) {
        for (const auto& demand : binding->inputs) {
          // Even a native read can change a backing's lifetime when a
          // recipe changes its read step or makes the result an alias.
          affected.emplace(domain, instance.Layouts(demand.value)[demand.layout]->space);
        }
      }
    }
  }
  for (const auto& binding : instance.Copies()) {
    const auto domain = domains[binding.placement.after];
    const auto [value, from, to] = binding.conversion;
    affected.emplace(domain, instance.Layouts(value)[from]->space);
    affected.emplace(domain, instance.Layouts(value)[to]->space);
  }
  std::vector<MemoryLimit> limits;
  limits.reserve(affected.size());
  // Mixed expansion sizes one ring from the entire function, including
  // fixed regions whose sites have no individual resolved event.
  std::vector<RegionId> pipe_domains;
  pipe_domains.reserve(graph.regions.size());
  for (RegionId region = 0; region < graph.regions.size(); ++region) {
    const auto parent = graph.regions[region].enclosing_site;
    pipe_domains.push_back(parent ? pipe_domains[graph.sites[*parent].region] : region);
  }
  std::vector<PipeEvidence> pipes(graph.regions.size());
  for (const auto& site : graph.sites) {
    const auto region = pipe_domains[site.region];
    if (!affected.count({region, MemorySpace::Vec})) continue;
    auto& pipe = pipes[region];
    if (pipe.known) pipe.known = RecordPipeSite(site, pipe);
  }
  for (const auto& [region, space] : affected) {
    MemoryLimit limit{region, space, backend.GetMemSize(space)};
    if (space == MemorySpace::Vec && region < pipes.size()) {
      const auto& pipe = pipes[region];
      const auto& function = *graph.regions[region].function;
      // Mixed expansion can introduce a pipe for Cube GM stores consumed
      // by vector loads when there are no authored boundary moves.
      const bool may_promote = pipe.cube_work && !pipe.metadata.HasCrossCoreOps();
      const bool unsplit = function.GetSplitMode().value_or(SplitMode::None) == SplitMode::None &&
                           !function.GetAttr<bool>(kAttrSplitAiv, false);
      limit.reserved_c2v = pipe.known && unsplit && !may_promote
                               ? cross_core_pipe::TryGetAutomaticVecReserve(function, pipe.metadata, backend)
                               : std::nullopt;
    }
    limits.push_back(limit);
  }
  return limits;
}

LayoutSolverResult SolveLayout(const LayoutInstance& instance, const backend::Backend& backend) {
  return SolveLayout(instance, instance.Numeric(), LayoutMemoryLimits(instance, backend));
}

LayoutSolverResult SolveLayout(const LayoutInstance& instance, const Problem& problem,
                               const std::vector<MemoryLimit>& limits, LayoutSolverConfig config) {
  if (!instance.Baseline()) {
    LayoutSolverResult result;
    result.error = SolveError::InvalidAssignment;
    return result;
  }
  const auto memory = [&](const Assignment& choices) {
    return instance.Resolve(choices).MemoryRegions(limits);
  };
  config.collect_treewidth_stats = false;
  return SolveWithCapacity(problem, memory, config, Algorithm::Auto, instance.Baseline(),
                           instance.Baseline());
}

}  // namespace pypto::ir::auto_layout
