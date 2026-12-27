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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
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
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/transforms/utils/wrapper_call_utils.h"
#include "pypto/ir/type_inference.h"
#include "pypto/ir/verifier/property_verifier_registry.h"
#include "src/ir/transforms/auto_layout/bind.h"
#include "src/ir/transforms/auto_layout/search.h"
#include "src/ir/transforms/utils/layout/copy_binding.h"
#include "src/ir/transforms/utils/layout/external_storage.h"
#include "src/ir/transforms/utils/layout/fixed_input.h"
#include "src/ir/transforms/utils/layout/operation_evidence.h"

namespace pypto::ir::auto_layout {

using layout_analysis::BindCallTemplate;
using layout_analysis::BindExpandedCopy;
using layout_analysis::BindTypedView;
using layout_analysis::CheckCopyBinding;
using layout_analysis::ExternalStorageIndex;
using layout_analysis::HasLayout;
using layout_analysis::ReboundFixedInput;

namespace {

enum class MemoryDescription { Reservations, Limits, Constraints };

LayoutMemoryConstraints DescribeLayoutMemory(const LayoutInstance& instance, const backend::Backend& backend,
                                             MemoryDescription description);

// The selection remains immutable. The mutator builds a private replacement
// and publishes it only after every selected insertion and substitution binds.
class Materializer final : public IRMutator {
 public:
  Materializer(const LayoutInstance& instance, const SelectedPlan& plan, const backend::Backend& backend,
               const std::vector<MemoryLimit>* limits)
      : instance_(instance),
        graph_(instance.Analysis()),
        plan_(plan),
        backend_(backend),
        limits_(limits),
        copy_vars_(plan.copies.size()),
        copy_uses_(graph_.sites.size()),
        writes_(plan.storage.size(), nullptr) {}

  std::optional<ProgramPtr> Run(std::vector<SiteId>* reader_rejections) {
    if (!Index()) return std::nullopt;
    if (changed_functions_.empty()) return graph_.program;
    if (!IndexReservations()) return std::nullopt;
    auto program = VisitProgram(graph_.program);
    if (!valid_ || !operations_.empty() || !copies_at_.empty() || !fixed_inputs_.empty() ||
        !omitted_temporaries_.empty()) {
      return std::nullopt;
    }
    if (reader_rejections) {
      // Only a structurally verified candidate can nominate a domain for
      // reader recovery.
      auto properties = pass::kAutoLayoutProperties.produced;
      properties.Insert(IRProperty::AssignTypeSymmetry);
      properties.Insert(IRProperty::TileTypeCoherence);
      const auto diagnostics = PropertyVerifierRegistry::GetInstance().VerifyProperties(properties, program);
      if (std::any_of(diagnostics.begin(), diagnostics.end(), [](const auto& diagnostic) {
            return diagnostic.severity == DiagnosticSeverity::Error;
          })) {
        return std::nullopt;
      }
    }
    if (!CheckSnapshotBindings(program, reader_rejections)) return std::nullopt;
    // Choices and new copies can change the inputs or readers of an
    // unchanged authored result. Submit those results in the same batch.
    std::unordered_set<const Var*> seen;
    for (const auto& result : configured_results_) seen.insert(result.get());
    for (const auto site : instance_.AuthoredConfiguredSites()) {
      const auto& original = graph_.sites[site];
      if (!changed_functions_.count(graph_.regions[original.region].function.get())) continue;
      const auto assign = As<AssignStmt>(original.statement);
      const auto result = assign ? AsVarLike(VisitExpr(assign->var_)) : nullptr;
      if (!result) return std::nullopt;
      if (seen.insert(result.get()).second) SubmitConfiguredResult(result, site);
    }
    if (!configured_results_.empty()) {
      const auto* target = backend_.GetExtension<backend::LayoutImplementation>();
      if (!target || !target->SupportsConfiguredLowering()) return std::nullopt;
      // The calls now have their selected SSA inputs. Attribute a local
      // lowering failure to its site only after verifying the candidate IR.
      bool rejected = false;
      for (const auto& check : local_checks_) {
        if (target->CanLowerConfiguredOperation(check.call, check.context)) continue;
        if (reader_rejections) reader_rejections->push_back(check.site);
        rejected = true;
      }
      if (rejected) return std::nullopt;
      const auto verdicts = target->CheckConfiguredResults(program, configured_results_);
      if (!verdicts || verdicts->size() != configured_results_.size()) return std::nullopt;
      for (size_t i = 0; i < verdicts->size(); ++i) {
        if ((*verdicts)[i]) continue;
        rejected = true;
        if (reader_rejections) reader_rejections->push_back(configured_sites_[i]);
      }
      if (rejected) return std::nullopt;
    }
    return program;
  }

 private:
  struct LocalCheck {
    CallPtr call;
    backend::layout::ExecutionContext context;
    SiteId site;
  };

  struct RetainedCheck {
    CallPtr original;
    CallPtr call;
    VarPtr result;
    SiteId site;
  };

  struct ExternalCheck {
    const backend::layout::ExternalResultProof* proof;
    CallPtr call;
    VarPtr result;
    SiteId site;
  };

  struct ExternalCopyCheck {
    const ExternalResultProof* proof;
    VarPtr source;
    VarPtr output;
    StmtPtr reader;
    SiteId site;
  };

  struct ReservationCheck {
    RegionId domain;
    MemorySpace space;
    std::optional<uint64_t> bytes;
    SiteId site;
    std::vector<VarPtr> backings;
  };

  bool IndexReservations() {
    const auto* target = backend_.GetExtension<backend::LayoutImplementation>();
    if (!target || !target->DescribeExternalStorage) return true;
    const auto inferred =
        limits_ ? std::vector<MemoryLimit>{}
                : DescribeLayoutMemory(instance_, backend_, MemoryDescription::Reservations).limits;
    const auto& limits = limits_ ? *limits_ : inferred;
    std::map<std::pair<RegionId, MemorySpace>, std::pair<size_t, const MemoryLimit*>> affected;
    for (const auto& limit : limits) {
      if (limit.region >= graph_.regions.size()) return false;
      const auto* function = graph_.regions[limit.region].function.get();
      const auto changed = changed_functions_.find(function);
      if (changed == changed_functions_.end()) continue;
      const auto index = reservations_.size();
      affected.emplace(std::pair{limit.region, limit.space}, std::pair{index, &limit});
      function_reservations_[function].push_back(index);
      reservations_.push_back({limit.region, limit.space, limit.fixed_reservation, changed->second, {}});
    }
    if (reservations_.empty()) return true;
    std::unordered_map<const Var*, VarPtr> definitions;
    for (const auto& tensor : graph_.tensors) {
      if (tensor.field.empty()) definitions.emplace(tensor.definition.get(), tensor.definition);
    }
    for (const auto& storage : plan_.storage) {
      if (!storage.external_backing || !storage.space) continue;
      const auto found = affected.find({storage.region, *storage.space});
      if (found == affected.end()) continue;
      const auto [index, limit] = found->second;
      if (!limit->CoversExternalBacking(storage)) continue;
      const auto definition = definitions.find(storage.external_backing);
      if (definition == definitions.end()) return false;
      reservations_[index].backings.push_back(definition->second);
    }
    return true;
  }

  bool CheckSnapshotBindings(const ProgramPtr& program, std::vector<SiteId>* rejected) const {
    if (retained_checks_.empty() && external_checks_.empty() && reservations_.empty() &&
        fixed_input_checks_.empty() && external_copy_checks_.empty() && ordinary_external_reads_.empty()) {
      return true;
    }
    const auto* implementation = backend_.GetExtension<backend::LayoutImplementation>();
    if (!implementation) return false;
    const auto snapshot = AnalyzeLayout(program);
    ExternalStorageIndex inventory(snapshot);
    std::optional<layout_analysis::LayoutOperationEvidence> evidence;
    if (!retained_checks_.empty() || !fixed_input_checks_.empty()) evidence.emplace(snapshot);
    bool valid = true;
    const auto reject = [&](SiteId site) {
      valid = false;
      if (rejected) rejected->push_back(site);
    };
    for (const auto& check : reservations_) {
      const auto& function = graph_.regions[check.domain].function;
      const auto domain = inventory.Domain(program->GetFunction(function->name_).get());
      if (!domain ||
          !inventory.CoversReservation(*implementation, *domain, check.space, check.bytes, check.backings)) {
        reject(check.site);
      }
    }
    for (const auto& check : retained_checks_) {
      const auto& function = graph_.regions[graph_.sites[check.site].region].function;
      const auto domain = inventory.Domain(program->GetFunction(function->name_).get());
      const auto result = domain ? inventory.FindResult(*domain, check.result.get()) : std::nullopt;
      if (!result || !implementation->ValidateRetainedConfiguration) {
        reject(check.site);
        continue;
      }
      const auto site = snapshot.tensors[*result].defined_at;
      std::optional<TensorId> output;
      const auto facts = evidence->ForCall(site, check.call, output);
      if (snapshot.sites[site].invocation != check.call || output != result ||
          !implementation->ValidateRetainedConfiguration(check.original, check.call, check.result, facts)) {
        reject(check.site);
      }
    }
    // A rebound copy shifts the receipt's release to the physical copy.
    // Validate its exact source and footprint on the actual program, then
    // allow its fully written output to satisfy its original DN store.
    std::unordered_set<const Var*> external_copy_results;
    for (const auto& check : external_copy_checks_) {
      const auto domain = inventory.Domain(program->GetFunction(check.proof->domain->name_).get());
      if (!domain ||
          !inventory.CheckReboundRead(*implementation, *domain, *check.proof, check.source, check.reader)) {
        reject(check.site);
        continue;
      }
      external_copy_results.insert(check.output.get());
    }
    for (const auto& check : fixed_input_checks_) {
      const auto& function = graph_.regions[graph_.sites[check.original.site].region].function;
      const auto domain = inventory.Domain(program->GetFunction(function->name_).get());
      const auto site = domain ? inventory.FindSite(*domain, check.statement.get()) : std::nullopt;
      if (!site || !layout_analysis::CheckReboundFixedInput(graph_, check, snapshot, *site, *implementation,
                                                            *evidence, inventory, external_copy_results)) {
        reject(check.original.site);
      }
    }
    // A modeled native read of a receipt leaves its ordinary lowering in
    // place. If another choice rebuilds the function, prove the same backing
    // and release on that snapshot as for a rewritten copy or endpoint.
    for (const auto* read : ordinary_external_reads_) {
      const auto& proof = read->proof;
      const auto domain = inventory.Domain(program->GetFunction(proof.domain->name_).get());
      const auto& release = release_anchors_.at(proof.release_after.get());
      if (!release || !domain ||
          !inventory.CheckReboundRead(*implementation, *domain, proof, proof.backing, release)) {
        reject(read->use.site);
      }
    }
    for (const auto& check : external_checks_) {
      auto proof = *check.proof;
      proof.backing = check.result;
      proof.domain = program->GetFunction(proof.domain->name_);
      proof.release_after = release_anchors_.at(proof.release_after.get());
      const auto domain = inventory.Domain(proof.domain.get());
      const auto result = domain ? inventory.FindResult(*domain, check.result.get()) : std::nullopt;
      if (!result || snapshot.sites[snapshot.tensors[*result].defined_at].invocation != check.call ||
          !inventory.CheckChangedResult(*implementation, proof, check.call)) {
        reject(check.site);
      }
    }
    return valid;
  }

  void SubmitConfiguredResult(const VarPtr& result, SiteId site) {
    configured_results_.push_back(result);
    configured_sites_.push_back(site);
  }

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
      changed_functions_.emplace(graph_.regions[graph_.sites[binding.site].region].function.get(),
                                 binding.site);
      if (binding.captured_external_backing && !CheckCapturedBacking(op, reads)) return false;
      const auto& recipe = binding.choices[plan_.choices[op]].recipe;
      if (const auto& external = recipe.changed_external_result) {
        release_anchors_.emplace(external->release_after.get(), nullptr);
      }
      if (recipe.output.alias_argument && recipe.actions.back().call_template) {
        if (const auto temporary = FindPrivateTemporary(graph_, binding.site)) {
          if (plan_.tensor_backings[*temporary]) return false;
          const auto anchor = graph_.tensors[*temporary].defined_at;
          omitted_temporaries_.insert(graph_.sites[anchor].statement.get());
        }
      }
    }
    for (const auto& read : instance_.OrdinaryExternalReads()) {
      if (changed_functions_.count(read.proof.domain.get())) {
        ordinary_external_reads_.push_back(&read);
        release_anchors_.try_emplace(read.proof.release_after.get(), nullptr);
      }
    }
    for (const auto& boundary : instance_.Boundaries()) {
      if (boundary.rebind && !IndexFixedInput(boundary, reads)) return false;
    }
    std::unordered_set<size_t> seen_copies;
    size_t retained_copies = 0;
    for (size_t i = 0; i < plan_.copies.size(); ++i) {
      const auto& copy = plan_.copies[i];
      if (copy.binding >= instance_.PhysicalCopyCount() || copy.backing >= writes_.size() ||
          copy.users.empty() || !seen_copies.insert(copy.binding).second) {
        return false;
      }
      const auto& binding = instance_.CopyPlacementFor(copy.binding);
      const bool retained = instance_.IsRetainedCopy(copy.binding);
      if (retained) {
        // These readers share one ordinary copy on every assignment.
        if (!instance_.IsOrdinaryCopy(copy)) return false;
        ++retained_copies;
        const auto& [value, _, target] = binding.conversion;
        for (const auto use : copy.users) {
          if (!IndexFixedInput({use, {value, target, false}, true}, reads)) return false;
        }
      }
      const auto anchor = binding.placement.after;
      const auto& site = graph_.sites[anchor];
      if (!As<AssignStmt>(site.statement) || graph_.tensors[binding.conversion.value].defined_at != anchor ||
          !writes_[copy.backing] || writes_[copy.backing]->anchor != anchor) {
        return false;
      }
      const auto source = plan_.tensor_backings[binding.conversion.value];
      const auto& pack = *writes_[copy.backing];
      if (!CopyOwner(pack, binding.conversion) || (retained && pack.cycles) || !source ||
          pack.reads.size() != 1 || pack.reads.front() != *source || copy.backing == *source) {
        return false;
      }
      if (!changed_functions_.count(graph_.regions[site.region].function.get())) {
        if (!instance_.IsOrdinaryCopy(copy)) return false;
        continue;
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
        const bool bound =
            (assign && operations_.count(assign.get())) || fixed_inputs_.count(reader.statement.get());
        const auto* proof = binding.external_source ? &*binding.external_source : nullptr;
        const bool covered = ProvesExternalRead(graph_, binding.conversion.value, use, proof);
        if (!bound || occurrence.kind != UseKind::Argument || occurrence.tensor != binding.conversion.value ||
            read == reads[use.site].end() || read->second->backing != copy.backing || (proof && !covered) ||
            graph_.CheckPlacement(binding.conversion.value, anchor, use, covered) != PlacementFailure::None ||
            !copy_uses_[use.site].emplace(use.occurrence, i).second) {
          return false;
        }
      }
    }
    return retained_copies == instance_.RetainedCopies().size();
  }

  bool IndexFixedInput(const BoundaryBinding& boundary,
                       const std::vector<std::unordered_map<size_t, const PlanRead*>>& reads) {
    const auto reader = layout_analysis::FindFixedStoreInput(graph_, boundary.use.site);
    if (!reader || !(*reader == boundary.use)) return false;
    const auto& site = graph_.sites[reader->site];
    if (!changed_functions_.count(graph_.regions[site.region].function.get())) return true;
    const auto& use = site.uses[reader->occurrence];
    return use.operand == graph_.tensors[boundary.demand.value].definition &&
           reads[reader->site].count(reader->occurrence) &&
           fixed_inputs_.emplace(site.statement.get(), boundary).second;
  }

  bool CheckCapturedBacking(OpId op,
                            const std::vector<std::unordered_map<size_t, const PlanRead*>>& reads) const {
    const auto& binding = instance_.Sites()[op];
    const auto& operation = instance_.Numeric().operations[op];
    const auto& selected = binding.choices[plan_.choices[op]].recipe;
    const auto& ordinary = binding.choices[(*instance_.Baseline())[op]].recipe;
    const auto backing = plan_.tensor_backings[operation.output];
    if (operation.choices[plan_.choices[op]].output_layout != 0 ||
        !RetainsExternalResult(ordinary, selected, binding.captured_external_backing) || !backing ||
        *backing >= plan_.storage.size() ||
        !plan_.storage[*backing].HasExternalBacking(binding.captured_external_backing)) {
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
    if (const auto checks = function_reservations_.find(function.get());
        checks != function_reservations_.end()) {
      for (const auto index : checks->second) {
        for (auto& backing : reservations_[index].backings) backing = AsVarLike(VisitExpr(backing));
      }
    }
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

  StmtPtr VisitStmt(const StmtPtr& statement) override {
    auto result = IRMutator::VisitStmt(statement);
    if (const auto found = release_anchors_.find(statement.get());
        found != release_anchors_.end() && !As<AssignStmt>(statement)) {
      found->second = result;
    }
    return result;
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
    } else if (!omitted_temporaries_.erase(statement.get())) {
      auto current = As<AssignStmt>(IRMutator::VisitStmt_(statement));
      if (const auto found = fixed_inputs_.find(statement.get()); found != fixed_inputs_.end()) {
        const auto [call, operand] = RebindFixedInput(found->second, As<Call>(current->value_));
        if (!call) {
          valid_ = false;
          return statement;
        }
        auto rebound = MutableCopy(current);
        rebound->value_ = call;
        current = rebound;
        fixed_input_checks_.push_back({found->second.use, current, operand});
        fixed_inputs_.erase(found);
      }
      replacement.push_back(current);
    }
    if (const auto anchor = release_anchors_.find(statement.get());
        valid_ && anchor != release_anchors_.end() && replacement.size() == 1) {
      anchor->second = replacement.front();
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

  StmtPtr VisitStmt_(const EvalStmtPtr& statement) override {
    const auto current = As<EvalStmt>(IRMutator::VisitStmt_(statement));
    StmtPtr result = current;
    const auto found = fixed_inputs_.find(statement.get());
    if (found != fixed_inputs_.end()) {
      const auto [call, operand] = RebindFixedInput(found->second, As<Call>(current->expr_));
      if (!call) {
        valid_ = false;
        return statement;
      }
      auto rebound = MutableCopy(current);
      rebound->expr_ = call;
      fixed_input_checks_.push_back({found->second.use, rebound, operand});
      fixed_inputs_.erase(found);
      result = rebound;
    }
    if (const auto anchor = release_anchors_.find(statement.get()); anchor != release_anchors_.end()) {
      anchor->second = result;
    }
    return result;
  }

  std::pair<CallPtr, ExprPtr> RebindFixedInput(const BoundaryBinding& boundary, const CallPtr& visited) {
    const auto [site, index] = boundary.use;
    const auto& use = graph_.sites[site].uses[index];
    const auto& demand = boundary.demand;
    const auto current = VisitExpr(use.operand);
    ExprPtr operand = current;
    const auto found = copy_uses_[site].find(index);
    if (found != copy_uses_[site].end()) {
      const auto& conversion = instance_.CopyPlacementFor(plan_.copies[found->second].binding).conversion;
      if (!copy_vars_[found->second] || conversion.value != demand.value ||
          conversion.target != demand.layout || demand.native) {
        return {};
      }
      operand = copy_vars_[found->second];
    }
    const auto& layout = instance_.Layouts(demand.value)[demand.layout];
    if (!layout || !operand || !HasLayout(operand->GetType(), *layout)) return {};
    return {layout_analysis::BindFixedStoreInput(graph_, boundary.use, visited, current, operand), operand};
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
    const auto& binding = instance_.CopyPlacementFor(copy.binding);
    const auto& recipe = instance_.CopyRecipeFor(copy.binding);
    const auto [value, from, to] = binding.conversion;
    const auto source = VisitExpr(graph_.tensors[value].definition);
    const auto source_backing = plan_.tensor_backings[value];
    if (!source_backing || *source_backing >= plan_.storage.size()) return false;
    if (binding.source_storage) {
      const auto& expected = *binding.source_storage;
      const auto& live = plan_.storage[*source_backing];
      if (live.borrowed != expected.borrowed ||
          (expected.borrowed && !live.HasExternalBacking(graph_.tensors[value].definition.get())) ||
          (!expected.alias_argument && expected.bytes && (!live.bytes || *live.bytes < *expected.bytes))) {
        return false;
      }
    }
    const auto& from_layout = *instance_.Layouts(value)[from];
    const auto& to_layout = *instance_.Layouts(value)[to];
    const auto target = CheckCopyBinding(recipe, source, from_layout, to_layout);
    if (!OwnsAllocation(copy.backing, to_layout, recipe, target)) return false;

    const auto span = graph_.sites[binding.placement.after].statement->span_;
    if (recipe.expanded_copy) {
      const auto expanded = BindExpandedCopy(
          *recipe.expanded_copy, source, [&] { return FreshLocal("auto_layout_copy_"); }, statements);
      copy_vars_[id] = expanded.output;
      if (const auto& proof = binding.external_source) {
        const auto& live = plan_.storage[*source_backing];
        if (live.external_reservation_bytes != proof->reservation_bytes || live.space != proof->space)
          return false;
        const auto var = AsVarLike(source);
        if (!var) return false;
        external_copy_checks_.push_back(
            {&*proof, var, expanded.output, expanded.source_read, binding.placement.after});
      }
      return true;
    }
    if (binding.external_source) return false;
    const auto& action = recipe.actions.front();
    const auto result = std::make_shared<Var>(FreshLocal("auto_layout_copy_"), target, span);
    const auto move = BindCallTemplate(action.call_template, source, span);
    if (action.lowering == backend::layout::Lowering::Configured) {
      const auto* implementation = backend_.GetExtension<backend::LayoutImplementation>();
      if (!implementation || !implementation->SupportsConfiguredLowering() || !binding.execution ||
          !implementation->CanLowerConfiguredOperation(move, *binding.execution)) {
        return false;
      }
      SubmitConfiguredResult(result, binding.placement.after);
    }
    copy_vars_[id] = result;
    statements.push_back(std::make_shared<AssignStmt>(copy_vars_[id], move, span));
    return true;
  }

  bool BindOperation(OpId op, const AssignStmtPtr& statement, std::vector<StmtPtr>& statements) {
    const auto& binding = instance_.Sites()[op];
    const auto& site = graph_.sites[binding.site];
    const auto selected = plan_.choices[op];
    const auto& recipe = binding.choices[selected].recipe;
    if (recipe.actions.empty()) return false;
    const auto& operation = instance_.Numeric().operations[op];
    const auto& choice = operation.choices[selected];
    const auto& output = *instance_.Layouts(operation.output)[choice.output_layout];
    const auto backing = plan_.tensor_backings[operation.output];
    const auto original = As<Call>(statement->value_);
    if (!original || original != site.invocation || !site.access || choice.incompatible || !backing ||
        *backing >= plan_.storage.size() || binding.ports.size() != choice.inputs.size()) {
      return false;
    }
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
        const auto& conversion = instance_.CopyPlacementFor(plan_.copies[copy->second].binding).conversion;
        const auto& copied = copy_vars_[copy->second];
        if (!copied || demand.native || conversion.value != demand.value ||
            conversion.target != demand.layout) {
          return false;
        }
        call->args_[occurrence.slot] = copied;
      }
      const auto& representation = *instance_.Layouts(demand.value)[demand.layout];
      if (!HasLayout(call->args_[occurrence.slot]->GetType(), representation)) return false;
    }
    const auto lowering = CheckOperationBinding(recipe, original, statement->var_, *site.access, call);
    if (!lowering) return false;
    if (lowering->kind == OperationBinding::ConfiguredCall) {
      const auto& action = recipe.actions.front();
      const auto& typed = lowering->configured_call;
      const auto& proof = recipe.changed_external_result;
      const auto& storage = plan_.storage[*backing];
      const bool destination = proof ? storage.HasExternalBacking(statement->var_.get()) &&
                                           storage.space == output.space &&
                                           storage.external_reservation_bytes == proof->reservation_bytes &&
                                           HasLayout(typed->GetType(), output)
                                     : OwnsAllocation(*backing, output, recipe, action.configured_result);
      if (!binding.execution || !destination || !writes_[*backing] ||
          writes_[*backing]->anchor != binding.site || !writes_[*backing]->owner ||
          !std::holds_alternative<OpId>(*writes_[*backing]->owner) ||
          std::get<OpId>(*writes_[*backing]->owner) != op) {
        return false;
      }
      auto replacement = MutableCopy(statement);
      replacement->var_ =
          std::make_shared<Var>(statement->var_->name_hint_, typed->GetType(), statement->var_->span_);
      replacement->value_ = typed;
      if (proof) {
        external_checks_.push_back({&*proof, typed, replacement->var_, binding.site});
      } else {
        SubmitConfiguredResult(replacement->var_, binding.site);
        local_checks_.push_back({typed, *binding.execution, binding.site});
      }
      var_remap_[statement->var_.get()] = replacement->var_;
      statements.push_back(std::move(replacement));
      return true;
    }
    if (lowering->kind == OperationBinding::Alias || lowering->kind == OperationBinding::TypedView) {
      const auto slot = *recipe.output.alias_argument;
      if (binding.ports.size() != 1 || plan_.tensor_backings[choice.inputs.front().value] != backing ||
          plan_.storage[*backing].borrowed) {
        return false;
      }
      auto replacement = MutableCopy(statement);
      replacement->value_ = call->args_[slot];
      if (lowering->kind == OperationBinding::TypedView) {
        const auto view = BindTypedView(recipe.actions.front().call_template, call->args_[slot],
                                        statement->var_, *site.access);
        if (!view || !HasLayout(view->GetType(), output)) return false;
        auto result =
            std::make_shared<Var>(statement->var_->name_hint_, view->GetType(), statement->var_->span_);
        var_remap_[statement->var_.get()] = result;
        replacement->var_ = std::move(result);
        replacement->value_ = view;
      } else if (!HasLayout(statement->var_->GetType(), output)) {
        return false;
      }
      statements.push_back(std::move(replacement));
      return true;
    }
    if (!HasLayout(statement->var_->GetType(), output)) return false;
    const auto& ordinary = binding.choices[(*instance_.Baseline())[op]].recipe;
    if (!RetainsResultStorage(ordinary, recipe)) return false;
    if (recipe.output.borrowed) {
      const auto& storage = plan_.storage[*backing];
      if (storage.space != output.space || !storage.HasExternalBacking(statement->var_.get())) return false;
    } else if (!OwnsAllocation(*backing, output, recipe, As<TileType>(statement->var_->GetType()))) {
      return false;
    }
    auto updated = MutableCopy(statement);
    const auto& prototype = recipe.actions.front().call_template;
    if (prototype) {
      const auto retained = BindCallTemplate(prototype, call->args_.front(), call->span_);
      updated->value_ = retained;
      retained_checks_.push_back({original, retained, updated->var_, binding.site});
    } else {
      updated->value_ = call;
    }
    statements.push_back(std::move(updated));
    return true;
  }

  const LayoutInstance& instance_;
  const LayoutAnalysis& graph_;
  const SelectedPlan& plan_;
  const backend::Backend& backend_;
  const std::vector<MemoryLimit>* limits_;
  std::unordered_map<const Function*, SiteId> changed_functions_;
  std::unordered_map<const Function*, std::vector<size_t>> function_reservations_;
  std::vector<ReservationCheck> reservations_;
  std::unordered_map<const Stmt*, OpId> operations_;
  std::unordered_set<const Stmt*> omitted_temporaries_;
  std::unordered_map<const Stmt*, std::vector<size_t>> copies_at_;
  std::vector<VarPtr> copy_vars_;
  std::vector<std::unordered_map<size_t, size_t>> copy_uses_;
  std::vector<const PlanEvent*> writes_;
  std::vector<VarPtr> configured_results_;
  std::vector<SiteId> configured_sites_;
  std::vector<LocalCheck> local_checks_;
  std::vector<RetainedCheck> retained_checks_;
  std::vector<ExternalCheck> external_checks_;
  std::vector<ExternalCopyCheck> external_copy_checks_;
  std::vector<const OrdinaryExternalRead*> ordinary_external_reads_;
  std::unordered_map<const Stmt*, BoundaryBinding> fixed_inputs_;
  std::vector<ReboundFixedInput> fixed_input_checks_;
  std::unordered_map<const Stmt*, StmtPtr> release_anchors_;
  std::unordered_set<std::string> local_names_;
  size_t next_local_ = 0;
  bool valid_ = true;
};

}  // namespace

std::optional<ProgramPtr> MaterializeLayout(const LayoutInstance& instance, const SelectedPlan& plan,
                                            const backend::Backend& backend,
                                            std::vector<SiteId>* reader_rejections,
                                            const std::vector<MemoryLimit>* limits) {
  if (reader_rejections) reader_rejections->clear();
  if (!instance.HasExecutableBindings()) return std::nullopt;
  return Materializer(instance, plan, backend, limits).Run(reader_rejections);
}

namespace {

std::vector<bool> IndependentAllocationRoots(const LayoutAnalysis& graph, const SelectedPlan& baseline,
                                             const LayoutMemoryConstraints& constraints) {
  const auto& roots = constraints.roots;
  std::vector<bool> independent(roots.size());
  if (!graph.program || baseline.error != SolveError::None) return independent;
  const auto coupled = FindNonIndependentDeviceEntries(graph.program, /*for_allocation=*/true);
  for (RegionId root = 0; root < roots.size(); ++root) {
    const auto& function = graph.regions[root].function;
    independent[root] =
        roots[root] == root && IsInCoreType(function->func_type_) && !coupled.count(function->name_);
  }

  std::unordered_map<const Var*, RegionId> backing_roots;
  const auto observe_backing = [&](const Var* backing, RegionId root) {
    if (!backing) return;
    const auto [previous, inserted] = backing_roots.emplace(backing, root);
    if (!inserted && previous->second != root) {
      independent[root] = false;
      independent[previous->second] = false;
    }
  };
  for (const auto& tensor : graph.tensors) {
    if (const auto& memref = tensor.storage.memref) {
      observe_backing(memref->base_.get(), roots[graph.sites[tensor.defined_at].region]);
    }
  }
  for (const auto& storage : baseline.storage) {
    if (storage.region >= roots.size() || roots[storage.region] != storage.region ||
        storage.region >= baseline.region_events.size()) {
      return std::vector<bool>(roots.size());
    }
    if (storage.borrowed) observe_backing(storage.external_backing, storage.region);
  }
  for (const auto& limit : constraints.limits) {
    if (limit.region >= roots.size() || roots[limit.region] != limit.region) {
      return std::vector<bool>(roots.size());
    }
    for (const auto* receipt : limit.covered_external_backings) observe_backing(receipt, limit.region);
  }

  for (const auto& site : graph.sites) {
    const auto root = roots[site.region];
    const auto call = As<Call>(site.invocation);
    if (site.boundary == Boundary::Call || site.boundary == Boundary::Submit || site.opaque_execution ||
        As<InlineStmt>(site.statement) || (call && !LookupOpEntry(call->op_))) {
      independent[root] = false;
    }
    for (const auto& use : site.uses) {
      if (!use.tensor) continue;
      const auto& value = graph.tensors[*use.tensor];
      const auto source = roots[graph.sites[value.defined_at].region];
      if (source != root) independent[source] = false;
      // Workspace operands are intentionally overwritten by the ordinary op.
      // Their input contents do not need a current tensor version.
      if (source != root || (!use.workspace && !value.storage.versions.Covers(use.observed))) {
        independent[root] = false;
      }
    }
  }
  return independent;
}

std::optional<uint64_t> DeclaredMemberBytes(const LayoutTensor& tensor, const LiveStorage& storage,
                                            const backend::Backend& backend) {
  const auto& binding = tensor.storage.memref;
  if (!binding || !binding->is_pinned_ || !binding->base_ || !As<PtrType>(binding->base_->GetType()) ||
      binding->base_ != tensor.storage.root || tensor.descriptor->memref_ != binding ||
      !binding->slot_count_ || tensor.storage.window ||
      transform_utils::EvalConstInt(binding->byte_offset_) != 0 || tensor.branch_sources ||
      tensor.descriptor->memory_space_ != storage.space || storage.borrowed) {
    return std::nullopt;
  }
  // A runtime slot without a proved range cannot certify this declaration.
  if (!binding->slot_index_ && binding->slot_count_ != 1) return std::nullopt;
  const auto slot =
      binding->slot_index_ ? transform_utils::EvalConstInt(*binding->slot_index_) : std::optional<int64_t>{0};
  if (!slot || *slot < 0 || static_cast<uint64_t>(*slot) >= binding->slot_count_) return std::nullopt;
  const auto view = tile_view_semantics::GetEffectiveTileView(*tensor.descriptor);
  if (!view.stride.empty() || (view.start_offset && transform_utils::EvalConstInt(view.start_offset) != 0)) {
    return std::nullopt;
  }
  return utils::StaticPhysicalAllocationBytes(tensor.descriptor, *storage.space, backend);
}

using MemoryLimitIndex = std::map<std::pair<RegionId, MemorySpace>, size_t>;

std::vector<std::optional<uint64_t>> DeferredAllocationMinimums(const LayoutAnalysis& graph,
                                                                const SelectedPlan& baseline,
                                                                const MemoryLimitIndex& affected,
                                                                const backend::Backend& backend) {
  struct Declaration {
    const Var* base = nullptr;
    uint64_t slots = 0;
    bool consistent = true;
  };
  std::vector<Declaration> declarations(baseline.storage.size());
  std::vector<std::optional<uint64_t>> minimums(baseline.storage.size());
  for (TensorId id = 0; id < graph.tensors.size(); ++id) {
    const auto backing = baseline.tensor_backings[id];
    if (!backing || !baseline.tensor_extent_contributors[id]) continue;
    const auto& storage = baseline.storage[*backing];
    auto& declaration = declarations[*backing];
    if (storage.bytes || !storage.space || !declaration.consistent ||
        !affected.count({storage.region, *storage.space})) {
      continue;
    }
    const auto& tensor = graph.tensors[id];
    const auto bytes = graph.sites[tensor.defined_at].boundary == Boundary::Entry
                           ? std::nullopt
                           : DeclaredMemberBytes(tensor, storage, backend);
    const auto& binding = tensor.storage.memref;
    if (!bytes || (declaration.base &&
                   (declaration.base != binding->base_.get() || declaration.slots != binding->slot_count_))) {
      minimums[*backing].reset();
      declaration.consistent = false;
      continue;
    }
    declaration.base = binding->base_.get();
    declaration.slots = binding->slot_count_;
    // InitMemRef owns stride, alignment, and the whole slot reservation.
    // A known member extent is a lower bound on its backing.
    minimums[*backing] = std::max(minimums[*backing].value_or(0), *bytes);
  }
  return minimums;
}

bool CanLeaveOrdinaryStorageUnchecked(size_t event_count, std::vector<Allocation> allocations,
                                      const MemoryLimit& limit) {
  // Unknown reservations and stage replication may add storage. Check the
  // known lower bound before leaving an ordinary domain to the allocator.
  if (event_count == 0) return false;
  MemoryRegion minimum{limit.bytes, 0,
                       std::vector<uint64_t>(event_count, limit.fixed_reservation.value_or(0)),
                       std::move(allocations)};
  return CheckCapacity(minimum).error == SolveError::None;
}

void PinUnprovedDomains(LayoutMemoryConstraints& constraints, const LayoutInstance& instance,
                        const SelectedPlan& baseline, const backend::Backend& backend) {
  if (baseline.error != SolveError::None || constraints.limits.size() < 2) return;
  const auto& graph = instance.Analysis();
  const auto& roots = constraints.roots;
  std::vector<bool> pinned(graph.regions.size());
  MemoryLimitIndex indexes;
  for (size_t index = 0; index < constraints.limits.size(); ++index) {
    const auto& limit = constraints.limits[index];
    if (limit.region >= roots.size() || limit.region >= baseline.region_events.size() ||
        roots[limit.region] != limit.region ||
        !IsInCoreType(graph.regions[limit.region].function->func_type_)) {
      return;
    }
    // A hidden reservation can exist without a visible borrowed SSA result.
    // Dropping its limit requires target-owned confinement evidence.
    if (!limit.fixed_reservation && !limit.external_storage_is_local) return;
    pinned[limit.region] =
        pinned[limit.region] || !limit.fixed_reservation ||
        std::binary_search(baseline.unknown_scratch.begin(), baseline.unknown_scratch.end(), limit.region);
    indexes.emplace(std::pair{limit.region, limit.space}, index);
  }
  const auto deferred_minimums = DeferredAllocationMinimums(graph, baseline, indexes, backend);
  std::vector<std::vector<Allocation>> minimums(constraints.limits.size());
  for (BufferId backing = 0; backing < baseline.storage.size(); ++backing) {
    const auto& storage = baseline.storage[backing];
    if (!storage.space || storage.region >= roots.size() || storage.region >= baseline.region_events.size() ||
        storage.first > storage.last || storage.last >= baseline.region_events[storage.region]) {
      return;
    }
    const auto found = indexes.find({storage.region, *storage.space});
    if (found == indexes.end() || constraints.limits[found->second].CoversExternalBacking(storage)) continue;
    const auto lower_bound = storage.bytes ? storage.bytes : deferred_minimums[backing];
    // A missing ordinary owner or uncovered receipt must still fail the
    // checked capacity test, even if another allocation would pin this root.
    if (!lower_bound) {
      if (!constraints.limits[found->second].external_storage_is_local ||
          !storage.HasExternalBacking(storage.external_backing)) {
        return;
      }
      // Known local but unmatched external backing prevents changes in
      // this domain. Its unproved bytes contribute no certified minimum.
      pinned[storage.region] = true;
      continue;
    }
    minimums[found->second].push_back({storage.first, storage.last, *lower_bound, 0, {}});
    if (!storage.bytes || storage.unbounded_stage_storage) pinned[storage.region] = true;
  }
  if (std::none_of(pinned.begin(), pinned.end(), [](bool pin) { return pin; }) ||
      std::none_of(constraints.limits.begin(), constraints.limits.end(),
                   [&](const auto& limit) { return !pinned[limit.region]; })) {
    return;
  }

  for (size_t index = 0; index < constraints.limits.size(); ++index) {
    const auto& limit = constraints.limits[index];
    if (pinned[limit.region] && (!constraints.independent_roots[limit.region] ||
                                 !CanLeaveOrdinaryStorageUnchecked(baseline.region_events[limit.region],
                                                                   std::move(minimums[index]), limit))) {
      return;
    }
  }
  constraints.RestrictToOrdinaryRoots(instance, pinned);
  auto& limits = constraints.limits;
  limits.erase(
      std::remove_if(limits.begin(), limits.end(), [&](const auto& limit) { return pinned[limit.region]; }),
      limits.end());
}

LayoutMemoryConstraints DescribeLayoutMemory(const LayoutInstance& instance, const backend::Backend& backend,
                                             MemoryDescription description) {
  if (!instance.Baseline()) return {};
  const auto& graph = instance.Analysis();
  const auto& numeric = instance.Numeric();
  // Ordinary resolution supplies the physical region at each insertion
  // site. Missing anchors use an invalid region so capacity cannot pass.
  std::vector<RegionId> domains(graph.sites.size(), graph.regions.size());
  const auto& baseline = instance.OrdinaryPlan();
  for (const auto& event : baseline.events) domains[event.anchor] = event.region;

  // Compare every available binding against the ordinary one to find the
  // allocation domains that need a physical reservation and lifetime check.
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
  for (size_t copy = 0; copy < instance.PhysicalCopyCount(); ++copy) {
    const auto& binding = instance.CopyPlacementFor(copy);
    const auto domain = domains[binding.placement.after];
    const auto [value, from, to] = binding.conversion;
    affected.emplace(domain, instance.Layouts(value)[from]->space);
    affected.emplace(domain, instance.Layouts(value)[to]->space);
    for (const auto& temporary : *instance.CopyRecipeFor(copy).temporaries)
      affected.emplace(domain, temporary.space);
  }
  LayoutMemoryConstraints constraints;
  auto& limits = constraints.limits;
  limits.reserve(affected.size());
  ExternalStorageIndex inventory(graph);
  constraints.roots = inventory.Roots();
  const auto* target = backend.GetExtension<backend::LayoutImplementation>();
  for (const auto& [region, space] : affected) {
    const auto budget = description == MemoryDescription::Reservations ? 0 : backend.GetMemSize(space);
    MemoryLimit limit{region, space, budget};
    if (target) {
      const auto& reserve = inventory.Reservation(*target, region, space);
      limit.fixed_reservation = reserve.bytes;
      limit.covered_external_backings.insert(reserve.covered_backings.begin(),
                                             reserve.covered_backings.end());
      limit.external_storage_is_local = reserve.domain_local;
    }
    limits.push_back(std::move(limit));
  }
  if (description == MemoryDescription::Constraints) {
    constraints.independent_roots = IndependentAllocationRoots(graph, baseline, constraints);
    PinUnprovedDomains(constraints, instance, baseline, backend);
  }
  return constraints;
}

}  // namespace

std::vector<MemoryLimit> LayoutMemoryLimits(const LayoutInstance& instance, const backend::Backend& backend) {
  return DescribeLayoutMemory(instance, backend, MemoryDescription::Limits).limits;
}

LayoutMemoryConstraints BuildLayoutMemoryConstraints(const LayoutInstance& instance,
                                                     const backend::Backend& backend) {
  return DescribeLayoutMemory(instance, backend, MemoryDescription::Constraints);
}

void LayoutMemoryConstraints::RestrictToOrdinaryRoots(const LayoutInstance& instance,
                                                      const std::vector<bool>& pinned_roots) {
  const auto& graph = instance.Analysis();
  pinned_sites.resize(graph.sites.size());
  for (SiteId id = 0; id < graph.sites.size(); ++id) {
    pinned_sites[id] = pinned_sites[id] || pinned_roots[roots[graph.sites[id].region]];
  }
  auto& problem = restricted ? *restricted : restricted.emplace(instance.Numeric());
  for (OpId op = 0; op < instance.Sites().size(); ++op) {
    if (!pinned_sites[instance.Sites()[op].site]) continue;
    auto& choices = problem.operations[op].choices;
    for (size_t i = 0; i < choices.size(); ++i) {
      if (i != (*instance.Baseline())[op]) choices[i].incompatible = true;
    }
  }
  for (size_t index = 0; index < instance.Copies().size(); ++index) {
    const auto& binding = instance.Copies()[index];
    const auto& [value, source, target] = binding.conversion;
    if (!pinned_sites[binding.placement.after] || source == target || instance.HasOrdinaryCopy(index))
      continue;
    auto& numeric = problem.values[value];
    if (numeric.forbidden_targets.empty()) numeric.forbidden_targets.resize(numeric.boundary_counts.size());
    numeric.forbidden_targets[source] |= uint64_t{1} << target;
  }
}

bool LayoutMemoryConstraints::RespectsPinnedDomains(const LayoutInstance& instance,
                                                    const SelectedPlan& plan) const {
  if (pinned_sites.empty()) return true;
  if (plan.error != SolveError::None) return false;
  for (OpId op = 0; op < instance.Sites().size(); ++op) {
    if (pinned_sites[instance.Sites()[op].site] && plan.choices[op] != (*instance.Baseline())[op])
      return false;
  }
  const auto pinned_copy = [&](const PlanCopy& copy) {
    return pinned_sites[instance.CopyPlacementFor(copy.binding).placement.after];
  };
  const auto expected = std::count_if(instance.OrdinaryPlan().copies.begin(),
                                      instance.OrdinaryPlan().copies.end(), pinned_copy);
  std::unordered_set<size_t> actual;
  for (const auto& copy : plan.copies) {
    if (pinned_copy(copy) && (!instance.IsOrdinaryCopy(copy) || !actual.insert(copy.binding).second)) {
      return false;
    }
  }
  return actual.size() == static_cast<size_t>(expected);
}

bool CheckLayoutAssignment(const LayoutInstance& instance, const SelectedPlan& plan,
                           const LayoutMemoryConstraints& constraints) {
  if (plan.error != SolveError::None || !constraints.RespectsPinnedDomains(instance, plan)) return false;
  detail::IndexedProblem numeric;
  if (numeric.Build(constraints.Numeric(instance)) != SolveError::None || !numeric.Contains(plan.choices)) {
    return false;
  }
  const auto score = detail::IncrementalState(numeric, plan.choices).SearchCost();
  if (score.violations != 0 || !std::isfinite(score.cycles)) return false;
  for (const auto& memory : plan.MemoryRegions(constraints.limits)) {
    if (CheckCapacity(memory).error != SolveError::None) return false;
  }
  return true;
}

LayoutSolverResult SolveLayout(const LayoutInstance& instance, const backend::Backend& backend) {
  const auto constraints = BuildLayoutMemoryConstraints(instance, backend);
  return SolveLayout(instance, constraints.Numeric(instance), constraints);
}

LayoutSolverResult SolveLayout(const LayoutInstance& instance, const Problem& problem,
                               const LayoutMemoryConstraints& constraints, LayoutSolverConfig config) {
  if (!instance.Baseline()) {
    LayoutSolverResult result;
    result.error = SolveError::InvalidAssignment;
    return result;
  }
  const auto memory = [&](const Assignment& choices) {
    if (choices == *instance.Baseline() &&
        constraints.RespectsPinnedDomains(instance, instance.OrdinaryPlan())) {
      return instance.OrdinaryPlan().MemoryRegions(constraints.limits);
    }
    auto plan = instance.Resolve(choices);
    if (!constraints.RespectsPinnedDomains(instance, plan)) plan.error = SolveError::InvalidLifetime;
    return plan.MemoryRegions(constraints.limits);
  };
  config.collect_treewidth_stats = false;
  return SolveWithCapacity(problem, memory, config, Algorithm::Auto, instance.Baseline(),
                           instance.Baseline());
}

}  // namespace pypto::ir::auto_layout
