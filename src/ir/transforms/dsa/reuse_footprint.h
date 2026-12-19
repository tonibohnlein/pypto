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
#ifndef SRC_IR_TRANSFORMS_DSA_REUSE_FOOTPRINT_H_
#define SRC_IR_TRANSFORMS_DSA_REUSE_FOOTPRINT_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_tile_access.h"
#include "pypto/backend/common/backend.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "pypto/ir/transforms/utils/buffer_view_analysis.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/physical_access.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/dsa/reuse_access_contracts.h"
#include "src/ir/transforms/dsa/reuse_access_facts.h"
#include "src/ir/transforms/dsa/reuse_execution_order.h"

namespace pypto::ir::dsa_adapter::reuse_access {

using StaticRectangle = std::array<int64_t, 2>;

std::vector<std::optional<int64_t>> ShapeEvidence(const std::vector<ExprPtr>& shape);

std::optional<StaticRectangle> GetStaticRectangle(const std::vector<ExprPtr>& shape);

// Only proof kinds used by another analysis need a semantic tag. The text
// describes the result to the user and never determines eligibility.
enum class OperandProof : uint8_t { None, AlternatingGatherResult };

struct OperandFootprint {
  physical::AccessBounds bounds;
  const char* reason = "";
  OperandProof proof = OperandProof::None;

  [[nodiscard]] ReusePhysicalFootprint Describe() const {
    return {bounds.logical_valid_rows, bounds.must, bounds.may,
            proof == OperandProof::AlternatingGatherResult ? "proved_alternating_gather_result" : reason};
  }
};

// The offset may be dynamic. Callers must still prove zero origin in
// their own execution domain before treating the value as a whole root.
MemRefPtr SingleVecStorage(const ExprPtr& value);
bool HasPlainVecLayout(const TileTypePtr& tile, bool allow_pad = false);

enum class ReloadDependency { Unknown, UnknownAlias, VersionOnly, SameWindow };
ReloadDependency ClassifyStoreReload(const CallPtr& store, const VarPtr& version, const CallPtr& load,
                                     const VarPtr& result);

// The key only selects a candidate. Completion also requires equal origins,
// compatible descriptors and the same exact nonempty GM byte window.
const Var* GmStorageKey(const ExprPtr& value);
CompletionProof ProveStoreReloadCompletion(const CallPtr& store, const VarPtr& version, const CallPtr& load,
                                           const VarPtr& load_result);

std::optional<int64_t> ConstantValue(const ExprPtr& value);
bool IsWholeDenseVecView(const VarPtr& value, uint64_t allocation_bytes, const BufferViewAnalysis& views);

class TransferViewAnalysis : public BufferViewAnalysis {
 public:
  explicit TransferViewAnalysis(const StmtPtr& body) { VisitStmt(body); }

  ExprPtr DefinitionOf(const VarPtr& value) const {
    const auto it = definitions_.find(value.get());
    return it == definitions_.end() ? nullptr : it->second;
  }

  bool AllowsStaticValidity(const Var* base, StaticRectangle valid, bool is_window) const {
    const auto it = valid_shape_updates_.find(base);
    return it == valid_shape_updates_.end() || (!is_window && it->second == valid);
  }

 protected:
  void VisitStmt_(const AssignStmtPtr& assign) override {
    definitions_.emplace(assign->var_.get(), assign->value_);
    RecordValidShapeUpdate(assign->value_);
    BufferViewAnalysis::VisitStmt_(assign);
  }

  void VisitStmt_(const EvalStmtPtr& eval) override {
    RecordValidShapeUpdate(eval->expr_);
    IRVisitor::VisitStmt_(eval);
  }

 private:
  void RecordValidShapeUpdate(const ExprPtr& expression) {
    const auto call = As<Call>(expression);
    if (!IsOp(call, "tile.set_validshape") || call->args_.size() != 3) return;
    const auto tile = As<TileType>(call->args_[0]->GetType());
    if (!tile || !tile->memref_) return;
    const Var* base = GetDefinedMemRef(tile)->base_.get();
    const auto valid = GetStaticRectangle({call->args_[1], call->args_[2]});
    const auto [it, inserted] = valid_shape_updates_.try_emplace(base, valid);
    if (!inserted && it->second != valid) it->second = std::nullopt;
  }

  std::unordered_map<const Var*, ExprPtr> definitions_;
  // A Tile relabel mutates the native descriptor shared by its SSA aliases.
  // Conflicting or symbolic updates make its static validity unprovable here.
  std::unordered_map<const Var*, std::optional<StaticRectangle>> valid_shape_updates_;
};

struct AccessRange {
  uint64_t offset = 0;
  uint64_t size = 0;
  bool known = false;
  bool full_allocation = false;
};

struct Operand {
  size_t interval;
  VarPtr value;
  const char* position;
  size_t index;
};

struct VectorOperandProof {
  size_t payload_index;
  PayloadCoverage payload_coverage = PayloadCoverage::Unknown;
  bool whole_result = false;

  // Coverage describes the allocation-level operand proof. In particular,
  // bounded gather payload is not an exact physical lane map.
  [[nodiscard]] VectorOperandFact ForOperand(const Operand& operand, bool write) const {
    if (write) {
      return {VectorOperandRole::Result, whole_result ? PayloadCoverage::Whole : PayloadCoverage::Unknown};
    }
    if (operand.index != payload_index) return {VectorOperandRole::Descriptor, PayloadCoverage::Unknown};
    return {VectorOperandRole::Payload, payload_coverage};
  }
};

// Per-function view and operand proofs. Root identities come from the plan.
// No traversal order, access frontier or reuse policy participates in a proof.
// Querying a range can build the view index lazily, once per analysis.
class FootprintAnalysis {
 public:
  FootprintAnalysis(const AllocationPlan& plan, const backend::Backend& backend, StmtPtr body,
                    bool buffer_ir_selected);
  const auto& IntervalsByBase() const { return interval_by_base_; }
  std::optional<size_t> FindInterval(const VarPtr& var) const;
  std::optional<ByteSpan> AccumulatorDrain(const Operand& operand, const CallPtr& call,
                                           std::optional<PipeType> pipe) const;
  AccessRange GetAccessRange(const VarPtr& var, size_t interval) const;
  const TransferViewAnalysis& Views() const;
  std::optional<ReuseByteRows> MadWriteBytes(const Operand& operand, const CallPtr& call,
                                             const VarPtr& result) const;
  std::optional<OperandFootprint> DescribePhysicalFootprint(const Operand& operand,
                                                            const AccessEndpoint& endpoint,
                                                            const CallPtr& call, const TileTypePtr& tile,
                                                            std::optional<PipeType> pipe,
                                                            const Occurrence& fact) const;
  const Var* GmRoot(VarPtr value) const;
  bool HasBlockAlignedRows(const VarPtr& value) const;
  backend::TileAccessRule QualifyAccess(const CallPtr& call, const TileTypePtr& tile, const Site& site,
                                        std::optional<PipeType> pipe) const;
  bool HasExactVectorFootprint(const backend::TileAccessRule& rule, const VarPtr& value, size_t interval,
                               bool allow_bf16 = false) const;
  bool HasExactVectorTransform(const CallPtr& call, const Operand& operand, const VarPtr& result,
                               const Occurrence& fact, std::optional<PipeType> pipe);
  std::optional<VectorOverwrite> DescribeVectorOverwrite(const CallPtr& call, const Operand& operand,
                                                         const VarPtr& result, const Occurrence& fact);
  bool HasDenseAbsFootprint(const CallPtr& call, const Operand& operand, const VarPtr& result,
                            AccessKind kind, std::optional<PipeType> pipe);
  std::optional<OperandFootprint> DescribeSpecialOperandFootprint(const CallPtr& call, const Operand& operand,
                                                                  const VarPtr& result,
                                                                  std::optional<PipeType> pipe);
  // Ordinary NZ physical payload. Complete C0 groups share one row set;
  // the last partial group has 32-byte rows and only its valid lanes are known.
  std::optional<std::array<ReuseByteRows, 2>> MatLoadPayload(const CallPtr& call, const Operand& write,
                                                             bool blocked_nz) const;
  std::optional<ReuseByteRows> MatReadFootprint(const CallPtr& call, const Operand& read,
                                                std::optional<StaticRectangle> origin,
                                                const Operand& write) const;
  static bool IsFullyValidTile(const TileTypePtr& tile);
  std::optional<ByteSpan> ContiguousStoreWindow(const VarPtr& source, size_t interval) const;
  // Aligned dense rows or one contiguous physical column, independent of the issuing pipe.
  bool IsWholeAlignedVecView(const VarPtr& tile, uint64_t size) const;
  std::optional<ByteSpan> ContiguousSlice(const VarPtr& value, size_t interval) const;
  std::optional<ByteSpan> ScalarLane(const CallPtr& call, const Operand& operand);
  std::optional<VectorOperandProof> ProveVectorOperandRoles(const CallPtr& call, const VarPtr& result,
                                                            std::optional<PipeType> pipe);
  ExplicitStoreAccess DescribeExplicitStore(const CallPtr& call, const Operand& operand,
                                            std::optional<PipeType> pipe);
  static bool IsProvablyWholeAssemble(const CallPtr& call, const std::vector<VarPtr>& results);
  static ExecutionMemoryAccessEvidence ResolveAccessEvidence(const CallPtr& call,
                                                             const std::vector<VarPtr>& results);

 private:
  static bool IsZeroOffsetTuple(const ExprPtr& expression, size_t expected_rank);
  static bool IsProvablyWholeStore(const CallPtr& call);
  const char* CheckStoreViewChain(const Operand& operand, const VarPtr& root, uint64_t root_origin,
                                  StaticRectangle root_shape, uint64_t pitch, uint64_t element_bytes) const;
  static const char* CheckStorePartition(const CallPtr& call, const TileTypePtr& tile,
                                         const std::optional<StaticRectangle>& valid);
  const char* DescribeStoreFootprint(const Operand& operand, const CallPtr& call, const TileTypePtr& tile,
                                     backend::TileRowSupport support, physical::AccessBounds& result) const;
  std::optional<StaticRectangle> StaticOperandDescriptor(const VarPtr& value, MemorySpace space) const;
  std::optional<ReuseByteRows> AccStoreReadBytes(const Operand& operand, const CallPtr& call,
                                                 const TileTypePtr& tile) const;
  bool IsFullVectorBlockView(const VarPtr& value);
  bool SupportsDenseWrites() const;
  bool UsesDenseVectorOperandContract() const;
  std::pair<std::optional<int64_t>, std::optional<int64_t>> ScalarBounds(const ExprPtr& expr, size_t& budget);
  std::optional<OperandFootprint> DescribeFillpadSource(const CallPtr& call, const Operand& operand,
                                                        const VarPtr& result);
  static std::optional<int> GatherMaskPattern(const CallPtr& call, const TileTypePtr& src,
                                              const TileTypePtr& dst);
  std::optional<OperandFootprint> DescribeAlternatingGatherResult(const CallPtr& call, const Operand& operand,
                                                                  const VarPtr& result);
  std::optional<OperandFootprint> DescribeRowMaxScratch(const CallPtr& call, const Operand& operand,
                                                        const VarPtr& result);
  bool HasDenseVecProvenance(VarPtr value, uint64_t bytes);
  static bool IsProvablyBoundScaleExtract(const CallPtr& call, const std::vector<VarPtr>& results);

  const AllocationPlan& plan_;
  const backend::Backend* backend_;
  StmtPtr body_;
  bool buffer_ir_selected_;

  std::unordered_map<const Var*, size_t> interval_by_base_;

  mutable std::optional<TransferViewAnalysis> views_;
  std::unordered_map<const Var*, bool> dense_vec_provenance_;
  mutable std::unordered_map<const Var*, const Var*> gm_roots_;
};
}  // namespace pypto::ir::dsa_adapter::reuse_access
#endif  // SRC_IR_TRANSFORMS_DSA_REUSE_FOOTPRINT_H_
