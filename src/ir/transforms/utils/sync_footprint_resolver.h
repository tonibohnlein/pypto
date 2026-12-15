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

#ifndef SRC_IR_TRANSFORMS_UTILS_SYNC_FOOTPRINT_RESOLVER_H_
#define SRC_IR_TRANSFORMS_UTILS_SYNC_FOOTPRINT_RESOLVER_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"

namespace pypto::ir {
class BufferRuntimeValidAnalysis;
}

namespace pypto::ir::sync {

// Native scalar flattening needs actual inherited layout provenance.
void RequireBufferSyncScalarLayout(const FunctionPtr& owner);

// Coordinates whose ranges the footprint resolver may request at a call cut.
// Null entries indicate that the call does not supply that coordinate.
std::array<ExprPtr, 2> FootprintRangeOperands(const CallPtr& call);

// Optional closed-program proof for a DMA column in logical elements. Range,
// layout and physical overlap are still established by the footprint resolver.
using OffsetAlignmentQuery = std::function<bool(const ExprPtr&, int64_t)>;

// Canonical storage root shared by Exact and Conservative engines.
struct SyncCanonicalRoot {
  size_t id = 0;  // 1-based; 0 = space wildcard / unproved
  MemorySpace space = MemorySpace::DDR;
  bool placed = false;  // True for constant-addressed local allocations
  int64_t address = 0;  // Physical base byte address
  int64_t bytes = 0;    // Total reservation bytes across all slots
  int64_t slot_count = 1;
  int64_t slot_bytes = 0;
  int64_t rows = 0;
  int64_t columns = 0;
  BufferTypePtr canonical_layout;  // Canonical BufferType (nullptr for Vec byte space / DDR)
  ExprPtr gm_root;                 // Formal Tensor parameter or MemRef::base_ for DDR
  bool touched_by_set_validshape = false;
  // A borrowed root has slot-relative geometry and must never canonicalize
  // with an ordinary placed allocation or another pop's descriptor.
  const Var* peer_borrow = nullptr;
};

enum class SyncViewKind : uint8_t {
  Unknown,         // Unaddressed alloc, unproved slot index, carried/branch handle
  PlacedLocal,     // Direct buffer.alloc / buffer.alloc_multi
  Slot,            // buffer.slot(multi_buf, idx) with proved idx in [0, slot_count)
  VecSubview,      // buffer.subview(vec_parent, (r_off, c_off), [valid]) — chained pitches preserved
  Reshape,         // buffer.reshape(parent) — Vec contiguous or Matrix NZ<->ZN relabel
  ExternalTensor,  // Qualified DDR formal Tensor or plain alias
};

// Periodic two-dimensional byte footprint in a shared physical basis:
// union_{r=0}^{rows-1} [base + r*pitch, base + r*pitch + width).
struct StridedByteFootprint {
  int64_t base = 0;
  int64_t pitch = 0;
  int64_t rows = 1;
  int64_t width = 0;
  bool exact = false;  // True when every byte in the lattice is unconditionally accessed

  std::optional<backend::BufferSyncByteWindow> ByteHull() const;
  bool SameGeometry(const StridedByteFootprint& other) const {
    return base == other.base && pitch == other.pitch && rows == other.rows && width == other.width;
  }
  bool operator==(const StridedByteFootprint& other) const {
    return SameGeometry(other) && exact == other.exact;
  }
  bool operator<(const StridedByteFootprint& other) const {
    return std::tie(base, pitch, rows, width, exact) <
           std::tie(other.base, other.pitch, other.rows, other.width, other.exact);
  }
  static bool MayOverlap(const StridedByteFootprint& a, const StridedByteFootprint& b);
};

// GM transfer coordinates and native byte runs are relative to the same formal descriptor.
struct GmTransferFootprint {
  struct Axis {
    int64_t begin;
    int64_t end;  // Upper bound including transfer extent, exclusive.
    int64_t width;
    int64_t step;  // Congruence of starts, zero for a fixed start.
    int64_t residue;
    auto Fields() const { return std::tie(begin, end, width, step, residue); }
  };

  ExprPtr descriptor;
  Axis rows;
  Axis columns;
  std::optional<MonotoneRowStripe> row_stripe;
  std::optional<StridedByteFootprint> byte_rows;
  auto Fields() const {
    return std::tuple{descriptor, rows.Fields(), columns.Fields(), row_stripe, byte_rows};
  }
  bool operator==(const GmTransferFootprint& other) const { return Fields() == other.Fields(); }
  bool operator<(const GmTransferFootprint& other) const { return Fields() < other.Fields(); }
  bool MayOverlap(const GmTransferFootprint& other) const;
};

// Canonical 2D box footprint in Mat/Left/Right/Acc (after undoing `axis_swapped`).
struct MatrixBoxFootprint {
  size_t root_id = 0;
  int64_t slot_lo = 0;
  int64_t slot_hi = 0;  // Inclusive [slot_lo, slot_hi]
  int64_t row_begin = 0;
  int64_t row_end = 0;  // Half-open [row_begin, row_end) in canonical root coordinates
  int64_t col_begin = 0;
  int64_t col_end = 0;  // Half-open [col_begin, col_end) in canonical root coordinates
  bool exact = false;   // True when box-aligned & single-slot full overwrite/read

  bool SameGeometry(const MatrixBoxFootprint& other) const {
    return root_id == other.root_id && slot_lo == other.slot_lo && slot_hi == other.slot_hi &&
           row_begin == other.row_begin && row_end == other.row_end && col_begin == other.col_begin &&
           col_end == other.col_end;
  }
  bool operator==(const MatrixBoxFootprint& other) const {
    return SameGeometry(other) && exact == other.exact;
  }
  bool operator<(const MatrixBoxFootprint& other) const {
    return std::tie(root_id, slot_lo, slot_hi, row_begin, row_end, col_begin, col_end, exact) <
           std::tie(other.root_id, other.slot_lo, other.slot_hi, other.row_begin, other.row_end,
                    other.col_begin, other.col_end, other.exact);
  }
  static bool MayOverlap(const MatrixBoxFootprint& a, const MatrixBoxFootprint& b,
                         const std::vector<SyncCanonicalRoot>& roots);
};

// An overlap domain can contain multiple native layouts and slot partitions.
// A fiber's integer offsets can be compared only in the same physical basis.
struct IterationFiberBasis {
  enum class Kind : uint8_t { Unknown, VecBytes, SlotPartition, MatrixSlot };
  Kind kind = Kind::Unknown;
  MemorySpace space = MemorySpace::DDR;
  size_t matrix_root = 0;   // Canonical descriptor defining matrix row/column axes.
  int64_t byte_origin = 0;  // Partition base or fixed matrix slot base, within `space`.
  int64_t slot_stride = 0;  // Byte distance between slots in a partition.

  auto Fields() const { return std::tie(kind, space, matrix_root, byte_origin, slot_stride); }
  bool operator==(const IterationFiberBasis& other) const { return Fields() == other.Fields(); }
  bool operator<(const IterationFiberBasis& other) const { return Fields() < other.Fields(); }
};

// Intra-loop iteration fiber wrt an enclosing sequential ForStmt `frame`.
struct IterationFiber {
  enum class Kind : uint8_t { Wildcard, ModularSlot, AffineSlice, CompletedPast };
  Kind kind = Kind::Wildcard;
  const ForStmt* frame = nullptr;
  int64_t modulus = 0;     // ModularSlot: slot = (coeff * iv_norm + offset) mod modulus
  int64_t coeff = 0;       // Step per normalized trip of `frame` (slots or bytes/rows)
  int64_t offset = 0;      // Slot residue, Vec physical byte origin, or Matrix canonical axis origin
  int64_t extent = 0;      // Slice width (1 for ModularSlot)
  uint8_t slice_axis = 0;  // 0 = byte / matrix row, 1 = matrix col
  ExprPtr symbolic_base;
  IterationFiberBasis basis;

  static IterationFiber Wildcard() { return {}; }
  bool HasComparableCoordinates(const IterationFiber& other) const;
  bool MayOverlap(const IterationFiber& other) const;
};

// O(1) per-SSA-handle resolved view provenance.
struct SyncResolvedView {
  SyncViewKind kind = SyncViewKind::Unknown;
  MemorySpace space = MemorySpace::DDR;
  size_t root_id = 0;
  BufferTypePtr type;
  // Conservative invocation-wide 1D byte hull [begin, end) within `space`.
  // Nullopt iff unplaced or unproved slot selector (preserving workspace-separation refusals).
  std::optional<backend::BufferSyncByteWindow> byte_hull;
  int64_t base_byte_offset = 0;  // Static/min byte offset in `space` (Vec) or slot 0
  int64_t row_pitch_bytes = 0;   // Inherited physical row stride in bytes (Vec)
  std::optional<SymbolicIntRange> slot_selector;
  // True only when base_byte_offset is the actual origin on every occurrence.
  bool fixed_vec_origin = false;
  bool axis_swapped = false;         // True when handle views `root_id` through NZ <-> ZN transpose
  bool valid_matrix_coords = false;  // True when handle coordinates map to canonical root_id rows/cols
  bool static_full_valid = false;      // Full static valid_shape & untouched by buffer.set_validshape
  bool dynamic_valid_touched = false;  // True if var or root is mutated by buffer.set_validshape
  // Within-slot geometry for a receive starts at the reserve's first slot.
  // A transport consumer must rebase it using the captured pop occurrence.
  const Var* peer_borrow = nullptr;
  std::optional<backend::BufferSyncByteWindow> peer_reserve;
  std::optional<StridedByteFootprint> vec_lattice;
  std::optional<MatrixBoxFootprint> matrix_box;
  IterationFiber slot_fiber;
  IterationFiber fiber;
  // Original GM formal after only descriptor-preserving SSA aliases.
  ExprPtr gm_descriptor;
};

// Widen a Vec read window for a native instruction whose per-row vector repeat
// reads `granularity_bytes` at a time (e.g. 256 bytes for A2/A3 TCMP).
// Computes last_active_row_start + ceil(row_width_bytes / granularity_bytes) * granularity_bytes
// using checked __int128 arithmetic and verifies the full rounded span fits within
// `ub_capacity`. Shared by both conservative and finite Vec footprint analysis.
backend::BufferSyncByteWindow WidenVecReadWindowForGranularity(
    const SyncResolvedView& view, const backend::BufferSyncByteWindow& hull, int64_t granularity_bytes,
    uint64_t ub_capacity, std::optional<StridedByteFootprint>* vec_lattice = nullptr);

// Within-slot rectangle in canonical matrix axes. Its origin may move with
// an occurrence frame independent of the selected slot's frame.
struct MatrixSubtileFootprint {
  SymbolicIntRange row;
  SymbolicIntRange col;
  int64_t rows;
  int64_t columns;
};

// Unified per-operand payload effect resolved at a call site.
struct ResolvedOperandFootprint {
  MemorySpace space = MemorySpace::DDR;
  bool read = false;
  bool write = false;
  size_t root_id = 0;
  ExprPtr gm_root;
  std::optional<GmTransferFootprint> gm_transfer;
  // Possible touches span all proved visits. A definite overwrite denotes
  // bytes written on every execution of this cut, even when a selector moves.
  std::optional<backend::BufferSyncByteWindow> byte_hull;
  std::optional<backend::BufferSyncByteWindow> definite_overwrite;
  std::optional<StridedByteFootprint> vec_lattice;
  std::optional<MatrixBoxFootprint> matrix_box;
  std::optional<MatrixSubtileFootprint> matrix_subtile;
  IterationFiber slot_fiber;
  IterationFiber fiber;

  // The selected native write covers this whole view on every visit.
  // Unlike definite_overwrite, this remains valid when its slot moves.
  bool writes_full_view = false;

  // Conservative histories currently track one normalized frame per effect.
  // Retain the slot history for a nested slice and use its ranged matrix box
  // to enclose the within-slot coordinates.
  const IterationFiber& HistoryFiber() const {
    return slot_fiber.kind == IterationFiber::Kind::Wildcard ? fiber : slot_fiber;
  }
  bool MayOverlap(const ResolvedOperandFootprint& other, const std::vector<SyncCanonicalRoot>& roots) const;
  // The window must use the same physical byte coordinates as the footprint.
  bool DefinitelyOverwritesWindow(const std::optional<backend::BufferSyncByteWindow>& window) const;
  bool DefinitelyOverwrites(const ResolvedOperandFootprint& other) const;
};

// Every selected data access keeps its original argument index or the physical
// workspace reservation that supplied an implicit native effect.
struct ResolvedBufferAccess {
  std::optional<size_t> argument;
  ResolvedOperandFootprint footprint;
  std::optional<backend::BufferSyncByteWindow> workspace;
};

// Unified storage, view, slot, and subtile resolver shared by
// Exact import (PlacedSyncImport), Conservative dataflow (ConservativeSyncDataflow),
// and PhysicalSyncAllocation (SyncNativeClaims).
class SyncFootprintResolver {
 public:
  explicit SyncFootprintResolver(const FunctionPtr& owner, const SyncControlRangeProver* prover = nullptr,
                                 bool run_scalar_layout_check = true, std::string target = "",
                                 bool resolve_peer_slots = false, OffsetAlignmentQuery aligned_offset = {},
                                 const BufferRuntimeValidAnalysis* runtime_valid = nullptr);

  SyncFootprintResolver(const FunctionPtr& owner, const SyncControlRangeProver* prover,
                        bool run_scalar_layout_check, const backend::Backend& selected,
                        bool resolve_peer_slots = false, OffsetAlignmentQuery aligned_offset = {},
                        const BufferRuntimeValidAnalysis* runtime_valid = nullptr);

  const backend::Backend* SelectedBackend() const { return selected_; }
  const std::vector<SyncCanonicalRoot>& Roots() const { return roots_; }
  const SyncCanonicalRoot* Root(size_t root_id) const;
  const SyncResolvedView* ViewOf(const ExprPtr& expr) const;
  const SyncResolvedView* ViewOf(const Expr* expr) const;
  // Per-destination native normalization. Use only for the selector at its
  // original definition; the caller's payload coordinate remains unchanged.
  ExprPtr NormalizedDirectSlotIndex(const VarPtr& result) const;

  std::optional<backend::BufferSyncByteWindow> ByteHull(const ExprPtr& expr) const;
  std::optional<backend::BufferSyncByteWindow> ExactFullWindow(const ExprPtr& expr) const;
  // The qualified single-row ND TINSERT block-copy footprint. Callers must
  // first qualify native transfer placement for both operands.
  std::optional<backend::BufferSyncByteWindow> ExactVecInsertRowWindow(
      const backend::BufferSyncOperation& operation, size_t argument) const;
  // Validate known operand addresses independently of their byte footprint.
  backend::SelectBacking RequireSelectBacking(const CallPtr& call) const;
  void RequirePayloadPlacement(const backend::BufferSyncOperation& operation) const;
  void RequirePartialSelectPlacement(const CallPtr& call) const;
  void RequireCubePlacement(const CallPtr& call, bool row_stage) const;
  void RequireVecTransferPlacement(const backend::BufferSyncOperation& operation) const;
  void RequireAccReluInsertPlacement(const CallPtr& call) const;
  void RequireWorkspaceSeparation(const backend::BufferSyncOperation& operation) const;

  ResolvedOperandFootprint ResolveOperand(
      const Stmt* cut, const CallPtr& call, size_t arg_idx, BufferAccess mode, MemorySpace space,
      bool disjoint_gm = false, bool peer_slot_relative = false,
      const backend::BufferOperandSyncContract* operand_contract = nullptr,
      const OffsetAlignmentQuery& aligned_offset = {}) const;

  backend::BufferSyncOperation QualifyPayload(const CallPtr& call, FunctionType core,
                                              bool verify_readonly_gm_in_unit = false) const;
  std::vector<ResolvedBufferAccess> ResolvePayload(const Stmt* cut, const backend::BufferSyncOperation& op,
                                                   bool use_gm_roots = false,
                                                   const OffsetAlignmentQuery& aligned_offset = {}) const;

  bool OverlapsDynamicValid(MemorySpace space, const backend::BufferSyncByteWindow& window) const;
  const SyncControlRangeProver& Prover() const { return *prover_; }

 private:
  SyncFootprintResolver(const FunctionPtr& owner, const SyncControlRangeProver* prover,
                        bool run_scalar_layout_check, std::string target, const backend::Backend* selected,
                        bool resolve_peer_slots, OffsetAlignmentQuery aligned_offset,
                        const BufferRuntimeValidAnalysis* runtime_valid);
  void PrescanDynamicValidTargets(const StmtPtr& stmt);
  void WalkFunction(const FunctionPtr& owner);
  void WalkStmt(const StmtPtr& stmt, const FunctionPtr& owner);
  void ResolveAssign(const AssignStmtPtr& assign, const FunctionPtr& owner);
  bool IsDynamicValidTouched(const Expr* expr) const;

  OffsetAlignmentQuery aligned_offset_;
  std::unique_ptr<SyncControlRangeProver> owned_prover_;
  const SyncControlRangeProver* prover_ = nullptr;
  std::string target_;
  const backend::Backend* selected_;
  FunctionType core_ = FunctionType::AIV;
  bool resolve_peer_slots_;
  const BufferRuntimeValidAnalysis* runtime_valid_;

  std::optional<std::map<const Var*, ExprPtr>> normalized_slot_indices_;
  std::vector<SyncCanonicalRoot> roots_;
  std::unordered_map<const Expr*, SyncResolvedView> views_;
  std::unordered_set<const Expr*> subview_backing_;
  std::unordered_map<const Expr*, ExprPtr> gm_roots_;
  std::unordered_map<const Expr*, backend::BufferSyncByteWindow> peer_reserves_;
  std::unordered_set<const Expr*> dynamic_valid_targets_;
  std::unordered_set<MemorySpace> dynamic_valid_unbounded_spaces_;
  // Disjoint half-open windows in increasing physical address order, per memory space.
  std::unordered_map<MemorySpace, std::vector<backend::BufferSyncByteWindow>> dynamic_valid_windows_;
};

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_SYNC_FOOTPRINT_RESOLVER_H_
