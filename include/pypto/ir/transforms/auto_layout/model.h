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

#ifndef PYPTO_IR_TRANSFORMS_AUTO_LAYOUT_MODEL_H_
#define PYPTO_IR_TRANSFORMS_AUTO_LAYOUT_MODEL_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_l0_spec.h"
#include "pypto/backend/ascend/ascend_layout_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/operation_cost.h"
#include "pypto/core/dtype.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {
namespace auto_layout {

/// Unified value layout descriptor covering both GM TensorLayout and on-chip TileLayoutDesc.
struct LayoutSpec {
  enum class Kind : uint8_t {
    kTensor = 0,
    kTile = 1,
  };

  Kind kind = Kind::kTensor;
  TensorLayout tensor_layout = TensorLayout::ND;
  TileLayout blayout = TileLayout::row_major;
  TileLayout slayout = TileLayout::none_box;
  int32_t fractal = 512;
  std::string tag;
  CompactMode compact = CompactMode::null;

  static LayoutSpec Tensor(TensorLayout layout) {
    LayoutSpec spec;
    spec.kind = Kind::kTensor;
    spec.tensor_layout = layout;
    return spec;
  }

  static LayoutSpec ND() { return Tensor(TensorLayout::ND); }
  static LayoutSpec DN() { return Tensor(TensorLayout::DN); }
  static LayoutSpec NZ() { return Tensor(TensorLayout::NZ); }

  static LayoutSpec Tile(TileLayout blayout, TileLayout slayout, int32_t fractal = 512,
                         std::string tag = "") {
    LayoutSpec spec;
    spec.kind = Kind::kTile;
    spec.blayout = blayout;
    spec.slayout = slayout;
    spec.fractal = fractal;
    spec.tag = std::move(tag);
    return spec;
  }

  static LayoutSpec RowMajorFlat() { return Tile(TileLayout::row_major, TileLayout::none_box, 512); }
  static LayoutSpec ColMajorFlat() { return Tile(TileLayout::col_major, TileLayout::none_box, 512); }
  static LayoutSpec RowBcastFlat() {
    return Tile(TileLayout::row_major, TileLayout::none_box, 512, "row_bcast");
  }
  static LayoutSpec FractalNZ() { return Tile(TileLayout::col_major, TileLayout::row_major, 512); }
  static LayoutSpec FractalNZRowPlusOne() {
    auto spec = FractalNZ();
    spec.compact = CompactMode::row_plus_one;
    return spec;
  }
  [[nodiscard]] bool IsVecToMatNz() const { return *this == FractalNZ() || *this == FractalNZRowPlusOne(); }
  static LayoutSpec FractalZN() { return Tile(TileLayout::row_major, TileLayout::col_major, 512); }
  static LayoutSpec FractalAccNZ() { return Tile(TileLayout::col_major, TileLayout::row_major, 1024); }

  [[nodiscard]] bool IsTensor() const { return kind == Kind::kTensor; }
  [[nodiscard]] bool IsTile() const { return kind == Kind::kTile; }
  [[nodiscard]] std::string ShortName() const;

  bool operator==(const LayoutSpec& other) const;
  bool operator!=(const LayoutSpec& other) const { return !(*this == other); }
  bool operator<(const LayoutSpec& other) const;
};

struct LayoutSpecHash {
  size_t operator()(const LayoutSpec& spec) const noexcept;
};

struct LayoutPairHash {
  size_t operator()(const std::pair<LayoutSpec, LayoutSpec>& p) const noexcept;
};

/// Return the number of elements in one 32-byte fractal C0 line (`256 / dtype.GetBit()`).
/// Rejects sub-byte dtypes (such as BOOL or INT4) and non-divisible widths with `pypto::ValueError`.
int C0Elements(DataType dtype);

/// Non-throwing variant of `C0Elements`; returns `std::nullopt` for unsupported dtypes.
std::optional<int> TryC0Elements(DataType dtype);

/// Whole-byte element width (`1` for BOOL/byte dtypes, `0` for packed sub-byte nibbles).
int DTypeByteWidthSafe(DataType dtype);

/// Whole-byte element width; throws `pypto::ValueError` if `dtype` is sub-byte (< 8 bits storage).
int DTypeByteWidth(DataType dtype);

/// Whether two layouts differ only in the contiguous axis of a flat Vec tile.
bool IsFlatVecTransposePair(const LayoutSpec& source, const LayoutSpec& destination);

/// Check whether a logical 2D `[R, C]` or 3D `[B, R, C]` shape can be blocked as `TensorLayout::NZ`.
bool IsNzCompatibleShape(const std::vector<int64_t>& shape, DataType dtype);

/// A GM tensor (`DDR`) or on-chip tile (`Mat`/`Vec`/`Left`/`Right`/`Acc`) value in a layout problem.
struct ValueNode {
  std::string name;
  std::vector<int64_t> shape;
  DataType dtype = DataType::FP16;
  MemorySpace memory_space = MemorySpace::DDR;
  LayoutSpec current_layout = LayoutSpec::ND();
  std::vector<LayoutSpec> admissible_layouts;
  std::optional<std::string> producer_op_id;
  bool is_reusable_weight = false;
  bool is_external_output = false;
  /// A Vec subview whose source pitch requires a larger physical PTO tile shape.
  bool is_strided_subview = false;
  // Free Vec bytes at the producer, where shared conversions are materialized.
  std::optional<uint64_t> vec_conversion_headroom;
  // TTRANS reads a full dense valid rectangle. A CM-to-RM conversion first
  // takes a transpose view, which the backend only supports on a whole tile.
  bool has_dense_vec_span = true;
  bool is_vec_slice = false;
  /// Activation count at the writer's insertion site when it differs from the defining op's count.
  std::optional<int64_t> conversion_invocations;
  // Conversion pairs penalized in a capacity-repair solve.
  std::vector<std::pair<LayoutSpec, LayoutSpec>> blocked_vec_conversions;
  // The loader explicitly offers to supply this read-only entry input in NZ.
  bool is_named_nz_input = false;
  // A write through a tile or any of its aliases prevents cached copies.
  bool has_mutable_vec_backing = false;

  // An eligible Vec-to-Mat consumer can materialize a separate NZ copy of this backing.
  backend::NzHandoffPitches vec_to_mat_repack_pitches{};
  // Fresh, full FIFO storage can be repacked even when its pad value
  // prevents changing the descriptor of a generic Vec transpose.
  bool has_full_fifo_repack_span = false;
  // All consumers in this handoff group share one copy. The ranking compares complete
  // routes and supplies no independent cycle price for this common repack.
  std::optional<CompactMode> preferred_shared_repack;
  // All readers belong to the same native producer group, when proven.
  size_t shared_vec_to_mat_readers = 0;
  // A set_validshape may have changed the active descriptor through this backing.
  bool has_mutated_vec_validity = false;

  [[nodiscard]] int64_t NumElements() const;
  [[nodiscard]] int64_t ByteSize() const;
  [[nodiscard]] int64_t PhysicalVecByteSize(const LayoutSpec& layout) const;
};

struct VecConversionStorage {
  uint64_t destination_bytes;
  uint64_t scratch_bytes;
};

enum class VecToMatPriceSource : uint8_t {
  Unspecified,
  ForcedProbe,
  DeviceRegisterRanking,
  UnpricedRegisterTie,
  DeviceRepackRanking,
  ExtrapolatedSingleUseModel,
  SingleUseModel,
  CalibratedInsert,
  EstimatedTransfer,
  EstimatedTransferCalibratedRepack,
  EstimatedTransferRepack,
  SamePitchNativeEstimate,
  CalibratedInsertRegisterStore,
  ProbePriceOverride,
  CalibratedProducerContrast,
};

// Secondary evidence orders equal-price recipes. It never supplies cycles
// and can be outweighed by a different layout assignment or UB capacity.
enum class VecToMatTieBreak : uint8_t {
  None,
  PaddedSplitRepack,
  SamePitchRegister,
  SamePitchNative,
  InterpolatedRegister,
  InterpolatedNative,
  PaddedRegister,
};

enum class RhsTransposeRoute { None, VecTranspose, MatView };

/// One legal input/output layout configuration for an IR operation.
struct OperatorConfig {
  std::string op_id;
  std::string op_name;
  std::vector<LayoutSpec> input_layouts;
  LayoutSpec output_layout = LayoutSpec::ND();
  double op_cost_cycles = 0.0;
  std::string notes;
  // A read of mutable storage can convert privately at the operation. The
  // indexed input layout still describes the original backing, and this pair
  // describes the operand index and the layout read by the instruction. Entries
  // may appear in any order.
  std::vector<std::pair<size_t, LayoutSpec>> local_vec_conversions = {};
  // A load may need its GM layout's native Vec representation before copying
  // into the layout used by the mutable result and its aliases.
  std::optional<LayoutSpec> local_vec_load_layout = std::nullopt;

  // Input slot whose selected representation must reach the native handoff.
  std::optional<size_t> vec_to_mat_source = std::nullopt;
  // The sole register producer writes the selected NZ representation directly
  // into its private backing. No standalone Vec conversion is materialized.
  bool vec_to_mat_register_producer = false;
  // For a direct padded write, the allocation grows from its definition
  // through the sole handoff. The start is an event in the Vec memory region.
  std::optional<size_t> register_padding_begin = std::nullopt;
  // Portion of op_cost_cycles paid on each invocation even on an L2 reread.
  double issue_cycles = 0.0;
  // Fusing this consumer with its producer requires the input's actual source
  // layout. A conversion between the operations cannot implement this recipe.
  std::optional<size_t> required_source_input = std::nullopt;
  // Preserve the original route estimate when device evidence orders a tie.
  VecToMatPriceSource vec_to_mat_price_source = VecToMatPriceSource::Unspecified;
  VecToMatTieBreak vec_to_mat_tie_break = VecToMatTieBreak::None;
  // Temporary extraction-only binding to owned pricing components. It follows
  // the candidate through pruning and is cleared after pricing.
  std::optional<size_t> price_recipe_index = std::nullopt;
  // A physical Vec transpose and a Mat view can have identical external layouts.
  RhsTransposeRoute rhs_transpose = RhsTransposeRoute::None;
  // Peak additional UB storage private to this implementation of the operation.
  uint64_t private_vec_bytes = 0;
  // Some consumers require a physical source layout before a conversion.
  // Defaults to the demanded input layout when required_source_input is set.
  std::optional<LayoutSpec> required_source_layout = std::nullopt;
  [[nodiscard]] std::optional<LayoutSpec> RequiredSourceLayout() const;
  [[nodiscard]] double RepeatedCost(int64_t invocations, double effective_invocations) const;
  [[nodiscard]] LayoutSpec ExecutionInputLayout(size_t index) const;

  bool operator==(const OperatorConfig& other) const;
  bool operator!=(const OperatorConfig& other) const { return !(*this == other); }
};

// The loop transfers themselves cost no cycles. Their IR uses demand the
// carried layout, and each result has its own conversion insertion site.
inline constexpr char kVecLoopInitOp[] = "control.vec_loop_init";
inline constexpr char kVecLoopYieldOp[] = "control.vec_loop_yield";

/// An operation node in a layout problem instance.
struct OperationNode {
  std::string op_id;
  std::string op_name;
  std::vector<std::string> inputs;
  std::string output;
  int64_t invocations = 1;
  std::vector<OperatorConfig> configs;
  // Per forward, across the projected matrices and devices that can read them.
  std::optional<double> projected_mte2_source_bytes = std::nullopt;
  // Present for Mat loads whose transferred partition differs from the allocated tile.
  std::optional<int64_t> mte2_partition_bytes = std::nullopt;
};

/// Calibratable analytical cost model for GM, L1 (`Mat`), UB (`Vec`), and L0 (`Left`/`Right`/`Acc`).
struct LayoutCostModel {
  int64_t expected_uses = 1;
  // Compile-time topology for named HOST inputs. It also proves that a
  // whole matrix forwarded by HOST can use one resident device allocation.
  std::optional<int64_t> host_world_size;
  // Bind the target once during extraction. Explicit coefficient overrides take
  // precedence over the backend's calibrated defaults.
  void SetBackend(const backend::Backend& target);
  [[nodiscard]] const backend::Backend* GetBackend() const { return backend_; }
  // An explicit experiment takes precedence over the target's optional registry.
  std::shared_ptr<const backend::OperationCostRegistry> operation_cost_override;
  bool record_operation_costs = false;
  bool use_comparable_operation_costs = false;
  [[nodiscard]] bool CollectOperationCosts() const {
    return record_operation_costs || operation_cost_override ||
           (use_comparable_operation_costs && operation_costs_);
  }
  [[nodiscard]] backend::OperationPriceAttempt TryPrice(backend::OperationCostQuery& query) const;
  [[nodiscard]] bool SupportsStridedVecRelayout() const {
    return layout_spec_->supports_strided_vec_relayout;
  }

  // C++ compiler experiments can qualify specific geometries.
  struct VecToMatCalibration {
    std::vector<backend::VecToMatRepackCosts> repacks;
    std::vector<backend::VecToMatInsertCosts> inserts;
    std::vector<backend::VecToMatRegisterStoreCosts> register_stores = {};
  };
  std::optional<VecToMatCalibration> vec_to_mat_override;

  // Test-only compiler probes can fix one legal route even without prices.
  struct VecToMatForce {
    backend::VecToMatProtocol protocol;
    LayoutSpec source;
    bool register_producer = false;
  };
  std::optional<VecToMatForce> vec_to_mat_force;
  [[nodiscard]] bool PlansVecToMat(backend::VecToMatTransfer transfer) const;
  [[nodiscard]] bool PlansAnyVecToMat() const;
  [[nodiscard]] const backend::VecToMatInsertCosts* FindVecToMatInsertCosts(
      backend::VecToMatProtocol protocol, const ValueNode& source, const ValueNode& target,
      int64_t row_offset, int64_t col_offset) const;
  [[nodiscard]] std::optional<double> FindVecToMatRepackCost(const ValueNode& source,
                                                             const LayoutSpec& target) const;
  [[nodiscard]] double EstimateVecToMatRepackCost(const ValueNode& source, const LayoutSpec& target) const;
  [[nodiscard]] std::optional<double> FindVecToMatRegisterStoreCost(int64_t lanes,
                                                                    int64_t block_stride) const;

  // A calibration experiment can replace the target coefficients without changing legality.
  std::optional<backend::GmToMatCostModel> gm_to_mat_override;
  [[nodiscard]] const backend::GmToMatCostModel& GmToMatCosts() const {
    return gm_to_mat_override ? *gm_to_mat_override : layout_spec_->gm_to_mat_costs;
  }
  double mte2_l2_reread_discount = 0.30;
  double mte2_vec_bytes_per_cycle = 192.0;
  double mte2_vec_strided_bytes_per_cycle = 96.0;
  double mte3_vec_bytes_per_cycle = 192.0;
  double mte3_vec_strided_bytes_per_cycle = 96.0;
  double vec_strided_burst_penalty_cycles = 3.0;
  double mte1_l1_to_l0_bytes_per_cycle = 129.7;
  std::optional<double> mte1_l0a_bytes_per_cycle;
  std::optional<double> mte1_l0b_bytes_per_cycle;
  double mte1_transpose_penalty_cycles = 8.0;
  double cube_macs_per_cycle = 4096.0;
  std::optional<double> cube_issue_overhead_cycles;
  std::optional<int> mad_fp32_passes;
  double vec_elements_per_cycle = 128.0;
  double vec_reshape_metadata_cycles = 1.0;
  double vec_transpose_fixed_cycles = 0.0;
  std::optional<double> vec_vbrcb_fixed_cycles;
  std::optional<double> vec_vbrcb_cycles_per_row;
  double vec_row_expand_issue_cycles = 4.0;
  double vec_unsupported_conversion_cycles = 1e12;
  std::optional<double> fixpipe_acc_to_nd_bytes_per_cycle;
  std::optional<double> fixpipe_acc_to_nz_bytes_per_cycle;
  std::optional<double> fixpipe_drain_fixed_cycles;
  std::optional<double> fixpipe_odd_n1_penalty_cycles;
  double gm_pack_bytes_per_cycle = 64.0;
  double gm_pack_fixed_cycles = 120.0;
  double onchip_relayout_bytes_per_cycle = 256.0;
  bool allow_external_input_relayout = false;
  bool allow_external_output_relayout = false;
  bool reselect_internal_layouts = false;
  // Score one forward after the loader prepares named reusable NZ inputs.
  bool steady_state = false;

  void ValidateUseHorizon() const;
  [[nodiscard]] int64_t GmAccessGranularityBytes() const;
  [[nodiscard]] backend::NzMatLoadEncoding GetNzMatLoadEncoding() const;

  [[nodiscard]] bool SupportsAccNzStoreColumns(int64_t columns) const;
  [[nodiscard]] bool SupportsAccNzStore(const ValueNode& src_node, const ValueNode& dst_node) const;
  [[nodiscard]] double EstimateVbrcbCost(int64_t rows) const;

  struct LoadPlan {
    double cycles;
    std::string transfer;
    double issue_cycles = 0.0;
  };
  struct NzLoadAccess {
    int64_t rows;
    int64_t column_blocks;
    int64_t instructions;
  };
  struct LoadAddressing {
    std::string_view transfer;
    std::optional<NzLoadAccess> nz;
  };
  struct LoadPrice {
    double cycles;
    double issue_cycles = 0.0;
  };
  /// Resolve native addressing and legality before evaluating its price.
  [[nodiscard]] std::optional<LoadAddressing> ResolveLoadAddressing(
      const ValueNode& source, const ValueNode& tile, const LayoutSpec& source_layout,
      const LayoutSpec& tile_layout, std::optional<backend::NzMatLoadWindow> nz_window) const;
  [[nodiscard]] LoadPrice EstimateLoadPrice(const ValueNode& source, const ValueNode& tile,
                                            const LayoutSpec& source_layout,
                                            const std::optional<NzLoadAccess>& nz) const;
  [[nodiscard]] std::optional<LoadPlan> PlanLoad(const ValueNode& source, const ValueNode& tile,
                                                 const LayoutSpec& source_layout,
                                                 const LayoutSpec& tile_layout,
                                                 std::optional<backend::NzMatLoadWindow> nz_window) const;
  [[nodiscard]] bool IsValidVecStoreConfig(const ValueNode& src_node, const ValueNode& dst_node,
                                           const LayoutSpec& src_layout, const LayoutSpec& dst_layout) const;
  [[nodiscard]] bool IsValidMoveConfig(const ValueNode& src_node, const ValueNode& dst_node,
                                       const LayoutSpec& src_layout, const LayoutSpec& dst_layout) const;

  [[nodiscard]] double EffectiveMte2LoadMultiplier(double source_bytes, double partition_bytes,
                                                   double per_run_inv) const;
  [[nodiscard]] double EstimateMoveCost(const ValueNode& src_node, const ValueNode& dst_node,
                                        const LayoutSpec& src_layout, const LayoutSpec& dst_layout) const;
  [[nodiscard]] double EstimateMatmulCost(const ValueNode& lhs_node, const ValueNode& rhs_node,
                                          const ValueNode& out_node) const;
  [[nodiscard]] double EstimateStoreCost(const ValueNode& src_node, const ValueNode& dst_node,
                                         const LayoutSpec& dst_layout,
                                         const std::optional<LayoutSpec>& src_layout = std::nullopt) const;
  [[nodiscard]] bool SupportsVecTileConversion(const ValueNode& val_node, const LayoutSpec& src_layout,
                                               const LayoutSpec& dst_layout) const;
  /// Storage sizes for a materializable layout pair, before capacity constraints.
  [[nodiscard]] std::optional<VecConversionStorage> GetVecConversionStorage(
      const ValueNode& val_node, const LayoutSpec& src_layout, const LayoutSpec& dst_layout) const;
  /// Price an already validated, non-identity Vec adapter. The solver checks
  /// private storage at the executing operation, shared storage at the producer.
  [[nodiscard]] double EstimateVecAdapterCost(const ValueNode& value, const LayoutSpec& target) const;
  [[nodiscard]] double EstimateConversionCost(const ValueNode& val_node, const LayoutSpec& src_layout,
                                              const LayoutSpec& dst_layout) const;

 private:
  [[nodiscard]] bool IsValidLoadConfig(const ValueNode& src_node, const ValueNode& dst_node,
                                       const LayoutSpec& src_layout, const LayoutSpec& dst_layout) const;

  const backend::Backend* backend_ = nullptr;
  const backend::OperationCostRegistry* operation_costs_ = nullptr;
  std::string operation_cost_target_;
  const backend::AscendLayoutSpec* layout_spec_ = &backend::kUnconfiguredAscendLayoutSpec;
  backend::AscendL0CostModel l0_costs_ = backend::GetAscend910L0Spec().cost_model;
  int64_t gm_access_granularity_bytes_ = 512;
  // An unbound model has no target-specific instruction width limit.
  std::optional<int> acc_nz_store_max_columns_;
};

using CustomConversionCostMap =
    std::unordered_map<std::string,
                       std::unordered_map<std::pair<LayoutSpec, LayoutSpec>, double, LayoutPairHash>>;

/// Per-invocation charges before any operation-registry adjustment. An
/// indivisible estimate or a proxy for a missing producer price stays in
/// baseline. It is never interpreted as a measured store or repack.
struct VecToMatCost {
  enum class Repack { None, Private, Shared };
  Repack repack = Repack::None;
  double store_cycles = 0;
  double transfer_cycles = 0;
  double repack_cycles = 0;  // Private copies only. Shared copies belong to the conversion graph.
  double baseline_cycles = 0;
  double post_move_cycles = 0;
  // Relative producer cost on the site's comparison scale. Neither a
  // standalone instruction price nor an additional materialized copy.
  double producer_cycles = 0;

  [[nodiscard]] double RouteCycles() const {
    return store_cycles + transfer_cycles + repack_cycles + baseline_cycles + producer_cycles;
  }
  [[nodiscard]] double TotalCycles() const { return RouteCycles() + post_move_cycles; }
};

/// A pricing attempt retained independently of solver and writeback identity.
/// A configuration index refers to the final candidate list. Conversion endpoints
/// are in the original value's coordinates, even when the instruction swaps axes.
struct OperationCostDiagnostic {
  std::string key;
  std::optional<size_t> config_index;
  std::optional<std::pair<LayoutSpec, LayoutSpec>> conversion;
  std::optional<size_t> operand;
  backend::OperationCostQuery query;
  backend::OperationCostScope legacy_scope;
  double legacy_cycles;
  double legacy_issue_cycles;
  double active_cycles;
  backend::OperationPriceAttempt attempt;
  // Only on the handoff record. Split transfer and producer diagnostics
  // describe separate components of this same operator charge.
  std::optional<VecToMatCost> vec_to_mat_cost = std::nullopt;
};

/// Vec pressure events for one kernel call site, indexed by operation and value.
struct VecMemoryRegion {
  struct LoopScope {
    size_t begin;
    size_t end;
    std::optional<size_t> parent;
  };

  // Only authored reservations with resolved ownership and static automatic
  // transports contribute bytes. An unresolved transport never guesses a size.
  enum class PipeStorageKind { None, Unknown, Authored, Automatic };
  struct PipeStorage {
    PipeStorageKind kind = PipeStorageKind::None;
    std::string function;
    int direction_mask = 0;
    int slot_size_bytes = 0;
    int depth = 0;
    int local_depth = 0;
    uint64_t vec_bytes = 0;
    uint64_t mat_bytes = 0;
    uint64_t mandatory_vec_bytes = 0;  // Includes the exact reservation.
  };

  size_t first_operation;
  uint64_t capacity;
  std::vector<size_t> operation_positions;
  std::vector<int64_t> original_bytes;
  std::unordered_map<std::string, size_t> copy_positions;
  std::unordered_map<std::string, size_t> last_uses;
  std::unordered_map<std::string, std::vector<std::string>> backings;
  // Independent allocations that can end before their original consumers when
  // writeback redirects all remaining reads to a shared repack.
  std::unordered_map<std::string, size_t> allocation_definitions;
  std::unordered_map<std::string, size_t> other_uses;
  std::vector<LoopScope> loops;  // In increasing order of body entry.
  PipeStorage pipe_storage;

  struct RhsTransposeLifetime {
    size_t scratch_begin;  // Definition of the private transpose workspace.
    size_t transpose;      // Workspace last use and transposed destination definition.
  };
  // Keyed by local operation index. The Right move is the final pack event.
  std::unordered_map<size_t, RhsTransposeLifetime> rhs_transpose_lifetimes;

  /// A value defined before a loop and read inside it is live through the backedge.
  [[nodiscard]] size_t EffectiveLastUse(size_t definition, size_t last_use) const;
};

/// Complete layout optimization problem instance.
struct LayoutProblemInstance {
  std::unordered_map<std::string, ValueNode> values;
  std::vector<std::string> value_order;
  std::vector<OperationNode> operations;
  LayoutCostModel cost_model;
  /// Optional per-value `(src, dst) -> cost` overrides, in modeled cycles.
  CustomConversionCostMap custom_conversion_costs;
  /// Per-invocation provider bases, set once after extraction and shared by copies
  /// of the instance used for capacity repair. Legality and loader policies still apply.
  std::shared_ptr<const CustomConversionCostMap> frozen_conversion_costs;
  std::vector<OperationCostDiagnostic> operation_cost_diagnostics;
  /// When true (set by `ExtractLayoutInstance`), penalize unmaterializable GM internal conversions and
  /// multi-representation GM inputs so the solver avoids unrewritable assignments.
  bool forbid_unmaterializable_gm_conversions = false;
  std::vector<VecMemoryRegion> vec_memory_regions;

  void AddValue(ValueNode node);
  [[nodiscard]] const ValueNode* FindValue(const std::string& name) const;
  [[nodiscard]] double EstimateConversionCost(const ValueNode& val_node, const LayoutSpec& src_layout,
                                              const LayoutSpec& dst_layout) const;
};

/// Candidate assignment of layouts to values and configurations to operations.
struct LayoutAssignment {
  std::unordered_map<std::string, LayoutSpec> value_layouts;
  std::unordered_map<std::string, OperatorConfig> op_configs;
};

/// Detailed cost evaluation of one `LayoutAssignment` on a `LayoutProblemInstance`.
struct CostBreakdown {
  LayoutAssignment assignment;
  double total_cost_cycles = 0.0;
  double operator_cost_cycles = 0.0;
  double conversion_cost_cycles = 0.0;
  std::unordered_map<std::string, double> per_op_costs;
  std::unordered_map<std::string, double> per_value_conversion_costs;
};

/// Compute operator cost multiplier (invocations * MTE2 L2 reread discount).
double OperatorCostMultiplier(const LayoutProblemInstance& instance, const OperationNode& op);

/// Activation count at the copy insertion site, when a conversion has on-chip placement.
std::optional<int64_t> OnChipConversionInvocations(
    const ValueNode& value, const std::unordered_map<std::string, const OperationNode*>& ops_by_id);

/// Number of shared conversions executed, validating the selected consumer invocation counts.
double ConversionMultiplier(const LayoutProblemInstance& instance, const ValueNode& value,
                            const std::unordered_map<std::string, const OperationNode*>& ops_by_id,
                            const std::vector<int64_t>& conversion_invocations);

/// Whether a conversion can be placed at the source and shared with this consumer.
bool CanShareOnChipConversion(int64_t source_invocations, int64_t consumer_invocations);

/// Evaluate `assignment` under the shared-conversion hyperedge objective.
CostBreakdown EvaluateAssignment(const LayoutProblemInstance& instance, const LayoutAssignment& assignment);

namespace detail {
// Scoring must remain defined for unmaterializable assignments so bounded search
// can compare them and report why its incumbent cannot be written back.
CostBreakdown EvaluateAssignmentForSearch(const LayoutProblemInstance& instance,
                                          const LayoutAssignment& assignment);
}  // namespace detail

}  // namespace auto_layout
}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_TRANSFORMS_AUTO_LAYOUT_MODEL_H_
