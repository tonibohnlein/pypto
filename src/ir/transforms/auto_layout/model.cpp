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

#include "pypto/ir/transforms/auto_layout/model.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_l0_spec.h"
#include "pypto/backend/ascend/ascend_layout_spec.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/storage_size.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {
namespace auto_layout {

namespace {

void HashCombine(size_t& seed, size_t v) noexcept {
  seed ^= v + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
}

bool IsColMajor32BAligned(const std::vector<int64_t>& shape, DataType dtype) {
  const int bpe = DTypeByteWidthSafe(dtype);
  return bpe > 0 && shape.size() == 2 && shape[0] > 1 && (shape[0] * bpe) % 32 == 0;
}

bool ContainsLayout(const std::vector<LayoutSpec>& layouts, const LayoutSpec& target) {
  return std::find(layouts.begin(), layouts.end(), target) != layouts.end();
}

double EstimateVecGmTransferCost(const LayoutCostModel& model, const ValueNode& tile_node,
                                 const ValueNode& gm_node, const LayoutSpec& gm_layout, double contig_bw,
                                 double strided_bw) {
  const double total_bytes = static_cast<double>(tile_node.ByteSize());
  if (tile_node.shape.size() != 2 || gm_node.shape.size() < 2) {
    return total_bytes / contig_bw;
  }
  const int64_t rows = tile_node.shape[tile_node.shape.size() - 2];
  const int64_t cols = tile_node.shape.back();
  const int64_t parent_rows = gm_node.shape[gm_node.shape.size() - 2];
  const int64_t parent_cols = gm_node.shape.back();
  const int bpe = DTypeByteWidth(tile_node.dtype);
  const double gran_b = static_cast<double>(std::max<int64_t>(1, model.GmAccessGranularityBytes()));

  bool strided = false;
  double burst_bytes = 0.0;
  int64_t num_bursts = 0;
  if (gm_layout == LayoutSpec::DN()) {
    strided = rows < parent_rows;
    burst_bytes = static_cast<double>(rows * bpe);
    num_bursts = cols;
  } else if (gm_layout == LayoutSpec::NZ()) {
    const int c0 = C0Elements(tile_node.dtype);
    strided = rows < parent_rows;
    burst_bytes = static_cast<double>(rows * 32);
    num_bursts = std::max<int64_t>(1, cols / c0);
  } else {
    strided = cols < parent_cols;
    burst_bytes = static_cast<double>(cols * bpe);
    num_bursts = rows;
  }
  if (!strided) {
    return total_bytes / contig_bw;
  }
  const double eff_bw = std::min(contig_bw, strided_bw);
  const double penalty = static_cast<double>(num_bursts) * std::max(0.0, (gran_b - burst_bytes) / gran_b) *
                         model.vec_strided_burst_penalty_cycles;
  return (total_bytes / eff_bw) + penalty;
}

}  // namespace

std::string LayoutSpec::ShortName() const {
  if (kind == Kind::kTensor) {
    return TensorLayoutToString(tensor_layout);
  }
  if (tag == "row_bcast") {
    return "flat_row_bcast";
  }
  if (slayout == TileLayout::none_box) {
    return "flat_" + TileLayoutToString(blayout);
  }
  if (fractal == 1024 && blayout == TileLayout::col_major) {
    return "acc_nz_1024";
  }
  if (fractal == 512 && blayout == TileLayout::col_major && slayout == TileLayout::row_major) {
    return compact == CompactMode::row_plus_one ? "fractal_nz_row_plus_one" : "fractal_nz";
  }
  if (fractal == 512 && blayout == TileLayout::row_major && slayout == TileLayout::col_major) {
    return "fractal_zn";
  }
  std::string base =
      TileLayoutToString(blayout) + "/" + TileLayoutToString(slayout) + "/" + std::to_string(fractal);
  if (!tag.empty()) {
    base += "/" + tag;
  }
  return base;
}

bool LayoutSpec::operator==(const LayoutSpec& other) const {
  if (kind != other.kind) {
    return false;
  }
  if (kind == Kind::kTensor) {
    return tensor_layout == other.tensor_layout;
  }
  return blayout == other.blayout && slayout == other.slayout && fractal == other.fractal &&
         tag == other.tag && compact == other.compact;
}

bool LayoutSpec::operator<(const LayoutSpec& other) const {
  if (kind != other.kind) {
    return static_cast<int>(kind) < static_cast<int>(other.kind);
  }
  if (kind == Kind::kTensor) {
    return static_cast<int>(tensor_layout) < static_cast<int>(other.tensor_layout);
  }
  return std::tie(blayout, slayout, fractal, tag, compact) <
         std::tie(other.blayout, other.slayout, other.fractal, other.tag, other.compact);
}

size_t LayoutSpecHash::operator()(const LayoutSpec& spec) const noexcept {
  size_t seed = std::hash<uint8_t>{}(static_cast<uint8_t>(spec.kind));
  if (spec.kind == LayoutSpec::Kind::kTensor) {
    HashCombine(seed, std::hash<int>{}(static_cast<int>(spec.tensor_layout)));
  } else {
    HashCombine(seed, std::hash<int>{}(static_cast<int>(spec.blayout)));
    HashCombine(seed, std::hash<int>{}(static_cast<int>(spec.slayout)));
    HashCombine(seed, std::hash<int32_t>{}(spec.fractal));
    HashCombine(seed, std::hash<std::string>{}(spec.tag));
    HashCombine(seed, std::hash<int>{}(static_cast<int>(spec.compact)));
  }
  return seed;
}

size_t LayoutPairHash::operator()(const std::pair<LayoutSpec, LayoutSpec>& p) const noexcept {
  const LayoutSpecHash hash;
  size_t seed = hash(p.first);
  HashCombine(seed, hash(p.second));
  return seed;
}

std::optional<int> TryC0Elements(DataType dtype) {
  const int bits = static_cast<int>(dtype.GetBit());
  if (bits < 8 || (256 % bits) != 0) {
    return std::nullopt;
  }
  return 256 / bits;
}

int C0Elements(DataType dtype) {
  auto c0 = TryC0Elements(dtype);
  if (!c0.has_value()) {
    throw pypto::ValueError("Unsupported or sub-byte dtype for NZ layout: " + dtype.ToString());
  }
  return *c0;
}

int DTypeByteWidthSafe(DataType dtype) {
  const uint64_t bits = storage_size::GetStorageBitWidth(dtype);
  if (bits < 8 || (bits % 8) != 0) {
    return 0;
  }
  return static_cast<int>(bits / 8);
}

int DTypeByteWidth(DataType dtype) {
  const int width = DTypeByteWidthSafe(dtype);
  if (width <= 0) {
    throw pypto::ValueError("Unsupported or sub-byte dtype for byte width: " + dtype.ToString());
  }
  return width;
}

bool IsFlatVecTransposePair(const LayoutSpec& source, const LayoutSpec& destination) {
  return (source == LayoutSpec::RowMajorFlat() && destination == LayoutSpec::ColMajorFlat()) ||
         (source == LayoutSpec::ColMajorFlat() && destination == LayoutSpec::RowMajorFlat());
}

bool IsNzCompatibleShape(const std::vector<int64_t>& shape, DataType dtype) {
  if (shape.size() != 2 && shape.size() != 3) {
    return false;
  }
  const int64_t rows = shape[shape.size() - 2];
  const int64_t cols = shape.back();
  if (rows <= 0 || cols <= 0) {
    return false;
  }
  const auto c0 = TryC0Elements(dtype);
  if (!c0.has_value()) {
    return false;
  }
  return (rows % 16) == 0 && (cols % *c0) == 0;
}

int64_t ValueNode::NumElements() const {
  // A zero dimension makes the whole footprint zero, regardless of dimension order.
  if (std::find(shape.begin(), shape.end(), 0) != shape.end()) return 0;
  int64_t product = 1;
  for (int64_t extent : shape) {
    if (extent < 0) {
      throw pypto::ValueError("Value '" + name + "' has negative shape extent " + std::to_string(extent));
    }
    if (product > std::numeric_limits<int64_t>::max() / extent) {
      throw pypto::ValueError("Element count for value '" + name + "' exceeds int64_t");
    }
    product *= extent;
  }
  return product;
}

int64_t ValueNode::ByteSize() const {
  const int64_t elements = NumElements();
  if (elements == 0) return 0;
  const uint64_t bits = storage_size::GetStorageBitWidth(dtype);
  // Compute in bytes so a representable size does not overflow in bits.
  if (bits == 4) return elements / 2 + elements % 2;
  const auto bytes_per_element = static_cast<int64_t>(bits / 8);
  if (bytes_per_element == 0 || elements > std::numeric_limits<int64_t>::max() / bytes_per_element) {
    throw pypto::ValueError("Storage size for value '" + name + "' cannot be represented in bytes");
  }
  return elements * bytes_per_element;
}

int64_t ValueNode::PhysicalVecByteSize(const LayoutSpec& layout) const {
  if (layout.compact != CompactMode::row_plus_one) return ByteSize();
  INTERNAL_CHECK(shape.size() == 2 && shape[0] > 0 && shape[1] > 0)
      << "Invalid RowPlusOne Vec NZ storage for '" << name << "'";
  const auto bytes = utils::VecRowPlusOnePhysicalBytes(shape[0], shape[1], dtype);
  CHECK(bytes && *bytes <= std::numeric_limits<int64_t>::max())
      << "RowPlusOne Vec storage size exceeds int64_t for '" << name << "'";
  return static_cast<int64_t>(*bytes);
}

bool OperatorConfig::operator==(const OperatorConfig& other) const {
  return op_id == other.op_id && op_name == other.op_name && input_layouts == other.input_layouts &&
         output_layout == other.output_layout && op_cost_cycles == other.op_cost_cycles &&
         notes == other.notes && local_vec_conversions == other.local_vec_conversions &&
         local_vec_load_layout == other.local_vec_load_layout &&
         vec_to_mat_source == other.vec_to_mat_source && direct_nz_write == other.direct_nz_write &&
         register_padding_begin == other.register_padding_begin && issue_cycles == other.issue_cycles &&
         required_source_input == other.required_source_input && rhs_transpose == other.rhs_transpose &&
         private_vec_bytes == other.private_vec_bytes &&
         required_source_layout == other.required_source_layout && mat_view_pack == other.mat_view_pack;
}

LayoutSpec OperatorConfig::PhysicalHandoffLayout() const {
  INTERNAL_CHECK(vec_to_mat_source && *vec_to_mat_source < input_layouts.size())
      << "Missing or invalid Vec-to-Mat source slot for " << op_id;
  INTERNAL_CHECK(!mat_view_pack || !direct_nz_write)
      << "Mat-view pack and direct NZ write are mutually exclusive for " << op_id;
  if (mat_view_pack) {
    INTERNAL_CHECK(mat_view_pack->pitch.IsVecToMatNz()) << "Invalid Mat-view pack NZ pitch for " << op_id;
    return mat_view_pack->pitch;
  }
  if (!direct_nz_write) return ExecutionInputLayout(*vec_to_mat_source);
  if (*direct_nz_write == NzWritePitch::Plain) return LayoutSpec::FractalNZ();
  INTERNAL_CHECK(*direct_nz_write == NzWritePitch::RowPlusOne) << "Unknown NZ write pitch for " << op_id;
  return LayoutSpec::FractalNZRowPlusOne();
}

void OperatorConfig::ValidateVecToMatHandoff() const {
  if (!direct_nz_write) {
    INTERNAL_CHECK(!register_padding_begin)
        << "Register padding event requires a direct NZ write for " << op_id;
  }
  if (!vec_to_mat_source && !direct_nz_write && !mat_view_pack) return;

  const auto physical = PhysicalHandoffLayout();
  if (mat_view_pack) {
    const auto dn = LayoutSpec::ColMajorFlat();
    INTERNAL_CHECK(input_layouts.size() == 1 && input_layouts.front() == dn &&
                   required_source_input == vec_to_mat_source && RequiredSourceLayout() == dn)
        << "Mat-view pack requires a single DN source for " << op_id;
    const auto destination = mat_view_pack->destination;
    const bool left = destination == MemorySpace::Left;
    INTERNAL_CHECK(left || destination == MemorySpace::Mat || destination == MemorySpace::Right)
        << "Mat-view pack requires a Mat, Left, or Right destination for " << op_id;
    INTERNAL_CHECK(output_layout == (left ? LayoutSpec::FractalNZ() : LayoutSpec::FractalZN()))
        << "Mat-view pack requires " << (left ? "an NZ result" : "a ZN result") << " for " << op_id;
    INTERNAL_CHECK(private_vec_bytes > 0)
        << "Mat-view pack requires a private Vec allocation charge for " << op_id;
    INTERNAL_CHECK(local_vec_conversions.empty())
        << "Mat-view pack cannot also repack its handoff source for " << op_id;
  }
  if (!direct_nz_write) return;
  INTERNAL_CHECK(std::none_of(local_vec_conversions.begin(), local_vec_conversions.end(),
                              [&](const auto& conversion) { return conversion.first == *vec_to_mat_source; }))
      << "Direct NZ write cannot also repack its handoff source for " << op_id;
  INTERNAL_CHECK(register_padding_begin.has_value() == (physical == LayoutSpec::FractalNZRowPlusOne()))
      << "Direct NZ write pitch and padding event disagree for " << op_id;
}

std::optional<LayoutSpec> OperatorConfig::RequiredSourceLayout() const {
  if (!required_source_input) return std::nullopt;
  return required_source_layout.value_or(input_layouts.at(*required_source_input));
}

double OperatorConfig::RepeatedCost(int64_t invocations, double effective_invocations) const {
  return effective_invocations * op_cost_cycles +
         (static_cast<double>(invocations) - effective_invocations) * issue_cycles;
}

LayoutSpec OperatorConfig::ExecutionInputLayout(size_t index) const {
  const auto conversion = std::find_if(local_vec_conversions.begin(), local_vec_conversions.end(),
                                       [index](const auto& entry) { return entry.first == index; });
  return conversion != local_vec_conversions.end() ? conversion->second : input_layouts.at(index);
}

bool LayoutCostModel::SupportsVecToMat(backend::VecToMatTransfer transfer) const {
  return layout_spec_->vec_to_mat.Transfer(transfer).Available();
}

bool LayoutCostModel::SupportsAnyVecToMat() const { return layout_spec_->vec_to_mat.Available(); }

double LayoutCostModel::EstimateVecToMatPanelStrideCost(int64_t panels, int64_t chunks, bool padded) const {
  // Padded pitches stagger the destination panels. The additional cost
  // represents repeated, unstaggered panel addressing inside each store.
  return padded ? 0
                : std::max<int64_t>(0, panels - chunks) * VecToMatAnalyticalCosts().unstaggered_panel_cycles;
}

double LayoutCostModel::EstimateVecToMatPackCost(const ValueNode& source, const LayoutSpec& target) const {
  // TMOV issues one read and store per chunk, including a masked tail.
  // Only logical lanes are written. Reserving a pad row issues no store.
  const int64_t row_bytes = source.shape[1] * DTypeByteWidth(source.dtype);
  const int64_t chunks = (row_bytes + 255) / 256;
  const auto& pack = layout_spec_->pricing.vec_pack;
  if (pack && (source.has_dense_vec_span || source.has_full_fifo_repack_span) && row_bytes % 32 == 0 &&
      target.IsVecToMatNz()) {
    const int64_t panels = row_bytes / 32;
    // A second panel is required for a change of pitch to affect addressing.
    if (panels == 1) return pack->single_panel_setup + source.shape[0];
    if (target.compact == CompactMode::row_plus_one) {
      return pack->padded_setup + source.shape[0] * chunks * pack->padded_chunk_cycles;
    }
    return pack->plain_setup + source.shape[0] * (panels + chunks * pack->plain_chunk_cycles);
  }
  const double addressing =
      EstimateVecToMatPanelStrideCost(row_bytes / 32, chunks, target.compact == CompactMode::row_plus_one);
  const double traffic = 2.0 * chunks * 256 / onchip_relayout_bytes_per_cycle;
  return VecToMatAnalyticalCosts().pack_setup_cycles + source.shape[0] * (traffic + addressing);
}

double LayoutCostModel::EstimateColumnArithmeticCost(const ValueNode& data, const ValueNode& row,
                                                     const ValueNode& output) const {
  const auto& rates = layout_spec_->pricing.column_arithmetic;
  // The dense TColExpandBinOp row loop issues one instruction per register
  // chunk. Emulated 64-bit arithmetic and packed carriers use other recipes.
  if (!rates || data.shape.size() != 2 || data.shape != output.shape || row.shape.size() != 2 ||
      row.shape[0] != 1 || row.shape[1] != data.shape[1] || data.dtype != row.dtype ||
      data.dtype != output.dtype || data.dtype.GetBit() > 32 || data.dtype.GetBit() < 8 ||
      !data.has_dense_vec_span || !row.has_dense_vec_span || !output.has_dense_vec_span) {
    return EstimateVecWorkCost(std::max(data.NumElements(), output.NumElements()));
  }
  const int64_t row_bytes = data.shape[1] * DTypeByteWidth(data.dtype);
  const int64_t chunks = (row_bytes + 255) / 256;
  return rates->fixed_cycles +
         data.shape[0] * (rates->cycles_per_row + (chunks - 1) * rates->cycles_per_extra_chunk);
}

void LayoutCostModel::ValidateUseHorizon() const {
  if (expected_uses < 1) throw pypto::ValueError("AutoLayout expected_uses must be positive");
  if (steady_state && expected_uses != 1) {
    throw pypto::ValueError("AutoLayout steady_state requires expected_uses=1");
  }
}

void LayoutCostModel::SetBackend(const backend::Backend& target) {
  const auto& layout = target.RequireExtension<backend::AscendLayoutSpec>();
  const auto& l0 = target.RequireExtension<backend::AscendL0Spec>();
  const auto& memory = target.RequireExtension<backend::AscendTargetSpec>().memory;
  backend_ = &target;
  layout_spec_ = &layout;
  l0_costs_ = l0.cost_model;
  gm_access_granularity_bytes_ = memory.gm_access_granularity_bytes;
  acc_nz_store_max_columns_ = l0.acc_to_nz_gm_store_max_cols;
}

int64_t LayoutCostModel::GmAccessGranularityBytes() const { return gm_access_granularity_bytes_; }

backend::NzMatLoadEncoding LayoutCostModel::GetNzMatLoadEncoding() const {
  return layout_spec_->nz_mat_load_encoding;
}

bool LayoutCostModel::SupportsAccNzStoreColumns(int64_t columns) const {
  return columns > 0 && (!acc_nz_store_max_columns_ || columns <= *acc_nz_store_max_columns_);
}

bool LayoutCostModel::SupportsAccNzStore(const ValueNode& src_node, const ValueNode& dst_node) const {
  if (dst_node.shape.size() != 2 && dst_node.shape.size() != 3) {
    return false;
  }
  const int64_t rows = dst_node.shape[dst_node.shape.size() - 2];
  const int64_t cols = dst_node.shape.back();
  return src_node.memory_space == MemorySpace::Acc && src_node.shape.size() >= 2 &&
         SupportsAccNzStoreColumns(src_node.shape.back()) &&
         src_node.shape[src_node.shape.size() - 2] == rows && src_node.dtype == DataType::FP32 &&
         dst_node.dtype == DataType::FP32 && (rows % 16) == 0 && (cols % 16) == 0 &&
         IsNzCompatibleShape(dst_node.shape, dst_node.dtype);
}

double LayoutCostModel::EstimateVecWorkCost(int64_t elements) const {
  return static_cast<double>(elements) / vec_elements_per_cycle;
}

double LayoutCostModel::EstimateVecLoopCost(const ValueNode& output, const LayoutSpec& layout,
                                            const backend::VecLoopOp& traversal,
                                            bool allow_static_views) const {
  const auto& rates = layout_spec_->pricing.vec_loop;
  const double fallback = EstimateVecWorkCost(output.NumElements());
  if (!rates || output.dtype != traversal.output_dtype || !output.has_dense_vec_span ||
      output.shape.size() != 2 || output.is_strided_subview || output.is_vec_slice ||
      output.has_mutated_vec_validity) {
    return fallback;
  }
  int64_t rows = output.shape[0];
  int64_t cols = output.shape[1];
  if (traversal.kind == backend::VecLoopKind::kBinary && layout == LayoutSpec::FractalNZ() &&
      IsNzCompatibleShape(output.shape, output.dtype)) {
    // The writer presents the physical NZ allocation as a flat panel matrix.
    const int panel = 32 / DTypeByteWidth(output.dtype);
    rows = output.shape[1] / panel;
    cols = output.shape[0] * panel;
  } else if (layout != LayoutSpec::RowMajorFlat()) {
    return fallback;
  }
  const auto plan = rates->Plan(traversal, rows, cols, allow_static_views);
  return plan ? plan->cycles : fallback;
}

double LayoutCostModel::EstimateVbrcbCost(int64_t rows) const {
  const auto& costs = layout_spec_->pricing.vec_broadcast;
  if (!costs) return 0.0;
  return vec_vbrcb_fixed_cycles.value_or(costs->fixed_cycles) +
         static_cast<double>(rows) * vec_vbrcb_cycles_per_row.value_or(costs->cycles_per_row);
}

bool LayoutCostModel::IsValidLoadConfig(const ValueNode& src_node, const ValueNode& dst_node,
                                        const LayoutSpec& src_layout, const LayoutSpec& dst_layout) const {
  if (src_layout.IsTensor() && IsMxTensorLayout(src_layout.tensor_layout)) {
    return src_layout == src_node.current_layout && dst_layout == dst_node.current_layout &&
           dst_node.memory_space == MemorySpace::Mat;
  }
  if (src_node.dtype.IsPackedFp4() || dst_node.dtype.IsPackedFp4()) {
    return src_layout == src_node.current_layout && dst_layout == dst_node.current_layout;
  }
  if (dst_node.memory_space == MemorySpace::Mat) {
    if (src_layout == src_node.current_layout && src_node.admissible_layouts.size() == 1) {
      return dst_layout == dst_node.current_layout;
    }
    if (src_layout == LayoutSpec::NZ() && !IsNzCompatibleShape(dst_node.shape, dst_node.dtype)) {
      return false;
    }
    return (src_layout == LayoutSpec::ND() || src_layout == LayoutSpec::NZ()) &&
           (dst_layout == dst_node.current_layout);
  }
  if (dst_node.memory_space == MemorySpace::Vec) {
    if (src_layout == LayoutSpec::ND()) {
      return dst_layout == dst_node.current_layout;
    }
    if (src_layout == LayoutSpec::DN()) {
      return dst_layout == LayoutSpec::ColMajorFlat() && src_node.shape.size() == 2 &&
             IsColMajor32BAligned(dst_node.shape, dst_node.dtype);
    }
    if (src_layout == LayoutSpec::NZ()) {
      return dst_layout == LayoutSpec::FractalNZ() &&
             ContainsLayout(dst_node.admissible_layouts, LayoutSpec::FractalNZ()) &&
             IsNzCompatibleShape(dst_node.shape, dst_node.dtype);
    }
    return false;
  }
  return src_layout == LayoutSpec::ND() && dst_layout == dst_node.current_layout;
}

bool LayoutCostModel::IsValidVecStoreConfig(const ValueNode& src_node, const ValueNode& dst_node,
                                            const LayoutSpec& src_layout,
                                            const LayoutSpec& dst_layout) const {
  if (dst_layout.IsTensor() && IsMxTensorLayout(dst_layout.tensor_layout)) {
    const bool is_a = dst_layout.tensor_layout == TensorLayout::MX_A_ZZ;
    const auto order = is_a ? TileLayout::row_major : TileLayout::col_major;
    return dst_layout == dst_node.current_layout && dst_layout.tensor_layout != TensorLayout::MX_A_ND &&
           src_node.dtype == DataType::FP8E8M0 && src_layout == src_node.current_layout &&
           src_layout == LayoutSpec::Tile(order, order, tile_view_semantics::kMXScaleFractal);
  }
  if (src_node.dtype.IsPackedFp4() || dst_node.dtype.IsPackedFp4()) {
    return src_layout == src_node.current_layout && dst_layout == dst_node.current_layout;
  }
  if (src_layout == LayoutSpec::RowBcastFlat()) {
    return false;
  }
  if (src_layout == LayoutSpec::FractalNZ()) {
    return dst_layout == LayoutSpec::NZ() &&
           ContainsLayout(src_node.admissible_layouts, LayoutSpec::FractalNZ()) &&
           IsNzCompatibleShape(src_node.shape, src_node.dtype);
  }
  const bool is_col_vec = src_node.shape.size() == 2 && src_node.shape[1] == 1 && src_node.shape[0] > 1;
  if (src_layout == LayoutSpec::ColMajorFlat()) {
    if (dst_layout == LayoutSpec::DN()) {
      return dst_node.shape.size() == 2 && IsColMajor32BAligned(src_node.shape, src_node.dtype);
    }
    if (dst_layout == LayoutSpec::ND()) {
      return is_col_vec;
    }
    return false;
  }
  if (src_layout == LayoutSpec::RowMajorFlat()) {
    return dst_layout == LayoutSpec::ND() && !is_col_vec;
  }
  return false;
}

bool LayoutCostModel::IsValidMoveConfig(const ValueNode& src_node, const ValueNode& dst_node,
                                        const LayoutSpec& src_layout, const LayoutSpec& dst_layout) const {
  if (!src_layout.IsTile() || !dst_layout.IsTile()) {
    return false;
  }
  if (src_node.dtype.IsPackedFp4() || dst_node.dtype.IsPackedFp4()) {
    // Packed moves can change the carrier shape as well as the layout. The
    // original descriptor pair was validated when the IR call was built.
    if (src_layout != src_node.current_layout || dst_layout != dst_node.current_layout) return false;
    if (src_node.memory_space == MemorySpace::Vec && dst_node.memory_space == MemorySpace::Vec) {
      return src_layout == LayoutSpec::RowMajorFlat() && dst_layout == LayoutSpec::FractalNZ();
    }
    return true;
  }
  if (src_node.memory_space == MemorySpace::Vec && dst_node.memory_space == MemorySpace::Vec &&
      IsFlatVecTransposePair(src_layout, dst_layout)) {
    // Preserve an explicit relayout. New repacking is handled as a separate
    // materialization so the solver can account for its workspace.
    return src_layout == src_node.current_layout && dst_layout == dst_node.current_layout &&
           src_node.dtype == dst_node.dtype && src_node.shape == dst_node.shape &&
           dst_node.has_dense_vec_span && SupportsVecTileConversion(src_node, src_layout, dst_layout);
  }
  if (src_node.memory_space == MemorySpace::Mat && dst_node.memory_space == MemorySpace::Left) {
    return src_layout == src_node.current_layout && dst_layout == dst_node.current_layout;
  }
  if (src_node.memory_space == MemorySpace::Mat && dst_node.memory_space == MemorySpace::Right) {
    return src_layout == src_node.current_layout && dst_layout == dst_node.current_layout;
  }
  return true;
}

double LayoutCostModel::EffectiveMte2LoadMultiplier(double source_bytes, double partition_bytes,
                                                    double per_run_inv) const {
  if (per_run_inv <= 1.0 || mte2_l2_reread_discount >= 1.0) {
    return 1.0;
  }
  const double load_b = per_run_inv * partition_bytes;
  if (load_b <= source_bytes || load_b <= 0.0) {
    return 1.0;
  }
  return (source_bytes + mte2_l2_reread_discount * (load_b - source_bytes)) / load_b;
}

std::optional<LayoutCostModel::LoadAddressing> LayoutCostModel::ResolveLoadAddressing(
    const ValueNode& source, const ValueNode& tile, const LayoutSpec& source_layout,
    const LayoutSpec& tile_layout, std::optional<backend::NzMatLoadWindow> nz_window) const {
  if (!IsValidLoadConfig(source, tile, source_layout, tile_layout)) return std::nullopt;
  if (source_layout.IsTensor() && IsMxTensorLayout(source_layout.tensor_layout) &&
      source_layout.tensor_layout != TensorLayout::MX_A_ND) {
    return LoadAddressing{"packed MX scale", std::nullopt};
  }
  if (source_layout == LayoutSpec::NZ() && tile.memory_space == MemorySpace::Mat) {
    if (!nz_window || tile.shape.size() < 2) return std::nullopt;
    const auto instructions = backend::NzMatLoadInstructions(GetNzMatLoadEncoding(), *nz_window);
    if (!instructions) return std::nullopt;
    // For a symbolic row count the nominal tile height bounds the payload.
    const auto rows = nz_window->valid_rows ? nz_window->valid_rows : tile.shape[tile.shape.size() - 2];
    return LoadAddressing{*instructions == 1 ? "NZ2NZ" : "NZ2NZ split bursts",
                          NzLoadAccess{rows, nz_window->column_blocks, *instructions}};
  }
  if (tile.memory_space != MemorySpace::Mat) {
    if (source_layout == LayoutSpec::NZ()) return LoadAddressing{"NZ2NZ", std::nullopt};
    if (source_layout == LayoutSpec::DN()) return LoadAddressing{"DN2CM", std::nullopt};
    return LoadAddressing{"ND2RM", std::nullopt};
  }
  return LoadAddressing{source_layout == LayoutSpec::DN()                            ? "DN2ZN"
                        : source_layout == LayoutSpec::Tensor(TensorLayout::MX_A_ND) ? "ND-to-MX A scale"
                                                                                     : "ND2NZ",
                        std::nullopt};
}

LayoutCostModel::LoadPrice LayoutCostModel::EstimateLoadPrice(const ValueNode& source, const ValueNode& tile,
                                                              const LayoutSpec& source_layout,
                                                              const std::optional<NzLoadAccess>& nz) const {
  if (source_layout.IsTensor() && IsMxTensorLayout(source_layout.tensor_layout) &&
      source_layout.tensor_layout != TensorLayout::MX_A_ND) {
    // A scale load moves the exponent bytes in the logical partition. Use
    // generic MTE2 bandwidth until scale-specific data is available.
    return {static_cast<double>(tile.ByteSize()) / GmToMatCosts().nd_contiguous_bytes_per_cycle};
  }
  double matrices = 1;
  for (size_t i = 0; i + 2 < tile.shape.size(); ++i) {
    matrices *= static_cast<double>(tile.shape[i]);
  }
  if (source_layout == LayoutSpec::NZ() && tile.memory_space == MemorySpace::Mat) {
    INTERNAL_CHECK(nz.has_value()) << "Missing NZ addressing for '" << source.name << "'";
    // The batch dimensions repeat the resolved load once per matrix.
    const double bytes =
        matrices * static_cast<double>(nz->rows) * static_cast<double>(nz->column_blocks) * 32;
    const double issue_cycles =
        matrices * static_cast<double>(nz->instructions - 1) * GmToMatCosts().nz_extra_burst_cycles;
    return {bytes / GmToMatCosts().nz_bytes_per_cycle + issue_cycles, issue_cycles};
  }
  if (tile.memory_space != MemorySpace::Mat) {
    const double cycles = EstimateVecGmTransferCost(
        *this, tile, source, source_layout, mte2_vec_bytes_per_cycle, mte2_vec_strided_bytes_per_cycle);
    return {cycles};
  }

  const int64_t rows = tile.shape.size() >= 2 ? tile.shape[tile.shape.size() - 2] : 1;
  const int64_t cols = !tile.shape.empty() ? tile.shape.back() : 1;
  const int64_t parent_cols = !source.shape.empty() ? source.shape.back() : cols;
  const int bpe = DTypeByteWidth(tile.dtype);
  const int64_t row_bytes = cols * bpe;
  const double gran_b = static_cast<double>(std::max<int64_t>(1, GmAccessGranularityBytes()));
  const bool strided = cols < parent_cols;
  const double nd_bw =
      strided ? GmToMatCosts().nd_bytes_per_cycle
              : std::max(GmToMatCosts().nd_bytes_per_cycle, GmToMatCosts().nd_contiguous_bytes_per_cycle);
  const int c0 = C0Elements(tile.dtype);
  const int64_t col_blocks = std::max<int64_t>(1, (cols + c0 - 1) / c0);
  const double sub512_penalty = strided
                                    ? static_cast<double>(rows) *
                                          std::max(0.0, (gran_b - static_cast<double>(row_bytes)) / gran_b) *
                                          GmToMatCosts().nd_short_row_penalty_cycles
                                    : 0.0;
  const double cycles = static_cast<double>(tile.ByteSize()) / nd_bw +
                        matrices * (static_cast<double>(rows) * static_cast<double>(col_blocks) *
                                        GmToMatCosts().nd_row_penalty_cycles +
                                    sub512_penalty);
  return {cycles};
}

double LayoutCostModel::EstimateMoveCost(const ValueNode& src_node, const ValueNode& dst_node,
                                         const LayoutSpec& src_layout, const LayoutSpec& dst_layout) const {
  const double total_bytes = static_cast<double>(dst_node.ByteSize());
  if (src_node.memory_space == MemorySpace::Vec && dst_node.memory_space == MemorySpace::Vec) {
    if (IsFlatVecTransposePair(src_layout, dst_layout)) return EstimateVecAdapterCost(src_node, dst_layout);
    const auto& pack = layout_spec_->pricing.vec_pack;
    if (pack && src_layout == LayoutSpec::RowMajorFlat() && dst_layout == LayoutSpec::FractalZN() &&
        src_node.has_dense_vec_span && dst_node.has_dense_vec_span && src_node.dtype == dst_node.dtype &&
        src_node.shape.size() == 2 && src_node.shape == dst_node.shape) {
      // TMOV to ZN uses VGATHER2. Byte payloads use 16-bit indices.
      const int w = DTypeByteWidth(src_node.dtype);
      const int64_t stride = src_node.shape[1] * w;
      if ((w == 1 || w == 2 || w == 4) && src_node.shape[0] * w % 32 == 0 && src_node.shape[1] % 16 == 0) {
        const double period = pack->gather_period_bytes;
        const double conflict = std::gcd(stride, pack->gather_period_bytes) / period;
        return pack->gather_setup + src_node.shape[0] * src_node.shape[1] *
                                        (std::max(w, 2) / 256.0 + (w == 1 ? 0.5 : 0.25) * conflict);
      }
    }
    return total_bytes / onchip_relayout_bytes_per_cycle;
  }
  const auto& fix = layout_spec_->pricing.acc_to_vec;
  if (fix && src_node.memory_space == MemorySpace::Acc && dst_node.memory_space == MemorySpace::Vec &&
      src_node.dtype == dst_node.dtype && DTypeByteWidth(dst_node.dtype) == 4 && dst_node.shape.size() == 2 &&
      src_node.shape == dst_node.shape) {
    // Short active spans scale linearly. Longer spans step by the mode's
    // service width, even when the destination has a larger physical pitch.
    const auto span = [](double extent, int width) {
      return extent <= width / 2 ? extent : std::ceil(extent / width) * width;
    };
    const double rows = static_cast<double>(dst_node.shape[0]);
    const double cols = static_cast<double>(dst_node.shape[1]);
    if (dst_layout == LayoutSpec::RowMajorFlat()) {
      return fix->nd_setup_cycles + rows * span(cols, fix->nd_span_elements) * 4 / fix->bytes_per_cycle;
    }
    if (dst_layout == LayoutSpec::ColMajorFlat()) {
      return fix->dn_setup_cycles + cols * span(rows, fix->dn_span_elements) * 4 / fix->bytes_per_cycle;
    }
    if (dst_layout == LayoutSpec::FractalNZ()) {
      return fix->nz_setup_cycles + total_bytes / fix->bytes_per_cycle;
    }
  }
  // The transpose bit on LOAD_2DV2 does not add a second instruction.
  // Only apply the measured rate to complete operand loads, not submatrix extracts.
  const auto& load = layout_spec_->pricing.matrix_load;
  const bool left = dst_node.memory_space == MemorySpace::Left && dst_layout == LayoutSpec::FractalNZ();
  const bool right = dst_node.memory_space == MemorySpace::Right && dst_layout == LayoutSpec::FractalZN();
  if (load && (left || right) && src_node.memory_space == MemorySpace::Mat &&
      (src_layout == LayoutSpec::FractalNZ() || src_layout == LayoutSpec::FractalZN()) &&
      (src_node.dtype == DataType::FP16 || src_node.dtype == DataType::BF16) &&
      src_node.dtype == dst_node.dtype && src_node.has_dense_matrix_span && dst_node.has_dense_matrix_span &&
      src_node.shape.size() == 2 && src_node.shape == dst_node.shape && src_node.shape[0] % 16 == 0 &&
      src_node.shape[1] % 16 == 0) {
    const auto& rate = left ? mte1_l0a_bytes_per_cycle : mte1_l0b_bytes_per_cycle;
    return load->setup + total_bytes / rate.value_or(load->bytes_per_cycle);
  }
  double bw = mte1_l1_to_l0_bytes_per_cycle;
  if (dst_node.memory_space == MemorySpace::Left) {
    bw = mte1_l0a_bytes_per_cycle.value_or(l0_costs_.bw_l0a);
  } else if (dst_node.memory_space == MemorySpace::Right) {
    bw = mte1_l0b_bytes_per_cycle.value_or(l0_costs_.bw_l0b);
  }
  const double base = total_bytes / bw;
  if (src_layout != dst_layout) {
    return base + mte1_transpose_penalty_cycles;
  }
  return base;
}

double LayoutCostModel::EstimateMatmulCost(const ValueNode& lhs_node, const ValueNode& rhs_node,
                                           const ValueNode& out_node) const {
  const bool packed = lhs_node.dtype.IsPackedFp4();
  const int64_t m_dim =
      packed ? out_node.shape[out_node.shape.size() - 2] : lhs_node.shape[lhs_node.shape.size() - 2];
  const int64_t n_dim = packed ? out_node.shape.back() : rhs_node.shape.back();
  // FP4 L0 tile dimensions are in carriers, and the packed axis depends
  // on the descriptor. Divide payload bytes by the logical output rows
  // to get the number of one-byte carriers per logical K row.
  const int64_t k_dim = packed ? lhs_node.ByteSize() / std::max<int64_t>(m_dim, 1) : lhs_node.shape.back();
  const int bpe = DTypeByteWidth(lhs_node.dtype);
  const int fp32_passes = mad_fp32_passes.value_or(l0_costs_.mad_fp32_passes);
  const int cpr = (bpe == 4) ? std::max(1, fp32_passes) : std::max(1, bpe / 2);
  const int k_fractal = std::max(1, l0_costs_.mad_k_fractal_bytes / bpe);
  const int64_t m = (m_dim + 15) / 16;
  const int64_t n = (n_dim + 15) / 16;
  const bool half = lhs_node.dtype == DataType::FP16 || lhs_node.dtype == DataType::BF16;
  const int64_t long_side =
      half ? std::max({m, n, layout_spec_->pricing.half_mad_min_long_side}) : std::max(m, n);
  const int64_t fractals = std::min(m, n) * long_side * ((k_dim + k_fractal - 1) / k_fractal);
  return cube_issue_overhead_cycles.value_or(l0_costs_.mad_head_cycles) +
         static_cast<double>(cpr) * static_cast<double>(fractals) * (4096.0 / cube_macs_per_cycle);
}

double LayoutCostModel::EstimateStoreCost(const ValueNode& src_node, const ValueNode& dst_node,
                                          const LayoutSpec& dst_layout,
                                          const std::optional<LayoutSpec>& /*src_layout*/) const {
  const double total_bytes = static_cast<double>(src_node.ByteSize());
  if (src_node.memory_space == MemorySpace::Vec) {
    return EstimateVecGmTransferCost(*this, src_node, dst_node, dst_layout, mte3_vec_bytes_per_cycle,
                                     mte3_vec_strided_bytes_per_cycle);
  }
  const bool nz = dst_layout == LayoutSpec::NZ();
  // Without a target-specific NZ measurement, use the complete target ND drain curve.
  const double nd_bw = fixpipe_acc_to_nd_bytes_per_cycle.value_or(l0_costs_.bw_drain);
  const double bw =
      nz ? fixpipe_acc_to_nz_bytes_per_cycle.value_or(l0_costs_.bw_drain_nz.value_or(nd_bw)) : nd_bw;
  const int64_t m_rows = src_node.shape.size() >= 2 ? src_node.shape[src_node.shape.size() - 2] : 1;
  const int64_t n_cols = !src_node.shape.empty() ? src_node.shape.back() : 1;
  const int bpe_c = std::max(1, DTypeByteWidth(src_node.dtype));
  const int64_t n0 = std::max<int64_t>(1, l0_costs_.drain_c0_bytes / bpe_c);
  const int64_t n1 = std::max<int64_t>(1, (n_cols + n0 - 1) / n0);
  int64_t odd_n1 = n1;
  while ((odd_n1 & 1) == 0) {
    odd_n1 >>= 1;
  }
  const double edge_rate = nz && SupportsAccNzStore(src_node, dst_node)
                               ? l0_costs_.drain_penalty_cycles_nz.value_or(l0_costs_.drain_penalty_cycles)
                               : l0_costs_.drain_penalty_cycles;
  const double odd_penalty = static_cast<double>(m_rows) * fixpipe_odd_n1_penalty_cycles.value_or(edge_rate) *
                             static_cast<double>(odd_n1 - 1);
  const bool use_nd_curve = dst_layout == LayoutSpec::ND() || (nz && !l0_costs_.bw_drain_nz);
  const bool drain_overhead = layout_spec_->pricing.models_acc_to_nd_drain_overhead &&
                              src_node.memory_space == MemorySpace::Acc && use_nd_curve;
  const double row_floor = drain_overhead ? static_cast<double>(m_rows) * l0_costs_.drain_row_cycles : 0.0;
  return fixpipe_drain_fixed_cycles.value_or(drain_overhead ? l0_costs_.drain_fixed_cycles : 0.0) +
         std::max(total_bytes / bw, row_floor) + odd_penalty;
}

std::optional<VecConversionStorage> LayoutCostModel::GetVecConversionStorage(
    const ValueNode& val_node, const LayoutSpec& src_layout, const LayoutSpec& dst_layout) const {
  if (val_node.memory_space != MemorySpace::Vec || src_layout == dst_layout || val_node.dtype.IsPackedFp4()) {
    return std::nullopt;
  }
  if (!src_layout.IsTile() || !dst_layout.IsTile()) {
    return std::nullopt;
  }
  // A2/A3 non-Mat TMOV requires identical physical shapes. A strided subview
  // retains its backing pitch in PTOAS, while the writer allocates a compact
  // conversion destination.
  if (val_node.is_strided_subview && !SupportsStridedVecRelayout()) {
    return std::nullopt;
  }
  // Extraction records the supported pitches after checking the backend
  // payload, geometry and endpoint. Layout changes can shorten the source
  // lifetime, so keep the storage check separate from that transfer proof.
  if (layout_spec_->vec_to_mat.Available() && src_layout == LayoutSpec::RowMajorFlat() &&
      dst_layout.IsVecToMatNz() && val_node.vec_to_mat_repack_pitches.Supports(dst_layout.compact) &&
      (val_node.has_dense_vec_span || val_node.has_full_fifo_repack_span) && !val_node.is_strided_subview &&
      !val_node.is_vec_slice && backend::NativeVecToMatPanelColumns(val_node.dtype) &&
      val_node.shape.size() == 2 && IsNzCompatibleShape(val_node.shape, val_node.dtype)) {
    return VecConversionStorage{static_cast<uint64_t>(val_node.PhysicalVecByteSize(dst_layout)), 0};
  }
  if (src_layout.IsVecToMatNz() || dst_layout.IsVecToMatNz()) {
    return std::nullopt;
  }
  if (IsFlatVecTransposePair(src_layout, dst_layout)) {
    // Both contiguous axes must satisfy 32-byte alignment. The conversion
    // emits a TTRANS destination plus separate source-shaped scratch.
    const int bytes = DTypeByteWidthSafe(val_node.dtype);
    if (!backend::SupportsFlatVecTransposeDtype(val_node.dtype) || !val_node.has_dense_vec_span ||
        val_node.is_strided_subview || (src_layout == LayoutSpec::ColMajorFlat() && val_node.is_vec_slice) ||
        !IsColMajor32BAligned(val_node.shape, val_node.dtype) || val_node.shape[1] <= 1 ||
        val_node.shape[1] % (32 / bytes) != 0) {
      return std::nullopt;
    }
    const auto tile_bytes = static_cast<uint64_t>(val_node.ByteSize());
    return VecConversionStorage{tile_bytes, tile_bytes};
  }
  if (dst_layout == LayoutSpec::RowBcastFlat() && src_layout == LayoutSpec::ColMajorFlat() &&
      val_node.shape.size() == 2 && val_node.shape[1] == 1 && val_node.shape[0] > 1 &&
      ContainsLayout(val_node.admissible_layouts, LayoutSpec::RowBcastFlat())) {
    return VecConversionStorage{static_cast<uint64_t>(val_node.shape[0]) * 32, 0};
  }
  return std::nullopt;
}

bool LayoutCostModel::SupportsVecTileConversion(const ValueNode& val_node, const LayoutSpec& src_layout,
                                                const LayoutSpec& dst_layout) const {
  const auto storage = GetVecConversionStorage(val_node, src_layout, dst_layout);
  if (!storage ||
      std::find(val_node.blocked_vec_conversions.begin(), val_node.blocked_vec_conversions.end(),
                std::make_pair(src_layout, dst_layout)) != val_node.blocked_vec_conversions.end()) {
    return false;
  }
  // A shared handoff copy can end the original source's lifetime before
  // later uses. Only the assignment-specific timeline knows that pressure.
  if (dst_layout.IsVecToMatNz() || !val_node.vec_conversion_headroom) return true;
  const auto headroom = *val_node.vec_conversion_headroom;
  return storage->destination_bytes <= headroom &&
         storage->scratch_bytes <= headroom - storage->destination_bytes;
}

double LayoutCostModel::EstimateConversionCost(const ValueNode& val_node, const LayoutSpec& src_layout,
                                               const LayoutSpec& dst_layout) const {
  if (src_layout == dst_layout) {
    return 0.0;
  }
  if (val_node.memory_space == MemorySpace::DDR) {
    return gm_pack_fixed_cycles + static_cast<double>(val_node.ByteSize()) / gm_pack_bytes_per_cycle;
  }
  if (val_node.memory_space == MemorySpace::Vec) {
    if (!SupportsVecTileConversion(val_node, src_layout, dst_layout)) {
      return vec_unsupported_conversion_cycles;
    }
    return EstimateVecAdapterCost(val_node, dst_layout);
  }
  return vec_unsupported_conversion_cycles;
}

double LayoutCostModel::EstimateVecAdapterCost(const ValueNode& val_node,
                                               const LayoutSpec& dst_layout) const {
  INTERNAL_CHECK(val_node.memory_space == MemorySpace::Vec);
  if (dst_layout == LayoutSpec::RowBcastFlat()) {
    const int64_t rows = val_node.shape[0];
    const int c0 = C0Elements(val_node.dtype);
    return vec_row_expand_issue_cycles + EstimateVecWorkCost(rows * c0) + EstimateVbrcbCost(rows);
  }
  if (dst_layout.IsVecToMatNz()) {
    return EstimateVecToMatPackCost(val_node, dst_layout);
  }
  const auto& rates = layout_spec_->pricing.vec_transpose;
  const int bytes = DTypeByteWidthSafe(val_node.dtype);
  if (rates && bytes > 0 && val_node.shape.size() == 2 && !val_node.is_strided_subview &&
      (dst_layout == LayoutSpec::RowMajorFlat() || dst_layout == LayoutSpec::ColMajorFlat())) {
    // Column-to-row starts with a view, so TTRANS sees the reversed shape.
    // A5 scatters wide sources and gathers tall or square ones. The indexed
    // stride is the destination pitch for scatter and source pitch for gather.
    const bool view_first = dst_layout == LayoutSpec::RowMajorFlat();
    const auto rows = val_node.shape[view_first ? 1 : 0];
    const auto cols = val_node.shape[view_first ? 0 : 1];
    const bool scatter = rows < cols;
    const int64_t outer = std::min(rows, cols);
    const int64_t inner = std::max(rows, cols);
    // Byte transposes use 16-bit indices and process half a vector at once.
    const int lanes = 256 / std::max(bytes, 2);
    const double repeats = static_cast<double>(outer) * std::ceil(static_cast<double>(inner) / lanes);
    const auto period = rates->stride_period_bytes;
    const double stride_factor = static_cast<double>(std::gcd(outer * bytes, period)) / period;
    const double access = static_cast<double>(val_node.NumElements()) * stride_factor;
    const double service = scatter && bytes < 4 ? rates->narrow_scatter_factor * access : access;
    const double issue = scatter ? rates->scatter_setup + rates->scatter_per_repeat * repeats
                                 : rates->gather_setup + rates->gather_per_repeat * repeats;
    return vec_transpose_fixed_cycles + issue + service;
  }
  // Fallback for targets without an indexed-access calibration.
  return vec_transpose_fixed_cycles +
         (2.0 * static_cast<double>(val_node.ByteSize()) / onchip_relayout_bytes_per_cycle);
}

size_t VecMemoryRegion::EffectiveLastUse(size_t definition, size_t last_use) const {
  auto it = std::upper_bound(loops.begin(), loops.end(), last_use,
                             [](size_t use, const LoopScope& loop) { return use < loop.begin; });
  if (it == loops.begin()) return last_use;
  const LoopScope* loop = &*std::prev(it);
  while (definition < loop->begin) {
    last_use = std::max(last_use, loop->end);
    if (!loop->parent) break;
    loop = &loops[*loop->parent];
  }
  return last_use;
}

void LayoutProblemInstance::AddValue(ValueNode node) {
  auto it = values.find(node.name);
  if (it == values.end()) {
    value_order.push_back(node.name);
    values.emplace(node.name, std::move(node));
  } else {
    it->second = std::move(node);
  }
}

const ValueNode* LayoutProblemInstance::FindValue(const std::string& name) const {
  auto it = values.find(name);
  return it == values.end() ? nullptr : &it->second;
}

double LayoutProblemInstance::EstimateConversionCost(const ValueNode& val_node, const LayoutSpec& src_layout,
                                                     const LayoutSpec& dst_layout) const {
  if (src_layout == dst_layout) {
    return 0.0;
  }
  if (val_node.dtype.IsPackedFp4()) return cost_model.vec_unsupported_conversion_cycles;
  const bool loader_pack = val_node.is_named_nz_input && val_node.memory_space == MemorySpace::DDR &&
                           !val_node.producer_op_id && !val_node.is_external_output &&
                           src_layout == val_node.current_layout && src_layout == LayoutSpec::ND() &&
                           dst_layout == LayoutSpec::NZ() &&
                           ContainsLayout(val_node.admissible_layouts, dst_layout);
  if (loader_pack && cost_model.steady_state && val_node.is_reusable_weight) {
    return 0.0;
  }
  auto val_it = custom_conversion_costs.find(val_node.name);
  if (val_it != custom_conversion_costs.end()) {
    auto pair_it = val_it->second.find(std::make_pair(src_layout, dst_layout));
    if (pair_it != val_it->second.end()) {
      // Measured costs override prices only for materializable conversions.
      if (val_node.memory_space == MemorySpace::Vec &&
          (forbid_unmaterializable_gm_conversions ||
           (val_node.is_strided_subview && !cost_model.SupportsStridedVecRelayout()) ||
           val_node.vec_conversion_headroom.has_value()) &&
          !cost_model.SupportsVecTileConversion(val_node, src_layout, dst_layout)) {
        return cost_model.vec_unsupported_conversion_cycles;
      }
      return pair_it->second;
    }
  }
  if (forbid_unmaterializable_gm_conversions && val_node.memory_space == MemorySpace::DDR &&
      val_node.producer_op_id.has_value() &&
      !(val_node.is_external_output && dst_layout == val_node.current_layout)) {
    return cost_model.vec_unsupported_conversion_cycles;
  }
  if (loader_pack && val_node.shape.size() >= 2) {
    // With one C0 column block, NZ blocking only splits the row axis of each
    // dense matrix. The loader can view the same bytes, including in a bank.
    const auto rows = val_node.shape[val_node.shape.size() - 2];
    const auto c0 = TryC0Elements(val_node.dtype);
    if (c0 && val_node.shape.back() == *c0 && rows > 0 && rows % 16 == 0) return 0.0;
  }
  return cost_model.EstimateConversionCost(val_node, src_layout, dst_layout);
}

double OperatorCostMultiplier(const LayoutProblemInstance& instance, const OperationNode& op) {
  double load_scale = 1.0;
  if (op.op_name == "tile.load" && !op.inputs.empty()) {
    const auto* src_val = instance.FindValue(op.inputs[0]);
    const auto* dst_val = instance.FindValue(op.output);
    if (src_val != nullptr && dst_val != nullptr && dst_val->memory_space == MemorySpace::Mat) {
      const double per_run_inv = static_cast<double>(op.invocations) /
                                 static_cast<double>(std::max<int64_t>(1, instance.cost_model.expected_uses));
      const double source_bytes =
          op.projected_mte2_source_bytes.value_or(static_cast<double>(src_val->ByteSize()));
      const auto partition_bytes = op.mte2_partition_bytes ? *op.mte2_partition_bytes : dst_val->ByteSize();
      load_scale = instance.cost_model.EffectiveMte2LoadMultiplier(
          source_bytes, static_cast<double>(partition_bytes), per_run_inv);
    }
  }
  return static_cast<double>(op.invocations) * load_scale;
}

bool CanShareOnChipConversion(int64_t source_invocations, int64_t consumer_invocations) {
  if (consumer_invocations == 0) return true;
  return source_invocations > 0 && consumer_invocations >= source_invocations &&
         (consumer_invocations == std::numeric_limits<int64_t>::max() ||
          consumer_invocations % source_invocations == 0);
}

std::optional<int64_t> OnChipConversionInvocations(
    const ValueNode& value, const std::unordered_map<std::string, const OperationNode*>& ops_by_id) {
  if (value.memory_space == MemorySpace::DDR) return std::nullopt;
  if (value.conversion_invocations) return value.conversion_invocations;
  if (!value.producer_op_id) return std::nullopt;
  const auto prod_it = ops_by_id.find(*value.producer_op_id);
  if (prod_it == ops_by_id.end()) {
    throw pypto::ValueError("Unknown producer_op_id '" + *value.producer_op_id + "' for value '" +
                            value.name + "'");
  }
  return prod_it->second->invocations;
}

double ConversionMultiplier(const LayoutProblemInstance& instance, const ValueNode& value,
                            const std::unordered_map<std::string, const OperationNode*>& ops_by_id,
                            const std::vector<int64_t>& conversion_invocations) {
  if (value.memory_space == MemorySpace::DDR && value.is_reusable_weight) return 1.0;
  const auto source = OnChipConversionInvocations(value, ops_by_id);
  if (!source) return static_cast<double>(instance.cost_model.expected_uses);
  for (int64_t count : conversion_invocations) {
    if (!CanShareOnChipConversion(*source, count)) {
      throw pypto::ValueError("On-chip conversion for '" + value.name +
                              "' has differing producer/consumer execution counts; producer=" +
                              std::to_string(*source) + ", consumer=" + std::to_string(count));
    }
  }
  return static_cast<double>(*source);
}

static CostBreakdown EvaluateAssignmentImpl(const LayoutProblemInstance& instance,
                                            const LayoutAssignment& assignment,
                                            bool allow_incompatible_conversions) {
  const auto& model = instance.cost_model;
  model.ValidateUseHorizon();
  std::unordered_map<std::string, double> per_op_costs;
  double op_cost_total = 0.0;

  std::unordered_map<std::string, LayoutSpec> produced_layout;
  for (const auto& [name, node] : instance.values) {
    if (!node.producer_op_id.has_value()) {
      produced_layout.emplace(name, node.current_layout);
    }
  }

  std::unordered_map<std::string, std::map<LayoutSpec, std::set<int64_t>>> consumer_invocations;
  std::unordered_map<std::string, std::set<LayoutSpec>> required_source_layouts;
  std::unordered_map<std::string, OperatorConfig> resolved_configs;
  std::unordered_map<std::string, const OperationNode*> ops_by_id;
  ops_by_id.reserve(instance.operations.size());
  for (const auto& op : instance.operations) ops_by_id[op.op_id] = &op;

  for (const auto& op : instance.operations) {
    if (op.configs.empty()) {
      throw pypto::ValueError("Operation '" + op.op_id + "' has no legal configurations");
    }
    const OperatorConfig* chosen_cfg = nullptr;
    const double effective_invocations = OperatorCostMultiplier(instance, op);
    const auto repeated_cost = [&](const OperatorConfig* cfg) {
      return cfg->RepeatedCost(op.invocations, effective_invocations);
    };
    auto cfg_it = assignment.op_configs.find(op.op_id);
    if (cfg_it != assignment.op_configs.end()) {
      auto match_it = std::find(op.configs.begin(), op.configs.end(), cfg_it->second);
      if (match_it == op.configs.end()) {
        throw pypto::ValueError("Configuration for '" + op.op_id + "' is not in its legal catalog");
      }
      chosen_cfg = &(*match_it);
    } else {
      const auto* out_node = instance.FindValue(op.output);
      const LayoutSpec out_target = [&]() {
        auto it = assignment.value_layouts.find(op.output);
        if (it != assignment.value_layouts.end()) return it->second;
        return out_node ? out_node->current_layout : LayoutSpec::ND();
      }();
      std::vector<LayoutSpec> in_targets;
      in_targets.reserve(op.inputs.size());
      for (const auto& inp : op.inputs) {
        auto it = assignment.value_layouts.find(inp);
        if (it != assignment.value_layouts.end()) {
          in_targets.push_back(it->second);
        } else {
          const auto* inp_node = instance.FindValue(inp);
          in_targets.push_back(inp_node ? inp_node->current_layout : LayoutSpec::ND());
        }
      }
      std::vector<const OperatorConfig*> matching;
      for (const auto& c : op.configs) {
        if (c.input_layouts == in_targets && c.output_layout == out_target) {
          matching.push_back(&c);
        }
      }
      if (matching.empty()) {
        for (const auto& c : op.configs) {
          if (c.output_layout == out_target) {
            matching.push_back(&c);
          }
        }
      }
      if (matching.empty()) {
        for (const auto& c : op.configs) {
          matching.push_back(&c);
        }
      }
      chosen_cfg = *std::min_element(matching.begin(), matching.end(),
                                     [&](const OperatorConfig* a, const OperatorConfig* b) {
                                       return repeated_cost(a) < repeated_cost(b);
                                     });
    }

    resolved_configs[op.op_id] = *chosen_cfg;
    const double cost = repeated_cost(chosen_cfg);
    per_op_costs[op.op_id] = cost;
    op_cost_total += cost;
    produced_layout[op.output] = chosen_cfg->output_layout;

    for (size_t i = 0; i < op.inputs.size(); ++i) {
      const std::string& inp_name = op.inputs[i];
      const LayoutSpec& req_layout = chosen_cfg->input_layouts[i];
      consumer_invocations[inp_name][req_layout].insert(op.invocations);
      if (chosen_cfg->required_source_input == i) {
        const auto source = *chosen_cfg->RequiredSourceLayout();
        consumer_invocations[inp_name][source].insert(op.invocations);
        required_source_layouts[inp_name].insert(source);
      }
    }
  }

  if (!model.allow_external_output_relayout) {
    for (const auto& [val_name, val_node] : instance.values) {
      if (val_node.is_external_output) {
        consumer_invocations[val_name][val_node.current_layout].insert(model.expected_uses);
      }
    }
  }

  std::unordered_map<std::string, double> per_value_conv;
  double conv_cost_total = 0.0;
  for (const auto& [val_name, demands] : consumer_invocations) {
    const auto* val_node = instance.FindValue(val_name);
    if (val_node == nullptr) continue;
    if (val_node->producer_op_id && ops_by_id.count(*val_node->producer_op_id) == 0) {
      throw pypto::ValueError("Unknown producer_op_id '" + *val_node->producer_op_id + "' for value '" +
                              val_name + "'");
    }
    const auto prod_it = produced_layout.find(val_name);
    const LayoutSpec& src_lay = prod_it != produced_layout.end() ? prod_it->second : val_node->current_layout;
    const auto source_invocations = OnChipConversionInvocations(*val_node, ops_by_id);
    double val_conv = 0.0;
    for (const auto& [dst_lay, invocations] : demands) {
      if (dst_lay == src_lay) continue;
      const auto required = required_source_layouts.find(val_name);
      if (required != required_source_layouts.end() && required->second.count(dst_lay)) {
        if (!allow_incompatible_conversions) {
          throw pypto::ValueError("Fused consumer requires the physical source layout of '" + val_name + "'");
        }
        val_conv += model.vec_unsupported_conversion_cycles;
        continue;
      }
      if (allow_incompatible_conversions && source_invocations &&
          std::any_of(invocations.begin(), invocations.end(),
                      [&](int64_t count) { return !CanShareOnChipConversion(*source_invocations, count); })) {
        val_conv += model.vec_unsupported_conversion_cycles;
        continue;
      }
      const double multiplier =
          ConversionMultiplier(instance, *val_node, ops_by_id, {invocations.begin(), invocations.end()});
      if (multiplier == 0 && val_node->memory_space == MemorySpace::Vec &&
          !model.SupportsVecTileConversion(*val_node, src_lay, dst_lay)) {
        val_conv += model.vec_unsupported_conversion_cycles;
      } else {
        val_conv += multiplier * instance.EstimateConversionCost(*val_node, src_lay, dst_lay);
      }
    }
    if (instance.forbid_unmaterializable_gm_conversions && !val_node->producer_op_id.has_value() &&
        val_node->memory_space == MemorySpace::DDR && demands.size() > 1) {
      val_conv += model.vec_unsupported_conversion_cycles;
    }
    per_value_conv[val_name] = val_conv;
    conv_cost_total += val_conv;
  }

  std::unordered_map<std::string, LayoutSpec> resolved_value_layouts = assignment.value_layouts;
  for (const auto& [name, layout] : produced_layout) {
    const auto* node = instance.FindValue(name);
    if (node != nullptr && node->producer_op_id.has_value()) {
      auto sup_it = assignment.value_layouts.find(name);
      if (sup_it != assignment.value_layouts.end() && sup_it->second != layout) {
        throw pypto::ValueError("Value layout for '" + name + "' contradicts its producer configuration");
      }
      resolved_value_layouts[name] = layout;
    } else {
      resolved_value_layouts.emplace(name, layout);
    }
  }

  LayoutAssignment full_assignment{std::move(resolved_value_layouts), std::move(resolved_configs)};
  return CostBreakdown{
      std::move(full_assignment), op_cost_total + conv_cost_total, op_cost_total, conv_cost_total,
      std::move(per_op_costs),    std::move(per_value_conv),
  };
}

CostBreakdown EvaluateAssignment(const LayoutProblemInstance& instance, const LayoutAssignment& assignment) {
  return EvaluateAssignmentImpl(instance, assignment, false);
}

CostBreakdown detail::EvaluateAssignmentForSearch(const LayoutProblemInstance& instance,
                                                  const LayoutAssignment& assignment) {
  return EvaluateAssignmentImpl(instance, assignment, true);
}

}  // namespace auto_layout
}  // namespace ir
}  // namespace pypto
