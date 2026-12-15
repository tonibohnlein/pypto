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

#include "src/ir/transforms/auto_layout/vec_to_mat_cost.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "pypto/backend/ascend/vec_to_mat_boundary.h"
#include "pypto/core/dtype.h"
#include "pypto/ir/memory_space.h"

namespace pypto::ir::auto_layout::detail {
namespace {

using Kind = VecToMatRecipe;
using Source = VecToMatPriceSource;
using Repack = VecToMatCost::Repack;
using Tie = VecToMatTieBreak;
using Ranking = backend::VecToMatDeviceRanking;
using Rank = backend::RepackRank;

bool Padded(const LayoutSpec& pitch) { return pitch.compact == CompactMode::row_plus_one; }

struct Evidence {
  const backend::VecToMatInsertCosts* inserts = nullptr;
  std::optional<backend::VecToMatSingleUseModel::RouteCosts> single_use;
  std::optional<Rank> repack;
  std::optional<Ranking::RegisterOrder> register_order;
  std::optional<backend::NativeFifoRank> native_order;
  bool compare_register = false;
  bool padded_split = false;
};

Evidence LookupEvidence(const LayoutCostModel& model, const VecToMatSite& site) {
  Evidence evidence;
  const auto& value = site.source;
  const bool device = !model.vec_to_mat_force && !model.vec_to_mat_override;
  if (site.joined_slot) {
    evidence.padded_split = device && site.spec.has_device_repack_ranking && site.split_cast &&
                            Ranking::SplitNativeRepack(site.split_cast, *site.joined_slot) == Rank::Padded;
    return evidence;
  }
  if (site.offset) {
    evidence.inserts = model.FindVecToMatInsertCosts(site.protocol, value, site.target, site.offset->first,
                                                     site.offset->second);
  }
  if (!device || evidence.inserts || value.shape.size() != 2) return evidence;

  const auto rows = value.shape[0], cols = value.shape[1];
  const auto panel_cols = backend::NativeVecToMatPanelColumns(value.dtype);
  if (!panel_cols) return evidence;
  const bool single_panel = cols == *panel_cols;
  evidence.compare_register = site.register_cast;
  if (site.register_cast && site.cast_stores) {
    evidence.register_order =
        Ranking::RegisterCastOrder(site.protocol, rows, cols, *site.cast_stores, site.epochs);
  }
  if (site.spec.has_device_repack_ranking && site.native_producer &&
      site.protocol == backend::VecToMatProtocol::MixedFifo) {
    evidence.native_order =
        Ranking::NativeProducer(site.protocol, site.native_producer, value.dtype, rows, cols, site.epochs);
  }
  if (value.current_layout != LayoutSpec::RowMajorFlat() || value.shape != site.target.shape ||
      !site.same_domain || !site.offset || site.offset->first || site.offset->second)
    return evidence;

  if (site.cast_stores && site.reads == 1 && value.dtype == DataType::BF16) {
    evidence.repack = Ranking::RegisterCast(site.protocol, rows, cols, *site.cast_stores, site.epochs);
  } else if (site.all_handoffs && site.from_load) {
    evidence.repack = Ranking::Ordinary(site.protocol, value.dtype, rows, cols, site.reads, site.epochs);
  } else if (site.all_handoffs && site.reads > 1 && cols > *panel_cols) {
    evidence.repack = Rank::Tie;
  }
  if (!evidence.repack && site.spec.single_use_vec_to_mat &&
      (site.reads == 1 || site.has_producer || site.one_flat_fifo || (single_panel && site.all_handoffs)) &&
      (site.epochs == 1 || single_panel || (!site.cast_stores && !site.from_load))) {
    evidence.single_use = site.spec.single_use_vec_to_mat->Estimate(rows, cols);
  }
  return evidence;
}

std::optional<double> StoreCycles(const LayoutCostModel& model, const VecToMatCandidate& route,
                                  int64_t stride) {
  if (!route.stores || route.stores->empty()) return std::nullopt;
  double cycles = 0;
  for (const auto& [lanes, count] : *route.stores) {
    const auto unit = model.FindVecToMatRegisterStoreCost(lanes, stride);
    if (!unit) return std::nullopt;
    cycles += count * *unit;
  }
  return cycles;
}

int64_t Stride(const ValueNode& value, const VecToMatCandidate& route) {
  return value.shape[0] + static_cast<int64_t>(Padded(route.pitch));
}

// Charge a flat store only when a legal strided peer has a comparable price.
std::optional<double> FlatStore(const LayoutCostModel& model, const VecToMatSite& site,
                                const Evidence& evidence, const std::vector<VecToMatCandidate>& routes) {
  if (!evidence.inserts || model.vec_to_mat_force || site.source.dtype != DataType::BF16) return std::nullopt;
  for (const auto& route : routes) {
    if (route.stores && StoreCycles(model, route, Stride(site.source, route)))
      return StoreCycles(model, route, 1);
  }
  return std::nullopt;
}

VecToMatCost Transfer(const LayoutCostModel& model, const VecToMatSite& site) {
  const auto plain = LayoutSpec::FractalNZ();
  const auto& target = site.target;
  VecToMatCost cost;
  if (site.joined_slot) {
    auto lane = target;
    lane.shape = site.source.shape;
    cost.transfer_cycles = model.EstimateMoveCost(site.source, lane, plain, target.current_layout);
  } else {
    ValueNode slot;
    slot.shape = site.source.shape;
    slot.dtype = target.dtype;
    slot.memory_space = MemorySpace::Mat;
    cost.transfer_cycles = model.EstimateMoveCost(site.source, slot, plain, plain);
    if (target.memory_space != MemorySpace::Mat) {
      slot.shape = target.shape;
      cost.post_move_cycles = model.EstimateMoveCost(slot, target, plain, target.current_layout);
    }
  }
  return cost;
}

VecToMatRoutePrice PriceSplit(const LayoutCostModel& model, const VecToMatSite& site,
                              const VecToMatCandidate& route, VecToMatCost cost) {
  Source source = Source::EstimatedTransfer;
  if (route.recipe == Kind::Repack) {
    cost.repack = Repack::Private;
    cost.repack_cycles = model.EstimateVecToMatRepackCost(site.source, route.pitch);
    source = model.FindVecToMatRepackCost(site.source, route.pitch)
                 ? Source::EstimatedTransferCalibratedRepack
                 : Source::EstimatedTransferRepack;
  } else if (site.native_producer) {
    // The fused operation also replaces native arithmetic. Use the native
    // estimate as a proxy until both implementations have comparable prices.
    cost.baseline_cycles = model.EstimateVecToMatRepackCost(site.source, route.pitch);
    source = Source::SamePitchNativeEstimate;
  }
  return {route.recipe, route.pitch, cost, source};
}

std::optional<double> MeasuredInsert(const Evidence& evidence, const LayoutSpec& pitch) {
  if (!evidence.inserts) return std::nullopt;
  if (pitch == LayoutSpec::RowMajorFlat()) return evidence.inserts->direct_nd_insert;
  return Padded(pitch) ? evidence.inserts->row_plus_one_insert : evidence.inserts->plain_nz_insert;
}

VecToMatRoutePrice PriceOrdinary(const LayoutCostModel& model, const VecToMatSite& site,
                                 const VecToMatCandidate& route, const Evidence& evidence,
                                 std::optional<double> flat_store, VecToMatCost cost) {
  const auto& value = site.source;
  const bool direct = route.recipe == Kind::Register;
  const bool nz = route.pitch != LayoutSpec::RowMajorFlat();
  if (route.recipe == Kind::Repack) {
    // A branch-local read cannot hoist a conversion. A private VF backing
    // is initialized only at its call. Shared copies are charged by the graph.
    const bool shared = value.preferred_shared_repack || (evidence.repack && site.reads > 1);
    const bool local = !site.same_domain || (site.has_producer && !site.native_producer) ||
                       ((evidence.repack || evidence.single_use) && !shared);
    cost.repack = local ? Repack::Private : Repack::Shared;
  }

  Source source = Source::EstimatedTransfer;
  if (model.vec_to_mat_force) {
    cost.transfer_cycles = 0;
    source = Source::ForcedProbe;
  } else if (evidence.compare_register && nz) {
    cost.baseline_cycles =
        cost.transfer_cycles + model.EstimateVecToMatRepackCost(value, LayoutSpec::FractalNZ());
    cost.transfer_cycles = 0;
    source = evidence.register_order ? Source::DeviceRegisterRanking : Source::UnpricedRegisterTie;
  } else if (evidence.repack || evidence.single_use) {
    // Whole-route prices already include the copy. An ordinal comparison
    // between NZ pitches has a common zero offset, never a conversion charge.
    if (evidence.repack) {
      if (nz) cost.transfer_cycles = 0;
      source = Source::DeviceRepackRanking;
    } else if (nz || evidence.single_use->direct) {
      const auto& fit = *evidence.single_use;
      cost.baseline_cycles = nz ? (Padded(route.pitch) ? fit.padded : fit.plain) : *fit.direct;
      cost.transfer_cycles = 0;
      source = fit.extrapolated_geometry ? Source::ExtrapolatedSingleUseModel : Source::SingleUseModel;
    }
    if (direct) source = Source::SamePitchNativeEstimate;
  } else {
    if (const auto insert = MeasuredInsert(evidence, route.pitch)) {
      cost.transfer_cycles = *insert;
      source = Source::CalibratedInsert;
    }
    cost.store_cycles = flat_store.value_or(0);
    if (direct) {
      const auto strided = flat_store ? StoreCycles(model, route, Stride(value, route)) : std::nullopt;
      if (strided) {
        cost.store_cycles = *strided;
        source = Source::CalibratedInsertRegisterStore;
      } else {
        // Match the same-pitch native total without claiming that the direct
        // writer emits a flat store or a conversion.
        cost.baseline_cycles =
            cost.store_cycles + cost.transfer_cycles + model.EstimateVecToMatRepackCost(value, route.pitch);
        cost.store_cycles = cost.transfer_cycles = 0;
        source = Source::SamePitchNativeEstimate;
      }
    } else if (cost.repack == Repack::Private) {
      cost.repack_cycles = model.EstimateConversionCost(value, value.current_layout, route.pitch);
    }
  }
  return {route.recipe, route.pitch, cost, source};
}

void OrderRegisterCast(std::vector<VecToMatRoutePrice>& routes, const Evidence& evidence) {
  using Route = backend::RegisterHandoff;
  const Ranking::RegisterOrder tied{Route::RepackPlain, Route::RepackPadded, Route::WritePlain,
                                    Route::WritePadded};
  const auto order = evidence.register_order.value_or(tied);
  const auto rank = [&](const VecToMatRoutePrice& route) {
    if (route.pitch == LayoutSpec::RowMajorFlat()) return order.end();
    const bool padded = Padded(route.pitch);
    const auto key = route.recipe == Kind::Register ? (padded ? Route::WritePadded : Route::WritePlain)
                                                    : (padded ? Route::RepackPadded : Route::RepackPlain);
    return std::find(order.begin(), order.end(), key);
  };
  std::stable_sort(routes.begin(), routes.end(),
                   [&](const auto& a, const auto& b) { return rank(a) < rank(b); });
}

void OrderRoutes(std::vector<VecToMatRoutePrice>& routes, const Evidence& evidence) {
  if (evidence.compare_register) {
    OrderRegisterCast(routes, evidence);
    return;
  }
  // At most one existing transfer and two pitches for each producer.
  const auto repack = [&](const LayoutSpec& pitch) {
    return std::find_if(routes.begin(), routes.end(),
                        [&](const auto& r) { return r.recipe == Kind::Repack && r.pitch == pitch; });
  };
  if (evidence.padded_split || evidence.repack == Rank::Padded) {
    auto plain = repack(LayoutSpec::FractalNZ());
    auto padded = repack(LayoutSpec::FractalNZRowPlusOne());
    if (plain != routes.end() && padded != routes.end() &&
        plain->cost.TotalCycles() == padded->cost.TotalCycles()) {
      if (evidence.padded_split) plain->tie_break = padded->tie_break = Tie::PaddedSplitRepack;
      if (plain < padded) std::iter_swap(plain, padded);
    }
  }
  if (!evidence.native_order) return;
  const auto [prefer_register, interpolated] = *evidence.native_order;
  const auto tie = interpolated ? (prefer_register ? Tie::InterpolatedRegister : Tie::InterpolatedNative)
                                : (prefer_register ? Tie::SamePitchRegister : Tie::SamePitchNative);
  for (const auto& pitch : {LayoutSpec::FractalNZ(), LayoutSpec::FractalNZRowPlusOne()}) {
    const auto direct = std::find_if(routes.begin(), routes.end(), [&](const auto& r) {
      return r.recipe == Kind::Register && r.pitch == pitch;
    });
    if (direct == routes.end()) continue;
    const auto native = repack(pitch);
    // A shared conversion requires a different boundary assignment. Only
    // local alternatives have identical solver inputs, output and issue cost.
    if (native == routes.end() || native->cost.repack != Repack::Private ||
        native->cost.TotalCycles() != direct->cost.TotalCycles())
      continue;
    native->tie_break = direct->tie_break = tie;
    if (prefer_register == (native < direct)) std::iter_swap(native, direct);
  }
}

// Preserve both pitches and the primary cost objective. A shared producer
// can honor this ordering only when every reader requests the same writer.
void OrderFifoProducer(const LayoutCostModel& model, const VecToMatSite& site,
                       std::vector<VecToMatRoutePrice>& routes) {
  if (!site.top_level_sequential_loop || !site.same_domain || site.partial_window || site.joined_slot ||
      !site.spec.has_device_repack_ranking || model.vec_to_mat_force || model.vec_to_mat_override ||
      site.source.shape.size() != 2 || site.source.shape != site.target.shape || routes.size() != 4 ||
      !Ranking::PreferPaddedRegister(site.protocol, site.native_producer, site.source.dtype,
                                     site.source.shape[0], site.source.shape[1], site.reads, site.epochs))
    return;
  auto writer = std::find_if(routes.begin(), routes.end(), [](const auto& route) {
    return route.recipe == Kind::Register && Padded(route.pitch);
  });
  if (writer == routes.end()) return;
  writer->tie_break = Tie::PaddedRegister;
  std::rotate(routes.begin(), writer, writer + 1);
}

// A relative score needs a common reference and a complete comparison
// group. Never rebase an existing ND transfer or a shared conversion.
void ApplyProducerContrast(const LayoutCostModel& model, const VecToMatSite& site, const Evidence& evidence,
                           std::vector<VecToMatRoutePrice>& routes) {
  if (!site.native_producer || !site.spec.has_device_repack_ranking ||
      site.protocol != backend::VecToMatProtocol::MixedFifo || model.vec_to_mat_force ||
      model.vec_to_mat_override || routes.size() != 4 || site.source.shape.size() != 2)
    return;
  if (site.joined_slot ? !evidence.padded_split : !evidence.single_use) return;
  for (const auto& route : routes) {
    if (route.recipe == Kind::Existing || route.cost.repack == Repack::Shared) return;
  }
  const auto profile =
      backend::LookupNativeProducerContrast(site.native_producer, site.source.dtype, site.source.shape[0],
                                            site.source.shape[1], site.epochs, evidence.padded_split);
  if (!profile) return;
  const double unit = site.joined_slot
                          ? model.EstimateVecToMatRepackCost(site.source, LayoutSpec::FractalNZRowPlusOne())
                          : evidence.single_use->plain - evidence.single_use->padded;
  if (!(unit > 0)) return;
  for (auto& route : routes) {
    const bool direct = route.recipe == Kind::Register;
    const double relative = (Padded(route.pitch) ? profile->padded : profile->plain) * unit;
    if (site.joined_slot) {
      if (!direct) continue;
      // The native core is already charged upstream. Replace the direct
      // writer's repack proxy, preserving the separate lane transfer.
      route.cost.baseline_cycles = 0;
      route.cost.producer_cycles = relative;
    } else {
      // The whole-route model has a zero minimum. Put the nonnegative
      // contrast on the slower producer and preserve the common pitch gap.
      route.cost.producer_cycles = std::max(0.0, direct ? relative : -relative);
    }
    route.source = Source::CalibratedProducerContrast;
  }
}

}  // namespace

VecToMatPrices PriceVecToMatRoutes(const LayoutCostModel& model, const VecToMatSite& site,
                                   const std::vector<VecToMatCandidate>& candidates) {
  const auto transfer = Transfer(model, site);
  VecToMatPrices result;
  if (site.shared_native_producer || site.partial_window) {
    // The producer factor carries the direct implementation estimate.
    // The conversion factor charges one copy to every matching reader.
    // This factor owns only the individual transfer. No full-window
    // profile supplies a price or preference for a partial window.
    for (const auto& route : candidates) {
      auto cost = transfer;
      if (route.recipe == Kind::Repack) cost.repack = Repack::Shared;
      const auto source =
          route.recipe == Kind::Register ? Source::SamePitchNativeEstimate : Source::EstimatedTransfer;
      result.routes.push_back({route.recipe, route.pitch, cost, source});
    }
    OrderFifoProducer(model, site, result.routes);
    return result;
  }
  const auto evidence = LookupEvidence(model, site);
  const auto flat_store = FlatStore(model, site, evidence, candidates);
  if (evidence.repack && site.reads > 1) {
    result.shared_pitch = evidence.repack == Rank::Padded ? CompactMode::row_plus_one : CompactMode::null;
  }
  result.extrapolated = evidence.single_use && evidence.single_use->extrapolated_geometry;
  result.routes.reserve(candidates.size());
  for (const auto& route : candidates) {
    result.routes.push_back(site.joined_slot
                                ? PriceSplit(model, site, route, transfer)
                                : PriceOrdinary(model, site, route, evidence, flat_store, transfer));
  }
  ApplyProducerContrast(model, site, evidence, result.routes);
  OrderRoutes(result.routes, evidence);
  OrderFifoProducer(model, site, result.routes);
  return result;
}

RhsTransposeCost PriceRhsTranspose(const LayoutCostModel& model, const ValueNode& source,
                                   const ValueNode& right, RhsTransposeRoute route) {
  const auto nz = LayoutSpec::FractalNZ();
  const bool physical = route == RhsTransposeRoute::VecTranspose;
  ValueNode slot;
  slot.shape = physical ? right.shape : source.shape;
  slot.dtype = source.dtype;
  slot.memory_space = MemorySpace::Mat;
  // The physical transpose packs K×N. The view route packs N×K.
  auto flat = source;
  flat.shape = slot.shape;
  const auto packed = flat.PhysicalVecByteSize(nz);
  const double fifo = model.EstimateVecToMatRepackCost(flat, nz) + model.EstimateMoveCost(flat, slot, nz, nz);
  slot.shape = right.shape;
  const double load =
      model.EstimateMoveCost(slot, right, physical ? nz : LayoutSpec::FractalZN(), right.current_layout);
  if (!physical) return {fifo + load, static_cast<uint64_t>(packed)};

  const double transpose =
      model.EstimateMoveCost(source, source, source.current_layout, LayoutSpec::ColMajorFlat());
  // The transpose output overlaps its workspace, then the FIFO pack.
  const auto peak = source.ByteSize() + std::max(source.ByteSize(), packed);
  return {fifo + load + transpose, static_cast<uint64_t>(peak)};
}

}  // namespace pypto::ir::auto_layout::detail
