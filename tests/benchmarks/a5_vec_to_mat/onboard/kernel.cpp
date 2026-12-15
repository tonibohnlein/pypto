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
#include <cstdint>

#if defined(__DAV_VEC__) || defined(__DAV_CUBE__)
#include <pto/pto-inst.hpp>
#endif

namespace {
using Elem = bfloat16_t;
enum Route { Plain, Padded };
// BiSheng also compiles the launch stubs in a host pass without PTO tile instructions.
#if defined(__DAV_VEC__) || defined(__DAV_CUBE__)
using pto::BLayout;
using pto::CompactMode;
using pto::GlobalTensor;
using pto::Layout;
using pto::PadValue;
using pto::Shape;
using pto::SLayout;
using pto::TASSIGN;
using pto::Tile;
using pto::TileAcc;
using pto::TileLeft;
using pto::TileRight;
using pto::TileType;
using pto::TINSERT;
using pto::TLOAD;
using pto::TMATMUL;
using pto::TMOV;
using pto::TSTORE;

constexpr int kRows = CAL_ROWS;
constexpr int kCols = CAL_COLS;
#ifdef CAL_MAT_BASE
constexpr unsigned kMatBase = CAL_MAT_BASE;
#else
constexpr unsigned kMatBase = 0x200;
#endif
constexpr unsigned kIdentityBase = 0x20000;
#ifdef CAL_GENERATED
constexpr unsigned kVecRepackBase = 8192;
#else
constexpr unsigned kVecRepackBase = 0x6000;
#endif
constexpr unsigned kVecReadbackBase = 0x10000;
constexpr unsigned kReady = 0;
constexpr unsigned kGuardReady = 4;
constexpr unsigned kReadbackReady = 5;
constexpr int kGuardRows = 16;
constexpr unsigned kGuardBase = kMatBase - kGuardRows * 32;
constexpr int kMatrixElems = kRows * kCols;
constexpr int kRawRows = kMatrixElems / 16 + 2 * kGuardRows;
constexpr int kRawElems = kRawRows * 16;
constexpr int kSlotBytes = kRawElems * 2;
#ifdef CAL_GENERATED
constexpr int kMatStride = 16384;
#else
constexpr int kMatStride = kSlotBytes;
#endif

template <int Rows, int Cols>
using GlobalND = GlobalTensor<Elem, Shape<1, 1, 1, Rows, Cols>, pto::Stride<1, 1, 1, Cols, 1>>;

template <int Rows, int Cols>
using GlobalNZ = GlobalTensor<Elem, Shape<1, Cols / 16, Rows / 16, 16, 16>,
                              pto::Stride<Rows * Cols, Rows * 16, 256, 16, 1>, Layout::NZ>;

template <int Rows, int Cols>
using Mat = Tile<TileType::Mat, Elem, Rows, Cols, BLayout::ColMajor, Rows, Cols, SLayout::RowMajor, 512>;

template <int Rows, int Cols>
using Vec = Tile<TileType::Vec, Elem, Rows, Cols, BLayout::RowMajor, Rows, Cols>;

using Output = GlobalTensor<float, Shape<1, 1, 1, kRows, kCols>, pto::Stride<1, 1, 1, kCols, 1>>;
constexpr int kFanout = 4;
template <Route route>
using Packed = Tile<TileType::Vec, Elem, kRows, kCols, BLayout::ColMajor, kRows, kCols, SLayout::RowMajor,
                    512, PadValue::Null, route == Padded ? CompactMode::RowPlusOne : CompactMode::Null>;

template <pipe_t From, pipe_t To>
AICORE inline void fence() {
  set_flag(From, To, EVENT_ID0);
  wait_flag(From, To, EVENT_ID0);
}

#if defined(__DAV_VEC__)
#ifdef CAL_GENERATED
#include "replay.inc"
#endif
AICORE inline void exportReadback(__gm__ Elem* raw, int fanout) {
  wait_intra_block(PIPE_MTE3, kReadbackReady);
  Vec<kRawRows, 16> bytes;
  for (int destination = 0; destination < fanout; ++destination) {
    TASSIGN(bytes, kVecReadbackBase + destination * kSlotBytes);
    GlobalND<kRawRows, 16> output(raw + destination * kRawElems);
    TSTORE(output, bytes);
  }
}

// The guard signal precedes all ready flags. Readback follows the final
// four consumes. This lets both signals reuse drained credit IDs 4 and 5.
template <Route route, int slot>
AICORE inline void publish(Packed<route>& packed, bool wait) {
  Mat<kRows, kCols> mat;
  TASSIGN(mat, kMatBase + slot * kMatStride);
  if (wait) wait_intra_block(PIPE_MTE3, 4 + slot);
  TINSERT(mat, packed, 0, 0);
  set_intra_block(PIPE_MTE3, kReady + slot);
}

template <Route route>
AICORE inline void vecToMat(__gm__ Elem* src, __gm__ Elem* pad, __gm__ Elem* raw, int epochs, bool streamed,
                            bool perSlot, bool verify) {
  if (get_subblockid() != 0) return;
  constexpr int pitch = kRows + (route == Padded);
  Vec<kRows, kCols> nd;
  Packed<route> packed;
  Vec<pitch, kCols> image;
  TASSIGN(nd, 0);
  TASSIGN(packed, kVecRepackBase);
  TASSIGN(image, kVecRepackBase);
  if (verify) {
    wait_intra_block(PIPE_MTE3, kGuardReady);
    GlobalND<pitch, kCols> poison(pad);
    TLOAD(image, poison);
  }
#ifdef CAL_GENERATED
  // The production leaf owns TLOAD, TMOV, TINSERT and all local fences.
  // The wrapper supplies only the remote Cube protocol and observation.
  if constexpr (route == Plain) {
    generated_plain(src, raw, perSlot, verify);
  } else {
    generated_padded(src, raw, perSlot, verify);
  }
#else
  for (int epoch = 0; epoch < epochs; ++epoch) {
    GlobalND<kRows, kCols> input(src + (streamed ? epoch : epoch % 2) * kMatrixElems);
    TLOAD(nd, input);
    fence<PIPE_MTE2, PIPE_V>();
    TMOV(packed, nd);
    fence<PIPE_V, PIPE_MTE3>();
    // Slot zero also carries the group credit in the grouped schedule.
    publish<route, 0>(packed, epoch > 0);
    publish<route, 1>(packed, epoch > 0 && perSlot);
    publish<route, 2>(packed, epoch > 0 && perSlot);
    publish<route, 3>(packed, epoch > 0 && perSlot);
    if (verify) {
      GlobalND<pitch, kCols> bytes(raw + kFanout * kRawElems + epoch * pitch * kCols);
      TSTORE(bytes, image);
    }
    // Next epoch reuses both the ND input and the packed UB allocation.
    fence<PIPE_MTE3, PIPE_MTE2>();
  }
#endif
  if (verify) exportReadback(raw, kFanout);
}
#endif

#if defined(__DAV_CUBE__)
AICORE inline void copyL1(unsigned source, unsigned dest, int blocks) {
  Mat<kRawRows, 16> physicalL1;
  TASSIGN(physicalL1, source);
  Vec<kRawRows, 16> readback;
  TASSIGN(readback, dest);
  copy_cbuf_to_ubuf((__ubuf__ void*)readback.data(), (__cbuf__ void*)physicalL1.data(), 0, 1, blocks, 0, 0);
}

AICORE inline void observe(Mat<kRows, kCols>& mat, Mat<kCols, kCols>& eye, __gm__ float* out,
                           __gm__ float* trace, bool verify) {
  TileLeft<Elem, kRows, kCols, kRows, kCols> a;
  TileRight<Elem, kCols, kCols, kCols, kCols> b;
  TileAcc<float, kRows, kCols, kRows, kCols> acc;
  TASSIGN(a, 0);
  TASSIGN(b, 0);
  TASSIGN(acc, 0);
  TMOV(a, mat);
  TMOV(b, eye);
  fence<PIPE_MTE1, PIPE_M>();
  TMATMUL(acc, a, b);
  fence<PIPE_M, PIPE_FIX>();
  Output dst(out);
  TSTORE(dst, acc);
  if (verify) {
    Output snapshot(trace);
    TSTORE(snapshot, acc);
  }
  // Release Acc before the next independent Cube consumer reuses its address.
  fence<PIPE_FIX, PIPE_MTE1>();
}

template <int slot>
AICORE inline void consume(Mat<kCols, kCols>& eye, __gm__ float* out, __gm__ float* trace, bool verify,
                           bool giveCredit, bool perSlot) {
  Mat<kRows, kCols> mat;
  wait_intra_block(PIPE_MTE1, kReady + slot);
  TASSIGN(mat, kMatBase + slot * kMatStride);
  observe(mat, eye, out + slot * kMatrixElems, trace + slot * kMatrixElems, verify);
  if (giveCredit) {
    if (perSlot) {
      set_intra_block(PIPE_MTE1, 4 + slot);
    } else if constexpr (slot == 3) {
      set_intra_block(PIPE_MTE1, 4);
    }
  }
}

AICORE inline void cubeConsume(__gm__ Elem* identity, __gm__ Elem* initial, __gm__ float* out, int epochs,
                               bool streamed, bool perSlot, bool verify) {
  Mat<kCols, kCols> eye;
  TASSIGN(eye, kIdentityBase);
  GlobalND<kCols, kCols> operand(identity);
  TLOAD(eye, operand);
  if (verify) {
    // The guard image uses a single NZ panel of 16 columns, so this
    // initializer writes the entire physical span including both guards.
    Mat<kRawRows, 16> physicalL1;
    const int liveSlots = kFanout;
    for (int destination = 0; destination < liveSlots; ++destination) {
      TASSIGN(physicalL1, kGuardBase + destination * kMatStride);
      GlobalNZ<kRawRows, 16> guards(initial + destination * kRawElems);
      TLOAD(physicalL1, guards);
    }
  }
  fence<PIPE_MTE2, PIPE_MTE1>();
  if (verify) {
    set_intra_block(PIPE_MTE1, kGuardReady);
  }
  constexpr int stride = kFanout * kMatrixElems;
  for (int epoch = 0; epoch < epochs; ++epoch) {
    auto dst = out + (streamed ? epoch : 0) * stride;
    auto trace = verify ? out + ((streamed ? epochs : 1) + epoch) * stride : dst;
    const bool giveCredit = epoch + 1 < epochs;
    consume<0>(eye, dst, trace, verify, giveCredit, perSlot);
    consume<1>(eye, dst, trace, verify, giveCredit, perSlot);
    consume<2>(eye, dst, trace, verify, giveCredit, perSlot);
    consume<3>(eye, dst, trace, verify, giveCredit, perSlot);
  }
  if (verify) {
#ifdef CAL_GENERATED
    for (int slot = 0; slot < kFanout; ++slot) {
      copyL1(kGuardBase + slot * kMatStride, kVecReadbackBase + slot * kSlotBytes, kRawRows);
    }
#else
    copyL1(kGuardBase, kVecReadbackBase, kRawRows * kFanout);
#endif
    set_intra_block(PIPE_MTE1, kReadbackReady);
  }
}
#endif
#endif
}  // namespace

#if defined(__DAV_CUBE__)
#define ARM_BODY(route)                                                   \
  set_atomic_none();                                                      \
  set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));                      \
  cubeConsume(identity, initial, out, epochs, streamed, perSlot, verify); \
  pipe_barrier(PIPE_ALL)
#elif defined(__DAV_VEC__)
#define ARM_BODY(route)                                                    \
  set_atomic_none();                                                       \
  vecToMat<route>(src, prepacked, raw, epochs, streamed, perSlot, verify); \
  pipe_barrier(PIPE_ALL)
#else
#define ARM_BODY(route)
#endif

#define ARM(name, route)                                                                        \
  extern "C" __global__ __aicore__ void name(                                                   \
      __gm__ Elem* src, __gm__ Elem* prepacked, __gm__ Elem* identity, __gm__ Elem* initial,    \
      __gm__ float* out, __gm__ Elem* raw, int epochs, int streamed, int perSlot, int verify) { \
    ARM_BODY(route);                                                                            \
  }

ARM(explicit_plain, Plain)
ARM(explicit_padded, Padded)

#ifndef CAL_DEVICE_ONLY
void launchV2M(int route, uint16_t* src, uint16_t* prepacked, uint16_t* identity, uint16_t* initial,
               float* output, uint16_t* raw, int epochs, int streamed, int perSlot, int verify,
               void* stream) {
#define LAUNCH(name)                                                                                        \
  name<<<1, nullptr, stream>>>(reinterpret_cast<Elem*>(src), reinterpret_cast<Elem*>(prepacked),            \
                               reinterpret_cast<Elem*>(identity), reinterpret_cast<Elem*>(initial), output, \
                               reinterpret_cast<Elem*>(raw), epochs, streamed, perSlot, verify)
  if (route == Plain) {
    LAUNCH(explicit_plain);
  } else {
    LAUNCH(explicit_padded);
  }
#undef LAUNCH
}
#endif
