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

#if defined(CAL_GENERATED_EXPLICIT) && defined(__DAV_VEC__)
#include "generated_names.inc"
#include "generated_probe.inc"
#endif

namespace {
#if CAL_BF16
using Elem = bfloat16_t;
#else
using Elem = half;
#endif

enum Route { Direct, Plain, Padded };

// BiSheng also compiles the launch stubs in a host pass without PTO tile instructions.
#if defined(__DAV_VEC__) || defined(__DAV_CUBE__)
using pto::BLayout;
using pto::CompactMode;
using pto::Direction;
using pto::GlobalTensor;
using pto::Layout;
using pto::PadValue;
using pto::Shape;
using pto::SLayout;
using pto::TASSIGN;
using pto::TFREE;
using pto::Tile;
using pto::TileAcc;
using pto::TileLeft;
using pto::TileRight;
using pto::TileSplitAxis;
using pto::TileType;
using pto::TINSERT;
using pto::TLOAD;
using pto::TMATMUL;
using pto::TMOV;
using pto::TPipe;
using pto::TPOP;
using pto::TPUSH;
using pto::TSTORE;

constexpr int kRows = CAL_ROWS;
constexpr int kCols = CAL_COLS;
#ifdef CAL_MAT_BASE
constexpr unsigned kMatBase = CAL_MAT_BASE;
#else
constexpr unsigned kMatBase = 0x200;
#endif
constexpr unsigned kIdentityBase = 0x20000;
constexpr unsigned kVecRepackBase = 0x6000;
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
// Keep distinct slots live throughout one fanout. Each slot reserves physical
// guards on both sides of the Mat tile and uses the guarded pitch on both cores.
using Fifo = TPipe<kReady, Direction::DIR_V2C, kSlotBytes, 4, 4, true>;
constexpr auto kNoSplit = TileSplitAxis::TILE_NO_SPLIT;
enum Mode { Full, Transfer, Repack, Baseline, Wrap };

template <Route route>
using Packed = Tile<TileType::Vec, Elem, kRows, kCols, BLayout::ColMajor, kRows, kCols, SLayout::RowMajor,
                    512, PadValue::Null, route == Padded ? CompactMode::RowPlusOne : CompactMode::Null>;

template <pipe_t From, pipe_t To>
AICORE inline void fence() {
  set_flag(From, To, EVENT_ID0);
  wait_flag(From, To, EVENT_ID0);
}

#if defined(__DAV_VEC__)
AICORE inline void exportReadback(__gm__ Elem* raw, int fanout) {
  wait_intra_block(PIPE_MTE3, kReadbackReady);
  Vec<kRawRows, 16> bytes;
  for (int destination = 0; destination < fanout; ++destination) {
    TASSIGN(bytes, kVecReadbackBase + destination * kSlotBytes);
    GlobalND<kRawRows, 16> output(raw + destination * kRawElems);
    TSTORE(output, bytes);
  }
}

template <Route route, bool fifo>
AICORE inline void publish(Fifo* pipe, Mat<kRows, kCols>& mat, Vec<kRows, kCols>& nd, Packed<route>& packed,
                           int destination) {
  if constexpr (fifo) {
    if constexpr (route == Direct) {
      TPUSH<Fifo, Vec<kRows, kCols>, kNoSplit>(*pipe, nd);
    } else {
      TPUSH<Fifo, Packed<route>, kNoSplit>(*pipe, packed);
    }
  } else {
    if constexpr (route == Direct) {
      TINSERT(mat, nd, 0, 0);
    } else {
      TINSERT(mat, packed, 0, 0);
    }
    // Each explicit transfer has its own completion flag. Setting a fixed
    // flag per unrolled arm avoids relying on repeated flag coalescing.
    switch (destination) {
      case 0:
        set_intra_block(PIPE_MTE3, kReady);
        break;
      case 1:
        set_intra_block(PIPE_MTE3, kReady + 1);
        break;
      case 2:
        set_intra_block(PIPE_MTE3, kReady + 2);
        break;
      case 3:
        set_intra_block(PIPE_MTE3, kReady + 3);
        break;
    }
  }
}

template <Route route, bool fifo>
AICORE inline void vecToMat(__gm__ Elem* src, __gm__ Elem* prepacked, __gm__ Elem* raw, int fanout, int mode,
                            bool verify) {
  if (get_subblockid() != 0) {
    return;
  }
#ifdef CAL_GENERATED_EXPLICIT
  if constexpr (!fifo) {
    // The generated leaf writes one instrumented Mat slot at kMatBase.
    // No route instructions in the generated body are replaced.
    if (verify) {
      wait_intra_block(PIPE_MTE3, kGuardReady);
    }
    WITNESS_AIV(src);
    set_intra_block(PIPE_MTE3, kReady);
    if (verify) {
      exportReadback(raw, fanout);
    }
    return;
  }
#endif
  static_assert(route != Direct || kCols == 16, "Direct requires a one-panel source and parent");
  constexpr int packedRows = kRows + (route == Padded);
  Vec<kRows, kCols> nd;
  Packed<route> packed;
  Mat<kRows, kCols> mat;
  Vec<packedRows, kCols> packedBytes;
  TASSIGN(nd, 0);
  TASSIGN(packed, kVecRepackBase);
  TASSIGN(packedBytes, kVecRepackBase);
  if constexpr (fifo && route == Plain) {
    if (mode == Wrap) {
      wait_intra_block(PIPE_MTE3, kGuardReady);
      Fifo pipe(nullptr, 0, kMatBase);
      for (int epoch = 0; epoch < fanout; ++epoch) {
        GlobalND<kRows, kCols> input(src + epoch * kMatrixElems);
        TLOAD(nd, input);
        fence<PIPE_MTE2, PIPE_V>();
        TMOV(packed, nd);
        fence<PIPE_V, PIPE_MTE3>();
        TPUSH<Fifo, Packed<route>, kNoSplit>(pipe, packed);
        // The next repack overwrites the very same UB buffer.
        fence<PIPE_MTE3, PIPE_MTE2>();
      }
      exportReadback(raw, fanout);
      return;
    }
  }
  GlobalND<kRows, kCols> ndInput(src);
  GlobalND<packedRows, kCols> packedInput(prepacked);
  if constexpr (route != Direct) {
    if (mode == Transfer || mode == Repack || mode == Baseline) {
      TLOAD(packedBytes, packedInput);
    }
  }
  if (mode == Full || mode == Repack || mode == Baseline || route == Direct) {
    TLOAD(nd, ndInput);
  }
  if constexpr (route != Direct) {
    if (mode == Full || mode == Repack) {
      fence<PIPE_MTE2, PIPE_V>();
      TMOV(packed, nd);
      fence<PIPE_V, PIPE_MTE3>();
    } else {
      fence<PIPE_MTE2, PIPE_MTE3>();
    }
    if (mode == Repack || mode == Baseline) {
      GlobalND<packedRows, kCols> output(raw);
      TSTORE(output, packedBytes);
      return;
    }
  } else {
    fence<PIPE_MTE2, PIPE_MTE3>();
  }

  if (verify) {
    wait_intra_block(PIPE_MTE3, kGuardReady);
  }
  if constexpr (fifo) {
    Fifo pipe(nullptr, 0, kMatBase);
    for (int destination = 0; destination < fanout; ++destination) {
      publish<route, true>(&pipe, mat, nd, packed, destination);
    }
  } else {
    for (int destination = 0; destination < fanout; ++destination) {
      TASSIGN(mat, kMatBase + destination * kSlotBytes);
      publish<route, false>(nullptr, mat, nd, packed, destination);
    }
  }
  if (verify) {
    exportReadback(raw, fanout);
  }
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

AICORE inline void observe(Mat<kRows, kCols>& mat, Mat<kCols, kCols>& eye, __gm__ float* out) {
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
  // Release Acc before the next independent Cube consumer reuses its address.
  fence<PIPE_FIX, PIPE_MTE1>();
}

template <bool fifo>
AICORE inline void cubeConsume(__gm__ Elem* identity, __gm__ Elem* initial, __gm__ float* out, int fanout,
                               int mode, bool verify) {
  if (mode == Repack || mode == Baseline) {
    return;
  }
  Mat<kRows, kCols> mat;
  Mat<kCols, kCols> eye;
  TASSIGN(mat, kMatBase);
  TASSIGN(eye, kIdentityBase);
  GlobalND<kCols, kCols> operand(identity);
  TLOAD(eye, operand);
  if (verify) {
    // The guard image uses a single NZ panel of 16 columns, so this
    // initializer writes the entire physical span including both guards.
    Mat<kRawRows, 16> physicalL1;
    const int liveSlots = mode == Wrap ? 4 : fanout;
    for (int destination = 0; destination < liveSlots; ++destination) {
      TASSIGN(physicalL1, kGuardBase + destination * kSlotBytes);
      GlobalNZ<kRawRows, 16> guards(initial + destination * kRawElems);
      TLOAD(physicalL1, guards);
    }
  }
  fence<PIPE_MTE2, PIPE_MTE1>();
  if (verify) {
    set_intra_block(PIPE_MTE1, kGuardReady);
  }
  if constexpr (fifo) {
    Fifo pipe(nullptr, 0, kMatBase);
    for (int destination = 0; destination < fanout; ++destination) {
      TPOP<Fifo, Mat<kRows, kCols>, kNoSplit>(pipe, mat);
      observe(mat, eye, out + destination * kMatrixElems);
      if (mode == Wrap) {
        // Snapshot the reused slot before returning its credit.
        copyL1(kGuardBase + (destination % 4) * kSlotBytes, kVecReadbackBase + destination * kSlotBytes,
               kRawRows);
      }
      TFREE<Fifo, kNoSplit>(pipe);
    }
  } else {
    for (int destination = 0; destination < fanout; ++destination) {
      switch (destination) {
        case 0:
          wait_intra_block(PIPE_MTE1, kReady);
          break;
        case 1:
          wait_intra_block(PIPE_MTE1, kReady + 1);
          break;
        case 2:
          wait_intra_block(PIPE_MTE1, kReady + 2);
          break;
        case 3:
          wait_intra_block(PIPE_MTE1, kReady + 3);
          break;
      }
      TASSIGN(mat, kMatBase + destination * kSlotBytes);
      observe(mat, eye, out + destination * kMatrixElems);
    }
  }
  if (verify) {
    if (mode != Wrap) {
      copyL1(kGuardBase, kVecReadbackBase, kRawRows * fanout);
    }
    set_intra_block(PIPE_MTE1, kReadbackReady);
  }
}
#endif
#endif  // defined(__DAV_VEC__) || defined(__DAV_CUBE__)
}  // namespace

#if defined(__DAV_CUBE__)
#define ARM_BODY(route, fifo)                                      \
  set_atomic_none();                                               \
  set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));               \
  cubeConsume<fifo>(identity, initial, out, fanout, mode, verify); \
  pipe_barrier(PIPE_ALL)
#elif defined(__DAV_VEC__)
#define ARM_BODY(route, fifo)                                       \
  set_atomic_none();                                                \
  vecToMat<route, fifo>(src, prepacked, raw, fanout, mode, verify); \
  pipe_barrier(PIPE_ALL)
#else
#define ARM_BODY(route, fifo)
#endif

#define ARM(name, route, fifo)                                                                               \
  extern "C" __global__ __aicore__ void name(__gm__ Elem* src, __gm__ Elem* prepacked,                       \
                                             __gm__ Elem* identity, __gm__ Elem* initial, __gm__ float* out, \
                                             __gm__ Elem* raw, int fanout, int mode, int verify) {           \
    ARM_BODY(route, fifo);                                                                                   \
  }

#if CAL_COLS == 16
ARM(explicit_direct, Direct, false)
ARM(fifo_direct, Direct, true)
#endif
ARM(explicit_plain, Plain, false)
ARM(explicit_padded, Padded, false)
ARM(fifo_plain, Plain, true)
ARM(fifo_padded, Padded, true)

#ifndef CAL_DEVICE_ONLY
void launchV2M(int route, bool fifo, uint16_t* src, uint16_t* prepacked, uint16_t* identity,
               uint16_t* initial, float* output, uint16_t* raw, int readers, int mode, int verify,
               void* stream) {
#define LAUNCH(name)                                                                                        \
  name<<<1, nullptr, stream>>>(reinterpret_cast<Elem*>(src), reinterpret_cast<Elem*>(prepacked),            \
                               reinterpret_cast<Elem*>(identity), reinterpret_cast<Elem*>(initial), output, \
                               reinterpret_cast<Elem*>(raw), readers, mode, verify)
#if CAL_COLS == 16
  if (route == Direct) {
    if (fifo) {
      LAUNCH(fifo_direct);
    } else {
      LAUNCH(explicit_direct);
    }
    return;
  }
#endif
  if (route == Plain) {
    if (fifo) {
      LAUNCH(fifo_plain);
    } else {
      LAUNCH(explicit_plain);
    }
  } else {
    if (fifo) {
      LAUNCH(fifo_padded);
    } else {
      LAUNCH(explicit_padded);
    }
  }
#undef LAUNCH
}
#endif
