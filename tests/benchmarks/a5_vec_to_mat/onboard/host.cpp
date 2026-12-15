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
#include <acl/acl.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

void launchV2M(int route, uint16_t* src, uint16_t* prepacked, uint16_t* identity, uint16_t* initial,
               float* output, uint16_t* raw, int epochs, int streamed, int perSlot, int verify, void* stream);

namespace {
constexpr size_t kGuard = 512;

void check(aclError result) {
  if (result != ACL_SUCCESS) {
    throw std::runtime_error("ACL status " + std::to_string(result));
  }
}

std::vector<char> readFile(const std::string& path, size_t size) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file || file.tellg() != static_cast<std::streamoff>(size)) {
    throw std::runtime_error("wrong size for " + path);
  }
  file.seekg(0);
  std::vector<char> bytes(size);
  if (!file.read(bytes.data(), size)) {
    throw std::runtime_error("short read from " + path);
  }
  return bytes;
}

struct Buffer {
  Buffer(std::string name, const std::vector<char>& payload)
      : name(std::move(name)), initial(2 * kGuard + payload.size(), static_cast<char>(0xd3)) {
    std::copy(payload.begin(), payload.end(), initial.begin() + kGuard);
    check(aclrtMalloc(&device, initial.size(), ACL_MEM_MALLOC_HUGE_FIRST));
    restore();
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { aclrtFree(device); }
  void restore() const {
    check(aclrtMemcpy(device, initial.size(), initial.data(), initial.size(), ACL_MEMCPY_HOST_TO_DEVICE));
  }
  template <typename T>
  T* data() const {
    return reinterpret_cast<T*>(static_cast<char*>(device) + kGuard);
  }
  void expect(const std::vector<char>& payload) const {
    std::vector<char> expected = initial;
    std::copy(payload.begin(), payload.end(), expected.begin() + kGuard);
    std::vector<char> actual(expected.size());
    check(aclrtMemcpy(actual.data(), actual.size(), device, actual.size(), ACL_MEMCPY_DEVICE_TO_HOST));
    auto mismatch = std::mismatch(actual.begin(), actual.end(), expected.begin());
    if (mismatch.first != actual.end()) {
      auto offset = mismatch.first - actual.begin() - static_cast<std::ptrdiff_t>(kGuard);
      throw std::runtime_error(name + " mismatch at payload-relative byte " + std::to_string(offset) +
                               " expected " + std::to_string(static_cast<unsigned char>(*mismatch.second)) +
                               " got " + std::to_string(static_cast<unsigned char>(*mismatch.first)));
    }
  }
  std::string name;
  std::vector<char> initial;
  void* device = nullptr;
};

void run(const std::string& dir, int epochs, bool streamed, bool perSlot, int batch, aclrtStream stream) {
  constexpr size_t tile = CAL_ROWS * CAL_COLS * 2;
  constexpr size_t l1Bytes = 4 * (tile + 2 * kGuard);
  constexpr size_t outBytes = 4 * tile * 2;
  constexpr size_t maxPitch = (CAL_ROWS + 1) * CAL_COLS * 2;
  const auto file = [&](const std::string& name, size_t size) {
    return readFile(dir + "/" + name + ".bin", size);
  };
  const auto nd = file("nd", tile * (streamed ? epochs : 2));
  const auto eye = file("identity", CAL_COLS * CAL_COLS * 2);
  const auto guards = file("l1", l1Bytes);
  const auto poison = file("poison", maxPitch);
  const auto expected = file("output", outBytes * (streamed ? epochs : 1));
  const auto shortened = file("shortened", expected.size());
  const auto sequence = file("sequence", outBytes * epochs);
  auto full = expected;
  full.insert(full.end(), sequence.begin(), sequence.end());
  const std::vector<char> rawStart(l1Bytes + epochs * maxPitch, char(0xa9));
  Buffer src("input", nd), identity("identity", eye), initial("L1 guards", guards), pad("poison", poison);
  Buffer raw("packed bytes", rawStart), out("output", std::vector<char>(full.size(), char(0xd5)));
  auto dispatch = [&](int route, int trips, bool verify) {
    launchV2M(route, src.data<uint16_t>(), pad.data<uint16_t>(), identity.data<uint16_t>(),
              initial.data<uint16_t>(), out.data<float>(), raw.data<uint16_t>(), trips, streamed, perSlot,
              verify, stream);
  };
  auto sync = [&]() { check(aclrtSynchronizeStreamWithTimeout(stream, 10000)); };
  auto timed = expected;
  timed.resize(full.size(), char(0xd5));
  auto wrong = shortened;
  wrong.resize(full.size(), char(0xd5));
  if (wrong == timed) throw std::runtime_error("indistinguishable trip-count control");
  for (int route : {0, 1}) {
#ifndef CAL_GENERATED
    out.restore();
    dispatch(route, epochs - 1, false);
    sync();
    out.expect(wrong);
#endif
    raw.restore();
    out.restore();
    dispatch(route, epochs, true);
    sync();
    out.expect(full);
    raw.expect(file("raw" + std::to_string(route), rawStart.size()));
    std::printf("EXACT route=%d epochs=%d sequence, NZ, guards\n", route, epochs);
  }
  aclrtEvent begin{}, end{};
  check(aclrtCreateEventExWithFlag(&begin, ACL_EVENT_TIME_LINE));
  check(aclrtCreateEventExWithFlag(&end, ACL_EVENT_TIME_LINE));
  raw.restore();
  for (int block = 0; block < 6; ++block) {
    const int first = block % 2;
    for (int pair = 0; pair < 2; ++pair) {
      const bool control = (block + pair) % 2;
      for (int arm = 0; arm < 2; ++arm) {
        const int label = first ^ arm;
        const int route = control ? 0 : label;
        out.restore();
        for (int i = 0; i < 5; ++i) dispatch(route, epochs, false);
        sync();
        out.expect(timed);
        out.restore();
        std::printf("TIME %d %d %d %d", block, control, label, route);
        for (int i = 0; i < 21; ++i) {
          check(aclrtRecordEvent(begin, stream));
          for (int j = 0; j < batch; ++j) dispatch(route, epochs, false);
          check(aclrtRecordEvent(end, stream));
          check(aclrtSynchronizeEventWithTimeout(end, 10000));
          float ms = 0;
          check(aclrtEventElapsedTime(&ms, begin, end));
          if (!(ms > 0)) throw std::runtime_error("invalid event interval");
          std::printf(" %.3f", ms * 1e6 / batch);
        }
        std::printf("\n");
        out.expect(timed);
        raw.expect(rawStart);
      }
    }
  }
  check(aclrtDestroyEvent(begin));
  check(aclrtDestroyEvent(end));
  src.expect(nd);
  identity.expect(eye);
  initial.expect(guards);
  pad.expect(poison);
  std::printf("EXACT all timed outputs, inputs and guards\n");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const char* logical = std::getenv("TASK_DEVICE");
    if (argc != 6 || !logical || std::string(logical) != "0") {
      throw std::runtime_error("expected one TaskQueue device and DIR EPOCHS STREAMED PER_SLOT BATCH");
    }
    const int device = std::stoi(logical);
    const int epochs = std::stoi(argv[2]);
    const int batch = std::stoi(argv[5]);
    if ((epochs != 16 && epochs != 64) || batch < 1 || batch > 32) throw std::runtime_error("bad length");
#ifdef CAL_GENERATED
    if (epochs != 64 || std::stoi(argv[3]) != CAL_STREAMED) throw std::runtime_error("wrong replay geometry");
#endif
    check(aclInit(nullptr));
    check(aclrtSetDevice(device));
    const std::string soc = aclrtGetSocName();
    std::printf("SOC %s device=%d\n", soc.c_str(), device);
    if (soc.find("Ascend950PR") != 0) throw std::runtime_error("need Ascend950PR");
    aclrtStream stream{};
    check(aclrtCreateStream(&stream));
    run(argv[1], epochs, std::stoi(argv[3]), std::stoi(argv[4]), batch, stream);
    check(aclrtDestroyStream(stream));
    check(aclrtResetDevice(device));
    check(aclFinalize());
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
