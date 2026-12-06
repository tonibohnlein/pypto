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

void launchV2M(int route, bool fifo, uint16_t* src, uint16_t* prepacked, uint16_t* identity,
               uint16_t* initial, float* output, uint16_t* raw, int readers, int mode, int verify,
               void* stream);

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

void run(const std::string& dir, int launches, int route, bool fifo, int fanout, int mode, bool verify,
         aclrtStream stream) {
  const auto file = [&](const char* name, size_t size) { return readFile(dir + "/" + name, size); };
  constexpr size_t tileElements = CAL_ROWS * CAL_COLS;
  const bool wrap = mode == 4;
  const auto nd = file("nd.bin", (wrap ? fanout : 1) * tileElements * 2);
  const auto packed = file("packed.bin", (CAL_ROWS + (route == 2)) * CAL_COLS * 2);
  const auto identity = file("identity.bin", CAL_COLS * CAL_COLS * 2);
  const auto initial = file("l1_initial.bin", fanout * (2 * kGuard + tileElements * 2));
  const auto outStart = file("out_initial.bin", fanout * tileElements * 4);
  const auto rawStart = file("raw_initial.bin", initial.size());
  const auto outExpected = file("out_expected.bin", outStart.size());
  const auto rawExpected = file("raw_expected.bin", rawStart.size());
  Buffer a("flat input", nd);
  Buffer b("prepacked input", packed);
  Buffer i("identity input", identity);
  Buffer l1("L1 initializer", initial);
  Buffer out("Cube output", outStart);
  Buffer raw("physical readback", rawStart);
  for (int index = 0; index < launches; ++index) {
    if (index == launches - 1 && index != 0) {
      out.restore();
      raw.restore();
    }
    launchV2M(route, fifo, a.data<uint16_t>(), b.data<uint16_t>(), i.data<uint16_t>(), l1.data<uint16_t>(),
              out.data<float>(), raw.data<uint16_t>(), fanout, mode, verify, stream);
    check(aclrtSynchronizeStreamWithTimeout(stream, 1800000));
    if (index == 0 || index == launches - 1) {
      out.expect(outExpected);
      raw.expect(rawExpected);
      std::printf("EXACT launch=%d\n", index);
      if (mode == 0 || mode == 1 || wrap) {
        std::printf("EXACT launch=%d Mat destinations=%d physical=%d\n", index, fanout,
                    static_cast<int>(verify));
      }
      std::fflush(stdout);
    }
  }
  a.expect(nd);
  b.expect(packed);
  i.expect(identity);
  l1.expect(initial);
  std::printf("EXACT guards and read-only inputs\n");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const char* soc = std::getenv("CAMODEL_SOC_VERSION");
    if (argc != 8 || !soc || std::string(soc) != "Ascend950PR_9599") {
      throw std::runtime_error("run through the Ascend950PR_9599 simulator collector");
    }
    const int launches = std::stoi(argv[2]);
    const int route = std::stoi(argv[3]);
    const bool fifo = std::stoi(argv[4]) != 0;
    const int fanout = std::stoi(argv[5]);
    const int mode = std::stoi(argv[6]);
    const bool verify = std::stoi(argv[7]) != 0;
    const bool component = mode == 2 || mode == 3;
    const bool wrap = mode == 4;
    if (launches < 1 || route < 0 || route > 2 || (route == 0 && CAL_COLS != 16) || mode < 0 || mode > 4 ||
        (!wrap && fanout != 1 && fanout != 2 && fanout != 4) ||
        (component && (route == 0 || fanout != 1 || fifo || verify)) ||
        (wrap && (route != 1 || !fifo || !verify || fanout != 6 || CAL_ROWS != 16 || CAL_COLS != 16))) {
      throw std::runtime_error("invalid fixture arguments");
    }
    check(aclInit(nullptr));
    check(aclrtSetDevice(0));  // Device 0 of the linked software camodel.
    aclrtStream stream{};
    check(aclrtCreateStream(&stream));
    run(argv[1], launches, route, fifo, fanout, mode, verify, stream);
    check(aclrtDestroyStream(stream));
    check(aclrtResetDevice(0));
    check(aclFinalize());
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
