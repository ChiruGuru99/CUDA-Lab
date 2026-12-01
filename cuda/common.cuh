// Shared helpers for the CUDA-Lab benchmarks: error checking, event timing, device info.
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                            \
  do {                                                                              \
    cudaError_t err_ = (call);                                                      \
    if (err_ != cudaSuccess) {                                                      \
      std::fprintf(stderr, "CUDA error '%s' at %s:%d\n", cudaGetErrorString(err_),  \
                   __FILE__, __LINE__);                                             \
      std::exit(1);                                                                 \
    }                                                                               \
  } while (0)

// Median time in ms of `launch()` over `iters` runs, measured with CUDA events after `warmup` runs.
template <typename F>
float time_ms(F launch, int warmup = 3, int iters = 20) {
  for (int i = 0; i < warmup; ++i) launch();
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> t(iters);
  for (int i = 0; i < iters; ++i) {
    CUDA_CHECK(cudaEventRecord(start));
    launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&t[i], start, stop));
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  std::sort(t.begin(), t.end());
  return t[iters / 2];
}

struct DeviceInfo {
  cudaDeviceProp prop;
  double peak_gbps;  // theoretical DRAM bandwidth
};

inline DeviceInfo device_info() {
  DeviceInfo d{};
  int dev = 0, mem_khz = 0, bus_bits = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&d.prop, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev));
  d.peak_gbps = 2.0 * mem_khz * 1e3 * (bus_bits / 8.0) / 1e9;  // DDR: two transfers per clock
  std::printf("Device: %s | sm_%d%d | %d SMs | peak DRAM bandwidth %.0f GB/s\n\n", d.prop.name,
              d.prop.major, d.prop.minor, d.prop.multiProcessorCount, d.peak_gbps);
  return d;
}
