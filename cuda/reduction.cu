// Parallel sum reduction, optimised step by step and compared against CUB.
//   v0  interleaved addressing (divergent modulo branch)
//   v1  sequential addressing (no divergence, no shared-memory bank conflicts)
//   v2  first add during the global load (half the blocks)
//   v3  v2 + warp-shuffle tail (no __syncthreads for the last 32 lanes)
//   v4  grid-stride loop, float4 loads, shuffle-only block reduce, two launches total
// Build: make   Run: ./bin/reduction [n]
#include <cmath>
#include <random>
#include <string>
#include <cub/cub.cuh>
#include "common.cuh"

constexpr int THREADS = 256;

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

// Sum across the block; the result is valid in thread 0.
__device__ __forceinline__ float block_sum(float v) {
  __shared__ float warp_partial[32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) warp_partial[warp] = v;
  __syncthreads();
  v = (threadIdx.x < (blockDim.x >> 5)) ? warp_partial[lane] : 0.f;
  if (warp == 0) v = warp_sum(v);
  return v;
}

__global__ void reduce_v0(const float* in, float* out, int n) {
  extern __shared__ float s[];
  const unsigned tid = threadIdx.x, i = blockIdx.x * blockDim.x + tid;
  s[tid] = i < n ? in[i] : 0.f;
  __syncthreads();
  for (unsigned stride = 1; stride < blockDim.x; stride *= 2) {
    if (tid % (2 * stride) == 0) s[tid] += s[tid + stride];  // half the warp idles, modulo is slow
    __syncthreads();
  }
  if (tid == 0) out[blockIdx.x] = s[0];
}

__global__ void reduce_v1(const float* in, float* out, int n) {
  extern __shared__ float s[];
  const unsigned tid = threadIdx.x, i = blockIdx.x * blockDim.x + tid;
  s[tid] = i < n ? in[i] : 0.f;
  __syncthreads();
  for (unsigned stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) s[tid] += s[tid + stride];  // contiguous active threads
    __syncthreads();
  }
  if (tid == 0) out[blockIdx.x] = s[0];
}

__global__ void reduce_v2(const float* in, float* out, int n) {
  extern __shared__ float s[];
  const unsigned tid = threadIdx.x, i = blockIdx.x * (blockDim.x * 2) + tid;
  float v = i < n ? in[i] : 0.f;
  if (i + blockDim.x < n) v += in[i + blockDim.x];  // every thread does useful work on load
  s[tid] = v;
  __syncthreads();
  for (unsigned stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) s[tid] += s[tid + stride];
    __syncthreads();
  }
  if (tid == 0) out[blockIdx.x] = s[0];
}

__global__ void reduce_v3(const float* in, float* out, int n) {
  extern __shared__ float s[];
  const unsigned tid = threadIdx.x, i = blockIdx.x * (blockDim.x * 2) + tid;
  float v = i < n ? in[i] : 0.f;
  if (i + blockDim.x < n) v += in[i + blockDim.x];
  s[tid] = v;
  __syncthreads();
  for (unsigned stride = blockDim.x / 2; stride > 32; stride >>= 1) {
    if (tid < stride) s[tid] += s[tid + stride];
    __syncthreads();
  }
  if (tid < 32) {
    v = warp_sum(s[tid] + s[tid + 32]);  // registers + shuffles replace 6 shared-memory rounds
    if (tid == 0) out[blockIdx.x] = v;
  }
}

__global__ void reduce_v4(const float* __restrict__ in, float* __restrict__ out, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const float4* in4 = reinterpret_cast<const float4*>(in);  // cudaMalloc gives 256-byte alignment
  const int n4 = n / 4;
  float v = 0.f;
  for (int i = idx; i < n4; i += stride) {
    const float4 q = in4[i];
    v += (q.x + q.y) + (q.z + q.w);
  }
  for (int i = n4 * 4 + idx; i < n; i += stride) v += in[i];  // tail when n % 4 != 0
  v = block_sum(v);
  if (threadIdx.x == 0) out[blockIdx.x] = v;
}

// Re-launches `kernel` on its own partial sums until one value is left; returns where it is.
template <typename Kernel>
float* reduce_multipass(Kernel kernel, int elems_per_block, const float* in, float* buf_a,
                        float* buf_b, int n) {
  const float* src = in;
  float* dst = buf_a;
  while (true) {
    const int blocks = (n + elems_per_block - 1) / elems_per_block;
    kernel<<<blocks, THREADS, THREADS * sizeof(float)>>>(src, dst, n);
    if (blocks == 1) return dst;
    n = blocks;
    src = dst;
    dst = (dst == buf_a) ? buf_b : buf_a;
  }
}

int main(int argc, char** argv) {
  const int n = argc > 1 ? std::atoi(argv[1]) : (1 << 25);  // 32M floats = 128 MiB
  const DeviceInfo dev = device_info();

  std::vector<float> h(n);
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(0.f, 1.f);
  double expected = 0.0;
  for (auto& x : h) { x = dist(rng); expected += x; }

  float *d_in, *buf_a, *buf_b;
  const int max_blocks = (n + THREADS - 1) / THREADS;
  CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&buf_a, max_blocks * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&buf_b, max_blocks * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_in, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));

  const int grid_v4 = dev.prop.multiProcessorCount * 8;

  // CUB baseline needs its own scratch space.
  void* cub_tmp = nullptr;
  size_t cub_bytes = 0;
  CUDA_CHECK(cub::DeviceReduce::Sum(cub_tmp, cub_bytes, d_in, buf_a, n));
  CUDA_CHECK(cudaMalloc(&cub_tmp, cub_bytes));

  float* result = nullptr;
  auto report = [&](const std::string& name, float ms) {
    float got = 0.f;
    CUDA_CHECK(cudaMemcpy(&got, result, sizeof(float), cudaMemcpyDeviceToHost));
    const double rel = std::fabs(got - expected) / expected;
    const double gbps = n * sizeof(float) / (ms * 1e-3) / 1e9;
    std::printf("| %-34s | %8.3f | %7.1f | %5.1f%% | %s (rel err %.1e) |\n", name.c_str(), ms, gbps,
                100.0 * gbps / dev.peak_gbps, rel < 1e-4 ? "ok" : "FAIL", rel);
  };

  std::printf("Sum of %d floats (%.0f MiB)\n\n", n, n * 4.0 / (1 << 20));
  std::printf("| kernel | time (ms) | GB/s | %% of peak | check |\n|---|---|---|---|---|\n");

  float ms;
  ms = time_ms([&] { result = reduce_multipass(reduce_v0, THREADS, d_in, buf_a, buf_b, n); });
  report("v0 interleaved (divergent)", ms);
  ms = time_ms([&] { result = reduce_multipass(reduce_v1, THREADS, d_in, buf_a, buf_b, n); });
  report("v1 sequential addressing", ms);
  ms = time_ms([&] { result = reduce_multipass(reduce_v2, 2 * THREADS, d_in, buf_a, buf_b, n); });
  report("v2 first add during load", ms);
  ms = time_ms([&] { result = reduce_multipass(reduce_v3, 2 * THREADS, d_in, buf_a, buf_b, n); });
  report("v3 + warp-shuffle tail", ms);
  ms = time_ms([&] {
    reduce_v4<<<grid_v4, THREADS>>>(d_in, buf_a, n);
    reduce_v4<<<1, 1024>>>(buf_a, buf_b, grid_v4);
    result = buf_b;
  });
  report("v4 grid-stride + float4 + shuffle", ms);
  ms = time_ms([&] {
    cub::DeviceReduce::Sum(cub_tmp, cub_bytes, d_in, buf_a, n);
    result = buf_a;
  });
  report("CUB DeviceReduce::Sum (baseline)", ms);

  CUDA_CHECK(cudaFree(cub_tmp));
  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(buf_a));
  CUDA_CHECK(cudaFree(buf_b));
  return 0;
}
