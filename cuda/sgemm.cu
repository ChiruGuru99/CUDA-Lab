// FP32 matrix multiply C = A * B (row-major), optimised step by step and compared against cuBLAS.
//   k1  naive: one thread per output, threadIdx.x walks rows -> uncoalesced loads and stores
//   k2  coalesced: consecutive threads own consecutive columns
//   k3  shared-memory tiling (32x32 tiles)
//   k4  1D register blocking: each thread computes TM=8 outputs of a column
//   k5  2D register blocking: each thread computes an 8x8 output tile from register-cached operands
// Build: make   Run: ./bin/sgemm [size ...]   (square sizes, multiples of 128)
#include <cmath>
#include <random>
#include <string>
#include <cublas_v2.h>
#include "common.cuh"

#define CUBLAS_CHECK(call)                                                       \
  do {                                                                           \
    cublasStatus_t st_ = (call);                                                 \
    if (st_ != CUBLAS_STATUS_SUCCESS) {                                          \
      std::fprintf(stderr, "cuBLAS error %d at %s:%d\n", st_, __FILE__, __LINE__); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

__global__ void sgemm_naive(int M, int N, int K, const float* A, const float* B, float* C) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;  // neighbours in a warp hit different rows
  const int col = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < M && col < N) {
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
  }
}

template <int BS>
__global__ void sgemm_coalesced(int M, int N, int K, const float* A, const float* B, float* C) {
  const int row = blockIdx.x * BS + threadIdx.x / BS;
  const int col = blockIdx.y * BS + threadIdx.x % BS;  // neighbours read neighbouring B and C
  if (row < M && col < N) {
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
  }
}

template <int BS>
__global__ void sgemm_smem(int M, int N, int K, const float* A, const float* B, float* C) {
  __shared__ float As[BS * BS];
  __shared__ float Bs[BS * BS];
  const int tr = threadIdx.x / BS, tc = threadIdx.x % BS;
  const int row = blockIdx.x * BS + tr, col = blockIdx.y * BS + tc;
  float acc = 0.f;
  for (int k0 = 0; k0 < K; k0 += BS) {
    As[tr * BS + tc] = (row < M && k0 + tc < K) ? A[row * K + k0 + tc] : 0.f;
    Bs[tr * BS + tc] = (k0 + tr < K && col < N) ? B[(k0 + tr) * N + col] : 0.f;
    __syncthreads();
    for (int k = 0; k < BS; ++k) acc += As[tr * BS + k] * Bs[k * BS + tc];
    __syncthreads();
  }
  if (row < M && col < N) C[row * N + col] = acc;
}

// Assumes M % BM == 0, N % BN == 0, K % BK == 0 (checked on the host).
template <int BM, int BN, int BK, int TM>
__global__ void __launch_bounds__((BM * BN) / TM)
    sgemm_1d_blocktile(int M, int N, int K, const float* A, const float* B, float* C) {
  static_assert(BM * BK == (BM * BN) / TM && BK * BN == (BM * BN) / TM,
                "one shared-memory element per thread per tile");
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];
  const int t_col = threadIdx.x % BN, t_row = threadIdx.x / BN;
  const int a_row = threadIdx.x / BK, a_col = threadIdx.x % BK;
  const int b_row = threadIdx.x / BN, b_col = threadIdx.x % BN;
  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;

  float acc[TM] = {0.f};
  for (int k0 = 0; k0 < K; k0 += BK) {
    As[a_row * BK + a_col] = A[a_row * K + a_col];
    Bs[b_row * BN + b_col] = B[b_row * N + b_col];
    __syncthreads();
    A += BK;
    B += BK * N;
    for (int k = 0; k < BK; ++k) {
      const float b = Bs[k * BN + t_col];  // reused TM times from a register
      for (int i = 0; i < TM; ++i) acc[i] += As[(t_row * TM + i) * BK + k] * b;
    }
    __syncthreads();
  }
  for (int i = 0; i < TM; ++i) C[(t_row * TM + i) * N + t_col] = acc[i];
}

template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM * BN) / (TM * TN))
    sgemm_2d_blocktile(int M, int N, int K, const float* A, const float* B, float* C) {
  constexpr int THREADS = (BM * BN) / (TM * TN);
  constexpr int A_STRIDE = THREADS / BK;  // rows of As loaded per pass
  constexpr int B_STRIDE = THREADS / BN;  // rows of Bs loaded per pass
  static_assert(THREADS % BK == 0 && THREADS % BN == 0, "tile loads must divide evenly");
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];
  const int t_col = threadIdx.x % (BN / TN), t_row = threadIdx.x / (BN / TN);
  const int a_row = threadIdx.x / BK, a_col = threadIdx.x % BK;
  const int b_row = threadIdx.x / BN, b_col = threadIdx.x % BN;
  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;

  float acc[TM * TN] = {0.f};
  float reg_m[TM], reg_n[TN];
  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int off = 0; off < BM; off += A_STRIDE) As[(a_row + off) * BK + a_col] = A[(a_row + off) * K + a_col];
    for (int off = 0; off < BK; off += B_STRIDE) Bs[(b_row + off) * BN + b_col] = B[(b_row + off) * N + b_col];
    __syncthreads();
    A += BK;
    B += BK * N;
    for (int k = 0; k < BK; ++k) {
      for (int i = 0; i < TM; ++i) reg_m[i] = As[(t_row * TM + i) * BK + k];
      for (int j = 0; j < TN; ++j) reg_n[j] = Bs[k * BN + t_col * TN + j];
      for (int i = 0; i < TM; ++i)  // outer product: TM*TN FMAs per TM+TN shared-memory loads
        for (int j = 0; j < TN; ++j) acc[i * TN + j] += reg_m[i] * reg_n[j];
    }
    __syncthreads();
  }
  for (int i = 0; i < TM; ++i)
    for (int j = 0; j < TN; ++j) C[(t_row * TM + i) * N + t_col * TN + j] = acc[i * TN + j];
}

int main(int argc, char** argv) {
  std::vector<int> sizes;
  for (int i = 1; i < argc; ++i) sizes.push_back(std::atoi(argv[i]));
  if (sizes.empty()) sizes = {1024, 2048, 4096};
  device_info();

  cublasHandle_t handle;
  CUBLAS_CHECK(cublasCreate(&handle));
  CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));  // plain FP32, no TF32 shortcuts

  for (const int n : sizes) {
    if (n % 128 != 0) { std::fprintf(stderr, "size %d is not a multiple of 128, skipped\n", n); continue; }
    const int M = n, N = n, K = n;
    const size_t bytes = size_t(n) * n * sizeof(float);
    std::vector<float> hA(size_t(n) * n), hB(size_t(n) * n), hRef(size_t(n) * n), hC(size_t(n) * n);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (auto& x : hA) x = dist(rng);
    for (auto& x : hB) x = dist(rng);

    float *A, *B, *C, *Ref;
    CUDA_CHECK(cudaMalloc(&A, bytes));
    CUDA_CHECK(cudaMalloc(&B, bytes));
    CUDA_CHECK(cudaMalloc(&C, bytes));
    CUDA_CHECK(cudaMalloc(&Ref, bytes));
    CUDA_CHECK(cudaMemcpy(A, hA.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B, hB.data(), bytes, cudaMemcpyHostToDevice));

    // cuBLAS is column-major: computing C^T = B^T * A^T gives row-major C = A * B.
    const float alpha = 1.f, beta = 0.f;
    auto cublas = [&](float* out) {
      CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, out, N));
    };
    cublas(Ref);
    CUDA_CHECK(cudaMemcpy(hRef.data(), Ref, bytes, cudaMemcpyDeviceToHost));

    const double flops = 2.0 * M * N * K;
    const int iters = n >= 4096 ? 5 : 10;
    const float cublas_ms = time_ms([&] { cublas(C); }, 2, iters);
    std::printf("Size %d x %d x %d\n\n| kernel | time (ms) | GFLOP/s | %% of cuBLAS | check |\n|---|---|---|---|---|\n", M, N, K);

    auto run = [&](const std::string& name, auto launch) {
      CUDA_CHECK(cudaMemset(C, 0, bytes));
      const float ms = time_ms(launch, 1, iters);
      CUDA_CHECK(cudaMemcpy(hC.data(), C, bytes, cudaMemcpyDeviceToHost));
      double max_err = 0.0;
      for (size_t i = 0; i < hC.size(); ++i) max_err = std::fmax(max_err, std::fabs(hC[i] - hRef[i]));
      std::printf("| %-30s | %9.2f | %8.0f | %5.1f%% | %s (max abs err %.1e) |\n", name.c_str(), ms,
                  flops / (ms * 1e-3) / 1e9, 100.0 * cublas_ms / ms, max_err < 1e-2 ? "ok" : "FAIL", max_err);
    };

    run("k1 naive", [&] {
      sgemm_naive<<<dim3(M / 32, N / 32), dim3(32, 32)>>>(M, N, K, A, B, C);
    });
    run("k2 coalesced", [&] {
      sgemm_coalesced<32><<<dim3(M / 32, N / 32), 32 * 32>>>(M, N, K, A, B, C);
    });
    run("k3 shared-memory tiling", [&] {
      sgemm_smem<32><<<dim3(M / 32, N / 32), 32 * 32>>>(M, N, K, A, B, C);
    });
    run("k4 1D register blocking", [&] {
      sgemm_1d_blocktile<64, 64, 8, 8><<<dim3(N / 64, M / 64), (64 * 64) / 8>>>(M, N, K, A, B, C);
    });
    run("k5 2D register blocking", [&] {
      sgemm_2d_blocktile<128, 128, 8, 8, 8><<<dim3(N / 128, M / 128), (128 * 128) / 64>>>(M, N, K, A, B, C);
    });
    std::printf("| %-30s | %9.2f | %8.0f | 100.0%% | reference |\n\n", "cuBLAS sgemm (baseline)", cublas_ms,
                flops / (cublas_ms * 1e-3) / 1e9);

    CUDA_CHECK(cudaFree(A));
    CUDA_CHECK(cudaFree(B));
    CUDA_CHECK(cudaFree(C));
    CUDA_CHECK(cudaFree(Ref));
  }
  CUBLAS_CHECK(cublasDestroy(handle));
  return 0;
}
