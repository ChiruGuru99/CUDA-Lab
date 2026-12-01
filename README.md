# CUDA-Lab

GPU kernels optimised one step at a time, each checked for correctness and measured:

- **CUDA (C++)**: parallel sum reduction and FP32 SGEMM, compared against CUB and cuBLAS on an NVIDIA Tesla T4.
- **WebGPU (WGSL)** compute shaders and **WebGL2 (GLSL ES 3.0)** fragment shaders: the same matrix multiply in the browser.

Every kernel's output is checked against a reference: CUB, cuBLAS, or a float64 CPU dot product.

## Layout

| Path | What it is |
|---|---|
| `cuda/reduction.cu` | Sum reduction v0 to v4 plus a CUB baseline; reports GB/s and % of peak DRAM bandwidth |
| `cuda/sgemm.cu` | SGEMM k1 to k5 plus a cuBLAS baseline; reports GFLOP/s and % of cuBLAS |
| `cuda/common.cuh` | `CUDA_CHECK`, CUDA-event timing (median of N runs), device info |
| `web/shaders/*.wgsl` | WebGPU matmul: naive, workgroup-memory tiling, 4x4 register blocking |
| `web/shaders/*.glsl` | WebGL2 matmul: naive fragment shader, vec4-packed fragment shader |
| `web/index.html` | Browser benchmark page (WebGPU timestamp queries when available) |
| `kaggle/make_notebook.py` | Generates a Kaggle notebook that builds, runs and profiles the CUDA code on a T4 |

## Optimisation steps

**Reduction** (memory-bound, so the target is DRAM bandwidth)

| Step | Change | Why it helps |
|---|---|---|
| v0 | Interleaved addressing with `tid % (2*stride)` | Baseline: divergent warps and a slow modulo |
| v1 | Sequential addressing | Active threads stay contiguous, so warps retire whole and shared memory has no bank conflicts |
| v2 | First add during the global load | Every thread does useful work on load; half as many blocks |
| v3 | Warp-shuffle tail | The last 32 lanes reduce in registers with `__shfl_down_sync`, no `__syncthreads` |
| v4 | Grid-stride loop, `float4` loads, shuffle-only block reduce | 128-bit loads, a fixed grid sized to the SM count, two launches in total |

**SGEMM** (compute-bound once memory traffic is under control)

| Step | Change | Why it helps |
|---|---|---|
| k1 | One thread per output, `threadIdx.x` walks rows | Baseline: uncoalesced loads and stores |
| k2 | Consecutive threads own consecutive columns | Coalesced access to B and C |
| k3 | 32x32 shared-memory tiles | Each global value is loaded once per tile instead of once per output |
| k4 | 1D register blocking (8 outputs per thread) | A value of B is reused 8 times from a register |
| k5 | 2D register blocking (8x8 outputs per thread, 128x128 block tile) | 64 FMAs per 16 shared-memory loads (outer product) |

## Results

### CUDA on Tesla T4 (Google Colab, CUDA 13.0, Dec 2026)

Full output, ptxas register counts and Nsight Compute notes: [results/t4_colab_2026-12-02.md](results/t4_colab_2026-12-02.md).

**Reduction**, 32M floats (128 MiB). The T4's theoretical peak is 320 GB/s.

| Kernel | Time (ms) | GB/s | % of peak |
|---|---|---|---|
| v0 interleaved (divergent) | 4.677 | 28.7 | 9.0% |
| v1 sequential addressing | 3.076 | 43.6 | 13.6% |
| v2 first add during load | 1.597 | 84.1 | 26.3% |
| v3 + warp-shuffle tail | 0.936 | 143.4 | 44.8% |
| v4 grid-stride + float4 + shuffle | 0.506 | 265.3 | 82.9% |
| CUB `DeviceReduce::Sum` | 0.506 | 265.1 | 82.8% |

v4 is 9.2x faster than v0 and matches CUB.

**SGEMM**, FP32, GFLOP/s. All outputs match cuBLAS.

| Kernel | 1024³ | 2048³ | 4096³ | 4096³ % of cuBLAS |
|---|---|---|---|---|
| k1 naive | 61 | 61 | 62 | 1.7% |
| k2 coalesced | 814 | 531 | 505 | 13.7% |
| k3 shared-memory tiling | 825 | 834 | 804 | 21.7% |
| k4 1D register blocking | 1,893 | 1,764 | 1,723 | 46.6% |
| k5 2D register blocking | 3,073 | 3,297 | 2,914 | 78.7% |
| cuBLAS sgemm | 6,081 | 7,157 | 3,701 | 100% |

At 4096³, k5 is 47x faster than k1. Nsight Compute shows k5's occupancy capped at 50% (37% achieved) by its 121 registers per thread, so that is the next thing to fix.

### Browser, Intel HD Graphics 520 (laptop iGPU), Chrome, Dec 2026

FP32 matmul, median of 5 runs after a warm-up. WebGPU is timed with GPU timestamp queries; WebGL2 is timed by wall clock (draw plus a 1-pixel `readPixels` to wait for the GPU). All outputs pass the CPU check (relative error below 1e-7).

| Kernel | 512 x 512 (GFLOP/s) | 1024 x 1024 (GFLOP/s) | 1024 speed-up vs naive |
|---|---|---|---|
| WGSL naive | 3.4 | 2.2 | 1x |
| WGSL workgroup-memory tiling | 23.8 | 18.8 | 8.6x |
| WGSL 4x4 register blocking | 75.9 | 64.8 | 29.6x |
| GLSL naive (1 output per fragment) | 10.0 | 9.3 | 4.2x |
| GLSL vec4-packed (4 outputs per fragment) | 51.6 | 50.5 | 23.1x |

## Running it

CUDA (needs an NVIDIA GPU and the CUDA toolkit):

```bash
make ARCH=sm_75          # sm_75 = Turing (T4); use your GPU's compute capability
./bin/reduction          # default 32M floats
./bin/sgemm 1024 2048 4096
```

No local NVIDIA GPU? `python kaggle/make_notebook.py` writes `kaggle/notebook/` (Kaggle T4) and `colab/cuda-lab-colab.ipynb`. Upload the Colab notebook, choose a T4 runtime, and use Run all.

Browser:

```bash
python -m http.server 8765 -d web
```

Then open http://localhost:8765 in Chrome or Edge.

## Next steps

- SGEMM k6: `float4` global loads and a transposed `As` tile for vectorised shared-memory reads.
- SGEMM k7: warp tiling, so each warp owns a contiguous sub-tile.
- Lift k5's register-limited occupancy (`__launch_bounds__` minimum blocks per SM, or a smaller per-thread tile) and re-profile.
- Even out the SM load imbalance that Nsight Compute flagged for k5 (estimated 18% speed-up).
