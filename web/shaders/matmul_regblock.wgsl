// 64x64 output tile per workgroup, 4x4 outputs per invocation held in registers.
// Each k step loads 4 + 4 values from workgroup memory and does 16 FMAs (outer product).
struct Dims { M: u32, N: u32, K: u32, pad: u32 }

@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
@group(0) @binding(3) var<uniform> d: Dims;

const BM = 64u;
const BN = 64u;
const BK = 16u;
const TM = 4u;
const TN = 4u;
const THREADS = 256u;  // 16 x 16

var<workgroup> As: array<f32, 1024>;  // BM * BK
var<workgroup> Bs: array<f32, 1024>;  // BK * BN

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
  let row_base = wg.y * BM;
  let col_base = wg.x * BN;
  var acc: array<f32, 16>;  // zero-initialised
  var a: array<f32, 4>;
  var b: array<f32, 4>;

  for (var k0 = 0u; k0 < d.K; k0 += BK) {
    // 1024 elements per tile, 256 invocations: 4 loads each for A and for B.
    for (var p = 0u; p < 4u; p++) {
      let e = li + p * THREADS;
      let ar = e / BK;
      let ac = e % BK;
      var av = 0.0;
      if (row_base + ar < d.M && k0 + ac < d.K) { av = A[(row_base + ar) * d.K + k0 + ac]; }
      As[ar * BK + ac] = av;
      let br = e / BN;
      let bc = e % BN;
      var bv = 0.0;
      if (k0 + br < d.K && col_base + bc < d.N) { bv = B[(k0 + br) * d.N + col_base + bc]; }
      Bs[br * BN + bc] = bv;
    }
    workgroupBarrier();
    for (var k = 0u; k < BK; k++) {
      for (var i = 0u; i < TM; i++) { a[i] = As[(lid.y * TM + i) * BK + k]; }
      for (var j = 0u; j < TN; j++) { b[j] = Bs[k * BN + lid.x * TN + j]; }
      for (var i = 0u; i < TM; i++) {
        for (var j = 0u; j < TN; j++) {
          acc[i * TN + j] += a[i] * b[j];
        }
      }
    }
    workgroupBarrier();
  }

  for (var i = 0u; i < TM; i++) {
    for (var j = 0u; j < TN; j++) {
      let r = row_base + lid.y * TM + i;
      let c = col_base + lid.x * TN + j;
      if (r < d.M && c < d.N) { C[r * d.N + c] = acc[i * TN + j]; }
    }
  }
}
