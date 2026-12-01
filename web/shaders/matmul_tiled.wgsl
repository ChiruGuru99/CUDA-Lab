// 16x16 tiles staged in workgroup (shared) memory: each global value is read once per tile
// instead of once per output element.
struct Dims { M: u32, N: u32, K: u32, pad: u32 }

@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
@group(0) @binding(3) var<uniform> d: Dims;

const TS = 16u;
var<workgroup> As: array<f32, 256>;
var<workgroup> Bs: array<f32, 256>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = gid.y;
  let col = gid.x;
  var acc = 0.0;
  // No early return: every invocation must reach the barriers.
  for (var k0 = 0u; k0 < d.K; k0 += TS) {
    let ak = k0 + lid.x;
    let bk = k0 + lid.y;
    var a = 0.0;
    if (row < d.M && ak < d.K) { a = A[row * d.K + ak]; }
    var b = 0.0;
    if (bk < d.K && col < d.N) { b = B[bk * d.N + col]; }
    As[lid.y * TS + lid.x] = a;
    Bs[lid.y * TS + lid.x] = b;
    workgroupBarrier();
    for (var k = 0u; k < TS; k++) {
      acc += As[lid.y * TS + k] * Bs[k * TS + lid.x];
    }
    workgroupBarrier();
  }
  if (row < d.M && col < d.N) { C[row * d.N + col] = acc; }
}
