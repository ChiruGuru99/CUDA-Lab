import { runWebGPU } from './webgpu.js';
import { runWebGL } from './webgl.js';

const $ = (id) => document.getElementById(id);
const loadText = async (path) => {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.text();
};

// Deterministic values in [-1, 1) (mulberry32), so every backend multiplies the same matrices.
function randomMatrix(n, seed) {
  let s = seed >>> 0;
  const m = new Float32Array(n * n);
  for (let i = 0; i < m.length; i++) {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), s | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    m[i] = ((t ^ (t >>> 14)) >>> 0) / 4294967296 * 2 - 1;
  }
  return m;
}

// Compares 256 sampled outputs with a float64 CPU dot product. The error is scaled by
// sum(|a_ik * b_kj|), the size float32 rounding error grows with, so one threshold fits every n.
function check(A, B, C, n) {
  let worst = 0;
  let rng = 12345;
  const next = () => (rng = (Math.imul(rng, 1103515245) + 12345) & 0x7fffffff);
  for (let s = 0; s < 256; s++) {
    const i = next() % n, j = next() % n;
    let ref = 0, mag = 0;
    for (let k = 0; k < n; k++) {
      const p = A[i * n + k] * B[k * n + j];
      ref += p;
      mag += Math.abs(p);
    }
    worst = Math.max(worst, Math.abs(C[i * n + j] - ref) / (mag + 1e-12));
  }
  return { ok: worst < 1e-4, worst };
}

function render(rows, notes) {
  $('results').innerHTML = rows.map((r) => r.error
    ? `<tr><td>${r.backend}</td><td colspan="4" class="err">${r.error}</td></tr>`
    : `<tr><td>${r.backend}</td><td>${r.kernel}</td><td class="num">${r.ms.toFixed(2)}</td>
       <td class="num">${r.gflops.toFixed(1)}</td><td class="${r.ok ? 'ok' : 'err'}">${r.ok ? 'ok' : 'FAIL'} (${r.worst.toExponential(1)})</td></tr>`).join('');
  $('notes').textContent = notes.join('  |  ');
}

async function run() {
  const n = Number($('size').value);
  const reps = 5;
  $('run').disabled = true;
  $('status').textContent = `Multiplying two ${n} x ${n} matrices...`;
  const A = randomMatrix(n, 1), B = randomMatrix(n, 2);
  const rows = [], notes = [];
  window.__results = { n, rows, notes, done: false };
  const add = (backend, out) => {
    notes.push(`${backend}: ${out.adapter}, ${out.timer}`);
    for (const r of out.results) {
      const c = check(A, B, r.C, n);
      rows.push({ backend, kernel: r.kernel, ms: r.ms, gflops: (2 * n ** 3) / (r.ms * 1e6), ...c });
    }
  };

  try {
    const [naive, tiled, regblock] = await Promise.all(
      ['matmul_naive', 'matmul_tiled', 'matmul_regblock'].map((f) => loadText(`shaders/${f}.wgsl`)));
    add('WebGPU', await runWebGPU(n, A, B, [
      { name: 'WGSL naive', code: naive, tile: 16 },
      { name: 'WGSL workgroup-memory tiling', code: tiled, tile: 16 },
      { name: 'WGSL 4x4 register blocking', code: regblock, tile: 64 },
    ], reps));
  } catch (e) {
    rows.push({ backend: 'WebGPU', error: e.message });
  }
  render(rows, notes);

  try {
    const [vert, naive, vec4] = await Promise.all(
      ['fullscreen.vert', 'matmul_naive.frag', 'matmul_vec4.frag'].map((f) => loadText(`shaders/${f}.glsl`)));
    add('WebGL2', runWebGL(n, A, B, { vert, naive, vec4 }, reps));
  } catch (e) {
    rows.push({ backend: 'WebGL2', error: e.message });
  }

  render(rows, notes);
  window.__results.done = true;
  $('status').textContent = 'Done. Times are medians of 5 runs after a warm-up run.';
  $('run').disabled = false;
}

$('run').addEventListener('click', run);
