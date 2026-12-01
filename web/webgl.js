// Runs the GLSL fragment-shader matmul variants with WebGL2 render-to-float-texture.
// Timing: draw + a 1-pixel readPixels, which blocks until the GPU has finished the draw.
const median = (xs) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];

function compile(gl, vertSrc, fragSrc) {
  const shader = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  const p = gl.createProgram();
  gl.attachShader(p, shader(gl.VERTEX_SHADER, vertSrc));
  gl.attachShader(p, shader(gl.FRAGMENT_SHADER, fragSrc));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}

function texture(gl, width, height, internalFormat, format, data) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST],
    [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
  gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, width, height, 0, format, gl.FLOAT, data);
  return t;
}

export function runWebGL(n, A, B, shaders, reps) {
  if (n % 4 !== 0) throw new Error('size must be a multiple of 4');
  const canvas = document.createElement('canvas');
  const gl = canvas.getContext('webgl2');
  if (!gl) throw new Error('WebGL2 is not available');
  if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('EXT_color_buffer_float missing (no float render targets)');
  const dbg = gl.getExtension('WEBGL_debug_renderer_info');
  const renderer = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  gl.bindVertexArray(gl.createVertexArray());  // attribute-less full-screen triangle

  const variants = [
    { name: 'GLSL naive (1 output / fragment)', frag: shaders.naive, width: n, packed: false,
      uniforms: (p) => gl.uniform1i(gl.getUniformLocation(p, 'uK'), n),
      a: () => texture(gl, n, n, gl.R32F, gl.RED, A), b: () => texture(gl, n, n, gl.R32F, gl.RED, B) },
    { name: 'GLSL vec4-packed (4 outputs / fragment)', frag: shaders.vec4, width: n / 4, packed: true,
      uniforms: (p) => gl.uniform1i(gl.getUniformLocation(p, 'uK4'), n / 4),
      a: () => texture(gl, n / 4, n, gl.RGBA32F, gl.RGBA, A), b: () => texture(gl, n / 4, n, gl.RGBA32F, gl.RGBA, B) },
  ];

  const results = [];
  for (const v of variants) {
    const prog = compile(gl, shaders.vert, v.frag);
    const texA = v.a(), texB = v.b();
    const out = texture(gl, v.width, n, gl.RGBA32F, gl.RGBA, null);
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, out, 0);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error(`${v.name}: framebuffer incomplete`);

    gl.useProgram(prog);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, texA);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, texB);
    gl.uniform1i(gl.getUniformLocation(prog, 'uA'), 0);
    gl.uniform1i(gl.getUniformLocation(prog, 'uB'), 1);
    v.uniforms(prog);
    gl.viewport(0, 0, v.width, n);

    const pixel = new Float32Array(4);
    const drawAndWait = () => {
      const t0 = performance.now();
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, pixel);
      return performance.now() - t0;
    };
    drawAndWait();  // warm-up (driver-side shader compile)
    const times = [];
    for (let r = 0; r < reps; r++) times.push(drawAndWait());

    const raw = new Float32Array(v.width * n * 4);
    gl.readPixels(0, 0, v.width, n, gl.RGBA, gl.FLOAT, raw);
    const err = gl.getError();
    if (err !== gl.NO_ERROR) throw new Error(`${v.name}: GL error 0x${err.toString(16)}`);
    // Packed output is already row-major C; the naive output keeps C in the red channel.
    const C = v.packed ? raw : raw.filter((_, i) => i % 4 === 0);
    results.push({ kernel: v.name, ms: median(times), C });

    for (const t of [texA, texB, out]) gl.deleteTexture(t);
    gl.deleteFramebuffer(fbo);
    gl.deleteProgram(prog);
  }
  gl.getExtension('WEBGL_lose_context')?.loseContext();
  return { adapter: renderer, timer: 'wall-clock, draw + 1-pixel readPixels sync', results };
}
