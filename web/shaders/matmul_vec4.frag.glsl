#version 300 es
// Packed variant: RGBA32F textures hold 4 consecutive floats per texel, so the row-major
// arrays upload unchanged. Each fragment computes 4 outputs C[row][4*j4 .. 4*j4+3]:
// one A fetch feeds 4 vec4 multiply-adds, cutting texture fetches per FLOP by about 4x.
precision highp float;
precision highp int;
precision highp sampler2D;

uniform sampler2D uA;  // (K/4) x M, texel (k4,row) = A[row][4*k4 .. 4*k4+3]
uniform sampler2D uB;  // (N/4) x K, texel (j4,k)   = B[k][4*j4 .. 4*j4+3]
uniform int uK4;       // K / 4
out vec4 outColor;

void main() {
  int j4 = int(gl_FragCoord.x);
  int row = int(gl_FragCoord.y);
  vec4 acc = vec4(0.0);
  for (int k4 = 0; k4 < uK4; ++k4) {
    vec4 a = texelFetch(uA, ivec2(k4, row), 0);
    int k = k4 * 4;
    acc += a.x * texelFetch(uB, ivec2(j4, k), 0)
         + a.y * texelFetch(uB, ivec2(j4, k + 1), 0)
         + a.z * texelFetch(uB, ivec2(j4, k + 2), 0)
         + a.w * texelFetch(uB, ivec2(j4, k + 3), 0);
  }
  outColor = acc;
}
