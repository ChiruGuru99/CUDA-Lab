#version 300 es
// GPGPU matmul in a fragment shader: each fragment is one element of C.
// A is a K x M R32F texture (texel (k,row) = A[row][k]); B is N x K (texel (col,k) = B[k][col]).
precision highp float;
precision highp int;
precision highp sampler2D;

uniform sampler2D uA;
uniform sampler2D uB;
uniform int uK;
out vec4 outColor;

void main() {
  int col = int(gl_FragCoord.x);
  int row = int(gl_FragCoord.y);
  float acc = 0.0;
  for (int k = 0; k < uK; ++k) {
    acc += texelFetch(uA, ivec2(k, row), 0).r * texelFetch(uB, ivec2(col, k), 0).r;
  }
  outColor = vec4(acc, 0.0, 0.0, 1.0);
}
