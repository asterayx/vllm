// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <cuda_runtime.h>
#include <cuda_bf16.h>
using bf = __nv_bfloat16;
template <int M, int K, int W, bool HEAD>
__global__ void gemv(const bf* __restrict__ x, const bf* __restrict__ w,
                     void* y, int n) {
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int row = blockIdx.x * (8 / W) + warp / W;
  if (row >= n) return;
  float acc[M] = {};
#pragma unroll
  for (int h = (threadIdx.x % (W * 32)) * 8; h < K; h += W * 256) {
    int4 wt = *reinterpret_cast<const int4*>(w + row * K + h);
#pragma unroll
    for (int i = 0; i < M; ++i) {
      int4 v = *reinterpret_cast<const int4*>(x + i * K + h);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        acc[i] = fmaf(__bfloat162float(reinterpret_cast<bf*>(&wt)[j]),
                      __bfloat162float(reinterpret_cast<bf*>(&v)[j]), acc[i]);
    }
  }
  __shared__ float part[M][8];
#pragma unroll
  for (int i = 0; i < M; ++i) {
#pragma unroll
    for (int step = 16; step; step /= 2)
      acc[i] += __shfl_down_sync(0xffffffff, acc[i], step);
    if constexpr (W > 1) {
      if (!lane) part[i][warp] = acc[i];
    }
  }
  if constexpr (W > 1) __syncthreads();
  if (!lane && warp % W == 0) {
#pragma unroll
    for (int i = 0; i < M; ++i) {
#pragma unroll
      for (int j = 1; j < W; ++j) acc[i] += part[i][warp + j];
      if constexpr (HEAD)
        static_cast<float*>(y)[i * n + row] = acc[i];
      else
        static_cast<bf*>(y)[i * n + row] = __float2bfloat16(acc[i]);
    }
  }
}
template <int M, int K, bool HEAD>
int run(const bf* x, const bf* w, void* y, int n, int warps, cudaStream_t s) {
#define GO(W) \
  if (warps == W) gemv<M, K, W, HEAD><<<n * W / 8, 256, 0, s>>>(x, w, y, n)
  GO(1);
  else GO(2);
  else GO(4);
  else GO(8);
  else return -2;
  return cudaGetLastError();
}
extern "C" int project(const bf* x, const bf* w, void* y, int m, int n, int k,
                       int warps, cudaStream_t s) {
  if (!x || !w || !y || n % 8 || n <= 0) return -3;
  if (n == 65536 && k == 5632) {
    if (m == 1) return run<1, 5632, true>(x, w, y, n, warps, s);
    if (m == 4) return run<4, 5632, true>(x, w, y, n, warps, s);
    return -4;
  }
#define SHAPE(K) \
  if (k == K && m == 4) return run<4, K, false>(x, w, y, n, warps, s)
  SHAPE(5632);
  SHAPE(640);
  SHAPE(1536);
  SHAPE(1792);
  SHAPE(2048);
  return -1;
}
