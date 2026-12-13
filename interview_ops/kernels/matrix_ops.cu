// Matrix-family interview kernels: transpose (naive vs shared-memory tiled),
// GEMV (warp per row) and SGEMM (naive -> shared tiled -> register tiled).
#include "common.cuh"
#include "intv_host.h"

namespace intv {
namespace {

// ---------------------------------------------------------------------------
// transpose: out[c][r] = in[r][c]
// ---------------------------------------------------------------------------
__global__ void transpose_naive_kernel(const float* __restrict__ in, float* __restrict__ out,
                                       int w, int h) {
  const int c = blockIdx.x * 32 + threadIdx.x;  // input column -> output row
  const int r = blockIdx.y * 8 + threadIdx.y;   // input row -> output column
  if (c < w && r < h) out[static_cast<int64_t>(c) * h + r] = in[static_cast<int64_t>(r) * w + c];
}

__global__ void transpose_tiled_kernel(const float* __restrict__ in, float* __restrict__ out,
                                       int w, int h) {
  __shared__ float tile[32][33];  // +1 padding removes the smem bank conflicts
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;

  const int c_in = blockIdx.x * 32 + tx;
  const int r_in = blockIdx.y * 32 + ty;
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    if (c_in < w && r_in + j < h) {
      tile[ty + j][tx] = in[static_cast<int64_t>(r_in + j) * w + c_in];
    }
  }
  __syncthreads();

  const int c_out = blockIdx.y * 32 + tx;  // output column = input row
  const int r_out = blockIdx.x * 32 + ty;  // output row = input column
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    if (c_out < h && r_out + j < w) {
      out[static_cast<int64_t>(r_out + j) * h + c_out] = tile[tx][ty + j];
    }
  }
}

// ---------------------------------------------------------------------------
// GEMV: y = A x, A is [M, K] row-major.  One warp per row, float4 reads.
// ---------------------------------------------------------------------------
__global__ void gemv_kernel(const float* __restrict__ a, const float* __restrict__ x,
                            float* __restrict__ y, int m, int k) {
  const int warps_per_block = blockDim.x >> 5;
  const int warp = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (warp >= m) return;

  const float* row = a + static_cast<int64_t>(warp) * k;
  float acc = 0.f;
  if (k % 4 == 0) {
    const int64_t kv = k / 4;
    const hpo::VecN<float, 4>* av = reinterpret_cast<const hpo::VecN<float, 4>*>(row);
    const hpo::VecN<float, 4>* xv = reinterpret_cast<const hpo::VecN<float, 4>*>(x);
    for (int64_t i = lane; i < kv; i += 32) {
      const hpo::VecN<float, 4> va = av[i];
      const hpo::VecN<float, 4> vx = xv[i];
#pragma unroll
      for (int e = 0; e < 4; ++e) acc += va.e[e] * vx.e[e];
    }
  } else {
    for (int i = lane; i < k; i += 32) acc += row[i] * x[i];
  }
  acc = hpo::warp_reduce_sum(acc);
  if (lane == 0) y[warp] = acc;
}

// ---------------------------------------------------------------------------
// SGEMM level 0: one thread per output, no data reuse.
// ---------------------------------------------------------------------------
__global__ void sgemm_naive_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                   float* __restrict__ c, int m, int n, int k) {
  const int row = blockIdx.y * 8 + threadIdx.y;
  const int col = blockIdx.x * 32 + threadIdx.x;
  if (row < m && col < n) {
    float acc = 0.f;
    for (int kk = 0; kk < k; ++kk) acc += a[static_cast<int64_t>(row) * k + kk] * b[static_cast<int64_t>(kk) * n + col];
    c[static_cast<int64_t>(row) * n + col] = acc;
  }
}

// ---------------------------------------------------------------------------
// SGEMM level 1: 32x32 shared-memory tiles, 16x16 threads, 2x2 per thread.
// ---------------------------------------------------------------------------
__global__ void sgemm_tiled_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                   float* __restrict__ c, int m, int n, int k) {
  __shared__ float as[32][32];
  __shared__ float bs[32][32];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid = ty * 16 + tx;
  const int row0 = blockIdx.y * 32;
  const int col0 = blockIdx.x * 32;

  float acc00 = 0.f, acc01 = 0.f, acc10 = 0.f, acc11 = 0.f;
  for (int k0 = 0; k0 < k; k0 += 32) {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int idx = t * 256 + tid;
      const int r = idx >> 5;
      const int cc = idx & 31;
      const int gm = row0 + r;
      const int gk_a = k0 + cc;
      as[r][cc] = (gm < m && gk_a < k) ? a[static_cast<int64_t>(gm) * k + gk_a] : 0.f;
      const int gk_b = k0 + r;
      const int gn = col0 + cc;
      bs[r][cc] = (gk_b < k && gn < n) ? b[static_cast<int64_t>(gk_b) * n + gn] : 0.f;
    }
    __syncthreads();
    const int ar = ty * 2;
    const int ac = tx * 2;
#pragma unroll
    for (int kk = 0; kk < 32; ++kk) {
      const float a0 = as[ar][kk];
      const float a1 = as[ar + 1][kk];
      const float b0 = bs[kk][ac];
      const float b1 = bs[kk][ac + 1];
      acc00 += a0 * b0;
      acc01 += a0 * b1;
      acc10 += a1 * b0;
      acc11 += a1 * b1;
    }
    __syncthreads();
  }

  const int gm = row0 + ty * 2;
  const int gn = col0 + tx * 2;
  if (gm < m) {
    if (gn < n) c[static_cast<int64_t>(gm) * n + gn] = acc00;
    if (gn + 1 < n) c[static_cast<int64_t>(gm) * n + gn + 1] = acc01;
  }
  if (gm + 1 < m) {
    if (gn < n) c[static_cast<int64_t>(gm + 1) * n + gn] = acc10;
    if (gn + 1 < n) c[static_cast<int64_t>(gm + 1) * n + gn + 1] = acc11;
  }
}

// ---------------------------------------------------------------------------
// SGEMM level 2: 64x64 block tile, each thread computes 4x4 outputs.
// 16 accumulators per thread + shared staging of a 64x8 A panel and 8x64 B panel.
// ---------------------------------------------------------------------------
constexpr int kRTile = 4;
constexpr int kBK = 8;

__global__ void sgemm_reg_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                 float* __restrict__ c, int m, int n, int k) {
  __shared__ float as[64][kBK];
  __shared__ float bs[kBK][64];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid = ty * 16 + tx;
  const int row0 = blockIdx.y * 64;
  const int col0 = blockIdx.x * 64;

  float acc[kRTile][kRTile] = {};
  for (int k0 = 0; k0 < k; k0 += kBK) {
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const int idx = t * 256 + tid;
      const int r = idx >> 3;   // 0..63
      const int cc = idx & 7;   // 0..7 (k offset)
      const int gm = row0 + r;
      const int gk = k0 + cc;
      as[r][cc] = (gm < m && gk < k) ? a[static_cast<int64_t>(gm) * k + gk] : 0.f;
      const int kk = idx >> 6;  // 0..7 (k offset)
      const int gn = col0 + (idx & 63);
      const int gk2 = k0 + kk;
      bs[kk][idx & 63] = (gk2 < k && gn < n) ? b[static_cast<int64_t>(gk2) * n + gn] : 0.f;
    }
    __syncthreads();

    const int ar = ty * kRTile;
    const int ac = tx * kRTile;
#pragma unroll
    for (int kk = 0; kk < kBK; ++kk) {
      float av[kRTile];
      float bv[kRTile];
#pragma unroll
      for (int i = 0; i < kRTile; ++i) av[i] = as[ar + i][kk];
#pragma unroll
      for (int j = 0; j < kRTile; ++j) bv[j] = bs[kk][ac + j];
#pragma unroll
      for (int i = 0; i < kRTile; ++i) {
#pragma unroll
        for (int j = 0; j < kRTile; ++j) acc[i][j] += av[i] * bv[j];
      }
    }
    __syncthreads();
  }

  const int gm = row0 + ty * kRTile;
  const int gn = col0 + tx * kRTile;
#pragma unroll
  for (int i = 0; i < kRTile; ++i) {
    if (gm + i < m) {
#pragma unroll
      for (int j = 0; j < kRTile; ++j) {
        if (gn + j < n) c[static_cast<int64_t>(gm + i) * n + gn + j] = acc[i][j];
      }
    }
  }
}

}  // namespace

void transpose_naive_launch(const float* in, float* out, int w, int h, cudaStream_t stream) {
  const dim3 block(32, 8);
  const dim3 grid((w + 31) / 32, (h + 7) / 8);
  transpose_naive_kernel<<<grid, block, 0, stream>>>(in, out, w, h);
}

void transpose_tiled_launch(const float* in, float* out, int w, int h, cudaStream_t stream) {
  const dim3 block(32, 8);
  const dim3 grid((w + 31) / 32, (h + 31) / 32);
  transpose_tiled_kernel<<<grid, block, 0, stream>>>(in, out, w, h);
}

void gemv_launch(const float* a, const float* x, float* y, int m, int k, cudaStream_t stream) {
  constexpr int kThreads = 256;
  const int warps_per_block = kThreads / 32;
  const int grid = (m + warps_per_block - 1) / warps_per_block;
  gemv_kernel<<<grid, kThreads, 0, stream>>>(a, x, y, m, k);
}

void sgemm_naive_launch(const float* a, const float* b, float* c, int m, int n, int k,
                        cudaStream_t stream) {
  const dim3 block(32, 8);
  const dim3 grid((n + 31) / 32, (m + 7) / 8);
  sgemm_naive_kernel<<<grid, block, 0, stream>>>(a, b, c, m, n, k);
}

void sgemm_tiled_launch(const float* a, const float* b, float* c, int m, int n, int k,
                        cudaStream_t stream) {
  const dim3 block(16, 16);
  const dim3 grid((n + 31) / 32, (m + 31) / 32);
  sgemm_tiled_kernel<<<grid, block, 0, stream>>>(a, b, c, m, n, k);
}

void sgemm_reg_launch(const float* a, const float* b, float* c, int m, int n, int k,
                      cudaStream_t stream) {
  const dim3 block(16, 16);
  const dim3 grid((n + 63) / 64, (m + 63) / 64);
  sgemm_reg_kernel<<<grid, block, 0, stream>>>(a, b, c, m, n, k);
}

}  // namespace intv
