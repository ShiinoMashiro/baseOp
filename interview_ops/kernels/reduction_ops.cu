// Reduction-family interview kernels: flat sum, atomic sum, row argmax and an
// inclusive prefix sum.  See ../README.md for the interview-style write-up.
#include <cfloat>

#include "common.cuh"
#include "intv_host.h"

namespace intv {
namespace {

constexpr int kReduceThreads = 256;
constexpr int kScanThreads = 256;
constexpr int kScanTile = 4 * kScanThreads;  // 1024 elements per block

// Warp shuffle reduction inside one block; x is read with float4.
__global__ void reduce_partial_kernel(const float* __restrict__ x, float* __restrict__ partial,
                                      int64_t n) {
  constexpr int V = 4;
  const int64_t n_vec = n / V;
  float sum = 0.f;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_vec;
       i += stride) {
    const hpo::VecN<float, V> v = *reinterpret_cast<const hpo::VecN<float, V>*>(x + i * V);
#pragma unroll
    for (int k = 0; k < V; ++k) sum += v.e[k];
  }
  __shared__ float smem[2 * (kReduceThreads / 32)];
  hpo::block_reduce_sum(sum, smem, blockDim.x >> 5);
  if (threadIdx.x == 0) partial[blockIdx.x] = sum;
  // Tail elements (n % 4) are picked up by one thread; the remainder is < 4.
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    for (int64_t j = n_vec * V; j < n; ++j) partial[0] += x[j];
  }
}

__global__ void reduce_final_kernel(const float* __restrict__ partial, int nblocks,
                                    float* __restrict__ out) {
  float sum = 0.f;
  for (int i = threadIdx.x; i < nblocks; i += blockDim.x) sum += partial[i];
  __shared__ float smem[2 * (kReduceThreads / 32)];
  hpo::block_reduce_sum(sum, smem, blockDim.x >> 5);
  if (threadIdx.x == 0) out[0] = sum;
}

__global__ void reduce_atomic_kernel(const float* __restrict__ x, float* __restrict__ out,
                                     int64_t n) {
  constexpr int V = 4;
  const int64_t n_vec = n / V;
  float sum = 0.f;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_vec;
       i += stride) {
    const hpo::VecN<float, V> v = *reinterpret_cast<const hpo::VecN<float, V>*>(x + i * V);
#pragma unroll
    for (int k = 0; k < V; ++k) sum += v.e[k];
  }
  __shared__ float smem[2 * (kReduceThreads / 32)];
  hpo::block_reduce_sum(sum, smem, blockDim.x >> 5);
  if (threadIdx.x == 0) {
    float tail = 0.f;
    if (blockIdx.x == 0) {
      for (int64_t j = n_vec * V; j < n; ++j) tail += x[j];
    }
    atomicAdd(out, sum + tail);
  }
}

// One block per row; reduce (value, index) pairs with "first index wins" ties.
__global__ void argmax_rows_kernel(const float* __restrict__ x, int64_t* __restrict__ out,
                                   int64_t n) {
  const int tid = threadIdx.x;
  const float* row = x + static_cast<int64_t>(blockIdx.x) * n;
  float best = -FLT_MAX;
  int64_t best_i = n;  // sentinel larger than any valid index
  for (int64_t j = tid; j < n; j += blockDim.x) {
    const float v = row[j];
    if (v > best || (v == best && j < best_i)) {
      best = v;
      best_i = j;
    }
  }
  __shared__ float sval[256];
  __shared__ int64_t sidx[256];
  sval[tid] = best;
  sidx[tid] = best_i;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) {
      const float ov = sval[tid + stride];
      const int64_t oi = sidx[tid + stride];
      if (ov > sval[tid] || (ov == sval[tid] && oi < sidx[tid])) {
        sval[tid] = ov;
        sidx[tid] = oi;
      }
    }
    __syncthreads();
  }
  if (tid == 0) out[blockIdx.x] = sidx[0];
}

// Inclusive scan of exactly 1024 values in shared memory (256 threads x 4):
// thread-local sequential scan -> block scan over the 256 thread totals.
__device__ __forceinline__ void scan_tile_1024(float* vals, float* t1, float* t2, int tid) {
  float v0 = vals[tid * 4 + 0];
  float v1 = vals[tid * 4 + 1];
  float v2 = vals[tid * 4 + 2];
  float v3 = vals[tid * 4 + 3];
  v1 += v0;
  v2 += v1;
  v3 += v2;
  t1[tid] = v3;
  __syncthreads();

  float* a = t1;
  float* b = t2;
  for (int stride = 1; stride < 256; stride <<= 1) {
    const float add = (tid >= stride) ? a[tid - stride] : 0.f;
    b[tid] = a[tid] + add;
    __syncthreads();
    float* tmp = a;
    a = b;
    b = tmp;
  }

  const float off = (tid == 0) ? 0.f : a[tid - 1];
  vals[tid * 4 + 0] = v0 + off;
  vals[tid * 4 + 1] = v1 + off;
  vals[tid * 4 + 2] = v2 + off;
  vals[tid * 4 + 3] = v3 + off;
  // Callers read their neighbours' vals entries (exclusive offsets / block
  // totals), so publish the whole tile before returning.
  __syncthreads();
}

__global__ void scan_block_kernel(const float* __restrict__ x, float* __restrict__ y,
                                  float* __restrict__ partials, int64_t n) {
  __shared__ float vals[kScanTile];
  __shared__ float t1[kScanThreads];
  __shared__ float t2[kScanThreads];
  const int tid = threadIdx.x;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * kScanTile + tid * 4;

  if (base + 3 < n) {
    const hpo::VecN<float, 4> v = *reinterpret_cast<const hpo::VecN<float, 4>*>(x + base);
    vals[tid * 4 + 0] = v.e[0];
    vals[tid * 4 + 1] = v.e[1];
    vals[tid * 4 + 2] = v.e[2];
    vals[tid * 4 + 3] = v.e[3];
  } else {
    for (int i = 0; i < 4; ++i) {
      vals[tid * 4 + i] = (base + i < n) ? x[base + i] : 0.f;
    }
  }

  scan_tile_1024(vals, t1, t2, tid);

  if (base + 3 < n) {
    hpo::VecN<float, 4> o;
    o.e[0] = vals[tid * 4 + 0];
    o.e[1] = vals[tid * 4 + 1];
    o.e[2] = vals[tid * 4 + 2];
    o.e[3] = vals[tid * 4 + 3];
    *reinterpret_cast<hpo::VecN<float, 4>*>(y + base) = o;
  } else {
    for (int i = 0; i < 4; ++i) {
      if (base + i < n) y[base + i] = vals[tid * 4 + i];
    }
  }
  if (tid == kScanThreads - 1) partials[blockIdx.x] = vals[kScanThreads * 4 - 1];
}

// Convert per-block totals into exclusive block offsets.  One chunk (<= 1024
// blocks) per launch; `carry` is a single device float so any block count works.
__global__ void scan_partials_chunk_kernel(float* __restrict__ partials, int nblocks, int base,
                                           float* __restrict__ carry) {
  __shared__ float vals[kScanTile];
  __shared__ float t1[kScanThreads];
  __shared__ float t2[kScanThreads];
  const int tid = threadIdx.x;
  const int cnt = min(kScanTile, nblocks - base);

  for (int i = tid; i < kScanTile; i += blockDim.x) {
    vals[i] = (i < cnt) ? partials[base + i] : 0.f;
  }
  __syncthreads();
  scan_tile_1024(vals, t1, t2, tid);

  const float c = carry[0];
  for (int i = tid; i < cnt; i += blockDim.x) {
    partials[base + i] = ((i == 0) ? 0.f : vals[i - 1]) + c;
  }
  __syncthreads();
  if (tid == 0) carry[0] = c + vals[cnt - 1];
}

__global__ void scan_add_offsets_kernel(float* __restrict__ y, const float* __restrict__ offsets,
                                        int64_t n) {
  const float off = offsets[blockIdx.x];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * kScanTile + threadIdx.x * 4;
  if (base + 3 < n) {
    hpo::VecN<float, 4> v = *reinterpret_cast<hpo::VecN<float, 4>*>(y + base);
    v.e[0] += off;
    v.e[1] += off;
    v.e[2] += off;
    v.e[3] += off;
    *reinterpret_cast<hpo::VecN<float, 4>*>(y + base) = v;
  } else {
    for (int i = 0; i < 4; ++i) {
      if (base + i < n) y[base + i] += off;
    }
  }
}

}  // namespace

int reduce_blocks(int64_t n) {
  const int64_t n_vec = n / 4;
  const int64_t cap = static_cast<int64_t>(hpo::sm_count()) * 32;
  int64_t blocks = (n_vec + kReduceThreads - 1) / kReduceThreads;
  if (blocks > cap) blocks = cap;
  if (blocks < 1) blocks = 1;
  return static_cast<int>(blocks);
}

void reduce_sum_launch(const float* x, float* partial, float* out, int64_t n, int blocks,
                       cudaStream_t stream) {
  reduce_partial_kernel<<<blocks, kReduceThreads, 0, stream>>>(x, partial, n);
  reduce_final_kernel<<<1, kReduceThreads, 0, stream>>>(partial, blocks, out);
}

void reduce_sum_atomic_launch(const float* x, float* out, int64_t n, cudaStream_t stream) {
  cudaMemsetAsync(out, 0, sizeof(float), stream);
  const int blocks = reduce_blocks(n);
  reduce_atomic_kernel<<<blocks, kReduceThreads, 0, stream>>>(x, out, n);
}

void argmax_rows_launch(const float* x, int64_t* out, int64_t m, int64_t n, cudaStream_t stream) {
  argmax_rows_kernel<<<static_cast<int>(m), 256, 0, stream>>>(x, out, n);
}

int scan_blocks(int64_t n) {
  const int64_t blocks = (n + kScanTile - 1) / kScanTile;
  return static_cast<int>(blocks > 0 ? blocks : 1);
}

void scan_inclusive_launch(const float* x, float* y, float* partials, float* carry, int64_t n,
                           int blocks, cudaStream_t stream) {
  scan_block_kernel<<<blocks, kScanThreads, 0, stream>>>(x, y, partials, n);
  cudaMemsetAsync(carry, 0, sizeof(float), stream);
  for (int base = 0; base < blocks; base += kScanTile) {
    scan_partials_chunk_kernel<<<1, kScanThreads, 0, stream>>>(partials, blocks, base, carry);
  }
  scan_add_offsets_kernel<<<blocks, kScanThreads, 0, stream>>>(y, partials, n);
}

}  // namespace intv
