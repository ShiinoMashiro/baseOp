// Shared device-side utilities for the hpo kernels.
//
// Design notes
// ------------
// * All fast paths move data in 128-bit (16 byte) chunks.  `VecN<T, V>` is the
//   vector type: V == 4 for fp32 and V == 8 for fp16/bf16, which is exactly one
//   global-memory transaction per thread.
// * Math is always done in fp32 (including for half inputs) so the numerical
//   behaviour matches the reference implementations (PyTorch/vLLM both
//   accumulate in fp32 for norm/softmax).
// * Reductions are done with warp shuffles plus one shared-memory hop between
//   warps.  The warp count is passed at runtime so the kernels are independent
//   of the launch block size.
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cfloat>
#include <cstdint>

namespace hpo {

// ---------------------------------------------------------------------------
// Vector types
// ---------------------------------------------------------------------------

// V == 1 degrades to a plain scalar, used by the unaligned / non-divisible
// fallback kernels so there is only one code path to maintain.
template <typename T, int V, bool Vectorized = (V > 1)>
struct VecNImpl {
  T e[V];
};

// The vector fast paths rely on 16-byte alignment so each access becomes a
// single 128-bit global transaction.
template <typename T, int V>
struct alignas(16) VecNImpl<T, V, true> {
  T e[V];
};

template <typename T, int V>
using VecN = VecNImpl<T, V>;

// Number of elements of T in a 128-bit access.
template <typename T>
struct NativeVec;
template <>
struct NativeVec<float> {
  static constexpr int V = 4;
};
template <>
struct NativeVec<__half> {
  static constexpr int V = 8;
};
template <>
struct NativeVec<__nv_bfloat16> {
  static constexpr int V = 8;
};

// ---------------------------------------------------------------------------
// Conversions
// ---------------------------------------------------------------------------

__device__ __forceinline__ float to_float(float v) { return v; }
__device__ __forceinline__ float to_float(__half v) { return __half2float(v); }
__device__ __forceinline__ float to_float(__nv_bfloat16 v) { return __bfloat162float(v); }

__device__ __forceinline__ void from_float(float v, float* p) { *p = v; }
__device__ __forceinline__ void from_float(float v, __half* p) { *p = __float2half_rn(v); }
__device__ __forceinline__ void from_float(float v, __nv_bfloat16* p) { *p = __float2bfloat16_rn(v); }

template <typename T, int V>
__device__ __forceinline__ VecN<T, V> load_vec(const T* p) {
  return *reinterpret_cast<const VecN<T, V>*>(p);
}

template <typename T, int V>
__device__ __forceinline__ void store_vec(T* p, const VecN<T, V>& v) {
  *reinterpret_cast<VecN<T, V>*>(p) = v;
}

// ---------------------------------------------------------------------------
// Warp reductions (the whole warp must participate)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
  }
  return v;
}

// Reduced value is broadcast to every thread of the block.  `smem` must hold
// at least 2 * warps floats.  The leading __syncthreads() lets different
// reductions safely reuse the same shared buffer back to back.
__device__ __forceinline__ void block_reduce_sum2(float& a, float& b, float* smem, int warps) {
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  a = warp_reduce_sum(a);
  b = warp_reduce_sum(b);
  if (lane == 0) {
    smem[2 * warp] = a;
    smem[2 * warp + 1] = b;
  }
  __syncthreads();
  if (warp == 0) {
    a = (lane < warps) ? smem[2 * lane] : 0.f;
    b = (lane < warps) ? smem[2 * lane + 1] : 0.f;
    a = warp_reduce_sum(a);
    b = warp_reduce_sum(b);
    if (lane == 0) {
      smem[0] = a;
      smem[1] = b;
    }
  }
  __syncthreads();
  a = smem[0];
  b = smem[1];
}

__device__ __forceinline__ void block_reduce_sum(float& v, float* smem, int warps) {
  float dummy = 0.f;
  block_reduce_sum2(v, dummy, smem, warps);
}

__device__ __forceinline__ void block_reduce_max(float& v, float* smem, int warps) {
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  v = warp_reduce_max(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  if (warp == 0) {
    v = (lane < warps) ? smem[lane] : -FLT_MAX;
    v = warp_reduce_max(v);
    if (lane == 0) smem[0] = v;
  }
  __syncthreads();
  v = smem[0];
}

// Largest block we ever launch (bytes guard for shared reduction buffers).
constexpr int kMaxWarpsPerBlock = 32;

// ---------------------------------------------------------------------------
// Host helpers (also usable from .cu host code)
// ---------------------------------------------------------------------------

inline bool aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

inline int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

inline int sm_count() {
  static int cached = [] {
    int dev = 0;
    cudaGetDevice(&dev);
    int n = 0;
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    return n > 0 ? n : 1;
  }();
  return cached;
}

}  // namespace hpo
