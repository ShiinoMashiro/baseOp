// LayerNorm over the last dimension: y = (x - mean) / sqrt(var + eps) * w + b
//
// Three kernel strategies, selected by row width n (after vectorization):
//   1. `segmented`  - tiny rows (n_vec <= 32): one warp handles 32/n_vec rows,
//      each row group of lanes reduces with shuffles.  Keeps the full warp
//      busy and moves exactly 2x row bytes (one read + one write).
//   2. `cached`     - medium/large rows: one block per row, every thread caches
//      its 128-bit vectors in registers, block reduction (shuffle + smem) for
//      mean/var, then the normalization reads the values from registers.
//      x is read exactly once from DRAM.
//   3. `twopass`    - very large rows (n beyond what one block can cache) or
//      non-vectorizable shapes: pass 1 accumulates sum/sumsq, pass 2 re-reads
//      x (usually served by L2) and writes the result.
#include "common.cuh"
#include "host.h"

namespace hpo {
namespace {

using ReduceBuf = float[2 * kMaxWarpsPerBlock];

// ---------- strategy 1: segmented warp, one row = 32/n_vec lanes ----------
template <typename T, int V>
__global__ void layernorm_segmented_kernel(const T* __restrict__ x, T* __restrict__ y,
                                           const T* __restrict__ w, const T* __restrict__ b,
                                           int64_t m, int64_t n, float eps) {
  const int width = static_cast<int>(n / V);  // 1..32, power of two
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int rows_per_warp = 32 / width;
  const int rows_per_block = rows_per_warp * (blockDim.x >> 5);
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * rows_per_block + warp * rows_per_warp + lane / width;
  const bool active = row < m;
  const int vcol = lane & (width - 1);
  const int64_t col = static_cast<int64_t>(vcol) * V;

  float sum = 0.f;
  float sumsq = 0.f;
  VecN<T, V> vx;
  if (active) {
    vx = load_vec<T, V>(x + row * n + col);
#pragma unroll
    for (int e = 0; e < V; ++e) {
      const float f = to_float(vx.e[e]);
      sum += f;
      sumsq += f * f;
    }
  }
  for (int off = width >> 1; off > 0; off >>= 1) {
    sum += __shfl_down_sync(0xffffffffu, sum, off, width);
    sumsq += __shfl_down_sync(0xffffffffu, sumsq, off, width);
  }
  sum = __shfl_sync(0xffffffffu, sum, 0, width);
  sumsq = __shfl_sync(0xffffffffu, sumsq, 0, width);

  const float inv_n = 1.f / static_cast<float>(n);
  const float mean = sum * inv_n;
  const float var = fmaxf(sumsq * inv_n - mean * mean, 0.f);
  const float rstd = rsqrtf(var + eps);

  if (active) {
    VecN<T, V> vw;
    VecN<T, V> vb;
    if (w != nullptr) vw = load_vec<T, V>(w + col);
    if (b != nullptr) vb = load_vec<T, V>(b + col);
    VecN<T, V> out;
#pragma unroll
    for (int e = 0; e < V; ++e) {
      const float wv = (w != nullptr) ? to_float(vw.e[e]) : 1.f;
      const float bv = (b != nullptr) ? to_float(vb.e[e]) : 0.f;
      from_float((to_float(vx.e[e]) - mean) * rstd * wv + bv, &out.e[e]);
    }
    store_vec<T, V>(y + row * n + col, out);
  }
}

// ---------- strategy 2: one block per row, x cached in registers ----------
template <typename T, int V, int VPT>
__global__ void layernorm_cached_kernel(const T* __restrict__ x, T* __restrict__ y,
                                        const T* __restrict__ w, const T* __restrict__ b,
                                        int64_t n, int64_t n_vec, float eps) {
  const T* __restrict__ xr = x + static_cast<int64_t>(blockIdx.x) * n;
  T* __restrict__ yr = y + static_cast<int64_t>(blockIdx.x) * n;
  const int64_t stride = blockDim.x;
  const int64_t t = threadIdx.x;
  VecN<T, V> cache[VPT];
  float sum = 0.f;
  float sumsq = 0.f;

#pragma unroll
  for (int k = 0; k < VPT; ++k) {
    const int64_t j = t + static_cast<int64_t>(k) * stride;
    if (j < n_vec) {
      cache[k] = load_vec<T, V>(xr + j * V);
#pragma unroll
      for (int e = 0; e < V; ++e) {
        const float f = to_float(cache[k].e[e]);
        sum += f;
        sumsq += f * f;
      }
    }
  }

  __shared__ ReduceBuf smem;
  block_reduce_sum2(sum, sumsq, smem, blockDim.x >> 5);

  const float inv_n = 1.f / static_cast<float>(n);
  const float mean = sum * inv_n;
  const float var = fmaxf(sumsq * inv_n - mean * mean, 0.f);
  const float rstd = rsqrtf(var + eps);

#pragma unroll
  for (int k = 0; k < VPT; ++k) {
    const int64_t j = t + static_cast<int64_t>(k) * stride;
    if (j < n_vec) {
      VecN<T, V> vw;
      VecN<T, V> vb;
      if (w != nullptr) vw = load_vec<T, V>(w + j * V);
      if (b != nullptr) vb = load_vec<T, V>(b + j * V);
      VecN<T, V> out;
#pragma unroll
      for (int e = 0; e < V; ++e) {
        const float wv = (w != nullptr) ? to_float(vw.e[e]) : 1.f;
        const float bv = (b != nullptr) ? to_float(vb.e[e]) : 0.f;
        from_float((to_float(cache[k].e[e]) - mean) * rstd * wv + bv, &out.e[e]);
      }
      store_vec<T, V>(yr + j * V, out);
    }
  }
}

// ---------- strategy 3: two-pass, one block per row ----------
template <typename T, int V>
__global__ void layernorm_twopass_kernel(const T* __restrict__ x, T* __restrict__ y,
                                         const T* __restrict__ w, const T* __restrict__ b,
                                         int64_t n, int64_t n_vec, float eps) {
  const T* __restrict__ xr = x + static_cast<int64_t>(blockIdx.x) * n;
  T* __restrict__ yr = y + static_cast<int64_t>(blockIdx.x) * n;
  float sum = 0.f;
  float sumsq = 0.f;
  for (int64_t j = threadIdx.x; j < n_vec; j += blockDim.x) {
    const VecN<T, V> vx = load_vec<T, V>(xr + j * V);
#pragma unroll
    for (int e = 0; e < V; ++e) {
      const float f = to_float(vx.e[e]);
      sum += f;
      sumsq += f * f;
    }
  }

  __shared__ ReduceBuf smem;
  block_reduce_sum2(sum, sumsq, smem, blockDim.x >> 5);

  const float inv_n = 1.f / static_cast<float>(n);
  const float mean = sum * inv_n;
  const float var = fmaxf(sumsq * inv_n - mean * mean, 0.f);
  const float rstd = rsqrtf(var + eps);

  for (int64_t j = threadIdx.x; j < n_vec; j += blockDim.x) {
    const VecN<T, V> vx = load_vec<T, V>(xr + j * V);
    VecN<T, V> vw;
    VecN<T, V> vb;
    if (w != nullptr) vw = load_vec<T, V>(w + j * V);
    if (b != nullptr) vb = load_vec<T, V>(b + j * V);
    VecN<T, V> out;
#pragma unroll
    for (int e = 0; e < V; ++e) {
      const float wv = (w != nullptr) ? to_float(vw.e[e]) : 1.f;
      const float bv = (b != nullptr) ? to_float(vb.e[e]) : 0.f;
      from_float((to_float(vx.e[e]) - mean) * rstd * wv + bv, &out.e[e]);
    }
    store_vec<T, V>(yr + j * V, out);
  }
}

// Smallest power-of-two block size that lets every thread cache at most
// 8 vectors of the row.  Returns false if the row is too long to cache.
// With very few rows (m << SM count) the grid cannot fill the GPU, so prefer
// the largest block instead: more threads per block = more memory-level
// parallelism per SM.
bool pick_threads_vpt(int64_t n_vec, bool prefer_large, int* threads, int* vpt_pow2) {
  static const int small_first[] = {32, 64, 128, 256, 512, 1024};
  static const int large_first[] = {1024, 512, 256, 128, 64, 32};
  const int* candidates = prefer_large ? large_first : small_first;
  for (int i = 0; i < 6; ++i) {
    const int t = candidates[i];
    const int64_t v = ceil_div(n_vec, t);
    if (v <= 8) {
      *threads = t;
      int vp = 1;
      while (vp < v) vp <<= 1;
      *vpt_pow2 = vp;
      return true;
    }
  }
  return false;
}

bool is_pow2(int64_t v) { return v > 0 && (v & (v - 1)) == 0; }

inline int scalar_threads(int64_t n) {
  int t = 32;
  while (static_cast<int64_t>(t) < n && t < 1024) t <<= 1;
  return t;
}

template <typename T>
void launch_layernorm(const void* x, void* y, const void* w, const void* b, int64_t m, int64_t n,
                      float eps, cudaStream_t stream) {
  constexpr int V = NativeVec<T>::V;
  const T* px = static_cast<const T*>(x);
  T* py = static_cast<T*>(y);
  const T* pw = w == nullptr ? nullptr : static_cast<const T*>(w);
  const T* pb = b == nullptr ? nullptr : static_cast<const T*>(b);

  const bool vec_ok = (n % V == 0) && aligned16(px) && aligned16(py) &&
                      (pw == nullptr || aligned16(pw)) && (pb == nullptr || aligned16(pb));

  if (vec_ok) {
    const int64_t n_vec = n / V;

    // Strategy 1: very short rows.
    if (n_vec <= 32 && is_pow2(n_vec)) {
      const int rows_per_block = 8 * static_cast<int>(32 / n_vec);
      const int grid = static_cast<int>(ceil_div(m, rows_per_block));
      layernorm_segmented_kernel<T, V><<<grid, 256, 0, stream>>>(px, py, pw, pb, m, n, eps);
      return;
    }

    // Strategy 2: register-cached, one block per row.
    int threads = 0;
    int vpt = 0;
    const bool few_rows = m < 2 * sm_count();
    if (pick_threads_vpt(n_vec, few_rows, &threads, &vpt)) {
      switch (vpt) {
        case 1:
          layernorm_cached_kernel<T, V, 1><<<m, threads, 0, stream>>>(px, py, pw, pb, n, n_vec,
                                                                      eps);
          break;
        case 2:
          layernorm_cached_kernel<T, V, 2><<<m, threads, 0, stream>>>(px, py, pw, pb, n, n_vec,
                                                                      eps);
          break;
        case 4:
          layernorm_cached_kernel<T, V, 4><<<m, threads, 0, stream>>>(px, py, pw, pb, n, n_vec,
                                                                      eps);
          break;
        default:
          layernorm_cached_kernel<T, V, 8><<<m, threads, 0, stream>>>(px, py, pw, pb, n, n_vec,
                                                                      eps);
          break;
      }
      return;
    }

    // Strategy 3a: rows too long to cache -> block per row, two passes.
    layernorm_twopass_kernel<T, V><<<m, 512, 0, stream>>>(px, py, pw, pb, n, n_vec, eps);
    return;
  }

  // Strategy 3b: scalar fallback (odd row lengths / unaligned views).
  const int threads = scalar_threads(n);
  layernorm_twopass_kernel<T, 1><<<m, threads, 0, stream>>>(px, py, pw, pb, n, n, eps);
}

}  // namespace

void layernorm_forward(DType dt, const void* x, void* y, const void* w, const void* b, int64_t m,
                       int64_t n, float eps, cudaStream_t stream) {
  if (m <= 0 || n <= 0) return;
  switch (dt) {
    case DType::kFloat:
      launch_layernorm<float>(x, y, w, b, m, n, eps, stream);
      break;
    case DType::kHalf:
      launch_layernorm<__half>(x, y, w, b, m, n, eps, stream);
      break;
    case DType::kBFloat16:
      launch_layernorm<__nv_bfloat16>(x, y, w, b, m, n, eps, stream);
      break;
  }
}

}  // namespace hpo
