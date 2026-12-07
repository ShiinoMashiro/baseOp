// RMSNorm over the last dimension: y = x / sqrt(mean(x^2) + eps) * w
//
// Same strategy split as LayerNorm (segmented warp for tiny rows,
// register-cached block per row for the common case, two-pass for huge rows),
// but only sum(x^2) has to be reduced.
#include "common.cuh"
#include "host.h"

namespace hpo {
namespace {

using ReduceBuf = float[2 * kMaxWarpsPerBlock];

// ---------- strategy 1: segmented warp, one row = 32/n_vec lanes ----------
template <typename T, int V>
__global__ void rmsnorm_segmented_kernel(const T* __restrict__ x, T* __restrict__ y,
                                         const T* __restrict__ w, int64_t m, int64_t n,
                                         float eps) {
  const int width = static_cast<int>(n / V);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int rows_per_warp = 32 / width;
  const int rows_per_block = rows_per_warp * (blockDim.x >> 5);
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * rows_per_block + warp * rows_per_warp + lane / width;
  const bool active = row < m;
  const int vcol = lane & (width - 1);
  const int64_t col = static_cast<int64_t>(vcol) * V;

  float sumsq = 0.f;
  VecN<T, V> vx;
  if (active) {
    vx = load_vec<T, V>(x + row * n + col);
#pragma unroll
    for (int e = 0; e < V; ++e) {
      const float f = to_float(vx.e[e]);
      sumsq += f * f;
    }
  }
  for (int off = width >> 1; off > 0; off >>= 1) {
    sumsq += __shfl_down_sync(0xffffffffu, sumsq, off, width);
  }
  sumsq = __shfl_sync(0xffffffffu, sumsq, 0, width);

  const float rstd = rsqrtf(sumsq / static_cast<float>(n) + eps);

  if (active) {
    VecN<T, V> vw;
    if (w != nullptr) vw = load_vec<T, V>(w + col);
    VecN<T, V> out;
#pragma unroll
    for (int e = 0; e < V; ++e) {
      const float wv = (w != nullptr) ? to_float(vw.e[e]) : 1.f;
      from_float(to_float(vx.e[e]) * rstd * wv, &out.e[e]);
    }
    store_vec<T, V>(y + row * n + col, out);
  }
}

// ---------- strategy 2: one block per row, x cached in registers ----------
template <typename T, int V, int VPT>
__global__ void rmsnorm_cached_kernel(const T* __restrict__ x, T* __restrict__ y,
                                      const T* __restrict__ w, int64_t n, int64_t n_vec,
                                      float eps) {
  const T* __restrict__ xr = x + static_cast<int64_t>(blockIdx.x) * n;
  T* __restrict__ yr = y + static_cast<int64_t>(blockIdx.x) * n;
  const int64_t stride = blockDim.x;
  const int64_t t = threadIdx.x;
  VecN<T, V> cache[VPT];
  float sumsq = 0.f;

#pragma unroll
  for (int k = 0; k < VPT; ++k) {
    const int64_t j = t + static_cast<int64_t>(k) * stride;
    if (j < n_vec) {
      cache[k] = load_vec<T, V>(xr + j * V);
#pragma unroll
      for (int e = 0; e < V; ++e) {
        const float f = to_float(cache[k].e[e]);
        sumsq += f * f;
      }
    }
  }

  __shared__ ReduceBuf smem;
  block_reduce_sum(sumsq, smem, blockDim.x >> 5);
  const float rstd = rsqrtf(sumsq / static_cast<float>(n) + eps);

#pragma unroll
  for (int k = 0; k < VPT; ++k) {
    const int64_t j = t + static_cast<int64_t>(k) * stride;
    if (j < n_vec) {
      VecN<T, V> vw;
      if (w != nullptr) vw = load_vec<T, V>(w + j * V);
      VecN<T, V> out;
#pragma unroll
      for (int e = 0; e < V; ++e) {
        const float wv = (w != nullptr) ? to_float(vw.e[e]) : 1.f;
        from_float(to_float(cache[k].e[e]) * rstd * wv, &out.e[e]);
      }
      store_vec<T, V>(yr + j * V, out);
    }
  }
}

// ---------- strategy 3: two-pass, one block per row ----------
template <typename T, int V>
__global__ void rmsnorm_twopass_kernel(const T* __restrict__ x, T* __restrict__ y,
                                       const T* __restrict__ w, int64_t n, int64_t n_vec,
                                       float eps) {
  const T* __restrict__ xr = x + static_cast<int64_t>(blockIdx.x) * n;
  T* __restrict__ yr = y + static_cast<int64_t>(blockIdx.x) * n;
  float sumsq = 0.f;
  for (int64_t j = threadIdx.x; j < n_vec; j += blockDim.x) {
    const VecN<T, V> vx = load_vec<T, V>(xr + j * V);
#pragma unroll
    for (int e = 0; e < V; ++e) {
      const float f = to_float(vx.e[e]);
      sumsq += f * f;
    }
  }

  __shared__ ReduceBuf smem;
  block_reduce_sum(sumsq, smem, blockDim.x >> 5);
  const float rstd = rsqrtf(sumsq / static_cast<float>(n) + eps);

  for (int64_t j = threadIdx.x; j < n_vec; j += blockDim.x) {
    const VecN<T, V> vx = load_vec<T, V>(xr + j * V);
    VecN<T, V> vw;
    if (w != nullptr) vw = load_vec<T, V>(w + j * V);
    VecN<T, V> out;
#pragma unroll
    for (int e = 0; e < V; ++e) {
      const float wv = (w != nullptr) ? to_float(vw.e[e]) : 1.f;
      from_float(to_float(vx.e[e]) * rstd * wv, &out.e[e]);
    }
    store_vec<T, V>(yr + j * V, out);
  }
}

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
void launch_rmsnorm(const void* x, void* y, const void* w, int64_t m, int64_t n, float eps,
                    cudaStream_t stream) {
  constexpr int V = NativeVec<T>::V;
  const T* px = static_cast<const T*>(x);
  T* py = static_cast<T*>(y);
  const T* pw = w == nullptr ? nullptr : static_cast<const T*>(w);

  const bool vec_ok =
      (n % V == 0) && aligned16(px) && aligned16(py) && (pw == nullptr || aligned16(pw));

  if (vec_ok) {
    const int64_t n_vec = n / V;

    if (n_vec <= 32 && is_pow2(n_vec)) {
      const int rows_per_block = 8 * static_cast<int>(32 / n_vec);
      const int grid = static_cast<int>(ceil_div(m, rows_per_block));
      rmsnorm_segmented_kernel<T, V><<<grid, 256, 0, stream>>>(px, py, pw, m, n, eps);
      return;
    }

    int threads = 0;
    int vpt = 0;
    const bool few_rows = m < 2 * sm_count();
    if (pick_threads_vpt(n_vec, few_rows, &threads, &vpt)) {
      switch (vpt) {
        case 1:
          rmsnorm_cached_kernel<T, V, 1><<<m, threads, 0, stream>>>(px, py, pw, n, n_vec, eps);
          break;
        case 2:
          rmsnorm_cached_kernel<T, V, 2><<<m, threads, 0, stream>>>(px, py, pw, n, n_vec, eps);
          break;
        case 4:
          rmsnorm_cached_kernel<T, V, 4><<<m, threads, 0, stream>>>(px, py, pw, n, n_vec, eps);
          break;
        default:
          rmsnorm_cached_kernel<T, V, 8><<<m, threads, 0, stream>>>(px, py, pw, n, n_vec, eps);
          break;
      }
      return;
    }

    rmsnorm_twopass_kernel<T, V><<<m, 512, 0, stream>>>(px, py, pw, n, n_vec, eps);
    return;
  }

  const int threads = scalar_threads(n);
  rmsnorm_twopass_kernel<T, 1><<<m, threads, 0, stream>>>(px, py, pw, n, n, eps);
}

}  // namespace

void rmsnorm_forward(DType dt, const void* x, void* y, const void* w, int64_t m, int64_t n,
                     float eps, cudaStream_t stream) {
  if (m <= 0 || n <= 0) return;
  switch (dt) {
    case DType::kFloat:
      launch_rmsnorm<float>(x, y, w, m, n, eps, stream);
      break;
    case DType::kHalf:
      launch_rmsnorm<__half>(x, y, w, m, n, eps, stream);
      break;
    case DType::kBFloat16:
      launch_rmsnorm<__nv_bfloat16>(x, y, w, m, n, eps, stream);
      break;
  }
}

}  // namespace hpo
