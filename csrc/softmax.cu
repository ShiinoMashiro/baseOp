// Row-wise softmax over the last dimension.
//
// Numerically stable: subtract the row max before exp.  The fast path caches
// the whole row in registers (<= 8 vectors per thread) so x is read from DRAM
// exactly once; huge rows fall back to a three-pass kernel (max, sum, write)
// where the extra reads are usually served from L2.
#include "common.cuh"
#include "host.h"

namespace hpo {
namespace {

using ReduceBuf = float[2 * kMaxWarpsPerBlock];

template <typename T, int V, int VPT>
__global__ void softmax_cached_kernel(const T* __restrict__ x, T* __restrict__ y, int64_t n,
                                      int64_t n_vec) {
  const T* __restrict__ xr = x + static_cast<int64_t>(blockIdx.x) * n;
  T* __restrict__ yr = y + static_cast<int64_t>(blockIdx.x) * n;
  const int64_t stride = blockDim.x;
  const int64_t t = threadIdx.x;
  VecN<T, V> cache[VPT];

  float mx = -FLT_MAX;
#pragma unroll
  for (int k = 0; k < VPT; ++k) {
    const int64_t j = t + static_cast<int64_t>(k) * stride;
    if (j < n_vec) {
      cache[k] = load_vec<T, V>(xr + j * V);
#pragma unroll
      for (int e = 0; e < V; ++e) mx = fmaxf(mx, to_float(cache[k].e[e]));
    }
  }

  __shared__ ReduceBuf smem;
  block_reduce_max(mx, smem, blockDim.x >> 5);

  float sum = 0.f;
#pragma unroll
  for (int k = 0; k < VPT; ++k) {
    const int64_t j = t + static_cast<int64_t>(k) * stride;
    if (j < n_vec) {
#pragma unroll
      for (int e = 0; e < V; ++e) sum += expf(to_float(cache[k].e[e]) - mx);
    }
  }
  block_reduce_sum(sum, smem, blockDim.x >> 5);
  const float inv_sum = 1.f / sum;

#pragma unroll
  for (int k = 0; k < VPT; ++k) {
    const int64_t j = t + static_cast<int64_t>(k) * stride;
    if (j < n_vec) {
      VecN<T, V> out;
#pragma unroll
      for (int e = 0; e < V; ++e) {
        from_float(expf(to_float(cache[k].e[e]) - mx) * inv_sum, &out.e[e]);
      }
      store_vec<T, V>(yr + j * V, out);
    }
  }
}

template <typename T, int V>
__global__ void softmax_twopass_kernel(const T* __restrict__ x, T* __restrict__ y, int64_t n,
                                       int64_t n_vec) {
  const T* __restrict__ xr = x + static_cast<int64_t>(blockIdx.x) * n;
  T* __restrict__ yr = y + static_cast<int64_t>(blockIdx.x) * n;
  float mx = -FLT_MAX;
  for (int64_t j = threadIdx.x; j < n_vec; j += blockDim.x) {
    const VecN<T, V> vx = load_vec<T, V>(xr + j * V);
#pragma unroll
    for (int e = 0; e < V; ++e) mx = fmaxf(mx, to_float(vx.e[e]));
  }

  __shared__ ReduceBuf smem;
  block_reduce_max(mx, smem, blockDim.x >> 5);

  float sum = 0.f;
  for (int64_t j = threadIdx.x; j < n_vec; j += blockDim.x) {
    const VecN<T, V> vx = load_vec<T, V>(xr + j * V);
#pragma unroll
    for (int e = 0; e < V; ++e) sum += expf(to_float(vx.e[e]) - mx);
  }
  block_reduce_sum(sum, smem, blockDim.x >> 5);
  const float inv_sum = 1.f / sum;

  for (int64_t j = threadIdx.x; j < n_vec; j += blockDim.x) {
    const VecN<T, V> vx = load_vec<T, V>(xr + j * V);
    VecN<T, V> out;
#pragma unroll
    for (int e = 0; e < V; ++e) {
      from_float(expf(to_float(vx.e[e]) - mx) * inv_sum, &out.e[e]);
    }
    store_vec<T, V>(yr + j * V, out);
  }
}

bool pick_threads_vpt(int64_t n_vec, int* threads, int* vpt_pow2) {
  static const int candidates[] = {32, 64, 128, 256, 512, 1024};
  for (int t : candidates) {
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

inline int scalar_threads(int64_t n) {
  int t = 32;
  while (static_cast<int64_t>(t) < n && t < 1024) t <<= 1;
  return t;
}

template <typename T>
void launch_softmax(const void* x, void* y, int64_t m, int64_t n, cudaStream_t stream) {
  constexpr int V = NativeVec<T>::V;
  const T* px = static_cast<const T*>(x);
  T* py = static_cast<T*>(y);

  const bool vec_ok = (n % V == 0) && aligned16(px) && aligned16(py);

  if (vec_ok) {
    const int64_t n_vec = n / V;
    int threads = 0;
    int vpt = 0;
    if (pick_threads_vpt(n_vec, &threads, &vpt)) {
      switch (vpt) {
        case 1:
          softmax_cached_kernel<T, V, 1><<<m, threads, 0, stream>>>(px, py, n, n_vec);
          break;
        case 2:
          softmax_cached_kernel<T, V, 2><<<m, threads, 0, stream>>>(px, py, n, n_vec);
          break;
        case 4:
          softmax_cached_kernel<T, V, 4><<<m, threads, 0, stream>>>(px, py, n, n_vec);
          break;
        default:
          softmax_cached_kernel<T, V, 8><<<m, threads, 0, stream>>>(px, py, n, n_vec);
          break;
      }
      return;
    }
    softmax_twopass_kernel<T, V><<<m, 512, 0, stream>>>(px, py, n, n_vec);
    return;
  }

  const int threads = scalar_threads(n);
  softmax_twopass_kernel<T, 1><<<m, threads, 0, stream>>>(px, py, n, n);
}

}  // namespace

void softmax_forward(DType dt, const void* x, void* y, int64_t m, int64_t n,
                     cudaStream_t stream) {
  if (m <= 0 || n <= 0) return;
  switch (dt) {
    case DType::kFloat:
      launch_softmax<float>(x, y, m, n, stream);
      break;
    case DType::kHalf:
      launch_softmax<__half>(x, y, m, n, stream);
      break;
    case DType::kBFloat16:
      launch_softmax<__nv_bfloat16>(x, y, m, n, stream);
      break;
  }
}

}  // namespace hpo
