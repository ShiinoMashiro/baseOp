// Flat element-wise kernels (add / mul / silu).
//
// These are pure streaming operators: arithmetic intensity is ~0.08 FLOP/byte,
// far below the machine balance of the GPU, so the only thing that matters is
// saturating DRAM.  The fast path issues one 128-bit load per input per thread
// (and one 128-bit store) and walks the buffer with a grid-stride loop.
#include "common.cuh"
#include "host.h"

namespace hpo {
namespace {

struct AddOp {
  __device__ __forceinline__ static float apply(float a, float b) { return a + b; }
};
struct MulOp {
  __device__ __forceinline__ static float apply(float a, float b) { return a * b; }
};
struct SiluOp {
  __device__ __forceinline__ static float apply(float x) { return x / (1.f + expf(-x)); }
};

constexpr int kThreads = 256;

// Cap the grid at a small multiple of the SM count and let each thread iterate
// over several vectors: fewer blocks to schedule while keeping every SM busy.
inline int grid_for(int64_t work_items, int threads) {
  const int64_t max_blocks = static_cast<int64_t>(sm_count()) * 32;
  int64_t blocks = ceil_div(work_items, threads);
  if (blocks > max_blocks) blocks = max_blocks;
  return static_cast<int>(blocks);
}

template <typename T, typename Op>
__global__ void binary_vec_kernel(const VecN<T, NativeVec<T>::V>* __restrict__ a,
                                  const VecN<T, NativeVec<T>::V>* __restrict__ b,
                                  VecN<T, NativeVec<T>::V>* __restrict__ c, int64_t n_vec) {
  constexpr int V = NativeVec<T>::V;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_vec;
       i += stride) {
    const VecN<T, V> va = a[i];
    const VecN<T, V> vb = b[i];
    VecN<T, V> vc;
#pragma unroll
    for (int k = 0; k < V; ++k) {
      from_float(Op::apply(to_float(va.e[k]), to_float(vb.e[k])), &vc.e[k]);
    }
    c[i] = vc;
  }
}

template <typename T, typename Op>
__global__ void unary_vec_kernel(const VecN<T, NativeVec<T>::V>* __restrict__ x,
                                 VecN<T, NativeVec<T>::V>* __restrict__ y, int64_t n_vec) {
  constexpr int V = NativeVec<T>::V;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_vec;
       i += stride) {
    const VecN<T, V> vx = x[i];
    VecN<T, V> vy;
#pragma unroll
    for (int k = 0; k < V; ++k) from_float(Op::apply(to_float(vx.e[k])), &vy.e[k]);
    y[i] = vy;
  }
}

// Fallback for sizes that are not a multiple of the vector width or for
// pointers that are not 16-byte aligned.
template <typename T, typename Op>
__global__ void binary_scalar_kernel(const T* __restrict__ a, const T* __restrict__ b,
                                     T* __restrict__ c, int64_t n) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    from_float(Op::apply(to_float(a[i]), to_float(b[i])), &c[i]);
  }
}

template <typename T, typename Op>
__global__ void unary_scalar_kernel(const T* __restrict__ x, T* __restrict__ y, int64_t n) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    from_float(Op::apply(to_float(x[i])), &y[i]);
  }
}

template <typename T, typename Op>
void launch_binary(const void* a, const void* b, void* c, int64_t n, cudaStream_t stream) {
  constexpr int V = NativeVec<T>::V;
  const T* pa = static_cast<const T*>(a);
  const T* pb = static_cast<const T*>(b);
  T* pc = static_cast<T*>(c);
  if (n % V == 0 && aligned16(pa) && aligned16(pb) && aligned16(pc)) {
    const int64_t n_vec = n / V;
    const int grid = grid_for(n_vec, kThreads);
    binary_vec_kernel<T, Op><<<grid, kThreads, 0, stream>>>(
        reinterpret_cast<const VecN<T, V>*>(pa), reinterpret_cast<const VecN<T, V>*>(pb),
        reinterpret_cast<VecN<T, V>*>(pc), n_vec);
  } else {
    const int grid = grid_for(n, kThreads);
    binary_scalar_kernel<T, Op><<<grid, kThreads, 0, stream>>>(pa, pb, pc, n);
  }
}

template <typename T, typename Op>
void launch_unary(const void* x, void* y, int64_t n, cudaStream_t stream) {
  constexpr int V = NativeVec<T>::V;
  const T* px = static_cast<const T*>(x);
  T* py = static_cast<T*>(y);
  if (n % V == 0 && aligned16(px) && aligned16(py)) {
    const int64_t n_vec = n / V;
    const int grid = grid_for(n_vec, kThreads);
    unary_vec_kernel<T, Op><<<grid, kThreads, 0, stream>>>(
        reinterpret_cast<const VecN<T, V>*>(px), reinterpret_cast<VecN<T, V>*>(py), n_vec);
  } else {
    const int grid = grid_for(n, kThreads);
    unary_scalar_kernel<T, Op><<<grid, kThreads, 0, stream>>>(px, py, n);
  }
}

}  // namespace

void eltwise_binary(DType dt, const void* a, const void* b, void* c, int64_t n, int op,
                    cudaStream_t stream) {
  if (n <= 0) return;
  switch (dt) {
    case DType::kFloat:
      op == 0 ? launch_binary<float, AddOp>(a, b, c, n, stream)
              : launch_binary<float, MulOp>(a, b, c, n, stream);
      break;
    case DType::kHalf:
      op == 0 ? launch_binary<__half, AddOp>(a, b, c, n, stream)
              : launch_binary<__half, MulOp>(a, b, c, n, stream);
      break;
    case DType::kBFloat16:
      op == 0 ? launch_binary<__nv_bfloat16, AddOp>(a, b, c, n, stream)
              : launch_binary<__nv_bfloat16, MulOp>(a, b, c, n, stream);
      break;
  }
}

void eltwise_silu(DType dt, const void* x, void* y, int64_t n, cudaStream_t stream) {
  if (n <= 0) return;
  switch (dt) {
    case DType::kFloat:
      launch_unary<float, SiluOp>(x, y, n, stream);
      break;
    case DType::kHalf:
      launch_unary<__half, SiluOp>(x, y, n, stream);
      break;
    case DType::kBFloat16:
      launch_unary<__nv_bfloat16, SiluOp>(x, y, n, stream);
      break;
  }
}

}  // namespace hpo
