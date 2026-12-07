// Host-side entry points implemented by the .cu files.  Keeping this header
// free of torch headers lets the CUDA translation units compile independently
// of the Python binding layer.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace hpo {

enum class DType : int { kFloat = 0, kHalf = 1, kBFloat16 = 2 };

// Element-wise binary op: c = op(a, b), op = 0 -> add, op = 1 -> mul.
// All pointers must be contiguous and 16-byte aligned for the vector path;
// misaligned data transparently falls back to the scalar kernel.
void eltwise_binary(DType dt, const void* a, const void* b, void* c, int64_t n, int op,
                    cudaStream_t stream);

// Element-wise unary op: y = silu(x).
void eltwise_silu(DType dt, const void* x, void* y, int64_t n, cudaStream_t stream);

// Row-wise LayerNorm over the last dimension.  x/y are [m, n] contiguous.
// w/b are optional (nullptr -> no affine transform).
void layernorm_forward(DType dt, const void* x, void* y, const void* w, const void* b,
                       int64_t m, int64_t n, float eps, cudaStream_t stream);

// Row-wise RMSNorm over the last dimension.  w is optional.
void rmsnorm_forward(DType dt, const void* x, void* y, const void* w, int64_t m, int64_t n,
                     float eps, cudaStream_t stream);

// Row-wise softmax over the last dimension (subtracts the row max).
void softmax_forward(DType dt, const void* x, void* y, int64_t m, int64_t n,
                     cudaStream_t stream);

}  // namespace hpo
