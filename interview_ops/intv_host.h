// Raw-pointer launch declarations shared by the interview kernels and the
// torch bindings.  Keeping the .cu files torch-free keeps compile times low.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace intv {

// ---- reduction / scan ----
int reduce_blocks(int64_t n);
int scan_blocks(int64_t n);
void reduce_sum_launch(const float* x, float* partial, float* out, int64_t n, int blocks,
                       cudaStream_t stream);
void reduce_sum_atomic_launch(const float* x, float* out, int64_t n, cudaStream_t stream);
void argmax_rows_launch(const float* x, int64_t* out, int64_t m, int64_t n, cudaStream_t stream);
void scan_inclusive_launch(const float* x, float* y, float* partials, float* carry, int64_t n,
                           int blocks, cudaStream_t stream);

// ---- matrix ops ----
void transpose_naive_launch(const float* in, float* out, int w, int h, cudaStream_t stream);
void transpose_tiled_launch(const float* in, float* out, int w, int h, cudaStream_t stream);
void gemv_launch(const float* a, const float* x, float* y, int m, int k, cudaStream_t stream);
void sgemm_naive_launch(const float* a, const float* b, float* c, int m, int n, int k,
                        cudaStream_t stream);
void sgemm_tiled_launch(const float* a, const float* b, float* c, int m, int n, int k,
                        cudaStream_t stream);
void sgemm_reg_launch(const float* a, const float* b, float* c, int m, int n, int k,
                      cudaStream_t stream);

// ---- LLM ops ----
// x: [B, S, H, D]; cos/sin: [S, D/2]; y: [B, S, H, D]
void rope_launch(const float* x, const float* cos, const float* sin, float* y, int batch, int seq,
                 int heads, int dim, cudaStream_t stream);

// q: [Hq, D]; k/v cache: [Hkv, S, D]; out: [Hq, D]
void attention_decode_launch(const float* q, const float* k, const float* v, float* out, int hq,
                             int hkv, int seq, int dim, cudaStream_t stream);

}  // namespace intv
