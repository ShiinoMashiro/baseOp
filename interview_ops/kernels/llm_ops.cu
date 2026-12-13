// LLM-specific interview kernels: RoPE and single-query decode attention with a
// KV cache and GQA.  Both are fp32 and written for clarity; see ../README.md.
#include "common.cuh"
#include "intv_host.h"

namespace intv {
namespace {

// y = rope(x) with the GPT-NeoX half-split convention:
//   y[d]        = x[d]        * cos[s,d] - x[d+D/2] * sin[s,d]
//   y[d + D/2]  = x[d + D/2]  * cos[s,d] + x[d]     * sin[s,d]
// cos/sin are [S, D/2] and broadcast over batch and heads.
__global__ void rope_vec4_kernel(const float* __restrict__ x, const float* __restrict__ cos,
                                 const float* __restrict__ sin, float* __restrict__ y, int seq,
                                 int heads, int half, int64_t n_groups) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_groups;
       i += stride) {
    const int64_t p = i * 4;                  // first (row, d) pair of this group
    const int64_t row = p / half;             // (batch*S + s) * heads + h
    const int d = static_cast<int>(p - row * half);
    const int64_t base = row * (2 * half) + d;  // element index in x/y
    const int s = static_cast<int>((row / heads) % seq);

    const hpo::VecN<float, 4> x1 = *reinterpret_cast<const hpo::VecN<float, 4>*>(x + base);
    const hpo::VecN<float, 4> x2 = *reinterpret_cast<const hpo::VecN<float, 4>*>(x + base + half);
    const hpo::VecN<float, 4> c =
        *reinterpret_cast<const hpo::VecN<float, 4>*>(cos + static_cast<int64_t>(s) * half + d);
    const hpo::VecN<float, 4> sn =
        *reinterpret_cast<const hpo::VecN<float, 4>*>(sin + static_cast<int64_t>(s) * half + d);

    hpo::VecN<float, 4> o1, o2;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      o1.e[e] = x1.e[e] * c.e[e] - x2.e[e] * sn.e[e];
      o2.e[e] = x2.e[e] * c.e[e] + x1.e[e] * sn.e[e];
    }
    *reinterpret_cast<hpo::VecN<float, 4>*>(y + base) = o1;
    *reinterpret_cast<hpo::VecN<float, 4>*>(y + base + half) = o2;
  }
}

__global__ void rope_scalar_kernel(const float* __restrict__ x, const float* __restrict__ cos,
                                   const float* __restrict__ sin, float* __restrict__ y, int seq,
                                   int heads, int half, int dim, int64_t n_pairs) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; p < n_pairs;
       p += stride) {
    const int64_t row = p / half;
    const int d = static_cast<int>(p - row * half);
    const int64_t base = row * dim + d;
    const int s = static_cast<int>((row / heads) % seq);
    const float c = cos[static_cast<int64_t>(s) * half + d];
    const float sn = sin[static_cast<int64_t>(s) * half + d];
    const float x1 = x[base];
    const float x2 = x[base + half];
    y[base] = x1 * c - x2 * sn;
    y[base + half] = x2 * c + x1 * sn;
  }
}

// Single-query decode attention:
//   q [Hq, D], k/v cache [Hkv, S, D], out [Hq, D], GQA: Hq % Hkv == 0.
// One block per query head:
//   1. warp-per-score dot products -> scores in dynamic shared memory
//   2. block max + block sum (stable softmax), probs written back in place
//   3. each thread owns output dims, accumulates sum_s p[s] * v[s, d]
// Dynamic shared memory: D floats for q + S floats for the scores.
template <int THREADS>
__global__ void attention_decode_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                        const float* __restrict__ v, float* __restrict__ out,
                                        int hq, int hkv, int seq, int dim) {
  extern __shared__ float dyn[];
  float* qs = dyn;          // [dim]
  float* scores = dyn + dim;  // [seq]
  __shared__ float red[2 * (THREADS / 32)];

  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  constexpr int kWarps = THREADS / 32;
  const int group = hq / hkv;
  const int kv_head = h / group;

  for (int d = tid; d < dim; d += THREADS) qs[d] = q[static_cast<int64_t>(h) * dim + d];
  __syncthreads();

  const float scale = rsqrtf(static_cast<float>(dim));
  const float* kb = k + static_cast<int64_t>(kv_head) * seq * dim;
  const float* vb = v + static_cast<int64_t>(kv_head) * seq * dim;

  // 1) scores: one warp per (seq position, key head)
  for (int s = warp; s < seq; s += kWarps) {
    const float* kr = kb + static_cast<int64_t>(s) * dim;
    float acc = 0.f;
    for (int d = lane; d < dim; d += 32) acc += qs[d] * kr[d];
    acc = hpo::warp_reduce_sum(acc);
    if (lane == 0) scores[s] = acc * scale;
  }
  __syncthreads();

  // 2) stable softmax over the whole row
  float mx = -FLT_MAX;
  for (int s = tid; s < seq; s += THREADS) mx = fmaxf(mx, scores[s]);
  hpo::block_reduce_max(mx, red, kWarps);

  float sum = 0.f;
  for (int s = tid; s < seq; s += THREADS) sum += expf(scores[s] - mx);
  hpo::block_reduce_sum(sum, red, kWarps);
  const float inv = 1.f / sum;
  for (int s = tid; s < seq; s += THREADS) scores[s] = expf(scores[s] - mx) * inv;
  __syncthreads();

  // 3) weighted sum over V: thread t owns output channels t, t+THREADS, ...
  for (int d = tid; d < dim; d += THREADS) {
    float acc = 0.f;
    for (int s = 0; s < seq; ++s) acc += scores[s] * vb[static_cast<int64_t>(s) * dim + d];
    out[static_cast<int64_t>(h) * dim + d] = acc;
  }
}

}  // namespace

void rope_launch(const float* x, const float* cos, const float* sin, float* y, int batch, int seq,
                 int heads, int dim, cudaStream_t stream) {
  const int half = dim / 2;
  const int64_t n_pairs = static_cast<int64_t>(batch) * seq * heads * half;
  const int threads = 256;
  if (n_pairs == 0) return;
  if (half % 4 == 0) {
    const int64_t n_groups = n_pairs / 4;
    const int64_t cap = static_cast<int64_t>(hpo::sm_count()) * 32;
    int64_t blocks = (n_groups + threads - 1) / threads;
    if (blocks > cap) blocks = cap;
    rope_vec4_kernel<<<static_cast<int>(blocks), threads, 0, stream>>>(x, cos, sin, y, seq, heads,
                                                                       half, n_groups);
  } else {
    const int64_t cap = static_cast<int64_t>(hpo::sm_count()) * 32;
    int64_t blocks = (n_pairs + threads - 1) / threads;
    if (blocks > cap) blocks = cap;
    rope_scalar_kernel<<<static_cast<int>(blocks), threads, 0, stream>>>(x, cos, sin, y, seq,
                                                                         heads, half, dim, n_pairs);
  }
}

void attention_decode_launch(const float* q, const float* k, const float* v, float* out, int hq,
                             int hkv, int seq, int dim, cudaStream_t stream) {
  constexpr int kThreads = 256;
  const size_t smem = (static_cast<size_t>(dim) + seq) * sizeof(float);
  if (smem > 48 * 1024) {
    cudaFuncSetAttribute(attention_decode_kernel<kThreads>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
  }
  attention_decode_kernel<kThreads><<<hq, kThreads, smem, stream>>>(q, k, v, out, hq, hkv, seq,
                                                                    dim);
}

}  // namespace intv
