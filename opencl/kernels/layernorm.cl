// LayerNorm over the last dimension, same strategy split as the CUDA kernels:
//   * hpo_ln_segmented : tiny rows (n_vec <= 32, power of two). One workgroup
//     handles HPO_THREADS / n_vec rows; each row's group reduces through local
//     memory. Keeps every lane of the workgroup busy.
//   * hpo_ln_cached    : one workgroup per row, each thread caches up to
//     HPO_VPT vectors in private memory, so x is read from global memory once.
//   * hpo_ln_twopass   : very long rows / scalar fallback, two passes.
//
// y = (x - mean) * rsqrt(var + eps) * w + b     (w/b optional, NULL -> skip)

__kernel void hpo_ln_segmented(__global const hpo_scalar* x, __global hpo_scalar* y,
                               __global const hpo_scalar* w, __global const hpo_scalar* b,
                               long m, long n, long n_vec, float eps, int tpr) {
  __local float lpart[HPO_THREADS];
  __local float lpart2[HPO_THREADS];
  __local float lrow[HPO_THREADS];
  __local float lrow2[HPO_THREADS];

  const uint lid = get_local_id(0);
  const uint lsize = get_local_size(0);
  const uint rows_per_wg = lsize / (uint)tpr;
  const uint row_in_wg = lid / (uint)tpr;
  const uint lane = lid % (uint)tpr;
  const long row = (long)get_group_id(0) * rows_per_wg + row_in_wg;
  const bool active = row < m;
  const size_t j = (size_t)row * n_vec + lane;

  float sum = 0.f, sumsq = 0.f;
  HPO_VT vx;
  if (active) {
    vx = hpo_load(x, j);
#pragma unroll
    for (int e = 0; e < HPO_VEC; ++e) {
      float v = HPO_GET(vx, e);
      sum += v;
      sumsq += v * v;
    }
  }
  lpart[lid] = sum;
  lpart2[lid] = sumsq;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (lane == 0) {
    float s = 0.f, ss = 0.f;
    for (int k = 0; k < tpr; ++k) {
      s += lpart[lid + k];
      ss += lpart2[lid + k];
    }
    lrow[row_in_wg] = s;
    lrow2[row_in_wg] = ss;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const float inv_n = 1.0f / (float)n;
  const float mean = lrow[row_in_wg] * inv_n;
  const float var = fmax(lrow2[row_in_wg] * inv_n - mean * mean, 0.0f);
  const float rstd = rsqrt(var + eps);

  if (active) {
    HPO_VT out;
    HPO_VT vw, vb;
    if (w) vw = hpo_load(w, lane);
    if (b) vb = hpo_load(b, lane);
#pragma unroll
    for (int e = 0; e < HPO_VEC; ++e) {
      float v = (HPO_GET(vx, e) - mean) * rstd;
      if (w) v *= HPO_GET(vw, e);
      if (b) v += HPO_GET(vb, e);
      HPO_SET(out, e, v);
    }
    hpo_store(y, j, out);
  }
}

__kernel void hpo_ln_cached(__global const hpo_scalar* x, __global hpo_scalar* y,
                            __global const hpo_scalar* w, __global const hpo_scalar* b,
                            long n, long n_vec, float eps) {
  __local float red1[HPO_THREADS];
  __local float red2[HPO_THREADS];

  const uint lid = get_local_id(0);
  const uint lsize = get_local_size(0);
  const long row = (long)get_group_id(0);
  __global const hpo_scalar* xr = x + (size_t)row * n;
  __global hpo_scalar* yr = y + (size_t)row * n;

  HPO_VT cache[HPO_VPT];
  float sum = 0.f, sumsq = 0.f;
#pragma unroll
  for (int k = 0; k < HPO_VPT; ++k) {
    const size_t j = lid + (size_t)k * lsize;
    if (j < (size_t)n_vec) {
      cache[k] = hpo_load(xr, j);
#pragma unroll
      for (int e = 0; e < HPO_VEC; ++e) {
        float v = HPO_GET(cache[k], e);
        sum += v;
        sumsq += v * v;
      }
    }
  }

  float s = sum, ss = sumsq;
  hpo_wg_reduce2(&s, &ss, red1, red2, lid, lsize);

  const float inv_n = 1.0f / (float)n;
  const float mean = s * inv_n;
  const float var = fmax(ss * inv_n - mean * mean, 0.0f);
  const float rstd = rsqrt(var + eps);

#pragma unroll
  for (int k = 0; k < HPO_VPT; ++k) {
    const size_t j = lid + (size_t)k * lsize;
    if (j < (size_t)n_vec) {
      HPO_VT vw, vb;
      if (w) vw = hpo_load(w, j);
      if (b) vb = hpo_load(b, j);
      HPO_VT out;
#pragma unroll
      for (int e = 0; e < HPO_VEC; ++e) {
        float v = (HPO_GET(cache[k], e) - mean) * rstd;
        if (w) v *= HPO_GET(vw, e);
        if (b) v += HPO_GET(vb, e);
        HPO_SET(out, e, v);
      }
      hpo_store(yr, j, out);
    }
  }
}

__kernel void hpo_ln_twopass(__global const hpo_scalar* x, __global hpo_scalar* y,
                             __global const hpo_scalar* w, __global const hpo_scalar* b,
                             long n, long n_vec, float eps) {
  __local float red1[HPO_THREADS];
  __local float red2[HPO_THREADS];

  const uint lid = get_local_id(0);
  const uint lsize = get_local_size(0);
  const long row = (long)get_group_id(0);
  __global const hpo_scalar* xr = x + (size_t)row * n;
  __global hpo_scalar* yr = y + (size_t)row * n;

  float sum = 0.f, sumsq = 0.f;
  for (size_t j = lid; j < (size_t)n_vec; j += lsize) {
    HPO_VT vx = hpo_load(xr, j);
#pragma unroll
    for (int e = 0; e < HPO_VEC; ++e) {
      float v = HPO_GET(vx, e);
      sum += v;
      sumsq += v * v;
    }
  }
  hpo_wg_reduce2(&sum, &sumsq, red1, red2, lid, lsize);

  const float inv_n = 1.0f / (float)n;
  const float mean = sum * inv_n;
  const float var = fmax(sumsq * inv_n - mean * mean, 0.0f);
  const float rstd = rsqrt(var + eps);

  for (size_t j = lid; j < (size_t)n_vec; j += lsize) {
    HPO_VT vx = hpo_load(xr, j);
    HPO_VT vw, vb;
    if (w) vw = hpo_load(w, j);
    if (b) vb = hpo_load(b, j);
    HPO_VT out;
#pragma unroll
    for (int e = 0; e < HPO_VEC; ++e) {
      float v = (HPO_GET(vx, e) - mean) * rstd;
      if (w) v *= HPO_GET(vw, e);
      if (b) v += HPO_GET(vb, e);
      HPO_SET(out, e, v);
    }
    hpo_store(yr, j, out);
  }
}
