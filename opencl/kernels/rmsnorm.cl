// RMSNorm over the last dimension: y = x * rsqrt(mean(x^2) + eps) * w
// Same three strategies as LayerNorm; only sum(x^2) is reduced.

__kernel void hpo_rms_segmented(__global const hpo_scalar* x, __global hpo_scalar* y,
                                __global const hpo_scalar* w, long m, long n, long n_vec,
                                float eps, int tpr) {
  __local float lpart[HPO_THREADS];
  __local float lrow[HPO_THREADS];

  const uint lid = get_local_id(0);
  const uint lsize = get_local_size(0);
  const uint rows_per_wg = lsize / (uint)tpr;
  const uint row_in_wg = lid / (uint)tpr;
  const uint lane = lid % (uint)tpr;
  const long row = (long)get_group_id(0) * rows_per_wg + row_in_wg;
  const bool active = row < m;
  const size_t j = (size_t)row * n_vec + lane;

  float sumsq = 0.f;
  HPO_VT vx;
  if (active) {
    vx = hpo_load(x, j);
#pragma unroll
    for (int e = 0; e < HPO_VEC; ++e) {
      float v = HPO_GET(vx, e);
      sumsq += v * v;
    }
  }
  lpart[lid] = sumsq;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (lane == 0) {
    float ss = 0.f;
    for (int k = 0; k < tpr; ++k) ss += lpart[lid + k];
    lrow[row_in_wg] = ss;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const float rstd = rsqrt(lrow[row_in_wg] / (float)n + eps);

  if (active) {
    HPO_VT out;
    HPO_VT vw;
    if (w) vw = hpo_load(w, lane);
#pragma unroll
    for (int e = 0; e < HPO_VEC; ++e) {
      float v = HPO_GET(vx, e) * rstd;
      if (w) v *= HPO_GET(vw, e);
      HPO_SET(out, e, v);
    }
    hpo_store(y, j, out);
  }
}

__kernel void hpo_rms_cached(__global const hpo_scalar* x, __global hpo_scalar* y,
                             __global const hpo_scalar* w, long n, long n_vec, float eps) {
  __local float red1[HPO_THREADS];

  const uint lid = get_local_id(0);
  const uint lsize = get_local_size(0);
  const long row = (long)get_group_id(0);
  __global const hpo_scalar* xr = x + (size_t)row * n;
  __global hpo_scalar* yr = y + (size_t)row * n;

  HPO_VT cache[HPO_VPT];
  float sumsq = 0.f;
#pragma unroll
  for (int k = 0; k < HPO_VPT; ++k) {
    const size_t j = lid + (size_t)k * lsize;
    if (j < (size_t)n_vec) {
      cache[k] = hpo_load(xr, j);
#pragma unroll
      for (int e = 0; e < HPO_VEC; ++e) {
        float v = HPO_GET(cache[k], e);
        sumsq += v * v;
      }
    }
  }
  hpo_wg_reduce1(&sumsq, red1, lid, lsize);

  const float rstd = rsqrt(sumsq / (float)n + eps);

#pragma unroll
  for (int k = 0; k < HPO_VPT; ++k) {
    const size_t j = lid + (size_t)k * lsize;
    if (j < (size_t)n_vec) {
      HPO_VT vw;
      if (w) vw = hpo_load(w, j);
      HPO_VT out;
#pragma unroll
      for (int e = 0; e < HPO_VEC; ++e) {
        float v = HPO_GET(cache[k], e) * rstd;
        if (w) v *= HPO_GET(vw, e);
        HPO_SET(out, e, v);
      }
      hpo_store(yr, j, out);
    }
  }
}

__kernel void hpo_rms_twopass(__global const hpo_scalar* x, __global hpo_scalar* y,
                              __global const hpo_scalar* w, long n, long n_vec, float eps) {
  __local float red1[HPO_THREADS];

  const uint lid = get_local_id(0);
  const uint lsize = get_local_size(0);
  const long row = (long)get_group_id(0);
  __global const hpo_scalar* xr = x + (size_t)row * n;
  __global hpo_scalar* yr = y + (size_t)row * n;

  float sumsq = 0.f;
  for (size_t j = lid; j < (size_t)n_vec; j += lsize) {
    HPO_VT vx = hpo_load(xr, j);
#pragma unroll
    for (int e = 0; e < HPO_VEC; ++e) {
      float v = HPO_GET(vx, e);
      sumsq += v * v;
    }
  }
  hpo_wg_reduce1(&sumsq, red1, lid, lsize);
  const float rstd = rsqrt(sumsq / (float)n + eps);

  for (size_t j = lid; j < (size_t)n_vec; j += lsize) {
    HPO_VT vx = hpo_load(xr, j);
    HPO_VT vw;
    if (w) vw = hpo_load(w, j);
    HPO_VT out;
#pragma unroll
    for (int e = 0; e < HPO_VEC; ++e) {
      float v = HPO_GET(vx, e) * rstd;
      if (w) v *= HPO_GET(vw, e);
      HPO_SET(out, e, v);
    }
    hpo_store(yr, j, out);
  }
}
