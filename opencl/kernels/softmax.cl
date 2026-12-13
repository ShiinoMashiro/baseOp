// Row-wise softmax (numerically stable: subtract the row max).
//   * hpo_sm_cached  : whole row cached in private memory, x read once.
//   * hpo_sm_twopass : three passes over global memory for very long rows.

__kernel void hpo_sm_cached(__global const hpo_scalar* x, __global hpo_scalar* y, long n,
                            long n_vec) {
  __local float red1[HPO_THREADS];

  const uint lid = get_local_id(0);
  const uint lsize = get_local_size(0);
  const long row = (long)get_group_id(0);
  __global const hpo_scalar* xr = x + (size_t)row * n;
  __global hpo_scalar* yr = y + (size_t)row * n;

  HPO_VT cache[HPO_VPT];
  float mx = -FLT_MAX;
#pragma unroll
  for (int k = 0; k < HPO_VPT; ++k) {
    const size_t j = lid + (size_t)k * lsize;
    if (j < (size_t)n_vec) {
      cache[k] = hpo_load(xr, j);
#pragma unroll
      for (int e = 0; e < HPO_VEC; ++e) mx = fmax(mx, HPO_GET(cache[k], e));
    }
  }
  hpo_wg_reduce_max(&mx, red1, lid, lsize);

  float sum = 0.f;
#pragma unroll
  for (int k = 0; k < HPO_VPT; ++k) {
    const size_t j = lid + (size_t)k * lsize;
    if (j < (size_t)n_vec) {
#pragma unroll
      for (int e = 0; e < HPO_VEC; ++e) sum += exp(HPO_GET(cache[k], e) - mx);
    }
  }
  hpo_wg_reduce1(&sum, red1, lid, lsize);
  const float inv = 1.0f / sum;

#pragma unroll
  for (int k = 0; k < HPO_VPT; ++k) {
    const size_t j = lid + (size_t)k * lsize;
    if (j < (size_t)n_vec) {
      HPO_VT out;
#pragma unroll
      for (int e = 0; e < HPO_VEC; ++e) {
        HPO_SET(out, e, exp(HPO_GET(cache[k], e) - mx) * inv);
      }
      hpo_store(yr, j, out);
    }
  }
}

__kernel void hpo_sm_twopass(__global const hpo_scalar* x, __global hpo_scalar* y, long n,
                             long n_vec) {
  __local float red1[HPO_THREADS];

  const uint lid = get_local_id(0);
  const uint lsize = get_local_size(0);
  const long row = (long)get_group_id(0);
  __global const hpo_scalar* xr = x + (size_t)row * n;
  __global hpo_scalar* yr = y + (size_t)row * n;

  float mx = -FLT_MAX;
  for (size_t j = lid; j < (size_t)n_vec; j += lsize) {
    HPO_VT vx = hpo_load(xr, j);
#pragma unroll
    for (int e = 0; e < HPO_VEC; ++e) mx = fmax(mx, HPO_GET(vx, e));
  }
  hpo_wg_reduce_max(&mx, red1, lid, lsize);

  float sum = 0.f;
  for (size_t j = lid; j < (size_t)n_vec; j += lsize) {
    HPO_VT vx = hpo_load(xr, j);
#pragma unroll
    for (int e = 0; e < HPO_VEC; ++e) sum += exp(HPO_GET(vx, e) - mx);
  }
  hpo_wg_reduce1(&sum, red1, lid, lsize);
  const float inv = 1.0f / sum;

  for (size_t j = lid; j < (size_t)n_vec; j += lsize) {
    HPO_VT vx = hpo_load(xr, j);
    HPO_VT out;
#pragma unroll
    for (int e = 0; e < HPO_VEC; ++e) HPO_SET(out, e, exp(HPO_GET(vx, e) - mx) * inv);
    hpo_store(yr, j, out);
  }
}
