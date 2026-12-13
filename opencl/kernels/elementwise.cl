// Element-wise kernels: c = a op b, y = silu(x).
// Vector widths come from -DHPO_VEC; elementwise arithmetic on float vectors
// is component-wise in OpenCL C, so no per-lane loop is needed.

__kernel void hpo_add(__global const hpo_scalar* a, __global const hpo_scalar* b,
                      __global hpo_scalar* c, long n_vec) {
  size_t i = get_global_id(0);
  if (i >= (size_t)n_vec) return;
  hpo_store(c, i, hpo_load(a, i) + hpo_load(b, i));
}

__kernel void hpo_mul(__global const hpo_scalar* a, __global const hpo_scalar* b,
                      __global hpo_scalar* c, long n_vec) {
  size_t i = get_global_id(0);
  if (i >= (size_t)n_vec) return;
  hpo_store(c, i, hpo_load(a, i) * hpo_load(b, i));
}

__kernel void hpo_silu(__global const hpo_scalar* x, __global hpo_scalar* y, long n_vec) {
  size_t i = get_global_id(0);
  if (i >= (size_t)n_vec) return;
  HPO_VT v = hpo_load(x, i);
  hpo_store(y, i, v / (1.0f + exp(-v)));
}
