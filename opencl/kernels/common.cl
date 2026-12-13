// Shared helpers for the hpo OpenCL kernels.
//
// Every program is built from this file + one op file with these defines:
//   HPO_DTYPE : 0 = fp32, 1 = fp16, 2 = bf16
//   HPO_VEC   : 4 (fp32) / 8 (fp16, bf16) for the 128-bit path, 1 = scalar
//   HPO_THREADS : workgroup size (power of two, matches the local size)
//   HPO_VPT   : vectors cached per thread in the register-cached kernels
//
// fp16/bf16 are stored as ushort and converted manually, so the kernels do not
// depend on cl_khr_fp16 and behave identically on every OpenCL 1.2+ device.

#ifndef HPO_DTYPE
#error "HPO_DTYPE must be defined by the host"
#endif

#if HPO_DTYPE == 0
typedef float hpo_scalar;
#else
typedef ushort hpo_scalar;
#endif

#if HPO_VEC == 8
#define HPO_VT float8
#elif HPO_VEC == 4
#define HPO_VT float4
#else
#define HPO_VT float
#endif

#if HPO_VEC == 1
#define HPO_GET(v, e) (v)
#define HPO_SET(v, e, val) ((v) = (val))
#else
#define HPO_GET(v, e) ((v)[e])
#define HPO_SET(v, e, val) ((v)[e] = (val))
#endif

#ifndef FLT_MAX
#define FLT_MAX 3.402823466e+38f
#endif

// ---------------------------------------------------------------------------
// float <-> fp16 (round to nearest even, subnormals included)
// ---------------------------------------------------------------------------
inline float hpo_half_to_float(ushort h) {
  uint sign = (uint)(h & 0x8000u) << 16;
  uint exp = (h >> 10) & 0x1fu;
  uint mant = h & 0x3ffu;
  if (exp == 0x1fu) {
    return as_float(sign | 0x7f800000u | (mant << 13));  // inf / nan
  }
  if (exp == 0u) {
    if (mant == 0u) return as_float(sign);
    int e = -14;
    while ((mant & 0x400u) == 0u) {
      mant <<= 1;
      --e;
    }
    mant &= 0x3ffu;
    return as_float(sign | ((uint)(e + 127) << 23) | (mant << 13));
  }
  return as_float(sign | ((exp - 15u + 127u) << 23) | (mant << 13));
}

inline ushort hpo_float_to_half(float f) {
  uint x = as_uint(f);
  uint sign = (x >> 16) & 0x8000u;
  uint absx = x & 0x7fffffffu;
  if (absx >= 0x7f800000u) {
    if (absx > 0x7f800000u) return (ushort)(sign | 0x7e00u);  // quiet nan
    return (ushort)(sign | 0x7c00u);                          // inf
  }
  int exp = (int)((absx >> 23) & 0xffu) - 127;
  uint mant = absx & 0x7fffffu;
  if (exp > 15) return (ushort)(sign | 0x7c00u);
  if (exp >= -14) {
    uint h = sign | ((uint)(exp + 15) << 10) | (mant >> 13);
    uint rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h += 1u;
    return (ushort)h;
  }
  if (exp < -25) return (ushort)sign;
  uint full = mant | 0x800000u;
  int shift = -exp - 1;
  uint m = full >> shift;
  uint rem = full - (m << shift);
  uint halfway = 1u << (shift - 1);
  if (rem > halfway || (rem == halfway && (m & 1u))) m += 1u;
  return (ushort)(sign | m);
}

// ---------------------------------------------------------------------------
// float <-> bf16 (truncate the low 16 mantissa bits with RNE)
// ---------------------------------------------------------------------------
inline float hpo_bf16_to_float(ushort h) { return as_float((uint)h << 16); }

inline ushort hpo_float_to_bf16(float f) {
  uint x = as_uint(f);
  if ((x & 0x7fffffffu) > 0x7f800000u) return (ushort)((x >> 16) | 0x40u);
  uint lsb = (x >> 16) & 1u;
  x += 0x7fffu + lsb;
  return (ushort)(x >> 16);
}

// ---------------------------------------------------------------------------
// scalar conversions
// ---------------------------------------------------------------------------
#if HPO_DTYPE == 0
inline float hpo_to_float(float x) { return x; }
inline float hpo_from_float(float x) { return x; }
#elif HPO_DTYPE == 1
inline float hpo_to_float(ushort x) { return hpo_half_to_float(x); }
inline ushort hpo_from_float(float x) { return hpo_float_to_half(x); }
#else
inline float hpo_to_float(ushort x) { return hpo_bf16_to_float(x); }
inline ushort hpo_from_float(float x) { return hpo_float_to_bf16(x); }
#endif

// ---------------------------------------------------------------------------
// 128-bit vector load / store (j = vector index inside the row)
// ---------------------------------------------------------------------------
#if HPO_VEC == 4
inline float4 hpo_load(const __global hpo_scalar* p, size_t j) {
  return vload4(j, (const __global float*)p);
}
inline void hpo_store(__global hpo_scalar* p, size_t j, float4 v) {
  vstore4(v, j, (__global float*)p);
}
#elif HPO_VEC == 8
inline float8 hpo_load(const __global hpo_scalar* p, size_t j) {
  ushort8 raw = vload8(j, (const __global ushort*)p);
  float8 r;
#pragma unroll
  for (int k = 0; k < 8; ++k) r[k] = hpo_to_float(raw[k]);
  return r;
}
inline void hpo_store(__global hpo_scalar* p, size_t j, float8 v) {
  ushort8 raw;
#pragma unroll
  for (int k = 0; k < 8; ++k) raw[k] = hpo_from_float(v[k]);
  vstore8(raw, j, (__global ushort*)p);
}
#else
inline float hpo_load(const __global hpo_scalar* p, size_t j) {
  return hpo_to_float(p[j]);
}
inline void hpo_store(__global hpo_scalar* p, size_t j, float v) {
  p[j] = hpo_from_float(v);
}
#endif

// ---------------------------------------------------------------------------
// workgroup reductions (all work-items must call them)
// ---------------------------------------------------------------------------
inline void hpo_wg_reduce2(float* a, float* b, __local float* s1, __local float* s2,
                           uint lid, uint nthreads) {
  barrier(CLK_LOCAL_MEM_FENCE);
  s1[lid] = *a;
  s2[lid] = *b;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint stride = nthreads >> 1; stride > 0; stride >>= 1) {
    if (lid < stride) {
      s1[lid] += s1[lid + stride];
      s2[lid] += s2[lid + stride];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  *a = s1[0];
  *b = s2[0];
}

inline void hpo_wg_reduce1(float* a, __local float* s1, uint lid, uint nthreads) {
  barrier(CLK_LOCAL_MEM_FENCE);
  s1[lid] = *a;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint stride = nthreads >> 1; stride > 0; stride >>= 1) {
    if (lid < stride) s1[lid] += s1[lid + stride];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  *a = s1[0];
}

inline void hpo_wg_reduce_max(float* a, __local float* s1, uint lid, uint nthreads) {
  barrier(CLK_LOCAL_MEM_FENCE);
  s1[lid] = *a;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint stride = nthreads >> 1; stride > 0; stride >>= 1) {
    if (lid < stride) s1[lid] = fmax(s1[lid], s1[lid + stride]);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  *a = s1[0];
}
