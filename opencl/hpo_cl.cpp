// OpenCL host layer: device/queue management, program & kernel cache, and the
// same shape-driven dispatch policy as the CUDA implementation.
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include "hpo_cl.h"
#include "kernels_embedded.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

struct hpo_cl_ctx {
  cl_platform_id platform = nullptr;
  cl_device_id device = nullptr;
  cl_context context = nullptr;
  cl_command_queue queue = nullptr;
  cl_device_type device_type = 0;
  cl_uint compute_units = 1;
  size_t max_wg = 256;
  std::string name;
  std::string error;

  std::unordered_map<std::string, cl_program> programs;
  std::unordered_map<std::string, cl_kernel> kernels;

  cl_event last_event = nullptr;
  cl_mem flush_buf = nullptr;
  size_t flush_bytes = 16u * 1024u * 1024u;
};

namespace {

struct Arg {
  enum Kind { MEM, INT, LONG, FLOAT } kind;
  cl_mem mem;
  cl_int i;
  cl_long l;
  cl_float f;
};

Arg mem_arg(void* p) { return Arg{Arg::MEM, (cl_mem)p, 0, 0, 0.f}; }
Arg int_arg(int v) { return Arg{Arg::INT, nullptr, v, 0, 0.f}; }
Arg long_arg(long long v) { return Arg{Arg::LONG, nullptr, 0, (cl_long)v, 0.f}; }
Arg float_arg(float v) { return Arg{Arg::FLOAT, nullptr, 0, 0, v}; }

int fail(hpo_cl_ctx* c, const std::string& msg) {
  c->error = msg;
  return -1;
}

int fail_cl(hpo_cl_ctx* c, const char* what, cl_int err) {
  char buf[256];
  std::snprintf(buf, sizeof buf, "%s failed (OpenCL error %d)", what, (int)err);
  return fail(c, buf);
}

bool is_pow2(long long v) { return v > 0 && (v & (v - 1)) == 0; }

int vec_width(int dtype) { return dtype == HPO_CL_F32 ? 4 : 8; }

size_t round_up(size_t v, size_t m) { return ((v + m - 1) / m) * m; }

int scalar_threads(long long n, size_t max_wg) {
  int t = 32;
  while ((long long)t < n && t < 1024) t <<= 1;
  while ((size_t)t > max_wg && t > 32) t >>= 1;
  return t;
}

std::string make_opts(int dtype, int vec, int threads, int vpt) {
  char buf[160];
  std::snprintf(buf, sizeof buf, "-DHPO_DTYPE=%d -DHPO_VEC=%d -DHPO_THREADS=%d -DHPO_VPT=%d",
                dtype, vec, threads, vpt);
  return std::string(buf);
}

cl_program get_program(hpo_cl_ctx* c, const char* body, const char* body_name,
                       const std::string& opts) {
  const std::string key = std::string(body_name) + "|" + opts;
  auto it = c->programs.find(key);
  if (it != c->programs.end()) return it->second;

  const std::string src = std::string(kCommon) + "\n" + body;
  const char* src_ptr = src.c_str();
  size_t src_len = src.size();
  cl_int err = CL_SUCCESS;
  cl_program prog = clCreateProgramWithSource(c->context, 1, &src_ptr, &src_len, &err);
  if (err != CL_SUCCESS || prog == nullptr) {
    fail_cl(c, "clCreateProgramWithSource", err);
    return nullptr;
  }
  err = clBuildProgram(prog, 1, &c->device, opts.c_str(), nullptr, nullptr);
  if (err != CL_SUCCESS) {
    size_t log_len = 0;
    clGetProgramBuildInfo(prog, c->device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_len);
    std::string log(log_len > 1 ? log_len - 1 : 0, '\0');
    if (log_len > 1) {
      clGetProgramBuildInfo(prog, c->device, CL_PROGRAM_BUILD_LOG, log_len, &log[0], nullptr);
    }
    fail(c, std::string("OpenCL build failed for ") + body_name + " [" + opts + "]:\n" + log);
    clReleaseProgram(prog);
    return nullptr;
  }
  c->programs.emplace(key, prog);
  return prog;
}

cl_kernel get_kernel(hpo_cl_ctx* c, const char* body, const char* body_name,
                     const char* kernel_name, const std::string& opts) {
  const std::string key = std::string(body_name) + "|" + opts + "|" + kernel_name;
  auto it = c->kernels.find(key);
  if (it != c->kernels.end()) return it->second;

  cl_program prog = get_program(c, body, body_name, opts);
  if (!prog) return nullptr;
  cl_int err = CL_SUCCESS;
  cl_kernel k = clCreateKernel(prog, kernel_name, &err);
  if (err != CL_SUCCESS || k == nullptr) {
    fail_cl(c, "clCreateKernel", err);
    return nullptr;
  }
  c->kernels.emplace(key, k);
  return k;
}

int launch(hpo_cl_ctx* c, cl_kernel kernel, const std::vector<Arg>& args, size_t global,
           size_t local) {
  if (kernel == nullptr) return fail(c, "null kernel");
  if (local == 0 || global % local != 0) {
    return fail(c, "invalid NDRange configuration");
  }
  for (size_t i = 0; i < args.size(); ++i) {
    cl_int err = CL_SUCCESS;
    const Arg& a = args[i];
    switch (a.kind) {
      case Arg::MEM:
        err = clSetKernelArg(kernel, (cl_uint)i, sizeof(cl_mem), &a.mem);
        break;
      case Arg::INT:
        err = clSetKernelArg(kernel, (cl_uint)i, sizeof(cl_int), &a.i);
        break;
      case Arg::LONG:
        err = clSetKernelArg(kernel, (cl_uint)i, sizeof(cl_long), &a.l);
        break;
      case Arg::FLOAT:
        err = clSetKernelArg(kernel, (cl_uint)i, sizeof(cl_float), &a.f);
        break;
    }
    if (err != CL_SUCCESS) return fail_cl(c, "clSetKernelArg", err);
  }

  cl_event ev = nullptr;
  cl_int err = clEnqueueNDRangeKernel(c->queue, kernel, 1, nullptr, &global, &local, 0, nullptr,
                                      &ev);
  if (err != CL_SUCCESS) return fail_cl(c, "clEnqueueNDRangeKernel", err);
  if (c->last_event) clReleaseEvent(c->last_event);
  c->last_event = ev;
  return 0;
}

// ---------- element-wise ----------
int eltwise_binary(hpo_cl_ctx* c, int dtype, void* a, void* b, void* out, long long n,
                   bool mul) {
  if (n <= 0) return 0;
  if (!a || !b || !out) return fail(c, "null buffer");
  const int V = vec_width(dtype);
  const bool vec_ok = (n % V == 0);
  const int vec = vec_ok ? V : 1;
  const long long n_vec = vec_ok ? n / V : n;
  const size_t local = std::min<size_t>(256, c->max_wg);
  const size_t global = round_up((size_t)n_vec, local);
  const std::string opts = make_opts(dtype, vec, (int)local, 1);
  cl_kernel k = get_kernel(c, kElementwise, "elementwise", mul ? "hpo_mul" : "hpo_add", opts);
  return launch(c, k, {mem_arg(a), mem_arg(b), mem_arg(out), long_arg(n_vec)}, global, local);
}

int eltwise_silu(hpo_cl_ctx* c, int dtype, void* x, void* y, long long n) {
  if (n <= 0) return 0;
  if (!x || !y) return fail(c, "null buffer");
  const int V = vec_width(dtype);
  const bool vec_ok = (n % V == 0);
  const int vec = vec_ok ? V : 1;
  const long long n_vec = vec_ok ? n / V : n;
  const size_t local = std::min<size_t>(256, c->max_wg);
  const size_t global = round_up((size_t)n_vec, local);
  const std::string opts = make_opts(dtype, vec, (int)local, 1);
  cl_kernel k = get_kernel(c, kElementwise, "elementwise", "hpo_silu", opts);
  return launch(c, k, {mem_arg(x), mem_arg(y), long_arg(n_vec)}, global, local);
}

// ---------- row-wise normalization ----------
bool pick_threads_vpt(long long n_vec, bool prefer_large, size_t max_wg, int* threads,
                      int* vpt) {
  static const int cand[6] = {32, 64, 128, 256, 512, 1024};
  for (int i = 0; i < 6; ++i) {
    const int t = prefer_large ? cand[5 - i] : cand[i];
    if ((size_t)t > max_wg) continue;
    const long long v = (n_vec + t - 1) / t;
    if (v <= 4) {
      *threads = t;
      int vp = 1;
      while (vp < v) vp <<= 1;
      *vpt = vp;
      return true;
    }
  }
  return false;
}

int norm_common(hpo_cl_ctx* c, int dtype, void* x, void* y, void* w, void* b, long long m,
                long long n, float eps, bool rms) {
  if (m <= 0 || n <= 0) return 0;
  if (!x || !y) return fail(c, "null buffer");
  const char* body = rms ? kRmsnorm : kLayernorm;
  const char* body_name = rms ? "rmsnorm" : "layernorm";
  const char* k_seg = rms ? "hpo_rms_segmented" : "hpo_ln_segmented";
  const char* k_cached = rms ? "hpo_rms_cached" : "hpo_ln_cached";
  const char* k_twopass = rms ? "hpo_rms_twopass" : "hpo_ln_twopass";

  const int V = vec_width(dtype);
  const bool vec_ok = (n % V == 0);

  if (vec_ok) {
    const long long n_vec = n / V;

    // Strategy 1: tiny rows -> many rows per workgroup.
    if (n_vec <= 32 && is_pow2(n_vec)) {
      size_t local = std::min<size_t>(256, c->max_wg);
      if (local % (size_t)n_vec == 0 && local >= (size_t)n_vec) {
        const long long rows_per_wg = (long long)(local / (size_t)n_vec);
        const size_t global =
            (size_t)((m + rows_per_wg - 1) / rows_per_wg) * local;
        const std::string opts = make_opts(dtype, V, (int)local, 1);
        cl_kernel k = get_kernel(c, body, body_name, k_seg, opts);
        if (rms) {
          return launch(c, k, {mem_arg(x), mem_arg(y), mem_arg(w), long_arg(m), long_arg(n),
                               long_arg(n_vec), float_arg(eps), int_arg((int)n_vec)},
                        global, local);
        }
        return launch(c, k, {mem_arg(x), mem_arg(y), mem_arg(w), mem_arg(b), long_arg(m),
                             long_arg(n), long_arg(n_vec), float_arg(eps),
                             int_arg((int)n_vec)},
                      global, local);
      }
    }

    // Strategy 2: register-cached, one workgroup per row.
    int threads = 0, vpt = 0;
    const bool few_rows = m < 2 * (long long)c->compute_units;
    if (pick_threads_vpt(n_vec, few_rows, c->max_wg, &threads, &vpt)) {
      const std::string opts = make_opts(dtype, V, threads, vpt);
      cl_kernel k = get_kernel(c, body, body_name, k_cached, opts);
      const size_t global = (size_t)m * (size_t)threads;
      if (rms) {
        return launch(c, k, {mem_arg(x), mem_arg(y), mem_arg(w), long_arg(n), long_arg(n_vec),
                             float_arg(eps)},
                      global, (size_t)threads);
      }
      return launch(c, k, {mem_arg(x), mem_arg(y), mem_arg(w), mem_arg(b), long_arg(n),
                           long_arg(n_vec), float_arg(eps)},
                    global, (size_t)threads);
    }
  }

  // Strategy 3: two-pass (also the scalar fallback for odd / unaligned shapes).
  const int vec = vec_ok ? V : 1;
  const long long n_vec = vec_ok ? n / V : n;
  const int threads = std::min<int>(vec_ok ? 512 : scalar_threads(n, c->max_wg), (int)c->max_wg);
  const std::string opts = make_opts(dtype, vec, threads, 1);
  cl_kernel k = get_kernel(c, body, body_name, k_twopass, opts);
  const size_t global = (size_t)m * (size_t)threads;
  if (rms) {
    return launch(c, k, {mem_arg(x), mem_arg(y), mem_arg(w), long_arg(n), long_arg(n_vec),
                         float_arg(eps)},
                  global, (size_t)threads);
  }
  return launch(c, k, {mem_arg(x), mem_arg(y), mem_arg(w), mem_arg(b), long_arg(n),
                       long_arg(n_vec), float_arg(eps)},
                global, (size_t)threads);
}

// ---------- softmax ----------
int softmax_impl(hpo_cl_ctx* c, int dtype, void* x, void* y, long long m, long long n) {
  if (m <= 0 || n <= 0) return 0;
  if (!x || !y) return fail(c, "null buffer");
  const int V = vec_width(dtype);
  const bool vec_ok = (n % V == 0);

  if (vec_ok) {
    const long long n_vec = n / V;
    int threads = 0, vpt = 0;
    const bool few_rows = m < 2 * (long long)c->compute_units;
    if (pick_threads_vpt(n_vec, few_rows, c->max_wg, &threads, &vpt)) {
      const std::string opts = make_opts(dtype, V, threads, vpt);
      cl_kernel k = get_kernel(c, kSoftmax, "softmax", "hpo_sm_cached", opts);
      return launch(c, k, {mem_arg(x), mem_arg(y), long_arg(n), long_arg(n_vec)},
                    (size_t)m * (size_t)threads, (size_t)threads);
    }
  }

  const int vec = vec_ok ? V : 1;
  const long long n_vec = vec_ok ? n / V : n;
  const int threads = std::min<int>(vec_ok ? 512 : scalar_threads(n, c->max_wg), (int)c->max_wg);
  const std::string opts = make_opts(dtype, vec, threads, 1);
  cl_kernel k = get_kernel(c, kSoftmax, "softmax", "hpo_sm_twopass", opts);
  return launch(c, k, {mem_arg(x), mem_arg(y), long_arg(n), long_arg(n_vec)},
                (size_t)m * (size_t)threads, (size_t)threads);
}

}  // namespace

// ---------------------------------------------------------------------------
// public C API
// ---------------------------------------------------------------------------
extern "C" {

hpo_cl_ctx* hpo_cl_create(void) {
  hpo_cl_ctx* c = new hpo_cl_ctx();

  cl_uint num_platforms = 0;
  if (clGetPlatformIDs(0, nullptr, &num_platforms) != CL_SUCCESS || num_platforms == 0) {
    c->error = "no OpenCL platform found (is an ICD installed?)";
    return c;
  }
  std::vector<cl_platform_id> platforms(num_platforms);
  clGetPlatformIDs(num_platforms, platforms.data(), nullptr);

  struct Candidate {
    cl_platform_id platform;
    cl_device_id device;
    cl_device_type type;
  };
  std::vector<Candidate> candidates;
  for (cl_platform_id p : platforms) {
    cl_uint nd = 0;
    if (clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, 0, nullptr, &nd) != CL_SUCCESS || nd == 0) {
      continue;
    }
    std::vector<cl_device_id> devs(nd);
    clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, nd, devs.data(), nullptr);
    for (cl_device_id d : devs) {
      cl_device_type t = 0;
      clGetDeviceInfo(d, CL_DEVICE_TYPE, sizeof(t), &t, nullptr);
      candidates.push_back(Candidate{p, d, t});
    }
  }
  if (candidates.empty()) {
    c->error = "no OpenCL device found";
    return c;
  }

  int chosen = -1;
  if (const char* env = std::getenv("HPO_CL_PLATFORM")) {
    const int want = std::atoi(env);
    if (want >= 0 && want < (int)platforms.size()) {
      for (size_t i = 0; i < candidates.size(); ++i) {
        if (platforms[want] == candidates[i].platform) chosen = (int)i;
      }
    }
  }
  if (const char* env = std::getenv("HPO_CL_DEVICE")) {
    const int want = std::atoi(env);
    if (want >= 0) {
      int seen = 0;
      for (size_t i = 0; i < candidates.size(); ++i) {
        if (seen++ == want) chosen = (int)i;
      }
    }
  }
  if (chosen < 0) {
    for (size_t i = 0; i < candidates.size(); ++i) {
      if (candidates[i].type & CL_DEVICE_TYPE_GPU) {
        chosen = (int)i;
        break;
      }
    }
  }
  if (chosen < 0) {
    for (size_t i = 0; i < candidates.size(); ++i) {
      if (candidates[i].type & CL_DEVICE_TYPE_CPU) {
        chosen = (int)i;
        break;
      }
    }
  }
  if (chosen < 0) chosen = 0;

  c->platform = candidates[chosen].platform;
  c->device = candidates[chosen].device;
  c->device_type = candidates[chosen].type;

  cl_int err = CL_SUCCESS;
  cl_context_properties props[] = {CL_CONTEXT_PLATFORM, (cl_context_properties)c->platform, 0};
  c->context = clCreateContext(props, 1, &c->device, nullptr, nullptr, &err);
  if (err != CL_SUCCESS) {
    fail_cl(c, "clCreateContext", err);
    return c;
  }
  c->queue = clCreateCommandQueue(c->context, c->device, CL_QUEUE_PROFILING_ENABLE, &err);
  if (err != CL_SUCCESS) {
    fail_cl(c, "clCreateCommandQueue", err);
    return c;
  }

  char dev_name[256] = {0};
  clGetDeviceInfo(c->device, CL_DEVICE_NAME, sizeof(dev_name), dev_name, nullptr);
  c->name = dev_name;

  size_t max_wg = 256;
  clGetDeviceInfo(c->device, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(max_wg), &max_wg, nullptr);
  size_t max_wi[3] = {256, 256, 256};
  clGetDeviceInfo(c->device, CL_DEVICE_MAX_WORK_ITEM_SIZES, sizeof(max_wi), max_wi, nullptr);
  size_t cap = std::min(max_wg, max_wi[0]);
  int pow2 = 1;
  while ((size_t)(pow2 << 1) <= cap && pow2 < 1024) pow2 <<= 1;
  c->max_wg = (size_t)pow2;

  cl_uint cus = 1;
  clGetDeviceInfo(c->device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cus), &cus, nullptr);
  c->compute_units = cus > 0 ? cus : 1;

  return c;
}

void hpo_cl_destroy(hpo_cl_ctx* c) {
  if (!c) return;
  if (c->last_event) clReleaseEvent(c->last_event);
  for (auto& kv : c->kernels) clReleaseKernel(kv.second);
  for (auto& kv : c->programs) clReleaseProgram(kv.second);
  if (c->flush_buf) clReleaseMemObject(c->flush_buf);
  if (c->queue) clReleaseCommandQueue(c->queue);
  if (c->context) clReleaseContext(c->context);
  delete c;
}

const char* hpo_cl_device_name(hpo_cl_ctx* c) { return c ? c->name.c_str() : ""; }
const char* hpo_cl_last_error(hpo_cl_ctx* c) { return c ? c->error.c_str() : "no context"; }
int hpo_cl_device_type(hpo_cl_ctx* c) { return c ? (int)c->device_type : 0; }

void* hpo_cl_malloc(hpo_cl_ctx* c, size_t bytes) {
  if (!c || !c->context || bytes == 0) return nullptr;
  cl_int err = CL_SUCCESS;
  cl_mem m = clCreateBuffer(c->context, CL_MEM_READ_WRITE, bytes, nullptr, &err);
  if (err != CL_SUCCESS) {
    fail_cl(c, "clCreateBuffer", err);
    return nullptr;
  }
  return (void*)m;
}

void hpo_cl_free_mem(hpo_cl_ctx* c, void* mem) {
  if (mem) clReleaseMemObject((cl_mem)mem);
  (void)c;
}

int hpo_cl_write(hpo_cl_ctx* c, void* mem, const void* host, size_t bytes) {
  if (!c || !mem || !host) return fail(c, "null buffer");
  cl_int err = clEnqueueWriteBuffer(c->queue, (cl_mem)mem, CL_TRUE, 0, bytes, host, 0, nullptr,
                                    nullptr);
  return err == CL_SUCCESS ? 0 : fail_cl(c, "clEnqueueWriteBuffer", err);
}

int hpo_cl_read(hpo_cl_ctx* c, void* mem, void* host, size_t bytes) {
  if (!c || !mem || !host) return fail(c, "null buffer");
  cl_int err = clEnqueueReadBuffer(c->queue, (cl_mem)mem, CL_TRUE, 0, bytes, host, 0, nullptr,
                                   nullptr);
  return err == CL_SUCCESS ? 0 : fail_cl(c, "clEnqueueReadBuffer", err);
}

int hpo_cl_add(hpo_cl_ctx* c, int dtype, void* a, void* b, void* out, long long n) {
  return eltwise_binary(c, dtype, a, b, out, n, false);
}
int hpo_cl_mul(hpo_cl_ctx* c, int dtype, void* a, void* b, void* out, long long n) {
  return eltwise_binary(c, dtype, a, b, out, n, true);
}
int hpo_cl_silu(hpo_cl_ctx* c, int dtype, void* x, void* y, long long n) {
  return eltwise_silu(c, dtype, x, y, n);
}
int hpo_cl_layernorm(hpo_cl_ctx* c, int dtype, void* x, void* y, void* w, void* b, long long m,
                     long long n, float eps) {
  return norm_common(c, dtype, x, y, w, b, m, n, eps, false);
}
int hpo_cl_rmsnorm(hpo_cl_ctx* c, int dtype, void* x, void* y, void* w, long long m, long long n,
                   float eps) {
  return norm_common(c, dtype, x, y, w, nullptr, m, n, eps, true);
}
int hpo_cl_softmax(hpo_cl_ctx* c, int dtype, void* x, void* y, long long m, long long n) {
  return softmax_impl(c, dtype, x, y, m, n);
}

int hpo_cl_finish(hpo_cl_ctx* c) {
  if (!c || !c->queue) return fail(c, "no context");
  cl_int err = clFinish(c->queue);
  return err == CL_SUCCESS ? 0 : fail_cl(c, "clFinish", err);
}

double hpo_cl_last_kernel_us(hpo_cl_ctx* c) {
  if (!c || !c->last_event) return -1.0;
  cl_int err = clFinish(c->queue);
  if (err != CL_SUCCESS) {
    fail_cl(c, "clFinish", err);
    return -1.0;
  }
  cl_ulong t0 = 0, t1 = 0;
  clGetEventProfilingInfo(c->last_event, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, nullptr);
  clGetEventProfilingInfo(c->last_event, CL_PROFILING_COMMAND_END, sizeof(t1), &t1, nullptr);
  clReleaseEvent(c->last_event);
  c->last_event = nullptr;
  if (t1 <= t0) return -1.0;
  return (double)(t1 - t0) / 1000.0;  // ns -> us
}

int hpo_cl_bench_flush(hpo_cl_ctx* c) {
  if (!c || !c->context) return fail(c, "no context");
  if (!c->flush_buf) {
    cl_int err = CL_SUCCESS;
    c->flush_buf = clCreateBuffer(c->context, CL_MEM_READ_WRITE, c->flush_bytes, nullptr, &err);
    if (err != CL_SUCCESS) return fail_cl(c, "clCreateBuffer(flush)", err);
  }
  const cl_uint zero = 0;
  cl_int err = clEnqueueFillBuffer(c->queue, c->flush_buf, &zero, sizeof(zero), 0,
                                   c->flush_bytes, 0, nullptr, nullptr);
  return err == CL_SUCCESS ? 0 : fail_cl(c, "clEnqueueFillBuffer", err);
}

}  // extern "C"
