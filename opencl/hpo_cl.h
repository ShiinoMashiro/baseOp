// C ABI for the OpenCL backend. Kept free of torch/pybind so the Python
// front-end can call it through ctypes and the library can be reused by any
// other host language.
#ifndef HPO_CL_H
#define HPO_CL_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hpo_cl_ctx hpo_cl_ctx;

// Device / queue lifecycle. hpo_cl_create never returns NULL: inspect
// hpo_cl_last_error() / hpo_cl_device_name() to see whether a device was
// found (an empty device name means no usable platform/device).
hpo_cl_ctx* hpo_cl_create(void);
void hpo_cl_destroy(hpo_cl_ctx* ctx);
const char* hpo_cl_device_name(hpo_cl_ctx* ctx);
const char* hpo_cl_last_error(hpo_cl_ctx* ctx);
// CL_DEVICE_TYPE_GPU (4), CL_DEVICE_TYPE_CPU (2), 0 if no device.
int hpo_cl_device_type(hpo_cl_ctx* ctx);

// Device buffers.
void* hpo_cl_malloc(hpo_cl_ctx* ctx, size_t bytes);
void hpo_cl_free_mem(hpo_cl_ctx* ctx, void* mem);
int hpo_cl_write(hpo_cl_ctx* ctx, void* mem, const void* host, size_t bytes);
int hpo_cl_read(hpo_cl_ctx* ctx, void* mem, void* host, size_t bytes);

enum { HPO_CL_F32 = 0, HPO_CL_F16 = 1, HPO_CL_BF16 = 2 };

// Ops. All sizes are element counts, tensors are contiguous and have the same
// dtype. weight/bias may be NULL. Launches are async; call hpo_cl_finish().
int hpo_cl_add(hpo_cl_ctx* ctx, int dtype, void* a, void* b, void* c, long long n);
int hpo_cl_mul(hpo_cl_ctx* ctx, int dtype, void* a, void* b, void* c, long long n);
int hpo_cl_silu(hpo_cl_ctx* ctx, int dtype, void* x, void* y, long long n);
int hpo_cl_layernorm(hpo_cl_ctx* ctx, int dtype, void* x, void* y, void* w, void* b,
                     long long m, long long n, float eps);
int hpo_cl_rmsnorm(hpo_cl_ctx* ctx, int dtype, void* x, void* y, void* w, long long m,
                   long long n, float eps);
int hpo_cl_softmax(hpo_cl_ctx* ctx, int dtype, void* x, void* y, long long m, long long n);

int hpo_cl_finish(hpo_cl_ctx* ctx);

// Kernel duration (microseconds) of the most recent op launch, via OpenCL
// event profiling. Calls clFinish internally. Returns -1 if unavailable.
double hpo_cl_last_kernel_us(hpo_cl_ctx* ctx);

// Writes 16 MiB to a scratch buffer outside of any profiled event; used by the
// benchmark to evict the L2 cache between iterations.
int hpo_cl_bench_flush(hpo_cl_ctx* ctx);

#ifdef __cplusplus
}
#endif

#endif  // HPO_CL_H
