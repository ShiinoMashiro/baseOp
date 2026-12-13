"""Python front-end for the hpo OpenCL backend (ctypes, no pyopencl needed).

The C++ host layer is compiled to `libhpo_cl.so` by `opencl/build.sh`.  Ops take
torch tensors (CPU or CUDA) and return CPU tensors; tensors are copied to the
OpenCL device, so this front-end is meant for functional testing and kernel
benchmarking rather than for integration into a training pipeline.

Device selection: the first GPU is preferred, otherwise the first CPU device.
Override with HPO_CL_PLATFORM / HPO_CL_DEVICE (indices).

On WSL2 the NVIDIA OpenCL ICD has no usable device, so `setup_cpu_runtime.sh`
can install a local Mesa/llvmpipe CPU runtime under ~/.cache/hpo/cl-cpu-runtime
for validation.  On a native Linux/Windows box with the NVIDIA driver the
system ICD exposes the GPU and no runtime shim is needed.
"""

import atexit
import ctypes
import os
import shutil

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_CPU_RUNTIME = os.path.expanduser("~/.cache/hpo/cl-cpu-runtime")
_CPU_CLC_DIR = "/tmp/hpo-clc"  # path baked into the patched Mesa runtime

_DTYPE = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}
_ITEMSIZE = {torch.float32: 4, torch.float16: 2, torch.bfloat16: 2}
_NP_DTYPE = {torch.float32: np.float32, torch.float16: np.float16, torch.bfloat16: np.int16}


# ---------------------------------------------------------------------------
# runtime bootstrap
# ---------------------------------------------------------------------------

def _cpu_runtime_dir():
    env = os.environ.get("HPO_CL_CPU_RUNTIME")
    if env:
        return env if os.path.isdir(env) else None
    return _DEFAULT_CPU_RUNTIME if os.path.isdir(_DEFAULT_CPU_RUNTIME) else None


def _bootstrap_cpu_runtime(runtime):
    """Make the local Mesa/rusticl CPU runtime visible to the ICD loader.

    The setup script patches libRusticlOpenCL to look for its SPIR-V blobs in
    /tmp/hpo-clc (the compiled-in path /usr/lib/clc is read-only here), so we
    keep that directory populated.
    """
    clc_src = os.path.join(runtime, "clc")
    if os.path.isdir(clc_src):
        os.makedirs(_CPU_CLC_DIR, exist_ok=True)
        for name in os.listdir(clc_src):
            src = os.path.join(clc_src, name)
            dst = os.path.join(_CPU_CLC_DIR, name)
            if not os.path.exists(dst) or os.path.getmtime(src) > os.path.getmtime(dst):
                shutil.copy2(src, dst)

    # Preload the private LLVM/SPIR-V libraries so libRusticlOpenCL resolves
    # them even though they are outside the dynamic loader's search path.
    libdir = os.path.join(runtime, "lib")
    for dep in ("libclang-cpp.so.20.1", "libLLVMSPIRVLib.so.20.1"):
        path = os.path.join(libdir, dep)
        if os.path.exists(path):
            try:
                ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass

    vendors = os.path.join(runtime, "vendors")
    if os.path.isdir(vendors):
        os.environ.setdefault("OCL_ICD_VENDORS", vendors)
    os.environ.setdefault("RUSTICL_ENABLE", "llvmpipe")
    os.environ.setdefault("GALLIUM_DRIVER", "llvmpipe")


# ---------------------------------------------------------------------------
# ctypes binding
# ---------------------------------------------------------------------------

class Backend:
    def __init__(self):
        runtime = _cpu_runtime_dir()
        if runtime:
            _bootstrap_cpu_runtime(runtime)

        lib_path = os.path.join(_HERE, "libhpo_cl.so")
        if not os.path.exists(lib_path):
            raise RuntimeError(f"{lib_path} not found; run opencl/build.sh first")
        self.lib = ctypes.CDLL(lib_path)
        self._bind()

        self.ctx = self.lib.hpo_cl_create()
        if not self.ctx:
            raise RuntimeError("hpo_cl_create failed")
        name = self.device_name()
        if not name:
            err = self.error() or "no OpenCL device"
            self.lib.hpo_cl_destroy(self.ctx)
            self.ctx = None
            raise RuntimeError(err)
        atexit.register(self.close)

    def _bind(self):
        c = ctypes
        L = self.lib
        L.hpo_cl_create.restype = c.c_void_p
        L.hpo_cl_destroy.argtypes = [c.c_void_p]
        L.hpo_cl_device_name.argtypes = [c.c_void_p]
        L.hpo_cl_device_name.restype = c.c_char_p
        L.hpo_cl_last_error.argtypes = [c.c_void_p]
        L.hpo_cl_last_error.restype = c.c_char_p
        L.hpo_cl_device_type.argtypes = [c.c_void_p]
        L.hpo_cl_device_type.restype = c.c_int
        L.hpo_cl_malloc.argtypes = [c.c_void_p, c.c_size_t]
        L.hpo_cl_malloc.restype = c.c_void_p
        L.hpo_cl_free_mem.argtypes = [c.c_void_p, c.c_void_p]
        L.hpo_cl_write.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p, c.c_size_t]
        L.hpo_cl_write.restype = c.c_int
        L.hpo_cl_read.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p, c.c_size_t]
        L.hpo_cl_read.restype = c.c_int
        for fn in ("hpo_cl_add", "hpo_cl_mul"):
            getattr(L, fn).argtypes = [c.c_void_p, c.c_int, c.c_void_p, c.c_void_p,
                                       c.c_void_p, c.c_longlong]
            getattr(L, fn).restype = c.c_int
        L.hpo_cl_silu.argtypes = [c.c_void_p, c.c_int, c.c_void_p, c.c_void_p, c.c_longlong]
        L.hpo_cl_silu.restype = c.c_int
        L.hpo_cl_layernorm.argtypes = [c.c_void_p, c.c_int, c.c_void_p, c.c_void_p, c.c_void_p,
                                       c.c_void_p, c.c_longlong, c.c_longlong, c.c_float]
        L.hpo_cl_layernorm.restype = c.c_int
        L.hpo_cl_rmsnorm.argtypes = [c.c_void_p, c.c_int, c.c_void_p, c.c_void_p, c.c_void_p,
                                     c.c_longlong, c.c_longlong, c.c_float]
        L.hpo_cl_rmsnorm.restype = c.c_int
        L.hpo_cl_softmax.argtypes = [c.c_void_p, c.c_int, c.c_void_p, c.c_void_p, c.c_longlong,
                                     c.c_longlong]
        L.hpo_cl_softmax.restype = c.c_int
        L.hpo_cl_finish.argtypes = [c.c_void_p]
        L.hpo_cl_finish.restype = c.c_int
        L.hpo_cl_last_kernel_us.argtypes = [c.c_void_p]
        L.hpo_cl_last_kernel_us.restype = c.c_double
        L.hpo_cl_bench_flush.argtypes = [c.c_void_p]
        L.hpo_cl_bench_flush.restype = c.c_int

    # ---- info ----
    def device_name(self):
        return self.lib.hpo_cl_device_name(self.ctx).decode() if self.ctx else ""

    def device_type(self):
        return self.lib.hpo_cl_device_type(self.ctx) if self.ctx else 0

    def error(self):
        return self.lib.hpo_cl_last_error(self.ctx).decode() if self.ctx else ""

    def check(self, rc, what):
        if rc != 0:
            raise RuntimeError(f"{what}: {self.error()}")

    # ---- buffers ----
    def alloc(self, shape, dtype):
        return Buffer(self, shape, dtype)

    def upload(self, tensor):
        buf = Buffer(self, tuple(tensor.shape), tensor.dtype)
        try:
            buf.write(tensor)
        except Exception:
            buf.release()
            raise
        return buf

    # ---- launches (async; call finish()/last_us()) ----
    def add_buf(self, a, b, c):
        self.check(self.lib.hpo_cl_add(self.ctx, _DTYPE[c.dtype], a.ptr, b.ptr, c.ptr, c.count),
                   "add")

    def mul_buf(self, a, b, c):
        self.check(self.lib.hpo_cl_mul(self.ctx, _DTYPE[c.dtype], a.ptr, b.ptr, c.ptr, c.count),
                   "mul")

    def silu_buf(self, x, y):
        self.check(self.lib.hpo_cl_silu(self.ctx, _DTYPE[x.dtype], x.ptr, y.ptr, x.count), "silu")

    def layernorm_buf(self, x, y, w=None, b=None, eps=1e-5):
        self.check(
            self.lib.hpo_cl_layernorm(self.ctx, _DTYPE[x.dtype], x.ptr, y.ptr,
                                      w.ptr if w else None, b.ptr if b else None,
                                      x.rows, x.width, ctypes.c_float(eps)),
            "layernorm")

    def rmsnorm_buf(self, x, y, w=None, eps=1e-6):
        self.check(
            self.lib.hpo_cl_rmsnorm(self.ctx, _DTYPE[x.dtype], x.ptr, y.ptr,
                                    w.ptr if w else None, x.rows, x.width,
                                    ctypes.c_float(eps)),
            "rmsnorm")

    def softmax_buf(self, x, y):
        self.check(self.lib.hpo_cl_softmax(self.ctx, _DTYPE[x.dtype], x.ptr, y.ptr,
                                           x.rows, x.width), "softmax")

    def finish(self):
        self.check(self.lib.hpo_cl_finish(self.ctx), "finish")

    def last_us(self):
        us = self.lib.hpo_cl_last_kernel_us(self.ctx)
        if us <= 0:
            raise RuntimeError(f"event profiling failed: {self.error()}")
        return us

    def flush(self):
        self.check(self.lib.hpo_cl_bench_flush(self.ctx), "flush")

    def close(self):
        if getattr(self, "ctx", None):
            self.lib.hpo_cl_destroy(self.ctx)
            self.ctx = None


class Buffer:
    """Device buffer; shape[-1] is the normalized dimension for norm ops."""

    def __init__(self, backend, shape, dtype):
        self.backend = backend
        self.shape = tuple(shape)
        self.dtype = dtype
        self.count = 1
        for s in self.shape:
            self.count *= s
        self.width = self.shape[-1] if self.shape else 0
        self.rows = self.count // self.width if self.width else 0
        nbytes = max(self.count * _ITEMSIZE[dtype], 1)
        self.ptr = backend.lib.hpo_cl_malloc(backend.ctx, nbytes)
        if not self.ptr:
            raise RuntimeError(f"clCreateBuffer failed: {backend.error()}")

    def write(self, tensor):
        arr = _to_numpy(tensor)
        if arr.size != self.count:
            raise ValueError("buffer size mismatch")
        self.backend.check(self.backend.lib.hpo_cl_write(
            self.backend.ctx, self.ptr, arr.ctypes.data_as(ctypes.c_void_p), arr.nbytes),
            "upload")

    def read(self):
        arr = np.empty(self.count, dtype=_NP_DTYPE[self.dtype])
        self.backend.check(self.backend.lib.hpo_cl_read(
            self.backend.ctx, self.ptr, arr.ctypes.data_as(ctypes.c_void_p), arr.nbytes),
            "download")
        t = torch.from_numpy(arr)
        if self.dtype == torch.bfloat16:
            t = t.view(torch.bfloat16)
        return t.reshape(self.shape)

    def release(self):
        if self.ptr:
            self.backend.lib.hpo_cl_free_mem(self.backend.ctx, self.ptr)
            self.ptr = None

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# tensor helpers
# ---------------------------------------------------------------------------

def _to_numpy(t):
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16).numpy()
    return t.numpy()


def _check_tensor(t, name="tensor"):
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if t.dtype not in _DTYPE:
        raise TypeError(f"{name}: unsupported dtype {t.dtype}")


def _empty_like(x):
    return torch.empty(tuple(x.shape), dtype=x.dtype)


# ---------------------------------------------------------------------------
# default backend + public API
# ---------------------------------------------------------------------------

_backend = None
_backend_error = None


def backend():
    global _backend, _backend_error
    if _backend is None and _backend_error is None:
        try:
            _backend = Backend()
        except Exception as exc:  # keep the reason for pytest.skip
            _backend_error = str(exc)
    if _backend is None:
        raise RuntimeError(_backend_error or "OpenCL backend unavailable")
    return _backend


def available():
    try:
        backend()
        return True
    except Exception:
        return False


def skip_reason():
    try:
        backend()
        return ""
    except Exception as exc:
        return str(exc)


def device_name():
    return backend().device_name()


def device_type():
    return backend().device_type()


def device_type_name():
    t = device_type()
    if t & 4:
        return "GPU"
    if t & 2:
        return "CPU"
    return "accelerator"


def add(a, b):
    be = backend()
    _check_tensor(a, "a")
    _check_tensor(b, "b")
    if tuple(a.shape) != tuple(b.shape):
        raise ValueError("a and b must have the same shape")
    if a.dtype != b.dtype:
        raise ValueError("a and b must have the same dtype")
    out = _empty_like(a)
    if a.numel() == 0:
        return out
    ba = be.upload(a)
    bb = be.upload(b)
    bc = be.alloc(tuple(a.shape), a.dtype)
    try:
        be.add_buf(ba, bb, bc)
        be.finish()
        return bc.read()
    finally:
        ba.release()
        bb.release()
        bc.release()


def mul(a, b):
    be = backend()
    _check_tensor(a, "a")
    _check_tensor(b, "b")
    if tuple(a.shape) != tuple(b.shape):
        raise ValueError("a and b must have the same shape")
    if a.dtype != b.dtype:
        raise ValueError("a and b must have the same dtype")
    out = _empty_like(a)
    if a.numel() == 0:
        return out
    ba = be.upload(a)
    bb = be.upload(b)
    bc = be.alloc(tuple(a.shape), a.dtype)
    try:
        be.mul_buf(ba, bb, bc)
        be.finish()
        return bc.read()
    finally:
        ba.release()
        bb.release()
        bc.release()


def silu(x):
    be = backend()
    _check_tensor(x, "x")
    out = _empty_like(x)
    if x.numel() == 0:
        return out
    bx = be.upload(x)
    by = be.alloc(tuple(x.shape), x.dtype)
    try:
        be.silu_buf(bx, by)
        be.finish()
        return by.read()
    finally:
        bx.release()
        by.release()


def layernorm(x, weight=None, bias=None, eps=1e-5):
    be = backend()
    _check_tensor(x, "x")
    if x.dim() < 1:
        raise ValueError("x must have at least one dimension")
    n = x.size(-1)
    out = _empty_like(x)
    if x.numel() == 0:
        return out
    for name, p in (("weight", weight), ("bias", bias)):
        if p is not None:
            _check_tensor(p, name)
            if p.dtype != x.dtype:
                raise ValueError(f"{name} dtype mismatch")
            if p.numel() != n:
                raise ValueError(f"{name} must have {n} elements")
    bx = be.upload(x)
    bw = be.upload(weight) if weight is not None else None
    bb = be.upload(bias) if bias is not None else None
    by = be.alloc(tuple(x.shape), x.dtype)
    try:
        be.layernorm_buf(bx, by, bw, bb, eps)
        be.finish()
        return by.read()
    finally:
        bx.release()
        by.release()
        if bw:
            bw.release()
        if bb:
            bb.release()


def rmsnorm(x, weight=None, eps=1e-6):
    be = backend()
    _check_tensor(x, "x")
    if x.dim() < 1:
        raise ValueError("x must have at least one dimension")
    n = x.size(-1)
    out = _empty_like(x)
    if x.numel() == 0:
        return out
    if weight is not None:
        _check_tensor(weight, "weight")
        if weight.dtype != x.dtype:
            raise ValueError("weight dtype mismatch")
        if weight.numel() != n:
            raise ValueError(f"weight must have {n} elements")
    bx = be.upload(x)
    bw = be.upload(weight) if weight is not None else None
    by = be.alloc(tuple(x.shape), x.dtype)
    try:
        be.rmsnorm_buf(bx, by, bw, eps)
        be.finish()
        return by.read()
    finally:
        bx.release()
        by.release()
        if bw:
            bw.release()


def softmax(x, dim=-1):
    be = backend()
    _check_tensor(x, "x")
    if x.dim() < 1:
        raise ValueError("x must have at least one dimension")
    d = dim if dim >= 0 else dim + x.dim()
    if d != x.dim() - 1:
        raise ValueError("softmax kernel only supports the last dimension")
    out = _empty_like(x)
    if x.numel() == 0:
        return out
    bx = be.upload(x)
    by = be.alloc(tuple(x.shape), x.dtype)
    try:
        be.softmax_buf(bx, by)
        be.finish()
        return by.read()
    finally:
        bx.release()
        by.release()


__all__ = [
    "Backend", "Buffer", "backend", "available", "skip_reason",
    "device_name", "device_type", "device_type_name",
    "add", "mul", "silu", "layernorm", "rmsnorm", "softmax",
]
