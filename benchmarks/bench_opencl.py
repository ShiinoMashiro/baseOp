#!/usr/bin/env python
"""Benchmark the hpo OpenCL kernels with OpenCL event profiling.

The event timestamps give the pure kernel duration (no launch/host overhead),
i.e. the same quantity the CUDA side gets from CUPTI / ncu.  Peak bandwidth is
detected from the memory clock when nvidia-smi is available.

IMPORTANT: on WSL2 the only usable OpenCL device is Mesa llvmpipe (CPU); the
numbers here then describe the CPU path. Run this script on a native Linux or
Windows machine with the NVIDIA driver to benchmark the GPU implementation.

Usage:
    python benchmarks/bench_opencl.py
    python benchmarks/bench_opencl.py --full
    python benchmarks/bench_opencl.py --dtypes fp32 --ops layernorm
"""

import argparse
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "opencl"))

import bench  # noqa: E402
import hpo_cl  # noqa: E402

ITEMSIZE = {torch.float32: 4, torch.float16: 2, torch.bfloat16: 2}
DTYPE_NAME = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}
ALL_OPS = ["add", "mul", "silu", "layernorm", "rmsnorm", "softmax"]


def build_cases(ops, dtypes, full):
    elem_sizes = [(1 << 24,)] if not full else [(1 << 20,), (1 << 24,), (1 << 26,)]
    norm_shapes = [(16384, 32), (128, 512), (32, 16384), (2048, 2048)]
    if full:
        norm_shapes += [(16384, 4096)]
    softmax_shapes = [(4096, 1024)]
    if full:
        softmax_shapes += [(8192, 8192)]

    for dtype in dtypes:
        isz = ITEMSIZE[dtype]
        for shape in elem_sizes:
            n = 1
            for s in shape:
                n *= s
            a = torch.randn(n, dtype=dtype)
            b = torch.randn(n, dtype=dtype)
            if "add" in ops:
                yield dict(op="add", dtype=dtype, shape=shape, nbytes=3 * n * isz,
                           launch=lambda a=a, b=b: _binary("add", a, b))
            if "mul" in ops:
                yield dict(op="mul", dtype=dtype, shape=shape, nbytes=3 * n * isz,
                           launch=lambda a=a, b=b: _binary("mul", a, b))
            if "silu" in ops:
                yield dict(op="silu", dtype=dtype, shape=shape, nbytes=2 * n * isz,
                           launch=lambda a=a: _silu(a))

        for shape in norm_shapes:
            m, n = shape
            x = torch.randn(m, n, dtype=dtype)
            w = torch.randn(n, dtype=dtype)
            b = torch.randn(n, dtype=dtype)
            if "layernorm" in ops:
                yield dict(op="layernorm", dtype=dtype, shape=shape, nbytes=2 * m * n * isz,
                           launch=lambda x=x, w=w, b=b: _layernorm(x, w, b))
            if "rmsnorm" in ops:
                yield dict(op="rmsnorm", dtype=dtype, shape=shape, nbytes=2 * m * n * isz,
                           launch=lambda x=x, w=w: _rmsnorm(x, w))

        if "softmax" in ops:
            for shape in softmax_shapes:
                m, n = shape
                x = torch.randn(m, n, dtype=dtype)
                yield dict(op="softmax", dtype=dtype, shape=shape, nbytes=2 * m * n * isz,
                           launch=lambda x=x: _softmax(x))


# ---------------------------------------------------------------------------
# buffer-resident launch helpers (upload once, benchmark the kernel only)
# ---------------------------------------------------------------------------

_BE = None
_BUF = {}


def _be():
    global _BE
    if _BE is None:
        _BE = hpo_cl.backend()
    return _BE


def _cached_buf(t):
    key = (t.data_ptr(), tuple(t.shape), t.dtype)
    if key not in _BUF:
        _BUF[key] = _be().upload(t)
    return _BUF[key]


def _out_buf(t):
    key = ("out", tuple(t.shape), t.dtype)
    if key not in _BUF:
        _BUF[key] = _be().alloc(tuple(t.shape), t.dtype)
    return _BUF[key]


def _binary(op, a, b):
    be = _be()
    ba = _cached_buf(a)
    bb = _cached_buf(b)
    bc = _out_buf(a)
    if op == "add":
        be.add_buf(ba, bb, bc)
    else:
        be.mul_buf(ba, bb, bc)


def _silu(a):
    be = _be()
    _be().silu_buf(_cached_buf(a), _out_buf(a))


def _layernorm(x, w, b):
    be = _be()
    be.layernorm_buf(_cached_buf(x), _out_buf(x), _cached_buf(w), _cached_buf(b))


def _rmsnorm(x, w):
    be = _be()
    be.rmsnorm_buf(_cached_buf(x), _out_buf(x), _cached_buf(w))


def _softmax(x):
    be = _be()
    be.softmax_buf(_cached_buf(x), _out_buf(x))


def time_kernel(launch, iters, warmup=3):
    be = _be()
    for _ in range(warmup):
        launch()
    be.finish()
    times = []
    for _ in range(iters):
        be.flush()
        launch()
        times.append(be.last_us())
    return min(times), statistics.median(times)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ops", default=",".join(ALL_OPS))
    parser.add_argument("--dtypes", default="fp32,fp16,bf16")
    parser.add_argument("--full", action="store_true", help="also run the large shapes")
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--markdown", default=None)
    args = parser.parse_args()

    if not hpo_cl.available():
        sys.exit(f"OpenCL backend unavailable: {hpo_cl.skip_reason()}")

    name_to_dtype = {v: k for k, v in DTYPE_NAME.items()}
    ops = [o.strip() for o in args.ops.split(",") if o.strip()]
    dtypes = [name_to_dtype[d.strip()] for d in args.dtypes.split(",") if d.strip()]
    for op in ops:
        if op not in ALL_OPS:
            sys.exit(f"unknown op '{op}', expected one of {ALL_OPS}")

    is_gpu = bool(hpo_cl.device_type() & 4)
    peak_bw, peak_src = bench.detect_peak_bw(None)
    print(f"OpenCL device: {hpo_cl.device_name()} [{hpo_cl.device_type_name()}]")
    if is_gpu:
        print(f"peak bandwidth: {peak_bw:.1f} GB/s ({peak_src})")
    else:
        print("note: CPU device (llvmpipe) - numbers are correctness-scale only; "
              "use a native host with the NVIDIA driver for GPU results")
    print("kernel time from OpenCL event profiling (cold L2 via a 16 MiB fill)\n")

    header = (f"{'op':<10}{'dtype':<7}{'shape':<14}{'us':>10}{'GB/s':>9}{'util%':>8}")
    print(header)
    print("-" * len(header))

    rows = []
    for case in build_cases(ops, dtypes, args.full):
        shape_str = "x".join(str(s) for s in case["shape"])
        us, _med = time_kernel(case["launch"], args.iters)
        gbps = case["nbytes"] / us / 1e3
        util = 100 * gbps / peak_bw if is_gpu else None
        util_s = f"{util:6.1f}%" if util is not None else "     -"
        print(f"{case['op']:<10}{DTYPE_NAME[case['dtype']]:<7}{shape_str:<14}"
              f"{us:>10.1f}{gbps:>9.1f}{util_s:>8}")
        rows.append((case["op"], DTYPE_NAME[case["dtype"]], shape_str, us, gbps, util))

    if args.markdown:
        with open(args.markdown, "w") as f:
            f.write(f"device: {hpo_cl.device_name()} [{hpo_cl.device_type_name()}]\n\n")
            f.write("| op | dtype | shape | us | GB/s | util% |\n")
            f.write("|---|---|---|---|---|---|\n")
            for r in rows:
                util = "-" if r[5] is None else f"{r[5]:.1f}%"
                f.write(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:.1f} | {r[4]:.1f} | {util} |\n")
        print(f"\nwrote {args.markdown}")


if __name__ == "__main__":
    main()
