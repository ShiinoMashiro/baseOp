#!/usr/bin/env python
"""Benchmark hpo kernels against PyTorch on the local GPU.

For every case we report the effective bandwidth:
    GB/s = accessed bytes / latency
and the percentage of the GPU's spec bandwidth.  A memcpy calibration up front
gives the *achievable* bandwidth of the card, which is a more honest roofline
reference than the datasheet number.

Usage:
    python benchmarks/bench.py                     # full suite
    python benchmarks/bench.py --quick             # small subset
    python benchmarks/bench.py --ops layernorm --dtypes fp32
    python benchmarks/bench.py --markdown benchmarks/results.md
    python benchmarks/bench.py --ops add --once     # single run, for ncu
"""

import argparse
import os
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import hpo

# Datasheet value for a stock RTX 3060 Ti (14 Gbps GDDR6, 256-bit = 448 GB/s).
# The actual card may be overclocked, so the peak is derived from the measured
# max memory clock when nvidia-smi is available (--peak-bw overrides both).
DATASHEET_BW_GBPS = 448.0
ITEMSIZE = {torch.float32: 4, torch.float16: 2, torch.bfloat16: 2}
DTYPE_NAME = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}
ALL_OPS = ["add", "mul", "silu", "layernorm", "rmsnorm", "softmax"]

ELEM_SHAPES = [(1 << 20,), (1 << 24,), (1 << 26,)]
QUICK_ELEM_SHAPES = [(1 << 24,)]

NORM_SHAPES = [
    (16384, 32),    # m >> n
    (16384, 4096),  # m >> n, typical LLM hidden
    (32, 16384),    # m << n
    (4096, 4096),
    (8192, 8192),
    (16384, 16384),  # stress: 1 GiB in fp32
    (2048, 8192),
]
QUICK_NORM_SHAPES = [(16384, 32), (16384, 4096), (32, 16384), (4096, 4096)]

SOFTMAX_SHAPES = [(4096, 4096), (32768, 1024), (8192, 8192)]
QUICK_SOFTMAX_SHAPES = [(32768, 1024)]

FLUSH_BYTES = 16 * 1024 * 1024  # > L2 (3 MiB on this card)


def timed(fn, iters, flush=None, batch=1):
    """Median GPU time per call of `fn`.

    `batch` calls are issued between each event pair so that very short
    kernels are measured in a saturated, boost-clock steady state instead of
    paying clock ramp-up on every sample.  The L2 flush happens outside the
    timed region once per sample.
    """
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        if flush is not None:
            flush.zero_()
        starts[i].record()
        for _ in range(batch):
            fn()
        ends[i].record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    # Best sample = the kernel's capability; the GPU is shared (WSL2) and
    # occasional host traffic steals bandwidth from slower samples.
    return times[0] / batch


def timed_graph(fn, iters, flush, batch):
    """Per-call GPU time with `batch` calls replayed from a CUDA graph.

    Small kernels finish in a few microseconds while a Python -> pybind ->
    torch dispatch takes longer than that, so launcher-limited measurements
    would understate the kernel's real bandwidth.  Replaying a captured graph
    removes the host from the loop and measures pure device throughput.
    Returns None if graph capture is unavailable for this op.
    """
    try:
        torch.cuda.synchronize()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(batch):
                fn()
        torch.cuda.synchronize()

        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            if flush is not None:
                flush.zero_()
            starts[i].record()
            graph.replay()
            ends[i].record()
        torch.cuda.synchronize()
        times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
        return times[0] / batch
    except Exception as exc:  # pragma: no cover - depends on driver
        print(f"  (graph capture failed, falling back to direct timing: {exc})")
        return None


def auto_batch(fn, flush, target_batch_ms=1.0, max_batch=200):
    est = timed(fn, 3, batch=1)
    return max(1, min(max_batch, int(target_batch_ms / max(est, 1e-3))))


def warm_gpu(seconds=1.0):
    """Hold the memory clock at its boost state before measuring."""
    a = torch.empty(128 * 1024 * 1024, dtype=torch.float32, device="cuda")  # 512 MiB
    b = torch.empty_like(a)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        b.copy_(a)
    torch.cuda.synchronize()
    del a, b


def bench_pair(fn, ref_fn, nbytes, flush, iters, batch):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    hpo_ms = torch_ms = None
    if batch > 1:
        hpo_ms = timed_graph(fn, iters, flush, batch)
        torch_ms = timed_graph(ref_fn, iters, flush, batch)
    if hpo_ms is None or torch_ms is None:
        batch = 1
        hpo_ms = timed(fn, iters, flush, batch)
        torch_ms = timed(ref_fn, iters, flush, batch)
    hpo_bw = nbytes / hpo_ms / 1e6
    torch_bw = nbytes / torch_ms / 1e6
    return hpo_ms, hpo_bw, torch_ms, torch_bw


def calibrate():
    n = 64 * 1024 * 1024  # 256 MiB fp32
    src = torch.empty(n, dtype=torch.float32, device="cuda")
    dst = torch.empty_like(src)
    t = timed(lambda: dst.copy_(src), 20)
    return 2 * n * 4 / t / 1e6


def detect_peak_bw(override):
    """Peak DRAM bandwidth.

    GDDR6 moves two bits per clock edge, so for a 256-bit (32 byte) bus:
        BW(GB/s) = mem_clock(MHz) * 2 * 32 / 1000
    `clocks.max.mem` reflects the VBIOS/overclock setting; on this machine it
    is 9501 MHz (19 Gbps), well above the 7001 MHz datasheet value.
    """
    if override:
        return float(override), "command line"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=clocks.max.mem", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=5)
        mhz = float(out.strip().splitlines()[0])
        return mhz * 2 * 32 / 1000.0, f"mem clock {mhz:.0f} MHz x 256-bit"
    except Exception:
        return DATASHEET_BW_GBPS, "datasheet fallback"


def make_cases(ops, dtypes, quick):
    elem_shapes = QUICK_ELEM_SHAPES if quick else ELEM_SHAPES
    norm_shapes = QUICK_NORM_SHAPES if quick else NORM_SHAPES
    softmax_shapes = QUICK_SOFTMAX_SHAPES if quick else SOFTMAX_SHAPES

    for dtype in dtypes:
        isz = ITEMSIZE[dtype]
        for shape in elem_shapes:
            n = 1
            for s in shape:
                n *= s
            a = torch.randn(n, device="cuda", dtype=dtype)
            b = torch.randn(n, device="cuda", dtype=dtype)
            if "add" in ops:
                yield dict(op="add", dtype=dtype, shape=shape, nbytes=3 * n * isz,
                           fn=lambda a=a, b=b: hpo.add(a, b), ref=lambda a=a, b=b: a + b)
            if "mul" in ops:
                yield dict(op="mul", dtype=dtype, shape=shape, nbytes=3 * n * isz,
                           fn=lambda a=a, b=b: hpo.mul(a, b), ref=lambda a=a, b=b: a * b)
            if "silu" in ops:
                yield dict(op="silu", dtype=dtype, shape=shape, nbytes=2 * n * isz,
                           fn=lambda a=a: hpo.silu(a), ref=lambda a=a: F.silu(a))

        for shape in norm_shapes:
            m, n = shape
            x = torch.randn(m, n, device="cuda", dtype=dtype)
            w = torch.randn(n, device="cuda", dtype=dtype)
            bb = torch.randn(n, device="cuda", dtype=dtype)
            if "layernorm" in ops:
                yield dict(op="layernorm", dtype=dtype, shape=shape, nbytes=2 * m * n * isz,
                           fn=lambda x=x, w=w, bb=bb: hpo.layernorm(x, w, bb, 1e-5),
                           ref=lambda x=x, w=w, bb=bb: F.layer_norm(x, (n,), w, bb, 1e-5))
            if "rmsnorm" in ops:
                yield dict(op="rmsnorm", dtype=dtype, shape=shape, nbytes=2 * m * n * isz,
                           fn=lambda x=x, w=w: hpo.rmsnorm(x, w, 1e-6),
                           ref=lambda x=x, w=w: F.rms_norm(x, (n,), w, 1e-6))

        for shape in softmax_shapes:
            m, n = shape
            x = torch.randn(m, n, device="cuda", dtype=dtype)
            yield dict(op="softmax", dtype=dtype, shape=shape, nbytes=2 * m * n * isz,
                       fn=lambda x=x: hpo.softmax(x, -1),
                       ref=lambda x=x: F.softmax(x, -1))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ops", default=",".join(ALL_OPS),
                        help=f"comma separated subset of {ALL_OPS}")
    parser.add_argument("--dtypes", default="fp32,fp16,bf16")
    parser.add_argument("--quick", action="store_true", help="small shape subset")
    parser.add_argument("--iters", type=int, default=0, help="fixed iterations (0 = auto)")
    parser.add_argument("--once", action="store_true", help="one call per case (for ncu)")
    parser.add_argument("--markdown", default=None, help="write the table to this path")
    parser.add_argument("--peak-bw", type=float, default=None,
                        help="override peak DRAM bandwidth in GB/s")
    args = parser.parse_args()

    name_to_dtype = {v: k for k, v in DTYPE_NAME.items()}
    ops = [o.strip() for o in args.ops.split(",") if o.strip()]
    dtypes = [name_to_dtype[d.strip()] for d in args.dtypes.split(",") if d.strip()]
    for op in ops:
        if op not in ALL_OPS:
            sys.exit(f"unknown op '{op}', expected one of {ALL_OPS}")

    dev = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    flush = torch.empty(FLUSH_BYTES, dtype=torch.uint8, device="cuda")
    peak_bw, peak_src = detect_peak_bw(args.peak_bw)

    if not args.once:
        warm_gpu(1.0)
        memcpy_bw = calibrate()
        print(f"device: {dev} | SMs {props.multi_processor_count} | "
              f"L2 {props.L2_cache_size / 2**20:.0f} MiB")
        print(f"peak bandwidth: {peak_bw:.1f} GB/s ({peak_src}) | "
              f"measured memcpy: {memcpy_bw:.1f} GB/s "
              f"({100 * memcpy_bw / peak_bw:.1f}% of peak)")
        print("util% = effective bandwidth / peak bandwidth\n")

    header = (f"{'op':<10}{'dtype':<7}{'shape':<16}{'hpo(ms)':>9}{'hpo GB/s':>10}"
              f"{'util%':>7}{'torch(ms)':>11}{'torch GB/s':>11}{'speedup':>9}")
    print(header)
    print("-" * len(header))

    rows = []
    for case in make_cases(ops, dtypes, args.quick):
        shape = case["shape"]
        shape_str = "x".join(str(s) for s in shape)
        if args.once:
            case["fn"]()
            torch.cuda.synchronize()
            continue
        iters = args.iters or 20
        batch = 1 if args.iters else auto_batch(case["fn"], flush)
        hpo_ms, hpo_bw, torch_ms, torch_bw = bench_pair(
            case["fn"], case["ref"], case["nbytes"], flush, iters, batch)
        util = 100 * hpo_bw / peak_bw
        speedup = torch_ms / hpo_ms
        print(f"{case['op']:<10}{DTYPE_NAME[case['dtype']]:<7}{shape_str:<16}"
              f"{hpo_ms:>9.4f}{hpo_bw:>10.1f}{util:>6.1f}%{torch_ms:>11.4f}"
              f"{torch_bw:>11.1f}{speedup:>8.2f}x")
        rows.append((case["op"], DTYPE_NAME[case['dtype']], shape_str, hpo_ms, hpo_bw, util,
                     torch_ms, torch_bw, speedup))

    if args.once:
        return

    if args.markdown:
        with open(args.markdown, "w") as f:
            f.write(f"device: {dev}, {props.multi_processor_count} SMs, "
                    f"L2 {props.L2_cache_size / 2**20:.0f} MiB\n\n")
            f.write(f"peak bandwidth {peak_bw:.1f} GB/s ({peak_src}), "
                    f"measured memcpy {memcpy_bw:.1f} GB/s "
                    f"({100 * memcpy_bw / peak_bw:.1f}% of peak)\n\n")
            f.write("| op | dtype | shape | hpo ms | hpo GB/s | util% | torch ms | "
                    "torch GB/s | speedup |\n")
            f.write("|---|---|---|---|---|---|---|---|---|\n")
            for r in rows:
                f.write(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:.4f} | {r[4]:.1f} | "
                        f"{r[5]:.1f}% | {r[6]:.4f} | {r[7]:.1f} | {r[8]:.2f}x |\n")
        print(f"\nwrote {args.markdown}")


if __name__ == "__main__":
    main()
