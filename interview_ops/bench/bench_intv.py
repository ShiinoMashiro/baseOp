#!/usr/bin/env python
"""Benchmark the interview-style kernels (fp32, RTX 3060 Ti baseline).

Reports effective GB/s (memory-bound ops) or GFLOPS (SGEMM) next to PyTorch,
so the interview answers can quote measured numbers.

    python bench/bench_intv.py
"""

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import intv  # noqa: E402

FLUSH_BYTES = 16 * 1024 * 1024


def timed(fn, iters=20, warmup=3):
    flush = timed.flush
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        flush.zero_()
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    return min(s.elapsed_time(e) for s, e in zip(starts, ends))


def row(name, shape, ms, metric, torch_ms=None):
    metric_s = f"{metric:9.1f}"
    if torch_ms is None:
        print(f"{name:<22}{shape:<16}{ms:>9.4f} ms {metric_s}")
    else:
        print(f"{name:<22}{shape:<16}{ms:>9.4f} ms {metric_s}   torch {torch_ms:>8.4f} ms "
              f"({torch_ms / ms:5.2f}x)")


def main():
    timed.flush = torch.empty(FLUSH_BYTES, dtype=torch.uint8, device="cuda")
    print("device:", torch.cuda.get_device_name(0))

    n = 1 << 24
    x = torch.randn(n, device="cuda")
    ms = timed(lambda: intv.reduce_sum(x), 10)
    row("reduce_sum", f"n={n}", ms, 4 * n / ms / 1e6, timed(lambda: x.sum(), 10))

    n = 1 << 22
    x = torch.randn(n, device="cuda")
    ms = timed(lambda: intv.scan_inclusive(x), 10)
    row("scan_inclusive", f"n={n}", ms, 2 * 4 * n / ms / 1e6,
        timed(lambda: torch.cumsum(x, 0), 10))

    h, w = 4096, 4096
    x = torch.randn(h, w, device="cuda")
    ms_n = timed(lambda: intv.transpose_naive(x), 10)
    ms_t = timed(lambda: intv.transpose_tiled(x), 10)
    ms_ref = timed(lambda: x.T.contiguous(), 10)
    row("transpose_naive", f"{h}x{w}", ms_n, 2 * 4 * h * w / ms_n / 1e6, ms_ref)
    row("transpose_tiled", f"{h}x{w}", ms_t, 2 * 4 * h * w / ms_t / 1e6, ms_ref)

    m, k = 4096, 4096
    a = torch.randn(m, k, device="cuda")
    v = torch.randn(k, device="cuda")
    ms = timed(lambda: intv.gemv(a, v), 10)
    row("gemv", f"{m}x{k}", ms, 4 * m * k / ms / 1e6, timed(lambda: a @ v, 10))

    for size in (1024,):
        a = torch.randn(size, size, device="cuda")
        b = torch.randn(size, size, device="cuda")
        flops = 2.0 * size ** 3
        ref = timed(lambda: a @ b, 5)
        for level in ("naive", "tiled", "reg"):
            fn = getattr(intv, f"sgemm_{level}")
            ms = timed(lambda fn=fn: fn(a, b), 5)
            row(f"sgemm_{level}", f"{size}^3", ms, flops / ms / 1e6, ref)

    batch, seq, heads, dim = 2, 1024, 16, 128
    x = torch.randn(batch, seq, heads, dim, device="cuda")
    cos = torch.randn(seq, dim // 2, device="cuda")
    sin = torch.randn(seq, dim // 2, device="cuda")
    ms = timed(lambda: intv.rope(x, cos, sin), 10)
    row("rope", f"{batch}x{seq}x{heads}x{dim}", ms, 2 * 4 * x.numel() / ms / 1e6)

    hq, hkv, seq, dim = 32, 8, 4096, 128
    q = torch.randn(hq, dim, device="cuda")
    kc = torch.randn(hkv, seq, dim, device="cuda")
    vc = torch.randn(hkv, seq, dim, device="cuda")
    ms = timed(lambda: intv.attention_decode(q, kc, vc), 10)
    kv_bytes = 2 * 4 * hkv * seq * dim
    row("attention_decode", f"hq{hq}/kv{hkv}/{seq}x{dim}", ms, kv_bytes / ms / 1e6)

    m, n = 4096, 4096
    x = torch.randn(m, n, device="cuda")
    ms = timed(lambda: intv.argmax_rows(x), 10)
    row("argmax_rows", f"{m}x{n}", ms, 4 * m * n / ms / 1e6,
        timed(lambda: x.argmax(dim=1), 10))


if __name__ == "__main__":
    main()
