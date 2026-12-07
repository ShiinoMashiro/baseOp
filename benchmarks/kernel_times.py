#!/usr/bin/env python
"""Single-shot (cold L2) kernel durations via CUPTI / torch.profiler.

ncu needs `NVreg_RestrictProfilingToAdminUsers=0` (or root) to read GPU
performance counters; where that is not available, torch.profiler still
reports per-kernel device time through CUPTI activity tracing.  We use it here
to obtain launch-overhead-free kernel times and the resulting achieved DRAM
bandwidth, i.e. the same check ncu's dram__throughput metric provides.

Usage:
    python benchmarks/kernel_times.py            # full suite
    python benchmarks/kernel_times.py --quick
    python benchmarks/kernel_times.py --ops layernorm --dtypes fp32
"""

import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import bench  # noqa: E402  (reuse the case/shape definitions)

PEAK_BW_GBPS = bench.detect_peak_bw(None)[0]


def cold_kernel_us(fn, flush, repeats=5):
    """Best-of-N device time of the kernels launched by `fn`, L2 pre-flushed."""
    fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(repeats):
        flush.zero_()
        torch.cuda.synchronize()
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        total = 0.0
        for ev in prof.key_averages():
            t = getattr(ev, "self_device_time_total", None)
            if t is None:
                t = getattr(ev, "self_cuda_time_total", 0.0)
            if t > 0:
                total += t
        best = min(best, total)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ops", default=",".join(bench.ALL_OPS))
    parser.add_argument("--dtypes", default="fp32,fp16,bf16")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--markdown", default=None)
    args = parser.parse_args()

    name_to_dtype = {v: k for k, v in bench.DTYPE_NAME.items()}
    ops = [o.strip() for o in args.ops.split(",") if o.strip()]
    dtypes = [name_to_dtype[d.strip()] for d in args.dtypes.split(",") if d.strip()]
    flush = torch.empty(bench.FLUSH_BYTES, dtype=torch.uint8, device="cuda")
    bench.warm_gpu(0.5)

    print(f"peak bandwidth: {PEAK_BW_GBPS:.1f} GB/s (cold L2, single launch, "
          f"CUPTI kernel time)\n")
    header = (f"{'op':<10}{'dtype':<7}{'shape':<16}{'hpo us':>9}{'hpo GB/s':>10}"
              f"{'util%':>7}{'torch us':>10}{'torch GB/s':>11}{'speedup':>9}")
    print(header)
    print("-" * len(header))

    rows = []
    for case in bench.make_cases(ops, dtypes, args.quick):
        shape_str = "x".join(str(s) for s in case["shape"])
        hpo_us = cold_kernel_us(case["fn"], flush)
        torch_us = cold_kernel_us(case["ref"], flush)
        if hpo_us <= 0 or torch_us <= 0:
            continue
        hpo_bw = case["nbytes"] / hpo_us / 1e3
        torch_bw = case["nbytes"] / torch_us / 1e3
        util = 100 * hpo_bw / PEAK_BW_GBPS
        speedup = torch_us / hpo_us
        print(f"{case['op']:<10}{bench.DTYPE_NAME[case['dtype']]:<7}{shape_str:<16}"
              f"{hpo_us:>9.2f}{hpo_bw:>10.1f}{util:>6.1f}%{torch_us:>10.2f}"
              f"{torch_bw:>11.1f}{speedup:>8.2f}x")
        rows.append((case["op"], bench.DTYPE_NAME[case["dtype"]], shape_str, hpo_us, hpo_bw,
                     util, torch_us, torch_bw, speedup))

    if args.markdown:
        with open(args.markdown, "w") as f:
            f.write(f"peak bandwidth {PEAK_BW_GBPS:.1f} GB/s "
                    f"(cold L2, single launch, CUPTI kernel time)\n\n")
            f.write("| op | dtype | shape | hpo us | hpo GB/s | util% | torch us | "
                    "torch GB/s | speedup |\n")
            f.write("|---|---|---|---|---|---|---|---|---|\n")
            for r in rows:
                f.write(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:.2f} | {r[4]:.1f} | "
                        f"{r[5]:.1f}% | {r[6]:.2f} | {r[7]:.1f} | {r[8]:.2f}x |\n")
        print(f"\nwrote {args.markdown}")


if __name__ == "__main__":
    main()
