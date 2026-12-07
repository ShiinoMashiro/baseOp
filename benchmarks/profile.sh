#!/usr/bin/env bash
# Nsight Compute profiling helper for the hpo kernels.
#
#   ./benchmarks/profile.sh layernorm fp32
#   ./benchmarks/profile.sh add fp16
#
# The kernel runs once per selected shape (`--once`) so ncu captures exactly
# one launch of each kernel.  `-lineinfo` is on at build time, so ncu can map
# stalls / memory traffic back to source lines.
#
# NOTE: reading GPU performance counters requires privileges:
#   * Linux: run as root, or set the driver module option
#       options nvidia NVreg_RestrictProfilingToAdminUsers=0
#     and reload the driver.
#   * WSL2: the Windows host must allow profiling (`RmProfilingAdminOnly=0`
#     in the NVIDIA registry settings) and the process needs administrator
#     rights; otherwise ncu fails with ERR_NVGPUCTRPERM.
# Without counter access, use `python benchmarks/kernel_times.py`, which gets
# launch-overhead-free kernel durations from CUPTI (torch.profiler) instead.
set -euo pipefail
cd "$(dirname "$0")/.."

OP="${1:-layernorm}"
DTYPE="${2:-fp32}"
PY="${PYTHON:-/home/yaojun/workspace/venv/bin/python}"

command -v ncu >/dev/null || { echo "ncu not found"; exit 1; }

ncu --target-processes all \
    --kernel-name-base demangled \
    --kernel-name "regex:hpo::" \
    --metrics gpu__time_duration.sum,\
dram__bytes_read.sum,\
dram__bytes_write.sum,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
lts__t_sectors.avg.pct_of_peak_sustained_elapsed,\
launch__registers_per_thread,\
launch__occupancy_limit_registers,\
launch__occupancy_limit_warps \
    "$PY" benchmarks/bench.py --ops "$OP" --dtypes "$DTYPE" --quick --once
