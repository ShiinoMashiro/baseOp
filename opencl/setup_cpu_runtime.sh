#!/usr/bin/env bash
# Test-only CPU OpenCL runtime for WSL2 (Mesa rusticl + llvmpipe).
#
# WSL2's NVIDIA driver exposes CUDA through /dev/dxg but has no functional
# OpenCL ICD (clGetPlatformIDs returns 0 platforms).  This script downloads the
# Ubuntu Mesa/LLVM packages *without root*, extracts them under
# ~/.cache/hpo/cl-cpu-runtime and patches the absolute paths rusticl needs.
#
# USE THIS ONLY to validate kernel correctness on this WSL box. On a native
# Linux/Windows machine with the NVIDIA driver, skip it: the system ICD already
# exposes the GPU (NVIDIA OpenCL) and hpo_cl.py will pick it up.
#
# Usage:
#   ./opencl/setup_cpu_runtime.sh
#   python -c "import sys; sys.path.insert(0,'opencl'); import hpo_cl; print(hpo_cl.device_name())"
set -euo pipefail

RT="${HPO_CL_CPU_RUNTIME:-$HOME/.cache/hpo/cl-cpu-runtime}"
CLC_TMP="/tmp/hpo-clc"  # length must match "/usr/lib/clc" for the binary patch

if [ ! -f "$RT/.complete" ]; then
  command -v apt-get >/dev/null || { echo "apt-get not found; install a system OpenCL runtime instead"; exit 1; }
  mkdir -p "$RT/debs" "$RT/lib" "$RT/clc" "$RT/vendors"
  cd "$RT/debs"
  apt-get download mesa-opencl-icd libclc-20 libclang-cpp20 \
      libllvmspirvlib20.1 libclang-common-20-dev

  cd "$RT"
  rm -rf stage && mkdir -p stage
  for d in debs/*.deb; do dpkg-deb -x "$d" stage; done

  cp stage/usr/lib/x86_64-linux-gnu/libRusticlOpenCL.so.1 lib/
  cp stage/usr/lib/x86_64-linux-gnu/libclang-cpp.so.20.1 lib/
  cp stage/usr/lib/x86_64-linux-gnu/libLLVMSPIRVLib.so.20.1 lib/
  mkdir -p lib/clang/20/include
  cp stage/usr/lib/llvm-20/lib/clang/20/include/*.h lib/clang/20/include/
  cp stage/usr/lib/clc/*.spv clc/

  python3 - "$RT" "$CLC_TMP" <<'PY'
import sys
rt, clc = sys.argv[1], sys.argv[2]
p = rt + "/lib/libRusticlOpenCL.so.1"
data = open(p, "rb").read()
subs = [("/usr/lib/clc/spirv-mesa3d-.spv", clc + "/spirv-mesa3d-.spv"),
        ("/usr/lib/clc/spirv64-mesa3d-.spv", clc + "/spirv64-mesa3d-.spv")]
for old, new in subs:
    old_b, new_b = old.encode(), new.encode()
    assert len(new_b) == len(old_b), (old, new)  # same-length patch keeps the file layout
    if data.count(old_b) != 1:
        raise SystemExit(f"cannot patch {old!r} (found {data.count(old_b)}x)")
    data = data.replace(old_b, new_b)
open(p, "wb").write(data)
PY

  echo "$RT/lib/libRusticlOpenCL.so.1" > "$RT/vendors/hpo-rusticl.icd"
  touch "$RT/.complete"
fi

mkdir -p "$CLC_TMP" && cp "$RT"/clc/*.spv "$CLC_TMP"/

echo "CPU OpenCL runtime ready at $RT"
echo "hpo_cl.py auto-detects this path; set HPO_CL_CPU_RUNTIME=$RT to be explicit."
