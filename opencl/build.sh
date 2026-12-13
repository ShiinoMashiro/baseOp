#!/usr/bin/env bash
# Build the OpenCL host layer (libhpo_cl.so). Requires the OpenCL ICD loader
# and headers (ocl-icd-opencl-dev on Debian/Ubuntu, or the NVIDIA CUDA toolkit).
set -euo pipefail
cd "$(dirname "$0")"

python3 gen_kernels.py

g++ -O3 -std=c++17 -fPIC -shared \
    -Wall -Wextra -Wno-unused-parameter \
    hpo_cl.cpp -o libhpo_cl.so -lOpenCL

echo "built $(pwd)/libhpo_cl.so"
