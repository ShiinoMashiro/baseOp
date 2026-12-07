import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# CUDA 12.0's nvcc rejects the default gcc 13 on Ubuntu 24.04, so build the
# .cu files with gcc 12 when it is available (override with HPO_CCBIN).
ccbin = os.environ.get("HPO_CCBIN", "/usr/bin/gcc-12")
if not os.path.exists(ccbin):
    ccbin = None

nvcc_flags = ["-O3", "--expt-relaxed-constexpr", "-lineinfo"]
if ccbin:
    nvcc_flags += ["-ccbin", ccbin]
    os.environ.setdefault("CC", os.path.basename(ccbin))

# Target the local GPU by default; override for other architectures, e.g.
#   TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0" pip install .
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")

setup(
    name="hpo",
    version="0.1.0",
    description="High-performance element-wise and normalization CUDA kernels",
    packages=["hpo"],
    ext_modules=[
        CUDAExtension(
            name="hpo._C",
            sources=[
                "csrc/elementwise.cu",
                "csrc/layernorm.cu",
                "csrc/rmsnorm.cu",
                "csrc/softmax.cu",
                "csrc/bindings.cpp",
            ],
            include_dirs=["csrc"],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": nvcc_flags,
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
