import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = os.path.dirname(os.path.abspath(__file__))
CSRC = os.path.join(ROOT, "..", "csrc")

ccbin = os.environ.get("HPO_CCBIN", "/usr/bin/gcc-12")
if not os.path.exists(ccbin):
    ccbin = None

nvcc_flags = ["-O3", "--expt-relaxed-constexpr", "-lineinfo"]
if ccbin:
    nvcc_flags += ["-ccbin", ccbin]
    os.environ.setdefault("CC", os.path.basename(ccbin))

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")

setup(
    name="intv",
    version="0.1.0",
    description="Interview-style CUDA operator implementations",
    packages=["intv"],
    ext_modules=[
        CUDAExtension(
            name="intv._C",
            sources=[
                "kernels/reduction_ops.cu",
                "kernels/matrix_ops.cu",
                "kernels/llm_ops.cu",
                "bindings.cpp",
            ],
            include_dirs=[CSRC, ROOT],
            extra_compile_args={"cxx": ["-O3"], "nvcc": nvcc_flags},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
