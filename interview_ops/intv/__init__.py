"""Interview-style CUDA operators (fp32, correctness-first + documented
optimization path).  Built by `python setup.py build_ext --inplace`.
"""

from . import _C

__all__ = [
    "reduce_sum",
    "reduce_sum_atomic",
    "argmax_rows",
    "scan_inclusive",
    "transpose_naive",
    "transpose_tiled",
    "gemv",
    "sgemm_naive",
    "sgemm_tiled",
    "sgemm_reg",
    "rope",
    "attention_decode",
]

reduce_sum = _C.reduce_sum
reduce_sum_atomic = _C.reduce_sum_atomic
argmax_rows = _C.argmax_rows
scan_inclusive = _C.scan_inclusive
transpose_naive = _C.transpose_naive
transpose_tiled = _C.transpose_tiled
gemv = _C.gemv
sgemm_naive = _C.sgemm_naive
sgemm_tiled = _C.sgemm_tiled
sgemm_reg = _C.sgemm_reg
rope = _C.rope
attention_decode = _C.attention_decode
