"""hpo: high-performance element-wise and normalization CUDA kernels.

Python front-end for the compiled extension.  Every op takes contiguous CUDA
tensors and returns a newly allocated tensor; all math is done in fp32
internally for fp16/bf16 inputs.

    import hpo
    y = hpo.add(a, b)
    y = hpo.silu(x)
    y = hpo.layernorm(x, weight, bias, eps=1e-5)
    y = hpo.rmsnorm(x, weight, eps=1e-6)
    y = hpo.softmax(x, dim=-1)
"""

import torch

from . import _C

__all__ = [
    "add",
    "mul",
    "silu",
    "layernorm",
    "rmsnorm",
    "softmax",
    "LayerNorm",
    "RMSNorm",
]

add = _C.add
mul = _C.mul
silu = _C.silu
layernorm = _C.layernorm
rmsnorm = _C.rmsnorm
softmax = _C.softmax


class LayerNorm(torch.nn.Module):
    """Drop-in replacement for torch.nn.LayerNorm (single normalized dim)."""

    def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        assert len(normalized_shape) == 1, "hpo.LayerNorm normalizes the last dimension only"
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = torch.nn.Parameter(torch.ones(self.normalized_shape))
            self.bias = torch.nn.Parameter(torch.zeros(self.normalized_shape))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x):
        return layernorm(x, self.weight, self.bias, self.eps)

    def extra_repr(self):
        return f"{self.normalized_shape}, eps={self.eps}, elementwise_affine={self.elementwise_affine}"


class RMSNorm(torch.nn.Module):
    """RMSNorm with an optional affine weight (llama-style, eps=1e-6)."""

    def __init__(self, hidden_size, eps=1e-6, elementwise_affine=True):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = torch.nn.Parameter(torch.ones(hidden_size))
        else:
            self.register_parameter("weight", None)

    def forward(self, x):
        return rmsnorm(x, self.weight, self.eps)

    def extra_repr(self):
        return f"{self.hidden_size}, eps={self.eps}, elementwise_affine={self.elementwise_affine}"
