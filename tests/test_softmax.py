import pytest
import torch
import torch.nn.functional as F

import hpo
from util import DTYPES, softmax_tol

SOFTMAX_SHAPES = [
    (1, 1),
    (1, 7),
    (128, 33),
    (4096, 1024),
    (2048, 8192),
    (32768, 128),
]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SOFTMAX_SHAPES)
def test_softmax(dtype, shape):
    x = torch.randn(*shape, device="cuda", dtype=dtype) * 2
    out = hpo.softmax(x)
    torch.testing.assert_close(out, F.softmax(x, dim=-1), **softmax_tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_softmax_normalized(dtype):
    x = torch.randn(256, 1000, device="cuda", dtype=dtype)
    out = hpo.softmax(x, dim=-1)
    sums = out.float().sum(dim=-1)
    torch.testing.assert_close(sums, torch.ones_like(sums), rtol=1e-3, atol=1e-3)


def test_softmax_large_magnitude():
    # exp overflow guard: max subtraction must keep this finite.
    x = torch.tensor([[1000.0, 0.0, -1000.0]], device="cuda")
    out = hpo.softmax(x)
    ref = F.softmax(x, dim=-1)
    torch.testing.assert_close(out, ref, **softmax_tol(torch.float32))


def test_softmax_empty_batch():
    x = torch.empty(0, 128, device="cuda")
    assert hpo.softmax(x).shape == x.shape


def test_softmax_last_dim_only():
    x = torch.randn(8, 16, device="cuda")
    with pytest.raises(RuntimeError, match="last dimension"):
        hpo.softmax(x, dim=0)


def test_softmax_non_contiguous_raises():
    x = torch.randn(16, 16, device="cuda").T
    with pytest.raises(RuntimeError, match="contiguous"):
        hpo.softmax(x)
