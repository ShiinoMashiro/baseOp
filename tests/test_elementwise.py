import pytest
import torch
import torch.nn.functional as F

import hpo
from util import DTYPES, eltwise_tol

FLAT_SIZES = [0, 1, 3, 31, 1023, 4096, 4097, 1 << 20, 33 * 257]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", FLAT_SIZES)
def test_add(dtype, n):
    a = torch.randn(n, device="cuda", dtype=dtype)
    b = torch.randn(n, device="cuda", dtype=dtype)
    out = hpo.add(a, b)
    torch.testing.assert_close(out, a + b, **eltwise_tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", FLAT_SIZES)
def test_mul(dtype, n):
    a = torch.randn(n, device="cuda", dtype=dtype)
    b = torch.randn(n, device="cuda", dtype=dtype)
    out = hpo.mul(a, b)
    torch.testing.assert_close(out, a * b, **eltwise_tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", FLAT_SIZES)
def test_silu(dtype, n):
    x = torch.randn(n, device="cuda", dtype=dtype) * 3
    out = hpo.silu(x)
    torch.testing.assert_close(out, F.silu(x), **eltwise_tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_multidim(dtype):
    a = torch.randn(33, 77, device="cuda", dtype=dtype)
    b = torch.randn(33, 77, device="cuda", dtype=dtype)
    assert hpo.add(a, b).shape == a.shape
    torch.testing.assert_close(hpo.add(a, b), a + b, **eltwise_tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_unaligned_pointer_falls_back(dtype):
    # 65536 elements (vector divisible) but the base pointer is shifted by one
    # element, so the 16-byte vector fast path must be skipped.
    base = torch.randn(65537, device="cuda", dtype=dtype)
    x = base[1:65537]
    assert x.is_contiguous()
    assert x.data_ptr() % 16 != 0
    torch.testing.assert_close(hpo.silu(x), F.silu(x), **eltwise_tol(dtype))


def test_shape_mismatch_raises():
    a = torch.randn(8, device="cuda")
    b = torch.randn(9, device="cuda")
    with pytest.raises(RuntimeError, match="same shape"):
        hpo.add(a, b)


def test_dtype_mismatch_raises():
    a = torch.randn(8, device="cuda")
    b = torch.randn(8, device="cuda", dtype=torch.float16)
    with pytest.raises(RuntimeError, match="same dtype"):
        hpo.add(a, b)


def test_non_contiguous_raises():
    x = torch.randn(8, 8, device="cuda").T
    with pytest.raises(RuntimeError, match="contiguous"):
        hpo.silu(x)


def test_unsupported_dtype_raises():
    x = torch.randn(8, device="cuda", dtype=torch.float64)
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        hpo.silu(x)
