import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "opencl"))

import hpo_cl  # noqa: E402
from util import DTYPES, eltwise_tol, norm_tol, softmax_tol  # noqa: E402

if not hpo_cl.available():
    pytest.skip(f"OpenCL backend unavailable: {hpo_cl.skip_reason()}", allow_module_level=True)

FLAT_SIZES = [0, 1, 3, 31, 1024, 4096, 4097, 1 << 20]

NORM_SHAPES = [
    (1, 32),
    (4, 1),
    (7, 33),
    (13, 37),
    (33, 128),
    (128, 512),
    (16384, 32),
    (32, 16384),
    (2048, 2048),
]

SOFTMAX_SHAPES = [
    (1, 1),
    (1, 7),
    (128, 33),
    (4096, 1024),
    (32768, 128),
]


def test_device_info():
    assert hpo_cl.device_name()
    assert hpo_cl.device_type_name() in ("GPU", "CPU", "accelerator")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", FLAT_SIZES)
def test_add(dtype, n):
    a = torch.randn(n, device="cuda", dtype=dtype)
    b = torch.randn(n, device="cuda", dtype=dtype)
    out = hpo_cl.add(a, b)
    torch.testing.assert_close(out, (a + b).cpu(), **eltwise_tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", FLAT_SIZES)
def test_mul(dtype, n):
    a = torch.randn(n, device="cuda", dtype=dtype)
    b = torch.randn(n, device="cuda", dtype=dtype)
    out = hpo_cl.mul(a, b)
    torch.testing.assert_close(out, (a * b).cpu(), **eltwise_tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", FLAT_SIZES)
def test_silu(dtype, n):
    x = torch.randn(n, device="cuda", dtype=dtype) * 3
    out = hpo_cl.silu(x)
    torch.testing.assert_close(out, F.silu(x).cpu(), **eltwise_tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", NORM_SHAPES)
@pytest.mark.parametrize("affine", [False, True])
def test_layernorm(dtype, shape, affine):
    x = torch.randn(*shape, device="cuda", dtype=dtype)
    if affine:
        w = torch.randn(shape[-1], device="cuda", dtype=dtype) * 0.5 + 1.0
        b = torch.randn(shape[-1], device="cuda", dtype=dtype) * 0.1
    else:
        w = b = None
    out = hpo_cl.layernorm(x, w, b, 1e-5)
    ref = F.layer_norm(x, (shape[-1],), w, b, 1e-5).cpu()
    torch.testing.assert_close(out, ref, **norm_tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", NORM_SHAPES)
@pytest.mark.parametrize("affine", [False, True])
def test_rmsnorm(dtype, shape, affine):
    x = torch.randn(*shape, device="cuda", dtype=dtype)
    w = (torch.randn(shape[-1], device="cuda", dtype=dtype) * 0.5 + 1.0) if affine else None
    out = hpo_cl.rmsnorm(x, w, 1e-6)
    ref = F.rms_norm(x, (shape[-1],), w, 1e-6).cpu()
    torch.testing.assert_close(out, ref, **norm_tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SOFTMAX_SHAPES)
def test_softmax(dtype, shape):
    x = torch.randn(*shape, device="cuda", dtype=dtype) * 2
    out = hpo_cl.softmax(x)
    torch.testing.assert_close(out, F.softmax(x, dim=-1).cpu(), **softmax_tol(dtype))


def test_softmax_large_magnitude():
    x = torch.tensor([[1000.0, 0.0, -1000.0]], device="cuda")
    torch.testing.assert_close(hpo_cl.softmax(x), F.softmax(x, -1).cpu(),
                               **softmax_tol(torch.float32))


def test_3d_input():
    x = torch.randn(8, 16, 512, device="cuda")
    out = hpo_cl.layernorm(x, None, None, 1e-5)
    ref = F.layer_norm(x, (512,), None, None, 1e-5).cpu()
    torch.testing.assert_close(out, ref, **norm_tol(torch.float32))


def test_empty_batch():
    x = torch.empty(0, 128, device="cuda")
    assert hpo_cl.layernorm(x, None, None, 1e-5).shape == x.shape
    assert hpo_cl.rmsnorm(x, None, 1e-6).shape == x.shape
    assert hpo_cl.softmax(x).shape == x.shape


def test_non_contiguous_input_is_accepted():
    x = torch.randn(512, 64, device="cuda").T  # shape (64, 512), non-contiguous
    out = hpo_cl.layernorm(x, None, None, 1e-5)
    ref = F.layer_norm(x, (512,), None, None, 1e-5).cpu()
    torch.testing.assert_close(out, ref, **norm_tol(torch.float32))


def test_shape_mismatch_raises():
    a = torch.randn(8, device="cuda")
    b = torch.randn(9, device="cuda")
    with pytest.raises(ValueError, match="same shape"):
        hpo_cl.add(a, b)


def test_dtype_mismatch_raises():
    a = torch.randn(8, device="cuda")
    b = torch.randn(8, device="cuda", dtype=torch.float16)
    with pytest.raises(ValueError, match="same dtype"):
        hpo_cl.add(a, b)


def test_unsupported_dtype_raises():
    x = torch.randn(8, device="cuda", dtype=torch.float64)
    with pytest.raises(TypeError, match="unsupported dtype"):
        hpo_cl.silu(x)


def test_softmax_last_dim_only():
    x = torch.randn(8, 16, device="cuda")
    with pytest.raises(ValueError, match="last dimension"):
        hpo_cl.softmax(x, dim=0)
