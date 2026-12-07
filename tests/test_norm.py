import pytest
import torch
import torch.nn.functional as F

import hpo
from util import DTYPES, norm_tol

# Cover the shape families that matter for LLMs:
#   * m >> n  (per-token norms, small hidden: 16384 x 32)
#   * m ~  n  (square)
#   * m << n  (few very long rows: 32 x 16384)
#   * odd widths -> scalar fallback; non power-of-two widths; empty batch.
NORM_SHAPES = [
    (1, 32),
    (4, 1),
    (7, 33),
    (13, 37),
    (33, 128),
    (128, 512),
    (16384, 32),
    (32, 16384),
    (4096, 4096),
    (1024, 8192),
]


def _affine(dtype, n, device="cuda"):
    w = torch.randn(n, device=device, dtype=dtype) * 0.5 + 1.0
    b = torch.randn(n, device=device, dtype=dtype) * 0.1
    return w, b


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", NORM_SHAPES)
@pytest.mark.parametrize("affine", [False, True])
def test_layernorm(dtype, shape, affine):
    x = torch.randn(*shape, device="cuda", dtype=dtype)
    w, b = _affine(dtype, shape[-1]) if affine else (None, None)
    out = hpo.layernorm(x, w, b, 1e-5)
    ref = F.layer_norm(x, (shape[-1],), w, b, 1e-5)
    torch.testing.assert_close(out, ref, **norm_tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", NORM_SHAPES)
@pytest.mark.parametrize("affine", [False, True])
def test_rmsnorm(dtype, shape, affine):
    x = torch.randn(*shape, device="cuda", dtype=dtype)
    w = _affine(dtype, shape[-1])[0] if affine else None
    out = hpo.rmsnorm(x, w, 1e-6)
    ref = F.rms_norm(x, (shape[-1],), w, 1e-6)
    torch.testing.assert_close(out, ref, **norm_tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_layernorm_3d_input(dtype):
    x = torch.randn(8, 16, 512, device="cuda", dtype=dtype)
    out = hpo.layernorm(x, None, None, 1e-5)
    ref = F.layer_norm(x, (512,), None, None, 1e-5)
    torch.testing.assert_close(out, ref, **norm_tol(dtype))


def test_empty_batch():
    x = torch.empty(0, 128, device="cuda", dtype=torch.float32)
    assert hpo.layernorm(x, None, None, 1e-5).shape == x.shape
    assert hpo.rmsnorm(x, None, 1e-6).shape == x.shape


def test_non_contiguous_raises():
    x = torch.randn(32, 64, device="cuda").T
    with pytest.raises(RuntimeError, match="contiguous"):
        hpo.layernorm(x, None, None, 1e-5)


def test_affine_shape_mismatch_raises():
    x = torch.randn(8, 64, device="cuda")
    w = torch.randn(65, device="cuda")
    with pytest.raises(RuntimeError, match="elements"):
        hpo.layernorm(x, w, None, 1e-5)


def test_layernorm_module_matches_torch():
    x = torch.randn(64, 512, device="cuda")
    mod = hpo.LayerNorm(512).cuda()
    ref = torch.nn.LayerNorm(512).cuda()
    with torch.no_grad():
        mod.weight.copy_(ref.weight)
        mod.bias.copy_(ref.bias)
    torch.testing.assert_close(mod(x), ref(x), **norm_tol(torch.float32))


def test_rmsnorm_module_matches_reference():
    x = torch.randn(64, 512, device="cuda")
    mod = hpo.RMSNorm(512).cuda()
    with torch.no_grad():
        mod.weight.normal_()
    ref = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * mod.weight
    torch.testing.assert_close(mod(x), ref, **norm_tol(torch.float32))


def test_non_default_stream():
    x = torch.randn(128, 1024, device="cuda")
    w = torch.randn(1024, device="cuda")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        y = hpo.layernorm(x, w, None, 1e-5)
    torch.cuda.synchronize()
    ref = F.layer_norm(x, (1024,), w, None, 1e-5)
    torch.testing.assert_close(y, ref, **norm_tol(torch.float32))
