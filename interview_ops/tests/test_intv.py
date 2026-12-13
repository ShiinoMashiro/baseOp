import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import intv  # noqa: E402

TOL = dict(rtol=1e-4, atol=1e-4)
GEMM_TOL = dict(rtol=1e-4, atol=1e-3)

SIZES = [0, 1, 3, 31, 1024, 4097, 1 << 20]


@pytest.mark.parametrize("n", SIZES)
def test_reduce_sum(n):
    x = torch.randn(n, device="cuda")
    torch.testing.assert_close(intv.reduce_sum(x), x.sum(), **TOL)
    torch.testing.assert_close(intv.reduce_sum_atomic(x), x.sum(), **TOL)


@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (17, 129), (1024, 1024), (2048, 37)])
def test_argmax_rows(shape):
    m, n = shape
    x = torch.randn(m, n, device="cuda")
    torch.testing.assert_close(intv.argmax_rows(x), x.argmax(dim=1))


def test_argmax_tie_returns_first_index():
    x = torch.tensor([[1.0, 3.0, 3.0, 2.0]], device="cuda")
    assert intv.argmax_rows(x).item() == 1


@pytest.mark.parametrize("n", SIZES + [(1 << 20) + 123])
def test_scan_inclusive(n):
    x = torch.randn(n, device="cuda")
    ref = torch.cumsum(x.double(), 0)
    torch.testing.assert_close(intv.scan_inclusive(x).double(), ref, rtol=1e-5, atol=2e-3)


@pytest.mark.parametrize("shape", [(1, 1), (3, 5), (33, 17), (1024, 1024), (2048, 37)])
def test_transpose(shape):
    x = torch.randn(*shape, device="cuda")
    ref = x.T.contiguous()
    torch.testing.assert_close(intv.transpose_naive(x), ref)
    torch.testing.assert_close(intv.transpose_tiled(x), ref)


@pytest.mark.parametrize("m,k", [(1, 4), (8, 7), (128, 4096), (4096, 128), (33, 1000)])
def test_gemv(m, k):
    a = torch.randn(m, k, device="cuda")
    x = torch.randn(k, device="cuda")
    torch.testing.assert_close(intv.gemv(a, x), a @ x, **GEMM_TOL)


@pytest.mark.parametrize("level", ["naive", "tiled", "reg"])
@pytest.mark.parametrize("shape", [(1, 3, 1), (16, 16, 16), (33, 65, 129), (256, 256, 256)])
def test_sgemm(level, shape):
    m, k, n = shape
    a = torch.randn(m, k, device="cuda")
    b = torch.randn(k, n, device="cuda")
    out = getattr(intv, f"sgemm_{level}")(a, b)
    torch.testing.assert_close(out, a @ b, **GEMM_TOL)


def test_sgemm_reg_large():
    m, k, n = 1024, 512, 768
    a = torch.randn(m, k, device="cuda")
    b = torch.randn(k, n, device="cuda")
    torch.testing.assert_close(intv.sgemm_reg(a, b), a @ b, **GEMM_TOL)


def test_sgemm_k_zero():
    a = torch.randn(8, 0, device="cuda")
    b = torch.randn(0, 8, device="cuda")
    torch.testing.assert_close(intv.sgemm_reg(a, b), torch.zeros(8, 8, device="cuda"))


def _rope_ref(x, cos, sin):
    batch, seq, heads, dim = x.shape
    half = dim // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    c = cos.view(1, seq, 1, half)
    s = sin.view(1, seq, 1, half)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


@pytest.mark.parametrize("shape", [(2, 8, 4, 64), (1, 5, 3, 6), (2, 128, 8, 128)])
def test_rope(shape):
    batch, seq, heads, dim = shape
    x = torch.randn(*shape, device="cuda")
    cos = torch.randn(seq, dim // 2, device="cuda")
    sin = torch.randn(seq, dim // 2, device="cuda")
    torch.testing.assert_close(intv.rope(x, cos, sin), _rope_ref(x, cos, sin),
                               rtol=1e-5, atol=1e-5)


def _attn_ref(q, k, v):
    hq, dim = q.shape
    hkv, seq, _ = k.shape
    group = hq // hkv
    kk = k.repeat_interleave(group, dim=0)
    vv = v.repeat_interleave(group, dim=0)
    scores = torch.einsum("hd,hsd->hs", q, kk) / math.sqrt(dim)
    p = torch.softmax(scores, dim=-1)
    return torch.einsum("hs,hsd->hd", p, vv)


@pytest.mark.parametrize("hq,hkv,s,dim", [
    (4, 4, 1, 64),      # MHA, single token
    (8, 2, 1024, 128),  # GQA
    (2, 1, 4096, 64),   # MQA, long context
])
def test_attention_decode(hq, hkv, s, dim):
    q = torch.randn(hq, dim, device="cuda")
    k = torch.randn(hkv, s, dim, device="cuda")
    v = torch.randn(hkv, s, dim, device="cuda")
    out = intv.attention_decode(q, k, v)
    torch.testing.assert_close(out, _attn_ref(q, k, v), rtol=2e-4, atol=2e-4)


def test_attention_gqa_divisibility():
    q = torch.randn(6, 32, device="cuda")
    k = torch.randn(4, 8, 32, device="cuda")
    with pytest.raises(RuntimeError, match="divisible"):
        intv.attention_decode(q, k, k)


def test_rope_requires_even_dim():
    x = torch.randn(1, 4, 2, 7, device="cuda")
    cos = torch.randn(4, 3, device="cuda")
    with pytest.raises(RuntimeError, match="even"):
        intv.rope(x, cos, cos)


def test_dtype_guard():
    x = torch.randn(8, device="cuda", dtype=torch.float16)
    with pytest.raises(RuntimeError, match="float32"):
        intv.reduce_sum(x)


def test_contiguous_guard():
    x = torch.randn(8, 8, device="cuda").T
    with pytest.raises(RuntimeError, match="contiguous"):
        intv.transpose_tiled(x)


def test_shape_guard():
    a = torch.randn(8, 4, device="cuda")
    b = torch.randn(5, 4, device="cuda")
    with pytest.raises(RuntimeError, match="must equal"):
        intv.sgemm_reg(a, b)
