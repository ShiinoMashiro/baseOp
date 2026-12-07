import torch

DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def eltwise_tol(dtype):
    if dtype == torch.float32:
        return dict(rtol=1e-5, atol=1e-5)
    if dtype == torch.float16:
        return dict(rtol=1e-3, atol=1e-3)
    return dict(rtol=2e-2, atol=1e-2)


def norm_tol(dtype):
    if dtype == torch.float32:
        return dict(rtol=1e-4, atol=1e-4)
    if dtype == torch.float16:
        return dict(rtol=2e-3, atol=1e-3)
    return dict(rtol=2e-2, atol=1e-2)


def softmax_tol(dtype):
    if dtype == torch.float32:
        return dict(rtol=1e-5, atol=1e-5)
    if dtype == torch.float16:
        return dict(rtol=2e-3, atol=1e-3)
    return dict(rtol=2e-2, atol=1e-2)
