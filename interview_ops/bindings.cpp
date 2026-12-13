// pybind11 bindings for the interview-style operators.
#include <torch/extension.h>

#include <c10/cuda/CUDAStream.h>

#include "intv_host.h"

namespace {

void check_float_cuda(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.scalar_type() == at::kFloat, name, " must be float32");
}

torch::Tensor reduce_sum(torch::Tensor x) {
  check_float_cuda(x, "x");
  const int64_t n = x.numel();
  auto out = torch::empty({}, x.options());
  if (n == 0) {
    out.zero_();
    return out;
  }
  const int blocks = intv::reduce_blocks(n);
  auto partial = torch::empty({blocks}, x.options());
  intv::reduce_sum_launch(x.data_ptr<float>(), partial.data_ptr<float>(), out.data_ptr<float>(), n,
                          blocks, at::cuda::getCurrentCUDAStream());
  return out;
}

torch::Tensor reduce_sum_atomic(torch::Tensor x) {
  check_float_cuda(x, "x");
  const int64_t n = x.numel();
  auto out = torch::empty({}, x.options());
  if (n == 0) {
    out.zero_();
    return out;
  }
  intv::reduce_sum_atomic_launch(x.data_ptr<float>(), out.data_ptr<float>(), n,
                                 at::cuda::getCurrentCUDAStream());
  return out;
}

torch::Tensor argmax_rows(torch::Tensor x) {
  check_float_cuda(x, "x");
  TORCH_CHECK(x.dim() == 2, "x must be 2D [M, N]");
  TORCH_CHECK(x.size(1) > 0, "N must be positive");
  auto out = torch::empty({x.size(0)}, x.options().dtype(at::kLong));
  if (x.numel() == 0) return out;
  intv::argmax_rows_launch(x.data_ptr<float>(), out.data_ptr<int64_t>(), x.size(0), x.size(1),
                           at::cuda::getCurrentCUDAStream());
  return out;
}

torch::Tensor scan_inclusive(torch::Tensor x) {
  check_float_cuda(x, "x");
  const int64_t n = x.numel();
  auto y = torch::empty_like(x);
  if (n == 0) return y;
  const int blocks = intv::scan_blocks(n);
  auto partials = torch::empty({blocks}, x.options());
  auto carry = torch::empty({1}, x.options());
  intv::scan_inclusive_launch(x.data_ptr<float>(), y.data_ptr<float>(),
                              partials.data_ptr<float>(), carry.data_ptr<float>(), n, blocks,
                              at::cuda::getCurrentCUDAStream());
  return y;
}

torch::Tensor transpose(torch::Tensor x, bool tiled) {
  check_float_cuda(x, "x");
  TORCH_CHECK(x.dim() == 2, "x must be 2D");
  const int h = static_cast<int>(x.size(0));
  const int w = static_cast<int>(x.size(1));
  auto out = torch::empty({w, h}, x.options());
  if (x.numel() == 0) return out;
  auto stream = at::cuda::getCurrentCUDAStream();
  if (tiled) {
    intv::transpose_tiled_launch(x.data_ptr<float>(), out.data_ptr<float>(), w, h, stream);
  } else {
    intv::transpose_naive_launch(x.data_ptr<float>(), out.data_ptr<float>(), w, h, stream);
  }
  return out;
}

torch::Tensor gemv(torch::Tensor a, torch::Tensor x) {
  check_float_cuda(a, "a");
  check_float_cuda(x, "x");
  TORCH_CHECK(a.dim() == 2 && x.dim() == 1, "expected A [M, K] and x [K]");
  TORCH_CHECK(a.size(1) == x.size(0), "A.size(1) must equal x.size(0)");
  auto out = torch::empty({a.size(0)}, a.options());
  if (a.numel() == 0) return out;
  intv::gemv_launch(a.data_ptr<float>(), x.data_ptr<float>(), out.data_ptr<float>(),
                    static_cast<int>(a.size(0)), static_cast<int>(a.size(1)),
                    at::cuda::getCurrentCUDAStream());
  return out;
}

torch::Tensor sgemm(torch::Tensor a, torch::Tensor b, int level) {
  check_float_cuda(a, "a");
  check_float_cuda(b, "b");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "expected A [M, K] and B [K, N]");
  TORCH_CHECK(a.size(1) == b.size(0), "A.size(1) must equal B.size(0)");
  const int m = static_cast<int>(a.size(0));
  const int k = static_cast<int>(a.size(1));
  const int n = static_cast<int>(b.size(1));
  auto c = torch::empty({a.size(0), b.size(1)}, a.options());
  if (c.numel() == 0 || k == 0) {
    c.zero_();
    return c;
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  if (level == 0) {
    intv::sgemm_naive_launch(a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), m, n, k,
                             stream);
  } else if (level == 1) {
    intv::sgemm_tiled_launch(a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), m, n, k,
                             stream);
  } else {
    intv::sgemm_reg_launch(a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), m, n, k,
                           stream);
  }
  return c;
}

torch::Tensor rope(torch::Tensor x, torch::Tensor cos, torch::Tensor sin) {
  check_float_cuda(x, "x");
  check_float_cuda(cos, "cos");
  check_float_cuda(sin, "sin");
  TORCH_CHECK(x.dim() == 4, "x must be [B, S, H, D]");
  const int batch = static_cast<int>(x.size(0));
  const int seq = static_cast<int>(x.size(1));
  const int heads = static_cast<int>(x.size(2));
  const int dim = static_cast<int>(x.size(3));
  TORCH_CHECK(dim % 2 == 0, "D must be even");
  TORCH_CHECK(cos.dim() == 2 && sin.dim() == 2, "cos/sin must be [S, D/2]");
  TORCH_CHECK(cos.size(0) == seq && cos.size(1) == dim / 2, "cos shape must be [S, D/2]");
  TORCH_CHECK(sin.sizes().equals(cos.sizes()), "sin shape must match cos");
  auto y = torch::empty_like(x);
  if (x.numel() == 0) return y;
  intv::rope_launch(x.data_ptr<float>(), cos.data_ptr<float>(), sin.data_ptr<float>(),
                    y.data_ptr<float>(), batch, seq, heads, dim,
                    at::cuda::getCurrentCUDAStream());
  return y;
}

torch::Tensor attention_decode(torch::Tensor q, torch::Tensor k, torch::Tensor v) {
  check_float_cuda(q, "q");
  check_float_cuda(k, "k");
  check_float_cuda(v, "v");
  TORCH_CHECK(q.dim() == 2, "q must be [Hq, D]");
  TORCH_CHECK(k.dim() == 3 && v.dim() == 3, "k/v must be [Hkv, S, D]");
  const int hq = static_cast<int>(q.size(0));
  const int dim = static_cast<int>(q.size(1));
  const int hkv = static_cast<int>(k.size(0));
  const int seq = static_cast<int>(k.size(1));
  TORCH_CHECK(k.size(2) == dim && v.sizes().equals(k.sizes()), "k/v shape mismatch");
  TORCH_CHECK(hq % hkv == 0, "Hq must be divisible by Hkv (GQA)");
  const size_t smem = (static_cast<size_t>(dim) + seq) * sizeof(float);
  TORCH_CHECK(smem <= 96 * 1024, "D + S too large for the shared-memory score buffer");
  auto out = torch::empty({q.size(0), q.size(1)}, q.options());
  intv::attention_decode_launch(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
                                out.data_ptr<float>(), hq, hkv, seq, dim,
                                at::cuda::getCurrentCUDAStream());
  return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "Interview-style operator implementations (fp32)";
  m.def("reduce_sum", &reduce_sum, "flat sum (two-pass)");
  m.def("reduce_sum_atomic", &reduce_sum_atomic, "flat sum (block reduce + atomicAdd)");
  m.def("argmax_rows", &argmax_rows, "row-wise argmax, first index wins ties");
  m.def("scan_inclusive", &scan_inclusive, "inclusive prefix sum (three-kernel Hillis-Steele)");
  m.def("transpose_naive", &transpose, "naive transpose", py::arg("x"), py::arg("tiled") = false);
  m.def("transpose_tiled", &transpose, "shared-memory tiled transpose", py::arg("x"),
        py::arg("tiled") = true);
  m.def("gemv", &gemv, "y = A x (warp per row)");
  m.def("sgemm_naive", &sgemm, "SGEMM level 0", py::arg("a"), py::arg("b"), py::arg("level") = 0);
  m.def("sgemm_tiled", &sgemm, "SGEMM 32x32 shared tiles", py::arg("a"), py::arg("b"),
        py::arg("level") = 1);
  m.def("sgemm_reg", &sgemm, "SGEMM 64x64 block / 4x4 register tiles", py::arg("a"), py::arg("b"),
        py::arg("level") = 2);
  m.def("rope", &rope, "GPT-NeoX style rotary embedding, x [B,S,H,D]");
  m.def("attention_decode", &attention_decode,
        "single-query decode attention with KV cache + GQA");
}
