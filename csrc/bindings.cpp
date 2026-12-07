// pybind11 bindings: thin torch wrappers around the raw-pointer launchers.
#include <torch/extension.h>

#include <c10/cuda/CUDAStream.h>

#include <optional>

#include "host.h"

namespace {

hpo::DType to_hpo_dtype(at::ScalarType t) {
  switch (t) {
    case at::kFloat:
      return hpo::DType::kFloat;
    case at::kHalf:
      return hpo::DType::kHalf;
    case at::kBFloat16:
      return hpo::DType::kBFloat16;
    default:
      TORCH_CHECK(false, "hpo: unsupported dtype ", t, " (expected float32/float16/bfloat16)");
  }
}

void check_tensor(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

torch::Tensor binary(torch::Tensor a, torch::Tensor b, int op) {
  check_tensor(a, "a");
  check_tensor(b, "b");
  TORCH_CHECK(a.scalar_type() == b.scalar_type(), "a and b must have the same dtype");
  TORCH_CHECK(a.sizes().equals(b.sizes()), "a and b must have the same shape");
  auto c = torch::empty_like(a);
  if (a.numel() == 0) return c;
  hpo::eltwise_binary(to_hpo_dtype(a.scalar_type()), a.data_ptr(), b.data_ptr(), c.data_ptr(),
                      a.numel(), op, at::cuda::getCurrentCUDAStream());
  return c;
}

torch::Tensor add(torch::Tensor a, torch::Tensor b) { return binary(a, b, 0); }
torch::Tensor mul(torch::Tensor a, torch::Tensor b) { return binary(a, b, 1); }

torch::Tensor silu(torch::Tensor x) {
  check_tensor(x, "x");
  auto y = torch::empty_like(x);
  if (x.numel() == 0) return y;
  hpo::eltwise_silu(to_hpo_dtype(x.scalar_type()), x.data_ptr(), y.data_ptr(), x.numel(),
                    at::cuda::getCurrentCUDAStream());
  return y;
}

void check_affine(const std::optional<torch::Tensor>& p, const torch::Tensor& x, int64_t n,
                  const char* name) {
  if (!p.has_value()) return;
  check_tensor(*p, name);
  TORCH_CHECK(p->scalar_type() == x.scalar_type(), name, " must have the same dtype as x");
  TORCH_CHECK(p->numel() == n, name, " must have ", n, " elements (got ", p->numel(), ")");
}

std::pair<int64_t, int64_t> rows_and_width(const torch::Tensor& x) {
  TORCH_CHECK(x.dim() >= 1, "x must have at least one dimension");
  const int64_t n = x.size(-1);
  const int64_t m = n == 0 ? 0 : x.numel() / n;
  return {m, n};
}

torch::Tensor layernorm(torch::Tensor x, std::optional<torch::Tensor> weight,
                        std::optional<torch::Tensor> bias, double eps) {
  check_tensor(x, "x");
  auto [m, n] = rows_and_width(x);
  auto y = torch::empty_like(x);
  if (x.numel() == 0) return y;
  check_affine(weight, x, n, "weight");
  check_affine(bias, x, n, "bias");
  const void* w = weight.has_value() ? weight->data_ptr() : nullptr;
  const void* b = bias.has_value() ? bias->data_ptr() : nullptr;
  hpo::layernorm_forward(to_hpo_dtype(x.scalar_type()), x.data_ptr(), y.data_ptr(), w, b, m, n,
                         static_cast<float>(eps), at::cuda::getCurrentCUDAStream());
  return y;
}

torch::Tensor rmsnorm(torch::Tensor x, std::optional<torch::Tensor> weight, double eps) {
  check_tensor(x, "x");
  auto [m, n] = rows_and_width(x);
  auto y = torch::empty_like(x);
  if (x.numel() == 0) return y;
  check_affine(weight, x, n, "weight");
  const void* w = weight.has_value() ? weight->data_ptr() : nullptr;
  hpo::rmsnorm_forward(to_hpo_dtype(x.scalar_type()), x.data_ptr(), y.data_ptr(), w, m, n,
                       static_cast<float>(eps), at::cuda::getCurrentCUDAStream());
  return y;
}

torch::Tensor softmax(torch::Tensor x, int64_t dim) {
  check_tensor(x, "x");
  TORCH_CHECK(x.dim() >= 1, "x must have at least one dimension");
  const int64_t d = dim < 0 ? dim + x.dim() : dim;
  TORCH_CHECK(d == x.dim() - 1, "softmax kernel only supports the last dimension");
  auto [m, n] = rows_and_width(x);
  auto y = torch::empty_like(x);
  if (x.numel() == 0) return y;
  hpo::softmax_forward(to_hpo_dtype(x.scalar_type()), x.data_ptr(), y.data_ptr(), m, n,
                       at::cuda::getCurrentCUDAStream());
  return y;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "hpo: high-performance element-wise / normalization CUDA kernels";
  m.def("add", &add, "element-wise add (fp32/fp16/bf16)");
  m.def("mul", &mul, "element-wise multiply (fp32/fp16/bf16)");
  m.def("silu", &silu, "element-wise SiLU (fp32/fp16/bf16)");
  m.def("layernorm", &layernorm, "LayerNorm over the last dimension",
        py::arg("x"), py::arg("weight") = py::none(), py::arg("bias") = py::none(),
        py::arg("eps") = 1e-5);
  m.def("rmsnorm", &rmsnorm, "RMSNorm over the last dimension", py::arg("x"),
        py::arg("weight") = py::none(), py::arg("eps") = 1e-6);
  m.def("softmax", &softmax, "softmax over the last dimension", py::arg("x"),
        py::arg("dim") = -1);
}
