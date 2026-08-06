#include <torch/extension.h>

#include <cmath>

void update_linear_memory_cuda(
    torch::Tensor& matrix,
    torch::Tensor& normalizer,
    const torch::Tensor& key,
    const torch::Tensor& value);

torch::Tensor read_linear_memory_cuda(
    const torch::Tensor& query,
    const torch::Tensor& matrix,
    const torch::Tensor& normalizer,
    double epsilon);

torch::Tensor mix_linear_memory_cuda(
    const torch::Tensor& exact_output,
    const torch::Tensor& query,
    const torch::Tensor& matrix,
    const torch::Tensor& normalizer,
    const torch::Tensor& memory_weight,
    double epsilon);
namespace {

constexpr int kHeadDim = 128;


void check_state(
    const torch::Tensor& matrix,
    const torch::Tensor& normalizer) {
  TORCH_CHECK(matrix.is_cuda(), "memory matrix must be CUDA");
  TORCH_CHECK(normalizer.is_cuda(), "memory normalizer must be CUDA");
  TORCH_CHECK(matrix.is_contiguous(), "memory matrix must be contiguous");
  TORCH_CHECK(
      normalizer.is_contiguous(), "memory normalizer must be contiguous");
  TORCH_CHECK(matrix.scalar_type() == at::kFloat, "matrix must be float32");
  TORCH_CHECK(
      normalizer.scalar_type() == at::kFloat,
      "normalizer must be float32");
  TORCH_CHECK(
      matrix.dim() == 3 && matrix.size(1) == kHeadDim &&
          matrix.size(2) == kHeadDim,
      "matrix must have shape [kv_heads, 128, 128]");
  TORCH_CHECK(
      normalizer.dim() == 2 && normalizer.size(0) == matrix.size(0) &&
          normalizer.size(1) == kHeadDim,
      "normalizer must have shape [kv_heads, 128]");
  TORCH_CHECK(
      matrix.get_device() == normalizer.get_device(),
      "state tensors must share one GPU");
}

void update_linear_memory(
    torch::Tensor matrix,
    torch::Tensor normalizer,
    const torch::Tensor& key,
    const torch::Tensor& value) {
  check_state(matrix, normalizer);
  TORCH_CHECK(key.is_cuda() && value.is_cuda(), "K/V must be CUDA");
  TORCH_CHECK(key.is_contiguous(), "key must be contiguous");
  TORCH_CHECK(value.is_contiguous(), "value must be contiguous");
  TORCH_CHECK(
      key.dim() == 3 && key.size(0) > 0 &&
          key.size(1) == matrix.size(0) && key.size(2) == kHeadDim,
      "key must have shape [tokens, kv_heads, 128]");
  TORCH_CHECK(value.sizes() == key.sizes(), "value shape must match key");
  TORCH_CHECK(
      key.scalar_type() == at::kHalf || key.scalar_type() == at::kBFloat16,
      "K/V must use float16 or bfloat16");
  TORCH_CHECK(
      value.scalar_type() == key.scalar_type(), "K/V dtypes must match");
  TORCH_CHECK(
      key.get_device() == matrix.get_device() &&
          value.get_device() == matrix.get_device(),
      "K/V and state must share one GPU");
  update_linear_memory_cuda(matrix, normalizer, key, value);
}

torch::Tensor read_linear_memory(
    const torch::Tensor& query,
    const torch::Tensor& matrix,
    const torch::Tensor& normalizer,
    double epsilon) {
  check_state(matrix, normalizer);
  TORCH_CHECK(query.is_cuda(), "query must be CUDA");
  TORCH_CHECK(query.is_contiguous(), "query must be contiguous");
  TORCH_CHECK(
      query.dim() == 3 && query.size(0) == 1 &&
          query.size(2) == kHeadDim,
      "query must have shape [1, query_heads, 128]");
  TORCH_CHECK(
      query.size(1) % matrix.size(0) == 0,
      "query_heads must be divisible by kv_heads");
  TORCH_CHECK(
      query.scalar_type() == at::kHalf ||
          query.scalar_type() == at::kBFloat16,
      "query must use float16 or bfloat16");
  TORCH_CHECK(
      query.get_device() == matrix.get_device(),
      "query and state must share one GPU");
  TORCH_CHECK(
      std::isfinite(epsilon) && epsilon > 0.0,
      "epsilon must be finite and positive");
  return read_linear_memory_cuda(query, matrix, normalizer, epsilon);
}

torch::Tensor mix_linear_memory(
    const torch::Tensor& exact_output,
    const torch::Tensor& query,
    const torch::Tensor& matrix,
    const torch::Tensor& normalizer,
    const torch::Tensor& memory_weight,
    double epsilon) {
  check_state(matrix, normalizer);
  TORCH_CHECK(query.is_cuda(), "query must be CUDA");
  TORCH_CHECK(query.is_contiguous(), "query must be contiguous");
  TORCH_CHECK(
      query.dim() == 3 && query.size(0) == 1 &&
          query.size(2) == kHeadDim,
      "query must have shape [1, query_heads, 128]");
  TORCH_CHECK(
      query.size(1) % matrix.size(0) == 0,
      "query_heads must be divisible by kv_heads");
  TORCH_CHECK(
      query.scalar_type() == at::kHalf ||
          query.scalar_type() == at::kBFloat16,
      "query must use float16 or bfloat16");
  TORCH_CHECK(
      exact_output.sizes() == query.sizes() &&
          exact_output.scalar_type() == query.scalar_type(),
      "exact output must match query shape and dtype");
  TORCH_CHECK(
      exact_output.is_cuda() && exact_output.is_contiguous(),
      "exact output must be contiguous CUDA");
  TORCH_CHECK(
      memory_weight.is_cuda() && memory_weight.is_contiguous() &&
          memory_weight.scalar_type() == at::kFloat &&
          memory_weight.dim() == 1 &&
          memory_weight.size(0) == query.size(1),
      "memory weight must be contiguous float32 [query_heads]");
  TORCH_CHECK(
      query.get_device() == matrix.get_device() &&
          exact_output.get_device() == matrix.get_device() &&
          memory_weight.get_device() == matrix.get_device(),
      "all inputs must share one GPU");
  TORCH_CHECK(
      std::isfinite(epsilon) && epsilon > 0.0,
      "epsilon must be finite and positive");
  return mix_linear_memory_cuda(
      exact_output,
      query,
      matrix,
      normalizer,
      memory_weight,
      epsilon);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "update_linear_memory",
      &update_linear_memory,
      "Update hybrid linear memory in place (CUDA)");
  module.def(
      "read_linear_memory",
      &read_linear_memory,
      "Read hybrid linear memory (CUDA)",
      py::arg("query"),
      py::arg("matrix"),
      py::arg("normalizer"),
      py::arg("epsilon") = 1e-6);
  module.def(
      "mix_linear_memory",
      &mix_linear_memory,
      "Read and mix hybrid linear memory (CUDA)",
      py::arg("exact_output"),
      py::arg("query"),
      py::arg("matrix"),
      py::arg("normalizer"),
      py::arg("memory_weight"),
      py::arg("epsilon") = 1e-6);
}
