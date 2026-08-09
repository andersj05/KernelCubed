#include <torch/extension.h>

#include <cmath>

constexpr int kMaximumPartitions = 64;
constexpr int kStateSize = 130;

torch::Tensor qwen_decode_attention_cuda(
    const torch::Tensor& query,
    const torch::Tensor& key_cache,
    const torch::Tensor& value_cache,
    const torch::Tensor& workspace,
    double scale,
    int64_t sequence_length,
    int64_t sink_tokens,
    int64_t recent_start);

torch::Tensor qwen_decode_attention(
    const torch::Tensor& query,
    const torch::Tensor& key_cache,
    const torch::Tensor& value_cache,
    const torch::Tensor& workspace,
    double scale,
    int64_t sequence_length = -1,
    int64_t sink_tokens = 0,
    int64_t recent_start = 0) {
  TORCH_CHECK(query.is_cuda(), "query must be a CUDA tensor");
  TORCH_CHECK(key_cache.is_cuda(), "key_cache must be a CUDA tensor");
  TORCH_CHECK(value_cache.is_cuda(), "value_cache must be a CUDA tensor");
  TORCH_CHECK(workspace.is_cuda(), "workspace must be a CUDA tensor");
  TORCH_CHECK(query.is_contiguous(), "query must be contiguous");
  TORCH_CHECK(workspace.is_contiguous(), "workspace must be contiguous");
  TORCH_CHECK(
      query.dim() == 3, "query must have shape [1, query_heads, 128]");
  TORCH_CHECK(
      key_cache.dim() == 3,
      "key_cache must have shape [tokens, kv_heads, 128]");
  TORCH_CHECK(
      value_cache.dim() == 3,
      "value_cache must have shape [tokens, kv_heads, 128]");
  TORCH_CHECK(
      key_cache.stride(2) == 1 && value_cache.stride(2) == 1,
      "the final K/V cache dimension must be contiguous");

  TORCH_CHECK(query.size(0) == 1, "only single-token decode is supported");
  TORCH_CHECK(query.size(2) == 128, "this prototype requires head_dim=128");
  TORCH_CHECK(
      key_cache.sizes() == value_cache.sizes(),
      "key and value cache shapes must match");
  TORCH_CHECK(
      key_cache.size(0) > 0, "KV cache must contain at least one token");
  TORCH_CHECK(
      key_cache.size(2) == 128, "this prototype requires head_dim=128");
  TORCH_CHECK(
      query.size(1) % key_cache.size(1) == 0,
      "query_heads must be divisible by kv_heads");
  TORCH_CHECK(
      query.size(1) == 2 * key_cache.size(1),
      "this Qwen prototype requires two query heads per KV head");
  TORCH_CHECK(
      query.scalar_type() == key_cache.scalar_type(),
      "query and key cache dtypes must match");
  TORCH_CHECK(
      query.scalar_type() == value_cache.scalar_type(),
      "query and value cache dtypes must match");
  TORCH_CHECK(
      query.scalar_type() == at::ScalarType::Half ||
          query.scalar_type() == at::ScalarType::BFloat16,
      "only float16 and bfloat16 are supported");
  TORCH_CHECK(
      query.get_device() == key_cache.get_device() &&
          query.get_device() == value_cache.get_device(),
      "query, key cache, and value cache must be on the same GPU");
  TORCH_CHECK(
      workspace.get_device() == query.get_device(),
      "workspace must be on the same GPU as the inputs");
  TORCH_CHECK(
      workspace.scalar_type() == at::ScalarType::Float,
      "workspace must use float32");
  TORCH_CHECK(
      workspace.dim() == 3 &&
          workspace.size(0) >= kMaximumPartitions &&
          workspace.size(1) == query.size(1) &&
          workspace.size(2) == kStateSize,
      "workspace must have shape [at least 64, query_heads, 130]");
  TORCH_CHECK(
      std::isfinite(scale) && scale > 0.0,
      "scale must be finite and positive");

  if (sequence_length < 0) {
    sequence_length = key_cache.size(0);
  }
  TORCH_CHECK(
      sequence_length > 0 && sequence_length <= key_cache.size(0),
      "logical sequence length must fit inside the physical KV cache");
  TORCH_CHECK(
      sink_tokens >= 0 && sink_tokens <= sequence_length,
      "sink token count must fit inside the logical sequence");
  const int64_t recent_capacity = key_cache.size(0) - sink_tokens;
  TORCH_CHECK(
      recent_start >= 0 &&
          (recent_capacity == 0 ? recent_start == 0
                                : recent_start < recent_capacity),
      "recent ring start must fit inside the recent cache capacity");

  return qwen_decode_attention_cuda(
      query,
      key_cache,
      value_cache,
      workspace,
      scale,
      sequence_length,
      sink_tokens,
      recent_start);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "decode_attention",
      &qwen_decode_attention,
      "Qwen head_dim=128 grouped-query decode attention (CUDA)",
      py::arg("query"),
      py::arg("key_cache"),
      py::arg("value_cache"),
      py::arg("workspace"),
      py::arg("scale"),
      py::arg("sequence_length") = -1,
      py::arg("sink_tokens") = 0,
      py::arg("recent_start") = 0);
}
