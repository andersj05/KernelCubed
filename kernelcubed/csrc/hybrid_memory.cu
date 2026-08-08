#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cuda.h>
#include <cuda_runtime.h>

namespace {

constexpr int kHeadDim = 128;
constexpr int kStateValues = kHeadDim * kHeadDim;
constexpr int kChunkUpdateTiles = 16;
constexpr int kChunkUpdateTileValues =
    kStateValues / kChunkUpdateTiles;
constexpr int kTieredPartialValues = kHeadDim + 1;

__device__ __forceinline__ float positive_feature(float value) {
  return value >= 0.0f ? value + 1.0f : __expf(value);
}

__device__ __forceinline__ float sigmoid(float value) {
  return 1.0f / (1.0f + __expf(-value));
}

template <typename scalar_t>
__global__ void update_linear_memory_kernel(
    float* __restrict__ matrix,
    float* __restrict__ normalizer,
    const scalar_t* __restrict__ key,
    const scalar_t* __restrict__ value,
    int tokens,
    int kv_heads,
    int key_token_stride,
    int key_head_stride,
    int value_token_stride,
    int value_head_stride) {
  const int kv_head = blockIdx.x;
  const int thread = threadIdx.x;

  for (int index = thread; index < kStateValues; index += blockDim.x) {
    const int feature = index / kHeadDim;
    const int dimension = index % kHeadDim;
    float delta = 0.0f;
    for (int token = 0; token < tokens; ++token) {
      const int key_base =
          token * key_token_stride + kv_head * key_head_stride;
      const int value_base =
          token * value_token_stride + kv_head * value_head_stride;
      const float key_feature = positive_feature(
          static_cast<float>(key[key_base + feature]));
      delta += key_feature *
          static_cast<float>(value[value_base + dimension]);
    }
    matrix[kv_head * kStateValues + index] += delta;
  }

  if (thread < kHeadDim) {
    float delta = 0.0f;
    for (int token = 0; token < tokens; ++token) {
      const int key_base =
          token * key_token_stride + kv_head * key_head_stride;
      delta += positive_feature(static_cast<float>(key[key_base + thread]));
    }
    normalizer[kv_head * kHeadDim + thread] += delta;
  }
}

template <typename scalar_t>
__global__ void update_linear_memory_tiled_kernel(
    float* __restrict__ matrix,
    float* __restrict__ normalizer,
    const scalar_t* __restrict__ key,
    const scalar_t* __restrict__ value,
    int tokens,
    int kv_heads,
    int key_token_stride,
    int key_head_stride,
    int value_token_stride,
    int value_head_stride) {
  const int kv_head = blockIdx.x;
  const int tile = blockIdx.y;
  const int thread = threadIdx.x;
  const int tile_start = tile * kChunkUpdateTileValues;
  const int tile_end = tile_start + kChunkUpdateTileValues;

  for (
      int index = tile_start + thread;
      index < tile_end;
      index += blockDim.x) {
    const int feature = index / kHeadDim;
    const int dimension = index % kHeadDim;
    float delta = 0.0f;
    for (int token = 0; token < tokens; ++token) {
      const int key_base =
          token * key_token_stride + kv_head * key_head_stride;
      const int value_base =
          token * value_token_stride + kv_head * value_head_stride;
      const float key_feature = positive_feature(
          static_cast<float>(key[key_base + feature]));
      delta += key_feature *
          static_cast<float>(value[value_base + dimension]);
    }
    matrix[kv_head * kStateValues + index] += delta;
  }

  if (tile == 0 && thread < kHeadDim) {
    float delta = 0.0f;
    for (int token = 0; token < tokens; ++token) {
      const int key_base =
          token * key_token_stride + kv_head * key_head_stride;
      delta += positive_feature(static_cast<float>(key[key_base + thread]));
    }
    normalizer[kv_head * kHeadDim + thread] += delta;
  }
}

template <typename scalar_t>
__global__ void read_linear_memory_kernel(
    const scalar_t* __restrict__ query,
    const float* __restrict__ matrix,
    const float* __restrict__ normalizer,
    const scalar_t* __restrict__ exact_output,
    const float* __restrict__ memory_weight,
    scalar_t* __restrict__ output,
    int query_heads,
    int kv_heads,
    float epsilon) {
  __shared__ float denominator_parts[kHeadDim];
  const int query_head = blockIdx.x;
  const int dimension = threadIdx.x;
  const int group_size = query_heads / kv_heads;
  const int kv_head = query_head / group_size;
  const int query_base = query_head * kHeadDim;
  const int normalizer_base = kv_head * kHeadDim;
  const int matrix_base = kv_head * kStateValues;

  const float query_feature = positive_feature(
      static_cast<float>(query[query_base + dimension]));
  denominator_parts[dimension] =
      query_feature * normalizer[normalizer_base + dimension];
  __syncthreads();

  for (int offset = kHeadDim / 2; offset > 0; offset /= 2) {
    if (dimension < offset) {
      denominator_parts[dimension] += denominator_parts[dimension + offset];
    }
    __syncthreads();
  }

  float numerator = 0.0f;
#pragma unroll
  for (int feature = 0; feature < kHeadDim; ++feature) {
    const float feature_value = positive_feature(
        static_cast<float>(query[query_base + feature]));
    numerator += feature_value *
        matrix[matrix_base + feature * kHeadDim + dimension];
  }
  const float denominator = fmaxf(denominator_parts[0], epsilon);
  float result = numerator / denominator;
  if (memory_weight != nullptr) {
    const float exact = static_cast<float>(
        exact_output[query_base + dimension]);
    result = fmaf(memory_weight[query_head], result - exact, exact);
  }
  output[query_base + dimension] = static_cast<scalar_t>(result);
}


template <typename scalar_t>
__global__ void read_tiered_memory_partials_kernel(
    const scalar_t* __restrict__ query,
    const float* __restrict__ matrices,
    const float* __restrict__ normalizers,
    const int* __restrict__ active_slots,
    const float* __restrict__ bank_gate_logits,
    float* __restrict__ partials,
    int query_heads,
    int kv_heads) {
  __shared__ float query_features[kHeadDim];
  __shared__ float denominator_parts[kHeadDim];
  __shared__ float bank_weight;

  const int query_head = blockIdx.x;
  const int bank = blockIdx.y;
  const int dimension = threadIdx.x;
  const int group_size = query_heads / kv_heads;
  const int kv_head = query_head / group_size;
  const int slot = active_slots[bank];
  const int query_base = query_head * kHeadDim;
  const int normalizer_base =
      (slot * kv_heads + kv_head) * kHeadDim;
  const int matrix_base =
      (slot * kv_heads + kv_head) * kStateValues;
  const int partial_base =
      (bank * query_heads + query_head) * kTieredPartialValues;

  const float feature = positive_feature(
      static_cast<float>(query[query_base + dimension]));
  query_features[dimension] = feature;
  denominator_parts[dimension] =
      feature * normalizers[normalizer_base + dimension];
  if (dimension == 0) {
    bank_weight = sigmoid(
        bank_gate_logits[bank * query_heads + query_head]);
  }
  __syncthreads();

  for (int offset = kHeadDim / 2; offset > 0; offset /= 2) {
    if (dimension < offset) {
      denominator_parts[dimension] += denominator_parts[dimension + offset];
    }
    __syncthreads();
  }

  float numerator = 0.0f;
#pragma unroll
  for (int input_feature = 0; input_feature < kHeadDim; ++input_feature) {
    numerator += query_features[input_feature] *
        matrices[matrix_base + input_feature * kHeadDim + dimension];
  }
  partials[partial_base + dimension] = numerator * bank_weight;
  if (dimension == 0) {
    partials[partial_base + kHeadDim] =
        denominator_parts[0] * bank_weight;
  }
}

template <typename scalar_t>
__global__ void reduce_and_mix_tiered_memory_kernel(
    const scalar_t* __restrict__ exact_output,
    const float* __restrict__ partials,
    const float* __restrict__ memory_gate_logits,
    scalar_t* __restrict__ output,
    int active_banks,
    int query_heads,
    float epsilon) {
  __shared__ float denominator;
  __shared__ float memory_weight;

  const int query_head = blockIdx.x;
  const int dimension = threadIdx.x;
  const int output_index = query_head * kHeadDim + dimension;

  if (dimension == 0) {
    float total = 0.0f;
    for (int bank = 0; bank < active_banks; ++bank) {
      const int partial_base =
          (bank * query_heads + query_head) * kTieredPartialValues;
      total += partials[partial_base + kHeadDim];
    }
    denominator = fmaxf(total, epsilon);
    memory_weight = sigmoid(memory_gate_logits[query_head]);
  }
  __syncthreads();

  float numerator = 0.0f;
  for (int bank = 0; bank < active_banks; ++bank) {
    const int partial_base =
        (bank * query_heads + query_head) * kTieredPartialValues;
    numerator += partials[partial_base + dimension];
  }
  const float recall = numerator / denominator;
  const float exact = static_cast<float>(exact_output[output_index]);
  output[output_index] = static_cast<scalar_t>(
      fmaf(memory_weight, recall - exact, exact));
}

template <typename scalar_t>
void launch_update(
    torch::Tensor& matrix,
    torch::Tensor& normalizer,
    const torch::Tensor& key,
    const torch::Tensor& value) {
  const int tokens = static_cast<int>(key.size(0));
  const int kv_heads = static_cast<int>(key.size(1));
  const int key_token_stride = static_cast<int>(key.stride(0));
  const int key_head_stride = static_cast<int>(key.stride(1));
  const int value_token_stride = static_cast<int>(value.stride(0));
  const int value_head_stride = static_cast<int>(value.stride(1));
  const dim3 block(256);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (tokens == 1) {
    const dim3 grid(kv_heads);
    update_linear_memory_kernel<scalar_t><<<grid, block, 0, stream>>>(
        matrix.mutable_data_ptr<float>(),
        normalizer.mutable_data_ptr<float>(),
        key.const_data_ptr<scalar_t>(),
        value.const_data_ptr<scalar_t>(),
        tokens,
        kv_heads,
        key_token_stride,
        key_head_stride,
        value_token_stride,
        value_head_stride);
  } else {
    const dim3 grid(kv_heads, kChunkUpdateTiles);
    update_linear_memory_tiled_kernel<scalar_t>
        <<<grid, block, 0, stream>>>(
            matrix.mutable_data_ptr<float>(),
            normalizer.mutable_data_ptr<float>(),
            key.const_data_ptr<scalar_t>(),
            value.const_data_ptr<scalar_t>(),
            tokens,
            kv_heads,
            key_token_stride,
            key_head_stride,
            value_token_stride,
            value_head_stride);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t>
torch::Tensor launch_read(
    const torch::Tensor& query,
    const torch::Tensor& matrix,
    const torch::Tensor& normalizer,
    const torch::Tensor* exact_output,
    const torch::Tensor* memory_weight,
    float epsilon) {
  auto output = torch::empty_like(query);
  const int query_heads = static_cast<int>(query.size(1));
  const int kv_heads = static_cast<int>(matrix.size(0));
  const dim3 grid(query_heads);
  const dim3 block(kHeadDim);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  read_linear_memory_kernel<scalar_t><<<grid, block, 0, stream>>>(
      query.const_data_ptr<scalar_t>(),
      matrix.const_data_ptr<float>(),
      normalizer.const_data_ptr<float>(),
      exact_output == nullptr
          ? nullptr
          : exact_output->const_data_ptr<scalar_t>(),
      memory_weight == nullptr
          ? nullptr
          : memory_weight->const_data_ptr<float>(),
      output.mutable_data_ptr<scalar_t>(),
      query_heads,
      kv_heads,
      epsilon);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

template <typename scalar_t>
torch::Tensor launch_tiered_mix(
    const torch::Tensor& exact_output,
    const torch::Tensor& query,
    const torch::Tensor& matrices,
    const torch::Tensor& normalizers,
    const torch::Tensor& active_slots,
    const torch::Tensor& bank_gate_logits,
    const torch::Tensor& memory_gate_logits,
    torch::Tensor& partials,
    float epsilon) {
  auto output = torch::empty_like(query);
  const int active_banks = static_cast<int>(active_slots.numel());
  const int query_heads = static_cast<int>(query.size(1));
  const int kv_heads = static_cast<int>(matrices.size(1));
  const dim3 partial_grid(query_heads, active_banks);
  const dim3 reduction_grid(query_heads);
  const dim3 block(kHeadDim);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  read_tiered_memory_partials_kernel<scalar_t>
      <<<partial_grid, block, 0, stream>>>(
          query.const_data_ptr<scalar_t>(),
          matrices.const_data_ptr<float>(),
          normalizers.const_data_ptr<float>(),
          active_slots.const_data_ptr<int>(),
          bank_gate_logits.const_data_ptr<float>(),
          partials.mutable_data_ptr<float>(),
          query_heads,
          kv_heads);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  reduce_and_mix_tiered_memory_kernel<scalar_t>
      <<<reduction_grid, block, 0, stream>>>(
          exact_output.const_data_ptr<scalar_t>(),
          partials.const_data_ptr<float>(),
          memory_gate_logits.const_data_ptr<float>(),
          output.mutable_data_ptr<scalar_t>(),
          active_banks,
          query_heads,
          epsilon);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}


}  // namespace

void update_linear_memory_cuda(
    torch::Tensor& matrix,
    torch::Tensor& normalizer,
    const torch::Tensor& key,
    const torch::Tensor& value) {
  if (key.scalar_type() == at::kHalf) {
    launch_update<at::Half>(matrix, normalizer, key, value);
  } else {
    launch_update<at::BFloat16>(matrix, normalizer, key, value);
  }
}

torch::Tensor read_linear_memory_cuda(
    const torch::Tensor& query,
    const torch::Tensor& matrix,
    const torch::Tensor& normalizer,
    double epsilon) {
  if (query.scalar_type() == at::kHalf) {
    return launch_read<at::Half>(
        query,
        matrix,
        normalizer,
        nullptr,
        nullptr,
        static_cast<float>(epsilon));
  }
  return launch_read<at::BFloat16>(
      query,
      matrix,
      normalizer,
      nullptr,
      nullptr,
      static_cast<float>(epsilon));
}

torch::Tensor mix_linear_memory_cuda(
    const torch::Tensor& exact_output,
    const torch::Tensor& query,
    const torch::Tensor& matrix,
    const torch::Tensor& normalizer,
    const torch::Tensor& memory_weight,
    double epsilon) {
  if (query.scalar_type() == at::kHalf) {
    return launch_read<at::Half>(
        query,
        matrix,
        normalizer,
        &exact_output,
        &memory_weight,
        static_cast<float>(epsilon));
  }
  return launch_read<at::BFloat16>(
      query,
      matrix,
      normalizer,
      &exact_output,
      &memory_weight,
      static_cast<float>(epsilon));
}

torch::Tensor mix_tiered_linear_memory_cuda(
    const torch::Tensor& exact_output,
    const torch::Tensor& query,
    const torch::Tensor& matrices,
    const torch::Tensor& normalizers,
    const torch::Tensor& active_slots,
    const torch::Tensor& bank_gate_logits,
    const torch::Tensor& memory_gate_logits,
    torch::Tensor& partials,
    double epsilon) {
  if (query.scalar_type() == at::kHalf) {
    return launch_tiered_mix<at::Half>(
        exact_output,
        query,
        matrices,
        normalizers,
        active_slots,
        bank_gate_logits,
        memory_gate_logits,
        partials,
        static_cast<float>(epsilon));
  }
  return launch_tiered_mix<at::BFloat16>(
      exact_output,
      query,
      matrices,
      normalizers,
      active_slots,
      bank_gate_logits,
      memory_gate_logits,
      partials,
      static_cast<float>(epsilon));
}
