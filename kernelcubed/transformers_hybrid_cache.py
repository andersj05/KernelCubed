"""Bounded Transformers KV cache backed by tiered recurrent memory.

The implementation is intentionally inference-only and currently targets the
batch-one prefill followed by single-token decode path used by Qwen generation.
It preserves a small pinned prefix and an exact recent window.  Tokens evicted
from the exact window are accumulated into a logarithmic hierarchy of linear
attention states instead of remaining in Transformers' full ``DynamicCache``.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass, replace
from typing import Any, Protocol

import torch
from transformers.cache_utils import Cache, CacheLayerMixin

from .cuda_tiered_memory import CudaTieredLinearMemory
from .decode_attention import (
    MAX_SPLIT_PARTITIONS,
    SPLIT_STATE_SIZE,
)
from .hybrid_attention import (
    ModelGeometry,
    TieredLinearMemory,
    WindowAllocation,
    WindowPolicy,
    allocate_cuda_window,
    tiered_bank_capacity,
)


HYBRID_RUNTIME_ATTRIBUTE = "_kernelcubed_hybrid_runtime"
MemoryBackend = TieredLinearMemory | CudaTieredLinearMemory


class GateProvider(Protocol):
    """Runtime interface implemented by distilled memory/age gates."""

    def memory_logits(self, layer_idx: int) -> torch.Tensor: ...

    def bank_logits(self, layer_idx: int, levels: torch.Tensor) -> torch.Tensor: ...


@dataclass(frozen=True)
class HybridAttentionRuntime:
    """Per-layer payload published by a cache update for the attention call."""

    owner_id: int
    layer_idx: int
    memory: MemoryBackend
    exact_positions: torch.Tensor
    query_start: int
    query_length: int
    exact_length: int
    sink_tokens: int
    recent_start: int
    decode_workspace: torch.Tensor | None
    initial_prefill: bool
    gates: GateProvider | None
    default_memory_gate_logit: float


class HybridKVCacheLayer(CacheLayerMixin):
    """A Transformers cache layer with bounded exact KV and tiered memory."""

    is_sliding = True
    is_compileable = False
    supports_early_init = True

    def __init__(
        self,
        *,
        layer_idx: int,
        exact_window_tokens: int,
        sink_tokens: int,
        num_kv_heads: int,
        head_dim: int,
        attention_module: torch.nn.Module | None = None,
        gates: GateProvider | None = None,
        base_chunk_tokens: int = 128,
        banks_per_level: int = 2,
        memory_capacity: int | None = None,
        default_memory_gate_logit: float = -6.0,
    ) -> None:
        super().__init__()
        if exact_window_tokens < 1:
            raise ValueError("exact_window_tokens must be positive")
        if not 0 <= sink_tokens < exact_window_tokens:
            raise ValueError("sink_tokens must be in [0, exact_window_tokens)")
        if num_kv_heads < 1 or head_dim < 1:
            raise ValueError("KV heads and head_dim must be positive")
        if base_chunk_tokens < 1 or banks_per_level < 1:
            raise ValueError("memory chunk and bank counts must be positive")
        if memory_capacity is not None and memory_capacity < 2:
            raise ValueError("memory_capacity must be at least two")

        self.layer_idx = layer_idx
        self.exact_window_tokens = exact_window_tokens
        self.sink_tokens = sink_tokens
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.base_chunk_tokens = base_chunk_tokens
        self.banks_per_level = banks_per_level
        self.memory_capacity = memory_capacity
        self.gates = gates
        self.default_memory_gate_logit = default_memory_gate_logit
        self._attention_ref = (
            weakref.ref(attention_module) if attention_module is not None else None
        )

        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None
        self._exact_positions: torch.Tensor | None = None
        self.memory: MemoryBackend | None = None
        self.decode_workspace: torch.Tensor | None = None
        self.cumulative_length = 0
        self._exact_length = 0
        self._recent_start = 0
        self.is_initialized = False

    @property
    def recent_capacity(self) -> int:
        return self.exact_window_tokens - self.sink_tokens

    @property
    def memory_token_count(self) -> int:
        return 0 if self.memory is None else self.memory.total_tokens

    @property
    def physical_length(self) -> int:
        if not self.is_initialized:
            return 0
        return self._exact_length

    @property
    def exact_positions(self) -> torch.Tensor | None:
        """Return logical sink-then-recent positions for diagnostics/tests."""
        if self._exact_positions is None:
            return None
        return self._logical_tensor(self._exact_positions, token_dimension=0)

    def _logical_tensor(
        self,
        tensor: torch.Tensor,
        *,
        token_dimension: int,
    ) -> torch.Tensor:
        if self._exact_length == 0:
            return tensor.narrow(token_dimension, 0, 0)
        sink_length = min(self.sink_tokens, self._exact_length)
        recent_length = self._exact_length - sink_length
        if recent_length == 0:
            return tensor.narrow(token_dimension, 0, sink_length)
        if self._recent_start == 0:
            return tensor.narrow(token_dimension, 0, self._exact_length)

        recent_begin = self.sink_tokens + self._recent_start
        first_length = min(
            recent_length,
            self.exact_window_tokens - recent_begin,
        )
        parts = [
            tensor.narrow(token_dimension, 0, sink_length),
            tensor.narrow(token_dimension, recent_begin, first_length),
        ]
        remaining = recent_length - first_length
        if remaining:
            parts.append(
                tensor.narrow(token_dimension, self.sink_tokens, remaining)
            )
        return torch.cat(parts, dim=token_dimension)

    def logical_keys(self) -> torch.Tensor:
        assert self.keys is not None
        return self._logical_tensor(self.keys, token_dimension=-2)

    def logical_values(self) -> torch.Tensor:
        assert self.values is not None
        return self._logical_tensor(self.values, token_dimension=-2)

    def _new_memory(self) -> MemoryBackend:
        if (
            self.device.type == "cuda"
            and self.head_dim == 128
            and self.dtype in (torch.float16, torch.bfloat16)
        ):
            return CudaTieredLinearMemory(
                self.num_kv_heads,
                self.head_dim,
                base_chunk_tokens=self.base_chunk_tokens,
                banks_per_level=self.banks_per_level,
                device=self.device,
                initial_capacity=self.memory_capacity or 4,
            )
        return TieredLinearMemory(
            self.num_kv_heads,
            self.head_dim,
            base_chunk_tokens=self.base_chunk_tokens,
            banks_per_level=self.banks_per_level,
            device=self.device,
        )

    def lazy_initialization(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
    ) -> None:
        self._validate_new_states(key_states, value_states, initializing=True)
        self.dtype = key_states.dtype
        self.device = key_states.device
        self.batch_size = key_states.shape[0]
        cache_shape = (
            self.batch_size,
            self.num_kv_heads,
            self.exact_window_tokens,
            self.head_dim,
        )
        self.keys = torch.empty(cache_shape, dtype=self.dtype, device=self.device)
        self.values = torch.empty_like(self.keys)
        self._exact_positions = torch.empty(
            self.exact_window_tokens, dtype=torch.long
        )
        self.memory = self._new_memory()
        if (
            self.device.type == "cuda"
            and self.head_dim == 128
            and self.dtype in (torch.float16, torch.bfloat16)
        ):
            self.decode_workspace = torch.empty(
                MAX_SPLIT_PARTITIONS,
                2 * self.num_kv_heads,
                SPLIT_STATE_SIZE,
                dtype=torch.float32,
                device=self.device,
            )
        self.is_initialized = True

    def _validate_new_states(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *,
        initializing: bool = False,
    ) -> None:
        expected_tail = (self.num_kv_heads, key_states.shape[-2], self.head_dim)
        if key_states.ndim != 4 or key_states.shape[1:] != expected_tail:
            raise ValueError(
                "key states must have shape "
                f"[batch, {self.num_kv_heads}, tokens, {self.head_dim}]"
            )
        if value_states.shape != key_states.shape:
            raise ValueError("value states must have the same shape as key states")
        if key_states.dtype != value_states.dtype or key_states.device != value_states.device:
            raise ValueError("key and value states must share dtype and device")
        if not key_states.dtype.is_floating_point:
            raise TypeError("key and value states must be floating point")
        if key_states.shape[0] != 1:
            raise ValueError("the hybrid cache currently supports batch size one")
        if not initializing and self.is_initialized:
            if key_states.dtype != self.dtype or key_states.device != self.device:
                raise ValueError("new states must match the initialized cache")

    def _attention_module(self) -> torch.nn.Module | None:
        return None if self._attention_ref is None else self._attention_ref()

    def _publish_runtime(
        self,
        *,
        query_start: int,
        query_length: int,
        returned_positions: torch.Tensor,
        initial_prefill: bool,
    ) -> None:
        module = self._attention_module()
        if module is None:
            return
        assert self.memory is not None
        setattr(
            module,
            HYBRID_RUNTIME_ATTRIBUTE,
            HybridAttentionRuntime(
                owner_id=id(self),
                layer_idx=self.layer_idx,
                memory=self.memory,
                exact_positions=returned_positions,
                query_start=query_start,
                query_length=query_length,
                exact_length=int(returned_positions.numel()),
                sink_tokens=0 if initial_prefill else min(
                    self.sink_tokens, self._exact_length
                ),
                recent_start=0 if initial_prefill else self._recent_start,
                decode_workspace=self.decode_workspace,
                initial_prefill=initial_prefill,
                gates=self.gates,
                default_memory_gate_logit=self.default_memory_gate_logit,
            ),
        )


    def _update_full_window_decode(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        query_position: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evict and overwrite one recent-token ring slot in place."""
        assert self.keys is not None
        assert self.values is not None
        assert self._exact_positions is not None
        assert self.memory is not None

        physical_slot = self.sink_tokens + self._recent_start
        evicted_key = self.keys[
            0, :, physical_slot : physical_slot + 1, :
        ].transpose(0, 1)
        evicted_value = self.values[
            0, :, physical_slot : physical_slot + 1, :
        ].transpose(0, 1)
        self.memory.append(evicted_key, evicted_value)
        self.keys[:, :, physical_slot : physical_slot + 1, :].copy_(key_states)
        self.values[:, :, physical_slot : physical_slot + 1, :].copy_(
            value_states
        )
        self._exact_positions[physical_slot] = query_position
        self._recent_start = (self._recent_start + 1) % self.recent_capacity
        self.cumulative_length += 1
        self._publish_runtime(
            query_start=query_position,
            query_length=1,
            returned_positions=self._exact_positions,
            initial_prefill=False,
        )
        return self.keys, self.values

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        self._validate_new_states(key_states, value_states)
        query_length = key_states.shape[-2]
        if query_length == 0:
            return self.keys, self.values
        if self.cumulative_length and query_length != 1:
            raise NotImplementedError(
                "hybrid cache supports one initial prefill followed by "
                "single-token decode; chunked/speculative decode is not yet safe"
            )

        assert self.keys is not None
        assert self.values is not None
        assert self._exact_positions is not None
        assert self.memory is not None

        previous_length = self.cumulative_length
        initial_prefill = previous_length == 0 and query_length > 1
        if query_length == 1 and self.physical_length == self.exact_window_tokens:
            return self._update_full_window_decode(
                key_states,
                value_states,
                previous_length,
            )

        if previous_length == 0:
            query_positions = torch.arange(query_length, dtype=torch.long)
            sink_length = min(self.sink_tokens, query_length)
            recent_length = min(
                self.recent_capacity,
                query_length - sink_length,
            )
            recent_source_start = query_length - recent_length
            if recent_source_start > sink_length:
                evicted_key = key_states[
                    0, :, sink_length:recent_source_start, :
                ].transpose(0, 1)
                evicted_value = value_states[
                    0, :, sink_length:recent_source_start, :
                ].transpose(0, 1)
                self.memory.append(evicted_key, evicted_value)

            if sink_length:
                self.keys[:, :, :sink_length, :].copy_(
                    key_states[:, :, :sink_length, :]
                )
                self.values[:, :, :sink_length, :].copy_(
                    value_states[:, :, :sink_length, :]
                )
                self._exact_positions[:sink_length].copy_(
                    query_positions[:sink_length]
                )
            if recent_length:
                recent_destination = slice(
                    self.sink_tokens,
                    self.sink_tokens + recent_length,
                )
                self.keys[:, :, recent_destination, :].copy_(
                    key_states[:, :, recent_source_start:, :]
                )
                self.values[:, :, recent_destination, :].copy_(
                    value_states[:, :, recent_source_start:, :]
                )
                self._exact_positions[recent_destination].copy_(
                    query_positions[recent_source_start:]
                )
            self._exact_length = sink_length + recent_length
            self._recent_start = 0
            self.cumulative_length = query_length

            if initial_prefill:
                returned_key, returned_value = key_states, value_states
                returned_positions = query_positions
            else:
                returned_key = self.keys[:, :, : self._exact_length, :]
                returned_value = self.values[:, :, : self._exact_length, :]
                returned_positions = self._exact_positions[
                    : self._exact_length
                ]
        else:
            sink_length = min(self.sink_tokens, self._exact_length)
            if sink_length < self.sink_tokens:
                physical_slot = sink_length
            else:
                recent_length = self._exact_length - sink_length
                physical_slot = self.sink_tokens + recent_length
            self.keys[:, :, physical_slot : physical_slot + 1, :].copy_(
                key_states
            )
            self.values[:, :, physical_slot : physical_slot + 1, :].copy_(
                value_states
            )
            self._exact_positions[physical_slot] = previous_length
            self._exact_length += 1
            self.cumulative_length += 1
            returned_key = self.keys[:, :, : self._exact_length, :]
            returned_value = self.values[:, :, : self._exact_length, :]
            returned_positions = self._exact_positions[: self._exact_length]

        self._publish_runtime(
            query_start=previous_length,
            query_length=query_length,
            returned_positions=returned_positions,
            initial_prefill=initial_prefill,
        )
        return returned_key, returned_value

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        # KernelCubed owns masking because sink + recent positions are discontiguous.
        # This remains useful metadata for generation code that queries cache shape.
        if self.cumulative_length == 0:
            return query_length, 0
        return min(self.exact_window_tokens, self.physical_length + query_length), 0

    def get_seq_length(self) -> int:
        """Logical length, deliberately independent of bounded physical KV."""
        return self.cumulative_length

    def get_max_length(self) -> int:
        return self.exact_window_tokens

    def reset(self) -> None:
        module = self._attention_module()
        runtime = getattr(module, HYBRID_RUNTIME_ATTRIBUTE, None) if module is not None else None
        if runtime is not None and runtime.owner_id == id(self):
            delattr(module, HYBRID_RUNTIME_ATTRIBUTE)
        if not self.is_initialized:
            self.cumulative_length = 0
            self._exact_length = 0
            self._recent_start = 0
            return
        self.memory = self._new_memory()
        self.cumulative_length = 0
        self._exact_length = 0
        self._recent_start = 0

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        if beam_idx.numel() != 1 or int(beam_idx.item()) != 0:
            raise NotImplementedError("beam search is not supported by the batch-one hybrid cache")

    def crop(self, max_length: int) -> None:
        if max_length < 0:
            max_length = self.cumulative_length - abs(max_length)
        if max_length >= self.cumulative_length:
            return
        if self.memory_token_count:
            raise ValueError("cannot crop after tokens have been compressed into recurrent memory")
        assert self.keys is not None and self.values is not None
        assert self._exact_positions is not None
        self._exact_length = max_length
        self._recent_start = 0
        self.cumulative_length = max_length

    def batch_repeat_interleave(self, repeats: int) -> None:
        if repeats != 1:
            raise NotImplementedError("batch expansion is not supported by the hybrid cache")

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        if indices.numel() != 1 or int(indices.item()) != 0:
            raise NotImplementedError("batch selection is not supported by the hybrid cache")


class HybridDynamicCache(Cache):
    """Transformers ``Cache`` container whose every layer is bounded."""

    def __init__(
        self,
        layers: list[HybridKVCacheLayer],
        *,
        window_tokens: int,
        sink_tokens: int,
        allocation: WindowAllocation | None = None,
    ) -> None:
        super().__init__(layers=layers)
        self.window_tokens = window_tokens
        self.sink_tokens = sink_tokens
        self.allocation = allocation

    @classmethod
    def for_model(
        cls,
        model: torch.nn.Module,
        *,
        window_tokens: int | None = None,
        policy: WindowPolicy = WindowPolicy(),
        gates: GateProvider | None = None,
        base_chunk_tokens: int = 128,
        banks_per_level: int = 2,
        default_memory_gate_logit: float = -6.0,
    ) -> "HybridDynamicCache":
        config = model.config
        decoder = getattr(model, "model", model)
        decoder_layers = getattr(decoder, "layers", None)
        if decoder_layers is None:
            raise TypeError("expected a decoder model exposing model.layers or layers")
        if len(decoder_layers) != config.num_hidden_layers:
            raise ValueError("decoder layer count does not match model config")

        parameter = next(model.parameters())
        allocation = None
        reserved_banks = tiered_bank_capacity(
            config.max_position_embeddings,
            base_chunk_tokens=base_chunk_tokens,
            banks_per_level=banks_per_level,
        )
        if window_tokens is None:
            if parameter.device.type != "cuda":
                raise ValueError("window_tokens is required for a model that is not on CUDA")
            allocation_policy = replace(
                policy,
                state_banks=max(policy.state_banks, reserved_banks),
            )
            geometry = ModelGeometry(
                config.num_hidden_layers,
                config.num_key_value_heads,
                getattr(config, "head_dim", config.hidden_size // config.num_attention_heads),
                parameter.element_size(),
            )
            allocation = allocate_cuda_window(
                geometry,
                allocation_policy,
                device=parameter.device,
            )
            window_tokens = allocation.window_tokens
        if window_tokens <= policy.sink_tokens:
            raise ValueError("window_tokens must be larger than policy.sink_tokens")

        head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        cache_layers = [
            HybridKVCacheLayer(
                layer_idx=layer_idx,
                exact_window_tokens=window_tokens,
                sink_tokens=policy.sink_tokens,
                num_kv_heads=config.num_key_value_heads,
                head_dim=head_dim,
                attention_module=decoder_layer.self_attn,
                gates=gates,
                base_chunk_tokens=base_chunk_tokens,
                banks_per_level=banks_per_level,
                memory_capacity=reserved_banks,
                default_memory_gate_logit=default_memory_gate_logit,
            )
            for layer_idx, decoder_layer in enumerate(decoder_layers)
        ]
        return cls(
            cache_layers,
            window_tokens=window_tokens,
            sink_tokens=policy.sink_tokens,
            allocation=allocation,
        )


def enable_hybrid_attention(
    model: torch.nn.Module,
    **cache_kwargs: Any,
) -> HybridDynamicCache:
    """Register the backend, select it on ``model``, and return an empty cache."""
    from .hybrid_transformers_backend import (
        HYBRID_BACKEND_NAME,
        register_hybrid_transformers_backend,
    )

    register_hybrid_transformers_backend()
    model.config._attn_implementation = HYBRID_BACKEND_NAME
    return HybridDynamicCache.for_model(model, **cache_kwargs)
