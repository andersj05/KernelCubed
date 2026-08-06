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
    query_positions: torch.Tensor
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

        self.layer_idx = layer_idx
        self.exact_window_tokens = exact_window_tokens
        self.sink_tokens = sink_tokens
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.base_chunk_tokens = base_chunk_tokens
        self.banks_per_level = banks_per_level
        self.gates = gates
        self.default_memory_gate_logit = default_memory_gate_logit
        self._attention_ref = (
            weakref.ref(attention_module) if attention_module is not None else None
        )

        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None
        self.exact_positions: torch.Tensor | None = None
        self.memory: MemoryBackend | None = None
        self.cumulative_length = 0
        self.is_initialized = False

    @property
    def recent_capacity(self) -> int:
        return self.exact_window_tokens - self.sink_tokens

    @property
    def memory_token_count(self) -> int:
        return 0 if self.memory is None else self.memory.total_tokens

    @property
    def physical_length(self) -> int:
        if not self.is_initialized or self.keys is None:
            return 0
        return self.keys.shape[-2]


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
        empty_shape = (
            self.batch_size,
            self.num_kv_heads,
            0,
            self.head_dim,
        )
        self.keys = torch.empty(empty_shape, dtype=self.dtype, device=self.device)
        self.values = torch.empty_like(self.keys)
        self.exact_positions = torch.empty(0, dtype=torch.long)
        self.memory = self._new_memory()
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
        query_positions: torch.Tensor,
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
                query_positions=query_positions,
                initial_prefill=initial_prefill,
                gates=self.gates,
                default_memory_gate_logit=self.default_memory_gate_logit,
            ),
        )


    def _update_full_window_decode(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        query_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evict and compact a full exact window with one K/V concat each."""
        assert self.keys is not None
        assert self.values is not None
        assert self.exact_positions is not None
        assert self.memory is not None

        recent_start = self.sink_tokens
        evicted_key = self.keys[
            0, :, recent_start : recent_start + 1, :
        ].transpose(0, 1).contiguous()
        evicted_value = self.values[
            0, :, recent_start : recent_start + 1, :
        ].transpose(0, 1).contiguous()
        self.memory.append(evicted_key, evicted_value)
        self.keys = torch.cat(
            (
                self.keys[:, :, :recent_start, :],
                self.keys[:, :, recent_start + 1 :, :],
                key_states,
            ),
            dim=-2,
        )
        self.values = torch.cat(
            (
                self.values[:, :, :recent_start, :],
                self.values[:, :, recent_start + 1 :, :],
                value_states,
            ),
            dim=-2,
        )
        self.exact_positions = torch.cat(
            (
                self.exact_positions[:recent_start],
                self.exact_positions[recent_start + 1 :],
                query_positions,
            )
        )
        self.cumulative_length += 1
        self._publish_runtime(
            query_positions=query_positions,
            returned_positions=self.exact_positions,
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
        assert self.exact_positions is not None
        assert self.memory is not None

        previous_length = self.cumulative_length
        query_positions = torch.arange(
            previous_length,
            previous_length + query_length,
            dtype=torch.long,
        )
        initial_prefill = previous_length == 0 and query_length > 1
        if query_length == 1 and self.physical_length == self.exact_window_tokens:
            return self._update_full_window_decode(
                key_states,
                value_states,
                query_positions,
            )

        sink_length = min(self.sink_tokens, self.physical_length)
        sink_key = self.keys[:, :, :sink_length, :]
        sink_value = self.values[:, :, :sink_length, :]
        sink_positions = self.exact_positions[:sink_length]
        recent_key = self.keys[:, :, sink_length:, :]
        recent_value = self.values[:, :, sink_length:, :]
        recent_positions = self.exact_positions[sink_length:]

        cursor = 0
        sink_room = self.sink_tokens - sink_length
        if sink_room:
            take = min(sink_room, query_length)
            sink_key = torch.cat((sink_key, key_states[:, :, :take, :]), dim=-2)
            sink_value = torch.cat((sink_value, value_states[:, :, :take, :]), dim=-2)
            sink_positions = torch.cat((sink_positions, query_positions[:take]))
            cursor = take

        if cursor < query_length:
            recent_key = torch.cat((recent_key, key_states[:, :, cursor:, :]), dim=-2)
            recent_value = torch.cat((recent_value, value_states[:, :, cursor:, :]), dim=-2)
            recent_positions = torch.cat((recent_positions, query_positions[cursor:]))

        overflow = max(0, recent_key.shape[-2] - self.recent_capacity)
        if overflow:
            evicted_key = recent_key[0, :, :overflow, :].transpose(0, 1).contiguous()
            evicted_value = recent_value[0, :, :overflow, :].transpose(0, 1).contiguous()
            self.memory.append(evicted_key, evicted_value)
            recent_key = recent_key[:, :, overflow:, :]
            recent_value = recent_value[:, :, overflow:, :]
            recent_positions = recent_positions[overflow:]

        self.keys = torch.cat((sink_key, recent_key), dim=-2)
        self.values = torch.cat((sink_value, recent_value), dim=-2)
        self.exact_positions = torch.cat((sink_positions, recent_positions))
        self.cumulative_length += query_length

        if initial_prefill:
            returned_key, returned_value = key_states, value_states
            returned_positions = query_positions
        else:
            returned_key, returned_value = self.keys, self.values
            returned_positions = self.exact_positions
        self._publish_runtime(
            query_positions=query_positions,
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
            return
        empty_shape = (self.batch_size, self.num_kv_heads, 0, self.head_dim)
        self.keys = torch.empty(empty_shape, dtype=self.dtype, device=self.device)
        self.values = torch.empty_like(self.keys)
        self.exact_positions = torch.empty(0, dtype=torch.long)
        self.memory = self._new_memory()
        self.cumulative_length = 0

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
        assert self.exact_positions is not None
        self.keys = self.keys[:, :, :max_length, :]
        self.values = self.values[:, :, :max_length, :]
        self.exact_positions = self.exact_positions[:max_length]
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
        if window_tokens is None:
            if parameter.device.type != "cuda":
                raise ValueError("window_tokens is required for a model that is not on CUDA")
            reserved_banks = tiered_bank_capacity(
                config.max_position_embeddings,
                base_chunk_tokens=base_chunk_tokens,
                banks_per_level=banks_per_level,
            )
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
