"""Transformers attention backend that consumes the bounded hybrid cache."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .cuda_tiered_memory import CudaTieredLinearMemory
from .decode_attention import decode_attention_ring
from .hybrid_attention import exact_window_decode, read_tiered_linear_memory
from .hybrid_cuda import mix_tiered_linear_memory_cuda
from .transformers_hybrid_cache import (
    HYBRID_RUNTIME_ATTRIBUTE,
    HybridAttentionRuntime,
)


HYBRID_BACKEND_NAME = "decodebench-hybrid"
_prefill_calls = 0
_exact_decode_calls = 0
_memory_decode_calls = 0
_fallback_calls = 0


@dataclass(frozen=True)
class HybridBackendStats:
    prefill_calls: int
    exact_decode_calls: int
    memory_decode_calls: int
    fallback_calls: int


def reset_hybrid_backend_stats() -> None:
    global _prefill_calls, _exact_decode_calls, _memory_decode_calls, _fallback_calls
    _prefill_calls = 0
    _exact_decode_calls = 0
    _memory_decode_calls = 0
    _fallback_calls = 0


def get_hybrid_backend_stats() -> HybridBackendStats:
    return HybridBackendStats(
        _prefill_calls,
        _exact_decode_calls,
        _memory_decode_calls,
        _fallback_calls,
    )


def _sdpa_fallback(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    dropout: float,
    scaling: float | None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    return sdpa_attention_forward(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=dropout,
        scaling=scaling,
        **kwargs,
    )


def _exact_decode(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    runtime: HybridAttentionRuntime,
    *,
    scaling: float | None,
) -> torch.Tensor:
    query_nhd = query[0].transpose(0, 1).contiguous()
    key_nhd = key[0].transpose(0, 1)
    value_nhd = value[0].transpose(0, 1)
    cuda_eligible = (
        query_nhd.is_cuda
        and query_nhd.dtype in (torch.float16, torch.bfloat16)
        and query_nhd.shape[0] == 1
        and query_nhd.shape[1] == 2 * key_nhd.shape[1]
        and query_nhd.shape[2] == key_nhd.shape[2] == 128
    )
    if cuda_eligible:
        return decode_attention_ring(
            query_nhd,
            key_nhd,
            value_nhd,
            sequence_length=runtime.exact_length,
            sink_tokens=runtime.sink_tokens,
            recent_start=runtime.recent_start,
            workspace=runtime.decode_workspace,
            scale=scaling,
        )

    recent_length = runtime.exact_length - runtime.sink_tokens
    if runtime.recent_start and recent_length:
        recent_capacity = key_nhd.shape[0] - runtime.sink_tokens
        recent_indices = (
            torch.arange(recent_length, device=key.device)
            + runtime.recent_start
        ) % recent_capacity + runtime.sink_tokens
        if runtime.sink_tokens:
            indices = torch.cat(
                (
                    torch.arange(runtime.sink_tokens, device=key.device),
                    recent_indices,
                )
            )
        else:
            indices = recent_indices
        key_nhd = key_nhd.index_select(0, indices)
        value_nhd = value_nhd.index_select(0, indices)
    else:
        key_nhd = key_nhd[: runtime.exact_length]
        value_nhd = value_nhd[: runtime.exact_length]
    return exact_window_decode(
        query_nhd,
        key_nhd,
        value_nhd,
        scale=scaling,
    )


def _resolve_gate_logits(
    runtime: HybridAttentionRuntime,
    *,
    query_heads: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    memory = runtime.memory
    if runtime.gates is None:
        if isinstance(memory, CudaTieredLinearMemory):
            memory_logits = memory.default_memory_logits(
                query_heads,
                runtime.default_memory_gate_logit,
            )
        else:
            memory_logits = torch.full(
                (query_heads,),
                runtime.default_memory_gate_logit,
                dtype=torch.float32,
                device=device,
            )
        return memory_logits.contiguous(), None

    memory_logits = runtime.gates.memory_logits(runtime.layer_idx).to(
        device=device,
        dtype=torch.float32,
    )
    if memory_logits.ndim == 0:
        memory_logits = memory_logits.expand(query_heads)
    if memory_logits.shape != (query_heads,):
        raise ValueError("distilled memory logits do not match query heads")

    if isinstance(memory, CudaTieredLinearMemory):
        levels = memory.active_levels
    else:
        levels = torch.tensor(
            [bank.level for bank in memory.banks()],
            dtype=torch.long,
            device=device,
        )
    bank_logits = runtime.gates.bank_logits(runtime.layer_idx, levels).to(
        device=device,
        dtype=torch.float32,
    )
    if bank_logits.shape != (memory.num_banks, query_heads):
        raise ValueError("distilled age logits must have shape [banks, query_heads]")
    return memory_logits.contiguous(), bank_logits.contiguous()


def hybrid_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Run exact causal prefill, then exact-window plus compressed-memory decode."""
    global _prefill_calls, _exact_decode_calls, _memory_decode_calls, _fallback_calls

    runtime = getattr(module, HYBRID_RUNTIME_ATTRIBUTE, None)
    if not isinstance(runtime, HybridAttentionRuntime):
        _fallback_calls += 1
        return _sdpa_fallback(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            **kwargs,
        )
    if query.ndim != 4 or key.ndim != 4 or value.shape != key.shape:
        raise ValueError("hybrid attention requires [batch, heads, tokens, dim] tensors")
    if query.shape[0] != 1 or key.shape[0] != 1:
        raise ValueError("hybrid attention currently supports batch size one")
    if query.shape[-1] != key.shape[-1]:
        raise ValueError("query and KV head dimensions must match")
    if query.shape[1] % key.shape[1]:
        raise ValueError("query heads must be divisible by KV heads")
    if kwargs.get("output_attentions", False):
        raise NotImplementedError("hybrid attention does not materialize attention weights")

    query_length = query.shape[-2]
    if runtime.initial_prefill:
        if query_length <= 1 or query_length != key.shape[-2]:
            raise RuntimeError("initial prefill runtime does not match returned full KV")
        _prefill_calls += 1
        return _sdpa_fallback(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            is_causal=True,
            **kwargs,
        )
    if query_length != 1:
        raise NotImplementedError(
            "hybrid attention supports single-token decode after initial prefill"
        )
    if module.training or dropout:
        raise RuntimeError("hybrid cache decode is inference-only")
    if runtime.exact_length != key.shape[-2]:
        raise RuntimeError("cache position metadata does not match physical KV")
    if (
        runtime.exact_positions.numel()
        and runtime.exact_positions.max().item()
        > runtime.query_start + runtime.query_length - 1
    ):
        raise RuntimeError("hybrid exact cache contains a future token")

    exact = _exact_decode(query, key, value, runtime, scaling=scaling)
    if runtime.memory.total_tokens == 0:
        _exact_decode_calls += 1
        return exact.unsqueeze(0), None

    query_nhd = query[0].transpose(0, 1).contiguous()
    memory_logits, bank_logits = _resolve_gate_logits(
        runtime,
        query_heads=query.shape[1],
        device=query.device,
    )
    if isinstance(runtime.memory, CudaTieredLinearMemory):
        if bank_logits is None:
            bank_logits = runtime.memory.ungated_bank_logits(query.shape[1])
        output = mix_tiered_linear_memory_cuda(
            exact.contiguous(),
            query_nhd,
            runtime.memory.matrices,
            runtime.memory.normalizers,
            runtime.memory.active_slots,
            bank_logits,
            memory_logits,
            runtime.memory.partial_workspace(query.shape[1]),
        )
    else:
        recalled = read_tiered_linear_memory(
            query_nhd,
            runtime.memory,
            bank_logits,
        ).output
        memory_weight = torch.sigmoid(memory_logits).view(1, -1, 1)
        output = torch.lerp(
            exact.float(),
            recalled.float(),
            memory_weight,
        ).to(query.dtype)
    _memory_decode_calls += 1
    return output.unsqueeze(0), None


def register_hybrid_transformers_backend() -> str:
    """Register without a standard mask adapter; DecodeBench owns positions."""
    from transformers.modeling_utils import AttentionInterface

    AttentionInterface.register(HYBRID_BACKEND_NAME, hybrid_attention_forward)
    return HYBRID_BACKEND_NAME
