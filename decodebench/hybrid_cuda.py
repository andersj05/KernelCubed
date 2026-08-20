"""CUDA loader and contracts for the hybrid compressed-memory primitives."""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import torch

from .benchmark import configure_cuda_home
from .hybrid_attention import LinearMemoryState


SOURCE_DIRECTORY = Path(__file__).parent / "csrc"
LOCAL_CUDA_HOME = Path(__file__).parents[1] / ".toolchains/cuda130/nvidia/cu13"


def _configure_local_toolchain() -> None:
    if not (LOCAL_CUDA_HOME / "bin/nvcc").is_file():
        return
    os.environ["CUDA_HOME"] = str(LOCAL_CUDA_HOME)
    runtime_link = LOCAL_CUDA_HOME / "lib/libcudart.so"
    versioned_runtime = LOCAL_CUDA_HOME / "lib/libcudart.so.13"
    if versioned_runtime.is_file() and not runtime_link.exists():
        runtime_link.symlink_to(versioned_runtime.name)
    os.environ["PATH"] = os.pathsep.join(
        (
            str(Path(sys.executable).parent),
            str(LOCAL_CUDA_HOME / "bin"),
            os.environ.get("PATH", ""),
        )
    )


@lru_cache(maxsize=1)
def load_hybrid_extension(verbose: bool = False) -> ModuleType:
    _configure_local_toolchain()
    if configure_cuda_home() is None:
        raise RuntimeError("a CUDA toolkit with nvcc is required")
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
    from torch.utils.cpp_extension import load

    return load(
        name="decodebench_hybrid_memory_v7",
        sources=[
            str(SOURCE_DIRECTORY / "hybrid_memory.cpp"),
            str(SOURCE_DIRECTORY / "hybrid_memory.cu"),
        ],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        with_cuda=True,
        verbose=verbose,
    )


@torch.library.custom_op(
    "decodebench::update_linear_memory_cuda",
    mutates_args={"matrix", "normalizer"},
    device_types="cuda",
)
def _update_linear_memory_cuda_op(
    matrix: torch.Tensor,
    normalizer: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> None:
    load_hybrid_extension().update_linear_memory(
        matrix,
        normalizer,
        key,
        value,
    )


@_update_linear_memory_cuda_op.register_fake
def _update_linear_memory_cuda_fake(
    matrix: torch.Tensor,
    normalizer: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> None:
    return None


@torch.library.custom_op(
    "decodebench::read_linear_memory_cuda",
    mutates_args=(),
    device_types="cuda",
)
def _read_linear_memory_cuda_op(
    query: torch.Tensor,
    matrix: torch.Tensor,
    normalizer: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    return load_hybrid_extension().read_linear_memory(
        query,
        matrix,
        normalizer,
        epsilon,
    )


@_read_linear_memory_cuda_op.register_fake
def _read_linear_memory_cuda_fake(
    query: torch.Tensor,
    matrix: torch.Tensor,
    normalizer: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    return torch.empty_like(query)


@torch.library.custom_op(
    "decodebench::mix_linear_memory_cuda",
    mutates_args=(),
    device_types="cuda",
)
def _mix_linear_memory_cuda_op(
    exact_output: torch.Tensor,
    query: torch.Tensor,
    matrix: torch.Tensor,
    normalizer: torch.Tensor,
    memory_weight: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    return load_hybrid_extension().mix_linear_memory(
        exact_output,
        query,
        matrix,
        normalizer,
        memory_weight,
        epsilon,
    )


@_mix_linear_memory_cuda_op.register_fake
def _mix_linear_memory_cuda_fake(
    exact_output: torch.Tensor,
    query: torch.Tensor,
    matrix: torch.Tensor,
    normalizer: torch.Tensor,
    memory_weight: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    return torch.empty_like(query)


@torch.library.custom_op(
    "decodebench::mix_tiered_linear_memory_cuda",
    mutates_args={"partials"},
    device_types="cuda",
)
def _mix_tiered_linear_memory_cuda_op(
    exact_output: torch.Tensor,
    query: torch.Tensor,
    matrices: torch.Tensor,
    normalizers: torch.Tensor,
    active_slots: torch.Tensor,
    bank_gate_logits: torch.Tensor,
    memory_gate_logits: torch.Tensor,
    partials: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    return load_hybrid_extension().mix_tiered_linear_memory(
        exact_output,
        query,
        matrices,
        normalizers,
        active_slots,
        bank_gate_logits,
        memory_gate_logits,
        partials,
        epsilon,
    )


@_mix_tiered_linear_memory_cuda_op.register_fake
def _mix_tiered_linear_memory_cuda_fake(
    exact_output: torch.Tensor,
    query: torch.Tensor,
    matrices: torch.Tensor,
    normalizers: torch.Tensor,
    active_slots: torch.Tensor,
    bank_gate_logits: torch.Tensor,
    memory_gate_logits: torch.Tensor,
    partials: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    return torch.empty_like(query)


def _validate_cuda_state(state: LinearMemoryState) -> None:
    state.validate()
    if state.head_dim != 128:
        raise ValueError("the CUDA prototype requires head_dim=128")
    if not state.matrix.is_cuda:
        raise ValueError("compressed memory state must be on CUDA")
    if not state.matrix.is_contiguous() or not state.normalizer.is_contiguous():
        raise ValueError("compressed memory state must be contiguous")


def update_linear_memory_cuda(
    state: LinearMemoryState,
    key: torch.Tensor,
    value: torch.Tensor,
) -> LinearMemoryState:
    """Update FP32 state in place and return metadata with the new token count."""
    _validate_cuda_state(state)
    if key.ndim != 3 or key.shape[1:] != (
        state.num_kv_heads,
        state.head_dim,
    ):
        raise ValueError(
            "key must have shape [tokens, memory_kv_heads, 128]"
        )
    if value.shape != key.shape:
        raise ValueError("value must have the same shape as key")
    if key.shape[0] < 1:
        raise ValueError("at least one evicted token is required")
    if key.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("CUDA K/V updates require float16 or bfloat16")
    if value.dtype != key.dtype:
        raise TypeError("key and value dtypes must match")
    if not key.is_cuda or not value.is_cuda:
        raise ValueError("key and value must be CUDA tensors")
    if key.device != state.matrix.device or value.device != state.matrix.device:
        raise ValueError("K/V and compressed state must share one GPU")
    if key.stride(-1) != 1 or value.stride(-1) != 1:
        raise ValueError("the final K/V update dimension must be contiguous")

    _update_linear_memory_cuda_op(
        state.matrix,
        state.normalizer,
        key,
        value,
    )
    return LinearMemoryState(
        state.matrix,
        state.normalizer,
        state.token_count + key.shape[0],
    )


def read_linear_memory_cuda(
    query: torch.Tensor,
    state: LinearMemoryState,
    *,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Read compressed memory for one grouped-query decode token."""
    _validate_cuda_state(state)
    if query.ndim != 3 or query.shape[0] != 1 or query.shape[2] != 128:
        raise ValueError("query must have shape [1, query_heads, 128]")
    if query.shape[1] % state.num_kv_heads:
        raise ValueError("query_heads must be divisible by memory KV heads")
    if query.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("CUDA memory reads require float16 or bfloat16")
    if not query.is_cuda or query.device != state.matrix.device:
        raise ValueError("query and compressed state must share one GPU")
    if not query.is_contiguous():
        raise ValueError("query must be contiguous")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    return _read_linear_memory_cuda_op(
        query,
        state.matrix,
        state.normalizer,
        epsilon,
    )

def mix_linear_memory_cuda(
    exact_output: torch.Tensor,
    query: torch.Tensor,
    state: LinearMemoryState,
    memory_weight: torch.Tensor,
    *,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Fuse recurrent-memory read and per-head mixing into one CUDA launch."""
    _validate_cuda_state(state)
    if query.ndim != 3 or query.shape[0] != 1 or query.shape[2] != 128:
        raise ValueError("query must have shape [1, query_heads, 128]")
    if query.shape[1] % state.num_kv_heads:
        raise ValueError("query_heads must be divisible by memory KV heads")
    if query.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("CUDA memory mixing requires float16 or bfloat16")
    if not query.is_cuda or query.device != state.matrix.device:
        raise ValueError("query and compressed state must share one GPU")
    if not query.is_contiguous():
        raise ValueError("query must be contiguous")
    if exact_output.shape != query.shape:
        raise ValueError("exact_output must have the same shape as query")
    if exact_output.dtype != query.dtype or exact_output.device != query.device:
        raise ValueError("exact_output must match query device and dtype")
    if not exact_output.is_contiguous():
        raise ValueError("exact_output must be contiguous")
    if memory_weight.shape != (query.shape[1],):
        raise ValueError("memory_weight must have shape [query_heads]")
    if (
        memory_weight.dtype != torch.float32
        or not memory_weight.is_cuda
        or memory_weight.device != query.device
        or not memory_weight.is_contiguous()
    ):
        raise ValueError("memory_weight must be contiguous float32 on query GPU")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    return _mix_linear_memory_cuda_op(
        exact_output,
        query,
        state.matrix,
        state.normalizer,
        memory_weight,
        epsilon,
    )


def mix_tiered_linear_memory_cuda(
    exact_output: torch.Tensor,
    query: torch.Tensor,
    matrices: torch.Tensor,
    normalizers: torch.Tensor,
    active_slots: torch.Tensor,
    bank_gate_logits: torch.Tensor,
    memory_gate_logits: torch.Tensor,
    partials: torch.Tensor,
    *,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Read independent memory banks in parallel and fuse their gated mix."""
    if query.ndim != 3 or query.shape[0] != 1 or query.shape[2] != 128:
        raise ValueError("query must have shape [1, query_heads, 128]")
    if query.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("CUDA tiered-memory mixing requires float16 or bfloat16")
    if not query.is_cuda or not query.is_contiguous():
        raise ValueError("query must be contiguous and on CUDA")
    if exact_output.shape != query.shape:
        raise ValueError("exact_output must have the same shape as query")
    if (
        exact_output.dtype != query.dtype
        or exact_output.device != query.device
        or not exact_output.is_contiguous()
    ):
        raise ValueError("exact_output must match query device and dtype")
    if (
        matrices.ndim != 4
        or matrices.shape[0] < 1
        or matrices.shape[1] < 1
        or matrices.shape[2:] != (128, 128)
    ):
        raise ValueError("matrices must have shape [slots, kv_heads, 128, 128]")
    if normalizers.shape != matrices.shape[:2] + (128,):
        raise ValueError("normalizers must have shape [slots, kv_heads, 128]")
    if query.shape[1] % matrices.shape[1]:
        raise ValueError("query_heads must be divisible by memory KV heads")
    state_tensors = (matrices, normalizers)
    if any(
        tensor.dtype != torch.float32
        or not tensor.is_cuda
        or tensor.device != query.device
        or not tensor.is_contiguous()
        for tensor in state_tensors
    ):
        raise ValueError("tiered state must be contiguous float32 on query GPU")
    if (
        active_slots.ndim != 1
        or active_slots.numel() < 1
        or active_slots.numel() > matrices.shape[0]
        or active_slots.dtype != torch.int32
        or not active_slots.is_cuda
        or active_slots.device != query.device
        or not active_slots.is_contiguous()
    ):
        raise ValueError("active_slots must be non-empty contiguous CUDA int32")
    expected_bank_logits = (active_slots.numel(), query.shape[1])
    if bank_gate_logits.shape != expected_bank_logits:
        raise ValueError(
            "bank_gate_logits must have shape [active_banks, query_heads]"
        )
    if memory_gate_logits.shape != (query.shape[1],):
        raise ValueError("memory_gate_logits must have shape [query_heads]")
    gate_tensors = (bank_gate_logits, memory_gate_logits)
    if any(
        tensor.dtype != torch.float32
        or not tensor.is_cuda
        or tensor.device != query.device
        or not tensor.is_contiguous()
        for tensor in gate_tensors
    ):
        raise ValueError("gate logits must be contiguous float32 on query GPU")
    if (
        partials.ndim != 3
        or partials.shape[0] < active_slots.numel()
        or partials.shape[1:] != (query.shape[1], 129)
        or partials.dtype != torch.float32
        or not partials.is_cuda
        or partials.device != query.device
        or not partials.is_contiguous()
    ):
        raise ValueError(
            "partials must be contiguous float32 [slots, query_heads, 129]"
        )
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    return _mix_tiered_linear_memory_cuda_op(
        exact_output,
        query,
        matrices,
        normalizers,
        active_slots,
        bank_gate_logits,
        memory_gate_logits,
        partials,
        epsilon,
    )
