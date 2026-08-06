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
        name="kernelcubed_hybrid_memory_v1",
        sources=[
            str(SOURCE_DIRECTORY / "hybrid_memory.cpp"),
            str(SOURCE_DIRECTORY / "hybrid_memory.cu"),
        ],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        with_cuda=True,
        verbose=verbose,
    )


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
    if not key.is_contiguous() or not value.is_contiguous():
        raise ValueError("K/V update chunks must be contiguous")

    extension = load_hybrid_extension()
    extension.update_linear_memory(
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
    return load_hybrid_extension().read_linear_memory(
        query,
        state.matrix,
        state.normalizer,
        epsilon,
    )
