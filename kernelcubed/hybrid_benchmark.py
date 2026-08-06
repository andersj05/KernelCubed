"""Benchmark full decode attention against the hybrid CUDA data path."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch

from .benchmark import (
    DEFAULT_MODEL_PATH,
    ModelSpec,
    environment_metadata,
    parse_lengths,
    percentile,
    resolve_dtype,
)
from .decode_attention import decode_attention, load_decode_extension
from .hybrid_attention import LinearMemoryState, ModelGeometry
from .hybrid_cuda import (
    load_hybrid_extension,
    read_linear_memory_cuda,
    update_linear_memory_cuda,
)


@dataclass(frozen=True)
class Timing:
    median_ms: float
    p20_ms: float
    p80_ms: float


@dataclass(frozen=True)
class HybridCaseResult:
    history_tokens: int
    exact_window_tokens: int
    compressed_tokens: int
    full_attention: Timing
    window_attention: Timing
    memory_read: Timing
    eviction_update: Timing
    hybrid_decode: Timing
    hybrid_step: Timing
    decode_speedup: float
    step_speedup: float
    full_kv_mib: float
    hybrid_kv_and_state_mib: float
    memory_reduction: float


def _measure_many(
    functions: dict[str, Callable[[], torch.Tensor | LinearMemoryState]],
    warmup: int,
    repeats: int,
) -> dict[str, Timing]:
    for _ in range(warmup):
        for function in functions.values():
            function()
    torch.cuda.synchronize()
    events: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = {
        name: [] for name in functions
    }
    names = list(functions)
    for repeat in range(repeats):
        offset = repeat % len(names)
        for name in names[offset:] + names[:offset]:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            events[name].append((start, end))
            start.record()
            functions[name]()
            end.record()
    torch.cuda.synchronize()
    results: dict[str, Timing] = {}
    for name, pairs in events.items():
        timings = [start.elapsed_time(end) for start, end in pairs]
        results[name] = Timing(
            median_ms=statistics.median(timings),
            p20_ms=percentile(timings, 0.2),
            p80_ms=percentile(timings, 0.8),
        )
    return results


def _make_state(
    spec: ModelSpec,
    compressed_tokens: int,
    device: torch.device,
) -> LinearMemoryState:
    matrix = torch.randn(
        spec.num_key_value_heads,
        spec.head_dim,
        spec.head_dim,
        device=device,
        dtype=torch.float32,
    )
    normalizer = torch.rand(
        spec.num_key_value_heads,
        spec.head_dim,
        device=device,
        dtype=torch.float32,
    ).add_(max(1, compressed_tokens))
    return LinearMemoryState(matrix, normalizer, compressed_tokens)


def benchmark_hybrid_case(
    spec: ModelSpec,
    history_tokens: int,
    window_tokens: int,
    dtype: torch.dtype,
    warmup: int,
    repeats: int,
    seed: int,
) -> HybridCaseResult:
    if history_tokens < window_tokens:
        raise ValueError("history_tokens must be >= window_tokens")
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(seed)
    query = torch.randn(
        1,
        spec.num_attention_heads,
        spec.head_dim,
        device=device,
        dtype=dtype,
        generator=generator,
    )
    key = torch.randn(
        history_tokens,
        spec.num_key_value_heads,
        spec.head_dim,
        device=device,
        dtype=dtype,
        generator=generator,
    )
    value = torch.randn(
        history_tokens,
        spec.num_key_value_heads,
        spec.head_dim,
        device=device,
        dtype=dtype,
        generator=generator,
    )
    window_key = key[-window_tokens:]
    window_value = value[-window_tokens:]
    compressed_tokens = history_tokens - window_tokens
    state = _make_state(spec, compressed_tokens, device)
    evicted_key = key[:1].contiguous()
    evicted_value = value[:1].contiguous()
    gate = torch.full(
        (1, spec.num_attention_heads, 1),
        0.5,
        device=device,
        dtype=torch.float32,
    )

    def full_attention() -> torch.Tensor:
        return decode_attention(query, key, value)

    def window_attention() -> torch.Tensor:
        return decode_attention(query, window_key, window_value)

    def memory_read() -> torch.Tensor:
        return read_linear_memory_cuda(query, state)

    def eviction_update() -> LinearMemoryState:
        return update_linear_memory_cuda(state, evicted_key, evicted_value)

    def hybrid_decode() -> torch.Tensor:
        exact = decode_attention(query, window_key, window_value)
        recalled = read_linear_memory_cuda(query, state)
        return torch.lerp(exact.float(), recalled.float(), gate).to(dtype)

    def hybrid_step() -> torch.Tensor:
        update_linear_memory_cuda(state, evicted_key, evicted_value)
        return hybrid_decode()

    timings = _measure_many(
        {
            "full_attention": full_attention,
            "window_attention": window_attention,
            "memory_read": memory_read,
            "eviction_update": eviction_update,
            "hybrid_decode": hybrid_decode,
            "hybrid_step": hybrid_step,
        },
        warmup,
        repeats,
    )
    full_timing = timings["full_attention"]
    window_timing = timings["window_attention"]
    read_timing = timings["memory_read"]
    update_timing = timings["eviction_update"]
    hybrid_decode_timing = timings["hybrid_decode"]
    hybrid_step_timing = timings["hybrid_step"]

    geometry = ModelGeometry(
        spec.num_hidden_layers,
        spec.num_key_value_heads,
        spec.head_dim,
        torch.empty((), dtype=dtype).element_size(),
    )
    full_bytes = history_tokens * geometry.kv_bytes_per_token
    hybrid_bytes = (
        window_tokens * geometry.kv_bytes_per_token
        + geometry.compressed_state_bytes()
    )
    return HybridCaseResult(
        history_tokens=history_tokens,
        exact_window_tokens=window_tokens,
        compressed_tokens=compressed_tokens,
        full_attention=full_timing,
        window_attention=window_timing,
        memory_read=read_timing,
        eviction_update=update_timing,
        hybrid_decode=hybrid_decode_timing,
        hybrid_step=hybrid_step_timing,
        decode_speedup=full_timing.median_ms / hybrid_decode_timing.median_ms,
        step_speedup=full_timing.median_ms / hybrid_step_timing.median_ms,
        full_kv_mib=full_bytes / 1024**2,
        hybrid_kv_and_state_mib=hybrid_bytes / 1024**2,
        memory_reduction=full_bytes / hybrid_bytes,
    )


def _format(results: list[HybridCaseResult]) -> None:
    header = (
        f"{'history':>8} {'window':>8} {'full ms':>9} {'hybrid ms':>10} "
        f"{'step ms':>9} {'speedup':>8} {'step x':>8} {'memory x':>9}"
    )
    print(header)
    print("-" * len(header))
    for result in results:
        print(
            f"{result.history_tokens:>8} {result.exact_window_tokens:>8} "
            f"{result.full_attention.median_ms:>9.4f} "
            f"{result.hybrid_decode.median_ms:>10.4f} "
            f"{result.hybrid_step.median_ms:>9.4f} "
            f"{result.decode_speedup:>8.2f} "
            f"{result.step_speedup:>8.2f} "
            f"{result.memory_reduction:>9.2f}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--history-lengths",
        type=parse_lengths,
        default=parse_lengths("2048,8192,32768"),
    )
    parser.add_argument("--window-tokens", type=int, default=2048)
    parser.add_argument(
        "--dtype",
        choices=("float16", "bfloat16"),
        default="bfloat16",
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    if args.window_tokens < 1:
        raise SystemExit("--window-tokens must be positive")
    if args.warmup < 0 or args.repeats < 1:
        raise SystemExit("warmup must be non-negative and repeats positive")
    if any(length < args.window_tokens for length in args.history_lengths):
        raise SystemExit("every history length must be >= the exact window")

    spec = ModelSpec.from_config(args.model_path.expanduser().resolve())
    spec.validate()
    if spec.head_dim != 128 or (
        spec.num_attention_heads != 2 * spec.num_key_value_heads
    ):
        raise SystemExit("the CUDA prototype requires head_dim 128 and GQA ratio 2")
    dtype = resolve_dtype(args.dtype, torch.device("cuda"))
    load_decode_extension()
    load_hybrid_extension()
    results = [
        benchmark_hybrid_case(
            spec,
            length,
            args.window_tokens,
            dtype,
            args.warmup,
            args.repeats,
            args.seed + index,
        )
        for index, length in enumerate(args.history_lengths)
    ]
    _format(results)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": asdict(spec),
            "environment": environment_metadata(torch.device("cuda"), dtype),
            "window_tokens": args.window_tokens,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "results": [asdict(result) for result in results],
            "note": (
                "Latency uses representative state values; architecture quality "
                "requires a trained gate and separate model evaluation."
            ),
        }
        args.output.write_text(
            json.dumps(payload, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
