"""Reproducible continuous-batching benchmark for :mod:`vllm_runtime`.

The orchestration functions accept an injected tokenizer and runtime factory so
the scheduler, acceptance gates, and artifact schema can be tested without
loading vLLM or touching a GPU.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import inspect
import json
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from .vllm_runtime import (
    VLLMGenerationResult,
    VLLMRuntime,
    VLLMSampling,
)

SCHEMA_VERSION = 1
DEFAULT_MODEL_PATH = Path("/home/base/ai/qwen3.5-0.8b")
_PROMPT_LABELS = (
    "Alpha",
    "Bravo",
    "Charlie",
    "Delta",
    "Echo",
    "Foxtrot",
    "Golf",
    "Hotel",
)
_PROMPT_BODY = (
    "financial research agent. Review dated primary evidence, preserve units, "
    "show reproducible calculations, identify uncertainty, and separate sourced "
    "facts from inference before recommending the next tool call. "
)


@dataclass(frozen=True)
class BenchmarkConfig:
    model: Path
    output: Path | None
    prompt_tokens: int = 256
    output_tokens: int = 32
    concurrencies: tuple[int, ...] = (1, 2, 4)
    warmups: int = 1
    repeats: int = 3
    max_context: int = 4096
    max_num_seqs: int = 4
    max_num_batched_tokens: int = 2048
    gpu_memory_utilization: float = 0.75
    eager: bool = True
    seed: int = 0
    admission_long_output_tokens: int = 64
    admission_short_output_tokens: int = 2
    cancellation_output_tokens: int = 16
    recovery_output_tokens: int = 2
    probe_timeout_seconds: float = 10.0
    cancellation_timeout_seconds: float = 5.0


def parse_positive_ints(value: str) -> tuple[int, ...]:
    try:
        values = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not values or any(item < 1 for item in values):
        raise argparse.ArgumentTypeError("values must be positive integers")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("values must not contain duplicates")
    return values


def percentile(values: Sequence[float], quantile: float) -> float:
    if not values:
        raise ValueError("cannot compute a percentile of no values")
    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be between zero and one")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = quantile * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _distribution(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {}
    return {
        "p50": percentile(values, 0.5),
        "p95": percentile(values, 0.95),
        "min": min(values),
        "max": max(values),
        "mean": statistics.fmean(values),
    }


def _repeat_to_length(token_ids: Sequence[int], length: int) -> tuple[int, ...]:
    if length < 1:
        raise ValueError("length must be positive")
    if not token_ids:
        raise ValueError("cannot resize an empty token sequence")
    copies = (length + len(token_ids) - 1) // len(token_ids)
    return tuple((list(token_ids) * copies)[:length])


def build_prompt_variants(
    tokenizer: Any,
    *,
    prompt_tokens: int,
    count: int,
) -> tuple[tuple[str, ...], tuple[tuple[int, ...], ...]]:
    """Separately tokenize valid text and resize every variant to an exact length."""
    if count < 1:
        raise ValueError("prompt variant count must be positive")
    if count > len(_PROMPT_LABELS):
        raise ValueError(f"at most {len(_PROMPT_LABELS)} prompt variants are supported")
    texts = tuple(f"{label} {_PROMPT_BODY}" for label in _PROMPT_LABELS[:count])
    tokenized = tuple(
        tuple(int(token) for token in tokenizer.encode(text, add_special_tokens=False))
        for text in texts
    )
    if any(not row for row in tokenized):
        raise RuntimeError("a benchmark prompt tokenized to no tokens")
    prompts = tuple(_repeat_to_length(row, prompt_tokens) for row in tokenized)
    if len(set(prompts)) != count:
        raise ValueError("prompt variants are not distinct at the requested length")
    if any(len(row) != prompt_tokens for row in prompts):
        raise RuntimeError("failed to construct exact-length prompts")
    return texts, prompts


def output_hash(output_ids: Sequence[int]) -> str:
    encoded = json.dumps(list(output_ids), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _model_hashes(model_path: Path) -> dict[str, str]:
    candidates = [
        model_path / "config.json",
        model_path / "tokenizer.json",
        model_path / "tokenizer_config.json",
        model_path / "model.safetensors.index.json",
        *sorted(model_path.glob("model*.safetensors")),
    ]
    return {path.name: sha256_file(path) for path in candidates if path.is_file()}


def _model_revision(model_path: Path) -> str | None:
    metadata = (
        model_path / ".cache" / "huggingface" / "download" / "config.json.metadata"
    )
    try:
        return metadata.read_text(encoding="utf-8").splitlines()[0].strip()
    except (OSError, IndexError):
        return None


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _git_metadata(root: Path) -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        )
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _gpu_metadata() -> dict[str, Any]:
    """Return device configuration and an engine-ready device-memory snapshot."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {}
        properties = torch.cuda.get_device_properties(0)
        result: dict[str, Any] = {
            "name": properties.name,
            "compute_capability": f"{properties.major}.{properties.minor}",
            "total_memory_bytes": int(properties.total_memory),
            "memory_measurement_scope": (
                "whole GPU from nvidia-smi after engine construction and before warmup; "
                "includes any unrelated GPU processes"
            ),
        }
        try:
            query = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=uuid,driver_version,power.limit,memory.used,"
                    "memory.free,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.splitlines()[0]
            uuid, driver, power, used_mib, free_mib, total_mib = (
                item.strip() for item in query.split(",")
            )
            result.update(
                {
                    "uuid": uuid,
                    "driver_version": driver,
                    "power_limit_watts": (
                        None if power in {"", "N/A", "[N/A]"} else float(power)
                    ),
                    "used_memory_bytes_at_engine_ready": int(float(used_mib) * 2**20),
                    "free_memory_bytes_at_engine_ready": int(float(free_mib) * 2**20),
                    "nvidia_smi_total_memory_bytes": int(float(total_mib) * 2**20),
                }
            )
        except (OSError, subprocess.CalledProcessError, IndexError, ValueError):
            pass
        return result
    except (ImportError, RuntimeError):
        return {}


def validate_config(config: BenchmarkConfig) -> None:
    for name in (
        "prompt_tokens",
        "output_tokens",
        "max_context",
        "max_num_seqs",
        "max_num_batched_tokens",
        "repeats",
        "admission_long_output_tokens",
        "admission_short_output_tokens",
        "cancellation_output_tokens",
        "recovery_output_tokens",
    ):
        if int(getattr(config, name)) < 1:
            raise ValueError(f"{name} must be positive")
    if config.warmups < 0:
        raise ValueError("warmups cannot be negative")
    if not config.concurrencies or any(value < 1 for value in config.concurrencies):
        raise ValueError("concurrencies must contain positive values")
    if len(set(config.concurrencies)) != len(config.concurrencies):
        raise ValueError("concurrencies must not contain duplicates")
    if max(config.concurrencies) > config.max_num_seqs:
        raise ValueError("maximum concurrency exceeds max_num_seqs")
    if config.max_num_seqs < 2:
        raise ValueError("max_num_seqs must be at least two for admission probes")
    if config.max_num_batched_tokens < config.max_num_seqs:
        raise ValueError("max_num_batched_tokens must be at least max_num_seqs")
    if not 0 < config.gpu_memory_utilization <= 1:
        raise ValueError("gpu_memory_utilization must be in (0, 1]")
    if config.probe_timeout_seconds <= 0:
        raise ValueError("probe_timeout_seconds must be positive")
    if config.cancellation_timeout_seconds <= 0:
        raise ValueError("cancellation_timeout_seconds must be positive")
    largest_output = max(
        config.output_tokens,
        config.admission_long_output_tokens,
        config.admission_short_output_tokens,
        config.cancellation_output_tokens,
        config.recovery_output_tokens,
    )
    if config.prompt_tokens + largest_output > config.max_context:
        raise ValueError("prompt plus largest output probe exceeds max_context")
    if config.admission_long_output_tokens <= config.admission_short_output_tokens + 1:
        raise ValueError(
            "admission_long_output_tokens must exceed short output by at least two"
        )


def _observe(result: VLLMGenerationResult) -> dict[str, Any]:
    engine_queue_wait = result.engine_queue_wait_seconds
    mean_tpot = (
        None
        if result.time_to_first_token_seconds is None or result.output_tokens <= 1
        else max(0.0, result.generation_seconds - result.time_to_first_token_seconds)
        / (result.output_tokens - 1)
    )
    adapter_plus_engine_queue_wait = (
        None
        if engine_queue_wait is None
        else result.queue_wait_seconds + engine_queue_wait
    )
    return {
        "request_id": result.request_id,
        "session_id": result.session_id,
        "prompt_tokens": result.prompt_tokens,
        "cached_prompt_tokens": result.cached_prompt_tokens,
        "output_tokens": result.output_tokens,
        "output_ids": list(result.output_ids),
        "output_sha256": output_hash(result.output_ids),
        "finish_reason": result.finish_reason,
        "adapter_queue_wait_seconds": result.queue_wait_seconds,
        "engine_queue_wait_seconds": engine_queue_wait,
        "adapter_plus_engine_queue_wait_seconds": adapter_plus_engine_queue_wait,
        "time_to_first_token_seconds": result.time_to_first_token_seconds,
        "generation_seconds": result.generation_seconds,
        "mean_tpot_seconds": mean_tpot,
        "e2e_seconds": result.total_seconds,
    }


def _summarize_observations(
    observations: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    def values(key: str) -> list[float]:
        return [float(item[key]) for item in observations if item.get(key) is not None]

    return {
        "request_count": len(observations),
        "ttft_seconds": _distribution(values("time_to_first_token_seconds")),
        "e2e_seconds": _distribution(values("e2e_seconds")),
        "adapter_queue_wait_seconds": _distribution(
            values("adapter_queue_wait_seconds")
        ),
        "engine_queue_wait_seconds": _distribution(values("engine_queue_wait_seconds")),
        "adapter_plus_engine_queue_wait_seconds": _distribution(
            values("adapter_plus_engine_queue_wait_seconds")
        ),
        "mean_tpot_seconds": _distribution(values("mean_tpot_seconds")),
    }


def _compare_rows(
    expected: Sequence[Sequence[int]], actual: Sequence[Sequence[int]]
) -> dict[str, Any]:
    mismatches: list[dict[str, Any]] = []
    if len(expected) != len(actual):
        return {
            "matches": False,
            "mismatches": [
                {"expected_rows": len(expected), "actual_rows": len(actual)}
            ],
        }
    for row, (left, right) in enumerate(zip(expected, actual)):
        left_tuple, right_tuple = tuple(left), tuple(right)
        if left_tuple == right_tuple:
            continue
        detail: dict[str, Any] = {
            "row": row,
            "expected_sha256": output_hash(left_tuple),
            "actual_sha256": output_hash(right_tuple),
            "expected_tokens": len(left_tuple),
            "actual_tokens": len(right_tuple),
        }
        for position, (expected_token, actual_token) in enumerate(
            zip(left_tuple, right_tuple)
        ):
            if expected_token != actual_token:
                detail.update(
                    {
                        "first_difference": position,
                        "expected_token_id": expected_token,
                        "actual_token_id": actual_token,
                    }
                )
                break
        mismatches.append(detail)
    return {"matches": not mismatches, "mismatches": mismatches}


def verify_repeat_consistency(
    repeated_rows: Sequence[Sequence[Sequence[int]]],
) -> dict[str, Any]:
    if not repeated_rows:
        raise ValueError("repeat consistency requires at least one repeat")
    reference = repeated_rows[0]
    mismatches = []
    for repeat, rows in enumerate(repeated_rows[1:], start=1):
        comparison = _compare_rows(reference, rows)
        if not comparison["matches"]:
            mismatches.append({"repeat": repeat, **comparison})
    return {
        "matches": not mismatches,
        "reference_output_sha256": [output_hash(row) for row in reference],
        "mismatched_repeats": mismatches,
    }


async def _run_solo(
    runtime: Any,
    session_ids: Sequence[str],
    prompts: Sequence[Sequence[int]],
    *,
    output_tokens: int,
    sampling: VLLMSampling,
    clock: Callable[[], float],
) -> dict[str, Any]:
    started = clock()
    results = []
    for session_id, prompt in zip(session_ids, prompts):
        results.append(
            await runtime.generate(
                session_id,
                prompt,
                max_new_tokens=output_tokens,
                sampling=sampling,
            )
        )
    wall_seconds = clock() - started
    observations = [_observe(result) for result in results]
    generated = sum(result.output_tokens for result in results)
    return {
        "wall_seconds": wall_seconds,
        "aggregate_output_tokens_per_second": generated / wall_seconds,
        "requests": observations,
        "summary": _summarize_observations(observations),
        "output_rows": [tuple(result.output_ids) for result in results],
    }


async def _run_concurrent(
    runtime: Any,
    session_ids: Sequence[str],
    prompts: Sequence[Sequence[int]],
    *,
    output_tokens: int,
    sampling: VLLMSampling,
    clock: Callable[[], float],
) -> dict[str, Any]:
    started = clock()
    tasks = [
        asyncio.create_task(
            runtime.generate(
                session_id,
                prompt,
                max_new_tokens=output_tokens,
                sampling=sampling,
            )
        )
        for session_id, prompt in zip(session_ids, prompts)
    ]
    results = await asyncio.gather(*tasks)
    wall_seconds = clock() - started
    observations = [_observe(result) for result in results]
    generated = sum(result.output_tokens for result in results)
    return {
        "wall_seconds": wall_seconds,
        "aggregate_output_tokens_per_second": generated / wall_seconds,
        "requests": observations,
        "summary": _summarize_observations(observations),
        "output_rows": [tuple(result.output_ids) for result in results],
    }


async def _continuous_admission_probe(
    runtime: Any,
    session_ids: Sequence[str],
    prompts: Sequence[Sequence[int]],
    config: BenchmarkConfig,
    sampling: VLLMSampling,
    clock: Callable[[], float],
) -> dict[str, Any]:
    first_long_token = asyncio.Event()
    probe_started = clock()
    first_long_at: float | None = None
    long_finished_at: float | None = None
    long_result: VLLMGenerationResult | None = None
    short_first_at: float | None = None
    short_finished_at: float | None = None
    short_result: VLLMGenerationResult | None = None

    async def consume_long() -> None:
        nonlocal first_long_at, long_finished_at, long_result
        async for chunk in runtime.stream_generate(
            session_ids[0],
            prompts[0],
            max_new_tokens=config.admission_long_output_tokens,
            sampling=sampling,
        ):
            if chunk.delta_ids and first_long_at is None:
                first_long_at = clock()
                first_long_token.set()
            if chunk.result is not None:
                long_result = chunk.result
                long_finished_at = clock()

    async def consume_short() -> None:
        nonlocal short_first_at, short_finished_at, short_result
        async for chunk in runtime.stream_generate(
            session_ids[1],
            prompts[1],
            max_new_tokens=config.admission_short_output_tokens,
            sampling=sampling,
        ):
            if chunk.delta_ids and short_first_at is None:
                short_first_at = clock()
            if chunk.result is not None:
                short_result = chunk.result
                short_finished_at = clock()

    long_task = asyncio.create_task(consume_long())
    short_task: asyncio.Task[None] | None = None
    error: str | None = None
    try:
        await asyncio.wait_for(first_long_token.wait(), config.probe_timeout_seconds)
        short_task = asyncio.create_task(consume_short())
        await asyncio.wait_for(
            asyncio.gather(long_task, short_task),
            config.probe_timeout_seconds,
        )
    except Exception as exc:  # noqa: BLE001 - a probe failure belongs in the artifact
        error = f"{type(exc).__name__}: {exc}"
        pending = [long_task]
        if short_task is not None:
            pending.append(short_task)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

    passed = bool(
        error is None
        and first_long_at is not None
        and short_first_at is not None
        and long_finished_at is not None
        and short_first_at < long_finished_at
        and long_result is not None
        and short_result is not None
        and long_result.output_tokens == config.admission_long_output_tokens
        and short_result.output_tokens == config.admission_short_output_tokens
    )
    return {
        "passed": passed,
        "error": error,
        "long_first_token_seconds": (
            None if first_long_at is None else first_long_at - probe_started
        ),
        "short_first_token_seconds": (
            None if short_first_at is None else short_first_at - probe_started
        ),
        "short_finished_seconds": (
            None if short_finished_at is None else short_finished_at - probe_started
        ),
        "long_finished_seconds": (
            None if long_finished_at is None else long_finished_at - probe_started
        ),
        "short_first_token_before_long_finished": bool(
            short_first_at is not None
            and long_finished_at is not None
            and short_first_at < long_finished_at
        ),
        "short_finished_before_long": bool(
            short_finished_at is not None
            and long_finished_at is not None
            and short_finished_at < long_finished_at
        ),
        "long_output_sha256": (
            None if long_result is None else output_hash(long_result.output_ids)
        ),
        "short_output_sha256": (
            None if short_result is None else output_hash(short_result.output_ids)
        ),
    }


async def _cancellation_probe(
    runtime: Any,
    session_id: str,
    recovery_session_id: str,
    prompt: Sequence[int],
    config: BenchmarkConfig,
    sampling: VLLMSampling,
    clock: Callable[[], float],
) -> dict[str, Any]:
    first_token = asyncio.Event()
    hold_after_first = asyncio.Event()
    first_delta: tuple[int, ...] = ()

    async def consume_until_cancelled() -> None:
        nonlocal first_delta
        stream = runtime.stream_generate(
            session_id,
            prompt,
            max_new_tokens=config.cancellation_output_tokens,
            sampling=sampling,
        )
        try:
            async for chunk in stream:
                if chunk.delta_ids and not first_token.is_set():
                    first_delta = tuple(chunk.delta_ids)
                    first_token.set()
                    await hold_after_first.wait()
        finally:
            await stream.aclose()

    task = asyncio.create_task(consume_until_cancelled())
    cancelled = False
    cancel_seconds: float | None = None
    recovery: VLLMGenerationResult | None = None
    error: str | None = None
    try:
        await asyncio.wait_for(first_token.wait(), config.probe_timeout_seconds)
        cancel_started = clock()
        task.cancel()
        try:
            await asyncio.wait_for(task, config.cancellation_timeout_seconds)
        except asyncio.CancelledError:
            cancelled = True
        cancel_seconds = clock() - cancel_started
        recovery = await asyncio.wait_for(
            runtime.generate(
                recovery_session_id,
                prompt,
                max_new_tokens=config.recovery_output_tokens,
                sampling=sampling,
            ),
            config.probe_timeout_seconds,
        )
    except Exception as exc:  # noqa: BLE001 - a probe failure belongs in the artifact
        error = f"{type(exc).__name__}: {exc}"
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    passed = bool(
        error is None
        and cancelled
        and first_delta
        and cancel_seconds is not None
        and cancel_seconds <= config.cancellation_timeout_seconds
        and recovery is not None
        and recovery.output_tokens == config.recovery_output_tokens
    )
    return {
        "passed": passed,
        "error": error,
        "first_delta_ids": list(first_delta),
        "cancelled": cancelled,
        "cancel_seconds": cancel_seconds,
        "cancellation_bound_seconds": config.cancellation_timeout_seconds,
        "recovery_succeeded": recovery is not None,
        "recovery_output_sha256": (
            None if recovery is None else output_hash(recovery.output_ids)
        ),
    }


def _json_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_json_scalar(item) for item in value]
    return str(value)


def _engine_provenance(runtime: Any) -> dict[str, Any]:
    engine_args = getattr(runtime, "engine_args", None)
    fields = (
        "model",
        "dtype",
        "language_model_only",
        "max_model_len",
        "max_num_seqs",
        "max_num_batched_tokens",
        "gpu_memory_utilization",
        "enable_prefix_caching",
        "enforce_eager",
        "cudagraph_capture_sizes",
        "max_cudagraph_capture_size",
        "mamba_cache_dtype",
        "mamba_ssm_cache_dtype",
        "mamba_cache_mode",
        "scheduling_policy",
    )
    options = {
        name: _json_scalar(getattr(engine_args, name))
        for name in fields
        if engine_args is not None and hasattr(engine_args, name)
    }
    return {
        "runtime_class": type(runtime).__name__,
        "engine_class": type(getattr(runtime, "engine", None)).__name__,
        "engine_args_class": type(engine_args).__name__
        if engine_args is not None
        else None,
        "effective_options": options,
    }


async def _default_runtime_factory(config: BenchmarkConfig) -> VLLMRuntime:
    return VLLMRuntime.from_model(
        str(config.model),
        max_context=config.max_context,
        max_sessions=config.max_num_seqs,
        max_pending_requests=max(config.max_num_seqs, max(config.concurrencies)),
        max_num_seqs=config.max_num_seqs,
        max_num_batched_tokens=config.max_num_batched_tokens,
        gpu_memory_utilization=config.gpu_memory_utilization,
        enforce_eager=config.eager,
    )


async def run_benchmark_async(
    config: BenchmarkConfig,
    *,
    tokenizer: Any | None = None,
    runtime_factory: Callable[[BenchmarkConfig], Any] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    validate_config(config)
    model_path = config.model.expanduser().resolve()
    if not model_path.is_dir():
        raise ValueError(f"model directory does not exist: {model_path}")
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    count = max(max(config.concurrencies), 2)
    prompt_texts, prompts = build_prompt_variants(
        tokenizer,
        prompt_tokens=config.prompt_tokens,
        count=count,
    )
    factory = runtime_factory or _default_runtime_factory
    runtime = factory(config)
    if inspect.isawaitable(runtime):
        runtime = await runtime
    session_ids = tuple(f"benchmark-{index}" for index in range(count))
    for session_id in session_ids:
        runtime.create_session(session_id)

    root = Path(__file__).resolve().parents[1]
    source_paths = (Path(__file__).resolve(), root / "kernelcubed" / "vllm_runtime.py")
    source_hashes = {
        str(path.relative_to(root)): sha256_file(path)
        for path in source_paths
        if path.is_file()
    }
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "benchmark_source_sha256": source_hashes.get(
            "kernelcubed/continuous_benchmark.py"
        ),
        "source_sha256": source_hashes,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "git": _git_metadata(root),
        "model": {
            "path": str(model_path),
            "revision": _model_revision(model_path),
            "hashes": _model_hashes(model_path),
        },
        "packages": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": _package_version("torch"),
            "transformers": _package_version("transformers"),
            "vllm": _package_version("vllm"),
        },
        "gpu": _gpu_metadata(),
        "configuration": {
            **asdict(config),
            "model": str(model_path),
            "output": str(config.output) if config.output is not None else None,
            "concurrencies": list(config.concurrencies),
        },
        "engine": _engine_provenance(runtime),
        "workload": {
            "prompt_variant_texts": list(prompt_texts),
            "prompt_variant_sha256": [output_hash(prompt) for prompt in prompts],
            "exact_prompt_lengths": [len(prompt) for prompt in prompts],
            "sampling": {"temperature": 0.0, "ignore_eos": True, "seed": config.seed},
        },
        "metric_definitions": {
            "time_to_first_token_seconds": (
                "vLLM request submission until first generated token, including engine "
                "queue and prefill"
            ),
            "engine_queue_wait_seconds": (
                "vLLM scheduler time spent queued before execution"
            ),
            "adapter_plus_engine_queue_wait_seconds": (
                "adapter per-session wait plus vLLM scheduler queue wait"
            ),
            "mean_tpot_seconds": (
                "per-request mean time per output token after the first: "
                "(generation time - TTFT) / (output tokens - 1)"
            ),
            "aggregate_output_tokens_per_second": (
                "sum of output tokens divided by group wall-clock makespan"
            ),
        },
        "concurrency_runs": [],
    }
    sampling = VLLMSampling(seed=config.seed, ignore_eos=True)
    try:
        for concurrency in config.concurrencies:
            selected_sessions = session_ids[:concurrency]
            selected_prompts = prompts[:concurrency]
            for _ in range(config.warmups):
                await _run_concurrent(
                    runtime,
                    selected_sessions,
                    selected_prompts,
                    output_tokens=config.output_tokens,
                    sampling=sampling,
                    clock=clock,
                )

            samples = []
            solo_repeats = []
            concurrent_repeats = []
            for repeat in range(config.repeats):
                solo = await _run_solo(
                    runtime,
                    selected_sessions,
                    selected_prompts,
                    output_tokens=config.output_tokens,
                    sampling=sampling,
                    clock=clock,
                )
                concurrent = await _run_concurrent(
                    runtime,
                    selected_sessions,
                    selected_prompts,
                    output_tokens=config.output_tokens,
                    sampling=sampling,
                    clock=clock,
                )
                parity = _compare_rows(solo["output_rows"], concurrent["output_rows"])
                solo_repeats.append(solo["output_rows"])
                concurrent_repeats.append(concurrent["output_rows"])
                samples.append(
                    {
                        "repeat": repeat,
                        "solo": {
                            key: value
                            for key, value in solo.items()
                            if key != "output_rows"
                        },
                        "concurrent": {
                            key: value
                            for key, value in concurrent.items()
                            if key != "output_rows"
                        },
                        "throughput_speedup": (
                            concurrent["aggregate_output_tokens_per_second"]
                            / solo["aggregate_output_tokens_per_second"]
                        ),
                        "concurrent_vs_solo_parity": parity,
                    }
                )

            solo_consistency = verify_repeat_consistency(solo_repeats)
            concurrent_consistency = verify_repeat_consistency(concurrent_repeats)
            parity_passed = all(
                sample["concurrent_vs_solo_parity"]["matches"] for sample in samples
            )
            fixed_length = all(
                request["output_tokens"] == config.output_tokens
                for sample in samples
                for mode in ("solo", "concurrent")
                for request in sample[mode]["requests"]
            )
            solo_observations = [
                request for sample in samples for request in sample["solo"]["requests"]
            ]
            concurrent_observations = [
                request
                for sample in samples
                for request in sample["concurrent"]["requests"]
            ]
            result["concurrency_runs"].append(
                {
                    "concurrency": concurrency,
                    "samples": samples,
                    "summary": {
                        "solo_aggregate_output_tokens_per_second": _distribution(
                            [
                                sample["solo"]["aggregate_output_tokens_per_second"]
                                for sample in samples
                            ]
                        ),
                        "concurrent_aggregate_output_tokens_per_second": _distribution(
                            [
                                sample["concurrent"][
                                    "aggregate_output_tokens_per_second"
                                ]
                                for sample in samples
                            ]
                        ),
                        "throughput_speedup": _distribution(
                            [sample["throughput_speedup"] for sample in samples]
                        ),
                        "solo_request_metrics": _summarize_observations(
                            solo_observations
                        ),
                        "concurrent_request_metrics": _summarize_observations(
                            concurrent_observations
                        ),
                    },
                    "solo_repeat_consistency": solo_consistency,
                    "concurrent_repeat_consistency": concurrent_consistency,
                    "concurrent_vs_solo_parity_passed": parity_passed,
                    "fixed_output_length_passed": fixed_length,
                }
            )

        result["continuous_admission_probe"] = await _continuous_admission_probe(
            runtime,
            session_ids,
            prompts,
            config,
            sampling,
            clock,
        )
        result["cancellation_probe"] = await _cancellation_probe(
            runtime,
            session_ids[0],
            session_ids[1],
            prompts[0],
            config,
            sampling,
            clock,
        )
    finally:
        await runtime.close()

    result["gates"] = {
        "repeat_consistency": all(
            row["solo_repeat_consistency"]["matches"]
            and row["concurrent_repeat_consistency"]["matches"]
            for row in result["concurrency_runs"]
        ),
        "concurrent_vs_solo_parity": all(
            row["concurrent_vs_solo_parity_passed"]
            for row in result["concurrency_runs"]
        ),
        "fixed_output_length": all(
            row["fixed_output_length_passed"] for row in result["concurrency_runs"]
        ),
        "continuous_admission": result["continuous_admission_probe"]["passed"],
        "cancellation_and_recovery": result["cancellation_probe"]["passed"],
    }
    result["acceptance_passed"] = all(result["gates"].values())
    result["completed_utc"] = datetime.now(timezone.utc).isoformat()
    if config.output is not None:
        output_path = config.output.expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8"
        )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt-tokens", type=int, default=256)
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--concurrencies", type=parse_positive_ints, default=(1, 2, 4))
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=4)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--eager", dest="eager", action="store_true")
    mode.add_argument("--compiled", dest="eager", action="store_false")
    parser.set_defaults(eager=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--admission-long-output-tokens", type=int, default=64)
    parser.add_argument("--admission-short-output-tokens", type=int, default=2)
    parser.add_argument("--cancellation-output-tokens", type=int, default=16)
    parser.add_argument("--recovery-output-tokens", type=int, default=2)
    parser.add_argument("--probe-timeout-seconds", type=float, default=10.0)
    parser.add_argument("--cancellation-timeout-seconds", type=float, default=5.0)
    return parser


def config_from_args(args: argparse.Namespace) -> BenchmarkConfig:
    return BenchmarkConfig(
        model=args.model,
        output=args.output,
        prompt_tokens=args.prompt_tokens,
        output_tokens=args.output_tokens,
        concurrencies=tuple(args.concurrencies),
        warmups=args.warmups,
        repeats=args.repeats,
        max_context=args.max_context,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        eager=args.eager,
        seed=args.seed,
        admission_long_output_tokens=args.admission_long_output_tokens,
        admission_short_output_tokens=args.admission_short_output_tokens,
        cancellation_output_tokens=args.cancellation_output_tokens,
        recovery_output_tokens=args.recovery_output_tokens,
        probe_timeout_seconds=args.probe_timeout_seconds,
        cancellation_timeout_seconds=args.cancellation_timeout_seconds,
    )


def main(argv: Sequence[str] | None = None) -> int:
    config = config_from_args(build_parser().parse_args(argv))
    result = asyncio.run(run_benchmark_async(config))
    print(json.dumps(result, indent=2, default=str))
    return 0 if result["acceptance_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
