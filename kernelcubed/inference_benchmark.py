"""End-to-end latency, throughput, and memory benchmark for shared models."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import torch

from .benchmark import ModelSpec
from .chat import resolve_dtype
from .qwen35 import (
    configure_qwen35_fast_path,
    qwen35_dispatch_metadata,
)

SCHEMA_VERSION = 3
DEFAULT_MODEL_PATH = Path("/home/base/ai/qwen3.5-0.8b")
DEFAULT_PROMPT_TEXT = (
    "Financial research requires dated primary sources, explicit units, "
    "reproducible calculations, and a clear separation between sourced facts "
    "and inference. "
)


def parse_positive_ints(value: str) -> list[int]:
    try:
        values = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not values or any(item < 1 for item in values):
        raise argparse.ArgumentTypeError("values must be positive integers")
    return values


def percentile(values: Sequence[float], quantile: float) -> float:
    if not values:
        raise ValueError("cannot compute a percentile of no values")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between zero and one")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = quantile * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def repeat_to_length(token_ids: Sequence[int], length: int) -> list[int]:
    if length < 1:
        raise ValueError("length must be positive")
    if not token_ids:
        raise ValueError("cannot repeat an empty token sequence")
    copies = (length + len(token_ids) - 1) // len(token_ids)
    return (list(token_ids) * copies)[:length]


def build_prompt_batch(
    tokenized_prompts: Sequence[Sequence[int]],
    *,
    prompt_tokens: int,
    batch_size: int,
) -> torch.Tensor:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if len(tokenized_prompts) < batch_size:
        raise ValueError("not enough separately tokenized prompt variants")
    rows = [
        repeat_to_length(token_ids, prompt_tokens)
        for token_ids in tokenized_prompts[:batch_size]
    ]
    if len({tuple(row) for row in rows}) != batch_size:
        raise ValueError("prompt variants must remain distinct at the requested length")
    return torch.tensor(rows, dtype=torch.long)


def process_rss_bytes() -> int:
    try:
        resident_pages = int(Path("/proc/self/statm").read_text().split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE")
    except (OSError, IndexError, ValueError):
        maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(maximum * 1024)


def process_peak_rss_bytes() -> int:
    maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    multiplier = 1 if platform.system() == "Darwin" else 1024
    return int(maximum * multiplier)


def tensor_storage_bytes_by_device(value: Any) -> dict[str, int]:
    """Count unique tensor storages reachable from a cache-like object."""
    seen_objects: set[int] = set()
    seen_storages: set[tuple[str, int, int]] = set()
    totals: dict[str, int] = {}

    def visit(item: Any) -> None:
        if isinstance(item, torch.Tensor):
            storage = item.untyped_storage()
            device = str(item.device)
            size = int(storage.nbytes())
            pointer = int(storage.data_ptr()) if size else 0
            key = (device, pointer, size)
            if key not in seen_storages:
                seen_storages.add(key)
                totals[device] = totals.get(device, 0) + size
            return
        if item is None or isinstance(item, (str, bytes, int, float, bool)):
            return

        identity = id(item)
        if identity in seen_objects:
            return
        seen_objects.add(identity)

        if isinstance(item, Mapping):
            for key, child in item.items():
                visit(key)
                visit(child)
            return
        if isinstance(item, (list, tuple, set, frozenset)):
            for child in item:
                visit(child)
            return
        attributes = getattr(item, "__dict__", None)
        if isinstance(attributes, dict):
            for child in attributes.values():
                visit(child)

    visit(value)
    return totals


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def model_hashes(model_path: Path) -> dict[str, str]:
    candidates = [
        model_path / "config.json",
        model_path / "tokenizer.json",
        model_path / "tokenizer_config.json",
        model_path / "model.safetensors.index.json",
        *sorted(model_path.glob("model*.safetensors")),
    ]
    return {path.name: sha256_file(path) for path in candidates if path.is_file()}


def model_revision(model_path: Path) -> str | None:
    metadata = (
        model_path / ".cache" / "huggingface" / "download" / "config.json.metadata"
    )
    try:
        return metadata.read_text(encoding="utf-8").splitlines()[0].strip()
    except (OSError, IndexError):
        return None


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def git_metadata(root: Path) -> dict[str, Any]:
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


def gpu_metadata() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {}
    device = torch.device("cuda")
    properties = torch.cuda.get_device_properties(device)
    result: dict[str, Any] = {
        "name": properties.name,
        "compute_capability": f"{properties.major}.{properties.minor}",
        "total_memory_bytes": int(properties.total_memory),
    }
    try:
        query = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=uuid,driver_version,power.limit,temperature.gpu,"
                "clocks.gr,clocks.mem",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        fields = [item.strip() for item in query.split(",")]
        if len(fields) == 6:
            result["uuid"] = fields[0]
            result["driver_version"] = fields[1]
            for key, index, converter in (
                ("power_limit_watts", 2, float),
                ("temperature_c", 3, int),
                ("graphics_clock_mhz", 4, int),
                ("memory_clock_mhz", 5, int),
            ):
                try:
                    result[key] = converter(fields[index])
                except ValueError:
                    result[key] = None
    except (OSError, subprocess.CalledProcessError, ValueError):
        pass
    return result


class GenerationTimer:
    """Record a device event after every generated token."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.cpu_started = 0.0
        self.cpu_steps: list[float] = []
        self.start_event: torch.cuda.Event | None = None
        self.step_events: list[torch.cuda.Event] = []

    def start(self) -> None:
        self.cpu_steps.clear()
        self.step_events.clear()
        self.cpu_started = time.perf_counter()
        if self.device.type == "cuda":
            self.start_event = torch.cuda.Event(enable_timing=True)
            self.start_event.record()

    def __call__(
        self,
        input_ids: torch.Tensor,
        scores: torch.Tensor,
        **kwargs: Any,
    ) -> bool:
        del input_ids, scores, kwargs
        self.cpu_steps.append(time.perf_counter())
        if self.device.type == "cuda":
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self.step_events.append(event)
        return False

    def finish(self) -> tuple[float, list[float]]:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        wall_seconds = time.perf_counter() - self.cpu_started
        if self.start_event is not None and self.step_events:
            steps = [
                self.start_event.elapsed_time(event) / 1000.0
                for event in self.step_events
            ]
        else:
            steps = [timestamp - self.cpu_started for timestamp in self.cpu_steps]
        return wall_seconds, steps


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def cleanup_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        synchronize(device)


def output_hash(output_ids: torch.Tensor) -> str:
    values = output_ids.detach().cpu().tolist()
    encoded = json.dumps(values, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_repeat_consistency(
    outputs: Sequence[torch.Tensor],
) -> dict[str, Any]:
    """Require every measured repeat to produce the same token tensor."""
    if not outputs:
        raise ValueError("repeat consistency requires at least one output")
    reference = outputs[0]
    mismatch_details: list[dict[str, Any]] = []
    for repeat_index, output in enumerate(outputs[1:], start=1):
        if torch.equal(output, reference):
            continue
        detail: dict[str, Any] = {
            "repeat": repeat_index,
            "output_sha256": output_hash(output),
        }
        if output.shape != reference.shape:
            detail["reference_shape"] = list(reference.shape)
            detail["output_shape"] = list(output.shape)
        else:
            row, position = (output != reference).nonzero(as_tuple=False)[0].tolist()
            detail.update(
                {
                    "row": row,
                    "first_difference": position,
                    "reference_token_id": int(reference[row, position]),
                    "output_token_id": int(output[row, position]),
                }
            )
        mismatch_details.append(detail)
    return {
        "matches": not mismatch_details,
        "reference_output_sha256": output_hash(reference),
        "mismatched_repeats": [detail["repeat"] for detail in mismatch_details],
        "mismatch_details": mismatch_details,
    }


def run_generation(
    model: Any,
    input_ids: torch.Tensor,
    *,
    output_tokens: int,
    cache_implementation: str,
    max_context: int,
    compile_model: bool,
    pad_token_id: int,
    device: torch.device,
) -> tuple[dict[str, Any], torch.Tensor]:
    from transformers import CompileConfig, StoppingCriteriaList

    if input_ids.shape[1] + output_tokens > max_context:
        raise ValueError("prompt plus output exceeds max_context")

    gc.collect()
    synchronize(device)
    baseline_allocated = (
        int(torch.cuda.memory_allocated(device)) if device.type == "cuda" else 0
    )
    baseline_reserved = (
        int(torch.cuda.memory_reserved(device)) if device.type == "cuda" else 0
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    timer = GenerationTimer(device)
    timer.start()
    options: dict[str, Any] = {
        "attention_mask": torch.ones_like(input_ids),
        "max_new_tokens": output_tokens,
        "min_new_tokens": output_tokens,
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": pad_token_id,
        "return_dict_in_generate": True,
        "cache_implementation": cache_implementation,
        "stopping_criteria": StoppingCriteriaList([timer]),
    }
    if "static" in cache_implementation:
        options["max_cache_len"] = max_context
    if compile_model:
        options["compile_config"] = CompileConfig(
            fullgraph=False,
            dynamic=False,
            mode="reduce-overhead",
        )

    rss_before = process_rss_bytes()
    with torch.inference_mode():
        generated = model.generate(input_ids=input_ids, **options)
    wall_seconds, step_seconds = timer.finish()
    rss_after = process_rss_bytes()

    output_ids = generated.sequences[:, input_ids.shape[1] :].detach().cpu()
    if output_ids.shape != (input_ids.shape[0], output_tokens):
        raise RuntimeError(
            "generation did not return the requested fixed output length"
        )

    cache = generated.past_key_values
    cache_bytes = tensor_storage_bytes_by_device(cache)
    allocated_after = (
        int(torch.cuda.memory_allocated(device)) if device.type == "cuda" else 0
    )
    reserved_after = (
        int(torch.cuda.memory_reserved(device)) if device.type == "cuda" else 0
    )
    peak_allocated = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    )
    peak_reserved = (
        int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else 0
    )

    batch_size = int(input_ids.shape[0])
    generated_count = batch_size * output_tokens
    first_token_seconds = step_seconds[0] if step_seconds else None
    inter_token_seconds = [
        current - previous for previous, current in zip(step_seconds, step_seconds[1:])
    ]
    decode_seconds = (
        step_seconds[-1] - step_seconds[0] if len(step_seconds) > 1 else 0.0
    )
    sample = {
        "wall_seconds": wall_seconds,
        "device_step_count": len(step_seconds),
        "ttft_seconds": first_token_seconds,
        "inter_token_seconds": inter_token_seconds,
        "aggregate_output_tokens_per_second": (
            generated_count / wall_seconds if wall_seconds > 0.0 else 0.0
        ),
        "aggregate_decode_tokens_per_second": (
            batch_size * (output_tokens - 1) / decode_seconds
            if decode_seconds > 0.0
            else None
        ),
        "prefill_tokens_per_second": (
            batch_size * input_ids.shape[1] / first_token_seconds
            if first_token_seconds
            else None
        ),
        "gpu_peak_extra_allocated_bytes": max(0, peak_allocated - baseline_allocated),
        "gpu_peak_extra_reserved_bytes": max(0, peak_reserved - baseline_reserved),
        "gpu_baseline_allocated_bytes": baseline_allocated,
        "gpu_baseline_reserved_bytes": baseline_reserved,
        "gpu_post_generation_allocated_bytes": allocated_after,
        "gpu_post_generation_reserved_bytes": reserved_after,
        "gpu_peak_allocated_bytes": peak_allocated,
        "gpu_peak_reserved_bytes": peak_reserved,
        "cache_tensor_bytes_by_device": cache_bytes,
        "rss_before_bytes": rss_before,
        "rss_after_bytes": rss_after,
        "process_peak_rss_bytes": process_peak_rss_bytes(),
        "output_sha256": output_hash(output_ids),
    }
    del generated, cache
    return sample, output_ids


def summarize_samples(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    wall = [float(sample["wall_seconds"]) for sample in samples]
    throughput = [
        float(sample["aggregate_output_tokens_per_second"]) for sample in samples
    ]
    ttft = [
        float(sample["ttft_seconds"])
        for sample in samples
        if sample["ttft_seconds"] is not None
    ]
    itl = [
        float(value) for sample in samples for value in sample["inter_token_seconds"]
    ]
    return {
        "median_wall_seconds": statistics.median(wall),
        "p95_wall_seconds": percentile(wall, 0.95),
        "median_ttft_seconds": statistics.median(ttft) if ttft else None,
        "p95_ttft_seconds": percentile(ttft, 0.95) if ttft else None,
        "median_itl_seconds": statistics.median(itl) if itl else None,
        "p95_itl_seconds": percentile(itl, 0.95) if itl else None,
        "median_aggregate_output_tokens_per_second": statistics.median(throughput),
        "p95_gpu_peak_allocated_bytes": int(
            percentile(
                [float(sample["gpu_peak_allocated_bytes"]) for sample in samples],
                0.95,
            )
        ),
        "p95_gpu_peak_reserved_bytes": int(
            percentile(
                [float(sample["gpu_peak_reserved_bytes"]) for sample in samples],
                0.95,
            )
        ),
    }


def verify_serial_parity(
    model: Any,
    input_ids: torch.Tensor,
    expected: torch.Tensor,
    *,
    args: argparse.Namespace,
    pad_token_id: int,
    device: torch.device,
) -> dict[str, Any]:
    mismatches: list[int] = []
    mismatch_details: list[dict[str, Any]] = []
    serial_hashes: list[str] = []
    for index in range(input_ids.shape[0]):
        _, output = run_generation(
            model,
            input_ids[index : index + 1],
            output_tokens=args.output_tokens,
            cache_implementation=args.cache_implementation,
            max_context=args.max_context,
            compile_model=args.compile_model,
            pad_token_id=pad_token_id,
            device=device,
        )
        serial_hashes.append(output_hash(output))
        if not torch.equal(output[0], expected[index]):
            batched_ids = [int(token) for token in expected[index].tolist()]
            serial_ids = [int(token) for token in output[0].tolist()]
            first_difference = next(
                position
                for position, (batched, serial) in enumerate(
                    zip(batched_ids, serial_ids)
                )
                if batched != serial
            )
            mismatches.append(index)
            mismatch_details.append(
                {
                    "row": index,
                    "first_difference": first_difference,
                    "batched_output_ids": batched_ids,
                    "serial_output_ids": serial_ids,
                }
            )
    return {
        "matches": not mismatches,
        "mismatched_rows": mismatches,
        "mismatch_details": mismatch_details,
        "serial_output_sha256": serial_hashes,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark shared-model synchronous batches with latency and "
            "GPU/host-memory telemetry."
        )
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--dtype",
        choices=["bfloat16", "float16"],
        default="bfloat16",
    )
    parser.add_argument(
        "--qwen35-fast-path",
        choices=["auto", "torch"],
        default="auto",
        help="use installed FLA/causal-conv kernels or force the exact Torch reference",
    )
    parser.add_argument(
        "--attention-backend",
        choices=["sdpa", "eager"],
        default="sdpa",
    )
    parser.add_argument(
        "--cache-implementation",
        choices=["dynamic", "static", "offloaded", "offloaded_static"],
        default="dynamic",
    )
    parser.add_argument("--compile", dest="compile_model", action="store_true")
    parser.add_argument(
        "--batch-sizes",
        type=parse_positive_ints,
        default=[1, 2, 4],
    )
    parser.add_argument("--prompt-tokens", type=int, default=512)
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--verify-serial",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--output", type=Path)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    for name in (
        "prompt_tokens",
        "output_tokens",
        "max_context",
        "repeats",
    ):
        if int(getattr(args, name)) < 1:
            raise ValueError(f"{name} must be positive")
    if args.warmups < 0:
        raise ValueError("warmups cannot be negative")
    if args.prompt_tokens + args.output_tokens > args.max_context:
        raise ValueError("prompt plus output exceeds max_context")
    if args.compile_model and "static" not in args.cache_implementation:
        raise ValueError("--compile requires a static cache implementation")


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    model_path = args.model.expanduser().resolve()
    if not model_path.is_dir():
        raise ValueError(f"model directory does not exist: {model_path}")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    torch.manual_seed(args.seed)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    qwen35_fast_path_effective = configure_qwen35_fast_path(args.qwen35_fast_path)
    cleanup_cuda(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    rss_before_load = process_rss_bytes()
    load_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=resolve_dtype(args.dtype),
        attn_implementation=args.attention_backend,
        local_files_only=True,
    )
    model.to(device)
    model.eval()
    synchronize(device)
    load_seconds = time.perf_counter() - load_started

    model_allocated = (
        int(torch.cuda.memory_allocated(device)) if device.type == "cuda" else 0
    )
    model_reserved = (
        int(torch.cuda.memory_reserved(device)) if device.type == "cuda" else 0
    )
    load_peak_allocated = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    parameter_bytes = sum(
        parameter.numel() * parameter.element_size() for parameter in model.parameters()
    )

    prompt_texts = [
        f"Financial research stream {index}. {DEFAULT_PROMPT_TEXT}"
        for index in range(max(args.batch_sizes))
    ]
    tokenized_prompts = [
        tokenizer.encode(text, add_special_tokens=False) for text in prompt_texts
    ]
    if any(not token_ids for token_ids in tokenized_prompts):
        raise RuntimeError("a benchmark prompt tokenized to no tokens")
    pad_token_id = tokenizer.eos_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        raise RuntimeError("tokenizer has neither EOS nor padding token")

    spec = ModelSpec.from_config(model_path)
    spec.validate()
    root = Path(__file__).resolve().parents[1]
    source_paths = (
        Path(__file__).resolve(),
        root / "kernelcubed" / "benchmark.py",
        root / "kernelcubed" / "chat.py",
        root / "kernelcubed" / "qwen35.py",
    )
    source_hashes = {
        str(path.relative_to(root)): sha256_file(path) for path in source_paths
    }
    result: dict[str, Any] = {
        "benchmark_source_sha256": source_hashes["kernelcubed/inference_benchmark.py"],
        "source_sha256": source_hashes,
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "git": git_metadata(root),
        "model": {
            "path": str(model_path),
            "revision": model_revision(model_path),
            "class": type(model).__name__,
            "config_class": type(model.config).__name__,
            "spec": {
                "model_type": spec.model_type,
                "num_hidden_layers": spec.num_hidden_layers,
                "num_full_attention_layers": spec.num_full_attention_layers,
                "num_attention_heads": spec.num_attention_heads,
                "num_key_value_heads": spec.num_key_value_heads,
                "head_dim": spec.head_dim,
                "max_position_embeddings": spec.max_position_embeddings,
                "full_attention_kv_bytes_per_token_bf16": spec.kv_bytes_per_token(2),
            },
            "hashes": model_hashes(model_path),
            "parameter_count": parameter_count,
            "parameter_bytes": parameter_bytes,
            "load_seconds": load_seconds,
            "rss_before_load_bytes": rss_before_load,
            "rss_after_load_bytes": process_rss_bytes(),
            "gpu_allocated_after_load_bytes": model_allocated,
            "gpu_reserved_after_load_bytes": model_reserved,
            "gpu_peak_allocated_during_load_bytes": load_peak_allocated,
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": package_version("transformers"),
            "flash_linear_attention": package_version("flash-linear-attention"),
            "causal_conv1d": package_version("causal-conv1d"),
            "vllm": package_version("vllm"),
            "cuda_runtime": torch.version.cuda,
            "dtype": args.dtype,
            "full_attention_backend": args.attention_backend,
            "cache_implementation": args.cache_implementation,
            "compile": args.compile_model,
            "qwen35_fast_path_requested": args.qwen35_fast_path,
            "qwen35_fast_path_effective": qwen35_fast_path_effective,
            "qwen35_dispatch": qwen35_dispatch_metadata(model),
            "allocator_state_between_runs": "warm",
            "flash_linear_attention_available": (
                importlib.util.find_spec("fla") is not None
            ),
            "causal_conv1d_available": (
                importlib.util.find_spec("causal_conv1d") is not None
            ),
        },
        "gpu": gpu_metadata(),
        "workload": {
            "batch_sizes": args.batch_sizes,
            "prompt_tokens": args.prompt_tokens,
            "output_tokens": args.output_tokens,
            "max_context": args.max_context,
            "warmups": args.warmups,
            "repeats": args.repeats,
            "seed": args.seed,
            "verify_serial": args.verify_serial,
            "prompt_variants": prompt_texts,
        },
        "batches": [],
    }

    for batch_size in args.batch_sizes:
        host_ids = build_prompt_batch(
            tokenized_prompts,
            prompt_tokens=args.prompt_tokens,
            batch_size=batch_size,
        )
        input_ids = host_ids.to(device)
        for _ in range(args.warmups):
            run_generation(
                model,
                input_ids,
                output_tokens=args.output_tokens,
                cache_implementation=args.cache_implementation,
                max_context=args.max_context,
                compile_model=args.compile_model,
                pad_token_id=pad_token_id,
                device=device,
            )

        samples: list[dict[str, Any]] = []
        repeat_outputs: list[torch.Tensor] = []
        for _ in range(args.repeats):
            sample, output_ids = run_generation(
                model,
                input_ids,
                output_tokens=args.output_tokens,
                cache_implementation=args.cache_implementation,
                max_context=args.max_context,
                compile_model=args.compile_model,
                pad_token_id=pad_token_id,
                device=device,
            )
            samples.append(sample)
            repeat_outputs.append(output_ids)

        repeat_consistency = verify_repeat_consistency(repeat_outputs)
        expected_output = repeat_outputs[0]
        parity = (
            verify_serial_parity(
                model,
                input_ids,
                expected_output,
                args=args,
                pad_token_id=pad_token_id,
                device=device,
            )
            if args.verify_serial
            else None
        )
        result["batches"].append(
            {
                "batch_size": batch_size,
                "estimated_full_attention_cache_bytes": (
                    spec.kv_bytes_per_token(2)
                    * batch_size
                    * (args.prompt_tokens + args.output_tokens - 1)
                ),
                "summary": summarize_samples(samples),
                "repeat_consistency": repeat_consistency,
                "serial_parity": parity,
                "samples": samples,
            }
        )

    result["repeat_consistency_passed"] = all(
        batch["repeat_consistency"]["matches"] for batch in result["batches"]
    )
    result["serial_parity_passed"] = (
        all(
            batch["serial_parity"] is not None and batch["serial_parity"]["matches"]
            for batch in result["batches"]
        )
        if args.verify_serial
        else None
    )
    result["acceptance_passed"] = (
        result["repeat_consistency_passed"]
        and result["serial_parity_passed"] is not False
    )
    result["completed_utc"] = datetime.now(timezone.utc).isoformat()
    if args.output is not None:
        output_path = args.output.expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result, indent=2) + "\n",
            encoding="utf-8",
        )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_benchmark(args)
    print(json.dumps(result, indent=2))
    return 0 if result["acceptance_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
