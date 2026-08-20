"""Sustained closed-loop serving benchmark for finance-agent workloads.

This benchmark is deliberately separate from the finance capability evaluator.
It forces greedy generation past EOS to exact 256--512-token budgets, so its
answers are not meaningful quality samples.  It measures whether one vLLM
engine can serve 1/2/4/8 logical agent streams predictably within laptop memory
limits.  Eight logical agents are not eight model replicas; by default they
share four active sequence slots and exercise scheduler queueing.

The orchestration accepts injected runtime, tokenizer, clock, sleeper, and
telemetry dependencies so workload and acceptance behavior can be tested on a
CPU without importing vLLM.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import math
import os
import platform
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from .continuous_benchmark import (
    _engine_provenance,
    _git_metadata,
    _model_hashes,
    _model_revision,
    output_hash,
    parse_positive_ints,
    percentile,
    sha256_file,
)
from .vllm_runtime import VLLMGenerationResult, VLLMRuntime, VLLMSampling

SCHEMA_VERSION = 2
MIB = 2**20
NVIDIA_SMI_TIMEOUT_SECONDS = 5.0
DEFAULT_MODEL_PATH = Path("/home/base/ai/qwen3.5-0.8b")
DEFAULT_WORKLOAD_PATH = (
    Path(__file__).resolve().parents[1]
    / "benchmarks"
    / "agent-finance-soak"
    / "workload.json"
)
_SYSTEM_PROMPT = (
    "You are an evidence-first public-equity research assistant. Preserve units "
    "and fiscal periods, distinguish sourced facts from inference, make every "
    "calculation reproducible, and identify uncertainty."
)


@dataclass(frozen=True)
class WorkloadProfile:
    """One deterministic prompt and forced output-token budget."""

    profile_id: str
    prompt: str
    output_tokens: int


@dataclass(frozen=True)
class SoakConfig:
    """Configuration shared by request-count smoke and duration soak modes."""

    model: Path = DEFAULT_MODEL_PATH
    output: Path | None = None
    workload: Path = DEFAULT_WORKLOAD_PATH
    mode: str = "smoke"
    agent_counts: tuple[int, ...] = (1, 2, 4, 8)
    requests_per_agent: int = 2
    duration_seconds: float = 300.0
    arrival_stagger_seconds: float = 0.05
    think_time_seconds: float = 0.0
    max_context: int = 4096
    max_num_seqs: int = 4
    max_num_batched_tokens: int = 2048
    gpu_memory_utilization: float = 0.50
    eager: bool = False
    seed: int = 0
    request_timeout_seconds: float = 180.0
    checkpoint_interval_seconds: float = 30.0
    telemetry_interval_seconds: float = 1.0
    inter_tier_cooldown_seconds: float = 0.0
    cooldown_resume_max_gpu_temperature_c: float | None = None
    cooldown_resume_stability_seconds: float = 0.0
    max_gpu_temperature_c: float | None = None
    max_request_records_per_tier: int = 10_000
    max_telemetry_samples: int = 2_048
    require_telemetry: bool = True
    min_gpu_headroom_bytes: int = 512 * MIB
    min_host_available_bytes: int = 2 * 1024 * MIB
    max_gpu_memory_drift_bytes: int = 256 * MIB
    max_host_memory_drift_bytes: int = 512 * MIB
    min_fairness: float = 0.80


TelemetryProvider = Callable[[], Mapping[str, Any] | Awaitable[Mapping[str, Any]]]
Sleeper = Callable[[float], Awaitable[Any]]


def _optional_float(value: str) -> float | None:
    normalized = value.strip()
    if normalized in {"", "N/A", "[N/A]", "Not Supported"}:
        return None
    try:
        return float(normalized)
    except ValueError:
        return None


class SystemTelemetry:
    """Best-effort whole-GPU, process-tree, and system-memory telemetry."""

    def __init__(self) -> None:
        self._process = None
        self._psutil = None
        self._psutil_errors: tuple[type[BaseException], ...] = (
            OSError,
            RuntimeError,
        )
        try:
            import psutil
        except ImportError:
            return
        self._psutil = psutil
        psutil_error = getattr(psutil, "Error", None)
        if isinstance(psutil_error, type) and issubclass(psutil_error, BaseException):
            self._psutil_errors = (*self._psutil_errors, psutil_error)
        try:
            self._process = psutil.Process()
        except self._psutil_errors:
            self._process = None

    def _rss_bytes(self) -> int | None:
        if self._process is None:
            return None
        try:
            processes = [self._process, *self._process.children(recursive=True)]
            return sum(process.memory_info().rss for process in processes)
        except self._psutil_errors:
            return None

    def __call__(self) -> Mapping[str, Any]:
        sample: dict[str, Any] = {
            "provider": "nvidia-smi+psutil",
            "host_rss_bytes": self._rss_bytes(),
        }
        if self._psutil is not None:
            try:
                sample["system_available_ram_bytes"] = int(
                    self._psutil.virtual_memory().available
                )
                sample["system_swap_free_bytes"] = int(self._psutil.swap_memory().free)
            except self._psutil_errors:
                pass
        try:
            line = subprocess.run(
                [
                    "nvidia-smi",
                    (
                        "--query-gpu=uuid,utilization.gpu,temperature.gpu,power.draw,"
                        "memory.used,memory.free,memory.total"
                    ),
                    "--format=csv,noheader,nounits",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=NVIDIA_SMI_TIMEOUT_SECONDS,
            ).stdout.splitlines()[0]
            uuid, utilization, temperature, power, used, free, total = (
                item.strip() for item in line.split(",")
            )
            sample["gpu_uuid"] = uuid or None
            for key, raw in (
                ("gpu_utilization_percent", utilization),
                ("gpu_temperature_c", temperature),
                ("gpu_power_watts", power),
            ):
                sample[key] = _optional_float(raw)
            for key, raw in (
                ("gpu_used_bytes", used),
                ("gpu_free_bytes", free),
                ("gpu_total_bytes", total),
            ):
                value = _optional_float(raw)
                sample[key] = None if value is None else int(value * MIB)
        except (
            OSError,
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
            IndexError,
            ValueError,
        ):
            pass
        return sample


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _optional_text(value: str) -> str | None:
    normalized = value.strip()
    if normalized in {"", "N/A", "[N/A]", "Not Supported"}:
        return None
    return normalized


def _gpu_metadata() -> dict[str, Any]:
    """Return N/A-safe hardware identity for archival result comparison."""
    result: dict[str, Any] = {
        "name": None,
        "uuid": None,
        "driver_version": None,
        "compute_capability": None,
        "total_memory_bytes": None,
        "nvidia_smi_total_memory_bytes": None,
    }
    try:
        import torch

        if torch.cuda.is_available():
            properties = torch.cuda.get_device_properties(0)
            result.update(
                {
                    "name": str(properties.name),
                    "compute_capability": (
                        f"{int(properties.major)}.{int(properties.minor)}"
                    ),
                    "total_memory_bytes": int(properties.total_memory),
                }
            )
    except (ImportError, RuntimeError, ValueError):
        pass

    try:
        line = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,driver_version,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=NVIDIA_SMI_TIMEOUT_SECONDS,
        ).stdout.splitlines()[0]
        name, uuid, driver, total_mib = (item.strip() for item in line.split(","))
        nvidia_total = _optional_float(total_mib)
        nvidia_total_bytes = None if nvidia_total is None else int(nvidia_total * MIB)
        result.update(
            {
                "name": _optional_text(name) or result["name"],
                "uuid": _optional_text(uuid),
                "driver_version": _optional_text(driver),
                "total_memory_bytes": (
                    result["total_memory_bytes"] or nvidia_total_bytes
                ),
                "nvidia_smi_total_memory_bytes": nvidia_total_bytes,
            }
        )
    except (
        OSError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        IndexError,
        ValueError,
    ):
        pass
    return result


def _sha256_text(value: str) -> str:
    import hashlib

    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _distribution(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {}
    rows = [float(value) for value in values]
    return {
        "min": min(rows),
        "p50": percentile(rows, 0.50),
        "p95": percentile(rows, 0.95),
        "p99": percentile(rows, 0.99),
        "max": max(rows),
        "mean": sum(rows) / len(rows),
    }


def _jain_index(values: Sequence[float]) -> float:
    rows = [max(0.0, float(value)) for value in values]
    if not rows or not any(rows):
        return 0.0
    return sum(rows) ** 2 / (len(rows) * sum(value * value for value in rows))


def load_workload(path: Path) -> tuple[WorkloadProfile, ...]:
    """Load and validate the committed forced-length workload contract."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot load workload {path}: {exc}") from exc
    if payload.get("schema_version") != 1:
        raise ValueError("workload schema_version must be 1")
    raw_profiles = payload.get("profiles")
    if not isinstance(raw_profiles, list) or len(raw_profiles) < 8:
        raise ValueError("workload must define at least eight profiles")
    profiles: list[WorkloadProfile] = []
    for index, raw in enumerate(raw_profiles):
        if not isinstance(raw, dict):
            raise TypeError(f"workload profile {index} must be an object")
        profile_id = raw.get("id")
        prompt = raw.get("prompt")
        output_tokens = raw.get("output_tokens")
        if not isinstance(profile_id, str) or not profile_id.strip():
            raise ValueError(f"workload profile {index} has an invalid id")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"workload profile {profile_id} has an invalid prompt")
        if type(output_tokens) is not int or not 256 <= output_tokens <= 512:
            raise ValueError(
                f"workload profile {profile_id} output_tokens must be in [256, 512]"
            )
        profiles.append(WorkloadProfile(profile_id, prompt, output_tokens))
    identifiers = [profile.profile_id for profile in profiles]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("workload profile ids must be unique")
    lengths = {profile.output_tokens for profile in profiles}
    if min(lengths) != 256 or max(lengths) != 512 or len(lengths) < 4:
        raise ValueError(
            "workload must span 256 through 512 tokens with at least four budgets"
        )
    return tuple(profiles)


def validate_config(config: SoakConfig) -> None:
    if config.mode not in {"smoke", "soak"}:
        raise ValueError("mode must be 'smoke' or 'soak'")
    if not config.agent_counts or any(value < 1 for value in config.agent_counts):
        raise ValueError("agent_counts must contain positive values")
    if len(set(config.agent_counts)) != len(config.agent_counts):
        raise ValueError("agent_counts must not contain duplicates")
    if max(config.agent_counts) > 8:
        raise ValueError("this workload supports at most eight logical agents")
    if config.max_num_seqs > 8:
        raise ValueError("this workload supports at most eight active sequences")
    for name in (
        "requests_per_agent",
        "max_context",
        "max_num_seqs",
        "max_num_batched_tokens",
        "max_request_records_per_tier",
        "max_telemetry_samples",
    ):
        if int(getattr(config, name)) < 1:
            raise ValueError(f"{name} must be positive")
    for name in (
        "duration_seconds",
        "request_timeout_seconds",
        "checkpoint_interval_seconds",
        "telemetry_interval_seconds",
    ):
        if float(getattr(config, name)) <= 0:
            raise ValueError(f"{name} must be positive")
    if config.arrival_stagger_seconds < 0 or config.think_time_seconds < 0:
        raise ValueError("arrival stagger and think time cannot be negative")
    if (
        not math.isfinite(config.inter_tier_cooldown_seconds)
        or config.inter_tier_cooldown_seconds < 0
    ):
        raise ValueError("inter_tier_cooldown_seconds must be finite and nonnegative")
    if (
        not math.isfinite(config.cooldown_resume_stability_seconds)
        or config.cooldown_resume_stability_seconds < 0
    ):
        raise ValueError(
            "cooldown_resume_stability_seconds must be finite and nonnegative"
        )
    resume_temperature = config.cooldown_resume_max_gpu_temperature_c
    if resume_temperature is None:
        if config.cooldown_resume_stability_seconds != 0:
            raise ValueError("cooldown resume stability requires a resume temperature")
    else:
        if not math.isfinite(resume_temperature) or resume_temperature <= 0:
            raise ValueError(
                "cooldown_resume_max_gpu_temperature_c must be finite and positive"
            )
        if config.cooldown_resume_stability_seconds <= 0:
            raise ValueError(
                "cooldown resume temperature requires positive stability seconds"
            )
    if config.max_gpu_temperature_c is not None and (
        not math.isfinite(config.max_gpu_temperature_c)
        or config.max_gpu_temperature_c <= 0
    ):
        raise ValueError(
            "max_gpu_temperature_c must be finite and positive when configured"
        )
    if (
        resume_temperature is not None
        and config.max_gpu_temperature_c is not None
        and resume_temperature >= config.max_gpu_temperature_c
    ):
        raise ValueError("cooldown resume temperature must be below the thermal cutoff")
    if config.max_num_batched_tokens < config.max_num_seqs:
        raise ValueError("max_num_batched_tokens must be at least max_num_seqs")
    if not 0 < config.gpu_memory_utilization <= 1:
        raise ValueError("gpu_memory_utilization must be in (0, 1]")
    if not 0 < config.min_fairness <= 1:
        raise ValueError("min_fairness must be in (0, 1]")
    for name in (
        "min_gpu_headroom_bytes",
        "min_host_available_bytes",
        "max_gpu_memory_drift_bytes",
        "max_host_memory_drift_bytes",
    ):
        if int(getattr(config, name)) < 0:
            raise ValueError(f"{name} cannot be negative")
    if config.mode == "smoke":
        for agents in config.agent_counts:
            if agents * config.requests_per_agent > config.max_request_records_per_tier:
                raise ValueError("smoke request count exceeds per-tier artifact bound")
    if (
        config.mode == "soak"
        and config.duration_seconds
        <= (max(config.agent_counts) - 1) * config.arrival_stagger_seconds
    ):
        raise ValueError("soak duration must exceed the largest arrival stagger")


def _coerce_token_ids(value: Any) -> tuple[int, ...]:
    if isinstance(value, Mapping):
        value = value.get("input_ids")
    if hasattr(value, "tolist"):
        value = value.tolist()
    if (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
        and len(value) == 1
        and isinstance(value[0], Sequence)
        and not isinstance(value[0], (str, bytes))
    ):
        value = value[0]
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError("tokenizer did not return a token sequence")
    tokens = tuple(int(token) for token in value)
    if not tokens:
        raise ValueError("a workload prompt tokenized to no tokens")
    return tokens


def encode_profiles(
    tokenizer: Any,
    profiles: Sequence[WorkloadProfile],
) -> tuple[tuple[int, ...], ...]:
    """Render Qwen chat prompts when available, with an encode-only fallback."""
    prompts: list[tuple[int, ...]] = []
    for profile in profiles:
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": profile.prompt},
        ]
        apply_template = getattr(tokenizer, "apply_chat_template", None)
        if callable(apply_template):
            try:
                encoded = apply_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                encoded = apply_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                )
        else:
            encoded = tokenizer.encode(
                f"{_SYSTEM_PROMPT}\n\n{profile.prompt}",
                add_special_tokens=False,
            )
        prompts.append(_coerce_token_ids(encoded))
    if len(set(prompts)) != len(prompts):
        raise ValueError("tokenized workload prompts must be distinct")
    return tuple(prompts)


def _atomic_write_json(
    path: Path,
    payload: Mapping[str, Any],
    *,
    replace_existing: bool,
) -> None:
    """Write one recoverable checkpoint without exposing a partial JSON file."""
    target = path.expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, indent=2, default=str)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if replace_existing:
            os.replace(temporary, target)
        else:
            # The temporary file is complete and fsynced before this atomic,
            # exclusive link. A second run cannot replace prior evidence.
            os.link(temporary, target)
            temporary.unlink()
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


async def _telemetry_sample(
    provider: TelemetryProvider,
    *,
    clock: Callable[[], float],
    phase: str,
) -> dict[str, Any]:
    # ``nvidia-smi`` is a subprocess and can take tens of milliseconds under
    # WSL. Keep it off the event loop so telemetry does not inflate stream
    # latency or delay closed-loop request admission.
    value = (
        await asyncio.to_thread(provider)
        if isinstance(provider, SystemTelemetry)
        else provider()
    )
    if inspect.isawaitable(value):
        value = await value
    if not isinstance(value, Mapping):
        raise TypeError("telemetry provider must return a mapping")
    sample = {
        key: value.get(key)
        for key in (
            "provider",
            "gpu_uuid",
            "gpu_utilization_percent",
            "gpu_temperature_c",
            "gpu_power_watts",
            "gpu_used_bytes",
            "gpu_free_bytes",
            "gpu_total_bytes",
            "host_rss_bytes",
            "system_available_ram_bytes",
            "system_swap_free_bytes",
        )
    }
    sample.update({"phase": phase, "timestamp_seconds": float(clock())})
    for key in (
        "gpu_used_bytes",
        "gpu_free_bytes",
        "gpu_total_bytes",
        "host_rss_bytes",
        "system_available_ram_bytes",
        "system_swap_free_bytes",
    ):
        if sample[key] is not None:
            sample[key] = int(sample[key])
    for key in (
        "gpu_utilization_percent",
        "gpu_temperature_c",
        "gpu_power_watts",
    ):
        if sample[key] is not None:
            sample[key] = float(sample[key])
    return sample


def _queue_state(runtime: Any) -> dict[str, Any]:
    depth = getattr(runtime, "queue_depth", None)
    statuses = None
    list_sessions = getattr(runtime, "list_sessions", None)
    if callable(list_sessions):
        statuses = list_sessions()
    pending = None
    active = None
    if statuses is not None:
        pending = sum(int(status.pending_requests) for status in statuses)
        active = sum(len(status.active_request_ids) for status in statuses)
    return {
        "adapter_queue_depth": int(depth) if depth is not None else None,
        "pending_requests": pending,
        "active_request_ids": active,
    }


def _queue_is_drained(state: Mapping[str, Any]) -> bool:
    known = [
        value
        for value in (
            state.get("adapter_queue_depth"),
            state.get("pending_requests"),
            state.get("active_request_ids"),
        )
        if value is not None
    ]
    return bool(known) and all(value == 0 for value in known)


class _CooldownResumeTracker:
    """Track an observed continuous cool-temperature window for tier admission."""

    def __init__(
        self,
        max_gpu_temperature_c: float | None,
        stability_seconds: float,
    ) -> None:
        self.max_gpu_temperature_c = max_gpu_temperature_c
        self.stability_seconds = stability_seconds
        self.ready = asyncio.Event()
        self.active = False
        self.sample_count = 0
        self.numeric_temperature_sample_count = 0
        self.stable_since_seconds: float | None = None
        self.observed_stable_seconds = 0.0
        self.last_sample_timestamp_seconds: float | None = None
        self.last_temperature_c: float | None = None

    @property
    def enabled(self) -> bool:
        return self.max_gpu_temperature_c is not None

    def start(self) -> None:
        self.active = self.enabled
        self.ready.clear()
        self.sample_count = 0
        self.numeric_temperature_sample_count = 0
        self.stable_since_seconds = None
        self.observed_stable_seconds = 0.0
        self.last_sample_timestamp_seconds = None
        self.last_temperature_c = None

    def stop(self) -> None:
        self.active = False

    def observe(self, sample: Mapping[str, Any]) -> None:
        if not self.active:
            return
        self.sample_count += 1
        try:
            timestamp = float(sample.get("timestamp_seconds"))
        except (TypeError, ValueError):
            timestamp = math.nan
        try:
            temperature = float(sample.get("gpu_temperature_c"))
        except (TypeError, ValueError):
            temperature = math.nan

        self.last_sample_timestamp_seconds = (
            timestamp if math.isfinite(timestamp) else None
        )
        self.last_temperature_c = temperature if math.isfinite(temperature) else None
        if not math.isfinite(timestamp) or not math.isfinite(temperature):
            self._reset_stability()
            return

        self.numeric_temperature_sample_count += 1
        if (
            self.max_gpu_temperature_c is None
            or temperature > self.max_gpu_temperature_c
        ):
            self._reset_stability()
            return
        if self.stable_since_seconds is None or timestamp < self.stable_since_seconds:
            self.stable_since_seconds = timestamp
        self.observed_stable_seconds = max(
            0.0,
            timestamp - self.stable_since_seconds,
        )
        if self.observed_stable_seconds >= self.stability_seconds:
            self.ready.set()

    def snapshot(self) -> dict[str, Any]:
        return {
            "configured_max_gpu_temperature_c": self.max_gpu_temperature_c,
            "configured_stability_seconds": self.stability_seconds,
            "required": self.enabled,
            "tracking_active": self.active,
            "satisfied": self.ready.is_set(),
            "sample_count": self.sample_count,
            "numeric_temperature_sample_count": self.numeric_temperature_sample_count,
            "stable_since_seconds": self.stable_since_seconds,
            "observed_stable_seconds": self.observed_stable_seconds,
            "last_sample_timestamp_seconds": self.last_sample_timestamp_seconds,
            "last_temperature_c": self.last_temperature_c,
        }

    def _reset_stability(self) -> None:
        self.stable_since_seconds = None
        self.observed_stable_seconds = 0.0
        self.ready.clear()


def _observation(
    result: VLLMGenerationResult,
    *,
    agent_index: int,
    turn_index: int,
    profile: WorkloadProfile,
    group_started: float,
    submitted_at: float,
    golden_hash: str,
) -> dict[str, Any]:
    ttft = result.time_to_first_token_seconds
    adapter_wait = float(result.queue_wait_seconds)
    engine_wait = result.engine_queue_wait_seconds
    combined_wait = None if engine_wait is None else adapter_wait + float(engine_wait)
    tpot = (
        None
        if ttft is None or result.output_tokens <= 1
        else max(0.0, result.generation_seconds - ttft) / (result.output_tokens - 1)
    )
    first_token_offset = (
        None
        if ttft is None
        else submitted_at - group_started + adapter_wait + float(ttft)
    )
    digest = output_hash(result.output_ids)
    return {
        "request_key": f"agent-{agent_index}/turn-{turn_index}",
        "agent_index": agent_index,
        "turn_index": turn_index,
        "profile_id": profile.profile_id,
        "scheduled_output_tokens": profile.output_tokens,
        "prompt_tokens": int(result.prompt_tokens),
        "cached_prompt_tokens": int(result.cached_prompt_tokens),
        "output_tokens": int(result.output_tokens),
        "finish_reason": result.finish_reason,
        "submitted_at_offset_seconds": submitted_at - group_started,
        "first_token_at_offset_seconds": first_token_offset,
        "completed_at_offset_seconds": submitted_at
        - group_started
        + float(result.total_seconds),
        "adapter_queue_wait_seconds": adapter_wait,
        "engine_queue_wait_seconds": engine_wait,
        "adapter_plus_engine_queue_wait_seconds": combined_wait,
        "time_to_first_token_seconds": ttft,
        "mean_tpot_seconds": tpot,
        "generation_seconds": float(result.generation_seconds),
        "e2e_seconds": float(result.total_seconds),
        "output_sha256": digest,
        "matches_solo_golden": digest == golden_hash,
    }


async def _generate_observation(
    runtime: Any,
    *,
    session_id: str,
    prompt: Sequence[int],
    profile: WorkloadProfile,
    agent_index: int,
    turn_index: int,
    tier_agents: int,
    group_started: float,
    golden_hash: str,
    sampling: VLLMSampling,
    timeout_seconds: float,
    clock: Callable[[], float],
) -> dict[str, Any]:
    submitted_at = clock()
    result = await asyncio.wait_for(
        runtime.generate(
            session_id,
            prompt,
            max_new_tokens=profile.output_tokens,
            sampling=sampling,
            request_id=(f"soak-{tier_agents}-agent-{agent_index}-turn-{turn_index}"),
        ),
        timeout=timeout_seconds,
    )
    return _observation(
        result,
        agent_index=agent_index,
        turn_index=turn_index,
        profile=profile,
        group_started=group_started,
        submitted_at=submitted_at,
        golden_hash=golden_hash,
    )


def _summarize_tier(
    *,
    agents: int,
    max_num_seqs: int,
    mode: str,
    requests_per_agent: int,
    duration_seconds: float,
    started: float,
    finished: float,
    observations: Sequence[Mapping[str, Any]],
    errors: Sequence[Mapping[str, Any]],
    end_reasons: Mapping[int, str],
    queue_state: Mapping[str, Any],
    min_fairness: float,
) -> dict[str, Any]:
    makespan = max(0.0, finished - started)
    total_tokens = sum(int(row["output_tokens"]) for row in observations)
    good_tokens = sum(
        int(row["output_tokens"])
        for row in observations
        if row["matches_solo_golden"]
        and row["output_tokens"] == row["scheduled_output_tokens"]
        and row["finish_reason"] == "length"
    )

    def numeric(key: str) -> list[float]:
        return [float(row[key]) for row in observations if row.get(key) is not None]

    per_agent: list[dict[str, Any]] = []
    for agent_index in range(agents):
        rows = [row for row in observations if row["agent_index"] == agent_index]
        per_agent.append(
            {
                "agent_index": agent_index,
                "completed_requests": len(rows),
                "output_tokens": sum(int(row["output_tokens"]) for row in rows),
                "mean_e2e_seconds": (
                    sum(float(row["e2e_seconds"]) for row in rows) / len(rows)
                    if rows
                    else None
                ),
                "end_reason": end_reasons.get(agent_index),
            }
        )
    request_counts = [row["completed_requests"] for row in per_agent]
    token_counts = [row["output_tokens"] for row in per_agent]
    fifo = all(
        [row["turn_index"] for row in observations if row["agent_index"] == index]
        == list(range(request_counts[index]))
        for index in range(agents)
    )
    anchor = next(
        (
            float(row["completed_at_offset_seconds"])
            for row in observations
            if row["agent_index"] == 0 and row["turn_index"] == 0
        ),
        None,
    )
    late_first_tokens = [
        float(row["first_token_at_offset_seconds"])
        for row in observations
        if row["agent_index"] > 0
        and row["turn_index"] == 0
        and row["first_token_at_offset_seconds"] is not None
    ]
    late_admission_applicable = agents > 1 and max_num_seqs > 1
    late_admission_observed = not late_admission_applicable or bool(
        anchor is not None and any(value < anchor for value in late_first_tokens)
    )
    request_fairness = _jain_index(request_counts)
    token_fairness = _jain_index(token_counts)
    expected_requests = agents * requests_per_agent if mode == "smoke" else None
    gates = {
        "completed_expected_requests": (
            len(observations) == expected_requests
            if expected_requests is not None
            else all(reason == "duration_elapsed" for reason in end_reasons.values())
        ),
        "no_request_errors": not errors,
        "exact_output_lengths": all(
            row["output_tokens"] == row["scheduled_output_tokens"]
            for row in observations
        ),
        "solo_golden_parity": all(
            bool(row["matches_solo_golden"]) for row in observations
        ),
        "length_finish_reason": all(
            row["finish_reason"] == "length" for row in observations
        ),
        "no_starvation": len(per_agent) == agents
        and all(row["completed_requests"] > 0 for row in per_agent),
        "per_session_fifo": fifo,
        "queue_drained": _queue_is_drained(queue_state),
        "request_fairness": request_fairness >= min_fairness,
        "late_admission": late_admission_observed,
    }
    bitwise_reproducibility_passed = bool(gates["solo_golden_parity"])
    operational_passed = all(
        passed for name, passed in gates.items() if name != "solo_golden_parity"
    )
    return {
        "agents": agents,
        "engine_active_sequence_slots": max_num_seqs,
        "load_classification": (
            "within_active_slots" if agents <= max_num_seqs else "queued_overload"
        ),
        "mode": mode,
        "target_duration_seconds": duration_seconds if mode == "soak" else None,
        "makespan_seconds": makespan,
        "request_count": len(observations),
        "expected_request_count": expected_requests,
        "output_tokens": total_tokens,
        "throughput_output_tokens_per_second": (
            total_tokens / makespan if makespan else 0.0
        ),
        "goodput_output_tokens_per_second": (
            good_tokens / makespan if makespan else 0.0
        ),
        "request_fairness_jain": request_fairness,
        "output_token_fairness_jain": token_fairness,
        "late_admission": {
            "applicable": late_admission_applicable,
            "observed": late_admission_observed,
            "definition": (
                "a staggered agent's first token arrived before agent zero's first "
                "request completed"
            ),
        },
        "metrics": {
            "time_to_first_token_seconds": _distribution(
                numeric("time_to_first_token_seconds")
            ),
            "mean_tpot_seconds": _distribution(numeric("mean_tpot_seconds")),
            "e2e_seconds": _distribution(numeric("e2e_seconds")),
            "adapter_queue_wait_seconds": _distribution(
                numeric("adapter_queue_wait_seconds")
            ),
            "engine_queue_wait_seconds": _distribution(
                numeric("engine_queue_wait_seconds")
            ),
            "adapter_plus_engine_queue_wait_seconds": _distribution(
                numeric("adapter_plus_engine_queue_wait_seconds")
            ),
        },
        "per_agent": per_agent,
        "requests": list(observations),
        "errors": list(errors),
        "end_reasons": {str(key): value for key, value in end_reasons.items()},
        "queue_after_tier": dict(queue_state),
        "gates": gates,
        "operational_passed": operational_passed,
        "bitwise_reproducibility_passed": bitwise_reproducibility_passed,
        "passed": operational_passed and bitwise_reproducibility_passed,
    }


async def _run_tier(
    runtime: Any,
    *,
    agents: int,
    config: SoakConfig,
    profiles: Sequence[WorkloadProfile],
    prompts: Sequence[Sequence[int]],
    golden_hashes: Mapping[str, str],
    sampling: VLLMSampling,
    clock: Callable[[], float],
    sleeper: Sleeper,
    checkpoint: Callable[[Sequence[Mapping[str, Any]], float, Mapping[int, str]], None],
    stop_reason: Callable[[], str | None],
) -> dict[str, Any]:
    group_started = clock()
    deadline = group_started + config.duration_seconds
    observations: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    end_reasons: dict[int, str] = {}
    reserved_records = 0
    last_checkpoint = group_started

    async def worker(agent_index: int) -> None:
        nonlocal last_checkpoint, reserved_records
        initial_delay = agent_index * config.arrival_stagger_seconds
        if initial_delay:
            await sleeper(initial_delay)
        turn_index = 0
        while True:
            reason = stop_reason()
            if reason is not None:
                end_reasons[agent_index] = reason
                return
            if config.mode == "smoke" and turn_index >= config.requests_per_agent:
                end_reasons[agent_index] = "request_count_reached"
                return
            if config.mode == "soak" and turn_index > 0 and clock() >= deadline:
                end_reasons[agent_index] = "duration_elapsed"
                return
            if reserved_records >= config.max_request_records_per_tier:
                end_reasons[agent_index] = "artifact_record_bound_reached"
                return
            reserved_records += 1
            profile_index = (agent_index + turn_index) % len(profiles)
            profile = profiles[profile_index]
            try:
                row = await _generate_observation(
                    runtime,
                    session_id=f"soak-agent-{agent_index}",
                    prompt=prompts[profile_index],
                    profile=profile,
                    agent_index=agent_index,
                    turn_index=turn_index,
                    tier_agents=agents,
                    group_started=group_started,
                    golden_hash=golden_hashes[profile.profile_id],
                    sampling=sampling,
                    timeout_seconds=config.request_timeout_seconds,
                    clock=clock,
                )
                observations.append(row)
            except asyncio.CancelledError:
                end_reasons[agent_index] = "interrupted"
                raise
            except Exception as exc:  # noqa: BLE001 - retain a bounded failed artifact
                errors.append(
                    {
                        "request_key": f"agent-{agent_index}/turn-{turn_index}",
                        "type": type(exc).__name__,
                        "message": str(exc)[:512],
                    }
                )
                end_reasons[agent_index] = "request_error"
                return
            turn_index += 1
            now = clock()
            if now - last_checkpoint >= config.checkpoint_interval_seconds:
                last_checkpoint = now
                checkpoint(tuple(observations), now - group_started, end_reasons)
            if config.think_time_seconds:
                await sleeper(config.think_time_seconds)

    workers = [
        asyncio.create_task(worker(index), name=f"soak-worker-{agents}-{index}")
        for index in range(agents)
    ]
    try:
        await asyncio.gather(*workers)
    except BaseException as exc:
        for task in workers:
            task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        reason = (
            "interrupted"
            if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt))
            else f"aborted_after_{type(exc).__name__}"
        )
        for index in range(agents):
            end_reasons.setdefault(index, reason)
        checkpoint(tuple(observations), clock() - group_started, end_reasons)
        raise
    finished = clock()
    return _summarize_tier(
        agents=agents,
        max_num_seqs=config.max_num_seqs,
        mode=config.mode,
        requests_per_agent=config.requests_per_agent,
        duration_seconds=config.duration_seconds,
        started=group_started,
        finished=finished,
        observations=observations,
        errors=errors,
        end_reasons=end_reasons,
        queue_state=_queue_state(runtime),
        min_fairness=config.min_fairness,
    )


async def _cooldown_or_thermal_stop(
    seconds: float,
    *,
    sleeper: Sleeper,
    thermal_stop: asyncio.Event,
    resume_ready: asyncio.Event | None = None,
) -> bool:
    """Wait for the minimum cooldown and optional observed-safe resume window."""
    sleep_task = asyncio.ensure_future(sleeper(seconds))
    thermal_task = asyncio.create_task(thermal_stop.wait())
    resume_task: asyncio.Task[bool] | None = None
    tasks: list[asyncio.Future[Any]] = [sleep_task, thermal_task]
    try:
        completed, _ = await asyncio.wait(
            (sleep_task, thermal_task),
            return_when=asyncio.FIRST_COMPLETED,
        )
        if thermal_task in completed or thermal_stop.is_set():
            return False
        if resume_ready is None or resume_ready.is_set():
            return True

        resume_task = asyncio.create_task(resume_ready.wait())
        tasks.append(resume_task)
        completed, _ = await asyncio.wait(
            (resume_task, thermal_task),
            return_when=asyncio.FIRST_COMPLETED,
        )
        return resume_task in completed and not thermal_stop.is_set()
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _warm_max_shape(
    runtime: Any,
    *,
    session_count: int,
    profiles: Sequence[WorkloadProfile],
    prompts: Sequence[Sequence[int]],
    sampling: VLLMSampling,
    timeout_seconds: float,
) -> list[dict[str, Any]]:
    selected = sorted(
        range(len(profiles)),
        key=lambda index: profiles[index].output_tokens,
        reverse=True,
    )[: min(session_count, len(profiles))]

    async def one(slot: int, profile_index: int) -> dict[str, Any]:
        profile = profiles[profile_index]
        result = await asyncio.wait_for(
            runtime.generate(
                f"soak-agent-{slot}",
                prompts[profile_index],
                max_new_tokens=profile.output_tokens,
                sampling=sampling,
                request_id=f"soak-warmup-{slot}",
            ),
            timeout=timeout_seconds,
        )
        return {
            "profile_id": profile.profile_id,
            "output_tokens": result.output_tokens,
            "expected_output_tokens": profile.output_tokens,
            "finish_reason": result.finish_reason,
            "passed": result.output_tokens == profile.output_tokens
            and result.finish_reason == "length",
        }

    return list(
        await asyncio.gather(*(one(slot, index) for slot, index in enumerate(selected)))
    )


async def _solo_goldens(
    runtime: Any,
    *,
    session_count: int,
    profiles: Sequence[WorkloadProfile],
    prompts: Sequence[Sequence[int]],
    sampling: VLLMSampling,
    timeout_seconds: float,
    stop_reason: Callable[[], str | None],
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    hashes: dict[str, str] = {}
    records: list[dict[str, Any]] = []
    for index, profile in enumerate(profiles):
        if stop_reason() is not None:
            break
        result = await asyncio.wait_for(
            runtime.generate(
                f"soak-agent-{index % session_count}",
                prompts[index],
                max_new_tokens=profile.output_tokens,
                sampling=sampling,
                request_id=f"soak-golden-{index}",
            ),
            timeout=timeout_seconds,
        )
        digest = output_hash(result.output_ids)
        hashes[profile.profile_id] = digest
        records.append(
            {
                "profile_id": profile.profile_id,
                "output_tokens": result.output_tokens,
                "expected_output_tokens": profile.output_tokens,
                "finish_reason": result.finish_reason,
                "output_sha256": digest,
                "passed": result.output_tokens == profile.output_tokens
                and result.finish_reason == "length",
            }
        )
    return hashes, records


def _memory_summary(
    *,
    baseline: Mapping[str, Any] | None,
    final: Mapping[str, Any] | None,
    samples: Sequence[Mapping[str, Any]],
    dropped_samples: int,
    config: SoakConfig,
    observed_max_temperature_c: float | None = None,
) -> dict[str, Any]:
    gpu_samples = [
        int(sample["gpu_used_bytes"])
        for sample in samples
        if sample.get("gpu_used_bytes") is not None
    ]
    free_samples = [
        int(sample["gpu_free_bytes"])
        for sample in samples
        if sample.get("gpu_free_bytes") is not None
    ]
    host_samples = [
        int(sample["host_rss_bytes"])
        for sample in samples
        if sample.get("host_rss_bytes") is not None
    ]
    available_ram_samples = [
        int(sample["system_available_ram_bytes"])
        for sample in samples
        if sample.get("system_available_ram_bytes") is not None
    ]
    swap_free_samples = [
        int(sample["system_swap_free_bytes"])
        for sample in samples
        if sample.get("system_swap_free_bytes") is not None
    ]
    utilization_samples = [
        float(sample["gpu_utilization_percent"])
        for sample in samples
        if sample.get("gpu_utilization_percent") is not None
    ]
    temperature_samples = [
        float(sample["gpu_temperature_c"])
        for sample in samples
        if sample.get("gpu_temperature_c") is not None
    ]
    power_samples = [
        float(sample["gpu_power_watts"])
        for sample in samples
        if sample.get("gpu_power_watts") is not None
    ]
    telemetry_available = bool(
        baseline
        and final
        and baseline.get("gpu_used_bytes") is not None
        and final.get("gpu_used_bytes") is not None
        and baseline.get("host_rss_bytes") is not None
        and final.get("host_rss_bytes") is not None
        and baseline.get("system_available_ram_bytes") is not None
        and final.get("system_available_ram_bytes") is not None
    )
    gpu_drift = (
        int(final["gpu_used_bytes"]) - int(baseline["gpu_used_bytes"])
        if telemetry_available
        else None
    )
    host_drift = (
        int(final["host_rss_bytes"]) - int(baseline["host_rss_bytes"])
        if telemetry_available
        else None
    )
    min_headroom = min(free_samples) if free_samples else None
    min_host_available = min(available_ram_samples) if available_ram_samples else None
    required = config.require_telemetry
    gates = {
        "telemetry_available": telemetry_available or not required,
        "gpu_headroom": (
            min_headroom is not None and min_headroom >= config.min_gpu_headroom_bytes
        )
        or not required,
        "host_available_ram": (
            min_host_available is not None
            and min_host_available >= config.min_host_available_bytes
        )
        or not required,
        "gpu_memory_drift": (
            gpu_drift is not None and gpu_drift <= config.max_gpu_memory_drift_bytes
        )
        or not required,
        "host_memory_drift": (
            host_drift is not None and host_drift <= config.max_host_memory_drift_bytes
        )
        or not required,
    }
    return {
        "measurement_scope": {
            "gpu": "whole device from nvidia-smi, including unrelated processes",
            "host": "benchmark process plus recursively discovered child processes",
            "system_memory": "system-wide available RAM and free swap from psutil",
        },
        "baseline_after_max_shape_warmup": baseline,
        "final_before_engine_close": final,
        "peak_gpu_used_bytes": max(gpu_samples) if gpu_samples else None,
        "peak_gpu_utilization_percent": (
            max(utilization_samples) if utilization_samples else None
        ),
        "peak_gpu_temperature_c": max(
            [*temperature_samples, observed_max_temperature_c]
            if observed_max_temperature_c is not None
            else temperature_samples,
            default=None,
        ),
        "peak_gpu_power_watts": max(power_samples) if power_samples else None,
        "minimum_gpu_headroom_bytes": min_headroom,
        "peak_host_rss_bytes": max(host_samples) if host_samples else None,
        "minimum_host_available_bytes": min_host_available,
        "minimum_system_swap_free_bytes": (
            min(swap_free_samples) if swap_free_samples else None
        ),
        "gpu_memory_drift_bytes": gpu_drift,
        "host_memory_drift_bytes": host_drift,
        "sample_count": len(samples),
        "dropped_sample_count": dropped_samples,
        "gates": gates,
        "passed": all(gates.values()),
    }


async def _default_runtime_factory(config: SoakConfig) -> VLLMRuntime:
    return VLLMRuntime.from_model(
        str(config.model),
        max_context=config.max_context,
        max_sessions=max(max(config.agent_counts), config.max_num_seqs),
        max_pending_requests=max(32, max(config.agent_counts)),
        max_num_seqs=config.max_num_seqs,
        max_num_batched_tokens=config.max_num_batched_tokens,
        gpu_memory_utilization=config.gpu_memory_utilization,
        cudagraph_capture_size=config.max_num_seqs,
        enforce_eager=config.eager,
    )


def _config_payload(config: SoakConfig, model: Path, workload: Path) -> dict[str, Any]:
    payload = asdict(config)
    payload.update(
        {
            "model": str(model),
            "output": str(config.output) if config.output is not None else None,
            "workload": str(workload),
            "agent_counts": list(config.agent_counts),
        }
    )
    return payload


async def run_soak_async(
    config: SoakConfig,
    *,
    tokenizer: Any | None = None,
    runtime_factory: Callable[[SoakConfig], Any] | None = None,
    telemetry_provider: TelemetryProvider | None = None,
    clock: Callable[[], float] = time.perf_counter,
    sleeper: Sleeper = asyncio.sleep,
) -> dict[str, Any]:
    """Run all requested agent tiers and return the bounded acceptance artifact."""
    validate_config(config)
    model_path = config.model.expanduser().resolve()
    workload_path = config.workload.expanduser().resolve()
    if not model_path.is_dir():
        raise ValueError(f"model directory does not exist: {model_path}")
    if not workload_path.is_file():
        raise ValueError(f"workload file does not exist: {workload_path}")
    profiles = load_workload(workload_path)
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    prompts = encode_profiles(tokenizer, profiles)
    for profile, prompt in zip(profiles, prompts, strict=True):
        if len(prompt) + profile.output_tokens > config.max_context:
            raise ValueError(
                f"profile {profile.profile_id} prompt plus output exceeds max_context"
            )

    root = Path(__file__).resolve().parents[1]
    source_paths = (
        Path(__file__).resolve(),
        root / "decodebench" / "continuous_benchmark.py",
        root / "decodebench" / "vllm_runtime.py",
        workload_path,
    )
    source_hashes = {
        str(path.relative_to(root))
        if path.is_relative_to(root)
        else str(path): sha256_file(path)
        for path in source_paths
        if path.is_file()
    }
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "running",
        "shutdown_complete": False,
        "phase": "initializing_engine",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "git": _git_metadata(root),
        "source_sha256": source_hashes,
        "gpu": _gpu_metadata(),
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
            "psutil": _package_version("psutil"),
        },
        "configuration": _config_payload(config, model_path, workload_path),
        "workload": {
            "suite": "agent-finance-soak",
            "purpose": "serving stress only; forced outputs are not quality traces",
            "sampling": {
                "temperature": 0.0,
                "seed": config.seed,
                "ignore_eos": True,
            },
            "profiles": [
                {
                    "profile_id": profile.profile_id,
                    "prompt_sha256": _sha256_text(profile.prompt),
                    "prompt_token_sha256": output_hash(prompt),
                    "prompt_tokens": len(prompt),
                    "output_tokens": profile.output_tokens,
                }
                for profile, prompt in zip(profiles, prompts, strict=True)
            ],
        },
        "metric_definitions": {
            "time_to_first_token_seconds": (
                "runtime generation start through first output token; adapter queue is "
                "reported separately"
            ),
            "mean_tpot_seconds": ("(generation_seconds - TTFT) / (output_tokens - 1)"),
            "e2e_seconds": "adapter admission through final output token",
            "goodput_output_tokens_per_second": (
                "tokens with exact length and solo-golden parity divided by tier makespan"
            ),
            "request_fairness_jain": "Jain index over completed requests per agent",
            "output_token_fairness_jain": "Jain index over output tokens per agent",
            "operational_passed": (
                "all lifecycle, serving, length, fairness, memory, thermal, and "
                "cooldown gates except exact solo-golden output-hash parity"
            ),
            "bitwise_reproducibility_passed": (
                "all measured tier output-token hashes exactly match shape-one "
                "solo goldens"
            ),
            "acceptance_passed": (
                "conjunction of operational_passed and bitwise_reproducibility_passed"
            ),
        },
        "tiers": [],
        "checkpoint_count": 0,
        "operational_passed": None,
        "bitwise_reproducibility_passed": None,
    }

    output_claimed = False
    factory = runtime_factory or _default_runtime_factory
    provider = telemetry_provider or SystemTelemetry()
    runtime: Any | None = None
    monitor: asyncio.Task[None] | None = None
    telemetry_samples: list[dict[str, Any]] = []
    telemetry_errors: list[dict[str, str]] = []
    dropped_samples = 0
    phase = {"name": "initializing_engine"}
    baseline: dict[str, Any] | None = None
    final_sample: dict[str, Any] | None = None
    thermal_stop = asyncio.Event()
    cooldown_resume = _CooldownResumeTracker(
        config.cooldown_resume_max_gpu_temperature_c,
        config.cooldown_resume_stability_seconds,
    )
    observed_max_temperature_c: float | None = None
    thermal_trigger_sample: dict[str, Any] | None = None
    terminal_status: str | None = None
    result["cooldowns"] = []
    result["thermal_limit"] = {
        "configured_max_gpu_temperature_c": config.max_gpu_temperature_c,
        "triggered": False,
        "observed_max_gpu_temperature_c": None,
        "trigger_sample": None,
    }
    result["temperature_telemetry_failure"] = {
        "fail_closed_during_measured_tiers": (config.max_gpu_temperature_c is not None),
        "triggered": False,
        "reason": None,
        "phase": None,
        "offending_sample": None,
        "error": None,
    }

    def checkpoint() -> None:
        nonlocal output_claimed
        result["cooldown_resume"] = cooldown_resume.snapshot()
        result["telemetry"] = {
            "sample_count": len(telemetry_samples),
            "dropped_sample_count": dropped_samples,
            "error_count": len(telemetry_errors),
            "errors": list(telemetry_errors),
            "observed_max_gpu_temperature_c": observed_max_temperature_c,
            "peak_gpu_used_bytes": max(
                (
                    int(sample["gpu_used_bytes"])
                    for sample in telemetry_samples
                    if sample.get("gpu_used_bytes") is not None
                ),
                default=None,
            ),
            "minimum_gpu_free_bytes": min(
                (
                    int(sample["gpu_free_bytes"])
                    for sample in telemetry_samples
                    if sample.get("gpu_free_bytes") is not None
                ),
                default=None,
            ),
            "peak_host_rss_bytes": max(
                (
                    int(sample["host_rss_bytes"])
                    for sample in telemetry_samples
                    if sample.get("host_rss_bytes") is not None
                ),
                default=None,
            ),
            "minimum_host_available_bytes": min(
                (
                    int(sample["system_available_ram_bytes"])
                    for sample in telemetry_samples
                    if sample.get("system_available_ram_bytes") is not None
                ),
                default=None,
            ),
            "latest_retained_sample": (
                dict(telemetry_samples[-1]) if telemetry_samples else None
            ),
            "samples": list(telemetry_samples),
        }
        result["telemetry_errors"] = list(telemetry_errors)
        if config.output is not None:
            result["checkpoint_count"] += 1
            _atomic_write_json(
                config.output,
                result,
                replace_existing=output_claimed,
            )
            output_claimed = True

    checkpoint()

    def measured_tier_phase(sample_phase: str) -> bool:
        return sample_phase.startswith("tier_") and sample_phase.endswith("_agents")

    def trigger_temperature_telemetry_failure(
        *,
        sample_phase: str,
        reason: str,
        offending_sample: Mapping[str, Any] | None,
        error: Mapping[str, str],
    ) -> bool:
        nonlocal terminal_status
        failure = result["temperature_telemetry_failure"]
        if (
            config.max_gpu_temperature_c is None
            or not measured_tier_phase(sample_phase)
            or failure["triggered"]
        ):
            return False
        retained_error = dict(error)
        if len(telemetry_errors) < 32:
            telemetry_errors.append(retained_error)
        failure.update(
            {
                "triggered": True,
                "reason": reason,
                "phase": sample_phase,
                "offending_sample": (
                    dict(offending_sample) if offending_sample is not None else None
                ),
                "error": retained_error,
            }
        )
        thermal_stop.set()
        if terminal_status is None:
            terminal_status = "temperature_telemetry_failure"
        result["status"] = terminal_status
        result["shutdown_complete"] = False
        phase["name"] = "temperature_telemetry_failure_triggered"
        result["phase"] = phase["name"]
        checkpoint()
        return True

    async def take_sample(sample_phase: str) -> dict[str, Any] | None:
        nonlocal dropped_samples, observed_max_temperature_c
        nonlocal terminal_status, thermal_trigger_sample
        try:
            sample = await _telemetry_sample(provider, clock=clock, phase=sample_phase)
        except Exception as exc:  # noqa: BLE001 - telemetry failure is an artifact gate
            error = {
                "type": type(exc).__name__,
                "message": str(exc)[:512],
                "phase": sample_phase,
                "reason": "sampling_error",
            }
            if (
                not trigger_temperature_telemetry_failure(
                    sample_phase=sample_phase,
                    reason="sampling_error",
                    offending_sample=None,
                    error=error,
                )
                and len(telemetry_errors) < 32
            ):
                telemetry_errors.append(error)
            return None

        temperature = sample.get("gpu_temperature_c")
        invalid_temperature_reason: str | None = None
        if temperature is None:
            measured = None
            invalid_temperature_reason = "missing_temperature"
        else:
            try:
                measured = float(temperature)
            except (TypeError, ValueError):
                measured = None
                invalid_temperature_reason = "non_numeric_temperature"
            else:
                if not math.isfinite(measured):
                    measured = None
                    invalid_temperature_reason = "nonfinite_temperature"
        if invalid_temperature_reason is not None and temperature is not None:
            sample = dict(sample)
            sample["gpu_temperature_c"] = None
            sample["invalid_gpu_temperature_c"] = repr(temperature)[:512]

        if len(telemetry_samples) < config.max_telemetry_samples:
            telemetry_samples.append(sample)
        else:
            dropped_samples += 1

        cooldown_resume.observe(sample)
        if invalid_temperature_reason is not None:
            error = {
                "type": "TemperatureTelemetryError",
                "message": (
                    "gpu_temperature_c was missing, non-numeric, or non-finite "
                    "during telemetry sampling"
                ),
                "phase": sample_phase,
                "reason": invalid_temperature_reason,
            }
            trigger_temperature_telemetry_failure(
                sample_phase=sample_phase,
                reason=invalid_temperature_reason,
                offending_sample=sample,
                error=error,
            )
        elif measured is not None:
            observed_max_temperature_c = (
                measured
                if observed_max_temperature_c is None
                else max(observed_max_temperature_c, measured)
            )
            result["thermal_limit"]["observed_max_gpu_temperature_c"] = (
                observed_max_temperature_c
            )
            if (
                config.max_gpu_temperature_c is not None
                and measured >= config.max_gpu_temperature_c
                and thermal_trigger_sample is None
            ):
                thermal_trigger_sample = dict(sample)
                result["thermal_limit"].update(
                    {
                        "triggered": True,
                        "trigger_sample": dict(thermal_trigger_sample),
                    }
                )
                thermal_stop.set()
                if terminal_status is None:
                    terminal_status = "thermal_limit"
                result["status"] = terminal_status
                result["shutdown_complete"] = False
                phase["name"] = "thermal_limit_triggered"
                result["phase"] = phase["name"]
                checkpoint()
        return sample

    async def telemetry_loop() -> None:
        while True:
            await take_sample(phase["name"])
            await sleeper(config.telemetry_interval_seconds)

    def admission_stop_reason() -> str | None:
        return terminal_status if thermal_stop.is_set() else None

    sampling = VLLMSampling(temperature=0.0, seed=config.seed, ignore_eos=True)
    execution_error: dict[str, str] | None = None
    try:
        runtime = factory(config)
        if inspect.isawaitable(runtime):
            runtime = await runtime
        result["engine"] = _engine_provenance(runtime)
        session_count = max(max(config.agent_counts), config.max_num_seqs)
        for index in range(session_count):
            runtime.create_session(f"soak-agent-{index}")
        await take_sample("engine_ready")

        if not thermal_stop.is_set():
            phase["name"] = "max_shape_warmup"
            result["phase"] = phase["name"]
            result["warmup"] = await _warm_max_shape(
                runtime,
                session_count=min(config.max_num_seqs, session_count),
                profiles=profiles,
                prompts=prompts,
                sampling=sampling,
                timeout_seconds=config.request_timeout_seconds,
            )
            baseline = await take_sample("post_warmup_baseline")
            expected_warmups = min(config.max_num_seqs, session_count, len(profiles))
            result["warmup_passed"] = len(result["warmup"]) == expected_warmups and all(
                row["passed"] for row in result["warmup"]
            )
            checkpoint()

        golden_hashes: dict[str, str] = {}
        if not thermal_stop.is_set():
            monitor = asyncio.create_task(telemetry_loop(), name="soak-telemetry")
            phase["name"] = "solo_goldens"
            result["phase"] = phase["name"]
            golden_hashes, golden_records = await _solo_goldens(
                runtime,
                session_count=session_count,
                profiles=profiles,
                prompts=prompts,
                sampling=sampling,
                timeout_seconds=config.request_timeout_seconds,
                stop_reason=admission_stop_reason,
            )
            result["solo_goldens"] = golden_records
            result["solo_goldens_passed"] = len(golden_records) == len(
                profiles
            ) and all(row["passed"] for row in golden_records)
            checkpoint()

        for tier_index, agents in enumerate(config.agent_counts):
            if thermal_stop.is_set():
                break
            if config.inter_tier_cooldown_seconds or cooldown_resume.enabled:
                cooldown_phase = f"cooldown_before_tier_{agents}_agents"
                phase["name"] = cooldown_phase
                result["phase"] = cooldown_phase
                cooldown_started = clock()
                cooldown_resume.start()
                cooldown = {
                    "phase": cooldown_phase,
                    "after_phase": (
                        "solo_goldens"
                        if tier_index == 0
                        else f"tier_{config.agent_counts[tier_index - 1]}_agents"
                    ),
                    "before_agents": agents,
                    "configured_seconds": config.inter_tier_cooldown_seconds,
                    "minimum_seconds": config.inter_tier_cooldown_seconds,
                    "started_at_seconds": cooldown_started,
                    "resume_condition": cooldown_resume.snapshot(),
                    "status": "running",
                }
                result["cooldowns"].append(cooldown)
                result["in_progress"] = {
                    "kind": "cooldown",
                    **cooldown,
                }
                checkpoint()
                try:
                    cooldown_completed = await _cooldown_or_thermal_stop(
                        config.inter_tier_cooldown_seconds,
                        sleeper=sleeper,
                        thermal_stop=thermal_stop,
                        resume_ready=(
                            cooldown_resume.ready if cooldown_resume.enabled else None
                        ),
                    )
                except BaseException as exc:
                    cooldown_status = (
                        "interrupted"
                        if isinstance(
                            exc,
                            (asyncio.CancelledError, KeyboardInterrupt),
                        )
                        else f"failed_{type(exc).__name__}"
                    )
                    cooldown_resume.stop()
                    cooldown.update(
                        {
                            "elapsed_seconds": max(
                                0.0,
                                clock() - cooldown_started,
                            ),
                            "resume_condition": cooldown_resume.snapshot(),
                            "status": cooldown_status,
                        }
                    )
                    result["in_progress"].update(cooldown)
                    result["in_progress"]["terminal_reason"] = cooldown_status
                    checkpoint()
                    raise
                cooldown_resume.stop()
                cooldown.update(
                    {
                        "elapsed_seconds": max(0.0, clock() - cooldown_started),
                        "resume_condition": cooldown_resume.snapshot(),
                        "status": (
                            "completed" if cooldown_completed else "thermal_limit"
                        ),
                    }
                )
                result.pop("in_progress", None)
                checkpoint()
                if not cooldown_completed:
                    break

            phase["name"] = f"tier_{agents}_agents"
            result["phase"] = phase["name"]

            def tier_checkpoint(
                partial_rows: Sequence[Mapping[str, Any]],
                elapsed: float,
                end_reasons: Mapping[int, str],
                tier_agents: int = agents,
            ) -> None:
                result["in_progress"] = {
                    "kind": "tier",
                    "agents": tier_agents,
                    "elapsed_seconds": elapsed,
                    "completed_request_count": len(partial_rows),
                    "requests": list(partial_rows),
                    "end_reasons": {
                        str(key): value for key, value in end_reasons.items()
                    },
                    "queue": _queue_state(runtime),
                }
                checkpoint()

            tier = await _run_tier(
                runtime,
                agents=agents,
                config=config,
                profiles=profiles,
                prompts=prompts,
                golden_hashes=golden_hashes,
                sampling=sampling,
                clock=clock,
                sleeper=sleeper,
                checkpoint=tier_checkpoint,
                stop_reason=admission_stop_reason,
            )
            result.pop("in_progress", None)
            result["tiers"].append(tier)
            checkpoint()
            if thermal_stop.is_set():
                break
    except (asyncio.CancelledError, KeyboardInterrupt) as exc:
        terminal_status = "interrupted"
        result["interruption"] = {
            "type": type(exc).__name__,
            "message": str(exc)[:1024],
            "phase": phase["name"],
            "timestamp_seconds": float(clock()),
        }
        result["status"] = terminal_status
        result["phase"] = "closing_engine_after_interrupt"
        result["shutdown_complete"] = False
        if "in_progress" in result:
            result["in_progress"]["terminal_reason"] = terminal_status
        checkpoint()
    except Exception as exc:  # noqa: BLE001 - checkpoint the partial benchmark
        terminal_status = "failed"
        execution_error = {
            "type": type(exc).__name__,
            "message": str(exc)[:1024],
        }
        result["execution_error"] = execution_error
        result["status"] = terminal_status
        result["phase"] = "closing_engine_after_failure"
        result["shutdown_complete"] = False
        checkpoint()
    finally:
        if monitor is not None:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)
        if runtime is not None:
            final_sample = await take_sample("final_before_engine_close")
            try:
                result["queue_at_shutdown"] = _queue_state(runtime)
            except Exception as exc:  # noqa: BLE001 - retain shutdown evidence
                result["queue_state_error"] = {
                    "type": type(exc).__name__,
                    "message": str(exc)[:1024],
                }
            try:
                await runtime.close()
            except Exception as exc:  # noqa: BLE001 - close failure must fail the run
                close_error = {
                    "type": type(exc).__name__,
                    "message": str(exc)[:1024],
                }
                result["close_error"] = close_error
                if execution_error is None:
                    execution_error = close_error
                if terminal_status is None:
                    terminal_status = "failed"
            else:
                result["shutdown_complete"] = True

    tiers_complete = len(result["tiers"]) == len(config.agent_counts)
    all_tiers_operational = tiers_complete and all(
        tier["operational_passed"] for tier in result["tiers"]
    )
    bitwise_reproducibility_passed = tiers_complete and all(
        tier["bitwise_reproducibility_passed"] for tier in result["tiers"]
    )
    result["memory"] = _memory_summary(
        baseline=baseline,
        final=final_sample,
        samples=telemetry_samples,
        dropped_samples=dropped_samples,
        config=config,
        observed_max_temperature_c=observed_max_temperature_c,
    )
    result["gates"] = {
        "execution_completed": execution_error is None
        and terminal_status is None
        and tiers_complete,
        "warmup": bool(result.get("warmup_passed")),
        "solo_goldens": bool(result.get("solo_goldens_passed")),
        "all_tiers": tiers_complete and all(tier["passed"] for tier in result["tiers"]),
        "all_tiers_operational": all_tiers_operational,
        **{
            f"memory_{name}": passed
            for name, passed in result["memory"]["gates"].items()
        },
    }
    if (
        config.max_gpu_temperature_c is not None
        or config.cooldown_resume_max_gpu_temperature_c is not None
    ):
        result["gates"]["gpu_temperature_available"] = (
            observed_max_temperature_c is not None
        )
    if config.max_gpu_temperature_c is not None:
        result["gates"]["thermal_limit_not_reached"] = not result["thermal_limit"][
            "triggered"
        ]
        result["gates"]["temperature_telemetry_valid"] = not result[
            "temperature_telemetry_failure"
        ]["triggered"]
    if config.cooldown_resume_max_gpu_temperature_c is not None:
        result["gates"]["cooldown_resume_satisfied"] = len(result["cooldowns"]) == len(
            config.agent_counts
        ) and all(row["resume_condition"]["satisfied"] for row in result["cooldowns"])
    operational_passed = terminal_status is None and all(
        passed for name, passed in result["gates"].items() if name != "all_tiers"
    )
    result["operational_passed"] = operational_passed
    result["bitwise_reproducibility_passed"] = bitwise_reproducibility_passed
    result["gates"].update(
        {
            "operational_passed": operational_passed,
            "bitwise_reproducibility_passed": bitwise_reproducibility_passed,
        }
    )
    result["acceptance_passed"] = operational_passed and bitwise_reproducibility_passed
    if terminal_status in {
        "thermal_limit",
        "temperature_telemetry_failure",
        "interrupted",
    }:
        result["status"] = terminal_status
        result["phase"] = terminal_status
    elif result["acceptance_passed"]:
        result["status"] = "complete"
        result["phase"] = "complete"
    else:
        result["status"] = "failed"
        result["phase"] = "failed" if execution_error is not None else "complete"
    result["completed_utc"] = datetime.now(timezone.utc).isoformat()
    checkpoint()
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workload", type=Path, default=DEFAULT_WORKLOAD_PATH)
    parser.add_argument("--mode", choices=("smoke", "soak"), default="smoke")
    parser.add_argument(
        "--agent-counts", type=parse_positive_ints, default=(1, 2, 4, 8)
    )
    parser.add_argument("--requests-per-agent", type=int, default=2)
    parser.add_argument("--duration-seconds", type=float, default=300.0)
    parser.add_argument("--arrival-stagger-ms", type=float, default=50.0)
    parser.add_argument("--think-time-ms", type=float, default=0.0)
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=4)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.50)
    compiled = parser.add_mutually_exclusive_group()
    compiled.add_argument("--eager", dest="eager", action="store_true")
    compiled.add_argument("--compiled", dest="eager", action="store_false")
    parser.set_defaults(eager=False)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--request-timeout-seconds", type=float, default=180.0)
    parser.add_argument("--checkpoint-interval-seconds", type=float, default=30.0)
    parser.add_argument("--telemetry-interval-seconds", type=float, default=1.0)
    parser.add_argument(
        "--inter-tier-cooldown-seconds",
        type=float,
        default=0.0,
        help="cooldown before every measured tier, including tier one",
    )
    parser.add_argument(
        "--cooldown-resume-max-gpu-temperature-c",
        type=float,
        help="after the minimum cooldown, require samples at or below this value",
    )
    parser.add_argument(
        "--cooldown-resume-stability-seconds",
        type=float,
        default=0.0,
        help="continuous observed-safe window required before the next tier",
    )
    parser.add_argument("--max-gpu-temperature-c", type=float)
    parser.add_argument("--max-request-records-per-tier", type=int, default=10_000)
    parser.add_argument("--max-telemetry-samples", type=int, default=2_048)
    parser.add_argument("--allow-missing-telemetry", action="store_true")
    parser.add_argument("--min-gpu-headroom-mib", type=int, default=512)
    parser.add_argument("--min-host-available-mib", type=int, default=2 * 1024)
    parser.add_argument("--max-gpu-memory-drift-mib", type=int, default=256)
    parser.add_argument("--max-host-memory-drift-mib", type=int, default=512)
    parser.add_argument("--min-fairness", type=float, default=0.80)
    return parser


def config_from_args(args: argparse.Namespace) -> SoakConfig:
    return SoakConfig(
        model=args.model,
        output=args.output,
        workload=args.workload,
        mode=args.mode,
        agent_counts=tuple(args.agent_counts),
        requests_per_agent=args.requests_per_agent,
        duration_seconds=args.duration_seconds,
        arrival_stagger_seconds=args.arrival_stagger_ms / 1000.0,
        think_time_seconds=args.think_time_ms / 1000.0,
        max_context=args.max_context,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        eager=args.eager,
        seed=args.seed,
        request_timeout_seconds=args.request_timeout_seconds,
        checkpoint_interval_seconds=args.checkpoint_interval_seconds,
        telemetry_interval_seconds=args.telemetry_interval_seconds,
        inter_tier_cooldown_seconds=args.inter_tier_cooldown_seconds,
        cooldown_resume_max_gpu_temperature_c=(
            args.cooldown_resume_max_gpu_temperature_c
        ),
        cooldown_resume_stability_seconds=args.cooldown_resume_stability_seconds,
        max_gpu_temperature_c=args.max_gpu_temperature_c,
        max_request_records_per_tier=args.max_request_records_per_tier,
        max_telemetry_samples=args.max_telemetry_samples,
        require_telemetry=not args.allow_missing_telemetry,
        min_gpu_headroom_bytes=args.min_gpu_headroom_mib * MIB,
        min_host_available_bytes=args.min_host_available_mib * MIB,
        max_gpu_memory_drift_bytes=args.max_gpu_memory_drift_mib * MIB,
        max_host_memory_drift_bytes=args.max_host_memory_drift_mib * MIB,
        min_fairness=args.min_fairness,
    )


async def _run_cli_async(
    config: SoakConfig,
    *,
    runner: Callable[[SoakConfig], Awaitable[dict[str, Any]]] = run_soak_async,
) -> dict[str, Any]:
    """Run the benchmark with SIGTERM translated into graceful cancellation."""
    loop = asyncio.get_running_loop()
    benchmark = asyncio.create_task(runner(config), name="soak-benchmark")
    installed_sigterm_handler = False
    try:
        try:
            loop.add_signal_handler(
                signal.SIGTERM,
                benchmark.cancel,
                "SIGTERM",
            )
            installed_sigterm_handler = True
        except (NotImplementedError, RuntimeError, ValueError):
            pass
        return await benchmark
    finally:
        if installed_sigterm_handler:
            loop.remove_signal_handler(signal.SIGTERM)


def main(argv: Sequence[str] | None = None) -> int:
    config = config_from_args(build_parser().parse_args(argv))
    result = asyncio.run(_run_cli_async(config))
    print(
        json.dumps(
            {
                "output": str(config.output),
                "acceptance_passed": result["acceptance_passed"],
                "gates": result["gates"],
                "tiers": [
                    {
                        "agents": tier["agents"],
                        "request_count": tier["request_count"],
                        "throughput_output_tokens_per_second": tier[
                            "throughput_output_tokens_per_second"
                        ],
                        "passed": tier["passed"],
                    }
                    for tier in result["tiers"]
                ],
            },
            indent=2,
        )
    )
    return 0 if result["acceptance_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
