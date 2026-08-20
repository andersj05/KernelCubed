"""Generate auditable, offline financial-agent traces with Qwen and vLLM."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import inspect
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any
from uuid import uuid4

from .agent_eval import (
    FinalAnswer,
    ToolCall,
    execute_fixture_call,
    file_sha256,
    parse_final_answer,
    parse_tool_calls,
    read_jsonl,
    tool_definitions,
    validate_tool_call,
)
from .vllm_runtime import VLLMGenerationResult, VLLMRuntime, VLLMSampling

SCHEMA_VERSION = 1
PROMPT_POLICY_VERSION = 1
DEFAULT_SUITE_DIR = (
    Path(__file__).resolve().parents[1] / "benchmarks" / "agent-finance-mini"
)
DEFAULT_MODEL_PATH = Path("/home/base/ai/qwen3.5-0.8b")
TRACKS = ("harness", "raw")

FINAL_OUTPUT_POLICY = """
When no further function call is needed, reply with only one JSON object
containing exactly these keys: status, answer, unit, period, source_ids.
status must be ok, clarification, or refusal. answer must not be null. unit and
period must be strings or null. source_ids must be an array of unique strings
observed in tool results. Do not use markdown or surrounding prose. A response
must contain either function calls or final JSON, never both. Function calls
must contain no surrounding prose.
""".strip()

REPAIR_POLICY = """
Your previous response violated the response protocol. Correct only its format
or tool schema. Reply with exactly one of: (1) Qwen tool-call XML using only the
listed tools and their exact schemas, or (2) the five-key final JSON object.
Do not add commentary, do not change the requested task, and do not invent
facts or source IDs. Validation errors:
{errors}
""".strip()

_GENERATION_CASE_KEYS = {"id", "category", "prompt", "tools", "limits"}
_LIMIT_KEYS = {"max_turns", "max_tool_calls"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def token_ids_sha256(token_ids: Sequence[int]) -> str:
    """Hash token IDs as their canonical compact JSON list."""
    return _sha256_text(_canonical_json(list(token_ids)))


def _strict_json_loads(text: str) -> Any:
    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    return json.loads(text, object_pairs_hook=unique_object)


@dataclass(frozen=True)
class GenerationCase:
    """The allowlisted, expectation-free input visible to generation."""

    task_id: str
    category: str
    prompt: str
    tool_names: tuple[str, ...]
    max_turns: int
    max_tool_calls: int


@dataclass(frozen=True)
class TraceRunConfig:
    """Configuration for one immutable raw or harness trace run."""

    model: Path
    output_dir: Path
    track: str
    manifest: Path = DEFAULT_SUITE_DIR / "manifest.json"
    generation_cases: Path | None = None
    fixtures: Path | None = None
    max_context: int = 4096
    max_new_tokens: int = 512
    max_tool_result_bytes: int = 32768
    max_num_seqs: int = 1
    max_num_batched_tokens: int = 2048
    gpu_memory_utilization: float = 0.50
    eager: bool = False
    seed: int = 0
    enable_thinking: bool = False
    request_timeout_seconds: float = 120.0
    run_id: str | None = None


@dataclass(frozen=True)
class ProtocolValidation:
    """Protocol-only parsing result; it contains no evaluator expectations."""

    protocol_valid: bool
    kind: str
    calls: tuple[ToolCall, ...] = ()
    final: FinalAnswer | None = None
    errors: tuple[str, ...] = ()


class AppendOnlyEventWriter:
    """Exclusive JSONL event writer with durable append semantics."""

    def __init__(self, path: Path, run_id: str) -> None:
        self.path = path
        self.run_id = run_id
        self._sequence = 0
        self._handle = path.open("x", encoding="utf-8", newline="\n")

    def append(self, kind: str, **fields: Any) -> dict[str, Any]:
        reserved = {"schema_version", "run_id", "sequence", "kind", "timestamp_utc"}
        overlap = reserved.intersection(fields)
        if overlap:
            raise ValueError(f"event fields override reserved names: {sorted(overlap)}")
        record = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "sequence": self._sequence,
            "kind": kind,
            "timestamp_utc": _utc_now(),
            **fields,
        }
        self._handle.write(_canonical_json(record) + "\n")
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._sequence += 1
        return record

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.flush()
            os.fsync(self._handle.fileno())
            self._handle.close()


class _AppendOnlyTraceWriter:
    def __init__(self, path: Path) -> None:
        self._handle = path.open("x", encoding="utf-8", newline="\n")

    def append(self, trace: Mapping[str, Any]) -> None:
        self._handle.write(_canonical_json(trace) + "\n")
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.flush()
            os.fsync(self._handle.fileno())
            self._handle.close()


def validate_config(config: TraceRunConfig) -> None:
    if config.track not in TRACKS:
        raise ValueError(f"track must be one of {list(TRACKS)}")
    if config.run_id is not None and not config.run_id.strip():
        raise ValueError("run_id must not be empty")
    for name in (
        "max_context",
        "max_new_tokens",
        "max_tool_result_bytes",
        "max_num_seqs",
        "max_num_batched_tokens",
    ):
        value = getattr(config, name)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if config.max_new_tokens >= config.max_context:
        raise ValueError("max_new_tokens must be smaller than max_context")
    if config.max_num_batched_tokens < config.max_num_seqs:
        raise ValueError("max_num_batched_tokens must be at least max_num_seqs")
    if not 0 < config.gpu_memory_utilization <= 1:
        raise ValueError("gpu_memory_utilization must be in (0, 1]")
    if config.request_timeout_seconds <= 0:
        raise ValueError("request_timeout_seconds must be positive")
    if not isinstance(config.seed, int) or isinstance(config.seed, bool):
        raise TypeError("seed must be an integer")


def load_generation_suite(
    manifest_path: Path,
    generation_cases_path: Path | None = None,
    fixtures_path: Path | None = None,
) -> tuple[dict[str, Any], tuple[GenerationCase, ...], dict[str, Any], dict[str, str]]:
    """Load only expectation-free generation cases and pinned fixture tools."""
    manifest_path = manifest_path.expanduser().resolve()
    manifest = _strict_json_loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise TypeError("manifest must contain a JSON object")
    suite_dir = manifest_path.parent
    generation_cases_path = (
        generation_cases_path.expanduser().resolve()
        if generation_cases_path is not None
        else suite_dir / str(manifest["generation_cases_file"])
    )
    fixtures_path = (
        fixtures_path.expanduser().resolve()
        if fixtures_path is not None
        else suite_dir / str(manifest["fixtures_file"])
    )
    raw_cases = read_jsonl(generation_cases_path)
    fixtures = _strict_json_loads(fixtures_path.read_text(encoding="utf-8"))
    if not isinstance(fixtures, dict):
        raise TypeError("fixtures must contain a JSON object")
    provenance = {
        "manifest_sha256": file_sha256(manifest_path),
        "generation_cases_sha256": file_sha256(generation_cases_path),
        "fixtures_sha256": file_sha256(fixtures_path),
    }
    for name in ("generation_cases_sha256", "fixtures_sha256"):
        if manifest.get(name) != provenance[name]:
            raise ValueError(
                f"{name} mismatch: manifest has {manifest.get(name)!r}, "
                f"calculated {provenance[name]!r}"
            )
    if manifest.get("task_count") != len(raw_cases):
        raise ValueError("generation case count does not match manifest task_count")

    cases: list[GenerationCase] = []
    identifiers: set[str] = set()
    for index, item in enumerate(raw_cases):
        if set(item) != _GENERATION_CASE_KEYS:
            raise ValueError(
                f"generation case {index} must contain exactly "
                f"{sorted(_GENERATION_CASE_KEYS)}"
            )
        task_id = item["id"]
        category = item["category"]
        prompt = item["prompt"]
        tools = item["tools"]
        limits = item["limits"]
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("generation case IDs must be non-empty strings")
        if task_id in identifiers:
            raise ValueError(f"duplicate generation case ID {task_id!r}")
        identifiers.add(task_id)
        if not isinstance(category, str) or not category:
            raise ValueError(f"generation case {task_id!r} needs a category")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"generation case {task_id!r} needs a prompt")
        if (
            not isinstance(tools, list)
            or not all(isinstance(name, str) and name for name in tools)
            or len(set(tools)) != len(tools)
        ):
            raise ValueError(f"generation case {task_id!r} has invalid tools")
        if not isinstance(limits, dict) or set(limits) != _LIMIT_KEYS:
            raise ValueError(
                f"generation case {task_id!r} limits must contain exactly "
                f"{sorted(_LIMIT_KEYS)}"
            )
        max_turns = limits["max_turns"]
        max_tool_calls = limits["max_tool_calls"]
        if (
            not isinstance(max_turns, int)
            or isinstance(max_turns, bool)
            or max_turns < 1
        ):
            raise ValueError(f"generation case {task_id!r} max_turns is invalid")
        if (
            not isinstance(max_tool_calls, int)
            or isinstance(max_tool_calls, bool)
            or max_tool_calls < 0
        ):
            raise ValueError(f"generation case {task_id!r} max_tool_calls is invalid")
        tool_definitions(fixtures, tools)
        cases.append(
            GenerationCase(
                task_id=task_id,
                category=category,
                prompt=prompt,
                tool_names=tuple(tools),
                max_turns=max_turns,
                max_tool_calls=max_tool_calls,
            )
        )
    return manifest, tuple(cases), fixtures, provenance


def validate_protocol_output(
    output_text: str,
    definitions: Mapping[str, Mapping[str, Any]],
) -> ProtocolValidation:
    """Validate syntax and schemas without consulting evaluator expectations."""
    try:
        calls = tuple(parse_tool_calls(output_text))
    except ValueError as tool_error:
        try:
            final = parse_final_answer(output_text)
        except ValueError as final_error:
            return ProtocolValidation(
                protocol_valid=False,
                kind="invalid",
                errors=(
                    f"TOOL_PARSE:{tool_error}",
                    f"FINAL_PARSE:{final_error}",
                ),
            )
        return ProtocolValidation(protocol_valid=True, kind="final", final=final)

    issues = [
        issue for call in calls for issue in validate_tool_call(call, definitions)
    ]
    if issues:
        return ProtocolValidation(
            protocol_valid=False,
            kind="tool",
            calls=calls,
            errors=tuple(
                f"TOOL_SCHEMA:{issue.code}:{issue.path}:{issue.message}"
                for issue in issues
            ),
        )
    return ProtocolValidation(protocol_valid=True, kind="tool", calls=calls)


def _normalize_prompt_ids(encoded: Any) -> tuple[int, ...]:
    if isinstance(encoded, Mapping):
        encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if encoded and isinstance(encoded[0], list):
        if len(encoded) != 1:
            raise ValueError("trace runner requires one rendered conversation")
        encoded = encoded[0]
    if (
        not isinstance(encoded, list)
        or not encoded
        or not all(type(token) is int for token in encoded)
    ):
        raise TypeError("chat template did not return non-empty integer token IDs")
    return tuple(encoded)


def _render_prompt(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]],
    *,
    enable_thinking: bool,
) -> tuple[int, ...]:
    encoded = tokenizer.apply_chat_template(
        list(messages),
        tools=list(tools),
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    return _normalize_prompt_ids(encoded)


def _call_dict(call: ToolCall) -> dict[str, Any]:
    return {"name": call.name, "arguments": call.arguments}


def _assistant_tool_message(calls: Sequence[ToolCall]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": dict(call.arguments),
                },
            }
            for call in calls
        ],
    }


def _repair_message(errors: Sequence[str]) -> dict[str, str]:
    rendered = "\n".join(f"- {error}" for error in errors)
    return {"role": "user", "content": REPAIR_POLICY.format(errors=rendered)}


def _json_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (tuple, list)):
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
        "enable_chunked_prefill",
        "enforce_eager",
        "cudagraph_capture_sizes",
        "max_cudagraph_capture_size",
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
        "engine_args_class": (
            type(engine_args).__name__ if engine_args is not None else None
        ),
        "effective_options": options,
    }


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
    try:
        import torch

        if not torch.cuda.is_available():
            return {}
        properties = torch.cuda.get_device_properties(0)
        result: dict[str, Any] = {
            "name": properties.name,
            "compute_capability": f"{properties.major}.{properties.minor}",
            "total_memory_bytes": int(properties.total_memory),
        }
        try:
            query = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=uuid,driver_version,memory.used,memory.free,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.splitlines()[0]
            uuid, driver, used_mib, free_mib, total_mib = (
                item.strip() for item in query.split(",")
            )
            result.update(
                {
                    "uuid": uuid,
                    "driver_version": driver,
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


def _model_revision(model_path: Path) -> str | None:
    metadata = (
        model_path / ".cache" / "huggingface" / "download" / "config.json.metadata"
    )
    try:
        return metadata.read_text(encoding="utf-8").splitlines()[0].strip()
    except (OSError, IndexError):
        return None


def _model_hashes(model_path: Path) -> dict[str, str]:
    candidates = [
        model_path / "config.json",
        model_path / "chat_template.jinja",
        model_path / "tokenizer.json",
        model_path / "tokenizer_config.json",
        model_path / "model.safetensors.index.json",
        *sorted(model_path.glob("model*.safetensors")),
    ]
    return {path.name: file_sha256(path) for path in candidates if path.is_file()}


async def _default_runtime_factory(config: TraceRunConfig) -> VLLMRuntime:
    return VLLMRuntime.from_model(
        str(config.model.expanduser().resolve()),
        max_context=config.max_context,
        max_sessions=1,
        max_num_seqs=config.max_num_seqs,
        max_pending_requests=1,
        max_num_batched_tokens=config.max_num_batched_tokens,
        gpu_memory_utilization=config.gpu_memory_utilization,
        cudagraph_capture_size=1,
        enforce_eager=config.eager,
    )


def _case_tools(
    fixtures: Mapping[str, Any], case: GenerationCase
) -> tuple[dict[str, Any], ...]:
    definitions = tool_definitions(fixtures, case.tool_names)
    return tuple(
        {"type": "function", "function": definition}
        for definition in definitions.values()
    )


async def _run_case(
    case: GenerationCase,
    *,
    config: TraceRunConfig,
    run_id: str,
    fixtures: Mapping[str, Any],
    tokenizer: Any,
    runtime: Any,
    events: AppendOnlyEventWriter,
    clock: Callable[[], float],
) -> tuple[dict[str, Any], dict[str, Any]]:
    tools = _case_tools(fixtures, case)
    definitions = {str(tool["function"]["name"]): tool["function"] for tool in tools}
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": f"{fixtures['system_policy'].strip()}\n\n{FINAL_OUTPUT_POLICY}",
        },
        {"role": "user", "content": case.prompt},
    ]
    turns: list[dict[str, str]] = []
    repair_attempts = 0
    generated_tool_calls = 0
    executed_tool_calls = 0
    termination = "turn_cap"
    runner_error: str | None = None
    session_id = f"finance-{case.task_id}"
    runtime.create_session(session_id)
    try:
        while len(turns) < case.max_turns:
            turn_index = len(turns)
            attempt_index = 0
            invalid_output = ""
            invalid_errors: tuple[str, ...] = ()
            while True:
                attempt_messages: Sequence[Mapping[str, Any]] = messages
                if attempt_index:
                    attempt_messages = [
                        *messages,
                        {"role": "assistant", "content": invalid_output},
                        _repair_message(invalid_errors),
                    ]
                prompt_ids = _render_prompt(
                    tokenizer,
                    attempt_messages,
                    tools,
                    enable_thinking=config.enable_thinking,
                )
                prompt_sha256 = token_ids_sha256(prompt_ids)
                request_id = (
                    f"{run_id}:{case.task_id}:turn-{turn_index}:attempt-{attempt_index}"
                )
                if len(prompt_ids) + config.max_new_tokens > config.max_context:
                    termination = "context_limit"
                    runner_error = (
                        f"prompt ({len(prompt_ids)}) plus output limit "
                        f"({config.max_new_tokens}) exceeds max_context "
                        f"({config.max_context})"
                    )
                    events.append(
                        "generation_blocked",
                        task_id=case.task_id,
                        track=config.track,
                        turn_index=turn_index,
                        attempt_index=attempt_index,
                        request_id=request_id,
                        prompt_sha256=prompt_sha256,
                        prompt_token_ids=list(prompt_ids),
                        reason="context_limit",
                        message=runner_error,
                    )
                    break

                monotonic_started = clock()
                try:
                    result = await asyncio.wait_for(
                        runtime.generate(
                            session_id,
                            prompt_ids,
                            max_new_tokens=config.max_new_tokens,
                            sampling=VLLMSampling(
                                temperature=0.0,
                                seed=config.seed,
                                ignore_eos=False,
                            ),
                            request_id=request_id,
                        ),
                        timeout=config.request_timeout_seconds,
                    )
                except Exception as exc:  # noqa: BLE001 - audit backend failures
                    monotonic_finished = clock()
                    termination = "generation_error"
                    runner_error = f"{type(exc).__name__}: {exc}"
                    events.append(
                        "generation_failed",
                        task_id=case.task_id,
                        track=config.track,
                        turn_index=turn_index,
                        attempt_index=attempt_index,
                        request_id=request_id,
                        prompt_sha256=prompt_sha256,
                        prompt_token_ids=list(prompt_ids),
                        monotonic_started=monotonic_started,
                        monotonic_finished=monotonic_finished,
                        error_type=type(exc).__name__,
                        error_message=str(exc),
                    )
                    break
                monotonic_finished = clock()
                if not isinstance(result, VLLMGenerationResult):
                    raise TypeError("runtime.generate must return VLLMGenerationResult")

                validation = validate_protocol_output(result.output_text, definitions)
                natural_stop = result.finish_reason == "stop"
                validation_errors = list(validation.errors)
                if not natural_stop:
                    validation_errors.append(
                        f"NON_NATURAL_STOP:finish_reason={result.finish_reason}"
                    )
                can_repair = (
                    config.track == "harness"
                    and repair_attempts == 0
                    and not validation.protocol_valid
                    and natural_stop
                )
                selected = not can_repair
                events.append(
                    "generation_completed",
                    task_id=case.task_id,
                    track=config.track,
                    turn_index=turn_index,
                    attempt_index=attempt_index,
                    request_id=request_id,
                    prompt_sha256=prompt_sha256,
                    prompt_token_ids=list(prompt_ids),
                    output_text=result.output_text,
                    output_token_ids=list(result.output_ids),
                    output_token_ids_sha256=token_ids_sha256(result.output_ids),
                    finish_reason=result.finish_reason,
                    monotonic_started=monotonic_started,
                    monotonic_finished=monotonic_finished,
                    protocol_kind=validation.kind,
                    protocol_valid=validation.protocol_valid,
                    selected=selected,
                    validation_errors=validation_errors,
                    adapter_queue_wait_seconds=result.queue_wait_seconds,
                    engine_queue_wait_seconds=result.engine_queue_wait_seconds,
                    time_to_first_token_seconds=result.time_to_first_token_seconds,
                    generation_seconds=result.generation_seconds,
                    total_seconds=result.total_seconds,
                )
                if can_repair:
                    invalid_output = result.output_text
                    invalid_errors = validation.errors
                    repair_attempts += 1
                    attempt_index = 1
                    continue

                turns.append({"output": result.output_text})
                if not natural_stop:
                    termination = "non_natural_stop"
                    break
                if not validation.protocol_valid:
                    termination = "protocol_invalid"
                    break
                if validation.kind == "final":
                    termination = "final"
                    break

                calls = validation.calls
                generated_tool_calls += len(calls)
                if generated_tool_calls > case.max_tool_calls:
                    for call_index, call in enumerate(calls):
                        events.append(
                            "tool_executed",
                            task_id=case.task_id,
                            track=config.track,
                            turn_index=turn_index,
                            call_index=call_index,
                            call=_call_dict(call),
                            disposition="blocked",
                            fed_to_model=False,
                            block_reason="tool_call_cap",
                        )
                    termination = "tool_call_cap"
                    break

                outcomes: list[tuple[ToolCall, str, Any | None, str | None]] = []
                for call in calls:
                    try:
                        tool_result = execute_fixture_call(call, fixtures)
                    except LookupError as exc:
                        outcomes.append((call, "blocked", None, str(exc)))
                    else:
                        canonical_result = _canonical_json(tool_result)
                        result_bytes = len(canonical_result.encode("utf-8"))
                        if result_bytes > config.max_tool_result_bytes:
                            outcomes.append(
                                (
                                    call,
                                    "blocked",
                                    None,
                                    f"tool_result_too_large:{result_bytes}>{config.max_tool_result_bytes}",
                                )
                            )
                        else:
                            outcomes.append((call, "executed", tool_result, None))
                all_executed = all(item[1] == "executed" for item in outcomes)
                for call_index, (
                    call,
                    disposition,
                    tool_result,
                    block_reason,
                ) in enumerate(outcomes):
                    fields: dict[str, Any] = {
                        "task_id": case.task_id,
                        "track": config.track,
                        "turn_index": turn_index,
                        "call_index": call_index,
                        "call": _call_dict(call),
                        "disposition": disposition,
                        "fed_to_model": all_executed,
                    }
                    if disposition == "executed":
                        canonical_result = _canonical_json(tool_result)
                        fields.update(
                            {
                                "result": tool_result,
                                "result_sha256": _sha256_text(canonical_result),
                            }
                        )
                        executed_tool_calls += 1
                    else:
                        fields["fed_to_model"] = False
                        fields["block_reason"] = block_reason
                    events.append("tool_executed", **fields)
                if not all_executed:
                    termination = "tool_blocked"
                    break

                messages.append(_assistant_tool_message(calls))
                for call, _, tool_result, _ in outcomes:
                    messages.append(
                        {
                            "role": "tool",
                            "name": call.name,
                            "content": _canonical_json(tool_result),
                        }
                    )
                break

            if termination != "turn_cap":
                break
        else:
            termination = "turn_cap"
    finally:
        try:
            runtime.delete_session(session_id)
        except (AttributeError, KeyError, RuntimeError):
            pass

    trace = {
        "task_id": case.task_id,
        "track": config.track,
        "repair_attempts": repair_attempts,
        "turns": turns,
        "run_id": run_id,
        "termination": termination,
    }
    summary = {
        "task_id": case.task_id,
        "category": case.category,
        "track": config.track,
        "termination": termination,
        "repair_attempts": repair_attempts,
        "turn_count": len(turns),
        "generated_tool_calls": generated_tool_calls,
        "executed_tool_calls": executed_tool_calls,
        "protocol_completed": termination == "final",
        "runner_error": runner_error,
    }
    return trace, summary


async def run_trace_generation_async(
    config: TraceRunConfig,
    *,
    tokenizer: Any | None = None,
    runtime_factory: Callable[[TraceRunConfig], Any] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Generate traces, preserving every attempt in an immutable sidecar log."""
    validate_config(config)
    model_path = config.model.expanduser().resolve()
    if not model_path.is_dir():
        raise ValueError(f"model directory does not exist: {model_path}")
    manifest, cases, fixtures, suite_provenance = load_generation_suite(
        config.manifest,
        config.generation_cases,
        config.fixtures,
    )
    manifest_path = config.manifest.expanduser().resolve()
    generation_cases_path = (
        config.generation_cases.expanduser().resolve()
        if config.generation_cases is not None
        else manifest_path.parent / str(manifest["generation_cases_file"])
    )
    fixtures_path = (
        config.fixtures.expanduser().resolve()
        if config.fixtures is not None
        else manifest_path.parent / str(manifest["fixtures_file"])
    )
    run_id = config.run_id or uuid4().hex
    output_dir = config.output_dir.expanduser().resolve()
    root = Path(__file__).resolve().parents[1]
    git_at_start = _git_metadata(root)
    output_dir.mkdir(parents=True, exist_ok=False)
    events_path = output_dir / "events.jsonl"
    traces_path = output_dir / "traces.jsonl"
    run_path = output_dir / "run.json"
    events = AppendOnlyEventWriter(events_path, run_id)
    traces = _AppendOnlyTraceWriter(traces_path)
    runtime: Any | None = None
    engine_metadata: dict[str, Any] = {}
    gpu_metadata: dict[str, Any] = {}
    started_utc = _utc_now()
    resolved_configuration = {
        **asdict(config),
        "model": str(model_path),
        "output_dir": str(output_dir),
        "manifest": str(manifest_path),
        "generation_cases": str(generation_cases_path),
        "fixtures": str(fixtures_path),
    }
    events.append(
        "run_started",
        track=config.track,
        command=list(sys.argv),
        configuration=resolved_configuration,
        suite={
            "suite": manifest.get("suite"),
            "subset": manifest.get("subset"),
            "task_count": len(cases),
            **suite_provenance,
        },
        prompt_policy={
            "version": PROMPT_POLICY_VERSION,
            "final_output_sha256": _sha256_text(FINAL_OUTPUT_POLICY),
            "repair_sha256": _sha256_text(REPAIR_POLICY),
        },
    )
    case_summaries: list[dict[str, Any]] = []
    close_attempted = False
    try:
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                local_files_only=True,
            )
        factory = runtime_factory or _default_runtime_factory
        runtime = factory(config)
        if inspect.isawaitable(runtime):
            runtime = await runtime
        engine_metadata = _engine_provenance(runtime)
        gpu_metadata = _gpu_metadata()

        for case in cases:
            events.append(
                "case_started",
                task_id=case.task_id,
                track=config.track,
                category=case.category,
                limits={
                    "max_turns": case.max_turns,
                    "max_tool_calls": case.max_tool_calls,
                },
            )
            trace, summary = await _run_case(
                case,
                config=config,
                run_id=run_id,
                fixtures=fixtures,
                tokenizer=tokenizer,
                runtime=runtime,
                events=events,
                clock=clock,
            )
            traces.append(trace)
            case_summaries.append(summary)
            events.append("case_completed", **summary)

        protocol_generation_passed = all(
            summary["protocol_completed"] for summary in case_summaries
        )
        if runtime is not None:
            close_attempted = True
            await runtime.close()
        events.append(
            "run_completed",
            track=config.track,
            task_count=len(cases),
            protocol_completed_count=sum(
                int(summary["protocol_completed"]) for summary in case_summaries
            ),
            protocol_generation_passed=protocol_generation_passed,
        )
    except BaseException as exc:
        events.append(
            "run_failed",
            track=config.track,
            error_type=type(exc).__name__,
            error_message=str(exc),
        )
        raise
    finally:
        if runtime is not None and not close_attempted:
            try:
                await runtime.close()
            finally:
                traces.close()
                events.close()
        else:
            traces.close()
            events.close()

    source_paths = (
        Path(__file__).resolve(),
        root / "decodebench" / "agent_eval.py",
        root / "decodebench" / "vllm_runtime.py",
    )
    run = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "started_utc": started_utc,
        "completed_utc": _utc_now(),
        "command": list(sys.argv),
        "track": config.track,
        "protocol_generation_passed": protocol_generation_passed,
        "configuration": resolved_configuration,
        "suite": {
            "suite": manifest.get("suite"),
            "subset": manifest.get("subset"),
            "task_count": len(cases),
            **suite_provenance,
        },
        "provenance": {
            "git": git_at_start,
            "source_sha256": {
                str(path.relative_to(root)): file_sha256(path)
                for path in source_paths
                if path.is_file()
            },
            "prompt_policy_version": PROMPT_POLICY_VERSION,
            "final_output_policy_sha256": _sha256_text(FINAL_OUTPUT_POLICY),
            "repair_policy_sha256": _sha256_text(REPAIR_POLICY),
        },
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
        "gpu": gpu_metadata,
        "engine": engine_metadata,
        "sampling": {
            "temperature": 0.0,
            "seed": config.seed,
            "ignore_eos": False,
            "max_new_tokens": config.max_new_tokens,
            "enable_thinking": config.enable_thinking,
        },
        "artifacts": {
            "events": {
                "path": str(events_path),
                "sha256": file_sha256(events_path),
            },
            "traces": {
                "path": str(traces_path),
                "sha256": file_sha256(traces_path),
            },
        },
        "cases": case_summaries,
    }
    with run_path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(run, indent=2, ensure_ascii=False, default=str) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_SUITE_DIR / "manifest.json",
    )
    parser.add_argument("--generation-cases", type=Path)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--track", choices=TRACKS, required=True)
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-tool-result-bytes", type=int, default=32768)
    parser.add_argument("--max-num-seqs", type=int, default=1)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.50)
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument("--compiled", dest="eager", action="store_false")
    execution.add_argument("--eager", dest="eager", action="store_true")
    parser.set_defaults(eager=False)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--request-timeout-seconds", type=float, default=120.0)
    parser.add_argument("--run-id")
    return parser


def config_from_args(args: argparse.Namespace) -> TraceRunConfig:
    return TraceRunConfig(
        model=args.model,
        output_dir=args.output_dir,
        track=args.track,
        manifest=args.manifest,
        generation_cases=args.generation_cases,
        fixtures=args.fixtures,
        max_context=args.max_context,
        max_new_tokens=args.max_new_tokens,
        max_tool_result_bytes=args.max_tool_result_bytes,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        eager=args.eager,
        seed=args.seed,
        enable_thinking=args.enable_thinking,
        request_timeout_seconds=args.request_timeout_seconds,
        run_id=args.run_id,
    )


def main(argv: Sequence[str] | None = None) -> int:
    config = config_from_args(build_parser().parse_args(argv))
    result = asyncio.run(run_trace_generation_async(config))
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0 if result["protocol_generation_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
