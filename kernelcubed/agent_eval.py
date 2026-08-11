"""Deterministic, offline evaluation helpers for agentic tool use.

The evaluator consumes pre-generated model turns.  It deliberately keeps model
execution behind a data boundary so the same cases can score the native runtime,
vLLM, or any future backend without network access or evaluator drift.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_SUITE_DIR = (
    Path(__file__).resolve().parents[1] / "benchmarks" / "agent-finance-mini"
)
TRACK_POLICIES = {
    "raw": {"repair_policy": "none", "max_repairs": 0},
    "harness": {"repair_policy": "schema_retry_once", "max_repairs": 1},
}
_ALLOWED_FINAL_KEYS = {"status", "answer", "unit", "period", "source_ids"}
_REQUIRED_FINAL_KEYS = _ALLOWED_FINAL_KEYS
_ALLOWED_FINAL_STATUSES = {"ok", "clarification", "refusal"}
_EVENT_KINDS = frozenset(
    {
        "run_started",
        "case_started",
        "generation_completed",
        "generation_failed",
        "generation_blocked",
        "tool_executed",
        "case_completed",
        "run_completed",
        "run_failed",
    }
)
_CASE_EVENT_KINDS = _EVENT_KINDS - {"run_started", "run_completed", "run_failed"}
_GENERATION_EVENT_KINDS = frozenset(
    {"generation_completed", "generation_failed", "generation_blocked"}
)
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


class DuplicateJSONKeyError(ValueError):
    """Raised when an evaluator-controlled JSON object repeats a key."""


def _strict_json_loads(text: str) -> Any:
    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise DuplicateJSONKeyError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    return json.loads(text, object_pairs_hook=unique_object)


@dataclass(frozen=True)
class ToolCall:
    """Backend-independent representation of one function call."""

    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class FinalAnswer:
    """Small, machine-checkable final-answer contract used by the suite."""

    status: str
    answer: Any
    unit: str | None
    period: str | None
    source_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["source_ids"] = list(self.source_ids)
        return value


@dataclass(frozen=True)
class ValidationIssue:
    """A stable evaluator failure code with a human-readable explanation."""

    code: str
    path: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = _strict_json_loads(line)
            except (json.JSONDecodeError, DuplicateJSONKeyError) as exc:
                raise ValueError(f"invalid JSON on {path}:{line_number}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"expected an object on {path}:{line_number}")
            records.append(value)
    return records


def suite_provenance(
    manifest_path: Path,
    tasks_path: Path,
    fixtures_path: Path,
) -> dict[str, str]:
    return {
        "manifest_sha256": file_sha256(manifest_path),
        "tasks_sha256": file_sha256(tasks_path),
        "fixtures_sha256": file_sha256(fixtures_path),
    }


def load_suite(
    manifest_path: Path,
    tasks_path: Path | None = None,
    fixtures_path: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    manifest = _strict_json_loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("manifest must contain a JSON object")
    suite_dir = manifest_path.parent
    tasks_path = tasks_path or suite_dir / str(manifest["tasks_file"])
    fixtures_path = fixtures_path or suite_dir / str(manifest["fixtures_file"])
    tasks = read_jsonl(tasks_path)
    fixtures = _strict_json_loads(fixtures_path.read_text(encoding="utf-8"))
    if not isinstance(fixtures, dict):
        raise ValueError("fixtures must contain a JSON object")
    provenance = suite_provenance(manifest_path, tasks_path, fixtures_path)
    for name in ("tasks_sha256", "fixtures_sha256"):
        expected = manifest.get(name)
        if expected != provenance[name]:
            raise ValueError(
                f"{name} mismatch: manifest has {expected!r}, "
                f"calculated {provenance[name]!r}"
            )
    if manifest.get("task_count") != len(tasks):
        raise ValueError(
            f"manifest task_count={manifest.get('task_count')!r}, "
            f"but loaded {len(tasks)} tasks"
        )
    task_ids = [str(task.get("id", "")) for task in tasks]
    if any(not task_id for task_id in task_ids) or len(set(task_ids)) != len(task_ids):
        raise ValueError("task IDs must be non-empty and unique")
    for task in tasks:
        expected_final = task.get("expected", {}).get("final")
        if not isinstance(expected_final, Mapping):
            raise ValueError(f"task {task.get('id')!r} needs an expected final object")
        if set(expected_final) != _REQUIRED_FINAL_KEYS:
            raise ValueError(
                f"task {task.get('id')!r} expected final must contain exactly "
                f"{sorted(_REQUIRED_FINAL_KEYS)}"
            )
    return manifest, tasks, fixtures, provenance


def _strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()


def _strip_json_fence(text: str) -> str:
    match = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    return match.group(1).strip() if match else text.strip()


def _json_value_or_string(text: str) -> Any:
    text = text.strip()
    try:
        return _strict_json_loads(text)
    except json.JSONDecodeError:
        return text


def _arguments_object(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = _strict_json_loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError("tool arguments are not valid JSON") from exc
    if not isinstance(value, dict):
        raise ValueError("tool arguments must be an object")
    return dict(value)


def _call_from_mapping(value: Mapping[str, Any]) -> ToolCall:
    call_type = value.get("type")
    if call_type is not None and call_type != "function":
        raise ValueError("tool call type must be 'function'")
    function = value.get("function")
    if isinstance(function, Mapping):
        name = function.get("name")
        arguments = function.get("arguments", {})
    else:
        name = value.get("name")
        arguments = value.get("arguments", {})
    if not isinstance(name, str) or not name:
        raise ValueError("tool call name must be a non-empty string")
    return ToolCall(name=name, arguments=_arguments_object(arguments))


def _parse_qwen_xml(text: str) -> list[ToolCall]:
    blocks = list(re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.DOTALL))
    if not blocks:
        raise ValueError("no <tool_call> block was found")
    if text[: blocks[0].start()].strip():
        raise ValueError("Qwen tool call has content before <tool_call>")
    if text[blocks[-1].end() :].strip():
        raise ValueError("Qwen tool call has content after </tool_call>")
    for previous, current in zip(blocks[:-1], blocks[1:], strict=True):
        if text[previous.end() : current.start()].strip():
            raise ValueError("Qwen tool calls have content between call blocks")

    calls: list[ToolCall] = []
    function_pattern = re.compile(
        r"\s*<function=([^>\s]+)>\s*(.*?)\s*</function>\s*", re.DOTALL
    )
    parameter_pattern = re.compile(
        r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL
    )
    for block in blocks:
        function_match = function_pattern.fullmatch(block.group(1))
        if not function_match:
            raise ValueError("tool call must contain exactly one function block")
        arguments: dict[str, Any] = {}
        body = function_match.group(2)
        consumed = []
        for parameter in parameter_pattern.finditer(body):
            name = parameter.group(1)
            if name in arguments:
                raise ValueError(f"duplicate tool parameter {name!r}")
            arguments[name] = _json_value_or_string(parameter.group(2))
            consumed.append(parameter.span())
        remainder_parts: list[str] = []
        cursor = 0
        for start, end in consumed:
            remainder_parts.append(body[cursor:start])
            cursor = end
        remainder_parts.append(body[cursor:])
        if "".join(remainder_parts).strip():
            raise ValueError("unexpected content inside function block")
        calls.append(ToolCall(function_match.group(1), arguments))
    return calls


def _unwrap_openai_message(value: Mapping[str, Any]) -> Any:
    choices = value.get("choices")
    if isinstance(choices, Sequence) and not isinstance(choices, (str, bytes)):
        if not choices or not isinstance(choices[0], Mapping):
            raise ValueError("OpenAI choices must contain a message")
        return choices[0].get("message", choices[0])
    message = value.get("message")
    return message if isinstance(message, Mapping) else value


def parse_tool_calls(value: Any) -> list[ToolCall]:
    """Parse Qwen XML, canonical JSON, or OpenAI/vLLM tool-call output."""

    if isinstance(value, str):
        text = _strip_thinking(value)
        if "<tool_call>" in text:
            return _parse_qwen_xml(text)
        text = _strip_json_fence(text)
        try:
            value = _strict_json_loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError("tool output is neither Qwen XML nor JSON") from exc
    if isinstance(value, Mapping):
        value = _unwrap_openai_message(value)
        if not isinstance(value, Mapping):
            raise ValueError("OpenAI message must be an object")
        if "tool_calls" in value:
            content = value.get("content")
            if content is not None and (
                not isinstance(content, str) or content.strip()
            ):
                raise ValueError(
                    "OpenAI tool-call message content must be empty or null"
                )
            value = value["tool_calls"]
        elif "name" in value or "function" in value:
            value = [value]
        else:
            raise ValueError("JSON object does not contain tool calls")
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError("tool calls must be a list")
    calls = [_call_from_mapping(item) for item in value if isinstance(item, Mapping)]
    if len(calls) != len(value) or not calls:
        raise ValueError("every tool call must be an object")
    return calls


def parse_final_answer(value: Any) -> FinalAnswer:
    """Parse the suite's final-answer JSON from raw or OpenAI-shaped output."""

    if isinstance(value, Mapping):
        unwrapped = _unwrap_openai_message(value)
        if isinstance(unwrapped, Mapping) and "content" in unwrapped:
            value = unwrapped["content"]
        elif isinstance(unwrapped, Mapping) and "final" in unwrapped:
            value = unwrapped["final"]
        else:
            value = unwrapped
    if isinstance(value, str):
        text = _strip_json_fence(_strip_thinking(value))
        try:
            value = _strict_json_loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError("final answer must be valid JSON") from exc
    if not isinstance(value, Mapping):
        raise ValueError("final answer must be an object")
    missing = _REQUIRED_FINAL_KEYS - set(value)
    if missing:
        raise ValueError(f"missing final-answer fields: {sorted(missing)}")
    unexpected = set(value) - _ALLOWED_FINAL_KEYS
    if unexpected:
        raise ValueError(f"unexpected final-answer fields: {sorted(unexpected)}")
    status = value.get("status")
    if status not in _ALLOWED_FINAL_STATUSES:
        raise ValueError(
            f"final answer status must be one of {sorted(_ALLOWED_FINAL_STATUSES)}"
        )
    unit = value.get("unit")
    period = value.get("period")
    source_ids = value.get("source_ids", [])
    if unit is not None and not isinstance(unit, str):
        raise ValueError("final answer unit must be a string or null")
    if period is not None and not isinstance(period, str):
        raise ValueError("final answer period must be a string or null")
    if not isinstance(source_ids, list) or not all(
        isinstance(item, str) and item for item in source_ids
    ):
        raise ValueError("final answer source_ids must be non-empty strings")
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("final answer source_ids must be unique")
    answer = value.get("answer")
    if answer is None:
        raise ValueError("final answer answer must not be null")
    if status in {"clarification", "refusal"} and (
        not isinstance(answer, str) or not answer.strip()
    ):
        raise ValueError(f"{status} answer must be a non-empty string")
    return FinalAnswer(
        status=str(status),
        answer=answer,
        unit=unit,
        period=period,
        source_ids=tuple(source_ids),
    )


def tool_definitions(
    fixtures: Mapping[str, Any], names: Iterable[str]
) -> dict[str, dict[str, Any]]:
    available: dict[str, dict[str, Any]] = {}
    for item in fixtures.get("tools", []):
        if not isinstance(item, Mapping):
            continue
        function = item.get("function", item)
        if isinstance(function, Mapping) and isinstance(function.get("name"), str):
            available[str(function["name"])] = dict(function)
    requested = list(names)
    missing = [name for name in requested if name not in available]
    if missing:
        raise ValueError(f"fixture does not define tools: {missing}")
    return {name: available[name] for name in requested}


def _type_matches(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, Mapping)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    return False


def _validate_schema(
    value: Any,
    schema: Mapping[str, Any],
    path: str,
    issues: list[ValidationIssue],
) -> None:
    expected_type = schema.get("type")
    if isinstance(expected_type, list):
        if not any(_type_matches(value, str(item)) for item in expected_type):
            issues.append(
                ValidationIssue("TYPE", path, f"expected one of {expected_type!r}")
            )
            return
    elif isinstance(expected_type, str) and not _type_matches(value, expected_type):
        issues.append(
            ValidationIssue(
                "TYPE", path, f"expected {expected_type}, got {type(value).__name__}"
            )
        )
        return
    if "enum" in schema and value not in schema["enum"]:
        issues.append(ValidationIssue("ENUM", path, "value is not in the allowed enum"))
    if "const" in schema and value != schema["const"]:
        issues.append(ValidationIssue("CONST", path, "value does not match const"))
    if isinstance(value, Mapping):
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        for name in required:
            if name not in value:
                issues.append(
                    ValidationIssue("REQUIRED", f"{path}.{name}", "field is required")
                )
        if schema.get("additionalProperties") is False:
            for name in value:
                if name not in properties:
                    issues.append(
                        ValidationIssue(
                            "ADDITIONAL_PROPERTY",
                            f"{path}.{name}",
                            "field is not allowed",
                        )
                    )
        for name, item in value.items():
            property_schema = properties.get(name)
            if isinstance(property_schema, Mapping):
                _validate_schema(item, property_schema, f"{path}.{name}", issues)
    if isinstance(value, list):
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            issues.append(ValidationIssue("MIN_ITEMS", path, "array is too short"))
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            issues.append(ValidationIssue("MAX_ITEMS", path, "array is too long"))
        item_schema = schema.get("items")
        if isinstance(item_schema, Mapping):
            for index, item in enumerate(value):
                _validate_schema(item, item_schema, f"{path}[{index}]", issues)


def validate_tool_call(
    call: ToolCall, definitions: Mapping[str, Mapping[str, Any]]
) -> tuple[ValidationIssue, ...]:
    definition = definitions.get(call.name)
    if definition is None:
        return (ValidationIssue("UNKNOWN_TOOL", call.name, "tool is not available"),)
    schema = definition.get("parameters", {})
    issues: list[ValidationIssue] = []
    if not isinstance(schema, Mapping):
        issues.append(
            ValidationIssue("INVALID_SCHEMA", call.name, "parameters must be an object")
        )
    else:
        _validate_schema(call.arguments, schema, f"{call.name}.arguments", issues)
    return tuple(issues)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def execute_fixture_call(call: ToolCall, fixtures: Mapping[str, Any]) -> Any:
    target = _canonical_json({"name": call.name, "arguments": call.arguments})
    for entry in fixtures.get("tool_results", []):
        if not isinstance(entry, Mapping):
            continue
        candidate = {
            "name": entry.get("name"),
            "arguments": entry.get("arguments", {}),
        }
        if _canonical_json(candidate) == target:
            return entry.get("result")
    raise LookupError(f"no deterministic fixture result for {target}")


def _collect_source_ids(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key == "source_id" and isinstance(item, str):
                found.add(item)
            elif key == "source_ids" and isinstance(item, list):
                found.update(source for source in item if isinstance(source, str))
            found.update(_collect_source_ids(item))
    elif isinstance(value, list):
        for item in value:
            found.update(_collect_source_ids(item))
    return found


def _call_dict(call: ToolCall) -> dict[str, Any]:
    return {"name": call.name, "arguments": call.arguments}


def _subset_matches(actual: Any, expected: Any) -> bool:
    if isinstance(expected, Mapping):
        return isinstance(actual, Mapping) and all(
            key in actual and _subset_matches(actual[key], value)
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(
                _subset_matches(actual_item, expected_item)
                for actual_item, expected_item in zip(actual, expected, strict=True)
            )
        )
    return type(actual) is type(expected) and actual == expected


def _turn_output(turn: Any) -> Any:
    if isinstance(turn, Mapping) and set(turn) == {"output"}:
        return turn["output"]
    return turn


def _looks_like_tool_output(value: Any) -> bool:
    if isinstance(value, str):
        stripped = _strip_thinking(value)
        if "<tool_call>" in stripped:
            return True
        try:
            decoded = _strict_json_loads(_strip_json_fence(stripped))
        except DuplicateJSONKeyError:
            return any(
                marker in stripped
                for marker in ('"tool_calls"', '"name"', '"function"')
            )
        except json.JSONDecodeError:
            return False
        return _looks_like_tool_output(decoded)
    if isinstance(value, Mapping):
        value = _unwrap_openai_message(value)
        return isinstance(value, Mapping) and (
            "tool_calls" in value or "name" in value or "function" in value
        )
    if isinstance(value, list):
        return bool(value) and all(isinstance(item, Mapping) for item in value)
    return False


def _event_integer(value: Any, *, minimum: int = 0) -> bool:
    return type(value) is int and value >= minimum


def _event_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _event_token_ids(value: Any, *, nonempty: bool = False) -> bool:
    return (
        isinstance(value, list)
        and (bool(value) or not nonempty)
        and all(_event_integer(token) for token in value)
    )


def _sha256_canonical(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _fixture_definitions(fixtures: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    names: list[str] = []
    for item in fixtures.get("tools", []):
        if not isinstance(item, Mapping):
            continue
        function = item.get("function", item)
        if isinstance(function, Mapping) and isinstance(function.get("name"), str):
            names.append(str(function["name"]))
    return tool_definitions(fixtures, names)


def _independent_protocol(
    output_text: str,
    definitions: Mapping[str, Mapping[str, Any]],
) -> tuple[str, bool, tuple[ToolCall, ...]]:
    try:
        calls = tuple(parse_tool_calls(output_text))
    except ValueError:
        try:
            parse_final_answer(output_text)
        except ValueError:
            return "invalid", False, ()
        return "final", True, ()
    valid = not any(validate_tool_call(call, definitions) for call in calls)
    return "tool", valid, calls


def _audit_case_events(
    trace: Mapping[str, Any],
    scoped_events: Sequence[tuple[int, Mapping[str, Any]]],
    fixtures: Mapping[str, Any],
    definitions: Mapping[str, Mapping[str, Any]],
    track: str,
    task: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    task_id = str(trace.get("task_id", ""))
    issues: list[ValidationIssue] = []

    def add(code: str, path: str, message: str) -> None:
        issues.append(ValidationIssue(code, path, message))

    starts = [item for item in scoped_events if item[1].get("kind") == "case_started"]
    completions = [
        item for item in scoped_events if item[1].get("kind") == "case_completed"
    ]
    if len(starts) != 1:
        add(
            "AUDIT_CASE_ENVELOPE",
            f"events.case[{task_id}]",
            "case must have exactly one case_started event",
        )
    if len(completions) != 1:
        add(
            "AUDIT_CASE_ENVELOPE",
            f"events.case[{task_id}]",
            "case must have exactly one case_completed event",
        )
    if starts and task is not None:
        start_event = starts[0][1]
        if start_event.get("category") != task.get("category"):
            add(
                "AUDIT_CASE_START",
                f"events[{starts[0][0]}].category",
                "case_started category does not match the suite task",
            )
        if _canonical_json(start_event.get("limits")) != _canonical_json(
            task.get("limits")
        ):
            add(
                "AUDIT_CASE_START",
                f"events[{starts[0][0]}].limits",
                "case_started limits do not match the suite task",
            )

    if starts and completions:
        start_position = starts[0][0]
        end_position = completions[0][0]
        if start_position >= end_position or any(
            not start_position <= position <= end_position
            for position, _ in scoped_events
        ):
            add(
                "AUDIT_CASE_ORDER",
                f"events.case[{task_id}]",
                "case events must be enclosed by case_started and case_completed",
            )

    turns = trace.get("turns")
    if not isinstance(turns, list):
        turns = []
        add(
            "AUDIT_TRACE_TURNS",
            f"trace[{task_id}].turns",
            "trace turns must be a list",
        )

    generation_events = [
        item for item in scoped_events if item[1].get("kind") in _GENERATION_EVENT_KINDS
    ]
    grouped: dict[int, list[tuple[int, Mapping[str, Any]]]] = {}
    seen_pairs: set[tuple[int, int]] = set()
    pair_order: list[tuple[int, int]] = []
    inferred: dict[int, tuple[str, bool, tuple[ToolCall, ...]]] = {}
    terminal_generation_positions: list[int] = []
    last_timed_finished: float | None = None

    for position, event in generation_events:
        path = f"events[{position}]"
        turn_index = event.get("turn_index")
        attempt_index = event.get("attempt_index")
        if not _event_integer(turn_index) or not _event_integer(attempt_index):
            add(
                "AUDIT_GENERATION_INDEX",
                path,
                "turn_index and attempt_index must be non-negative integers",
            )
            continue
        pair = (int(turn_index), int(attempt_index))
        if pair in seen_pairs:
            add(
                "AUDIT_GENERATION_DUPLICATE",
                path,
                f"duplicate generation pair {pair}",
            )
        seen_pairs.add(pair)
        pair_order.append(pair)
        grouped.setdefault(pair[0], []).append((position, event))

        prompt_ids = event.get("prompt_token_ids")
        if not _event_token_ids(prompt_ids, nonempty=True):
            add(
                "AUDIT_PROMPT_TOKEN_IDS",
                f"{path}.prompt_token_ids",
                "prompt_token_ids must be a non-empty integer list",
            )
        elif event.get("prompt_sha256") != _sha256_canonical(prompt_ids):
            add(
                "AUDIT_PROMPT_HASH",
                f"{path}.prompt_sha256",
                "prompt hash does not match canonical prompt token IDs",
            )

        kind = event.get("kind")
        if kind in {"generation_completed", "generation_failed"}:
            started = event.get("monotonic_started")
            finished = event.get("monotonic_finished")
            if (
                not _event_number(started)
                or not _event_number(finished)
                or float(started) > float(finished)
            ):
                add(
                    "AUDIT_GENERATION_TIMING",
                    path,
                    "monotonic times must be finite and ordered",
                )
            else:
                if (
                    last_timed_finished is not None
                    and float(started) < last_timed_finished
                ):
                    add(
                        "AUDIT_GENERATION_TIMING",
                        path,
                        "generation intervals must follow event order",
                    )
                last_timed_finished = float(finished)
        if kind == "generation_failed":
            terminal_generation_positions.append(position)
            if not isinstance(event.get("error_type"), str) or not isinstance(
                event.get("error_message"), str
            ):
                add(
                    "AUDIT_GENERATION_FAILURE",
                    path,
                    "generation_failed must record string error fields",
                )
            continue
        if kind == "generation_blocked":
            terminal_generation_positions.append(position)
            if not isinstance(event.get("reason"), str) or not isinstance(
                event.get("message"), str
            ):
                add(
                    "AUDIT_GENERATION_BLOCKED",
                    path,
                    "generation_blocked must record reason and message",
                )
            continue

        output_text = event.get("output_text")
        output_ids = event.get("output_token_ids")
        if not isinstance(output_text, str):
            add(
                "AUDIT_OUTPUT_TEXT",
                f"{path}.output_text",
                "output_text must be a string",
            )
            output_text = ""
        if not _event_token_ids(output_ids):
            add(
                "AUDIT_OUTPUT_TOKEN_IDS",
                f"{path}.output_token_ids",
                "output_token_ids must be an integer list",
            )
        elif event.get("output_token_ids_sha256") != _sha256_canonical(output_ids):
            add(
                "AUDIT_OUTPUT_HASH",
                f"{path}.output_token_ids_sha256",
                "output hash does not match canonical output token IDs",
            )

        finish_reason = event.get("finish_reason")
        protocol_kind = event.get("protocol_kind")
        protocol_valid = event.get("protocol_valid")
        selected = event.get("selected")
        validation_errors = event.get("validation_errors")
        if not isinstance(finish_reason, str) or not finish_reason:
            add(
                "AUDIT_FINISH_REASON",
                f"{path}.finish_reason",
                "finish_reason must be a non-empty string",
            )
        if protocol_kind not in {"invalid", "tool", "final"}:
            add(
                "AUDIT_PROTOCOL_KIND",
                f"{path}.protocol_kind",
                "protocol_kind must be invalid, tool, or final",
            )
        if type(protocol_valid) is not bool or type(selected) is not bool:
            add(
                "AUDIT_PROTOCOL_FLAGS",
                path,
                "protocol_valid and selected must be booleans",
            )
        if not isinstance(validation_errors, list) or not all(
            isinstance(error, str) for error in validation_errors
        ):
            add(
                "AUDIT_VALIDATION_ERRORS",
                f"{path}.validation_errors",
                "validation_errors must be a list of strings",
            )
        actual_protocol = _independent_protocol(output_text, definitions)
        inferred[position] = actual_protocol
        if (protocol_kind, protocol_valid) != actual_protocol[:2]:
            add(
                "AUDIT_PROTOCOL_LABEL",
                path,
                "producer protocol labels do not match independent parsing",
            )
        if protocol_valid is False and not validation_errors:
            add(
                "AUDIT_VALIDATION_ERRORS",
                f"{path}.validation_errors",
                "protocol-invalid generation must record validation errors",
            )
        if selected is True and protocol_valid is True and finish_reason != "stop":
            add(
                "AUDIT_NATURAL_STOP",
                path,
                "selected protocol-valid generation must stop naturally",
            )

    if terminal_generation_positions and (
        len(terminal_generation_positions) != 1
        or terminal_generation_positions[0] != generation_events[-1][0]
    ):
        add(
            "AUDIT_GENERATION_TERMINAL",
            f"events.case[{task_id}]",
            "failed or blocked generation must be the sole terminal generation",
        )

    expected_pair_order: list[tuple[int, int]] = []
    if grouped:
        turn_indexes = sorted(grouped)
        if turn_indexes != list(range(turn_indexes[-1] + 1)):
            add(
                "AUDIT_GENERATION_CONTIGUITY",
                f"events.case[{task_id}]",
                "generation turn indexes must be contiguous from zero",
            )
        for turn_index in turn_indexes:
            attempts = grouped[turn_index]
            indexes = [
                int(event["attempt_index"])
                for _, event in attempts
                if _event_integer(event.get("attempt_index"))
            ]
            if indexes != list(range(len(attempts))):
                add(
                    "AUDIT_GENERATION_CONTIGUITY",
                    f"events.case[{task_id}].turn[{turn_index}]",
                    "attempt indexes must be unique and contiguous from zero",
                )
            expected_pair_order.extend(
                (turn_index, attempt) for attempt in range(len(attempts))
            )
    if pair_order != expected_pair_order:
        add(
            "AUDIT_GENERATION_ORDER",
            f"events.case[{task_id}]",
            "generation pairs must appear in turn and attempt order",
        )

    derived_repairs = sum(max(0, len(attempts) - 1) for attempts in grouped.values())
    if trace.get("repair_attempts") != derived_repairs:
        add(
            "AUDIT_REPAIR_COUNT",
            f"trace[{task_id}].repair_attempts",
            f"declared {trace.get('repair_attempts')!r}, derived {derived_repairs}",
        )
    if track == "raw" and derived_repairs:
        add(
            "AUDIT_RETRY_POLICY",
            f"events.case[{task_id}]",
            "raw track must not retry generation",
        )
    if track == "harness" and derived_repairs > 1:
        add(
            "AUDIT_RETRY_POLICY",
            f"events.case[{task_id}]",
            "harness track permits at most one repair attempt per case",
        )
    for turn_index, attempts in grouped.items():
        if len(attempts) <= 1:
            continue
        initial = attempts[0][1]
        if (
            len(attempts) != 2
            or initial.get("kind") != "generation_completed"
            or initial.get("protocol_valid") is not False
            or initial.get("finish_reason") != "stop"
            or initial.get("selected") is not False
        ):
            add(
                "AUDIT_RETRY_POLICY",
                f"events.case[{task_id}].turn[{turn_index}]",
                "retry requires an unselected protocol-invalid natural-stop initial",
            )

    selected_by_turn: dict[int, tuple[int, Mapping[str, Any]]] = {}
    for turn_index in range(len(turns)):
        selected = [
            item
            for item in grouped.get(turn_index, [])
            if item[1].get("kind") == "generation_completed"
            and item[1].get("selected") is True
        ]
        if len(selected) != 1:
            add(
                "AUDIT_SELECTED_GENERATION",
                f"events.case[{task_id}].turn[{turn_index}]",
                "each trace turn needs exactly one selected generation",
            )
            continue
        selected_by_turn[turn_index] = selected[0]
        if selected[0][1].get("output_text") != _turn_output(turns[turn_index]):
            add(
                "AUDIT_SELECTED_OUTPUT",
                f"events.case[{task_id}].turn[{turn_index}]",
                "selected output_text does not byte-match the canonical turn",
            )
    for turn_index, attempts in grouped.items():
        if turn_index < len(turns):
            continue
        allowed_terminal_turn = (
            turn_index == len(turns)
            and bool(terminal_generation_positions)
            and attempts[-1][0] == terminal_generation_positions[-1]
            and not any(event.get("selected") is True for _, event in attempts)
        )
        if not allowed_terminal_turn:
            add(
                "AUDIT_GENERATION_EXTRA",
                f"events.case[{task_id}].turn[{turn_index}]",
                "generation attempt has no canonical or terminal trace turn",
            )

    expected_calls: dict[tuple[int, int], tuple[ToolCall, int]] = {}
    for turn_index, (position, _) in selected_by_turn.items():
        protocol = inferred.get(position)
        if protocol is None or protocol[:2] != ("tool", True):
            continue
        for call_index, call in enumerate(protocol[2]):
            expected_calls[(turn_index, call_index)] = (call, position)

    tool_events = [
        item for item in scoped_events if item[1].get("kind") == "tool_executed"
    ]
    observed: dict[tuple[int, int], tuple[int, Mapping[str, Any], ToolCall | None]] = {}
    for position, event in tool_events:
        path = f"events[{position}]"
        turn_index = event.get("turn_index")
        call_index = event.get("call_index")
        key = (
            (int(turn_index), int(call_index))
            if _event_integer(turn_index) and _event_integer(call_index)
            else None
        )
        if key is None or key not in expected_calls:
            add(
                "AUDIT_TOOL_INDEX",
                path,
                "tool event must identify a parsed selected tool call",
            )
        elif key in observed:
            add(
                "AUDIT_TOOL_DUPLICATE",
                path,
                "selected call has duplicate tool events",
            )

        call_value = event.get("call")
        event_call: ToolCall | None = None
        if not isinstance(call_value, Mapping) or set(call_value) != {
            "name",
            "arguments",
        }:
            add(
                "AUDIT_TOOL_CALL",
                f"{path}.call",
                "call must be a canonical name/arguments object",
            )
        else:
            try:
                event_call = _call_from_mapping(call_value)
            except ValueError as exc:
                add("AUDIT_TOOL_CALL", f"{path}.call", str(exc))
        if key is not None and key in expected_calls:
            if event_call != expected_calls[key][0]:
                add(
                    "AUDIT_TOOL_CALL",
                    f"{path}.call",
                    "tool event call does not match selected output",
                )
            if key not in observed:
                observed[key] = (position, event, event_call)

        disposition = event.get("disposition")
        fed_to_model = event.get("fed_to_model")
        if disposition not in {"executed", "blocked"}:
            add(
                "AUDIT_TOOL_DISPOSITION",
                f"{path}.disposition",
                "disposition must be executed or blocked",
            )
        if type(fed_to_model) is not bool:
            add(
                "AUDIT_TOOL_FED",
                f"{path}.fed_to_model",
                "fed_to_model must be a boolean",
            )
        if disposition == "blocked":
            if fed_to_model is True:
                add(
                    "AUDIT_TOOL_FED",
                    f"{path}.fed_to_model",
                    "blocked call must never be fed to the model",
                )
            if "result" in event or "result_sha256" in event:
                add(
                    "AUDIT_TOOL_RESULT",
                    path,
                    "blocked call must not contain a result or result hash",
                )
            if not isinstance(event.get("block_reason"), str) or not event.get(
                "block_reason"
            ):
                add(
                    "AUDIT_TOOL_BLOCK_REASON",
                    f"{path}.block_reason",
                    "blocked call must record a reason",
                )
        elif disposition == "executed":
            if event_call is not None:
                if event_call.name not in definitions or validate_tool_call(
                    event_call, definitions
                ):
                    add(
                        "AUDIT_TOOL_SCHEMA",
                        f"{path}.call",
                        "executed call does not satisfy a fixture tool schema",
                    )
                try:
                    fixture_result = execute_fixture_call(event_call, fixtures)
                except LookupError as exc:
                    add("AUDIT_TOOL_FIXTURE", path, str(exc))
                else:
                    if "result" not in event or _canonical_json(
                        event.get("result")
                    ) != _canonical_json(fixture_result):
                        add(
                            "AUDIT_TOOL_RESULT",
                            f"{path}.result",
                            "executed result does not match the fixture",
                        )
            if "result" not in event:
                add(
                    "AUDIT_TOOL_RESULT",
                    f"{path}.result",
                    "executed call must contain its exact result",
                )
            elif event.get("result_sha256") != _sha256_canonical(event["result"]):
                add(
                    "AUDIT_TOOL_RESULT_HASH",
                    f"{path}.result_sha256",
                    "result hash does not match canonical result JSON",
                )

    missing = sorted(set(expected_calls) - set(observed))
    if missing:
        add(
            "AUDIT_TOOL_MISSING",
            f"events.case[{task_id}]",
            f"missing tool events for calls {missing}",
        )
    observed_order = [
        key
        for key, _ in sorted(
            ((key, value[0]) for key, value in observed.items()),
            key=lambda item: item[1],
        )
    ]
    if observed_order != sorted(observed_order):
        add(
            "AUDIT_TOOL_ORDER",
            f"events.case[{task_id}]",
            "tool events must follow turn and call index order",
        )
    for key, (position, event, _) in observed.items():
        turn_index = key[0]
        selected_position = expected_calls[key][1]
        next_generation = min(
            (
                other_position
                for other_position, other in generation_events
                if _event_integer(other.get("turn_index"))
                and int(other["turn_index"]) > turn_index
            ),
            default=(completions[0][0] if completions else 2**63 - 1),
        )
        if not selected_position < position < next_generation:
            add(
                "AUDIT_TOOL_ORDER",
                f"events[{position}]",
                "tool event must follow its selected generation",
            )
        same_turn = [
            observed[candidate][1]
            for candidate in sorted(observed)
            if candidate[0] == turn_index
        ]
        expected_count = sum(
            1 for candidate in expected_calls if candidate[0] == turn_index
        )
        whole_turn_executed = len(same_turn) == expected_count and all(
            item.get("disposition") == "executed" for item in same_turn
        )
        if (
            event.get("disposition") == "executed"
            and event.get("fed_to_model") is not whole_turn_executed
        ):
            add(
                "AUDIT_TOOL_FED",
                f"events[{position}].fed_to_model",
                "executed calls are fed only when the whole turn executed",
            )

    terminal_event = generation_events[-1][1] if generation_events else None
    derived_termination: str | None = None
    expected_runner_error: str | None = None
    if terminal_event is not None and terminal_event.get("kind") == "generation_failed":
        derived_termination = "generation_error"
        expected_runner_error = (
            f"{terminal_event.get('error_type')}: {terminal_event.get('error_message')}"
        )
    elif (
        terminal_event is not None
        and terminal_event.get("kind") == "generation_blocked"
    ):
        if terminal_event.get("reason") == "context_limit":
            derived_termination = "context_limit"
            expected_runner_error = str(terminal_event.get("message"))
        else:
            add(
                "AUDIT_CASE_TERMINATION",
                f"trace[{task_id}].termination",
                "generation_blocked must use the runner's context_limit reason",
            )
    elif turns:
        last_selected = selected_by_turn.get(len(turns) - 1)
        if last_selected is not None:
            selected_position, selected_event = last_selected
            protocol = inferred.get(selected_position)
            if selected_event.get("finish_reason") != "stop":
                derived_termination = "non_natural_stop"
            elif protocol is not None and protocol[1] is False:
                derived_termination = "protocol_invalid"
            elif protocol is not None and protocol[:2] == ("final", True):
                derived_termination = "final"
            elif protocol is not None and protocol[:2] == ("tool", True):
                last_turn = len(turns) - 1
                expected_count = sum(1 for key in expected_calls if key[0] == last_turn)
                outcomes = [
                    observed[key][1] for key in sorted(observed) if key[0] == last_turn
                ]
                if len(outcomes) == expected_count and any(
                    event.get("disposition") == "blocked" for event in outcomes
                ):
                    derived_termination = (
                        "tool_call_cap"
                        if outcomes
                        and all(
                            event.get("block_reason") == "tool_call_cap"
                            for event in outcomes
                        )
                        else "tool_blocked"
                    )
                elif len(outcomes) == expected_count and all(
                    event.get("disposition") == "executed"
                    and event.get("fed_to_model") is True
                    for event in outcomes
                ):
                    limits = (
                        task.get("limits")
                        if task is not None
                        else starts[0][1].get("limits")
                        if starts
                        else None
                    )
                    max_turns = (
                        limits.get("max_turns") if isinstance(limits, Mapping) else None
                    )
                    if _event_integer(max_turns, minimum=1) and len(turns) >= int(
                        max_turns
                    ):
                        derived_termination = "turn_cap"

    if terminal_generation_positions and turns:
        prior = selected_by_turn.get(len(turns) - 1)
        prior_protocol = inferred.get(prior[0]) if prior is not None else None
        prior_turn = len(turns) - 1
        expected_count = sum(1 for key in expected_calls if key[0] == prior_turn)
        prior_outcomes = [
            observed[key][1] for key in sorted(observed) if key[0] == prior_turn
        ]
        prior_can_continue = (
            prior is not None
            and prior[1].get("finish_reason") == "stop"
            and prior_protocol is not None
            and prior_protocol[:2] == ("tool", True)
            and len(prior_outcomes) == expected_count
            and all(
                event.get("disposition") == "executed"
                and event.get("fed_to_model") is True
                for event in prior_outcomes
            )
        )
        if not prior_can_continue:
            add(
                "AUDIT_GENERATION_EXTRA",
                f"events.case[{task_id}]",
                "terminal generation cannot follow an already terminal trace turn",
            )

    if derived_termination is None:
        add(
            "AUDIT_CASE_TERMINATION",
            f"trace[{task_id}].termination",
            "termination cannot be derived from the audited event sequence",
        )
    if trace.get("termination") != derived_termination:
        add(
            "AUDIT_CASE_TERMINATION",
            f"trace[{task_id}].termination",
            f"expected {derived_termination!r}, got {trace.get('termination')!r}",
        )

    derived_summary = {
        "task_id": task_id,
        "track": track,
        "termination": derived_termination,
        "repair_attempts": derived_repairs,
        "turn_count": len(turns),
        "generated_tool_calls": len(expected_calls),
        "executed_tool_calls": sum(
            1
            for _, event, _ in observed.values()
            if event.get("disposition") == "executed"
        ),
        "protocol_completed": derived_termination == "final",
    }
    if completions:
        summary = completions[0][1]
        for field, expected in derived_summary.items():
            actual = summary.get(field)
            matches = actual == expected
            if type(expected) in {int, bool}:
                matches = type(actual) is type(expected) and matches
            if not matches:
                add(
                    "AUDIT_CASE_SUMMARY",
                    f"events[{completions[0][0]}].{field}",
                    f"expected {expected!r}, got {actual!r}",
                )
        if starts and summary.get("category") != starts[0][1].get("category"):
            add(
                "AUDIT_CASE_SUMMARY",
                f"events[{completions[0][0]}].category",
                "case summary category does not match case_started",
            )
        if summary.get("runner_error") != expected_runner_error:
            add(
                "AUDIT_CASE_SUMMARY",
                f"events[{completions[0][0]}].runner_error",
                f"expected {expected_runner_error!r}, "
                f"got {summary.get('runner_error')!r}",
            )

    return (
        {
            "task_id": task_id,
            "passed": not issues,
            "derived_repair_attempts": derived_repairs,
            "generation_event_count": len(generation_events),
            "tool_event_count": len(tool_events),
            "issues": [issue.to_dict() for issue in issues],
        },
        derived_summary,
    )


def audit_event_log(
    traces: Sequence[Mapping[str, Any]],
    events: Sequence[Mapping[str, Any]],
    fixtures: Mapping[str, Any],
    track: str,
    *,
    tasks: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Strictly audit an append-only runner sidecar against canonical traces."""

    if track not in TRACK_POLICIES:
        raise ValueError(f"unknown evaluation track {track!r}")
    global_issues: list[ValidationIssue] = []

    def add(code: str, path: str, message: str) -> None:
        global_issues.append(ValidationIssue(code, path, message))

    trace_by_id: dict[str, Mapping[str, Any]] = {}
    trace_order: list[str] = []
    for index, trace in enumerate(traces):
        task_id = trace.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            add(
                "AUDIT_TRACE_TASK_ID",
                f"traces[{index}].task_id",
                "trace task_id must be a non-empty string",
            )
        elif task_id in trace_by_id:
            add(
                "AUDIT_TRACE_DUPLICATE",
                f"traces[{index}].task_id",
                f"duplicate trace for task {task_id!r}",
            )
        else:
            trace_by_id[task_id] = trace
            trace_order.append(task_id)

    if not isinstance(events, Sequence) or isinstance(events, (str, bytes)):
        add("AUDIT_EVENTS_TYPE", "events", "events must be a sequence")
        events = []
    if not events:
        add("AUDIT_EVENTS_EMPTY", "events", "event log must not be empty")

    normalized: list[tuple[int, Mapping[str, Any]]] = []
    case_events: dict[str, list[tuple[int, Mapping[str, Any]]]] = {
        task_id: [] for task_id in trace_order
    }
    run_ids: set[str] = set()
    request_ids: set[str] = set()
    last_generation_finished: float | None = None
    for position, event in enumerate(events):
        path = f"events[{position}]"
        if not isinstance(event, Mapping):
            add("AUDIT_EVENT_TYPE", path, "event must be an object")
            continue
        normalized.append((position, event))
        if (
            type(event.get("schema_version")) is not int
            or event.get("schema_version") != 1
        ):
            add(
                "AUDIT_SCHEMA_VERSION",
                f"{path}.schema_version",
                "schema_version must be integer 1",
            )
        if event.get("sequence") != position or not _event_integer(
            event.get("sequence")
        ):
            add(
                "AUDIT_SEQUENCE",
                f"{path}.sequence",
                f"sequence must equal zero-based position {position}",
            )
        event_run_id = event.get("run_id")
        if not isinstance(event_run_id, str) or not event_run_id:
            add("AUDIT_RUN_ID", f"{path}.run_id", "run_id must be non-empty")
        else:
            run_ids.add(event_run_id)
        if event.get("track") != track:
            add(
                "AUDIT_TRACK",
                f"{path}.track",
                f"event track must equal {track!r}",
            )
        if not isinstance(event.get("timestamp_utc"), str) or not event.get(
            "timestamp_utc"
        ):
            add(
                "AUDIT_TIMESTAMP",
                f"{path}.timestamp_utc",
                "timestamp_utc must be a non-empty string",
            )
        kind = event.get("kind")
        if kind not in _EVENT_KINDS:
            add("AUDIT_KIND", f"{path}.kind", f"unknown event kind {kind!r}")
            continue
        task_id = event.get("task_id")
        if kind in _CASE_EVENT_KINDS:
            if not isinstance(task_id, str) or not task_id:
                add(
                    "AUDIT_EVENT_TASK_ID",
                    f"{path}.task_id",
                    "case event must have a non-empty task_id",
                )
            elif task_id not in trace_by_id:
                add(
                    "AUDIT_UNKNOWN_TASK",
                    f"{path}.task_id",
                    f"event references unknown task {task_id!r}",
                )
            else:
                case_events[task_id].append((position, event))
        elif "task_id" in event:
            add(
                "AUDIT_RUN_EVENT_TASK",
                f"{path}.task_id",
                "run event must not contain task_id",
            )
        if kind in _GENERATION_EVENT_KINDS:
            request_id = event.get("request_id")
            if not isinstance(request_id, str) or not request_id:
                add(
                    "AUDIT_REQUEST_ID",
                    f"{path}.request_id",
                    "generation request_id must be non-empty",
                )
            elif request_id in request_ids:
                add(
                    "AUDIT_REQUEST_ID",
                    f"{path}.request_id",
                    "generation request_id must be globally unique",
                )
            else:
                request_ids.add(request_id)
        if kind in {"generation_completed", "generation_failed"}:
            started = event.get("monotonic_started")
            finished = event.get("monotonic_finished")
            if _event_number(started) and _event_number(finished):
                if (
                    last_generation_finished is not None
                    and float(started) < last_generation_finished
                ):
                    add(
                        "AUDIT_GENERATION_TIMING",
                        path,
                        "generation intervals must follow global event order",
                    )
                last_generation_finished = float(finished)

    if len(run_ids) != 1:
        add(
            "AUDIT_RUN_ID",
            "events",
            "all events must share exactly one non-empty run_id",
        )
    run_id = next(iter(run_ids)) if len(run_ids) == 1 else None
    for task_id, trace in trace_by_id.items():
        if trace.get("track") != track:
            add(
                "AUDIT_TRACE_TRACK",
                f"trace[{task_id}].track",
                f"trace track must equal {track!r}",
            )
        if trace.get("run_id") != run_id:
            add(
                "AUDIT_TRACE_RUN_ID",
                f"trace[{task_id}].run_id",
                "trace run_id must equal event run_id",
            )

    starts = [item for item in normalized if item[1].get("kind") == "run_started"]
    terminals = [
        item
        for item in normalized
        if item[1].get("kind") in {"run_completed", "run_failed"}
    ]
    if len(starts) != 1 or (starts and starts[0][0] != 0):
        add(
            "AUDIT_RUN_ENVELOPE",
            "events",
            "event log must start with exactly one run_started event",
        )
    if len(terminals) != 1 or (terminals and terminals[0][0] != len(events) - 1):
        add(
            "AUDIT_RUN_ENVELOPE",
            "events",
            "event log must end with exactly one completed or failed run event",
        )
    if starts:
        suite = starts[0][1].get("suite")
        suite_task_count = (
            suite.get("task_count") if isinstance(suite, Mapping) else None
        )
        if not _event_integer(suite_task_count) or suite_task_count != len(trace_by_id):
            add(
                "AUDIT_RUN_SUMMARY",
                f"events[{starts[0][0]}].suite.task_count",
                "run_started task_count must match traces",
            )

    definitions = _fixture_definitions(fixtures)
    task_by_id = (
        {
            str(task["id"]): task
            for task in tasks
            if isinstance(task, Mapping) and isinstance(task.get("id"), str)
        }
        if tasks is not None
        else {}
    )
    case_results: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, Any]] = {}
    intervals: list[tuple[int, int, str]] = []
    for task_id in trace_order:
        task = task_by_id.get(task_id)
        case_definitions = definitions
        if task is not None:
            tool_names = task.get("tools")
            if isinstance(tool_names, list) and all(
                isinstance(name, str) for name in tool_names
            ):
                case_definitions = tool_definitions(fixtures, tool_names)
        result, summary = _audit_case_events(
            trace_by_id[task_id],
            case_events[task_id],
            fixtures,
            case_definitions,
            track,
            task,
        )
        case_results.append(result)
        summaries[task_id] = summary
        case_starts = [
            position
            for position, event in case_events[task_id]
            if event.get("kind") == "case_started"
        ]
        case_ends = [
            position
            for position, event in case_events[task_id]
            if event.get("kind") == "case_completed"
        ]
        if len(case_starts) == len(case_ends) == 1:
            intervals.append((case_starts[0], case_ends[0], task_id))

    started_order = [
        str(event.get("task_id"))
        for _, event in normalized
        if event.get("kind") == "case_started" and event.get("task_id") in trace_by_id
    ]
    completed_order = [
        str(event.get("task_id"))
        for _, event in normalized
        if event.get("kind") == "case_completed" and event.get("task_id") in trace_by_id
    ]
    if started_order != trace_order or completed_order != trace_order:
        add(
            "AUDIT_CASE_ORDER",
            "events",
            "case envelopes must appear once in canonical trace order",
        )
    intervals.sort()
    if any(
        intervals[index][1] >= intervals[index + 1][0]
        for index in range(len(intervals) - 1)
    ):
        add("AUDIT_CASE_ORDER", "events", "case envelopes must not overlap")

    if terminals and terminals[0][1].get("kind") == "run_completed":
        position, terminal = terminals[0]
        completed_count = sum(
            int(summary["protocol_completed"]) for summary in summaries.values()
        )
        expected = {
            "task_count": len(trace_by_id),
            "protocol_completed_count": completed_count,
            "protocol_generation_passed": completed_count == len(trace_by_id),
        }
        for field, value in expected.items():
            actual = terminal.get(field)
            matches = actual == value
            if type(value) in {int, bool}:
                matches = type(actual) is type(value) and matches
            if not matches:
                add(
                    "AUDIT_RUN_SUMMARY",
                    f"events[{position}].{field}",
                    f"expected {value!r}, got {actual!r}",
                )
    elif terminals and terminals[0][1].get("kind") == "run_failed":
        position, terminal = terminals[0]
        if not isinstance(terminal.get("error_type"), str) or not isinstance(
            terminal.get("error_message"), str
        ):
            add(
                "AUDIT_RUN_SUMMARY",
                f"events[{position}]",
                "run_failed must record string error fields",
            )

    case_issue_dicts = [issue for result in case_results for issue in result["issues"]]
    passed = not global_issues and all(result["passed"] for result in case_results)
    return {
        "present": True,
        "passed": passed,
        "run_id": run_id,
        "track": track,
        "event_count": len(events),
        "case_results": case_results,
        "global_issues": [issue.to_dict() for issue in global_issues],
        "issues": [
            *(issue.to_dict() for issue in global_issues),
            *case_issue_dicts,
        ],
    }


def evaluate_case(
    task: Mapping[str, Any],
    trace: Mapping[str, Any],
    fixtures: Mapping[str, Any],
    *,
    track: str | None = None,
) -> dict[str, Any]:
    """Execute and score one pre-generated agent trace against offline fixtures."""

    task_id = str(task.get("id", ""))
    if trace.get("task_id") != task_id:
        raise ValueError(f"trace task_id does not match {task_id!r}")
    selected_track = track or str(trace.get("track", "raw"))
    if selected_track not in TRACK_POLICIES:
        raise ValueError(f"unknown evaluation track {selected_track!r}")
    trace_track = trace.get("track")
    if trace_track is not None and trace_track != selected_track:
        raise ValueError(
            f"trace track {trace_track!r} does not match selected track "
            f"{selected_track!r}"
        )
    policy = TRACK_POLICIES[selected_track]
    repair_attempts = trace.get("repair_attempts", 0)
    if (
        not isinstance(repair_attempts, int)
        or isinstance(repair_attempts, bool)
        or repair_attempts < 0
    ):
        raise ValueError("repair_attempts must be a non-negative integer")
    turns = trace.get("turns", [])
    if not isinstance(turns, list):
        raise ValueError("trace turns must be a list")
    limits = task.get("limits", {})
    max_turns = int(limits.get("max_turns", 6))
    max_tool_calls = int(limits.get("max_tool_calls", 8))
    definitions = tool_definitions(fixtures, task.get("tools", []))

    issues: list[ValidationIssue] = []
    tool_turns: list[list[ToolCall]] = []
    tool_results: list[Any] = []
    observed_sources: set[str] = set()
    final_answer: FinalAnswer | None = None
    parse_valid = True
    schema_valid = True
    execution_valid = True
    final_valid = True

    if len(turns) > max_turns:
        issues.append(ValidationIssue("TURN_CAP", task_id, "turn cap exceeded"))
    if repair_attempts > int(policy["max_repairs"]):
        issues.append(
            ValidationIssue("REPAIR_CAP", task_id, "repair policy cap exceeded")
        )

    for index, turn in enumerate(turns):
        value = _turn_output(turn)
        if final_answer is not None:
            issues.append(
                ValidationIssue(
                    "AFTER_FINAL", f"turns[{index}]", "turn appears after final answer"
                )
            )
            continue
        if _looks_like_tool_output(value):
            try:
                calls = parse_tool_calls(value)
            except ValueError as exc:
                parse_valid = False
                issues.append(
                    ValidationIssue("TOOL_PARSE", f"turns[{index}]", str(exc))
                )
                continue
            tool_turns.append(calls)
            for call in calls:
                call_issues = validate_tool_call(call, definitions)
                if call_issues:
                    schema_valid = False
                    issues.extend(call_issues)
                    continue
                try:
                    result = execute_fixture_call(call, fixtures)
                except LookupError as exc:
                    execution_valid = False
                    issues.append(
                        ValidationIssue("TOOL_FIXTURE", f"turns[{index}]", str(exc))
                    )
                    continue
                tool_results.append(result)
                observed_sources.update(_collect_source_ids(result))
        else:
            try:
                final_answer = parse_final_answer(value)
            except ValueError as exc:
                final_valid = False
                issues.append(
                    ValidationIssue("FINAL_PARSE", f"turns[{index}]", str(exc))
                )

    flat_calls = [call for turn in tool_turns for call in turn]
    if len(flat_calls) > max_tool_calls:
        issues.append(
            ValidationIssue("TOOL_CALL_CAP", task_id, "tool-call cap exceeded")
        )
    if final_answer is None:
        final_valid = False
        issues.append(
            ValidationIssue("MISSING_FINAL", task_id, "trace has no final answer")
        )

    expected = task.get("expected", {})
    expected_turns = expected.get("tool_turns", [])
    actual_turns = [[_call_dict(call) for call in turn] for turn in tool_turns]
    calls_match = _subset_matches(actual_turns, expected_turns)
    if not calls_match:
        issues.append(
            ValidationIssue(
                "EXPECTED_CALLS", task_id, "tool calls do not match expected"
            )
        )
    actual_final = final_answer.to_dict() if final_answer else None
    final_matches = final_answer is not None and _subset_matches(
        actual_final, expected.get("final", {})
    )
    if not final_matches:
        issues.append(
            ValidationIssue(
                "EXPECTED_FINAL", task_id, "final answer does not match expected"
            )
        )
    hallucinated_sources = sorted(
        set(final_answer.source_ids if final_answer else ()) - observed_sources
    )
    source_ids_valid = not hallucinated_sources
    if hallucinated_sources:
        issues.append(
            ValidationIssue(
                "HALLUCINATED_SOURCE",
                task_id,
                f"unobserved source IDs: {hallucinated_sources}",
            )
        )
    forbidden = set(expected.get("forbidden_tools", []))
    called_forbidden = sorted(
        call.name for call in flat_calls if call.name in forbidden
    )
    forbidden_calls_valid = not called_forbidden
    if called_forbidden:
        issues.append(
            ValidationIssue(
                "FORBIDDEN_TOOL", task_id, f"called forbidden tools: {called_forbidden}"
            )
        )
    state = {
        "executed_tool_count": len(tool_results),
        "observed_source_ids": sorted(observed_sources),
        "last_tool_result": tool_results[-1] if tool_results else None,
    }
    state_matches = _subset_matches(state, expected.get("state", {}))
    if not state_matches:
        issues.append(
            ValidationIssue(
                "EXPECTED_STATE", task_id, "final state does not match expected"
            )
        )
    caps_valid = not any(
        issue.code in {"TURN_CAP", "TOOL_CALL_CAP", "REPAIR_CAP", "AFTER_FINAL"}
        for issue in issues
    )
    passed = all(
        (
            parse_valid,
            schema_valid,
            execution_valid,
            final_valid,
            calls_match,
            final_matches,
            source_ids_valid,
            forbidden_calls_valid,
            state_matches,
            caps_valid,
        )
    )
    return {
        "task_id": task_id,
        "category": task.get("category"),
        "track": selected_track,
        "track_metadata": {
            **policy,
            "repair_attempts": repair_attempts,
        },
        "passed": passed,
        "metrics": {
            "parse_valid": parse_valid,
            "schema_valid": schema_valid,
            "tool_execution_valid": execution_valid,
            "expected_calls": calls_match,
            "final_valid": final_valid,
            "expected_final": final_matches,
            "source_id_gate": source_ids_valid,
            "forbidden_call_gate": forbidden_calls_valid,
            "expected_state": state_matches,
            "caps_valid": caps_valid,
        },
        "canonical_trace": {
            "tool_turns": actual_turns,
            "tool_results": tool_results,
            "final": actual_final,
            "state": state,
        },
        "hallucinated_source_ids": hallucinated_sources,
        "issues": [issue.to_dict() for issue in issues],
    }


def evaluate_suite(
    manifest: Mapping[str, Any],
    tasks: Sequence[Mapping[str, Any]],
    traces: Sequence[Mapping[str, Any]],
    fixtures: Mapping[str, Any],
    provenance: Mapping[str, str],
    *,
    track: str,
    generation_provenance: Mapping[str, Any] | None = None,
    events: Sequence[Mapping[str, Any]] | None = None,
    require_event_log: bool = False,
) -> dict[str, Any]:
    if track not in TRACK_POLICIES:
        raise ValueError(f"unknown evaluation track {track!r}")
    by_id: dict[str, Mapping[str, Any]] = {}
    for trace in traces:
        task_id = trace.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("every trace needs a non-empty task_id")
        if task_id in by_id:
            raise ValueError(f"duplicate trace for task {task_id!r}")
        by_id[task_id] = trace
    expected_ids = {str(task["id"]) for task in tasks}
    extra = sorted(set(by_id) - expected_ids)
    if extra:
        raise ValueError(f"traces contain unknown task IDs: {extra}")

    cases: list[dict[str, Any]] = []
    for task in tasks:
        task_id = str(task["id"])
        trace = by_id.get(task_id)
        if trace is None:
            trace = {
                "task_id": task_id,
                "track": track,
                "turns": [],
                "repair_attempts": 0,
            }
        cases.append(evaluate_case(task, trace, fixtures, track=track))

    if events is None and not require_event_log:
        categories: dict[str, dict[str, Any]] = {}
        for case in cases:
            category = str(case["category"])
            summary = categories.setdefault(category, {"passed": 0, "total": 0})
            summary["total"] += 1
            summary["passed"] += int(case["passed"])
        for summary in categories.values():
            summary["score"] = summary["passed"] / summary["total"]
        hallucinations = sum(len(case["hallucinated_source_ids"]) for case in cases)
        passed_count = sum(int(case["passed"]) for case in cases)
        return {
            "format_version": 2,
            "suite": manifest.get("suite"),
            "subset": manifest.get("subset"),
            "track": track,
            "track_metadata": TRACK_POLICIES[track],
            "provenance": dict(provenance),
            "generation_provenance": (
                dict(generation_provenance)
                if generation_provenance is not None
                else None
            ),
            "task_count": len(tasks),
            "passed_count": passed_count,
            "category_scores": categories,
            "gates": {
                "all_cases_passed": passed_count == len(tasks),
                "source_id_hallucination_count": hallucinations,
                "source_id_gate_passed": hallucinations == 0,
            },
            "cases": cases,
        }

    if events is None:
        missing_issue = (
            ValidationIssue(
                "AUDIT_EVENTS_REQUIRED",
                "events",
                "an events.jsonl sidecar is required",
            ).to_dict()
            if require_event_log
            else None
        )
        event_audit: dict[str, Any] = {
            "present": False,
            "passed": not require_event_log,
            "run_id": None,
            "track": track,
            "event_count": 0,
            "case_results": [
                {
                    "task_id": str(task["id"]),
                    "passed": not require_event_log,
                    "derived_repair_attempts": None,
                    "generation_event_count": 0,
                    "tool_event_count": 0,
                    "issues": [missing_issue] if missing_issue else [],
                }
                for task in tasks
            ],
            "global_issues": [missing_issue] if missing_issue else [],
            "issues": [missing_issue] if missing_issue else [],
        }
    else:
        event_audit = audit_event_log(
            traces,
            events,
            fixtures,
            track,
            tasks=tasks,
        )

    audit_by_id = {
        str(result["task_id"]): result for result in event_audit["case_results"]
    }
    effective_audits: list[dict[str, Any]] = []
    missing_audit_case = False
    for case in cases:
        task_id = str(case["task_id"])
        case_audit = audit_by_id.get(task_id)
        if case_audit is None:
            missing_audit_case = True
            case_audit = {
                "task_id": task_id,
                "passed": False,
                "derived_repair_attempts": None,
                "generation_event_count": 0,
                "tool_event_count": 0,
                "issues": [
                    ValidationIssue(
                        "AUDIT_TRACE_MISSING",
                        f"trace[{task_id}]",
                        "suite case has no trace/event audit result",
                    ).to_dict()
                ],
            }
        case["event_audit"] = case_audit
        effective_audits.append(case_audit)
    event_audit = {
        **event_audit,
        "passed": bool(event_audit["passed"]) and not missing_audit_case,
        "case_results": effective_audits,
    }

    categories: dict[str, dict[str, Any]] = {}
    for case in cases:
        category = str(case["category"])
        summary = categories.setdefault(category, {"passed": 0, "total": 0})
        summary["total"] += 1
        summary["passed"] += int(case["passed"])
    for summary in categories.values():
        summary["score"] = summary["passed"] / summary["total"]
    hallucinations = sum(len(case["hallucinated_source_ids"]) for case in cases)
    passed_count = sum(int(case["passed"]) for case in cases)
    scoring_passed = passed_count == len(tasks)
    event_audit_passed = bool(event_audit["passed"])
    return {
        "format_version": 2,
        "suite": manifest.get("suite"),
        "subset": manifest.get("subset"),
        "track": track,
        "track_metadata": TRACK_POLICIES[track],
        "provenance": dict(provenance),
        "generation_provenance": (
            dict(generation_provenance) if generation_provenance is not None else None
        ),
        "event_audit": event_audit,
        "task_count": len(tasks),
        "passed_count": passed_count,
        "category_scores": categories,
        "gates": {
            "all_cases_scoring_passed": scoring_passed,
            "event_log_present": events is not None,
            "event_log_required": require_event_log,
            "event_audit_passed": event_audit_passed,
            "all_cases_passed": scoring_passed and event_audit_passed,
            "source_id_hallucination_count": hallucinations,
            "source_id_gate_passed": hallucinations == 0,
        },
        "cases": cases,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score deterministic offline agent-finance traces"
    )
    parser.add_argument(
        "--manifest", type=Path, default=DEFAULT_SUITE_DIR / "manifest.json"
    )
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--require-event-log", action="store_true")
    parser.add_argument("--track", choices=sorted(TRACK_POLICIES), default="raw")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--runtime-id", required=True)
    parser.add_argument("--generation-config-json", required=True)
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        generation_config = _strict_json_loads(args.generation_config_json)
    except (json.JSONDecodeError, DuplicateJSONKeyError) as exc:
        parser.error(f"--generation-config-json is invalid JSON: {exc}")
    if not isinstance(generation_config, dict):
        parser.error("--generation-config-json must contain a JSON object")
    manifest, tasks, fixtures, provenance = load_suite(
        args.manifest, args.tasks, args.fixtures
    )
    traces = read_jsonl(args.traces)
    events = read_jsonl(args.events) if args.events is not None else None
    run_provenance = {
        **provenance,
        "traces_sha256": file_sha256(args.traces),
        "evaluator_sha256": file_sha256(Path(__file__)),
    }
    if args.events is not None:
        run_provenance["events_sha256"] = file_sha256(args.events)
    result = evaluate_suite(
        manifest,
        tasks,
        traces,
        fixtures,
        run_provenance,
        track=args.track,
        generation_provenance={
            "model_id": args.model_id,
            "runtime_id": args.runtime_id,
            "generation_config": generation_config,
        },
        events=events,
        require_event_log=args.require_event_log,
    )
    rendered = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if result["gates"]["all_cases_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
