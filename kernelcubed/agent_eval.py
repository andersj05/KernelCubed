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
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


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
            dict(generation_provenance) if generation_provenance is not None else None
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
    run_provenance = {
        **provenance,
        "traces_sha256": file_sha256(args.traces),
        "evaluator_sha256": file_sha256(Path(__file__)),
    }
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
    )
    rendered = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if result["gates"]["all_cases_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
