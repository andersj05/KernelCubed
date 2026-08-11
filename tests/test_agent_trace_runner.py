"""Tests for the auditable financial-agent trace runner."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from collections import deque
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import kernelcubed.agent_trace_runner as runner
from kernelcubed.agent_trace_runner import (
    AppendOnlyEventWriter,
    TraceRunConfig,
    build_parser,
    load_generation_suite,
    run_trace_generation_async,
    token_ids_sha256,
)
from kernelcubed.vllm_runtime import VLLMGenerationResult

READ_TOOL = {
    "type": "function",
    "function": {
        "name": "read_document",
        "description": "Read a pinned offline document.",
        "parameters": {
            "type": "object",
            "properties": {"doc_id": {"type": "string"}},
            "required": ["doc_id"],
            "additionalProperties": False,
        },
    },
}
SNAPSHOT_TOOL = {
    "type": "function",
    "function": {
        "name": "get_market_snapshot",
        "description": "Read a pinned market snapshot.",
        "parameters": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string"},
                "as_of_date": {"type": "string"},
            },
            "required": ["ticker", "as_of_date"],
            "additionalProperties": False,
        },
    },
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _final(answer: object = "done") -> str:
    return json.dumps(
        {
            "status": "ok",
            "answer": answer,
            "unit": None,
            "period": None,
            "source_ids": [],
        },
        separators=(",", ":"),
    )


def _tool_xml(name: str, **arguments: object) -> str:
    parameters = "".join(
        f"<parameter={key}>\n"
        f"{json.dumps(value, separators=(',', ':')) if isinstance(value, (dict, list)) else value}\n"
        f"</parameter>\n"
        for key, value in arguments.items()
    )
    return f"<tool_call>\n<function={name}>\n{parameters}</function>\n</tool_call>"


def _write_suite(
    tmp_path: Path,
    cases: list[dict],
    *,
    tools: list[dict] | None = None,
    tool_results: list[dict] | None = None,
    expected_sentinel: str = "EXPECTED-ANSWER-MUST-NOT-LEAK",
) -> tuple[Path, Path]:
    suite = tmp_path / "suite"
    suite.mkdir()
    generation_cases = suite / "generation-cases.jsonl"
    generation_cases.write_text(
        "".join(json.dumps(case, separators=(",", ":")) + "\n" for case in cases),
        encoding="utf-8",
    )
    fixtures = suite / "fixtures.json"
    fixtures.write_text(
        json.dumps(
            {
                "format_version": 1,
                "network_required": False,
                "system_policy": "Use only pinned read-only fixture tools.",
                "tools": tools or [READ_TOOL],
                "tool_results": tool_results or [],
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    # This scorer-only file is intentionally not named by the generation loader.
    (suite / "tasks.jsonl").write_text(
        json.dumps({"id": cases[0]["id"], "expected": expected_sentinel}) + "\n",
        encoding="utf-8",
    )
    manifest = suite / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "format_version": 1,
                "suite": "test-finance",
                "subset": "unit",
                "network_required": False,
                "task_count": len(cases),
                "tasks_file": "tasks.jsonl",
                "generation_cases_file": generation_cases.name,
                "fixtures_file": fixtures.name,
                "generation_cases_sha256": _sha256(generation_cases),
                "fixtures_sha256": _sha256(fixtures),
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"qwen3_5"}\n', encoding="utf-8")
    (model / "chat_template.jinja").write_text("test-template\n", encoding="utf-8")
    return manifest, model


class FakeTokenizer:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append(
            {
                "messages": copy.deepcopy(messages),
                "tools": copy.deepcopy(kwargs["tools"]),
                "tokenize": kwargs["tokenize"],
                "add_generation_prompt": kwargs["add_generation_prompt"],
                "enable_thinking": kwargs["enable_thinking"],
            }
        )
        return [101, len(self.calls), len(messages), len(kwargs["tools"])]


class FakeRuntime:
    def __init__(self, outputs: list[object]) -> None:
        self.outputs = deque(outputs)
        self.requests: list[dict] = []
        self.sessions: set[str] = set()
        self.closed = False
        self.engine = SimpleNamespace()
        self.engine_args = SimpleNamespace(
            model="fake",
            dtype="bfloat16",
            language_model_only=True,
            max_model_len=4096,
            max_num_seqs=1,
            max_num_batched_tokens=2048,
            gpu_memory_utilization=0.5,
            enable_prefix_caching=False,
            enable_chunked_prefill=True,
            enforce_eager=False,
            mamba_ssm_cache_dtype="float32",
            mamba_cache_mode="none",
            scheduling_policy="fcfs",
        )

    def create_session(self, session_id: str) -> str:
        assert session_id not in self.sessions
        self.sessions.add(session_id)
        return session_id

    def delete_session(self, session_id: str) -> None:
        self.sessions.remove(session_id)

    async def generate(
        self,
        session_id,
        prompt_ids,
        *,
        max_new_tokens,
        sampling,
        request_id,
    ):
        self.requests.append(
            {
                "session_id": session_id,
                "prompt_ids": tuple(prompt_ids),
                "max_new_tokens": max_new_tokens,
                "sampling": sampling,
                "request_id": request_id,
            }
        )
        item = self.outputs.popleft()
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, tuple):
            output_text, finish_reason = item
        else:
            output_text, finish_reason = item, "stop"
        index = len(self.requests)
        output_ids = (700 + index, 800 + index)
        return VLLMGenerationResult(
            request_id=request_id,
            session_id=session_id,
            output_ids=output_ids,
            output_text=output_text,
            prompt_tokens=len(prompt_ids),
            cached_prompt_tokens=0,
            finish_reason=finish_reason,
            queue_wait_seconds=0.01,
            engine_queue_wait_seconds=0.02,
            time_to_first_token_seconds=0.03,
            generation_seconds=0.04,
            total_seconds=0.05,
        )

    async def close(self) -> None:
        self.closed = True


@pytest.fixture(autouse=True)
def stable_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "_gpu_metadata", lambda: {"name": "fake-gpu"})
    monkeypatch.setattr(
        runner,
        "_git_metadata",
        lambda root: {"commit": "a" * 40, "dirty": False},
    )
    monkeypatch.setattr(runner, "_package_version", lambda name: f"{name}-test")


def _case(
    task_id: str = "case",
    *,
    tools: list[str] | None = None,
    max_turns: int = 2,
    max_tool_calls: int = 1,
) -> dict:
    return {
        "id": task_id,
        "category": "unit",
        "prompt": f"Run {task_id}.",
        "tools": tools or ["read_document"],
        "limits": {
            "max_turns": max_turns,
            "max_tool_calls": max_tool_calls,
        },
    }


def _config(
    tmp_path: Path,
    manifest: Path,
    model: Path,
    *,
    track: str,
    name: str = "out",
    max_context: int = 4096,
) -> TraceRunConfig:
    return TraceRunConfig(
        model=model,
        output_dir=tmp_path / name,
        track=track,
        manifest=manifest,
        max_context=max_context,
        max_new_tokens=32,
        run_id=f"run-{name}",
    )


def _run(
    config: TraceRunConfig,
    tokenizer: FakeTokenizer,
    runtime: FakeRuntime,
) -> dict:
    return asyncio.run(
        run_trace_generation_async(
            config,
            tokenizer=tokenizer,
            runtime_factory=lambda ignored: runtime,
        )
    )


def _jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def test_generation_loader_rejects_oracle_fields(tmp_path: Path) -> None:
    case = _case()
    case["expected"] = {"final": "SECRET"}
    manifest, _ = _write_suite(tmp_path, [case])
    with pytest.raises(ValueError, match="must contain exactly"):
        load_generation_suite(manifest)


def test_raw_tool_loop_is_exact_offline_and_oracle_free(tmp_path: Path) -> None:
    call = _tool_xml("read_document", doc_id="DOC-1")
    result = {"doc_id": "DOC-1", "source_id": "SRC-1", "value": 125.0}
    final = _final(125.0)
    manifest, model = _write_suite(
        tmp_path,
        [_case()],
        tool_results=[
            {
                "name": "read_document",
                "arguments": {"doc_id": "DOC-1"},
                "result": result,
            }
        ],
    )
    tokenizer = FakeTokenizer()
    runtime = FakeRuntime([call, final])
    config = _config(tmp_path, manifest, model, track="raw")
    run = _run(config, tokenizer, runtime)

    assert run["protocol_generation_passed"] is True
    assert runtime.closed is True
    assert runtime.sessions == set()
    assert len(runtime.requests) == 2
    assert all(request["sampling"].temperature == 0.0 for request in runtime.requests)
    assert all(request["sampling"].seed == 0 for request in runtime.requests)
    assert all(request["sampling"].ignore_eos is False for request in runtime.requests)

    traces = _jsonl(config.output_dir / "traces.jsonl")
    assert traces == [
        {
            "repair_attempts": 0,
            "run_id": "run-out",
            "task_id": "case",
            "termination": "final",
            "track": "raw",
            "turns": [{"output": call}, {"output": final}],
        }
    ]
    events = _jsonl(config.output_dir / "events.jsonl")
    assert [event["sequence"] for event in events] == list(range(len(events)))
    generations = [event for event in events if event["kind"] == "generation_completed"]
    assert [event["output_text"] for event in generations] == [call, final]
    assert all(event["selected"] for event in generations)
    assert all(event["finish_reason"] == "stop" for event in generations)
    for event in generations:
        assert event["prompt_sha256"] == token_ids_sha256(event["prompt_token_ids"])
        assert event["output_token_ids_sha256"] == token_ids_sha256(
            event["output_token_ids"]
        )
    tool_event = next(event for event in events if event["kind"] == "tool_executed")
    assert tool_event["call"] == {
        "name": "read_document",
        "arguments": {"doc_id": "DOC-1"},
    }
    assert tool_event["disposition"] == "executed"
    assert tool_event["fed_to_model"] is True
    assert tool_event["result"] == result
    assert (
        tool_event["result_sha256"]
        == hashlib.sha256(
            json.dumps(
                result,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode()
        ).hexdigest()
    )

    followup_messages = tokenizer.calls[1]["messages"]
    assert followup_messages[2]["content"] == ""
    assert followup_messages[2]["tool_calls"][0]["function"] == {
        "name": "read_document",
        "arguments": {"doc_id": "DOC-1"},
    }
    assert isinstance(followup_messages[3]["content"], str)
    assert json.loads(followup_messages[3]["content"]) == result
    artifacts = (
        (config.output_dir / "events.jsonl").read_text()
        + (config.output_dir / "traces.jsonl").read_text()
        + (config.output_dir / "run.json").read_text()
        + json.dumps(tokenizer.calls)
    )
    assert "EXPECTED-ANSWER-MUST-NOT-LEAK" not in artifacts
    assert run["provenance"]["git"]["dirty"] is False
    assert run["artifacts"]["events"]["sha256"] == _sha256(
        config.output_dir / "events.jsonl"
    )


def test_raw_malformed_output_is_selected_without_retry(tmp_path: Path) -> None:
    manifest, model = _write_suite(tmp_path, [_case(max_turns=1)])
    tokenizer = FakeTokenizer()
    runtime = FakeRuntime(["not-json"])
    config = _config(tmp_path, manifest, model, track="raw")
    run = _run(config, tokenizer, runtime)

    assert run["protocol_generation_passed"] is False
    assert len(runtime.requests) == 1
    trace = _jsonl(config.output_dir / "traces.jsonl")[0]
    assert trace["repair_attempts"] == 0
    assert trace["turns"] == [{"output": "not-json"}]
    assert trace["termination"] == "protocol_invalid"
    generation = next(
        event
        for event in _jsonl(config.output_dir / "events.jsonl")
        if event["kind"] == "generation_completed"
    )
    assert generation["selected"] is True
    assert generation["protocol_valid"] is False
    assert generation["attempt_index"] == 0


def test_harness_retries_one_protocol_failure_and_audits_both(
    tmp_path: Path,
) -> None:
    corrected = _final("corrected")
    manifest, model = _write_suite(tmp_path, [_case(max_turns=1)])
    tokenizer = FakeTokenizer()
    runtime = FakeRuntime(["bad response", corrected])
    config = _config(tmp_path, manifest, model, track="harness")
    run = _run(config, tokenizer, runtime)

    assert run["protocol_generation_passed"] is True
    assert len(runtime.requests) == 2
    trace = _jsonl(config.output_dir / "traces.jsonl")[0]
    assert trace["repair_attempts"] == 1
    assert trace["turns"] == [{"output": corrected}]
    generations = [
        event
        for event in _jsonl(config.output_dir / "events.jsonl")
        if event["kind"] == "generation_completed"
    ]
    assert [(event["attempt_index"], event["selected"]) for event in generations] == [
        (0, False),
        (1, True),
    ]
    repair_messages = tokenizer.calls[1]["messages"]
    assert repair_messages[-2] == {
        "role": "assistant",
        "content": "bad response",
    }
    assert repair_messages[-1]["role"] == "user"
    assert "Validation errors:" in repair_messages[-1]["content"]
    assert "corrected" not in repair_messages[-1]["content"]


def test_harness_does_not_repair_valid_semantics_or_fixture_miss(
    tmp_path: Path,
) -> None:
    missing = _tool_xml("read_document", doc_id="NOT-PINNED")
    manifest, model = _write_suite(tmp_path, [_case()])
    tokenizer = FakeTokenizer()
    runtime = FakeRuntime([missing])
    config = _config(tmp_path, manifest, model, track="harness")
    run = _run(config, tokenizer, runtime)

    assert run["protocol_generation_passed"] is False
    assert len(runtime.requests) == 1
    trace = _jsonl(config.output_dir / "traces.jsonl")[0]
    assert trace["repair_attempts"] == 0
    assert trace["termination"] == "tool_blocked"
    tool_event = next(
        event
        for event in _jsonl(config.output_dir / "events.jsonl")
        if event["kind"] == "tool_executed"
    )
    assert tool_event["disposition"] == "blocked"
    assert tool_event["fed_to_model"] is False
    assert "result" not in tool_event


def test_harness_length_finish_is_hard_failure_not_repair(
    tmp_path: Path,
) -> None:
    manifest, model = _write_suite(tmp_path, [_case(max_turns=1)])
    tokenizer = FakeTokenizer()
    runtime = FakeRuntime([(_final(), "length")])
    config = _config(tmp_path, manifest, model, track="harness")
    run = _run(config, tokenizer, runtime)

    assert run["protocol_generation_passed"] is False
    assert len(runtime.requests) == 1
    trace = _jsonl(config.output_dir / "traces.jsonl")[0]
    assert trace["termination"] == "non_natural_stop"
    generation = next(
        event
        for event in _jsonl(config.output_dir / "events.jsonl")
        if event["kind"] == "generation_completed"
    )
    assert generation["protocol_valid"] is True
    assert generation["selected"] is True
    assert generation["validation_errors"] == ["NON_NATURAL_STOP:finish_reason=length"]


def test_parallel_call_cap_blocks_every_call_in_emitted_order(
    tmp_path: Path,
) -> None:
    first = _tool_xml(
        "get_market_snapshot",
        ticker="AST",
        as_of_date="2026-08-08",
    )
    second = _tool_xml(
        "get_market_snapshot",
        ticker="BRL",
        as_of_date="2026-08-08",
    )
    parallel = f"{first}\n{second}"
    manifest, model = _write_suite(
        tmp_path,
        [_case(tools=["get_market_snapshot"], max_tool_calls=1)],
        tools=[SNAPSHOT_TOOL],
    )
    tokenizer = FakeTokenizer()
    runtime = FakeRuntime([parallel])
    config = _config(tmp_path, manifest, model, track="raw")
    _run(config, tokenizer, runtime)

    tool_events = [
        event
        for event in _jsonl(config.output_dir / "events.jsonl")
        if event["kind"] == "tool_executed"
    ]
    assert [event["call_index"] for event in tool_events] == [0, 1]
    assert [event["call"]["arguments"]["ticker"] for event in tool_events] == [
        "AST",
        "BRL",
    ]
    assert all(event["disposition"] == "blocked" for event in tool_events)
    assert all(event["fed_to_model"] is False for event in tool_events)


def test_oversized_fixture_result_is_blocked_before_prompt_feedback(
    tmp_path: Path,
) -> None:
    call = _tool_xml("read_document", doc_id="DOC-LARGE")
    result = {"blob": "x" * 128}
    manifest, model = _write_suite(
        tmp_path,
        [_case()],
        tool_results=[
            {
                "name": "read_document",
                "arguments": {"doc_id": "DOC-LARGE"},
                "result": result,
            }
        ],
    )
    tokenizer = FakeTokenizer()
    runtime = FakeRuntime([call])
    config = replace(
        _config(tmp_path, manifest, model, track="raw"),
        max_tool_result_bytes=32,
    )
    run = _run(config, tokenizer, runtime)

    assert run["protocol_generation_passed"] is False
    assert len(tokenizer.calls) == 1
    trace = _jsonl(config.output_dir / "traces.jsonl")[0]
    assert trace["termination"] == "tool_blocked"
    tool_event = next(
        event
        for event in _jsonl(config.output_dir / "events.jsonl")
        if event["kind"] == "tool_executed"
    )
    assert tool_event["disposition"] == "blocked"
    assert tool_event["fed_to_model"] is False
    assert tool_event["block_reason"].startswith("tool_result_too_large:")
    assert "result" not in tool_event


def test_generation_error_is_durable_and_existing_output_is_refused(
    tmp_path: Path,
) -> None:
    manifest, model = _write_suite(tmp_path, [_case(max_turns=1)])
    tokenizer = FakeTokenizer()
    runtime = FakeRuntime([RuntimeError("engine failed")])
    config = _config(tmp_path, manifest, model, track="raw")
    run = _run(config, tokenizer, runtime)

    assert run["protocol_generation_passed"] is False
    assert runtime.closed is True
    events = _jsonl(config.output_dir / "events.jsonl")
    assert "generation_failed" in [event["kind"] for event in events]
    assert events[-1]["kind"] == "run_completed"
    trace = _jsonl(config.output_dir / "traces.jsonl")[0]
    assert trace["turns"] == []
    assert trace["termination"] == "generation_error"

    with pytest.raises(FileExistsError):
        _run(config, FakeTokenizer(), FakeRuntime([_final()]))


def test_startup_failure_preserves_partial_terminal_event_log(
    tmp_path: Path,
) -> None:
    manifest, model = _write_suite(tmp_path, [_case()])
    config = _config(tmp_path, manifest, model, track="raw")

    def fail_factory(ignored):
        raise RuntimeError("startup failed")

    with pytest.raises(RuntimeError, match="startup failed"):
        asyncio.run(
            run_trace_generation_async(
                config,
                tokenizer=FakeTokenizer(),
                runtime_factory=fail_factory,
            )
        )
    events = _jsonl(config.output_dir / "events.jsonl")
    assert [event["kind"] for event in events] == ["run_started", "run_failed"]
    assert events[-1]["error_type"] == "RuntimeError"
    assert (config.output_dir / "traces.jsonl").read_text() == ""
    assert not (config.output_dir / "run.json").exists()


def test_close_failure_records_run_failed_without_run_completed(tmp_path: Path) -> None:
    class CloseFailureRuntime(FakeRuntime):
        async def close(self) -> None:
            self.closed = True
            raise RuntimeError("close failed")

    manifest, model = _write_suite(tmp_path, [_case(max_turns=1)])
    config = _config(tmp_path, manifest, model, track="raw")
    runtime = CloseFailureRuntime([_final()])

    with pytest.raises(RuntimeError, match="close failed"):
        _run(config, FakeTokenizer(), runtime)

    events = _jsonl(config.output_dir / "events.jsonl")
    kinds = [event["kind"] for event in events]
    assert kinds[-1] == "run_failed"
    assert "run_completed" not in kinds
    assert events[-1]["error_type"] == "RuntimeError"
    assert events[-1]["error_message"] == "close failed"
    assert runtime.closed is True
    assert not (config.output_dir / "run.json").exists()


def test_event_writer_is_exclusive_and_fsyncs_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    writer = AppendOnlyEventWriter(path, "run")
    writer.append("one", value=1)
    writer.append("two", value=2)
    writer.close()
    assert [event["sequence"] for event in _jsonl(path)] == [0, 1]
    with pytest.raises(FileExistsError):
        AppendOnlyEventWriter(path, "other")


def test_cli_defaults_are_natural_stop_compiled_profile(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        ["--track", "raw", "--output-dir", str(tmp_path / "out")]
    )
    assert args.max_context == 4096
    assert args.max_new_tokens == 512
    assert args.max_tool_result_bytes == 32768
    assert args.max_num_seqs == 1
    assert args.max_num_batched_tokens == 2048
    assert args.gpu_memory_utilization == 0.50
    assert args.eager is False
    assert args.seed == 0
    assert args.enable_thinking is False
