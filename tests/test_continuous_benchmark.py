from __future__ import annotations

import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import patch

from decodebench.continuous_benchmark import (
    BenchmarkConfig,
    _gpu_metadata,
    build_parser,
    build_prompt_variants,
    config_from_args,
    output_hash,
    run_benchmark_async,
    validate_config,
    verify_repeat_consistency,
)
from decodebench.vllm_runtime import (
    VLLMGenerationResult,
    VLLMStreamChunk,
)


class FakeTokenizer:
    labels: ClassVar[dict[str, int]] = {
        "Alpha": 11,
        "Bravo": 12,
        "Charlie": 13,
        "Delta": 14,
        "Echo": 15,
        "Foxtrot": 16,
        "Golf": 17,
        "Hotel": 18,
    }

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        first = text.split()[0]
        return [self.labels[first], 101, 102, 103, 104]


class FakeContinuousRuntime:
    def __init__(
        self,
        *,
        mismatch_when_concurrent: bool = False,
        recovery_fails: bool = False,
        stall_short_after_first: bool = False,
        delay_seconds: float = 0.002,
    ) -> None:
        self.sessions: set[str] = set()
        self.mismatch_when_concurrent = mismatch_when_concurrent
        self.recovery_fails = recovery_fails
        self.stall_short_after_first = stall_short_after_first
        self.delay_seconds = delay_seconds
        self.active = 0
        self.max_active = 0
        self.cancelled_requests = 0
        self.closed = False
        self.counter = 0
        self.engine = SimpleNamespace()
        self.engine_args = SimpleNamespace(
            model="fake-model",
            dtype="bfloat16",
            language_model_only=True,
            max_model_len=64,
            max_num_seqs=2,
            max_num_batched_tokens=8,
            gpu_memory_utilization=0.5,
            enable_prefix_caching=False,
            enforce_eager=True,
            mamba_ssm_cache_dtype="float32",
            scheduling_policy="fcfs",
        )

    def create_session(self, session_id: str) -> str:
        if session_id in self.sessions:
            raise ValueError("duplicate session")
        self.sessions.add(session_id)
        return session_id

    async def stream_generate(
        self,
        session_id,
        prompt_ids,
        *,
        max_new_tokens,
        sampling,
    ):
        del sampling
        if self.recovery_fails and max_new_tokens == 2 and self.cancelled_requests:
            raise RuntimeError("recovery failed")
        self.counter += 1
        request_id = f"{session_id}:{self.counter}"
        started = time.perf_counter()
        first_at = None
        output_ids: list[int] = []
        overlapped = False
        finished = False
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            for index in range(max_new_tokens):
                delay = self.delay_seconds
                if (
                    self.stall_short_after_first
                    and session_id == "benchmark-1"
                    and max_new_tokens == 2
                    and index == 1
                ):
                    delay *= 10
                await asyncio.sleep(delay)
                overlapped = overlapped or self.active > 1
                token = int(prompt_ids[0]) * 100 + index
                if self.mismatch_when_concurrent and overlapped:
                    token += 50_000
                output_ids.append(token)
                now = time.perf_counter()
                if first_at is None:
                    first_at = now
                is_final = index + 1 == max_new_tokens
                result = None
                if is_final:
                    finished = True
                    result = VLLMGenerationResult(
                        request_id=request_id,
                        session_id=session_id,
                        output_ids=tuple(output_ids),
                        output_text="",
                        prompt_tokens=len(prompt_ids),
                        cached_prompt_tokens=0,
                        finish_reason="length",
                        queue_wait_seconds=0.0001,
                        engine_queue_wait_seconds=0.0002,
                        time_to_first_token_seconds=first_at - started,
                        generation_seconds=now - started,
                        total_seconds=now - started + 0.0001,
                    )
                yield VLLMStreamChunk(
                    request_id=request_id,
                    session_id=session_id,
                    delta_ids=(token,),
                    delta_text="",
                    generated_tokens=len(output_ids),
                    finished=is_final,
                    finish_reason="length" if is_final else None,
                    result=result,
                )
        finally:
            self.active -= 1
            if not finished:
                self.cancelled_requests += 1

    async def generate(self, *args, **kwargs) -> VLLMGenerationResult:
        result = None
        async for chunk in self.stream_generate(*args, **kwargs):
            if chunk.result is not None:
                result = chunk.result
        if result is None:
            raise RuntimeError("missing result")
        return result

    async def close(self) -> None:
        self.closed = True


def make_config(root: Path, **overrides) -> BenchmarkConfig:
    values = {
        "model": root,
        "output": root / "result.json",
        "prompt_tokens": 4,
        "output_tokens": 3,
        "concurrencies": (1, 2),
        "warmups": 0,
        "repeats": 2,
        "max_context": 64,
        "max_num_seqs": 2,
        "max_num_batched_tokens": 8,
        "gpu_memory_utilization": 0.5,
        "eager": True,
        "seed": 7,
        "admission_long_output_tokens": 6,
        "admission_short_output_tokens": 2,
        "cancellation_output_tokens": 6,
        "recovery_output_tokens": 2,
        "probe_timeout_seconds": 1.0,
        "cancellation_timeout_seconds": 0.5,
    }
    values.update(overrides)
    return BenchmarkConfig(**values)


class ContinuousBenchmarkHelperTests(unittest.TestCase):
    def test_gpu_metadata_keeps_memory_when_power_limit_is_unavailable(self) -> None:
        fake_cuda = SimpleNamespace(
            is_available=lambda: True,
            get_device_properties=lambda index: SimpleNamespace(
                name="Fake GPU", major=8, minor=9, total_memory=8_000
            ),
        )
        query = SimpleNamespace(stdout="GPU-test, 999.1, [N/A], 1130, 6819, 8188\n")
        with (
            patch.dict("sys.modules", {"torch": SimpleNamespace(cuda=fake_cuda)}),
            patch(
                "decodebench.continuous_benchmark.subprocess.run", return_value=query
            ),
        ):
            metadata = _gpu_metadata()

        self.assertIsNone(metadata["power_limit_watts"])
        self.assertEqual(metadata["used_memory_bytes_at_engine_ready"], 1130 * 2**20)
        self.assertEqual(metadata["free_memory_bytes_at_engine_ready"], 6819 * 2**20)

    def test_prompt_variants_are_separately_tokenized_exact_and_distinct(self) -> None:
        texts, prompts = build_prompt_variants(
            FakeTokenizer(), prompt_tokens=9, count=4
        )
        self.assertEqual(len(texts), 4)
        self.assertEqual([len(prompt) for prompt in prompts], [9, 9, 9, 9])
        self.assertEqual(len(set(prompts)), 4)
        self.assertEqual([prompt[0] for prompt in prompts], [11, 12, 13, 14])

    def test_repeat_consistency_reports_first_bad_repeat(self) -> None:
        consistent = verify_repeat_consistency([[(1, 2), (3, 4)], [(1, 2), (3, 4)]])
        self.assertTrue(consistent["matches"])
        self.assertEqual(
            consistent["reference_output_sha256"],
            [output_hash((1, 2)), output_hash((3, 4))],
        )

        mismatch = verify_repeat_consistency([[(1, 2), (3, 4)], [(1, 9), (3, 4)]])
        self.assertFalse(mismatch["matches"])
        self.assertEqual(mismatch["mismatched_repeats"][0]["repeat"], 1)

    def test_parser_and_validation_cover_engine_and_probe_controls(self) -> None:
        args = build_parser().parse_args(
            [
                "--output",
                "result.json",
                "--concurrencies",
                "1,2",
                "--compiled",
                "--seed",
                "9",
            ]
        )
        config = config_from_args(args)
        self.assertEqual(config.concurrencies, (1, 2))
        self.assertFalse(config.eager)
        self.assertEqual(config.seed, 9)
        self.assertEqual(config.gpu_memory_utilization, 0.50)
        self.assertEqual(config.admission_long_output_tokens, 64)

        invalid = BenchmarkConfig(
            model=Path("model"),
            output=None,
            max_num_seqs=2,
            concurrencies=(1, 4),
        )
        with self.assertRaisesRegex(ValueError, "max_num_seqs"):
            validate_config(invalid)


class ContinuousBenchmarkAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_full_fake_run_passes_all_acceptance_gates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text("{}\n", encoding="utf-8")
            runtime = FakeContinuousRuntime()
            result = await run_benchmark_async(
                make_config(root),
                tokenizer=FakeTokenizer(),
                runtime_factory=lambda config: runtime,
            )

            self.assertTrue(result["acceptance_passed"])
            self.assertTrue(all(result["gates"].values()))
            self.assertEqual(
                [row["concurrency"] for row in result["concurrency_runs"]],
                [1, 2],
            )
            self.assertGreaterEqual(runtime.max_active, 2)
            self.assertGreaterEqual(runtime.cancelled_requests, 1)
            self.assertTrue(runtime.closed)
            self.assertTrue(
                result["continuous_admission_probe"][
                    "short_first_token_before_long_finished"
                ]
            )
            self.assertTrue(result["cancellation_probe"]["recovery_succeeded"])
            self.assertEqual(result["workload"]["exact_prompt_lengths"], [4, 4])
            first_request = result["concurrency_runs"][0]["samples"][0]["solo"][
                "requests"
            ][0]
            self.assertGreater(first_request["mean_tpot_seconds"], 0)
            self.assertAlmostEqual(
                first_request["adapter_plus_engine_queue_wait_seconds"],
                0.0003,
            )
            tpot_summary = result["concurrency_runs"][0]["samples"][0]["solo"][
                "summary"
            ]["mean_tpot_seconds"]
            self.assertIn("p50", tpot_summary)
            self.assertIn("p95", tpot_summary)
            aggregate_summary = result["concurrency_runs"][0]["summary"][
                "solo_request_metrics"
            ]
            self.assertEqual(aggregate_summary["request_count"], 2)
            self.assertIn("p95", aggregate_summary["mean_tpot_seconds"])

            artifact = json.loads((root / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(artifact["schema_version"], 1)
            self.assertTrue(artifact["acceptance_passed"])
            self.assertIn(
                "decodebench/continuous_benchmark.py", artifact["source_sha256"]
            )

    async def test_concurrent_token_mismatch_fails_parity_gate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = FakeContinuousRuntime(mismatch_when_concurrent=True)
            result = await run_benchmark_async(
                make_config(root, concurrencies=(2,), repeats=1),
                tokenizer=FakeTokenizer(),
                runtime_factory=lambda config: runtime,
            )

            self.assertFalse(result["acceptance_passed"])
            self.assertFalse(result["gates"]["concurrent_vs_solo_parity"])
            row = result["concurrency_runs"][0]
            self.assertFalse(row["concurrent_vs_solo_parity_passed"])
            self.assertTrue(
                row["samples"][0]["concurrent_vs_solo_parity"]["mismatches"]
            )

    async def test_admission_uses_first_token_not_completion_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = FakeContinuousRuntime(stall_short_after_first=True)
            result = await run_benchmark_async(
                make_config(root, concurrencies=(1,), repeats=1),
                tokenizer=FakeTokenizer(),
                runtime_factory=lambda config: runtime,
            )

            probe = result["continuous_admission_probe"]
            self.assertTrue(probe["passed"])
            self.assertTrue(probe["short_first_token_before_long_finished"])
            self.assertFalse(probe["short_finished_before_long"])
            self.assertTrue(result["gates"]["continuous_admission"])

    async def test_failed_recovery_fails_cancellation_gate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = FakeContinuousRuntime(recovery_fails=True)
            result = await run_benchmark_async(
                make_config(root, concurrencies=(1,), repeats=1),
                tokenizer=FakeTokenizer(),
                runtime_factory=lambda config: runtime,
            )

            self.assertFalse(result["acceptance_passed"])
            self.assertFalse(result["gates"]["cancellation_and_recovery"])
            self.assertIn("recovery failed", result["cancellation_probe"]["error"])


if __name__ == "__main__":
    unittest.main()
