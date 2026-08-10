from __future__ import annotations

import asyncio
import unittest
from dataclasses import dataclass
from typing import Any

from kernelcubed.vllm_runtime import (
    VLLMDependencies,
    VLLMRuntime,
    VLLMSampling,
)


class FakeSamplingParams:
    def __init__(self, **kwargs: Any) -> None:
        self.options = kwargs


@dataclass
class FakeCompletion:
    token_ids: tuple[int, ...]
    text: str
    finish_reason: str | None = None
    index: int = 0


@dataclass
class FakeRequestOutput:
    outputs: list[FakeCompletion]
    finished: bool
    num_cached_tokens: int | None = None
    metrics: Any | None = None


@dataclass
class FakeMetrics:
    queued_ts: float
    scheduled_ts: float


class FakeEngine:
    def __init__(self, *, block: bool = False) -> None:
        self.block = block
        self.release = asyncio.Event()
        self.started = asyncio.Event()
        self.abort_calls: list[str] = []
        self.aborted: set[str] = set()
        self.generate_calls: list[tuple[dict[str, Any], Any, str]] = []
        self.active = 0
        self.max_active = 0
        self.shutdown_calls = 0

    async def generate(self, prompt, sampling_params, request_id):
        self.generate_calls.append((prompt, sampling_params, request_id))
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.started.set()
        try:
            if self.block:
                await self.release.wait()
            else:
                await asyncio.sleep(0.01)
            if request_id in self.aborted:
                return
            yield FakeRequestOutput(
                outputs=[FakeCompletion((90,), "a")],
                finished=False,
                num_cached_tokens=2,
            )
            await asyncio.sleep(0)
            yield FakeRequestOutput(
                outputs=[FakeCompletion((91,), "b", "length")],
                finished=True,
                num_cached_tokens=2,
                metrics=FakeMetrics(queued_ts=10.0, scheduled_ts=10.25),
            )
        finally:
            self.active -= 1

    async def abort(self, request_id: str) -> None:
        self.abort_calls.append(request_id)
        self.aborted.add(request_id)
        self.release.set()

    def shutdown(self) -> None:
        self.shutdown_calls += 1


class FakeEngineArgs:
    def __init__(self, **kwargs: Any) -> None:
        self.options = kwargs


class FakeAsyncLLM:
    engine = FakeEngine()
    received_args: FakeEngineArgs | None = None

    @classmethod
    def from_engine_args(cls, engine_args: FakeEngineArgs) -> FakeEngine:
        cls.received_args = engine_args
        return cls.engine


def make_runtime(
    engine: FakeEngine,
    *,
    max_context: int = 32,
    max_sessions: int = 4,
    max_pending_requests: int = 32,
    owns_engine: bool = False,
) -> VLLMRuntime:
    counter = iter(str(index) for index in range(100))
    return VLLMRuntime(
        engine,
        max_context=max_context,
        max_sessions=max_sessions,
        max_pending_requests=max_pending_requests,
        sampling_params_factory=FakeSamplingParams,
        delta_output_kind="delta",
        owns_engine=owns_engine,
        request_id_factory=lambda: next(counter),
    )


class VLLMRuntimeConstructionTests(unittest.TestCase):
    def test_from_model_builds_low_memory_text_engine(self) -> None:
        dependencies = VLLMDependencies(
            engine_args_type=FakeEngineArgs,
            async_llm_type=FakeAsyncLLM,
            sampling_params_type=FakeSamplingParams,
            delta_output_kind="delta",
        )
        runtime = VLLMRuntime.from_model(
            "/models/qwen",
            max_context=8192,
            max_sessions=6,
            max_num_seqs=3,
            max_num_batched_tokens=4096,
            gpu_memory_utilization=0.8,
            cudagraph_capture_size=4,
            dependencies=dependencies,
        )

        self.assertIs(runtime.engine, FakeAsyncLLM.engine)
        options = FakeAsyncLLM.received_args.options
        self.assertEqual(options["model"], "/models/qwen")
        self.assertEqual(options["dtype"], "bfloat16")
        self.assertTrue(options["language_model_only"])
        self.assertEqual(options["max_model_len"], 8192)
        self.assertEqual(options["max_num_seqs"], 3)
        self.assertEqual(runtime.max_sessions, 6)
        self.assertEqual(runtime.max_num_seqs, 3)
        self.assertEqual(options["max_num_batched_tokens"], 4096)
        self.assertEqual(options["gpu_memory_utilization"], 0.8)
        self.assertFalse(options["enable_prefix_caching"])
        self.assertTrue(options["enable_chunked_prefill"])
        self.assertEqual(options["scheduling_policy"], "fcfs")
        self.assertEqual(options["cudagraph_capture_sizes"], [1, 2, 4])
        self.assertEqual(options["max_cudagraph_capture_size"], 4)
        self.assertNotIn("mamba_cache_dtype", options)
        self.assertEqual(options["mamba_ssm_cache_dtype"], "float32")
        self.assertEqual(options["mamba_cache_mode"], "none")
        self.assertFalse(options["enforce_eager"])
        self.assertFalse(options["disable_log_stats"])

    def test_from_model_uses_bounded_8gb_defaults(self) -> None:
        dependencies = VLLMDependencies(
            engine_args_type=FakeEngineArgs,
            async_llm_type=FakeAsyncLLM,
            sampling_params_type=FakeSamplingParams,
            delta_output_kind="delta",
        )
        runtime = VLLMRuntime.from_model(
            "/models/qwen",
            max_context=8192,
            dependencies=dependencies,
        )

        options = FakeAsyncLLM.received_args.options
        self.assertEqual(options["max_num_batched_tokens"], 2048)
        self.assertEqual(options["max_num_seqs"], 4)
        self.assertEqual(options["gpu_memory_utilization"], 0.50)
        self.assertEqual(runtime.max_pending_requests, 32)

    def test_sampling_validation_rejects_invalid_controls(self) -> None:
        with self.assertRaisesRegex(ValueError, "temperature"):
            VLLMSampling(temperature=-0.1)
        with self.assertRaisesRegex(ValueError, "top_p"):
            VLLMSampling(top_p=0.0)
        with self.assertRaisesRegex(ValueError, "stop_token_ids"):
            VLLMSampling(stop_token_ids=(1, "bad"))  # type: ignore[arg-type]


class VLLMRuntimeAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_streams_normalized_deltas_and_final_metadata(self) -> None:
        engine = FakeEngine()
        runtime = make_runtime(engine)
        runtime.create_session("agent")
        sampling = VLLMSampling(temperature=0.7, top_p=0.9, seed=7)

        chunks = [
            chunk
            async for chunk in runtime.stream_generate(
                "agent", [1, 2, 3], max_new_tokens=2, sampling=sampling
            )
        ]

        self.assertEqual([chunk.delta_ids for chunk in chunks], [(90,), (91,)])
        self.assertEqual([chunk.delta_text for chunk in chunks], ["a", "b"])
        self.assertFalse(chunks[0].finished)
        result = chunks[-1].result
        self.assertIsNotNone(result)
        self.assertEqual(result.output_ids, (90, 91))
        self.assertEqual(result.output_text, "ab")
        self.assertEqual(result.prompt_tokens, 3)
        self.assertEqual(result.cached_prompt_tokens, 2)
        self.assertTrue(result.cache_hit)
        self.assertAlmostEqual(result.cache_hit_ratio, 2 / 3)
        self.assertEqual(result.finish_reason, "length")
        self.assertIsNotNone(result.time_to_first_token_seconds)
        self.assertGreaterEqual(result.total_seconds, result.generation_seconds)
        self.assertEqual(result.engine_queue_wait_seconds, 0.25)

        prompt, params, request_id = engine.generate_calls[0]
        self.assertEqual(prompt, {"prompt_token_ids": [1, 2, 3]})
        self.assertEqual(request_id, chunks[0].request_id)
        self.assertEqual(params.options["n"], 1)
        self.assertEqual(params.options["max_tokens"], 2)
        self.assertEqual(params.options["temperature"], 0.7)
        self.assertEqual(params.options["top_p"], 0.9)
        self.assertEqual(params.options["seed"], 7)
        self.assertEqual(params.options["output_kind"], "delta")
        self.assertEqual(runtime.session_status("agent").pending_requests, 0)

    async def test_different_sessions_overlap_but_same_session_serializes(self) -> None:
        engine = FakeEngine()
        runtime = make_runtime(engine)
        runtime.create_session("a")
        runtime.create_session("b")

        await asyncio.gather(
            runtime.generate("a", [1], max_new_tokens=2),
            runtime.generate("b", [2], max_new_tokens=2),
        )
        self.assertEqual(engine.max_active, 2)

        engine.max_active = 0
        await asyncio.gather(
            runtime.generate("a", [3], max_new_tokens=2),
            runtime.generate("a", [4], max_new_tokens=2),
        )
        self.assertEqual(engine.max_active, 1)
        self.assertEqual(runtime.session_status("a").completed_requests, 3)

    async def test_stopping_after_terminal_chunk_does_not_retain_session(self) -> None:
        engine = FakeEngine()
        runtime = make_runtime(engine)
        runtime.create_session("agent")
        stream = runtime.stream_generate("agent", [1], max_new_tokens=2)

        async for chunk in stream:
            if chunk.finished:
                break

        status = runtime.session_status("agent")
        self.assertEqual(status.pending_requests, 0)
        self.assertEqual(status.completed_requests, 1)
        self.assertEqual(engine.abort_calls, [])
        follow_up = await runtime.generate("agent", [2], max_new_tokens=2)
        self.assertEqual(follow_up.output_ids, (90, 91))
        await stream.aclose()

    async def test_cancellation_aborts_engine_and_clears_pending(self) -> None:
        engine = FakeEngine(block=True)
        runtime = make_runtime(engine)
        runtime.create_session("agent")
        task = asyncio.create_task(runtime.generate("agent", [1, 2], max_new_tokens=2))
        await engine.started.wait()

        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

        self.assertEqual(len(engine.abort_calls), 1)
        self.assertEqual(engine.abort_calls[0], engine.generate_calls[0][2])
        self.assertEqual(runtime.session_status("agent").pending_requests, 0)

    async def test_repeated_cancellation_during_abort_clears_pending(self) -> None:
        class SlowAbortEngine(FakeEngine):
            def __init__(self) -> None:
                super().__init__(block=True)
                self.abort_started = asyncio.Event()
                self.abort_release = asyncio.Event()
                self.abort_finished = asyncio.Event()

            async def abort(self, request_id: str) -> None:
                self.abort_calls.append(request_id)
                self.abort_started.set()
                await self.abort_release.wait()
                self.aborted.add(request_id)
                self.release.set()
                self.abort_finished.set()

        engine = SlowAbortEngine()
        runtime = make_runtime(engine)
        runtime.create_session("agent")
        task = asyncio.create_task(
            runtime.generate("agent", [1], max_new_tokens=2, request_id="slow")
        )
        await engine.started.wait()

        task.cancel()
        await engine.abort_started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

        status = runtime.session_status("agent")
        self.assertEqual(status.pending_requests, 0)
        self.assertEqual(status.active_request_ids, ())
        self.assertEqual(runtime.queue_depth, 0)

        engine.abort_release.set()
        await asyncio.wait_for(engine.abort_finished.wait(), timeout=1.0)

    async def test_public_cancel_is_idempotent_and_unknown_is_false(self) -> None:
        engine = FakeEngine(block=True)
        runtime = make_runtime(engine)
        runtime.create_session("agent")
        request_id = "agent:known"
        task = asyncio.create_task(
            runtime.generate("agent", [1, 2], max_new_tokens=2, request_id=request_id)
        )
        await engine.started.wait()

        self.assertTrue(await runtime.cancel(request_id))
        self.assertFalse(await runtime.cancel(request_id))
        self.assertFalse(await runtime.cancel("unknown"))
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(engine.abort_calls, [request_id])
        self.assertEqual(runtime.session_status("agent").pending_requests, 0)

    async def test_queued_request_can_be_canceled_by_caller_supplied_id(self) -> None:
        engine = FakeEngine(block=True)
        runtime = make_runtime(engine)
        runtime.create_session("agent")
        first = asyncio.create_task(
            runtime.generate("agent", [1], max_new_tokens=2, request_id="first")
        )
        await engine.started.wait()
        second = asyncio.create_task(
            runtime.generate("agent", [2], max_new_tokens=2, request_id="second")
        )
        await asyncio.sleep(0)

        self.assertTrue(await runtime.cancel("second"))
        engine.release.set()
        await first
        with self.assertRaises(asyncio.CancelledError):
            await second

        self.assertEqual([call[2] for call in engine.generate_calls], ["first"])
        self.assertEqual(engine.abort_calls, [])
        self.assertEqual(runtime.queue_depth, 0)

    async def test_public_cancel_propagates_abort_failure_and_allows_completion(
        self,
    ) -> None:
        class FailingAbortEngine(FakeEngine):
            async def abort(self, request_id: str) -> None:
                self.abort_calls.append(request_id)
                raise RuntimeError("abort failed")

        engine = FailingAbortEngine(block=True)
        runtime = make_runtime(engine)
        runtime.create_session("agent")
        task = asyncio.create_task(
            runtime.generate("agent", [1], max_new_tokens=2, request_id="known")
        )
        await engine.started.wait()

        with self.assertRaisesRegex(RuntimeError, "abort failed"):
            await runtime.cancel("known")
        engine.release.set()
        result = await task

        self.assertEqual(result.finish_reason, "length")
        self.assertEqual(runtime.session_status("agent").completed_requests, 1)

    async def test_global_pending_admission_is_bounded(self) -> None:
        engine = FakeEngine(block=True)
        runtime = make_runtime(engine, max_pending_requests=1)
        runtime.create_session("a")
        runtime.create_session("b")
        task = asyncio.create_task(runtime.generate("a", [1], max_new_tokens=2))
        await engine.started.wait()

        with self.assertRaisesRegex(RuntimeError, "request capacity"):
            await runtime.generate("b", [2], max_new_tokens=2)

        engine.release.set()
        await task
        self.assertEqual(runtime.queue_depth, 0)

    async def test_reset_delete_capacity_and_context_guards(self) -> None:
        engine = FakeEngine(block=True)
        runtime = make_runtime(engine, max_context=4, max_sessions=1)
        runtime.create_session("agent")
        with self.assertRaisesRegex(RuntimeError, "capacity"):
            runtime.create_session("other")
        with self.assertRaisesRegex(ValueError, "exceeds max_context"):
            await runtime.generate("agent", [1, 2, 3], max_new_tokens=2)

        task = asyncio.create_task(runtime.generate("agent", [1, 2], max_new_tokens=2))
        await engine.started.wait()
        with self.assertRaisesRegex(RuntimeError, "pending"):
            runtime.reset_session("agent")
        with self.assertRaisesRegex(RuntimeError, "pending"):
            runtime.delete_session("agent")
        engine.release.set()
        await task

        runtime.reset_session("agent")
        self.assertEqual(runtime.session_status("agent").completed_requests, 0)
        runtime.delete_session("agent")
        self.assertEqual(runtime.list_sessions(), ())

    async def test_close_cancels_active_and_queued_without_double_abort(self) -> None:
        engine = FakeEngine(block=True)
        runtime = make_runtime(engine, owns_engine=True)
        runtime.create_session("agent")
        active = asyncio.create_task(
            runtime.generate("agent", [1], max_new_tokens=2, request_id="active")
        )
        await engine.started.wait()
        queued = asyncio.create_task(
            runtime.generate("agent", [2], max_new_tokens=2, request_id="queued")
        )
        await asyncio.sleep(0)

        await asyncio.gather(runtime.close(), runtime.close())
        with self.assertRaises(asyncio.CancelledError):
            await active
        with self.assertRaises(asyncio.CancelledError):
            await queued

        self.assertEqual(engine.abort_calls, ["active"])
        self.assertEqual(engine.shutdown_calls, 1)
        self.assertEqual(runtime.queue_depth, 0)

    async def test_owned_engine_shutdown_is_idempotent(self) -> None:
        owned_engine = FakeEngine()
        runtime = make_runtime(owned_engine, owns_engine=True)
        async with runtime:
            runtime.create_session("agent")
        await runtime.close()
        self.assertEqual(owned_engine.shutdown_calls, 1)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            runtime.create_session("late")

        borrowed_engine = FakeEngine()
        borrowed = make_runtime(borrowed_engine)
        await borrowed.close()
        self.assertEqual(borrowed_engine.shutdown_calls, 0)


if __name__ == "__main__":
    unittest.main()
