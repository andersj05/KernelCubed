from __future__ import annotations

import asyncio
import json
import signal
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from decodebench.agent_soak_benchmark import (
    DEFAULT_WORKLOAD_PATH,
    MIB,
    SoakConfig,
    SystemTelemetry,
    WorkloadProfile,
    _CooldownResumeTracker,
    _gpu_metadata,
    _memory_summary,
    _run_cli_async,
    _run_tier,
    _telemetry_sample,
    build_parser,
    config_from_args,
    encode_profiles,
    load_workload,
    run_soak_async,
    validate_config,
)
from decodebench.vllm_runtime import (
    VLLMGenerationResult,
    VLLMSampling,
    VLLMSessionStatus,
)


class FakeTokenizer:
    def __init__(self) -> None:
        self.contents: dict[str, int] = {}
        self.calls: list[dict[str, object]] = []

    def apply_chat_template(self, messages, **kwargs):
        content = messages[-1]["content"]
        token = self.contents.setdefault(content, len(self.contents) + 11)
        self.calls.append(kwargs)
        return {"input_ids": [token, 101, 102]}


class EncodeOnlyTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return [sum(text.encode("utf-8")) % 100_003, 201, 202]


class RecordingClock:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        return time.perf_counter()


class StaticClock:
    def __init__(self, value: float = 100.0) -> None:
        self.value = value
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        return self.value


class StepClock:
    def __init__(self, step: float = 10.0) -> None:
        self.value = 0.0
        self.step = step

    def __call__(self) -> float:
        value = self.value
        self.value += self.step
        return value


class RecordingSleeper:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)
        await asyncio.sleep(min(delay, 0.001))


class BlockingCooldownSleeper(RecordingSleeper):
    def __init__(self, cooldown_seconds: float) -> None:
        super().__init__()
        self.cooldown_seconds = cooldown_seconds
        self.cooldown_started = asyncio.Event()
        self._release_cooldown = asyncio.Event()

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)
        if delay == self.cooldown_seconds:
            self.cooldown_started.set()
            await self._release_cooldown.wait()
            return
        await asyncio.sleep(min(delay, 0.001))


class FakeTelemetry:
    def __init__(
        self,
        *,
        gpu_free_bytes: int = 3_000 * MIB,
        host_available_bytes: int = 12_000 * MIB,
    ) -> None:
        self.calls = 0
        self.gpu_free_bytes = gpu_free_bytes
        self.host_available_bytes = host_available_bytes

    def __call__(self) -> dict[str, object]:
        self.calls += 1
        return {
            "provider": "fake",
            "gpu_uuid": "GPU-fake",
            "gpu_utilization_percent": 70.0,
            "gpu_temperature_c": 62.0,
            "gpu_power_watts": 88.0,
            "gpu_used_bytes": 2_000 * MIB,
            "gpu_free_bytes": self.gpu_free_bytes,
            "gpu_total_bytes": 8_000 * MIB,
            "host_rss_bytes": 900 * MIB,
            "system_available_ram_bytes": self.host_available_bytes,
            "system_swap_free_bytes": 4_000 * MIB,
        }


class MissingTemperatureTelemetry(FakeTelemetry):
    def __call__(self) -> dict[str, object]:
        sample = super().__call__()
        sample["gpu_temperature_c"] = None
        return sample


class FakeSoakRuntime:
    def __init__(
        self,
        *,
        max_num_seqs: int = 4,
        mismatch_tier: bool = False,
        fail_tier: bool = False,
        fail_golden: bool = False,
        stuck_queue: bool = False,
        warmup_finish_reason: str = "length",
        golden_finish_reason: str = "length",
        tier_finish_reason: str = "length",
        delay_seconds: float = 0.004,
    ) -> None:
        self.max_num_seqs = max_num_seqs
        self.mismatch_tier = mismatch_tier
        self.fail_tier = fail_tier
        self.fail_golden = fail_golden
        self.stuck_queue = stuck_queue
        self.warmup_finish_reason = warmup_finish_reason
        self.golden_finish_reason = golden_finish_reason
        self.tier_finish_reason = tier_finish_reason
        self.delay_seconds = delay_seconds
        self.sessions: set[str] = set()
        self.completed = 0
        self.pending = 0
        self.active = 0
        self.max_active = 0
        self.session_active: dict[str, int] = {}
        self.same_session_overlap = False
        self.closed = False
        self.sampling = []
        self.requests: list[tuple[str, str, int]] = []
        self._semaphore = asyncio.Semaphore(max_num_seqs)
        self.engine = SimpleNamespace()
        self.engine_args = SimpleNamespace(
            model="fake-model",
            dtype="bfloat16",
            language_model_only=True,
            max_model_len=1024,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=2048,
            gpu_memory_utilization=0.5,
            enable_prefix_caching=False,
            enforce_eager=False,
            mamba_ssm_cache_dtype="float32",
            scheduling_policy="fcfs",
        )

    @property
    def queue_depth(self) -> int:
        return self.pending + int(self.stuck_queue)

    def create_session(self, session_id: str) -> str:
        if session_id in self.sessions:
            raise ValueError("duplicate session")
        self.sessions.add(session_id)
        self.session_active[session_id] = 0
        return session_id

    def list_sessions(self) -> tuple[VLLMSessionStatus, ...]:
        return tuple(
            VLLMSessionStatus(
                session_id=session_id,
                pending_requests=0,
                active_request_ids=(),
                completed_requests=self.completed,
                last_prompt_tokens=3,
                last_cached_prompt_tokens=0,
            )
            for session_id in sorted(self.sessions)
        )

    @staticmethod
    def _phase(request_id: str) -> str:
        if request_id.startswith("soak-warmup-"):
            return "warmup"
        if request_id.startswith("soak-golden-"):
            return "golden"
        return "tier"

    async def generate(
        self,
        session_id,
        prompt_ids,
        *,
        max_new_tokens,
        sampling,
        request_id,
    ) -> VLLMGenerationResult:
        phase = self._phase(request_id)
        if self.fail_golden and request_id == "soak-golden-2":
            raise RuntimeError("injected golden failure")
        if self.fail_tier and phase == "tier" and "agent-0-turn-0" in request_id:
            raise RuntimeError("injected tier failure")
        self.sampling.append(sampling)
        self.requests.append((session_id, request_id, max_new_tokens))
        submitted = time.perf_counter()
        self.pending += 1
        self.session_active[session_id] += 1
        self.same_session_overlap |= self.session_active[session_id] > 1
        try:
            async with self._semaphore:
                started = time.perf_counter()
                self.active += 1
                self.max_active = max(self.max_active, self.active)
                try:
                    await asyncio.sleep(self.delay_seconds)
                finally:
                    self.active -= 1
                finished = time.perf_counter()
        finally:
            self.pending -= 1
            self.session_active[session_id] -= 1
        output_ids = [
            int(prompt_ids[0]) * 1_000 + index for index in range(max_new_tokens)
        ]
        if self.mismatch_tier and phase == "tier":
            output_ids[-1] += 99_999
        reason = {
            "warmup": self.warmup_finish_reason,
            "golden": self.golden_finish_reason,
            "tier": self.tier_finish_reason,
        }[phase]
        self.completed += 1
        engine_wait = started - submitted
        generation = finished - started
        return VLLMGenerationResult(
            request_id=request_id,
            session_id=session_id,
            output_ids=tuple(output_ids),
            output_text="RAW OUTPUT MUST NOT ENTER ARTIFACT",
            prompt_tokens=len(prompt_ids),
            cached_prompt_tokens=0,
            finish_reason=reason,
            queue_wait_seconds=0.0,
            engine_queue_wait_seconds=engine_wait,
            time_to_first_token_seconds=min(0.001, generation),
            generation_seconds=generation,
            total_seconds=finished - submitted,
        )

    async def close(self) -> None:
        self.closed = True


class TierThermalTelemetry(FakeTelemetry):
    def __init__(
        self,
        runtime: FakeSoakRuntime,
        *,
        trigger_temperature_c: float,
        post_trigger_temperature_c: float | None = None,
    ) -> None:
        super().__init__()
        self.runtime = runtime
        self.trigger_temperature_c = trigger_temperature_c
        self.post_trigger_temperature_c = post_trigger_temperature_c
        self.tier_samples = 0

    def __call__(self) -> dict[str, object]:
        sample = super().__call__()
        if any(
            request_id.startswith("soak-1-agent-")
            for _, request_id, _ in self.runtime.requests
        ):
            sample["gpu_temperature_c"] = (
                self.trigger_temperature_c
                if self.tier_samples == 0 or self.post_trigger_temperature_c is None
                else self.post_trigger_temperature_c
            )
            self.tier_samples += 1
        return sample


class BlockingSecondTierRuntime(FakeSoakRuntime):
    def __init__(self) -> None:
        super().__init__()
        self.second_tier_started = asyncio.Event()
        self._release_second_tier = asyncio.Event()

    async def generate(
        self,
        session_id,
        prompt_ids,
        *,
        max_new_tokens,
        sampling,
        request_id,
    ) -> VLLMGenerationResult:
        if self._phase(request_id) == "tier" and request_id.endswith("turn-1"):
            self.sampling.append(sampling)
            self.requests.append((session_id, request_id, max_new_tokens))
            self.pending += 1
            self.session_active[session_id] += 1
            self.second_tier_started.set()
            try:
                await self._release_second_tier.wait()
            finally:
                self.pending -= 1
                self.session_active[session_id] -= 1
            raise AssertionError("blocked request unexpectedly resumed")
        return await super().generate(
            session_id,
            prompt_ids,
            max_new_tokens=max_new_tokens,
            sampling=sampling,
            request_id=request_id,
        )


class FailingCloseRuntime(FakeSoakRuntime):
    async def close(self) -> None:
        raise RuntimeError("injected close failure")


class InjectedWorkerAbort(BaseException):
    pass


class BaseExceptionSiblingRuntime:
    def __init__(self) -> None:
        self.peer_started = asyncio.Event()
        self._release_peer = asyncio.Event()
        self.pending = 0
        self.peer_cancelled = False

    async def generate(
        self,
        session_id,
        prompt_ids,
        *,
        max_new_tokens,
        sampling,
        request_id,
    ) -> VLLMGenerationResult:
        del session_id, prompt_ids, max_new_tokens, sampling
        if "agent-1-" in request_id:
            self.pending += 1
            self.peer_started.set()
            try:
                await self._release_peer.wait()
            except asyncio.CancelledError:
                self.peer_cancelled = True
                raise
            finally:
                self.pending -= 1
            raise AssertionError("peer unexpectedly resumed")
        await self.peer_started.wait()
        raise InjectedWorkerAbort("injected BaseException")


def make_config(root: Path, **overrides) -> SoakConfig:
    (root / "config.json").write_text("{}\n", encoding="utf-8")
    values = {
        "model": root,
        "output": root / "soak.json",
        "workload": DEFAULT_WORKLOAD_PATH,
        "mode": "smoke",
        "agent_counts": (1, 2, 4, 8),
        "requests_per_agent": 1,
        "duration_seconds": 0.03,
        "arrival_stagger_seconds": 0.0002,
        "max_context": 1024,
        "max_num_seqs": 4,
        "max_num_batched_tokens": 32,
        "request_timeout_seconds": 1.0,
        "checkpoint_interval_seconds": 0.001,
        "telemetry_interval_seconds": 0.002,
        "max_request_records_per_tier": 100,
        "max_telemetry_samples": 64,
        "min_gpu_headroom_bytes": 1,
        "min_host_available_bytes": 1,
        "max_gpu_memory_drift_bytes": 8 * MIB,
        "max_host_memory_drift_bytes": 8 * MIB,
    }
    values.update(overrides)
    return SoakConfig(**values)


class AgentSoakHelperTests(unittest.TestCase):
    def test_committed_workload_and_both_tokenizer_paths_are_valid(self) -> None:
        profiles = load_workload(DEFAULT_WORKLOAD_PATH)
        self.assertEqual(len(profiles), 8)
        self.assertEqual(min(row.output_tokens for row in profiles), 256)
        self.assertEqual(max(row.output_tokens for row in profiles), 512)

        tokenizer = FakeTokenizer()
        prompts = encode_profiles(tokenizer, profiles)
        self.assertEqual(len(set(prompts)), 8)
        self.assertTrue(
            all(call["enable_thinking"] is False for call in tokenizer.calls)
        )
        fallback = encode_profiles(EncodeOnlyTokenizer(), profiles)
        self.assertEqual(len(set(fallback)), 8)

    def test_workload_and_configuration_reject_invalid_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            bad_workload = Path(directory) / "bad.json"
            bad_workload.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "profiles": [
                            {"id": str(index), "prompt": "p", "output_tokens": 255}
                            for index in range(8)
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, r"\[256, 512\]"):
                load_workload(bad_workload)

        with self.assertRaisesRegex(ValueError, "artifact bound"):
            validate_config(
                SoakConfig(
                    agent_counts=(8,),
                    requests_per_agent=2,
                    max_request_records_per_tier=8,
                )
            )
        with self.assertRaisesRegex(ValueError, "active sequences"):
            validate_config(SoakConfig(max_num_seqs=9))
        with self.assertRaisesRegex(ValueError, "cooldown"):
            validate_config(SoakConfig(inter_tier_cooldown_seconds=-0.1))
        with self.assertRaisesRegex(ValueError, "temperature"):
            validate_config(SoakConfig(max_gpu_temperature_c=0))
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_config(SoakConfig(inter_tier_cooldown_seconds=float("inf")))
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_config(SoakConfig(max_gpu_temperature_c=float("nan")))
        with self.assertRaisesRegex(ValueError, "requires positive stability"):
            validate_config(SoakConfig(cooldown_resume_max_gpu_temperature_c=65.0))
        with self.assertRaisesRegex(ValueError, "requires a resume temperature"):
            validate_config(SoakConfig(cooldown_resume_stability_seconds=30.0))
        with self.assertRaisesRegex(ValueError, "below the thermal cutoff"):
            validate_config(
                SoakConfig(
                    cooldown_resume_max_gpu_temperature_c=82.0,
                    cooldown_resume_stability_seconds=30.0,
                    max_gpu_temperature_c=82.0,
                )
            )

    def test_resume_tracker_resets_on_missing_or_hot_samples(self) -> None:
        tracker = _CooldownResumeTracker(65.0, 30.0)
        tracker.start()
        tracker.observe({"timestamp_seconds": 0.0, "gpu_temperature_c": 64.0})
        tracker.observe({"timestamp_seconds": 20.0, "gpu_temperature_c": None})
        tracker.observe({"timestamp_seconds": 30.0, "gpu_temperature_c": 64.0})
        tracker.observe({"timestamp_seconds": 59.0, "gpu_temperature_c": 65.0})
        self.assertFalse(tracker.ready.is_set())
        tracker.observe({"timestamp_seconds": 60.0, "gpu_temperature_c": 64.0})
        self.assertTrue(tracker.ready.is_set())
        snapshot = tracker.snapshot()
        self.assertEqual(snapshot["sample_count"], 5)
        self.assertEqual(snapshot["numeric_temperature_sample_count"], 4)
        self.assertEqual(snapshot["stable_since_seconds"], 30.0)
        self.assertEqual(snapshot["observed_stable_seconds"], 30.0)

    def test_parser_maps_smoke_soak_memory_and_engine_controls(self) -> None:
        args = build_parser().parse_args(
            [
                "--output",
                "result.json",
                "--mode",
                "soak",
                "--agent-counts",
                "1,8",
                "--duration-seconds",
                "12",
                "--arrival-stagger-ms",
                "25",
                "--max-num-seqs",
                "4",
                "--eager",
                "--allow-missing-telemetry",
                "--min-host-available-mib",
                "3072",
                "--inter-tier-cooldown-seconds",
                "120",
                "--cooldown-resume-max-gpu-temperature-c",
                "65",
                "--cooldown-resume-stability-seconds",
                "30",
                "--max-gpu-temperature-c",
                "82",
            ]
        )
        config = config_from_args(args)
        self.assertEqual(config.mode, "soak")
        self.assertEqual(config.agent_counts, (1, 8))
        self.assertEqual(config.duration_seconds, 12)
        self.assertEqual(config.arrival_stagger_seconds, 0.025)
        self.assertEqual(config.max_num_seqs, 4)
        self.assertTrue(config.eager)
        self.assertFalse(config.require_telemetry)
        self.assertEqual(config.min_host_available_bytes, 3072 * MIB)
        self.assertEqual(config.inter_tier_cooldown_seconds, 120)
        self.assertEqual(config.cooldown_resume_max_gpu_temperature_c, 65)
        self.assertEqual(config.cooldown_resume_stability_seconds, 30)
        self.assertEqual(config.max_gpu_temperature_c, 82)

    def test_system_telemetry_is_na_safe_and_includes_system_capacity(self) -> None:
        fake_process = SimpleNamespace(
            children=lambda recursive: [],
            memory_info=lambda: SimpleNamespace(rss=123),
        )
        fake_psutil = SimpleNamespace(
            Process=lambda: fake_process,
            virtual_memory=lambda: SimpleNamespace(available=9_000),
            swap_memory=lambda: SimpleNamespace(free=4_000),
        )
        query = SimpleNamespace(stdout="GPU-test, 72, 61, [N/A], 1234, 6789, 8192\n")
        with (
            patch.dict("sys.modules", {"psutil": fake_psutil}),
            patch(
                "decodebench.agent_soak_benchmark.subprocess.run",
                return_value=query,
            ) as run,
        ):
            sample = SystemTelemetry()()

        self.assertEqual(sample["gpu_utilization_percent"], 72.0)
        self.assertEqual(sample["gpu_temperature_c"], 61.0)
        self.assertIsNone(sample["gpu_power_watts"])
        self.assertEqual(sample["gpu_used_bytes"], 1234 * MIB)
        self.assertEqual(sample["system_available_ram_bytes"], 9_000)
        self.assertEqual(sample["system_swap_free_bytes"], 4_000)
        self.assertEqual(run.call_args.kwargs["timeout"], 5.0)

    def test_system_telemetry_tolerates_psutil_child_process_races(self) -> None:
        class FakePsutilError(Exception):
            pass

        fake_process = SimpleNamespace(
            children=lambda recursive: (_ for _ in ()).throw(FakePsutilError()),
            memory_info=lambda: SimpleNamespace(rss=123),
        )
        fake_psutil = SimpleNamespace(
            Error=FakePsutilError,
            Process=lambda: fake_process,
            virtual_memory=lambda: SimpleNamespace(available=9_000),
            swap_memory=lambda: SimpleNamespace(free=4_000),
        )
        query = SimpleNamespace(stdout="GPU-test, 72, 61, 80, 1234, 6789, 8192\n")
        with (
            patch.dict("sys.modules", {"psutil": fake_psutil}),
            patch(
                "decodebench.agent_soak_benchmark.subprocess.run",
                return_value=query,
            ),
        ):
            sample = SystemTelemetry()()

        self.assertIsNone(sample["host_rss_bytes"])
        self.assertEqual(sample["gpu_uuid"], "GPU-test")
        self.assertEqual(sample["gpu_used_bytes"], 1234 * MIB)

    def test_gpu_metadata_is_complete_and_na_safe(self) -> None:
        properties = SimpleNamespace(
            name="Fake RTX",
            major=8,
            minor=9,
            total_memory=8_000 * MIB,
        )
        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(
                is_available=lambda: True,
                get_device_properties=lambda index: properties,
            )
        )
        query = SimpleNamespace(stdout="[N/A], GPU-test, [N/A], Not Supported\n")
        with (
            patch.dict("sys.modules", {"torch": fake_torch}),
            patch(
                "decodebench.agent_soak_benchmark.subprocess.run",
                return_value=query,
            ) as run,
        ):
            metadata = _gpu_metadata()

        self.assertEqual(metadata["name"], "Fake RTX")
        self.assertEqual(metadata["uuid"], "GPU-test")
        self.assertIsNone(metadata["driver_version"])
        self.assertEqual(metadata["compute_capability"], "8.9")
        self.assertEqual(metadata["total_memory_bytes"], 8_000 * MIB)
        self.assertIsNone(metadata["nvidia_smi_total_memory_bytes"])
        self.assertEqual(run.call_args.kwargs["timeout"], 5.0)

    def test_memory_summary_gates_headroom_available_ram_and_drift(self) -> None:
        config = SoakConfig(
            min_gpu_headroom_bytes=500,
            min_host_available_bytes=2_000,
            max_gpu_memory_drift_bytes=100,
            max_host_memory_drift_bytes=100,
        )
        baseline = {
            "gpu_used_bytes": 1_000,
            "gpu_free_bytes": 600,
            "host_rss_bytes": 1_000,
            "system_available_ram_bytes": 2_500,
        }
        final = {
            "gpu_used_bytes": 1_200,
            "gpu_free_bytes": 400,
            "host_rss_bytes": 1_200,
            "system_available_ram_bytes": 1_500,
        }
        summary = _memory_summary(
            baseline=baseline,
            final=final,
            samples=[baseline, final],
            dropped_samples=0,
            config=config,
        )
        self.assertFalse(summary["gates"]["gpu_headroom"])
        self.assertFalse(summary["gates"]["host_available_ram"])
        self.assertFalse(summary["gates"]["gpu_memory_drift"])
        self.assertFalse(summary["gates"]["host_memory_drift"])
        self.assertNotIn("samples", summary)


class AgentSoakAsyncTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.gpu_metadata = {
            "name": "Fake RTX",
            "uuid": "GPU-fake",
            "driver_version": "test-driver",
            "compute_capability": "8.9",
            "total_memory_bytes": 8_000 * MIB,
            "nvidia_smi_total_memory_bytes": 8_000 * MIB,
        }
        patcher = patch(
            "decodebench.agent_soak_benchmark._gpu_metadata",
            return_value=self.gpu_metadata,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_system_telemetry_runs_off_the_event_loop(self) -> None:
        telemetry = SystemTelemetry()
        with patch(
            "decodebench.agent_soak_benchmark.asyncio.to_thread",
            return_value={"provider": "threaded"},
        ) as to_thread:
            sample = await _telemetry_sample(
                telemetry,
                clock=lambda: 12.5,
                phase="measured",
            )

        to_thread.assert_awaited_once_with(telemetry)
        self.assertEqual(sample["provider"], "threaded")
        self.assertEqual(sample["phase"], "measured")

    async def test_full_smoke_runs_1_2_4_8_closed_loop_and_writes_bounded_artifact(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = FakeSoakRuntime(max_num_seqs=4)
            clock = RecordingClock()
            sleeper = RecordingSleeper()
            config = make_config(root)
            result = await run_soak_async(
                config,
                tokenizer=FakeTokenizer(),
                runtime_factory=lambda _, selected=runtime: selected,
                telemetry_provider=FakeTelemetry(),
                clock=clock,
                sleeper=sleeper,
            )

            self.assertEqual(result["schema_version"], 2)
            self.assertTrue(result["operational_passed"])
            self.assertTrue(result["bitwise_reproducibility_passed"])
            self.assertTrue(result["acceptance_passed"])
            self.assertTrue(result["gates"]["operational_passed"])
            self.assertTrue(result["gates"]["bitwise_reproducibility_passed"])
            self.assertTrue(all(tier["operational_passed"] for tier in result["tiers"]))
            self.assertTrue(
                all(tier["bitwise_reproducibility_passed"] for tier in result["tiers"])
            )
            self.assertEqual([tier["agents"] for tier in result["tiers"]], [1, 2, 4, 8])
            self.assertEqual(
                [tier["request_count"] for tier in result["tiers"]], [1, 2, 4, 8]
            )
            self.assertEqual(len(runtime.sessions), 8)
            self.assertEqual(runtime.max_active, 4)
            self.assertFalse(runtime.same_session_overlap)
            self.assertTrue(runtime.closed)
            self.assertGreater(clock.calls, 0)
            self.assertTrue(sleeper.delays)
            self.assertTrue(all(item.ignore_eos for item in runtime.sampling))
            self.assertTrue(all(item.temperature == 0 for item in runtime.sampling))

            eight = result["tiers"][-1]
            self.assertEqual(eight["load_classification"], "queued_overload")
            self.assertTrue(eight["gates"]["per_session_fifo"])
            self.assertTrue(eight["gates"]["request_fairness"])
            self.assertTrue(eight["late_admission"]["observed"])
            self.assertIn("p99", eight["metrics"]["e2e_seconds"])
            self.assertLessEqual(
                len(eight["requests"]), config.max_request_records_per_tier
            )
            self.assertLessEqual(
                result["memory"]["sample_count"], config.max_telemetry_samples
            )
            self.assertNotIn("samples", result["memory"])
            self.assertEqual(
                result["memory"]["sample_count"],
                len(result["telemetry"]["samples"]),
            )

            artifact_text = (root / "soak.json").read_text(encoding="utf-8")
            artifact = json.loads(artifact_text)
            self.assertEqual(artifact["schema_version"], 2)
            self.assertTrue(artifact["operational_passed"])
            self.assertTrue(artifact["bitwise_reproducibility_passed"])
            self.assertTrue(artifact["acceptance_passed"])
            self.assertIn("samples", artifact["telemetry"])
            self.assertNotIn("samples", artifact["memory"])
            self.assertEqual(
                artifact["telemetry"]["sample_count"],
                len(artifact["telemetry"]["samples"]),
            )
            self.assertEqual(artifact["gpu"], self.gpu_metadata)
            self.assertIn(
                "decodebench/continuous_benchmark.py",
                artifact["source_sha256"],
            )
            self.assertGreater(artifact["checkpoint_count"], 5)
            self.assertNotIn("RAW OUTPUT MUST NOT ENTER ARTIFACT", artifact_text)
            self.assertNotIn('"output_ids"', artifact_text)
            self.assertFalse(list(root.glob(".soak.json.*.tmp")))

    async def test_one_active_slot_skips_late_admission_gate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = FakeSoakRuntime(max_num_seqs=1)
            result = await run_soak_async(
                make_config(
                    root,
                    agent_counts=(2,),
                    max_num_seqs=1,
                ),
                tokenizer=FakeTokenizer(),
                runtime_factory=lambda _, selected=runtime: selected,
                telemetry_provider=FakeTelemetry(),
                sleeper=RecordingSleeper(),
            )

            self.assertTrue(result["acceptance_passed"])
            tier = result["tiers"][0]
            self.assertEqual(tier["load_classification"], "queued_overload")
            self.assertFalse(tier["late_admission"]["applicable"])
            self.assertTrue(tier["gates"]["late_admission"])

    async def test_existing_output_is_never_overwritten_or_constructed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "soak.json"
            output.write_text("prior immutable evidence\n", encoding="utf-8")
            runtime_factory_calls = []

            def runtime_factory(config):
                runtime_factory_calls.append(config)
                return FakeSoakRuntime()

            with self.assertRaises(FileExistsError):
                await run_soak_async(
                    make_config(root),
                    tokenizer=FakeTokenizer(),
                    runtime_factory=runtime_factory,
                    telemetry_provider=FakeTelemetry(),
                    sleeper=RecordingSleeper(),
                )

            self.assertEqual(
                output.read_text(encoding="utf-8"),
                "prior immutable evidence\n",
            )
            self.assertEqual(runtime_factory_calls, [])
            self.assertFalse(list(root.glob(".soak.json.*.tmp")))

    async def test_hash_mismatch_and_non_length_finish_fail_tier_gates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = FakeSoakRuntime(
                mismatch_tier=True,
                tier_finish_reason="stop",
            )
            result = await run_soak_async(
                make_config(root, agent_counts=(2,)),
                tokenizer=FakeTokenizer(),
                runtime_factory=lambda _, selected=runtime: selected,
                telemetry_provider=FakeTelemetry(),
                sleeper=RecordingSleeper(),
            )

            tier = result["tiers"][0]
            self.assertFalse(result["acceptance_passed"])
            self.assertFalse(tier["gates"]["solo_golden_parity"])
            self.assertFalse(tier["gates"]["length_finish_reason"])
            self.assertEqual(tier["goodput_output_tokens_per_second"], 0)

    async def test_hash_mismatch_only_fails_bitwise_reproducibility(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = await run_soak_async(
                make_config(root, agent_counts=(2,)),
                tokenizer=FakeTokenizer(),
                runtime_factory=lambda _: FakeSoakRuntime(mismatch_tier=True),
                telemetry_provider=FakeTelemetry(),
                sleeper=RecordingSleeper(),
            )

            tier = result["tiers"][0]
            self.assertTrue(tier["operational_passed"])
            self.assertFalse(tier["bitwise_reproducibility_passed"])
            self.assertFalse(tier["passed"])
            self.assertTrue(result["operational_passed"])
            self.assertFalse(result["bitwise_reproducibility_passed"])
            self.assertFalse(result["acceptance_passed"])
            self.assertTrue(result["gates"]["all_tiers_operational"])
            self.assertFalse(result["gates"]["all_tiers"])

    async def test_non_length_finish_only_fails_operational_result(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = await run_soak_async(
                make_config(root, agent_counts=(2,)),
                tokenizer=FakeTokenizer(),
                runtime_factory=lambda _: FakeSoakRuntime(tier_finish_reason="stop"),
                telemetry_provider=FakeTelemetry(),
                sleeper=RecordingSleeper(),
            )

            tier = result["tiers"][0]
            self.assertFalse(tier["operational_passed"])
            self.assertTrue(tier["bitwise_reproducibility_passed"])
            self.assertFalse(tier["passed"])
            self.assertFalse(result["operational_passed"])
            self.assertTrue(result["bitwise_reproducibility_passed"])
            self.assertFalse(result["acceptance_passed"])
            self.assertFalse(result["gates"]["all_tiers_operational"])
            self.assertFalse(result["gates"]["all_tiers"])

    async def test_request_error_and_undrained_queue_are_explicit_failures(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = FakeSoakRuntime(fail_tier=True, stuck_queue=True)
            result = await run_soak_async(
                make_config(root, agent_counts=(2,)),
                tokenizer=FakeTokenizer(),
                runtime_factory=lambda _, selected=runtime: selected,
                telemetry_provider=FakeTelemetry(),
                sleeper=RecordingSleeper(),
            )

            tier = result["tiers"][0]
            self.assertFalse(tier["gates"]["no_request_errors"])
            self.assertFalse(tier["gates"]["queue_drained"])
            self.assertTrue(tier["errors"])
            self.assertTrue(runtime.closed)

    async def test_warmup_and_golden_require_length_finish(self) -> None:
        for phase in ("warmup", "golden"):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                kwargs = {f"{phase}_finish_reason": "stop"}
                runtime = FakeSoakRuntime(**kwargs)
                result = await run_soak_async(
                    make_config(root, agent_counts=(1,)),
                    tokenizer=FakeTokenizer(),
                    runtime_factory=lambda _, selected=runtime: selected,
                    telemetry_provider=FakeTelemetry(),
                    sleeper=RecordingSleeper(),
                )
                gate = "warmup" if phase == "warmup" else "solo_goldens"
                self.assertFalse(result["gates"][gate])
                self.assertFalse(result["acceptance_passed"])

    async def test_duration_mode_terminates_all_agents_without_record_overrun(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = FakeSoakRuntime(delay_seconds=0.003)
            config = make_config(
                root,
                mode="soak",
                agent_counts=(2,),
                duration_seconds=0.012,
                max_request_records_per_tier=20,
            )
            result = await run_soak_async(
                config,
                tokenizer=FakeTokenizer(),
                runtime_factory=lambda _, selected=runtime: selected,
                telemetry_provider=FakeTelemetry(),
                sleeper=RecordingSleeper(),
            )

            tier = result["tiers"][0]
            self.assertTrue(tier["passed"])
            self.assertLessEqual(tier["request_count"], 20)
            self.assertTrue(
                all(
                    reason == "duration_elapsed"
                    for reason in tier["end_reasons"].values()
                )
            )
            self.assertTrue(runtime.closed)

    async def test_base_exception_cancels_and_gathers_peer_workers(self) -> None:
        runtime = BaseExceptionSiblingRuntime()
        checkpoints: list[dict[int, str]] = []
        with self.assertRaises(InjectedWorkerAbort):
            await _run_tier(
                runtime,
                agents=2,
                config=SoakConfig(
                    mode="smoke",
                    agent_counts=(2,),
                    requests_per_agent=1,
                    arrival_stagger_seconds=0.0,
                    request_timeout_seconds=1.0,
                    max_num_seqs=2,
                ),
                profiles=(WorkloadProfile("profile", "prompt", 256),),
                prompts=((11, 12),),
                golden_hashes={"profile": "unused"},
                sampling=VLLMSampling(temperature=0.0, seed=0, ignore_eos=True),
                clock=time.perf_counter,
                sleeper=asyncio.sleep,
                checkpoint=lambda rows, elapsed, reasons: checkpoints.append(
                    dict(reasons)
                ),
                stop_reason=lambda: None,
            )

        self.assertTrue(runtime.peer_cancelled)
        self.assertEqual(runtime.pending, 0)
        self.assertTrue(checkpoints)
        self.assertEqual(
            set(checkpoints[-1].values()),
            {"aborted_after_InjectedWorkerAbort", "interrupted"},
        )

    async def test_cli_sigterm_handler_cancels_runner_and_is_removed(self) -> None:
        class FakeSignalLoop:
            def __init__(self) -> None:
                self.handlers = {}
                self.removed = []

            def add_signal_handler(self, signum, callback, *args) -> None:
                self.handlers[signum] = (callback, args)

            def remove_signal_handler(self, signum) -> bool:
                self.removed.append(signum)
                return True

        started = asyncio.Event()
        release = asyncio.Event()

        async def runner(config):
            del config
            started.set()
            try:
                await release.wait()
            except asyncio.CancelledError as exc:
                return {"status": "interrupted", "message": str(exc)}
            raise AssertionError("signal test unexpectedly resumed")

        fake_loop = FakeSignalLoop()
        with patch(
            "decodebench.agent_soak_benchmark.asyncio.get_running_loop",
            return_value=fake_loop,
        ):
            task = asyncio.create_task(_run_cli_async(SoakConfig(), runner=runner))
            await asyncio.wait_for(started.wait(), timeout=1.0)
            callback, args = fake_loop.handlers[signal.SIGTERM]
            callback(*args)
            result = await asyncio.wait_for(task, timeout=1.0)

        self.assertEqual(result, {"status": "interrupted", "message": "SIGTERM"})
        self.assertEqual(fake_loop.removed, [signal.SIGTERM])

    async def test_configured_thermal_cutoff_requires_numeric_temperature(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = FakeSoakRuntime(delay_seconds=0.02)
            result = await run_soak_async(
                make_config(
                    root,
                    agent_counts=(1,),
                    requests_per_agent=3,
                    telemetry_interval_seconds=0.001,
                    max_gpu_temperature_c=82.0,
                ),
                tokenizer=FakeTokenizer(),
                runtime_factory=lambda _, selected=runtime: selected,
                telemetry_provider=MissingTemperatureTelemetry(),
                sleeper=RecordingSleeper(),
            )

            self.assertEqual(result["status"], "temperature_telemetry_failure")
            self.assertFalse(result["operational_passed"])
            self.assertFalse(result["acceptance_passed"])
            self.assertTrue(result["shutdown_complete"])
            self.assertTrue(runtime.closed)
            self.assertFalse(result["gates"]["gpu_temperature_available"])
            self.assertTrue(result["gates"]["thermal_limit_not_reached"])
            self.assertFalse(result["gates"]["temperature_telemetry_valid"])
            self.assertFalse(result["thermal_limit"]["triggered"])
            self.assertIsNone(result["thermal_limit"]["observed_max_gpu_temperature_c"])
            failure = result["temperature_telemetry_failure"]
            self.assertTrue(failure["triggered"])
            self.assertEqual(failure["reason"], "missing_temperature")
            self.assertEqual(failure["phase"], "tier_1_agents")
            self.assertIsNone(failure["offending_sample"]["gpu_temperature_c"])
            self.assertEqual(
                failure["error"]["reason"],
                "missing_temperature",
            )
            self.assertIn(failure["error"], result["telemetry_errors"])
            self.assertEqual(
                result["tiers"][0]["end_reasons"],
                {"0": "temperature_telemetry_failure"},
            )
            self.assertEqual(result["queue_at_shutdown"]["adapter_queue_depth"], 0)

            artifact = json.loads((root / "soak.json").read_text(encoding="utf-8"))
            self.assertEqual(artifact["status"], "temperature_telemetry_failure")
            self.assertEqual(
                artifact["temperature_telemetry_failure"]["reason"],
                "missing_temperature",
            )
            self.assertNotIn("samples", artifact["memory"])
            self.assertIn("samples", artifact["telemetry"])

    async def test_nonfinite_temperature_fails_closed_with_valid_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = FakeSoakRuntime(delay_seconds=0.02)
            telemetry = TierThermalTelemetry(
                runtime,
                trigger_temperature_c=float("nan"),
            )
            result = await run_soak_async(
                make_config(
                    root,
                    agent_counts=(1,),
                    requests_per_agent=3,
                    telemetry_interval_seconds=0.001,
                    max_gpu_temperature_c=82.0,
                ),
                tokenizer=FakeTokenizer(),
                runtime_factory=lambda _, selected=runtime: selected,
                telemetry_provider=telemetry,
                sleeper=RecordingSleeper(),
            )

            self.assertEqual(result["status"], "temperature_telemetry_failure")
            self.assertFalse(result["gates"]["temperature_telemetry_valid"])
            self.assertTrue(result["gates"]["thermal_limit_not_reached"])
            failure = result["temperature_telemetry_failure"]
            self.assertEqual(failure["reason"], "nonfinite_temperature")
            offending = failure["offending_sample"]
            self.assertIsNone(offending["gpu_temperature_c"])
            self.assertEqual(offending["invalid_gpu_temperature_c"], "nan")
            self.assertEqual(
                failure["error"]["reason"],
                "nonfinite_temperature",
            )
            self.assertIn(failure["error"], result["telemetry_errors"])

            artifact_text = (root / "soak.json").read_text(encoding="utf-8")
            self.assertNotIn("NaN", artifact_text)
            artifact = json.loads(artifact_text)
            self.assertEqual(
                artifact["temperature_telemetry_failure"]["offending_sample"][
                    "invalid_gpu_temperature_c"
                ],
                "nan",
            )

    async def test_cooldown_waits_for_observed_stable_resume_window(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = await run_soak_async(
                make_config(
                    root,
                    agent_counts=(1,),
                    inter_tier_cooldown_seconds=0.002,
                    cooldown_resume_max_gpu_temperature_c=65.0,
                    cooldown_resume_stability_seconds=30.0,
                    max_gpu_temperature_c=82.0,
                    telemetry_interval_seconds=0.001,
                ),
                tokenizer=FakeTokenizer(),
                runtime_factory=lambda _: FakeSoakRuntime(),
                telemetry_provider=FakeTelemetry(),
                clock=StepClock(step=10.0),
                sleeper=RecordingSleeper(),
            )

            self.assertTrue(result["acceptance_passed"])
            self.assertTrue(result["gates"]["gpu_temperature_available"])
            self.assertTrue(result["gates"]["cooldown_resume_satisfied"])
            cooldown = result["cooldowns"][0]
            self.assertEqual(cooldown["status"], "completed")
            self.assertTrue(cooldown["resume_condition"]["satisfied"])
            self.assertGreaterEqual(
                cooldown["resume_condition"]["observed_stable_seconds"],
                30.0,
            )
            self.assertGreaterEqual(
                cooldown["resume_condition"]["numeric_temperature_sample_count"],
                2,
            )

    async def test_cancellation_during_cooldown_finalizes_progress(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sleeper = BlockingCooldownSleeper(0.5)
            runtime = FakeSoakRuntime()
            task = asyncio.create_task(
                run_soak_async(
                    make_config(
                        root,
                        agent_counts=(1,),
                        inter_tier_cooldown_seconds=0.5,
                    ),
                    tokenizer=FakeTokenizer(),
                    runtime_factory=lambda _: runtime,
                    telemetry_provider=FakeTelemetry(),
                    clock=StaticClock(),
                    sleeper=sleeper,
                )
            )
            await asyncio.wait_for(sleeper.cooldown_started.wait(), timeout=1.0)
            task.cancel()
            result = await asyncio.wait_for(task, timeout=1.0)

            self.assertEqual(result["status"], "interrupted")
            self.assertTrue(result["shutdown_complete"])
            self.assertTrue(runtime.closed)
            cooldown = result["cooldowns"][0]
            self.assertEqual(cooldown["status"], "interrupted")
            self.assertEqual(cooldown["elapsed_seconds"], 0.0)
            self.assertEqual(result["in_progress"]["status"], "interrupted")
            self.assertEqual(
                result["in_progress"]["terminal_reason"],
                "interrupted",
            )
            artifact = json.loads((root / "soak.json").read_text(encoding="utf-8"))
            self.assertEqual(artifact["schema_version"], 2)
            self.assertIn("samples", artifact["telemetry"])
            self.assertNotIn("samples", artifact["memory"])
            self.assertEqual(artifact["cooldowns"][0]["status"], "interrupted")
            self.assertEqual(artifact["in_progress"]["status"], "interrupted")

    async def test_configured_cooldown_runs_before_every_measured_tier(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = FakeSoakRuntime()
            sleeper = RecordingSleeper()
            clock = StaticClock()
            result = await run_soak_async(
                make_config(
                    root,
                    agent_counts=(1, 2),
                    inter_tier_cooldown_seconds=0.007,
                ),
                tokenizer=FakeTokenizer(),
                runtime_factory=lambda _, selected=runtime: selected,
                telemetry_provider=FakeTelemetry(),
                clock=clock,
                sleeper=sleeper,
            )

            self.assertTrue(result["acceptance_passed"])
            self.assertEqual(
                [row["before_agents"] for row in result["cooldowns"]],
                [1, 2],
            )
            self.assertEqual(
                [row["after_phase"] for row in result["cooldowns"]],
                ["solo_goldens", "tier_1_agents"],
            )
            self.assertTrue(
                all(row["status"] == "completed" for row in result["cooldowns"])
            )
            self.assertEqual(sleeper.delays.count(0.007), 2)
            self.assertEqual(
                result["configuration"]["inter_tier_cooldown_seconds"],
                0.007,
            )
            self.assertGreater(clock.calls, 0)

    async def test_thermal_limit_stops_admission_and_retains_exact_trigger(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = FakeSoakRuntime(delay_seconds=0.02)
            telemetry = TierThermalTelemetry(
                runtime,
                trigger_temperature_c=75.0,
                post_trigger_temperature_c=79.0,
            )
            result = await run_soak_async(
                make_config(
                    root,
                    agent_counts=(1, 2),
                    requests_per_agent=3,
                    telemetry_interval_seconds=0.001,
                    max_telemetry_samples=2,
                    max_gpu_temperature_c=70.0,
                ),
                tokenizer=FakeTokenizer(),
                runtime_factory=lambda _, selected=runtime: selected,
                telemetry_provider=telemetry,
                sleeper=RecordingSleeper(),
            )

            self.assertEqual(result["status"], "thermal_limit")
            self.assertFalse(result["acceptance_passed"])
            self.assertTrue(result["shutdown_complete"])
            self.assertTrue(runtime.closed)
            self.assertEqual(len(result["tiers"]), 1)
            tier = result["tiers"][0]
            self.assertEqual(tier["request_count"], 1)
            self.assertEqual(tier["end_reasons"], {"0": "thermal_limit"})
            self.assertFalse(tier["gates"]["completed_expected_requests"])
            self.assertFalse(result["gates"]["execution_completed"])
            self.assertFalse(result["gates"]["thermal_limit_not_reached"])
            self.assertTrue(result["gates"]["temperature_telemetry_valid"])
            self.assertFalse(result["temperature_telemetry_failure"]["triggered"])
            self.assertEqual(
                result["thermal_limit"]["trigger_sample"]["gpu_temperature_c"],
                75.0,
            )
            self.assertEqual(
                result["thermal_limit"]["trigger_sample"]["phase"],
                "tier_1_agents",
            )
            self.assertEqual(
                result["thermal_limit"]["observed_max_gpu_temperature_c"],
                79.0,
            )
            self.assertEqual(result["memory"]["peak_gpu_temperature_c"], 79.0)
            self.assertGreaterEqual(telemetry.tier_samples, 3)
            self.assertEqual(result["telemetry"]["sample_count"], 2)
            self.assertGreater(result["telemetry"]["dropped_sample_count"], 0)
            self.assertEqual(result["queue_at_shutdown"]["adapter_queue_depth"], 0)

            artifact = json.loads((root / "soak.json").read_text(encoding="utf-8"))
            self.assertEqual(artifact["status"], "thermal_limit")
            self.assertTrue(artifact["shutdown_complete"])
            self.assertEqual(
                artifact["thermal_limit"]["trigger_sample"]["gpu_temperature_c"],
                75.0,
            )
            self.assertEqual(
                artifact["telemetry"]["observed_max_gpu_temperature_c"],
                79.0,
            )

    async def test_task_cancellation_checkpoints_partial_tier_and_drains_queue(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = BlockingSecondTierRuntime()
            task = asyncio.create_task(
                run_soak_async(
                    make_config(
                        root,
                        agent_counts=(1,),
                        requests_per_agent=3,
                        checkpoint_interval_seconds=10.0,
                    ),
                    tokenizer=FakeTokenizer(),
                    runtime_factory=lambda _, selected=runtime: selected,
                    telemetry_provider=FakeTelemetry(),
                    sleeper=RecordingSleeper(),
                )
            )
            await asyncio.wait_for(runtime.second_tier_started.wait(), timeout=1.0)
            task.cancel()
            result = await asyncio.wait_for(task, timeout=1.0)

            self.assertEqual(result["status"], "interrupted")
            self.assertFalse(result["acceptance_passed"])
            self.assertTrue(result["shutdown_complete"])
            self.assertTrue(runtime.closed)
            self.assertEqual(runtime.pending, 0)
            self.assertEqual(result["tiers"], [])
            self.assertEqual(result["in_progress"]["completed_request_count"], 1)
            self.assertEqual(len(result["in_progress"]["requests"]), 1)
            self.assertEqual(
                result["in_progress"]["end_reasons"],
                {"0": "interrupted"},
            )
            self.assertEqual(result["queue_at_shutdown"]["adapter_queue_depth"], 0)
            self.assertEqual(result["queue_at_shutdown"]["pending_requests"], 0)
            self.assertEqual(result["queue_at_shutdown"]["active_request_ids"], 0)
            self.assertFalse(result["gates"]["execution_completed"])
            self.assertFalse(result["gates"]["all_tiers"])
            self.assertGreaterEqual(result["telemetry"]["sample_count"], 2)

            artifact = json.loads((root / "soak.json").read_text(encoding="utf-8"))
            self.assertEqual(artifact["status"], "interrupted")
            self.assertTrue(artifact["shutdown_complete"])
            self.assertEqual(
                artifact["in_progress"]["completed_request_count"],
                1,
            )
            self.assertGreaterEqual(artifact["telemetry"]["sample_count"], 2)
            self.assertEqual(
                artifact["queue_at_shutdown"]["adapter_queue_depth"],
                0,
            )

    async def test_close_failure_never_marks_shutdown_complete(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = FailingCloseRuntime()
            result = await run_soak_async(
                make_config(root, agent_counts=(1,)),
                tokenizer=FakeTokenizer(),
                runtime_factory=lambda _, selected=runtime: selected,
                telemetry_provider=FakeTelemetry(),
                sleeper=RecordingSleeper(),
            )

            self.assertEqual(result["status"], "failed")
            self.assertFalse(result["acceptance_passed"])
            self.assertFalse(result["shutdown_complete"])
            self.assertEqual(
                result["close_error"]["message"],
                "injected close failure",
            )
            artifact = json.loads((root / "soak.json").read_text(encoding="utf-8"))
            self.assertEqual(artifact["status"], "failed")
            self.assertFalse(artifact["shutdown_complete"])

    async def test_outer_failure_keeps_atomic_checkpoint_and_closes_runtime(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = FakeSoakRuntime(fail_golden=True)
            result = await run_soak_async(
                make_config(root, agent_counts=(1,)),
                tokenizer=FakeTokenizer(),
                runtime_factory=lambda _, selected=runtime: selected,
                telemetry_provider=FakeTelemetry(),
                sleeper=RecordingSleeper(),
            )

            self.assertFalse(result["gates"]["execution_completed"])
            self.assertIn(
                "injected golden failure", result["execution_error"]["message"]
            )
            self.assertTrue(runtime.closed)
            artifact = json.loads((root / "soak.json").read_text(encoding="utf-8"))
            self.assertEqual(artifact["status"], "failed")
            self.assertGreaterEqual(artifact["checkpoint_count"], 3)
            self.assertFalse(list(root.glob(".soak.json.*.tmp")))


if __name__ == "__main__":
    unittest.main()
