from __future__ import annotations

import threading
import time
import unittest
from dataclasses import dataclass
from types import SimpleNamespace

import torch

from decodebench.shared_runtime import SharedModelRuntime


@dataclass
class FakeCache:
    length: int

    def get_seq_length(self) -> int:
        return self.length

    def crop(self, max_length: int) -> None:
        self.length = min(self.length, max_length)


@dataclass
class FakeGenerationOutput:
    sequences: torch.Tensor
    past_key_values: FakeCache


class FakeModel:
    def __init__(
        self,
        *,
        delay_seconds: float = 0.0,
        block: bool = False,
        fail: bool = False,
    ) -> None:
        self.generation_config = SimpleNamespace(
            eos_token_id=None,
            num_beams=1,
            num_return_sequences=1,
        )
        self.delay_seconds = delay_seconds
        self.block = block
        self.fail = fail
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = 0
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def generate(self, *, input_ids, attention_mask, **options):
        del attention_mask
        with self._lock:
            self.calls += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            self.started.set()
            if self.block:
                if not self.release.wait(timeout=2.0):
                    raise TimeoutError("test model was not released")
            if self.delay_seconds:
                time.sleep(self.delay_seconds)
            if self.fail:
                raise RuntimeError("fake generation failed")
            prior = 0
            cache = options.get("past_key_values")
            if cache is not None:
                prior = cache.get_seq_length()
            output_ids = torch.tensor([[90, 91]], device=input_ids.device)
            sequences = torch.cat((input_ids, output_ids), dim=-1)
            return FakeGenerationOutput(
                sequences=sequences,
                past_key_values=FakeCache(prior + input_ids.shape[-1] + 1),
            )
        finally:
            with self._lock:
                self.active -= 1


class SharedModelRuntimeTests(unittest.TestCase):
    def test_sessions_share_model_but_keep_independent_caches(self) -> None:
        model = FakeModel()
        with SharedModelRuntime(
            model,
            device="cpu",
            max_context=64,
            max_sessions=2,
        ) as runtime:
            runtime.create_session("research-a")
            runtime.create_session("research-b")

            first = runtime.generate(
                "research-a", [1, 2, 3], max_new_tokens=2, pad_token_id=0
            )
            second = runtime.generate(
                "research-b", [7, 8], max_new_tokens=2, pad_token_id=0
            )

            self.assertEqual(first.outcome.cached_tokens, 4)
            self.assertEqual(second.outcome.cached_tokens, 3)
            statuses = {status.session_id: status for status in runtime.list_sessions()}
            self.assertEqual(statuses["research-a"].cached_tokens, 4)
            self.assertEqual(statuses["research-b"].cached_tokens, 3)
            self.assertIs(runtime.model, model)

    def test_completed_and_failed_requests_clear_pending_before_result(self) -> None:
        model = FakeModel()
        with SharedModelRuntime(
            model,
            device="cpu",
            max_context=64,
        ) as runtime:
            runtime.create_session("a")
            completed = runtime.submit_generate(
                "a", [1, 2], max_new_tokens=2, pad_token_id=0
            )
            completed.result(timeout=2)
            self.assertEqual(runtime.session_status("a").pending_requests, 0)

            model.fail = True
            failed = runtime.submit_generate(
                "a", [1, 2], max_new_tokens=2, pad_token_id=0
            )
            with self.assertRaisesRegex(RuntimeError, "fake generation failed"):
                failed.result(timeout=2)
            self.assertEqual(runtime.session_status("a").pending_requests, 0)
            runtime.delete_session("a")
            self.assertEqual(runtime.list_sessions(), ())

    def test_fifo_worker_serializes_concurrent_callers(self) -> None:
        model = FakeModel(delay_seconds=0.03)
        with SharedModelRuntime(
            model,
            device="cpu",
            max_context=64,
            max_sessions=2,
        ) as runtime:
            runtime.create_session("a")
            runtime.create_session("b")
            first = runtime.submit_generate(
                "a", [1, 2], max_new_tokens=2, pad_token_id=0
            )
            second = runtime.submit_generate(
                "b", [3, 4], max_new_tokens=2, pad_token_id=0
            )

            self.assertEqual(first.result(timeout=2).session_id, "a")
            second_result = second.result(timeout=2)
            self.assertEqual(second_result.session_id, "b")
            self.assertGreater(second_result.queue_wait_seconds, 0.0)
            self.assertEqual(model.max_active, 1)

    def test_queued_request_can_be_cancelled(self) -> None:
        model = FakeModel(block=True)
        with SharedModelRuntime(
            model,
            device="cpu",
            max_context=64,
            max_sessions=2,
        ) as runtime:
            runtime.create_session("a")
            runtime.create_session("b")
            first = runtime.submit_generate(
                "a", [1, 2], max_new_tokens=2, pad_token_id=0
            )
            self.assertTrue(model.started.wait(timeout=1.0))
            queued = runtime.submit_generate(
                "b", [3, 4], max_new_tokens=2, pad_token_id=0
            )

            self.assertTrue(queued.cancel())
            model.release.set()
            first.result(timeout=2)
            self.assertEqual(model.calls, 1)
            self.assertEqual(runtime.session_status("b").pending_requests, 0)

    def test_pending_session_cannot_be_deleted(self) -> None:
        model = FakeModel(block=True)
        with SharedModelRuntime(
            model,
            device="cpu",
            max_context=64,
        ) as runtime:
            runtime.create_session("a")
            future = runtime.submit_generate(
                "a", [1, 2], max_new_tokens=2, pad_token_id=0
            )
            self.assertTrue(model.started.wait(timeout=1.0))

            with self.assertRaisesRegex(RuntimeError, "pending"):
                runtime.delete_session("a")

            model.release.set()
            future.result(timeout=2)
            runtime.delete_session("a")
            self.assertEqual(runtime.list_sessions(), ())

    def test_capacity_and_close_are_enforced(self) -> None:
        runtime = SharedModelRuntime(
            FakeModel(),
            device="cpu",
            max_context=64,
            max_sessions=1,
        )
        runtime.create_session("a")
        with self.assertRaisesRegex(RuntimeError, "capacity"):
            runtime.create_session("b")
        runtime.close()
        runtime.close()

        with self.assertRaisesRegex(RuntimeError, "closed"):
            runtime.create_session("b")


if __name__ == "__main__":
    unittest.main()
