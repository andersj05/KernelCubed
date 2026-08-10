"""Shared-weight, multi-session ownership for agent-style inference.

This first serving stage deliberately runs model calls on one FIFO worker. It
gives many logical agents independent caches without duplicating model weights,
while avoiding unsafe concurrent mutation inside a shared Transformers model.
Token-level continuous batching belongs in the next scheduler stage.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import torch

from .session import GenerationOutcome, InferenceSession


@dataclass(frozen=True)
class ScheduledGeneration:
    """One completed request plus time spent queued and owning the GPU worker."""

    session_id: str
    outcome: GenerationOutcome
    queue_wait_seconds: float
    generation_seconds: float

    @property
    def total_seconds(self) -> float:
        return self.queue_wait_seconds + self.generation_seconds


@dataclass(frozen=True)
class SessionStatus:
    """Read-only state useful to an orchestration or admission layer."""

    session_id: str
    cached_tokens: int
    pending_requests: int


@dataclass
class _SessionEntry:
    session: InferenceSession
    pending_requests: int = 0


class SharedModelRuntime:
    """Own one model and multiple isolated, persistent inference sessions.

    Requests are submitted to a single FIFO worker so callers may enqueue work
    concurrently without issuing overlapping calls against the shared model.
    ``Future.cancel()`` cancels requests that have not started. Running
    generation is not yet preemptible; cooperative token-level cancellation is
    a requirement for the later continuous-batching scheduler.
    """

    def __init__(
        self,
        model: Any,
        *,
        device: torch.device | str,
        max_context: int,
        max_sessions: int = 8,
        cache_options: Mapping[str, Any] | None = None,
    ) -> None:
        if max_sessions < 1:
            raise ValueError("max_sessions must be positive")
        self.model = model
        self.device = torch.device(device)
        self.max_context = int(max_context)
        self.max_sessions = int(max_sessions)
        self.cache_options = dict(cache_options or {})
        self._sessions: dict[str, _SessionEntry] = {}
        self._lock = threading.RLock()
        self._closed = False
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="kernelcubed-gpu",
        )

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    @property
    def queue_depth(self) -> int:
        with self._lock:
            return sum(entry.pending_requests for entry in self._sessions.values())

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("SharedModelRuntime is closed")

    def create_session(self, session_id: str | None = None) -> str:
        identifier = session_id or uuid4().hex
        if not identifier or not identifier.strip():
            raise ValueError("session_id must not be empty")
        with self._lock:
            self._ensure_open()
            if identifier in self._sessions:
                raise ValueError(f"session already exists: {identifier}")
            if len(self._sessions) >= self.max_sessions:
                raise RuntimeError(
                    f"session capacity reached ({self.max_sessions}); "
                    "delete or park an idle session before admitting another"
                )
            self._sessions[identifier] = _SessionEntry(
                InferenceSession(
                    self.model,
                    device=self.device,
                    max_context=self.max_context,
                    cache_options=self.cache_options,
                )
            )
        return identifier

    def _entry(self, session_id: str) -> _SessionEntry:
        try:
            return self._sessions[session_id]
        except KeyError as exc:
            raise KeyError(f"unknown session: {session_id}") from exc

    def session_status(self, session_id: str) -> SessionStatus:
        with self._lock:
            entry = self._entry(session_id)
            return SessionStatus(
                session_id=session_id,
                cached_tokens=entry.session.cached_tokens,
                pending_requests=entry.pending_requests,
            )

    def list_sessions(self) -> tuple[SessionStatus, ...]:
        with self._lock:
            return tuple(
                SessionStatus(
                    session_id=session_id,
                    cached_tokens=entry.session.cached_tokens,
                    pending_requests=entry.pending_requests,
                )
                for session_id, entry in sorted(self._sessions.items())
            )

    def reset_session(self, session_id: str) -> None:
        with self._lock:
            self._ensure_open()
            entry = self._entry(session_id)
            if entry.pending_requests:
                raise RuntimeError("cannot reset a session with pending requests")
            entry.session.reset()

    def delete_session(self, session_id: str) -> None:
        with self._lock:
            self._ensure_open()
            entry = self._entry(session_id)
            if entry.pending_requests:
                raise RuntimeError("cannot delete a session with pending requests")
            del self._sessions[session_id]
            entry.session.reset()

    def _decrement_pending(self, entry: _SessionEntry) -> None:
        with self._lock:
            if entry.pending_requests < 1:
                raise RuntimeError("pending request accounting underflow")
            entry.pending_requests -= 1

    def submit_generate(
        self,
        session_id: str,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int,
        pad_token_id: int,
        generation_options: Mapping[str, Any] | None = None,
        streamer: Any | None = None,
    ) -> Future[ScheduledGeneration]:
        submitted = time.perf_counter()
        with self._lock:
            self._ensure_open()
            entry = self._entry(session_id)
            entry.pending_requests += 1
            try:
                future = self._executor.submit(
                    self._run_generation,
                    session_id,
                    entry,
                    tuple(prompt_ids),
                    max_new_tokens,
                    pad_token_id,
                    dict(generation_options or {}),
                    streamer,
                    submitted,
                )
            except BaseException:
                entry.pending_requests -= 1
                raise

        def complete(completed: Future[ScheduledGeneration]) -> None:
            if completed.cancelled():
                self._decrement_pending(entry)

        future.add_done_callback(complete)
        return future

    def _run_generation(
        self,
        session_id: str,
        entry: _SessionEntry,
        prompt_ids: tuple[int, ...],
        max_new_tokens: int,
        pad_token_id: int,
        generation_options: Mapping[str, Any],
        streamer: Any | None,
        submitted: float,
    ) -> ScheduledGeneration:
        started = time.perf_counter()
        try:
            outcome = entry.session.generate(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                pad_token_id=pad_token_id,
                generation_options=generation_options,
                streamer=streamer,
            )
            finished = time.perf_counter()
            return ScheduledGeneration(
                session_id=session_id,
                outcome=outcome,
                queue_wait_seconds=started - submitted,
                generation_seconds=finished - started,
            )
        finally:
            self._decrement_pending(entry)

    def generate(
        self,
        session_id: str,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int,
        pad_token_id: int,
        generation_options: Mapping[str, Any] | None = None,
        streamer: Any | None = None,
    ) -> ScheduledGeneration:
        return self.submit_generate(
            session_id,
            prompt_ids,
            max_new_tokens=max_new_tokens,
            pad_token_id=pad_token_id,
            generation_options=generation_options,
            streamer=streamer,
        ).result()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._executor.shutdown(wait=True, cancel_futures=True)
        with self._lock:
            entries = tuple(self._sessions.values())
            self._sessions.clear()
        for entry in entries:
            entry.session.reset()

    def __enter__(self) -> SharedModelRuntime:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        del exc_type, exc, traceback
        self.close()
