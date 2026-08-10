"""Asynchronous vLLM serving adapter for agent-style token workloads.

The module deliberately does not import vLLM at import time.  Production
construction happens through :meth:`VLLMRuntime.from_model`; tests and custom
embedders can inject an engine and the small set of vLLM factories directly.

Logical sessions provide admission, ordering, and telemetry only.  Each turn
submits its complete tokenized prompt; the registry does not retain a private
vLLM KV-cache handle.  If explicitly enabled, vLLM prefix caching is a global,
content-addressed optimization rather than persistent per-session state.
"""

from __future__ import annotations

import asyncio
import inspect
import threading
import time
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4


@dataclass(frozen=True)
class VLLMDependencies:
    """The lazily imported vLLM types used by the adapter."""

    engine_args_type: type[Any]
    async_llm_type: type[Any]
    sampling_params_type: type[Any]
    delta_output_kind: Any


def _load_vllm_dependencies() -> VLLMDependencies:
    try:
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.sampling_params import RequestOutputKind, SamplingParams
        from vllm.v1.engine.async_llm import AsyncLLM
    except ImportError as exc:
        raise RuntimeError(
            "vLLM is required for VLLMRuntime.from_model; install a compatible "
            "vLLM build or inject an async engine for tests"
        ) from exc
    return VLLMDependencies(
        engine_args_type=AsyncEngineArgs,
        async_llm_type=AsyncLLM,
        sampling_params_type=SamplingParams,
        delta_output_kind=RequestOutputKind.DELTA,
    )


@dataclass(frozen=True)
class VLLMSampling:
    """Single-sequence sampling controls for one generation request.

    Temperature zero is vLLM's greedy mode.  Supplying a positive temperature
    enables sampling, optionally constrained by ``top_p``, ``top_k``, and
    ``min_p``.  Multi-output and beam-search controls are intentionally absent.
    """

    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    seed: int | None = None
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    stop_token_ids: tuple[int, ...] = ()
    ignore_eos: bool = False

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ValueError("temperature must be non-negative")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < -1:
            raise ValueError("top_k must be -1, 0, or positive")
        if not 0 <= self.min_p <= 1:
            raise ValueError("min_p must be in [0, 1]")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be positive")
        if not all(type(token) is int for token in self.stop_token_ids):
            raise ValueError("stop_token_ids must contain only integers")

    @classmethod
    def greedy(cls) -> VLLMSampling:
        return cls(temperature=0.0)


@dataclass(frozen=True)
class VLLMGenerationResult:
    """Final tokens and scheduler-facing telemetry for one request.

    queue_wait_seconds measures time waiting for this adapter's per-session
    ordering lock. engine_queue_wait_seconds is vLLM's internal scheduler
    delay when that optional engine metric is available.
    """

    request_id: str
    session_id: str
    output_ids: tuple[int, ...]
    output_text: str
    prompt_tokens: int
    cached_prompt_tokens: int
    finish_reason: str
    queue_wait_seconds: float
    engine_queue_wait_seconds: float | None
    time_to_first_token_seconds: float | None
    generation_seconds: float
    total_seconds: float

    @property
    def output_tokens(self) -> int:
        return len(self.output_ids)

    @property
    def cache_hit(self) -> bool:
        return self.cached_prompt_tokens > 0

    @property
    def cache_hit_ratio(self) -> float:
        if self.prompt_tokens == 0:
            return 0.0
        return self.cached_prompt_tokens / self.prompt_tokens


@dataclass(frozen=True)
class VLLMStreamChunk:
    """One normalized token/text delta; the last chunk carries ``result``."""

    request_id: str
    session_id: str
    delta_ids: tuple[int, ...]
    delta_text: str
    generated_tokens: int
    finished: bool
    finish_reason: str | None
    result: VLLMGenerationResult | None = None


@dataclass(frozen=True)
class VLLMSessionStatus:
    """Read-only logical session state for orchestration and admission."""

    session_id: str
    pending_requests: int
    active_request_ids: tuple[str, ...]
    completed_requests: int
    last_prompt_tokens: int
    last_cached_prompt_tokens: int


@dataclass
class _SessionEntry:
    request_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    pending_requests: int = 0
    active_request_ids: set[str] = field(default_factory=set)
    completed_requests: int = 0
    last_prompt_tokens: int = 0
    last_cached_prompt_tokens: int = 0


def _capture_sizes(maximum: int) -> list[int]:
    sizes: list[int] = []
    size = 1
    while size <= maximum:
        sizes.append(size)
        size *= 2
    if sizes[-1] != maximum:
        sizes.append(maximum)
    return sizes


class VLLMRuntime:
    """Own one vLLM engine and coordinate multiple logical agent sessions.

    Different sessions submit to vLLM concurrently, allowing its token-level
    scheduler to batch them.  Requests for one session hold a per-session lock
    so a later turn cannot overtake an earlier turn.
    """

    def __init__(
        self,
        engine: Any,
        *,
        max_context: int,
        max_sessions: int = 8,
        max_num_seqs: int = 4,
        max_pending_requests: int = 32,
        sampling_params_factory: Callable[..., Any],
        delta_output_kind: Any,
        owns_engine: bool = False,
        engine_args: Any | None = None,
        clock: Callable[[], float] = time.perf_counter,
        request_id_factory: Callable[[], str] | None = None,
    ) -> None:
        if max_context < 1:
            raise ValueError("max_context must be positive")
        if max_sessions < 1:
            raise ValueError("max_sessions must be positive")
        if max_num_seqs < 1:
            raise ValueError("max_num_seqs must be positive")
        if max_pending_requests < 1:
            raise ValueError("max_pending_requests must be positive")
        if not callable(sampling_params_factory):
            raise TypeError("sampling_params_factory must be callable")
        self.engine = engine
        self.engine_args = engine_args
        self.max_context = int(max_context)
        self.max_sessions = int(max_sessions)
        self.max_num_seqs = int(max_num_seqs)
        self.max_pending_requests = int(max_pending_requests)
        self._sampling_params_factory = sampling_params_factory
        self._delta_output_kind = delta_output_kind
        self._owns_engine = bool(owns_engine)
        self._clock = clock
        self._request_id_factory = request_id_factory or (lambda: uuid4().hex)
        self._sessions: dict[str, _SessionEntry] = {}
        self._lock = threading.RLock()
        self._closed = False
        self._cancel_requested: set[str] = set()
        self._submitted_request_ids: set[str] = set()
        self._close_task: asyncio.Task[None] | None = None

    @classmethod
    def from_model(
        cls,
        model: str,
        *,
        max_context: int,
        max_sessions: int = 8,
        max_num_seqs: int = 4,
        max_pending_requests: int = 32,
        max_num_batched_tokens: int = 2048,
        gpu_memory_utilization: float = 0.50,
        cudagraph_capture_size: int = 4,
        enable_prefix_caching: bool = False,
        enforce_eager: bool = False,
        dependencies: VLLMDependencies | None = None,
    ) -> VLLMRuntime:
        """Construct the low-memory Qwen3.5 text engine used by the runtime."""
        if not model or not str(model).strip():
            raise ValueError("model must not be empty")
        if max_context < 1:
            raise ValueError("max_context must be positive")
        if max_sessions < 1:
            raise ValueError("max_sessions must be positive")
        if max_num_seqs < 1:
            raise ValueError("max_num_seqs must be positive")
        if max_pending_requests < 1:
            raise ValueError("max_pending_requests must be positive")
        if max_num_batched_tokens < 1:
            raise ValueError("max_num_batched_tokens must be positive")
        if not 0 < gpu_memory_utilization <= 1:
            raise ValueError("gpu_memory_utilization must be in (0, 1]")
        if cudagraph_capture_size < 1:
            raise ValueError("cudagraph_capture_size must be positive")

        api = dependencies or _load_vllm_dependencies()
        capture_sizes = _capture_sizes(cudagraph_capture_size)
        engine_args = api.engine_args_type(
            model=str(model),
            dtype="bfloat16",
            language_model_only=True,
            max_model_len=int(max_context),
            max_num_seqs=int(max_num_seqs),
            max_num_batched_tokens=int(max_num_batched_tokens),
            gpu_memory_utilization=float(gpu_memory_utilization),
            enable_prefix_caching=bool(enable_prefix_caching),
            enable_chunked_prefill=True,
            scheduling_policy="fcfs",
            cudagraph_capture_sizes=capture_sizes,
            max_cudagraph_capture_size=int(cudagraph_capture_size),
            mamba_ssm_cache_dtype="float32",
            mamba_cache_mode="none",
            enforce_eager=bool(enforce_eager),
            disable_log_stats=False,
        )
        engine = api.async_llm_type.from_engine_args(engine_args)
        return cls(
            engine,
            max_context=max_context,
            max_sessions=max_sessions,
            max_num_seqs=max_num_seqs,
            max_pending_requests=max_pending_requests,
            sampling_params_factory=api.sampling_params_type,
            delta_output_kind=api.delta_output_kind,
            owns_engine=True,
            engine_args=engine_args,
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
            raise RuntimeError("VLLMRuntime is closed")

    def create_session(self, session_id: str | None = None) -> str:
        identifier = session_id or self._request_id_factory()
        if not identifier or not identifier.strip():
            raise ValueError("session_id must not be empty")
        with self._lock:
            self._ensure_open()
            if identifier in self._sessions:
                raise ValueError(f"session already exists: {identifier}")
            if len(self._sessions) >= self.max_sessions:
                raise RuntimeError(
                    f"session capacity reached ({self.max_sessions}); "
                    "delete an idle session before admitting another"
                )
            self._sessions[identifier] = _SessionEntry()
        return identifier

    def _entry(self, session_id: str) -> _SessionEntry:
        try:
            return self._sessions[session_id]
        except KeyError as exc:
            raise KeyError(f"unknown session: {session_id}") from exc

    @staticmethod
    def _status(session_id: str, entry: _SessionEntry) -> VLLMSessionStatus:
        return VLLMSessionStatus(
            session_id=session_id,
            pending_requests=entry.pending_requests,
            active_request_ids=tuple(sorted(entry.active_request_ids)),
            completed_requests=entry.completed_requests,
            last_prompt_tokens=entry.last_prompt_tokens,
            last_cached_prompt_tokens=entry.last_cached_prompt_tokens,
        )

    def session_status(self, session_id: str) -> VLLMSessionStatus:
        with self._lock:
            return self._status(session_id, self._entry(session_id))

    def list_sessions(self) -> tuple[VLLMSessionStatus, ...]:
        with self._lock:
            return tuple(
                self._status(session_id, entry)
                for session_id, entry in sorted(self._sessions.items())
            )

    def reset_session(self, session_id: str) -> None:
        with self._lock:
            self._ensure_open()
            entry = self._entry(session_id)
            if entry.pending_requests:
                raise RuntimeError("cannot reset a session with pending requests")
            entry.completed_requests = 0
            entry.last_prompt_tokens = 0
            entry.last_cached_prompt_tokens = 0

    def delete_session(self, session_id: str) -> None:
        with self._lock:
            self._ensure_open()
            entry = self._entry(session_id)
            if entry.pending_requests:
                raise RuntimeError("cannot delete a session with pending requests")
            del self._sessions[session_id]

    def _new_request_id(self, session_id: str) -> str:
        suffix = self._request_id_factory()
        if not suffix:
            raise RuntimeError("request_id_factory returned an empty identifier")
        return f"{session_id}:{suffix}"

    def _sampling_params(self, max_new_tokens: int, sampling: VLLMSampling) -> Any:
        return self._sampling_params_factory(
            n=1,
            max_tokens=max_new_tokens,
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            top_k=sampling.top_k,
            min_p=sampling.min_p,
            seed=sampling.seed,
            repetition_penalty=sampling.repetition_penalty,
            presence_penalty=sampling.presence_penalty,
            frequency_penalty=sampling.frequency_penalty,
            stop_token_ids=list(sampling.stop_token_ids) or None,
            ignore_eos=sampling.ignore_eos,
            output_kind=self._delta_output_kind,
        )

    async def _abort(self, request_id: str, *, suppress_errors: bool = True) -> bool:
        try:
            aborted = self.engine.abort(request_id)
            if inspect.isawaitable(aborted):
                await asyncio.shield(aborted)
        except Exception:
            if not suppress_errors:
                raise
            return False
        return True

    async def cancel(self, request_id: str) -> bool:
        """Cancel one admitted request; return false if unknown or already canceled."""
        with self._lock:
            admitted = any(
                request_id in entry.active_request_ids
                for entry in self._sessions.values()
            )
            if not admitted or request_id in self._cancel_requested:
                return False
            self._cancel_requested.add(request_id)
            submitted = request_id in self._submitted_request_ids
        if not submitted:
            return True
        try:
            await self._abort(request_id, suppress_errors=False)
        except BaseException:
            with self._lock:
                self._cancel_requested.discard(request_id)
            raise
        return True

    async def stream_generate(
        self,
        session_id: str,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int,
        sampling: VLLMSampling | None = None,
        request_id: str | None = None,
    ) -> AsyncIterator[VLLMStreamChunk]:
        """Stream normalized deltas from a complete, already-tokenized prompt.

        For cancellation before the first token, supply a globally unique
        request_id and pass the same value to cancel().
        """
        prompt = tuple(prompt_ids)
        if not prompt or not all(type(token) is int for token in prompt):
            raise ValueError("prompt_ids must contain at least one integer token")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if len(prompt) + max_new_tokens > self.max_context:
            raise ValueError(
                f"prompt ({len(prompt)}) plus output limit ({max_new_tokens}) "
                f"exceeds max_context ({self.max_context})"
            )
        controls = sampling or VLLMSampling.greedy()
        if not isinstance(controls, VLLMSampling):
            raise TypeError("sampling must be a VLLMSampling instance")

        identifier = (
            request_id if request_id is not None else self._new_request_id(session_id)
        )
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("request_id must be a non-empty string")
        request_id = identifier
        submitted = self._clock()
        with self._lock:
            self._ensure_open()
            entry = self._entry(session_id)
            pending = sum(
                candidate.pending_requests for candidate in self._sessions.values()
            )
            if pending >= self.max_pending_requests:
                raise RuntimeError(
                    f"request capacity reached ({self.max_pending_requests}); "
                    "retry after an active or queued generation completes"
                )
            duplicate = any(
                request_id in candidate.active_request_ids
                for candidate in self._sessions.values()
            )
            if duplicate or request_id in self._cancel_requested:
                raise ValueError(f"request_id is already admitted: {request_id}")
            entry.pending_requests += 1
            entry.active_request_ids.add(request_id)

        request_submitted = False
        completed = False
        terminal_chunk: VLLMStreamChunk | None = None
        try:
            async with entry.request_lock:
                with self._lock:
                    if request_id in self._cancel_requested:
                        raise asyncio.CancelledError(
                            f"vLLM request was canceled before submission: {request_id}"
                        )
                    self._ensure_open()
                    self._submitted_request_ids.add(request_id)
                started = self._clock()
                params = self._sampling_params(max_new_tokens, controls)
                output_ids: list[int] = []
                output_text_parts: list[str] = []
                cached_prompt_tokens = 0
                engine_queue_wait_seconds: float | None = None
                first_token_at: float | None = None
                final_seen = False
                stream = self.engine.generate(
                    {"prompt_token_ids": list(prompt)},
                    params,
                    request_id,
                )
                request_submitted = True

                async for request_output in stream:
                    outputs = getattr(request_output, "outputs", None)
                    if outputs is None or len(outputs) != 1:
                        raise RuntimeError(
                            "vLLMRuntime requires exactly one completion output"
                        )
                    completion = outputs[0]
                    if int(getattr(completion, "index", 0)) != 0:
                        raise RuntimeError("vLLM returned an unexpected output index")
                    delta_ids = tuple(int(token) for token in completion.token_ids)
                    delta_text = str(getattr(completion, "text", ""))
                    now = self._clock()
                    if delta_ids and first_token_at is None:
                        first_token_at = now
                    output_ids.extend(delta_ids)
                    output_text_parts.append(delta_text)
                    reported_cached = getattr(request_output, "num_cached_tokens", None)
                    if reported_cached is not None:
                        cached_prompt_tokens = max(
                            cached_prompt_tokens,
                            min(len(prompt), int(reported_cached)),
                        )
                    metrics = getattr(request_output, "metrics", None)
                    queued_ts = getattr(metrics, "queued_ts", 0.0)
                    scheduled_ts = getattr(metrics, "scheduled_ts", 0.0)
                    if queued_ts and scheduled_ts and scheduled_ts >= queued_ts:
                        engine_queue_wait_seconds = float(scheduled_ts - queued_ts)
                    finished = bool(getattr(request_output, "finished", False))
                    finish_reason = getattr(completion, "finish_reason", None)
                    result = None
                    if finished:
                        if final_seen:
                            raise RuntimeError(
                                "vLLM returned more than one final output"
                            )
                        final_seen = True
                        finished_at = now
                        normalized_reason = str(finish_reason or "stop")
                        result = VLLMGenerationResult(
                            request_id=request_id,
                            session_id=session_id,
                            output_ids=tuple(output_ids),
                            output_text="".join(output_text_parts),
                            prompt_tokens=len(prompt),
                            cached_prompt_tokens=cached_prompt_tokens,
                            finish_reason=normalized_reason,
                            queue_wait_seconds=started - submitted,
                            engine_queue_wait_seconds=engine_queue_wait_seconds,
                            time_to_first_token_seconds=(
                                None
                                if first_token_at is None
                                else first_token_at - started
                            ),
                            generation_seconds=finished_at - started,
                            total_seconds=finished_at - submitted,
                        )
                    chunk = VLLMStreamChunk(
                        request_id=request_id,
                        session_id=session_id,
                        delta_ids=delta_ids,
                        delta_text=delta_text,
                        generated_tokens=len(output_ids),
                        finished=finished,
                        finish_reason=(
                            str(finish_reason) if finish_reason is not None else None
                        ),
                        result=result,
                    )
                    if finished:
                        terminal_chunk = chunk
                    else:
                        yield chunk

                if not final_seen:
                    with self._lock:
                        canceled = request_id in self._cancel_requested
                    if canceled:
                        raise asyncio.CancelledError(
                            f"vLLM request was canceled: {request_id}"
                        )
                    raise RuntimeError("vLLM stream ended without a final output")
                with self._lock:
                    entry.completed_requests += 1
                    entry.last_prompt_tokens = len(prompt)
                    entry.last_cached_prompt_tokens = cached_prompt_tokens
                completed = True
        finally:
            try:
                with self._lock:
                    cancel_requested = request_id in self._cancel_requested
                if request_submitted and not completed and not cancel_requested:
                    await self._abort(request_id)
            finally:
                with self._lock:
                    entry.active_request_ids.discard(request_id)
                    self._submitted_request_ids.discard(request_id)
                    self._cancel_requested.discard(request_id)
                    if entry.pending_requests < 1:
                        raise RuntimeError("pending request accounting underflow")
                    entry.pending_requests -= 1

        if terminal_chunk is None:
            raise RuntimeError("vLLM stream did not produce a terminal chunk")
        yield terminal_chunk

    async def generate(
        self,
        session_id: str,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int,
        sampling: VLLMSampling | None = None,
        request_id: str | None = None,
    ) -> VLLMGenerationResult:
        """Collect :meth:`stream_generate` and return its final result."""
        result = None
        async for chunk in self.stream_generate(
            session_id,
            prompt_ids,
            max_new_tokens=max_new_tokens,
            sampling=sampling,
            request_id=request_id,
        ):
            if chunk.result is not None:
                result = chunk.result
        if result is None:
            raise RuntimeError("vLLM stream did not return a final result")
        return result

    async def _close_impl(self) -> None:
        with self._lock:
            admitted = tuple(
                request_id
                for entry in self._sessions.values()
                for request_id in entry.active_request_ids
            )
            submitted = tuple(
                request_id
                for request_id in admitted
                if request_id in self._submitted_request_ids
            )
            self._cancel_requested.update(admitted)
        if submitted:
            await asyncio.gather(
                *(self._abort(request_id) for request_id in submitted),
                return_exceptions=True,
            )
        if self._owns_engine:
            shutdown = getattr(self.engine, "shutdown", None)
            if callable(shutdown):
                stopped = shutdown()
                if inspect.isawaitable(stopped):
                    await stopped

    async def close(self) -> None:
        """Cancel admitted requests and complete one shared engine shutdown."""
        with self._lock:
            if self._close_task is None:
                self._closed = True
                self._close_task = asyncio.create_task(self._close_impl())
            close_task = self._close_task
        await asyncio.shield(close_task)

    async def __aenter__(self) -> VLLMRuntime:
        self._ensure_open()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        del exc_type, exc, traceback
        await self.close()
