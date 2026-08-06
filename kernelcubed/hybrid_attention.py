"""Reference hybrid exact-window and recurrent-memory attention."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


MIB = 1024**2


@dataclass(frozen=True)
class ModelGeometry:
    """KV-cache geometry for a complete decoder model."""

    num_layers: int
    num_kv_heads: int
    head_dim: int
    element_size: int

    def __post_init__(self) -> None:
        for name, value in (
            ("num_layers", self.num_layers),
            ("num_kv_heads", self.num_kv_heads),
            ("head_dim", self.head_dim),
            ("element_size", self.element_size),
        ):
            if value < 1:
                raise ValueError(f"{name} must be positive")

    @property
    def kv_bytes_per_token(self) -> int:
        return (
            self.num_layers
            * 2
            * self.num_kv_heads
            * self.head_dim
            * self.element_size
        )

    def compressed_state_bytes(
        self,
        *,
        feature_dim: int | None = None,
        banks: int = 1,
    ) -> int:
        if banks < 1:
            raise ValueError("banks must be positive")
        resolved_features = feature_dim or self.head_dim
        if resolved_features < 1:
            raise ValueError("feature_dim must be positive")
        # Matrix M plus normalizer z, both accumulated in float32.
        values_per_bank = self.num_kv_heads * resolved_features * (
            self.head_dim + 1
        )
        return self.num_layers * banks * values_per_bank * 4


@dataclass(frozen=True)
class WindowPolicy:
    """Policy applied once when a request's KV cache is created."""

    minimum_tokens: int = 512
    maximum_tokens: int = 32768
    sink_tokens: int = 4
    alignment: int = 128
    free_memory_fraction: float = 0.75
    reserve_bytes: int = 512 * MIB
    state_banks: int = 1

    def __post_init__(self) -> None:
        if self.minimum_tokens < 1:
            raise ValueError("minimum_tokens must be positive")
        if self.maximum_tokens < self.minimum_tokens:
            raise ValueError("maximum_tokens must be >= minimum_tokens")
        if not 0 <= self.sink_tokens < self.minimum_tokens:
            raise ValueError("sink_tokens must be smaller than minimum_tokens")
        if self.alignment < 1:
            raise ValueError("alignment must be positive")
        if not 0.0 < self.free_memory_fraction <= 1.0:
            raise ValueError("free_memory_fraction must be in (0, 1]")
        if self.reserve_bytes < 0:
            raise ValueError("reserve_bytes must be non-negative")
        if self.state_banks < 1:
            raise ValueError("state_banks must be positive")


@dataclass(frozen=True)
class WindowAllocation:
    window_tokens: int
    recent_tokens: int
    sink_tokens: int
    bytes_per_token: int
    kv_budget_bytes: int
    estimated_kv_bytes: int
    compressed_state_bytes: int


def allocate_window(
    geometry: ModelGeometry,
    free_bytes: int,
    policy: WindowPolicy = WindowPolicy(),
    *,
    feature_dim: int | None = None,
) -> WindowAllocation:
    """Choose a fixed exact-cache size from currently free device memory."""
    if free_bytes < 0:
        raise ValueError("free_bytes must be non-negative")
    state_bytes = geometry.compressed_state_bytes(
        feature_dim=feature_dim,
        banks=policy.state_banks,
    )
    managed_bytes = math.floor(free_bytes * policy.free_memory_fraction)
    kv_budget = max(0, managed_bytes - policy.reserve_bytes - state_bytes)
    capacity = kv_budget // geometry.kv_bytes_per_token
    capacity = min(capacity, policy.maximum_tokens)
    aligned_capacity = capacity - capacity % policy.alignment
    if aligned_capacity < policy.minimum_tokens:
        required = (
            policy.minimum_tokens * geometry.kv_bytes_per_token
            + state_bytes
            + policy.reserve_bytes
        )
        raise MemoryError(
            "insufficient free memory for the minimum hybrid window: "
            f"need about {required / MIB:.1f} MiB before utilization margin, "
            f"have {free_bytes / MIB:.1f} MiB"
        )
    return WindowAllocation(
        window_tokens=aligned_capacity,
        recent_tokens=aligned_capacity - policy.sink_tokens,
        sink_tokens=policy.sink_tokens,
        bytes_per_token=geometry.kv_bytes_per_token,
        kv_budget_bytes=kv_budget,
        estimated_kv_bytes=aligned_capacity * geometry.kv_bytes_per_token,
        compressed_state_bytes=state_bytes,
    )


def allocate_cuda_window(
    geometry: ModelGeometry,
    policy: WindowPolicy = WindowPolicy(),
    *,
    device: torch.device | str | int | None = None,
    feature_dim: int | None = None,
) -> WindowAllocation:
    """Read free CUDA memory and freeze a window allocation for one request."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to query GPU memory")
    free_bytes, _ = torch.cuda.mem_get_info(device)
    return allocate_window(
        geometry,
        free_bytes,
        policy,
        feature_dim=feature_dim,
    )


def positive_feature(tensor: torch.Tensor) -> torch.Tensor:
    """Positive ELU feature map used by the transparent reference path."""
    return F.elu(tensor.float()) + 1.0


@dataclass(frozen=True)
class LinearMemoryState:
    matrix: torch.Tensor
    normalizer: torch.Tensor
    token_count: int = 0

    @classmethod
    def empty(
        cls,
        num_kv_heads: int,
        head_dim: int,
        *,
        device: torch.device | str | None = None,
    ) -> "LinearMemoryState":
        if num_kv_heads < 1 or head_dim < 1:
            raise ValueError("num_kv_heads and head_dim must be positive")
        return cls(
            matrix=torch.zeros(
                num_kv_heads,
                head_dim,
                head_dim,
                device=device,
                dtype=torch.float32,
            ),
            normalizer=torch.zeros(
                num_kv_heads,
                head_dim,
                device=device,
                dtype=torch.float32,
            ),
        )

    @property
    def num_kv_heads(self) -> int:
        return self.matrix.shape[0]

    @property
    def head_dim(self) -> int:
        return self.matrix.shape[2]

    def validate(self) -> None:
        if self.matrix.ndim != 3:
            raise ValueError("memory matrix must have shape [heads, features, dim]")
        if self.normalizer.shape != self.matrix.shape[:2]:
            raise ValueError("memory normalizer shape does not match matrix")
        if self.matrix.shape[1] != self.matrix.shape[2]:
            raise ValueError("the reference requires feature_dim == head_dim")
        if self.matrix.dtype != torch.float32:
            raise TypeError("memory matrix must use float32")
        if self.normalizer.dtype != torch.float32:
            raise TypeError("memory normalizer must use float32")
        if self.matrix.device != self.normalizer.device:
            raise ValueError("memory tensors must share one device")
        if self.token_count < 0:
            raise ValueError("token_count must be non-negative")

    def update(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> "LinearMemoryState":
        """Return a state including a contiguous chunk of evicted K/V tokens."""
        self.validate()
        _validate_kv_chunk(key, value, self.num_kv_heads, self.head_dim)
        if key.device != self.matrix.device:
            raise ValueError("K/V and memory state must share one device")
        if key.shape[0] == 0:
            return self
        features = positive_feature(key)
        value_float = value.float()
        matrix_delta = torch.einsum("thf,thd->hfd", features, value_float)
        normalizer_delta = features.sum(dim=0)
        return LinearMemoryState(
            matrix=self.matrix + matrix_delta,
            normalizer=self.normalizer + normalizer_delta,
            token_count=self.token_count + key.shape[0],
        )

    def merge(self, other: "LinearMemoryState") -> "LinearMemoryState":
        """Associatively merge adjacent states for future tiered banks."""
        self.validate()
        other.validate()
        if self.matrix.shape != other.matrix.shape:
            raise ValueError("memory state shapes must match")
        if self.matrix.device != other.matrix.device:
            raise ValueError("memory states must share one device")
        return LinearMemoryState(
            matrix=self.matrix + other.matrix,
            normalizer=self.normalizer + other.normalizer,
            token_count=self.token_count + other.token_count,
        )


def _validate_kv_chunk(
    key: torch.Tensor,
    value: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
) -> None:
    expected_tail = (num_kv_heads, head_dim)
    if key.ndim != 3 or key.shape[1:] != expected_tail:
        raise ValueError(f"key must have shape [tokens, {num_kv_heads}, {head_dim}]")
    if value.shape != key.shape:
        raise ValueError("value must have the same shape as key")
    if key.device != value.device or key.dtype != value.dtype:
        raise ValueError("key and value must share device and dtype")
    if not key.dtype.is_floating_point:
        raise TypeError("key and value must use a floating-point dtype")


def linear_memory_read(
    query: torch.Tensor,
    state: LinearMemoryState,
    *,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Read one recurrent state for grouped-query single-token decode."""
    state.validate()
    if query.ndim != 3 or query.shape[0] != 1:
        raise ValueError("query must have shape [1, query_heads, head_dim]")
    if query.shape[2] != state.head_dim:
        raise ValueError("query head dimension does not match memory")
    if query.shape[1] % state.num_kv_heads:
        raise ValueError("query_heads must be divisible by memory KV heads")
    if query.device != state.matrix.device:
        raise ValueError("query and memory state must share one device")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")

    query_features = positive_feature(query[0])
    group_size = query.shape[1] // state.num_kv_heads
    kv_indices = torch.arange(query.shape[1], device=query.device) // group_size
    matrices = state.matrix.index_select(0, kv_indices)
    normalizers = state.normalizer.index_select(0, kv_indices)
    numerator = torch.einsum("hf,hfd->hd", query_features, matrices)
    denominator = torch.einsum("hf,hf->h", query_features, normalizers)
    output = numerator / denominator.clamp_min(epsilon).unsqueeze(-1)
    return output.unsqueeze(0).to(query.dtype)


def exact_window_decode(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float | None = None,
) -> torch.Tensor:
    """Transparent exact grouped-query decode over pinned and recent tokens."""
    if query.ndim != 3 or query.shape[0] != 1:
        raise ValueError("query must have shape [1, query_heads, head_dim]")
    if key.ndim != 3 or value.shape != key.shape or key.shape[0] < 1:
        raise ValueError("key/value must have shape [tokens, kv_heads, head_dim]")
    if query.shape[2] != key.shape[2]:
        raise ValueError("query and K/V head dimensions must match")
    if query.shape[1] % key.shape[1]:
        raise ValueError("query_heads must be divisible by KV heads")
    if query.device != key.device or query.device != value.device:
        raise ValueError("query, key, and value must share one device")
    if query.dtype != key.dtype or query.dtype != value.dtype:
        raise TypeError("query, key, and value dtypes must match")

    group_size = query.shape[1] // key.shape[1]
    kv_indices = torch.arange(query.shape[1], device=query.device) // group_size
    expanded_key = key.index_select(1, kv_indices).float()
    expanded_value = value.index_select(1, kv_indices).float()
    resolved_scale = scale if scale is not None else query.shape[2] ** -0.5
    scores = torch.einsum("hd,thd->ht", query[0].float(), expanded_key)
    weights = torch.softmax(scores * resolved_scale, dim=-1)
    output = torch.einsum("ht,thd->hd", weights, expanded_value)
    return output.unsqueeze(0).to(query.dtype)


@dataclass(frozen=True)
class HybridDecodeResult:
    output: torch.Tensor
    exact_output: torch.Tensor
    memory_output: torch.Tensor
    memory_weight: torch.Tensor


def hybrid_decode_reference(
    query: torch.Tensor,
    key_window: torch.Tensor,
    value_window: torch.Tensor,
    memory: LinearMemoryState,
    memory_gate_logits: float | torch.Tensor,
    *,
    scale: float | None = None,
    epsilon: float = 1e-6,
) -> HybridDecodeResult:
    """Combine exact recent attention with approximate recurrent memory."""
    exact = exact_window_decode(
        query,
        key_window,
        value_window,
        scale=scale,
    )
    recalled = linear_memory_read(query, memory, epsilon=epsilon)
    logits = torch.as_tensor(
        memory_gate_logits,
        device=query.device,
        dtype=torch.float32,
    )
    if logits.ndim == 0:
        logits = logits.expand(query.shape[1])
    if logits.shape != (query.shape[1],):
        raise ValueError("memory_gate_logits must be scalar or [query_heads]")
    weight = torch.sigmoid(logits)
    if memory.token_count == 0:
        weight = torch.zeros_like(weight)
    mixed = torch.lerp(
        exact.float(),
        recalled.float(),
        weight.view(1, -1, 1),
    ).to(query.dtype)
    return HybridDecodeResult(mixed, exact, recalled, weight)


class HybridLayerCache:
    """Correctness-first cache with pinned sinks, a window, and memory."""

    def __init__(
        self,
        exact_window_tokens: int,
        sink_tokens: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if not 0 <= sink_tokens < exact_window_tokens:
            raise ValueError("sink_tokens must be in [0, exact_window_tokens)")
        if not dtype.is_floating_point:
            raise TypeError("cache dtype must be floating point")
        self.exact_window_tokens = exact_window_tokens
        self.sink_tokens = sink_tokens
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        shape = (0, num_kv_heads, head_dim)
        self.sink_key = torch.empty(shape, device=device, dtype=dtype)
        self.sink_value = torch.empty_like(self.sink_key)
        self.recent_key = torch.empty_like(self.sink_key)
        self.recent_value = torch.empty_like(self.sink_key)
        self.memory = LinearMemoryState.empty(
            num_kv_heads,
            head_dim,
            device=device,
        )
        self.total_tokens = 0

    @property
    def exact_tokens(self) -> int:
        return self.sink_key.shape[0] + self.recent_key.shape[0]

    @property
    def compressed_tokens(self) -> int:
        return self.memory.token_count

    def append(self, key: torch.Tensor, value: torch.Tensor) -> None:
        _validate_kv_chunk(key, value, self.num_kv_heads, self.head_dim)
        if key.device != self.sink_key.device or key.dtype != self.sink_key.dtype:
            raise ValueError("K/V must match the cache device and dtype")
        if key.shape[0] == 0:
            return

        cursor = 0
        sink_room = self.sink_tokens - self.sink_key.shape[0]
        if sink_room > 0:
            take = min(sink_room, key.shape[0])
            self.sink_key = torch.cat((self.sink_key, key[:take]), dim=0)
            self.sink_value = torch.cat((self.sink_value, value[:take]), dim=0)
            cursor = take

        if cursor < key.shape[0]:
            self.recent_key = torch.cat((self.recent_key, key[cursor:]), dim=0)
            self.recent_value = torch.cat(
                (self.recent_value, value[cursor:]), dim=0
            )
        recent_capacity = self.exact_window_tokens - self.sink_tokens
        overflow = max(0, self.recent_key.shape[0] - recent_capacity)
        if overflow:
            self.memory = self.memory.update(
                self.recent_key[:overflow],
                self.recent_value[:overflow],
            )
            self.recent_key = self.recent_key[overflow:]
            self.recent_value = self.recent_value[overflow:]
        self.total_tokens += key.shape[0]

    def exact_kv(self) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.cat((self.sink_key, self.recent_key), dim=0),
            torch.cat((self.sink_value, self.recent_value), dim=0),
        )

    def decode(
        self,
        query: torch.Tensor,
        memory_gate_logits: float | torch.Tensor,
        *,
        scale: float | None = None,
    ) -> HybridDecodeResult:
        if self.exact_tokens == 0:
            raise ValueError("cannot decode with an empty cache")
        key, value = self.exact_kv()
        return hybrid_decode_reference(
            query,
            key,
            value,
            self.memory,
            memory_gate_logits,
            scale=scale,
        )

def tiered_bank_capacity(
    history_tokens: int,
    *,
    base_chunk_tokens: int = 128,
    banks_per_level: int = 2,
) -> int:
    """Conservative bank reservation for a logarithmic memory hierarchy."""
    if history_tokens < 0:
        raise ValueError("history_tokens must be non-negative")
    if base_chunk_tokens < 1 or banks_per_level < 1:
        raise ValueError("chunk size and banks per level must be positive")
    chunks = max(1, math.ceil(history_tokens / base_chunk_tokens))
    levels = math.ceil(math.log2(chunks)) + 1
    return 1 + banks_per_level * levels


@dataclass(frozen=True)
class MemoryBank:
    state: LinearMemoryState
    level: int
    start_token: int
    end_token: int

    @property
    def token_count(self) -> int:
        return self.end_token - self.start_token


@dataclass(frozen=True)
class TieredMemoryRead:
    output: torch.Tensor
    bank_denominators: torch.Tensor
    bank_weights: torch.Tensor
    banks: tuple[MemoryBank, ...]


class TieredLinearMemory:
    """Log-structured recurrent memory with independently gated age banks."""

    def __init__(
        self,
        num_kv_heads: int,
        head_dim: int,
        *,
        base_chunk_tokens: int = 128,
        banks_per_level: int = 2,
        device: torch.device | str | None = None,
    ) -> None:
        if base_chunk_tokens < 1 or banks_per_level < 1:
            raise ValueError("chunk size and banks per level must be positive")
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.base_chunk_tokens = base_chunk_tokens
        self.banks_per_level = banks_per_level
        self.device = torch.device(device or "cpu")
        self._levels: list[list[MemoryBank]] = []
        self._pending = LinearMemoryState.empty(
            num_kv_heads,
            head_dim,
            device=self.device,
        )
        self._pending_start = 0
        self.total_tokens = 0

    @property
    def num_banks(self) -> int:
        return sum(len(level) for level in self._levels) + (
            1 if self._pending.token_count else 0
        )

    def _add_bank(self, bank: MemoryBank) -> None:
        while len(self._levels) <= bank.level:
            self._levels.append([])
        level = self._levels[bank.level]
        level.append(bank)
        if len(level) <= self.banks_per_level:
            return
        first = level.pop(0)
        second = level.pop(0)
        promoted = MemoryBank(
            state=first.state.merge(second.state),
            level=bank.level + 1,
            start_token=first.start_token,
            end_token=second.end_token,
        )
        self._add_bank(promoted)

    def append(self, key: torch.Tensor, value: torch.Tensor) -> None:
        _validate_kv_chunk(key, value, self.num_kv_heads, self.head_dim)
        if key.device != self.device:
            raise ValueError("K/V and tiered memory must share one device")
        cursor = 0
        while cursor < key.shape[0]:
            room = self.base_chunk_tokens - self._pending.token_count
            take = min(room, key.shape[0] - cursor)
            self._pending = self._pending.update(
                key[cursor : cursor + take],
                value[cursor : cursor + take],
            )
            cursor += take
            self.total_tokens += take
            if self._pending.token_count == self.base_chunk_tokens:
                self._add_bank(
                    MemoryBank(
                        state=self._pending,
                        level=0,
                        start_token=self._pending_start,
                        end_token=self.total_tokens,
                    )
                )
                self._pending = LinearMemoryState.empty(
                    self.num_kv_heads,
                    self.head_dim,
                    device=self.device,
                )
                self._pending_start = self.total_tokens

    def banks(self) -> tuple[MemoryBank, ...]:
        banks = [bank for level in self._levels for bank in level]
        if self._pending.token_count:
            banks.append(
                MemoryBank(
                    state=self._pending,
                    level=0,
                    start_token=self._pending_start,
                    end_token=self.total_tokens,
                )
            )
        return tuple(sorted(banks, key=lambda bank: bank.start_token))

    def merged_state(self) -> LinearMemoryState:
        merged = LinearMemoryState.empty(
            self.num_kv_heads,
            self.head_dim,
            device=self.device,
        )
        for bank in self.banks():
            merged = merged.merge(bank.state)
        return merged


def read_tiered_linear_memory(
    query: torch.Tensor,
    memory: TieredLinearMemory,
    bank_gate_logits: torch.Tensor | None = None,
    *,
    epsilon: float = 1e-6,
) -> TieredMemoryRead:
    """Read all age banks; optional gates can be learned per bank and head."""
    banks = memory.banks()
    if not banks:
        zeros = torch.zeros_like(query)
        empty = torch.empty(0, query.shape[1], device=query.device)
        return TieredMemoryRead(zeros, empty, empty, banks)
    if query.ndim != 3 or query.shape[0] != 1:
        raise ValueError("query must have shape [1, query_heads, head_dim]")
    if query.shape[1] % memory.num_kv_heads:
        raise ValueError("query_heads must be divisible by memory KV heads")
    if query.shape[2] != memory.head_dim or query.device != memory.device:
        raise ValueError("query must match tiered memory geometry and device")

    query_features = positive_feature(query[0])
    group_size = query.shape[1] // memory.num_kv_heads
    kv_indices = torch.arange(query.shape[1], device=query.device) // group_size
    numerators: list[torch.Tensor] = []
    denominators: list[torch.Tensor] = []
    for bank in banks:
        matrices = bank.state.matrix.index_select(0, kv_indices)
        normalizers = bank.state.normalizer.index_select(0, kv_indices)
        numerators.append(torch.einsum("hf,hfd->hd", query_features, matrices))
        denominators.append(
            torch.einsum("hf,hf->h", query_features, normalizers)
        )
    numerator_stack = torch.stack(numerators)
    denominator_stack = torch.stack(denominators)
    if bank_gate_logits is None:
        weights = torch.ones_like(denominator_stack)
    else:
        logits = bank_gate_logits.to(device=query.device, dtype=torch.float32)
        if logits.ndim == 1 and logits.shape[0] == len(banks):
            logits = logits[:, None].expand_as(denominator_stack)
        if logits.shape != denominator_stack.shape:
            raise ValueError("bank gates must have shape [banks] or [banks, heads]")
        weights = torch.sigmoid(logits)
    weighted_denominators = denominator_stack * weights
    numerator = (numerator_stack * weights.unsqueeze(-1)).sum(dim=0)
    denominator = weighted_denominators.sum(dim=0).clamp_min(epsilon)
    output = (numerator / denominator.unsqueeze(-1)).unsqueeze(0).to(query.dtype)
    return TieredMemoryRead(output, denominator_stack, weights, banks)
