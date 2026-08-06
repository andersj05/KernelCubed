"""CUDA-native log-structured storage for tiered recurrent memory."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .hybrid_attention import LinearMemoryState, MemoryBank
from .hybrid_cuda import update_linear_memory_cuda


@dataclass(frozen=True)
class _PoolBank:
    slot: int
    level: int
    start_token: int
    end_token: int


class CudaTieredLinearMemory:
    """Dynamically growing CUDA bank pool with stable in-pool state updates."""

    def __init__(
        self,
        num_kv_heads: int,
        head_dim: int,
        *,
        base_chunk_tokens: int = 128,
        banks_per_level: int = 2,
        device: torch.device | str,
        initial_capacity: int = 4,
    ) -> None:
        if num_kv_heads < 1 or head_dim != 128:
            raise ValueError("CUDA tiered memory requires KV heads and head_dim=128")
        if base_chunk_tokens < 1 or banks_per_level < 1:
            raise ValueError("chunk size and banks per level must be positive")
        if initial_capacity < 2:
            raise ValueError("initial capacity must be at least two")
        resolved_device = torch.device(device)
        if resolved_device.type != "cuda":
            raise ValueError("CUDA tiered memory requires a CUDA device")
        if resolved_device.index is None:
            resolved_device = torch.device("cuda", torch.cuda.current_device())

        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.base_chunk_tokens = base_chunk_tokens
        self.banks_per_level = banks_per_level
        self.device = resolved_device
        self.matrices = torch.zeros(
            initial_capacity,
            num_kv_heads,
            head_dim,
            head_dim,
            dtype=torch.float32,
            device=self.device,
        )
        self.normalizers = torch.zeros(
            initial_capacity,
            num_kv_heads,
            head_dim,
            dtype=torch.float32,
            device=self.device,
        )
        self._levels: list[list[_PoolBank]] = []
        self._free_slots = list(range(initial_capacity - 1, -1, -1))
        self._pending_slot = self._allocate_slot()
        self._pending_tokens = 0
        self._pending_start = 0
        self.total_tokens = 0
        self._active_slots_buffer = torch.empty(
            initial_capacity, dtype=torch.int32, device=self.device
        )
        self._active_levels_buffer = torch.empty(
            initial_capacity, dtype=torch.long, device=self.device
        )
        self._partial_workspaces: dict[int, torch.Tensor] = {}
        self._zero_bank_logits: dict[int, torch.Tensor] = {}
        self._default_memory_logits: dict[tuple[int, float], torch.Tensor] = {}

    @property
    def capacity(self) -> int:
        return self.matrices.shape[0]

    @property
    def num_banks(self) -> int:
        return sum(len(level) for level in self._levels) + (
            1 if self._pending_tokens else 0
        )

    @property
    def active_slots(self) -> torch.Tensor:
        return self._active_slots_buffer[: self.num_banks]

    @property
    def active_levels(self) -> torch.Tensor:
        return self._active_levels_buffer[: self.num_banks]

    def _grow(self) -> None:
        old_capacity = self.capacity
        new_capacity = max(old_capacity + 1, old_capacity * 2)
        matrices = torch.zeros(
            new_capacity,
            self.num_kv_heads,
            self.head_dim,
            self.head_dim,
            dtype=torch.float32,
            device=self.device,
        )
        normalizers = torch.zeros(
            new_capacity,
            self.num_kv_heads,
            self.head_dim,
            dtype=torch.float32,
            device=self.device,
        )
        matrices[:old_capacity].copy_(self.matrices)
        normalizers[:old_capacity].copy_(self.normalizers)
        self.matrices = matrices
        self.normalizers = normalizers
        self._free_slots.extend(
            range(new_capacity - 1, old_capacity - 1, -1)
        )
        self._active_slots_buffer = torch.empty(
            new_capacity, dtype=torch.int32, device=self.device
        )
        self._active_levels_buffer = torch.empty(
            new_capacity, dtype=torch.long, device=self.device
        )
        self._partial_workspaces.clear()
        self._zero_bank_logits.clear()

    def _allocate_slot(self) -> int:
        if not self._free_slots:
            self._grow()
        slot = self._free_slots.pop()
        self.matrices[slot].zero_()
        self.normalizers[slot].zero_()
        return slot

    def _release_slot(self, slot: int) -> None:
        self._free_slots.append(slot)

    def _add_bank(self, bank: _PoolBank) -> None:
        while len(self._levels) <= bank.level:
            self._levels.append([])
        level = self._levels[bank.level]
        level.append(bank)
        if len(level) <= self.banks_per_level:
            return

        first = level.pop(0)
        second = level.pop(0)
        self.matrices[first.slot].add_(self.matrices[second.slot])
        self.normalizers[first.slot].add_(self.normalizers[second.slot])
        self._release_slot(second.slot)
        self._add_bank(
            _PoolBank(
                slot=first.slot,
                level=bank.level + 1,
                start_token=first.start_token,
                end_token=second.end_token,
            )
        )

    def _ordered_banks(self) -> tuple[_PoolBank, ...]:
        banks = [bank for level in self._levels for bank in level]
        if self._pending_tokens:
            banks.append(
                _PoolBank(
                    slot=self._pending_slot,
                    level=0,
                    start_token=self._pending_start,
                    end_token=self.total_tokens,
                )
            )
        return tuple(sorted(banks, key=lambda bank: bank.start_token))

    def _refresh_active_metadata(self) -> None:
        banks = self._ordered_banks()
        if not banks:
            return
        slots = torch.tensor(
            [bank.slot for bank in banks],
            dtype=torch.int32,
            device=self.device,
        )
        levels = torch.tensor(
            [bank.level for bank in banks],
            dtype=torch.long,
            device=self.device,
        )
        self._active_slots_buffer[: len(banks)].copy_(slots)
        self._active_levels_buffer[: len(banks)].copy_(levels)

    def append(self, key: torch.Tensor, value: torch.Tensor) -> None:
        if key.ndim != 3 or key.shape[1:] != (
            self.num_kv_heads,
            self.head_dim,
        ):
            raise ValueError("key must have shape [tokens, kv_heads, 128]")
        if value.shape != key.shape:
            raise ValueError("value must have the same shape as key")
        if key.dtype not in (torch.float16, torch.bfloat16):
            raise TypeError("CUDA tiered-memory K/V must be float16 or bfloat16")
        if value.dtype != key.dtype:
            raise TypeError("key and value dtypes must match")
        if (
            not key.is_cuda
            or not value.is_cuda
            or key.device != self.device
            or value.device != self.device
        ):
            raise ValueError("K/V and tiered memory must share one CUDA device")
        if key.shape[0] == 0:
            return

        cursor = 0
        structure_changed = self._pending_tokens == 0
        while cursor < key.shape[0]:
            room = self.base_chunk_tokens - self._pending_tokens
            take = min(room, key.shape[0] - cursor)
            key_chunk = key[cursor : cursor + take].contiguous()
            value_chunk = value[cursor : cursor + take].contiguous()
            state = LinearMemoryState(
                self.matrices[self._pending_slot],
                self.normalizers[self._pending_slot],
                self._pending_tokens,
            )
            update_linear_memory_cuda(state, key_chunk, value_chunk)
            self._pending_tokens += take
            self.total_tokens += take
            cursor += take

            if self._pending_tokens == self.base_chunk_tokens:
                completed_slot = self._pending_slot
                self._add_bank(
                    _PoolBank(
                        slot=completed_slot,
                        level=0,
                        start_token=self._pending_start,
                        end_token=self.total_tokens,
                    )
                )
                self._pending_slot = self._allocate_slot()
                self._pending_tokens = 0
                self._pending_start = self.total_tokens
                structure_changed = True

        if structure_changed:
            self._refresh_active_metadata()

    def banks(self) -> tuple[MemoryBank, ...]:
        return tuple(
            MemoryBank(
                state=LinearMemoryState(
                    self.matrices[bank.slot],
                    self.normalizers[bank.slot],
                    bank.end_token - bank.start_token,
                ),
                level=bank.level,
                start_token=bank.start_token,
                end_token=bank.end_token,
            )
            for bank in self._ordered_banks()
        )

    def merged_state(self) -> LinearMemoryState:
        matrix = torch.zeros(
            self.num_kv_heads,
            self.head_dim,
            self.head_dim,
            dtype=torch.float32,
            device=self.device,
        )
        normalizer = torch.zeros(
            self.num_kv_heads,
            self.head_dim,
            dtype=torch.float32,
            device=self.device,
        )
        for bank in self._ordered_banks():
            matrix.add_(self.matrices[bank.slot])
            normalizer.add_(self.normalizers[bank.slot])
        return LinearMemoryState(matrix, normalizer, self.total_tokens)

    def partial_workspace(self, query_heads: int) -> torch.Tensor:
        if query_heads < 1 or query_heads % self.num_kv_heads:
            raise ValueError("query heads must be divisible by memory KV heads")
        workspace = self._partial_workspaces.get(query_heads)
        if workspace is None or workspace.shape[0] != self.capacity:
            workspace = torch.empty(
                self.capacity,
                query_heads,
                self.head_dim + 1,
                dtype=torch.float32,
                device=self.device,
            )
            self._partial_workspaces[query_heads] = workspace
        return workspace

    def ungated_bank_logits(self, query_heads: int) -> torch.Tensor:
        logits = self._zero_bank_logits.get(query_heads)
        if logits is None or logits.shape[0] != self.capacity:
            logits = torch.zeros(
                self.capacity,
                query_heads,
                dtype=torch.float32,
                device=self.device,
            )
            self._zero_bank_logits[query_heads] = logits
        return logits[: self.num_banks]

    def default_memory_logits(
        self,
        query_heads: int,
        value: float,
    ) -> torch.Tensor:
        key = (query_heads, float(value))
        logits = self._default_memory_logits.get(key)
        if logits is None:
            logits = torch.full(
                (query_heads,),
                value,
                dtype=torch.float32,
                device=self.device,
            )
            self._default_memory_logits[key] = logits
        return logits
