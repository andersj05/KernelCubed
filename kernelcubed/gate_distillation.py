"""Distill hybrid memory and age gates from full softmax attention traces."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
import torch.nn.functional as F

from .hybrid_attention import (
    TieredLinearMemory,
    exact_window_decode,
    read_tiered_linear_memory,
)


CAPTURE_BACKEND_NAME = "kernelcubed-gate-teacher"
TRACE_COLLECTOR_ATTRIBUTE = "_kernelcubed_gate_trace_collector"


class MemoryAgeGates(torch.nn.Module):
    """Per-layer/head local-memory gate plus extrapolating age-bank gates."""

    def __init__(
        self,
        num_layers: int,
        num_query_heads: int,
        *,
        memory_init_logit: float = -2.0,
        age_init_logit: float = 2.0,
        age_init_slope: float = -0.25,
    ) -> None:
        super().__init__()
        if num_layers < 1 or num_query_heads < 1:
            raise ValueError("layer and query-head counts must be positive")
        self.num_layers = num_layers
        self.num_query_heads = num_query_heads
        shape = (num_layers, num_query_heads)
        self.memory_gate_logits = torch.nn.Parameter(
            torch.full(shape, memory_init_logit, dtype=torch.float32)
        )
        self.age_gate_intercepts = torch.nn.Parameter(
            torch.full(shape, age_init_logit, dtype=torch.float32)
        )
        self.age_gate_slopes = torch.nn.Parameter(
            torch.full(shape, age_init_slope, dtype=torch.float32)
        )

    def _validate_layer(self, layer_idx: int) -> None:
        if not 0 <= layer_idx < self.num_layers:
            raise IndexError(f"layer index {layer_idx} is out of range")

    def memory_logits(self, layer_idx: int) -> torch.Tensor:
        self._validate_layer(layer_idx)
        return self.memory_gate_logits[layer_idx]

    def bank_logits(
        self,
        layer_idx: int,
        levels: torch.Tensor,
    ) -> torch.Tensor:
        """Return [banks, heads] logits for arbitrary future hierarchy levels."""
        self._validate_layer(layer_idx)
        if levels.ndim != 1:
            raise ValueError("bank levels must be a one-dimensional tensor")
        level_values = levels.to(
            device=self.age_gate_intercepts.device,
            dtype=torch.float32,
        ).unsqueeze(-1)
        return (
            self.age_gate_intercepts[layer_idx].unsqueeze(0)
            + level_values * self.age_gate_slopes[layer_idx].unsqueeze(0)
        )

    def checkpoint_config(self) -> dict[str, int]:
        return {
            "num_layers": self.num_layers,
            "num_query_heads": self.num_query_heads,
        }


@dataclass(frozen=True)
class CapturedAttentionTrace:
    layer_idx: int
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor

    @property
    def sequence_length(self) -> int:
        return self.query.shape[-2]

    def validate(self) -> None:
        if self.query.ndim != 4 or self.key.ndim != 4:
            raise ValueError("captured Q/K/V must have four dimensions")
        if self.query.shape[0] != 1 or self.key.shape[0] != 1:
            raise ValueError("gate distillation currently supports batch size one")
        if self.value.shape != self.key.shape:
            raise ValueError("captured key and value shapes must match")
        if self.query.shape[-2:] != (
            self.key.shape[-2],
            self.key.shape[-1],
        ):
            raise ValueError("captured Q/K/V sequence and head dimensions must match")
        if self.query.shape[1] % self.key.shape[1]:
            raise ValueError("query heads must be divisible by KV heads")
        if self.query.device != self.key.device or self.key.device != self.value.device:
            raise ValueError("captured Q/K/V must share one device")
        if self.query.dtype != self.key.dtype or self.key.dtype != self.value.dtype:
            raise ValueError("captured Q/K/V must share one dtype")


class AttentionTraceCollector:
    """Collector attached to attention modules while the teacher runs."""

    def __init__(
        self,
        *,
        layer_indices: Iterable[int] | None = None,
        storage_device: torch.device | str | None = None,
    ) -> None:
        self.layer_indices = None if layer_indices is None else frozenset(layer_indices)
        self.storage_device = None if storage_device is None else torch.device(storage_device)
        self.traces: dict[int, CapturedAttentionTrace] = {}

    def capture(
        self,
        module: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        layer_idx = int(module.layer_idx)
        if self.layer_indices is not None and layer_idx not in self.layer_indices:
            return

        def store(tensor: torch.Tensor) -> torch.Tensor:
            target = tensor.detach()
            if self.storage_device is not None:
                target = target.to(self.storage_device)
            return target.contiguous()

        trace = CapturedAttentionTrace(
            layer_idx=layer_idx,
            query=store(query),
            key=store(key),
            value=store(value),
        )
        trace.validate()
        self.traces[layer_idx] = trace


def gate_teacher_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    collector = getattr(module, TRACE_COLLECTOR_ATTRIBUTE, None)
    if isinstance(collector, AttentionTraceCollector):
        collector.capture(module, query, key, value)
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    return sdpa_attention_forward(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=dropout,
        scaling=scaling,
        **kwargs,
    )


def register_gate_teacher_backend() -> str:
    from transformers.modeling_utils import AttentionInterface

    AttentionInterface.register(
        CAPTURE_BACKEND_NAME,
        gate_teacher_attention_forward,
    )
    return CAPTURE_BACKEND_NAME


def _decoder_layers(model: torch.nn.Module) -> Sequence[torch.nn.Module]:
    decoder = getattr(model, "model", model)
    layers = getattr(decoder, "layers", None)
    if layers is None:
        raise TypeError("expected a decoder model exposing model.layers or layers")
    return layers


def capture_qwen_attention_traces(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    *,
    layer_indices: Iterable[int] | None = None,
    storage_device: torch.device | str | None = None,
) -> tuple[CapturedAttentionTrace, ...]:
    """Run an unmodified full-attention teacher and retain its post-RoPE Q/K/V."""
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("trace capture requires unpadded batch-one input IDs")
    if input_ids.shape[1] < 2:
        raise ValueError("trace capture requires at least two tokens")

    register_gate_teacher_backend()
    collector = AttentionTraceCollector(
        layer_indices=layer_indices,
        storage_device=storage_device,
    )
    layers = _decoder_layers(model)
    for layer in layers:
        setattr(layer.self_attn, TRACE_COLLECTOR_ATTRIBUTE, collector)

    previous_backend = model.config._attn_implementation
    was_training = model.training
    model.config._attn_implementation = CAPTURE_BACKEND_NAME
    model.eval()
    decoder = getattr(model, "model", model)
    try:
        with torch.inference_mode():
            decoder(input_ids=input_ids, use_cache=False)
    finally:
        model.config._attn_implementation = previous_backend
        model.train(was_training)
        for layer in layers:
            if getattr(layer.self_attn, TRACE_COLLECTOR_ATTRIBUTE, None) is collector:
                delattr(layer.self_attn, TRACE_COLLECTOR_ATTRIBUTE)

    traces = tuple(collector.traces[index] for index in sorted(collector.traces))
    expected = len(layers) if collector.layer_indices is None else len(collector.layer_indices)
    if len(traces) != expected:
        raise RuntimeError(f"captured {len(traces)} attention layers, expected {expected}")
    return traces


@dataclass(frozen=True)
class GateDistillationExample:
    layer_idx: int
    target_position: int
    query: torch.Tensor
    teacher_output: torch.Tensor
    exact_output: torch.Tensor
    memory: TieredLinearMemory


def select_target_positions(
    sequence_length: int,
    window_tokens: int,
    *,
    target_stride: int = 16,
    max_targets: int | None = 8,
) -> tuple[int, ...]:
    if window_tokens < 1 or sequence_length <= window_tokens:
        raise ValueError("sequence must be longer than the exact window")
    if target_stride < 1:
        raise ValueError("target_stride must be positive")
    positions = list(range(window_tokens, sequence_length, target_stride))
    if positions[-1] != sequence_length - 1:
        positions.append(sequence_length - 1)
    if max_targets is not None and len(positions) > max_targets:
        if max_targets < 1:
            raise ValueError("max_targets must be positive")
        selected = torch.linspace(0, len(positions) - 1, max_targets)
        positions = [positions[round(index.item())] for index in selected]
    return tuple(dict.fromkeys(positions))


def build_gate_distillation_examples(
    traces: Sequence[CapturedAttentionTrace],
    *,
    window_tokens: int,
    sink_tokens: int,
    base_chunk_tokens: int = 128,
    banks_per_level: int = 2,
    target_positions: Sequence[int] | None = None,
    target_stride: int = 16,
    max_targets_per_layer: int | None = 8,
) -> tuple[GateDistillationExample, ...]:
    if not 0 <= sink_tokens < window_tokens:
        raise ValueError("sink_tokens must be in [0, window_tokens)")
    if not traces:
        raise ValueError("at least one teacher trace is required")
    examples: list[GateDistillationExample] = []
    recent_capacity = window_tokens - sink_tokens

    with torch.no_grad():
        for trace in traces:
            trace.validate()
            positions = (
                tuple(target_positions)
                if target_positions is not None
                else select_target_positions(
                    trace.sequence_length,
                    window_tokens,
                    target_stride=target_stride,
                    max_targets=max_targets_per_layer,
                )
            )
            query_nhd = trace.query[0].transpose(0, 1)
            key_nhd = trace.key[0].transpose(0, 1)
            value_nhd = trace.value[0].transpose(0, 1)
            for target_position in positions:
                if not window_tokens <= target_position < trace.sequence_length:
                    raise ValueError(
                        f"target {target_position} must be within "
                        f"[{window_tokens}, {trace.sequence_length})"
                    )
                prefix_length = target_position + 1
                recent_start = max(sink_tokens, prefix_length - recent_capacity)
                sink_indices = torch.arange(
                    min(sink_tokens, prefix_length),
                    device=key_nhd.device,
                )
                recent_indices = torch.arange(
                    recent_start,
                    prefix_length,
                    device=key_nhd.device,
                )
                exact_indices = torch.cat((sink_indices, recent_indices))
                query = query_nhd[target_position : target_position + 1]
                teacher_output = exact_window_decode(
                    query,
                    key_nhd[:prefix_length],
                    value_nhd[:prefix_length],
                )
                exact_output = exact_window_decode(
                    query,
                    key_nhd.index_select(0, exact_indices),
                    value_nhd.index_select(0, exact_indices),
                )
                memory = TieredLinearMemory(
                    trace.key.shape[1],
                    trace.key.shape[-1],
                    base_chunk_tokens=base_chunk_tokens,
                    banks_per_level=banks_per_level,
                    device=trace.key.device,
                )
                memory.append(
                    key_nhd[sink_tokens:recent_start],
                    value_nhd[sink_tokens:recent_start],
                )
                if memory.total_tokens < 1:
                    raise RuntimeError("distillation example contains no compressed tokens")
                examples.append(
                    GateDistillationExample(
                        layer_idx=trace.layer_idx,
                        target_position=target_position,
                        query=query,
                        teacher_output=teacher_output,
                        exact_output=exact_output,
                        memory=memory,
                    )
                )
    return tuple(examples)


@dataclass(frozen=True)
class GateLoss:
    total: torch.Tensor
    mse: torch.Tensor
    cosine_distance: torch.Tensor


def gate_distillation_loss(
    gates: MemoryAgeGates,
    examples: Sequence[GateDistillationExample],
    *,
    cosine_weight: float = 0.1,
) -> GateLoss:
    if not examples:
        raise ValueError("at least one distillation example is required")
    if cosine_weight < 0:
        raise ValueError("cosine_weight must be non-negative")
    mse_terms: list[torch.Tensor] = []
    cosine_terms: list[torch.Tensor] = []
    for example in examples:
        banks = example.memory.banks()
        levels = torch.tensor(
            [bank.level for bank in banks],
            dtype=torch.long,
            device=example.query.device,
        )
        age_logits = gates.bank_logits(example.layer_idx, levels)
        recalled = read_tiered_linear_memory(
            example.query,
            example.memory,
            age_logits,
        ).output
        memory_weight = torch.sigmoid(
            gates.memory_logits(example.layer_idx)
        ).view(1, -1, 1)
        student = torch.lerp(
            example.exact_output.float(),
            recalled.float(),
            memory_weight,
        )
        teacher = example.teacher_output.float()
        mse_terms.append(F.mse_loss(student, teacher))
        cosine_terms.append(
            1.0
            - F.cosine_similarity(
                student.reshape(-1, student.shape[-1]),
                teacher.reshape(-1, teacher.shape[-1]),
                dim=-1,
            ).mean()
        )
    mse = torch.stack(mse_terms).mean()
    cosine_distance = torch.stack(cosine_terms).mean()
    return GateLoss(
        total=mse + cosine_weight * cosine_distance,
        mse=mse,
        cosine_distance=cosine_distance,
    )


@dataclass(frozen=True)
class GateDistillationResult:
    examples: int
    steps: int
    learning_rate: float
    cosine_weight: float
    initial_loss: float
    final_loss: float
    final_mse: float
    final_cosine_distance: float
    loss_history: tuple[float, ...]


def distill_memory_age_gates(
    gates: MemoryAgeGates,
    examples: Sequence[GateDistillationExample],
    *,
    steps: int = 200,
    learning_rate: float = 0.03,
    cosine_weight: float = 0.1,
    max_grad_norm: float = 1.0,
) -> GateDistillationResult:
    """Optimize only gate parameters against full-attention teacher outputs."""
    if steps < 1:
        raise ValueError("steps must be positive")
    if learning_rate <= 0 or max_grad_norm <= 0:
        raise ValueError("learning rate and gradient norm must be positive")
    optimizer = torch.optim.AdamW(gates.parameters(), lr=learning_rate)
    with torch.no_grad():
        initial = gate_distillation_loss(
            gates,
            examples,
            cosine_weight=cosine_weight,
        )
    history = [float(initial.total)]
    final = initial
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        final = gate_distillation_loss(
            gates,
            examples,
            cosine_weight=cosine_weight,
        )
        if not torch.isfinite(final.total):
            raise FloatingPointError("gate distillation loss became non-finite")
        final.total.backward()
        torch.nn.utils.clip_grad_norm_(gates.parameters(), max_grad_norm)
        optimizer.step()
        with torch.no_grad():
            measured = gate_distillation_loss(
                gates,
                examples,
                cosine_weight=cosine_weight,
            )
        history.append(float(measured.total))
        final = measured
    return GateDistillationResult(
        examples=len(examples),
        steps=steps,
        learning_rate=learning_rate,
        cosine_weight=cosine_weight,
        initial_loss=history[0],
        final_loss=history[-1],
        final_mse=float(final.mse),
        final_cosine_distance=float(final.cosine_distance),
        loss_history=tuple(history),
    )


def save_gate_checkpoint(
    path: str | Path,
    gates: MemoryAgeGates,
    result: GateDistillationResult,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    state_dict = {
        name: tensor.detach().cpu()
        for name, tensor in gates.state_dict().items()
    }
    torch.save(
        {
            "format_version": 1,
            "gate_config": gates.checkpoint_config(),
            "state_dict": state_dict,
            "result": asdict(result),
            "metadata": metadata or {},
        },
        output,
    )
    return output


def load_gate_checkpoint(
    path: str | Path,
    *,
    map_location: torch.device | str = "cpu",
) -> tuple[MemoryAgeGates, dict[str, Any]]:
    checkpoint = torch.load(
        Path(path),
        map_location=map_location,
        weights_only=True,
    )
    if checkpoint.get("format_version") != 1:
        raise ValueError("unsupported gate checkpoint format")
    gates = MemoryAgeGates(**checkpoint["gate_config"])
    gates.load_state_dict(checkpoint["state_dict"])
    gates.to(map_location)
    return gates, checkpoint


def _parse_layers(value: str | None) -> tuple[int, ...] | None:
    if value is None:
        return None
    layers = tuple(int(item) for item in value.split(",") if item.strip())
    if not layers:
        raise argparse.ArgumentTypeError("at least one layer index is required")
    return layers


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Distill KernelCubed memory and age gates from Qwen attention",
    )
    parser.add_argument("--model", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--text-file")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-input-tokens", type=int, default=512)
    parser.add_argument("--window-tokens", type=int, default=128)
    parser.add_argument("--sink-tokens", type=int, default=4)
    parser.add_argument("--base-chunk-tokens", type=int, default=32)
    parser.add_argument("--banks-per-level", type=int, default=2)
    parser.add_argument("--target-stride", type=int, default=32)
    parser.add_argument("--max-targets-per-layer", type=int, default=4)
    parser.add_argument("--layers", default=None)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--cosine-weight", type=float, default=0.1)
    parser.add_argument("--local-files-only", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        local_files_only=args.local_files_only,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype="auto",
        local_files_only=args.local_files_only,
    ).to(device)
    text = (
        args.text
        if args.text is not None
        else Path(args.text_file).read_text(encoding="utf-8")
    )
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=args.max_input_tokens,
    )
    input_ids = encoded["input_ids"].to(device)
    layer_indices = _parse_layers(args.layers)
    traces = capture_qwen_attention_traces(
        model,
        input_ids,
        layer_indices=layer_indices,
    )
    examples = build_gate_distillation_examples(
        traces,
        window_tokens=args.window_tokens,
        sink_tokens=args.sink_tokens,
        base_chunk_tokens=args.base_chunk_tokens,
        banks_per_level=args.banks_per_level,
        target_stride=args.target_stride,
        max_targets_per_layer=args.max_targets_per_layer,
    )
    gates = MemoryAgeGates(
        model.config.num_hidden_layers,
        model.config.num_attention_heads,
    ).to(device)
    result = distill_memory_age_gates(
        gates,
        examples,
        steps=args.steps,
        learning_rate=args.learning_rate,
        cosine_weight=args.cosine_weight,
    )
    save_gate_checkpoint(
        args.output,
        gates,
        result,
        metadata={
            "model": args.model,
            "sequence_length": input_ids.shape[1],
            "window_tokens": args.window_tokens,
            "sink_tokens": args.sink_tokens,
            "base_chunk_tokens": args.base_chunk_tokens,
            "banks_per_level": args.banks_per_level,
            "layers": list(layer_indices) if layer_indices is not None else "all",
        },
    )
    summary = asdict(result)
    summary["output"] = str(args.output)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
