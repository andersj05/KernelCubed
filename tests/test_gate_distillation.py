import tempfile
import unittest
from pathlib import Path

import torch

from decodebench.gate_distillation import (
    CapturedAttentionTrace,
    MemoryAgeGates,
    build_gate_distillation_examples,
    capture_qwen_attention_traces,
    distill_memory_age_gates,
    gate_distillation_loss,
    load_gate_checkpoint,
    save_gate_checkpoint,
    select_target_positions,
)


def _random_trace(
    *,
    layer_idx: int = 0,
    sequence_length: int = 18,
    seed: int = 13,
) -> CapturedAttentionTrace:
    generator = torch.Generator().manual_seed(seed)
    return CapturedAttentionTrace(
        layer_idx=layer_idx,
        query=torch.randn(1, 2, sequence_length, 4, generator=generator),
        key=torch.randn(1, 1, sequence_length, 4, generator=generator),
        value=torch.randn(1, 1, sequence_length, 4, generator=generator),
    )


class MemoryAgeGateTests(unittest.TestCase):
    def test_age_rule_extrapolates_to_unseen_levels(self) -> None:
        gates = MemoryAgeGates(2, 3)
        with torch.no_grad():
            gates.age_gate_intercepts[1].fill_(1.0)
            gates.age_gate_slopes[1].fill_(-0.5)
        logits = gates.bank_logits(1, torch.tensor([0, 2, 20]))
        expected = torch.tensor([[1.0], [0.0], [-9.0]]).expand(3, 3)
        torch.testing.assert_close(logits, expected)

    def test_target_selection_includes_last_available_token(self) -> None:
        positions = select_target_positions(
            30,
            8,
            target_stride=5,
            max_targets=3,
        )
        self.assertEqual(positions[-1], 29)
        self.assertEqual(len(positions), 3)


class GateExampleTests(unittest.TestCase):
    def test_example_partitions_prefix_without_losing_tokens(self) -> None:
        examples = build_gate_distillation_examples(
            [_random_trace()],
            window_tokens=4,
            sink_tokens=1,
            base_chunk_tokens=2,
            target_positions=[8],
        )
        self.assertEqual(len(examples), 1)
        example = examples[0]
        self.assertEqual(example.target_position, 8)
        self.assertEqual(example.memory.total_tokens, 5)
        self.assertEqual(example.query.shape, (1, 2, 4))
        self.assertEqual(example.exact_output.shape, (1, 2, 4))
        self.assertEqual(example.teacher_output.shape, (1, 2, 4))

    def test_loss_backpropagates_into_memory_and_age_gates(self) -> None:
        examples = build_gate_distillation_examples(
            [_random_trace()],
            window_tokens=4,
            sink_tokens=1,
            base_chunk_tokens=2,
            target_positions=[9, 13, 17],
        )
        gates = MemoryAgeGates(
            1,
            2,
            memory_init_logit=0.0,
            age_init_logit=0.0,
            age_init_slope=0.0,
        )
        loss = gate_distillation_loss(gates, examples)
        loss.total.backward()
        self.assertGreater(
            gates.memory_gate_logits.grad.abs().sum().item(),
            0.0,
        )
        self.assertGreater(
            gates.age_gate_slopes.grad.abs().sum().item(),
            0.0,
        )

    def test_optimization_reduces_teacher_loss(self) -> None:
        examples = build_gate_distillation_examples(
            [_random_trace()],
            window_tokens=4,
            sink_tokens=1,
            base_chunk_tokens=2,
            target_positions=[9, 13, 17],
        )
        gates = MemoryAgeGates(1, 2)
        result = distill_memory_age_gates(
            gates,
            examples,
            steps=30,
            learning_rate=0.05,
        )
        self.assertLess(result.final_loss, result.initial_loss)
        self.assertEqual(len(result.loss_history), 31)


class TinyQwenGateCaptureTests(unittest.TestCase):
    def test_capture_train_and_checkpoint_round_trip(self) -> None:
        from transformers import Qwen3Config, Qwen3ForCausalLM

        config = Qwen3Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=128,
        )
        model = Qwen3ForCausalLM(config).eval()
        previous_backend = model.config._attn_implementation
        traces = capture_qwen_attention_traces(
            model,
            torch.arange(1, 13).unsqueeze(0),
        )
        self.assertEqual(model.config._attn_implementation, previous_backend)
        self.assertEqual([trace.layer_idx for trace in traces], [0, 1])
        self.assertEqual(traces[0].query.shape, (1, 4, 12, 8))
        self.assertEqual(traces[0].key.shape, (1, 2, 12, 8))

        examples = build_gate_distillation_examples(
            traces,
            window_tokens=4,
            sink_tokens=1,
            base_chunk_tokens=2,
            target_positions=[8, 11],
        )
        gates = MemoryAgeGates(2, 4)
        result = distill_memory_age_gates(
            gates,
            examples,
            steps=3,
            learning_rate=0.03,
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "gates.pt"
            save_gate_checkpoint(
                checkpoint_path,
                gates,
                result,
                metadata={"purpose": "test"},
            )
            restored, checkpoint = load_gate_checkpoint(checkpoint_path)
        self.assertEqual(checkpoint["metadata"]["purpose"], "test")
        for expected, actual in zip(gates.parameters(), restored.parameters()):
            torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
