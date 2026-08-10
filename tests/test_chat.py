import unittest
from dataclasses import replace

import torch

from kernelcubed.benchmark import ModelSpec
from kernelcubed.chat import (
    GenerationReport,
    InferenceRuntime,
    build_parser,
    custom_decode_incompatibility,
    format_report,
    initial_messages,
    normalize_prompt_ids,
    resolve_dtype,
    sampling_options,
)
from kernelcubed.transformers_backend import BACKEND_NAME, AttentionStats


class ChatTests(unittest.TestCase):
    def test_parser_defaults_to_custom_decode(self) -> None:
        args = build_parser().parse_args([])
        self.assertEqual(args.attention_backend, BACKEND_NAME)
        self.assertEqual(args.max_context, 4096)
        self.assertFalse(args.compile_model)
        self.assertFalse(args.thinking)

    def test_custom_decode_reports_qwen35_geometry_as_incompatible(self) -> None:
        qwen3 = ModelSpec(
            model_type="qwen3",
            num_hidden_layers=28,
            num_attention_heads=16,
            num_key_value_heads=8,
            head_dim=128,
            max_position_embeddings=40960,
        )
        self.assertIsNone(custom_decode_incompatibility(qwen3))

        qwen35 = replace(
            qwen3,
            model_type="qwen3_5_text",
            num_hidden_layers=24,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=256,
            max_position_embeddings=262144,
        )
        reason = custom_decode_incompatibility(qwen35)
        self.assertIn("not been validated", reason)

    def test_compile_uses_fixed_capacity_static_cache_for_exact_sdpa(self) -> None:
        args = build_parser().parse_args(["--compile", "--attention-backend", "sdpa"])

        runtime = InferenceRuntime.from_args(args)
        options = runtime.generation_options()

        self.assertEqual(runtime.state, "warming")
        self.assertEqual(options["cache_implementation"], "static")
        self.assertEqual(options["max_cache_len"], args.max_context)
        self.assertIs(options["compile_config"], runtime.compile_config)

    def test_compile_falls_back_for_custom_attention(self) -> None:
        args = build_parser().parse_args(["--compile"])

        runtime = InferenceRuntime.from_args(args)

        self.assertEqual(runtime.state, "eager-fallback")
        self.assertEqual(runtime.generation_options(), {})
        self.assertIn(
            "requires --attention-backend sdpa",
            runtime.fallback_error,
        )

    def test_greedy_sampling_omits_sampling_parameters(self) -> None:
        self.assertEqual(
            sampling_options(0.0, 0.9),
            {"do_sample": False},
        )

    def test_sampled_generation_includes_temperature_and_top_p(self) -> None:
        self.assertEqual(
            sampling_options(0.7, 0.9),
            {
                "do_sample": True,
                "temperature": 0.7,
                "top_p": 0.9,
            },
        )

    def test_initial_messages_can_disable_system_prompt(self) -> None:
        self.assertEqual(initial_messages(""), [])
        self.assertEqual(
            initial_messages("hello"),
            [{"role": "system", "content": "hello"}],
        )

    def test_dtype_resolution(self) -> None:
        self.assertIs(resolve_dtype("bfloat16"), torch.bfloat16)
        self.assertIs(resolve_dtype("float16"), torch.float16)

    def test_normalizes_transformers_five_batch_encoding(self) -> None:
        self.assertEqual(
            normalize_prompt_ids({"input_ids": [151644, 872, 198]}),
            [151644, 872, 198],
        )

    def test_normalizes_single_batched_tensor(self) -> None:
        encoded = torch.tensor([[1, 2, 3]])
        self.assertEqual(normalize_prompt_ids(encoded), [1, 2, 3])

    def test_report_formats_throughput_and_backend_counts(self) -> None:
        report = GenerationReport(
            text="ok",
            output_tokens=10,
            elapsed_seconds=2.0,
            attention=AttentionStats(
                custom_decode_calls=252,
                sdpa_fallback_calls=28,
            ),
        )
        rendered = format_report(report)
        self.assertIn("5.0 tok/s", rendered)
        self.assertIn("custom decode calls=252", rendered)
        self.assertIn("SDPA fallback calls=28", rendered)


if __name__ == "__main__":
    unittest.main()
