import argparse
import unittest

import torch

from decodebench.inference_benchmark import (
    build_parser,
    build_prompt_batch,
    parse_positive_ints,
    summarize_samples,
    tensor_storage_bytes_by_device,
    validate_args,
    verify_repeat_consistency,
)


class InferenceBenchmarkTests(unittest.TestCase):
    def test_positive_integer_list_parser(self) -> None:
        self.assertEqual(parse_positive_ints("1, 2,4"), [1, 2, 4])
        with self.assertRaises(argparse.ArgumentTypeError):
            parse_positive_ints("1,0")

    def test_prompt_batch_has_exact_shape_and_distinct_rows(self) -> None:
        tokenized_prompts = ([4, 5, 6], [7, 8], [9, 10], [11, 12])
        batch = build_prompt_batch(tokenized_prompts, prompt_tokens=8, batch_size=4)

        self.assertEqual(batch.shape, (4, 8))
        self.assertEqual(batch.dtype, torch.long)
        self.assertEqual(len({tuple(row.tolist()) for row in batch}), 4)
        self.assertEqual(batch[0].tolist(), [4, 5, 6, 4, 5, 6, 4, 5])

        with self.assertRaisesRegex(ValueError, "not enough"):
            build_prompt_batch(tokenized_prompts, prompt_tokens=8, batch_size=5)

    def test_tensor_storage_accounting_deduplicates_views(self) -> None:
        tensor = torch.arange(16, dtype=torch.float32)
        totals = tensor_storage_bytes_by_device(
            {"original": tensor, "view": tensor.view(4, 4)}
        )

        self.assertEqual(totals, {"cpu": tensor.untyped_storage().nbytes()})

    def test_sample_summary_reports_latency_and_peak_memory(self) -> None:
        samples = [
            {
                "wall_seconds": 2.0,
                "ttft_seconds": 0.5,
                "inter_token_seconds": [0.1, 0.2],
                "aggregate_output_tokens_per_second": 8.0,
                "gpu_peak_allocated_bytes": 100,
                "gpu_peak_reserved_bytes": 200,
            },
            {
                "wall_seconds": 4.0,
                "ttft_seconds": 1.0,
                "inter_token_seconds": [0.3, 0.4],
                "aggregate_output_tokens_per_second": 4.0,
                "gpu_peak_allocated_bytes": 300,
                "gpu_peak_reserved_bytes": 400,
            },
        ]

        summary = summarize_samples(samples)

        self.assertEqual(summary["median_wall_seconds"], 3.0)
        self.assertEqual(summary["median_ttft_seconds"], 0.75)
        self.assertAlmostEqual(summary["median_itl_seconds"], 0.25)
        self.assertEqual(summary["median_aggregate_output_tokens_per_second"], 6.0)
        self.assertEqual(summary["p95_gpu_peak_allocated_bytes"], 290)

    def test_repeat_consistency_checks_every_measured_output(self) -> None:
        reference = torch.tensor([[1, 2], [3, 4]])
        changed = reference.clone()
        changed[1, 1] = 99

        matching = verify_repeat_consistency([reference, reference.clone()])
        mismatch = verify_repeat_consistency([reference, reference.clone(), changed])

        self.assertTrue(matching["matches"])
        self.assertFalse(mismatch["matches"])
        self.assertEqual(mismatch["mismatched_repeats"], [2])
        self.assertEqual(mismatch["mismatch_details"][0]["row"], 1)
        self.assertEqual(mismatch["mismatch_details"][0]["first_difference"], 1)
        with self.assertRaisesRegex(ValueError, "at least one"):
            verify_repeat_consistency([])

    def test_compile_requires_static_cache(self) -> None:
        args = build_parser().parse_args(["--compile"])
        with self.assertRaisesRegex(ValueError, "static cache"):
            validate_args(args)

        args.cache_implementation = "static"
        validate_args(args)

    def test_qwen35_fast_path_control_is_explicit(self) -> None:
        parser = build_parser()
        self.assertEqual(parser.parse_args([]).qwen35_fast_path, "auto")
        self.assertEqual(
            parser.parse_args(["--qwen35-fast-path", "torch"]).qwen35_fast_path,
            "torch",
        )


if __name__ == "__main__":
    unittest.main()
