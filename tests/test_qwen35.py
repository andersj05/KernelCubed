import unittest
from types import SimpleNamespace

from decodebench.qwen35 import (
    callable_implementation,
    configure_qwen35_fast_path,
    qwen35_dispatch_metadata,
)


def sample_kernel() -> None:
    return None


class Qwen35Tests(unittest.TestCase):
    def test_invalid_fast_path_mode_is_rejected_before_import(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported"):
            configure_qwen35_fast_path("unknown")

    def test_torch_mode_can_restore_auto_fast_path(self) -> None:
        from transformers.models.qwen3_5 import modeling_qwen3_5

        attributes = (
            "causal_conv1d_fn",
            "causal_conv1d_update",
            "chunk_gated_delta_rule",
            "fused_recurrent_gated_delta_rule",
            "FusedRMSNormGated",
        )
        originals = {name: getattr(modeling_qwen3_5, name) for name in attributes}
        available = bool(modeling_qwen3_5.is_fast_path_available)

        try:
            self.assertEqual(configure_qwen35_fast_path("auto"), available)
            self.assertFalse(configure_qwen35_fast_path("torch"))
            self.assertTrue(
                all(getattr(modeling_qwen3_5, name) is None for name in attributes)
            )
            self.assertEqual(configure_qwen35_fast_path("auto"), available)
            for name, value in originals.items():
                self.assertIs(getattr(modeling_qwen3_5, name), value)
        finally:
            configure_qwen35_fast_path("auto")

    def test_dispatch_metadata_reports_attached_implementations(self) -> None:
        linear_attention = SimpleNamespace(
            norm=sample_kernel,
            causal_conv1d_fn=sample_kernel,
            causal_conv1d_update=sample_kernel,
            chunk_gated_delta_rule=sample_kernel,
            recurrent_gated_delta_rule=sample_kernel,
        )
        model = SimpleNamespace(
            model=SimpleNamespace(
                layers=[
                    SimpleNamespace(linear_attn=linear_attention),
                    SimpleNamespace(self_attn=object()),
                ]
            )
        )

        metadata = qwen35_dispatch_metadata(model)

        self.assertEqual(metadata["linear_layer_count"], 1)
        self.assertEqual(
            metadata["gated_norm"], [callable_implementation(sample_kernel)]
        )
        self.assertEqual(
            metadata["causal_conv1d_fn"],
            [callable_implementation(sample_kernel)],
        )
        self.assertEqual(callable_implementation(None), "none")


if __name__ == "__main__":
    unittest.main()
