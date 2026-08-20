import unittest

import torch
import torch.nn.functional as F

from decodebench.decode_attention import (
    clear_decode_workspaces,
    decode_attention,
    decode_attention_ring,
    get_decode_workspace,
    validate_decode_inputs,
)


class DecodeAttentionContractTests(unittest.TestCase):
    def test_rejects_wrong_head_dimension_before_build(self) -> None:
        query = torch.empty(1, 16, 64)
        cache = torch.empty(8, 8, 64)
        with self.assertRaisesRegex(ValueError, "128"):
            validate_decode_inputs(query, cache, cache)

    def test_rejects_non_grouped_head_count_before_build(self) -> None:
        query = torch.empty(1, 15, 128, dtype=torch.float16)
        cache = torch.empty(8, 8, 128, dtype=torch.float16)
        with self.assertRaisesRegex(ValueError, "divisible"):
            validate_decode_inputs(query, cache, cache)

    def test_rejects_non_qwen_group_size_before_build(self) -> None:
        query = torch.empty(1, 24, 128, dtype=torch.float16)
        cache = torch.empty(8, 8, 128, dtype=torch.float16)
        with self.assertRaisesRegex(ValueError, "two query heads"):
            validate_decode_inputs(query, cache, cache)

    def test_workspace_requires_cuda(self) -> None:
        with self.assertRaisesRegex(ValueError, "CUDA"):
            get_decode_workspace(torch.empty(1, 16, 128))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class DecodeAttentionCudaTests(unittest.TestCase):
    def assert_matches_sdpa(
        self,
        sequence_length: int,
        dtype: torch.dtype = torch.bfloat16,
        strided_cache: bool = False,
    ) -> None:
        generator = torch.Generator(device="cuda").manual_seed(sequence_length)
        query = torch.randn(
            1,
            16,
            128,
            device="cuda",
            dtype=dtype,
            generator=generator,
        )
        key = torch.randn(
            sequence_length,
            8,
            128,
            device="cuda",
            dtype=dtype,
            generator=generator,
        )
        value = torch.randn(
            sequence_length,
            8,
            128,
            device="cuda",
            dtype=dtype,
            generator=generator,
        )
        if strided_cache:
            key = key.transpose(0, 1).contiguous().transpose(0, 1)
            value = value.transpose(0, 1).contiguous().transpose(0, 1)
            self.assertFalse(key.is_contiguous())

        expected = (
            F.scaled_dot_product_attention(
                query.transpose(0, 1).unsqueeze(0),
                key.transpose(0, 1).unsqueeze(0),
                value.transpose(0, 1).unsqueeze(0),
                dropout_p=0.0,
                enable_gqa=True,
            )
            .squeeze(0)
            .transpose(0, 1)
        )
        actual = decode_attention(query, key, value)
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)

    def test_direct_bfloat16_matches_sdpa(self) -> None:
        self.assert_matches_sdpa(37)

    def test_direct_float16_matches_sdpa(self) -> None:
        self.assert_matches_sdpa(37, torch.float16)

    def test_direct_strided_cache_matches_sdpa(self) -> None:
        self.assert_matches_sdpa(37, strided_cache=True)

    def test_split_bfloat16_matches_sdpa(self) -> None:
        self.assert_matches_sdpa(769)

    def test_split_float16_matches_sdpa(self) -> None:
        self.assert_matches_sdpa(769, torch.float16)

    def test_split_strided_cache_matches_sdpa(self) -> None:
        self.assert_matches_sdpa(769, strided_cache=True)

    def test_ring_cache_matches_logical_sdpa_order(self) -> None:
        sequence_length = 37
        sink_tokens = 3
        recent_start = 11
        generator = torch.Generator(device="cuda").manual_seed(913)
        query = torch.randn(
            1,
            16,
            128,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        logical_key = torch.randn(
            sequence_length,
            8,
            128,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        logical_value = torch.randn(
            logical_key.shape,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        physical_key = torch.empty_like(logical_key)
        physical_value = torch.empty_like(logical_value)
        physical_key[:sink_tokens].copy_(logical_key[:sink_tokens])
        physical_value[:sink_tokens].copy_(logical_value[:sink_tokens])
        recent_capacity = sequence_length - sink_tokens
        for logical_index in range(sink_tokens, sequence_length):
            physical_index = (
                sink_tokens
                + (recent_start + logical_index - sink_tokens) % recent_capacity
            )
            physical_key[physical_index].copy_(logical_key[logical_index])
            physical_value[physical_index].copy_(logical_value[logical_index])

        expected = (
            F.scaled_dot_product_attention(
                query.transpose(0, 1).unsqueeze(0),
                logical_key.transpose(0, 1).unsqueeze(0),
                logical_value.transpose(0, 1).unsqueeze(0),
                dropout_p=0.0,
                enable_gqa=True,
            )
            .squeeze(0)
            .transpose(0, 1)
        )
        actual = decode_attention_ring(
            query,
            physical_key,
            physical_value,
            sequence_length=sequence_length,
            sink_tokens=sink_tokens,
            recent_start=recent_start,
        )
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)

    def test_ring_custom_op_is_fullgraph_compileable(self) -> None:
        generator = torch.Generator(device="cuda").manual_seed(191)
        query = torch.randn(
            1,
            16,
            128,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        key = torch.randn(
            16,
            8,
            128,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        value = torch.randn(
            key.shape,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        workspace = get_decode_workspace(query)

        def run(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
        ) -> torch.Tensor:
            return decode_attention_ring(
                q,
                k,
                v,
                sequence_length=16,
                sink_tokens=2,
                recent_start=5,
                workspace=workspace,
            )

        expected = run(query, key, value)
        compiled = torch.compile(
            run,
            backend="eager",
            fullgraph=True,
        )
        actual = compiled(query, key, value)

        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)

    def test_workspace_is_reused_on_same_stream(self) -> None:
        clear_decode_workspaces()
        query = torch.empty(
            1,
            16,
            128,
            device="cuda",
            dtype=torch.bfloat16,
        )
        first = get_decode_workspace(query)
        second = get_decode_workspace(query)
        self.assertIs(first, second)
        self.assertEqual(first.shape, (64, 16, 130))


if __name__ == "__main__":
    unittest.main()
