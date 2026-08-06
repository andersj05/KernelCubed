import unittest

import torch

from kernelcubed.hybrid_attention import (
    LinearMemoryState,
    linear_memory_read,
)
from kernelcubed.hybrid_cuda import (
    read_linear_memory_cuda,
    update_linear_memory_cuda,
)


class HybridCudaContractTests(unittest.TestCase):
    def test_update_rejects_cpu_state_before_build(self) -> None:
        state = LinearMemoryState.empty(8, 128)
        key = torch.empty(1, 8, 128, dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            update_linear_memory_cuda(state, key, key)

    def test_read_rejects_wrong_head_dimension_before_build(self) -> None:
        state = LinearMemoryState.empty(8, 64)
        query = torch.empty(1, 16, 64, dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "128"):
            read_linear_memory_cuda(query, state)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class HybridCudaTests(unittest.TestCase):
    def assert_update_and_read_match_reference(
        self,
        tokens: int,
        dtype: torch.dtype,
    ) -> None:
        generator = torch.Generator(device="cuda").manual_seed(tokens)
        key = torch.randn(
            tokens,
            8,
            128,
            device="cuda",
            dtype=dtype,
            generator=generator,
        )
        value = torch.randn(
            tokens,
            8,
            128,
            device="cuda",
            dtype=dtype,
            generator=generator,
        )
        query = torch.randn(
            1,
            16,
            128,
            device="cuda",
            dtype=dtype,
            generator=generator,
        )
        reference = LinearMemoryState.empty(8, 128, device="cuda").update(
            key, value
        )
        actual = LinearMemoryState.empty(8, 128, device="cuda")
        actual = update_linear_memory_cuda(actual, key, value)
        torch.cuda.synchronize()
        torch.testing.assert_close(
            actual.matrix,
            reference.matrix,
            atol=2e-3,
            rtol=2e-3,
        )
        torch.testing.assert_close(
            actual.normalizer,
            reference.normalizer,
            atol=2e-3,
            rtol=2e-3,
        )
        self.assertEqual(actual.token_count, tokens)

        expected_read = linear_memory_read(query, reference)
        actual_read = read_linear_memory_cuda(query, actual)
        torch.testing.assert_close(
            actual_read,
            expected_read,
            atol=2e-2,
            rtol=2e-2,
        )

    def test_single_bfloat16_update_and_read(self) -> None:
        self.assert_update_and_read_match_reference(1, torch.bfloat16)

    def test_chunk_bfloat16_update_and_read(self) -> None:
        self.assert_update_and_read_match_reference(17, torch.bfloat16)

    def test_chunk_float16_update_and_read(self) -> None:
        self.assert_update_and_read_match_reference(17, torch.float16)


if __name__ == "__main__":
    unittest.main()
