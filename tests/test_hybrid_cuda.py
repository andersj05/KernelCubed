import unittest

import torch

from decodebench.cuda_tiered_memory import CudaTieredLinearMemory
from decodebench.hybrid_attention import (
    LinearMemoryState,
    TieredLinearMemory,
    linear_memory_read,
    read_tiered_linear_memory,
)
from decodebench.hybrid_cuda import (
    mix_linear_memory_cuda,
    mix_tiered_linear_memory_cuda,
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
        exact = torch.randn_like(query)
        weight = torch.linspace(0.0, 1.0, query.shape[1], device="cuda")
        expected_mix = torch.lerp(
            exact.float(),
            expected_read.float(),
            weight.view(1, -1, 1),
        ).to(dtype)
        actual_mix = mix_linear_memory_cuda(exact, query, actual, weight)
        torch.testing.assert_close(
            actual_mix,
            expected_mix,
            atol=2e-2,
            rtol=2e-2,
        )



    def test_strided_ring_eviction_update_matches_reference(self) -> None:
        generator = torch.Generator(device="cuda").manual_seed(811)
        key_storage = torch.randn(
            1,
            8,
            4,
            128,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        value_storage = torch.randn(
            key_storage.shape,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        key = key_storage[:, :, 2, :]
        value = value_storage[:, :, 2, :]
        self.assertFalse(key.is_contiguous())

        expected = LinearMemoryState.empty(
            8, 128, device="cuda"
        ).update(key, value)
        actual = LinearMemoryState.empty(8, 128, device="cuda")
        actual = update_linear_memory_cuda(actual, key, value)
        torch.cuda.synchronize()

        torch.testing.assert_close(
            actual.matrix, expected.matrix, atol=2e-3, rtol=2e-3
        )
        torch.testing.assert_close(
            actual.normalizer, expected.normalizer, atol=2e-3, rtol=2e-3
        )

    def test_update_custom_op_is_fullgraph_compileable(self) -> None:
        generator = torch.Generator(device="cuda").manual_seed(823)
        key = torch.randn(
            1,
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
        expected = LinearMemoryState.empty(
            8,
            128,
            device="cuda",
        ).update(key, value)
        matrix = torch.zeros(
            8,
            128,
            128,
            device="cuda",
            dtype=torch.float32,
        )
        normalizer = torch.zeros(
            8,
            128,
            device="cuda",
            dtype=torch.float32,
        )

        def run(
            matrix_arg: torch.Tensor,
            normalizer_arg: torch.Tensor,
            key_arg: torch.Tensor,
            value_arg: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            state = LinearMemoryState(matrix_arg, normalizer_arg, 0)
            update_linear_memory_cuda(state, key_arg, value_arg)
            return matrix_arg, normalizer_arg

        compiled = torch.compile(
            run,
            backend="eager",
            fullgraph=True,
        )
        actual_matrix, actual_normalizer = compiled(
            matrix,
            normalizer,
            key,
            value,
        )
        torch.testing.assert_close(
            actual_matrix, expected.matrix, atol=2e-3, rtol=2e-3
        )
        torch.testing.assert_close(
            actual_normalizer, expected.normalizer, atol=2e-3, rtol=2e-3
        )


    def test_cuda_tiered_pool_grows_and_preserves_bank_semantics(self) -> None:
        generator = torch.Generator(device="cuda").manual_seed(113)
        device = torch.device("cuda", torch.cuda.current_device())
        dtype = torch.bfloat16
        key = torch.randn(
            73,
            8,
            128,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        value = torch.randn(
            73,
            8,
            128,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        reference = TieredLinearMemory(
            8,
            128,
            base_chunk_tokens=4,
            banks_per_level=2,
            device=device,
        )
        actual = CudaTieredLinearMemory(
            8,
            128,
            base_chunk_tokens=4,
            banks_per_level=2,
            device=device,
            initial_capacity=2,
        )
        reference.append(key, value)
        actual.append(key, value)
        self.assertGreater(actual.capacity, 2)
        self.assertEqual(actual.total_tokens, reference.total_tokens)
        self.assertEqual(actual.num_banks, reference.num_banks)
        self.assertEqual(
            actual.active_slots.unique().numel(),
            actual.num_banks,
        )
        self.assertEqual(
            actual.active_levels.cpu().tolist(),
            [bank.level for bank in reference.banks()],
        )

        expected_state = reference.merged_state()
        actual_state = actual.merged_state()
        torch.testing.assert_close(
            actual_state.matrix,
            expected_state.matrix,
            atol=1e-2,
            rtol=2e-3,
        )
        torch.testing.assert_close(
            actual_state.normalizer,
            expected_state.normalizer,
            atol=1e-2,
            rtol=2e-3,
        )

        query = torch.randn(
            1,
            16,
            128,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        exact = torch.randn(
            query.shape,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        bank_logits = torch.randn(
            actual.num_banks,
            16,
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
        memory_logits = torch.linspace(-1.0, 1.0, 16, device=device)
        expected_recall = read_tiered_linear_memory(
            query,
            reference,
            bank_logits,
        ).output
        expected = torch.lerp(
            exact.float(),
            expected_recall.float(),
            torch.sigmoid(memory_logits).view(1, -1, 1),
        ).to(dtype)
        output = mix_tiered_linear_memory_cuda(
            exact,
            query,
            actual.matrices,
            actual.normalizers,
            actual.active_slots,
            bank_logits,
            memory_logits,
            actual.partial_workspace(16),
        )
        torch.testing.assert_close(output, expected, atol=4e-2, rtol=4e-2)

    def test_parallel_tiered_mix_matches_reference(self) -> None:
        generator = torch.Generator(device="cuda").manual_seed(91)
        dtype = torch.bfloat16
        memory = TieredLinearMemory(
            8,
            128,
            base_chunk_tokens=2,
            banks_per_level=2,
            device=torch.device("cuda", torch.cuda.current_device()),
        )
        key = torch.randn(
            29,
            8,
            128,
            device="cuda",
            dtype=dtype,
            generator=generator,
        )
        value = torch.randn(
            29,
            8,
            128,
            device="cuda",
            dtype=dtype,
            generator=generator,
        )
        memory.append(key, value)
        banks = memory.banks()
        self.assertGreater(len(banks), 1)

        capacity = len(banks) + 3
        matrices = torch.zeros(
            capacity, 8, 128, 128, device="cuda", dtype=torch.float32
        )
        normalizers = torch.zeros(
            capacity, 8, 128, device="cuda", dtype=torch.float32
        )
        slot_order = list(range(capacity - 1, capacity - len(banks) - 1, -1))
        for slot, bank in zip(slot_order, banks):
            matrices[slot].copy_(bank.state.matrix)
            normalizers[slot].copy_(bank.state.normalizer)
        active_slots = torch.tensor(
            slot_order, device="cuda", dtype=torch.int32
        )
        query = torch.randn(
            1,
            16,
            128,
            device="cuda",
            dtype=dtype,
            generator=generator,
        )
        exact = torch.randn(
            query.shape,
            device="cuda",
            dtype=dtype,
            generator=generator,
        )
        bank_logits = torch.randn(
            len(banks),
            16,
            device="cuda",
            dtype=torch.float32,
            generator=generator,
        )
        memory_logits = torch.linspace(-2.0, 2.0, 16, device="cuda")
        partials = torch.empty(
            capacity, 16, 129, device="cuda", dtype=torch.float32
        )

        recalled = read_tiered_linear_memory(
            query, memory, bank_logits
        ).output
        expected = torch.lerp(
            exact.float(),
            recalled.float(),
            torch.sigmoid(memory_logits).view(1, -1, 1),
        ).to(dtype)
        actual = mix_tiered_linear_memory_cuda(
            exact,
            query,
            matrices,
            normalizers,
            active_slots,
            bank_logits,
            memory_logits,
            partials,
        )
        torch.testing.assert_close(
            actual,
            expected,
            atol=3e-2,
            rtol=3e-2,
        )

    def test_single_bfloat16_update_and_read(self) -> None:
        self.assert_update_and_read_match_reference(1, torch.bfloat16)

    def test_chunk_bfloat16_update_and_read(self) -> None:
        self.assert_update_and_read_match_reference(17, torch.bfloat16)

    def test_chunk_float16_update_and_read(self) -> None:
        self.assert_update_and_read_match_reference(17, torch.float16)


if __name__ == "__main__":
    unittest.main()
