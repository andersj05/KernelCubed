import unittest

import torch

from kernelcubed.hybrid_attention import (
    MIB,
    HybridLayerCache,
    LinearMemoryState,
    ModelGeometry,
    TieredLinearMemory,
    WindowPolicy,
    allocate_window,
    exact_window_decode,
    hybrid_decode_reference,
    linear_memory_read,
    positive_feature,
    read_tiered_linear_memory,
    tiered_bank_capacity,
)


class WindowPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.geometry = ModelGeometry(28, 8, 128, 2)

    def test_qwen_cache_and_state_sizes_are_explicit(self) -> None:
        self.assertEqual(self.geometry.kv_bytes_per_token, 114688)
        self.assertEqual(self.geometry.compressed_state_bytes(), 14794752)

    def test_allocator_clamps_and_aligns_from_free_memory(self) -> None:
        allocation = allocate_window(
            self.geometry,
            2 * 1024**3,
            WindowPolicy(
                minimum_tokens=512,
                maximum_tokens=32768,
                sink_tokens=4,
                alignment=128,
                free_memory_fraction=0.75,
                reserve_bytes=256 * MIB,
            ),
        )
        self.assertEqual(allocation.window_tokens, 11520)
        self.assertEqual(allocation.recent_tokens, 11516)
        self.assertLessEqual(
            allocation.estimated_kv_bytes,
            allocation.kv_budget_bytes,
        )

    def test_allocator_rejects_unsafe_minimum(self) -> None:
        with self.assertRaisesRegex(MemoryError, "insufficient"):
            allocate_window(
                self.geometry,
                512 * MIB,
                WindowPolicy(reserve_bytes=512 * MIB),
            )


class LinearMemoryTests(unittest.TestCase):
    def test_positive_feature_is_strictly_positive(self) -> None:
        values = torch.tensor([-10.0, 0.0, 3.0])
        self.assertTrue(torch.all(positive_feature(values) > 0))

    def test_chunked_updates_equal_one_update(self) -> None:
        generator = torch.Generator().manual_seed(3)
        key = torch.randn(7, 2, 4, generator=generator)
        value = torch.randn(7, 2, 4, generator=generator)
        empty = LinearMemoryState.empty(2, 4)
        whole = empty.update(key, value)
        chunked = empty.update(key[:3], value[:3]).update(key[3:], value[3:])
        torch.testing.assert_close(chunked.matrix, whole.matrix)
        torch.testing.assert_close(chunked.normalizer, whole.normalizer)
        self.assertEqual(chunked.token_count, 7)

    def test_one_token_read_returns_its_value_for_grouped_query(self) -> None:
        key = torch.tensor([[[0.2, -0.3], [0.5, 0.7]]])
        value = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
        state = LinearMemoryState.empty(2, 2).update(key, value)
        query = torch.randn(1, 4, 2)
        output = linear_memory_read(query, state)
        expected = torch.tensor([[[1.0, 2.0], [1.0, 2.0], [3.0, 4.0], [3.0, 4.0]]])
        torch.testing.assert_close(output, expected)

    def test_merge_matches_sequential_update(self) -> None:
        key = torch.randn(6, 2, 4)
        value = torch.randn(6, 2, 4)
        empty = LinearMemoryState.empty(2, 4)
        merged = empty.update(key[:2], value[:2]).merge(
            empty.update(key[2:], value[2:])
        )
        expected = empty.update(key, value)
        torch.testing.assert_close(merged.matrix, expected.matrix)
        torch.testing.assert_close(merged.normalizer, expected.normalizer)
        self.assertEqual(merged.token_count, 6)


class HybridReferenceTests(unittest.TestCase):
    def test_exact_window_matches_manual_single_value(self) -> None:
        query = torch.randn(1, 4, 2)
        key = torch.randn(1, 2, 2)
        value = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
        output = exact_window_decode(query, key, value)
        expected = torch.tensor([[[1.0, 2.0], [1.0, 2.0], [3.0, 4.0], [3.0, 4.0]]])
        torch.testing.assert_close(output, expected)

    def test_gate_selects_exact_or_memory_path(self) -> None:
        query = torch.tensor([[[0.1, 0.2], [0.3, -0.1]]])
        key_window = torch.zeros(1, 1, 2)
        value_window = torch.full((1, 1, 2), 2.0)
        memory = LinearMemoryState.empty(1, 2).update(
            torch.zeros(1, 1, 2),
            torch.full((1, 1, 2), 10.0),
        )
        exact = hybrid_decode_reference(
            query, key_window, value_window, memory, -100.0
        )
        recalled = hybrid_decode_reference(
            query, key_window, value_window, memory, 100.0
        )
        torch.testing.assert_close(exact.output, torch.full_like(query, 2.0))
        torch.testing.assert_close(recalled.output, torch.full_like(query, 10.0))

    def test_empty_memory_forces_exact_path(self) -> None:
        query = torch.randn(1, 2, 2)
        key = torch.randn(3, 1, 2)
        value = torch.randn(3, 1, 2)
        memory = LinearMemoryState.empty(1, 2)
        result = hybrid_decode_reference(query, key, value, memory, 100.0)
        torch.testing.assert_close(result.output, result.exact_output)
        self.assertTrue(torch.all(result.memory_weight == 0))

    def test_cache_pins_sinks_and_compresses_oldest_recent_tokens(self) -> None:
        cache = HybridLayerCache(4, 1, 1, 2)
        tokens = torch.arange(12, dtype=torch.float32).reshape(6, 1, 2)
        cache.append(tokens, tokens + 100)
        exact_key, exact_value = cache.exact_kv()
        torch.testing.assert_close(exact_key, tokens[[0, 3, 4, 5]])
        torch.testing.assert_close(exact_value, (tokens + 100)[[0, 3, 4, 5]])
        self.assertEqual(cache.exact_tokens, 4)
        self.assertEqual(cache.compressed_tokens, 2)
        self.assertEqual(cache.total_tokens, 6)

class TieredMemoryTests(unittest.TestCase):
    def test_bank_capacity_grows_logarithmically(self) -> None:
        self.assertEqual(tiered_bank_capacity(0), 3)
        self.assertEqual(tiered_bank_capacity(40960), 21)

    def test_hierarchy_covers_history_without_overlap(self) -> None:
        memory = TieredLinearMemory(2, 4, base_chunk_tokens=2)
        key = torch.randn(17, 2, 4)
        value = torch.randn(17, 2, 4)
        memory.append(key, value)
        banks = memory.banks()
        self.assertLessEqual(
            memory.num_banks,
            tiered_bank_capacity(17, base_chunk_tokens=2),
        )
        self.assertEqual(sum(bank.token_count for bank in banks), 17)
        self.assertEqual(
            [(bank.start_token, bank.end_token) for bank in banks],
            [(0, 8), (8, 12), (12, 14), (14, 16), (16, 17)],
        )

    def test_merged_and_ungated_reads_match_flat_memory(self) -> None:
        generator = torch.Generator().manual_seed(41)
        key = torch.randn(17, 2, 4, generator=generator)
        value = torch.randn(17, 2, 4, generator=generator)
        query = torch.randn(1, 4, 4, generator=generator)
        tiered = TieredLinearMemory(2, 4, base_chunk_tokens=2)
        tiered.append(key, value)
        flat = LinearMemoryState.empty(2, 4).update(key, value)
        merged = tiered.merged_state()
        torch.testing.assert_close(
            merged.matrix, flat.matrix, atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            merged.normalizer, flat.normalizer, atol=1e-5, rtol=1e-5
        )
        expected = linear_memory_read(query, flat)
        actual = read_tiered_linear_memory(query, tiered).output
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
