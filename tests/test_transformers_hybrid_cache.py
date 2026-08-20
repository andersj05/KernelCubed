import unittest

import torch
import torch.nn.functional as F

from decodebench.cuda_tiered_memory import CudaTieredLinearMemory
from decodebench.hybrid_attention import (
    LinearMemoryState,
    ModelGeometry,
    WindowPolicy,
    exact_window_decode,
    read_tiered_linear_memory,
    tiered_bank_capacity,
)
from decodebench.hybrid_transformers_backend import (
    get_hybrid_backend_stats,
    hybrid_attention_forward,
    reset_hybrid_backend_stats,
)
from decodebench.transformers_hybrid_cache import (
    HYBRID_RUNTIME_ATTRIBUTE,
    HybridDynamicCache,
    HybridKVCacheLayer,
    enable_hybrid_attention,
)


class _MemoryOnlyGates:
    def __init__(self, query_heads: int) -> None:
        self.query_heads = query_heads

    def memory_logits(self, layer_idx: int) -> torch.Tensor:
        return torch.full((self.query_heads,), 100.0)

    def bank_logits(self, layer_idx: int, levels: torch.Tensor) -> torch.Tensor:
        return torch.zeros(levels.shape[0], self.query_heads)


class HybridKVCacheLayerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.module = torch.nn.Linear(1, 1, bias=False)
        self.module.eval()
        self.layer = HybridKVCacheLayer(
            layer_idx=0,
            exact_window_tokens=4,
            sink_tokens=1,
            num_kv_heads=1,
            head_dim=2,
            attention_module=self.module,
            base_chunk_tokens=2,
        )

    def test_prefill_is_returned_full_but_storage_is_bounded(self) -> None:
        tokens = torch.arange(12, dtype=torch.float32).reshape(1, 1, 6, 2)
        returned_key, returned_value = self.layer.update(tokens, tokens + 100)

        self.assertIs(returned_key, tokens)
        self.assertEqual(returned_value.shape[-2], 6)
        self.assertEqual(self.layer.get_seq_length(), 6)
        self.assertEqual(self.layer.physical_length, 4)
        self.assertEqual(self.layer.memory_token_count, 2)
        torch.testing.assert_close(
            self.layer.exact_positions,
            torch.tensor([0, 3, 4, 5]),
        )
        torch.testing.assert_close(
            self.layer.keys[0, 0],
            tokens[0, 0, [0, 3, 4, 5]],
        )

        runtime = getattr(self.module, HYBRID_RUNTIME_ATTRIBUTE)
        self.assertTrue(runtime.initial_prefill)
        torch.testing.assert_close(runtime.exact_positions, torch.arange(6))

    def test_decode_evicts_oldest_recent_token_into_memory(self) -> None:
        tokens = torch.arange(12, dtype=torch.float32).reshape(1, 1, 6, 2)
        self.layer.update(tokens, tokens + 100)
        new_key = torch.tensor([[[[12.0, 13.0]]]])
        returned_key, _ = self.layer.update(new_key, new_key + 100)

        self.assertEqual(returned_key.shape[-2], 4)
        self.assertEqual(self.layer.get_seq_length(), 7)
        self.assertEqual(self.layer.memory_token_count, 3)
        torch.testing.assert_close(
            self.layer.exact_positions,
            torch.tensor([0, 4, 5, 6]),
        )
        expected_memory = LinearMemoryState.empty(1, 2).update(
            tokens[0, 0, [1, 2, 3]].reshape(3, 1, 2),
            (tokens + 100)[0, 0, [1, 2, 3]].reshape(3, 1, 2),
        )
        actual_memory = self.layer.memory.merged_state()
        torch.testing.assert_close(actual_memory.matrix, expected_memory.matrix)
        torch.testing.assert_close(
            actual_memory.normalizer,
            expected_memory.normalizer,
        )

    def test_physical_storage_stays_constant_as_logical_length_grows(self) -> None:
        for token in range(40):
            state = torch.full((1, 1, 1, 2), float(token))
            self.layer.update(state, state)
        self.assertEqual(self.layer.get_seq_length(), 40)
        self.assertEqual(self.layer.physical_length, 4)
        self.assertEqual(self.layer.memory_token_count, 36)
        self.assertLessEqual(self.layer.memory.num_banks, 7)

    def test_full_decode_reuses_ring_storage_and_preserves_logical_order(
        self,
    ) -> None:
        tokens = torch.arange(12, dtype=torch.float32).reshape(1, 1, 6, 2)
        self.layer.update(tokens, tokens + 100)
        key_pointer = self.layer.keys.data_ptr()
        value_pointer = self.layer.values.data_ptr()

        for position in (6, 7):
            state = torch.tensor(
                [[[[position * 2.0, position * 2.0 + 1.0]]]]
            )
            returned_key, _ = self.layer.update(state, state + 100)
            self.assertEqual(returned_key.data_ptr(), key_pointer)

        self.assertEqual(self.layer.keys.data_ptr(), key_pointer)
        self.assertEqual(self.layer.values.data_ptr(), value_pointer)
        torch.testing.assert_close(
            self.layer.exact_positions,
            torch.tensor([0, 5, 6, 7]),
        )
        expected = torch.tensor(
            [
                [0.0, 1.0],
                [10.0, 11.0],
                [12.0, 13.0],
                [14.0, 15.0],
            ]
        )
        torch.testing.assert_close(
            self.layer.logical_keys()[0, 0],
            expected,
        )
    def test_chunked_decode_fails_instead_of_using_an_invalid_memory_snapshot(self) -> None:
        self.layer.update(torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 2, 2))
        with self.assertRaisesRegex(NotImplementedError, "single-token"):
            self.layer.update(torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 2, 2))

    def test_reset_discards_exact_and_compressed_state(self) -> None:
        self.layer.update(torch.zeros(1, 1, 8, 2), torch.zeros(1, 1, 8, 2))
        self.layer.reset()
        self.assertEqual(self.layer.get_seq_length(), 0)
        self.assertEqual(self.layer.physical_length, 0)
        self.assertEqual(self.layer.memory_token_count, 0)
        self.assertFalse(hasattr(self.module, HYBRID_RUNTIME_ATTRIBUTE))


class HybridTransformersBackendTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_hybrid_backend_stats()
        self.module = torch.nn.Linear(1, 1, bias=False)
        self.module.num_key_value_groups = 2
        self.module.is_causal = True
        self.module.eval()

    def _layer(self, **kwargs) -> HybridKVCacheLayer:
        return HybridKVCacheLayer(
            layer_idx=0,
            exact_window_tokens=4,
            sink_tokens=1,
            num_kv_heads=1,
            head_dim=2,
            attention_module=self.module,
            base_chunk_tokens=2,
            **kwargs,
        )

    def test_initial_prefill_matches_causal_sdpa(self) -> None:
        generator = torch.Generator().manual_seed(8)
        query = torch.randn(1, 2, 6, 2, generator=generator)
        key = torch.randn(1, 1, 6, 2, generator=generator)
        value = torch.randn(1, 1, 6, 2, generator=generator)
        returned_key, returned_value = self._layer().update(key, value)

        actual, weights = hybrid_attention_forward(
            self.module,
            query,
            returned_key,
            returned_value,
            None,
            scaling=2**-0.5,
        )
        expected = F.scaled_dot_product_attention(
            query,
            key.repeat_interleave(2, dim=1),
            value.repeat_interleave(2, dim=1),
            is_causal=True,
            scale=2**-0.5,
        ).transpose(1, 2)
        self.assertIsNone(weights)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(get_hybrid_backend_stats().prefill_calls, 1)

    def test_decode_can_select_exact_path(self) -> None:
        layer = self._layer(default_memory_gate_logit=-100.0)
        key = torch.randn(1, 1, 6, 2)
        value = torch.randn_like(key)
        layer.update(key, value)
        new_key = torch.randn(1, 1, 1, 2)
        returned_key, returned_value = layer.update(new_key, torch.randn_like(new_key))
        query = torch.randn(1, 2, 1, 2)

        actual, _ = hybrid_attention_forward(
            self.module,
            query,
            returned_key,
            returned_value,
            None,
            scaling=2**-0.5,
        )
        expected = exact_window_decode(
            query[0].transpose(0, 1),
            returned_key[0].transpose(0, 1),
            returned_value[0].transpose(0, 1),
            scale=2**-0.5,
        )
        torch.testing.assert_close(actual[0], expected)
        self.assertEqual(get_hybrid_backend_stats().memory_decode_calls, 1)

    def test_decode_can_select_age_gated_memory_path(self) -> None:
        layer = self._layer(gates=_MemoryOnlyGates(query_heads=2))
        layer.update(torch.randn(1, 1, 8, 2), torch.randn(1, 1, 8, 2))
        returned_key, returned_value = layer.update(
            torch.randn(1, 1, 1, 2),
            torch.randn(1, 1, 1, 2),
        )
        query = torch.randn(1, 2, 1, 2)

        actual, _ = hybrid_attention_forward(
            self.module,
            query,
            returned_key,
            returned_value,
            None,
        )
        expected = read_tiered_linear_memory(
            query[0].transpose(0, 1),
            layer.memory,
            torch.zeros(layer.memory.num_banks, 2),
        ).output
        torch.testing.assert_close(actual[0], expected)



@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class HybridTransformersCudaTests(unittest.TestCase):
    def test_decode_uses_native_tiered_pool_and_split_bank_kernel(self) -> None:
        reset_hybrid_backend_stats()
        device = torch.device("cuda", torch.cuda.current_device())
        module = torch.nn.Linear(1, 1, bias=False, device=device)
        module.num_key_value_groups = 2
        module.is_causal = True
        module.eval()
        layer = HybridKVCacheLayer(
            layer_idx=0,
            exact_window_tokens=8,
            sink_tokens=1,
            num_kv_heads=8,
            head_dim=128,
            attention_module=module,
            gates=_MemoryOnlyGates(query_heads=16),
            base_chunk_tokens=2,
        )
        generator = torch.Generator(device=device).manual_seed(131)
        key = torch.randn(
            1,
            8,
            15,
            128,
            device=device,
            dtype=torch.bfloat16,
            generator=generator,
        )
        value = torch.randn(
            key.shape,
            device=device,
            dtype=torch.bfloat16,
            generator=generator,
        )
        layer.update(key, value)
        new_key = torch.randn(
            1,
            8,
            1,
            128,
            device=device,
            dtype=torch.bfloat16,
            generator=generator,
        )
        new_value = torch.randn(
            new_key.shape,
            device=device,
            dtype=torch.bfloat16,
            generator=generator,
        )
        returned_key, returned_value = layer.update(new_key, new_value)
        self.assertIsInstance(layer.memory, CudaTieredLinearMemory)
        self.assertGreater(layer.memory.num_banks, 1)

        query = torch.randn(
            1,
            16,
            1,
            128,
            device=device,
            dtype=torch.bfloat16,
            generator=generator,
        )
        expected = read_tiered_linear_memory(
            query[0].transpose(0, 1),
            layer.memory,
            torch.zeros(
                layer.memory.num_banks,
                16,
                dtype=torch.float32,
                device=device,
            ),
        ).output
        actual, _ = hybrid_attention_forward(
            module,
            query,
            returned_key,
            returned_value,
            None,
        )
        torch.testing.assert_close(actual[0], expected, atol=4e-2, rtol=4e-2)
        self.assertEqual(get_hybrid_backend_stats().memory_decode_calls, 1)


class TinyQwenHybridIntegrationTests(unittest.TestCase):
    def test_qwen_forward_replaces_full_dynamic_cache(self) -> None:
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
        input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
        with torch.no_grad():
            teacher = model(input_ids, use_cache=False).logits

        policy = WindowPolicy(
            minimum_tokens=2,
            maximum_tokens=16,
            sink_tokens=1,
            alignment=1,
            reserve_bytes=0,
        )
        cache = enable_hybrid_attention(
            model,
            window_tokens=4,
            policy=policy,
            base_chunk_tokens=2,
        )
        self.assertIsInstance(cache, HybridDynamicCache)
        with torch.no_grad():
            prefill = model(
                input_ids,
                past_key_values=cache,
                use_cache=True,
            )
            decoded = model(
                torch.tensor([[7]]),
                past_key_values=cache,
                use_cache=True,
            )

        torch.testing.assert_close(prefill.logits, teacher, atol=1e-5, rtol=1e-5)
        self.assertIs(prefill.past_key_values, cache)
        self.assertEqual(decoded.logits.shape, (1, 1, 64))
        for layer in cache.layers:
            self.assertEqual(layer.get_seq_length(), 7)
            self.assertEqual(layer.physical_length, 4)
            self.assertEqual(layer.memory_token_count, 3)

    def test_qwen_generate_accepts_the_hybrid_cache(self) -> None:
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
        policy = WindowPolicy(
            minimum_tokens=2,
            maximum_tokens=16,
            sink_tokens=1,
            alignment=1,
            reserve_bytes=0,
        )
        cache = enable_hybrid_attention(
            model,
            window_tokens=4,
            policy=policy,
            base_chunk_tokens=2,
        )
        with torch.no_grad():
            generated = model.generate(
                torch.tensor([[1, 2, 3, 4, 5, 6]]),
                past_key_values=cache,
                max_new_tokens=2,
                do_sample=False,
            )
        self.assertEqual(generated.shape, (1, 8))
        for layer in cache.layers:
            self.assertEqual(layer.get_seq_length(), 7)
            self.assertEqual(layer.physical_length, 4)
            self.assertEqual(layer.memory_token_count, 3)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_auto_allocator_reserves_the_full_tiered_hierarchy(self) -> None:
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
        model = Qwen3ForCausalLM(config).eval().to("cuda")
        policy = WindowPolicy(
            minimum_tokens=2,
            maximum_tokens=16,
            sink_tokens=1,
            alignment=1,
            reserve_bytes=0,
        )
        cache = HybridDynamicCache.for_model(
            model,
            policy=policy,
            base_chunk_tokens=2,
        )
        reserved_banks = tiered_bank_capacity(
            model.config.max_position_embeddings,
            base_chunk_tokens=2,
        )
        geometry = ModelGeometry(2, 2, 8, 4)
        self.assertEqual(
            cache.allocation.compressed_state_bytes,
            geometry.compressed_state_bytes(banks=reserved_banks),
        )
        for layer in cache.layers:
            self.assertEqual(layer.memory_capacity, reserved_banks)


if __name__ == "__main__":
    unittest.main()
