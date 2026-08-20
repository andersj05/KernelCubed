import unittest
from dataclasses import dataclass
from types import SimpleNamespace

import torch

from decodebench.session import (
    InferenceSession,
    cache_sequence_length,
    crop_cache,
    supports_cache_crop,
)


@dataclass
class FakeCache:
    length: int

    def get_seq_length(self) -> int:
        return self.length

    def crop(self, max_length: int) -> None:
        self.length = min(self.length, max_length)


@dataclass
class FakeStaticLayer:
    cumulative_length: torch.Tensor


@dataclass
class FakeStaticCache:
    layers: list[FakeStaticLayer]

    def crop(self, max_length: int) -> None:
        raise AttributeError("StaticLayer has no crop")


@dataclass
class FakeGenerationOutput:
    sequences: torch.Tensor
    past_key_values: FakeCache


class FakeModel:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.fail = False
        self.generation_config = SimpleNamespace(eos_token_id=None)

    def generate(self, *, input_ids, attention_mask, **options):
        self.calls.append(
            {
                "input_ids": input_ids.tolist(),
                "attention_mask": attention_mask.tolist(),
                **options,
            }
        )
        if self.fail:
            raise RuntimeError("decode failed")
        prior = cache_sequence_length(options.get("past_key_values"))
        output_ids = torch.tensor([[90, 91]], device=input_ids.device)
        sequences = torch.cat((input_ids, output_ids), dim=-1)
        # HF generation normally returns a cache one token behind sequences.
        cache = FakeCache(prior + input_ids.shape[-1] + 1)
        return FakeGenerationOutput(sequences, cache)


class InferenceSessionTests(unittest.TestCase):
    def make_session(self, model: FakeModel | None = None) -> InferenceSession:
        return InferenceSession(
            model or FakeModel(),
            device="cpu",
            max_context=32,
            cache_options={
                "cache_implementation": "static",
                "max_cache_len": 32,
                "compile_config": "compile-policy",
            },
        )

    def test_first_generation_prefills_the_complete_prompt(self) -> None:
        model = FakeModel()
        session = self.make_session(model)

        outcome = session.generate(
            [1, 2, 3],
            max_new_tokens=2,
            pad_token_id=0,
            generation_options={"do_sample": False},
        )

        self.assertEqual(outcome.output_ids, (90, 91))
        self.assertEqual(outcome.prompt_tokens, 3)
        self.assertEqual(outcome.reused_prompt_tokens, 0)
        self.assertEqual(outcome.prefill_tokens, 3)
        self.assertEqual(outcome.cached_tokens, 4)
        self.assertEqual(model.calls[0]["input_ids"], [[1, 2, 3]])
        self.assertEqual(model.calls[0]["attention_mask"], [[1, 1, 1]])
        self.assertEqual(model.calls[0]["cache_implementation"], "static")

    def test_followup_reuses_exact_cached_prefix(self) -> None:
        model = FakeModel()
        session = self.make_session(model)
        session.generate([1, 2, 3], max_new_tokens=2, pad_token_id=0)

        outcome = session.generate(
            [1, 2, 3, 90, 91, 4, 5],
            max_new_tokens=2,
            pad_token_id=0,
        )

        self.assertEqual(outcome.reused_prompt_tokens, 4)
        self.assertEqual(outcome.prefill_tokens, 3)
        self.assertEqual(model.calls[1]["input_ids"], [[91, 4, 5]])
        self.assertEqual(model.calls[1]["attention_mask"], [[1] * 7])
        self.assertIsInstance(model.calls[1]["past_key_values"], FakeCache)
        self.assertNotIn("cache_implementation", model.calls[1])
        self.assertNotIn("max_cache_len", model.calls[1])
        self.assertEqual(model.calls[1]["compile_config"], "compile-policy")

    def test_static_cache_crop_rewinds_logical_lengths(self) -> None:
        cache = FakeStaticCache(
            [
                FakeStaticLayer(torch.tensor(12)),
                FakeStaticLayer(torch.tensor(12)),
            ]
        )

        self.assertTrue(supports_cache_crop(cache))
        self.assertTrue(crop_cache(cache, 7))
        self.assertEqual(
            [int(layer.cumulative_length) for layer in cache.layers],
            [7, 7],
        )

    def test_divergent_prompt_starts_a_fresh_cache(self) -> None:
        model = FakeModel()
        session = self.make_session(model)
        session.generate([1, 2, 3], max_new_tokens=2, pad_token_id=0)

        outcome = session.generate(
            [9, 1],
            max_new_tokens=2,
            pad_token_id=0,
        )

        self.assertEqual(outcome.reused_prompt_tokens, 0)
        self.assertEqual(model.calls[1]["input_ids"], [[9, 1]])
        self.assertNotIn("past_key_values", model.calls[1])
        self.assertEqual(model.calls[1]["cache_implementation"], "static")

    def test_chat_template_difference_crops_to_common_prefix(self) -> None:
        model = FakeModel()
        session = self.make_session(model)
        session.generate([1, 2, 3], max_new_tokens=2, pad_token_id=0)

        outcome = session.generate(
            [1, 2, 3, 99, 4],
            max_new_tokens=2,
            pad_token_id=0,
        )

        self.assertEqual(outcome.reused_prompt_tokens, 3)
        self.assertEqual(model.calls[1]["input_ids"], [[99, 4]])
        cache = model.calls[1]["past_key_values"]
        self.assertIsInstance(cache, FakeCache)
        self.assertEqual(cache.length, 3)

    def test_failed_generation_discards_mutated_cache(self) -> None:
        model = FakeModel()
        session = self.make_session(model)
        session.generate([1, 2, 3], max_new_tokens=2, pad_token_id=0)
        model.fail = True

        with self.assertRaisesRegex(RuntimeError, "decode failed"):
            session.generate(
                [1, 2, 3, 90, 91, 4],
                max_new_tokens=2,
                pad_token_id=0,
            )

        self.assertEqual(session.cached_tokens, 0)

    def test_context_limit_is_checked_before_generation(self) -> None:
        model = FakeModel()
        session = self.make_session(model)

        with self.assertRaisesRegex(ValueError, "exceeds max_context"):
            session.generate(
                list(range(31)),
                max_new_tokens=2,
                pad_token_id=0,
            )

        self.assertEqual(model.calls, [])

    def test_linear_attention_cache_is_not_reported_as_rewindable(self) -> None:
        layer = SimpleNamespace(record_past=False, crop=lambda _: None)
        cache = SimpleNamespace(layers=[layer])

        self.assertFalse(supports_cache_crop(cache))

    def test_generation_options_cannot_override_session_invariants(self) -> None:
        model = FakeModel()
        session = self.make_session(model)

        for key, value in (
            ("max_new_tokens", 30),
            ("past_key_values", FakeCache(1)),
            ("use_cache", False),
            ("return_dict_in_generate", False),
            ("cache_implementation", "dynamic"),
            ("generation_config", SimpleNamespace(num_beams=2)),
        ):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, key):
                    session.generate(
                        [1, 2, 3],
                        max_new_tokens=2,
                        pad_token_id=0,
                        generation_options={key: value},
                    )

        self.assertEqual(model.calls, [])

    def test_cache_options_cannot_override_session_invariants(self) -> None:
        for key, value in (
            ("max_new_tokens", 128),
            ("num_beams", 2),
            ("num_return_sequences", 2),
        ):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, f"cache_options.*{key}"):
                    InferenceSession(
                        FakeModel(),
                        device="cpu",
                        max_context=64,
                        cache_options={key: value},
                    )

    def test_generation_requires_one_returned_sequence(self) -> None:
        model = FakeModel()
        session = self.make_session(model)

        with self.assertRaisesRegex(ValueError, "num_return_sequences=1"):
            session.generate(
                [1, 2, 3],
                max_new_tokens=2,
                pad_token_id=0,
                generation_options={"num_return_sequences": 2},
            )

        with self.assertRaisesRegex(ValueError, "num_beams=1"):
            session.generate(
                [1, 2, 3],
                max_new_tokens=2,
                pad_token_id=0,
                generation_options={"num_beams": 2},
            )

    def test_model_generation_config_must_be_single_sequence(self) -> None:
        model = FakeModel()
        model.generation_config.num_beams = 2
        session = self.make_session(model)

        with self.assertRaisesRegex(ValueError, "effective num_beams=1"):
            session.generate(
                [1, 2, 3],
                max_new_tokens=2,
                pad_token_id=0,
            )
        self.assertEqual(model.calls, [])

        outcome = session.generate(
            [1, 2, 3],
            max_new_tokens=2,
            pad_token_id=0,
            generation_options={"num_beams": 1},
        )
        self.assertEqual(outcome.output_ids, (90, 91))

    def test_finish_reason_uses_model_generation_eos(self) -> None:
        model = FakeModel()
        model.generation_config.eos_token_id = [91, 92]
        session = self.make_session(model)

        outcome = session.generate(
            [1, 2, 3],
            max_new_tokens=2,
            pad_token_id=0,
        )

        self.assertEqual(outcome.finish_reason, "stop")

    def test_explicit_none_disables_model_eos_for_finish_reason(self) -> None:
        model = FakeModel()
        model.generation_config.eos_token_id = 91
        session = self.make_session(model)

        outcome = session.generate(
            [1, 2, 3],
            max_new_tokens=2,
            pad_token_id=0,
            generation_options={"eos_token_id": None},
        )

        self.assertIsNone(model.calls[0]["eos_token_id"])
        self.assertEqual(outcome.finish_reason, "length")

    def test_non_eos_early_stop_is_not_reported_as_length(self) -> None:
        model = FakeModel()
        session = self.make_session(model)

        outcome = session.generate(
            [1, 2, 3],
            max_new_tokens=3,
            pad_token_id=0,
        )

        self.assertEqual(outcome.finish_reason, "stop")


if __name__ == "__main__":
    unittest.main()
