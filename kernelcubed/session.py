"""Reusable, prefix-aware generation sessions for agent-style workloads."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import threading
from typing import Any

import torch


@dataclass(frozen=True)
class GenerationOutcome:
    """Token-level result and cache-reuse telemetry for one generation."""

    output_ids: tuple[int, ...]
    prompt_tokens: int
    reused_prompt_tokens: int
    cached_tokens: int
    finish_reason: str

    @property
    def output_tokens(self) -> int:
        return len(self.output_ids)

    @property
    def prefill_tokens(self) -> int:
        return self.prompt_tokens - self.reused_prompt_tokens


def cache_sequence_length(cache: Any) -> int:
    """Read the populated sequence length from modern or legacy HF caches."""
    if cache is None:
        return 0
    get_seq_length = getattr(cache, "get_seq_length", None)
    if callable(get_seq_length):
        length = get_seq_length()
        if isinstance(length, torch.Tensor):
            length = length.item()
        return int(length)
    if isinstance(cache, (tuple, list)) and cache:
        layer = cache[0]
        if isinstance(layer, (tuple, list)) and layer:
            return int(layer[0].shape[-2])
    raise TypeError("generation returned an unsupported KV-cache type")


def supports_cache_crop(cache: Any) -> bool:
    """Return whether a cache can safely move its logical end backward."""
    layers = getattr(cache, "layers", None)
    if layers is not None:
        return bool(layers) and all(
            callable(getattr(layer, "crop", None))
            or isinstance(getattr(layer, "cumulative_length", None), torch.Tensor)
            for layer in layers
        )
    return callable(getattr(cache, "crop", None))


def crop_cache(cache: Any, max_length: int) -> bool:
    """Crop dynamic caches and adapt Transformers static-cache layers."""
    if not supports_cache_crop(cache):
        return False
    layers = getattr(cache, "layers", None)
    if layers is None:
        cache.crop(max_length)
        return True
    for layer in layers:
        crop = getattr(layer, "crop", None)
        if callable(crop):
            crop(max_length)
        else:
            # Transformers 5.14 exposes Cache.crop(), but StaticLayer has no
            # crop method. Rewinding its fixed-address logical length is enough:
            # the next update overwrites the abandoned tail in place.
            layer.cumulative_length.fill_(max_length)
    return True

class InferenceSession:
    """Own a model KV cache and reuse it when the next prompt extends it.

    The caller remains responsible for messages, chat templates, tool schemas,
    and orchestration. This class only deals in token IDs so those policies can
    evolve independently from the inference engine.
    """

    def __init__(
        self,
        model: Any,
        *,
        device: torch.device | str,
        max_context: int,
        cache_options: Mapping[str, Any] | None = None,
    ) -> None:
        if max_context < 1:
            raise ValueError("max_context must be positive")
        self.model = model
        self.device = torch.device(device)
        self.max_context = int(max_context)
        self.cache_options = dict(cache_options or {})
        self._past_key_values: Any | None = None
        self._cached_prefix_ids: tuple[int, ...] = ()
        self._lock = threading.RLock()

    @property
    def cached_tokens(self) -> int:
        with self._lock:
            return len(self._cached_prefix_ids)

    def reset(self) -> None:
        with self._lock:
            self._reset_unlocked()

    def _reset_unlocked(self) -> None:
        self._past_key_values = None
        self._cached_prefix_ids = ()

    def reusable_prefix_length(self, prompt_ids: Sequence[int]) -> int:
        with self._lock:
            prompt = tuple(prompt_ids)
            cached = self._cached_prefix_ids
            common = 0
            for cached_token, prompt_token in zip(cached, prompt):
                if cached_token != prompt_token:
                    break
                common += 1
            if common == 0 or common >= len(prompt):
                return 0
            if common == len(cached):
                return common
            return common if supports_cache_crop(self._past_key_values) else 0

    def generate(
        self,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int,
        pad_token_id: int,
        generation_options: Mapping[str, Any] | None = None,
        streamer: Any | None = None,
    ) -> GenerationOutcome:
        """Generate from a complete prompt, reusing an exact cached prefix."""
        prompt = tuple(prompt_ids)
        if not prompt or not all(isinstance(token, int) for token in prompt):
            raise ValueError("prompt_ids must contain at least one integer token")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if len(prompt) + max_new_tokens > self.max_context:
            raise ValueError(
                f"prompt ({len(prompt)}) plus output limit ({max_new_tokens}) "
                f"exceeds max_context ({self.max_context})"
            )

        with self._lock:
            return self._generate_unlocked(
                prompt,
                max_new_tokens=max_new_tokens,
                pad_token_id=pad_token_id,
                generation_options=generation_options,
                streamer=streamer,
            )

    def _generate_unlocked(
        self,
        prompt: tuple[int, ...],
        *,
        max_new_tokens: int,
        pad_token_id: int,
        generation_options: Mapping[str, Any] | None,
        streamer: Any | None,
    ) -> GenerationOutcome:
        reused = self.reusable_prefix_length(prompt)
        if reused == 0:
            self._reset_unlocked()
        elif reused < len(self._cached_prefix_ids):
            try:
                cropped = crop_cache(self._past_key_values, reused)
            except Exception:
                cropped = False
            if cropped:
                self._cached_prefix_ids = self._cached_prefix_ids[:reused]
            else:
                self._reset_unlocked()
                reused = 0
        uncached_ids = prompt[reused:]
        input_ids = torch.tensor(
            [uncached_ids],
            dtype=torch.long,
            device=self.device,
        )
        attention_mask = torch.ones(
            (1, len(prompt)),
            dtype=torch.long,
            device=self.device,
        )

        options: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "use_cache": True,
            "pad_token_id": pad_token_id,
            "return_dict_in_generate": True,
        }
        if streamer is not None:
            options["streamer"] = streamer
        if self._past_key_values is None:
            options.update(self.cache_options)
        else:
            options.update(
                {
                    key: value
                    for key, value in self.cache_options.items()
                    if key not in {"cache_implementation", "max_cache_len"}
                }
            )
            options["past_key_values"] = self._past_key_values
        options.update(generation_options or {})

        try:
            generated = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **options,
            )
            sequences = generated.sequences
            sequence_ids = tuple(int(token) for token in sequences[0].tolist())
            output_ids = sequence_ids[len(uncached_ids) :]
            combined_ids = prompt + output_ids
            past_key_values = generated.past_key_values
            cache_length = cache_sequence_length(past_key_values)
            if not 0 < cache_length <= len(combined_ids):
                raise RuntimeError(
                    "generation returned a KV-cache length inconsistent with tokens"
                )
        except Exception:
            # Generation mutates Cache objects in place. A partial failure can
            # therefore invalidate the old prefix even when no result returns.
            self._reset_unlocked()
            raise

        self._past_key_values = past_key_values
        self._cached_prefix_ids = combined_ids[:cache_length]
        eos_token_id = options.get("eos_token_id")
        if isinstance(eos_token_id, int):
            eos_token_ids = {eos_token_id}
        elif eos_token_id is None:
            eos_token_ids = set()
        else:
            eos_token_ids = {int(token) for token in eos_token_id}
        finish_reason = (
            "stop"
            if output_ids and output_ids[-1] in eos_token_ids
            else "length"
        )
        return GenerationOutcome(
            output_ids=output_ids,
            prompt_tokens=len(prompt),
            reused_prompt_tokens=reused,
            cached_tokens=cache_length,
            finish_reason=finish_reason,
        )
