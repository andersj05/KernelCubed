"""Reusable, prefix-aware generation sessions for agent-style workloads."""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

_RESERVED_GENERATION_OPTIONS = frozenset(
    {
        "attention_mask",
        "cache_implementation",
        "compile_config",
        "generation_config",
        "input_ids",
        "max_cache_len",
        "max_length",
        "max_new_tokens",
        "pad_token_id",
        "past_key_values",
        "return_dict_in_generate",
        "streamer",
        "use_cache",
    }
)


_RESERVED_CACHE_OPTIONS = frozenset(
    {
        "attention_mask",
        "input_ids",
        "generation_config",
        "max_length",
        "max_new_tokens",
        "num_beams",
        "num_return_sequences",
        "pad_token_id",
        "past_key_values",
        "return_dict_in_generate",
        "streamer",
        "use_cache",
    }
)


def _validate_generation_options(options: Mapping[str, Any] | None) -> None:
    if options is None:
        return
    reserved = sorted(_RESERVED_GENERATION_OPTIONS.intersection(options))
    if reserved:
        rendered = ", ".join(reserved)
        raise ValueError(
            f"generation_options cannot override session-owned options: {rendered}"
        )
    for key in ("num_beams", "num_return_sequences"):
        if key in options and int(options[key]) != 1:
            raise ValueError(f"InferenceSession requires {key}=1")


def _validate_cache_options(options: Mapping[str, Any] | None) -> None:
    if options is None:
        return
    reserved = sorted(_RESERVED_CACHE_OPTIONS.intersection(options))
    if reserved:
        rendered = ", ".join(reserved)
        raise ValueError(
            f"cache_options cannot override session-owned options: {rendered}"
        )


def _validate_effective_sequence_count(
    model: Any, options: Mapping[str, Any] | None
) -> None:
    generation_config = getattr(model, "generation_config", None)
    for key in ("num_beams", "num_return_sequences"):
        value = (options or {}).get(key, getattr(generation_config, key, 1))
        if value is None:
            value = 1
        if int(value) != 1:
            raise ValueError(f"InferenceSession requires effective {key}=1")


def _model_eos_token_id(model: Any) -> int | Sequence[int] | None:
    generation_config = getattr(model, "generation_config", None)
    eos_token_id = getattr(generation_config, "eos_token_id", None)
    if eos_token_id is not None:
        return eos_token_id
    config = getattr(model, "config", None)
    return getattr(config, "eos_token_id", None)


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
            not hasattr(layer, "record_past")
            and (
                callable(getattr(layer, "crop", None))
                or isinstance(getattr(layer, "cumulative_length", None), torch.Tensor)
            )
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
        _validate_cache_options(cache_options)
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
        _validate_generation_options(generation_options)
        _validate_effective_sequence_count(self.model, generation_options)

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
            if sequences.ndim != 2 or sequences.shape[0] != 1:
                raise RuntimeError(
                    "InferenceSession requires generation to return one sequence"
                )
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
        eos_token_id = options.get("eos_token_id", _OPTION_NOT_SET)
        if eos_token_id is _OPTION_NOT_SET:
            eos_token_id = _model_eos_token_id(self.model)
        if eos_token_id is _OPTION_NOT_SET or eos_token_id is None:
            eos_token_ids = set()
        elif isinstance(eos_token_id, int):
            eos_token_ids = {eos_token_id}
        else:
            eos_token_ids = {int(token) for token in eos_token_id}
        if output_ids and output_ids[-1] in eos_token_ids:
            finish_reason = "stop"
        elif len(output_ids) >= max_new_tokens:
            finish_reason = "length"
        else:
            finish_reason = "stop"
        return GenerationOutcome(
            output_ids=output_ids,
            prompt_tokens=len(prompt),
            reused_prompt_tokens=reused,
            cached_tokens=cache_length,
            finish_reason=finish_reason,
        )


_OPTION_NOT_SET = object()
