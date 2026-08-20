"""Benchmark persistent-prefix generation against a cold session."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import statistics
import time
from typing import Any

import torch

from .chat import (
    InferenceRuntime,
    build_parser as build_chat_parser,
    load_model_and_tokenizer,
    prewarm_inference_runtime,
)
from .session import GenerationOutcome, InferenceSession


DEFAULT_PREFIX_TEXT = (
    "Financial research requires source provenance, dated evidence, explicit "
    "assumptions, and a clear separation between facts and inference. "
)
DEFAULT_SUFFIX_TEXT = (
    "Update the analysis with the latest evidence and state what changed. "
)


def repeat_to_length(token_ids: Sequence[int], length: int) -> list[int]:
    if length < 0:
        raise ValueError("length cannot be negative")
    if length == 0:
        return []
    if length and not token_ids:
        raise ValueError("cannot repeat an empty token sequence")
    repeated = list(token_ids) * ((length + len(token_ids) - 1) // len(token_ids))
    return repeated[:length]


def build_parser() -> argparse.ArgumentParser:
    parser = build_chat_parser()
    parser.description = "Benchmark multi-turn KV-prefix reuse."
    parser.set_defaults(
        prompt=None,
        attention_backend="sdpa",
        compile_model=False,
        temperature=0.0,
    )
    parser.add_argument("--prefix-tokens", type=int, default=1024)
    parser.add_argument("--suffix-tokens", type=int, default=64)
    parser.add_argument("--output-tokens", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    return parser


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed_generation(
    session: InferenceSession,
    prompt_ids: Sequence[int],
    *,
    output_tokens: int,
    pad_token_id: int,
    device: torch.device,
) -> tuple[GenerationOutcome, float]:
    synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        outcome = session.generate(
            prompt_ids,
            max_new_tokens=output_tokens,
            pad_token_id=pad_token_id,
            generation_options={
                "do_sample": False,
                "min_new_tokens": output_tokens,
            },
        )
    synchronize(device)
    return outcome, time.perf_counter() - started


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    if args.prefix_tokens < 1 or args.suffix_tokens < 1:
        raise ValueError("prefix and suffix token counts must be positive")
    if args.output_tokens < 1:
        raise ValueError("output token count must be positive")
    if args.repeats < 1:
        raise ValueError("repeats must be positive")

    torch.manual_seed(args.seed)
    model, tokenizer = load_model_and_tokenizer(args)
    device = torch.device(args.device)
    runtime = InferenceRuntime.from_args(args)
    prewarm_inference_runtime(model, tokenizer, args, runtime)
    cache_options = runtime.generation_options()

    prefix_seed = tokenizer.encode(
        DEFAULT_PREFIX_TEXT,
        add_special_tokens=False,
    )
    suffix_seed = tokenizer.encode(
        DEFAULT_SUFFIX_TEXT,
        add_special_tokens=False,
    )
    special_token = tokenizer.bos_token_id
    if special_token is None:
        special_token = tokenizer.eos_token_id
    if special_token is None:
        raise ValueError("tokenizer has no BOS or EOS token")
    pad_token_id = tokenizer.eos_token_id
    if pad_token_id is None:
        pad_token_id = special_token

    prefix_ids = [special_token] + repeat_to_length(
        prefix_seed,
        args.prefix_tokens - 1,
    )
    suffix_ids = repeat_to_length(suffix_seed, args.suffix_tokens)
    required_context = (
        len(prefix_ids)
        + args.output_tokens
        + len(suffix_ids)
        + args.output_tokens
    )
    if required_context > args.max_context:
        raise ValueError(
            f"benchmark needs {required_context} tokens but max_context is "
            f"{args.max_context}"
        )

    first_samples: list[float] = []
    cached_samples: list[float] = []
    cold_samples: list[float] = []
    cached: GenerationOutcome | None = None
    followup_ids: list[int] = []
    for _ in range(args.repeats):
        cached_session = InferenceSession(
            model,
            device=device,
            max_context=args.max_context,
            cache_options=cache_options,
        )
        first, first_seconds = timed_generation(
            cached_session,
            prefix_ids,
            output_tokens=args.output_tokens,
            pad_token_id=pad_token_id,
            device=device,
        )
        followup_ids = prefix_ids + list(first.output_ids) + suffix_ids
        cached, cached_seconds = timed_generation(
            cached_session,
            followup_ids,
            output_tokens=args.output_tokens,
            pad_token_id=pad_token_id,
            device=device,
        )
        cached_session.reset()

        cold_session = InferenceSession(
            model,
            device=device,
            max_context=args.max_context,
            cache_options=cache_options,
        )
        cold, cold_seconds = timed_generation(
            cold_session,
            followup_ids,
            output_tokens=args.output_tokens,
            pad_token_id=pad_token_id,
            device=device,
        )
        if cached.output_ids != cold.output_ids:
            raise RuntimeError("cached and cold generation produced different tokens")
        first_samples.append(first_seconds)
        cached_samples.append(cached_seconds)
        cold_samples.append(cold_seconds)

    assert cached is not None
    first_seconds = statistics.median(first_samples)
    cached_seconds = statistics.median(cached_samples)
    cold_seconds = statistics.median(cold_samples)

    device_name = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else str(device)
    )
    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": str(args.model),
        "device": device_name,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "inference_mode": runtime.state,
        "compile_warmup_seconds": runtime.warmup_seconds,
        "prefix_tokens": len(prefix_ids),
        "suffix_tokens": len(suffix_ids),
        "output_tokens": args.output_tokens,
        "first_turn_seconds": first_seconds,
        "repeats": args.repeats,
        "followup_prompt_tokens": len(followup_ids),
        "reused_prompt_tokens": cached.reused_prompt_tokens,
        "cached_prefill_tokens": cached.prefill_tokens,
        "cached_seconds": cached_seconds,
        "cold_seconds": cold_seconds,
        "speedup_vs_cold": cold_seconds / cached_seconds,
        "outputs_match": True,
        "samples": {
            "first_turn_seconds": first_samples,
            "cached_seconds": cached_samples,
            "cold_seconds": cold_samples,
        },
    }
    if args.output is not None:
        output = args.output.expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_benchmark(args)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
