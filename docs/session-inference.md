# Session-native inference

`InferenceSession` is the reusable runtime boundary for multi-turn and
agent-style workloads. It owns model KV state but deliberately does not own
messages, tools, prompts, source records, or orchestration policy.

## Why this boundary exists

The browser originally rendered and prefetched the entire conversation for
every response. Research agents make that cost increasingly expensive because
each tool result extends a mostly unchanged prompt. A session now compares the
complete prompt supplied by its caller with the tokens represented by its KV
cache, crops to their longest safe common prefix, and only prefills the suffix.

This works with eager dynamic caches and the compiled fixed-capacity static
cache. Transformers 5.14 exposes `StaticCache.crop()` without implementing
`StaticLayer.crop()`; KernelCubed adapts that case by rewinding each layer's
fixed-address logical length so subsequent writes replace the abandoned tail.

## Programmatic contract

```python
from kernelcubed.session import InferenceSession

session = InferenceSession(
    model,
    device="cuda",
    max_context=32768,
    cache_options=runtime.generation_options(),
)
outcome = session.generate(
    complete_prompt_token_ids,
    max_new_tokens=256,
    pad_token_id=tokenizer.eos_token_id,
    generation_options={"do_sample": False},
)
```

Each call receives the complete authoritative prompt. `GenerationOutcome`
reports output IDs, total and reused prompt tokens, actual prefill tokens,
cached tokens, and the finish reason. A rewritten prompt is safe: the session
uses a common prefix when the cache supports cropping and otherwise starts a
fresh cache. Any generation failure discards the possibly mutated cache.

One session permits one generation at a time. Use a separate session per
concurrent research job or conversation branch, and call `reset()` when a job
ends or its security boundary changes.

## Future financial-research orchestrator

Keep these responsibilities above the inference layer:

- tool definitions, approval policy, retries, timeouts, and parallelism;
- source URLs, retrieval timestamps, document hashes, and citation spans;
- structured tool-call parsing and schema validation;
- research state, checkpoints, budgets, and branch/merge decisions;
- audit logs that distinguish sourced facts, model inference, and calculations.

That separation keeps the model runtime replaceable and fast while allowing a
custom harness to enforce provenance and reproducibility. KernelCubed should
not execute a financial tool merely because generated text resembles a call.

## Benchmark

Compare a cached follow-up with an identical cold prompt:

```bash
/home/base/ai/qwen3-0.6b/.venv/bin/python -m kernelcubed.session_benchmark \
  --prefix-tokens 1024 --suffix-tokens 64 --output-tokens 8 \
  --repeats 5 \
  --output results/session-prefix-reuse-rtx4070.json
```

Add `--compile` to exercise the compiled static-cache path. The benchmark uses
greedy decoding and fails if cached and cold output token IDs differ.

Five-sample medians on the RTX 4070 Laptop GPU show the workload crossover:

| Runtime | Follow-up prompt | Reused / prefilled | Cached | Cold | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eager | 1,096 tokens | 1,031 / 65 | 0.476 s | 0.475 s | 1.00x |
| Eager | 3,764 tokens | 3,507 / 257 | 0.500 s | 0.702 s | 1.40x |
| Compiled | 3,764 tokens | 3,507 / 257 | 0.246 s | 0.405 s | 1.64x |

All cached/cold output IDs matched. Prefix reuse is therefore a long-context
optimization on this GPU, not a universal short-prompt win. The raw samples
are stored under `results/session-prefix-reuse*.json` so an orchestrator can
eventually select a policy from measured context and suffix sizes.
