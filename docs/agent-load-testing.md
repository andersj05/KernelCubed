# Agent load-testing contract

## Purpose and non-purpose

The soak benchmark asks whether one shared vLLM engine can sustain realistic,
variable-length finance-shaped token traffic from 1, 2, 4, and 8 logical agent
streams while preserving determinism, ordering, fairness, cleanup, and laptop
memory headroom.

It deliberately uses greedy generation with `ignore_eos=true` to force exact
256–512-token outputs. The resulting text is meaningless for model-quality
assessment. Never mix these outputs with natural-stop capability traces or use
the soak pass rate as evidence that a financial answer is correct.

This split follows the same distinction exposed by vLLM's benchmark interface:
serving tests control concurrency, arrival rate, output length, detailed
per-request results, TTFT/TPOT/E2E percentiles, and `ignore_eos`. See the official
[vLLM serving benchmark CLI](https://docs.vllm.ai/en/latest/cli/bench/serve/).

## Workload contract

The committed workload contains at least eight deterministic, finance-shaped
prompts. Each profile has a stable ID, prompt, and exact output budget in the
inclusive range 256–512 tokens. The set must include both endpoints and at
least four distinct budgets. Prompt, prompt-token, workload-file, runtime-source,
model, and environment hashes are recorded in the artifact.

The benchmark uses a 4096-token context by default and rejects any profile whose
prompt plus output budget exceeds it. Sampling is greedy with a fixed seed and
EOS ignored. An output is valid only when it reaches its scheduled token count,
finishes for `length`, and hashes identically to the same profile's solo golden.

## Execution phases

1. Construct one compiled, text-only `VLLMRuntime` with eight logical sessions,
   four active sequence slots, a 2048 batched-token ceiling, and 0.50 GPU memory
   utilization by default.
2. Warm the maximum active shape before establishing the memory baseline. This
   absorbs expected CUDA graph and lazy cache allocation into the baseline.
3. Generate one solo golden for every profile. These hashes are serving
   determinism references, not correct finance answers.
4. Run closed-loop tiers in order: 1, 2, 4, then 8 logical agents.
5. Sample whole-GPU, benchmark process-tree, and system-memory telemetry during
   the run; take the final sample before engine shutdown.
6. Atomically checkpoint the bounded artifact throughout the run, close the
   engine once, calculate gates, and exit zero only when all gates pass.

Closed loop means each agent submits its next turn only after its preceding turn
finishes. Agent starts are deterministically staggered, so later admission can
be observed while earlier requests decode. The smoke mode sends a fixed request
count per agent. Soak mode keeps every agent cycling until the tier duration has
elapsed, then allows its in-flight request to finish.

The 1/2/4 tiers are within the default four active slots. The 8-agent tier is
explicitly `queued_overload`: eight logical streams share four active engine
slots. It tests scheduling and backpressure and does not represent eight model
copies or eight concurrently resident sequences.

## Metrics

Per request, record scheduled/prompt/cached/output tokens, finish reason, output
hash and solo parity, submission/first-token/completion offsets, adapter queue
wait, optional engine scheduler wait, TTFT, mean TPOT, generation time, and E2E.
Request keys include agent and turn indexes so contamination and FIFO failures
are diagnosable.

Each tier reports min, mean, p50, p95, p99, and max distributions for TTFT,
TPOT, E2E, adapter wait, engine wait, and their combined queue delay. It also
reports output-token throughput, parity-qualified goodput, per-agent completion
counts/tokens, Jain request and token fairness, late-admission evidence, queue
state after the tier, bounded errors, and request records.

Interpretation rules:

- TTFT excludes the adapter's per-session lock wait; E2E includes admission
  through the final output token. Read both adapter and engine queue metrics.
- Throughput counts all output tokens. Goodput counts only exact-length,
  length-finished outputs matching the solo hash.
- Rising TTFT/queue percentiles at eight agents are expected overload behavior;
  starvation, FIFO violations, mismatches, or an undrained queue are failures.
- Compare performance only across artifacts with matching model/source/workload
  hashes, engine arguments, compile mode, sampling, hardware, and background
  load.

## Acceptance gates

Every tier must satisfy:

- expected completion condition: exact request count in smoke mode or every
  worker reaching `duration_elapsed` in soak mode;
- no request errors or timeouts;
- exact 256–512 scheduled output lengths and `finish_reason=length`;
- exact solo-golden output-token hash parity;
- at least one completed request per agent and Jain request fairness at or
  above 0.80 by default;
- per-session FIFO turn order;
- adapter queue depth, pending count, and active request IDs all zero afterward;
- late admission observed whenever more than one agent is active.

Run-level gates additionally require successful maximum-shape warmup, all solo
goldens, every tier, engine execution/close, and memory telemetry.

Default memory gates require:

- telemetry from `nvidia-smi` and `psutil`;
- at least 512 MiB minimum GPU headroom;
- at least 2 GiB system-wide available host RAM;
- no more than 256 MiB GPU-memory growth from post-warmup baseline to the final
  pre-close sample;
- no more than 512 MiB benchmark process-tree RSS growth over that interval.

`--allow-missing-telemetry` is diagnostic only and invalid for acceptance.

## Memory artifact interpretation

GPU measurements cover the whole device, including unrelated processes. Host
RSS covers the benchmark process and recursively discovered children; summing
RSS can double-count shared pages. Available RAM and swap are system-wide.
Record background GPU use and avoid comparing runs made under materially
different laptop load.

The post-warmup drift gate detects sustained growth; it does not replace the
absolute peak/headroom checks. Host RAM telemetry demonstrates that the
orchestrator and engine process are not exhausting the 32 GiB system memory. It
does not imply CPU offload, and the current runtime does not use host RAM as a
private KV-cache tier.

An interrupted or failed run should still contain a bounded atomic checkpoint
with `status`, `phase`, partial tiers, execution/close error, telemetry errors,
and source provenance. Preserve failing artifacts; do not overwrite them with a
rerun under the same output path.

## Implemented commands

> The CLI and CPU fake-runtime tests are implemented. Real GPU acceptance is
> still required before these commands establish sustained-serving behavior.

Quick smoke, one request per logical agent:

```bash
kernelcubed-agent-soak \
  --output artifacts/agent-finance-soak-smoke.json \
  --mode smoke \
  --requests-per-agent 1 \
  --agent-counts 1,2,4,8 \
  --max-num-seqs 4 \
  --compiled
```

Sustained acceptance, five minutes per tier:

```bash
kernelcubed-agent-soak \
  --output artifacts/agent-finance-soak-acceptance.json \
  --mode soak \
  --duration-seconds 300 \
  --agent-counts 1,2,4,8 \
  --max-num-seqs 4 \
  --compiled
```

The acceptance artifact must report `acceptance_passed=true`, every run-level
gate true, and every tier `passed=true`. A nonzero exit or a partial artifact is
a finding to diagnose, not a result to suppress.

## External references

- [vLLM serving benchmark CLI](https://docs.vllm.ai/en/latest/cli/bench/serve/)
- [vLLM Qwen3.5 deployment recipe](https://docs.vllm.ai/projects/recipes/en/stable/Qwen/Qwen3.5.html)
- [Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B)
