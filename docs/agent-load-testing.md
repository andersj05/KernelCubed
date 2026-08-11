# Agent load-testing contract

## Purpose and non-purpose

The soak benchmark asks whether one shared vLLM engine can sustain
variable-length, finance-shaped stress traffic from 1, 2, 4, and 8 logical
agent streams while preserving determinism, ordering, fairness, cleanup, and
laptop memory headroom.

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

## Recorded RTX 4070 evidence

The
[smoke artifact](../results/qwen35-0.8b-agent-soak-smoke-256-512-dev4a7a347.json)
used compiled BF16 vLLM 0.26.0, four active slots, 0.50 GPU-memory utilization,
and one forced 256--512-token request per logical agent:

| Agents | Load class | Requests | Output tok/s | Parity goodput | Solo-hash matches | Tier |
| ---: | --- | ---: | ---: | ---: | ---: | :---: |
| 1 | within slots | 1 | 120.60 | 120.60 | 1/1 | Pass |
| 2 | within slots | 2 | 212.28 | 0.00 | 0/2 | Fail |
| 4 | within slots | 4 | 362.08 | 85.76 | 1/4 | Fail |
| 8 | queued overload | 8 | 365.99 | 0.00 | 0/8 | Fail |

Every tier completed the expected requests with exact lengths and
`finish_reason=length`, no request errors, no starvation, FIFO order, drained
queues, request fairness 1.0, and observed late admission where applicable.
The eight-agent tier's output-token fairness was 0.9559. The artifact still has
`status=failed` and `acceptance_passed=false` because strict solo-golden
token-hash parity failed at 2/4/8 agents.

All smoke memory gates passed. Minimum GPU headroom was 2,529,165,312 bytes,
GPU drift after maximum-shape warmup was 2,097,152 bytes, process-tree RSS drift
was 1,179,648 bytes, and minimum system-available RAM was 12,145,016,832 bytes.
The 41 embedded samples had no telemetry errors and recorded a 76 C peak. These
measurements apply only to the short smoke, not the sustained attempt.

### Exact BF16 batch-shape caveat

The failing parity gate is a real reproducibility finding. Greedy sampling,
fixed seed, exact output length, and a `length` finish reason did not make long
BF16 Qwen3.5 outputs invariant to solo versus concurrent batch shape. The
partial two-agent sustained tier later produced 55 mismatches in 56 completed
requests and multiple non-golden hashes for the same profile. This does not
erase the completion, fairness, or throughput measurements, but those tokens
are not parity-qualified goodput and cannot support an exact-replay claim.

vLLM documents an opt-in
[`VLLM_BATCH_INVARIANT=1` mode](https://docs.vllm.ai/en/latest/examples/features/batch_invariance/),
but it is not available for this hybrid checkpoint on local vLLM 0.26.0. A
no-GPU selector check raises `RuntimeError: VLLM batch_invariant mode is not
supported for GDN_ATTN.` The Qwen3.5 Gated DeltaNet backend does not advertise
batch-invariance support. Revisit the official feature if upstream adds GDN
support, then validate it locally before claiming Qwen3.5 compatibility.

### Thermally interrupted sustained attempt

The
[partial sustained artifact](../results/qwen35-0.8b-agent-soak-20m-256-512-dev37ccd16.json)
is not a 20-minute result despite its filename. Its completed one-agent tier ran
for 301.38 seconds, passed every tier gate, and produced 97 requests / 35,968
tokens at 119.34 parity-qualified output tokens/s. The checkpoint was preserved
during the two-agent tier after 56 more requests; 55 of those 56 failed solo
hash parity. Four- and eight-agent sustained tiers never ran.

The operator interrupted the run for thermal safety. External live
`nvidia-smi` observations, which are not embedded in the JSON, reached 85 C
at one-agent +158.5 seconds and 86 C with software thermal slowdown active near
+287.6 seconds; the GPU was still 86 C during the two-agent tier. The partial
artifact has `status=running`, `phase=tier_2_agents`, and no finalized memory
summary, terminal stop reason, or acceptance gates. It therefore cannot
independently prove the thermal cause and must never be presented as accepted.

Thermal cutoff and inter-tier cooldown controls are now implemented. The
pending safe run should use staged 120-second tiers, 120-second cooldowns, and
an 85 C cutoff that preserves a terminal checkpoint. Then reproduce the parity
issue across controlled eager/compiled and batch-shape runs. Do not weaken the
strict parity gate merely to turn the current result green. No thermal-safe
rerun result has been recorded yet.

## Implemented commands

> The CLI, CPU fake-runtime tests, and real GPU attempts are implemented.
> No sustained 1/2/4/8-agent result is accepted; a thermal-safe complete rerun
> and resolution or explicit disposition of the parity failure remain pending.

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

Pending thermal-safe staged validation (controls implemented; result not run):

```bash
kernelcubed-agent-soak \
  --output artifacts/agent-finance-soak-thermal-safe.json \
  --mode soak \
  --duration-seconds 120 \
  --inter-tier-cooldown-seconds 120 \
  --max-gpu-temperature-c 85 \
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
- [vLLM batch-invariance feature](https://docs.vllm.ai/en/latest/examples/features/batch_invariance/)
