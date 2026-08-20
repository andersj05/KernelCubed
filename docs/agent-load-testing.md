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
complete thermal-safe campaign matched 15/15 solo hashes at one agent, 0/28 at
two, 6/53 at four, and 3/55 at eight. Multiple non-golden hashes occurred for
the same profile. This does not erase the completion, fairness, or throughput
measurements, but those tokens
are not parity-qualified goodput and cannot support an exact-replay claim.

vLLM documents an opt-in
[`VLLM_BATCH_INVARIANT=1` mode](https://docs.vllm.ai/en/latest/examples/features/batch_invariance/),
but it is not available for this hybrid checkpoint on local vLLM 0.26.0. A
no-GPU selector check raises `RuntimeError: VLLM batch_invariant mode is not
supported for GDN_ATTN.` The Qwen3.5 Gated DeltaNet backend does not advertise
batch-invariance support. Revisit the official feature if upstream adds GDN
support, then validate it locally before claiming Qwen3.5 compatibility.

### Automatic 82 C cutoff on the 120-second target

The
[120-second artifact](../results/qwen35-0.8b-agent-soak-thermal-safe-120s-dev0cc4ad5.json)
used a 120-second cooldown, required the GPU to remain at or below 65 C for
30 seconds before admission, and enforced an 82 C cutoff. The pre-tier cooldown
completed in 120.01 seconds. The one-agent tier then generated 21 requests /
7,552 tokens at 119.73 output tokens/s with 21/21 solo-hash matches before the
cutoff fired at 82 C after 63.08 seconds.

The artifact correctly records `status=thermal_limit`,
`shutdown_complete=true`, an empty queue at shutdown, 194 telemetry samples
without errors, and passing memory gates. GPU drift was zero and process-tree
RSS drift was 917,504 bytes. The incomplete-duration gate and thermal gate fail,
as intended. This proves automatic cutoff, drain, checkpoint, and engine close;
it is not a completed one-agent tier or an accepted soak.

### Complete 45-second staged campaign

The
[45-second artifact](../results/qwen35-0.8b-agent-soak-thermal-safe-45s-deva752187.json)
used the same 82 C cutoff and four 120-second cooldowns, each requiring at most
65 C for 30 stable seconds before the next tier. It completed all tiers:

| Logical agents | Active slots | Requests | Output tokens | Output tok/s | Solo-hash matches | Request fairness |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 15 | 5,440 | 119.58 | 15/15 | 1.0000 |
| 2 | 4 | 28 | 10,176 | 218.28 | 0/28 | 1.0000 |
| 4 | 4 | 53 | 19,712 | 399.98 | 6/53 | 0.9989 |
| 8 | 4 | 55 | 20,480 | 401.41 | 3/55 | 0.9977 |

Eight logical agents were queued over four active sequence slots; this is not
eight resident model copies or eight active GPU sequences. Across all tiers,
workers reached `duration_elapsed`, outputs had exact scheduled lengths and
`finish_reason=length`, and the no-error, no-starvation, FIFO, drained-queue,
fairness, late-admission, cooldown, thermal, and memory gates passed. Peak GPU
temperature was 79 C, minimum GPU headroom was 2,559,574,016 bytes, GPU drift
was 2,097,152 bytes, process-tree RSS drift was 2,883,584 bytes, and all 644
telemetry samples were retained without errors.

This establishes operational isolation for the staged 45-second workload:
logical sessions completed in order, made progress fairly, and left no live
requests or queue state. It does not establish bitwise reproducibility. The
strict solo-hash gate fails at 2/4/8 agents, so `status=failed`,
`all_tiers=false`, and `acceptance_passed=false` remain correct. Longer capacity
remains unestablished. The earlier
[manually interrupted checkpoint](../results/qwen35-0.8b-agent-soak-20m-256-512-dev37ccd16.json)
is preserved as historical evidence but is superseded for thermal-control
validation by these automatic runs.

### Artifact schema compatibility

Both measured thermal-safe artifacts above are `schema_version=1`. Consumers
must feature-detect the schema rather than assume newer fields. Version 2
artifacts store raw telemetry samples only at `telemetry.samples` and expose
separate `operational_passed` and `bitwise_reproducibility_passed` booleans;
strict `acceptance_passed` remains their conjunction. For version 1, inspect
the per-tier gates, shutdown state, thermal/memory gates, and solo-hash records
directly instead of treating a missing version-2 boolean as false.

## Implemented commands

> The thermal controls and a complete staged 1/2/4/8-agent GPU campaign are
> implemented and recorded. Operational gates pass at 45 seconds per tier, but
> strict exact-hash acceptance still fails above one agent and longer sustained
> capacity is not established.

Quick smoke, one request per logical agent:

```bash
decodebench-agent-soak \
  --output artifacts/agent-finance-soak-smoke.json \
  --mode smoke \
  --requests-per-agent 1 \
  --agent-counts 1,2,4,8 \
  --max-num-seqs 4 \
  --compiled
```

Reproduce the completed 45-second staged campaign:

```bash
decodebench-agent-soak \
  --output artifacts/agent-finance-soak-thermal-safe-45s.json \
  --mode soak \
  --duration-seconds 45 \
  --inter-tier-cooldown-seconds 120 \
  --cooldown-resume-max-gpu-temperature-c 65 \
  --cooldown-resume-stability-seconds 30 \
  --max-gpu-temperature-c 82 \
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
