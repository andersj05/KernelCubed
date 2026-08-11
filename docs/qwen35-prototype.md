# Qwen3.5-0.8B inference prototype

Status: accepted vLLM continuous-serving prototype on the RTX 4070 Laptop GPU.
One shared text-only model now serves independent logical sessions through
token-level scheduling, streaming output, bounded admission, cancellation, and
per-session FIFO ordering. The accepted 0.50 and 0.75 VRAM profiles pass exact
solo-versus-concurrent token parity, repeat consistency, late-request admission,
and cancellation/recovery gates for the earlier 32-token control workload.

This is not yet a production-hardening result. Real natural-stop finance traces
now establish a failed 1/8 capability baseline, and forced 256--512-token GPU
traffic establishes scheduling and memory behavior but exposes batch-shape hash
divergence. A thermal-safe 45-second campaign now establishes operational
isolation across 1/2/4/8 logical agents, while a 120-second target proves
automatic cutoff and cleanup at 82 C. Strict bitwise acceptance and
longer-duration capacity remain unestablished. Qwen3.5-0.8B is the fixed
hardware target, so capability, load mechanics, operational isolation,
reproducibility, and thermal safety remain separate gates.

The original Qwen3-0.6B CUDA work remains in the repository as a separate,
architecture-specific prototype. Its head-128/GQA2 kernel does not apply to
Qwen3.5's head-256/GQA4 full-attention layers.

## Checkpoint and architecture

The tested checkpoint is the official `Qwen/Qwen3.5-0.8B` revision
`2fc06364715b967f1860aea9cf38778875588b17`, downloaded to
`/home/base/ai/qwen3.5-0.8b`.

- `config.json` SHA-256:
  `b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204`
- model safetensors SHA-256:
  `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`
- tokenizer SHA-256:
  `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`

`AutoModelForCausalLM` loads only the text causal model:

| Component | Parameters | Loaded |
| --- | ---: | :---: |
| Text causal model | 752,393,024 | Yes |
| Vision encoder | 100,592,896 | No |
| MTP weights | 20,452,864 | No |

The loaded BF16 text parameters occupy 1,504,786,048 bytes (1,435.08 MiB).
Observed CUDA allocation immediately after load is 1,529,974,784 bytes
(1,459.10 MiB).

| Property | Qwen3.5-0.8B text model |
| --- | --- |
| Hidden layers | 24 |
| Gated DeltaNet layers | 18 |
| Full-attention layers | 6 at indices 3, 7, 11, 15, 19, 23 |
| Hidden size | 1,024 |
| Full-attention Q / KV heads | 8 / 2 |
| Full-attention head dimension | 256 |
| GQA ratio | 4 |
| Linear QK / V heads | 16 / 16 |
| Linear head dimension | 128 |
| Convolution width | 4 |
| Recurrent-state dtype | FP32 |
| Native maximum positions | 262,144 |

Only six layers have growing conventional KV. In BF16:

```text
full-attention KV bytes/token/session
  = 6 layers * 2 (K,V) * 2 KV heads * 256 * 2 bytes
  = 12,288 bytes
```

Each session also has about 18 MiB of FP32 recurrent matrices and 0.844 MiB of
convolution state. The resulting first-order cache estimate is:

| Context | Cache per session |
| ---: | ---: |
| 4K | 66.84 MiB |
| 8K | 114.84 MiB |
| 32K | 402.84 MiB |
| 128K | 1.52 GiB |
| 262K | 3.02 GiB |

This table is cache accounting, not a session-capacity promise. Prefill
activations and workspaces dominate the measured peaks: at 8K and batch four,
about 460 MiB of cache accompanied a 4,059.7 MiB allocator peak. Admission must
budget resident model and cache bytes separately from transient prefill
workspace, allocator reserve, and an OOM safety margin.

Qwen3.5 recurrent state cannot be rewound like an ordinary KV cache. Exact
append-only prefix reuse works. A divergent prompt resets and recomputes unless
a complete turn-boundary snapshot is restored.

## Validated environment

- Windows/WSL2 with Ubuntu 24.04
- Python 3.12.3
- PyTorch 2.11.0+cu130
- Transformers 5.14.1
- vLLM 0.26.0 for the accepted continuous-serving results
- RTX 4070 Laptop GPU, compute capability 8.9, 8,188 MiB reported VRAM
- NVIDIA driver 591.44
- BF16 weights and KV
- `flash-linear-attention==0.5.2`
- `fla-core==0.5.2`
- `causal_conv1d==1.6.2.post1`

The local causal-conv wheel was built only for Ada `sm_89`:

```text
/home/base/ai/qwen35-kernel-build/wheels/
causal_conv1d-1.6.2.post1+sm89-torch2.11-cu130-cp312-cp312-linux_x86_64.whl
```

SHA-256:
`05d2fdf10e71ca8dd7899d581c840bcb9eafd534e99c2aa00900032d737c29c4`

Install the validated packages with:

```bash
PY=/home/base/ai/qwen3-0.6b/.venv/bin/python

$PY -m pip install --no-deps \
  /home/base/ai/qwen35-kernel-build/wheels/causal_conv1d-1.6.2.post1+sm89-torch2.11-cu130-cp312-cp312-linux_x86_64.whl
$PY -m pip install "flash-linear-attention==0.5.2"
```

Rebuilding required CUDA 13.0 compiler/header packages to match PyTorch's
CUDA 13.0 build: `nvidia-cuda-nvcc==13.0.88`,
`nvidia-cuda-crt==13.0.88`, `nvidia-cuda-cccl==13.0.85`, and
`nvidia-nvvm==13.0.88`. PyTorch and the CUDA runtime were not replaced.

Call `configure_qwen35_fast_path()` before constructing the model. `auto` uses
installed FLA, causal-conv, and fused gated RMSNorm; `torch` selects the
Transformers reference implementations for all three. Selection is reversible
before layer construction, but an already-built model keeps its attached calls.

## Serving direction: vLLM continuous batching

`VLLMRuntime` is the primary serving adapter. It owns one vLLM `AsyncLLM`
engine and lets requests from different logical sessions enter vLLM's
token-level scheduler concurrently. Requests within one logical session are
serialized so a later turn cannot overtake an earlier turn. The adapter also
provides a global pending-request cap, a separate active-sequence cap,
streaming deltas, caller-visible request IDs, cancellation before or after
TTFT, context validation, shutdown, and adapter/engine queue telemetry.

Logical sessions are admission, ordering, and telemetry records; they do not
own private vLLM cache handles. Every turn must submit the complete tokenized
prompt. Prefix caching, when enabled later, is vLLM-global and
content-addressed rather than session-private. The accepted profiles deliberately
set `enable_prefix_caching=False` and `mamba_cache_mode="none"`, and therefore
record zero cached prompt tokens.

The conservative default is:

- one BF16, text-only model via `language_model_only=True`
- 4,096-token context, four active sequences, and 2,048 batched tokens
- FCFS scheduling with chunked prefill
- compiled execution with CUDA graphs capped at four sequences
- FP32 recurrent SSM state through `mamba_ssm_cache_dtype="float32"`
- 0.50 GPU memory utilization, leaving room for desktop use and transient work
- prefix caching off and hybrid Mamba cache mode `none`

`max_sessions` limits registered logical agents, `max_num_seqs` limits
sequences active in the engine, and `max_pending_requests` bounds admitted plus
queued work. They are intentionally separate controls.

```python
import asyncio

from transformers import AutoTokenizer

from kernelcubed.vllm_runtime import VLLMRuntime


async def main() -> None:
    model_path = "/home/base/ai/qwen3.5-0.8b"
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    runtime = VLLMRuntime.from_model(
        model_path,
        max_context=4096,
        max_sessions=8,
        max_num_seqs=4,
        max_pending_requests=32,
        gpu_memory_utilization=0.50,
    )
    runtime.create_session("fundamentals")
    runtime.create_session("filings")
    try:
        full_prompt = tokenizer.encode(
            "Analyze revenue quality and cite the supplied source IDs.",
            add_special_tokens=False,
        )
        async for chunk in runtime.stream_generate(
            "fundamentals",
            full_prompt,
            max_new_tokens=128,
            request_id="fundamentals-turn-1",
        ):
            if chunk.delta_text:
                print(chunk.delta_text, end="", flush=True)
    finally:
        await runtime.close()


asyncio.run(main())
```

Callers that need cancellation before the first token should allocate a unique
request ID before starting the stream and pass the same ID to `cancel()`.
Closing or cancelling a consumer cleans admission state even under repeated task
cancellation.

Transformers 5.14.1 also exposes a continuous-batching manager, but its paged
cache allocator rejects this checkpoint's `linear_attention` cache groups in
the validated environment. Qwen3.5 has 18 recurrent/conv Gated DeltaNet layers,
so a safe custom scheduler would need to compact and remap those states
alongside the six layers of paged KV. vLLM 0.26 already implements this hybrid
cache path. Building a scheduler around `model.generate()` would not expose a
token boundary at which requests can be interleaved.

### Reproduce the accepted vLLM profile

```bash
cd /home/base/KernelCubed
PYTHONPATH=. /home/base/ai/qwen3-0.6b/.venv/bin/python \
  -m kernelcubed.continuous_benchmark \
  --model /home/base/ai/qwen3.5-0.8b \
  --prompt-tokens 512 --output-tokens 32 \
  --concurrencies 1,2,4 --warmups 1 --repeats 2 \
  --max-context 4096 --max-num-seqs 4 \
  --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.50 --compiled \
  --probe-timeout-seconds 30 --cancellation-timeout-seconds 5 \
  --output results/qwen35-0.8b-vllm-continuous-lowmem-bf16-rtx4070.json
```

The vLLM artifacts use schema 1 and benchmark source SHA-256
`c390f3d92eaeda1ea7ad584c09e3585b9ff7f17a7f769ff7d9dcaa38dc29575c`.
Both record clean commit `51cb3e9ebeffb214c90bfd3bb2133d7c07e81e23`.
The later `e632019` commit only makes the already-tested 0.50 profile the
default; the reproduction command remains explicit.

Workload: compiled BF16 text-only vLLM, exact 512-token prompts, 32 fixed greedy
output tokens, one warmup, two measured repeats, and concurrency 1/2/4.

| vLLM GPU fraction | Whole-GPU used / free at engine ready | Median tok/s at 1 / 2 / 4 requests | Four-request speedup | Four-request TTFT p50 / p95 | Four-request mean TPOT p50 / p95 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 (default) | 5.26 / 2.50 GiB | 94.73 / 140.25 / 280.95 | 3.04x | 171.85 / 175.93 ms | 9.05 / 9.12 ms |
| 0.75 | 7.25 / 0.51 GiB | 92.77 / 139.53 / 280.62 | 3.04x | 166.96 / 173.69 ms | 9.28 / 9.37 ms |

Both profiles passed every gate and produced the same output hashes across
repeats, solo/concurrent execution, and memory profiles. At 0.50, the
late-admission probe delivered the short request's first token at 170.98 ms and
finished it at 177.20 ms, before the long request completed at 666.33 ms.
Cancellation completed in 0.61 ms and the next request succeeded. Four-request
engine-queue p95 was 0.024 ms.

The memory readings are whole-device `nvidia-smi` snapshots after engine
construction, before benchmark warmup. They include the display and unrelated
GPU use; they are not PyTorch allocator peaks. The 0.50 profile saved
2,131,755,008 bytes (1.99 GiB) with no measured throughput loss, so it is the
default. Use 0.75 only when a measured long-context cache requirement justifies
the smaller safety margin.

Artifacts:

- `results/qwen35-0.8b-vllm-continuous-lowmem-bf16-rtx4070.json`
- `results/qwen35-0.8b-vllm-continuous-bf16-rtx4070.json`

The first cold vLLM compile/profile can take minutes; subsequent engine starts
with the local compile cache were much faster. The intended deployment is an
always-on engine, not one process per agent turn.

System RAM should retain conversation history, retrieved documents, tool
results, eval traces, and inactive tokenized prompts. Streaming active weights
or recurrent state over PCIe on every token is likely to trade VRAM for latency
and is not the default. A future exact session park/restore path must snapshot
all six full-attention KV layers, 18 FP32 recurrent states, convolution states,
positions, dtypes, devices, and synchronization metadata. Current vLLM logical
sessions do not expose such private state to park.

The accepted benchmark proves continuous admission and concurrency mechanics,
not a representative agent workload. It uses equal 512-token prompts and
32-token outputs. Variable prompt lengths, 256-512-token outputs, staggered
arrivals beyond one probe, fairness, sustained cancellation churn, and 8/16/32K
contexts remain acceptance work.

### Why not a custom Qwen3.5 kernel now?

The previous custom kernel targets Qwen3-0.6B head-128/GQA2 attention and cannot
run Qwen3.5's head-256/GQA4 layers. Only six of Qwen3.5's 24 layers use full
attention; the other 18 use Gated DeltaNet. vLLM already dispatches specialized
hybrid-cache, GDN, and full-attention implementations and now meets the first
concurrency goal.

Custom kernel work starts only after an end-to-end profiler identifies a stable
hot operation. A candidate should preserve exact or explicitly bounded
long-rollout behavior and improve representative end-to-end throughput or tail
latency by at least 15 percent. Otherwise it adds maintenance risk without
moving the agent-serving objective.

## Transformers correctness benchmark

The independent Transformers harness records model and tokenizer hashes, hashes
for every local source module that affects the run, package versions, actual functions
attached to all 18 linear layers, GPU metadata, TTFT, inter-token latency,
aggregate throughput, allocator peaks, reachable cache tensor storage, output
hashes, repeat consistency, and batch-versus-serial parity.

Accepted Transformers artifacts use schema 3 and benchmark source SHA-256
`b4dff949c458e7a549b048ea31ec595adbea15668e389ee6e5928e94040bcd19`.

Run the optimized matrix:

```bash
cd /home/base/KernelCubed
env LD_LIBRARY_PATH=/home/base/ai/qwen35-kernel-build/link-lib \
  PYTHONPATH=. /home/base/ai/qwen3-0.6b/.venv/bin/python \
  -m kernelcubed.inference_benchmark \
  --model /home/base/ai/qwen3.5-0.8b \
  --qwen35-fast-path auto \
  --batch-sizes 1,2,4 \
  --prompt-tokens 512 --output-tokens 32 --max-context 4096 \
  --warmups 1 --repeats 3 \
  --output results/qwen35-0.8b-hf-fla-bf16-rtx4070.json
```

For the all-Torch reference, change `auto` to `torch` and write
`results/qwen35-0.8b-hf-pytorch-fallback-bf16-rtx4070.json`. The CLI exits
nonzero if any measured repeat changes tokens or serial token parity fails.
`--no-verify-serial` skips only serial parity for an exploratory run; repeat
consistency remains a gate.

### Accepted 512-token result

Workload: dynamic cache, 512 prompt tokens, 32 fixed greedy output tokens, one
warmup, three measured runs, warm allocator state.

| Batch | Median Torch TTFT | Median FLA TTFT | TTFT speedup | Median Torch tok/s | Median FLA tok/s | Throughput speedup | p95 peak allocated, Torch to FLA |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 359.34 ms | 113.38 ms | 3.17x | 11.68 | 14.96 | 1.28x | 1,543.1 to 1,526.3 MiB |
| 2 | 405.46 ms | 145.62 ms | 2.78x | 23.12 | 27.02 | 1.17x | 1,618.0 to 1,584.5 MiB |
| 4 | 403.03 ms | 180.59 ms | 2.23x | 44.29 | 56.02 | 1.26x | 1,767.9 to 1,700.9 MiB |

Both modes passed repeat consistency and exact serial parity for every row, and
their output hashes matched at all three batch sizes. Dispatch telemetry
confirmed Torch convolution, delta-rule, recurrent-rule, and gated-RMSNorm
implementations in the control and their fused counterparts in the optimized run.

Artifacts:

- `results/qwen35-0.8b-hf-pytorch-fallback-bf16-rtx4070.json`
- `results/qwen35-0.8b-hf-fla-bf16-rtx4070.json`

### Accepted 8K capacity result

Workload: FLA, dynamic cache, 8,192 prompt tokens, 16 fixed output tokens, one
warmup, two measured runs.

| Batch | Median TTFT | Median aggregate tok/s | p95 peak allocated | p95 peak reserved | Actual cache tensors | Repeat / serial |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 496.69 ms | 10.95 | 2,115.1 MiB | 2,210 MiB | 115.02 MiB | Pass / Pass |
| 2 | 996.52 ms | 15.44 | 2,763.0 MiB | 2,978 MiB | 230.04 MiB | Pass / Pass |
| 4 | 1,993.04 ms | 20.57 | 4,059.7 MiB | 4,514 MiB | 460.08 MiB | Pass / Pass |

Artifact: `results/qwen35-0.8b-hf-fla-8k-capacity-rtx4070.json`.

An earlier draft changed the final raw token ID to distinguish rows. That made
malformed prompt tails and exposed a BF16 top-logit near-tie at 8K. The new
harness separately tokenizes valid text for every row. With that correction,
all 8K rows pass exact serial parity. Mismatches still include exact token IDs
and the first differing position in the artifact and fail the CLI.

### Host-RAM offload control

At batch two and 8K, Transformers' active `offloaded` cache was exact and moved
160.29 MiB to CPU:

| Mode | Median TTFT | Median aggregate tok/s | p95 peak GPU allocated | GPU cache | CPU cache |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dynamic | 996.52 ms | 15.44 | 2,763.0 MiB | 230.04 MiB | 0 |
| Offloaded | 1,015.07 ms | 14.82 | 2,603.0 MiB | 69.75 MiB | 160.29 MiB |

Both modes passed repeat consistency and serial parity. Across two measured
repeats, active offload increased median TTFT by 1.9%, reduced median throughput
by 4.0%, and saved 160 MiB of p95 GPU allocation. Dynamic residency remains the
default at 8K because it fits comfortably. Active offload is an
admission-pressure tool, not a free speedup. The better long-term use of 32 GB
system RAM is to park complete inactive sessions once snapshot/restore support
is implemented. Exact restoration must include full-attention K/V, FP32
recurrent state, convolution state, positions and sequence metadata, dtype and
device metadata, and synchronization; parking only K/V tensors is insufficient.

Artifact: `results/qwen35-0.8b-hf-fla-8k-offloaded-rtx4070.json`.

## Transformers FIFO fallback runtime

`SharedModelRuntime` remains the Transformers correctness and
persistent-cache fallback. It owns one model and a registry of independent
`InferenceSession` caches. Callers may enqueue work concurrently, but one FIFO
worker owns whole-generation model execution. It shares weights and preserves
append-only cache reuse; it does not provide vLLM-style token-level GPU
concurrency. Queued futures can be cancelled, while a running Transformers
generation is not yet preemptible.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kernelcubed.qwen35 import configure_qwen35_fast_path
from kernelcubed.shared_runtime import SharedModelRuntime

model_path = "/home/base/ai/qwen3.5-0.8b"
configure_qwen35_fast_path("auto")
tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
    local_files_only=True,
).to("cuda").eval()

with SharedModelRuntime(
    model,
    device="cuda",
    max_context=8192,
    max_sessions=4,
) as runtime:
    runtime.create_session("fundamentals")
    runtime.create_session("filings")
    future = runtime.submit_generate(
        "fundamentals",
        tokenizer.encode("Analyze revenue quality.", add_special_tokens=False),
        max_new_tokens=64,
        pad_token_id=tokenizer.eos_token_id,
        generation_options={"do_sample": False},
    )
    result = future.result()
```

The real-model smoke created two persistent sessions, reused 12 and 13 cached
tokens on their follow-ups, and matched cold recomputation for both. Together
with the unit tests, this establishes the current FIFO/isolation contract, not
parallel GPU inference or long-soak safety. A request queued behind another
whole generation waited for that generation to finish.

## Recorded financial-agent milestone

The bundled `benchmarks/agent-finance-mini` suite provides eight deterministic
offline cases for tool selection, no-tool answers, clarification, exact numeric
types, parallel calls, source attribution, prompt-injection resistance, and
multi-step outcomes. The strict scorer validates saved traces; it does not run
the model or prove financial-research capability.

The committed [raw](../results/agent-finance-mini/qwen35-0.8b-vllm-raw-greedy-seed0-dev69649ce/evaluation.json)
and [harness](../results/agent-finance-mini/qwen35-0.8b-vllm-harness-greedy-seed0-dev5a73463/evaluation.json)
GPU traces both pass append-only event authenticity audit. Raw generation
completed 2/8 protocols and passed 1/8 exact cases. The harness completed 5/8
protocols but still passed 1/8; its four audited retries recovered syntax three
times, improved no score, introduced two grounding regressions, restored one
valid source, and produced one 512-token runaway. See the
[offline evaluation guide](agent-eval.md) for the case interpretation and
generic structured-decoding, grounding, normalization, and eval-expansion work.

The forced-length
[1/2/4/8-agent smoke](../results/qwen35-0.8b-agent-soak-smoke-256-512-dev4a7a347.json)
completed all requests with exact lengths, no errors, FIFO order, late
admission, full cleanup, and request fairness 1.0. Throughput rose from 120.60
output tokens/s at one agent to 365.99 at eight queued agents. Strict
solo-golden hash parity passed only the one-agent tier, so the artifact failed
acceptance. This does not contradict the earlier 32-token parity result: it is
a different, much longer BF16 workload and batch shape.

The
[120-second target](../results/qwen35-0.8b-agent-soak-thermal-safe-120s-dev0cc4ad5.json)
enforced a 120-second cooldown, at-most-65 C for 30 seconds before admission,
and an 82 C cutoff. It automatically stopped the one-agent tier after 63.08
seconds / 21 requests, drained the queue, checkpointed `status=thermal_limit`,
and closed the engine. This validates the safety path, not the target duration.

The
[complete 45-second campaign](../results/qwen35-0.8b-agent-soak-thermal-safe-45s-deva752187.json)
finished all 1/2/4/8-agent tiers with a 79 C peak and passing completion,
length, error, FIFO, fairness, late-admission, cleanup, cooldown, thermal, and
memory gates. Throughput measured 119.58 / 218.28 / 399.98 / 401.41 output
tokens/s. Eight logical agents queued over four active slots. This establishes
operational isolation for the staged window, not bitwise equivalence: solo
hashes matched 15/15, 0/28, 6/53, and 3/55 requests, so strict acceptance
remains false. See the [load-testing contract](agent-load-testing.md) for exact
metrics and interpretation.

## Correctness and serving boundaries

Implemented gates:

- nested Qwen3.5 config parsing and six-layer KV accounting
- explicit rejection of the incompatible Qwen3 custom kernel
- exact all-Torch-versus-FLA output hashes at 512 tokens
- repeat consistency and serial-versus-batch parity in accepted Transformers
  artifacts at 512 and 8K
- actual recurrent, convolution, and gated-norm dispatch telemetry
- conservative recurrent-cache rewind behavior
- vLLM text-only construction, FCFS scheduling, chunked prefill, FP32 recurrent
  state, bounded pending work, and separate active-sequence capacity
- exact vLLM solo-versus-concurrent tokens at concurrency 1/2/4 for 32-token
  outputs
- token-level late admission, running cancellation, post-cancel recovery, and
  repeated-cancellation lifecycle cleanup
- adapter and engine queue telemetry plus whole-GPU engine-ready memory
- strict offline trace parsing, tool schema execution, source-ID validation,
  forbidden-call gates, and reproducibility hashes
- automatic 82 C thermal cutoff, atomic terminal checkpoint, queue drain, and
  clean engine close
- complete 45-second 1/2/4/8 logical-agent operational campaign with four
  active slots and inter-tier cooldown

Not yet established:

- accepted 256--512-token cross-batch parity or longer-duration thermal-safe
  1/2/4/8-agent capacity
- safe 8/16/32K multi-session capacity, native 262K context, or OOM recovery
- vLLM hybrid prefix caching, Mamba cache align/all modes, MTP, or quantization
- an accepted SGLang control
- an OpenAI-compatible long-lived serving process and orchestration harness
- model quality for financial research, tool use, or prompt-injection defense
- accepted static/compiled Transformers cache configurations

## Next acceptance gates

1. Add constrained JSON action/final decoding, observed-source allowlists,
   bounded semantics-preserving repair, safe lookup normalization, and smaller
   prompts/schemas. Preserve the raw track as the natural capability control.
2. Expand held-out evals for routing, clarification, arithmetic, units,
   multi-step state, grounding, prompt injection, and runaway behavior; use
   them for distillation or fine-tuning without case-specific oracle prompts.
3. Reproduce the long-output hash divergence under controlled eager/compiled
   and batch shapes. vLLM 0.26's documented batch-invariant mode rejects this
   checkpoint's GDN backend, so do not claim it as a current workaround.
4. Extend the completed 45-second campaign only under the committed 82 C
   cutoff, 120-second cooldown, and at-most-65 C for 30-second resume policy.
   The 120-second one-agent target reached cutoff after 63.08 seconds, so improve
   cooling or reduce load before claiming longer capacity.
5. Measure 8/16/32K admission boundaries, exceptions, engine restart, and OOM
   recovery with explicit resident-cache, transient-prefill, and allocator
   safety budgets.
6. Add the long-lived OpenAI-compatible service adapter used by the agent
   harness. Preserve complete-prompt semantics, bounded queues, request IDs,
   cooperative cancellation, and source/tool telemetry.
7. Ablate vLLM prefix caching plus Mamba align/all, MTP, and weight-only INT8/INT4.
   Keep FP32 recurrent state unless long-rollout logits and task results pass.
8. Profile representative accepted traffic. Write a Qwen3.5-specific kernel
   only for a demonstrated hotspot and require at least a 15 percent
   end-to-end gain with parity.

Official references:

- [Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- [Transformers Qwen3.5 documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_5)
- [Transformers continuous batching](https://huggingface.co/docs/transformers/continuous_batching)
- [Transformers cache documentation](https://huggingface.co/docs/transformers/v5.0.0/kv_cache)
- [vLLM Qwen3.5 recipe](https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html)
- [vLLM AsyncLLM API](https://docs.vllm.ai/en/latest/api/vllm/v1/engine/async_llm/)
- [vLLM batch-invariance feature](https://docs.vllm.ai/en/latest/examples/features/batch_invariance/)
