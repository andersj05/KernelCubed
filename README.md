# DecodeBench

Inference-engine prototypes and reproducible benchmarks for Qwen3-family
models. The current serving target is Qwen3.5-0.8B; see the
[Qwen3.5 prototype guide](docs/qwen35-prototype.md) for the validated runtime,
results, memory policy, and shared-session API.

Development of an opt-in hybrid exact-window plus compressed-memory path is
tracked in [the hybrid attention design](docs/hybrid-attention.md). That path
is intentionally classified as an architecture experiment, not an
output-equivalent kernel optimization.

The legacy Qwen3-0.6B per-layer benchmark compares:

- PyTorch scaled dot-product attention (SDPA)
- FlashAttention (flash-attn)
- FlashInfer

It uses the model's real attention geometry from config.json (16 query heads,
8 key/value heads, head dimension 128 by default) and checks every accelerated
backend against SDPA before reporting timings.

## Scope

The Qwen3.5 track has two complementary controls. The Transformers harness
measures full-model TTFT, inter-token latency, allocator peaks, cache storage,
dispatch identity, and exact token parity. The vLLM runtime measures streaming
latency, scheduler queues, aggregate throughput, whole-GPU memory at engine
readiness, cancellation, and token-level continuous batching across independent
agent requests.

The original Qwen3-0.6B track remains a per-layer attention-kernel prototype.
Its synthetic Q, K, and V use the checkpoint's exact geometry to isolate
attention implementation performance. Those historical kernel numbers are not
end-to-end model throughput and the custom Qwen3 kernel is not compatible with
Qwen3.5.

## Quick start

Run the accepted Qwen3.5 token-level continuous-batching benchmark against the
downloaded local checkpoint:

```bash
cd /home/base/DecodeBench
PYTHONPATH=. /home/base/ai/qwen3-0.6b/.venv/bin/python \
  -m decodebench.continuous_benchmark \
  --model /home/base/ai/qwen3.5-0.8b \
  --prompt-tokens 512 --output-tokens 32 \
  --concurrencies 1,2,4 --warmups 1 --repeats 2 \
  --max-context 4096 --max-num-seqs 4 \
  --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.50 --compiled \
  --probe-timeout-seconds 30 \
  --output results/qwen35-0.8b-vllm-continuous-lowmem-bf16-rtx4070.json
```

On the RTX 4070 Laptop GPU this profile passed every acceptance gate, measured
280.95 aggregate output tokens/s at four concurrent requests (3.04x the
sequential control), and left 2.50 GiB free after engine construction. vLLM is
the serving default; the Transformers runtime remains the independent
correctness and persistent-cache fallback.

See the [Qwen3.5 prototype guide](docs/qwen35-prototype.md) for the runtime API,
memory comparison, limitations, and exact results. See the
[offline financial-agent evaluation guide](docs/agent-eval.md) for the strict
local tool-use smoke suite and trace-scoring contract.

## Finance-agent milestone

The current milestone deliberately has two independent tracks:

- `decodebench-agent-traces` runs Qwen with natural stopping against the
  expectation-free finance cases. It preserves exact prompts, outputs, token
  IDs, offline tool results, repairs, timings, and provenance in an append-only
  event log. This measures model and harness capability.
- `decodebench-agent-soak` forces deterministic 256--512-token generations
  from 1/2/4/8 logical agents. Eight agents queue over four active engine slots
  by default. This measures continuous scheduling, latency, fairness, cleanup,
  and GPU/host-memory behavior; its generated text is not a quality result.

Reproduce the measured interfaces:

```bash
decodebench-agent-traces \
  --track raw \
  --model /home/base/ai/qwen3.5-0.8b \
  --output-dir artifacts/agent-finance-raw \
  --compiled

decodebench-agent-soak \
  --model /home/base/ai/qwen3.5-0.8b \
  --output artifacts/agent-finance-soak-smoke.json \
  --mode smoke --requests-per-agent 1 \
  --agent-counts 1,2,4,8 --max-num-seqs 4 --compiled
```

The [orchestration handoff](docs/agent-orchestration-handoff.md) defines what a
future agent repository can rely on and what it must own. The
[trace contract](docs/agent-trace-schema.md) and
[load-testing contract](docs/agent-load-testing.md) define the evidence and
acceptance gates.

The committed natural-stop GPU baselines are the
[raw trace run](results/agent-finance-mini/qwen35-0.8b-vllm-raw-greedy-seed0-dev69649ce/evaluation.json)
and
[harness trace run](results/agent-finance-mini/qwen35-0.8b-vllm-harness-greedy-seed0-dev5a73463/evaluation.json).
Both append-only event logs pass authenticity audit. Raw Qwen completed the
protocol in 2/8 cases and passed 1/8 exact-score cases; the harness raised
protocol completion to 5/8 but still passed only 1/8. Its four retries produced
three syntax recoveries, no score gains, two source-grounding regressions, one
grounding recovery, and one 512-token runaway. This is a useful capability
baseline, not autonomous-finance readiness.

The original
[256--512-token smoke artifact](results/qwen35-0.8b-agent-soak-smoke-256-512-dev4a7a347.json)
completed all 1/2/4/8-agent tiers without request errors, starvation, FIFO
failure, or queue leakage, but failed strict solo-hash parity above one agent.
Thermal-safe follow-ups now separate two conclusions. The
[120-second target](results/qwen35-0.8b-agent-soak-thermal-safe-120s-dev0cc4ad5.json)
automatically stopped the one-agent tier at 82 C after 63.1 seconds, drained all
queues, and closed the engine. The
[complete 45-second campaign](results/qwen35-0.8b-agent-soak-thermal-safe-45s-deva752187.json)
finished every 1/2/4/8-agent tier with a 79 C peak, no request errors, FIFO
ordering, fairness, late admission, and clean shutdown. Eight logical agents
queued over four active engine slots. This establishes short staged operational
isolation, not bitwise reproducibility: solo hashes matched 15/15, 0/28, 6/53,
and 3/55 requests at 1/2/4/8 agents, so strict acceptance remains false.

## Legacy Qwen3-0.6B attention benchmark

The repository defaults this historical per-layer harness to the adjacent
Qwen3-0.6B checkpoint when it exists:

```bash
/home/base/ai/qwen3-0.6b/.venv/bin/python -m decodebench.benchmark --prefill-lengths 128,512,2048 --decode-lengths 128,2048,8192,32768 --output results/qwen3-0.6b.json
```

Useful options:

```text
--phase {both,prefill,decode}
--dtype {auto,float16,bfloat16,float32}
--backends sdpa,flash-attn,flashinfer
--warmup 5
--repeats 20
--seed 0
```

Run python -m decodebench.benchmark --help for the complete interface.

## Dependencies

PyTorch is required. FlashAttention and FlashInfer are optional imports so the
harness remains usable while a backend is being installed or ported. Missing or
unsupported backends appear as SKIP rows with the reason; they are never
silently replaced by another implementation.

```bash
python -m pip install torch
python -m pip install flashinfer-python
python -m pip install flash-attn --no-build-isolation
```

FlashInfer can use a large precompiled cache instead of JIT compilation. The
core and cache versions must match. For this repository's CUDA 13 environment:

```bash
python -m pip install "flashinfer-python==0.6.14"
python -m pip install "flashinfer-jit-cache==0.6.14+cu130" --index-url https://flashinfer.ai/whl/cu130
```

FlashAttention installation is sensitive to the Python, PyTorch, CUDA toolkit,
compiler, and GPU combination. Use a build compatible with the target machine.
The current PyTorch 2.11/CUDA 13 environment has no matching official
FlashAttention wheel, so that backend reports SKIP until a compatible build is
installed.

## Reading results

- latency_ms is the median of synchronized CUDA measurements.
- p20_ms and p80_ms expose run-to-run spread.
- speedup_vs_sdpa uses the matching SDPA case as the baseline.
- max_abs_error, mean_abs_error, and cosine_similarity compare output tensors
  with SDPA in float32.
- peak_extra_mib is peak allocator growth above the already allocated QKV
  tensors. It is not total process VRAM.

CUDA kernels compile and autotune during warmup. The harness intentionally does
not include that one-time startup work in steady-state latency.

## Recorded baseline

results/rtx4070-laptop-cu130.json records 20 warmups and 100 measured runs
per case on the RTX 4070 Laptop GPU. It includes exact package versions,
environment metadata, numerical comparisons, and the explicit FlashAttention
skip reason. Treat it as a machine baseline rather than a universal backend
ranking.

## Custom CUDA decode-attention prototype

`decodebench-cuda` is an inference-only C++/CUDA backend specialized for the
unmodified Qwen3-0.6B decode geometry:

- one query token, 16 query heads, 8 KV heads, and head dimension 128
- contiguous NHD KV-cache layout
- BF16 or FP16 inputs with FP32 dot products, softmax state, and accumulation
- warp-per-query-head execution through 256 cached tokens
- paired-head split-KV execution for longer contexts; each warp maintains two
  independent softmax states while sharing every K/V cache load
- 128-token split partitions, capped at 64, to retain GPU occupancy

- a reusable 0.51 MiB FP32 split workspace per CUDA stream, allocated once
  outside the measured decode path
The shared model environment contains CUDA 13.0 headers and a CUDA 13.3
compiler. Install the pinned 13.0 compiler into an isolated, ignored project
directory so the extension does not modify that environment:

```bash
/home/base/ai/qwen3-0.6b/.venv/bin/python -m pip install \
  --target .toolchains/cuda130 --no-deps \
  -r requirements-cuda-build.txt
```

The first use JIT-compiles the extension for Ada compute capability 8.9. Run
the focused comparison with:

```bash
/home/base/ai/qwen3-0.6b/.venv/bin/python -m decodebench.benchmark \
  --phase decode \
  --backends sdpa,flashinfer,decodebench-cuda \
  --decode-lengths 128,256,512,2048,8192,32768 \
  --warmup 20 --repeats 100
```

`results/decode-prototype-rtx4070-cu130.json` records the tuned prototype.
Against SDPA, its measured speedups were 1.97x at 128 tokens, 1.39x at 256,
1.19x at 512, 1.00x at 2,048, 1.19x at 8,192, and 0.99x at 32,768. It was
competitive with but did not consistently beat FlashInfer. These are isolated
attention latencies, not end-to-end model tokens per second.

The paired-GQA checkpoint is recorded in
`results/decode-gqa2-rtx4070-cu130.json`. In that 100-sample trial, the custom
kernel measured 1.60x, 1.26x, 1.15x, 1.49x, 1.20x, and 1.19x versus SDPA at
128, 256, 512, 2,048, 8,192, and 32,768 tokens respectively. At 32,768 tokens,
paired loading measured 0.674 ms versus 0.701 ms for the initial custom
prototype and 0.765 ms for FlashInfer. Laptop GPU scheduling and clocking still
produce run-to-run variance, so compare saved raw percentile data as well.

`results/decode-workspace-rtx4070-cu130.json` records the allocator-free
checkpoint. After warmup, the custom backend reported about 0.0039 MiB of
incremental allocation per invocation at every tested length, compared with
0.0674 MiB at 2,048 tokens for the allocating split path. The persistent
workspace itself occupies about 0.51 MiB per CUDA stream and can be released
with `clear_decode_workspaces()`.

## Hybrid window and compressed-memory prototype

The opt-in hybrid path keeps an exact recent window and updates FP32 linear
memory banks when tokens are evicted. Its CUDA implementation provides
BF16/FP16 eviction updates, a fixed-capacity exact KV ring, a preallocated
log-structured bank pool for model caches, and a two-stage split-bank read
that fuses the final age/memory-gated mix. Decode and memory primitives are
registered as PyTorch custom operators with fake implementations, so native
calls remain inside full torch.compile graphs. Unsupported geometries retain
the PyTorch reference implementation.

Run the isolated per-layer benchmark with:

```bash
/home/base/ai/qwen3-0.6b/.venv/bin/python -m decodebench.hybrid_benchmark \
  --history-lengths 32768,8192,2048 \
  --window-tokens 2048 --warmup 100 --repeats 300 \
  --output results/hybrid-window-2048-rtx4070.json
```

The recorded RTX 4070 Laptop BF16 checkpoint measured:

| History | Full attention | Complete hybrid step | Speedup | Memory reduction |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 0.1137 ms | 0.1669 ms | 0.68x | 0.94x |
| 8,192 | 0.1479 ms | 0.1490 ms | 0.99x | 3.76x |
| 32,768 | 0.5734 ms | 0.1106 ms | 5.19x | 15.05x |

The complete hybrid step includes one eviction update, exact attention over
2,048 tokens, compressed-memory read, and gated mixing. A later native
tiered-memory pass measured 8.28x to 36.08x faster bank reads and brought a
512-token Qwen3-0.6B hybrid decode from 154.53 to 73.10 ms/token, versus 67.48
ms/token for full SDPA in the adjacent control. See
[the parallel tiered-memory report](docs/parallel-tiered-memory.md).

This establishes a
kernel and memory-scaling baseline only. The 0.5 gate and representative state
values are not a model-quality result; Qwen integration must keep this path
disabled until gates are distilled and perplexity/retrieval regressions pass.

The opt-in Transformers integration now replaces full `DynamicCache` storage
for batch-one Qwen generation. The request-time allocator sizes the exact
window from free VRAM and reserves the complete logarithmic bank hierarchy for
the model's maximum context. Initial prefill remains full causal attention;
single-token decode then reads pinned/recent KV plus compressed age banks.
Once the window is full, eviction and insertion overwrite one circular slot;
the K/V allocation and decode workspace retain stable addresses. The custom
operators and fixed buffers are graph-capture-ready, but automatic whole-model
hybrid compilation remains disabled while Python still rotates the tiered
bank hierarchy and changes its active-bank count at chunk boundaries.

Distill the per-layer/head local-memory and age-level gates from the unmodified
full-attention teacher:

```bash
/home/base/ai/qwen3-0.6b/.venv/bin/python -m decodebench.gate_distillation \
  --model /home/base/ai/qwen3-0.6b/model \
  --text-file training-sample.txt \
  --window-tokens 128 --sink-tokens 4 \
  --output artifacts/qwen-memory-age-gates.pt
```

The first all-layer real-model smoke reduced attention-output teacher loss by
21.35% in ten steps; see
`results/gate-distill-qwen3-0.6b-smoke.json`. It is a pipeline validation,
not a model-quality checkpoint. Batch padding, beam search, and
chunked/speculative decode remain intentionally unsupported.


## Terminal chat with custom decode

The terminal runner keeps Qwen3-0.6B loaded between turns. Transformers SDPA
handles multi-token prefill, then eligible single-token, batch-one decode calls
use `decodebench-cuda` directly on zero-copy views of Transformers' KV cache.

Start an interactive session:

```bash
cd /home/base/DecodeBench
/home/base/ai/qwen3-0.6b/.venv/bin/python -m decodebench.chat
```

The first custom-kernel use may JIT-compile the extension. Inside the chat:

- `/reset` clears conversation history
- `/stats` repeats the last throughput and attention-dispatch counters
- `/exit` or `/quit` stops the process

Run a one-shot smoke test:

```bash
/home/base/ai/qwen3-0.6b/.venv/bin/python -m decodebench.chat \
  --prompt "Reply with exactly one word: hello" \
  --max-new-tokens 4 \
  --temperature 0
```

The validated smoke test returned `hello` and reported 28 SDPA prefill calls
plus 28 custom decode calls, one per Qwen layer for each executed model step.
Each response also reports output tokens per second. The first response includes
runtime warmup; use later turns for steady-state measurements.

Use the same terminal program with pure PyTorch SDPA for an end-to-end control:

```bash
/home/base/ai/qwen3-0.6b/.venv/bin/python -m decodebench.chat \
  --attention-backend sdpa
```

Compile exact SDPA decode against a fixed-capacity static cache with:

    /home/base/ai/qwen3-0.6b/.venv/bin/python -m decodebench.chat \
      --attention-backend sdpa --compile

Compilation is a one-time startup cost for the persistent process. If the
requested backend/device is unsupported, or warmup fails, the runner reports
the reason and continues with eager dynamic-cache generation.


Useful controls include `--max-context`, `--max-new-tokens`, `--dtype`,
`--temperature`, `--top-p`, and `--thinking`. The custom path currently
requires Qwen's head dimension 128, two query heads per KV head, batch size one,
and no sliding-window or padded attention mask. Unsupported calls safely fall
back to SDPA.

## Local chat UI

Start the browser chat with one command:

```bash
./run-ui.sh
```

The web server defaults to exact SDPA with --compile: it allocates the static
cache at --max-context, compiles two decode steps during startup, and reports
warming, compiled, or eager-fallback through its status API. Use --no-compile
when startup latency matters more than steady-state speed.

The server opens `http://127.0.0.1:7860` automatically, loads the same local
Qwen checkpoint as the terminal chat, streams each response, and shows live
output tokens per second. The completed response also reports output tokens,
elapsed time, custom decode calls, and SDPA fallback calls. Conversation state
stays in memory until the UI is reset or the process stops.

The UI includes a technical methodology page at
`http://127.0.0.1:7860/methodology`. It documents the kernel, full-model,
serving, cache-reuse, agent, load, and thermal optimizations and experiments.
The page reports the recorded results, artifact paths, measurement rules,
failed acceptance gates, and the exact behavior of the single-session demo.

Multi-turn requests retain their KV cache. Each new complete prompt is matched
against the cached token stream, safely cropped to the longest common prefix,
and prefills only the changed suffix. The UI reports reused and newly prefetched
prompt tokens. The token-level API intentionally leaves messages, tools, source
provenance, and scheduling to an external orchestration layer; see
[the session-native inference guide](docs/session-inference.md).

For a quick demonstration:

1. Wait for the status indicator to report that the runtime is ready.
2. Open **Methodology** to explain the experiment and the meaning of each metric.
3. Return to **Demo** and send a prompt that asks for a detailed explanation.
4. Ask a focused follow-up and compare prompt reuse with the reduced prefill.
5. Select **New session** to clear the cache and restore a cold baseline.

All terminal-chat model controls work here too. For example, run a pure SDPA
comparison without opening the browser automatically:

```bash
./run-ui.sh --no-compile --no-open
```

## SWE-bench Mini

The SWE workflow uses a deterministic 12-task subset of the official
[SWE-bench Lite oracle-retrieval dataset](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite_oracle).
It favors short prompts, one-file changes, small gold patches, and at most three
fail-to-pass tests. Gold patch statistics are used only to select the easy
subset; solution patches are never written into model prompts.
The downloader strips the Oracle dataset's bundled example output so small
models cannot inflate results by copying its demonstration patch.

Download the suite:

```bash
/home/base/ai/qwen3-0.6b/.venv/bin/python -m decodebench.swebench download
```

Run a quick three-task generation benchmark:

```bash
/home/base/ai/qwen3-0.6b/.venv/bin/python -m decodebench.swebench run \
  --limit 3 \
  --max-tokens 256 \
  --output-dir results/swebench-mini/qwen3-0.6b-smoke
```

Remove --limit and use the default 512 output tokens for the complete mini
suite. Each run produces:

- predictions.jsonl in the format expected by the official harness
- generations.jsonl with raw output and per-request token/timing information
- metrics.json with aggregate prompt tokens, output tokens, tokens per second,
  structurally complete diff rate, truncation count, backend, model, GPU, and
  run settings

For an attention-kernel comparison, keep the task manifest, seed, model,
max-model-len, max-tokens, batch size, and thinking setting unchanged. Change
only the runtime/kernel selection, using --attention-backend when it maps to a
vLLM backend.

Official resolved-rate scoring applies each generated patch and runs repository
tests in Docker. Install the
[official SWE-bench harness](https://www.swebench.com/SWE-bench/guides/quickstart/)
and run:

```bash
python -m pip install swebench
python -m decodebench.swebench evaluate \
  --predictions results/swebench-mini/qwen3-0.6b-baseline/predictions.jsonl
```

The Docker daemon must be running. Image downloads can consume substantial disk
space, so the wrapper defaults to one worker and environment-level caching.
If Docker reports a socket permission error, add the current user to the
`docker` group and start a new login session before running the evaluator.

## Tests

The suite covers CPU fallbacks and CUDA kernels; CUDA tests skip when no GPU
is available:

```bash
python -m unittest discover -s tests -v
```
