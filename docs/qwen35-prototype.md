# Qwen3.5-0.8B inference prototype

Status: prototype with an accepted single-model baseline. The FLA/causal-conv
path and dynamic cache pass the current 512-token and 8K fixed-batch parity
gates. Multiple persistent logical sessions passed the current isolation and
FIFO lifecycle tests while sharing one model, but model calls still run on one
GPU worker. This is not yet concurrent GPU execution, continuous batching,
soak-proven thread safety, or robust process-level fault isolation.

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
- vLLM 0.26.0 installed, but not used for the results below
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

## Reproducible benchmark

The end-to-end harness records model and tokenizer hashes, hashes for every
local source module that affects the run, package versions, actual functions
attached to all 18 linear layers, GPU metadata, TTFT, inter-token latency,
aggregate throughput, allocator peaks, reachable cache tensor storage, output
hashes, repeat consistency, and batch-versus-serial parity.

Accepted artifacts use schema 3 and benchmark source SHA-256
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

## Shared model runtime

`SharedModelRuntime` owns one model and a registry of independent
`InferenceSession` caches. Callers may enqueue work concurrently. One FIFO
worker owns model execution, so model weights are shared and unsafe overlapping
model calls are prevented. Queued futures can be cancelled; running generation
is not yet preemptible.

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
with the unit tests, this establishes the current FIFO/isolation contract?not
parallel GPU inference or long-soak safety. A request queued behind another
whole generation waited for that generation to finish.

## Correctness and serving boundaries

Implemented gates:

- nested Qwen3.5 config parsing and six-layer KV accounting
- explicit rejection of the incompatible Qwen3 custom kernel
- exact all-Torch-versus-FLA output hashes at 512 tokens
- repeat consistency across every measured run in every accepted artifact
- serial-versus-batch parity at 512 and 8K
- actual recurrent, convolution, and gated-norm dispatch in every artifact
- cache storage measured by reachable unique tensor storage
- conservative recurrent-cache rewind capability
- single-sequence session invariants and protected cache/generation options
- shared-session state isolation, FIFO model ownership, queued cancellation,
  capacity enforcement, and pending-session lifecycle checks
- real-model two-session cached-versus-cold parity smoke

Not yet established:

- continuous or in-flight token-level batching
- variable-length batch membership and fairness
- cooperative cancellation of a running generation
- whole-session CPU park/restore
- safe 32K multi-session capacity, native 262K context, or OOM recovery
- accepted static-cache, compiled, weight-quantized, or MTP configurations
- vLLM/SGLang end-to-end controls on this exact machine
- long-soak cache isolation under request churn
- model quality for financial research or tool use

## Next acceptance gates

1. Establish minimum model viability for the intended agent: tool-schema
   adherence, dated source attribution, deterministic calculations, table and
   unit extraction, calibrated uncertainty, prompt-injection resistance, and
   end-to-end financial-research task completion. Add realistic 256-512-token
   decodes rather than relying only on the current 16/32-token mechanics runs.
2. Benchmark vLLM text-only mode, and optionally SGLang, on this exact machine
   with variable prompt/output lengths and staggered arrivals. Use their
   throughput, tail latency, VRAM, and admission behavior as the control before
   deciding how much custom scheduler work is justified.
3. Replace whole-generation FIFO ownership with explicit prefill/decode steps,
   length-aware continuous batching, per-session RNG, and cancellation at token
   boundaries.
4. Add VRAM admission using separate resident-cache and transient-prefill
   budgets; then implement complete inactive-session snapshots to pageable or
   capped pinned host memory.
5. Test staggered arrivals, variable prompt lengths, batch churn, cancellation,
   exceptions, OOM recovery, and a sustained 1/2/4/8-session soak. Measure safe
   16K and 32K boundaries, then static cache and compilation.
6. Measure weight-only INT8/INT4 after BF16 correctness. Do not downcast the FP32
   recurrent state without long-rollout logit and task-quality parity. Write new
   head-256 attention kernels only if the serving controls identify a real
   remaining bottleneck; only six Qwen3.5 layers use full attention.

Official references:

- [Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- [Transformers Qwen3.5 documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_5)
- [Transformers cache documentation](https://huggingface.co/docs/transformers/v5.0.0/kv_cache)
- [vLLM Qwen3.5 recipe](https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html)
