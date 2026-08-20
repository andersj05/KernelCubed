# Hybrid window and compressed-memory attention

## Status

This is an experimental architecture, not a numerically equivalent Qwen
kernel. The exact window can reuse pretrained weights; the compressed-memory
read and its gate need distillation or fine-tuning before quality claims are
meaningful.

The opt-in Transformers 5.14 cache integration now replaces full
`DynamicCache` storage for batch-one Qwen generation. It returns full KV for
the initial causal prefill, then retains only pinned sinks plus the bounded
recent window. Every eviction enters the tiered state, while logical positions
continue increasing independently of physical KV length. Chunked/speculative
decode, beam search, padded batches, and training through this inference cache
are rejected rather than silently producing an invalid mask or memory snapshot.
The exact cache is now a fixed allocation with a sink prefix and circular
recent region. Decode and recurrent-memory CUDA calls are registered custom
operators and pass fullgraph torch.compile tests. Automatic whole-model hybrid
compilation remains disabled because tiered-bank rotations still change Python
metadata and active-bank shapes at chunk boundaries.


## Data path

1. Pin a small prefix of attention-sink tokens.
2. Attend exactly to the pinned prefix and a recent rolling window.
3. Fold evicted tokens into compressed memory.
4. Read both paths during decode and combine them with a per-head gate.

With a fixed exact window, decode no longer scans the full conversation. A
recurrent state has constant cost per bank; optional age banks grow only
logarithmically with conversation length.

The request window is frozen at creation. Growing it after compression cannot
recover exact K/V values, while shrinking it changes the approximation
mid-request. A policy change therefore requires prompt replay.

For `L` layers, `H_kv` KV heads, head width `D`, and `B` bytes per element:

```text
bytes_per_token = L * 2 * H_kv * D * B
```

Qwen3-0.6B BF16 uses `28 * 2 * 8 * 128 * 2 = 114,688` bytes, or 112 KiB,
per exact-cache token. The allocator starts with currently free VRAM,
subtracts a reserve and state budget, applies a utilization ceiling, then
clamps and aligns the token count.

## Compressed path

The first reference uses positive linear-attention features:

```text
phi(x) = elu(x) + 1
M <- M + phi(k)^T v
z <- z + phi(k)
memory(q) = phi(q) M / (phi(q) z + epsilon)
```

`M` is `[kv_heads, feature_dim, value_dim]`; `z` is
`[kv_heads, feature_dim]`. Both accumulate in FP32. Grouped-query heads share
their KV-head state. This transparent feature map is a useful CUDA target but
does not approximate Qwen softmax closely enough to enable without evaluation.

The reference tiered state keeps a binary hierarchy of contiguous history
segments. Each level covers twice as many source tokens and holds up to two
`(M, z, token_count)` banks. Equal-size adjacent banks merge by addition. This
uses `O(log(history_length))` banks and preserves age boundaries for
independently gated reads. With 128-token base chunks, the 40,960-token model
limit reserves at most 21 banks. Model caches preallocate that conservative
pool. The CUDA path reads active banks in parallel and fuses age gating,
normalization, and exact/memory mixing in its second stage.

For query head `h`:

```text
output_h = (1 - sigmoid(gate_h)) * exact_h
           + sigmoid(gate_h) * memory_h
```

The gate starts toward the exact path and must be trained or distilled. An
arbitrary inference-time gate is only an ablation.

## Gate distillation

`decodebench-distill-gates` runs the unmodified full-softmax model as teacher
and captures each selected layer's post-RoPE Q/K/V. For target positions beyond
the exact window it constructs the same sink, recent, and compressed partitions
used by inference, then optimizes only three FP32 values per layer/query head:

```text
memory_weight = sigmoid(memory_logit)
bank_weight(level) = sigmoid(age_intercept + level * age_slope)
```

The level rule extrapolates to new logarithmic banks when inference histories
are longer than the distillation samples. Checkpoints load directly as the
`gates` argument to `enable_hybrid_attention`.

```bash
decodebench-distill-gates \
  --model /path/to/qwen/model \
  --text-file training-sample.txt \
  --window-tokens 2048 --sink-tokens 4 \
  --output artifacts/qwen-memory-age-gates.pt
```

The recorded 128-token, all-layer Qwen3-0.6B GPU smoke used a 32-token window,
two target positions per layer, and ten optimizer steps. Attention-output
teacher loss decreased monotonically from 0.19586 to 0.15404 (21.35%). This
validates capture, gradients, checkpointing, and gate consumption only; one
synthetic prompt is not enough to establish perplexity, retrieval, or
conversation quality. The complete record is
`results/gate-distill-qwen3-0.6b-smoke.json`.

## Acceptance gates

Each CUDA operation must match the PyTorch reference for the same hybrid
algorithm. The architecture must separately be compared with full attention:

- per-layer numerical error and cosine similarity;
- next-token KL divergence and perplexity;
- passkey/needle retrieval and long-dialogue recall;
- SWE-bench Mini quality and end-to-end tokens/second;
- peak KV/state VRAM and synchronized decode latency.

Kernel speed is not an architecture-quality result. A run is invalid if it
silently drops memory, truncates the test, or changes window size between
compared cases.

## CUDA milestones

1. Done: reference state update/read and adaptive window policy.
2. Done: fused FP32 update for evicted BF16/FP16 K/V.
3. Done: CUDA memory read for two Q heads per KV head.
4. Done: parallel tiered-memory read and gating share a two-stage CUDA path.
5. Done: fixed exact-KV ring, direct strided eviction updates, persistent
   workspaces, and compile-visible custom operators.
6. Pending: move tiered-bank rotation/count state out of Python before
   advertising the full hybrid cache as automatically compileable.
7. Pending: profile SASS and patch only demonstrated instruction-level stalls.
8. Done: tiered banks replace evicted Transformers KV and a teacher-trace
   harness distills memory/age gates.
9. Pending: validate distilled gates on held-out
   perplexity, retrieval, dialogue, and SWE-bench evaluations.
