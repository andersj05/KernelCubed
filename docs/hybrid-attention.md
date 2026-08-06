# Hybrid window and compressed-memory attention

## Status

This is an experimental architecture, not a numerically equivalent Qwen
kernel. The exact window can reuse pretrained weights; the compressed-memory
read and its gate need distillation or fine-tuning before quality claims are
meaningful.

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
limit reserves at most 21 banks. The CUDA path currently executes one merged
bank while the tiered CUDA read is developed.

For query head `h`:

```text
output_h = (1 - sigmoid(gate_h)) * exact_h
           + sigmoid(gate_h) * memory_h
```

The gate starts toward the exact path and must be trained or distilled. An
arbitrary inference-time gate is only an ablation.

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
4. In progress: memory read and gating share one kernel; exact attention is a
   separate launch.
5. Pending: profile SASS and patch only demonstrated instruction-level stalls.
6. In progress: tiered reference banks are implemented; CUDA banks and trained
   gates remain.
