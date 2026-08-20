# Parallel tiered memory

This note records the first production-oriented parallelization pass for
DecodeBench's hybrid exact-window plus compressed-memory decode path.

## Why this decomposition

The original tiered read iterated over banks in Python and issued two generic
PyTorch operations per bank: an `index_select` and a batched matrix multiply.
At seven banks, one model layer issued 14 fragmented tensor operations before
mixing the recalled value with exact attention. A focused profile confirmed
those 14 operations per layer and an end-to-end Qwen3-0.6B regression to 154.53
ms/token.

The replacement follows the same high-level decomposition used by
[Flash-Decoding](https://princeton-nlp.github.io/flash-decoding/) and the
sequence-parallel ideas in
[FlashAttention-2](https://arxiv.org/abs/2307.08691): expose an independent
work dimension, produce partial results, then perform a small final reduction.
[Lean Attention](https://arxiv.org/abs/2405.10480) provides a related
stream-K treatment of decode workloads with uneven sequence lengths.

DecodeBench uses memory-bank parallelism:

1. Stage one launches one block for every `(bank, query_head)` pair.
2. Each block computes a gated FP32 numerator and denominator partial.
3. Stage two launches one block per query head, reduces all bank partials,
   applies the distilled memory gate, and mixes with exact attention.
4. Query features are computed once into shared memory per block rather than
   recomputed for every output dimension.

For Qwen3-0.6B with seven banks and 16 query heads, this is 112 independent
stage-one blocks plus 16 reduction blocks. The previous flat native read
exposed only 16 blocks, while the production PyTorch tiered path fragmented
the same work across many launches.

CUDA's execution model schedules independent thread blocks across available
streaming multiprocessors; occupancy is constrained by block count, warps,
registers, and shared memory. See NVIDIA's
[CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
for the underlying scheduling model.

## Storage structure

`CudaTieredLinearMemory` owns geometrically growing FP32 matrix and normalizer
pools. It starts with four slots and doubles only when the active hierarchy
needs more room.

- A pending chunk updates one stable slot in place.
- Completing a chunk relabels that slot as a level-zero bank.
- When a level exceeds its bank limit, its two oldest banks merge in place and
  the second slot returns to the free list.
- Active slot and level tensors change only on structural transitions.
- Partial-reduction workspaces and default gate tensors are persistent and
  reused during decode.
- CPU and unsupported CUDA geometries continue to use the reference
  `TieredLinearMemory` implementation.

This bounds exact KV storage while allowing compressed state capacity to grow
logarithmically with conversation length.

## Cache hot path

The integrated profile found two non-kernel serialization costs:

- one GPU-to-CPU future-position check per layer (28 stream synchronizations);
- six cache-only concatenations per layer for K, V, and position bookkeeping.

Position metadata now remains on CPU, so the validity check does not synchronize
the CUDA stream. A full-window decode fast path compacts
`sink + surviving recent + new token` with one K concatenation and one V
concatenation per layer.

The eviction update keeps the original eight-block kernel for single-token
decode. Multi-token compression chunks use a separate 16-tile grid, exposing
128 blocks for Qwen's eight KV heads. Keeping separate kernels avoids changing
the compiler output of the latency-sensitive one-token path.

## Results

Hardware: NVIDIA GeForce RTX 4070 Laptop GPU, PyTorch 2.11.0 + CUDA 13.0,
Transformers 5.14.1, BF16 K/V with FP32 compressed state.

### Tiered-memory read and mix

All pairs below were measured in the same process using CUDA-event medians,
50 warmups, and 200 repeats.

| Banks | Fragmented PyTorch | Parallel CUDA | Speedup |
|---:|---:|---:|---:|
| 1 | 0.8141 ms | 0.0983 ms | 8.28x |
| 3 | 1.1013 ms | 0.1046 ms | 10.53x |
| 7 | 1.8418 ms | 0.0973 ms | 18.93x |
| 11 | 2.5123 ms | 0.0696 ms | 36.08x |

The non-monotonic CUDA medians reflect laptop clock variation and very short
kernels. The robust result is that the two-launch path remains approximately
constant while the fragmented path grows with bank count.

### Qwen3-0.6B decode

Configuration: batch one, random 512-token prompt, three warmup tokens, ten
measured tokens, exact window 128, sink four, and base memory chunk 32.

| Path | Full SDPA | Hybrid | Hybrid/full |
|---|---:|---:|---:|
| Original fragmented tiering | 64.13 ms/token | 154.53 ms/token | 0.415x |
| Native pool and split-bank read | 64.31 ms/token | 114.57 ms/token | 0.561x |
| Native plus synchronization-free cache | 67.48 ms/token | 73.10 ms/token | 0.923x |

The final run retains 128 physical KV tokens, compresses 397 older tokens into
six active banks, and uses eight allocated pool slots. It reaches 13.68
tokens/s versus 14.82 tokens/s for full SDPA at this short context. Long-context
crossover and model quality remain to be measured.

Structured results are in
[`results/parallel-tiered-memory-rtx4070.json`](../results/parallel-tiered-memory-rtx4070.json).

## Why not assembly yet

No assembly patch was added. The measured bottlenecks were launch fragmentation,
insufficient block-level parallelism, cache allocation, and forced stream
synchronization. Those are architectural issues that SASS edits cannot repair.

Nsight Compute, Nsight Systems, `nvdisasm`, and `cuobjdump` were not
available in the current environment. Assembly should be considered only after
hardware-counter profiling identifies a stable generated-code issue such as
register spilling, a preventable memory transaction pattern, or a missed
instruction-level optimization.

## Next performance targets

1. Replace per-layer exact-window concatenation with a persistent ring buffer,
   then let exact decode consume sink and recent segments directly.
2. Fuse eviction gather with the one-token recurrent-state update to remove the
   strided-cache copy and one launch per layer.
3. Specialize distilled age-gate generation into the split-bank kernel so
   trained gates do not create small intermediate tensors.
4. Capture stable decode intervals in CUDA graphs; recapture only when a memory
   chunk completes or the pool grows.
5. Benchmark 2K, 8K, and 32K end-to-end contexts and run quality evaluation for
   the distilled memory/age gates.
6. Install Nsight tooling and inspect occupancy, achieved bandwidth, registers,
   and generated SASS before deciding whether any assembly patch is warranted.
