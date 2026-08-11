# Agent orchestration handoff

## Status and scope

This document is the integration contract for a future repository that owns
financial-research agents, tools, and orchestration. KernelCubed remains a
prototype inference service and benchmark repository. It should provide one
memory-bounded Qwen engine, deterministic request behavior, and evidence-rich
artifacts; it should not become the business workflow engine.

Qwen describes the 0.8B checkpoint as appropriate for prototyping,
task-specific fine-tuning, and research or development. Treat that as the
capability baseline, not a claim that the model is ready to make unsupervised
financial decisions. See the official
[Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B).

## Current readiness

The measured evidence supports a shared prototype service, not an autonomous
finance agent:

- The earlier 32-token vLLM control proves token-level continuous admission,
  cancellation/recovery, FIFO sessions, and four-request scaling on this GPU.
- The [raw and harness capability runs](agent-eval.md) are authentic,
  natural-stop traces, but each passes only 1/8 exact cases. Harness retry
  improves protocol completion from 2/8 to 5/8 without improving the score and
  can weaken source grounding.
- The
  [forced 256--512-token smoke](../results/qwen35-0.8b-agent-soak-smoke-256-512-dev4a7a347.json)
  completes and cleans up 1/2/4/8 logical-agent traffic, but strict solo-hash
  parity fails above one agent. Its text is load only, never finance evidence.
- The
  [sustained checkpoint](../results/qwen35-0.8b-agent-soak-20m-256-512-dev37ccd16.json)
  is incomplete after a thermal-safety interruption and has no terminal
  acceptance state. A staged, cooled, temperature-bounded rerun is pending.

Keep these four claims separate in downstream status pages and release gates.

## Deployment shape

```mermaid
flowchart TD
    O["Future orchestrator: transcripts, policies, tools, retries"]
    A["KernelCubed VLLMRuntime: admission, FIFO, streaming, cancellation"]
    S["One shared vLLM AsyncLLM scheduler"]
    G["One Qwen3.5-0.8B weight copy on the RTX 4070"]
    O -->|"complete tokenized prompt for every turn"| A
    A -->|"requests from different logical sessions"| S
    S -->|"up to 4 active sequences by default"| G
```

There is one `AsyncLLM`, one model instance, and one GPU-resident weight copy.
An “agent” is a logical request stream, not another model replica. The accepted
prototype profile permits eight logical sessions but configures
`max_num_seqs=4`; therefore the eight-agent tier intentionally queues work over
four active engine slots. It must be described as queued overload, never as
eight simultaneously resident models.

Here, the accepted profile refers to the earlier 32-token control workload.
The forced 256--512-token smoke uses the same eight-session/four-slot shape but
is not accepted because concurrent outputs fail strict solo-hash parity. The
capacity description remains valid; exact long-output replay does not.

Every turn submits its complete, already-tokenized prompt. A logical session
adds admission, ordering, and telemetry only. It does not own a private vLLM
KV-cache handle and it does not preserve conversation state inside the engine.
Optional vLLM prefix caching is global and content-addressed, not private
session state; it is disabled in the validated low-memory profile. The vLLM
Qwen recipe also calls out that prefix caching for the relevant Mamba cache
mode is experimental, so any future enablement needs its own correctness and
memory ablation. See the official
[vLLM Qwen3.5 recipe](https://docs.vllm.ai/projects/recipes/en/stable/Qwen/Qwen3.5.html).

## Runtime request contract

The future orchestrator should wrap `VLLMRuntime` behind its own stable service
interface rather than importing vLLM directly.

### Session and ordering

- Create a unique session before generation and delete it only while idle.
- Calls admitted to the same session execute FIFO under a per-session lock.
- Calls from different sessions may overlap and are continuously scheduled by
  the shared engine.
- `max_sessions` limits registered logical sessions. `max_pending_requests`
  limits admitted active plus queued requests. Neither changes the number of
  active vLLM sequence slots.
- The orchestrator owns the transcript and must render/tokenize the entire
  conversation, including exact tool results, before each call.

### Request and result

`stream_generate` accepts `session_id`, a non-empty sequence of integer
`prompt_ids`, a positive `max_new_tokens`, sampling controls, and an optional
globally unique `request_id`. Prompt plus output budget must not exceed
`max_context`.

Each nonterminal `VLLMStreamChunk` carries normalized token and text deltas,
the cumulative generated-token count, and no final result. Exactly one terminal
chunk has `finished=true` and carries a `VLLMGenerationResult`. `generate`
collects that stream and returns the same final result.

The final result binds the request and session IDs to output token IDs, exact
output text, finish reason, prompt and cached-prompt token counts, adapter queue
wait, optional engine queue wait, time to first token, generation time, and
end-to-end time. Persist token IDs when reproducibility matters; decoded text
alone is not an exact output identity.

### Cancellation and deadlines

- Allocate the request ID before starting generation when cancellation may be
  needed before the first token.
- `cancel(request_id)` returns `true` only for a newly requested cancellation
  of an admitted request. It returns `false` for unknown, completed, or already
  canceled requests.
- Cancellation before engine submission prevents submission. Cancellation
  after submission aborts the vLLM request. Consumer cancellation and runtime
  exceptions also trigger best-effort abort and accounting cleanup.
- The orchestrator owns deadlines. On timeout it should cancel the exact
  request, await cleanup, record a terminal error event, and decide whether the
  higher-level step is retryable.
- Closing the runtime rejects new work, cancels admitted requests, and performs
  one shared engine shutdown. Use the async context manager at process scope.

### Backpressure and errors

When pending capacity is reached, admission raises a runtime error instructing
the caller to retry after work completes. Do not spin. The future service layer
should translate this into a typed retryable overload response with bounded
exponential backoff, jitter, a deadline, and queue-depth telemetry.

Treat invalid sampling, empty prompts, context overflow, duplicate IDs, and
unknown sessions as non-retryable caller errors. Treat cancellation as its own
terminal state. Engine stream/protocol failures may be retried only at the
orchestration step boundary and only when the tool policy says replay is safe.
Never automatically replay a side-effecting tool action.

## Ownership boundary

KernelCubed owns:

- one engine lifecycle and its low-memory configuration;
- logical-session admission and per-session FIFO;
- token streaming, normalized final results, cancellation, and cleanup;
- scheduler-facing timing and cache telemetry;
- capability-trace and serving-load benchmark artifacts.

The future orchestration repository owns:

- durable sessions, full transcripts, context selection, and chat templates;
- plans, agent roles, task graphs, budgets, deadlines, and retry policy;
- tool registration, argument validation, authorization, execution, and
  idempotency;
- evidence/source lineage, finance-specific checks, and human approval gates;
- secret management, network policy, audit retention, redaction, and access
  control;
- user-facing APIs, persistence, observability, and recovery after restart.

The 32 GiB host RAM is useful for the operating system page cache, tokenizer,
fixtures, artifacts, and the future orchestration process. The current runtime
does not configure CPU KV-cache or weight offload, so host RAM must not be
reported as extra VRAM. Add offload only behind a separate latency, throughput,
and memory experiment.

## Recommended build order

1. Put constrained decoding around a compact action envelope and final-answer
   schema. Keep an unconstrained raw path for capability measurement.
2. Build a dynamic evidence allowlist from tool results and reject unobserved
   source IDs. Normalize only safe deterministic lookup aliases and log both
   raw and normalized arguments.
3. Make repair short, JSON-only, semantics-preserving, and reject it if
   grounding worsens. Do not use a general second free-form generation.
4. Expand held-out evals by routing, schema, execution, multi-step state,
   numeric/units, grounding, injection, and termination; then distill or
   fine-tune against the broader training split.
5. Resolve or explicitly contain cross-batch token nondeterminism before any
   workflow depends on exact replay. Do not silently substitute semantic
   similarity for the existing strict gate.
6. Complete the pending thermal-safe 1/2/4/8-agent validation before selecting
   service limits or claiming sustained capacity.

These changes are generic small-model scaffolding, not case-specific answers
for the eight committed fixtures.

## Integration checklist

1. Pin model revision, tokenizer/chat-template hash, vLLM version, runtime source
   hash, and effective engine arguments for every run.
2. Keep the inference process local and text-only unless a multimodal workload
   is deliberately introduced. The vLLM recipe notes that text-only mode skips
   the vision encoder and frees memory for KV cache.
3. Use one long-lived engine. Do not start one engine per agent.
4. Reconstruct the full prompt on every turn and make session IDs stable only
   for FIFO/admission purposes.
5. Bound sessions, pending requests, context tokens, output tokens, tool calls,
   tool result bytes, retries, and wall time.
6. Keep capability evaluation and load testing separate as specified in
   [agent-trace-schema.md](agent-trace-schema.md) and
   [agent-load-testing.md](agent-load-testing.md).
7. Treat output-token hashes as batch-shape-sensitive until the long-output
   parity finding is resolved; persist prompts, tokens, runtime options, and
   batch/concurrency context for replay analysis.
8. Require human review before financial research affects a portfolio, order,
   external communication, or any other consequential action.

## External references

- [Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- [vLLM Qwen3.5 deployment recipe](https://docs.vllm.ai/projects/recipes/en/stable/Qwen/Qwen3.5.html)
- [vLLM serving benchmark CLI](https://docs.vllm.ai/en/latest/cli/bench/serve/)
