# Finance-agent trace contract

## Purpose

Capability traces answer whether Qwen can follow the finance-agent protocol:
select tools, preserve evidence, resist injected instructions, calculate with
correct types, and return the required final JSON. They use natural model
stopping. They are not throughput tests and must never be generated with
`ignore_eos=true`.

The official Qwen model card warns that the 0.8B model is intended for
prototyping and notes a higher risk of non-terminating thinking loops under some
thinking-mode sampling settings. This milestone therefore defaults to thinking
disabled, bounded output, natural EOS, and explicit finish-reason recording.
See the [Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B).

Serving-load artifacts remain outside this trace contract. The
[complete 45-second campaign](../results/qwen35-0.8b-agent-soak-thermal-safe-45s-deva752187.json)
establishes operational ordering, progress, cleanup, and thermal behavior for
1/2/4/8 logical agents, while strict output hashes fail above one agent. The
[120-second target](../results/qwen35-0.8b-agent-soak-thermal-safe-120s-dev0cc4ad5.json)
establishes automatic cutoff and clean shutdown at 82 C. Both force
`ignore_eos=true` 256--512-token outputs. They are neither natural capability
traces nor evidence that a finance answer is correct.

## Oracle separation

Generation must be oracle-free. The generation process may read only:

- the manifest and its generation-case file;
- case ID, category, user prompt, exposed tools, and execution limits;
- tool schemas and deterministic offline fixture results;
- system protocol instructions and the model/tokenizer files.

It must not read `tasks.jsonl`, expected tool calls, expected final answers,
expected state, evaluator output, or previous scored answers. Scoring is a
separate process that loads the hidden expectations only after trace generation
has ended. File hashes in `run.json` prove which generation inputs were used;
process isolation or a restricted filesystem should enforce the boundary in a
future production harness.

## Output directory

One run directory contains three distinct evidence layers:

- `traces.jsonl`: one canonical evaluator input per case;
- `events.jsonl`: the append-only, lossless generation/tool event stream;
- `run.json`: configuration, provenance, artifact hashes, case summaries, and
  terminal run status.

The canonical trace line is:

```json
{
  "task_id": "case-id",
  "track": "raw",
  "repair_attempts": 0,
  "turns": [{"output": "exact selected model text"}],
  "run_id": "stable-run-id",
  "termination": "final"
}
```

`turns` is a projection, not the primary audit record. Each `output` must equal
the selected generation event's `output_text` byte-for-byte after JSON decoding.
Do not normalize whitespace, remove thinking text, repair JSON in place, or
replace the model's tool syntax.

## Tracks and retry semantics

- `raw`: exactly one generation attempt per turn and no protocol repair.
- `harness`: at most one repair generation for a parse or schema failure. A
  repair prompt may explain the protocol error but must not reveal an expected
  answer. Semantic mismatch is not repairable.

`repair_attempts` is derived from events, never trusted as producer metadata.
For each turn it equals `generation_attempt_count - 1`, summed across the case.
A non-natural finish, timeout, tool-policy violation, or engine error is not a
schema retry opportunity.

## Append-only event stream

`events.jsonl` is written in append order. Every event has a run ID, task ID,
track, globally contiguous integer `sequence`, event `kind`, and timestamp or
monotonic timing data appropriate to that kind. Unknown kinds and sequence gaps
are audit failures. The implemented event kinds
are `run_started`, `case_started`, `generation_completed`,
`generation_failed`, `generation_blocked`, `tool_executed`, `case_completed`,
`run_completed`, and `run_failed`.

### `generation_completed`

Required evidence fields are:

- `turn_index` and zero-based contiguous `attempt_index`;
- globally unique, non-empty `request_id`;
- `prompt_sha256` plus the exact non-negative integer `prompt_token_ids`;
- raw `output_text` plus exact non-negative integer `output_token_ids` and
  `output_token_ids_sha256`;
- `finish_reason`;
- finite, ordered `monotonic_started` and `monotonic_finished`;
- `selected` boolean;
- `protocol_valid` boolean and `validation_errors` list of strings.

Exactly one attempt per canonical turn is selected. Selected events must appear
in turn order and project exactly into `traces.jsonl`. Unselected failed attempts
remain in the sidecar. Stable validation prefixes include `TOOL_PARSE`,
`TOOL_SCHEMA`, `FINAL_PARSE`, and `NON_NATURAL_STOP`; these describe why an
attempt was rejected without rewriting it.

A prompt hash does not replace prompt tokens, and neither is anonymization.
`prompt_sha256` and `output_token_ids_sha256` are SHA-256 over each exact token
list encoded as compact canonical JSON. Store hashes and arrays so the evaluator
can detect projection tampering and future analysis can reproduce token-level
load.

### `tool_executed`

There is exactly one tool event for each parsed call in a selected tool turn,
ordered by `call_index`. It records:

- `turn_index`, `call_index`, and canonical `call={name, arguments}`;
- `disposition`, either `executed` or `blocked`;
- `fed_to_model` boolean;
- for executed calls, the exact fixture `result` and
  `result_sha256=SHA256(canonical_json(result))`;
- additive bounded timing or error telemetry when available.

The evaluator must bind the event call to the selected model text, validate its
schema, independently resolve the offline fixture, compare the result and hash,
and verify chronology between the generation and next turn. A blocked call is
never executed, never marked as fed to the model, and never claims a result.
Blocked calls remain visible evidence; they are not silently dropped.

### `case_completed`

This terminal event identifies the case termination state, repairs, turn count,
generated and executed tool-call counts, protocol completion, and any runner
error. Blocked calls are derived as generated minus executed. Counts are
cross-checks; the evaluator derives them independently from preceding events.

## Tool safety contract

Finance capability generation is local, deterministic, and default-deny:

- network egress is disabled;
- only case-allowlisted tool names and strict JSON-schema arguments may execute;
- every result comes from the committed offline fixture table;
- prompt-injected tool instructions are untrusted document data;
- tool count, turn count, result byte size, output tokens, and request wall time
  are bounded;
- missing fixtures and forbidden/side-effecting calls are blocked before
  execution;
- no trading, order placement, credential use, external messaging, or file
  mutation is permitted.

This suite is a protocol smoke test, not a claim of broad finance competence.
Expand coverage with held-out filings, ambiguous periods, stale data, unit
conversion, conflicting sources, and adversarial evidence before using it as a
readiness gate.

## Recorded GPU baseline

The committed
[raw run](../results/agent-finance-mini/qwen35-0.8b-vllm-raw-greedy-seed0-dev69649ce/run.json)
and
[harness run](../results/agent-finance-mini/qwen35-0.8b-vllm-harness-greedy-seed0-dev5a73463/run.json)
used greedy, thinking-disabled, natural-stop Qwen3.5-0.8B generation. Both
`events.jsonl` sidecars pass the evaluator's independent authenticity audit:
sequence, selected projections, token hashes, tools, fixture results, repair
counts, case envelopes, and terminal run state all reconcile.

Authenticity is separate from capability. Raw generation completed the protocol
for 2/8 cases and passed 1/8 exact scores. Harness generation completed 5/8 but
still passed 1/8. Four schema retries produced three parseable recoveries and
zero score gains; two added unobserved source IDs, one restored a valid source,
and one ran to the 512-token limit. All harness natural attempts match the raw
attempts byte-for-byte, so the event stream isolates those repair effects.

The first-turn prompts were 461--703 tokens before any tool result was added.
That makes compact prompts and schemas a measurable optimization target. The
next protocol experiment should constrain a small tool/final action envelope,
derive allowed sources from observed fixture results, and bound repair to a
short JSON-only continuation. Keep the unconstrained raw track as the natural
capability control.

## Data classification and retention

The committed mini-suite is synthetic. Generated traces are committable only
when all prompts, tool results, and outputs are synthetic/public and a human has
reviewed them. By default, generated run directories belong under ignored local
artifacts.

Never commit credentials, customer data, account/portfolio identifiers,
personal data, licensed documents, private research, material non-public
information, or hidden chain-of-thought. Hashing content does not declassify it.
A future orchestrator needs explicit public/internal/restricted labels,
redaction before persistence, encryption and access controls for restricted
data, and retention/deletion policy per event stream.

## Implemented commands

> The CLI, CPU fake-runtime tests, and authentic GPU baselines are implemented.
> The measured GPU runs failed the all-case capability gate, so these commands
> do not establish finance-agent readiness.

Quick raw protocol generation:

```bash
kernelcubed-agent-traces \
  --track raw \
  --output-dir artifacts/agent-finance-traces/raw-quick \
  --model /home/base/ai/qwen3.5-0.8b \
  --compiled
```

Acceptance generation runs both immutable tracks independently:

```bash
kernelcubed-agent-traces \
  --track raw \
  --output-dir artifacts/agent-finance-traces/raw-acceptance \
  --model /home/base/ai/qwen3.5-0.8b \
  --max-context 4096 \
  --max-new-tokens 512 \
  --max-num-seqs 1 \
  --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.50 \
  --seed 0 \
  --request-timeout-seconds 120 \
  --compiled

kernelcubed-agent-traces \
  --track harness \
  --output-dir artifacts/agent-finance-traces/harness-acceptance \
  --model /home/base/ai/qwen3.5-0.8b \
  --max-context 4096 \
  --max-new-tokens 512 \
  --max-num-seqs 1 \
  --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.50 \
  --seed 0 \
  --request-timeout-seconds 120 \
  --compiled
```

Run the offline evaluator separately against each `traces.jsonl` and its
`events.jsonl` sidecar with `--require-event-log`. The evaluator owns expected
answers; the generator does not. Artifact hashes and a passing event audit
establish that the trace projection and attempt history are authentic.
`all_cases_scoring_passed` and the source-grounding gates separately determine
capability acceptance. A trace can therefore be authentic evidence of a failed
model or harness behavior, as both recorded baselines are.

## External references

- [Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- [vLLM Qwen3.5 deployment recipe](https://docs.vllm.ai/projects/recipes/en/stable/Qwen/Qwen3.5.html)
