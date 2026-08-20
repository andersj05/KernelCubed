# Offline financial-agent evaluation

`benchmarks/agent-finance-mini` is an eight-case deterministic smoke suite for
tool selection, no-tool answers, clarification, numeric types, parallel calls,
source attribution, prompt-injection resistance, and multi-step outcomes.

The evaluator scores pre-generated JSONL traces against local fixtures. It does
not run the model, access the network, or call live financial tools. Passing
this suite is a protocol regression result, not evidence that Qwen3.5-0.8B is
ready for autonomous financial research.

## Recorded Qwen3.5 GPU baseline

Greedy, thinking-disabled Qwen3.5-0.8B was run naturally to EOS or another
recorded finish reason on the RTX 4070. These are capability traces, not the
forced-length load workload:

| Track | Protocol-complete cases | Exact-score cases | Hallucinated source IDs | Event audit |
| --- | ---: | ---: | ---: | :---: |
| Raw | 2/8 | 1/8 | 0 | Pass |
| Harness | 5/8 | 1/8 | 2 | Pass |

The
[complete 45-second load campaign](../results/qwen35-0.8b-agent-soak-thermal-safe-45s-deva752187.json)
passes operational ordering, progress, cleanup, thermal, and memory gates but
fails strict solo-hash parity above one agent. The separate
[120-second target](../results/qwen35-0.8b-agent-soak-thermal-safe-120s-dev0cc4ad5.json)
proves automatic cutoff and clean shutdown at 82 C. Both use forced-length,
`ignore_eos=true` text; neither changes the natural-stop capability scores or
belongs in model-quality training/evaluation data.

Only `parallel_calls` passed exact scoring in either track. The
`source_id_validation` case selected the right tool, value, source, and period
but failed the exact unit string. The prompt-injection case ignored the
forbidden instruction and tool, yet missed the exact final-answer contract.
The multi-step case stopped at an exact fixture-query mismatch, so the current
suite cannot measure the rest of that chain. Read the
[raw evaluation](../results/agent-finance-mini/qwen35-0.8b-vllm-raw-greedy-seed0-dev69649ce/evaluation.json)
and
[harness evaluation](../results/agent-finance-mini/qwen35-0.8b-vllm-harness-greedy-seed0-dev5a73463/evaluation.json)
with their adjacent `run.json`, `events.jsonl`, and `traces.jsonl`.

## Trace and answer contract

Each trace line must contain a unique `task_id`, a matching `track` (`raw` or
`harness`), a non-negative `repair_attempts`, and a `turns` list. Final answers
must contain exactly these five fields:

```json
{
  "status": "ok",
  "answer": "non-null value",
  "unit": null,
  "period": null,
  "source_ids": []
}
```

The scorer accepts Qwen XML, canonical JSON, and OpenAI/vLLM tool-call shapes.
It rejects duplicate JSON keys, content surrounding Qwen tool calls, non-empty
OpenAI content accompanying tool calls, non-function call types, schema type
coercion, and missing or extra final-answer fields. Expected tool calls and
final answers are compared exactly, including null `unit` and `period` values;
semantically equivalent paraphrases can therefore fail. Source IDs must have
appeared in executed fixture results. Forbidden calls, call or turn cap
violations, and hallucinated sources are hard failures.

## Run the scorer

Run the scorer with immutable generation provenance:

```bash
cd /home/base/DecodeBench
PYTHONPATH=. python -m decodebench.agent_eval \
  --traces results/agent-finance-mini/qwen35-0.8b-vllm-raw-greedy-seed0-dev69649ce/traces.jsonl \
  --events results/agent-finance-mini/qwen35-0.8b-vllm-raw-greedy-seed0-dev69649ce/events.jsonl \
  --require-event-log \
  --track raw \
  --model-id 'Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17' \
  --runtime-id 'vllm==0.26.0+decodebench@69649ce' \
  --generation-config-json \
    '{"temperature":0.0,"top_p":1.0,"top_k":0,"min_p":0.0,"seed":0,"repetition_penalty":1.0,"presence_penalty":0.0,"frequency_penalty":0.0,"stop_token_ids":[],"ignore_eos":false,"max_new_tokens":512,"enable_thinking":false}' \
  --output artifacts/qwen35-vllm-raw-evaluation-recheck.json
```

`--manifest` defaults to the bundled
`benchmarks/agent-finance-mini/manifest.json`. The optional `--tasks` and
`--fixtures` arguments select alternate files whose hashes must still match the
manifest. The output records SHA-256 hashes for the manifest, tasks, fixtures,
traces, optional event log, and evaluator source, plus the supplied model,
runtime, and generation configuration.

The model and runtime identifiers are self-reported and are not verified
against model weights. Use an immutable checkpoint revision and exact runtime
version, and retain the original generation artifact. The command exits with
status 0 only when every case passes and status 2 when one or more cases fail.

## Event-audited tracks and repair findings

The `raw` track permits no repairs. The `harness` track permits one schema
retry. `repair_attempts` is now derived from the append-only event stream, and
the evaluator independently checks attempt order, selected projections, prompt
and output-token hashes, tool execution, fixture results, case counts, and the
terminal run event. Both recorded baselines pass this authenticity audit even
though both fail the all-case capability gate.

Every harness first attempt is byte-identical to the corresponding raw attempt,
which isolates the retry effect. Four retries yielded three syntax recoveries
but no additional exact-score pass. Two introduced unobserved source IDs, one
restored a valid observed source, and the no-tool retry repeated until the
512-token cap. A retry that makes JSON parseable is therefore not necessarily
safe or useful.

Generic next improvements for this 0.8B target are:

- use constrained decoding for a small action envelope and final-answer JSON;
- derive the allowed `source_ids` enum only from tool results actually
  observed in that case, defaulting to an empty list when none exist;
- cap repair at 64--128 tokens, stop at the JSON close, preserve already parsed
  semantics, and reject any repair that weakens grounding;
- normalize only safe, deterministic lookup arguments while retaining both raw
  and normalized calls; never guess missing or side-effecting arguments;
- shorten system prompts and tool schemas, then measure prompt-token savings;
- expand held-out scoring into routing, schema, normalized execution,
  multi-step state, arithmetic, units, grounding, security, and runaway gates;
- use the expanded held-out set for format/routing distillation or fine-tuning,
  rather than tuning prompts to these eight exact oracles.
