# Offline financial-agent evaluation

`benchmarks/agent-finance-mini` is an eight-case deterministic smoke suite for
tool selection, no-tool answers, clarification, numeric types, parallel calls,
source attribution, prompt-injection resistance, and multi-step outcomes.

The evaluator scores pre-generated JSONL traces against local fixtures. It does
not run the model, access the network, or call live financial tools. Passing
this suite is a protocol regression result, not evidence that Qwen3.5-0.8B is
ready for autonomous financial research.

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
cd /home/base/KernelCubed
PYTHONPATH=. python -m kernelcubed.agent_eval \
  --traces results/agent-finance-mini/qwen35-vllm-raw.jsonl \
  --track raw \
  --model-id 'Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17' \
  --runtime-id 'vllm==0.26.0' \
  --generation-config-json \
    '{"temperature":0.0,"max_tokens":128,"seed":0,"thinking":false,"tool_call_parser":"qwen3_coder"}' \
  --output results/agent-finance-mini/qwen35-vllm-raw-eval.json
```

`--manifest` defaults to the bundled
`benchmarks/agent-finance-mini/manifest.json`. The optional `--tasks` and
`--fixtures` arguments select alternate files whose hashes must still match the
manifest. The output records SHA-256 hashes for the manifest, tasks, fixtures,
traces, and evaluator source, plus the supplied model, runtime, and generation
configuration.

The model and runtime identifiers are self-reported and are not verified
against model weights. Use an immutable checkpoint revision and exact runtime
version, and retain the original generation artifact. The command exits with
status 0 only when every case passes and status 2 when one or more cases fail.

## Evaluation tracks and repair limitation

The `raw` track permits no repairs. The `harness` track permits one schema
retry, but `repair_attempts` is currently producer-supplied metadata: the
evaluator does not replay or independently verify retries. A malformed attempt
retained in `turns` remains a failure, while an omitted attempt is visible only
through the reported count.

Treat harness-track results as trustworthy only when the trace producer records
repair counts faithfully. An append-only attempt log is still needed for
independently auditable repair scoring.
