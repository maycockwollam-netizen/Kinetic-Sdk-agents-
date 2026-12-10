# LLM Evaluation Engine (PR #187) — Reader

Run `examples/observability_evaluation.py` (fake client) for an end-to-end run.

## Responsibility
Reproducible, offline quality evaluation of LLM responses — datasets, built-in
(and custom) evaluators, a sync/async runner, scoring, baselines and regression
detection. Deterministic evaluators never call an LLM; evaluation never enters
the production request hot path; regression never changes routing.

## Architecture
`kinetic_sdk/llm/evaluation/`:
- **models.py** — `EvalCase`, `EvalInstance` (case + response + tool_calls +
  latency/usage/cost/reliability signals), `EvalResult`
  (evaluator_id/version, passed, score 0..1, reason, evidence).
- **datasets.py** — `EvaluationDataset` (validated, deterministic order, stable
  case ids, versioned) with JSON + JSONL import/export.
- **evaluators.py** — `Evaluator` ABC + deterministic `normalize_text`.
- **evaluators_builtin.py** — `ExactMatchEvaluator`, `ContainsEvaluator`,
  `StructuredOutputEvaluator`, `ToolCallEvaluator`,
  `CapabilityComplianceEvaluator`, `LengthConstraintEvaluator`,
  `LatencyEvaluator`, `CostEvaluator` (actual vs estimated marked; unknown cost
  fails), `ReliabilityEvaluator`. Missing data fails with an explicit reason
  (never treated as passing).
- **runners.py** — `EvaluationRunner(evaluators, concurrency, timeout)`:
  `evaluate`, `evaluate_dataset`, `evaluate_async`; bounded concurrency;
  evaluator failures are isolated (the batch is preserved); timeout per
  evaluator.
- **scorers.py** — `per_evaluator`, `pass_rate`, `weighted_total` (weighted only
  when weights configured).
- **reports.py** — `EvaluationReport` (run_id, dataset/evaluator/model/policy
  versions, per-evaluator, pass rate, coverage, latency/cost/reliability
  summaries) with `to_dict`/`to_json`/`to_markdown`.
- **baselines.py** — `Baseline` (full provenance) + `BaselineStore`
  (InMemory / JsonFile) with EXPLICIT promotion (`replace=True`; no silent
  overwrite, no auto-promotion).
- **regression.py** — `compare(baseline, current, thresholds, severities)`
  -> `RegressionReport` (PASS / REGRESSED / NOT_EVALUATED). Handles missing
  metrics (never zero), dataset/evaluator version mismatch (warning /
  NOT_EVALUATED), and flags a regression only when the delta exceeds the
  configured threshold (noise-tolerant). Never changes routing.

## Dataset format (JSON)
```
{"name": "coding-agent-v1", "version": 3, "cases": [{"case_id": "c1",
 "input": "...", "expected": "...", "required_properties": [], "tags": []}]}
```
JSONL = one case object per line.

## Built-in evaluators
`ExactMatch`, `Contains`, `StructuredOutput` (JSON + required keys),
`ToolCall` (expected name/args; does not execute tools), `CapabilityCompliance`,
`LengthConstraint`, `Latency`, `Cost`, `Reliability`. Each returns
`EvalResult` with `passed`/`score`/`reason`/`evidence`.

## Custom evaluators
Subclass `Evaluator`, implement `evaluate(instance) -> EvalResult`, pass to
`EvaluationRunner`. No code changes inside the SDK.

## Runner & scoring
`runner.evaluate(instances)` / `evaluate_dataset(ds, responses)` /
`evaluate_async(...)`. `per_evaluator` shows passed/total/rate/avg_score;
`pass_rate`; weighted total only when weights given. Reports export JSON and
Markdown.

## Baseline management & regression
`Baseline.from_report(name, report)` -> `store.save(baseline)`; promote only
with `replace=True`. `compare(baseline, current, thresholds=...)` yields per-
metric deltas and a status; a version mismatch sets NOT_EVALUATED with a
warning; missing metrics are marked MISSING (never zero); a delta below its
threshold is PASS (measurement noise is not a regression).

## Security
Datasets/reports hold only case/response data provided by the caller (no raw
user prompts by default); no secrets are read; nothing is auto-sent to any
external model (deterministic evaluators only; an LLM-as-judge is an OPT-OUT
extension, not implemented here).

## Hardening (PR #188)
- `StructuredOutputEvaluator` with `required_keys` requires an OBJECT (an empty
  array never passes); missing responses are COUNTED in the report (never
  silently empty-string evaluated, never a pass); a run with zero results
  reports pass_rate 0.0 (no vacuous PASS).
- Regression `compare()` returns NOT_EVALUATED when no comparable metrics exist
  (missing != zero; version mismatch already guards too).
- `CostEvaluator(currency=...)` rejects currency mismatch; the report's cost
  aggregate refuses to SUM mixed currencies (flags `mixed_currency`).

## Limitations
- Latency/Cost/Reliability evaluators need the corresponding `EvalInstance`
  fields; a missing signal makes the evaluator fail explicitly (never "pass").
- No production online LLM judge, no auto-benchmarking, no auto model/routing
  changes (out of scope); regression severity is configurable but not auto-acted on.
- `weights` are required for weighted scores (no invented weights).