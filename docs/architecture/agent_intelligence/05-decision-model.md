# 05 — Decision model (M3 design)

## Records
`DecisionContext(task, goal, strategy, evidence, criteria)` →
`DecisionEngine.evaluate(...)`:
- `DecisionOption(id, label, requires_approval, risks, side_effect_class)`
- `DecisionCriterion(id, weight, kind)` (goal_alignment / feasibility / cost /
  latency / risk / dependency / policy / prior_outcome)
- `DecisionEvidence(sources: list[str], quality)`
- `DecisionRisk(desc, severity, mitigation)`
- `DecisionResult(chosen, ranked: list[(option, score)], criteria_scores,
  risks, confidence, requires_approval, explanation, rejected: list[option])`

## Evaluation (deterministic)
Weighted sum over criteria where each (option×criterion) → score in `[0,1]`;
missing evidence contributes a penalty, never a favourable assumption.
`DecisionPolicy.approval_class(option, policy)` returns
`ALLOWED | REQUIRES_APPROVAL | DENIED`. The LLM may assist (LLM-assisted mode)
but the policy class never grants a denied option.

## Explainability
Every result carries: chosen option, criteria used (with weights), evidence
cited, rejected options, residual risks, confidence (with source), and whether
approval is required. No internal chain-of-thought is stored.

## Safety
- A `DENIED` option is never executed (permission/security policy wins).
- `requires_approval` → the option is gated behind the existing
  `ON_PERMISSION_CHECK` hook path (same as #189/#190 confirmation).