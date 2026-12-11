# 06 — Uncertainty model (M5 design)

## Categories (>= the required set)
`MISSING_INFORMATION`, `AMBIGUOUS_REQUIREMENTS`, `CONFLICTING_EVIDENCE`,
`LOW_QUALITY_EVIDENCE`, `UNKNOWN_TOOL_BEHAVIOR`, `UNCERTAIN_EXECUTION_OUTCOME`,
`MODEL_DISAGREEMENT`, `UNVERIFIED_ASSUMPTIONS`, `INSUFFICIENT_CONTEXT`.

## Records
- `UncertaintySignal(category, evidence_id, description, weight)`
- `UncertaintyAssessment(signals: tuple, unresolved: tuple)` —
  `resolved(signals)` removes those that have been addressed.
- `ConfidenceAssessment(source: ConfidenceSource, score: float, calibrated=False)`
  where `ConfidenceSource ∈ {MODEL_REPORTED, EVIDENCE_BASED, EXECUTION_BASED,
  POLICY_BASED}`. A model-reported score is always `calibrated=False` — never
  treated as an accurate probability. Evidence-/execution-based scores are
  derived from real signals.

## Resolution
`UncertaintyResolver.strategy(assessment, policy) -> ResolutionAction`
∈ `{GATHER_MORE_EVIDENCE, VERIFY_WITH_TOOL, ASK_USER, SWITCH_SAFER_STRATEGY,
PAUSE, REFUSE}`. The action is a **proposal**; execution only happens through
existing controls (tool call, user message, strategy switch, pause/stop).

## Effect on decisions
An unresolved uncertainty lowers the evidence-based confidence of affected
decision options and may flip a `ALLOWED` decision to `REQUIRES_APPROVAL` or
add a `REFUSE`/`PAUSE` recommendation — so the module is not just a score. It
feeds Goal Understanding (missing/ambiguous), Reasoning (require info),
Decision (penalty), Strategy (switch safer).