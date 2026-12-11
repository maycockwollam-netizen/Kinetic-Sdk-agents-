# 09 — Risk register (M0)

Severity P0–P3. Findings grounded in the baseline audit.

| ID | Severity | Finding | Root cause | Fix (milestone) | Regression test |
|---|---|---|---|---|---|
| IR-1 | P1 | No goal model → agent can misread/assume | planning folds goal into a string | `goal.py` + analysis/validation (M1) | goal-understanding scenarios |
| IR-2 | P1 | No uncertainty model → ignores missing/contradictory evidence | confidence is implicit | `uncertainty.py` (M5) that feeds decision/strategy | uncertainty / confidence tests |
| IR-3 | P1 | Decisions not explainable / policy-unclassified | loop control flow implicit | `decision.py` (M3) | decision-eval tests |
| IR-4 | P1 | No strategy adaptation + history | loop uses FLASH/MAX/escalate only | `strategy.py` (M4) with anti-oscillation | strategy-change tests |
| IR-5 | P1 | Reflection is heuristic & unbounded | `reflection_on_error` nudge only | `reflection.py` bounded (M6) | correction/cycle tests |
| IR-6 | P1 | Six capabilities not orchestrated | scattered | `orchestration.py` (M7) | full pipeline + parity |
| IR-7 | P2 | LLM may self-declare confidence | no calibration guard | `ConfidenceAssessment.calibrated` false for model (M5) | confidence-source test |
| IR-8 | P2 | Intelligence must not bypass security | separation not explicit | proposals only through Agent controls; doc (XIII) | no-permission-bypass test |

## Classification target
IR-1..IR-7 FIXED + TESTED; IR-8 FIXED + TESTED (advisory-only contract).
DEFERRED: RL / online self-training; calibrated probability model; real
marketplace of strategies.

## Guardrails
- An intelligence proposal never grants permission, skips
  `ToolExecutionRegistry`, disables verification, or expands task scope.
- Budgets/deadlines/cancellation are honored in every engine.
- No chain-of-thought stored; only decision rationale + structured evidence.