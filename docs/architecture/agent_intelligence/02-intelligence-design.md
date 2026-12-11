# 02 — Intelligence design (M0)

## Guiding principles
- Pure, runtime-agnostic contracts (ADR-0001 pattern): no `asyncio`/`threading`
  in the engines; sync/async loop wiring is thin.
- Composition over single God module: six engines + one `IntelligenceOrchestrator`
  (M7) that shares ONE `IntelligenceContext` (no per-engine divergent copies).
- Agent Core stays the executor/permission/recovery owner; the intelligence
  layer is advise + coordinate + trace.
- No new provider abstraction / model router (reuse `llm/`); no RL/online
  self-training in this PR; no chain-of-thought storage — only decision
  rationale and structured evidence for audit.

## Packages (adapted reference structure)
```
agent/intelligence/
  __init__.py      (re-exports)
  _context.py      (IntelligenceContext, budgets/deadline/correlation)
  goal.py          (M1)
  reasoning.py     (M2)
  decision.py      (M3)
  strategy.py      (M4)
  uncertainty.py   (M5)
  reflection.py    (M6)
  orchestration.py (M7)
```

## Pipeline (M7, reference flow)
Incoming task → goal understanding → uncertainty assessment → reasoning →
decision → strategy → existing planning/execution → verification → reflection
(correction → reassessment → strategy). Implemented as a deterministic
stateful coordinator that a host drives per stage or as one `run_pipeline`.

## Context model
`IntelligenceContext` owns: `intelligence_run_id`, `task_id`/`session_id`,
`goal`, `strategy_id`, `uncertainty`, `decisions`, `reflections`, `trace`,
plus budget/deadline/cancel flags shared by all engines.

## Safety
The intelligence layer emits *proposals* (`StrategyTransition`,
`CorrectionProposal`, `DecisionResult`) that only take effect through existing
Agent Core controls (permission, approval, execution, verification). It cannot
grant permissions, bypass `ToolExecutionRegistry`, or disable verification.