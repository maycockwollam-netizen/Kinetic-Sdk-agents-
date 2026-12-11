# 04 — Execution flow (M7 design)

## Unified pipeline (stateful, resumable at any engine)
```
start(IntelligenceContext)
 ├─ goal.analyze(task)                -> GoalUnderstandingResult
 ├─ uncertainty.assess(goal)          -> UncertaintyAssessment (+ per-signal)
 ├─ reasoning.orchestrate(goal, unc)  -> ReasoningTrace + STOP_WHEN_ENOUGH
 ├─ decision.evaluate(options)        -> DecisionResult (+ approval class)
 ├─ strategy.select(context)         -> StrategySelection (+ seed for planner)
 ├─ [hand back to Agent Core planning/execution]
 │     execution emits signals (tool failures, stuck, verification)
 └─ (on signal) reflection.reflect -> CorrectionProposal -> reassess (unc/strategy)
finish -> IntelligenceResult
```

## Integration with Agent Core (opt-in constructor)
`Agent(llm, tool_execution_registry=..., ..., intelligence=None)`:
- `IntelligenceOrchestrator.run_pipeline` may run before `_create_plan`; its
  goal brief + seeded strategy are handed to the planner / appended to the task.
- During execution, failure signals (tool error, stuck, verification reject)
  are offered to `reflection` via `agent.intelligence_offer_signal(...)`,
  producing bounded `CorrectionProposal`s that are applied only through the
  loop's existing controls (e.g. strategy-change user message, effort bump,
  inject-extra-evidence) — never bypassing permission/verification.

## State consistency
`IntelligenceContext` is the single source of truth; engines read/write it,
never clone divergent copies. Inputs passed as immutable snapshots where
needed; correlation ids (`intelligence_run_id`, `task_id`, `step_id`,
`session_id`) are propagated into events and the trace.

## Budgets / cancellation
Each engine honors `IntelligenceBudget(max_llm_calls, max_reasoning_steps,
max_strategy_transitions, max_corrections, deadline_monotonic)` and a shared
`cancelled` flag; exhausting a budget or reaching the deadline yields a
graceful STOP outcome (surfaced as `budget_exhausted`), never an infinite loop.