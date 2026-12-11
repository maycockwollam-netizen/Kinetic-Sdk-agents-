# ADR-0004 — Agent Intelligence Engine (goal, reasoning, decision, strategy, uncertainty, reflection)

- Status: Accepted (PR #191)
- Date: 2026-12-11
- Scope: `kinetic_sdk/agent/intelligence/` + opt-in loop wiring

## Context

After #189 (orchestration/task lifecycle) and #190 (durable execution), the
Agent Core could plan, execute and recover but had no explicit model of
intent, reasoning, decisions, strategy, uncertainty or self-correction —
these were implicit in the loop (FLASH/MAX, reflection-on-error nudge,
verification rounds, plan/replan). The PR #191 audit found six concrete gaps
(see `docs/architecture/agent_intelligence/09-risk-register.md`, IR-1..IR-8).

## Decision

Add a pure, runtime-agnostic `agent/intelligence/` package with six engines
and one unified orchestrator over a single shared `IntelligenceContext`:

- `goal.py` (M1), `reasoning.py` (M2), `decision.py` (M3),
  `strategy.py` (M4), `uncertainty.py` (M5), `reflection.py` (M6),
  `orchestration.py` (M7), plus `context.py` (shared budgets/deadline/
  correlation).
- All engines follow the ADR-0001 pattern: no `asyncio`/`threading`, immutable
  data, deterministic, directly unit-testable; no chain-of-thought is ever
  stored (only decision rationale + structured evidence).
- The unified orchestrator emits `intelligence.*` events with
  `intelligence_run_id`/`task_id`/`session_id` correlation and honours budget,
  deadline and cancellation in every engine.
- Advisory-only security boundary: proposals (strategy transitions,
  correction proposals, decision approval classes) are applied ONLY through
  Agent Core controls. The engine cannot grant permissions, bypass
  `ToolExecutionRegistry`, disable verification, or expand task scope.

## Integration
`Agent`/`AsyncAgent` gain an opt-in `intelligence` parameter: before each new
task they run the pipeline, prepend the goal brief (`[Goal understanding]...`)
to the conversation and attach `agent.intelligence_result`. Agent Core
execution/permission/recovery/session stay unchanged.

## Consequences
- Explicit, testable intelligence with 41 new tests (goal, engines,
  orchestration, behavioral scenarios, sync/async parity).
- Full suite 2186 passed / 11 skipped / 13 deselected; ruff clean; mypy only
  the pre-existing env-blocked cli line.
- Multi-process/distributed intelligence, calibrated probabilities and
  RL/online self-training are DEFERRED (no fabricated promise).