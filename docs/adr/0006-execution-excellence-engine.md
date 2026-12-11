# ADR-0006 — Agent Execution Excellence Engine

- Status: Accepted (PR #193)
- Date: 2026-12-11
- Scope: `kinetic_sdk/agent/execution_excellence/` + opt-in Agent wiring

## Context

After #189/#190/#191 (and pending #192), the Agent could plan, execute,
recover and reason, but execution decisions, verification, tool selection and
context handling were implicit. PR #193 adds four coordinated capabilities
over ONE shared context — all advisory (execution/permission/idempotency/
scheduler stay in Agent Core + runtime).

## Decision

Add `agent/execution_excellence/`:
- adaptive.py — strategies + failure classification + bounded Adaptation decisions.
- verification.py — independent, deterministic EV with false-completion prevention.
- tool_orchestration.py — capability matching/selection/sequencing/conflict (advisory).
- context_intelligence.py — relevance/budgeting/compression/retrieval/preservation.
- orchestrator.py — `ExecExcellenceOrchestrator` composing the four + safety invariants.
- Agent/AsyncAgent opt-in `execution_excellence` param + `offer_execution_feedback()`.

Retry is only allowed for safe, transient/retryable failures (reuses #190
taxonomy); permission denials, unknown outcomes and non-idempotent side effects
are never auto-retried. BLOCKED verification can never produce a false
completion; Task Lifecycle transitions stay with CompletionPolicy. The #192
advanced-planning integration is an optional import-guarded hook (deferred
until #192 merges — no duplicate planner built).

## Consequences

37 new tests (unit + behavioral + sync/async parity + safety invariants); full
suite 2231 passed / 11 skipped / 13 deselected; ruff clean; mypy only the
pre-existing env-blocked cli line; architecture baseline regenerated
(0 new cycles). Performance/cost metrics requiring a live runtime are
NOT MEASURED (documented).