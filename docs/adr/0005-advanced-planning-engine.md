# ADR-0005 — Advanced Planning & Task Decomposition Engine

- Status: Accepted (PR #192)
- Date: 2026-12-11
- Scope: `kinetic_sdk/agent/planning_engine/` + `AdvancedPlanner` Agent adapter

## Context

After #189 (task lifecycle), #190 (durable execution), #191 (intelligence), the
Agent could plan flat step lists, execute, recover and reason — but had no
hierarchical decomposition, no dependency-DAG validation/optimization, no
parallel-safety analysis, no constraint model, and no plan verification before
execution. The M0 audit (PR #192) confirmed PR-1..PR-8.

## Decision

Add a pure, runtime-agnostic `agent/planning_engine/` package:

- M1 decomposition (bounded hierarchy + flatten to `TaskPlan`),
- M2 dependency graph (validate cycles/missing/unreachable; topo; critical path),
- M3 parallel planning (safe group suggestions; never schedules),
- M4 constraint model (hard/soft),
- M5 deterministic plan optimization (candidate scoring),
- M6 independent plan verification (`PlanReadiness` READY..BLOCKED),
- M7 partial replanning + `PlanningOrchestrator` pipeline and `AdvancedPlanner`
  (implements the existing `TaskPlanner` protocol, so
  `Agent(..., task_planner=AdvancedPlanner())` just works).

Boundaries: NO second task lifecycle, NO second scheduler, NEVER executes or
bypasses `ToolExecutionRegistry`/permission/recovery — Agent Core stays the
executor. `ReplanningPolicy` (#189) bounds replanning; completed steps are
preserved; `plan_version` metadata ties a produced plan to its graph version for
#190 recovery consistency.

## Consequences

- Produces verified `TaskPlan`s with explainable choice and readiness gates;
  50 new tests (unit, 22 behavioral scenarios, Agent sync/async parity).
- Full suite 2244 passed / 11 skipped / 13 deselected at commit time; ruff
  clean; mypy only the pre-existing env-blocked cli line; architecture
  baseline regenerated (0 new cycles).
- LLM-assisted decomposition-quality scoring and multi-agent parallel
  execution are DEFERRED.