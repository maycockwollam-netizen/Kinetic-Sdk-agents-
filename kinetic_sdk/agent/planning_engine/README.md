# KINETIC Advanced Planning & Task Decomposition Engine (PR #192)

Reader for `kinetic_sdk/agent/planning_engine/`.

## What it solves
The Agent Core plans with a flat step list; it cannot compose hierarchical
decompositions, validate a dependency DAG, reason about parallel safety, check
hard/soft constraints, optimise plan candidates, or verify a plan before
execution. This package adds those, producing a **verified** `TaskPlan`.

## Responsibilities
- M1 `decomposition.py` — split a goal into a bounded task hierarchy and
  flatten to `TaskPlan` (`DecompositionError`, `max_depth`/`max_children` caps).
- M2 `graph.py` — DAG build/validate (cycles, missing nodes, unreachable),
  topological order, critical path, downstream/upstream, independence.
- M3 `parallel.py` — safe parallel-group suggestions (`ParallelEligibility`,
  risky-step guards); never executes, never bypasses runtime controls.
- M4 `constraints.py` — hard/soft constraint evaluation.
- M5 `optimizer.py` — deterministic candidate scoring (makespan + parallelism).
- M6 `verifier.py` — independent verification → `PlanReadiness`.
- M7 `replanner.py` + `orchestrator.py` — partial replanning + the unified
  `PlanningOrchestrator` pipeline and the `AdvancedPlanner` Agent adapter.

## NOT responsible for
Executing the plan, second task lifecycle, second scheduler, tool execution,
permission enforcement, recovery, multi-agent orchestration. Those stay in
Agent Core / runtime. The engine only proposes/verifies.

## Input / Output
- Input: a goal/task string, optional tools, constraints, risky-step set,
  candidate plans.
- Output: `PlanOutput(plan, graph, parallel, constraints, optimized,
  verification, plan_version)`. `plan` is a ready, verified `TaskPlan`.

## Public API
Import from `kinetic_sdk.agent.planning_engine`. Entry points:
`PlanningOrchestrator().plan(...)`, `AdvancedPlanner()` (implements
`Agent.task_planner`), `PlanningGraph`, `PlanVerifier`, `Replanner`.

## Dependencies
`agent.task` (TaskPlan/StepStatus/ReplanningPolicy), `agent.intelligence.goal`
(decomposition uses GoalUnderstandingResult), stdlib. Pure / runtime-agnostic.

## Flow
goal → decompose → flatten → graph.validate → parallel.plan → constraint
evaluate → (candidate optimizer) → verifier.verify → PlanOutput(readiness).

## Errors / safety
- A hard-constraint violation or graph cycle yields a non-READY readiness;
  BLOCKED plans never start execution.
- Replanning is bounded (`ReplanningPolicy`), preserves completed steps, only
  re-plans the affected downstream subtree, and stamps `plan_version`.

## Testing
`tests/test_planning_engine.py` (unit + 22 behavioral scenarios) and
`tests/test_planning_agent_integration.py` (Agent sync/async parity).

## Limitations
Decomposition is heuristic (LLM-assist fail-open); cost/latency estimates are
step-count based; no real execution-resource model; evaluation metrics that need
a live runtime are NOT MEASURED.