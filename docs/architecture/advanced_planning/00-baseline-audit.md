# 00 — Baseline audit (PR #192, M0)

- Baseline: `9f3699e` (origin/main; PRs #189, #190, #191 verified merged).
- Baseline tests: 2194 passed / 11 skipped / 13 deselected.

## Verified planning foundation (on main)
- `agent/task.py` (#189): `TaskPlan`(goal, steps, revision, status),
  `TaskStep`(id, title, depends_on, status, tool, retry_policy),
  `TaskStatus`/`StepStatus`, `CompletionPolicy`, `ReplanningPolicy`,
  `new_task_plan`, `transition_step`, `mark_step_tool_result`,
  `should_advance_steps`, `task_plan_from_dict`, `StaticTaskPlanner`.
  Dependencies are a **flat** tuple of step ids (no hierarchy, no parallel
  groups, no constraints/optimization/verification).
- `agent/planning.py`: legacy `Plan`(goal+steps) + `PlanStrategy`.
- `agent/intelligence/` (#191): `goal.py` (Goal analysis/validation),
  `reasoning.py`, `strategy.py` etc. — reusable for planning integration.

## Audit answers (Part II.3)
| Question | Baseline |
|---|---|
| Hierarchical decomposition | NO — tasks are flat |
| Dependency between steps | YES (flat `depends_on`, F→S) |
| DAG validation | PARTIAL — `new_task_plan` rejects self-deps/cycles; no missing-node/unreachable checks |
| Cycle detection | YES (`plan_validation_problems`) |
| Sequential vs parallel distinction | NO — steps run in model order; no parallel-group plan |
| Resource constraints | NO |
| Plan quality pre-execution | NO (verification absent) |
| Execution-order optimization | NO |
| Controlled replanning | YES (`ReplanningPolicy` max revisions/deadline) |
| Recovery after restart | YES (`CheckpointRecord` stores `TaskPlan.to_dict`) |
| Completed steps never re-run | YES (step statuses preserved on resume) |
| Explainable plan choice | NO |

## Scope of PR #192
`agent/planning_engine/` adds decomposition, dependency graph, parallel groups,
constraint evaluation, optimization, verification, and partial replanning —
producing/consuming the existing `TaskPlan` (NO second task lifecycle, NO
second scheduler). Integrates with `agent/intelligence` (goal understanding)
and `agent/recovery`/journal (#190) for replan safety.