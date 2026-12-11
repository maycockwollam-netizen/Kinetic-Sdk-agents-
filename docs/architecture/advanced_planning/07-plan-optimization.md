# 07 — Plan optimization (M5)

- Objectives: estimated makespan (critical path), estimated cost, sequential
  depth, dependency complexity, resource utilization, deadline/cost compliance.
- `PlanOptimizer`: generates candidates (dependency-aware orderings +
  parallel-groupings), scores them deterministically (weighted), picks the
  best and records why others were rejected.
- Multi-objective guard: never violate a hard constraint, never drop
  verification, never exceed resource limits to improve one metric.
- Deterministic given identical input/config (no LLM scoring unless marked
  non-deterministic).
