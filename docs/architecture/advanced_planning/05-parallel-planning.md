# 05 — Parallel planning (M3)

- `ParallelEligibility(a, b, graph, policy)` — two independent steps are
  parallel-safe only when no dependency, no shared mutable output, no resource
  conflict, no non-idempotent side effect, within `max_concurrency`.
- `ExecutionGroup` (sequential/parallel) list; `ParallelPlanningResult`.
- The planner only SUGGESTS groups; the existing runtime scheduler enforces
  concurrency/cancellation; `ToolExecutionRegistry`/idempotency are never
  bypassed. Single-agent parallelism (no Multi-Agent Engine).
