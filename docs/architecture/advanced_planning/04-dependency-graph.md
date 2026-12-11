# 04 — Dependency graph (M2)

- `PlanningGraph(nodes, edges)` where `PlanningEdge(src,dst,type=FINISH_TO_START)`.
- Validation: cycles, missing nodes, invalid edges, unreachable tasks,
  contradictory deps, parent-child consistency, index contiguity.
- Analysis: deterministic topological order, critical path (longest chain),
  independent-task sets, downstream/upstream impact.
- Invalid graphs are rejected BEFORE execution (never silently fixed).
