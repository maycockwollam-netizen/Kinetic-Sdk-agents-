# 03 — Hierarchical planning (M1)

- `PlanningNode(id, title, children, depends_on, completion_criteria,
  constraints, leaf: bool)` — a tree/forest.
- Decomposition: split a main goal into phases→tasks→subtasks with an
  explicit depth limit (`max_depth`, default 5) and fan-out guard → no
  unbounded decomposition.
- Flattening to a `TaskPlan`: DFS assigns stable step ids, preserves
  parent-child ownership in metadata, propagates completion/failure up.
- Quality: completeness, relevance, granularity, redundancy/dup detection,
  missing-step detection, dependency correctness.
