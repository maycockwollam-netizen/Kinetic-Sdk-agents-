# 09 — Replanning integration (M7)

- `Replanner.adjust(plan, failed_step, completed_ids, policy)` — keeps
  completed steps, computes the affected subtree (downstream of the failure),
  only re-plans what is needed, re-uses verified results, then re-verifies.
- Bounds: `ReplanningPolicy` + `IntelligenceContext.budget` (deadline,
  cancellation), cycle detection, max replans; duplicate-execution prevented
  by preserving completed steps + ToolExecutionRegistry.
- Recovery compatibility: plan/graph version carried on the produced TaskPlan
  (metadata) so a restored plan (via checkpoint) is consistent with its graph
  version; never restores a "newer" plan against an older journal state.
