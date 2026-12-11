# 06 — Constraint model (M4)

- `PlanningConstraint(kind: TIME|DEADLINE|COST|RESOURCE|TOOL|DEPENDENCY|
  EXECUTION|CONTEXT|POLICY|USER, priority: HARD|SOFT, description, details)`.
- `ConstraintEvaluator.evaluate(plan, constraints)` → violations with severity.
- Hard constraints can never be silently downgraded; a conflicting or
  unsatisfiable hard constraint blocks the plan (NEEDS_REVISION). Soft
  constraints may be optimised; violations are explained.
- Policy/security constraints come from trusted sources; LLM output cannot
  override them.
