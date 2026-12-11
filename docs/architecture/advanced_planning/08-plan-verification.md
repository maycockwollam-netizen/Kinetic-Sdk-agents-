# 08 — Plan verification (M6)

- `PlanVerificationResult(findings, readiness)` with `VerificationSeverity`
  and `PlanReadiness ∈ {READY, READY_WITH_WARNINGS, NEEDS_REVISION,
  NEEDS_CLARIFICATION, BLOCKED}`.
- Independent checks (not the plan-builder's own opinion): goal coverage, task
  completeness, graph acyclicity, constraint compliance, resource feasibility,
  execution order, parallel safety, missing prerequisites, duplicates,
  unreachable tasks, completion criteria, risk, policy compatibility.
- BLOCKED plans never start execution; NEEDS_CLARIFICATION carries concrete
  questions. LLM is not the only verification source.
- Reports carry findings with severities, related task ids/deps, violations,
  suggested corrections and readiness.
