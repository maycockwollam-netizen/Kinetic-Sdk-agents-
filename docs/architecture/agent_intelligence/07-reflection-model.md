# 07 — Reflection & self-correction model (M6 design)

## Records
- `ReflectionContext(task, goal, evidence, failure_reason, step_id=None)`
- `ReflectionFinding(kind, description, evidence, severity)`
- `ReflectionResult(findings, actionable: list[CorrectionProposal])`
- `CorrectionProposal(kind, target, rationale)`, `CorrectionDecision(accepted,
  notes)`, `ReflectionHistory(entries)`

## Triggers (offer to the engine; only interesting signals drive reflection)
- failed step (`agent.tool_call_finished.is_error`),
- unexpected tool result (error/empty where success expected,
  `stuck_detected`),
- verification failure (`verification_unverified`/reject),
- task timeout, contradiction detected by uncertainty, uncertainty above a
  policy threshold, strategy ineffectiveness (repeated same failing strategy),
  and completion review (task finished → evaluate against Goal criteria).

## Analysis
Evaluates original goal vs actual outcome vs completion criteria + evidence,
identifies likely root cause, wrong assumptions, steps to redo vs not, and what
needs no rework.

## Self-correction (bounded)
`CorrectionProposal` kinds: `REPLAN`, `CHANGE_STRATEGY`, `ADD_VERIFICATION`,
`GATHER_MORE_CONTEXT`, `RETRY_STEP`, `REQUEST_APPROVAL`,
`REQUEST_USER_CLARIFICATION`, `STOP`. Every correction is a **proposal**
applied through Agent Core's existing controls (plan, strategy hint, extra
user message, retry path, approval hooks, cancel) — never bypassing policy or
security. It can never delete audit history, change security policy, grant
permissions, or mark a task complete without evidence.

## Bounded reflection
`ReflectionPolicy(budget, max_corrections, max_replans, deadline)` + cycle
detection (a repeated identical proposal is refused) + cancellation support.
Reuses `ReplanningPolicy` (#189) for the replan cap and `recovery_decision`
(#190) for crash-recovery-linked corrections.