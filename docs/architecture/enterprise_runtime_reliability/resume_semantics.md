# Resume semantics (M3, Part 5)

## Idempotency of resume
- A task may be resumed only after `recovery_decision` returns `RESUMABLE`.
- The lease (`TaskOwnershipRegistry`) prevents two workers continuing the same
  task; a second `recover_task` on a live lease raises.
- Resuming after completion/cancellation: the checkpoint's step statuses are
  the source of truth; a fully-completed plan yields a terminal state.
- A stale (expired) lease can be taken over, but an expired lease is NOT
  treated as evidence about external side effects (that is the journal's job).

## Not re-running completed steps
The checkpoint stores `completed_steps`; `restore_task_plan` rebuilds the
`TaskPlan` with those steps COMPLETED, so the loop's step-driven transitions
(and the completion policy) skip them.

## Unknown side effects
`tool.execution_started` without a completion → `NEEDS_RECONCILIATION`; the
runtime never auto-retries these. The operator reconciles or approves.
