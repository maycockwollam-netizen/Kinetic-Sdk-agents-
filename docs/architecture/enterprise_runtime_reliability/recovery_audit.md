# Recovery audit (M0) — `agent/recovery.py` + resume paths

## 1. Current implementation (verified)

- `agent/recovery.py`: `RecoveryCategory` (transient/permanent/provider/tool/
  permission/cancellation/process_interruption/checkpoint_corruption/unknown),
  `recovery_strategy(category)` table, `should_retry`, `classify_tool_result`,
  `classify_exception`. This is a **taxonomy**, not a workflow.
- Actual resume paths:
  - `resume_from_confirmation` / `resume_async_from_confirmation`
    (`replay/checkpoint.py`) — complete the pending-confirmation pause.
  - `ConversationStore.load()` at `Agent.__init__` — resumes the message
    history (no task/step bookkeeping).
- No path reconstructs a `TaskPlan` + journal after a crash.

## 2. Part 5.2 taxonomy vs current enums

| Spec category | Has a signal today? |
|---|---|
| Process interruption | `PROCESS_INTERRUPTION` category exists, no workflow |
| Task timeout | no explicit category |
| Provider timeout | `PROVIDER_FAILURE` (llm errors) |
| Tool timeout | `TOOL_FAILURE` / transient |
| Tool failure | `TOOL_FAILURE` / transient |
| Permission rejection | `PERMISSION_REJECTION` (never retried) |
| Approval pending | `APPROVAL_REQUESTED` journal marker + `PendingConfirmationError` |
| Cancellation | `CANCELLATION` |
| Checkpoint corruption | `CHECKPOINT_CORRUPTION` (abort) |
| Journal corruption | not a category (would map to TOOL_FAILURE today — wrong) |
| Unknown execution outcome | **missing** (R-1) |

## 3. Findings

- **R-1 (P1) — interrupted tool execution is indistinguishable from "not
  started"; outcome UNKNOWN is missing.** *file:* `recovery.py` +
  `replay/checkpoint.py`. *correction:* add `UNKNOWN_OUTCOME` +
  `TASK_TIMEOUT` categories; a `tool.requested` without a matching completed
  marker must be reported UNKNOWN and never auto-retried.
- **R-2 (P1) — no reconstruct-and-decide workflow.** *file:* `recovery.py`.
  *correction:* `recovery_decision(checkpoint, journal_entries,
  ownership)` → `RESUMABLE | NEEDS_RECONCILIATION | NEEDS_APPROVAL |
  UNRECOVERABLE` (pure, unit-tested).
- **R-3 (P0-grade, currently latent) — two resumes can run concurrently (no
  ownership)**. *file:* `resume_from_confirmation` / server sessions.
  *correction:* task ownership/lease gating (see concurrency_audit R-1).
- **R-4 (P2) — journal corruption lacks a category; a corrupt journal must
  abort, not retry.** *correction:* map `JournalStoreError` → `CHECKPOINT_CORRUPTION`-like abort.