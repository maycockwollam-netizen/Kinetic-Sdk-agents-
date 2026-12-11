# Journal design (M1) — `kinetic_sdk/agent/journal.py`

## Architecture
`ExecutionJournal` ABC with three backends:
- `InMemoryJournal` — ephemeral, now thread-safe (internal lock).
- `JsonFileJournal` — JSONL append with per-line fsync; re-read on load.
- `SqliteJournal` — the persistent backend for crash recovery: **WAL**,
  `synchronous=FULL` (fsync on commit), `busy_timeout`, schema migrations via
  `PRAGMA user_version`, per-append `BEGIN IMMEDIATE` transaction (serialised
  writers), `PRAGMA quick_check` integrity guard.

## Record
`JournalEntry` = `sequence, schema_version, timestamp, kind, correlation_id,
task_id, step_id, attempt_id, tool_execution_id, payload`. Payload is redacted
through `security.redact.redact_value` BEFORE persistence; reserved identity
fields are separate columns, never written into payload.

## Ordering
`sequence` is a **per-store** contiguous total order in the single-writer
runtime (validated on load: gaps/duplicates → `JournalStoreError`). There is
no cross-task ordering guarantee. Multi-process ordering is not claimed (see
`concurrency_model.md`).

## Recovery-oriented read API
- `read(task_id=None, after_sequence=None)` — bounded per-task read.
- `validate()` — re-read + sequence contiguity + `quick_check`.
- `incomplete_history(entries)` — `tool.requested`/`tool.execution_started` with
  no matching completed/unknown marker = side effects of **UNKNOWN** outcome
  (callers must reconcile, never auto-retry).

## New kinds (additive)
`task.started`, `plan.updated`, `tool.execution_started`,
`tool.execution_unknown`, `approval.resolved`, `checkpoint.created`,
`recovery.completed` — in addition to the #189 core set.
