# Journal audit (M0) — `kinetic_sdk/agent/journal.py`

## 1. Current implementation (verified)

- `ExecutionJournal` ABC: `append(entry) -> int`, `entries()`, `clear()`.
- `JournalEntry` frozen: `sequence, timestamp, kind, correlation_id, task_id,
  step_id, attempt_id, tool_execution_id, payload`; `to_dict` serialises
  `schema_version`; `from_dict` validates (schema version, kind, ids,
  payload-dict, contiguous sequences by the store).
- `InMemoryJournal` (list; **not thread-safe**).
- `JsonFileJournal`: one JSON object per line, `flush()+fsync` per append,
  partial trailing line tolerated on load, corrupt full line → `JournalStoreError`,
  sequence-gap → `JournalStoreError`.
- `JournalRecorder`: named markers `task.created/plan_created`,
  `step.started/completed/failed`, `tool.requested/completed/failed`,
  `approval.requested`, `recovery.started`, `task.completed/failed/cancelled`;
  every payload passes through `security.redact.redact_value`.
- `JournalKind`: 13 kinds (see `baseline_architecture.md`).

## 2. Persistence status (Part 2.2 questions)

| Question | Verdict |
|---|---|
| Persistent journal? | Yes when a `JsonFileJournal` is wired (loop opt-in from #189); InMemory otherwise. |
| Storage interface? | `ExecutionJournal` ABC (yes). |
| Serialization versioning? | Per-record `schema_version` (yes); no store-level version table/migration. |
| Atomic write? | Append-as-line + fsync (per-append durability). Multi-writer interleaving NOT prevented (O_APPEND from one fd is atomic *per write*, but two processes → line-split risk). |
| Integrity validation? | Kind/ids/payload validation; sequence-gap detection on load. No checksum on the file. |
| Concurrency control? | None in-process (`InMemoryJournal.append` mutates a shared list unsafely). |
| Migration strategy? | None (constant only). |
| Recovery after process restart? | `JsonFileJournal.entries()` re-reads the file (yes); no workflow built on it yet (R-1). |
| Detect incomplete writes? | Partial trailing line dropped; corrupt middle line raises. |

## 3. Findings

- **R-1 (P1) — no journal-backed recovery/reconstruction API.**
  *file:* `agent/journal.py` (`entries()` only). *evidence:* no
  `load_for_task`, no `after_sequence`, no `validate()`.
  *root cause:* journal was added as a record sink, not a recovery source.
  *impact:* a crash cannot reconstruct per-task execution state.
  *correction:* add read/recovery API + `incomplete_history()` helper.
  *regression test:* journal read API + unfinished-tool detection.
- **R-2 (P1) — `InMemoryJournal` not thread-safe → concurrent-append race.**
  *file:* `agent/journal.py:198`. *evidence:* plain `list.append`.
  *correction:* internal lock; regression: concurrent-append test.
- **R-3 (P2) — no SQLite backend.** File backend is adequate for single-writer
  testing but lacks WAL/transaction semantics for the reliability story.
  *correction:* add `SqliteJournal` (WAL, migrations, per-append transaction,
  busy_timeout, connection lifecycle).
- **R-4 (P2) — missing recovery-oriented kinds.** Recovery needs
  `task.started`, `plan.updated`, `approval.resolved`, `checkpoint.created`,
  `recovery.completed`, and a way to mark an interrupted tool execution
  outcome UNKNOWN. *correction:* additive `JournalKind` members.
- **R-5 (P3) — no checksum on the JournalEntry/file.** *correction:* optional
  per-record integrity metadata (deferred; sequence+line validation already
  catches most corruption).