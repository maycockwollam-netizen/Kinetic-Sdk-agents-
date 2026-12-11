# Enterprise Runtime Reliability — Risk Register (M0)

Severity per Part 2.5. Every finding references the audit file that proves it.

## P0 — none reproduced

No P0 (immediate data loss / security / crash) reproduced at baseline. The
known gaps (e.g. concurrent resume) are P1 because they are not reachable in
the current single-process, per-session-serialised deployment — they become
P0 once multi-worker or process-restart usage is introduced.

## P1 — reliability / architecture

| ID | Finding | Evidence | Root cause | Fix | Regression test |
|---|---|---|---|---|---|
| JR-1 | No journal recovery/reconstruction API | `journal.py` (`entries()` only) | journal is a sink, not a source | read API + `incomplete_history` | read-after-crash; unfinished tool detection |
| JR-2 | `InMemoryJournal` not thread-safe | `journal.py:198` plain list | no lock | internal lock | concurrent append |
| JR-3 | Interrupted execution = unknown outcome impossible | `recovery.py` categories | taxonomy lacks workflow | `UNKNOWN_OUTCOME` + reconstruction | unknown-outcome never retried |
| JR-4 | No task ownership | `resume_from_confirmation`, server sessions | none existed | `TaskOwnershipRegistry` (TTL lease) | duplicate/concurrent resume rejected |
| JR-5 | No checkpoint of `TaskPlan` | `task.py`; `agent._finalize_task_outcome` | plan was loop-local | `CheckpointRecord` (plan+revision+steps) | restart sees completed steps |
| JR-6 | No crash-recovery workflow | `recovery.py` pure only | no orchestration | `recovery_decision` + safe-resume | subprocess crash/restart harness |

## P2 — maintainability / hardening

| ID | Finding | Fix |
|---|---|---|
| JR-7 | No SQLite backend for journal/checkpoint | `SqliteJournal` + `SqliteCheckpointStore` (WAL, migrations) |
| JR-8 | No integrity hash on checkpoint | store + verify a content hash |
| JR-9 | No retention policy / active-task guard | `cleanup(active_ids)` |
| JR-10 | No side-effect class / outcome registry | `execution_idempotency.py` |
| JR-11 | Executor pool never shut down | `Agent.close()` + runtime `shutdown()` |
| JR-12 | Runtime payload lacks schema version | versioned `CheckpointRecord.runtime` |

## P3 — future

- Multi-process/multi-host coordination (documented single-process).
- Distributed consensus / transaction coordinator (out of scope, Part 15).
- Storage checksum (beyond sequence/type validation).

## Classification target

FIXED + TESTED: JR-1..JR-11. DEFERRED: multi-process/consensus/checksum.