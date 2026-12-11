# Enterprise Runtime Reliability — Implementation Plan (M0 → M1..M7)

## 1. M0 gate

- Baseline: `e8b1ba3` (origin/main, PR #189 merged). Baseline tests:
  2119 passed / 11 skipped / 13 deselected.
- Findings: JR-1..JR-12 (see `risk_register.md`). No P0.

## 2. Public API impact

- **No breaking changes.** All new capability is opt-in, behind the existing
  `agent.journal`/`task` surfaces and new additive modules:
  - `agent/journal.py`: add `SqliteJournal` + read/recovery API + new kinds.
  - `agent/checkpoint_store.py` (NEW): `CheckpointRecord`, `CheckpointStore`,
    `SqliteCheckpointStore`, `InMemoryCheckpointStore`.
  - `agent/recovery.py`: add `RecoveryStatus`/`RecoveryDecision`/
    `recovery_decision` + new categories.
  - `agent/execution_idempotency.py` (NEW): `SideEffectClass`,
    `ToolExecutionRegistry` (+ SQLite).
  - `agent/concurrency.py` (NEW): `TaskOwnershipRegistry` (lease).
  - `agent/runtime.py` (NEW): `ReliabilityRuntime` facade +
    `shutdown()`.
  - `Agent`/`AsyncAgent`: add `close()` (pool shutdown) — additive.
- Migration: none for existing users; new stores use fresh tables.

## 3. Milestone mapping

| M | Work | Tests |
|---|---|---|
| M1 | SqliteJournal (WAL, migrations, transaction, busy_timeout, validate/load/after_sequence, incomplete_history), new kinds, InMemory lock | journal unit + integration (persistent append, restart, corruption) |
| M2 | checkpoint_store.py (record, schema version, integrity, atomic, retention, active guard) | checkpoint save/load/atomic/concurrent/migration/cleanup |
| M3 | recovery.py reconstruction + decision + safe-resume; recover(journal+checkpoint+ownership) | crash-recovery decision matrix + subprocess restart harness |
| M4 | execution_idempotency.py (classification + outcome registry dedup) | idempotency tests (repeated/unknown/partial) via fake persistent system |
| M5 | concurrency.py lease ownership; route resume through ownership | ownership/lease/stale/expiry + concurrent resume tests |
| M6 | Runtime graceful shutdown (stop/drain/deadline/flush/close); Agent.close() | shutdown/drain/deadline/no-orphan tests |
| M7 | Failure-injection suite incl. real subprocess process-restart | per Part 9 |

## 4. Process-restart validation strategy (Part 9.3)

A `tests/reliability_harness.py` subprocess harness runs in two phases against
one set of real SQLite files:

1. Phase 1 process: `ReliabilityRuntime` begins a task, drives the real
   `Agent`/journal/checkpoint path through several steps, writes checkpoints,
   then exits by `os._exit(...)` at a controlled point.
2. Phase 2 process: loads the same files, `recovery_decision(...)` →
   resume eligible tasks, asserts completed steps are NOT re-run and
   interrupted tool outcomes are UNKNOWN (never blindly retried).

This exercises real persisted data across a genuine process restart (not an
in-process exception).

## 5. Multi-process boundary (documented, not claimed)

Ownership registry + SQLite journal/checkpoint are single-host. Concurrent
append to one SQLite store is serialised by `BEGIN IMMEDIATE`; JSONL remains
single-writer. Multi-host coordination is out of scope.