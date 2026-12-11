# ADR-0003 — Durable execution runtime (journal, persistent checkpoints, recovery)

- Status: Accepted (PR #190)
- Date: 2026-12-11
- Scope: `kinetic_sdk/agent/` (new durability modules + sync/async loop wiring)

## Context

PR #189 gave a pure orchestration contract layer (task lifecycle, journal,
recovery taxonomy, ids). The M0 audit for #190 confirmed the gaps that
blocked DURABLE execution:

1. **Persistence was thin.** The journal's only durable backend was JSONL; the
   task plan (revision + completed/pending steps) was never checkpointed.
2. **No crash-recovery workflow.** `recovery.py` was a taxonomy, not a
   reconstruct-and-decide pipeline.
3. **No ownership.** Two resumes of one task could run concurrently; there was
   no stale-owner detection.
4. **No outcome registry.** A `tool.requested` without a completion was
   indistinguishable from "not started", so a duplicate side effect was
   possible on repeat dispatch; no idempotency-key dedup across restarts.
5. **No resource lifecycle.** The executor thread pool was never shut down and
   there was no runtime-level graceful shutdown.

## Decision

Add five pure/storage modules under `agent/` and wire them into BOTH loops as
opt-in flags (no public API break):

- **`agent/journal.py`** — add `SqliteJournal` (WAL, `synchronous=FULL`,
  `BEGIN IMMEDIATE` per-append transaction, busy_timeout, `user_version`
  migrations, `quick_check` integrity), make `InMemoryJournal` thread-safe,
  add recovery-oriented kinds and `read()/validate()/flush()/close()` +
  `incomplete_history()`.
- **`agent/checkpoint_store.py`** — `CheckpointRecord` (schema version,
  integrity hash) + `CheckpointStore` (`InMemory`, `Sqlite`, atomic UPSERT,
  validate-on-load → `CheckpointCorruptionError`, retention that never deletes
  active tasks). The Agent writes a checkpoint inside `_persist_state`.
- **`agent/recovery.py`** — `RecoveryStatus`/`RecoveryDecision`/
  `recovery_decision` (RESUMABLE / NEEDS_RECONCILIATION / NEEDS_APPROVAL /
  UNRECOVERABLE) + `UNKNOWN_OUTCOME`/`TASK_TIMEOUT` categories +
  journal-corruption→abort. `Recover` never guesses state and never
  auto-retries an unknown outcome.
- **`agent/execution_idempotency.py`** — `SideEffectClass`,
  `ToolExecutionRegistry` (`InMemory`/`Sqlite`) that prevent known-duplicate /
  UNKNOWN-outcome dispatches; wired into `_invoke_tool` for write/destructive
  tools.
- **`agent/concurrency.py`** — `TaskOwnershipRegistry` (TTL leases,
  renew/release/stale) so a resumed task has exactly one live owner
  (single-process).
- **`agent/runtime.py`** — `ReliabilityRuntime` facade: begin/checkpoint/
  finish a task, `recover_task` (decision + ownership), `shutdown`.
- Loop wiring: `Agent`/`AsyncAgent` gain opt-in `checkpoint_store`,
  `session_id`, `tool_execution_registry`, a `restore_task_plan`/`close` API
  and the `_setup_task_execution` crash-resume path.

Multi-process/multi-host coordination is explicitly out of scope; the lease
and SQLite backends are documented SINGLE-PROCESS/SINGLE-HOST.

## Consequences

- Durable journal + persistent, integrity-checked checkpoints + recovery
  decision + safe resume + idempotency + ownership + graceful shutdown are
  real and validated by 34 new tests including **real subprocess
  process-restart** (`tests/test_process_restart.py`).
- No exactly-once claim for external tools; unknown outcomes require
  reconciliation.
- Architecture baseline regenerated for the deliberate new modules (0 new
  cycles, 197 cross-engine-internal imports unchanged).