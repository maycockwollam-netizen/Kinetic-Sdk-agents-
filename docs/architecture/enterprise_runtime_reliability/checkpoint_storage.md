# Checkpoint storage (M2) — `kinetic_sdk/agent/checkpoint_store.py`

## Contract
`CheckpointRecord` captures exactly what resume needs: `checkpoint_id`,
`schema_version`, `task_id`, `session_id`, `plan_revision`, `completed_steps`,
`pending_steps`, `runtime_state`, `journal_sequence`, `created_at`, the full
`plan` dict (from `TaskPlan.to_dict`), and an **integrity hash** over all
content.

Never serialises live objects (no coroutine/thread/socket/conn/secret/provider
client) — only JSON-safe data.

## Store
`CheckpointStore` ABC → `InMemoryCheckpointStore`, `SqliteCheckpointStore`.
- Atomic: one row per task, `save` is a transactional UPSERT (`ON CONFLICT`).
- Validation on load: schema version and integrity hash verified →
  `CheckpointCorruptionError` (never auto-skipped). Bad JSON → the same error.
- Retention: `cleanup(active_task_ids, terminal_before, keep_last)` never
  deletes an active task's checkpoint; concurrency-safe.

## Loop wiring
When a checkpoint store is wired, `Agent`/`AsyncAgent` write a `CheckpointRecord`
inside `_persist_state` (same replay-valid boundaries as the conversation
store), so a crash leaves the most recent plan+steps journaled.
