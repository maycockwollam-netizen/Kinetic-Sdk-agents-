# Checkpoint audit (M0) — checkpoints & persistence

## 1. Current implementation (verified)

- **Loop runtime state** — `agent/checkpoint.py`:
  `checkpoint_runtime_state(agent)`/`restore_checkpoint_runtime_state(agent,
  run_id, runtime)` serialise the loop flags (mode, sticky-max,
  max_iterations, pending confirmation, pending remaining calls). Pure, but
  the runtime payload carries **no independent schema version**.
- **Run checkpoint** — `replay/checkpoint.py`:
  `CheckpointManager.save(agent)` records `replay.snapshot` + `replay.checkpoint`
  into a `ReplayStore` (single-slot JSONL: `JsonFileReplayStore`); `resume`/
  `resume_async` rebuild an Agent with the run id + runtime state.
  `PendingConfirmationError(call, arguments, decision, checkpoint_id)` is the
  durable confirmation pause; `resume_from_confirmation` resolves the verdict
  and continues.
- **Conversation checkpointing** — `conversation/store.py`
  (`JsonFileConversationStore`, `SCHEMA_VERSION=1`, atomic tmp+rename) and
  `conversation/checkpoint.py` (`fork_store`, `rewind_state`).

## 2. Part 4.2 questions

| Question | Verdict |
|---|---|
| Persistent checkpoint? | Yes via `ReplayStore` for the confirmation pause; conversation store for history. |
| Checkpoint ID / schema version? | `replay` has store-level `REPLAY_SCHEMA_VERSION=1`; the runtime payload has no version (R-1). No per-task checkpoint id. |
| Task ID / Session ID / Plan revision? | None in current checkpoints (R-2). |
| Completed/pending step references? | **No** — the `TaskPlan` state is never checkpointed (R-2). |
| Journal sequence reference? | None (R-2). |
| Atomic writes? | `JsonFileReplayStore`/`JsonFileConversationStore` use tmp+rename (yes). |
| Concurrent write? | Single-slot replace; two writers would race (no lock). |
| Integrity metadata? | Type/schema validation, but **no checksum** linking a checkpoint to its content (R-3). |
| Cleanup/retention? | `JsonFileReplayStore.delete()` exists; no retention policy for tasks (R-4). |

## 3. Findings

- **R-1 (P1) — checkpoint lacks a schema version + a usable task scope.**
  *file:* `agent/checkpoint.py`. *evidence:* payload built ad hoc; no
  `schema_version`. *correction:* introduce a versioned
  `CheckpointRecord` + `CheckpointStore`.
- **R-2 (P1) — the `TaskPlan` (revision, completed/pending steps,
  journal sequence) is never persisted.** *file:* `agent/task.py` +
  `_finalize_task_outcome`/`_setup_task_execution` in `agent.py`.
  *correction:* `CheckpointRecord` captures plan dict + runtime + journal
  sequence at safe boundaries.
- **R-3 (P2) — no integrity check.** *correction:* store a hash of the
  serialised record; verify on load → `CheckpointCorruption`.
- **R-4 (P2) — no retention/cleanup policy and no "don't delete an active
  task's checkpoint" guard.** *correction:* explicit `cleanup(active_task_ids)`
  in the new store.
- **R-5 (P3) — replay backends are single-slot; durable multi-task checkpoints
  need a proper store table.** *correction:* new `SqliteCheckpointStore`.