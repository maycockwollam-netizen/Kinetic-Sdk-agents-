# Enterprise Agent Core — Recovery & Checkpoint Audit (M1)

## 1. Four distinct concepts (must stay distinct)

| Concept | Definition | Where implemented today |
|---|---|---|
| **Retry** | Re-run ONE operation after failure | `_retry_transient_tool` (transient tool failures), `LiteLLMClient`/`AsyncLiteLLMClient` max_retries, `ResilientLLMClient` retry layer |
| **Resume** | Continue execution from stored/checkpointed state | `state_store` load at construction; `CheckpointManager.resume(_async)` for pending-confirmation; `conversation/checkpoint.fork_store`+`rewind_state` |
| **Replay** | Reconstruct execution history deterministically | `replay/` module: `ReplayRecorder`, `ReplayStore`, `ReplayBranch`, `ReplayDebugger`, `DeterministicToolReplay` |
| **Recovery** | Bring the runtime back to a valid state after interruption | `PendingConfirmationError`→resume path; `_restore_checkpoint_runtime_state`; stuck-detector stop. **No generalised recovery policy.** |

## 2. Checkpoint inventory

### 2.1 Conversation store (`conversation/store.py`)
- Schema: `JsonFileConversationStore`, atomic tmp+rename, `SCHEMA_VERSION=1`.
- Corrupt/version-mismatch → `ConversationStoreError` (fail loud, no silent
  fresh start).
- Writes only at replay-valid boundaries (`_persist_state`); dangling
  `tool_use` never persisted.

### 2.2 Replay store (`replay/store.py`)
- `REPLAY_SCHEMA_VERSION = 1`; atomic write; `ReplayRun.from_dict` enforces
  contiguous zero-based `sequence`.
- `ReplayRecorder` redacts payloads by default; raw snapshots only with
  `capture_raw_snapshots=True` (CheckpointManager uses raw for identity fork).

### 2.3 Replay-backed runtime checkpoint (`replay/checkpoint.py`)
- `CheckpointManager.save` records `replay.snapshot` + `replay.checkpoint`
  (runtime state) under the **run id** (single-slot store → run id is the
  natural checkpoint id).
- `resume`/`resume_async` rebuild an Agent with the original run id & routing
  state via `_restore_checkpoint_runtime_state`; validates raw/dict types and
  raises `CheckpointError` for absent/incomplete/invalid checkpoints.
- `PendingConfirmationError(call, arguments, decision, checkpoint_id)` is the
  durable-pause signal; `resume_from_confirmation` resolves the verdict and
  continues the original run.

## 3. Audit checklist (Part 2.6)

| Item | Verdict | Evidence |
|---|---|---|
| Checkpoint schema | **Partial** | Conversation store schema-versioned; runtime checkpoint is `{agent: {...}}` inside a replay event — no independent version field for the runtime payload. |
| Checkpoint versioning | **Partial** | Store versioning yes; runtime-payload versioning no (R-2/R-7). |
| Serialization/deserialization | OK | `state_to_dict`/`state_from_dict` with type validation; `restore_checkpoint_runtime_state` raises `ValueError` on malformed. |
| Atomicity | OK | tmp+rename in `JsonFileReplayStore` and `JsonFileConversationStore`. |
| Validation | OK | `ReplayStep.from_dict`, `ReplayRun.from_dict`, `state_from_dict`, `if not isinstance(...): raise`. |
| Resume behavior | OK for confirmation | `resume_from_confirmation`; `state_store.load`; resumes conversation, re-runs classification/plan when not resuming-checkpoint. |
| Interrupted execution | **Gap** | No journal: an interruption (process kill) between turns is recovered only via `state_store` (last replay-valid boundary) — no per-step record (R-2). |
| Partial tool execution | **Gap** | Idempotency keys derived but not deduped at agent level (`_invoke_tool` injects `idempotency_key` param for tools that accept it); no record of "attempted but outcome unknown" (R-8). |
| Side-effect handling | **Partial** | Tool output redacted + fenced; `idempotency_key` for write/destructive tools; no reconciliation strategy (R-8). |
| Duplicate execution | **Partial** | `idempotency_key` is deterministic per (tool,args,run); acceptance depends on tool honoring it. No agent-side dedup table. |
| Stale checkpoint | OK | single-slot run-keyed store; `_new_run` reuses an existing run id timeline. |
| Corrupted checkpoint | OK | loud `CheckpointError`/`ValueError`, never silent fresh start. |
| Recovery failure | OK-ish | resume raises; caller decides. No retry budget for resume itself. |

## 4. Failure taxonomy today

Existing failure signals:
- `ToolFailureCategory` (TRANSIENT / PERMANENT) — drives tool retry.
- `SubagentStatus` (success / needs_more_info / out_of_scope / error /
  budget_exceeded / repetition_limit / timed_out) via `classify_subagent_error`.
- `LLMError` taxonomy (`llm/errors.py`) + `is_retryable_error` for providers.
- Run-level `agent.error` reasons: `max_iterations`, `unproductive_loop`,
  `exception`.

**Missing**: a single agent-level `RecoveryCategory` mapping each failure
class to a strategy (retry / replan / resume / ask-approval / abort). The
per-tool transient retry and circuit breaker exist; there is no
"don't retry permission rejection as if it were a network error" guard at the
agent level (permission denials already bypass retry because they are not
`TRANSIENT`, so this holds today but is implicit). R-2/R-9 close this gap.

## 5. Idempotency audit (Part 5.4)

| Identity | Exists today? | Notes |
|---|---|---|
| Request ID | no | LLM request id only inside client usage |
| Task ID | no | run_id is the closest; no "task" concept (R-1) |
| Step ID | no | steps are strings in `Plan` (R-1) |
| Attempt ID | no | retry loop has local counter only |
| Tool execution ID | partial | `ToolCall.id` from the model + `_invoke_tool` idempotency_key injection |
| Idempotency key | partial | `idempotency_key(tool, arguments, run_id)` in orchestrator — injected as kwarg for write/destructive tools that accept it |

No `exactly-once` claim exists (good). Goal for M4: formalise the identity
set in `agent/ids.py` + document at-least-once semantics for non-idempotent
tools.

## 6. Conclusion for implementation

M4 adds: (a) `agent/journal.py` — schema-versioned, append-only, redacted
execution journal with sequence/correlation; (b) `agent/ids.py` — the
request/task/step/attempt identity set; (c) `agent/recovery.py` — a
`RecoveryCategory` + per-category strategy mapping wired into tool dispatch
(permission rejection never retried; cancelled runs never resumed blindly);
(d) checkpoint payload versioning.