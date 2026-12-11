# Enterprise Runtime Reliability — Baseline Architecture (M0 audit)

- Status: M0 deliverable (PR #190) — reflects code at baseline `e8b1ba3`
  (origin/main, PR #189 merged).
- Scope: the durable-execution surfaces introduced by PR #189
  (`kinetic_sdk/agent/{task,journal,recovery,ids}.py` + the ``Agent``/
  ``AsyncAgent`` wiring), plus the pre-existing persistence primitives they
  build on (`replay/`, `conversation/store.py`, `conversation/checkpoint.py`,
  `server/app.py` session serialisation).

## 1. What PR #189 delivered (verified on main)

| Module | Role | Persistence today |
|---|---|---|
| `agent/journal.py` | `ExecutionJournal` ABC; `InMemoryJournal`; `JsonFileJournal` (JSONL, fsync per append); `JournalRecorder`; `JournalKind` | **JsonFileJournal is real on-disk persistence** (append-only, schema-versioned, sequence-contiguous, redacted); InMemory is test/ephemeral |
| `agent/checkpoint.py` | `checkpoint_runtime_state` / `restore_checkpoint_runtime_state` — loop runtime fields | pure serialisation only (no storage) |
| `agent/task.py` | `TaskPlan`/`TaskStep`/`TaskStatus`, `CompletionPolicy`, `ReplanningPolicy`, `StaticTaskPlanner` | in-memory plan object; **no checkpoint of the plan** |
| `agent/recovery.py` | `RecoveryCategory` + strategy table (permission never retried, etc.) | pure, no process-restart workflow |
| `agent/ids.py` | request/task/step/attempt/tool-execution identities | pure id functions |
| `replay/checkpoint.py` | `CheckpointManager` (single-slot, run-id keyed), `PendingConfirmationError`, `resume_from_confirmation` | **persisted** via `ReplayStore` (`JsonFileReplayStore`) |
| `replay/recorder.py`/`store.py`/`models.py` | durable event recorder | JSON file, atomic, schema-versioned |
| `conversation/store.py` | `ConversationStore`/`JsonFileConversationStore` | JSON file, atomic `SCHEMA_VERSION=1` |
| `conversation/checkpoint.py` | `fork_store`, `rewind_state` | file store branching |

## 2. Agent-loop wiring relevant to reliability

- `Agent`/`AsyncAgent` opt-in `journal` records `task.*`/`tool.*` markers at
  tool boundaries + run terminal paths; `_journal_tool_requested` is emitted
  right before `tool.execute`, `_observe_tool_for_task` journals tool
  completion + advances a `TaskPlan`.
- `_persist_state` saves `ConversationState` at replay-valid boundaries and
  is already crash-tolerant (fail-soft).
- `resume_from_confirmation` / `resume_async_from_confirmation` resume a
  pending-confirmation run (the only generalised resume path today).
- `Agent._run_lock` / `AsyncAgent._run_lock` make one instance non-re-entrant;
  `server/app.py` serialises runs **per session** (`_session_locks`) against
  the shared cached agent, so different sessions run concurrently in-process.

## 3. Who owns what state (source of truth)

| State | Owner | Persisted? |
|---|---|---|
| Conversation history | `ConversationState` (`agent.state`) | yes (`state_store`) |
| Task plan + step statuses | `agent.task_plan` (in-memory) | **no** (R-2) |
| Run/task journal | `agent._journal_recorder.journal` | yes when JSONL/SQLite backend |
| Loop runtime flags | `Agent` fields (`checkpoint_runtime_state`) | only via `replay/checkpoint` run checkpoint |
| Pending confirmation | `Agent._pending_confirmation` | via `replay/checkpoint` (confirmation pause) |
| Tool executions / attempt idempotency | derived per call (`ids.tool_execution_identity`) | **no completed-outcome registry** (R-3) |
| Task ownership / lease | none | **none** (R-4) |
| Background workers | `Agent._executor` (thread pool, lazily created) | n/a |

## 4. Reliability gaps (summarised here; detail in the sibling audit docs)

- **R-2 persistence of the task plan**: nothing checkpointed the `TaskPlan`
  (revision, completed/pending steps) durably → crash recovery cannot know
  which steps finished.
- **R-3 no tool-execution outcome registry**: a `tool.requested` without a
  matching `tool.completed` (interrupted execution) is indistinguishable from
  "not started"; no idempotency-key dedup across restarts.
- **R-4 no task ownership**: two resumes of the same task can run
  concurrently; a stale owner is never detected.
- **R-5 no recovery workflow**: `recovery.py` is a taxonomy, not a
  reconstruct-and-decide pipeline; there is no "load checkpoint + journal →
  decision" path and no process-restart harness.
- **R-6 resource lifecycle**: no graceful-shutdown API at the runtime level;
  the executor thread pool is never shut down; journal fsync per append has
  no flush-on-shutdown guarantee beyond the store.
- **R-7 persistence is file-only or two JSON stores**: no SQLite backend, no
  shared transaction boundary across journal+checkpoint, no migrations beyond
  a top-level schema constant.

## 5. Deployment scope assumed

Single-process runtime. SQLite/file persistence is single-host. Multi-host /
distributed coordination is **explicitly out of scope** (Part 15) and will be
documented as a limitation, never claimed.

## 6. Conclusion

PR #189 gave a pure, extensible contract layer. PR #190's job is to add the
**storage + recovery + ownership** that make those contracts durable across a
process restart, without rewriting the loop. The design deepens the existing
journals/checkpoints rather than inventing a parallel engine.