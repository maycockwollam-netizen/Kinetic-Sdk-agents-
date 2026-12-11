# Enterprise Agent Core — Execution Lifecycle Audit (M1)

Grounded in `agent/agent.py` and `agent/async_agent.py` at baseline `42a12de`.

## 1. What "lifecycle" means in this codebase today

There are **four** lifecycle layers, and they are cleanly separated already:

1. **Conversation state lifecycle** — `ConversationState` messages; mutated by
   the loop at turn boundaries; persisted at replay-valid boundaries.
2. **Run lifecycle** — one `Agent.run(...)` invocation: `run_started` →
   classify → plan → loop of turns → `run_finished` / `agent.error` /
   `agent.cancelled` / budget-exhausted stop. Each run has a fresh `run_id`.
3. **Tool-call lifecycle** — per call: `tool_call_started` → gating
   (`_prepare_call`) → execute → `tool_call_finished`; skipped on cancellation
   mid-batch.
4. **Task lifecycle** — **ABSENT.** There is no explicit task object, task
   status enum, step tracking, or completion validation beyond "model returned
   a final text (optionally verified)". This is the central M3 gap.

## 2. Lifecycle event map (both runtimes emit the same schema)

| Phase | Event | Payload (key fields) |
|---|---|---|
| run start | `agent.run_started` | `mode`, `tools`, `max_iterations` |
| classify | `agent.classified` | `complexity`, `mode`, `applied_mode`, `confidence`, `rationale` |
| plan | `agent.plan_created` / `agent.plan_failed` | `goal`, `steps` / `error` |
| turn | `agent.turn_started` | `iteration`, `mode` |
| llm | `agent.llm_response` | `tool_calls`, `stop_reason` |
| llm | `agent.text_delta` / `agent.reasoning_trace` / `agent.reflection_prompted` | `delta` / `text` / — |
| context | `context.assembled` / `context.compacted` / `context.integrity_failed` | stats / counts / problems |
| tool | `agent.tool_call_started` / `agent.tool_call_finished` | `name`, `id` / `is_error`, `output_preview`, `duration_seconds` |
| tool | `agent.tool_retry` | `name`, `id`, `attempt`, `delay_seconds` |
| security | `security.permission_denied` | `name`, `id`, `reason`, `input_preview` |
| escalation | `agent.escalated` | `from`, `to` |
| verification | `agent.verification_*`, `agent.structured_output_*` | problems/feedback/schema |
| stop | `agent.run_finished` | `final_text`, `mode` |
| stop | `agent.error` | `reason` (max_iterations | unproductive_loop | exception) |
| stop | `agent.cancelled` | `iteration` |
| budget | `agent.budget_exceeded` | usage details |
| memory | `agent.memory_recalled` / `_stored` / `_consolidated` / `_*_failed` | ids/counts/error |

All events carry `run_id` while a run is in flight (`_emit`).

## 3. Existing state machines

### 3.1 Run state (implicit, derived from loop control flow)
```
  START ─► CLASSIFY/ROUTE ─► [PLAN] ─► LOOP ──► FINISHED (final answer)
        (non-reentrant)                        │   (final answer)
                              │                ├── max_iterations ─► agent.error
                              │                ├── cancelled ──────► agent.cancelled
                              │                ├── budget ─────────► "Run stopped: budget exceeded"
                              │                ├── unproductive_loop► agent.error
                              │                ├── exception ──────► agent.error + re-raise
                              │                └── PendingConfirmation ─► durable pause (resume later)
```
Terminal run outcomes: `agent.run_finished` (final answer, possibly after
verification), `agent.error` (`max_iterations` | `unproductive_loop` |
`exception`), `agent.cancelled`, or budget-exhausted stop (returns the
`"Run stopped: budget exceeded"` text, no `agent.error`).
`PendingConfirmationError` is a **durable pause**, not a terminal state: it
raises out of the loop and the caller resumes via
`resume_from_confirmation`.

### 3.2 Cancellation semantics
- `cancel()` sets `_cancel_event`; checked at the top of each iteration, after
  `BEFORE_LLM_CALL` hooks, and mid-batch before executing each call.
- **A tool already executing is NOT preempted** (documented); a cancelled
  batch still appends error `tool_result`s so history stays replay-valid.
- `agent.cancelled` emitted once; `run()` returns the best text seen.
- **Concurrent-transition risk**: sync uses a `threading.Event`, async an
  `asyncio.Event`. Cancellation checks happen before the final-answer break,
  so once inside the answer branch the loop breaks directly; event ordering is
  single-threaded within the loop. No interleaving corruption path found.

### 3.3 Failure semantics
- **Tool failure** → `ToolResult(error=...)` fed back to the model; transient
  failures (`ToolFailureCategory.TRANSIENT`) retried up to
  `max_transient_retries` with exponential backoff; circuit breaker can open a
  tool after `circuit_breaker_threshold` failures (declared via
  `ToolExecutionPolicy`).
- **Verification failure** → bounded correction rounds; `AnswerNotVerifiedError`
  raised when retries are exhausted.
- **Unclassified run failure** → `agent.error` then re-raise (exception path).
- **`PendingConfirmationError`** → raised to the caller for a durable pause.
- **Recovery transitions** are limited to checkpoint resume of the
  pending-confirmation path (`_restore_checkpoint_runtime_state`) and
  `state_store` resume from a saved conversation. There is **no** general
  mid-run resume for arbitrary interruption.

### 3.4 Gaps against the enterprise lifecycle checklist

| Checklist item (Part 4.3) | Status |
|---|---|
| Task/step status separate from agent status | **MISSING** — no `TaskStatus`/step status. |
| Valid/invalid transition table | **MISSING** — runs are one implicit control flow. |
| Terminal-state protection | **PARTIAL** — run lock + `_resuming_checkpoint` guard; no task-level terminal. |
| Atomic transition + concurrent update safety | **OK for the run lock**; N/A for task (none exists). |
| Transition reason + timestamp + correlation id | **MISSING at task level**; run events carry `run_id`; stop events have a `reason`. |
| Completion validation ("not completed just because the LLM says so") | **PARTIAL** — verification (`verify`/`verification_required`) is the only mechanism; no declarative completion policy. |

## 4. Red-flag checks (Part 2.5 list)

- **"Task completed but state not updated"**: N/A — no task state. At run
  level, `last_result` and `_resuming_checkpoint` are updated consistently.
- **"Cancelled but tool still running"**: DOCUMENTED behaviour — cooperative
  cancel cannot preempt; the loop stops waiting and returns error tool_results.
  A limitation, not a bug.
- **"Failed but session marked completed"**: N/A — the loop never marks a
  "session"; `ConversationState` is just history. `run_finished` is only
  emitted on the success path; failures emit `agent.error`/`agent.cancelled`.
- **"Concurrent transition corruption"**: `_run_lock` prevents concurrent
  `run()` on one instance. `save_pending_confirmation_checkpoint` is called on
  the main thread only. No corruption path found.
- **"Recovery skips transition validation"**: `_restore_checkpoint_runtime_state`
  validates runtime fields and raises `ValueError` on malformed data; the
  conversation state is validated by `state_from_dict`. OK.
- **"Terminal state overwritten"**: within a run, `mode` may change only by
  escalation (FLASH→MAX); pinned `_max_iterations_override` runs are respected.

## 5. Sync vs async lifecycle parity

The event stream is normalised and pinned by `tests/test_agent_async_parity.py`
(13 scenarios + cancel + last_result + verification evidence). The one
confirmed divergence is **adaptive reasoning effort** (PAR-1): the sync loop
computes/passes `effort`; the async loop does not (see `sync_async_parity.md`).

## 6. Conclusion for implementation

M3 introduces an explicit `TaskStatus`/`TaskStep` state machine owned by a new
`agent/task.py` module with atomic transitions, terminal-state protection,
transition reasons/timestamps and correlation ids, and a `CompletionPolicy`
that completes a task only when required steps are done, no execution is
pending and no approval is outstanding — superseding the implicit
"final answer == completed" rule when enabled (opt-in, backward compatible).