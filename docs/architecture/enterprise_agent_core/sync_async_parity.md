# Enterprise Agent Core — Sync/Async Parity Audit (M1)

Compared `Agent` (`agent/agent.py`, sync) vs `AsyncAgent`
(`agent/async_agent.py`, async) at baseline `42a12de`, behaviour by behaviour.

## Legend (Part 2.4 classification)

- **S** = Same behaviour, different (runtime-specific) implementation.
- **D** = Duplicate implementation (logic once in each loop, not shared).
- **RT** = Intentional runtime-specific behaviour.
- **I** = Behavioral inconsistency.
- **M** = Missing functionality.

## 1. Behaviour-by-behaviour table

| # | Behaviour | Class | Evidence / notes |
|---|---|---|---|
| 1 | Agent initialization | **S** (mostly) + **I** | Identical constructor surface EXCEPT `effort_policy` exists on sync only (I/M). Async additionally auto-upgrades sync `DelegateTool` (RT). |
| 2 | Session creation | **S** | `_run_id = uuid4()`; `agent.run_started`; identical. |
| 3 | Planning | **S** | `_create_plan` mirror; both fail-open, emit `agent.plan_created`/`agent.plan_failed`. |
| 4 | Classification & routing | **S** | `_classify_and_route` mirror; async awaits classifier (bridged sync classifier via `_SyncClassifierBridge`). Sticky-MAX identical. |
| 5 | LLM interaction | **S** + **I** | Both `chat`/`chat_stream`; async also falls back for `NotImplementedError`. **I**: async never computes/forwards `reasoning_effort` (`_supports_effort` absent) — PAR-1. |
| 6 | Tool dispatch | **S** | `_execute_one` / `_prepare_call` mirror; parallel path `_dispatch_and_record` mirrors (async uses `asyncio.gather`). |
| 7 | Tool result processing | **S** | `_invoke_tool` mirrors; async cancels native-async tool; both `replace()` metadata copy. |
| 8 | Permission checks | **S** | Both delegate to `gating.deny_call`/`_prepare_call`; same policy object semantics. |
| 9 | Lifecycle transitions | **S** | `_run_with_guard` mirrors; resuming checkpoint flag identical. |
| 10 | Checkpoint | **S** | Both use `checkpoint_runtime_state`/`restore_checkpoint_runtime_state`; `PendingConfirmationError` + resume identical. |
| 11 | Recovery | **S** | `resume_from_confirmation` / `resume_async_from_confirmation` mirror. `state_store` resume identical. |
| 12 | Cancellation | **S (RT)** | threading.Event vs asyncio.Event; loop checks identical; both non-preempting for running tools. |
| 13 | Event emission | **S (RT)** | sync `_emit` publish; async `await _emit` publish_async. Event *schema* identical (pinned by parity tests). |
| 14 | Final response | **S** | final text return, `last_result`/`_build_result`, `agent.run_finished`. |
| 15 | Error propagation | **S** | exception re-raise after `agent.error` + ON_ERROR hooks; `PendingConfirmationError` passthrough. |
| 16 | Reference-counted shared helpers | **S** | both delegate to `orchestrator.py`, `execution.py`, `gating.py`, `checkpoint.py`, `verification.py`, `memory_wiring.py`. |

## 2. Confirmed findings

### PAR-1 (I/M): `AsyncAgent` lacks adaptive reasoning-effort
- Sync: `Agent.__init__(..., effort_policy: EffortPolicy | None = None)`,
  `_run_loop` computes `effort = self.effort_policy.effort_for(EffortContext(...))`
  and `_call_llm(stream, system_append, effort)` forwards
  `reasoning_effort` when `_supports_effort()` (OpenAI-style model string).
- Async: no `effort_policy` parameter; `_run_loop` never computes effort;
  `_call_llm(stream, system_append)` has no `effort` parameter.
- Severity: P1 (behavioural divergence; a sync-configured host gets cheaper
  idle turns, the async twin does not). Fix + parity test in M2.

### PAR-2 (D, low): escalation event emission location
- Sync `escalate()` emits `agent.escalated` inside the method; async emits
  it in the loop after `_maybe_escalate`. Observable event stream is
  identical; the divergence is only *where* the side effect happens. Note in
  docstring. Acceptable.

### PAR-3 (D, residual): the loop skeletons are duplicated
- `_run_loop` / `_execute_tool_calls` / `_prepare_call` bodies are structurally
  repeated across the two runtimes; decision logic is shared. This is accepted
  per ADR-0001 ("no rewrite of run control flow, no forcing one runtime
  through the other"). Keep.

### PAR-4 (S): cancellation + pause
- Both check `_cancel_event` at identical points; both `past_batch` check;
  `_pause_event` mirrored. Intentional runtime primitives.

## 3. Runtime-specific behaviours that must stay different

- Sync tool timeout abandons threads; async genuinely cancels native-async
  tools (`asyncio.wait_for`). Documented in both classes.
- Sync `_record_usage` vs async `_record_usage` differ only in awaited emit.
- Sync `chat` retry policy lives in `LiteLLMClient`; async in
  `AsyncLiteLLMClient`. Provider behaviour shared via static translation
  methods (no drift).

## 4. Parity contract

`tests/test_agent_async_parity.py` pins normalised parity on 13 scenarios +
cancel + `last_result` + verification evidence. It compares final text, event
type sequence, tool calls/results, messages, and usage snapshot. **This PR
extends the contract** with (a) adaptive-effort parity, and (b) a shared
run-behaviour contract suite covering the M6 scenario list (planning,
replanning, journal recovery semantics) that runs against BOTH runtimes.

## 5. Recommendation back to implementation

- Add `effort_policy` to `AsyncAgent` + wire `reasoning_effort` forwarding.
- Keep PAR-3 duplication (architectural decision), do not force-share loops.
- Add a shared `tests/test_agent_contract.py` that runs the same scenario
  matrix against `Agent` and `AsyncAgent` for the new M3/M4 behaviours.