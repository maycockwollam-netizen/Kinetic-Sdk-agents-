# Enterprise Agent Core — Architecture Map (M1 audit)

- Status: M1 deliverable — reflects code at baseline `42a12de` (PR #189)
- Scope: `kinetic_sdk/agent/` plus the modules the agent loop directly couples to
  (`event`, `hooks`, `security`, `conversation`, `replay`, `context`, `llm`,
  `memory`, `verify`, `subagent`, `observability`).
- Method: read every module under `kinetic_sdk/agent/`, traced the actual call
  graph from `Agent.run` / `AsyncAgent.run`, and classified ownership.

## 0. High-level shape

The Agent Core is **not** a single `Agent` monolith anymore. A chain of
refactors (ADR-0001, "Phase 2 pilot", "agent monolith split", "shared
orchestration core") extracted the loop's duplicated helpers into small pure
modules that BOTH `Agent` (sync, `agent/agent.py`) and `AsyncAgent`
(`agent/async_agent.py`) delegate to. The two runtime classes remain the
**driver/orchestrator** of their own loops (sync uses threads+blocking calls,
async uses `await`), but every orchestratable *decision* lives in the shared
modules below.

```
agent/agent.py  (Agent)          agent/async_agent.py  (AsyncAgent)
      |  delegates decisions to             |  delegates decisions to
      +-----------+--------------+----------+-----------+
                  |              |                      |
        orchestrator.py  execution.py  gating.py  checkpoint.py
        verification.py  memory_wiring.py  (pure, runtime-agnostic)
        planning.py  verifier.py  structured.py  decision.py  effort.py
        stuck_detector.py  budget.py  result.py  settings.py  identity.py
```

## 1. Per-module map

### 1.1 `agent/agent.py` — `Agent` (sync runtime driver)
- Responsibility: run the tool-calling loop for the sync runtime; owns the
  public sync API (`run`, `cancel`, `pause`, `resume`, `send_message_while_running`,
  `add_tool`, `tool_schemas`, `escalate`, `last_result`).
- State owned: `_run_id`, `mode`, `max_iterations`, `_sticky_max`,
  `_max_iterations_override`, `_cancel_event`, `_pause_event`, `_inbox`,
  `_pending_confirmation`, `_pending_remaining_calls`, `_run_lock`, `_executor`,
  `_tool_slots`, `_circuit_breakers`, `_consecutive_tool_errors`,
  `_pending_reflection`, `_active_output_schema`, `_resuming_checkpoint`,
  `usage`, `last_result`, `plan`, `structured_output`, `verification_evidence`.
- Public interfaces: constructor + methods above + `run_id` property.
- Internal interfaces: `_run_with_guard`, `_run_loop`, `_call_llm`,
  `_execute_tool_calls[_parallel]`, `_execute_one`, `_prepare_call`,
  `_finalize_call`, `_run_tool`, `_invoke_tool`, `_retry_transient_tool`,
  `_classify_and_route`, `_create_plan`, `_verify_final_answer`, `_emit`, …
- Dependencies: all shared modules below + `context`, `conversation`, `event`,
  `hooks`, `llm`, `memory`, `observability`, `replay`, `security`, `tool`,
  `verify`.
- Side effects: emits events on the bus (always with `run_id`), audit-log
  every tool decision, persists conversation state at replay-valid boundaries,
  records replay snapshots, stores/recalls memory.
- Error handling: tool errors become `ToolResult(error=...)`; verifier/planner
  errors fail-closed or fail-open by explicit flags; store/recorder errors are
  logged + emitted, never fatal; a run-level exception re-raises after
  `agent.error` + `ON_ERROR` hooks.
- Lifecycle responsibility: one `run()` at a time (`_run_lock`); owns its
  thread pool (`_executor`) and cancellation surface.

### 1.2 `agent/async_agent.py` — `AsyncAgent` (async runtime driver)
- Responsibility: the same loop under `await`. Accepts `AsyncLLMClient` or
  sync `LLMClient` (auto-wrapped via `SyncToAsyncLLMClient`) and async or sync
  classifiers (`_SyncClassifierBridge`).
- State owned: mirror of the sync list, but using `asyncio.Event` /
  `asyncio.Lock` / `asyncio.Queue`. **Does not own** `effort_policy`
  (see `sync_async_parity.md` finding PAR-1).
- Public interfaces: `await run(...)`, `cancel`, `pause`, `resume`, … identical
  surface to sync.
- Internal interfaces: mirror of sync (`_run_with_guard`, `_run_loop`, …).
- Side effects: same event/audit/persist/memory side effects; async publish.
- Lifecycle responsibility: `asyncio.Lock` re-entrancy gate; native-async tool
  cancellation is real (via `asyncio.wait_for`), thread-bridged tools are not.

### 1.3 `agent/orchestrator.py` — shared pure orchestration helpers (ADR-0001)
- Responsibility: single source of truth for byte-identical loop helpers that
  historically lived in both classes: `assistant_content`, `format_tool_output`,
  `tool_output_for_state`, `preview`, `system_prompt_append`,
  `accepts_idempotency_key`, `needs_idempotency_key`, `idempotency_key`,
  `first_user_message`, `budget_check`, `verification_problems`.
- State owned: none (pure functions).
- Public interfaces: module-level functions listed above (both classes keep a
  thin delegating method so internal callers are unchanged).
- Dependencies: `agent/budget`, `agent/planning`, `context/injection`,
  `conversation/state`, `hooks/base`, `llm/client`, `tool/base`, `verify`.
- Error handling: none (callers own it).
- Lifecycle: none.

### 1.4 `agent/execution.py` — execution-policy helpers
- Responsibility: per-tool execution decisions shared by both runtimes —
  `resolve_tool_timeout`, `resolve_max_transient_retries`, `circuit_is_open`,
  `record_circuit_result`, `enforce_parallel_thread_safety`.
- State owned: none; callers own the `CircuitBreakers` dict.
- Error handling: `KINETIC_ENFORCE_THREAD_SAFE=error` raises; otherwise warns.

### 1.5 `agent/gating.py` — permission/confirmation gating
- Responsibility: `confirmation_decision` (aggregate `ON_PERMISSION_CHECK` hook
  results → approved/denied/no_hook) and `deny_call` (audit + build error
  result). Returns emittable `(event, payload)` tuples the runtime publishes.
- State owned: none.

### 1.6 `agent/checkpoint.py` — runtime-state checkpoint serialisation
- Responsibility: `checkpoint_runtime_state` / `restore_checkpoint_runtime_state`
  (JSON-safe runtime fields absent from `ConversationState`), and
  `save_pending_confirmation_checkpoint` / `trim_resolved_call` for the
  pending-confirmation durable pause.
- State owned: none (operates on the agent passed in).

### 1.7 `agent/verification.py` — answer-verification wiring
- Responsibility: `check_structured` (schema validation + correction loop) and
  `interpret_verdict` (fail-closed verifier outcome interpretation). Emittable
  events returned to the runtime.
- State owned: none.

### 1.8 `agent/planning.py` — opt-in plan/verify primitives
- Responsibility: `Plan` (immutable `goal` + `steps: tuple[str, ...]` +
  metadata, validated non-empty), `PlanStrategy` protocol, `StaticPlanStrategy`.
  Re-exports `AnswerVerifier`/`VerificationResult` from `verifier.py`.
- State owned: `Plan` is immutable/frozen.
- Gap (see `risk_register.md` R-1): no step ids, dependencies, step status,
  revision tracking, completion criteria, or replanning limits.

### 1.9 `agent/verifier.py` — `AnswerVerifier`/`VerificationResult`/`LLMAnswerVerifier`
- Responsibility: the verification protocol and a separate-model judge that
  checks a purported final answer against a task (redacted, hard JSON schema).
- State owned: none (stateless protocol classes; `LLMAnswerVerifier` holds a
  client wrapper).

### 1.10 `agent/structured.py` — structured-output final-answer handling
- Responsibility: `schema_instruction`, `can_use_output_tool`,
  `output_schema_tool_schema` (`respond` pseudo-tool), `check_final_answer`,
  `CORRECTION_TEMPLATE`. Object-rooted schemas auto-inject the `respond` tool.

### 1.11 `agent/budget.py` — `RunBudget` / `RunBudgetExceeded`
- Responsibility: root-run cost/token/call guardrail; `record`, `check`,
  `details`. Wired into both loops before every LLM call.

### 1.12 `agent/settings.py` — `AgentSettings`
- Responsibility: portable, JSON-safe declarative agent configuration that can
  recreate an `Agent` via `create(registry, tools, **runtime)` (injecting
  non-serialisable runtime collaborators).

### 1.13 `agent/decision.py` — `StructuredDecision`
- Responsibility: closed-question model decisions with safe fallback.
(Used by routing/recruiter; not wired into the core loop.)

### 1.14 `agent/effort.py` — per-turn reasoning-effort policy
- Responsibility: `EffortPolicy` protocol + `AdaptiveEffortPolicy`.
- Gap (PAR-1): **wired into the sync loop only**; `AsyncAgent` has no
  `effort_policy` parameter and never forwards `reasoning_effort`.

### 1.15 `agent/stuck_detector.py` — `StuckDetector`
- Responsibility: sliding-window repeated-(tool,args,result) detector;
  `check()` returns gap when the same call+outcome repeats ≥ threshold.
- State owned: the `deque` window on the instance.

### 1.16 `agent/identity.py` — stable per-agent ids
- Responsibility: `agent_id_for` / `async_agent_id_for` mint stable
  WeakKeyDictionary-backed ids; `set_agent_id`/`set_async_agent_id` pre-assign
  at spawn. Source of truth for audit `parent_agent_id`/`agent_id`.

### 1.17 `agent/memory_wiring.py` — recall/store/consolidate/clear
- Responsibility: memory steps around a turn; every function fail-soft and
  returns emittable events.

### 1.18 `agent/result.py` — `AgentResult`
- Responsibility: rich per-run result (`final_text`, `structured_output`,
  `run_id`, `mode`, `usage`, `duration_seconds`, `cancelled`, `error`,
  `to_dict`). Filled on both runtimes in `_build_result`.

### 1.19 `agent/async_classifier.py`, `agent/classifier.py`, `agent/modes.py`
- Responsibility: FLASH/MAX routing — `TaskComplexity`, `Classification`,
  `TaskClassifier`/`AsyncTaskClassifier`, `DefaultClassifier`,
  `LiteLLMClassifier`/`AsyncLiteLLMClassifier` (alias `kinetic-classifier-v1`),
  `AgentMode` + `escalates_to`, sticky-MAX.

## 2. Boundary modules the loop couples to

| Module | Role | Interface used by the loop |
|---|---|---|
| `event/bus.py` | `EventBus` sink; sync `publish` + async `publish_async` | `agent._emit` |
| `hooks/` | `HookRegistry`, `HookPoint`, `HookContext`, `HookResult` | `_trigger_hooks` |
| `security/` | `PermissionPolicy`, `AllowListPolicy`, `PermissivePolicy`, `AuditLogger`, `redact_secrets` | `_prepare_call`/`_finalize_call` |
| `conversation/state.py` | `ConversationState` (Anthropic message shape) | the persistent history |
| `conversation/store.py` | `ConversationStore`/`JsonFileConversationStore` | `_persist_state` |
| `conversation/checkpoint.py` | `fork_store`, `rewind_state` (branch/rewind) | used by callers, not the loop |
| `replay/` | `ReplayRecorder`, `CheckpointManager`, `PendingConfirmationError`, resume helpers | `_persist_state`, confirmation pause |
| `context/` | `assemble_request`, `validate_state`, `ContextManager`, compaction | `_call_llm`, `_maybe_compact_context` |
| `llm/client.py` | `LLMClient`/`LLMResponse`/`ToolCall`; `chat`/`chat_stream` | `_call_llm` |
| `memory/` | `MemoryProvider`, consolidation | `_recall_memory`/… |
| `verify/` | `VerificationEvidence`, `verification_schema` | verify step |
| `subagent/` | delegation tools + guards | tool surface only |
| `observability/` | `ObservabilityLogger` (wildcard attach) | `__init__` attach |

## 3. State ownership: who is the source of truth?

| State | Owner (source of truth) | Notes |
|---|---|---|
| Conversation history | `ConversationState` (`agent.state`) | written only by Agent runtime + memory wiring; validated by `context.validate_state` |
| Run identity / routing | `Agent`/`AsyncAgent` instance fields | mirrored in `checkpoint_runtime_state` for resume |
| Per-run runtime flags | `Agent`/`AsyncAgent` | `_resuming_checkpoint`, `_active_output_schema` |
| Tool registry | `Agent._tools` (dict name->Tool) | both runtimes; checked unique at construction |
| Circuit breakers | `Agent._circuit_breakers` | passed into pure `execution.py` helpers |
| Stuck window | `StuckDetector` | one per agent, opt-in |
| Budget counters | `RunBudget` / `SpawnBudget` | `RunBudget` in the loop; `SpawnBudget` tree-shared in subagents |
| Audit trail | `AuditLogger` | written via `gating.deny_call` + `_finalize_call` |
| Replay/checkpoint | `ReplayStore` + `CheckpointManager` | append-only; raw snapshots only when `capture_raw_snapshots` |
| Memory entries | `MemoryProvider` | fail-soft writes |
| Agent identity | `agent/identity.py` registries | WeakKeyDictionary, minted once |
| **Task lifecycle / step status** | **(none today)** | see `risk_register.md` R-1 — no task/step state machine exists in the loop |
| **Execution journal** | **(none today)** | see `risk_register.md` R-2 — no durable journal |

No module currently owns a task/step state machine; the loop is single-run
linear with an implicit "completed on final answer" rule. This is the central
M3/M4 gap this PR closes.

## 4. Conclusion

The Agent Core is a two-driver + shared-pure-helpers architecture with clear
ownership for loop state. The biggest structural gaps for an enterprise agent
runtime are the missing explicit task/step lifecycle (state machine), the
missing execution journal, and the one confirmed sync/async behavioral gap
(adaptive reasoning effort). Those are the implementation focus of M2–M4.