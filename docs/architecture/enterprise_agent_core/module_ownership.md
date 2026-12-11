# Enterprise Agent Core — Module Ownership Analysis (M1)

Per Part 2.2, for each module: responsibility, state owned, public interfaces,
internal interfaces, dependencies, consumers, side effects, error-handling
responsibility, lifecycle responsibility.

## 1. `agent.agent.Agent` (sync driver)

| Aspect | Value |
|---|---|
| Responsibility | Drive the sync tool-calling loop; own the sync public API and loop control flow. |
| State owned | `_run_id`, `mode`, `max_iterations`, `_max_iterations_override`, `_sticky_max`, `_cancel_event`, `_pause_event`, `_inbox`, `_run_lock`, `_executor`, `_tool_slots`, `_pending_confirmation`, `_pending_remaining_calls`, `_circuit_breakers`, `_consecutive_tool_errors`, `_pending_reflection`, `_active_output_schema`, `_resuming_checkpoint`, `_stop_reason`, `usage`, `last_result`, `plan`, `structured_output`, `verification_evidence`, `_context_integrity_failures`, `_run_started` |
| Public interfaces | `run`, `add_tool`, `tool_schemas`, `cancel`, `pause`, `resume`, `send_message_while_running`, `escalate`, `cancelled`, `run_id`, `last_result`, `state`, `usage`, `mode`, `max_iterations`, `plan`, `structured_output`, `verification_evidence` |
| Internal interfaces | `_run_with_guard`, `_run_loop`, `_call_llm`, `_classify_and_route`, `_apply_mode`, `_create_plan`, `_verify_final_answer`, `_execute_tool_calls[_parallel]`, `_execute_one`, `_prepare_call`, `_finalize_call`, `_run_tool`, `_invoke_tool`, `_retry_transient_tool`, `_resolve_pending_confirmation`, `_maybe_compact_context`, `_maybe_escalate`, `_persist_state`, `_emit`, … |
| Dependencies | all shared agent modules + `context`, `conversation`, `event`, `hooks`, `llm`, `memory`, `observability`, `replay`, `security`, `tool`, `verify` |
| Consumers | SDK users; `server`, `cli`, `eval`, `workflow(s)`, `subagent.delegation` (spawner) |
| Side effects | events, audit writes, state persistence, replay snapshots, memory writes |
| Error handling | tool errors -> ToolResult; planner/verifier per flags; store/recorder failures logged+failed-soft; run exception re-raises after emit |
| Lifecycle | one `run()` per instance; owns thread pool; cancellation surface |

## 2. `agent.async_agent.AsyncAgent` (async driver)

Mirror of the sync driver with asyncio primitives. State owned: identical
fields using `asyncio.Event`/`asyncio.Lock`/`asyncio.Queue`. **Does not own**
`effort_policy` (PAR-1 gap). Lifecycle: `async with self._run_lock`;
native-async tool cancellation is real via `asyncio.wait_for`.

## 3. Shared pure modules — stateless, runtime-agnostic

| Module | Responsibility | State | Public API | Error handling | Lifecycle |
|---|---|---|---|---|---|
| `orchestrator.py` | shared loop helpers | none | `assistant_content`, `format_tool_output`, `tool_output_for_state`, `preview`, `system_prompt_append`, `accepts/needs_idempotency_key`, `idempotency_key`, `first_user_message`, `budget_check`, `verification_problems` | none (pure) | none |
| `execution.py` | per-tool execution decisions | none (breakers caller-owned) | `resolve_tool_timeout`, `resolve_max_transient_retries`, `circuit_is_open`, `record_circuit_result`, `enforce_parallel_thread_safety` | `KINETIC_ENFORCE_THREAD_SAFE=error` raises else warns | none |
| `gating.py` | permission/confirmation gating | none | `confirmation_decision`, `deny_call` | logs denial, builds error result | none |
| `checkpoint.py` | runtime-state checkpoint serialisation | none | `checkpoint_runtime_state`, `restore_checkpoint_runtime_state`, `save_pending_confirmation_checkpoint`, `trim_resolved_call` | `ValueError` on invalid runtime data | none |
| `verification.py` | answer-verification wiring | none | `check_structured`, `interpret_verdict` | fail-closed default | none |
| `planning.py` | plan/verify primitives | `Plan` frozen | `Plan`, `PlanStrategy`, `StaticPlanStrategy` (+ re-exports) | raises `ValueError` on empty plan | none |
| `budget.py` | run budget guardrail | `RunBudget` counters | `RunBudget`, `RunBudgetExceeded` | exception captured by `budget_check` | none |
| `effort.py` | reasoning-effort policy | `AdaptiveEffortPolicy` frozen | `EffortPolicy`, `AdaptiveEffortPolicy` | none | none |
| `stuck_detector.py` | unproductive-loop detection | deque window | `StuckDetector` | none | none |
| `identity.py` | stable agent ids | WeakKeyDictionary registries | `agent_id_for`, `async_agent_id_for`, `set_agent_id`, `set_async_agent_id` | thread-safe lock | weakref cleanup |
| `memory_wiring.py` | memory steps | none | `recall_memory`, `store_memory`, `consolidate_memories`, `clear_working_memory` | fail-soft | none |
| `result.py` | rich run result | `AgentResult` frozen | `AgentResult`, `to_dict` | none | none |
| `settings.py` | portable config | `AgentSettings` frozen | `AgentSettings`, `create`, `save`, `load` | `ValueError` on invalid config | `create` recreates an Agent |
| `structured.py` | structured final answers | none | `schema_instruction`, `can_use_output_tool`, `output_schema_tool_schema`, `check_final_answer` | validation errors -> correction turns | none |
| `verifier.py` | LLM answer judge | `LLMAnswerVerifier` | `AnswerVerifier`, `VerificationResult`, `LLMAnswerVerifier` | fail-closed via `verifier_fail_closed` | none |
| `decision.py` | closed-question model decisions | `StructuredDecision` | `StructuredDecision`, `Decision` | safe fallback, never raises on model failure | none |
| `classifier.py` / `async_classifier.py` | FLASH/MAX routing | classifier instances | `TaskClassifier`, `Classification`, `DefaultClassifier`, `LiteLLMClassifier` (+async) | safe-side fallback to MAX | none |
| `modes.py` | mode enum | — | `AgentMode`, `escalates_to` | — | — |

## 4. Source-of-truth table (who may mutate what)

| State | Source of truth | Who writes | Concurrent access |
|---|---|---|---|
| Conversation history | `ConversationState` | loop + memory wiring | single run thread; async single task |
| Run identity/routing | `Agent`/`AsyncAgent` | loop; `checkpoint.restore_*` on resume | guarded by run lock |
| Tool registry | `Agent._tools` | `__init__`/`add_tool` | not mutated mid-run |
| Circuit breakers | `Agent._circuit_breakers` | `_finalize_call` | run thread |
| Stuck window | `StuckDetector` | `_emit_tool_call_finished` | run thread |
| Run budget | `RunBudget` | `_record_usage`, `budget_check` | locked internally |
| Spawn budget (subagents) | `SpawnBudget` | guarded clients | thread-safe by design |
| Audit trail | `AuditLogger` | `gating.deny_call`, `_prepare_call`, `_finalize_call` | run thread |
| Replay/checkpoint | `ReplayStore` | `ReplayRecorder.handle` | recorder lock |
| Memory entries | `MemoryProvider` | memory_wiring | provider-dependent |
| Agent identity | `identity.Registry` | minted once | thread-safe lock |

## 5. Ownership gaps (inputs to implementation)

- **Task/step status** — no owner exists today (R-1). The new `agent/task.py`
  becomes the single source of truth for task/step state and transitions.
- **Execution journal** — no owner exists today (R-2). The new
  `agent/journal.py` owns journal entries and their persistence; the loop +
  tool dispatch write through a thin boundary.
- **Error classification / recovery policy** — partially owned by
  `execution.py` (per-tool circuit) and `subagent.exceptions`; there is no
  single agent-level failure taxonomy. The new `agent/recovery.py` owns it.