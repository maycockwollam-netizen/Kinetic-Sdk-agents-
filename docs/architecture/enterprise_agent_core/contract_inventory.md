# Enterprise Agent Core — Contract Inventory (M1)

Inventory of existing contracts relevant to orchestration, against the
Part 3.2 contract checklist. "Add" decision at the bottom reflects what the
audit proved necessary.

## 1. Existing contracts

### Core loop interfaces
| Contract | File | Kind | Notes |
|---|---|---|---|
| `LLMClient.chat/chat_stream` | `llm/client.py` | ABC | `(messages, tools, system)` -> `LLMResponse`; stream yields `StreamEvent` |
| `AsyncLLMClient` | `llm/client.py` | ABC | async twin |
| `Tool.execute / execute_async` | `tool/base.py` | ABC | kwargs dispatch; `ToolResult` |
| `ToolResult` | `tool/base.py` | dataclass | `output`, `error`, `is_error`, `duration_seconds`, `metadata`, `artifacts`, `failure_category` |
| `ToolExecutionPolicy` | `tool/base.py` | dataclass | `timeout_seconds`, `max_transient_retries`, `circuit_breaker_threshold`, `circuit_breaker_cooldown_seconds` |
| `ConversationState` | `conversation/state.py` | dataclass | Anthropic-shape history |
| `ConversationStore` | `conversation/store.py` | ABC | load/save |
| `Event` / `EventBus` | `event/bus.py` | dataclass/class | `publish`, `publish_async`, wildcard |
| `HookPoint`/`HookContext`/`HookResult`/`Hook` | `hooks/base.py` | enum+dataclass+protocol | `ON_*` points, `should_continue`/`modified_context` |
| `HookRegistry` | `hooks/registry.py` | class | register/unregister/trigger/_async |
| `PermissionPolicy`/`PermissionDecision` | `security/policy.py` | ABC+dataclass | `check(tool_name, tool_input)` |
| `AuditLogger` | `security/audit.py` | ABC | log_tool_call/result/permission_denied/log_event |
| `ContextManager` | `context/manager.py` | ABC | `should_compact`/`compact` |
| `TaskClassifier`/`AsyncTaskClassifier` | `agent/classifier.py` | ABC | `classify(task)` -> `Classification` |
| `PlanStrategy`/`Plan` | `agent/planning.py` | protocol+dataclass | `create_plan(task, tools)` -> `Plan(goal, steps, metadata)` |
| `AnswerVerifier`/`VerificationResult` | `agent/verifier.py` | protocol+dataclass | `verify(task, answer, plan)` |
| `MemoryProvider`/`MemoryConsolidator` | `memory/*` | ABC | add/search/all/clear; consolidate |
| `ObservabilityLogger` | `observability/logger.py` | ABC | attach/detach/handle -> entries |
| `RunBudget` | `agent/budget.py` | class | record/check/details |
| `ReplayStore`/`ReplayRecorder`/`CheckpointManager` | `replay/` | ABC/class | append-only run timeline + resume |

### Event schema inventory (agent.* + context.* + security.*)
Captured in `execution_lifecycle.md` §2. All carry `run_id` when a run is in
flight. Structured-output and verification events carry schema/feedback.

## 2. Part 3.2 checklist status

| Needed contract | Exists? | Verdict |
|---|---|---|
| Agent execution context | partial | `HookContext` carries run_id/iteration per hook point |
| Task execution context | **no** | R-1 — new `TaskContext` needed |
| Execution request | **no** | `run(user_message, *, stream, output_schema, structured_retries, verify)` is the de-facto request; no typed object. |
| Execution result | yes | `AgentResult` (post-hoc) |
| Plan result | partial | `Plan` (no status/revision) — R-1 |
| Tool dispatch request | partial | `ToolCall(id, name, arguments)` |
| Tool execution result | yes | `ToolResult` |
| Lifecycle event | yes | `Event` + documented schemas |
| Recovery request | **no** | R-2/R-9 — pending-confirmation + state_store only |
| Completion result | yes (implicit) | `AgentResult` + final text |

## 3. Add decision (only what the audit proved necessary)

1. **`TaskStatus` / `TaskStep` / `TaskPlan`** (`agent/task.py`) — the audit
   proves the loop cannot express step completion, dependencies, replanning,
   or validated completion without them. Replaces the implicit
   "final answer == done" rule when a task plan is active.
2. **`TaskContext`** (`agent/task.py`) — typed per-task context carrying
   `task_id`, `correlation_id`, plan revision, deadline, budgets. Used by the
   loop powering journal/correlation (R-6).
3. **`CompletionPolicy`** (`agent/task.py`) — declarative completion
   validation: required steps done, no pending executions, no outstanding
   approvals. Fed by loop state (steps, pending batch, pending confirmation).
4. **`ReplanningPolicy`** (`agent/task.py`) — bounds on replanning:
   `max_replans`, deadline, cycle detection by step signature.
5. **`JournalEntry` / `ExecutionJournal`** (`agent/journal.py`) —
   schema-versioned, append-only, redacted journal (R-2).
6. **`RecoveryCategory` + strategy mapping** (`agent/recovery.py`) — single
   failure taxonomy with per-category strategy (R-9).
7. **`RequestId`/`TaskId`/`StepId`/`AttemptId`** (`agent/ids.py`) — identity
   set used by journal + idempotency (R-8).

Contracts must stay implementation-neutral: they live in `agent/` (pure,
runtime-agnostic), do NOT import `asyncio`/`threading`, and are directly
unit-testable — matching the ADR-0001 pattern.