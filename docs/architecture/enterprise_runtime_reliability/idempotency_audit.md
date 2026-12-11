# Idempotency audit (M0) — identities & side effects

## 1. Current implementation (verified)

- `agent/ids.py`: `ExecutionIds`, `ToolExecutionIdentity(execution_id,
  idempotency_key, request_id, task_id, step_id)`; `step_id`, `attempt_id`,
  `new_tool_execution_id`, `tool_execution_identity(tool, arguments,
  request_id)` → deterministic `idempotency_key` (sha256 of
  tool+arguments+request_id).
- `agent/orchestrator.py`: `accepts_idempotency_key` /
  `needs_idempotency_key` (`WRITE`/`DESTRUCTIVE` tools) / `idempotency_key`.
- `Agent._invoke_tool` injects `idempotency_key=` kwarg for write/destructive
  tools that accept it.
- `tool/base.py` `ToolRiskLevel`: READ_ONLY / WRITE / DESTRUCTIVE.

## 2. Findings

- **R-1 (P1) — no completed-outcome registry.** The idempotency *key* is
  derived and forwarded, but nothing records the *outcome* (succeeded/failed/
  unknown) of a tool execution keyed by idempotency key. A repeated dispatch
  (repeated resume/retry, or a response lost after an external action) can
  therefore produce a duplicate side effect.
  *correction:* `agent/execution_idempotency.py` `ToolExecutionRegistry`
  (state per idempotency key); skip or record outcome; no blind retry of
  `UNKNOWN`.
- **R-2 (P1) — no side-effect classification drives retry gating.**
  `needs_idempotency_key` maps risk levels crudely. We need an explicit
  `SideEffectClass` (READ_ONLY / IDEMPOTENT_WRITE / NON_IDEMPOTENT /
  UNKNOWN) so categories 3-4 are never auto-retried.
- **R-3 (P2) — identities are not persisted**, so a restart forgets "this
  execution id already ran". Persisting the tool-execution registry closes
  the gap for eligible operations.

## 3. Guarantee we will (and won't) claim

- **Will:** at-least-once dispatch with a durable outcome registry that
  prevents *known* duplicate effects at boundaries that support an
  idempotency key; `UNKNOWN` outcomes always surface for reconciliation, never
  auto-retried.
- **Won't:** "exactly-once" for external non-idempotent tools.