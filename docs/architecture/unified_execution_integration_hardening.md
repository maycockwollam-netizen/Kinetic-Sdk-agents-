# Unified Execution & Enterprise Integration Hardening

This document describes the end-to-end remediation that wires the previously
*advisory-only* engine modules (Autonomy, Multi-Agent, Intelligence, Execution
Excellence) and the Enterprise Security engine into the actual Agent Core
execution lifecycle — so a configured engine is *invoked* at runtime rather
than only existing as a class/constructor/configuration.

It is an integration/hardening pass over the existing milestones (#189–#210);
it introduces **no new milestone** and **no new orchestration framework**.

## Architectural principle

> Having a class, constructor, interface or configuration is NOT the same as
> having a successfully integrated path. A configured engine must be invoked in
> the real execution pipeline, must observe/coordinate through Agent Core's own
> controls, and must be testable through the real execution path.

Every engine remains **advisory and fail-soft**: it may analyse, advise and
coordinate, but it never executes a tool, never grants a permission and never
changes a task's result. All execution, permission, budget/deadline and
cancellation handling stays in Agent Core (the legacy `permission_policy`, the
iteration/budget/duration guards, cooperative cancellation).

## Unified execution pipeline

The run lifecycle for both the sync `Agent` and the async `AsyncAgent` is:

```
Goal → Intelligence → Planning → Validation → Execution → Verification
     → Reflection → Replanning / Completion
```

Contract per stage (identical for sync and async):

| Stage | Typed in → out | Status | Notes |
|-------|----------------|--------|-------|
| Goal understanding | `task` → `IntelligenceResult` | `IntelligenceStatus` | goal brief is injected into the user message |
| Planning | `_planning_task()` (brief included) → `Plan`/`TaskPlan` | created/failed | optional engine fails open; **goal constraints are carried into planning input** |
| Validation | `permission_policy` + `EnterpriseSecurity` gates → allow/deny | `PermissionDecision` | hard denial never executes (see Security propagation) |
| Execution | one tool call → `ToolResult` | success/error/timed-out | timeout/circuit/idempotency live in Agent Core; every outcome auto-feeds Execution Excellence |
| Verification | verifier verdict (evidence) → accepted/rejected | verified/rejected | verifier fail-closed by default; a rejected answer never marks the task completed |
| Reflection | execution/verification signals → strategy correction | prompted | bounded by iteration budget |
| Replanning | bounded; never resets budget/deadline | limited | `replanning_policy` bounds replan cycles |

### Invariants enforced

1. Goal constraints flow into planning (the intelligence brief is prefixed to
   the planning input) and are retained through `TaskPlan` metadata.
2. Planning never drops a hard constraint by itself (it operates on the brief
   text; termination criteria remain in the completion policy).
3. Execution only runs a plan step that passed validation (both security
   gates must allow).
4. Verification checks the *actual* final answer against evidence.
5. A failed verification is never recorded as `completed` — see
   `_finalize_task_outcome` (it transitions to `failed`, never `completed`).
6. Replanning is bounded (`replanning_policy`); a replan never resets the run
   `RunBudget` or the task deadline.
7. Task state transitions go through `transition_task` (illegal transitions
   raise `TaskTransitionError` and are caught).
8. Recovery resumes from a checkpoint without re-running completed steps.

## Shared integration contracts

All engine-interactions used by BOTH loops live in
`kinetic_sdk/agent/engine_integration.py` — the single source of pure,
runtime-agnostic contract logic, eliminating sync/async drift:

* `enforce_tool_security(host, tool_name, tool_input) -> ToolAuthDecision`
* `derive_child_principal(parent, child_id, capabilities=None)` /
  `child_context_for(parent_ctx, child_principal)`
* `run_autonomy_stage(host, task=...)`
* `run_multi_agent_stage(host, objective=...[, participants])`
* `record_execution_feedback(host, kind=..., ...)` + bounded `feedback_store_for`

The sync `Agent` and async `AsyncAgent` share these helpers directly; each wraps
the synchronous engine invocations with `asyncio.to_thread` so a sync engine can
never block the async event loop.

## P0 — Enterprise Security at the tool boundary

`EnterpriseSecurity` (PR #207) is now wired into the **tool execution
boundary** of both `Agent` and `AsyncAgent` via a unified authorization flow:

* `Agent(..., security=EnterpriseSecurity, security_context=SecurityContext,
  security_require_tenant=False, security_require_known_resource=False,
  security_require_known_principal=False, agent_principal=None)`.
* Every tool call must pass **BOTH** the legacy `permission_policy` gate and
  the EnterpriseSecurity gate (deny-by-default on either; no second,
  conflicting authorization system).
* Fail-closed guarantees:
  * no valid `SecurityContext` ⇒ deny (`missing_security_context`);
  * tenant isolation required but no tenant ⇒ deny (`missing_tenant`);
  * cross-tenant access ⇒ deny (`cross_tenant`);
  * unknown resource ⇒ deny (`unknown_resource`);
  * unknown principal ⇒ deny (`unknown_principal`);
  * a broken/unavailable policy ⇒ deny (`policy_error`).
* The agent pre-registers its tools as known resources when
  `security_require_known_resource=True`; a model inventing an unknown tool
  name is rejected at the boundary.
* Audit records never leak secrets (`redact_secrets`); every denial is emitted
  as `security.denied` and logged by the legacy audit logger.
* Child-agent privilege escalation: a child principal derived via
  `derive_child_principal` can never hold a capability its parent lacks and is
  linked by `delegation_parent` with a depth cap.

### Tenant isolation

When `security_require_tenant=True`, a call with no tenant context is denied
before any policy is consulted, and a call whose resource is owned by another
tenant (`EnterpriseSecurity.tenants`) is denied.

## P1 — Autonomy integration

`Agent.autonomy` / `AsyncAgent.autonomy` previously stored the orchestrator but
never invoked it. Now:

* at the start of every fresh run `AutonomyOrchestrator.run(ctx, task)` is
  invoked with a `PhaseContext` reflecting run id, task/session id, the
  cancellation flag and budget;
* after every tool-call round the orchestrator is re-invoked so it receives the
  latest execution results and can re-propose the next step;
* results are stored on `agent.autonomy_result` and surfaced as
  `agent.autonomy_ran`;
* autonomy is advisory only — it never executes tools and never alters
  permissions; it cannot bypass budget/iteration/deadline (those stay in Agent
  Core) and cannot escalate its own rights;
* disabled (`autonomy=None`) ⇒ single-agent behaviour unchanged;
* an autonomy exception is caught and emitted as `agent.engine_stage_failed`
  (never crashes the run).

## P1 — Multi-Agent integration

`Agent.multi_agent` / `AsyncAgent.multi_agent` previously stored the
`MultiAgentOrchestrator` but never invoked it. Now:

* at the start of every fresh run the orchestrator is invoked with the
  objective, a coordinator `AgentIdentity` derived from the agent id, and the
  configured participants (`multi_agent_participants`);
* results are stored on `agent.multi_agent_result` and surfaced as
  `agent.multi_agent_started`;
* delegation bounds are enforced by the `DelegationCoordinator` policy
  (`max_children` / `max_depth` / `max_budget`); the orchestrator never
  bypasses Agent Core (it tracks collaboration/delegation metadata only);
  autonomous child spawning uses the existing subagent
  `DelegateTool`/`run_subagent` machinery and never bypasses policy;
* disabled ⇒ single-agent behaviour unchanged.

## P1 — Automatic Execution Excellence feedback

`offer_execution_feedback()` was only invoked when the caller remembered to
call it. Feedback is now **automatic** at every relevant lifecycle point:

* tool success / failure / timeout → `RecordExecutionFeedback(kind=...)`;
* retry → the recorded entry carries the retry count;
* verification success/failure → `verification_failure` (both on retry and on
  eventual exhaustion);
* task completion / failure / cancellation → terminal feedback.

Guarantees: feedback never changes the task result; no unbounded automatic
retry (limits stay in Agent Core); never alters an authorization decision;
secrets are redacted before entering the bounded ring-buffer store; a real tool
failure is never recorded as a success; a feedback failure is caught and emitted
as `execution.feedback_failed` (never crashes the run); storage is bounded
(`execution_feedback_limit`, default 200).

## P2 — Async Intelligence non-blocking

`AsyncAgent` previously called the synchronous `intelligence.run(...)` directly
on the event loop. It now bridges via `asyncio.to_thread`, so the sync engine
can never block the loop. Autonomy and Multi-Agent stages in the async loop are
similarly bridged.

## Sync / async drift

Both loops share the `engine_integration` contracts; the pure decision logic was
extracted into the shared module and I/O remains in the respective runtime.
Regression tests assert parity across security / autonomy / multi-agent /
feedback paths.

## P1/P2 — Enterprise Platform wiring

* `AgentPlatform.create_agent(...)` propagates the platform's
  `EnterpriseSecurity` and `security_context` into every created agent
  (`async_agent=True` builds an `AsyncAgent`).
* Lifecycle: `start()` after `shutdown()` (or while the underlying `Operations`
  runtime is closed) is a no-op — it cannot fabricate a READY state. `ready()`
  additionally requires the operations runtime to be open.
* `MCPAdapter` no longer fakes success: without a real MCP tool set it FAILS
  CLOSED with a typed `not_configured` error; when configured it dispatches to
  the real tool and returns the real (redacted) result.
* `A2AAdapter` inbox is a bounded queue with backpressure (`inbox_full`) and
  authorization is enforced at the inbox.
* `Metrics` has bounded cardinality (`max_names`); rejected new names are
  observable (`rejected_names()`). `Alerting` has a bounded store with an
  observable dropped-alert counter.

## MCP / A2A supported scope

* **MCP**: real invocation is via the existing `MCPServerRegistry` /
  `MCPToolAdapter`; the protocol adapter fails closed when not configured.
  Cross-host distributed deployment remains out of scope (documented).
* **A2A**: a documented local subset (`PROTOCOL_VERSION = "0.1"`); bounded
  inbox, typed task status/results, authorization at the inbox. No claim of a
  full remote A2A implementation.

## Configuration examples

```python
from kinetic_sdk.agent import Agent
from kinetic_sdk.agent.autonomy import AutonomyOrchestrator
from kinetic_sdk.agent.enterprise_security import (
    DenyByDefaultPolicy, EnterpriseSecurity, IdentityKind, Principal, SecurityContext,
)
from kinetic_sdk.agent.multi_agent import MultiAgentOrchestrator
from kinetic_sdk.security.policy import AllowListPolicy

security = EnterpriseSecurity(DenyByDefaultPolicy({("git", "execute", "git")}))
security.register_resource("git")
principal = Principal("svc-1", IdentityKind.SERVICE, capabilities=("git",), tenant_id="t1")

agent = Agent(
    llm=llm,
    tools=[...],
    permission_policy=AllowListPolicy({"git"}),
    security=security,
    security_context=SecurityContext(principal, correlation_id="op-123"),
    security_require_tenant=True,
    security_require_known_resource=True,
    security_require_known_principal=True,
    autonomy=AutonomyOrchestrator(),
    multi_agent=MultiAgentOrchestrator(),
    execution_feedback_limit=200,
)
```

## Migration guide

* `Agent`/`AsyncAgent` gained new **optional keyword-only** constructor params
  (`security`, `security_context`, `security_require_*`, `agent_principal`,
  `agent_id`, `execution_feedback_limit`, `multi_agent_participants`). Their
  defaults preserve the historical behaviour — existing callers are unchanged.
* `MCPAdapter.invoke(...)` changed contract: it **fails closed** (never fakes
  success) when unconfigured. Callers that relied on the fabricated
  `{"ok": True}` must configure a real MCP tool set or handle the typed
  `not_configured` error.
* `A2AAdapter` gained a bounded inbox (backpressure) and inbox authorization.
* `Metrics`/`Alerting` gained explicit cardinality/retention bounds; a metrics
  name beyond the bound is rejected (observable via `rejected_names()`), alerts
  are evicted by retention (observable via `dropped`).

## Known limitations

* Multi-agent execution is bounded metadata-level collaboration via the
  orchestrator + Agent Core tools; autonomous child spawning uses the existing
  subagent machinery and never bypasses policy.
* EnterpriseSecurity tenant isolation is only as strong as the backend enforces.
* Metrics/alerts are in-memory (bounded) — external sinks (Prometheus/OTel)
  remain out of scope.
* Cross-host / distributed A2A and MCP provisioning remain out of scope.
* No blanket "Enterprise Ready" / production-grade claim is made.