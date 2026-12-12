"""Shared engine-integration contracts for Agent Core (sync + async parity).

Both the synchronous :class:`~kinetic_sdk.agent.agent.Agent` and the
asynchronous :class:`~kinetic_sdk.agent.async_agent.AsyncAgent` route every
engine interaction through these pure, runtime-agnostic helpers so the two
loops cannot drift.

* **Security** — unified :class:`EnterpriseSecurity` enforcement at the tool
  boundary (deny-by-default, unknown principal / unknown resource / missing
  tenant / cross-tenant, secret-redacted audit). It *coordinates* with the
  legacy ``permission_policy`` instead of replacing it: both gates must pass.
* **Autonomy** — runs a configured :class:`AutonomyOrchestrator` inside the
  execution loop as a controlled, advisory orchestration stage.
* **Multi-agent** — runs a configured :class:`MultiAgentOrchestrator` inside
  the loop (opt-in; single-agent behaviour is unchanged when disabled).
* **Execution feedback** — automatic, structured, bounded feedback to the
  Execution Excellence engine on every tool outcome / verification failure.

The helpers never execute tools, never grant permissions and never mutate a
task's result — they only observe and advise through Agent Core's own controls
(permission policy, iteration/budget limits, cancellation).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any

from kinetic_sdk.agent.autonomy.context import PhaseContext, new_phase_run_id
from kinetic_sdk.agent.enterprise_security.security import (
    Principal,
    SecurityContext,
)

__all__ = [
    "AutonomyActionTaken",
    "ToolAuthDecision",
    "build_security_context",
    "child_context_for",
    "consume_autonomy_decision",
    "derive_child_principal",
    "enforce_tool_security",
    "feedback_store_for",
    "record_execution_feedback",
    "run_autonomy_stage",
    "run_multi_agent_stage",
]


# ---------------------------------------------------------------- security


@dataclass(frozen=True)
class ToolAuthDecision:
    """Outcome of applying the unified EnterpriseSecurity gate to one call.

    ``configured=False`` means the host agent has no EnterpriseSecurity and the
    caller falls back to the legacy ``permission_policy`` only (historical
    behaviour). A configured gate that is not allowed means the call must be
    denied — never proceed.
    """

    configured: bool
    allowed: bool = False
    reason: str = ""
    deny_kind: str = ""


def build_security_context(
    principal: Principal, *, correlation_id: str = ""
) -> SecurityContext:
    """Wrap a principal into a propagated :class:`SecurityContext`."""
    return SecurityContext(principal=principal, correlation_id=correlation_id)


def derive_child_principal(
    parent: Principal, child_id: str, *, capabilities: tuple[str, ...] | None = None
) -> Principal:
    """Derive a child principal that can never exceed its parent's rights.

    The child is linked to the parent via ``delegation_parent`` and to a
    *sub*sort of the parent's capabilities (least privilege); its delegation
    depth is one below the parent's guardrail. A child therefore cannot grant
    itself a capability the parent does not already hold.
    """
    caps = (
        tuple(c for c in capabilities if c in parent.capabilities)
        if capabilities is not None
        else parent.capabilities
    )
    return Principal(
        principal_id=child_id,
        kind=parent.kind,
        roles=parent.roles,
        capabilities=caps,
        tenant_id=parent.tenant_id,
        delegation_parent=parent.principal_id,
        max_depth=parent.max_depth + 1,
    )


def child_context_for(
    parent_ctx: SecurityContext, child_principal: Principal
) -> SecurityContext:
    """Build a child's security context, inheriting correlation + policy."""
    return SecurityContext(
        principal=child_principal,
        correlation_id=parent_ctx.correlation_id,
        policy_version=parent_ctx.policy_version,
        delegation_parent=parent_ctx.principal.principal_id,
    )


def _deny_kind(reason: str) -> str:
    lowered = reason.lower()
    if "unknown principal" in lowered:
        return "unknown_principal"
    if "unknown resource" in lowered:
        return "unknown_resource"
    if "tenant" in lowered:
        return "tenant"
    if "security context" in lowered or "context" in lowered:
        return "missing_security_context"
    if "policy evaluation failed" in lowered:
        return "policy_error"
    return "unauthorized"


def enforce_tool_security(
    host: Any, tool_name: str, tool_input: dict[str, Any] | None
) -> ToolAuthDecision:
    """Apply the unified EnterpriseSecurity gate for one tool call.

    This is the **tool execution boundary**. When the host carries an
    EnterpriseSecurity instance the call is authorized BEFORE it may run; any
    failure to produce a valid security context, an unknown principal / unknown
    resource / missing tenant / cross-tenant access / policy error DENIES.
    """
    security = getattr(host, "security", None)
    if security is None:
        return ToolAuthDecision(configured=False)
    ctx = getattr(host, "security_context", None)
    if ctx is None:
        return ToolAuthDecision(
            configured=True,
            reason="missing security context: no authorization is possible",
            deny_kind="missing_security_context",
        )
    require_tenant = bool(getattr(host, "security_require_tenant", False))
    result = security.authorize(
        ctx,
        action="execute",
        resource=tool_name,
        require_tenant_scope=require_tenant,
        require_tenant=require_tenant,
        require_known_resource=bool(
            getattr(host, "security_require_known_resource", False)
        ),
        require_known_principal=bool(
            getattr(host, "security_require_known_principal", False)
        ),
    )
    if result.allowed:
        return ToolAuthDecision(configured=True, allowed=True)
    return ToolAuthDecision(
        configured=True,
        allowed=False,
        reason=result.reason,
        deny_kind=_deny_kind(result.reason),
    )


# ---------------------------------------------------------------- autonomy


def _phase_context(host: Any, *, task: str) -> PhaseContext:
    """Build the PhaseContext an autonomy run observes (read-only)."""
    task_id = ""
    plan = getattr(host, "task_plan", None)
    if plan is not None:
        task_id = getattr(plan, "task_id", "") or ""
    if not task_id:
        task_id = getattr(host, "session_id", "") or ""
    cancelled = False
    cancel = getattr(host, "_cancel_event", None)
    if cancel is not None and getattr(cancel, "is_set", None) is not None:
        try:
            cancelled = bool(cancel.is_set())
        except Exception:  # noqa: BLE001 - an async Event has no is_set()
            cancelled = getattr(host, "cancelled", False)
    return PhaseContext(
        run_id=getattr(host, "_run_id", None) or new_phase_run_id(),
        task_id=task_id,
        session_id=getattr(host, "session_id", "") or "",
        cancelled=cancelled,
        data={"task": task},
    )


def run_autonomy_stage(
    host: Any, *, task: str
) -> Any | None:
    """Run the configured autonomy orchestrator for the current task state.

    Returns the :class:`PhaseResult` (``None`` when autonomy is not configured,
    so single-agent behaviour is unchanged). The stage is advisory: the result
    is stored on the host and surfaced through events; it never executes tools
    and never alters permission decisions.
    """
    autonomy = getattr(host, "autonomy", None)
    if autonomy is None:
        return None
    ctx = _phase_context(host, task=task)
    result = autonomy.run(ctx, task=task)
    host.autonomy_result = result
    host.autonomy_phase_context = ctx
    return result


@dataclass(frozen=True)
class AutonomyActionTaken:
    """The bounded, validated consumption of ONE autonomy proposal.

    Agent Core maps the autonomy proposal to a safe, supported action:

    * ``decision`` — the normalized decision name (none / continue /
      replan / stop / request_clarification / no_action / unsupported).
    * ``action`` — what Agent Core will actually do:
      ``continue``, ``stop``, ``replan``, ``none`` or ``unsupported``.
    * ``handled`` — False when the decision is NOT supported by Agent Core in
      this version (surfaced explicitly, never simulated).
    """

    decision: str
    action: str
    handled: bool
    reason: str = ""


_AUTONOMY_DECISION_MAP = {
    "continue": ("continue", "continue", True),
    "no_action": ("no_action", "none", True),
    "stop": ("stop", "stop", True),
    "replan": ("replan", "replan", True),
    "request_clarification": ("request_clarification", "unsupported", False),
    "unsupported": ("unsupported", "unsupported", False),
}


def consume_autonomy_decision(result: Any) -> AutonomyActionTaken:
    """Turn an autonomy :class:`PhaseResult` into a bounded Agent Core action.

    Autonomy is a proposal layer: this NEVER executes tools, grants
    permissions, mutates the security context, or marks a task complete. It
    only decides which Agent Core control to invoke (continue / replan / stop)
    and reports ``unsupported`` for anything Agent Core cannot honour — an
    invalid or unknown decision is never treated as a silent no-op.
    """
    decision = getattr(result, "decision", None)
    reason = str(getattr(result, "decision_reason", "") or "")
    if decision is None:
        return AutonomyActionTaken("none", "none", True, "no decision proposed")
    raw = (decision.value if isinstance(decision, Enum) else str(decision)).strip().lower()
    mapped = _AUTONOMY_DECISION_MAP.get(raw)
    if mapped is None:
        return AutonomyActionTaken("unsupported", "unsupported", False,
                                   f"unknown autonomy decision {raw!r}")
    decision_name, action, handled = mapped
    return AutonomyActionTaken(decision_name, action, handled, reason)


# ------------------------------------------------------------- multi-agent


def _coordinator_identity(host: Any):
    """Build the host's :class:`AgentIdentity` for collaboration."""
    from kinetic_sdk.agent.multi_agent.collaboration import AgentIdentity, AgentRole

    agent_id = getattr(host, "agent_id", "") or getattr(host, "session_id", "") or "kinetic"
    return AgentIdentity(agent_id=agent_id, role=AgentRole.COORDINATOR)


def run_multi_agent_stage(
    host: Any,
    *,
    objective: str,
    participants: list[Any] | None = None,
) -> Any | None:
    """Run the configured multi-agent orchestrator for this run.

    Returns the :class:`MultiAgentResult` (``None`` when multi-agent is not
    configured). Authorized delegation stays in Agent Core: the orchestrator
    only tracks collaboration/delegation metadata and is never an execution
    bypass.
    """
    ma = getattr(host, "multi_agent", None)
    if ma is None:
        return None
    parts = participants if participants is not None else list(
        getattr(host, "multi_agent_participants", None) or []
    )
    result = ma.run(objective=objective, coordinator=_coordinator_identity(host), participants=parts)
    host.multi_agent_result = result
    return result


# ------------------------------------------------------ execution feedback


def feedback_store_for(host: Any, limit: int = 200):
    """Return the host's bounded feedback store, creating it if missing."""
    store = getattr(host, "_execution_feedback_store", None)
    if store is None:
        store = deque(maxlen=limit)
        host._execution_feedback_store = store
    return store


def record_execution_feedback(
    host: Any,
    *,
    kind: str,
    tool_name: str | None = None,
    result: Any | None = None,
    retry_count: int = 0,
    verification_failed: bool = False,
    verification_state: str | None = None,
) -> Any | None:
    """Feed one structured execution outcome into Execution Excellence.

    Runs automatically (no manual caller hook) whenever the execution
    excellence engine is configured. Never raises and never changes the task
    result: a failure is downgraded to an ``execution.feedback_failed`` event
    and the entry is still recorded (redacted) in the host's bounded store.
    """
    ee = getattr(host, "execution_excellence", None)
    store = feedback_store_for(host, getattr(host, "execution_feedback_limit", 200) or 200)
    task_id = ""
    plan = getattr(host, "task_plan", None)
    if plan is not None:
        task_id = getattr(plan, "task_id", "") or ""
    if not task_id:
        task_id = getattr(host, "session_id", "") or ""
    entry = {
        "kind": kind,
        "tool_name": tool_name,
        "retry_count": retry_count,
        "verification_failed": verification_failed,
        "verification_state": verification_state,
    }
    outcome = None
    if ee is not None:
        try:
            from kinetic_sdk.agent.execution_excellence.adaptive import RuntimeFeedback
            from kinetic_sdk.agent.execution_excellence.context import ExecutionContext

            feedback = RuntimeFeedback(
                task_id=task_id,
                step_id=kind,
                tool_name=tool_name,
                tool_result=result,
                retry_count=retry_count,
                verification_failed=verification_failed,
            )
            outcome = ee.run_feedback(ExecutionContext(task_id=task_id), feedback)
        except Exception:  # noqa: BLE001 - feedback must never crash the run
            outcome = None
            # The host wrapper (sync/async) reports ``execution.feedback_failed``
            # so a failure here is never silent AND never crashes the run.
    # Redact any sensitive content before it reaches the (shared) store.
    entry["kind"] = _redact(entry["kind"] or "")
    if entry["tool_name"]:
        entry["tool_name"] = _redact(entry["tool_name"])
    entry["outcome_status"] = (
        getattr(getattr(outcome, "decision", None), "status", None)
        if outcome is not None
        else None
    )
    store.append(entry)
    return outcome


def _redact(text: Any) -> str:
    from kinetic_sdk.security.redact import redact_secrets

    return redact_secrets(str(text)[:2000])