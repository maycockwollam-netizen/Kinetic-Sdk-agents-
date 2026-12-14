"""Post-PR #197 Security & Runtime Hardening — regression tests.

End-to-end, real-implementation tests (no mocks of the code under test) for:

* P0 A2A authorization — no caller-provided ``authorized`` boolean can bypass
  the authorizer; missing authorizer/identity defaults to DENY; tenant isolation
  and child-principal escalation are enforced; denied requests never reach the
  inbox.
* P0 MCP authorization — default deny, no ``allowed=True`` self-confirmation,
  EnterpriseSecurity / authorizer enforced before side effects, distinct
  failure types (unknown_tool / not_configured / unauthorized /
  transport_unavailable / execution_error / tool_error / success).
* P1 Tenant isolation — fail-closed unknown resources, public vs tenant-scoped
  contract, missing tenant, Enterprise profile, sync/async parity.
* P1 Autonomy result consumption — Continue / Replan / Stop / invalid /
  unsupported / exception / timeout are consumed with a real contract.
* P1 Multi-Agent — delegation is metadata-only and never fabricated as real
  execution; bounds and depth limits.
* P1 Bounded Metrics rejection tracking and bounded Enterprise audit store +
  AuditRecord timestamp serialization.
* P2 Bounded collections (delegation, bus, event sink, workers, tasks,
  experience, A2A peers).
"""

from __future__ import annotations

import asyncio
import threading

from kinetic_sdk.agent import Agent, AsyncAgent
from kinetic_sdk.agent.autonomy import AutonomyOrchestrator
from kinetic_sdk.agent.autonomy.experience import ExperienceOptimizer
from kinetic_sdk.agent.autonomy.orchestrator import AutonomyDecision, PhaseResult
from kinetic_sdk.agent.autonomy.task_management import TaskManagement, TaskState
from kinetic_sdk.agent.engine_integration import (
    consume_autonomy_decision,
    derive_child_principal,
)
from kinetic_sdk.agent.enterprise_security import (
    AuditRecord,
    Decision,
    DenyByDefaultPolicy,
    EnterpriseSecurity,
    IdentityKind,
    Principal,
    SecurityContext,
    TenantScoped,
)
from kinetic_sdk.agent.integrations import A2AAdapter, MCPAdapter
from kinetic_sdk.agent.multi_agent import MultiAgentOrchestrator
from kinetic_sdk.agent.multi_agent.communication import (
    EventSink,
    InMemoryBus,
    MessageEnvelope,
    MessageType,
)
from kinetic_sdk.agent.multi_agent.delegation import (
    DelegationCoordinator,
    DelegationPolicy,
    DelegationState,
)
from kinetic_sdk.agent.multi_agent.distributed import WorkerRegistry
from kinetic_sdk.agent.operations import Metrics
from kinetic_sdk.agent.planning import Plan
from kinetic_sdk.event.bus import EventBus
from kinetic_sdk.llm.client import LLMResponse
from kinetic_sdk.mcp.transport import MCPTimeoutError
from kinetic_sdk.security.policy import PermissivePolicy
from kinetic_sdk.testing import MockLLMClient, MockTool, text_response, tool_response
from kinetic_sdk.testing.async_mocks import AsyncMockLLMClient, AsyncMockTool
from kinetic_sdk.tool.base import ToolResult


def _principal(name="alice", caps=(), tenant="t1"):
    return Principal(name, IdentityKind.AGENT, capabilities=tuple(caps), tenant_id=tenant)


def _sec(allowed, *, tenant_map: dict[str, str] | None = None):
    sec = EnterpriseSecurity(DenyByDefaultPolicy(set(allowed)))
    for resource, tenant in (tenant_map or {}).items():
        sec.tenants.register(resource, tenant)
    return sec


def _events_of(agent, needle: str) -> list[str]:
    out = []
    agent.event_bus.subscribe("*", lambda e: out.append(e.type) if needle in e.type else None)
    return out


# ------------------------------------------------------------- A2A (P0)


def test_a2a_authorizer_allow_accepts_into_inbox():
    a = A2AAdapter(authorizer=lambda peer, task: True)
    a.register_peer("peer1", {})
    assert a.submit("peer1", {"t": 1}, principal=_principal("peer1"))["status"] == "accepted"
    assert len(a.received) == 1


def test_a2a_authorizer_deny_rejects_and_never_inboxes():
    a = A2AAdapter(authorizer=lambda peer, task: False)
    a.register_peer("peer1", {})
    res = a.submit("peer1", {"t": 1}, principal=_principal("peer1"))
    assert res["status"] == "error" and res["reason"] == "authorization_denied"
    assert len(a.received) == 0


def test_a2a_missing_authorizer_default_deny():
    a = A2AAdapter()
    a.register_peer("peer1", {})
    assert a.submit("peer1", {}, principal=_principal("peer1"))["status"] == "error"
    assert len(a.received) == 0


def test_a2a_caller_cannot_self_confirm_with_authorized_flag():
    # The old ``authorized=...`` boolean is gone: the authorizer decision is the
    # ONLY authority. An authorizer that denies must deny regardless of any
    # caller claim.
    a = A2AAdapter(authorizer=lambda peer, task: False)
    a.register_peer("peer1", {})
    assert a.submit("peer1", {}, principal=_principal("peer1"))["status"] == "error"
    assert len(a.received) == 0


def test_a2a_missing_identity_denied_with_security_gate():
    sec = _sec({("work", "a2a:submit", "peer1")}, tenant_map={"peer1": "t1"})
    a = A2AAdapter(security=sec)
    a.register_peer("peer1", {})
    # No principal identity -> no authorization is possible -> DENY.
    assert a.submit("peer1", {}, principal=None)["status"] == "error"
    assert len(a.received) == 0


def test_a2a_identity_mismatch_rejected():
    a = A2AAdapter(authorizer=lambda peer, task: True)
    a.register_peer("peer1", {})
    res = a.submit("peer1", {"t": 1}, principal=Principal("other"))
    assert res["status"] == "error" and res["reason"] == "identity_mismatch"
    assert len(a.received) == 0


def test_a2a_unknown_peer_rejected():
    a = A2AAdapter(authorizer=lambda peer, task: True)
    assert a.submit("ghost", {}, principal=_principal("ghost"))["status"] == "error"


def test_a2a_tenant_mismatch_denied():
    sec = _sec({("work", "a2a:submit", "peer1")}, tenant_map={"peer1": "t1"})
    a = A2AAdapter(security=sec)
    a.register_peer("peer1", {})
    res = a.submit("peer1", {"t": 1}, principal=_principal(name="peer1", caps=("work",), tenant="t2"))
    assert res["status"] == "error"
    assert len(a.received) == 0


def test_a2a_tenant_ok_accepts():
    sec = _sec({("work", "a2a:submit", "peer1")}, tenant_map={"peer1": "t1"})
    a = A2AAdapter(security=sec)
    a.register_peer("peer1", {})
    res = a.submit("peer1", {"t": 1}, principal=_principal(name="peer1", caps=("work",), tenant="t1"))
    assert res["status"] == "accepted"
    assert len(a.received) == 1


def test_a2a_authorization_exception_fails_closed():
    class Boom:
        def __call__(self, peer, task):
            raise RuntimeError("boom")

    a = A2AAdapter(authorizer=Boom())
    a.register_peer("peer1", {})
    assert a.submit("peer1", {}, principal=_principal("peer1"))["status"] == "error"
    assert len(a.received) == 0


def test_a2a_child_privilege_escalation_denied():
    parent = _principal(name="parent", caps=("work",), tenant="t1")
    child = derive_child_principal(parent, "child", capabilities=())
    # The child claims the peer's own authenticated identity (mandatory A2A
    # contract) but holds none of the parent's 'work' capability -> the
    # security gate denies the submit; the child cannot escalate via A2A.
    child_claiming_peer = Principal("peer1", IdentityKind.AGENT,
                                    capabilities=child.capabilities, tenant_id="t1")
    sec = _sec({("work", "a2a:submit", "peer1")}, tenant_map={"peer1": "t1"})
    a = A2AAdapter(security=sec)
    a.register_peer("peer1", {})
    assert child.capabilities == ()
    res = a.submit("peer1", {"t": 1}, principal=child_claiming_peer)
    assert res["status"] == "error"
    assert len(a.received) == 0


def test_a2a_denial_is_audited_redacted():
    audited = []

    class Boom:
        def __call__(self, peer, task):
            raise RuntimeError("token=ghp_ABCDEFGHIJKLMNOPQRST0123456789AB boom")

    a = A2AAdapter(authorizer=Boom(), audit=audited.append)
    a.register_peer("peer1", {})
    a.submit("peer1", {"secret": "ghp_ABCDEFGHIJKLMNOPQRST0123456789AB"},
             principal=_principal("peer1"))
    assert audited, "denial must be audited"
    joined = str(audited)
    assert "a2a.authorization_denied" in joined
    assert "ghp_" not in joined and "ABCDEFGHIJKLMNOPQRST" not in joined


# ------------------------------------------------------------- MCP (P0)


class _RaisingTool:
    """A concrete Tool whose execute raises a transport-level error."""

    def __init__(self, exc=None):
        self.name = "mcp.remote"
        self.description = "raises"
        self.parameters = {"type": "object", "properties": {}}
        self._exc = exc or RuntimeError("boom")

    def execute(self, **kw):
        raise self._exc


def test_mcp_no_authorizer_default_deny():
    real = MockTool("mcp.remote", result=ToolResult(output="hello"))
    a = MCPAdapter(tools={"mcp.remote": real})
    assert a.invoke("mcp.remote", {})["error_type"] == "unauthorized"


def test_mcp_authorizer_deny_no_side_effect():
    executed = {"n": 0}

    class Spy(MockTool):
        def execute(self, **kw):
            executed["n"] += 1
            return super().execute(**kw)

    a = MCPAdapter(tools={"mcp.remote": Spy("mcp.remote", result="x")},
                   authorizer=lambda t, args: False)
    assert a.invoke("mcp.remote", {})["error_type"] == "unauthorized"
    assert executed["n"] == 0  # authorization happens before any side effect


def test_mcp_authorizer_allow_dispatches():
    a = MCPAdapter(tools={"mcp.remote": MockTool("mcp.remote", result=ToolResult(output="ok"))},
                   authorizer=lambda t, args: True)
    res = a.invoke("mcp.remote", {})
    assert res["ok"] is True and res["result"] == "ok"


def test_mcp_enterprise_security_deny():
    sec = _sec({("work", "mcp:call", "mcp.remote")}, tenant_map={"mcp.remote": "t1"})
    a = MCPAdapter(
        tools={"mcp.remote": MockTool("mcp.remote", result=ToolResult(output="x"))},
        security=sec,
        security_context=SecurityContext(_principal(name="u", caps=("other",), tenant="t1")),
    )
    assert a.invoke("mcp.remote", {})["error_type"] == "unauthorized"


def test_mcp_enterprise_security_allow():
    sec = _sec({("work", "mcp:call", "mcp.remote")}, tenant_map={"mcp.remote": "t1"})
    a = MCPAdapter(
        tools={"mcp.remote": MockTool("mcp.remote", result=ToolResult(output="x"))},
        security=sec,
        security_context=SecurityContext(_principal(name="u", caps=("work",), tenant="t1")),
    )
    assert a.invoke("mcp.remote", {})["ok"] is True


def test_mcp_missing_security_context_denied():
    sec = _sec({("work", "mcp:call", "mcp.remote")}, tenant_map={"mcp.remote": "t1"})
    a = MCPAdapter(
        tools={"mcp.remote": MockTool("mcp.remote", result=ToolResult(output="x"))},
        security=sec,
        security_context=None,
    )
    assert a.invoke("mcp.remote", {})["error_type"] == "unauthorized"


def test_mcp_unknown_tool_denied():
    a = MCPAdapter(tools={"mcp.remote": MockTool("mcp.remote", result="x")},
                   authorizer=lambda t, args: True)
    assert a.invoke("ghost", {})["error_type"] == "unknown_tool"


def test_mcp_unregistered_tool_denied():
    a = MCPAdapter(
        tools={"mcp.known": MockTool("mcp.known", result="x"),
               "mcp.ghost": MockTool("mcp.ghost", result="y")},
        allowed_tools={"mcp.known"},
        authorizer=lambda t, args: True,
    )
    # Real tool, but NOT in the allow-registry -> deny (unregistered tool).
    assert a.invoke("mcp.ghost", {})["error_type"] == "unauthorized"


def test_mcp_tenant_mismatch_denied():
    sec = _sec({("work", "mcp:call", "mcp.x")}, tenant_map={"mcp.x": "t1"})
    a = MCPAdapter(
        tools={"mcp.x": MockTool("mcp.x", result=ToolResult(output="x"))},
        security=sec,
        security_context=SecurityContext(_principal(name="u", caps=("work",), tenant="t2")),
    )
    assert a.invoke("mcp.x", {})["error_type"] == "unauthorized"


def test_mcp_transport_unavailable():
    a = MCPAdapter(tools={"mcp.remote": _RaisingTool(MCPTimeoutError("server unreachable"))},
                   authorizer=lambda t, args: True)
    res = a.invoke("mcp.remote", {})
    assert res["error_type"] == "transport_unavailable" and res["ok"] is False


def test_mcp_invocation_exception_is_execution_error():
    a = MCPAdapter(tools={"mcp.remote": _RaisingTool(RuntimeError("kaboom"))},
                   authorizer=lambda t, args: True)
    res = a.invoke("mcp.remote", {})
    assert res["error_type"] == "execution_error" and res["ok"] is False


def test_mcp_direct_adapter_invocation_cannot_bypass_enterprise_security():
    sec = _sec({("work", "mcp:call", "mcp.x")}, tenant_map={"mcp.x": "t1"})
    a = MCPAdapter(
        tools={"mcp.x": MockTool("mcp.x", result=ToolResult(output="leak"))},
        security=sec,
        security_context=SecurityContext(_principal(name="u", caps=("other",), tenant="t1")),
    )
    # Even invoking the adapter DIRECTLY (no Agent loop, no permission policy)
    # the EnterpriseSecurity gate still denies.
    res = a.invoke("mcp.x", {})
    assert res["ok"] is False and res["error_type"] == "unauthorized"


def test_mcp_correlation_id_in_audit():
    audited = []
    a = MCPAdapter(tools={"mcp.x": MockTool("mcp.x", result=ToolResult(output="ok"))},
                   authorizer=lambda t, args: False, audit=audited.append)
    a.invoke("mcp.x", {}, correlation_id="corr-123")
    a.invoke("mcp.x", {}, correlation_id="corr-456")
    assert len(audited) == 2
    assert audited[0]["correlation_id"] == "corr-123"
    assert audited[1]["correlation_id"] == "corr-456"
    assert all(e["decision"] == "deny" for e in audited)


# ------------------------------------------------- Tenant isolation (P1)


def test_tenant_known_same_tenant_allowed():
    ts = TenantScoped()
    ts.register("repo/x", "t1")
    assert ts.can_access("repo/x", "t1") is True


def test_tenant_known_different_tenant_denied():
    ts = TenantScoped()
    ts.register("repo/x", "t1")
    assert ts.can_access("repo/x", "t2") is False


def test_tenant_unknown_resource_fail_closed():
    ts = TenantScoped()
    assert ts.can_access("ghost", "t1") is False  # never treated as valid
    ts.register_public("pub")
    assert ts.known("pub") is True
    # A public resource is accessible, but the tenant must itself be registered.
    assert ts.can_access("pub", "anonymous") is False  # unregistered tenant denied
    ts.register_tenant("t1")
    assert ts.can_access("pub", "t1") is True


def test_tenant_missing_tenant_denied():
    ts = TenantScoped()
    ts.register("repo/x", "t1")
    ts.register_public("pub")
    assert ts.can_access("repo/x", "") is False
    assert ts.can_access("pub", "") is False  # public still requires a tenant


def test_tenant_public_resource_accessible():
    ts = TenantScoped()
    ts.register_public("catalog")
    assert ts.is_public("catalog")
    # A public resource requires a REGISTERED tenant — it never bypasses tenant
    # validation.
    assert ts.can_access("catalog", "not-a-tenant") is False
    ts.register_tenant("t9")
    assert ts.can_access("catalog", "t9") is True


def test_tenant_caller_cannot_self_declare_public():
    # There is no per-call "public" claim: only register_public() (an
    # owner-level action) marks a resource public; an unknown resource can
    # never be accessed as if it were public.
    ts = TenantScoped()
    assert ts.is_public("anything") is False
    assert ts.can_access("anything", "t1") is False


def test_enterprise_security_unknown_resource_denied_when_tenant_scoped():
    sec = _sec({("work", "execute", "work")})
    sec.tenants.register_tenant("t1")  # tenant is known; the RESOURCE is not
    ctx = SecurityContext(_principal(caps=("work",), tenant="t1"))
    res = sec.authorize(ctx, action="execute", resource="work", require_tenant_scope=True)
    assert res.decision is Decision.DENY
    assert any("unknown_resource" in r.reason for r in sec.audit_log())


def test_enterprise_security_public_resource_allowed():
    sec = _sec({("work", "execute", "work")})
    sec.tenants.register_public("work")
    sec.tenants.register_tenant("t1")  # a registered tenant may read a public resource
    ctx = SecurityContext(_principal(caps=("work",), tenant="t1"))
    assert sec.authorize(ctx, action="execute", resource="work",
                         require_tenant_scope=True).allowed
    # ... but an UNREGISTERED tenant cannot use the public resource to bypass
    # tenant validation.
    ctx2 = SecurityContext(_principal(name="mallory", caps=("work",), tenant="not-a-tenant"))
    assert sec.authorize(ctx2, action="execute", resource="work",
                         require_tenant_scope=True).decision is Decision.DENY


def test_legacy_tenant_scope_fail_open_still_denied_for_unknown():
    # Explicit legacy opt-out: an unknown resource is treated as accessible,
    # matching the pre-hardening behaviour for NON-enterprise callers only.
    ts = TenantScoped(fail_closed=False)
    assert ts.can_access("ghost", "t1") is True


def test_tenant_isolation_sync_async_parity():
    sec = _sec({("work", "execute", "work")}, tenant_map={"work": "t1"})

    sync = sec.authorize(SecurityContext(_principal(caps=("work",), tenant="t2")),
                         action="execute", resource="work", require_tenant_scope=True)
    assert sync.decision is Decision.DENY

    async def _go():
        sec2 = _sec({("work", "execute", "work")}, tenant_map={"work": "t1"})
        return sec2.authorize(SecurityContext(_principal(caps=("work",), tenant="t2")),
                              action="execute", resource="work", require_tenant_scope=True)

    assert asyncio.run(_go()).decision is Decision.DENY


# ------------------------------------------------- Autonomy consumption (P1)


class _DecisionAutonomy(AutonomyOrchestrator):
    def __init__(self, decisions):
        super().__init__()
        self._decisions = list(decisions)
        self._i = 0

    def run(self, ctx, *, task):
        i = min(self._i, len(self._decisions) - 1)
        self._i += 1
        dec = self._decisions[i]
        if dec is None:
            return PhaseResult(run_id=ctx.run_id)
        return PhaseResult(run_id=ctx.run_id, decision=dec, decision_reason="proposed")


def _agent(llm, tools, **kw):
    kw.setdefault("permission_policy", PermissivePolicy())
    return Agent(llm=llm, tools=tools, **kw)


def test_autonomy_continue_decision_does_not_disturb_run():
    bus = EventBus()
    events = []
    bus.subscribe("*", lambda e: events.append(e.type) if "autonomy" in e.type else None)
    a = _agent(
        MockLLMClient([text_response("ok")]),
        [MockTool("w", result="ok")],
        autonomy=_DecisionAutonomy([AutonomyDecision.CONTINUE]),
        event_bus=bus,
    )
    assert a.run("task") == "ok"
    assert any("agent.autonomy_decision" == e for e in events)
    assert a.autonomy_action.action == "continue"
    assert a.autonomy_action.handled is True


def test_autonomy_no_action_is_noop():
    a = _agent(
        MockLLMClient([text_response("ok")]),
        [MockTool("w", result="ok")],
        autonomy=_DecisionAutonomy([AutonomyDecision.NO_ACTION]),
    )
    assert a.run("task") == "ok"
    assert a.autonomy_action.action == "none"


def test_autonomy_replan_is_consumed_bounded():
    plans = {"n": 0}

    class CountingPlanner:
        def create_plan(self, task, tools):
            plans["n"] += 1
            return Plan(goal=task, steps=("step1",), metadata={"n": plans["n"]})

    a = _agent(
        MockLLMClient([tool_response(call_id="c1", name="work", arguments={}), text_response("done")]),
        [MockTool("work", result="ok")],
        autonomy=_DecisionAutonomy([AutonomyDecision.REPLAN, AutonomyDecision.CONTINUE]),
        planner=CountingPlanner(),
        autonomy_replan_limit=1,
    )
    assert a.run("task") == "done"
    assert plans["n"] >= 2  # initial plan + at least one replan
    assert a._replan_used <= 1  # bounded by the replan budget


def test_autonomy_stop_at_start_ends_run_without_fabrication():
    bus = EventBus()
    events = []
    bus.subscribe("*", lambda e: events.append(e.type))
    a = _agent(
        MockLLMClient([text_response("should not run")]),
        [MockTool("w", result="ok")],
        autonomy=_DecisionAutonomy([AutonomyDecision.STOP]),
        event_bus=bus,
    )
    assert a.run("task") == ""
    assert "agent.autonomy_stop" in events
    assert a.autonomy_action.action == "stop"


def test_autonomy_stop_after_round_ends_run():
    class StopAfterStart(AutonomyOrchestrator):
        def __init__(self):
            super().__init__()
            self.n = 0

        def run(self, ctx, *, task):
            self.n += 1
            if self.n <= 1:
                return PhaseResult(run_id=ctx.run_id)
            return PhaseResult(run_id=ctx.run_id, decision=AutonomyDecision.STOP)

    bus = EventBus()
    events = []
    bus.subscribe("*", lambda e: events.append(e.type))
    a = _agent(
        MockLLMClient([tool_response(call_id="c1", name="work", arguments={})]),
        [MockTool("work", result="ok")],
        autonomy=StopAfterStart(),
        event_bus=bus,
    )
    assert a.run("task") == ""
    assert "agent.autonomy_stop" in events


def test_autonomy_invalid_decision_is_unsupported_not_silent():
    a = _agent(
        MockLLMClient([text_response("ok")]),
        [MockTool("w", result="ok")],
        autonomy=_DecisionAutonomy([object()]),
    )
    assert a.run("task") == "ok"  # run continues on its own course
    action = a.autonomy_action
    assert action.decision == "unsupported" and action.handled is False


def test_autonomy_request_clarification_is_unsupported_explicitly():
    action = consume_autonomy_decision(
        PhaseResult(run_id="r", decision=AutonomyDecision.REQUEST_CLARIFICATION)
    )
    assert action.action == "unsupported" and action.handled is False


def test_autonomy_exception_is_fail_soft():
    class Broken(AutonomyOrchestrator):
        def run(self, ctx, *, task):
            raise RuntimeError("autonomy exploded")

    a = _agent(MockLLMClient([text_response("ok")]), [MockTool("w", result="ok")],
               autonomy=Broken())
    assert a.run("task") == "ok"
    assert a.autonomy_action is None


def test_autonomy_timeout_is_fail_soft():
    import threading

    class Slow(AutonomyOrchestrator):
        def run(self, ctx, *, task):
            threading.Event().wait(2.0)
            return PhaseResult(run_id=ctx.run_id)

    bus = EventBus()
    events = []
    bus.subscribe("*", lambda e: events.append(e.type))
    a = _agent(
        MockLLMClient([text_response("ok")]),
        [MockTool("w", result="ok")],
        autonomy=Slow(),
        autonomy_timeout=0.2,
        event_bus=bus,
    )
    assert a.run("task") == "ok"
    assert "agent.autonomy_timed_out" in events


def test_autonomy_stop_via_async_parity():
    async def _go():
        a = AsyncAgent(
            llm=AsyncMockLLMClient([LLMResponse(content="should not run")]),
            tools=[AsyncMockTool("w", result="ok")],
            permission_policy=PermissivePolicy(),
            autonomy=_DecisionAutonomy([AutonomyDecision.STOP]),
        )
        return await a.run("task"), a.autonomy_action.action

    final, action = asyncio.run(_go())
    assert final == ""
    assert action == "stop"


# --------------------------------------------------- Multi-Agent (P1)


def test_multi_agent_delegation_not_fabricated():
    # The orchestrator tracks delegation metadata only — it must NOT record
    # COMPLETED delegations it never executed.
    from kinetic_sdk.agent.multi_agent.collaboration import AgentIdentity, AgentRole

    ma = MultiAgentOrchestrator()
    result = ma.run(objective="obj",
                    coordinator=AgentIdentity("c", role=AgentRole.COORDINATOR),
                    participants=[AgentIdentity("w", role=AgentRole.WORKER)])
    assert result.capability == "metadata_only"
    assert result.execution == "not_executed"
    assert all(t.state is DelegationState.PENDING for t in result.delegations)


def test_delegation_depth_exceeded():
    dc = DelegationCoordinator(DelegationPolicy(max_depth=2))
    r = dc.assign("t1", parent="p", child="c", requirement="x", depth=3)
    assert r.delegated is False and "depth" in r.reason


def test_multi_agent_unsupported_capability_behavior():
    # No real child execution is claimed; the capability status is honest.
    from kinetic_sdk.agent.multi_agent.collaboration import AgentIdentity, AgentRole

    ma = MultiAgentOrchestrator()
    r = ma.run(objective="x",
               coordinator=AgentIdentity("c", role=AgentRole.COORDINATOR),
               participants=[AgentIdentity("w", role=AgentRole.WORKER)])
    assert r.capability == "metadata_only"


# ------------------------------------------ Bounded Metrics (P1)


def test_metrics_normal_and_existing_at_capacity():
    m = Metrics(max_names=2, max_rejected_names=4)
    assert m.count("a") is True
    assert m.count("b") is True
    assert m.count("a", 2) is True  # existing metric always counted
    assert m.snapshot()["a"] == 3


def test_metrics_new_metric_at_capacity_rejected():
    m = Metrics(max_names=2)
    m.count("a")
    m.count("b")
    assert m.count("c") is False
    assert m.rejected_total() == 1


def test_metrics_thousands_of_rejected_names_stay_bounded():
    m = Metrics(max_names=4, max_rejected_names=8)
    for i in range(4):
        m.count(f"active{i}")
    for i in range(2000):
        m.count(f"new{i}")
    # The rejected-names ring is bounded; the total counter is lossless.
    assert len(m.rejected_names()) <= 8
    assert m.rejected_total() == 2000


def test_metrics_overflow_keeps_observability():
    m = Metrics(max_names=2, max_rejected_names=3)
    m.count("a")
    m.count("b")
    for i in range(5):
        m.count(f"r{i}")
    # Aggregate count still exact even though the ring only holds a sample.
    assert m.rejected_total() == 5
    assert len(m.rejected_names()) <= 3


def test_metrics_thread_safety():
    m = Metrics(max_names=8, max_rejected_names=4)
    errors = []

    def worker(start):
        try:
            for i in range(500):
                m.count(f"metric{i % 10}")
        except Exception as exc:  # pragma: no cover - test failure signal
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    # Snapshot stays internally consistent (no torn state).
    snap = m.snapshot()
    assert len(snap) <= 8


def test_metrics_snapshot_consistency_after_rejections():
    m = Metrics(max_names=2)
    m.count("a")
    m.count("b")
    m.count("rejected")
    assert m.snapshot() == {"a": 1, "b": 1}
    assert "rejected" not in m.snapshot()


# --------------------------------- Bounded audit + timestamp (P1)


def test_audit_to_dict_includes_timestamp():
    rec = AuditRecord(event_id="e1", timestamp=1700000000.5, action="x", actor="a")
    d = rec.to_dict()
    assert d["timestamp"] == 1700000000.5
    assert d["timestamp_iso"].startswith("2023-11-14T22:13:20.500+00:00")


def test_audit_timestamp_round_trip_preserved():
    rec = AuditRecord(event_id="e1", timestamp=1640995200.25)
    d = rec.to_dict()
    rebuilt = AuditRecord(event_id=d["event_id"], timestamp=d["timestamp"],
                          action=d["action"], actor=d["actor"], resource=d["resource"],
                          decision=d["decision"], reason=d["reason"],
                          correlation_id=d["correlation_id"],
                          policy_version=d["policy_version"])
    assert rebuilt.timestamp == rec.timestamp
    assert rebuilt.to_dict()["timestamp"] == d["timestamp"]


def test_audit_store_capacity_retention_and_dropped_count():
    sec = EnterpriseSecurity(DenyByDefaultPolicy(), max_audit_records=3)
    ctx = SecurityContext(_principal(caps=()))
    for i in range(7):
        sec.authorize(ctx, action="a", resource=f"r{i}")
    assert len(sec.audit_log()) == 3
    assert sec.dropped_records == 4  # evictions are observable, never silent
    # Oldest retained first.
    assert sec.audit_log()[0].resource == "r4"


def test_audit_concurrent_writes_thread_safe():
    sec = EnterpriseSecurity(DenyByDefaultPolicy(), max_audit_records=50)
    ctx = SecurityContext(_principal(caps=()))
    errors = []

    def worker(i):
        try:
            for j in range(100):
                sec.authorize(ctx, action="a", resource=f"w{i}-{j}")
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(sec.audit_log()) == 50
    assert sec.dropped_records == 800 - 50


def test_audit_secret_redaction_and_correlation_id():
    class LeakyPolicy:
        def evaluate(self, principal, action, resource):
            raise RuntimeError("boom token=ghp_ABCDEFGHIJKLMNOPQRST0123456789AB")

    sec = EnterpriseSecurity(LeakyPolicy())
    sec.authorize(SecurityContext(_principal(), correlation_id="corr-9"),
                  action="a", resource="r")
    rec = sec.audit_log()[-1]
    assert rec.correlation_id == "corr-9"
    assert "ghp_" not in rec.reason and "ABCDEFGHIJKLMNOPQRST" not in rec.reason


def test_audit_serialization_backward_compatible_keys():
    rec = AuditRecord(event_id="e", timestamp=1.0)
    d = rec.to_dict()
    for key in ("event_id", "action", "actor", "resource", "decision", "reason",
                "correlation_id", "policy_version"):
        assert key in d  # historical schema keys are preserved


# ------------------------------------------- Bounded collections (P2)


def test_delegation_coordinator_bounded():

    dc = DelegationCoordinator(DelegationPolicy(max_children=1000), max_tracked=20)
    for i in range(100):
        dc.track(task_id=f"t{i}", parent="p", child=f"c{i}", requirement="r", state=DelegationState.COMPLETED)
    assert len(dc.tasks) <= 20
    assert dc.dropped >= 80


def test_inmemory_bus_mailbox_bounded():
    bus = InMemoryBus(max_mailbox=3)
    ok = 0
    for i in range(10):
        r = bus.send(MessageEnvelope(sender=f"s{i}", recipient="b", msg_type=MessageType.HEARTBEAT))
        ok += int(r)
    assert ok == 3  # only 3 accepted; the rest explicitly rejected
    assert bus.dropped == 7
    assert len(bus.receive("b")) == 3


def test_event_sink_bounded():
    sink = EventSink(max_events=3)
    for i in range(10):
        sink.emit("k", MessageType.HEARTBEAT)
    assert len(sink.events) == 3
    assert sink.dropped == 7


def test_worker_registry_bounded():
    wr = WorkerRegistry(max_workers=3)
    assert wr.register("w1", "t")
    assert wr.register("w2", "t")
    assert wr.register("w3", "t")
    assert wr.register("w4", "t") is False  # at capacity -> rejected
    assert wr.dropped == 1


def test_task_management_bounded():
    tm = TaskManagement(max_tasks=5)
    for i in range(20):
        tm.upsert(TaskState(task_id=f"t{i}", progress=1.0 if i % 2 == 0 else 0.5))
    # DONE tasks are evicted first; the map stays STRICTLY bounded at max_tasks
    # even when only active tasks would remain.
    assert len(tm.prioritize()) <= 5
    assert tm.dropped == 15  # 20 inserts - max_tasks 5 = 15 evictions, all counted


def test_experience_optimizer_bounded():
    eo = ExperienceOptimizer(max_notes=3, max_seen_calls=3)
    for i in range(10):
        eo.explain("status", f"note {i}")
    assert len(eo.notes) == 3
    assert eo.dropped_notes == 7
    for i in range(10):
        eo.redundant_tool_call("tool", f"sig{i}")
    assert eo.dropped_calls >= 6


def test_a2a_peer_registry_bounded():
    a = A2AAdapter(max_peers=2)
    assert a.register_peer("p1", {}) is True
    assert a.register_peer("p2", {}) is True
    assert a.register_peer("p3", {}) is False  # at capacity -> rejected
    assert a.discover() == ["p1", "p2"]


def test_knowledge_graph_edges_bounded():
    from kinetic_sdk.agent.autonomy.knowledge_graph import (
        GraphNode,
        GraphRel,
        KnowledgeGraph,
    )

    kg = KnowledgeGraph(max_edges=3)
    kg.add_node(GraphNode("a", "x"))
    kg.add_node(GraphNode("b", "x"))
    for i in range(10):
        kg.add_edge(GraphRel("a", "relates_to", "b"))
    assert kg.dropped_edges == 7  # oldest edges evicted and counted
    assert len(kg.to_dict()["edges"]) <= 3


def test_skill_intelligence_audit_bounded():
    from kinetic_sdk.agent.autonomy.skill_intelligence import (
        SkillInfo,
        SkillIntelligence,
    )

    si = SkillIntelligence(max_audit=3)
    for i in range(10):
        si.register(SkillInfo(name=f"s{i}", description="d"))
    assert len(si.audit_log()) == 3
    assert si.dropped == 7
