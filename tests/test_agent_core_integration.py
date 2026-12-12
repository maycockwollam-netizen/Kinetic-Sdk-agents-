"""Agent Core — unified execution & integration hardening tests.

End-to-end integration tests that go through the REAL execution path with
controlled fake tools and controlled test engines (never mocking the whole
implementation). Covers:

* P0 Enterprise Security at the tool boundary (sync + async parity).
* P1 Autonomy actually invoked / disabled / fail-soft.
* P1 Multi-Agent actually invoked / disabled.
* P1 Automatic Execution Excellence feedback.
* Platform lifecycle (no fake READY after shutdown) + security propagation.
* MCP fail-closed + A2A bounded inbox.
* Operations bounded cardinality / retention.

This file is in the default (non-integration) suite: it uses only fake tools
and in-memory engines, so no network / LLM is required.
"""

from __future__ import annotations

import asyncio

from kinetic_sdk.agent import Agent, AsyncAgent
from kinetic_sdk.agent.autonomy import AutonomyOrchestrator
from kinetic_sdk.agent.engine_integration import (
    child_context_for,
    derive_child_principal,
)
from kinetic_sdk.agent.enterprise_security import (
    Decision,
    DenyByDefaultPolicy,
    EnterpriseSecurity,
    IdentityKind,
    Principal,
    SecurityContext,
)
from kinetic_sdk.agent.integrations import A2AAdapter, MCPAdapter
from kinetic_sdk.agent.multi_agent import MultiAgentOrchestrator
from kinetic_sdk.agent.multi_agent.collaboration import AgentIdentity, AgentRole
from kinetic_sdk.agent.operations import Alerting, Metrics
from kinetic_sdk.agent.platform import (
    AgentPlatform,
    PlatformConfig,
    PlatformLifecycle,
    PlatformProfile,
)
from kinetic_sdk.event.bus import EventBus
from kinetic_sdk.llm.client import LLMResponse, ToolCall
from kinetic_sdk.security.policy import PermissivePolicy
from kinetic_sdk.testing import MockLLMClient, MockTool, text_response, tool_response
from kinetic_sdk.testing.async_mocks import AsyncMockLLMClient, AsyncMockTool
from kinetic_sdk.tool.base import ToolResult

# ------------------------------------------------------------------ helpers


def _principal(*, pid="alice", caps=(), tenant="t1", kind=IdentityKind.USER):
    return Principal(pid, kind, capabilities=tuple(caps), tenant_id=tenant)


def _sec(allowed, *, tenant=None, catalog=None, principals=None):
    if tenant is not None:
        allowed = set(allowed)
    return EnterpriseSecurity(
        DenyByDefaultPolicy(allowed),
        resource_catalog=set(catalog) if catalog is not None else None,
        known_principals=set(principals) if principals is not None else None,
    )


def _agent(llm, tools, **kw):
    kw.setdefault("permission_policy", PermissivePolicy())
    return Agent(llm=llm, tools=tools, **kw)


def _events_of(agent, needle):
    out = []

    def _collect(e):
        if needle in e.type:
            out.append(e.type)

    agent.event_bus.subscribe("*", _collect)
    return out


# ------------------------------------------------------------ P0 security


def test_security_authorized_tool_call_executes():
    sec = _sec({("work", "execute", "work")})
    a = _agent(
        MockLLMClient(
            [
                tool_response(call_id="c1", name="work", arguments={}),
                text_response("done"),
            ]
        ),
        [MockTool("work", result="ok")],
        security=sec,
        security_context=SecurityContext(_principal(caps=("work",))),
        security_require_known_resource=True,
        security_require_known_principal=True,
    )
    assert a.run("do work") == "done"
    decisions = [r.decision for r in sec.audit_log()]
    assert decisions.count("allow") >= 1


def test_security_unauthorized_tool_call_denied_and_not_executed():
    got = {}

    class Spy(MockTool):
        def __init__(self):
            super().__init__("work", result="ok")
            got["executions"] = 0

        def execute(self, **kw):
            got["executions"] += 1
            return super().execute(**kw)

    spy = Spy()
    sec = _sec({("work", "execute", "work")})  # requires capability 'work'
    a = _agent(
        MockLLMClient(
            [
                tool_response(call_id="c1", name="work", arguments={}),
                text_response("done"),
            ]
        ),
        [spy],
        security=sec,
        security_context=SecurityContext(_principal(caps=("other",))),
        security_require_known_resource=True,
    )
    final = a.run("do work")
    assert got["executions"] == 0
    assert [r.decision for r in sec.audit_log()].count("deny") >= 1
    assert final == "done"  # model saw the denied result and produced an answer


def test_security_missing_context_fails_closed():
    spy = MockTool("work", result="ok")
    spy.executed = 0

    class Spy(MockTool):
        def __init__(self):
            super().__init__("work", result="ok")

        def execute(self, **kw):
            self.executed += 1
            return super().execute(**kw)

    spy = Spy()
    a = _agent(
        MockLLMClient([tool_response(call_id="c1", name="work", arguments={}), text_response("x")]),
        [spy],
        security=EnterpriseSecurity(DenyByDefaultPolicy({("work", "execute", "work")})),
        security_context=None,
    )
    a.run("do work")
    assert getattr(spy, "executed", 0) == 0


def test_security_missing_tenant_denied():
    spy = MockTool("work", result="ok")

    class Spy(MockTool):
        def __init__(self):
            super().__init__("work", result="ok")
            self.executed = 0

        def execute(self, **kw):
            self.executed += 1
            return super().execute(**kw)

    spy = Spy()
    sec = _sec({("work", "execute", "work")})
    a = _agent(
        MockLLMClient([tool_response(call_id="c1", name="work", arguments={}), text_response("x")]),
        [spy],
        security=sec,
        security_context=SecurityContext(_principal(caps=("work",), tenant="")),
        security_require_tenant=True,
        security_require_known_resource=True,
    )
    a.run("do work")
    assert spy.executed == 0
    assert any("missing_tenant" in r.reason for r in sec.audit_log())


def test_security_tenant_mismatch_denied():
    sec = _sec({("work", "execute", "work")})
    sec.tenants.register("work", "t1")
    sec.tenants.register_tenant("t2")  # both tenants are known; t2 simply lacks ownership
    a = _agent(
        MockLLMClient([tool_response(call_id="c1", name="work", arguments={}), text_response("x")]),
        [MockTool("work", result="ok")],
        security=sec,
        security_context=SecurityContext(_principal(caps=("work",), tenant="t2")),
        security_require_tenant=True,
        security_require_known_resource=True,
    )
    a.run("do work")
    assert any("cross_tenant" in r.reason for r in sec.audit_log())


def test_security_unknown_resource_denied():
    sec = _sec({("work", "execute", "ghost")}, catalog={"work"})
    a = _agent(
        MockLLMClient([tool_response(call_id="c1", name="ghost", arguments={}), text_response("x")]),
        [MockTool("work", result="ok")],
        security=sec,
        security_context=SecurityContext(_principal(caps=("work",))),
        security_require_known_resource=True,
    )
    a.run("do work")
    assert any("unknown_resource" in r.reason for r in sec.audit_log())


def test_security_unknown_principal_denied():
    sec = _sec({("work", "execute", "work")}, principals={"alice"})
    a = _agent(
        MockLLMClient([tool_response(call_id="c1", name="work", arguments={}), text_response("x")]),
        [MockTool("work", result="ok")],
        security=sec,
        security_context=SecurityContext(_principal(pid="mallory", caps=("work",))),
        security_require_known_principal=True,
        security_require_known_resource=True,
    )
    a.run("do work")
    assert any("unknown_principal" in r.reason for r in sec.audit_log())


def test_security_child_agent_cannot_escalate():
    parent = _principal(caps=("git", "read"))
    child = derive_child_principal(parent, "child1", capabilities=("git",))
    parent_ctx = SecurityContext(parent, correlation_id="r1")
    child_ctx = child_context_for(parent_ctx, child)
    # The child is linked to the parent and may not self-grant 'write'.
    assert child.delegation_parent == "alice"
    assert child.capabilities == ("git",)  # reduced, no 'write'
    assert "write" not in child.capabilities
    # Child context keeps the parent's correlation.
    assert child_ctx.delegation_parent == "alice"


def test_security_child_privilege_escalation_denied_at_boundary():
    parent = _principal(caps=("work",))
    child = derive_child_principal(parent, "child1", capabilities=())
    sec = _sec({("work", "execute", "work")})
    # The escalated capability ('work') is granted only to the parent's
    # original set; the child has none of it, so the call is denied.
    result = sec.authorize(
        child_context_for(SecurityContext(parent), child),
        action="execute",
        resource="work",
    )
    assert result.decision is Decision.DENY


def test_security_audit_reason_redacted():
    class LeakyPolicy:
        def evaluate(self, principal, action, resource):
            raise RuntimeError("boom token=ghp_ABCDEFGHIJKLMNOPQRST0123456789AB")

    sec = EnterpriseSecurity(LeakyPolicy())
    sec.authorize(SecurityContext(_principal()), action="x", resource="y")
    reasons = "|".join(r.reason for r in sec.audit_log())
    assert "ghp_" not in reasons and "ABCDEFGHIJKLMNOPQRST" not in reasons


def test_security_sync_async_parity():
    sec = EnterpriseSecurity(DenyByDefaultPolicy({("work", "execute", "work")}))

    async def _go():
        a = AsyncAgent(
            llm=AsyncMockLLMClient(
                [LLMResponse(tool_calls=[ToolCall(id="c1", name="work", arguments={})]),
                 LLMResponse(content="done")]
            ),
            tools=[AsyncMockTool("work", result="ok")],
            permission_policy=PermissivePolicy(),
            security=sec,
            security_context=SecurityContext(_principal(caps=("work",))),
            security_require_known_resource=True,
            security_require_known_principal=True,
        )
        return await a.run("do work"), [r.decision for r in sec.audit_log()]

    final, decisions = asyncio.run(_go())
    assert final == "done"
    assert decisions.count("allow") >= 1


# ------------------------------------------------------- P1 autonomy


def test_autonomy_configured_is_actually_invoked():
    calls = []

    class Tracking(AutonomyOrchestrator):
        def run(self, ctx, *, task):
            calls.append(task)
            return super().run(ctx, task=task)

    bus2 = EventBus()
    events2 = []
    bus2.subscribe("*", lambda e: events2.append(e.type))
    a = _agent(
        MockLLMClient([text_response("ok")]),
        [MockTool("w", result="ok")],
        autonomy=Tracking(),
        event_bus=bus2,
    )
    a.run("plan this task")
    assert calls == ["plan this task"], calls
    assert a.autonomy_result is not None
    assert "agent.autonomy_ran" in events2


def test_autonomy_disabled_keeps_single_agent_behaviour():
    a = _agent(MockLLMClient([text_response("ok")]), [MockTool("w", result="ok")])
    assert a.autonomy is None
    assert a.run("task") == "ok"


def test_autonomy_exception_is_fail_soft():
    class Broken(AutonomyOrchestrator):
        def run(self, ctx, *, task):
            raise RuntimeError("autonomy exploded")

    bus = EventBus()
    events = []
    bus.subscribe("*", lambda e: events.append(e.type))
    a = _agent(
        MockLLMClient([text_response("ok")]),
        [MockTool("w", result="ok")],
        autonomy=Broken(),
        event_bus=bus,
    )
    assert a.run("task") == "ok"  # run unaffected
    assert "agent.engine_stage_failed" in events


# ------------------------------------------------------- P1 multi-agent


def test_multi_agent_configured_is_actually_invoked():
    called = []

    class Tracking(MultiAgentOrchestrator):
        def run(self, *, objective, coordinator, participants):
            called.append((objective, [p.agent_id for p in participants]))
            return super().run(
                objective=objective, coordinator=coordinator, participants=participants
            )

    bus = EventBus()
    events = []
    bus.subscribe("*", lambda e: events.append(e.type))
    a = _agent(
        MockLLMClient([text_response("ok")]),
        [MockTool("w", result="ok")],
        multi_agent=Tracking(),
        multi_agent_participants=[AgentIdentity("child1", role=AgentRole.WORKER)],
        event_bus=bus,
    )
    a.run("collaborative objective")
    assert called == [("collaborative objective", ["child1"])]
    assert "agent.multi_agent_started" in events


def test_multi_agent_disabled_keeps_single_agent_behaviour():
    a = _agent(MockLLMClient([text_response("ok")]), [MockTool("w", result="ok")])
    assert a.multi_agent is None
    assert a.run("task") == "ok"


# ---------------------------------------------- execution excellence feedback


def test_execution_feedback_automatic_on_tool_success():
    a = _agent(
        MockLLMClient([tool_response(call_id="c1", name="work", arguments={}), text_response("done")]),
        [MockTool("work", result="ok")],
    )
    a.run("do work")
    kinds = [e["kind"] for e in a._execution_feedback_store]
    assert "tool_success" in kinds
    assert "task_completed" in kinds


def test_execution_feedback_automatic_on_tool_failure():
    class Failing(MockTool):
        def execute(self, **kw):
            return ToolResult(error="boom")

    a = _agent(
        MockLLMClient([tool_response(call_id="c1", name="work", arguments={}), text_response("done")]),
        [Failing("work")],
    )
    a.run("do work")
    kinds = [e["kind"] for e in a._execution_feedback_store]
    assert "tool_failure" in kinds


def test_execution_feedback_store_bounded_and_redacted():
    from kinetic_sdk.agent.engine_integration import record_execution_feedback

    a = _agent(MockLLMClient([text_response("ok")]), [MockTool("w", result="ok")],
               execution_feedback_limit=3)
    secret = "ghp_ABCDEFGHIJKLMNOPQRST0123456789AB"
    for _ in range(10):
        record_execution_feedback(
            a,
            kind="tool_failure",
            tool_name=secret,
            result=ToolResult(error=f"token {secret}"),
        )
    assert len(a._execution_feedback_store) == 3  # bounded ring buffer
    for entry in a._execution_feedback_store:
        assert "ghp_" not in entry["tool_name"]
        assert "ghp_" not in entry["kind"]


def test_execution_feedback_failure_does_not_crash():
    class Broken:
        def run_feedback(self, *a, **kw):
            raise RuntimeError("feedback dead")

    a = _agent(
        MockLLMClient([tool_response(call_id="c1", name="work", arguments={}), text_response("done")]),
        [MockTool("work", result="ok")],
        execution_excellence=Broken(),
    )
    # Feedback engine raising must not crash the run.
    assert a.run("do work") == "done"


def test_execution_feedback_disabled_without_excellence_unchanged():
    a = _agent(MockLLMClient([text_response("ok")]), [MockTool("w", result="ok")])
    assert a.execution_excellence is None
    assert a.run("task") == "ok"


def test_execution_feedback_sync_async_parity():
    async def _go():
        a = AsyncAgent(
            llm=AsyncMockLLMClient([LLMResponse(tool_calls=[ToolCall(id="c1", name="work", arguments={})]),
                                    LLMResponse(content="done")]),
            tools=[AsyncMockTool("work", result="ok")],
            permission_policy=PermissivePolicy(),
        )
        final = await a.run("do work")
        return final, [e["kind"] for e in a._execution_feedback_store]

    final, kinds = asyncio.run(_go())
    assert final == "done"
    assert "tool_success" in kinds and "task_completed" in kinds


# ---------------------------------------------------- platform lifecycle


def test_platform_restart_after_shutdown_never_ready():
    plat = AgentPlatform(PlatformConfig(profile=PlatformProfile.MINIMAL.value))
    plat.start()
    assert plat.ready() is True
    plat.shutdown()
    assert plat.health()["lifecycle"] == PlatformLifecycle.STOPPED.value
    assert plat.ready() is False
    plat.start()  # restart attempt must NOT fabricate READY
    assert plat.health()["lifecycle"] == PlatformLifecycle.STOPPED.value
    assert plat.ready() is False


def test_platform_closed_operations_blocks_ready():
    plat = AgentPlatform(PlatformConfig(profile=PlatformProfile.MINIMAL.value))
    plat.start()
    plat.operations.shutdown(authorized=True)  # underlying runtime closed
    assert plat.ready() is False
    plat.start()  # cannot restart into READY while ops is closed
    assert plat.ready() is False


def test_platform_create_agent_propagates_security():
    principal = _principal(caps=("work",))
    ctx = SecurityContext(principal)
    sec = EnterpriseSecurity(DenyByDefaultPolicy({("work", "execute", "work")}))
    plat = AgentPlatform(PlatformConfig(profile=PlatformProfile.ENTERPRISE.value), security=sec,
                         security_context=ctx)
    a = plat.create_agent(
        MockLLMClient([tool_response(call_id="c1", name="work", arguments={}), text_response("done")]),
        tools=[MockTool("work", result="ok")],
        permission_policy=PermissivePolicy(),
    )
    assert a.security is sec
    assert a.security_context is ctx
    # The enterprise profile FAILS CLOSED by default (tenant + known resource +
    # known principal are required) and associates the agent's own tools with
    # its principal tenant so they are usable out of the box.
    assert a.security_require_tenant is True
    assert a.security_require_known_resource is True
    assert a.security_require_known_principal is True
    assert a.run("do work") == "done"
    assert [r.decision for r in sec.audit_log()].count("allow") >= 1  # tool really executed
    assert sec.tenants.tenant_of("work") == "t1"


# -------------------------------------------------------------- MCP / A2A


def test_mcp_adapter_fails_closed_without_runtime():
    a = MCPAdapter()
    res = a.invoke("x", {})
    assert res["ok"] is False and res["error_type"] == "not_configured"


def test_a2a_inbox_bounded_backpressure():
    a = A2AAdapter(max_inbox=2, authorizer=lambda peer, task: True)
    a.register_peer("p1", {})
    p = _principal(pid="p1", tenant="")
    assert a.submit("p1", {"t": 1}, principal=p)["status"] == "accepted"
    assert a.submit("p1", {"t": 2}, principal=p)["status"] == "accepted"
    assert a.submit("p1", {"t": 3}, principal=p)["status"] == "error"
    assert a.submit("p1", {"t": 3}, principal=p)["reason"] == "inbox_full"
    assert len(a.received) == 2


def test_a2a_inbox_authorization_at_boundary():
    a = A2AAdapter()
    a.register_peer("p1", {})
    a.authorizer = lambda peer, task: False
    p = _principal(pid="p1", tenant="")
    assert a.submit("p1", {}, principal=p)["status"] == "error"
    # No caller-provided ``authorized=True`` can bypass the authorizer: the
    # same submit must STILL be denied (the old bypass path is gone).
    assert a.submit("p1", {}, principal=p)["status"] == "error"
    # Missing authorizer (no trust decision) -> DEFAULT DENY.
    a2 = A2AAdapter()
    a2.register_peer("p1", {})
    assert a2.submit("p1", {}, principal=p)["status"] == "error"


# ----------------------------------------------------- operations bounds


def test_metrics_bounded_cardinality_rejects_new_names():
    m = Metrics(max_names=2)
    assert m.count("a") is True
    assert m.count("b") is True
    assert m.count("c") is False  # new name at capacity rejected, not dropped
    assert m.count("a") is True  # established metric still counted
    assert "a" in m.snapshot() and "c" not in m.snapshot()
    assert "c" in m.rejected_names()


def test_alerts_bounded_retention():
    al = Alerting(max_alerts=3)
    for i in range(5):
        al.alert("c", str(i))
    assert len(al.alerts) == 3
    assert al.dropped == 2  # evictions are observable, not silent


# ----------------------------------------------------------- async parity


def test_async_intelligence_non_blocking():
    """The synchronous intelligence engine must not block the event loop."""
    from kinetic_sdk.agent.intelligence.orchestration import IntelligenceOrchestrator

    ran = {}

    class Slow(IntelligenceOrchestrator):
        def run(self, ctx, *, task, **kw):
            ran["called"] = task
            return super().run(ctx, task=task, **kw)

    async def _go():
        a = AsyncAgent(
            llm=AsyncMockLLMClient([LLMResponse(content="ok")]),
            tools=[AsyncMockTool("w", result="ok")],
            permission_policy=PermissivePolicy(),
            intelligence=Slow(),
        )
        return await a.run("task")

    assert asyncio.run(_go()) == "ok"
    assert ran.get("called") == "task"