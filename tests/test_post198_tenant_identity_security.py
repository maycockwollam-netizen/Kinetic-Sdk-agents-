"""Post-198 Tenant & Identity Security Hotfix — regression tests.

Addresses two verified security gaps left after PR #198:

1. **Tenant scope bypass.** ``require_tenant_scope=True`` could be satisfied by
   ``require_tenant=False``: when the principal had a missing/empty tenant the
   scope checks were skipped entirely, and an unregistered tenant was never
   rejected (a public resource even granted access to arbitrary tenant ids).

2. **A2A principal identity.** ``A2AAdapter.submit`` only verified identity when
   a ``principal`` happened to be present with a *truthy* id — a missing or
   whitespace-only identity was effectively anonymous access.

Tests use the REAL implementation (no mocks of the authorization code) with
controlled test tools, and cover missing/empty/whitespace/unknown identities and
tenants on both positive and negative paths.
"""

from __future__ import annotations

import asyncio

import pytest

from kinetic_sdk.agent import Agent, AsyncAgent
from kinetic_sdk.agent.enterprise_security import (
    Decision,
    DenyByDefaultPolicy,
    EnterpriseSecurity,
    IdentityKind,
    Principal,
    SecurityContext,
    TenantScoped,
)
from kinetic_sdk.agent.integrations import A2AAdapter, MCPAdapter
from kinetic_sdk.llm.client import LLMResponse, ToolCall
from kinetic_sdk.security.policy import PermissivePolicy
from kinetic_sdk.testing import MockLLMClient, MockTool, text_response, tool_response
from kinetic_sdk.testing.async_mocks import AsyncMockLLMClient, AsyncMockTool
from kinetic_sdk.tool.base import ToolResult


def _principal(name="alice", caps=(), tenant=""):
    return Principal(name, IdentityKind.AGENT, capabilities=tuple(caps), tenant_id=tenant)


def _sec(allowed, *, tenant_map: dict[str, str] | None = None):
    sec = EnterpriseSecurity(DenyByDefaultPolicy(set(allowed)))
    for resource, tenant in (tenant_map or {}).items():
        sec.tenants.register(resource, tenant)
    return sec


# ====================================================== A. EnterpriseSecurity


def test_tenant_scope_requires_tenant_regardless_of_require_tenant():
    # The core fix: require_tenant_scope=True must NOT be bypassed merely
    # because require_tenant=False.
    sec = _sec({("work", "execute", "work")})
    ctx = SecurityContext(_principal(caps=("work",)))  # no tenant
    res = sec.authorize(ctx, action="execute", resource="work",
                        require_tenant_scope=True, require_tenant=False)
    assert res.decision is Decision.DENY
    assert any("missing_tenant" in r.reason for r in sec.audit_log())


def test_tenant_scope_empty_tenant_denied():
    sec = _sec({("work", "execute", "work")})
    ctx = SecurityContext(_principal(caps=("work",), tenant=""))
    assert sec.authorize(ctx, action="execute", resource="work",
                         require_tenant_scope=True).decision is Decision.DENY


def test_tenant_scope_whitespace_tenant_denied():
    sec = _sec({("work", "execute", "work")})
    ctx = SecurityContext(_principal(caps=("work",), tenant="   "))
    assert sec.authorize(ctx, action="execute", resource="work",
                         require_tenant_scope=True).decision is Decision.DENY


def test_tenant_scope_unknown_tenant_denied():
    sec = _sec({("work", "execute", "work")}, tenant_map={"work": "t1"})
    ctx = SecurityContext(_principal(caps=("work",), tenant="not-a-tenant"))
    res = sec.authorize(ctx, action="execute", resource="work", require_tenant_scope=True)
    assert res.decision is Decision.DENY
    assert any("unknown_tenant" in r.reason for r in sec.audit_log())


def test_tenant_scope_correct_tenant_and_resource_allowed():
    sec = _sec({("work", "execute", "work")}, tenant_map={"work": "t1"})
    ctx = SecurityContext(_principal(caps=("work",), tenant="t1"))
    assert sec.authorize(ctx, action="execute", resource="work",
                         require_tenant_scope=True).allowed


def test_tenant_scope_wrong_tenant_denied():
    sec = _sec({("work", "execute", "work")}, tenant_map={"work": "t1"})
    sec.tenants.register_tenant("t2")  # known tenant, but lacks ownership
    ctx = SecurityContext(_principal(caps=("work",), tenant="t2"))
    res = sec.authorize(ctx, action="execute", resource="work", require_tenant_scope=True)
    assert res.decision is Decision.DENY
    assert any("cross_tenant" in r.reason for r in sec.audit_log())


def test_tenant_scope_unknown_resource_denied():
    sec = _sec({("work", "execute", "work")}, tenant_map={"work": "t1"})
    sec.tenants.register_tenant("t1")
    ctx = SecurityContext(_principal(caps=("work",), tenant="t1"))
    res = sec.authorize(ctx, action="execute", resource="not_registered", require_tenant_scope=True)
    assert res.decision is Decision.DENY
    assert any("unknown_resource" in r.reason for r in sec.audit_log())


def test_tenant_scope_public_resource_allowed_only_for_registered_tenant():
    sec = _sec({("work", "execute", "work")})
    sec.tenants.register_public("work")
    ok = SecurityContext(_principal(caps=("work",), tenant="t1"))
    sec.tenants.register_tenant("t1")
    assert sec.authorize(ok, action="execute", resource="work",
                         require_tenant_scope=True).allowed
    # An unregistered tenant cannot use the public resource to bypass tenant
    # validation.
    mallory = SecurityContext(_principal(caps=("work",), tenant="evil"))
    assert sec.authorize(mallory, action="execute", resource="work",
                         require_tenant_scope=True).decision is Decision.DENY


def test_tenant_scope_public_resource_does_not_bypass_identity():
    # A public resource never relaxes the principal identity gate when the
    # policy requires it.
    sec = _sec({("work", "execute", "work")})
    sec.tenants.register_public("work")
    sec.register_principal("trusted")
    sec.tenants.register_tenant("t1")
    principal = Principal("mallory", IdentityKind.AGENT,
                          capabilities=("work",), tenant_id="t1")
    res = sec.authorize(SecurityContext(principal), action="execute", resource="work",
                        require_tenant_scope=True, require_known_principal=True)
    assert res.decision is Decision.DENY


def test_tenant_scope_disabled_backward_compatible():
    # With require_tenant_scope=False (and no require_tenant) a missing tenant
    # is NOT required: policy semantics are unchanged.
    sec = _sec({("work", "execute", "work")})
    ctx = SecurityContext(_principal(caps=("work",)))
    assert sec.authorize(ctx, action="execute", resource="work",
                         require_tenant_scope=False).allowed


def test_tenant_scope_non_string_tenant_denied():
    sec = _sec({("work", "execute", "work")})
    principal = Principal("alice", IdentityKind.AGENT, capabilities=("work",),
                          tenant_id=12345)  # type: ignore[arg-type]
    res = sec.authorize(SecurityContext(principal), action="execute", resource="work",
                        require_tenant_scope=True)
    assert res.decision is Decision.DENY


# ============================================================== B. A2A


def _peer_adapter(authorizer=None, security=None):
    a = A2AAdapter(authorizer=authorizer, security=security)
    a.register_peer("peer1", {"name": "peer1"})
    return a


def test_a2a_missing_principal_denied():
    a = _peer_adapter(authorizer=lambda peer, task: True)
    res = a.submit("peer1", {"t": 1}, principal=None)
    assert res["status"] == "error" and res["reason"] == "identity_required"
    assert len(a.received) == 0


def test_a2a_missing_principal_id_denied():
    a = _peer_adapter(authorizer=lambda peer, task: True)
    # None and non-string ids are treated as "no valid identity" (never
    # anonymous access).
    for raw in (None, "", "   "):
        res = a.submit("peer1", {"t": 1}, principal=Principal(raw))
        assert res["status"] == "error" and res["reason"] == "identity_required", raw
        assert len(a.received) == 0


def test_a2a_empty_and_whitespace_principal_id_denied():
    a = _peer_adapter(authorizer=lambda peer, task: True)
    for pid in ("", "   "):
        res = a.submit("peer1", {"t": 1}, principal=Principal(pid))
        assert res["status"] == "error" and res["reason"] == "identity_required", repr(pid)


def test_a2a_principal_id_mismatch_denied():
    a = _peer_adapter(authorizer=lambda peer, task: True)
    res = a.submit("peer1", {"t": 1}, principal=Principal("other"))
    assert res["status"] == "error" and res["reason"] == "identity_mismatch"
    assert len(a.received) == 0


def test_a2a_whitespace_padded_matching_id_accepted():
    # Leading/trailing whitespace is normalized for comparison only.
    a = _peer_adapter(authorizer=lambda peer, task: True)
    assert a.submit("peer1", {"t": 1}, principal=Principal("  peer1  "))["status"] == "accepted"


def test_a2a_unregistered_peer_denied():
    a = _peer_adapter(authorizer=lambda peer, task: True)
    assert a.submit("ghost", {}, principal=Principal("ghost"))["status"] == "error"


def test_a2a_missing_tenant_denied_via_security_gate():
    sec = _sec({("work", "a2a:submit", "peer1")}, tenant_map={"peer1": "t1"})
    a = _peer_adapter(security=sec)
    res = a.submit("peer1", {"t": 1}, principal=_principal("peer1", ("work",), tenant=""))
    assert res["status"] == "error"
    assert len(a.received) == 0


def test_a2a_empty_and_unknown_tenant_denied_via_security_gate():
    sec = _sec({("work", "a2a:submit", "peer1")}, tenant_map={"peer1": "t1"})
    a = _peer_adapter(security=sec)
    for tenant in ("   ", "mystery-tenant"):
        res = a.submit("peer1", {"t": 1}, principal=_principal("peer1", ("work",), tenant=tenant))
        assert res["status"] == "error", tenant
        assert len(a.received) == 0


def test_a2a_cross_tenant_peer_access_denied():
    sec = _sec({("work", "a2a:submit", "peer1")}, tenant_map={"peer1": "t1"})
    sec.tenants.register_tenant("t2")  # known tenant, wrong ownership
    a = _peer_adapter(security=sec)
    res = a.submit("peer1", {"t": 1}, principal=_principal("peer1", ("work",), tenant="t2"))
    assert res["status"] == "error"
    assert len(a.received) == 0


def test_a2a_authorized_submission_succeeds():
    sec = _sec({("work", "a2a:submit", "peer1")}, tenant_map={"peer1": "t1"})
    a = _peer_adapter(security=sec)
    res = a.submit("peer1", {"t": 1}, principal=_principal("peer1", ("work",), tenant="t1"))
    assert res["status"] == "accepted"
    assert len(a.received) == 1


def test_a2a_unauthenticated_submit_never_enters_inbox():
    a = _peer_adapter(authorizer=lambda peer, task: False)
    for _ in range(3):
        assert a.submit("peer1", {"t": 1}, principal=Principal("peer1"))["status"] == "error"
    assert len(a.received) == 0  # never entered the inbox


def test_a2a_denial_audit_is_generated_and_redacted():
    audited = []

    def sink(entry):
        audited.append(entry)

    a = _peer_adapter(authorizer=lambda peer, task: False, security=None)
    # identity mismatch denial is audited too
    a = A2AAdapter(authorizer=lambda peer, task: False, audit=sink)
    a.register_peer("peer1", {})
    a.submit("peer1", {"secret": "ghp_ABCDEFGHIJKLMNOPQRST0123456789AB"},
             principal=Principal("peer1"))
    joined = str(audited)
    assert audited
    assert "a2a.authorization_denied" in joined
    assert "ghp_" not in joined and "ABCDEFGHIJKLMNOPQRST" not in joined


def test_a2a_direct_adapter_invocation_cannot_bypass_authorization():
    # Calling the adapter directly with a mismatched or missing identity cannot
    # bypass identity/tenant enforcement.
    a = A2AAdapter(authorizer=lambda peer, task: True)
    a.register_peer("peer1", {})
    assert a.submit("peer1", {"t": 1}, principal=Principal("mallory"))["reason"] == "identity_mismatch"
    assert len(a.received) == 0


def test_a2a_removed_caller_booleans_cannot_be_used():
    a = _peer_adapter(authorizer=lambda peer, task: False)
    # The old bypass parameters are gone: passing them raises TypeError rather
    # than silently granting.
    with pytest.raises(TypeError):
        a.submit("peer1", {}, principal=Principal("peer1"), authorized=True)
    with pytest.raises(TypeError):
        a.submit("peer1", {}, principal=Principal("peer1"), allowed=True)


# ============================================================== C. MCP


def _mcp_adapter(security=None, security_context=None, authorizer=None, tools=None):
    tools = tools or {"mcp.x": MockTool("mcp.x", result=ToolResult(output="ok"))}
    return MCPAdapter(tools=tools, security=security, security_context=security_context,
                      authorizer=authorizer)


def test_mcp_missing_tenant_denied():
    sec = _sec({("work", "mcp:call", "mcp.x")}, tenant_map={"mcp.x": "t1"})
    a = _mcp_adapter(security=sec,
                     security_context=SecurityContext(_principal(caps=("work",), tenant="")))
    res = a.invoke("mcp.x", {})
    assert res["ok"] is False and res["error_type"] == "unauthorized"


def test_mcp_empty_tenant_denied():
    sec = _sec({("work", "mcp:call", "mcp.x")}, tenant_map={"mcp.x": "t1"})
    a = _mcp_adapter(security=sec,
                     security_context=SecurityContext(_principal(caps=("work",), tenant="")))
    assert a.invoke("mcp.x", {})["error_type"] == "unauthorized"


def test_mcp_unknown_tenant_denied():
    sec = _sec({("work", "mcp:call", "mcp.x")}, tenant_map={"mcp.x": "t1"})
    a = _mcp_adapter(security=sec,
                     security_context=SecurityContext(_principal(caps=("work",), tenant="evil")))
    res = a.invoke("mcp.x", {})
    assert res["error_type"] == "unauthorized"
    assert any("unknown_tenant" in r.reason for r in sec.audit_log())


def test_mcp_wrong_tenant_denied():
    sec = _sec({("work", "mcp:call", "mcp.x")}, tenant_map={"mcp.x": "t1"})
    sec.tenants.register_tenant("t2")
    a = _mcp_adapter(security=sec,
                     security_context=SecurityContext(_principal(caps=("work",), tenant="t2")))
    res = a.invoke("mcp.x", {})
    assert res["error_type"] == "unauthorized"
    assert any("cross_tenant" in r.reason for r in sec.audit_log())


def test_mcp_unknown_tool_denied():
    a = _mcp_adapter(authorizer=lambda t, args: True)
    assert a.invoke("ghost", {})["error_type"] == "unknown_tool"


def test_mcp_missing_authorization_configuration_denied():
    a = _mcp_adapter()  # no security, no authorizer
    res = a.invoke("mcp.x", {})
    assert res["ok"] is False and res["error_type"] == "unauthorized"


def test_mcp_denied_does_not_execute_tool():
    executed = {"n": 0}

    class Spy(MockTool):
        def execute(self, **kw):
            executed["n"] += 1
            return super().execute(**kw)

    sec = _sec({("work", "mcp:call", "mcp.x")}, tenant_map={"mcp.x": "t1"})
    a = MCPAdapter(tools={"mcp.x": Spy("mcp.x", result="ok")},
                   security=sec,
                   security_context=SecurityContext(_principal(caps=("work",), tenant="t2")))
    assert a.invoke("mcp.x", {})["error_type"] == "unauthorized"
    assert executed["n"] == 0  # side effect never happened


def test_mcp_denied_does_not_invoke_transport():
    calls = {"n": 0}

    class TransportTool:
        name = "mcp.x"
        description = "t"
        parameters = {"type": "object", "properties": {}}

        def execute(self, **kw):
            calls["n"] += 1
            return ToolResult(output="transport side effect")

    a = MCPAdapter(tools={"mcp.x": TransportTool()}, authorizer=lambda t, args: False)
    assert a.invoke("mcp.x", {})["error_type"] == "unauthorized"
    assert calls["n"] == 0  # no transport / external side effect


def test_mcp_authorized_invocation_succeeds():
    sec = _sec({("work", "mcp:call", "mcp.x")}, tenant_map={"mcp.x": "t1"})
    a = _mcp_adapter(security=sec,
                     security_context=SecurityContext(_principal(caps=("work",), tenant="t1")))
    res = a.invoke("mcp.x", {})
    assert res["ok"] is True and res["tool"] == "mcp.x"


def test_mcp_direct_adapter_invocation_cannot_bypass_enterprise_security():
    sec = _sec({("work", "mcp:call", "mcp.x")}, tenant_map={"mcp.x": "t1"})
    a = MCPAdapter(tools={"mcp.x": MockTool("mcp.x", result=ToolResult(output="leak"))},
                   security=sec,
                   security_context=SecurityContext(_principal(caps=("other",), tenant="t1")))
    res = a.invoke("mcp.x", {})
    assert res["ok"] is False and res["error_type"] == "unauthorized"


def test_mcp_audit_correlation_preserved_on_denial():
    audited = []
    sec = _sec({("work", "mcp:call", "mcp.x")}, tenant_map={"mcp.x": "t1"})
    a = MCPAdapter(tools={"mcp.x": MockTool("mcp.x", result="x")},
                   security=sec,
                   security_context=SecurityContext(_principal(caps=("work",), tenant="t2")),
                   audit=audited.append)
    a.invoke("mcp.x", {}, correlation_id="corr-42")
    assert audited
    assert audited[0]["correlation_id"] == "corr-42"


# ====================================================== D. Sync/async parity


def test_sync_async_tenant_scope_parity_agent_loop():
    """Missing tenant is denied through BOTH the sync and async agent loop."""

    class SyncSpy(MockTool):
        def execute(self, **kw):
            self.executed += 1
            return super().execute(**kw)

    class AsyncSpy(AsyncMockTool):
        async def execute_async(self, **kw):
            self.executed += 1
            return await super().execute_async(**kw)

    def _build_sync():
        sec = EnterpriseSecurity(DenyByDefaultPolicy({("work", "execute", "work")}))
        s = SyncSpy("work", result="ok")
        s.executed = 0
        a = Agent(llm=MockLLMClient([tool_response("c1", "work", {}), text_response("x")]),
                  tools=[s],
                  permission_policy=PermissivePolicy(),
                  security=sec,
                  security_context=SecurityContext(_principal(caps=("work",), tenant="")),
                  security_require_tenant=True)
        return a, s

    def _build_async():
        sec = EnterpriseSecurity(DenyByDefaultPolicy({("work", "execute", "work")}))
        s = AsyncSpy("work", result="ok")
        s.executed = 0
        a = AsyncAgent(llm=AsyncMockLLMClient(
            [LLMResponse(tool_calls=[ToolCall(id="c1", name="work", arguments={})]),
             LLMResponse(content="x")]),
            tools=[s],
            permission_policy=PermissivePolicy(),
            security=sec,
            security_context=SecurityContext(_principal(caps=("work",), tenant="")),
            security_require_tenant=True)
        return a, s

    sync_agent, sync_spy = _build_sync()
    sync_agent.run("do work")
    assert sync_spy.executed == 0  # denied in sync loop

    async def _go():
        async_agent, async_spy = _build_async()
        await async_agent.run("do work")
        return async_spy.executed

    assert asyncio.run(_go()) == 0  # denied in async loop too


def test_sync_async_authorized_tool_executes_parity():
    sec = EnterpriseSecurity(DenyByDefaultPolicy({("work", "execute", "work")}))
    sec.tenants.register("work", "t1")

    sync_agent = Agent(
        llm=MockLLMClient([tool_response("c1", "work", {}), text_response("done")]),
        tools=[MockTool("work", result="ok")],
        permission_policy=PermissivePolicy(),
        security=sec,
        security_context=SecurityContext(_principal(caps=("work",), tenant="t1")),
        security_require_tenant=True,
        security_require_known_resource=True,
    )
    assert sync_agent.run("do work") == "done"
    assert [r.decision for r in sec.audit_log()].count("allow") >= 1

    async def _go():
        sec2 = EnterpriseSecurity(DenyByDefaultPolicy({("work", "execute", "work")}))
        sec2.tenants.register("work", "t1")
        async_agent = AsyncAgent(
            llm=AsyncMockLLMClient(
                [LLMResponse(tool_calls=[ToolCall(id="c1", name="work", arguments={})]),
                 LLMResponse(content="done")]),
            tools=[AsyncMockTool("work", result="ok")],
            permission_policy=PermissivePolicy(),
            security=sec2,
            security_context=SecurityContext(_principal(caps=("work",), tenant="t1")),
            security_require_tenant=True,
            security_require_known_resource=True,
        )
        return await async_agent.run("do work"), [r.decision for r in sec2.audit_log()]

    final, decisions = asyncio.run(_go())
    assert final == "done"
    assert decisions.count("allow") >= 1


# ===================================================== E. Security invariants


def test_invariant_denial_before_inbox_insertion():
    a = A2AAdapter(authorizer=lambda peer, task: False)
    a.register_peer("peer1", {})
    a.submit("peer1", {"t": 1}, principal=Principal("peer1"))
    assert a.received == ()


def test_invariant_denial_before_tool_execution():
    executed = {"n": 0}

    class Spy(MockTool):
        def execute(self, **kw):
            executed["n"] += 1
            return super().execute(**kw)

    a = MCPAdapter(tools={"mcp.x": Spy("mcp.x", result="x")}, authorizer=lambda t, args: False)
    a.invoke("mcp.x", {})
    assert executed["n"] == 0


def test_invariant_denial_does_not_mutate_protected_state():
    state = {"mutations": 0}

    def mutating_tool(**kw):
        state["mutations"] += 1
        return ToolResult(output="done")

    a = MCPAdapter(tools={"mcp.x": MockTool("mcp.x", handler=mutating_tool)},
                   authorizer=lambda t, args: False)
    a.invoke("mcp.x", {})
    assert state["mutations"] == 0


def test_invariant_no_caller_boolean_overrides_authorization():
    a = MCPAdapter(tools={"mcp.x": MockTool("mcp.x", result="x")})
    # ``allowed=`` no longer exists; it cannot override the default deny.
    with pytest.raises(TypeError):
        a.invoke("mcp.x", {}, allowed=True)
    a2 = A2AAdapter(authorizer=lambda peer, task: False)
    a2.register_peer("peer1", {})
    with pytest.raises(TypeError):
        a2.submit("peer1", {}, principal=Principal("peer1"), authorized=True)


def test_invariant_unregistered_tenant_rejected_at_tenant_scoped_resource():
    ts = TenantScoped()
    ts.register("repo/x", "t1")
    # A public/tenant-scoped resource belongs to t1; a brand-new tenant id is
    # untrusted and can neither own nor access it.
    assert ts.known_tenant("t1") is True
    assert ts.known_tenant("attacker") is False
    assert ts.can_access("repo/x", "attacker") is False