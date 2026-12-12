"""Phase-3 tests: security, operations, integrations (MCP/A2A), platform."""

from __future__ import annotations

import asyncio

import pytest

from kinetic_sdk.agent.enterprise_security import (
    Decision,
    DenyByDefaultPolicy,
    EnterpriseSecurity,
    IdentityKind,
    Principal,
    SecurityContext,
)
from kinetic_sdk.agent.integrations import (
    A2AAdapter,
    IntegrationRegistry,
    MCPAdapter,
    validate_external,
)
from kinetic_sdk.agent.operations import HealthState, Metrics, Operations
from kinetic_sdk.agent.platform import (
    AgentPlatform,
    PlatformConfig,
    PlatformLifecycle,
    PlatformProfile,
    validate_platform_config,
)
from kinetic_sdk.tool.base import ToolResult


def _principal(name="a", caps=(), tenant=""):
    return Principal(name, IdentityKind.AGENT, capabilities=tuple(caps), tenant_id=tenant)


# ------------------------------------------------------- security (#207)


def test_security_deny_by_default_and_allowlist():
    sec = EnterpriseSecurity(DenyByDefaultPolicy({("git", "push", "repo/x")}))
    ctx = SecurityContext(_principal(caps=("git",)))
    # ``require_tenant_scope=False``: this is a POLICY (allowlist) test, not a
    # tenant-isolation one, so tenant-scope enforcement is not exercised here.
    assert sec.authorize(ctx, action="push", resource="repo/x",
                         require_tenant_scope=False).allowed is True
    assert sec.authorize(ctx, action="push", resource="repo/other",
                         require_tenant_scope=False).decision is Decision.DENY


def test_security_policy_failure_denies_never_grants():
    class Broken:
        def evaluate(self, principal, action, resource):
            raise RuntimeError("boom")

    sec = EnterpriseSecurity(Broken())
    assert sec.authorize(SecurityContext(_principal()),
                         action="x", resource="y", require_tenant_scope=False).decision is Decision.DENY
    assert any("policy_error" in r.reason for r in sec.audit_log())


def test_security_tenant_isolation():
    sec = EnterpriseSecurity(DenyByDefaultPolicy({("git", "read", "repo/x")}))
    sec.tenants.register("repo/x", "t1")
    assert sec.authorize(SecurityContext(_principal(caps=("git",), tenant="t1")),
                         action="read", resource="repo/x").allowed
    assert sec.authorize(SecurityContext(_principal(caps=("git",), tenant="t2")),
                         action="read", resource="repo/x").allowed is False


def test_security_audit_trail():
    sec = EnterpriseSecurity(DenyByDefaultPolicy())
    ctx = SecurityContext(_principal(), correlation_id="c")
    sec.authorize(ctx, action="x", resource="y")
    sec.authorize(ctx, action="x", resource="denied")
    entries = sec.audit_log()
    assert len(entries) == 2
    assert entries[0].correlation_id == "c"
    assert entries[0].decision in {"allow", "deny"}


def test_security_principal_identity():
    p = Principal("srv", IdentityKind.SERVICE, roles=("admin",))
    d = p.to_dict()
    assert d["kind"] == "service" and "admin" in d["roles"]


# ------------------------------------------------------- operations (#208)


def test_metrics_bounded_and_counted():
    m = Metrics()
    m.count("agent_executions", 2)
    m.count("agent_executions")
    assert m.snapshot()["agent_executions"] == 3


def test_operations_health_and_diagnostics():
    ops = Operations()
    ops.set_health("storage", HealthState.HEALTHY)
    diag = ops.diagnostics(tasks=2)
    assert ops.health()["storage"] == "healthy"
    assert diag.active_tasks == 2


def test_operations_drain_requires_auth():
    ops = Operations()
    assert ops.control.request_drain(authorized=False) is False
    assert ops.control.request_drain(authorized=True) is True


def test_alerting_rules():
    ops = Operations()
    assert ops.alerting.rule("task_failures", 5, threshold=3)
    assert ops.alerting.alerts


def test_operations_shutdown():
    ops = Operations()
    ops.shutdown(authorized=False)  # stays open
    assert ops.control.open is True
    ops.shutdown(authorized=True)
    assert ops.control.open is False


# ------------------------------------------------------- integrations (#209)


def test_integration_registry_protocols():
    reg = IntegrationRegistry()
    reg.register(MCPAdapter())
    reg.register(A2AAdapter())
    assert set(reg.names()) == {"a2a", "mcp"}
    assert "tools:call" in reg.capabilities()["mcp"]


def test_mcp_adapter_fails_closed_without_authorizer_or_tools():
    a = MCPAdapter()
    # An unconfigured adapter FAILS CLOSED (``not_configured``) even with NO
    # authorizer — it never fakes success, and no caller boolean can change it.
    assert a.invoke("x", {})["error_type"] == "not_configured"


def test_mcp_adapter_fails_closed_without_runtime():
    # With an allowed authorizer but no real tool set, the adapter FAILS CLOSED
    # (never fakes success).
    a = MCPAdapter(authorizer=lambda tool, args: True)
    res = a.invoke("x", {})
    assert res["ok"] is False and res["error_type"] == "not_configured"


def test_mcp_adapter_dispatches_real_tool():
    from kinetic_sdk.testing import MockTool

    real = MockTool("mcp.remote", result=ToolResult(output="hello world"))
    a = MCPAdapter(tools={"mcp.remote": real}, authorizer=lambda tool, args: True)
    res = a.invoke("mcp.remote", {})
    assert res["ok"] is True and res["tool"] == "mcp.remote" and res["result"] == "hello world"
    # unknown tool -> typed error, not a fabricated success
    assert a.invoke("ghost", {})["error_type"] == "unknown_tool"


def test_mcp_adapter_no_authorizer_denies_real_tool():
    from kinetic_sdk.testing import MockTool

    real = MockTool("mcp.remote", result=ToolResult(output="secret"))
    a = MCPAdapter(tools={"mcp.remote": real})
    # Executing a real tool still requires a trust decision — deny, and no side
    # effect (the tool must not run).
    assert a.invoke("mcp.remote", {})["error_type"] == "unauthorized"
    assert a.invoke("mcp.remote", {})["ok"] is False


def test_mcp_adapter_authorizer_denies():
    from kinetic_sdk.testing import MockTool

    real = MockTool("mcp.remote", result=ToolResult(output="secret"))
    a = MCPAdapter(tools={"mcp.remote": real}, authorizer=lambda t, args: False)
    res = a.invoke("mcp.remote", {})
    assert res["error_type"] == "unauthorized" and res["ok"] is False


def test_a2a_unknown_peer_rejected():
    a = A2AAdapter()
    a.register_peer("peer1", {"name": "peer1"})
    assert a.discover() == ["peer1"]
    assert a.submit("ghost", {}, principal=_principal("ghost"))["status"] == "error"
    # A registered peer still needs a valid authenticated principal identity:
    # missing identity (explicit None) -> DENY even before the authorizer runs.
    assert a.submit("peer1", {}, principal=None)["status"] == "error"
    # A mismatched identity is denied even with an allowing authorizer.
    a.authorizer = lambda peer, task: True
    assert a.submit("peer1", {}, principal=_principal("other"))["status"] == "error"
    # With the matching authenticated principal + an allowing authorizer, the
    # registered peer's submit is accepted.
    assert a.submit("peer1", {}, principal=_principal("peer1"))["status"] == "accepted"


def test_external_validation_rejects_unknown_identity():
    v = validate_external(identity_valid=False, capability_ok=True, input_ok=True, output_ok=True)
    assert v.valid is False and "unknown agent identity" in v.violations


# ------------------------------------------------------- platform (#210)


def test_platform_config_validation():
    assert validate_platform_config(PlatformConfig(profile=PlatformProfile.MINIMAL.value)) == []
    with pytest.raises(ValueError):
        PlatformConfig(profile="bogus")


def test_platform_enterprise_profile_requires_security():
    problems = validate_platform_config(
        PlatformConfig(profile=PlatformProfile.ENTERPRISE.value, enable_security=False))
    assert problems


def test_platform_lifecycle_idempotent():
    plat = AgentPlatform(PlatformConfig(profile=PlatformProfile.MINIMAL.value))
    assert plat.health()["lifecycle"] == PlatformLifecycle.UNINITIALIZED.value
    plat.start()
    assert plat.ready() is True
    plat.shutdown()
    plat.close()  # idempotent
    assert plat.health()["lifecycle"] == PlatformLifecycle.STOPPED.value


def test_platform_protocols_when_enabled():
    plat = AgentPlatform(PlatformConfig(profile=PlatformProfile.ENTERPRISE.value,
                                        enable_protocols=True))
    plat.initialize()
    assert {"a2a", "mcp"} <= set(plat.diagnostics()["protocols"])


def test_platform_not_ready_until_started():
    # an initialized-only platform is not ready (liveness != readiness)
    plat = AgentPlatform(PlatformConfig(profile=PlatformProfile.ENTERPRISE.value))
    plat.initialize()
    assert not plat.ready()
    plat.start()
    assert plat.ready()


def test_direct_agent_usage_unchanged():
    """Backward compat: direct Agent still works without the platform."""
    from kinetic_sdk.agent import Agent
    from kinetic_sdk.security.policy import PermissivePolicy
    from kinetic_sdk.testing import MockLLMClient, MockTool, text_response

    agent = Agent(llm=MockLLMClient([text_response("ok")]), tools=[MockTool("w", result="ok")],
                  permission_policy=PermissivePolicy())
    assert agent.run("task") == "ok"


def test_async_direct_agent_usage_unchanged():
    async def _go():
        from kinetic_sdk.agent import AsyncAgent
        from kinetic_sdk.llm.client import LLMResponse
        from kinetic_sdk.security.policy import PermissivePolicy
        from kinetic_sdk.testing.async_mocks import AsyncMockLLMClient, AsyncMockTool

        a = AsyncAgent(llm=AsyncMockLLMClient([LLMResponse(content="ok")]),
                       tools=[AsyncMockTool("w", result="ok")], permission_policy=PermissivePolicy())
        assert await a.run("task") == "ok"

    asyncio.run(_go())