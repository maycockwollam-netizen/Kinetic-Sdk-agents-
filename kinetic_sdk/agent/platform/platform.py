"""M4 (#210) — Enterprise Agent Platform Engine.

A composition + lifecycle layer (not business logic). AgentPlatform assembles
existing engines via configuration + dependency injection, provides a
deterministic idle lifecycle (initialize/start/health/diagnostics/drain/
shutdown/close), configuration profiles (minimal/standard/multi_agent/
enterprise) and health/readiness. Direct Agent/AsyncAgent usage is unchanged;
AgentPlatform is opt-in.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from kinetic_sdk.agent.enterprise_security.security import EnterpriseSecurity
from kinetic_sdk.agent.integrations.integrations import (
    A2AAdapter,
    IntegrationRegistry,
    MCPAdapter,
)
from kinetic_sdk.agent.operations.operations import Operations

__all__ = ["AgentPlatform", "PlatformLifecycle", "PlatformProfile", "validate_platform_config"]


class PlatformLifecycle(str, Enum):
    UNINITIALIZED = "uninitialized"
    INITIALIZED = "initialized"
    STARTED = "started"
    DRAINING = "draining"
    STOPPED = "stopped"


class PlatformProfile(str, Enum):
    MINIMAL = "minimal"
    STANDARD = "standard"
    MULTI_AGENT = "multi_agent"
    ENTERPRISE = "enterprise"


@dataclass(frozen=True)
class PlatformConfig:
    profile: str = PlatformProfile.STANDARD.value
    agent_defaults: dict[str, Any] = field(default_factory=dict)
    enable_security: bool = True
    enable_operations: bool = True
    enable_protocols: bool = False
    enable_multi_agent: bool = False
    resources: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.agent_defaults, dict):
            raise ValueError("agent_defaults must be a dict")
        if self.profile not in {p.value for p in PlatformProfile}:
            raise ValueError(f"unknown profile {self.profile!r}")


def validate_platform_config(cfg: PlatformConfig) -> list[str]:
    problems: list[str] = []
    # no profile may silently weaken security
    if cfg.profile == PlatformProfile.ENTERPRISE.value and not cfg.enable_security:
        problems.append("enterprise profile requires enable_security")
    return problems


class AgentPlatform:
    """Composes KINETIC engines; owns lifecycle, not business logic."""

    def __init__(
        self,
        config: PlatformConfig | None = None,
        *,
        security: EnterpriseSecurity | None = None,
        security_context: Any | None = None,
        operations: Operations | None = None,
        integrations: IntegrationRegistry | None = None,
    ) -> None:
        self.config = config or PlatformConfig()
        problems = validate_platform_config(self.config)
        if problems:
            raise ValueError("; ".join(problems))
        # dependency injection: callers may override each component
        self.security = security
        self.security_context = security_context
        self.operations = operations
        self.integrations = integrations
        self._lifecycle = PlatformLifecycle.UNINITIALIZED
        self._shutdown = False
        self._providers: dict[str, Callable[[], Any]] = {}

    # -- lifecycle (deterministic, idempotent) ----------------------------

    def initialize(self) -> None:
        self._lifecycle = PlatformLifecycle.INITIALIZED
        if self.config.enable_security and self.security is None:
            self.security = EnterpriseSecurity()
        if self.config.enable_operations and self.operations is None:
            self.operations = Operations()
        if self.config.enable_protocols and self.integrations is None:
            self.integrations = IntegrationRegistry()
            self.integrations.register(MCPAdapter())
            self.integrations.register(A2AAdapter())

    def start(self) -> None:
        """Move to STARTED, refusing to fabricate a READY state after shutdown.

        A platform that was shut down (or whose Operations runtime was closed)
        cannot be restarted into a phoney READY: ``start()`` becomes a no-op and
        the lifecycle stays terminal. This prevents "restart after shutdown"
        from presenting a fake readiness to Operations or downstream callers.
        """
        if self._shutdown:
            return  # restart after shutdown is not allowed (no fake READY)
        if self.operations is not None and not self.operations.control.open:
            return  # underlying ops runtime is closed -> cannot be ready
        self.initialize()
        self._lifecycle = PlatformLifecycle.STARTED

    def health(self) -> dict[str, object]:
        status: dict[str, object] = {"lifecycle": self._lifecycle.value}
        if self.operations is not None:
            status["components"] = self.operations.health()
        return status

    def ready(self) -> bool:
        ops_ok = self.operations is None or self.operations.control.open
        return (
            self._lifecycle is PlatformLifecycle.STARTED
            and (not self.config.enable_security or self.security is not None)
            and ops_ok
        )

    def diagnostics(self) -> dict[str, Any]:
        ops = self.operations.diagnostics() if self.operations else None
        base = {"lifecycle": self._lifecycle.value,
                "capabilities": self.integrations.capabilities() if self.integrations else {},
                "protocols": self.integrations.names() if self.integrations else []}
        if ops:
            base["operations"] = ops.to_dict()
        return base

    def drain(self, authorized: bool = False) -> bool:
        if self._lifecycle is PlatformLifecycle.STARTED:
            if self.operations is not None:
                if not self.operations.control.request_drain(authorized):
                    return False
            self._lifecycle = PlatformLifecycle.DRAINING
        return True

    def shutdown(self) -> None:
        self._shutdown = True
        self._lifecycle = PlatformLifecycle.STOPPED
        if self.operations is not None:
            self.operations.shutdown(authorized=True)  # platform-owned, authorized

    def close(self) -> None:
        self.shutdown()

    def create_agent(self, llm: Any, **kwargs: Any) -> Any:
        """Build an Agent/AsyncAgent with platform defaults (DI).

        The platform propagates its EnterpriseSecurity into every created
        agent (with the caller-supplied security context, or a platform-scope
        context derived from the caller's principal). ``async_agent=True``
        builds an :class:`AsyncAgent` instead.

        The ENTERPRISE profile FAILS CLOSED by default: created agents get
        ``security_require_tenant=True``, ``security_require_known_resource=True``
        and ``security_require_known_principal=True`` unless the caller
        explicitly overrides them — so an optional setting can never silently
        weaken the enterprise security guarantees. A no-security agent under
        the enterprise profile gets a default (deny-by-default)
        ``EnterpriseSecurity`` so the unified gate is never absent.
        """
        from kinetic_sdk.agent.agent import Agent
        from kinetic_sdk.agent.async_agent import AsyncAgent

        merged = {**self.config.agent_defaults, **kwargs}
        permission_policy = merged.pop("permission_policy", None)
        is_async = bool(merged.pop("async_agent", False))
        enterprise = self.config.profile == PlatformProfile.ENTERPRISE.value
        if enterprise:
            # Fail-closed defaults; explicit caller kwargs still win.
            merged.setdefault("security_require_tenant", True)
            merged.setdefault("security_require_known_resource", True)
            merged.setdefault("security_require_known_principal", True)
        if enterprise and self.security is None:
            # The unified security gate must exist for the enterprise profile.
            self.security = EnterpriseSecurity()
        cls = AsyncAgent if is_async else Agent
        builder = cls(llm=llm, permission_policy=permission_policy, **merged)
        # Even when the caller passed an explicit policy, the platform must not
        # silently disable the unified security gate.
        if builder.security is None and self.security is not None:
            builder.security = self.security
            if builder.security_context is None:
                builder.security_context = self.security_context
        if enterprise and builder.security is not None:
            # Fail-closed, usable out of the box: register the agent's OWN
            # tools as known resources, and (when tenant isolation is on)
            # associate them with the agent's principal tenant. The agent may
            # operate its own tenant-scoped tools while cross-tenant / unknown
            # resources stay denied; operators may call ``register_public`` to
            # widen a tool deliberately.
            for name in list(getattr(builder, "_tools", {}) or {}):
                builder.security.register_resource(name)
                if (
                    builder.security_require_tenant
                    and builder.security_context is not None
                    and not builder.security.tenants.known(name)
                ):
                    tenant = getattr(builder.security_context.principal, "tenant_id", "") or ""
                    if tenant:
                        builder.security.tenants.register(name, tenant)
        return builder

    def register_provider(self, name: str, factory: Callable[[], Any]) -> None:
        self._providers[name] = factory

    def provider(self, name: str) -> Any | None:
        factory = self._providers.get(name)
        return factory() if factory else None