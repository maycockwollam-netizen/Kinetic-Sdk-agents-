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
        operations: Operations | None = None,
        integrations: IntegrationRegistry | None = None,
    ) -> None:
        self.config = config or PlatformConfig()
        problems = validate_platform_config(self.config)
        if problems:
            raise ValueError("; ".join(problems))
        # dependency injection: callers may override each component
        self.security = security
        self.operations = operations
        self.integrations = integrations
        self._lifecycle = PlatformLifecycle.UNINITIALIZED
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
        self.initialize()
        self._lifecycle = PlatformLifecycle.STARTED

    def health(self) -> dict[str, object]:
        status: dict[str, object] = {"lifecycle": self._lifecycle.value}
        if self.operations is not None:
            status["components"] = self.operations.health()
        return status

    def ready(self) -> bool:
        return self._lifecycle is PlatformLifecycle.STARTED and (
            not self.config.enable_security or self.security is not None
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
        self._lifecycle = PlatformLifecycle.STOPPED
        if self.operations is not None:
            self.operations.shutdown(authorized=True)  # platform-owned, authorized

    def close(self) -> None:
        self.shutdown()

    def create_agent(self, llm: Any, **kwargs: Any) -> Any:
        """Build an Agent/AsyncAgent with platform default overrides (DI)."""
        from kinetic_sdk.agent.agent import Agent

        merged = {**self.config.agent_defaults, **kwargs}
        return Agent(llm=llm, permission_policy=merged.pop("permission_policy", None), **merged)

    def register_provider(self, name: str, factory: Callable[[], Any]) -> None:
        self._providers[name] = factory

    def provider(self, name: str) -> Any | None:
        factory = self._providers.get(name)
        return factory() if factory else None