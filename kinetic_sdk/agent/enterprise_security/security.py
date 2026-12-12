"""M1 (#207) — Enterprise Agent Security Engine (authorization + audit layers).

Reuses existing permission/governance/approval infrastructure. Adds a typed
Principal/Identity/SecurityContext model, a deterministic policy registry,
tenant-scope guardrails and a structured audit record. It never grants or
bypasses; a failed/unavailable authorization must not silently grant.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

__all__ = [
    "AuthorizationResult",
    "AuditRecord",
    "Decision",
    "IdentityKind",
    "EnterpriseSecurity",
    "PolicyProcessor",
    "Principal",
    "SecurityContext",
    "TenantScoped",
]

import time
import uuid


class IdentityKind(str, Enum):
    AGENT = "agent"
    USER = "user"
    SERVICE = "service"
    TENANT = "tenant"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Principal:
    """A principal acting on the platform (agent/user/service)."""

    principal_id: str
    kind: IdentityKind = IdentityKind.AGENT
    roles: tuple[str, ...] = ()
    capabilities: tuple[str, ...] = ()
    tenant_id: str = ""
    delegation_parent: str | None = None
    max_depth: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"principal_id": self.principal_id, "kind": self.kind.value,
                "roles": list(self.roles), "capabilities": list(self.capabilities),
                "tenant_id": self.tenant_id}


@dataclass(frozen=True)
class SecurityContext:
    """Propagated security context for one request/task."""

    principal: Principal
    correlation_id: str = ""
    policy_version: int = 1
    delegation_parent: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"principal": self.principal.to_dict(), "correlation_id": self.correlation_id,
                "policy_version": self.policy_version}


class Decision(str, Enum):
    ALLOW = "allow"
    DENY = "deny"
    REQUIRES_APPROVAL = "requires_approval"


@dataclass(frozen=True)
class AuthorizationResult:
    decision: Decision
    reason: str = ""
    policy_version: int = 1
    correlation_id: str = ""

    @property
    def allowed(self) -> bool:
        return self.decision is Decision.ALLOW


@dataclass(frozen=True)
class AuditRecord:
    event_id: str = field(default_factory=lambda: "audit-" + uuid.uuid4().hex[:12])
    timestamp: float = field(default_factory=time.time)
    action: str = ""
    actor: str = ""
    resource: str = ""
    decision: str = ""
    reason: str = ""
    correlation_id: str = ""
    policy_version: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"event_id": self.event_id, "action": self.action, "actor": self.actor,
                "resource": self.resource, "decision": self.decision, "reason": self.reason,
                "correlation_id": self.correlation_id, "policy_version": self.policy_version}


class PolicyProcessor(Protocol):
    def evaluate(self, principal: Principal, action: str, resource: str) -> Decision: ...


class TenantScoped:
    """Guardrail: check that a resource belongs to the tenant before use."""

    def __init__(self) -> None:
        self._owner: dict[str, str] = {}

    def register(self, resource: str, tenant_id: str) -> None:
        self._owner[resource] = tenant_id

    def tenant_of(self, resource: str) -> str | None:
        return self._owner.get(resource)

    def can_access(self, resource: str, tenant_id: str) -> bool:
        owner = self._owner.get(resource)
        if owner is None:
            return True  # un-scoped resource is accessible (documented)
        return owner == tenant_id


class DenyByDefaultPolicy:
    """Deterministic allowlist policy processable by EnterpriseSecurity."""

    def __init__(self, allowed: set[tuple[str, str, str]] | None = None) -> None:
        # (capability, action, resource)
        self._allowed = allowed or set()

    def evaluate(self, principal: Principal, action: str, resource: str) -> Decision:
        if any((cap, action, resource) in self._allowed for cap in principal.capabilities):
            return Decision.ALLOW
        return Decision.DENY


class EnterpriseSecurity:
    """Coordinates authorization + audit + tenant isolation."""

    def __init__(self, policy: PolicyProcessor | None = None) -> None:
        self.policy = policy or DenyByDefaultPolicy()
        self.tenants = TenantScoped()
        self._audit: list[AuditRecord] = []

    def authorize(self, ctx: SecurityContext, *, action: str, resource: str,
                  require_tenant_scope: bool = True) -> AuthorizationResult:
        try:
            decision = self.policy.evaluate(ctx.principal, action, resource)
        except Exception as exc:
            # a failed/unavailable authorization must not silently grant
            decision = Decision.DENY
            self._audit.append(AuditRecord(action=action, actor=ctx.principal.principal_id,
                                           resource=resource, decision="deny", reason=f"policy_error:{exc}",
                                           correlation_id=ctx.correlation_id,
                                           policy_version=ctx.policy_version))
            return AuthorizationResult(Decision.DENY, f"policy evaluation failed: {type(exc).__name__}",
                                       ctx.policy_version, ctx.correlation_id)
        if require_tenant_scope and ctx.principal.tenant_id:
            if not self.tenants.can_access(resource, ctx.principal.tenant_id):
                decision = Decision.DENY
                self._audit.append(AuditRecord(action=action, actor=ctx.principal.principal_id,
                                               resource=resource, decision="deny", reason="validation:cross_tenant",
                                               correlation_id=ctx.correlation_id))
                return AuthorizationResult(Decision.DENY, "cross-tenant access rejected",
                                           ctx.policy_version, ctx.correlation_id)
        self._audit.append(AuditRecord(action=action, actor=ctx.principal.principal_id,
                                       resource=resource, decision=decision.value,
                                       reason="policy", correlation_id=ctx.correlation_id,
                                       policy_version=ctx.policy_version))
        return AuthorizationResult(decision, "policy", ctx.policy_version, ctx.correlation_id)

    def audit_log(self) -> tuple[AuditRecord, ...]:
        return tuple(self._audit)