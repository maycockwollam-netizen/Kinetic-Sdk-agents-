"""M1 (#207) — Enterprise Agent Security Engine (authorization + audit layers).

Reuses existing permission/governance/approval infrastructure. Adds a typed
Principal/Identity/SecurityContext model, a deterministic policy registry,
tenant-scope guardrails and a structured audit record. It never grants or
bypasses; a failed/unavailable authorization must not silently grant.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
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
        """Serialize the record, including the monotonic-independent timestamp.

        ``timestamp`` is the raw epoch (float) for lossless round-tripping;
        ``timestamp_iso`` is a stable ISO-8601 UTC string for external
        consumers. Both fields are deterministic and secret-free.
        """
        return {"event_id": self.event_id, "action": self.action, "actor": self.actor,
                "resource": self.resource, "decision": self.decision, "reason": self.reason,
                "correlation_id": self.correlation_id, "policy_version": self.policy_version,
                "timestamp": self.timestamp,
                "timestamp_iso": datetime.fromtimestamp(self.timestamp, tz=timezone.utc)
                .isoformat(timespec="milliseconds")}


class PolicyProcessor(Protocol):
    def evaluate(self, principal: Principal, action: str, resource: str) -> Decision: ...


class TenantScoped:
    """Guardrail: check that a resource belongs to the tenant before use.

    Every resource is one of three explicit states:

    * **unknown** — never registered. NEVER treated as a valid resource by
      default: with ``fail_closed`` (the default) ``can_access`` denies it, so
      an unregistered resource cannot slip through a tenant-ownership check.
    * **public** — registered via :meth:`register_public`. Accessible to any
      **registered** tenant principal (a deliberate, owner-level decision — a
      caller can never self-declare a resource public at call time, and a
      public resource never bypasses tenant-identity validation).
    * **tenant-scoped** — registered via :meth:`register` for one owning
      tenant.

    A tenant is only **known** once it is registered — either implicitly as an
    owner of a tenant-scoped resource (:meth:`register`) or explicitly via
    :meth:`register_tenant` (needed for tenants that only access public
    resources). When tenant scope is enforced, an unregistered tenant id is
    rejected, so an attacker cannot mint an arbitrary tenant id.
    ``fail_closed=False`` is the legacy behaviour (an un-scoped resource is
    accessible) and is only meant for non-enterprise callers; the Enterprise
    profile uses fail-closed.
    """

    _PUBLIC = "__public__"
    _UNKNOWN = object()

    def __init__(self, *, fail_closed: bool = True) -> None:
        self._owner: dict[str, str] = {}
        self._known_tenants: set[str] = set()
        self._fail_closed = fail_closed

    @staticmethod
    def _require_tenant_id(tenant_id: str) -> str:
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("tenant_id must be a non-empty string")
        return tenant_id

    def register(self, resource: str, tenant_id: str) -> None:
        """Mark *resource* as owned by *tenant_id* (tenant-scoped).

        The owning tenant becomes a *registered* (known) tenant implicitly, so
        a tenant that owns a resource can be validated.
        """
        tid = self._require_tenant_id(tenant_id)
        self._owner[resource] = tid
        self._known_tenants.add(tid)

    def register_tenant(self, tenant_id: str) -> None:
        """Explicitly register a tenant id as *known*.

        Required for a tenant that only accesses public resources (no owned
        tenant-scoped resource). Empty / whitespace-only ids are rejected.
        """
        self._known_tenants.add(self._require_tenant_id(tenant_id))

    def register_public(self, resource: str) -> None:
        """Mark *resource* as a public resource."""
        self._owner[resource] = self._PUBLIC

    def known_tenant(self, tenant_id: str) -> bool:
        """True when the exact tenant id is a registered (known) tenant."""
        return tenant_id in self._known_tenants

    def is_public(self, resource: str) -> bool:
        return self._owner.get(resource) == self._PUBLIC

    def tenant_of(self, resource: str) -> str | None:
        """Owning tenant of a tenant-scoped resource (None for public/unknown)."""
        owner = self._owner.get(resource)
        if owner is None or owner == self._PUBLIC:
            return None
        return owner

    def known(self, resource: str) -> bool:
        """True when the resource is registered (public or tenant-scoped)."""
        return resource in self._owner

    def can_access(self, resource: str, tenant_id: str) -> bool:
        owner = self._owner.get(resource, self._UNKNOWN)
        if owner is self._UNKNOWN:
            return not self._fail_closed  # unknown resource: deny by default
        if owner == self._PUBLIC:
            # A public resource still requires a REGISTERED tenant context:
            # it must never become a way to bypass tenant-identity validation.
            return self.known_tenant(tenant_id)
        if not tenant_id:
            return False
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
    """Coordinates authorization + audit + tenant isolation.

    The coordinator is *deny-by-default* regardless of the attached policy: a
    failed/unavailable policy evaluation never grants, an unknown principal
    never bypasses (opt-in ``require_known_principal``), an unregistered
    resource is rejected (opt-in ``require_known_resource``; and by default
    through the fail-closed tenant scope) and a missing tenant context is
    rejected when tenant scope is required (opt-in ``require_tenant``). Every
    decision is appended to a BOUNDED, thread-safe structured audit log whose
    text reason is secret-redacted; evicted records are counted, never silently
    lost.
    """

    DEFAULT_MAX_AUDIT_RECORDS = 1000

    def __init__(
        self,
        policy: PolicyProcessor | None = None,
        *,
        resource_catalog: set[str] | None = None,
        known_principals: set[str] | None = None,
        tenant_scope: TenantScoped | None = None,
        max_audit_records: int = DEFAULT_MAX_AUDIT_RECORDS,
    ) -> None:
        if max_audit_records <= 0:
            raise ValueError("max_audit_records must be positive")
        self.policy = policy or DenyByDefaultPolicy()
        self.tenants = tenant_scope or TenantScoped()
        self._audit: deque[AuditRecord] = deque(maxlen=max_audit_records)
        self._max_audit_records = max_audit_records
        self._lock = threading.Lock()
        #: Optional registry of permissible resource names. When set AND
        #: ``require_known_resource=True`` on :meth:`authorize`, an
        #: unregistered resource is denied. ``None`` keeps the historical
        #: behaviour (resources are only checked when tenant-scoped).
        self.resource_catalog: set[str] | None = (
            None if resource_catalog is None else set(resource_catalog)
        )
        #: Optional registry of permissible principal ids. When set AND
        #: ``require_known_principal=True`` on :meth:`authorize`, an
        #: unrecognised principal is denied. ``None`` keeps historical
        #: behaviour (principal identity is only used by the policy).
        self.known_principals: set[str] | None = (
            None if known_principals is None else set(known_principals)
        )
        self._dropped_audit = 0

    # -- resource / principal registration ---------------------------------

    def register_resource(self, resource: str) -> None:
        """Register a resource name the agent is allowed to target."""
        if self.resource_catalog is None:
            self.resource_catalog = set()
        self.resource_catalog.add(resource)

    def register_principal(self, principal_id: str) -> None:
        """Register a principal the system knows about."""
        if self.known_principals is None:
            self.known_principals = set()
        self.known_principals.add(principal_id)

    # -- authorization -----------------------------------------------------

    def authorize(
        self,
        ctx: SecurityContext,
        *,
        action: str,
        resource: str,
        require_tenant_scope: bool = True,
        require_tenant: bool = False,
        require_known_resource: bool = False,
        require_known_principal: bool = False,
    ) -> AuthorizationResult:
        def _deny(reason: str, audit_reason: str, policy_version: int | None = None) -> AuthorizationResult:
            self._record(AuditRecord(
                action=action, actor=ctx.principal.principal_id, resource=resource,
                decision="deny", reason=audit_reason, correlation_id=ctx.correlation_id,
                policy_version=policy_version,
            ))
            return AuthorizationResult(Decision.DENY, reason, ctx.policy_version, ctx.correlation_id)

        tenant_id = getattr(ctx.principal, "tenant_id", "") or ""
        if require_known_principal:
            known = self.known_principals
            principal_id = (ctx.principal.principal_id or "").strip()
            if not principal_id or (known is not None and principal_id not in known):
                return _deny("unknown principal", "validation:unknown_principal")
        if require_known_resource:
            if self.resource_catalog is None or resource not in self.resource_catalog:
                return _deny("unknown resource", "validation:unknown_resource")
        if require_tenant_scope:
            # Tenant-scope enforcement validates tenant identity INDEPENDENTLY
            # of ``require_tenant``: an operation that requires tenant scope can
            # never be satisfied by a missing, empty, whitespace-only or
            # unregistered tenant id — that is a hard, fail-closed denial that
            # ``require_tenant=False`` cannot bypass.
            if not isinstance(tenant_id, str) or not tenant_id.strip():
                return _deny("missing tenant context", "validation:missing_tenant")
            if not self.tenants.known_tenant(tenant_id):
                return _deny("unknown tenant", "validation:unknown_tenant")
        elif require_tenant:
            # Generic "operation requires a tenant context" flag (no ownership
            # scope checks): a missing tenant is still denied.
            if not isinstance(tenant_id, str) or not tenant_id.strip():
                return _deny("missing tenant context", "validation:missing_tenant")
        try:
            decision = self.policy.evaluate(ctx.principal, action, resource)
        except Exception as exc:  # noqa: BLE001 - a failed policy must never grant
            decision = Decision.DENY
            self._record(AuditRecord(action=action, actor=ctx.principal.principal_id,
                                     resource=resource, decision="deny",
                                     reason="policy_error:" + _safe_reason(exc),
                                     correlation_id=ctx.correlation_id,
                                     policy_version=ctx.policy_version))
            return AuthorizationResult(Decision.DENY, f"policy evaluation failed: {type(exc).__name__}",
                                       ctx.policy_version, ctx.correlation_id)
        if require_tenant_scope:
            # Fail closed: an UNREGISTERED resource is not a valid tenant
            # resource (never default to accessible) and a registered resource
            # must belong to the principal's (already validated) tenant.
            if not self.tenants.known(resource):
                self._record(AuditRecord(action=action, actor=ctx.principal.principal_id,
                                         resource=resource, decision="deny",
                                         reason="validation:unknown_resource",
                                         correlation_id=ctx.correlation_id,
                                         policy_version=ctx.policy_version))
                return AuthorizationResult(Decision.DENY, "unknown resource rejected",
                                           ctx.policy_version, ctx.correlation_id)
            if not self.tenants.can_access(resource, tenant_id):
                self._record(AuditRecord(action=action, actor=ctx.principal.principal_id,
                                         resource=resource, decision="deny",
                                         reason="validation:cross_tenant",
                                         correlation_id=ctx.correlation_id,
                                         policy_version=ctx.policy_version))
                return AuthorizationResult(Decision.DENY, "cross-tenant access rejected",
                                           ctx.policy_version, ctx.correlation_id)
        self._record(AuditRecord(action=action, actor=ctx.principal.principal_id,
                                 resource=resource, decision=decision.value,
                                 reason="policy", correlation_id=ctx.correlation_id,
                                 policy_version=ctx.policy_version))
        return AuthorizationResult(decision, "policy", ctx.policy_version, ctx.correlation_id)

    def _record(self, record: AuditRecord) -> None:
        """Append one audit record under a bounded, thread-safe store.

        When the retention bound is hit the OLDEST record is evicted and the
        eviction is counted (never silent, never unbounded). The append is
        atomic so concurrent authorizations cannot tear the store.
        """
        with self._lock:
            if len(self._audit) >= self._max_audit_records:
                self._dropped_audit += 1  # explicit eviction counter
            self._audit.append(record)

    def audit_log(self) -> tuple[AuditRecord, ...]:
        """Snapshot of the retained audit records (oldest first)."""
        with self._lock:
            return tuple(self._audit)

    @property
    def max_audit_records(self) -> int:
        return self._max_audit_records

    @property
    def dropped_records(self) -> int:
        """Count of audit records evicted because the retention bound was hit."""
        with self._lock:
            return self._dropped_audit


def _safe_reason(exc: Exception) -> str:
    """A short, secret-redacted reason string safe for audit logs."""
    from kinetic_sdk.security.redact import redact_secrets

    text = f"{type(exc).__name__}:{exc}"[:500]
    return redact_secrets(text)