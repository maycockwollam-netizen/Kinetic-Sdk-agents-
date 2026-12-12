"""M3 (#209) — Agent Integration & Protocol Engine (MCP + A2A, external trust).

Protocol-neutral registry + adapters for MCP (reused) and A2A (local A2A peer,
documented protocol subset). External agents are untrusted execution partners:
validate identity/capability/output; never override system instructions or
security policy. Protocol specifics + optional deps stay lazily imported.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol

__all__ = [
    "A2AAdapter",
    "A2AMessage",
    "ExternalValidation",
    "IntegrationRegistry",
    "MCPAdapter",
    "ProtocolAdapter",
    "validate_external",
]


class ProtocolAdapter(Protocol):
    def name(self) -> str: ...
    def capabilities(self) -> list[str]: ...
    def invoke(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]: ...


@dataclass(frozen=True)
class ExternalValidation:
    valid: bool
    reasons: tuple[str, ...] = ()
    violations: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return self.valid


def validate_external(*, identity_valid: bool, capability_ok: bool, input_ok: bool,
                      output_ok: bool) -> ExternalValidation:
    problems = []
    if not identity_valid:
        problems.append("unknown agent identity")
    if not capability_ok:
        problems.append("unauthorized capability")
    if not input_ok:
        problems.append("invalid input")
    if not output_ok:
        problems.append("invalid output")
    return ExternalValidation(not problems, reasons=(), violations=tuple(problems))


class MCPAdapter:
    """Permission-checked MCP protocol adapter that FAILS CLOSED (default deny).

    The adapter never fakes a successful call and never trusts a
    caller-provided boolean. Authorization is decided HERE at the invoke
    boundary, BEFORE any side effect:

    * if an :class:`EnterpriseSecurity` gate is configured, the call is
      authorized through it (security context / principal, tenant isolation,
      policy) — a configured gate with no usable context DENIES;
    * otherwise an explicit ``authorizer(``tool, arguments)`` must approve;
    * with NEITHER, the adapter DENIES (no trusted authorization decision).

    Tool identity is verified against the real attached tool set (unknown
    tool -> ``unknown_tool``) and optionally against an allow-registry
    (``allowed_tools``); an unregistered-but-real tool is DENIED. Distinct
    failure types are never collapsed into a fake success: ``not_configured``,
    ``unknown_tool``, ``unauthorized``, ``transport_unavailable``,
    ``execution_error``, ``tool_error`` and ``ok: True`` for success.
    """

    PROTOCOL = "mcp"

    def __init__(
        self,
        tools: "dict[str, Any] | None" = None,
        *,
        security: Any | None = None,
        security_context: Any | None = None,
        allowed_tools: set[str] | None = None,
        authorizer: Callable[[str, dict[str, Any]], bool] | None = None,
        audit: Callable[[dict[str, Any]], None] | None = None,
        redact: Callable[[str], str] | None = None,
    ) -> None:
        #: ``{tool_name: Tool}`` produced by the real MCP runtime (e.g.
        #: ``MCPServerRegistry.get_tools_as_kinetic_tools``). Empty => fail closed.
        self._tools: dict[str, Any] = dict(tools) if tools else {}
        #: Optional EnterpriseSecurity gate enforced at invoke time.
        self._security = security
        #: Security context used when no per-call ``principal`` is supplied.
        self._security_context = security_context
        #: Optional allow-registry of tool names; ``None`` disables this check.
        self._allowed_tools = set(allowed_tools) if allowed_tools is not None else None
        self._authorizer = authorizer
        self._audit = audit
        self._redact = redact

    def name(self) -> str:
        return "mcp"

    def capabilities(self) -> list[str]:
        return ["tools:list", "tools:call", "resources:list"]

    def register_tool(self, tool: Any) -> None:
        """Register one real MCP-backed Kinetic tool."""
        self._tools[tool.name] = tool

    def configured(self) -> bool:
        """True when a real MCP runtime/tool set is attached."""
        return bool(self._tools)

    def invoke(
        self,
        tool: str,
        arguments: dict[str, Any],
        *,
        principal: Any | None = None,
        correlation_id: str = "",
    ) -> dict[str, Any]:
        # -- Tool identity / configuration (deny before any side effect). --
        if not self._tools:
            # No real MCP runtime attached: FAIL CLOSED, never simulate success.
            return {"ok": False, "error": "mcp not configured", "error_type": "not_configured",
                    "reason": "no_tools"}
        if tool not in self._tools:
            return {"ok": False, "error": f"unknown mcp tool {tool!r}", "error_type": "unknown_tool",
                    "reason": "unknown_tool"}
        if self._allowed_tools is not None and tool not in self._allowed_tools:
            # A real tool the adapter knows about but the operator did NOT
            # register as permitted -> deny (never execute unregistered tools).
            return self._deny(tool, "unregistered tool", correlation_id)
        # -- Authorization is decided here, at the trust boundary. ---------
        denied = self._authorize(tool, arguments, principal, correlation_id)
        if denied is not None:
            return denied
        self._audit_event({"event": "mcp.invoked", "tool": tool,
                           "correlation_id": correlation_id or "", "decision": "allow"})
        # -- Execute the REAL tool and classify the outcome. ---------------
        real = self._tools[tool]
        try:
            result = real.execute(**arguments)
        except Exception as exc:  # noqa: BLE001 - surface as a typed error result
            if _is_transport_error(exc):
                return {"ok": False, "tool": tool,
                        "error": f"mcp transport unavailable: {exc}",
                        "error_type": "transport_unavailable", "result": None}
            return {"ok": False, "tool": tool, "error": f"{type(exc).__name__}: {exc}",
                    "error_type": "execution_error", "result": None}
        if not tool_result_ok(result):
            error = getattr(result, "error", "MCP tool failed")
            if _is_transport_failure_result(result, error):
                return {"ok": False, "tool": tool, "error": _redact_text(str(error)),
                        "error_type": "transport_unavailable", "result": None}
            return {"ok": False, "tool": tool, "error": _redact_text(str(error)),
                    "error_type": "tool_error", "result": None}
        output = getattr(result, "output", "")
        _redact = self._redact or _redact_text
        return {"ok": True, "tool": tool, "result": _redact(str(output))}

    # -- internal authorization (default deny) ------------------------------

    def _authorize(
        self,
        tool: str,
        arguments: dict[str, Any],
        principal: Any | None,
        correlation_id: str,
    ) -> dict[str, Any] | None:
        """Return a deny dict, or None when the call is authorized."""
        security = self._security
        if security is not None:
            ctx = self._security_context
            if ctx is None and principal is not None:
                ctx = _security_context_for(principal, correlation_id)
            if ctx is None:
                return self._deny(tool, "missing security context", correlation_id,
                                  error_type="unauthorized")
            result = security.authorize(
                ctx,
                action="mcp:call",
                resource=tool,
                require_tenant_scope=True,
                require_tenant=False,
                require_known_resource=False,
                require_known_principal=False,
            )
            if not result.allowed:
                return self._deny(
                    tool, f"authorization denied: {result.reason}", correlation_id,
                    error_type="unauthorized",
                )
            return None
        authorizer = self._authorizer
        if authorizer is None:
            # No trusted authorization decision is available -> DEFAULT DENY.
            return self._deny(tool, "no authorization decision available", correlation_id,
                              error_type="unauthorized")
        try:
            authorized = bool(authorizer(tool, arguments))
        except Exception:  # noqa: BLE001 - a broken authorizer fails closed
            authorized = False
        if not authorized:
            return self._deny(tool, "authorization denied", correlation_id,
                              error_type="unauthorized")
        return None

    def _deny(self, tool: str, detail: str, correlation_id: str, *,
              error_type: str = "unauthorized") -> dict[str, Any]:
        self._audit_event({"event": "mcp.authorization_denied", "tool": tool,
                           "correlation_id": correlation_id or "", "decision": "deny",
                           "detail": _redact_text(detail)})
        return {"ok": False, "tool": tool, "error": detail, "error_type": error_type,
                "correlation_id": correlation_id or ""}

    def _audit_event(self, entry: dict[str, Any]) -> None:
        aud = self._audit
        if aud is None:
            return
        try:
            aud(dict(entry))
        except Exception:  # noqa: BLE001 - a broken audit sink must not crash the adapter
            pass


def tool_result_ok(result: Any) -> bool:
    """True when a Kinetic ToolResult reports success."""
    is_error = getattr(result, "is_error", None)
    if is_error is not None:
        return not bool(is_error)
    return bool(getattr(result, "output", "") is not None)


def _redact_text(text: str) -> str:
    from kinetic_sdk.security.redact import redact_secrets

    return redact_secrets(str(text)[:4000])


def _security_context_for(principal: Any, correlation_id: str) -> Any:
    """Wrap a :class:`Principal` into a :class:`SecurityContext`."""
    from kinetic_sdk.agent.enterprise_security.security import SecurityContext

    return SecurityContext(principal=principal, correlation_id=correlation_id)


def _principal_identity(principal: Any) -> str | None:
    """Extract and normalize an authenticated principal id.

    Returns the trimmed id, or ``None`` when there is no valid identity
    (missing principal, missing id, or an empty / whitespace-only id) — such
    identities must be rejected, not treated as anonymous access. Leading /
    trailing whitespace is trimmed so ``" peer "`` and ``"peer"`` compare as
    the same id without inventing distinct identities.
    """
    if principal is None:
        return None
    raw = getattr(principal, "principal_id", None)
    if not isinstance(raw, str):
        return None
    pid = raw.strip()
    return pid or None


def _is_transport_error(exc: Exception) -> bool:
    """True when the raised exception means the MCP transport is unavailable."""
    try:
        from kinetic_sdk.mcp.transport import MCPTransportError
    except Exception:  # noqa: BLE001 - mcp is an optional-import module
        return False
    return isinstance(exc, MCPTransportError)


def _is_transport_failure_result(result: Any, error: Any) -> bool:
    """True when a ToolResult's error came from a dead/absent MCP transport.

    :class:`~kinetic_sdk.mcp.adapter.MCPToolAdapter` swallows transport
    failures into ``ToolResult(error=...)`` whose messages are owned by the
    SDK ("call failed", "reconnect failed"). Detecting those markers lets the
    MCP protocol adapter report ``transport_unavailable`` instead of a generic
    ``tool_error`` — distinct, honest failure types.
    """
    text = f"{getattr(result, 'error', error)}".lower()
    return "call failed" in text or "reconnect failed" in text


class A2AMessage(str, Enum):
    TASK_SUBMIT = "task/submit"
    TASK_STATUS = "task/status"
    TASK_RESULT = "task/result"
    MESSAGE = "message"
    DISCOVERY = "agent/discovery"


class A2AAdapter:
    """Local A2A-style adapter with a strict, caller-independent authorization.

    * The inbox is a bounded queue with backpressure: submitting past capacity
      is rejected with an explicit ``inbox_full`` error.
    * Authorization is decided AT THE INBOX boundary. A caller can no longer
      pass ``allowed=True`` / ``authorized=True`` to self-confirm a request —
      the only authority is the configured ``authorizer`` or
      :class:`EnterpriseSecurity` gate. With NO authority the adapter DENIES,
      so a missing authorizer never turns into an accidental allow.
    * Peer identity is verified (registered peer, and a supplied principal may
      not impersonate a different peer), tenant isolation is checked when a
      security gate is present, and every denial is audited (redacted).
    * The peer registry is bounded (``max_peers``) so registration cannot grow
      memory without limit.
    """

    PROTOCOL_VERSION = "0.1"  # matches the implemented subset for local peers
    PROTOCOL = "a2a"
    DEFAULT_MAX_INBOX = 256
    DEFAULT_MAX_PEERS = 1024

    def __init__(
        self,
        *,
        max_inbox: int = DEFAULT_MAX_INBOX,
        max_peers: int = DEFAULT_MAX_PEERS,
        authorizer: Callable[[str, dict[str, Any]], bool] | None = None,
        security: Any | None = None,
        audit: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        if max_inbox <= 0:
            raise ValueError("max_inbox must be positive")
        if max_peers <= 0:
            raise ValueError("max_peers must be positive")
        self._max_inbox = max_inbox
        self._max_peers = max_peers
        self._inbox: deque[dict[str, Any]] = deque(maxlen=max_inbox)
        self._peers: dict[str, dict[str, Any]] = {}
        #: Authorizer ``(peer, task) -> bool`` consulted at the trust boundary.
        self.authorizer = authorizer
        #: Optional :class:`EnterpriseSecurity` gate for tenant/policy checks.
        self.security = security
        self._audit = audit

    def name(self) -> str:
        return "a2a"

    def capabilities(self) -> list[str]:
        return ["task:submit", "task:status", "agent:card"]

    def register_peer(self, agent_id: str, card: dict[str, Any]) -> bool:
        """Register one peer; returns False when the peer registry is at
        capacity (reject rather than grow memory without limit)."""
        card = dict(card)
        if agent_id in self._peers:
            self._peers[agent_id] = card  # re-registering an existing peer is fine
            return True
        if len(self._peers) >= self._max_peers:
            return False
        self._peers[agent_id] = card
        return True

    def agent_card(self, agent_id: str) -> dict[str, Any] | None:
        card = self._peers.get(agent_id)
        return dict(card) if card else None

    def discover(self) -> list[str]:
        return list(self._peers.keys())

    def invoke(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        # A2A is message-based; there is no tool `invoke` surface.
        return {"ok": False, "error": "a2a adapter has no tool invocation",
                "error_type": "unsupported"}

    def submit(
        self,
        peer: str,
        task: dict[str, Any],
        *,
        principal: Any,
        correlation_id: str = "",
    ) -> dict[str, Any]:
        # -- Peer identity: the peer must be a registered agent. ------------
        if peer not in self._peers:
            return {"status": "error", "reason": "unknown_agent"}
        # -- Principal identity: MANDATORY and validated, not conditional. ---
        # A valid authenticated principal is required; its normalized identity
        # must equal the registered peer. Missing / empty / whitespace-only /
        # mismatched identities are denied BEFORE any authorization or side
        # effect, and caller-controlled booleans cannot override this.
        pid = _principal_identity(principal)
        if pid is None:
            return self._deny(peer, task, "identity_required", correlation_id,
                              detail="a valid authenticated principal is required")
        if pid != peer:
            return self._deny(peer, task, "identity_mismatch", correlation_id)
        # -- Authorization decided here, at the trust boundary. -------------
        denied = self._authorize(peer, task, principal, correlation_id)
        if denied is not None:
            return denied
        if len(self._inbox) >= self._max_inbox:
            # Backpressure: reject instead of growing memory without limit.
            return {"status": "error", "reason": "inbox_full"}
        self._inbox.append({"peer": peer, "task": dict(task), "msg_type": A2AMessage.TASK_SUBMIT.value,
                            "correlation_id": correlation_id or ""})
        return {"status": "accepted", "task_id": _fake_id(peer)}

    # -- internal authorization (default deny) ------------------------------

    def _authorize(
        self,
        peer: str,
        task: dict[str, Any],
        principal: Any | None,
        correlation_id: str,
    ) -> dict[str, Any] | None:
        """Return a deny dict, or None when the submit is authorized."""
        security = self.security
        if security is not None:
            if principal is None:
                # A security gate cannot authorize without an identity.
                return self._deny(peer, task, "authorization_required", correlation_id,
                                  detail="missing identity for authorized submit")
            ctx = _security_context_for(principal, correlation_id)
            result = security.authorize(
                ctx,
                action="a2a:submit",
                resource=peer,
                require_tenant_scope=True,
                require_tenant=False,
                require_known_resource=False,
                require_known_principal=False,
            )
            if not result.allowed:
                return self._deny(peer, task, "authorization_denied", correlation_id,
                                  detail=f"security gate denied: {result.reason}")
            return None
        if self.authorizer is None:
            # No authorizer configured -> no trust decision exists -> DENY.
            return self._deny(peer, task, "authorization_required", correlation_id,
                              detail="no authorizer configured")
        try:
            authorized = bool(self.authorizer(peer, task))
        except Exception:  # noqa: BLE001 - a broken authorizer fails closed
            authorized = False
        if not authorized:
            return self._deny(peer, task, "authorization_denied", correlation_id)
        return None

    def _deny(self, peer: str, task: dict[str, Any], reason: str,
              correlation_id: str, *, detail: str = "") -> dict[str, Any]:
        """Record a (redacted) denial and reject the submit."""
        self._audit_event({"event": "a2a.authorization_denied", "peer": peer,
                           "reason": reason, "correlation_id": correlation_id or "",
                           "detail": _redact_text(detail), "task": _redact_text(str(task)[:4000])})
        return {"status": "error", "reason": reason}

    def _audit_event(self, entry: dict[str, Any]) -> None:
        aud = self._audit
        if aud is None:
            return
        try:
            aud(dict(entry))
        except Exception:  # noqa: BLE001 - a broken audit sink must not crash the adapter
            pass

    @property
    def max_inbox(self) -> int:
        return self._max_inbox

    @property
    def max_peers(self) -> int:
        return self._max_peers

    @property
    def received(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._inbox)


def _fake_id(peer: str) -> str:
    import hashlib
    import time

    return hashlib.sha1(f"{peer}:{time.time()}".encode()).hexdigest()[:12]


class IntegrationRegistry:
    """Registers protocol adapters (MCP, A2A, future) by name."""

    def __init__(self) -> None:
        self._adapters: dict[str, ProtocolAdapter] = {}

    def register(self, adapter: ProtocolAdapter) -> None:
        self._adapters[adapter.name()] = adapter

    def get(self, name: str) -> ProtocolAdapter | None:
        return self._adapters.get(name)

    def names(self) -> list[str]:
        return sorted(self._adapters.keys())

    def capabilities(self) -> dict[str, list[str]]:
        return {name: a.capabilities() for name, a in self._adapters.items()}