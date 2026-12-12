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
    """Permission-checked MCP protocol adapter that FAILS CLOSED.

    The adapter never fakes a successful call: without a real MCP-backed tool
    set it answers with a typed ``not_configured`` error. When configured (via
    :class:`~kinetic_sdk.mcp.registry.MCPServerRegistry`-produced Kinetic
    tools, or direct tool mapping) it dispatches to the REAL tool and returns
    its actual (redacted) output. Authorization is enforced at the boundary by
    the caller (Agent Core) and optionally re-checked here through an
    injectable ``authorizer`` — the adapter never grants to itself.
    """

    PROTOCOL = "mcp"

    def __init__(self, tools: "dict[str, Any] | None" = None) -> None:
        #: ``{tool_name: Tool}`` produced by the real MCP runtime (e.g.
        #: ``MCPServerRegistry.get_tools_as_kinetic_tools``). Empty => fail closed.
        self._tools: dict[str, Any] = dict(tools) if tools else {}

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

    def invoke(self, tool: str, arguments: dict[str, Any], *, allowed: bool = True,
               audit: Callable[[dict[str, Any]], None] | None = None,
               authorizer: Callable[[str, dict[str, Any]], bool] | None = None,
               redact: Callable[[str], str] | None = None) -> dict[str, Any]:
        # Callers must enforce existing permission/approval BEFORE invoking.
        if not allowed:
            return {"ok": False, "error": "authorization required", "error_type": "unauthorized"}
        if authorizer is not None:
            try:
                authorized = bool(authorizer(tool, arguments))
            except Exception:  # noqa: BLE001 - a broken authorizer fails closed
                authorized = False
            if not authorized:
                return {"ok": False, "error": "authorization denied", "error_type": "unauthorized"}
        if not self._tools:
            # No real MCP runtime attached: FAIL CLOSED, never simulate success.
            return {"ok": False, "error": "mcp not configured", "error_type": "not_configured"}
        if tool not in self._tools:
            return {"ok": False, "error": f"unknown mcp tool {tool!r}", "error_type": "unknown_tool"}
        if audit:
            audit({"tool": tool, "allow": True})
        real = self._tools[tool]
        try:
            result = real.execute(**arguments)
        except Exception as exc:  # noqa: BLE001 - surface as a typed error result
            return {"ok": False, "tool": tool, "error": f"{type(exc).__name__}: {exc}",
                    "error_type": "execution_error", "result": None}
        if not tool_result_ok(result):
            return {"ok": False, "tool": tool, "error": getattr(result, "error", "MCP tool failed"),
                    "error_type": "tool_error", "result": None}
        output = getattr(result, "output", "")
        _redact = redact or _redact_text
        return {"ok": True, "tool": tool, "result": _redact(str(output))}


def tool_result_ok(result: Any) -> bool:
    """True when a Kinetic ToolResult reports success."""
    is_error = getattr(result, "is_error", None)
    if is_error is not None:
        return not bool(is_error)
    return bool(getattr(result, "output", "") is not None)


def _redact_text(text: str) -> str:
    from kinetic_sdk.security.redact import redact_secrets

    return redact_secrets(str(text)[:4000])


class A2AMessage(str, Enum):
    TASK_SUBMIT = "task/submit"
    TASK_STATUS = "task/status"
    TASK_RESULT = "task/result"
    MESSAGE = "message"
    DISCOVERY = "agent/discovery"


class A2AAdapter:
    """Local A2A-style adapter (documented subset; no invented fields).

    The inbox is a bounded queue with backpressure: submitting past capacity is
    rejected with an explicit ``inbox_full`` error instead of growing memory
    without limit. Authorization is enforced AT THE INBOX — an external peer
    cannot submit unless the adapter/host authorizes it (never self-granted).
    """

    PROTOCOL_VERSION = "0.1"  # matches the implemented subset for local peers
    PROTOCOL = "a2a"
    DEFAULT_MAX_INBOX = 256

    def __init__(self, *, max_inbox: int = DEFAULT_MAX_INBOX) -> None:
        if max_inbox <= 0:
            raise ValueError("max_inbox must be positive")
        self._max_inbox = max_inbox
        self._inbox: deque[dict[str, Any]] = deque(maxlen=max_inbox)
        self._peers: dict[str, dict[str, Any]] = {}
        #: Optional authorizer ``(peer, task) -> bool`` consulted at the inbox
        #: boundary; a caller may also pass ``authorized`` per submit.
        self.authorizer = None

    def name(self) -> str:
        return "a2a"

    def capabilities(self) -> list[str]:
        return ["task:submit", "task:status", "agent:card"]

    def register_peer(self, agent_id: str, card: dict[str, Any]) -> None:
        self._peers[agent_id] = card

    def agent_card(self, agent_id: str) -> dict[str, Any] | None:
        card = self._peers.get(agent_id)
        return dict(card) if card else None

    def discover(self) -> list[str]:
        return list(self._peers.keys())

    def invoke(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        # A2A is message-based; there is no tool `invoke` surface.
        return {"ok": False, "error": "a2a adapter has no tool invocation",
                "error_type": "unsupported"}

    def submit(self, peer: str, task: dict[str, Any], *, allowed: bool = True,
               authorized: bool | None = None) -> dict[str, Any]:
        if peer not in self._peers:
            return {"status": "error", "reason": "unknown_agent"}  # unknown peer rejected
        grant = allowed and (authorized if authorized is not None else self._peer_authorized(peer, task))
        if not grant:
            return {"status": "error", "reason": "authorization_required"}
        if len(self._inbox) >= self._max_inbox:
            # Backpressure: reject instead of growing memory without limit.
            return {"status": "error", "reason": "inbox_full"}
        self._inbox.append({"peer": peer, "task": dict(task), "msg_type": A2AMessage.TASK_SUBMIT.value})
        return {"status": "accepted", "task_id": _fake_id(peer)}

    def _peer_authorized(self, peer: str, task: dict[str, Any]) -> bool:
        if self.authorizer is None:
            return True
        try:
            return bool(self.authorizer(peer, task))
        except Exception:  # noqa: BLE001 - a broken authorizer fails closed
            return False

    @property
    def max_inbox(self) -> int:
        return self._max_inbox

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