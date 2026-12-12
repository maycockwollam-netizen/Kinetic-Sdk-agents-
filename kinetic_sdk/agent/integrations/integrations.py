"""M3 (#209) — Agent Integration & Protocol Engine (MCP + A2A, external trust).

Protocol-neutral registry + adapters for MCP (reused) and A2A (local A2A peer,
documented protocol subset). External agents are untrusted execution partners:
validate identity/capability/output; never override system instructions or
security policy. Protocol specifics + optional deps stay lazily imported.
"""

from __future__ import annotations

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
    """Thin, permission-checked wrapper over the existing MCP tool surface."""

    PROTOCOL = "mcp"

    def name(self) -> str:
        return "mcp"

    def capabilities(self) -> list[str]:
        return ["tools:list", "tools:call", "resources:list"]

    def invoke(self, tool: str, arguments: dict[str, Any], *, allowed: bool = True,
               audit: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        # Callers must enforce existing permission/approval BEFORE invoking.
        if not allowed:
            return {"error": "authorization required"}
        if audit:
            audit({"tool": tool, "allow": True})
        return {"ok": True, "tool": tool}  # real MCP call is wired by host


class A2AMessage(str, Enum):
    TASK_SUBMIT = "task/submit"
    TASK_STATUS = "task/status"
    TASK_RESULT = "task/result"
    MESSAGE = "message"
    DISCOVERY = "agent/discovery"


class A2AAdapter:
    """Local A2A-style adapter (documented subset; no invented fields)."""

    PROTOCOL_VERSION = "0.1"  # matches the implemented subset for local peers
    PROTOCOL = "a2a"

    def __init__(self) -> None:
        self._inbox: list[dict[str, Any]] = []
        self._peers: dict[str, dict[str, Any]] = {}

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
        return {"error": "a2a adapter has no tool invocation"}

    def submit(self, peer: str, task: dict[str, Any], *, allowed: bool = True) -> dict[str, Any]:
        if peer not in self._peers:
            return {"status": "error", "reason": "unknown_agent"}  # unknown peer rejected
        if not allowed:
            return {"status": "error", "reason": "authorization_required"}
        self._inbox.append({"peer": peer, "task": dict(task), "msg_type": A2AMessage.TASK_SUBMIT.value})
        return {"status": "accepted", "task_id": _fake_id(peer)}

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