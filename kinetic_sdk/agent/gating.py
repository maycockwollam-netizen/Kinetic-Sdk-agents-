"""Permission gating for the agent loop (Agent Engine, engine-internal).

Decisions about confirming a flagged tool call and building a denial result,
shared by the sync ``Agent`` and async ``AsyncAgent``.

``emit`` calls: the functions call ``agent._emit(...)`` which returns ``None``
on the sync agent and a coroutine on the async agent. The returned
"emittables" list lets the async caller ``await`` each one in order, preserving
the sync determinism invariant (no event loop is started in the sync path).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal

from kinetic_sdk.security import redact_secrets
from kinetic_sdk.tool.base import ToolResult

if TYPE_CHECKING:
    from kinetic_sdk.agent.agent import Agent
    from kinetic_sdk.agent.async_agent import AsyncAgent
    from kinetic_sdk.llm import ToolCall

logger = logging.getLogger(__name__)

#: Possible verdicts of an ``ON_PERMISSION_CHECK`` hook round.
ConfirmationDecision = Literal["approved", "denied", "no_hook"]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def confirmation_decision(results: list[Any]) -> ConfirmationDecision:
    """Aggregate hook results into a single confirmation verdict.

    Any hook allowing (``should_continue=True``) approves; any explicitly
    declining (``should_continue=False``) denies; no decisive hook means the
    UI did not decide ("no_hook" — a safe convertible-to-checkpoint state).
    """
    if any(r.should_continue for r in results):
        return "approved"
    if any(not r.should_continue for r in results):
        return "denied"
    return "no_hook"


def deny_call(
    agent: "Agent | AsyncAgent",
    call: ToolCall,
    reason: str,
    tool_input: dict[str, Any] | None = None,
) -> tuple[tuple[str, dict[str, Any]] | None, ToolResult]:
    """Audit-log a denial and build the error result for the model.

    Returns ``(event, tool_result)`` where ``event`` is the
    ``("security.permission_denied", payload)`` to emit (caller-side) or
    ``None``. The caller decides how to publish (sync ``_emit`` vs async
    ``await _emit``).
    """
    tool_input = tool_input if tool_input is not None else call.arguments
    logger.warning("Permission denied for tool %s: %s", call.name, reason)
    agent.audit_logger.log_permission_denied(call.name, tool_input, reason, _utcnow())
    event = (
        "security.permission_denied",
        {
            "name": call.name,
            "id": call.id,
            "reason": reason,
            "input_preview": redact_secrets(agent._preview(tool_input)),
        },
    )
    return event, ToolResult(error=f"Permission denied for tool {call.name!r}: {reason}")