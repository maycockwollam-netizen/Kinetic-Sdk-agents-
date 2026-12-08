"""Runtime checkpoint state of the agent loop (Agent Engine, engine-internal).

Serialises the loop's runtime fields — routing mode, sticky-MAX, the pending
confirmation and the unfinalized batch suffix — so a run can be resumed from a
replay/checkpoint without re-classifying or allocating a new run id. Pure
functions shared by the sync ``Agent`` and async ``AsyncAgent``; neither
emits events, so they are identical for both.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from kinetic_sdk.agent.modes import AgentMode
from kinetic_sdk.llm import ToolCall
from kinetic_sdk.security import PermissionDecision

if TYPE_CHECKING:
    from kinetic_sdk.agent.agent import Agent
    from kinetic_sdk.agent.async_agent import AsyncAgent


def checkpoint_runtime_state(agent: "Agent | AsyncAgent") -> dict[str, Any]:
    """Return JSON-compatible runtime fields absent from ConversationState."""
    pending = agent._pending_confirmation
    return {
        "mode": agent.mode.value,
        "sticky_max": agent._sticky_max,
        "max_iterations": agent.max_iterations,
        "max_iterations_override": agent._max_iterations_override,
        "enable_extended_reasoning": agent.enable_extended_reasoning,
        "pending_confirmation": None if pending is None else {
            "call": {
                "id": pending[0].id,
                "name": pending[0].name,
                "arguments": pending[0].arguments,
            },
            "arguments": pending[1],
            "decision": {
                "allowed": pending[2].allowed,
                "reason": pending[2].reason,
                "requires_confirmation": pending[2].requires_confirmation,
            },
        },
        "pending_remaining_calls": [
            {"id": call.id, "name": call.name, "arguments": call.arguments}
            for call in agent._pending_remaining_calls
        ],
    }


def restore_checkpoint_runtime_state(
    agent: "Agent | AsyncAgent", run_id: str, runtime: dict[str, Any]
) -> None:
    """Restore a checkpoint without classifying again or allocating a new id."""
    try:
        agent.mode = AgentMode(runtime["mode"])
        agent._sticky_max = bool(runtime["sticky_max"])
        agent.max_iterations = int(runtime["max_iterations"])
        override = runtime.get("max_iterations_override")
        agent._max_iterations_override = override if isinstance(override, int) else None
        agent.enable_extended_reasoning = bool(runtime["enable_extended_reasoning"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid checkpoint runtime state: {exc}") from exc
    pending = runtime.get("pending_confirmation")
    if isinstance(pending, dict):
        call_data, args_data, decision_data = (
            pending.get("call"),
            pending.get("arguments"),
            pending.get("decision"),
        )
        if (
            not isinstance(call_data, dict)
            or not isinstance(args_data, dict)
            or not isinstance(decision_data, dict)
        ):
            raise ValueError("Invalid pending confirmation checkpoint data")
        agent._pending_confirmation = (
            ToolCall(
                str(call_data["id"]), str(call_data["name"]), dict(call_data["arguments"])
            ),
            dict(args_data),
            PermissionDecision(**decision_data),
        )
    remaining = runtime.get("pending_remaining_calls", [])
    if not isinstance(remaining, list):
        raise ValueError("Invalid pending remaining calls checkpoint data")
    agent._pending_remaining_calls = [
        ToolCall(str(item["id"]), str(item["name"]), dict(item["arguments"]))
        for item in remaining
        if isinstance(item, dict)
    ]
    agent._run_id = run_id
    agent._resuming_checkpoint = True


def save_pending_confirmation_checkpoint(agent: "Agent | AsyncAgent") -> None:
    """Refresh a pending-confirmation checkpoint under the same run id."""
    if agent.checkpoint_manager is not None:
        agent.checkpoint_manager.save(agent)  # type: ignore[arg-type]


def trim_resolved_call(remaining, call_id: str):
    """Drop the just-resolved call from an unfinalized batch suffix."""
    if remaining and remaining[0].id == call_id:
        return remaining[1:]
    return remaining