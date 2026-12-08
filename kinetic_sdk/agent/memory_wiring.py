"""Memory wiring for the agent loop (Agent Engine, engine-internal).

The recall/store/consolidate/clear steps that ``Agent``/``AsyncAgent`` run
around a turn. Every function is fail-soft (a broken provider or consolidator
never alters the run outcome) and returns the list of ``(event_type, payload)``
events to emit — the async agent ``await``s each one in order, the sync agent
publishes them synchronously.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from kinetic_sdk.memory import MemorySource, MemoryTier, consolidate_episodic
from kinetic_sdk.security import redact_secrets

if TYPE_CHECKING:
    from kinetic_sdk.agent.agent import Agent
    from kinetic_sdk.agent.async_agent import AsyncAgent

logger = logging.getLogger(__name__)

Event = tuple[str, dict[str, Any]]


def recall_memory(agent: "Agent | AsyncAgent", query: str) -> list[Event]:
    """Inject relevant memories as a user message before the real task."""
    assert agent.memory is not None
    try:
        recalled = agent.memory.search(query, limit=agent.memory_recall_limit)
    except Exception as exc:  # noqa: BLE001 - fail-soft
        logger.warning("Memory recall failed: %s", exc)
        return [
            ("agent.memory_recall_failed", {"error": redact_secrets(f"{type(exc).__name__}: {exc}")})
        ]
    if not recalled:
        return []
    lines = "\n".join(f"- [{e.tier.value}] {e.text}" for e in recalled)
    agent.state.add_user_message(f"[Recalled memories]\n{lines}")
    return [("agent.memory_recalled", {"query": query, "count": len(recalled)})]


def store_memory(agent: "Agent | AsyncAgent", user_message: str, final_text: str) -> list[Event]:
    """Remember the completed Q/A pair; fail-soft like recall."""
    assert agent.memory is not None
    try:
        entry = agent.memory.add(
            f"User: {user_message}\nAssistant: {final_text}",
            metadata={"run_id": agent._run_id},
            tier=MemoryTier.EPISODIC,
            source=MemorySource.LLM_INFERENCE,
        )
        return [("agent.memory_stored", {"id": entry.id})]
    except Exception as exc:  # noqa: BLE001 - fail-soft
        logger.warning("Memory store failed: %s", exc)
        return [
            ("agent.memory_store_failed", {"error": redact_secrets(f"{type(exc).__name__}: {exc}")})
        ]


def consolidate_memories(agent: "Agent | AsyncAgent") -> list[Event]:
    """Fold accumulated episodic entries into one persistent summary."""
    if agent.memory is None or agent.memory_consolidator is None:
        return []
    try:
        summary_id, consolidated = consolidate_episodic(agent.memory, agent.memory_consolidator)
    except Exception as exc:  # noqa: BLE001 - fail-soft
        logger.warning("Memory consolidation failed: %s", exc)
        return [
            ("agent.memory_consolidate_failed", {"error": redact_secrets(f"{type(exc).__name__}: {exc}")})
        ]
    if summary_id is not None:
        return [("agent.memory_consolidated", {"id": summary_id, "consolidated": consolidated})]
    return []


def clear_working_memory(agent: "Agent | AsyncAgent") -> list[Event]:
    """Remove run-local memories after a run without affecting other tiers."""
    assert agent.memory is not None
    if agent._run_id is None:
        return []
    try:
        agent.memory.clear({"run_id": agent._run_id}, tiers={MemoryTier.WORKING})
    except Exception as exc:  # noqa: BLE001 - cleanup must not alter outcome
        logger.warning("Working memory cleanup failed: %s", exc)
        return [("agent.memory_cleanup_failed", {"error": redact_secrets(f"{type(exc).__name__}: {exc}")})]
    return []