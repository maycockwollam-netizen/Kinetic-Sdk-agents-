"""Stable identity for agent instances (Agent Engine).

A registry that mints one stable, repeatable id per agent instance. The ids
are what audit entries (``subagent_spawn`` parent/child links, git snapshot
ownership) record to attribute work to a specific agent — the only evidence
needed to reconstruct the delegation tree or a snapshot's owner. Keyed by
identity via weak references, so an entry dies with its agent.
"""

from __future__ import annotations

import threading
import uuid
import weakref
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kinetic_sdk.agent.agent import Agent
    from kinetic_sdk.agent.async_agent import AsyncAgent

_AGENT_IDS: "weakref.WeakKeyDictionary[Agent, str]" = weakref.WeakKeyDictionary()
_AGENT_IDS_LOCK = threading.Lock()

_ASYNC_AGENT_IDS: "weakref.WeakKeyDictionary[AsyncAgent, str]" = weakref.WeakKeyDictionary()
_ASYNC_AGENT_IDS_LOCK = threading.Lock()


def agent_id_for(agent: Agent) -> str:
    """Return the stable id of a sync *agent*, minting one on first use."""
    with _AGENT_IDS_LOCK:
        known = _AGENT_IDS.get(agent)
        if known is None:
            known = uuid.uuid4().hex
            _AGENT_IDS[agent] = known
        return known


def async_agent_id_for(agent: AsyncAgent) -> str:
    """Return the stable id of an async *agent*, minting one on first use."""
    with _ASYNC_AGENT_IDS_LOCK:
        known = _ASYNC_AGENT_IDS.get(agent)
        if known is None:
            known = uuid.uuid4().hex
            _ASYNC_AGENT_IDS[agent] = known
        return known


def set_agent_id(agent: Agent, agent_id: str) -> None:
    """Pre-assign the stable id of a sync *agent* (used once at spawn time).

    Never overwrites an id already minted via :func:`agent_id_for`.
    """
    with _AGENT_IDS_LOCK:
        _AGENT_IDS.setdefault(agent, agent_id)


def set_async_agent_id(agent: AsyncAgent, agent_id: str) -> None:
    """Pre-assign the stable id of an async *agent* (used once at spawn time)."""
    with _ASYNC_AGENT_IDS_LOCK:
        _ASYNC_AGENT_IDS.setdefault(agent, agent_id)