"""Sync/Async parity + Agent-loop integration of the intelligence engine."""

from __future__ import annotations

import pytest

from kinetic_sdk.agent import (
    Agent,
    AsyncAgent,
    IntelligenceOrchestrator,
    IntelligenceStatus,
)
from kinetic_sdk.agent.intelligence.context import IntelligenceContext
from kinetic_sdk.agent.intelligence.orchestration import intelligence_goal_brief
from kinetic_sdk.event.bus import EventBus
from kinetic_sdk.security.policy import PermissivePolicy
from kinetic_sdk.testing import MockLLMClient, MockTool, text_response
from kinetic_sdk.testing.async_mocks import AsyncMockLLMClient, AsyncMockTool

_TASK = "Implement a feature for the API but do not use a database and it should pass tests."


def _normalise(agent, final, events, intel) -> dict:
    return {
        "final": final,
        "intel_status": intel.status.value,
        "goal_brief_injected": "[Goal understanding]" in agent.state.messages[0]["content"],
        "intelligence_prepared": "agent.intelligence_prepared" in events,
    }


@pytest.mark.asyncio
async def test_sync_and_async_intelligence_parity():
    sync_events, async_events = [], []
    sb, ab = EventBus(), EventBus()
    sb.subscribe("*", lambda e: sync_events.append(e.type))
    ab.subscribe("*", lambda e: async_events.append(e.type))

    sync = Agent(llm=MockLLMClient([text_response("done")]), tools=[MockTool("work", result="ok")],
                 event_bus=sb, permission_policy=PermissivePolicy(),
                 intelligence=IntelligenceOrchestrator())
    async_agent = AsyncAgent(llm=AsyncMockLLMClient([text_response("done")]), tools=[AsyncMockTool("work", result="ok")],
                             event_bus=ab, permission_policy=PermissivePolicy(),
                             intelligence=IntelligenceOrchestrator())

    sync_final = sync.run(_TASK)
    async_final = await async_agent.run(_TASK)

    s = _normalise(sync, sync_final, sync_events, sync.intelligence_result)
    a = _normalise(async_agent, async_final, async_events, async_agent.intelligence_result)
    assert s["final"] == a["final"] == "done"
    assert s["intel_status"] == a["intel_status"] == IntelligenceStatus.COMPLETED.value
    assert s["goal_brief_injected"] is True and a["goal_brief_injected"] is True
    assert s["intelligence_prepared"] is True and a["intelligence_prepared"] is True
    # same event sequence (minus run_id) for the intelligence seam
    assert [e for e in sync_events if e.startswith("intelligence") or e == "agent.intelligence_prepared"] == \
           [e for e in async_events if e.startswith("intelligence") or e == "agent.intelligence_prepared"]


def test_goal_brief_is_deterministic_and_model_facing():
    o = IntelligenceOrchestrator()
    ctx = IntelligenceContext(task_id="t")
    res = o.run(ctx, task=_TASK)
    brief = intelligence_goal_brief(res)
    assert "main goal:" in brief
    assert "strategy:" in brief
    # The goal brief never leaks the raw assumption as a fact.
    assert "assumptions (verify, do not treat as fact)" in brief or "assumptions" not in brief