"""Sync/async behavioural contract suite for the M2-M4 orchestrator additions.

Same scenario matrix replayed against BOTH runtimes and compared on public,
deterministic observables: final text, task status, step statuses, journal
kind sequence and (for effort) the forwarded ``reasoning_effort``. Mirrors
``test_agent_async_parity.py`` but for the new task/journal semantics.
"""

from __future__ import annotations

from typing import Any

import pytest

from kinetic_sdk.agent import (
    CompletionPolicy,
    InMemoryJournal,
    StaticTaskPlanner,
    TaskStatus,
)
from kinetic_sdk.agent.agent import Agent
from kinetic_sdk.agent.async_agent import AsyncAgent
from kinetic_sdk.agent.effort import AdaptiveEffortPolicy
from kinetic_sdk.event.bus import EventBus
from kinetic_sdk.llm.client import LLMResponse, ToolCall
from kinetic_sdk.security.policy import PermissivePolicy
from kinetic_sdk.testing import MockLLMClient, MockTool, text_response
from kinetic_sdk.testing.async_mocks import AsyncMockLLMClient, AsyncMockTool

pytestmark = pytest.mark.asyncio


def _tool(name: str, args: dict[str, Any] | None = None) -> LLMResponse:
    return LLMResponse(tool_calls=[ToolCall(id="call-" + name, name=name, arguments=args or {})])


async def _run_both(make_sync, make_async, scenario):
    sync_events, async_events = [], []
    sync_bus, async_bus = EventBus(), EventBus()
    sync_bus.subscribe("*", lambda e: sync_events.append(e.type))
    async_bus.subscribe("*", lambda e: async_events.append(e.type))
    sync = make_sync(sync_bus)
    async_agent = make_async(async_bus)
    sync_final = sync.run("task")
    async_final = await async_agent.run("task")
    return {
        "sync": _normalise(sync, sync_final, sync_events),
        "async": _normalise(async_agent, async_final, async_events),
    }


def _normalise(agent: Agent | AsyncAgent, final: str, events: list[str]) -> dict[str, Any]:
    return {
        "final": final,
        "events": events,
        "task_status": agent.task_plan.status.value if agent.task_plan else None,
        "steps": [
            [s.title, s.status.value]
            for s in (agent.task_plan.steps if agent.task_plan else [])
        ],
        "journal": [
            e.kind.value for e in (agent._journal_recorder.journal.entries() if agent._journal_recorder else ())
        ],
    }


async def test_task_plan_completion_contract() -> None:
    def make_sync(bus):
        return Agent(
            llm=MockLLMClient([_tool("work"), _tool("work"), text_response("done")]),
            tools=[MockTool("work", result="ok")],
            event_bus=bus, permission_policy=PermissivePolicy(),
            task_planner=StaticTaskPlanner([("a", {"tool": "work"}), ("b", {"tool": "work"})]),
            completion_policy=CompletionPolicy(), journal=InMemoryJournal(),
        )

    def make_async(bus):
        return AsyncAgent(
            llm=AsyncMockLLMClient([_tool("work"), _tool("work"), text_response("done")]),
            tools=[AsyncMockTool("work", result="ok")],
            event_bus=bus, permission_policy=PermissivePolicy(),
            task_planner=StaticTaskPlanner([("a", {"tool": "work"}), ("b", {"tool": "work"})]),
            completion_policy=CompletionPolicy(), journal=InMemoryJournal(),
        )

    result = await _run_both(make_sync, make_async, "completion")
    s, a = result["sync"], result["async"]
    assert s["final"] == a["final"] == "done"
    assert s["task_status"] == a["task_status"] == TaskStatus.COMPLETED.value
    assert s["steps"] == a["steps"] == [["a", "completed"], ["b", "completed"]]
    assert s["journal"] == a["journal"]
    assert "task.completed" in s["journal"]
    assert s["events"] == a["events"]  # identical event schema


async def test_completion_policy_rejects_incomplete_steps_consistently() -> None:
    # Steps have no tool mapping => they never complete; both runtimes refuse
    # the first final answer, retry once, then fail (completion_policy guard).
    def make_sync(bus):
        return Agent(
            llm=MockLLMClient([text_response("answer"), text_response("answer2")]),
            event_bus=bus, permission_policy=PermissivePolicy(),
            task_planner=StaticTaskPlanner(["a", "b"]),
            completion_policy=CompletionPolicy(), max_completion_retries=1,
            journal=InMemoryJournal(),
        )

    def make_async(bus):
        return AsyncAgent(
            llm=AsyncMockLLMClient([text_response("answer"), text_response("answer2")]),
            event_bus=bus, permission_policy=PermissivePolicy(),
            task_planner=StaticTaskPlanner(["a", "b"]),
            completion_policy=CompletionPolicy(), max_completion_retries=1,
            journal=InMemoryJournal(),
        )

    result = await _run_both(make_sync, make_async, "rejected")
    s, a = result["sync"], result["async"]
    assert s["task_status"] == a["task_status"] == TaskStatus.FAILED.value
    assert s["journal"] == a["journal"]
    assert "task.failed" in s["journal"]
    assert "task.completion_rejected" in s["events"]
    assert "task.completion_failed" in s["events"]
    assert s["events"] == a["events"]
    # a retry was consumed: answer2 also failed to complete -> not completed
    assert "agent.error" in a["events"]


async def test_adaptive_effort_parity() -> None:
    """PAR-1 fix: the async loop forwards the same reasoning_effort as sync."""
    effort_policy = AdaptiveEffortPolicy()  # initial=high, tool_turn=medium
    sync_llm = MockLLMClient([_tool("work"), text_response("done")], model="openai/test")
    sync = Agent(
        llm=sync_llm, tools=[MockTool("work", result="ok")],
        permission_policy=PermissivePolicy(), effort_policy=effort_policy,
    )
    async_llm = AsyncMockLLMClient([_tool("work"), text_response("done")], model="openai/test")
    async_agent = AsyncAgent(
        llm=async_llm, tools=[AsyncMockTool("work", result="ok")],
        permission_policy=PermissivePolicy(), effort_policy=effort_policy,
    )
    assert sync.run("t") == "done"
    assert await async_agent.run("t") == "done"

    sync_efforts = [c["kwargs"].get("reasoning_effort") for c in sync_llm.calls]
    async_efforts = [c["kwargs"].get("reasoning_effort") for c in async_llm.calls]
    assert sync_efforts == async_efforts == ["high", "medium"]


async def test_journal_and_step_status_parity_on_dependency_chain() -> None:
    # Step b depends on a; only a's tool marks step a; b stays pending.
    def make_sync(bus):
        return Agent(
            llm=MockLLMClient([_tool("work"), text_response("done")]),
            tools=[MockTool("work", result="ok")],
            event_bus=bus, permission_policy=PermissivePolicy(),
            task_planner=StaticTaskPlanner([("a", {"tool": "work"}), ("b", {"depends_on": (0,)})]),
            completion_policy=CompletionPolicy(require_steps=False),
        )

    def make_async(bus):
        return AsyncAgent(
            llm=AsyncMockLLMClient([_tool("work"), text_response("done")]),
            tools=[AsyncMockTool("work", result="ok")],
            event_bus=bus, permission_policy=PermissivePolicy(),
            task_planner=StaticTaskPlanner([("a", {"tool": "work"}), ("b", {"depends_on": (0,)})]),
            completion_policy=CompletionPolicy(require_steps=False),
        )

    result = await _run_both(make_sync, make_async, "chain")
    s, a = result["sync"], result["async"]
    assert s["journal"] == a["journal"]
    assert s["events"] == a["events"]
    # a completed (dep satisfied); b promoted to ready but never run
    assert s["steps"] == a["steps"]
    assert ["a", "completed"] in s["steps"] and ["b", "ready"] in s["steps"]