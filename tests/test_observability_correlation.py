"""M5 observability correlation: task_id/step_id on events + journal.

When a task plan is active, every event emitted by the loop must carry the
stable ``task_id`` (in addition to ``run_id``); step-scoped ``task.*`` events
carry ``step_id``. Journal records share the same correlation id. This is
what lets an operator group a task's trace without joining on free text.
"""

from __future__ import annotations

from kinetic_sdk.agent import InMemoryJournal, StaticTaskPlanner
from kinetic_sdk.agent.agent import Agent
from kinetic_sdk.event.bus import EventBus
from kinetic_sdk.llm.client import LLMResponse, ToolCall
from kinetic_sdk.security.policy import PermissivePolicy
from kinetic_sdk.testing import MockLLMClient, MockTool, text_response


def _tool(name: str) -> LLMResponse:
    return LLMResponse(
        tool_calls=[ToolCall(id="call-" + name, name=name, arguments={})]
    )


def test_events_carry_task_id_when_a_task_plan_is_active():
    seen: list[dict] = []
    bus = EventBus()
    bus.subscribe("*", lambda e: seen.append({"type": e.type, "payload": e.payload}))
    planner = StaticTaskPlanner([("inspect", {"tool": "work"}), ("final", {"tool": "work"})])
    agent = Agent(
        llm=MockLLMClient([_tool("work"), _tool("work"), text_response("done")]),
        tools=[MockTool("work", result="ok")],
        event_bus=bus, permission_policy=PermissivePolicy(),
        task_planner=planner, journal=InMemoryJournal(),
    )
    assert agent.run("do it") == "done"
    task_id = agent.task_plan.task_id

    # Events emitted from run_started onward carry the stable task_id; the very
    # few emitted before the task plan is created (classified / plan_created)
    # cannot carry a task id they do not have yet, so we assert on the run/
    # tool/turn/step events and that task_id is ALWAYS the stable value.
    for event in seen:
        payload = event["payload"]
        if "task_id" in payload:
            assert payload["task_id"] == task_id, event
    for event in seen:
        if event["type"] in {
            "agent.run_started",
            "agent.run_finished",
            "agent.turn_started",
            "agent.tool_call_started",
            "agent.tool_call_finished",
        }:
            assert event["payload"].get("task_id") == task_id, event

    # step-scoped events carry step_id too
    step_events = [e["payload"] for e in seen if e["type"].startswith("task.step")]
    assert step_events
    assert all("step_id" in p for p in step_events)


def test_events_without_task_plan_have_no_task_id():
    seen: list[dict] = []
    bus = EventBus()
    bus.subscribe("*", lambda e: seen.append(e.payload))
    agent = Agent(
        llm=MockLLMClient([text_response("hi")]),
        event_bus=bus, permission_policy=PermissivePolicy(),
    )
    agent.run("t")
    assert "task_id" not in seen[0]
    assert "run_id" in seen[0]


def test_journal_correlation_matches_task_id():
    journal = InMemoryJournal()
    planner = StaticTaskPlanner([("inspect", {"tool": "work"})])
    agent = Agent(
        llm=MockLLMClient([_tool("work"), text_response("done")]),
        tools=[MockTool("work", result="ok")],
        permission_policy=PermissivePolicy(),
        task_planner=planner, journal=journal,
    )
    agent.run("do it")
    task_id = agent.task_plan.task_id
    entries = journal.entries()
    assert all(e.task_id == task_id for e in entries)
    kinds = [e.kind.value for e in entries]
    assert kinds == [
        "task.created",
        "task.plan_created",
        "tool.requested",
        "step.started",
        "step.completed",
        "tool.completed",
        "task.completed",
    ]