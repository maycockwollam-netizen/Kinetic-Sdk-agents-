"""M8 — Agent-loop integration + sync/async parity for the planning engine."""

from __future__ import annotations

import pytest

from kinetic_sdk.agent import Agent, AsyncAgent
from kinetic_sdk.agent.planning_engine import AdvancedPlanner, PlanningOrchestrator
from kinetic_sdk.security.policy import PermissivePolicy
from kinetic_sdk.testing import MockLLMClient, MockTool, text_response
from kinetic_sdk.testing.async_mocks import AsyncMockLLMClient, AsyncMockTool

_TASK = "Refactor the module. Update the tests. Document the API."


def _plan_steps(agent) -> list[str]:
    if agent.task_plan is None:
        return []
    return sorted(s.step_id for s in agent.task_plan.steps)


def test_sync_agent_plans_through_advanced_engine():
    agent = Agent(
        llm=MockLLMClient([text_response("done")]),
        tools=[MockTool("work", result="ok")],
        permission_policy=PermissivePolicy(),
        task_planner=AdvancedPlanner(PlanningOrchestrator()),
    )
    agent.run(_TASK)
    assert agent.task_plan is not None
    assert len(agent.task_plan.steps) >= 3
    assert agent.task_plan.metadata.get("plan_engine") == "advanced"


@pytest.mark.asyncio
async def test_sync_and_async_advanced_planner_parity():
    sync = Agent(llm=MockLLMClient([text_response("done")]), tools=[MockTool("work", result="ok")],
                 permission_policy=PermissivePolicy(), task_planner=AdvancedPlanner(PlanningOrchestrator()))
    async_agent = AsyncAgent(llm=AsyncMockLLMClient([text_response("done")]), tools=[AsyncMockTool("work", result="ok")],
                             permission_policy=PermissivePolicy(), task_planner=AdvancedPlanner(PlanningOrchestrator()))
    sync.run(_TASK)
    await async_agent.run(_TASK)
    # identical plan structure on both runtimes
    assert _plan_steps(sync) == _plan_steps(async_agent)
    assert [s.title for s in sync.task_plan.steps] == [s.title for s in async_agent.task_plan.steps]
    assert sync.task_plan.revision == async_agent.task_plan.revision