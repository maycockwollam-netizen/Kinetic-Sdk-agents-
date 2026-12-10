"""Async parallel orchestration + per-subagent wall-clock timeout tests.

Covers the async twin of the pool/orchestrator/batch-tool machinery and the
``timeout`` param on ``run_async_subagent``.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from kinetic_sdk.agent.async_agent import AsyncAgent
from kinetic_sdk.event.bus import EventBus
from kinetic_sdk.llm.client import LLMResponse, ToolCall
from kinetic_sdk.security.policy import PermissivePolicy
from kinetic_sdk.subagent import (
    AsyncDelegateBatchTool,
    AsyncDelegateTool,
    AsyncSubagentOrchestrator,
    AsyncSubagentPool,
    OrchestrationTask,
    SpawnBudget,
    SubagentSpec,
    SubagentStatus,
    SubagentTimeoutError,
    map_reduce_async_subagents,
    run_async_subagent,
    spawn_async_subagent_pool,
)
from kinetic_sdk.testing.async_mocks import AsyncMockLLMClient

pytestmark = pytest.mark.asyncio


def _spec(name: str, model: str | None = None) -> SubagentSpec:
    return SubagentSpec(
        name=name, system_prompt=f"You are {name}.", description=f"{name} task", model=model
    )


def _done(text: str = "done") -> LLMResponse:
    return LLMResponse(content=text, stop_reason="end_turn")


def _call_tool(name: str, arguments: dict, call_id: str = "c1") -> LLMResponse:
    return LLMResponse(tool_calls=[ToolCall(id=call_id, name=name, arguments=arguments)])


class _SlowAsyncLLM(AsyncMockLLMClient):
    """An async LLM whose turn blocks for a while before answering."""

    def __init__(self, delay: float = 0.05, text: str = "done") -> None:
        super().__init__([_done(text)])
        self._delay = delay

    async def chat(self, messages, tools=None, system=None, **kwargs):  # type: ignore[override]
        await asyncio.sleep(self._delay)
        return await super().chat(messages, tools=tools, system=system, **kwargs)


def _parent() -> AsyncAgent:
    return AsyncAgent(llm=AsyncMockLLMClient([]), permission_policy=PermissivePolicy())


async def test_run_async_subagent_timeout_raises_and_audits() -> None:
    parent = _parent()
    with pytest.raises(SubagentTimeoutError, match="did not finish"):
        await run_async_subagent(
            parent,
            _spec("slow", model="slow-model"),
            "task",
            SpawnBudget(100),
            llm_factory=lambda model: _SlowAsyncLLM(delay=0.2),
            timeout=0.02,
        )
    finishes = [
        e for e in parent.audit_logger.entries if e["event"] == "subagent_finished"
    ]
    assert [e["outcome"] for e in finishes] == ["timed_out"]


async def test_async_delegate_tool_maps_timeout_to_error_result() -> None:
    budget = SpawnBudget(100)
    delegate = AsyncDelegateTool(
        [_spec("slow", model="slow-model")],
        budget=budget,
        llm_factory=lambda model: _SlowAsyncLLM(delay=0.2),
        timeout=0.02,
    )
    parent = AsyncAgent(
        llm=AsyncMockLLMClient([]),
        tools=[delegate],
        permission_policy=PermissivePolicy(),
    )
    delegate.bind(parent)
    result = await delegate.execute_async(subagent_name="slow", task_prompt="hurry")
    assert result.is_error
    assert result.metadata["delegation_status"] == "timed_out"
    assert "timed_out" in result.error


async def test_run_async_subagent_completes_within_timeout() -> None:
    parent = _parent()
    result = await run_async_subagent(
        parent, _spec("quick"), "task", SpawnBudget(100), timeout=5.0
    )
    assert result.status is SubagentStatus.SUCCESS


async def test_async_pool_preserves_order_and_runs_concurrently() -> None:
    counter = {"n": 0}

    def factory(model: str) -> _SlowAsyncLLM:
        counter["n"] += 1
        return _SlowAsyncLLM(delay=0.04, text=f"done{counter['n']}")

    parent = _parent()
    specs = [_spec("one"), _spec("two"), _spec("three")]
    start = time.monotonic()
    results = await AsyncSubagentPool(3).run_all(
        parent, specs, SpawnBudget(), llm_factory=factory
    )
    elapsed = time.monotonic() - start
    assert [r.final_message for r in results] == ["done1", "done2", "done3"]
    # 3 workers × 0.04s truly overlapped (3 × 0.04 would be 0.12 serial).
    assert elapsed < 0.1


async def test_spawn_async_subagent_pool_merges() -> None:
    counter = {"n": 0}

    def factory(model: str) -> _SlowAsyncLLM:
        counter["n"] += 1
        return _SlowAsyncLLM(text=f"part{counter['n']}")

    parent = _parent()
    merged = await spawn_async_subagent_pool(
        parent, [_spec("one"), _spec("two")], llm_factory=factory
    )
    assert "part1" in merged and "part2" in merged


async def test_map_reduce_async_subagents() -> None:
    counter = {"n": 0}

    def factory(model: str) -> _SlowAsyncLLM:
        counter["n"] += 1
        return _SlowAsyncLLM(text=f"seen-{counter['n']}")

    parent = _parent()
    outcome = await map_reduce_async_subagents(
        parent, _spec("worker"), ["a", "b", "c"], llm_factory=factory
    )
    assert [r.final_message for r in outcome.results] == ["seen-1", "seen-2", "seen-3"]
    assert "seen-1" in outcome.merged and "seen-3" in outcome.merged


async def test_async_pool_isolate_tools_yields_failed_workers() -> None:
    from kinetic_sdk.tool import Tool, ToolResult

    class MutableTool(Tool):
        name = "mutable"
        description = "Mutable state; neither thread_safe nor cloneable."
        parameters: dict[str, object] = {"type": "object"}

        def execute(self, **params: object) -> ToolResult:
            return ToolResult(output="ok")

    parent = AsyncAgent(
        llm=AsyncMockLLMClient([]),
        tools=[MutableTool()],
        permission_policy=PermissivePolicy(),
    )
    results = await AsyncSubagentPool(2).run_all(
        parent, [_spec("a"), _spec("b")], SpawnBudget(), isolate_tools=True
    )
    # Spawning fails fast while keeping the whole batch isolated.
    assert results == [None, None]


SPECS = {
    "alpha": SubagentSpec(
        name="alpha", system_prompt="p", description="d", model="alpha-model"
    ),
    "beta": SubagentSpec(
        name="beta", system_prompt="p", description="d", model="beta-model"
    ),
}


def _text_factory(model: str) -> AsyncMockLLMClient:
    if model == "alpha-model":
        return AsyncMockLLMClient([_done("alpha done")])
    return AsyncMockLLMClient([_done("beta done")])


async def test_async_orchestrator_routes_and_preserves_order() -> None:
    orch = AsyncSubagentOrchestrator(_parent(), SPECS, max_concurrency=2)
    results = await orch.run(
        [
            OrchestrationTask(task="t1", subagent="alpha"),
            OrchestrationTask(task="t2", subagent="beta"),
            OrchestrationTask(task="t3", subagent="alpha"),
        ],
        budget=SpawnBudget(100),
        llm_factory=_text_factory,
    )
    assert [r.subagent for r in results] == ["alpha", "beta", "alpha"]
    assert all(r.success for r in results)
    assert [r.final_message for r in results] == ["alpha done", "beta done", "alpha done"]


async def test_async_orchestrator_retry_on_failure() -> None:
    state = {"spawns": 0}
    specs = {
        "flaky": SubagentSpec(
            name="flaky", system_prompt="p", description="d", model="flaky"
        )
    }

    def factory(model: str) -> AsyncMockLLMClient:
        if state["spawns"] == 0:
            state["spawns"] += 1

            async def boom(messages, tools, system):  # type: ignore[no-untyped-def]
                raise RuntimeError("transient")

            return AsyncMockLLMClient([boom])
        state["spawns"] += 1
        return AsyncMockLLMClient([_done("retried ok")])

    orch = AsyncSubagentOrchestrator(_parent(), specs, max_concurrency=1)
    results = await orch.run(
        [OrchestrationTask(task="t", subagent="flaky")],
        budget=SpawnBudget(100),
        llm_factory=factory,
        retry_on_failure=1,
    )
    assert results[0].success is True
    assert results[0].final_message == "retried ok"
    assert results[0].attempts == 2


async def test_async_orchestrator_streams_events_and_awaits_coro_subscribers() -> None:
    bus = EventBus()
    seen: list[str] = []
    started = []
    bus.subscribe("orchestrator.task_started", lambda event: seen.append(event.type))
    bus.subscribe(
        "orchestrator.task_finished", lambda event: seen.append(event.type)
    )
    bus.subscribe("orchestrator.task_started", _record_async(started))

    orch = AsyncSubagentOrchestrator(_parent(), SPECS, max_concurrency=2, event_bus=bus)
    await orch.run(
        [
            OrchestrationTask(task="t1", subagent="alpha"),
            OrchestrationTask(task="t2", subagent="beta"),
        ],
        budget=SpawnBudget(100),
        llm_factory=_text_factory,
    )
    assert seen.count("orchestrator.task_started") == 2
    assert seen.count("orchestrator.task_finished") == 2
    assert len(started) == 2  # coroutine subscribers were actually awaited


def _record_async(container: list[str]):
    async def _subscriber(event) -> None:  # type: ignore[no-untyped-def]
        container.append(event.type)

    return _subscriber


async def test_async_orchestrator_hard_deadline_returns_batch_timed_out() -> None:
    specs = {
        "slow": SubagentSpec(name="slow", system_prompt="p", description="d", model="slow")
    }
    orch = AsyncSubagentOrchestrator(_parent(), specs, max_concurrency=1)
    start = time.monotonic()
    results = await orch.run(
        [OrchestrationTask(task="t", subagent="slow")],
        budget=SpawnBudget(100),
        llm_factory=lambda model: _SlowAsyncLLM(delay=0.3),
        timeout=0.01,
    )
    assert time.monotonic() - start < 0.2  # truly cancelled, not waited on
    assert results[0].success is False
    assert "timed out" in results[0].error


async def test_async_delegate_batch_tool_end_to_end() -> None:
    counter = {"n": 0}

    def factory(model: str) -> AsyncMockLLMClient:
        counter["n"] += 1
        return AsyncMockLLMClient([_done(f"batch-part-{counter['n']}")])

    batch = AsyncDelegateBatchTool(
        [_spec("alpha"), _spec("beta")],
        budget=SpawnBudget(100),
        max_concurrency=2,
        llm_factory=factory,
    )
    parent = AsyncAgent(
        llm=AsyncMockLLMClient(
            [
                _call_tool(
                    "delegate_batch",
                    {
                        "tasks": [
                            {"task": "do one", "subagent_name": "alpha"},
                            {"task": "do two", "subagent_name": "beta"},
                        ]
                    },
                ),
                _done("parent done"),
            ]
        ),
        tools=[batch],
        permission_policy=PermissivePolicy(),
    )
    batch.bind(parent)

    assert await parent.run("batch the tasks") == "parent done"
    audit = parent.audit_logger.entries
    assert sum(1 for e in audit if e["event"] == "subagent_spawn") == 2


async def test_async_batch_tool_sync_execute_raises() -> None:
    batch = AsyncDelegateBatchTool([_spec("alpha")])
    with pytest.raises(NotImplementedError):
        batch.execute(tasks=[{"task": "x"}])


class _LoopAsyncLLM(AsyncMockLLMClient):
    """An async LLM that requests the same delegate call on every turn."""

    def __init__(self) -> None:
        super().__init__([])
        self.calls = 0
        self.model = "loop-model"

    async def chat(self, messages, tools=None, system=None, **kwargs):  # type: ignore[override]
        self.calls += 1
        return _call_tool(
            "delegate",
            {"subagent_name": "loop", "task_prompt": "again"},
            call_id=f"c{self.calls}",
        )


async def test_async_deep_delegation_chain_is_budget_bounded() -> None:
    # Each nesting level runs in its own asyncio task (wait_for), so a deep
    # recursive async chain is stopped by the budget — not by the interpreter's
    # await-stack recursion limit.
    budget = SpawnBudget(max_total_tool_calls=80)
    loop_llm = _LoopAsyncLLM()
    delegate = AsyncDelegateTool(
        [SubagentSpec(name="loop", system_prompt="delegate forever", description="loop")],
        budget=budget,
    )
    parent = AsyncAgent(
        llm=loop_llm,
        tools=[delegate],
        permission_policy=PermissivePolicy(),
        max_iterations=3,
    )
    delegate.bind(parent)
    await parent.run("start the runaway")
    spawns = [e for e in parent.audit_logger.entries if e["event"] == "subagent_spawn"]
    assert len(spawns) >= 40
    assert budget.exhausted