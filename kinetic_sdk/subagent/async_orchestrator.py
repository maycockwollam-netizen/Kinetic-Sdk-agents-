"""Async task-dispatching orchestrator: the async twin of ``orchestrator.py``.

Mirrors :class:`~kinetic_sdk.subagent.orchestrator.SubagentOrchestrator`
for :class:`~kinetic_sdk.agent.async_agent.AsyncAgent`: the parent hands a
LIST of work items, each routed to a NAMED spec, workers run concurrently
under ONE shared :class:`~kinetic_sdk.subagent.budget.SpawnBudget`, per-task
outcomes are reported in input order with streaming events and bounded
retry. The mechanics are the async ones:

* workers are asyncio tasks under a :class:`asyncio.Semaphore` (no thread
  pool), and ``timeout`` is a HARD deadline — unfinished workers are
  cancelled rather than abandoned;
* lifecycle events are published through ``EventBus.publish_async`` so
  coroutine subscribers are awaited.

Same "only delegate genuinely independent work" caveat as the sync twin.
"""

from __future__ import annotations

import asyncio
from typing import Any, Mapping, Sequence

from kinetic_sdk.agent.async_agent import AsyncAgent
from kinetic_sdk.event.bus import Event, EventBus
from kinetic_sdk.subagent.async_delegation import AsyncLLMFactory, run_async_subagent
from kinetic_sdk.subagent.async_pool import (
    _AsyncSerializedLLMClient,
    _unwrap_async_guard,
)
from kinetic_sdk.subagent.budget import SpawnBudget
from kinetic_sdk.subagent.manifest import SubagentSpec
from kinetic_sdk.subagent.orchestrator import (
    OrchestrationResult,
    OrchestrationTask,
)
from kinetic_sdk.subagent.pool import warn_shared_inherited_tools


class AsyncSubagentOrchestrator:
    """Route a batch of work items to named sub-agents, concurrently (async).

    Args mirror :class:`~kinetic_sdk.subagent.orchestrator.SubagentOrchestrator`
    (constructor arguments and the ``run`` kwargs are the same); only the
    ``run`` call is awaited.
    """

    def __init__(
        self,
        parent: AsyncAgent,
        specs: Mapping[str, SubagentSpec],
        *,
        max_concurrency: int = 3,
        event_bus: EventBus | None = None,
    ) -> None:
        if not isinstance(max_concurrency, int) or max_concurrency < 1:
            raise ValueError("max_concurrency must be a positive int")
        if not specs:
            raise ValueError("at least one sub-agent spec is required")
        self.parent = parent
        self.specs = dict(specs)
        self.max_concurrency = max_concurrency
        self.event_bus = event_bus

    async def run(
        self,
        tasks: Sequence[OrchestrationTask],
        *,
        budget: SpawnBudget | None = None,
        llm_factory: AsyncLLMFactory | None = None,
        retry_on_failure: int = 0,
        timeout: float | None = None,
        isolate_tools: bool = False,
    ) -> list[OrchestrationResult]:
        """Dispatch *tasks* (each naming its spec) and return per-task results.

        Returns results in the caller's *tasks* order. Entries for tasks that
        did not succeed carry ``success=False`` and an ``error``; other tasks
        are unaffected (failure isolation). When ``retry_on_failure`` >= 1, a
        failed task is re-dispatched once to the SAME spec; ``attempts`` then
        reflects the number of worker invocations.

        ``timeout`` is a HARD deadline: when it fires, unfinished workers are
        cancelled and yield a failed ``"batch timed out"`` result — ``run``
        returns without waiting for them (unlike the sync orchestrator, an
        asyncio worker CAN be truly cancelled).

        ``budget`` caps the whole batch; ``None`` creates an unlimited
        default. ``llm_factory`` builds a client per worker. ``isolate_tools``
        enforces the inherited-tool thread-safety contract for concurrent
        workers (see :class:`~kinetic_sdk.subagent.pool.SubagentPool.run_all`).
        """
        budget = budget if budget is not None else SpawnBudget()
        for task in tasks:
            if task.subagent not in self.specs:
                raise ValueError(
                    f"unknown sub-agent {task.subagent!r} "
                    f"(registered: {sorted(self.specs)})"
                )
        if not isolate_tools:
            warn_shared_inherited_tools(self.parent, self.max_concurrency)

        base_llm_override = None
        if llm_factory is None and self.max_concurrency > 1:
            base_llm_override = _AsyncSerializedLLMClient(
                await _unwrap_async_guard(self.parent.llm)
            )

        results: dict[int, OrchestrationResult] = {}
        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def _attempt(
            index: int,
            task: OrchestrationTask,
            *,
            is_retry: bool,
        ) -> tuple[int, bool, str, str | None, str | None]:
            if not is_retry:
                await self._emit_async(
                    "orchestrator.task_started",
                    {
                        "index": index,
                        "subagent": task.subagent,
                        "task": task.task,
                        "attempt": 1,
                    },
                )
            else:
                await self._emit_async(
                    "orchestrator.task_retry",
                    {"index": index, "subagent": task.subagent, "task": task.task},
                )
            spec = self.specs[task.subagent]
            try:
                result = await run_async_subagent(
                    self.parent,
                    spec,
                    task.task,
                    budget,
                    llm_factory=llm_factory,
                    _base_llm_override=base_llm_override,
                    isolate_tools=isolate_tools,
                )
                return 1, True, result.final_message, None, result.agent_id
            except Exception as exc:  # noqa: BLE001 - isolation: one failure is not fatal
                return 1, False, "", f"{type(exc).__name__}: {exc}", None

        async def _worker(index: int, task: OrchestrationTask) -> None:
            async with semaphore:
                attempts, success, final, error, agent_id = await _attempt(
                    index, task, is_retry=False
                )
                if not success and max(retry_on_failure, 0) >= 1:
                    # One retry, same spec, then give up.
                    a2, s2, f2, e2, retry_agent_id = await _attempt(
                        index, task, is_retry=True
                    )
                    attempts, success, final, error = attempts + a2, s2, f2, e2
                    agent_id = retry_agent_id
                await self._emit_async(
                    "orchestrator.task_finished",
                    {
                        "index": index,
                        "subagent": task.subagent,
                        "task": task.task,
                        "success": success,
                        "error": None if success else error,
                    },
                )
                results[index] = OrchestrationResult(
                    task=task,
                    success=success,
                    final_message=final,
                    error=None if success else error,
                    agent_id=agent_id,
                    attempts=attempts,
                )

        worker_tasks = [
            asyncio.create_task(_worker(index, task))
            for index, task in enumerate(tasks)
        ]
        if timeout is None:
            await asyncio.gather(*worker_tasks)
        else:
            _, pending = await asyncio.wait(worker_tasks, timeout=timeout)
            for unfinished in pending:
                unfinished.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

        for index, task in enumerate(tasks):
            if index not in results:
                await self._emit_async(
                    "orchestrator.task_finished",
                    {
                        "index": index,
                        "subagent": task.subagent,
                        "task": task.task,
                        "success": False,
                        "error": "batch timed out",
                    },
                )
                results[index] = OrchestrationResult(
                    task=task, success=False, error="batch timed out", attempts=1
                )
        return [results[i] for i in range(len(tasks))]

    async def _emit_async(self, event_type: str, payload: dict[str, Any]) -> None:
        if self.event_bus is None:
            return
        await self.event_bus.publish_async(
            Event(type=event_type, payload=payload, source="subagent")
        )


__all__ = ["AsyncSubagentOrchestrator"]