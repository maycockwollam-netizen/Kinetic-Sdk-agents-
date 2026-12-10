"""Async bounded parallel orchestration: the async twin of ``pool.py``.

Semantics mirror the sync :mod:`kinetic_sdk.subagent.pool` exactly:
workers share ONE :class:`~kinetic_sdk.subagent.budget.SpawnBudget`, results
keep the caller's ``specs`` order, and one failing worker never blocks the
rest. The differences are mechanical:

* Workers run as asyncio tasks under a :class:`asyncio.Semaphore` instead of
  ``ThreadPoolExecutor`` threads.
* ``timeout`` is a HARD deadline: when it fires, unfinished workers are
  cancelled (never waited on) and yield ``None`` — unlike the sync pool,
  which can only abandon threads.
* Without ``llm_factory`` and with concurrency > 1, workers share the parent
  client through an asyncio lock (:class:`_AsyncSerializedLLMClient`).

``isolate_tools`` enforces the inherited-tool thread-safety contract for
concurrent workers exactly like the sync pool (see
:func:`~kinetic_sdk.subagent.pool.warn_shared_inherited_tools`).

Delegation is still only for genuinely independent work — dead code is
cheaper than a swarm (same warning as the sync pool).
"""

from __future__ import annotations

import asyncio
from typing import Any, Sequence

from kinetic_sdk.agent.async_agent import AsyncAgent
from kinetic_sdk.llm.client import AsyncLLMClient, LLMResponse, Message
from kinetic_sdk.subagent.async_delegation import (
    AsyncLLMFactory,
    run_async_subagent,
)
from kinetic_sdk.subagent.budget import SpawnBudget
from kinetic_sdk.subagent.delegation import DelegationResult
from kinetic_sdk.subagent.guard import _GuardedAsyncLLMClient
from kinetic_sdk.subagent.manifest import SubagentSpec
from kinetic_sdk.subagent.pool import (
    MapPromptFor,
    MapReduceOutcome,
    SubagentResultMerger,
    _default_merge,
    warn_shared_inherited_tools,
)


async def _unwrap_async_guard(
    client: AsyncLLMClient,
) -> AsyncLLMClient:
    """Return the underlying client, stripping any guard layers.

    Mirrors the sync ``unwrap_guarded_client`` for the async flavour used by
    the pool before wrapping workers in a serialising client (so a worker's
    fresh guard never stacks on the parent's and charges the shared budget
    twice).
    """
    if isinstance(client, _GuardedAsyncLLMClient):
        return client.inner
    return client


class _AsyncSerializedLLMClient(AsyncLLMClient):
    """Serialize concurrent calls to a shared async client.

    An async pool cannot assume a provider (or scripted mock) client is safe
    for interleaved awaited calls. When no ``llm_factory`` is given and
    concurrency > 1, every worker's spawn gets this wrapper via
    ``_base_llm_override`` so the shared client is driven one call at a time.
    """

    def __init__(self, inner: AsyncLLMClient) -> None:
        self._inner = inner
        self._lock = asyncio.Lock()
        self.model = getattr(inner, "model", "unknown")

    @property
    def inner(self) -> AsyncLLMClient:
        """The wrapped client (escape hatch + guard un-stacking)."""
        return self._inner

    async def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        async with self._lock:
            return await self._inner.chat(messages, tools=tools, system=system, **kwargs)

    async def chat_stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
        **kwargs: Any,
    ) -> Any:
        # Hold the lock for the complete stream: releasing it after creating
        # an iterator would let two workers drive a stateful stream at once.
        async with self._lock:
            async for event in self._inner.chat_stream(
                messages, tools=tools, system=system, **kwargs
            ):
                yield event


class AsyncSubagentPool:
    """Run independent specs concurrently while sharing one ``SpawnBudget``.

    Asyncio twin of :class:`~kinetic_sdk.subagent.pool.SubagentPool`.
    """

    def __init__(self, max_concurrency: int = 3) -> None:
        if not isinstance(max_concurrency, int) or max_concurrency < 1:
            raise ValueError("max_concurrency must be a positive int")
        self.max_concurrency = max_concurrency

    async def run_all(
        self,
        parent: AsyncAgent,
        specs: Sequence[SubagentSpec],
        budget: SpawnBudget,
        *,
        llm_factory: AsyncLLMFactory | None = None,
        timeout: float | None = None,
        isolate_tools: bool = False,
    ) -> list[DelegationResult | None]:
        """Run every spec with its description as the delegated task prompt.

        Returns one entry per spec, preserving ``specs`` order: a
        :class:`DelegationResult` for a successful worker, ``None`` for a
        worker that raised or did not finish before ``timeout``. ``timeout``
        is a HARD deadline — unfinished workers are cancelled, never waited
        on. Without ``llm_factory`` and with concurrency > 1, workers share
        the parent client through an asyncio lock.
        """
        if not isolate_tools:
            warn_shared_inherited_tools(parent, self.max_concurrency)

        base_llm_override: AsyncLLMClient | None = None
        if llm_factory is None and self.max_concurrency > 1:
            base_llm_override = _AsyncSerializedLLMClient(
                await _unwrap_async_guard(parent.llm)
            )

        semaphore = asyncio.Semaphore(self.max_concurrency)
        results: list[DelegationResult | None] = [None] * len(specs)

        async def _worker(index: int, spec: SubagentSpec) -> None:
            async with semaphore:
                try:
                    results[index] = await run_async_subagent(
                        parent,
                        spec,
                        spec.description,
                        budget,
                        llm_factory=llm_factory,
                        _base_llm_override=base_llm_override,
                        isolate_tools=isolate_tools,
                    )
                except Exception:  # noqa: BLE001 - isolate one failing worker
                    results[index] = None

        tasks = [
            asyncio.create_task(_worker(index, spec))
            for index, spec in enumerate(specs)
        ]
        if timeout is None:
            await asyncio.gather(*tasks)
        else:
            done, pending = await asyncio.wait(tasks, timeout=timeout)
            for unfinished in pending:
                # Hard deadline: cancel rather than wait (asyncio can).
                unfinished.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        return results


async def spawn_async_subagent_pool(
    parent: AsyncAgent,
    specs: Sequence[SubagentSpec],
    *,
    budget: SpawnBudget | None = None,
    merger: SubagentResultMerger | None = None,
    max_concurrency: int = 3,
    llm_factory: AsyncLLMFactory | None = None,
    timeout: float | None = None,
    isolate_tools: bool = False,
) -> str:
    """Run independent agents concurrently, merge the final messages.

    Async twin of :func:`~kinetic_sdk.subagent.pool.spawn_subagent_pool`.
    Without ``llm_factory``, concurrent workers serialize calls to the shared
    parent client. Workers that do not finish before ``timeout`` are
    cancelled and omitted from the merge.
    """
    budget = budget or SpawnBudget()
    pool = AsyncSubagentPool(max_concurrency=max_concurrency)
    results = await pool.run_all(
        parent,
        specs,
        budget,
        llm_factory=llm_factory,
        timeout=timeout,
        isolate_tools=isolate_tools,
    )
    merger = merger or _default_merge
    return merger.merge(results) if results else ""


async def map_reduce_async_subagents(
    parent: AsyncAgent,
    spec: SubagentSpec,
    items: Sequence[Any],
    *,
    prompt_for: MapPromptFor | None = None,
    merger: SubagentResultMerger | None = None,
    budget: SpawnBudget | None = None,
    max_concurrency: int = 3,
    llm_factory: AsyncLLMFactory | None = None,
    timeout: float | None = None,
    isolate_tools: bool = False,
) -> MapReduceOutcome:
    """Run *spec* concurrently over *items* (map) and collapse the results (reduce).

    Async twin of :func:`~kinetic_sdk.subagent.pool.map_reduce_subagents`.
    """
    budget = budget or SpawnBudget()
    if not isolate_tools:
        warn_shared_inherited_tools(parent, max_concurrency)

    base_llm_override: AsyncLLMClient | None = None
    if llm_factory is None and max_concurrency > 1:
        base_llm_override = _AsyncSerializedLLMClient(
            await _unwrap_async_guard(parent.llm)
        )

    semaphore = asyncio.Semaphore(max_concurrency)
    results: list[DelegationResult | None] = [None] * len(items)

    async def _worker(index: int, item: Any) -> None:
        async with semaphore:
            task_prompt = prompt_for(item, index) if prompt_for is not None else str(item)
            try:
                results[index] = await run_async_subagent(
                    parent,
                    spec,
                    task_prompt,
                    budget,
                    llm_factory=llm_factory,
                    _base_llm_override=base_llm_override,
                    isolate_tools=isolate_tools,
                )
            except Exception:  # noqa: BLE001 - isolate one failing worker
                results[index] = None

    tasks = [asyncio.create_task(_worker(index, item)) for index, item in enumerate(items)]
    if timeout is None:
        await asyncio.gather(*tasks)
    else:
        done, pending = await asyncio.wait(tasks, timeout=timeout)
        for unfinished in pending:
            unfinished.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

    merger = merger or _default_merge
    return MapReduceOutcome(merged=merger.merge(results), results=results)


__all__ = [
    "AsyncSubagentPool",
    "spawn_async_subagent_pool",
    "map_reduce_async_subagents",
    "warn_shared_inherited_tools",
]