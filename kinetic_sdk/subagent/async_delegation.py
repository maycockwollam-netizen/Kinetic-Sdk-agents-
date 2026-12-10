"""Async sub-agent spawning: the async twin of ``delegation.py``.

Same three locked design decisions as the sync path (full tool/policy
inheritance, no depth cap, budget + circuit breaker instead of depth),
same context-isolation rule (fresh conversation, one ``task_prompt`` in,
one final message out). Only the mechanics differ: the sub-agent is an
:class:`~kinetic_sdk.agent.async_agent.AsyncAgent`, its LLM client is
wrapped in :class:`_GuardedAsyncLLMClient`, and the run is awaited.

The guard charges every requested tool call to the SHARED tree budget and
the per-agent breaker inside ``chat()`` — the async loop re-raises out of
``_call_llm`` just like the sync one, so guardrails still fail fast, and
``AsyncDelegateTool`` one level up converts the failure into an error
``ToolResult``.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

from kinetic_sdk.agent import async_agent_id_for, set_async_agent_id
from kinetic_sdk.agent.async_agent import AsyncAgent
from kinetic_sdk.conversation.state import ConversationState
from kinetic_sdk.event.bus import Event
from kinetic_sdk.llm.client import (
    AsyncLLMClient,
    LLMClient,
)
from kinetic_sdk.subagent.budget import (
    DEFAULT_MAX_CONSECUTIVE_REPEATS,
    RepetitionCircuitBreaker,
    SpawnBudget,
)
from kinetic_sdk.subagent.delegation import (
    DelegationResult,
    SubagentStatus,
    _status_from_data,
)
from kinetic_sdk.subagent.exceptions import (
    BudgetExceededError,
    RepetitionLimitError,
    SubagentError,
    SubagentTimeoutError,
)
from kinetic_sdk.subagent.guard import (
    _GuardedAsyncLLMClient,
)
from kinetic_sdk.subagent.manifest import SubagentSpec

logger = logging.getLogger(__name__)

#: Factory building a client for ``SubagentSpec.model`` when it differs
#: from the parent's. The result may be either client flavour — AsyncAgent
#: wraps sync clients automatically.
AsyncLLMFactory = Callable[[str], AsyncLLMClient | LLMClient]

def spawn_async_subagent(
    parent_agent: AsyncAgent,
    spec: SubagentSpec,
    budget: SpawnBudget,
    *,
    max_consecutive_repeats: int = DEFAULT_MAX_CONSECUTIVE_REPEATS,
    llm_factory: AsyncLLMFactory | None = None,
    context: str | None = None,
    _base_llm_override: AsyncLLMClient | None = None,
    isolate_tools: bool = False,
) -> AsyncAgent:
    """Build the async sub-agent for *spec* (does NOT run it).

    Mirrors :func:`~kinetic_sdk.subagent.delegation.spawn_subagent`:
    inherits tools/policy/audit/bus/hooks/classifier/context from the
    parent, gets a fresh :class:`ConversationState` with the spec's own
    system prompt, is audit-logged as ``subagent_spawn``, and publishes
    ``subagent.spawned`` on the shared bus. Never stacks guards — an
    already-guarded parent client is unwrapped first (otherwise every call
    would be charged twice and the parent's breaker would see the child's
    calls).

    ``_base_llm_override`` is the async twin of the sync spawn's override —
    used by concurrent pools to hand every worker its own (lock-wrapped)
    client while keeping the worker's spec/model resolution intact.

    ``isolate_tools`` enforces the inherited-tool thread-safety contract
    (only ``thread_safe`` tools are shared, cloneable tools are cloned,
    everything else raises) — async workers execute sync tools through
    :func:`asyncio.to_thread`, which can genuinely run concurrently.
    """
    base_llm = (
        _base_llm_override
        if _base_llm_override is not None
        else parent_agent.llm
    )
    if isinstance(base_llm, _GuardedAsyncLLMClient):
        base_llm = base_llm.inner
    requested_model = spec.model or getattr(base_llm, "model", None)
    if llm_factory is not None:
        # Mirror the sync spawn: build ONE client per worker even when the
        # worker inherits the parent's model, so concurrent workers get their
        # own isolated client instead of sharing a single instance.
        if requested_model is None:
            raise SubagentError(
                f"Sub-agent {spec.name!r} cannot use llm_factory because the "
                "parent client has no model name"
            )
        built = llm_factory(requested_model)
        if not isinstance(built, AsyncLLMClient):
            from kinetic_sdk.llm.async_client import SyncToAsyncLLMClient

            built = SyncToAsyncLLMClient(built)
        base_llm = built
    elif spec.model is not None and spec.model != getattr(base_llm, "model", None):
        raise SubagentError(
            f"Sub-agent {spec.name!r} requests model {spec.model!r}, which "
            "differs from the parent's model; pass llm_factory to build a "
            "client for it (or leave spec.model=None to inherit)"
        )

    agent_id = uuid.uuid4().hex
    guarded_llm = _GuardedAsyncLLMClient(
        base_llm,
        budget=budget,
        breaker=RepetitionCircuitBreaker(max_consecutive_repeats),
        agent_id=agent_id,
    )

    # Imported lazily: async_tool.py imports this module (circular at top).
    from kinetic_sdk.subagent.async_tool import AsyncDelegateTool

    # File editors are cloned so every child has its own audit owner id while
    # retaining the exact same registry instance for cross-tree coordination.
    tools: list[Any] = []
    delegate_clones: list[AsyncDelegateTool] = []
    file_tool_clones: list[Any] = []
    from kinetic_sdk.files.tool import FileTool

    for tool in parent_agent._tools.values():  # noqa: SLF001 - intra-SDK access
        if isinstance(tool, AsyncDelegateTool):
            clone = tool._clone_for(budget)  # noqa: SLF001
            delegate_clones.append(clone)
            tools.append(clone)
        elif isinstance(tool, FileTool):
            file_clone = tool._clone_for()  # noqa: SLF001
            file_tool_clones.append(file_clone)
            tools.append(file_clone)
        elif not isolate_tools or getattr(tool, "thread_safe", False):
            # Default: share. In strict mode, only thread-safe tools are shared.
            tools.append(tool)
        else:
            try:
                tools.append(tool.clone_for_subagent())
            except NotImplementedError as exc:
                raise SubagentError(
                    f"Tool {tool.name!r} cannot be shared across sub-agents: "
                    "it has no thread_safe=True declaration and does not "
                    f"implement clone_for_subagent(). {exc}"
                ) from exc

    sub_agent = AsyncAgent(
        llm=guarded_llm,
        tools=tools,
        state=ConversationState(
            system_prompt=spec.system_prompt,
            # Context handoff: an explicit `context` string becomes the child's
            # first user message (mirror of the sync spawn).
            messages=[{"role": "user", "content": context}] if context else [],
        ),
        event_bus=parent_agent.event_bus,
        classifier=parent_agent.classifier,
        max_iterations=parent_agent._max_iterations_override,  # noqa: SLF001
        context_manager=parent_agent.context_manager,
        model_context_limit=parent_agent.model_context_limit,
        permission_policy=parent_agent.permission_policy,
        audit_logger=parent_agent.audit_logger,
        # The bus is shared with the parent, whose observability logger is
        # already attached — attaching again would double-log.
        observability_logger=None,
        hooks=parent_agent.hooks,
    )
    for clone in delegate_clones:
        clone.bind(sub_agent)
    for clone in file_tool_clones:
        clone.bind(sub_agent, owner_id=agent_id)

    set_async_agent_id(sub_agent, agent_id)
    _audit_spawn_async(
        parent_agent,
        spec,
        agent_id=agent_id,
        model=guarded_llm.model,
        budget=budget,
    )
    sub_agent.event_bus.publish(
        Event(
            type="subagent.spawned",
            payload={
                "spec_name": spec.name,
                "agent_id": agent_id,
                "parent_agent_id": async_agent_id_for(parent_agent),
            },
            source="subagent",
        )
    )
    return sub_agent


def _audit_spawn_async(
    parent_agent: AsyncAgent,
    spec: SubagentSpec,
    *,
    agent_id: str,
    model: str | None,
    budget: SpawnBudget,
) -> None:
    parent_agent.audit_logger.log_event(
        "subagent_spawn",
        spec.name,
        datetime.now(timezone.utc),
        parent_agent_id=async_agent_id_for(parent_agent),
        agent_id=agent_id,
        spec_name=spec.name,
        model=model,
        budget_used=budget.used,
        budget_max=budget.max_total_tool_calls,
    )


def _audit_finish_async(
    parent_agent: AsyncAgent,
    spec: SubagentSpec,
    agent_id: str,
    outcome: str,
    detail: str,
) -> None:
    parent_agent.audit_logger.log_event(
        "subagent_finished",
        spec.name,
        datetime.now(timezone.utc),
        agent_id=agent_id,
        spec_name=spec.name,
        outcome=outcome,
        detail=detail,
    )


async def run_async_subagent(
    parent_agent: AsyncAgent,
    spec: SubagentSpec,
    task_prompt: str,
    budget: SpawnBudget,
    *,
    max_consecutive_repeats: int = DEFAULT_MAX_CONSECUTIVE_REPEATS,
    llm_factory: AsyncLLMFactory | None = None,
    context: str | None = None,
    timeout: float | None = None,
    _base_llm_override: AsyncLLMClient | None = None,
    isolate_tools: bool = False,
) -> DelegationResult:
    """Spawn the async sub-agent and await its run to completion.

    Guardrail failures (:class:`BudgetExceededError`,
    :class:`RepetitionLimitError`, :class:`SubagentTimeoutError`) propagate
    (``AsyncDelegateTool`` maps them to error results), every outcome is
    audit-logged as ``subagent_finished`` on the shared audit logger —
    exactly like the sync path.

    ``timeout`` (wall-clock seconds; ``None`` = no deadline) bounds the whole
    run. The child always runs as its OWN asyncio task, so on expiry
    :func:`asyncio.wait_for` cancels it (cooperative at the next ``await``),
    the child is told to stop via :meth:`AsyncAgent.cancel`, and
    :class:`SubagentTimeoutError` is raised with ``subagent_finished =
    timed_out``. Running the child as a task (rather than awaiting it
    directly) also means a deep recursively-nested delegation chain never
    builds an unbounded Python await-stack before the shared budget trips.
    """
    sub_agent = spawn_async_subagent(
        parent_agent,
        spec,
        budget,
        max_consecutive_repeats=max_consecutive_repeats,
        llm_factory=llm_factory,
        context=context,
        _base_llm_override=_base_llm_override,
        isolate_tools=isolate_tools,
    )
    agent_id = async_agent_id_for(sub_agent)
    status = SubagentStatus.SUCCESS
    data: Any = None
    error: str | None = None

    async def _run_child() -> tuple[str, Any]:
        if spec.result_schema:
            final_message = await sub_agent.run(
                task_prompt, output_schema=spec.result_schema
            )
            return final_message, sub_agent.structured_output
        final_message = await sub_agent.run(task_prompt)
        return final_message, None

    try:
        # wait_for always runs the child in ITS OWN task (even with no
        # deadline), which breaks the await-stack the way a separate thread
        # breaks the sync call-stack — a deep recursive delegation chain
        # stays bounded by the shared budget instead of the interpreter.
        final_message, data = await asyncio.wait_for(_run_child(), timeout)
    except asyncio.TimeoutError as exc:
        # wait_for already cancelled the child task; ask the (possibly still
        # thread-bridged) run loop to stop at its next boundary too.
        sub_agent.cancel()
        _audit_finish_async(
            parent_agent,
            spec,
            agent_id,
            "timed_out",
            f"did not finish within {timeout}s",
        )
        raise SubagentTimeoutError(
            f"Sub-agent {spec.name!r} did not finish within {timeout}s"
        ) from exc
    except BudgetExceededError as exc:
        _audit_finish_async(parent_agent, spec, agent_id, "budget_exceeded", str(exc))
        raise
    except RepetitionLimitError as exc:
        _audit_finish_async(parent_agent, spec, agent_id, "repetition_limit", str(exc))
        raise
    except Exception as exc:  # noqa: BLE001 - audit before re-raising
        _audit_finish_async(
            parent_agent, spec, agent_id, "error", f"{type(exc).__name__}: {exc}"
        )
        raise

    if spec.result_schema:
        explicit = _status_from_data(data)
        if explicit is not None:
            status = explicit
        elif data is None:
            status = SubagentStatus.ERROR
            error = "sub-agent did not produce a result matching result_schema"

    _audit_finish_async(parent_agent, spec, agent_id, "completed", final_message)
    return DelegationResult(
        final_message=final_message,
        agent_id=agent_id,
        status=status,
        data=data,
        error=error,
    )
