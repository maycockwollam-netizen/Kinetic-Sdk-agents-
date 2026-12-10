"""Spawning sub-agents: the delegation core.

``spawn_subagent`` builds a NEW :class:`~kinetic_sdk.agent.agent.Agent` from
a parent agent and a :class:`SubagentSpec`, following three locked design
decisions (do not "fix" these — they are deliberate):

1. **Full inheritance, no narrowing.** The sub-agent receives the parent's
   ENTIRE tool set and the SAME ``permission_policy`` object (the pattern
   "narrow controller -> executor that needs wider tools to do real work"
   must stay possible). The single deliberate difference from an exact
   copy of the parent: the sub-agent gets its OWN ``system_prompt`` from
   the spec, never the parent's.
2. **No depth cap.** Delegation is an ordinary tool, so sub-agents may
   spawn sub-sub-agents without a hard nesting limit. Runaway recursion is
   instead bounded by cost/behaviour guardrails (decision 3).
3. **Guardrails by budget + circuit breaker, not by depth.** One shared
   :class:`SpawnBudget` is threaded through the whole tree; each sub-agent
   additionally gets its OWN :class:`RepetitionCircuitBreaker`.

**How the guardrails are enforced** (without touching ``Agent.run``): the
sub-agent's LLM client is wrapped in a guard that charges every requested
tool call to the shared budget and to the per-agent breaker BEFORE the
calls execute. An exhausted budget / tripped breaker raises out of the LLM
call — a path the agent loop deliberately does not swallow — so the
sub-agent's ``run()`` fails fast instead of looping until
``max_iterations``. ``DelegateTool`` one level up converts the failure
into an error ``ToolResult``.

**Context isolation.** The sub-agent starts from a brand-new
:class:`ConversationState` (only ``spec.system_prompt``); the parent ->
child channel is exactly ONE ``task_prompt`` string, and the child ->
parent channel is exactly the final message inside :class:`DelegationResult`.
Intermediate tool calls of the sub-agent never leak into the parent's
context.
"""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable

from kinetic_sdk.agent import agent_id_for, set_agent_id
from kinetic_sdk.agent.agent import Agent
from kinetic_sdk.conversation.state import ConversationState
from kinetic_sdk.event.bus import Event
from kinetic_sdk.llm.client import LLMClient
from kinetic_sdk.subagent.budget import (
    DEFAULT_MAX_CONSECUTIVE_REPEATS,
    RepetitionCircuitBreaker,
    SpawnBudget,
)
from kinetic_sdk.subagent.exceptions import (
    BudgetExceededError,
    RepetitionLimitError,
    SubagentError,
    SubagentTimeoutError,
)
from kinetic_sdk.subagent.guard import (  # noqa: F401 - re-exports for backward compat
    BACK_PRESSURE_AT_REMAINING,
    BACK_PRESSURE_INSTRUCTION,
    _GuardedLLMClient,
    unwrap_guarded_client,
)
from kinetic_sdk.subagent.manifest import SubagentSpec

if TYPE_CHECKING:  # pragma: no cover - typing only
    from kinetic_sdk.subagent.tool import DelegateTool

logger = logging.getLogger(__name__)

#: Factory building an LLM client for a requested model name. Needed only
#: when ``SubagentSpec.model`` differs from the parent's model — the SDK
#: cannot know how to construct provider clients generically.
LLMFactory = Callable[[str], LLMClient]

#: Per-class failure handler. Given the spec that failed, the classified
#: :class:`SubagentStatus` and the raw error text, returns an OPTIONAL
#: guidance string to append to the error ``ToolResult``, or ``None`` to keep
#: the default message. Lets applications encode a policy per failure class
#: instead of matching exception types.
SubagentFailurePolicy = Callable[
    ["SubagentSpec", "SubagentStatus", str], str | None
]


def classify_subagent_error(exc: Exception) -> "SubagentStatus":
    """Map a delegation exception to a :class:`SubagentStatus`.

    Guardrails carry a precise class; anything else is a generic run error
    (provider failure, tool bug, ...). Lets a ``failure_policy`` branch on
    the failure CLASS instead of matching exception types.
    """
    if isinstance(exc, BudgetExceededError):
        return SubagentStatus.BUDGET_EXCEEDED
    if isinstance(exc, RepetitionLimitError):
        return SubagentStatus.REPETITION_LIMIT
    if isinstance(exc, SubagentTimeoutError):
        return SubagentStatus.TIMED_OUT
    return SubagentStatus.ERROR

#: ``agent_id_for`` lives in the Agent Engine (kinetic_sdk.agent.identity) and
#: is re-exported through this module for backward compatibility. Delegation
#: ids are what the audit trail records as ``parent_agent_id`` / ``agent_id``.

#: Parent-visible outcome of a sub-agent delegation. Sub-agents with a
#: ``result_schema`` may signal ``needs_more_info`` / ``out_of_scope`` by
#: emitting those literal strings as the ``status`` field of their result
#: object; the other values are assigned by ``run_subagent``.
class SubagentStatus(str, Enum):  # noqa: D101 - values are self-explanatory
    SUCCESS = "success"
    NEEDS_MORE_INFO = "needs_more_info"
    OUT_OF_SCOPE = "out_of_scope"
    ERROR = "error"
    BUDGET_EXCEEDED = "budget_exceeded"
    REPETITION_LIMIT = "repetition_limit"
    #: Set when a sub-agent did not finish within ``run_subagent(timeout=...)``.
    TIMED_OUT = "timed_out"


def _status_from_data(data: Any) -> SubagentStatus | None:
    """Return the explicit outcome a sub-agent put in its result, if any."""
    if isinstance(data, dict):
        value = data.get("status")
        if isinstance(value, str):
            for status in SubagentStatus:
                if status.value == value:
                    return status
    return None


@dataclass(frozen=True)
class DelegationResult:
    """What the parent receives after a sub-agent run: the outcome boundary.

    Attributes:
        final_message: ONLY the sub-agent's last assistant text — never the
            transcript, so intermediate tool calls cannot leak into the
            parent's context.
        agent_id: Stable id of the spawned sub-agent (matches the audit
            trail's ``agent_id``).
        status: Outcome classifier for the parent (see :class:`SubagentStatus`).
            ``success`` is the default; a sub-agent with a ``result_schema``
            may report ``needs_more_info`` / ``out_of_scope`` via the
            ``status`` field of its structured result.
        data: The parsed structured result when ``SubagentSpec.result_schema``
            was set (``None`` otherwise or when parsing failed).
        error: Failure detail when ``status`` is ``error`` / a guardrail.
    """

    final_message: str
    agent_id: str
    status: SubagentStatus = SubagentStatus.SUCCESS
    data: Any = None
    error: str | None = None





def _audit_spawn(
    parent_agent: Agent,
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
        parent_agent_id=agent_id_for(parent_agent),
        agent_id=agent_id,
        spec_name=spec.name,
        model=model,
        budget_used=budget.used,
        budget_max=budget.max_total_tool_calls,
    )


def _audit_finish(
    parent_agent: Agent,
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


def spawn_subagent(
    parent_agent: Agent,
    spec: SubagentSpec,
    budget: SpawnBudget,
    *,
    max_consecutive_repeats: int = DEFAULT_MAX_CONSECUTIVE_REPEATS,
    llm_factory: LLMFactory | None = None,
    _base_llm_override: LLMClient | None = None,
    isolate_tools: bool = False,
    context: str | None = None,
) -> Agent:
    """Build the sub-agent for *spec* (does NOT run it — see ``run_subagent``).

    Args:
        parent_agent: The agent delegating work. Its tools, permission
            policy, audit logger, event bus, hooks, classifier and context
            configuration are inherited; its conversation history and system
            prompt are NOT.
        spec: What to spawn. ``spec.system_prompt`` becomes the sub-agent's
            system message; ``spec.model`` optionally reroutes the model.
        budget: The SHARED tree budget. It is handed to the sub-agent (and,
            through the cloned ``DelegateTool`` instances, to anything the
            sub-agent spawns in turn) — never copied.
        max_consecutive_repeats: Per-agent circuit-breaker limit for the new
            sub-agent (its OWN breaker, not shared with the parent).
        llm_factory: When supplied, called with ``spec.model`` (or the
            parent's model when it is omitted) to build this sub-agent's
            client. This lets concurrent callers create one client per
            worker even when every worker inherits the same model. Without
            it, a mismatched ``spec.model`` raises :class:`SubagentError`
            rather than silently running on the parent's model.
        isolate_tools: When True, enforce the thread-safety contract for
            inherited tools: only tools declared ``thread_safe=True`` are
            shared, and tools without a ``clone_for_subagent`` implementation
            raise :class:`SubagentError` instead of being shared. When False
            (default), tools are shared as before (historical behaviour).

    Every spawn is audit-logged (``subagent_spawn``) on the parent's
    (shared) audit logger — including spawns whose run later gets blocked
    by the budget or breaker, which are paired with a ``subagent_finished``
    entry naming the outcome.
    """
    base_llm = _base_llm_override if _base_llm_override is not None else parent_agent.llm
    # Never stack guards: when a sub-agent spawns its own sub-agent (or the
    # pool/orchestrator wraps an already-guarded parent client in a
    # serialising wrapper), the client may already carry a guard. Strip those
    # layers — wrapping again would charge every call twice and would feed the
    # child's calls into the parent's circuit breaker (breakers stay per-agent).
    base_llm = unwrap_guarded_client(base_llm)
    requested_model = spec.model or getattr(base_llm, "model", None)
    if llm_factory is not None:
        if requested_model is None:
            raise SubagentError(
                f"Sub-agent {spec.name!r} cannot use llm_factory because the "
                "parent client has no model name"
            )
        base_llm = llm_factory(requested_model)
    elif spec.model is not None and spec.model != getattr(base_llm, "model", None):
        if llm_factory is None:
            raise SubagentError(
                f"Sub-agent {spec.name!r} requests model {spec.model!r}, which "
                "differs from the parent's model; pass llm_factory to build a "
                "client for it (or leave spec.model=None to inherit)"
            )
    agent_id = uuid.uuid4().hex
    guarded_llm = _GuardedLLMClient(
        base_llm,
        budget=budget,
        breaker=RepetitionCircuitBreaker(max_consecutive_repeats),
        agent_id=agent_id,
    )

    # Imported lazily: tool.py imports this module (DelegateTool ->
    # spawn_subagent), so a top-level import would be circular.
    from kinetic_sdk.subagent.tool import DelegateTool

    # Full tool inheritance (design decision 1). DelegateTools and FileTools
    # are cloned and re-bound to the SUB-agent: delegates share the tree
    # budget, while file editors share the same lock registry but get the
    # child's distinct owner id.
    #
    # Other tools are shared by default (historical behaviour). With
    # ``isolate_tools=True`` the thread-safety contract is enforced:
    # - thread_safe=True -> shared as-is
    # - implements clone_for_subagent() -> cloned per sub-agent
    # - otherwise -> raise, preventing accidental mutable-state sharing
    tools: list[Any] = []
    delegate_clones: list[DelegateTool] = []
    file_tool_clones: list[Any] = []
    from kinetic_sdk.files.tool import FileTool

    for tool in parent_agent._tools.values():  # noqa: SLF001 - intra-SDK access
        if isinstance(tool, DelegateTool):
            clone = tool._clone_for(budget)  # noqa: SLF001
            delegate_clones.append(clone)
            tools.append(clone)
        elif isinstance(tool, FileTool):
            file_clone = tool._clone_for()  # noqa: SLF001
            file_tool_clones.append(file_clone)
            tools.append(file_clone)
        elif not isolate_tools or getattr(tool, "thread_safe", False):
            # Default: share. In strict mode, only declared thread-safe tools
            # are shared.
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

    if spec.tools:
        # Single authentication layer: this sub-agent may only touch the
        # tools explicitly named in the spec; everything else inherited
        # from the parent is dropped.
        allowed = set(spec.tools)
        tools = [tool for tool in tools if getattr(tool, "name", "") in allowed]

    # Fresh context: own system prompt, no parent history (decision 1 +
    # context isolation). The parent -> child channels are the task_prompt
    # passed to run() later and, optionally, an explicit `context` string
    # seeded as the child's FIRST user message (context handoff).
    initial_messages = [{"role": "user", "content": context}] if context else []
    sub_agent = Agent(
        llm=guarded_llm,
        tools=tools,
        state=ConversationState(
            system_prompt=spec.system_prompt, messages=initial_messages
        ),
        event_bus=parent_agent.event_bus,
        classifier=parent_agent.classifier,
        max_iterations=parent_agent._max_iterations_override,  # noqa: SLF001
        context_manager=parent_agent.context_manager,
        model_context_limit=parent_agent.model_context_limit,
        permission_policy=parent_agent.permission_policy,
        audit_logger=parent_agent.audit_logger,
        # The bus is shared with the parent, whose observability logger (if
        # any) is already attached to it — attaching again would double-log.
        observability_logger=None,
        hooks=parent_agent.hooks,
    )
    for clone in delegate_clones:
        clone.bind(sub_agent)
    for clone in file_tool_clones:
        clone.bind(sub_agent)

    set_agent_id(sub_agent, agent_id)
    _audit_spawn(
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
                "parent_agent_id": agent_id_for(parent_agent),
            },
            source="subagent",
        )
    )
    return sub_agent


def run_subagent(
    parent_agent: Agent,
    spec: SubagentSpec,
    task_prompt: str,
    budget: SpawnBudget,
    *,
    max_consecutive_repeats: int = DEFAULT_MAX_CONSECUTIVE_REPEATS,
    llm_factory: LLMFactory | None = None,
    _base_llm_override: LLMClient | None = None,
    isolate_tools: bool = False,
    context: str | None = None,
    timeout: float | None = None,
) -> DelegationResult:
    """Spawn the sub-agent and run it to completion on *task_prompt*.

    Returns a :class:`DelegationResult` carrying ONLY the sub-agent's final
    message. Guardrail failures (:class:`BudgetExceededError`,
    :class:`RepetitionLimitError`, :class:`SubagentTimeoutError`) propagate to
    the caller — turning them into a ``ToolResult`` is ``DelegateTool``'s job,
    so direct callers can also handle them programmatically. Every outcome
    (completed, blocked, crashed, timed out) is written to the shared audit
    log as ``subagent_finished``.

    ``timeout`` (wall-clock seconds; ``None`` = no deadline) bounds how long
    the whole sub-agent run is allowed to take. On expiry the child is asked
    to stop cooperatively (:meth:`~kinetic_sdk.agent.agent.Agent.cancel`) and
    :class:`SubagentTimeoutError` is raised; a long in-flight LLM/tool call
    cannot be force-killed, so the abandoned worker may keep charging the
    shared budget until its own next boundary (same caveat as the
    orchestrator's batch deadline).

    The child always runs on its OWN thread rather than the caller's Python
    stack: a deep delegate->delegate->... chain therefore never hits the
    interpreter recursion limit before the shared ``budget`` trips (the tree
    can only be as deep as the budget allows). The thread is a daemon, so an
    abandoned timed-out worker never blocks interpreter exit.
    """
    sub_agent = spawn_subagent(
        parent_agent,
        spec,
        budget,
        max_consecutive_repeats=max_consecutive_repeats,
        llm_factory=llm_factory,
        _base_llm_override=_base_llm_override,
        isolate_tools=isolate_tools,
        context=context,
    )
    agent_id = agent_id_for(sub_agent)
    status = SubagentStatus.SUCCESS
    data: Any = None
    error: str | None = None

    holder: dict[str, Any] = {}
    done = threading.Event()

    def _run_child() -> None:
        try:
            if spec.result_schema:
                # Structured handoff: the child is asked to return a value
                # that matches `result_schema`; the parsed value rides back
                # in `data`.
                holder["final_message"] = sub_agent.run(
                    task_prompt, output_schema=spec.result_schema
                )
                holder["data"] = sub_agent.structured_output
            else:
                holder["final_message"] = sub_agent.run(task_prompt)
        except BaseException as exc:  # noqa: BLE001 - captured across threads
            holder["exc"] = exc
        finally:
            done.set()

    worker = threading.Thread(
        target=_run_child,
        name=f"kinetic-subagent-{spec.name}",
        daemon=True,
    )
    worker.start()
    if timeout is None:
        worker.join()
    else:
        worker.join(timeout)

    if worker.is_alive():
        # Wall-clock deadline hit. The child keeps running (Python cannot
        # kill a thread) but is asked to stop at its next boundary; its late
        # result is never collected.
        sub_agent.cancel()
        _audit_finish(
            parent_agent,
            spec,
            agent_id,
            "timed_out",
            f"did not finish within {timeout}s",
        )
        raise SubagentTimeoutError(
            f"Sub-agent {spec.name!r} did not finish within {timeout}s"
        )

    exc = holder.get("exc")
    if exc is not None:
        if isinstance(exc, BudgetExceededError):
            _audit_finish(parent_agent, spec, agent_id, "budget_exceeded", str(exc))
        elif isinstance(exc, RepetitionLimitError):
            _audit_finish(parent_agent, spec, agent_id, "repetition_limit", str(exc))
        else:
            _audit_finish(
                parent_agent, spec, agent_id, "error", f"{type(exc).__name__}: {exc}"
            )
        raise exc

    final_message = holder.get("final_message", "")
    if spec.result_schema:
        # A schema was requested but not produced (parse/validate failed
        # after the retries) — surface it as an error, not a silent success.
        data = holder.get("data")
        explicit = _status_from_data(data)
        if explicit is not None:
            status = explicit
        elif data is None:
            status = SubagentStatus.ERROR
            error = "sub-agent did not produce a result matching result_schema"

    _audit_finish(parent_agent, spec, agent_id, "completed", final_message)
    return DelegationResult(
        final_message=final_message,
        agent_id=agent_id,
        status=status,
        data=data,
        error=error,
    )
