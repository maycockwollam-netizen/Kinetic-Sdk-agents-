"""``AsyncDelegateBatchTool``: parallel batch delegation for AsyncAgent.

Asyncio twin of :class:`~kinetic_sdk.subagent.batch_tool.DelegateBatchTool`.
The model passes a list of self-contained tasks in ONE tool call; the tool
fans out to an :class:`~kinetic_sdk.subagent.async_pool.AsyncSubagentPool`
under one shared tree budget and returns the merged final messages. Suitable
only for genuinely independent tasks (workers must not touch the same
files).
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Iterable, Mapping

from kinetic_sdk.security.redact import redact_secrets
from kinetic_sdk.subagent.async_pool import AsyncSubagentPool
from kinetic_sdk.subagent.batch_tool import BATCH_TOOL_NAME
from kinetic_sdk.subagent.budget import SpawnBudget
from kinetic_sdk.subagent.exceptions import BudgetExceededError
from kinetic_sdk.subagent.manifest import SubagentSpec
from kinetic_sdk.tool.base import Tool, ToolResult

if TYPE_CHECKING:  # pragma: no cover - typing only
    from kinetic_sdk.agent.async_agent import AsyncAgent

logger = logging.getLogger(__name__)


class AsyncDelegateBatchTool(Tool):
    """Run several self-contained sub-agent tasks concurrently and merge (async).

    Args mirror :class:`~kinetic_sdk.subagent.batch_tool.DelegateBatchTool`
    (spec registry, shared budget, concurrency, circuit breaker, per-worker
    ``llm_factory``, ``isolate_tools``). The tool must be bound (``bind``) to
    its owning agent before use.
    """

    name = BATCH_TOOL_NAME
    # Stateless after bind() (see DelegateBatchTool.thread_safe) — safe to
    # share one instance across concurrent async sub-agents.
    thread_safe = True

    def __init__(
        self,
        subagents: Mapping[str, SubagentSpec] | Iterable[SubagentSpec],
        budget: SpawnBudget | None = None,
        *,
        max_concurrency: int = 3,
        max_consecutive_repeats: int = 3,
        llm_factory: Any | None = None,
        isolate_tools: bool = False,
    ) -> None:
        if isinstance(subagents, Mapping):
            specs = dict(subagents)
        else:
            specs = {spec.name: spec for spec in subagents}
        for key, spec in specs.items():
            if not isinstance(spec, SubagentSpec):
                raise TypeError(
                    f"AsyncDelegateBatchTool registry values must be "
                    f"SubagentSpec, got {type(spec).__name__} for {key!r}"
                )
            if key != spec.name:
                raise ValueError(
                    f"Registry key {key!r} does not match spec name {spec.name!r}"
                )
        self._specs = specs
        self.budget = budget if budget is not None else SpawnBudget()
        self._max_concurrency = max_concurrency
        self._max_consecutive_repeats = max_consecutive_repeats
        self._llm_factory = llm_factory
        self._isolate_tools = isolate_tools
        self._parent: AsyncAgent | None = None

        catalogue = "\n".join(
            f"- {spec.name}: {spec.description or '(no description)'}"
            for spec in sorted(self._specs.values(), key=lambda s: s.name)
        )
        self.description = (
            "Delegate MULTIPLE independent tasks to registered sub-agents running "
            "in PARALLEL. Each task is self-contained (paths, constraints — workers "
            "see nothing else). Workers must NOT touch the same files. Returns the "
            "merged final messages.\n"
            f"Available sub-agents:\n{catalogue}"
        )
        self.parameters: dict[str, Any] = {
            "type": "object",
            "properties": {
                "tasks": {
                    "type": "array",
                    "description": "List of independent tasks to run in parallel.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "task": {
                                "type": "string",
                                "description": "Self-contained instructions for this worker.",
                            },
                            "subagent_name": {
                                "type": "string",
                                "enum": sorted(specs),
                            },
                        },
                        "required": ["task"],
                    },
                }
            },
            "required": ["tasks"],
        }

    def bind(self, agent: "AsyncAgent") -> None:
        """Bind this tool to its owning agent."""
        self._parent = agent

    def execute(self, **_: object) -> ToolResult:
        # Async-only tool (same convention as AsyncDelegateTool): the async
        # agent loop always calls execute_async.
        raise NotImplementedError(
            "AsyncDelegateBatchTool is async-only; the AsyncAgent loop calls "
            "execute_async()"
        )

    async def execute_async(  # type: ignore[override]
        self, tasks: list[dict[str, Any]], **_: object
    ) -> ToolResult:
        """Fan *tasks* out to the async pool, then merge their final messages."""
        if not isinstance(tasks, list) or not tasks:
            return ToolResult(error="delegate_batch requires a non-empty 'tasks' list")
        if self._parent is None:
            return ToolResult(
                error="AsyncDelegateBatchTool is not bound to an agent; call bind() first"
            )

        specs: list[SubagentSpec] = []
        for index, entry in enumerate(tasks):
            if not isinstance(entry, dict):
                return ToolResult(error=f"tasks[{index}] must be an object")
            task = entry.get("task")
            if not isinstance(task, str) or not task.strip():
                return ToolResult(error=f"tasks[{index}].task must be a non-empty string")
            name = entry.get("subagent_name")
            if name is None:
                if len(self._specs) == 1:
                    name = next(iter(self._specs))
                else:
                    return ToolResult(
                        error=(
                            "tasks[i].subagent_name is required when more than one "
                            "sub-agent is registered"
                        )
                    )
            if name not in self._specs:
                return ToolResult(error=f"unknown sub-agent {name!r}")
            base = self._specs[name]
            # The pool uses spec.description as the per-worker task prompt.
            specs.append(replace(base, description=task))

        try:
            pool = AsyncSubagentPool(max_concurrency=self._max_concurrency)
            results = await pool.run_all(
                self._parent,
                specs,
                self.budget,
                llm_factory=self._llm_factory,
                isolate_tools=self._isolate_tools,
            )
        except BudgetExceededError as exc:
            return ToolResult(error=f"delegate_batch aborted: {exc}")
        except Exception as exc:  # noqa: BLE001 - surface as tool error
            logger.exception("delegate_batch failed")
            return ToolResult(error=f"delegate_batch failed: {exc}")

        sections: list[str] = []
        for index, (entry, result) in enumerate(zip(tasks, results)):
            if result is None:
                # The pool swallowed a worker exception; keep the batch going
                # but omit the failed worker's section.
                continue
            label = entry.get("subagent_name") or f"task {index + 1}"
            sections.append(f"## {label}\n{redact_secrets(result.final_message)}")
        output = "\n\n".join(sections)
        return ToolResult(
            output=output,
            metadata={
                "count": len(results),
                "subagents": [spec.name for spec in specs],
            },
        )


__all__ = ["AsyncDelegateBatchTool"]