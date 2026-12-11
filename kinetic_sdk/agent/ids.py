"""Stable identity primitives for durable execution.

Part 5.4 of the enterprise spec draws a hard line between six identities:

* **request id** — one user-facing ``Agent.run(...)`` call;
* **task id** — one logical task (may span several runs / replans);
* **step id** — one step of a :class:`~kinetic_sdk.agent.task.TaskPlan`;
* **attempt id** — one retry/execution attempt of an operation;
* **tool execution id** — one concrete ``Tool.execute`` invocation;
* **idempotency key** — a deterministic key a *tool* may honour so a caller
  can safely re-issue an effect.

The module is pure and runtime-agnostic (no ``asyncio``/``threading``), so
both the sync and async loops reuse it. Ids are opaque strings; never derive
task/step/attempt from a model-provided value.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ExecutionIds",
    "attempt_id",
    "new_request_id",
    "new_task_id",
    "new_tool_execution_id",
    "step_id",
    "tool_execution_identity",
]

_PREFIX = "kin"


def new_request_id() -> str:
    """Fresh request id for one ``Agent.run`` call."""
    return f"{_PREFIX}-req-{uuid.uuid4().hex}"


def new_task_id() -> str:
    """Fresh task id for one logical task."""
    return f"{_PREFIX}-task-{uuid.uuid4().hex}"


def step_id(task_id: str, position: int) -> str:
    """Deterministic step id within a task (stable across replans)."""
    if position < 0:
        raise ValueError("step position must be non-negative")
    # A truncated hash keeps the id stable for the same (task, position) while
    # staying usable in logs/audit indices.
    digest = hashlib.sha1(f"{task_id}:{position}".encode("utf-8")).hexdigest()[:10]
    return f"{task_id}-step-{position}-{digest}"


def attempt_id(identifier: str, attempt: int) -> str:
    """Attempt id scoped to *identifier* (task/step/tool execution)."""
    if attempt < 0:
        raise ValueError("attempt must be non-negative")
    return f"{identifier}-attempt-{attempt}"


def new_tool_execution_id(task_id: str | None, step_id_: str | None, tool: str) -> str:
    """A fresh tool execution id; task/step ids are optional correlators."""
    task = task_id or "root"
    step = step_id_ or "loop"
    return f"{_PREFIX}-tool-{task}-{step}-{uuid.uuid4().hex[:12]}"


def tool_execution_identity(
    tool: str,
    arguments: dict[str, Any],
    request_id: str | None,
    task_id: str | None = None,
    step_id_: str | None = None,
) -> "ToolExecutionIdentity":
    """Build a deterministic idempotency key + fresh execution id for a call.

    The key deliberately does NOT include the step/task ids: a re-issued call
    after a resume must have the SAME key even if step bookkeeping differs.
    """
    payload = {
        "tool": tool,
        "arguments": arguments,
        "request_id": request_id,
    }
    raw = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    key = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return ToolExecutionIdentity(
        execution_id=new_tool_execution_id(task_id, step_id_, tool),
        idempotency_key=key,
        request_id=request_id,
        task_id=task_id,
        step_id=step_id_,
    )


@dataclass(frozen=True)
class ToolExecutionIdentity:
    """The two identities of one tool execution: agent-side + tool-side.

    Attributes:
        execution_id: Agent-owned id for correlation (journal, audit).
        idempotency_key: Deterministic key derived from (tool, arguments,
            request_id) that a write/destructive tool may honour for
            exactly-once-effect semantics.
        request_id: Owning request id (may be ``None``).
        task_id: Owning task id (may be ``None``).
        step_id: Owning step id (may be ``None``).
    """

    execution_id: str
    idempotency_key: str
    request_id: str | None = None
    task_id: str | None = None
    step_id: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "execution_id": self.execution_id,
            "idempotency_key": self.idempotency_key,
            "request_id": self.request_id,
            "task_id": self.task_id,
            "step_id": self.step_id,
        }


@dataclass(frozen=True)
class ExecutionIds:
    """Correlation bundle for one run/task, stamped once.

    Attributes:
        request_id: Fresh per ``run()`` call.
        task_id: Stable across replans of the same logical task (may be
            ``None`` when no task planner is active).
    """

    request_id: str = field(default_factory=new_request_id)
    task_id: str | None = None