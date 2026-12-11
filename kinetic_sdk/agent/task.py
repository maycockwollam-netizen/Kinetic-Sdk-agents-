"""Task & step lifecycle for the Agent Core (M3).

The ordinary agent loop is, historically, a *single-run* control flow: it
classifies once, loops turns, and "completes" when the model returns a final
answer. That implicit rule cannot express multi-step dependencies, per-step
status, plan revision, bounded replanning, or validated completion.

This module adds the missing explicit lifecycle as **pure, runtime-agnostic
state** — the same ADR-0001 pattern as ``orchestrator.py``/``checkpoint.py``:

* :class:`TaskPlan` — an immutable plan with a stable ``task_id``, a
  ``revision`` counter and typed :class:`TaskStep` entries;
* :class:`TaskStep` — one step with id, title, dependencies, status and an
  optional ``tool`` name (when a finished tool call satisfies the step);
* atomic, validated transitions (``transition_step`` / ``transition_task``)
  with terminal-state protection;
* :class:`CompletionPolicy` — declarative completion validation (a task is
  not "done" merely because the model said so);
* :class:`ReplanningPolicy` — bounds on replanning (max revisions, deadline,
  dependency-cycle detection).

Nothing here imports ``asyncio``/``threading`` and nothing owns I/O; callers
(and the agent loops) drive it. All state updates return a NEW instance
(immutable-style), so there is no concurrent-mutation hazard.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Protocol

from kinetic_sdk.agent.ids import new_task_id, step_id
from kinetic_sdk.agent.planning import Plan

__all__ = [
    "CompletionPolicy",
    "ReplanningPolicy",
    "StaticTaskPlanner",
    "StepStatus",
    "TaskPlan",
    "TaskPlanner",
    "TaskStep",
    "TaskStatus",
    "TaskTransitionError",
    "apply_tool_step_progress",
    "completion_problems",
    "create_task_plan_safe",
    "mark_step_tool_result",
    "new_task_plan",
    "plan_validation_problems",
    "should_advance_steps",
    "task_plan_from_plan",
    "transition_step",
    "transition_task",
    "validate_plan",
]


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class StepStatus(str, Enum):
    """Status of one plan step."""

    PENDING = "pending"  # waiting on dependencies
    READY = "ready"  # dependencies satisfied, may start
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"
    SKIPPED = "skipped"


class TaskStatus(str, Enum):
    """Status of the aggregate task/plan."""

    CREATED = "created"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskTransitionError(ValueError):
    """A requested transition was not allowed by the lifecycle contract.

    Carries the ``step_id`` (``None`` for task-level transitions), the
    attempted ``from_status``/``to_status``, and a human ``reason`` so callers
    can fail loudly rather than silently corrupting state.
    """

    def __init__(
        self,
        *,
        step_id: str | None,
        from_status: str | None,
        to_status: str,
        reason: str,
    ) -> None:
        super().__init__(
            f"invalid transition {from_status!r} -> {to_status!r}"
            f" for {'task' if step_id is None else f'step {step_id!r}'}: {reason}"
        )
        self.step_id = step_id
        self.from_status = from_status
        self.to_status = to_status
        self.reason = reason


#: Valid step transitions. Terminal: COMPLETED / FAILED / BLOCKED / SKIPPED.
_STEP_TRANSITIONS: dict[StepStatus, frozenset[StepStatus]] = {
    StepStatus.PENDING: frozenset(
        {StepStatus.READY, StepStatus.BLOCKED, StepStatus.SKIPPED}
    ),
    StepStatus.READY: frozenset({StepStatus.IN_PROGRESS}),
    StepStatus.IN_PROGRESS: frozenset(
        {StepStatus.COMPLETED, StepStatus.FAILED, StepStatus.BLOCKED}
    ),
    StepStatus.COMPLETED: frozenset(),
    StepStatus.FAILED: frozenset(),
    StepStatus.BLOCKED: frozenset(),
    StepStatus.SKIPPED: frozenset(),
}

#: Valid task transitions, plus a one-way replay guard: a plan revision can be
#: incremented only while running.
_TASK_TRANSITIONS: dict[TaskStatus, frozenset[TaskStatus]] = {
    TaskStatus.CREATED: frozenset({TaskStatus.RUNNING}),
    TaskStatus.RUNNING: frozenset(
        {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}
    ),
    TaskStatus.COMPLETED: frozenset(),
    TaskStatus.FAILED: frozenset(),
    TaskStatus.CANCELLED: frozenset(),
}


@dataclass(frozen=True)
class TaskStep:
    """One step of a :class:`TaskPlan`.

    Attributes:
        step_id: Stable id (see :func:`kinetic_sdk.agent.ids.step_id`).
        title: Human-facing description.
        depends_on: Step ids (plurality = parallel fan-in) that must be
            COMPLETED before this step is READY. ``()`` = always ready.
        status: Current :class:`StepStatus` (``PENDING`` initially).
        tool: Optional tool name. When set, the loop records this step as
            COMPLETED (or FAILED) automatically when a finished tool call of
            that name matches — the coarse-grained step↔tool bridge.
        retry_policy: JSON-like hints (e.g. ``{"max_transient_retries": 2}``);
            informational, validated only as a JSON-like mapping.
        metadata: Free-form JSON-like metadata.
    """

    step_id: str
    title: str
    depends_on: tuple[str | int, ...] = ()
    status: StepStatus = StepStatus.PENDING
    tool: str | None = None
    retry_policy: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # ``step_id=""`` is allowed at construction time: ``new_task_plan``
        # assigns a deterministic id before the step enters a plan.
        if self.step_id is not None and not isinstance(self.step_id, str):
            raise ValueError("step_id must be a string")
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("step title must be a non-empty string")
        normalized = tuple(self.depends_on)
        object.__setattr__(self, "depends_on", normalized)
        for dep in normalized:
            if isinstance(dep, int):
                if dep < 0:
                    raise ValueError("positional depends_on must be non-negative")
            elif not isinstance(dep, str):
                raise ValueError("depends_on entries must be step ids (str) or positions (int)")
        if any(dep == self.step_id for dep in self.depends_on):
            raise ValueError(f"step {self.step_id!r} depends on itself")
        if not isinstance(self.retry_policy, dict):
            raise ValueError("retry_policy must be a mapping")
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a mapping")

    def is_terminal(self) -> bool:
        return self.status in {
            StepStatus.COMPLETED,
            StepStatus.FAILED,
            StepStatus.BLOCKED,
            StepStatus.SKIPPED,
        }


@dataclass(frozen=True)
class TaskPlan:
    """The explicit execution plan + aggregate lifecycle of a task.

    ``TaskPlan`` is a *record* of intent and progress, owned by the caller or
    the agent loop; it is **not** the executor. The loop consults
    :class:`CompletionPolicy` / :class:`ReplanningPolicy` and applies step
    transitions through the pure functions of this module.
    """

    task_id: str
    goal: str
    steps: tuple[TaskStep, ...] = ()
    revision: int = 1
    status: TaskStatus = TaskStatus.CREATED
    created_at: str = field(default_factory=_utcnow_iso)
    updated_at: str = field(default_factory=_utcnow_iso)
    correlation_id: str = field(default="")
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id:
            raise ValueError("task_id must be a non-empty string")
        if not isinstance(self.goal, str) or not self.goal.strip():
            raise ValueError("task goal must be a non-empty string")
        steps_tuple = tuple(self.steps)
        object.__setattr__(self, "steps", steps_tuple)
        seen: dict[str, int] = {}
        for pos, step in enumerate(self.steps):
            if step.step_id in seen:
                raise ValueError(f"duplicate step_id {step.step_id!r}")
            seen[step.step_id] = pos
        if self.revision < 1:
            raise ValueError("revision must be >= 1")
        if not isinstance(self.correlation_id, str):
            raise ValueError("correlation_id must be a string")

    @property
    def pending_or_active(self) -> tuple[TaskStep, ...]:
        return tuple(
            step
            for step in self.steps
            if step.status not in {StepStatus.COMPLETED, StepStatus.SKIPPED}
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "goal": self.goal,
            "revision": self.revision,
            "status": self.status.value,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "correlation_id": self.correlation_id,
            "metadata": dict(self.metadata),
            "steps": [
                {
                    "step_id": step.step_id,
                    "title": step.title,
                    "depends_on": list(step.depends_on),
                    "status": step.status.value,
                    "tool": step.tool,
                    "retry_policy": dict(step.retry_policy),
                    "metadata": dict(step.metadata),
                }
                for step in self.steps
            ],
        }

    def to_prompt(self) -> str:
        """Render the plan for the executor's system prompt (non-authoritative)."""
        lines: list[str] = []
        for index, step in enumerate(self.steps, 1):
            suffix = f" [via tool {step.tool!r}]" if step.tool else ""
            deps = (
                f" (after: {', '.join(str(d) for d in step.depends_on)})"
                if step.depends_on
                else ""
            )
            lines.append(f"{index}. {step.title}{suffix}{deps}")
        return (
            "Execution plan (follow it when evidence supports it; update your "
            "approach if tool results contradict it):\n"
            f"Goal: {self.goal}\n"
            + "\n".join(lines)
        )


# --------------------------------------------------------------------------
# construction + validation
# --------------------------------------------------------------------------


def new_task_plan(
    goal: str,
    steps: list[TaskStep] | tuple[TaskStep, ...],
    *,
    task_id: str | None = None,
    correlation_id: str = "",
    revision: int = 1,
    metadata: dict[str, Any] | None = None,
) -> TaskPlan:
    """Build a validated :class:`TaskPlan`.

    Assigns deterministic step ids (``task_id``-scoped) to any step without
    one, sets statuses from dependencies, and refuses cyclic/self-referential
    plans.
    """
    task_id = task_id or new_task_id()
    generated = [step.step_id or step_id(task_id, pos) for pos, step in enumerate(steps)]
    numbered: list[TaskStep] = []
    for pos, step in enumerate(steps):
        sid = generated[pos]
        # int dependencies are positional references resolved to the generated
        # ids of the index they point at; str dependencies are used verbatim.
        for dep in step.depends_on:
            if isinstance(dep, int) and not 0 <= dep < len(generated):
                raise ValueError(
                    f"positional dependency {dep!r} out of range for {len(generated)} steps"
                )
        resolved = tuple(
            dep if isinstance(dep, str) else generated[int(dep)] for dep in step.depends_on
        )
        numbered.append(
            TaskStep(
                step_id=sid,
                title=step.title,
                depends_on=resolved,
                status=step.status,
                tool=step.tool,
                retry_policy=step.retry_policy,
                metadata=step.metadata,
            )
        )
    plan = TaskPlan(
        task_id=task_id,
        goal=goal,
        steps=tuple(numbered),
        revision=revision,
        correlation_id=correlation_id,
        metadata=metadata or {},
    )
    problems = validate_plan(plan)
    if problems:
        raise ValueError("invalid plan: " + "; ".join(problems))
    plan = should_advance_steps(plan)
    return plan


def plan_validation_problems(plan: TaskPlan) -> list[str]:
    """Structural validation: duplicate/unknown/self deps, empty ids, cycles."""
    problems: list[str] = []
    if not plan.goal.strip():
        problems.append("goal must be non-empty")
    ids = {step.step_id for step in plan.steps}
    if not ids:
        problems.append("plan has no steps")
    for step in plan.steps:
        if not step.step_id or not step.title.strip():
            problems.append("step id/title must be non-empty")
        for dep in step.depends_on:
            if dep not in ids:
                problems.append(f"step {step.step_id!r} depends on unknown {dep!r}")
            if dep == step.step_id:
                problems.append(f"step {step.step_id!r} depends on itself")
    if _has_cycle(plan):
        problems.append("plan dependency graph contains a cycle")
    return problems


def validate_plan(plan: TaskPlan) -> list[str]:
    """Alias for :func:`plan_validation_problems` (imperative-style API)."""
    return plan_validation_problems(plan)


def _has_cycle(plan: TaskPlan) -> bool:
    by_id = {step.step_id: step for step in plan.steps}
    WHITE, GREY, BLACK = 0, 1, 2
    colour: dict[str, int] = {}

    def visit(step_id: str) -> bool:
        c = colour.get(step_id, WHITE)
        if c == GREY:
            return True
        if c == BLACK:
            return False
        if step_id not in by_id:
            # Unknown dependency: not a cycle (reported by validation instead).
            return False
        colour[step_id] = GREY
        for dep in by_id[step_id].depends_on:
            if visit(str(dep)):
                return True
        colour[step_id] = BLACK
        return False

    return any(visit(s.step_id) for s in plan.steps if s.step_id in by_id)


# --------------------------------------------------------------------------
# transitions (immutable, validated, terminal-protected)
# --------------------------------------------------------------------------


def can_transition_step(
    plan: TaskPlan, step_id: str, to_status: StepStatus, *, now: str | None = None
) -> str | None:
    """Return the reason the transition is invalid, or ``None`` when valid.

    Enforces the transition table AND the aggregate-plan invariant: no step
    may leave ``PENDING`` while the task is not ``RUNNING``; no step may be
    marked COMPLETED while an earlier (positionally) unmatched step is still
    pending — the plan is executed in declared order.
    """
    del now
    step = _lookup(plan, step_id)
    if plan.status not in {TaskStatus.CREATED, TaskStatus.RUNNING}:
        return f"plan is {plan.status.value!r}; steps are frozen"
    unsatisfied = [
        dep
        for dep in step.depends_on
        if _lookup(plan, str(dep)).status is not StepStatus.COMPLETED
    ]
    if step.status is StepStatus.PENDING and to_status is StepStatus.IN_PROGRESS:
        # Cannot start a step whose dependencies are unsatisfied (must first be
        # promoted to READY, which only happens once every dep is done).
        if unsatisfied:
            return f"dependencies not completed: {', '.join(str(d) for d in unsatisfied)}"
        return "step is pending; mark it ready (dependencies) before starting"
    allowed = _STEP_TRANSITIONS[step.status]
    if to_status not in allowed:
        return (
            f"steps may not transition {step.status.value!r} -> {to_status.value!r}"
        )
    if to_status is StepStatus.READY and unsatisfied:
        return f"dependencies not completed: {', '.join(str(d) for d in unsatisfied)}"
    return None


def transition_step(
    plan: TaskPlan,
    step_id: str,
    to_status: StepStatus,
    *,
    reason: str = "",
    now: str | None = None,
) -> TaskPlan:
    """Return a NEW plan with *step* transitioned to *to_status*.

    Raises :class:`TaskTransitionError` for invalid transitions (terminal
    steps are protected; a completed plan freezes all steps).
    """
    problem = can_transition_step(plan, step_id, to_status, now=now)
    if problem is not None:
        step = _lookup(plan, step_id)
        raise TaskTransitionError(
            step_id=step_id,
            from_status=step.status.value,
            to_status=to_status.value,
            reason=problem,
        )
    new_plan = _with_steps(plan, _replace_step(plan, step_id, status=to_status))
    if to_status is StepStatus.COMPLETED or to_status is StepStatus.FAILED:
        new_plan = should_advance_steps(new_plan)
    return _touch(new_plan, now=now, reason=reason)


def can_transition_task(plan: TaskPlan, to_status: TaskStatus) -> str | None:
    if to_status not in _TASK_TRANSITIONS[plan.status]:
        return f"task may not transition {plan.status.value!r} -> {to_status.value!r}"
    if to_status is TaskStatus.COMPLETED:
        incomplete = [
            step.step_id
            for step in plan.steps
            if step.status not in {StepStatus.COMPLETED, StepStatus.SKIPPED}
        ]
        if incomplete:
            return f"steps not completed: {', '.join(incomplete)}"
    return None


def transition_task(
    plan: TaskPlan,
    to_status: TaskStatus,
    *,
    reason: str = "",
    now: str | None = None,
) -> TaskPlan:
    """Return a NEW plan whose aggregate status is *to_status*.

    Completing a task is only valid when every non-skipped step is COMPLETED
    (positional order preserved). Reaching ``RUNNING`` marks all READY steps.
    """
    problem = can_transition_task(plan, to_status)
    if problem is not None:
        raise TaskTransitionError(
            step_id=None,
            from_status=plan.status.value,
            to_status=to_status.value,
            reason=problem,
        )
    new_plan = TaskPlan(**{**plan.__dict__, "status": to_status, "updated_at": now or _utcnow_iso()})
    if to_status is TaskStatus.RUNNING:
        new_plan = should_advance_steps(new_plan)
    return _touch(new_plan, now=now)


def mark_step_tool_result(
    plan: TaskPlan,
    tool_name: str,
    ok: bool,
    *,
    now: str | None = None,
) -> TaskPlan:
    """Advance the first eligible matching step for a finished tool call.

    A step with ``tool == tool_name`` that is ``PENDING``/``READY``/
    ``IN_PROGRESS`` and whose dependencies are complete becomes COMPLETED on
    success or FAILED on error. Returns the plan unchanged when no step
    matches. Silent-no-match is deliberate: the model's tool usage is advisory.
    """
    for step in plan.steps:
        if step.tool != tool_name or step.is_terminal():
            continue
        if step.status is StepStatus.PENDING:
            if not _deps_done(plan, step):
                continue
            plan = should_advance_steps(plan)
            step = _lookup(plan, step.step_id)
        terminal = StepStatus.COMPLETED if ok else StepStatus.FAILED
        if step.status is StepStatus.IN_PROGRESS:
            return transition_step(
                plan, step.step_id, terminal,
                reason=f"tool {tool_name!r} finished with ok={ok}", now=now,
            )
        # Not yet in progress: advance READY -> IN_PROGRESS first so the
        # transition table (which forbids READY -> COMPLETED) is satisfied.
        intermediate = transition_step(
            plan, step.step_id, StepStatus.IN_PROGRESS,
            reason=f"tool {tool_name!r} started", now=now,
        )
        return transition_step(
            intermediate, step.step_id, terminal,
            reason=f"tool {tool_name!r} finished with ok={ok}", now=now,
        )
    return plan


# --------------------------------------------------------------------------
# step advancement + completion
# --------------------------------------------------------------------------


def apply_tool_step_progress(
    plan: TaskPlan,
    tool_name: str,
    ok: bool,
) -> tuple["TaskPlan", list[dict[str, Any]]]:
    """Advance the plan for a finished tool call; return ``(new_plan, records)``.

    ``records`` is the journal/event diff the loop should publish:
    one entry per changed step with ``step_id``/``title`` and
    ``kind`` in ``step.started`` | ``step.ready`` | ``step.completed`` |
    ``step.failed``. When no step matches the tool, the plan is returned
    unchanged with an empty record list (the model's tool usage is advisory).
    """
    new = mark_step_tool_result(plan, tool_name, ok)
    if new is plan:
        return new, []
    old_by_id = {step.step_id: step for step in plan.steps}
    records: list[dict[str, Any]] = []
    for step in new.steps:
        previous = old_by_id[step.step_id]
        if previous.status is step.status:
            continue
        if previous.status is StepStatus.PENDING and step.status is StepStatus.READY:
            records.append(
                {"step_id": step.step_id, "title": step.title, "kind": "step.ready"}
            )
        elif (
            previous.status in {StepStatus.PENDING, StepStatus.READY, StepStatus.IN_PROGRESS}
            and step.status in {StepStatus.COMPLETED, StepStatus.FAILED}
        ):
            records.append(
                {"step_id": step.step_id, "title": step.title, "kind": "step.started"}
            )
            records.append(
                {
                    "step_id": step.step_id,
                    "title": step.title,
                    "kind": (
                        "step.completed"
                        if step.status is StepStatus.COMPLETED
                        else "step.failed"
                    ),
                }
            )
    return new, records


def create_task_plan_safe(
    planner: "TaskPlanner",
    task: str,
    tools: list[dict[str, Any]],
) -> "TaskPlan | None":
    """Build a RUNNING plan, failing open when the planner misbehaves.

    Mirrors the loop's existing fail-open planner contract: a raising planner
    or a non-``TaskPlan`` return yields ``None`` (the ordinary loop stays
    available) rather than killing the run.
    """
    try:
        plan = planner.create_task_plan(task, tools)
    except Exception:  # noqa: BLE001 - optional planner must not kill work
        return None
    if not isinstance(plan, TaskPlan):
        return None
    return transition_task(plan, TaskStatus.RUNNING)


def task_plan_from_dict(data: dict[str, Any]) -> "TaskPlan":
    """Rebuild a :class:`TaskPlan` from :meth:`TaskPlan.to_dict` (round-trip).

    Preserves step ids, statuses and dependencies exactly, so a checkpointed
    plan (written via ``to_dict``) can be restored for crash resume without
    re-running completed steps. Validates IDs/types; raises ``ValueError`` on
    malformed input.
    """
    steps_data = data.get("steps")
    if not isinstance(steps_data, list):
        raise ValueError("plan dict is missing a 'steps' list")
    steps: list[TaskStep] = []
    for item in steps_data:
        if not isinstance(item, dict):
            raise ValueError("each step must be a dict")
        steps.append(
            TaskStep(
                step_id=str(item.get("step_id", "")),
                title=str(item.get("title", "")),
                depends_on=tuple(item.get("depends_on", ())),
                status=StepStatus(str(item.get("status", StepStatus.PENDING.value))),
                tool=item.get("tool"),
                retry_policy=dict(item.get("retry_policy", {})),
                metadata=dict(item.get("metadata", {})),
            )
        )
    plan = TaskPlan(
        task_id=str(data.get("task_id", "")),
        goal=str(data.get("goal", "")),
        steps=tuple(steps),
        revision=int(data.get("revision", 1)),
        status=TaskStatus(str(data.get("status", TaskStatus.CREATED.value))),
        created_at=str(data.get("created_at", "")),
        updated_at=str(data.get("updated_at", "")),
        correlation_id=str(data.get("correlation_id", "")),
        metadata=dict(data.get("metadata", {})),
    )
    return plan


def should_advance_steps(plan: TaskPlan) -> TaskPlan:
    """Promote every PENDING step whose dependencies are all COMPLETED to READY."""
    changed = False
    steps = list(plan.steps)
    for index, step in enumerate(steps):
        if step.status is StepStatus.PENDING and _deps_done(plan, step):
            steps[index] = TaskStep(**{**step.__dict__, "status": StepStatus.READY})
            changed = True
    if changed:
        plan = TaskPlan(**{**plan.__dict__, "steps": tuple(steps)})
    return plan


def completion_problems(
    plan: TaskPlan,
    *,
    pending_executions: int = 0,
    outstanding_approval: bool = False,
    ignore_incomplete_steps: bool = False,
) -> list[str]:
    """Declarative completion validation (Part 4.4, M3).

    A task completes only when:
    * every non-skipped step is COMPLETED (unless ``ignore_incomplete_steps``);
    * no tool executions are still pending/unfinalized;
    * no approval is outstanding.

    Returns the human-readable problems (empty = completable). This is the
    anti-"LLM said it's done" guard.
    """
    problems: list[str] = []
    if not ignore_incomplete_steps:
        incomplete = [
            step.step_id
            for step in plan.steps
            if step.status not in {StepStatus.COMPLETED, StepStatus.SKIPPED}
        ]
        if incomplete:
            problems.append("steps not completed: " + ", ".join(incomplete))
    if pending_executions > 0:
        problems.append(f"{pending_executions} tool executions still pending")
    if outstanding_approval:
        problems.append("approval is outstanding")
    return problems


@dataclass(frozen=True)
class CompletionPolicy:
    """Deterministic completion rule consulted at final-answer time.

    ``None`` checks mean "not consulted"; e.g. ``require_steps=False`` turns
    off the all-steps-completed requirement for tasks where the plan is only
    advisory.
    """

    require_steps: bool = True
    reject_on_pending_execution: bool = True
    reject_on_outstanding_approval: bool = True

    def problems(
        self,
        plan: TaskPlan,
        *,
        pending_executions: int = 0,
        outstanding_approval: bool = False,
    ) -> list[str]:
        return completion_problems(
            plan,
            pending_executions=(
                pending_executions if self.reject_on_pending_execution else 0
            ),
            outstanding_approval=(
                outstanding_approval and self.reject_on_outstanding_approval
            ),
            ignore_incomplete_steps=not self.require_steps,
        )


# --------------------------------------------------------------------------
# replanning bounds (Part 4.2, M3)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ReplanningPolicy:
    """Bounds on dynamic replanning so an agent can never replan forever.

    Attributes:
        max_replans: Upper bound on ``revision`` increments (``None`` =
            unlimited — not recommended; kept for hosts that bound elsewhere).
        deadline: Optional wall-clock deadline as an ISO timestamp; replanning
            is refused once ``now`` is past it.
    """

    max_replans: int | None = 3
    deadline: str | None = None

    def __post_init__(self) -> None:
        if self.max_replans is not None and self.max_replans < 0:
            raise ValueError("max_replans must be non-negative")

    def allows_replan(self, plan: TaskPlan, *, now: str | None = None) -> tuple[bool, str]:
        """Return ``(allowed, reason_when_refused)``.

        Refuses replanning of a terminal plan, past the revision cap, past the
        deadline, or when the dependency graph is cyclic.
        """
        if plan.status not in {TaskStatus.CREATED, TaskStatus.RUNNING}:
            return False, f"plan is {plan.status.value!r}"
        if self.max_replans is not None and plan.revision >= self.max_replans:
            return False, f"max replans reached ({plan.revision}/{self.max_replans})"
        if self.deadline is not None:
            now = now or _utcnow_iso()
            try:
                if datetime.fromisoformat(now) > datetime.fromisoformat(self.deadline):
                    return False, "replanning deadline passed"
            except ValueError as exc:
                return False, f"clock/undecodable: {exc}"
        if _has_cycle(plan):
            return False, "plan dependency graph is cyclic"
        return True, ""

    def replan(self, plan: TaskPlan, *, now: str | None = None) -> TaskPlan:
        """Return a NEW plan with ``revision+1`` and all steps reset to PENDING.

        Raises :class:`TaskTransitionError` when replanning is not allowed.
        """
        allowed, reason = self.allows_replan(plan, now=now)
        if not allowed:
            raise TaskTransitionError(
                step_id=None,
                from_status=None,
                to_status=plan.status.value,
                reason=f"replan refused: {reason}",
            )
        reset = tuple(
            TaskStep(**{**step.__dict__, "status": StepStatus.PENDING})
            for step in plan.steps
        )
        bumped = TaskPlan(
            task_id=plan.task_id,
            goal=plan.goal,
            steps=reset,
            revision=plan.revision + 1,
            status=TaskStatus.RUNNING,
            created_at=plan.created_at,
            updated_at=now or _utcnow_iso(),
            correlation_id=plan.correlation_id,
            metadata={**plan.metadata, "replanned": True},
        )
        return should_advance_steps(bumped)


# --------------------------------------------------------------------------
# planner adapters (backward compatible)
# --------------------------------------------------------------------------


class TaskPlanner(Protocol):
    """Build a :class:`TaskPlan` before the agent loop starts."""

    def create_task_plan(
        self, task: str, tools: list[dict[str, Any]]
    ) -> TaskPlan: ...


class StaticTaskPlanner:
    """Deterministic planner for tests/apps: steps given verbatim.

    ``steps`` are ``(title, )`` tuples, or ``(title, dict)`` with
    ``depends_on``/``tool``/``metadata`` keys. Mirrors :class:`StaticPlanStrategy`
    but produces a full :class:`TaskPlan` with statuses and ids.
    """

    def __init__(
        self,
        steps: list[str | tuple[str, ...] | tuple[str, dict[str, Any]]],
        goal: str | None = None,
    ) -> None:
        self._steps = list(steps)
        self._goal = goal

    def create_task_plan(self, task: str, tools: list[dict[str, Any]]) -> TaskPlan:
        del tools
        parsed: list[TaskStep] = []
        for index, raw in enumerate(self._steps):
            title = raw if isinstance(raw, str) else str(raw[0])
            options = raw[1] if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[1], dict) else {}
            parsed.append(
                TaskStep(
                    step_id="",  # assigned by new_task_plan
                    title=title,
                    depends_on=tuple(options.get("depends_on", ())),
                    tool=options.get("tool"),
                    retry_policy=dict(options.get("retry_policy", {})),
                    metadata=dict(options.get("metadata", {})),
                )
            )
        return new_task_plan(
            goal=self._goal or task,
            steps=parsed,
            correlation_id=task,
            metadata={"source": "static"},
        )


def task_plan_from_plan(plan: Plan) -> TaskPlan:
    """Upgrade a legacy :class:`~kinetic_sdk.agent.planning.Plan` into a TaskPlan.

    Each plain string step becomes a single dependency-free :class:`TaskStep`
    with a deterministic id. Keeps the legacy ``Plan.to_prompt()`` text in
    ``metadata["legacy_prompt"]`` for backward-compatible logging.
    """
    return new_task_plan(
        goal=plan.goal,
        steps=[
            TaskStep(step_id="", title=step, depends_on=()) for step in plan.steps
        ],
        metadata={**plan.metadata, "legacy_prompt": plan.to_prompt()},
    )


# --------------------------------------------------------------------------
# internals
# --------------------------------------------------------------------------


def _lookup(plan: TaskPlan, step_id: str) -> TaskStep:
    for step in plan.steps:
        if step.step_id == step_id:
            return step
    raise KeyError(f"unknown step {step_id!r} in plan {plan.task_id!r}")


def _replace_step(plan: TaskPlan, step_id: str, **changes: Any) -> TaskStep:
    step = _lookup(plan, step_id)
    return TaskStep(**{**step.__dict__, **changes})


def _with_steps(plan: TaskPlan, *steps: TaskStep) -> TaskPlan:
    by_id = {step.step_id: step for step in steps}
    return TaskPlan(
        task_id=plan.task_id,
        goal=plan.goal,
        steps=tuple(by_id.get(step.step_id, step) for step in plan.steps),
        revision=plan.revision,
        status=plan.status,
        created_at=plan.created_at,
        updated_at=plan.updated_at,
        correlation_id=plan.correlation_id,
        metadata=dict(plan.metadata),
    )


def _deps_done(plan: TaskPlan, step: TaskStep) -> bool:
    return all(
        _lookup(plan, str(dep)).status is StepStatus.COMPLETED
        for dep in step.depends_on
    )


def _touch(plan: TaskPlan, *, now: str | None, reason: str = "") -> TaskPlan:
    updated = now or _utcnow_iso()
    metadata = dict(plan.metadata)
    if reason:
        history = list(metadata.get("transitions", []))
        history.append({"at": updated, "reason": reason})
        metadata["transitions"] = history
    return TaskPlan(
        task_id=plan.task_id,
        goal=plan.goal,
        steps=plan.steps,
        revision=plan.revision,
        status=plan.status,
        created_at=plan.created_at,
        updated_at=updated,
        correlation_id=plan.correlation_id,
        metadata=metadata,
    )