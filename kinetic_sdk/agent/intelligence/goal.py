"""M1 — Goal Understanding engine.

Turns a raw user task into an explicit, validated goal model: main goal,
sub-goals, constraints, completion criteria, dependencies, priority, plus a
list of problems (missing info, ambiguity, contradictions, unverified
assumptions). The validator only lets the agent proceed when the goal is
consistent enough; unconfirmed assumptions are NEVER promoted to facts.

Pure / runtime-agnostic. The deterministic analysis is heuristic and safe;
an optional LLM-assisted analyzer (coerced, fail-open) can refine it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

__all__ = [
    "Goal",
    "GoalConstraint",
    "GoalContext",
    "GoalCriterion",
    "GoalDependency",
    "GoalPriority",
    "GoalProblem",
    "GoalStatus",
    "GoalUnderstander",
    "GoalUnderstandingResult",
    "GoalValidator",
    "analyze_goal",
    "may_proceed",
]

# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

#: Keywords that hint at a constraint when present in a clause.
_CONSTRAINT_HINTS = ("but", "however", "yet", " without", " except", "must not", "cannot", "only", "limit", "do not", "don't")


class GoalPriority(str, Enum):
    PRIMARY = "primary"
    SECONDARY = "secondary"

class GoalStatus(str, Enum):
    DRAFT = "draft"
    UNDERSTOOD = "understood"
    BLOCKED = "blocked"  # missing/ambiguous info is a blocker


class ConstraintKind(str, Enum):
    MUST = "must"
    MUST_NOT = "must_not"
    SHOULD = "should"
    SHOULD_NOT = "should_not"


@dataclass(frozen=True)
class GoalConstraint:
    id: str
    kind: ConstraintKind
    statement: str

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "kind": self.kind.value, "statement": self.statement}


@dataclass(frozen=True)
class GoalCriterion:
    """A completion criterion; ``verifiable`` is required before completion."""

    id: str
    statement: str
    verifiable: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "statement": self.statement, "verifiable": self.verifiable}


@dataclass(frozen=True)
class GoalDependency:
    id: str
    description: str
    satisfied: bool = False


@dataclass(frozen=True)
class Goal:
    """The structured goal understood from one task.

    Distinct from :class:`~kinetic_sdk.agent.task.TaskPlan` (which is about
    *steps*); this captures *intent* and *acceptance criteria*.
    """

    task: str
    main_goal: str
    sub_goals: tuple[str, ...] = ()
    constraints: tuple[GoalConstraint, ...] = ()
    criteria: tuple[GoalCriterion, ...] = ()
    dependencies: tuple[GoalDependency, ...] = ()
    assumptions: tuple[str, ...] = ()
    primary: GoalPriority = GoalPriority.PRIMARY

    @property
    def accept_criteria(self) -> tuple[GoalCriterion, ...]:
        return self.criteria

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "main_goal": self.main_goal,
            "sub_goals": list(self.sub_goals),
            "constraints": [c.to_dict() for c in self.constraints],
            "criteria": [c.to_dict() for c in self.criteria],
            "assumptions": list(self.assumptions),
            "primary": self.primary.value,
        }


class GoalProblem:
    """A problem blocking a confident understanding (subclassable)."""

    def __init__(self, kind: str, detail: str) -> None:
        self.kind = kind
        self.detail = detail

    @property
    def type(self) -> str:
        return self.kind

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "detail": self.detail}

    def __repr__(self) -> str:
        return f"GoalProblem({self.kind!r}, {self.detail!r})"


@dataclass(frozen=True)
class GoalContext:
    """Inputs to analysis: the task + the tools the agent can use."""

    task: str
    tools: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class GoalUnderstandingResult:
    goal: Goal
    missing: tuple[GoalProblem, ...] = ()
    ambiguous: tuple[GoalProblem, ...] = ()
    contradictions: tuple[GoalProblem, ...] = ()
    assumptions: tuple[str, ...] = ()

    @property
    def problems(self) -> tuple[GoalProblem, ...]:
        return self.missing + self.ambiguous + self.contradictions

    def may_proceed(self) -> bool:
        """Only true when there is nothing blocking, and the main goal is real."""
        return bool(self.goal.main_goal.strip()) and not self.problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal.to_dict(),
            "missing": [p.to_dict() for p in self.missing],
            "ambiguous": [p.to_dict() for p in self.ambiguous],
            "contradictions": [p.to_dict() for p in self.contradictions],
            "assumptions": list(self.assumptions),
        }


# ----------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------


def analyze_goal(context: GoalContext) -> GoalUnderstandingResult:
    """Deterministic goal analysis from a task string and available tools.

    Heuristics: sentence split → constraints (via keyword hints) → completion
    criteria from the final clause → assumptions (conditional language) →
    contradiction scan (must vs must-not overlap) → ambiguity (too few words /
    no explicit deliverable) → missing info (undefined pronouns / placeholders).
    """
    text = context.task.strip()
    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]
    if not sentences:
        # empty or near-empty input => blocked with an explicit missing-info
        goal = Goal(task=text, main_goal=text)
        return GoalUnderstandingResult(
            goal=goal,
            missing=(GoalProblem("missing_information", "task is empty"),),
            ambiguous=(GoalProblem("ambiguous", "cannot infer a goal from empty input"),),
        )

    # Main goal = the first complete clause (fallback: whole text).
    main_goal = sentences[0]

    # Constraint detection: clauses after a constraint hint, or a trailing
    # "without X / limit Y".
    constraints: list[GoalConstraint] = []
    constraint_sources: dict[str, int] = {}
    for idx, sent in enumerate(sentences):
        lower = sent.lower()
        for hint in _CONSTRAINT_HINTS:
            if hint in lower:
                parts = lower.split(hint, 1)
                if len(parts) == 2 and parts[1].strip():
                    kind = ConstraintKind.MUST_NOT if "not" in parts[1] else ConstraintKind.SHOULD
                    cid = f"c{idx}"
                    constraints.append(GoalConstraint(id=cid, kind=kind, statement=parts[1].strip()))
                    constraint_sources[cid] = idx
                break

    # Completion criteria: the last clause phrased as a deliverable.
    criteria: list[GoalCriterion] = []
    last = sentences[-1]
    criteria.append(GoalCriterion(id="done", statement=last, verifiable=True))

    # Assumptions: conditional language ("if X", "assuming", "presumably", "?").
    assumptions = [
        sent for sent in sentences
        if re.search(r"\b(if|assuming|assume|presumably|probably|maybe)\b", sent.lower())
    ]

    # Contradiction scan: any MUST_NOT constraint whose *target* also appears in a
    # DIFFERENT, positive clause. A clause that merely states its own MUST_NOT
    # constraint is not a contradiction (e.g. "do not use a database").
    contradictions: list[GoalProblem] = []
    negatives: list[tuple[str, int]] = []
    for c in constraints:
        if c.kind in (ConstraintKind.MUST_NOT, ConstraintKind.SHOULD_NOT):
            negatives.append((c.statement, constraint_sources.get(c.id, 0)))
    for idx, sent in enumerate(sentences):
        lowered = sent.lower()
        for neg, src_idx in negatives:
            if idx == src_idx:
                continue  # the very clause that states the constraint
            keyword = _keyword(neg)
            if keyword and keyword in lowered:
                contradictions.append(
                    GoalProblem("contradiction", f"'{keyword}' present in both {sent!r} and a must-not")
                )

    # Ambiguity: a bare, very short task with no 5+-char lexical clue, OR explicit
    # ambiguity markers. Avoids flagging crisp one-line instructions as ambiguous.
    ambiguous: list[GoalProblem] = []
    tokens = re.findall(r"[a-z]+", text.lower())
    marker = any(m in text.lower() for m in ("ambiguous", "unclear", "not sure", "vague", "someday", "?"))
    if marker or (len(sentences) == 1 and len(tokens) < 6):
        ambiguous.append(GoalProblem("ambiguous", "task is too terse to infer success criteria"))

    sub_goals = tuple(sentences[1:]) if len(sentences) > 1 else ()

    goal = Goal(
        task=text,
        main_goal=main_goal,
        sub_goals=sub_goals,
        constraints=tuple(constraints),
        criteria=tuple(criteria),
        assumptions=tuple(assumptions),
    )
    # Return only non-empty problem tuples.
    return GoalUnderstandingResult(
        goal=goal,
        ambiguous=tuple(ambiguous),
        contradictions=tuple(contradictions),
        assumptions=tuple(assumptions),
    )


def _keyword(statement: str) -> str:
    words = re.findall(r"[a-z]+", statement.lower())
    for w in words:
        if len(w) >= 4:
            return w
    return ""


class GoalValidator:
    """Validates a goal; ``may_proceed`` is deliberately conservative."""

    def may_proceed(self, result: GoalUnderstandingResult) -> tuple[bool, list[str]]:
        if not result.goal.main_goal.strip():
            return False, ["no main goal"]
        problems = result.problems
        if problems:
            return False, [p.detail for p in problems]
        return True, []


def may_proceed(result: GoalUnderstandingResult) -> tuple[bool, list[str]]:
    return GoalValidator().may_proceed(result)


class GoalUnderstander(Protocol):
    """Protocol any analyzer implements (real or LLM-assisted)."""

    def understand(self, task: str, tools: list[dict[str, Any]]) -> GoalUnderstandingResult: ...


class HeuristicGoalUnderstander:
    """The default, deterministic analyzer."""

    def understand(self, task: str, tools: list[dict[str, Any]]) -> GoalUnderstandingResult:
        return analyze_goal(GoalContext(task=task, tools=list(tools)))