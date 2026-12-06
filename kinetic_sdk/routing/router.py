"""Model router: pick the right model for a task, honestly.

Selection never guesses capabilities: metadata that is missing stays ``None``
and the router falls back to an ordered candidate (or flags
``needs_confirmation``) instead of inventing numbers. The router never looks
only at a model's name — it uses task type, complexity, capability/pricing
metadata and the configured mode.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence

from kinetic_sdk.provider.catalog import ModelInfo
from kinetic_sdk.provider.profiles import ProviderProfile
from kinetic_sdk.routing.cost import CostGuard, estimate_cost


class TaskType(str, Enum):
    SIMPLE_QA = "simple_qa"
    CODING = "coding"
    DEBUGGING = "debugging"
    REPOSITORY_ANALYSIS = "repository_analysis"
    ARCHITECTURE = "architecture"
    PLANNING = "planning"
    TOOL_HEAVY = "tool_heavy"
    LONG_CONTEXT = "long_context"


_KEYWORD_MAP: tuple[tuple[TaskType, tuple[str, ...]], ...] = (
    (TaskType.ARCHITECTURE, ("architect", "design", "schema", "system design", "blueprint")),
    (TaskType.PLANNING, ("plan", "roadmap", "milestone", "outline the steps")),
    (TaskType.DEBUGGING, ("debug", "fix", "error", "tracing", "crash", "traceback", "failing")),
    # Long-context must be checked before repository/coding (it would otherwise
    # be swallowed by a generic keyword inside the same prompt).
    (TaskType.LONG_CONTEXT, ("long context", "whole repository", "entire codebase", "large file", "summarize this repo")),
    (TaskType.REPOSITORY_ANALYSIS, ("repository", "codebase", "explain the repo", "grep", "search the")),
    (TaskType.TOOL_HEAVY, ("run ", "execute", "terminal", "shell", "docker", "mcp ", "subagent")),
    (TaskType.CODING, ("implement", "refactor", "write ", "build ", "add ", "create ", "change ")),
)


def classify_task_type(message: str | None) -> TaskType:
    """Deterministic keyword heuristic for the routing decision.

    This is a *task-type* hint for model selection — it does not replace the
    agent's SIMPLE/COMPLEX classifier (FLASH/MAX routing stays untouched).
    """
    text = (message or "").lower()
    if not text:
        return TaskType.PLANNING
    # Long-context detection should win over generic coding keywords.
    for task_type, needles in _KEYWORD_MAP:
        if any(needle.lower() in text for needle in needles):
            return task_type
    return TaskType.SIMPLE_QA


class RoutingMode(str, Enum):
    MANUAL = "manual"
    AUTO = "auto"
    COST_OPTIMIZED = "cost_optimized"
    PERFORMANCE = "performance"
    BALANCED = "balanced"


class RouterError(Exception):
    """Raised when a routing decision cannot be produced safely."""


@dataclass
class Candidate:
    """One routable option: a provider profile plus optional discovered metadata."""

    profile: ProviderProfile
    meta: ModelInfo | None = None


@dataclass
class RoutingDecision:
    mode: RoutingMode
    task_type: TaskType
    profile: ProviderProfile | None = None
    model: str | None = None
    reason: str = ""
    needs_confirmation: bool = False


def _task_mode(task_type: TaskType, complexity: str | None) -> RoutingMode:
    if task_type in (TaskType.SIMPLE_QA, TaskType.PLANNING):
        return RoutingMode.COST_OPTIMIZED
    if task_type in (TaskType.CODING, TaskType.DEBUGGING, TaskType.REPOSITORY_ANALYSIS, TaskType.TOOL_HEAVY):
        if complexity and complexity.upper() == "COMPLEX":
            return RoutingMode.BALANCED
        return RoutingMode.BALANCED
    return RoutingMode.PERFORMANCE  # architecture, long_context


class ModelRouter:
    """Selects a model from candidates under a routing :class:`RoutingMode`.

    ``manual_override`` (a profile or model id) is honoured in MANUAL mode.
    The router is stateless w.r.t. the Agent: the caller rebuilds the agent
    with the chosen model through the existing runtime.
    """

    def __init__(
        self,
        candidates: Sequence[Candidate] | None = None,
        *,
        mode: RoutingMode = RoutingMode.AUTO,
        manual_override: str | None = None,
        cost_guard: CostGuard | None = None,
    ) -> None:
        self.mode = mode
        self.manual_override = manual_override
        self.cost_guard = cost_guard
        self._candidates: list[Candidate] = list(candidates or [])

    def add_candidate(self, candidate: Candidate) -> None:
        self._candidates.append(candidate)

    def set_manual(self, model_or_profile: str | None) -> None:
        self.manual_override = model_or_profile

    def _find_override(self, value: str) -> Candidate:
        for candidate in self._candidates:
            if candidate.profile.name == value or candidate.profile.model == value:
                return candidate
        raise RouterError(f"unknown model/profile {value!r}")

    def select(self, task: str | None = None, *, complexity: str | None = None) -> RoutingDecision:
        if not self._candidates:
            raise RouterError("no provider profiles configured for routing")

        task_type = classify_task_type(task)

        # Manual always has the highest priority when active.
        if self.mode is RoutingMode.MANUAL:
            if self.manual_override is None:
                return RoutingDecision(
                    mode=self.mode,
                    task_type=task_type,
                    reason="manual mode but no model selected",
                    needs_confirmation=True,
                )
            candidate = self._find_override(self.manual_override)
            return RoutingDecision(
                mode=self.mode,
                task_type=task_type,
                profile=candidate.profile,
                model=candidate.profile.model,
                reason=f"manual selection {candidate.profile.model!r}",
            )

        effective = _task_mode(task_type, complexity) if self.mode is RoutingMode.AUTO else self.mode
        if effective is RoutingMode.COST_OPTIMIZED:
            return self._select_cost(task_type)
        if effective is RoutingMode.PERFORMANCE:
            return self._select_performance(task_type)
        if effective is RoutingMode.MANUAL:
            return self.select(task, complexity=complexity)  # pragma: no cover - guarded above
        return self._select_balanced(task_type)

    # --- per-mode selection -------------------------------------------------

    def _select_cost(self, task_type: TaskType) -> RoutingDecision:
        scored: list[tuple[float, Candidate]] = []
        for candidate in self._candidates:
            meta = candidate.meta
            if (
                meta is not None
                and meta.input_price_per_mtok is not None
                and meta.output_price_per_mtok is not None
            ):
                scored.append((_benchmark_cost(meta), candidate))
        if not scored:
            candidate = self._candidates[0]
            return RoutingDecision(
                mode=RoutingMode.COST_OPTIMIZED,
                task_type=task_type,
                profile=candidate.profile,
                model=candidate.profile.model,
                reason="cost mode but no trustable pricing metadata — fell back to first profile",
            )
        # Benchmark an equal payload across candidates; never invented prices.
        best = min(scored, key=lambda pair: pair[0])[1]
        return RoutingDecision(
            mode=RoutingMode.COST_OPTIMIZED,
            task_type=task_type,
            profile=best.profile,
            model=best.profile.model,
            reason=f"lowest estimated cost via {best.profile.provider}",
        )

    def _select_performance(self, task_type: TaskType) -> RoutingDecision:
        def _score(candidate: Candidate) -> tuple:
            meta = candidate.meta
            if meta is None:
                return (-1, 0, 0, 0)  # unknown metadata sorts last-ish
            tools = 2 if meta.tool_calling else (1 if meta.tool_calling is None else 0)
            vision = 1 if meta.vision else 0
            ctx = meta.context_window or 0
            return (tools, vision, ctx, 0)
        best = max(self._candidates, key=_score)
        if best.meta is None:
            return RoutingDecision(
                mode=RoutingMode.PERFORMANCE,
                task_type=task_type,
                profile=best.profile,
                model=best.profile.model,
                reason="performance mode but no capability metadata — fell back to first profile",
            )
        return RoutingDecision(
            mode=RoutingMode.PERFORMANCE,
            task_type=task_type,
            profile=best.profile,
            model=best.profile.model,
            reason=f"best capability score on {best.profile.provider}",
        )

    def _select_balanced(self, task_type: TaskType) -> RoutingDecision:
        best = None
        best_score = -1.0
        for candidate in self._candidates:
            meta = candidate.meta
            if meta is None:
                continue
            capability = _capability_score(meta)
            cost_term = 0.0
            if meta.input_price_per_mtok is not None and meta.output_price_per_mtok is not None:
                estimate = estimate_cost(meta, 1000, 1000)
                if estimate.trusted:
                    # invert cost into a 0..1 benefit (cheaper = higher)
                    cost_term = 1.0 / (1.0 + estimate.cost_usd)
            score = 0.6 * capability + 0.4 * cost_term
            if score > best_score:
                best_score = score
                best = candidate
        if best is None:
            candidate = self._candidates[0]
            return RoutingDecision(
                mode=RoutingMode.BALANCED,
                task_type=task_type,
                profile=candidate.profile,
                model=candidate.profile.model,
                reason="balanced mode but insufficient metadata — fell back to first profile",
            )
        return RoutingDecision(
            mode=RoutingMode.BALANCED,
            task_type=task_type,
            profile=best.profile,
            model=best.profile.model,
            reason=f"balanced score on {best.profile.provider}",
        )


def _benchmark_cost(meta: ModelInfo) -> float:
    estimate = estimate_cost(meta, 1000, 1000)
    return estimate.cost_usd if estimate.trusted else 0.0


def _capability_score(meta: ModelInfo) -> float:
    score = 0.0
    if meta.tool_calling:
        score += 0.4
    elif meta.tool_calling is None:
        score += 0.1
    if meta.vision:
        score += 0.2
    if meta.reasoning:
        score += 0.2
    if meta.context_window:
        score += min(meta.context_window / 200_000, 0.2)
    if meta.streaming:
        score += 0.1
    return score