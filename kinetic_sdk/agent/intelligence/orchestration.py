"""M7 — Unified intelligence orchestration.

Composes the six engines into one deterministic pipeline over a SINGLE shared
``IntelligenceContext``. It is an advisory/coordination layer: it produces an
``IntelligenceResult`` (goal, uncertainty, reasoning, decision, strategy,
reflection + trace) that Agent Core may act on through its own controls. It
never executes tools, never grants permissions, never bypasses security.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from kinetic_sdk.agent.intelligence.context import (
    IntelligenceContext,
)
from kinetic_sdk.agent.intelligence.decision import (
    DecisionContext,
    DecisionEngine,
    DecisionOption,
)
from kinetic_sdk.agent.intelligence.goal import (
    GoalUnderstandingResult,
    HeuristicGoalUnderstander,
)
from kinetic_sdk.agent.intelligence.reasoning import (
    ReasoningResult,
    ReasoningStrategy,
    decompose,
)
from kinetic_sdk.agent.intelligence.reflection import (
    CorrectionProposal,
    FindingKind,
    ReflectionContext,
    ReflectionEngine,
    ReflectionHistory,
    ReflectionResult,
)
from kinetic_sdk.agent.intelligence.strategy import (
    StrategyHistory,
    StrategySelection,
    StrategySelector,
)
from kinetic_sdk.agent.intelligence.uncertainty import UncertaintyAssessment, assess

__all__ = [
    "IntelligenceEventSink",
    "IntelligenceOrchestrator",
    "IntelligenceResult",
    "IntelligenceStatus",
    "intelligence_goal_brief",
]


def intelligence_goal_brief(result: "IntelligenceResult") -> str:
    """A short, model-friendly goal brief derived from an intelligence result.

    Used by the Agent loop to prepend the structured goal to the task. Only
    returns content when the goal was understood and is not blocked.
    """
    if result.goal is None or not result.goal.may_proceed():
        return ""
    goal = result.goal.goal
    lines = [f"- main goal: {goal.main_goal}"]
    if goal.constraints:
        lines.append("- constraints: " + "; ".join(c.statement for c in goal.constraints))
    if goal.criteria:
        lines.append("- done when: " + "; ".join(c.statement for c in goal.criteria))
    if goal.assumptions:
        lines.append("- assumptions (verify, do not treat as fact): " + "; ".join(goal.assumptions))
    if result.strategy is not None:
        lines.append(f"- strategy: {result.strategy.selected.strategy.id}")
    return "\n".join(lines)


class IntelligenceStatus(str, Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    BLOCKED = "blocked"
    BUDGET_EXHAUSTED = "budget_exhausted"
    CANCELLED = "cancelled"
    FAILED = "failed"


#: A sink that receives (event_type, payload); the loop wires this to EventBus.
IntelligenceEventSink = Callable[[str, dict[str, Any]], None]


@dataclass
class IntelligenceResult:
    """Outcome + trace of one intelligence process."""

    run_id: str
    task_id: str
    status: IntelligenceStatus
    goal: GoalUnderstandingResult | None = None
    uncertainty: UncertaintyAssessment | None = None
    reasoning: ReasoningResult | None = None
    decision: Any | None = None
    strategy: StrategySelection | None = None
    reflection: ReflectionResult | None = None
    corrections: tuple[CorrectionProposal, ...] = ()
    context: dict[str, Any] = field(default_factory=dict)
    blocked: bool = False
    reasons: list[str] = field(default_factory=list)
    latency_us: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "task_id": self.task_id,
            "status": self.status.value,
            "blocked": self.blocked,
            "reasons": list(self.reasons),
            "latency_us": self.latency_us,
        }


class IntelligenceOrchestrator:
    """Runs the intelligence pipeline over one shared context."""

    def __init__(
        self,
        *,
        emit: IntelligenceEventSink | None = None,
        goal_understander: Any | None = None,
        strategy_selector: StrategySelector | None = None,
        reflection_engine: ReflectionEngine | None = None,
    ) -> None:
        self._emit = emit or (lambda _e, _p: None)
        self._goal_understander = goal_understander or HeuristicGoalUnderstander()
        self._strategy_selector = strategy_selector or StrategySelector()
        self._reflection_engine = reflection_engine or ReflectionEngine()
        self._reasoning_strategy = ReasoningStrategy.DIRECT

    def run(
        self,
        ctx: IntelligenceContext,
        *,
        task: str,
        tools: list[dict[str, Any]] | None = None,
        options: list[DecisionOption] | None = None,
        option_scores: dict[str, float] | None = None,
        failure_signals: list[FindingKind] | None = None,
        decision_context: DecisionContext | None = None,
    ) -> IntelligenceResult:
        started = time.perf_counter()
        run_id = ctx.run_id
        self._emit("intelligence.started", {"run_id": run_id, "task_id": ctx.task_id})
        results: dict[str, Any] = {}

        # 1. Goal understanding
        goal = self._goal_understander.understand(task, list(tools or []))
        results["goal"] = goal
        self._emit("intelligence.goal_understood", {"run_id": run_id, "task_id": ctx.task_id})

        # 2. Uncertainty assessment
        uncertainty = assess(goal)
        if uncertainty.present:
            self._emit(
                "intelligence.uncertainty.detected",
                {"run_id": run_id, "signals": [s.to_dict() for s in uncertainty.unresolved]},
            )

        # 3. Budget/cancellation check
        if ctx.cancelled:
            return self._done(ctx, IntelligenceStatus.CANCELLED, results, started, reasons=["cancelled"])
        if ctx.is_budget_exhausted():
            return self._done(ctx, IntelligenceStatus.BUDGET_EXHAUSTED, results, started,
                              reasons=["budget_exhausted"])

        # 4. Blocked goal => cannot proceed (missing/ambiguous/contradiction).
        if not goal.may_proceed():
            reasons = [p.detail for p in goal.problems] or ["goal blocked"]
            return self._done(ctx, IntelligenceStatus.BLOCKED, results, started, reasons=reasons, blocked=True)

        # 5. Reasoning orchestration (decompose by task size; deterministic).
        pieces = _split_pieces(task)
        strategy_reasoning = (
            ReasoningStrategy.DECOMPOSE if len(pieces) > 1 else ReasoningStrategy.DIRECT
        )
        reasoning = decompose(task, strategy=strategy_reasoning, pieces=(pieces if len(pieces) > 1 else None))
        self._emit("intelligence.reasoning_iteration", {"run_id": run_id, "steps": len(reasoning.trace.steps)})
        results["reasoning"] = reasoning

        # 6. Decision making
        decision = None
        if options:
            decision = DecisionEngine().evaluate(
                options, decision_context or DecisionContext(task=task, goal_summary=goal.goal.main_goal),
                uncertainty, option_scores,
            )
            results["decision"] = decision
            self._emit("intelligence.decision.created", {
                "run_id": run_id, "chosen": decision.chosen,
                "approval": decision.approval_class.value,
            })

        # 7. Strategy selection (honours safety / history).
        history = StrategyHistory()
        selection, switched = self._strategy_selector.select(
            _strategy_candidates(task), history, ctx,
        )
        results["strategy"] = selection
        self._emit("intelligence.strategy.selected", {
            "run_id": run_id, "strategy": selection.selected.strategy.id, "switched": switched,
        })

        # 8. Reflection on failure signals.
        reflection = None
        if failure_signals:
            reflection = self._reflection_engine.reflect(
                ReflectionContext(task=task, goal_summary=goal.goal.main_goal,
                                  failure_reason="; ".join(s.value for s in failure_signals)),
                ReflectionHistory(), signals=list(failure_signals),
            )
            results["reflection"] = reflection
            self._emit("intelligence.reflection.triggered", {"run_id": run_id, "findings": len(reflection.findings)})
            for proposal in reflection.proposals:
                self._emit("intelligence.correction.proposed", {
                    "run_id": run_id, "target": proposal.target.value, "description": proposal.description,
                })

        self._emit("intelligence.completed", {"run_id": run_id, "status": "completed"})
        return self._done(ctx, IntelligenceStatus.COMPLETED, results, started)

    def _done(self, ctx, status, results, started, reasons=None, blocked=False) -> IntelligenceResult:
        if status.value in {"budget_exhausted", "cancelled", "failed"}:
            self._emit(f"intelligence.{status.value}", {"run_id": ctx.run_id, "task_id": ctx.task_id})
        return IntelligenceResult(
            run_id=ctx.run_id,
            task_id=ctx.task_id,
            status=status,
            goal=results.get("goal"),
            uncertainty=results.get("uncertainty"),
            reasoning=results.get("reasoning"),
            decision=results.get("decision"),
            strategy=results.get("strategy"),
            reflection=results.get("reflection"),
            corrections=results.get("reflection").proposals if results.get("reflection") else (),
            context=ctx.to_dict(),
            blocked=blocked,
            reasons=reasons or [],
            latency_us=int((time.perf_counter() - started) * 1_000_000),
        )


def _split_pieces(task: str) -> list[str]:
    words = [w for w in task.split() if w.strip()]
    if len(words) < 18:
        return [task]
    # crude clustering into ~2 chunks for decomposition demo
    split_at = len(words) // 2
    return [" ".join(words[:split_at]), " ".join(words[split_at:])]


def _strategy_candidates(task: str) -> list:
    from kinetic_sdk.agent.intelligence.strategy import (
        DecompositionLevel,
        ExecutionStrategy,
        StrategyCandidate,
    )

    words = len([w for w in task.split() if w.strip()])
    if words < 12:
        return [StrategyCandidate(ExecutionStrategy("direct", decomposition_level=DecompositionLevel.NONE), 0.9)]
    return [
        StrategyCandidate(ExecutionStrategy("decompose", decomposition_level=DecompositionLevel.HIGH), 0.8),
        StrategyCandidate(ExecutionStrategy("iterate", decomposition_level=DecompositionLevel.MEDIUM), 0.6),
    ]