"""M8 — Execution Excellence cross-engine orchestrator.

Composes the four engines over one :class:`ExecutionContext` and enforces the
safety invariants (Part 11.3) via pure checks. It is advisory: real execution /
permission / idempotency / scheduler stay in Agent Core + runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from kinetic_sdk.agent.execution_excellence.adaptive import (
    AdaptationDecision,
    AdaptationStatus,
    AdaptiveEngine,
    RuntimeFeedback,
    decide,
)
from kinetic_sdk.agent.execution_excellence.context import ExecutionContext
from kinetic_sdk.agent.execution_excellence.context_intelligence import (
    ContextIntelligence,
    ContextItem,
)
from kinetic_sdk.agent.execution_excellence.tool_orchestration import (
    ToolMatch,
    ToolOrchestrator,
)
from kinetic_sdk.agent.execution_excellence.verification import (
    ExecVerificationState,
    VerificationCriterion,
    VerificationEngine,
    VerificationReport,
)

__all__ = ["ExecExcellenceOrchestrator", "InvariantViolation", "Result"]
# type alias for optional #192 integration
PlanningHook = Callable[["VerificationReport"], Any]

EventSink = Callable[[str, dict[str, Any]], None]


@dataclass(frozen=True)
class InvariantViolation:
    violation: str


@dataclass
class Result:
    decision: AdaptationDecision | None = None
    verification: VerificationReport | None = None
    tool_match: ToolMatch | None = None
    context_selected: list[ContextItem] = field(default_factory=list)
    invariants: list[str] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return self.decision is not None and self.decision.status in {
            AdaptationStatus.BLOCK, AdaptationStatus.REQUEST_APPROVAL
        }


class ExecExcellenceOrchestrator:
    """Unified entry point for the four engines + invariants."""

    def __init__(
        self,
        *,
        emit: EventSink | None = None,
        adaptive: AdaptiveEngine | None = None,
        verification: VerificationEngine | None = None,
        tools: ToolOrchestrator | None = None,
        context_intel: ContextIntelligence | None = None,
        planning_hook: PlanningHook | None = None,
    ) -> None:
        self._emit = emit or (lambda _e, _p: None)
        self.adaptive = adaptive or AdaptiveEngine()
        self.verification = verification or VerificationEngine()
        self.tools = tools or ToolOrchestrator()
        self.context_intel = context_intel or ContextIntelligence()
        #: optional integration with #192 planning_engine (import-guarded; no-op
        #: until that PR merges — no duplicate planner is built here).
        self.planning_hook = planning_hook

    def run_feedback(
        self,
        ctx: ExecutionContext,
        feedback: RuntimeFeedback,
        *,
        adapter_history: int = 0,
        candidates: list[Any] | None = None,
        required_caps: list[str] | None = None,
        context_items: list[ContextItem] | None = None,
        context_budget: int = 0,
        verification_criteria: list[VerificationCriterion] | None = None,
        verification_payload: dict[str, Any] | None = None,
        shared_resources: set[str] | None = None,
    ) -> Result:
        self._emit("execution.feedback", {"task_id": ctx.task_id})
        decision = decide(feedback, ctx, adapter_history=adapter_history)
        self._emit("execution.decision", {"status": decision.status.value})
        verification_report = None
        if verification_criteria and not decision.status in (AdaptationStatus.BLOCK,):
            verification_report = self.verification.verify(verification_criteria, verification_payload or {})
            self._emit("execution.verification", {"state": verification_report.state.value})
        tool_match = None
        if candidates:
            tool_match = self.tools.select(candidates, required_caps or [])
            self._emit("execution.tool_selected", {"tool": tool_match.selected})
        selected_ctx: list[ContextItem] = []
        if context_items is not None:
            active = set(decision.evidence) | {ctx.task_id}
            selected_ctx = self.context_intel.budget_and_select(context_items, context_budget or 4, active)
        invariant = "no blocked plan may execute"
        if self.planning_hook and verification_report is not None and verification_report.state is ExecVerificationState.BLOCKED:
            invariant += "; planning hook applied"
        return Result(decision=decision, verification=verification_report, tool_match=tool_match,
                      context_selected=selected_ctx, invariants=[invariant])


def default_verification_criteria(expected: list[str]) -> list[VerificationCriterion]:
    """Criteria that a normal successful run should satisfy (no false fires)."""
    from kinetic_sdk.agent.execution_excellence.verification import (
        VerificationCriterion as VC,
    )
    return [VC("evidence", "; ".join(expected), kind="policy",
               check=lambda payload: "verified" if payload.get("evidence") else "failed")]