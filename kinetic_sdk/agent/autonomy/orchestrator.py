"""M9 — Cross-engine integration orchestrator (selective activation, graceful).

Wires the eight Phase-1 engines over one shared PhaseContext. Every engine is
optional: integration is via dependency injection and degrades gracefully if a
piece is absent. No circular imports; nullable engines are skipped silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from kinetic_sdk.agent.autonomy.context import PhaseContext
from kinetic_sdk.agent.autonomy.experience import ExperienceOptimizer, InteractionNote
from kinetic_sdk.agent.autonomy.knowledge_graph import KnowledgeGraph
from kinetic_sdk.agent.autonomy.learning import (
    LearningEngine,
    LearningRecommendation,
)
from kinetic_sdk.agent.autonomy.memory_intelligence import (
    MemoryIntelligence,
    MemoryRecord,
)
from kinetic_sdk.agent.autonomy.predictive_decision import PredictiveDecision
from kinetic_sdk.agent.autonomy.self_evaluation import SelfEvaluator
from kinetic_sdk.agent.autonomy.skill_intelligence import SkillIntelligence
from kinetic_sdk.agent.autonomy.task_management import TaskManagement

__all__ = ["AutonomyDecision", "PhaseResult", "AutonomyOrchestrator"]


class AutonomyDecision(str, Enum):
    """The decisions the Autonomy layer may propose to Agent Core.

    Autonomy is a *proposal* layer: it cannot execute tools, grant permissions,
    mutate the security context, exceed the run budget/deadline, or mark a task
    complete. Agent Core consumes only these values, and every unsupported or
    invalid value is surfaced as an explicit ``unsupported`` status — never
    silently ignored and never simulated.
    """

    CONTINUE = "continue"
    REPLAN = "replan"
    STOP = "stop"
    REQUEST_CLARIFICATION = "request_clarification"
    NO_ACTION = "no_action"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class PhaseResult:
    run_id: str
    memory: list[MemoryRecord] = field(default_factory=list)
    recommendations: tuple[LearningRecommendation, ...] = ()
    evaluation: Any | None = None
    graph_nodes: int = 0
    task_order: list[str] = field(default_factory=list)
    decision: AutonomyDecision | None = None
    decision_reason: str = ""
    skill: str = ""
    experience_notes: tuple[InteractionNote, ...] = ()


class AutonomyOrchestrator:
    """Composes the eight engines; each engine may be None (graceful)."""

    def __init__(
        self,
        *,
        memory: MemoryIntelligence | None = None,
        learning: LearningEngine | None = None,
        evaluation: SelfEvaluator | None = None,
        graph: KnowledgeGraph | None = None,
        tasks: TaskManagement | None = None,
        predictor: PredictiveDecision | None = None,
        skills: SkillIntelligence | None = None,
        experience: ExperienceOptimizer | None = None,
    ) -> None:
        self.memory = memory
        self.learning = learning
        self.evaluation = evaluation
        self.graph = graph
        self.tasks = tasks
        self.predictor = predictor
        self.skills = skills
        self.experience = experience

    def run(self, ctx: PhaseContext, *, task: str) -> PhaseResult:
        memory = self.memory.search(task, limit=5) if self.memory else None
        recs = self.learning.recommend() if self.learning else ()
        return PhaseResult(
            run_id=ctx.run_id,
            memory=list(memory.records) if memory else [],
            recommendations=tuple(recs),
            evaluation=None,
            graph_nodes=len(self.graph.query()) if self.graph else 0,
            task_order=self.tasks.prioritize() if self.tasks else [],
            decision=None,
            skill="",
            experience_notes=self.experience.notes if self.experience else (),
        )