"""KINETIC Phase 1 — Advanced Agent Intelligence & Autonomy (PR #194-#201).

Eight coordinated engines under one shared PhaseContext, all advisory:
- #194 Memory Intelligence (agent.autonomy.memory_intelligence)
- #195 Learning (agent.autonomy.learning)
- #196 Self-Evaluation (agent.autonomy.self_evaluation)
- #197 Knowledge Graph (agent.autonomy.knowledge_graph)
- #198 Task Management (agent.autonomy.task_management)
- #199 Predictive Decision (agent.autonomy.predictive_decision)
- #200 Skill Intelligence (agent.autonomy.skill_intelligence)
- #201 Experience Optimization (agent.autonomy.experience)
plus a cross-engine AutonomyOrchestrator (agent.autonomy.orchestrator).

Anything actionable goes through Agent Core / existing policy; no engine grants
permissions, executes tools, or modifies security policy.
"""

from kinetic_sdk.agent.autonomy.context import (
    PhaseBudget,
    PhaseContext,
    new_phase_run_id,
)
from kinetic_sdk.agent.autonomy.experience import ExperienceOptimizer, InteractionNote
from kinetic_sdk.agent.autonomy.knowledge_graph import (
    GraphNode,
    GraphRel,
    KGFact,
    KnowledgeGraph,
)
from kinetic_sdk.agent.autonomy.learning import (
    ExperienceRecord,
    LearningEngine,
    LearningRecommendation,
    LearningSignal,
)
from kinetic_sdk.agent.autonomy.memory_intelligence import (
    MemoryIntelligence,
    MemoryRecord,
    MemoryRetrievalResult,
)
from kinetic_sdk.agent.autonomy.orchestrator import AutonomyOrchestrator, PhaseResult
from kinetic_sdk.agent.autonomy.predictive_decision import (
    Candidate,
    DecisionSupport,
    PredictiveDecision,
    Predictor,
)
from kinetic_sdk.agent.autonomy.self_evaluation import (
    EvalStatus,
    SelfEvaluation,
    SelfEvaluator,
)
from kinetic_sdk.agent.autonomy.skill_intelligence import (
    SkillInfo,
    SkillIntelligence,
    SkillRegistryResult,
)
from kinetic_sdk.agent.autonomy.task_management import (
    TaskManagement,
    TaskPriority,
    TaskState,
)

__all__ = [
    "AutonomyOrchestrator",
    "Candidate",
    "DecisionSupport",
    "EvalStatus",
    "ExperienceOptimizer",
    "ExperienceRecord",
    "GraphNode",
    "GraphRel",
    "InteractionNote",
    "KGFact",
    "KnowledgeGraph",
    "LearningEngine",
    "LearningRecommendation",
    "LearningSignal",
    "MemoryIntelligence",
    "MemoryRecord",
    "MemoryRetrievalResult",
    "PhaseBudget",
    "PhaseContext",
    "PhaseResult",
    "PredictiveDecision",
    "Predictor",
    "SelfEvaluation",
    "SelfEvaluator",
    "SkillInfo",
    "SkillIntelligence",
    "SkillRegistryResult",
    "TaskManagement",
    "TaskPriority",
    "TaskState",
    "new_phase_run_id",
]