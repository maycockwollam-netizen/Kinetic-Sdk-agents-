"""KINETIC Agent Intelligence Engine (PR #191).

Six coordinated capabilities over a single shared context:

* **Goal Understanding** — ``intelligence.goal``
* **Reasoning Orchestration** — ``intelligence.reasoning``
* **Decision Making** — ``intelligence.decision``
* **Dynamic Strategy Selection** — ``intelligence.strategy``
* **Uncertainty Handling** — ``intelligence.uncertainty``
* **Reflection & Self-Correction** — ``intelligence.reflection``
* **Unified Orchestration** — ``intelligence.orchestration``

This is an advisory/coordination layer. It never executes tools, never grants
permissions, and never bypasses security/verification — Agent Core remains in
charge of task lifecycle, execution, permission, recovery and session.
"""

from kinetic_sdk.agent.intelligence.context import (
    IntelligenceBudget,
    IntelligenceContext,
)
from kinetic_sdk.agent.intelligence.decision import (
    ApprovalClass,
    DecisionContext,
    DecisionCriterion,
    DecisionEngine,
    DecisionEvidence,
    DecisionOption,
    DecisionResult,
    DecisionRisk,
    evaluate_decision,
)
from kinetic_sdk.agent.intelligence.goal import (
    Goal,
    GoalConstraint,
    GoalContext,
    GoalCriterion,
    GoalDependency,
    GoalPriority,
    GoalProblem,
    GoalStatus,
    GoalUnderstander,
    GoalUnderstandingResult,
    GoalValidator,
    HeuristicGoalUnderstander,
    analyze_goal,
    may_proceed,
)
from kinetic_sdk.agent.intelligence.orchestration import (
    IntelligenceEventSink,
    IntelligenceOrchestrator,
    IntelligenceResult,
    IntelligenceStatus,
    intelligence_goal_brief,
)
from kinetic_sdk.agent.intelligence.reasoning import (
    LLM_OR_DETERMINISTIC,
    ReasoningEvidence,
    ReasoningOutcome,
    ReasoningResult,
    ReasoningStep,
    ReasoningStrategy,
    ReasoningTrace,
    choose_llm_or_deterministic,
    decompose,
)
from kinetic_sdk.agent.intelligence.reflection import (
    CorrectionDecision,
    CorrectionProposal,
    CorrectionTarget,
    FindingKind,
    ReflectionContext,
    ReflectionEngine,
    ReflectionFinding,
    ReflectionHistory,
    ReflectionPolicy,
    ReflectionResult,
    reflect,
)
from kinetic_sdk.agent.intelligence.strategy import (
    DecompositionLevel,
    ExecutionStrategy,
    StrategyCandidate,
    StrategyEvaluation,
    StrategyHistory,
    StrategySafety,
    StrategySelection,
    StrategySelector,
    StrategyTransition,
    select_strategy,
)
from kinetic_sdk.agent.intelligence.uncertainty import (
    ConfidenceAssessment,
    ConfidenceSource,
    Contradiction,
    ResolutionAction,
    UncertaintyAssessment,
    UncertaintyCategory,
    UncertaintyResolver,
    UncertaintySignal,
    assess,
    resolve_action,
)

__all__ = [
    "ApprovalClass",
    "ConfidenceAssessment",
    "ConfidenceSource",
    "Contradiction",
    "CorrectionDecision",
    "CorrectionProposal",
    "CorrectionTarget",
    "DecompositionLevel",
    "DecisionContext",
    "DecisionCriterion",
    "DecisionEngine",
    "DecisionEvidence",
    "DecisionOption",
    "DecisionResult",
    "DecisionRisk",
    "ExecutionStrategy",
    "FindingKind",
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
    "HeuristicGoalUnderstander",
    "IntelligenceBudget",
    "IntelligenceContext",
    "IntelligenceEventSink",
    "IntelligenceOrchestrator",
    "IntelligenceResult",
    "IntelligenceStatus",
    "intelligence_goal_brief",
    "LLM_OR_DETERMINISTIC",
    "ReasoningEvidence",
    "ReasoningOutcome",
    "ReasoningResult",
    "ReasoningStep",
    "ReasoningStrategy",
    "ReasoningTrace",
    "ReflectionContext",
    "ReflectionEngine",
    "ReflectionFinding",
    "ReflectionHistory",
    "ReflectionPolicy",
    "ReflectionResult",
    "ResolutionAction",
    "StrategyCandidate",
    "StrategyEvaluation",
    "StrategyHistory",
    "StrategySafety",
    "StrategySelection",
    "StrategySelector",
    "StrategyTransition",
    "UncertaintyAssessment",
    "UncertaintyCategory",
    "UncertaintyResolver",
    "UncertaintySignal",
    "analyze_goal",
    "assess",
    "choose_llm_or_deterministic",
    "decompose",
    "evaluate_decision",
    "may_proceed",
    "reflect",
    "resolve_action",
    "select_strategy",
]