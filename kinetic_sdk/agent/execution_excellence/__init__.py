"""KINETIC Agent Execution Excellence Engine (PR #193).

Adaptive Execution · Execution Verification · Intelligent Tool Orchestration ·
Advanced Context Intelligence — unified by one shared ``ExecutionContext`` and a
cross-engine orchestrator, all advisory (execution/permission/idempotency/
scheduler stay in Agent Core + runtime). Reuses #189/#190/#191; the #192
planning integration is an optional import-guarded hook (deferred until #192
merges — no duplicate planner).
"""

from kinetic_sdk.agent.execution_excellence.adaptive import (
    AdaptationDecision,
    AdaptationStatus,
    AdaptiveEngine,
    ExecutionStrategy,
    FailureClass,
    RuntimeFeedback,
    classify_feedback,
    decide,
)
from kinetic_sdk.agent.execution_excellence.context import (
    ExecutionBudget,
    ExecutionContext,
    new_exec_run_id,
)
from kinetic_sdk.agent.execution_excellence.context_intelligence import (
    ContextIntelligence,
    ContextItem,
    ContextSnapshot,
    Relevance,
    budget_and_select,
    preservation_invariants,
)
from kinetic_sdk.agent.execution_excellence.orchestrator import (
    ExecExcellenceOrchestrator,
    Result,
)
from kinetic_sdk.agent.execution_excellence.tool_orchestration import (
    CandidateTool,
    Conflict,
    ToolMatch,
    ToolOrchestrator,
    ToolSequencer,
    detect_conflicts,
    match_and_select,
)
from kinetic_sdk.agent.execution_excellence.verification import (
    EvidenceCollection,
    ExecVerificationState,
    VerificationCriterion,
    VerificationEngine,
    VerificationReport,
    artifact_criteria,
    schema_criteria,
)

__all__ = [
    "AdaptationDecision",
    "AdaptationStatus",
    "AdaptiveEngine",
    "CandidateTool",
    "Conflict",
    "ContextIntelligence",
    "ContextItem",
    "ContextSnapshot",
    "EvidenceCollection",
    "ExecExcellenceOrchestrator",
    "ExecVerificationState",
    "ExecutionBudget",
    "ExecutionContext",
    "ExecutionStrategy",
    "FailureClass",
    "Relevance",
    "Result",
    "RuntimeFeedback",
    "ToolMatch",
    "ToolOrchestrator",
    "ToolSequencer",
    "VerificationCriterion",
    "VerificationEngine",
    "VerificationReport",
    "artifact_criteria",
    "budget_and_select",
    "classify_feedback",
    "decide",
    "detect_conflicts",
    "match_and_select",
    "new_exec_run_id",
    "preservation_invariants",
    "schema_criteria",
]