"""KINETIC Advanced Planning & Task Decomposition Engine (PR #192).

M1 Advanced Decomposition · M2 Dependency Graph · M3 Parallel Planning ·
M4 Constraint-Aware Planning · M5 Plan Optimization · M6 Plan Verification ·
M7 Dynamic Replanning + Orchestration.

Produces/verifies the Agent Core ``TaskPlan`` (no second task lifecycle, no
second scheduler). Pure, runtime-agnostic; all engines are deterministic.
"""

from kinetic_sdk.agent.planning_engine.constraints import (
    ConstraintEvaluation,
    ConstraintEvaluator,
)
from kinetic_sdk.agent.planning_engine.decomposition import (
    DecompositionError,
    TaskDecomposer,
    flatten_to_plan,
)
from kinetic_sdk.agent.planning_engine.graph import (
    GraphValidationResult,
    PlanningGraph,
)
from kinetic_sdk.agent.planning_engine.models import (
    ConstraintKind,
    ConstraintScope,
    ConstraintViolation,
    DecompositionContext,
    DecompositionResult,
    Dependency,
    DependencyEdge,
    ExecutionGroup,
    GroupKind,
    ParallelEligibility,
    PlanningConstraint,
    PlanReadiness,
    PlanVerificationFinding,
    TaskNode,
    VerificationSeverity,
    plan_id,
)
from kinetic_sdk.agent.planning_engine.optimizer import (
    OptimizationResult,
    PlanOptimizer,
)
from kinetic_sdk.agent.planning_engine.orchestrator import (
    AdvancedPlanner,
    PlanningEventSink,
    PlanningOrchestrator,
    PlanOutput,
)
from kinetic_sdk.agent.planning_engine.parallel import (
    ParallelPlanner,
    ParallelPlanningResult,
    ParallelPolicy,
)
from kinetic_sdk.agent.planning_engine.replanner import Replanner, ReplanResult
from kinetic_sdk.agent.planning_engine.verifier import (
    PlanVerificationResult,
    PlanVerifier,
)

__all__ = [
    "AdvancedPlanner",
    "ConstraintEvaluation",
    "ConstraintEvaluator",
    "ConstraintKind",
    "ConstraintScope",
    "ConstraintViolation",
    "Dependency",
    "DependencyEdge",
    "DecompositionContext",
    "DecompositionError",
    "DecompositionResult",
    "ExecutionGroup",
    "GraphValidationResult",
    "GroupKind",
    "OptimizationResult",
    "ParallelEligibility",
    "ParallelPlanningResult",
    "ParallelPlanner",
    "ParallelPolicy",
    "PlanOutput",
    "PlanReadiness",
    "PlanOptimizer",
    "PlanVerificationFinding",
    "PlanVerificationResult",
    "PlanVerifier",
    "PlanningConstraint",
    "PlanningEventSink",
    "PlanningGraph",
    "PlanningOrchestrator",
    "ReplanResult",
    "Replanner",
    "TaskDecomposer",
    "TaskNode",
    "VerificationSeverity",
    "flatten_to_plan",
    "plan_id",
]