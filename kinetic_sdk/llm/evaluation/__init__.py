"""Evaluation engine (PR #187): reproducible, offline quality evaluation.

Datasets -> evaluators -> runner (sync/async) -> scoring/report, plus
baseline management and regression detection. Deterministic evaluators never
call an LLM; no production hot-path involvement; regression never changes
routing.
"""

from kinetic_sdk.llm.evaluation.baselines import (
    Baseline,
    BaselineError,
    BaselineStore,
    InMemoryBaselineStore,
    JsonFileBaselineStore,
)
from kinetic_sdk.llm.evaluation.datasets import (
    EvaluationDataset,
    EvaluationDatasetError,
)
from kinetic_sdk.llm.evaluation.evaluators import Evaluator, normalize_text
from kinetic_sdk.llm.evaluation.evaluators_builtin import (
    CapabilityComplianceEvaluator,
    ContainsEvaluator,
    CostEvaluator,
    ExactMatchEvaluator,
    LatencyEvaluator,
    LengthConstraintEvaluator,
    ReliabilityEvaluator,
    StructuredOutputEvaluator,
    ToolCallEvaluator,
)
from kinetic_sdk.llm.evaluation.models import (
    EvalCase,
    EvalInstance,
    EvalResult,
)
from kinetic_sdk.llm.evaluation.regression import (
    MetricDelta,
    RegressionReport,
    RegressionStatus,
    compare,
)
from kinetic_sdk.llm.evaluation.reports import EvaluationReport
from kinetic_sdk.llm.evaluation.runners import EvaluationRunner
from kinetic_sdk.llm.evaluation.scorers import (
    pass_rate,
    per_evaluator,
    weighted_total,
)

__all__ = [
    "Baseline",
    "BaselineError",
    "BaselineStore",
    "CapabilityComplianceEvaluator",
    "ContainsEvaluator",
    "CostEvaluator",
    "EvaluationDataset",
    "EvaluationDatasetError",
    "EvaluationReport",
    "EvaluationRunner",
    "Evaluator",
    "EvalCase",
    "EvalInstance",
    "EvalResult",
    "ExactMatchEvaluator",
    "InMemoryBaselineStore",
    "JsonFileBaselineStore",
    "LatencyEvaluator",
    "LengthConstraintEvaluator",
    "MetricDelta",
    "RegressionReport",
    "RegressionStatus",
    "ReliabilityEvaluator",
    "StructuredOutputEvaluator",
    "ToolCallEvaluator",
    "compare",
    "normalize_text",
    "pass_rate",
    "per_evaluator",
    "weighted_total",
]