"""Intelligent Model Routing Engine (PR #185).

A deterministic, explainable model/provider selection engine that composes the
Provider Infrastructure (PR #184 - registry/catalog) and the Reliability
Layer (PR #183 - latency/health/circuit signals), fully independent of the
Agent Engine. Selection is a pure pipeline: requirements -> discovery ->
capability matching / hard filtering -> deterministic scoring -> policy.
Execution is delegated: ``build_client`` returns a conversation client
(optionally wrapped in :class:`~kinetic_sdk.llm.resilience.ResilientLLMClient`),
so the router never re-implements retry / circuit / concurrency / timeout.
"""

from kinetic_sdk.llm.routing.candidates import (
    CandidateHealth,
    CircuitStateFn,
    ModelCandidate,
    RejectedCandidate,
    discover,
)
from kinetic_sdk.llm.routing.matching import (
    CapabilityMatch,
    CapabilityMatchStatus,
    capability_coverage,
    match_matrix,
    required_met,
    resolve_capability,
)
from kinetic_sdk.llm.routing.policy import (
    BUILTIN_POLICIES,
    BalancedPolicy,
    CapabilityFirstPolicy,
    ExplicitModelPolicy,
    LowestCostPolicy,
    LowestLatencyPolicy,
    NoSuitableModelError,
    ReliabilityFirstPolicy,
    RoutingPolicy,
    Selection,
)
from kinetic_sdk.llm.routing.requirements import (
    CAPABILITY_NAMES,
    RequestAnalyzer,
    RouterRequest,
    RouterRequestError,
)
from kinetic_sdk.llm.routing.router import (
    ClientFactory,
    IntelligentRouter,
    RoutingDecision,
    policy_by_name,
)
from kinetic_sdk.llm.routing.scoring import (
    MIN_RELIABILITY_SAMPLES,
    ScoreBreakdown,
    estimate_request_cost,
    latency_ms_of,
    reliability_of,
    score_candidates,
)

__all__ = [
    "BalancedPolicy",
    "BUILTIN_POLICIES",
    "CAPABILITY_NAMES",
    "CandidateHealth",
    "CapabilityFirstPolicy",
    "CapabilityMatch",
    "CapabilityMatchStatus",
    "CircuitStateFn",
    "ClientFactory",
    "ExplicitModelPolicy",
    "IntelligentRouter",
    "LowestCostPolicy",
    "LowestLatencyPolicy",
    "MIN_RELIABILITY_SAMPLES",
    "ModelCandidate",
    "NoSuitableModelError",
    "RejectedCandidate",
    "ReliabilityFirstPolicy",
    "RequestAnalyzer",
    "RouterRequest",
    "RouterRequestError",
    "RoutingDecision",
    "RoutingPolicy",
    "ScoreBreakdown",
    "Selection",
    "capability_coverage",
    "discover",
    "estimate_request_cost",
    "latency_ms_of",
    "match_matrix",
    "policy_by_name",
    "reliability_of",
    "required_met",
    "resolve_capability",
    "score_candidates",
]