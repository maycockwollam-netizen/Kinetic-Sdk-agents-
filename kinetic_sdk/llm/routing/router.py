"""Intelligent routing engine orchestrator (PR #185).

:class:`IntelligentRouter` wires the pipeline stages together —
requirements -> discovery -> capability matching/filter -> scoring -> policy ->
selection — producing a structured, explainable :class:`RoutingDecision`.
Execution is NOT part of selection: :meth:`build_client` returns the conversation
client for the chosen provider/model (optionally wrapped in
:class:`~kinetic_sdk.llm.resilience.ResilientLLMClient` for recovery), so the
router never re-implements retry / circuit / concurrency / timeout — the
Reliability layer owns those, and the Agent Engine stays untouched.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from kinetic_sdk.llm.client import LLMClient
from kinetic_sdk.llm.provider import ModelCatalog, ProviderRegistry
from kinetic_sdk.llm.resilience import (
    ProviderHealthTracker,
    ResilientLLMClient,
)
from kinetic_sdk.llm.routing.candidates import (
    CircuitStateFn,
    discover,
)
from kinetic_sdk.llm.routing.policy import (
    BUILTIN_POLICIES,
    NoSuitableModelError,
    RoutingPolicy,
)
from kinetic_sdk.llm.routing.requirements import RequestAnalyzer, RouterRequest
from kinetic_sdk.llm.routing.scoring import (
    DEFAULT_WEIGHTS,
    preference_weights,
    score_candidates,
)

#: client_factory(provider_id, model) -> a conversation LLMClient for that target.
ClientFactory = Callable[[str, str], LLMClient]


@dataclass(frozen=True)
class RoutingDecision:
    """Structured, explainable routing output (no secrets, no prompt)."""

    request_id: str
    policy: str
    selected_provider: str | None
    selected_model: str | None
    candidate_count: int
    rejected: tuple[tuple[str, str, str], ...] = ()  # (provider, model, reason)
    scores: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    selection_reason: str = ""
    selection_error: str | None = None
    routing_duration_ms: float = 0.0

    @property
    def selected(self) -> bool:
        return self.selected_provider is not None and self.selected_model is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "policy": self.policy,
            "selected_provider": self.selected_provider,
            "selected_model": self.selected_model,
            "candidate_count": self.candidate_count,
            "rejected": [list(r) for r in self.rejected],
            "scores": dict(self.scores),
            "selection_reason": self.selection_reason,
            "selection_error": self.selection_error,
            "routing_duration_ms": self.routing_duration_ms,
        }


def policy_by_name(name: str) -> RoutingPolicy:
    key = name.lower().replace("-", "_")
    try:
        return BUILTIN_POLICIES[key]
    except KeyError:
        raise ValueError(f"unknown routing policy {name!r}; known: {sorted(BUILTIN_POLICIES)}") from None


class IntelligentRouter:
    """Compose discovery/matching/scoring/policy into one explainable decision."""

    def __init__(
        self,
        registry: ProviderRegistry,
        catalog: ModelCatalog,
        *,
        policy: RoutingPolicy | None = None,
        health: ProviderHealthTracker | None = None,
        circuit_state: CircuitStateFn | None = None,
        scoring_weights: Mapping[str, float] | None = None,
    ) -> None:
        self.registry = registry
        self.catalog = catalog
        self.policy = policy or BUILTIN_POLICIES["balanced"]
        self.health = health
        self.circuit_state = circuit_state
        self.scoring_weights = scoring_weights

    # --- spec helper ----------------------------------------------------

    def analyze(self, spec: Mapping[str, Any]) -> RouterRequest:
        return RequestAnalyzer.from_spec(spec)

    # --- selection ------------------------------------------------------

    def route(self, request: RouterRequest) -> RoutingDecision:
        start = time.monotonic()
        request_id = uuid.uuid4().hex
        qualified, rejected = discover(
            request, self.registry, self.catalog,
            health=self.health, circuit_state=self.circuit_state,
        )
        duration = round((time.monotonic() - start) * 1000, 3)
        return self._decide(request, request_id, qualified, rejected, duration)

    def _decide(self, request, request_id, qualified, rejected, duration) -> RoutingDecision:
        rejected_tuples = tuple((r.provider_id, r.model, r.reason) for r in rejected)

        def base(selection_error: str | None, selection_reason: str) -> RoutingDecision:
            return RoutingDecision(
                request_id=request_id,
                policy=self.policy.name,
                selected_provider=None, selected_model=None,
                candidate_count=len(qualified),
                rejected=rejected_tuples,
                selection_reason=selection_reason,
                selection_error=selection_error,
                routing_duration_ms=duration,
            )

        if not qualified:
            return base("empty candidate set after filtering", "no qualified candidates")

        weights_base = dict(DEFAULT_WEIGHTS)
        if self.scoring_weights:
            weights_base.update(self.scoring_weights)
        breakdowns = score_candidates(qualified, request,
                                      weights=preference_weights(request, base=weights_base))
        try:
            selection = self.policy.select(qualified, request, breakdowns)
        except NoSuitableModelError as exc:
            return base(str(exc), str(exc))

        scores = {
            f"{c.provider_id}/{c.model}": {
                "score": breakdowns[c.key].total,
                "capability": breakdowns[c.key].capability,
                "note": breakdowns[c.key].note,
            }
            for c in qualified
        }
        return RoutingDecision(
            request_id=request_id,
            policy=self.policy.name,
            selected_provider=selection.candidate.provider_id,
            selected_model=selection.candidate.model,
            candidate_count=len(qualified),
            rejected=rejected_tuples,
            scores=scores,
            selection_reason=selection.reason,
            selection_error=None,
            routing_duration_ms=duration,
        )

    # --- execution integration (delegation, not duplicate resilience) ----

    def build_client(
        self,
        decision: RoutingDecision,
        client_factory: ClientFactory,
        *,
        wrap_resilient: bool = True,
    ) -> LLMClient:
        """Build the conversation client for a decision.

        The supplied ``client_factory(provider, model)`` is responsible for
        producing the real client (wired to the app's config/credentials via
        the Provider Registry). The router itself performs NO retry / circuit /
        concurrency; wrapping in :class:`ResilientLLMClient` hands recovery to
        the Reliability layer.
        """
        if not decision.selected:
            raise NoSuitableModelError(
                decision.selection_error or "no model selected by routing"
            )
        base = client_factory(decision.selected_provider or "", decision.selected_model or "")
        if not wrap_resilient:
            return base
        return ResilientLLMClient(
            base,
            provider=decision.selected_provider,
            model=decision.selected_model,
        )