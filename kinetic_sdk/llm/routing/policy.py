"""Routing policies (PR #185).

A policy picks exactly one of the QUALIFIED candidates (the hard filter has
already excluded everything that cannot serve the request — so a high score can
never override a missing required capability). Every policy is deterministic:
the same survivors + same signals yield the same pick, and ties resolve
lexicographically by (provider_id, model). **No ML ranking** in this PR.

The policy engine never re-implements reliability: it reads the PR #183
resilience/latency signals through the scoring helpers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Mapping, Sequence

from kinetic_sdk.llm.routing.candidates import ModelCandidate
from kinetic_sdk.llm.routing.requirements import RouterRequest
from kinetic_sdk.llm.routing.scoring import (
    ScoreBreakdown,
    estimate_request_cost,
    latency_ms_of,
    reliability_of,
)


class NoSuitableModelError(RuntimeError):
    """No qualified candidate matched the policy/constraints."""


@dataclass(frozen=True)
class Selection:
    candidate: ModelCandidate
    reason: str


class RoutingPolicy(ABC):
    """Base for all routing policies."""

    name: str = "policy"

    @abstractmethod
    def select(
        self,
        candidates: Sequence[ModelCandidate],
        request: RouterRequest,
        breakdowns: Mapping[tuple[str, str], ScoreBreakdown],
    ) -> Selection:
        """Return the chosen candidate (deterministic) or raise NoSuitableModelError."""


def _cap_score(breakdowns, c) -> float:
    return breakdowns[c.key].capability if breakdowns[c.key].capability is not None else -1.0


def _total_score(breakdowns, c) -> float:
    return breakdowns[c.key].total if breakdowns[c.key].total is not None else -1.0


def _best(candidates, breakdowns, *, key) -> Selection:
    ordered = sorted(
        candidates,
        key=lambda c: key(c) + c.key,  # deterministic: primary + (provider, model)
    )
    if not ordered:
        raise NoSuitableModelError("no qualified candidates")
    winner = ordered[0]
    return Selection(winner, reason="")


class BalancedPolicy(RoutingPolicy):
    """Weighted combination of capability/context/cost/latency/reliability."""

    name = "balanced"

    def select(self, candidates, request, breakdowns) -> Selection:
        sel = _best(candidates, breakdowns, key=lambda c: (-_total_score(breakdowns, c),))
        desc = f"balanced total {breakdowns[sel.candidate.key].total:.3f}"
        return Selection(sel.candidate, desc)


class CapabilityFirstPolicy(RoutingPolicy):
    """Prefer the candidate satisfying the request capabilities most fully."""

    name = "capability_first"

    def select(self, candidates, request, breakdowns) -> Selection:
        sel = _best(candidates, breakdowns, key=lambda c: (
            -_cap_score(breakdowns, c), -_total_score(breakdowns, c),
        ))
        return Selection(sel.candidate, "highest capability coverage")


class LowestCostPolicy(RoutingPolicy):
    """Cheapest qualified model (unknown cost ranks LAST — never treated as zero)."""

    name = "lowest_cost"

    def select(self, candidates, request, breakdowns) -> Selection:
        def cost_key(c) -> tuple[float, float]:
            est = estimate_request_cost(c, request)
            return (est if est is not None else float("inf"), -_cap_score(breakdowns, c))

        sel = _best(candidates, breakdowns, key=cost_key)
        return Selection(sel.candidate, "lowest estimated cost")


class LowestLatencyPolicy(RoutingPolicy):
    """Fastest qualified model (unknown latency ranks LAST)."""

    name = "lowest_latency"

    def select(self, candidates, request, breakdowns) -> Selection:
        def lat_key(c) -> tuple[float, float]:
            lat = latency_ms_of(c)
            return (lat if lat is not None else float("inf"), -_cap_score(breakdowns, c))

        sel = _best(candidates, breakdowns, key=lat_key)
        return Selection(sel.candidate, "lowest observed latency")


class ReliabilityFirstPolicy(RoutingPolicy):
    """Most-reliable qualified model by observed success history."""

    name = "reliability_first"

    def select(self, candidates, request, breakdowns) -> Selection:
        def rel_key(c) -> tuple[float, float]:
            rel = reliability_of(c)
            return (-(rel if rel is not None else -1.0), -_cap_score(breakdowns, c))

        sel = _best(candidates, breakdowns, key=rel_key)
        return Selection(sel.candidate, "highest observed reliability")


class ExplicitModelPolicy(RoutingPolicy):
    """Honour the caller's explicit provider/model; NO hidden fallback.

    The explicit candidate is only eligible if it passed the hard filter — if
    it was rejected (missing required capability, circuit OPEN, ...) the policy
    raises (never silently picks something else).
    """

    name = "explicit_model"

    def select(self, candidates, request, breakdowns) -> Selection:
        if not request.has_explicit_target:
            raise NoSuitableModelError("explicit policy used without an explicit target")
        for c in candidates:
            if request.explicit_provider is not None and c.provider_id != request.explicit_provider:
                continue
            if request.explicit_model is not None and c.model != request.explicit_model:
                continue
            return Selection(c, "explicitly requested model")
        raise NoSuitableModelError(
            "explicit model/provider was rejected by the routing constraints "
            "(missing required capability, context/output limits, availability "
            "or circuit state) — no fallback was applied"
        )


#: Registry of built-in policies by name (lowercase).
BUILTIN_POLICIES: dict[str, RoutingPolicy] = {
    p.name: p
    for p in (
        BalancedPolicy(),
        CapabilityFirstPolicy(),
        LowestCostPolicy(),
        LowestLatencyPolicy(),
        ReliabilityFirstPolicy(),
        ExplicitModelPolicy(),
    )
}