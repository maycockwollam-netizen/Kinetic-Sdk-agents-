"""Candidate discovery + hard filtering (PR #185).

Discovery enumerates ONLY models the operator owns in the
:class:`~kinetic_sdk.llm.provider.catalog.ModelCatalog` for REGISTERED
providers (or the explicit provider/model when constrained). Hard filters then
drop candidates that cannot serve the request — never scoring them:

* required capabilities must MATCH (UNKNOWN is not a match);
* context window and max output tokens must be known and sufficient **when the
  request demands them** (UNKNOWN is rejected, not assumed);
* a circuit-OPEN provider/model is excluded;
* retired / (by default) deprecated models are excluded.

Scoring sees only survivors; every rejection is recorded with its reason so the
decision stays explainable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from kinetic_sdk.llm.provider import (
    ModelCatalog,
    ModelInfo,
    ProviderCapabilities,
    ProviderRegistry,
)
from kinetic_sdk.llm.resilience import ProviderHealthTracker, ProviderKey
from kinetic_sdk.llm.routing.matching import (
    match_matrix,
    required_met,
    resolve_capability,
)
from kinetic_sdk.llm.routing.requirements import RouterRequest

#: circuit_state(provider_id, model) -> "open"|"half_open"|"closed"|None
CircuitStateFn = Callable[[str, str], str | None]


@dataclass(frozen=True)
class CandidateHealth:
    """Real reliability/latency signals for a candidate (never fabricated)."""

    snapshot: Any = None  # HealthSnapshot | None
    circuit_state: str | None = None

    @property
    def has_data(self) -> bool:
        return self.snapshot is not None


@dataclass(frozen=True)
class ModelCandidate:
    provider_id: str
    model: str
    capabilities: ProviderCapabilities | None
    model_info: ModelInfo | None
    health: CandidateHealth = CandidateHealth()

    @property
    def key(self) -> tuple[str, str]:
        return (self.provider_id, self.model)

    @property
    def cost(self) -> dict[str, float]:
        return dict(self.model_info.pricing) if self.model_info is not None else {}


@dataclass(frozen=True)
class RejectedCandidate:
    provider_id: str
    model: str
    reason: str


def _effective_context(candidate: ModelCandidate) -> int | None:
    if candidate.capabilities is not None and candidate.capabilities.context_window:
        return candidate.capabilities.context_window
    return None


def _effective_max_output(candidate: ModelCandidate) -> int | None:
    if candidate.capabilities is not None and candidate.capabilities.max_output_tokens:
        return candidate.capabilities.max_output_tokens
    return None


def discover(
    request: RouterRequest,
    registry: ProviderRegistry,
    catalog: ModelCatalog,
    *,
    health: ProviderHealthTracker | None = None,
    circuit_state: CircuitStateFn | None = None,
) -> tuple[list[ModelCandidate], list[RejectedCandidate]]:
    """Return ``(qualified_candidates, rejected_with_reasons)``."""
    registered = set(registry.list_registered())
    pairs: list[tuple[str, str]] = []

    if request.explicit_model is not None or request.explicit_provider is not None:
        # Explicit constraints: enumerate exactly what the caller named.
        if request.explicit_provider is not None:
            if request.explicit_provider not in registered:
                return [], [
                    RejectedCandidate(request.explicit_provider, request.explicit_model or "",
                                      "provider not registered")
                ]
            if request.explicit_model is None:
                return [], [
                    RejectedCandidate(request.explicit_provider, "", "explicit provider without a model")
                ]
            pairs = [(request.explicit_provider, request.explicit_model)]
        else:  # model only: any registered provider whose catalog has it
            for pid in sorted(registered):
                if request.explicit_model in set(catalog.known_models(pid)):
                    pairs.append((pid, request.explicit_model))
            if not pairs:
                return [], [
                    RejectedCandidate("", request.explicit_model or "",
                                      "explicit model not found in any registered provider catalog")
                ]
    else:
        # No constraint: every registered provider x every catalog-owned model.
        for pid in sorted(registered):
            for model in catalog.known_models(pid):
                pairs.append((pid, model))

    qualified: list[ModelCandidate] = []
    rejected: list[RejectedCandidate] = []
    for pid, model in pairs:
        candidate, reasons = _build_and_filter(
            request, registry, catalog, pid, model, health, circuit_state
        )
        if candidate is None:
            for reason in reasons:
                rejected.append(RejectedCandidate(pid, model, reason))
            continue
        qualified.append(candidate)
    return qualified, rejected


def _build_and_filter(
    request: RouterRequest,
    registry: ProviderRegistry,
    catalog: ModelCatalog,
    pid: str,
    model: str,
    health: ProviderHealthTracker | None,
    circuit_state: CircuitStateFn | None,
) -> tuple[ModelCandidate | None, list[str]]:
    reasons: list[str] = []
    if pid not in registry.list_registered():
        reasons.append("provider not registered")
        return None, reasons

    model_info: ModelInfo | None = None
    try:
        model_info = catalog.get(pid, model)
    except Exception:  # noqa: BLE001 - explicit model may be unregistered with catalog
        model_info = None

    capabilities = model_info.to_capabilities() if model_info is not None else None
    candidate = ModelCandidate(
        provider_id=pid, model=model,
        capabilities=capabilities, model_info=model_info,
        health=CandidateHealth(
            snapshot=health.snapshot(ProviderKey(provider=pid, model=model)) if health else None,
            circuit_state=circuit_state(pid, model) if circuit_state else None,
        ),
    )

    if request.has_explicit_target and request.explicit_provider is not None and request.explicit_provider != pid:
        return None, ["does not match explicit provider"]

    # Required capability matching (UNKNOWN not allowed for required).
    matrix = match_matrix(request, capabilities)
    if not required_met(matrix):
        missing = [
            m.capability for m in matrix if m.required and not m.is_match
        ]
        reasons.append(f"missing required capability(s): {sorted(missing) or 'unknown'}")
    # Explicitly forbidden capability: filter out models that declare one.
    for name in request.forbidden_capabilities:
        if resolve_capability(capabilities, name) is True:
            reasons.append(f"forbidden capability {name}")
    # Required input modality: must be supported; UNKNOWN fails closed.
    for mod in request.input_modalities:
        if capabilities is None or mod not in capabilities.input_modalities:
            reasons.append(f"input modality {mod!r} not supported/unknown")
    # Required output modality: the capability contract cannot confirm it, so a
    # required output modality fails CLOSED (never assumed supported).
    for mod in request.output_modalities:
        reasons.append(f"output modality {mod!r} not supported/unknown")
    # Context window.
    if request.min_context_window is not None:
        ctx = _effective_context(candidate)
        if ctx is None:
            reasons.append("context window unknown")
        elif ctx < request.min_context_window:
            reasons.append(f"context window {ctx} < required {request.min_context_window}")
    # Max output tokens.
    if request.max_output_tokens is not None:
        mx = _effective_max_output(candidate)
        if mx is None:
            reasons.append("max output tokens unknown")
        elif mx < request.max_output_tokens:
            reasons.append(f"max output {mx} < required {request.max_output_tokens}")
    # Availability (operator metadata; no guessing).
    if model_info is not None:
        status = (model_info.status or "active").lower()
        if status == "retired":
            reasons.append("model retired")
        if status == "deprecated" and not request.hints.get("allow_deprecated"):
            reasons.append("model deprecated")
    # Circuit OPEN excludes.
    if candidate.health.circuit_state == "open":
        reasons.append("circuit open")

    if reasons:
        return None, reasons
    return candidate, []