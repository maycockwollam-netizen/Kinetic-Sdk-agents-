"""Router request / requirement analysis (PR #185).

The router must never invent requirements: it normalises what a caller actually
asks for. :class:`RouterRequest` is the immutable, validated statement of a
request's needs; :class:`RequestAnalyzer` turns a convenience spec into one,
distinguishing **required** capabilities (must MATCH or the model is excluded)
from **preferred** (influence score only). Explicit provider/model constraints
are carried verbatim and always take precedence over any heuristic — the
router never guesses them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

#: Canonical capability-name vocabulary shared across the routing engine.
CAPABILITY_NAMES = ("streaming", "tool_calling", "vision", "reasoning", "structured_output")


class RouterRequestError(ValueError):
    """An invalid / contradictory router request."""


_NON_NEG_INT = ("min_context_window", "max_output_tokens")
_PREFERENCES = ("low", "medium", "high", "any")
_LEVELS = ("low", "medium", "high")


@dataclass(frozen=True)
class RouterRequest:
    """Validated requirements for one request to route."""

    required_capabilities: frozenset[str] = frozenset()
    preferred_capabilities: frozenset[str] = frozenset()
    #: Capabilities explicitly FORBIDDEN — a model that declares one is filtered
    #: out (distinct from unset / preferred, which never reward a capability).
    forbidden_capabilities: frozenset[str] = frozenset()
    input_modalities: frozenset[str] = frozenset()
    output_modalities: frozenset[str] = frozenset()
    min_context_window: int | None = None
    max_output_tokens: int | None = None
    latency_preference: str | None = None  # low|medium|high
    cost_preference: str | None = None
    reliability_preference: str | None = None
    explicit_provider: str | None = None
    explicit_model: str | None = None
    hints: Mapping[str, Any] = field(default_factory=dict)

    @property
    def has_explicit_target(self) -> bool:
        return self.explicit_provider is not None or self.explicit_model is not None


class RequestAnalyzer:
    """Build a validated :class:`RouterRequest` from a convenience spec.

    Heuristics are only a safe fallback for a request that carries no metadata;
    anything the caller sets explicitly wins. No keyword sniffing of free text
    and no LLM call in the hot path.
    """

    @classmethod
    def from_spec(cls, spec: Mapping[str, Any]) -> RouterRequest:
        unknown = set(spec) - {
            "required_capabilities", "preferred_capabilities",
            "tool_calling", "structured_output", "streaming", "vision", "reasoning",
            "input_modalities", "output_modalities",
            "min_context_window", "max_output_tokens",
            "latency", "cost", "reliability",
            "explicit_provider", "explicit_model", "hints",
        }
        if unknown:
            raise RouterRequestError(f"unknown routing spec keys: {sorted(unknown)}")

        required = set(spec.get("required_capabilities", ()))
        preferred = set(spec.get("preferred_capabilities", ()))
        forbidden = set(spec.get("forbidden_capabilities", ())) if spec.get("forbidden_capabilities") is not None else set()
        for boolean_cap in ("tool_calling", "structured_output", "streaming", "vision", "reasoning"):
            value = spec.get(boolean_cap)
            if value is True:
                required.add(boolean_cap)
            elif value is False:
                # Explicitly forbidden — distinctly NOT "preferred". A model
                # declaring this capability is filtered out, never rewarded.
                forbidden.add(boolean_cap)
        required -= {"any"}
        preferred -= required  # preferred must not duplicate required
        forbidden -= required  # forbidden must not conflict with required

        min_ctx = spec.get("min_context_window")
        max_out = spec.get("max_output_tokens")
        if min_ctx is not None and (min_ctx <= 0):
            raise RouterRequestError("min_context_window must be positive or None")
        if max_out is not None and (max_out <= 0):
            raise RouterRequestError("max_output_tokens must be positive or None")

        def pref(name: str) -> str | None:
            value = spec.get(name)
            if value is None or value == "any":
                return None
            if value not in _PREFERENCES:  # low | medium | high | any
                raise RouterRequestError(
                    f"{name} must be one of {_PREFERENCES}, got {value!r}"
                )
            if value == "any":
                return None
            return value

        return RouterRequest(
            required_capabilities=frozenset(required),
            preferred_capabilities=frozenset(preferred),
            forbidden_capabilities=frozenset(forbidden),
            input_modalities=frozenset(spec.get("input_modalities", ())),
            output_modalities=frozenset(spec.get("output_modalities", ())),
            min_context_window=min_ctx,
            max_output_tokens=max_out,
            latency_preference=pref("latency"),
            cost_preference=pref("cost"),
            reliability_preference=pref("reliability"),
            explicit_provider=spec.get("explicit_provider"),
            explicit_model=spec.get("explicit_model"),
            hints=dict(spec.get("hints", {})),
        )

    @classmethod
    def analyze(cls, spec: Mapping[str, Any]) -> RouterRequest:
        return cls.from_spec(spec)