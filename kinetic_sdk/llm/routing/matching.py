"""Structured capability matching (PR #185).

Classifies each required/preferred capability of a request against a
candidate model's declared capabilities into MATCH / PARTIAL_MATCH / NO_MATCH /
UNKNOWN. Two iron rules:

* **UNKNOWN is not MATCH** — a model with no (or missing) capability metadata
  never counts as having a required capability; the engine never infers a
  capability the model didn't declare.
* **Required must MATCH** — filtering keeps only candidates whose every
  required capability is MATCH.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence

from kinetic_sdk.llm.provider import ProviderCapabilities
from kinetic_sdk.llm.routing.requirements import CAPABILITY_NAMES, RouterRequest


class CapabilityMatchStatus(str, Enum):
    MATCH = "match"
    PARTIAL_MATCH = "partial_match"
    NO_MATCH = "no_match"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class CapabilityMatch:
    """One capability's verdict for a candidate."""

    capability: str
    required: bool
    status: CapabilityMatchStatus

    @property
    def is_match(self) -> bool:
        return self.status is CapabilityMatchStatus.MATCH


#: Canonical capability name -> capability-object attribute.
_CAPABILITY_ATTR = {
    "streaming": "supports_streaming",
    "tool_calling": "supports_tool_calling",
    "vision": "supports_vision",
    "reasoning": "supports_reasoning",
    "structured_output": "supports_structured_output",
}


def resolve_capability(caps: ProviderCapabilities | None, name: str) -> bool | None:
    """Return whether a candidate claims *name* (``None`` = unknown / missing)."""
    if caps is None:
        return None
    attr = _CAPABILITY_ATTR.get(name, name)
    flag = getattr(caps, attr, None)
    if flag is None:
        return None
    return bool(flag)


def match_matrix(
    request: RouterRequest,
    caps: ProviderCapabilities | None,
    *,
    vocabulary: Sequence[str] = CAPABILITY_NAMES,
) -> list[CapabilityMatch]:
    """One :class:`CapabilityMatch` per required/preferred capability."""
    result: list[CapabilityMatch] = []
    for name in vocabulary:
        if name in request.required_capabilities:
            result.append(CapabilityMatch(name, True, _status(resolve_capability(caps, name))))
        elif name in request.preferred_capabilities:
            result.append(CapabilityMatch(name, False, _status(resolve_capability(caps, name))))
    return result


def _status(known: bool | None) -> CapabilityMatchStatus:
    if known is None:
        return CapabilityMatchStatus.UNKNOWN
    return CapabilityMatchStatus.MATCH if known else CapabilityMatchStatus.NO_MATCH


def required_met(matrix: Sequence[CapabilityMatch]) -> bool:
    """True only when every *required* capability is MATCH."""
    for m in matrix:
        if m.required and not m.is_match:
            return False
    return True


def capability_coverage(request: RouterRequest, caps: ProviderCapabilities | None) -> float:
    """Fraction of required+preferred capabilities that match (0..1).

    UNKNOWN/NO_MATCH on a required capability cannot reach here (filtered out);
    this score reflects how fully the candidate satisfies the request.
    """
    matrix = match_matrix(request, caps)
    if not matrix:
        return 1.0
    matched = sum(1 for m in matrix if m.is_match)
    partial = sum(0.5 for m in matrix if m.status is CapabilityMatchStatus.PARTIAL_MATCH)
    return (matched + partial) / len(matrix)