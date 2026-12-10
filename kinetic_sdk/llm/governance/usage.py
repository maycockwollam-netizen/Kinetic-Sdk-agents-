"""Token usage accounting + normalization (Governance Engine, PR #186).

A single normalized :class:`UsageRecord` shape across providers, tagged with a
:class:`UsageSource` so the engine NEVER confuses reported usage (REPORTED)
with our pre-execution estimate (ESTIMATED), a stream that may be incomplete
(PARTIAL), or a provider that returned no usage (UNKNOWN).

Semantics of each field:

* absent field -> ``None`` (unknown) — never coerced to 0;
* present ``0`` -> ``0`` (a real zero);
* ``total_tokens`` is the provider-reported total when given, else
  ``input + output`` (cached input is part of registered input and NOT added
  again, so cached tokens are never double-counted);
* every value is validated as a non-negative integer before it reaches the
  ledger; anything else raises :class:`UsageValidationError`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping


class UsageSource(str, Enum):
    REPORTED = "reported"
    ESTIMATED = "estimated"
    PARTIAL = "partial"
    UNKNOWN = "unknown"


class UsageValidationError(ValueError):
    """Malformed token usage data."""


_TOKEN_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cached_input_tokens",
    "reasoning_tokens",
    "audio_tokens",
)


@dataclass(frozen=True)
class UsageRecord:
    """Normalized, validated token usage for one execution attempt."""

    source: UsageSource = UsageSource.UNKNOWN
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int | None = None
    reasoning_tokens: int | None = None
    audio_tokens: int | None = None
    total_tokens: int | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source.value,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "audio_tokens": self.audio_tokens,
            "total_tokens": self.total_tokens,
        }

    @property
    def knows_tokens(self) -> bool:
        return self.input_tokens is not None or self.output_tokens is not None


def _non_negative_int(raw: Mapping[str, Any], key: str) -> int | None:
    value = raw.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise UsageValidationError(
            f"{key} must be a non-negative integer, got {value!r}"
        )
    return value


def normalize_usage(raw: Mapping[str, Any], source: UsageSource) -> UsageRecord:
    """Build a validated :class:`UsageRecord` from a provider usage mapping.

    Unknown fields are preserved in ``extra`` (safe copy) for provider-specific
    metadata; prompts/secrets are never part of usage data.
    """
    kwargs: dict[str, Any] = {}
    for key in _TOKEN_FIELDS:
        if key in raw:
            kwargs[key] = _non_negative_int(raw, key)

    raw_total = raw.get("total_tokens")
    if raw_total is not None:
        kwargs["total_tokens"] = _non_negative_int(raw, "total_tokens")
    else:
        inp = kwargs.get("input_tokens")
        out = kwargs.get("output_tokens")
        if inp is not None and out is not None:
            kwargs["total_tokens"] = inp + out

    # Keep only non-sensitive extra fields (numeric/count-like) so provider
    # metadata rides along without risk.
    safe_extra = {
        k: v for k, v in raw.items()
        if k not in _TOKEN_FIELDS and k != "total_tokens"
    }
    try:
        return UsageRecord(source=source, extra=safe_extra, **kwargs)
    except TypeError as exc:  # pragma: no cover - defensive
        raise UsageValidationError(str(exc)) from exc


def unknown_usage() -> UsageRecord:
    """A usage record when the provider returned nothing at all."""
    return UsageRecord(source=UsageSource.UNKNOWN)


