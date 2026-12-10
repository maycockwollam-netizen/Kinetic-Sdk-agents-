"""Decimal cost calculation (Governance Engine, PR #186).

Cost is a routing/governance SIGNAL, never a billing invoice. It is computed as
``tokens x pricing-metadata`` in :class:`~kinetic_sdk.llm.governance.money.Money`
(Decimal) with an explicit currency and a pricing version.

Guarantees:

* monetary arithmetic is Decimal / fixed-point only (no floats);
* missing pricing -> ``CostResult.unknown_cost`` (never "free");
* an ESTIMATED usage basis is never reported as an ACTUAL cost;
* cached/reasoning tokens are only added to the total when the pricing metadata
  prices them SEPARATELY (so a provider that folds them into base prices does
  not get double-counted);
* each component is rounded at the money quantum, then summed.

Pricing comes from PR #184 ``ModelInfo.pricing`` (input/output per-1k) via
:meth:`PricingInfo.from_model_info`; the engine never scrapes or guesses rates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping

from kinetic_sdk.llm.governance.money import DEFAULT_QUANTUM, Money
from kinetic_sdk.llm.governance.usage import UsageRecord, UsageSource


class PricingError(ValueError):
    """Invalid or missing pricing metadata."""


def _non_negative_decimal(value: Any, name: str) -> Decimal:
    """Coerce a price to a finite non-negative Decimal.

    Pricing metadata legitimately arrives as a ``float`` (PR #184 stores
    ``ModelInfo.pricing`` as ``dict[str, float]``); binary-float noise is
    cleaned by routing it through ``str()`` BEFORE ``Decimal`` (never scaled
    or summed at float precision). Booleans are rejected; NaN/Infinity are
    rejected.
    """
    try:
        if isinstance(value, bool):
            raise InvalidOperation("bool is not a price")
        if isinstance(value, float):
            d = Decimal(str(value))
        else:
            d = Decimal(value)  # type: ignore[arg-type]  # int/str/Decimal
    except (TypeError, InvalidOperation) as exc:
        raise PricingError(f"{name} is not a valid price: {value!r}") from exc
    if not d.is_finite() or d < 0:
        raise PricingError(f"{name} must be a finite non-negative number, got {value!r}")
    return d


@dataclass(frozen=True)
class PricingInfo:
    """One provider's pricing metadata for a model (Decimal per-1k tokens)."""

    input_price_per_1k: Decimal
    output_price_per_1k: Decimal
    currency: str = "USD"
    cached_input_price_per_1k: Decimal | None = None
    reasoning_price_per_1k: Decimal | None = None
    source: str | None = None
    revision: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "input_price_per_1k",
                           _non_negative_decimal(self.input_price_per_1k, "input price"))
        object.__setattr__(self, "output_price_per_1k",
                           _non_negative_decimal(self.output_price_per_1k, "output price"))
        for name in ("cached_input_price_per_1k", "reasoning_price_per_1k"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _non_negative_decimal(value, name))

    @classmethod
    def from_model_info(cls, pricing: Mapping[str, Any], *, currency: str = "USD") -> "PricingInfo | None":
        """Parse a ``ModelInfo.pricing`` dict; ``None`` when no base rates exist.

        Accepted keys: ``input_price``/``input_per_1k``, ``output_price``/
        ``output_per_1k``, ``cached_price``/``cached_input_per_1k``,
        ``reasoning_price``, ``currency``, ``source``, ``revision``.
        """
        if not pricing:
            return None
        inp = pricing.get("input_price", pricing.get("input_per_1k"))
        out = pricing.get("output_price", pricing.get("output_per_1k"))
        if inp is None and out is None:
            return None
        cached = pricing.get("cached_price", pricing.get("cached_input_per_1k"))
        reasoning = pricing.get("reasoning_price", pricing.get("reasoning_per_1k"))
        return cls(
            input_price_per_1k=_non_negative_decimal(inp if inp is not None else 0, "input price"),
            output_price_per_1k=_non_negative_decimal(out if out is not None else 0, "output price"),
            currency=pricing.get("currency", currency),
            cached_input_price_per_1k=_non_negative_decimal(cached, "cached price") if cached is not None else None,
            reasoning_price_per_1k=_non_negative_decimal(reasoning, "reasoning price") if reasoning is not None else None,
            source=pricing.get("source"),
            revision=pricing.get("revision"),
        )


@dataclass(frozen=True)
class CostResult:
    """Outcome of a cost calculation (never a provider invoice)."""

    amount: Money | None = None
    unknown_cost: bool = False
    basis: UsageSource = UsageSource.UNKNOWN
    currency: str = "USD"
    pricing_version: str | None = None
    breakdown: Mapping[str, Money] = field(default_factory=dict)

    @property
    def is_actual(self) -> bool:
        return self.basis is UsageSource.REPORTED and not self.unknown_cost

    def to_dict(self) -> dict[str, Any]:
        return {
            "amount": self.amount.serialize() if self.amount is not None else None,
            "unknown_cost": self.unknown_cost,
            "basis": self.basis.value,
            "currency": self.currency,
            "pricing_version": self.pricing_version,
            "breakdown": {k: v.serialize() for k, v in self.breakdown.items()},
        }


def _per_1000(tokens: int | None, price_per_1k: Decimal) -> Decimal | None:
    if tokens is None:
        return None
    return Decimal(tokens) * price_per_1k / Decimal(1000)


class CostCalculator:
    """Compute estimated / actual cost from usage + pricing (Decimal)."""

    def __init__(self, quantum: Decimal = DEFAULT_QUANTUM) -> None:
        self.quantum = quantum

    def calculate(self, usage: UsageRecord, pricing: PricingInfo | None) -> CostResult:
        if pricing is None:
            return CostResult(unknown_cost=True, basis=usage.source,
                              currency="USD", pricing_version=None)
        if not usage.knows_tokens:
            # Missing usage: we cannot honestly price it.
            return CostResult(unknown_cost=True, basis=usage.source,
                              currency=pricing.currency,
                              pricing_version=_version(pricing))

        breakdown: dict[str, Money] = {}
        if usage.input_tokens is not None:
            d = Decimal(usage.input_tokens) * pricing.input_price_per_1k / Decimal(1000)
            breakdown["input"] = Money(d, pricing.currency).rounded(self.quantum)
        if usage.output_tokens is not None:
            d = Decimal(usage.output_tokens) * pricing.output_price_per_1k / Decimal(1000)
            breakdown["output"] = Money(d, pricing.currency).rounded(self.quantum)
        # Cached/reasoning are added ONLY when priced separately.
        if usage.cached_input_tokens is not None and pricing.cached_input_price_per_1k is not None:
            d = Decimal(usage.cached_input_tokens) * pricing.cached_input_price_per_1k / Decimal(1000)
            breakdown["cached_input"] = Money(d, pricing.currency).rounded(self.quantum)
        if usage.reasoning_tokens is not None and pricing.reasoning_price_per_1k is not None:
            d = Decimal(usage.reasoning_tokens) * pricing.reasoning_price_per_1k / Decimal(1000)
            breakdown["reasoning"] = Money(d, pricing.currency).rounded(self.quantum)

        total = Money(Decimal(0), pricing.currency)
        for value in breakdown.values():
            total = total + value
        return CostResult(
            amount=total.rounded(self.quantum),
            unknown_cost=False,
            basis=usage.source,
            currency=pricing.currency,
            pricing_version=_version(pricing),
            breakdown=breakdown,
        )


def _version(pricing: PricingInfo) -> str:
    if pricing.revision is not None and pricing.source:
        return f"{pricing.source}@r{pricing.revision}"
    if pricing.revision is not None:
        return f"r{pricing.revision}"
    if pricing.source:
        return pricing.source
    return "unversioned"