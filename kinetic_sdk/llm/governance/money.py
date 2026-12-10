"""Fixed-point monetary arithmetic (Governance Engine, PR #186).

Monetary accounting must NOT use binary floats. All amounts are
:class:`decimal.Decimal` with an explicit currency; :class:`Money` enforces
that addition/subtraction/comparison only mix same-currency values. Rounding is
explicit and configurable (default half-up) at a fixed quantum.

``Money`` is never constructed from a ``float`` (the engine converts provider
inputs through ``Decimal(str(...))`` so no binary float noise enters the
ledger).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Union

#: Default rounding precision: micro-amounts (6 decimal places) for USD-like
#: currencies. Configurable per call when needed.
DEFAULT_QUANTUM = Decimal("0.000001")
ROUNDING = ROUND_HALF_UP

MoneyInput = Union[int, str, Decimal]


def _coerce(value: MoneyInput) -> Decimal:
    if isinstance(value, bool):
        raise TypeError("Money cannot be constructed from a bool")
    if isinstance(value, float):
        raise TypeError("Money cannot be constructed from a float (use Decimal/str/int)")
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


class MoneyError(ValueError):
    """Invalid amount / currency mismatch."""


@dataclass(frozen=True)
class Money:
    """An amount in a currency (Decimal-backed)."""

    amount: Decimal
    currency: str = "USD"

    def __post_init__(self) -> None:
        try:
            v = Decimal(self.amount)
        except InvalidOperation as exc:
            raise MoneyError(f"invalid money amount {self.amount!r}") from exc
        if not v.is_finite():
            raise MoneyError("money amount must be finite (no NaN/Infinity)")
        object.__setattr__(self, "amount", v)

    @classmethod
    def from_input(cls, value: MoneyInput, currency: str = "USD") -> "Money":
        return cls(_coerce(value), currency)

    def _same(self, other: "Money") -> None:
        if self.currency != other.currency:
            raise MoneyError(f"currency mismatch: {self.currency} vs {other.currency}")

    def __add__(self, other: "Money") -> "Money":
        self._same(other)
        return Money(self.amount + other.amount, self.currency)

    def __sub__(self, other: "Money") -> "Money":
        self._same(other)
        return Money(self.amount - other.amount, self.currency)

    def __mul__(self, factor: Decimal | int) -> "Money":  # type: ignore[override]
        return Money(self.amount * Decimal(factor), self.currency)

    def __neg__(self) -> "Money":
        return Money(-self.amount, self.currency)

    def __lt__(self, other: "Money") -> bool:
        self._same(other)
        return self.amount < other.amount

    def __le__(self, other: "Money") -> bool:
        self._same(other)
        return self.amount <= other.amount

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Money) and self.currency == other.currency and self.amount == other.amount  # type: ignore[comparison-overlap]

    def rounded(self, quantum: Decimal = DEFAULT_QUANTUM, rounding: str = ROUNDING) -> "Money":
        return Money(self.amount.quantize(quantum, rounding=rounding), self.currency)

    def to_decimal(self) -> Decimal:
        return self.amount

    def serialize(self) -> str:
        """Exact, lossless string form for the ledger (e.g. ``"0.000012"``)."""
        return str(self.amount)

    @classmethod
    def parse(cls, text: str, currency: str = "USD") -> "Money":
        return cls(Decimal(text), currency)

    def __repr__(self) -> str:  # pragma: no cover - debug only
        return f"Money({self.amount} {self.currency})"


#: Sentinel for a missing/unset monetary value that must NOT be treated as 0.
UNKNOWN_COST_VALUE = Decimal("NaN")  # never serialise; use CostResult.unknown instead