"""Cost estimation and per-task/per-session cost guard.

Prices are USD per 1M tokens. Anything non-finite/negative is treated as
"no trustable price" (the SDK never invents pricing): such a value yields an
unknown estimate and is skipped by the guard. ``NaN``/``-inf`` cannot
corrupt the running total.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from kinetic_sdk.provider.catalog import ModelInfo

#: Sentinel for a cost that we cannot trust.
UNKNOWN_COST = math.nan


def is_usable_price(value: float | int | None) -> bool:
    """True when *value* is a finite, non-negative price we can trust."""
    if value is None:
        return False
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number) and number >= 0


@dataclass(frozen=True)
class CostEstimate:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    trusted: bool = True


def estimate_cost(meta: ModelInfo, input_tokens: int, output_tokens: int) -> CostEstimate:
    """Estimate cost from *meta* pricing, or mark the estimate untrusted."""
    if not is_usable_price(meta.input_price_per_mtok) and not is_usable_price(meta.output_price_per_mtok):
        return CostEstimate(input_tokens, output_tokens, 0.0, trusted=False)
    in_cost = (float(meta.input_price_per_mtok or 0.0) / 1_000_000) * max(input_tokens, 0)
    out_cost = (float(meta.output_price_per_mtok or 0.0) / 1_000_000) * max(output_tokens, 0)
    return CostEstimate(input_tokens, output_tokens, round(in_cost + out_cost, 10), trusted=True)


class CostGuard:
    """Track actual usage; enforce a hard budget, tolerating bad data.

    ``record`` ignores non-finite/negative token or cost values instead of
    corrupting the totals (same hardening as the SDK's ``UsageAccumulator``).
    """

    def __init__(
        self,
        max_cost_usd: float | None = None,
        max_tokens: int | None = None,
    ) -> None:
        if max_cost_usd is not None and not is_usable_price(max_cost_usd):
            raise ValueError("max_cost_usd must be a finite non-negative number")
        self.max_cost_usd = max_cost_usd
        self.max_tokens = max_tokens
        self._input_tokens = 0
        self._output_tokens = 0
        self._cost_usd = 0.0

    def record(self, input_tokens: int, output_tokens: int, cost_usd: float = 0.0) -> None:
        input_tokens = _sanitize(input_tokens)
        output_tokens = _sanitize(output_tokens)
        if is_usable_price(cost_usd):
            self._cost_usd += float(cost_usd)
        self._input_tokens += input_tokens
        self._output_tokens += output_tokens

    @property
    def total_tokens(self) -> int:
        return self._input_tokens + self._output_tokens

    @property
    def total_cost(self) -> float:
        return round(self._cost_usd, 10)

    def exceeded(self) -> bool:
        if self.max_cost_usd is not None and self._cost_usd > self.max_cost_usd:
            return True
        if self.max_tokens is not None and self.total_tokens > self.max_tokens:
            return True
        return False

    def would_exceed(self, input_tokens: int, output_tokens: int, cost_usd: float = 0.0) -> bool:
        """Cheap pre-flight check before routing a task onto a model."""
        if self.max_tokens is not None:
            if self.total_tokens + _sanitize(input_tokens) + _sanitize(output_tokens) > self.max_tokens:
                return True
        if self.max_cost_usd is not None and is_usable_price(cost_usd):
            if self._cost_usd + float(cost_usd) > self.max_cost_usd:
                return True
        return False


def _sanitize(value: int | float) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return 0
    return max(number, 0)