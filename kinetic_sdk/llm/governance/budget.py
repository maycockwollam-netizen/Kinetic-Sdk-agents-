"""Budget management (Governance Engine, PR #186).

Scoped monetary/token/request limits with ATOMIC reservation so concurrent
requests cannot collectively exceed a HARD limit through a race. The model:

* ``reserve``    - atomically check remaining and earmark an estimate (adds to
                   `reserved`); refuses when a HARD limit would be crossed.
* ``release``    - free a reservation (request did not execute).
* ``reconcile``  - swap a reservation for ACTUAL consumption (atomically), so
                   concurrent requests still see the truth.

Distinguished quantities: RESERVED (estimate earmarked), ESTIMATED (what the
pre-auth estimate said), ACTUAL (what post-execution accounting put in),
CONSUMED (settled into the budget). Windows reset deterministically on the
window boundary; stale reservations expire under a configured TTL.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Callable

from kinetic_sdk.llm.governance.money import Money
from kinetic_sdk.llm.governance.usage import UsageRecord


class BudgetError(ValueError):
    """Invalid limit / scope."""


class BudgetExceededError(BudgetError):
    """A HARD budget limit was (or would be) exceeded."""


def scope_key(kind: str, identity: str | None = None) -> str:
    """Stable scope key: ``"project"`` / ``"project:xyz"``, ..."""
    kind = kind.strip().lower()
    if kind not in ("global", "project", "session", "task"):
        raise BudgetError(f"unknown budget scope kind {kind!r}")
    return f"{kind}:{identity}" if identity else kind


_WINDOW_SECONDS = {
    "total": None,
    "daily": 24 * 3600,
    "weekly": 7 * 24 * 3600,
    "monthly": 30 * 24 * 3600,
}


def _window_seconds(window: str) -> int | None:
    if window in _WINDOW_SECONDS:
        return _WINDOW_SECONDS[window]
    try:
        value = int(window)
    except (TypeError, ValueError):
        raise BudgetError(f"invalid budget window {window!r}") from None
    return value


@dataclass(frozen=True)
class BudgetLimit:
    scope: str
    currency: str = "USD"
    hard_cost: Money | None = None
    soft_cost: Money | None = None
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    max_total_tokens: int | None = None
    max_requests: int | None = None
    window: str = "total"
    warning_threshold: Decimal = Decimal("0.8")

    def __post_init__(self) -> None:
        if self.hard_cost is None and self.soft_cost is None and not any(
            (self.max_input_tokens, self.max_output_tokens, self.max_total_tokens, self.max_requests)
        ):
            raise BudgetError(f"budget limit for {self.scope!r} has no constraints")
        _window_seconds(self.window)
        if not (0 < self.warning_threshold <= 1):
            raise BudgetError("warning_threshold must be within (0, 1]")


@dataclass
class _BudgetState:
    limit: BudgetLimit
    consumed_cost: Money
    reserved_cost: Money
    consumed_in: int = 0
    consumed_out: int = 0
    consumed_total: int = 0
    requests: int = 0
    reserved_in: int = 0
    reserved_out: int = 0
    reserved_total: int = 0
    reserved_requests: int = 0
    window_started_at: float | None = None
    reservations: dict[str, "Reservation"] = field(default_factory=dict)

    def reset_window(self, now: float) -> None:
        self.consumed_cost = Money(Decimal(0), self.limit.currency)
        self.reserved_cost = Money(Decimal(0), self.limit.currency)
        self.consumed_in = self.consumed_out = self.consumed_total = 0
        self.reserved_in = self.reserved_out = self.reserved_total = 0
        self.requests = 0
        self.reservations.clear()
        self.window_started_at = now


@dataclass(frozen=True)
class Reservation:
    reservation_id: str
    scope: str
    currency: str
    reserved_cost: Money
    reserved_in: int
    reserved_out: int
    reserved_total: int
    created_at: float = field(default_factory=time.monotonic)

    def to_dict(self) -> dict[str, object]:
        return {
            "reservation_id": self.reservation_id,
            "scope": self.scope,
            "currency": self.currency,
            "reserved_cost": self.reserved_cost.serialize(),
            "reserved_in": self.reserved_in,
            "reserved_out": self.reserved_out,
            "reserved_total": self.reserved_total,
        }


@dataclass(frozen=True)
class BudgetDecision:
    allowed: bool
    scope: str
    reason: str = ""
    reserved: Reservation | None = None
    utilization: float = 0.0
    soft_exceeded: bool = False


def _estimate_tokens(usage: UsageRecord) -> tuple[int, int]:
    return (usage.input_tokens or 0, usage.output_tokens or 0)


class BudgetManager:
    """Thread-safe, atomic budget enforcement per scope."""

    def __init__(self, reservation_ttl: float = 300.0) -> None:
        self._lock = threading.RLock()
        self._limits: dict[str, BudgetLimit] = {}
        self._state: dict[str, _BudgetState] = {}
        self._reservation_ttl = reservation_ttl
        self._now: Callable[[], float] = time.monotonic

    def set_clock(self, clock: Callable[[], float]) -> None:
        self._now = clock

    def set_limit(self, limit: BudgetLimit, *, replace: bool = False) -> None:
        with self._lock:
            if limit.scope in self._limits and not replace:
                raise BudgetError(f"budget limit for {limit.scope!r} already set (replace=True to override)")
            existing = self._state.get(limit.scope)
            if existing is not None:
                # Authoritative runtime state must reflect the NEW limit, not a
                # stale config. Existing reservations/consumption are KEPT and
                # now enforced against the new limit (lowering below reserved
                # simply makes future reserves fail — never silently delete).
                existing.limit = limit
            else:
                self._state[limit.scope] = _BudgetState(
                    limit=limit,
                    consumed_cost=Money(Decimal(0), limit.currency),
                    reserved_cost=Money(Decimal(0), limit.currency),
                    window_started_at=self._now(),
                )
            self._limits[limit.scope] = limit

    def _state_for(self, scope: str) -> _BudgetState:
        state = self._state.get(scope)
        if state is None:
            raise BudgetError(f"no budget configured for scope {scope!r}")
        self._maybe_reset(scope, state)
        return state

    def _maybe_reset(self, scope: str, state: _BudgetState) -> None:
        window = _window_seconds(state.limit.window)
        if window is None or window == 0:
            return
        start = state.window_started_at
        if start is None or self._now() - start >= window:
            state.reset_window(self._now())

    def has_limit(self, scope: str) -> bool:
        return scope in self._limits

    def snapshot(self, scope: str) -> dict[str, object]:
        with self._lock:
            state = self._state_for(scope)
            consumed = state.consumed_cost
            reserved = state.reserved_cost
            eff_cost = consumed + reserved
            limit = state.limit
            util = self._util(limit, eff_cost)
            return {
                "scope": scope,
                "consumed_cost": consumed.serialize(),
                "reserved_cost": reserved.serialize(),
                "effective_cost": eff_cost.serialize(),
                "utilization": round(util, 4),
                "requests": state.requests,
            }

    def reserve(self, scope: str, estimated: UsageRecord, est_cost: Money | None) -> BudgetDecision:
        """Atomically check + earmark an estimate against *scope*'s limits."""
        with self._lock:
            state = self._state_for(scope)
            limit = state.limit
            est_in, est_out = _estimate_tokens(estimated)
            est_total = est_in + est_out

            eff_cost = state.consumed_cost + state.reserved_cost
            if est_cost is not None and est_cost.currency != limit.currency:
                raise BudgetError("estimated cost currency differs from budget currency")

            exceeded_reason = self._hard_violation(
                limit, eff_cost, est_cost, state, est_in, est_out, est_total
            )
            if exceeded_reason is not None:
                return BudgetDecision(False, scope, exceeded_reason)

            # WARNING threshold (soft) check.
            soft_exceeded = False
            if limit.soft_cost is not None and est_cost is not None:
                soft_exceeded = (eff_cost + est_cost) > limit.soft_cost

            reservation = Reservation(
                reservation_id=uuid.uuid4().hex,
                scope=scope,
                currency=limit.currency,
                reserved_cost=est_cost if est_cost is not None else Money(Decimal(0), limit.currency),
                reserved_in=est_in,
                reserved_out=est_out,
                reserved_total=est_total,
                created_at=self._now(),
            )
            state.reserved_cost = state.reserved_cost + reservation.reserved_cost
            state.reserved_in += est_in
            state.reserved_out += est_out
            state.reserved_total += est_total
            state.reserved_requests += 1
            state.reservations[reservation.reservation_id] = reservation
            return BudgetDecision(True, scope, "", reservation,
                                  utilization=self._util(limit, eff_cost),
                                  soft_exceeded=soft_exceeded)

    def _hard_violation(self, limit, eff_cost, est_cost, state, est_in, est_out, est_total) -> str | None:
        if limit.max_requests is not None and state.requests + state.reserved_requests + 1 > limit.max_requests:
            return f"budget request limit exceeded for {limit.scope}"
        if est_cost is not None and limit.hard_cost is not None:
            if (eff_cost + est_cost).amount > limit.hard_cost.amount:
                return f"hard budget exceeded for {limit.scope}"
        checked = 0
        total_end = state.consumed_total + state.reserved_total + est_total
        if limit.max_total_tokens is not None and total_end > limit.max_total_tokens:
            return f"token budget (total) exceeded for {limit.scope}"
        if limit.max_input_tokens is not None:
            checked += 1
            if state.consumed_in + state.reserved_in + est_in > limit.max_input_tokens:
                return f"input-token budget exceeded for {limit.scope}"
        if limit.max_output_tokens is not None:
            checked += 1
            if state.consumed_out + state.reserved_out + est_out > limit.max_output_tokens:
                return f"output-token budget exceeded for {limit.scope}"
        return None

    def _util(self, limit, eff_cost) -> float:
        if limit.hard_cost is None or limit.hard_cost.amount <= 0:
            return 0.0
        ratio = float(eff_cost.amount / limit.hard_cost.amount)
        return min(1.0, max(0.0, ratio))

    def record(self, scope: str, usage: UsageRecord, cost: Money | None) -> None:
        """Add ACTUAL (settled) consumption for a scope — used for later
        retry attempts whose reservation was already reconciled once."""
        with self._lock:
            state = self._state_for(scope)
            a_in, a_out = _estimate_tokens(usage)
            state.consumed_in += a_in
            state.consumed_out += a_out
            state.consumed_total += a_in + a_out
            if cost is not None:
                if cost.currency != state.limit.currency:
                    raise BudgetError("actual cost currency differs from budget currency")
                state.consumed_cost = state.consumed_cost + cost

    def release(self, reservation: Reservation) -> None:
        """Free a reservation (request did not consume budget)."""
        with self._lock:
            state = self._state_for(reservation.scope)
            if reservation.reservation_id not in state.reservations:
                return  # already reconciled / expired
            state.reserved_cost = state.reserved_cost - reservation.reserved_cost
            state.reserved_in -= reservation.reserved_in
            state.reserved_out -= reservation.reserved_out
            state.reserved_total -= reservation.reserved_total
            state.reserved_requests = max(0, state.reserved_requests - 1)
            state.reservations.pop(reservation.reservation_id, None)

    def reconcile(self, reservation: Reservation, actual: UsageRecord, actual_cost: Money | None) -> None:
        """Settle a reservation with ACTUAL post-execution usage (atomic)."""
        with self._lock:
            state = self._state_for(reservation.scope)
            if reservation.reservation_id not in state.reservations:
                raise BudgetError(f"reservation {reservation.reservation_id!r} not found (expired?)")
            state.reserved_cost = state.reserved_cost - reservation.reserved_cost
            state.reserved_in -= reservation.reserved_in
            state.reserved_out -= reservation.reserved_out
            state.reserved_total -= reservation.reserved_total
            state.reserved_requests = max(0, state.reserved_requests - 1)
            state.reservations.pop(reservation.reservation_id, None)

            a_in, a_out = _estimate_tokens(actual)
            a_total = a_in + a_out
            state.consumed_in += a_in
            state.consumed_out += a_out
            state.consumed_total += a_total
            state.requests += 1
            if actual_cost is not None:
                if actual_cost.currency != state.limit.currency:
                    raise BudgetError("actual cost currency differs from budget currency")
                state.consumed_cost = state.consumed_cost + actual_cost

    def expire_stale(self, max_age: float | None = None) -> int:
        """Release reservations older than TTL (avoids unbounded leaks)."""
        ttl = max_age if max_age is not None else self._reservation_ttl
        with self._lock:
            expired = 0
            now = self._now()
            for scope, state in self._state.items():
                stale = [r for r in state.reservations.values() if now - r.created_at > ttl]
                for r in stale:
                    state.reserved_cost = state.reserved_cost - r.reserved_cost
                    state.reserved_in -= r.reserved_in
                    state.reserved_out -= r.reserved_out
                    state.reserved_total -= r.reserved_total
                    state.reserved_requests = max(0, state.reserved_requests - 1)
                    state.reservations.pop(r.reservation_id, None)
                    expired += 1
            return expired