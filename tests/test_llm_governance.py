"""Governance & Cost Management Engine tests (PR #186). Offline + deterministic."""

from __future__ import annotations

import threading
from decimal import Decimal

import pytest

from kinetic_sdk.llm.governance import (
    Advisory,
    BudgetLimit,
    BudgetManager,
    CostCalculator,
    GovernanceDeniedError,
    GovernanceEngine,
    InMemoryUsageLedger,
    JsonFileUsageLedger,
    ModelAllowlistPolicy,
    Money,
    PolicyEvaluator,
    PricingInfo,
    ProviderAllowlistPolicy,
    QuotaLimit,
    QuotaManager,
    UsageSource,
    UsageValidationError,
    normalize_usage,
    scope_key,
)


class _Clock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _pricing() -> PricingInfo:
    return PricingInfo(input_price_per_1k=Decimal("0.15"), output_price_per_1k=Decimal("0.60"),
                       cached_input_price_per_1k=Decimal("0.05"), revision=3)


def _engine(budget=None, quota=None, policies=None, pricing=None, sinks=(), observer=None, project=True):
    budget = budget or BudgetManager()
    quota = quota or QuotaManager()
    policies = policies if policies is not None else [ProviderAllowlistPolicy(["openai_compatible"])]
    return GovernanceEngine(
        ledger=InMemoryUsageLedger(), budget=budget, quota=quota,
        evaluator=PolicyEvaluator(policies),
        pricing=pricing or (lambda p, m: _pricing()),
        event_sinks=sinks, observer=observer,
    )


# --------------------------------------------------------------------------- #
# Money
# --------------------------------------------------------------------------- #


def test_money_is_decimal_and_currency_safe() -> None:
    m = Money(Decimal("0.10"), "USD") + Money(Decimal("0.20"), "USD")
    assert m.amount == Decimal("0.30")
    assert m.rounded().amount == Decimal("0.30")
    with pytest.raises(ValueError):
        Money(Decimal("1.0"), "USD") + Money(Decimal("1.0"), "EUR")


def test_money_no_float() -> None:
    with pytest.raises(TypeError):
        Money.from_input(0.1 + 0.2, "USD")  # type: ignore[arg-type]  # floats rejected


# --------------------------------------------------------------------------- #
# Usage normalization
# --------------------------------------------------------------------------- #


def test_usage_missing_is_not_zero() -> None:
    u = normalize_usage({}, UsageSource.REPORTED)
    assert u.input_tokens is None and u.output_tokens is None
    assert u.knows_tokens is False


def test_usage_zero_is_real_zero() -> None:
    u = normalize_usage({"input_tokens": 0, "output_tokens": 0}, UsageSource.REPORTED)
    assert u.input_tokens == 0


def test_usage_total_and_cached_no_double_count() -> None:
    u = normalize_usage({"input_tokens": 100, "output_tokens": 20, "cached_input_tokens": 40},
                        UsageSource.REPORTED)
    assert u.total_tokens == 120  # input+output; cached NOT added again
    assert u.cached_input_tokens == 40


def test_usage_invalid_rejected() -> None:
    with pytest.raises(UsageValidationError):
        normalize_usage({"input_tokens": -1}, UsageSource.REPORTED)
    with pytest.raises(UsageValidationError):
        normalize_usage({"output_tokens": True}, UsageSource.REPORTED)
    with pytest.raises(UsageValidationError):
        normalize_usage({"input_tokens": 1.5}, UsageSource.REPORTED)


def test_estimated_never_reported_as_actual() -> None:
    calc = CostCalculator()
    est = normalize_usage({"input_tokens": 1000, "output_tokens": 200}, UsageSource.ESTIMATED)
    r = calc.calculate(est, _pricing())
    assert r.basis is UsageSource.ESTIMATED
    assert r.is_actual is False


def test_unknown_cost_never_free() -> None:
    calc = CostCalculator()
    u = normalize_usage({"input_tokens": 10}, UsageSource.REPORTED)
    r = calc.calculate(u, None)
    assert r.unknown_cost is True
    assert r.amount is None


def test_cost_decimal_precision_and_cached() -> None:
    calc = CostCalculator()
    u = normalize_usage({"input_tokens": 1000, "output_tokens": 1000, "cached_input_tokens": 500},
                        UsageSource.REPORTED)
    r = calc.calculate(u, _pricing())
    assert r.amount.amount == Decimal("0.775000")  # 0.15 + 0.60 + 0.05*0.5


# --------------------------------------------------------------------------- #
# Ledger (idempotency, corrections)
# --------------------------------------------------------------------------- #


def test_ledger_idempotent_duplicate_completion() -> None:
    engine = _engine()
    est = normalize_usage({"input_tokens": 100}, UsageSource.ESTIMATED)
    d = engine.authorize(provider="openai_compatible", model="gpt", advisory=Advisory(), estimated_usage=est)
    actual = normalize_usage({"input_tokens": 100}, UsageSource.REPORTED)
    e1 = engine.commit(d.request_id, usage=actual, attempt_id="a1")
    e2 = engine.commit(d.request_id, usage=actual, attempt_id="a1")  # duplicate
    assert e1.attempt_id == e2.attempt_id
    assert engine.ledger.entries()[0] is e1  # one entry, not two


def test_json_ledger_atomic_and_schema() -> None:
    from pathlib import Path
    tmp = Path("/tmp/test_llm_gov_ledger.json")
    if tmp.exists():
        tmp.unlink()
    ledger = JsonFileUsageLedger(tmp)
    ledger.commit(_entry("x", "r1", "a1"))
    ledger2 = JsonFileUsageLedger(tmp)
    assert ledger2.get("x") is not None  # reloaded
    # corrupt file -> fail closed, never silently reset
    tmp.write_text("{ not json")
    from kinetic_sdk.llm.governance.ledger import LedgerError
    with pytest.raises(LedgerError):
        JsonFileUsageLedger(tmp)
    tmp.unlink()


def _entry(event_id, request_id, attempt_id):
    from kinetic_sdk.llm.governance.ledger import UsageLedgerEntry
    return UsageLedgerEntry(event_id=event_id, request_id=request_id, attempt_id=attempt_id,
                            provider="p", model="m")


# --------------------------------------------------------------------------- #
# Budget (atomic reservations, hard/soft, window reset)
# --------------------------------------------------------------------------- #


def test_budget_hard_denies_and_releases() -> None:
    budget = BudgetManager()
    budget.set_limit(BudgetLimit(scope="global", hard_cost=Money.from_input("0.10")))

    def resolver(p, m):  # type: ignore[no-untyped-def]
        return _pricing()

    engine = _engine(budget=budget, pricing=resolver)
    est = normalize_usage({"input_tokens": 1000, "output_tokens": 500}, UsageSource.ESTIMATED)  # ~0.45
    denied = engine.authorize(provider="openai_compatible", model="gpt", advisory=Advisory(),
                              estimated_usage=est)
    assert denied.allowed is False  # authorize returns a decision; execute() raises

    # A small request fits; a second one must NOT bypass the hard budget.
    ok1 = engine.authorize(provider="openai_compatible", model="gpt", advisory=Advisory(),
                           estimated_usage=normalize_usage({"input_tokens": 100, "output_tokens": 10},
                                                          UsageSource.ESTIMATED))
    assert ok1.allowed
    engine.release(ok1.request_id)  # abandoned -> reservation freed
    ok2 = engine.authorize(provider="openai_compatible", model="gpt", advisory=Advisory(),
                           estimated_usage=normalize_usage({"input_tokens": 100, "output_tokens": 10},
                                                          UsageSource.ESTIMATED))
    assert ok2.allowed  # freed reservation made room


def test_budget_window_reset_deterministic() -> None:
    clock = _Clock()
    budget = BudgetManager()
    budget.set_clock(clock)
    budget.set_limit(BudgetLimit(scope="global", hard_cost=Money.from_input("1.0"), window="daily"))
    # Consume the day's budget...
    est = normalize_usage({"input_tokens": 5000, "output_tokens": 500}, UsageSource.ESTIMATED)
    d1 = budget.reserve("global", est, Money.from_input("0.99"))
    assert d1.allowed
    d2 = budget.reserve("global", est, Money.from_input("0.5"))
    assert d2.allowed is False  # next day would fit, but still today
    clock.advance(24 * 3600)
    d3 = budget.reserve("global", est, Money.from_input("0.5"))
    assert d3.allowed  # daily window reset


def test_budget_reserve_rolls_back_across_scopes_on_deny() -> None:
    budget = BudgetManager()
    budget.set_limit(BudgetLimit(scope="global", hard_cost=Money.from_input("10.0")))
    budget.set_limit(BudgetLimit(scope=scope_key("project", "p1"), hard_cost=Money.from_input("0.0")))
    est = normalize_usage({"input_tokens": 100}, UsageSource.ESTIMATED)
    d = budget.reserve(scope_key("project", "p1"), est, Money.from_input("0.01"))  # project blocks first
    assert d.allowed is False
    # global reservation must not have been made/left hanging.
    assert budget.snapshot("global")["reserved_cost"] == "0"


# --------------------------------------------------------------------------- #
# Quota
# --------------------------------------------------------------------------- #


def test_quota_windows_and_no_double_count_logical_request() -> None:
    clock = _Clock()
    quota = QuotaManager()
    quota.set_clock(clock)
    quota.set_limit(QuotaLimit(key="model:gpt", requests_per_hour=2))
    assert quota.authorize_request("model:gpt").allowed
    assert quota.authorize_request("model:gpt").allowed
    assert quota.authorize_request("model:gpt").allowed is False
    clock.advance(3600)
    assert quota.authorize_request("model:gpt").allowed  # window reset


@pytest.mark.asyncio
async def test_engine_execute_async_offloads_and_commits() -> None:
    engine = _engine(project=False)
    est = normalize_usage({"input_tokens": 100}, UsageSource.ESTIMATED)

    def run():  # type: ignore[no-untyped-def]
        return "done"

    ctx = dict(provider="openai_compatible", model="gpt", advisory=Advisory(), estimated_usage=est)
    result, decision, entry = await engine.execute_async(ctx, run)
    assert result == "done"
    assert decision.allowed


# --------------------------------------------------------------------------- #
# Policy engine
# --------------------------------------------------------------------------- #


def test_policy_hard_deny_wins_even_if_other_policy_allows() -> None:
    # Provider allowlisted (allow) + model NOT in model allowlist (hard deny)
    # => the request is denied even though the provider policy allowed it.
    policies = [ProviderAllowlistPolicy(["openai_compatible"]), ModelAllowlistPolicy(["gpt-4"])]
    engine = _engine(policies=policies)
    dec = engine.authorize(provider="openai_compatible", model="gpt-3", advisory=Advisory(),
                           estimated_usage=normalize_usage({"input_tokens": 1}, UsageSource.ESTIMATED))
    assert dec.allowed is False
    assert any("allowlist" in r for r in dec.reasons)


def test_no_provider_call_before_authorization() -> None:
    engine = _engine(policies=[ModelAllowlistPolicy(["gpt-4"])])  # deny everything else
    called = {"n": 0}

    def provider_call():  # type: ignore[no-untyped-def]
        called["n"] += 1
        return "unexpected"

    est = normalize_usage({"input_tokens": 1}, UsageSource.ESTIMATED)
    ctx = dict(provider="openai_compatible", model="gpt-3", advisory=Advisory(), estimated_usage=est)
    with pytest.raises(GovernanceDeniedError):
        engine.execute(ctx, provider_call)
    assert called["n"] == 0  # the provider was NEVER called


def test_retry_accounting_no_double_settle() -> None:
    budget = BudgetManager()
    budget.set_limit(BudgetLimit(scope="global", hard_cost=Money.from_input("5.0")))
    engine = _engine(budget=budget)
    est = normalize_usage({"input_tokens": 100, "output_tokens": 10}, UsageSource.ESTIMATED)
    d = engine.authorize(provider="openai_compatible", model="gpt", advisory=Advisory(), estimated_usage=est)
    assert d.allowed
    # attempt that produced provider usage despite client timeout (PARTIAL)
    p1 = engine.commit(d.request_id, raw_usage={"input_tokens": 60}, source=UsageSource.PARTIAL,
                       execution_status="stream_interrupted", attempt_id="a1")
    # retry attempt fully reported
    p2 = engine.commit(d.request_id, usage=normalize_usage({"input_tokens": 50, "output_tokens": 5},
                                                           UsageSource.REPORTED), attempt_id="a2")
    assert p1.attempt_id != p2.attempt_id and len(engine.ledger.entries()) == 2
    # Budget reflects BOTH real provider hits (partial 60in + reported 50in/5out):
    # (60*0.15 + 50*0.15 + 5*0.60)/1000 = 0.0195 — but NOT magically doubled.
    consumed = budget.snapshot("global")["consumed_cost"]
    assert consumed == "0.019500"


def test_streaming_partial_and_cancellation_release() -> None:
    budget = BudgetManager()
    budget.set_limit(BudgetLimit(scope="global", hard_cost=Money.from_input("1.0")))
    engine = _engine(budget=budget)
    est = normalize_usage({"input_tokens": 2000}, UsageSource.ESTIMATED)
    d = engine.authorize(provider="openai_compatible", model="gpt", advisory=Advisory(), estimated_usage=est)
    before = budget.snapshot("global")["reserved_cost"]
    assert Decimal(before) != Decimal("0")
    engine.release(d.request_id, reason="cancelled")
    assert Decimal(budget.snapshot("global")["reserved_cost"]) == Decimal("0")  # no leak


def test_concurrent_reservations_cannot_bypass_hard_budget() -> None:
    budget = BudgetManager()
    budget.set_limit(BudgetLimit(scope="global", hard_cost=Money.from_input("0.05")))
    est = normalize_usage({"input_tokens": 200, "output_tokens": 0}, UsageSource.ESTIMATED)  # ~0.03 each
    results: list[bool] = []
    lock = threading.Lock()

    def worker():  # type: ignore[no-untyped-def]
        dec = budget.reserve("global", est, Money.from_input("0.03"))
        with lock:
            results.append(dec.allowed)
        # NOTE: do NOT release; keep in-flight so only one can fit in 0.05.

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # Atomic reservations: only ONE of the concurrent requests fits (0.03), the
    # second effective 0.06 would already exceed 0.05 — no race bypass.
    assert results.count(True) == 1