"""Hardening & integration regression tests (PR #188). Offline + deterministic."""

from __future__ import annotations

import threading
from decimal import Decimal

import pytest

from kinetic_sdk.llm.client import LLMClient, LLMResponse
from kinetic_sdk.llm.evaluation import (
    Baseline,
    CostEvaluator,
    EvalCase,
    EvalInstance,
    EvaluationDataset,
    EvaluationReport,
    EvaluationRunner,
    StructuredOutputEvaluator,
    compare,
)
from kinetic_sdk.llm.governance import (
    Advisory,
    BudgetLimit,
    BudgetManager,
    GovernanceEngine,
    InMemoryUsageLedger,
    Money,
    PolicyEvaluator,
    PricingInfo,
    ProviderAllowlistPolicy,
    QuotaManager,
    UsageSource,
    normalize_usage,
)
from kinetic_sdk.llm.observability import (
    CustomExporter,
    InMemoryExporter,
    ObservabilityConfig,
    ObservabilityContext,
    ObservabilityManager,
    open_context,
)
from kinetic_sdk.llm.provider import ModelCatalog, ModelInfo, default_registry
from kinetic_sdk.llm.resilience import (
    ResilientLLMClient,
)
from kinetic_sdk.llm.routing import IntelligentRouter, RequestAnalyzer


def _est(tokens: dict) -> object:
    return normalize_usage(tokens, UsageSource.ESTIMATED)


def _pricing() -> PricingInfo:
    return PricingInfo(input_price_per_1k=Decimal("0.15"), output_price_per_1k=Decimal("0.60"))


def _engine(**kw) -> GovernanceEngine:
    return GovernanceEngine(
        ledger=InMemoryUsageLedger(), budget=BudgetManager(), quota=QuotaManager(),
        evaluator=PolicyEvaluator([ProviderAllowlistPolicy(["openai_compatible"])]),
        pricing=lambda p, m: _pricing(), **kw,
    )


# --------------------------------------------------------------------------- #
# Governance P0
# --------------------------------------------------------------------------- #


def test_hg_pricing_accepts_float() -> None:
    # PR #184 stores ModelInfo.pricing as dict[str, float]; float prices must parse.
    p = PricingInfo.from_model_info({"input_price": 0.15, "output_price": 0.60})
    assert p.input_price_per_1k == Decimal("0.15")


def test_hg_budget_replace_updates_runtime_limit() -> None:
    budget = BudgetManager()
    budget.set_limit(BudgetLimit(scope="global", hard_cost=Money.from_input("1.0")))
    budget.set_limit(BudgetLimit(scope="global", hard_cost=Money.from_input("0.005")), replace=True)
    dec = budget.reserve("global", _est({"input_tokens": 100, "output_tokens": 10}),
                         Money.from_input("0.01"))
    assert dec.allowed is False  # stale limit would have allowed 0.01 < 1.0


def test_hg_request_quota_was_not_reserved() -> None:
    budget = BudgetManager()
    budget.set_limit(BudgetLimit(scope="global", max_requests=1))
    r1 = budget.reserve("global", _est({"input_tokens": 1}), Money.from_input("0.001"))
    r2 = budget.reserve("global", _est({"input_tokens": 1}), Money.from_input("0.001"))
    assert r1.allowed is True
    assert r2.allowed is False  # the second uncommitted reservation must be denied


def test_hg_policy_exception_rolls_back_reservations() -> None:
    from kinetic_sdk.llm.governance import (
        GovernancePolicy,
    )

    class Boom(GovernancePolicy):
        rule = "boom"
        version = "1"

        def evaluate(self, ctx):  # type: ignore[override]
            raise RuntimeError("policy exploded")

    mg = GovernanceEngine(
        budget=BudgetManager(), quota=QuotaManager(),
        evaluator=PolicyEvaluator([ProviderAllowlistPolicy(["openai_compatible"]), Boom()]),
        pricing=lambda p, m: _pricing(),
    )
    mg.budget.set_limit(BudgetLimit(scope="global", hard_cost=Money.from_input("5.0")))
    with pytest.raises(RuntimeError, match="policy exploded"):
        mg.authorize(provider="openai_compatible", model="m", advisory=Advisory(),
                     estimated_usage=_est({"input_tokens": 100, "output_tokens": 10}))
    # no dangling budget reserved after the policy crash
    assert Decimal(mg.budget.snapshot("global")["reserved_cost"]) == Decimal("0")


def test_hg_execute_reconciles_result_usage() -> None:
    mg = _engine()

    def run():  # type: ignore[no-untyped-def]
        return LLMResponse(content="hi", usage={"input_tokens": 100, "output_tokens": 10})

    _, dec, entry = mg.execute(
        dict(provider="openai_compatible", model="m", advisory=Advisory(),
             estimated_usage=_est({"input_tokens": 100})),
        run,
    )
    assert entry.actual_cost == "0.021000"
    assert entry.usage.source.value == "reported"  # not silently UNKNOWN


def test_hg_concurrent_duplicate_commit_does_not_double_record() -> None:
    mg = _engine()
    mg.budget.set_limit(BudgetLimit(scope="global", hard_cost=Money.from_input("5.0")))
    dec = mg.authorize(provider="openai_compatible", model="m", advisory=Advisory(),
                       estimated_usage=_est({"input_tokens": 100, "output_tokens": 10}))
    actual = normalize_usage({"input_tokens": 100, "output_tokens": 10}, UsageSource.REPORTED)
    results = []

    def worker():  # type: ignore[no-untyped-def]
        results.append(mg.commit(dec.request_id, usage=actual, attempt_id="a1"))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(mg.ledger.entries()) == 1
    # budget settled ONCE (0.021000), not 4x.
    assert Decimal(mg.budget.snapshot("global")["consumed_cost"]) == Decimal("0.021000")


def test_hg_approval_lifecycle_bounded() -> None:
    mg = _engine()
    mg.budget.set_limit(BudgetLimit(scope="global", hard_cost=Money.from_input("5.0")))
    mg.authorize(provider="openai_compatible", model="m", advisory=Advisory(),
                 estimated_usage=_est({"input_tokens": 100, "output_tokens": 10}))
    # never commit / release, then expire: reserved is freed + approvals pruned.
    mg._approval_ttl = 0.001  # type: ignore[attr-defined]
    mg.expire_stale(max_age=0.0)
    assert Decimal(mg.budget.snapshot("global")["reserved_cost"]) == Decimal("0")


# --------------------------------------------------------------------------- #
# Observability P0/P1
# --------------------------------------------------------------------------- #


def test_hg_event_reserved_key_not_overwritten() -> None:
    mgr = ObservabilityManager(exporters=[InMemoryExporter()])
    with open_context(ObservabilityContext(request_id="real-request", trace_id="trace-1")):
        mgr.emit("COMPLETED", request_id="attacker", trace_id="fake")
    out = mgr._exporters[0].events()[0].to_dict()
    assert out["request_id"] == "real-request"
    assert out["trace_id"] == "trace-1"


def test_hg_metrics_only_mode_still_instruments() -> None:
    cfg = ObservabilityConfig(tracer_enabled=False, events_enabled=False, metrics_enabled=True)
    mgr = ObservabilityManager(cfg, exporters=[])
    client = mgr.instrument(_SimpleLLM())
    assert type(client).__name__ != "LLMClient"  # still wrapped for metrics
    with open_context(ObservabilityContext(request_id="r1")):
        client.chat([])
    assert mgr.metrics_snapshot()["counters"]["requests"] == 1.0


class _SimpleLLM(LLMClient):
    model = "m"

    def chat(self, messages, tools=None, system=None, **kwargs):  # type: ignore[override]
        return LLMResponse(content="hi", usage={"input_tokens": 1, "output_tokens": 1})


@pytest.mark.asyncio
async def test_hg_async_instrument_chat() -> None:
    from kinetic_sdk.llm.observability import REQUEST_COMPLETED, REQUEST_STARTED
    from kinetic_sdk.testing.async_mocks import AsyncMockLLMClient

    inner = AsyncMockLLMClient([LLMResponse(content="hi", usage={"input_tokens": 1})])
    mgr = ObservabilityManager(exporters=[InMemoryExporter()])
    client = mgr.instrument_async(inner)
    with open_context(ObservabilityContext(request_id="r1")):
        resp = await client.chat([])
    assert resp.content == "hi"
    types = [e.event_type for e in mgr._exporters[0].events()]
    assert REQUEST_STARTED in types and REQUEST_COMPLETED in types


def test_hg_inmemory_exporter_bounded() -> None:
    exp = InMemoryExporter(max_events=2)
    mgr = ObservabilityManager(exporters=[exp])
    for i in range(4):
        with open_context(ObservabilityContext(request_id=f"r{i}")):
            mgr.emit("X")
    assert len(exp.events()) == 2
    assert exp.dropped == 2


def test_hg_custom_exporter_flush_waits_for_worker() -> None:
    import time

    seen = []

    # A slow custom exporter proves flush blocks until the event is PROCESSED.
    def slow(e):  # type: ignore[no-untyped-def]
        time.sleep(0.02)
        seen.append(e.event_type)

    exporter = CustomExporter(slow)
    mgr = ObservabilityManager(exporters=[exporter])
    with open_context(ObservabilityContext(request_id="r1")):
        mgr.emit("X")
    exporter.flush(timeout=2.0)
    assert seen == ["X"]
    exporter.shutdown()


# --------------------------------------------------------------------------- #
# Reliability P1
# --------------------------------------------------------------------------- #


def test_hg_resilience_observer_exception_does_not_fail_provider() -> None:
    class Failing(LLMClient):
        model = "m"

        def chat(self, messages, tools=None, system=None, **kwargs):  # type: ignore[override]
            return LLMResponse(content="ok")

    def observer(info):  # type: ignore[no-untyped-def]
        raise RuntimeError("observer exploded")

    client = ResilientLLMClient(Failing(), provider="p", model="m", observer=observer)
    assert client.chat([]).content == "ok"  # success preserved despite observer raise
    assert client._breaker(client.key).state().value == "closed"  # circuit not corrupted


# --------------------------------------------------------------------------- #
# Evaluation P0
# --------------------------------------------------------------------------- #


def test_hg_structured_array_with_required_keys_never_passes() -> None:
    so = StructuredOutputEvaluator(required_keys=["name"])
    assert so.evaluate(EvalInstance(EvalCase("a", "i"), response="[1,2,3]")).passed is False
    assert so.evaluate(EvalInstance(EvalCase("b", "i"), response="[]")).passed is False


def test_hg_missing_response_reported_and_not_a_pass() -> None:
    ds = EvaluationDataset([EvalCase("a", "q", "hello"), EvalCase("b", "q2", "")], version=1)
    runner = EvaluationRunner([_passthrough_evaluator()])
    report = runner.evaluate_dataset(ds, {"a": "hello"})
    assert report.missing_responses == 1
    assert report.pass_rate == 1.0  # present one passed; missing not a pass source


def _passthrough_evaluator():
    from kinetic_sdk.llm.evaluation import EvalResult, Evaluator

    class Pass(Evaluator):
        id = "pass"
        version = "1"

        def evaluate(self, instance):  # type: ignore[override]
            return EvalResult("pass", "1", True, 1.0)

    return Pass()


def test_hg_regression_all_missing_metrics_is_not_evaluated() -> None:
    base = Baseline(name="b", dataset_version=1, evaluator_versions={}, metrics={"pass_rate": None})
    current = EvaluationReport(run_id="r", dataset_name="d", dataset_version=1,
                               evaluator_versions={}, per_evaluator={}, overall_score=None,
                               pass_rate=0.9, passed=1, total=1, coverage=0.0)
    report = compare(base, current, thresholds={})
    assert report.status.value == "NOT_EVALUATED"
    assert any("comparable" in w for w in report.warnings)


def test_hg_cost_evaluator_currency_mismatch() -> None:
    ce = CostEvaluator("0.01", use_actual=True, currency="USD")
    r = ce.evaluate(EvalInstance(EvalCase("a", "i"), cost={"actual_cost": "0.005", "currency": "VND"}))
    assert r.passed is False and "currency" in r.reason


def test_hg_mixed_currency_report_no_total() -> None:
    from kinetic_sdk.llm.evaluation import EvaluationRunner

    cs = [
        {"actual_cost": "0.001", "currency": "USD"},
        {"actual_cost": "0.005", "currency": "VND"},
    ]
    insts = [EvalInstance(EvalCase(f"{i}", "q"), response="x", cost=c) for i, c in enumerate(cs)]
    runner = EvaluationRunner([_passthrough_evaluator()])
    report = runner.evaluate(insts)
    assert report.cost_summary.get("mixed_currency") is True
    assert "total" not in report.cost_summary  # never summed across currencies


# --------------------------------------------------------------------------- #
# Routing P1
# --------------------------------------------------------------------------- #


def _router() -> IntelligentRouter:
    reg = default_registry()
    cat = ModelCatalog()
    cat.add(ModelInfo(provider_id="openai_compatible", model="gpt-4o", supports_tool_calling=True,
                      supports_streaming=True, supports_vision=True))
    cat.add(ModelInfo(provider_id="openai_compatible", model="gpt-4o-mini", supports_tool_calling=True,
                      supports_streaming=True))
    return IntelligentRouter(reg, cat)


def test_hg_medium_preference_accepted() -> None:
    req = RequestAnalyzer.from_spec({"latency": "medium"})
    assert req.latency_preference == "medium"


def test_hg_metric_preference_field_operational() -> None:
    from kinetic_sdk.llm.routing.scoring import preference_weights

    low_latency = RequestAnalyzer.from_spec({"latency": "low"})
    base = preference_weights(RequestAnalyzer.from_spec({}))
    boosted = preference_weights(low_latency, base=dict(base))
    assert boosted["latency"] > base["latency"]


def test_hg_forbidden_capability_filters_model() -> None:
    router = _router()
    dec = router.route(RequestAnalyzer.from_spec({"tool_calling": True, "vision": False, "streaming": True}))
    assert dec.selected_model != "gpt-4o"  # vision-forbidden excludes gpt-4o
    assert any("forbidden" in r[2] for r in dec.rejected)