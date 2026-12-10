"""Evaluation engine tests (PR #187). Offline + deterministic."""

from __future__ import annotations

import pytest

from kinetic_sdk.llm.evaluation import (
    Baseline,
    CapabilityComplianceEvaluator,
    ContainsEvaluator,
    CostEvaluator,
    EvalCase,
    EvalInstance,
    EvalResult,
    EvaluationDataset,
    EvaluationDatasetError,
    EvaluationReport,
    EvaluationRunner,
    ExactMatchEvaluator,
    InMemoryBaselineStore,
    LatencyEvaluator,
    LengthConstraintEvaluator,
    RegressionStatus,
    ReliabilityEvaluator,
    StructuredOutputEvaluator,
    ToolCallEvaluator,
    compare,
)


def _case(case_id="c1", expected="hello", **kw) -> EvalCase:
    return EvalCase(case_id=case_id, input="in", expected=expected, **kw)


def _inst(case=None, response="hello", **kw) -> EvalInstance:
    return EvalInstance(case=case or _case(), response=response, **kw)


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #


def test_dataset_validation_versioning_roundtrip() -> None:
    ds = EvaluationDataset([_case("a"), _case("b")], version=3, name="d")
    assert ds.case_ids == ["a", "b"]
    ds2 = EvaluationDataset.from_json(ds.to_json())
    assert ds2.case_ids == ds.case_ids and ds2.version == 3
    with pytest.raises(EvaluationDatasetError):
        EvaluationDataset([_case("a"), _case("a")])


def test_dataset_jsonl() -> None:
    ds = EvaluationDataset([_case("a"), _case("b")], version=1)
    loaded = EvaluationDataset.from_jsonl(ds.to_jsonl(), version=1)
    assert loaded.case_ids == ["a", "b"]


# --------------------------------------------------------------------------- #
# Built-in evaluators
# --------------------------------------------------------------------------- #


def test_exact_match_and_contains() -> None:
    em = ExactMatchEvaluator()
    assert em.evaluate(_inst(case=_case(expected="HELLO"), response=" hello\n")).passed  # normalized
    assert em.evaluate(_inst(case=_case(expected="x"), response="y")).passed is False
    co = ContainsEvaluator(["error", "raised"])
    assert co.evaluate(_inst(response="an error was raised")).passed
    assert co.evaluate(_inst(response="nothing")).passed is False


def test_structured_output_evaluator() -> None:
    so = StructuredOutputEvaluator(required_keys=["name", "value"])
    assert so.evaluate(_inst(response='{"name": "x", "value": 1}')).passed
    assert so.evaluate(_inst(response='{"name": "x"}')).passed is False
    assert so.evaluate(_inst(response="not json")).passed is False


def test_tool_call_evaluator() -> None:
    tc = ToolCallEvaluator(expected_name="search", required_arguments=["q"])
    good = _inst(tool_calls=({"name": "search", "arguments": {"q": "x"}},))
    assert tc.evaluate(good).passed
    bad = _inst(tool_calls=({"name": "other", "arguments": {"q": "x"}},))
    assert tc.evaluate(bad).passed is False
    assert tc.evaluate(_inst()).passed is False  # no tool calls -> fail


def test_length_latency_cost_reliability_capability() -> None:
    length = LengthConstraintEvaluator(max_output_tokens=10)
    assert length.evaluate(_inst(usage={"output_tokens": 5})).passed
    assert length.evaluate(_inst(usage={"output_tokens": 50})).passed is False
    assert length.evaluate(_inst(usage=None)).passed is False  # missing usage != pass

    lat = LatencyEvaluator(max_ms=100)
    assert lat.evaluate(_inst(latency_ms=50)).passed
    assert lat.evaluate(_inst(latency_ms=None)).passed is False  # missing != zero

    cost = CostEvaluator("0.01", use_actual=True)
    assert cost.evaluate(_inst(cost={"actual_cost": "0.005"})).passed
    assert cost.evaluate(_inst(cost={"unknown_cost": True})).passed is False
    # cannot use estimate when actual requested
    assert cost.evaluate(_inst(cost={"estimated_cost": "0.0001"})).passed is False

    rel = ReliabilityEvaluator(max_retries=1, max_fallbacks=0)
    assert rel.evaluate(_inst(retries=1)).passed
    assert rel.evaluate(_inst(retries=5)).passed is False

    cap = CapabilityComplianceEvaluator()
    assert cap.evaluate(_inst(response="ok")).passed
    assert cap.evaluate(_inst(response="")).passed is False


def test_custom_evaluator_interface() -> None:
    from kinetic_sdk.llm.evaluation import Evaluator

    class Always(Evaluator):
        id = "custom"
        version = "1"

        def evaluate(self, instance):
            return EvalResult("custom", "1", True, 1.0)

    assert Always().evaluate(_inst()).passed


# --------------------------------------------------------------------------- #
# Runner + scoring + report
# --------------------------------------------------------------------------- #


def _sample_ds():
    return EvaluationDataset([_case("c1", "hello"), _case("c2", "world")], version=3, name="ds")


def _instances(ds, responses):
    return [EvalInstance(case=ds.case(cid), response=text, latency_ms=m)
            for cid, (text, m) in responses.items()]


def test_runner_evaluate_aggregates_report() -> None:
    ds = _sample_ds()
    instances = _instances(ds, {"c1": ("hello", 20), "c2": ("world", 200)})
    runner = EvaluationRunner([ExactMatchEvaluator(), LatencyEvaluator(max_ms=100)])
    report = runner.evaluate(instances, model="m", provider="p", dataset_name=ds.name, dataset_version=ds.version)
    # results: exact(c1 pass, c2 pass) + latency(c1 pass, c2 fail) = 3 passed
    assert report.passed == 3
    assert report.per_evaluator["exact_match"]["rate"] == 1.0
    assert report.per_evaluator["latency"]["rate"] == 0.5
    assert report.latency_summary["mean_ms"] == 110.0
    md = report.to_markdown()
    assert "Pass Rate" in md


def test_runner_evaluate_dataset_and_isolate_failures() -> None:
    ds = _sample_ds()

    class Booms(ExactMatchEvaluator):
        def evaluate(self, instance):
            raise RuntimeError("boom")

    runner = EvaluationRunner([Booms()])
    report = runner.evaluate_dataset(ds, {"c1": "hello", "c2": "world"})
    # evaluator raised -> per-instance failing EvalResult; batch preserved.
    assert report.total == 2
    assert report.per_evaluator["exact_match"]["passed"] == 0


@pytest.mark.asyncio
async def test_runner_async() -> None:
    ds = _sample_ds()
    instances = _instances(ds, {"c1": ("hello", 10), "c2": ("world", 10)})
    runner = EvaluationRunner([ExactMatchEvaluator()], concurrency=2)
    report = await runner.evaluate_async(instances, model="m")
    assert report.pass_rate == 1.0


# --------------------------------------------------------------------------- #
# Baselines + regression
# --------------------------------------------------------------------------- #


def _report(pass_rate, score, ev_rate, **kw) -> EvaluationReport:
    return EvaluationReport(
        run_id="r", dataset_name="ds", dataset_version=3,
        evaluator_versions={"exact_match": "1"},
        per_evaluator={"exact_match": {"rate": ev_rate, "passed": 0, "total": 1, "avg_score": ev_rate}},
        overall_score=score, pass_rate=pass_rate, passed=0, total=1, coverage=1.0, **kw,
    )


def test_baseline_save_no_silent_overwrite() -> None:
    store = InMemoryBaselineStore()
    base = Baseline.from_report("b1", _report(0.9, 0.9, 0.9))
    store.save(base)
    with pytest.raises(Exception):
        store.save(base)  # no silent overwrite
    store.save(base, replace=True)  # explicit promotion allowed


def test_regression_detection_threshold_and_missing() -> None:
    baseline = Baseline.from_report("b1", _report(0.9, 0.9, 0.9))
    regressed = compare(baseline, _report(0.4, 0.4, 0.4),
                        thresholds={"pass_rate": 0.1})
    assert regressed.status is RegressionStatus.REGRESSED
    ok = compare(baseline, _report(0.95, 0.95, 0.95), thresholds={"pass_rate": 0.1})
    assert ok.status is RegressionStatus.PASS


def test_regression_version_mismatch_not_evaluated() -> None:
    baseline = Baseline.from_report("b1", _report(0.9, 0.9, 0.9))
    from kinetic_sdk.llm.evaluation import EvaluationReport

    current = EvaluationReport(run_id="r", dataset_name="ds", dataset_version=999,
                               evaluator_versions={"exact_match": "1"}, per_evaluator={},
                               overall_score=None, pass_rate=0.9, passed=0, total=1, coverage=1.0)
    report = compare(baseline, current, thresholds={"pass_rate": 0.1})
    assert report.status is RegressionStatus.NOT_EVALUATED
    assert report.warnings  # version mismatch surfaced, not silent


def test_report_json_and_markdown() -> None:
    r = _report(0.9, 0.95, 0.9)
    assert '"pass_rate"' in r.to_json()
    assert "## Evaluation Run" in r.to_markdown()