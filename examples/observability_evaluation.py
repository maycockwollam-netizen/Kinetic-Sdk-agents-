"""Observability + Evaluation example (PR #187). Run directly with fake client.

    python examples/observability_evaluation.py
"""

from __future__ import annotations

from kinetic_sdk.llm.client import LLMClient, LLMResponse
from kinetic_sdk.llm.evaluation import (
    Baseline,
    EvaluationDataset,
    EvaluationRunner,
    Evaluator,
    EvalCase,
    EvalInstance,
    EvalResult,
    ExactMatchEvaluator,
    InMemoryBaselineStore,
    StructuredOutputEvaluator,
    compare,
)
from kinetic_sdk.llm.observability import (
    InMemoryExporter,
    JSONLExporter,
    ObservabilityContext,
    ObservabilityManager,
    open_context,
)


class FakeLLM(LLMClient):
    model = "fake/model"

    def chat(self, messages, tools=None, system=None, **kwargs):  # type: ignore[override]
        return LLMResponse(content="the answer is 42", usage={"input_tokens": 5, "output_tokens": 3})


def main() -> int:
    jsonl = __import__("tempfile").NamedTemporaryFile(suffix=".jsonl", delete=False).name
    in_mem = InMemoryExporter()
    mgr = ObservabilityManager(exporters=[JSONLExporter(jsonl), in_mem])
    ctx = ObservabilityContext(request_id="req-1", provider="fake", model="fake/model")

    # 1) enable observability, 2) trace a sync request, 4) export JSONL
    client = mgr.instrument(FakeLLM())
    with open_context(ctx):
        print("chat:", client.chat([]).content)
    mgr.flush()
    print("events exported:", [e.event_type for e in in_mem.events()])
    print("metrics snapshot counters:", mgr.metrics_snapshot()["counters"])
    mgr.shutdown()

    # 6) build an evaluation dataset, 7) run deterministic evaluators
    ds = EvaluationDataset(
        [EvalCase("a", "q1", "42", required_properties=("42",)),
         EvalCase("b", "q2", "{}")],
        version=1, name="demo",
    )
    runner = EvaluationRunner([ExactMatchEvaluator(), StructuredOutputEvaluator()])
    instances = [
        EvalInstance(case=ds.case("a"), response="the answer is 42", latency_ms=20),
        EvalInstance(case=ds.case("b"), response='{"v": 1}', latency_ms=40),
    ]
    report1 = runner.evaluate(instances, model="fake/model", provider="fake")
    report2 = runner.evaluate(
        [EvalInstance(case=ds.case("a"), response="nope", latency_ms=20),
         EvalInstance(case=ds.case("b"), response='{"v": 1}', latency_ms=500)],
        model="fake/model-2", provider="fake",
    )
    print(report1.to_markdown())

    # 8) compare runs, 9) detect regression
    store = InMemoryBaselineStore()
    baseline = Baseline.from_report("base", report1)
    store.save(baseline)
    reg = compare(baseline, report2, thresholds={"pass_rate": 0.2, "eval.exact_match.rate": 0.2})
    print(reg.to_markdown())

    # 10) custom evaluator
    class NonEmpty(Evaluator):
        id = "non_empty"
        version = "1"

        def evaluate(self, instance: EvalInstance) -> EvalResult:
            ok = bool(instance.response.strip())
            return EvalResult("non_empty", "1", ok, 1.0 if ok else 0.0)

    custom = EvaluationRunner([NonEmpty()]).evaluate(instances, model="fake/model")
    print("custom evaluator pass rate:", custom.pass_rate)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())