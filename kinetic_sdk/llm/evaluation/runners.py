"""Evaluation runner (PR #187): sync + async, isolated failures, batching."""

from __future__ import annotations

import asyncio
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Mapping, Sequence

from kinetic_sdk.llm.evaluation.datasets import EvaluationDataset
from kinetic_sdk.llm.evaluation.models import EvalCase, EvalInstance, EvalResult
from kinetic_sdk.llm.evaluation.reports import EvaluationReport, build_report


class EvaluationRunner:
    """Run one or more :class:`Evaluator` over instances (offline)."""

    def __init__(
        self,
        evaluators: Sequence[Any],
        *,
        concurrency: int = 1,
        evaluator_timeout_ms: float | None = None,
    ) -> None:
        if concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        self.evaluators = list(evaluators)
        self._versions = {e.id: e.version for e in self.evaluators}
        self.concurrency = concurrency
        self.timeout_ms = evaluator_timeout_ms
        self._current_missing = 0

    # --- evaluation over instances ----------------------------------------

    def evaluate(self, instances: Sequence[EvalInstance], *, weights=None,
                 model=None, provider=None, routing_policy=None,
                 sdk_version=None, dataset_name="inline", dataset_version=1) -> EvaluationReport:
        results = self._run_all(instances)
        return self._report(instances, results, weights=weights, model=model, provider=provider,
                            routing_policy=routing_policy, sdk_version=sdk_version,
                            dataset_name=dataset_name, dataset_version=dataset_version)

    def evaluate_dataset(self, dataset: EvaluationDataset,
                         responses: Mapping[str, str | EvalInstance], *, weights=None,
                         model=None, provider=None, routing_policy=None,
                         sdk_version=None) -> EvaluationReport:
        present = []
        missing = 0
        for case in dataset:
            resp = responses.get(case.case_id)
            if resp is None:
                missing += 1  # missing responses are NOT silently empty/evaluated
                continue
            present.append(self._to_instance(case, resp))
        self._current_missing = missing
        return self.evaluate(
            present, weights=weights, model=model, provider=provider,
            routing_policy=routing_policy, sdk_version=sdk_version,
            dataset_name=dataset.name, dataset_version=dataset.version,
        )

    @staticmethod
    def _to_instance(case: EvalCase, response: str | EvalInstance | None) -> EvalInstance:
        if isinstance(response, EvalInstance):
            return EvalInstance(case=response.case, response=response.response,
                                tool_calls=response.tool_calls, latency_ms=response.latency_ms,
                                usage=response.usage, cost=response.cost,
                                provider=response.provider, model=response.model,
                                retries=response.retries, fallbacks=response.fallbacks,
                                timeouts=response.timeouts, success=response.success)
        return EvalInstance(case=case, response=response or "")

    def _run_all(self, instances: Sequence[EvalInstance]) -> list[EvalResult]:
        pairs = [(e, inst) for inst in instances for e in self.evaluators]
        if self.concurrency <= 1:
            return [self._run_one(e, i) for e, i in pairs]
        results: list[EvalResult] = [None] * len(pairs)  # type: ignore[list-item]
        with ThreadPoolExecutor(max_workers=self.concurrency) as ex:
            futs = {ex.submit(self._run_one, e, i): idx for idx, (e, i) in enumerate(pairs)}
            for fut, idx in futs.items():
                try:
                    results[idx] = fut.result(timeout=self.timeout_ms / 1000.0 if self.timeout_ms else None)
                except Exception as exc:  # noqa: BLE001 - isolate + preserve others
                    results[idx] = EvalResult("unknown", "1", False, 0.0, reason=f"runner error: {exc}")
        return results

    def _run_one(self, evaluator: Any, instance: EvalInstance) -> EvalResult:
        try:
            return evaluator.evaluate(instance)
        except Exception as exc:  # noqa: BLE001 - one evaluator failure never loses the batch
            return EvalResult(evaluator.id, evaluator.version, False, 0.0,
                              reason=f"evaluator raised: {type(exc).__name__}: {exc}")

    # --- async ------------------------------------------------------------

    async def evaluate_async(self, instances: Sequence[EvalInstance], *, weights=None,
                             model=None, provider=None, routing_policy=None,
                             sdk_version=None, dataset_name="inline", dataset_version=1) -> EvaluationReport:
        sem = asyncio.Semaphore(self.concurrency)
        pairs = [(e, inst) for inst in instances for e in self.evaluators]

        async def _one(idx: int, e: Any, i: EvalInstance) -> tuple[int, EvalResult]:
            async with sem:
                return idx, await asyncio.to_thread(self._run_one, e, i)

        tasks = [asyncio.create_task(_one(idx, e, i)) for idx, (e, i) in enumerate(pairs)]
        ordered: list[EvalResult] = [None] * len(pairs)  # type: ignore[list-item]
        for task in asyncio.as_completed(tasks):
            idx, result = await task
            ordered[idx] = result
        return self._report(instances, ordered, weights=weights, model=model, provider=provider,
                            routing_policy=routing_policy, sdk_version=sdk_version,
                            dataset_name=dataset_name, dataset_version=dataset_version)

    # --- reporting --------------------------------------------------------

    def _report(self, instances, results, **kw) -> EvaluationReport:
        latencies = [i.latency_ms for i in instances]
        actual = [((i.cost or {}).get("actual_cost")) for i in instances]
        currencies = [((i.cost or {}).get("currency")) for i in instances]
        retries = sum(i.retries for i in instances)
        report = build_report(
            run_id=uuid.uuid4().hex,
            evaluator_versions=self._versions,
            results=results,
            requested_evaluators=[] if not self.evaluators else list(self._versions),
            latencies=latencies,
            actual_costs=actual,
            actual_cost_currencies=currencies,
            retries_total=retries,
            missing_responses=self._current_missing,
            **kw,
        )
        if report.total == 0:
            # No results -> NOT a pass (never report a vacuous PASS).
            report.pass_rate = 0.0
            report.overall_score = None
        return report