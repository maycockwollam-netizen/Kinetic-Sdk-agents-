"""Scoring helpers (PR #187): pass rate, per-evaluator, weighted totals."""

from __future__ import annotations

from collections import defaultdict
from typing import Mapping, Sequence

from kinetic_sdk.llm.evaluation.models import EvalResult


def per_evaluator(results: Sequence[EvalResult]) -> dict[str, dict[str, float | int]]:
    """Per-evaluator pass count / total / rate / mean score (deterministic)."""
    pass_count: dict[str, int] = defaultdict(int)
    total: dict[str, int] = defaultdict(int)
    score_sum: dict[str, float] = defaultdict(float)
    for r in results:
        total[r.evaluator_id] += 1
        score_sum[r.evaluator_id] += r.score
        if r.passed:
            pass_count[r.evaluator_id] += 1
    out: dict[str, dict[str, float | int]] = {}
    for eid in sorted(total):
        t = total[eid]
        out[eid] = {
            "passed": pass_count[eid],
            "total": t,
            "rate": pass_count[eid] / t,
            "avg_score": score_sum[eid] / t,
        }
    return out


def pass_rate(results: Sequence[EvalResult]) -> tuple[int, int, float]:
    """(passed, total, rate) over all results; total 0 -> rate 1.0 (vacuously)."""
    passed = sum(1 for r in results if r.passed)
    total = len(results)
    return passed, total, (passed / total) if total else 1.0


def weighted_total(
    results: Sequence[EvalResult],
    weights: Mapping[str, float] | None = None,
) -> float | None:
    """Weighted mean score (only when *weights* configured, else unweighted).

    A weighted score is used ONLY when the operator supplies weights; otherwise
    the unweighted mean is returned (no invented weights).
    """
    if not results:
        return None
    if weights:
        sum_w = 0.0
        acc = 0.0
        for r in results:
            w = weights.get(r.evaluator_id, 0.0)
            if w <= 0:
                continue
            acc += r.score * w
            sum_w += w
        return (acc / sum_w) if sum_w else None
    return sum(r.score for r in results) / len(results)