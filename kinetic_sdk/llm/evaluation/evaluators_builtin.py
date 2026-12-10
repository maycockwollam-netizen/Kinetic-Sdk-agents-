"""Built-in deterministic evaluators (PR #187).

All return structured :class:`EvalResult`. None executes tools, none calls an
LLM, none reads secrets. Missing data is reported as a FAILED result with an
explicit reason (never treated as passing-zero).
"""

from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from typing import Sequence

from kinetic_sdk.llm.evaluation.evaluators import Evaluator, normalize_text
from kinetic_sdk.llm.evaluation.models import EvalInstance, EvalResult


class ExactMatchEvaluator(Evaluator):
    id = "exact_match"
    version = "1"

    def __init__(self, *, casefold: bool = True, collapse: bool = True) -> None:
        self._cf = casefold
        self._collapse = collapse

    def evaluate(self, instance: EvalInstance) -> EvalResult:
        expected = instance.case.expected
        if expected is None:
            return EvalResult("exact_match", self.version, False, 0.0,
                              reason="no expected output in case")
        a = normalize_text(instance.response, casefold=self._cf, collapse=self._collapse)
        b = normalize_text(expected, casefold=self._cf, collapse=self._collapse)
        return EvalResult(
            "exact_match", self.version, a == b, 1.0 if a == b else 0.0,
            reason="" if a == b else "output did not match expected",
            evidence={"expected": expected, "got": instance.response},
        )


class ContainsEvaluator(Evaluator):
    id = "contains"
    version = "1"

    def __init__(self, required: str | Sequence[str]) -> None:
        self._required = [required] if isinstance(required, str) else list(required)

    def evaluate(self, instance: EvalInstance) -> EvalResult:
        haystack = normalize_text(instance.response, casefold=True)
        matched = sum(1 for needle in self._required if normalize_text(needle, casefold=True) in haystack)
        passed = matched == len(self._required)
        return EvalResult(
            "contains", self.version, passed, (matched / len(self._required)) if self._required else 1.0,
            reason="" if passed else f"missing {len(self._required) - matched} required substring(s)",
            evidence={"matched": matched, "required": len(self._required)},
        )


class StructuredOutputEvaluator(Evaluator):
    id = "structured_output"
    version = "1"

    def __init__(self, *, required_keys: Sequence[str] = ()) -> None:
        self._required = tuple(required_keys)

    def evaluate(self, instance: EvalInstance) -> EvalResult:
        try:
            data = json.loads(instance.response)
        except json.JSONDecodeError as exc:
            return EvalResult("structured_output", self.version, False, 0.0,
                              reason="response is not valid JSON", evidence={"error": str(exc)})
        if not isinstance(data, dict):
            if self._required:
                # required_keys only apply to objects; a non-object (incl. an
                # empty array) cannot satisfy them and must NOT pass.
                return EvalResult("structured_output", self.version, False, 0.0,
                                  reason="expected an object (required_keys apply only to objects)")
            return EvalResult("structured_output", self.version, isinstance(data, list),
                              1.0 if isinstance(data, list) else 0.0,
                              reason="expected array/object")
        missing = [k for k in self._required if k not in data]
        passed = not missing
        return EvalResult(
            "structured_output", self.version, passed,
            1.0 if passed else 0.0,
            reason="" if passed else f"missing keys {missing}",
            evidence={"provided_keys": sorted(data), "required": list(self._required)},
        )


class ToolCallEvaluator(Evaluator):
    id = "tool_call"
    version = "1"

    def __init__(self, *, expected_name: str | None = None,
                 required_arguments: Sequence[str] = (), forbid_extra: bool = False) -> None:
        self._name = expected_name
        self._args = tuple(required_arguments)
        self._forbid_extra = forbid_extra

    def evaluate(self, instance: EvalInstance) -> EvalResult:
        calls = instance.tool_calls
        if not calls:
            return EvalResult("tool_call", self.version, False, 0.0, reason="no tool calls made")
        # A compliant call must satisfy name + required arguments.
        for call in calls:
            name = call.get("name")
            args = call.get("arguments") or {}
            if not isinstance(args, dict):
                args = {}
            if self._name is not None and name != self._name:
                continue
            missing = [k for k in self._args if k not in args]
            if missing:
                continue
            if self._forbid_extra and set(args) - set(self._args):
                continue
            return EvalResult("tool_call", self.version, True, 1.0,
                              reason="", evidence={"tool": call})
        return EvalResult(
            "tool_call", self.version, False, 0.0,
            reason=f"no compliant tool call (expected name={self._name}, args={list(self._args)})",
        )


class CapabilityComplianceEvaluator(Evaluator):
    id = "capability_compliance"
    version = "1"

    def __init__(self, *, content_required: bool = True) -> None:
        self._content = content_required

    def evaluate(self, instance: EvalInstance) -> EvalResult:
        if self._content and not instance.response.strip():
            return EvalResult("capability_compliance", self.version, False, 0.0,
                              reason="response empty (content-required capability unmet)")
        return EvalResult("capability_compliance", self.version, True, 1.0)


class LengthConstraintEvaluator(Evaluator):
    id = "length_constraint"
    version = "1"

    def __init__(self, *, max_chars: int | None = None, max_output_tokens: int | None = None) -> None:
        self._chars = max_chars
        self._tokens = max_output_tokens

    def evaluate(self, instance: EvalInstance) -> EvalResult:
        if self._chars is not None and len(instance.response) > self._chars:
            return EvalResult("length_constraint", self.version, False, 0.0,
                              reason=f"output exceeds {self._chars} chars")
        if self._tokens is not None:
            out = (instance.usage or {}).get("output_tokens")
            if out is None:
                return EvalResult("length_constraint", self.version, False, 0.0,
                                  reason="missing token usage (cannot enforce token limit)")
            if int(out) > self._tokens:
                return EvalResult("length_constraint", self.version, False, 0.0,
                                  reason=f"output tokens {out} exceed {self._tokens}")
        return EvalResult("length_constraint", self.version, True, 1.0)


class LatencyEvaluator(Evaluator):
    id = "latency"
    version = "1"

    def __init__(self, max_ms: float) -> None:
        self._max = float(max_ms)

    def evaluate(self, instance: EvalInstance) -> EvalResult:
        lat = instance.latency_ms
        if lat is None:
            return EvalResult("latency", self.version, False, 0.0, reason="missing latency")
        passed = lat <= self._max
        score = max(0.0, min(1.0, 1.0 - (lat / self._max)))
        return EvalResult("latency", self.version, passed, score,
                          reason="" if passed else f"latency {lat:.0f}ms > {self._max:.0f}ms",
                          evidence={"latency_ms": lat, "max_ms": self._max})


class CostEvaluator(Evaluator):
    id = "cost"
    version = "1"

    def __init__(self, max_cost: str, *, use_actual: bool = True, currency: str | None = None) -> None:
        self._max = _money(max_cost)
        self._actual = use_actual
        self._currency = currency

    def evaluate(self, instance: EvalInstance) -> EvalResult:
        cost = instance.cost or {}
        if cost.get("unknown_cost"):
            return EvalResult("cost", self.version, False, 0.0, reason="cost unknown (not free)")
        reported_currency = cost.get("currency")
        if self._currency is not None and reported_currency is not None and reported_currency != self._currency:
            return EvalResult("cost", self.version, False, 0.0,
                              reason=f"currency mismatch: {reported_currency} != {self._currency}")
        key = "actual_cost" if self._actual else "estimated_cost"
        if self._actual and "actual_cost" not in cost:
            # do not silently use estimated as actual
            return EvalResult("cost", self.version, False, 0.0,
                              reason="no actual cost recorded (cannot use estimate as actual)")
        raw = cost.get(key)
        if raw is None:
            # fall back to estimate ONLY if explicitly configured to (use_actual=False)
            if not self._actual:
                raw = cost.get("estimated_cost")
            if raw is None:
                return EvalResult("cost", self.version, False, 0.0, reason="cost missing")
        value = _money(str(raw))
        passed = value <= self._max
        return EvalResult("cost", self.version, passed,
                          1.0 if passed else 0.0,
                          reason="" if passed else f"cost {value} > limit {self._max}",
                          evidence={"basis": "actual" if self._actual else "estimated", "cost": str(raw)})


class ReliabilityEvaluator(Evaluator):
    id = "reliability"
    version = "1"

    def __init__(self, *, max_retries: int = 0, max_fallbacks: int = 0, max_timeouts: int = 0) -> None:
        self._r = max_retries
        self._f = max_fallbacks
        self._t = max_timeouts

    def evaluate(self, instance: EvalInstance) -> EvalResult:
        problems = []
        if instance.retries > self._r:
            problems.append(f"retries {instance.retries}>{self._r}")
        if instance.fallbacks > self._f:
            problems.append(f"fallbacks {instance.fallbacks}>{self._f}")
        if instance.timeouts > self._t:
            problems.append(f"timeouts {instance.timeouts}>{self._t}")
        passed = not problems and instance.success
        penalty = len(problems) / 3.0
        return EvalResult("reliability", self.version, passed, max(0.0, 1.0 - penalty),
                          reason="; ".join(problems) if problems else "",
                          evidence={"retries": instance.retries, "fallbacks": instance.fallbacks,
                                    "timeouts": instance.timeouts})


def _money(value: str) -> Decimal:
    try:
        return Decimal(value)
    except InvalidOperation as exc:
        from kinetic_sdk.llm.evaluation.datasets import EvaluationDatasetError
        raise EvaluationDatasetError(f"invalid money value {value!r}") from exc