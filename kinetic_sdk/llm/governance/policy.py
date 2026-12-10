"""Governance policy engine (PR #186).

Deterministic, ordered policy evaluation over a prepared
:class:`GovernanceContext`. A *hard deny* can never be overruled by an
informational (soft) allow; required policies fail CLOSED when the information
they need is missing. Policies carry a version for audit; custom policies plug
in through :class:`GovernancePolicy`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from kinetic_sdk.llm.capabilities import LLMModelCapabilities as ProviderCapabilities
from kinetic_sdk.llm.governance.budget import BudgetDecision
from kinetic_sdk.llm.governance.money import Money
from kinetic_sdk.llm.governance.quota import QuotaDecision
from kinetic_sdk.llm.governance.usage import UsageRecord


@dataclass(frozen=True)
class Advisory:
    """Trusted attribution context (caller-provided ONLY; never guessed)."""

    project_id: str | None = None
    session_id: str | None = None
    task_id: str | None = None
    tenant_id: str | None = None


@dataclass(frozen=True)
class GovernanceContext:
    """Read-only inputs a policy evaluates."""

    request_id: str
    provider: str | None
    model: str | None
    advisory: Advisory = Advisory()
    estimated_usage: UsageRecord = field(default_factory=UsageRecord)
    estimated_cost: Money | None = None
    unknown_cost: bool = False
    budget: BudgetDecision | None = None
    quota: Sequence[QuotaDecision] = ()
    capabilities: ProviderCapabilities | None = None
    hint: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PolicyFinding:
    """One policy's verdict and explanation."""

    rule: str
    allowed: bool
    reason: str = ""
    hard_deny: bool = False  # when True, cannot be overridden by a soft allow
    soft: bool = False  # informational only


@dataclass(frozen=True)
class PolicyVerdict:
    allowed: bool
    reasons: tuple[str, ...] = ()
    policy_versions: Mapping[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "reasons": list(self.reasons),
            "policy_versions": dict(self.policy_versions),
        }


class GovernancePolicy(ABC):
    """One governance rule."""

    rule: str = "policy"
    version: str = "1"

    @abstractmethod
    def evaluate(self, ctx: GovernanceContext) -> PolicyFinding:
        """Return a finding. ``hard_deny`` findings decide the verdict."""


def _gsn() -> Callable[[], str]:
    import uuid
    return lambda: f"v{uuid.uuid4().hex[:8]}"


class ProviderAllowlistPolicy(GovernancePolicy):
    rule = "provider_allowlist"
    version = "1"

    def __init__(self, allowed_providers: Sequence[str]) -> None:
        self._allowed = frozenset(allowed_providers)

    def evaluate(self, ctx: GovernanceContext) -> PolicyFinding:
        if ctx.provider is None:
            return PolicyFinding(self.rule, False, "provider unknown", hard_deny=True)
        if ctx.provider in self._allowed:
            return PolicyFinding(self.rule, True)
        return PolicyFinding(self.rule, False, f"provider {ctx.provider} not allowlisted", hard_deny=True)


class ModelAllowlistPolicy(GovernancePolicy):
    rule = "model_allowlist"
    version = "1"

    def __init__(self, allowed_models: Sequence[str]) -> None:
        self._allowed = frozenset(allowed_models)

    def evaluate(self, ctx: GovernanceContext) -> PolicyFinding:
        if ctx.model is None:
            return PolicyFinding(self.rule, False, "model unknown", hard_deny=True)
        if ctx.model in self._allowed:
            return PolicyFinding(self.rule, True)
        return PolicyFinding(self.rule, False, f"model {ctx.model} not allowlisted", hard_deny=True)


class CostLimitPolicy(GovernancePolicy):
    """Reject when the estimated cost exceeds a per-request cap.

    An UNKNOWN cost fails CLOSED by default (it is never treated as free).
    """

    rule = "cost_limit"
    version = "1"

    def __init__(self, max_cost: Money, *, deny_unknown: bool = True) -> None:
        self._max = max_cost
        self._deny_unknown = deny_unknown

    def evaluate(self, ctx: GovernanceContext) -> PolicyFinding:
        if ctx.unknown_cost:
            if self._deny_unknown:
                return PolicyFinding(self.rule, False, "cost unknown (fail-closed)", hard_deny=True)
            return PolicyFinding(self.rule, True, "cost unknown (allowed)", soft=True)
        if ctx.estimated_cost is None:
            return PolicyFinding(self.rule, True, "")
        if ctx.estimated_cost.currency != self._max.currency:
            return PolicyFinding(self.rule, False, "estimate currency mismatch", hard_deny=True)
        if ctx.estimated_cost > self._max:
            return PolicyFinding(self.rule, False,
                                 f"estimated cost {ctx.estimated_cost} > limit {self._max}", hard_deny=True)
        return PolicyFinding(self.rule, True)


class BudgetEnforcementPolicy(GovernancePolicy):
    rule = "budget_enforcement"
    version = "1"

    def evaluate(self, ctx: GovernanceContext) -> PolicyFinding:
        if ctx.budget is None:
            return PolicyFinding(self.rule, True, "no scoped budget")
        if ctx.budget.allowed:
            return PolicyFinding(self.rule, True)
        return PolicyFinding(self.rule, False, ctx.budget.reason, hard_deny=True)


class QuotaEnforcementPolicy(GovernancePolicy):
    rule = "quota_enforcement"
    version = "1"

    def evaluate(self, ctx: GovernanceContext) -> PolicyFinding:
        for q in ctx.quota:
            if not q.allowed:
                return PolicyFinding(self.rule, False, q.reason, hard_deny=True)
        return PolicyFinding(self.rule, True)


class CapabilityGovernancePolicy(GovernancePolicy):
    """Require certain model capabilities; UNKNOWN capabilities fail closed."""

    rule = "capability_governance"
    version = "1"

    def __init__(self, required_capabilities: Sequence[str]) -> None:
        self._required = tuple(required_capabilities)

    def evaluate(self, ctx: GovernanceContext) -> PolicyFinding:
        caps = ctx.capabilities
        for name in self._required:
            attr = {"streaming": "supports_streaming", "tool_calling": "supports_tool_calling",
                    "vision": "supports_vision", "reasoning": "supports_reasoning",
                    "structured_output": "supports_structured_output"}.get(name, "")
            if caps is None or not getattr(caps, attr, None):
                return PolicyFinding(self.rule, False,
                                     f"model lacks required capability {name} (unknown -> fail closed)",
                                     hard_deny=True)
        return PolicyFinding(self.rule, True)


class CustomGovernancePolicy(GovernancePolicy):
    """Wrap a custom callable: ``fn(ctx) -> str | None`` (None = allow)."""

    rule = "custom"
    version = "1"

    def __init__(self, fn: Callable[[GovernanceContext], str | None], *, rule: str = "custom",
                 hard_deny: bool = True) -> None:
        self._fn = fn
        self.rule = rule
        self.hard_deny = hard_deny

    def evaluate(self, ctx: GovernanceContext) -> PolicyFinding:
        reason = self._fn(ctx)
        if reason is None:
            return PolicyFinding(self.rule, True)
        return PolicyFinding(self.rule, False, reason, hard_deny=self.hard_deny)


class PolicyEvaluator:
    """Evaluate an ordered policy set; hard-deny dominates soft-allow."""

    def __init__(self, policies: Sequence[GovernancePolicy]) -> None:
        self._policies = list(policies)

    @property
    def versions(self) -> dict[str, str]:
        return {p.rule: p.version for p in self._policies}

    def evaluate(self, ctx: GovernanceContext) -> PolicyVerdict:
        findings = [p.evaluate(ctx) for p in self._policies]
        denials = [f for f in findings if (not f.allowed) and (not f.soft)]
        if denials:
            return PolicyVerdict(
                False,
                reasons=tuple(d.reason for d in denials),
                policy_versions=self.versions,
            )
        returns: list[str] = []
        soft_fail = [f for f in findings if (not f.allowed) and f.soft]
        if soft_fail:
            returns.append("soft policy notes: " + "; ".join(f.reason for f in soft_fail))
        return PolicyVerdict(True, reasons=tuple(returns), policy_versions=self.versions)