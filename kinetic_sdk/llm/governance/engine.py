"""Governance Engine facade (PR #186).

The single integration entry point: pre-execution authorization (policies +
budget reservation + quota), then post-execution reconciliation (usage
normalize -> actual cost -> budget reconcile -> ledger commit -> quota -> audit
events). It composes the accounting/cost/ledger/budget/quota/policy/events
modules WITHOUT touching the Agent Engine, Router or Reliability layer.

Key invariants honoured:

* no provider call happens before authorization when enforcement is on
  (``authorize`` returns ``allowed=False`` and nothing executes);
* ESTIMATED is never reported as ACTUAL cost;
* missing usage/pricing is UNKNOWN, never zero/free;
* budget reservation is ATOMIC per scope and rolled back on rejection;
* ledger commits are idempotent (no double-cost on duplicate completion);
* retries are accounted correctly (per logical request once; per-attempt actual
  usage preserved in the ledger with an attempt id).
"""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from kinetic_sdk.llm.governance.budget import (
    BudgetDecision,
    BudgetError,
    BudgetManager,
    Reservation,
    scope_key,
)
from kinetic_sdk.llm.governance.cost import CostCalculator, CostResult, PricingInfo
from kinetic_sdk.llm.governance.events import (
    ACCOUNTING_FAILURE,
    BUDGET_RECONCILED,
    BUDGET_RELEASED,
    BUDGET_RESERVED,
    COST_ESTIMATED,
    COST_RECONCILED,
    QUOTA_EXCEEDED,
    REQUEST_AUTHORIZED,
    REQUEST_REJECTED,
    USAGE_RECORDED,
    EventSink,
    GovernanceEvent,
    GovernanceObserver,
)
from kinetic_sdk.llm.governance.ledger import (
    InMemoryUsageLedger,
    UsageLedger,
    UsageLedgerEntry,
    new_event_id,
)
from kinetic_sdk.llm.governance.money import Money
from kinetic_sdk.llm.governance.policy import (
    Advisory,
    GovernanceContext,
    PolicyEvaluator,
    PolicyVerdict,
)
from kinetic_sdk.llm.governance.quota import QuotaDecision, QuotaManager
from kinetic_sdk.llm.governance.usage import (
    UsageRecord,
    UsageSource,
    UsageValidationError,
    normalize_usage,
    unknown_usage,
)

PricingResolver = Callable[[str, str], PricingInfo | None]


class GovernanceDeniedError(RuntimeError):
    """A request was rejected by governance (no provider call was made)."""


@dataclass(frozen=True)
class GovernanceDecision:
    request_id: str
    allowed: bool
    reasons: tuple[str, ...] = ()
    estimated_cost: str | None = None
    unknown_cost: bool = False
    reserved: tuple[str, ...] = ()
    quota_status: tuple[tuple[str, bool, str], ...] = ()
    policy_versions: Mapping[str, str] = field(default_factory=dict)
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "allowed": self.allowed,
            "reasons": list(self.reasons),
            "estimated_cost": self.estimated_cost,
            "unknown_cost": self.unknown_cost,
            "reserved": list(self.reserved),
            "quota_status": [list(q) for q in self.quota_status],
            "policy_versions": dict(self.policy_versions),
            "timestamp": self.timestamp,
        }


@dataclass
class _Approval:
    request_id: str
    provider: str | None
    model: str | None
    advisory: Advisory
    estimated_usage: UsageRecord
    estimated_cost: Money | None
    pricing: PricingInfo | None
    reservations: list[Reservation]
    quota_grants: list[str]
    quota_keys: list[str]
    created_at: float = field(default_factory=time.monotonic)


class GovernanceEngine:
    """Compose ledger+budget+quota+policy+cost+events into one entry point."""

    def __init__(
        self,
        *,
        ledger: UsageLedger | None = None,
        budget: BudgetManager | None = None,
        quota: QuotaManager | None = None,
        evaluator: PolicyEvaluator,
        calculator: CostCalculator | None = None,
        pricing: PricingResolver | None = None,
        event_sinks: Sequence[EventSink] = (),
        observer: GovernanceObserver | None = None,
        reservation_ttl: float = 300.0,
    ) -> None:
        self.ledger = ledger if ledger is not None else InMemoryUsageLedger()
        self.budget = budget if budget is not None else BudgetManager(reservation_ttl=reservation_ttl)
        self.quota = quota if quota is not None else QuotaManager()
        self.evaluator = evaluator
        self.calculator = calculator if calculator is not None else CostCalculator()
        self.pricing_resolver = pricing
        self._sinks = list(event_sinks)
        self._observer = observer
        self._approvals: dict[str, _Approval] = {}
        #: Post-execution context kept so LATER retry attempts can still land
        #: their per-attempt usage in the ledger without double-settling budgets.
        self._post: dict[str, _Approval] = {}
        self._approval_ttl = reservation_ttl
        self._lock = threading.RLock()

    # --- events / observer -----------------------------------------------

    def _emit(self, event_type: str, request_id: str, **payload: Any) -> None:
        event = GovernanceEvent(event_type, request_id, payload)
        for sink in self._sinks:
            try:
                sink.emit(event)
            except Exception:  # noqa: BLE001 - event failures must not lose accounting data
                self._track("governance.event_failures", 1)

    def _track(self, metric: str, amount: float = 1) -> None:
        if self._observer is not None:
            try:
                self._observer.track(metric, amount)
            except Exception:  # noqa: BLE001 - observer must not break accounting
                pass

    def _gauge(self, metric: str, value: float) -> None:
        if self._observer is not None:
            try:
                self._observer.gauge(metric, value)
            except Exception:  # noqa: BLE001
                pass

    # --- pre-execution: authorization ------------------------------------

    def authorize(
        self,
        *,
        provider: str,
        model: str,
        advisory: Advisory,
        estimated_usage: UsageRecord | None = None,
        estimated_cost: Money | None = None,
        request_id: str | None = None,
        estimated_extra_tokens: int = 0,
    ) -> GovernanceDecision:
        """Authorize a request BEFORE any provider call. Returns a decision."""
        request_id = request_id or uuid.uuid4().hex
        est = estimated_usage or UsageRecord(
            source=UsageSource.ESTIMATED,
            input_tokens=None, output_tokens=None,
        )
        # Cost estimate (ESTIMATED basis) — never an actual.
        pricing = None
        if self.pricing_resolver is not None:
            try:
                pricing = self.pricing_resolver(provider, model)
            except Exception:  # noqa: BLE001 - pricing failure is an unknown-cost signal
                pricing = None
        cost_result: CostResult | None = None
        if estimated_cost is None:
            cost_result = self.calculator.calculate(est, pricing)
            estimated_cost = cost_result.amount
            unknown_cost = cost_result.unknown_cost
        else:
            unknown_cost = estimated_cost is None
        self._emit(COST_ESTIMATED, request_id,
                   provider=provider, model=model,
                   estimated_cost=estimated_cost.serialize() if estimated_cost else None,
                   unknown=unknown_cost)

        # 1) quotas (global/provider/model/project scope), log which gates.
        quota_status: list[tuple[str, bool, str]] = []
        quota_grants: list[str] = []
        quota_keys: list[str] = []
        for key in self._quota_keys(provider, model, advisory):
            if not self.quota.has_limit(key):
                continue
            quota_dec = self.quota.authorize_request(key, estimated_tokens=estimated_extra_tokens)
            quota_keys.append(key)
            quota_status.append((key, quota_dec.allowed, quota_dec.reason))
            if quota_dec.concurrent_grant:
                quota_grants.append(quota_dec.concurrent_grant)
            if not quota_dec.allowed:
                # Roll back any grants we admitted so far before rejecting.
                for g in quota_grants:
                    self.quota.release_concurrent(g)
                self._emit(QUOTA_EXCEEDED, request_id, key=key, reason=quota_dec.reason)
                return self._deny(request_id, provider, model, estimated_cost, unknown_cost,
                                  quota_status, ("quota", quota_dec.reason))

        # 2) budgets per scope (atomic reservations rolled back on failure).
        reservations: list[Reservation] = []
        scope_results: list[BudgetDecision] = []
        for scope in self._budget_scopes(advisory):
            bdec = self.budget.reserve(scope, est, estimated_cost)
            scope_results.append(bdec)
            if bdec.allowed and bdec.reserved is not None:
                reservations.append(bdec.reserved)
                self._emit(BUDGET_RESERVED, request_id, scope=scope,
                           reserved_cost=bdec.reserved.reserved_cost.serialize())
            if not bdec.allowed:
                for r in reservations:
                    self.budget.release(r)
                for g in quota_grants:
                    self.quota.release_concurrent(g)
                return self._deny(request_id, provider, model, estimated_cost, unknown_cost,
                                  quota_status, ("budget", bdec.reason))

        # 3) policies (fail-closed; hard-deny decides).
        context = GovernanceContext(
            request_id=request_id, provider=provider, model=model, advisory=advisory,
            estimated_usage=est, estimated_cost=estimated_cost, unknown_cost=unknown_cost,
            budget=self._budget_decision_aggregate(scope_results),
            quota=[QuotaDecision(q[1], q[0], q[2]) for q in quota_status],
            capabilities=None,
        )
        try:
            verdict: PolicyVerdict = self.evaluator.evaluate(context)
        except Exception:
            # A policy/observer crash must roll back every reservation and
            # concurrent grant already made — never leave dangling budget or
            # quota state — then surface the ORIGINAL exception.
            self._rollback_authorization(reservations, quota_grants)
            self._emit("POLICY_EVALUATION_ERROR", request_id, detail="policy evaluator raised")
            raise
        if not verdict.allowed:
            self._rollback_authorization(reservations, quota_grants)
            self._emit(REQUEST_REJECTED, request_id,
                       reasons=list(verdict.reasons), provider=provider, model=model)
            return self._deny(request_id, provider, model, estimated_cost, unknown_cost,
                              quota_status, *[("policy", r) for r in verdict.reasons])

        self._approvals[request_id] = _Approval(
            request_id=request_id, provider=provider, model=model, advisory=advisory,
            estimated_usage=est, estimated_cost=estimated_cost, pricing=pricing,
            reservations=reservations, quota_grants=quota_grants, quota_keys=quota_keys,
        )
        self._emit(REQUEST_AUTHORIZED, request_id, provider=provider, model=model)
        self._track("governance.requests_authorized", 1)
        decision = GovernanceDecision(
            request_id=request_id, allowed=True,
            estimated_cost=estimated_cost.serialize() if estimated_cost else None,
            unknown_cost=unknown_cost,
            reserved=tuple(r.scope for r in reservations),
            quota_status=tuple(quota_status),
            policy_versions=verdict.policy_versions,
        )
        self._gauge("governance.budget_utilization", self._best_utilization())
        return decision

    # --- post-execution: reconciliation -----------------------------------

    def commit(
        self,
        request_id: str,
        *,
        raw_usage: Mapping[str, Any] | None = None,
        usage: UsageRecord | None = None,
        source: UsageSource | None = None,
        execution_status: str = "completed",
        attempt_id: str | None = None,
    ) -> UsageLedgerEntry:
        """Reconcile an execution attempt and commit usage to the ledger.

        * idempotent per ``(request_id, attempt_id)`` — a duplicate completion
          returns the existing ledger entry (no double cost);
        * budget reservations are settled ONCE per logical request; later retry
          attempts with usage are still recorded (per-attempt) in the ledger
          without double-settling budgets;
        * missing raw usage -> UNKNOWN basis (never zero).
        """
        with self._lock:
            approval = self._approvals.get(request_id)
            if approval is None:
                approval = self._post.get(request_id)
            if approval is None:
                raise GovernanceDeniedError(f"no authorization for request {request_id!r}")

            # Idempotency FIRST: a duplicate completion of the same attempt must
            # never re-touch budget/quota — the original entry is returned.
            if attempt_id is not None:
                existing_entry = self.ledger.get_by_attempt(request_id, attempt_id)
                if existing_entry is not None:
                    return existing_entry

            if usage is None:
                source_eff = source or UsageSource.REPORTED
                usage = normalize_usage(raw_usage or {}, source_eff) if raw_usage else unknown_usage()
            elif source is not None:
                usage = UsageRecord(
                    source=source,
                    input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                    cached_input_tokens=usage.cached_input_tokens,
                    reasoning_tokens=usage.reasoning_tokens,
                    audio_tokens=usage.audio_tokens, total_tokens=usage.total_tokens,
                    extra=usage.extra,
                )
            cost_result = self.calculator.calculate(usage, approval.pricing)
            actual_cost = cost_result.amount
            self._track("governance.requests_committed", 1)

            first_settle = request_id in self._approvals
            if first_settle:
                # Reconcile budget reservations conservatively: an UNKNOWN actual
                # cost settles the reservation at the ESTIMATE amount (never free).
                settle_cost = actual_cost if not cost_result.unknown_cost else approval.estimated_cost
                for r in approval.reservations:
                    try:
                        self.budget.reconcile(r, usage, settle_cost)
                    except BudgetError:
                        self._reconcile_failure(request_id, "budget", r.scope)
                if approval.reservations:
                    self._emit(BUDGET_RECONCILED, request_id,
                               scopes=[r.scope for r in approval.reservations])
                for key in approval.quota_keys:
                    self.quota.record_tokens(key, usage)
                for grant in approval.quota_grants:
                    self.quota.release_concurrent(grant)
                # Keep context for later retry attempts; mark settled.
                self._post[request_id] = approval
                self._approvals.pop(request_id, None)
            else:
                # A later retry attempt hit the provider: accumulate its
                # ACTUAL consumption (idempotent per attempt, no reservation).
                for r in approval.reservations:
                    self.budget.record(r.scope, usage,
                                       actual_cost if not cost_result.unknown_cost else approval.estimated_cost)

            entry = UsageLedgerEntry(
                event_id=new_event_id(),
                request_id=request_id,
                attempt_id=attempt_id,
                provider=approval.provider or "",
                model=approval.model or "",
                project_id=approval.advisory.project_id,
                session_id=approval.advisory.session_id,
                task_id=approval.advisory.task_id,
                tenant_id=approval.advisory.tenant_id,
                execution_status=execution_status,
                estimated_cost=approval.estimated_cost.serialize() if approval.estimated_cost else None,
                actual_cost=cost_result.amount.serialize() if cost_result.amount else None,
                currency=(cost_result.amount.currency if cost_result.amount
                          else (approval.estimated_cost.currency if approval.estimated_cost else "USD")),
                pricing_version=cost_result.pricing_version,
                usage=usage,
            )
            try:
                committed = self.ledger.commit(entry)
            except Exception as exc:  # noqa: BLE001 - never lose accounting silently
                self._reconcile_failure(request_id, "ledger", str(exc))
                raise
        self._emit(USAGE_RECORDED, request_id,
                   source=usage.source.value, status=execution_status,
                   actual_cost=entry.actual_cost)
        self._emit(COST_RECONCILED, request_id,
                   actual_cost=entry.actual_cost, unknown=cost_result.unknown_cost)
        self._track("governance.cost_reconciled", 1)
        return committed

    def release(self, request_id: str, *, reason: str = "") -> None:
        """Free all reservations/grants for an aborted/cancelled request."""
        self._post.pop(request_id, None)
        approval = self._approvals.pop(request_id, None)
        if approval is None:
            return
        for r in approval.reservations:
            self.budget.release(r)
        for g in approval.quota_grants:
            self.quota.release_concurrent(g)
        self._emit(BUDGET_RELEASED, request_id, reason=reason)

    def expire_stale(self, max_age: float | None = None) -> int:
        """Release abandoned reservations and prune stale approval state (bounded).

        Bounds memory by retiring ``_approvals``/``_post`` older than the TTL and
        freeing their budget reservations + quota grants; terminal cleanup keeps
        accounting intact (idempotent by design, audit history untouched).
        """
        ttl = max_age if max_age is not None else getattr(self, "_approval_ttl", 300.0)
        now = time.monotonic()
        expired = 0
        with self._lock:
            stale = [
                rid for rid, app in self._approvals.items()
                if now - app.created_at > ttl
            ]
            for rid in stale:
                app = self._approvals.pop(rid, None)
                if app is not None:
                    self._rollback_authorization(app.reservations, app.quota_grants)
                    expired += 1
            for rid in list(self._post):
                app = self._post[rid]
                if now - app.created_at > ttl:
                    self._post.pop(rid, None)  # settled; nothing left to release
        count = self.budget.expire_stale(max_age)
        expired += count
        self._track("governance.reservations_expired", expired)
        if expired:
            self._emit("RESERVATION_EXPIRED", "governance", count=expired)
        return expired

    # --- helpers -----------------------------------------------------------

    def _quota_keys(self, provider: str, model: str, advisory: Advisory) -> list[str]:
        keys = ["global"]
        if provider:
            keys.append(f"provider:{provider}")
        if model:
            keys.append(f"model:{model}")
        if advisory.project_id:
            keys.append(f"project:{advisory.project_id}")
        return keys

    def _budget_scopes(self, advisory: Advisory) -> list[str]:
        scopes = ["global"]
        if advisory.project_id:
            scopes.append(scope_key("project", advisory.project_id))
        if advisory.session_id:
            scopes.append(scope_key("session", advisory.session_id))
        if advisory.task_id:
            scopes.append(scope_key("task", advisory.task_id))
        return [s for s in scopes if self.budget.has_limit(s)]

    def _rollback_authorization(self, reservations: Sequence[Reservation], quota_grants: Sequence[str]) -> None:
        """Best-effort release of budget reservations + concurrent quota grants.

        Never raises: a rollback failure is recorded as an accounting signal
        rather than letting it mask the primary outcome/exception.
        """
        for r in reservations:
            try:
                self.budget.release(r)
            except Exception:  # noqa: BLE001
                self._track("governance.rollback_failures", 1)
        for g in quota_grants:
            try:
                self.quota.release_concurrent(g)
            except Exception:  # noqa: BLE001
                self._track("governance.rollback_failures", 1)

    def _deny(self, request_id, provider, model, est_cost, unknown_cost,
              quota_status, *reasons) -> GovernanceDecision:
        self._track("governance.requests_rejected", 1)
        combined = tuple(r for _, r in reasons)
        decision = GovernanceDecision(
            request_id=request_id, allowed=False, reasons=combined,
            estimated_cost=est_cost.serialize() if est_cost else None,
            unknown_cost=unknown_cost,
            quota_status=tuple(quota_status),
            policy_versions=self.evaluator.versions,
        )
        return decision

    def _budget_decision_aggregate(self, decisions: list[BudgetDecision]) -> BudgetDecision | None:
        for d in reversed(decisions):
            if not d.allowed:
                return d
        return decisions[0] if decisions else None

    def _best_utilization(self) -> float:
        try:
            snap = self.budget.snapshot("global")
            value = snap.get("utilization", 0.0)
            return float(value) if isinstance(value, (int, float)) else 0.0
        except Exception:  # noqa: BLE001
            return 0.0

    def _reconcile_failure(self, request_id: str, stage: str, detail: str) -> None:
        self._track("governance.reconcile_failures", 1)
        self._emit(ACCOUNTING_FAILURE, request_id, stage=stage, detail=detail[:200])

    # --- execution helpers (sync + async) ---------------------------------

    def execute(self, ctx, fn: Callable[[], Any]) -> tuple[Any, GovernanceDecision, UsageLedgerEntry | None]:
        """authorize -> run *fn* (the provider call) -> reconcile.

        Raises :class:`GovernanceDeniedError` when authorization fails (no call
        to *fn* happens). On any exception from *fn* reservations are released
        and the error propagates.
        """
        decision = self.authorize(**ctx) if isinstance(ctx, dict) else ctx
        if not decision.allowed:
            raise GovernanceDeniedError("; ".join(decision.reasons))
        try:
            result = fn()
        except Exception:
            self.release(decision.request_id, reason="execution failed")
            raise
        entry = self.commit(decision.request_id, usage=self._usage_from_result(result))
        return result, decision, entry

    @staticmethod
    def _usage_from_result(result: Any) -> UsageRecord | None:
        """Extract a REPORTED usage record from an execution result, if present.

        If the result carries ``.usage`` (e.g. an LLMResponse), it is
        normalized and reconciled as ACTUAL usage; otherwise ``None`` makes the
        commit record UNKNOWN usage (never invented). The caller may still pass
        ``usage=`` to ``commit`` explicitly without double-counting (idempotent
        per attempt).
        """
        usage = getattr(result, "usage", None)
        if isinstance(usage, dict) and usage:
            try:
                return normalize_usage(usage, UsageSource.REPORTED)
            except UsageValidationError:
                return None
        return None

    async def execute_async(self, ctx, fn: Callable[[], Any]) -> tuple[Any, GovernanceDecision, UsageLedgerEntry | None]:
        """Async twin: offloads the sync accounting I/O off the event loop."""
        return await asyncio.to_thread(self.execute, ctx, fn)