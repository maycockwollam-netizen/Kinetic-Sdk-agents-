# Enterprise LLM Governance & Cost Management Engine (PR #186) — Overview & Readers

An independent engine that authorizes LLM requests BEFORE a provider call and
reconciles ACTUAL usage/cost AFTER, with budget & quota enforcement, an
idempotent immutable usage ledger, Decimal (fixed-point) monetary accounting,
structured audit events and a metrics observer. It composes PR #182-#185 and
never re-implements Agent / Router / Reliability.

## Pipeline
```
request -> GovernanceEngine.authorize (identity -> policy ->> budget reserve ->
          quota -> cost estimate) -> RESILIENT LLM CLIENT -> provider
         -> GovernanceEngine.commit (usage extract -> normalize -> Decimal cost
          -> budget reconcile -> ledger commit (idempotent) -> quota -> events)
```
Pre-execution and post-execution are cleanly separated; a rejected authorize
means NO provider call.

## Readers (by module)
- **`money.py`** — `Money` (Decimal + currency). Never float; same-currency
  arithmetic enforced; explicit rounding (6 dp half-up).
- **`usage.py`** — `UsageRecord` + `UsageSource` (REPORTED/ESTIMATED/PARTIAL/
  UNKNOWN). `normalize_usage` validates non-negative ints; absent field =
  `None` (unknown, never 0); `total = reported`` else input+output; cached is
  not double-added. `unknown_usage()` for a provider that returned nothing.
- **`cost.py`** — `PricingInfo` (per-1k Decimal, optional cached/reasoning,
  currency, source/revision) + `CostCalculator.calculate` -> `CostResult`.
  Missing pricing or missing tokens -> `unknown_cost` (never free); ESTIMATED
  basis is never `is_actual`. `estimate_request_cost` (PR #185 router) is a
  separate estimate used for routing only.
- **`ledger.py`** — immutable, append-only, idempotent per
  `(request_id, attempt_id)`; corrections are new entries (`correction_of`);
  `InMemoryUsageLedger` and `JsonFileUsageLedger` (atomic tmp+rename, schema
  version, fail-closed on corrupt/mismatched schema). Never stores prompt/secrets.
- **`budget.py`** — `BudgetLimit` per scope (global/project/session/task) with
  currency, hard/soft cost, token + request caps, windows (total/daily/weekly/
  monthly/custom), warning threshold. `BudgetManager` does ATOMIC reservation
  (reserved counts toward the hard limit, so concurrent requests cannot race
  past it), release, reconcile, `record` (for later retry attempts), stale
  reservation expiry. Distinct quantities: RESERVED / ESTIMATED / ACTUAL /
  CONSUMED.
- **`quota.py`** — `QuotaLimit` per key (global/provider/model/project) with
  requests per minute/hour/day, tokens per window, max concurrent. Deterministic,
  windowed, concurrency-safe; a logical request counts once (retries don't
  double-count); rejection carries a specific reason.
- **`policy.py`** — `GovernanceContext` (trusted advisory + estimated cost/
  usage + budget/quota results + capabilities), `GovernancePolicy` ABC,
  `PolicyEvaluator`. Built-ins: ProviderAllowlist / ModelAllowlist /
  CostLimit (unknown cost fail-closed by default) / BudgetEnforcement /
  QuotaEnforcement / CapabilityGovernance (UNKNOWN fails closed) /
  Custom (wrap a callable). Hard-deny dominates; policy versions recorded.
- **`events.py`** — `GovernanceEvent` kinds (REQUEST_AUTHORIZED, REQUEST_REJECTED,
  BUDGET_RESERVED/RELEASED/RECONCILED, QUOTA_EXCEEDED, USAGE_RECORDED,
  COST_ESTIMATED/RECONCILED, POLICY_VIOLATION, ACCOUNTING_FAILURE) + sinks
  (in-memory / callback) and `GovernanceObserver` (metrics gauge/counter) as
  the PR #187 seam — no Prometheus/OTel in this PR.
- **`engine.py`** — `GovernanceEngine.authorize` (policy + atomic budget
  reservations rolled back on rejection + quota + cost estimate -> decision)
  and `commit` (normalize -> Decimal cost -> budget reconcile (once) + `record`
  for retry attempts -> idempotent ledger -> quota tokens -> events). `release`
  frees on cancellation; `expire_stale` frees abandoned reservations;
  `execute`/`execute_async` wrap authorize->call->commit and raise
  `GovernanceDeniedError` (with NO provider call) when denied.

## Guarantees
1. ESTIMATED is never reported as ACTUAL.
2. Missing usage/pricing is UNKNOWN, never zero/free.
3. Retries: budgets settle once per logical request; each real provider hit is
   recorded per-attempt in the ledger and accumulated, idempotency prevents
   double-count of a single attempt.
4. Concurrent requests cannot bypass a HARD budget (atomic reservation).
5. Tenant attribution uses ONLY caller-provided trusted advisory; no guessing.
6. No provider call before authorization when enforcement is on.
7. Streaming: interrupted/missing usage commits with PARTIAL/UNKNOWN basis;
   cancellation releases reservations; nothing is silently dropped.
8. Accounting failures surface as `ACCOUNTING_FAILURE` events + observer, never
   silently lost.

## Cost attribution
`UsageLedgerEntry` carries project/session/task/tenant from the advisory. Use
`ledger.entries()` + filters to aggregate by scope. Multi-tenant isolation is
app-level; the engine only attributes from trusted advisory (no forged tenant).

## Security & data integrity
- Money is Decimal; negative/overflow usage rejected at normalize.
- Budget/quota/ledger operations are under locks (atomic).
- Ledger is append-only + corrections (immutable history) — NO tamper-proof
  cryptography is claimed.
- No prompts/secrets ever enter ledger/events; diagnostics redacted.
- Unknown pricing -> `unknown_cost`, never a manipulated zero.

## Failure semantics
- Denied authorize -> `GovernanceDecision(allowed=False)` (+ reasons); 
  `execute` raises `GovernanceDeniedError` without calling the provider.
- Commit on an unknown request_id raises (loud, no silent drop).
- Ledger/JSON corrupt -> `LedgerError` (no silent fresh start).
- Event sink failure -> observer counter bump; accounting data retained.
- Reservation leak -> `expire_stale(reservation_ttl)`.

## Custom governance policy
```python
from kinetic_sdk.llm.governance import CustomGovernancePolicy, PolicyEvaluator, GovernanceEngine
envs = PolicyEvaluator([CustomGovernancePolicy(lambda ctx: None if ctx.model != "forbidden" else "model forbidden",
                                               rule="regional_block")])
```

## Examples (fake/safe config)
1. Basic usage tracking: use `UsageAccumulator` (PR #182) or
   `engine.commit(request_id, raw_usage=response.usage)`.
2. Cost-aware request: `pricing_resolver(provider, model) -> PricingInfo`; the
   engine estimates pre-auth and records actual post.
3. Project budget: `BudgetLimit(scope=scope_key("project", "p1"), hard_cost=Money("5"))`.
4. Hard enforcement: `evaluator=PolicyEvaluator([...BudgetEnforcementPolicy()])`;
   `engine.execute(ctx, provider_fn)` raises `GovernanceDeniedError` over budget.
5. Quota enforcement: `QuotaLimit(key="model:gpt", requests_per_minute=10)`.
6. Custom policy: see above.
7. Reconciliation: `engine.commit(request_id, usage=..., execution_status=...)`.

## Hardening (PR #188)
- `PricingInfo.from_model_info` accepts float prices (PR #184 stores floats);
  they are cleaned via `str()` before `Decimal` (no binary-float noise).
- `BudgetManager.set_limit(replace=True)` updates the authoritative RUNTIME
  limit (existing reservations/consumption kept and enforced against the new
  limit; never silently deleted).
- Request-quota is reserved atomically (`reserved_requests` counted across
  reserve/release/reconcile/expire) — `max_requests` cannot be exceeded by
  concurrent/sequential uncommitted reservations.
- A policy-evaluator exception rolls back every budget reservation + concurrent
  grant before re-raising (no dangling state, original exception preserved).
- `execute()` reconciles the result's `usage` (LLMResponse) as ACTUAL; when the
  result carries none, usage stays UNKNOWN (never invented).
- `commit` idempotency is checked BEFORE any budget/quota accounting
  (`ledger.get_by_attempt`), so concurrent duplicate completion cannot
  double-record; `expire_stale` prunes the approval lifecycle (bounded memory).

## Not implemented (out of scope / explicit)
SQLite storage (in-memory/JSON enough for now), distributed ledger/rate-limiter/
budget coordination, payment/invoicing/billing portal, currency exchange,
Prometheus/OpenTelemetry exporters, tenant authentication, ML cost prediction.