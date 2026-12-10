# Intelligent Model Routing Engine (PR #185) — Overview & Readers

A deterministic, explainable provider/model selection engine that composes the
Provider Infrastructure (PR #184) and the Reliability Layer (PR #183), fully
independent of the Agent Engine. Selection is a pure pipeline; execution is
delegated to a conversation client (optionally wrapped in `ResilientLLMClient`),
so the router never re-implements retry / circuit / concurrency / timeout.

## Routing pipeline

```
LLM request -> RequestAnalyzer -> requirements
            -> CandidateDiscovery (registry+catalog+health) -> qualified + rejected
            -> CapabilityMatching (MATCH/PARTIAL/NO_MATCH/UNKNOWN) -> hard filter
            -> CandidateScoring (breakdown; missing data excluded)
            -> RoutingPolicy (capability/cost/latency/reliability/balanced/explicit)
            -> RoutingDecision (structured, explainable)
            -> Execution (ResilientLLMClient -> provider adapter)  [delegated]
```

Separation is explicit: analysis, discovery, matching/filtering, scoring,
policy, selection and execution are distinct stages in distinct modules — no
monolithic router class.

## Modules & Readers

### `routing/requirements.py` — request requirement analysis
- **Public**: `RouterRequest`, `RequestAnalyzer`, `RouterRequestError`.
- **Semantics**: required vs preferred capabilities; input/output modalities;
  min context window; max output tokens; latency/cost/reliability preference;
  explicit provider/model constraints; free-form `hints`.
- Explicit configuration ALWAYS wins over any heuristic; missing metadata is a
  safe default (no bumpy keyword sniffing, no LLM in the hot path).

### `routing/matching.py` — capability matching
- **Public**: `CapabilityMatchStatus` (MATCH / PARTIAL_MATCH / NO_MATCH /
  UNKNOWN), `CapabilityMatch`, `match_matrix`, `required_met`,
  `capability_coverage`, `resolve_capability`.
- **Rules**: UNKNOWN is never MATCH; required must MATCH or the candidate is
  excluded; a capability the model didn't declare is never inferred.

### `routing/candidates.py` — candidate discovery + hard filtering
- **Public**: `ModelCandidate`, `CandidateHealth`, `RejectedCandidate`,
  `discover`, `CircuitStateFn`.
- **Guarantees**: only catalog-owned models of registered providers are
  candidates; required-capability match, context-window and max-output
  sufficiency, availability (retired/deprecated) and circuit-OPEN filtering all
  happen BEFORE scoring; every rejection is recorded with a reason. Unknown
  context/output sizes are rejected when the request demands them, never assumed.

### `routing/scoring.py` — explainable candidate scoring
- **Public**: `ScoreBreakdown`, `score_candidates`, `estimate_request_cost`,
  `latency_ms_of`, `reliability_of`, `selection_order`.
- **Honesty rules**: missing cost is not free, missing latency is not fastest,
  missing reliability is not perfect — absent dimensions are excluded from the
  weighted total (per candidate and per set). Cost/latency/reliability are
  normalised across the survivor set. Tie-breaking is deterministic
  (total desc, then provider, then model).

### `routing/policy.py` — routing policies
- **Public**: `RoutingPolicy`, `Selection`, `NoSuitableModelError`,
  `BalancedPolicy`, `CapabilityFirstPolicy`, `LowestCostPolicy`,
  `LowestLatencyPolicy`, `ReliabilityFirstPolicy`, `ExplicitModelPolicy`,
  `BUILTIN_POLICIES`.
- **Semantics**: policies operate only on the already-qualified set, so a high
  score can never override a missing required capability. `ExplicitModelPolicy`
  honours an explicit target and fails with NO hidden fallback if it was
  rejected. No ML ranking in this PR.
- **Custom policy development**: subclass `RoutingPolicy`, implement `select`,
  then pass it to `IntelligentRouter(policy=...)` or register it via a custom
  registry — the engine is policy-agnostic.

### `routing/router.py` — orchestrator + decision + execution
- **Public**: `IntelligentRouter`, `RoutingDecision`, `policy_by_name`,
  `ClientFactory`.
- **Flow**: `route(request)` -> decision with request id, policy, selected
  provider/model, candidate count, rejected+reasons, per-candidate scores,
  selection reason, routing duration. `build_client(decision, client_factory, wrap_resilient=True)`
  returns the conversation client for the selected target, wrapped in
  `ResilientLLMClient` for recovery (router does no execution itself).

## Cost-aware routing
`estimate_request_cost` uses `ModelInfo.pricing` (`input_price`/`output_price`
per 1k tokens; optional `cached`/`source`/`revision`). Unknown pricing -> cost
dimension excluded (never zero). It is an ESTIMATE for routing only — no
billing / budget enforcement (out of scope).

## Reliability signals
`CandidateHealth` carries a `HealthSnapshot` (success/failure/timeout/rate-
limit counts, latency, last-success) and the circuit state. Only real data is
used; a snapshot below `MIN_RELIABILITY_SAMPLES` (3) is treated as unknown
rather than a confidence-free number. Stale/expired history is not used to
route indefinitely (a snapshot older than the health window is dropped by the
tracker). No distributed metrics in this PR.

## Execution integration
The Agent Engine keeps calling a plain `LLMClient`. The router produces a
decision + (via `build_client`) that client. Tool-call and streaming semantics
and usage metadata are preserved by the underlying conversation client; retry /
circuit / concurrency / timeout remain the Reliability layer's job.

## Example (multi-provider, multi-policy, fake backend)
```python
from kinetic_sdk.llm.provider import default_registry, ModelCatalog, ModelInfo
from kinetic_sdk.llm.routing import IntelligentRouter, policy_by_name, RequestAnalyzer

reg = default_registry()
cat = ModelCatalog()
cat.add(ModelInfo(provider_id="openai_compatible", model="gpt-4o-mini", context_window=128000,
                  supports_tool_calling=True, supports_streaming=True,
                  pricing={"input_price": 0.15, "output_price": 0.6}))
cat.add(ModelInfo(provider_id="openai_compatible", model="gpt-4o", context_window=128000,
                  supports_vision=True, supports_tool_calling=True,
                  pricing={"input_price": 5.0, "output_price": 15.0}))

router = IntelligentRouter(reg, cat, policy=policy_by_name("lowest_cost"))
decision = router.route(RequestAnalyzer.from_spec({"tool_calling": True, "streaming": True}))
# decision.selected_provider/model, candidate_count, rejected, scores, reason
```

## Hardening (PR #188)
- `latency/cost/reliability` preferences are now OPERATIONAL via
  `preference_weights` (a "low" latency preference boosts the latency
  dimension); required input/output modalities are HARD-filters (UNKNOWN fails
  closed); `tool_calling=False` etc. are now EXPLICITLY FORBIDDEN (filtered
  out, never rewarded); `"medium"` preference is accepted by validation.

## Known limitations
- Not ML ranking; heuristic capability fallback for unknown models (see PR #182
  `model_capabilities`); no per-tenant policy; no distributed metrics; no cost
  governance (signals only); catalog must be operator-populated. Out of scope:
  budgets, billing, distributed routing, quality-based online learning,
  dashboards.