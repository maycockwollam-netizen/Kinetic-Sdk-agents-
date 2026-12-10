# LLM Engine — Audit & Module Reader (Foundation, PR #1)

Status: **FOUNDATION** — contract consolidation only. The full enterprise
roadmap (cost/time budgeting at the root, OTel export, provider-native
adapters beyond LiteLLM, dynamic streaming tool-args) is documented in
"Remaining roadmap" and is deliberately NOT part of this PR.

---

## 1. Executive summary

The LLM Engine was already a provider-neutral, sync/async pair over a thin,
optional `litellm` adapter. Two genuine foundational gaps existed: **(E)** no
unified error taxonomy, and **(F)** no provider/model capability contract.
This PR closes both with new modules (`kinetic_sdk/llm/errors.py`,
`kinetic_sdk/llm/capabilities.py`) that integrate with (rather than replace)
the existing retry classifier, plus this audit/Reader doc and a test surface
for optional-dependency resilience.

No public `LLMClient`/`AsyncLLMClient` signature changed. `litellm` stays an
optional, lazily-imported dependency.

## 2. Architecture before / after

| Concern | Before | After |
|---|---|---|
| Client interface | `LLMClient.chat` (abc) + `chat_stream`/`count_tokens` optional | unchanged |
| Async twin | `AsyncLLMClient`, `AsyncLiteLLMClient`, `SyncToAsyncLLMClient` | unchanged |
| Contract types | `Message`, `ToolCall`, `LLMResponse`, `StreamEvent` | unchanged (+ Reader) |
| Retry classifier | `classify_llm_error` → coarse category + `_is_retryable` | unchanged; now recognises wrapped `LLMError` via `.category` |
| Error taxonomy | raw provider exceptions only | **new** `llm/errors.py` hierarchy + `to_llm_error`/`is_retryable_error` |
| Capabilities | none | **new** `llm/capabilities.py` (`LLMModelCapabilities`, `CapabilityRegistry`, `LLMProviderMetadata`) |
| LiteLLM | optional + lazy | unchanged (verified by test) |

## 3. Module readers

### 3.1 `llm/models.py` — provider-neutral data models + coarse classifier
- **Responsibility**: the wire-format message shape (`Message`, Anthropic
  blocks), `ToolCall`, `LLMResponse` (content + tool_calls + stop_reason +
  usage + `raw`), `StreamEvent`, and the coarse provider-error classifier.
- **Public**: `Message`, `Role`, `ToolCall`, `LLMResponse` (+`reasoning_text`),
  `StreamEvent`, `LLMErrorCategory`, `classify_llm_error`.
- **Flow**: `classify_llm_error` groups a raw provider exception into
  `transient | context_overflow | auth | quota | content_policy | invalid |
  unknown` using HTTP status then message/class-name heuristics; it first
  honours an authoritative `category` carried by a wrapped `llm.errors.LLMError`.
- **Errors**: never raises; always returns a category.
- **Extension**: new provider connectors reuse `ToolCall`/`LLMResponse`; do not
  add provider-specific fields here (use `LLMResponse.raw`).

### 3.2 `llm/client.py` — sync client interface + LiteLLM implementation
- **Responsibility**: the `LLMClient` ABC and `LiteLLMClient`, which
  translates the Anthropic conversation shape <-> OpenAI wire format, drives
  `litellm.completion`, parses responses, streams, attaches best-effort cost.
- **Public**: `LLMClient`, `LiteLLMClient`, `AsyncLLMClient`.
- **Flow (chat)**: `chat` → `_build_request` (translate messages/tools, reveal
  secret only here) → `_completion_with_retry` (backoff + model fallback) →
  `_parse_response` → `_attach_cost`.
- **Flow (stream)**: `chat_stream` builds request with `stream=True`, retries
  only stream CREATION, yields `text` deltas, accumulates tool-call fragments
  per index, emits a single `done` with the aggregated `LLMResponse`.
- **Retry**: transient (408/409/429/5xx/timeout/connection) retried with
  bounded exponential backoff + jitter; auth/quota/unknown advance through
  `fallback_models`; fatal 4xx raise immediately. Mid-stream errors propagate
  (no replay — a partial stream is not transparently re-sent).
- **Errors**: raises raw provider exceptions (backward compatible);
  applications wrap with `llm.errors.to_llm_error` at boundaries.
- **Secrets**: `api_key` held as `SecretValue`, revealed only in
  `_build_request`.
- **Limitations**: tool calls surface in the final `done` event (no dynamic
  streaming of partial arguments); provider metadata preserved on
  `LLMResponse.raw`.

### 3.3 `llm/async_client.py` — async twin + sync->async bridge
- **Responsibility**: `AsyncLiteLLMClient` (via `litellm.acompletion`) and
  `SyncToAsyncLLMClient` (thread-bridge over any sync `LLMClient`).
- **Parity**: async reuses the sync static translation/parsing methods, so the
  contract cannot drift. Retry/timeout/stream-fragment semantics mirror sync.
- **`SyncToAsyncLLMClient.chat`** dispatches via `asyncio.to_thread` so a
  blocking provider call never stalls the event loop.
- **`SyncToAsyncLLMClient.chat_stream`** collects the sync iterator in a thread
  and replays the buffered events — **incremental delivery is intentionally
  lost** (a sync iterator has no awaitable chunk boundary); the event sequence
  is preserved so an async streaming run still ends correctly. Not an async
  performance shim; documented limitation.
- **Limitation**: a thread-bridged sync tool cannot be force-cancelled.

### 3.4 `llm/retry_policy.py` — declarative retry policy
- **Responsibility**: layered backoff + tool-idempotency guard.
- **Public**: `RetryBackoff`, `RetryDecision`, `is_transient`,
  `should_retry_tool`, `max_retries_for_tool`.
- **Flow**: `should_retry_tool` refuses auto-retry on max-exhausted budgets,
  non-transient errors, and non-idempotent tools (a write that already ran
  must not be re-executed).

### 3.5 `llm/usage.py` — usage/cost accounting
- **Responsibility**: `UsageSnapshot` (point-in-time, serialisable) and
  `UsageAccumulator` (thread-safe running total).
- **Guarantees**: confirms sums only `input_tokens`/`output_tokens`/`cost_usd`;
  guards against bool/non-finite/negative cost (a NaN would poison JSON);
  provider-specific cache-token keys are skipped, not rejected.

### 3.6 `llm/registry.py` — profiles + fallback routing
- **Responsibility**: serialisable `LLMProfile` (never holds an api key — only
  a `secret_key` name), `ProfileStore` (atomic JSON), `LLMRegistry` (name →
  profile, client factory), `FallbackLLMClient` (transient-failure chain).
- **Flow**: `FallbackLLMClient.chat` walks the profile+fallback graph; a
  non-retryable error re-raises immediately; only transient errors advance the
  chain.

### 3.7 `llm/errors.py` — unified error taxonomy (NEW)
- **Responsibility**: a retry-aware hierarchy and the wrap boundary.
- **Public**: `LLMError` (base, carries `provider`/`status_code`/`category`/
  `retryable`), permanent cluster (`AuthenticationError`, `LLMPermissionError`,
  `InvalidRequestError`, `ModelNotFoundError`, `UnsupportedCapabilityError`,
  `ContentPolicyError`, `ContextWindowExceededError`, `ResponseParsingError`,
  `StreamInterruptedError`), transient cluster (`RateLimitError`,
  `QuotaExceededError`, `ProviderUnavailableError`, `LLMConnectionError`,
  `LLMTimeoutError`), plus `to_llm_error` and `is_retryable_error`.
- **Guarantees**: preserves `__cause__` + original `status_code`/provider;
  secret-redacts the message; maps a raw error to the closest subclass using
  the coarse category (authoritative) then status/message markers; permanent
  auth/invalid-request never auto-retried.
- **Integration**: `models.classify_llm_error` honours the wrapped `category`,
  so the existing retry/fallback logic works through the wrapper unchanged.

### 3.8 `llm/capabilities.py` — provider/model capability contract (NEW)
- **Responsibility**: capability value object + registry override.
- **Public**: `LLMModelCapabilities` (immutable flags/sizes),
  `LLMProviderMetadata`, `CapabilityRegistry`, `model_capabilities`,
  `provider_of_model`.
- **Design**: conservative family-based heuristic (NO full per-model table —
  that is application data); `CapabilityRegistry` lets an app correct a guess
  in one place via exact-key or regex overrides. Distinguishes runtime
  (heuristic) vs overridden (authoritative) capability.
- **Limitation**: heuristic values are best-effort; production fleets must pin
  real values in `CapabilityRegistry`.

## 4. Confirmed findings

### Confirmed (by code reading — not defects)
- LiteLLM is optional + lazily imported; the SDK imports without it.
- `litellm`-specific types never leak into `LLMResponse`/`ToolCall`/
  `StreamEvent` (they are plain dataclasses; `raw` holds the opaque object).
- Provider metadata is retained on `LLMResponse.raw`.
- No import-time circular dependency among `llm.models/client/async_client`
  (LLM package SCC count is 0 in the architecture baseline).

### Confirmed weaknesses addressed by this PR
- No unified error taxonomy → `llm/errors.py`.
- No provider/model capability statement → `llm/capabilities.py`.
- `classify_llm_error` keys connection/timeout on the class name when no HTTP
  status is present, so message-only signals land in `unknown` →
  `to_llm_error` adds a message-body fallback for those.

### Documented limitations (not bugs; by design)
- `SyncToAsyncLLMClient.chat_stream` buffers + replays (no incremental
  delivery).
- Tool calls arrive only in the final `done` stream event.
- Mid-stream provider errors propagate as exceptions; consumers distinguish
  pre-stream vs mid-stream via the stream type/`StreamInterruptedError`.

## 5. Backward-compatibility report
- No `LLMClient`/`AsyncLLMClient`/`LiteLLMClient` signature changes.
- `classify_llm_error`/`_is_retryable`/`StreamEvent`/`LLMResponse` unchanged
  for existing inputs (the new `.category` branch only fires on wrapped
  errors that previously had no `category` attribute).
- `llm/__init__.__all__` only added names (a superset — no removals).

## 6. Test results
- New: `tests/test_llm_errors.py` (taxonomy mapping, cause/status/provider
  preservation, retryable flags, classifier integration, secret redaction),
  `tests/test_llm_capabilities.py` (family heuristic, registry overrides,
  provider metadata), `tests/test_llm_optional_deps.py` (imports + clear
  ImportError when `litellm` is absent).
- Full unit suite: **1875 passed** (24 new), 1 pre-existing failure
  (`test_execution_trace.py::test_slash_trace_after_run`, requires the
  optional `textual` TUI dep, unrelated).
- ruff + mypy clean on `kinetic_sdk/llm`.

## 7. Reliability & resilience layer (PR #183)
`kinetic_sdk/llm/resilience.py` adds an opt-in orchestration wrapper
(`ResilientLLMClient` / `AsyncResilientLLMClient`) with retry (backoff+jitter+
Retry-After+budget), timeout/deadline, circuit breaker (per provider+model),
bounded concurrency, capability-checked fallback and provider health tracking
— all reusing the PR #182 taxonomy/capabilities. See `docs/llm_resilience.md`
for the full Reader. It does NOT change the base `LiteLLMClient`/agent loop;
backward compatible.

## 8. Provider Infrastructure (PR #184)
`kinetic_sdk/llm/provider/` adds a provider-independent layer above the
conversation contract: adapter contract + lifecycle (`ProviderAdapter`,
`Provider`, `ProviderLifecycle`), `ProviderRegistry`, `ModelCatalog`, a
native OpenAI-compatible adapter (`OpenAICompatibleAdapter`, no SDK/litellm,
injectable transport), a LiteLLM adapter (upgrade of the existing client), and
a shared conformance battery (`ProviderConformanceSuite`). Agent & Reliability
layers are untouched — providers expose plain `LLMClient`. Full Reader +
guides in `docs/llm_provider_infrastructure.md`.

## 9. Intelligent Model Routing (PR #185)
`kinetic_sdk/llm/routing/` adds a deterministic, explainable provider/model
selection engine (requirements -> discovery -> capability match/filter ->
scoring -> policy -> decision), composing the #184 registry/catalog and #183
health/circuit signals. Execution is delegated via `IntelligentRouter.build_client`
(optionally wrapped in `ResilientLLMClient`), so the router never re-implements
retry/circuit/timeout and the Agent Engine is untouched. Policies:
Balanced / CapabilityFirst / LowestCost / LowestLatency / ReliabilityFirst /
ExplicitModel (custom policies by subclassing `RoutingPolicy`). Reader +
example: `docs/llm_routing.md`.

## 10. Governance & Cost Management (PR #186)
`kinetic_sdk/llm/governance/` adds pre-execution authorization + post-execution
reconciliation: Decimal (fixed-point) cost, normalized usage records
(REPORTED/ESTIMATED/PARTIAL/UNKNOWN), an idempotent immutable usage ledger,
atomic budget reservations (hard/soft, windows, scopes), windowed quota,
deterministic policy evaluation (allowlists, cost limit, budget/quota/capability
enforcement, custom), audit events + metrics observer. `GovernanceEngine`
composes it all; it never touches the Agent/Router/Reliability layers and never
calls a provider before authorization. Reader + examples:
`docs/llm_governance.md`.

## 11. Observability & Evaluation (PR #187)
`kinetic_sdk/llm/observability/` + `kinetic_sdk/llm/evaluation/` complete the
engine: contextvars-based context propagation, structured events, tracing spans
(sampling, bounded), metrics (counters/gauges/histograms w/ reservoir
percentiles), non-blocking exporters (InMemory/JSONL/Custom), error diagnostics
(PR #182 taxonomy); and offline evaluation (datasets, built-in deterministic
evaluators, sync/async runner, scoring, reports, baselines, regression
detection that never changes routing). Readers:
`docs/llm_observability.md`, `docs/llm_evaluation.md`; runnable example
`examples/observability_evaluation.py`.

## 12. Remaining enterprise roadmap (NOT this PR)
- Root-run cost/token/time budgets (the subagent `SpawnBudget` and `RunBudget`
  already exist; extending to the LLM layer).
- OTel/metrics export; external tracing.
- Provider-native adapters beyond LiteLLM (the `LLMClient` ABC is the seam).
- Dynamic streaming of partial tool arguments.
- Authoritative, app-owned capability data via `CapabilityRegistry`.
- Distributed health store (the `ProviderHealthTracker` interface is the seam).
- Force-killing in-flight SYNC calls (platform limitation; async can cancel).