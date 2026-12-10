# Reader — `kinetic_sdk/llm/resilience.py` (PR #183)

Responsibility, Public API, execution flow, configuration, thread/async safety,
error handling, resource lifecycle, extension points and limitations for the
Enterprise Reliability & Resilience layer.

## Responsibility
A provider-neutral orchestration layer that wraps ANY `LLMClient` /
`AsyncLLMClient` and adds, in ONE integrated execution path: **retry**
(exponential backoff + jitter, max attempts, retry budget, Retry-After),
**timeout/deadline** (per-attempt request timeout + overall deadline),
**circuit breaker** (per provider+model, 3 states), **bounded concurrency**
(per provider, bounded queue + timeout), **capability-checked fallback**
(no loops, no self-fallback), **provider health tracking**, and **structured
per-attempt metadata**.

It composes the PR #182 contracts (`errors.LLMError` / `is_retryable_error` /
`to_llm_error`, `retry_policy.RetryBackoff`, `capabilities`) rather than
duplicating them, and keeps `litellm` out of the imports entirely.

## Public API
- **Policies** (all `frozen` dataclasses, validated): `ReliabilityPolicy`
  (defaults), `RetryPolicy`, `TimeoutPolicy`, `CircuitPolicy`,
  `ConcurrencyPolicy`, `FallbackPolicy`.
- **Control exceptions** (subclass `LLMError`): `CircuitOpenError` (retryable),
  `ConcurrencyLimitError` (retryable), `DeadlineExceededError`,
  `RetryBudgetExhaustedError`.
- **Primitives**: `CircuitBreaker`, `CircuitState`, `ProviderHealthTracker`,
  `ProviderKey`, `HealthSnapshot`, `ConcurrencyLimiter` (sync),
  `AsyncConcurrencyLimiter` (async).
- **Endpoints / observability**: `Endpoint` (client + identity + capabilities),
  `AttemptInfo`, `AttemptObserver` (callback for OTel-ready export).
- **Wrappers**: `ResilientLLMClient(LLMClient)`,
  `AsyncResilientLLMClient(AsyncLLMClient)`.

All symbols are re-exported from `kinetic_sdk.llm`.

## Execution flow (per `chat`/`chat_stream` logical request)
1. **Circuit gate** — if the provider+model circuit is OPEN, refuse fast
   (`CircuitOpenError`) without touching the provider.
2. **Admission** — acquire one concurrency permit (queue-limited + timed);
   refusal -> `ConcurrencyLimitError`. One permit spans the whole logical
   request (all retries/fallbacks).
3. **Endpoint loop** — [primary, *fallbacks] (deduped by provider+model):
   - skip endpoints lacking a requested capability (tools) or whose circuit is
     open; capability-checked fallback pre-empts a wasted call.
   - **attempt loop** up to `retry.max_attempts`:
     - check overall deadline / retry budget -> `DeadlineExceededError`;
     - call the inner client (`chat` or stream creation);
     - on success -> record breaker success + health latency, emit attempt;
     - on failure -> classify via `is_retryable_error`; permanent (auth/
       invalid) NEVER retried and NEVER trips the circuit; retryable failures
       sleep `backoff` (honouring `Retry-After` at most `max_delay`) and retry,
       then fall back to the next endpoint, then raise.
4. **Streaming** — fallback only BEFORE the first event; once events flow a
   mid-stream failure yields `StreamInterruptedError` (no replay, no
   cross-provider splice). Stream objects are closed on early exit/GeneratorExit.

## Configuration
`ReliabilityPolicy` has safe defaults (3 retries, 0.5-8s backoff, circuit
threshold 5 / recovery 30s / 1 probe, concurrency 16 / queue 100 / queue
timeout 10s, fallback enabled). Override per instance; every sub-policy
validates at construction. No config system is added — the policy object IS
the single configuration; it is backward-compatible because all fields are new
and the wrapper is opt-in (existing `LiteLLMClient` behavior is untouched).

Double-retry rule: when wrapping a self-retrying client (`LiteLLMClient` with
`max_retries>0`), construct the inner with `max_retries=0`; otherwise retries
happen at both layers. This is documented, not hidden.

## Thread / async safety
- `CircuitBreaker` and `ProviderHealthTracker` are guarded by a single lock;
  latency/high-water counters are atomic under the GIL.
- `ConcurrencyLimiter` uses a `Condition` (no busy spin, no deadlock); a permit
  is granted in the critical section and decremented only by `release()`, so a
  permit can never leak. `AsyncConcurrencyLimiter.acquire` never `await`s after
  granting, so cancellation mid-wait cannot lose a permit.
- Async wrappers cancel in-flight work with `asyncio.wait_for`; cancellation
  propagates to the provider stream via `aclose()`.

## Error handling
- Root cause + provider metadata preserved (wrapped via `to_llm_error`,
  `__cause__` kept; Retry-After read from the cause chain).
- Permanent errors surface unwrapped (`AuthenticationError`,
  `ModelNotFoundError`, ...); control flow uses the `LLMError` subclasses
  above. No secret is logged (`AttemptInfo.to_dict` carries only ids/latencies).

## Resource lifecycle
- Concurrency permits are released in `finally` on every path (success,
  retry-exhausted, deadline, cancellation).
- Sync streaming holds the permit until the generator is exhausted/closed;
  `GeneratorExit` closes the inner stream.
- Async streaming `aclose()`s the provider stream on cancellation.

## Extension points
- `AttemptObserver` forwards per-attempt metadata (request id, attempt,
  provider/model, retry/fallback/timeout reason, circuit state, queue and
  provider/total latency, outcome) — the seam for OpenTelemetry later.
- `ProviderHealthTracker` is the seam for a future distributed health store
  (the interface is `get`/`snapshot`/`aggregate_provider`/`reset`).
- New provider adapters plug in as an inner `LLMClient`/`AsyncLLMClient`.

## Known limitations
- **Sync in-flight calls cannot be force-killed** by the interpreter: a sync
  per-attempt timeout is enforced by the inner client's own timeout (passed
  through) and by the overall deadline stopping further attempts/fallbacks.
  The async twin can genuinely cancel. This mirrors the platform constraint on
  threads.
- Health tracker is in-memory (distributed health is out of scope this PR).
- Capability pre-checks use the (conservative) heuristic by default; supply
  `LLMModelCapabilities` on each `Endpoint` for authoritative values.
- Streaming tool calls still arrive in the final `done` event (no dynamic
  partial-argument streaming) — unchanged from the base client.

## Tests
`tests/test_llm_resilience.py` (primitives) and
`tests/test_llm_resilient_client.py` (fault injection, sync + async) cover
retry/Retry-After/budget/non-retryable, circuit transitions + limits +
isolation, concurrency queue/timeout/permit-release, fallback
capability/circular/tool-preservation, streaming pre/mid-stream/
fallback/cancel/cleanup. Deterministic fake providers — no network, no API keys.