# LLM Provider Infrastructure (PR #184) — Overview & Readers

Provider-independent infrastructure layer on top of the conversation-oriented
`LLMClient`. It manages providers, adapters, model catalog, endpoint
configuration, credentials, lifecycle and conformance — without ever leaking
into the Agent Engine or the Reliability layer (they consume plain
`LLMClient`/`AsyncLLMClient`).

## Architecture before / after
- **Before**: one `LiteLLMClient`; no provider abstraction beyond `LLMProfile`;
  provider identity/catalog/credentials were implicit.
- **After**: `kinetic_sdk.llm.provider` adds stable provider contract
  (`ProviderConfig`/`ProviderEndpoint`/`ProviderCredentials`/aliases of the
  PR #182 capability+metadata types), a `ProviderAdapter` contract, a
  `ProviderRegistry`, `ModelCatalog`, `ProviderLifecycle`, a native
  OpenAI-compatible adapter, a LiteLLM adapter (upgrade of the existing
  client, not a rewrite), and a shared conformance battery. Agent & Resilience
  unchanged.

## Modules & Readers

### `provider/model.py` — contract value objects
- **Responsibility**: secret-safe config + credential types.
- **Public**: `ProviderConfig`, `ProviderEndpoint`, `ProviderCredentials`,
  `ProviderStatus`, aliases `ProviderCapabilities`/`ProviderMetadata` (of the
  PR #182 types — no duplication).
- **Execution flow**: configs are immutable; credentials resolve to a
  `SecretValue` at request-build time (`authorization_header`).
- **Security**: `to_dict()` never contains a secret; endpoint validation
  rejects plaintext http to non-loopback hosts; only one credential mode at a
  time; explicit values win over env lookups.
- **Limitations**: no vault — only the abstraction over `SecretResolver`
  (env/injection); real rotation = build a new config (no silent overwrite).

### `provider/base.py` — adapter contract + lifecycle + facade
- **Responsibility**: `ProviderAdapter` (identity, capability claim, config
  validation, `build_client`/`build_async_client`, optional init/close),
  `Provider` (composed object with lazy client build, status, health, close),
  `ProviderLifecycle` (init/close several providers; one failure isolates).
- **Public**: `ProviderAdapter`, `Provider`, `ProviderLifecycle`,
  `ProviderConfigurationError`/`ProviderBuildError`/`ProviderError`.
- **Thread safety**: `Provider` guards status/client behind one lock;
  adapters hold no global state, so registration order is irrelevant.
- **Error behavior**: invalid config fails fast at construction; a failing
  provider's `initialize` never blocks others (per-provider errors returned).
- **Limitations**: no background health loop (health is read-only counters —
  wiring to a real probe is an application concern).

### `provider/registry.py` — provider registry
- **Responsibility**: map `provider_id` -> adapter (+ optional aliases),
  resolve, validate config, build `Provider`.
- **Public**: `ProviderRegistry`, `ProviderRegistryError`, `default_registry()`.
- **Guarantees**: deterministic (dict order), thread-safe, duplicate
  registration rejected unless `replace=True`, unknown provider errors list the
  registered ids. Not a global service locator — apps build their own registry.

### `provider/catalog.py` — model catalog
- **Responsibility**: authoritative `ModelInfo` per `(provider_id, model)`.
- **Public**: `ModelCatalog`, `ModelInfo`, `ModelCatalogError`.
- **Guarantees**: explicit user overrides replace entries (no silent guess);
  unknown model -> clear `ModelCatalogError`; `capabilities_for`/`metadata_for`
  return `None` when absent so adapters fall back to conservative/heuristic
  values (PR #182 `model_capabilities`); thread-safe. NOT shipped pre-filled —
  operators own the authoritative table; never hardcoded into routing logic.

### `provider/adapters/openai_compatible.py` — native OpenAI-compatible adapter
- **Responsibility**: OpenAI Chat Completions + any `/v1`-compatible endpoint
  (self-hosted, proxies) with NO SDK dependency and NO litellm.
- **Public**: `OpenAICompatibleAdapter`, `OpenAICompatibleClient`, injectable
  `transport` (default `urllib`).
- **Flow**: `chat` builds the OpenAI request reusing `LiteLLMClient`'s
  provider-neutral translate/parse helpers (JSON normalised to attribute
  objects), POSTs, parses; `chat_stream` reads the SSE body, assembles
  tool-call fragments per index, yields `text`/`done` with usage.
- **Error mapping**: HTTP statuses fed through the PR #182 taxonomy
  (`to_llm_error`) — 429 retryable, 401 not.
- **Known limitation**: the default transport reads the full SSE body before
  emitting events — functionally correct streaming, NOT true incremental
  network delivery. A chunked transport is the extension point.
- **Security**: credentials only via `SecretValue` revealed at request build.

### `provider/adapters/litellm.py` — LiteLLM generic adapter
- **Responsibility**: upgrade the existing `LiteLLMClient` into the provider
  contract (provider_id `"litellm"`); NOT a second backend.
- **Guarantees**: litellm optional + lazy (only at `build_client`); reaches
  Anthropic/Gemini/OpenAI/... via model strings (this is how the PR covers
  provider families without native SDKs). No litellm types leak.

### `provider/conformance.py` — shared conformance battery
- **Responsibility**: one deterministic check set any client must pass for the
  capabilities it declares (text request normalization, tool-call round-trip,
  usage, error mapping, streaming, capability coherence).
- **Public**: `ProviderConformanceSuite`, `ConformanceReport`, `FakeOpenAIServer`
  (fake OpenAI-wire backend; no network, no keys).
- **Flow**: `suite.run(fatal=True)` raises on the first failure; results map.
  Current native-adapter run: 6/6 passed. LiteLLM-client conformance is covered
  by the existing `tests/test_litellm_client.py` (translation/stream/retry/
  fallback/usage with mocked litellm).

## Guides (compact)
- **Native Provider Guide**: use `provider_id="openai_compatible"` + `base_url`
  (e.g. `https://api.openai.com`, a proxy, or `http://localhost:port`). For
  Anthropic/Gemini without SDKs, use `provider_id="litellm"` + model strings.
- **LiteLLM Integration Guide**: `ProviderConfig(provider_id="litellm",
  model="openai/gpt-4o", endpoint=..., credentials=...)`; keep `[llm]` extra
  optional; retries are left to the resilience wrapper (set `max_retries=0`).
- **Custom Endpoint Guide**: `ProviderEndpoint(base_url=...)`; https required
  for non-loopback; secrets go in `ProviderCredentials`, never `extra_headers`.
- **Credential Management Guide**: explicit `SecretValue` or a key resolved by
  `SecretResolver` (env by default); `to_dict` never serialises secrets;
  rotation = new config.
- **Custom Provider Development Guide**: subclass `ProviderAdapter`, implement
  identity + `validate_config` + `build_client` (return an `LLMClient`), then
  `registry.register(...)` + `registry.build(config)` — no KINETIC edits. See
  `examples/custom_provider.py` (runs hermetic conformance, prints
  `CONFORMANCE_OK`).
- **Conformance Testing Guide**: build a `ProviderConformanceSuite(client_factory,
  capabilities=...)`; it runs the checks the declared capabilities imply.

## Interoperability
`Provider.client`/`async_client` are plain `LLMClient`/`AsyncLLMClient`, so
they compose with `ResilientLLMClient`/`AsyncResilientLLMClient`, the agent
loop and MCP exactly as before. Error mapping uses the PR #182 taxonomy;
capability metadata uses the PR #182 capability object — no translation at the
boundary.

## Known limitations
- Native adapter streaming is buffered-network (correct events, not
  incremental) — chunked transport is the extension point.
- LiteLLM remains the route for Anthropic/Gemini native families (no separate
  native SDKs shipped in this PR; requires their SDKs/keys to conformance-test
  — absent, so not claimed).
- Model catalog ships empty (operator-owned authoritative data); heuristic
  fallback for unknown capabilities.
- No distributed registry/health, no intelligent routing, no tenant billing —
  out of scope per PR #184.