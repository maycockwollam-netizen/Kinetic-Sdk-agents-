"""Provider catalog, model metadata and dynamic model discovery.

This is the SDK-level provider catalog (the CLI's ``/connect`` and the
:mod:`kinetic_sdk.routing` router both consume it). It is **not** a second
runtime abstraction: the runtime still talks to providers through
:class:`~kinetic_sdk.llm.client.LiteLLMClient`; this module only carries the
provider *spec* (name, LiteLLM model prefix, official discovery endpoint) and
normalises model metadata.

Honesty rules baked in:

* A provider is listed only when the SDK (via ``litellm``) has a real adapter.
  ``Meta``/**Llama** is deliberately NOT listed as a direct provider — Meta
  has no public inference endpoint; those models are reachable through
  OpenRouter or a custom OpenAI-compatible endpoint, and that is how they are
  presented.
* :class:`ModelInfo` capabilities default to ``None`` (unknown) unless the
  discovery payload actually reports them — the SDK never guesses.
* Model lists are never hardcoded as the source of truth: discovery output is
  the primary source, manual selection is the fallback when the provider has
  no public models endpoint.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable
from urllib.parse import urlencode

from kinetic_sdk.web.tool import assert_public_settable

DISCOVERY_TIMEOUT = 20
"""Bounds every discovery request (a slow provider must not hang the UI)."""


@dataclass(frozen=True)
class ProviderSpec:
    """One provider the SDK can actually talk to (via LiteLLM)."""

    name: str
    #: LiteLLM model prefix ("" = bare model string / OpenAI-compatible).
    litellm_prefix: str = ""
    default_base_url: str = ""
    #: Whether the base URL is hidden in the normal UI flow (exceptions:
    #: custom providers and advanced settings).
    hidden_base_url: bool = True
    #: Discovery is mandatory for the custom provider (requires a base URL).
    requires_base_url: bool = False
    #: Path appended to the base URL for model discovery, or None if none.
    discovery_path: str | None = "/models"
    #: How the API key is transmitted to the discovery endpoint.
    discovery_auth: str = "bearer"  # "bearer" | "x-api-key" | "query_key"
    #: Small hint used to prefill the model field before discovery runs.
    default_model_hint: str = ""
    #: Free-form notes surfaced in the UI (e.g. routing caveats).
    note: str = ""


PROVIDERS: tuple[ProviderSpec, ...] = (
    ProviderSpec(
        "OpenAI",
        default_base_url="https://api.openai.com/v1",
        default_model_hint="gpt-4o-mini",
    ),
    ProviderSpec(
        "Anthropic",
        litellm_prefix="anthropic/",
        default_base_url="https://api.anthropic.com",
        discovery_path="/v1/models",
        discovery_auth="x-api-key",
        default_model_hint="claude-3-5-sonnet-latest",
    ),
    ProviderSpec(
        "Google Gemini",
        litellm_prefix="gemini/",
        default_base_url="https://generativelanguage.googleapis.com/v1beta",
        discovery_path="/models",
        discovery_auth="query_key",
        default_model_hint="gemini-1.5-flash",
    ),
    ProviderSpec(
        "DeepSeek",
        default_base_url="https://api.deepseek.com/v1",
        default_model_hint="deepseek-chat",
    ),
    ProviderSpec(
        "OpenRouter",
        litellm_prefix="openrouter/",
        default_base_url="https://openrouter.ai/api/v1",
        default_model_hint="auto",
        note="route Meta/Llama models through OpenRouter (Meta has no direct API)",
    ),
    ProviderSpec(
        "Mistral",
        litellm_prefix="mistral/",
        default_base_url="https://api.mistral.ai/v1",
        default_model_hint="mistral-small-latest",
    ),
    ProviderSpec(
        "xAI",
        litellm_prefix="xai/",
        default_base_url="https://api.x.ai/v1",
        default_model_hint="grok-3-mini",
    ),
    ProviderSpec(
        "Qwen",
        default_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        default_model_hint="qwen-plus",
    ),
    ProviderSpec(
        "Custom OpenAI-compatible",
        hidden_base_url=False,
        requires_base_url=True,
        default_model_hint="",
    ),
)


def provider_spec(name: str | None) -> ProviderSpec | None:
    """Look up a :class:`ProviderSpec` by exact name (case-insensitive)."""
    if not name:
        return None
    lower = name.strip().lower()
    for spec in PROVIDERS:
        if spec.name.lower() == lower:
            return spec
    return None


def provider_names() -> list[str]:
    return [p.name for p in PROVIDERS]


@dataclass(frozen=True)
class ModelInfo:
    """Normalised metadata for one discovered/selected model.

    Capabilities are ``None`` (unknown) unless a trustable source reported
    them; nothing here is guessed or inferred from the model id.
    """

    id: str  # runtime model string (litellm-style, i.e. prefixed)
    provider: str
    display_name: str | None = None
    context_window: int | None = None
    input_price_per_mtok: float | None = None
    output_price_per_mtok: float | None = None
    tool_calling: bool | None = None
    vision: bool | None = None
    streaming: bool | None = None
    reasoning: bool | None = None
    source: str = "discovery"  # "discovery" | "manual"
    updated_at: str | None = None

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("model id must be non-empty")
        if self.display_name is None:
            object.__setattr__(self, "display_name", self.id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "provider": self.provider,
            "display_name": self.display_name,
            "context_window": self.context_window,
            "input_price_per_mtok": self.input_price_per_mtok,
            "output_price_per_mtok": self.output_price_per_mtok,
            "tool_calling": self.tool_calling,
            "vision": self.vision,
            "streaming": self.streaming,
            "reasoning": self.reasoning,
            "source": self.source,
            "updated_at": self.updated_at,
        }


# --- discovery --------------------------------------------------------------


def build_discovery_request(
    spec: ProviderSpec, api_key: str, base_url: str
) -> tuple[str, dict[str, str]]:
    """Build ``(url, headers)`` for the provider's official models endpoint.

    Raises :class:`ValueError` for spec/config mistakes before any network
    call (no guessing, no fake endpoints).
    """
    base = (base_url or "").strip().rstrip("/")
    api_key = (api_key or "").strip()
    if spec.requires_base_url and not base:
        raise ValueError("Custom OpenAI-compatible provider requires a Base URL")
    if not base:
        base = (spec.default_base_url or "").rstrip("/")
    if not spec.discovery_path:
        raise ValueError(f"provider {spec.name!r} has no discovery endpoint")
    if not api_key:
        raise ValueError("API key is required to discover models")

    if spec.discovery_auth == "query_key":
        separator = "&" if "?" in base else "?"
        url = f"{base}{spec.discovery_path}{separator}{urlencode({'key': api_key})}"
        return url, {}
    if spec.discovery_auth == "x-api-key":
        return (
            f"{base}{spec.discovery_path}",
            {"x-api-key": api_key, "anthropic-version": "2023-06-01"},
        )
    return (f"{base}{spec.discovery_path}", {"Authorization": f"Bearer {api_key}"})


@dataclass(frozen=True)
class DiscoveryResult:
    models: list[ModelInfo] = field(default_factory=list)
    error: str | None = None  # redacted
    status: int | None = None


def _default_fetch(url: str, headers: dict[str, str], timeout: int) -> tuple[int, bytes]:
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 (SSRF guarded by caller)
        return int(response.status), response.read()


Fetcher = Callable[[str, dict[str, str]], tuple[int, bytes]]


def discover_models(
    spec: ProviderSpec,
    api_key: str,
    base_url: str,
    *,
    fetcher: Fetcher | None = None,
    timeout: int = DISCOVERY_TIMEOUT,
    allowed_hosts: tuple[str, ...] = (),
    now: Callable[[], str] | None = None,
) -> DiscoveryResult:
    """Call the provider's official model-discovery endpoint and normalise it.

    The SSRF guard (:func:`kinetic_sdk.web.tool.assert_public_settable`) runs
    on the resolved URL unless *allowed_hosts* opt specific hosts out. A
    ``fetcher`` may be injected for tests (no network). Every error message is
    redacted via :func:`kinetic_sdk.security.redact.redact_value`.
    """
    from kinetic_sdk.security.redact import redact_value

    try:
        url, headers = build_discovery_request(spec, api_key, base_url)
    except ValueError as exc:
        return DiscoveryResult(models=[], error=str(exc))

    if fetcher is None:
        try:
            assert_public_settable(url, allowed_hosts)
            status, body = _default_fetch(url, headers, timeout)
        except Exception as exc:  # noqa: BLE001 - surface a redacted error
            return DiscoveryResult(models=[], error=redact_value(str(exc)))
    else:
        try:
            status, body = fetcher(url, headers)
        except Exception as exc:  # noqa: BLE001
            return DiscoveryResult(models=[], error=redact_value(str(exc)))

    if status != 200:
        return DiscoveryResult(
            models=[], error=_classify_status(status), status=status
        )

    try:
        text = body.decode("utf-8", "replace") if isinstance(body, (bytes, bytearray)) else str(body)
        raw = json.loads(text)
    except (ValueError, TypeError) as exc:
        return DiscoveryResult(models=[], error=f"invalid discovery payload: {redact_value(str(exc))}")

    timestamp = (now() if now else datetime.now(timezone.utc).isoformat(timespec="seconds"))
    models = parse_models_response(spec, raw, timestamp=timestamp)
    if not models:
        return DiscoveryResult(models=[], error="discovery returned no models")
    return DiscoveryResult(models=models, status=status)


def parse_models_response(spec: ProviderSpec, raw: Any, *, timestamp: str | None = None) -> list[ModelInfo]:
    """Normalise provider-specific discovery payloads into :class:`ModelInfo`.

    Understands OpenAI-compatible ``data: [{id, ...}]``, Anthropic
    ``data: [{id, display_name, ...}]`` and Gemini ``models: [{name,
    displayName, supportedGenerationMethods}]`` shapes. Unknown shapes yield
    an empty list (the caller then reports discovery unavailable).
    """
    entries: list[dict[str, Any]] = []
    if isinstance(raw, dict):
        data = raw.get("data")
        if isinstance(data, list):
            entries = [e for e in data if isinstance(e, dict)]
        models = raw.get("models")
        if not entries and isinstance(models, list):
            entries = [e for e in models if isinstance(e, dict)]

    result: list[ModelInfo] = []
    for entry in entries:
        model_id = entry.get("id") or entry.get("name")
        if not model_id:
            continue
        model_id = str(model_id).strip()
        if spec.litellm_prefix == "gemini/" and model_id.startswith("models/"):
            model_id = model_id[len("models/"):]
        runtime_id = f"{spec.litellm_prefix}{model_id}"
        if not runtime_id:
            continue
        name = entry.get("display_name") or entry.get("displayName") or model_id
        context = entry.get("context_window")
        if context is None:
            context = entry.get("context_length")
        result.append(
            ModelInfo(
                id=runtime_id,
                provider=spec.name,
                display_name=_as_str(name),
                context_window=_as_int(context),
                tool_calling=_as_bool(entry.get("tool_calling", entry.get("supports_tools"))),
                vision=_as_bool(entry.get("vision", entry.get("supports_vision"))),
                streaming=_as_bool(entry.get("streaming", entry.get("supports_streaming"))),
                reasoning=_as_bool(entry.get("reasoning", entry.get("supports_reasoning"))),
                source="discovery",
                updated_at=timestamp,
            )
        )
    return result


def _classify_status(status: int) -> str:
    if status in (401, 403):
        return "authentication failed (401/403)"
    if status == 404:
        return "models endpoint not found (404) — provider may not expose discovery"
    if status == 429:
        return "rate limited (429)"
    return f"discovery request failed (HTTP {status})"


def _as_str(value: Any) -> str | None:
    return str(value) if value is not None else None


def _as_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _as_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes")
    return bool(value)