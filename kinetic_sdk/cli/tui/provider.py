"""Provider catalog + real connection tester for ``/connect``.

There is no separate "provider registry" inside the SDK: the runtime talks to
every provider through :class:`~kinetic_sdk.llm.client.LiteLLMClient`, which
delegates to ``litellm`` keyed by a LiteLLM-style model string. This module is
therefore the *CLI-level* catalog that maps a human-readable provider name to
a LiteLLM model prefix and a sensible default endpoint, and the real
connection check (a single ``max_tokens=1`` completion — no full agent task,
negligible cost) with careful error classification.

The tester never returns a raw exception string verbatim: messages are
scrubbed through :func:`kinetic_sdk.security.redact.redact_value`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kinetic_sdk.security.redact import redact_value

#: Connection-check timeout (seconds) — a slow-but-alive provider is reported
#: as a network error instead of hanging the UI.
CONNECT_TIMEOUT = 20


@dataclass(frozen=True)
class ProviderInfo:
    """One selectable provider (catalog metadata, not a backend registry)."""

    name: str
    #: LiteLLM model prefix, e.g. "anthropic/". "" means the model string is
    #: used verbatim (OpenAI, OpenAI-compatible custom endpoints).
    model_prefix: str
    default_base_url: str
    default_model: str
    hint: str = ""


PROVIDERS: tuple[ProviderInfo, ...] = (
    ProviderInfo(
        "OpenAI",
        "",
        "https://api.openai.com/v1",
        "gpt-4o-mini",
        "e.g. gpt-4o, gpt-4o-mini, gpt-4.1",
    ),
    ProviderInfo(
        "Anthropic",
        "anthropic/",
        "https://api.anthropic.com",
        "claude-3-5-sonnet-latest",
        "e.g. claude-3-5-sonnet-latest, claude-3-haiku",
    ),
    ProviderInfo(
        "Google Gemini",
        "gemini/",
        "https://generativelanguage.googleapis.com/v1beta",
        "gemini-1.5-flash",
        "e.g. gemini-1.5-flash, gemini-1.5-pro",
    ),
    ProviderInfo(
        "DeepSeek",
        "deepseek/",
        "https://api.deepseek.com/v1",
        "deepseek-chat",
        "e.g. deepseek-chat, deepseek-reasoner",
    ),
    ProviderInfo(
        "OpenRouter",
        "openrouter/",
        "https://openrouter.ai/api/v1",
        "auto",
        "e.g. auto, anthropic/claude-3.5-sonnet, openai/gpt-4o",
    ),
    ProviderInfo(
        "Custom OpenAI-compatible",
        "",
        "",
        "",
        "provider name, base URL and model are all required",
    ),
)

PROVIDER_NAMES: tuple[str, ...] = tuple(p.name for p in PROVIDERS)


def provider_by_name(name: str | None) -> ProviderInfo | None:
    """Return catalog metadata for *name* (case-insensitive), or ``None``."""
    if not name:
        return None
    lower = name.strip().lower()
    for provider in PROVIDERS:
        if provider.name.lower() == lower:
            return provider
    return None


def to_litellm_model(provider: ProviderInfo, model: str) -> str:
    """Build the full LiteLLM model string for a provider/model pair."""
    model = (model or "").strip()
    if not model:
        return ""
    return f"{provider.model_prefix}{model}"


# --- connection status -----------------------------------------------------

STATUS_NOT_TESTED = "Not tested"
STATUS_TESTING = "Testing…"
STATUS_CONNECTED = "Connected"
STATUS_AUTH_FAILED = "Authentication failed"
STATUS_MODEL_UNAVAILABLE = "Model unavailable"
STATUS_RATE_LIMITED = "Rate limited"
STATUS_NETWORK_ERROR = "Network error"


@dataclass
class ConnectionResult:
    """Outcome of one real provider check."""

    status: str
    message: str  # already redacted
    ok: bool = False

    def to_status_line(self) -> str:
        return f"{self.status}: {self.message}"


# --- real connection check --------------------------------------------------

def test_connection(
    provider: ProviderInfo,
    api_key: str | None,
    base_url: str,
    model: str,
    timeout: int = CONNECT_TIMEOUT,
) -> ConnectionResult:
    """Call the provider for real (one ``max_tokens=1`` completion).

    Steps: validate inputs, then a single completion; classify errors into the
    documented statuses. The message is redacted on every path.
    """
    api_key = (api_key or "").strip()
    base_url = (base_url or "").strip()
    model = (model or "").strip()
    model_string = to_litellm_model(provider, model)

    if provider.model_prefix and not model_string:
        return ConnectionResult(
            STATUS_MODEL_UNAVAILABLE,
            "model is required for this provider",
        )
    if not api_key:
        return ConnectionResult(
            STATUS_AUTH_FAILED,
            "API key is required to test the connection",
        )
    if not model_string:
        return ConnectionResult(
            STATUS_MODEL_UNAVAILABLE,
            "model is required to test the connection",
        )

    try:
        import litellm  # lazy: litellm stays an optional dependency
    except ImportError as exc:  # pragma: no cover - env without the llm extra
        return ConnectionResult(
            STATUS_NETWORK_ERROR,
            f"litellm is not installed (install with: pip install -e '.[llm]'): "
            f"{redact_value(str(exc))}",
        )

    request: dict[str, Any] = {
        "model": model_string,
        "api_key": api_key,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 1,
        "temperature": 0,
        "timeout": timeout,
    }
    if base_url:
        request["api_base"] = base_url

    try:
        litellm.completion(**request)
    except Exception as exc:  # noqa: BLE001 - classify every failure mode
        return _classify_error(exc)

    return ConnectionResult(
        STATUS_CONNECTED, "provider accepted the request", ok=True
    )


def _classify_error(exc: Exception) -> ConnectionResult:
    """Map a litellm/provider exception to a documented status."""
    message = redact_value(str(exc))

    try:
        import litellm

        auth = litellm.AuthenticationError
        if isinstance(exc, auth):
            return ConnectionResult(STATUS_AUTH_FAILED, _short(message))
        if isinstance(exc, litellm.RateLimitError):
            return ConnectionResult(STATUS_RATE_LIMITED, _short(message))
        if isinstance(exc, litellm.NotFoundError):
            return ConnectionResult(STATUS_MODEL_UNAVAILABLE, _short(message))
        if isinstance(exc, (litellm.APIConnectionError, litellm.Timeout)):
            return ConnectionResult(STATUS_NETWORK_ERROR, _short(message))
        if isinstance(exc, litellm.BadRequestError):
            return ConnectionResult(STATUS_MODEL_UNAVAILABLE, _short(message))
    except Exception:  # pragma: no cover - litellm internals vary by version
        pass

    status_code = getattr(exc, "status_code", None)
    if status_code == 401 or status_code == 403:
        return ConnectionResult(STATUS_AUTH_FAILED, _short(message))
    if status_code == 404:
        return ConnectionResult(STATUS_MODEL_UNAVAILABLE, _short(message))
    if status_code == 429:
        return ConnectionResult(STATUS_RATE_LIMITED, _short(message))
    if status_code is not None and status_code >= 500:
        return ConnectionResult(STATUS_NETWORK_ERROR, _short(message))

    return ConnectionResult(STATUS_NETWORK_ERROR, _short(message))


def _short(message: str, limit: int = 180) -> str:
    return message if len(message) <= limit else message[:limit] + "…"