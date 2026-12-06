"""Real provider connection test (the canonical implementation).

One real ``max_tokens=1`` completion — no full agent task, negligible cost —
classified into the documented statuses. Messages are scrubbed with
:func:`kinetic_sdk.security.redact.redact_value` on every path so a key never
survives into an error string.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from kinetic_sdk.security.redact import redact_value

if TYPE_CHECKING:  # pragma: no cover - typing only
    from kinetic_sdk.provider.catalog import ProviderSpec

CONNECT_TIMEOUT = 20

STATUS_NOT_TESTED = "Not tested"
STATUS_TESTING = "Testing…"
STATUS_CONNECTED = "Connected"
STATUS_AUTH_FAILED = "Authentication failed"
STATUS_MODEL_UNAVAILABLE = "Model unavailable"
STATUS_RATE_LIMITED = "Rate limited"
STATUS_NETWORK_ERROR = "Network error"


@dataclass
class ConnectionResult:
    status: str
    message: str  # already redacted
    ok: bool = False

    def to_status_line(self) -> str:
        return f"{self.status}: {self.message}"


def to_litellm_model(spec: "ProviderSpec", model: str) -> str:
    model = (model or "").strip()
    if not model:
        return ""
    return f"{spec.litellm_prefix}{model}"


def test_connection(
    spec: "ProviderSpec",
    api_key: str | None,
    base_url: str,
    model: str,
    timeout: int = CONNECT_TIMEOUT,
) -> ConnectionResult:
    api_key = (api_key or "").strip()
    base_url = (base_url or "").strip()
    model_string = to_litellm_model(spec, model)

    if not model_string:
        return ConnectionResult(STATUS_MODEL_UNAVAILABLE, "model is required to test the connection")
    if not api_key:
        return ConnectionResult(STATUS_AUTH_FAILED, "API key is required to test the connection")

    try:
        import litellm  # lazy: litellm stays an optional dependency
    except ImportError as exc:  # pragma: no cover - env without the llm extra
        return ConnectionResult(
            STATUS_NETWORK_ERROR,
            f"litellm is not installed (install with: pip install -e '.[llm]'): {redact_value(str(exc))}",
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

    return ConnectionResult(STATUS_CONNECTED, "provider accepted the request", ok=True)


def _classify_error(exc: Exception) -> ConnectionResult:
    message = redact_value(str(exc))
    try:
        import litellm

        if isinstance(exc, litellm.AuthenticationError):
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
    if status_code in (401, 403):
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