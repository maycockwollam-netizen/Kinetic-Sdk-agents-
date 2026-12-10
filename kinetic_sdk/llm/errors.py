"""Unified LLM error taxonomy (LLM Engine, Phase E).

Providers report failures with their own exception types, HTTP codes and
free-form messages. Applications need one retry-aware vocabulary to handle
them consistently across providers and across the sync/async twins. This
module defines that vocabulary and a normaliser that wraps a RAW provider
error into the closest :class:`LLMError` subclass WITHOUT losing anything:

* the root cause stays available as ``__cause__`` and ``__context__``;
* the provider's original ``status_code`` is preserved on the wrapper;
* provider identity is carried on ``provider``;
* the coarse retry category (see
  :func:`~kinetic_sdk.llm.models.classify_llm_error`) is stored on
  ``category`` so the existing retry logic keeps working through the wrapper;
* messages never contains secrets — wrapper messages are the original error
  text passed through :func:`~kinetic_sdk.security.redact.redact_secrets`.

The module is a LEAF (no ``litellm``, no other SDK module at import time) so
it imports cleanly in a zero-dependency environment.

The two clusters:

* **Permament** (``retryable=False``): :class:`AuthenticationError`,
  :class:`LLMPermissionError`, :class:`InvalidRequestError`,
  :class:`ModelNotFoundError`, :class:`UnsupportedCapabilityError`,
  :class:`ContentPolicyError`, :class:`ContextWindowExceededError`,
  :class:`StreamInterruptedError` (raised from a running generator).
* **Transient** (``retryable=True``): :class:`RateLimitError`,
  :class:`QuotaExceededError`, :class:`ProviderUnavailableError`,
  :class:`LLMConnectionError`, :class:`LLMTimeoutError`.

:func:`to_llm_error` is the single entry point for wrapping. It maps a raw
exception to the closest subclass by HTTP status + message heuristic
(reusing :func:`~kinetic_sdk.llm.models.classify_llm_error`), so permanent
auth/invalid-request errors are never accidentally marked retryable.
"""

from __future__ import annotations

from kinetic_sdk.security.redact import redact_secrets


class LLMError(Exception):
    """Base for every engine-side LLM failure.

    Attributes:
        provider: Provider identity (e.g. ``"anthropic"`` / ``"openai"`` /
            ``"litellm"``) when known, else ``None``.
        status_code: The provider's original HTTP status when it reported one,
            else ``None``.
        category: Coarse retry category (one of
            :data:`~kinetic_sdk.llm.models.LLMErrorCategory`). Mirrors the
            existing classifier so retry logic works on wrapped errors.
        retryable: Whether a transient retry is appropriate. Permanent
            classes default ``False``; the transient cluster overrides to
            ``True``.
    """

    provider: str | None = None
    status_code: int | None = None
    category: str = "unknown"
    retryable: bool = False

    def __init__(
        self,
        message: str = "",
        *,
        provider: str | None = None,
        status_code: int | None = None,
        category: str | None = None,
    ) -> None:
        super().__init__(message)
        if provider is not None:
            self.provider = provider
        if status_code is not None:
            self.status_code = status_code
        if category is not None:
            self.category = category


# -- permanent -----------------------------------------------------------------


class AuthenticationError(LLMError):
    """Credential rejected (401, invalid/expired API key)."""

    retryable = False
    category = "auth"


class LLMPermissionError(LLMError):
    """Authenticated but not allowed (403 without a quota/policy match)."""

    retryable = False
    category = "auth"


class InvalidRequestError(LLMError):
    """Malformed request — never retried as-is (400/413/422 non-context)."""

    retryable = False
    category = "invalid"


class ModelNotFoundError(LLMError):
    """The requested model does not exist / is not accessible (404)."""

    retryable = False
    category = "invalid"


class UnsupportedCapabilityError(LLMError):
    """The model/provider does not support the requested feature."""

    retryable = False
    category = "invalid"


class ContentPolicyError(LLMError):
    """Provider content/moderation policy blocked the request."""

    retryable = False
    category = "content_policy"


class ContextWindowExceededError(LLMError):
    """Prompt exceeds the model context window (truncate instead of retry)."""

    retryable = False
    category = "context_overflow"


class StreamInterruptedError(LLMError):
    """A stream failed or was closed after it had started producing deltas.

    Raised by stream consumers (or by :func:`to_llm_error` wrapping a
    mid-stream provider error) to signal that a PARTIAL stream is unusable —
    a fallback must NOT transparently replay from the start to avoid
    duplicating already-delivered tokens.
    """

    retryable = False
    category = "unknown"


class ResponseParsingError(LLMError):
    """A provider response could not be interpreted. Non-retryable by default."""

    retryable = False
    category = "invalid"


# -- transient ----------------------------------------------------------------


class RateLimitError(LLMError):
    """Too many requests (429 / throttle). Worth a backoff retry."""

    retryable = True
    category = "transient"


class QuotaExceededError(LLMError):
    """Billing/quota exhausted (402 / insufficient balance). Switch key/model."""

    retryable = False
    category = "quota"


class ProviderUnavailableError(LLMError):
    """Provider 5xx / not available. Worth a retry."""

    retryable = True
    category = "transient"


class LLMConnectionError(LLMError):
    """Transport-level failure reaching the provider. Worth a retry."""

    retryable = True
    category = "transient"


class LLMTimeoutError(LLMError):
    """Request timed out (408 or client timeout). Worth a retry."""

    retryable = True
    category = "transient"


#: Message-marker fallback used when the coarse classifier returns "unknown"
#: (e.g. the provider reports a condition through the message body only and
#: the raw exception class name carries no signal). Precedence-ordered.
_UNKNOWN_MARKERS: dict[tuple[str, ...], type[LLMError]] = {
    ("ratelimit", "rate_limit", "throttl", "too many requests"): RateLimitError,
    ("timed out", "timeout"): LLMTimeoutError,
    ("connection", "connect"): LLMConnectionError,
    ("unavailable", "temporarily unavailable", "overloaded"): ProviderUnavailableError,
    ("authentication", "unauthorized", "invalid api", "api key"): AuthenticationError,
    ("permission denied", "forbidden"): LLMPermissionError,
    ("not found", "notfound", "does not exist", "no such model", "unknown model"): ModelNotFoundError,
    ("quota", "insufficient balance", "billing", "payment required", "402"): QuotaExceededError,
    ("content policy", "content_filter", "moderation", "blocked by"): ContentPolicyError,
    ("context window", "context length", "too long", "max tokens", "token limit"): ContextWindowExceededError,
    ("parsing", "parse error", "malformed json", "unexpected response"): ResponseParsingError,
}


def _class_for(raw: Exception, category: str) -> type[LLMError]:
    """Pick the taxonomy class for a raw error given its coarse *category*.

    The coarse category (from :func:`~kinetic_sdk.llm.models.classify_llm_error`)
    is authoritative for the big buckets (context/auth/quota/policy); the
    finer distinctions inside a category (408 vs 429 vs connection, model-not-
    found vs generic-invalid) come from the original HTTP status and message
    markers. A ``"unknown"`` category falls back to pure message markers.
    """
    status = getattr(raw, "status_code", None)
    text = f"{type(raw).__name__}: {raw}".lower()
    if category == "context_overflow":
        return ContextWindowExceededError
    if category == "auth":
        return AuthenticationError
    if category == "quota":
        return QuotaExceededError
    if category == "content_policy":
        return ContentPolicyError
    if category == "invalid":
        if status == 404 or "not found" in text or "does not exist" in text:
            return ModelNotFoundError
        if any(marker in text for marker in ("parsing", "parse", "malformed json", "unexpected response")):
            return ResponseParsingError
        return InvalidRequestError
    if category == "transient":
        if status == 429 or any(marker in text for marker in ("ratelimit", "rate_limit", "throttl")):
            return RateLimitError
        if status == 408 or "timeout" in text:
            return LLMTimeoutError
        if "connection" in text or "connect" in text:
            return LLMConnectionError
        return ProviderUnavailableError
    # "unknown" — best-effort message-body disambiguation.
    for markers, cls in _UNKNOWN_MARKERS.items():
        if any(marker in text for marker in markers):
            return cls
    return LLMError


def to_llm_error(raw: Exception, *, provider: str | None = None) -> LLMError:
    """Wrap a raw provider exception into the closest :class:`LLMError`.

    The coarse retry category is derived by reusing the existing
    :func:`~kinetic_sdk.llm.models.classify_llm_error` so the wrapped error
    drives the SDK's retry/fallback logic identically to the raw one. The root
    cause, original ``status_code`` and provider are preserved; the message is
    secret-redacted.

    Args:
        raw: The exception raised by a provider client.
        provider: Optional provider identity to attach.

    Returns:
        A concrete :class:`LLMError` instance; ``raw`` is set as its
        ``__cause__``.
    """
    if isinstance(raw, LLMError):
        return raw
    # Lazy import to keep this module a leaf at import time.
    from kinetic_sdk.llm.models import classify_llm_error

    category = classify_llm_error(raw)
    cls = _class_for(raw, category)
    message = redact_secrets(f"{type(raw).__name__}: {raw}")
    error = cls(
        message,
        provider=provider,
        status_code=getattr(raw, "status_code", None),
        category=category,
    )
    error.__cause__ = raw
    return error


def is_retryable_error(exc: Exception) -> bool:
    """True when *exc* deserves a transient retry.

    Works for both raw provider errors (via the coarse classifier) and for
    :class:`LLMError` instances (via their ``retryable`` flag). This is the
    single retry gate apps should use at boundaries.
    """
    if isinstance(exc, LLMError):
        return exc.retryable
    from kinetic_sdk.llm.models import _is_retryable

    return _is_retryable(exc)


#: Public alias for the retry gate, mirroring ``models._is_retryable``.
retryable = is_retryable_error


__all__ = [
    "AuthenticationError",
    "ContentPolicyError",
    "ContextWindowExceededError",
    "InvalidRequestError",
    "LLMConnectionError",
    "LLMError",
    "LLMPermissionError",
    "LLMTimeoutError",
    "ModelNotFoundError",
    "ProviderUnavailableError",
    "QuotaExceededError",
    "RateLimitError",
    "ResponseParsingError",
    "StreamInterruptedError",
    "UnsupportedCapabilityError",
    "is_retryable_error",
    "retryable",
    "to_llm_error",
]