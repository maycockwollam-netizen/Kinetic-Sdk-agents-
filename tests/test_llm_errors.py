"""Tests for the unified LLM error taxonomy (llm/errors.py, Phase E).

Deterministic, no network: fake provider exceptions carry a ``status_code``/
message and are fed through :func:`to_llm_error` / the classifiers.
"""

from __future__ import annotations

from kinetic_sdk.llm import (
    AuthenticationError,
    ContentPolicyError,
    ContextWindowExceededError,
    InvalidRequestError,
    LLMConnectionError,
    LLMError,
    LLMTimeoutError,
    ModelNotFoundError,
    ProviderUnavailableError,
    QuotaExceededError,
    RateLimitError,
    StreamInterruptedError,
    UnsupportedCapabilityError,
    to_llm_error,
)
from kinetic_sdk.llm.errors import is_retryable_error
from kinetic_sdk.llm.models import classify_llm_error


class _Raw(Exception):
    def __init__(self, message="boom", status_code=None):
        super().__init__(message)
        self.status_code = status_code


def test_status_codes_map_to_respective_classes() -> None:
    assert type(to_llm_error(_Raw("x", 401))) is AuthenticationError
    assert type(to_llm_error(_Raw("x", 402))) is QuotaExceededError
    assert type(to_llm_error(_Raw("x", 404))) is ModelNotFoundError
    assert type(to_llm_error(_Raw("x", 408))) is LLMTimeoutError
    assert type(to_llm_error(_Raw("x", 429))) is RateLimitError
    assert type(to_llm_error(_Raw("x", 400))) is InvalidRequestError
    assert type(to_llm_error(_Raw("x", 500))) is ProviderUnavailableError


def test_class_name_markers_map_to_classes_without_status() -> None:
    assert type(to_llm_error(_Raw("connection reset"))) is LLMConnectionError
    assert type(to_llm_error(_Raw("ratelimit exceeded"))) is RateLimitError
    assert type(to_llm_error(_Raw("Model NotFound"))) is ModelNotFoundError
    assert type(to_llm_error(_Raw("Authentication failed"))) is AuthenticationError


def test_root_cause_status_provider_preserved() -> None:
    raw = _Raw("rate limit hit", 429)
    wrapped = to_llm_error(raw, provider="openai")
    assert wrapped.__cause__ is raw
    assert wrapped.provider == "openai"
    assert wrapped.status_code == 429


def test_transient_cluster_is_retryable_permanent_is_not() -> None:
    assert RateLimitError().retryable is True
    assert LLMTimeoutError().retryable is True
    assert ProviderUnavailableError().retryable is True
    assert LLMConnectionError().retryable is True
    for cls in (
        AuthenticationError,
        InvalidRequestError,
        ModelNotFoundError,
        UnsupportedCapabilityError,
        ContentPolicyError,
        ContextWindowExceededError,
        StreamInterruptedError,
        QuotaExceededError,
    ):
        assert cls().retryable is False, cls.__name__


def test_wrapped_error_drives_existing_classifier_identically() -> None:
    raw_429 = _Raw("rate limit", 429)
    assert classify_llm_error(raw_429) == "transient"
    assert classify_llm_error(to_llm_error(raw_429)) == "transient"

    raw_401 = _Raw("unauthorized", 401)
    assert classify_llm_error(to_llm_error(raw_401)) == "auth"
    raw_404 = _Raw("no model", 404)
    assert classify_llm_error(to_llm_error(raw_404)) == "invalid"


def test_is_retryable_error_handles_raw_and_wrapped() -> None:
    assert is_retryable_error(_Raw("rate limit", 429)) is True
    assert is_retryable_error(to_llm_error(_Raw("rate limit", 429))) is True
    assert is_retryable_error(AuthenticationError("nope")) is False
    assert is_retryable_error(_Raw("invalid", 400)) is False


def test_context_window_maps_and_is_not_retryable() -> None:
    raw = _Raw("request too large: exceeds maximum context length", 400)
    wrapped = to_llm_error(raw)
    assert isinstance(wrapped, ContextWindowExceededError)
    assert wrapped.retryable is False


def test_to_llm_error_is_idempotent_on_wrapped_errors() -> None:
    err = RateLimitError("already wrapped")
    assert to_llm_error(err) is err


def test_message_never_leaks_api_key() -> None:
    raw = _Raw(
        "unauthorized: key sk-abcdefghijklmnopqrstuvwxyz was rejected", 401
    )
    wrapped = to_llm_error(raw)
    assert "sk-abcdefghijklmnopqrstuvwxyz" not in str(wrapped)
    assert "[REDACTED]" in str(wrapped)


def test_to_llm_error_falls_back_to_base_on_unknown() -> None:
    # A generic exception with no status/message markers maps to the base.
    err = to_llm_error(_Raw("something totally unexpected"))
    assert isinstance(err, LLMError)
    assert err.retryable is False


def test_all_exported_classes_subclass_llm_error() -> None:
    for cls in (
        AuthenticationError,
        ContentPolicyError,
        ContextWindowExceededError,
        InvalidRequestError,
        LLMConnectionError,
        LLMTimeoutError,
        ModelNotFoundError,
        ProviderUnavailableError,
        QuotaExceededError,
        RateLimitError,
        StreamInterruptedError,
        UnsupportedCapabilityError,
    ):
        assert issubclass(cls, LLMError)


def test_stream_interrupted_is_distinguishable_from_pre_stream() -> None:
    # Mid-stream failures are marked non-retryable so a caller does not
    # transparently REPLAY a partial stream (the exact guarantee Phase D asks
    # for).
    assert StreamInterruptedError("connection lost mid-stream").retryable is False