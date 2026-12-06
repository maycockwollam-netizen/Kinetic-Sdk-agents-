"""Tests for the provider catalog and the real connection tester."""

from __future__ import annotations

import litellm
import pytest

pytest.importorskip("textual")

from kinetic_sdk.cli.tui import provider as prov


def test_provider_catalog():
    names = prov.PROVIDER_NAMES
    assert names[0] == "OpenAI"
    assert "Custom OpenAI-compatible" in names
    assert "Anthropic" in names


def test_provider_by_name_case_insensitive():
    assert prov.provider_by_name("openai").name == "OpenAI"
    assert prov.provider_by_name("anthropic").name == "Anthropic"
    assert prov.provider_by_name("Custom OpenAI-compatible").name == "Custom OpenAI-compatible"
    assert prov.provider_by_name("nonexistent") is None
    assert prov.provider_by_name(None) is None


def test_to_litellm_model():
    anthropic = prov.provider_by_name("Anthropic")
    openai = prov.provider_by_name("OpenAI")
    custom = prov.provider_by_name("Custom OpenAI-compatible")
    assert prov.to_litellm_model(anthropic, "claude-haiku") == "anthropic/claude-haiku"
    assert prov.to_litellm_model(openai, "gpt-4o-mini") == "gpt-4o-mini"
    assert prov.to_litellm_model(custom, "my-model") == "my-model"
    assert prov.to_litellm_model(anthropic, "") == ""


class _Raises:
    def __init__(self, exc_factory):
        self._exc = exc_factory

    def __call__(self, **kwargs):
        raise self._exc()


def _fake_completion(monkeypatch, exc=None, fail=True):
    if fail:
        monkeypatch.setattr(litellm, "completion", _Raises(exc))
    else:
        monkeypatch.setattr(litellm, "completion", lambda **kw: {"id": "ok"})


def test_test_connection_success(monkeypatch):
    _fake_completion(monkeypatch, fail=False)
    provider = prov.provider_by_name("OpenAI")
    result = prov.test_connection(provider, "sk-test", "https://api.openai.com/v1", "gpt-4o-mini")
    assert result.ok is True
    assert result.status == prov.STATUS_CONNECTED


def test_test_connection_missing_key(monkeypatch, capsys):
    provider = prov.provider_by_name("OpenAI")
    result = prov.test_connection(provider, None, "https://api.openai.com/v1", "gpt-4o-mini")
    assert result.ok is False
    assert result.status == prov.STATUS_AUTH_FAILED


def test_test_connection_missing_model(monkeypatch):
    provider = prov.provider_by_name("Anthropic")
    result = prov.test_connection(provider, "sk-x", "https://api.anthropic.com", "  ")
    assert result.ok is False
    assert result.status == prov.STATUS_MODEL_UNAVAILABLE


@pytest.mark.parametrize(
    ("exc_cls", "expected"),
    [
        (litellm.AuthenticationError, prov.STATUS_AUTH_FAILED),
        (litellm.NotFoundError, prov.STATUS_MODEL_UNAVAILABLE),
        (litellm.RateLimitError, prov.STATUS_RATE_LIMITED),
        (litellm.APIConnectionError, prov.STATUS_NETWORK_ERROR),
        (litellm.Timeout, prov.STATUS_NETWORK_ERROR),
        (litellm.BadRequestError, prov.STATUS_MODEL_UNAVAILABLE),
    ],
)
def test_test_connection_error_classification(monkeypatch, exc_cls, expected):
    long_key = "sk-0123456789abcdef0123456789abcdef123456"
    _fake_completion(
        monkeypatch,
        exc=lambda: exc_cls(message=f"boom {long_key}", llm_provider="openai", model="gpt"),
    )
    provider = prov.provider_by_name("OpenAI")
    result = prov.test_connection(provider, long_key, "https://api.openai.com/v1", "gpt")
    assert result.ok is False
    assert result.status == expected
    assert long_key not in result.message  # key is redacted


def test_test_connection_custom_passes_model_verbatim(monkeypatch):
    custom = prov.provider_by_name("Custom OpenAI-compatible")
    seen = {}

    def _fake(**kwargs):
        seen.update(kwargs)
        raise litellm.NotFoundError(message="no route", llm_provider="openai", model="llama")

    monkeypatch.setattr(litellm, "completion", _fake)
    result = prov.test_connection(custom, "sk-x", "http://localhost:11434/v1", "llama3")
    assert result.ok is False
    assert result.status == prov.STATUS_MODEL_UNAVAILABLE
    # the model id is passed verbatim (no prefix) and the base URL is forwarded
    assert seen["model"] == "llama3"
    assert seen["api_base"] == "http://localhost:11434/v1"


def test_validate_connection():
    from kinetic_sdk.cli.tui.connect_screen import validate_connection

    openai = prov.provider_by_name("OpenAI")
    custom = prov.provider_by_name("Custom OpenAI-compatible")
    assert validate_connection(openai, "sk-x", "https://api.openai.com/v1", "gpt") is None
    assert validate_connection(openai, "sk-x", "url", "") == "Model is required"
    assert validate_connection(custom, "sk-x", "", "llama") == "Base URL is required for a custom provider"
    assert validate_connection(custom, "sk-x", "http://x", "") == "Model is required for a custom provider"
    assert validate_connection(custom, "sk-x", "http://x", "llama") is None


def test_infer_provider():
    from kinetic_sdk.cli.tui.connect_screen import infer_provider

    assert infer_provider("anthropic/claude-haiku", "") == "Anthropic"
    assert infer_provider("", "https://openrouter.ai/api/v1") == "OpenRouter"
    assert infer_provider("gemini/gemini-1.5", "") == "Google Gemini"
    assert infer_provider("gpt-4o", "") == "OpenAI"
    assert infer_provider("", "https://api.openai.com/v1") == "OpenAI"
