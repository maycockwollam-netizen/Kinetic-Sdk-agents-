"""Tests for the Provider Manager 2.0 package (catalog/discovery/profiles)."""

from __future__ import annotations

import json

import pytest

from kinetic_sdk.llm.registry import LLMProfile
from kinetic_sdk.provider import (
    ProfileStore,
    ProviderManager,
    provider_names,
    provider_spec,
)
from kinetic_sdk.provider.catalog import (
    build_discovery_request,
    discover_models,
    parse_models_response,
)
from kinetic_sdk.provider.catalog import (
    provider_spec as _pspec,
)
from kinetic_sdk.secret import DictSecretProvider, SecretRegistry


def test_catalog_includes_new_providers_and_excludes_meta():
    names = provider_names()
    for expected in ("OpenAI", "Anthropic", "Google Gemini", "DeepSeek", "OpenRouter",
                     "Mistral", "xAI", "Qwen", "Custom OpenAI-compatible"):
        assert expected in names, expected
    # Meta has no official public inference endpoint — never advertised.
    assert "Meta" not in names
    assert provider_spec("mistral").litellm_prefix == "mistral/"
    assert provider_spec("xAI").litellm_prefix == "xai/"
    assert provider_spec(None) is None


def test_discovery_request_building():
    openai = _pspec("OpenAI")
    url, headers = build_discovery_request(openai, "sk-x", "https://api.openai.com/v1")
    assert url == "https://api.openai.com/v1/models"
    assert headers["Authorization"] == "Bearer sk-x"

    anth = _pspec("Anthropic")
    url, headers = build_discovery_request(anth, "sk-x", "")
    assert url == "https://api.anthropic.com/v1/models"
    assert headers["x-api-key"] == "sk-x"

    gemini = _pspec("Google Gemini")
    url, headers = build_discovery_request(gemini, "sk-x", "")
    assert url.startswith("https://generativelanguage.googleapis.com/v1beta/models?key=sk-x")
    assert headers == {}

    custom = _pspec("Custom OpenAI-compatible")
    with pytest.raises(ValueError):
        build_discovery_request(custom, "sk-x", "")


@pytest.mark.parametrize(
    ("spec_name", "payload", "expected"),
    [
        ("OpenAI", {"data": [{"id": "gpt-4o", "context_window": 128000, "tool_calling": True}]}, [("gpt-4o", 128000, True)]),
        ("Anthropic", {"data": [{"id": "claude-haiku", "display_name": "Claude Haiku"}]}, [("anthropic/claude-haiku", None, None)]),
        ("Google Gemini", {"models": [{"name": "models/gemini-1.5-flash"}]}, [("gemini/gemini-1.5-flash", None, None)]),
        ("OpenAI", {}, []),
    ],
)
def test_parse_models_response(spec_name, payload, expected):
    spec = _pspec(spec_name)
    models = parse_models_response(spec, payload, timestamp="t")
    got = [(m.id, m.context_window, m.tool_calling) for m in models]
    assert got == expected


def _fetcher(payload, status=200):
    body = json.dumps(payload).encode() if isinstance(payload, dict) else payload

    def _f(url, headers):
        return (status, body)
    return _f


def test_discover_models_ok():
    spec = _pspec("OpenAI")
    result = discover_models(
        spec, "sk-x", "https://api.openai.com/v1",
        fetcher=_fetcher({"data": [{"id": "gpt-4o"}, {"id": "gpt-4o-mini", "context_window": 128000}]}),
    )
    assert result.status == 200
    assert [m.id for m in result.models] == ["gpt-4o", "gpt-4o-mini"]
    assert result.models[1].context_window == 128000
    assert all(m.source == "discovery" for m in result.models)


@pytest.mark.parametrize(
    ("status", "needle"),
    [(401, "authentication"), (404, "not found"), (429, "rate limit")],
)
def test_discover_models_status_errors(status, needle):
    spec = _pspec("OpenAI")
    result = discover_models(spec, "sk-x", "https://api.openai.com/v1", fetcher=_fetcher({}, status=status))
    assert result.error is not None and needle in result.error.lower()
    assert result.models == []


def test_discover_models_redacts_key():
    spec = _pspec("OpenAI")
    long_key = "sk-0123456789abcdef0123456789abcdef123456"
    def _boom(url, headers):
        raise RuntimeError(f"boom {long_key}")
    result = discover_models(spec, long_key, "https://api.openai.com/v1", fetcher=_boom)
    assert long_key not in result.error


def test_discover_models_missing_key_and_bad_json():
    spec = _pspec("OpenAI")
    result = discover_models(spec, "", "https://api.openai.com/v1", fetcher=lambda u, h: (200, b"{not json"))
    assert result.error is not None  # validation happens before fetch
    result2 = discover_models(spec, "sk-x", "https://api.openai.com/v1", fetcher=lambda u, h: (200, b"{not json"))
    assert "invalid" in result2.error.lower()


def test_discover_models_ssrf_rejects_private_base_url(monkeypatch):
    import kinetic_sdk.provider.catalog as cat

    calls = {"made": 0}

    def _no_net(url, headers, timeout):
        calls["made"] += 1
        raise AssertionError("must not reach the network")

    monkeypatch.setattr(cat, "_default_fetch", _no_net)
    spec = _pspec("Custom OpenAI-compatible")
    # No fetcher injected -> the SSRF guard runs and rejects a private host
    # BEFORE any network attempt.
    result = discover_models(spec, "sk-x", "http://127.0.0.1:8080/v1")
    assert calls["made"] == 0
    assert result.error is not None
    assert "private" in result.error.lower() or "refus" in result.error.lower()


def test_profiles_roundtrip(tmp_path):
    store = ProfileStore(str(tmp_path / "profiles.json"))
    manager = ProviderManager(store)
    profile = manager.add_profile("work", "OpenAI", "gpt-4o", favorite=True, is_default=True)
    assert profile.secret_ref == "provider.work.api_key"
    assert manager.profiles.default().name == "work"

    manager2 = ProviderManager(ProfileStore(str(tmp_path / "profiles.json")))
    assert manager2.profiles.all()[0].name == "work"
    assert manager2.profiles.all()[0].favorite is True


def test_profiles_default_and_favorite(tmp_path):
    manager = ProviderManager(ProfileStore(str(tmp_path / "p.json")))
    manager.add_profile("a", "OpenAI", "gpt-4o", is_default=True)
    manager.add_profile("b", "Anthropic", "claude-haiku")
    assert manager.profiles.default().name == "a"
    manager.profiles.set_default("b")
    assert manager.profiles.default().name == "b"
    manager.profiles.set_favorite("a", True)
    assert [p.name for p in manager.profiles.favorites()] == ["a"]
    assert manager.profiles.remove("b") is True
    assert manager.profiles.default().name == "a"


def test_profiles_custom_requires_base_url(tmp_path):
    manager = ProviderManager(ProfileStore(str(tmp_path / "p.json")))
    with pytest.raises(ValueError):
        manager.add_profile("c", "Custom OpenAI-compatible", "llama3")
    p = manager.add_profile("c", "Custom OpenAI-compatible", "llama3", api_base="http://example.com/v1")
    assert p.api_base == "http://example.com/v1"


def test_unknown_provider_rejected(tmp_path):
    manager = ProviderManager(ProfileStore(str(tmp_path / "p.json")))
    with pytest.raises(ValueError):
        manager.add_profile("x", "Meta", "llama")


def test_to_llm_profile_mapping(tmp_path):
    manager = ProviderManager(ProfileStore(str(tmp_path / "p.json")))
    p = manager.add_profile("work", "OpenAI", "gpt-4o", api_base="https://api.openai.com/v1")
    llm = manager.to_llm_profile(p)
    assert isinstance(llm, LLMProfile)
    assert llm.model == "gpt-4o"
    assert llm.api_base == "https://api.openai.com/v1"
    assert llm.secret_key == "provider.work.api_key"
    assert llm.name == "work"


def test_resolve_api_key_via_secret_registry(tmp_path):
    registry = SecretRegistry([DictSecretProvider({"provider.work.api_key": "sk-secret-value"})])
    manager = ProviderManager(ProfileStore(str(tmp_path / "p.json")), secrets=registry)
    p = manager.add_profile("work", "OpenAI", "gpt-4o")
    assert manager.resolve_api_key(p) == "sk-secret-value"
    # explicit key wins
    assert manager.resolve_api_key(p, "provided") == "provided"


def test_discover_via_manager(tmp_path):
    manager = ProviderManager(ProfileStore(str(tmp_path / "p.json")))
    p = manager.add_profile("work", "OpenAI", "gpt-4o")

    def _f(url, headers):
        return (200, json.dumps({"data": [{"id": "gpt-4o"}]}).encode())
    result = manager.discover(p, api_key="sk-x", fetcher=_f)
    assert [m.id for m in result.models] == ["gpt-4o"]
