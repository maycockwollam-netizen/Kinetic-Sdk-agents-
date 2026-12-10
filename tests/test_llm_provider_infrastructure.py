"""Provider Infrastructure tests (PR #184).

Contract models, registry, model catalog, lifecycle, native OpenAI-compatible
adapter (via a deterministic fake server), conformance suite, LiteLLM interop
(mocked litellm), and the custom-provider extension point. No network, no API
keys in the default path.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from kinetic_sdk.llm.capabilities import LLMModelCapabilities
from kinetic_sdk.llm.provider import (
    LiteLLMAdapter,
    ModelCatalog,
    ModelCatalogError,
    ModelInfo,
    OpenAICompatibleAdapter,
    OpenAICompatibleClient,
    ProviderAdapter,
    ProviderConfig,
    ProviderConfigurationError,
    ProviderConformanceSuite,
    ProviderCredentials,
    ProviderEndpoint,
    ProviderLifecycle,
    ProviderRegistry,
    ProviderRegistryError,
    default_registry,
)
from kinetic_sdk.llm.provider.conformance import FakeOpenAIServer
from kinetic_sdk.secret.value import SecretValue


def _openai_config(model: str = "gpt-4o", *, key: str = "sk-test", **endpoint_kw: object) -> ProviderConfig:
    return ProviderConfig(
        provider_id="openai_compatible",
        model=model,
        endpoint=ProviderEndpoint(base_url=endpoint_kw.pop("base_url", "http://localhost:1234"), **endpoint_kw),
        credentials=ProviderCredentials(api_key=SecretValue(key)),
    )


def _make_client(server: FakeOpenAIServer) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(model="gpt-4o", base_url="http://localhost:1234", transport=server)


# --------------------------------------------------------------------------- #
# Contract models
# --------------------------------------------------------------------------- #


def test_endpoint_rejects_plaintext_egress_to_non_loopback() -> None:
    ok = ProviderEndpoint(base_url="http://localhost:8080").validate()
    assert ok == []
    bad = ProviderEndpoint(base_url="http://example.com").validate()
    assert bad  # plaintext to a non-loopback host is rejected


def test_endpoint_requires_absolute_http() -> None:
    with pytest.raises(ValueError):
        ProviderEndpoint(base_url="not a url")
    with pytest.raises(ValueError):
        ProviderEndpoint(base_url="file:///tmp/x")


def test_credentials_never_serialise_the_secret() -> None:
    creds = ProviderCredentials(api_key=SecretValue("sk-verysecret"))
    d = creds.to_dict()
    assert d["has_api_key"] is True
    assert "sk-verysecret" not in str(d)
    assert "api_key" not in d  # only flags/names, never the value
    # Resolution reveals only at request-build time.
    header = creds.authorization_header(None)
    assert header is not None
    assert header[1] == "Bearer sk-verysecret"  # revealed here, used immediately


def test_credentials_conflict_rejected() -> None:
    with pytest.raises(ValueError):
        ProviderCredentials(api_key=SecretValue("a"), oauth_token=SecretValue("b"))


def test_credentials_to_dict_never_leaks_resolved_env() -> None:
    creds = ProviderCredentials(api_key_from="OPENAI_KEY")
    assert creds.to_dict()["has_api_key"] is True
    assert creds.resolved_value(lambda name: "resolved-secret" if name == "OPENAI_KEY" else None) is not None


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #


def test_default_registry_registers_builtins() -> None:
    reg = default_registry()
    assert reg.list_registered() == ["openai_compatible", "litellm"]
    assert reg.resolve_adapter("openai_compatible") is reg.resolve_adapter("openai_compatible")
    assert reg.resolve_adapter("litellm").display_name


def test_registry_rejects_duplicate_and_unknown() -> None:
    reg = ProviderRegistry()
    reg.register(OpenAICompatibleAdapter())
    with pytest.raises(ProviderRegistryError):
        reg.register(OpenAICompatibleAdapter())
    reg.register(OpenAICompatibleAdapter(), replace=True)  # explicit override OK
    with pytest.raises(ProviderRegistryError, match="unknown provider"):
        reg.resolve_adapter("nope")


def test_registry_build_validates_config() -> None:
    reg = default_registry()
    with pytest.raises(ProviderConfigurationError, match="endpoint"):
        reg.build(ProviderConfig(provider_id="openai_compatible", model="gpt-4o"))


# --------------------------------------------------------------------------- #
# Model catalog
# --------------------------------------------------------------------------- #


def test_catalog_add_get_override_and_not_found() -> None:
    cat = ModelCatalog()
    cat.add(ModelInfo(provider_id="openai_compatible", model="gpt-4o", context_window=128000,
                      supports_vision=True, supports_tool_calling=True))
    assert cat.get("openai_compatible", "gpt-4o").context_window == 128000
    assert cat.capabilities_for("openai_compatible", "gpt-4o").supports_vision is True
    # explicit user override
    cat.override("openai_compatible", "gpt-4o", supports_vision=False)
    assert cat.capabilities_for("openai_compatible", "gpt-4o").supports_vision is False
    with pytest.raises(ModelCatalogError, match="unknown model"):
        cat.get("openai_compatible", "no-such-model")
    with pytest.raises(ModelCatalogError, match="already registered"):
        cat.add(ModelInfo(provider_id="openai_compatible", model="gpt-4o"))


def test_catalog_validation() -> None:
    with pytest.raises(ModelCatalogError):
        ModelInfo(provider_id="p", model="m", context_window=-1)


# --------------------------------------------------------------------------- #
# Provider + lifecycle
# --------------------------------------------------------------------------- #


def test_provider_build_and_client() -> None:
    reg = default_registry()
    prov = reg.build(_openai_config())
    assert prov.status.value == "uninitialized"
    prov.initialize()
    assert prov.status.value == "ready"
    assert isinstance(prov.client, OpenAICompatibleClient)
    # explicit user capabilities take precedence in metadata_for
    config = _openai_config()
    config = ProviderConfig(provider_id="openai_compatible", model="gpt-4o",
                            endpoint=ProviderEndpoint(base_url="http://localhost:1234"),
                            capabilities=LLMModelCapabilities(supports_vision=True))
    prov2 = reg.build(config)
    assert prov2.capabilities.supports_vision is True


def test_provider_close_releases() -> None:
    reg = default_registry()
    prov = reg.build(_openai_config())
    prov.initialize()
    prov.close()
    assert prov.status.value == "closed"


def test_lifecycle_one_bad_provider_does_not_block_others() -> None:
    class _Failing(ProviderAdapter):
        provider_id = "failing"
        default_capabilities = LLMModelCapabilities()
        def build_client(self, config, *, resolver=None):  # type: ignore[override]
            raise RuntimeError("init exploded")

    reg = ProviderRegistry()
    reg.register(OpenAICompatibleAdapter())
    reg.register(_Failing())
    good = reg.build(_openai_config())
    bad = reg.build(ProviderConfig(provider_id="failing", model="x",
                                   endpoint=ProviderEndpoint(base_url="http://localhost:1234")))
    lifecycle = ProviderLifecycle([good, bad])
    failures = lifecycle.initialize_all()
    assert list(failures) == ["failing"]
    # The good provider is fully usable after the bad one failed.
    assert good.status.value == "ready"
    assert isinstance(good.client, OpenAICompatibleClient)


# --------------------------------------------------------------------------- #
# Native adapter behaviour (fake server) + conformance
# --------------------------------------------------------------------------- #


def test_openai_client_chat_and_tool_normalization() -> None:
    server = FakeOpenAIServer()
    client = _make_client(server)
    assert client.chat([{"role": "user", "content": "hi"}], system="be brief").content == "hello world"
    resp = client.chat([{"role": "user", "content": "go"}],
                       tools=[{"name": "echo", "description": "e",
                               "input_schema": {"type": "object", "properties": {"m": {"type": "string"}}}}])
    assert resp.tool_calls[0].name == "echo"
    assert resp.tool_calls[0].arguments == {"message": "hi"}
    assert resp.stop_reason == "tool_use"
    assert resp.usage.get("input_tokens") == 8


def test_openai_client_error_mapping() -> None:
    server = FakeOpenAIServer()
    client = _make_client(server)
    from kinetic_sdk.llm.errors import LLMError, is_retryable_error

    server.respond_error(429)
    with pytest.raises(LLMError) as info:
        client.chat([{"role": "user", "content": "x"}])
    assert is_retryable_error(info.value) is True

    server.respond_error(401)
    with pytest.raises(LLMError) as info:
        client.chat([{"role": "user", "content": "x"}])
    assert is_retryable_error(info.value) is False


def test_openai_client_streaming() -> None:
    server = FakeOpenAIServer()
    client = _make_client(server)
    events = list(client.chat_stream([{"role": "user", "content": "x"}]))
    texts = [e.delta for e in events if e.type == "text"]
    assert "".join(texts) == "Hello"
    done = [e for e in events if e.type == "done"][-1]
    assert done.delta.content == "Hello"
    assert done.delta.usage.get("input_tokens") == 4


def test_provider_conformance_suite_passes_for_native_adapter() -> None:
    suite = ProviderConformanceSuite(
        _make_client,
        capabilities=LLMModelCapabilities(supports_tool_calling=True, supports_streaming=True),
    )
    report = suite.run(fatal=True)
    assert report.ok, report.results
    assert report.passed == 6


# --------------------------------------------------------------------------- #
# LiteLLM interop
# --------------------------------------------------------------------------- #


def _litellm_config() -> ProviderConfig:
    return ProviderConfig(
        provider_id="litellm", model="openai/gpt-4o",
        endpoint=ProviderEndpoint(base_url="https://example.com"),
        credentials=ProviderCredentials(api_key=SecretValue("sk-test")),
    )


def test_litellm_adapter_requires_model() -> None:
    adapter = LiteLLMAdapter()
    assert adapter.validate_config(ProviderConfig(provider_id="litellm", model=None))
    assert adapter.validate_config(_litellm_config()) == []


def test_litellm_provider_interop(monkeypatch) -> None:
    import types

    def fake_completion(**kwargs):
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(
                message=types.SimpleNamespace(content="litellm-ok", tool_calls=None),
                finish_reason="stop")],
            usage=types.SimpleNamespace(prompt_tokens=5, completion_tokens=3),
        )

    import litellm as _litellm
    monkeypatch.setattr(_litellm, "completion", fake_completion)

    reg = default_registry()
    prov = reg.build(_litellm_config())
    prov.initialize()
    client = prov.client
    assert client.chat([{"role": "user", "content": "hi"}]).content == "litellm-ok"


# --------------------------------------------------------------------------- #
# Custom provider extension point
# --------------------------------------------------------------------------- #


def test_custom_provider_example_runs() -> None:
    result = subprocess.run(
        [sys.executable, "examples/custom_provider.py"],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "CONFORMANCE_OK" in result.stdout