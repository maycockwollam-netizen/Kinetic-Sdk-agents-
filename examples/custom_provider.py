"""Custom provider example (LLM Provider Infrastructure, PR #184).

Demonstrates the extension point: a third-party developer adds a new provider
("acme-translator") WITHOUT touching KINETIC internals — write a subclass of
:class:`~kinetic_sdk.llm.provider.ProviderAdapter` (or reuse a native client),
register it on their own :class:`ProviderRegistry`, configure, build, run the
shared conformance battery. Run this file directly:

    python examples/custom_provider.py

It prints ``CONFORMANCE_OK`` when the custom adapter passes the shared checks.
The backend is the deterministic fake server (no network, no API key).
"""

from __future__ import annotations

from typing import Any

from kinetic_sdk.llm.capabilities import LLMModelCapabilities
from kinetic_sdk.llm.provider import (
    OpenAICompatibleClient,
    ProviderAdapter,
    ProviderConfig,
    ProviderConformanceSuite,
    ProviderCredentials,
    ProviderEndpoint,
    ProviderRegistry,
)
from kinetic_sdk.llm.provider.conformance import FakeOpenAIServer
from kinetic_sdk.secret.value import SecretValue


class AcmeTranslatorAdapter(ProviderAdapter):
    """A fictional "Acme Translate" provider on the OpenAI wire.

    The only provider-specific things it owns are its identity + config rules
    + how to build a conversation client (here reusing the native
    OpenAI-compatible client pointed at the Acme base URL). Nothing in the
    Agent Engine, Reliability layer or Registry knows about Acme.
    """

    provider_id = "acme-translator"
    version = "1"
    display_name = "Acme Translator (custom example)"
    default_capabilities = LLMModelCapabilities(
        supports_streaming=True,
        supports_tool_calling=True,
    )

    def validate_config(self, config: ProviderConfig) -> list[str]:
        errors = super().validate_config(config)
        if config.endpoint is None:
            errors.append("acme-translator requires an endpoint")
        if config.model is None:
            errors.append("acme-translator requires a model")
        return errors

    def build_client(self, config: ProviderConfig, *, resolver: Any = None) -> Any:
        assert config.endpoint is not None
        # Credentials resolve to a SecretValue at build time; the client reveals
        # it only when it assembles the HTTP request (never in logs/metadata).
        api_key = config.credentials.resolved_value(resolver) if config.credentials else None
        return OpenAICompatibleClient(
            model=config.model or "acme-translate-v2",
            base_url=config.endpoint.base_url,
            api_key=api_key,
            # The fake server in this example ignores auth, so no key needed.
            timeout=config.timeout,
        )


def main() -> int:
    registry = ProviderRegistry()
    registry.register(AcmeTranslatorAdapter())

    config = ProviderConfig(
        provider_id="acme-translator",
        model="acme-translate-v2",
        endpoint=ProviderEndpoint(base_url="http://localhost:9999"),  # loopback, test only
        credentials=ProviderCredentials(api_key=SecretValue("sk-acme")),
    )
    provider = registry.build(config)
    provider.initialize()
    print(f"provider status = {provider.status.value}, client = {type(provider.client).__name__}")

    def factory(server: FakeOpenAIServer):  # type: ignore[no-untyped-def]
        # Point the custom adapter's client at a deterministic backend.
        from kinetic_sdk.llm.provider.registry import ProviderRegistry as Reg

        r = Reg()
        r.register(AcmeTranslatorAdapter())
        prov = r.build(ProviderConfig(
            provider_id="acme-translator",
            model="acme-translate-v2",
            endpoint=ProviderEndpoint(base_url="http://localhost:9999"),
        ))
        # Swap the built client's transport for the fake server to stay hermetic.
        client = prov._adapter.build_client(prov._config)
        client._transport = server  # type: ignore[attr-defined]
        return client

    suite = ProviderConformanceSuite(
        factory,
        capabilities=LLMModelCapabilities(supports_tool_calling=True, supports_streaming=True),
    )
    report = suite.run(fatal=True)
    print(f"conformance = {report.results}")
    if report.ok:
        print("CONFORMANCE_OK")
        return 0
    print("CONFORMANCE_FAILED")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())