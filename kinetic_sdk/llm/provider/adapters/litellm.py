"""LiteLLM-generic provider adapter.

``provider_id="litellm"``. This is an UPGRADE of the existing
:class:`~kinetic_sdk.llm.client.LiteLLMClient` into the provider contract — NOT
a second backend. ``litellm`` stays optional + lazily imported (only at
``build_client``), and the adapter never lets LiteLLM types leak into the
conversation contract (the client already normalises to ``LLMResponse``).

Reaching a specific provider through LiteLLM is just a model string + optional
``api_base``: e.g. ``"anthropic/claude-..."``, ``"openai/gpt-..."``,
``"gemini/gemini-..."``. This is how the PR covers Anthropic / Gemini natively
without re-implementing their SDKs.
"""

from __future__ import annotations

from typing import Any

from kinetic_sdk.llm.capabilities import model_capabilities
from kinetic_sdk.llm.client import LLMClient
from kinetic_sdk.llm.provider.base import ProviderAdapter, ProviderBuildError
from kinetic_sdk.llm.provider.model import (
    ProviderCapabilities,
    ProviderConfig,
    ProviderMetadata,
    SecretResolver,
)


class LiteLLMAdapter(ProviderAdapter):
    provider_id = "litellm"
    version = "1"
    display_name = "LiteLLM (multi-provider generic)"
    default_capabilities = ProviderCapabilities(
        supports_streaming=True,
        supports_tool_calling=True,
    )

    def validate_config(self, config: ProviderConfig) -> list[str]:
        errors = super().validate_config(config)
        if config.model is None:
            errors.append("litellm requires a model")
        return errors

    def build_client(
        self, config: ProviderConfig, *, resolver: SecretResolver | None = None
    ) -> LLMClient:
        from kinetic_sdk.llm.client import LiteLLMClient

        credentials = config.credentials
        api_key: Any = None
        if credentials is not None:
            resolved = credentials.resolved_value(resolver)
            if resolved is not None:
                api_key = resolved  # SecretValue; LiteLLMClient stores it safely
        api_base = config.endpoint.base_url if config.endpoint else None
        try:
            return LiteLLMClient(
                model=config.model or "",
                api_key=api_key,
                api_base=api_base,
                max_tokens=int(config.params.get("max_tokens", 4096)),
                timeout=config.timeout,
                max_retries=config.max_retries,
            )
        except ImportError as exc:
            raise ProviderBuildError(
                "LiteLLMAdapter requires the optional 'litellm' package. "
                "Install it with: pip install kinetic-agent-sdk[llm]"
            ) from exc

    def capabilities_for(self, config: ProviderConfig, *, catalog: Any = None) -> ProviderCapabilities:
        if config.capabilities is not None:
            return config.capabilities
        if catalog is not None and config.model:
            caps = catalog.capabilities_for(self.provider_id, config.model)
            if caps is not None:
                return caps
        return model_capabilities(config.model or "")

    def metadata_for(self, config: ProviderConfig, *, catalog: Any = None) -> ProviderMetadata:
        if config.metadata is not None:
            return config.metadata
        return ProviderMetadata(model=config.model or "", provider=self.provider_id)