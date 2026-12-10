"""LLM Provider Infrastructure (PR #184).

A provider-independent layer on top of the conversation-oriented
:class:`~kinetic_sdk.llm.client.LLMClient`. It manages provider adapters, their
config/credentials/endpoints, a model catalog, lifecycle orchestration and a
shared conformance battery — WITHOUT ever leaking into the Agent Engine or the
Reliability layer (both consume plain ``LLMClient`` / ``AsyncLLMClient``).

Public surface:

* Contract — :class:`ProviderConfig`, :class:`ProviderEndpoint`,
  :class:`ProviderCredentials`, ``ProviderCapabilities``/``ProviderMetadata``
  (aliases of the PR #182 types), :class:`ProviderStatus`.
* Adapter layer — :class:`ProviderAdapter`, :class:`Provider`,
  :class:`ProviderLifecycle`.
* Registry — :class:`ProviderRegistry`, :func:`default_registry`.
* Catalog — :class:`ModelCatalog`, :class:`ModelInfo`.
* Native adapters — :class:`OpenAICompatibleAdapter`,
  :class:`OpenAICompatibleClient`, :class:`LiteLLMAdapter`.
* Conformance — :class:`ProviderConformanceSuite`, :class:`FakeOpenAIServer`.
"""

from kinetic_sdk.llm.provider.adapters import (
    LiteLLMAdapter,
    OpenAICompatibleAdapter,
    OpenAICompatibleClient,
)
from kinetic_sdk.llm.provider.base import (
    Provider,
    ProviderAdapter,
    ProviderBuildError,
    ProviderConfigurationError,
    ProviderError,
    ProviderLifecycle,
)
from kinetic_sdk.llm.provider.catalog import (
    ModelCatalog,
    ModelCatalogError,
    ModelInfo,
)
from kinetic_sdk.llm.provider.conformance import (
    ConformanceReport,
    FakeOpenAIServer,
    ProviderConformanceSuite,
)
from kinetic_sdk.llm.provider.model import (
    ProviderCapabilities,
    ProviderConfig,
    ProviderCredentials,
    ProviderEndpoint,
    ProviderMetadata,
    ProviderStatus,
    SecretResolver,
)
from kinetic_sdk.llm.provider.registry import (
    ProviderRegistry,
    ProviderRegistryError,
    default_registry,
)

__all__ = [
    "ConformanceReport",
    "FakeOpenAIServer",
    "LiteLLMAdapter",
    "ModelCatalog",
    "ModelCatalogError",
    "ModelInfo",
    "OpenAICompatibleAdapter",
    "OpenAICompatibleClient",
    "Provider",
    "ProviderAdapter",
    "ProviderBuildError",
    "ProviderCapabilities",
    "ProviderConfig",
    "ProviderConformanceSuite",
    "ProviderConfigurationError",
    "ProviderCredentials",
    "ProviderEndpoint",
    "ProviderError",
    "ProviderLifecycle",
    "ProviderMetadata",
    "ProviderRegistry",
    "ProviderRegistryError",
    "ProviderStatus",
    "SecretResolver",
    "default_registry",
]