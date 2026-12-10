"""LLM package: provider-agnostic model client interface.

Public surface (all provider-neutral, no ``litellm`` types leak):

* Clients — :class:`~kinetic_sdk.llm.client.LLMClient`,
  :class:`~kinetic_sdk.llm.async_client.AsyncLiteLLMClient`,
  :class:`~kinetic_sdk.llm.async_client.SyncToAsyncLLMClient`.
* Contract — :class:`~kinetic_sdk.llm.models.LLMResponse`,
  :class:`~kinetic_sdk.llm.models.ToolCall`,
  :class:`~kinetic_sdk.llm.models.StreamEvent`.
* Registry/routing — :class:`~kinetic_sdk.llm.registry.LLMRegistry`,
  :class:`~kinetic_sdk.llm.registry.FallbackLLMClient`,
  :class:`~kinetic_sdk.llm.registry.LLMProfile`.
* Usage — :class:`~kinetic_sdk.llm.usage.UsageAccumulator`,
  :class:`~kinetic_sdk.llm.usage.UsageSnapshot`.
* Errors — :class:`~kinetic_sdk.llm.errors.LLMError` + subclasses,
  :func:`~kinetic_sdk.llm.errors.to_llm_error`.
* Capabilities — :class:`~kinetic_sdk.llm.capabilities.LLMModelCapabilities`,
  :class:`~kinetic_sdk.llm.capabilities.CapabilityRegistry`,
  :class:`~kinetic_sdk.llm.capabilities.LLMProviderMetadata`.
"""

from kinetic_sdk.llm.async_client import AsyncLiteLLMClient, SyncToAsyncLLMClient
from kinetic_sdk.llm.capabilities import (
    CapabilityRegistry,
    LLMModelCapabilities,
    LLMProviderMetadata,
    model_capabilities,
    provider_of_model,
)
from kinetic_sdk.llm.client import (
    AsyncLLMClient,
    LiteLLMClient,
    LLMClient,
    LLMResponse,
    ToolCall,
)
from kinetic_sdk.llm.errors import (
    AuthenticationError,
    ContentPolicyError,
    ContextWindowExceededError,
    InvalidRequestError,
    LLMConnectionError,
    LLMError,
    LLMPermissionError,
    LLMTimeoutError,
    ModelNotFoundError,
    ProviderUnavailableError,
    QuotaExceededError,
    RateLimitError,
    ResponseParsingError,
    StreamInterruptedError,
    UnsupportedCapabilityError,
    to_llm_error,
)
from kinetic_sdk.llm.registry import (
    FallbackLLMClient,
    LLMProfile,
    LLMRegistry,
    ProfileStore,
)
from kinetic_sdk.llm.usage import UsageAccumulator, UsageSnapshot

__all__ = [
    "AsyncLLMClient",
    "AsyncLiteLLMClient",
    "AuthenticationError",
    "CapabilityRegistry",
    "ContentPolicyError",
    "ContextWindowExceededError",
    "FallbackLLMClient",
    "InvalidRequestError",
    "LLMClient",
    "LLMConnectionError",
    "LLMError",
    "LLMModelCapabilities",
    "LLMPermissionError",
    "LLMProfile",
    "LLMProviderMetadata",
    "LLMRegistry",
    "LLMResponse",
    "LLMTimeoutError",
    "LiteLLMClient",
    "ModelNotFoundError",
    "ProfileStore",
    "ProviderUnavailableError",
    "QuotaExceededError",
    "RateLimitError",
    "ResponseParsingError",
    "StreamInterruptedError",
    "SyncToAsyncLLMClient",
    "ToolCall",
    "UnsupportedCapabilityError",
    "UsageAccumulator",
    "UsageSnapshot",
    "model_capabilities",
    "provider_of_model",
    "to_llm_error",
]
