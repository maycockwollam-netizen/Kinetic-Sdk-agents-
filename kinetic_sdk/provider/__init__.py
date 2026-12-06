"""Provider Manager 2.0: catalog, model discovery, profiles, connection test.

This package is *configuration + discovery* intelligence for the LLM runtime.
It deliberately builds on top of (never replaces) the existing abstraction:

* Runtime calls still flow through
  :class:`~kinetic_sdk.llm.client.LiteLLMClient`.
* Profile/fallback persistence reuses
  :class:`~kinetic_sdk.llm.registry.LLMProfile` /
  :class:`~kinetic_sdk.llm.registry.FallbackLLMClient`.
* Secrets come from :mod:`kinetic_sdk.secret` (or the CLI secret store).
* Provider base-URL safety reuses
  :func:`kinetic_sdk.web.tool.assert_public_settable` (SSRF guard).
"""

from kinetic_sdk.provider.catalog import (
    PROVIDERS,
    ModelInfo,
    ProviderSpec,
    discover_models,
    parse_models_response,
    provider_names,
    provider_spec,
)
from kinetic_sdk.provider.connection import (
    STATUS_AUTH_FAILED,
    STATUS_CONNECTED,
    STATUS_MODEL_UNAVAILABLE,
    STATUS_NETWORK_ERROR,
    STATUS_NOT_TESTED,
    STATUS_RATE_LIMITED,
    STATUS_TESTING,
    ConnectionResult,
    test_connection,
    to_litellm_model,
)
from kinetic_sdk.provider.manager import ProviderManager
from kinetic_sdk.provider.profiles import (
    ProfileManager,
    ProfileStore,
    ProviderProfile,
)

__all__ = [
    "PROVIDERS",
    "ConnectionResult",
    "ModelInfo",
    "ProfileManager",
    "ProfileStore",
    "ProviderManager",
    "ProviderProfile",
    "ProviderSpec",
    "STATUS_AUTH_FAILED",
    "STATUS_CONNECTED",
    "STATUS_MODEL_UNAVAILABLE",
    "STATUS_NETWORK_ERROR",
    "STATUS_NOT_TESTED",
    "STATUS_RATE_LIMITED",
    "STATUS_TESTING",
    "discover_models",
    "parse_models_response",
    "provider_names",
    "provider_spec",
    "test_connection",
    "to_litellm_model",
]