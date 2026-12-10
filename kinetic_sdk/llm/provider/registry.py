"""Provider registry: deterministic, thread-safe adapter lookup.

Not a global service locator — an application creates its own
:class:`ProviderRegistry`, registers the adapters it wants, and resolves
:class:`~kinetic_sdk.llm.provider.base.Provider` instances from configs.
Registration order has no effect on resolution (identity is the adapter's
``provider_id``), duplicate registration is rejected unless ``replace=True``,
and unknown providers / models error loudly with actionable messages.
"""

from __future__ import annotations

import threading
from typing import Any

from kinetic_sdk.llm.provider.base import (
    Provider,
    ProviderAdapter,
    ProviderError,
)
from kinetic_sdk.llm.provider.model import ProviderConfig, SecretResolver


class ProviderRegistryError(ProviderError):
    """Unknown provider / duplicate registration / resolution failure."""


class ProviderRegistry:
    """Map ``provider_id`` -> :class:`ProviderAdapter` and build providers."""

    def __init__(self) -> None:
        self._adapters: dict[str, ProviderAdapter] = {}
        self._alias: dict[str, str] = {}
        self._lock = threading.Lock()

    # --- registration ---------------------------------------------------

    def register(
        self,
        adapter: ProviderAdapter,
        *,
        provider_id: str | None = None,
        aliases: tuple[str, ...] = (),
        replace: bool = False,
    ) -> None:
        """Register an adapter under its own id (optionally aliases).

        Raises :class:`ProviderRegistryError` on duplicate registration unless
        ``replace=True``.
        """
        pid = provider_id or adapter.provider_id
        if not pid:
            raise ProviderRegistryError("cannot register an adapter without a provider_id")
        with self._lock:
            if pid in self._adapters and not replace:
                raise ProviderRegistryError(
                    f"adapter for provider {pid!r} is already registered "
                    "(pass replace=True to override)"
                )
            self._adapters[pid] = adapter
            for alias in aliases:
                self._alias[alias] = pid

    def unregister(self, provider_id: str) -> None:
        with self._lock:
            self._adapters.pop(provider_id, None)
            self._alias = {k: v for k, v in self._alias.items() if v != provider_id}

    def is_registered(self, provider_id: str) -> bool:
        with self._lock:
            return self._resolve_locked(provider_id) is not None

    def list_registered(self) -> list[str]:
        with self._lock:
            return list(self._adapters)

    # --- resolution -----------------------------------------------------

    def _resolve_locked(self, provider_id: str) -> str | None:
        if provider_id in self._adapters:
            return provider_id
        return self._alias.get(provider_id)

    def resolve_adapter(self, provider_id: str) -> ProviderAdapter:
        with self._lock:
            pid = self._resolve_locked(provider_id)
            if pid is None:
                raise ProviderRegistryError(
                    f"unknown provider {provider_id!r}; registered: "
                    f"{sorted(self._adapters) or '(none)'}"
                )
            return self._adapters[pid]

    def is_model_supported(self, provider_id: str, model: str | None) -> bool:
        """Whether this adapter *claim* can cover a model.

        Adapters that don't constrain models return ``True``; catalog-aware
        adapters check their model table. Default: adapter knows no list, so it
        accepts any model string (the model catalog is the authority when used).
        """
        adapter = self.resolve_adapter(provider_id)
        supported = getattr(adapter, "supported_models", None)
        if model is None or not supported:
            return True
        return model in supported

    def check_capability(
        self, provider_id: str, capability: str
    ) -> bool:
        """Best-effort capability gate on an adapter's declared default skill."""
        adapter = self.resolve_adapter(provider_id)
        flags = {
            "streaming": lambda c: c.supports_streaming,
            "tool_calling": lambda c: c.supports_tool_calling,
            "vision": lambda c: c.supports_vision,
            "reasoning": lambda c: c.supports_reasoning,
            "structured_output": lambda c: c.supports_structured_output,
        }
        checker = flags.get(capability)
        if checker is None:
            raise ProviderRegistryError(f"unknown capability {capability!r}")
        return checker(adapter.default_capabilities)

    # --- building --------------------------------------------------------

    def build(
        self,
        config: ProviderConfig,
        *,
        catalog: Any = None,
        resolver: SecretResolver | None = None,
    ) -> Provider:
        """Validate *config* and build a composed :class:`Provider`."""
        adapter = self.resolve_adapter(config.provider_id)
        # Model resolution against the catalog gives an early, clear failure.
        if catalog is not None and config.model:
            catalog.get(config.provider_id, config.model)  # may raise ModelCatalogError
        return Provider(adapter, config, catalog=catalog, resolver=resolver)

    def __len__(self) -> int:
        with self._lock:
            return len(self._adapters)


#: Ships the built-in adapters into a fresh registry (idempotent, safe).
def default_registry(replace: bool = False) -> ProviderRegistry:
    """A registry pre-loaded with the built-in adapters.

    Idempotent and safe: importing this function does not bind anything at
    module scope, so optional adapter deps stay lazy (the LiteLLM adapter
    imports nothing until a client is built with it).
    """
    from kinetic_sdk.llm.provider.adapters.litellm import LiteLLMAdapter
    from kinetic_sdk.llm.provider.adapters.openai_compatible import (
        OpenAICompatibleAdapter,
    )

    registry = ProviderRegistry()
    registry.register(OpenAICompatibleAdapter(), replace=replace)
    # LiteLLM covers Anthropic/Gemini/OpenAI and hundreds of others through
    # model strings; no implicit aliases are added so a user wanting "openai"
    # explicitly opts into the provider_id they mean.
    registry.register(LiteLLMAdapter(), replace=replace)
    return registry