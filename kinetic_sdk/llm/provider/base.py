"""Provider adapter contract + lifecycle + composed Provider facade.

The conversation-level contract stays :class:`~kinetic_sdk.llm.client.LLMClient`
(the exact thing the Agent loop and the Resilience wrappers consume). The
provider layer adds the *provider-level* contract on top of it:

* :class:`ProviderAdapter` — one per transport/provider family, declaring its
  identity, capabilities and how to turn a :class:`ProviderConfig` into a real
  conversation client (plus optional lifecycle hooks). Adapters are totally
  independent of the Agent Engine and the Reliability layer.
* :class:`Provider` — the composed, usable object: adapter + config (+ optional
  model catalog and secret resolver). It validates at construction, builds the
  client lazily, tracks lifecycle status, and only ever exposes secret-safe
  snapshots.
* :class:`ProviderLifecycle` — orchestrates several providers (init/close all,
  one bad provider never blocks the others, no unbounded background tasks).
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from typing import Any, Sequence

from kinetic_sdk.llm.client import AsyncLLMClient, LLMClient
from kinetic_sdk.llm.provider.model import (
    ProviderCapabilities,
    ProviderConfig,
    ProviderMetadata,
    ProviderStatus,
    SecretResolver,
)
from kinetic_sdk.llm.resilience import HealthSnapshot


class ProviderError(RuntimeError):
    """Base for provider-layer configuration / lifecycle failures."""


class ProviderConfigurationError(ProviderError, ValueError):
    """A :class:`ProviderConfig` failed validation for its adapter."""


class ProviderBuildError(ProviderError):
    """The adapter could not construct a usable client for the config."""


class ProviderAdapter(ABC):
    """Contract every transport adapter must satisfy.

    Adapters are dumb factories + declarative metadata: they hold no global
    state, so registration order never matters and they are trivially
    thread-safe (they create clients per config).
    """

    #: Stable identifier used in :class:`ProviderConfig.provider_id` (and the
    #: registry). Lowercase, hyphenated.
    provider_id: str = ""
    version: str = "1"
    display_name: str = ""

    #: A conservative claim of what this adapter family can do when the model
    #: is unknown; refined per-config by ``capabilities_for``.
    default_capabilities: ProviderCapabilities = ProviderCapabilities()

    def validate_config(self, config: ProviderConfig) -> list[str]:
        """Return problems with *config* (empty list = valid).

        Subclasses extend; the base checks a few universal invariants.
        """
        errors: list[str] = []
        if not self.provider_id:
            errors.append("adapter has no provider_id")
        if config.provider_id != self.provider_id:
            errors.append(
                f"config provider_id {config.provider_id!r} does not match adapter {self.provider_id!r}"
            )
        if config.credentials is not None and config.endpoint is not None:
            errors.extend(config.endpoint.validate())
        return errors

    @abstractmethod
    def build_client(self, config: ProviderConfig, *, resolver: SecretResolver | None = None) -> Any:
        """Construct a conversation-level client for *config*.

        Must be a :class:`~kinetic_sdk.llm.client.LLMClient` for sync use; an
        adapter may also return an :class:`~kinetic_sdk.llm.client.AsyncLLMClient`
        when ``build_async_client`` is overridden.
        """

    def build_async_client(
        self, config: ProviderConfig, *, resolver: SecretResolver | None = None
    ) -> AsyncLLMClient | None:
        """Native async client, or ``None`` to fall back to a thread bridge.

        Returning ``None`` makes :meth:`Provider.async_client` wrap the sync
        client in :class:`~kinetic_sdk.llm.async_client.SyncToAsyncLLMClient`.
        """
        return None

    def capabilities_for(
        self,
        config: ProviderConfig,
        *,
        catalog: Any = None,
    ) -> ProviderCapabilities:
        """Effective capabilities for a config (explicit override wins)."""
        if config.capabilities is not None:
            return config.capabilities
        if catalog is not None and config.model:
            caps = catalog.capabilities_for(self.provider_id, config.model)
            if caps is not None:
                return caps
        return self.default_capabilities

    def metadata_for(
        self,
        config: ProviderConfig,
        *,
        catalog: Any = None,
    ) -> ProviderMetadata:
        if config.metadata is not None:
            return config.metadata
        if catalog is not None and config.model:
            meta = catalog.metadata_for(self.provider_id, config.model)
            if meta is not None:
                return meta
        return ProviderMetadata(model=config.model or "", provider=self.provider_id)

    def initialize(self, config: ProviderConfig) -> None:
        """Optional adapter-level setup (default no-op)."""

    def close(self) -> None:
        """Optional adapter-level cleanup (default no-op)."""

    def __repr__(self) -> str:
        return f"<{type(self).__name__} provider_id={self.provider_id!r} version={self.version}>"


class Provider:
    """Composed, usable provider: adapter + config + catalog/resolver.

    Validates eagerly (fail fast on a bad config), builds its conversation
    client lazily (so no resource is created until first use), and guarantees
    its metadata/capabilities are consistent and secret-safe.
    """

    def __init__(
        self,
        adapter: ProviderAdapter,
        config: ProviderConfig,
        *,
        catalog: Any = None,
        resolver: SecretResolver | None = None,
    ) -> None:
        self._adapter = adapter
        self._config = config
        self._catalog = catalog
        self._resolver = resolver
        self._lock = threading.Lock()
        self._status = ProviderStatus.UNINITIALIZED
        self._client: Any = None
        self._client_async: Any = None
        self._init_errors: list[str] = adapter.validate_config(config)
        if self._init_errors:
            self._status = ProviderStatus.ERROR
            raise ProviderConfigurationError(
                "invalid provider config for "
                f"{adapter.provider_id}: {'; '.join(self._init_errors)}"
            )

    # --- identity & metadata ------------------------------------------

    @property
    def provider_id(self) -> str:
        return self._adapter.provider_id

    @property
    def model(self) -> str:
        return self._config.model or ""

    @property
    def status(self) -> ProviderStatus:
        return self._status

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._adapter.capabilities_for(self._config, catalog=self._catalog)

    @property
    def metadata(self) -> ProviderMetadata:
        return self._adapter.metadata_for(self._config, catalog=self._catalog)

    def config_snapshot(self) -> dict[str, Any]:
        return self._config.to_dict()

    # --- lifecycle -----------------------------------------------------

    def initialize(self) -> None:
        """Validate + build the conversation client (idempotent)."""
        with self._lock:
            if self._status is ProviderStatus.READY or self._status is ProviderStatus.VALIDATING:
                return
            self._status = ProviderStatus.VALIDATING
            try:
                self._adapter.initialize(self._config)
                self._client = self._adapter.build_client(
                    self._config, resolver=self._resolver
                )
                if self._client is None:
                    raise ProviderBuildError(
                        f"adapter {self._adapter.provider_id} built no client"
                    )
                self._status = ProviderStatus.READY
            except Exception as exc:  # noqa: BLE001 - surface as lifecycle error
                self._status = ProviderStatus.ERROR
                if isinstance(exc, ProviderBuildError):
                    raise
                raise ProviderBuildError(
                    f"provider {self._adapter.provider_id} failed to initialize: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

    @property
    def client(self) -> LLMClient:
        if self._status is not ProviderStatus.READY:
            self.initialize()
        assert self._client is not None
        return self._client

    @property
    def async_client(self) -> AsyncLLMClient:
        if self._status is not ProviderStatus.READY:
            self.initialize()
        with self._lock:
            if self._client_async is None:
                async_built = self._adapter.build_async_client(
                    self._config, resolver=self._resolver
                )
                if async_built is not None:
                    self._client_async = async_built
                else:
                    from kinetic_sdk.llm.async_client import SyncToAsyncLLMClient

                    self._client_async = SyncToAsyncLLMClient(self._client)
            return self._client_async

    def health(self) -> HealthSnapshot:
        """Read-only health snapshot (no network probe; counters only)."""
        from kinetic_sdk.llm.resilience import ProviderHealthTracker, ProviderKey

        tracker = getattr(self._adapter, "_health_tracker", None)
        if tracker is None:
            tracker = ProviderHealthTracker()
            self._adapter._health_tracker = tracker  # type: ignore[attr-defined]
        return tracker.snapshot(
            ProviderKey(provider=self.provider_id, model=self.model),
            circuit_state=None,
        )

    def close(self) -> None:
        with self._lock:
            self._adapter.close()
            self._client = None
            self._client_async = None
            self._status = ProviderStatus.CLOSED


class ProviderLifecycle:
    """Lifecycle orchestration across several :class:`Provider` instances.

    ``initialize_all`` returns per-provider errors instead of raising at the
    first failure — one broken provider never blocks the others.
    """

    def __init__(self, providers: Sequence[Provider]) -> None:
        self.providers = list(providers)

    def initialize_all(self) -> dict[str, str]:
        """Initialize every provider; return {provider_id: error} for failures."""
        failures: dict[str, str] = {}
        for provider in self.providers:
            try:
                provider.initialize()
            except Exception as exc:  # noqa: BLE001 - isolate per provider
                failures[provider.provider_id] = f"{type(exc).__name__}: {exc}"
        return failures

    def close_all(self) -> dict[str, str]:
        failures: dict[str, str] = {}
        for provider in self.providers:
            try:
                provider.close()
            except Exception as exc:  # noqa: BLE001 - isolate per provider
                failures[provider.provider_id] = f"{type(exc).__name__}: {exc}"
        return failures

    def healthy(self) -> dict[str, bool]:
        return {
            p.provider_id: p.status.value in ("ready", "closed")
            for p in self.providers
        }