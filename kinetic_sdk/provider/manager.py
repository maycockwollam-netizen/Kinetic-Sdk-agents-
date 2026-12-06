"""ProviderManager — the orchestrator behind provider setup + routing.

Glues the catalog (specs + discovery), the profile store (named profiles +
favourites/default) and the secret layer together. Produces the runtime
artefacts (an :class:`~kinetic_sdk.llm.registry.LLMProfile` for the existing
``LLMRegistry``) without ever touching ``litellm`` directly here — that stays
in :mod:`kinetic_sdk.llm` and the connection tester.
"""

from __future__ import annotations

from typing import Any

from kinetic_sdk.llm.registry import LLMProfile
from kinetic_sdk.provider.catalog import (
    DiscoveryResult,
    ProviderSpec,
    discover_models,
    provider_spec,
)
from kinetic_sdk.provider.connection import ConnectionResult, test_connection
from kinetic_sdk.provider.profiles import (
    ProfileManager,
    ProfileStore,
    ProviderProfile,
)


class ProviderManager:
    """High-level provider configuration + model-discovery facade."""

    def __init__(
        self,
        store: ProfileStore,
        secrets: Any = None,
        *,
        discover_fetcher: Any = None,
    ) -> None:
        self.store = store
        self.profiles = ProfileManager(store)
        self.secrets = secrets
        self._discover_fetcher = discover_fetcher

    # --- discovery ----------------------------------------------------------

    def discover(
        self,
        profile: ProviderProfile,
        api_key: str | None = None,
        *,
        fetcher: Any = None,
        allowed_hosts: tuple[str, ...] = (),
    ) -> DiscoveryResult:
        spec = self._spec(profile.provider)
        if spec is None:
            return DiscoveryResult(models=[], error=f"unsupported provider {profile.provider!r}")
        key = self.resolve_api_key(profile, api_key)
        if not key:
            return DiscoveryResult(models=[], error="API key is required to discover models")
        return discover_models(
            spec,
            key,
            profile.api_base or "",
            fetcher=fetcher or self._discover_fetcher,
            allowed_hosts=allowed_hosts,
        )

    # --- secrets -----------------------------------------------------------

    def resolve_api_key(self, profile: ProviderProfile, api_key: str | None = None) -> str | None:
        """Resolve a profile's key: explicit > secret registry > legacy api_key."""
        if api_key:
            return str(api_key)
        refs = [profile.secret_ref, "api_key"] if profile.secret_ref else ["api_key"]
        if self.secrets is not None:
            for ref in refs:
                try:
                    value = self.secrets.resolve(ref, required=False)
                except Exception:  # noqa: BLE001 - a missing provider is non-fatal
                    value = None
                if value is not None:
                    return value.reveal()
        return None

    # --- connection test ----------------------------------------------------

    def test(self, profile: ProviderProfile, api_key: str | None = None) -> ConnectionResult:
        spec = self._spec(profile.provider)
        if spec is None:
            return ConnectionResult(status="Provider unavailable", message=f"unsupported provider {profile.provider!r}")
        key = self.resolve_api_key(profile, api_key)
        return test_connection(spec, key, profile.api_base or "", profile.model)

    # --- profiles ----------------------------------------------------------

    def add_profile(
        self,
        name: str,
        provider: str,
        model: str,
        api_base: str | None = None,
        *,
        favorite: bool = False,
        is_default: bool = False,
        replace: bool = False,
    ) -> ProviderProfile:
        spec = self._spec(provider)
        if spec is None:
            raise ValueError(f"unsupported provider {provider!r}")
        if spec.requires_base_url and not (api_base or "").strip():
            raise ValueError("Custom OpenAI-compatible provider requires a Base URL")
        profile = ProviderProfile(
            name=name,
            provider=spec.name,
            model=(model or "").strip(),
            api_base=(api_base or "").strip() or None,
            favorite=favorite,
            is_default=is_default,
        )
        self.profiles.add(profile, replace=replace)
        return profile

    # --- runtime mapping ----------------------------------------------------

    def to_llm_profile(self, profile: ProviderProfile) -> LLMProfile:
        """Map onto the existing runtime profile (no key stored on it)."""
        return LLMProfile(
            name=profile.name,
            model=profile.model,
            api_base=profile.api_base,
            secret_key=profile.secret_ref,
        )

    @staticmethod
    def _spec(provider: str) -> ProviderSpec | None:
        return provider_spec(provider)