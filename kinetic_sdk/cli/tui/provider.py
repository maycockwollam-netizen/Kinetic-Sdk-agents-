"""Provider catalog + connection tester used by the ``/connect`` TUI.

This is a thin presentation adapter over :mod:`kinetic_sdk.provider` — the
SDK-level provider catalog, metadata and connection tester. It keeps the
historical names (:class:`ProviderInfo`, ``PROVIDER_NAMES``,
:func:`test_connection`, ``STATUS_*``) so existing tests/callers are
unchanged, while the canonical logic lives in one place.
"""

from __future__ import annotations

from dataclasses import dataclass

from kinetic_sdk.provider import PROVIDERS as _SDK_PROVIDERS
from kinetic_sdk.provider.catalog import provider_spec
from kinetic_sdk.provider.connection import (
    STATUS_AUTH_FAILED,
    STATUS_CONNECTED,
    STATUS_MODEL_UNAVAILABLE,
    STATUS_NETWORK_ERROR,
    STATUS_NOT_TESTED,
    STATUS_RATE_LIMITED,
    STATUS_TESTING,
    ConnectionResult,
)
from kinetic_sdk.provider.connection import (
    test_connection as _test_connection,
)

CONNECT_TIMEOUT = 20


@dataclass(frozen=True)
class ProviderInfo:
    """One selectable provider (display metadata, backed by the SDK catalog)."""

    name: str
    model_prefix: str
    default_base_url: str
    default_model: str
    hint: str = ""


def _build_provider_info() -> tuple[ProviderInfo, ...]:
    infos = []
    for spec in _SDK_PROVIDERS:
        infos.append(
            ProviderInfo(
                name=spec.name,
                model_prefix=spec.litellm_prefix,
                default_base_url=spec.default_base_url,
                default_model=spec.default_model_hint,
                hint=spec.note,
            )
        )
    return tuple(infos)


PROVIDERS: tuple[ProviderInfo, ...] = _build_provider_info()

PROVIDER_NAMES: tuple[str, ...] = tuple(p.name for p in PROVIDERS)


def provider_by_name(name: str | None) -> ProviderInfo | None:
    if not name:
        return None
    lower = name.strip().lower()
    for provider in PROVIDERS:
        if provider.name.lower() == lower:
            return provider
    return None


def to_litellm_model(provider: ProviderInfo, model: str) -> str:
    """Build the full LiteLLM model string for a provider/model pair."""
    model = (model or "").strip()
    if not model:
        return ""
    return f"{provider.model_prefix}{model}"


def test_connection(
    provider: ProviderInfo,
    api_key: str | None,
    base_url: str,
    model: str,
    timeout: int = CONNECT_TIMEOUT,
) -> ConnectionResult:
    """Delegate to the SDK connection tester (canonical implementation)."""
    spec = provider_spec(provider.name)
    if spec is None:  # pragma: no cover - catalog and spec are in sync
        return ConnectionResult("Provider unavailable", f"unsupported provider {provider.name!r}")
    return _test_connection(spec, api_key, base_url, model, timeout=timeout)


# Re-exported for backward compatibility with the CLI tests.
__all__ = [
    "CONNECT_TIMEOUT",
    "ConnectionResult",
    "PROVIDER_NAMES",
    "PROVIDERS",
    "ProviderInfo",
    "STATUS_AUTH_FAILED",
    "STATUS_CONNECTED",
    "STATUS_MODEL_UNAVAILABLE",
    "STATUS_NETWORK_ERROR",
    "STATUS_NOT_TESTED",
    "STATUS_RATE_LIMITED",
    "STATUS_TESTING",
    "provider_by_name",
    "test_connection",
    "to_litellm_model",
]