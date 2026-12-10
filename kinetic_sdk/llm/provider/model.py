"""Provider contract value objects (LLM Provider Infrastructure, PR #184).

Provider-neutral, secret-safe configuration and metadata types for the
provider layer. They intentionally REUSE the PR #182 contract types instead of
duplicating them:

* ``ProviderCapabilities`` is an alias of
  :class:`~kinetic_sdk.llm.capabilities.LLMModelCapabilities`.
* ``ProviderMetadata`` is an alias of
  :class:`~kinetic_sdk.llm.capabilities.LLMProviderMetadata`.

None of these objects ever holds a plaintext secret in a serialisable form:
:class:`ProviderCredentials.to_dict` returns only ``has_api_key`` booleans and
key *names*, never the secret value. Provider-specific implementations must
build the actual HTTP header/authorization at request time by revealing the
:class:`~kinetic_sdk.secret.value.SecretValue` directly into the request (the
same discipline the base ``LiteLLMClient`` follows).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping
from urllib.parse import urlparse

from kinetic_sdk.llm.capabilities import (
    LLMModelCapabilities as ProviderCapabilities,
)
from kinetic_sdk.llm.capabilities import (
    LLMProviderMetadata as ProviderMetadata,
)
from kinetic_sdk.secret.value import SecretValue

__all__ = [
    "ProviderCapabilities",
    "ProviderCredentials",
    "ProviderEndpoint",
    "ProviderMetadata",
    "ProviderStatus",
]

#: How a credential value is provided: an explicit value or a resolvable key.
SecretResolver = Callable[[str], str | None]


def _is_loopback(host: str) -> bool:
    return host in ("localhost", "127.0.0.1", "::1", "0.0.0.0")


class ProviderStatus(str, Enum):
    """Lifecycle state of a :class:`Provider` instance."""

    UNINITIALIZED = "uninitialized"
    VALIDATING = "validating"
    READY = "ready"
    ERROR = "error"
    CLOSED = "closed"


@dataclass(frozen=True)
class ProviderEndpoint:
    """Where and how to reach a provider.

    ``base_url`` must be an absolute http(s) URL. Security rules applied at
    :meth:`validate`:

    * non-loopback hosts must use ``https`` (no plaintext egress);
    * ``api_version`` / ``extra_headers`` are forwarded verbatim; headers may
      carry only NON-secret values (put secrets in :class:`ProviderCredentials`,
      never in ``extra_headers``).
    """

    base_url: str
    api_version: str | None = None
    extra_headers: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        parsed = urlparse(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(
                f"ProviderEndpoint.base_url must be an absolute http(s) URL, got {self.base_url!r}"
            )

    def validate(self, *, allow_insecure: bool = False) -> list[str]:
        """Return a list of configuration problems (empty when OK)."""
        errors: list[str] = []
        parsed = urlparse(self.base_url)
        if parsed.scheme == "http" and not _is_loopback(parsed.hostname or ""):
            if not allow_insecure:
                errors.append(
                    "plaintext http endpoint is only allowed for loopback hosts; "
                    f"{self.base_url!r} uses http to a non-loopback host"
                )
        return errors

    def url(self, path: str) -> str:
        base = self.base_url.rstrip("/")
        prefix = f"/{self.api_version}" if self.api_version else ""
        return f"{base}{prefix}/{path.lstrip('/')}"


@dataclass(frozen=True)
class ProviderCredentials:
    """Secret-safe credential holder with provider isolation.

    Exactly one of *api_key* / *oauth_token* may be set; ``api_key_from`` names
    a source resolvable with a :class:`SecretResolver` (e.g. an env var name).
    Serialisation (``to_dict``) NEVER contains a secret — only flags and names.
    """

    api_key: SecretValue | None = None
    api_key_from: str | None = None
    oauth_token: SecretValue | None = None
    oauth_token_from: str | None = None
    api_key_header: str = "Authorization"
    api_key_scheme: str = "Bearer"

    def __post_init__(self) -> None:
        if self.api_key is not None and self.oauth_token is not None:
            raise ValueError("ProviderCredentials: cannot set both api_key and oauth_token")

    def resolved_value(self, resolver: SecretResolver | None) -> SecretValue | None:
        """Resolve the effective secret value (explicit value wins)."""
        if self.api_key is not None:
            return self.api_key
        if self.oauth_token is not None:
            return self.oauth_token
        name = self.api_key_from or self.oauth_token_from
        if name and resolver is not None:
            value = resolver(name)
            if value is not None:
                return SecretValue(value)
        return None

    def has_value(self, resolver: SecretResolver | None) -> bool:
        return self.resolved_value(resolver) is not None

    def authorization_header(self, resolver: SecretResolver | None) -> tuple[str, str] | None:
        secret = self.resolved_value(resolver)
        if secret is None:
            return None
        value = secret.reveal()
        if self.oauth_token is not None or self.oauth_token_from:
            return (self.api_key_header, value)
        return (self.api_key_header, f"{self.api_key_scheme} {value}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_api_key": self.api_key is not None or self.api_key_from is not None,
            "has_oauth_token": self.oauth_token is not None or self.oauth_token_from is not None,
            "api_key_from": self.api_key_from,
            "oauth_token_from": self.oauth_token_from,
            "api_key_header": self.api_key_header,
            "api_key_scheme": self.api_key_scheme,
        }


@dataclass(frozen=True)
class ProviderConfig:
    """Complete configuration to construct and run one provider.

    ``params`` carries model-level kwargs (temperature, max_tokens, ...).
    ``model`` is optional when the adapter/catalog can resolve a default.
    ``metadata`` / ``capabilities`` are explicit user overrides that take
    precedence over catalog heuristics (first-class, per section 5).
    """

    provider_id: str
    model: str | None = None
    endpoint: ProviderEndpoint | None = None
    credentials: ProviderCredentials | None = None
    params: Mapping[str, Any] = field(default_factory=dict)
    timeout: float | None = None
    max_retries: int = 0
    capabilities: ProviderCapabilities | None = None
    metadata: ProviderMetadata | None = None
    options: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        creds = self.credentials.to_dict() if self.credentials is not None else None
        ep = {
            "base_url": self.endpoint.base_url if self.endpoint else None,
            "api_version": self.endpoint.api_version if self.endpoint else None,
        }
        return {
            "provider_id": self.provider_id,
            "model": self.model,
            "endpoint": ep,
            "credentials": creds,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
            "params": dict(self.params),
        }


def snake_to_upper_header(name: str) -> str:
    """Convert a Python-ish name to a header-ish form (e.g. ``retry_after``)."""
    return re.sub(r"(?<!^)(?=[A-Z])", "-", name).replace("_", "-").upper()