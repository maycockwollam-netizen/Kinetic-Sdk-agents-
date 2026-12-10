"""Extension-ready model catalog (LLM Provider Infrastructure, PR #184).

Holds authoritative, application-owned model metadata keyed by
``(provider_id, model)``. It is deliberately NOT shipped pre-populated: model
truth belongs to an operator's fleet, and the PR #182
:func:`~kinetic_sdk.llm.capabilities.model_capabilities` heuristic is the
runtime fallback for capabilities when no catalog entry exists (so we never
"guess" precise production values we cannot verify).

Key guarantees:

* explicit user overrides replace an existing entry (never silently guess);
* a model that is not in the catalog raises :class:`ModelCatalogError` with a
  clear, actionable message (no silent fall-through for `get`);
* ``capabilities_for`` / ``metadata_for`` return ``None`` for unknown models so
  adapters fall back to their conservative defaults / the heuristic;
* thread-safe; no service-locator; the catalog is just data + lookups.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field, replace
from typing import Any, Iterable

from kinetic_sdk.llm.capabilities import (
    LLMModelCapabilities as ProviderCapabilities,
)
from kinetic_sdk.llm.capabilities import (
    LLMProviderMetadata as ProviderMetadata,
)


class ModelCatalogError(KeyError):
    """Unknown model / invalid catalog entry."""


@dataclass(frozen=True)
class ModelInfo:
    """One authoritative model entry in the catalog."""

    provider_id: str
    model: str
    display_name: str = ""
    context_window: int | None = None
    max_output_tokens: int | None = None
    input_modalities: frozenset[str] = field(default_factory=frozenset)
    output_modalities: frozenset[str] = field(default_factory=frozenset)
    supports_streaming: bool = True
    supports_tool_calling: bool = True
    supports_structured_output: bool = False
    supports_reasoning: bool = False
    supports_vision: bool = False
    status: str = "active"  # active | preview | deprecated | retired
    deprecated: bool = False
    pricing: dict[str, float] = field(default_factory=dict)
    revision: int = 1
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.provider_id or not self.model:
            raise ModelCatalogError("catalog entries require provider_id and model")
        if self.context_window is not None and self.context_window <= 0:
            raise ModelCatalogError(f"{self.provider_id}/{self.model}: context_window must be > 0")
        if self.max_output_tokens is not None and self.max_output_tokens <= 0:
            raise ModelCatalogError(
                f"{self.provider_id}/{self.model}: max_output_tokens must be > 0"
            )

    def to_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            supports_streaming=self.supports_streaming,
            supports_tool_calling=self.supports_tool_calling,
            supports_vision=self.supports_vision,
            supports_reasoning=self.supports_reasoning,
            supports_structured_output=self.supports_structured_output,
            context_window=self.context_window,
            max_output_tokens=self.max_output_tokens,
            input_modalities=self.input_modalities,
        )

    def to_metadata(self) -> ProviderMetadata:
        return ProviderMetadata(
            model=self.model,
            provider=self.provider_id,
            extra={
                "display_name": self.display_name,
                "status": self.status,
                "deprecated": self.deprecated,
                "pricing": self.pricing,
                "revision": self.revision,
            },
        )


class ModelCatalog:
    """Thread-safe, keyed store of :class:`ModelInfo` entries."""

    def __init__(self, entries: Iterable[ModelInfo] = ()) -> None:
        self._entries: dict[tuple[str, str], ModelInfo] = {}
        self._lock = threading.RLock()
        for entry in entries:
            self.add(entry)

    def add(self, entry: ModelInfo, *, replace: bool = False) -> None:
        """Insert or (with ``replace=True``) override an entry."""
        if not replace:
            with self._lock:
                if (entry.provider_id, entry.model) in self._entries:
                    raise ModelCatalogError(
                        f"model {entry.model!r} for provider {entry.provider_id!r} already "
                        "registered (pass replace=True to override)"
                    )
        with self._lock:
            self._entries[(entry.provider_id, entry.model)] = entry

    def override(
        self,
        provider_id: str,
        model: str,
        **changes: Any,
    ) -> ModelInfo:
        """Apply *changes* to an existing entry (explicit user override)."""
        with self._lock:
            current = self._entries.get((provider_id, model))
            if current is None:
                raise ModelCatalogError(f"unknown model {model!r} for provider {provider_id!r}")
            updated = replace(current, **changes)
            self._entries[(provider_id, model)] = updated
            return updated

    def get(self, provider_id: str, model: str) -> ModelInfo:
        """Return the entry or raise :class:`ModelCatalogError` (no guessing)."""
        with self._lock:
            entry = self._entries.get((provider_id, model))
        if entry is None:
            known = self.known_models(provider_id)
            hint = f" known={sorted(known) or '(none)'}" if known is not None else ""
            raise ModelCatalogError(
                f"unknown model {model!r} for provider {provider_id!r}{hint}. Add a "
                "ModelInfo to the ModelCatalog or override capabilities explicitly."
            )
        return entry

    def capabilities_for(self, provider_id: str, model: str) -> ProviderCapabilities | None:
        with self._lock:
            entry = self._entries.get((provider_id, model))
        return entry.to_capabilities() if entry is not None else None

    def metadata_for(self, provider_id: str, model: str) -> ProviderMetadata | None:
        with self._lock:
            entry = self._entries.get((provider_id, model))
        return entry.to_metadata() if entry is not None else None

    def known_models(self, provider_id: str) -> list[str]:
        with self._lock:
            return sorted(m for (p, m) in self._entries if p == provider_id)

    def all(self) -> list[ModelInfo]:
        with self._lock:
            return list(self._entries.values())

    def __contains__(self, key: tuple[str, str]) -> bool:
        with self._lock:
            return key in self._entries