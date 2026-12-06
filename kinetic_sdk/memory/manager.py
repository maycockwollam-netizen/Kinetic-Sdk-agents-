"""MemoryManager — a user-facing facade over the existing memory providers.

The SDK already has tiered, scoped, TTL-aware providers
(:mod:`kinetic_sdk.memory`). This thin manager layers the common developer
workflow on top: remember with an explicit scope (project / session), recall
only *relevant, non-expired* entries, and inspect/export/forget — without
replacing the providers.

Safety: nothing is auto-saved; recall filters by relevance > 0 so unrelated
memory never pollutes context; scope isolates project vs session memory.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kinetic_sdk.memory.provider import (
    MemoryEntry,
    MemoryProvider,
    MemorySource,
    MemoryTier,
    is_expired,
    relevance,
)

DEFAULT_TIERS = frozenset({MemoryTier.PERSISTENT, MemoryTier.EPISODIC})


@dataclass
class MemoryManager:
    """Scope-aware facade over one :class:`MemoryProvider`."""

    provider: MemoryProvider
    #: Default scope merged onto every operation (e.g. project + session ids).
    context: dict[str, str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.context is None:
            self.context = {}

    def scoped(self, **scope: str) -> "MemoryManager":
        """Return a new manager with *scope* merged into the current context."""
        return MemoryManager(self.provider, {**self.context, **scope})

    def remember(
        self,
        text: str,
        *,
        tier: MemoryTier = MemoryTier.PERSISTENT,
        source: MemorySource = MemorySource.UNKNOWN,
        ttl_seconds: float | None = None,
        **scope: str,
    ) -> MemoryEntry:
        """Store *text* under the merged scope, with optional TTL.

        Scope keys are stored at the top level of metadata so the provider's
        :func:`~kinetic_sdk.memory.provider.matches_scope` can filter them.
        """
        merged = {**self.context, **scope}
        return self.provider.add(
            text,
            metadata={**merged, "scope": merged},
            tier=tier,
            source=source,
            ttl_seconds=ttl_seconds,
        )

    def recall(self, query: str, *, k: int = 5, **scope: str) -> list[MemoryEntry]:
        """Relevant, non-expired entries for *query* under the merged scope.

        Entries with zero relevance are excluded so unrelated memory cannot
        leak into context. Expired entries are never returned.
        """
        merged = {**self.context, **scope}
        entries = self.provider.search(
            query, limit=k * 3, tiers=set(DEFAULT_TIERS), scope=merged
        )
        ranked = [
            (relevance(query, e.text), e)
            for e in entries
            if not is_expired(e) and relevance(query, e.text) > 0
        ]
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return [entry for _score, entry in ranked[:k]]

    def all(self, *, include_expired: bool = False, **scope: str) -> list[MemoryEntry]:
        merged = {**self.context, **scope}
        entries = self.provider.all(scope=merged, include_expired=include_expired)
        return entries if include_expired else [e for e in entries if not is_expired(e)]

    def forget(self, entry_id: str) -> bool:
        return self.provider.delete(entry_id)

    def purge_expired(self) -> int:
        return self.provider.purge_expired()

    def inspect(self, *, include_expired: bool = False, **scope: str) -> list[dict[str, Any]]:
        """Non-secret metadata view (id, tier, source, scope, created/expiry)."""
        out = []
        for entry in self.all(include_expired=include_expired, **scope):
            out.append(
                {
                    "id": entry.id,
                    "tier": entry.tier.value,
                    "source": entry.source.value,
                    "created_at": entry.created_at,
                    "expires_at": entry.expires_at,
                    "scope": entry.metadata.get("scope", {}),
                    "preview": entry.text[:80],
                }
            )
        return out

    def export(self, path: str | Path, *, include_expired: bool = False, **scope: str) -> int:
        """Write all matching entries as a JSON array; returns the count."""
        payload = [
            {
                "id": entry.id,
                "text": entry.text,
                "metadata": entry.metadata,
                "created_at": entry.created_at,
                "tier": entry.tier.value,
                "source": entry.source.value,
                "expires_at": entry.expires_at,
            }
            for entry in self.all(include_expired=include_expired, **scope)
        ]
        Path(path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return len(payload)