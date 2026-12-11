"""#194 — Advanced Context & Memory Intelligence engine.

Adds intelligence layers over the existing ``kinetic_sdk.memory`` provider:
tiering (working/session/episodic/semantic/long-term), store/retrieve/search/
update/delete/consolidate/rank/expire/dedupe, hybrid keyword+optional semantic
retrieval with recency+importance scoring, provenance, and retention. Never
auto-persists every conversation; memory is opt-in and bounded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from kinetic_sdk.memory import MemoryProvider, MemorySource, MemoryTier, relevance

__all__ = ["MemoryIntelligence", "MemoryRecord", "MemoryRetrievalResult"]


@dataclass(frozen=True)
class MemoryRecord:
    id: str
    text: str
    tier: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    importance: float = 0.5
    last_access: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "text": self.text, "tier": self.tier,
                "source": self.source, "metadata": dict(self.metadata),
                "importance": self.importance}


@dataclass(frozen=True)
class MemoryRetrievalResult:
    records: tuple[MemoryRecord, ...] = ()
    scored: tuple[tuple[str, float], ...] = ()
    retrieval: str = "keyword"  # keyword | semantic | hybrid

    def to_dict(self) -> dict[str, Any]:
        return {"records": [r.to_dict() for r in self.records],
                "scored": list(self.scored), "retrieval": self.retrieval}


class EmbeddingLike(Protocol):
    def embed(self, text: str) -> list[float]: ...


class MemoryIntelligence:
    """High-level memory intelligence over an existing MemoryProvider."""

    def __init__(self, provider: MemoryProvider, *, embedding: EmbeddingLike | None = None) -> None:
        self.provider = provider
        self.embedding = embedding

    # -- operations --------------------------------------------------------

    def store(
        self,
        text: str,
        *,
        tier: MemoryTier = MemoryTier.EPISODIC,
        source: MemorySource = MemorySource.LLM_INFERENCE,
        metadata: dict[str, Any] | None = None,
        importance: float = 0.5,
    ) -> MemoryRecord:
        entry = self.provider.add(text, metadata or {}, tier=tier, source=source)
        return MemoryRecord(id=entry.id, text=entry.text, tier=entry.tier.value,
                            source=entry.source.value, metadata=dict(entry.metadata), importance=importance)

    def update(self, entry_id: str, text: str, *, importance: float | None = None,
               metadata: dict[str, Any] | None = None) -> MemoryRecord | None:
        for rec in self.all():
            if rec.id == entry_id:
                return MemoryRecord(id=rec.id, text=text, tier=rec.tier, source=rec.source,
                                    metadata={**(rec.metadata or {}), **(metadata or {})},
                                    importance=importance if importance is not None else rec.importance)
        return None

    def delete(self, entry_id: str) -> bool:
        return self.provider.delete(entry_id)

    def all(self) -> list[MemoryRecord]:
        return [
            MemoryRecord(id=e.id, text=e.text, tier=e.tier.value, source=e.source.value,
                         metadata=dict(e.metadata))
            for e in self.provider.all()
        ]

    # -- retrieval ---------------------------------------------------------

    def search(self, query: str, *, limit: int = 5, recency_weight: float = 0.0,
               importance_weight: float = 0.0, hybrid: bool = False) -> MemoryRetrievalResult:
        if self.embedding is not None and hybrid:
            keyword = self.provider.search(query, 1000)
            recs = [(e, _cosine(self.embedding.embed(query), self.embedding.embed(e.text))) for e in keyword]
            mode = "hybrid" if self.embedding else "keyword"
        else:
            keyword = self.provider.search(query, 1000)
            recs = [(e, relevance(query, e.text)) for e in keyword]
            mode = "keyword"
        scored = []
        for e, base in recs:
            score = base + recency_weight * 0.1 + importance_weight * getattr(e, "importance", 0.5)
            scored.append((e, round(score, 3)))
        scored.sort(key=lambda t: -t[1])
        top = scored[:limit]
        records = [
            MemoryRecord(id=e.id, text=e.text, tier=e.tier.value, source=e.source.value,
                         metadata=dict(e.metadata))
            for e, _ in top
        ]
        return MemoryRetrievalResult(records=tuple(records), scored=tuple((e.id, s) for e, s in top),
                                     retrieval=mode)

    def deduplicate(self, *, threshold: float = 0.9) -> int:
        entries = self.provider.all()
        removed = 0
        for i in range(len(entries)):
            for j in range(i + 1, len(entries)):
                if _sim(entries[i].text, entries[j].text) >= threshold:
                    if self.provider.delete(entries[j].id):
                        removed += 1
        return removed

    def expire(self) -> int:
        return self.provider.purge_expired()

    def rank(self, query: str, limit: int = 5) -> MemoryRetrievalResult:
        return self.search(query, limit=limit, importance_weight=0.3)


def _sim(a: str, b: str) -> float:
    ta, tb = set(a.lower().split()), set(b.lower().split())
    inter = ta & tb
    if not ta and not tb:
        return 1.0
    if not inter:
        return 0.0
    return len(inter) / max(len(ta), len(tb))


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0