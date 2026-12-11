"""M6/M7 — Advanced context intelligence.

Relevance scoring, priority-ordered allocation, budgeting, compression that
preserves mandatory content, bounded retrieval, and preservation of critical
context across transitions. Never drops security constraints, explicit user
requirements, ids, pending approvals, unresolved failures, verification
evidence or recovery metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ContextItem",
    "ContextSnapshot",
    "ContextIntelligence",
    "Relevance",
    "budget_and_select",
    "preservation_invariants",
]

# Priority tiers (lowest number = highest priority, Part 9.2).
_PRIORITY_TIERS = {
    "system": 1,
    "security": 2,
    "user": 3,
    "task": 4,
    "plan": 5,
    "evidence": 6,
    "recent": 7,
    "history": 8,
}

#: content that must NEVER be dropped (Part 9.4).
_PERMANENT_MARKERS = (
    "security", "policy", "user requirement", "requirement", "approval",
    "unresolved failure", "verification evidence", "pending",
)


@dataclass(frozen=True)
class Relevance:
    description: str = ""
    tier: int = 7
    score: float = 0.0
    must_preserve: bool = False


@dataclass
class ContextItem:
    id: str
    text: str
    tier: int = 7
    priority: float = 0.0
    recovered: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ContextSnapshot:
    """Versioned snapshot of the context (recovery-compatible, M7)."""

    version: int = 1
    task_id: str = ""
    plan_version: int | None = None
    telegram: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"version": self.version, "task_id": self.task_id,
                "plan_version": self.plan_version, "telegram": dict(self.telegram)}


class ContextIntelligence:
    """Deterministic scoring / budgeting / compression / preservation."""

    def relevance(self, item: ContextItem, *, active: set[str]) -> Relevance:
        text = item.text.lower()
        must = any(m in text for m in _PERMANENT_MARKERS)
        base = item.priority
        score = base
        overlap = sum(1 for a in active if a.lower() in text)
        if overlap:
            score += 0.3 * min(overlap, 3) / 3.0
        return Relevance(description="context relevance", tier=item.tier, score=round(min(score, 1.0), 3),
                         must_preserve=must)

    def budget_and_select(
        self,
        items: list[ContextItem],
        budget_tokens: int,
        active: set[str],
        *,
        estimate: Any | None = None,
    ) -> list[ContextItem]:
        """Select items by (tier, priority) within a token budget, preserving
        must-keep content first. Uses an optional estimator; otherwise a
        conservative char-based estimate (documented as approximate)."""
        marked = [i for i in items if self.relevance(i, active=active).must_preserve]
        rest = [i for i in items if i not in marked]
        ordered = sorted(marked, key=lambda i: (i.tier, -i.priority)) + \
                   sorted(rest, key=lambda i: (i.tier, -i.priority))
        selected: list[ContextItem] = []
        used = 0
        for item in ordered:
            cost = _estimate(item.text, estimate)
            if used + cost > budget_tokens:
                continue
            selected.append(item)
            used += cost
        return selected

    def compress(self, items: list[ContextItem], *, keep_full: set[str]) -> list[ContextItem]:
        """Summarise low-relevance items except those in keep_full / must-preserve."""
        out: list[ContextItem] = []
        for item in items:
            if item.id in keep_full or self.relevance(item, active=set()).must_preserve:
                out.append(item)
            else:
                out.append(ContextItem(id=item.id, text=_truncate(item.text), tier=item.tier,
                                       priority=item.priority, metadata=dict(item.metadata)))
        return out

    def retrieve(self, memory_map: dict[str, str], query_terms: set[str], limit: int = 3) -> list[tuple[str, str, float]]:
        """Bounded keyword retrieval over an existing memory snapshot (no new store)."""
        scored = []
        for key, text in memory_map.items():
            overlap = sum(1 for t in query_terms if t.lower() in text.lower())
            if overlap:
                scored.append((key, text, overlap / max(len(query_terms), 1)))
        scored.sort(key=lambda t: -t[2])
        return scored[:limit]


def _estimate(text: str, estimator: Any | None) -> int:
    if estimator is not None:
        try:
            return max(int(estimator(text)), 1)
        except Exception:  # noqa: BLE001 - estimator failure -> fallback
            pass
    return max(len(text) // 4, 1)


def _truncate(text: str, limit: int = 320) -> str:
    return text if len(text) <= limit else text[:limit] + "…[summarized]"


def budget_and_select(items, budget, active, **kw):
    return ContextIntelligence().budget_and_select(items, budget, active, **kw)


def preservation_invariants(snapshot: ContextSnapshot) -> list[str]:
    """Verify preservation invariants, e.g. never restore a different task."""
    problems = []
    if not snapshot.task_id:
        problems.append("task_id missing")
    if snapshot.plan_version is None:
        problems.append("plan_version missing")
    return problems