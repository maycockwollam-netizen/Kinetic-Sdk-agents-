"""M4/M5 — Intelligent tool orchestration (advisory).

Capability matching, selection with explanation, sequencing and conflict
detection over the EXISTING Tool registry. This engine never executes tools and
never bypasses the scheduler / ToolExecutionRegistry / permission — it only
suggests the best tool per step and explains rejections.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kinetic_sdk.agent.execution_excellence.context import ExecutionContext
from kinetic_sdk.agent.execution_idempotency import (
    SideEffectClass,
)
from kinetic_sdk.tool.base import ToolRiskLevel

__all__ = [
    "CandidateTool",
    "Conflict",
    "ToolMatch",
    "ToolOrchestrator",
    "ToolSequencer",
    "detect_conflicts",
    "match_and_select",
]


@dataclass(frozen=True)
class CandidateTool:
    name: str
    capabilities: tuple[str, ...] = ()
    risk: ToolRiskLevel = ToolRiskLevel.READ_ONLY
    side_effect: SideEffectClass = SideEffectClass.READ_ONLY
    available: bool = True
    description: str = ""

    def schema_keys(self) -> set[str]:
        return set(self.capabilities)


@dataclass(frozen=True)
class ToolMatch:
    selected: str
    score: float
    reasons: tuple[str, ...]
    rejected: tuple[tuple[str, str, str], ...] = ()  # (tool, reason, severity)

    def to_dict(self) -> dict[str, Any]:
        return {"selected": self.selected, "score": self.score,
                "reasons": list(self.reasons), "rejected": [r[:2] for r in self.rejected]}


@dataclass(frozen=True)
class Conflict:
    kind: str  # shared_resource | conflicting_output | dependency | duplicate_side_effect | unsafe_parallel | permission
    a: str
    b: str
    reason: str = ""


def _capability_score(tool: CandidateTool, required: list[str]) -> float:
    matched = sum(1 for r in required if r in tool.capabilities)
    if not required:
        return 0.2
    return matched / len(required)


class ToolOrchestrator:
    """Deterministic candidate filtering + ranking with explanations."""

    def select(
        self,
        tools: list[CandidateTool],
        required_capabilities: list[str],
        *,
        ctx: ExecutionContext | None = None,
        exclude: set[str] | None = None,
        prefer_idempotent: bool = True,
    ) -> ToolMatch:
        if not tools:
            raise ValueError("no tools available")
        candidates = [t for t in tools if (exclude is None or t.name not in exclude)]
        scored: list[tuple[float, CandidateTool]] = []
        rejected: list[tuple[str, str, str]] = []
        for t in candidates:
            if not t.available:
                rejected.append((t.name, "unavailable", "error"))
                continue
            base = _capability_score(t, required_capabilities)
            if base == 0.0 and required_capabilities:
                rejected.append((t.name, "no matching capability", "error"))
                continue
            # penalty for unsafe side effects when idempotency preferred
            if prefer_idempotent and t.side_effect in (SideEffectClass.NON_IDEMPOTENT, SideEffectClass.UNKNOWN):
                base *= 0.5
            scored.append((round(base, 3), t))
        if not scored:
            return ToolMatch(selected="", score=0.0, reasons=("no compatible tool",),
                             rejected=tuple(rejected))
        scored.sort(key=lambda s: (-s[0], s[1].name))
        best_score, best = scored[0]
        reasons = [f"matches {required_capabilities}" for _ in required_capabilities] or ["default"]
        reasons.append(f"side-effect={best.side_effect.value}")
        for _, t in scored[1:]:
            rejected.append((t.name, f"lower score {_capability_score(t, required_capabilities):.2f}", "info"))
        return ToolMatch(selected=best.name, score=best_score, reasons=tuple(reasons),
                         rejected=tuple(rejected))


def match_and_select(tools, required: list[str], **kw) -> ToolMatch:
    return ToolOrchestrator().select(tools, required, **kw)


class ToolSequencer:
    """Dependency-aware sequencing: returns the order of tool steps."""

    def sequence(self, plan_order: list[str], deps: dict[str, list[str]]) -> list[str]:
        # topological-ish stable ordering honoring deps (Kahn)
        ready = [n for n in plan_order if not deps.get(n)]
        done: set[str] = set()
        order: list[str] = []
        while ready:
            ready.sort()
            n = ready.pop(0)
            order.append(n)
            done.add(n)
            for m in plan_order:
                if m in order or m in ready:
                    continue
                if all(d in done for d in deps.get(m, [])):
                    ready.append(m)
        return order


def detect_conflicts(
    a: CandidateTool, b: CandidateTool, *, shared_resources: set[str] | None = None
) -> list[Conflict]:
    """Conflict detection (never assumes parallel-safe without proof)."""
    conflicts: list[Conflict] = []
    if a.side_effect in (SideEffectClass.NON_IDEMPOTENT, SideEffectClass.UNKNOWN) or \
       b.side_effect in (SideEffectClass.NON_IDEMPOTENT, SideEffectClass.UNKNOWN):
        conflicts.append(Conflict("unsafe_parallel", a.name, b.name,
                                  "non-idempotent/unknown side effect — run sequentially"))
    if shared_resources:
        inter = shared_resources
        if inter:
            conflicts.append(Conflict("shared_resource", a.name, b.name,
                                      f"shared: {sorted(inter)}"))
    return conflicts