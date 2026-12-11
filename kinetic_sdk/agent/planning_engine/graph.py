"""M2 — Dependency graph planning (DAG build, validate, analyse)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kinetic_sdk.agent.planning_engine.models import Dependency, DependencyEdge
from kinetic_sdk.agent.task import TaskPlan

__all__ = ["GraphValidationResult", "PlanningGraph"]


@dataclass(frozen=True)
class GraphValidationResult:
    ok: bool
    problems: tuple[str, ...] = ()
    reachable_outside: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return self.ok


class PlanningGraph:
    """A directed acyclic dependency graph over plan steps.

    ``edges`` use FINISH_TO_START by default (a step becomes READY when all its
    prerequisites are COMPLETED). Supports cycle/missing-node/unreachable
    detection, topological order, critical path, and downstream/upstream sets.
    Deterministic: identical input yields identical ordering.
    """

    def __init__(self, nodes: list[str], edges: list[Dependency]) -> None:
        self.nodes = tuple(nodes)
        self._edges: list[Dependency] = list(edges)
        self._succ: dict[str, list[str]] = {n: [] for n in self.nodes}
        self._pred: dict[str, list[str]] = {n: [] for n in self.nodes}
        for e in self._edges:
            self._succ.setdefault(e.source, []).append(e.target)
            self._pred.setdefault(e.target, []).append(e.source)

    @classmethod
    def from_plan(cls, plan: TaskPlan) -> "PlanningGraph":
        nodes = [s.step_id for s in plan.steps]
        edges = [
            Dependency(str(dep), step.step_id, DependencyEdge.FINISH_TO_START)
            for step in plan.steps
            for dep in step.depends_on
        ]
        return cls(nodes, edges)

    # -- properties -----------------------------------------------------

    @property
    def edges(self) -> list[Dependency]:
        return list(self._edges)

    def predecessors(self, node: str) -> tuple[str, ...]:
        return tuple(self._pred.get(node, []))

    def successors(self, node: str) -> tuple[str, ...]:
        return tuple(self._succ.get(node, []))

    # -- validation -----------------------------------------------------

    def validate(self) -> GraphValidationResult:
        problems: list[str] = []
        node_set = set(self.nodes)
        for e in self._edges:
            if e.source not in node_set:
                problems.append(f"edge source {e.source!r} is not a node")
            if e.target not in node_set:
                problems.append(f"edge target {e.target!r} is not a node")
            if e.source == e.target:
                problems.append(f"self-dependency on {e.source!r}")
        cycle = self._find_cycle()
        if cycle:
            problems.append("dependency cycle: " + " -> ".join(cycle))
        # A node is *unreachable* when a prerequisite references a missing node.
        reachable_outside: list[str] = []
        for n in self.nodes:
            for pred_of_n in self._pred.get(n, []):
                if pred_of_n not in node_set:
                    reachable_outside.append(n)
        return GraphValidationResult(ok=not problems, problems=tuple(problems),
                                     reachable_outside=tuple(sorted(set(reachable_outside))))

    def _find_cycle(self) -> list[str]:
        WHITE, GREY, BLACK = 0, 1, 2
        colour: dict[str, int] = {}
        stack: list[str] = []

        def _visit(n: str) -> list[str]:
            colour[n] = GREY
            stack.append(n)
            for m in self._succ.get(n, []):
                if colour.get(m, WHITE) == GREY:
                    idx = stack.index(m)
                    return stack[idx:] + [m]
                if colour.get(m, WHITE) == WHITE:
                    cycle = _visit(m)
                    if cycle:
                        return cycle
            stack.pop()
            colour[n] = BLACK
            return []

        for n in self.nodes:
            if colour.get(n, WHITE) == WHITE:
                cycle = _visit(n)
                if cycle:
                    return cycle
        return []

    def has_cycle(self) -> bool:
        return bool(self._find_cycle())

    # -- analysis -------------------------------------------------------

    def topological_order(self) -> list[str]:
        """Kahn's algorithm; deterministic (stable input order among equals)."""
        indegree = {n: len(self._pred.get(n, [])) for n in self.nodes}
        ready = [n for n in self.nodes if indegree[n] == 0]
        order: list[str] = []
        while ready:
            n = ready.pop(0)
            order.append(n)
            for m in self._succ.get(n, []):
                indegree[m] -= 1
                if indegree[m] == 0:
                    ready.append(m)
        return order

    def critical_path(self, weights: dict[str, float] | None = None) -> list[str]:
        """Longest weighted dependency chain (makespan-ordered)."""
        weight = {n: float(weights.get(n, 1.0)) if weights else 1.0 for n in self.nodes}
        dist: dict[str, float] = {n: weight[n] for n in self.nodes}
        parent: dict[str, str | None] = {n: None for n in self.nodes}
        for n in self.topological_order():
            for m in self._succ.get(n, []):
                cand = dist[n] + weight[m]
                if cand > dist[m]:
                    dist[m] = cand
                    parent[m] = n
        end = max(self.nodes, key=lambda n: dist[n])
        path: list[str] = []
        cur: str | None = end
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        path.reverse()
        return path

    def critical_path_length(self, weights: dict[str, float] | None = None) -> float:
        return float(self.estimate_makespan(weights))

    def estimate_makespan(self, weights: dict[str, float] | None = None) -> float:
        """Sum of weights along the critical path (an execution-time estimate)."""
        weight = {n: float(weights.get(n, 1.0)) if weights else 1.0 for n in self.nodes}
        return sum(weight[n] for n in self.critical_path(weights))

    def downstream(self, node: str) -> set[str]:
        out: set[str] = set()

        def _visit(n: str) -> None:
            for m in self._succ.get(n, []):
                if m not in out:
                    out.add(m)
                    _visit(m)

        _visit(node)
        return out

    def upstream(self, node: str) -> set[str]:
        out: set[str] = set()

        def _visit(n: str) -> None:
            for p in self._pred.get(n, []):
                if p not in out:
                    out.add(p)
                    _visit(p)

        _visit(node)
        return out

    def independent_of(self, a: str, b: str) -> bool:
        """True when neither depends on the other (directly or transitively)."""
        return a not in self.downstream(b) and b not in self.downstream(a) \
            and a != b and a not in self.upstream(b) and b not in self.upstream(a)

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": list(self.nodes),
            "edges": [f"{e.source}->{e.target}" for e in self._edges],
        }