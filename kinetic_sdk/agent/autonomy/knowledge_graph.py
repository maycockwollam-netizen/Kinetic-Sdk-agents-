"""#197 — Knowledge Graph intelligence engine (lightweight, bounded, provenance)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

__all__ = ["GraphNode", "GraphRel", "KGFact", "KnowledgeGraph"]


@dataclass(frozen=True)
class GraphNode:
    id: str
    kind: str  # task|goal|agent|tool|skill|memory|concept|resource|execution|evidence
    label: str = ""
    provenance: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GraphRel:
    source: str
    kind: str
    target: str
    provenance: str = ""


@dataclass(frozen=True)
class KGFact:
    subject: str
    predicate: str
    object: str
    evidence: str = ""


class KnowledgeGraph:
    """In-memory graph with schema versioning + node/depth bounds + provenance."""

    def __init__(self, schema_version: int = 1, max_nodes: int = 10000,
                 max_depth: int = 10, max_edges: int = 20000) -> None:
        self.schema_version = schema_version
        self.max_nodes = max_nodes
        self.max_depth = max_depth
        self._nodes: dict[str, GraphNode] = {}
        #: Bounded ring: the OLDEST edge is evicted when full (counted, never
        #: silently dropped) so the graph can never grow memory without limit.
        self._edges: deque[GraphRel] = deque(maxlen=max_edges)
        self._dropped_edges = 0

    def add_node(self, node: GraphNode) -> None:
        if len(self._nodes) >= self.max_nodes:
            raise RuntimeError("knowledge graph node limit reached")
        self._nodes[node.id] = node

    def add_edge(self, rel: GraphRel) -> None:
        if rel.source not in self._nodes or rel.target not in self._nodes:
            return  # no inference from missing evidence
        if len(self._edges) >= self._edges.maxlen:  # type: ignore[operator]
            self._dropped_edges += 1
        self._edges.append(rel)

    @property
    def dropped_edges(self) -> int:
        """Count of edges evicted because the edge ring was full."""
        return self._dropped_edges

    def node(self, node_id: str) -> GraphNode | None:
        return self._nodes.get(node_id)

    def query(self, kind: str | None = None) -> list[GraphNode]:
        return [n for n in self._nodes.values() if kind is None or n.kind == kind]

    def neighbors(self, node_id: str, *, depth: int = 1, kind: str | None = None) -> list[str]:
        if depth > self.max_depth:
            return []
        out: list[str] = []
        visited = {node_id}
        frontier = [node_id]
        for _ in range(depth):
            nxt: list[str] = []
            for rel in self._edges:
                if rel.source in frontier and rel.target not in visited:
                    if kind is None or rel.kind == kind:
                        out.append(rel.target)
                        visited.add(rel.target)
                        nxt.append(rel.target)
            frontier = nxt
        return out

    def detect_duplicates(self) -> list[tuple[str, str]]:
        by_label: dict[str, list[str]] = {}
        for nid, node in self._nodes.items():
            by_label.setdefault(node.label.lower(), []).append(nid)
        return [(ids[0], ids[1]) for ids in by_label.values() if len(ids) > 1]

    def assert_fact(self, fact: KGFact) -> None:
        if fact.evidence:  # evidence-backed association only
            self.add_node(GraphNode(fact.subject, "concept", provenance=fact.evidence))
            self.add_node(GraphNode(fact.object, "concept", provenance=fact.evidence))
            self.add_edge(GraphRel(fact.subject, "relates_to", fact.object, provenance=fact.evidence))

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": self.schema_version,
                "nodes": [dict(n.__dict__) for n in self._nodes.values()],
                "edges": [dict(e.__dict__) for e in self._edges]}