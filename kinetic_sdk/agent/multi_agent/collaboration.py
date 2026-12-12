"""M1 (#202) — Multi-Agent Collaboration Engine.

Identity, collaboration context, patterns, controlled shared context, conflict
classification and collaboration results. Pure / deterministic / offline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

__all__ = [
    "AgentIdentity",
    "AgentRole",
    "AgentState",
    "CollaborationPattern",
    "CollaborationResult",
    "ConflictCause",
    "ConflictResolution",
    "ConflictResolutionPolicy",
    "SharedContext",
    "UnionResult",
    "collaboration_status",
]

import uuid


def _id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


class AgentRole(str, Enum):
    COORDINATOR = "coordinator"
    WORKER = "worker"
    REVIEWER = "reviewer"
    SPECIALIST = "specialist"


class AgentState(str, Enum):
    IDLE = "idle"
    ACTIVE = "active"
    DONE = "done"
    FAILED = "failed"


@dataclass(frozen=True)
class AgentIdentity:
    """Stable agent identity, independent of process identity."""

    agent_id: str
    agent_type: str = "standard"
    role: AgentRole = AgentRole.WORKER
    capabilities: tuple[str, ...] = ()
    version: str = "1"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"agent_id": self.agent_id, "agent_type": self.agent_type,
                "role": self.role.value, "capabilities": list(self.capabilities),
                "version": self.version}


class CollaborationPattern(str, Enum):
    INDEPENDENT_ANALYSIS = "independent_analysis"
    SPECIALIST_CONSULTATION = "specialist_consultation"
    PARALLEL_RESEARCH = "parallel_research"
    SEQUENTIAL = "sequential"
    REVIEW_AND_CRITIQUE = "review_and_critique"
    COORDINATOR_LED = "coordinator_led"


@dataclass(frozen=True)
class SharedContext:
    """Controlled context exchange (no unbounded history copying)."""

    collaboration_id: str
    task_requirements: str = ""
    memory_refs: tuple[str, ...] = ()
    evidence_refs: tuple[str, ...] = ()
    intermediate_results: tuple[str, ...] = ()
    limit: int = 64

    def add_result(self, text: str) -> "SharedContext":
        results = tuple((*self.intermediate_results, text))[-self.limit:]
        return SharedContext(self.collaboration_id, self.task_requirements,
                             self.memory_refs, self.evidence_refs, results, self.limit)


class ConflictCause(str, Enum):
    CONFLICTING_CONCLUSIONS = "conflicting_conclusions"
    DUPLICATE_WORK = "duplicate_work"
    INCOMPATIBLE_PROPOSALS = "incompatible_proposals"
    MISSING_EVIDENCE = "missing_evidence"
    CONFLICTING_OWNERSHIP = "conflicting_ownership"


class ConflictResolution(str, Enum):
    PRECEDENT = "precedence"  # earlier/coordinator result wins deterministically
    MERGE = "merge"
    REQUEST_CLARIFICATION = "request_clarification"
    RESOLVE_BY_APPROVAL = "resolve_by_approval"


@dataclass(frozen=True)
class ConflictResolutionPolicy:
    resolution: ConflictResolution = ConflictResolution.PRECEDENT

    def resolve(self, cause: ConflictCause) -> ConflictResolution:
        if cause is ConflictCause.CONFLICTING_CONCLUSIONS:
            return self.resolution
        return ConflictResolution.MERGE


@dataclass(frozen=True)
class ConflictDetection:
    cause: ConflictCause
    agents: tuple[str, ...]


class UnionResult(str, Enum):
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"
    NOT_EVALUATED = "not_evaluated"


@dataclass(frozen=True)
class CollaborationResult:
    collaboration_id: str
    status: UnionResult
    pattern: CollaborationPattern = CollaborationPattern.COORDINATOR_LED
    participants: tuple[str, ...] = ()
    conflicts: tuple[ConflictDetection, ...] = ()
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"collaboration_id": self.collaboration_id, "status": self.status.value,
                "pattern": self.pattern.value, "participants": list(self.participants),
                "conflicts": [c.cause.value for c in self.conflicts], "reason": self.reason}


class CollaborationContext:
    """Tracks participants, shared context and conflict detection."""

    def __init__(self, *, collaboration_id: str | None = None, parent_task_id: str = "",
                 deadline: float | None = None) -> None:
        self.collaboration_id = collaboration_id or _id("collab")
        self.parent_task_id = parent_task_id
        self.deadline = deadline
        self._participants: dict[str, AgentIdentity] = {}

    def join(self, identity: AgentIdentity) -> None:
        self._participants[identity.agent_id] = identity

    @property
    def participants(self) -> tuple[AgentIdentity, ...]:
        return tuple(self._participants.values())

    def detect_conflicts(
        self, *, duplicate_agent_ids: set[str], missing_evidence: set[str],
        owned_once: dict[str, str], coordinators: set[str]
    ) -> list[ConflictDetection]:
        out: list[ConflictDetection] = []
        if duplicate_agent_ids:
            out.append(ConflictDetection(ConflictCause.DUPLICATE_WORK, tuple(duplicate_agent_ids)))
        if missing_evidence:
            out.append(ConflictDetection(ConflictCause.MISSING_EVIDENCE, ("coordinator",)))
        for task, owners in owned_once.items():
            if len(owners) > 1:
                out.append(ConflictDetection(ConflictCause.CONFLICTING_OWNERSHIP, (owners,)))
        if len(coordinators) > 1:
            out.append(ConflictDetection(ConflictCause.INCOMPATIBLE_PROPOSALS, tuple(coordinators)))
        return out


def collaboration_status(participant_ok: list[bool], conflicts: list[ConflictDetection], *, reasons: list[str] | None = None) -> UnionResult:
    """A successful individual agent must NOT automatically imply success."""
    if conflicts:
        return UnionResult.BLOCKED
    if not participant_ok:
        return UnionResult.NOT_EVALUATED
    if all(participant_ok):
        return UnionResult.COMPLETED
    return UnionResult.PARTIAL if any(participant_ok) else UnionResult.FAILED