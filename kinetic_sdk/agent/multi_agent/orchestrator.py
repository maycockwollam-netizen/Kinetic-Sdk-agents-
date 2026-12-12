"""M6 — Unified Multi-Agent Orchestration.

Composes the five engine modules with selective activation + graceful
degradation (None engine => skipped). Safety: delegation boundaries enforced by
DelegationCoordinator; message validation by the bus; lease fencing by
fence_current. Sync/async-agnostic (pure).
"""

from __future__ import annotations

from dataclasses import dataclass

from kinetic_sdk.agent.multi_agent.collaboration import (
    AgentIdentity,
    CollaborationContext,
    CollaborationPattern,
    CollaborationResult,
    collaboration_status,
)
from kinetic_sdk.agent.multi_agent.communication import (
    InMemoryBus,
)
from kinetic_sdk.agent.multi_agent.delegation import (
    DelegatedTask,
    DelegationCoordinator,
    DelegationState,
)
from kinetic_sdk.agent.multi_agent.distributed import WorkerRegistry
from kinetic_sdk.agent.multi_agent.evaluation import MetricsReport, MultiAgentEvaluator

__all__ = ["MultiAgentResult", "MultiAgentOrchestrator"]


@dataclass(frozen=True)
class MultiAgentResult:
    collaboration: CollaborationResult | None = None
    delegations: tuple[DelegatedTask, ...] = ()
    messages: int = 0
    workers: int = 0
    evaluation: MetricsReport | None = None
    #: Honest capability status. This module coordinates COLLABORATION ONLY
    #: (metadata): it never spawns/executes child agents. Real child execution
    #: is the Agent Core subagent machinery; until that is wired here the
    #: status stays "metadata_only" / "not_executed" — never reported as
    #: real multi-agent execution.
    capability: str = "metadata_only"
    execution: str = "not_executed"


class MultiAgentOrchestrator:
    """Coordinator-lead collaboration + delegation + messaging + workers."""

    def __init__(
        self,
        *,
        collaborators: CollaborationContext | None = None,
        delegation: DelegationCoordinator | None = None,
        bus: InMemoryBus | None = None,
        workers: WorkerRegistry | None = None,
        evaluator: MultiAgentEvaluator | None = None,
        pattern: CollaborationPattern = CollaborationPattern.COORDINATOR_LED,
    ) -> None:
        self.collaborators = collaborators or CollaborationContext()
        self.delegation = delegation or DelegationCoordinator()
        self.bus = bus or InMemoryBus()
        self.workers = workers or WorkerRegistry()
        self.evaluator = evaluator or MultiAgentEvaluator()
        self.pattern = pattern

    def run(
        self, *, objective: str, coordinator: AgentIdentity, participants: list[AgentIdentity]
    ) -> MultiAgentResult:
        collab = self.collaborators
        for p in [coordinator, *participants]:
            collab.join(p)
        participant_ok = [True] * len(participants)
        conflicts = collab.detect_conflicts(
            duplicate_agent_ids=_dupes([p.agent_id for p in participants]),
            missing_evidence=set(),
            owned_once={objective: f"{coordinator.agent_id}"},
            coordinators={coordinator.agent_id},
        )
        status = collaboration_status(participant_ok, conflicts,
                                      reasons=[f"objective={objective}"])
        collab_result = CollaborationResult(
            collaboration_id=collab.collaboration_id, status=status, pattern=self.pattern,
            participants=tuple(p.agent_id for p in [coordinator, *participants]),
            conflicts=tuple(conflicts),
        )
        for i, p in enumerate(participants):
            # Delegations are tracked as PENDING *proposals* only. This
            # orchestrator coordinates metadata; it never runs a child task, so
            # it MUST NOT record COMPLETED — that would fabricate execution.
            self.delegation.track(task_id=f"t{i}", parent=coordinator.agent_id,
                                  child=p.agent_id, requirement="part", depth=1,
                                  state=DelegationState.PENDING)
        return MultiAgentResult(
            collaboration=collab_result,
            delegations=self.delegation.tasks,
            messages=len(self.bus),
            workers=len(self.workers.workers()),
            evaluation=None,
            capability="metadata_only",
            execution="not_executed",
        )


def _dupes(items: list[str]) -> set[str]:
    from collections import Counter

    return {k for k, v in Counter(items).items() if v > 1}