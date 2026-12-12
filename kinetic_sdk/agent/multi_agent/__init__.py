"""KINETIC Multi-Agent System — Phase 2 (PR #202-#206).

Five engines over one shared system, all advisory:
#202 collaboration, #203 delegation, #204 communication, #205 distributed
runtime, #206 evaluation — unified by MultiAgentOrchestrator (agent
.multi_agent.orchestrator). Distributes/executes only through Agent Core.
"""

from kinetic_sdk.agent.multi_agent.collaboration import (
    AgentIdentity,
    AgentRole,
    AgentState,
    CollaborationContext,
    CollaborationPattern,
    CollaborationResult,
    ConflictCause,
    ConflictDetection,
    ConflictResolution,
    ConflictResolutionPolicy,
    SharedContext,
    UnionResult,
    collaboration_status,
)
from kinetic_sdk.agent.multi_agent.communication import (
    DeliveryEvent,
    EventSink,
    InMemoryBus,
    MessageBus,
    MessageEnvelope,
    MessageType,
    SqliteBus,
    validate_envelope,
)
from kinetic_sdk.agent.multi_agent.delegation import (
    AssignmentResult,
    DelegatedTask,
    DelegationCoordinator,
    DelegationPolicy,
    DelegationState,
    delegate_status,
)
from kinetic_sdk.agent.multi_agent.distributed import (
    Assignment,
    FenceToken,
    SqliteWorkerRegistry,
    WorkerId,
    WorkerLifecycle,
    WorkerRegistry,
    fence_current,
    make_fence_token,
)
from kinetic_sdk.agent.multi_agent.evaluation import (
    EvalDimensions,
    MetricsReport,
    MultiAgentEvaluator,
    compare_vs_baseline,
)
from kinetic_sdk.agent.multi_agent.orchestrator import (
    MultiAgentOrchestrator,
    MultiAgentResult,
)

__all__ = [
    "AgentIdentity",
    "AgentRole",
    "AgentState",
    "Assignment",
    "AssignmentResult",
    "CollaborationContext",
    "CollaborationPattern",
    "CollaborationResult",
    "ConflictCause",
    "ConflictDetection",
    "ConflictResolution",
    "ConflictResolutionPolicy",
    "DelegatedTask",
    "DelegationCoordinator",
    "DelegationPolicy",
    "DelegationState",
    "DeliveryEvent",
    "EvalDimensions",
    "EventSink",
    "FenceToken",
    "InMemoryBus",
    "MessageBus",
    "MessageEnvelope",
    "MessageType",
    "MetricsReport",
    "MultiAgentEvaluator",
    "MultiAgentOrchestrator",
    "MultiAgentResult",
    "SharedContext",
    "SqliteBus",
    "SqliteWorkerRegistry",
    "UnionResult",
    "WorkerId",
    "WorkerLifecycle",
    "WorkerRegistry",
    "collaboration_status",
    "compare_vs_baseline",
    "delegate_status",
    "fence_current",
    "make_fence_token",
    "validate_envelope",
]