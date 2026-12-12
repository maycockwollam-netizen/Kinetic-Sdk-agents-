"""The Kinetic agent: a tool-calling loop.

This module wires together the Stage 1 building blocks into the core agent
loop:

1. Read the conversation history from :class:`ConversationState`.
2. Ask the :class:`LLMClient` for the next turn (with the available tools).
3. If the model requested tool calls, execute each registered :class:`Tool`
   and append the results back to the conversation, then loop.
4. If the model produced a final text answer, return it.

Stage 1 implements the loop; Stage 2 wires in FLASH/MAX routing
(``classifier.py``) and context-window compaction (``context/manager.py``):
before each LLM call the configured :class:`ContextManager` may replace the
history with a reduced copy, emitting ``context.compacted``. The loop is
synchronous and deterministic, which keeps tests simple.

The loop emits events on an optional :class:`EventBus` so observers can react
to each step without coupling to the agent internals.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Iterable, Literal

from kinetic_sdk.agent.budget import RunBudget
from kinetic_sdk.agent.checkpoint import (
    checkpoint_runtime_state,
    restore_checkpoint_runtime_state,
    save_pending_confirmation_checkpoint,
    trim_resolved_call,
)
from kinetic_sdk.agent.checkpoint_store import (
    CheckpointRecord,
    CheckpointStore,
)
from kinetic_sdk.agent.classifier import DefaultClassifier, TaskClassifier
from kinetic_sdk.agent.effort import Effort, EffortContext, EffortPolicy
from kinetic_sdk.agent.engine_integration import (
    AutonomyActionTaken,
    build_security_context,
    consume_autonomy_decision,
    enforce_tool_security,
    feedback_store_for,
    record_execution_feedback,
    run_autonomy_stage,
    run_multi_agent_stage,
)
from kinetic_sdk.agent.execution import (
    circuit_is_open,
    enforce_parallel_thread_safety,
    record_circuit_result,
    resolve_max_transient_retries,
    resolve_tool_timeout,
)
from kinetic_sdk.agent.execution_idempotency import (
    ExecutionOutcome,
    ToolExecutionRegistry,
    classify_side_effect,
)
from kinetic_sdk.agent.gating import confirmation_decision, deny_call
from kinetic_sdk.agent.ids import attempt_id, new_tool_execution_id
from kinetic_sdk.agent.intelligence.context import IntelligenceContext
from kinetic_sdk.agent.intelligence.orchestration import (
    IntelligenceOrchestrator,
    intelligence_goal_brief,
)
from kinetic_sdk.agent.journal import ExecutionJournal, JournalRecorder
from kinetic_sdk.agent.memory_wiring import (
    clear_working_memory as _clear_working_memory_impl,
)
from kinetic_sdk.agent.memory_wiring import (
    consolidate_memories as _consolidate_memories_impl,
)
from kinetic_sdk.agent.memory_wiring import (
    recall_memory as _recall_memory_impl,
)
from kinetic_sdk.agent.memory_wiring import (
    store_memory as _store_memory_impl,
)
from kinetic_sdk.agent.modes import AgentMode
from kinetic_sdk.agent.orchestrator import (
    accepts_idempotency_key,
    assistant_content,
    budget_check,
    first_user_message,
    format_tool_output,
    idempotency_key,
    needs_idempotency_key,
    preview,
    system_prompt_append,
    tool_output_for_state,
    verification_problems,
)
from kinetic_sdk.agent.planning import AnswerVerifier, Plan, PlanStrategy
from kinetic_sdk.agent.result import AgentResult
from kinetic_sdk.agent.structured import (
    DEFAULT_STRUCTURED_RETRIES,
    OUTPUT_SCHEMA_TOOL,
    can_use_output_tool,
    output_schema_tool_schema,
    output_tool_instruction,
    schema_instruction,
)
from kinetic_sdk.agent.stuck_detector import StuckDetector
from kinetic_sdk.agent.task import (
    CompletionPolicy,
    ReplanningPolicy,
    StepStatus,
    TaskPlan,
    TaskPlanner,
    TaskStatus,
    TaskTransitionError,
    apply_tool_step_progress,
    create_task_plan_safe,
    transition_task,
)
from kinetic_sdk.agent.verification import (
    check_structured as _check_structured_impl,
)
from kinetic_sdk.agent.verification import (
    interpret_verdict as _interpret_verdict_impl,
)
from kinetic_sdk.context import (
    assemble_request,
    estimate_tokens,
    validate_state,
)
from kinetic_sdk.context.injection import InjectionGuard
from kinetic_sdk.context.manager import (
    ContextManager,
    SimpleTruncateContextManager,
    SummarizingContextManager,
)
from kinetic_sdk.conversation.state import ConversationState
from kinetic_sdk.conversation.store import ConversationStore
from kinetic_sdk.event.bus import Event, EventBus
from kinetic_sdk.hooks.base import HookContext, HookPoint, HookResult
from kinetic_sdk.hooks.registry import HookRegistry
from kinetic_sdk.llm.client import LLMClient, LLMResponse, ToolCall
from kinetic_sdk.llm.usage import UsageAccumulator
from kinetic_sdk.memory.consolidation import MemoryConsolidator
from kinetic_sdk.memory.provider import MemoryProvider
from kinetic_sdk.observability.logger import ObservabilityLogger
from kinetic_sdk.replay.checkpoint import PendingConfirmationError
from kinetic_sdk.replay.recorder import ReplayRecorder
from kinetic_sdk.security.audit import AuditLogger, InMemoryAuditLogger
from kinetic_sdk.security.policy import (
    AllowListPolicy,
    PermissionDecision,
    PermissionPolicy,
)
from kinetic_sdk.security.redact import redact_secrets
from kinetic_sdk.tool.base import Tool, ToolFailureCategory, ToolResult
from kinetic_sdk.tool.validation import validate_tool_input
from kinetic_sdk.verify import VerificationEvidence, verification_schema

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from kinetic_sdk.replay.checkpoint import CheckpointManager


def _utcnow() -> datetime:
    """Current UTC time (audit entries always use tz-aware ISO timestamps)."""
    return datetime.now(timezone.utc)


#: Prompt suffix appended (request-local, NOT into history) to the LLM call
#: right after a turn whose tool batch failed. It nudges the model to
#: diagnose before retrying instead of repeating the same failing call.
_REFLECTION_INSTRUCTION = (
    "REFLECTION — your previous tool call(s) failed. Before acting again:\n"
    "1. State the likely cause (missing precondition, bad arguments, capacity).\n"
    "2. State what you will change.\n"
    "Do not repeat the exact failing call with the same arguments."
)


class AnswerNotVerifiedError(RuntimeError):
    """Raised when every allowed verification attempt rejects a final answer.

    The candidate answer and verifier feedback remain available to callers so
    they can present a recovery UI or request human review.  Neither value is
    included in the exception message, which may be logged by host programs.
    """

    def __init__(self, answer: str, feedback: str) -> None:
        super().__init__("The final answer was rejected by the answer verifier.")
        self.answer = answer
        self.feedback = feedback


class Agent:
    """A tool-calling agent bound to one LLM and a set of tools.

    Args:
        llm: The model client used for every reasoning turn.
        tools: Tools the agent may call. Duplicated tool names raise on
            construction to keep the dispatch table unambiguous.
        state: Conversation state. A fresh one is created if omitted.
        event_bus: Optional event bus the loop publishes lifecycle events to.
            Events emitted (see module docstring for the full list):
              ``agent.run_started``, ``agent.turn_started``,
              ``agent.llm_response``, ``agent.text_delta`` (only when
              ``run(stream=True)``), ``agent.tool_call_started``,
              ``agent.tool_call_finished``, ``agent.run_finished``,
              ``agent.escalated``, ``agent.classified``, ``agent.error``,
              ``agent.tool_error_guidance``,
              ``agent.verification_exhausted``,
              ``agent.budget_exceeded``, ``context.compacted``,
              ``context.summarization_failed``, ``security.permission_denied``,
              ``agent.stuck_detected``, ``hooks.error`` (via the hook registry).
        classifier: Optional :class:`TaskClassifier`. When provided (or when
            the default is used) :meth:`run` classifies the task exactly once
            before the first turn and routes to FLASH or MAX. Pass ``None`` to
            fall back to :class:`DefaultClassifier` (always MAX).
        max_iterations: Safety cap on LLM turns per :meth:`run` to prevent
            infinite tool-calling loops. When ``None`` (the default) the cap is
            chosen by the routed mode: FLASH -> 5, MAX -> 50. An explicit value
            overrides the mode default for the *initial* mode; an escalation
            FLASH -> MAX mid-task still raises the cap to the MAX default.
        context_manager: Strategy that keeps the history inside the model's
            context window. ``None`` (default) uses
            :class:`SimpleTruncateContextManager`; pass
            :class:`NoopContextManager` to disable compaction entirely, or
            :class:`SummarizingContextManager` to replace elided spans with an
            LLM-generated summary (the agent's bus is wired into it so
            ``context.summarization_failed`` is observable).
        model_context_limit: The model's context window in tokens, used as
            the reference for the manager's safety threshold.
        permission_policy: Gate checked before every tool execution. ``None``
            (default) uses an empty :class:`AllowListPolicy` — deny-by-default,
            so SDK users must explicitly declare which tools may run. Pass
            :class:`PermissivePolicy` only for local dev/test.
        audit_logger: Sink recording every tool call, denial and result.
            ``None`` (default) uses :class:`InMemoryAuditLogger`.
        observability_logger: Optional structured event logger. ``None``
            (default) keeps observability off entirely — no subscription, no
            overhead. When provided it is attached to the event bus at
            construction time so it also captures ``agent.run_started``.
        hooks: Optional :class:`HookRegistry` with callbacks fired at each
            :class:`HookPoint` of the loop. ``None`` (default) means no hooks
            run at all (zero overhead). If the registry has no event bus of
            its own, the agent's bus is wired in so ``hooks.error`` events
            share the agent's observability stream. Hooks are also the
            extension point for a real confirmation UX: when the permission
            policy flags a call ``requires_confirmation=True``, the agent
            asks the ``ON_PERMISSION_CHECK`` hooks instead of denying
            outright — see :meth:`_execute_one`.
        checkpoint_manager: Optional replay-backed manager for durable human
            confirmation. When a confirmation has no synchronous decision,
            the agent saves a checkpoint and raises
            ``PendingConfirmationError`` instead of feeding a hard denial to
            the model. Omit it to preserve the historical immediate denial.
        stuck_detector: Optional sliding-window guard for repeated tool calls.
            It stops a run early only when the same call has produced the
            same result repeatedly, emitting ``agent.stuck_detected`` then
            ``agent.error(reason="unproductive_loop")``. ``None`` preserves
            the historical behavior with no detection.
        max_transient_retries: Maximum automatic attempts after a tool
            returns ``ToolResult(error=..., failure_category=TRANSIENT)``.
            Other failure categories, and the default ``None``, are never
            retried automatically.
        transient_retry_backoff_seconds: Initial delay before a transient
            retry; successive retries use exponential backoff. Set to zero
            in deterministic tests when sleeping is undesirable.
        planner: Optional strategy that creates an immutable plan once before
            execution. Its rendered plan is supplied on every LLM call as a
            system-prompt appendix; planner failures fail open and emit
            ``agent.plan_failed``.
        answer_verifier: Optional verifier for proposed final answers. A
            rejected answer gets a correction turn with verifier feedback,
            bounded by ``max_verification_retries``. If the retries or the
            iteration budget are exhausted while the answer remains rejected,
            :class:`AnswerNotVerifiedError` is raised. Verifier exceptions
            fail open so an observability extension cannot block a completed
            task.
        max_verification_retries: Number of verifier-requested correction
            rounds allowed per run; defaults to one and must be non-negative.
        injection_guard: Structural boundary wrapper for tool output. It is
            enabled by default (including unknown custom tools) as a fail-safe;
            pass ``False`` only for controlled internal output.

    Attributes:
        mode: Current :class:`AgentMode`. Set once by the classifier at the
            start of :meth:`run` (MAX when no classifier / on fallback). Only
            FLASH -> MAX escalation is allowed within a single task via
            :meth:`escalate`; the reverse is not.
        enable_extended_reasoning: Mode-driven flag. ``False`` in FLASH, ``True``
            in MAX. A placeholder switch for the future planner/verifier
            pipeline; the loop itself does not branch on it yet.
    """

    #: Per-mode iteration caps used when ``max_iterations`` is left to routing.
    MODE_MAX_ITERATIONS: dict[AgentMode, int] = {AgentMode.FLASH: 5, AgentMode.MAX: 50}

    #: When in FLASH, escalate to MAX after this many iterations without a
    #: final answer (must stay below the FLASH cap of 5).
    FLASH_ESCALATION_THRESHOLD: int = 3

    #: Default context-window size (tokens) assumed when the caller does not
    #: declare the model's real limit. Deliberately conservative.
    DEFAULT_MODEL_CONTEXT_LIMIT: int = 128_000

    def __init__(
        self,
        llm: LLMClient,
        tools: Iterable[Tool] | None = None,
        state: ConversationState | None = None,
        event_bus: EventBus | None = None,
        classifier: TaskClassifier | None = None,
        max_iterations: int | None = None,
        context_manager: ContextManager | None = None,
        model_context_limit: int | None = None,
        permission_policy: PermissionPolicy | None = None,
        audit_logger: AuditLogger | None = None,
        observability_logger: ObservabilityLogger | None = None,
        hooks: HookRegistry | None = None,
        tool_timeout: float | None = None,
        state_store: ConversationStore | None = None,
        replay_recorder: ReplayRecorder | None = None,
        checkpoint_manager: CheckpointManager | None = None,
        validate_tool_inputs: bool = True,
        validate_context: bool = True,
        parallel_tool_execution: bool = False,
        memory: MemoryProvider | None = None,
        memory_recall_limit: int = 3,
        memory_consolidator: MemoryConsolidator | None = None,
        reflection_on_error: bool = True,
        run_budget: RunBudget | None = None,
        stuck_detector: StuckDetector | None = None,
        planner: PlanStrategy | None = None,
        answer_verifier: AnswerVerifier | None = None,
        max_verification_retries: int = 1,
        verifier_fail_closed: bool = True,
        max_transient_retries: int = 2,
        transient_retry_backoff_seconds: float = 0.25,
        injection_guard: InjectionGuard | bool | None = None,
        verification_required: bool = False,
        consecutive_tool_error_guidance: int = 3,
        effort_policy: EffortPolicy | None = None,
        journal: ExecutionJournal | None = None,
        task_planner: TaskPlanner | None = None,
        completion_policy: CompletionPolicy | None = None,
        max_completion_retries: int = 1,
        replanning_policy: ReplanningPolicy | None = None,
        checkpoint_store: CheckpointStore | None = None,
        session_id: str = "",
        tool_execution_registry: ToolExecutionRegistry | None = None,
        intelligence: IntelligenceOrchestrator | None = None,
        execution_excellence: Any | None = None,
        autonomy: Any | None = None,
        multi_agent: Any | None = None,
        security: Any | None = None,
        security_context: Any | None = None,
        security_require_tenant: bool = False,
        security_require_known_resource: bool = False,
        security_require_known_principal: bool = False,
        agent_principal: Any | None = None,
        agent_id: str = "",
        execution_feedback_limit: int = 200,
        multi_agent_participants: Iterable[Any] | None = None,
        autonomy_replan_limit: int = 3,
        autonomy_timeout: float | None = None,
    ) -> None:
        self.llm = llm
        #: Optional persistence backend. When set (and no explicit ``state``
        #: was passed) the saved conversation is resumed at construction, and
        #: the state is persisted after every turn — a crash mid-run loses at
        #: most the in-flight turn. Store failures are logged, never fatal.
        self.state_store = state_store
        # NOTE: use ``is not None`` rather than truthiness because
        # ConversationState defines __len__ (an empty state is falsy but is
        # still a perfectly valid state object the caller passed in).
        if state is not None:
            self.state = state
        elif state_store is not None:
            resumed = state_store.load()
            self.state = resumed if resumed is not None else ConversationState()
        else:
            self.state = ConversationState()
        self.event_bus = event_bus if event_bus is not None else EventBus()
        #: Optional durable event recorder for offline replay debugging.
        self.replay_recorder = replay_recorder
        if replay_recorder is not None:
            replay_recorder.attach(self.event_bus)
        #: Optional replay-backed recovery point for asynchronous human
        #: confirmation. Without it the historical synchronous denial stays
        #: exactly intact.
        self.checkpoint_manager = checkpoint_manager
        self.classifier: TaskClassifier = classifier if classifier is not None else DefaultClassifier()
        self.context_manager: ContextManager = (
            context_manager if context_manager is not None else SimpleTruncateContextManager()
        )
        if isinstance(self.context_manager, SummarizingContextManager) and (
            self.context_manager.event_bus is None
        ):
            # Route summarization-failure events through the agent's bus so
            # they land in the same observability stream as context.compacted.
            self.context_manager.event_bus = self.event_bus
        self.model_context_limit: int = (
            model_context_limit if model_context_limit is not None else self.DEFAULT_MODEL_CONTEXT_LIMIT
        )
        #: When True, the agent validates conversation-history integrity just
        #: before each LLM call and emits ``context.integrity_failed`` (never
        #: silently mutates) if a corrupted tool call/result pairing is found.
        self.validate_context = validate_context
        #: Cumulative count of integrity-validation failures (observability).
        self._context_integrity_failures = 0
        self.permission_policy: PermissionPolicy = (
            permission_policy if permission_policy is not None else AllowListPolicy()
        )
        self.audit_logger: AuditLogger = (
            audit_logger if audit_logger is not None else InMemoryAuditLogger()
        )
        self.observability_logger = observability_logger
        if observability_logger is not None:
            # Attach at construction (not in run()) so run_started is caught.
            observability_logger.attach(self.event_bus)
        self.hooks = hooks
        if hooks is not None and hooks.event_bus is None:
            # Route hooks.error events through the agent's bus.
            hooks.event_bus = self.event_bus
        if tool_timeout is not None and tool_timeout <= 0:
            raise ValueError("tool_timeout must be positive")
        #: Per-call wall-clock limit for ``tool.execute``. ``None`` disables
        #: the guard (historical behaviour). On expiry the loop receives an
        #: error ToolResult and continues. Python cannot safely kill a running
        #: thread, so timed-out calls retain one of the bounded execution
        #: slots until they finish; this prevents unbounded queued work.
        self.tool_timeout = tool_timeout
        #: When True, a batch of tool calls in one model turn is fanned out to
        #: a thread pool instead of running strictly in order. Gating (hooks,
        #: policy, confirmation, validation) still runs sequentially on the
        #: main thread BEFORE anything executes; results are finalized
        #: (audit, AFTER hooks, state, events) in the model's original order.
        #: OPT-IN because tools must be thread-safe for it to be sound:
        #: built-in tools are (each call is an independent subprocess or file
        #: op), but a custom tool sharing mutable state is not.
        self.parallel_tool_execution = parallel_tool_execution
        self._executor: ThreadPoolExecutor | None = None
        self._tool_slots = threading.BoundedSemaphore(8)
        #: Validate model-supplied arguments against each tool's declared
        #: JSON schema before executing (see ``tool/validation.py``). Invalid
        #: input becomes an error ToolResult with an actionable message
        #: instead of a confusing TypeError inside the tool.
        self.validate_tool_inputs = validate_tool_inputs
        #: Cooperative cancellation flag, set via :meth:`cancel` from any
        #: thread. Checked between iterations and between tool calls.
        self._cancel_event = threading.Event()
        #: Re-entrancy guard: one ``run()`` at a time per instance. A second
        #: concurrent ``run()`` (e.g. from another thread) is refused rather
        #: than letting two calls race on shared state (run_id, mode, state).
        self._run_lock = threading.Lock()
        #: Cooperative pause gate. Set means the loop may continue; clearing it
        #: pauses only at safe boundaries between completed tool-call rounds.
        self._pause_event = threading.Event()
        self._pause_event.set()
        #: Cross-thread user messages to add at the next replay-valid boundary.
        self._inbox: queue.Queue[str] = queue.Queue()
        #: UUID of the in-flight (or most recent) :meth:`run`; ``None`` before
        #: the first run. Every event emitted during a run carries it.
        self._run_id: str | None = None
        self._resuming_checkpoint: bool = False
        self._pending_confirmation: tuple[ToolCall, dict[str, Any], PermissionDecision] | None = None
        self._pending_remaining_calls: list[ToolCall] = []
        # User override of the iteration cap. ``None`` => let routing pick per
        # mode. Stored separately so an escalation can re-derive the MAX cap.
        self._max_iterations_override: int | None = max_iterations
        self.max_iterations: int = max_iterations if max_iterations is not None else self.MODE_MAX_ITERATIONS[AgentMode.MAX]
        self.mode: AgentMode = AgentMode.MAX
        self.enable_extended_reasoning: bool = True
        #: Once any run of this conversation classified MAX (or escalated to
        #: it), later runs never route back to FLASH. Set on successful MAX
        #: classification and on escalation - NOT on the exception fallback,
        #: so a transient classifier outage does not pin MAX forever.
        self._sticky_max: bool = False
        #: Running LLM usage totals across all runs of this agent (per-run
        #: data is in the ``llm.usage`` events; see ``llm/usage.py``).
        self.usage = UsageAccumulator()
        #: Rich outcome of the most recent :meth:`run` (see
        #: :class:`~kinetic_sdk.agent.result.AgentResult`); ``None`` before the
        #: first run finishes.
        self.last_result: AgentResult | None = None
        self._run_started: float | None = None
        #: Parsed final answer of the last ``run(output_schema=...)`` call
        #: (None when no schema was requested or validation ultimately failed).
        self.structured_output: Any = None
        #: Parsed verification evidence from the last run when the agent
        #: was required to prove it completed its work.
        self.verification_evidence: VerificationEvidence | None = None
        #: Optional long-term memory. When set, a run recalls relevant
        #: entries BEFORE the user turn (emits ``agent.memory_recalled``) and
        #: stores the Q/A pair AFTER it (emits ``agent.memory_stored``).
        self.memory = memory
        self.memory_recall_limit = memory_recall_limit
        #: Optional episodic->persistent summariser (see ``memory/``). When a
        #: consolidator is given and the provider amasses enough episodic
        #: entries, a run folds them into one persistent summary after it
        #: stores the Q/A pair (emits ``agent.memory_consolidated``).
        self.memory_consolidator = memory_consolidator
        #: When True (default), the LLM call immediately following a turn
        #: whose tool batch failed gets a request-local reflection nudge in
        #: its system prompt (never written into history) asking the model to
        #: diagnose before retrying.
        self.reflection_on_error = reflection_on_error
        self._pending_reflection = False
        #: Request-local output schema active during a structured-output run
        #: (set per-run, cleared on exit). Declared here so the type is stable.
        self._active_output_schema: dict[str, Any] | None = None
        #: Optional root-run cost guardrail (see ``agent/budget.py``). Checked
        #: before every LLM call; on exhaustion the run stops gracefully with
        #: an explanatory final text and an ``agent.budget_exceeded`` event —
        #: no exception escapes the loop. ``None`` (default) = unlimited.
        self.run_budget = run_budget
        #: Optional sliding-window repeated-tool-call guard. Disabled by default.
        self.stuck_detector = stuck_detector
        if max_transient_retries < 0:
            raise ValueError("max_transient_retries must be non-negative")
        if transient_retry_backoff_seconds < 0:
            raise ValueError("transient_retry_backoff_seconds must be non-negative")
        if consecutive_tool_error_guidance < 0:
            raise ValueError("consecutive_tool_error_guidance must be non-negative")
        #: Inject a strategy-change message after this many consecutive tool
        #: errors (0 disables the guidance).
        self.consecutive_tool_error_guidance = consecutive_tool_error_guidance
        self._consecutive_tool_errors = 0
        #: Optional per-turn reasoning-effort policy (see :mod:`effort`).
        self.effort_policy = effort_policy
        #: Optional durable execution journal (see :mod:`journal`). When set,
        #: tool requests/completions and (opt-in) task lifecycle markers are
        #: appended at every execution boundary; the journal is append-only,
        #: redacted and schema-versioned.
        self.journal = journal
        self._journal_recorder: JournalRecorder | None = None
        #: Persistent crash-recovery checkpoint store (M2). When set, a
        #: :class:`CheckpointRecord` is written at the same replay-valid
        #: boundaries as the conversation store, capturing the active task plan
        #: (revision + completed/pending steps) for safe resume.
        self.checkpoint_store = checkpoint_store
        #: Session correlation carried into checkpoints (may be ``""``).
        self.session_id = session_id
        #: Optional durable tool-execution outcome registry (M4). When set,
        #: write/destructive tool dispatches are gated so a known-duplicate or
        #: UNKNOWN-outcome execution is never re-run.
        self.tool_execution_registry = tool_execution_registry
        #: Optional intelligence engine (PR #191). When set, the unified goal
        #: understanding / strategy pipeline runs on each fresh task and seeds
        #: a goal brief into the conversation; the result is attached to
        #: :attr:`intelligence_result`.
        self.intelligence = intelligence
        self.intelligence_result: Any | None = None
        self._intelligence_brief = ""
        #: Optional Execution Excellence orchestrator (PR #193). Advisory: it
        #: produces adaptive decisions / verification / tool selection that the
        #: caller routes through Agent Core; it never executes or grants.
        self.execution_excellence = execution_excellence
        self.exec_result: Any | None = None
        #: Optional Phase-1 autonomy orchestrator (PR #194-#201), advisory.
        self.autonomy = autonomy
        self.autonomy_result: Any | None = None
        #: The validated consumption of the most recent autonomy proposal.
        self.autonomy_action: Any | None = None
        #: Bound on how many times Autonomy REPLAN proposals are honoured in one
        #: run — a replan loop can never spin forever against the run budget.
        if autonomy_replan_limit < 0:
            raise ValueError("autonomy_replan_limit must be >= 0")
        self.autonomy_replan_limit = autonomy_replan_limit
        if autonomy_timeout is not None and autonomy_timeout <= 0:
            raise ValueError("autonomy_timeout must be positive when set")
        self.autonomy_timeout = autonomy_timeout
        self._replan_used = 0
        self._replan_pending = False
        #: Optional Multi-Agent orchestrator (Phase 2, PR #202-#206), advisory.
        self.multi_agent = multi_agent
        self.multi_agent_result: Any | None = None
        self.multi_agent_participants: list[Any] | None = (
            list(multi_agent_participants) if multi_agent_participants is not None else None
        )
        #: Unified enterprise security gate (P0). When set, every tool call is
        #: authorized at the tool boundary BEFORE execution (the legacy
        #: ``permission_policy`` gate must also pass — deny-by-default on
        #: either). ``None`` preserves the historical behaviour exactly.
        self.security = security
        self.security_require_tenant = security_require_tenant
        self.security_require_known_resource = security_require_known_resource
        self.security_require_known_principal = security_require_known_principal
        self.agent_id = agent_id
        #: Propagated security context for this agent's tool calls. When no
        #: context and no principal are supplied while a security gate is
        #: active, the agent FAILS CLOSED (every tool call is denied).
        self.security_context = security_context
        if agent_principal is not None and security_context is None:
            self.security_context = build_security_context(
                agent_principal, correlation_id=self.agent_id or session_id
            )
        if security is not None and self.security_context is None:
            self.security_context = None  # no identity => deny-all (safe default)
        #: Bounded, structured execution-feedback store (auto-populated when
        #: ``execution_excellence`` is configured). Ring buffer — old entries
        #: drop off, memory stays bounded.
        if execution_feedback_limit <= 0:
            raise ValueError("execution_feedback_limit must be positive")
        self.execution_feedback_limit = execution_feedback_limit
        self._execution_feedback_store: Any = None
        feedback_store_for(self, execution_feedback_limit)
        #: A task plan restored from a checkpoint before run() (crash resume);
        #: ``_setup_task_execution`` reuses it instead of planning afresh.
        self._restored_plan: TaskPlan | None = None
        #: Per-run tool-call attempt counters (retries) for journal correlation.
        self._tool_attempts: dict[str, int] = {}
        #: Optional explicit task planner (see :mod:`task`). When set, a
        #: :class:`TaskPlan` is created before the loop starts; step status and
        #: completion validation become observable and drive ``task.*`` events.
        self.task_planner = task_planner
        self.task_plan: TaskPlan | None = None
        self.replanning_policy = replanning_policy
        #: Declarative completion rule consulted at final-answer time when a
        #: task plan is active (opt-in; ``None`` keeps the historical rule).
        self.completion_policy = completion_policy
        if max_completion_retries < 0:
            raise ValueError("max_completion_retries must be non-negative")
        self.max_completion_retries = max_completion_retries
        self._completion_retries_left = max_completion_retries
        #: Retries for tools explicitly declaring a transient failure.
        self.max_transient_retries = max_transient_retries
        self.transient_retry_backoff_seconds = transient_retry_backoff_seconds
        #: Per-tool consecutive-failure counts and open-circuit deadlines.
        #: This state intentionally lives only for this Agent instance.
        self._circuit_breakers: dict[str, tuple[int, float | None]] = {}
        self._stop_reason: str | None = None
        if max_verification_retries < 0:
            raise ValueError("max_verification_retries must be non-negative")
        #: Optional explicit plan created before execution. Planning failures
        #: fail open: the ordinary tool loop remains available and observable.
        self.planner = planner
        self.answer_verifier = answer_verifier
        self.max_verification_retries = max_verification_retries
        #: When True (default), a verifier that raises is treated as a
        #: rejection so it cannot silently approve unverified answers. Set to
        #: False to fail open (accept on verifier error).
        self.verifier_fail_closed = verifier_fail_closed
        self.plan: Plan | None = None
        #: Tool output is untrusted by default.  ``False`` is the explicit
        #: opt-out for controlled, purely internal tools.
        self.verification_required: bool = verification_required
        self.injection_guard: InjectionGuard | None = (
            None if injection_guard is False else injection_guard if isinstance(injection_guard, InjectionGuard) else InjectionGuard()
        )

        tool_list = list(tools or [])
        self._tools: dict[str, Tool] = {}
        for tool in tool_list:
            if tool.name in self._tools:
                raise ValueError(f"Duplicate tool name: {tool.name!r}")
            self._tools[tool.name] = tool
        # Every registered tool becomes a known resource for the enterprise
        # security gate (so an unknown tool name is denied by default).
        if self.security is not None and self.security_require_known_resource:
            for name in self._tools:
                self.security.register_resource(name)

    # --- public API ---------------------------------------------------

    def add_tool(self, tool: Tool) -> None:
        """Register an additional tool at runtime.

        Raises if a tool with the same name is already registered.
        """
        if tool.name in self._tools:
            raise ValueError(f"Duplicate tool name: {tool.name!r}")
        self._tools[tool.name] = tool
        if self.security is not None and self.security_require_known_resource:
            self.security.register_resource(tool.name)

    def tool_schemas(self) -> list[dict[str, Any]]:
        """Return the tool definitions to send to the model.

        When a structured ``output_schema`` run is active the ``respond``
        pseudo-tool is appended so the model can submit its final answer as a
        tool call (arguments ARE the answer).
        """
        schemas = [t.to_schema() for t in self._tools.values()]
        active = getattr(self, "_active_output_schema", None)
        if active is not None:
            schemas.append(output_schema_tool_schema(active))
        return schemas

    def run(
        self,
        user_message: str | None = None,
        *,
        stream: bool = False,
        output_schema: dict[str, Any] | None = None,
        structured_retries: int | None = None,
        verify: bool | None = None,
    ) -> str:
        """Run the agent loop until it stops calling tools (see :meth:`_run_with_guard`).

        Non-re-entrant: one :meth:`run` at a time per instance. A second
        concurrent call raises :class:`RuntimeError` instead of racing on the
        shared instance state (``run_id``, ``mode``, ``state``, request-local
        schema/reflection flags).
        """
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError(
                "Agent.run() is not re-entrant on a single instance; create a "
                "separate Agent per concurrent run"
            )
        try:
            return self._run_with_guard(
                user_message,
                stream=stream,
                output_schema=output_schema,
                structured_retries=structured_retries,
                verify=verify,
            )
        finally:
            self._run_lock.release()
            # Request-local state must not linger after an abnormal return
            # (exception / early stop). A subsequent run() re-initialises what
            # it needs, but the injected output-schema tool is cleared here so
            # tool_schemas() is correct between runs.
            self._active_output_schema = None

    def _run_with_guard(
        self,
        user_message: str | None = None,
        *,
        stream: bool = False,
        output_schema: dict[str, Any] | None = None,
        structured_retries: int | None = None,
        verify: bool | None = None,
    ) -> str:
        """Run the agent loop until the model stops calling tools.

        Before the first turn the task is classified exactly once (see
        :attr:`classifier`); the result sets :attr:`mode` (FLASH for SIMPLE,
        MAX for COMPLEX, fallback MAX on any classifier failure) and the
        iteration cap for this run. The classifier is never re-invoked later in
        the same run, even after an escalation.

        Mid-run escalation FLASH -> MAX is triggered when:
        * the first turn's tool call(s) report an error, or
        * :attr:`FLASH_ESCALATION_THRESHOLD` iterations pass in FLASH without a
          final answer.
        Escalation keeps the conversation state, raises the cap to the MAX
        default, and emits ``agent.escalated`` exactly once. MAX -> FLASH is
        never performed.

        Args:
            user_message: Optional user turn to append before running. Pass
                ``None`` to continue an existing conversation (e.g. after a
                tool result injected externally - not used in Stage 1).
            stream: When ``True``, LLM turns use ``chat_stream()`` and every
                text chunk is published in real time as an ``agent.text_delta``
                event (payload: ``{"delta": str}``) instead of observers
                waiting for the whole response. Tool calling is unaffected —
                the model may stream text first and still end the turn with
                tool calls. Clients without streaming support fall back to a
                plain ``chat()`` call (logged, no deltas emitted). The return
                value is the same either way.
            output_schema: Optional JSON Schema (the same subset as
                ``tool/validation.py``) the FINAL answer must match. The
                schema is appended to the task as a natural-language
                instruction; answers that fail to parse/validate are sent
                back to the model as correction turns (up to
                ``structured_retries``). On success the parsed value is on
                :attr:`structured_output` (the return value stays the raw
                final text). Emitting events: ``agent.structured_output_parsed``,
                ``agent.structured_output_retry`` (per failed attempt),
                ``agent.structured_output_invalid`` (retries exhausted).
            structured_retries: Correction rounds for ``output_schema``
                (default :data:`~kinetic_sdk.agent.structured.DEFAULT_STRUCTURED_RETRIES`
                = 2).

        Returns:
            The final assistant text. If the loop hit ``max_iterations``
            without a final answer, returns the last assistant text seen
            (possibly empty) and publishes an ``agent.error`` event. If the
            run was cancelled via :meth:`cancel`, returns the best text seen
            so far (possibly empty) and publishes ``agent.cancelled``. If a
            :attr:`run_budget` was set and is exhausted, the loop stops before
            the next LLM call, emits ``agent.budget_exceeded`` and returns a
            final text starting with ``"Run stopped: budget exceeded"``.
        """
        resuming = self._resuming_checkpoint and user_message is None
        self.structured_output = None
        self.verification_evidence = None
        _effective_verify = self.verification_required if verify is None else verify
        self._effective_verify = _effective_verify
        if _effective_verify and output_schema is None:
            output_schema = verification_schema()
        if resuming and self._pending_confirmation is not None:
            raise RuntimeError("Resolve the pending confirmation before continuing this checkpoint")
        # Object-rooted schemas can be submitted through the ``respond``
        # pseudo-tool (arguments ARE the answer); scalar/array roots stay on
        # the text path. The presence of ``_active_output_schema`` also adds
        # the tool schema to every LLM call of this run.
        self._active_output_schema = (
            output_schema if output_schema is not None and can_use_output_tool(output_schema) else None
        )
        if user_message is not None and self.memory is not None:
            self._recall_memory(user_message)
        # Goal-understanding / strategy seed (opt-in intelligence engine).
        if (
            self.intelligence is not None
            and user_message is not None
            and not resuming
        ):
            self.intelligence_result = self.intelligence.run(
                IntelligenceContext(task_id=self.session_id or str(self._run_id or ""), session_id=self.session_id),
                task=user_message,
                tools=self.tool_schemas(),
            )
            brief = intelligence_goal_brief(self.intelligence_result)
            self._intelligence_brief = brief
            if brief:
                self._emit(
                    "agent.intelligence_prepared",
                    {"run_id": self._run_id, "brief": brief},
                )
        else:
            self.intelligence_result = None
            self._intelligence_brief = ""
        composed = user_message
        if output_schema is not None:
            instruction = schema_instruction(output_schema)
            if self._active_output_schema is not None:
                instruction += "\n\n" + output_tool_instruction()
            composed = (user_message or "") + "\n\n" + instruction
        if composed is not None:
            if self._intelligence_brief:
                composed = f"[Goal understanding]\n{self._intelligence_brief}\n\n" + composed
            self.state.add_user_message(composed)

        if not resuming:
            self._cancel_event.clear()  # a new run starts un-cancelled
            self._stop_reason = None
            self._run_id = str(uuid.uuid4())
            self._run_started = time.perf_counter()
            self._trigger_hooks(
                HookPoint.BEFORE_RUN,
                HookContext(
                    point=HookPoint.BEFORE_RUN, run_id=self._run_id, user_message=user_message
                ),
            )
            self._classify_and_route(user_message)
            self._pending_reflection = False
            self.autonomy_action = None
            self.autonomy_stopped = False
            self._replan_used = 0
            self._replan_pending = False
            self.plan = self._create_plan(user_message)
            if self.plan is not None:
                # A plan is appended to the system prompt outside state.messages;
                # retain it as budget-only metadata for ContextBudget reporting.
                self.state.metadata["plan"] = self.plan.to_prompt()
            else:
                self.state.metadata.pop("plan", None)
            self._setup_task_execution(user_message)

            # Controlled engine stages (opt-in, advisory): a configured
            # autonomy orchestrator analyses the task state and a configured
            # multi-agent orchestrator coordinates the bounded delegation
            # metadata for this run. Neither executes tools nor grants
            # permissions — Agent Core remains in charge of execution.
            task_hint = user_message or self._first_user_message() or "Continue the current task"
            self._run_engine_stages(task_hint)
            self._emit(
                "agent.run_started",
                {"mode": self.mode.value, "tools": list(self._tools), "max_iterations": self.max_iterations},
            )
            if self.autonomy_stopped:
                # Autonomy proposed STOP before any work — end the run gracefully
                # with no fabricated answer.
                self._emit("agent.autonomy_stop", {"stage": "start"})
                final_text = ""
                self._trigger_hooks(
                    HookPoint.AFTER_RUN,
                    HookContext(point=HookPoint.AFTER_RUN, run_id=self._run_id, final_text=final_text),
                )
                self._emit("agent.run_finished", {"final_text": final_text, "mode": self.mode.value})
                self.last_result = self._build_result(final_text=final_text)
                return final_text

        else:
            # Crash-resume path: reuse the plan restored from a checkpoint (so
            # completed steps are NOT re-run) and wire the journal recorder to
            # the same task_id. run_started was emitted by the original run.
            self._setup_task_execution(user_message)

        final_text = ""
        try:
            final_text = self._run_loop(
                stream=stream,
                output_schema=output_schema,
                structured_retries=structured_retries,
            )
        except PendingConfirmationError:
            # This is an intentional durable pause, not an agent failure.
            self._journal_approval_paused()
            raise
        except Exception as exc:
            self._trigger_hooks(
                HookPoint.ON_ERROR,
                HookContext(
                    point=HookPoint.ON_ERROR,
                    run_id=self._run_id,
                    error=f"{type(exc).__name__}: {exc}",
                ),
            )
            self._emit("agent.error", {"reason": "exception", "error": str(exc)})
            self._finalize_task_outcome("failed")
            self.last_result = self._build_result(
                final_text="", error=f"{type(exc).__name__}: {exc}"
            )
            if self.memory is not None:
                self._clear_working_memory()
            raise

        self._resuming_checkpoint = False
        self._trigger_hooks(
            HookPoint.AFTER_RUN,
            HookContext(
                point=HookPoint.AFTER_RUN, run_id=self._run_id, final_text=final_text
            ),
        )
        # A cancelled run emits ``agent.cancelled`` in the loop; reflect it in
        # the task plan + journal so the task never shows ``completed``.
        self._finalize_task_outcome(
            "cancelled" if self._cancel_event.is_set() else "completed",
            final_text,
        )
        self._emit("agent.run_finished", {"final_text": final_text, "mode": self.mode.value})
        if user_message is not None and self.memory is not None:
            self._store_memory(user_message, final_text)
            self._maybe_consolidate_memories()
        if self.memory is not None:
            self._clear_working_memory()
        self._active_output_schema = None
        self.last_result = self._build_result(final_text=final_text)
        return final_text

    def _build_result(self, final_text: str, error: str | None = None) -> AgentResult:
        """Assemble the rich per-run :class:`AgentResult` from live state."""
        return AgentResult(
            final_text=final_text,
            structured_output=self.structured_output,
            run_id=self._run_id,
            mode=self.mode,
            usage=self.usage.snapshot().to_dict(),
            duration_seconds=(
                None
                if self._run_started is None
                else time.perf_counter() - self._run_started
            ),
            cancelled=self._cancel_event.is_set(),
            error=error,
        )

    def escalate(self) -> bool:
        """Escalate from FLASH to MAX mid-task. Returns True if it escalated.

        On a successful escalation the iteration cap is raised to the MAX
        default (unless the caller pinned ``max_iterations`` explicitly), and
        :attr:`enable_extended_reasoning` is turned on. Downgrading is
        intentionally not supported within one task.
        """
        target = AgentMode.escalates_to(self.mode)
        if target is None:
            return False
        previous = self.mode
        self.mode = target
        self.enable_extended_reasoning = target is AgentMode.MAX
        if target is AgentMode.MAX:
            # Once a conversation has run at MAX it never drops back to
            # FLASH - a mid-conversation downgrade would silently shrink the
            # iteration budget of later turns.
            self._sticky_max = True
        if self._max_iterations_override is None:
            self.max_iterations = self.MODE_MAX_ITERATIONS[target]
        self._emit("agent.escalated", {"from": previous.value, "to": target.value})
        return True

    # --- internals ----------------------------------------------------

    def _classify_and_route(self, user_message: str | None) -> None:
        """Classify the task once and apply the mode-specific config."""
        task = user_message if user_message is not None else self._first_user_message() or ""
        try:
            classification = self.classifier.classify(task)
        except Exception as exc:  # noqa: BLE001 - safe-side fallback
            logger.warning(
                "Classifier %s raised (routing to MAX): %s",
                self.classifier.alias,
                type(exc).__name__,
            )
            classification = None
        if classification is None:
            self._apply_mode(AgentMode.MAX, rationale="classifier_exception")
            return
        rationale = classification.rationale
        mode = classification.mode
        if mode is AgentMode.FLASH and self._sticky_max:
            # MAX is sticky across runs of one conversation: a run that
            # classified MAX (or escalated) must not be followed by a FLASH
            # run with its much smaller iteration budget.
            mode = AgentMode.MAX
            rationale = (rationale + " " if rationale else "") + "[max sticky: downgrade prevented]"
        elif mode is AgentMode.MAX:
            self._sticky_max = True
        self._apply_mode(mode, rationale=rationale)
        self._emit(
            "agent.classified",
            {
                "complexity": classification.complexity.value,
                "mode": classification.mode.value,
                "applied_mode": mode.value,
                "confidence": classification.confidence,
                "rationale": rationale,
            },
        )

    def _apply_mode(self, mode: AgentMode, rationale: str = "") -> None:
        """Set :attr:`mode` and derive the iteration cap + reasoning flag."""
        self.mode = mode
        self.enable_extended_reasoning = mode is AgentMode.MAX
        if self._max_iterations_override is not None:
            self.max_iterations = self._max_iterations_override
        else:
            self.max_iterations = self.MODE_MAX_ITERATIONS[mode]

    def cancel(self) -> None:
        """Ask the in-flight :meth:`run` to stop cooperatively.

        Thread-safe. The loop notices between iterations and between tool
        calls, fills in error results for any skipped tool calls (so the
        history stays replay-valid), emits ``agent.cancelled`` and returns
        the best final text it has. A tool call already executing is NOT
        interrupted — cooperative cancellation cannot preempt running work.

        Important — cancellation is about the CANCELLATION REQUEST, not about
        stopping work in the outside world. Three distinct states must not be
        conflated:

        1. The agent has ACCEPTED the cancellation (``agent.cancelled``
           emitted, ``run()`` returned).
        2. The agent is no longer WAITING on a tool result (it returned an
           error tool_result / moved on).
        3. The underlying tool process/thread has actually STOPPED. Only the
           tool's own timeout/boundary can guarantee this — Python cannot kill
           a running thread, and subprocess-based tools keep running until
           they exit or are killed by their own timeout (GitTool/TerminalTool
           enforce real timeouts for this reason).
        """
        self._cancel_event.set()
        self._pause_event.set()

    def pause(self) -> None:
        """Pause an in-flight run at its next safe loop boundary.

        A currently executing tool is deliberately allowed to finish, keeping
        the conversation free of dangling ``tool_use`` blocks.
        """
        self._pause_event.clear()

    def resume(self) -> None:
        """Resume a run paused by :meth:`pause` without resetting its state."""
        self._pause_event.set()

    def send_message_while_running(self, text: str) -> None:
        """Queue a user message for the next tool-call-round boundary.

        The method is non-blocking and thread-safe. Messages are appended by
        the run thread, immediately before its next LLM request.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        self._inbox.put(text)

    @property
    def cancelled(self) -> bool:
        """True after :meth:`cancel` until the next :meth:`run` starts."""
        return self._cancel_event.is_set()

    def restore_task_plan(self, task_plan: TaskPlan, *, run_id: str | None = None) -> None:
        """Seed a crash-recovered task plan before :meth:`run`.

        Called by a recovery harness after :func:`recovery_decision` returns
        ``RESUMABLE``. The plan's step statuses are preserved, so the resumed
        run never re-executes completed steps. ``run_id`` becomes the resumed
        run's id (defaults to a fresh one); ``task_id`` is preserved for
        journal/checkpoint correlation.
        """
        self._restored_plan = task_plan
        self._resuming_checkpoint = True
        self._run_id = run_id or str(uuid.uuid4())
        self._run_started = time.perf_counter()

    def close(self) -> None:
        """Release runtime-owned worker resources (the tool thread pool).

        Idempotent. Does not close the journal/checkpoint store — those may be
        shared and are owned by the configured :class:`ReliabilityRuntime`.
        """
        executor = getattr(self, "_executor", None)
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=False)
            self._executor = None

    def offer_execution_feedback(
        self,
        *,
        step_id: str | None = None,
        tool_name: str | None = None,
        result: Any | None = None,
        verification_failed: bool = False,
    ) -> Any | None:
        """Offer runtime feedback to the Execution Excellence engine (opt-in).

        Returns the adaptive decision (or ``None`` when the engine isn't wired).
        Advisory: the caller routes the returned decision through Agent Core's
        own controls (retry/cancel/replan are loop-owned).
        """
        if self.execution_excellence is None:
            return None
        from kinetic_sdk.agent.execution_excellence.adaptive import RuntimeFeedback

        feedback = RuntimeFeedback(
            task_id=self.session_id or str(self._run_id or ""),
            step_id=step_id,
            tool_name=tool_name,
            tool_result=result,
            verification_failed=verification_failed,
        )
        from kinetic_sdk.agent.execution_excellence.context import ExecutionContext

        self.exec_result = self.execution_excellence.run_feedback(
            ExecutionContext(task_id=self.session_id or str(self._run_id or "")), feedback
        )
        return self.exec_result.decision

    def _run_loop(
        self,
        stream: bool = False,
        output_schema: dict[str, Any] | None = None,
        structured_retries: int | None = None,
        verify: bool | None = None,
    ) -> str:
        """The tool-calling loop, with mid-run FLASH -> MAX escalation."""
        final_text = ""
        iteration = 0
        escalated = False
        last_had_tool_calls = False
        retries_left = (
            DEFAULT_STRUCTURED_RETRIES if structured_retries is None else structured_retries
        )
        verification_retries_left = self.max_verification_retries
        rejected_answer: tuple[str, str] | None = None
        while iteration < self.max_iterations:
            self._pause_event.wait()
            if self._cancel_event.is_set():
                logger.info("Agent run cancelled at iteration %d", iteration)
                self._emit("agent.cancelled", {"iteration": iteration})
                return final_text
            # Honour a pending Autonomy REPLAN proposal (bounded per run)
            # before the next turn so the refreshed plan drives it.
            self._maybe_replan()
            self._emit("agent.turn_started", {"iteration": iteration, "mode": self.mode.value})
            self._maybe_compact_context()
            hook_results = self._trigger_hooks(
                HookPoint.BEFORE_LLM_CALL,
                HookContext(
                    point=HookPoint.BEFORE_LLM_CALL,
                    run_id=self._run_id,
                    iteration=iteration,
                    user_message=self._first_user_message(),
                ),
            )
            # Re-check after hooks: a hook is a common place for UI-driven
            # cancellation, and it should prevent the imminent LLM call.
            if self._cancel_event.is_set():
                logger.info("Agent run cancelled at iteration %d", iteration)
                self._emit("agent.cancelled", {"iteration": iteration})
                return final_text
            budget_stop = self._budget_stop_message()
            if budget_stop is not None:
                logger.warning("Run budget exceeded: %s", budget_stop)
                return budget_stop
            reflect_this_turn = self.reflection_on_error and self._pending_reflection
            self._pending_reflection = False
            system_append = self._system_prompt_append(hook_results)
            if reflect_this_turn:
                system_append = (
                    f"{system_append}\n\n{_REFLECTION_INSTRUCTION}"
                    if system_append
                    else _REFLECTION_INSTRUCTION
                )
                self._emit("agent.reflection_prompted", {})
            effort: Effort | None = None
            if self.effort_policy is not None:
                effort = self.effort_policy.effort_for(
                    EffortContext(
                        iteration=iteration,
                        previous_had_tool_calls=last_had_tool_calls,
                    )
                )
            response = self._call_llm(
                stream=stream, system_append=system_append, effort=effort
            )
            self._trigger_hooks(
                HookPoint.AFTER_LLM_CALL,
                HookContext(
                    point=HookPoint.AFTER_LLM_CALL,
                    run_id=self._run_id,
                    iteration=iteration,
                    llm_response=response,
                ),
            )
            self.state.add_assistant(self._assistant_content(response))
            if response.reasoning_text:
                self._emit(
                    "agent.reasoning_trace",
                    {"text": response.reasoning_text, "iteration": iteration},
                )
            self._emit(
                "agent.llm_response",
                {"tool_calls": len(response.tool_calls), "stop_reason": response.stop_reason},
            )

            # A structured answer may arrive as plain text OR, while the
            # ``respond`` pseudo-tool is active, as a tool call whose
            # arguments ARE the answer.
            structured_call = next(
                (call for call in response.tool_calls if call.name == OUTPUT_SCHEMA_TOOL),
                None,
            )
            final_answer: str | None = None
            if structured_call is not None:
                assert output_schema is not None  # respond only exists for schema runs
                final_answer = json.dumps(structured_call.arguments)
                # Every tool_use in the assistant message needs its tool_result
                # for a replay-valid history; the respond call and any
                # concurrently requested real tools get results immediately.
                self.state.add_tool_result(structured_call.id, "answer recorded", is_error=False)
                for call in response.tool_calls:
                    if call.id != structured_call.id:
                        self.state.add_tool_result(
                            call.id, "skipped: answer submitted via respond", is_error=True
                        )
                decision = self._check_structured(output_schema, final_answer, retries_left)
                if decision == "retry":
                    retries_left -= 1
                    iteration += 1
                    continue
            elif not response.tool_calls:
                final_answer = response.content
                if output_schema is not None:
                    decision = self._check_structured(output_schema, final_answer, retries_left)
                    if decision == "retry":
                        retries_left -= 1
                        iteration += 1
                        continue

            if final_answer is not None:
                final_text = final_answer
                if self.completion_policy is not None and self.task_plan is not None:
                    problems = self.completion_policy.problems(
                        self.task_plan,
                        pending_executions=len(self._pending_remaining_calls),
                        outstanding_approval=self._pending_confirmation is not None,
                    )
                    if problems:
                        if self._completion_retries_left > 0:
                            self._completion_retries_left -= 1
                            self._emit(
                                "task.completion_rejected",
                                {
                                    "task_id": self.task_plan.task_id,
                                    "problems": problems,
                                    "retries_left": self._completion_retries_left,
                                },
                            )
                            self.state.add_user_message(
                                "The task is not complete yet. Problems: "
                                + "; ".join(problems)
                                + ". Continue working and finish the remaining steps, "
                                "then reply with your final answer again."
                            )
                            iteration += 1
                            continue
                        self._emit(
                            "task.completion_failed",
                            {"task_id": self.task_plan.task_id, "problems": problems},
                        )
                        self._emit("agent.error", {"reason": "completion_policy", "problems": problems})
                        return final_text
                if self.answer_verifier is not None:
                    accepted, feedback = self._verify_final_answer(final_answer)
                    if not accepted:
                        self._record_execution_feedback(
                            kind="verification_failure",
                            verification_failed=True,
                        )
                        rejected_answer = (final_answer, feedback)
                        if verification_retries_left <= 0:
                            self._raise_answer_not_verified(final_answer, feedback)
                        verification_retries_left -= 1
                        self.state.add_user_message(
                            "The proposed final answer was not verified. Correct it using "
                            f"the available evidence. Verifier feedback: {feedback or 'No details provided.'}"
                        )
                        self._emit(
                            "agent.verification_retry",
                            {"feedback": feedback, "retries_left": verification_retries_left},
                        )
                        escalated = self._maybe_escalate(
                            iteration, triggered_by_error=True, already_escalated=escalated
                        )
                        iteration += 1
                        continue
                    rejected_answer = None
                # Persist only at replay-valid boundaries: an assistant text
                # turn (no dangling tool_use) or right after tool results.
                self._persist_state()
                break

            any_error = self._execute_tool_calls(response.tool_calls)
            last_had_tool_calls = bool(response.tool_calls)
            self._pending_reflection = any_error
            # The autonomy orchestrator receives the latest execution results
            # and re-proposes the next step (advisory; never executes tools).
            autonomy_action = self._run_autonomy_round(
                self._first_user_message() or "Continue the current task",
                stage="round",
            )
            if autonomy_action is not None and autonomy_action.action == "stop":
                # A STOP proposal is honoured gracefully: the run ends with the
                # best final answer produced so far (never fabricated).
                self._emit("agent.autonomy_stop", {"stage": "round", "iteration": iteration})
                return final_text
            self._maybe_inject_tool_error_guidance(any_error)
            self._persist_state()

            if self._stop_reason is not None:
                self._emit(
                    "agent.error",
                    {"reason": self._stop_reason, "iteration": iteration},
                )
                return final_text

            # A tool-call round is complete, so this is both replay-valid and
            # the earliest point at which injected user input can be acted on.
            self._drain_inbox()
            self._pause_event.wait()
            if self._cancel_event.is_set():
                logger.info("Agent run cancelled after tool calls at iteration %d", iteration)
                self._emit("agent.cancelled", {"iteration": iteration})
                return final_text

            escalated = self._maybe_escalate(
                iteration, triggered_by_error=any_error, already_escalated=escalated
            )
            iteration += 1
        else:
            if rejected_answer is not None:
                self._raise_answer_not_verified(*rejected_answer)
            logger.warning("Agent hit max_iterations=%d", self.max_iterations)
            self._emit(
                "agent.error",
                {"reason": "max_iterations", "iterations": self.max_iterations},
            )
        return final_text

    def _maybe_inject_tool_error_guidance(self, any_error: bool) -> None:
        """Nudge the model to change strategy after repeated tool failures.

        Keeps failing batches from burning turns on the same approach: after
        ``consecutive_tool_error_guidance`` errors in a row a short user
        message is injected and the counter resets, so guidance is re-emitted
        only if failures keep happening.
        """
        if self.consecutive_tool_error_guidance <= 0:
            self._consecutive_tool_errors = 0
            return
        if not any_error:
            self._consecutive_tool_errors = 0
            return
        self._consecutive_tool_errors += 1
        if self._consecutive_tool_errors < self.consecutive_tool_error_guidance:
            return
        self.state.add_user_message(
            f"You have encountered {self._consecutive_tool_errors} consecutive tool errors. "
            "Stop repeating the same failing approach. Inspect the latest tool error and "
            "check preconditions (file contents, paths, permissions, availability), then "
            "change strategy: try a different tool, different arguments, or a smaller step."
        )
        self._emit(
            "agent.tool_error_guidance",
            {"consecutive_errors": self._consecutive_tool_errors},
        )
        self._consecutive_tool_errors = 0

    def _maybe_escalate(
        self, iteration: int, *, triggered_by_error: bool, already_escalated: bool
    ) -> bool:
        """Escalate FLASH after a failure signal or prolonged execution."""
        if already_escalated or self.mode is not AgentMode.FLASH:
            return already_escalated
        should_escalate = (iteration == 0 and triggered_by_error) or (
            (iteration + 1) >= self.FLASH_ESCALATION_THRESHOLD
        )
        return self.escalate() if should_escalate else False

    def _raise_answer_not_verified(self, answer: str, feedback: str) -> None:
        """Emit an explicit failure event and prevent a rejected answer escaping."""
        self._emit(
            "agent.verification_exhausted",
            {"feedback": redact_secrets(feedback)},
        )
        self._record_execution_feedback(
            kind="verification_failure", verification_failed=True
        )
        raise AnswerNotVerifiedError(answer, feedback)

    def _drain_inbox(self) -> None:
        """Append queued cross-thread user messages and notify observers."""
        while True:
            try:
                message = self._inbox.get_nowait()
            except queue.Empty:
                return
            self.state.add_user_message(message)
            self._emit("agent.message_injected", {"message": message})

    def _first_user_message(self) -> str | None:
        """Return the most recent user text message, if any (for re-runs)."""
        return first_user_message(self.state)

    def _maybe_compact_context(self) -> None:
        """Compact the history before an LLM call when over the threshold.

        Emits ``context.compacted`` with the before/after message counts so
        observability can trace when and how much was elided. The manager
        returns a new state (immutable-style); the agent swaps its reference.
        """
        manager = self.context_manager
        if manager is None or not manager.should_compact(self.state, self.model_context_limit):
            return
        before = len(self.state.messages)
        tokens_before = manager.estimate_state_tokens(self.state)
        started = time.perf_counter()
        self.state = manager.compact(self.state)
        duration_ms = (time.perf_counter() - started) * 1000.0
        after = len(self.state.messages)
        logger.info("Context compacted: %d -> %d messages", before, after)
        self._emit(
            "context.compacted",
            {
                "manager": type(manager).__name__,
                "messages_before": before,
                "messages_after": after,
                "messages_removed": before - after,
                "estimated_tokens_before": tokens_before,
                "estimated_tokens_after": manager.estimate_state_tokens(self.state),
                "duration_ms": duration_ms,
                "tool_results_truncated": getattr(manager, "_last_truncated_count", 0),
            },
        )

    def _call_llm(
        self,
        stream: bool = False,
        system_append: str | None = None,
        effort: Effort | None = None,
    ) -> LLMResponse:
        """Ask the LLM for the next turn using the current history + tools.

        With ``stream=True`` the client's ``chat_stream`` is consumed instead:
        each text chunk is re-published as an ``agent.text_delta`` event as it
        arrives, and the aggregated response from the final ``done`` event is
        returned, so the rest of the loop (tool calling, escalation) works
        unchanged. A client that does not implement streaming falls back to a
        plain ``chat`` call.

        ``effort`` (from :mod:`kinetic_sdk.agent.effort`) is forwarded as the
        ``reasoning_effort`` request option only when the model supports it;
        see :meth:`_supports_effort`.
        """
        if self.validate_context:
            self._check_context_integrity()
        system, messages, assembly_stats = assemble_request(
            self.state, task_append=system_append
        )
        if assembly_stats["summary"] or assembly_stats["memory"]:
            self._emit("context.assembled", assembly_stats)
        tools = self.tool_schemas() or None
        extra_kwargs: dict[str, Any] = {}
        if effort is not None and self._supports_effort():
            extra_kwargs["reasoning_effort"] = effort.value
        if not stream:
            response = self.llm.chat(messages=messages, tools=tools, system=system, **extra_kwargs)
            self._record_usage(response)
            return response
        try:
            final: LLMResponse | None = None
            for event in self.llm.chat_stream(
                messages=messages, tools=tools, system=system, **extra_kwargs
            ):
                if event.type == "text" and isinstance(event.delta, str):
                    self._emit("agent.text_delta", {"delta": event.delta})
                elif event.type == "done" and isinstance(event.delta, LLMResponse):
                    final = event.delta
        except NotImplementedError:
            logger.warning(
                "%s does not support streaming; falling back to chat()",
                type(self.llm).__name__,
            )
            response = self.llm.chat(messages=messages, tools=tools, system=system, **extra_kwargs)
            self._record_usage(response)
            return response
        if final is None:
            # Stream ended without a done event: treat as an empty end turn
            # rather than crashing the loop.
            final = LLMResponse(content="", stop_reason="end_turn")
        self._record_usage(final)
        return final

    def _check_context_integrity(self) -> list[str]:
        """Validate conversation-history integrity before an LLM call.

        Emits ``context.integrity_failed`` (never mutates the state) when the
        history violates the tool call/result invariants — a safety net so a
        corrupted history surfaces loudly instead of as a cryptic provider 400.
        """
        problems = validate_state(self.state)
        if problems:
            self._context_integrity_failures += 1
            redacted = [redact_secrets(problem) for problem in problems]
            self._emit(
                "context.integrity_failed",
                {
                    "problems": redacted,
                    "count": len(redacted),
                    "total_failures": self._context_integrity_failures,
                },
            )
            logger.warning("Context integrity check failed: %s", "; ".join(redacted))
        return problems

    def _supports_effort(self) -> bool:
        """Whether the bound client takes a per-request ``reasoning_effort``.

        Conservative: only OpenAI-style model strings advertise the option;
        other providers keep the default (no extra parameter is sent).
        """
        model = str(getattr(self.llm, "model", "") or "").lower()
        return "openai" in model or "gpt" in model

    def _check_structured(
        self, schema: dict[str, Any], text: str, retries_left: int
    ) -> str:
        """Validate a final answer against *schema*; return "break" | "retry".

        Success sets :attr:`structured_output` and emits
        ``agent.structured_output_parsed``; failure with rounds left appends
        a correction user message and emits ``agent.structured_output_retry``;
        failure with no rounds left emits ``agent.structured_output_invalid``
        (the raw text is still returned as the final answer).
        """
        events, action = _check_structured_impl(self, schema, text, retries_left)
        for event, payload in events:
            self._emit(event, payload)
        return action

    def _verification_problems(self) -> list[str]:
        return verification_problems(self.verification_evidence)

    def _planning_task(self, user_message: str | None) -> str:
        """The task text passed to planners/verifiers.

        Carries the intelligence goal brief forward so goal constraints become
        planning constraints (a hard constraint is never silently dropped by
        planning). Falls back to the raw turn when no brief was produced.
        """
        base = user_message or self._first_user_message() or "Continue the current task"
        if self._intelligence_brief:
            return f"{self._intelligence_brief}\n\n{base}"
        return base

    def _create_plan(self, user_message: str | None) -> Plan | None:
        """Create one opt-in plan, failing open if an extension is unhealthy."""
        if self.planner is None:
            return None
        task = self._planning_task(user_message)
        try:
            plan = self.planner.create_plan(task, self.tool_schemas())
        except Exception as exc:  # noqa: BLE001 - an optional planner must not kill work
            self._emit(
                "agent.plan_failed",
                {"error": redact_secrets(f"{type(exc).__name__}: {exc}")},
            )
            return None
        if not isinstance(plan, Plan):
            self._emit("agent.plan_failed", {"error": "planner returned a non-Plan value"})
            return None
        self._emit("agent.plan_created", {"goal": plan.goal, "steps": list(plan.steps)})
        return plan

    def _run_engine_stages(self, task_hint: str) -> None:
        """Run the controlled, advisory engine stages once per fresh run.

        Both stages are strictly fail-soft: a broken/raising engine never
        crashes the run and never changes the task result — its failure is
        surfaced as an ``agent.engine_stage_failed`` event. An initial
        Autonomy STOP proposal ends the run before any work is admitted.
        """
        self._run_autonomy_round(task_hint, stage="start")
        if getattr(self.autonomy_action, "action", None) == "stop":
            self.autonomy_stopped = True
            return
        self._run_multi_agent_stage(task_hint)

    def _invoke_autonomy(self, task_hint: str) -> Any | None:
        """Run the autonomy stage, optionally under a wall-clock timeout.

        With :attr:`autonomy_timeout` set the stage runs on the shared tool
        executor; a slow/hanging autonomy engine is abandoned (bounded) and
        treated as no-proposal — the loop never blocks forever on advisory
        input.
        """
        if self.autonomy_timeout is None:
            return run_autonomy_stage(self, task=task_hint)
        future = self._get_executor().submit(run_autonomy_stage, self, task=task_hint)
        try:
            return future.result(timeout=self.autonomy_timeout)
        except FutureTimeoutError:
            future.cancel()
            logger.warning("Autonomy stage timed out after %.2fs", self.autonomy_timeout)
            self._emit("agent.autonomy_timed_out", {"timeout": self.autonomy_timeout})
            return None

    def _run_autonomy_round(self, task_hint: str, *, stage: str = "round") -> AutonomyActionTaken | None:
        """Invoke the autonomy orchestrator and CONSUME its proposal (advisory).

        The proposal is mapped through :func:`consume_autonomy_decision` into a
        safe, bounded Agent Core action (continue / replan / stop / none /
        unsupported). Agent Core decides: autonomy never executes tools, never
        grants permissions, never mutates the security context, never exceeds
        the run budget and never marks a task complete by itself.
        """
        if self.autonomy is None:
            return None
        try:
            result = self._invoke_autonomy(task_hint)
            if result is None:
                return None
            action = consume_autonomy_decision(result)
            self.autonomy_action = action
            self._emit(
                "agent.autonomy_ran",
                {
                    "stage": stage,
                    "run_id": getattr(result, "run_id", None),
                    "memory_hits": len(getattr(result, "memory", []) or []),
                    "recommendations": len(getattr(result, "recommendations", ()) or ()),
                    "graph_nodes": getattr(result, "graph_nodes", 0),
                },
            )
            self._emit(
                "agent.autonomy_decision",
                {"stage": stage, "decision": action.decision, "action": action.action,
                 "handled": action.handled, "reason": redact_secrets(action.reason)},
            )
            if action.action == "stop":
                self._replan_pending = False
            elif action.action == "replan":
                self._replan_pending = True
            elif action.action == "unsupported":
                # A decision Agent Core cannot honour is surfaced explicitly and
                # the run continues on its own course (never simulated).
                self._replan_pending = False
            return action
        except Exception as exc:  # noqa: BLE001 - autonomy is advisory
            logger.exception("Autonomy stage failed")
            self._emit(
                "agent.engine_stage_failed",
                {"stage": "autonomy", "error": redact_secrets(f"{type(exc).__name__}: {exc}")},
            )
            return None

    def _maybe_replan(self) -> None:
        """Honour a pending Autonomy REPLAN proposal, bounded per run.

        The replan goes through the existing planner only (Agent Core control);
        a planner-less run, a failed plan or an exhausted replan budget is
        surfaced explicitly and the run continues unchanged — no infinite loop.
        """
        if not self._replan_pending:
            return
        self._replan_pending = False
        if getattr(self, "planner", None) is None:
            self._emit("agent.autonomy_replan_ignored", {"reason": "no planner configured"})
            return
        if self._replan_used >= self.autonomy_replan_limit:
            self._emit("agent.autonomy_replan_ignored",
                       {"reason": f"replan budget exhausted ({self.autonomy_replan_limit})"})
            return
        task = self._first_user_message() or "Continue the current task"
        plan = self._create_plan(task)
        if plan is None:
            self._emit("agent.autonomy_replan_ignored", {"reason": "planner returned no plan"})
            return
        self.plan = plan
        if "plan" in self.state.metadata or plan is not None:
            self.state.metadata["plan"] = plan.to_prompt()
        self._replan_used += 1
        self._emit("agent.autonomy_replanned", {"attempt": self._replan_used})

    def _run_multi_agent_stage(self, objective: str) -> None:
        """Invoke the configured multi-agent orchestrator (advisory, fail-soft)."""
        if self.multi_agent is None:
            return
        try:
            result = run_multi_agent_stage(self, objective=objective)
            if result is None:
                return
            collab = getattr(result, "collaboration", None)
            self._emit(
                "agent.multi_agent_started",
                {
                    "status": getattr(collab, "status", None),
                    "participants": list(getattr(collab, "participants", []) or []),
                    "delegations": len(getattr(result, "delegations", ()) or ()),
                    "messages": getattr(result, "messages", 0),
                },
            )
        except Exception as exc:  # noqa: BLE001 - multi-agent is advisory
            logger.exception("Multi-agent stage failed")
            self._emit(
                "agent.engine_stage_failed",
                {"stage": "multi_agent", "error": redact_secrets(f"{type(exc).__name__}: {exc}")},
            )

    def _record_execution_feedback(
        self,
        *,
        kind: str,
        tool_name: str | None = None,
        result: Any | None = None,
        retry_count: int = 0,
        verification_failed: bool = False,
    ) -> None:
        """Record one structured execution outcome (automatic, fail-soft).

        When ``execution_excellence`` is configured this runs automatically at
        every tool outcome / verification failure — the caller never has to
        remember :meth:`offer_execution_feedback`. A failure here never
        affects the run.
        """
        try:
            outcome = record_execution_feedback(
                self,
                kind=kind,
                tool_name=tool_name,
                result=result,
                retry_count=retry_count,
                verification_failed=verification_failed,
            )
            self.exec_result = outcome
        except Exception as exc:  # noqa: BLE001 - feedback is advisory
            logger.exception("Execution feedback failed")
            self._emit(
                "execution.feedback_failed",
                {"kind": kind, "error": redact_secrets(f"{type(exc).__name__}: {exc}")},
            )

    def _setup_task_execution(self, user_message: str | None) -> None:
        """Wire the optional task plan + journal for this run (opt-in)."""
        self._completion_retries_left = self.max_completion_retries
        self._tool_attempts = {}
        # Crash-resume: adopt the plan restored from a checkpoint verbatim
        # (step statuses preserved => completed steps are never re-run). No new
        # task.created/plan_created markers are written for the original task.
        if self._restored_plan is not None:
            self.task_plan = self._restored_plan
            self._restored_plan = None
            self.state.metadata["plan"] = self.task_plan.to_prompt()
            if self.journal is not None:
                self._journal_recorder = JournalRecorder(
                    self.journal,
                    correlation_id=self._run_id or "",
                    task_id=self.task_plan.task_id,
                )
            else:
                self._journal_recorder = None
            return
        if self.journal is None and self.task_planner is None:
            self.task_plan = None
            self._journal_recorder = None
            return
        self._journal_recorder = (
            JournalRecorder(self.journal, correlation_id=self._run_id or "")
            if self.journal is not None
            else None
        )
        if self.task_planner is None:
            return
        task = self._planning_task(user_message)
        task_plan = create_task_plan_safe(self.task_planner, task, self.tool_schemas())
        if task_plan is None:
            self._emit("task.plan_failed", {"error": "task planner produced no plan"})
            if self._journal_recorder is not None:
                self._journal_recorder.task_failed("plan_failed")
            return
        self.task_plan = task_plan
        if self.journal is not None:
            self._journal_recorder = JournalRecorder(
                self.journal,
                correlation_id=self._run_id or "",
                task_id=task_plan.task_id,
            )
            self._journal_recorder.task_created(task_plan.goal)
            self._journal_recorder.task_plan_created(
                task_plan.revision, [step.step_id for step in task_plan.steps]
            )
        self._emit(
            "task.plan_created",
            {
                "task_id": task_plan.task_id,
                "goal": task_plan.goal,
                "revision": task_plan.revision,
                "steps": [
                    [step.step_id, step.title, step.status.value] for step in task_plan.steps
                ],
            },
        )

    def _observe_tool_for_task(self, call: ToolCall, result: ToolResult) -> None:
        """Advance task steps + journal a completed tool call (opt-in)."""
        if self.task_plan is not None:
            new_plan, records = apply_tool_step_progress(
                self.task_plan, call.name, not result.is_error
            )
            self.task_plan = new_plan
            for record in records:
                kind = record["kind"]
                if self._journal_recorder is not None:
                    step_id_ = record["step_id"]
                    if kind == "step.started":
                        self._journal_recorder.step_started(step_id_, record["title"])
                    elif kind == "step.completed":
                        self._journal_recorder.step_completed(step_id_)
                    elif kind == "step.failed":
                        self._journal_recorder.step_failed(step_id_, result.error)
                self._emit(
                    "task." + kind,
                    {
                        "task_id": self.task_plan.task_id,
                        "step_id": record["step_id"],
                        "title": record["title"],
                    },
                )
        if self._journal_recorder is not None:
            attempt = self._tool_attempts.get(call.id, 0)
            self._journal_recorder.tool_completed(
                call.name,
                ok=not result.is_error,
                attempt_id=attempt_id(call.id, attempt) if attempt else None,
                tool_execution_id=call.id,
                duration_seconds=result.duration_seconds,
            )

    def _journal_tool_requested(self, call: ToolCall) -> None:
        """Append a tool.requested marker right before actual execution."""
        if self._journal_recorder is None:
            return
        attempt = self._tool_attempts.get(call.id, 0)
        self._journal_recorder.tool_requested(
            call.name,
            attempt_id=attempt_id(call.id, attempt) if attempt else None,
            tool_execution_id=call.id,
        )

    def _journal_approval_paused(self) -> None:
        """Record the durable confirmation pause before raising to the caller."""
        if self._journal_recorder is None or self._pending_confirmation is None:
            return
        call, _arguments, decision = self._pending_confirmation
        self._journal_recorder.approval_requested(
            call.name,
            reason=decision.reason or "requires confirmation",
        )

    def _finalize_task_outcome(
        self, outcome: str, final_text: str | None = None
    ) -> None:
        """Transition the active task plan + journal on the run terminal path.

        ``outcome`` is one of ``"completed"`` / ``"failed"`` / ``"cancelled"``.
        A run that reaches its end with steps left uncompleted is recorded as
        ``failed`` (never a false ``completed``).
        """
        if self.task_plan is not None:
            if outcome == "completed":
                try:
                    self.task_plan = transition_task(
                        self.task_plan, TaskStatus.COMPLETED, reason="run completed"
                    )
                except TaskTransitionError:
                    self.task_plan = transition_task(
                        self.task_plan, TaskStatus.FAILED, reason="steps incomplete at run end"
                    )
                    outcome = "failed"
            else:
                target = TaskStatus.CANCELLED if outcome == "cancelled" else TaskStatus.FAILED
                self.task_plan = transition_task(self.task_plan, target, reason=outcome)
        if self._journal_recorder is not None:
            if outcome == "completed":
                self._journal_recorder.task_completed(final_text)
            elif outcome == "cancelled":
                self._journal_recorder.task_cancelled()
            else:
                self._journal_recorder.task_failed(outcome)
        # Automatic terminal feedback for Execution Excellence: the run's
        # lifecycle outcome is always observable, never silently dropped.
        if outcome == "completed":
            self._record_execution_feedback(kind="task_completed")
        elif outcome == "cancelled":
            self._record_execution_feedback(kind="task_cancelled")
        else:
            self._record_execution_feedback(kind="task_failed")

    def _verify_final_answer(self, answer: str) -> tuple[bool, str]:
        """Run the optional verifier, failing closed for an invalid verdict.

        A malformed verifier result is treated as a rejection. When the
        verifier itself raises, the behaviour is controlled by
        ``verifier_fail_closed``: by default (True) the answer is **not**
        accepted (the agent retries or raises ``AnswerNotVerified``), so a
        broken verifier cannot silently approve unverified answers. Set it to
        False to preserve the legacy fail-open behaviour (accept on error).
        """
        assert self.answer_verifier is not None
        task = self._first_user_message() or "Continue the current task"
        try:
            verdict = self.answer_verifier.verify(task, answer, self.plan)
            exception = None
        except Exception as exc:  # noqa: BLE001 - verifier is optional
            verdict, exception = None, exc
        events, result = _interpret_verdict_impl(self, verdict, exception)
        for event, payload in events:
            self._emit(event, payload)
        return result

    def _recall_memory(self, query: str) -> None:
        """Inject relevant memories as a user message before the real task.

        The recall message lands in the history BEFORE the user's own
        message, so the model sees context first. Fail-soft (a broken
        provider never blocks the run): the failure is logged and the event
        ``agent.memory_recall_failed`` is emitted.
        """
        for event, payload in _recall_memory_impl(self, query):
            self._emit(event, payload)

    def _store_memory(self, user_message: str, final_text: str) -> None:
        """Remember the completed Q/A pair; fail-soft like recall."""
        for event, payload in _store_memory_impl(self, user_message, final_text):
            self._emit(event, payload)

    def _maybe_consolidate_memories(self) -> None:
        """Fold accumulated episodic entries into one persistent summary.

        Fail-soft like recall/store: a broken consolidator or provider never
        alters the run outcome.
        """
        for event, payload in _consolidate_memories_impl(self):
            self._emit(event, payload)

    def _clear_working_memory(self) -> None:
        """Remove run-local memories after a run without affecting other tiers."""
        for event, payload in _clear_working_memory_impl(self):
            self._emit(event, payload)

    def _budget_stop_message(self) -> str | None:
        """Check the run budget before an LLM call.

        Returns the graceful-stop final text when the budget is exhausted
        (emitting ``agent.budget_exceeded`` with used/limit details), or
        ``None`` when the next call may proceed. The exception raised by
        :meth:`RunBudget.check` never escapes the loop.
        """
        details, stop_text = budget_check(self.run_budget)
        if stop_text is not None:
            self._emit("agent.budget_exceeded", details or {})
        return stop_text

    def _record_usage(self, response: LLMResponse) -> None:
        """Fold one LLM turn's usage into the agent total + emit a delta."""
        if self.run_budget is not None:
            # Count the call even when the provider reports no usage, so a
            # call-limited budget cannot be bypassed by a usage-silent client.
            self.run_budget.record(response.usage)
        if not response.usage:
            return
        self.usage.record(response.usage)
        # Delta only — totals live in ``agent.usage`` (cumulative across runs).
        self._emit("llm.usage", {"usage": dict(response.usage)})

    def _persist_state(self) -> None:
        """Save the conversation to the configured store, never fatally.

        Only called at replay-valid boundaries (assistant text turn or right
        after tool results), so a resumed history never ends on a dangling
        ``tool_use`` — providers reject those outright. A broken store (disk
        full, permissions) must not kill a run - the failure is logged and
        the loop continues with the in-memory state.
        """
        if self.state_store is not None:
            try:
                self.state_store.save(self.state)
            except Exception as exc:  # noqa: BLE001 - persistence is best-effort
                logger.warning("Failed to persist conversation state: %s", exc)
                self._emit(
                    "agent.state_persist_failed",
                    {"error": redact_secrets(f"{type(exc).__name__}: {exc}")},
                )
        if self.replay_recorder is not None:
            try:
                self.replay_recorder.snapshot(self.state, self._run_id)
            except Exception as exc:  # noqa: BLE001 - replay recording is best-effort
                logger.warning("Failed to persist replay snapshot: %s", exc)
                self._emit(
                    "agent.replay_persist_failed",
                    {"error": redact_secrets(f"{type(exc).__name__}: {exc}")},
                )
        # Crash-recovery checkpoint: capture the active TaskPlan at the same
        # safe boundary as the conversation store (M2, PR #190).
        self._maybe_write_task_checkpoint()

    def _maybe_write_task_checkpoint(self) -> None:
        """Persist a durable checkpoint of the active task plan (fail-soft).

        Writes only when a checkpoint store is wired AND a task plan exists.
        The completed/pending step split is what lets a resumed run skip steps
        that already finished (never re-run).
        """
        if self.checkpoint_store is None or self.task_plan is None:
            return
        try:
            completed = [
                step.step_id
                for step in self.task_plan.steps
                if step.status is StepStatus.COMPLETED
            ]
            pending = [
                step.step_id
                for step in self.task_plan.steps
                if step.status is not StepStatus.COMPLETED
            ]
            journal_seq = 0
            if self.journal is not None:
                entries = self.journal.entries()
                journal_seq = entries[-1].sequence if entries else 0
            record = CheckpointRecord.from_plan(
                task_id=self.task_plan.task_id,
                plan=self.task_plan.to_dict(),
                plan_revision=self.task_plan.revision,
                completed_steps=completed,
                pending_steps=pending,
                runtime_state=checkpoint_runtime_state(self),
                session_id=self.session_id,
                journal_sequence=journal_seq,
            )
            saved_id = self.checkpoint_store.save(record)
            if self._journal_recorder is not None:
                self._journal_recorder.checkpoint_created(saved_id, journal_seq)
        except Exception as exc:  # noqa: BLE001 - durability is best-effort
            logger.warning("Failed to write task checkpoint: %s", exc)
            self._emit(
                "agent.checkpoint_failed",
                {"error": redact_secrets(f"{type(exc).__name__}: {exc}")},
            )

    def _assistant_content(self, response: LLMResponse) -> Any:
        """Build the assistant message ``content`` to store in history.

        Delegates to the shared :func:`kinetic_sdk.agent.orchestrator`.
        """
        return assistant_content(response)

    def _execute_tool_calls(self, calls: list[ToolCall]) -> bool:
        """Execute each tool call in order and append results to the state.

        Returns ``True`` if at least one tool call resulted in an error (used
        by the escalation logic to detect a failing first turn).

        When the run is cancelled mid-batch the remaining calls are NOT
        executed, but each still gets an error ``tool_result`` appended —
        every ``tool_use`` in the history must have its result or providers
        reject the whole conversation on the next call.
        """
        if self.parallel_tool_execution and len(calls) > 1:
            return self._execute_tool_calls_parallel(calls)
        any_error = False
        for index, call in enumerate(calls):
            if self._cancel_event.is_set():
                result = ToolResult(error="skipped: run cancelled")
                self.state.add_tool_result(call.id, self._tool_output_for_state(call, result), is_error=True)
                any_error = True
                continue
            self._emit("agent.tool_call_started", {"name": call.name, "id": call.id})
            try:
                result = self._execute_one(call)
            except PendingConfirmationError:
                # Keep the pending call in the batch checkpoint as well as in
                # ``_pending_confirmation``.  The latter is resolved directly
                # from the human verdict; the former makes the complete
                # unfinalized suffix explicit and durable.
                self._pending_remaining_calls = calls[index:]
                self._save_pending_confirmation_checkpoint()
                raise
            any_error = any_error or result.is_error
            self._emit_tool_call_finished(call, result)
            self.state.add_tool_result(call.id, self._tool_output_for_state(call, result), is_error=result.is_error)
        return any_error

    def _execute_tool_calls_parallel(self, calls: list[ToolCall]) -> bool:
        """Fan a multi-call batch out to the thread pool.

        Ordering guarantees, identical to the sequential path from the
        outside: gating happens per call in order (main thread), results are
        finalized and appended to the state in the model's original order,
        and every event is emitted from the main thread. Only
        ``tool.execute`` itself runs concurrently — a cancelled run still
        cannot preempt in-flight executions, and skipped calls still receive
        their error ``tool_result`` so the history stays valid.
        """
        early_or_skip: dict[int, ToolResult] = {}
        skipped: set[int] = set()
        pending: list[tuple[int, ToolCall, Tool, dict[str, Any]]] = []

        for i, call in enumerate(calls):
            if self._cancel_event.is_set():
                early_or_skip[i] = ToolResult(error="skipped: run cancelled")
                skipped.add(i)
                continue
            self._emit("agent.tool_call_started", {"name": call.name, "id": call.id})
            try:
                tool, arguments, early = self._prepare_call(call)
            except PendingConfirmationError:
                # The gate intentionally runs before dispatching tools.  Do
                # not lose calls that already passed it: execute and record
                # their results before pausing, then checkpoint the pending
                # call and every unprocessed call for a faithful resume.
                self._dispatch_and_record(calls[:i], pending, early_or_skip, skipped)
                self._pending_remaining_calls = calls[i:]
                self._save_pending_confirmation_checkpoint()
                raise
            if early is not None:
                early_or_skip[i] = early
            else:
                assert tool is not None
                pending.append((i, call, tool, arguments))

        # Enforce thread_safe contract when parallel execution is enabled.
        # Tools with thread_safe=False and mutable state must either:
        # - implement clone_for_subagent() so each sub-agent gets its own instance
        # - or be declared thread_safe=True after careful review
        if self.parallel_tool_execution:
            enforce_parallel_thread_safety(tool for _, _, tool, _ in pending)

        return self._dispatch_and_record(calls, pending, early_or_skip, skipped)

    def _dispatch_and_record(
        self,
        calls: list[ToolCall],
        pending: list[tuple[int, ToolCall, Tool, dict[str, Any]]],
        early_or_skip: dict[int, ToolResult],
        skipped: set[int],
    ) -> bool:
        """Run already-gated calls and record their results in call order."""
        any_error = False
        executed: dict[int, ToolResult] = {}
        executed_args: dict[int, dict[str, Any]] = {}
        if pending:
            executor = self._get_executor()
            futures = {}
            for i, call, tool, arguments in pending:
                self._journal_tool_requested(call)
                future = self._submit_timed_tool(executor, tool, arguments)
                if future is None:
                    executed[i] = ToolResult(error="tool execution capacity exhausted")
                    executed_args[i] = arguments
                else:
                    futures[future] = (i, call, tool, arguments, time.perf_counter())
            for future, (i, call, tool, arguments, started) in futures.items():
                executed_args[i] = arguments
                timeout = self._tool_timeout(tool)
                try:
                    if timeout is None:
                        executed[i] = future.result()
                    else:
                        # Wait only the REMAINING time since submit (the
                        # absolute per-call deadline), so a long first result
                        # does not silently extend later calls' budgets.
                        elapsed = time.perf_counter() - started
                        executed[i] = future.result(timeout=timeout - elapsed)
                except FutureTimeoutError:
                    future.cancel()
                    executed[i] = ToolResult(
                        error=(
                            f"Tool {call.name!r} timed out after {timeout}s "
                            "(the call may still be running in the background)"
                        ),
                        duration_seconds=time.perf_counter() - started,
                    )
                except Exception as exc:  # noqa: BLE001 - surface as tool error
                    logger.exception("Tool %s raised", call.name)
                    executed[i] = ToolResult(error=f"{type(exc).__name__}: {exc}")

        for i, call in enumerate(calls):
            if i in early_or_skip:
                result = early_or_skip[i]
                any_error = any_error or result.is_error
                if i not in skipped:
                    self._emit_tool_call_finished(call, result)
                self.state.add_tool_result(call.id, self._tool_output_for_state(call, result), is_error=result.is_error)
                continue
            result = self._retry_transient_tool(call, self._tools[call.name], executed_args[i], executed[i])
            any_error = any_error or result.is_error
            self._finalize_call(call, executed_args[i], result)
            self._emit_tool_call_finished(call, result)
            self.state.add_tool_result(call.id, self._tool_output_for_state(call, result), is_error=result.is_error)
        return any_error

    def _save_pending_confirmation_checkpoint(self) -> None:
        """Refresh a pending-confirmation checkpoint after batch bookkeeping.

        ``_prepare_call`` saves the initial checkpoint before its caller has
        recorded earlier calls or populated the remaining batch suffix.  A
        second save replaces that checkpoint under the same run id with the
        replay-valid state needed by ``resume_from_confirmation``.
        """
        save_pending_confirmation_checkpoint(self)

    def _get_executor(self) -> ThreadPoolExecutor:
        """Lazily create the shared tool-execution thread pool."""
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=8, thread_name_prefix="kinetic-tool"
            )
        return self._executor

    def _submit_timed_tool(
        self, executor: ThreadPoolExecutor, tool: Tool, arguments: dict[str, Any]
    ) -> Future[ToolResult] | None:
        """Submit a timeout-managed tool without allowing an unbounded queue.

        Python cannot safely kill a running thread.  The bounded slot is held
        until the tool actually returns, including after a caller times out,
        so permanently hung tools cannot accumulate threads or queued work.
        """
        if not self._tool_slots.acquire(blocking=False):
            return None
        try:
            future = executor.submit(self._invoke_tool, tool, arguments)
        except Exception:  # noqa: BLE001 - a failed submit must not leak a slot
            self._tool_slots.release()
            raise
        future.add_done_callback(lambda _future: self._tool_slots.release())
        return future

    def _emit_tool_call_finished(self, call: ToolCall, result: ToolResult) -> None:
        self._observe_tool_for_task(call, result)
        self._emit(
            "agent.tool_call_finished",
            {
                "name": call.name,
                "id": call.id,
                "is_error": result.is_error,
                "output_preview": redact_secrets(self._preview(result.output)),
                "duration_seconds": result.duration_seconds,
                "artifacts": result.artifacts,
                "tokens_approx": result.metadata.get("tokens_approx"),
            },
        )
        if self.stuck_detector is not None and self.stuck_detector.check(
            call.name, call.arguments, result
        ):
            self._emit(
                "agent.stuck_detected",
                {"tool_name": call.name, "window": self.stuck_detector.window},
            )
            self._stop_reason = "unproductive_loop"

    def _system_prompt_append(self, results: list[HookResult]) -> str | None:
        """Collect request-local system-prompt additions from LLM hooks."""
        return system_prompt_append(results, self.plan)

    def _execute_one(self, call: ToolCall) -> ToolResult:
        """Dispatch a single tool call, gated by hooks + permission policy.

        Flow per call:

        1. ``BEFORE_TOOL_CALL`` hooks run. A hook may cancel the call
           (``should_continue=False``) or replace the input via
           ``modified_context={"tool_input": {...}}`` — the replacement is
           what gets policy-checked, audited and executed.
        2. The permission policy checks the call; the decision is audit-logged.
        3. ``requires_confirmation=True`` decisions are the Confirmation UX
           extension point: the ``ON_PERMISSION_CHECK`` hooks are consulted,
           and any hook answering ``should_continue=True`` counts as an
           explicit confirmation (e.g. a CLI prompt the user answered "yes").
           With no hooks configured, no hook registered at that point, or all
           hooks declining, the historical safe fallback applies — the call is
           denied with an explanatory message. The SDK core deliberately does
           not ship a concrete confirmation UI; it only provides the hook
           point (see ``kinetic_sdk.security`` for an ``input()``-based
           example).
        4. Allowed calls execute; the result is audit-logged and the
           ``AFTER_TOOL_CALL`` hooks run. Denied/cancelled calls return an
           error :class:`ToolResult` so the model can react, and denials
           emit ``security.permission_denied``.
        """
        tool, arguments, early = self._prepare_call(call)
        if early is not None:
            return early
        assert tool is not None  # guaranteed by _prepare_call's contract
        self._journal_tool_requested(call)
        result = self._run_tool(tool, arguments)
        result = self._retry_transient_tool(call, tool, arguments, result)
        self._finalize_call(call, arguments, result)
        return result

    def _retry_transient_tool(
        self, call: ToolCall, tool: Tool, arguments: dict[str, Any], result: ToolResult
    ) -> ToolResult:
        """Retry explicitly transient tool failures with bounded exponential backoff."""
        retries = 0
        while (
            result.is_error
            and result.failure_category is ToolFailureCategory.TRANSIENT
            and retries < self._max_transient_retries(tool)
            and not self._cancel_event.is_set()
        ):
            retries += 1
            delay = self.transient_retry_backoff_seconds * (2 ** (retries - 1))
            self._emit(
                "agent.tool_retry",
                {"name": call.name, "id": call.id, "attempt": retries, "delay_seconds": delay},
            )
            if delay:
                time.sleep(delay)
            self._tool_attempts[call.id] = retries
            self._journal_tool_requested(call)
            result = self._run_tool(tool, arguments)
        return result

    def _prepare_call(
        self, call: ToolCall
    ) -> tuple[Tool | None, dict[str, Any], ToolResult | None]:
        """Run pre-execution gating for one call, on the CALLER's thread.

        Steps 1-4 of :meth:`_execute_one`: BEFORE_TOOL_CALL hooks, permission
        policy + audit, confirmation fallback, unknown-tool check, and input
        schema validation. Returns ``(tool, arguments, None)`` when the call
        may execute, or ``(None, arguments, error_result)`` when it was
        short-circuited. Pure of thread-unsafe work: safe to run for a whole
        batch before executions are fanned out to the pool.
        """
        arguments = call.arguments
        if self.hooks is not None:
            results = self._trigger_hooks(
                HookPoint.BEFORE_TOOL_CALL,
                HookContext(
                    point=HookPoint.BEFORE_TOOL_CALL,
                    run_id=self._run_id,
                    tool_name=call.name,
                    tool_input=arguments,
                ),
            )
            if any(not r.should_continue for r in results):
                return None, arguments, ToolResult(
                    error=f"Tool call {call.name!r} cancelled by a before_tool_call hook"
                )
            for r in results:
                if r.modified_context and isinstance(
                    r.modified_context.get("tool_input"), dict
                ):
                    arguments = r.modified_context["tool_input"]

        decision = self.permission_policy.check(call.name, arguments)
        self.audit_logger.log_tool_call(call.name, arguments, decision, _utcnow())
        if not decision.allowed:
            return None, arguments, self._deny_call(call, decision.reason, arguments)
        # Unified enterprise security gate (P0): the legacy permission policy
        # AND any configured EnterpriseSecurity must BOTH allow the call.
        # A deny here is a hard authorization failure — no confirmation UX.
        auth = enforce_tool_security(self, call.name, arguments)
        if auth.configured and not auth.allowed:
            self._emit(
                "security.denied",
                {
                    "tool_name": call.name,
                    "deny_kind": auth.deny_kind,
                    "reason": redact_secrets(auth.reason),
                },
            )
            return None, arguments, self._deny_call(
                call, f"enterprise security denied: {auth.reason}", arguments
            )
        confirmation = self._confirmation_status(call, arguments, decision)
        if decision.requires_confirmation and confirmation == "no_hook" and self.checkpoint_manager is not None:
            self._pending_confirmation = (call, dict(arguments), decision)
            checkpoint_id = self.checkpoint_manager.save(self)
            raise PendingConfirmationError(call, arguments, decision, checkpoint_id)
        if decision.requires_confirmation and confirmation != "approved":
            return None, arguments, self._deny_call(
                call,
                "requires manual confirmation, not yet supported in automated "
                f"mode ({decision.reason})",
                arguments,
            )

        tool = self._tools.get(call.name)
        if tool is None:
            logger.error("Unknown tool requested: %s", call.name)
            return None, arguments, ToolResult(error=f"Unknown tool: {call.name}")
        if self._circuit_is_open(tool):
            return None, arguments, ToolResult(
                error=f"Circuit breaker open for tool {call.name!r}",
                failure_category=ToolFailureCategory.PERMANENT,
            )
        if self.validate_tool_inputs:
            problems = validate_tool_input(tool.parameters, arguments)
            if problems:
                result = ToolResult(error="invalid tool input: " + "; ".join(problems))
                self.audit_logger.log_tool_result(call.name, result, _utcnow())
                return None, arguments, result
        return tool, arguments, None

    def _finalize_call(
        self, call: ToolCall, arguments: dict[str, Any], result: ToolResult
    ) -> None:
        """Audit + AFTER_TOOL_CALL hooks for an EXECUTED call (main thread)."""
        self.audit_logger.log_tool_result(call.name, result, _utcnow())
        self._record_circuit_result(call.name, self._tools[call.name], result)
        self._trigger_hooks(
            HookPoint.AFTER_TOOL_CALL,
            HookContext(
                point=HookPoint.AFTER_TOOL_CALL,
                run_id=self._run_id,
                tool_name=call.name,
                tool_input=arguments,
                tool_result=result,
            ),
        )
        # Automatic structured feedback for Execution Excellence: every real
        # tool outcome (success / failure / post-retry) is reported without
        # the caller remembering to call offer_execution_feedback().
        self._record_execution_feedback(
            kind="tool_success" if not result.is_error else "tool_failure",
            tool_name=call.name,
            result=result,
            retry_count=self._tool_attempts.get(call.id, 0),
        )

    def _run_tool(self, tool: Tool, arguments: dict[str, Any]) -> ToolResult:
        """Run ``tool.execute`` directly, or under a wall-clock timeout.

        With ``tool_timeout`` set the call runs on a shared thread pool and
        the loop only waits up to the timeout. A timed-out call returns an
        error result so the model can react; the worker thread itself is NOT
        killed (Python has no safe thread kill), so a tool that hangs forever
        retains one bounded execution slot — the timeout protects the loop,
        not the tool process. Tools wrapping subprocesses/network should
        enforce their own real timeout too (``GitTool`` already does).
        """
        timeout = self._tool_timeout(tool)
        if timeout is None:
            return self._invoke_tool(tool, arguments)
        future = self._submit_timed_tool(self._get_executor(), tool, arguments)
        if future is None:
            return ToolResult(error="tool execution capacity exhausted")
        started = time.perf_counter()
        try:
            return future.result(timeout=timeout)
        except FutureTimeoutError:
            future.cancel()
            return ToolResult(
                error=(
                    f"Tool {tool.name!r} timed out after {timeout}s "
                    "(the call may still be running in the background; capacity is bounded)"
                ),
                duration_seconds=time.perf_counter() - started,
            )

    def _invoke_tool(self, tool: Tool, arguments: dict[str, Any]) -> ToolResult:
        """Invoke a tool once, normalising duration and unexpected exceptions.

        When a durable :attr:`tool_execution_registry` is configured AND the
        tool is a write/destructive one carrying an idempotency key, the
        dispatch is gated (M4): a SUCCEEDED/UNKNOWN outcome or a
        non-idempotent/unknown side effect is never re-run — the recorded
        outcome is returned instead, preventing a duplicate side effect.
        """
        started = time.perf_counter()
        registry_key: str | None = None
        if self._accepts_idempotency_key(tool) and self._needs_idempotency_key(tool):
            registry_key = self._idempotency_key(tool, arguments)
            if (
                self.tool_execution_registry is not None
                and not self.tool_execution_registry.should_execute(registry_key)
            ):
                return ToolResult(
                    error=(
                        f"skipped: tool execution already has a known outcome "
                        f"for idempotency key {registry_key[:8]}"
                    )
                )
        try:
            kwargs = dict(arguments)
            if registry_key is not None:
                kwargs["idempotency_key"] = registry_key
                if self.tool_execution_registry is not None:
                    self.tool_execution_registry.record_attempt(
                        registry_key,
                        new_tool_execution_id(
                            self.task_plan.task_id if self.task_plan else None,
                            None,
                            tool.name,
                        ),
                        classify_side_effect(tool),
                    )
            result = tool.execute(**kwargs)
            if not isinstance(result, ToolResult):
                result = ToolResult(output=result)
            if registry_key is not None and self.tool_execution_registry is not None:
                self.tool_execution_registry.record_outcome(
                    registry_key,
                    ExecutionOutcome.FAILED if result.is_error else ExecutionOutcome.SUCCEEDED,
                )
        except Exception as exc:  # noqa: BLE001 - surface as tool error
            logger.exception("Tool %s raised", tool.name)
            result = ToolResult(error=f"{type(exc).__name__}: {exc}")
            if registry_key is not None and self.tool_execution_registry is not None:
                # Outcome genuinely unknown (maybe a side effect happened).
                self.tool_execution_registry.record_outcome(registry_key, ExecutionOutcome.UNKNOWN)
        # Stamp the measurement (and a crude output-token estimate) on a COPY:
        # a tool may return a shared/cached ToolResult instance, and mutating
        # it would race concurrent calls and corrupt the preceding callers'
        # duration. ``tokens_approx`` lets the model/UI gauge context cost.
        return replace(
            result,
            duration_seconds=time.perf_counter() - started,
            metadata={
                **result.metadata,
                "tokens_approx": estimate_tokens(self._format_tool_output(result)),
            },
        )

    def _tool_timeout(self, tool: Tool) -> float | None:
        return resolve_tool_timeout(tool.execution_policy, self.tool_timeout)

    def _max_transient_retries(self, tool: Tool) -> int:
        return resolve_max_transient_retries(tool.execution_policy, self.max_transient_retries)

    def _circuit_is_open(self, tool: Tool) -> bool:
        return circuit_is_open(
            tool.execution_policy, self._circuit_breakers, tool.name
        )

    def _record_circuit_result(self, name: str, tool: Tool, result: ToolResult) -> None:
        record_circuit_result(
            tool.execution_policy, self._circuit_breakers, name, result
        )

    @staticmethod
    def _accepts_idempotency_key(tool: Tool) -> bool:
        return accepts_idempotency_key(tool)

    @staticmethod
    def _needs_idempotency_key(tool: Tool) -> bool:
        return needs_idempotency_key(tool)

    def _idempotency_key(self, tool: Tool, arguments: dict[str, Any]) -> str:
        return idempotency_key(tool, arguments, self._run_id)

    def _trigger_hooks(self, point: HookPoint, context: HookContext) -> list[HookResult]:
        """Run the hooks registered for *point*, or nothing when unconfigured."""
        if self.hooks is None:
            return []
        return self.hooks.trigger(point, context)

    def _confirmation_status(
        self, call: ToolCall, arguments: dict[str, Any], decision: PermissionDecision
    ) -> Literal["approved", "denied", "no_hook"]:
        """Ask ``ON_PERMISSION_CHECK`` hooks to confirm a flagged tool call.

        Distinguishes an explicit decline from a UI that did not decide.  The
        latter can safely become a durable pending checkpoint; the former
        must retain the immediate-denial behaviour.
        """
        if self.hooks is None:
            return "no_hook"
        if not self.hooks.hooks_for(HookPoint.ON_PERMISSION_CHECK):
            return "no_hook"
        results = self._trigger_hooks(
            HookPoint.ON_PERMISSION_CHECK,
            HookContext(
                point=HookPoint.ON_PERMISSION_CHECK,
                run_id=self._run_id,
                tool_name=call.name,
                tool_input=arguments,
                permission_decision=decision,
            ),
        )
        return confirmation_decision(results)

    def _checkpoint_runtime_state(self) -> dict[str, Any]:
        """Return JSON-compatible runtime fields absent from ConversationState."""
        return checkpoint_runtime_state(self)

    def _restore_checkpoint_runtime_state(self, run_id: str, runtime: dict[str, Any]) -> None:
        """Restore a checkpoint without classifying again or allocating a new id."""
        restore_checkpoint_runtime_state(self, run_id, runtime)

    def _resolve_pending_confirmation(self, approved: bool) -> None:
        """Apply a human verdict to the saved call before the next LLM turn."""
        if self._pending_confirmation is None:
            raise ValueError("Checkpoint has no pending confirmation")
        call, arguments, _decision = self._pending_confirmation
        self._pending_confirmation = None
        tool = self._tools.get(call.name)
        if approved and tool is not None:
            result = self._run_tool(tool, arguments)
            result = self._retry_transient_tool(call, tool, arguments, result)
            self._finalize_call(call, arguments, result)
        elif approved:
            result = ToolResult(error=f"Unknown tool: {call.name}")
        else:
            result = self._deny_call(call, "confirmation declined by user", arguments)
        self._emit_tool_call_finished(call, result)
        self.state.add_tool_result(call.id, self._tool_output_for_state(call, result), is_error=result.is_error)
        remaining = self._pending_remaining_calls
        self._pending_remaining_calls = []
        # Checkpoints retain the complete unfinalized suffix, including this
        # call.  It was just resolved from the human verdict, so dispatch only
        # the trailing calls and never emit a duplicate tool result.
        remaining = trim_resolved_call(remaining, call.id)
        if remaining:
            self._execute_tool_calls(remaining)
        self._persist_state()

    def _deny_call(
        self, call: ToolCall, reason: str, tool_input: dict[str, Any] | None = None
    ) -> ToolResult:
        """Audit-log + emit a denial and build the error result for the model."""
        event, result = deny_call(self, call, reason, tool_input)
        if event:
            self._emit(*event)
        return result

    @staticmethod
    def _format_tool_output(result: ToolResult) -> str:
        """Serialise a ToolResult to a string the model can read back."""
        return format_tool_output(result)

    def _tool_output_for_state(self, call: ToolCall, result: ToolResult) -> str:
        """Format and structurally fence external tool output before storage."""
        return tool_output_for_state(call, result, self.injection_guard)

    @staticmethod
    def _preview(value: Any, limit: int = 200) -> str:
        """Truncate a value to a short string for event payloads/logs."""
        return preview(value, limit)

    @property
    def run_id(self) -> str | None:
        """UUID of the current/last :meth:`run`, or ``None`` before any run."""
        return self._run_id

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        """Publish a lifecycle event if a bus is attached.

        When a run is in flight its ``run_id`` is added to the payload so
        observability subscribers can group events per run. Existing payload
        fields are left untouched.
        """
        if self.event_bus is None:
            return
        if self._run_id is not None:
            payload = {**payload, "run_id": self._run_id}
        # Cross-module task correlation (M5): while a task plan is active every
        # event carries its stable task_id so observability can group by task.
        if self.task_plan is not None and "task_id" not in payload:
            payload = {**payload, "task_id": self.task_plan.task_id}
        self.event_bus.publish(Event(type=event_type, payload=payload, source="agent"))
