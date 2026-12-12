"""The async Kinetic agent: a fully non-blocking tool-calling loop.

:class:`AsyncAgent` is the async twin of
:class:`~kinetic_sdk.agent.agent.Agent`. It implements the SAME feature set
with the SAME semantics — FLASH/MAX routing and escalation, sticky MAX,
planning and answer verification, stuck-loop detection, retry/circuit-breaker
tool recovery, injection fencing, checkpointed confirmation, inbox/pause,
context compaction, hooks, permission policy + confirmation, audit,
observability, schema validation, cancellation, state persistence and
streaming — so behaviour is identical from the outside; only the mechanics
differ:

* The LLM is an :class:`~kinetic_sdk.llm.client.AsyncLLMClient` — every
  model turn is awaited, never blocking the event loop. A plain sync
  :class:`~kinetic_sdk.llm.client.LLMClient` is accepted too and wrapped in
  :class:`~kinetic_sdk.llm.async_client.SyncToAsyncLLMClient`
  automatically.
* Tools run through :meth:`Tool.execute_async` (default: the sync
  ``execute`` in a worker thread; natively async tools override it).
* Hooks run through :meth:`HookRegistry.trigger_async`, so coroutine hooks
  are awaited properly (the sync loop rejects them with a warning).
* Events are published via :meth:`EventBus.publish_async`, so coroutine
  subscribers are awaited instead of skipped.
* Parallel tool execution uses ``asyncio.gather`` instead of a thread pool,
  and a tool timeout cancels a native-async tool for real (a thread-bridged
  sync tool keeps running in the background — Python cannot kill threads).
* The classifier is an :class:`AsyncTaskClassifier`; a sync
  :class:`~kinetic_sdk.agent.classifier.TaskClassifier` is bridged with
  ``asyncio.to_thread``.

Concurrency note: like the sync ``Agent`` (and like ``EventBus`` itself),
one ``AsyncAgent`` instance is NOT re-entrant — do not drive two ``run()``
coroutines on the same instance concurrently. Create one agent per
concurrent task; independent agents run concurrently just fine.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Iterable, Literal

from kinetic_sdk.agent.agent import AnswerNotVerifiedError
from kinetic_sdk.agent.async_classifier import (
    AsyncDefaultClassifier,
    AsyncTaskClassifier,
)
from kinetic_sdk.agent.budget import RunBudget
from kinetic_sdk.agent.checkpoint import (
    checkpoint_runtime_state,
    restore_checkpoint_runtime_state,
    save_pending_confirmation_checkpoint,
    trim_resolved_call,
)
from kinetic_sdk.agent.checkpoint_store import CheckpointRecord, CheckpointStore
from kinetic_sdk.agent.classifier import TaskClassifier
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
from kinetic_sdk.context import assemble_request, validate_state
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
from kinetic_sdk.llm.async_client import SyncToAsyncLLMClient
from kinetic_sdk.llm.client import (
    AsyncLLMClient,
    LLMClient,
    LLMResponse,
    ToolCall,
)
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

#: Same request-local reflection suffix as the sync agent — appended to the
#: system prompt, never written into history.
_REFLECTION_INSTRUCTION = (
    "REFLECTION — your previous tool call(s) failed. Before acting again:\n"
    "1. State the likely cause (missing precondition, bad arguments, capacity).\n"
    "2. State what you will change.\n"
    "Do not repeat the exact failing call with the same arguments."
)

if TYPE_CHECKING:
    from kinetic_sdk.replay.checkpoint import CheckpointManager


def _utcnow() -> datetime:
    """Current UTC time (audit entries always use tz-aware ISO timestamps)."""
    return datetime.now(timezone.utc)


class _SyncClassifierBridge(AsyncTaskClassifier):
    """Bridge a synchronous :class:`TaskClassifier` into the async interface.

    The wrapped classifier's ``classify`` runs in a worker thread so a
    blocking (e.g. HTTP) classification call never stalls the event loop.
    The inner classifier's alias is preserved so log lines stay identical.
    """

    def __init__(self, inner: TaskClassifier) -> None:
        self.inner = inner
        self.alias = inner.alias

    async def classify(self, task: str):
        return await asyncio.to_thread(self.inner.classify, task)


class AsyncAgent:
    """A tool-calling agent driven by an :class:`AsyncLLMClient`.

    Args mirror :class:`~kinetic_sdk.agent.agent.Agent` — see that class for
    the full semantics of every option. Differences:

    * ``llm`` may be an :class:`AsyncLLMClient` OR a plain sync
      :class:`LLMClient` (auto-wrapped in
      :class:`~kinetic_sdk.llm.async_client.SyncToAsyncLLMClient`).
    * ``classifier`` may be an :class:`AsyncTaskClassifier` OR a sync
      :class:`~kinetic_sdk.agent.classifier.TaskClassifier` (auto-bridged
      via a worker thread). Default: :class:`AsyncDefaultClassifier`
      (always MAX), matching the sync agent's conservative default.
    * ``parallel_tool_execution=True`` fans a tool-call batch out with
      ``asyncio.gather`` — no thread pool involved for native-async tools.
    * ``tool_timeout`` uses ``asyncio.wait_for``: a timed-out NATIVE-async
      tool is cancelled for real; a thread-bridged sync tool is abandoned
      but keeps running in the background (documented, same as sync).

    Attributes:
        mode: Current :class:`AgentMode` (set once per run by the
            classifier; FLASH -> MAX escalation only, never the reverse).
        enable_extended_reasoning: Mode-driven flag (False in FLASH).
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
        llm: AsyncLLMClient | LLMClient,
        tools: Iterable[Tool] | None = None,
        state: ConversationState | None = None,
        event_bus: EventBus | None = None,
        classifier: AsyncTaskClassifier | TaskClassifier | None = None,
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
        validate_tool_inputs: bool = True,
        validate_context: bool = True,
        parallel_tool_execution: bool = False,
        memory: MemoryProvider | None = None,
        memory_recall_limit: int = 3,
        memory_consolidator: MemoryConsolidator | None = None,
        reflection_on_error: bool = True,
        run_budget: RunBudget | None = None,
        checkpoint_manager: CheckpointManager | None = None,
        stuck_detector: StuckDetector | None = None,
        planner: PlanStrategy | None = None,
        answer_verifier: AnswerVerifier | None = None,
        max_verification_retries: int = 1,
        verifier_fail_closed: bool = True,
        verification_required: bool = False,
        consecutive_tool_error_guidance: int = 3,
        max_transient_retries: int = 2,
        transient_retry_backoff_seconds: float = 0.25,
        injection_guard: InjectionGuard | bool | None = None,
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
        if isinstance(llm, AsyncLLMClient):
            self.llm: AsyncLLMClient = llm
        elif isinstance(llm, LLMClient):
            self.llm = SyncToAsyncLLMClient(llm)
        else:
            raise TypeError(
                "llm must be an AsyncLLMClient or LLMClient, "
                f"got {type(llm).__name__}"
            )
        #: Optional persistence backend — same contract as the sync agent:
        #: resumed at construction when no explicit ``state`` is given and
        #: saved after every turn at replay-valid boundaries; store failures
        #: are logged, never fatal.
        self.state_store = state_store
        # NOTE: ``is not None``, not truthiness — ConversationState defines
        # __len__, so an empty state is falsy but still valid.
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
        self.checkpoint_manager = checkpoint_manager
        if classifier is None:
            self.classifier: AsyncTaskClassifier = AsyncDefaultClassifier()
        elif isinstance(classifier, AsyncTaskClassifier):
            self.classifier = classifier
        elif isinstance(classifier, TaskClassifier):
            self.classifier = _SyncClassifierBridge(classifier)
        else:
            raise TypeError(
                "classifier must be an AsyncTaskClassifier or TaskClassifier, "
                f"got {type(classifier).__name__}"
            )
        self.context_manager: ContextManager = (
            context_manager if context_manager is not None else SimpleTruncateContextManager()
        )
        if isinstance(self.context_manager, SummarizingContextManager) and (
            self.context_manager.event_bus is None
        ):
            # Route summarization-failure events through the agent's bus.
            self.context_manager.event_bus = self.event_bus
        self.model_context_limit: int = (
            model_context_limit if model_context_limit is not None else self.DEFAULT_MODEL_CONTEXT_LIMIT
        )
        self.validate_context = validate_context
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
        #: Per-call wall-clock limit for ``Tool.execute_async``. ``None``
        #: disables the guard. On expiry the loop receives an error
        #: ToolResult and continues; a native-async tool is cancelled for
        #: real, a thread-bridged sync tool keeps running in the background.
        self.tool_timeout = tool_timeout
        #: When True, a batch of tool calls in one model turn is fanned out
        #: with ``asyncio.gather`` instead of running strictly in order.
        #: Gating (hooks, policy, confirmation, validation) still runs
        #: sequentially BEFORE anything executes; results are finalized
        #: (audit, AFTER hooks, state, events) in the model's original
        #: order. OPT-IN: tools sharing mutable state are not sound under
        #: concurrent execution.
        self.parallel_tool_execution = parallel_tool_execution
        #: Validate model-supplied arguments against each tool's declared
        #: JSON schema before executing (see ``tool/validation.py``).
        self.validate_tool_inputs = validate_tool_inputs
        #: Bounds how many tool executions a parallel batch may start at once,
        #: mirroring the sync agent's ``BoundedSemaphore``: beyond this many
        #: concurrent calls the overflow gets an immediate "capacity
        #: exhausted" error instead of unbounded fan-out.
        self._tool_slots = threading.BoundedSemaphore(8)
        #: Cooperative cancellation flag, set via :meth:`cancel` from any
        #: task. Checked between iterations and between tool calls.
        self._cancel_event = asyncio.Event()
        #: Re-entrancy guard: one run() at a time per instance (concurrent
        #: runs on the same AsyncAgent are refused, mirroring the sync Agent).
        self._run_lock = asyncio.Lock()
        self._pause_event = asyncio.Event()
        self._pause_event.set()
        self._inbox: asyncio.Queue[str] = asyncio.Queue()
        #: UUID of the in-flight (or most recent) :meth:`run`; ``None``
        #: before the first run. Every event emitted during a run carries it.
        self._run_id: str | None = None
        self._resuming_checkpoint = False
        self._pending_confirmation: tuple[ToolCall, dict[str, Any], PermissionDecision] | None = None
        self._pending_remaining_calls: list[ToolCall] = []
        # User override of the iteration cap. ``None`` => let routing pick
        # per mode. Stored separately so an escalation can re-derive the cap.
        self._max_iterations_override: int | None = max_iterations
        self.max_iterations: int = max_iterations if max_iterations is not None else self.MODE_MAX_ITERATIONS[AgentMode.MAX]
        self.mode: AgentMode = AgentMode.MAX
        self.enable_extended_reasoning: bool = True
        #: Once any run of this conversation classified MAX (or escalated to
        #: it), later runs never route back to FLASH. Set on successful MAX
        #: classification and on escalation - NOT on the exception fallback.
        self._sticky_max: bool = False
        #: Running LLM usage totals across all runs (per-run data is in the
        #: ``llm.usage`` events; see ``llm/usage.py``).
        self.usage = UsageAccumulator()
        #: Parsed final answer of the last ``run(output_schema=...)`` (None
        #: when no schema was requested or validation ultimately failed).
        self.structured_output: Any = None
        #: Parsed verification evidence from the last run when the agent
        #: was required to prove it completed its work (same contract as the
        #: sync agent).
        self.verification_evidence: VerificationEvidence | None = None
        #: Request-local flag: verification was enforced for THIS run.
        self._effective_verify: bool = False
        #: Rich outcome of the most recent run (see
        #: :class:`~kinetic_sdk.agent.result.AgentResult`); ``None`` before
        #: the first run finishes — mirrors the sync Agent.
        self.last_result: AgentResult | None = None
        self._run_started: float | None = None
        #: Optional long-term memory (recall before runs, store after).
        self.memory = memory
        self.memory_recall_limit = memory_recall_limit
        #: Optional episodic->persistent summariser (see ``memory/``). When a
        #: consolidator is given, a run folds episodic entries into one
        #: persistent summary after storing its Q/A pair (emits
        #: ``agent.memory_consolidated``).
        self.memory_consolidator = memory_consolidator
        #: When True (default), the LLM call immediately following a turn
        #: whose tool batch failed gets a request-local reflection nudge in
        #: its system prompt (never written into history).
        self.reflection_on_error = reflection_on_error
        self._pending_reflection = False
        #: Request-local output schema active during a structured-output run
        #: (set per-run, cleared on exit). Declared here so the type is stable.
        self._active_output_schema: dict[str, Any] | None = None
        #: Optional root-run cost guardrail — same contract as the sync
        #: Agent: checked before every LLM call; exhaustion stops the run
        #: gracefully with ``agent.budget_exceeded`` and an explanatory
        #: final text. ``None`` (default) = unlimited.
        self.run_budget = run_budget
        self.stuck_detector = stuck_detector
        if max_transient_retries < 0:
            raise ValueError("max_transient_retries must be non-negative")
        if transient_retry_backoff_seconds < 0:
            raise ValueError("transient_retry_backoff_seconds must be non-negative")
        self.max_transient_retries = max_transient_retries
        self.transient_retry_backoff_seconds = transient_retry_backoff_seconds
        self._circuit_breakers: dict[str, tuple[int, float | None]] = {}
        self._stop_reason: str | None = None
        if max_verification_retries < 0:
            raise ValueError("max_verification_retries must be non-negative")
        self.planner = planner
        self.answer_verifier = answer_verifier
        self.max_verification_retries = max_verification_retries
        #: When True (default), a verifier that raises is treated as a
        #: rejection so it cannot silently approve unverified answers. Set to
        #: False to fail open (accept on verifier error).
        self.verifier_fail_closed = verifier_fail_closed
        #: Verifying a run requires proof (changed files, commands, a passing
        #: test result) in the final answer — mirrors the sync Agent.
        self.verification_required: bool = verification_required
        if consecutive_tool_error_guidance < 0:
            raise ValueError("consecutive_tool_error_guidance must be non-negative")
        #: Inject a strategy-change message after this many consecutive tool
        #: errors (0 disables the guidance) — mirrors the sync Agent.
        self.consecutive_tool_error_guidance = consecutive_tool_error_guidance
        self._consecutive_tool_errors = 0
        self.plan: Plan | None = None
        self.injection_guard: InjectionGuard | None = (
            None if injection_guard is False else injection_guard if isinstance(injection_guard, InjectionGuard) else InjectionGuard()
        )
        #: Optional per-turn reasoning-effort policy (mirrors the sync agent).
        self.effort_policy = effort_policy
        #: Optional durable execution journal (see :mod:`journal`).
        self.journal = journal
        self._journal_recorder: JournalRecorder | None = None
        #: Persistent crash-recovery checkpoint store (M2) + session/tool
        #: registry wiring (mirrors the sync agent).
        self.checkpoint_store = checkpoint_store
        self.session_id = session_id
        self.tool_execution_registry = tool_execution_registry
        self.intelligence = intelligence
        self.intelligence_result: Any | None = None
        self._intelligence_brief = ""
        #: Optional Execution Excellence orchestrator (PR #193), advisory.
        self.execution_excellence = execution_excellence
        self.exec_result: Any | None = None
        self.autonomy = autonomy
        self.autonomy_result: Any | None = None
        self.autonomy_action: Any | None = None
        self.autonomy_stopped = False
        if autonomy_replan_limit < 0:
            raise ValueError("autonomy_replan_limit must be >= 0")
        self.autonomy_replan_limit = autonomy_replan_limit
        if autonomy_timeout is not None and autonomy_timeout <= 0:
            raise ValueError("autonomy_timeout must be positive when set")
        self.autonomy_timeout = autonomy_timeout
        self._replan_used = 0
        self._replan_pending = False
        self.multi_agent = multi_agent
        self.multi_agent_result: Any | None = None
        self.multi_agent_participants: list[Any] | None = (
            list(multi_agent_participants) if multi_agent_participants is not None else None
        )
        #: Unified enterprise security gate (P0) — same fail-closed contract as
        #: the sync agent: when set, every tool call must pass BOTH the legacy
        #: permission policy and the enterprise security gate.
        self.security = security
        self.security_require_tenant = security_require_tenant
        self.security_require_known_resource = security_require_known_resource
        self.security_require_known_principal = security_require_known_principal
        self.agent_id = agent_id
        self.security_context = security_context
        if agent_principal is not None and security_context is None:
            self.security_context = build_security_context(
                agent_principal, correlation_id=self.agent_id or session_id
            )
        if security is not None and self.security_context is None:
            self.security_context = None  # no identity => deny-all (safe default)
        if execution_feedback_limit <= 0:
            raise ValueError("execution_feedback_limit must be positive")
        self.execution_feedback_limit = execution_feedback_limit
        self._execution_feedback_store: Any = None
        feedback_store_for(self, execution_feedback_limit)
        self._restored_plan: TaskPlan | None = None
        self._tool_attempts: dict[str, int] = {}
        #: Optional explicit task planner (see :mod:`task`).
        self.task_planner = task_planner
        self.task_plan: TaskPlan | None = None
        self.replanning_policy = replanning_policy
        self.completion_policy = completion_policy
        if max_completion_retries < 0:
            raise ValueError("max_completion_retries must be non-negative")
        self.max_completion_retries = max_completion_retries
        self._completion_retries_left = max_completion_retries

        tool_list = list(tools or [])
        self._tools: dict[str, Tool] = {}
        for tool in tool_list:
            tool = self._adopt_delegate(tool)
            if tool.name in self._tools:
                raise ValueError(f"Duplicate tool name: {tool.name!r}")
            self._tools[tool.name] = tool
        if self.security is not None and self.security_require_known_resource:
            for name in self._tools:
                self.security.register_resource(name)

    # --- public API ---------------------------------------------------

    def add_tool(self, tool: Tool) -> None:
        """Register an additional tool at runtime.

        Raises if a tool with the same name is already registered.
        """
        tool = self._adopt_delegate(tool)
        if tool.name in self._tools:
            raise ValueError(f"Duplicate tool name: {tool.name!r}")
        self._tools[tool.name] = tool
        if self.security is not None and self.security_require_known_resource:
            self.security.register_resource(tool.name)

    def _adopt_delegate(self, tool: Tool) -> Tool:
        """Upgrade a SYNC :class:`DelegateTool` to an async-native subclass.

        Delegation in an async agent must not run the child's sync loop in a
        worker thread: the sync ``execute`` only bridges via ``asyncio.to_thread``.
        When a sync ``DelegateTool`` is handed to an :class:`AsyncAgent`, it is
        transparently re-contained as an :class:`AsyncDelegateTool` (same spec
        registry / budget / breaker / llm factory) and bound to this agent, so
        the parent loop awaits the sub-agent natively. A tool that is already
        async-native, or any non-delegate tool, is returned unchanged.
        """
        from kinetic_sdk.subagent.async_tool import AsyncDelegateTool
        from kinetic_sdk.subagent.tool import DelegateTool

        if not isinstance(tool, DelegateTool) or isinstance(tool, AsyncDelegateTool):
            return tool
        upgraded = AsyncDelegateTool(
            tool.subagent_specs,
            budget=tool.budget,
            max_consecutive_repeats=tool._max_consecutive_repeats,
            llm_factory=tool._llm_factory,
            charge_root_tool_calls=tool._charge_root_tool_calls,
        )
        upgraded.bind(self)
        return upgraded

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

    async def run(
        self,
        user_message: str | None = None,
        *,
        stream: bool = False,
        output_schema: dict[str, Any] | None = None,
        structured_retries: int | None = None,
        verify: bool | None = None,
    ) -> str:
        """Run the async agent loop (see :meth:`_run_with_guard`).

        Non-re-entrant: one :meth:`run` at a time per instance; a concurrent
        call raises :class:`RuntimeError` instead of racing on shared state.
        """
        if self._run_lock.locked():
            raise RuntimeError(
                "AsyncAgent.run() is not re-entrant on a single instance; "
                "create a separate AsyncAgent per concurrent run"
            )
        try:
            async with self._run_lock:
                return await self._run_with_guard(
                    user_message,
                    stream=stream,
                    output_schema=output_schema,
                    structured_retries=structured_retries,
                    verify=verify,
                )
        finally:
            self._active_output_schema = None

    async def _run_with_guard(
        self,
        user_message: str | None = None,
        *,
        stream: bool = False,
        output_schema: dict[str, Any] | None = None,
        structured_retries: int | None = None,
        verify: bool | None = None,
    ) -> str:
        """Run the agent loop until the model stops calling tools.

        Semantics are identical to :meth:`Agent.run`: the task is classified
        exactly once before the first turn (FLASH/MAX routing, sticky MAX,
        mid-run FLASH -> MAX escalation on first-turn tool errors or after
        :attr:`FLASH_ESCALATION_THRESHOLD` unanswered iterations), every turn
        emits the same events, and the final assistant text is returned.

        Args:
            user_message: Optional user turn to append before running. Pass
                ``None`` to continue an existing conversation.
            stream: When ``True``, LLM turns use ``chat_stream()`` and every
                text chunk is published in real time as an
                ``agent.text_delta`` event (payload: ``{"delta": str}``).
                Clients without streaming support fall back to a plain
                ``chat()`` call (logged, no deltas emitted).
            verify: When ``True`` the final structured answer must carry proof
                of completion (see :attr:`verification_required`); ``None``
                defers to the constructor flag, overriding it per-run.

        Returns:
            The final assistant text. On ``max_iterations`` the last text
            seen (possibly empty) is returned and ``agent.error`` is
            published; on :meth:`cancel` the best text so far is returned
            and ``agent.cancelled`` is published.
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
        if user_message is not None and self.memory is not None:
            await self._recall_memory(user_message)
        self._active_output_schema = (
            output_schema if output_schema is not None and can_use_output_tool(output_schema) else None
        )
        # Goal-understanding / strategy seed (opt-in intelligence engine).
        if (
            self.intelligence is not None
            and user_message is not None
            and not resuming
        ):
            self.intelligence_result = await asyncio.to_thread(
                self.intelligence.run,
                IntelligenceContext(task_id=self.session_id or str(self._run_id or ""), session_id=self.session_id),
                task=user_message,
                tools=self.tool_schemas(),
            )
            brief = (
                intelligence_goal_brief(self.intelligence_result)
                if self.intelligence_result is not None
                else ""
            )
            self._intelligence_brief = brief
            if brief:
                await self._emit(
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
            self._cancel_event.clear()
            self._stop_reason = None
            self._run_id = str(uuid.uuid4())
            self._run_started = time.perf_counter()
            await self._trigger_hooks(
                HookPoint.BEFORE_RUN,
                HookContext(
                    point=HookPoint.BEFORE_RUN, run_id=self._run_id, user_message=user_message
                ),
            )
            await self._classify_and_route(user_message)
            self._pending_reflection = False
            self.autonomy_action = None
            self.autonomy_stopped = False
            self._replan_used = 0
            self._replan_pending = False
            self.plan = await self._create_plan(user_message)
            if self.plan is not None:
                self.state.metadata["plan"] = self.plan.to_prompt()
            else:
                self.state.metadata.pop("plan", None)
            await self._setup_task_execution(user_message)
            # Controlled engine stages (opt-in, advisory) — same contract as
            # the sync agent, run off the event loop so sync engine code can
            # never block it.
            task_hint = user_message or self._first_user_message() or "Continue the current task"
            await self._run_engine_stages(task_hint)
            await self._emit(
                "agent.run_started",
                {"mode": self.mode.value, "tools": list(self._tools), "max_iterations": self.max_iterations},
            )
            if self.autonomy_stopped:
                # Autonomy proposed STOP before any work — end the run gracefully
                # with no fabricated answer.
                await self._emit("agent.autonomy_stop", {"stage": "start"})
                final_text = ""
                await self._trigger_hooks(
                    HookPoint.AFTER_RUN,
                    HookContext(point=HookPoint.AFTER_RUN, run_id=self._run_id, final_text=final_text),
                )
                await self._emit("agent.run_finished", {"final_text": final_text, "mode": self.mode.value})
                self.last_result = self._build_result(final_text=final_text)
                return final_text

        else:
            # Crash-resume path: reuse the plan restored from a checkpoint so
            # completed steps are never re-run; wire the journal recorder to
            # the same task_id.
            await self._setup_task_execution(user_message)

        final_text = ""
        try:
            final_text = await self._run_loop(
                stream=stream,
                output_schema=output_schema,
                structured_retries=structured_retries,
            )
        except PendingConfirmationError:
            # This is an intentional durable pause, not an agent failure.
            self._journal_approval_paused()
            raise
        except Exception as exc:
            await self._trigger_hooks(
                HookPoint.ON_ERROR,
                HookContext(
                    point=HookPoint.ON_ERROR,
                    run_id=self._run_id,
                    error=f"{type(exc).__name__}: {exc}",
                ),
            )
            await self._emit("agent.error", {"reason": "exception", "error": str(exc)})
            self._finalize_task_outcome("failed")
            if self.memory is not None:
                await self._clear_working_memory()
            self.last_result = self._build_result(
                final_text="", error=f"{type(exc).__name__}: {exc}"
            )
            raise

        self._resuming_checkpoint = False
        await self._trigger_hooks(
            HookPoint.AFTER_RUN,
            HookContext(
                point=HookPoint.AFTER_RUN, run_id=self._run_id, final_text=final_text
            ),
        )
        self._finalize_task_outcome(
            "cancelled" if self._cancel_event.is_set() else "completed",
            final_text,
        )
        await self._emit("agent.run_finished", {"final_text": final_text, "mode": self.mode.value})
        if user_message is not None and self.memory is not None:
            await self._store_memory(user_message, final_text)
            await self._maybe_consolidate_memories()
        if self.memory is not None:
            await self._clear_working_memory()
        self._active_output_schema = None
        self.last_result = self._build_result(final_text=final_text)
        return final_text

    def _build_result(self, final_text: str, error: str | None = None) -> AgentResult:
        """Assemble the rich per-run :class:`AgentResult` from live state.

        Mirrors the sync agent's builder so ``last_result`` is available on
        both runtimes.
        """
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

        Synchronous like the sync agent's — it only mutates local state.
        Unlike the sync version the ``agent.escalated`` event is NOT emitted
        here (event publishing is async); the loop emits it right after a
        successful escalation, so observers see the exact same event stream.
        """
        target = AgentMode.escalates_to(self.mode)
        if target is None:
            return False
        self.mode = target
        self.enable_extended_reasoning = target is AgentMode.MAX
        if target is AgentMode.MAX:
            # Once a conversation has run at MAX it never drops back to
            # FLASH - a mid-conversation downgrade would silently shrink the
            # iteration budget of later turns.
            self._sticky_max = True
        if self._max_iterations_override is None:
            self.max_iterations = self.MODE_MAX_ITERATIONS[target]
        return True

    def cancel(self) -> None:
        """Ask the in-flight :meth:`run` to stop cooperatively.

        Synchronous and safe to call from any task or callback. The loop
        notices between iterations and between tool calls, fills in error
        results for any skipped tool calls (so the history stays
        replay-valid), emits ``agent.cancelled`` and returns the best final
        text it has. A tool call already executing is NOT interrupted —
        cooperative cancellation cannot preempt running work.
        """
        self._cancel_event.set()
        self._pause_event.set()

    def pause(self) -> None:
        """Pause an in-flight run at its next replay-valid boundary."""
        self._pause_event.clear()

    def resume(self) -> None:
        """Resume a run paused by :meth:`pause`."""
        self._pause_event.set()

    def send_message_while_running(self, text: str) -> None:
        """Queue a non-empty user message for the next tool-call boundary."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        self._inbox.put_nowait(text)

    @property
    def cancelled(self) -> bool:
        """True after :meth:`cancel` until the next :meth:`run` starts."""
        return self._cancel_event.is_set()

    @property
    def run_id(self) -> str | None:
        """UUID of the current/last :meth:`run`, or ``None`` before any run."""
        return self._run_id

    def restore_task_plan(self, task_plan: TaskPlan, *, run_id: str | None = None) -> None:
        """Seed a crash-recovered task plan before :meth:`run` (mirror sync).

        Preserves step statuses so a resumed run never re-executes completed
        steps; sets the resumed run id.
        """
        self._restored_plan = task_plan
        self._resuming_checkpoint = True
        self._run_id = run_id or str(uuid.uuid4())
        self._run_started = time.perf_counter()

    def offer_execution_feedback(self, *, step_id=None, tool_name=None, result=None,
                                 verification_failed=False) -> Any | None:
        """Offers runtime feedback to the Execution Excellence engine (opt-in);
        returns the adaptive decision admon (mirror sync). Advisory only."""
        if self.execution_excellence is None:
            return None
        from kinetic_sdk.agent.execution_excellence.adaptive import RuntimeFeedback
        from kinetic_sdk.agent.execution_excellence.context import ExecutionContext

        self.exec_result = self.execution_excellence.run_feedback(
            ExecutionContext(task_id=self.session_id or str(self._run_id or "")),
            RuntimeFeedback(task_id=self.session_id or str(self._run_id or ""),
                            step_id=step_id, tool_name=tool_name, tool_result=result,
                            verification_failed=verification_failed),
        )
        return self.exec_result.decision

    def close(self) -> None:
        """Release runtime-owned worker resources (async: none by default).

        Kept for interface parity so hosts can call ``close()`` on either
        runtime; the async agent owns no worker threads to release.
        """

    # --- internals ----------------------------------------------------

    async def _classify_and_route(self, user_message: str | None) -> None:
        """Classify the task once and apply the mode-specific config."""
        task = user_message if user_message is not None else self._first_user_message() or ""
        try:
            classification = await self.classifier.classify(task)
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
        await self._emit(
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

    async def _run_loop(
        self,
        stream: bool = False,
        output_schema: dict[str, Any] | None = None,
        structured_retries: int | None = None,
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
            await self._pause_event.wait()
            if self._cancel_event.is_set():
                logger.info("Agent run cancelled at iteration %d", iteration)
                await self._emit("agent.cancelled", {"iteration": iteration})
                return final_text
            # Honour a pending Autonomy REPLAN proposal (bounded per run)
            # before the next turn so the refreshed plan drives it.
            await self._maybe_replan()
            await self._emit("agent.turn_started", {"iteration": iteration, "mode": self.mode.value})
            await self._maybe_compact_context()
            hook_results = await self._trigger_hooks(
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
                await self._emit("agent.cancelled", {"iteration": iteration})
                return final_text
            details, budget_stop = budget_check(self.run_budget)
            if budget_stop is not None:
                logger.warning("Run budget exceeded")
                await self._emit("agent.budget_exceeded", details or {})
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
                await self._emit("agent.reflection_prompted", {})
            effort: Effort | None = None
            if self.effort_policy is not None:
                effort = self.effort_policy.effort_for(
                    EffortContext(
                        iteration=iteration,
                        previous_had_tool_calls=last_had_tool_calls,
                    )
                )
            response = await self._call_llm(
                stream=stream, system_append=system_append, effort=effort
            )
            await self._trigger_hooks(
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
                await self._emit(
                    "agent.reasoning_trace", {"text": response.reasoning_text, "iteration": iteration}
                )
            await self._emit(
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
                # Keep history replay-valid: every tool_use gets a tool_result.
                self.state.add_tool_result(
                    structured_call.id, "answer recorded", is_error=False
                )
                for call in response.tool_calls:
                    if call.id != structured_call.id:
                        self.state.add_tool_result(
                            call.id, "skipped: answer submitted via respond", is_error=True
                        )
                decision = await self._check_structured(
                    output_schema, final_answer, retries_left
                )
                if decision == "retry":
                    retries_left -= 1
                    iteration += 1
                    continue
            elif not response.tool_calls:
                final_answer = response.content
                if output_schema is not None:
                    decision = await self._check_structured(
                        output_schema, final_answer, retries_left
                    )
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
                            await self._emit(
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
                        await self._emit(
                            "task.completion_failed",
                            {"task_id": self.task_plan.task_id, "problems": problems},
                        )
                        await self._emit("agent.error", {"reason": "completion_policy", "problems": problems})
                        return final_text
                if self.answer_verifier is not None:
                    accepted, feedback = await self._verify_final_answer(final_answer)
                    if not accepted:
                        await self._record_execution_feedback(
                            kind="verification_failure", verification_failed=True
                        )
                        rejected_answer = (final_answer, feedback)
                        if verification_retries_left <= 0:
                            await self._raise_answer_not_verified(final_answer, feedback)
                        verification_retries_left -= 1
                        self.state.add_user_message(
                            "The proposed final answer was not verified. Correct it using "
                            f"the available evidence. Verifier feedback: {feedback or 'No details provided.'}"
                        )
                        await self._emit(
                            "agent.verification_retry",
                            {"feedback": feedback, "retries_left": verification_retries_left},
                        )
                        escalated = await self._maybe_escalate(
                            iteration, triggered_by_error=True, already_escalated=escalated
                        )
                        iteration += 1
                        continue
                    rejected_answer = None
                # Persist only at replay-valid boundaries: an assistant text
                # turn (no dangling tool_use) or right after tool results.
                await self._persist_state()
                break

            any_error = await self._execute_tool_calls(response.tool_calls)
            last_had_tool_calls = bool(response.tool_calls)
            self._pending_reflection = any_error
            autonomy_action = await self._run_autonomy_round(
                self._first_user_message() or "Continue the current task",
                stage="round",
            )
            if autonomy_action is not None and autonomy_action.action == "stop":
                # A STOP proposal is honoured gracefully: the run ends with the
                # best final answer produced so far (never fabricated).
                await self._emit("agent.autonomy_stop", {"stage": "round", "iteration": iteration})
                return final_text
            await self._maybe_inject_tool_error_guidance(any_error)
            await self._persist_state()

            if self._stop_reason is not None:
                await self._emit("agent.error", {"reason": self._stop_reason, "iteration": iteration})
                return final_text
            await self._drain_inbox()
            await self._pause_event.wait()
            if self._cancel_event.is_set():
                await self._emit("agent.cancelled", {"iteration": iteration})
                return final_text

            escalated = await self._maybe_escalate(
                iteration, triggered_by_error=any_error, already_escalated=escalated
            )
            iteration += 1
        else:
            if rejected_answer is not None:
                await self._raise_answer_not_verified(*rejected_answer)
            logger.warning("Agent hit max_iterations=%d", self.max_iterations)
            await self._emit(
                "agent.error",
                {"reason": "max_iterations", "iterations": self.max_iterations},
            )
        return final_text

    async def _maybe_inject_tool_error_guidance(self, any_error: bool) -> None:
        """Nudge the model to change strategy after repeated tool failures.

        Mirrors the sync agent: after ``consecutive_tool_error_guidance``
        errors in a row a short user message is injected and the counter
        resets, so guidance is re-emitted only if failures keep happening.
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
        await self._emit(
            "agent.tool_error_guidance",
            {"consecutive_errors": self._consecutive_tool_errors},
        )
        self._consecutive_tool_errors = 0

    async def _maybe_escalate(
        self, iteration: int, *, triggered_by_error: bool, already_escalated: bool
    ) -> bool:
        """Escalate FLASH after a failure signal or prolonged execution."""
        if already_escalated or self.mode is not AgentMode.FLASH:
            return already_escalated
        if (iteration == 0 and triggered_by_error) or (iteration + 1) >= self.FLASH_ESCALATION_THRESHOLD:
            previous = self.mode
            if self.escalate():
                await self._emit("agent.escalated", {"from": previous.value, "to": self.mode.value})
                return True
        return False

    async def _raise_answer_not_verified(self, answer: str, feedback: str) -> None:
        await self._emit("agent.verification_exhausted", {"feedback": redact_secrets(feedback)})
        await self._record_execution_feedback(
            kind="verification_failure", verification_failed=True
        )
        raise AnswerNotVerifiedError(answer, feedback)

    async def _drain_inbox(self) -> None:
        """Append queued messages at a replay-valid boundary."""
        while True:
            try:
                message = self._inbox.get_nowait()
            except asyncio.QueueEmpty:
                return
            self.state.add_user_message(message)
            await self._emit("agent.message_injected", {"message": message})

    def _first_user_message(self) -> str | None:
        """Return the most recent user text message, if any (for re-runs)."""
        return first_user_message(self.state)

    async def _maybe_compact_context(self) -> None:
        """Compact the history before an LLM call when over the threshold.

        ``should_compact``/``compact`` are synchronous and CPU-bound (token
        estimation + message copying); a ``SummarizingContextManager`` may
        make a blocking LLM call inside ``compact``, so the whole thing runs
        in a worker thread to keep the event loop responsive.
        """
        manager = self.context_manager
        if manager is None:
            return
        should = await asyncio.to_thread(
            manager.should_compact, self.state, self.model_context_limit
        )
        if not should:
            return
        before = len(self.state.messages)
        tokens_before = await asyncio.to_thread(manager.estimate_state_tokens, self.state)
        started = time.perf_counter()
        self.state = await asyncio.to_thread(manager.compact, self.state)
        duration_ms = (time.perf_counter() - started) * 1000.0
        after = len(self.state.messages)
        logger.info("Context compacted: %d -> %d messages", before, after)
        await self._emit(
            "context.compacted",
            {
                "manager": type(manager).__name__,
                "messages_before": before,
                "messages_after": after,
                "messages_removed": before - after,
                "estimated_tokens_before": tokens_before,
                "estimated_tokens_after": await asyncio.to_thread(
                    manager.estimate_state_tokens, self.state
                ),
                "duration_ms": duration_ms,
                "tool_results_truncated": getattr(manager, "_last_truncated_count", 0),
            },
        )

    async def _call_llm(
        self,
        stream: bool = False,
        system_append: str | None = None,
        effort: Effort | None = None,
    ) -> LLMResponse:
        """Ask the LLM for the next turn using the current history + tools.

        With ``stream=True`` the client's ``chat_stream`` is consumed:
        each text chunk is re-published as an ``agent.text_delta`` event as
        it arrives, and the aggregated response from the final ``done``
        event is returned, so the rest of the loop (tool calling,
        escalation) works unchanged. A client that does not implement
        streaming falls back to a plain ``chat`` call.

        ``effort`` (from :mod:`kinetic_sdk.agent.effort`) is forwarded as the
        ``reasoning_effort`` request option only when the model supports it —
        mirrors the sync agent (no extra parameter for unsupporting backends).
        """
        if self.validate_context:
            await self._check_context_integrity()
        system, messages, assembly_stats = assemble_request(
            self.state, task_append=system_append
        )
        if assembly_stats["summary"] or assembly_stats["memory"]:
            await self._emit("context.assembled", assembly_stats)
        tools = self.tool_schemas() or None
        extra_kwargs: dict[str, Any] = {}
        if effort is not None and self._supports_effort():
            extra_kwargs["reasoning_effort"] = effort.value
        if not stream:
            response = await self.llm.chat(
                messages=messages, tools=tools, system=system, **extra_kwargs
            )
            await self._record_usage(response)
            return response
        try:
            final: LLMResponse | None = None
            async for event in self.llm.chat_stream(
                messages=messages, tools=tools, system=system, **extra_kwargs
            ):
                if event.type == "text" and isinstance(event.delta, str):
                    await self._emit("agent.text_delta", {"delta": event.delta})
                elif event.type == "done" and isinstance(event.delta, LLMResponse):
                    final = event.delta
        except NotImplementedError:
            logger.warning(
                "%s does not support streaming; falling back to chat()",
                type(self.llm).__name__,
            )
            response = await self.llm.chat(
                messages=messages, tools=tools, system=system, **extra_kwargs
            )
            await self._record_usage(response)
            return response
        if final is None:
            # Stream ended without a done event: treat as an empty end turn
            # rather than crashing the loop.
            final = LLMResponse(content="", stop_reason="end_turn")
        await self._record_usage(final)
        return final

    async def _check_context_integrity(self) -> list[str]:
        """Validate conversation-history integrity before an LLM call.

        Mirrors the sync agent's check — emits ``context.integrity_failed``
        (never mutates the state) when the history violates the tool
        call/result invariants.
        """
        problems = validate_state(self.state)
        if problems:
            self._context_integrity_failures += 1
            redacted = [redact_secrets(problem) for problem in problems]
            await self._emit(
                "context.integrity_failed",
                {
                    "problems": redacted,
                    "count": len(redacted),
                    "total_failures": self._context_integrity_failures,
                },
            )
            logger.warning("Context integrity check failed: %s", "; ".join(redacted))
        return problems

    async def _check_structured(
        self, schema: dict[str, Any], text: str, retries_left: int
    ) -> str:
        """Validate a final answer against *schema*; return "break" | "retry".

        Mirrors the sync agent's check: success sets ``structured_output``
        and emits ``agent.structured_output_parsed``; a failure with rounds
        left appends a correction user turn and emits
        ``agent.structured_output_retry``; the exhausted case emits
        ``agent.structured_output_invalid`` and keeps the raw text.
        """
        events, action = _check_structured_impl(self, schema, text, retries_left)
        for event, payload in events:
            await self._emit(event, payload)
        return action

    def _verification_problems(self) -> list[str]:
        return verification_problems(self.verification_evidence)

    def _planning_task(self, user_message: str | None) -> str:
        """Task text for planners/verifiers (carries the goal brief forward)."""
        base = user_message or self._first_user_message() or "Continue the current task"
        if self._intelligence_brief:
            return f"{self._intelligence_brief}\n\n{base}"
        return base

    async def _create_plan(self, user_message: str | None) -> Plan | None:
        """Create an opt-in synchronous plan without blocking the event loop."""
        if self.planner is None:
            return None
        task = self._planning_task(user_message)
        try:
            plan = await asyncio.to_thread(self.planner.create_plan, task, self.tool_schemas())
        except Exception as exc:  # noqa: BLE001
            await self._emit("agent.plan_failed", {"error": redact_secrets(f"{type(exc).__name__}: {exc}")})
            return None
        if not isinstance(plan, Plan):
            await self._emit("agent.plan_failed", {"error": "planner returned a non-Plan value"})
            return None
        await self._emit("agent.plan_created", {"goal": plan.goal, "steps": list(plan.steps)})
        return plan

    async def _run_engine_stages(self, task_hint: str) -> None:
        """Run the controlled, advisory engine stages once per fresh run.

        Mirrors the sync agent; the engine code itself is synchronous, so it is
        bridged with ``asyncio.to_thread`` to keep the event loop responsive.
        Fail-soft: a raising engine never crashes the run. An initial Autonomy
        STOP proposal ends the run before any work is admitted.
        """
        await self._run_autonomy_round(task_hint, stage="start")
        if getattr(self.autonomy_action, "action", None) == "stop":
            self.autonomy_stopped = True
            return
        await self._run_multi_agent_stage(task_hint)

    async def _invoke_autonomy(self, task_hint: str) -> Any | None:
        """Run the autonomy stage, optionally under a wall-clock timeout."""
        if self.autonomy_timeout is None:
            return await asyncio.to_thread(run_autonomy_stage, self, task=task_hint)
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(run_autonomy_stage, self, task=task_hint),
                timeout=self.autonomy_timeout,
            )
        except asyncio.TimeoutError:
            logger.warning("Autonomy stage timed out after %.2fs", self.autonomy_timeout)
            await self._emit("agent.autonomy_timed_out", {"timeout": self.autonomy_timeout})
            return None

    async def _run_autonomy_round(self, task_hint: str, *, stage: str = "round") -> AutonomyActionTaken | None:
        """Invoke the autonomy orchestrator and CONSUME its proposal (advisory).

        Mirrors the sync agent exactly: the proposal is mapped through
        :func:`consume_autonomy_decision` into a safe, bounded Agent Core
        action. Agent Core decides — autonomy never executes tools, never
        grants permissions, never mutates the security context and never
        exceeds the run budget.
        """
        if self.autonomy is None:
            return None
        try:
            result = await self._invoke_autonomy(task_hint)
            if result is None:
                return None
            action = consume_autonomy_decision(result)
            self.autonomy_action = action
            await self._emit(
                "agent.autonomy_ran",
                {
                    "stage": stage,
                    "run_id": getattr(result, "run_id", None),
                    "memory_hits": len(getattr(result, "memory", []) or []),
                    "recommendations": len(getattr(result, "recommendations", ()) or ()),
                    "graph_nodes": getattr(result, "graph_nodes", 0),
                },
            )
            await self._emit(
                "agent.autonomy_decision",
                {"stage": stage, "decision": action.decision, "action": action.action,
                 "handled": action.handled, "reason": redact_secrets(action.reason)},
            )
            if action.action == "stop":
                self._replan_pending = False
            elif action.action == "replan":
                self._replan_pending = True
            elif action.action == "unsupported":
                self._replan_pending = False
            return action
        except Exception as exc:  # noqa: BLE001 - autonomy is advisory
            logger.exception("Autonomy stage failed")
            await self._emit(
                "agent.engine_stage_failed",
                {"stage": "autonomy", "error": redact_secrets(f"{type(exc).__name__}: {exc}")},
            )
            return None

    async def _maybe_replan(self) -> None:
        """Honour a pending Autonomy REPLAN proposal, bounded per run."""
        if not self._replan_pending:
            return
        self._replan_pending = False
        if getattr(self, "planner", None) is None:
            await self._emit("agent.autonomy_replan_ignored", {"reason": "no planner configured"})
            return
        if self._replan_used >= self.autonomy_replan_limit:
            await self._emit("agent.autonomy_replan_ignored",
                             {"reason": f"replan budget exhausted ({self.autonomy_replan_limit})"})
            return
        task = self._first_user_message() or "Continue the current task"
        plan = await self._create_plan(task)
        if plan is None:
            await self._emit("agent.autonomy_replan_ignored", {"reason": "planner returned no plan"})
            return
        self.plan = plan
        self.state.metadata["plan"] = plan.to_prompt()
        self._replan_used += 1
        await self._emit("agent.autonomy_replanned", {"attempt": self._replan_used})

    async def _run_multi_agent_stage(self, objective: str) -> None:
        """Invoke the configured multi-agent orchestrator (advisory, fail-soft)."""
        if self.multi_agent is None:
            return
        try:
            result = await asyncio.to_thread(run_multi_agent_stage, self, objective=objective)
            if result is None:
                return
            collab = getattr(result, "collaboration", None)
            await self._emit(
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
            await self._emit(
                "agent.engine_stage_failed",
                {"stage": "multi_agent", "error": redact_secrets(f"{type(exc).__name__}: {exc}")},
            )

    async def _record_execution_feedback(
        self,
        *,
        kind: str,
        tool_name: str | None = None,
        result: Any | None = None,
        retry_count: int = 0,
        verification_failed: bool = False,
    ) -> None:
        """Record one structured execution outcome (automatic, fail-soft)."""
        try:
            self.exec_result = await asyncio.to_thread(
                record_execution_feedback,
                self,
                kind=kind,
                tool_name=tool_name,
                result=result,
                retry_count=retry_count,
                verification_failed=verification_failed,
            )
        except Exception as exc:  # noqa: BLE001 - feedback is advisory
            logger.exception("Execution feedback failed")
            try:
                await self._emit(
                    "execution.feedback_failed",
                    {"kind": kind, "error": redact_secrets(f"{type(exc).__name__}: {exc}")},
                )
            except Exception:  # noqa: BLE001 - the emit path must not mask
                pass

    async def _setup_task_execution(self, user_message: str | None) -> None:
        """Wire the optional task plan + journal for this run (opt-in)."""
        self._completion_retries_left = self.max_completion_retries
        self._tool_attempts = {}
        # Crash-resume: adopt the plan restored from a checkpoint verbatim
        # (step statuses preserved => completed steps are never re-run).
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
        task_plan = await asyncio.to_thread(
            create_task_plan_safe, self.task_planner, task, self.tool_schemas()
        )
        if task_plan is None:
            await self._emit("task.plan_failed", {"error": "task planner produced no plan"})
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
        await self._emit(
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

    async def _observe_tool_for_task(self, call: ToolCall, result: ToolResult) -> None:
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
                await self._emit(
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
            call.name, reason=decision.reason or "requires confirmation"
        )

    def _finalize_task_outcome(
        self, outcome: str, final_text: str | None = None
    ) -> None:
        """Transition the active task plan + journal on the run terminal path."""
        if self.task_plan is not None:
            if outcome == "completed":
                try:
                    self.task_plan = transition_task(
                        self.task_plan, TaskStatus.COMPLETED, reason="run completed"
                    )
                except TaskTransitionError:
                    self.task_plan = transition_task(
                        self.task_plan, TaskStatus.FAILED,
                        reason="steps incomplete at run end",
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
        kind = {
            "completed": "task_completed",
            "cancelled": "task_cancelled",
        }.get(outcome, "task_failed")
        try:
            # Sync helper (this method is sync and called directly from the
            # async run path); the engine is advisory and never blocks long.
            self.exec_result = record_execution_feedback(self, kind=kind)
        except Exception:  # noqa: BLE001 - feedback is advisory
            logger.exception("Execution feedback failed")

    def _supports_effort(self) -> bool:
        """Whether the bound client takes a per-request ``reasoning_effort``.

        Mirrors the sync agent: conservative, OpenAI-style model strings only.
        """
        model = str(getattr(self.llm, "model", "") or "").lower()
        return "openai" in model or "gpt" in model

    async def _verify_final_answer(self, answer: str) -> tuple[bool, str]:
        """Run the synchronous verifier in a worker thread, respecting verifier_fail_closed."""
        assert self.answer_verifier is not None
        task = self._first_user_message() or "Continue the current task"
        try:
            verdict = await asyncio.to_thread(self.answer_verifier.verify, task, answer, self.plan)
            exception = None
        except Exception as exc:  # noqa: BLE001
            verdict, exception = None, exc
        events, result = _interpret_verdict_impl(self, verdict, exception)
        for event, payload in events:
            await self._emit(event, payload)
        return result

    def _system_prompt_append(self, results: list[HookResult]) -> str | None:
        """Collect hook and plan additions for this LLM request."""
        return system_prompt_append(results, self.plan)

    async def _recall_memory(self, query: str) -> None:
        """Inject relevant memories before the task (fail-soft, like sync)."""
        for event, payload in _recall_memory_impl(self, query):
            await self._emit(event, payload)

    async def _store_memory(self, user_message: str, final_text: str) -> None:
        """Remember the completed Q/A pair (fail-soft, like sync)."""
        for event, payload in _store_memory_impl(self, user_message, final_text):
            await self._emit(event, payload)

    async def _clear_working_memory(self) -> None:
        """Remove run-local memories after a run without changing its result."""
        for event, payload in _clear_working_memory_impl(self):
            await self._emit(event, payload)

    async def _maybe_consolidate_memories(self) -> None:
        """Fold accumulated episodic entries into one persistent summary.

        The consolidator is a plain ``LLMClient`` (sync), so it runs in a
        worker thread. Fail-soft: neither a broken consolidator nor a broken
        provider alters the run outcome.
        """
        if self.memory is None or self.memory_consolidator is None:
            return
        for event, payload in await asyncio.to_thread(_consolidate_memories_impl, self):
            await self._emit(event, payload)

    async def _record_usage(self, response: LLMResponse) -> None:
        """Fold one LLM turn's usage into the agent total + emit a delta."""
        if self.run_budget is not None:
            # Count the call even when the provider reports no usage, so a
            # call-limited budget cannot be bypassed by a usage-silent client.
            self.run_budget.record(response.usage)
        if not response.usage:
            return
        self.usage.record(response.usage)
        await self._emit("llm.usage", {"usage": dict(response.usage)})

    async def _persist_state(self) -> None:
        """Save the conversation to the configured store, never fatally.

        Only called at replay-valid boundaries (assistant text turn or
        right after tool results), so a resumed history never ends on a
        dangling ``tool_use``. The save itself runs in a worker thread —
        store I/O must not stall the event loop.
        """
        self._maybe_write_task_checkpoint()
        if self.state_store is not None:
            try:
                await asyncio.to_thread(self.state_store.save, self.state)
            except Exception as exc:  # noqa: BLE001 - persistence is best-effort
                logger.warning("Failed to persist conversation state: %s", exc)
                await self._emit(
                    "agent.state_persist_failed",
                    {"error": redact_secrets(f"{type(exc).__name__}: {exc}")},
                )
        if self.replay_recorder is not None:
            try:
                await asyncio.to_thread(
                    self.replay_recorder.snapshot, self.state, self._run_id
                )
            except Exception as exc:  # noqa: BLE001 - replay recording is best-effort
                logger.warning("Failed to persist replay snapshot: %s", exc)
                await self._emit(
                    "agent.replay_persist_failed",
                    {"error": redact_secrets(f"{type(exc).__name__}: {exc}")},
                )

    def _maybe_write_task_checkpoint(self) -> None:
        """Persist a durable checkpoint of the active task plan (fail-soft).

        Mirrors the sync agent; pure in-memory construction + a synchronous
        store write (SQLite/file), so it must not run in the worker thread.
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

    def _assistant_content(self, response: LLMResponse) -> Any:
        """Build the assistant message ``content`` to store in history.

        Delegates to the shared :func:`kinetic_sdk.agent.orchestrator`.
        """
        return assistant_content(response)

    async def _execute_tool_calls(self, calls: list[ToolCall]) -> bool:
        """Execute each tool call in order and append results to the state.

        Returns ``True`` if at least one tool call resulted in an error
        (used by the escalation logic to detect a failing first turn).

        When the run is cancelled mid-batch the remaining calls are NOT
        executed, but each still gets an error ``tool_result`` appended —
        every ``tool_use`` in the history must have its result or providers
        reject the whole conversation on the next call.
        """
        if self.parallel_tool_execution and len(calls) > 1:
            return await self._execute_tool_calls_parallel(calls)
        any_error = False
        for index, call in enumerate(calls):
            if self._cancel_event.is_set():
                result = ToolResult(error="skipped: run cancelled")
                self.state.add_tool_result(
                    call.id, self._tool_output_for_state(call, result), is_error=True
                )
                any_error = True
                continue
            await self._emit("agent.tool_call_started", {"name": call.name, "id": call.id})
            try:
                result = await self._execute_one(call)
            except PendingConfirmationError:
                self._pending_remaining_calls = calls[index + 1 :]
                # The first save happens while preparing the pending call;
                # overwrite it after recording the rest of this model batch
                # so resumption never silently drops sibling tool calls.
                if self.checkpoint_manager is not None:
                    await asyncio.to_thread(self.checkpoint_manager.save, self)  # type: ignore[arg-type]
                raise
            any_error = any_error or result.is_error
            await self._emit_tool_call_finished(call, result)
            self.state.add_tool_result(
                call.id,
                self._tool_output_for_state(call, result),
                is_error=result.is_error,
            )
        return any_error

    async def _execute_tool_calls_parallel(self, calls: list[ToolCall]) -> bool:
        """Fan a multi-call batch out with ``asyncio.gather``.

        Ordering guarantees, identical to the sequential path from the
        outside: gating happens per call in order, results are finalized
        and appended to the state in the model's original order, and every
        event is emitted from the loop task. Only ``Tool.execute_async``
        itself runs concurrently — a cancelled run still cannot preempt
        in-flight executions, and skipped calls still receive their error
        ``tool_result`` so the history stays valid.
        """
        early_or_skip: dict[int, ToolResult] = {}
        skipped: set[int] = set()
        pending: list[tuple[int, ToolCall, Tool, dict[str, Any]]] = []

        for i, call in enumerate(calls):
            if self._cancel_event.is_set():
                early_or_skip[i] = ToolResult(error="skipped: run cancelled")
                skipped.add(i)
                continue
            await self._emit("agent.tool_call_started", {"name": call.name, "id": call.id})
            try:
                tool, arguments, early = await self._prepare_call(call)
            except PendingConfirmationError:
                # Gating deliberately precedes concurrent dispatch.  Complete
                # and record calls that have passed it before pausing, then
                # checkpoint the pending call plus the unprocessed suffix so
                # every tool_use has exactly one tool_result after resume.
                await self._dispatch_and_record(calls[:i], pending, early_or_skip, skipped)
                self._pending_remaining_calls = calls[i:]
                await self._save_pending_confirmation_checkpoint()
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

        return await self._dispatch_and_record(calls, pending, early_or_skip, skipped)

    async def _dispatch_and_record(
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
            # Bounded fan-out mirroring the sync agent: at most the first
            # ``_tool_slots`` calls run concurrently; the overflow gets an
            # immediate "capacity exhausted" error result, so a huge batch
            # can never launch unbounded work.
            to_run: list[tuple[int, ToolCall, Tool, dict[str, Any]]] = []
            for i, call, tool, arguments in pending:
                executed_args[i] = arguments
                if self._tool_slots.acquire(blocking=False):
                    self._journal_tool_requested(call)
                    to_run.append((i, call, tool, arguments))
                else:
                    executed[i] = ToolResult(error="tool execution capacity exhausted")

            async def _run(i: int, call: ToolCall, tool: Tool, arguments: dict[str, Any]) -> None:
                try:
                    executed[i] = await self._run_tool(tool, arguments)
                except Exception as exc:  # noqa: BLE001 - surface as tool error
                    logger.exception("Tool %s raised", call.name)
                    executed[i] = ToolResult(error=f"{type(exc).__name__}: {exc}")
                finally:
                    self._tool_slots.release()

            if to_run:
                await asyncio.gather(
                    *(_run(i, call, tool, arguments) for (i, call, tool, arguments) in to_run)
                )

        for i, call in enumerate(calls):
            if i in early_or_skip:
                result = early_or_skip[i]
                any_error = any_error or result.is_error
                if i not in skipped:
                    await self._emit_tool_call_finished(call, result)
                self.state.add_tool_result(
                    call.id, self._tool_output_for_state(call, result), is_error=result.is_error
                )
                continue
            result = await self._retry_transient_tool(call, self._tools[call.name], executed_args[i], executed[i])
            any_error = any_error or result.is_error
            await self._finalize_call(call, executed_args[i], result)
            await self._emit_tool_call_finished(call, result)
            self.state.add_tool_result(
                call.id, self._tool_output_for_state(call, result), is_error=result.is_error
            )
        return any_error

    async def _save_pending_confirmation_checkpoint(self) -> None:
        """Refresh a checkpoint after parallel batch bookkeeping is complete."""
        await asyncio.to_thread(save_pending_confirmation_checkpoint, self)

    async def _execute_one(self, call: ToolCall) -> ToolResult:
        """Dispatch a single tool call, gated by hooks + permission policy.

        Same flow as the sync agent's ``_execute_one``: BEFORE_TOOL_CALL
        hooks (cancel / replace input) -> permission policy + audit ->
        confirmation via ON_PERMISSION_CHECK hooks -> unknown-tool and
        schema validation -> execute -> audit + AFTER_TOOL_CALL hooks.
        Denied/cancelled calls return an error :class:`ToolResult` so the
        model can react, and denials emit ``security.permission_denied``.
        """
        tool, arguments, early = await self._prepare_call(call)
        if early is not None:
            return early
        assert tool is not None  # guaranteed by _prepare_call's contract
        self._journal_tool_requested(call)
        try:
            result = await self._run_tool(tool, arguments)
        except Exception as exc:  # noqa: BLE001 - surface as tool error
            logger.exception("Tool %s raised", call.name)
            result = ToolResult(error=f"{type(exc).__name__}: {exc}")
        result = await self._retry_transient_tool(call, tool, arguments, result)
        await self._finalize_call(call, arguments, result)
        return result

    async def _prepare_call(
        self, call: ToolCall
    ) -> tuple[Tool | None, dict[str, Any], ToolResult | None]:
        """Run pre-execution gating for one call, sequentially.

        Steps 1-4 of :meth:`_execute_one`: BEFORE_TOOL_CALL hooks,
        permission policy + audit, confirmation fallback, unknown-tool
        check, and input schema validation. Returns ``(tool, arguments,
        None)`` when the call may execute, or ``(None, arguments,
        error_result)`` when it was short-circuited. Contains no concurrent
        work: safe to run for a whole batch before executions are fanned
        out with ``asyncio.gather``.
        """
        arguments = call.arguments
        if self.hooks is not None:
            results = await self._trigger_hooks(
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
            return None, arguments, await self._deny_call(call, decision.reason, arguments)
        # Unified enterprise security gate (P0) — deny-by-default, no
        # confirmation UX on a hard authorization failure.
        auth = enforce_tool_security(self, call.name, arguments)
        if auth.configured and not auth.allowed:
            await self._emit(
                "security.denied",
                {
                    "tool_name": call.name,
                    "deny_kind": auth.deny_kind,
                    "reason": redact_secrets(auth.reason),
                },
            )
            return None, arguments, await self._deny_call(
                call, f"enterprise security denied: {auth.reason}", arguments
            )
        confirmation = await self._confirmation_status(call, arguments, decision)
        if decision.requires_confirmation and confirmation == "no_hook" and self.checkpoint_manager is not None:
            self._pending_confirmation = (call, dict(arguments), decision)
            checkpoint_id = await asyncio.to_thread(self.checkpoint_manager.save, self)  # type: ignore[arg-type]
            raise PendingConfirmationError(call, arguments, decision, checkpoint_id)
        if decision.requires_confirmation and confirmation != "approved":
            return None, arguments, await self._deny_call(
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

    async def _finalize_call(
        self, call: ToolCall, arguments: dict[str, Any], result: ToolResult
    ) -> None:
        """Audit + AFTER_TOOL_CALL hooks for an EXECUTED call."""
        self.audit_logger.log_tool_result(call.name, result, _utcnow())
        self._record_circuit_result(call.name, self._tools[call.name], result)
        await self._trigger_hooks(
            HookPoint.AFTER_TOOL_CALL,
            HookContext(
                point=HookPoint.AFTER_TOOL_CALL,
                run_id=self._run_id,
                tool_name=call.name,
                tool_input=arguments,
                tool_result=result,
            ),
        )
        await self._record_execution_feedback(
            kind="tool_success" if not result.is_error else "tool_failure",
            tool_name=call.name,
            result=result,
            retry_count=self._tool_attempts.get(call.id, 0),
        )

    async def _run_tool(self, tool: Tool, arguments: dict[str, Any]) -> ToolResult:
        """Run ``tool.execute_async``, optionally under a wall-clock timeout.

        With ``tool_timeout`` set the call is wrapped in
        ``asyncio.wait_for``: on expiry a native-async tool is cancelled for
        real and the loop receives an error result; a thread-bridged sync
        tool (the default ``execute_async``) is abandoned but keeps running
        in the background — Python cannot safely kill a running thread, so
        tools wrapping subprocesses/network should enforce their own real
        timeout too (``GitTool`` already does).
        """
        timeout = self._tool_timeout(tool)
        if timeout is None:
            return await self._invoke_tool(tool, arguments)
        try:
            return await asyncio.wait_for(
                self._invoke_tool(tool, arguments), timeout=timeout
            )
        except asyncio.TimeoutError:
            return ToolResult(
                error=(
                    f"Tool {tool.name!r} timed out after {timeout}s "
                    "(the call may still be running in the background)"
                )
            )

    async def _invoke_tool(self, tool: Tool, arguments: dict[str, Any]) -> ToolResult:
        """Invoke once, adding stable idempotency keys to write retries.

        Gates write/destructive dispatch through the durable idempotency
        registry when configured (M4) so a known-duplicate or UNKNOWN-outcome
        execution is never re-run (mirrors the sync agent).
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
            result = await tool.execute_async(**kwargs)
            if not isinstance(result, ToolResult):
                result = ToolResult(output=result)
            if registry_key is not None and self.tool_execution_registry is not None:
                self.tool_execution_registry.record_outcome(
                    registry_key,
                    ExecutionOutcome.FAILED if result.is_error else ExecutionOutcome.SUCCEEDED,
                )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Tool %s raised", tool.name)
            result = ToolResult(error=f"{type(exc).__name__}: {exc}")
            if registry_key is not None and self.tool_execution_registry is not None:
                self.tool_execution_registry.record_outcome(registry_key, ExecutionOutcome.UNKNOWN)
        # Stamp the measurement on a COPY (shared/cached ToolResult instances
        # must not be mutated — see the sync agent's ``_invoke_tool``).
        return replace(result, duration_seconds=time.perf_counter() - started)

    async def _retry_transient_tool(
        self, call: ToolCall, tool: Tool, arguments: dict[str, Any], result: ToolResult
    ) -> ToolResult:
        retries = 0
        while (
            result.is_error
            and result.failure_category is ToolFailureCategory.TRANSIENT
            and retries < self._max_transient_retries(tool)
            and not self._cancel_event.is_set()
        ):
            retries += 1
            delay = self.transient_retry_backoff_seconds * (2 ** (retries - 1))
            await self._emit(
                "agent.tool_retry", {"name": call.name, "id": call.id, "attempt": retries, "delay_seconds": delay}
            )
            if delay:
                await asyncio.sleep(delay)
            self._tool_attempts[call.id] = retries
            self._journal_tool_requested(call)
            result = await self._run_tool(tool, arguments)
        return result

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

    async def _trigger_hooks(
        self, point: HookPoint, context: HookContext
    ) -> list[HookResult]:
        """Run the hooks registered for *point*, or nothing when unconfigured."""
        if self.hooks is None:
            return []
        return await self.hooks.trigger_async(point, context)

    async def _confirmation_status(
        self, call: ToolCall, arguments: dict[str, Any], decision: PermissionDecision
    ) -> Literal["approved", "denied", "no_hook"]:
        """Ask ``ON_PERMISSION_CHECK`` hooks to confirm a flagged tool call.

        Returns ``True`` when at least one hook explicitly allows the call
        (``should_continue=True``). No hooks configured, none registered at
        this point, or all declining (``False``/``None``) means *not*
        confirmed — the safe default.
        """
        if self.hooks is None:
            return "no_hook"
        if not self.hooks.hooks_for(HookPoint.ON_PERMISSION_CHECK):
            return "no_hook"
        results = await self._trigger_hooks(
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

    async def _deny_call(
        self, call: ToolCall, reason: str, tool_input: dict[str, Any] | None = None
    ) -> ToolResult:
        """Audit-log + emit a denial and build the error result for the model."""
        event, result = deny_call(self, call, reason, tool_input)
        if event:
            await self._emit(*event)
        return result

    def _checkpoint_runtime_state(self) -> dict[str, Any]:
        """Return JSON-compatible runtime fields absent from conversation state."""
        return checkpoint_runtime_state(self)

    def _restore_checkpoint_runtime_state(self, run_id: str, runtime: dict[str, Any]) -> None:
        """Restore checkpoint routing and pending-call state without reclassification."""
        restore_checkpoint_runtime_state(self, run_id, runtime)

    async def _resolve_pending_confirmation(self, approved: bool) -> None:
        """Apply a human decision, finish its batch, then persist the state."""
        if self._pending_confirmation is None:
            raise ValueError("Checkpoint has no pending confirmation")
        call, arguments, _decision = self._pending_confirmation
        self._pending_confirmation = None
        tool = self._tools.get(call.name)
        if approved and tool is not None:
            result = await self._retry_transient_tool(call, tool, arguments, await self._run_tool(tool, arguments))
            await self._finalize_call(call, arguments, result)
        elif approved:
            result = ToolResult(error=f"Unknown tool: {call.name}")
        else:
            result = await self._deny_call(call, "confirmation declined by user", arguments)
        await self._emit_tool_call_finished(call, result)
        self.state.add_tool_result(call.id, self._tool_output_for_state(call, result), is_error=result.is_error)
        remaining = self._pending_remaining_calls
        self._pending_remaining_calls = []
        # Parallel checkpoints retain the complete unfinalized suffix,
        # including the call just resolved from the human verdict.  Sequential
        # checkpoints retain only its trailing calls, so support both forms.
        remaining = trim_resolved_call(remaining, call.id)
        if remaining:
            await self._execute_tool_calls(remaining)
        await self._persist_state()

    async def _emit_tool_call_finished(self, call: ToolCall, result: ToolResult) -> None:
        await self._observe_tool_for_task(call, result)
        await self._emit(
            "agent.tool_call_finished",
            {
                "name": call.name,
                "id": call.id,
                "is_error": result.is_error,
                "output_preview": redact_secrets(self._preview(result.output)),
            },
        )
        if self.stuck_detector is not None and self.stuck_detector.check(
            call.name, call.arguments, result
        ):
            await self._emit(
                "agent.stuck_detected", {"tool_name": call.name, "window": self.stuck_detector.window}
            )
            self._stop_reason = "unproductive_loop"

    @staticmethod
    def _format_tool_output(result: ToolResult) -> str:
        """Serialise a ToolResult to a string the model can read back."""
        return format_tool_output(result)

    def _tool_output_for_state(self, call: ToolCall, result: ToolResult) -> str:
        return tool_output_for_state(call, result, self.injection_guard)

    @staticmethod
    def _preview(value: Any, limit: int = 200) -> str:
        """Truncate a value to a short string for event payloads/logs."""
        return preview(value, limit)

    async def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        """Publish a lifecycle event if a bus is attached.

        Uses :meth:`EventBus.publish_async` so coroutine subscribers are
        awaited (the sync agent's ``publish`` would skip them). When a run
        is in flight its ``run_id`` is added to the payload so
        observability subscribers can group events per run.
        """
        if self.event_bus is None:
            return
        if self._run_id is not None:
            payload = {**payload, "run_id": self._run_id}
        # Cross-module task correlation (M5): while a task plan is active every
        # event carries its stable task_id so observability can group by task.
        if self.task_plan is not None and "task_id" not in payload:
            payload = {**payload, "task_id": self.task_plan.task_id}
        await self.event_bus.publish_async(
            Event(type=event_type, payload=payload, source="agent")
        )
