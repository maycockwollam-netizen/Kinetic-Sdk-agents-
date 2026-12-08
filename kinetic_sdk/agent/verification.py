"""Answer-verification wiring for the agent loop (Agent Engine, engine-internal).

Two concerns, both shared by the sync ``Agent`` and async ``AsyncAgent``:

* :func:`check_structured` — validate a structured final answer against a
  schema and drive the retry/correction loop.
* :func:`interpret_verdict` — turn a verifier outcome into an accept/reject
  verdict with fail-closed handling (``verifier_fail_closed``).

``emit`` calls return ``None`` on the sync agent and a coroutine on the async
one; functions return an "emittables" list the async caller ``await``s in
order. The verifier invocation itself stays caller-side (the sync agent calls
it directly, the async agent runs it in a worker thread via ``to_thread``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from kinetic_sdk.agent.orchestrator import verification_problems
from kinetic_sdk.agent.structured import CORRECTION_TEMPLATE, check_final_answer
from kinetic_sdk.security import redact_secrets
from kinetic_sdk.verify import VerificationEvidence

if TYPE_CHECKING:
    from kinetic_sdk.agent.agent import Agent
    from kinetic_sdk.agent.async_agent import AsyncAgent


def check_structured(
    agent: "Agent | AsyncAgent", schema: dict[str, Any], text: str, retries_left: int
) -> tuple[list[tuple[str, dict[str, Any]]], str]:
    """Validate *text* against *schema*; return ``(events, "break"|"retry")``.

    Success sets ``agent.structured_output`` (and verification evidence when
    required); failures append a correction user turn. The returned ``events``
    are emitted by the caller (sync ``_emit`` vs async ``await _emit``).
    """
    ok, value, problems = check_final_answer(schema, text)
    events: list[tuple[str, dict[str, Any]]] = []
    if ok:
        agent.structured_output = value
        if getattr(agent, "_effective_verify", False) and isinstance(value, dict):
            try:
                agent.verification_evidence = VerificationEvidence.from_dict(value)
            except Exception:
                agent.verification_evidence = None
        events.append(("agent.structured_output_parsed", {"schema": schema}))
        if getattr(agent, "_effective_verify", False):
            problems = verification_problems(agent.verification_evidence)
            if problems:
                events.append(("agent.verification_unverified", {"problems": problems}))
                if retries_left > 0:
                    agent.state.add_user_message(
                        "Your final answer does not prove the task is complete. "
                        f"Problems: {'; '.join(problems)}. "
                        "Reply with ONLY a corrected JSON object."
                    )
                    events.append(("agent.verification_retry", {"problems": problems}))
                    return events, "retry"
                return events, "break"
        return events, "break"
    if retries_left > 0:
        agent.state.add_user_message(CORRECTION_TEMPLATE.format(problems="; ".join(problems)))
        events.append(("agent.structured_output_retry", {"problems": problems}))
        return events, "retry"
    events.append(("agent.structured_output_invalid", {"problems": problems}))
    return events, "break"


def interpret_verdict(
    agent: "Agent | AsyncAgent", verdict: Any, exception: BaseException | None = None
) -> tuple[list[tuple[str, dict[str, Any]]], tuple[bool, str]]:
    """Turn a verifier outcome into ``(events, (accepted, feedback))``.

    Fail-closed by default: an exception or invalid verdict rejects the
    answer (never silently approves). Caller pre-computes ``verdict`` (direct
    call vs. ``to_thread``) and passes any raised ``exception``; the returned
    ``events`` are emitted by the caller.
    """
    events: list[tuple[str, dict[str, Any]]] = []
    if exception is not None:
        events.append(
            (
                "agent.verification_failed",
                {
                    "reason": "exception",
                    "error": redact_secrets(f"{type(exception).__name__}: {exception}"),
                },
            )
        )
        if not agent.verifier_fail_closed:
            return events, (True, "")
        return events, (False, "Verifier raised an error; final answer was not verified.")
    if not hasattr(verdict, "accepted") or not isinstance(verdict.accepted, bool):
        events.append(("agent.verification_failed", {"reason": "invalid_verdict"}))
        return events, (False, "Verifier returned an invalid verdict.")
    feedback = getattr(verdict, "feedback", "")
    if not isinstance(feedback, str):
        feedback = ""
    events.append(
        (
            "agent.verification_passed" if verdict.accepted else "agent.verification_failed",
            {"feedback": redact_secrets(feedback)},
        )
    )
    return events, (verdict.accepted, feedback)