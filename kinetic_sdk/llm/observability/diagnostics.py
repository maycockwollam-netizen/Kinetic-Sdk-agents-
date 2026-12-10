"""Error diagnostics (PR #187), built on the PR #182 LLM error taxonomy.

:class:`ErrorDiagnostics` derives a safe, structured summary of a failure —
category, code, provider/model, attempt, retryability, failure stage and a
redacted message — WITHOUT storing the exception payload (which may contain
secrets). It reuses ``classify_llm_error`` / ``to_llm_error``; no second
taxonomy exists.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from kinetic_sdk.llm.errors import LLMError, to_llm_error
from kinetic_sdk.llm.models import classify_llm_error
from kinetic_sdk.security.redact import redact_secrets

#: Failure stages we can attribute (free-form but stable vocabulary).
STAGES = ("unknown", "governance", "routing", "reliability", "provider", "stream")


@dataclass(frozen=True)
class ErrorDiagnostics:
    category: str  # PR#182 coarse category (transient/auth/invalid/...)
    code: str
    provider: str | None
    model: str | None
    attempt_id: str | None
    retryable: bool
    timeout: bool
    failure_stage: str
    summary: str  # redacted
    timestamp: str

    @classmethod
    def from_exception(
        cls,
        exc: Exception,
        *,
        provider: str | None = None,
        model: str | None = None,
        attempt_id: str | None = None,
        failure_stage: str = "unknown",
    ) -> "ErrorDiagnostics":
        category = classify_llm_error(exc)
        if isinstance(exc, LLMError):
            retryable = exc.retryable
            code = f"{type(exc).__name__}:{category}"
        else:
            wrapped = to_llm_error(exc, provider=provider) if not isinstance(exc, LLMError) else exc
            retryable = getattr(wrapped, "retryable", False)
            if retryable is True or category == "transient":
                retryable = True
            code = f"{type(exc).__name__}:{category}"
        stage = failure_stage if failure_stage in STAGES else "unknown"
        return cls(
            category=category,
            code=code,
            provider=provider,
            model=model,
            attempt_id=attempt_id,
            retryable=bool(retryable),
            timeout="timeout" in type(exc).__name__.lower() or "timeout" in category,
            failure_stage=stage,
            summary=redact_secrets(f"{type(exc).__name__}: {exc}")[:512],
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "code": self.code,
            "provider": self.provider,
            "model": self.model,
            "attempt_id": self.attempt_id,
            "retryable": self.retryable,
            "timeout": self.timeout,
            "failure_stage": self.failure_stage,
            "summary": self.summary,
            "timestamp": self.timestamp,
        }