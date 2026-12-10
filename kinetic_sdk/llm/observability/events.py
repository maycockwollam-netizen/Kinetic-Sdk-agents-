"""Structured observability events (PR #187).

An :class:`ObservabilityEvent` is a versioned, timestamped, correlation-tagged
record of one thing that happened during a request's life. It carries only
SAFE attributes (through :func:`safe_attributes`, which redacts secret-like
values and strips sensitive keys) — prompts, completions and credentials are
never stored by default.

These are OPERATIONAL events, distinct from the durable
:class:`~kinetic_sdk.llm.governance.events.GovernanceEvent` audit trail (the
Governance engine remains the authoritative accounting source; no duplicate
usage ledger exists here).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Protocol

from kinetic_sdk.security.redact import redact_secrets

#: Stable event names (schema v1).
REQUEST_STARTED = "REQUEST_STARTED"
REQUEST_COMPLETED = "REQUEST_COMPLETED"
REQUEST_FAILED = "REQUEST_FAILED"
REQUEST_CANCELLED = "REQUEST_CANCELLED"
ROUTING_STARTED = "ROUTING_STARTED"
ROUTING_COMPLETED = "ROUTING_COMPLETED"
ROUTING_REJECTED = "ROUTING_REJECTED"
MODEL_SELECTED = "MODEL_SELECTED"
RETRY_STARTED = "RETRY_STARTED"
RETRY_COMPLETED = "RETRY_COMPLETED"
RETRY_FAILED = "RETRY_FAILED"
CIRCUIT_OPENED = "CIRCUIT_OPENED"
CIRCUIT_CLOSED = "CIRCUIT_CLOSED"
CIRCUIT_HALF_OPEN = "CIRCUIT_HALF_OPEN"
FALLBACK_STARTED = "FALLBACK_STARTED"
FALLBACK_COMPLETED = "FALLBACK_COMPLETED"
TIMEOUT_OCCURRED = "TIMEOUT_OCCURRED"
PROVIDER_REQUEST_STARTED = "PROVIDER_REQUEST_STARTED"
PROVIDER_RESPONSE_RECEIVED = "PROVIDER_RESPONSE_RECEIVED"
PROVIDER_ERROR = "PROVIDER_ERROR"
PROVIDER_STREAM_STARTED = "PROVIDER_STREAM_STARTED"
PROVIDER_STREAM_COMPLETED = "PROVIDER_STREAM_COMPLETED"
PROVIDER_STREAM_INTERRUPTED = "PROVIDER_STREAM_INTERRUPTED"
GOVERNANCE_AUTHORIZED = "GOVERNANCE_AUTHORIZED"
GOVERNANCE_REJECTED = "GOVERNANCE_REJECTED"
BUDGET_RESERVED = "BUDGET_RESERVED"
BUDGET_RECONCILED = "BUDGET_RECONCILED"
USAGE_RECORDED = "USAGE_RECORDED"
COST_RECONCILED = "COST_RECONCILED"

#: Keys whose VALUES are never exported (drop entirely, even if redacted).
_SENSITIVE_KEYS = {
    "prompt", "completion", "content", "api_key", "password", "secret",
    "token", "credential", "authorization", "authorization_header", "req_body",
}

#: Core event-identity fields that caller METADATA must never override.
RESERVED_KEYS = frozenset({
    "event", "request_id", "trace_id", "span_id", "parent_span_id",
    "timestamp", "duration_ms", "status", "schema_version",
})

EVENT_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ObservabilityEvent:
    event_type: str
    request_id: str
    trace_id: str | None = None
    span_id: str | None = None
    parent_span_id: str | None = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    duration_ms: float | None = None
    status: str | None = None
    attributes: Mapping[str, Any] = field(default_factory=dict)
    schema_version: int = EVENT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "event": self.event_type,
            "request_id": self.request_id,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "timestamp": self.timestamp,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "schema_version": self.schema_version,
        }
        if self.attributes:
            result.update(dict(self.attributes))
        return result


class EventSink(Protocol):
    """Anything that accepts events (exporters, in-memory sinks, collectors)."""

    def accept(self, event: ObservabilityEvent) -> None: ...


def safe_attributes(attrs: Mapping[str, Any]) -> dict[str, Any]:
    """Return a leaf-only, redacted copy of *attrs* safe for export.

    Sensitive keys are dropped; string values are passed through
    :func:`~kinetic_sdk.security.redact.redact_secrets`. Nested structures are
    collapsed to their safe primitives (no prompt-sized blobs).
    """
    out: dict[str, Any] = {}
    for key, value in attrs.items():
        if key.lower() in _SENSITIVE_KEYS or key in RESERVED_KEYS:
            continue  # sensitive values AND core-identity fields are untouchable
        out[key] = _leaf(value)
    return out


def _leaf(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if value == value and value not in (float("inf"), float("-inf")) else None
    if isinstance(value, Mapping):
        return {
            k: _leaf(v) for k, v in value.items()
            if str(k).lower() not in _SENSITIVE_KEYS and k not in RESERVED_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_leaf(v) for v in value][:64]  # bound list size
    return str(value)[:512]