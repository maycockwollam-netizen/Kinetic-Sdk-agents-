"""M3 (#204) — Agent Communication Engine.

Typed message envelopes, transport-neutral backends (InMemory + optional
SQLite), explicit delivery semantics (no exactly-once claim), validation, and
observability events. Untrusted messages are data, never trusted instructions.
"""

from __future__ import annotations

import sqlite3
import threading
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

__all__ = [
    "DeliveryEvent",
    "InMemoryBus",
    "MessageEnvelope",
    "MessageType",
    "MessageBus",
    "SqliteBus",
    "validate_envelope",
]

import time
import uuid


def _mid() -> str:
    return "msg-" + uuid.uuid4().hex[:12]


class MessageType(str, Enum):
    TASK_REQUEST = "task_request"
    TASK_RESPONSE = "task_response"
    TASK_UPDATE = "task_update"
    DELEGATION_REQUEST = "delegation_request"
    DELEGATION_RESULT = "delegation_result"
    STATUS_UPDATE = "status_update"
    CONTEXT_SHARE = "context_share"
    EVIDENCE_SHARE = "evidence_share"
    APPROVAL_REQUEST = "approval_request"
    ERROR = "error"
    CANCEL = "cancel"
    HEARTBEAT = "heartbeat"


@dataclass(frozen=True)
class MessageEnvelope:
    message_id: str = field(default_factory=_mid)
    conversation_id: str = ""
    collaboration_id: str = ""
    sender: str = ""
    recipient: str = ""
    msg_type: MessageType = MessageType.TASK_REQUEST
    payload: dict[str, Any] = field(default_factory=dict)
    correlation_id: str = ""
    parent_message_id: str = ""
    expires_at: float = 0.0  # monotonic; 0 = no expiry
    schema_version: int = 1


class DeliveryEvent(str, Enum):
    SENT = "sent"
    RECEIVED = "received"
    ACKNOWLEDGED = "acknowledged"
    REJECTED = "rejected"
    EXPIRED = "expired"
    DUPLICATE = "duplicate"


class EventSink:
    """Bounded delivery-event sink (never grows memory without limit).

    Events are kept in a ring (``max_events``); when full the OLDEST event is
    evicted and counted via :attr:`dropped` — evictions are observable, never
    silent.
    """

    DEFAULT_MAX_EVENTS = 5000

    def __init__(self, max_events: int = DEFAULT_MAX_EVENTS) -> None:
        if max_events <= 0:
            raise ValueError("max_events must be positive")
        self._max_events = max_events
        self._events: deque[tuple[str, str]] = deque(maxlen=max_events)
        self._dropped = 0
        self._lock = threading.Lock()

    def emit(self, key: str, event: DeliveryEvent) -> None:
        with self._lock:
            if len(self._events) >= self._max_events:
                self._dropped += 1
            self._events.append((key, event.value))

    @property
    def events(self) -> tuple[tuple[str, str], ...]:
        with self._lock:
            return tuple(self._events)

    @property
    def dropped(self) -> int:
        with self._lock:
            return self._dropped


class MessageBus(Protocol):
    def send(self, envelope: MessageEnvelope) -> bool: ...
    def receive(self, recipient: str) -> list[MessageEnvelope]: ...


class InMemoryBus:
    """At-most-once, in-order-per-sender, duplicate-detected in-memory bus.

    Bounded: each recipient's mailbox holds at most ``max_mailbox`` messages
    (a send past capacity is REJECTED explicitly — never stolen by eviction),
    and the duplicate-detection window keeps at most ``max_seen`` message ids
    (oldest-first ring). A duplicate older than the window is treated as a new
    message — the bounded-window trade-off is documented, not hidden.
    """

    DEFAULT_MAX_MAILBOX = 1000
    DEFAULT_MAX_SEEN = 10000

    def __init__(
        self,
        sink: EventSink | None = None,
        *,
        max_mailbox: int = DEFAULT_MAX_MAILBOX,
        max_seen: int = DEFAULT_MAX_SEEN,
    ) -> None:
        if max_mailbox <= 0 or max_seen <= 0:
            raise ValueError("max_mailbox and max_seen must be positive")
        self.sink = sink or EventSink()
        self._mailboxes: dict[str, deque[MessageEnvelope]] = {}
        self._seen_ids: set[str] = set()
        self._seen_order: deque[str] = deque(maxlen=max_seen)
        self._max_mailbox = max_mailbox
        self._max_seen = max_seen
        self._dropped = 0
        self._lock = threading.Lock()

    def send(self, envelope: MessageEnvelope) -> bool:
        problems = validate_envelope(envelope)
        if problems:
            self.sink.emit(envelope.sender + "->" + envelope.recipient, DeliveryEvent.REJECTED)
            return False
        with self._lock:
            if envelope.message_id in self._seen_ids:
                self.sink.emit(envelope.sender + "->" + envelope.recipient, DeliveryEvent.DUPLICATE)
                return True  # idempotent: duplicate is ignored, not redelivered
            self._remember_seen_locked(envelope.message_id)
            q = self._mailboxes.get(envelope.recipient)
            if q is None:
                q = deque()
                self._mailboxes[envelope.recipient] = q
            if len(q) >= self._max_mailbox:
                self._dropped += 1
                self.sink.emit(envelope.sender + "->" + envelope.recipient, DeliveryEvent.REJECTED)
                return False  # explicit mailbox-full rejection, no silent loss
            q.append(envelope)
        self.sink.emit(envelope.sender + "->" + envelope.recipient, DeliveryEvent.SENT)
        return True

    def _remember_seen_locked(self, message_id: str) -> None:
        if len(self._seen_order) >= self._max_seen:
            oldest = self._seen_order.popleft()
            self._seen_ids.discard(oldest)
        self._seen_order.append(message_id)
        self._seen_ids.add(message_id)

    def receive(self, recipient: str) -> list[MessageEnvelope]:
        with self._lock:
            mails = self._mailboxes.get(recipient)
            self._mailboxes[recipient] = deque()
        out = []
        now = time.monotonic()
        for env in mails or []:
            if env.expires_at and now >= env.expires_at:
                self.sink.emit(env.sender + "->" + env.recipient, DeliveryEvent.EXPIRED)
                continue
            self.sink.emit(env.sender + "->" + env.recipient, DeliveryEvent.RECEIVED)
            out.append(env)
        return out

    @property
    def dropped(self) -> int:
        """Count of sends rejected because a mailbox was full (explicit, not silent)."""
        with self._lock:
            return self._dropped

    def __len__(self) -> int:
        with self._lock:
            return sum(len(v) for v in self._mailboxes.values())


class SqliteBus(MessageBus):
    """SQLite-backed bus (single host) with at-least-once receive semantics."""

    _DDL = [
        "CREATE TABLE IF NOT EXISTS messages (message_id TEXT PRIMARY KEY, conversation_id TEXT, collaboration_id TEXT, sender TEXT, recipient TEXT, msg_type TEXT, payload TEXT, created_at TEXT);",
        "CREATE INDEX IF NOT EXISTS idx_msgs_recipient ON messages(recipient);",
    ]

    def __init__(self, path, sink: EventSink | None = None) -> None:
        self.path = path
        self.sink = sink or EventSink()
        self._conn = sqlite3.connect(path)
        self.conn = self._conn
        for stmt in self._DDL:
            self._conn.execute(stmt)
        self._conn.commit()

    def send(self, envelope: MessageEnvelope) -> bool:
        import json

        problems = validate_envelope(envelope)
        if problems:
            self.sink.emit(":".join((envelope.sender, envelope.recipient)), DeliveryEvent.REJECTED)
            return False
        self._conn.execute(
            "INSERT OR IGNORE INTO messages (message_id, conversation_id, collaboration_id, sender, recipient, msg_type, payload, created_at) VALUES (?,?,?,?,?,?,?,?)",
            (envelope.message_id, envelope.conversation_id, envelope.collaboration_id,
             envelope.sender, envelope.recipient, envelope.msg_type.value,
             json.dumps(envelope.payload, default=str), time.strftime("%Y-%m-%dT%H:%M:%SZ")),
        )
        self._conn.commit()
        self.sink.emit(":".join((envelope.sender, envelope.recipient)), DeliveryEvent.SENT)
        return True

    def receive(self, recipient: str) -> list[MessageEnvelope]:
        import json

        rows = self._conn.execute(
            "SELECT message_id, msg_type, payload, sender, collaboration_id FROM messages WHERE recipient=?", (recipient,)
        ).fetchall()
        out = []
        for row in rows:
            out.append(MessageEnvelope(message_id=row[0], recipient=recipient, sender=row[3],
                                       collaboration_id=row[4] or "",
                                       msg_type=MessageType(row[1]),
                                       payload=json.loads(row[2]) if row[2] else {}))
            self.sink.emit(row[3] + "->" + recipient, DeliveryEvent.RECEIVED)
        return out

    def close(self) -> None:
        self._conn.close()


def validate_envelope(envelope: MessageEnvelope) -> list[str]:
    problems: list[str] = []
    if not envelope.sender or not envelope.recipient:
        problems.append("sender and recipient required")
    if not isinstance(envelope.msg_type, MessageType):
        problems.append("invalid msg_type")
    if not isinstance(envelope.payload, dict):
        problems.append("payload must be a dict")
    if envelope.sender == envelope.recipient:
        problems.append("sender == recipient")
    return problems