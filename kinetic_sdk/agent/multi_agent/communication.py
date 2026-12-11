"""M3 (#204) — Agent Communication Engine.

Typed message envelopes, transport-neutral backends (InMemory + optional
SQLite), explicit delivery semantics (no exactly-once claim), validation, and
observability events. Untrusted messages are data, never trusted instructions.
"""

from __future__ import annotations

import sqlite3
import threading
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


@dataclass
class EventSink:
    events: list[tuple[str, str]] = field(default_factory=list)  # (sender->recipient, DeliveryEvent.value)

    def emit(self, key: str, event: DeliveryEvent) -> None:
        self.events.append((key, event.value))


class MessageBus(Protocol):
    def send(self, envelope: MessageEnvelope) -> bool: ...
    def receive(self, recipient: str) -> list[MessageEnvelope]: ...


class InMemoryBus:
    """At-most-once, in-order-per-sender, duplicate-detected in-memory bus."""

    def __init__(self, sink: EventSink | None = None) -> None:
        self.sink = sink or EventSink()
        self._mailboxes: dict[str, list[MessageEnvelope]] = {}
        self._seen: set[str] = set()
        self._lock = threading.Lock()

    def send(self, envelope: MessageEnvelope) -> bool:
        problems = validate_envelope(envelope)
        if problems:
            self.sink.emit(envelope.sender + "->" + envelope.recipient, DeliveryEvent.REJECTED)
            return False
        with self._lock:
            if envelope.message_id in self._seen:
                self.sink.emit(envelope.sender + "->" + envelope.recipient, DeliveryEvent.DUPLICATE)
                return True  # idempotent: duplicate is ignored, not redelivered
            self._seen.add(envelope.message_id)
            self._mailboxes.setdefault(envelope.recipient, []).append(envelope)
        self.sink.emit(envelope.sender + "->" + envelope.recipient, DeliveryEvent.SENT)
        return True

    def receive(self, recipient: str) -> list[MessageEnvelope]:
        with self._lock:
            mails = self._mailboxes.get(recipient, [])
            self._mailboxes[recipient] = []
        out = []
        now = time.monotonic()
        for env in mails:
            if env.expires_at and now >= env.expires_at:
                self.sink.emit(env.sender + "->" + env.recipient, DeliveryEvent.EXPIRED)
                continue
            self.sink.emit(env.sender + "->" + env.recipient, DeliveryEvent.RECEIVED)
            out.append(env)
        return out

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