"""Observability exporters (PR #187).

Exporters accept :class:`~kinetic_sdk.llm.observability.events.ObservabilityEvent`s
via a NON-BLOCKING path: a bounded queue + daemon worker processes them, and
when the queue is full events are DROPPED (counted) rather than blocking the
LLM request. ``flush`` waits for the queue to drain; ``shutdown`` stops the
worker. Exporter failures are contained and counted — they never raise into
the calling code. Prometheus server / dashboard are out of scope.
"""

from __future__ import annotations

import json
import threading
import time
from abc import ABC
from pathlib import Path
from queue import Full, Queue
from typing import Any, Callable

from kinetic_sdk.llm.observability.events import ObservabilityEvent

_STOP = object()


class Exporter(ABC):
    """Receives events; bounded, non-blocking, failure-isolated."""

    def accept(self, event: ObservabilityEvent) -> None:
        ...

    def flush(self, timeout: float = 5.0) -> None:
        ...

    def shutdown(self) -> None:
        ...

    @property
    def dropped(self) -> int:
        return 0

    @property
    def queue_size(self) -> int:
        return 0


class _QueuedExporter(Exporter):
    _handle: Callable[[ObservabilityEvent], None]

    def __init__(self, maxsize: int = 1024) -> None:
        self._q: Queue[Any] = Queue(maxsize=maxsize)
        self._dropped = 0
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        #: Events accepted but not yet fully written; incremented atomically on
        #: ``accept`` and decremented after processing, so ``flush`` has NO race
        #: between dequeue and the worker's busy phase.
        self._pending = 0
        self._closed = False
        self._thread = threading.Thread(target=self._run, daemon=True, name="kinetic-obs")
        self._thread.start()

    def accept(self, event: ObservabilityEvent) -> None:
        if self._closed:
            return
        with self._cond:
            if self._q.full():
                self._dropped += 1
                return
            self._pending += 1
        try:
            self._q.put_nowait(event)
        except Full:  # pragma: no cover - guarded above
            with self._cond:
                self._pending -= 1
                self._dropped += 1

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is _STOP:
                self._q.task_done()
                break
            try:
                self._handle(item)
            except Exception:  # noqa: BLE001 - exporter must not break anything
                with self._lock:
                    self._dropped += 1
            finally:
                with self._cond:
                    self._pending -= 1
                    self._cond.notify_all()
                self._q.task_done()

    def flush(self, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._pending > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                self._cond.wait(remaining)

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._q.put_nowait(_STOP)
        except Full:
            pass
        self._thread.join(timeout=5.0)

    @property
    def dropped(self) -> int:
        with self._lock:
            return self._dropped

    @property
    def queue_size(self) -> int:
        return self._q.qsize()


class InMemoryExporter(Exporter):
    """Collect events in-process (tests / local dev / diagnostics).

    ``max_events`` bounds retention: when exceeded, the OLDEST events are
    dropped (counted via :attr:`dropped`) so memory stays bounded by default
    (unbounded when ``max_events`` is ``None``).
    """

    def __init__(self, max_events: int | None = None) -> None:
        self._events: list[ObservabilityEvent] = []
        self._max = max_events
        self._dropped_internal = 0
        self._lock = threading.Lock()
        self._closed = False

    def accept(self, event: ObservabilityEvent) -> None:
        if self._closed:
            return
        with self._lock:
            if self._max is not None and len(self._events) >= self._max:
                self._events.pop(0)
                self._dropped_internal += 1
            self._events.append(event)

    def flush(self, timeout: float = 5.0) -> None:
        pass

    def shutdown(self) -> None:
        self._closed = True

    @property
    def dropped(self) -> int:
        with self._lock:
            return self._dropped_internal

    def events(self) -> list[ObservabilityEvent]:
        with self._lock:
            return list(self._events)

    def of_type(self, event_type: str) -> list[ObservabilityEvent]:
        with self._lock:
            return [e for e in self._events if e.event_type == event_type]


class JSONLExporter(_QueuedExporter):
    """Append structured events as JSON lines (bounded queue)."""

    def __init__(self, path: str | Path, maxsize: int = 1024) -> None:
        super().__init__(maxsize=maxsize)
        self._path = Path(path)

    def _handle(self, event: ObservabilityEvent) -> None:
        line = json.dumps(event.to_dict(), sort_keys=True, default=str)
        with open(self._path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


class CustomExporter(_QueuedExporter):
    """Forward events to a developer callback (bounded queue)."""

    def __init__(self, callback: Callable[[ObservabilityEvent], None], maxsize: int = 1024) -> None:
        super().__init__(maxsize=maxsize)
        self._callback = callback

    def _handle(self, event: ObservabilityEvent) -> None:
        self._callback(event)