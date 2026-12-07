"""Controlled egress proxy with connection-level DNS/IP enforcement.

Gap addressed (PR #165 limitation): the URL-level ``page.route`` boundary
cannot stop DNS-rebinding on *subresources* — Chromium resolves a hostname at
connect time and could pick a private IP. This module provides a small
**stdlib HTTP CONNECT proxy** that is the single place the actual TCP
connection is made: it resolves the hostname itself, validates **every**
resolved IP against the :class:`~kinetic_sdk.browser.tool.NetworkPolicy`, and
only then connects to the validated address. Chromium configured with this
proxy cannot bypass it (all http/https egress goes through CONNECT).

TLS is preserved end-to-end: the proxy relays raw bytes after CONNECT and
never terminates, decrypts, re-signs or disables certificate verification.

Fail-closed: any DNS failure, any disallowed IP in the answer set (including
mixed public/private), an unknown-scheme CONNECT, or a proxy that is not ready
aborts the connection/launch — there is no direct-network fallback.
"""

from __future__ import annotations

import ipaddress
import socket
import socketserver
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable
from urllib.parse import urlparse

#: Semi-hostname browsers send for the proxy itself; never a real destination.
_CONTROL_HOSTS = {"proxy", "localhost", "127.0.0.1", }

#: CONNECT is used for TLS (443), ws/wss tunnelled as TLS, and cleartext http
#: also goes through CONNECT when a proxy is configured. We allow any port on
#: an allowed destination; ports are policy-checked separately if needed.
_DEFAULT_PORT_POLICY: tuple[int, ...] = (80, 443, 8080, 8443)


@dataclass
class EgressProxyEvent:
    """One decision made by the proxy, surfaced to security telemetry."""

    event_id: str
    kind: str  # proxy_started/stopped/failure/dns_resolution/destination_blocked/...
    hostname: str
    port: int
    decision: str
    reason: str
    destination_ip: str | None
    timestamp: float
    latency_ms: float | None


def _ip_is_blocked(ip_text: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_text.split("%")[0])
    except ValueError:
        return True  # unparseable address treated as unsafe
    return (
        addr.is_private or addr.is_loopback or addr.is_link_local
        or addr.is_reserved or addr.is_multicast or addr.is_unspecified
    )


class ControlledEgressProxy:
    """A minimal HTTP CONNECT proxy enforcing a ``NetworkPolicy``.

    Start it, wait for :meth:`is_ready`, then point ``chromium.launch`` at
    ``http://<host>:<port>``. Lifecycle is explicit: ``start``/``stop`` and a
    readiness event so the browser never runs without the proxy.
    """

    def __init__(
        self,
        policy: Any,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        dns_timeout: float = 3.0,
        relay_timeout: float = 30.0,
        max_connections: int = 64,
        on_event: Callable[[EgressProxyEvent], None] | None = None,
    ) -> None:
        self.policy = policy
        self.host = host
        self._dns_timeout = dns_timeout
        self._relay_timeout = relay_timeout
        self._max_connections = max_connections
        self._on_event = on_event
        self.port: int = 0
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._server: socketserver.ThreadingTCPServer | None = None
        self._stop = threading.Event()
        self._active: list[socket.socket] = []
        self._lock = threading.Lock()

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        if self._server is not None:
            return
        self._stop.clear()

        class _Handler(socketserver.BaseRequestHandler):
            def handle(self) -> None:  # type: ignore[override]
                server: "ControlledEgressProxy" = self.server.proxy  # type: ignore[attr-defined]
                server._handle_client(self.request)

        self._server = socketserver.ThreadingTCPServer(
            (self.host, self.port), _Handler, bind_and_activate=True
        )
        self._server.daemon_threads = True
        self._server.proxy = self  # type: ignore[attr-defined]
        self._server.max_connections = self._max_connections  # type: ignore[attr-defined]
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self._ready.set()
        self._emit(EgressProxyEvent("proxy_started", "started", self.host, self.port,
                                    "started", "listening", None, time.time(), None))

    def is_ready(self, timeout: float = 0.2) -> bool:
        return self._ready.wait(timeout) and self._thread is not None and self._thread.is_alive()

    def stop(self) -> None:
        self._ready.clear()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        with self._lock:
            for sock in self._active:
                try:
                    sock.close()
                except Exception:
                    pass
            self._active.clear()
        self._emit(EgressProxyEvent("proxy_stopped", "stopped", "", 0,
                                    "stopped", "shutdown", None, time.time(), None))

    # -- connection handling ------------------------------------------------

    def _handle_client(self, client: socket.socket) -> None:
        try:
            client.settimeout(self._dns_timeout)
            # Read until the header terminator so a fragmented browser request
            # is never processed mid-header.
            first = b""
            while b"\r\n\r\n" not in first and len(first) < 1024 * 1024:
                chunk = client.recv(65536)
                if not chunk:
                    break
                first += chunk
            if not first:
                return
            method = first.split(b" ", 1)[0]
            if method.upper() == b"CONNECT":
                self._handle_connect(client, first.split(b" ", 2)[1])
            else:
                # Proxy-style requests carry an *absolute-form* target
                # (http://host/path). Validate before touching the host.
                self._handle_plain(client, first)
        except Exception:
            try:
                client.close()
            except Exception:
                pass

    def _handle_plain(self, client: socket.socket, first: bytes) -> None:
        """Handle an absolute-form HTTP request through the proxy (not CONNECT)."""
        parts = first.split(b" ", 2)
        method = parts[0].decode("ascii", "replace")
        target = parts[1].decode("ascii", "replace")
        parsed = urlparse(target)
        if not parsed.hostname or parsed.scheme not in ("http", "https"):
            self._write_http(client, 400, b"unsupported proxy request")
            return
        host, port = parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)
        start = time.time()
        decision, reason, ip = self.resolve_and_validate(host, port)
        if decision != "allow" or ip is None:
            self._emit(EgressProxyEvent("destination_blocked", "blocked", host, port,
                                        decision, reason, None, time.time(),
                                        round((time.time() - start) * 1000, 2)))
            self._write_http(client, 403,
                             f"destination {host}:{port} blocked: {reason or 'no usable address'}\r\n".encode())
            return
        try:
            family = socket.AF_INET6 if ":" in ip else socket.AF_INET
            upstream = socket.socket(family, socket.SOCK_STREAM)
            upstream.settimeout(self._dns_timeout)
            upstream.connect((ip, port))
        except Exception as exc:
            self._emit(EgressProxyEvent("connection_rejected", "blocked", host, port,
                                        "deny", f"connect failed: {exc}", ip, time.time(), None))
            self._write_http(client, 502, f"connect failed: {exc}\r\n".encode())
            return
        self._emit(EgressProxyEvent("connection_established", "allow", host, port,
                                    "allow", "", _actual_peer(upstream), time.time(), None))
        # A generous relay timeout (keeps the tunnel alive but never hangs
        # forever when a peer goes silent).
        client.settimeout(self._relay_timeout)
        upstream.settimeout(self._relay_timeout)
        # Rewrite the absolute-form request line to origin-form and forward.
        path = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
        header_end = first.find(b"\r\n\r\n")
        body = b"" if header_end < 0 else first[header_end + 4:]
        head = first[:header_end] if header_end >= 0 else first
        _, _, rest = head.partition(b"\r\n")
        next_line = f"{method} {path} HTTP/1.1".encode("ascii")
        # headers + blank line + body
        upstream.sendall(next_line + b"\r\n" + rest + b"\r\n" + body)
        with self._lock:
            self._active.append(client)
            self._active.append(upstream)
        self._relay_http(client, upstream)

    def _handle_connect(self, client: socket.socket, target: bytes) -> None:
        try:
            hostport = target.decode("ascii", "replace")
            host, _, port_s = hostport.rpartition(":")
            port = int(port_s)
        except Exception:
            self._respond_error(client, "malformed CONNECT target")
            return
        start = time.time()
        decision, reason, ip = self.resolve_and_validate(host, port)
        if decision != "allow" or ip is None:
            self._emit(EgressProxyEvent("destination_blocked", "blocked", host, port,
                                        decision, reason, None, time.time(),
                                        round((time.time() - start) * 1000, 2)))
            self._respond_error(client, f"destination {host}:{port} blocked: {reason or 'no usable address'}")
            return
        try:
            family = socket.AF_INET6 if ":" in ip else socket.AF_INET
            upstream = socket.socket(family, socket.SOCK_STREAM)
            upstream.settimeout(self._dns_timeout)
            upstream.connect((ip, port))
        except Exception as exc:
            self._emit(EgressProxyEvent("connection_rejected", "blocked", host, port,
                                        "deny", f"connect failed: {exc}", ip, time.time(), None))
            self._respond_error(client, f"connect to {ip} failed: {exc}")
            return
        self._emit(EgressProxyEvent("connection_established", "allow", host, port,
                                    "allow", "", _actual_peer(upstream), time.time(), None))
        # A generous relay timeout (established tunnel stream; never hangs).
        client.settimeout(self._relay_timeout)
        upstream.settimeout(self._relay_timeout)
        client.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
        with self._lock:
            self._active.append(client)
            self._active.append(upstream)
        self._relay_full(client, upstream)

    def resolve_and_validate(self, host: str, port: int) -> tuple[str, str, str | None]:
        """Resolve *host* (all IPv4+IPv6) and return ``(decision, reason, ip)``."""
        host_allowed = getattr(self.policy, "host_allowed", None)
        if host_allowed is None or not host_allowed(host):
            return "block", f"host {host!r} not allowed by policy", None
        block_private = bool(getattr(self.policy, "block_private", True))
        try:
            infos = socket.getaddrinfo(host, port, family=socket.AF_UNSPEC,
                                       type=socket.SOCK_STREAM)
        except Exception:
            return "block", "dns resolution failed", None
        if not infos:
            return "block", "no address records", None
        chosen = None
        for _, _, _, _, sockaddr in infos:
            # getaddrinfo sockaddr[0] may be str or bytes; normalise to str
            ip = sockaddr[0].decode("ascii", "replace") if isinstance(sockaddr[0], bytes) else str(sockaddr[0])
            if block_private and _ip_is_blocked(ip):
                # ANY disallowed IP (mixed public/private) fails the destination
                return "block", f"address {ip} is private/link-local/reserved", None
            if chosen is None:
                chosen = ip
        if chosen is None:
            return "block", "no usable address", None
        return "allow", "", chosen

    def _relay_full(self, a: socket.socket, b: socket.socket) -> None:
        """Bidirectional stream relay (for CONNECT tunnels)."""
        self._relay_bidi(a, b)

    def _relay_http(self, a: socket.socket, b: socket.socket) -> None:
        """Bidirectional relay for absolute-form HTTP (request already sent)."""
        self._relay_bidi(a, b)

    def _relay_bidi(self, a: socket.socket, b: socket.socket) -> None:
        def pump(src: socket.socket, dst: socket.socket) -> None:
            try:
                while True:
                    chunk = src.recv(65536)
                    if not chunk:
                        break
                    dst.sendall(chunk)
            except Exception:
                pass
            finally:
                try:
                    dst.shutdown(socket.SHUT_WR)
                except Exception:
                    pass

        t1 = threading.Thread(target=pump, args=(a, b), daemon=True)
        t2 = threading.Thread(target=pump, args=(b, a), daemon=True)
        t1.start(); t2.start()
        t1.join(); t2.join()
        for sock in (a, b):
            try:
                sock.close()
            except Exception:
                pass
            with self._lock:
                if sock in self._active:
                    self._active.remove(sock)

    def _respond_error(self, client: socket.socket, msg: str) -> None:
        self._write_http(client, 403, f"{msg}\n".encode())

    @staticmethod
    def _write_http(client: socket.socket, code: int, body: bytes) -> None:
        try:
            client.sendall(f"HTTP/1.1 {code} {('OK' if code == 200 else 'Forbidden')}\r\n"
                           f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
        except Exception:
            pass
        try:
            client.close()
        except Exception:
            pass

    def _emit(self, ev: EgressProxyEvent) -> None:
        if self._on_event is not None:
            try:
                self._on_event(ev)
            except Exception:
                pass


def _actual_peer(sock: socket.socket) -> str | None:
    try:
        return sock.getpeername()[0]
    except Exception:
        return None
