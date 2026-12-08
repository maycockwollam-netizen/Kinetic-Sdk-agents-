"""Unit tests for the controlled egress proxy (connection-level DNS/IP check)."""

from __future__ import annotations

import socket

from kinetic_sdk.browser.egress import ControlledEgressProxy, _ip_is_blocked


class _FakePolicy:
    def __init__(self, block_private=True, allowed=True, blocked_extra=()):
        self.block_private = block_private
        self._allowed = allowed

    def host_allowed(self, host):
        return self._allowed


def _resolver(mapping):
    def resolve(host, port, **_: object):
        return [(socket.AF_INET, 1, 6, "", (ip, port)) for ip in mapping.get(host, [])]

    return resolve


def test_ip_is_blocked_classification():
    for ip in ("127.0.0.1", "10.0.0.1", "192.168.1.1", "169.254.169.254",
               "fe80::1", "::1", "224.0.0.1"):
        assert _ip_is_blocked(ip), ip
    assert not _ip_is_blocked("8.8.8.8")
    assert not _ip_is_blocked("93.184.216.34")
    assert _ip_is_blocked("not-an-ip")  # unparseable -> unsafe


def test_resolver_allows_public_and_blocks_private(monkeypatch):
    p = ControlledEgressProxy(_FakePolicy())
    monkeypatch.setattr(socket, "getaddrinfo",
                        _resolver({"good.com": ["93.184.216.34"]}))
    assert p.resolve_and_validate("good.com", 443) == ("allow", "", "93.184.216.34")

    monkeypatch.setattr(socket, "getaddrinfo",
                        _resolver({"priv.com": ["10.0.0.5"]}))
    d, r, _ = p.resolve_and_validate("priv.com", 443)
    assert d == "block" and "private" in r


def test_resolver_mixed_answers_fail_closed(monkeypatch):
    p = ControlledEgressProxy(_FakePolicy())
    monkeypatch.setattr(socket, "getaddrinfo",
                        _resolver({"mixed.com": ["93.184.216.34", "10.0.0.5"]}))
    d, r, _ = p.resolve_and_validate("mixed.com", 443)
    assert d == "block" and "private" in r


def test_resolver_metadata_and_ipv6_blocked(monkeypatch):
    p = ControlledEgressProxy(_FakePolicy())
    monkeypatch.setattr(socket, "getaddrinfo",
                        _resolver({"meta.com": ["169.254.169.254"]}))
    assert p.resolve_and_validate("meta.com", 80)[0] == "block"
    monkeypatch.setattr(socket, "getaddrinfo",
                        _resolver({"v6.com": ["fe80::1"]}))
    assert p.resolve_and_validate("v6.com", 443)[0] == "block"


def test_resolver_dns_failure_fail_closed(monkeypatch):
    p = ControlledEgressProxy(_FakePolicy())
    def boom(*_a, **_k):
        raise socket.gaierror("no such host")
    monkeypatch.setattr(socket, "getaddrinfo", boom)
    assert p.resolve_and_validate("unknown.invalid", 443)[0] == "block"


def test_resolver_dns_empty_and_host_not_allowed(monkeypatch):
    p = ControlledEgressProxy(_FakePolicy())
    monkeypatch.setattr(socket, "getaddrinfo", _resolver({"none.com": []}))
    assert p.resolve_and_validate("none.com", 443)[0] == "block"
    p2 = ControlledEgressProxy(_FakePolicy(allowed=False))
    monkeypatch.setattr(socket, "getaddrinfo",
                        _resolver({"bad.com": ["93.184.216.34"]}))
    assert "not allowed" in p2.resolve_and_validate("bad.com", 443)[1]


def test_resolver_honours_block_private_false(monkeypatch):
    p = ControlledEgressProxy(_FakePolicy(block_private=False))
    monkeypatch.setattr(socket, "getaddrinfo", _resolver({"host": ["127.0.0.1"]}))
    assert p.resolve_and_validate("host", 443)[0] == "allow"


class _FakeRoute:
    # a minimal socket-like object so _handle_connect can run without a server
    def __init__(self, send_fail=False):
        self.sent = []
        self.closed = False
        self._fail = send_fail

    def recv(self, _n):
        return b""

    def sendall(self, data):
        self.sent.append(data)

    def settimeout(self, _t):
        pass

    def close(self):
        self.closed = True


def test_connect_rejects_blocked_private_destination(monkeypatch):
    proxy = ControlledEgressProxy(_FakePolicy())
    monkeypatch.setattr(socket, "getaddrinfo",
                        _resolver({"127.0.0.1": ["127.0.0.1"]}))
    events = []
    proxy._on_event = events.append
    client = _FakeRoute()
    proxy._handle_client(_box(client, b"CONNECT 127.0.0.1:443 HTTP/1.1\r\n\r\n"))
    assert any(b"403" in ch for ch in client.sent), client.sent
    assert any(e.event_id == "destination_blocked" and e.decision == "block"
               for e in events)


def _box(client, req_line):
    # route-style: recv returns the CONNECT line once
    class Wrapper:
        def recv(self, _n):
            return req_line if not getattr(self, "_got", False) else (setattr(self, "_got", True) or b"")
        def sendall(self, data):
            client.sendall(data)
        def settimeout(self, _t):
            client.settimeout(_t)
        def close(self):
            client.close()
    return Wrapper()