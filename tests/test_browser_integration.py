"""Real-Chromium integration tests for the Browser Vision Engine.

These exercise the real Playwright/Chromium path (launch, navigation,
multi-tab, screenshot, SoM). They **skip gracefully** when no launchable
browser is present (e.g. CI without ``playwright install chromium``), so the
suite stays green everywhere while still running for real here/when supported.

Docker CDP sandbox tests are NOT included: they need a Docker daemon, and are
only meaningful in an environment that has one. When that is available, add
them under a ``docker`` skip-guard in the same style.
"""

from __future__ import annotations

import pytest

from kinetic_sdk.browser import BrowserTool
from kinetic_sdk.browser.egress import ControlledEgressProxy
from kinetic_sdk.browser.tool import NetworkPolicy


def _launchable() -> bool:
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            browser.close()
        return True
    except Exception:
        return False


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not _launchable(), reason="no launchable Chromium"),
]


def _mk_page(tmp_path, name, body):
    # the ".html" extension matters: a file:// URL without it is served as a
    # non-HTML document, so Chromium renders it as text/plain (no title, no DOM)
    f = tmp_path / f"{name}.html"
    f.write_text(
        f"<html><head><title>{name}</title></head><body>{body}</body></html>",
        encoding="utf-8",
    )
    return f.as_uri()


def test_real_launch_navigate_and_title(tmp_path):
    url = _mk_page(tmp_path, "launch", "<h1>hi real chromium</h1>")
    with BrowserTool(network_policy=NetworkPolicy(allowed_file_roots=(str(tmp_path),))) as tool:
        assert not tool.execute(action="navigate", url=url).is_error
        obs = tool.execute(action="observe_page").output
        assert obs["title"] == "launch"
        assert obs["url"].startswith("file://")


def test_real_multitab(tmp_path):
    a = _mk_page(tmp_path, "tabA", "<p>A</p>")
    b = _mk_page(tmp_path, "tabB", "<p>B</p>")
    with BrowserTool(network_policy=NetworkPolicy(allowed_file_roots=(str(tmp_path),))) as tool:
        assert not tool.execute(action="navigate", url=a).is_error
        tool.execute(action="new_tab")
        assert not tool.execute(action="navigate", url=b).is_error
        tabs = tool.execute(action="list_tabs").output
        assert len(tabs) == 2
        # per-tab SoM is isolated
        tool.execute(action="switch_tab", index=0)
        assert tool.execute(action="observe_page").output["title"] == "tabA"
        tool.execute(action="switch_tab", index=1)
        assert tool.execute(action="observe_page").output["title"] == "tabB"
        tool.execute(action="close_tab")
        assert len(tool.execute(action="list_tabs").output) == 1


def test_real_screenshot(tmp_path):
    url = _mk_page(tmp_path, "shot", "<button>Go</button>")
    with BrowserTool(network_policy=NetworkPolicy(allowed_file_roots=(str(tmp_path),))) as tool:
        tool.execute(action="navigate", url=url)
        shot = tool.execute(action="screenshot")
        assert not shot.is_error
        assert shot.metadata["image_base64"]  # real PNG bytes exist


def test_real_som_annotate_and_click(tmp_path):
    url = _mk_page(tmp_path, "som", '<a href="#x" id="go">Go</a>')
    with BrowserTool(network_policy=NetworkPolicy(allowed_file_roots=(str(tmp_path),))) as tool:
        tool.execute(action="navigate", url=url)
        ann = tool.execute(action="annotate_som")
        assert not ann.is_error
        assert ann.metadata["count"] >= 1
        label = ann.output[0]["index"]
        res = tool.execute(action="click_label", index=label)
        assert not res.is_error
        assert "clicked label" in res.output


def test_real_network_boundary_blocks_subresource(tmp_path):
    """Real Chromium + real http.server: the egress route handler intercepts a
    page subresource to a blocked domain and lets the allowed one through.

    Uses a controlled localhost fixture; the test policy keeps private-network
    access only for this fixture while enforcing blocked_domains/schemes."""
    import http.server
    import socketserver
    import threading
    import time

    html = (
        "<html><head><title>net</title></head><body>"
        '<img src="http://blocked.invalid/track.gif">'
        '<img src="/ok.png">'
        "</body></html>"
    )

    class Handler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/page.html":
                body = html.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                body = b"X"
                self.send_response(200)
                self.send_header("Content-Length", "1")
                self.end_headers()
                self.wfile.write(body)

        def log_message(self, *a):  # silence
            pass

    with socketserver.TCPServer(("127.0.0.1", 0), Handler) as httpd:
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        policy = NetworkPolicy(
            block_private=False,  # reach the local fixture
            blocked_domains=("blocked.invalid",),
        )
        with BrowserTool(network_policy=policy) as tool:
            url = f"http://127.0.0.1:{port}/page.html"
            assert not tool.execute(action="navigate", url=url).is_error
            # wait for the subresource requests to be routed
            deadline = time.time() + 5
            while time.time() < deadline:
                if any("blocked.invalid" in e.get("url", "") for e in tool._security_events):
                    break
                time.sleep(0.1)
        blocked = [e for e in tool._security_events if "blocked.invalid" in e.get("url", "")]
        assert blocked, "blocked subresource was not intercepted"
        assert blocked[0]["decision"] == "block"
        # the allowed same-origin image went through (aggregate telemetry)
        assert tool._request_telemetry.get("image", 0) >= 1
        httpd.shutdown()


def test_browser_tool_egress_proxy_fail_closed_navigation():
    """With an egress proxy, BrowserTool still fails closed on a private
    navigation target (navigate pre-check) even though page.route is disabled
    in proxy mode."""
    proxy = ControlledEgressProxy(NetworkPolicy())
    tool = BrowserTool(network_policy=NetworkPolicy(), egress_proxy=proxy)
    result = tool.execute(action="navigate", url="http://169.254.169.254/latest/meta-data")
    assert result.is_error
    assert "private" in result.error or "not reachable" in result.error


def test_real_egress_proxy_rejects_private_at_connection():
    """Connection-level enforcement: a CONNECT to a private destination is
    refused by the proxy even though the request has no URL-level claim."""
    import socket as _s
    policy = NetworkPolicy()  # block_private=True default
    proxy = ControlledEgressProxy(policy)
    events = []
    proxy._on_event = events.append
    proxy.start()
    assert proxy.is_ready(1)
    try:
        conn = _s.create_connection(("127.0.0.1", proxy.port))
        conn.sendall(b"CONNECT 10.0.0.3:443 HTTP/1.1\r\nHost: 10.0.0.3\r\n\r\n")
        resp = conn.recv(200)
        assert b"403" in resp
        conn.close()
    finally:
        proxy.stop()
    assert any(e.event_id == "destination_blocked" for e in events)


def test_real_navigation_invalidates_som(tmp_path):
    first = _mk_page(tmp_path, "one", '<a id="x">Go</a>')
    second = _mk_page(tmp_path, "two", "<p>changed</p>")
    with BrowserTool(network_policy=NetworkPolicy(allowed_file_roots=(str(tmp_path),))) as tool:
        assert not tool.execute(action="navigate", url=first).is_error
        ann = tool.execute(action="annotate_som")
        assert not ann.is_error, ann.error
        assert ann.metadata["som_generation"] is not None
        # any stale labelled click is refused after annotation
        assert tool.execute(action="click_label", index=12345).is_error
        # navigating to a different page invalidates the old SoM labels
        assert not tool.execute(action="navigate", url=second).is_error
        assert tool.execute(action="click_label", index=1).is_error

def test_real_egress_proxy_tunnels_https(tmp_path):
    """Real Chromium through the CONNECT tunnel to a TLS origin: the proxy
    resolves+validates the destination and connects to it, and the recorded
    *peer IP* is the validated address (connection-level, not URL-level)."""
    import http.server
    import socketserver
    import ssl
    import subprocess
    import threading

    from playwright.sync_api import sync_playwright

    cert = tmp_path / "cert.pem"
    key = tmp_path / "key.pem"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048",
         "-keyout", str(key), "-out", str(cert), "-days", "1", "-nodes",
         "-subj", "/CN=127.0.0.1"],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    body = b"<html><head><title>proxytls</title></head><body>x</body></html>"

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
    tls_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls_ctx.load_cert_chain(str(cert), str(key))
    server.socket = tls_ctx.wrap_socket(server.socket, server_side=True)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    policy = NetworkPolicy(block_private=False)  # reach the local TLS fixture
    proxy = ControlledEgressProxy(policy)
    events = []
    proxy._on_event = events.append
    proxy.start()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                proxy={"server": f"http://127.0.0.1:{proxy.port}", "bypass": ""},
            )
            page = browser.new_context(ignore_https_errors=True).new_page()
            page.goto(f"https://127.0.0.1:{port}/x", timeout=8000)
            assert page.title() == "proxytls"
            browser.close()
        # the proxy saw the CONNECT, validated, and connected to the peer IP
        established = [e for e in events if e.event_id == "connection_established"]
        assert established, "no CONNECT tunnel via proxy"
        assert established[0].destination_ip == "127.0.0.1"
    finally:
        proxy.stop()
        server.shutdown()



