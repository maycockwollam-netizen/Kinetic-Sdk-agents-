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


def test_real_navigation_invalidates_som(tmp_path):
    first = _mk_page(tmp_path, "one", '<a id="x">Go</a>')
    second = _mk_page(tmp_path, "two", "<p>changed</p>")
    with BrowserTool(network_policy=NetworkPolicy(allowed_file_roots=(str(tmp_path),))) as tool:
        tool.execute(action="navigate", url=first)
        tool.execute(action="annotate_som")
        assert tool._active_tab().som_generation is not None
        tool.execute(action="navigate", url=second)
        # navigation made the old SoM stale
        assert tool._active_tab().som_generation is None
        assert tool.execute(action="click_label", index=1).is_error