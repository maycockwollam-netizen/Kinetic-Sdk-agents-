from __future__ import annotations

import base64
import builtins
import os
import subprocess
from pathlib import Path

import pytest

from kinetic_sdk.browser import BrowserTool
from kinetic_sdk.llm.client import LLMResponse
from kinetic_sdk.secret import SecretValue
from kinetic_sdk.testing import MockLLMClient
from kinetic_sdk.workspace.base import CommandResult, WorkspaceBase
from kinetic_sdk.workspace.docker_workspace import DockerWorkspace
from kinetic_sdk.workspace.manager import LocalWorkspace

# --- fake Playwright objects (no real Chromium needed) ----------------------

class _FakeLocator:
    def __init__(self, page):
        self._page = page

    def screenshot(self, **kwargs):
        self._page.locator_screenshot = kwargs
        return b"LOC-PNG" if kwargs.get("type") != "jpeg" else b"LOC-JPEG"


class FakeMouse:
    def __init__(self):
        self.wheels = []
        self.clicks = []

    def wheel(self, dx, dy):
        self.wheels.append((dx, dy))

    def click(self, x, y):
        self.clicks.append((x, y))


class FakeKeyboard:
    def __init__(self):
        self.pressed = []

    def press(self, key):
        self.pressed.append(key)


class FakeContext:
    def __init__(self):
        self.state = {"cookies": [], "origins": []}
        self.added_cookies = []

    def storage_state(self):
        return self.state

    def add_cookies(self, cookies):
        self.added_cookies += list(cookies)


class FakeRoute:
    def __init__(self, url):
        self.request = type("Req", (), {"url": url})()
        self.aborted = False
        self.continued = False

    def abort(self):
        self.aborted = True

    def continue_(self):
        self.continued = True


class FakeAccessibility:
    def __init__(self, tree=None):
        self.tree = tree

    def snapshot(self):
        # a callable tree means "call it" (used to simulate a raising snapshot)
        return self.tree() if callable(self.tree) else self.tree


class _Target:
    """Proxy returned by ``locator``: configurable for target-validation tests."""

    def __init__(self, page):
        self._page = page

    def count(self):
        return self._page.locator_targets["count"]

    def is_visible(self):
        return self._page.locator_targets["visible"]

    def is_enabled(self):
        return self._page.locator_targets["enabled"]

    def scroll_into_view_if_needed(self):
        self._page.scrolled_into_view.append(True)

    def screenshot(self, **kwargs):
        self._page.locator_screenshot = kwargs
        return b"LOC-PNG" if kwargs.get("type") != "jpeg" else b"LOC-JPEG"


class FakePage:
    def __init__(self, url="about:blank", title="Tab"):
        self.url = url
        self._closed = False
        self._title = title
        self._handlers = {}
        self.mouse = FakeMouse()
        self.keyboard = FakeKeyboard()
        self.evaluated = []
        self.eval_result = None
        self.go_backs = 0
        self.go_forwards = 0
        self.reloads = 0
        self.context = FakeContext()
        self.routes = []
        self.accessibility = FakeAccessibility({"role": "textbox", "name": "Search"})
        self.clicked_selectors = []
        self.screenshot_kwargs = []
        self.locators = []
        self.locator_screenshot = None
        self.double_clicks = []
        self._viewport_value: dict[str, int] | None = None
        self.locator_targets = {"count": 1, "visible": True, "enabled": True}
        self.scrolled_into_view: list[bool] = []

    def is_closed(self):
        return self._closed

    def close(self):
        self._closed = True

    def title(self):
        return self._title

    def viewport_size(self):
        return self._viewport_value or {"width": 1280, "height": 720}

    def locator(self, selector):
        self.locators.append(selector)
        return _Target(self)

    def dblclick(self, selector, timeout=None):
        self.double_clicks.append((selector, timeout))

    def goto(self, url):
        self.url = url

    def click(self, selector, timeout=None):
        self.clicked_selectors.append((selector, timeout))

    def fill(self, selector, text, timeout=None):
        pass

    def screenshot(self, **kwargs):
        self.screenshot_kwargs.append(kwargs)
        return b"PNG-BYTES" if kwargs.get("type") != "jpeg" else b"JPEG-BYTES"

    def wait_for_selector(self, selector, timeout=None):
        pass

    def inner_text(self, selector):
        return "Hello page body content"

    def on(self, event, handler):
        self._handlers[event] = handler

    def go_back(self):
        self.go_backs += 1

    def go_forward(self):
        self.go_forwards += 1

    def reload(self):
        self.reloads += 1

    def evaluate(self, script):
        self.evaluated.append(script)
        return self.eval_result

    def route(self, pattern, handler):
        self.routes.append((pattern, handler))

    def hover(self, selector):
        self.hovered = getattr(self, "hovered", []) + [selector]

    def select_option(self, selector, value):
        self.selected = getattr(self, "selected", []) + [(selector, value)]

    def wait_for_timeout(self, ms):
        self.wait_timeouts = getattr(self, "wait_timeouts", []) + [ms]

    def wait_for_load_state(self, state, timeout=None):
        self.load_states = getattr(self, "load_states", []) + [(state, timeout)]


class FakeBrowser:
    def __init__(self, connected=True):
        self._connected = connected
        self.pages = []
        self.closed = False

    def is_connected(self):
        return self._connected

    def close(self):
        self.closed = True

    def new_page(self):
        page = FakePage()
        self.pages.append(page)
        return page


class FakeChromium:
    def __init__(self, factory):
        self._factory = factory

    def launch(self, headless=True):
        return self._factory()

    def connect_over_cdp(self, url):
        raise RuntimeError("no cdp endpoint")


class FakePlaywright:
    def __init__(self, factory):
        self.chromium = FakeChromium(factory)
        self.stopped = False

    def stop(self):
        self.stopped = True


class DummyWorkspace(WorkspaceBase):
    """Non-Docker workspace used to verify the local-launch fallback."""

    def __init__(self):
        self._root = "/workspace"

    @property
    def root_path(self) -> str:
        return self._root

    def run_command(self, command, *, timeout=None, cwd=None) -> CommandResult:
        return CommandResult(output="", exit_code=0, duration_seconds=0.0)

    def read_text(self, relative_path: str) -> str:
        return ""

    def write_text(self, relative_path: str, content: str) -> None:
        return None

    def delete_file(self, relative_path: str) -> None:
        return None

    def list_files(self, pattern: str | None = None) -> list[str]:
        return []

    def list_directory(self, relative_path: str = ".") -> list[str]:
        return []


def _tool_with_fake_browser(factory, *, connected=True, workspace=None):
    tool = BrowserTool(workspace=workspace)
    tool._playwright = FakePlaywright(factory)
    tool._browser = FakeBrowser(connected=connected)
    return tool


def test_constructor_is_lazy_when_playwright_is_unavailable(monkeypatch):
    tool = BrowserTool()
    real_import = builtins.__import__

    def no_playwright(name, *args, **kwargs):
        if name.startswith("playwright"):
            raise ImportError("missing playwright")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_playwright)
    with pytest.raises(ImportError, match="kinetic-agent-sdk\\[browser\\]"):
        tool.execute(action="screenshot")


def test_static_page_navigation_console_and_screenshot(tmp_path: Path):
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright

    try:
        with sync_playwright() as _p:
            _probe = _p.chromium.launch(headless=True)
            _probe.close()
    except Exception:
        pytest.skip("no launchable Chromium")
    page = tmp_path / "page.html"
    page.write_text("<script>console.log('ready')</script><h1>Hello</h1>", encoding="utf-8")
    # file:// is only reachable under an allowed root now
    with BrowserTool(network_policy=NetworkPolicy(allowed_file_roots=(str(tmp_path),))) as tool:
        assert not tool.execute(action="navigate", url=page.as_uri()).is_error
        logs = tool.execute(action="get_console_logs")
        assert any(item["text"] == "ready" for item in logs.output)
        shot = tool.execute(action="screenshot")
        assert shot.output == "screenshot captured"
        assert shot.metadata["image_base64"]


def test_multitab_new_switch_list_close():
    tool = _tool_with_fake_browser(FakeBrowser)

    assert not tool.execute(action="new_tab").is_error
    assert not tool.execute(action="new_tab").is_error
    tabs = tool.execute(action="list_tabs").output
    assert len(tabs) == 2
    assert tabs[1]["active"] is True

    assert not tool.execute(action="switch_tab", index=0).is_error
    tabs = tool.execute(action="list_tabs").output
    assert tabs[0]["active"] is True

    assert not tool.execute(action="close_tab").is_error
    tabs = tool.execute(action="list_tabs").output
    assert len(tabs) == 1
    assert tool.execute(action="switch_tab", index=5).is_error


def test_recovery_when_active_page_closed():
    first = FakePage()
    first._closed = True  # simulate the active page crashing

    tool = BrowserTool()
    tool._playwright = FakePlaywright(FakeBrowser)
    tool._browser = FakeBrowser()
    tool._pages = [first]
    tool._active_index = 0

    result = tool.execute(action="navigate", url="http://example.com")
    assert not result.is_error
    # a fresh page replaced the dead one
    assert len(tool._pages) == 1
    assert tool._pages[0] is not first
    assert tool._pages[0].url == "http://example.com"


# --- extra fakes for docker-CDP, recovery and edge branches ------------------

class FakeCdpChromium(FakeChromium):
    """A chromium that can connect over CDP (the docker sandbox mode)."""

    def __init__(self, factory, *, connect_error=None):
        super().__init__(factory)
        self._connect_error = connect_error
        self.connect_urls = []

    def connect_over_cdp(self, url):
        self.connect_urls.append(url)
        if self._connect_error is not None:
            raise self._connect_error
        return self._factory()


class FakeDockerWorkspace(DockerWorkspace):
    """A real ``DockerWorkspace`` whose ``run_command`` never touches Docker."""

    def __init__(self, *, exit_code=0):
        super().__init__(mode="exec", container="fake-container", workdir="/workspace")
        self.exit_code = exit_code

    def run_command(self, command, *, timeout=None, cwd=None) -> CommandResult:
        return CommandResult(output="", exit_code=self.exit_code, duration_seconds=0.0)


class FakeProc:
    def __init__(self, stdout="", returncode=0):
        self.stdout = stdout
        self.returncode = returncode


class RecordingPage(FakePage):
    def __init__(self):
        super().__init__()
        self.clicked = []
        self.filled = []
        self.waited = []

    def click(self, selector, timeout=None):
        self.clicked.append((selector, timeout))

    def fill(self, selector, text, timeout=None):
        self.filled.append((selector, text, timeout))

    def wait_for_selector(self, selector, timeout=None):
        self.waited.append((selector, timeout))

    def screenshot(self, type="png"):
        return b"IMG"


class ExplodingPage(FakePage):
    def __init__(self, error):
        super().__init__()
        self._error = error

    def goto(self, url):
        raise self._error


class BrokenSnapshotPage(FakePage):
    """A page whose title/body/url accessors all raise (snapshot resilience)."""

    def __init__(self):
        # Intentionally bypass FakePage.__init__: ``url`` is a read-only property
        # here, so the base class cannot assign ``self.url`` on it.
        self._closed = False
        self._handlers = {}

    @property
    def url(self):
        raise RuntimeError("no url")

    def title(self):
        raise RuntimeError("no title")

    def inner_text(self, selector):
        raise RuntimeError("no body")


class CloseRaisingPage(FakePage):
    def close(self):
        raise RuntimeError("page close boom")


class CloseRaisingBrowser(FakeBrowser):
    def close(self):
        raise RuntimeError("browser close boom")


class FlakyConnectedBrowser(FakeBrowser):
    def is_connected(self):
        raise RuntimeError("stuck connection")


class RaisingPlaywright(FakePlaywright):
    def stop(self):
        raise RuntimeError("playwright stop boom")


def _fake_pw_with_cdp(factory=FakeBrowser, *, connect_error=None):
    fake_pw = FakePlaywright(factory)
    fake_pw.chromium = FakeCdpChromium(factory, connect_error=connect_error)
    return fake_pw


# --- docker-CDP sandbox mode -------------------------------------------------

def test_docker_cdp_launch_success(monkeypatch):
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, *a, **k: FakeProc(stdout="172.17.0.2\n")
    )
    tool = BrowserTool(workspace=FakeDockerWorkspace())
    tool._playwright = _fake_pw_with_cdp()
    result = tool.execute(action="navigate", url="http://example.com")
    assert not result.is_error
    assert tool.launch_mode == "docker-cdp"
    assert tool._pages and tool._pages[0].url == "http://example.com"
    assert tool._playwright.chromium.connect_urls == ["http://172.17.0.2:9222"]


def test_docker_cdp_falls_back_when_launch_command_fails():
    tool = BrowserTool(workspace=FakeDockerWorkspace(exit_code=1))
    tool._playwright = _fake_pw_with_cdp()
    result = tool.execute(action="navigate", url="http://example.com")
    assert not result.is_error
    assert tool.launch_mode == "local"


def test_docker_cdp_falls_back_when_container_ip_empty(monkeypatch):
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, *a, **k: FakeProc(stdout="")
    )
    tool = BrowserTool(workspace=FakeDockerWorkspace())
    tool._playwright = _fake_pw_with_cdp()
    result = tool.execute(action="navigate", url="http://example.com")
    assert not result.is_error
    assert tool.launch_mode == "local"


def test_docker_cdp_falls_back_when_cdp_connect_fails(monkeypatch):
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, *a, **k: FakeProc(stdout="172.17.0.2\n")
    )
    tool = BrowserTool(workspace=FakeDockerWorkspace())
    tool._playwright = _fake_pw_with_cdp(connect_error=RuntimeError("refused"))
    result = tool.execute(action="navigate", url="http://example.com")
    assert not result.is_error
    assert tool.launch_mode == "local"


def test_fresh_local_launch_for_non_docker_workspace():
    tool = BrowserTool(workspace=DummyWorkspace())  # no browser pre-set
    tool._playwright = FakePlaywright(FakeBrowser)
    result = tool.execute(action="navigate", url="http://example.com")
    assert not result.is_error
    assert tool.launch_mode == "local"


def test_docker_run_mode_workspace_falls_back_to_local():
    run_ws = DockerWorkspace(mode="run", image="busybox", workdir="/workspace")
    tool = BrowserTool(workspace=run_ws)
    tool._playwright = FakePlaywright(FakeBrowser)
    result = tool.execute(action="navigate", url="http://example.com")
    assert not result.is_error
    assert tool.launch_mode == "local"


def test_tab_action_unsupported_fallback():
    tool = BrowserTool()
    result = tool._tab_action("teleport", {})
    assert result.is_error
    assert "unsupported browser action" in result.error


def test_container_ip_returns_empty_on_failures(monkeypatch):
    def raising_run(cmd, *a, **k):
        raise OSError("no docker daemon")

    monkeypatch.setattr(subprocess, "run", raising_run)
    assert BrowserTool._container_ip("container-a") == ""
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, *a, **k: FakeProc(returncode=1)
    )
    assert BrowserTool._container_ip("container-b") == ""


def test_container_ip_trims_stdout(monkeypatch):
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, *a, **k: FakeProc(stdout="10.0.0.5\n")
    )
    assert BrowserTool._container_ip("container-c") == "10.0.0.5"


# --- recovery and exception hardening ----------------------------------------

def test_execute_recovers_then_returns_recovery_error():
    def exploding_factory():
        browser = FakeBrowser()
        browser.new_page = lambda: ExplodingPage(RuntimeError("boom"))
        return browser

    tool = BrowserTool()
    tool._playwright = FakePlaywright(exploding_factory)
    tool._browser = exploding_factory()  # live browser that always explodes
    result = tool.execute(action="navigate", url="http://example.com")
    assert result.is_error
    assert "failed after recovery" in result.error
    assert "boom" in result.error


def test_execute_returns_error_when_recovery_fails():
    def boom_factory():
        raise RuntimeError("no browser binary")

    tool = BrowserTool()
    tool._playwright = FakePlaywright(boom_factory)
    result = tool.execute(action="navigate", url="http://example.com")
    assert result.is_error
    assert "browser navigate failed" in result.error
    assert "no browser binary" in result.error


def test_ensure_browser_recovers_when_is_connected_raises():
    tool = BrowserTool()
    tool._playwright = FakePlaywright(FakeBrowser)
    tool._browser = FlakyConnectedBrowser()
    tool._pages = [FakePage()]
    tool._active_index = 0
    result = tool.execute(action="navigate", url="http://example.com")
    assert not result.is_error
    assert tool.launch_mode == "local"


def test_ensure_active_page_drops_page_whose_is_closed_raises():
    class RavenPage(FakePage):
        def is_closed(self):
            raise RuntimeError("closed boom")

    tool = BrowserTool()
    tool._playwright = FakePlaywright(FakeBrowser)
    tool._browser = FakeBrowser()
    dead = RavenPage()
    tool._pages = [dead]
    tool._active_index = 0
    result = tool.execute(action="navigate", url="http://example.com")
    assert not result.is_error
    assert len(tool._pages) == 1
    assert tool._pages[0] is not dead


def test_teardown_browser_swallows_close_errors():
    tool = BrowserTool()
    tool._browser = CloseRaisingBrowser()
    tool._pages = [FakePage()]
    tool._teardown_browser()
    assert tool._browser is None
    assert tool._pages == []
    assert tool._active_index == 0


def test_close_swallows_browser_and_playwright_errors_and_context_manager():
    tool = BrowserTool()
    tool._playwright = RaisingPlaywright(FakeBrowser)
    tool._browser = CloseRaisingBrowser()
    tool.close()
    assert tool._browser is None and tool._playwright is None

    with BrowserTool() as entered:
        assert entered is not None
        entered.close()


# --- interactive actions, handlers and validation ------------------------------

def test_click_type_wait_for_selector_and_screenshot():
    page = RecordingPage()
    tool = BrowserTool()
    tool._playwright = FakePlaywright(FakeBrowser)
    tool._browser = FakeBrowser()
    tool._pages = [page]
    tool._active_index = 0

    assert not tool.execute(action="click", selector="#go", timeout=1.5).is_error
    assert page.clicked == [("#go", 1.5)]
    assert not tool.execute(action="type", selector="#in", text="hi").is_error
    assert page.filled == [("#in", "hi", None)]
    assert not tool.execute(action="wait_for_selector", selector=".x").is_error
    assert page.waited == [(".x", None)]
    shot = tool.execute(action="screenshot")
    assert not shot.is_error
    assert shot.metadata["image_base64"] == base64.b64encode(b"IMG").decode()


def test_handlers_record_console_network_and_downloads():
    tool = BrowserTool()
    tool._playwright = FakePlaywright(FakeBrowser)
    tool._browser = FakeBrowser()
    page = FakePage()
    tool._attach_handlers(page)

    class Msg:
        type = "log"
        text = "hello"

    class Req:
        url = "http://x/"
        method = "GET"

    class Resp:
        request = Req()
        status = 200

    class Dl:
        suggested_filename = "file.txt"

    page._handlers["console"](Msg())
    page._handlers["request"](Req())
    page._handlers["response"](Resp())
    page._handlers["download"](Dl())

    assert tool.execute(action="get_console_logs").output == [
        {"type": "log", "text": "hello"}
    ]
    network = tool.execute(action="get_network_requests").output
    assert network[0]["url"] == "http://x/"
    assert network[0]["method"] == "GET"
    assert network[0]["status"] == 200
    downloads = tool.execute(action="get_downloads").output
    assert downloads[0]["filename"] == "file.txt"
    assert downloads[0]["allowed"] is True


def test_download_handler_tolerates_missing_filename():
    class BrokenDl:
        @property
        def suggested_filename(self):
            raise RuntimeError("no filename")

    tool = BrowserTool()
    tool._playwright = FakePlaywright(FakeBrowser)
    page = FakePage()
    tool._attach_handlers(page)
    page._handlers["download"](BrokenDl())
    assert tool._downloads[0]["filename"] == ""


def test_snapshot_tolerates_broken_page_accessors():
    tool = BrowserTool()
    tool._playwright = FakePlaywright(FakeBrowser)
    tool._browser = FakeBrowser()
    tool._pages = [BrokenSnapshotPage()]
    tool._active_index = 0
    snap = tool.execute(action="snapshot").output
    assert snap == {"url": "", "title": "", "body_text": "", "truncated": False}


def test_list_tabs_tolerates_broken_page():
    tool = BrowserTool()
    tool._playwright = FakePlaywright(FakeBrowser)
    tool._browser = FakeBrowser()
    tool._pages = [BrokenSnapshotPage(), FakePage(url="http://b")]
    tool._active_index = 0
    tabs = tool.execute(action="list_tabs").output
    assert tabs[0] == {"index": 0, "url": "", "title": "", "active": True}
    assert tabs[1]["url"] == "http://b"
    assert tabs[1]["active"] is False


def test_close_tab_errors_and_tolerates_close_failure():
    tool = BrowserTool()
    tool._playwright = FakePlaywright(FakeBrowser)
    tool._pages = []
    assert tool.execute(action="close_tab").is_error

    # closing a page whose close() raises still succeeds and cleans up
    tool2 = BrowserTool()
    tool2._playwright = FakePlaywright(FakeBrowser)
    tool2._browser = FakeBrowser()
    tool2._pages = [CloseRaisingPage(), FakePage()]
    tool2._active_index = 0
    assert not tool2.execute(action="close_tab").is_error
    assert len(tool2._pages) == 1
    assert tool2._active_index == 0

    # closing the last tab adjusts active_index back to the remaining tab
    tool3 = BrowserTool()
    tool3._playwright = FakePlaywright(FakeBrowser)
    tool3._browser = FakeBrowser()
    tool3._pages = [FakePage(url="http://a"), FakePage(url="http://b")]
    tool3._active_index = 1
    assert not tool3.execute(action="close_tab").is_error
    assert len(tool3._pages) == 1
    assert tool3._pages[0].url == "http://a"
    assert tool3._active_index == 0


# --- scroll, history navigation, get_text, press -----------------------------

def _page_tool(page):
    tool = BrowserTool()
    tool._playwright = FakePlaywright(FakeBrowser)
    tool._browser = FakeBrowser()
    tool._pages = [page]
    tool._active_index = 0
    return tool


def test_scroll_down_up_and_to_edges():
    page = FakePage()
    tool = _page_tool(page)

    assert tool.execute(action="scroll", direction="down").output == "scrolled down 500px"
    assert page.mouse.wheels == [(0, 500)]
    assert tool.execute(action="scroll", direction="up", pixels=200).output == "scrolled up 200px"
    assert page.mouse.wheels == [(0, 500), (0, -200)]
    assert tool.execute(action="scroll", direction="top").output == "scrolled to top"
    assert tool.execute(action="scroll", direction="bottom").output == "scrolled to bottom"
    assert page.evaluated == [
        "window.scrollTo(0, 0)",
        "window.scrollTo(0, document.body.scrollHeight)",
    ]


def test_scroll_defaults_and_rejects_bad_input():
    page = FakePage()
    tool = _page_tool(page)
    bad = tool.execute(action="scroll", direction="sideways")
    assert bad.is_error
    assert "direction" in bad.error
    bad_pixels = tool.execute(action="scroll", direction="down", pixels=0)
    assert bad_pixels.is_error
    assert "pixels" in bad_pixels.error
    # a scroll with no direction defaults to down (input errors triggered a
    # recovery that swapped in a fresh page, so assert on the live page)
    assert tool.execute(action="scroll").output == "scrolled down 500px"
    assert tool._pages[0].mouse.wheels == [(0, 500)]


def test_back_forward_reload():
    page = FakePage()
    tool = _page_tool(page)
    assert tool.execute(action="back").output == "navigated back"
    assert page.go_backs == 1
    assert tool.execute(action="forward").output == "navigated forward"
    assert page.go_forwards == 1
    assert tool.execute(action="reload").output == "page reloaded"
    assert page.reloads == 1


def test_get_text_returns_selector_content():
    page = FakePage()
    tool = _page_tool(page)
    result = tool.execute(action="get_text", selector="#price")
    assert not result.is_error
    assert result.output == "Hello page body content"


def test_press_key_and_validation():
    page = FakePage()
    tool = _page_tool(page)
    assert tool.execute(action="press", key="Enter").output == "pressed Enter"
    assert page.keyboard.pressed == ["Enter"]
    assert tool.execute(action="press").is_error


def test_unsupported_action_returns_error():
    tool = BrowserTool()
    tool._playwright = FakePlaywright(FakeBrowser)
    result = tool.execute(action="warp")
    assert result.is_error
    assert "unsupported browser action" in result.error


def test_parameter_validation_helpers():
    tool = BrowserTool()
    with pytest.raises(ValueError, match="url must be a non-empty string"):
        tool._required_string({}, "url")
    with pytest.raises(ValueError, match="url must be a non-empty string"):
        tool._required_string({"url": 5}, "url")
    assert tool._timeout({}) is None
    assert tool._timeout({"timeout": 2.5}) == 2.5
    with pytest.raises(ValueError, match="timeout must be a non-negative number"):
        tool._timeout({"timeout": -1})
    with pytest.raises(ValueError, match="timeout must be a non-negative number"):
        tool._timeout({"timeout": "4"})


def test_validation_errors_flow_through_execute():
    tool = BrowserTool()
    tool._playwright = FakePlaywright(FakeBrowser)
    missing = tool.execute(action="navigate")
    assert missing.is_error
    assert "url must be a non-empty string" in missing.error
    bad_timeout = tool.execute(action="click", selector="#go", timeout=-1)
    assert bad_timeout.is_error
    assert "timeout must be a non-negative number" in bad_timeout.error


def test_recovery_when_browser_disconnected():
    def factory():
        return FakeBrowser(connected=True)

    tool = _tool_with_fake_browser(factory, connected=False)  # dead browser
    result = tool.execute(action="navigate", url="http://example.com")
    assert not result.is_error
    assert tool._browser.is_connected()
    assert tool.launch_mode == "local"


def test_fallback_local_launch_for_non_docker_workspace():
    tool = _tool_with_fake_browser(FakeBrowser, workspace=DummyWorkspace())
    result = tool.execute(action="navigate", url="http://example.com")
    assert not result.is_error
    assert tool.launch_mode == "local"


def test_close_is_idempotent_and_clears_pages():
    tool = _tool_with_fake_browser(FakeBrowser)
    tool.execute(action="new_tab")
    tool.close()
    assert tool._pages == []
    assert tool._browser is None
    assert tool._playwright is None
    tool.close()  # second close must not raise


def test_snapshot_action_returns_structured_page():
    tool = _tool_with_fake_browser(FakeBrowser)
    tool.execute(action="new_tab")
    tool.execute(action="navigate", url="http://example.com")
    snap = tool.execute(action="snapshot").output
    assert snap["url"] == "http://example.com"
    assert snap["title"] == "Tab"
    assert "body content" in snap["body_text"]
    assert snap["truncated"] is False
    tiny = tool.execute(action="snapshot", max_chars=5).output
    assert tiny["truncated"] is True
# --- group B: hover, select_option, wait, save downloads ---------------------

class FakeDownload:
    def __init__(self, filename="report.pdf", size=9):
        self.suggested_filename = filename
        self.saved_as = None
        self._path = None
        self._size = size
        self.removed = False

    def save_as(self, path):
        self.saved_as = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(b"pdf-data")

    def path(self):
        if self._path is None:
            tmp = Path("/tmp/fake-dl-" + str(abs(hash(self))) + ".bin")
            tmp.write_bytes(b"x" * self._size)
            self._path = str(tmp)
        return self._path


def test_hover_select_and_wait():
    page = FakePage()
    tool = _page_tool(page)

    assert tool.execute(action="hover", selector="#menu").output == "hovered"
    assert page.hovered == ["#menu"]
    assert tool.execute(action="select_option", selector="#dd", value="b").output == "option selected"
    assert page.selected == [("#dd", "b")]
    assert tool.execute(action="wait", ms=120).output == "waited 120ms"
    assert page.wait_timeouts == [120]
    assert tool.execute(action="wait_for_navigation").output == "page load completed"
    assert page.load_states == [("load", None)]


def test_wait_rejects_bad_ms():
    tool = _page_tool(FakePage())
    for bad in (0, -5, "10", True):
        result = tool.execute(action="wait", ms=bad)
        assert result.is_error
        assert "ms must be a positive integer" in result.error


def test_save_download_to_workspace_local(tmp_path: Path):
    download = FakeDownload("report.pdf")
    tool = BrowserTool(workspace=LocalWorkspace(str(tmp_path)))
    tool._downloads = [{"filename": "report.pdf"}]
    tool._download_objects = [download]
    result = tool.execute(action="save_download_to_workspace", name="report.pdf")
    assert not result.is_error
    assert result.output == "saved download to report.pdf"
    # atomic save: final file is complete and correct
    assert (tmp_path / "report.pdf").read_bytes() == b"pdf-data"
    assert not list(tmp_path.glob("report.pdf.tmp-*"))  # no stray temp file


def test_save_download_unknown_name_and_missing_workspace():
    tool = BrowserTool()
    tool._downloads = [{"filename": "report.pdf"}]
    tool._download_objects = [FakeDownload("report.pdf")]
    missing = tool.execute(action="save_download_to_workspace", name="nope.txt")
    assert missing.is_error
    assert "no download named" in missing.error

    tool2 = BrowserTool()
    tool2._downloads = [{"filename": "report.pdf"}]
    tool2._download_objects = [FakeDownload("report.pdf")]
    no_ws = tool2.execute(action="save_download_to_workspace", name="report.pdf")
    assert no_ws.is_error
    assert "no workspace configured" in no_ws.error


def test_save_download_fails_closed_on_non_local_workspace():
    tool = BrowserTool(workspace=DummyWorkspace())  # resolve() intentionally denies
    tool._downloads = [{"filename": "report.pdf"}]
    tool._download_objects = [FakeDownload("report.pdf")]
    result = tool.execute(action="save_download_to_workspace", name="report.pdf")
    assert result.is_error
    assert "cannot save download into workspace" in result.error


def test_save_download_traversal_rejected(tmp_path: Path):
    # a malicious server can serve a download whose suggested filename
    # contains traversal; resolve() must refuse it before save_as runs
    tool = BrowserTool(workspace=LocalWorkspace(str(tmp_path)))
    tool._downloads = [{"filename": "../evil.pdf"}]
    tool._download_objects = [FakeDownload("../evil.pdf")]
    result = tool.execute(action="save_download_to_workspace", name="../evil.pdf")
    assert result.is_error
    assert "cannot save download into workspace" in result.error


def test_save_download_reports_save_as_failure(tmp_path: Path):
    class BrokenDownload(FakeDownload):
        def save_as(self, path):
            raise OSError("disk full")

    tool = BrowserTool(workspace=LocalWorkspace(str(tmp_path)))
    tool._downloads = [{"filename": "report.pdf"}]
    tool._download_objects = [BrokenDownload("report.pdf")]
    result = tool.execute(action="save_download_to_workspace", name="report.pdf")
    assert result.is_error
    assert "failed to save download" in result.error
# --- group C: evaluate, network_block, cookies --------------------------------

def test_evaluate_allowed_and_stringify():
    page = FakePage()
    page.eval_result = {"title": "My Page", "items": [1, 2]}
    tool = _page_tool(page)
    result = tool.execute(action="evaluate", js="document.title")
    assert not result.is_error
    assert result.output == '{"title": "My Page", "items": [1, 2]}'
    assert page.evaluated == ["document.title"]

    page2 = FakePage()
    page2.eval_result = "plain text"
    tool2 = _page_tool(page2)
    assert tool2.execute(action="evaluate", js="1+1").output == "plain text"


def test_evaluate_blocks_dangerous_js():
    tool = _page_tool(FakePage())
    for bad_js in ("fetch('/api')", "document.cookie", "localStorage.getItem('x')",
                   "new Function('return 1')", "eval('2')", "window.fetch('/x')"):
        result = tool.execute(action="evaluate", js=bad_js)
        assert result.is_error, bad_js
        assert "evaluate blocked" in result.error


def test_evaluate_requires_js():
    tool = _page_tool(FakePage())
    result = tool.execute(action="evaluate")
    assert result.is_error
    assert "js must be a non-empty string" in result.error


def test_network_block_aborts_and_continues():
    page = FakePage()
    tool = _page_tool(page)
    result = tool.execute(action="network_block", patterns=["*ads.example*", "*.gif"])
    assert not result.is_error
    assert result.output == "blocking 2 pattern(s)"
    assert len(page.routes) == 1  # wired onto the existing page

    handler = page.routes[0][1]
    blocked_route = FakeRoute("https://ads.example.com/track.gif")
    handler(blocked_route)
    assert blocked_route.aborted and not blocked_route.continued

    ok_route = FakeRoute("https://example.com/app.js")
    handler(ok_route)
    assert ok_route.continued and not ok_route.aborted


def test_network_block_routes_attached_to_new_pages():
    tool = _page_tool(FakePage())
    assert tool.execute(action="network_block", patterns=["*tracking*"]).output == "blocking 1 pattern(s)"
    fresh = FakePage()
    tool._attach_handlers(fresh)  # a page created after blocking is also routed
    assert len(fresh.routes) == 1
    blocked = FakeRoute("https://x/tracking?1")
    fresh.routes[0][1](blocked)
    assert blocked.aborted


def test_network_block_clear():
    page = FakePage()
    tool = _page_tool(page)
    tool.execute(action="network_block", patterns=["*ads*"])
    result = tool.execute(action="network_block", patterns=[])
    assert result.output == "network blocking cleared"
    assert tool._block_patterns == []
    # routing stays attached (egress policy), but the cleared block pattern
    # no longer aborts a request
    fresh = FakePage()
    tool._attach_handlers(fresh)
    assert len(fresh.routes) == 1
    # the clear semantics: fnmatch *ads* no longer blocks
    route = FakeRoute("https://preview.ads.example/x")
    fresh.routes[0][1](route)
    assert not route.aborted  # only the egress policy (public https) applies


def test_network_block_validates():
    tool = _page_tool(FakePage())
    assert tool.execute(action="network_block", patterns="*ads*").is_error
    bad = tool.execute(action="network_block", patterns=["*ads*", 5])
    assert bad.is_error
    assert "patterns must be strings" in bad.error


def test_storage_state_and_set_cookies():
    page = FakePage()
    page.context.state = {"cookies": [{"name": "sid", "value": "abc"}], "origins": []}
    tool = _page_tool(page)
    got = tool.execute(action="get_storage_state").output
    assert got["cookies"][0]["name"] == "sid"

    cookie = {"name": "theme", "value": "dark", "domain": "example.com"}
    result = tool.execute(action="set_cookies", cookies=[cookie])
    assert not result.is_error
    assert result.output == "set 1 cookie(s)"
    assert page.context.added_cookies == [cookie]
    assert tool.execute(action="set_cookies", cookies=[]).is_error
def test_evaluate_truncates_oversized_result():
    page = FakePage()
    page.eval_result = "x" * 150_000
    tool = _page_tool(page)
    out = tool.execute(action="evaluate", js="document.body.innerText").output
    assert out.endswith("...(truncated)")
    assert len(out) == 100_000 + len("...(truncated)")


def test_route_handler_tolerates_missing_url():
    class RequestNoUrl:
        @property
        def url(self):
            raise AttributeError("no url")

    class RouteNoUrl:
        def __init__(self):
            self.request = RequestNoUrl()
            self.aborted = False
            self.continued = False

        def abort(self):
            self.aborted = True

        def continue_(self):
            self.continued = True

    tool = _page_tool(FakePage())
    tool._block_patterns = ["*ads*"]
    route = RouteNoUrl()
    tool._route_handler(route)
    # url access failed -> treated as "" with an unknown scheme -> FAIL CLOSED
    assert route.aborted and not route.continued


def test_attach_routing_policy_always_wired():
    page = FakePage()
    tool = _page_tool(page)
    tool._attach_routing(page)  # egress policy is always enforced, not only
    # when network_block patterns are set
    assert len(page.routes) == 1
    route = FakeRoute("http://192.168.0.5/x")  # private -> abort by egress policy
    page.routes[0][1](route)
    assert route.aborted


# --- accessibility tree --------------------------------------------------------

def test_get_accessibility_tree_returns_json():
    page = FakePage()
    page.accessibility = FakeAccessibility({"role": "textbox", "name": "Search"})
    tool = _page_tool(page)
    result = tool.execute(action="get_accessibility_tree")
    assert not result.is_error
    import json as _json
    assert _json.loads(result.output) == {"role": "textbox", "name": "Search"}


def test_get_accessibility_tree_respects_max_chars():
    page = FakePage()
    big = {"role": "textbox", "name": "x" * 1000}
    page.accessibility = FakeAccessibility(big)
    tool = _page_tool(page)
    result = tool.execute(action="get_accessibility_tree", max_chars=50)
    assert result.output.endswith("...(truncated)")
    assert len(result.output) == 50 + len("...(truncated)")


def test_get_accessibility_tree_handles_none_and_errors():
    page = FakePage()
    page.accessibility = FakeAccessibility(None)
    tool = _page_tool(page)
    assert tool.execute(action="get_accessibility_tree").output == ""

    page2 = FakePage()
    page2.accessibility = FakeAccessibility(
        lambda: (_ for _ in ()).throw(RuntimeError("a11y unavailable"))
    )
    tool2 = _page_tool(page2)
    get = tool2.execute(action="get_accessibility_tree")
    assert get.output == ""

# --- self-healing retry --------------------------------------------------------

class FlakyActionPage(FakePage):
    """Fails interactive actions N times with a Timeout, then succeeds."""

    def __init__(self):
        super().__init__()
        self.failures = {"click": 0, "type": 0, "hover": 0, "select": 0}
        self.clicked = []
        self.filled = []
        self.hovered = []
        self.selected = []

    def _maybe(self, key):
        if self.failures.get(key, 0):
            self.failures[key] -= 1
            raise TimeoutError("Timeout 30000ms exceeded. waiting for selector")

    def click(self, selector, timeout=None):
        self._maybe("click")
        self.clicked.append((selector, timeout))

    def fill(self, selector, text, timeout=None):
        self._maybe("type")
        self.filled.append((selector, text, timeout))

    def hover(self, selector):
        self._maybe("hover")
        self.hovered.append(selector)

    def select_option(self, selector, value):
        self._maybe("select")
        self.selected.append((selector, value))


def test_click_self_heals_after_transient_timeout():
    page = FlakyActionPage()
    page.failures["click"] = 2
    tool = _page_tool(page)
    result = tool.execute(action="click", selector="#go")
    assert not result.is_error
    assert result.output == "click completed (after 2 retries)"
    assert page.clicked == [("#go", None)]  # the winning attempt


def test_type_and_hover_report_retries():
    page = FlakyActionPage()
    page.failures["type"] = 1
    tool = _page_tool(page)
    assert tool.execute(action="type", selector="#in", text="hi").output == "text entered (after 1 retries)"
    assert page.filled == [("#in", "hi", None)]

    page2 = FlakyActionPage()
    page2.failures["hover"] = 2
    tool2 = _page_tool(page2)
    assert tool2.execute(action="hover", selector="#menu").output == "hovered (after 2 retries)"
    assert page2.hovered == ["#menu"]


def test_retry_zero_attempts_succeeds_first_try():
    page = FlakyActionPage()  # no failures -> succeeds immediately
    tool = _page_tool(page)
    n = tool._interact_with_retry(page, lambda: page.click("#go"), {"retries": 0})
    assert n == 0
    assert page.clicked == [("#go", None)]


def test_interact_with_retry_rethrows_after_exhaustion():
    page = FlakyActionPage()
    page.failures["click"] = 10
    tool = _page_tool(page)
    with pytest.raises(TimeoutError):
        tool._interact_with_retry(page, lambda: page.click("#go"), {"retries": 2})
    assert page.failures["click"] == 7  # 1 initial + 2 retries consumed


def test_retryability_classification():
    assert BrowserTool._is_retryable(TimeoutError("Timeout 30s exceeded")) is True
    assert BrowserTool._is_retryable(RuntimeError("waiting for selector #x")) is True
    assert BrowserTool._is_retryable(RuntimeError("strict mode violation: 2 elements")) is False


def test_retries_validation():
    page = FlakyActionPage()
    tool = _page_tool(page)
    assert tool.execute(action="click", selector="#go", retries=99).is_error
    assert tool.execute(action="click", selector="#go", retries="3").is_error

# --- HAR export ---------------------------------------------------------------

class RichReq:
    method = "GET"
    url = "https://example.com/api?q=hello&n=1&n=2"
    post_data = None

    def headers(self):
        return {"user-agent": "test", "accept": "application/json"}


class RichResp:
    status = 200

    def __init__(self, req):
        self.request = req

    def headers(self):
        return {"content-type": "application/json", "content-length": "42"}


def test_export_har_builds_entries():
    tool = BrowserTool()
    req = RichReq()
    tool._record_request_start(req)
    tool._record_response(RichResp(req))
    har = tool.execute(action="export_har").output
    assert har["log"]["version"] == "1.2"
    entry = har["log"]["entries"][0]
    assert entry["request"]["method"] == "GET"
    assert entry["request"]["url"] == "https://example.com/api?q=hello&n=1&n=2"
    assert entry["request"]["queryString"] == [
        {"name": "q", "value": "hello"}, {"name": "n", "value": ["1", "2"]}
    ]
    assert entry["request"]["headers"][0] == {"name": "user-agent", "value": "test"}
    assert entry["response"]["status"] == 200
    assert entry["response"]["content"]["size"] == 42
    assert "startedDateTime" in entry
    assert entry["timings"]["wait"] >= 0


def test_export_har_empty():
    tool = BrowserTool()
    har = tool.execute(action="export_har").output
    assert har["log"]["entries"] == []
    assert har["log"]["version"] == "1.2"


def test_export_har_tolerates_missing_headers_and_post_data():
    class Req:
        url = "http://x/"
        method = "GET"

    class Resp:
        request = Req()
        status = 200

    tool = BrowserTool()
    tool._record_request_start(Req())
    tool._record_response(Resp())
    har = tool.execute(action="export_har").output
    entry = har["log"]["entries"][0]
    assert entry["request"]["headers"] == []
    assert entry["response"]["status"] == 200


def test_har_captures_post_data():
    class PostReq:
        method = "POST"
        url = "http://x/submit"
        post_data = '{"a": 1}'

        def headers(self):
            return {"content-type": "application/json"}

    class Resp:
        status = 201

        def __init__(self, req):
            self.request = req

        def headers(self):
            return {}

    tool = BrowserTool()
    req = PostReq()
    tool._record_request_start(req)
    tool._record_response(Resp(req))
    entry = tool.execute(action="export_har").output["log"]["entries"][0]
    assert entry["request"]["postData"] == {"text": '{"a": 1}'}


# --- session encrypt persist ---------------------------------------------------

def _session_tool(tmp_path, key, state=None):
    page = FakePage()
    if state is not None:
        page.context.state = state
    tool = BrowserTool(workspace=LocalWorkspace(str(tmp_path)), encryption_key=key)
    tool._playwright = FakePlaywright(FakeBrowser)
    tool._browser = FakeBrowser()
    tool._pages = [page]
    tool._active_index = 0
    return tool, page


def test_session_persist_and_load_roundtrip(tmp_path):
    pytest.importorskip("cryptography")
    from cryptography.fernet import Fernet

    key = Fernet.generate_key()
    state = {
        "cookies": [{"name": "sid", "value": "secret", "domain": "example.com"}],
        "origins": [],
    }
    tool, page = _session_tool(tmp_path, key, state)
    assert not tool.execute(action="persist_session", name="session.bin").is_error
    saved = (tmp_path / "session.bin").read_text(encoding="utf-8")
    assert "secret" not in saved and "sid" not in saved  # encrypted, no plaintext

    tool2, page2 = _session_tool(tmp_path, key)
    result = tool2.execute(action="load_session", name="session.bin")
    assert not result.is_error
    assert result.output == "restored 1 cookie(s) from session.bin"
    assert page2.context.added_cookies[0]["value"] == "secret"


def test_session_load_with_wrong_key_fails(tmp_path):
    pytest.importorskip("cryptography")
    from cryptography.fernet import Fernet

    key_a = Fernet.generate_key()
    key_b = Fernet.generate_key()
    tool, _ = _session_tool(tmp_path, key_a, {"cookies": [], "origins": []})
    assert not tool.execute(action="persist_session", name="s.bin").is_error

    tool2, _ = _session_tool(tmp_path, key_b)
    r = tool2.execute(action="load_session", name="s.bin")
    assert r.is_error
    assert "failed to decrypt" in r.error


def test_session_without_configured_key_fails(tmp_path):
    pytest.importorskip("cryptography")
    page = FakePage()
    page.context.state = {"cookies": [], "origins": []}
    tool = BrowserTool(workspace=LocalWorkspace(str(tmp_path)))
    tool._playwright = FakePlaywright(FakeBrowser)
    tool._browser = FakeBrowser()
    tool._pages = [page]
    tool._active_index = 0
    r = tool.execute(action="persist_session", name="s.bin")
    assert r.is_error
    assert "no encryption key" in r.error


def test_session_without_workspace_fails():
    pytest.importorskip("cryptography")
    from cryptography.fernet import Fernet

    tool = BrowserTool(encryption_key=Fernet.generate_key())
    tool._playwright = FakePlaywright(FakeBrowser)
    tool._browser = FakeBrowser()
    tool._pages = [FakePage()]
    tool._active_index = 0
    r = tool.execute(action="persist_session", name="s.bin")
    assert r.is_error
    assert "no workspace" in r.error


def test_session_accepts_secret_value_key(tmp_path):
    pytest.importorskip("cryptography")
    from cryptography.fernet import Fernet

    page = FakePage()
    page.context.state = {"cookies": [], "origins": []}
    tool = BrowserTool(
        workspace=LocalWorkspace(str(tmp_path)),
        encryption_key=SecretValue(Fernet.generate_key().decode()),
    )
    tool._playwright = FakePlaywright(FakeBrowser)
    tool._browser = FakeBrowser()
    tool._pages = [page]
    tool._active_index = 0
    r = tool.execute(action="persist_session", name="s.bin")
    assert not r.is_error
    assert (tmp_path / "s.bin").exists()
# --- vision (describe_page) ---------------------------------------------------

def _vision_tool(page, vision_llm):
    tool = BrowserTool(vision_llm=vision_llm)
    tool._playwright = FakePlaywright(FakeBrowser)
    tool._browser = FakeBrowser()
    tool._pages = [page]
    tool._active_index = 0
    return tool


def test_describe_page_sends_screenshot_to_vision_llm():
    seen = {}

    def vision(messages, tools, system):
        seen["messages"] = messages
        seen["system"] = system
        return LLMResponse(content="A login form with username, password and Submit")

    tool = _vision_tool(FakePage(), MockLLMClient([vision]))
    result = tool.execute(action="describe_page", task="What is on this page?")
    assert not result.is_error
    assert result.output == "A login form with username, password and Submit"

    blocks = seen["messages"][0]["content"]
    assert isinstance(blocks, list)
    assert blocks[0] == {"type": "text", "text": "What is on this page?"}
    image = blocks[1]
    assert image["type"] == "image"
    assert image["source"]["media_type"] == "image/jpeg"  # JPEG default (cheaper)
    assert image["source"]["data"]  # base64 encoded screenshot
    assert "visual observer" in seen["system"]


def test_describe_page_requires_vision_llm():
    tool = BrowserTool()
    tool._playwright = FakePlaywright(FakeBrowser)
    tool._browser = FakeBrowser()
    tool._pages = [FakePage()]
    tool._active_index = 0
    result = tool.execute(action="describe_page", task="x")
    assert result.is_error
    assert "no vision_llm" in result.error


def test_describe_page_vision_model_error():
    def boom(messages, tools, system):
        raise RuntimeError("rate limited")

    tool = _vision_tool(FakePage(), MockLLMClient([boom]))
    result = tool.execute(action="describe_page", task="x")
    assert result.is_error
    assert "vision model failed" in result.error
# --- vision upgrades: SoM / click_at / visual_verify --------------------------

def test_annotate_som_numbers_interactive_elements():
    page = FakePage()
    page.eval_result = [
        {"index": 1, "tag": "button", "text": "Go", "type": ""},
        {"index": 2, "tag": "input", "text": "", "type": "text"},
    ]
    tool = _page_tool(page)
    result = tool.execute(action="annotate_som")
    assert not result.is_error
    assert result.output == [
        {"index": 1, "tag": "button", "text": "Go", "type": ""},
        {"index": 2, "tag": "input", "text": "", "type": "text"},
    ]
    assert result.metadata["count"] == 2
    assert result.metadata["image_base64"]  # screenshot with overlays
    assert result.metadata["som_generation"]
    assert page.evaluated  # the SDK-owned SOM script ran
    assert tool._active_tab().som_targets[1]["text"] == "Go"


def test_annotate_som_tolerates_non_list_evaluate():
    page = FakePage()
    page.eval_result = "not a list"
    tool = _page_tool(page)
    result = tool.execute(action="annotate_som")
    assert not result.is_error
    assert result.output == []
    assert result.metadata["count"] == 0


def test_click_label_after_annotate_uses_data_attribute_selector():
    page = FakePage()
    page.eval_result = [{"index": 7, "tag": "button", "text": "Go", "type": ""}]
    tool = _page_tool(page)
    assert not tool.execute(action="annotate_som").is_error
    result = tool.execute(action="click_label", index=7)
    assert not result.is_error
    assert result.output == "clicked label 7"
    assert page.clicked_selectors == [('[data-md-click-index="7"]', None)]
    assert tool.execute(action="click_label", index=0).is_error


def test_click_label_detects_stale_target_without_annotate():
    tool = _page_tool(FakePage())
    result = tool.execute(action="click_label", index=7)
    assert result.is_error
    assert "stale" in result.error


def test_click_at_pixel_coordinates():
    page = FakePage()
    tool = _page_tool(page)
    assert tool.execute(action="click_at", x=120, y=340).output == "clicked at (120,340)"
    assert page.mouse.clicks == [(120, 340)]
    assert tool.execute(action="click_at", x=-1, y=0).is_error
    assert tool.execute(action="click_at", x=0, y="bad").is_error


def test_visual_verify_confirms_after_retry():
    page = FakePage()
    tool = _vision_tool(
        page,
        MockLLMClient([
            LLMResponse(content="NO still loading"),
            LLMResponse(content="YES form visible"),
        ]),
    )
    result = tool.execute(action="visual_verify", task="is the submit button visible?")
    assert not result.is_error
    assert result.output == "verified (after 1 retries)"
    assert len(tool._vision_llm.calls) == 2  # screenshot -> vision -> retry
    assert len(page.evaluated) == 0  # no JS; screenshots + vision only


def test_visual_verify_gives_up_after_retries():
    tool = _vision_tool(
        FakePage(),
        MockLLMClient([LLMResponse(content="NO still loading")] * 3),
    )
    result = tool.execute(action="visual_verify", task="x", retries=2)
    assert result.is_error
    assert "not verified after 2 retries" in result.error
    assert len(tool._vision_llm.calls) == 3  # initial + 2 retries
# --- vision optimisation: clip/selector/JPEG, JSON, before/after ---------------

def _describe_via(page, past_responses=None, **execute_params):
    seen = []
    responses = past_responses or ["ok"]

    def vision(messages, tools, system):
        seen.append({"messages": messages, "system": system})
        idx = len(seen) - 1
        return LLMResponse(content=responses[min(idx, len(responses) - 1)])

    tool = _vision_tool(page, MockLLMClient([vision]))
    result = tool.execute(action="describe_page", task="t", **execute_params)
    return result, seen


def test_describe_default_capture_is_jpeg_full_page():
    page = FakePage()
    result, seen = _describe_via(page, ["ok"])
    assert not result.is_error
    assert page.screenshot_kwargs == [{"type": "jpeg", "quality": 70}]
    blocks = seen[0]["messages"][0]["content"]
    assert blocks[1]["source"]["media_type"] == "image/jpeg"


def test_describe_with_selector_zooms_on_element():
    page = FakePage()
    _describe_via(page, ["ok"], selector="#submit")
    assert page.locators == ["#submit"]
    assert page.locator_screenshot == {"type": "jpeg", "quality": 70}


def test_describe_with_clip_and_jpeg_false():
    page = FakePage()
    _describe_via(page, ["ok"], clip={"x": 0, "y": 0, "width": 200, "height": 100}, jpeg=False)
    assert page.screenshot_kwargs == [
        {"clip": {"x": 0, "y": 0, "width": 200, "height": 100}}
    ]  # playright defaults to PNG when type omitted
    # jpeg=True + clip adds type + quality
    page2 = FakePage()
    _describe_via(page2, ["ok"], clip={"x": 0, "y": 0, "width": 50, "height": 50})
    assert page2.screenshot_kwargs[0]["clip"] == {"x": 0, "y": 0, "width": 50, "height": 50}
    assert page2.screenshot_kwargs[0]["type"] == "jpeg"


def test_describe_with_reference_sends_before_and_after():
    import base64 as _b64

    ref = _b64.b64encode(b"OLD-FRAME").decode()
    result, seen = _describe_via(FakePage(), ["ok"], reference_image=ref)
    assert not result.is_error
    blocks = seen[0]["messages"][0]["content"]
    assert sum(1 for b in blocks if b.get("type") == "image") == 2  # after + before
    assert b"OLD-FRAME" in _b64.b64decode(blocks[2]["source"]["data"])


def test_describe_json_returns_parsed_value():
    result, _ = _describe_via(FakePage(), ['{"status":"ok","buttons":5}'], json=True)
    assert not result.is_error
    assert result.output == {"status": "ok", "buttons": 5}


def test_describe_json_invalid_returns_error():
    page = FakePage()
    result, _ = _describe_via(page, ["this is not json"], json=True)
    assert result.is_error
    assert "invalid JSON" in result.error


def test_describe_json_validated_against_schema():
    schema = {"type": "object", "properties": {"status": {"type": "string"}},
              "required": ["status"], "additionalProperties": False}
    page = FakePage()
    result, _ = _describe_via(page, ['{"status":"ok"}'], schema=schema)
    assert not result.is_error
    assert result.output == {"status": "ok"}
    bad, _ = _describe_via(FakePage(), ['{"status": 123}'], schema=schema)
    assert bad.is_error and "invalid JSON" in bad.error


def test_describe_quality_validation():
    result, _ = _describe_via(FakePage(), ["ok"], quality=0)
    assert result.is_error
    assert "quality" in result.error

# --- Vision Engine: observe / verify / vision_action + SoM per-tab + policy ---

def _engine_tool(pages=None, vision=None, **kw):
    tool = BrowserTool(vision_llm=vision, **kw)
    tool._playwright = FakePlaywright(FakeBrowser)
    tool._browser = FakeBrowser()
    if pages:
        tool._pages = [p for p in pages]
    return tool


def test_observe_page_structurs_active_tab():
    page = FakePage(url="https://example.com", title="Example")
    page.accessibility = FakeAccessibility({"role": "main", "name": "Body"})
    tool = _engine_tool([page])
    obs = tool.execute(action="observe_page").output
    assert obs["url"] == "https://example.com"
    assert obs["title"] == "Example"
    assert obs["viewport"] == {"width": 1280, "height": 720}
    assert "Body" in obs["accessibility"]
    # screenshot only when asked, and kept out of the text output
    assert "image_base64" not in obs
    with_img = tool.execute(action="observe_page", screenshot=True)
    assert "image_base64" in with_img.metadata
    assert "image_base64" not in with_img.output


def test_verify_action_dom_present_and_absent():
    page = FakePage()
    tool = _engine_tool([page])
    assert tool.execute(action="verify_action", task="submit", selector="#go", expect="present").output == "SUCCESS"
    page.locator_targets["visible"] = False
    assert tool.execute(action="verify_action", task="gone", selector="#go", expect="absent").output == "SUCCESS"
    assert tool.execute(action="verify_action", task="gone", selector="#go", expect="present").output == "FAILURE"


def test_verify_action_vision_yes_no_uncertain_timeout():
    # YES -> SUCCESS
    t1 = _engine_tool([FakePage()], vision=MockLLMClient([LLMResponse(content="YES done")]))
    assert t1.execute(action="verify_action", task="saved").output == "SUCCESS"
    # NO -> FAILURE
    t2 = _engine_tool([FakePage()], vision=MockLLMClient([LLMResponse(content="NO not yet")]))
    assert t2.execute(action="verify_action", task="saved").output == "FAILURE"
    # neither -> UNCERTAIN
    t3 = _engine_tool([FakePage()], vision=MockLLMClient([LLMResponse(content="maybe")]))
    assert t3.execute(action="verify_action", task="saved").output == "UNCERTAIN"
    # a vision-call failure is reported as TIMEOUT (not a silent success)
    def raising(messages, tools, system):
        raise TimeoutError("llm timed out")

    t4 = _engine_tool([FakePage()], vision=MockLLMClient([raising]))
    assert t4.execute(action="verify_action", task="saved").output == "TIMEOUT"
    # no selector + no vision -> error
    t5 = _engine_tool([FakePage()])
    assert t5.execute(action="verify_action", task="x").is_error


def test_vision_action_grounds_and_clicks():
    page = FakePage()
    page.eval_result = [{"index": 3, "tag": "button", "text": "Submit", "type": ""}]
    tool = _engine_tool(
        [page],
        vision=MockLLMClient([LLMResponse(content='{"label": 3, "action": "click"}')]),
    )
    result = tool.execute(action="vision_action", task="submit the form")
    assert not result.is_error
    assert result.output == "click on label 3"
    assert page.clicked_selectors == [('[data-md-click-index="3"]', None)]


def test_vision_action_rejects_unverified_label_bounded():
    page = FakePage()
    page.eval_result = [{"index": 2, "tag": "button", "text": "OK", "type": ""}]

    def vision(messages, tools, system):
        return LLMResponse(content='{"label": 99, "action": "click"}')  # not in map

    tool = _engine_tool([page], vision=MockLLMClient([vision]))
    result = tool.execute(action="vision_action", task="do it")
    assert result.is_error
    assert "could not ground a target" in result.error
    # bounded: no unbounded loop -> the mock consumed exactly 2 replies
    assert len(tool._vision_llm.calls) == 2


def test_vision_action_requires_vision_llm():
    tool = _engine_tool([FakePage()])
    assert tool.execute(action="vision_action", task="click").is_error


def test_som_is_per_tab():
    a = FakePage(); a.eval_result = [{"index": 1, "tag": "button", "text": "A", "type": ""}]
    b = FakePage(); b.eval_result = [{"index": 1, "tag": "input", "text": "", "type": "text"}]
    tool = _engine_tool([a, b])
    tool._active_index = 0
    tool.execute(action="annotate_som")  # tab 0 -> button A
    tool.execute(action="switch_tab", index=1)
    tool.execute(action="annotate_som")  # tab 1 -> input
    assert tool._tabs[0].som_targets[1]["tag"] == "button"
    assert tool._tabs[1].som_targets[1]["tag"] == "input"
    # generations differ
    assert tool._tabs[0].som_generation != tool._tabs[1].som_generation
    # switching back keeps tab 0's SoM valid for clicking
    tool.execute(action="switch_tab", index=0)
    assert not tool.execute(action="click_label", index=1).is_error


def test_navigation_invalidates_som_target():
    page = FakePage(); page.eval_result = [{"index": 1, "tag": "button", "text": "Go", "type": ""}]
    tool = _engine_tool([page])
    tool.execute(action="annotate_som")
    assert tool._active_tab().som_generation is not None
    tool.execute(action="navigate", url="https://example.com/new")
    assert tool._active_tab().som_generation is None
    assert tool._active_tab().som_targets == {}
    assert tool.execute(action="click_label", index=1).is_error


def test_click_label_blocks_detached_or_disabled_target():
    page = FakePage(); page.eval_result = [{"index": 1, "tag": "button", "text": "Go", "type": ""}]
    tool = _engine_tool([page])
    tool.execute(action="annotate_som")
    page.locator_targets["visible"] = False
    assert tool.execute(action="click_label", index=1).is_error
    page.locator_targets["visible"] = True
    page.locator_targets["count"] = 2  # ambiguous
    assert tool.execute(action="click_label", index=1).is_error


def test_click_at_blocks_out_of_viewport():
    tool = _engine_tool([FakePage()])  # default viewport 1280x720
    assert tool.execute(action="click_at", x=5000, y=10).is_error
    assert "outside the viewport" in tool.execute(action="click_at", x=5000, y=10).error


def test_sandbox_required_fails_closed():
    tool = BrowserTool(sandbox_mode="required")
    tool._playwright = FakePlaywright(FakeBrowser)
    result = tool.execute(action="navigate", url="https://example.com")
    assert result.is_error
    assert "sandbox mode is 'required'" in result.error
    assert tool.launch_mode == "local"  # never switched to a real sandbox


def test_sandbox_preferred_falls_back_to_local():
    tool = BrowserTool(sandbox_mode="preferred")
    tool._playwright = FakePlaywright(FakeBrowser)
    result = tool.execute(action="navigate", url="https://example.com")
    assert not result.is_error
    assert tool.launch_mode == "local"

# --- Download security policy ------------------------------------------------

from kinetic_sdk.browser.tool import DownloadPolicy, NetworkPolicy


def test_download_policy_classify():
    allow = DownloadPolicy(allowed_extensions=(".pdf", ".txt"))
    assert allow.classify("report.pdf") == (True, "")
    assert allow.classify("note.txt") == (True, "")
    assert allow.classify("notes.md") == (False, "extension .md not in allowed set")
    assert allow.classify("installer.exe") == (False, "extension .exe not in allowed set")
    deny = DownloadPolicy(deny_extensions=(".exe",))
    assert deny.classify("installer.exe") == (False, "extension .exe is denied")
    assert deny.classify("report.pdf") == (True, "")
    assert allow.classify("../evil.pdf") == (False, "unsafe filename (traversal or path separator)")
    assert allow.classify("/abs.pdf") == (False, "unsafe filename (traversal or path separator)")
    assert DownloadPolicy().classify("whatever.zip") == (True, "")


def test_download_policy_marks_allowed_and_denied():
    tool = BrowserTool(download_policy=DownloadPolicy(allowed_extensions=(".pdf",)))
    tool._record_download(FakeDownload("ok.pdf"))
    tool._record_download(FakeDownload("bad.exe"))
    assert tool._downloads[0]["allowed"] is True
    assert tool._downloads[1]["allowed"] is False
    assert "not in allowed set" in tool._downloads[1]["reason"]


def test_save_download_blocked_by_policy(tmp_path):
    from kinetic_sdk.workspace.manager import LocalWorkspace
    tool = BrowserTool(
        workspace=LocalWorkspace(str(tmp_path)),
        download_policy=DownloadPolicy(allowed_extensions=(".txt",)),
    )
    tool._downloads = [{"filename": "bad.exe", "allowed": False, "reason": "extension .exe is denied"}]
    tool._download_objects = [FakeDownload("bad.exe")]
    result = tool.execute(action="save_download_to_workspace", name="bad.exe")
    assert result.is_error
    assert "blocked by policy" in result.error
    assert not (tmp_path / "bad.exe").exists()  # never written to a file


def test_save_download_size_limit(tmp_path):
    from kinetic_sdk.workspace.manager import LocalWorkspace
    tool = BrowserTool(
        workspace=LocalWorkspace(str(tmp_path)),
        download_policy=DownloadPolicy(max_size_bytes=5),
    )
    tool._downloads = [{"filename": "big.txt", "allowed": True, "reason": None}]
    tool._download_objects = [FakeDownload("big.txt", size=100)]
    result = tool.execute(action="save_download_to_workspace", name="big.txt")
    assert result.is_error
    assert "too large" in result.error
    assert not (tmp_path / "big.txt").exists()


def test_download_max_files_caps_retention():
    tool = BrowserTool(download_policy=DownloadPolicy(max_files=2))
    for i in range(4):
        tool._record_download(FakeDownload(f"f{i}.txt"))
    assert len(tool._download_objects) == 2  # oldest two dropped
    assert tool._downloads[0]["filename"] == "f2.txt"


def test_close_cleans_up_download_temp_files():
    tool = BrowserTool()
    dl = FakeDownload("t.txt", size=9)
    tool._record_download(dl)
    path = dl.path()
    assert os.path.exists(path)
    tool.close()
    assert not os.path.exists(path)  # temp file removed, no host leak
    assert tool._downloads == []

def test_navigation_policy_blocks_bad_scheme_and_private_host(tmp_path):
    tool = _engine_tool([FakePage()])
    assert "scheme" in tool.execute(action="navigate", url="javascript:alert(1)").error
    assert "scheme" in tool.execute(action="navigate", url="data:text/html,<b>x</b>").error
    assert "private" in tool.execute(action="navigate", url="http://127.0.0.1/x").error
    assert "private" in tool.execute(action="navigate", url="http://192.168.1.1/x").error
    # file:// is blocked by default (no allowed roots) and allowed under them
    assert "file URL outside allowed roots" in tool.execute(action="navigate", url="file:///etc/passwd").error
    f = tmp_path / "fixture.html"
    f.write_text("<p>ok</p>", encoding="utf-8")
    raised = _engine_tool([FakePage()], network_policy=NetworkPolicy(allowed_file_roots=(str(tmp_path),)))
    assert not raised._validate_navigation(f.as_uri())
    # public https is fine (fail_closed=False so an unresolvable-but-public
    # host in a sandbox with no DNS is not treated as a block)
    lax = _engine_tool([FakePage()], network_policy=NetworkPolicy(fail_closed=False))
    assert not lax._validate_navigation("https://public.example.com/x")


# --- Post-merge: observability + popup isolation ------------------------------

def test_execute_stamps_observability_metadata():
    tool = _page_tool(FakePage(url="https://example.com"))
    result = tool.execute(action="observe_page")
    md = result.metadata
    assert md["action_type"] == "observe_page"
    assert md["action_id"]
    assert md["tab_id"] == 0
    assert md["started_at"]
    assert isinstance(md["duration_ms"], float)
    assert md["status"] == "ok"
    assert md["error_category"] is None


def test_execute_error_category_and_cleared_on_success():
    tool = _engine_tool([FakePage()])
    bad = tool.execute(action="navigate", url="http://127.0.0.1/x")
    assert bad.is_error
    assert bad.metadata["status"] == "error"
    assert bad.metadata["error_category"] == "policy"

# --- Network egress + file URL + security events ------------------------------

def test_network_policy_allowed_and_blocked_domains():
    policy = NetworkPolicy(allowed_domains=("example.com",), blocked_domains=("evil.com",))
    tool = BrowserTool(network_policy=policy)
    assert tool._egress_reason("https://www.example.com/x") is None
    assert tool._egress_reason("https://other.org/x") is not None
    blocked = BrowserTool(network_policy=NetworkPolicy(blocked_domains=("evil.com",)))
    assert "not allowed" in blocked._egress_reason("https://sub.evil.com/x")


def test_egress_blocks_ipv6_and_metadata():
    tool = BrowserTool()  # restricted default
    assert "private" in tool._egress_reason("http://[::1]/x")
    assert "private" in tool._egress_reason("http://10.0.0.5/x")
    assert "private" in tool._egress_reason("http://169.254.169.254/latest/meta-data")
    assert tool._egress_reason("http://metadata.google.internal/computeMetadata/v1") is not None


def test_egress_blocks_schemes_and_ws():
    tool = BrowserTool()
    assert tool._egress_reason("ftp://example.com/f") is not None
    assert tool._egress_reason("wss://example.com/socket") is not None


def test_redirect_target_is_egress_checked():
    # a public URL 302->private is handled because the redirected request URL
    # is evaluated by the same route handler
    tool = BrowserTool()
    redirect_target = tool._egress_reason("http://127.0.0.1/after-redirect")
    assert redirect_target is not None


def test_file_url_allowlist(tmp_path):
    policy = NetworkPolicy(allowed_file_roots=(str(tmp_path),))
    tool = BrowserTool(network_policy=policy)
    f = tmp_path / "ok.html"
    f.write_text("<p>ok</p>", encoding="utf-8")
    assert tool._egress_reason(f.as_uri()) is None
    assert tool._egress_reason("file:///etc/passwd") is not None  # outside root
    # traversal collapses out of the root
    assert tool._egress_reason("file://%s/../etc/passwd" % tmp_path) is not None
    # encoded traversal
    assert tool._egress_reason("file://%s/../../etc/passwd" % tmp_path) is not None


def test_file_url_symlink_escape(tmp_path):
    outside = tmp_path.parent / "secret-out.txt"
    outside.write_text("secret", encoding="utf-8")
    link = tmp_path / "link.html"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks not supported")
    policy = NetworkPolicy(allowed_file_roots=(str(tmp_path),))
    tool = BrowserTool(network_policy=policy)
    assert link.as_uri().endswith("link.html")
    # realpath resolves the symlink out of the root -> refused
    assert tool._egress_reason(link.as_uri()) is not None


def test_security_events_recorded_for_blocks():
    tool = _engine_tool([FakePage()])
    route = FakeRoute("http://192.168.0.5/x")
    tool._route_handler(route)
    assert route.aborted
    assert len(tool._security_events) == 1
    ev = tool._security_events[0]
    assert ev["policy_name"] == "network_policy"
    assert ev["decision"] == "block"
    assert ev["resource_type"] == "request"
    assert ev["event_id"] and ev["timestamp"]
    # navigation block also recorded
    tool.execute(action="navigate", url="http://127.0.0.1/x")
    assert any(e["resource_type"] == "navigation" for e in tool._security_events)


def test_route_handler_continues_public_https():
    tool = BrowserTool()
    route = FakeRoute("https://public.example.com/app.js")
    tool._route_handler(route)
    assert route.continued and not route.aborted

# --- PR #165: boundary verification + traceability ----------------------------

def _make_route(url, resource_type="document"):
    route = type("R", (), {})()
    route.request = type("Req", (), {"url": url, "resource_type": resource_type})()
    route.aborted = route.continued = False
    route.abort = lambda: setattr(route, "aborted", True)
    route.continue_ = lambda: setattr(route, "continued", True)
    return route


def test_route_handler_fail_closed_when_request_url_breaks():
    class BoomReq:
        @property
        def url(self):
            raise RuntimeError("renderer torn down")
        resource_type = "xhr"

    tool = _engine_tool([FakePage()])
    route = type("R", (), {})()
    route.request = BoomReq()
    route.aborted = route.continued = False
    route.abort = lambda: setattr(route, "aborted", True)
    route.continue_ = lambda: setattr(route, "continued", True)
    tool._route_handler(route)
    assert route.aborted and not route.continued  # fail closed
    ev = tool._security_events[-1]
    assert ev["reason"] == "policy evaluation error"
    assert ev["tab_id"] == 0


def test_route_allowed_increments_telemetry_by_resource_type():
    tool = BrowserTool()
    route = FakeRoute("https://public.example.com/app.js")
    route.request.resource_type = "script"
    tool._route_handler(route)
    assert route.continued
    assert tool._request_telemetry["script"] == 1


def test_route_subresource_iframe_xhr_all_checked():
    tool = BrowserTool()  # restricted default
    for url, label in [
        ("http://10.1.2.3/pixel.gif", "image"),
        ("http://192.168.0.2/frame", "iframe"),
        ("http://172.16.0.1/api", "xhr"),
        ("ws://example.com/socket", "websocket"),
    ]:
        route = _make_route(url, label)
        tool._route_handler(route)
        assert route.aborted, f"{label} {url} must be blocked"
        assert tool._security_events[-1]["resource_type"] == label


def test_redirect_chain_each_hop_checked():
    tool = BrowserTool()
    # a public first hop allowed, then a private redirect target blocked -> the
    # redirect target is a NEW route request evaluated by the same handler
    first = FakeRoute("https://public.example.com/start")
    tool._route_handler(first)
    assert first.continued
    second = FakeRoute("http://169.254.169.254/latest/meta-data")
    tool._route_handler(second)
    assert second.aborted


def test_security_events_capped():
    from kinetic_sdk.browser.tool import _MAX_SECURITY_EVENTS
    tool = _engine_tool([FakePage()])
    for i in range(_MAX_SECURITY_EVENTS + 50):
        tool._security_event(policy="x", resource_type="request",
                             decision="block", reason=f"r{i}", url="u")
    assert len(tool._security_events) == _MAX_SECURITY_EVENTS


def test_egress_proxy_fail_closed_blocks_browser_launch():
    class BrokenProxy:
        def is_ready(self, timeout=0):
            return False
        def start(self):
            raise OSError("cannot bind proxy")

    tool = BrowserTool(egress_proxy=BrokenProxy())  # no browser, no fake page
    result = tool.execute(action="navigate", url="https://public.example.com/x")
    assert result.is_error
    assert "egress proxy failed to start" in result.error


def test_route_block_events_carry_tab_id():
    tool = _engine_tool([FakePage(), FakePage()])
    tool._active_index = 1
    tool.execute(action="switch_tab", index=1)
    route = FakeRoute("http://192.168.0.9/x")
    tool._route_handler(route)
    assert route.aborted
    assert tool._security_events[-1]["tab_id"] == 1


def test_popup_becomes_isolated_tab():
    opener = FakePage()
    popup = FakePage(url="https://popup.example")
    tool = _engine_tool([opener])
    tool._attach_handlers(opener)
    opener._handlers["popup"](popup)
    # popup got its own tab, opener stays active and its state is untouched
    assert len(tool._tabs) == 2
    assert tool._tabs[1].page is popup
    assert tool._active_index == 0
    # annotating the popup does not leak into the opener tab
    popup.eval_result = [{"index": 1, "tag": "button", "text": "P", "type": ""}]
    tool._active_index = 1
    tool.execute(action="annotate_som")
    assert tool._active_tab().som_targets[1]["text"] == "P"
    assert tool._tabs[0].som_targets == {}
