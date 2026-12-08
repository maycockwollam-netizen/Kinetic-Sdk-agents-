"""A stateful, optional Playwright browser tool for agent workflows."""

from __future__ import annotations

import base64
import enum
import fnmatch
import ipaddress
import json
import os
import re
import socket
import time
import uuid
import weakref
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse
from urllib.request import url2pathname

from kinetic_sdk.browser.egress import ControlledEgressProxy, EgressProxyEvent
from kinetic_sdk.conversation.state import ConversationState
from kinetic_sdk.llm.client import LLMClient, Message
from kinetic_sdk.secret.value import SecretValue
from kinetic_sdk.tool.base import Tool, ToolResult
from kinetic_sdk.tool.validation import validate_value
from kinetic_sdk.workspace.base import WorkspaceBase, WorkspaceError


class SandboxMode(enum.Enum):
    """How strictly a sandbox (Docker CDP) launch is required.

    * ``LOCAL`` — run headless Chromium on the agent host (no sandbox).
    * ``PREFERRED`` — try the Docker CDP sandbox, fall back to local if it
      cannot start (the historical behaviour).
    * ``REQUIRED`` — *fail closed*: if the Docker CDP sandbox is unavailable,
      refuse to launch rather than silently running an unsandboxed local
      browser on the host.
    """

    LOCAL = "local"
    PREFERRED = "preferred"
    REQUIRED = "required"


@dataclass
class DownloadPolicy:
    """Take-it-or-leave-it rules for browser downloads.

    Downloads are **never** written to the host: they exist only as Playwright
    temp objects and can be copied into the workspace via
    ``save_download_to_workspace`` (which enforces ``workspace.resolve``
    containment). This policy filters which downloads are accepted and what
    size may be saved. Downloaded files are never executed.
    """

    #: If set, only these (lower-cased, dot-leading) extensions are allowed.
    allowed_extensions: tuple[str, ...] | None = None
    deny_extensions: tuple[str, ...] = ()
    #: Max bytes that may be written into the workspace; None = unlimited.
    max_size_bytes: int | None = None
    #: Cap on tracked download objects (protects memory / temp files).
    max_files: int = 20

    def classify(self, filename: str) -> tuple[bool, str]:
        """Return ``(allowed, reason)`` for a suggested download name."""
        base = os.path.basename(filename)
        if base != filename or ".." in filename or filename.startswith(("/", "\\")):
            return False, "unsafe filename (traversal or path separator)"
        ext = os.path.splitext(base)[1].lower()
        if self.allowed_extensions is not None and ext not in self.allowed_extensions:
            return False, f"extension {ext or '(none)'} not in allowed set"
        if ext in self.deny_extensions:
            return False, f"extension {ext} is denied"
        return True, ""


@dataclass
class NetworkPolicy:
    """Unified network-egress policy for every request the browser makes.

    Enforced at the network boundary via Playwright route interception (each
    subresource, XHR/fetch, popup, iframe and redirect is evaluated) and at
    top-level ``navigate``. Defaults are security-conscious for an
    autonomous agent: only ``http``/``https`` (file handled separately via
    ``allowed_file_roots``), and private/loopback/link-local/reserved hosts
    and cloud-metadata endpoints are refused.
    """

    #: If set, only these exact (case-insensitive) registrable hostnames are
    #: reachable; subdomain/exact matches only (no suffix fuzzing).
    allowed_domains: tuple[str, ...] | None = None
    #: Hosts that are always refused (exact + subdomain).
    blocked_domains: tuple[str, ...] = ()
    allow_schemes: tuple[str, ...] = ("http", "https")
    #: Refuse loopback/private/link-local/reserved addresses.
    block_private: bool = True
    #: Refuse direct ``file://`` unless the path is under an allowed root.
    allowed_file_roots: tuple[str, ...] = ()
    #: Fail closed when we cannot decide (e.g. size unverifiable).
    fail_closed: bool = True

    def __post_init__(self) -> None:
        self._root_paths = tuple(
            os.path.realpath(os.path.expanduser(r)) for r in self.allowed_file_roots
        )

    def host_allowed(self, hostname: str) -> bool:
        lowered = hostname.lower().rstrip(".")
        if self.allowed_domains is not None:
            ok = any(lowered == d or lowered.endswith("." + d) for d in self.allowed_domains)
            if not ok:
                return False
        return not any(
            lowered == d or lowered.endswith("." + d) for d in self.blocked_domains
        )

    def file_path_allowed(self, absolute_path: str) -> bool:
        if not self._root_paths:
            return False
        real = os.path.realpath(absolute_path)
        return any(real == root or real.startswith(root + os.sep) for root in self._root_paths)


@dataclass
class _Tab:
    """Per-tab state: the live page plus observation/SoM metadata.

    Kept separate per tab so switching tabs never leaks another tab's SoM
    targets, URL, or last-observed state (e.g. a stale ``data-md-click-index``
    left on the DOM of a navigated-away page).
    """

    page: Any
    url: str = ""
    title: str = ""
    #: SoM generation id; bumped on annotate and invalidated on navigation.
    som_generation: str | None = None
    som_targets: dict[int, dict[str, Any]] = field(default_factory=dict)


# CDP port used when launching the browser inside a ``DockerWorkspace``.
_CDP_PORT = 9222

#: Denylist for ``evaluate`` — the tool refuses JS that reaches for cookies,
#: local/session storage, or the network (fetch/XHR/WebSocket/eval). Page
#: content is untrusted, so blocking these is fail-closed by design; it is a
#: coarse guard, not a sandbox.
_FORBIDDEN_JS = re.compile(
    r"\b(document\.)?cookie\b|\blocalStorage\b|\bsessionStorage\b|"
    r"\bfetch\s*\(|\bXMLHttpRequest\b|\bWebSocket\b|\beval\s*\(|"
    r"\bnew\s+Function\b|\bdocument\.write\b",
    re.IGNORECASE,
)

#: Broad route predicate used so ``network_block`` can decide per request.
_ANY_URL = re.compile(".*")

#: Cap on the stringified ``evaluate`` result before truncation kicks in.
_MAX_EVALUATE_CHARS = 100_000

#: Default cap on a ``snapshot`` action's ``body_text``.
_DEFAULT_SNAPSHOT_CHARS = 8_000

#: Default cap on the serialised accessibility tree (bigger than ``snapshot``
#: because the tree is the semantic view agents actually act on).
_DEFAULT_AXTREE_CHARS = 30_000

#: System prompt used when ``describe_page`` asks the vision model to read a
#: screenshot. Kept short; the caller's ``task`` carries the actual question.
_VISION_SYSTEM = (
    "You are a visual observer for a browser agent. Describe the page layout "
    "and UI elements precisely and concisely from the provided screenshot, "
    "focusing on what the agent needs to act on. State uncertainty, don't invent."
)

#: JSON Schema the vision model's ``vision_action`` grounding must satisfy.
_VISION_ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "integer", "minimum": 1},
        "action": {"type": "string"},
    },
    "required": ["label", "action"],
    "additionalProperties": False,
}

#: System prompt for ``visual_verify``: a strict yes/no binary check.
_VISION_VERIFY_SYSTEM = (
    "You verify UI state from a screenshot. Answer with exactly one word, "
    "YES or NO, then a one-line note. YES only when the screenshot clearly "
    "shows what was asked; otherwise NO."
)

#: Cap on annotated elements so a big page cannot flood the model/context.
_SOM_MAX_TARGETS = 300

#: Default JPEG quality for vision screenshots (PNG is large; JPEG cuts tokens).
_DEFAULT_JPEG_QUALITY = 70

#: Cap on retained security events (drop-oldest) so the log never grows unbounded.
_MAX_SECURITY_EVENTS = 2000

#: Self-signed script used by ``annotate_som``: numbers interactive elements
#: with an overlay label and tags each element with ``data-md-click-index`` so
#: ``click_label`` can hit it exactly. Written by the SDK (not user JS).
_SOM_SCRIPT = """
(function () {
  var olds = document.querySelectorAll('.md-som-label, [data-md-click-index]');
  for (var i = 0; i < olds.length; i++) {
    olds[i].parentNode.removeChild(olds[i]);
  }
  var els = Array.from(document.querySelectorAll(
    'a[href], button, input:not([type=hidden]), select, textarea, ' +
    '[role=button], [role=link], [role=tab], [contenteditable=true]'
  ));
  var out = [];
  var seen = new Set();
  var index = 0;
  for (var i = 0; i < els.length; i++) {
    var el = els[i];
    if (seen.has(el)) continue;
    seen.add(el);
    var style = window.getComputedStyle(el);
    var rect = el.getBoundingClientRect();
    if (style.visibility === 'hidden' || style.display === 'none') continue;
    if (rect.width < 4 || rect.height < 4) continue;
    if (rect.bottom < 0 || rect.top > window.innerHeight) continue;
    if (index >= %d) break;
    index += 1;
    el.setAttribute('data-md-click-index', String(index));
    var label = document.createElement('div');
    label.className = 'md-som-label';
    label.textContent = String(index);
    label.style.cssText =
      'position:fixed;left:' + rect.left + 'px;top:' + (rect.top - 10) + 'px;' +
      'background:#ff5722;color:#fff;font:bold 12px/16px monospace;' +
      'padding:1px 5px;border-radius:8px;z-index:2147483647;pointer-events:none;';
    document.body.appendChild(label);
    out.push({
      index: index,
      tag: (el.tagName || '').toLowerCase(),
      text: (el.innerText || el.value || '').trim().slice(0, 40),
      type: (el.getAttribute('type') || '').toLowerCase()
    });
  }
  return out;
})()
""" % _SOM_MAX_TARGETS

#: Default number of self-healing retries for interactive actions.
_DEFAULT_RETRIES = 3

#: Backoff (ms) between retries, indexed by attempt number.
_RETRY_BACKOFF_MS = (300, 700, 1_200, 2_000, 3_000)


class BrowserTool(Tool):
    """Control headless Playwright pages through a compact action schema.

    Playwright is imported only when the first action is executed, keeping the
    core SDK dependency-free.

    Sandboxing: when constructed with a :class:`DockerWorkspace` in ``exec``
    mode, the tool *attempts* to launch the browser *inside that container* and
    connect to it over CDP, so page navigation happens inside the sandbox
    rather than on the agent host. If the container lacks a browser binary, is
    unreachable from the agent process, or the CDP handshake fails, it falls
    back to launching a local headless Chromium and records the effective mode
    in :attr:`launch_mode`. For a non-Docker workspace (or ``None``) the
    browser always runs locally.

    Multiple tabs are supported. Each tab is a separate Playwright page; the
    active tab is the one that receives ``navigate``/``click``/``type``/etc.
    A crashed or closed page/browser is detected and re-launched automatically
    on the next action.
    """

    name = "browser"
    description = "Navigate and interact with a headless web page using CSS selectors."
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": [
                "navigate", "click", "type", "screenshot", "snapshot",
                "get_console_logs", "get_network_requests", "wait_for_selector",
                "new_tab", "close_tab", "switch_tab", "list_tabs",
                "get_downloads", "scroll", "back", "forward", "reload",
                "get_text", "press", "hover", "select_option", "wait",
                "wait_for_navigation", "save_download_to_workspace",
                "evaluate", "network_block", "get_storage_state", "set_cookies",
                "get_accessibility_tree", "export_har", "persist_session", "load_session",
                "describe_page", "annotate_som", "click_label", "click_at",
                "visual_verify", "observe_page", "vision_action", "verify_action",
            ]},
            "url": {"type": "string"},
            "text": {"type": "string"},
            "task": {"type": "string", "description": "Natural-language question for describe_page / visual_verify to answer from the screenshot."},
            "selector": {"type": "string", "description": "Capture only this element (zoom) instead of the full page."},
            "clip": {"type": "object", "description": "Capture a sub-region: {'x': int, 'y': int, 'width': int, 'height': int}."},
            "jpeg": {"type": "boolean", "description": "Encode the screenshot as JPEG instead of PNG (default true for vision actions, saves tokens)."},
            "quality": {"type": "integer", "minimum": 1, "maximum": 100, "description": "JPEG quality 1-100 (default 70)."},
            "reference_image": {"type": "string", "description": "Base64 of an earlier screenshot to compare against (multi-image before/after)."},
            "json": {"type": "boolean", "description": "Force the vision model to answer with a single JSON value."},
            "schema": {"type": "object", "description": "JSON Schema the parsed answer must satisfy (used with json=true)."},
            "x": {"type": "integer", "minimum": 0, "description": "Pixel x-coordinate for click_at."},
            "y": {"type": "integer", "minimum": 0, "description": "Pixel y-coordinate for click_at."},
            "interaction": {"type": "string",
                            "description": "Forced act for vision_action (click/double_click/hover/fill/type/select/scroll_into_view); defaults to what the vision model chooses."},
            "verify": {"type": "boolean", "description": "Run verification after the action (vision_action)."},
            "expect": {"type": "string", "description": "verify_action DOM check expectation: present (default) or absent."},
            "screenshot": {"type": "boolean", "description": "observe_page: also capture a screenshot (stored in metadata)."},
            "value": {"type": "string", "description": "Option value to select for select_option."},
            "key": {"type": "string", "description": "Keyboard key to press, e.g. Enter, Tab, Escape."},
            "name": {"type": "string", "description": "Download filename (as listed by get_downloads) to save into the workspace."},
            "ms": {"type": "integer", "minimum": 1, "description": "Milliseconds to wait for the wait action."},
            "js": {"type": "string", "description": "JavaScript to run in the page (network/storage/eval access is blocked)."},
            "patterns": {"type": "array", "items": {"type": "string"},
                         "description": "URL glob patterns to abort with network_block; empty list clears blocking."},
            "cookies": {"type": "array", "items": {"type": "object"},
                        "description": "Cookie objects to apply with set_cookies (as returned by get_storage_state)."},
            "direction": {"type": "string", "enum": ["up", "down", "top", "bottom"],
                          "description": "Scroll direction; up/down use the pixels step, top/bottom jump to the page edges."},
            "pixels": {"type": "integer", "minimum": 1,
                       "description": "Scroll step in CSS pixels for up/down (default 500)."},
            "index": {"type": "integer", "minimum": 0},
            "timeout": {"type": "number", "minimum": 0},
            "retries": {"type": "integer", "minimum": 0, "maximum": 10,
                        "description": "Self-healing retries for interactive actions (click/type/hover/select_option), default 3."},
            "max_chars": {"type": "integer", "minimum": 0, "description": "Optional cap on returned text (snapshot body / accessibility tree)."},
        },
        "required": ["action"],
    }

    def __init__(
        self,
        workspace: WorkspaceBase | None = None,
        *,
        encryption_key: SecretValue | str | bytes | None = None,
        vision_llm: LLMClient | None = None,
        sandbox_mode: SandboxMode | str = SandboxMode.PREFERRED,
        download_policy: DownloadPolicy | None = None,
        network_policy: NetworkPolicy | None = None,
        security_mode: str = "restricted",
        egress_proxy: ControlledEgressProxy | None = None,
    ) -> None:
        self.workspace = workspace
        self.download_policy = download_policy or DownloadPolicy()
        if network_policy is None:
            network_policy = self._default_network_policy(security_mode)
        self.network_policy = network_policy
        #: Optional CONNECT egress proxy for connection-level enforcement.
        self._egress_proxy = egress_proxy
        #: Fernet key for ``persist_session`` / ``load_session``. The caller
        #: sources it from a secret registry; the SDK never stores it to disk.
        self._encryption_key = encryption_key
        #: Optional vision-capable ``LLMClient`` used by ``describe_page`` to
        #: read a screenshot. The SDK's client translation already forwards
        #: base64 image blocks to providers, so any multimodal model works.
        self._vision_llm = vision_llm
        self.sandbox_mode = (
            sandbox_mode
            if isinstance(sandbox_mode, SandboxMode)
            else SandboxMode(str(sandbox_mode))
        )
        self._playwright: Any = None
        self._browser: Any = None
        #: Per-tab state; SoM targets live here, not on a shared dict.
        self._tabs: list[_Tab] = []
        self._active_index = 0
        self._console_logs: list[dict[str, str]] = []
        self._network_requests: list[dict[str, Any]] = []
        #: Weak-map of in-flight request object -> start time. Keying by the object
        # (not ``id()``) means aborted requests never leak and a GC-recycled
        # ``id()`` can never be attributed to a different request.
        self._request_started: "weakref.WeakKeyDictionary[Any, float]" = weakref.WeakKeyDictionary()
        self._request_started_wall: "weakref.WeakKeyDictionary[Any, float]" = weakref.WeakKeyDictionary()
        #: Raw per-request data accumulated for the ``export_har`` action.
        self._har_raw: list[dict[str, Any]] = []
        self._downloads: list[dict[str, Any]] = []
        #: Parallel to ``_downloads``: the Playwright download objects, held so
        #: ``save_download_to_workspace`` can stream them into the workspace.
        self._download_objects: list[Any] = []
        #: URL patterns aborted by ``network_block`` (``fnmatch`` globs).
        self._block_patterns: list[str] = []
        #: Structured security events (blocked requests/nav/downloads/...).
        self._security_events: list[dict[str, Any]] = []
        #: Bounded aggregate telemetry for ALLOWED requests by resource_type.
        self._request_telemetry: dict[str, int] = {}
        # "local" | "docker-cdp" — recorded after the first launch.
        self.launch_mode = "local"

    # -- lifecycle -----------------------------------------------------------

    def __enter__(self) -> "BrowserTool":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close all pages/browser and stop Playwright (safe to call twice)."""
        if self._browser is not None:
            try:
                self._browser.close()
            except Exception:
                pass
        if self._playwright is not None:
            try:
                self._playwright.stop()
            except Exception:
                pass
        # Best-effort cleanup of Playwright temp download files (never host writes).
        for download in self._download_objects:
            self._cleanup_download_object(download)
        self._downloads = []
        self._download_objects = []
        self._tabs = []
        self._active_index = 0
        self._browser = self._playwright = None

    # -- browser/page management --------------------------------------------

    def _start_playwright(self) -> Any:
        if self._playwright is not None:
            return self._playwright
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError(
                "BrowserTool requires Playwright. Install it with: "
                "pip install kinetic-agent-sdk[browser]"
            ) from exc
        self._playwright = sync_playwright().start()
        return self._playwright

    def _teardown_browser(self) -> None:
        if self._browser is not None:
            try:
                self._browser.close()
            except Exception:
                pass
        self._browser = None
        self._tabs = []
        self._active_index = 0

    def _proxy_server(self) -> str | None:
        """The Chromium ``proxy`` flag for the egress proxy, or ``None``.

        **Fail closed**: when a proxy is configured it is started/wired and must
        be ready before the browser launches — a missing/broken proxy raises
        rather than falling back to direct networking.
        """
        proxy = self._egress_proxy
        if proxy is None:
            return None
        if not proxy.is_ready(0):
            try:
                proxy.start()
            except Exception as exc:
                raise ValueError(f"egress proxy failed to start: {exc}") from exc
        if not proxy.is_ready(1.0):
            raise ValueError(
                "egress proxy is not ready; refusing to launch a browser without it"
            )
        if not getattr(proxy, "_kinetic_wired", False):
            caller = proxy._on_event
            def _hook(ev: EgressProxyEvent) -> None:
                if caller is not None:
                    caller(ev)
                self._security_event(
                    policy="egress_proxy", resource_type="connection",
                    decision=ev.decision, reason=ev.reason,
                    url=f"{ev.hostname}:{ev.port}" if ev.hostname else "",
                )
            proxy._on_event = _hook
            proxy._kinetic_wired = True  # type: ignore[attr-defined]
        return f"http://{proxy.host}:{proxy.port}"

    def _ensure_browser(self) -> Any:
        """Return a live browser, re-launching it if the current one died.

        Honours :attr:`sandbox_mode`: ``REQUIRED`` fails closed instead of
        silently running an unsandboxed local browser when the Docker CDP
        sandbox cannot start.
        """
        if self._browser is not None:
            try:
                if self._browser.is_connected():
                    return self._browser
            except Exception:
                pass
            self._teardown_browser()
        # Fail-closed before starting any driver/browser: a required egress
        # proxy that cannot start must abort here, not spawn a Playwright
        # driver we would never use (or leak an event loop).
        proxy = self._proxy_server()  # None or raises
        self._start_playwright()
        browser, mode = self._try_launch_via_workspace()
        if browser is None:
            if self.sandbox_mode is SandboxMode.REQUIRED:
                raise ValueError(
                    "sandbox mode is 'required' but the Docker CDP sandbox is "
                    "unavailable; refusing to run an unsandboxed local browser"
                )
            launch_kwargs: dict[str, Any] = {"headless": True}
            if proxy is not None:
                # bypass="" forces Chromium through the proxy for every
                # destination (no implicit loopback/metadata direct-bypass).
                launch_kwargs["proxy"] = {"server": proxy, "bypass": ""}
            browser = self._playwright.chromium.launch(**launch_kwargs)
            mode = "local"
        self._browser = browser
        self.launch_mode = mode
        return self._browser

    def _try_launch_via_workspace(self) -> tuple[Any, str]:
        """Launch the browser inside a ``DockerWorkspace`` (exec mode) via CDP.

        Returns ``(browser, mode)``. On any failure returns
        ``(None, "local")`` so the caller falls back to a local launch.
        """
        ws = self.workspace
        if ws is None:
            return None, "local"
        try:
            from kinetic_sdk.workspace.docker_workspace import DockerWorkspace
        except Exception:
            return None, "local"
        if not isinstance(ws, DockerWorkspace):
            return None, "local"
        container = ws.container_name
        if not container:
            return None, "local"
        launch_cmd = (
            "nohup chromium --headless=new --no-sandbox "
            f"--remote-debugging-port={_CDP_PORT} "
            "--user-data-dir=/tmp/kinetic-browser-cdp "
            ">/dev/null 2>&1 &"
        )
        result = ws.run_command(launch_cmd, timeout=20)
        if result.exit_code != 0:
            return None, "local"
        ip = self._container_ip(container)
        if not ip:
            return None, "local"
        try:
            browser = self._playwright.chromium.connect_over_cdp(
                f"http://{ip}:{_CDP_PORT}"
            )
        except Exception:
            return None, "local"
        return browser, "docker-cdp"

    @staticmethod
    def _container_ip(container: str) -> str:
        """Return the container's IP address, or ``""`` if it cannot be found."""
        import subprocess

        try:
            proc = subprocess.run(
                [
                    "docker", "inspect", "-f",
                    "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}",
                    container,
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
        except Exception:
            return ""
        if proc.returncode != 0:
            return ""
        return proc.stdout.strip()

    def _ensure_active_page(self) -> Any:
        """Return the active page, creating/recovering it as needed."""
        browser = self._ensure_browser()
        if self._tabs:
            page = self._tabs[self._active_index].page
            try:
                if not page.is_closed():
                    return page
            except Exception:
                pass
            # Active page died -> drop it and fall through to create a new one.
            self._tabs.pop(self._active_index)
            if self._active_index >= len(self._tabs):
                self._active_index = max(0, len(self._tabs) - 1)
        page = browser.new_page()
        self._attach_handlers(page)
        self._tabs.append(_Tab(page=page))
        self._active_index = len(self._tabs) - 1
        return page

    def _active_tab(self, page: Any | None = None) -> _Tab:
        """The tab state behind the active page.

        If no tab has been registered yet (e.g. after a recovery relaunch) and
        a page reference is supplied, materialise one so callers never index
        an empty tab list.
        """
        if not self._tabs and page is not None:
            self._tabs.append(_Tab(page=page))
            self._active_index = 0
        return self._tabs[self._active_index]

    @property
    def _pages(self) -> list[Any]:
        """Back-compat view of live page refs (internal code uses ``_tabs``)."""
        return [tab.page for tab in self._tabs]

    @_pages.setter
    def _pages(self, pages: list[Any]) -> None:
        self._tabs = [_Tab(page=page) for page in pages]

    def _attach_handlers(self, page: Any) -> None:
        page.on("console", self._record_console)
        page.on("request", self._record_request_start)
        page.on("response", self._record_response)
        page.on("download", self._record_download)
        page.on("popup", self._on_popup)
        self._attach_routing(page)

    def _on_popup(self, popup: Any) -> None:
        """A page the active page opened (window.open): own tab, own state.

        Each popup gets its own :class:`_Tab` (its own URL/SoM) so it is
        isolated from the opener — never merged into the opener's state.
        """
        self._attach_handlers(popup)
        self._tabs.append(_Tab(page=popup))

    def _attach_routing(self, page: Any) -> None:
        """Wire the egress-policy route handler onto *page*.

        Always attached (not just when ``network_block`` is set) so the
        unified :attr:`network_policy` guards every request the page makes —
        **unless** a CONNECT egress proxy is configured: Playwright's route
        interception cannot deliver responses through an HTTP proxy, and the
        proxy itself enforces the same policy at the connection level (plus
        DNS-rebinding). Top-level ``navigate`` still applies
        :meth:`_validate_navigation` before ``goto``.
        """
        if self._egress_proxy is not None:
            return
        try:
            page.route(_ANY_URL, self._route_handler)
        except Exception:  # page API may be unavailable on odd backends
            pass

    def _route_handler(self, route: Any) -> None:
        reason: str | None = None
        resource_type = "request"
        try:
            req = route.request
            resource_type = getattr(req, "resource_type", None) or "request"
            url = req.url
            reason = self._egress_reason(url)
            if reason is None and self._block_patterns:
                if any(fnmatch.fnmatch(url, pattern) for pattern in self._block_patterns):
                    reason = "blocked by network_block patterns"
        except Exception:
            # Fail closed: an unexpected error in routing/policy evaluation is
            # treated as a block rather than silently continuing the request.
            reason = reason or "policy evaluation error"
            url = ""
        if reason is not None:
            self._security_event(
                policy="network_policy", resource_type=resource_type,
                decision="block", reason=reason, url=url,
                tab_id=self._active_index if self._tabs else None,
            )
            route.abort()
            return
        # Allowed request -> lightweight aggregate telemetry (no per-request
        # record, so the log cannot grow unbounded).
        self._request_telemetry[resource_type] = (
            self._request_telemetry.get(resource_type, 0) + 1
        )
        route.continue_()

    def _security_event(
        self, *, policy: str, resource_type: str, decision: str,
        reason: str, url: str = "", tab_id: int | None = None,
    ) -> None:
        """Record a structured security event (never secrets/paths of bodies),
        dropping the oldest beyond :data:`_MAX_SECURITY_EVENTS`."""
        event: dict[str, Any] = {
            "event_id": str(uuid.uuid4()),
            "policy_name": policy,
            "resource_type": resource_type,
            "decision": decision,
            "reason": reason,
            "url": url,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if tab_id is not None:
            event["tab_id"] = tab_id
        self._security_events.append(event)
        if len(self._security_events) > _MAX_SECURITY_EVENTS:
            self._security_events = self._security_events[-_MAX_SECURITY_EVENTS:]

    def _record_console(self, message: Any) -> None:
        self._console_logs.append({"type": message.type, "text": message.text})

    def _record_request_start(self, request: Any) -> None:
        self._request_started[request] = time.monotonic()
        self._request_started_wall[request] = time.time()

    def _record_response(self, response: Any) -> None:
        request = response.request
        started = self._request_started.pop(request, None)
        if started is None:
            started = time.monotonic()
            started_wall = time.time()
        else:
            started_wall = self._request_started_wall.pop(request, time.time())
        duration = round(time.monotonic() - started, 4)
        self._network_requests.append(
            {"url": request.url, "method": request.method, "status": response.status,
             "duration": duration}
        )
        self._har_raw.append({
            "started_wall": started_wall,
            "duration_ms": round(duration * 1000, 2),
            "method": request.method,
            "url": request.url,
            "request_headers": self._safe_headers(request),
            "post_data": self._safe_post_data(request),
            "status": response.status,
            "response_headers": self._safe_headers(response),
        })

    @staticmethod
    def _safe_headers(entity: Any) -> dict[str, str]:
        try:
            headers = entity.headers()
        except Exception:
            return {}
        return headers if isinstance(headers, dict) else {}

    @staticmethod
    def _safe_post_data(request: Any) -> str | None:
        try:
            data = request.post_data
        except Exception:
            return None
        return data if isinstance(data, str) and data else None

    def _har_dict(self) -> dict[str, Any]:
        """Build a HAR 1.2 document from the accumulated network log.

        Bodies are deliberately not captured (memory + sensitive data);
        headers, query strings and timing are included.
        """
        entries: list[dict[str, Any]] = []
        for raw in self._har_raw:
            parsed = urlparse(raw["url"])
            entries.append({
                "startedDateTime": datetime.fromtimestamp(
                    raw["started_wall"], timezone.utc
                ).isoformat(),
                "time": raw["duration_ms"],
                "request": {
                    "method": raw["method"],
                    "url": raw["url"],
                    "httpVersion": "HTTP/1.1",
                    "headers": [
                        {"name": name, "value": value}
                        for name, value in raw["request_headers"].items()
                    ],
                    "queryString": [
                        {"name": name, "value": value[0] if len(value) == 1 else value}
                        for name, value in parse_qs(parsed.query).items()
                    ],
                    "postData": (
                        {"text": raw["post_data"]} if raw["post_data"] is not None else None
                    ),
                },
                "response": {
                    "status": raw["status"],
                    "statusText": "",
                    "httpVersion": "HTTP/1.1",
                    "headers": [
                        {"name": name, "value": value}
                        for name, value in raw["response_headers"].items()
                    ],
                    "content": {"size": self._content_size(raw["response_headers"])},
                    "redirectURL": "",
                },
                "cache": {},
                "timings": {
                    "blocked": -1, "dns": -1, "connect": -1, "send": 0,
                    "wait": raw["duration_ms"], "receive": 0, "ssl": -1,
                },
            })
        return {
            "log": {
                "version": "1.2",
                "creator": {"name": "kinetic-browser", "version": "1.0"},
                "entries": entries,
            }
        }

    @staticmethod
    def _content_size(headers: dict[str, str]) -> int:
        for key in ("content-length", "Content-Length"):
            value = headers.get(key)
            if value:
                try:
                    return int(value)
                except (TypeError, ValueError):
                    return -1
        return -1

    @staticmethod
    def _download_size(download: Any) -> int | None:
        try:
            path = download.path()
            return os.path.getsize(path) if path else None
        except Exception:
            return None

    @staticmethod
    def _cleanup_download_object(download: Any) -> None:
        """Best-effort unlink of a download's managed temp file (host-safe)."""
        try:
            path = download.path()
            if path and os.path.exists(path):
                os.remove(path)
        except Exception:
            pass

    def _record_download(self, download: Any) -> None:
        try:
            filename = download.suggested_filename
        except Exception:
            filename = ""
        allowed, reason = self.download_policy.classify(filename)
        if len(self._download_objects) >= self.download_policy.max_files:
            # cap retention and free the evicted temp file (never a leak)
            self._cleanup_download_object(self._download_objects[0])
            self._downloads.pop(0)
            self._download_objects.pop(0)
        self._downloads.append(
            {"filename": filename, "allowed": allowed, "reason": reason or None}
        )
        self._download_objects.append(download)

    # -- action dispatch -----------------------------------------------------

    def execute(self, action: str, **params: Any) -> ToolResult:  # type: ignore[override]
        """Run one browser action, recovering once from a runtime crash/close.

        Configuration/validation errors (:class:`ValueError`) are returned
        immediately — relaunching the browser cannot fix a bad argument and
        would only waste time and mask the real problem.

        Every result is stamped with observability metadata (``action_id``,
        ``tab_id``, ``action_type``, ``started_at``, ``duration_ms``,
        ``status``, ``error_category``) so callers/tracers can correlate. No
        secrets, cookies or auth data are included.
        """
        started_at = time.time()
        action_id = str(uuid.uuid4())
        result: ToolResult
        try:
            result = self._execute_once(action, params)
        except ImportError:
            raise
        except ValueError as exc:
            result = ToolResult(
                error=f"browser {action} failed: {type(exc).__name__}: {exc}"
            )
        except Exception as exc:
            if self._recover():
                try:
                    result = self._execute_once(action, params)
                except Exception as exc2:
                    result = ToolResult(
                        error=f"browser {action} failed after recovery: "
                              f"{type(exc2).__name__}: {exc2}"
                    )
            else:
                result = ToolResult(
                    error=f"browser {action} failed: {type(exc).__name__}: {exc}"
                )
        meta: dict[str, Any] = {}
        meta["action_id"] = action_id
        meta["action_type"] = action
        meta["tab_id"] = self._active_index if self._tabs else None
        meta["started_at"] = datetime.fromtimestamp(started_at, timezone.utc).isoformat()
        meta["duration_ms"] = round((time.time() - started_at) * 1000, 2)
        meta["status"] = "error" if result.is_error else "ok"
        meta["error_category"] = self._error_category(result.error) if result.error else None
        result.metadata = {**meta, **result.metadata}
        return result

    @staticmethod
    def _error_category(error: str) -> str:
        lowered = error.lower()
        if "timeout" in lowered:
            return "timeout"
        if "navigation blocked" in lowered or "not reachable" in lowered:
            return "policy"
        if "does not exist" in lowered or "no such" in lowered:
            return "not_found"
        if "must be" in lowered and "failed" in lowered:
            return "validation"
        if "vision model" in lowered or "invalid json" in lowered or "ground" in lowered:
            return "vision"
        return "unknown"

    def _recover(self) -> bool:
        self._teardown_browser()
        try:
            self._ensure_browser()
            return True
        except Exception:
            return False

    def _execute_once(self, action: str, params: dict[str, Any]) -> ToolResult:
        if action == "save_download_to_workspace":
            return self._save_download(params)
        if action == "export_har":
            return ToolResult(output=self._har_dict())
        if action in ("new_tab", "close_tab", "switch_tab", "list_tabs", "get_downloads"):
            return self._tab_action(action, params)
        page = self._ensure_active_page()
        if action == "navigate":
            url = self._required_string(params, "url")
            nav_error = self._validate_navigation(url)
            if nav_error:
                self._security_event(
                    policy="network_policy", resource_type="navigation",
                    decision="block", reason=nav_error.split("navigation blocked: ", 1)[-1],
                    url=url,
                )
                return ToolResult(error=nav_error)
            page.goto(url)
            tab = self._active_tab(page)
            # navigation invalidates any previously annotated SoM on this tab
            self._invalidate_som(tab)
            try:
                tab.url = page.url
                tab.title = page.title()
            except Exception:
                pass
            return ToolResult(output=f"navigated to {url}")
        if action == "click":
            selector = self._required_string(params, "selector")
            retries = self._interact_with_retry(
                page, lambda: page.click(selector, timeout=self._timeout(params)), params
            )
            return ToolResult(output=f"click completed{self._retry_suffix(retries)}")
        if action == "type":
            selector = self._required_string(params, "selector")
            text = self._required_string(params, "text")
            retries = self._interact_with_retry(
                page, lambda: page.fill(selector, text, timeout=self._timeout(params)), params
            )
            return ToolResult(output=f"text entered{self._retry_suffix(retries)}")
        if action == "screenshot":
            image = page.screenshot(type="png")
            return ToolResult(
                output="screenshot captured",
                metadata={"image_base64": base64.b64encode(image).decode("ascii"),
                          "media_type": "image/png"},
            )
        if action == "snapshot":
            return self._snapshot(page, params)
        if action == "get_console_logs":
            return ToolResult(output=list(self._console_logs))
        if action == "get_network_requests":
            return ToolResult(output=list(self._network_requests))
        if action == "get_accessibility_tree":
            return self._accessibility_tree(page, params)
        if action == "wait_for_selector":
            page.wait_for_selector(
                self._required_string(params, "selector"), timeout=self._timeout(params)
            )
            return ToolResult(output="selector found")
        if action == "scroll":
            return self._scroll(page, params)
        if action == "back":
            page.go_back()
            return ToolResult(output="navigated back")
        if action == "forward":
            page.go_forward()
            return ToolResult(output="navigated forward")
        if action == "reload":
            page.reload()
            return ToolResult(output="page reloaded")
        if action == "get_text":
            return ToolResult(
                output=page.inner_text(self._required_string(params, "selector"))
            )
        if action == "press":
            key = self._required_string(params, "key")
            page.keyboard.press(key)
            return ToolResult(output=f"pressed {key}")
        if action == "hover":
            selector = self._required_string(params, "selector")
            retries = self._interact_with_retry(page, lambda: page.hover(selector), params)
            return ToolResult(output=f"hovered{self._retry_suffix(retries)}")
        if action == "select_option":
            selector = self._required_string(params, "selector")
            value = self._required_string(params, "value")
            retries = self._interact_with_retry(
                page, lambda: page.select_option(selector, value), params
            )
            return ToolResult(output=f"option selected{self._retry_suffix(retries)}")
        if action == "wait":
            ms = params.get("ms")
            if not isinstance(ms, int) or isinstance(ms, bool) or ms <= 0:
                raise ValueError("ms must be a positive integer")
            page.wait_for_timeout(ms)
            return ToolResult(output=f"waited {ms}ms")
        if action == "wait_for_navigation":
            page.wait_for_load_state("load", timeout=self._timeout(params))
            return ToolResult(output="page load completed")
        if action == "evaluate":
            return self._evaluate(page, params)
        if action == "network_block":
            return self._network_block(params)
        if action == "get_storage_state":
            return ToolResult(output=page.context.storage_state())
        if action == "set_cookies":
            cookies = params.get("cookies")
            if not isinstance(cookies, list) or not cookies:
                raise ValueError("cookies must be a non-empty list of cookie objects")
            page.context.add_cookies(cookies)
            return ToolResult(output=f"set {len(cookies)} cookie(s)")
        if action == "persist_session":
            return self._persist_session(page, params)
        if action == "load_session":
            return self._load_session(page, params)
        if action == "describe_page":
            return self._describe_page(page, params)
        if action == "annotate_som":
            return self._annotate_som(page, params)
        if action == "click_label":
            return self._click_label(page, params)
        if action == "click_at":
            return self._click_at(page, params)
        if action == "visual_verify":
            return self._visual_verify(page, params)
        if action == "observe_page":
            return self._observe_page(page, params)
        if action == "verify_action":
            return self._verify_action(page, params)
        if action == "vision_action":
            return self._vision_action(page, params)
        return ToolResult(error=f"unsupported browser action: {action!r}")

    def _evaluate(self, page: Any, params: dict[str, Any]) -> ToolResult:
        """Run *js* in the page, refusing code that touches cookies/storage/network."""
        js = self._required_string(params, "js")
        forbidden = _FORBIDDEN_JS.search(js)
        if forbidden:
            raise ValueError(
                f"evaluate blocked: expression matches forbidden pattern "
                f"{forbidden.group(0)!r} (cookie/storage/network access is not allowed)"
            )
        return ToolResult(output=self._stringify(page.evaluate(js)))

    @staticmethod
    def _stringify(value: Any) -> str:
        """Render an ``evaluate`` result as a bounded string for the model."""
        if isinstance(value, str):
            text = value
        else:
            try:
                text = json.dumps(value, ensure_ascii=False, default=str)
            except (TypeError, ValueError):
                text = str(value)
        if len(text) > _MAX_EVALUATE_CHARS:
            text = text[:_MAX_EVALUATE_CHARS] + "...(truncated)"
        return text

    def _network_block(self, params: dict[str, Any]) -> ToolResult:
        patterns = params.get("patterns", [])
        if not isinstance(patterns, list):
            raise ValueError("patterns must be a list of URL patterns")
        non_strings = [p for p in patterns if not isinstance(p, str)]
        if non_strings:
            raise ValueError("patterns must be strings")
        clean = [p for p in patterns if p]
        self._block_patterns = list(clean)
        for tab in self._tabs:
            self._attach_routing(tab.page)
        if clean:
            return ToolResult(output=f"blocking {len(clean)} pattern(s)")
        return ToolResult(output="network blocking cleared")

    def _save_download(self, params: dict[str, Any]) -> ToolResult:
        """Stream a recorded download into the workspace under its filename.

        Path containment is enforced by :meth:`WorkspaceBase.resolve` — the
        same boundary FileTool relies on. Backends without local path
        resolution (Docker/remote workspaces) fail closed with a clear error
        instead of touching the host filesystem.
        """
        name = self._required_string(params, "name")
        matched = next(
            (i for i, meta in enumerate(self._downloads)
             if meta.get("filename") == name),
            None,
        )
        if matched is None:
            return ToolResult(
                error=f"no download named {name!r}; list downloads first with get_downloads"
            )
        meta = self._downloads[matched]
        if meta.get("allowed") is False:
            self._security_event(
                policy="download_policy", resource_type="download",
                decision="block", reason=meta.get("reason") or "not allowed",
                url=name,
            )
            return ToolResult(
                error=f"download blocked by policy: {meta.get('reason') or 'not allowed'}"
            )
        if self.workspace is None:
            return ToolResult(error="no workspace configured; cannot save downloads")
        # Fail-closed size check: when a limit is configured, an unverifiable
        # size is refused — we never trust the server's metadata.
        max_size = self.download_policy.max_size_bytes
        if max_size is not None:
            size = self._download_size(self._download_objects[matched])
            if size is None:
                return ToolResult(
                    error="cannot verify download size; refusing to save (size limit configured)"
                )
            if size > max_size:
                return ToolResult(
                    error=f"download too large: {size} bytes exceeds {max_size} byte limit"
                )
        try:
            host_path = self.workspace.resolve(name)
        except (WorkspaceError, ValueError) as exc:
            return ToolResult(error=f"cannot save download into workspace: {exc}")
        os.makedirs(os.path.dirname(host_path), exist_ok=True)
        # Atomic save: write to a sibling temp file, verify size, then rename.
        # A partially-downloaded file never appears under the final name.
        tmp_path = f"{host_path}.tmp-{uuid.uuid4().hex}"
        try:
            self._download_objects[matched].save_as(tmp_path)
            if max_size is not None:
                written = os.path.getsize(tmp_path)
                if written > max_size:
                    raise ValueError(
                        f"download exceeded {max_size} byte limit while writing"
                    )
            os.replace(tmp_path, host_path)
        except Exception as exc:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass
            return ToolResult(error=f"failed to save download: {exc}")
        return ToolResult(output=f"saved download to {name}")

    def _fernet(self) -> Any:
        """A Fernet encryptor from the configured key (lazy, optional dep)."""
        try:
            from cryptography.fernet import Fernet
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ValueError(
                "session encryption requires the [crypto] extra (cryptography)"
            ) from exc
        key = self._encryption_key
        if key is None:
            raise ValueError(
                "no encryption key configured; pass encryption_key= to BrowserTool"
            )
        if isinstance(key, SecretValue):
            key = key.reveal()
        if isinstance(key, str):
            key = key.encode()
        return Fernet(key)

    def _persist_session(self, page: Any, params: dict[str, Any]) -> ToolResult:
        """Encrypt the page's storage state and write it into the workspace."""
        name = self._required_string(params, "name")
        if self.workspace is None:
            return ToolResult(error="no workspace configured; cannot persist a session")
        state = page.context.storage_state()
        try:
            payload = json.dumps(state, ensure_ascii=False, default=str).encode("utf-8")
            token = self._fernet().encrypt(payload).decode("ascii")
        except (TypeError, ValueError, RuntimeError) as exc:
            return ToolResult(error=f"failed to encrypt session: {exc}")
        try:
            self.workspace.write_text(name, token)
        except WorkspaceError as exc:
            return ToolResult(error=f"failed to write session file: {exc}")
        return ToolResult(output=f"encrypted session saved to {name}")

    def _load_session(self, page: Any, params: dict[str, Any]) -> ToolResult:
        """Read, decrypt and restore a persisted session into the page context."""
        name = self._required_string(params, "name")
        if self.workspace is None:
            return ToolResult(error="no workspace configured; cannot load a session")
        try:
            token = self.workspace.read_text(name)
        except WorkspaceError as exc:
            return ToolResult(error=f"failed to read session file: {exc}")
        try:
            payload = self._fernet().decrypt(token.encode("ascii")).decode("utf-8")
            state = json.loads(payload)
        except Exception as exc:
            return ToolResult(error=f"failed to decrypt session: {exc}")
        cookies = state.get("cookies", []) if isinstance(state, dict) else []
        if not isinstance(cookies, list):
            cookies = []
        if cookies:
            page.context.add_cookies(cookies)
        return ToolResult(output=f"restored {len(cookies)} cookie(s) from {name}")

    @staticmethod
    def _vision_message(text: str, images: list[tuple[bytes, str]]) -> list[Message]:
        """A multimodal user turn (text + one or more base64 images).

        ``images`` is a list of ``(image_bytes, media_type)``; the first is the
        "primary" screenshot and the rest are extra blocks (e.g. a before/after
        reference) so a model can compare screenshots in a single turn.
        """
        state = ConversationState()
        first_bytes, first_media = images[0]
        extras = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media,
                    "data": base64.b64encode(image_bytes).decode("ascii"),
                },
            }
            for image_bytes, media in images[1:]
        ]
        state.add_user_message_with_image(
            text,
            base64.b64encode(first_bytes).decode("ascii"),
            first_media,
            extra_images=extras or None,
        )
        return state.messages

    def _capture(self, page: Any, params: dict[str, Any]) -> tuple[bytes, str]:
        """Screenshot with JPEG + clip/selector optimisation.

        Returns ``(image_bytes, media_type)``. Defaults to JPEG (far cheaper
        than PNG for token costs) unless ``jpeg=False``. Pass ``selector`` to
        zoom on one element, or ``clip`` ({x,y,width,height}) for a region.
        """
        use_jpeg = bool(params.get("jpeg", True))
        quality = params.get("quality", _DEFAULT_JPEG_QUALITY)
        if (
            not isinstance(quality, int)
            or isinstance(quality, bool)
            or not (0 < quality <= 100)
        ):
            raise ValueError("quality must be an integer between 1 and 100")
        selector = params.get("selector")
        clip = params.get("clip")
        try:
            if isinstance(selector, str) and selector:
                if use_jpeg:
                    return (
                        page.locator(selector).screenshot(type="jpeg", quality=quality),
                        "image/jpeg",
                    )
                return page.locator(selector).screenshot(), "image/png"
            if isinstance(clip, dict) and clip:
                if use_jpeg:
                    return (
                        page.screenshot(clip=clip, type="jpeg", quality=quality),
                        "image/jpeg",
                    )
                return page.screenshot(clip=clip), "image/png"
            if use_jpeg:
                return page.screenshot(type="jpeg", quality=quality), "image/jpeg"
        except Exception as exc:
            raise ValueError(f"screenshot failed: {exc}") from exc
        return page.screenshot(type="png"), "image/png"

    def _vision_screenshots(
        self, page: Any, params: dict[str, Any]
    ) -> list[tuple[bytes, str]]:
        """The capture(s) for a vision turn, plus an optional before/after pair."""
        images = [self._capture(page, params)]
        ref = params.get("reference_image")
        if isinstance(ref, str) and ref:
            images.append((self._decode_image(ref), "image/png"))
        return images

    @staticmethod
    def _decode_image(value: str) -> bytes:
        """Base64 (or data-URI) string -> raw bytes."""
        if value.startswith("data:"):
            value = value.split(",", 1)[1]
        return base64.b64decode(value)

    @staticmethod
    def _json_prompt(task: str, schema: dict[str, Any] | None) -> str:
        if schema is None:
            return task + (
                "\n\nReturn ONLY a valid JSON value, with no prose and no "
                "markdown code fences."
            )
        return (
            task
            + "\n\nReturn ONLY valid JSON matching exactly this JSON Schema:\n"
            + json.dumps(schema, ensure_ascii=False)
            + "\n\nNo prose, no markdown code fences."
        )

    @staticmethod
    def _parse_json_content(
        content: str, schema: dict[str, Any] | None
    ) -> tuple[Any, str | None]:
        """Parse a JSON model answer (stripping markdown fences) and validate."""
        text = content.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text[:4].lower() == "json":
                text = text[4:].strip()
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            return None, str(exc)
        if schema is not None:
            errors = validate_value(schema, value)
            if errors:
                return None, "; ".join(errors[:4])
        return value, None

    def _describe_page(self, page: Any, params: dict[str, Any]) -> ToolResult:
        """Ask the configured vision model to read a screenshot and answer *task*."""
        task = self._required_string(params, "task")
        if self._vision_llm is None:
            return ToolResult(
                error="no vision_llm configured; pass vision_llm= to BrowserTool"
            )
        schema = params.get("schema")
        schema = schema if isinstance(schema, dict) else None
        use_json = bool(params.get("json")) or schema is not None
        prompt = self._json_prompt(task, schema) if use_json else task
        try:
            response = self._vision_llm.chat(
                self._vision_message(prompt, self._vision_screenshots(page, params)),
                system=_VISION_SYSTEM,
            )
        except ValueError as exc:
            return ToolResult(error=str(exc))
        except Exception as exc:
            return ToolResult(error=f"vision model failed: {exc}")
        content = response.content or ""
        if use_json:
            parsed, err = self._parse_json_content(content, schema)
            if err:
                return ToolResult(error=f"vision returned invalid JSON: {err}")
            return ToolResult(output=parsed)
        return ToolResult(output=content or "(model returned no description)")

    def _target_ok(self, page: Any, selector: str) -> bool:
        """True only when *selector* resolves to exactly one attached, visible,
        enabled element. Refuses ambiguous / detached / hidden / disabled
        targets so we never click the wrong thing."""
        try:
            loc = page.locator(selector)
            return bool(loc.count() == 1 and loc.is_visible() and loc.is_enabled())
        except Exception:
            return False

    @staticmethod
    def _is_private_host(host: str) -> bool:
        """True for localhost, private/loopback/link-local/reserved/multicast/
        unspecified IPs and ``*.local``/cloud-metadata hosts."""
        lowered = host.lower().rstrip(".")
        if lowered == "localhost" or lowered.startswith("metadata.google."):
            return True
        if lowered.endswith(".local"):
            return True
        try:
            addr = ipaddress.ip_address(lowered)
        except ValueError:
            return False  # a real hostname; resolved by the network, not us
        return (
            addr.is_private or addr.is_loopback or addr.is_link_local
            or addr.is_reserved or addr.is_multicast or addr.is_unspecified
        )

    @staticmethod
    def _is_literal_ip(host: str) -> bool:
        try:
            ipaddress.ip_address(host)
            return True
        except ValueError:
            return False

    @staticmethod
    def _resolves_private(host: str) -> bool | None:
        """Best-effort DNS check for DNS-rebinding: True if *any* resolved IP
        is private/link-local, False if all are public, None if it cannot
        resolve (the caller decides whether to fail closed)."""
        try:
            infos = socket.getaddrinfo(host, None)
        except OSError:
            return None
        saw_public = False
        for _, _, _, _, sockaddr in infos:
            try:
                addr = ipaddress.ip_address(sockaddr[0])
            except ValueError:
                continue
            if addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_reserved:
                return True
            saw_public = True
        return False if saw_public else None

    @staticmethod
    def _default_network_policy(security_mode: str) -> "NetworkPolicy":
        mode = (security_mode or "restricted").lower()
        if mode == "permissive":
            # dev-only: keep scheme + workspace boundaries, relax private-block
            return NetworkPolicy(block_private=False, fail_closed=False)
        if mode == "strict":
            return NetworkPolicy(block_private=True, fail_closed=True)
        return NetworkPolicy(block_private=True, fail_closed=True)

    def _egress_reason(self, url: str) -> str | None:
        """Reason to abort a request, or ``None`` to allow it.

        Applies the unified :attr:`network_policy` to *any* request the
        browser makes (main-frame, subresource, XHR/fetch, popup, iframe,
        redirect). Per-request DNS resolution is intentionally skipped here
        (slow + rebinding needs the endpoint, not the URL); main-frame
        ``navigate`` additionally calls :meth:`_resolves_private`.
        """
        parsed = urlparse(url)
        policy = self.network_policy
        if parsed.scheme not in policy.allow_schemes and parsed.scheme != "file":
            return f"scheme {parsed.scheme!r} not allowed"
        if parsed.scheme == "file":
            if not policy.file_path_allowed(url2pathname(unquote(parsed.path))):
                return "file URL outside allowed roots"
            return None
        if parsed.scheme in ("ws", "wss"):
            return f"scheme {parsed.scheme!r} not allowed"  # WebSocket gated for now
        host = parsed.hostname
        if host is None:
            return "URL has no host"
        if not policy.host_allowed(host):
            return f"host {host!r} not allowed by policy"
        if policy.block_private and self._is_private_host(host):
            return f"host {host!r} is private/loopback/link-local"
        return None

    def _validate_navigation(self, url: str) -> str | None:
        """Return an error message when *url* must not be navigated to, else None.

        Like :meth:`_egress_reason` plus a DNS-rebinding check (resolve the
        hostname and refuse if it resolves to a private address, failing
        closed when ``network_policy.fail_closed`` and resolution fails).
        """
        policy = self.network_policy
        reason = self._egress_reason(url)
        if reason is not None:
            return f"navigation blocked: {reason}"
        parsed = urlparse(url)
        if parsed.scheme == "file":
            return None
        host = parsed.hostname or ""
        if policy.block_private and host and not self._is_literal_ip(host):
            resolved = self._resolves_private(host)
            if resolved is True:
                return f"navigation blocked: host {host!r} resolves to a private address"
            if resolved is None and policy.fail_closed:
                return f"navigation blocked: could not resolve host {host!r}"
        return None

    def _invalidate_som(self, tab: _Tab) -> None:
        """Mark a tab's SoM targets stale (navigation / DOM churn)."""
        tab.som_generation = None
        tab.som_targets = {}

    def _annotate_som(self, page: Any, params: dict[str, Any]) -> ToolResult:
        """Number interactive elements with an overlay, scoped to the active tab."""
        try:
            targets = page.evaluate(_SOM_SCRIPT)
        except Exception as exc:
            return ToolResult(error=f"annotate_som failed: {exc}")
        if not isinstance(targets, list):
            targets = []
        tab = self._active_tab(page)
        tab.som_generation = str(uuid.uuid4())
        tab.som_targets = {
            t["index"]: t
            for t in targets
            if isinstance(t, dict) and isinstance(t.get("index"), int)
        }
        try:
            image, media = self._capture(page, params)
        except ValueError as exc:
            return ToolResult(error=str(exc))
        return ToolResult(
            output=[tab.som_targets[i] for i in sorted(tab.som_targets)],
            metadata={
                "image_base64": base64.b64encode(image).decode("ascii"),
                "media_type": media,
                "count": len(tab.som_targets),
                "som_generation": tab.som_generation,
            },
        )

    def _click_label(self, page: Any, params: dict[str, Any]) -> ToolResult:
        index = params.get("index")
        if not isinstance(index, int) or isinstance(index, bool) or index <= 0:
            raise ValueError("index must be a positive integer (see annotate_som)")
        tab = self._active_tab(page)
        if tab.som_generation is None or index not in tab.som_targets:
            return ToolResult(
                error=f"label {index} is stale (re-run annotate_som for current labels)"
            )
        selector = f'[data-md-click-index="{index}"]'
        if not self._target_ok(page, selector):
            return ToolResult(
                error=f"label {index} target is detached, hidden, disabled or ambiguous"
            )
        retries = self._interact_with_retry(
            page, lambda: page.click(selector, timeout=self._timeout(params)), params
        )
        return ToolResult(
            output=f"clicked label {index}{self._retry_suffix(retries)}",
            metadata={"som_generation": tab.som_generation},
        )

    def _click_at(self, page: Any, params: dict[str, Any]) -> ToolResult:
        x = params.get("x")
        y = params.get("y")
        if not isinstance(x, int) or isinstance(x, bool) or x < 0:
            raise ValueError("x must be a non-negative integer")
        if not isinstance(y, int) or isinstance(y, bool) or y < 0:
            raise ValueError("y must be a non-negative integer")
        vp = self._viewport(page)
        if x >= vp["width"] or y >= vp["height"]:
            return ToolResult(
                error=f"click coordinates ({x},{y}) are outside the viewport {vp}"
            )
        retries = self._interact_with_retry(
            page, lambda: page.mouse.click(x, y), params
        )
        return ToolResult(output=f"clicked at ({x},{y}){self._retry_suffix(retries)}")

    def _visual_verify(self, page: Any, params: dict[str, Any]) -> ToolResult:
        """Ask the vision model YES/NO if *task* is now visible, retrying."""
        task = self._required_string(params, "task")
        if self._vision_llm is None:
            return ToolResult(
                error="no vision_llm configured; pass vision_llm= to BrowserTool"
            )
        retries = self._retries(params)
        schema = params.get("schema")
        schema = schema if isinstance(schema, dict) else None
        use_json = bool(params.get("json")) or schema is not None
        prompt = self._json_prompt(task, schema) if use_json else task
        last = ""
        for attempt in range(retries + 1):
            if attempt:
                ms = _RETRY_BACKOFF_MS[min(attempt, len(_RETRY_BACKOFF_MS) - 1)]
                page.wait_for_timeout(ms)
            try:
                response = self._vision_llm.chat(
                    self._vision_message(
                        prompt, self._vision_screenshots(page, params)
                    ),
                    system=_VISION_VERIFY_SYSTEM,
                )
            except ValueError as exc:
                return ToolResult(error=str(exc))
            except Exception as exc:
                return ToolResult(error=f"vision model failed: {exc}")
            last = response.content or ""
            if use_json:
                parsed, err = self._parse_json_content(last, schema)
                if err:
                    return ToolResult(error=f"vision returned invalid JSON: {err}")
                return ToolResult(output=parsed)
            if last.strip().upper().startswith("YES"):
                return ToolResult(output=f"verified{self._retry_suffix(attempt)}")
        return ToolResult(error=f"not verified after {retries} retries: {last}")

    @staticmethod
    def _safe_call(callable_: Any, default: Any = "") -> Any:
        try:
            return callable_()
        except Exception:
            return default

    def _viewport(self, page: Any) -> dict[str, int]:
        vp = self._safe_call(page.viewport_size, None)
        if isinstance(vp, dict):
            return {k: int(v) for k, v in vp.items() if k in ("width", "height")}
        return {"width": 1280, "height": 720}

    # -- orchestration: observe / vision_action / verify -----------------------

    def _observe_page(self, page: Any, params: dict[str, Any]) -> ToolResult:
        """A structured observation of the active tab (no unneeded screenshots).

        Screenshots are only attached when ``screenshot=true`` (for vision),
        and stored in ``metadata`` — never in ``output`` — so callers that
        just need DOM facts don't pay token cost.
        """
        tab = self._active_tab(page)
        som = [tab.som_targets[i] for i in sorted(tab.som_targets)]
        obs: dict[str, Any] = {
            "tab": self._active_index,
            "url": self._safe_call(lambda: page.url),
            "title": self._safe_call(page.title),
            "viewport": self._viewport(page),
            "som_generation": tab.som_generation,
            "som": som,
        }
        axtree = self._accessibility_tree(page, {"max_chars": 8_000})
        obs["accessibility"] = axtree.output
        metadata: dict[str, Any] = {}
        if params.get("screenshot"):
            try:
                image = page.screenshot(type="png")
                metadata["image_base64"] = base64.b64encode(image).decode("ascii")
            except Exception as exc:
                metadata["image_error"] = str(exc)
        return ToolResult(output=obs, metadata=metadata)

    def _classify_verify(self, text: str) -> str:
        token = (text or "").strip().upper()
        if token.startswith("YES"):
            return "SUCCESS"
        if token.startswith("NO"):
            return "FAILURE"
        return "UNCERTAIN"

    def _verify_action(self, page: Any, params: dict[str, Any]) -> ToolResult:
        """Verify a post-action state, classifying SUCCESS/FAILURE/UNCERTAIN/TIMEOUT.

        A DOM ``selector`` gives a deterministic, vision-free check (``expect``
        ``present`` or ``absent``); otherwise the vision model answers YES/NO.
        """
        task = self._required_string(params, "task")
        selector = params.get("selector")
        expect = params.get("expect", "present")
        if isinstance(selector, str) and selector:
            try:
                present = self._target_ok(page, selector)
            except Exception:
                present = False
            ok = present if expect == "present" else not present
            return ToolResult(
                output="SUCCESS" if ok else "FAILURE",
                metadata={"mode": "dom", "selector": selector,
                          "expected": expect, "present": present},
            )
        if self._vision_llm is None:
            return ToolResult(
                error="no vision_llm configured; pass a selector for DOM-based verify"
            )
        try:
            image, media = self._capture(page, params)
            response = self._vision_llm.chat(
                self._vision_message(f"Answer YES or NO.\n{task}", [(image, media)]),
                system=_VISION_VERIFY_SYSTEM,
            )
        except Exception as exc:
            return ToolResult(output="TIMEOUT", metadata={"error": str(exc)})
        last = response.content or ""
        status = self._classify_verify(last)
        return ToolResult(output=status, metadata={"note": last})

    def _act_on_element(
        self, page: Any, interaction: str, selector: str, text: str | None
    ) -> ToolResult:
        """Execute a bounded interactive action on a grounded element."""
        try:
            if interaction == "click":
                page.click(selector)
            elif interaction == "double_click":
                page.dblclick(selector)
            elif interaction == "hover":
                page.hover(selector)
            elif interaction in ("fill", "type") :
                page.fill(selector, self._required_string({"text": text}, "text"))
            elif interaction == "select":
                page.select_option(selector, self._required_string({"value": text}, "value"))
            elif interaction == "scroll_into_view":
                page.locator(selector).scroll_into_view_if_needed()
            else:
                return ToolResult(error=f"unsupported interaction: {interaction!r}")
        except Exception as exc:
            return ToolResult(error=f"action {interaction} failed: {exc}")
        return ToolResult(output=f"{interaction} performed")

    def _vision_action(self, page: Any, params: dict[str, Any]) -> ToolResult:
        """Ground a natural-language target via SoM, act, and optionally verify.

        OBSERVE(som+screenshot) -> UNDERSTAND/GROUND(vision returns a numbered
        label as JSON, validated) -> ACT(bounded) -> VERIFY(optional).

        Bounded: a model reply that fails validation is retried at most
        once, then the loop reports failure — never an unbounded loop.
        """
        task = self._required_string(params, "task")
        if self._vision_llm is None:
            return ToolResult(
                error="no vision_llm configured; vision_action needs a vision model"
            )
        tab = self._active_tab(page)
        self._annotate_som(page, params)  # fresh generation for THIS tab
        max_attempts = 2
        last_err = ""
        for attempt in range(max_attempts):
            try:
                image, media = self._capture(page, params)
            except Exception as exc:
                return ToolResult(error=f"failed to capture screenshot: {exc}")
            prompt = (
                "You are a browser agent looking at a screenshot with numbered "
                f"[N] labels over interactive elements. Element map: {json.dumps(tab.som_targets, ensure_ascii=False)}\n"
                f"Task: {task}\n"
                'Return ONLY valid JSON: {"label": <int>, "action": "<click|double_click|hover|fill|select|scroll_into_view>"}'
            )
            try:
                response = self._vision_llm.chat(
                    self._vision_message(prompt, [(image, media)]), system=_VISION_SYSTEM
                )
            except Exception as exc:
                return ToolResult(error=f"vision model failed: {exc}")
            parsed, err = self._parse_grounding(response.content or "")
            if err is not None:
                last_err = err
                continue
            label = parsed.get("label")
            interaction = parsed.get("action", "click")
            if not isinstance(label, int) or isinstance(label, bool) or label <= 0 \
                    or label not in tab.som_targets:
                last_err = f"label {label!r} is not a valid numbered target"
                continue
            selector = f'[data-md-click-index="{label}"]'
            if not self._target_ok(page, selector):
                return ToolResult(
                    error=f"grounded target {label} is detached/hidden/disabled; re-observe"
                )
            acted = self._act_on_element(page, interaction, selector, params.get("text"))
            evidence = {
                "action": interaction, "label": label, "tab": self._active_index,
                "som_generation": tab.som_generation,
            }
            if acted.is_error:
                return ToolResult(error=acted.error, metadata=evidence)
            if params.get("verify"):
                verification = self._verify_action(page, {"task": task})
                evidence["verification"] = verification.output
                evidence["verify_status"] = verification.output
            evidence["status"] = "SUCCESS"
            return ToolResult(output=f"{interaction} on label {label}", metadata=evidence)
        return ToolResult(error=f"vision_action could not ground a target: {last_err or 'invalid model reply'}")

    def _parse_grounding(self, content: str) -> tuple[dict[str, Any], str | None]:
        value, err = self._parse_json_content(content, _VISION_ACTION_SCHEMA)
        if err is not None:
            return {}, err
        return value, None

    def _scroll(self, page: Any, params: dict[str, Any]) -> ToolResult:
        direction = params.get("direction", "down")
        if direction not in ("up", "down", "top", "bottom"):
            raise ValueError("direction must be one of up/down/top/bottom")
        if direction == "top":
            page.evaluate("window.scrollTo(0, 0)")
            return ToolResult(output="scrolled to top")
        if direction == "bottom":
            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            return ToolResult(output="scrolled to bottom")
        pixels = params.get("pixels")
        if pixels is None:
            pixels = 500
        if not isinstance(pixels, (int, float)) or isinstance(pixels, bool) or pixels <= 0:
            raise ValueError("pixels must be a positive number")
        delta = int(pixels) if direction == "down" else -int(pixels)
        page.mouse.wheel(0, delta)
        return ToolResult(output=f"scrolled {direction} {abs(delta)}px")

    def _snapshot(self, page: Any, params: dict[str, Any]) -> ToolResult:
        """A readable text snapshot of the active page (URL + title + body)."""
        url: Any = ""
        title: Any = ""
        body: Any = ""
        for label, getter in (
            ("title", lambda: page.title()),
            ("body", lambda: page.inner_text("body")),
        ):
            try:
                value = getter()
                if label == "title":
                    title = value or ""
                else:
                    body = value or ""
            except Exception:  # noqa: BLE001 - any page API may be unavailable
                pass
        try:
            url = page.url or ""
        except Exception:  # noqa: BLE001
            url = ""
        raw = params.get("max_chars")
        limit = _DEFAULT_SNAPSHOT_CHARS if raw is None else max(0, int(raw))
        body = body.strip()
        truncated = len(body) > limit
        if truncated:
            body = body[:limit] + "...(cut)"
        return ToolResult(
            output={
                "url": url,
                "title": title,
                "body_text": body,
                "truncated": truncated,
            }
        )

    def _accessibility_tree(self, page: Any, params: dict[str, Any]) -> ToolResult:
        """Return the Playwright accessibility tree as capped JSON text.

        The tree is the semantic, interaction-ready view of the page (roles +
        accessible names) — far cheaper than a screenshot and easier to act on
        than raw HTML. Access failures degrade to empty output, matching the
        resilience of :meth:`_snapshot`.
        """
        raw = params.get("max_chars")
        limit = _DEFAULT_AXTREE_CHARS if raw is None else max(0, int(raw))
        try:
            tree = page.accessibility.snapshot()
        except Exception:
            tree = None
        if tree is None:
            return ToolResult(output="")
        text = json.dumps(tree, ensure_ascii=False, default=str)
        truncated = len(text) > limit
        if truncated:
            text = text[:limit] + "...(truncated)"
        return ToolResult(output=text)

    def _tab_action(self, action: str, params: dict[str, Any]) -> ToolResult:
        if action == "list_tabs":
            tabs = []
            for i, tab in enumerate(self._tabs):
                page = tab.page
                try:
                    tabs.append({"index": i, "url": page.url, "title": page.title(),
                                 "active": i == self._active_index})
                except Exception:
                    tabs.append({"index": i, "url": "", "title": "",
                                 "active": i == self._active_index})
            return ToolResult(output=tabs)
        if action == "new_tab":
            browser = self._ensure_browser()
            page = browser.new_page()
            self._attach_handlers(page)
            self._tabs.append(_Tab(page=page))
            self._active_index = len(self._tabs) - 1
            return ToolResult(output=f"opened tab {self._active_index}")
        if action == "close_tab":
            if not self._tabs:
                return ToolResult(error="no open tabs")
            removed = self._tabs.pop(self._active_index)
            try:
                removed.page.close()
            except Exception:
                pass
            if self._active_index >= len(self._tabs):
                self._active_index = max(0, len(self._tabs) - 1)
            return ToolResult(output="tab closed")
        if action == "switch_tab":
            index = params.get("index")
            if not isinstance(index, int) or index < 0 or index >= len(self._tabs):
                return ToolResult(error=f"tab index out of range: {index!r}")
            self._active_index = index
            return ToolResult(output=f"switched to tab {index}")
        if action == "get_downloads":
            return ToolResult(output=list(self._downloads))
        return ToolResult(error=f"unsupported browser action: {action!r}")

    @staticmethod
    def _required_string(params: dict[str, Any], name: str) -> str:
        value = params.get(name)
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be a non-empty string")
        return value

    def _interact_with_retry(
        self, page: Any, callback: Any, params: dict[str, Any]
    ) -> int:
        """Run *callback* (an interactive page action) with self-healing retries.

        Retries keep the same selector and just re-*wait* with a growing
        backoff, so single-page-app renders and transient stalls heal without
        ever guessing a different element (which could click the wrong thing).
        Only selector-not-found/timeout-style failures are retried — strict
        violations and input errors re-raise immediately. Returns the number
        of retries actually used.
        """
        retries = self._retries(params)
        for attempt in range(retries + 1):
            if attempt:
                ms = _RETRY_BACKOFF_MS[min(attempt, len(_RETRY_BACKOFF_MS) - 1)]
                page.wait_for_timeout(ms)
            try:
                callback()
                return attempt
            except Exception as exc:
                if attempt == retries or not BrowserTool._is_retryable(exc):
                    raise
        return retries

    @staticmethod
    def _retries(params: dict[str, Any]) -> int:
        value = params.get("retries", _DEFAULT_RETRIES)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0 or value > 10:
            raise ValueError("retries must be an integer between 0 and 10")
        return value

    @staticmethod
    def _is_retryable(exc: BaseException) -> bool:
        """True when an interactive failure is a transient selector/timeout."""
        message = str(exc).lower()
        return (
            "timeout" in message
            or "waiting for" in message
            or "element is not" in message
        )

    @staticmethod
    def _retry_suffix(retries: int) -> str:
        return "" if retries == 0 else f" (after {retries} retries)"

    @staticmethod
    def _timeout(params: dict[str, Any]) -> float | None:
        value = params.get("timeout")
        if value is None:
            return None
        if not isinstance(value, (int, float)) or value < 0:
            raise ValueError("timeout must be a non-negative number")
        return float(value)
