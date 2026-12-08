"""Network/egress safety helpers for the Browser Engine.

Pure functions (and a couple of best-effort Playwright object readers) that
classify hosts, parse safe request/response summaries, and size download
artefacts. These are the SSRF/safety building blocks used by
``browser/tool.py`` and complement the :mod:`kinetic_sdk.browser.egress`
proxy.
"""

from __future__ import annotations

import ipaddress
import os
import socket
from typing import Any


def is_private_host(host: str) -> bool:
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
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_reserved
        or addr.is_multicast
        or addr.is_unspecified
    )


def is_literal_ip(host: str) -> bool:
    """True when *host* is already an IP literal rather than a hostname."""
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def resolves_private(host: str) -> bool | None:
    """Best-effort DNS check for DNS-rebinding: True if *any* resolved IP is
    private/link-local, False if all are public, None if it cannot resolve
    (the caller decides whether to fail closed)."""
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


def safe_headers(entity: Any) -> dict[str, str]:
    """Read response headers defensively (Playwright entities may raise)."""
    try:
        headers = entity.headers()
    except Exception:
        return {}
    return headers if isinstance(headers, dict) else {}


def safe_post_data(request: Any) -> str | None:
    """Read a request's post body defensively."""
    try:
        data = request.post_data
    except Exception:
        return None
    return data if isinstance(data, str) and data else None


def content_size(headers: dict[str, str]) -> int:
    """Parse a numeric content-length header (``-1`` when absent/invalid)."""
    for key in ("content-length", "Content-Length"):
        value = headers.get(key)
        if value:
            try:
                return int(value)
            except (TypeError, ValueError):
                return -1
    return -1


def download_size(download: Any) -> int | None:
    """Size of a Playwright download's managed temp file, or None."""
    try:
        path = download.path()
        return os.path.getsize(path) if path else None
    except Exception:
        return None


def cleanup_download_object(download: Any) -> None:
    """Best-effort unlink of a download's managed temp file (host-safe)."""
    try:
        path = download.path()
        if path and os.path.exists(path):
            os.remove(path)
    except Exception:
        pass