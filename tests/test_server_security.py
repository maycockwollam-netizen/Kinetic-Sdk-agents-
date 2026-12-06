"""Security regression tests for the REST server (Phase 8 audit)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

import pytest

from kinetic_sdk.agent.agent import Agent
from kinetic_sdk.security.policy import PermissivePolicy
from kinetic_sdk.server import AgentServer
from kinetic_sdk.testing import MockLLMClient, text_response


def _factory(session_id: str | None = None) -> Agent:
    return Agent(
        llm=MockLLMClient([text_response("ok")] * 10),
        permission_policy=PermissivePolicy(),
    )


@pytest.fixture()
def auth_server():
    value = AgentServer(_factory, port=0, token="s3cr3t-token")
    value.start_in_thread()
    yield value
    value.shutdown()


@pytest.fixture()
def limited_server():
    value = AgentServer(_factory, port=0, max_requests_per_minute=2)
    value.start_in_thread()
    yield value
    value.shutdown()


def _post(url, payload, token=None, raw=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body = raw if raw is not None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8")


def test_api_requires_bearer_token(auth_server):
    status, _ = _post(f"http://127.0.0.1:{auth_server.port}/runs", {"message": "hi"})
    assert status == 401
    status, body = _post(
        f"http://127.0.0.1:{auth_server.port}/runs", {"message": "hi"}, token="s3cr3t-token"
    )
    assert status == 200
    assert json.loads(body)["status"] == "completed"


def test_wrong_token_rejected(auth_server):
    status, _ = _post(f"http://127.0.0.1:{auth_server.port}/runs", {"message": "hi"}, token="wrong")
    assert status == 401


def test_health_is_open_without_token(auth_server):
    with urllib.request.urlopen(f"http://127.0.0.1:{auth_server.port}/health") as response:
        assert response.status == 200


def test_rate_limit_returns_429(limited_server):
    url = f"http://127.0.0.1:{limited_server.port}/runs"
    # two allowed, third should be rejected
    for _ in range(2):
        _post(url, {"message": "hi"})
    status, _ = _post(url, {"message": "hi"})
    assert status == 429


def test_oversized_body_rejected(tmp_path):
    (tmp_path / "index.html").write_text("<html>ui</html>", encoding="utf-8")
    value = AgentServer(_factory, port=0, static_dir=tmp_path)
    value.start_in_thread()
    try:
        big = "x" * (2 * 1024 * 1024)  # > 1MB cap
        status, _ = _post(f"http://127.0.0.1:{value.port}/runs", {"message": big})
        assert status == 413
    finally:
        value.shutdown()


def test_static_path_traversal_blocked(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP-SECRET", encoding="utf-8")
    (tmp_path / "index.html").write_text("<html>ui</html>", encoding="utf-8")
    value = AgentServer(_factory, port=0, static_dir=tmp_path)
    value.start_in_thread()
    try:
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"http://127.0.0.1:{value.port}/static/../secret.txt")
        assert exc.value.code == 404
    finally:
        value.shutdown()
