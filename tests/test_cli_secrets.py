"""Tests for the CLI file-backed secret store."""

from __future__ import annotations

import json
import os
import stat

from kinetic_sdk.cli import secrets


def test_empty_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(secrets, "SECRETS_FILE", tmp_path / "secrets.json")
    assert secrets.load_secrets() == {}
    assert secrets.load_secret("api_key") is None


def test_save_load_roundtrip(tmp_path, monkeypatch):
    path = tmp_path / "secrets.json"
    monkeypatch.setattr(secrets, "SECRETS_FILE", path)
    secrets.save_secret("api_key", "sk-super-secret-123")
    assert secrets.load_secret("api_key") == "sk-super-secret-123"
    assert secrets.keys_have_secret("api_key")
    # file exists and is readable JSON
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["api_key"] == "sk-super-secret-123"


def test_file_is_user_only(tmp_path, monkeypatch):
    if not hasattr(os, "chmod") or os.name == "nt":
        return  # permission checks are POSIX-only
    path = tmp_path / "secrets.json"
    monkeypatch.setattr(secrets, "SECRETS_FILE", path)
    secrets.save_secret("api_key", "x")
    mode = stat.S_IMODE(path.stat().st_mode)
    assert mode & 0o077 == 0  # no group/world bits


def test_never_writes_config(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    monkeypatch.setattr(secrets, "SECRETS_FILE", tmp_path / "secrets.json")
    monkeypatch.setattr("kinetic_sdk.cli.main.CONFIG_FILE", config)
    from kinetic_sdk.cli import main as cli_main

    cli_main.save_config("model", "gpt-4o")
    secrets.save_secret("api_key", "sk-leak")
    body = json.loads(config.read_text(encoding="utf-8"))
    assert "api_key" not in body
    assert "sk-leak" not in config.read_text(encoding="utf-8")


def test_delete(tmp_path, monkeypatch):
    path = tmp_path / "secrets.json"
    monkeypatch.setattr(secrets, "SECRETS_FILE", path)
    secrets.save_secret("api_key", "abc")
    assert secrets.delete_secret("api_key") is True
    assert secrets.load_secret("api_key") is None
    assert secrets.delete_secret("api_key") is False
