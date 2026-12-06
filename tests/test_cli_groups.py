"""Tests for the new CLI group commands: models / mcp / skills / logs."""

from __future__ import annotations

import argparse
import json

from kinetic_sdk.cli import main as cli_main


def _args(**kwargs):
    namespace = {"command": "x"}
    namespace.update(kwargs)
    return argparse.Namespace(**namespace)


def test_models_list_prints_current(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli_main, "CONFIG_FILE", tmp_path / "config.json")
    rc = cli_main.cmd_models(_args(models_action="list"))
    out = capsys.readouterr().out
    assert rc == 0
    assert "current model: gpt-4o" in out
    assert "gpt-4o-mini" in out


def test_models_set_persists_config(tmp_path, monkeypatch):
    config_file = tmp_path / "config.json"
    monkeypatch.setattr(cli_main, "CONFIG_FILE", config_file)
    rc = cli_main.cmd_models(_args(models_action="set", model_name="claude-3-5-sonnet"))
    assert rc == 0
    assert json.loads(config_file.read_text(encoding="utf-8"))["model"] == "claude-3-5-sonnet"


def test_models_set_missing_name(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli_main, "CONFIG_FILE", tmp_path / "config.json")
    rc = cli_main.cmd_models(_args(models_action="set", model_name=""))
    assert rc == 1
    assert "usage" in capsys.readouterr().err


def test_mcp_missing_config(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli_main, "PROJECT_DIR", tmp_path)
    rc = cli_main.cmd_mcp(_args(config=None))
    assert rc == 0
    assert "no mcp config" in capsys.readouterr().out


def test_mcp_lists_servers(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "mcp.json"
    cfg.write_text(
        json.dumps(
            {
                "servers": [
                    {"name": "unity", "command": "unity-mcp", "args": ["--x"], "env": {}},
                    {"name": "notes", "url": "https://example.com/sse", "headers": {}},
                ]
            }
        ),
        encoding="utf-8",
    )
    rc = cli_main.cmd_mcp(_args(config=str(cfg)))
    out = capsys.readouterr().out
    assert rc == 0
    assert "unity" in out and "notes" in out


def test_skills_lists_discovered(tmp_path, monkeypatch, capsys):
    skills_dir = tmp_path / "skills"
    (skills_dir / "web-search").mkdir(parents=True)
    (skills_dir / "web-search" / "SKILL.md").write_text(
        "---\nname: web-search\ndescription: Search the web for things\n---\nBody\n",
        encoding="utf-8",
    )
    rc = cli_main.cmd_skills(_args(path=str(skills_dir)))
    out = capsys.readouterr().out
    assert rc == 0
    assert "web-search" in out


def test_skills_missing_dir(tmp_path, monkeypatch, capsys):
    rc = cli_main.cmd_skills(_args(path=str(tmp_path / "nope")))
    assert rc == 1
    assert "not a directory" in capsys.readouterr().err


def test_logs_tails_jsonl(tmp_path, monkeypatch, capsys):
    log = tmp_path / "audit.jsonl"
    log.write_text(
        json.dumps({"event": "a", "n": 1}) + "\n" + json.dumps({"event": "b", "n": 2}) + "\n",
        encoding="utf-8",
    )
    rc = cli_main.cmd_logs(_args(path=str(log), lines=1))
    out = capsys.readouterr().out
    assert rc == 0
    assert '"n": 2' in out
    assert '"n": 1' not in out


def test_logs_missing_file(tmp_path, monkeypatch, capsys):
    rc = cli_main.cmd_logs(_args(path=str(tmp_path / "none.jsonl"), lines=5))
    assert rc == 0
    assert "no audit log" in capsys.readouterr().out
