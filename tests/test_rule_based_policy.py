"""Tests for the rule-based permission policy and its matching helpers."""

from __future__ import annotations

from kinetic_sdk.security import (
    PermissionDecision,
    PermissivePolicy,
    PolicyRule,
    RuleBasedPolicy,
)
from kinetic_sdk.security.policy import (
    _first_match,
    _input_domain,
    _matches_pattern,
    _path_matches_prefix,
)

# --- RuleBasedPolicy.check ----------------------------------------------------

def test_rule_matches_tool_name_and_path_prefix():
    rule = PolicyRule(
        tool_name="file",
        path_prefix="/workspace",
        decision=PermissionDecision(allowed=True, reason="inside workspace"),
    )
    policy = RuleBasedPolicy([rule])
    ok = policy.check("file", {"path": "/workspace/notes.txt"})
    assert ok.allowed and ok.requires_confirmation is False
    # different tool -> falls through to default deny
    md = policy.check("terminal", {"path": "/workspace/notes.txt"})
    assert not md.allowed and md.reason == "no policy rule matched"
    # path outside the prefix -> deny
    out = policy.check("file", {"path": "/etc/passwd"})
    assert not out.allowed


def test_rule_needs_all_selectors_to_match():
    rule = PolicyRule(
        tool_name="terminal",
        command_pattern=r"\brm\b",
        decision=PermissionDecision(allowed=True, reason="rm allowed"),
    )
    policy = RuleBasedPolicy([rule])
    assert policy.check("terminal", {"command": "rm -rf /tmp/a"}).allowed
    # command without rm -> no match
    assert not policy.check("terminal", {"command": "ls"}).allowed
    # non-string command -> selector does not match (never crashes)
    assert not policy.check("terminal", {"command": 42}).allowed


def test_rule_with_domain_pattern_via_url_and_domain():
    rule = PolicyRule(
        domain_pattern=r"trusted\.example\.com$",
        decision=PermissionDecision(allowed=True, reason="trusted host"),
    )
    policy = RuleBasedPolicy([rule])
    assert policy.check("web", {"url": "https://trusted.example.com/x"}).allowed
    assert policy.check("web", {"domain": "trusted.example.com"}).allowed
    assert not policy.check("web", {"url": "https://evil.example.com/x"}).allowed
    # no domain/url at all -> no match, default deny
    assert not policy.check("web", {"path": "/x"}).allowed


def test_first_matching_rule_wins():
    deny = PermissionDecision(allowed=False, reason="deny all")
    policy = RuleBasedPolicy([
        PolicyRule(command_pattern="git", decision=PermissionDecision(allowed=False, reason="block git")),
        PolicyRule(decision=PermissionDecision(allowed=True, reason="catch-all")),
    ], default_decision=deny)
    assert not policy.check("terminal", {"command": "git push"}).allowed
    assert policy.check("terminal", {"command": "ls"}).allowed


def test_no_rule_matches_returns_default_decision():
    policy = RuleBasedPolicy(
        [PolicyRule(tool_name="file", decision=PermissionDecision(allowed=True))],
        default_decision=PermissionDecision(allowed=False, reason="denied by default"),
    )
    result = policy.check("terminal", {})
    assert not result.allowed
    assert result.reason == "denied by default"


def test_returned_decision_is_a_copy_of_the_rule():
    rule = PolicyRule(decision=PermissionDecision(allowed=True))
    policy = RuleBasedPolicy([rule])
    first = policy.check("any", {})
    first.reason = "mutated by caller"
    # mutating the returned decision must not poison the reusable rule
    second = policy.check("any", {})
    assert second.reason == rule.decision.reason
    assert second.allowed is True


def test_policy_rule_default_decision_is_deny():
    rule = PolicyRule()
    assert rule.decision.allowed is False


def test_permissive_policy_allows_everything():
    assert PermissivePolicy().check("git", {"force": True}).allowed


# --- matching helpers ---------------------------------------------------------

def test_input_domain_from_domain_and_url():
    assert _input_domain({"domain": "a.com"}) == "a.com"
    assert _input_domain({"url": "https://a.com/path"}) == "a.com"
    assert _input_domain({"url": "a.com"}) == "a.com"  # bare host
    assert _input_domain({"url": ""}) is None
    assert _input_domain({"url": "https:///missing"}) is None  # no hostname
    assert _input_domain({"domain": ""}) is None


def test_matches_pattern_regex_and_substring_fallback():
    assert _matches_pattern(r"\badmin\b", "a admin user") is True
    assert _matches_pattern("[invalid", "contains [invalid literally") is True
    assert _matches_pattern("[invalid", "no match here") is False
    assert _matches_pattern("never", "no such word") is False


def test_first_match_valid_and_invalid_patterns():
    text = "git push --force"
    assert _first_match(["--force"], text) == "--force"
    # invalid regex whose literal IS present falls back to substring
    assert _first_match(["[", "--force"], text) == "--force"
    assert _first_match(["[a"], "x [a y") == "[a"  # invalid regex -> literal substring hit
    assert _first_match(["nope"], text) is None
    assert _first_match([], text) is None


def test_path_prefix_absolute_vs_relative_and_double_slash():
    assert _path_matches_prefix("/workspace/a", "workspace") is False
    assert _path_matches_prefix("a/b", "/workspace") is False
    assert _path_matches_prefix("a/../b", "b") is True
    # posixpath.normpath preserves //; the policy normalises it to one slash
    assert _path_matches_prefix("//workspace/a", "/workspace") is True
    assert _path_matches_prefix("/a", "//b") is False
