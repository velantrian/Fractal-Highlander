"""Gateway permission-boundary forgery hardening.

Probed holes: "EXEC"/"shell"/unknown tools fell through to OK, a bare
string allowed_hosts/allow turned membership into substring approval,
receipts were mutable and hand-buildable with infinite expiry, JSON
hashing collided tuple/list and int/str keys, NaN budget/charge never
halted, manifest duplicates were last-wins and EXEC_FULL slipped past.
"""
import dataclasses
import math

import pytest

from core.gateway import (
    ApprovalReceipt, Gateway, ModelPolicy, SandboxPolicy, SecretRef,
    Session, SkillManifest,
)


def test_tool_gate_fails_closed_on_variants_and_unknown():
    gateway = Gateway(ModelPolicy(("flash-lite",)))
    session = gateway.open_session()
    for tool in ("EXEC", " exec", "exec\u200b", "shell", "write",
                 "network", "delete_all", "frobnicate", ""):
        assert gateway.run_tool(session.session_id, tool, {})["status"] == "HALT", tool
    assert gateway.run_tool(session.session_id, "read", {})["status"] == "OK"
    # Journal labels cannot forge lines.
    assert all("\n" not in entry for entry in session.journal)


def test_approval_receipt_immutable_and_validated():
    receipt = ApprovalReceipt.issue("exec", {"cmd": "ls"}, "s1", "velan", now=100)
    with pytest.raises(dataclasses.FrozenInstanceError):
        receipt.operation = "delete"
    with pytest.raises(ValueError):
        ApprovalReceipt("exec", "0" * 64, "s1", "mallory", math.inf)
    with pytest.raises(ValueError):
        ApprovalReceipt.issue("exec", {}, "s1", "velan", ttl_s=math.nan, now=100)
    with pytest.raises(ValueError):
        ApprovalReceipt.issue(" exec ", {}, "s1", "velan", now=100)
    with pytest.raises(ValueError):
        ApprovalReceipt.issue("\u0435xec", {}, "s1", "velan", now=100)  # Cyrillic е
    assert not receipt.valid_for("exec", {"cmd": "ls"}, "s1", now=math.nan)
    assert receipt.consume("exec", {"cmd": "ls"}, "s1", now=101)
    assert not receipt.consume("exec", {"cmd": "ls"}, "s1", now=102)


def test_args_hash_distinguishes_shapes():
    receipt = ApprovalReceipt.issue("exec", {"x": [1, 2]}, "s1", "velan", now=100)
    assert not receipt.valid_for("exec", {"x": (1, 2)}, "s1", now=101)
    with pytest.raises(ValueError):
        ApprovalReceipt.issue("exec", {1: "a"}, "s1", "velan", now=100)
    with pytest.raises(ValueError):
        ApprovalReceipt.issue("exec", {"x": math.nan}, "s1", "velan", now=100)
    with pytest.raises(ValueError):
        ApprovalReceipt.issue("exec", ["not-a-dict"], "s1", "velan", now=100)


def test_secret_ref_hosts_exact_not_substring():
    with pytest.raises(ValueError):
        SecretRef("key", "api.example.com")
    ref = SecretRef("key", ["API.Example.com"])
    assert ref.allowed_hosts == ("api.example.com",)
    assert ref.allows("api.example.com")
    assert not ref.allows("example")
    assert not ref.allows("api")
    assert not ref.allows("https://api.example.com")
    assert not ref.allows(None)


def test_model_policy_budget_nan_and_substring():
    with pytest.raises(ValueError):
        ModelPolicy("flash-lite")
    with pytest.raises(ValueError):
        ModelPolicy(("a",), budget_usd=math.nan)
    policy = ModelPolicy(("flash-lite",), budget_usd=1.0)
    assert policy.choose("flash", now=0) == "flash-lite"  # falls back, not substring grant
    with pytest.raises(ValueError):
        policy.charge(math.nan)
    with pytest.raises(ValueError):
        policy.charge(True)
    with pytest.raises(ValueError):
        policy.cooldown("flash-lite", -5, now=0)
    policy.charge(1.0)
    assert policy.choose("flash-lite", now=0) is None


def test_skill_manifest_duplicates_and_permission_variants():
    base = "name: x\nversion: 1\nprovenance: p\ntests: t\n"
    with pytest.raises(ValueError):
        SkillManifest.parse(base + "name: y\n")
    for perm in ("EXEC_FULL", "exec-full", "exec full", "*"):
        with pytest.raises(ValueError):
            SkillManifest.parse(base + f"permissions: {perm}\n")
    with pytest.raises(ValueError):
        SkillManifest("x", "1", "p", ("t",), ("exec_full",))
    manifest = SkillManifest.parse(base + "permissions: Read\n")
    assert manifest.permissions == ("read",)


def test_sandbox_and_session_bounds():
    with pytest.raises(ValueError):
        SandboxPolicy(cpu_seconds=-1)
    with pytest.raises(ValueError):
        SandboxPolicy(memory_mb=0)
    with pytest.raises(ValueError):
        SandboxPolicy(network="yes")
    session = Session("s1")
    with pytest.raises(ValueError):
        session.log("read\nFORGED")
    gateway = Gateway(ModelPolicy(("a",)))
    with pytest.raises(ValueError):
        gateway.branch(["unhashable"], "x")
    assert gateway.run_tool(["unhashable"], "read", {})["status"] == "HALT"
