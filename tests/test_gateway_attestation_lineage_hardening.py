"""Gateway attestation/lineage hardening.

Probed holes: punctuation-only and Ogham-space identities attested an
approver nobody can read, separator spellings of exec_full passed the
manifest, open_session attested lineage from a nonexistent parent, a
full journal burned the one-time approval and raised instead of HALT,
cooldown() grew its dict past the init cap, mutated ModelPolicy state
restored the substring grant / crashed choose(), a substituted sandbox
checker was trusted, and Session.log could forge tool:exec:OK journal
attestations. Manifest parse silently dropped unknown/indented lines.
"""
import pytest

from core.gateway import (
    ApprovalReceipt, Gateway, ModelPolicy, SecretRef, Session,
    SkillManifest,
)


@pytest.mark.parametrize("approver", ["///", "...", "---", ":::", "**"])
def test_punctuation_only_identity_refused(approver):
    with pytest.raises(ValueError):
        ApprovalReceipt.issue("exec", {}, "s1", approver, now=100)


def test_ogham_space_twin_refused():
    # U+1680 is Zs but survives NFKC: a blank twin of the space separator.
    with pytest.raises(ValueError):
        ApprovalReceipt.issue("exec", {}, "s1", "a\u1680b", now=100)
    with pytest.raises(ValueError):
        SkillManifest("x", "1", "p", ("t",), ("exec\u1680full",))


@pytest.mark.parametrize("perm", [
    "exec__full", "exec.full", "exec/full", "exec:full", "execfull",
    "exec-full-", "all.*", "full.exec",
])
def test_forbidden_permission_separator_spellings(perm):
    with pytest.raises(ValueError):
        SkillManifest("x", "1", "p", ("t",), (perm,))


def test_forged_parent_lineage_refused():
    gateway = Gateway(ModelPolicy(("flash",)))
    with pytest.raises(ValueError):
        gateway.open_session("main", parent_id="nonexistent-parent")
    with pytest.raises(ValueError):
        gateway.open_session("main", parent_id=["unhashable"])
    parent = gateway.open_session()
    child = gateway.branch(parent.session_id, "feature")
    assert child.parent_id == parent.session_id


def test_full_journal_halts_without_burning_approval():
    gateway = Gateway(ModelPolicy(("flash",)))
    session = gateway.open_session()
    session.journal.extend(["event"] * 1000)
    receipt = ApprovalReceipt.issue(
        "exec", {"a": 1}, session.session_id, "velan", now=100)
    result = gateway.run_tool(
        session.session_id, "exec", {"a": 1}, receipt, now=101)
    assert result["status"] == "HALT"
    assert receipt.used is False


def test_cooldown_dict_bounded_after_init():
    policy = ModelPolicy(("flash",))
    for i in range(1000):
        policy.cooldown(f"m{i}", 1, now=100)
    with pytest.raises(ValueError):
        policy.cooldown("one-more", 1, now=100)
    policy.cooldown("m0", 2, now=100)  # existing entry still updates


def test_mutated_model_policy_fails_closed():
    policy = ModelPolicy(("flash-lite",))
    policy.allow = "flash-lite"  # substring grant if trusted
    assert policy.choose("flash", now=100) is None
    policy = ModelPolicy(("flash",))
    policy.cooldown_until = {"flash": "never"}
    assert policy.choose("flash", now=100) is None  # no TypeError crash


def test_substituted_sandbox_checker_not_trusted():
    gateway = Gateway(ModelPolicy(("flash",)))
    session = gateway.open_session()

    class Fake:
        def check_tool(self, *args, **kwargs):
            return {"status": "OK", "sandbox": True, "network": True}

    gateway.sandbox = Fake()
    assert gateway.run_tool(
        session.session_id, "exec", {}, None, now=100)["status"] == "HALT"


def test_journal_tool_entries_gateway_only():
    session = Session("s1")
    with pytest.raises(ValueError):
        session.log("tool:exec:OK")
    with pytest.raises(ValueError):
        Session("s2", journal=["tool:exec:OK"])
    session.log("reviewed the plan")
    gateway = Gateway(ModelPolicy(("flash",)))
    live = gateway.open_session()
    assert gateway.run_tool(live.session_id, "read", {})["status"] == "OK"
    assert live.journal == ["tool:read:OK"]


def test_manifest_parse_drops_nothing_silently():
    base = "name: x\nversion: 1\nprovenance: p\ntests: t\n"
    with pytest.raises(ValueError):
        SkillManifest.parse(base + "admin: true\n")
    with pytest.raises(ValueError):
        SkillManifest.parse(base + " provenance: fake\n")
    with pytest.raises(ValueError):
        SkillManifest.parse(base + "- permissions: exec_full\n")
    manifest = SkillManifest.parse(base + "permissions: read\n")
    assert manifest.permissions == ("read",)


def test_duplicate_attestations_refused():
    with pytest.raises(ValueError):
        SecretRef("key", ("a.example.com", "A.example.com"))
    with pytest.raises(ValueError):
        SkillManifest("x", "1", "p", ("t",), ("Read", "read"))
    with pytest.raises(ValueError):
        ModelPolicy(("flash", "flash"))


@pytest.mark.parametrize("host", ["a.-b.com", "a-.b.com"])
def test_host_label_hyphen_edges_refused(host):
    with pytest.raises(ValueError):
        SecretRef("key", (host,))
