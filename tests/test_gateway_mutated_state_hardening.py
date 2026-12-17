"""Gateway mutated-state hardening (2026-12-15 23:39 pass).

Frozen dataclasses are not a proof: object.__setattr__ mutates them
after construction, and every gateway check trusted construction-time
validation forever. Probed holes: a SecretRef whose allowed_hosts was
mutated back to a bare string approved substring hosts ("example",
"api") and masked() echoed an invisible-glyph name; an
ApprovalReceipt mutated to expires_at=inf stayed valid forever, a
string expiry crashed valid_for, and a mutated invisible approver
still attested; a SandboxPolicy mutated to enabled=False /
network="yes-please" still attested OK; a SkillManifest mutated to
permissions=("exec_full",) read as the reviewed skill. Fix: revalidate
at use (valid_for / allows / masked / check_tool / manifest.validate).
"""
import math

import pytest

from core.gateway import (
    ApprovalReceipt, Gateway, ModelPolicy, SandboxPolicy, SecretRef,
    SkillManifest,
)


def _receipt():
    return ApprovalReceipt.issue(
        "exec", {"a": 1}, "s1", "velan", ttl_s=60, now=1000)


def test_mutated_secret_ref_hosts_not_substring():
    ref = SecretRef("api_key", ("api.example.com",))
    assert ref.allows("api.example.com") is True
    object.__setattr__(ref, "allowed_hosts", "api.example.com")
    assert ref.allows("example") is False
    assert ref.allows("api") is False
    assert ref.allows("api.example.com") is False  # state invalid: HALT
    object.__setattr__(ref, "allowed_hosts", ("api.example.com", "bad host"))
    assert ref.allows("api.example.com") is False


def test_mutated_secret_ref_name_not_echoed():
    ref = SecretRef("api_key", ("api.example.com",))
    object.__setattr__(ref, "name", "api\u200bkey")
    assert ref.masked() == "secret://invalid (value hidden)"


@pytest.mark.parametrize("field,value", [
    ("expires_at", math.inf),
    ("expires_at", math.nan),
    ("expires_at", "never"),
    ("approver", "velan\u200b"),
    ("operation", "exec\u200b"),
    ("session_id", "s1\u200b"),
    ("args_hash", "Z" * 64),
    ("revoked", "no"),
    ("used", 0),
])
def test_mutated_receipt_fails_closed(field, value):
    receipt = _receipt()
    object.__setattr__(receipt, field, value)
    # No crash, no attestation -- even far in the future for inf.
    assert receipt.valid_for("exec", {"a": 1}, "s1", now=1001) is False
    assert receipt.valid_for("exec", {"a": 1}, "s1", now=10 ** 12) is False
    assert receipt.consume("exec", {"a": 1}, "s1", now=1001) is False


def test_unmutated_receipt_still_valid_and_single_use():
    receipt = _receipt()
    assert receipt.consume("exec", {"a": 1}, "s1", now=1001) is True
    assert receipt.consume("exec", {"a": 1}, "s1", now=1002) is False


@pytest.mark.parametrize("field,value", [
    ("enabled", False),
    ("network", "yes-please"),
    ("read_only_corpus", "yes"),
    ("cpu_seconds", 0),
    ("memory_mb", "lots"),
])
def test_mutated_sandbox_halts(field, value):
    sandbox = SandboxPolicy()
    object.__setattr__(sandbox, field, value)
    result = sandbox.check_tool("read", None, {}, "s1")
    assert result == {"status": "HALT", "reason": "invalid sandbox state"}


def test_gateway_mutated_sandbox_network_halts():
    gateway = Gateway(ModelPolicy(("flash",)))
    session = gateway.open_session()
    object.__setattr__(gateway.sandbox, "network", True)
    # network=True is a legal bool state: attested honestly, not hidden.
    assert gateway.run_tool(session.session_id, "read", {}) == {
        "status": "OK", "sandbox": True, "network": True}
    object.__setattr__(gateway.sandbox, "enabled", False)
    assert gateway.run_tool(
        session.session_id, "read", {})["status"] == "HALT"


def test_mutated_manifest_revalidate():
    manifest = SkillManifest("x", "1", "prov", ("t1",), ("read",))
    assert manifest.validate() is manifest
    object.__setattr__(manifest, "permissions", ("exec_full",))
    with pytest.raises(ValueError):
        manifest.validate()
    object.__setattr__(manifest, "permissions", ("read",))
    object.__setattr__(manifest, "provenance", "prov\u200b")
    with pytest.raises(ValueError):
        manifest.validate()
