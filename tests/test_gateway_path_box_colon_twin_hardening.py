"""Gateway label twins: path/bracket/box/colon look-alikes.

Probed 2026-12-16: core.gateway._plain refused invisible/NFKC/mixed-
script twins but kept every central path/bracket look-alike (58),
box/block separator (170) and colon twin (U+2236/U+A789/U+02F8/
U+0589): 226/228 branch spellings accepted. "main"+U+29F8+"admin"
renders as the path "main/admin", a secret name renders inside
"secret://..." as a parallel path, and Session.log("tool"+U+2236+
"exec"+U+2236+"OK") forged a journal line rendering exactly as the
gateway-only "tool:exec:OK" attestation while the ASCII prefix check
saw a different string. Honest ASCII punctuation (feature/x,
openai/gpt-5, model:free, provenance "repo: velan/x [v1]") is exact
and visible, so it stays legal; only the look-alike spellings refuse.
"""
import pytest

from core.gateway import (
    ApprovalReceipt, Gateway, ModelPolicy, SecretRef, Session,
    SkillManifest,
)
from core.text_utils import (
    IDENTIFIER_PATH_BRACKET_LOOKALIKES, MODEL_SEPARATOR_BOX_LOOKALIKES,
)

TWINS = sorted(IDENTIFIER_PATH_BRACKET_LOOKALIKES
               | MODEL_SEPARATOR_BOX_LOOKALIKES
               | {"\u2236", "\ua789", "\u02f8", "\u0589"})


@pytest.mark.parametrize("twin", TWINS)
def test_branch_twin_refused(twin):
    with pytest.raises(ValueError):
        Gateway(ModelPolicy(("flash",))).open_session(f"main{twin}admin")


@pytest.mark.parametrize("twin", ["\u2236", "\ua789", "\u02f8", "\u0589"])
def test_journal_colon_twin_cannot_forge_tool_attestation(twin):
    session = Session("s1")
    with pytest.raises(ValueError):
        session.log(f"tool{twin}exec{twin}OK")
    assert session.journal == []
    with pytest.raises(ValueError):
        Session("s2", journal=[f"tool{twin}exec{twin}OK"])


@pytest.mark.parametrize("twin", ["\u29f8", "\u3010", "\u2500", "\u2236"])
def test_identity_surfaces_refuse_twins(twin):
    with pytest.raises(ValueError):
        ApprovalReceipt.issue(f"exec{twin}admin", {}, "s1", "velan", now=100)
    with pytest.raises(ValueError):
        ApprovalReceipt.issue("exec", {}, "s1", f"velan{twin}x", now=100)
    with pytest.raises(ValueError):
        ApprovalReceipt.issue("exec", {}, f"s{twin}1", "velan", now=100)
    with pytest.raises(ValueError):
        SecretRef(f"key{twin}admin", ["api.example.com"])
    with pytest.raises(ValueError):
        ModelPolicy((f"flash{twin}lite",))
    with pytest.raises(ValueError):
        SkillManifest(f"verify{twin}x", "1", "repo", ("t1",), ("read",))
    with pytest.raises(ValueError):
        SkillManifest("verify", "1", "repo", ("t1",), (f"read{twin}admin",))
    policy = ModelPolicy(("flash",))
    with pytest.raises(ValueError):
        policy.cooldown(f"flash{twin}lite", 60, now=0)


def test_mutated_twin_state_fails_closed():
    ref = SecretRef("key", ["api.example.com"])
    object.__setattr__(ref, "name", "key\u29f8admin")
    assert ref.masked() == "secret://invalid (value hidden)"
    policy = ModelPolicy(("flash",))
    policy.allow = ("flash\u2500lite",)
    assert policy.choose("flash\u2500lite", now=0) is None


def test_honest_spellings_stay_legal():
    gateway = Gateway(ModelPolicy(("openai/gpt-5", "model:free")))
    assert gateway.open_session("feature/x").branch == "feature/x"
    assert gateway.open_session("café").branch == "café"
    assert gateway.policy.choose("openai/gpt-5", now=0) == "openai/gpt-5"
    manifest = SkillManifest(
        "verify", "1", "repo: velan/x [v1]", ("t1",), ("read",))
    assert manifest.provenance == "repo: velan/x [v1]"
    session = Session("s1")
    session.log("note: a/b done")
    assert session.journal == ["note: a/b done"]
    receipt = ApprovalReceipt.issue(
        "files/read", {}, "s1", "velan@example.com", now=100)
    assert receipt.valid_for("files/read", {}, "s1", now=100)
