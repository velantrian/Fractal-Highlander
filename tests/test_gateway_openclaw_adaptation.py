import time, pytest
from core.gateway import *

def test_approval_exact_binding_and_revoke():
    r=ApprovalReceipt.issue("send_external",{"to":"a@x","n":1},"s1","velan",now=100)
    assert r.valid_for("send_external",{"n":1,"to":"a@x"},"s1",now=101)
    assert not r.valid_for("send_external",{"to":"b@x","n":1},"s1",now=101)
    assert not r.valid_for("send_external",{"to":"a@x","n":1},"s2",now=101)
    assert not r.valid_for("send_external",{"to":"a@x","n":1},"s1",now=99999)
    r.revoke(); assert not r.valid_for("send_external",{"to":"a@x","n":1},"s1",now=101)

def test_secret_ref_never_exposes_value():
    s=SecretRef("gemini_key",("generativelanguage.googleapis.com",))
    assert "hidden" in s.masked() and s.allows("generativelanguage.googleapis.com")
    assert not s.allows("evil.example") and not hasattr(s,"value")

def test_model_policy_budget_halt_and_cooldown():
    p=ModelPolicy(("flash-lite","nemotron-free"),budget_usd=1.0)
    assert p.choose("flash-lite",now=0)=="flash-lite"
    p.cooldown("flash-lite",60,now=0); assert p.choose("flash-lite",now=1)=="nemotron-free"
    p.charge(1.0); assert p.choose("nemotron-free",now=100) is None
    assert p.choose("unknown-model",now=100) is None

def test_skill_manifest_requires_provenance_tests_no_exec_full():
    m=SkillManifest.parse("name: audit\nversion: 1.0\nprovenance: velan 2026-12-15\ntests: test_a, test_b\npermissions: read\n")
    assert m.tests==("test_a","test_b")
    with pytest.raises(ValueError): SkillManifest.parse("name: x\nversion: 1\ntests: t\n")
    with pytest.raises(ValueError): SkillManifest.parse("name: x\nversion: 1\nprovenance: p\ntests: t\npermissions: exec_full\n")

def test_sandbox_default_on_cannot_disable():
    assert SandboxPolicy().enabled and not SandboxPolicy().network
    with pytest.raises(ValueError): SandboxPolicy(enabled=False)

def test_gateway_branch_and_tool_halt():
    g=Gateway(ModelPolicy(("flash-lite",)))
    s=g.open_session(); b=g.branch(s.session_id,"experiment")
    assert b.parent_id==s.session_id
    assert g.run_tool(s.session_id,"exec",{"cmd":"ls"})["status"]=="HALT"
    r=ApprovalReceipt.issue("exec",{"cmd":"ls"},s.session_id,"velan")
    assert g.run_tool(s.session_id,"exec",{"cmd":"ls"},r)["status"]=="OK"
    assert g.run_tool(s.session_id,"read",{"path":"x"})["status"]=="OK"
    assert g.run_tool("nope","read",{})["status"]=="HALT"
