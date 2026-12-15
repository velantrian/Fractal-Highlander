"""Settlement explain honesty + input gate (2026-12-15 autonomous pass).

Probed defects: explain_settlement returned basis_verified=True for an
empty proof, a CANCELLED audit, an unknown outcome, a proof list that did
not match episode_uuids, a forged decision_hash, and a None proof key
(None == None); a proof entry without attempt_proof_key crashed it with
KeyError. settle crashed with ValueError on a non-str episode uuid.
_validate_contained made one query per uuid.
"""
import hashlib
import json

import pytest

from core.settlement import (
    cancel_pending_settlement,
    decision_hash,
    explain_settlement,
    settle_unsettled_write,
)

SHA = hashlib.sha256(b"hi").hexdigest()


class _Res:
    def __init__(self, records):
        self.records = records


class _G:
    def __init__(self, fn):
        self.calls = []
        self._fn = fn
        self.driver = type("D", (), {
            "execute_query": lambda self_, q, **kw: self._run(q, kw)})()

    async def _run(self, q, kw):
        self.calls.append(q)
        return _Res(self._fn(q, kw))


def _att(**over):
    base = {"group_id": "g", "state": "SETTLED", "proof_key": SHA,
            "recorded": None, "since": "2026-01-01T00:00:00", "attempted": True,
            "settled": True, "audit": "a1", "dh": None, "rev": 0, "old_enough": True}
    base.update(over)
    return base


def _audit(**over):
    dh = decision_hash("chat", "k", "g", "contained", "alice", None, None, ["u1"])
    base = {"audit_id": "a1", "kind": "chat", "attempt_key": "k", "group_id": "g",
            "outcome": "contained", "status": "COMMITTED", "decided_by": "alice",
            "basis_kind": None, "evidence_ref": None, "episode_uuids": ["u1"],
            "decision_hash": dh,
            "link_proof": json.dumps([{"uuid": "u1",
                                       "basis": "content_fingerprint_after_attempt",
                                       "content_sha256": SHA,
                                       "attempt_proof_key": SHA}])}
    base.update(over)
    return base


def _world(audit, att):
    def fn(q, kw):
        if "properties" in q:
            return [{"a": audit}]
        if "Episodic {uuid" in q:
            return [{"g": "g", "c": "hi"}]
        if "Episodic {group_id" in q:
            return []
        if "FractalChatWriteAttempt" in q:
            return [att]
        return []
    return _G(fn)


@pytest.mark.asyncio
async def test_explain_committed_contained_basis_still_verifies():
    audit = _audit()
    out = await explain_settlement(_world(audit, _att(dh=audit["decision_hash"])),
                                   kind="chat", key="k")
    assert out["basis_verified"] is True
    assert out["audits"][0]["checks"] == [
        {"uuid": "u1", "basis": "content_fingerprint_after_attempt", "holds": True}]


@pytest.mark.asyncio
@pytest.mark.parametrize("audit_over,att_over", [
    ({"link_proof": "[]"}, {}),                                  # empty proof
    ({"status": "CANCELLED"}, {}),
    ({"status": "ISOLATING"}, {}),
    ({"outcome": "whatever"}, {}),
    ({"episode_uuids": ["OTHER"]}, {}),                          # proof != uuids
    ({"decision_hash": "forged"}, {}),
    ({"audit_id": "someone-else"}, {}),                          # not the settled audit
    ({}, {"settled": False, "state": "OPEN"}),                   # attempt not settled
    ({}, {"proof_key": None}),                                   # None proves nothing
    ({"link_proof": json.dumps([{"uuid": "u1",                   # missing proof key: no crash
                                 "basis": "content_fingerprint_after_attempt",
                                 "content_sha256": SHA}])}, {}),
    ({"link_proof": json.dumps([{"uuid": "u1", "basis": "recorded_uuid",
                                 "content_sha256": SHA}])}, {}),  # recorded is None
])
async def test_explain_unproven_basis_verifies_nothing(audit_over, att_over):
    audit = _audit(**audit_over)
    att = _att(dh=audit["decision_hash"], **att_over)
    out = await explain_settlement(_world(audit, att), kind="chat", key="k")
    assert out["basis_verified"] is False


@pytest.mark.asyncio
async def test_explain_no_write_committed_verifies_and_candidate_breaks_it():
    dh = decision_hash("chat", "k", "g", "no_write", "alice",
                       "operator_attestation", "ref-12345", [])
    audit = _audit(outcome="no_write", basis_kind="operator_attestation",
                   evidence_ref="ref-12345", episode_uuids=[],
                   decision_hash=dh, link_proof="[]")
    out = await explain_settlement(_world(audit, _att(dh=dh)), kind="chat", key="k")
    assert out["basis_verified"] is True
    # a provable candidate appearing later breaks the no_write basis
    def fn(q, kw):
        if "properties" in q:
            return [{"a": audit}]
        if "Episodic {group_id" in q:
            return [{"uuid": "u9", "content": "hi", "created_at": "2026-01-02"}]
        if "FractalChatWriteAttempt" in q:
            return [_att(dh=dh)]
        return []
    out = await explain_settlement(_G(fn), kind="chat", key="k")
    assert out["basis_verified"] is False


@pytest.mark.asyncio
async def test_settle_garbage_refused_before_any_query():
    g = _G(lambda q, kw: [])
    cases = [
        dict(episode_uuids=[123]),
        dict(episode_uuids=["u1", "u1"]),
        dict(episode_uuids=["u" * 201]),
        dict(episode_uuids=["u1"], evidence_ref=123),
        dict(episode_uuids=["u1"], basis_kind={"x": 1}),
        dict(episode_uuids=["u1"], group_id="g" * 257),
    ]
    for over in cases:
        kw = dict(kind="chat", key="k", group_id="g", outcome="contained",
                  decided_by="alice")
        kw.update(over)
        r = await settle_unsettled_write(g, **kw)
        assert r["settled"] is False and r["refused"] in (
            "bad_uuid_list", "bad_request", "group_required"), over
    assert g.calls == []
    r = await cancel_pending_settlement(g, kind="chat", key="k" * 501, cancelled_by="alice")
    assert r["refused"] == "bad_request" and g.calls == []
    out = await explain_settlement(g, kind="chat", key="k" * 501)
    assert out["refused"] == "bad_request" and g.calls == []


@pytest.mark.asyncio
async def test_validate_contained_batches_uuid_lookup():
    def fn(q, kw):
        if "RETURN x.group_id" in q:
            return [_att(state="OPEN", settled=False, audit=None, recorded="u1")]
        if "e.uuid IN $uuids" in q:
            return [{"u": u, "g": "g", "c": "hi", "ts": "2026-01-01"}
                    for u in kw["uuids"]]
        return []
    g = _G(fn)
    r = await settle_unsettled_write(
        g, kind="chat", key="k", group_id="g", outcome="contained",
        decided_by="alice", episode_uuids=["u1", "u2", "u3"])
    assert r["refused"] == "list_mismatch"  # recorded uuid is exactly [u1]
    assert sum("e.uuid IN $uuids" in q for q in g.calls) == 1
    assert len(g.calls) == 2  # attempt load + one batched lookup
