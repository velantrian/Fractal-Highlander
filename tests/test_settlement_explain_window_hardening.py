"""Settlement explain window honesty (2026-12-16 autonomous pass).

Probed defect: explain_settlement fetched the OLDEST 51 audits
(ORDER BY created_at LIMIT 51) and examined only the first 50. When 50
older CANCELLED audits preceded the audit the settled attempt actually
points at, the decisive audit fell outside the examined window and
basis_verified came back False -- a false "basis disproven" for a basis
that was never looked at (audits_truncated was set, but the decisive
audit itself was absent from the list). Same probe-depth class as the
L1/L2/L3 partial-context fixes: the pointed-at record must be examined
regardless of how much older history precedes it.
"""
import hashlib
import json

import pytest

from core.settlement import decision_hash, explain_settlement

SHA = hashlib.sha256(b"hi").hexdigest()
DH = decision_hash("chat", "k", "g", "contained", "alice", None, None, ["u1"])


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
        self.calls.append((q, kw))
        return _Res(self._fn(q, kw))


def _valid(**over):
    base = {"audit_id": "a-valid", "kind": "chat", "attempt_key": "k",
            "group_id": "g", "outcome": "contained", "status": "COMMITTED",
            "decided_by": "alice", "basis_kind": None, "evidence_ref": None,
            "episode_uuids": ["u1"], "decision_hash": DH,
            "link_proof": json.dumps([{
                "uuid": "u1", "basis": "content_fingerprint_after_attempt",
                "content_sha256": SHA, "attempt_proof_key": SHA}])}
    base.update(over)
    return base


def _att(**over):
    base = {"group_id": "g", "state": "SETTLED", "proof_key": SHA,
            "recorded": None, "since": "2026-01-01T00:00:00",
            "attempted": True, "settled": True, "audit": "a-valid",
            "dh": DH, "rev": 0, "old_enough": True}
    base.update(over)
    return base


def _world(window_rows, pointed_rows=None):
    """window_rows: what the ORDER BY ... LIMIT 51 query returns.
    pointed_rows: what a targeted audit_id lookup returns (None = the
    fake does not distinguish, window rows answer everything)."""
    def fn(q, kw):
        if "properties" in q:
            if pointed_rows is not None and kw.get("aid") is not None:
                return pointed_rows
            return window_rows
        if "Episodic {uuid" in q:
            return [{"g": "g", "c": "hi"}]
        if "FractalChatWriteAttempt" in q:
            return [_att()]
        return []
    return _G(fn)


@pytest.mark.asyncio
async def test_decisive_audit_as_51st_row_still_verifies():
    old = [{"a": _valid(audit_id=f"old{i}", status="CANCELLED")}
           for i in range(50)]
    out = await explain_settlement(_world(old + [{"a": _valid()}]),
                                   kind="chat", key="k")
    assert out["basis_verified"] is True
    assert out.get("audits_truncated") is True
    assert any(a.get("audit_id") == "a-valid" for a in out["audits"])


@pytest.mark.asyncio
async def test_decisive_audit_beyond_window_fetched_by_pointer():
    # 60 older audits: even the 51-row probe window never sees a-valid.
    old = [{"a": _valid(audit_id=f"old{i}", status="CANCELLED")}
           for i in range(51)]
    g = _world(old, pointed_rows=[{"a": _valid()}])
    out = await explain_settlement(g, kind="chat", key="k")
    assert out["basis_verified"] is True
    assert out.get("audits_truncated") is True
    assert any(a.get("audit_id") == "a-valid" for a in out["audits"])
    assert any(kw.get("aid") == "a-valid" for _, kw in g.calls)


@pytest.mark.asyncio
async def test_missing_decisive_audit_still_verifies_nothing():
    old = [{"a": _valid(audit_id=f"old{i}", status="CANCELLED")}
           for i in range(51)]
    out = await explain_settlement(_world(old, pointed_rows=[]),
                                   kind="chat", key="k")
    assert out["basis_verified"] is False
    assert out.get("audits_truncated") is True


@pytest.mark.asyncio
async def test_forged_decisive_audit_beyond_window_still_fails():
    old = [{"a": _valid(audit_id=f"old{i}", status="CANCELLED")}
           for i in range(51)]
    forged = _valid(decision_hash="forged")
    out = await explain_settlement(_world(old, pointed_rows=[{"a": forged}]),
                                   kind="chat", key="k")
    assert out["basis_verified"] is False


@pytest.mark.asyncio
async def test_small_history_unchanged_no_extra_lookup():
    g = _world([{"a": _valid()}], pointed_rows=[])
    out = await explain_settlement(g, kind="chat", key="k")
    assert out["basis_verified"] is True
    assert "audits_truncated" not in out
    assert not any(kw.get("aid") is not None for _, kw in g.calls)
