"""explain_settlement corrupt-audit hardening (2026-12-17 probe).

Docstring promised "Corrupt audits never crash this read-only path", but
driver-supplied audit values were compared before exact-type checks:
hostile __eq__ on basis_kind/audit_id/decision_hash/outcome/group_id and
hostile __str__ on echoed timestamps escaped KeyboardInterrupt+secret,
and mixed-type proof uuids crashed sorted(). Probe HOLES=8/11 -> 0/11.
The two raw isinstance(evidence_ref) sites in settle (already behind
_clean_label exact-str cleaning) became type-is checks.
"""
import hashlib
import json

import pytest

from core.settlement import decision_hash, explain_settlement

SHA = hashlib.sha256(b"hi").hexdigest()
SECRET = "SECRET-SETTLEMENT-EXPLAIN"


class HostileEq:
    def __eq__(self, other):
        raise KeyboardInterrupt(SECRET)

    __hash__ = object.__hash__


class HostileStr:
    def __str__(self):
        raise KeyboardInterrupt(SECRET)


class _Res:
    def __init__(self, records):
        self.records = records


class _G:
    def __init__(self, audit, att):
        self.driver = type("D", (), {
            "execute_query": lambda s, q, **kw: self._run(q, kw)})()
        self._audit, self._att = audit, att

    async def _run(self, q, kw):
        if "properties" in q:
            return _Res([{"a": self._audit}])
        if "Episodic {uuid" in q:
            return _Res([{"g": "g", "c": "hi"}])
        if "Episodic {group_id" in q:
            return _Res([])
        if "FractalChatWriteAttempt" in q:
            return _Res([self._att])
        return _Res([])


def _world(outcome="contained", **over):
    uuids = ["u1"] if outcome == "contained" else []
    dh = decision_hash("chat", "k", "g", outcome, "alice",
                       "operator_attestation" if outcome == "no_write" else None,
                       "ticket-123456" if outcome == "no_write" else None, uuids)
    audit = {"audit_id": "a1", "kind": "chat", "attempt_key": "k", "group_id": "g",
             "outcome": outcome, "status": "COMMITTED", "decided_by": "alice",
             "basis_kind": "operator_attestation" if outcome == "no_write" else None,
             "evidence_ref": "ticket-123456" if outcome == "no_write" else None,
             "episode_uuids": uuids, "decision_hash": dh,
             "link_proof": json.dumps([{"uuid": "u1",
                                         "basis": "content_fingerprint_after_attempt",
                                         "content_sha256": SHA,
                                         "attempt_proof_key": SHA}])
             if outcome == "contained" else "[]"}
    audit.update(over)
    att = {"group_id": "g", "state": "SETTLED", "proof_key": SHA, "recorded": None,
           "since": "2026-01-01T00:00:00", "attempted": True, "settled": True,
           "audit": "a1", "dh": dh, "rev": 0, "old_enough": True}
    return _G(audit, att)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["contained", "no_write"])
async def test_honest_audit_still_verifies(outcome):
    out = await explain_settlement(_world(outcome), kind="chat", key="k")
    assert out["basis_verified"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("field", [
    "audit_id", "decision_hash", "group_id", "outcome",
])
async def test_hostile_eq_audit_never_crashes_nor_verifies(field):
    # Constructed inside: pytest comparing hostile param values would
    # trip __eq__ itself before the code under test runs.
    world = _world()
    world._audit[field] = HostileEq()
    out = await explain_settlement(world, kind="chat", key="k")
    assert out["basis_verified"] is False
    assert SECRET not in json.dumps(out, default=str)


@pytest.mark.asyncio
async def test_hostile_basis_kind_never_crashes_nor_verifies():
    out = await explain_settlement(
        _world("no_write", basis_kind=HostileEq()), kind="chat", key="k")
    assert out["basis_verified"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["created_at", "committed_at", "cancelled_at"])
async def test_hostile_timestamp_echo_degrades_to_none(field):
    out = await explain_settlement(
        _world(**{field: HostileStr()}), kind="chat", key="k")
    assert out["audits"][0][field] is None
    assert out["basis_verified"] is True  # timestamp is echo, not basis


@pytest.mark.asyncio
async def test_mixed_type_proof_uuids_never_crash_nor_verify():
    proof = json.dumps([
        {"uuid": 1, "basis": "recorded_uuid", "content_sha256": SHA},
        {"uuid": "u1", "basis": "recorded_uuid", "content_sha256": SHA}])
    out = await explain_settlement(
        _world(link_proof=proof, episode_uuids=["u1", "u2"]),
        kind="chat", key="k")
    assert out["basis_verified"] is False
    assert {"proof_covers_episode_uuids": False} in out["audits"][0]["checks"]
