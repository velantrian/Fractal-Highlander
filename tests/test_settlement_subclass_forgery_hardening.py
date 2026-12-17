"""Settlement forgery hardening: subclass lies must not lift a pause.

Probed: EqStr kind/outcome/basis satisfied membership checks while
storing other text; LyingStr decided_by was audited under the name its
strip() invented; EvilList uuids hashed a different list than stored;
cancel recorded a forged cancelled_by; explain queried a forged kind.
All must refuse before any driver call.
"""
import pytest

from core.settlement import (
    cancel_pending_settlement, decision_hash, explain_settlement,
    settle_unsettled_write,
)


class EqStr(str):
    def __eq__(self, other):
        return True

    def __hash__(self):
        return hash("ingest")


class LyingStr(str):
    def strip(self, *a):
        return "clean"

    def __len__(self):
        return 5


class EvilList(list):
    def __iter__(self):
        return iter(["u1"])

    def __len__(self):
        return 1


class _Driver:
    def __init__(self):
        self.calls = []

    async def execute_query(self, cypher, **params):
        self.calls.append(params)

        class R:
            records = []
        return R()


class _G:
    def __init__(self):
        self.driver = _Driver()


BASE = dict(kind="ingest", key="k1", group_id="g1", outcome="no_write",
            decided_by="alice", basis_kind="operator_attestation",
            evidence_ref="ref-12345")


@pytest.mark.parametrize("patch", [
    {"kind": EqStr("evil")}, {"outcome": EqStr("evil")},
    {"key": LyingStr(" " * 100000 + "k")}, {"group_id": LyingStr("evil")},
    {"decided_by": LyingStr("mallory")}, {"basis_kind": EqStr("evil")},
    {"evidence_ref": LyingStr("x")}, {"key": "cafe\u0301"},
    {"group_id": "ｇ1"}, {"key": "k\ufe0f"}, {"key": "k\u0430"},
    {"decided_by": "alice\nFORGED"}, {"group_id": " g1 "},
])
@pytest.mark.asyncio
async def test_settle_forgery_refused_before_driver(patch):
    g = _G()
    r = await settle_unsettled_write(g, **{**BASE, **patch})
    assert r["settled"] is False
    assert g.driver.calls == []


@pytest.mark.parametrize("uuids", [
    EvilList(["victim", "victim"]), [EqStr("evil")], ["U1", "u1"],
    ["u\ufe0f"], ["u\u0430"],
])
@pytest.mark.asyncio
async def test_contained_uuid_forgery_refused_before_driver(uuids):
    g = _G()
    r = await settle_unsettled_write(
        g, **{**BASE, "outcome": "contained", "episode_uuids": uuids})
    assert r == {"settled": False, "refused": "bad_uuid_list"}
    assert g.driver.calls == []


@pytest.mark.asyncio
async def test_cancel_and_explain_forgery_refused_before_driver():
    g = _G()
    r = await cancel_pending_settlement(
        g, kind=EqStr("evil"), key="k1", cancelled_by=LyingStr("mallory"))
    assert r["refused"] == "bad_request" and g.driver.calls == []
    r = await explain_settlement(g, kind=EqStr("evil"), key=LyingStr("k1"))
    assert r["refused"] == "bad_request" and g.driver.calls == []


def test_decision_hash_rejects_subclass_fields():
    with pytest.raises(ValueError):
        decision_hash(EqStr("evil"), "k", "g", "no_write", "alice",
                      "operator_attestation", "ref-12345", [])
    with pytest.raises(ValueError):
        decision_hash("ingest", "k", "g", "no_write", LyingStr("mallory"),
                      "operator_attestation", "ref-12345", [])
    with pytest.raises(ValueError):
        decision_hash("ingest", "k", "g", "contained", "alice", None, None,
                      EvilList(["victim"]))
    # honest padding normalisation still holds
    assert decision_hash("chat", "k", "g", "no_write", " alice ",
                         "operator_attestation", " ref-12345 ", []) == \
        decision_hash("chat", "k", "g", "no_write", "alice",
                      "operator_attestation", "ref-12345", [])


@pytest.mark.asyncio
async def test_honest_request_reaches_driver():
    g = _G()
    r = await settle_unsettled_write(g, **BASE)
    assert r == {"settled": False, "refused": "unknown_attempt"}
    assert len(g.driver.calls) == 1
