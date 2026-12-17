"""Read-receipt hardening: batched verify, strict stored-receipt parsing, honest issue."""
import asyncio
import json
from datetime import datetime, timedelta, timezone

import pytest

from core import read_receipts as rr


class _Res:
    def __init__(self, records):
        self.records = records


class _Driver:
    """Receipt row + node rows keyed by (label, uuid); counts round trips."""

    def __init__(self, receipt=None, nodes=None):
        self.receipt = receipt
        self.nodes = nodes or {}
        self.calls = 0
        self.params = []

    async def execute_query(self, cypher, **params):
        self.calls += 1
        self.params.append(params)
        if "RETURN r.user_id" in cypher:
            return _Res([self.receipt] if self.receipt else [])
        if "CREATE (r:FractalReadReceipt" in cypher:
            return _Res([{"revision": 7}])
        for label in ("Episodic", "Entity"):
            if f"MATCH (n:{label})" in cypher:
                rows = []
                for uuid in params["uuids"]:
                    rows.extend(self.nodes.get((label, uuid), []))
                return _Res(rows)
        return _Res([{"n": 1}])


class _G:
    def __init__(self, driver):
        self.driver = driver


def _node(uuid, label, text, group="g", visible=True):
    return {"uuid": uuid, "type": label, "g": group, "s": text, "c": None,
            "name": None, "visible": visible}


def _stamps():
    now = datetime.now(timezone.utc)
    return {"issued_at": (now - timedelta(seconds=60)).isoformat(),
            "expires_at": (now + timedelta(seconds=3540)).isoformat()}


def _receipt(sources, rev=3, user="velan", expired=False):
    return {"u": user, "s": json.dumps(sources), "rev": rev, "expired": expired,
            **_stamps()}


def _source(uuid, label="Entity", text=None, group="g"):
    return {"type": label, "uuid": uuid, "group_id": group,
            "sha256": rr.sha(text if text is not None else "text " + uuid)}


def test_verify_50_sources_is_three_queries_not_fifty_one():
    ids = [f"id{i}" for i in range(50)]
    driver = _Driver(_receipt([_source(i) for i in ids]),
                     {("Entity", i): [_node(i, "Entity", "text " + i)] for i in ids})
    verified = asyncio.run(rr.verify_read_receipt(
        _G(driver), user_id="velan", receipt_id="r", source_ids=ids))
    assert len(verified.sources) == 50 and verified.revision == 3
    assert driver.calls == 3  # receipt + one batched lookup per label


def test_verify_refuses_ambiguous_and_changed_sources_in_order():
    sources = [_source("x"), _source("y")]
    # x now exists under both labels: SOURCES_STILL_HOLD could never pass, refuse early.
    driver = _Driver(_receipt(sources),
                     {("Entity", "x"): [_node("x", "Entity", "text x")],
                      ("Episodic", "x"): [_node("x", "Episodic", "text x")],
                      ("Entity", "y"): [_node("y", "Entity", "edited")]})
    with pytest.raises(rr.ReadReceiptRejected) as exc:
        asyncio.run(rr.verify_read_receipt(
            _G(driver), user_id="velan", receipt_id="r", source_ids=["x", "y"]))
    assert exc.value.code == "source_missing"
    # y alone: changed text, and an id never issued.
    driver = _Driver(_receipt(sources), {("Entity", "y"): [_node("y", "Entity", "edited")]})
    with pytest.raises(rr.ReadReceiptRejected) as exc:
        asyncio.run(rr.verify_read_receipt(
            _G(driver), user_id="velan", receipt_id="r", source_ids=["y", "nope"]))
    assert exc.value.code == "source_changed"


@pytest.mark.parametrize("raw", [
    "not json", '{"a": 1}', "123", '[{"uuid": "x"}]',
    json.dumps([_source("x"), _source("x", label="Episodic")]),      # duplicate uuid
    json.dumps([{**_source("x"), "sha256": "zz"}]),                  # bad digest
    json.dumps([{**_source("x"), "type": "Edge"}]),                  # unknown label
])
def test_malformed_stored_receipt_is_a_refusal_not_a_crash(raw):
    driver = _Driver({"u": "velan", "s": raw, "rev": 1, "expired": False, **_stamps()})
    with pytest.raises(rr.ReadReceiptRejected) as exc:
        asyncio.run(rr.verify_read_receipt(
            _G(driver), user_id="velan", receipt_id="r", source_ids=["x"]))
    assert exc.value.code == "receipt_malformed"


@pytest.mark.parametrize("rev", [None, -1, True, "3", 1.5])
def test_bad_revision_is_malformed(rev):
    driver = _Driver(_receipt([_source("x")], rev=rev),
                     {("Entity", "x"): [_node("x", "Entity", "text x")]})
    with pytest.raises(rr.ReadReceiptRejected) as exc:
        asyncio.run(rr.verify_read_receipt(
            _G(driver), user_id="velan", receipt_id="r", source_ids=["x"]))
    assert exc.value.code == "receipt_malformed"


def test_issue_dedupes_first_wins_and_skips_unusable_items():
    driver = _Driver()
    out = asyncio.run(rr.issue_read_receipt(_G(driver), user_id="velan", tool="t", items=[
        {"type": "entity", "uuid": "x", "group_id": "g", "raw_text": "first"},
        {"type": "episode", "uuid": "x", "group_id": "g", "raw_text": "second"},
        {"type": "entity", "uuid": "y", "group_id": None, "raw_text": 123},
        {"type": "entity", "uuid": "", "group_id": "g", "raw_text": "no id"},
        "junk",
        {"type": "episode", "uuid": "z", "group_id": None, "raw_text": "kept"},
    ]))
    assert [s["uuid"] for s in out["sources"]] == ["x", "z"]
    stored = json.loads(driver.params[0]["sources"])
    assert stored[0]["sha256"] == rr.sha("first") and stored[0]["type"] == "Entity"


def test_issue_without_owner_attests_nothing():
    driver = _Driver()
    items = [{"type": "entity", "uuid": "x", "group_id": "g", "raw_text": "t"}]
    assert asyncio.run(rr.issue_read_receipt(_G(driver), user_id="", tool="t", items=items)) is None
    assert asyncio.run(rr.issue_read_receipt(_G(driver), user_id="velan", tool="t", items="x")) is None
    assert driver.calls == 0


def test_delivered_text_mirrors_cypher_case():
    assert rr.delivered_text("s", "c", "n") == "s"
    assert rr.delivered_text("", "c", "n") == "c"
    assert rr.delivered_text(None, None, "n") == "n"
    assert rr.delivered_text(None, None, None) == ""
    # Cypher picks 0 and 0 = '0' is false there, so a non-string pick can
    # never pass the atomic re-check: refuse as changed, do not render it.
    assert rr.delivered_text(0, "c", "n") == ""


def test_checks_and_merge_ids_carry_each_source_once():
    receipt = rr.VerifiedReceipt("r", 1, (
        {"type": "Entity", "uuid": "x", "group_id": "g", "text": "a"},
        {"type": "Entity", "uuid": "x", "group_id": "g", "text": "a"},
    ), ("x", "x"))
    assert [c["uuid"] for c in receipt.checks()] == ["x"]
    driver = _Driver()
    merged = asyncio.run(rr.merge_lineage_into_existing(
        _G(driver), group_id="g", fingerprint="fp", content="c",
        receipt=receipt, user_id="velan"))
    assert merged is True and driver.params[0]["ids"] == ["x"]
