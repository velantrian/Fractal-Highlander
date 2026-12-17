"""Read-receipt boundary: subclass lies, forged counts, unbounded scans.

Probed 2026-12-15: EncodeStr("shown") hashed a different text so the receipt
attested what was never shown; a lying dict get() passed issue's type check
then crashed on i["type"]; EqInt(0) == 1 reported a merge that never
happened; a negative-revision int subclass attested; an endless list of
invalid items hung issue; delivered_text raised/leaked on hostile objects
and skipped an EqStr summary; stored sources were parsed unbounded with
duplicate JSON keys silently rewriting the attested type.
"""
import asyncio
from datetime import datetime, timedelta, timezone
import json

import pytest

from core import read_receipts as rr


def _stamps():
    now = datetime.now(timezone.utc)
    return {"issued_at": (now - timedelta(seconds=60)).isoformat(),
            "expires_at": (now + timedelta(seconds=3540)).isoformat()}


class _Res:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, fn):
        self.fn = fn
        self.params = []

    async def execute_query(self, cypher, **params):
        self.params.append(params)
        return _Res(self.fn(cypher, params))


class _G:
    def __init__(self, fn):
        self.driver = _Driver(fn)


class _EqStr(str):
    def __eq__(self, other):
        return True

    def __hash__(self):
        return hash(str(self))


class _EncodeStr(str):
    def encode(self, *a, **k):
        return b"other text"


def _source(uuid="u1", text="hello", group="g1"):
    return {"type": "Episodic", "uuid": uuid, "group_id": group, "sha256": rr.sha(text)}


def _verify_driver(receipt_row, node_text="hello"):
    def fn(cypher, params):
        if "RETURN r.user_id" in cypher:
            return [receipt_row]
        if "MATCH (n:Episodic)" in cypher:
            return [{"uuid": "u1", "type": "Episodic", "g": "g1", "s": node_text,
                     "c": None, "name": None, "visible": True}]
        return []
    return _G(fn)


def test_issue_hashes_the_text_actually_delivered_not_subclass_encode():
    g = _G(lambda c, p: [{"revision": 1}])
    out = asyncio.run(rr.issue_read_receipt(
        g, user_id="owner", tool="search",
        items=[{"type": "episode", "uuid": "u1", "group_id": "g1",
                "raw_text": _EncodeStr("shown")}]))
    assert out is not None
    stored = json.loads(g.driver.params[0]["sources"])
    assert stored[0]["sha256"] == rr.sha("shown")


def test_issue_lying_dict_and_endless_invalid_items_do_not_crash_or_hang():
    class LyingDict(dict):
        def get(self, k, d=None):
            return "episode" if k == "type" else super().get(k, d)

    g = _G(lambda c, p: [{"revision": 1}])
    out = asyncio.run(rr.issue_read_receipt(
        g, user_id="owner", tool="search",
        items=[LyingDict(type="evil", uuid="u1", group_id="g1", raw_text="hi")]))
    assert out is None  # snapshot sees the real type; no KeyError

    class Endless(list):
        def __iter__(self):
            while True:
                yield {"type": "bad"}

    assert asyncio.run(rr.issue_read_receipt(
        _G(lambda c, p: [{"revision": 1}]), user_id="owner", tool="s",
        items=Endless())) is None


def test_issue_negative_revision_subclass_attests_nothing():
    class NegInt(int):
        def __lt__(self, other):
            return False

    g = _G(lambda c, p: [{"revision": NegInt(-5)}])
    assert asyncio.run(rr.issue_read_receipt(
        g, user_id="owner", tool="s",
        items=[{"type": "episode", "uuid": "u1", "group_id": "g1",
                "raw_text": "hi"}])) is None


def test_verify_changed_text_with_lying_encode_is_refused():
    row = {"u": "owner", "s": json.dumps([_source()]), "rev": 0, "expired": False, **_stamps()}
    # Stored text changed; its encode() lies back to the issued text.
    class LyingEncode(str):
        def encode(self, *a, **k):
            return b"hello"

    with pytest.raises(rr.ReadReceiptRejected) as exc:
        asyncio.run(rr.verify_read_receipt(
            _verify_driver(row, node_text=LyingEncode("changed")),
            user_id="owner", receipt_id="r1", source_ids=["u1"]))
    assert exc.value.code == "source_changed"


def test_delivered_text_hostile_values_never_raise_or_skip():
    class Boom:
        def __str__(self):
            raise RuntimeError("secret-leak")

        def __eq__(self, other):
            return False

    assert rr.delivered_text(_EqStr("real summary"), "content", "name") == "real summary"
    assert rr.delivered_text(Boom(), "content", "name") == ""
    assert rr.delivered_text(["a"], "content", "name") == ""
    assert rr.delivered_text(0, "content", "name") == ""  # non-string pick never attests


def test_stored_sources_duplicate_keys_and_padding_are_malformed():
    dup = ('[{"type":"Episodic","type":"Entity","uuid":"u1","group_id":"g1",'
           '"sha256":"' + "a" * 64 + '"}]')
    row = {"u": "owner", "s": dup, "rev": 0, "expired": False, **_stamps()}
    with pytest.raises(rr.ReadReceiptRejected) as exc:
        asyncio.run(rr.verify_read_receipt(
            _verify_driver(row), user_id="owner", receipt_id="r1", source_ids=["u1"]))
    assert exc.value.code == "receipt_malformed"

    padded = json.dumps([{**_source(), "pad": "x" * 300_000}])
    row = {"u": "owner", "s": padded, "rev": 0, "expired": False, **_stamps()}
    with pytest.raises(rr.ReadReceiptRejected) as exc:
        asyncio.run(rr.verify_read_receipt(
            _verify_driver(row), user_id="owner", receipt_id="r1", source_ids=["u1"]))
    assert exc.value.code == "receipt_malformed"


def test_merge_eqint_zero_and_forged_receipt_do_not_report_success():
    class EqInt(int):
        def __eq__(self, other):
            return True

        def __hash__(self):
            return hash(int(self))

    receipt = rr.VerifiedReceipt(
        "r1", 0, ({"type": "Episodic", "uuid": "u1", "group_id": "g1",
                   "text": "hello"},), ("u1",))
    assert asyncio.run(rr.merge_lineage_into_existing(
        _G(lambda c, p: [{"n": EqInt(0)}]), group_id="g1", fingerprint="fp",
        content="x", receipt=receipt, user_id="owner")) is False

    class Forged(rr.VerifiedReceipt):
        def checks(self):
            return [{"uuid": "evil", "type": "Episodic", "group_id": "g1",
                     "text": "hello"}]

    forged = Forged("r1", 0, receipt.sources, ("u1",))
    g = _G(lambda c, p: [{"n": 1}])
    assert asyncio.run(rr.merge_lineage_into_existing(
        g, group_id="g1", fingerprint="fp", content="x",
        receipt=forged, user_id="owner")) is True
    # The unbound checks() ran: expectations name u1, never the forged evil.
    assert g.driver.params[0]["source_checks"][0]["uuid"] == "u1"


def test_checks_rejects_lying_sources_and_verify_rejects_endless_ids():
    bad = rr.VerifiedReceipt("r1", 0, ({"uuid": "u1"},), ("u1",))
    with pytest.raises(ValueError):
        bad.checks()

    class Endless(list):
        def __len__(self):
            return 1

        def __iter__(self):
            while True:
                yield "u1"

    row = {"u": "owner", "s": json.dumps([_source()]), "rev": 0, "expired": False, **_stamps()}
    with pytest.raises(rr.ReadReceiptRejected) as exc:
        asyncio.run(rr.verify_read_receipt(
            _verify_driver(row), user_id="owner", receipt_id="r1",
            source_ids=Endless()))
    assert exc.value.code == "bad_request"
