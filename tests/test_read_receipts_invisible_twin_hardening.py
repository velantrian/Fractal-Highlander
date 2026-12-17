"""Read-receipt invisible twins, stranded group-less sources, hung driver.

Probed 2026-12-15: private-use (Co), noncharacter (Cn), braille-blank and
object-replacement suffixes passed _clean_id, minting owner/source partitions
that render as the real one; an NFD spelling passed beside its NFC twin
because NFKC composition inside the mixed-script check hid the mark;
_plain_row copied a 200k-key hostile mapping whole to read four fields; a
hung driver hung issue/verify/merge (no timeout anywhere); a group-less
source issued and verified in Python but could never pass the atomic
re-check (Cypher null = null is null); a summary changed from issued "0"
to int 0 verified, then stranded at write time (0 = '0' is false).
"""
import asyncio
import json
from datetime import datetime, timedelta, timezone

import pytest

from core import read_receipts as rr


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


def _stamps():
    now = datetime.now(timezone.utc)
    return {"issued_at": (now - timedelta(seconds=60)).isoformat(),
            "expires_at": (now + timedelta(seconds=3540)).isoformat()}


@pytest.mark.parametrize("twin", [
    "owner\ue000",        # private-use Co
    "owner\ufdd0",        # noncharacter Cn
    "owner\ufffe",        # noncharacter Cn
    "owner\u2800",        # braille pattern blank
    "owner\ufffc",        # object replacement
    "owner\u115f",        # Hangul choseong filler
    "cafe\u0301",         # NFD twin of NFC café
    "\u0438\u0306",       # decomposed й beside composed й
])
def test_invisible_and_decomposed_twins_refused(twin):
    assert rr._clean_id(twin) is None


def test_honest_ids_still_pass():
    for honest in ("owner", "café", "й", "велан", "user-1_2.3", "u1"):
        assert rr._clean_id(honest) == honest


def test_issue_refuses_invisible_twin_owner_and_source():
    g = _G(lambda c, p: [{"revision": 1}])
    item = {"type": "episode", "uuid": "u1", "group_id": "g1", "raw_text": "hi"}
    assert asyncio.run(rr.issue_read_receipt(
        g, user_id="owner\ue000", tool="search", items=[item])) is None
    assert g.driver.params == []
    out = asyncio.run(rr.issue_read_receipt(
        g, user_id="owner", tool="search",
        items=[dict(item, uuid="u1\u2800")]))
    assert out is None  # the only source was a blank-glyph twin


def test_plain_row_key_scan_bounded():
    class HugeMap:
        def keys(self):
            return [f"k{i}" for i in range(200_000)]

        def __getitem__(self, key):
            return 1

    assert rr._plain_row(HugeMap()) is None

    class EndlessKeys:
        def keys(self):
            i = 0
            while True:
                yield f"k{i}"
                i += 1

        def __getitem__(self, key):
            return 1

    assert rr._plain_row(EndlessKeys()) is None
    assert rr._plain_row({f"k{i}": i for i in range(200)}) is None
    assert rr._plain_row({"u": "owner", "rev": 1}) == {"u": "owner", "rev": 1}


def test_plain_row_mapping_protocol_record_still_reads():
    class Record:
        def keys(self):
            return ("u", "rev")

        def __getitem__(self, key):
            return {"u": "owner", "rev": 3}[key]

    assert rr._plain_row(Record()) == {"u": "owner", "rev": 3}


def test_hung_driver_times_out_fail_closed(monkeypatch):
    class HungDriver:
        async def execute_query(self, cypher, **params):
            await asyncio.sleep(3600)

    class HungG:
        driver = HungDriver()

    # bounded_await reads these constants; wait_for is no longer the path.
    monkeypatch.setattr(rr, "_DRIVER_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(rr, "_CLEANUP_TIMEOUT_SECONDS", 0.05)
    item = {"type": "episode", "uuid": "u1", "group_id": "g1", "raw_text": "hi"}
    assert asyncio.run(rr.issue_read_receipt(
        HungG(), user_id="owner", tool="search", items=[item])) is None
    with pytest.raises(rr.ReadReceiptRejected) as exc:
        asyncio.run(rr.verify_read_receipt(
            HungG(), user_id="owner", receipt_id="r1", source_ids=["u1"]))
    assert exc.value.code == "unknown_receipt"


def test_group_less_source_atomic_fragment_is_null_safe():
    assert "fz_s.group_id IS NULL AND chk.group_id IS NULL" in rr.SOURCES_STILL_HOLD


def test_group_less_source_issues_and_verifies():
    stored = {}

    def fn(cypher, params):
        if "CREATE (r:FractalReadReceipt" in cypher:
            stored["sources"] = params["sources"]
            return [{"revision": 1}]
        if "RETURN r.user_id" in cypher:
            return [{"u": "owner", "s": stored["sources"], "rev": 1, "expired": False, **_stamps()}]
        if "MATCH (n:Episodic)" in cypher:
            return [{"uuid": "u1", "type": "Episodic", "g": None, "s": "hello",
                     "c": None, "name": None, "visible": True}]
        return []

    g = _G(fn)
    issued = asyncio.run(rr.issue_read_receipt(
        g, user_id="owner", tool="search",
        items=[{"type": "episode", "uuid": "u1", "group_id": None, "raw_text": "hello"}]))
    assert issued is not None and issued["sources"][0]["group_id"] is None
    verified = asyncio.run(rr.verify_read_receipt(
        g, user_id="owner", receipt_id=issued["receipt_id"], source_ids=["u1"]))
    assert verified.checks() == [
        {"uuid": "u1", "type": "Episodic", "group_id": None, "text": "hello",
         "sha256": rr.sha("hello")}]
    assert json.loads(stored["sources"])[0]["group_id"] is None


def test_non_string_summary_is_source_changed_not_verified():
    sources = json.dumps([{"type": "Episodic", "uuid": "u1", "group_id": "g1",
                           "sha256": rr.sha("0")}])

    def fn(cypher, params):
        if "RETURN r.user_id" in cypher:
            return [{"u": "owner", "s": sources, "rev": 1, "expired": False, **_stamps()}]
        if "MATCH (n:Episodic)" in cypher:
            return [{"uuid": "u1", "type": "Episodic", "g": "g1", "s": 0,
                     "c": None, "name": None, "visible": True}]
        return []

    with pytest.raises(rr.ReadReceiptRejected) as exc:
        asyncio.run(rr.verify_read_receipt(
            _G(fn), user_id="owner", receipt_id="r1", source_ids=["u1"]))
    assert exc.value.code == "source_changed"
    assert rr.delivered_text(True, "c", "n") == ""
    assert rr.delivered_text(1.5, "c", "n") == ""
    assert rr.delivered_text(float("nan"), "c", "n") == ""
