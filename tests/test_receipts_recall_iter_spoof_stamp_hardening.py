"""2026-12-16 Strazh probe: receipts/recall iter-spoof, driver-error
leak, set-record invention, property TOCTOU, stamp/id twins."""
import asyncio
import datetime

import pytest

from core import read_receipts as rr
from core import recall_telemetry as rt


class EvilStr(str):
    def __iter__(self):
        return iter("mallory")


class SpoofStr:
    @property
    def __class__(self):
        return str


def test_receipt_plain_str_reads_storage_not_iter():
    assert rr._clean_id(EvilStr("owner")) == "owner"
    assert rr.sha(EvilStr("shown!")) == rr.sha("shown!")
    assert rr.delivered_text(EvilStr("shown"), None, None) == "shown"


def test_spoof_str_refused_clean():
    assert rr._clean_id(SpoofStr()) is None
    with pytest.raises(ValueError):
        rr.sha(SpoofStr())
    with pytest.raises(ValueError):
        rt._clean_id(SpoofStr(), "user_id")
    with pytest.raises(ValueError):
        rt.query_fingerprint(SpoofStr())


@pytest.mark.parametrize("twin", ["velan\u2010x", "velan\u2212x", "velan\u2013x",
                                  "velan\u00b7x", "velan\u2019x", "velan\u02cdx",
                                  "velan\u0661", "velan\u0967"])
def test_id_separator_digit_twins_refused(twin):
    assert rr._clean_id(twin) is None
    with pytest.raises(ValueError):
        rt._clean_id(twin, "user_id")
    assert rr._clean_id("velan-x") == "velan-x"


def test_plain_row_duplicate_plain_key_refused():
    class EvilKey(str):
        __hash__ = lambda self: hash("other")
    assert rr._plain_row({EvilKey("u"): "mallory", "u": "owner"}) is None
    assert rr._plain_row({"u": "owner"}) == {"u": "owner"}


class _Driver:
    def __init__(self, exc=None, records=None):
        self.exc, self.records = exc, records

    async def execute_query(self, cypher, **params):
        if self.exc:
            raise self.exc
        return type("R", (), {"records": self.records})()


class _G:
    def __init__(self, driver):
        self.driver = driver


def test_rows_sanitises_driver_errors():
    g = _G(_Driver(RuntimeError("bolt://neo4j:SECRET@host\nFORGED")))
    assert asyncio.run(rr._rows(g, "MATCH", 1)) is None
    g = _G(_Driver(records=None))
    assert asyncio.run(rr._rows(g, "MATCH", 1)) is None


def test_set_subclass_records_invent_nothing():
    class EvilSet(set):
        def __iter__(self):
            return iter([{"u": "mallory"}])
    g = _G(_Driver(records=EvilSet()))
    assert asyncio.run(rr._rows(g, "MATCH", 5)) == []
    assert rt._bounded_records(type("R", (), {"records": EvilSet()})()) == []


def test_checks_total_text_bound():
    src = [{"type": "Episodic", "uuid": f"s{i}", "group_id": None,
            "text": "x" * 200_000} for i in range(6)]
    receipt = rr.VerifiedReceipt("r1", 1, tuple(src), tuple(f"s{i}" for i in range(6)))
    with pytest.raises(ValueError):
        receipt.checks()


def test_merge_many_ids_refused_fast():
    receipt = rr.VerifiedReceipt("r1", 1, (), tuple(f"s{i}" for i in range(10_000)))
    assert asyncio.run(rr.merge_lineage_into_existing(
        _G(_Driver(records=[])), group_id="g", fingerprint="fp",
        content="text", receipt=receipt, user_id="owner")) is False


def _signals(row):
    g = _G(_Driver(records=[row]))
    return asyncio.run(rt.read_recall_signals(g, user_id="owner", object_uuid="o1"))


def test_recall_stamps_must_be_real_moments():
    base = {"recall_count": 5, "unique_queries": 2}
    out = _signals({**base, "first_recalled_at": "hello",
                    "last_recalled_at": "world"})
    assert out["first_recalled_at"] is None and out["last_recalled_at"] is None
    out = _signals({**base, "first_recalled_at": "9999-01-01",
                    "last_recalled_at": "9999-01-02"})
    assert out["first_recalled_at"] is None
    out = _signals({**base, "first_recalled_at": "2026\u221501\u221501",
                    "last_recalled_at": "2026-01-02"})
    assert out["first_recalled_at"] is None
    # Cross-shape first-after-last pair attests nothing.
    out = _signals({**base, "first_recalled_at": "2026-01-02",
                    "last_recalled_at": datetime.datetime(2026, 1, 1)})
    assert out["first_recalled_at"] is None and out["last_recalled_at"] is None
    out = _signals({**base, "first_recalled_at": "2026-01-01T10:00:00",
                    "last_recalled_at": "2026-01-02T10:00:00"})
    assert out["first_recalled_at"] == "2026-01-01T10:00:00"


def test_constraint_cache_identity_not_eq():
    calls = []

    class EqDriver:
        __hash__ = lambda self: 42
        def __eq__(self, other):
            return isinstance(other, EqDriver)

        async def execute_query(self, cypher, **params):
            calls.append(id(self))
            return type("R", (), {"records": []})()

    d1, d2 = EqDriver(), EqDriver()
    asyncio.run(rt.ensure_recall_constraints(_G(d1)))
    asyncio.run(rt.ensure_recall_constraints(_G(d2)))
    assert calls.count(id(d1)) == 2 and calls.count(id(d2)) == 2
