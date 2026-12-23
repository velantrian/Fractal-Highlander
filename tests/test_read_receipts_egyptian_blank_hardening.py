"""Read-receipt Egyptian blank / null-notehead / format-Mn twins.

Probed 2026-12-16: Egyptian full/half blank (U+13441/U+13442, Lo) and
musical null notehead (U+1D159, So) were absent from the local blank set,
so a blank alone attested an owner, "owner"+blank minted a twin receipt
partition, and blank-only delivered text was attested as shown content.
Format-Mn (Mongolian FVS, Egyptian mirror/damaged, Khitan filler) twins
were refused only incidentally via the mixed-script check; refuse them
explicitly so the guarantee does not depend on that heuristic.
"""
import asyncio

import pytest

from core import read_receipts as rr
from tests.support.egyptian import LOST_SIGN

BLANKS = ["\U00013441", "\U00013442", "\U0001d159"]
FORMAT_MN = ["\u180b", "\u180c", "\u180d", "\u180f",
             "\U00013440", "\U00013447", "\U00013455", "\U00016fe4"]


@pytest.mark.parametrize("blank", BLANKS)
def test_blank_alone_and_twin_refused(blank):
    assert rr._clean_id(blank) is None
    assert rr._clean_id("owner" + blank) is None
    assert rr._clean_id(blank + "owner") is None
    assert not rr._has_visible_base(blank)
    assert not rr._has_visible_text(blank)


@pytest.mark.parametrize("mark", FORMAT_MN)
def test_format_mn_twin_refused(mark):
    assert rr._clean_id("owner" + mark) is None
    assert rr._clean_id(mark) is None


@pytest.mark.parametrize("blank", BLANKS)
def test_blank_only_delivered_text_not_attested(blank):
    assert rr.delivered_text(blank, "real", "name") == ""
    assert rr.delivered_text(None, blank, "name") == ""


class _Res:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self):
        self.params = []

    async def execute_query(self, cypher, **params):
        self.params.append(params)
        return _Res([{"revision": 1}])


class _G:
    def __init__(self):
        self.driver = _Driver()


@pytest.mark.parametrize("blank", BLANKS)
def test_issue_refuses_blank_owner_source_group_tool_and_text(blank):
    item = {"type": "episode", "uuid": "u1", "group_id": "g1",
            "raw_text": "shown"}
    for kwargs, items in [
        (dict(user_id=blank, tool="search"), [item]),
        (dict(user_id="owner" + blank, tool="search"), [item]),
        (dict(user_id="owner", tool="search" + blank), [item]),
        (dict(user_id="owner", tool="search"),
         [dict(item, uuid="u1" + blank)]),
        (dict(user_id="owner", tool="search"),
         [dict(item, group_id="g1" + blank)]),
        (dict(user_id="owner", tool="search"),
         [dict(item, raw_text=blank)]),
    ]:
        g = _G()
        assert asyncio.run(rr.issue_read_receipt(g, items=items, **kwargs)) is None
        assert g.driver.params == []


@pytest.mark.parametrize("blank", BLANKS)
def test_verified_receipt_checks_refuse_blank(blank):
    for source in [
        {"type": "Episodic", "uuid": "u1" + blank, "group_id": None,
         "text": "shown"},
        {"type": "Episodic", "uuid": "u1", "group_id": None, "text": blank},
    ]:
        receipt = rr.VerifiedReceipt("r1", 0, (source,), ("u1",))
        with pytest.raises(ValueError):
            receipt.checks()


def test_honest_ids_and_text_still_pass():
    for honest in ("owner", "café", "Велан", LOST_SIGN, "\U0001d158"):
        assert rr._clean_id(honest) == honest
    assert rr.delivered_text("shown", None, None) == "shown"
    g = _G()
    out = asyncio.run(rr.issue_read_receipt(
        g, user_id="owner", tool="search",
        items=[{"type": "episode", "uuid": "u1", "group_id": "g1",
                "raw_text": "shown"}]))
    assert out is not None and out["revision"] == 1
