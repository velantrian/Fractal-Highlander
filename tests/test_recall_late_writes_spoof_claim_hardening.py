"""Spoofed __class__ claim hardening: recall_telemetry + late_writes.

recall_telemetry._isinstance_safe used try/isinstance: a spoofed
(non-raising) __class__=str passed classification, and an inventing
generic stream with a lying claim attested forged rows. late_writes
classified by real type already, but its generic records arm had no
__class__-claim check, so claim=str + inventing __iter__ attested a
settlement row. Classification is by real type now and generic
streams must claim their real type; honest generators/subclasses
are unchanged (2026-12-17 probe: 4/14 holes -> 0/14).
dedupe_review already had both guards; covered here as a control.
"""

import asyncio

import pytest

from core import dedupe_review as dr
from core import late_writes as lw
from core import recall_telemetry as rt


def _spoof(cls):
    class Spoof:
        @property
        def __class__(self):
            return cls

    return Spoof()


def _inventing(claim):
    class Inventing:
        @property
        def __class__(self):
            return claim

        def __iter__(self):
            return iter([{"id": "forged"}])

    return Inventing()


class _Result:
    def __init__(self, records):
        self.records = records


@pytest.mark.parametrize("cls", [str, list, dict])
def test_recall_helper_rejects_spoof(cls):
    assert rt._isinstance_safe(_spoof(cls), cls) is False


def test_recall_helper_accepts_honest_subclass():
    class S(str):
        pass

    assert rt._isinstance_safe(S("x"), str) is True


@pytest.mark.parametrize("claim", [str, object, list])
def test_recall_bounded_records_refuses_lying_claim_stream(claim):
    assert rt._bounded_records(_Result(_inventing(claim))) == []


def test_recall_bounded_records_honest_generator():
    assert rt._bounded_records(_Result(iter([{"id": "a"}]))) == [{"id": "a"}]


def test_recall_clean_id_spoof_refused_clean():
    with pytest.raises(ValueError):
        rt._clean_id(_spoof(str), "user_id")


def test_dedupe_review_helper_control():
    assert dr._isinstance_safe(_spoof(str), str) is False


def _graphiti(records):
    class Driver:
        async def execute_query(self, *a, **k):
            return _Result(records)

    class G:
        driver = Driver()

    return G()


@pytest.mark.parametrize("claim", [str, object])
def test_late_writes_rows_refuses_lying_claim_stream(claim):
    with pytest.raises(ValueError):
        asyncio.run(lw._rows(_graphiti(_inventing(claim)), "q"))


def test_late_writes_rows_honest_generator():
    rows = asyncio.run(lw._rows(_graphiti(iter([{"id": "a"}])), "q"))
    assert [dict(r) for r in rows] == [{"id": "a"}]
