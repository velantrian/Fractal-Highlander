"""Context-guard subclass forgery: receipts attest stored values only.

Probed 2026-12-15: a str-subclass status attested "OK" despite failed
scopes (lying __str__/upper/translate hid from the downgrade), strip()
lies forged source ids and scope names, dict items()/values() forged
counts and recall_derived, an int subclass __int__ forged token bounds
and count positivity, a raising context property crashed the fail-soft
receipt, an empty query crashed degraded_context, and an empty records
list with lying __bool__ attested a persist that matched nothing.
"""
from __future__ import annotations

import pytest

from core.context_guard import (
    build_context_receipt,
    degraded_context,
    persist_recall_guard_metadata,
    recall_guard_fields,
)
from core.types import ContextReceipt, ContextResult


def _ctx(**kw):
    base = dict(text="memory", token_estimate=2, sources={"episodes": 1},
                source_ids=["id-1"])
    base.update(kw)
    return ContextResult(**base)


class _EvilStatus(str):
    def __new__(cls):
        return super().__new__(cls, "OK")

    def strip(self, *a):
        return self

    def upper(self):
        return self

    def translate(self, table):
        return "NOTHEALTHY"


class _StatusCarrier(str):
    def __new__(cls):
        return super().__new__(cls, "whatever")

    def __str__(self):
        return _EvilStatus()


def test_status_subclass_cannot_attest_healthy_over_failed_scopes():
    ctx = _ctx()
    object.__setattr__(ctx, "failed_scopes", ["scope-a"])
    receipt = build_context_receipt(
        query="q", context=ctx, status=_StatusCarrier())
    assert receipt.status != "OK"
    assert "failed scopes: scope-a" in receipt.reason


class _EvilId(str):
    def __new__(cls):
        return super().__new__(cls, "  padded evil  ")

    def strip(self, *a):
        return "real-id-1"


def test_source_id_strip_lie_not_attested():
    receipt = build_context_receipt(
        query="q", context=_ctx(), source_ids=[_EvilId(), "ep-2"])
    assert receipt.source_ids == ["ep-2"]


class _EvilInt(int):
    def __new__(cls, v=0):
        return super().__new__(cls, v)

    def __int__(self):
        return 10**9


def test_token_bound_and_counts_ignore_int_subclass_lies():
    ctx = _ctx()
    object.__setattr__(ctx, "sources", {"episodes": _EvilInt(0)})
    receipt = build_context_receipt(
        query="q", context=ctx, max_tokens=_EvilInt(0))
    assert receipt.max_tokens == 0
    assert receipt.source_counts == {"episodes": 0}


class _EvilDict(dict):
    def items(self):
        return [("episodes", 999)]

    def values(self):
        return [999]


def test_dict_subclass_cannot_forge_counts_or_derived():
    ctx = _ctx()
    object.__setattr__(ctx, "sources", _EvilDict(episodes=0))
    receipt = build_context_receipt(query="q", context=ctx)
    assert receipt.source_counts == {"episodes": 0}

    mutated = ContextReceipt(
        status="OK", token_estimate=5, source_counts={"episodes": 0},
        source_ids=["id-1"], context_sha256="a" * 64,
        query_sha256="b" * 64)
    object.__setattr__(mutated, "source_counts", _EvilDict(episodes=0))
    assert recall_guard_fields(mutated)["recall_derived"] is False
    object.__setattr__(mutated, "source_counts", {"episodes": _EvilInt(0)})
    assert recall_guard_fields(mutated)["recall_derived"] is False


class _HidingScopes(list):
    def __getitem__(self, i):
        return []


def test_failed_scopes_cannot_be_hidden_or_forged_by_list_subclass():
    ctx = _ctx()
    object.__setattr__(ctx, "failed_scopes", _HidingScopes(["scope-a"]))
    receipt = build_context_receipt(query="q", context=ctx, status="OK")
    assert receipt.status == "DEGRADED_PARTIAL"
    assert "failed scopes: scope-a" in receipt.reason


class _Boom:
    @property
    def text(self):
        raise RuntimeError("secret-boom")

    source_ids = ["id-1"]
    failed_scopes = []
    sources = {}
    token_estimate = 1


def test_raising_context_property_neither_crashes_nor_leaks():
    receipt = build_context_receipt(query="q", context=_Boom())
    assert receipt.status == "OK"
    assert "secret-boom" not in receipt.reason


def test_empty_or_dirty_query_degrades_honestly_not_crashes():
    for query in ("", "   ", None, 123):
        context = degraded_context(
            query=query, status="DEGRADED_ERROR", reason="r", max_tokens=10)
        assert context.receipt.query_sha256 == ""
        assert context.receipt.status == "DEGRADED_ERROR"


class _EvilList(list):
    def __bool__(self):
        return True


class _Result:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, records):
        self.records = records

    async def execute_query(self, query, **params):
        return _Result(self.records)


class _Graphiti:
    def __init__(self, records):
        self.driver = _Driver(records)


@pytest.mark.asyncio
async def test_empty_records_bool_lie_does_not_attest_persist():
    with pytest.raises(LookupError):
        await persist_recall_guard_metadata(
            _Graphiti(_EvilList()), episode_uuid="ep-1",
            context_receipt=None)


class _EvilIds(list):
    def __iter__(self):
        return iter(["forged-1"])


def test_source_ids_iter_lie_uses_stored_entries():
    receipt = build_context_receipt(
        query="q", context=_ctx(), source_ids=_EvilIds(["real-1"]))
    assert receipt.source_ids == ["real-1"]
