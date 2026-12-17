"""Read-receipt skeleton-twin hardening.

Source uuids deduped exact, so visual twins ("l1"/"I1", "O0"/"00",
"ace"/all-Cyrillic "асе", case twins) attested as two independent
sources in one receipt, verified as two distinct claims, parsed
from storage, and merged as two lineage ids (probed 2026-12-16).
Dedupe/refusal now keys on the same skeleton identity as
Observer/access_gate/config/gateway/memory_ops; stored spelling
stays verbatim, matching stays exact, a twin beside its twin is
dropped (issue, counted partial) or refused (verify/parse).
"""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core import read_receipts as rr

TWIN_PAIRS = [
    ("l1", "I1"), ("O0", "00"), ("ace", "асе"), ("e1", "е1"),
    ("Ox", "Ох"), ("log1", "logl"), ("data_o", "data_0"),
    ("B1", "В1"), ("H1", "Η1"), ("U1", "u1"),
]


def _graphiti(records):
    driver = SimpleNamespace(execute_query=AsyncMock(
        return_value=SimpleNamespace(records=records)))
    return SimpleNamespace(driver=driver), driver


def _item(uuid):
    return {"type": "episode", "uuid": uuid, "group_id": "g",
            "raw_text": "hello fact"}


@pytest.mark.asyncio
@pytest.mark.parametrize("a,b", TWIN_PAIRS)
async def test_issue_twin_dropped_counted_partial_first_verbatim(a, b):
    graphiti, driver = _graphiti([{"revision": 1}])
    out = await rr.issue_read_receipt(
        graphiti, user_id="owner", tool="search",
        items=[_item(a), _item(b)])
    assert out["attested_sources"] == 1
    assert out["partial"] is True
    assert [s["uuid"] for s in out["sources"]] == [a]
    kwargs = driver.execute_query.await_args.kwargs
    assert kwargs["source_ids"] == [a]


@pytest.mark.asyncio
@pytest.mark.parametrize("a,b", TWIN_PAIRS)
async def test_verify_parse_checks_merge_twin_is_one_identity(a, b):
    graphiti, driver = _graphiti([])
    with pytest.raises(rr.ReadReceiptRejected) as exc:
        await rr.verify_read_receipt(
            graphiti, user_id="owner", receipt_id="r1", source_ids=[a, b])
    assert exc.value.code == "bad_request"
    driver.execute_query.assert_not_awaited()

    raw = json.dumps([
        {"type": "Episodic", "uuid": u, "group_id": "g",
         "sha256": "0" * 64} for u in (a, b)])
    with pytest.raises(rr.ReadReceiptRejected) as exc:
        rr._parse_issued_sources(raw)
    assert exc.value.code == "receipt_malformed"

    receipt = rr.VerifiedReceipt("r1", 1, tuple(
        {"type": "Episodic", "uuid": u, "group_id": "g",
         "text": "hello fact"} for u in (a, b)), (a, b))
    assert [c["uuid"] for c in receipt.checks()] == [a]

    graphiti, driver = _graphiti([{"n": 1}])
    assert await rr.merge_lineage_into_existing(
        graphiti, group_id="g", fingerprint="fp",
        content="hello fact", receipt=receipt, user_id="owner")
    assert driver.execute_query.await_args.kwargs["ids"] == [a]


@pytest.mark.asyncio
async def test_distinct_and_singleton_ids_kept():
    graphiti, _ = _graphiti([{"revision": 1}])
    out = await rr.issue_read_receipt(
        graphiti, user_id="owner", tool="search",
        items=[_item(u) for u in ("alpha", "beta", "l1", "s5", "z2", "b8")])
    assert out["attested_sources"] == 6
    assert out["partial"] is False
    assert [s["uuid"] for s in out["sources"]] == \
        ["alpha", "beta", "l1", "s5", "z2", "b8"]
