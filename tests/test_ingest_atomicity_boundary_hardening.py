"""Ingest-atomicity boundary: forged receipt/token/attempts, look-alike
identities, bounded error type, honest claim receipt, monotonic
authoritative flag. Coordinator DeepSeek, tasks Luna, ranking Nemotron."""
import asyncio
import time

import pytest

from core.ingest_atomicity import (
    acquire_ingest_claim,
    claim_key,
    classify_episode_origin,
    finalize_episode_identity,
    mark_ingest_claim_failed,
    mark_ingest_claim_write_attempt,
    read_ingest_claim,
)
from core.read_receipts import VerifiedReceipt


class _Res:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, records=None):
        self.records = records if records is not None else []
        self.calls = []

    async def execute_query(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return _Res(self.records)


class _G:
    def __init__(self, records=None):
        self.driver = _Driver(records)


def test_claim_key_and_user_id_reject_homoglyph_space_and_zl():
    with pytest.raises(ValueError):
        claim_key("v\u0435lan", "fp1")  # Cyrillic е inside Latin group
    graphiti = _G([{"uuid": "e1"}])
    for user_id in ("velan x", "v\u0435lan", "velan\u2028x"):
        with pytest.raises(ValueError):
            asyncio.run(finalize_episode_identity(
                graphiti, episode_uuid="e1", group_id="g", fingerprint="f",
                claim_token="t", user_id=user_id, origin_class="owner"))
    assert graphiti.driver.calls == []


@pytest.mark.parametrize("token", [None, 123, True, "bad\ntoken", ""])
def test_acquire_rejects_forged_driver_token(token):
    graphiti = _G([{"token": token}])
    with pytest.raises(RuntimeError):
        asyncio.run(acquire_ingest_claim(
            graphiti, group_id="g", fingerprint="f"))


def test_acquire_rejects_huge_expected_revision_before_driver():
    graphiti = _G([{"token": "t"}])
    with pytest.raises(ValueError):
        asyncio.run(acquire_ingest_claim(
            graphiti, group_id="g", fingerprint="f",
            expected_revision=10**100))
    assert graphiti.driver.calls == []


@pytest.mark.parametrize("attempts", [True, "3", 1.9, -5, 10**30, None])
def test_write_attempt_rejects_forged_attempt_count(attempts):
    graphiti = _G([{"attempts": attempts}])
    with pytest.raises(RuntimeError):
        asyncio.run(mark_ingest_claim_write_attempt(
            graphiti, group_id="g", fingerprint="f", token="t"))


def test_forged_receipt_rejected_before_driver():
    class Fake:
        receipt_id = "r\nFORGED"
        revision = "x"
        source_ids = tuple("s%d" % i for i in range(100000))

        def checks(self):
            return []

    graphiti = _G([{"uuid": "e1"}])
    with pytest.raises(ValueError):
        asyncio.run(finalize_episode_identity(
            graphiti, episode_uuid="e1", group_id="g", fingerprint="f",
            claim_token="t", user_id="velan", origin_class="owner",
            read_receipt=Fake()))
    # Hand-built VerifiedReceipt with garbage fields is refused too:
    # lineage ids must be exactly the verified checks, at most 50.
    bad = VerifiedReceipt("r1", 1, (), ("s1",))
    with pytest.raises(ValueError):
        asyncio.run(finalize_episode_identity(
            graphiti, episode_uuid="e1", group_id="g", fingerprint="f",
            claim_token="t", user_id="velan", origin_class="owner",
            read_receipt=bad))
    many = VerifiedReceipt(
        "r1", 1,
        tuple({"type": "Episodic", "uuid": "s%d" % i, "group_id": "g",
               "text": "x"} for i in range(51)),
        tuple("s%d" % i for i in range(51)))
    with pytest.raises(ValueError):
        asyncio.run(mark_ingest_claim_write_attempt(
            graphiti, group_id="g", fingerprint="f", token="t",
            read_receipt=many))
    assert graphiti.driver.calls == []


def test_legit_receipt_shape_passes():
    receipt = VerifiedReceipt(
        "r1", 3,
        ({"type": "Episodic", "uuid": "s1", "group_id": "g", "text": "hi"},),
        ("s1",))
    graphiti = _G([{"attempts": 1}])
    assert asyncio.run(mark_ingest_claim_write_attempt(
        graphiti, group_id="g", fingerprint="f", token="t",
        read_receipt=receipt)) == 1
    params = graphiti.driver.calls[-1][1]
    assert params["source_receipt_id"] == "r1"
    assert params["source_checks"][0]["uuid"] == "s1"


def test_mark_failed_bounded_inert_and_reports_no_match():
    graphiti = _G([])
    start = time.time()
    marked = asyncio.run(mark_ingest_claim_failed(
        graphiti, group_id="g", fingerprint="f", token="t",
        error_type="A" * 2_000_000))
    assert time.time() - start < 1.0
    assert marked is False  # no PENDING claim matched: visible, not silent
    assert len(graphiti.driver.calls[-1][1]["error_type"]) == 120
    graphiti = _G([{"marked": 1}])
    assert asyncio.run(mark_ingest_claim_failed(
        graphiti, group_id="g", fingerprint="f", token="t",
        error_type="Boom\u2028FORGED\u2029line")) is True
    stored = graphiti.driver.calls[-1][1]["error_type"]
    assert "\u2028" not in stored and "\u2029" not in stored


def test_read_claim_receipt_inert_and_no_forged_commit():
    graphiti = _G([{"state": "COMMITTED", "episode_uuid": "ep\nFORGED",
                    "ingest_quality": "complete",
                    "content_sha256": "not-a-digest",
                    "error_type": "x" * 100000, "episode_live": True}])
    receipt = asyncio.run(read_ingest_claim(
        graphiti, group_id="g", fingerprint="f"))
    assert receipt["status"] == "unconfirmed"
    assert receipt["episode_uuid"] is None
    assert receipt["content_sha256"] is None
    assert len(receipt["error_type"]) == 120
    graphiti = _G([{"state": "COMMITTED", "episode_uuid": "ep1",
                    "ingest_quality": "complete",
                    "content_sha256": "a" * 64,
                    "error_type": None, "episode_live": True}])
    receipt = asyncio.run(read_ingest_claim(
        graphiti, group_id="g", fingerprint="f"))
    assert receipt["status"] == "committed_complete"


def test_classify_authoritative_not_stripped_by_default():
    graphiti = _G([{"uuid": "e1"}])
    asyncio.run(classify_episode_origin(
        graphiti, episode_uuid="e1", origin_class="owner"))
    query = graphiti.driver.calls[-1][0]
    # Same-rank reclassify keeps authoritative_fact (OR), only a rank
    # downgrade may set it from the argument.
    assert "coalesce(e.authoritative_fact,false) OR $authoritative_fact" in query
    assert "WHEN $origin_rank <" in query
