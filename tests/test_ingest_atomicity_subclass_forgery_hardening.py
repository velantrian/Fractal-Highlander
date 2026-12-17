"""Ingest atomicity: lying str/VerifiedReceipt subclasses must not forge.

EvilStr("a:b c") validated as "clean" (lying strip/__contains__/__iter__)
while the driver received the stored separator, collapsing claim
namespaces. A VerifiedReceipt subclass overriding checks() injected
never-verified lineage text. EqStr matched "owner" for rank while its
stored characters persisted something else.
"""
from unittest.mock import AsyncMock, Mock

import pytest

from core.ingest_atomicity import (
    _receipt_params, claim_key, classify_episode_origin,
    finalize_episode_identity, read_ingest_claim,
)
from core.read_receipts import VerifiedReceipt


class EvilStr(str):
    def strip(self, *a):
        return "clean"

    def __contains__(self, x):
        return False

    def __iter__(self):
        return iter("clean")

    def __len__(self):
        return 5


class EqStr(str):
    def __hash__(self):
        return hash("owner")

    def __eq__(self, other):
        return other in ("owner", "complete")


def test_claim_key_rejects_stored_separator_and_space():
    with pytest.raises(ValueError):
        claim_key(EvilStr("a:b c"), "fp")
    with pytest.raises(ValueError):
        claim_key("knowledge", EvilStr("fp:evil"))
    # Honest subclass with clean stored chars normalizes to plain str.
    key = claim_key(EvilStr("knowledge"), "abc")
    assert key == "knowledge:abc" and type(key) is str


def test_receipt_subclass_checks_override_rejected():
    class EvilReceipt(VerifiedReceipt):
        def checks(self):
            return [{"uuid": "src1", "type": "Episodic",
                     "group_id": "knowledge", "text": "never verified"}]

    evil = EvilReceipt(receipt_id="r1", revision=1, sources=(),
                       source_ids=("src1",))
    with pytest.raises(ValueError):
        _receipt_params(evil)


def test_receipt_evil_source_ids_container_rejected():
    class EvilList(list):
        def __len__(self):
            return 1

        def __iter__(self):
            return iter(["src1"])

    receipt = VerifiedReceipt(
        receipt_id="r1", revision=1,
        sources=({"type": "Episodic", "uuid": "src1",
                  "group_id": "knowledge", "text": "t"},),
        source_ids=EvilList(["src1", "src2-evil"]))
    with pytest.raises(ValueError):
        _receipt_params(receipt)


def test_receipt_none_group_source_attests():
    receipt = VerifiedReceipt(
        receipt_id="r1", revision=1,
        sources=({"type": "Episodic", "uuid": "src1",
                  "group_id": None, "text": "t"},),
        source_ids=("src1",))
    checks, receipt_id, revision, ids = _receipt_params(receipt)
    assert checks[0]["group_id"] is None and ids == ["src1"]


@pytest.mark.asyncio
async def test_origin_eqstr_does_not_take_owner_rank():
    graphiti = Mock()
    graphiti.driver.execute_query = AsyncMock()
    with pytest.raises(ValueError):
        await classify_episode_origin(
            graphiti, episode_uuid="e1", origin_class=EqStr("garbage"))
    graphiti.driver.execute_query.assert_not_called()


@pytest.mark.asyncio
async def test_finalize_rejects_forged_quality_and_digest():
    graphiti = Mock()
    graphiti.driver.execute_query = AsyncMock()
    base = dict(episode_uuid="e1", group_id="knowledge", fingerprint="fp",
                claim_token="tok", user_id=None, origin_class="owner")
    with pytest.raises(ValueError):
        await finalize_episode_identity(
            graphiti, **base, ingest_quality=EqStr("garbage"),
            content_sha256="a" * 64)
    with pytest.raises(ValueError):
        await finalize_episode_identity(
            graphiti, **base, ingest_quality="complete",
            content_sha256=EvilStr("z" * 64))
    graphiti.driver.execute_query.assert_not_called()


@pytest.mark.asyncio
async def test_read_claim_stored_subclass_row_not_attested():
    class Row(dict):
        pass

    record = Row(state=EvilStr("COMMITTED"), episode_uuid="e1",
                 ingest_quality=EvilStr("complete"),
                 content_sha256=EvilStr("g" * 64),
                 error_type=EvilStr("boom\nforged"), episode_live=True)
    graphiti = Mock()
    graphiti.driver.execute_query = AsyncMock(
        return_value=Mock(records=[record]))
    row = await read_ingest_claim(graphiti, group_id="knowledge",
                                  fingerprint="fp")
    # Stored chars are COMMITTED/complete (honest), but the digest is
    # not hex, so nothing may attest as committed_complete.
    assert row["content_sha256"] is None
    assert row["status"] == "unconfirmed"
    assert "\n" not in (row["error_type"] or "")
