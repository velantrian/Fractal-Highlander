"""Read-receipt Mc-virama twins, punctuation phantoms, invisible text.

Probed 2026-12-15 ~22:00 CET: "owner" + Mc virama (U+A9C0 etc.) passed
_clean_id minting a twin partition; punctuation-only ids ("...", "///")
attested a phantom owner/source; invisible-only raw_text was issued a
receipt for content the client was never shown, delivered_text returned
it verbatim so verify matched, hand-built VerifiedReceipt.checks() and
merge content accepted empty/invisible text, and a blank claim token
could match a stored blank claim.
"""
import asyncio

import pytest

from core import read_receipts as rr

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235",
           "\U0001134d", "\U000116b6", "\U0001193d"]
INVISIBLE_TEXTS = ["\u2800", "\ue000", "\ufdd0", "\ufffc", "\u115f",
                   "\u034f", "\u17b4", "\ua9c0", "\u0301", ""]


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


@pytest.mark.parametrize("virama", VIRAMAS)
def test_mc_virama_twin_refused(virama):
    assert rr._clean_id("owner" + virama) is None
    assert rr._clean_id(virama) is None


@pytest.mark.parametrize("phantom", ["...", "///", "___", "---", "—", "***"])
def test_punctuation_only_id_refused(phantom):
    assert rr._clean_id(phantom) is None


def test_honest_ids_still_pass():
    for honest in ("owner", "велан", "café", "memory.search_knowledge",
                   "550e8400-e29b-41d4-a716-446655440000", "u1", "☀"):
        assert rr._clean_id(honest) == honest


@pytest.mark.parametrize("text", INVISIBLE_TEXTS)
def test_invisible_only_text_not_visible(text):
    assert rr._has_visible_text(text) is False


@pytest.mark.parametrize("text", ["hi", "...", "☀️", "450", "— да"])
def test_visible_text_still_visible(text):
    assert rr._has_visible_text(text) is True


def test_issue_skips_invisible_only_source():
    g = _G(lambda c, p: [{"revision": 1}])
    item = {"type": "episode", "uuid": "u1", "group_id": "g1",
            "raw_text": "\u2800\ue000"}
    assert asyncio.run(rr.issue_read_receipt(
        g, user_id="owner", tool="search", items=[item])) is None
    assert g.driver.params == []


def test_issue_punctuation_owner_refused():
    g = _G(lambda c, p: [{"revision": 1}])
    item = {"type": "episode", "uuid": "u1", "group_id": None,
            "raw_text": "real text"}
    assert asyncio.run(rr.issue_read_receipt(
        g, user_id="...", tool="search", items=[item])) is None
    assert g.driver.params == []


def test_delivered_text_invisible_only_no_fallthrough():
    # Cypher CASE picks the invisible summary; Python must not fall
    # through to content the atomic re-check would never pick.
    assert rr.delivered_text("\u2800", "real content", "name") == ""
    assert rr.delivered_text("real summary", "x", "y") == "real summary"
    assert rr.delivered_text("...", None, None) == "..."


@pytest.mark.parametrize("text", INVISIBLE_TEXTS)
def test_checks_refuse_phantom_text(text):
    receipt = rr.VerifiedReceipt(
        "abc123", 0,
        ({"type": "Episodic", "uuid": "u1", "group_id": None, "text": text},),
        ("u1",))
    with pytest.raises(ValueError):
        receipt.checks()


def test_checks_honest_text_passes():
    receipt = rr.VerifiedReceipt(
        "abc123", 0,
        ({"type": "Episodic", "uuid": "u1", "group_id": None, "text": "hi"},),
        ("u1",))
    assert receipt.checks()[0]["text"] == "hi"


def test_merge_refuses_invisible_content():
    g = _G(lambda c, p: [{"n": 1}])
    receipt = rr.VerifiedReceipt(
        "abc123", 0,
        ({"type": "Episodic", "uuid": "u1", "group_id": None, "text": "hi"},),
        ("u1",))
    assert asyncio.run(rr.merge_lineage_into_existing(
        g, group_id="g1", fingerprint="fp1", content="\u2800",
        receipt=receipt, user_id="owner")) is False
    assert g.driver.params == []


def test_verify_blank_claim_token_bad_request():
    g = _G(lambda c, p: [])
    with pytest.raises(rr.ReadReceiptRejected) as exc:
        asyncio.run(rr.verify_read_receipt(
            g, user_id="owner", receipt_id="r1", source_ids=["u1"],
            _source_claim_token="\u2800"))
    assert exc.value.code == "bad_request"
    assert g.driver.params == []
