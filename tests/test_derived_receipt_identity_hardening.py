"""Look-alike identity hardening for derived_graph + read_receipts (2026-12-15).

Probed: derived labels accepted bidi/zero-width/surrogate/homoglyph variants
("node" vs "node\\u200b" bypassed the self-loop guard, a surrogate label was
accepted unencodable), label/relation scans consumed unlimited duplicates,
receipt issue stored a padded bidi owner verbatim, verify crashed KeyError on
malformed rows and read NULL expiry as not-expired (fail-open).
"""
import asyncio
from datetime import datetime, timedelta, timezone
import itertools
import json

import pytest

from core import read_receipts as rr


def _stamps():
    now = datetime.now(timezone.utc)
    return {"issued_at": (now - timedelta(seconds=60)).isoformat(),
            "expires_at": (now + timedelta(seconds=3540)).isoformat()}


from core.derived_graph import (
    CausalHypothesis,
    ConfidenceProfile,
    build_evidence_topology,
    build_provenance_lineage,
    explain_causal_hypothesis,
    plan_gds_analysis,
)


def _hyp(cause="a", effect="b", **kw):
    return CausalHypothesis(cause, effect, "m", ConfidenceProfile(), **kw)


@pytest.mark.parametrize("bad", ["a\u202eb", "node\u200b", "n\u043ede", "d\ud800", "a b"])
def test_derived_identifier_lookalikes_refused(bad):
    with pytest.raises(ValueError):
        explain_causal_hypothesis(_hyp(cause=bad))
    with pytest.raises(ValueError):
        build_provenance_lineage(
            derived_id="d", source_episode_ids=[bad], activity="x", agent="g")
    with pytest.raises(ValueError):
        build_evidence_topology(claim_id="c", relations=[("SUPPORTS", bad)])


def test_derived_free_labels_reject_format_but_keep_mixed_script():
    # Free human labels: bidi/surrogate still refused, mixed script is fine.
    with pytest.raises(ValueError):
        explain_causal_hypothesis(CausalHypothesis(
            "a", "b", "метод\u202e", ConfidenceProfile()))
    out = explain_causal_hypothesis(CausalHypothesis(
        "a", "b", "метод v2", ConfidenceProfile()))
    assert out["method"] == "метод v2"
    # Pure Cyrillic identifiers stay valid.
    assert explain_causal_hypothesis(_hyp(cause="узел", effect="итог"))["cause_id"] == "узел"


def test_derived_duplicate_scan_bounded():
    with pytest.raises(ValueError, match="scanned"):
        build_provenance_lineage(
            derived_id="d", source_episode_ids=itertools.repeat("same"),
            activity="x", agent="g")
    with pytest.raises(ValueError, match="scanned"):
        build_evidence_topology(
            claim_id="c", relations=itertools.repeat(("SUPPORTS", "s")))
    with pytest.raises(ValueError):
        plan_gds_analysis(algorithm="gds.pageRank", projection="proj\u202e")


class _Res:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, batches):
        self.batches = list(batches)
        self.calls = []

    async def execute_query(self, cypher, **params):
        self.calls.append(params)
        return _Res(self.batches.pop(0) if self.batches else [])


class _G:
    def __init__(self, batches):
        self.driver = _Driver(batches)


def _item(**kw):
    base = {"type": "episode", "uuid": "u1", "group_id": "g1", "raw_text": "hello"}
    return {**base, **kw}


def test_receipt_issue_refuses_lookalike_owner_and_items():
    g = _G([[{"revision": 1}]])
    assert asyncio.run(rr.issue_read_receipt(
        g, user_id=" velan\u202e ", tool="t", items=[_item()])) is None
    assert g.driver.calls == []  # nothing stored for a look-alike owner
    g = _G([[{"revision": 1}]])
    out = asyncio.run(rr.issue_read_receipt(
        g, user_id="velan", tool="t",
        items=[_item(uuid=" u1\u202e"), _item(uuid="u2", group_id="grp\u043eup"),
               _item(uuid="u3")]))
    assert [s["uuid"] for s in out["sources"]] == ["u3"]


def test_receipt_issue_unattestable_revision_is_none():
    for rows in ([], [{"revision": "1"}], [{"revision": True}], [{}]):
        g = _G([rows])
        assert asyncio.run(rr.issue_read_receipt(
            g, user_id="velan", tool="t", items=[_item()])) is None


def test_receipt_verify_dirty_ids_bad_request_before_db():
    g = _G([])
    with pytest.raises(rr.ReadReceiptRejected) as exc:
        asyncio.run(rr.verify_read_receipt(
            g, user_id="velan", receipt_id=" r1\u202e", source_ids=["u1"]))
    assert exc.value.code == "bad_request"
    assert g.driver.calls == []


@pytest.mark.parametrize("row,code", [
    ({"u": "velan"}, "receipt_malformed"),                      # missing expiry: was KeyError
    ({"u": "velan", "s": "[]", "rev": 1, "expired": None}, "receipt_malformed"),  # was fail-open
    ({"u": "velan", "s": "[]", "rev": 1, "expired": "no"}, "receipt_malformed"),
    ({"u": "velan", "s": "[]", "rev": 1, "expired": True}, "receipt_expired"),
])
def test_receipt_verify_malformed_rows_honest_refusal(row, code):
    g = _G([[row]])
    with pytest.raises(rr.ReadReceiptRejected) as exc:
        asyncio.run(rr.verify_read_receipt(
            g, user_id="velan", receipt_id="r1", source_ids=["u1"]))
    assert exc.value.code == code


def test_receipt_verify_node_row_garbage_not_keyerror():
    sources = json.dumps([{"type": "Episodic", "uuid": "u1", "group_id": "g1",
                           "sha256": rr.sha("hello")}])
    head = {"u": "velan", "s": sources, "rev": 1, "expired": False, **_stamps()}
    # Node row missing visible/text fields, and visible as truthy string.
    for node in ({"uuid": "u1", "type": "Episodic", "g": "g1"},
                 {"uuid": "u1", "type": "Episodic", "g": "g1", "s": "hello",
                  "c": None, "name": None, "visible": "yes"}):
        g = _G([[head], [node], []])
        with pytest.raises(rr.ReadReceiptRejected) as exc:
            asyncio.run(rr.verify_read_receipt(
                g, user_id="velan", receipt_id="r1", source_ids=["u1"]))
        assert exc.value.code == "source_not_visible"
    # Stored source with look-alike uuid is malformed, never matched.
    bad = json.dumps([{"type": "Episodic", "uuid": "u1\u200b", "group_id": "g1",
                       "sha256": rr.sha("hello")}])
    g = _G([[{"u": "velan", "s": bad, "rev": 1, "expired": False, **_stamps()}]])
    with pytest.raises(rr.ReadReceiptRejected) as exc:
        asyncio.run(rr.verify_read_receipt(
            g, user_id="velan", receipt_id="r1", source_ids=["u1"]))
    assert exc.value.code == "receipt_malformed"
