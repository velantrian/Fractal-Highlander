"""Atomic receipt membership: lineage must bind to the issued receipt.

verify_read_receipt checked membership in Python, but the atomic
SOURCES_STILL_HOLD statement only proved: a receipt of this owner
exists and is unexpired, and each claimed source exists, is visible
and currently has the claimed text. A hand-built VerifiedReceipt
naming any existing visible source beside ANY valid receipt of the
owner therefore forged lineage to a source never delivered (and to a
delivered source whose text had since changed, by claiming the new
text). Issue now stores parallel source lists and the atomic
statement binds uuid+type+group+sha256(delivered text) per check.
"""
from __future__ import annotations

import asyncio
import hashlib

from core import read_receipts as rr


class _Result:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, fn):
        self.fn = fn
        self.calls = []

    async def execute_query(self, cypher, **params):
        self.calls.append((cypher, params))
        return _Result(self.fn(cypher, params))


class _G:
    def __init__(self, fn):
        self.driver = _Driver(fn)


def test_issue_stores_parallel_membership_lists():
    captured = {}

    def fn(cypher, params):
        captured.update(params)
        return [{"revision": 3}]

    issued = asyncio.run(rr.issue_read_receipt(
        _G(fn), user_id="owner", tool="search",
        items=[
            {"type": "episode", "uuid": "u1", "group_id": "g1",
             "raw_text": "hello"},
            {"type": "entity", "uuid": "u2", "group_id": None,
             "raw_text": "world"},
        ]))
    assert issued is not None
    assert captured["source_ids"] == ["u1", "u2"]
    assert captured["source_types"] == ["Episodic", "Entity"]
    # '' sentinel for the group-less source (clean group ids are never '')
    assert captured["source_groups"] == ["g1", ""]
    assert captured["source_sha256s"] == [rr.sha("hello"), rr.sha("world")]


def test_atomic_fragment_binds_membership_and_digest():
    frag = rr.SOURCES_STILL_HOLD
    assert "fz_rr.source_ids[i] = chk.uuid" in frag
    assert "fz_rr.source_types[i] = chk.type" in frag
    assert "fz_rr.source_groups[i] = coalesce(chk.group_id, '')" in frag
    assert "fz_rr.source_sha256s[i] = chk.sha256" in frag
    # distinct checks: a duplicated check must not count twice
    assert "size([c2 IN $source_checks WHERE c2.uuid = chk.uuid]) = 1" in frag
    # pre-binding receipts fail closed, never attest unprovable membership
    assert "fz_rr.source_ids IS NOT NULL" in frag
    assert "size(fz_rr.source_ids) <= 50" in frag


def test_checks_sha256_is_computed_not_caller_supplied():
    receipt = rr.VerifiedReceipt(
        "r1", 1,
        ({"type": "Episodic", "uuid": "u1", "group_id": "g1",
          "text": "delivered"},),
        ("u1",))
    (check,) = receipt.checks()
    assert check["sha256"] == hashlib.sha256(b"delivered").hexdigest()
    # claiming the post-change text yields a different digest, so the
    # atomic binding against the issued digest refuses it
    drifted = rr.VerifiedReceipt(
        "r1", 1,
        ({"type": "Episodic", "uuid": "u1", "group_id": "g1",
          "text": "changed"},),
        ("u1",))
    assert drifted.checks()[0]["sha256"] != check["sha256"]


def test_merge_passes_membership_checks_to_atomic_statement():
    def fn(cypher, params):
        return [{"n": 1}]

    g = _G(fn)
    receipt = rr.VerifiedReceipt(
        "r1", 1,
        ({"type": "Episodic", "uuid": "u1", "group_id": None,
          "text": "hello"},),
        ("u1",))
    assert asyncio.run(rr.merge_lineage_into_existing(
        g, group_id="g1", fingerprint="fp1", content="retelling",
        receipt=receipt, user_id="owner")) is True
    cypher, params = g.driver.calls[0]
    assert "fz_rr.source_sha256s[i] = chk.sha256" in cypher
    assert params["source_checks"][0]["sha256"] == rr.sha("hello")
