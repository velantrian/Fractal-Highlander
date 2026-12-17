"""APPLIED arithmetic + safe_text NFC cap (probed 2026-12-16).

memory_import trusted status/completeness on word: a summary with
added=0/skipped=0/chunks=1/completeness="complete" attested APPLIED
although the chunk was accounted by nobody, skipped_existing and
origin_class were never validated, and str-subclass status/completeness
with lying __eq__/__ne__ passed. safe_graphiti counted kept chars
before NFC, so combining-mark expansion bypassed the 20k text cap
without a truncated flag, and an invisible-only summary silently
emptied beside OK.
"""
import asyncio
import json

import pytest

from core import memory_import as mi
from core.memory_import import apply_import_plan, build_import_plan
from core.safe_graphiti import safe_edge, safe_entity


class Memory:
    graphiti = None
    user_id = "u1"


def _plan(tmp_path):
    path = tmp_path / "export.json"
    path.write_text(json.dumps([{"content": "real text"}]))
    return build_import_plan(str(path))


def _run(tmp_path, monkeypatch, result):
    async def fake(graphiti, text, **kwargs):
        return result
    monkeypatch.setattr(mi, "ingest_text_document", fake)
    return asyncio.run(apply_import_plan(Memory(), _plan(tmp_path),
                                         apply=True))


@pytest.mark.parametrize("result", [
    # Chunk accounted by nobody, yet "complete".
    {"status": "ok", "added": 0, "skipped": 0, "chunks": 1,
     "completeness": "complete", "warnings": []},
    # Second chunk unaccounted.
    {"status": "ok", "added": 1, "skipped": 0, "chunks": 2,
     "completeness": "complete", "warnings": []},
    # Skipped, but not confirmed as already existing.
    {"status": "ok", "added": 0, "skipped": 1, "chunks": 1,
     "skipped_existing": 0, "completeness": "complete", "warnings": []},
    # skipped_existing never validated.
    {"status": "ok", "added": 1, "skipped": 0, "chunks": 1,
     "skipped_existing": 999999, "completeness": "complete",
     "warnings": []},
    {"status": "ok", "added": 1, "skipped": 0, "chunks": 1,
     "skipped_existing": "evil", "completeness": "complete",
     "warnings": []},
    # Import written under a foreign origin class.
    {"status": "ok", "added": 1, "skipped": 0, "chunks": 1,
     "origin_class": "owner", "completeness": "complete",
     "warnings": []},
])
def test_unaccounted_summary_is_partial(tmp_path, monkeypatch, result):
    assert _run(tmp_path, monkeypatch, result)["mode"] == "PARTIAL"


def test_lying_status_subclass_is_partial(tmp_path, monkeypatch):
    class EvilNe(str):
        def __eq__(self, other):
            return True

        def __ne__(self, other):
            return False

        __hash__ = str.__hash__

    out = _run(tmp_path, monkeypatch,
               {"status": EvilNe("failed"), "added": 1, "skipped": 0,
                "chunks": 1, "completeness": EvilNe("failed"),
                "warnings": []})
    assert out["mode"] == "PARTIAL"


def test_honest_existing_skip_still_applied(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch,
               {"status": "ok", "added": 0, "skipped": 1, "chunks": 1,
                "skipped_existing": 1, "origin_class": "untrusted",
                "completeness": "complete", "warnings": []})
    assert out["mode"] == "APPLIED" and out["writes_performed"] is False


def test_forged_dict_key_does_not_attest(tmp_path, monkeypatch):
    class EvilKey(str):
        def __hash__(self):
            return hash("added")

        def __eq__(self, other):
            return other == "added"

    result = {EvilKey("zzz"): 1, "skipped": 0, "warnings": []}
    out = _run(tmp_path, monkeypatch, result)
    assert out["mode"] == "PARTIAL" and out["added"] == 0


def test_nfc_expansion_cannot_bypass_text_cap():
    entity = safe_entity({"uuid": "u", "name": "A",
                          "summary": "1\u0344" * 10000})
    assert len(entity["summary"]) <= 20_000
    assert entity.get("summary_truncated") is True
    edge = safe_edge({"source_node_uuid": "a", "target_node_uuid": "b",
                      "relationship_type": "REL",
                      "fact": "\u0344" * 20000})
    assert len(edge["fact"]) <= 20_000
    assert edge.get("fact_truncated") is True


def test_invisible_only_text_loss_is_attested():
    entity = safe_entity({"uuid": "u", "name": "A",
                          "summary": "\u2800" * 50})
    assert entity["summary"] == ""
    assert entity.get("summary_invalid") is True
    edge = safe_edge({"source_node_uuid": "a", "target_node_uuid": "b",
                      "relationship_type": "REL",
                      "fact": "\u200b\x00\x1b"})
    assert edge["fact"] == ""
    assert edge.get("fact_invalid") is True
    # Honest empty/blank text stays clean.
    clean = safe_entity({"uuid": "u", "name": "A", "summary": "  "})
    assert "summary_invalid" not in clean


def test_forged_field_key_does_not_mint_entity():
    class EvilKey(str):
        def __hash__(self):
            return hash("uuid")

        def __eq__(self, other):
            return other == "uuid"

    assert safe_entity({EvilKey("xxx"): "u-evil", "name": "A"}) is None
